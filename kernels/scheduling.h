#pragma once

#include <pybind11/pybind11.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ratio>
#include <stdexcept>
#include <string>
#include <vector>

// Included by pressure_cpu.cpp after Kernel is defined.
namespace {

enum class Schedule { dynamic, pinned_dynamic, equal_static, weighted };

Schedule parse_schedule(const std::string& name) {
    if (name == "dynamic") return Schedule::dynamic;
    if (name == "pinned-dynamic") return Schedule::pinned_dynamic;
    if (name == "static") return Schedule::equal_static;
    if (name == "weighted") return Schedule::weighted;
    throw py::value_error("schedule must be dynamic, pinned-dynamic, static or weighted");
}

struct WorkerRows {
    int cpu = -1, efficiency = 0, first = 0, last = 0;
    bool attached = false;
    double equal_ms = 0.0;
};

std::vector<WorkerRows> select_cpus(int count) {
#ifdef _WIN32
    if (GetActiveProcessorGroupCount() != 1) {
        throw std::runtime_error("pinned scheduling requires one Windows processor group");
    }
    DWORD_PTR available = 0, system = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &available, &system)) {
        throw std::runtime_error("could not read Windows process affinity");
    }
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    std::vector<std::uint64_t> buffer((bytes + sizeof(std::uint64_t) - 1) / sizeof(std::uint64_t));
    if (!bytes || !GetLogicalProcessorInformationEx(RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()), &bytes)) {
        throw std::runtime_error("could not enumerate Windows processor cores");
    }
    std::vector<WorkerRows> primary, siblings;
    for (DWORD offset = 0; offset < bytes;) {
        const auto* entry = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
            reinterpret_cast<const unsigned char*>(buffer.data()) + offset);
        const auto& core = entry->Processor;
        if (core.GroupCount && core.GroupMask[0].Group == 0) {
            const DWORD_PTR mask = core.GroupMask[0].Mask & available;
            bool first = true;
            for (int cpu = 0; cpu < int(sizeof(mask) * 8); ++cpu) {
                if (!(mask & (DWORD_PTR{1} << cpu))) continue;
                (first ? primary : siblings).push_back({cpu, core.EfficiencyClass});
                first = false;
            }
        }
        offset += entry->Size;
    }
    const auto order = [](auto a, auto b) {
        return a.efficiency != b.efficiency ? a.efficiency > b.efficiency : a.cpu < b.cpu;
    };
    std::sort(primary.begin(), primary.end(), order);
    std::sort(siblings.begin(), siblings.end(), order);
    std::vector<WorkerRows> selected;
    for (const auto* group : {&primary, &siblings}) {
        for (int first = 0, end = int(group->size()); first < end && int(selected.size()) < count;) {
            int last = first + 1;
            while (last < end && (*group)[last].efficiency == (*group)[first].efficiency) ++last;
            const int take = std::min(last - first, count - int(selected.size()));
            // Spread a partial selection across that efficiency class.
            for (int i = 0; i < take; ++i) selected.push_back((*group)[first + i * (last - first) / take]);
            first = last;
        }
    }
    if (int(selected.size()) != count) throw py::value_error("threads exceed the available logical CPUs");
    return selected;
#else
    (void)count;
    throw py::value_error("pinned schedules are currently supported on Windows");
#endif
}

class ScopedCpuAffinity {
public:
    explicit ScopedCpuAffinity(int cpu) {
#ifdef _WIN32
        if (cpu >= 0) previous_ = SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << cpu);
#else
        (void)cpu;
#endif
    }
    ~ScopedCpuAffinity() {
#ifdef _WIN32
        if (previous_) SetThreadAffinityMask(GetCurrentThread(), previous_);
#endif
    }
    ScopedCpuAffinity(const ScopedCpuAffinity&) = delete;
    ScopedCpuAffinity& operator=(const ScopedCpuAffinity&) = delete;

    bool is_on(int cpu) const {
#ifdef _WIN32
        return previous_ && GetCurrentProcessorNumber() == static_cast<DWORD>(cpu);
#else
        (void)cpu;
        return false;
#endif
    }

private:
#ifdef _WIN32
    DWORD_PTR previous_ = 0;
#endif
};

struct WorkSchedule {
    std::vector<WorkerRows> workers;
    std::array<double, 256> weights{};
    int calibrated_team = 0;
    int calibration_samples = 0;
    int active_team = 0;
    int calibration_iterations = 0;
    int calibration_halo = 1, calibration_tile_rows = 0;
    Kernel calibration_kernel = Kernel::scalar;
    Schedule mode = Schedule::dynamic;

    void assign_rows(int height, int team, bool weighted) {
        double total = 0;
        for (int i = 0; i < team; ++i) total += weighted ? weights[workers[i].efficiency] : 1.0;
        double cumulative = 0;
        int first = 0;
        for (int i = 0; i < team; ++i) {
            auto& worker = workers[i];
            cumulative += weighted ? weights[worker.efficiency] : 1.0;
            const int last = i + 1 == team ? height : int(std::round(height * cumulative / total));
            worker.first = first;
            worker.last = last;
            first = last;
        }
    }

    void calibrate(int team, int height) {
        std::array<std::vector<double>, 256> samples;
        for (int i = 0; i < team; ++i) {
            const auto& w = workers[i];
            if (w.equal_ms > 0 && w.last > w.first) {
                samples[w.efficiency].push_back((w.last - w.first) / w.equal_ms);
            }
        }
        weights.fill(1.0);
        double smallest = 0.0;
        for (std::size_t kind = 0; kind < samples.size(); ++kind) {
            auto& group = samples[kind];
            if (group.empty()) continue;
            std::sort(group.begin(), group.end());
            const double median = (group[(group.size() - 1) / 2] + group[group.size() / 2]) * 0.5;
            weights[kind] = median;
            smallest = smallest > 0 ? std::min(smallest, median) : median;
        }
        if (smallest > 0) {
            for (std::size_t i = 0; i < samples.size(); ++i) {
                if (!samples[i].empty()) weights[i] /= smallest;
            }
        }
        calibration_samples = 2;
        assign_rows(height, team, true);
    }

    py::list profile() const {
        py::list result;
        if (mode == Schedule::dynamic) return result;
        for (int i = 0; i < active_team; ++i) {
            const auto& w = workers[i];
            py::dict entry;
            entry["cpu"] = w.cpu;
            entry["efficiency_class"] = w.efficiency;
            entry["rows"] = mode == Schedule::pinned_dynamic ? 0 : w.last - w.first;
            entry["equal_ms"] = mode == Schedule::weighted ? w.equal_ms : 0.0;
            entry["weight"] = mode == Schedule::weighted && calibration_samples == 2 ? weights[w.efficiency] : 1.0;
            result.append(entry);
        }
        return result;
    }
};

template <bool Last = false, class Task>
void workshare(bool static_rows, int items, int worker, bool calibration, double& ms, Task operation) {
    if (static_rows) {
        if (calibration) {
            const auto start = std::chrono::steady_clock::now();
            operation(worker);
            ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        } else {
            operation(worker);
        }
        if constexpr (!Last) {
            #pragma omp barrier
        }
    } else if constexpr (Last) {
        #pragma omp for schedule(dynamic, 1) nowait
        for (int item = 0; item < items; ++item) operation(item);
    } else {
        #pragma omp for schedule(dynamic, 1)
        for (int item = 0; item < items; ++item) operation(item);
    }
}

}  // namespace
