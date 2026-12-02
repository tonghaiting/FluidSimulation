#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace {

struct FrameCapture {
    double* output = nullptr;
    int sub = 1;
    int width = 0;
    int height = 0;
};

class TracerRecorder;

struct RecordingStep {
    TracerRecorder* recorder = nullptr;
    int tick = -1;
    FrameCapture frame;
};

class TracerRecorder {
public:
    using MaskArray = pybind11::array_t<bool, pybind11::array::c_style>;

    TracerRecorder(const MaskArray& solid, double dt, double u_inf, int count, int max_points,
                   int sample_every, int frame_every, int sub, int probe_x, int probe_y,
                   std::uint64_t seed)
        : dt_(dt), u_inf_(u_inf), max_points_(max_points), sample_every_(sample_every),
          frame_every_(frame_every), sub_(sub), probe_x_(probe_x), probe_y_(probe_y), rng_(seed) {
        if (solid.ndim() != 2 || solid.shape(0) < 2 || solid.shape(1) < 2 ||
            solid.shape(0) > std::numeric_limits<int>::max() || solid.shape(1) > std::numeric_limits<int>::max() ||
            !std::isfinite(dt) || dt <= 0.0 || !std::isfinite(u_inf) || count < 0 || max_points < 1 ||
            sample_every < 1 || frame_every < 1 || sub < 1) {
            throw pybind11::value_error("invalid tracer grid, timestep, count or recording cadence");
        }
        nx_ = static_cast<int>(solid.shape(1));
        ny_ = static_cast<int>(solid.shape(0));
        if (probe_x < 0 || probe_x >= nx_ || probe_y < 0 || probe_y >= ny_) {
            throw pybind11::value_error("probe is outside the grid");
        }
        if (nx_ < sub_ || ny_ < sub_) sub_ = 1;
        particles_.resize(count);
        buffer_.resize(static_cast<std::size_t>(count) * max_points_);
        const auto* mask = solid.data();
        for (auto& particle : particles_) {
            for (int attempt = 0; attempt < 50; ++attempt) {
                particle.x = 0.5 + (nx_ - 2) * unit();
                particle.y = 0.5 + (ny_ - 2) * unit();
                if (!blocked(mask, particle.x, particle.y)) break;
            }
        }
    }

    RecordingStep prepare(int nx, int ny, double dt, double u_inf) {
        if (finished_ || nx != nx_ || ny != ny_ || dt != dt_ || u_inf != u_inf_) {
            throw pybind11::value_error("recorder is closed or its simulation parameters changed");
        }
        const int next = steps_ + 1;
        RecordingStep result{this, next % sample_every_ == 0 ? next / sample_every_ - 1 : -1, {}};
        if (next % frame_every_ == 0) {
            pending_ = pybind11::array_t<double>({ny_ / sub_, nx_ / sub_});
            result.frame = {pending_.mutable_data(), sub_, nx_ / sub_, ny_ / sub_};
        }
        return result;
    }

    void advance_range(const double* u, const double* v, const std::uint8_t* mask,
                       int tick, int worker, int workers) noexcept {
        const auto first = particles_.size() * worker / workers;
        const auto last = particles_.size() * (worker + 1) / workers;
        for (auto i = first; i < last; ++i) {
            auto& p = particles_[i];
            const auto initial = sample(u, v, p.x, p.y);
            const double mx = p.x + 0.5 * dt_ * initial[0];
            const double my = p.y + 0.5 * dt_ * initial[1];
            if (!std::isfinite(mx) || !std::isfinite(my)) { p.done = true; continue; }
            const auto middle = sample(u, v, mx, my);
            p.x += dt_ * middle[0];
            p.y += dt_ * middle[1];
            if (!std::isfinite(p.x) || !std::isfinite(p.y)) { p.done = true; continue; }
            const double speed = std::hypot(middle[0], middle[1]);
            ++p.age;
            if (tick >= 0 && p.points < max_points_) {
                if (p.points == 0) p.start = tick;
                buffer_[i * max_points_ + p.points] = {p.x, p.y, speed};
                ++p.points;
            }
            const bool out = p.x < 0.0 || p.y < 0.0 || p.x > nx_ - 1.0 || p.y > ny_ - 1.0;
            const bool stalled = p.age * dt_ > 60.0 && speed < 0.02 * u_inf_;
            p.done = out || stalled || p.points >= max_points_ || blocked(mask, p.x, p.y);
        }
    }

    void complete(const RecordingStep& step, const double* v) {
        if (step.tick >= 0) probe_.push_back(v[static_cast<std::size_t>(probe_y_) * nx_ + probe_x_]);
        if (step.frame.output) frames_.append(std::move(pending_));
        const auto done = std::count_if(particles_.begin(), particles_.end(), [](const auto& p) { return p.done; });
        int rank = 0;
        for (std::size_t i = 0; i < particles_.size(); ++i) {
            auto& p = particles_[i];
            if (!p.done) continue;
            flush_particle(i);
            p.x = 0.5;
            p.y = (rank++ + unit()) / static_cast<double>(done) * (ny_ - 1);
            p.age = 0;
            p.done = false;
        }
        ++steps_;
    }

    std::size_t frame_count() const { return frames_.size(); }

    pybind11::tuple finish() {
        if (!finished_) {
            for (std::size_t i = 0; i < particles_.size(); ++i) flush_particle(i);
            finished_ = true;
        }
        return pybind11::make_tuple(segments_, frames_, probe_);
    }

private:
    struct Particle {
        double x = 0.0, y = 0.0;
        int age = 0, points = 0, start = 0;
        bool done = false;
    };

    double dt_, u_inf_;
    int nx_ = 0, ny_ = 0, max_points_, sample_every_, frame_every_, sub_, probe_x_, probe_y_;
    int steps_ = 0;
    bool finished_ = false;
    std::mt19937_64 rng_;
    std::vector<Particle> particles_;
    std::vector<std::array<double, 3>> buffer_;
    std::vector<double> probe_;
    pybind11::list frames_, segments_;
    pybind11::array_t<double> pending_;

    double unit() { return static_cast<double>(rng_() >> 11) * 0x1.0p-53; }

    template <typename T>
    bool blocked(const T* mask, double x, double y) const noexcept {
        const auto i = static_cast<int>(std::nearbyint(std::clamp(x, 0.0, nx_ - 1.0)));
        const auto j = static_cast<int>(std::nearbyint(std::clamp(y, 0.0, ny_ - 1.0)));
        return mask[static_cast<std::size_t>(j) * nx_ + i] != 0;
    }

    std::array<double, 2> sample(const double* u, const double* v, double x, double y) const noexcept {
        x = std::clamp(x, 0.0, nx_ - 1.0 - 1e-9);
        y = std::clamp(y, 0.0, ny_ - 1.0 - 1e-9);
        const int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
        const int x1 = std::min(x0 + 1, nx_ - 1);
        const auto lo = static_cast<std::size_t>(y0) * nx_, hi = lo + nx_;
        const double sx = x - x0, sy = y - y0;
        const auto interpolate = [&](const double* field) {
            return (1 - sy) * ((1 - sx) * field[lo + x0] + sx * field[lo + x1])
                       + sy * ((1 - sx) * field[hi + x0] + sx * field[hi + x1]);
        };
        return {interpolate(u), interpolate(v)};
    }

    void flush_particle(std::size_t i) {
        auto& p = particles_[i];
        if (p.points > 2) {
            pybind11::array_t<double> points({p.points, 3});
            auto* out = points.mutable_data();
            for (int k = 0; k < p.points; ++k) {
                const auto& point = buffer_[i * max_points_ + k];
                std::copy(point.begin(), point.end(), out + 3 * k);
            }
            segments_.append(pybind11::make_tuple(p.start, std::move(points)));
        }
        p.points = 0;
    }
};

}  // namespace
