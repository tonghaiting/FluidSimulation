#include <immintrin.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "tracer_recorder.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;
namespace {

using Field = py::array_t<double, py::array::c_style>;
using Mask = py::array_t<bool, py::array::c_style>;

#if defined(__clang__)
#define NO_VECTORIZE _Pragma("clang loop vectorize(disable) interleave(disable)")
#elif defined(_MSC_VER)
#define NO_VECTORIZE __pragma(loop(no_vector))
#elif defined(__GNUC__)
#define NO_VECTORIZE _Pragma("GCC unroll 1")
#else
#define NO_VECTORIZE
#endif

#if defined(__GNUC__) && !defined(__clang__)
#define SCALAR_LOOP __attribute__((optimize("no-tree-vectorize")))
#else
#define SCALAR_LOOP
#endif

enum class Kernel { scalar, avx2, rolling };

Kernel parse_kernel(const std::string& name) {
    if (name == "scalar") return Kernel::scalar;
    if (name == "avx2") return Kernel::avx2;
    if (name == "rolling") return Kernel::rolling;
    throw py::value_error("kernel must be scalar, avx2 or rolling");
}

}  // namespace

#include "scheduling.h"

namespace {

struct ProjectionStats {
    int iterations;
    std::optional<double> residual_inf;
    std::optional<bool> converged;
    double div_before;
    double div_after;
    int threads = 1;
    double pressure_ms = 0.0;
};

struct alignas(64) TileStats {
    double div_before = 0.0, div_after = 0.0, peak = 0.0, residual = 0.0;
    bool invalid_advection = false, invalid_velocity = false;
};

struct Span {
    int begin;
    int end;
    bool regular;
};

template <class IsRegular>
std::vector<Span> spans(int width, IsRegular is_regular) {
    std::vector<Span> result;
    for (int x = 0; x < width;) {
        const int begin = x++;
        const bool regular = is_regular(begin);
        while (x < width && is_regular(x) == regular) ++x;
        result.push_back({begin, x, regular});
    }
    return result;
}

struct Rows {
    const double* top;
    const double* mid;
    const double* bottom;
};

struct Velocity {
    double* u;
    double* v;
};

struct VelocityBuffer {
    std::vector<double> u, v;

    Velocity fields(std::size_t size) {
        u.resize(size);
        v.resize(size);
        return {u.data(), v.data()};
    }
};

struct Neighbors {
    double left, right, top, bottom;
    double sum() const { return ((left + right) + top) + bottom; }
};

__m256d neighbor_sum(__m256d left, __m256d right, __m256d top, __m256d bottom) {
    return _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(left, right), top), bottom);
}

// Match NumPy's operation order, including the subtraction of the old iterate.
double correction(double sum, double rhs, double old) {
    return 0.25 * (sum - rhs) - old;
}

struct Residual {
    double scalar = 0;
    __m256d lanes = _mm256_setzero_pd();

    void add(double delta) {
        scalar = std::max(scalar, std::isfinite(delta) ? std::abs(delta)
                                                       : std::numeric_limits<double>::infinity());
    }

    void add(__m256d delta) {
        const auto magnitude = _mm256_andnot_pd(_mm256_set1_pd(-0.0), delta);
        const auto invalid = _mm256_cmp_pd(delta, delta, _CMP_UNORD_Q);
        const auto inf = _mm256_set1_pd(std::numeric_limits<double>::infinity());
        lanes = _mm256_max_pd(lanes, _mm256_blendv_pd(magnitude, inf, invalid));
    }

    double value() const {
        alignas(32) double values[4];
        _mm256_store_pd(values, lanes);
        return 4.0 * std::max({scalar, values[0], values[1], values[2], values[3]});
    }
};

template <bool Track>
void update4(double* dest, const double* rhs, __m256d old, __m256d left, __m256d right,
             __m256d top, __m256d bottom, __m256d omega, Residual& error) {
    const auto sum = neighbor_sum(left, right, top, bottom);
    const auto delta = _mm256_sub_pd(_mm256_mul_pd(_mm256_set1_pd(0.25),
                                                  _mm256_sub_pd(sum, _mm256_loadu_pd(rhs))), old);
    _mm256_storeu_pd(dest, _mm256_add_pd(old, _mm256_mul_pd(omega, delta)));
    if constexpr (Track) error.add(delta);
}

struct Window {
    __m256d prev;
    __m256d mid;

    __m256d left() const {
        const auto cross = _mm256_permute2f128_pd(prev, mid, 0x21);
        return _mm256_shuffle_pd(cross, mid, 0x5);
    }

    __m256d right(__m256d next) const {
        const auto cross = _mm256_permute2f128_pd(mid, next, 0x21);
        return _mm256_shuffle_pd(mid, cross, 0x5);
    }
};

}  // namespace

#include "pressure_multigrid.h"

namespace {

class FluidStepper {
public:
    explicit FluidStepper(const Mask& mask, int multigrid_cycles = 0) : mg_cycles_(multigrid_cycles) {
        if (mg_cycles_ < 0 || mg_cycles_ > 60) throw py::value_error("mg_cycles must be between 0 and 60");
        if (mask.ndim() != 2 || mask.shape(0) < 2 || mask.shape(1) < 2 ||
            mask.shape(0) > std::numeric_limits<int>::max() - 8 ||
            mask.shape(1) > std::numeric_limits<int>::max() - 8) {
            throw py::value_error("solid must be a 2D grid with both dimensions >= 2");
        }
        width_ = static_cast<int>(mask.shape(1));
        height_ = static_cast<int>(mask.shape(0));
        size_ = static_cast<std::size_t>(mask.size());
        solid_.assign(mask.data(), mask.data() + size_);
        div_.resize(size_);
        scratch_.resize(size_);
        row_spans_.resize(height_);
        pair_spans_.resize(height_);
        for (std::size_t i = 0; i < size_; ++i) {
            if (solid_[i]) solid_indices_.push_back(i);
        }
        fluid_count_ = size_ - solid_indices_.size();
        for (int y = 0; y < height_; ++y) {
            row_spans_[y] = spans(width_, [&](int x) { return regular(y, x); });
        }
        for (int y = 1; y + 2 < height_; y += 2) {
            pair_spans_[y] = spans(width_, [&](int x) { return regular(y, x) && regular(y + 1, x); });
        }
        if (mg_cycles_) multigrid_ = std::make_unique<PressureMultigrid>(width_, height_, solid_);
    }

    ProjectionStats project(Field u, Field v, Field p, int max_iterations,
                            std::optional<double> tolerance, double omega, const std::string& kernel) {
        const auto velocity = check_velocity(u, v);
        check_pressure(u, v, p, max_iterations, tolerance, omega);
        auto* pressure = p.mutable_data();
        switch (parse_kernel(kernel)) {
            case Kernel::scalar: return dispatch<Kernel::scalar>(velocity.u, velocity.v, pressure, max_iterations, tolerance, omega);
            case Kernel::avx2: return dispatch<Kernel::avx2>(velocity.u, velocity.v, pressure, max_iterations, tolerance, omega);
            case Kernel::rolling: return dispatch<Kernel::rolling>(velocity.u, velocity.v, pressure, max_iterations, tolerance, omega);
        }
        throw std::logic_error("unreachable pressure kernel");
    }

    void diffuse(Field u, Field v, double dt, double nu, int iterations, const std::string& kernel);

    ProjectionStats step(Field u, Field v, Field p, double dt, double u_inf, double nu,
                         double vorticity_gain, int max_iterations, std::optional<double> tolerance,
                         double omega, const std::string& kernel, int threads, int tile_rows,
                         const std::string& schedule, int pressure_halo);
    ProjectionStats step_and_move_particles(Field u, Field v, Field p, TracerRecorder& recorder,
                                            double dt, double u_inf, double nu, double vorticity_gain,
                                            int max_iterations, std::optional<double> tolerance, double omega,
                                            const std::string& kernel, int threads, int tile_rows,
                                            const std::string& schedule, int pressure_halo);

    py::list schedule_profile() const { return schedule_.profile(); }

private:
    Velocity check_velocity(Field& u, Field& v) const {
        check_field(u, "u");
        check_field(v, "v");
        if (overlap(u, v)) throw py::value_error("u and v must not overlap");
        return {u.mutable_data(), v.mutable_data()};
    }

    void check_pressure(const Field& u, const Field& v, const Field& p, int max_iterations,
                        std::optional<double> tolerance, double omega) const {
        check_field(p, "p");
        if (overlap(u, p) || overlap(v, p)) {
            throw py::value_error("u, v and p must not overlap");
        }
        if (max_iterations < 1 || max_iterations > 60) {
            throw py::value_error("max_iterations must be between 1 and 60");
        }
        if (tolerance && (!std::isfinite(*tolerance) || *tolerance < 0.0)) {
            throw py::value_error("tolerance must be finite and nonnegative");
        }
        if (!std::isfinite(omega)) throw py::value_error("omega must be finite");

    }

    int width_ = 0, height_ = 0;
    std::size_t size_ = 0, fluid_count_ = 0;
    std::vector<std::uint8_t> solid_;
    std::vector<std::size_t> solid_indices_;
    std::vector<double> div_, scratch_;
    VelocityBuffer velocity_a_, velocity_b_;
    std::vector<TileStats> tile_stats_;
    std::vector<std::vector<double>> pressure_tiles_;
    WorkSchedule schedule_;
    std::vector<std::vector<Span>> row_spans_, pair_spans_;
    const int mg_cycles_;
    std::unique_ptr<PressureMultigrid> multigrid_;
    std::vector<double> mg_peaks_;

    std::size_t row(int y) const { return static_cast<std::size_t>(y) * width_; }

    bool regular(int y, int x) const {
        if (y == 0 || y == height_ - 1 || x == 0 || x == width_ - 1) return false;
        const auto i = row(y) + x;
        return !(solid_[i] || solid_[i - 1] || solid_[i + 1] ||
                 solid_[i - width_] || solid_[i + width_]);
    }

    Rows rows(const double* source, int y, int origin = 0) const {
        return {source + row(std::max(y - 1, 0) - origin), source + row(y - origin),
                source + row(std::min(y + 1, height_ - 1) - origin)};
    }

    template <bool SolidDirichlet = false>
    Neighbors neighbors(Rows field, int y, int x) const {
        const auto i = row(y) + x;
        const double old = field.mid[x];
        // The outer domain uses Neumann. Diffusion uses zero velocity on solid faces.
        const double wall = SolidDirichlet ? 0.0 : old;
        return {x == 0 ? old : (solid_[i - 1] ? wall : field.mid[x - 1]),
                x == width_ - 1 ? old : (solid_[i + 1] ? wall : field.mid[x + 1]),
                y == 0 ? old : (solid_[i - width_] ? wall : field.top[x]),
                y == height_ - 1 ? old : (solid_[i + width_] ? wall : field.bottom[x])};
    }

    void check_field(const Field& field, const char* name) const {
        if (field.ndim() != 2 || field.shape(0) != height_ || field.shape(1) != width_ ||
            !field.writeable() || reinterpret_cast<std::uintptr_t>(field.data()) % alignof(double) != 0) {
            throw py::value_error(std::string(name) + " must be a writable, aligned float64 grid matching solid");
        }
    }

    bool overlap(const Field& a, const Field& b) const {
        const auto x = reinterpret_cast<std::uintptr_t>(a.data());
        const auto y = reinterpret_cast<std::uintptr_t>(b.data());
        return std::max(x, y) - std::min(x, y) < size_ * sizeof(double);
    }

    template <Kernel Mode, bool Store>
    SCALAR_LOOP double divergence_sum(const double* u, const double* v, int first, int last) {
        double sum = 0.0;
        auto sum4 = _mm256_setzero_pd();
        const auto half = _mm256_set1_pd(0.5);
        for (int y = first; y < last; ++y) {
            const auto offset = row(y);
            const double* line = u + offset;
            const auto vr = rows(v, y);
            for (const auto& span : row_spans_[y]) {
                int x = span.begin;
                if constexpr (Mode != Kernel::scalar) {
                    if (span.regular) {
                        for (; x + 4 <= span.end; x += 4) {
                            const auto dx = _mm256_sub_pd(_mm256_loadu_pd(line + x + 1), _mm256_loadu_pd(line + x - 1));
                            const auto dy = _mm256_sub_pd(_mm256_loadu_pd(vr.bottom + x), _mm256_loadu_pd(vr.top + x));
                            const auto d = _mm256_add_pd(_mm256_mul_pd(half, dx), _mm256_mul_pd(half, dy));
                            if constexpr (Store) _mm256_storeu_pd(div_.data() + offset + x, d);
                            sum4 = _mm256_add_pd(sum4, _mm256_mul_pd(d, d));
                        }
                    }
                }
                NO_VECTORIZE
                for (; x < span.end; ++x) {
                    const auto i = offset + x;
                    if (solid_[i]) {
                        if constexpr (Store) div_[i] = 0.0;
                        continue;
                    }
                    const double d = 0.5 * (line[std::min(x + 1, width_ - 1)] - line[std::max(x - 1, 0)]) +
                                     0.5 * (vr.bottom[x] - vr.top[x]);
                    if constexpr (Store) div_[i] = d;
                    sum += d * d;
                }
            }
        }
        alignas(32) double lanes[4];
        _mm256_store_pd(lanes, sum4);
        for (const double value : lanes) sum += value;
        return sum;
    }

    double rms_divergence(double sum) const {
        return fluid_count_ ? std::sqrt(sum / static_cast<double>(fluid_count_))
                            : std::numeric_limits<double>::quiet_NaN();
    }

    template <bool Track>
    SCALAR_LOOP void sweep_scalar(Rows r, int y, double* dest, const double* rhs, int begin, int end,
                                  bool is_regular, double omega, Residual& error) const {
        if (is_regular) {
            NO_VECTORIZE
            for (int x = begin; x < end; ++x) {
                const auto sum = ((r.mid[x - 1] + r.mid[x + 1]) + r.top[x]) + r.bottom[x];
                const double delta = correction(sum, rhs[x], r.mid[x]);
                dest[x] = r.mid[x] + omega * delta;
                if constexpr (Track) error.add(delta);
            }
            return;
        }
        const auto offset = row(y);
        NO_VECTORIZE
        for (int x = begin; x < end; ++x) {
            if (x == width_ - 1) {
                dest[x] = 0.0;
            } else if (solid_[offset + x]) {
                dest[x] = r.mid[x];
            } else {
                const double delta = correction(neighbors(r, y, x).sum(), rhs[x], r.mid[x]);
                dest[x] = r.mid[x] + omega * delta;
                if constexpr (Track) error.add(delta);
            }
        }
    }

    template <bool Vector, bool Track>
    void sweep_row(const double* src, double* dest, int y, double omega, Residual& error,
                   int source_origin, int dest_origin) const {
        const auto r = rows(src, y, source_origin);
        const double* rhs = div_.data() + row(y);
        auto* out = dest + row(y - dest_origin);
        const auto w = _mm256_set1_pd(omega);
        for (const auto& span : row_spans_[y]) {
            int x = span.begin;
            if constexpr (Vector) {
                if (span.regular) {
                    auto block = [&](int i) {
                        update4<Track>(out + i, rhs + i, _mm256_loadu_pd(r.mid + i),
                                       _mm256_loadu_pd(r.mid + i - 1), _mm256_loadu_pd(r.mid + i + 1),
                                       _mm256_loadu_pd(r.top + i), _mm256_loadu_pd(r.bottom + i), w, error);
                    };
                    for (; x + 8 <= span.end; x += 8) {
                        block(x);
                        block(x + 4);
                    }
                    if (x + 4 <= span.end) {
                        block(x);
                        x += 4;
                    }
                }
            }
            sweep_scalar<Track>(r, y, out, rhs, x, span.end, span.regular, omega, error);
        }
    }

    template <bool Track>
    void sweep_pair(const double* src, double* dest, int y, double omega, Residual& error,
                    int source_origin, int dest_origin) const {
        const auto r = rows(src, y, source_origin);
        const auto s = rows(src, y + 1, source_origin);
        const auto* rhs = div_.data() + row(y);
        auto* out = dest + row(y - dest_origin);
        const auto w = _mm256_set1_pd(omega);
        for (const auto& span : pair_spans_[y]) {
            int x = span.begin;
            if (span.regular && x + 4 <= span.end) {
                Window upper{_mm256_set1_pd(r.mid[x - 1]), _mm256_loadu_pd(r.mid + x)};
                Window lower{_mm256_set1_pd(s.mid[x - 1]), _mm256_loadu_pd(s.mid + x)};
                auto update_pair = [&](const __m256d next_upper, const __m256d next_lower) {
                    // The two center vectors double as each other's vertical neighbors.
                    update4<Track>(out + x, rhs + x, upper.mid, upper.left(), upper.right(next_upper),
                                   _mm256_loadu_pd(r.top + x), lower.mid, w, error);
                    update4<Track>(out + width_ + x, rhs + width_ + x, lower.mid,
                                   lower.left(), lower.right(next_lower), upper.mid,
                                   _mm256_loadu_pd(s.bottom + x), w, error);
                    upper = {upper.mid, next_upper};
                    lower = {lower.mid, next_lower};
                };
                for (; x + 8 <= span.end; x += 4) {
                    update_pair(_mm256_loadu_pd(r.mid + x + 4), _mm256_loadu_pd(s.mid + x + 4));
                }
                // The last block only needs the right-hand lane. Never read past its row.
                update_pair(_mm256_set1_pd(r.mid[x + 4]), _mm256_set1_pd(s.mid[x + 4]));
                x += 4;
            }
            sweep_scalar<Track>(r, y, out, rhs, x, span.end, span.regular, omega, error);
            sweep_scalar<Track>(s, y + 1, out + width_, rhs + width_, x, span.end, span.regular, omega, error);
        }
    }

    template <Kernel Mode, bool Track>
    void sweep(const double* src, double* dest, double omega, Residual& error,
               int first, int last, int source_origin = 0, int dest_origin = 0) const {
        if constexpr (Mode == Kernel::rolling) {
            int y = first;
            if (y < last && y % 2 == 0) {
                sweep_row<true, Track>(src, dest, y++, omega, error, source_origin, dest_origin);
            }
            for (; y + 1 < last && y + 2 < height_; y += 2) {
                sweep_pair<Track>(src, dest, y, omega, error, source_origin, dest_origin);
            }
            for (; y < last; ++y) sweep_row<true, Track>(src, dest, y, omega, error, source_origin, dest_origin);
        } else {
            for (int y = first; y < last; ++y) {
                sweep_row<Mode == Kernel::avx2, Track>(src, dest, y, omega, error, source_origin, dest_origin);
            }
        }
    }

    template <Kernel Mode, int Halo>
    void pressure_tile(const double* source, double* dest, double omega, int first, int last,
                       int remaining, std::vector<double>& local) const;

    using PressureTile = void (FluidStepper::*)(const double*, double*, double, int, int, int,
                                                std::vector<double>&) const;

    template <Kernel Mode> static PressureTile pressure_tile_for(int halo);

    double final_residual(const double* p, int first, int last) const {
        Residual error;
        for (int y = first; y < last; ++y) {
            const auto r = rows(p, y);
            const auto offset = row(y);
            for (int x = 0; x < width_ - 1; ++x) {
                if (!solid_[offset + x]) {
                    error.add(correction(neighbors(r, y, x).sum(), div_[offset + x], r.mid[x]));
                }
            }
        }
        return error.value();
    }

    template <Kernel Mode>
    SCALAR_LOOP void subtract_gradient(double* u, double* v, const double* p, int first, int last) const {
        const auto half = _mm256_set1_pd(0.5);
        for (int y = first; y < last; ++y) {
            const auto r = rows(p, y);
            const auto offset = row(y);
            auto* ux = u + offset;
            auto* vy = v + offset;
            for (const auto& span : row_spans_[y]) {
                int x = span.begin;
                if constexpr (Mode != Kernel::scalar) {
                    if (span.regular) {
                        for (; x + 4 <= span.end; x += 4) {
                            const auto dx = _mm256_sub_pd(_mm256_loadu_pd(r.mid + x + 1), _mm256_loadu_pd(r.mid + x - 1));
                            const auto dy = _mm256_sub_pd(_mm256_loadu_pd(r.bottom + x), _mm256_loadu_pd(r.top + x));
                            _mm256_storeu_pd(ux + x, _mm256_sub_pd(_mm256_loadu_pd(ux + x), _mm256_mul_pd(half, dx)));
                            _mm256_storeu_pd(vy + x, _mm256_sub_pd(_mm256_loadu_pd(vy + x), _mm256_mul_pd(half, dy)));
                        }
                    }
                }
                NO_VECTORIZE
                for (; x < span.end; ++x) {
                    if (solid_[offset + x]) {
                        ux[x] = vy[x] = 0.0;
                    } else {
                        const auto n = neighbors(r, y, x);
                        ux[x] -= 0.5 * (n.right - n.left);
                        vy[x] -= 0.5 * (n.bottom - n.top);
                    }
                }
            }
        }
    }

    template <Kernel Mode, bool Track>
    ProjectionStats solve(double* u, double* v, double* p, int limit, double tol, double omega) {
        const double before = rms_divergence(divergence_sum<Mode, true>(u, v, 0, height_));
        double* src = p;
        double* dest = scratch_.data();
        int completed = 0;
        std::optional<double> residual;
        std::optional<bool> converged;
        const auto start = std::chrono::steady_clock::now();
        for (; completed < limit; ++completed) {
            Residual error;
            sweep<Mode, Track>(src, dest, omega, error, 0, height_);
            if constexpr (Track) {
                // The fused residual measures src. Keep that iterate if it meets tolerance.
                // The first committed sweep establishes the zero-pressure outlet.
                const double measured = error.value();
                if (completed > 0 && measured <= tol) {
                    residual = measured;
                    break;
                }
            }
            std::swap(src, dest);
        }
        const double jacobi_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        if constexpr (Track) {
            if (!residual) residual = final_residual(src, 0, height_);
            converged = *residual <= tol;
        }
        if (src != p) std::copy_n(src, size_, p);
        subtract_gradient<Mode>(u, v, p, 0, height_);
        return {completed, residual, converged, before, rms_divergence(divergence_sum<Mode, false>(u, v, 0, height_)),
                1, jacobi_ms};
    }

    template <Kernel Mode>
    ProjectionStats dispatch(double* u, double* v, double* p, int limit,
                             std::optional<double> tolerance, double omega) {
        if (multigrid_) {
            const auto before = divergence_sum<Mode, true>(u, v, 0, height_);
            prepare_multigrid(1, 16);
            const auto start = std::chrono::steady_clock::now();
            const auto [cycles, residual] = multigrid_pressure<Mode>(p, tolerance, 0, 1, 16, {0, 1, 1});
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            subtract_gradient<Mode>(u, v, p, 0, height_);
            return {cycles, residual, tolerance ? std::optional<bool>(*residual <= *tolerance) : std::nullopt,
                    rms_divergence(before), rms_divergence(divergence_sum<Mode, false>(u, v, 0, height_)), 1, ms};
        }
        if (tolerance) return solve<Mode, true>(u, v, p, limit, *tolerance, omega);
        return solve<Mode, false>(u, v, p, limit, 0.0, omega);
    }

    void prepare_multigrid(int threads, int tile_rows);
    template <Kernel Mode> std::pair<int, std::optional<double>> multigrid_pressure(
        double* pressure, std::optional<double> tolerance, int worker, int threads, int tile_rows,
        PressureMultigrid::Partition partition);
    template <bool Vector> void restrict_pressure(const double* p, int first, int last);

    void clear_solid(Velocity velocity) const;
    void copy_velocity(Velocity source, Velocity dest) const;
    void apply_velocity_boundary(Velocity velocity, double u_inf) const;

    template <bool Vector> void diffusion_sweep(Velocity old, Velocity rhs, Velocity next,
                                                double a, double inverse, int first, int last) const;
    template <bool Vector> void diffuse_velocity(Velocity rhs, Velocity output, Velocity spare,
                                                 double a, int count) const;
    template <bool Vector> bool advect_velocity(Velocity old, Velocity next, double dt, int first, int last) const;
    template <bool Vector> void apply_confinement(Velocity velocity, double* vorticity, Velocity force,
                                                  double u_inf, double gain) const;
    template <bool Vector> void compute_vorticity(Velocity velocity, double* out, int first, int last) const;
    template <bool Vector> void capture_vorticity(Velocity velocity, double* temporary, FrameCapture frame,
                                                   int first, int last) const;
    template <bool Vector> double confinement_force(const double* vorticity, Velocity force,
                                                    int first, int last) const;
    template <bool Vector> void add_force(Velocity velocity, Velocity force, double scale,
                                          std::size_t first, std::size_t last) const;
    template <bool Vector> bool finite_velocity(Velocity velocity, std::size_t first, std::size_t last) const;
    ProjectionStats perform_step(Field& u, Field& v, Field& p, double dt, double u_inf, double nu,
                                 double gain, int limit, std::optional<double> tolerance, double omega,
                                 const std::string& kernel, int threads, int tile_rows,
                                 const std::string& schedule, int pressure_halo, RecordingStep recording);
    template <Kernel Mode> ProjectionStats run_step(Velocity velocity, double* pressure, double dt,
                                                    double u_inf, double nu, double gain, int limit,
                                                    std::optional<double> tolerance, double omega,
                                                    RecordingStep recording);
    template <Kernel Mode, bool Track> ProjectionStats run_parallel_step(
        Velocity velocity, double* pressure, double dt, double u_inf, double nu, double gain,
        int limit, double tolerance, double omega, int threads, int tile_rows, Schedule schedule, int pressure_halo,
        RecordingStep recording);
    template <Kernel Mode> ProjectionStats step_with_kernel(
        Velocity velocity, double* pressure, double dt, double u_inf, double nu, double gain,
        int limit, std::optional<double> tolerance, double omega, int threads, int tile_rows, Schedule schedule,
        int pressure_halo,
        RecordingStep recording);
};

}  // namespace

#include "velocity_kernels.h"
#include "multigrid_step.h"
#include "parallel_step.h"

PYBIND11_MODULE(_pressure_cpu, m) {
    m.doc() = "Float64 fluid solver using AVX2 and OpenMP";
    py::class_<TracerRecorder>(m, "TracerRecorder")
        .def(py::init<const Mask&, double, double, int, int, int, int, int, int, int, std::uint64_t>(),
             py::arg("solid").noconvert(), py::arg("dt"), py::arg("u_inf"), py::arg("count"),
             py::arg("max_points"), py::arg("record_every"), py::arg("frame_every"), py::arg("sub"),
             py::arg("probe_x"), py::arg("probe_y"), py::arg("seed"))
        .def_property_readonly("frame_count", &TracerRecorder::frame_count)
        .def("finish", &TracerRecorder::finish);
    py::class_<ProjectionStats>(m, "ProjectionStats")
        .def_readonly("iterations", &ProjectionStats::iterations)
        .def_readonly("residual_inf", &ProjectionStats::residual_inf)
        .def_readonly("converged", &ProjectionStats::converged)
        .def_readonly("div_before", &ProjectionStats::div_before)
        .def_readonly("div_after", &ProjectionStats::div_after)
        .def_readonly("threads", &ProjectionStats::threads)
        .def_readonly("pressure_ms", &ProjectionStats::pressure_ms)
        .def_readonly("jacobi_ms", &ProjectionStats::pressure_ms);
    py::class_<FluidStepper>(m, "FluidStepper")
        .def(py::init<const Mask&, int>(), py::arg("solid").noconvert(), py::arg("mg_cycles") = 0)
        .def("project", &FluidStepper::project,
             py::arg("u").noconvert(), py::arg("v").noconvert(), py::arg("p").noconvert(),
             py::arg("max_iterations") = 60, py::arg("tolerance") = py::none(),
             py::arg("omega") = 1.0, py::arg("kernel") = "rolling",
             "Project three writable, C-contiguous float64 arrays in place.")
        .def("diffuse", &FluidStepper::diffuse, py::arg("u").noconvert(), py::arg("v").noconvert(),
             py::arg("dt"), py::arg("nu"), py::arg("iterations") = 15, py::arg("kernel") = "rolling",
             "Diffuse both velocity components in place.")
        .def("step", &FluidStepper::step,
             py::arg("u").noconvert(), py::arg("v").noconvert(), py::arg("p").noconvert(),
             py::arg("dt"), py::arg("u_inf"), py::arg("nu"), py::arg("vorticity_gain"),
             py::arg("max_iterations") = 60, py::arg("tolerance") = py::none(),
             py::arg("omega") = 1.0, py::arg("kernel") = "rolling",
             py::arg("threads") = 1, py::arg("tile_rows") = 8,
             py::arg("schedule") = "dynamic", py::arg("pressure_halo") = 1,
             "Run a full physics step, updating velocity and pressure in place.")
        .def("step_and_move_particles", &FluidStepper::step_and_move_particles,
             py::arg("u").noconvert(), py::arg("v").noconvert(), py::arg("p").noconvert(), py::arg("recorder"),
             py::arg("dt"), py::arg("u_inf"), py::arg("nu"), py::arg("vorticity_gain"),
             py::arg("max_iterations") = 60, py::arg("tolerance") = py::none(),
             py::arg("omega") = 1.0, py::arg("kernel") = "rolling",
             py::arg("threads") = 1, py::arg("tile_rows") = 8, py::arg("schedule") = "dynamic",
             py::arg("pressure_halo") = 1,
             "Advance physics, tracers and replay sampling in one native call.")
        .def_property_readonly("schedule_profile", &FluidStepper::schedule_profile);
    m.attr("PressureProjector") = m.attr("FluidStepper");
}
