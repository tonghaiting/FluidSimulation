#pragma once

#include <immintrin.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

// Included by pressure_cpu.cpp after FluidStepper is declared.
namespace {

__m256d abs4(__m256d x) {
    return _mm256_andnot_pd(_mm256_set1_pd(-0.0), x);
}

__m256d hypot4(__m256d x, __m256d y) {
    const auto largest = _mm256_max_pd(abs4(x), abs4(y));
    const auto tiny = _mm256_and_pd(_mm256_cmp_pd(largest, _mm256_set1_pd(1e-150), _CMP_LT_OQ),
                                    _mm256_cmp_pd(largest, _mm256_setzero_pd(), _CMP_GT_OQ));
    const auto large = _mm256_cmp_pd(largest, _mm256_set1_pd(1e150), _CMP_GT_OQ);
    const auto unordered = _mm256_cmp_pd(x, y, _CMP_UNORD_Q);
    if (_mm256_movemask_pd(_mm256_or_pd(_mm256_or_pd(tiny, large), unordered))) {
        alignas(32) double xs[4], ys[4];
        _mm256_store_pd(xs, x);
        _mm256_store_pd(ys, y);
        for (int lane = 0; lane < 4; ++lane) xs[lane] = std::hypot(xs[lane], ys[lane]);
        return _mm256_load_pd(xs);
    }
    return _mm256_sqrt_pd(_mm256_fmadd_pd(x, x, _mm256_mul_pd(y, y)));
}

void FluidStepper::clear_solid(Velocity velocity) const {
    for (const auto index : solid_indices_) {
        velocity.u[index] = 0.0;
        velocity.v[index] = 0.0;
    }
}

void FluidStepper::copy_velocity(Velocity source, Velocity dest) const {
    std::copy_n(source.u, size_, dest.u);
    std::copy_n(source.v, size_, dest.v);
}

void FluidStepper::apply_velocity_boundary(Velocity velocity, double u_inf) const {
    for (int y = 0; y < height_; ++y) {
        auto* u = velocity.u + row(y);
        auto* v = velocity.v + row(y);
        u[0] = u_inf;
        v[0] = 0.0;
        u[width_ - 1] = u[width_ - 2];
        v[width_ - 1] = v[width_ - 2];
    }
    std::copy_n(velocity.u + width_, width_, velocity.u);
    std::fill_n(velocity.v, width_, 0.0);
    std::copy_n(velocity.u + row(height_ - 2), width_, velocity.u + row(height_ - 1));
    std::copy_n(velocity.v + row(height_ - 2), width_, velocity.v + row(height_ - 1));
    clear_solid(velocity);
}

__m256d diffusion_update4(Rows values, const double* rhs, int x, __m256d a, __m256d inverse) {
    const auto sum = neighbor_sum(_mm256_loadu_pd(values.mid + x - 1),
                                  _mm256_loadu_pd(values.mid + x + 1),
                                  _mm256_loadu_pd(values.top + x), _mm256_loadu_pd(values.bottom + x));
    return _mm256_mul_pd(_mm256_fmadd_pd(a, sum, _mm256_loadu_pd(rhs + x)), inverse);
}

template <bool Vector>
SCALAR_LOOP void FluidStepper::diffusion_sweep(Velocity old, Velocity rhs, Velocity next,
                                             double a, double inverse, int first, int last) const {
    const auto av = _mm256_set1_pd(a);
    const auto iv = _mm256_set1_pd(inverse);
    for (int y = first; y < last; ++y) {
        const auto offset = row(y);
        const auto u = rows(old.u, y);
        const auto v = rows(old.v, y);
        const auto* u_rhs = rhs.u + offset;
        const auto* v_rhs = rhs.v + offset;
        auto* u_next = next.u + offset;
        auto* v_next = next.v + offset;
        for (const auto& span : row_spans_[y]) {
            int x = span.begin;
            if (span.regular) {
                if constexpr (Vector) {
                    auto block = [&](int i) {
                        _mm256_storeu_pd(u_next + i, diffusion_update4(u, u_rhs, i, av, iv));
                        _mm256_storeu_pd(v_next + i, diffusion_update4(v, v_rhs, i, av, iv));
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
                NO_VECTORIZE
                for (; x < span.end; ++x) {
                    const double u_sum = ((u.mid[x - 1] + u.mid[x + 1]) + u.top[x]) + u.bottom[x];
                    const double v_sum = ((v.mid[x - 1] + v.mid[x + 1]) + v.top[x]) + v.bottom[x];
                    u_next[x] = (u_rhs[x] + a * u_sum) * inverse;
                    v_next[x] = (v_rhs[x] + a * v_sum) * inverse;
                }
            } else {
                for (; x < span.end; ++x) {
                    if (solid_[offset + x]) {
                        u_next[x] = v_next[x] = 0.0;
                        continue;
                    }
                    u_next[x] = (u_rhs[x] + a * neighbors<true>(u, y, x).sum()) * inverse;
                    v_next[x] = (v_rhs[x] + a * neighbors<true>(v, y, x).sum()) * inverse;
                }
            }
        }
    }
}

template <bool Vector>
void FluidStepper::diffuse_velocity(Velocity rhs, Velocity output, Velocity spare, double a, int count) const {
    const double inverse = 1.0 / (1.0 + 4.0 * a);
    auto current = rhs;
    // Choose the starting destination by parity so the final pass lands directly in output.
    auto next = count % 2 ? output : spare;
    auto alternate = count % 2 ? spare : output;
    for (int iteration = 0; iteration < count; ++iteration) {
        diffusion_sweep<Vector>(current, rhs, next, a, inverse, 0, height_);
        current = next;
        std::swap(next, alternate);
    }
}

void FluidStepper::diffuse(Field u, Field v, double dt, double nu, int iterations, const std::string& kernel) {
    const auto velocity = check_velocity(u, v);
    if (!std::isfinite(dt) || dt < 0.0 || !std::isfinite(nu) || iterations < 1) {
        throw py::value_error("diffusion requires finite nu, nonnegative finite dt and positive iterations");
    }
    const auto mode = parse_kernel(kernel);
    if (nu <= 0.0) return;
    const auto output = velocity_a_.fields(size_);
    const auto spare = velocity_b_.fields(size_);
    if (mode == Kernel::scalar) diffuse_velocity<false>(velocity, output, spare, nu * dt, iterations);
    else diffuse_velocity<true>(velocity, output, spare, nu * dt, iterations);
    copy_velocity(output, velocity);
}

double interpolate(const double* field, std::size_t top, std::size_t bottom,
                   int x0, int x1, double sx, double sy) {
    const double low = (1.0 - sx) * field[top + x0] + sx * field[top + x1];
    const double high = (1.0 - sx) * field[bottom + x0] + sx * field[bottom + x1];
    return (1.0 - sy) * low + sy * high;
}

struct BilinearWeights {
    __m128i low_left, low_right, high_left, high_right;
    __m256d sx, sy, one_minus_sx, one_minus_sy;

    __m256d interpolate(const double* field) const {
        const auto low = _mm256_fmadd_pd(sx, _mm256_i32gather_pd(field, low_right, 8),
                                        _mm256_mul_pd(one_minus_sx, _mm256_i32gather_pd(field, low_left, 8)));
        const auto high = _mm256_fmadd_pd(sx, _mm256_i32gather_pd(field, high_right, 8),
                                         _mm256_mul_pd(one_minus_sx, _mm256_i32gather_pd(field, high_left, 8)));
        return _mm256_fmadd_pd(sy, high, _mm256_mul_pd(one_minus_sy, low));
    }
};

template <bool Vector>
SCALAR_LOOP bool FluidStepper::advect_velocity(Velocity old, Velocity next, double dt, int first, int last) const {
    const double max_x = width_ - 1.0 - 1e-9;
    const double max_y = height_ - 1.0 - 1e-9;
    const auto zero = _mm256_setzero_pd();
    const auto one = _mm256_set1_pd(1.0);
    const auto step = _mm256_set1_pd(dt);
    const auto stride = _mm_set1_epi32(width_);
    const auto int_one = _mm_set1_epi32(1);
    for (int y = first; y < last; ++y) {
        const auto offset = row(y);
        int x = 0;
        if constexpr (Vector) {
            if (size_ <= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                const auto y_grid = _mm256_set1_pd(y);
                auto x_grid = _mm256_setr_pd(0, 1, 2, 3);
                for (; x + 4 <= width_; x += 4) {
                    const auto i = offset + x;
                    const auto back_x = _mm256_fnmadd_pd(step, _mm256_loadu_pd(old.u + i), x_grid);
                    const auto back_y = _mm256_fnmadd_pd(step, _mm256_loadu_pd(old.v + i), y_grid);
                    if (_mm256_movemask_pd(_mm256_cmp_pd(back_x, back_y, _CMP_UNORD_Q))) return false;
                    const auto xc = _mm256_min_pd(_mm256_set1_pd(max_x), _mm256_max_pd(zero, back_x));
                    const auto yc = _mm256_min_pd(_mm256_set1_pd(max_y), _mm256_max_pd(zero, back_y));
                    const auto x0 = _mm256_cvttpd_epi32(xc);
                    const auto y0 = _mm256_cvttpd_epi32(yc);
                    const auto x1 = _mm_min_epi32(_mm_add_epi32(x0, int_one), _mm_set1_epi32(width_ - 1));
                    const auto y1 = _mm_min_epi32(_mm_add_epi32(y0, int_one), _mm_set1_epi32(height_ - 1));
                    const auto low = _mm_mullo_epi32(y0, stride);
                    const auto high = _mm_mullo_epi32(y1, stride);
                    const auto sx = _mm256_sub_pd(xc, _mm256_cvtepi32_pd(x0));
                    const auto sy = _mm256_sub_pd(yc, _mm256_cvtepi32_pd(y0));
                    const BilinearWeights weights{_mm_add_epi32(low, x0), _mm_add_epi32(low, x1),
                                                  _mm_add_epi32(high, x0), _mm_add_epi32(high, x1),
                                                  sx, sy, _mm256_sub_pd(one, sx), _mm256_sub_pd(one, sy)};
                    _mm256_storeu_pd(next.u + i, weights.interpolate(old.u));
                    _mm256_storeu_pd(next.v + i, weights.interpolate(old.v));
                    x_grid = _mm256_add_pd(x_grid, _mm256_set1_pd(4));
                }
            }
        }
        NO_VECTORIZE
        for (; x < width_; ++x) {
            const auto i = offset + x;
            const double xc = std::clamp(x - dt * old.u[i], 0.0, max_x);
            const double yc = std::clamp(y - dt * old.v[i], 0.0, max_y);
            if (std::isnan(xc) || std::isnan(yc)) return false;
            const int x0 = static_cast<int>(xc), y0 = static_cast<int>(yc);
            const int x1 = std::min(x0 + 1, width_ - 1);
            const auto low = row(y0), high = row(std::min(y0 + 1, height_ - 1));
            next.u[i] = interpolate(old.u, low, high, x0, x1, xc - x0, yc - y0);
            next.v[i] = interpolate(old.v, low, high, x0, x1, xc - x0, yc - y0);
        }
    }
    return true;
}

template <bool Vector>
SCALAR_LOOP void FluidStepper::compute_vorticity(Velocity velocity, double* out, int first, int last) const {
    const auto half = _mm256_set1_pd(0.5);
    for (int y = first; y < last; ++y) {
        const auto offset = row(y);
        const auto u = rows(velocity.u, y);
        const double* v = velocity.v + offset;
        for (const auto& span : row_spans_[y]) {
            int x = span.begin;
            if constexpr (Vector) {
                if (span.regular) {
                    for (; x + 4 <= span.end; x += 4) {
                        const auto dx = _mm256_sub_pd(_mm256_loadu_pd(v + x + 1), _mm256_loadu_pd(v + x - 1));
                        const auto dy = _mm256_sub_pd(_mm256_loadu_pd(u.bottom + x), _mm256_loadu_pd(u.top + x));
                        _mm256_storeu_pd(out + offset + x, _mm256_sub_pd(_mm256_mul_pd(half, dx),
                                                                       _mm256_mul_pd(half, dy)));
                    }
                }
            }
            NO_VECTORIZE
            for (; x < span.end; ++x) {
                out[offset + x] = solid_[offset + x] ? 0.0 :
                    0.5 * (v[std::min(x + 1, width_ - 1)] - v[std::max(x - 1, 0)]) -
                    0.5 * (u.bottom[x] - u.top[x]);
            }
        }
    }
}

template <bool Vector>
void FluidStepper::capture_vorticity(Velocity velocity, double* temporary, FrameCapture frame,
                                      int first, int last) const {
    if (!frame.output) return;
    if (frame.sub == 1) {
        compute_vorticity<Vector>(velocity, frame.output, first, last);
        return;
    }
    // Give each downsampled row to the tile that owns its first source row.
    const int begin = std::min(frame.height, first / frame.sub + (first % frame.sub != 0));
    const int end = std::min(frame.height, last / frame.sub + (last % frame.sub != 0));
    if (begin == end) return;
    compute_vorticity<Vector>(velocity, temporary, begin * frame.sub, end * frame.sub);
    const double divisor = static_cast<double>(frame.sub) * frame.sub;
    for (int y = begin; y < end; ++y) {
        for (int x = 0; x < frame.width; ++x) {
            double sum = 0.0;
            for (int j = 0; j < frame.sub; ++j) {
                const auto offset = row(y * frame.sub + j) + x * frame.sub;
                for (int i = 0; i < frame.sub; ++i) sum += temporary[offset + i];
            }
            frame.output[static_cast<std::size_t>(y) * frame.width + x] = sum / divisor;
        }
    }
}

template <bool Vector>
SCALAR_LOOP double FluidStepper::confinement_force(const double* vorticity, Velocity force,
                                                 int first, int last) const {
    const auto half = _mm256_set1_pd(0.5);
    const auto neg_half = _mm256_set1_pd(-0.5);
    const auto epsilon = _mm256_set1_pd(1e-12);
    const auto one = _mm256_set1_pd(1.0);
    auto peak4 = _mm256_setzero_pd();
    double peak = 0.0;
    for (int y = first; y < last; ++y) {
        const auto w = rows(vorticity, y);
        const auto offset = row(y);
        int x = 0;
        if constexpr (Vector) {
            // Replicate only the edge cells. Interior loads work across solid boundaries as in NumPy.
            x = 1;
            for (; x + 4 < width_; x += 4) {
                const auto gx = _mm256_mul_pd(neg_half, _mm256_sub_pd(abs4(_mm256_loadu_pd(w.mid + x + 1)),
                                                                     abs4(_mm256_loadu_pd(w.mid + x - 1))));
                const auto gy = _mm256_mul_pd(half, _mm256_sub_pd(abs4(_mm256_loadu_pd(w.bottom + x)),
                                                                 abs4(_mm256_loadu_pd(w.top + x))));
                const auto norm = hypot4(gx, gy);
                const auto inv = _mm256_div_pd(one, _mm256_add_pd(norm, epsilon));
                const auto curl = _mm256_loadu_pd(w.mid + x);
                _mm256_storeu_pd(force.u + offset + x, _mm256_mul_pd(_mm256_mul_pd(gy, inv), curl));
                _mm256_storeu_pd(force.v + offset + x, _mm256_mul_pd(_mm256_mul_pd(gx, inv), curl));
                const auto magnitude = _mm256_mul_pd(abs4(curl), _mm256_mul_pd(norm, inv));
                if (_mm256_movemask_pd(_mm256_cmp_pd(magnitude, magnitude, _CMP_UNORD_Q))) {
                    return std::numeric_limits<double>::quiet_NaN();
                }
                peak4 = _mm256_max_pd(peak4, magnitude);
            }
        }
        auto edge = [&](int index) {
            const double gx = 0.5 * (std::abs(w.mid[std::min(index + 1, width_ - 1)]) -
                                     std::abs(w.mid[std::max(index - 1, 0)]));
            const double gy = 0.5 * (std::abs(w.bottom[index]) - std::abs(w.top[index]));
            const double norm = std::hypot(gx, gy) + 1e-12;
            const double fx = (gy / norm) * w.mid[index];
            const double fy = -(gx / norm) * w.mid[index];
            force.u[offset + index] = fx;
            force.v[offset + index] = fy;
            const double magnitude = std::hypot(fx, fy);
            peak = std::isnan(magnitude) ? magnitude : std::max(peak, magnitude);
        };
        if constexpr (Vector) edge(0);
        for (; x < width_; ++x) edge(x);
    }
    alignas(32) double lanes[4];
    _mm256_store_pd(lanes, peak4);
    for (const double value : lanes) peak = std::max(peak, value);
    return peak;
}

template <bool Vector>
SCALAR_LOOP void FluidStepper::add_force(Velocity velocity, Velocity force, double scale,
                                        std::size_t first, std::size_t last) const {
    std::size_t i = first;
    if constexpr (Vector) {
        const auto factor = _mm256_set1_pd(scale);
        for (; i + 4 <= last; i += 4) {
            _mm256_storeu_pd(velocity.u + i, _mm256_fmadd_pd(factor, _mm256_loadu_pd(force.u + i),
                                                           _mm256_loadu_pd(velocity.u + i)));
            _mm256_storeu_pd(velocity.v + i, _mm256_fmadd_pd(factor, _mm256_loadu_pd(force.v + i),
                                                           _mm256_loadu_pd(velocity.v + i)));
        }
    }
    NO_VECTORIZE
    for (; i < last; ++i) {
        velocity.u[i] += scale * force.u[i];
        velocity.v[i] += scale * force.v[i];
    }
}

template <bool Vector>
void FluidStepper::apply_confinement(Velocity velocity, double* vorticity, Velocity force,
                                    double u_inf, double gain) const {
    if (gain <= 0.0) return;
    compute_vorticity<Vector>(velocity, vorticity, 0, height_);
    const double peak = confinement_force<Vector>(vorticity, force, 0, height_);
    if (std::isnan(peak)) throw std::runtime_error("non-finite vorticity confinement force in C++ step");
    if (peak <= 1e-12) return;
    add_force<Vector>(velocity, force, (gain * u_inf) / peak, 0, size_);
    clear_solid(velocity);
}

template <bool Vector>
bool FluidStepper::finite_velocity(Velocity velocity, std::size_t first, std::size_t last) const {
    std::size_t i = first;
    if constexpr (Vector) {
        const auto limit = _mm256_set1_pd(std::numeric_limits<double>::max());
        for (; i + 4 <= last; i += 4) {
            const auto u = _mm256_cmp_pd(abs4(_mm256_loadu_pd(velocity.u + i)), limit, _CMP_LE_OQ);
            const auto v = _mm256_cmp_pd(abs4(_mm256_loadu_pd(velocity.v + i)), limit, _CMP_LE_OQ);
            if (_mm256_movemask_pd(_mm256_and_pd(u, v)) != 0xf) return false;
        }
    }
    for (; i < last; ++i) {
        if (!std::isfinite(velocity.u[i]) || !std::isfinite(velocity.v[i])) return false;
    }
    return true;
}

template <Kernel Mode>
ProjectionStats FluidStepper::run_step(Velocity velocity, double* pressure, double dt, double u_inf,
                                      double nu, double gain, int limit, std::optional<double> tolerance,
                                      double omega, RecordingStep recording) {
    constexpr bool vector = Mode != Kernel::scalar;
    const auto advected = velocity_a_.fields(size_);
    const auto spare = velocity_b_.fields(size_);
    clear_solid(velocity);
    if (!advect_velocity<vector>(velocity, advected, dt, 0, height_)) {
        throw std::runtime_error("non-finite backtracing coordinate in C++ advection");
    }
    if (nu > 0.0) diffuse_velocity<vector>(advected, velocity, spare, nu * dt, std::max(4, limit / 4));
    else copy_velocity(advected, velocity);
    apply_confinement<vector>(velocity, advected.u, spare, u_inf, gain);
    apply_velocity_boundary(velocity, u_inf);
    const auto stats = dispatch<Mode>(velocity.u, velocity.v, pressure, limit, tolerance, omega);
    if (!finite_velocity<vector>(velocity, 0, size_)) throw std::runtime_error("non-finite velocity after C++ step");
    if (recording.recorder) {
        capture_vorticity<vector>(velocity, advected.u, recording.frame, 0, height_);
        recording.recorder->advance_range(velocity.u, velocity.v, solid_.data(), recording.tick, 0, 1);
    }
    return stats;
}

ProjectionStats FluidStepper::step(Field u, Field v, Field p, double dt, double u_inf, double nu,
                                  double gain, int limit, std::optional<double> tolerance, double omega,
                                  const std::string& kernel, int threads, int tile_rows, const std::string& schedule,
                                  int pressure_halo) {
    return perform_step(u, v, p, dt, u_inf, nu, gain, limit, tolerance, omega,
                        kernel, threads, tile_rows, schedule, pressure_halo, {});
}

ProjectionStats FluidStepper::step_and_move_particles(Field u, Field v, Field p, TracerRecorder& recorder,
                                                      double dt, double u_inf, double nu, double gain, int limit,
                                                      std::optional<double> tolerance, double omega,
                                                      const std::string& kernel, int threads, int tile_rows,
                                                      const std::string& schedule, int pressure_halo) {
    return perform_step(u, v, p, dt, u_inf, nu, gain, limit, tolerance, omega, kernel, threads, tile_rows,
                        schedule, pressure_halo, recorder.prepare(width_, height_, dt, u_inf));
}

ProjectionStats FluidStepper::perform_step(Field& u, Field& v, Field& p, double dt, double u_inf, double nu,
                                           double gain, int limit, std::optional<double> tolerance, double omega,
                                           const std::string& kernel, int threads, int tile_rows,
                                           const std::string& schedule, int pressure_halo, RecordingStep recording) {
    const auto velocity = check_velocity(u, v);
    check_pressure(u, v, p, limit, tolerance, omega);
    if (!std::isfinite(dt) || dt <= 0.0 || !std::isfinite(u_inf) ||
        !std::isfinite(nu) || !std::isfinite(gain)) {
        throw py::value_error("step requires finite parameters and positive dt");
    }
    if (threads < 1 || tile_rows < 1) throw py::value_error("threads and tile_rows must be positive");
    if (pressure_halo < 1 || pressure_halo > 12) throw py::value_error("pressure_halo must be between 1 and 12");
    const auto mode = parse_schedule(schedule);
    auto* pressure = p.mutable_data();
    ProjectionStats stats{};
    switch (parse_kernel(kernel)) {
        case Kernel::scalar: stats = step_with_kernel<Kernel::scalar>(velocity, pressure, dt, u_inf, nu, gain,
                                                limit, tolerance, omega, threads, tile_rows, mode, pressure_halo, recording); break;
        case Kernel::avx2: stats = step_with_kernel<Kernel::avx2>(velocity, pressure, dt, u_inf, nu, gain,
                                                limit, tolerance, omega, threads, tile_rows, mode, pressure_halo, recording); break;
        case Kernel::rolling: stats = step_with_kernel<Kernel::rolling>(velocity, pressure, dt, u_inf, nu, gain,
                                                limit, tolerance, omega, threads, tile_rows, mode, pressure_halo, recording); break;
    }
    if (recording.recorder) recording.recorder->complete(recording, velocity.v);
    return stats;
}

}  // namespace
