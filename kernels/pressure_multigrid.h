#pragma once

#include "multigrid_geometry.h"

namespace {

// Cell-centered 2:1 coarsening. Store open face weights and the conductance
// to the zero-pressure outlet separately; closed faces are homogeneous Neumann.
class PressureMultigrid {
public:
    struct Partition {
        int first, last, total;

        std::pair<int, int> rows(int count) const {
            return {int(std::int64_t(count) * first / total), int(std::int64_t(count) * last / total)};
        }
    };

    using Cell = pressure_mg::Cell;

    struct Level : pressure_mg::Geometry {
        std::vector<std::vector<Span>> runs, interpolation_runs, restriction_runs;
        std::vector<double> p, scratch, rhs;

        explicit Level(pressure_mg::Geometry geometry)
            : Geometry(std::move(geometry)), runs(height), interpolation_runs(height),
              restriction_runs(height), p(cells.size()), scratch(cells.size()), rhs(cells.size()) {
            for (int y = 0; y < height; ++y) {
                runs[y] = spans(width, [&](int x) { return cell(y, x).regular(); });
                restriction_runs[y] = spans(width, [&](int x) {
                    const auto& c = cell(y, x);
                    return c.regular() && c.regular_children;
                });
                interpolation_runs[y] = spans(width, [&](int x) {
                    if (!cell(y, x).regular()) return false;
                    if (x_interp[2 * x] != 0.25 || x_interp[2 * x + 1] != 0.25 ||
                        y_interp[2 * y] != 0.25 || y_interp[2 * y + 1] != 0.25) return false;
                    const auto& top = cell(y - 1, x);
                    const auto& bottom = cell(y + 1, x);
                    return top.left && top.right && bottom.left && bottom.right;
                });
            }
        }
    };

    PressureMultigrid(int width, int height, const std::vector<std::uint8_t>& solid) {
        levels_.emplace_back(pressure_mg::first_coarse_level(width, height, [&](int y, int x) {
            return solid[std::size_t(y) * width + x];
        }));
        while (levels_.back().cells.size() > pressure_mg::coarse_limit) {
            levels_.emplace_back(pressure_mg::next_coarse_level(levels_.back()));
        }
        lower_ = pressure_mg::factor(levels_.back());
    }

    Level& first() { return levels_.front(); }

    static void sync(int workers) {
        if (workers > 1) {
            #pragma omp barrier
        }
    }

    // The first presweep starts from zero, so the parent initializes it while
    // restricting. Coarse levels fit in cache and hand off to one worker.
    void solve(int worker, int workers, Partition partition) { cycle(0, worker, workers, partition); }

    template <bool Vector, class Active>
    static void prolong(const Level& c, const double* src, double* dst, int width, int stride,
                        int first, int last, int origin, Active active) {
        const auto three_quarters = _mm256_set1_pd(0.75);
        const auto one_quarter = _mm256_set1_pd(0.25);
        for (int fy = first; fy < last; ++fy) {
            const int y = fy / 2;
            const int ny = y + (fy % 2 ? 1 : -1);
            const auto* in = src + std::size_t(fy) * stride;
            auto* out = dst + std::size_t(fy - origin) * stride;
            const auto* center = c.p.data() + c.row(y);
            for (const auto& span : c.interpolation_runs[y]) {
                int x = span.begin;
                if constexpr (Vector) {
                    // Four coarse columns produce eight contiguous fine columns.
                    if (span.regular) {
                        const auto* side = c.p.data() + c.row(ny);
                        const auto blend = [&](int i) {
                            return _mm256_add_pd(
                                _mm256_mul_pd(three_quarters, _mm256_loadu_pd(center + i)),
                                _mm256_mul_pd(one_quarter, _mm256_loadu_pd(side + i)));
                        };
                        for (; x + 4 <= span.end; x += 4) {
                            prolong4(in + 2 * x, out + 2 * x, blend(x), blend(x - 1), blend(x + 1));
                        }
                    }
                }
                for (; x < span.end; ++x) {
                    for (int dx = 0; dx < std::min(2, width - 2 * x); ++dx) {
                        const int fx = 2 * x + dx;
                        out[fx] = active(fy, fx) ? in[fx] + interpolation(c, y, x, ny, x + (dx ? 1 : -1), fy, fx)
                                                 : in[fx];
                    }
                }
            }
            if (width < stride) out[width] = in[width];
        }
    }

    static double first_sweep(double rhs, const Cell& c) {
        return (2.0 / 3.0) * c.inverse * rhs;
    }

    template <bool Fine>
    static __m256d residual4(const double* p, const double* rhs, int stride) {
        const auto sum = neighbor_sum(_mm256_loadu_pd(p - 1), _mm256_loadu_pd(p + 1),
                                      _mm256_loadu_pd(p - stride), _mm256_loadu_pd(p + stride));
        const auto b = _mm256_loadu_pd(rhs);
        return _mm256_sub_pd(Fine ? _mm256_sub_pd(sum, b) : _mm256_add_pd(sum, b),
                             _mm256_mul_pd(_mm256_set1_pd(4.0), _mm256_loadu_pd(p)));
    }

    template <bool Fine>
    static void restrict4(Level& c, std::size_t i, const double* p, const double* b, int stride) {
        const auto left = _mm256_add_pd(residual4<Fine>(p, b, stride),
                                       residual4<Fine>(p + stride, b + stride, stride));
        const auto right = _mm256_add_pd(residual4<Fine>(p + 4, b + 4, stride),
                                        residual4<Fine>(p + stride + 4, b + stride + 4, stride));
        const auto sum = _mm256_permute4x64_pd(_mm256_hadd_pd(left, right), 0xD8);
        _mm256_storeu_pd(c.rhs.data() + i, sum);
        _mm256_storeu_pd(c.p.data() + i, _mm256_mul_pd(_mm256_set1_pd(1.0 / 6.0), sum));
    }

private:
    std::vector<Level> levels_;
    std::vector<double> lower_;

    static double residual(const Level& l, const double* p, int y, int x) {
        const auto i = l.row(y) + x;
        const auto& c = l.cells[i];
        if (!c.inverse) return 0;
        const double v = p[i];
        return l.rhs[i] +
            (c.left ? c.left * (p[i - 1] - v) : 0) +
            (c.right ? c.right * (p[i + 1] - v) : 0) +
            (c.top ? c.top * (p[i - l.width] - v) : 0) +
            (c.bottom ? c.bottom * (p[i + l.width] - v) : 0) - c.outlet * v;
    }

    static void smooth(Level& l, const double* p, double* dst, int first, int last) {
        const auto weight = _mm256_set1_pd(1.0 / 6.0);
        for (int y = first; y < last; ++y) {
            const auto offset = l.row(y);
            for (const auto& span : l.runs[y]) {
                auto i = offset + span.begin;
                const auto end = offset + span.end;
                if (span.regular) {
                    for (; i + 4 <= end; i += 4) {
                        const auto old = _mm256_loadu_pd(p + i);
                        const auto r = residual4<false>(p + i, l.rhs.data() + i, l.width);
                        _mm256_storeu_pd(dst + i, _mm256_add_pd(old, _mm256_mul_pd(weight, r)));
                    }
                }
                for (; i < end; ++i) {
                    dst[i] = p[i] + first_sweep(residual(l, p, y, int(i - offset)), l.cells[i]);
                }
            }
        }
    }

    static double interpolation(const Level& c, int y, int x, int ny, int nx, int fy, int fx) {
        const auto& cell = c.cell(y, x);
        const auto horizontal = nx < x ? cell.left : cell.right;
        const auto vertical = ny < y ? cell.top : cell.bottom;
        const double mid = c.p[c.row(y) + x];
        const double side = horizontal ? c.p[c.row(y) + nx] : nx > x && cell.outlet ? 0.0 : mid;
        const double other = vertical ? c.p[c.row(ny) + x] : mid;
        double corner = side;
        if (vertical) {
            const auto& neighbor = c.cell(ny, x);
            if (nx < x ? neighbor.left : neighbor.right) corner = c.p[c.row(ny) + nx];
            else corner = nx > x && neighbor.outlet ? 0.0 : other;
        }
        const double wx = c.x_interp[fx];
        const double wy = c.y_interp[fy];
        return (1.0 - wy) * ((1.0 - wx) * mid + wx * side) +
               wy * ((1.0 - wx) * other + wx * corner);
    }

    static void prolong4(const double* in, double* out, __m256d mid, __m256d left, __m256d right) {
        const auto w = _mm256_set1_pd(0.25);
        const auto base = _mm256_mul_pd(_mm256_set1_pd(0.75), mid);
        const auto even = _mm256_add_pd(base, _mm256_mul_pd(w, left));
        const auto odd = _mm256_add_pd(base, _mm256_mul_pd(w, right));
        const auto lo = _mm256_unpacklo_pd(even, odd);
        const auto hi = _mm256_unpackhi_pd(even, odd);
        _mm256_storeu_pd(out, _mm256_add_pd(_mm256_loadu_pd(in), _mm256_permute2f128_pd(lo, hi, 0x20)));
        _mm256_storeu_pd(out + 4, _mm256_add_pd(_mm256_loadu_pd(in + 4),
                                               _mm256_permute2f128_pd(lo, hi, 0x31)));
    }

    void cycle(std::size_t index, int worker, int workers, Partition partition) {
        auto& l = levels_[index];
        if (workers > 1 && l.cells.size() < std::size_t(4096) * workers) {
            if (worker == 0) cycle(index, 0, 1, {0, 1, 1});
            sync(workers);
            return;
        }
        if (index + 1 == levels_.size()) {
            pressure_mg::solve_factor(lower_, l.rhs.data(), l.p.data(), int(l.cells.size()));
            return;
        }
        const auto [y0, y1] = partition.rows(l.height);
        smooth(l, l.p.data(), l.scratch.data(), y0, y1);
        sync(workers);
        auto& c = levels_[index + 1];
        const auto [first, last] = partition.rows(c.height);
        for (int y = first; y < last; ++y) {
            const auto fine = l.row(2 * y);
            const auto coarse = c.row(y);
            for (const auto& run : c.restriction_runs[y]) {
                int x = run.begin;
                if (run.regular) {
                    for (; x + 4 <= run.end; x += 4) {
                        const auto i = fine + 2 * x;
                        restrict4<false>(c, coarse + x, l.scratch.data() + i, l.rhs.data() + i, l.width);
                    }
                }
                for (; x < run.end; ++x) {
                    double b = 0;
                    for (int i = 2 * y; i < std::min(2 * y + 2, l.height); ++i) {
                        for (int j = 2 * x; j < std::min(2 * x + 2, l.width); ++j) {
                            b += residual(l, l.scratch.data(), i, j);
                        }
                    }
                    const auto i = coarse + x;
                    c.rhs[i] = b;
                    c.p[i] = first_sweep(b, c.cells[i]);
                }
            }
        }
        sync(workers);
        cycle(index + 1, worker, workers, partition);
        prolong<true>(c, l.scratch.data(), l.scratch.data(), l.width, l.width,
                      2 * first, std::min(2 * last, l.height), 0,
                      [&](int y, int x) { return l.cell(y, x).active; });
        sync(workers);
        smooth(l, l.scratch.data(), l.p.data(), y0, y1);
        sync(workers);
    }
};

} // namespace
