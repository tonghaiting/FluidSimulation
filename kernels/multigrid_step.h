#pragma once

namespace {

void FluidStepper::prepare_multigrid(int threads, int tile_rows) {
    pressure_tiles_.resize(threads);
    for (auto& local : pressure_tiles_) local.resize(2 * row(std::min(tile_rows, height_) + 4));
    mg_peaks_.resize(threads);
}

template <bool Vector>
void FluidStepper::restrict_pressure(const double* p, int first, int last) {
    auto& c = multigrid_->first();
    for (int y = first; y < last; ++y) {
        const int fy = 2 * y;
        const auto offset = c.row(y);
        for (const auto& run : c.restriction_runs[y]) {
            int x = run.begin;
            if constexpr (Vector) {
                if (run.regular) {
                    const auto* top = p + row(fy);
                    const auto* b = div_.data() + row(fy);
                    for (; x + 4 <= run.end; x += 4) {
                        PressureMultigrid::restrict4<true>(c, offset + x, top + 2 * x, b + 2 * x, width_);
                    }
                }
            }
            for (; x < run.end; ++x) {
                double b = 0;
                for (int iy = fy; iy < std::min(fy + 2, height_); ++iy) {
                    const auto r = rows(p, iy);
                    for (int ix = 2 * x; ix < std::min(2 * x + 2, width_ - 1); ++ix) {
                        const auto i = row(iy) + ix;
                        if (!solid_[i]) {
                            b += (neighbors(r, iy, ix).sum() - div_[i]) - 4.0 * p[i];
                        }
                    }
                }
                c.rhs[offset + x] = b;
                c.p[offset + x] = PressureMultigrid::first_sweep(b, c.cells[offset + x]);
            }
        }
    }
}

template <Kernel Mode>
std::pair<int, std::optional<double>> FluidStepper::multigrid_pressure(
    double* pressure, std::optional<double> tolerance, int worker, int threads, int tile_rows,
    PressureMultigrid::Partition partition) {
    auto& c = multigrid_->first();
    const auto [first, last] = partition.rows(c.height);
    const int y0 = 2 * first, y1 = std::min(height_, 2 * last);
    const auto smooth_tiles = [&](bool post) {
        auto& local = pressure_tiles_[worker];
        Residual unused;
        for (int begin = y0; begin < y1;) {
            const int end = begin + std::min(y1 - begin, tile_rows);
            const int lo = std::max(begin - 1, 0), hi = std::min(end + 1, height_);
            const double* src = pressure;
            double* intermediate = local.data();
            auto* dst = scratch_.data();
            int origin = 0;
            if (post) {
                // Prolong into the tile's private halo and immediately smooth
                // it twice. No full-grid correction write or barrier needed.
                origin = std::max(lo - 1, 0);
                const int limit = std::min(hi + 1, height_);
                PressureMultigrid::prolong<Mode != Kernel::scalar>(
                    c, scratch_.data(), local.data(), width_ - 1, width_, origin, limit, origin,
                    [&](int y, int x) { return !solid_[row(y) + x]; });
                src = local.data();
                intermediate += row(limit - origin);
                dst = pressure;
            }
            sweep<Mode, false>(src, intermediate, 2.0 / 3.0, unused, lo, hi, origin, lo);
            sweep<Mode, false>(intermediate, dst, 2.0 / 3.0, unused, begin, end, lo);
            begin = end;
        }
        PressureMultigrid::sync(threads);
    };

    for (int y = y0; y < y1; ++y) pressure[row(y) + width_ - 1] = 0;
    PressureMultigrid::sync(threads);
    std::optional<double> residual;
    int cycle = 0;
    for (; cycle < mg_cycles_;) {
        smooth_tiles(false);
        restrict_pressure<Mode != Kernel::scalar>(scratch_.data(), first, last);
        PressureMultigrid::sync(threads);
        multigrid_->solve(worker, threads, partition);
        smooth_tiles(true);
        ++cycle;
        if (tolerance) {
            mg_peaks_[worker] = final_residual(pressure, y0, y1);
            PressureMultigrid::sync(threads);
            residual = *std::max_element(mg_peaks_.begin(), mg_peaks_.begin() + threads);
            if (*residual <= *tolerance) break;
        }
    }
    return {cycle, residual};
}

}  // namespace
