#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace pressure_mg {

struct Axis {
    int extent;
    std::int64_t spacing = 1;

    int size() const { return int(1 + (extent - 1) / spacing); }
    double center(int i) const {
        const auto begin = i * spacing;
        return 0.5 * double(begin + std::min(begin + spacing, std::int64_t(extent)) - 1);
    }
    Axis coarse() const { return {extent, 2 * spacing}; }
};

struct Cell {
    double left = 0, right = 0, top = 0, bottom = 0, outlet = 0;
    double inverse = 0;
    bool active = false;
    bool regular_children = false;

    bool regular() const {
        return left == 1 && right == 1 && top == 1 && bottom == 1 && outlet == 0;
    }
};

struct Geometry {
    int width, height;
    Axis x_axis, y_axis;
    std::vector<Cell> cells;
    std::vector<double> x_interp, y_interp;

    Geometry(Axis x, Axis y) : width(x.size()), height(y.size()), x_axis(x), y_axis(y),
                               cells(std::size_t(width) * height) {}

    std::size_t row(int y) const { return std::size_t(y) * width; }
    const Cell& cell(int y, int x) const { return cells[row(y) + x]; }
};

inline double face_scale(Axis fine, Axis coarse, int right) {
    return (fine.center(2 * right) - fine.center(2 * right - 1)) /
           (coarse.center(right) - coarse.center(right - 1));
}

inline std::vector<double> interpolation_weights(Axis fine, Axis coarse, bool outlet) {
    std::vector<double> weights(fine.size());
    for (int i = 0; i < fine.size(); ++i) {
        const int group = i / 2;
        const int next = group + (i % 2 ? 1 : -1);
        const double center = coarse.center(group);
        if (next >= 0 && next < coarse.size()) {
            weights[i] = (fine.center(i) - center) / (coarse.center(next) - center);
        } else if (outlet && next == coarse.size()) {
            weights[i] = (fine.center(i) - center) / (fine.extent - center);
        } else {
            weights[i] = 0.25;
        }
    }
    return weights;
}

// Closed faces are homogeneous Neumann. The outlet conductance scales with
// its actual distance from the coarse center, including partial edge cells.
template <class Get>
Geometry coarsen(Axis xa, Axis ya, Get child) {
    const int w = xa.size(), h = ya.size();
    Geometry c(xa.coarse(), ya.coarse());
    c.x_interp = interpolation_weights(xa, c.x_axis, true);
    c.y_interp = interpolation_weights(ya, c.y_axis, false);
    for (int y = 0; y < c.height; ++y) {
        const int y_end = std::min(2 * y + 2, h);
        const double top = y ? face_scale(ya, c.y_axis, y) : 0.0;
        const double bottom = y + 1 < c.height ? face_scale(ya, c.y_axis, y + 1) : 0.0;
        for (int x = 0; x < c.width; ++x) {
            const int x_end = std::min(2 * x + 2, w);
            Cell& cell = c.cells[c.row(y) + x];
            cell.regular_children = x_end == 2 * x + 2 && y_end == 2 * y + 2;
            for (int i = 2 * y; i < y_end; ++i) {
                for (int j = 2 * x; j < x_end; ++j) {
                    const auto f = child(i, j);
                    cell.regular_children &= f.regular();
                    cell.active |= f.active;
                    if (j == 2 * x) cell.left += f.left;
                    if (j == x_end - 1) cell.right += f.right;
                    if (i == 2 * y) cell.top += f.top;
                    if (i == y_end - 1) cell.bottom += f.bottom;
                    cell.outlet += f.outlet;
                }
            }
            cell.left *= x ? face_scale(xa, c.x_axis, x) : 0.0;
            cell.right *= x + 1 < c.width ? face_scale(xa, c.x_axis, x + 1) : 0.0;
            cell.top *= top;
            cell.bottom *= bottom;
            if (cell.outlet) {
                cell.outlet *= (xa.extent - xa.center(w - 1)) / (xa.extent - c.x_axis.center(x));
            }
            const double diag = cell.left + cell.right + cell.top + cell.bottom + cell.outlet;
            if (diag > 0) cell.inverse = 1.0 / diag;
        }
    }
    return c;
}

template <class Solid>
Geometry first_coarse_level(int width, int height, Solid solid) {
    const int w = width - 1;
    return coarsen(Axis{w}, Axis{height}, [&](int y, int x) {
        Cell c;
        c.active = !solid(y, x);
        if (c.active) {
            c.left = x > 0 && !solid(y, x - 1);
            c.right = x + 1 < w && !solid(y, x + 1);
            c.top = y > 0 && !solid(y - 1, x);
            c.bottom = y + 1 < height && !solid(y + 1, x);
            c.outlet = x + 1 == w && !solid(y, x + 1);
        }
        return c;
    });
}

inline Geometry next_coarse_level(const Geometry& fine) {
    return coarsen(fine.x_axis, fine.y_axis, [&](int y, int x) { return fine.cell(y, x); });
}

constexpr int coarse_limit = 32;

inline std::vector<double> factor(const Geometry& l) {
    const int n = int(l.cells.size());
    std::vector<double> lower(n * n);
    for (int i = 0; i < n; ++i) {
        const auto& c = l.cells[i];
        lower[i * n + i] = c.left + c.right + c.top + c.bottom + c.outlet;
        if (c.left) lower[i * n + i - 1] = -c.left;
        if (c.top) lower[i * n + i - l.width] = -c.top;
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double v = lower[i * n + j];
            for (int k = 0; k < j; ++k) v -= lower[i * n + k] * lower[j * n + k];
            // One zero pivot per ungrounded component sets its gauge.
            const double pivot = lower[j * n + j];
            lower[i * n + j] = i == j ? (v > 1e-12 ? std::sqrt(v) : 0.0)
                                      : (pivot ? v / pivot : 0.0);
        }
    }
    return lower;
}

inline void solve_factor(const std::vector<double>& lower, const double* rhs, double* p, int n) {
    for (int i = 0; i < n; ++i) {
        double v = rhs[i];
        for (int j = 0; j < i; ++j) v -= lower[i * n + j] * p[j];
        const double pivot = lower[i * n + i];
        p[i] = pivot ? v / pivot : 0.0;
    }
    for (int i = n - 1; i >= 0; --i) {
        double v = p[i];
        for (int j = i + 1; j < n; ++j) v -= lower[j * n + i] * p[j];
        const double pivot = lower[i * n + i];
        p[i] = pivot ? v / pivot : 0.0;
    }
}

} // namespace pressure_mg
