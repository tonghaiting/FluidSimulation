// Included by cuda_stepper.cu after the fine-grid pressure kernels.

constexpr float mg_weight = 2.0f / 3.0f;
constexpr uint8_t weighted_faces = 64;

struct CoarseGrid {
    int nx, ny;
    const uint8_t* cells;
    const float4* faces;
    const float2* diagonal;
    const float* x_interp;
    const float* y_interp;

    __device__ int index(int x, int y) const { return y * nx + x; }
};

template <class Read>
__device__ float fine_defect(uint8_t flags, float v, float rhs, int stride, Read read) {
    if (flags & (Solid | Outlet)) return 0.0f;
    return -rhs +
           (flags & Left ? 0.0f : read(-1) - v) +
           (flags & Right ? 0.0f : read(1) - v) +
           (flags & Top ? 0.0f : read(-stride) - v) +
           (flags & Bottom ? 0.0f : read(stride) - v);
}

__device__ float mg_defect(Grid g, int i, const float* p, const float* rhs) {
    return fine_defect(g.cells[i], p[i], rhs[i], g.nx, [&](int offset) { return p[i + offset]; });
}

__device__ float mg_defect(CoarseGrid g, int i, const float* p, const float* rhs) {
    const auto flags = g.cells[i];
    const float v = p[i];
    if (!flags) {
        return rhs[i] + ((p[i - 1] - v) + (p[i + 1] - v)) +
                        ((p[i - g.nx] - v) + (p[i + g.nx] - v));
    }
    const auto diagonal = g.diagonal[i];
    if (!diagonal.y) return 0.0f;
    const auto w = g.faces[i];
    return rhs[i] +
           (flags & Left ? 0.0f : w.x * (p[i - 1] - v)) +
           (flags & Right ? 0.0f : w.y * (p[i + 1] - v)) +
           (flags & Top ? 0.0f : w.z * (p[i - g.nx] - v)) +
           (flags & Bottom ? 0.0f : w.w * (p[i + g.nx] - v)) - diagonal.x * v;
}

__device__ float mg_inverse(CoarseGrid g, int i) {
    return g.cells[i] ? g.diagonal[i].y : 0.25f;
}

template <class FineGrid>
__global__ void restrict_mg(FineGrid fine, const float* __restrict__ p, const float* __restrict__ rhs,
                            CoarseGrid coarse, float* __restrict__ coarse_rhs, float* __restrict__ guess,
                            float weight) {
    const int x = blockIdx.x * lanes + threadIdx.x;
    const int y = blockIdx.y * warps + threadIdx.y;
    if (x >= coarse.nx || y >= coarse.ny) return;
    const int j = coarse.index(x, y);
    const int i = fine.index(2 * x, 2 * y);
    const int width = fine.nx - (std::is_same_v<FineGrid, Grid> ? 1 : 0);
    const bool right = 2 * x + 1 < width;
    const bool bottom = 2 * y + 1 < fine.ny;
    float b = mg_defect(fine, i, p, rhs);
    if (right) b += mg_defect(fine, i + 1, p, rhs);
    if (bottom) {
        b += mg_defect(fine, i + fine.nx, p, rhs);
        if (right) b += mg_defect(fine, i + fine.nx + 1, p, rhs);
    }
    coarse_rhs[j] = b;
    // This is the first presweep of the coarse solve starting from zero.
    guess[j] = b * (weight * mg_inverse(coarse, j));
}

struct RestrictFinePressure {
    static constexpr int halo = 1;
    CoarseGrid coarse;
    float* rhs;
    float* guess;
    float weight;

    template <int Width, int CoreRows, int Margin>
    __device__ void write(Grid fine, const float* p, const float* fine_rhs, int thread) const {
        constexpr int cols = lanes / 2;
        for (int k = thread; k < cols * (CoreRows / 2); k += lanes * warps) {
            const int sx = k % cols, sy = k / cols;
            const int x = blockIdx.x * cols + sx, y = blockIdx.y * (CoreRows / 2) + sy;
            if (x >= coarse.nx || y >= coarse.ny) continue;
            const int s = (2 * sy + Margin) * Width + 2 * sx + Margin;
            const int i = fine.index(2 * x, 2 * y);
            const auto defect = [&](int dx, int dy) {
                const int global = i + dx + dy * fine.nx;
                const int local = s + dx + dy * Width;
                return fine_defect(fine.cells[global], p[local], fine_rhs[global], Width,
                                   [&](int offset) { return p[local + offset]; });
            };
            const bool right = 2 * x + 1 < fine.nx - 1;
            const bool bottom = 2 * y + 1 < fine.ny;
            float b = defect(0, 0);
            if (right) b += defect(1, 0);
            if (bottom) {
                b += defect(0, 1);
                if (right) b += defect(1, 1);
            }
            const int j = coarse.index(x, y);
            rhs[j] = b;
            guess[j] = b * (weight * mg_inverse(coarse, j));
        }
    }
};

struct ProlongPressure {
    CoarseGrid coarse;
    const float* p;

    __device__ float4 corners(int x, int y) const {
        const int i = coarse.index(x / 2, y / 2);
        const auto horizontal_wall = x % 2 ? Right : Left;
        const auto vertical_wall = y % 2 ? Bottom : Top;
        const int dx = x % 2 ? 1 : -1;
        const int dy = y % 2 ? coarse.nx : -coarse.nx;
        const auto flags = coarse.cells[i];
        const float mid = p[i];
        const float side = flags & horizontal_wall
            ? (dx > 0 && (flags & Outlet) ? 0.0f : mid) : p[i + dx];
        float other = mid, corner = side;
        if (!(flags & vertical_wall)) {
            const auto neighbor = coarse.cells[i + dy];
            other = p[i + dy];
            corner = neighbor & horizontal_wall
                ? (dx > 0 && (neighbor & Outlet) ? 0.0f : other) : p[i + dy + dx];
        }
        return make_float4(mid, side, other, corner);
    }

    __device__ float correction(int x, int y) const {
        const auto values = corners(x, y);
        const float wx = coarse.x_interp[x], wy = coarse.y_interp[y];
        return lerp(lerp(values.x, values.y, wx), lerp(values.z, values.w, wx), wy);
    }

    __device__ float operator()(int x, int y, uint8_t flags, float initial) const {
        return flags & (Solid | Outlet) ? initial : initial + correction(x, y);
    }
};

__global__ void prolong_mg(CoarseGrid fine, float* p, ProlongPressure add) {
    const int x = blockIdx.x * lanes + threadIdx.x;
    const int y = blockIdx.y * warps + threadIdx.y;
    if (x >= fine.nx || y >= fine.ny) return;
    const int i = fine.index(x, y);
    if (!(fine.cells[i] & Solid)) p[i] += add.correction(x, y);
}

template <class FineGrid>
__global__ void prolong_tensor(FineGrid fine, float* p, ProlongPressure coarse) {
    const int x0 = int(blockIdx.x) * lanes;
    const int y = int(blockIdx.y) * warps + threadIdx.y;
    const int width = fine.nx - (std::is_same_v<FineGrid, Grid> ? 1 : 0);
    if (y >= fine.ny) return;
    const auto update = tensor_mma([&](int row, int k) {
        const auto f = coarse.corners(min(x0 + 2 * row + k / 4, width - 1), y);
        switch (k % 4) {
            case 0: return f.x;
            case 1: return f.y;
            case 2: return f.z;
            default: return f.w;
        }
    }, [](int k, int col) {
        if (k / 4 != col) return 0.0f;
        return k % 4 == 0 ? 0.5625f : (k % 4 == 3 ? 0.0625f : 0.1875f);
    });
    if (threadIdx.x % 4) return;
    #pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
        const int x = x0 + TensorPairs::x(slot);
        if (x >= width) continue;
        const int i = fine.index(x, y);
        if (fine.cells[i] & Solid) continue;
        const float wx = tensor_round(coarse.coarse.x_interp[x]), wy = tensor_round(coarse.coarse.y_interp[y]);
        float e = update.v[slot];
        if (wx != 0.25f || wy != 0.25f) {
            const auto f = coarse.corners(x, y);
            e += ((1.0f - wx) * (1.0f - wy) - 0.5625f) * tensor_round(f.x) +
                 (wx * (1.0f - wy) - 0.1875f) * tensor_round(f.y) +
                 ((1.0f - wx) * wy - 0.1875f) * tensor_round(f.z) +
                 (wx * wy - 0.0625f) * tensor_round(f.w);
        }
        p[i] = tensor_round(p[i]) + e;
    }
}

__global__ void smooth_mg(CoarseGrid g, const float* __restrict__ p,
                          const float* __restrict__ rhs, float* __restrict__ next, float weight) {
    const int x = blockIdx.x * lanes + threadIdx.x;
    const int y = blockIdx.y * warps + threadIdx.y;
    if (x >= g.nx || y >= g.ny) return;
    const int i = g.index(x, y);
    next[i] = fmaf(weight * mg_inverse(g, i), mg_defect(g, i, p, rhs), p[i]);
}

__global__ void solve_coarsest_mg(const float* inverse, const float* rhs, float* p, int n) {
    const int i = blockIdx.x * warps + threadIdx.y;
    if (i >= n) return;
    const int lane = threadIdx.x;
    float v = lane < n ? inverse[i * n + lane] * rhs[lane] : 0.0f;
    for (int step = lanes / 2; step > 0; step /= 2) v += __shfl_down_sync(0xffffffff, v, step);
    if (!lane) p[i] = v;
}

template <class GridType>
__device__ float tensor_pressure_at(GridType g, const float* p, int x, int y) {
    return p[g.index(max(0, min(x, g.nx - 1)), max(0, min(y, g.ny - 1)))];
}

template <class GridType>
__device__ TensorPairs tensor_pressure_lap(GridType g, const float* p, int x, int y) {
    return tensor_cross([&](int shift, int dy) { return tensor_pressure_at(g, p, x + shift, y + dy); }, true);
}

__device__ float tensor_defect(Grid g, const float* p, const float* rhs, int x, int y,
                               float lap, bool low_rhs) {
    const auto i = g.index(x, y);
    const auto flags = g.cells[i];
    if (flags & (Solid | Outlet)) return 0.0f;
    const float center = tensor_round(p[i]);
    if (flags & Left) lap += center - tensor_round(p[g.left(i, x)]);
    if (flags & Right) lap += center - tensor_round(p[g.right(i, x)]);
    if (flags & Top) lap += center - tensor_round(p[g.top(i, y)]);
    if (flags & Bottom) lap += center - tensor_round(p[g.bottom(i, y)]);
    return lap - (low_rhs ? tensor_round(rhs[i]) : rhs[i]);
}

__device__ float tensor_defect(CoarseGrid g, const float* p, const float* rhs, int x, int y,
                               float lap, bool low_rhs) {
    const auto i = g.index(x, y);
    const float b = low_rhs ? tensor_round(rhs[i]) : rhs[i];
    if (!g.cells[i]) return b + lap;
    const auto diag = g.diagonal[i];
    if (!diag.y) return 0.0f;
    const auto w = g.faces[i];
    const float center = tensor_round(p[i]);
    const auto adjust = [&](float value, int nx, int ny) {
        const float coeff = (low_rhs ? tensor_round(value) : value) - 1.0f;
        return coeff * (tensor_round(tensor_pressure_at(g, p, nx, ny)) - center);
    };
    return b + lap + adjust(w.x, x - 1, y) + adjust(w.y, x + 1, y) +
                     adjust(w.z, x, y - 1) + adjust(w.w, x, y + 1) -
                     (low_rhs ? tensor_round(diag.x) : diag.x) * center;
}

template <class FineGrid>
__global__ void restrict_tensor_mg(FineGrid fine, const float* p, const float* rhs, CoarseGrid coarse,
                                   float* coarse_rhs, float* guess, float weight) {
    const int cx = int(blockIdx.x) * (lanes / 2);
    const int cy = int(blockIdx.y) * warps + threadIdx.y;
    if (cy >= coarse.ny) return;
    const auto first = tensor_pressure_lap(fine, p, 2 * cx, 2 * cy);
    const bool bottom = 2 * cy + 1 < fine.ny;
    const auto second = bottom ? tensor_pressure_lap(fine, p, 2 * cx, 2 * cy + 1) : TensorPairs{};
    const int width = fine.nx - (std::is_same_v<FineGrid, Grid> ? 1 : 0);
    __shared__ float defects[warps][2][lanes];
    auto& rows = defects[threadIdx.y];
    if (!(threadIdx.x % 4)) {
        #pragma unroll
        for (int slot = 0; slot < 4; ++slot) {
            const int local = TensorPairs::x(slot);
            const int fx = 2 * cx + local;
            rows[0][local] = fx < width ? tensor_defect(fine, p, rhs, fx, 2 * cy,
                                                        first.v[slot], true) : 0.0f;
            rows[1][local] = bottom && fx < width ? tensor_defect(fine, p, rhs, fx, 2 * cy + 1,
                                                                  second.v[slot], true) : 0.0f;
        }
    }
    __syncwarp();
    const auto reduced = tensor_mma([&](int row, int k) {
        return k < 4 ? rows[k / 2][2 * row + k % 2] : 0.0f;
    }, [](int k, int col) {
        return k < 4 && col == 0 ? 1.0f : 0.0f;
    });
    if (threadIdx.x % 4) return;
    #pragma unroll
    for (int slot = 0; slot < 4; slot += 2) {
        const int fx = 2 * cx + TensorPairs::x(slot);
        if (fx >= width) continue;
        const float b = reduced.v[slot];
        const int i = coarse.index(fx / 2, cy);
        coarse_rhs[i] = b;
        guess[i] = b * (weight * mg_inverse(coarse, i));
    }
}

__global__ void smooth_tensor_mg(CoarseGrid g, const float* p, const float* rhs, float* next,
                                 float weight, bool low_rhs) {
    constexpr int stride = lanes + 4;
    constexpr int bricks_x = lanes / TensorBrick::width;
    constexpr int height = warps / bricks_x * TensorBrick::height;
    const int x0 = int(blockIdx.x) * lanes;
    const int y0 = int(blockIdx.y) * height;
    const int thread = threadIdx.y * lanes + threadIdx.x;
    const int bx = threadIdx.y % bricks_x * TensorBrick::width;
    const int by = threadIdx.y / bricks_x * TensorBrick::height;
    __shared__ float tile[height + 2][stride];
    for (int row = threadIdx.y; row < height + 2; row += warps) {
        tile[row][threadIdx.x + 1] = tensor_round(tensor_pressure_at(g, p, x0 + threadIdx.x, y0 + row - 1));
    }
    if (thread < 2 * (height + 2)) {
        const int row = thread / 2;
        const int x = thread % 2 ? lanes : -1;
        tile[row][x + 1] = tensor_round(tensor_pressure_at(g, p, x0 + x, y0 + row - 1));
    }
    __syncthreads();
    const auto lap = tensor_brick_cross<true>([&](int x, int y) { return tile[by + y + 1][bx + x + 1]; });
    #pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
        const int row = TensorBrick::row(slot), cell = TensorBrick::cell(slot);
        const int tx = bx + TensorBrick::x(row, cell), ty = by + TensorBrick::y(row, cell);
        const int x = x0 + tx, y = y0 + ty;
        if (x >= g.nx || y >= g.ny) continue;
        const int i = g.index(x, y);
        next[i] = fmaf(weight * mg_inverse(g, i), tensor_defect(g, p, rhs, x, y, lap.v[slot], low_rhs),
                      tile[ty + 1][tx + 1]);
    }
}

__global__ void pressure_defect(Grid g, const float* p, const float* rhs, float* residual,
                                float* error, float weight) {
    const int x = int(blockIdx.x) * lanes + threadIdx.x;
    const int y = int(blockIdx.y) * warps + threadIdx.y;
    if (!g.contains(x, y)) return;
    const int i = g.index(x, y);
    const float defect = mg_defect(g, i, p, rhs);
    residual[i] = -defect;
    error[i] = (0.25f * weight) * defect;
}

__global__ void apply_pressure_error(Grid g, float* p, const float* error) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < g.nx * g.ny) p[i] += error[i];
}

class CudaMultigrid {
    struct Level {
        CoarseGrid grid{};
        DeviceBuffer<uint8_t> flags;
        DeviceBuffer<float4> faces;
        DeviceBuffer<float2> diagonal;
        DeviceBuffer<float> p, scratch, rhs, x_interp, y_interp;
    };

public:
    CudaMultigrid(int nx, int ny, const bool* solid, int cycles, float chebyshev_min, CudaTensorMode tensor)
        : cycles_(cycles), tensor_(tensor) {
        if (tensor_ == CudaTensorMode::correction) {
            residual_.reserve(nx * ny);
            fine_error_.reserve(nx * ny);
        }
        if (chebyshev_min > 0) {
            const auto steps = chebyshev_weights(2, chebyshev_min, 2.0);
            weight_ = {steps[0], steps[1]};
            post_ = 2.0f / (2.0f + chebyshev_min);
        }
        auto geometry = pressure_mg::first_coarse_level(nx, ny, [&](int y, int x) {
            return solid[std::size_t(y) * nx + x];
        });
        for (;;) {
            add_level(geometry);
            if (geometry.cells.size() <= pressure_mg::coarse_limit) break;
            geometry = pressure_mg::next_coarse_level(geometry);
        }
        const int n = int(geometry.cells.size());
        const auto lower = pressure_mg::factor(geometry);
        std::vector<float> inverse(n * n);
        std::vector<double> rhs(n), solution(n);
        for (int j = 0; j < n; ++j) {
            rhs[j] = 1.0;
            pressure_mg::solve_factor(lower, rhs.data(), solution.data(), n);
            rhs[j] = 0.0;
            for (int i = 0; i < n; ++i) inverse[i * n + j] = float(solution[i]);
        }
        upload(inverse_, inverse);
    }

    void record(Grid grid, float* pressure, const float* rhs, float* scratch, int tile,
                cudaStream_t stream, ProjectFinePressure project) const {
        auto& coarse = *levels_.front();
        const dim3 block(lanes, warps);
        const auto coarse_tiles = tiles(coarse.grid.nx, coarse.grid.ny, warps);
        const auto fine_tiles = tiles(grid.nx, grid.ny, warps);
        const bool correction_mode = tensor_ == CudaTensorMode::correction;
        const bool all = tensor_ == CudaTensorMode::all;
        if (project.velocity) {
            record_fused_fine(grid, pressure, rhs, scratch, tile, stream, project);
            return;
        }
        const float* const fine_rhs = correction_mode ? residual_.data : rhs;
        for (int cycle = 0; cycle < cycles_; ++cycle) {
            if (correction_mode) {
                pressure_defect<<<fine_tiles, block, 0, stream>>>(grid, pressure, rhs, residual_.data,
                                                                 fine_error_.data, weight_.first);
                launch_tensor_stencil(grid, fine_error_.data, fine_rhs, scratch, 1, tile,
                                      TensorPressureStep{{weight_.second, weight_.second}},
                                      IdentityPressure{}, false, stream);
            } else {
                launch_fine(grid, pressure, rhs, scratch, tile, stream, IdentityPressure{});
            }
            if (all) {
                const dim3 groups(ceil_div(coarse.grid.nx, lanes / 2), coarse_tiles.y);
                restrict_tensor_mg<<<groups, block, 0, stream>>>(grid, scratch, fine_rhs, coarse.grid,
                                                                coarse.rhs.data, coarse.p.data, weight_.first);
            } else {
                restrict_mg<<<coarse_tiles, block, 0, stream>>>(grid, scratch, fine_rhs, coarse.grid,
                                                                coarse.rhs.data, coarse.p.data, weight_.first);
            }
            record_coarse(0, stream);
            // Apply prolongation when loading the stencil tile, then perform
            // two local sweeps and write directly to the persistent pressure.
            const ProlongPressure correction{coarse.grid, coarse.p.data};
            if (correction_mode) {
                launch_tensor_stencil(grid, scratch, fine_rhs, fine_error_.data, 2, tile,
                                      TensorPressureStep{weight_}, correction, false, stream);
                apply_pressure_error<<<ceil_div(grid.nx * grid.ny, reduce_threads),
                                       reduce_threads, 0, stream>>>(grid, pressure, fine_error_.data);
            } else if (all) {
                prolong_tensor<<<fine_tiles, block, 0, stream>>>(grid, scratch, correction);
                launch_fine(grid, scratch, rhs, pressure, tile, stream, IdentityPressure{});
            } else {
                launch_fine(grid, scratch, rhs, pressure, tile, stream, correction);
            }
        }
    }

private:
    const int cycles_;
    const CudaTensorMode tensor_;
    PressureRelaxation weight_{mg_weight, mg_weight};
    float post_ = mg_weight;
    std::vector<std::unique_ptr<Level>> levels_;
    DeviceBuffer<float> inverse_;
    DeviceBuffer<float> residual_, fine_error_;

    void record_fused_fine(Grid grid, float* pressure, const float* rhs, float* scratch, int tile,
                           cudaStream_t stream, ProjectFinePressure project) const {
        const auto& coarse = *levels_.front();
        float* coarse_p = coarse.p.data;
        float* coarse_scratch = coarse.scratch.data;
        const auto restrict_to = [&](float* guess) {
            return RestrictFinePressure{coarse.grid, coarse.rhs.data, guess, weight_.first};
        };
        launch_fine(grid, pressure, rhs, scratch, tile, stream, IdentityPressure{}, restrict_to(coarse_p));
        record_coarse(0, stream);

        // Keep the source and destination distinct on both grids. A neighboring CTA
        // may still need the old coarse correction while this CTA writes its new guess.
        // Use an even number of fused seams so the final sweep restores pressure.
        const int seams = 2 * ((cycles_ - 1) / 2);
        auto* p = scratch;
        auto* next = pressure;
        for (int i = 0; i < seams; ++i) {
            launch_fine<4>(grid, p, rhs, next, tile, stream, ProlongPressure{coarse.grid, coarse_p},
                           restrict_to(coarse_scratch));
            std::swap(p, next);
            std::swap(coarse_p, coarse_scratch);
            record_coarse(0, stream, coarse_p == coarse.scratch.data);
        }
        if (cycles_ % 2 == 0) {
            launch_fine(grid, scratch, rhs, pressure, tile, stream, ProlongPressure{coarse.grid, coarse_p});
            launch_fine(grid, pressure, rhs, scratch, tile, stream, IdentityPressure{}, restrict_to(coarse_p));
            record_coarse(0, stream);
        }
        launch_fine(grid, scratch, rhs, pressure, tile, stream, ProlongPressure{coarse.grid, coarse_p}, project);
    }

    template <int Depth = 2, class Correction, class Epilogue = NoPressureEpilogue>
    void launch_fine(Grid grid, const float* p, const float* rhs, float* out, int tile, cudaStream_t stream,
                     Correction correction, Epilogue finish = {}) const {
        if constexpr (Depth == 2 && !Epilogue::halo) {
            if (tensor_ == CudaTensorMode::correction || tensor_ == CudaTensorMode::all) {
                launch_tensor_stencil(grid, p, rhs, out, 2, tile, TensorPressureStep{weight_}, correction,
                                      tensor_ == CudaTensorMode::all, stream);
                return;
            }
        }
        const dim3 block(lanes, warps);
        const auto size = tiles(grid.nx, grid.ny, tile);
        switch (tile) {
            case 4: jacobi_tile<Depth, 4, Correction, Epilogue, true><<<size, block, 0, stream>>>(grid, p, rhs, out, weight_, correction, finish); break;
            case 8: jacobi_tile<Depth, 8, Correction, Epilogue, true><<<size, block, 0, stream>>>(grid, p, rhs, out, weight_, correction, finish); break;
            case 16: jacobi_tile<Depth, 16, Correction, Epilogue, true><<<size, block, 0, stream>>>(grid, p, rhs, out, weight_, correction, finish); break;
            case 32: jacobi_tile<Depth, 32, Correction, Epilogue, true><<<size, block, 0, stream>>>(grid, p, rhs, out, weight_, correction, finish); break;
        }
    }

    template <class T>
    static void upload(DeviceBuffer<T>& buffer, const std::vector<T>& host) {
        buffer.reserve(int(host.size()));
        check(cudaMemcpy(buffer.data, host.data(), sizeof(T) * host.size(), cudaMemcpyHostToDevice));
    }

    static void upload_weights(DeviceBuffer<float>& buffer, const std::vector<double>& weights) {
        std::vector<float> fp32(weights.size());
        std::transform(weights.begin(), weights.end(), fp32.begin(), [](double w) { return float(w); });
        upload(buffer, fp32);
    }

    void add_level(const pressure_mg::Geometry& geometry) {
        auto l = std::make_unique<Level>();
        const int n = int(geometry.cells.size());
        std::vector<uint8_t> flags(n);
        std::vector<float4> faces(n);
        std::vector<float2> diagonal(n);
        for (int i = 0; i < n; ++i) {
            const auto& c = geometry.cells[i];
            flags[i] = (!c.left ? Left : 0) | (!c.right ? Right : 0) |
                       (!c.top ? Top : 0) | (!c.bottom ? Bottom : 0) |
                       (!c.active ? Solid : 0) | (c.outlet ? Outlet : 0) |
                       (!c.regular() ? weighted_faces : 0);
            faces[i] = make_float4(float(c.left), float(c.right), float(c.top), float(c.bottom));
            diagonal[i] = make_float2(float(c.outlet), float(c.inverse));
        }
        upload(l->flags, flags);
        upload(l->faces, faces);
        upload(l->diagonal, diagonal);
        upload_weights(l->x_interp, geometry.x_interp);
        upload_weights(l->y_interp, geometry.y_interp);
        l->p.reserve(n);
        l->scratch.reserve(n);
        l->rhs.reserve(n);
        l->grid = {geometry.width, geometry.height, l->flags.data, l->faces.data, l->diagonal.data,
                   l->x_interp.data, l->y_interp.data};
        levels_.push_back(std::move(l));
    }

    void record_coarse(std::size_t index, cudaStream_t stream, bool alternate = false) const {
        const auto& l = *levels_[index];
        auto* p = alternate ? l.scratch.data : l.p.data;
        auto* scratch = alternate ? l.p.data : l.scratch.data;
        const dim3 block(lanes, warps);
        if (index + 1 == levels_.size()) {
            const int n = l.grid.nx * l.grid.ny;
            solve_coarsest_mg<<<ceil_div(n, warps), block, 0, stream>>>(inverse_.data, l.rhs.data, p, n);
            return;
        }
        const auto& coarse = *levels_[index + 1];
        const auto current_tiles = tiles(l.grid.nx, l.grid.ny, warps);
        const auto coarse_tiles = tiles(coarse.grid.nx, coarse.grid.ny, warps);
        const auto smooth = [&](const float* p, float* next, float weight) {
            if (tensor_ == CudaTensorMode::off) {
                smooth_mg<<<current_tiles, block, 0, stream>>>(l.grid, p, l.rhs.data, next, weight);
            } else {
                constexpr int height = (warps * TensorBrick::width / lanes) * TensorBrick::height;
                smooth_tensor_mg<<<tiles(l.grid.nx, l.grid.ny, height), block, 0, stream>>>(
                    l.grid, p, l.rhs.data, next, weight, tensor_ == CudaTensorMode::all);
            }
        };
        smooth(p, scratch, weight_.second);
        if (tensor_ == CudaTensorMode::all) {
            const dim3 groups(ceil_div(coarse.grid.nx, lanes / 2), coarse_tiles.y);
            restrict_tensor_mg<<<groups, block, 0, stream>>>(l.grid, scratch, l.rhs.data, coarse.grid,
                                                            coarse.rhs.data, coarse.p.data, weight_.first);
        } else {
            restrict_mg<<<coarse_tiles, block, 0, stream>>>(l.grid, scratch, l.rhs.data, coarse.grid,
                                                            coarse.rhs.data, coarse.p.data, weight_.first);
        }
        record_coarse(index + 1, stream);
        const ProlongPressure correction{coarse.grid, coarse.p.data};
        if (tensor_ == CudaTensorMode::all) {
            prolong_tensor<<<current_tiles, block, 0, stream>>>(
                l.grid, scratch, correction);
        } else {
            prolong_mg<<<current_tiles, block, 0, stream>>>(l.grid, scratch, correction);
        }
        smooth(scratch, p, post_);
    }
};
