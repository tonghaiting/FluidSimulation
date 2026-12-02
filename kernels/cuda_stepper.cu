#include "cuda_stepper.h"
#include "multigrid_geometry.h"

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <math_constants.h>
#include <cub/block/block_reduce.cuh>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

void check(cudaError_t result) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(result));
    }
}

template <typename T>
struct DeviceBuffer {
    T* data = nullptr;
    int capacity = 0;

    ~DeviceBuffer() { if (data) cudaFree(data); }
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void reserve(int count) {
        if (count <= capacity) return;
        if (data) {
            check(cudaFree(data));
            data = nullptr;
            capacity = 0;
        }
        check(cudaMalloc(&data, sizeof(T) * count));
        capacity = count;
    }
};

constexpr int lanes = 32;
constexpr int warps = 4;
constexpr int rows = 2 * warps;
constexpr int max_pressure_halo = lanes / 2;
constexpr int reduce_threads = 256;

enum Cell : uint8_t { Left = 1, Right = 2, Top = 4, Bottom = 8, Solid = 16, Outlet = 32 };

struct Grid {
    int nx, ny;
    const uint8_t* cells;

    __device__ int index(int x, int y) const { return y * nx + x; }
    __device__ bool contains(int x, int y) const {
        return x >= 0 && x < nx && y >= 0 && y < ny;
    }
    __device__ int left(int i, int x) const { return x > 0 ? i - 1 : i; }
    __device__ int right(int i, int x) const { return x + 1 < nx ? i + 1 : i; }
    __device__ int top(int i, int y) const { return y > 0 ? i - nx : i; }
    __device__ int bottom(int i, int y) const { return y + 1 < ny ? i + nx : i; }

    __device__ uint8_t diffusion_flags(int i, int x, int y) const {
        // Only the outer domain mirrors velocity. Stored solid velocities are zero.
        return (cells[i] & Solid) | (x == 0 ? Left : 0) | (x + 1 == nx ? Right : 0)
             | (y == 0 ? Top : 0) | (y + 1 == ny ? Bottom : 0);
    }
};

__device__ float2 add(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
__device__ float lerp(float a, float b, float f) { return fmaf(f, b - a, a); }
__device__ float2 lerp(float2 a, float2 b, float f) {
    return make_float2(lerp(a.x, b.x, f), lerp(a.y, b.y, f));
}

__device__ float2 sample(Grid g, const float2* v, float x, float y) {
    if (!isfinite(x) || !isfinite(y)) return make_float2(CUDART_NAN_F, CUDART_NAN_F);
    x = fminf(fmaxf(x, 0.0f), float(g.nx - 1));
    y = fminf(fmaxf(y, 0.0f), float(g.ny - 1));
    const int x0 = int(x), y0 = int(y);
    const int x1 = min(x0 + 1, g.nx - 1), y1 = min(y0 + 1, g.ny - 1);
    return lerp(lerp(v[g.index(x0, y0)], v[g.index(x1, y0)], x - x0),
                lerp(v[g.index(x0, y1)], v[g.index(x1, y1)], x - x0), y - y0);
}

template <class Value, class Read>
__device__ void load_cross_tile(Value (&tile)[rows + 2][lanes + 2], int nx, int ny, Read read) {
    const int x0 = blockIdx.x * lanes, y0 = blockIdx.y * rows;
    const auto load = [&](int sx, int sy) {
        const int x = max(0, min(nx - 1, x0 + sx - 1));
        const int y = max(0, min(ny - 1, y0 + sy - 1));
        tile[sy][sx] = read(x, y);
    };
    for (int sy = threadIdx.y; sy < rows + 2; sy += warps) load(threadIdx.x + 1, sy);
    if (threadIdx.y == 0 && threadIdx.x < 2 * rows) {
        load(threadIdx.x % 2 ? lanes + 1 : 0, threadIdx.x / 2 + 1);
    }
    __syncthreads();
}

__global__ void initialize(Grid g, float2* velocity, float u_inf) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < g.nx * g.ny) velocity[i] = make_float2(g.cells[i] & Solid ? 0.0f : u_inf, 0.0f);
}

__global__ void advect(Grid g, const float2* velocity, float2* out, float dt) {
    const int x = blockIdx.x * lanes + threadIdx.x;
    const int y0 = blockIdx.y * rows + threadIdx.y;
    if (x >= g.nx) return;
    #pragma unroll
    for (int offset = 0; offset < rows; offset += warps) {
        const int y = y0 + offset;
        if (y >= g.ny) continue;
        const int i = g.index(x, y);
        const float2 v = velocity[i];
        out[i] = g.cells[i] & Solid ? make_float2(0.0f, 0.0f)
                                   : sample(g, velocity, fmaf(-dt, v.x, float(x)), fmaf(-dt, v.y, float(y)));
    }
}

constexpr int max_diffusion_steps = 15;

std::array<float, max_diffusion_steps> chebyshev_weights(int count, double low, double high) {
    constexpr double pi = 3.14159265358979323846;
    std::array<float, max_diffusion_steps> result{};
    int extent = 1;
    while (extent < count) extent *= 2;
    int next = 0;
    // Visit roots across the interval, starting with the conservative step.
    for (int position = 0; position < extent; ++position) {
        int root = 0;
        for (int bit = 1, i = position; bit < extent; bit *= 2, i >>= 1) root = 2 * root + (i & 1);
        if (root >= count) continue;
        const double angle = pi * (root + 0.5) / count;
        result[next++] = float(2.0 / ((high + low) + (high - low) * std::cos(angle)));
    }
    return result;
}

#include "cuda_diffusion.cuh"

__device__ float divergence_at(Grid g, const float2* v, int x, int y) {
    const int i = g.index(x, y);
    return 0.5f * ((v[g.right(i, x)].x - v[g.left(i, x)].x)
                 + (v[g.bottom(i, y)].y - v[g.top(i, y)].y));
}

__device__ float vorticity_at(Grid g, const float2* v, int x, int y) {
    const int i = g.index(x, y);
    if (g.cells[i] & Solid) return 0.0f;
    return 0.5f * (v[g.right(i, x)].y - v[g.left(i, x)].y
                 - (v[g.bottom(i, y)].x - v[g.top(i, y)].x));
}

struct Maximum {
    __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

__device__ float2 confinement_force(float center, float left, float right, float top, float bottom,
                                    float epsilon, float& peak) {
    const float gx = 0.5f * (fabsf(right) - fabsf(left));
    const float gy = 0.5f * (fabsf(bottom) - fabsf(top));
    const float norm = hypotf(gx, gy);
    const float inv = center / (norm + epsilon);
    peak = norm * fabsf(inv);
    if (!isfinite(peak)) peak = CUDART_INF_F;
    return make_float2(gy * inv, -gx * inv);
}

__global__ void vorticity_confinement(Grid g, const float2* velocity, float2* force, float* peaks, float epsilon) {
    __shared__ float curl[rows + 2][lanes + 2];
    load_cross_tile(curl, g.nx, g.ny, [&](int x, int y) { return vorticity_at(g, velocity, x, y); });
    const int sx = threadIdx.x + 1, x = blockIdx.x * lanes + threadIdx.x;
    const int y0 = blockIdx.y * rows + threadIdx.y;
    float peak = 0.0f;
    #pragma unroll
    for (int row = 0; row < rows; row += warps) {
        if (!g.contains(x, y0 + row)) continue;
        const int sy = threadIdx.y + row + 1;
        float point_peak;
        force[g.index(x, y0 + row)] = confinement_force(curl[sy][sx], curl[sy][sx - 1], curl[sy][sx + 1],
                                                       curl[sy - 1][sx], curl[sy + 1][sx], epsilon, point_peak);
        peak = fmaxf(peak, point_peak);
    }
    using Reduce = cub::BlockReduce<float, lanes, cub::BLOCK_REDUCE_WARP_REDUCTIONS, warps>;
    __shared__ Reduce::TempStorage storage;
    peak = Reduce(storage).Reduce(peak, Maximum{});
    if (threadIdx.x == 0 && threadIdx.y == 0) peaks[blockIdx.y * gridDim.x + blockIdx.x] = peak;
}

__global__ void force_scale(const float* peaks, int count, float strength, float* scale) {
    float peak = 0.0f;
    for (int i = threadIdx.x; i < count; i += blockDim.x) peak = fmaxf(peak, peaks[i]);
    using Reduce = cub::BlockReduce<float, reduce_threads>;
    __shared__ Reduce::TempStorage storage;
    peak = Reduce(storage).Reduce(peak, Maximum{});
    if (threadIdx.x == 0) {
        *scale = !isfinite(peak) ? CUDART_NAN_F : (peak > 1e-12f ? strength / peak : 0.0f);
    }
}

__device__ float2 boundary_at(Grid g, const float2* velocity, const float2* force,
                             const float* scale, float u_inf, int x, int y) {
    // The CPU zeros the top row's v and copies the penultimate row to the bottom.
    const bool zero_v = y == 0 || g.ny == 2;
    const int yy = g.ny == 2 ? 1 : max(1, min(y, g.ny - 2));
    const int xx = min(x, g.nx - 2);
    float2 v = make_float2(0.0f, 0.0f);
    if (!(g.cells[g.index(x, y)] & Solid)) {
        if (xx == 0) {
            v.x = u_inf;
        } else {
            const int src = g.index(xx, yy);
            v = velocity[src];
            if (force) {
                v = make_float2(fmaf(*scale, force[src].x, v.x), fmaf(*scale, force[src].y, v.y));
            }
            if (zero_v) v.y = 0.0f;
        }
    }
    return v;
}

__global__ void boundary(Grid g, const float2* velocity, const float2* force,
                         const float* scale, float2* out, float u_inf) {
    const int x = blockIdx.x * lanes + threadIdx.x;
    const int y = blockIdx.y * warps + threadIdx.y;
    if (g.contains(x, y)) out[g.index(x, y)] = boundary_at(g, velocity, force, scale, u_inf, x, y);
}

__global__ void boundary_pressure_rhs(Grid g, const float2* velocity, const float2* force,
                                      const float* scale, float2* out, float* rhs, float u_inf) {
    __shared__ float2 tile[rows + 2][lanes + 2];
    load_cross_tile(tile, g.nx, g.ny, [&](int x, int y) { return boundary_at(g, velocity, force, scale, u_inf, x, y); });
    const int sx = threadIdx.x + 1, x = blockIdx.x * lanes + threadIdx.x;
    const int y0 = blockIdx.y * rows + threadIdx.y;
    #pragma unroll
    for (int row = 0; row < rows; row += warps) {
        if (!g.contains(x, y0 + row)) continue;
        const int i = g.index(x, y0 + row), sy = threadIdx.y + row + 1;
        out[i] = tile[sy][sx];
        rhs[i] = g.cells[i] & Solid ? 0.0f : 0.5f * ((tile[sy][sx + 1].x - tile[sy][sx - 1].x) +
                                                     (tile[sy + 1][sx].y - tile[sy - 1][sx].y));
    }
}

__global__ void pressure_rhs(Grid g, const float2* velocity, float* rhs) {
    const int x = blockIdx.x * lanes + threadIdx.x;
    const int y = blockIdx.y * warps + threadIdx.y;
    if (x >= g.nx || y >= g.ny) return;
    const int i = g.index(x, y);
    rhs[i] = g.cells[i] & Solid ? 0.0f : divergence_at(g, velocity, x, y);
}

struct IdentityPressure {
    __device__ float operator()(int, int, uint8_t, float p) const { return p; }
};

struct PressureRelaxation {
    float first, second;
};

struct NoPressureEpilogue {
    static constexpr int halo = 0;
};

template <int Depth, int CoreRows, class Correction = IdentityPressure,
          class Epilogue = NoPressureEpilogue, bool PairedSweeps = (Depth == 2)>
__global__ void jacobi_tile(Grid g, const float* __restrict__ initial, const float* __restrict__ rhs,
                            float* __restrict__ result, PressureRelaxation weight, Correction correct = {},
                            Epilogue finish = {}) {
    static_assert(Depth <= max_pressure_halo, "the x halo must fit in one warp");
    // Fused restriction and projection consume one extra layer of the final iterate.
    constexpr int margin = Depth + Epilogue::halo;
    constexpr int width = lanes + 2 * margin;
    constexpr int height = CoreRows + 2 * margin;
    constexpr int threads = lanes * warps;
    constexpr int tile_size = width * height;
    constexpr int cells_per_thread = (tile_size + threads - 1) / threads;
    __shared__ float p[2][tile_size];
    const unsigned thread = threadIdx.y * lanes + threadIdx.x;
    const int origin_x = int(blockIdx.x) * lanes - margin;
    const int origin_y = int(blockIdx.y) * CoreRows - margin;
    // Pack core and halo together so each warp covers consecutive shared cells.
    // Global coordinates and the last sweep for each cell are computed once.
    float b[cells_per_thread];
    uint8_t flags[cells_per_thread];
    int last_sweep[cells_per_thread];
    int global_index[cells_per_thread];
    #pragma unroll
    for (int slot = 0; slot < cells_per_thread; ++slot) {
        const unsigned local = thread + slot * threads;
        last_sweep[slot] = 0;
        if (local >= tile_size) continue;
        const int sx = local % width, sy = local / width;
        const int x = origin_x + sx, y = origin_y + sy;
        const bool inside = g.contains(x, y);
        const int i = inside ? g.index(x, y) : 0;
        if (inside) {
            global_index[slot] = i;
            last_sweep[slot] = min(min(sx, width - 1 - sx), min(sy, height - 1 - sy));
            b[slot] = rhs[i];
            flags[slot] = g.cells[i];
            p[0][local] = correct(x, y, flags[slot], initial[i]);
        } else {
            p[0][local] = 0.0f;
        }
    }
    __syncthreads();

    // Each local sweep consumes one layer of dependency halo. Only the final core
    // is written to global memory, so neighboring blocks always read the same iterate.
    #pragma unroll (Depth <= 4 ? Depth : 1)
    for (int sweep = 1; sweep <= Depth; ++sweep) {
        const auto& old = p[(sweep - 1) % 2];
        const float omega = PairedSweeps && sweep % 2 == 0 ? weight.second : weight.first;
        #pragma unroll
        for (int slot = 0; slot < cells_per_thread; ++slot) {
            if (sweep > last_sweep[slot]) continue;
            const unsigned local = thread + slot * threads;
            const auto cell = flags[slot];
            const float center = old[local];
            float next = center;
            if (cell & Outlet) {
                next = 0.0f;
            } else if (!(cell & Solid)) {
                const float l = cell & Left ? center : old[local - 1];
                const float r = cell & Right ? center : old[local + 1];
                const float t = cell & Top ? center : old[local - width];
                const float d = cell & Bottom ? center : old[local + width];
                next = fmaf(omega, 0.25f * (((l + r) + t) + d - b[slot]) - center, center);
            }
            if (sweep < Depth || Epilogue::halo) {
                p[sweep % 2][local] = next;
            }
            if (sweep == Depth && (!Epilogue::halo || last_sweep[slot] >= margin)) {
                result[global_index[slot]] = next;
            }
        }
        if (sweep < Depth) __syncthreads();
    }
    if constexpr (Epilogue::halo) {
        __syncthreads();
        finish.template write<width, CoreRows, margin>(g, p[Depth % 2], rhs, thread);
    }
}

template <class Read>
__device__ float2 project_at(uint8_t flags, float center, int stride, const float2* provisional, int i, Read read) {
    if (flags & Solid) return make_float2(0.0f, 0.0f);
    const float l = flags & Left ? center : read(-1);
    const float r = flags & Right ? center : read(1);
    const float t = flags & Top ? center : read(-stride);
    const float b = flags & Bottom ? center : read(stride);
    const auto v = provisional[i];
    return make_float2(v.x - 0.5f * (r - l), v.y - 0.5f * (b - t));
}

template <bool StorePressure>
__global__ void project(Grid g, const float2* provisional, const float* p, float2* velocity,
                        float* persistent_pressure) {
    const int x = blockIdx.x * lanes + threadIdx.x;
    const int y = blockIdx.y * warps + threadIdx.y;
    if (x >= g.nx || y >= g.ny) return;
    const int i = g.index(x, y);
    const float center = p[i];
    if constexpr (StorePressure) persistent_pressure[i] = center;
    velocity[i] = project_at(g.cells[i], center, g.nx, provisional, i, [&](int offset) { return p[i + offset]; });
}

struct ProjectFinePressure {
    static constexpr int halo = 1;
    const float2* provisional;
    float2* velocity;

    template <int Width, int CoreRows, int Margin>
    __device__ void write(Grid g, const float* p, const float*, int) const {
        const int x = blockIdx.x * lanes + threadIdx.x;
        const int y0 = blockIdx.y * CoreRows + threadIdx.y;
        if (x >= g.nx) return;
        #pragma unroll
        for (int dy = 0; dy < CoreRows; dy += warps) {
            const int y = y0 + dy;
            if (y >= g.ny) continue;
            const int i = g.index(x, y);
            const int local = (threadIdx.y + dy + Margin) * Width + threadIdx.x + Margin;
            velocity[i] = project_at(g.cells[i], p[local], Width, provisional, i,
                                     [&](int offset) { return p[local + offset]; });
        }
    }
};

struct AddPair {
    __device__ float2 operator()(float2 a, float2 b) const { return add(a, b); }
};

__global__ void divergence_partials(Grid g, const float2* velocity, const float* rhs, float2* sums) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float2 sum = make_float2(0.0f, 0.0f);
    if (i < g.nx * g.ny && !(g.cells[i] & Solid)) {
        const float before = rhs[i];
        const float after = divergence_at(g, velocity, i % g.nx, i / g.nx);
        sum = make_float2(before * before, after * after);
        if (!isfinite(velocity[i].x) || !isfinite(velocity[i].y)) sum.y = CUDART_NAN_F;
    }
    using Reduce = cub::BlockReduce<float2, reduce_threads>;
    __shared__ Reduce::TempStorage storage;
    sum = Reduce(storage).Reduce(sum, AddPair{});
    if (threadIdx.x == 0) sums[blockIdx.x] = sum;
}

__global__ void sum_partials(float2* sums, int count, float2* output) {
    float2 sum = make_float2(0.0f, 0.0f);
    for (int i = threadIdx.x; i < count; i += blockDim.x) sum = add(sum, sums[i]);
    using Reduce = cub::BlockReduce<float2, reduce_threads>;
    __shared__ Reduce::TempStorage storage;
    sum = Reduce(storage).Reduce(sum, AddPair{});
    if (threadIdx.x == 0) *output = sum;
}

__global__ void midpoint(Grid g, const float2* velocity, float2* points, int count, float dt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const auto p = points[i];
    const auto first = sample(g, velocity, p.x, p.y);
    points[i] = sample(g, velocity, fmaf(0.5f * dt, first.x, p.x), fmaf(0.5f * dt, first.y, p.y));
}

__global__ void downsample(Grid g, const float2* velocity, float* frame, int sub, int nx, int ny) {
    const int x = blockIdx.x * lanes + threadIdx.x;
    const int y = blockIdx.y * warps + threadIdx.y;
    if (x >= nx || y >= ny) return;
    float sum = 0.0f;
    for (int dy = 0; dy < sub; ++dy) {
        for (int dx = 0; dx < sub; ++dx) sum += vorticity_at(g, velocity, x * sub + dx, y * sub + dy);
    }
    frame[y * nx + x] = sum / float(sub * sub);
}

int ceil_div(int n, int d) { return 1 + (n - 1) / d; }
dim3 tiles(int nx, int ny, int height) { return dim3(ceil_div(nx, lanes), ceil_div(ny, height)); }

template <int Depth>
void launch_jacobi(Grid grid, const float* old, const float* rhs, float* next, float omega,
                   int tile_rows, cudaStream_t stream) {
    const dim3 block(lanes, warps);
    const auto grid_size = tiles(grid.nx, grid.ny, tile_rows);
    const PressureRelaxation weight{omega, omega};
    switch (tile_rows) {
        case 4: jacobi_tile<Depth, 4><<<grid_size, block, 0, stream>>>(grid, old, rhs, next, weight); break;
        case 8: jacobi_tile<Depth, 8><<<grid_size, block, 0, stream>>>(grid, old, rhs, next, weight); break;
        case 16: jacobi_tile<Depth, 16><<<grid_size, block, 0, stream>>>(grid, old, rhs, next, weight); break;
        case 32: jacobi_tile<Depth, 32><<<grid_size, block, 0, stream>>>(grid, old, rhs, next, weight); break;
    }
}

template <std::size_t... Indices>
constexpr auto pressure_launchers(std::index_sequence<Indices...>) {
    return std::array{&launch_jacobi<int(Indices) + 1>...};
}

constexpr auto launch_pressure = pressure_launchers(std::make_index_sequence<max_pressure_halo>{});

#include "cuda_tensor_stencil.cuh"
#include "cuda_multigrid.cuh"
#include "cuda_tensor_flow.cuh"

}  // namespace

struct CudaStepper::Impl {
    Grid grid{};
    int count = 0, fluid_count = 0, reduction_blocks = 0;
    float dt = 0.0f;
    cudaStream_t stream = nullptr;
    cudaGraphExec_t graph = nullptr;
    DeviceBuffer<uint8_t> flags;
    DeviceBuffer<float2> velocity, advected, diffusion[2], provisional, force, points, sums, total;
    DeviceBuffer<float2> diffusion_residual;
    DeviceBuffer<float> pressure[2], rhs, curl, peaks, scale, frame;
    const float2* diffused = nullptr;
    bool has_step = false;
    std::unique_ptr<CudaMultigrid> multigrid;

    ~Impl() {
        if (stream) cudaStreamSynchronize(stream);
        if (graph) cudaGraphExecDestroy(graph);
        if (stream) cudaStreamDestroy(stream);
    }

    template <typename T>
    void upload(T* device, const void* host, int size) const {
        check(cudaMemcpyAsync(device, host, sizeof(T) * size, cudaMemcpyHostToDevice, stream));
    }

    template <typename T>
    void download(void* host, const T* device, int size) const {
        check(cudaMemcpyAsync(host, device, sizeof(T) * size, cudaMemcpyDeviceToHost, stream));
    }

    void capture(float u_inf, float a, float gain, int iterations, float omega, int halo, int tile_rows,
                 int diffusion_halo, int diffusion_tile_rows, CudaStencilOptions stencil, bool fuse_field_passes) {
        const dim3 block(lanes, warps);
        const auto tall_tiles = tiles(grid.nx, grid.ny, rows);
        const auto short_tiles = tiles(grid.nx, grid.ny, warps);
        const bool all_tensor = stencil.tensor == CudaTensorMode::all;
        const bool tensor_correction = stencil.tensor == CudaTensorMode::correction;
        const bool tensor_diffusion = all_tensor || tensor_correction;
        cudaGraph_t captured = nullptr;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        try {
            if (all_tensor) {
                const dim3 groups(ceil_div(grid.nx, 8), short_tiles.y);
                advect_tensor<<<groups, block, 0, stream>>>(grid, velocity.data, advected.data, dt);
            } else {
                advect<<<tall_tiles, block, 0, stream>>>(grid, velocity.data, advected.data, dt);
            }
            const float2* intermediate = advected.data;
            if (a > 0.0f) {
                const float inverse = 1.0f / (1.0f + 4.0f * a);
                const int sweeps = stencil.diffusion_chebyshev ? stencil.diffusion_chebyshev
                                                              : std::max(4, iterations / 4);
                const auto steps = chebyshev_weights(stencil.diffusion_chebyshev, 1.0, 1.0 + 8.0 * a);
                int batch = 0;
                int remaining = sweeps;
                const float2* source = advected.data;
                if (tensor_correction) {
                    const float first = stencil.diffusion_chebyshev ? steps[0] : inverse;
                    diffusion_defect<<<short_tiles, block, 0, stream>>>(grid, source, diffusion_residual.data,
                                                                        diffusion[0].data, a, first);
                    source = diffusion_residual.data;
                    intermediate = diffusion[0].data;
                    batch = 1;
                    --remaining;
                }
                for (; remaining > 0;) {
                    const int depth = std::min(diffusion_halo, remaining);
                    auto* dest = diffusion[batch++ % 2].data;
                    DiffusionWeights weights;
                    std::copy_n(steps.data() + (sweeps - remaining), depth, weights.step);
                    if (!tensor_diffusion) {
                        diffusion_launcher(depth, stencil)(grid, intermediate, source, dest, a, inverse,
                                                            diffusion_tile_rows, stream, weights, depth);
                    } else if (tensor_correction && fuse_field_passes && remaining == depth) {
                        launch_tensor_stencil<true>(grid, intermediate, source, dest, depth, diffusion_tile_rows,
                                                    TensorDiffusionStep{a, inverse, stencil.diffusion_chebyshev != 0, weights},
                                                    IdentityVelocity{}, false, stream, advected.data);
                    } else {
                        launch_tensor_stencil(grid, intermediate, source, dest, depth, diffusion_tile_rows,
                                              TensorDiffusionStep{a, inverse, stencil.diffusion_chebyshev != 0, weights},
                                              IdentityVelocity{}, stencil.tensor == CudaTensorMode::all, stream);
                    }
                    intermediate = dest;
                    remaining -= depth;
                }
                if (tensor_correction && (!fuse_field_passes || sweeps == 1)) {
                    apply_diffusion_error<<<reduction_blocks, reduce_threads, 0, stream>>>(
                        grid, advected.data, diffusion[(batch - 1) % 2].data);
                }
            }
            diffused = intermediate;
            if (gain > 0.0f) {
                // Do not normalize differences below a few FP32 ulps of the flow scale.
                const float epsilon = std::max(1e-12f, 8 * std::numeric_limits<float>::epsilon() * std::abs(u_inf));
                const auto force_tiles = all_tensor ? short_tiles : tall_tiles;
                if (all_tensor) {
                    velocity_derivative_tensor<true><<<short_tiles, block, 0, stream>>>(grid, intermediate, curl.data);
                    confinement_tensor<<<short_tiles, block, 0, stream>>>(
                        grid, curl.data, force.data, peaks.data, epsilon);
                } else {
                    vorticity_confinement<<<tall_tiles, block, 0, stream>>>(
                        grid, intermediate, force.data, peaks.data, epsilon);
                }
                const int peak_blocks = int(force_tiles.x * force_tiles.y);
                force_scale<<<1, reduce_threads, 0, stream>>>(peaks.data, peak_blocks, gain * u_inf, scale.data);
            }
            if (!all_tensor && fuse_field_passes) {
                boundary_pressure_rhs<<<tall_tiles, block, 0, stream>>>(
                    grid, intermediate, force.data, scale.data, provisional.data, rhs.data, u_inf);
            } else {
                boundary<<<short_tiles, block, 0, stream>>>(grid, intermediate, force.data, scale.data, provisional.data, u_inf);
                if (all_tensor) {
                    velocity_derivative_tensor<false><<<short_tiles, block, 0, stream>>>(
                        grid, provisional.data, rhs.data);
                } else {
                    pressure_rhs<<<short_tiles, block, 0, stream>>>(grid, provisional.data, rhs.data);
                }
            }
            auto* old = pressure[0].data;
            auto* next = pressure[1].data;
            const bool fused_projection = multigrid && fuse_field_passes && !tensor_diffusion;
            if (multigrid) {
                multigrid->record(grid, old, rhs.data, next, tile_rows, stream,
                                  {provisional.data, fused_projection ? velocity.data : nullptr});
            } else {
                for (int remaining = iterations; remaining > 0;) {
                    const int depth = std::min(halo, remaining);
                    launch_pressure[depth - 1](grid, old, rhs.data, next, omega, tile_rows, stream);
                    std::swap(old, next);
                    remaining -= depth;
                }
            }
            if (all_tensor) {
                project_tensor<<<short_tiles, block, 0, stream>>>(grid, provisional.data, old, velocity.data);
            } else if (!fused_projection) {
                if (old == pressure[0].data) {
                    project<false><<<short_tiles, block, 0, stream>>>(grid, provisional.data, old, velocity.data, nullptr);
                } else {
                    project<true><<<short_tiles, block, 0, stream>>>(
                        grid, provisional.data, old, velocity.data, pressure[0].data);
                }
            }
            check(cudaGetLastError());
        } catch (...) {
            cudaStreamEndCapture(stream, &captured);
            if (captured) cudaGraphDestroy(captured);
            throw;
        }
        check(cudaStreamEndCapture(stream, &captured));
        const auto result = cudaGraphInstantiate(&graph, captured, 0);
        cudaGraphDestroy(captured);
        check(result);
    }
};

CudaStepper::CudaStepper(int nx, int ny, const bool* solid, float dt, float u_inf, float nu,
                         float gain, int iterations, float omega, int pressure_halo, int pressure_tile_rows,
                         int mg_cycles, int diffusion_halo, int diffusion_tile_rows, CudaStencilOptions stencil)
    : impl_(std::make_unique<Impl>()) {
    if (nx < 2 || ny < 2 || nx > (1 << 24) || ny > 65535 * warps ||
        nx > (std::numeric_limits<int>::max() - reduce_threads) / ny) {
        throw std::invalid_argument("unsupported CUDA grid dimensions");
    }
    const float a = std::max(0.0f, nu) * dt;
    if (!(dt > 0.0f) || !std::isfinite(dt) || !std::isfinite(u_inf) || !std::isfinite(nu) ||
        !std::isfinite(1.0f + 4.0f * a) || !std::isfinite(gain) ||
        !std::isfinite(gain * u_inf) || !std::isfinite(omega) ||
        iterations < 1 || iterations > 60 || pressure_halo < 1 || pressure_halo > max_pressure_halo) {
        throw std::invalid_argument("CUDA requires finite parameters, positive dt, 1–60 iterations and halo 1–16");
    }
    if (pressure_tile_rows != 4 && pressure_tile_rows != 8 && pressure_tile_rows != 16 &&
        pressure_tile_rows != 32) {
        throw std::invalid_argument("CUDA pressure tile height must be 4, 8, 16 or 32");
    }
    if (mg_cycles < 0 || mg_cycles > 60) {
        throw std::invalid_argument("CUDA mg_cycles must be between 0 and 60");
    }
    if (diffusion_halo < 1 || diffusion_halo > max_diffusion_steps ||
        diffusion_tile_rows < 8 || diffusion_tile_rows > 32 || diffusion_tile_rows % 8) {
        throw std::invalid_argument("CUDA diffusion requires halo 1–15 and tile height 8, 16, 24 or 32");
    }
    if (stencil.diffusion_chebyshev < 0 || stencil.diffusion_chebyshev > max_diffusion_steps ||
        !(stencil.pressure_chebyshev_min >= 0.0f && stencil.pressure_chebyshev_min < 2.0f) ||
        (stencil.pressure_chebyshev_min && !mg_cycles)) {
        throw std::invalid_argument("invalid Chebyshev step count or multigrid smoothing interval");
    }
    if (stencil.diffusion_cluster) {
        int device, supported;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&supported, cudaDevAttrClusterLaunch, device));
        if (!supported) throw std::invalid_argument("the CUDA device does not support cluster launch");
    }
    if (stencil.tensor != CudaTensorMode::off) {
        if (!mg_cycles || (stencil.tensor != CudaTensorMode::coarse &&
                          (stencil.diffusion_soa || stencil.diffusion_cluster))) {
            throw std::invalid_argument("TF32 requires multigrid and the regular shared tile layout");
        }
        int device, major;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
        if (major < 8) throw std::invalid_argument("TF32 MMA requires compute capability 8.0 or newer");
    }
    auto& s = *impl_;
    s.count = nx * ny;
    // Use the same fused fine-grid passes for FP32 multigrid at every resolution.
    bool fuse_field_passes = mg_cycles > 0 &&
                            (stencil.tensor == CudaTensorMode::off || stencil.tensor == CudaTensorMode::coarse);
    if (!fuse_field_passes && stencil.tensor != CudaTensorMode::all) {
        int device, l2_bytes;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, device));
        fuse_field_passes = l2_bytes > 0 && std::size_t(s.count) * (3 * sizeof(float)) >= std::size_t(l2_bytes);
    }
    s.reduction_blocks = ceil_div(s.count, reduce_threads);
    s.dt = dt;
    std::vector<uint8_t> cells(s.count);
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            const int i = y * nx + x;
            cells[i] = (x == 0 || solid[i - 1] ? Left : 0)
                     | (x == nx - 1 || solid[i + 1] ? Right : 0)
                     | (y == 0 || solid[i - nx] ? Top : 0)
                     | (y == ny - 1 || solid[i + nx] ? Bottom : 0)
                     | (solid[i] ? Solid : 0)
                     | (x == nx - 1 ? Outlet : 0);
            s.fluid_count += !solid[i];
        }
    }
    check(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
    s.flags.reserve(s.count);
    s.grid = {nx, ny, s.flags.data};
    s.velocity.reserve(s.count);
    s.advected.reserve(s.count);
    s.provisional.reserve(s.count);
    if (a > 0.0f) {
        for (auto& buffer : s.diffusion) buffer.reserve(s.count);
        if (stencil.tensor == CudaTensorMode::correction) s.diffusion_residual.reserve(s.count);
    }
    for (auto& buffer : s.pressure) buffer.reserve(s.count);
    s.rhs.reserve(s.count);
    if (gain > 0.0f) {
        s.force.reserve(s.count);
        const bool tensor_force = stencil.tensor == CudaTensorMode::all;
        if (tensor_force) s.curl.reserve(s.count);
        const auto blocks = tiles(nx, ny, tensor_force ? warps : rows);
        s.peaks.reserve(int(blocks.x * blocks.y));
        s.scale.reserve(1);
    }
    if (mg_cycles) {
        s.multigrid = std::make_unique<CudaMultigrid>(nx, ny, solid, mg_cycles, stencil.pressure_chebyshev_min,
                                                      stencil.tensor);
    }
    s.sums.reserve(s.reduction_blocks);
    s.total.reserve(1);
    s.upload(s.flags.data, cells.data(), s.count);
    check(cudaMemsetAsync(s.pressure[0].data, 0, sizeof(float) * s.count, s.stream));
    check(cudaMemsetAsync(s.rhs.data, 0, sizeof(float) * s.count, s.stream));
    initialize<<<s.reduction_blocks, reduce_threads, 0, s.stream>>>(s.grid, s.velocity.data, u_inf);
    check(cudaGetLastError());
    synchronize();
    s.capture(u_inf, a, gain, iterations, omega, pressure_halo, pressure_tile_rows,
              diffusion_halo, diffusion_tile_rows, stencil, fuse_field_passes);
}

CudaStepper::~CudaStepper() = default;
int CudaStepper::width() const { return impl_->grid.nx; }
int CudaStepper::height() const { return impl_->grid.ny; }
void CudaStepper::step() {
    check(cudaGraphLaunch(impl_->graph, impl_->stream));
    impl_->has_step = true;
}
void CudaStepper::synchronize() const { check(cudaStreamSynchronize(impl_->stream)); }

void CudaStepper::snapshot(float* velocity, float* pressure) const {
    const auto& s = *impl_;
    s.download(velocity, s.velocity.data, s.count);
    s.download(pressure, s.pressure[0].data, s.count);
    synchronize();
}

void CudaStepper::load_state(const float* velocity, const float* pressure) {
    auto& s = *impl_;
    s.upload(s.velocity.data, velocity, s.count);
    s.upload(s.pressure[0].data, pressure, s.count);
    synchronize();
    s.has_step = false;
}

void CudaStepper::solver_inputs(float* advected, float* diffused, float* pressure_rhs) const {
    const auto& s = *impl_;
    if (!s.has_step) throw std::logic_error("solver_inputs requires a completed step");
    s.download(advected, s.advected.data, s.count);
    s.download(diffused, s.diffused, s.count);
    s.download(pressure_rhs, s.rhs.data, s.count);
    synchronize();
}
std::pair<float, float> CudaStepper::divergence() const {
    const auto& s = *impl_;
    divergence_partials<<<s.reduction_blocks, reduce_threads, 0, s.stream>>>(s.grid, s.velocity.data, s.rhs.data, s.sums.data);
    sum_partials<<<1, reduce_threads, 0, s.stream>>>(s.sums.data, s.reduction_blocks, s.total.data);
    check(cudaGetLastError());
    float2 sums;
    s.download(&sums, s.total.data, 1);
    synchronize();
    if (!std::isfinite(sums.x) || !std::isfinite(sums.y)) throw std::runtime_error("non-finite CUDA velocity or divergence");
    if (s.fluid_count == 0) {
        const auto nan = std::numeric_limits<float>::quiet_NaN();
        return {nan, nan};
    }
    return {std::sqrt(sums.x / s.fluid_count), std::sqrt(sums.y / s.fluid_count)};
}

void CudaStepper::midpoint_velocities(const float* points, float* velocities, int count) {
    if (count == 0) return;
    auto& s = *impl_;
    s.points.reserve(count);
    s.upload(s.points.data, points, count);
    midpoint<<<ceil_div(count, reduce_threads), reduce_threads, 0, s.stream>>>(s.grid, s.velocity.data, s.points.data, count, s.dt);
    check(cudaGetLastError());
    s.download(velocities, s.points.data, count);
    synchronize();
}

void CudaStepper::vorticity_frame(float* frame, int sub) {
    auto& s = *impl_;
    const int nx = width() / sub, ny = height() / sub;
    s.frame.reserve(nx * ny);
    const dim3 block(lanes, warps);
    downsample<<<tiles(nx, ny, warps), block, 0, s.stream>>>(s.grid, s.velocity.data, s.frame.data, sub, nx, ny);
    check(cudaGetLastError());
    s.download(frame, s.frame.data, nx * ny);
    synchronize();
}

float CudaStepper::probe(int x, int y) const {
    const auto& s = *impl_;
    if (x < 0 || x >= width() || y < 0 || y >= height()) throw std::out_of_range("CUDA probe is outside the grid");
    float2 value;
    s.download(&value, s.velocity.data + y * width() + x, 1);
    synchronize();
    return value.y;
}
