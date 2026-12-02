#include "cuda_stepper.h"

#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/block/block_reduce.cuh>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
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
};

__device__ float2 add(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
__device__ float2 lerp(float2 a, float2 b, float f) {
    return make_float2(fmaf(f, b.x - a.x, a.x), fmaf(f, b.y - a.y, a.y));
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

__global__ void diffuse(Grid g, const float2* old, const float2* rhs, float2* next,
                        float a, float inverse) {
    const int x = blockIdx.x * lanes + threadIdx.x;
    const int y0 = blockIdx.y * rows + threadIdx.y;
    if (x >= g.nx) return;
    #pragma unroll
    for (int offset = 0; offset < rows; offset += warps) {
        const int y = y0 + offset;
        if (y >= g.ny) continue;
        const int i = g.index(x, y);
        // Solid velocities started at zero in advection and stay zero in both buffers.
        const auto flags = g.cells[i];
        // 无滑移：固壁邻点按速度 0 代入（solver.py 的 _neighbors(wall=0)）；域边界仍是复制自身。
        const auto zero = make_float2(0.0f, 0.0f);
        const auto l = x > 0 && (g.cells[i - 1] & Solid) ? zero : old[flags & Left ? i : i - 1];
        const auto r = x + 1 < g.nx && (g.cells[i + 1] & Solid) ? zero : old[flags & Right ? i : i + 1];
        const auto t = y > 0 && (g.cells[i - g.nx] & Solid) ? zero : old[flags & Top ? i : i - g.nx];
        const auto b = y + 1 < g.ny && (g.cells[i + g.nx] & Solid) ? zero : old[flags & Bottom ? i : i + g.nx];
        const auto sum = add(add(add(l, r), t), b);
        next[i] = flags & Solid ? make_float2(0.0f, 0.0f)
                                : make_float2(fmaf(a, sum.x, rhs[i].x) * inverse,
                                              fmaf(a, sum.y, rhs[i].y) * inverse);
    }
}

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

__global__ void vorticity(Grid g, const float2* v, float* curl) {
    const int x = blockIdx.x * lanes + threadIdx.x;
    const int y = blockIdx.y * warps + threadIdx.y;
    if (x < g.nx && y < g.ny) curl[g.index(x, y)] = vorticity_at(g, v, x, y);
}

struct Maximum {
    __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

__global__ void confinement(Grid g, const float* curl, float2* force, float* peaks, float epsilon) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float peak = 0.0f;
    if (i < g.nx * g.ny) {
        const int x = i % g.nx, y = i / g.nx;
        const float gx = 0.5f * (fabsf(curl[g.right(i, x)]) - fabsf(curl[g.left(i, x)]));
        const float gy = 0.5f * (fabsf(curl[g.bottom(i, y)]) - fabsf(curl[g.top(i, y)]));
        const float norm = hypotf(gx, gy);
        const float inv = curl[i] / (norm + epsilon);
        const float2 f = make_float2(gy * inv, -gx * inv);
        force[i] = f;
        peak = norm * fabsf(inv);
        if (!isfinite(peak)) peak = CUDART_INF_F;
    }
    using Reduce = cub::BlockReduce<float, reduce_threads>;
    __shared__ Reduce::TempStorage storage;
    peak = Reduce(storage).Reduce(peak, Maximum{});
    if (threadIdx.x == 0) peaks[blockIdx.x] = peak;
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

__global__ void boundary(Grid g, const float2* velocity, const float2* force,
                         const float* scale, float2* out, float u_inf) {
    const int x = blockIdx.x * lanes + threadIdx.x;
    const int y = blockIdx.y * warps + threadIdx.y;
    if (x >= g.nx || y >= g.ny) return;
    const int i = g.index(x, y);
    // The CPU zeros the top row's v and copies the penultimate row to the bottom.
    const bool zero_v = y == 0 || g.ny == 2;
    const int yy = g.ny == 2 ? 1 : max(1, min(y, g.ny - 2));
    const int xx = min(x, g.nx - 2);
    float2 v = make_float2(0.0f, 0.0f);
    if (!(g.cells[i] & Solid)) {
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
    out[i] = v;
}

__global__ void pressure_rhs(Grid g, const float2* velocity, float* rhs) {
    const int x = blockIdx.x * lanes + threadIdx.x;
    const int y = blockIdx.y * warps + threadIdx.y;
    if (x >= g.nx || y >= g.ny) return;
    const int i = g.index(x, y);
    rhs[i] = g.cells[i] & Solid ? 0.0f : divergence_at(g, velocity, x, y);
}

template <int Depth, int CoreRows>
__global__ void jacobi_tile(Grid g, const float* __restrict__ initial, const float* __restrict__ rhs,
                            float* __restrict__ result, float omega) {
    static_assert(Depth <= max_pressure_halo, "the x halo must fit in one warp");
    constexpr int width = lanes + 2 * Depth;
    constexpr int height = CoreRows + 2 * Depth;
    constexpr int threads = lanes * warps;
    constexpr int tile_size = width * height;
    constexpr int cells_per_thread = (tile_size + threads - 1) / threads;
    __shared__ float p[2][tile_size];
    const unsigned thread = threadIdx.y * lanes + threadIdx.x;
    const int origin_x = int(blockIdx.x) * lanes - Depth;
    const int origin_y = int(blockIdx.y) * CoreRows - Depth;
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
        p[0][local] = inside ? initial[i] : 0.0f;
        if (inside) {
            global_index[slot] = i;
            last_sweep[slot] = min(min(sx, width - 1 - sx), min(sy, height - 1 - sy));
            b[slot] = rhs[i];
            flags[slot] = g.cells[i];
        }
    }
    __syncthreads();

    // Each local sweep consumes one layer of dependency halo. Only the final core
    // is written to global memory, so neighboring blocks always read the same iterate.
    #pragma unroll (Depth <= 4 ? Depth : 1)
    for (int sweep = 1; sweep <= Depth; ++sweep) {
        const auto& old = p[(sweep - 1) % 2];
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
            if (sweep < Depth) {
                p[sweep % 2][local] = next;
            } else {
                result[global_index[slot]] = next;
            }
        }
        if (sweep < Depth) __syncthreads();
    }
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
    const auto flags = g.cells[i];
    if (flags & Solid) {
        velocity[i] = make_float2(0.0f, 0.0f);
        return;
    }
    const float l = flags & Left ? center : p[i - 1];
    const float r = flags & Right ? center : p[i + 1];
    const float t = flags & Top ? center : p[i - g.nx];
    const float b = flags & Bottom ? center : p[i + g.nx];
    const auto v = provisional[i];
    velocity[i] = make_float2(v.x - 0.5f * (r - l), v.y - 0.5f * (b - t));
}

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
    switch (tile_rows) {
        case 4: jacobi_tile<Depth, 4><<<grid_size, block, 0, stream>>>(grid, old, rhs, next, omega); break;
        case 8: jacobi_tile<Depth, 8><<<grid_size, block, 0, stream>>>(grid, old, rhs, next, omega); break;
        case 16: jacobi_tile<Depth, 16><<<grid_size, block, 0, stream>>>(grid, old, rhs, next, omega); break;
        case 32: jacobi_tile<Depth, 32><<<grid_size, block, 0, stream>>>(grid, old, rhs, next, omega); break;
    }
}

template <std::size_t... Indices>
constexpr auto pressure_launchers(std::index_sequence<Indices...>) {
    return std::array{&launch_jacobi<int(Indices) + 1>...};
}

constexpr auto launch_pressure = pressure_launchers(std::make_index_sequence<max_pressure_halo>{});

}  // namespace

struct CudaStepper::Impl {
    Grid grid{};
    int count = 0, fluid_count = 0, reduction_blocks = 0;
    float dt = 0.0f;
    cudaStream_t stream = nullptr;
    cudaGraphExec_t graph = nullptr;
    DeviceBuffer<uint8_t> flags;
    DeviceBuffer<float2> velocity, advected, diffusion[2], provisional, force, points, sums, total;
    DeviceBuffer<float> pressure[2], rhs, curl, peaks, scale, frame;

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

    void capture(float u_inf, float a, float gain, int iterations, float omega, int halo, int tile_rows) {
        const dim3 block(lanes, warps);
        const auto tall_tiles = tiles(grid.nx, grid.ny, rows);
        const auto short_tiles = tiles(grid.nx, grid.ny, warps);
        cudaGraph_t captured = nullptr;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        try {
            advect<<<tall_tiles, block, 0, stream>>>(grid, velocity.data, advected.data, dt);
            const float2* intermediate = advected.data;
            if (a > 0.0f) {
                const int sweeps = std::max(4, iterations / 4);
                const float inverse = 1.0f / (1.0f + 4.0f * a);
                for (int sweep = 0; sweep < sweeps; ++sweep) {
                    auto* dest = diffusion[sweep % 2].data;
                    diffuse<<<tall_tiles, block, 0, stream>>>(grid, intermediate, advected.data, dest, a, inverse);
                    intermediate = dest;
                }
            }
            if (gain > 0.0f) {
                // Do not normalize differences below a few FP32 ulps of the flow scale.
                const float epsilon = std::max(1e-12f, 8 * std::numeric_limits<float>::epsilon() * std::abs(u_inf));
                vorticity<<<short_tiles, block, 0, stream>>>(grid, intermediate, curl.data);
                confinement<<<reduction_blocks, reduce_threads, 0, stream>>>(grid, curl.data, force.data, peaks.data, epsilon);
                force_scale<<<1, reduce_threads, 0, stream>>>(peaks.data, reduction_blocks, gain * u_inf, scale.data);
            }
            boundary<<<short_tiles, block, 0, stream>>>(grid, intermediate, force.data, scale.data, provisional.data, u_inf);
            pressure_rhs<<<short_tiles, block, 0, stream>>>(grid, provisional.data, rhs.data);
            auto* old = pressure[0].data;
            auto* next = pressure[1].data;
            for (int remaining = iterations; remaining > 0;) {
                const int depth = std::min(halo, remaining);
                launch_pressure[depth - 1](grid, old, rhs.data, next, omega, tile_rows, stream);
                std::swap(old, next);
                remaining -= depth;
            }
            if (old == pressure[0].data) {
                project<false><<<short_tiles, block, 0, stream>>>(grid, provisional.data, old, velocity.data, nullptr);
            } else {
                project<true><<<short_tiles, block, 0, stream>>>(grid, provisional.data, old, velocity.data, pressure[0].data);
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
                         float gain, int iterations, float omega, int pressure_halo, int pressure_tile_rows)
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
    auto& s = *impl_;
    s.count = nx * ny;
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
    }
    for (auto& buffer : s.pressure) buffer.reserve(s.count);
    s.rhs.reserve(s.count);
    if (gain > 0.0f) {
        s.force.reserve(s.count);
        s.curl.reserve(s.count);
        s.peaks.reserve(s.reduction_blocks);
        s.scale.reserve(1);
    }
    s.sums.reserve(s.reduction_blocks);
    s.total.reserve(1);
    s.upload(s.flags.data, cells.data(), s.count);
    check(cudaMemsetAsync(s.pressure[0].data, 0, sizeof(float) * s.count, s.stream));
    check(cudaMemsetAsync(s.rhs.data, 0, sizeof(float) * s.count, s.stream));
    initialize<<<s.reduction_blocks, reduce_threads, 0, s.stream>>>(s.grid, s.velocity.data, u_inf);
    check(cudaGetLastError());
    synchronize();
    s.capture(u_inf, a, gain, iterations, omega, pressure_halo, pressure_tile_rows);
}

CudaStepper::~CudaStepper() = default;
int CudaStepper::width() const { return impl_->grid.nx; }
int CudaStepper::height() const { return impl_->grid.ny; }
void CudaStepper::step() { check(cudaGraphLaunch(impl_->graph, impl_->stream)); }
void CudaStepper::synchronize() const { check(cudaStreamSynchronize(impl_->stream)); }

void CudaStepper::snapshot(float* velocity, float* pressure) const {
    const auto& s = *impl_;
    s.download(velocity, s.velocity.data, s.count);
    s.download(pressure, s.pressure[0].data, s.count);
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
