// Included by cuda_stepper.cu inside the CUDA implementation namespace.

constexpr int narrow_diffusion_halo = 8;

struct DiffusionWeights {
    float step[max_diffusion_steps]{};
};

template <bool SoA, int Size>
struct DiffusionShared;

template <int Size>
struct DiffusionShared<false, Size> {
    float2 p[Size];
    __device__ void store(int i, float2 v) { p[i] = v; }
    __device__ float2 load(int i) const { return p[i]; }
};

template <int Size>
struct DiffusionShared<true, Size> {
    float u[Size], v[Size];
    __device__ void store(int i, float2 p) { u[i] = p.x; v[i] = p.y; }
    __device__ float2 load(int i) const { return make_float2(u[i], v[i]); }
};

template <bool Clustered>
__device__ void diffuse_sync() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (Clustered) {
        cooperative_groups::this_cluster().sync();
        return;
    }
#endif
    __syncthreads();
}

template <int Depth, int CoreRows, bool SoA = false, bool Chebyshev = false,
          int Columns = 1, bool Clustered = false>
__global__ void diffuse_tile(Grid g, const float2* __restrict__ old,
                             const float2* __restrict__ rhs, float2* __restrict__ next,
                             float a, float inverse, DiffusionWeights weights, int active_depth) {
    constexpr int width = lanes * Columns;
    constexpr int ctas = Clustered ? Columns : 1;
    constexpr int local_columns = Columns / ctas;
    constexpr int local_width = lanes * local_columns;
    constexpr int strip = (CoreRows + 2 * Depth + warps - 1) / warps;
    const int depth = Columns == 1 ? Depth : active_depth;
    const int height = CoreRows + 2 * depth;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y / local_columns;
    const int local_x = lane + lanes * (threadIdx.y % local_columns);
    const int sx = local_x + local_width * (int(blockIdx.x) % ctas);
    const int x = (int(blockIdx.x) / ctas) * (width - 2 * depth) + sx - depth;
    const int origin_y = int(blockIdx.y) * CoreRows - depth;
    const int start_y = warp * strip;

    // Each lane owns one contiguous column segment. Only the two boundary
    // rows of a warp's segment cross shared memory between sweeps.
    __shared__ DiffusionShared<SoA, 4 * warps * local_width> edges;
    __shared__ DiffusionShared<SoA, 2 * Columns * warps * strip> seam;
    [[maybe_unused]] const auto* peer_seam = &seam;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (Clustered) {
        auto cluster = cooperative_groups::this_cluster();
        peer_seam = cluster.map_shared_rank(&seam, cluster.block_rank() ^ 1u);
    }
#endif
    float2 p[strip], source[strip];
    uint8_t flags[strip];
    #pragma unroll
    for (int slot = 0; slot < strip; ++slot) {
        const int sy = start_y + slot;
        const int y = origin_y + sy;
        if (sy < height && g.contains(x, y)) {
            const int i = g.index(x, y);
            p[slot] = old[i];
            source[slot] = old == rhs ? p[slot] : rhs[i];
            flags[slot] = g.diffusion_flags(i, x, y);
        } else {
            p[slot] = source[slot] = make_float2(0.0f, 0.0f);
            flags[slot] = Solid;
        }
    }

    #pragma unroll 1
    for (int sweep = 1; sweep <= depth; ++sweep) {
        const int edge = ((sweep % 2 * warps + warp) * 2) * local_width + local_x;
        edges.store(edge, p[0]);
        edges.store(edge + local_width, p[strip - 1]);
        const int side = sx / lanes;
        [[maybe_unused]] const int seam_base = ((sweep % 2 * Columns + side) * warps + warp) * strip;
        if constexpr (Columns > 1) {
            if (sx == lanes - 1 || sx == lanes) {
                #pragma unroll
                for (int slot = 0; slot < strip; ++slot) seam.store(seam_base + slot, p[slot]);
            }
        }
        diffuse_sync<Clustered>();
        float2 top = warp ? edges.load(edge - local_width) : p[0];
        float2 center = p[0];
        const bool active_x = sx >= sweep && sx < width - sweep;
        [[maybe_unused]] const float step = Chebyshev ? weights.step[sweep - 1] : 0.0f;
        #pragma unroll
        for (int slot = 0; slot < strip; ++slot) {
            const float2 bottom = slot + 1 < strip ? p[slot + 1]
                : (warp + 1 < warps ? edges.load(edge + 2 * local_width) : center);
            const int sy = start_y + slot;
            if (sy >= sweep && sy < height - sweep) {
                auto left = make_float2(__shfl_up_sync(0xffffffff, center.x, 1),
                                        __shfl_up_sync(0xffffffff, center.y, 1));
                auto right = make_float2(__shfl_down_sync(0xffffffff, center.x, 1),
                                         __shfl_down_sync(0xffffffff, center.y, 1));
                if constexpr (Columns > 1) {
                    if (sx == lanes) left = peer_seam->load(seam_base - warps * strip + slot);
                    if (sx == lanes - 1) right = peer_seam->load(seam_base + warps * strip + slot);
                }
                if (active_x) {
                    const uint8_t cell = flags[slot];
                    const auto l = cell & Left ? center : left;
                    const auto r = cell & Right ? center : right;
                    const auto t = cell & Top ? center : top;
                    const auto b = cell & Bottom ? center : bottom;
                    const auto sum = add(add(add(l, r), t), b);
                    if (cell & Solid) {
                        p[slot] = make_float2(0.0f, 0.0f);
                    } else if constexpr (Chebyshev) {
                        const float rx = fmaf(a, sum.x - 4.0f * center.x, source[slot].x - center.x);
                        const float ry = fmaf(a, sum.y - 4.0f * center.y, source[slot].y - center.y);
                        p[slot] = make_float2(fmaf(step, rx, center.x), fmaf(step, ry, center.y));
                    } else {
                        p[slot] = make_float2(fmaf(a, sum.x, source[slot].x) * inverse,
                                              fmaf(a, sum.y, source[slot].y) * inverse);
                    }
                }
            }
            // Advance using the previous sweep's values even after p[slot]
            // has been overwritten by the new iterate.
            top = center;
            center = bottom;
        }
    }

    // Other blocks must have finished their final distributed shared reads.
    if constexpr (Clustered) diffuse_sync<Clustered>();
    if (sx < depth || sx >= width - depth || x >= g.nx) return;
    #pragma unroll
    for (int slot = 0; slot < strip; ++slot) {
        const int sy = start_y + slot;
        const int y = origin_y + sy;
        if (sy >= depth && sy < height - depth && y < g.ny) {
            next[g.index(x, y)] = p[slot];
        }
    }
}

template <int Depth, int CoreRows, bool SoA, bool Chebyshev, int Columns, bool Clustered>
void launch_diffusion_tile(Grid g, const float2* old, const float2* rhs, float2* next,
                            float a, float inverse, cudaStream_t stream,
                            const DiffusionWeights& weights, int depth) {
    constexpr int ctas = Clustered ? Columns : 1;
    const int width = lanes * Columns - 2 * depth;
    const dim3 grid((1 + (g.nx - 1) / width) * ctas, 1 + (g.ny - 1) / CoreRows);
    const dim3 block(lanes, warps * Columns / ctas);
    auto kernel = diffuse_tile<Depth, CoreRows, SoA, Chebyshev, Columns, Clustered>;
    if constexpr (Clustered) {
        cudaLaunchAttribute cluster{};
        cluster.id = cudaLaunchAttributeClusterDimension;
        cluster.val.clusterDim = {ctas, 1, 1};
        cudaLaunchConfig_t config{};
        config.gridDim = grid;
        config.blockDim = block;
        config.stream = stream;
        config.attrs = &cluster;
        config.numAttrs = 1;
        check(cudaLaunchKernelEx(&config, kernel, g, old, rhs, next, a, inverse, weights, depth));
    } else {
        kernel<<<grid, block, 0, stream>>>(g, old, rhs, next, a, inverse, weights, depth);
    }
}

template <int Depth, bool SoA, bool Chebyshev, int Columns = 1, bool Clustered = false>
void launch_diffusion(Grid g, const float2* old, const float2* rhs, float2* next,
                       float a, float inverse, int tile_rows, cudaStream_t stream,
                       const DiffusionWeights& weights, int depth) {
    switch (tile_rows) {
        case 8: launch_diffusion_tile<Depth, 8, SoA, Chebyshev, Columns, Clustered>(g, old, rhs, next, a, inverse, stream, weights, depth); break;
        case 16: launch_diffusion_tile<Depth, 16, SoA, Chebyshev, Columns, Clustered>(g, old, rhs, next, a, inverse, stream, weights, depth); break;
        case 24: launch_diffusion_tile<Depth, 24, SoA, Chebyshev, Columns, Clustered>(g, old, rhs, next, a, inverse, stream, weights, depth); break;
        case 32: launch_diffusion_tile<Depth, 32, SoA, Chebyshev, Columns, Clustered>(g, old, rhs, next, a, inverse, stream, weights, depth); break;
    }
}

template <bool SoA, bool Chebyshev, std::size_t... Indices>
constexpr auto diffusion_launchers(std::index_sequence<Indices...>) {
    return std::array{&launch_diffusion<int(Indices) + 1, SoA, Chebyshev>...};
}

template <bool SoA, bool Chebyshev>
auto diffusion_launcher(int depth, bool cluster) {
    constexpr auto launchers =
        diffusion_launchers<SoA, Chebyshev>(std::make_index_sequence<narrow_diffusion_halo>{});
    if (cluster) return &launch_diffusion<max_diffusion_steps, SoA, Chebyshev, 2, true>;
    if (depth > narrow_diffusion_halo) return &launch_diffusion<max_diffusion_steps, SoA, Chebyshev, 2>;
    return launchers[depth - 1];
}

auto diffusion_launcher(int depth, CudaStencilOptions stencil) {
    if (stencil.diffusion_soa) {
        return stencil.diffusion_chebyshev ? diffusion_launcher<true, true>(depth, stencil.diffusion_cluster)
                                         : diffusion_launcher<true, false>(depth, stencil.diffusion_cluster);
    }
    return stencil.diffusion_chebyshev ? diffusion_launcher<false, true>(depth, stencil.diffusion_cluster)
                                      : diffusion_launcher<false, false>(depth, stencil.diffusion_cluster);
}
