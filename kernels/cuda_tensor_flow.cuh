// Direct TF32 path for the spatial stencils outside the linear solvers.

struct TensorSample {
    int x0, x1, y0, y1;
    float fx, fy;
    bool finite;
};

__device__ TensorSample tensor_backtrace(Grid g, const float2* velocity, int x, int y, float dt) {
    x = min(x, g.nx - 1);
    const auto u = velocity[g.index(x, y)];
    float px = fmaf(-dt, u.x, float(x)), py = fmaf(-dt, u.y, float(y));
    const bool finite = isfinite(px) && isfinite(py);
    px = fminf(float(g.nx - 1), fmaxf(0.0f, px));
    py = fminf(float(g.ny - 1), fmaxf(0.0f, py));
    const int ix = int(px), iy = int(py);
    return {ix, min(ix + 1, g.nx - 1), iy, min(iy + 1, g.ny - 1), px - ix, py - iy, finite};
}

__global__ void advect_tensor(Grid g, const float2* velocity, float2* out, float dt) {
    constexpr int positions = 8;
    const int x0 = int(blockIdx.x) * positions;
    const int y = int(blockIdx.y) * warps + threadIdx.y;
    if (y >= g.ny) return;
    // B holds one column of interpolation weights per backtraced position.
    // Keep the diagonal products for the u and v rows of each position.
    const auto values = tensor_mma([&](int row, int k) {
        if (k >= 4) return 0.0f;
        const auto q = tensor_backtrace(g, velocity, x0 + row % positions, y, dt);
        const auto v = velocity[g.index(k & 1 ? q.x1 : q.x0, k & 2 ? q.y1 : q.y0)];
        return row < positions ? v.x : v.y;
    }, [&](int k, int col) {
        if (k >= 4) return 0.0f;
        const auto q = tensor_backtrace(g, velocity, x0 + col, y, dt);
        return (k & 1 ? q.fx : 1.0f - q.fx) * (k & 2 ? q.fy : 1.0f - q.fy);
    });
    const int row = int(threadIdx.x) / 4;
    if (int(threadIdx.x) % 4 != row / 2) return;
    const int x = x0 + row;
    if (x >= g.nx) return;
    const int i = g.index(x, y);
    if (g.cells[i] & Solid) {
        out[i] = make_float2(0.0f, 0.0f);
    } else if (tensor_backtrace(g, velocity, x, y, dt).finite) {
        out[i] = make_float2(values.v[row % 2], values.v[row % 2 + 2]);
    } else {
        out[i] = make_float2(CUDART_NAN_F, CUDART_NAN_F);
    }
}

template <bool Vorticity>
__global__ void velocity_derivative_tensor(Grid g, const float2* velocity, float* out) {
    const int x0 = int(blockIdx.x) * lanes;
    const int y = int(blockIdx.y) * warps + threadIdx.y;
    if (y >= g.ny) return;
    const auto result = tensor_mma([&](int row, int k) {
        const int x = x0 + 2 * row + k / 4;
        const int term = k % 4;
        const int dx = term < 2 ? (term ? 1 : -1) : 0;
        const int dy = term >= 2 ? (term == 3 ? 1 : -1) : 0;
        const auto v = velocity[g.index(max(0, min(x + dx, g.nx - 1)), max(0, min(y + dy, g.ny - 1)))];
        return (term < 2) == Vorticity ? v.y : v.x;
    }, [](int k, int col) {
        if (k / 4 != col) return 0.0f;
        const float sign = k % 2 ? 0.5f : -0.5f;
        return Vorticity && k % 4 >= 2 ? -sign : sign;
    });
    if (threadIdx.x % 4) return;
    #pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
        const int x = x0 + TensorPairs::x(slot);
        if (x < g.nx) {
            const int i = g.index(x, y);
            out[i] = g.cells[i] & Solid ? 0.0f : result.v[slot];
        }
    }
}

struct TensorGradient {
    TensorPairs x, y;
};

template <class Sample>
__device__ TensorGradient gradient_tensor(Sample sample) {
    const auto horizontal = tensor_mma([&](int row, int k) {
        return k < 4 ? sample(2 * row + k - 1, 0)
                     : sample(2 * row + k % 2, k < 6 ? -1 : 1);
    }, [](int k, int col) {
        if (col < 2) {
            return k == col ? -0.5f : k == col + 2 ? 0.5f : 0.0f;
        }
        if (col < 4) {
            return k == col + 2 ? -0.5f : k == col + 4 ? 0.5f : 0.0f;
        }
        return 0.0f;
    });
    TensorGradient result{horizontal, {}};
    #pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
        result.y.v[slot] = __shfl_down_sync(0xffffffff, horizontal.v[slot], 1);
    }
    return result;
}

__global__ void confinement_tensor(Grid g, const float* curl, float2* force, float* peaks, float epsilon) {
    const int x0 = int(blockIdx.x) * lanes;
    const int y = int(blockIdx.y) * warps + threadIdx.y;
    float peak = 0.0f;
    if (y < g.ny) {
        const auto grad = gradient_tensor([&](int x, int dy) {
            return fabsf(tensor_pressure_at(g, curl, x0 + x, y + dy));
        });
        if (!(threadIdx.x % 4)) {
            #pragma unroll
            for (int slot = 0; slot < 4; ++slot) {
                const int x = x0 + TensorPairs::x(slot);
                if (x >= g.nx) continue;
                const int i = g.index(x, y);
                const float gx = grad.x.v[slot], gy = grad.y.v[slot];
                const float norm = hypotf(gx, gy);
                const float inv = tensor_round(curl[i]) / (norm + epsilon);
                force[i] = make_float2(gy * inv, -gx * inv);
                const float magnitude = norm * fabsf(inv);
                peak = fmaxf(peak, isfinite(magnitude) ? magnitude : CUDART_INF_F);
            }
        }
    }
    using Reduce = cub::BlockReduce<float, lanes, cub::BLOCK_REDUCE_WARP_REDUCTIONS, warps>;
    __shared__ Reduce::TempStorage storage;
    const float block_peak = Reduce(storage).Reduce(peak, Maximum{});
    if (threadIdx.x == 0 && threadIdx.y == 0) peaks[blockIdx.y * gridDim.x + blockIdx.x] = block_peak;
}

__global__ void project_tensor(Grid g, const float2* provisional, const float* p, float2* velocity) {
    const int x0 = int(blockIdx.x) * lanes;
    const int y = int(blockIdx.y) * warps + threadIdx.y;
    if (y >= g.ny) return;
    const auto grad = gradient_tensor([&](int x, int dy) { return tensor_pressure_at(g, p, x0 + x, y + dy); });
    if (threadIdx.x % 4) return;
    #pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
        const int x = x0 + TensorPairs::x(slot);
        if (x >= g.nx) continue;
        const int i = g.index(x, y);
        const auto flags = g.cells[i];
        if (flags & Solid) {
            velocity[i] = make_float2(0.0f, 0.0f);
        } else {
            const float mid = tensor_round(p[i]);
            float dx = grad.x.v[slot], dy = grad.y.v[slot];
            if (flags & Left) dx -= 0.5f * (mid - tensor_round(p[g.left(i, x)]));
            if (flags & Right) dx += 0.5f * (mid - tensor_round(p[g.right(i, x)]));
            if (flags & Top) dy -= 0.5f * (mid - tensor_round(p[g.top(i, y)]));
            if (flags & Bottom) dy += 0.5f * (mid - tensor_round(p[g.bottom(i, y)]));
            const auto v = provisional[i];
            velocity[i] = make_float2(v.x - dx, v.y - dy);
        }
    }
}
