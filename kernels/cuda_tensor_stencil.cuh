// Warp MMA layout from the PTX ISA m16n8k8 TF32 fragment description.

__device__ uint32_t tensor_bits(float value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t bits;
    asm("cvt.rn.tf32.f32 %0, %1;" : "=r"(bits) : "f"(value));
    return bits;
#else
    uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7f800000u) != 0x7f800000u) {
        bits = (bits + 0xfffu + ((bits >> 13) & 1u)) & ~0x1fffu;
    }
    return bits;
#endif
}

__device__ float tensor_round(float value) { return __uint_as_float(tensor_bits(value)); }
__device__ float2 tensor_round(float2 v) { return make_float2(tensor_round(v.x), tensor_round(v.y)); }

struct TensorPairs {
    float v[4]{};

    __device__ static int x(int slot) {
        return 2 * ((int(threadIdx.x) >> 2) + (slot >= 2 ? 8 : 0)) + (slot % 2);
    }
};

template <bool Rounded = false, class Read, class Coefficient>
__device__ TensorPairs tensor_mma(Read read, Coefficient coefficient) {
    const int group = threadIdx.x / 4, k = threadIdx.x % 4;
    TensorPairs d;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const auto pack = [&](int row, int col) {
        const float v = read(row, col);
        if constexpr (Rounded) return __float_as_uint(v);
        return tensor_bits(v);
    };
    const uint32_t a0 = pack(group, k);
    const uint32_t a1 = pack(group + 8, k);
    const uint32_t a2 = pack(group, k + 4);
    const uint32_t a3 = pack(group + 8, k + 4);
    const uint32_t b0 = tensor_bits(coefficient(k, group));
    const uint32_t b1 = tensor_bits(coefficient(k + 4, group));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d.v[0]), "+f"(d.v[1]), "+f"(d.v[2]), "+f"(d.v[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
    return d;
}

template <bool Rounded = false, class Read>
__device__ TensorPairs tensor_cross(Read sample, bool laplacian = false) {
    // A row packs two adjacent centers and their six distinct neighbors.
    return tensor_mma<Rounded>([&](int row, int k) {
        return k < 4 ? sample(2 * row + k - 1, 0)
                     : sample(2 * row + k % 2, k < 6 ? -1 : 1);
    }, [=](int k, int col) {
        if (col >= 2) return 0.0f;
        if (laplacian && k == col + 1) return -4.0f;
        return (k % 2 == col) ? 1.0f : 0.0f;
    });
}

struct TensorBrick {
    static constexpr int patch_width = 4, patch_height = 2;
    static constexpr int patches_per_row = 8;
    static constexpr int width = patches_per_row * patch_width;
    static constexpr int height = 16 / patches_per_row * patch_height;

    __device__ static int x(int row, int cell) {
        return row % patches_per_row * patch_width + cell % patch_width;
    }
    __device__ static int y(int row, int cell) {
        return row / patches_per_row * patch_height + cell / patch_width;
    }
    __device__ static int row(int slot) { return threadIdx.x / 4 + slot / 2 * 8; }
    __device__ static int cell(int slot) { return 2 * (threadIdx.x % 4) + slot % 2; }
};

template <bool Laplacian = false, class Read>
__device__ TensorPairs tensor_brick_cross(Read sample) {
    // Each row of A contains one 4x2 patch. B maps its eight cells to
    // their in-patch neighbors. The remaining faces come from the tile halo.
    constexpr int patch = TensorBrick::patch_width;
    auto sum = tensor_mma<true>([&](int row, int k) {
        return sample(TensorBrick::x(row, k), TensorBrick::y(row, k));
    }, [](int k, int cell) {
        if constexpr (Laplacian) {
            if (k == cell) return -4.0f;
        }
        const bool horizontal = k / patch == cell / patch && abs(k % patch - cell % patch) == 1;
        const bool vertical = k % patch == cell % patch && k / patch != cell / patch;
        return horizontal || vertical ? 1.0f : 0.0f;
    });
    #pragma unroll
    for (int slot = 0; slot < 4; ++slot) {
        const int row = TensorBrick::row(slot), cell = TensorBrick::cell(slot);
        const int x = TensorBrick::x(row, cell), y = TensorBrick::y(row, cell);
        sum.v[slot] += sample(x, y + (cell < patch ? -1 : 1));
        if (cell % patch == 0) sum.v[slot] += sample(x - 1, y);
        if (cell % patch == patch - 1) sum.v[slot] += sample(x + 1, y);
    }
    return sum;
}

struct TensorPressureStep {
    PressureRelaxation weight;

    __device__ float operator()(float p, float rhs, float sum, uint8_t mask, int sweep) const {
        if (mask & Outlet) return 0.0f;
        if (mask & Solid) return p;
        return fmaf(sweep == 2 ? weight.second : weight.first, 0.25f * (sum - rhs) - p, p);
    }
};

struct TensorDiffusionStep {
    float a, inverse;
    bool chebyshev;
    DiffusionWeights weight;

    __device__ float2 operator()(float2 p, float2 rhs, float2 sum, uint8_t mask, int sweep) const {
        if (mask & Solid) return make_float2(0.0f, 0.0f);
        if (chebyshev) {
            return make_float2(fmaf(weight.step[sweep - 1], fmaf(a, sum.x - 4.0f * p.x, rhs.x - p.x), p.x),
                               fmaf(weight.step[sweep - 1], fmaf(a, sum.y - 4.0f * p.y, rhs.y - p.y), p.y));
        }
        return make_float2(fmaf(a, sum.x, rhs.x) * inverse, fmaf(a, sum.y, rhs.y) * inverse);
    }
};

struct IdentityVelocity {
    __device__ float2 operator()(int, int, uint8_t, float2 v) const { return v; }
};

template <class Value>
struct TensorTile {
    static constexpr bool vector = std::is_same_v<Value, float2>;
    static constexpr int components = vector ? 2 : 1;
    float* data;
    int plane;

    __device__ Value read(int i) const {
        if constexpr (vector) return make_float2(data[i], data[plane + i]);
        else return data[i];
    }

    __device__ void write(int i, Value value) const {
        if constexpr (vector) {
            data[i] = value.x;
            data[plane + i] = value.y;
        } else {
            data[i] = value;
        }
    }
};

template <class Value>
__device__ Value tensor_tile_wall_sum(Value sum, TensorTile<Value> before, int i, int stride, uint8_t wall) {
    const Value center = before.read(i);
    const auto add_face = [&](int offset) {
        const auto neighbor = before.read(i + offset);
        if constexpr (TensorTile<Value>::vector) {
            sum.x += center.x - neighbor.x;
            sum.y += center.y - neighbor.y;
        } else {
            sum += center - neighbor;
        }
    };
    if (wall & Left) add_face(-1);
    if (wall & Right) add_face(1);
    if (wall & Top) add_face(-stride);
    if (wall & Bottom) add_face(stride);
    return sum;
}

constexpr int tensor_tile_width = lanes;
constexpr int tensor_tile_stride = tensor_tile_width + 4;

__host__ __device__ constexpr int tensor_padded_height(int height) {
    return (1 + (height - 1) / TensorBrick::height) * TensorBrick::height + 2;
}

template <class Value, class Step, class Load, bool AddBack>
__global__ void tensor_temporal_stencil(Grid g, const Value* old, const Value* rhs, Value* next,
                                        int depth, int core_rows, const __grid_constant__ Step update,
                                        Load load, bool low_rhs, const Value* addend) {
    constexpr uint8_t outside = 128;
    constexpr int width = tensor_tile_width, stride = tensor_tile_stride;
    constexpr int bricks_x = width / TensorBrick::width;
    const int height = core_rows + 2 * depth;
    const int padded_height = tensor_padded_height(height);
    const int plane = stride * padded_height;
    const int tile_size = plane * TensorTile<Value>::components;
    const int x0 = int(blockIdx.x) * (width - 2 * depth) - depth;
    const int y0 = int(blockIdx.y) * core_rows - depth;
    extern __shared__ __align__(16) unsigned char storage[];
    auto* values = reinterpret_cast<float*>(storage);
    const TensorTile<Value> initial{values, plane}, alternate{values + tile_size, plane};
    const TensorTile<Value> source{values + 2 * tile_size, plane};
    auto* flags = reinterpret_cast<uint8_t*>(values + 3 * tile_size);
    for (int row = threadIdx.y; row < padded_height; row += warps) {
        const int x = x0 + threadIdx.x, y = y0 + row - 1;
        const int local = row * stride + threadIdx.x + 1;
        Value value{}, b{};
        uint8_t mask = outside;
        if (row > 0 && row <= height && g.contains(x, y)) {
            const int j = g.index(x, y);
            if constexpr (TensorTile<Value>::vector) mask = g.diffusion_flags(j, x, y);
            else mask = g.cells[j];
            const Value p = old[j];
            value = tensor_round(load(x, y, mask, p));
            b = old == rhs ? p : rhs[j];
            if (low_rhs) b = tensor_round(b);
        }
        initial.write(local, value);
        alternate.write(local, Value{});
        source.write(local, b);
        flags[local] = mask;
        if (threadIdx.x < 2) {
            const int halo = row * stride + (threadIdx.x ? width + 1 : 0);
            initial.write(halo, Value{});
            alternate.write(halo, Value{});
        }
    }
    const int bricks = bricks_x * ((padded_height - 2) / TensorBrick::height);
    for (int sweep = 1; sweep <= depth; ++sweep) {
        __syncthreads();
        const auto before = (sweep % 2) ? initial : alternate;
        const auto after = (sweep % 2) ? alternate : initial;
        for (int brick = threadIdx.y; brick < bricks; brick += warps) {
            const int bx = brick % bricks_x * TensorBrick::width;
            const int by = brick / bricks_x * TensorBrick::height;
            if (bx + TensorBrick::width <= sweep || bx >= width - sweep ||
                by + TensorBrick::height <= sweep || by >= height - sweep) continue;
            const int origin = (by + 1) * stride + bx + 1;
            const auto sample = [&](int x, int y, int component) {
                return before.data[component * plane + origin + y * stride + x];
            };
            const auto u = tensor_brick_cross([&](int x, int y) { return sample(x, y, 0); });
            [[maybe_unused]] TensorPairs v;
            if constexpr (TensorTile<Value>::vector) {
                v = tensor_brick_cross([&](int x, int y) { return sample(x, y, 1); });
            }
            #pragma unroll
            for (int slot = 0; slot < 4; ++slot) {
                const int row = TensorBrick::row(slot), cell = TensorBrick::cell(slot);
                const int x = bx + TensorBrick::x(row, cell), y = by + TensorBrick::y(row, cell);
                if (x < sweep || x >= width - sweep || y < sweep || y >= height - sweep) continue;
                const int i = (y + 1) * stride + x + 1;
                const auto mask = flags[i];
                if (mask & outside) continue;
                Value sum;
                if constexpr (TensorTile<Value>::vector) sum = make_float2(u.v[slot], v.v[slot]);
                else sum = u.v[slot];
                if (mask & (Left | Right | Top | Bottom)) sum = tensor_tile_wall_sum(sum, before, i, stride, mask);
                const auto result = update(before.read(i), source.read(i), sum, mask, sweep);
                if (sweep == depth) {
                    const int j = g.index(x0 + x, y0 + y);
                    if constexpr (AddBack) next[j] = add(addend[j], result);
                    else next[j] = result;
                } else {
                    after.write(i, tensor_round(result));
                }
            }
        }
    }
}

template <bool AddBack = false, class Value, class Step, class Load>
void launch_tensor_stencil(Grid g, const Value* old, const Value* rhs, Value* next, int depth,
                           int core_rows, Step step, Load load, bool low_rhs, cudaStream_t stream,
                           const Value* addend = nullptr) {
    const dim3 blocks(ceil_div(g.nx, tensor_tile_width - 2 * depth), ceil_div(g.ny, core_rows));
    const auto shared = std::size_t(tensor_tile_stride) * tensor_padded_height(core_rows + 2 * depth) *
                        (3 * sizeof(Value) + 1);
    if (shared > 48 * 1024) {
        constexpr int max_shared = tensor_tile_stride * tensor_padded_height(32 + 2 * max_diffusion_steps) *
                                   (3 * sizeof(Value) + 1);
        check(cudaFuncSetAttribute(tensor_temporal_stencil<Value, Step, Load, AddBack>,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, max_shared));
    }
    tensor_temporal_stencil<Value, Step, Load, AddBack><<<blocks, dim3(lanes, warps), shared, stream>>>(
        g, old, rhs, next, depth, core_rows, step, load, low_rhs, addend);
}

__global__ void diffusion_defect(Grid g, const float2* source, float2* residual, float2* error,
                                 float a, float first_weight) {
    const int x = int(blockIdx.x) * lanes + threadIdx.x;
    const int y = int(blockIdx.y) * warps + threadIdx.y;
    if (!g.contains(x, y)) return;
    const int i = g.index(x, y);
    const auto flags = g.diffusion_flags(i, x, y);
    float2 r{};
    if (!(flags & Solid)) {
        const auto center = source[i];
        const auto add_face = [&](int offset) {
            r.x += source[i + offset].x - center.x;
            r.y += source[i + offset].y - center.y;
        };
        if (!(flags & Left)) add_face(-1);
        if (!(flags & Right)) add_face(1);
        if (!(flags & Top)) add_face(-g.nx);
        if (!(flags & Bottom)) add_face(g.nx);
        r.x *= a;
        r.y *= a;
    }
    residual[i] = r;
    error[i] = make_float2(first_weight * r.x, first_weight * r.y);
}

__global__ void apply_diffusion_error(Grid g, const float2* b, float2* error) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < g.nx * g.ny) error[i] = add(b[i], error[i]);
}
