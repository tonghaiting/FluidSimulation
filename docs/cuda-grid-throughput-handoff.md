# CUDA 跨网格吞吐与 L2 复用交接

记录日期 2026-12-01。本文面向接手 `FluidSimulation` CUDA 求解器的 agent，重点是 **1456×858** 和 **3648×2150**。验收目标是让每格成本随网格规模平稳变化，并减少大网格依赖前一个 kernel 把整场留在 L2 的情况。GPU 物理路径使用 FP32、CUDA C++、CUDA Graph 和 pybind11。

## 1. 结论和交接范围

- **主要缺口在跨 kernel 的整场数据复用。** 3648×2150 上，每批扩散要重新读入上一批速度和固定的平流 RHS，细压力节点也要交接压力迭代结果并重读同一份压力 RHS。这两个阶段贡献了大网格 **62.4%** 的新增 DRAM B/格。
- **速度扩散是最清楚的因果对照。** 中网格第二、三批的 L2 命中率分别为 88% 和约 100%。对同样的节点逐个清缓存，两者都掉到约 54%，与大网格正常跑时相近。这个对照控制了网格形状、输入和 kernel。
- **代码里的 L2 容量门槛已去掉。** 当前 FP32 多重网格固定走细网格融合路径。原来相邻一行导致的 5.6% 台阶已消失。两档目标网格仍有约 **17%** 的整步吞吐差。该剩余差距来自 GPU 实际流量、处理代价以及更深的粗级层次，主要量化证据见下表。
- **下一轮先看扩散 1→2 和 2→3 的边。** 分别量化 `advected` 的重复读取和 `diffusion[0/1]` 的全场写回。压力再看三次粗求解前后的细网格交接。记录大网格 B/格和两档绝对 MLUPS，避免把中网格变慢当成改进。

采样时分支为 `perf/cpu-multigrid`，Git HEAD 是 `8d736ed`。本文描述的多重网格、融合和调度来自当时的工作树。**交接要带当前源码改动和未跟踪的 CUDA 头文件。** 单独检出该 HEAD 会缺失这些路径。`build/cuda/` 属于 Git 忽略目录。原始报告和实验二进制在该目录，本文保留核心数字及可独立重建的探针。

## 2. 实测配置和结果

机器是 Windows 下的 RTX 5070 Laptop GPU，32 MiB L2，CUDA Toolkit 13.3，Nsight Compute 2026.2.1。控制变量为 `dt=1`、`u_inf=1`、`nu=182/300`、`gain=0.08*14/91`。圆柱中心取 `(round(.18*nx), round(.5*ny))`，半径随网格宽度取 `nx/16`。固定黏性和增益用来控制运算路径，两档的物理 Reynolds 数会随半径改变。

两档用 `tf32="off"`、`iters=60`、`mg_cycles=3`、`omega=1`，其余取默认 FP32 多重网格平滑选项。速度扩散 15 轮，分成三批 `H=5`，扩散核心高 24 行，细压力核心高 16 行。传给构造函数的 `pressure_halo=3` 对普通 Jacobi 有效，此处 MG 的细网格深度由调度器决定。

### 2.1 整步吞吐

持续 MLUPS = `nx × ny × 完成的物理步数 / (总秒数 × 10^6)`。格数包括边界与固体。宿主批量计时每批提交 32 步再同步，计时区排除绘图、粒子、回放、诊断及 D2H。CUPTI 的 Graph P50 来自设备首节点到尾节点的跨度，和宿主批量计时分别报告。

| 网格 | 格点数 | 当前持续 MLUPS | Graph P50 | 细压力阶段 | Graph 节点 |
|---|---:|---:|---:|---:|---:|
| 1456×858 | 1,249,248 | 1,478.3 | 0.818 ms | 0.335 ms | 98 |
| 3648×2150 | 7,843,200 | 1,224.1 | 6.373 ms | 2.514 ms | 122 |

Graph 时间折算约为 **0.655 和 0.813 ns/格**。这是并行吞吐折算，宿主 MLUPS 有不同的计时边界和统计聚合。较早的 16 档扫描里，跳过最初四步后，两档关键尺寸的 Graph P95 相对 P50 增量低于约 1%。本文研究的是切换网格规模会重现的性能差，和同一尺寸的短期样本散布分开看。

### 2.2 逐节点热缓存的显存账单

用 Nsight Compute 的 application replay、node 模式和 `--cache-control none`。将阶段内所有节点的 `dram__bytes.sum` 相加，再除以细网格格数。单位为 **每格、每物理步的 DRAM 读写字节**。

| 阶段 | 节点数，中 / 大 | 1456×858 B/格 | 3648×2150 B/格 | 新增 B/格 | 新增量占比 |
|---|---:|---:|---:|---:|---:|
| 平流 | 1 / 1 | 2.12 | 14.21 | 12.08 | 9.0% |
| 速度扩散 | 3 / 3 | 21.97 | 67.37 | **45.40** | **33.9%** |
| 涡量约束与全域归约 | 2 / 2 | 7.34 | 16.50 | 9.17 | 6.8% |
| 边界与压力 RHS | 1 / 1 | 9.80 | 27.90 | 18.10 | 13.5% |
| 细压力，含限制和投影 | 4 / 4 | 40.16 | 78.50 | **38.34** | **28.6%** |
| 粗压力 | 87 / 111 | 7.29 | 18.32 | 11.03 | 8.2% |
| **总计** | **98 / 122** | **88.67** | **222.80** | **134.13** | **100%** |

阶段的字节排序和耗时排序可以不同。边界与压力 RHS 的每格耗时也有明显增长。字节计数包含读写，粒度是节点。下面对具体字段的判断结合源码链路，计数本身无法把节点内剩余 traffic 分摊到各个指针。

### 2.3 冷暖对照

| 对照 | 1456×858 | 3648×2150 | 含义 |
|---|---:|---:|---|
| 整图，保留缓存 | 87.63 B/格 | 224.40 B/格 | 独立的整图计数和逐节点热计数数量接近 |
| 整图，Graph 入口清缓存 | 94.10 B/格 | 224.40 B/格 | 中网格在同一个物理步内还可以重新建立复用 |
| 逐节点清缓存，第二批扩散 L2 命中 | 53.88% | 54.13% | 中网格热档为 88.15% |
| 逐节点清缓存，第三批扩散 L2 命中 | 53.82% | 54.15% | 中网格热档约 100% |
| 逐节点清缓存，两个细压力接缝的 L2 命中 | 73.99% / 73.96% | 72.79% / 72.82% | 中网格热档约 100%，大网格热档约 73% |

逐节点清缓存的总计约 164 / 223 B/格。这个模式会改变脏行写回时机和计数归属，某些节点的 B/格会下降。适合用来验证命中率依赖，持续吞吐从正常执行环境获取。L2 命中率的分母是工具报告的 sector lookup，少数略超 100% 的 Nsight 输出按“约 100%”读。Nsight replay 与插桩的耗时不可直接当作日常整步 P50。 [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) · [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

## 3. Graph 数据流和字段生命周期

`CudaStepper::Impl::capture` 录下一个 nonblocking stream 中的物理步。`step()` 通过 `cudaGraphLaunch` 异步提交。Graph 保证节点执行依赖。各阶段间仍通过全局内存地址交接，后续 CTA 重新装载这些地址时可能命中 L2。

~~~text
velocity[n] -> advect -> advected = b_diff
                          |              |                 |
                          v              v                 v
                       diffuse 5      diffuse 5          diffuse 5
                         -> D0 ----------> D1 ------------> D0 = diffused
                                                               |
                                                               +-> vorticity_confinement -> force + peaks
                                                               |                             peaks -> force_scale
                                                               +-> boundary_pressure_rhs <- force + scale
                                                                            |
                                                     +----------------------+----------------------+
                                                     v                                             v
                                                 provisional                                  rhs = b_p
                                                     |                                             |
                                                     |   prior pressure + rhs -> MG3               |
                                                     +-> last fine post + project <----------------+
                                                                               -> velocity[n+1], pressure[n+1]
~~~

| 字段 | 元素大小 | 1456×858 | 3648×2150 | 用途 |
|---|---:|---:|---:|---|
| `velocity`、`advected`、两份 `diffusion[]`、`force`、`provisional` | 每场 `float2`，8 B/格 | 9.99 MB/场 | 62.75 MB/场 | 速度、扩散初始量和 RHS、力、投影前速度 |
| 两份 `pressure[]`、`rhs` | 每场 `float`，4 B/格 | 5.00 MB/场 | 31.37 MB/场 | 细压力迭代和压力 RHS |
| `flags` | `uint8_t` | 1.25 MB | 7.84 MB | 固体、方向边界和出口 |
| `peaks`、`scale` | 每 CTA 一值、全域一值 | 远小于整场 | 远小于整场 | 全域力归一化 |

MB 为十进制。32 MiB 约 33.55 MB。中网格扩散的初值、RHS、输出三份完整速度场合计约 30 MB，活跃部分可大量命中 L2。驻留还取决于 dirty 行、flags、其他阶段和替换行为。大网格连单个速度场都约 59.84 MiB，三份细压力标量场合计 94.12 MB。细压力节点之间还有来自粗级的缓存占用。容量计算解释机制，实际驻留以计数为准。

- `advect` 使用 `dim3(32,4)`，每 lane 一列，每线程最多两行，CTA 的核心是 32×8。半拉格朗日回溯先计算 `x-dt*u,y-dt*v`，钳制坐标后双线性取 4 个 `float2`，写 `advected`。下一物理步的平流读上一步投影产生的 `velocity`，这条边也存在步骤间的缓存局部性。
- `vorticity_confinement` 的 32×8 核心在 shared memory 建立 curl 和十字 halo，输出 `force` 和每 CTA 最大力幅值。`force_scale` 归约全域比例，后续 kernel 以它为真实全域依赖。
- `boundary_pressure_rhs` 在 shared memory 构造 32×8 速度 tile 和 halo，从临时速度和力生成最终的 `provisional`，顺便用左右、上下速度差生成 `rhs`。`provisional` 一直活到最终投影，`rhs` 跨四个细压力节点共用。
- `solver_inputs()` 会把 `advected`、末批 `diffused`、`rhs` 读回宿主。`snapshot()` 和 `load_state()` 固定访问 `pressure[0]`。若缩短缓冲生命周期或调整别名，先维护这些可观察结果。

入口 [Graph capture](../kernels/cuda_stepper.cu#L500) · [平流](../kernels/cuda_stepper.cu#L106) · [涡量约束](../kernels/cuda_stepper.cu#L170) · [边界和 RHS](../kernels/cuda_stepper.cu#L231) · [快照与求解器输入](../kernels/cuda_stepper.cu#L744)

## 4. 速度扩散的线程布局和掉性能的位置

### 4.1 算术与批次交接

速度的两个分量各自做五点 Jacobi。对非固体内部格点，`a = nu*dt`，数学关系如下。此处的性能数据采自无滑移修复前，当时固体邻点也用中心速度替代。现在扩散时固体邻点取零速度，只有域外邻点继续用中心速度替代。

~~~text
q0 = advected
q_new = (advected + a * (((left + right) + top) + bottom)) / (1 + 4*a)

kernel 1   old=advected     RHS=advected   5 sweeps -> diffusion[0]
kernel 2   old=diffusion[0] RHS=advected   5 sweeps -> diffusion[1]
kernel 3   old=diffusion[1] RHS=advected   5 sweeps -> diffusion[0]
~~~

CUDA 预计算 `inverse`，实际是 `fmaf(a,sum,rhs) * inverse`。逐位复现须保留 FMA、加法分组和乘法顺序。第一批 `old==rhs`，初值和 RHS 在加载时共用一份值，后两批分开读入两份 `float2`。

### 4.2 CTA 内部

| 参数 | `H=5`、核心高 24 行时 |
|---|---|
| block | `dim3(32,4)`，128 线程，4 warp |
| 输入 tile | `32×(24+2*5) = 32×34` |
| 输出 tile | `(32-2*5)×24 = 22×24` |
| 一个 lane | 固定一列，处理连续 9 行 |
| 每批 CTA 数，中 / 大 | 2,412 / 14,940 |
| 横向邻点 | 两分量分别用 `__shfl_up_sync` 和 `__shfl_down_sync` |
| 纵向邻点 | 本线程滚动寄存器行窗口，warp 分段间通过 shared memory 交接上下边缘 |
| 批间结果 | 仅写有效核心到全局地址，下一批重新装载自己的扩展区 |

`strip = ceil((24+2*5)/4) = 9`，首行 `warp*strip`。物理输入高度 34，最后两个 padding slot 初始化为零并标作固体。横向列 `x = bx*22 + lane - 5`。第 `sweep` 轮仅计算离人为 tile 边缘至少 `sweep` 层的活动区域。上下共享边缘双缓冲，CTA barrier 保证本轮读取本轮发布的旧边缘。

~~~cpp
// 示意，省略物理边界检查与同步。
p[slot] = old[i];
source[slot] = old == rhs ? p[slot] : rhs[i];

for (int sweep = 1; sweep <= depth; ++sweep) {
    // 发布 warp 边缘，shuffle 交换左右，滚动旧行窗口。
    // 利用 source[slot] 更新本线程的寄存器条带。
}

next[i] = p[slot];  // 核心写回，供下一批装载。
~~~

`H>8` 会进入两组横向 warp 的宽 tile，或者在指定模式下用 cluster。这会改变 tile 输入面积、寄存器条带长度和边缘交换成本。调 H 时须同时记录实际布局。

### 4.3 节点对照

| 扩散节点 | 1456 热 B/格 | 3648 热 B/格 | 1456 热 L2 | 1456 节点冷 L2 | 3648 热 L2 |
|---|---:|---:|---:|---:|---:|
| 1 | 5.61 | 17.50 | 81.40% | 52.21% | 52.61% |
| 2 | 8.17 | 24.80 | 88.15% | 53.88% | 54.13% |
| 3 | 8.18 | 25.07 | 约 100% | 53.82% | 54.14% |

第二、三批各多约 **17 B/格**。能在源码定位到的字段是 `old`、`rhs` 和 `next`。本批的五轮已经在片上复用旧速度和固定 RHS。两批之间仍有整场输出和重新装载，数据在大网格上更难留在 L2。若要证明减少某一个字段的收益，保持 launch 几何和算术不变做 A/B，例如只改 `old` 的交接或只改 RHS 的获取方式，再量化 DRAM。总计数无法把 17 B/格直接分给单个指针。

入口 [扩散 tile](../kernels/cuda_diffusion.cuh#L39) · [扩散模板选择](../kernels/cuda_diffusion.cuh#L199) · [批调度](../kernels/cuda_stepper.cu#L516)

## 5. 细压力和 V-cycle 的复用边界

### 5.1 四个细压力节点

下面是默认 MG3 的指针流。`BP` 是当前物理步的速度散度 RHS，`P` 是跨物理步持久的 `pressure[0]`，`S` 是另一份细网格 pressure scratch。`C0/C1` 是第一粗层的两份压力工作缓冲。粗递归每次完成一个供接下来延拓的校正。

~~~text
Fine0: P + BP          -> presmooth ×2 + restrict                                -> S, coarse_rhs, guess C0
                        -> Coarse 1                                              -> corrected C0
Fine1: S + BP + C0     -> prolong + post ×2 + next pre ×2 + restrict               -> P, coarse_rhs, guess C1
                        -> Coarse 2                                              -> corrected C1
Fine2: P + BP + C1     -> prolong + post ×2 + next pre ×2 + restrict               -> S, coarse_rhs, guess C0
                        -> Coarse 3                                              -> corrected C0
Fine3: S + BP + C0 + provisional -> prolong + post ×2 + project                    -> P, velocity[n+1]
~~~

内部格点的压力迭代计算 `jacobi = 0.25 * (((l+r)+t)+b - rhs)`，并用 `fmaf(omega,jacobi-center,center)` 松弛。墙面用中心值代替邻点，出口压力归零，普通固体分支保留中心。默认 MG 权重为 2/3，启用 pressure Chebyshev 时两次平滑权重分别取 `weight_.first`、`weight_.second`。四轮接缝沿用 `first, second, first, second`。

`fine_defect` 以 `-rhs + sum(open_neighbor - center)` 算缺陷，为粗级修正方程提供符号一致的 RHS。`RestrictFinePressure` 对相邻 2×2 的有效细格按原顺序加总，固体和出口细格缺陷为零，最右出口压力列从粗几何的常规细格范围排除。第一粗层初值也在限制里生成。延拓在 `ProlongPressure` 中按粗几何的插值权重做双线性插值，并处理墙面与出口。修改时须保留聚合边界和求和顺序。

### 5.2 线程、halo、shared memory

- 四个细节点都用 `dim3(32,4)`，核心 **32×16**，两档每节点分别有 **2,484 / 15,390 CTA**。
- `Depth=2` 的 Fine0/Fine3 输入 **38×22**，`margin=2+1=3`。Fine1/Fine2 为 `Depth=4`，输入 **42×26**，`margin=4+1=5`。多出的最后一层 halo 给限制或投影用。
- `local = threadIdx.y*32 + threadIdx.x + slot*128`。按 tile 宽度整除和取模得到坐标，线程持有多个 `slot`。装载阶段建立 `b[slot]`、flags、最后一轮有效深度和写回全局索引。`b` 为线程局部值，编译期展开后一般会被标量化。改核后用 ptxas 资源统计确认寄存器或 local spills。
- `p[2][tile_size]` 位于 shared memory，两份交替读写，每轮 CTA barrier 后进入下一轮。`ProlongPressure` 在加载时把粗校正加到细压力。仅核心写回全局，最终片上 halo 供 epilogue 用。
- `RestrictFinePressure::write` 按 2×2 聚合把粗级输出分配给线程，压力邻域来自最终 shared tile，源码仍从全局 `fine_rhs` 和 `fine.cells` 读对应字段。`ProjectFinePressure::write` 从最终 tile 求梯度，从全局读 `provisional`，写回最终速度。
- 因此最后一个细节点同时有压力和速度的读写。中间两次接缝已经省掉各自的一个节点，仍要跨粗级递归交接整场细压力。

### 5.3 指针和同步约束

同一接缝节点会读取旧粗校正并写下一次粗初值。第一粗层用两份不同的缓冲轮换，细网格 `P/S` 也做轮换。邻居 CTA 仍可能读取旧校正和细压力的 halo，两处都不能原位覆盖。轮换在 capture 阶段确定。融合接缝数取不超过 `cycles-1` 的偶数，偶数周期最后一处接缝用两个细节点执行，使最终压力落到 `pressure[0]`。这也维持了 Graph 重复 launch 和快照接口所约定的持久地址。

### 5.4 节点计数归因

| 细压力节点 | 1456 热 B/格 | 3648 热 B/格 | 主要字段和依赖 |
|---|---:|---:|---|
| Fine0 | 11.66 | 15.85 | 读 `P, BP`，写 `S` 和粗初值 |
| Fine1 | 4.08 | 16.37 | 读 `S, BP, C0`，写 `P` 和下轮粗初值 |
| Fine2 | 2.97 | 16.27 | 读 `P, BP, C1`，写 `S` 和下轮粗初值 |
| Fine3 | 21.45 | 30.01 | 读 `S, BP, C0, provisional`，产出持久压力和速度 |

Fine1/Fine2 在中网格热跑时 L2 命中率约 100%，逐节点清缓存后约 74%，接近大网格热档的 73%。各节点之间插入的粗解是实际数据依赖，粗压力结果必须先能用于延拓。更深的融合需要明确如何等待或重新组织这个依赖。

1456×858 第一粗层是 728×429，共 8 个粗层。3648×2150 第一粗层是 1824×1075，共 10 个粗层。每个非叶粗层是 `smooth/restrict/prolong/smooth` 四个节点，叶层一次直接解。三个 V-cycle 合计分别为 `3*(7*4+1)=87` 和 `3*(9*4+1)=111`。这解释两档的额外粗节点数。两档都只有四个细压力节点。

入口 [jacobi_tile](../kernels/cuda_stepper.cu#L269) · [限制](../kernels/cuda_multigrid.cuh#L75) · [延拓](../kernels/cuda_multigrid.cuh#L112) · [跨周期调度](../kernels/cuda_multigrid.cuh#L442) · [粗层递归](../kernels/cuda_multigrid.cuh#L534) · [粗层几何](../kernels/multigrid_geometry.h#L112)

## 6. 已试方案和接手建议

### 6.1 当前保留的工作

| 改动 | 观察与决策 |
|---|---|
| 涡量＋约束、边界＋RHS、细压力预平滑＋限制、末轮平滑＋投影 | 将短命中间结果在 CTA 内直接送到下一算子。已保留在 FP32 多重网格路径。 |
| 两处跨 V-cycle 接缝各融合四轮细平滑＋限制 | 同轮大网格 A/B，细压力 6→4 节点，DRAM 约 808→600 MB/步，持续约 1201→1228 MLUPS。该结果与当前固定路径的独立采样分开看。 |
| 移除 FP32 MG 的 L2 调度门槛 | 旧阈值比较 `3*sizeof(float)*N` 和设备 L2。2176×1285 / 1286 曾分别约 1182 / 1248 MLUPS，117 / 110 节点。改后约 1248 / 1247 MLUPS，两者均 110 节点。目标中网格同轮约 1511→1478 MLUPS，大网格约 1227→1224 MLUPS。这个选择移除了软件台阶，物理 L2 容量差异仍然存在。 |

`fuse_field_passes` 目前按是否使用多重网格以及细压力精度选择 FP32 融合。本文口径为 `tf32="off"`。 [调度源码](../kernels/cuda_stepper.cu#L674)

### 6.2 实测后撤回的方案

- **H15 单批扩散。** 同轮非融合对照，H5 约 **1610/1186 MLUPS**，H15 约 **1042/901 MLUPS**（1456/3648）。深 halo、跨 warp 交换、寄存器需求抵消了所省的全场交接。若重试深度，需要同时记录核心/输入比例、寄存器/线程、local memory 和 eligible warp。
- **平流＋第一批扩散。** 局部生成平流结果，同时为后续批次和 `solver_inputs()` 写出 `advected`。同轮 H5 对照约 1610/1186，加入平流融合约 1564/1166 MLUPS。重复 halo 回溯和双线性取样是这个原型的成本。若重试，先验证能否共享插值输入或减少重复采样。
- **边界＋压力 RHS＋第一轮细压力平滑/限制。** 中网格同路径对照约 1484→1403 MLUPS，大网格 1163→1165 MLUPS。整图入口冷采样中，大网格约 1.76→1.72 GB，1456 约 117→134 MB。该原型寄存器、shared 和重复 halo 的总成本较高。
- **细压力接缝寄存器直算限制。** 52×16 原型的一个版本达到 141 寄存器/线程，早期双 warp 列的寄存器条带实现为 64。拆出 restriction 后有所恢复，仍不及当前 shared tile。扩宽核心的调参也未表现出跨尺寸稳定收益。
- **全局流式访存提示。** 试过 `-dlcm=cs,-dscm=cs`。整图冷起点后 1456 仍约 95–96 B/格、84–88% L2 命中，3648 仍约 224 B/格。PTX 的 `.cs` 是淘汰优先级提示，`.cg` 跳过 L1 并使用 L2。设备字段的跨节点复用仍由实际缓存状态决定。 [NVIDIA PTX cache operators](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#cache-operators)

这些 sweep 独立预热。用同批 A/B 的数值作比较，避免跨实验的功耗和宿主状态差别。

### 6.3 下一轮工作顺序

1. **复现当前 B/格和布局。** 确认两档扩散约 22/67 B/格、细压力约 40/79 B/格。验证节点、H5、扩散高 24 和压力高 16。差异较大时先核对当前加载的 `.pyd`、cache policy、replay 和输入固定参数。
2. **对准扩散 1→2、2→3 的数据边。** 先试一个能真实省掉 `old` 写回/重读或 `advected` 重复加载的方案。尽量保持 sweep 次数、数值顺序和近似 tile 布局，记录下一批入口 DRAM B/格。扩深度时把每轮 halo 重算和寄存器/同步加入成本模型。
3. **再看 Fine1/Fine2 和压力 RHS。** 目前已融合接缝上的四轮。进一步融合要持有粗校正依赖，或者先减少细节点的固定 RHS、flags 及工作区流量。若改压力算法或精度，另做正确性对照和低频残差报告。
4. **用两档绝对持续 MLUPS 加上规模差验收。** 兼看 `MLUPS_big/MLUPS_medium`、大网格的 B/格和同尺寸 P50/P95。待证明稳定后，再看原容量门槛两侧、几个中间尺寸、切换尺寸后的采样分布。保留原版 A/B 的同初态和同参数。
5. **保持物理和接口。** 同算术序的实现优先逐位核对速度、压力和 `solver_inputs()` 的三个场。覆盖冷初态、128 步热态、出口、障碍与 tile 接缝、尾块和奇偶 MG 周期，以及 Chebyshev 两权重。若内部舍入改变，另报扩散残差、Poisson 残差与低频块平均残差、投影后散度。设备计算保持 FP32。

## 7. 可复现的测试方法

### 7.1 构建

仓库根是含 `fluid/` 和 `kernels/` 的目录。本机可用 `cmd.exe /d /c build\cuda\compile_mg.cmd`。从干净构建目录复现时，在已激活 Python 环境的 x64 Native Tools Command Prompt 中构建 Release。`120` 是本机目标架构，其他设备按实际 compute capability 设置。

~~~bat
cmake -S kernels -B build/cuda -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_CUDA_FLAGS=-lineinfo -DCMAKE_TRY_COMPILE_CONFIGURATION=Release -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=
cmake --build build/cuda
python -B -m unittest discover -s tests -q
~~~

本轮通过 43 项 unittest。固定调度的四个 A/B 尺寸在 128 步后的速度、压力和求解器输入均逐位一致。更早的接缝融合也单独验证了非对齐网格、边界、奇偶周期与 Chebyshev 的八组配置。

### 7.2 最小探针

把下面代码保存到 `build/cuda/handoff_repro.py`，从仓库根运行。宿主计时不需要 profiler。`--profile` 通过驱动 API 让 NCU 只采一个热状态的物理步。

~~~python
# Save as build/cuda/handoff_repro.py
import argparse
from ctypes import WinDLL
from pathlib import Path
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path.cwd()))
from fluid._fluid_cuda import CudaStepper
from fluid.solver import make_solid

parser = argparse.ArgumentParser()
parser.add_argument("nx", type=int)
parser.add_argument("ny", type=int)
parser.add_argument("--profile", action="store_true")
args = parser.parse_args()

nx, ny = args.nx, args.ny
solid = make_solid(nx, ny, "circle", round(.18 * nx), round(.5 * ny), nx / 16)
solver = CudaStepper(
    solid, 1., 1., 182 / 300, .08 * 14 / 91, 60, 1.,
    3, 16, 3, 5, 24, tf32="off",
)

def batch(steps):
    for _ in range(steps):
        solver.step()
    solver.synchronize()

batch(128)
if args.profile:
    driver = WinDLL("nvcuda.dll")
    assert driver.cuProfilerStart() == 0
    batch(1)
    assert driver.cuProfilerStop() == 0
else:
    initial = solver.snapshot()
    deadline = perf_counter_ns() + 500_000_000
    while perf_counter_ns() < deadline:
        batch(32)
    solver.load_state(*initial)
    elapsed_ns = 0
    for _ in range(16):
        start = perf_counter_ns()
        batch(32)
        elapsed_ns += perf_counter_ns() - start
    print(f"{nx}x{ny} {nx * ny * (16 * 32) * 1000 / elapsed_ns:.2f} MLUPS")
~~~

两档分别收集正常缓存和逐节点清缓存的数据。`--clock-control none` 沿用本次分析设置，批量吞吐测试和 NCU 独立运行。在 Windows PowerShell 上若 `ncu` 是批处理包装，改用实际的可执行文件。

~~~powershell
python -B build/cuda/handoff_repro.py 1456 858
python -B build/cuda/handoff_repro.py 3648 2150

$py = (Get-Command python.exe).Source
$ncu = (Get-Command ncu).Source
if ($ncu.EndsWith('.bat')) {
    $ncu = Join-Path (Split-Path $ncu -Parent) 'target/windows-desktop-win7-x64/ncu.exe'
}
$metrics = 'gpu__time_duration.sum,dram__bytes.sum,lts__t_sector_hit_rate.pct'
foreach ($size in @(@(1456,858),@(3648,2150))) {
    $nx,$ny = $size
    foreach ($cache in 'none','all') {
        $out = 'build/cuda/handoff_reuse_{0}x{1}_{2}' -f $nx,$ny,$cache
        & $ncu --profile-from-start off --replay-mode application --graph-profiling node `
            --cache-control $cache --clock-control none --metrics $metrics -f -o $out `
            $py -B build/cuda/handoff_repro.py $nx $ny --profile
        if ($LASTEXITCODE -ne 0) { throw "Nsight Compute failed for $out" }
        & $ncu --import ($out + '.ncu-rep') --page details --csv |
            Set-Content -Encoding utf8 ($out + '.csv')
    }
}
~~~

做整图入口对照时，沿用探针，将 `--replay-mode application --graph-profiling node` 换成 `--replay-mode kernel --graph-profiling graph --launch-count 1`，换新输出路径。整图报告给出单个 Graph 的指标，逐节点报告用来定位 stage。实测的 Nsight 2026.2.1 不支持把 application replay 与整图模式同时使用。按 stage 归并时，`jacobi_tile` 的四个节点统一计入细压力；`smooth_mg`、粗 `restrict_mg`、`prolong_mg`、`solve_coarsest_mg` 计入粗层。把每节点的 byte、Kbyte、Mbyte、Gbyte 先统一为 byte，再除以 `nx*ny`。

### 7.3 本机附件索引

| 路径 | 用途 |
|---|---|
| `build/cuda/reuse_stage_summary.json` | 逐节点热/冷计数和阶段加总，本文首要证据 |
| `build/cuda/reuse_nodes_{尺寸}[_cold].ncu-rep` 和 `.csv` | 四份逐节点原始报告，尺寸为 `1456x858` 或 `3648x2150` |
| `build/cuda/stability_summary.json` | 固定调度 A/B、原门槛相邻档、各额外融合、流式 cache 对照 |
| `build/cuda/stability_after_{尺寸}_{none\|all}.ncu-rep` | 当前整图计数 |
| `build/cuda/cycle_fusion_summary.json` | 跨 V-cycle 接缝 A/B、细压力节点 DRAM 汇总 |
| `build/cuda/mlups_scaling_diagnosis.json` | 较早的 16 档扫描，保留旧容量门槛，适合看转折位置 |
| `build/cuda/bench_cycle.py`、`build/cuda/scale_mlups.py`、`build/cuda/graph_activity.dll` | 保存逐步 CUPTI trace 与批量计时的本机工具 |
| `build/cuda/summarize_reuse.py` | 原始 CSV 转成 stage 计数 |
