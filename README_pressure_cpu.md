# CPU 流体求解器

扩展适用于支持 AVX2 和 FMA 的 x86-64 CPU，使用 Python、NumPy、pybind11 和支持 OpenMP 的 C++17 编译器。Windows 已用 MSVC 验证。C++ 求解器默认用调用线程，输入和输出是 NumPy 的 `float64` 数组。

在仓库根目录构建并运行：

```powershell
python -m pip install -r requirements.txt
python setup_pressure_cpu.py build_ext --inplace
python fluid/run_sim.py --cpu-stages step
python fluid/run_sim.py --cpu-stages step --pressure-kernel avx2 --threads 8 --tile-rows 8
python fluid/run_sim.py --cpu-stages step --pressure-kernel avx2 --threads 16 --schedule weighted
python fluid/run_sim.py --cpu-stages diffusion
python fluid/run_sim.py --pressure-kernel rolling
python fluid/run_sim.py --cpu-stages step --pressure-tol 0.01
python fluid/run_sim.py --cpu-stages step --pressure-kernel rolling --threads 12 --schedule weighted --tile-rows 16 --mg-cycles 3
python -m unittest discover -s tests -v
python tools/bench_pressure_cpu.py --steps 140
python tools/bench_pressure_cpu.py --full-step --grid 224 132 --grid 448 264 --steps 140
python tools/bench_cpu_grid.py 608 656 704 752 800 --fps 60
python tools/bench_cpu_grid.py 224 672 896 --kernel avx2 --threads 1 --threads 4 --threads 8 --threads 16
```

`--cpu-stages pressure` 使用原有 Python 步进，默认走 NumPy 压力核。`diffusion` 把扩散和压力换成 C++，`step` 在一次 C++ 调用里完成整个物理步。这两档默认 `auto`，可用时选 `rolling`，遇到缺少扩展、CPU 指令集不足或迭代轮数超出支持范围时回退 NumPy。`--pressure-kernel` 还可以显式选 `numpy`、`scalar`、`avx2`、`rolling`。C++ 核支持 `--iters 1` 到 `--iters 60`。给定 `--pressure-tol` 后，以活动流体格点上的 Poisson 残差无穷范数为退出条件。达到轮数上限时仍返回当前解和 `converged=False`。回退到 NumPy 时按 `--iters` 固定迭代。Python 从命令行运行，输出 `data/flow_data.json` 和 `web/flow_data.js`。打开 `web/replay.html` 浏览结果。

## Python 接口

```python
from fluid._pressure_cpu import FluidStepper

stepper = FluidStepper(solid)  # C 连续的二维 bool 数组，内部保存掩膜副本
stats = stepper.step(u, v, p, dt=1.0, u_inf=1.0, nu=28/300,
                     vorticity_gain=0.08, kernel='rolling')
print(stats.iterations, stats.residual_inf, stats.converged, stats.div_after)
```

`u`、`v`、`p` 都必须是形状匹配、互不重叠、可写的 C 连续 `float64` 数组。调用就地修改它们并复用工作区。`FluidStepper` 也提供 `diffuse()` 和 `project()`，原有 `PressureProjector` 是同一个类的别名。调整障碍物掩膜时重新构造工作区，Python 求解器包装类会检测这个变化。

## 内核与计时

- `scalar` 使用融合的 C++ 循环，编译时抑制热点标量循环的自动向量化。
- `avx2` 用 `immintrin.h` 每次计算四个 `double`，直接加载四个邻点向量。
- `rolling` 一次计算相邻两行，让中心寄存器互作纵向邻点。每行的上一个、当前和下一个四格块经 `vperm2f128`、`vshufpd` 组成左右邻点。遇到掩膜、边界和向量尾部时走标量更新。
- 三个核都双缓冲 Jacobi，并把梯度和速度更新融合到一个循环。基准把输入复制排除在计时外，包含散度、压力迭代、融合更新和投影后的散度统计。固定轮数关闭每轮残差归约，浮点精度、掩膜和初始压力一致。

扩散的一次网格遍历同时更新两个速度分量，共用掩膜和边界路径。固定右端保留在独立缓冲区，按迭代轮数的奇偶选择起始写入位置，让完整 C++ 步进的最后一轮直接落在目标数组。每次扩散只计算一次分母倒数，AVX2 核使用 FMA 加速更新。平流共用两个分量的回溯坐标和插值权重，用 AVX2 gather 取样。涡度约束用向量归约计算峰值，再将更新写回速度。FMA 和倒数乘法会带来末位浮点差异。

`--full-step` 计时包含完整物理步，比较纯 NumPy、仅替换压力、替换扩散与压力、完整 C++ 标量和完整 C++ AVX2。各后端从同一批速度和压力快照出发，固定 60 轮，轮换运行顺序，并校验最终的速度、压力和散度。需要保留 NumPy 阶段的后端同时输出各阶段耗时。

`tools/bench_cpu_grid.py` 按默认网格的长宽比和相对圆柱尺寸扩大网格，在连续演化中测量整步中位数、P95 和平均物理步率。60 Hz 的通过条件为 P95 在 16.67 ms 以内且平均步率至少为 60。步进计时从调用物理求解器到返回。

## OpenMP

完整 C++ 路径支持 `--threads` 和 `--tile-rows`，Python `FluidStepper.step()` 对应参数为 `threads`、`tile_rows`。线程在一个物理步里复用同一组 OpenMP worker。默认动态调度用 `schedule(dynamic, 1)` 领取覆盖网格全宽的行块。粘性扩散每轮同步一次。`ProjectionStats.threads` 为 OpenMP 实际启用的线程数。

固定轮数的压力 Jacobi 支持 `--pressure-halo 1–12`，在 Python 中对应 `pressure_halo`。设深度为 H，每个 tile 从旧全局压力读取核心行和上下各 H 行依赖，在线程私有缓冲中连续推进 H 轮，每轮从上、下边各收窄一行，最后只把核心行写回另一个全局缓冲。全队每批同步一次。尾批只计算剩余轮数。静态和加权调度会把线程分到的行段再切成对应大小的 tile。默认深度 1 保留逐轮同步，启用 `--pressure-tol` 时也逐轮同步和归约残差，以保持原有提前退出语义。`ProjectionStats.jacobi_ms` 记录压力迭代及其同步的耗时。

### 多重网格压力求解

`--mg-cycles N` 在 CPU C++ 后端启用 FP64 几何多重网格，最多运行 N 个 V-cycle。也可以在 Python 构造 `CpuStepFluid(..., mg_cycles=N)` 或 `FluidStepper(solid, mg_cycles=N)`。细层沿用原有五点压力算子、固体闭合面和右侧零压出口。粗层按开口面和格心距离组装，使用残差求和限制、双线性校正和最粗层直接求解。

每层复用工作区。细层分块融合插值和两轮后平滑，常规区域使用 AVX2，较小粗层交给同一 OpenMP 团队中的一个线程。`--omega` 控制 Jacobi 求解，多重网格平滑使用固定权重 2/3。`--iters` 在多重网格模式下仍决定扩散轮数。`--pressure-tol` 在每个 V-cycle 结束后检查原五点算子的残差。`ProjectionStats.iterations` 返回实际 V-cycle 数，`ProjectionStats.pressure_ms` 返回压力求解用时。

```powershell
python tools/bench_cpu_grid.py 1456 --kernel avx2 --threads 16 --schedule pinned-dynamic --tile-rows 16 --pressure-halo 1 --pressure-halo 2 --pressure-halo 3
```

Core Ultra 9 275HX 上用 AVX2、`pinned-dynamic` 和固定 60 轮筛选 tile 行数与深度，再将入围配置交错复测三轮。表中为 87 个样本的中位数，基准使用 8 行、深度 1。

| 网格 | 线程 | tile 行数 / 深度 | Jacobi 基准 → 分块 | 整步基准 → 分块 |
| --- | ---: | ---: | ---: | ---: |
| 224×132 | 8 | 16 / 6 | 0.360 → 0.165 ms | 0.602 → 0.386 ms |
| 672×396 | 8 | 48 / 6 | 1.646 → 0.979 ms | 2.894 → 2.227 ms |
| 1456×858 | 8 | 16 / 2 | 9.229 → 7.968 ms | 20.188 → 18.143 ms |
| 1456×858 | 16 | 16 / 3 | 7.164 → 5.050 ms | 14.481 → 12.040 ms |

在 1456×858、16 行 tile 上，深度 3 把迭代同步从 60 次降到 20 次。若按每个 tile 每批读取扩展区一次、写出核心区一次估算，全局压力数组的读写量约为 1.27 GB → 0.47 GB。实际 DRAM 流量取决于缓存命中率，也受右端项和其他阶段影响。

直接 AVX2 压力和扩散的规则区手动展开为每次处理两个 4-lane 块。滚动压力核继续用相邻两行的寄存器复用，tile 边缘在相同行顺序下处理。

### 加权静态调度

`--schedule weighted` 在 Windows 的单处理器组上可选。OpenMP 读取工作线程编号和实际组大小，Win32 枚举进程允许的 CPU 及其 `EfficiencyClass`，每组优先使用性能等级较高的物理核。每个工作线程固定到相应逻辑 CPU，并检查自己正在该 CPU 上运行。每个物理步退出时恢复原线程亲和性。

首次运行先用等长行段暖机一步，再用等长行段计时一步。计时只累加每个线程执行真实物理算子的时间，屏障等待在计时区间外。组内每种核心类型取 `行数 / 时间` 的中位数作为吞吐权重。后续按每个工作线程的权重划分连续行段，并用 OpenMP 屏障同步。实际线程组大小、压力内核、轮数、tile 行数或有效 halo 变动时重新标定。`FluidStepper.schedule_profile` 返回每个线程的逻辑 CPU、核心等级、下一步计划行数、试算用时和权重。

`dynamic` 是默认的自由调度。比较绑核效果时用 `pinned-dynamic`，它使用同一份 CPU 映射加动态行块。比较权重的效果时用 `static`，它使用同一份 CPU 映射加等长行段。

```powershell
python tools/bench_cpu_grid.py 672 1344 1456 --kernel avx2 --threads 16 --schedule dynamic --schedule pinned-dynamic --schedule static --schedule weighted
```

使用阈值时，在写下一轮候选压力的同一遍扫描里，对**当前**压力做残差归约。达标时返回当前压力，丢弃已经算出的候选值。因此报告的 `iterations` 是实际采用的更新数，提前退出可能额外做一遍候选扫描。到上限则单独评估返回压力的残差。这个残差衡量五点 Poisson 方程，`div_after` 衡量速度修正后的散度，两者分别报告。
