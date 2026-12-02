<div class="cover">
<p class="kicker">课程大作业报告</p>
<h1>流体模拟：二维不可压缩绕流的交互式可视化</h1>
<p class="en">FluidSimulation</p>
<table class="meta">
<tr><th>姓名</th><td>佟海霆</td><th>院系</th><td>工学院</td></tr>
<tr><th>项目名称</th><td colspan="3">流体模拟（FluidSimulation）</td></tr>
<tr><th>GitHub 仓库</th><td colspan="3"><a href="https://github.com/tonghaiting/FluidSimulation">github.com/tonghaiting/FluidSimulation</a></td></tr>
<tr><th>在线演示</th><td colspan="3"><a href="https://tonghaiting.github.io/FluidSimulation/">tonghaiting.github.io/FluidSimulation/</a><br><a href="https://tonghaiting.github.io/FluidSimulation/web/replay.html">tonghaiting.github.io/FluidSimulation/web/replay.html</a></td></tr>
<tr><th>提交版本</th><td colspan="3">Git 标签 <code>v1.4-hd-render</code></td></tr>
<tr><th>提交日期</th><td colspan="3">2026-12-02</td></tr>
</table>
<figure class="cover-shot"><img src="screenshots/replay-circle.png" alt="回放页中的卡门涡街">
<figcaption>提交版本运行结果：圆柱绕流（Re = 300，448×264）的卡门涡街，回放页实时显示诊断量</figcaption></figure>
</div>

<div class="pagebreak"></div>
## 摘要

本项目面向流体力学课程学习与课程报告的可视化需求，用 numpy 实现二维不可压缩
Navier–Stokes 求解器（Chorin 投影法、半拉格朗日平流、浸没固体），并提供可选的
C++（AVX2/OpenMP）与 FP32 CUDA 加速后端；两种形态交付：
命令行程序把示踪粒子轨迹与涡度场导出成紧凑数据，浏览器端既可直接回放 Python 结果
（按屏幕像素比自适应超采样渲染），也能在可拖拽面板中实时求解（可用 Web Worker 并行），
还支持导入 STL / OBJ / PNG 障碍物。
附带的 448×264 演示数据（圆柱，Re = 300）给出 St = 0.225、|u|/u∞ = 2.09；物面无滑移用粘性 Dirichlet
实现，St 估计带幅值与过零间隔规则性双门槛；另附 St–Re 曲线与低 Re 回流区长度验证；
压力阶段可选几何多重网格 V-cycle（`--mg-cycles`），CUDA 后端另含时域分块扩散；
48 个自动测试覆盖几何投影、掩膜编码、散度、St 估计、数据编码与 C++/CUDA 后端对齐
（未构建可选扩展或无 GPU 时 20 个后端用例自动跳过）。仓库含完整运行说明、示例模型与在线演示。

## 提交材料与要求对照

| 作业要求 | 本报告 / 仓库中的对应位置 |
| --- | --- |
| 封面信息（姓名、院系、项目名称） | 封面 |
| GitHub 仓库与在线演示链接 | 封面、在线演示与部署 |
| 项目核心截图 | 封面、功能展示（交互实验台 / 模型导入 / 回放页） |
| README 主要内容 | 本报告正文（与仓库 `README.md` 一致） |
| 可评阅的项目版本 | Git 标签 `v1.4-hd-render` |
| 安装与运行说明 | 安装与运行、`requirements.txt` |
| 测试与结果（含边界、异常） | 测试与结果（48 个自动用例，未构建扩展或无 GPU 时 20 个跳过；St–Re 与回流区验证、边界异常表） |
| 课程知识与设计分析 | 课程知识与核心设计、数学模型、数值方法 |
| 来源与 AI 使用声明 | 来源与 AI 使用声明 |

<div class="pagebreak"></div>

<div class="toc-slot"></div>

## 项目概览

用 numpy/C++ 求解二维不可压缩 Navier–Stokes 方程，让来流绕过浸没固体——圆柱 / 方块 / 椭圆，
或者你自己导入的 STL / OBJ 模型、PNG 轮廓图——
把示踪粒子的运动轨迹与涡度场导出成紧凑数据；浏览器端既可以直接播放 Python 算好的结果，
也可以在一个可拖拽的交互面板里实时求解——两种用法共用同一套离散格式。

## 仓库结构

| 部分 | 职责 |
| --- | --- |
| `index.html` | 根目录跳转页，只用于 GitHub Pages（跳到 `web/index.html`） |
| `fluid/solver.py` | 数值求解器（平流、扩散、压力投影、浸没固体、示踪粒子） |
| `fluid/geometry.py` | 导入几何：STL/OBJ/图片 → 二维固体掩膜 |
| `fluid/run_sim.py` | 命令行入口：跑模拟、算诊断量、导出可视化数据 |
| `web/fluid-sim.js` | 求解器的 JavaScript 移植，供交互面板在浏览器里实时计算 |
| `web/model-import.js` | 浏览器端 STL/OBJ/图片解析与投影栅格化 |
| `web/index.html` | **交互实验台**：拖拽障碍物、导入模型、调流体参数、实时诊断、导出 PNG / Python 命令 |
| `web/replay.html` | 回放器：只读 Python 算好的结果，不做物理计算（数值最准，画质最好） |
| `web/flow_demo.js` | 随仓库提交的示例回放，克隆后可直接播放 |
| `web/flow_data.js` | 本地生成的回放数据，优先播放，由 Git 忽略 |
| `models/airfoil.stl` | 示例模型（NACA 0012 薄翼），试 `--stl` 用 |
| `tools/make_airfoil.py` | 重新生成示例翼型的脚本（含几何参数说明） |
| `tools/validation.py` | 可复现的物理验证：St–Re、低 Re 回流区长度、散度残差下限 |
| `kernels/` | 可选 C++/CUDA 内核：AVX2/OpenMP 压力与扩散、几何多重网格、CUDA Graph（用法见 `README_pressure_cpu.md`） |
| `setup_pressure_cpu.py` | 构建 C++ pybind11 扩展（`fluid._pressure_cpu`） |
| `docs/cuda-grid-throughput-handoff.md` | CUDA 大网格吞吐与 L2 复用的实验记录（PR #3 附） |
| `tests/` | 自动测试：投影面积、掩膜编码、求解器散度、St 估计、数据编码、C++/CUDA 后端与 NumPy 对齐 |
| `docs/screenshots/` | README 与报告使用的截图 |
| `docs/report.pdf` | 提交用报告（封面、README 主要内容与验收清单），源文件为 `docs/report.md` |
| `requirements.txt` | Python 依赖（numpy、Pillow；pybind11 与 setuptools 用于构建可选 C++ 后端） |

## 项目背景与目标

面向两类人：想直观看到"卡门涡街是怎么长出来的"的课程学习者，以及需要在作业或报告里
放真实数值结果、又不想装 MATLAB / 商用 CFD 的同学。现成方案要么安装重、跑得慢，
要么只能看录好的视频、改不了参数。本项目把同一套二维不可压缩求解器做成两种形态：

- **Python 版**（`fluid/`）：精度优先。命令行跑完把轨迹、涡度场、障碍物掩膜导出成紧凑数据，
  `web/replay.html` 只负责播放；
- **浏览器版**（`web/index.html`）：交互优先。拖动物体、改 Re、导入自己的模型都会即时重算，
  并给出实时诊断量。

已完成并可验收的功能：

1. 圆柱 / 方块 / 椭圆绕流，Re 20–2000，实时显示散度、Strouhal 数、速度峰值；
2. 导入 STL / OBJ / PNG 轮廓作为障碍物，沿 x / y / z 轴正投影成二维剪影；
3. 示踪粒子轨迹 + 涡度场导出（int16 量化 + base64），回放页按屏幕像素比自适应超采样渲染；
4. 参数热更新、配置分享链接、导出 PNG、生成等价的 Python 命令行；
5. 交互页与 Python 端共用同一套离散格式，同参数下 St 与速度峰值相差一到一成半。

## 安装与运行

环境：Python 3.10+（实测 3.14.5）、numpy 2.5.4、Pillow 13.0.0；浏览器用 Edge / Chrome
（实测 Edge）。克隆仓库后先装依赖：

```bash
pip install -r requirements.txt
```

```bash
# 1) 直接看：双击 web/index.html（交互实时算）或 web/replay.html（播放 Python 结果）
#    file:// 下就能跑，不需要起服务器

# 2) 自己换参数重算（约 25 秒）
py fluid/run_sim.py

# 3) 换物体形状与雷诺数
py fluid/run_sim.py --shape square --re 120
py fluid/run_sim.py --shape ellipse --size 14 --ratio 0.3 --angle 20
py fluid/run_sim.py --re 800 --nx 320 --ny 180 --size 16

# 4) 导入自己的模型（STL / OBJ / 图片），详见"导入自己的模型"
py fluid/run_sim.py --stl models/airfoil.stl --axis z --size 16   # 仓库自带示例
py fluid/run_sim.py --image outline.png --invert
```

回放页只是播放器，改参数必须重跑 `run_sim.py`；交互页能自己算，但精度和画质不如 Python 版。

### C++ CPU 后端（可选）

默认是纯 NumPy 运行，不需要编译器。想加速 CPU 求解时，安装 C++17 编译器后（Windows
用加载了 x64 Native Tools 环境的终端）在仓库根目录构建 pybind11 扩展：

```powershell
python setup_pressure_cpu.py build_ext --inplace
python fluid/run_sim.py --cpu-stages step --threads 8
```

`--cpu-stages` 选择 C++ 内核范围：`pressure`（只替换压力投影）、`diffusion`（扩散 + 压力）
或 `step`（完整物理步，OpenMP 按 tile 并行）。扩展不可用时 `auto` 自动回退 NumPy 并在
stderr 提示；不传这些参数时行为与纯 NumPy 版本完全一致。

### CUDA 后端

安装 CUDA Toolkit、兼容的 C++ 编译器和 CMake 3.24 或更新版本。在 Windows 上用加载了 x64 Native Tools 环境的 PowerShell 构建，CUDA 架构 `120` 对应 RTX 50 系列。

```powershell
$pybind = python -m pybind11 --cmakedir
cmake -S kernels -B build/cuda -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release -DCMAKE_CUDA_ARCHITECTURES=120 "-Dpybind11_DIR=$pybind" "-DPython_EXECUTABLE=$((Get-Command python).Source)"
cmake --build build/cuda
python fluid/run_sim.py --backend cuda --pressure-halo 3 --steps 12
python fluid/run_sim.py --backend cuda --mg-cycles 3 --cuda-pressure-tile-rows 16
```

Linux 下可省略 `-G "NMake Makefiles"`，按显卡填写 CUDA 架构。扩展通过 pybind11 接入。

该后端把平流、扩散、涡度约束、边界处理和压力投影录进一个 CUDA Graph。速度、压力和工作区跨步留在显存。压力 Jacobi 默认每个 block 输出一个 32×8 tile。核心与 halo 按行展平后分给线程，用 shared memory 中的双缓冲推进多轮。`--cuda-pressure-tile-rows 4|8|16|32` 可以调整核心 tile 的高度。CUDA 支持固定 `--iters 1–60` 和 `--pressure-halo 1–16`，默认深度为 3。`--pressure-tol` 仍由 CPU C++ 后端提供。

CUDA 涡度约束的归一化保护项取 `max(1e-12, 8 * eps_fp32 * abs(u_inf))`，减弱低于单精度分辨率的梯度。Graph 在构造求解器时固定网格和物理参数。

CUDA 速度扩散用寄存器保存每线程的一段连续旧行，warp shuffle 交换左右邻点，shared memory 交换相邻 warp 的上下边缘。每批把 `H` 轮 Jacobi 留在片上推进，分批尾部按剩余轮数执行。`--cuda-diffusion-halo 1–15` 设置批深，`--cuda-diffusion-tile-rows 8|16|24|32` 设置核心高度。默认 `H=5`、24 行，`--iters 60` 的 15 轮扩散在 Graph 里分为 3 批。`H>8` 使用两组并排的 warp，扩大输入 tile 的宽度。

CUDA 对照选项包括 `--cuda-diffusion-chebyshev N`（N 次 Chebyshev 更新求速度扩散）和 `--cuda-pressure-chebyshev-min L`（使用谱区间 `[L, 2]` 的压力多重网格平滑器，要求 `--mg-cycles`）。`--cuda-diffusion-soa` 单独切换 shared memory 边缘布局。`--cuda-diffusion-cluster` 在支持的设备上用两个 block 交换分布式 shared memory。

`--cuda-tf32 coarse` 在 FP32 残差下传后对粗层修正的平滑使用 TF32 MMA。`--cuda-tf32 correction` 用 FP32 计算扩散缺陷和每个压力 V-cycle 的缺陷，再用 TF32 MMA 计算修正场的五点更新。修正量用 FP32 回加。`--cuda-tf32 all` 将当前场直接送进 TF32 MMA，也将平流插值、速度差分和多重网格传递纳入试验。MMA 都用 FP32 累加，要求 CUDA 计算能力 8.0 以上和 `--mg-cycles`。TF32 扩散试验使用常规 shared tile 布局。默认 `--cuda-tf32 off`。

### 多重网格压力求解

`--mg-cycles 3` 将压力阶段切换为 3 个几何 V-cycle。`--backend cuda` 使用 FP32，粗网格校正、插值与平滑都录在同一个 CUDA Graph 中。CPU 用 `--cpu-stages step --mg-cycles 3 --threads 12 --tile-rows 16` 启用 FP64 版本。两端共用粗网格几何和边界系数，使用原来的细网格五点 Poisson 算子。多重网格模式下 `--iters` 仍控制扩散轮数，CUDA 的 Jacobi 时域分块参数 `--pressure-halo` 仅用于普通 Jacobi。回放文件会记录所用的多重网格周期数。

Python 接口 `fluid.cuda_solver.CudaFluid.step()` 异步提交一步。`synchronize()` 等待队列完成，`snapshot()` 返回 FP32 的 `u/v/p` 主机副本。回放时在 GPU 上计算涡度降采样和 RK2 中点速度，在 CPU 上管理示踪粒子轨迹。

## 功能展示

**交互实验台**（`web/index.html`）：默认圆柱工况实时计算，右侧面板同步给出散度、
Strouhal 数、速度峰值；拖拽物体、改参数都会即时重算。

![交互实验台：圆柱绕流与实时诊断](screenshots/panel-circle.png)

**导入模型**（`web/index.html`）：导入仓库自带的 `models/airfoil.stl`，把投影轴切到 Y，
得到弦长 × 展长的矩形板绕流；切回 Z 则是翼型轮廓。

![导入 STL 并切换投影轴](screenshots/panel-airfoil.png)

**Python 结果回放**（`web/replay.html`）：仓库附带的高清演示数据（Re = 300，448×264，
D = 56 格，St = 0.225）的卡门涡街，右侧显示当次运行的诊断量。命令行默认仍是 224×132。

![回放页：卡门涡街与诊断量](screenshots/replay-circle.png)

## 交互实验台（`web/index.html`）

打开就是一个在跑的圆柱绕流。左边画布、右边面板：

- **拖动障碍物**：按住物体拖走；拖它的边缘圈或滚轮改尺寸；双击空白处添加一个新物体；
  `Delete` 删除选中的物体。支持多个物体（双圆柱、串列、错列都可以摆）。
- **形状**：圆 / 方 / 椭圆，椭圆可调短长轴比与迎角。
- **导入模型**：支持二进制/ASCII STL、OBJ、PNG/JPG/WebP 轮廓图。3D 模型沿
  Z（俯视 xy）/ Y（侧视 xz）/ X（侧视 yz）轴做正投影，取流体"看到"的二维剪影；
  导入后可拖动、滚轮缩放、换轴、图片反相。解析形状和导入模型可以同时存在。
  图片有透明通道时透明区是背景，否则暗部当物体（可勾选反相）。
- **流体性质**：雷诺数（对数滑块 20–2000）、来流速度 `u∞`、时间步长 `dt`、
  压力 Poisson 迭代数、涡度约束强度 `eps`；网格分辨率三档（128×76 / 168×100 / 224×132）。
- **诊断**：物理时间、单步耗时与帧率、投影前后散度 RMS、`|u|max/u∞`、
  尾流探针波动、实时 Strouhal 数，以及一句"尾流是否已经定型"的状态提示。
- **每个参数都是热更新**：改 Re 只改 `ν`，改尺寸会同时改 `D`（Re 保持不变），
  拖动物体时掩膜每帧重建，不需要重新加载页面。
- **交给 Python 复算**：面板底部按当前参数生成等价命令行，复制即可在仓库根目录执行，
  用精度更高的 Python 版出正式结果。
- **复制链接**：把整套配置编码进 URL `#hash`，刷新或分享都能还原同一个实验。
- **每帧物理步数**：1× 每次推进一步，8× 用来加快尾流定型。
- **CPU 并行度**：运行面板的滑块上限为浏览器报告的 `navigator.hardwareConcurrency`。1 使用原来的主线程 Gauss–Seidel。2 及以上用 Web Worker 并行执行粘性扩散和压力 Jacobi，动画在等待时继续显示最近完成的流场。支持直接打开本地文件和普通静态托管。本机实测（24 线程、精细 224×132）：串行每步约 50–60 ms，4–16 个 Worker 约 45–55 ms——分条 Jacobi 每轮都要同步条带边界，132 行的网格上并行收益大部分被同步开销吃掉；Worker 模式的主要收益是界面不被计算阻塞。要显著提速，优先用更大的网格和 Python 端的 OpenMP / C++ / CUDA 后端。

浏览器里跑的是 `fluid-sim.js`，它和 `solver.py` 是同一套离散格式（半拉格朗日平流、
隐式粘性、出流压力 Dirichlet、限幅涡度约束、浸没固体），**唯一区别是压力与隐式粘性
的线性求解用逐点 Gauss-Seidel 而不是 masked-Jacobi**。两者不动点相同
（固体邻点替换成中心值，等价于 `(Σ有效邻点 − div)/n有效`），但 GS 收敛快得多，
所以浏览器里 40 次迭代就能把散度压下去。同参数对比（224×132，Re = 300，60 次迭代，
跑到 2000 步后的稳定窗口）：

```
                  St        |u|max/u∞      div_rms 投影前 → 后
Python (Jacobi)   0.244     2.03          9.5e-03 → 3.5e-03
JS (Gauss-Seidel) 0.27      2.31          9.3e-03 → 3.3e-03
```

St 与速度峰值相差一成上下（JS 的 St 在稳定窗口内为 0.26–0.28，|u|max 稳定在
2.31）；散度水平基本一致，投影前约 9.3e-3 对 9.5e-3，投影后约 3.3e-3 对 3.5e-3，
两者都把散度压掉约 2/3。早先版本的 JS 端涡量差分把 ∂/∂x 与 ∂/∂y 写反，涡量约束
反馈的是错场，尾流被压成定常；PR #2 修正后两套独立实现才真正对齐，剩下的一成
差异来自 GS 与 Jacobi 在相同迭代次数下的收敛细节。需要写进报告的精确数字仍以
Python 版为准。
面板上的 St 是"当前网格、当前时刻"的实时估计，粗网格算出的 St 会比精细网格低
一成上下（168×100 约 0.24，224×132 约 0.27）——网格粗了，涡街的有效雷诺数
也跟着低，这是格式本身的趋势，不是 bug。

## 导入自己的模型

障碍物不限于解析形状，可以拿任意网格或轮廓图让流体绕：

| 端 | 支持格式 | 入口 |
| --- | --- | --- |
| 浏览器 | STL（二进制/ASCII）、OBJ、PNG / JPG / WebP | 面板"导入模型 / 轮廓图" |
| Python | STL、OBJ、PNG / JPG | `--stl` / `--obj` / `--image` |

```bash
py fluid/run_sim.py --stl models/airfoil.stl --axis z --size 16   # 仓库自带 NACA 0012 示例
py fluid/run_sim.py --obj my_part.obj --axis y --size 12 --re 200
py fluid/run_sim.py --image logo.png --invert --size 10
```

仓库里的 `models/airfoil.stl` 是一个用来试手的 NACA 0012 薄翼（弦长 1、展长 0.5），
`--axis z` 看到翼型轮廓，`--axis y` 看到弦长 × 展长的矩形板。自己的模型直接换路径即可。

3D 模型沿选定坐标轴做**正投影**得到二维剪影。这是二维模拟，不处理真正的三维绕流：
`--axis z` 是俯视（xy 平面），`y` 是侧视（xz），`x` 是侧视（yz）。
投影后剪影最长边的一半就是特征尺寸参数 `--size`，与圆柱半径的语义一致，即
`D = 2·size`；Re 也按这个 D 定义。剪影中心放在 `--x-pos / --y-pos`。

栅格化：浏览器端把三角形统一成正绕向后一次 nonzero 填充（背面不会抵消正面），
得到 512² 的轮廓图，再按 alpha > 50% 缩到当前网格；Python 端直接在网格上做 4× 超采样的
三角形并集，两条路径的 D 定义和投影轴完全一致，所以面板生成的复算命令能对得上。
图片：有透明通道时透明区是背景；没有透明通道时按亮度，暗部当物体，`--invert` 反过来。

导出的 `flow_data.js` 会把网格分辨率的掩膜按位打包进 `meta.obstacle.mask`
（224×132 的掩膜只占 4.9 KB），回放页据此原样画出障碍物，不再猜几何形状。

两点使用上的注意：导入会重建一次流场（新障碍物从无涡的均匀来流重新起算）；
自定义模型无法编码进"复制链接"，分享链接只保留解析形状，"交给 Python 复算"的
命令里文件名是占位符，需要换成你本机的实际路径。

## 数学模型

无量纲化之后求解二维不可压缩 Navier–Stokes：

```
∇·u = 0                          (质量守恒)
∂u/∂t + (u·∇)u = -∇p + (1/Re)∇²u  (动量守恒)
```

长度以网格间距 `h = 1` 计，速度以来流 `u∞` 计，物体特征尺寸 `D = 2·size`，
于是 `Re = u∞·D/ν`，程序按给定的 Re 反解出 `ν`。

边界条件：左边界 `u = u∞, v = 0`（均匀入流），右边界零梯度出流，
上下边界自由滑移（`v = 0`，法向速度为零但保留切向滑移），固体内部 `u = v = 0`（无滑移）。
无滑移不只是"固体内速度置零"：粘性步里固体邻点按速度 0 代入（Dirichlet），
物面才会对流体施加剪切；若按 Neumann 处理，平行于来流的壁面一点摩擦都没有
（`tests/test_solver.py` 的通道算例专门检查这一点）。

## 数值方法：投影法（pressure correction）

每一步分四段，这是 Chorin 投影法的标准拆分。设 `u*` 为中间速度：

1. **半拉格朗日平流**：沿特征线向后追踪 `x - dt·u*`，对旧场做双线性插值。
   该格式对任意 `dt` 稳定（无条件稳定），代价是带一阶数值粘性。
   数值粘性约为 `u∞·h·(1-CFL)/2`，**因此取 CFL = u∞·dt/h ≈ 1 最省耗散**，
   这就是默认 `dt = 1.0` 的原因，而不是随便选的。
2. **粘性扩散**：解 `(I - ν·dt·∇²)w = w*` 的 Jacobi 迭代（隐式，不受 `ν·dt/h² ≤ 1/2` 限制）。
3. **涡度约束**：`f ∝ N × ω`，`N = ∇|ω|/|∇|ω|`，把平流抹掉的小尺度涡"顶"回去。
4. **压力投影**：解 Poisson 方程 `∇²p = ∇·u*`，再令 `u = u* - ∇p`，得到无散场。

### 两个踩过的坑（值得写进报告）

**出流必须给压力 Dirichlet 条件。** 一开始入流、出流、上下壁全用 Neumann
（`∂p/∂n = 0`，靠数组四周复制边界值实现），结果投影后散度反而比投影前更大：

```
div_rms 投影前 7.9e-03 -> 投影后 3.2e-02      # 错的
```

原因是纯 Neumann 的 Poisson 问题有相容性条件 `∫∇·u = ∮∂p/∂n = 0`；
而我们固定了入流速度、尾流又让出流通量与之失衡，方程根本无解，迭代只能停在残差上。
改成出流 `p = 0`（每步把最后一列压力钉为 0）后立刻正常。

**涡度约束项必须限幅。** Fedkiw 原始形式 `f = ε·h·(N × ω)` 的力按 `1/dt` 放大，
在 `dt ≈ 1` 的设置下直接把速度推爆：

```
eps=1.5 -> |u|/u∞ = 494       eps=3.0 -> 溢出到 1e55
```

这里把它归一化成"每步速度增量不超过 `eps·u∞`"，`eps` 的可用范围变成 `[0, 0.3]`，
与 `dt`、网格分辨率解耦。`solver.py` 里 `step()` 会检查速度是否有限，
发散时直接报错而不是给出 NaN 结果。

### 浸没固体的处理

固体用布尔掩膜表示（staircase 近似边界）。速度场在固体内始终置零，
于是中心差分的散度会把"界面处质量通量被截断"这件事自动算进源项；
压力迭代时把固体邻点替换成中心值，等价于在物面施加 `∂p/∂n = 0`。

粘性步则相反：固体邻点按速度 0 代入（Dirichlet），物面才会对流体施加剪切。
如果这里也沿用零梯度的 Neumann，平行于来流的壁面一点摩擦都没有，等于自由滑移；
两块平板夹出的通道里速度剖面会一直是平的，加了物面摩擦后才发展成
中间快、近壁慢的 Poiseuille 型剖面（`tests/test_solver.py` 的通道算例检查这一点）。

这是最简单可行的做法，代价是物面通量只有一阶精度——见"局限与改进"。

### 示踪粒子

粒子是被动标量（不反馈给流体），用二阶 Runge–Kutta（中点法）积分 `dx/dt = u`，
每隔 `record_every` 步存一个点，出域 / 进入固体 / 在滞止区待太久即回收并在入流边界重新播种。

注意：**非定常流里轨迹线（pathline）≠ 流线（streamline）**。
本程序画的是轨迹线——粒子真实走过的路径；
定常流两者才重合。卡门涡街下拖尾被卷进涡里形成的螺旋，正是轨迹线的特征。

脱落频率用尾流中心线横向速度探针估计，取相邻过零间隔的中位数（半周期）。
不用 FFT：记录窗口只有几个周期，FFT 会把窗函数最低的 bin 当成主峰，给出假的低频解。

## 导出格式

`web/flow_data.js` 里是一个 `window.FLOW_DATA` 全局变量。之所以用 `.js` 而不是 `.json`：
`file://` 下 `fetch()` 会被 CORS 拦掉，而 `<script src>` 不受影响，双击就能看。

数据用 **int16 定点编码 + base64**：涡度场和轨迹点如果按十进制写进 JSON 会有上百万个数
（几十 MB），量化到 `[-32767, 32767]` 后 224×132 的默认工况约 1.3 MB，仓库附带的
448×264 演示数据约 5.5 MB（`--record-every 2` 的默认精度）。解码公式：

```
t = q / 32767                       # 回到 [-1, 1]
value = lo + (t + 1)/2 · (hi - lo)  # 区间记在 meta.path_ranges / meta.wmax
```

`meta.t0` 记录每条轨迹的起始时刻，播放器据此决定这条线什么时候开始出现——
否则所有轨迹都会从第 0 帧一起画出来，时间上是错的。

用 `--stl / --obj / --image` 时，`meta.obstacle` 变成
`{shape:"model", kind, name, axis, size, mask}`，`mask` 是按位打包的 base64
（第一个格子是第一个字节的最低位），回放页直接还原成像素，不做形状判断。

## 参数表

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `--shape` | circle | 物体形状：circle / square / ellipse |
| `--stl` `--obj` | — | 导入 3D 网格，沿 `--axis` 投影成二维剪影 |
| `--image` | — | 导入 PNG/JPG 轮廓图（透明区或暗部为物体） |
| `--axis` | z | 投影轴：z=俯视 xy，y=侧视 xz，x=侧视 yz |
| `--invert` | — | 图片反相（浅色物体 / 深色背景） |
| `--size` | 14 | 特征半径（格数），`D = 2·size`；导入模型时是剪影最长边的一半 |
| `--ratio` `--angle` | 0.3 / 20 | 椭圆短长轴比与倾角 |
| `--nx` `--ny` | 224 × 132 | 网格数 |
| `--re` | 300 | 雷诺数 |
| `--dt` | 1.0 | 时间步长，CFL = u∞·dt/h |
| `--iters` | 60 | 压力 Poisson 迭代数 |
| `--backend` | cpu | 求解后端：`cpu`（NumPy / C++）或 `cuda`（FP32 + CUDA Graph，需先构建扩展） |
| `--cpu-stages` | pressure | C++ 内核范围：pressure（压力投影）/ diffusion（扩散 + 压力）/ step（完整物理步） |
| `--pressure-kernel` | numpy | 压力内核：`numpy`，或 C++ 的 auto / scalar / avx2 / rolling；auto 不可用时回退 |
| `--threads` `--schedule` `--tile-rows` | 1 / dynamic / 8 | `--cpu-stages step` 的 OpenMP 线程数、调度方式与 tile 行数 |
| `--pressure-halo` | 1（CUDA 3） | 每个压力 tile 本地推进的轮数，少交换边界；CPU 1–12，CUDA 1–16（普通 Jacobi 路径） |
| `--mg-cycles` | — | 1–60：压力阶段改用几何多重网格 V-cycle，需 C++ 后端；`--iters` 仍控制扩散轮数 |
| `--cuda-diffusion-halo` `--cuda-diffusion-tile-rows` | 5 / 24 | CUDA 分块扩散在片上推进的轮数（1–15）与核心高度（8/16/24/32） |
| CUDA 试验项 | — | `--cuda-diffusion-chebyshev`、`--cuda-pressure-chebyshev-min`、`--cuda-diffusion-soa/cluster`、`--cuda-tf32 off\|coarse\|correction\|all`，详见"CUDA 后端" |
| `--omega` | 1.0 | 超松弛因子；本实现里固体邻点已等效欠松弛，取 >1 会发散 |
| `--vcg` | 0.08 | 涡度约束强度（每步速度增量占 u∞ 的比例）；Re ≲ 40 时建议设 0，否则会人为激出脱落 |
| `--settle-transits` | 2.5 | 稳态等待几个流场穿越时间 |
| `--periods` | 4.0 | 未指定 `--steps` 时，按几个估算脱涡周期录制 |
| `--steps` | — | 录制阶段的物理步数，覆盖 `--periods`，不含预热。不能与 `--steady` 同用 |
| `--record-every` | 2 | 每隔几步存一个轨迹点（2 让播放器能插值到 60 fps） |
| `--frame-every` | 6 | 每隔几步存一张涡度场 |
| `--sub` | 4 | 涡度场导出降采样倍数 |
| `--steady` | — | 只跑到近定常；低 Re（≲ 40，配合 `--vcg 0`）时用 |

例如 `py fluid/run_sim.py --size 50 --steps 3640` 会在预热后录制 3640 步。轨迹和涡度场按原采样间隔保存，录制短于任一采样间隔时，该项在最后一步采一次。

## 课程知识与核心设计

这一节只讨论"用了什么、为什么这样选、代价是什么"，投影法、涡度约束的具体步骤在上面展开。

| 环节 | 数据结构 / 算法 | 选择理由 | 开销 |
| --- | --- | --- | --- |
| 速度、压力、涡量 | 行主序一维数组，下标 `y·nx + x` | 邻点访问是固定的 `±1`、`±nx` 偏移，numpy 向量化最直接；JS 端 `Float32Array` 同一布局 | 每个场 O(N) |
| 固体边界 | 布尔掩膜 | 每格 1 字节；解析形状用公式生成，导入模型用栅格化生成，后续代码只认掩膜 | O(N) |
| 平流 | 半拉格朗日：反向特征线 + 双线性插值 | 对任意 `dt` 稳定，允许 CFL ≈ 1；代价是一阶精度（数值粘性） | 每格 O(1) |
| 粘性、压力 | 线性方程组的 Jacobi / Gauss-Seidel 迭代 | 每次迭代是纯邻点加权平均，实现短、易向量化；固定次数让每步成本可预测 | 每次 O(N) |
| 涡脱频率 | 探针过零间隔取中位数 | 记录窗口只有几个周期，FFT 会被窗函数带偏；过零法 O(T) 且对噪声稳健 | O(T) |
| 示踪粒子 | 每条轨迹一个定长环形缓冲 | 追加 O(1)，不搬移数据；写满即覆盖最旧点，正好形成"拖尾" | 内存 O(P·L) |
| 导出 | int16 量化 + base64 | 十进制 JSON 要几十 MB；224×132 约 1.3 MB，附带的 448×264 演示数据约 5.5 MB，误差不超过半个量化台阶 | 编解码 O(数据量) |
| 模型投影 | 三角形正绕向 nonzero 填充 / 4× 超采样并集 | 把"3D 剪影"化成 2D 栅格化，与解析形状共用同一套掩膜与碰撞判断 | O(三角形数 × 包围盒) |

记 `N = nx·ny`（默认 3.0×10⁴），`iters` 为压力迭代数（默认 60），`P` 为粒子数（默认 170），
`L` 为拖尾长度。单个时间步的开销：

```
平流 O(N) + 粘性 O((iters/4)·N) + 压力投影 O(iters·N) + 粒子 O(P)
⇒ 每步 O(iters·N + P)，iters ≫ 1 时由压力迭代主导
```

内存：场 O(N)（u、v、p、ω、掩膜与若干临时数组）；轨迹 O(P·L)；导出的涡度帧
O(F·(nx/sub)·(ny/sub))。默认整份 `flow_data.js` 约 1.3 MB（附带的 448×264 演示数据约 5.5 MB）。

选型上的几个取舍：

1. **Jacobi（Python）vs. Gauss-Seidel（JS）。** 两者不动点相同（固体邻点替换成中心值，
   等价于物面 `∂p/∂n = 0`），但 GS 每步用最新值、收敛更快，所以浏览器只迭代 40 次
   就能把散度压下去；Python 选 Jacobi 是因为它可以整场向量化，代码短且快。
2. **collocated 网格 vs. MAC 交错网格。** 选 collocated：u、v、p 同一套格点，插值、
   导出、粒子采样都简单。代价是压力 Poisson 用紧致 5 点模板，而散度和压力梯度用
   跨两格的中心差分，三者不配套，投影后的中心差分散度降不到零，残差封顶在 3.5e-03；
   换 MAC 能再降一个量级，但代码量约翻倍，本项目明确记录了这个天花板（见"局限与改进"）。
3. **固定迭代次数 vs. 收敛判据。** 固定 60 次：每步成本恒定，浏览器不掉帧；
   收敛判据在尾流紊乱时迭代次数会上下波动。实测 60 加到 100、120 残差不再下降，
   说明瓶颈是格式精度而非迭代不足，60 次是性价比点。
4. **二维 vs. 三维。** 三维要多一个量级的计算与内存，还要解三维 Poisson；
   课程演示要的是"看得清涡街"，二维足够，且不假装能描述三维转捩。
5. **回放：把每帧 O(P·L) 降成 O(1)。** 已完成的轨迹段不会再变，一次性烘焙进离屏画布，
   之后每帧只 `drawImage` 一次；否则片尾每帧要重画十几万个点，实测掉到 30 fps 以下。
   配合小数播放头（相邻记录点线性插值、相邻涡度帧叠化）与 `--record-every 2` 的加密采样，
   回放页按屏幕像素比自适应 1–2× 超采样（逻辑画布固定 1120 宽，换更细的数据只增加细节，
   不改变字号与粒子尺寸），粒子头用径向渐变 + 加色混合。本机无头 Edge（软件光栅）实测：
   1120 宽、1× 后备缓冲约 100 fps；DPR = 2 的 2076 宽约 41 fps，真机 GPU 会更快。

## 测试与结果

### 自动测试

```bash
py -m unittest discover -s tests -v
# Ran 48 tests — OK（未构建扩展与无 GPU 时 skipped=20）
```

48 个用例不依赖浏览器，临时文件都写在系统临时目录、不落进仓库，覆盖几何、求解器、
数据格式与后端对齐四部分。其中 C++/CUDA 后端的 20 个用例需要先构建可选扩展
（CUDA 用例还需要可用的 NVIDIA GPU），未满足时自动跳过，其余 28 个照常运行。
另有 `tests/test_web_parallel.cjs` 用 Node
（`node --test tests/test_web_parallel.cjs`）验证 Web Worker 分条 Jacobi 与主线程
整体求解逐值一致，不依赖浏览器。

| 测试文件 | 覆盖内容与代表用例 |
| --- | --- |
| `tests/test_geometry.py` | 几何导入与掩膜：翼型三轴投影面积（z=72、y=392、x=168 格）；掩膜位打包与 JS 端位序一致（首格在首字节最低位）；图片暗部 / 反相 / alpha 优先级；退化投影、未知扩展名、全白图片分别报错 |
| `tests/test_solver.py` | 求解器与数据格式：圆 / 方 / 椭圆掩膜面积；投影后散度下降、固体无滑移、通道壁面摩擦（Poiseuille 型剖面）；双线性插值在线性场上精确、域外钳制；合成 0.2 Hz 信号的 St 估计误差 < 0.01，低幅噪声与过零间隔散乱的信号判为无涡街（St = 0）；int16 编解码误差有界且正确削顶；粒子轨迹不出域 |
| `tests/test_pressure_cpu.py` | C++ 后端对齐：压力投影、扩散与整步推进逐值与 NumPy 一致（rtol 1e-13，含掩膜、出流与向量尾部）；粘性步固壁邻点按无滑移 Dirichlet 处理；多重网格与 60 轮 Jacobi 解同一 Poisson 问题、串行与多线程整步一致；记录帧与示踪粒子不随线程数变化。需要构建扩展，否则整类跳过 |
| `tests/test_cuda_diffusion.py` | CUDA 分块扩散：固体通道壁面的无滑移摩擦让近壁速度显著降低。需要构建 CUDA 扩展与 GPU |
| `tests/test_cuda_multigrid.py` | CUDA 多重网格：与 CPU 多重网格逐值一致（rtol 3e-5，含奇数网格与部分粗 tile）、不同压力 tile 高度结果不变、TF32 试验模式与普通路径的偏差有界。需要构建 CUDA 扩展与 GPU |
| `tests/test_web_parallel.cjs` | Web Worker 并行：分条 halo Jacobi 在不均匀条宽、掩膜与出流边界下与整体求解逐值一致（Node 自带 test runner） |

### 物理结果

仓库附带的回放数据（圆柱，Re = 300，448×264，D = 56 格）的诊断量：

```
St = 0.225                    文献值：无界圆柱 Re = 300 时 St ≈ 0.20–0.21，偏高约 7–12%
|u|/u∞ = 2.09                 无界势流的表面峰值是 2.00；这里 D/H = 56/264 ≈ 0.21，
                              上下壁的阻塞让间隙流更快，略超 2 属正常
div_rms 投影前 4.1e-03 -> 投影后 1.5e-03
```

更细的 448×264 网格比命令行默认的 224×132（St = 0.244）更接近文献值；记录窗口
只有几个周期，换机器或初值复跑时 St 会有几个百分点的小幅波动（提交的回放数据
对应这次 St = 0.225 的运行）。
`web/replay.html` 右侧面板会显示这些数字，换参数后重跑会自动更新；
交互页则实时显示同一组诊断量。同工况下 Python（Jacobi）与浏览器（GS）的对照
在"交互实验台"一节：St 0.244 vs 0.27、速度峰值 2.03 vs 2.31（Python 取记录
末步，面板取稳定窗口）、散度同量级——两套独立实现互相印证。

单点数字之外，下面再用一条 St–Re 曲线、低 Re 回流区长度和散度残差下限
做系统验证。

### 物理验证：St–Re 与低 Re 回流区

验证脚本是 `tools/validation.py`，所有数字都能在默认网格（224×132，D=28，
D/H ≈ 0.21）上重跑复现：

```bash
py tools/validation.py st-re                      # 默认 vcg=0.08 的 St–Re
py tools/validation.py st-re --vcg 0              # 关掉涡度约束再扫一遍
py tools/validation.py recirculation              # Re=20/40 回流区长度
py tools/validation.py divergence                 # 散度残差 vs 压力迭代数
```

**St–Re 关系**（每档先等 2.5 个穿越时间，再记录 4 个预期周期，用过零间隔
中位数估计频率）：

| Re | 100 | 200 | 300 | 400 | 600 | 1000 |
| --- | --- | --- | --- | --- | --- | --- |
| 本程序（默认 vcg = 0.08） | 0.244 | 0.267 | 0.244 | 0.232 | 0.227 | 0.206 |
| 本程序（vcg = 0） | 0.191 | 0.206 | 0.225 | 0.235 | 0.238 | 0.262 |
| 无界圆柱文献 | 0.164 | 0.180 | 0.203 | 0.209 | 0.210 | 0.211 |

![St–Re：本程序两条曲线与无界圆柱文献值](screenshots/st-re.png)

怎么读这张图：

- Re=100–200 的低 Re 段，两条曲线都明显高于文献（vcg = 0 高 14–17%，默认
  高 48–49%），方向与阻塞一致：D/H ≈ 0.21 会显著压低临界 Re（无界约 47），
  间隙流加速、尾涡形成区变短，St 因而偏高；阶梯物面与一阶平流也有贡献。
  本程序没有单独做无阻塞对照，所以只能说"偏高与阻塞同向"，没有拆分各项的
  定量份额。
- 涡度约束会改变 St 的数值：Re ≤ 200 时抬高约 30%（Re=100 时 0.191 →
  0.244），Re=1000 时压低约 20%（0.262 → 0.206）。它是为可视化补偿涡量
  耗散的经验项；做定量验证时建议 `--vcg 0`，并在结论里注明设置。
- vcg = 0 的曲线从 0.191 单调升到 0.262，趋势方向与文献一致（St 随 Re
  增大），但高 Re 端仍在上升、没有平台化，且整体偏高——与阻塞在高 Re 下
  更强的效应相符。默认曲线的高 Re 端被数值粘性压低（有效 Re 低于设定 Re），
  只能定性参考。

**低 Re 回流区长度。** 关掉涡度约束，从物体后缘沿中心线找 u 变正的再附着点
（先做 5 点平滑，要求连续 5 格为正，避免噪声造成的假过零）：

| Re | 本程序 Lr/D | 无界文献 | 说明 |
| --- | --- | --- | --- |
| 20 | 1.50（定常） | ≈0.9 | 阻塞 + 阶梯物面把回流区拉长约 1.6× |
| 40 | 1.3–3.4（振荡） | ≈2.2（定常） | 本通道临界 Re 显著低于无界的 47，Re=40 已非定常；时均约 2.2 |

Re=20 在 4000 步内稳定在 1.50D，每 250 步采样的波动小于 0.01D，与"低 Re
定常尾流"的物理一致，但比无界文献长 60%：21% 的阻塞会拉长回流区，阶梯
物面在低分辨率下等效地"加厚"物体，两者都让再附着点后移。

Re=40 的再附着点持续振荡（1.3–3.4D），说明本通道已经越过临界 Re——无界
圆柱的临界值约 47，阻塞会把它显著压低，这与 Re=20 定常、Re=40 振荡的观察
一致（临界值落在两者之间）。其时间平均约 2.2D，恰好接近无界文献的定常值
2.2D，但流态已经是周期性的，报告里按"非定常、时均"记录。

顺带一个容易踩的坑：默认 `vcg=0.08` 会让 Re=20 的尾流也摆动起来
（Lr 在 1.1–4.1D 间漂移，始终不回 1.5D）。低 Re 定量测量务必加 `--vcg 0`。

**散度残差下限。** 在默认工况 t=560 的同一流场上，只改压力投影的迭代数：

| 每次投影迭代数 | 全局 div_rms | 远离物面（>3 格） |
| --- | --- | --- |
| 60 | 4.9e-03 | 4.7e-03 |
| 240 | 4.8e-03 | 4.5e-03 |
| 20000 | 5.2e-03 | 4.9e-03 |

投影前 1.0e-02（远离物面 9.5e-03）。迭代数加两个数量级，残差只降约 3%；
把物面附近 3 格剔除，残差仍是同一量级。这证实下限来自紧致 5 点压力
Poisson 与跨两格中心差分（散度和梯度）的模板不匹配——是离散格式的天花板，
不是迭代没收敛，也不是物面精度造成的。

### 边界与异常情况

| 情况 | 处理方式 | 结果 |
| --- | --- | --- |
| STL 沿某轴投影面积为 0（三角形共线） | 抛 `ValueError`，提示换投影轴 | 测试覆盖 |
| 不支持的格式（如 `.ply`） | 抛 `ValueError` 并列出可用格式 | 测试覆盖 |
| OBJ 四边形面 | 扇形三角化成两个三角形 | 测试覆盖 |
| 无透明通道的全白图片 | 抛 `ValueError`（找不到物体） | 测试覆盖 |
| 涡度约束过强导致发散 | `step()` 检查有限性，出现非有限值时报错，不写 NaN | eps 过大时可复现；正常范围 [0, 0.3] 稳定 |
| 低 Re（≲ 30）不脱落 | `--steady --vcg 0` 跑到近定常即停 | Re=20 定常（Lr ≈ 1.5D）；本通道阻塞比 0.21 把临界 Re 显著压低，Re=40 非定常属物理；默认 `vcg=0.08` 会让 Re=20 也摆动，定量测量用 `--vcg 0` |
| 低幅值 / 无规则周期的尾流 | `shed_frequency` 用幅值门槛 + 过零间隔规则性判据，不合格时 St 报 0 | 修复前对示例翼型报假的高频 St（2.3 以上）；双门槛只拦不规则噪声，规则信号正常放行（细网格翼型尾缘 St ≈ 1.1，按弦长归一；PR #2 修正 JS 涡量后与 Python 同现象，Python 端 ≈ 1.4） |
| 出流改回纯 Neumann（负例） | 投影后散度反而增大 | 7.9e-03 → 3.2e-02，已改 Dirichlet |
| 粗网格（168×100） | St 比细网格低一成上下 | 约 0.24（细网格约 0.27），属格式趋势，非 bug |

## 局限与改进

诚实说清楚，报告里被问到不至于没话说：

1. **投影在 collocated 网格上不精确。** 压力 Poisson 用紧致 5 点 Laplace，
   散度和梯度却是跨两格的中心差分，它们组合出的是宽模板 Laplace，与所解方程不同，
   所以投影后的中心差分散度不会降到零。残差散度因此停在 `3.5e-03` 量级，
   把 `--iters` 加到上万次也只降几个百分点；把物面附近 3 格从统计里剔除，
   残差仍是同一量级——这是离散格式的天花板，不是迭代没收敛，也不是物面精度
   造成的（阶梯物面另有一阶误差）。彻底解决要换 MAC 交错网格或贴体网格。
2. **数值粘性不可忽略。** 半拉格朗日格式一阶精度，有效 Re 低于设定 Re。
   涡度约束只能补偿部分，所以涡街比真实高 Re 流动更"糊"。
3. **二维、层流、无湍流模型。** 真实 Re > 2000 的尾流是三维且转捩的（A 模式不稳定性），
   本程序不描述那个物理。
4. **示踪粒子不反馈流体**，即假设粒子密度与流体一致、无惯性（Stokes 数 = 0）。
5. **涡度色标削顶**：`ωmax` 取第 99.5 百分位，物面附近更强的涡量被截色显示。
6. **导入模型取的是正投影剪影，不是真实截面。** 二维模拟只能描述一个平面内的绕流；
   带孔洞、细长或前后重叠的 3D 模型，投影可能比真实截面更"胖"或丢细节。
   需要严格截面时，先在建模软件里切出轮廓再导入图片。
   剪影的 D 由最长边定义，物体的迎流宽度不受单独控制。

如果继续做，优先级会是：换 MAC 交错网格或贴体网格把散度再降一个量级；
平流改二阶格式（BFECC / MacCormack）降低数值粘性；做三维版本；
补粒子与流体的双向耦合；回放页加多结果对比与时间轴缩略图。

## 页面操作

**交互页 `web/index.html`**：左键拖动障碍物移动，拖边缘圈或滚轮改尺寸，双击空白加物体，
`Delete` 删物体，空格暂停/继续，`→` 单步。导入模型后同样拖动、滚轮缩放，右侧可以换投影轴。
右侧面板的参数全部即时生效。
"导出 PNG" 把当前画面存成图片，"复制链接"把配置写进 URL，"复制命令"拿到等价的 Python 命令行。

**回放页 `web/replay.html`**：空格播放/暂停，左右方向键单步。滑块：拖尾长度
（45% 像彗尾，100% 显示完整路径）、背景场（涡度 / 无）、轨迹与粒子开关。
"导出当前画面 PNG" 直接把 canvas 存成图片，换一帧再导就是一组不同时刻的对比图，可直接插进报告。

## 在线演示与部署

在线地址（GitHub Pages，源为 `main` 分支根目录）：

- 交互实验台：<https://tonghaiting.github.io/FluidSimulation/>
- Python 结果回放：<https://tonghaiting.github.io/FluidSimulation/web/replay.html>

仓库里没有构建步骤，静态文件直接发布：

1. 推到 GitHub 后进入仓库 **Settings → Pages**；
2. **Source** 选 `Deploy from a branch`，分支选 `main`，目录选 **`/ (root)`**；
3. 等半分钟，访问上面的地址（交互页是 `web/index.html`，回放页是 `web/replay.html`）。

Pages 的分支源只允许根目录或 `/docs` 两个位置，`/web` 这类子目录选不到。
所以根目录放了一个 `index.html`，只做一件事：跳到 `web/index.html`。
页面本身都在 `web/` 里，全部相对路径引用，本地 `file://` 和线上 `https://` 都能跑。
回放页优先播放本地生成的 `flow_data.js`。首次克隆或静态部署时，页面会自动载入仓库附带的 `flow_demo.js`。

## 来源与 AI 使用声明

```
使用工具：Qoder（Agent 编程助手，学校合作的智能体服务）

参与环节：需求梳理与功能取舍、方案比较、求解器与页面代码编写、调试、
          测试用例与文档整理

本人完成的设计、修改与判断：确定选题、使用场景与验收标准；确定两种形态
（Python 精度优先 / 浏览器交互优先）与五个核心功能；修改过求解器与页面
中的部分代码与默认参数；逐项运行并验收交互页、回放页与命令行流程，确认
截图与最终提交版本一致

验证方法及结果：py -m unittest discover -s tests -v 的 48 个用例全部通过
（未构建可选扩展或无 GPU 时 20 个 C++/CUDA 后端用例自动跳过，其余 28 个
约 2–3 s 跑完）；附带回放数据（448×264）的诊断量与理论对照（St = 0.225，
文献约 0.21；|u|/u∞ = 2.09，略高于无界势流上界 2.00，与 21% 阻塞使间隙流
加速的方向一致）；另用 tools/validation.py 做了 St–Re 曲线（Re = 100–1000）、
低 Re 回流区长度与散度残差下限的验证；同工况下 Python 与 JS 两套实现互相
对照（St 0.244 vs 0.27，速度峰值 2.03 vs 2.31）；所有截图均由最终提交版本
重新运行生成

代表性协作案例：
1. 出流压力边界：最初四周全用 Neumann，投影后散度反而从 7.9e-03 涨到
   3.2e-02。独立对照后确认是纯 Neumann Poisson 的相容性条件不满足（固定
   入流与出流通量失衡），改为出流 p = 0 后恢复正常。
2. 涡度约束发散：Fedkiw 的原始形式在 dt ≈ 1 下把速度推爆（eps = 1.5 时
   |u|/u∞ = 494，eps = 3.0 时溢出到 1e55）。改为按"每步速度增量 ≤ eps·u∞"
   归一化后，eps 的可用范围变成 [0, 0.3]，与 dt、网格分辨率解耦。
3. 示例翼型的投影轴：初版 STL 把展长写在 x 轴，--axis z 投出来是矩形而不是
   翼型；检查顶点排布后把弦长放 x、厚度放 y、展长放 z，并用三轴投影面积
   断言（72 / 392 / 168 格）回归。
4. 翼型的假 St：初版面板对示例翼型报出 2.3 以上的高频 St。检查过零间隔发现
   毫无规律（MAD/中位数约 0.52），是宽带噪声而不是涡街；先加幅值门槛，再补
   过零间隔规则性判据。后来 PR #2 修正了 JS 端涡量差分把 x/y 写反的 bug，
   修正后面板与 Python 都给出规则周期振荡（细网格薄翼尾缘，面板按弦长归一
   St ≈ 1.1，Python 端 ≈ 1.4），双门槛放行这种规则信号，只拦不规则噪声。

引用与复用的外部资源：
- Stam, Stable Fluids, SIGGRAPH 1999：半拉格朗日平流的算法思想；
- Fedkiw et al., Visual Simulation of Smoke, SIGGRAPH 2001：涡度约束；
- Chorin (1968)：投影法（pressure correction）；
- NACA 0012 厚度分布公式：models/airfoil.stl 的示例几何，由
  tools/make_airfoil.py 生成；
- numpy、Pillow：数值运算与图像读取；pybind11、OpenMP、CUDA：可选后端；
  三个 PR 均为课程同学提交、经审查与测试后合并：
  GMyhf 的 PR #1（粘性步无滑移固壁与散度残差解释修正）、
  Qianyv-Li8262 的 PR #2（C++/CUDA 后端、Web Worker 并行与回放渲染加速，
  合并时扩散核同步改为无滑移边界）、
  Qianyv-Li8262 的 PR #3（CPU/CUDA 几何多重网格、CUDA 分块扩散与 TF32
  试验，合并时统一各后端的无滑移物面与 Worker 扩散边界）；
- Playwright：仅用于自动截图与页面测试，不参与交付物的运行。
以上文献只提供算法思想。除上述已合并的课程同学 PR 以外，项目代码为自行实现，
没有直接复制其他项目的代码。
```


---

报告生成日期：2026-12-02 · 对应代码版本：Git 标签 `v1.4-hd-render`
