"""运行绕流模拟，把示踪粒子轨迹与涡度场导出给 web/replay.html 播放。

    py fluid/run_sim.py                          # 默认圆柱 Re=300
    py fluid/run_sim.py --shape square --re 120
    py fluid/run_sim.py --shape ellipse --size 14 --ratio 0.3 --angle 20
    py fluid/run_sim.py --stl models/airfoil.stl --axis z --size 16
    py fluid/run_sim.py --image outline.png --invert
    py fluid/run_sim.py --settle-transits 1.5 --periods 2

导出 web/flow_data.js（浏览器 file:// 下可直接 <script> 读取）与 data/flow_data.json。
所有物理量无量纲：长度以网格间距 h=1 计，速度以来流 u_inf 计。
"""

import argparse
import base64
import json
import os
import sys
import time

import numpy as np

# Windows 控制台默认按 GBK 输出，中文提示会变成乱码；统一改成 UTF-8。
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geometry as geom  # noqa: E402
from solver import Fluid, TracerSet, make_solid  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q = 32767.0
ST_GUESS = 0.2  # 圆柱高 Re 下的经验脱落数，仅用于估算记录时长


def encode(values, lo, hi):
    """把浮点数组量化到 int16 再 base64，避免 JSON 里塞上百万个十进制数。"""
    a = np.asarray(values, dtype=np.float64)
    t = (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)
    q = np.rint(np.clip(t, 0.0, 1.0) * (2.0 * Q) - Q).astype("<i2")
    return base64.b64encode(q.tobytes()).decode("ascii")


def block_mean(a, sub):
    ny, nx = a.shape
    hy, hx = ny // sub, nx // sub
    if hy < 1 or hx < 1:
        return a
    return a[: hy * sub, : hx * sub].reshape(hy, sub, hx, sub).mean(axis=(1, 3))


def shed_frequency(series, sample_dt, min_std=0.0, max_mad=0.35):
    """尾流中心线横速探针的过零周期估计；相邻两次过零算半个周期。

    过零用线性插值定位，间隔取中位数。不用 FFT：记录窗口往往只有 1~2 个周期，
    FFT 只会把窗函数最低的 bin 当成主峰，给出假的低频解。

    两个假阳性门槛，与浏览器面板一致：
    - min_std：探针信号标准差低于它时认为没有周期性脱落（否则噪声也会过零）；
    - max_mad：过零间隔的 MAD/中位数超过它时认为过零没有规则周期。翼型示例
      的信号幅值不小（σ≈0.044），但间隔 MAD/中位数≈0.52，是宽带噪声而不是
      涡街，修复前会报出假的高频 St。
    """
    x = np.asarray(series, dtype=np.float64)
    if x.size < 12:
        return 0.0
    if float(np.std(x)) < min_std:
        return 0.0
    x = x - np.median(x)
    cross = []
    for i in range(x.size - 1):
        a, b = x[i], x[i + 1]
        if (a < 0.0 <= b) or (b < 0.0 <= a):
            frac = a / (a - b) if a != b else 0.0
            cross.append((i + frac) * sample_dt)
    if len(cross) < 5:
        return 0.0
    gaps = np.diff(cross)
    half = float(np.median(gaps))
    if not half > 0.0:
        return 0.0
    mad = float(np.median(np.abs(gaps - half)))
    if mad > max_mad * half:
        return 0.0
    return 1.0 / (2.0 * half)


def parse_args():
    p = argparse.ArgumentParser(description="绕流模拟与可视化数据导出")
    g = p.add_argument_group("物体")
    g.add_argument("--shape", choices=["circle", "square", "ellipse"], default="circle")
    g.add_argument("--size", type=float, default=14.0, help="特征半径(格数)，D = 2*size")
    g.add_argument("--ratio", type=float, default=0.3, help="ellipse 短轴/长轴")
    g.add_argument("--angle", type=float, default=20.0, help="ellipse 倾角(度)")
    g.add_argument("--x-pos", type=float, default=0.18, help="物体横坐标占域长比例")
    g.add_argument("--y-pos", type=float, default=0.5, help="物体纵坐标占域高比例")
    m = p.add_argument_group("导入模型（与 --shape 二选一）")
    m.add_argument("--stl", default=None, help="STL 网格，沿 --axis 投影成二维剪影")
    m.add_argument("--obj", default=None, help="OBJ 网格，沿 --axis 投影成二维剪影")
    m.add_argument("--image", default=None, help="PNG/JPG 轮廓图：透明区或暗部当物体")
    m.add_argument("--axis", choices=["x", "y", "z"], default="z",
                   help="3D 模型沿哪个轴投影（z=俯视 xy，y=侧视 xz，x=侧视 yz）")
    m.add_argument("--invert", action="store_true", help="图片反相：浅色物体 / 深色背景")
    w = p.add_argument_group("数值")
    w.add_argument("--nx", type=int, default=224)
    w.add_argument("--ny", type=int, default=132)
    w.add_argument("--re", type=float, default=300.0, help="雷诺数 Re = u_inf*D/nu")
    w.add_argument("--u", type=float, default=1.0, help="来流速度 u_inf")
    w.add_argument("--dt", type=float, default=1.0,
                   help="时间步长；取 CFL=u_inf*dt/h≈1 时半拉格朗日的数值粘性最小")
    w.add_argument("--iters", type=int, default=60, help="压力 Poisson 的迭代数")
    w.add_argument("--backend", choices=["cpu", "cuda"], default="cpu",
                   help="cuda 使用 FP32 完整物理步与 CUDA Graph")
    w.add_argument("--pressure-kernel", choices=["numpy", "auto", "scalar", "avx2", "rolling"],
                   help="压力投影内核。auto 优先使用 C++，不可用时回退到 NumPy")
    w.add_argument("--cpu-stages", choices=["pressure", "diffusion", "step"], default="pressure",
                   help="C++ 范围：压力，扩散加压力，或者完整物理步")
    w.add_argument("--threads", type=int, default=1, help="完整 C++ 步进的 OpenMP 线程数")
    w.add_argument("--tile-rows", type=int, default=8, help="每个 OpenMP tile 的行数")
    w.add_argument("--pressure-halo", type=int, choices=range(1, 17), metavar="1–16",
                   help="每个压力 tile 在本地推进几轮。CPU 支持 1–12，默认 1。CUDA 支持 1–16，默认 3")
    w.add_argument("--cuda-pressure-tile-rows", type=int, choices=[4, 8, 16, 32],
                   help="CUDA 压力 tile 的核心高度，默认 8 行")
    w.add_argument("--cuda-diffusion-halo", type=int, choices=range(1, 16), metavar="1–15",
                   help="CUDA 扩散 tile 在寄存器中推进的轮数，默认 5")
    w.add_argument("--cuda-diffusion-tile-rows", type=int, choices=[8, 16, 24, 32],
                   help="CUDA 扩散 tile 的核心高度，默认 24 行")
    w.add_argument("--cuda-diffusion-chebyshev", type=int, choices=range(1, 16), metavar="1–15",
                   help="用指定次数的 Chebyshev stencil 更新求解隐式扩散")
    w.add_argument("--cuda-pressure-chebyshev-min", type=float,
                   help="用 [给定值, 2] 谱区间的 Chebyshev 平滑器推进压力多重网格")
    w.add_argument("--cuda-diffusion-soa", action="store_true", help="扩散内核用 SoA 交换 shared memory 边缘")
    w.add_argument("--cuda-diffusion-cluster", action="store_true",
                   help="用相邻两个 CUDA block 构成扩散 tile 并交换 distributed shared memory")
    w.add_argument("--cuda-tf32", choices=["off", "coarse", "correction", "all"], default="off",
                   help="TF32 试验。coarse 只换压力粗层，correction 求缺陷修正，all 直接使用 TF32")
    w.add_argument("--schedule", choices=["dynamic", "pinned-dynamic", "static", "weighted"],
                   default="dynamic", help="完整 C++ 物理步的 OpenMP 调度方式")
    w.add_argument("--pressure-tol", type=float, default=None,
                   help="C++ 后端的压力 Poisson 残差无穷范数阈值")
    w.add_argument("--mg-cycles", type=int, choices=range(1, 61), metavar="1–60",
                   help="启用多重网格压力求解并指定 V-cycle 数，--iters 仍控制扩散轮数")
    w.add_argument("--omega", type=float, default=1.0,
                   help="逐次超松弛因子；本实现里固体邻点已等效欠松弛，取 >1 会发散")
    w.add_argument("--vcg", type=float, default=0.08,
                   help="涡度约束强度 eps，含义是每步速度增量上限占 u_inf 的比例，建议 0~0.3")
    w.add_argument("--settle-transits", type=float, default=2.5, help="稳态等待几个穿越时间")
    w.add_argument("--periods", type=float, default=4.0, help="未指定 --steps 时，按几个估算脱涡周期录制")
    w.add_argument("--steps", type=int, help="录制阶段的物理步数，覆盖 --periods，不含预热")
    w.add_argument("--record-every", type=int, default=2,
                   help="每隔几步存一个轨迹点；取 2 时播放器能插值到 60 fps，取 4 更省体积")
    w.add_argument("--frame-every", type=int, default=6,
                   help="每隔几步存一张涡度场；默认与 record-every 配合成 3 tick 一帧，播放时叠化")
    w.add_argument("--sub", type=int, default=4, help="涡度场导出降采样倍数")
    w.add_argument("--tracers", type=int, default=170)
    w.add_argument("--seed", type=int, default=7)
    w.add_argument("--steady", action="store_true", help="只跑到近定常，低 Re 时用")
    args = p.parse_args()
    if args.backend == "cuda":
        if (args.pressure_kernel is not None or args.cpu_stages != "pressure" or
                args.threads != 1 or args.tile_rows != 8 or args.schedule != "dynamic"):
            p.error("--backend cuda 使用独立内核，不接受 CPU 内核配置")
        if args.pressure_tol is not None:
            p.error("--backend cuda 只支持固定轮数；--pressure-tol 需要 CPU C++ 后端")
        if args.mg_cycles and args.pressure_halo is not None:
            p.error("--pressure-halo 只用于 CUDA Jacobi；多重网格平滑器固定用两轮")
        if args.cuda_pressure_chebyshev_min is not None:
            if not args.mg_cycles or not 0 < args.cuda_pressure_chebyshev_min < 2:
                p.error("--cuda-pressure-chebyshev-min 要求 --mg-cycles 和 0 < 下界 < 2")
        if args.cuda_tf32 != "off" and not args.mg_cycles:
            p.error("--cuda-tf32 要求 --mg-cycles")
        if args.cuda_tf32 in ("correction", "all") and (args.cuda_diffusion_soa or args.cuda_diffusion_cluster):
            p.error("TF32 扩散试验要求常规 shared tile 布局")
        args.pressure_halo = args.pressure_halo or 3
        args.cuda_pressure_tile_rows = args.cuda_pressure_tile_rows or 8
        args.cuda_diffusion_halo = args.cuda_diffusion_halo or 5
        args.cuda_diffusion_tile_rows = args.cuda_diffusion_tile_rows or 24
        if not 1 <= args.iters <= 60:
            p.error("--backend cuda 要求 --iters 为 1–60")
    else:
        if args.cuda_pressure_tile_rows is not None:
            p.error("--cuda-pressure-tile-rows 需要 --backend cuda")
        if args.cuda_diffusion_halo is not None or args.cuda_diffusion_tile_rows is not None:
            p.error("CUDA 扩散 tile 参数需要 --backend cuda")
        if (args.cuda_diffusion_chebyshev is not None or args.cuda_pressure_chebyshev_min is not None or
                args.cuda_diffusion_soa or args.cuda_diffusion_cluster or args.cuda_tf32 != "off"):
            p.error("Chebyshev、SoA、cluster 和 TF32 参数需要 --backend cuda")
        args.pressure_halo = args.pressure_halo or 1
        if args.pressure_halo > 12:
            p.error("CPU 后端的 --pressure-halo 范围为 1–12")
        if args.pressure_kernel is None:
            args.pressure_kernel = "numpy" if args.cpu_stages == "pressure" and not args.mg_cycles else "auto"
        if args.pressure_kernel == "numpy" and args.cpu_stages != "pressure":
            p.error("--cpu-stages diffusion/step 需要 C++ 压力内核")
        if args.threads < 1 or args.tile_rows < 1:
            p.error("--threads 和 --tile-rows 必须是正整数")
        if args.cpu_stages != "step" and (args.threads != 1 or args.schedule != "dynamic"):
            p.error("多线程和绑核调度需要 --cpu-stages step")
        if args.cpu_stages != "step" and args.pressure_halo != 1:
            p.error("--pressure-halo 需要 --cpu-stages step")
        if args.pressure_kernel == "numpy" and args.pressure_tol is not None:
            p.error("--pressure-tol 需要 C++ 压力后端")
        if args.mg_cycles and (args.pressure_kernel == "numpy" or args.pressure_halo != 1):
            p.error("--mg-cycles 需要 C++ 压力后端，不能与 --pressure-halo > 1 同用")
        if args.mg_cycles and not 1 <= args.iters <= 60:
            p.error("--mg-cycles 要求 --iters 为 1–60")
        if args.pressure_kernel not in ("numpy", "auto") and not 1 <= args.iters <= 60:
            p.error("C++ 压力后端的 --iters 范围为 1–60")
    if args.pressure_tol is not None and (not np.isfinite(args.pressure_tol) or args.pressure_tol < 0):
        p.error("--pressure-tol 必须是非负有限数")
    if min(args.record_every, args.frame_every, args.sub) < 1:
        p.error("--record-every、--frame-every 和 --sub 必须是正整数")
    if args.steps is not None and args.steps < 1:
        p.error("--steps 必须是正整数")
    if args.steps is not None and args.steady:
        p.error("--steps 和 --steady 不能同时使用")
    return args


def select_backend(args):
    if args.backend == "cuda":
        try:
            if __package__:
                from .cuda_solver import CudaFluid
            else:
                from cuda_solver import CudaFluid
        except ImportError as exc:
            sys.exit(f"无法加载 CUDA 扩展 ({exc})。请按 README 构建后重试。")
        return CudaFluid, {"pressure_halo": args.pressure_halo, "pressure_tile_rows": args.cuda_pressure_tile_rows,
                           "mg_cycles": args.mg_cycles or 0, "diffusion_halo": args.cuda_diffusion_halo,
                           "diffusion_tile_rows": args.cuda_diffusion_tile_rows,
                           "diffusion_chebyshev": args.cuda_diffusion_chebyshev or 0,
                           "pressure_chebyshev_min": args.cuda_pressure_chebyshev_min or 0.,
                           "diffusion_soa": args.cuda_diffusion_soa, "diffusion_cluster": args.cuda_diffusion_cluster,
                           "tf32": args.cuda_tf32}
    if args.pressure_kernel == "numpy":
        return Fluid, {}
    automatic = args.pressure_kernel == "auto"
    if automatic and not 1 <= args.iters <= 60:
        print("C++ 后端支持 1–60 轮，此次使用 NumPy 按 --iters 固定迭代。", file=sys.stderr)
        args.pressure_kernel = "numpy"
        return Fluid, {}
    try:
        from cpu_solver import CpuDiffusionFluid, CpuPressureFluid, CpuStepFluid
    except ImportError as exc:
        if not automatic or args.mg_cycles:
            sys.exit(f"无法加载 CPU 扩展 ({exc})。可构建扩展或使用 --pressure-kernel auto。")
        note = "，按 --iters 固定迭代" if args.pressure_tol is not None else ""
        print(f"CPU 扩展不可用 ({exc})，使用 NumPy{note}。", file=sys.stderr)
        args.pressure_kernel = "numpy"
        return Fluid, {}
    if args.schedule != "dynamic" and sys.platform != "win32":
        if not automatic:
            sys.exit("绑核调度需要 Windows。此平台可使用 --schedule dynamic。")
        print("此平台未提供绑核后端，使用 OpenMP 动态调度。", file=sys.stderr)
        args.schedule = "dynamic"
    if automatic:
        args.pressure_kernel = "rolling"
    solver = {"pressure": CpuPressureFluid, "diffusion": CpuDiffusionFluid, "step": CpuStepFluid}[args.cpu_stages]
    options = {"pressure_kernel": args.pressure_kernel, "pressure_tol": args.pressure_tol}
    if args.mg_cycles:
        options["mg_cycles"] = args.mg_cycles
    if args.cpu_stages == "step":
        options.update(threads=args.threads, tile_rows=args.tile_rows, schedule=args.schedule,
                       pressure_halo=args.pressure_halo)
    return solver, options


def main():
    a = parse_args()
    D = 2.0 * a.size
    nu = a.u * D / a.re
    cx = int(round(a.x_pos * a.nx))
    cy = int(round(a.y_pos * a.ny))
    given = [v for v in (a.stl, a.obj, a.image) if v]
    if len(given) > 1:
        sys.exit("--stl / --obj / --image 只能给一个")
    model = None
    if a.stl or a.obj:
        model = ("mesh", a.stl or a.obj)
        solid = geom.mesh_mask(model[1], a.nx, a.ny, a.size, cx, cy, axis=a.axis)
    elif a.image:
        model = ("image", a.image)
        solid = geom.image_mask(model[1], a.nx, a.ny, a.size, cx, cy, invert=a.invert)
    else:
        solid = make_solid(a.nx, a.ny, a.shape, cx, cy, a.size,
                           a.ratio if a.shape == "ellipse" else 1.0,
                           np.radians(a.angle) if a.shape == "ellipse" else 0.0)
    if not solid.any():
        sys.exit("导入的轮廓没有落在网格里：检查 --size / --x-pos / --y-pos")
    if a.dt * a.u > 1.0:
        print("warning: CFL = u_inf*dt/h = %.2f > 1，半拉格朗日仍稳定但更耗散" % (a.dt * a.u))

    solver_class, pressure_options = select_backend(a)
    f = solver_class(a.nx, a.ny, solid=solid, u_inf=a.u, dt=a.dt, nu=nu,
                     iters=a.iters, vorticity_gain=a.vcg, omega=a.omega, **pressure_options)
    t_period = D / (ST_GUESS * a.u)
    transit_steps = a.nx / (a.u * a.dt)
    settle = max(50, int(round(a.settle_transits * transit_steps)))

    print("grid %dx%d  solid_cells=%d  D=%.1f  Re=%.0f  nu=%.5f  dt=%.2f  iters=%d  omega=%.2f%s"
          % (a.nx, a.ny, int(solid.sum()), D, a.re, nu, a.dt, a.iters, a.omega,
             "  model=%s(%s)" % (os.path.basename(model[1]), a.axis) if model else ""))
    for k in range(settle):
        f.step()
        if k + 1 == settle or (k + 1) % max(1, settle // 6) == 0:
            before, after = f.div_rms
            print("  settling %5d/%d  t=%7.1f  div_rms %.2e -> %.2e"
                  % (k + 1, settle, f.time, before, after), flush=True)

    if a.steps is None:
        ticks = 1 if a.steady else max(8, int(round(a.periods * t_period / (a.dt * a.record_every))))
        total = ticks * a.record_every
        periods = 0.0 if a.steady else a.periods
    else:
        total = a.steps
        # 短录制至少在最后一步采一次轨迹和涡度场。
        a.record_every = min(a.record_every, total)
        a.frame_every = min(a.frame_every, total)
        ticks = total // a.record_every
        periods = total * a.dt / t_period if t_period > 0.0 else 0.0
    probe_x = int(min(a.nx - 2, cx + 4.0 * D))
    probe_dt = a.record_every * a.dt
    make_recorder = getattr(f, 'make_tracer_recorder', None)
    recorder = (make_recorder(a.tracers, ticks + 4, a.record_every, a.frame_every, a.sub, probe_x, cy, a.seed)
                if make_recorder is not None else None)
    if recorder is None:
        tr = TracerSet(f, count=a.tracers, max_points=ticks + 4, fill=True, rng=np.random.default_rng(a.seed))
        frames, probe = [], []
    recording_start = time.perf_counter()
    previous_time, previous_step = recording_start, 0
    progress_every = max(1, (total + 19) // 20)
    recorder_name = "CUDA" if a.backend == "cuda" else ("C++" if recorder is not None else "Python/NumPy")
    print(f"  recording 0/{total}  recorder={recorder_name}", flush=True)
    tick = 0
    for done in range(1, total + 1):
        if recorder is not None:
            f.step_and_move_particles(recorder)
        else:
            f.step()
            hit = done % a.record_every == 0
            if hit:
                tick += 1
                probe.append(float(f.v[cy, probe_x]))
            tr.advance(record=hit, tick=tick - 1)
            if done % a.frame_every == 0:
                frames.append(block_mean(f.vorticity(), a.sub))
        if done == total or done % progress_every == 0:
            now = time.perf_counter()
            ms_per_step = (now - previous_time) * 1000.0 / (done - previous_step)
            captured = recorder.frame_count if recorder is not None else len(frames)
            print(f"  recording {done:5d}/{total}  t={f.time:7.1f}  frames={captured}  "
                  f"{ms_per_step:.2f} ms/step (physics + recording)", flush=True)
            previous_time, previous_step = now, done
    if recorder is not None:
        segs, frames, probe = recorder.finish()
    else:
        segs = tr.flush()
    starts = np.array([s[0] for s in segs], dtype=np.int64)
    pts = [s[1] for s in segs]
    print("recorded %d steps in %.1fs  paths=%d  frames=%d  probe_x=%d"
          % (total, time.perf_counter() - recording_start, len(pts), len(frames), probe_x), flush=True)
    print("  encoding replay frames and particle paths...", flush=True)

    freq = shed_frequency(probe, probe_dt, min_std=0.04 * a.u)
    st = freq * D / a.u

    lens = np.array([p.shape[0] for p in pts], dtype=np.int64) if pts else np.array([0])
    mlen = int(max(1, lens.max()))
    smax = float(max(2.0 * a.u, np.percentile(np.concatenate([p[:, 2] for p in pts]), 99.0))) \
        if pts else 2.0
    paths = np.zeros((len(pts) or 1, mlen, 3), dtype=np.float64)
    for i, p in enumerate(pts):
        paths[i, : p.shape[0], 0] = p[:, 0] / (a.nx - 1)
        paths[i, : p.shape[0], 1] = p[:, 1] / (a.ny - 1)
        paths[i, : p.shape[0], 2] = p[:, 2] / smax
    frames_arr = np.stack(frames) if frames else np.zeros((1, 1, 1))
    wmax = float(np.percentile(np.abs(frames_arr), 99.5)) or 1.0
    fh, fw = int(frames_arr.shape[1]), int(frames_arr.shape[2])

    obs = ({"shape": "model", "kind": model[0], "name": os.path.basename(model[1]),
            "axis": a.axis, "cx": float(cx), "cy": float(cy), "size": float(a.size),
            "mask": geom.encode_mask(solid)}
           if model else
           {"shape": a.shape, "cx": float(cx), "cy": float(cy),
            "size": float(a.size), "ratio": float(a.ratio), "angle": float(a.angle)})
    before, after = f.div_rms
    data = {
        "meta": {
            "nx": a.nx, "ny": a.ny, "dt": a.dt, "u_inf": a.u, "nu": nu, "re": a.re,
            "iters": a.iters, "omega": a.omega, "vcg": a.vcg, "D": D, "cfl": a.u * a.dt,
            "record_every": a.record_every, "frame_every": a.frame_every,
            "ticks": ticks, "steps": total, "periods": periods,
            "steady": bool(a.steady), "strouhal": st, "probe_x": probe_x,
            "div_rms": [before, after],
            "wmax": wmax, "smax": smax, "path_max": mlen,
            "path_ranges": [[0.0, float(a.nx - 1)], [0.0, float(a.ny - 1)], [0.0, smax]],
            "obstacle": obs,
            "frames": {"w": fw, "h": fh, "sub": a.sub},
        },
        "lens": [int(v) for v in lens],
        "t0": [int(v) for v in starts],
        "paths": encode(paths, 0.0, 1.0),
        "frames": encode(frames_arr, -wmax, wmax),
    }
    if a.mg_cycles:
        data["meta"].update(pressure_solver="multigrid", mg_cycles=a.mg_cycles)
    if a.cuda_diffusion_chebyshev is not None:
        data["meta"]["diffusion_chebyshev"] = a.cuda_diffusion_chebyshev
    if a.cuda_pressure_chebyshev_min is not None:
        data["meta"]["pressure_chebyshev_min"] = a.cuda_pressure_chebyshev_min
    if a.cuda_tf32 != "off":
        data["meta"]["cuda_tf32"] = a.cuda_tf32

    web = os.path.join(ROOT, "web")
    dat = os.path.join(ROOT, "data")
    os.makedirs(web, exist_ok=True)
    os.makedirs(dat, exist_ok=True)
    print("  writing web/flow_data.js and data/flow_data.json...", flush=True)
    blob = json.dumps(data, separators=(",", ":"))
    js_path = os.path.join(web, "flow_data.js")
    json_path = os.path.join(dat, "flow_data.json")
    with open(js_path, "w", encoding="utf-8", newline="\n") as out:
        out.write("window.FLOW_DATA = " + blob + ";\n")
    with open(json_path, "w", encoding="utf-8", newline="\n") as out:
        out.write(blob)

    print("wrote web/flow_data.js (%.0f KB), data/flow_data.json (%.0f KB)"
          % (os.path.getsize(js_path) / 1024.0, os.path.getsize(json_path) / 1024.0))
    print("St=%.3f  freq=%.5f  probe_std=%.3f  div_rms before/after=%.2e/%.2e  |u|/u_inf=%.2f"
          % (st, freq, float(np.std(probe)) if probe else 0.0,
             before, after, float(f.speed().max()) / a.u))
    if a.backend == "cuda":
        pressure = (f"pressure=multigrid final_step_cycles={a.mg_cycles}" if a.mg_cycles else
                    f"pressure_halo={a.pressure_halo} final_step_iters={a.iters}")
        print(f"backend=cuda precision=fp32 {pressure} pressure_tile_rows={a.cuda_pressure_tile_rows}")
        print(f"diffusion_halo={a.cuda_diffusion_halo} diffusion_tile_rows={a.cuda_diffusion_tile_rows}")
    elif a.pressure_kernel != "numpy":
        last = f.last_projection
        detail = (f" residual_inf={last.residual_inf:.3g} converged={last.converged}"
                  if last.residual_inf is not None else "")
        solver = f"multigrid/{a.pressure_kernel}" if a.mg_cycles else a.pressure_kernel
        rounds = "cycles" if a.mg_cycles else "iters"
        print(f"cpu_stages={a.cpu_stages} pressure={solver} threads={last.threads} "
              f"final_step_{rounds}={last.iterations}{detail}")
        if a.mg_cycles:
            print(f"final_step_pressure={last.pressure_ms:.3f} ms")
        elif a.cpu_stages == "step":
            halo = a.pressure_halo if a.pressure_tol is None and a.iters > 1 else 1
            print(f"pressure_halo={halo} final_step_jacobi={last.jacobi_ms:.3f} ms")
        if a.schedule != "dynamic":
            profile = f.schedule_profile
            print(f"schedule={a.schedule} workers=" + ",".join(
                f"cpu{w['cpu']}/class{w['efficiency_class']}/{w['rows']}rows/w{w['weight']:.3f}" for w in profile
            ))


if __name__ == "__main__":
    main()
