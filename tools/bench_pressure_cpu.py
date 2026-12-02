import argparse
from pathlib import Path
import statistics
import sys
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fluid.cpu_solver import CpuDiffusionFluid, CpuPressureFluid, CpuStepFluid
from fluid._pressure_cpu import PressureProjector
from fluid.solver import Fluid, make_solid


KERNELS = ('scalar', 'avx2', 'rolling')
STEP_STAGES = ('_advect', '_diffuse', '_confinement', '_apply_bc', '_project')


def prepare(width, height, step_count, *, full_step=False):
    radius = width / 16
    solid = make_solid(width, height, 'circle', round(.18 * width), round(.5 * height), radius)
    options = dict(solid=solid, dt=1, nu=2 * radius / 300, iters=60, vorticity_gain=.08)
    solver_class = CpuStepFluid if full_step else CpuPressureFluid
    fluid = solver_class(width, height, **options, pressure_kernel='avx2')
    snapshots = []
    for _ in range(step_count):
        fluid.step()
    for _ in range(4):
        if not full_step:
            for stage in STEP_STAGES[:-1]:
                getattr(fluid, stage)()
        snapshots.append(tuple(field.copy() for field in (fluid.u, fluid.v, fluid.p)))
        if full_step:
            fluid.step()
        else:
            fluid._project()
    return options, snapshots


def measure(snapshots, project, repeats):
    samples = []
    outcomes = []
    for i in range(-len(snapshots), repeats):
        u, v, p = (field.copy() for field in snapshots[i % len(snapshots)])
        start = perf_counter_ns()
        stats = project(u, v, p)
        elapsed = perf_counter_ns() - start
        if i >= 0:
            samples.append(elapsed)
            outcomes.append(stats)
    return statistics.median(samples) / 1e6, outcomes


def benchmark(width, height, repeats, steps, thresholds):
    options, snapshots = prepare(width, height, steps)
    solid = options['solid']
    native = PressureProjector(solid)
    reference = Fluid(width, height, solid=solid, iters=60)

    def numpy_project(u, v, p):
        reference.u, reference.v, reference.p = u, v, p
        reference._project()

    print(f'\n{width}x{height}, {steps} warmup steps, {repeats} projections per measurement', flush=True)
    fixed = {'numpy': measure(snapshots, numpy_project, repeats)[0]}
    print(f'  numpy fixed60: {fixed["numpy"]:.4f} ms', flush=True)
    for kernel in KERNELS:
        median, _ = measure(snapshots, lambda u, v, p: native.project(u, v, p, kernel=kernel), repeats)
        fixed[kernel] = median
        print(f'  {kernel} fixed60: {median:.4f} ms', flush=True)

    for threshold in thresholds:
        for kernel in KERNELS:
            median, stats = measure(
                snapshots, lambda u, v, p: native.project(u, v, p, tolerance=threshold, kernel=kernel), repeats,
            )
            iterations = [s.iterations for s in stats]
            print(f'  {kernel} tol={threshold:g}: {median:.4f} ms, '
                  f'iters {min(iterations)}..{max(iterations)}, '
                  f'converged {sum(s.converged for s in stats)}/{len(stats)}, '
                  f'residual_inf max={max(s.residual_inf for s in stats):.3g}, '
                  f'div_after median={statistics.median(s.div_after for s in stats):.3g}', flush=True)
    projected = [native.project(*(field.copy() for field in case), kernel='avx2') for case in snapshots]
    print(f'  fixed60 div_after median={statistics.median(s.div_after for s in projected):.3g}', flush=True)


def timed_stage(operation, durations, name):
    def run():
        start = perf_counter_ns()
        operation()
        durations[name] = perf_counter_ns() - start

    return run


def benchmark_full_step(width, height, repeats, steps):
    options, snapshots = prepare(width, height, steps, full_step=True)
    solvers = {
        'numpy': Fluid(width, height, **options),
        'avx2': CpuPressureFluid(width, height, **options, pressure_kernel='avx2'),
        'rolling': CpuPressureFluid(width, height, **options, pressure_kernel='rolling'),
        'diffusion+pressure': CpuDiffusionFluid(width, height, **options, pressure_kernel='rolling'),
        'cpp-scalar': CpuStepFluid(width, height, **options, pressure_kernel='scalar'),
        'cpp-step': CpuStepFluid(width, height, **options, pressure_kernel='rolling'),
    }
    durations = {name: {} for name in solvers}
    samples = {name: [] for name in solvers}
    for name, solver in solvers.items():
        if not isinstance(solver, CpuStepFluid):
            for stage in STEP_STAGES:
                setattr(solver, stage, timed_stage(getattr(solver, stage), durations[name], stage))

    print(f'\n{width}x{height}, fixed60, {steps} setup steps, {repeats} full steps per backend', flush=True)
    backends = list(solvers)
    for i in range(-len(snapshots), repeats):
        snapshot = snapshots[i % len(snapshots)]
        offset = i % len(backends)
        for name in backends[offset:] + backends[:offset]:
            solver = solvers[name]
            solver.u, solver.v, solver.p = (field.copy() for field in snapshot)
            start = perf_counter_ns()
            solver.step()
            total = perf_counter_ns() - start
            if i >= 0:
                samples[name].append({'step': total, **durations[name]})

    reference = solvers['numpy']
    for name, solver in solvers.items():
        if name != 'numpy':
            for field in ('u', 'v', 'p', 'div_rms'):
                np.testing.assert_allclose(getattr(solver, field), getattr(reference, field),
                                           rtol=1e-12, atol=1e-14)
        medians = {key: statistics.median(sample[key] for sample in samples[name]) / 1e6
                   for key in samples[name][0]}
        p95 = np.percentile([sample['step'] for sample in samples[name]], 95) / 1e6
        stages = ', '.join(f'{stage[1:]}={medians[stage]:.3f} ms' for stage in STEP_STAGES if stage in medians)
        suffix = f', {stages}' if stages else ''
        print(f'  {name}: median step={medians["step"]:.3f} ms, p95={p95:.3f} ms{suffix}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Benchmark the C++ projection on identical flow snapshots')
    parser.add_argument('--repeats', type=int, default=32)
    parser.add_argument('--steps', type=int, default=150)
    parser.add_argument('--grid', nargs=2, type=int, action='append', metavar=('NX', 'NY'))
    parser.add_argument('--tol', type=float, action='append')
    parser.add_argument('--full-step', action='store_true', help='time Fluid.step with each pressure backend')
    args = parser.parse_args()
    if args.repeats < 1 or args.steps < 0:
        parser.error('--repeats must be positive and --steps must be nonnegative')
    if args.full_step and args.tol is not None:
        parser.error('--full-step uses exactly 60 pressure iterations')
    for width, height in args.grid or [(224, 132), (448, 264), (896, 528)]:
        if args.full_step:
            benchmark_full_step(width, height, args.repeats, args.steps)
        else:
            benchmark(width, height, args.repeats, args.steps, args.tol or (1e-3, 1e-2))


if __name__ == '__main__':
    main()
