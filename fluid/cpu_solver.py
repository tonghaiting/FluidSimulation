import numpy as np

# Check the NumPy-detected CPU/OS features before loading an AVX2/FMA binary.
from numpy._core import _multiarray_umath

if not all(getattr(_multiarray_umath, '__cpu_features__', {}).get(f, False) for f in ('AVX2', 'FMA3')):
    raise ImportError('CPU 或操作系统未提供 AVX2 / FMA')

if __package__:
    from . import _pressure_cpu
    from .solver import Fluid
else:
    import _pressure_cpu
    from solver import Fluid

FluidStepper = _pressure_cpu.FluidStepper


class CpuPressureFluid(Fluid):
    def __init__(self, *args, pressure_kernel='rolling', pressure_tol=None, mg_cycles=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.pressure_kernel = pressure_kernel
        self.pressure_tol = pressure_tol
        self._mg_cycles = mg_cycles
        self._kernel_mask = np.ascontiguousarray(self.solid, dtype=bool).copy()
        self._kernels = self._make_kernels()

    def _make_kernels(self):
        if self._mg_cycles:
            return FluidStepper(self._kernel_mask, self._mg_cycles)
        return FluidStepper(self._kernel_mask)

    def _sync_workspace(self):
        if not np.array_equal(self.solid, self._kernel_mask):
            self._kernel_mask = np.ascontiguousarray(self.solid, dtype=bool).copy()
            self._kernels = self._make_kernels()

    def _project(self):
        self._sync_workspace()
        self.last_projection = self._kernels.project(
            self.u, self.v, self.p, self.iters, self.pressure_tol, self.omega, self.pressure_kernel,
        )
        self.div_rms = self.last_projection.div_before, self.last_projection.div_after


class CpuDiffusionFluid(CpuPressureFluid):
    def _diffuse(self):
        self._sync_workspace()
        self._kernels.diffuse(
            self.u, self.v, self.dt, self.nu, max(4, self.iters // 4), self.pressure_kernel,
        )


class CpuStepFluid(CpuPressureFluid):
    def __init__(self, *args, threads=1, tile_rows=8, schedule='dynamic', pressure_halo=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.threads = threads
        self.tile_rows = tile_rows
        self.schedule = schedule
        self.pressure_halo = pressure_halo

    @property
    def schedule_profile(self):
        return self._kernels.schedule_profile

    def step(self):
        self._sync_workspace()
        self.last_projection = self._kernels.step(
            self.u, self.v, self.p, self.dt, self.u_inf, self.nu, self.eps,
            self.iters, self.pressure_tol, self.omega, self.pressure_kernel, self.threads, self.tile_rows,
            self.schedule, self.pressure_halo,
        )
        self.div_rms = self.last_projection.div_before, self.last_projection.div_after
        self.time += self.dt

    def make_tracer_recorder(self, count, max_points, record_every, frame_every, sub, probe_x, probe_y, seed):
        if not hasattr(self._kernels, 'step_and_move_particles'):
            return None
        self._sync_workspace()
        return _pressure_cpu.TracerRecorder(self._kernel_mask, self.dt, self.u_inf, count, max_points,
                                            record_every, frame_every, sub, probe_x, probe_y, seed)

    def step_and_move_particles(self, recorder):
        self.last_projection = self._kernels.step_and_move_particles(
            self.u, self.v, self.p, recorder, self.dt, self.u_inf, self.nu, self.eps,
            self.iters, self.pressure_tol, self.omega, self.pressure_kernel, self.threads, self.tile_rows,
            self.schedule, self.pressure_halo,
        )
        self.div_rms = self.last_projection.div_before, self.last_projection.div_after
        self.time += self.dt
