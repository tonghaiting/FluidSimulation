"""FP32 CUDA solver. Physical steps enqueue work and keep the state on the GPU."""

import numpy as np

if __package__:
    from ._fluid_cuda import CudaStepper
    from .solver import TracerSet
else:
    from _fluid_cuda import CudaStepper
    from solver import TracerSet


class CudaFluid:
    def __init__(self, nx, ny, solid=None, u_inf=1.0, dt=0.5, nu=0.05,
                 iters=30, vorticity_gain=1.0, omega=1.0, pressure_halo=3, pressure_tile_rows=8,
                 mg_cycles=0, diffusion_halo=5, diffusion_tile_rows=24, diffusion_chebyshev=0,
                 pressure_chebyshev_min=0., diffusion_soa=False, diffusion_cluster=False, tf32='off'):
        self._nx, self._ny = int(nx), int(ny)
        self._u_inf, self._dt = float(u_inf), float(dt)
        self.time = 0.0
        shape = (self.ny, self.nx)
        self._solid = (np.zeros(shape, dtype=bool) if solid is None
                       else np.array(solid, dtype=bool, order='C', copy=True))
        if self.solid.shape != shape:
            raise ValueError('solid dimensions must match the simulation grid')
        self.solid.flags.writeable = False
        self._stepper = CudaStepper(self.solid, self.dt, self.u_inf, nu, vorticity_gain, iters, omega,
                                    pressure_halo, pressure_tile_rows, mg_cycles,
                                    diffusion_halo, diffusion_tile_rows, diffusion_chebyshev,
                                    pressure_chebyshev_min, diffusion_soa, diffusion_cluster, tf32)

    @property
    def nx(self):
        return self._nx

    @property
    def ny(self):
        return self._ny

    @property
    def u_inf(self):
        return self._u_inf

    @property
    def dt(self):
        return self._dt

    @property
    def solid(self):
        return self._solid

    def step(self):
        self._stepper.step()
        self.time += self.dt

    def synchronize(self):
        self._stepper.synchronize()

    def snapshot(self):
        """Synchronize and return host copies of u, v and p."""
        velocity, pressure = self._stepper.snapshot()
        return velocity[..., 0], velocity[..., 1], pressure

    @property
    def div_rms(self):
        return self._stepper.divergence()

    def speed(self):
        u, v, _ = self.snapshot()
        return np.hypot(u, v)

    def make_tracer_recorder(self, count, max_points, record_every, frame_every, sub, probe_x, probe_y, seed):
        return _CudaTracerRecorder(self, count, max_points, record_every, frame_every,
                                   sub, probe_x, probe_y, seed)

    def step_and_move_particles(self, recorder):
        if recorder.f is not self:
            raise ValueError('recorder belongs to a different solver')
        self.step()
        recorder.record_step()


class _CudaTracerRecorder(TracerSet):
    def __init__(self, fluid, count, max_points, record_every, frame_every, sub, probe_x, probe_y, seed):
        if count < 0 or min(max_points, record_every, frame_every, sub) < 1:
            raise ValueError('invalid CUDA tracer count or recording cadence')
        if not (0 <= probe_x < fluid.nx and 0 <= probe_y < fluid.ny):
            raise ValueError('CUDA probe is outside the grid')
        super().__init__(fluid, count, max_points, rng=np.random.default_rng(seed))
        self._points = np.empty((self.count, 2), dtype=np.float32)
        self._step = 0
        self._record_every = record_every
        self._frame_every = frame_every
        self._sub = sub
        self._probe_xy = probe_x, probe_y
        self._frames = []
        self._probe = []

    def _midpoint_velocity(self):
        self._points[:, 0] = self.x
        self._points[:, 1] = self.y
        xy = self.f._stepper.midpoint_velocities(self._points)
        return xy[:, 0], xy[:, 1]

    def record_step(self):
        self._step += 1
        hit = self._step % self._record_every == 0
        if hit:
            self._probe.append(self.f._stepper.probe(*self._probe_xy))
        self.advance(record=hit, tick=len(self._probe) - 1)
        if self._step % self._frame_every == 0:
            self._frames.append(self.f._stepper.vorticity_frame(self._sub))

    @property
    def frame_count(self):
        return len(self._frames)

    def finish(self):
        return self.flush(), self._frames, self._probe
