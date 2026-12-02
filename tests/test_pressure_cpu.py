import sys
import unittest
from itertools import product

import numpy as np

from fluid.solver import Fluid, make_solid

try:
    from fluid.cpu_solver import CpuDiffusionFluid, CpuStepFluid
    from fluid._pressure_cpu import FluidStepper, PressureProjector
except ImportError:
    PressureProjector = None


KERNELS = ('scalar', 'avx2', 'rolling')


def poisson_residual(fluid, pressure, rhs):
    left, right, top, bottom = fluid._neighbors(pressure)
    active = ~fluid.solid.copy()
    active[:, -1] = False
    return np.max(np.abs(left + right + top + bottom - 4 * pressure - rhs)[active], initial=0)


@unittest.skipIf(PressureProjector is None, 'build the optional AVX2 extension first')
class TestPressureCpu(unittest.TestCase):
    def make_case(self, width, height, mask, count, omega=1.0):
        rng = np.random.default_rng(width * height)
        fluid = Fluid(width, height, solid=mask, iters=count, omega=omega)
        fluid.u = rng.normal(size=mask.shape)
        fluid.v = rng.normal(size=mask.shape)
        fluid.p = rng.normal(size=mask.shape)
        return fluid

    def test_fixed_matches_numpy_on_boundaries_and_vector_tails(self):
        for width, height in ((2, 2), (3, 9), (7, 4), (19, 13), (32, 17), (224, 132)):
            mask = make_solid(width, height, 'circle', width // 3, height // 2, height / 6)
            mask[-1, -1] = True
            mask[0, 0] = True
            for count, omega in ((1, 1.0), (2, 1.0), (7, .6), (60, 1.0)):
                reference = self.make_case(width, height, mask, count, omega)
                inputs = reference.u.copy(), reference.v.copy(), reference.p.copy()
                reference._project()
                projector = PressureProjector(mask)
                for kernel in KERNELS:
                    with self.subTest(shape=mask.shape, count=count, omega=omega, kernel=kernel):
                        u, v, p = (field.copy() for field in inputs)
                        stats = projector.project(u, v, p, count, None, omega, kernel)
                        self.assertEqual(stats.iterations, count)
                        self.assertIsNone(stats.converged)
                        for actual, expected in zip((u, v, p), (reference.u, reference.v, reference.p)):
                            np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-14)
                        np.testing.assert_allclose((stats.div_before, stats.div_after), reference.div_rms,
                                                   rtol=1e-13, atol=1e-14)

    def test_reported_residual_belongs_to_returned_iterate(self):
        mask = make_solid(35, 17, 'circle', 9, 8, 3)
        original = self.make_case(35, 17, mask, 60)
        u_pad, v_pad = original._pad(original.u), original._pad(original.v)
        rhs = 0.5 * (u_pad[1:-1, 2:] - u_pad[1:-1, :-2]) + 0.5 * (v_pad[2:, 1:-1] - v_pad[:-2, 1:-1])
        projector = PressureProjector(mask)
        for tolerance, must_converge in ((0.5, True), (0.0, False)):
            for kernel in KERNELS:
                with self.subTest(tolerance=tolerance, kernel=kernel):
                    u, v, p = original.u.copy(), original.v.copy(), original.p.copy()
                    stats = projector.project(u, v, p, tolerance=tolerance, kernel=kernel)
                    self.assertEqual(stats.converged, must_converge)
                    self.assertEqual(stats.iterations < 60, must_converge)
                    self.assertAlmostEqual(stats.residual_inf, poisson_residual(original, p, rhs), places=13)
                    reference = self.make_case(35, 17, mask, stats.iterations)
                    reference._project()
                    np.testing.assert_allclose(p, reference.p, rtol=1e-13, atol=1e-14)
                    np.testing.assert_allclose(u, reference.u, rtol=1e-13, atol=1e-14)
                    np.testing.assert_allclose(v, reference.v, rtol=1e-13, atol=1e-14)

    def test_multigrid_solves_the_same_poisson_problem(self):
        width, height = 38, 31
        mask = make_solid(width, height, 'circle', 11, 15, 5)
        mask[3:8, -1] = True
        original = self.make_case(width, height, mask, 60)
        y, x = np.indices(mask.shape)
        original.u = 0.04 * x + 0.02 * np.sin(0.3 * y)
        original.v = 0.05 * np.sin(0.2 * y)
        original.u[mask] = original.v[mask] = 0
        u_pad, v_pad = original._pad(original.u), original._pad(original.v)
        rhs = 0.5 * (u_pad[1:-1, 2:] - u_pad[1:-1, :-2]) + 0.5 * (v_pad[2:, 1:-1] - v_pad[:-2, 1:-1])
        inputs = original.u, original.v, original.p
        baseline = FluidStepper(mask).project(*(field.copy() for field in inputs), tolerance=0)
        u, v, p = (field.copy() for field in inputs)
        stats = FluidStepper(mask, mg_cycles=60).project(u, v, p, tolerance=1e-8)
        self.assertTrue(stats.converged)
        self.assertLess(stats.iterations, 60)
        self.assertLess(stats.residual_inf, baseline.residual_inf)
        self.assertAlmostEqual(stats.residual_inf, poisson_residual(original, p, rhs), places=13)
        np.testing.assert_array_equal(p[:, -1], 0)
        np.testing.assert_array_equal(p[:, :-1][mask[:, :-1]], original.p[:, :-1][mask[:, :-1]])

    def test_multigrid_serial_and_parallel_step_agree(self):
        width, height = 387, 241
        mask = make_solid(width, height, 'circle', 60, 120, 15)
        mask[10:20, -1] = True
        args = dict(solid=mask, iters=9, pressure_tol=0.0, mg_cycles=4, vorticity_gain=0.0)
        serial = CpuStepFluid(width, height, **args)
        threaded = CpuStepFluid(width, height, **args, threads=4, tile_rows=13)
        for _ in range(2):
            serial.step()
            threaded.step()
        self.assertEqual(threaded.last_projection.iterations, 4)
        for name in ('u', 'v', 'p', 'div_rms'):
            np.testing.assert_allclose(getattr(threaded, name), getattr(serial, name), rtol=1e-13, atol=1e-14)

    def test_api_rejects_copies_or_aliasing(self):
        projector = PressureProjector(np.zeros((8, 8), dtype=bool))
        u = np.zeros((8, 8))
        with self.assertRaises(ValueError):
            projector.project(u, u, u.copy())
        with self.assertRaises(TypeError):
            projector.project(u.astype(np.float32), u.copy(), u.copy())
        with self.assertRaises(TypeError):
            projector.project(u.T, u.copy(), u.copy())
        u.flags.writeable = False
        with self.assertRaises(ValueError):
            projector.project(u, u.copy(), u.copy())

    def test_fused_diffusion_parity_mask_and_both_components(self):
        rng = np.random.default_rng(18)
        for width, height in ((2, 2), (19, 13), (34, 20)):
            mask = rng.random((height, width)) < 0.15
            kernels = FluidStepper(mask)
            u, v = (rng.normal(size=mask.shape) for _ in range(2))
            for rounds, nu in ((4, .05), (5, .4), (15, .095), (15, 0.0)):
                fluid = Fluid(width, height, solid=mask, dt=.7, nu=nu, iters=rounds * 4)
                fluid.u, fluid.v = u.copy(), v.copy()
                fluid._diffuse()
                for kernel in KERNELS:
                    with self.subTest(shape=mask.shape, rounds=rounds, nu=nu, kernel=kernel):
                        actual_u, actual_v = u.copy(), v.copy()
                        kernels.diffuse(actual_u, actual_v, .7, nu, rounds, kernel)
                        np.testing.assert_allclose(actual_u, fluid.u, rtol=1e-13, atol=1e-14)
                        np.testing.assert_allclose(actual_v, fluid.v, rtol=1e-13, atol=1e-14)

    def test_native_step_matches_numpy_after_multiple_updates(self):
        rng = np.random.default_rng(79)
        for width, height, nu, gain in ((2, 2, 0.0, .08), (9, 7, .05, 0.0), (35, 21, .05, .08)):
            mask = make_solid(width, height, 'circle', width // 3, height // 2, 2 if width > 2 else 0)
            mask[-1, -1] = True
            state = [rng.normal(scale=.15, size=mask.shape) for _ in range(3)]
            for cls, kernel in ((CpuStepFluid, 'scalar'), (CpuStepFluid, 'avx2'),
                                (CpuStepFluid, 'rolling'), (CpuDiffusionFluid, 'rolling')):
                with self.subTest(shape=mask.shape, nu=nu, gain=gain, kernel=kernel, cls=cls):
                    args = dict(solid=mask, u_inf=1.1, dt=.8, nu=nu, iters=16, vorticity_gain=gain)
                    reference = Fluid(width, height, **args)
                    actual = cls(width, height, **args, pressure_kernel=kernel)
                    for fluid in (reference, actual):
                        fluid.u, fluid.v, fluid.p = (field.copy() for field in state)
                    for i in range(12):
                        if i == 4:
                            reference.solid[0, 0] = actual.solid[0, 0] = True
                        reference.step()
                        actual.step()
                    for name in ('u', 'v', 'p', 'div_rms'):
                        np.testing.assert_allclose(getattr(actual, name), getattr(reference, name),
                                                   rtol=1e-11, atol=1e-12)
                    self.assertEqual(actual.time, reference.time)

    def test_openmp_matches_serial_with_odd_tiles_and_early_exit(self):
        width, height = 37, 25
        mask = make_solid(width, height, 'circle', 11, 12, 4)
        mask[-1, -1] = True
        rng = np.random.default_rng(107)
        state = [rng.normal(scale=.15, size=mask.shape) for _ in range(3)]
        for kernel, rows, count, tolerance, nu, gain in (
            ('avx2', 3, 15, None, .05, .08),
            ('rolling', 8, 20, None, .05, .08),
            ('rolling', 3, 20, 1e3, .0, .0),
            ('avx2', 8, 19, 0.0, .05, .08),
        ):
            with self.subTest(kernel=kernel, rows=rows, count=count, tolerance=tolerance):
                parameters = dict(solid=mask, dt=.8, nu=nu, iters=count, vorticity_gain=gain,
                                  pressure_kernel=kernel, pressure_tol=tolerance)
                serial = CpuStepFluid(width, height, **parameters)
                parallel = CpuStepFluid(width, height, **parameters, threads=4, tile_rows=rows,
                                        pressure_halo=1 if tolerance is None else 8)
                for fluid in (serial, parallel):
                    fluid.u, fluid.v, fluid.p = (field.copy() for field in state)
                for _ in range(4):
                    serial.step()
                    parallel.step()
                    for name in ('u', 'v', 'p', 'div_rms'):
                        np.testing.assert_allclose(getattr(parallel, name), getattr(serial, name),
                                                   rtol=1e-12, atol=1e-14)
                    a, b = parallel.last_projection, serial.last_projection
                    self.assertEqual(a.iterations, b.iterations)
                    self.assertEqual(a.converged, b.converged)
                    if tolerance is not None:
                        self.assertAlmostEqual(a.residual_inf, b.residual_inf, places=12)

    def test_temporal_pressure_preserves_fixed_sweep_results(self):
        rng = np.random.default_rng(431)
        for width, height, count, rows in ((37, 25, 60, 7), (13, 9, 5, 2), (2, 2, 3, 99)):
            mask = rng.random((height, width)) < .12
            mask[0, 0] = mask[-1, -1] = True
            state = [rng.normal(scale=.15, size=mask.shape) for _ in range(3)]
            stepper = FluidStepper(mask)
            for kernel in KERNELS:
                args = dict(dt=.8, u_inf=1., nu=.05, vorticity_gain=.08, max_iterations=count,
                            omega=.85, kernel=kernel, threads=4, tile_rows=rows)
                reference = [field.copy() for field in state]
                stats = stepper.step(*reference, **args)
                for halo in range(2, 13):
                    with self.subTest(shape=mask.shape, kernel=kernel, halo=halo):
                        actual = [field.copy() for field in state]
                        blocked = stepper.step(*actual, **args, pressure_halo=halo)
                        self.assertEqual(blocked.iterations, count)
                        self.assertIsNone(blocked.residual_inf)
                        np.testing.assert_array_equal(actual[2][:, -1], 0.)
                        np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-14)
                        self.assertAlmostEqual(blocked.div_after, stats.div_after, places=12)
            with self.assertRaisesRegex(ValueError, 'pressure_halo'):
                stepper.step(*[field.copy() for field in state], **args, pressure_halo=13)

    def test_openmp_reports_advection_failure_and_reuses_workspace(self):
        fluid = CpuStepFluid(24, 16, threads=4, tile_rows=3)
        fluid.u[5, 5] = np.nan
        with self.assertRaisesRegex(RuntimeError, 'advection'):
            fluid.step()
        fluid.u[5, 5] = 1.0
        fluid.step()
        self.assertTrue(np.isfinite(fluid.u).all())

    def test_native_recording_keeps_frames_and_particles_independent_of_threads(self):
        if not hasattr(FluidStepper, 'step_and_move_particles'):
            self.skipTest('rebuild the extension to enable native recording')
        nx, ny, sub = 37, 19, 4
        solid = make_solid(nx, ny, 'circle', 9, 8, 3)
        outputs = []
        for threads, halo in ((1, 1), (4, 4)):
            f = CpuStepFluid(nx, ny, solid=solid, pressure_kernel='avx2', threads=threads,
                             tile_rows=3, dt=.75, iters=12, pressure_halo=halo)
            recorder = f.make_tracer_recorder(20, 6, 2, 3, sub, 21, 8, 17)
            expected_frames, expected_probe = [], []
            for step in range(1, 25):
                f.step_and_move_particles(recorder)
                if step % 3 == 0:
                    hy, hx = ny // sub, nx // sub
                    expected_frames.append(f.vorticity()[:hy * sub, :hx * sub]
                                           .reshape(hy, sub, hx, sub).mean(axis=(1, 3)))
                if step % 2 == 0:
                    expected_probe.append(f.v[8, 21])
            segments, frames, probe = recorder.finish()
            self.assertEqual(recorder.frame_count, 8)
            self.assertGreater(len(segments), 0)
            np.testing.assert_allclose(frames, expected_frames, rtol=2e-14, atol=2e-15)
            np.testing.assert_array_equal(probe, expected_probe)
            outputs.append(segments)
        self.assertEqual([t for t, _ in outputs[0]], [t for t, _ in outputs[1]])
        for (_, reference), (_, parallel) in zip(*outputs):
            np.testing.assert_allclose(reference, parallel, rtol=1e-13, atol=1e-14)

    @unittest.skipUnless(sys.platform == 'win32', 'the affinity backend is Windows-specific')
    def test_pinned_schedules_match_dynamic_after_calibration(self):
        width, height = 38, 25
        mask = make_solid(width, height, 'circle', 11, 12, 4)
        rng = np.random.default_rng(41)
        state = [rng.normal(scale=.15, size=mask.shape) for _ in range(3)]
        modes = ('pinned-dynamic', 'static', 'weighted')
        for mode, tolerance in product(modes, (None, .2)):
            with self.subTest(mode=mode, tolerance=tolerance):
                options = dict(solid=mask, iters=17, threads=4, tile_rows=3, pressure_tol=tolerance)
                reference = CpuStepFluid(width, height, **options)
                actual = CpuStepFluid(width, height, **options, schedule=mode, pressure_halo=6)
                for fluid in (reference, actual):
                    fluid.u, fluid.v, fluid.p = (field.copy() for field in state)
                for _ in range(4):
                    reference.step()
                    actual.step()
                for name in ('u', 'v', 'p', 'div_rms'):
                    np.testing.assert_allclose(getattr(actual, name), getattr(reference, name),
                                               rtol=1e-12, atol=1e-14)
                self.assertEqual(actual.last_projection.iterations, reference.last_projection.iterations)
                profile = actual.schedule_profile
                self.assertEqual(len({entry['cpu'] for entry in profile}), actual.last_projection.threads)
                if mode != 'pinned-dynamic':
                    self.assertEqual(sum(entry['rows'] for entry in profile), height)
                if mode == 'weighted':
                    self.assertTrue(all(entry['equal_ms'] > 0 and entry['weight'] > 0 for entry in profile))


if __name__ == '__main__':
    unittest.main()
