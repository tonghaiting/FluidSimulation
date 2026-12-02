import unittest

import numpy as np

from fluid.solver import Fluid, make_solid

try:
    from fluid.cuda_solver import CudaFluid
except ImportError:
    CudaFluid = None

try:
    from fluid.cpu_solver import CpuStepFluid
except ImportError:
    CpuStepFluid = None


@unittest.skipIf(CudaFluid is None, "build the optional CUDA extension first")
class TestCudaMultigrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            CudaFluid(2, 2)
        except RuntimeError as exc:
            optional_gpu_errors = ("no cuda-capable device", "driver version is insufficient",
                                   "driver not initialized", "no kernel image is available")
            if any(reason in str(exc).lower() for reason in optional_gpu_errors):
                raise unittest.SkipTest(str(exc)) from exc
            raise

    @unittest.skipIf(CpuStepFluid is None, "build the optional CPU extension first")
    def test_matches_cpu_on_partial_coarse_tiles(self):
        for nx, ny in ((2, 2), (2, 9), (19, 18), (96, 57)):
            with self.subTest(grid=(nx, ny)):
                solid = make_solid(nx, ny, "circle", nx // 3, ny // 2, min(nx, ny) / 7)
                solid[: ny // 4, -1] = True
                options = dict(solid=solid, dt=.75, nu=.125, iters=13, vorticity_gain=0, mg_cycles=3)
                cpu = CpuStepFluid(nx, ny, **options)
                gpu = CudaFluid(nx, ny, **options)
                cpu.step()
                gpu.step()
                for a, b in zip(gpu.snapshot(), (cpu.u, cpu.v, cpu.p)):
                    np.testing.assert_allclose(a, b, rtol=3e-5, atol=3e-5)

    def test_temporal_tiles_produce_same_result(self):
        nx, ny = 81, 39
        solid = make_solid(nx, ny, "circle", 15, 19, 7)
        saved = None
        for tile in (4, 8, 16, 32):
            gpu = CudaFluid(nx, ny, solid=solid, iters=17, mg_cycles=4, pressure_tile_rows=tile)
            for _ in range(5):
                gpu.step()
            fields = gpu.snapshot()
            if saved is None:
                saved = fields
            for a, b in zip(fields, saved):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(fields[2][:, -1], 0)

    def test_fused_pressure_stages_match_across_partial_tiles(self):
        nx, ny = 2309, 1297
        solid = make_solid(nx, ny, "circle", 419, 651, 113)
        solid[0, 31:35] = solid[15:18, -1] = True
        options = dict(solid=solid, dt=.75, nu=.31, iters=12, vorticity_gain=.08)
        for cycles in (2, 3, 4):
            with self.subTest(cycles=cycles):
                reference = None
                for tile in (8, 16):
                    gpu = CudaFluid(nx, ny, **options, mg_cycles=cycles, pressure_tile_rows=tile)
                    for _ in range(2):
                        gpu.step()
                    fields = gpu.snapshot()
                    if reference is None:
                        reference = fields
                    else:
                        for a, b in zip(fields, reference):
                            np.testing.assert_array_equal(a, b)
                    np.testing.assert_array_equal(fields[2][:, -1], 0)

    def test_diffusion_batches_handle_partial_tiles_and_tail_sweeps(self):
        nx, ny = 97, 37
        solid = make_solid(nx, ny, "circle", 21, 18, 7)
        solid[0, 5] = solid[4, -1] = True
        options = dict(solid=solid, dt=1, nu=1.52, iters=29, mg_cycles=3)
        reference = CudaFluid(nx, ny, **options, diffusion_halo=1)
        for _ in range(4):
            reference.step()
        expected = reference.snapshot()
        for halo, rows in ((3, 8), (5, 16), (6, 32), (8, 24)):
            with self.subTest(halo=halo, rows=rows):
                gpu = CudaFluid(nx, ny, **options, diffusion_halo=halo, diffusion_tile_rows=rows)
                for _ in range(4):
                    gpu.step()
                for actual, field in zip(gpu.snapshot(), expected):
                    np.testing.assert_array_equal(actual, field)

    def test_deep_diffusion_and_soa_match_a_common_state(self):
        nx, ny = 117, 63
        solid = make_solid(nx, ny, "circle", 26, 31, 8)
        options = dict(solid=solid, dt=1, nu=1.52, iters=60, mg_cycles=3)
        reference = CudaFluid(nx, ny, **options)._stepper
        with self.assertRaisesRegex(RuntimeError, "completed step"):
            reference.solver_inputs()
        for _ in range(3):
            reference.step()
        state = reference.snapshot()
        reference.step()
        expected = reference.snapshot()
        for changes in (dict(diffusion_halo=9), dict(diffusion_halo=15, diffusion_soa=True),
                        dict(diffusion_soa=True)):
            with self.subTest(**changes):
                native = CudaFluid(nx, ny, **options, **changes)._stepper
                native.load_state(*state)
                native.step()
                for actual, field in zip(native.snapshot(), expected):
                    np.testing.assert_array_equal(actual, field)
                for actual, field in zip(native.solver_inputs(), reference.solver_inputs()):
                    np.testing.assert_array_equal(actual, field)

    def test_diffusion_matches_solid_dirichlet_reference(self):
        nx, ny = 37, 21
        solid = make_solid(nx, ny, "circle", 13, 9, 4)
        solid[0, 5:9] = solid[-2:, 17:26] = True
        y, x = np.indices((ny, nx))
        velocity = np.stack((0.8 + 0.2 * np.sin(x / 7), 0.1 * np.cos(y / 3)), axis=-1).astype(np.float32)
        velocity[solid] = 0
        pressure = np.zeros((ny, nx), dtype=np.float32)
        options = dict(solid=solid, dt=1., nu=.5, iters=60, mg_cycles=3, vorticity_gain=0.)
        reference = Fluid(nx, ny, solid=solid)
        controls = ({}, dict(diffusion_halo=15, diffusion_soa=True),
                    dict(diffusion_chebyshev=1), dict(tf32="correction"),
                    dict(tf32="all"))
        for changes in controls:
            with self.subTest(**changes):
                try:
                    solver = CudaFluid(nx, ny, **options, **changes)._stepper
                except ValueError as exc:
                    if "tf32" in changes and "compute capability" in str(exc):
                        self.skipTest(str(exc))
                    raise
                solver.load_state(velocity, pressure)
                solver.step()
                advected, diffused, _ = solver.solver_inputs()
                steps = changes.get("diffusion_chebyshev", options["iters"] // 4)
                a = options["dt"] * options["nu"]
                tolerance = 3e-3 if "tf32" in changes else 3e-6
                for axis in range(2):
                    rhs = advected[..., axis].astype(np.float64)
                    current = rhs
                    for _ in range(steps):
                        l, r, t, b = reference._neighbors(current, wall=0.0)
                        current = (rhs + a * (l + r + t + b)) / (1 + 4 * a)
                    current[solid] = 0
                    np.testing.assert_allclose(diffused[..., axis], current, rtol=tolerance, atol=tolerance)

    def test_tensor_advection_maps_each_output_to_its_own_weights(self):
        nx, ny = 17, 11
        options = dict(dt=1, nu=0, iters=17, mg_cycles=3, vorticity_gain=0)
        try:
            tensor = CudaFluid(nx, ny, **options, tf32="all")._stepper
        except ValueError as exc:
            if "compute capability" in str(exc):
                self.skipTest(str(exc))
            raise
        reference = CudaFluid(nx, ny, **options)._stepper
        y, x = np.indices((ny, nx))
        velocity = np.stack((x % 4, y % 4), axis=2).astype(np.float32) * .25
        pressure = np.zeros((ny, nx), dtype=np.float32)
        for native in (reference, tensor):
            native.load_state(velocity, pressure)
            native.step()
        # All input values and interpolation weights in this case are dyadic
        # and exactly representable in TF32.
        np.testing.assert_array_equal(tensor.solver_inputs()[0], reference.solver_inputs()[0])
        self.assertTrue(all(np.isfinite(field).all() for field in tensor.snapshot()))


if __name__ == "__main__":
    unittest.main()
