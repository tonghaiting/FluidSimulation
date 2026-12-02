import unittest

import numpy as np

try:
    from fluid.cuda_solver import CudaFluid
except ImportError:
    CudaFluid = None


@unittest.skipIf(CudaFluid is None, "build the optional CUDA extension first")
class TestCudaDiffusion(unittest.TestCase):
    def test_solid_channel_walls_slow_down_the_flow(self):
        nx, ny = 120, 24
        solid = np.zeros((ny, nx), dtype=bool)
        solid[:2, :] = solid[-2:, :] = True
        try:
            fluid = CudaFluid(nx, ny, solid=solid, dt=1.0, nu=0.5, iters=40, vorticity_gain=0.0)
        except RuntimeError as exc:
            optional_gpu_errors = ("no cuda-capable device", "driver version is insufficient",
                                   "driver not initialized", "no kernel image is available")
            if any(reason in str(exc).lower() for reason in optional_gpu_errors):
                self.skipTest(str(exc))
            raise
        for _ in range(400):
            fluid.step()
        u, _, _ = fluid.snapshot()
        profile = u[2:-2, 90]
        self.assertGreater(profile[profile.size // 2], 1.25)
        self.assertLess(profile[0], 0.5)
