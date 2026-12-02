import sys

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

flags = ['/O2', '/arch:AVX2', '/fp:precise', '/utf-8', '/openmp'] if sys.platform == 'win32' else [
    '-O3', '-mavx2', '-mfma', '-ffp-contract=off', '-fopenmp',
]

setup(
    name='fluid-pressure-cpu',
    ext_modules=[Pybind11Extension('fluid._pressure_cpu', ['kernels/pressure_cpu.cpp'],
                                  depends=['kernels/velocity_kernels.h', 'kernels/parallel_step.h',
                                           'kernels/pressure_multigrid.h', 'kernels/multigrid_step.h',
                                           'kernels/multigrid_geometry.h',
                                           'kernels/scheduling.h', 'kernels/tracer_recorder.h'],
                                  cxx_std=17, extra_compile_args=flags,
                                  extra_link_args=[] if sys.platform == 'win32' else ['-fopenmp'])],
    cmdclass={'build_ext': build_ext},
)
