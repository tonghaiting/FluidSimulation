#include "cuda_stepper.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <limits>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace {
using Mask = py::array_t<bool, py::array::c_style>;
using Points = py::array_t<float, py::array::c_style>;

std::unique_ptr<CudaStepper> make_stepper(const Mask& mask, float dt, float u_inf, float nu,
                                          float gain, int iterations, float omega, int pressure_halo,
                                          int pressure_tile_rows, int mg_cycles, int diffusion_halo,
                                          int diffusion_tile_rows, int diffusion_chebyshev,
                                          float pressure_chebyshev_min, bool diffusion_soa, bool diffusion_cluster,
                                          const std::string& tf32) {
    constexpr auto limit = std::numeric_limits<int>::max();
    if (mask.ndim() != 2 || mask.shape(0) < 2 || mask.shape(1) < 2 ||
        mask.shape(0) > limit || mask.shape(1) > limit) {
        throw py::value_error("solid must be a 2D grid with dimensions >= 2");
    }
    CudaTensorMode tensor;
    if (tf32 == "off") tensor = CudaTensorMode::off;
    else if (tf32 == "coarse") tensor = CudaTensorMode::coarse;
    else if (tf32 == "correction") tensor = CudaTensorMode::correction;
    else if (tf32 == "all") tensor = CudaTensorMode::all;
    else throw py::value_error("tf32 must be off, coarse, correction or all");
    return std::make_unique<CudaStepper>(int(mask.shape(1)), int(mask.shape(0)), mask.data(),
                                          dt, u_inf, nu, gain, iterations, omega, pressure_halo, pressure_tile_rows,
                                          mg_cycles, diffusion_halo, diffusion_tile_rows,
                                          CudaStencilOptions{diffusion_chebyshev, pressure_chebyshev_min,
                                                             diffusion_soa, diffusion_cluster, tensor});
}
}  // namespace

PYBIND11_MODULE(_fluid_cuda, m) {
    m.doc() = "Device-resident FP32 fluid solver with a CUDA Graph per physical step";
    py::class_<CudaStepper>(m, "CudaStepper")
        .def(py::init(&make_stepper), py::arg("solid"), py::arg("dt"), py::arg("u_inf"), py::arg("nu"),
             py::arg("gain"), py::arg("iterations"), py::arg("omega"), py::arg("pressure_halo") = 3,
             py::arg("pressure_tile_rows") = 8, py::arg("mg_cycles") = 0,
             py::arg("diffusion_halo") = 5, py::arg("diffusion_tile_rows") = 24,
             py::arg("diffusion_chebyshev") = 0, py::arg("pressure_chebyshev_min") = 0.0f,
             py::arg("diffusion_soa") = false, py::arg("diffusion_cluster") = false,
             py::arg("tf32") = "off")
        .def("step", &CudaStepper::step, "Enqueue one physical step on this solver's CUDA stream.")
        .def("synchronize", &CudaStepper::synchronize)
        .def("snapshot", [](const CudaStepper& s) {
            py::array_t<float> v({s.height(), s.width(), 2});
            py::array_t<float> p({s.height(), s.width()});
            s.snapshot(v.mutable_data(), p.mutable_data());
            return py::make_tuple(v, p);
        })
        .def("load_state", [](CudaStepper& s, const Points& v, const Points& p) {
            if (v.ndim() != 3 || v.shape(0) != s.height() || v.shape(1) != s.width() || v.shape(2) != 2 ||
                p.ndim() != 2 || p.shape(0) != s.height() || p.shape(1) != s.width()) {
                throw py::value_error("state must match the solver grid");
            }
            s.load_state(v.data(), p.data());
        }, py::arg("velocity").noconvert(), py::arg("pressure").noconvert())
        .def("solver_inputs", [](const CudaStepper& s) {
            py::array_t<float> advected({s.height(), s.width(), 2});
            py::array_t<float> diffused({s.height(), s.width(), 2});
            py::array_t<float> rhs({s.height(), s.width()});
            s.solver_inputs(advected.mutable_data(), diffused.mutable_data(), rhs.mutable_data());
            return py::make_tuple(advected, diffused, rhs);
        })
        .def("divergence", &CudaStepper::divergence)
        .def("midpoint_velocities", [](CudaStepper& s, const Points& points) {
            if (points.ndim() != 2 || points.shape(1) != 2 ||
                points.shape(0) > std::numeric_limits<int>::max() - 256) {
                throw py::value_error("particle coordinates must have shape (count, 2)");
            }
            const auto count = points.shape(0);
            py::array_t<float> result({count, py::ssize_t{2}});
            s.midpoint_velocities(points.data(), result.mutable_data(), int(count));
            return result;
        })
        .def("vorticity_frame", [](CudaStepper& s, int sub) {
            if (sub < 1) throw py::value_error("sub must be positive");
            if (sub > s.width() || sub > s.height()) sub = 1;
            py::array_t<float> result({s.height() / sub, s.width() / sub});
            s.vorticity_frame(result.mutable_data(), sub);
            return result;
        })
        .def("probe", &CudaStepper::probe);
}
