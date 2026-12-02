#pragma once

#include <cstdint>
#include <memory>
#include <utility>

enum class CudaTensorMode { off, coarse, correction, all };

struct CudaStencilOptions {
    int diffusion_chebyshev = 0;
    float pressure_chebyshev_min = 0.0f;
    bool diffusion_soa = false;
    bool diffusion_cluster = false;
    CudaTensorMode tensor = CudaTensorMode::off;
};

class CudaStepper {
public:
    CudaStepper(int nx, int ny, const bool* solid, float dt, float u_inf, float nu,
                float gain, int iterations, float omega, int pressure_halo, int pressure_tile_rows,
                int mg_cycles = 0, int diffusion_halo = 5, int diffusion_tile_rows = 24,
                CudaStencilOptions stencil = {});
    ~CudaStepper();

    int width() const;
    int height() const;
    void step();
    void synchronize() const;
    void snapshot(float* velocity, float* pressure) const;
    void load_state(const float* velocity, const float* pressure);
    void solver_inputs(float* advected, float* diffused, float* pressure_rhs) const;
    std::pair<float, float> divergence() const;
    void midpoint_velocities(const float* points, float* velocities, int count);
    void vorticity_frame(float* frame, int sub);
    float probe(int x, int y) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
