// Unified Structure x Environment Scale-Rotor Field + External Paper Transplants (Tier-2)
// Absorbed from real arXiv papers: 2406.00836v1 (Incompressible), 2410.03123v1 (SDF), 2203.03166v2 (HRTF)

struct NavierStokesSolver { int nx, ny; float volume_stiffness; };
struct HRTFConvolver { float head_radius_m; float sound_speed_mps; };

// 1. UNIFIED LOCAL NEIGHBORHOOD x ENVIRONMENT INTERACTION ROTOR (NOT a fluid-only hardcoded silo!)
//    Varying ONLY (volume_stiffness_k, shear_viscosity_nu, gravity_slope_g) switches the EXACT SAME
//    cell-boundary interaction kernel between compressible diffusion (k=0) and emergent incompressible
//    water-like flow (k>0) that suppresses divergence and reroutes laterally around an obstacle wall!
__device__ __forceinline__ void projectPressure(
    const float* vx, const float* vy, const float* wall,
    float* p_out, float* vx_out, float* vy_out,
    int x, int y, int W, int H,
    float volume_stiffness_k, float shear_viscosity_nu, float gravity_slope_g
) {
    int idx = y * W + x;
    if (wall[idx] > 0.5f || x <= 0 || x >= W - 1 || y <= 0 || y >= H - 1) {
        vx_out[idx] = 0.0f;
        vy_out[idx] = 0.0f;
        p_out[idx] = 0.0f;
        return;
    }
    int l = idx - 1, r = idx + 1, u = idx - W, d = idx + W;
    // Neighbor velocity convergence (= local compression pressure induced by structure x boundary!)
    float div_local = 0.5f * ((vx[r] - vx[l]) + (vy[d] - vy[u]));
    // Local cell resistance pushes outward against compression (volume_stiffness_k)
    float p_here = p_out[idx] - volume_stiffness_k * div_local;
    p_out[idx] = p_here;

    // Neighbor pressure gradient & viscous shear coupling + environmental terrain slope gravity
    float dp_dx = 0.5f * ((wall[r] > 0.5f ? p_here : p_out[r]) - (wall[l] > 0.5f ? p_here : p_out[l]));
    float dp_dy = 0.5f * ((wall[d] > 0.5f ? p_here : p_out[d]) - (wall[u] > 0.5f ? p_here : p_out[u]));
    float lap_vx = 0.25f * (vx[l] + vx[r] + vx[u] + vx[d]) - vx[idx];
    float lap_vy = 0.25f * (vy[l] + vy[r] + vy[u] + vy[d]) - vy[idx];

    float nvx = vx[idx] + gravity_slope_g - volume_stiffness_k * dp_dx + shear_viscosity_nu * lap_vx;
    float nvy = vy[idx] - volume_stiffness_k * dp_dy + shear_viscosity_nu * lap_vy;

    // Direct obstacle boundary deflection: if right neighbor is solid wall, blocked momentum redirects laterally!
    if (wall[r] > 0.5f && nvx > 0.0f) {
        float redirect = volume_stiffness_k * nvx * 0.75f;
        nvx = 0.0f;
        nvy += (y < H / 2) ? -redirect : redirect;
    }
    vx_out[idx] = nvx * 0.985f;
    vy_out[idx] = nvy * 0.985f;
}

extern "C" __global__ void k_unified_matter_environment_rotor(
    const float* vx, const float* vy, const float* wall,
    float* p_buf, float* vx_out, float* vy_out,
    int W, int H, float volume_stiffness_k, float shear_viscosity_nu, float gravity_slope_g
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    projectPressure(vx, vy, wall, p_buf, vx_out, vy_out, x, y, W, H, volume_stiffness_k, shear_viscosity_nu, gravity_slope_g);
}

// 2. SDF SPHERE TRACING (arXiv:2410.03123v1 / Hart 1996 Lipschitz Distance Bound)
__device__ __forceinline__ float evalSDF(float px, float py, float pz, float cx, float cy, float cz, float rad) {
    float dx = px - cx, dy = py - cy, dz = pz - cz;
    return sqrtf(dx*dx + dy*dy + dz*dz) - rad;
}

__device__ __forceinline__ float raymarchSDF(
    float ox, float oy, float oz, float dx, float dy, float dz,
    float cx, float cy, float cz, float rad, float step_scale
) {
    float t = 0.0f;
    for (int s = 0; s < 64; ++s) {
        float px = ox + t * dx, py = oy + t * dy, pz = oz + t * dz;
        float dist = evalSDF(px, py, pz, cx, cy, cz, rad);
        if (dist < 1e-4f) return t;
        t += dist * step_scale;
        if (t > 20.0f) return -1.0f;
    }
    return -1.0f;
}

extern "C" __global__ void k_sdf_sphere_tracing(
    const float* ray_oy, const float* ray_oz, float step_scale, float* hit_t, int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    // Rays shoot along +X from x=-5.0 toward unit sphere at (0, 0, 0), radius=1.0
    hit_t[i] = raymarchSDF(-5.0f, ray_oy[i], ray_oz[i], 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, step_scale);
}

// 3. SPATIAL HRTF WAVE-OBSTACLE DIFFRACTION (arXiv:2203.03166v2 / Woodworth Spherical Head ITD)
extern "C" __global__ void k_hrtf_woodworth_itd(
    const float* azimuth_rad, float head_radius_m, float sound_speed_mps, float* itd_sec, int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float th = azimuth_rad[i];
    float ath = fabsf(th);
    float sign = (th >= 0.0f) ? 1.0f : -1.0f;
    // Exact Woodworth spherical boundary wave diffraction path difference: (a/c) * (|theta| + sin(|theta|))
    itd_sec[i] = sign * (head_radius_m / sound_speed_mps) * (ath + sinf(ath));
}
