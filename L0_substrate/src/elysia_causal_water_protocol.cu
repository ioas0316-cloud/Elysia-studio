__device__ __forceinline__ float clamp01(float x) {
    return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
}

__device__ __forceinline__ float bilerp(const float* f, float x, float y, int W, int H) {
    if (x < 0.5f) x = 0.5f;
    if (x > (float)W - 1.5f) x = (float)W - 1.5f;
    if (y < 0.5f) y = 0.5f;
    if (y > (float)H - 1.5f) y = (float)H - 1.5f;
    int x0 = (int)floorf(x), y0 = (int)floorf(y);
    float tx = x - (float)x0, ty = y - (float)y0;
    float c00 = f[y0 * W + x0],       c10 = f[y0 * W + (x0 + 1)];
    float c01 = f[(y0 + 1) * W + x0], c11 = f[(y0 + 1) * W + (x0 + 1)];
    return (c00 * (1.0f - tx) + c10 * tx) * (1.0f - ty) + (c01 * (1.0f - tx) + c11 * tx) * ty;
}

extern "C" __global__ void k_water_advect_and_force(
    const float* u_in, const float* v_in, const float* foam_in, const unsigned char* obs,
    float* u_out, float* v_out, float* foam_out,
    int W, int H, float dt, float inflow_v, int step_idx
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int idx = y * W + x;
    if (obs[idx]) {
        u_out[idx] = 0.0f; v_out[idx] = 0.0f; foam_out[idx] = 0.0f;
        return;
    }
    if (y <= 2) {
        // Gentle downhill river inflow with slight natural cross-stream perturbation (triggers authentic Karman vortex shedding!)
        u_out[idx] = 0.14f * sinf((float)x * 0.09f + (float)step_idx * 0.12f);
        v_out[idx] = inflow_v;
        foam_out[idx] = 0.0f;
        return;
    }
    float px = (float)x - u_in[idx] * dt;
    float py = (float)y - v_in[idx] * dt;
    float un = bilerp(u_in, px, py, W, H);
    float vn = bilerp(v_in, px, py, W, H) + 0.035f * dt; // downhill gravity component
    float fn = bilerp(foam_in, px, py, W, H) * 0.965f;  // foam advection & bubble decay downstream

    // Compute local curl & shear for vorticity confinement + shear-threshold aeration foam!
    int xm = x > 0 ? x - 1 : 0, xp = x < W - 1 ? x + 1 : W - 1;
    int ym = y > 0 ? y - 1 : 0, yp = y < H - 1 ? y + 1 : H - 1;
    float du_dx = 0.5f * (u_in[y * W + xp] - u_in[y * W + xm]);
    float du_dy = 0.5f * (u_in[yp * W + x] - u_in[ym * W + x]);
    float dv_dx = 0.5f * (v_in[y * W + xp] - v_in[y * W + xm]);
    float dv_dy = 0.5f * (v_in[yp * W + x] - v_in[ym * W + x]);
    float curl = dv_dx - du_dy;
    float shear = sqrtf((du_dx - dv_dy)*(du_dx - dv_dy) + (du_dy + dv_dx)*(du_dy + dv_dx));

    // Vorticity confinement: preserve rotational wake eddies behind rocks instead of dissipating them!
    float c_xp = fabsf((v_in[y * W + (xp < W-1 ? xp+1 : xp)] - v_in[y * W + x]) - (u_in[yp * W + xp] - u_in[ym * W + xp]));
    float c_xm = fabsf((v_in[y * W + x] - v_in[y * W + (xm > 0 ? xm-1 : xm)]) - (u_in[yp * W + xm] - u_in[ym * W + xm]));
    float c_yp = fabsf((v_in[yp * W + xp] - v_in[yp * W + xm]) - (u_in[(yp < H-1 ? yp+1 : yp) * W + x] - u_in[y * W + x]));
    float c_ym = fabsf((v_in[ym * W + xp] - v_in[ym * W + xm]) - (u_in[y * W + x] - u_in[(ym > 0 ? ym-1 : ym) * W + x]));
    float gx = c_xp - c_xm, gy = c_yp - c_ym;
    float glen = sqrtf(gx*gx + gy*gy) + 1e-4f;
    float nx = gx / glen, ny = gy / glen;
    float eps_vort = 0.34f;
    un += eps_vort * (ny * curl) * dt;
    vn += eps_vort * (-nx * curl) * dt;

    // Physical aeration foam: ONLY generated where shear + boundary collision exceeds critical threshold!
    int near_rock = (obs[y * W + xm] || obs[y * W + xp] || obs[ym * W + x] || obs[yp * W + x]) ? 1 : 0;
    float energy = shear + fabsf(curl) * 0.75f + (near_rock ? 0.32f : 0.0f);
    if (energy > 0.36f) {
        fn = clamp01(fn + (energy - 0.36f) * 0.55f);
    }
    u_out[idx] = un;
    v_out[idx] = vn;
    foam_out[idx] = fn;
}

extern "C" __global__ void k_water_divergence(
    const float* u, const float* v, const unsigned char* obs, float* div, int W, int H
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int idx = y * W + x;
    if (obs[idx] || x == 0 || x == W - 1 || y == 0 || y == H - 1) {
        div[idx] = 0.0f;
        return;
    }
    float uR = obs[y * W + (x + 1)] ? 0.0f : u[y * W + (x + 1)];
    float uL = obs[y * W + (x - 1)] ? 0.0f : u[y * W + (x - 1)];
    float vD = obs[(y + 1) * W + x] ? 0.0f : v[(y + 1) * W + x];
    float vU = obs[(y - 1) * W + x] ? 0.0f : v[(y - 1) * W + x];
    div[idx] = 0.5f * ((uR - uL) + (vD - vU));
}

extern "C" __global__ void k_water_pressure_jacobi(
    const float* p_in, const float* div, const unsigned char* obs, float* p_out, int W, int H
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int idx = y * W + x;
    if (obs[idx] || x == 0 || x == W - 1 || y == 0 || y == H - 1) {
        p_out[idx] = 0.0f;
        return;
    }
    float pc = p_in[idx];
    float pL = obs[y * W + (x - 1)] ? pc : p_in[y * W + (x - 1)];
    float pR = obs[y * W + (x + 1)] ? pc : p_in[y * W + (x + 1)];
    float pU = obs[(y - 1) * W + x] ? pc : p_in[(y - 1) * W + x];
    float pD = obs[(y + 1) * W + x] ? pc : p_in[(y + 1) * W + x];
    p_out[idx] = 0.25f * (pL + pR + pU + pD - div[idx]);
}

extern "C" __global__ void k_water_project_velocity(
    float* u, float* v, const float* p, const unsigned char* obs, int W, int H
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int idx = y * W + x;
    if (obs[idx] || x == 0 || x == W - 1 || y == 0 || y == H - 1) {
        if (obs[idx]) { u[idx] = 0.0f; v[idx] = 0.0f; }
        return;
    }
    float pc = p[idx];
    float pL = obs[y * W + (x - 1)] ? pc : p[y * W + (x - 1)];
    float pR = obs[y * W + (x + 1)] ? pc : p[y * W + (x + 1)];
    float pU = obs[(y - 1) * W + x] ? pc : p[(y - 1) * W + x];
    float pD = obs[(y + 1) * W + x] ? pc : p[(y + 1) * W + x];
    u[idx] -= 0.5f * (pR - pL);
    v[idx] -= 0.5f * (pD - pU);
}

extern "C" __global__ void k_water_fresnel_render(
    const float* u, const float* v, const float* p, const float* foam, const unsigned char* obs,
    unsigned char* out_rgb, int W, int H, int use_physical_causal
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int idx = y * W + x;
    int o3 = idx * 3;
    float fy = (float)y / (float)H; // 0=far grazing horizon, 1=steep near foreground

    if (use_physical_causal == 0) {
        // v1 BROKEN WATER: flat uniform blue ignoring rocks, flat random noise foam, zero Fresnel angle shift!
        float n = sinf((float)x * 12.9898f + (float)y * 78.233f) * 43758.5453f;
        float rnd = n - floorf(n);
        float fake_foam = rnd > 0.92f ? 0.65f : 0.0f;
        float cr = clamp01(0.14f + fake_foam);
        float cg = clamp01(0.42f + fake_foam);
        float cb = clamp01(0.72f + fake_foam * 0.5f);
        if (obs[idx]) {
            // Even on rock, v1 draws water bleeding faintly over a flat grey blob
            cr = 0.34f; cg = 0.42f; cb = 0.50f;
        }
        out_rgb[o3]   = (unsigned char)(cr * 255.0f);
        out_rgb[o3+1] = (unsigned char)(cg * 255.0f);
        out_rgb[o3+2] = (unsigned char)(cb * 255.0f);
        return;
    }

    if (obs[idx]) {
        // Real mossy wet river boulder shaded by sunlit top & wet base!
        int xm = x > 0 ? x - 1 : 0, xp = x < W - 1 ? x + 1 : W - 1;
        int ym = y > 0 ? y - 1 : 0, yp = y < H - 1 ? y + 1 : H - 1;
        float gx = (float)obs[y * W + xm] - (float)obs[y * W + xp];
        float gy = (float)obs[ym * W + x] - (float)obs[yp * W + x];
        float grain = 0.78f + 0.22f * sinf((float)x * 0.31f) * cosf((float)y * 0.29f);
        float lit = clamp01(0.42f + 0.38f * clamp01(-gy * 0.8f - gx * 0.5f + 0.45f)) * grain;
        out_rgb[o3]   = (unsigned char)(clamp01(lit * 0.42f) * 255.0f);
        out_rgb[o3+1] = (unsigned char)(clamp01(lit * 0.46f) * 255.0f);
        out_rgb[o3+2] = (unsigned char)(clamp01(lit * 0.36f) * 255.0f);
        return;
    }

    // v2 PHYSICAL-CAUSAL WATER:
    // Surface slope from pressure/velocity curl ripples -> real 3D normal -> Schlick Fresnel(n=1.333, F0=0.02)!
    int xm = x > 0 ? x - 1 : 0, xp = x < W - 1 ? x + 1 : W - 1;
    int ym = y > 0 ? y - 1 : 0, yp = y < H - 1 ? y + 1 : H - 1;
    float dpdx = (p[y * W + xp] - p[y * W + xm]) * 6.5f + (u[y * W + xp] - u[y * W + xm]) * 0.8f;
    float dpdy = (p[yp * W + x] - p[ym * W + x]) * 6.5f + (v[yp * W + x] - v[ym * W + x]) * 0.8f;
    float nx = -dpdx, ny = -dpdy, nz = 1.0f;
    float invn = rsqrtf(nx*nx + ny*ny + nz*nz);
    nx *= invn; ny *= invn; nz *= invn;

    // Viewing angle cos(theta): grazing near top (fy=0 -> cosTheta ~ 0.14), steep near bottom (fy=1 -> cosTheta ~ 0.94)
    float cosTheta = clamp01(0.14f + 0.80f * fy * nz);
    float F0 = 0.02f;
    float fresnel = F0 + (1.0f - F0) * powf(1.0f - cosTheta, 5.0f);

    // Transmitted dark olive-emerald riverbed color (steep look-down) vs Reflected bright sunlit sky (grazing horizon)
    float bed_r = 0.05f, bed_g = 0.14f, bed_b = 0.11f;
    float sky_r = 0.72f, sky_g = 0.84f, sky_b = 0.94f;
    float cr = bed_r * (1.0f - fresnel) + sky_r * fresnel;
    float cg = bed_g * (1.0f - fresnel) + sky_g * fresnel;
    float cb = bed_b * (1.0f - fresnel) + sky_b * fresnel;

    // Specular sunlight glint along ripple crests
    float lx = -0.35f, ly = -0.55f, lz = 0.758f;
    float hx = lx, hy = ly - (1.0f - fy) * 0.5f, hz = lz + 0.85f;
    float invh = rsqrtf(hx*hx + hy*hy + hz*hz);
    float ndh = clamp01((nx*hx + ny*hy + nz*hz) * invh);
    float spec = powf(ndh, 72.0f) * 1.15f;

    // Physical aeration whitewater foam localized in high-shear/bow-wave/wake trails
    float fm = clamp01(foam[idx] * 1.45f);
    cr = clamp01(cr * (1.0f - fm) + 0.94f * fm + spec);
    cg = clamp01(cg * (1.0f - fm) + 0.96f * fm + spec * 0.98f);
    cb = clamp01(cb * (1.0f - fm) + 0.98f * fm + spec * 0.95f);

    out_rgb[o3]   = (unsigned char)(clamp01(powf(cr, 1.0f / 2.2f)) * 255.0f);
    out_rgb[o3+1] = (unsigned char)(clamp01(powf(cg, 1.0f / 2.2f)) * 255.0f);
    out_rgb[o3+2] = (unsigned char)(clamp01(powf(cb, 1.0f / 2.2f)) * 255.0f);
}
