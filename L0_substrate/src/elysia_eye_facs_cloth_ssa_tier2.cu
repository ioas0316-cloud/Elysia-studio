// Elysia Failure-to-Mastery Blueprint Kernels: Living Eye Refraction/Caustics + XPBD Cloth + Unfused/Fused SSA
__device__ __forceinline__ float clamp01(float x) { return fminf(fmaxf(x, 0.0f), 1.0f); }

// PILLAR A: Human Eye Blueprint — v1 Dead Flat Painted Ball (mode=0) vs v2 Cornea Refraction + Concave Iris Caustics (mode=1)
extern "C" __global__ void k_render_living_eye(
    unsigned char* out_rgb, int W, int H, int use_blueprint, float pupil_radius
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float u = ((float)x / (float)W) * 2.0f - 1.0f;
    float v = 1.0f - ((float)y / (float)H) * 2.0f;
    float r = sqrtf(u*u + v*v);
    int idx = (y * W + x) * 3;
    if (r > 0.86f) {
        out_rgb[idx] = 16; out_rgb[idx+1] = 18; out_rgb[idx+2] = 24;
        return;
    }

    // Light from upper-left (-0.65, +0.58, +0.49)
    float lx = -0.65f, ly = 0.58f, lz = 0.49f;
    float nz = sqrtf(fmaxf(0.01f, 0.86f*0.86f - r*r)) / 0.86f;
    float nx = u / 0.86f, ny = v / 0.86f;

    float cr = 0.92f, cg = 0.90f, cb = 0.89f; // Sclera white
    float iris_r = 0.48f;

    if (!use_blueprint) {
        // v1 FAILURE: Flat painted opaque ball — NO corneal refraction, NO opposite-side iris caustic, blurry dead glint!
        float diff = clamp01(nx*lx + ny*ly + nz*lz);
        if (r < pupil_radius) { cr = 0.04f; cg = 0.04f; cb = 0.05f; }
        else if (r < iris_r) { cr = 0.22f; cg = 0.40f; cb = 0.52f; }
        float hx = lx, hy = ly, hz = lz + 1.0f;
        float invh = rsqrtf(hx*hx + hy*hy + hz*hz);
        float glint = powf(clamp01((nx*hx + ny*hy + nz*hz) * invh), 28.0f) * 0.45f;
        cr = clamp01(cr * (0.25f + 0.75f * diff) + glint);
        cg = clamp01(cg * (0.25f + 0.75f * diff) + glint);
        cb = clamp01(cb * (0.25f + 0.75f * diff) + glint);
    } else {
        // v2 CAUSAL BLUEPRINT: Corneal dome Snell refraction (n=1.376) + Concave Iris Bowl Opposite-Side Caustic Crescent!
        float scl_diff = clamp01((nx*lx + ny*ly + nz*lz + 0.25f) / 1.25f);
        // Sclera subtle vascular warmth near edges + upper eyelid ambient occlusion
        float edge_warm = clamp01((r - 0.52f) * 2.4f);
        float lid_ao = clamp01((0.78f - v) * 1.8f);
        cr = (0.94f + 0.04f * edge_warm) * (0.30f + 0.70f * scl_diff) * (0.45f + 0.55f * lid_ao);
        cg = (0.90f - 0.07f * edge_warm) * (0.28f + 0.72f * scl_diff) * (0.42f + 0.58f * lid_ao);
        cb = (0.89f - 0.09f * edge_warm) * (0.28f + 0.72f * scl_diff) * (0.44f + 0.56f * lid_ao);

        if (r < iris_r) {
            // Snell refraction bends incoming view ray through cornea (n_air/n_cornea = 1/1.376 = 0.7267)
            float refr_u = u * 0.88f + nx * 0.06f;
            float refr_v = v * 0.88f + ny * 0.06f;
            float rr = sqrtf(refr_u*refr_u + refr_v*refr_v);
            float ang = atan2f(refr_v, refr_u);

            if (rr < pupil_radius) {
                cr = 0.015f; cg = 0.018f; cb = 0.025f;
            } else {
                // Radial stroma fibers + collarette gold ring + dark limbal outer ring
                float fibers = 0.55f + 0.45f * (0.6f * sinf(ang * 42.0f + rr * 14.0f) + 0.4f * cosf(ang * 88.0f - rr * 22.0f));
                float limbal = clamp01((iris_r - rr) * 10.5f);
                float collarette = expf(-powf((rr - (pupil_radius + 0.07f)) * 18.0f, 2.0f));

                // CONCAVE IRIS BOWL NORMAL points INWARD toward center -> light from upper-left (-0.65, +0.58)
                // focuses into a bright CAUSTIC CRESCENT on the OPPOSITE lower-right iris wall (+u, -v)!
                float inx = -refr_u / fmaxf(rr, 0.02f) * 0.52f;
                float iny = -refr_v / fmaxf(rr, 0.02f) * 0.52f;
                float inz = 0.85f;
                float caustic_dot = clamp01(inx*lx + iny*ly + inz*lz);
                float caustic_crescent = powf(caustic_dot, 2.4f) * 1.45f;

                float base_r = 0.14f + 0.22f * collarette + 0.09f * fibers;
                float base_g = 0.36f + 0.26f * collarette + 0.14f * fibers;
                float base_b = 0.56f + 0.12f * fibers;

                cr = base_r * (0.28f + caustic_crescent) * limbal;
                cg = base_g * (0.30f + caustic_crescent * 1.08f) * limbal;
                cb = base_b * (0.34f + caustic_crescent * 1.15f) * limbal;
            }
        }
        // Razor-sharp wet corneal dome catchlight on UPPER-LEFT + secondary tear-line meniscus shimmer at bottom!
        float hx = lx, hy = ly, hz = lz + 1.0f;
        float invh = rsqrtf(hx*hx + hy*hy + hz*hz);
        float c_ndh = clamp01((nx*hx + ny*hy + nz*hz) * invh);
        float sharp_glint = powf(c_ndh, 320.0f) * 1.65f + powf(c_ndh, 48.0f) * 0.16f;
        float meniscus = expf(-powf((v + 0.52f) * 26.0f, 2.0f)) * clamp01(1.0f - fabsf(u) * 1.3f) * 0.35f;
        cr = clamp01(cr + sharp_glint + meniscus);
        cg = clamp01(cg + sharp_glint + meniscus);
        cb = clamp01(cb + sharp_glint * 1.02f + meniscus);
    }
    out_rgb[idx]   = (unsigned char)(clamp01(powf(cr, 1.0f / 2.2f)) * 255.0f);
    out_rgb[idx+1] = (unsigned char)(clamp01(powf(cg, 1.0f / 2.2f)) * 255.0f);
    out_rgb[idx+2] = (unsigned char)(clamp01(powf(cb, 1.0f / 2.2f)) * 255.0f);
}

// PILLAR C: Cloth Secondary Motion (32x32 XPBD Sheet under Gravity + Wind + Collar Pin)
extern "C" __global__ void k_xpbd_cloth_sheet_step(
    const float* px, const float* py, const float* pz,
    float* ox, float* oy, float* oz,
    int W, int H, float rest_len, float wind_z, float gravity_y, float step_t
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int i = y * W + x;
    if (y == 0) {
        // Top collar/shoulder pinned vertices follow body skeleton
        ox[i] = px[i]; oy[i] = py[i]; oz[i] = pz[i];
        return;
    }
    float cx = px[i], cy = py[i] - gravity_y, cz = pz[i] + wind_z * (0.4f + 0.6f * sinf(step_t + x * 0.35f + y * 0.22f));
    // Project structural + bending neighbor distance constraints (XPBD Jacobi relaxation)
    const int dxs[4] = {-1, 1, 0, 0};
    const int dys[4] = {0, 0, -1, 1};
    float corr_x = 0.0f, corr_y = 0.0f, corr_z = 0.0f;
    int cnt = 0;
    for (int k = 0; k < 4; ++k) {
        int nx = x + dxs[k], ny = y + dys[k];
        if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
            int j = ny * W + nx;
            float dx = px[j] - cx, dy = py[j] - cy, dz = pz[j] - cz;
            float dist = sqrtf(dx*dx + dy*dy + dz*dz + 1e-10f);
            float diff = (dist - rest_len) / dist;
            float w = (ny == 0) ? 0.85f : 0.45f;
            corr_x += w * diff * dx;
            corr_y += w * diff * dy;
            corr_z += w * diff * dz;
            cnt++;
        }
    }
    if (cnt > 0) {
        float invc = 1.0f / (float)cnt;
        cx += corr_x * invc; cy += corr_y * invc; cz += corr_z * invc;
    }
    ox[i] = cx; oy[i] = cy; oz[i] = cz;
}

// PILLAR E (v1 FAILURE/BOTTLENECK): Unfused 3-pass kernels requiring 2 intermediate 1M-element VRAM roundtrips!
extern "C" __global__ void k_unfused_pass1(const float* a, const float* b, float* tmp1, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float k1 = 0.25f + 0.50f;
    tmp1[i] = a[i] * k1 + b[i];
}
extern "C" __global__ void k_unfused_pass2(const float* tmp1, float* tmp2, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float k2 = 2.0f * 0.15f;
    tmp2[i] = tmp1[i] * k2;
}
extern "C" __global__ void k_unfused_pass3(const float* tmp2, const float* c, float* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    out[i] = tmp2[i] - c[i];
}

extern "C" __global__ void k_ssa_fused_1pass(const float* a, const float* b, const float* c, float* out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float a_v = a[i];
    float b_v = b[i];
    float c_v = c[i];
    float s1 = a_v * 0.750000f;
    float s2 = s1 + b_v;
    float s3 = s2 * 0.300000f;
    float res = s3 - c_v;
    out[i] = res;
}
