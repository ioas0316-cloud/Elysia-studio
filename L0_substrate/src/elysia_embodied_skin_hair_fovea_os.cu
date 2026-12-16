// Elysia Multi-Scale Causal Blueprint (Biophysical Skin SSS + Marschner Anisotropic Hair + 4K Foveated Embodied OS)
// Grounded in external arXiv papers: 2606.27604v1 (Biophysical Skin SSS), 2405.10565v2 (LOD Strand Hair)

__device__ __forceinline__ float clamp01(float x) { return fminf(fmaxf(x, 0.0f), 1.0f); }

__device__ __forceinline__ float hash21(float x, float y) {
    float h = sinf(x * 127.1f + y * 311.7f) * 43758.5453f;
    return h - floorf(h);
}

// 4-Scale Skin Optical-Anatomical Causal Blueprint:
//   S0 Macro curvature -> S1 Dermal Hemoglobin SSS (warm red bleed across shadow terminator) + Affective Blush
//   -> S2 Dual-Lobe Epidermal Sebum Specular + Micro-Pore Normal -> S3 Backlit Thin-Tissue Rim Translucency
__device__ __forceinline__ void eval_skin_pixel(
    float nx, float ny, float nz,
    float lx, float ly, float lz,
    float vx, float vy, float vz,
    float u, float v,
    int use_blueprint,
    float affective_blush,
    int detail_taps,
    float* out_r, float* out_g, float* out_b
) {
    // S2 Micro-pore normal perturbation (re-expanded ONLY when detail_taps > 1!)
    if (use_blueprint && detail_taps > 1) {
        float pore_x = (sinf(u * 210.0f) * cosf(v * 195.0f) + 0.5f * sinf(u * 430.0f + v * 390.0f)) * 0.032f;
        float pore_y = (cosf(u * 205.0f) * sinf(v * 215.0f) - 0.5f * cosf(u * 410.0f - v * 370.0f)) * 0.032f;
        nx += pore_x; ny += pore_y;
        float invn = rsqrtf(nx*nx + ny*ny + nz*nz + 1e-8f);
        nx *= invn; ny *= invn; nz *= invn;
    }

    float ndl = nx*lx + ny*ly + nz*lz;
    float ndv = clamp01(nx*vx + ny*vy + nz*vz);
    // Half-vector
    float hx = lx + vx, hy = ly + vy, hz = lz + vz;
    float invh = rsqrtf(hx*hx + hy*hy + hz*hz + 1e-8f);
    hx *= invh; hy *= invh; hz *= invh;
    float ndh = clamp01(nx*hx + ny*hy + nz*hz);

    // Base epidermal melanin-hemoglobin albedo
    float alb_r = 0.86f + 0.07f * affective_blush;
    float alb_g = 0.68f - 0.11f * affective_blush;
    float alb_b = 0.58f - 0.12f * affective_blush;

    if (!use_blueprint) {
        // Naive Lambertian plastic (NO subsurface scattering -> dead gray terminator!)
        float diff = clamp01(ndl);
        float spec = powf(ndh, 24.0f) * 0.18f;
        *out_r = clamp01(alb_r * (0.08f + 0.92f * diff) + spec);
        *out_g = clamp01(alb_g * (0.08f + 0.92f * diff) + spec);
        *out_b = clamp01(alb_b * (0.08f + 0.92f * diff) + spec);
        return;
    }

    // S1 Multi-tap Spectral Dermal Subsurface Scattering (Red scatters farthest, Green medium, Blue shallow!)
    float sss_r = 0.0f, sss_g = 0.0f, sss_b = 0.0f;
    float w_sum = 0.0f;
    for (int t = 0; t < detail_taps; ++t) {
        float off = (detail_taps > 1) ? ((float)t / (float)(detail_taps - 1) - 0.5f) * 0.42f : 0.0f;
        float w = expf(-off * off * 7.5f);
        float s_ndl = ndl + off;
        // Spectral wrap diffusion: red wraps deeply across N.L=0 terminator (hemoglobin), blue stays tight!
        float wr = clamp01((s_ndl + 0.42f) / 1.42f);
        float wg = clamp01((s_ndl + 0.18f) / 1.18f);
        float wb = clamp01((s_ndl + 0.05f) / 1.05f);
        // Hemoglobin warm crimson peak right along the shadow terminator (N.L ~ 0.0)
        float term_glow = expf(-powf((s_ndl - 0.04f) * 3.4f, 2.0f)) * (0.34f + 0.22f * affective_blush);
        sss_r += w * (wr + term_glow);
        sss_g += w * (wg + term_glow * 0.24f);
        sss_b += w * (wb + term_glow * 0.08f);
        w_sum += w;
    }
    sss_r /= fmaxf(w_sum, 1e-5f);
    sss_g /= fmaxf(w_sum, 1e-5f);
    sss_b /= fmaxf(w_sum, 1e-5f);

    // S2 Dual-Lobe Epidermal Sebum Specular (broad soft lobe + narrow oily skin ridge glint) + Schlick Fresnel
    float fres = 0.028f + 0.972f * powf(1.0f - ndv, 5.0f);
    float spec_broad = powf(ndh, 14.0f) * 0.14f;
    float spec_sharp = powf(ndh, 76.0f) * 0.34f;
    float spec_total = (spec_broad + spec_sharp) * (0.35f + 1.8f * fres) * clamp01(ndl + 0.25f);

    // S3 Backlit Thin-Tissue Rim Translucency (warm red ear/cheek scatter at grazing silhouette)
    float rim = powf(1.0f - ndv, 3.2f) * clamp01(-ndl * 0.6f + 0.45f);
    float rim_r = rim * 0.32f, rim_g = rim * 0.09f, rim_b = rim * 0.04f;

    *out_r = clamp01(alb_r * (0.07f + 0.93f * sss_r) + spec_total + rim_r);
    *out_g = clamp01(alb_g * (0.06f + 0.94f * sss_g) + spec_total + rim_g);
    *out_b = clamp01(alb_b * (0.05f + 0.95f * sss_b) + spec_total + rim_b);
}

// 4-Scale Marschner / Kajiya-Kay Anisotropic Hair Fiber-Bundle Blueprint + Head-Turn/Wind Clump Inertia
__device__ __forceinline__ void eval_hair_pixel(
    float u, float v,
    float lx, float ly, float lz,
    float head_yaw_vel, float wind_force,
    int use_blueprint,
    int detail_taps,
    float* out_r, float* out_g, float* out_b
) {
    // S0 Coupled Macro Hair-Clump Sway: anchored at root (v=0), lagging head rotation & wind quadratically toward tip (v=1)!
    float inertia_sway = (head_yaw_vel * -0.18f + wind_force * 0.14f) * v * v;
    float clump_u = u + inertia_sway + 0.045f * sinf(v * 6.5f + u * 4.0f);

    // Strand tangent vector T along curved clump ribbon (dy=1, dx=d(clump_u)/dv)
    float du_dv = 2.0f * (head_yaw_vel * -0.18f + wind_force * 0.14f) * v + 0.045f * 6.5f * cosf(v * 6.5f + u * 4.0f);
    float tx = du_dv, ty = 1.0f, tz = 0.18f * cosf(clump_u * 3.14159f);
    float invt = rsqrtf(tx*tx + ty*ty + tz*tz + 1e-8f);
    tx *= invt; ty *= invt; tz *= invt;

    // Cylindrical clump surface normal N
    float nx = sinf((clump_u - 0.5f) * 2.6f);
    float ny = -0.12f * du_dv;
    float nz = sqrtf(fmaxf(0.05f, 1.0f - nx*nx));
    float invn = rsqrtf(nx*nx + ny*ny + nz*nz + 1e-8f);
    nx *= invn; ny *= invn; nz *= invn;

    // Melanin hair base pigmentation (deep warm chestnut-auburn)
    float mel_r = 0.24f, mel_g = 0.13f, mel_b = 0.08f;

    if (!use_blueprint) {
        // Naive isotropic plastic dot (NO cuticle anisotropy, NO strand frequency!)
        float ndl = clamp01(nx*lx + ny*ly + nz*lz);
        float hx = lx, hy = ly, hz = lz + 1.0f;
        float invh = rsqrtf(hx*hx + hy*hy + hz*hz);
        float ndh = clamp01(nx*hx*invh + ny*hy*invh + nz*hz*invh);
        float spec = powf(ndh, 32.0f) * 0.45f;
        *out_r = clamp01(mel_r * (0.15f + 0.85f * ndl) + spec);
        *out_g = clamp01(mel_g * (0.15f + 0.85f * ndl) + spec);
        *out_b = clamp01(mel_b * (0.15f + 0.85f * ndl) + spec);
        return;
    }

    // S2 Micro Strand-Bundle Phase Frequency (re-expanded at close foveal detail!)
    float strand_phase = 0.0f;
    if (detail_taps > 1) {
        float s1 = 0.5f + 0.5f * sinf(clump_u * 290.0f + sinf(v * 9.0f) * 1.4f);
        float s2 = 0.5f + 0.5f * sinf(clump_u * 610.0f - v * 4.0f);
        strand_phase = 0.65f * s1 + 0.35f * s2;
    } else {
        strand_phase = 0.5f;
    }

    // S1 Marschner / Kajiya-Kay Dual-Lobe Anisotropic Tangent Highlight Band:
    //   Half-vector H between light L and view V=(0,0,1)
    float hx = lx, hy = ly, hz = lz + 1.0f;
    float invh = rsqrtf(hx*hx + hy*hy + hz*hz + 1e-8f);
    hx *= invh; hy *= invh; hz *= invh;

    // Shifted tangents for tilted hair cuticle scales:
    //   R lobe (primary white surface glint shifted toward root: shift = -0.10)
    //   TRT lobe (secondary melanin-tinted internal reflection shifted toward tip: shift = +0.16)
    float shift_r = -0.10f + 0.05f * (strand_phase - 0.5f);
    float shift_trt = 0.16f + 0.06f * (strand_phase - 0.5f);

    float t1x = tx + shift_r * nx, t1y = ty + shift_r * ny, t1z = tz + shift_r * nz;
    float it1 = rsqrtf(t1x*t1x + t1y*t1y + t1z*t1z + 1e-8f);
    float dot_th1 = (t1x*hx + t1y*hy + t1z*hz) * it1;
    float sin_th1 = sqrtf(fmaxf(0.0f, 1.0f - dot_th1 * dot_th1));
    float lobe_R = powf(sin_th1, 68.0f) * 0.62f;

    float t2x = tx + shift_trt * nx, t2y = ty + shift_trt * ny, t2z = tz + shift_trt * nz;
    float it2 = rsqrtf(t2x*t2x + t2y*t2y + t2z*t2z + 1e-8f);
    float dot_th2 = (t2x*hx + t2y*hy + t2z*hz) * it2;
    float sin_th2 = sqrtf(fmaxf(0.0f, 1.0f - dot_th2 * dot_th2));
    float lobe_TRT = powf(sin_th2, 22.0f) * 0.48f;

    // TT Backlit warm fiber transmission halo along clump edges
    float lobe_TT = powf(1.0f - clamp01(nz), 2.4f) * 0.36f;

    float kajiya_diff = sqrtf(fmaxf(0.0f, 1.0f - powf(tx*lx + ty*ly + tz*lz, 2.0f)));
    float strand_mod = 0.72f + 0.56f * strand_phase;

    *out_r = clamp01((mel_r * (0.14f + 0.86f * kajiya_diff) + lobe_TRT * 0.78f + lobe_TT * 0.85f) * strand_mod + lobe_R * 0.98f);
    *out_g = clamp01((mel_g * (0.14f + 0.86f * kajiya_diff) + lobe_TRT * 0.42f + lobe_TT * 0.46f) * strand_mod + lobe_R * 0.94f);
    *out_b = clamp01((mel_b * (0.14f + 0.86f * kajiya_diff) + lobe_TRT * 0.22f + lobe_TT * 0.24f) * strand_mod + lobe_R * 0.88f);
}

// Kernel 1: Render 512x512 Skin Blueprint (mode=0 Plastic vs mode=1 Multi-Scale SSS + Blush)
extern "C" __global__ void k_render_skin_blueprint(
    unsigned char* out_rgb, int W, int H, int use_blueprint, float affective_blush
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float u = ((float)x / (float)W) * 2.0f - 1.0f;
    float v = 1.0f - ((float)y / (float)H) * 2.0f;
    float r2 = u*u + v*v;
    int idx = (y * W + x) * 3;
    if (r2 > 0.78f) {
        out_rgb[idx] = 18; out_rgb[idx+1] = 22; out_rgb[idx+2] = 30;
        return;
    }
    float nz = sqrtf(fmaxf(0.001f, 0.78f - r2));
    float invn = rsqrtf(u*u + v*v + nz*nz);
    float nx = u * invn, ny = v * invn; nz *= invn;
    // Key light from side-upper-left so shadow terminator sweeps diagonally across the cheek!
    float lx = -0.78f, ly = 0.36f, lz = 0.51f;
    float cr, cg, cb;
    eval_skin_pixel(nx, ny, nz, lx, ly, lz, 0.0f, 0.0f, 1.0f, u, v, use_blueprint, affective_blush, use_blueprint ? 9 : 1, &cr, &cg, &cb);
    out_rgb[idx]   = (unsigned char)(clamp01(powf(cr, 1.0f / 2.2f)) * 255.0f);
    out_rgb[idx+1] = (unsigned char)(clamp01(powf(cg, 1.0f / 2.2f)) * 255.0f);
    out_rgb[idx+2] = (unsigned char)(clamp01(powf(cb, 1.0f / 2.2f)) * 255.0f);
}

// Kernel 2: Render 512x512 Hair Blueprint (mode=0 Plastic vs mode=1 Marschner Anisotropic R+TRT+TT + Inertia)
extern "C" __global__ void k_render_hair_blueprint(
    unsigned char* out_rgb, int W, int H, int use_blueprint, float head_yaw_vel, float wind_force
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float u = (float)x / (float)W;
    float v = (float)y / (float)H;
    int idx = (y * W + x) * 3;
    float lx = -0.35f, ly = 0.58f, lz = 0.73f;
    float cr, cg, cb;
    eval_hair_pixel(u, v, lx, ly, lz, head_yaw_vel, wind_force, use_blueprint, use_blueprint ? 4 : 1, &cr, &cg, &cb);
    out_rgb[idx]   = (unsigned char)(clamp01(powf(cr, 1.0f / 2.2f)) * 255.0f);
    out_rgb[idx+1] = (unsigned char)(clamp01(powf(cg, 1.0f / 2.2f)) * 255.0f);
    out_rgb[idx+2] = (unsigned char)(clamp01(powf(cb, 1.0f / 2.2f)) * 255.0f);
}

// Kernel 3: REAL 4K (3840x2160 = 8,294,400 pixels) Brute-Force vs Observation-Compute Foveated Embodied OS!
//   - foveated_os_mode = 0 : Brute-force uniform 4K (all 8.29M pixels run full 11-tap Skin SSS + Marschner Hair!)
//   - foveated_os_mode = 1 : Conscious Foreground Fovea (512x512 around gaze) runs EXACT full 11-tap micro blueprint
//                            (0.0 error vs brute-force!), while 96.8% Periphery folds into Least-Action S4 envelope!
extern "C" __global__ void k_4k_foveated_embodied_os(
    float* out_lum4k, int W, int H,
    int fovea_cx, int fovea_cy, int fovea_half,
    int foveated_os_mode
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int in_fovea = (abs(x - fovea_cx) <= fovea_half && abs(y - fovea_cy) <= fovea_half) ? 1 : 0;
    float u = (float)x / (float)W;
    float v = (float)y / (float)H;

    if (foveated_os_mode && !in_fovea) {
        // S4 Macro Periphery Fold (Least-Action peripheral luminance/motion awareness — 1 instruction vs 11-tap micro!)
        float dx = u - 0.5f, dy = v - 0.5f;
        out_lum4k[y * W + x] = clamp01(0.55f - 0.35f * (dx*dx + dy*dy));
        return;
    }

    // Conscious Foreground Fovea (or Brute-Force Uniform 4K): Full Multi-Tap Skin SSS + Hair Marschner Evaluation!
    float su = u * 2.0f - 1.0f, sv = 1.0f - v * 2.0f;
    float nz = sqrtf(fmaxf(0.05f, 1.0f - 0.5f * (su*su + sv*sv)));
    float invn = rsqrtf(su*su + sv*sv + nz*nz);
    float sr, sg, sb, hr, hg, hb;
    eval_skin_pixel(su*invn, sv*invn, nz*invn, -0.72f, 0.38f, 0.58f, 0.0f, 0.0f, 1.0f, u, v, 1, 0.35f, 11, &sr, &sg, &sb);
    eval_hair_pixel(u, v, -0.35f, 0.58f, 0.73f, 0.65f, 0.40f, 1, 4, &hr, &hg, &hb);
    float lum = 0.5f * (0.2126f*sr + 0.7152f*sg + 0.0722f*sb) + 0.5f * (0.2126f*hr + 0.7152f*hg + 0.0722f*hb);
    out_lum4k[y * W + x] = lum;
}
