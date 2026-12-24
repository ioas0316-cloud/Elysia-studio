// Elysia L0 Unified HDR Color & Codec GPU Kernels (sm_61 NVRTC compatible, zero external headers)
// Moves Rec.709->Rec.2020->PQ(ST 2084) 10-bit, 8x8 DCT+Quant, and 16x16 MV+Residual
// from CPU Python loops directly onto GTX 1060 CUDA!

extern "C" __global__ void k_hdr_rec709_to_2020_pq10(
    const float* __restrict__ rgb709,
    unsigned short* __restrict__ pq10_out,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float r = fmaxf(0.0f, rgb709[i * 3 + 0]);
    float g = fmaxf(0.0f, rgb709[i * 3 + 1]);
    float b = fmaxf(0.0f, rgb709[i * 3 + 2]);
    // Exact ITU-R BT.709 -> BT.2020 primaries matrix
    float c0 = fmaxf(0.0f, 0.627404f * r + 0.329283f * g + 0.043313f * b);
    float c1 = fmaxf(0.0f, 0.069097f * r + 0.919540f * g + 0.011362f * b);
    float c2 = fmaxf(0.0f, 0.016391f * r + 0.088013f * g + 0.895595f * b);
    // SMPTE ST 2084 PQ OETF (BT.2408 diffuse white 1.0 -> 203 nits, max 10,000 nits)
    const float m1 = 2610.0f / 16384.0f;
    const float m2 = (2523.0f / 4096.0f) * 128.0f;
    const float k1 = 3424.0f / 4096.0f;
    const float k2 = (2413.0f / 4096.0f) * 32.0f;
    const float k3 = (2392.0f / 4096.0f) * 32.0f;
    float vals[3] = {c0, c1, c2};
    #pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
        float y = fminf(1.0f, fmaxf(0.0f, vals[ch] * (203.0f / 10000.0f)));
        float ym1 = powf(y, m1);
        float pq = powf((k1 + k2 * ym1) / (1.0f + k3 * ym1), m2);
        int q = (int)rintf(pq * 1023.0f);
        if (q < 0) q = 0;
        if (q > 1023) q = 1023;
        pq10_out[i * 3 + ch] = (unsigned short)q;
    }
}

// 1 thread per 16x16 macroblock (fast, zero sync overhead, works on FULL 3840x2160 4K!)
extern "C" __global__ void k_mv_block_match_16x16(
    const float* __restrict__ ga,
    const float* __restrict__ gb,
    int* __restrict__ mv_dx,
    int* __restrict__ mv_dy,
    float* __restrict__ residual_out,
    int W, int H, int sr, int step_s
) {
    int bx_i = blockIdx.x * blockDim.x + threadIdx.x;
    int by_i = blockIdx.y * blockDim.y + threadIdx.y;
    int nbx = W / 16;
    int nby = H / 16;
    if (bx_i >= nbx || by_i >= nby) return;

    int bx = bx_i * 16;
    int by = by_i * 16;
    float best_err = 1e30f;
    int bdx = 0, bdy = 0;

    for (int dy = -sr; dy <= sr; dy += step_s) {
        int ry = by + dy;
        if (ry < 0 || ry + 16 > H) continue;
        for (int dx = -sr; dx <= sr; dx += step_s) {
            int rx = bx + dx;
            if (rx < 0 || rx + 16 > W) continue;
            float err = 0.0f;
            for (int py = 0; py < 16; ++py) {
                const float* row_b = gb + (by + py) * W + bx;
                const float* row_a = ga + (ry + py) * W + rx;
                #pragma unroll
                for (int px = 0; px < 16; ++px) {
                    float d = row_b[px] - row_a[px];
                    err += d * d;
                }
            }
            if (err < best_err) {
                best_err = err;
                bdx = dx;
                bdy = dy;
            }
        }
    }

    int m_idx = by_i * nbx + bx_i;
    mv_dx[m_idx] = bdx;
    mv_dy[m_idx] = bdy;
    for (int py = 0; py < 16; ++py) {
        int yy = by + py;
        for (int px = 0; px < 16; ++px) {
            int xx = bx + px;
            residual_out[yy * W + xx] = gb[yy * W + xx] - ga[(yy + bdy) * W + (xx + bdx)];
        }
    }
}

// HIERARCHICAL SCALE-ALIGNED 16x16 MOTION MATCHING:
//   1 thread  = 1 pixel
//   1 block   = 16x16 macroblock (256 threads, 4x 8x8 sub-blocks)
//   shared    = 24x24 search halo (loaded once per macroblock, reused by all 256 threads)
//   reduction = binary S0->S4 tree fold (256 -> 128 -> 64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1)
//   grid      = FULL 4K surface (240 x 135 = 32,400 macroblocks)
extern "C" __global__ void k_mv_block_match_16x16_hierarchical(
    const float* __restrict__ ga,
    const float* __restrict__ gb,
    int* __restrict__ mv_dx,
    int* __restrict__ mv_dy,
    float* __restrict__ residual_out,
    int W, int H, int sr, int step_s
) {
    // Fixed max search radius <= 4 -> halo = 16 + 2*4 = 24
    __shared__ float s_halo[24 * 24];
    __shared__ float s_sum[256];
    __shared__ int s_bdx, s_bdy;
    __shared__ float s_best;

    int tx = threadIdx.x; // 0..15 (1 pixel X)
    int ty = threadIdx.y; // 0..15 (1 pixel Y)
    int tid = ty * 16 + tx;
    int bx_i = blockIdx.x;
    int by_i = blockIdx.y;
    int bx = bx_i * 16;
    int by = by_i * 16;
    int gx = bx + tx;
    int gy = by + ty;
    int nbx = W / 16;

    // 1) Cooperative load of 24x24 reference halo into shared memory (576 floats / 256 threads)
    int hx0 = bx - sr;
    int hy0 = by - sr;
    for (int i = tid; i < 24 * 24; i += 256) {
        int hy = i / 24;
        int hx = i - hy * 24;
        int sx = hx0 + hx;
        int sy = hy0 + hy;
        if (sx < 0) sx = 0; else if (sx >= W) sx = W - 1;
        if (sy < 0) sy = 0; else if (sy >= H) sy = H - 1;
        s_halo[i] = ga[sy * W + sx];
    }
    // Load this thread's target pixel once into register
    float tgt_px = (gx < W && gy < H) ? gb[gy * W + gx] : 0.0f;
    if (tid == 0) { s_best = 1e30f; s_bdx = 0; s_bdy = 0; }
    __syncthreads();

    // 2) Test every (dx, dy) candidate with ALL 256 threads in parallel + binary scale-fold reduction!
    for (int dy = -sr; dy <= sr; dy += step_s) {
        int ry = by + dy;
        if (ry < 0 || ry + 16 > H) continue;
        for (int dx = -sr; dx <= sr; dx += step_s) {
            int rx = bx + dx;
            if (rx < 0 || rx + 16 > W) continue;
            float ref_px = s_halo[(ty + sr + dy) * 24 + (tx + sr + dx)];
            float d = tgt_px - ref_px;
            s_sum[tid] = d * d;
            __syncthreads();
            // Binary tree scale fold (256 -> 1)
            for (int off = 128; off > 0; off >>= 1) {
                if (tid < off) s_sum[tid] += s_sum[tid + off];
                __syncthreads();
            }
            if (tid == 0) {
                float e = s_sum[0];
                if (e < s_best) {
                    s_best = e;
                    s_bdx = dx;
                    s_bdy = dy;
                }
            }
            __syncthreads();
        }
    }

    // 3) Parallel residual output (1 thread writes 1 pixel directly to VRAM for zero-copy DCT chaining!)
    int bdx = s_bdx;
    int bdy = s_bdy;
    if (tid == 0) {
        int m_idx = by_i * nbx + bx_i;
        mv_dx[m_idx] = bdx;
        mv_dy[m_idx] = bdy;
    }
    if (gx < W && gy < H) {
        float ref_best = s_halo[(ty + sr + bdy) * 24 + (tx + sr + bdx)];
        residual_out[gy * W + gx] = tgt_px - ref_best;
    }
}

// FULL SILICON SCALE-ALIGNED 16x16 MOTION MATCHING (WITH WARP SCALE!):
//   S0 thread    = 1 pixel (register tgt_px)
//   S1 warp (32) = 2x16 strip reduced via __shfl_down_sync (ZERO shared-mem barrier!)
//   S2 block(256)= 8 warps = 16x16 macroblock (shared 24x24 halo + single 8-float warp fold)
//   S3 grid      = FULL 4K surface (240 x 135 = 32,400 macroblocks)
//   S4 VRAM      = ping-pong frame pair -> zero-copy Residual -> 8x8 DCT
extern "C" __global__ void k_mv_block_match_16x16_warp_shfl(
    const float* __restrict__ ga,
    const float* __restrict__ gb,
    int* __restrict__ mv_dx,
    int* __restrict__ mv_dy,
    float* __restrict__ residual_out,
    int W, int H, int sr, int step_s
) {
    __shared__ float s_halo[24 * 24];
    __shared__ float s_warp[8];
    __shared__ int s_bdx, s_bdy;

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;
    int lane = tid & 31;
    int warp_id = tid >> 5;
    int bx_i = blockIdx.x;
    int by_i = blockIdx.y;
    int bx = bx_i * 16;
    int by = by_i * 16;
    int gx = bx + tx;
    int gy = by + ty;
    int nbx = W / 16;

    // Cooperative halo load (576 floats / 256 threads)
    int hx0 = bx - sr;
    int hy0 = by - sr;
    for (int i = tid; i < 24 * 24; i += 256) {
        int hy = i / 24;
        int hx = i - hy * 24;
        int sx = hx0 + hx;
        int sy = hy0 + hy;
        if (sx < 0) sx = 0; else if (sx >= W) sx = W - 1;
        if (sy < 0) sy = 0; else if (sy >= H) sy = H - 1;
        s_halo[i] = ga[sy * W + sx];
    }
    float tgt_px = (gx < W && gy < H) ? gb[gy * W + gx] : 0.0f;
    __syncthreads();

    float best_err = 1e30f;
    int bdx = 0, bdy = 0;
    int row_base = (ty + sr) * 24 + (tx + sr);

    // Every thread evaluates each candidate, folds inside warp with ZERO barrier!
    for (int dy = -sr; dy <= sr; dy += step_s) {
        int ry = by + dy;
        if (ry < 0 || ry + 16 > H) continue;
        for (int dx = -sr; dx <= sr; dx += step_s) {
            int rx = bx + dx;
            if (rx < 0 || rx + 16 > W) continue;
            float diff = tgt_px - s_halo[row_base + dy * 24 + dx];
            float val = diff * diff;
            // S1 Warp register fold (32 -> 1, no __syncthreads!)
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                val += __shfl_down_sync(0xffffffffu, val, off);
            }
            if (lane == 0) s_warp[warp_id] = val;
            __syncthreads();
            // S2 Block fold (only 8 warp leaders sum -> broadcast result to all 256 threads in 1 read!)
            if (tid == 0) {
                float tot = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]
                          + s_warp[4] + s_warp[5] + s_warp[6] + s_warp[7];
                if (tot < best_err) {
                    best_err = tot;
                    bdx = dx;
                    bdy = dy;
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        s_bdx = bdx;
        s_bdy = bdy;
        int m_idx = by_i * nbx + bx_i;
        mv_dx[m_idx] = bdx;
        mv_dy[m_idx] = bdy;
    }
    __syncthreads();
    if (gx < W && gy < H) {
        residual_out[gy * W + gx] = tgt_px - s_halo[row_base + s_bdy * 24 + s_bdx];
    }
}

// RECURSIVE SCALE PROMOTION KERNEL (S3 Full 4K Frame Bundle -> S4 Atomic 64-Byte FrameScaleUnit64!):
//   Reduces VRAM-resident (mv_dx, mv_dy, residual, q_dct) across ALL 32,400 macroblocks & 8.29M pixels
//   with ZERO PCIe download of the 4K buffers!
//   Output slot = 16 x float/uint32 = 64 bytes (exact same cacheline ABI as ElysiaNodeSlot64 & UnifiedSensoryFrame!):
//     [0] frame_idx (u32->f32)     [1] sum_abs_mv        [2] nonzero_mv_cnt
//     [3] sum_sq_residual          [4] max_abs_residual  [5] dct_nonzero_cnt
//     [6] reexpand_mb_cnt          [7] folded_mb_cnt     [8] sum_mv_dx
//     [9] sum_mv_dy                [10] peak_mb_energy   [11] peak_mb_idx (as float)
//     [12] valid_mb_cnt            [13] valid_px_cnt     [14] dct_total_cnt   [15] dt_ms
extern "C" __global__ void k_gop_frame_summarize_reduce(
    const int* __restrict__ mv_dx,
    const int* __restrict__ mv_dy,
    const float* __restrict__ residual,
    const short* __restrict__ q_dct,
    float* __restrict__ out_unit64,   // 16 floats = 64 bytes (caller zeroes first)
    int n_mb,
    int n_px,
    int n_dct,
    float mv_reexpand_thr,
    float res_reexpand_thr,
    int frame_idx,
    float dt_ms
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = tid & 31;
    int stride = gridDim.x * blockDim.x;

    // 1) Macroblock-level reduction
    float l_abs_mv = 0.0f, l_nz_mv = 0.0f, l_reexp = 0.0f;
    float l_sdx = 0.0f, l_sdy = 0.0f;
    for (int i = tid; i < n_mb; i += stride) {
        int dx = mv_dx[i];
        int dy = mv_dy[i];
        float am = (float)(abs(dx) + abs(dy));
        l_abs_mv += am;
        l_sdx += (float)dx;
        l_sdy += (float)dy;
        if (dx != 0 || dy != 0) l_nz_mv += 1.0f;
        if (am >= mv_reexpand_thr) l_reexp += 1.0f;
    }

    // 2) Pixel-level residual reduction
    float l_sse = 0.0f, l_maxr = 0.0f;
    for (int i = tid; i < n_px; i += stride) {
        float r = residual[i];
        float ar = fabsf(r);
        l_sse += r * r;
        if (ar > l_maxr) l_maxr = ar;
    }

    // 3) DCT coefficient sparsity reduction (stride 4 for ultra-fast GPU sampling or exact full pass!)
    float l_dct_nz = 0.0f;
    for (int i = tid; i < n_dct; i += stride) {
        if (q_dct[i] != 0) l_dct_nz += 1.0f;
    }

    // Warp shuffle register folds (ZERO shared memory overhead!)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        l_abs_mv += __shfl_down_sync(0xffffffffu, l_abs_mv, off);
        l_nz_mv  += __shfl_down_sync(0xffffffffu, l_nz_mv, off);
        l_reexp  += __shfl_down_sync(0xffffffffu, l_reexp, off);
        l_sdx    += __shfl_down_sync(0xffffffffu, l_sdx, off);
        l_sdy    += __shfl_down_sync(0xffffffffu, l_sdy, off);
        l_sse    += __shfl_down_sync(0xffffffffu, l_sse, off);
        float m2  = __shfl_down_sync(0xffffffffu, l_maxr, off);
        if (m2 > l_maxr) l_maxr = m2;
        l_dct_nz += __shfl_down_sync(0xffffffffu, l_dct_nz, off);
    }

    if (lane == 0) {
        if (l_abs_mv != 0.0f) atomicAdd(&out_unit64[1], l_abs_mv);
        if (l_nz_mv  != 0.0f) atomicAdd(&out_unit64[2], l_nz_mv);
        if (l_sse    != 0.0f) atomicAdd(&out_unit64[3], l_sse);
        if (l_maxr   >  0.0f) atomicMax((int*)&out_unit64[4], __float_as_int(l_maxr)); // non-negative IEEE-754 order-preserving!
        if (l_dct_nz != 0.0f) atomicAdd(&out_unit64[5], l_dct_nz);
        if (l_reexp  != 0.0f) atomicAdd(&out_unit64[6], l_reexp);
        if (l_sdx    != 0.0f) atomicAdd(&out_unit64[8], l_sdx);
        if (l_sdy    != 0.0f) atomicAdd(&out_unit64[9], l_sdy);
    }
    if (tid == 0) {
        out_unit64[0]  = (float)frame_idx;
        out_unit64[7]  = (float)n_mb; // host computes folded = n_mb - reexp cleanly (avoids race)
        out_unit64[12] = (float)n_mb;
        out_unit64[13] = (float)n_px;
        out_unit64[14] = (float)n_dct;
        out_unit64[15] = dt_ms;
    }
}

// 1 thread per 8x8 block: separable 2D DCT -> Quantize(QP) -> IDCT (ALL 129,600 blocks of 4K in parallel!)
extern "C" __global__ void k_dct_8x8_quant(
    const float* __restrict__ y_in,
    short* __restrict__ q_out,
    float* __restrict__ y_rec,
    int W, int H, float qp
) {
    int bx_i = blockIdx.x * blockDim.x + threadIdx.x;
    int by_i = blockIdx.y * blockDim.y + threadIdx.y;
    int nbx = W / 8;
    int nby = H / 8;
    if (bx_i >= nbx || by_i >= nby) return;

    const float PI = 3.14159265358979323846f;
    const float s0 = 0.35355339f; // 1/sqrt(8)
    const float sk = 0.5f;        // sqrt(2/8)

    float block[64];
    float tmp[64];
    float coeff[64];
    int bx = bx_i * 8;
    int by = by_i * 8;

    for (int r = 0; r < 8; ++r)
        for (int c = 0; c < 8; ++c)
            block[r * 8 + c] = y_in[(by + r) * W + (bx + c)] - 128.0f;

    // 1D DCT rows
    for (int r = 0; r < 8; ++r) {
        for (int u = 0; u < 8; ++u) {
            float sum = 0.0f;
            float cu = (u == 0) ? s0 : sk;
            for (int c = 0; c < 8; ++c)
                sum += block[r * 8 + c] * cosf((2.0f * c + 1.0f) * u * PI / 16.0f);
            tmp[r * 8 + u] = cu * sum;
        }
    }
    // 1D DCT cols + quantize
    int out_base = (by_i * nbx + bx_i) * 64;
    float inv_qp = 1.0f / fmaxf(qp, 1e-4f);
    for (int u = 0; u < 8; ++u) {
        for (int v = 0; v < 8; ++v) {
            float sum = 0.0f;
            float cv = (v == 0) ? s0 : sk;
            for (int r = 0; r < 8; ++r)
                sum += tmp[r * 8 + u] * cosf((2.0f * r + 1.0f) * v * PI / 16.0f);
            float val = cv * sum;
            int qv = (int)rintf(val * inv_qp);
            if (qv < -32767) qv = -32767;
            if (qv > 32767) qv = 32767;
            q_out[out_base + v * 8 + u] = (short)qv;
            coeff[v * 8 + u] = (float)qv * qp;
        }
    }
    // Inverse 1D DCT cols
    for (int u = 0; u < 8; ++u) {
        for (int r = 0; r < 8; ++r) {
            float sum = 0.0f;
            for (int v = 0; v < 8; ++v) {
                float cv = (v == 0) ? s0 : sk;
                sum += cv * coeff[v * 8 + u] * cosf((2.0f * r + 1.0f) * v * PI / 16.0f);
            }
            tmp[r * 8 + u] = sum;
        }
    }
    // Inverse 1D DCT rows
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            float sum = 0.0f;
            for (int u = 0; u < 8; ++u) {
                float cu = (u == 0) ? s0 : sk;
                sum += cu * tmp[r * 8 + u] * cosf((2.0f * c + 1.0f) * u * PI / 16.0f);
            }
            y_rec[(by + r) * W + (bx + c)] = sum + 128.0f;
        }
    }
}
