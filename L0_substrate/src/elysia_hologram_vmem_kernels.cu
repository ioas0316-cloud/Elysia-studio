// ============================================================================
// Elysia L0 Native Virtual-Memory Hologram OS Device Kernels (Pure CUDA C++ -> NVRTC sm_61 PTX)
// Byte-exact match to 64B L1 cache-line OS mmap nodes & 8B CSR synapses.
// Executes directly on GTX 1060 via nvcuda.dll Driver API (ZERO Python / ZERO PyTorch overhead!).
// ============================================================================

typedef unsigned char      u8;
typedef short              i16;
typedef unsigned short     u16;
typedef int                i32;
typedef unsigned int       u32;
typedef unsigned long long u64;

#pragma pack(push, 1)
struct ElysiaNodeSlot64 {
    u64 bitmask;         // 8B (0): 64-bit structural Lock-and-Key mask
    i16 phase_q[8];      // 16B (8): 8D quantized rotor phase [-32767..32767]
    u32 edge_start;      // 4B (24): CSR start offset
    u32 edge_count;      // 4B (28): CSR out-degree
    u16 scale_mod;       // 2B (32): scale + modality
    i32 organ_slot;      // 4B (34): compiled executable organ slot (-1 if none)
    u64 ssd_offset;      // 8B (38): zero-copy SSD address pointer
    u32 mass_q;          // 4B (46): semantic mass
    u32 flags;           // 4B (50): reflection/revision counter
    u8  compartment_id;  // 1B (54): 0=EXT_KB, 1=SENSORY, 2=CORTEX, 3=MOTOR_ORGAN, 4=QUARANTINE, 5=LONG_TERM_INV, 6=VASCULAR_BUS
    u8  barrier_flags;   // 1B (55): bit0=BBB_PERMITTED, bit1=SELF_VERIFIED, bit2=FOLDED_ASSEMBLY, bit3=IS_RECEPTOR, bit4=DECAY_EXEMPT
    u16 fold_id;         // 2B (56): folded reusable component hierarchy ID (0=atomic/unfolded)
    u8  timescale_band;  // 1B (58): 0=T0_MS_REFLEX, 1=T1_S_SENSORIMOTOR, 2=T2_MIN_HUMORAL, 3=T3_LONG_STRUCTURAL
    u8  reserved[5];     // 5B (59): exact 64B cache-line alignment pad
};

struct ElysiaEdgeSlot8 {
    u32 dst_idx;       // 4B: target node slot index
    u16 weight_q;      // 2B: fixed-point conductance (1000 = 1.0)
    u16 rel_bits;      // 2B: [0..1] polarity(1=E,2=I,3=mod), [2..3] channel_type, [4..5] timescale_band, [6] crosses_bbb
};
#pragma pack(pop)

static const u32 CORE_STRUCT_MASK_LO =
    (1u << 1) | (1u << 2) | (1u << 3) | (1u << 22) | (1u << 28) | (1u << 30) | (1u << 31);
static const u32 ACTIVE_HOT_BIT_LO = (1u << 4);
static const u8  BARRIER_BBB_PERMITTED = 1u;

extern "C" __global__ void k_hologram_resonance_64b(
    const ElysiaNodeSlot64* __restrict__ d_nodes,
    i32 active_nodes,
    u32 q_lo,
    u32 q_hi,
    const float* __restrict__ d_q_phase,
    float* __restrict__ d_act,
    u32 allowed_comp_mask,
    u32 require_barrier_mask
) {
    i32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= active_nodes) return;

    ElysiaNodeSlot64 node = d_nodes[idx];

    // Physical compartment / Blood-Brain Barrier (BBB) gate directly in GPU registers:
    // Gated-out compartments (e.g., 131K ungrounded external_kb_pool rows) emit 0.0f
    // unless explicitly opened by allowed_comp_mask (CVO selective sampling).
    if (((allowed_comp_mask >> (node.compartment_id & 7u)) & 1u) == 0u) {
        d_act[idx] = 0.0f;
        return;
    }
    if ((node.barrier_flags & require_barrier_mask) != require_barrier_mask) {
        d_act[idx] = 0.0f;
        return;
    }

    u32 m_lo = (u32)(node.bitmask & 0xFFFFFFFFULL);
    u32 m_hi = (u32)((node.bitmask >> 32) & 0xFFFFFFFFULL);

    // Hardware single-instruction popcount (__popc) on GTX 1060 ALU!
    float and_lo = (float)__popc(m_lo & q_lo);
    float or_lo  = (float)__popc(m_lo | q_lo);
    float and_hi = (float)__popc(m_hi & q_hi);
    float or_hi  = (float)__popc(m_hi | q_hi);

    float jacc_lo = and_lo / (or_lo + 1.0f);
    float jacc_hi = and_hi / (or_hi + 1.0f);

    float ph_dot = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        ph_dot += ((float)node.phase_q[k] * (1.0f / 32767.0f)) * d_q_phase[k];
    }
    if (ph_dot < 0.0f) ph_dot = 0.0f;
    if (ph_dot > 1.0f) ph_dot = 1.0f;

    float is_hot   = ((m_lo & ACTIVE_HOT_BIT_LO) != 0u) ? 1.0f : 0.0f;
    float has_core = ((m_lo & CORE_STRUCT_MASK_LO) != 0u) ? 1.0f : 0.0f;

    // Lateral hub-degree inhibition: prevent stale high-degree hubs from drowning
    // freshly grounded cross-boundary nodes during parallel salience gating.
    float hub_inh = rsqrtf(1.0f + 0.08f * (float)node.edge_count);

    d_act[idx] = (jacc_lo * 4.5f + and_lo * 0.45f + jacc_hi * 2.2f + ph_dot * 1.4f)
               * (0.20f + 0.80f * is_hot)
               * (0.45f + 0.55f * has_core)
               * hub_inh;
}

extern "C" __global__ void k_hologram_csr_scatter(
    const ElysiaNodeSlot64* __restrict__ d_nodes,
    const ElysiaEdgeSlot8* __restrict__ d_edges,
    const float* __restrict__ d_act,
    float* __restrict__ d_prop,
    i32 active_nodes,
    float threshold,
    u32 allowed_comp_mask,
    float humoral_gain
) {
    i32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= active_nodes) return;

    float a = d_act[idx];
    if (a < threshold) return;

    ElysiaNodeSlot64 src = d_nodes[idx];
    if (((allowed_comp_mask >> (src.compartment_id & 7u)) & 1u) == 0u) return;

    u32 start = src.edge_start;
    u32 cnt   = src.edge_count;
    if (cnt == 0u) return;

    // Fan-out energy conservation + channel physics + BBB crossing + E/I polarity
    float fanout_norm = rsqrtf((float)cnt);
    for (u32 e = 0; e < cnt; ++e) {
        ElysiaEdgeSlot8 ed = d_edges[start + e];
        if (ed.dst_idx < (u32)active_nodes) {
            ElysiaNodeSlot64 dst = d_nodes[ed.dst_idx];
            if (((allowed_comp_mask >> (dst.compartment_id & 7u)) & 1u) == 0u) continue;

            u32 crosses_bbb = (ed.rel_bits >> 6) & 1u;
            if (crosses_bbb && ((src.barrier_flags & BARRIER_BBB_PERMITTED) == 0u) && ((dst.barrier_flags & BARRIER_BBB_PERMITTED) == 0u)) {
                continue;
            }

            u32 pol = ed.rel_bits & 3u;
            float sign = (pol == 2u) ? -0.35f : ((pol == 3u) ? 0.50f : 1.0f);

            u32 ch = (ed.rel_bits >> 2) & 3u;
            float ch_gain = 1.0f;
            if (ch == 1u) {
                // local_reflex: strong within same compartment/plexus, damped outside
                ch_gain = (src.compartment_id == dst.compartment_id) ? 1.25f : 0.45f;
            } else if (ch == 2u) {
                // humoral_broadcast: global circulatory gain (receptor-modulated)
                ch_gain = humoral_gain;
            } else if (ch == 3u) {
                // structural_coupling: damped cross-compartment tension (fascia/skeleton analog)
                ch_gain = 0.65f;
            }

            float w = (float)ed.weight_q * 0.001f;
            atomicAdd(&d_prop[ed.dst_idx], sign * ch_gain * a * w * fanout_norm * 0.28f);
        }
    }
}

extern "C" __global__ void k_hologram_merge_wave(
    float* __restrict__ d_act,
    float* __restrict__ d_prop,
    i32 active_nodes
) {
    i32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= active_nodes) return;
    float p = d_prop[idx];
    if (p != 0.0f) {
        d_act[idx] += tanhf(p) * 2.2f;
        d_prop[idx] = 0.0f;
    }
}

extern "C" __global__ void k_hologram_block_reduce_peaks(
    const ElysiaNodeSlot64* __restrict__ d_nodes,
    const float* __restrict__ d_act,
    i32 active_nodes,
    float* __restrict__ d_blk_max_val,
    i32* __restrict__ d_blk_max_idx,
    float* __restrict__ d_org_max_val,
    i32* __restrict__ d_org_max_idx
) {
    __shared__ float s_val[256];
    __shared__ i32   s_idx[256];
    __shared__ u32   s_pri[256];
    __shared__ float s_oval[256];
    __shared__ i32   s_oidx[256];

    int tid = threadIdx.x;
    i32 idx = blockIdx.x * blockDim.x + tid;

    float v = -1e9f;
    i32   vi = -1;
    u32   pri = 0u;
    float ov = -1e9f;
    i32   ovi = -1;

    if (idx < active_nodes) {
        ElysiaNodeSlot64 node = d_nodes[idx];
        v = d_act[idx];
        vi = idx;
        // Deterministic structural tie-break priority: BBB-permitted, core cortex/long-term,
        // and higher semantic mass beat stale low-rowid legacy rows on exact float ties.
        pri = ((node.barrier_flags & BARRIER_BBB_PERMITTED) ? 100000u : 0u)
            + ((node.compartment_id == 2u || node.compartment_id == 5u) ? 50000u : 0u)
            + ((node.compartment_id == 3u) ? 35000u : 0u)
            + (node.mass_q < 30000u ? node.mass_q : 30000u);
        if (node.organ_slot >= 0) {
            ov = v;
            ovi = idx;
        }
    }
    s_val[tid] = v;
    s_idx[tid] = vi;
    s_pri[tid] = pri;
    s_oval[tid] = ov;
    s_oidx[tid] = ovi;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float rval = s_val[tid + stride];
            float lval = s_val[tid];
            bool take_r = (rval > lval + 1e-6f)
                       || (fabsf(rval - lval) <= 1e-6f && s_pri[tid + stride] > s_pri[tid]);
            if (take_r) {
                s_val[tid] = rval;
                s_idx[tid] = s_idx[tid + stride];
                s_pri[tid] = s_pri[tid + stride];
            }
            if (s_oval[tid + stride] > s_oval[tid]) {
                s_oval[tid] = s_oval[tid + stride];
                s_oidx[tid] = s_oidx[tid + stride];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_blk_max_val[blockIdx.x] = s_val[0];
        d_blk_max_idx[blockIdx.x] = s_idx[0];
        d_org_max_val[blockIdx.x] = s_oval[0];
        d_org_max_idx[blockIdx.x] = s_oidx[0];
    }
}

extern "C" __global__ void k_hologram_o1_reinforce_slot(
    ElysiaNodeSlot64* __restrict__ d_nodes,
    i32 slot_idx,
    u32 mass_delta,
    u32 flag_delta
) {
    if (threadIdx.x == 0 && blockIdx.x == 0 && slot_idx >= 0) {
        d_nodes[slot_idx].mass_q += mass_delta;
        d_nodes[slot_idx].flags  += flag_delta;
    }
}

// ============================================================================
// Dynamic Tsodyks-Markram STP/LTP + 3-Branch Dendritic Scatter (Basal/Apical/Lateral)
// Replaces static single-number weight_q + flat single-basket atomicAdd!
//   u[e]   : short-term facilitation utilization (ms~s, rises on spike, decays tau_f)
//   x[e]   : short-term vesicle resource (ms~s, depletes by u*x on spike, recovers tau_d)
//   ltp[e] : slow accumulated structural trace (h~life, persisted across ticks)
//   basal  : bottom-up sensory / fast local drive
//   apical : top-down predictive / long-term / slower-timescale context drive
//   lateral: horizontal same-scale associative / structural coupling
// ============================================================================
extern "C" __global__ void k_dendritic_stp_scatter(
    const ElysiaNodeSlot64* __restrict__ d_nodes,
    const ElysiaEdgeSlot8* __restrict__ d_edges,
    const float* __restrict__ d_src_act,
    float* __restrict__ d_stp_u,
    float* __restrict__ d_stp_x,
    float* __restrict__ d_stp_ltp,
    float* __restrict__ d_basal,
    float* __restrict__ d_apical,
    float* __restrict__ d_lateral,
    i32 active_nodes,
    float threshold,
    u32 allowed_comp_mask,
    float humoral_gain,
    float dt_sec
) {
    i32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= active_nodes) return;

    float a = d_src_act[idx];
    ElysiaNodeSlot64 src = d_nodes[idx];
    if (((allowed_comp_mask >> (src.compartment_id & 7u)) & 1u) == 0u) return;

    u32 start = src.edge_start;
    u32 cnt   = src.edge_count;
    if (cnt == 0u) return;

    bool fired = (a >= threshold);
    float fanout_norm = rsqrtf((float)cnt);
    float decay_u = expf(-dt_sec * 1.4f);   // tau_f ~ 0.7s
    float rec_x   = 1.0f - expf(-dt_sec * 2.0f); // tau_d ~ 0.5s
    const float U0 = 0.25f;

    for (u32 e = 0; e < cnt; ++e) {
        u32 eidx = start + e;
        ElysiaEdgeSlot8 ed = d_edges[eidx];
        float u = d_stp_u[eidx];
        float x = d_stp_x[eidx];
        float ltp = d_stp_ltp[eidx];

        // Passive recovery between spikes
        u = U0 + (u - U0) * decay_u;
        x = x + (1.0f - x) * rec_x;

        if (fired && ed.dst_idx < (u32)active_nodes) {
            ElysiaNodeSlot64 dst = d_nodes[ed.dst_idx];
            if (((allowed_comp_mask >> (dst.compartment_id & 7u)) & 1u) != 0u) {
                u32 crosses_bbb = (ed.rel_bits >> 6) & 1u;
                if (!(crosses_bbb && ((src.barrier_flags & BARRIER_BBB_PERMITTED) == 0u) && ((dst.barrier_flags & BARRIER_BBB_PERMITTED) == 0u))) {
                    // Spike arrival triggers facilitation + vesicle release!
                    float u_next = u + U0 * (1.0f - u);
                    float release = u_next * x;
                    float x_next = x - release;
                    if (x_next < 0.05f) x_next = 0.05f;
                    u = u_next;
                    x = x_next;

                    // Slow long-term structural trace accumulates from sustained co-active drive
                    float dst_pre = d_src_act[ed.dst_idx];
                    if (dst_pre >= threshold * 0.6f) {
                        ltp += 0.008f * tanhf(a * dst_pre);
                        if (ltp > 0.75f) ltp = 0.75f;
                    }

                    u32 pol = ed.rel_bits & 3u;
                    float sign = (pol == 2u) ? -0.35f : ((pol == 3u) ? 0.50f : 1.0f);
                    u32 ch = (ed.rel_bits >> 2) & 3u;
                    float ch_gain = (ch == 2u) ? humoral_gain : ((ch == 1u) ? ((src.compartment_id == dst.compartment_id) ? 1.25f : 0.45f) : ((ch == 3u) ? 0.70f : 1.0f));
                    float w_eff = ((float)ed.weight_q * 0.001f) * (1.0f + ltp) * (release * 3.2f);
                    float msg = sign * ch_gain * a * w_eff * fanout_norm * 0.24f;

                    // Route into distinct dendritic branch compartment (NO single-basket flat sum!)
                    bool is_apical = (src.compartment_id == 5u || ch == 2u || src.timescale_band > dst.timescale_band);
                    bool is_basal  = (src.compartment_id == 1u || ch == 0u || src.timescale_band < dst.timescale_band);
                    if (is_apical) {
                        atomicAdd(&d_apical[ed.dst_idx], msg);
                    } else if (is_basal) {
                        atomicAdd(&d_basal[ed.dst_idx], msg);
                    } else {
                        atomicAdd(&d_lateral[ed.dst_idx], msg);
                    }
                }
            }
        }
        d_stp_u[eidx]   = u;
        d_stp_x[eidx]   = x;
        d_stp_ltp[eidx] = ltp;
    }
}

// ============================================================================
// 6-Layer Predictive-Coding + 3-Branch Dendritic BAC Coincidence + PV/SOM Inhibition
//   L4   : Bottom-up thalamic/sensory drive (gated by BBB compartment mask)
//   L2/3 : Superficial pyramidal unit integrating basal + apical BAC coincidence + lateral
//   L5   : Deep pyramidal predictive output (slowed by semantic mass_q inertia)
//   L6   : Slowest corticothalamic modulatory gain
//   Inh  : PV/SOM GABAergic interneuron pool (local excess + gentle homeostatic tone)
// ============================================================================
extern "C" __global__ void k_cortical_6layer_step(
    const ElysiaNodeSlot64* __restrict__ d_nodes,
    const float* __restrict__ d_l4,
    float* __restrict__ d_l23,
    float* __restrict__ d_l5,
    float* __restrict__ d_l6,
    float* __restrict__ d_inh,
    float* __restrict__ d_basal,
    float* __restrict__ d_apical,
    float* __restrict__ d_lateral,
    float* __restrict__ d_pe_abs,
    u32* __restrict__ d_bac_flag,
    i32 active_nodes,
    u32 allowed_comp_mask,
    float global_inh_drive
) {
    i32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= active_nodes) return;

    ElysiaNodeSlot64 node = d_nodes[idx];
    if (((allowed_comp_mask >> (node.compartment_id & 7u)) & 1u) == 0u) {
        d_l23[idx] = 0.0f;
        d_pe_abs[idx] = 0.0f;
        d_basal[idx] = 0.0f;
        d_apical[idx] = 0.0f;
        d_lateral[idx] = 0.0f;
        d_bac_flag[idx] = 0u;
        return;
    }

    float ts_scale = (node.timescale_band == 0u) ? 1.0f :
                     ((node.timescale_band == 1u) ? 0.65f :
                     ((node.timescale_band == 2u) ? 0.42f : 0.28f));
    float mass_inertia = 1.0f / (1.0f + 0.0012f * (float)node.mass_q);

    float l4_in   = d_l4[idx];
    float l23     = d_l23[idx];
    float l5      = d_l5[idx];
    float l6      = d_l6[idx];
    float inh     = d_inh[idx];
    float basal   = d_basal[idx];
    float apical  = d_apical[idx];
    float lateral = d_lateral[idx];

    // Nonlinear Larkum-style BAC coincidence amplification ONLY when basal & apical align!
    float total_basal = l4_in + 0.35f * tanhf(basal);
    float total_apical = 0.45f * tanhf(apical) + 0.20f * tanhf(l5);
    bool bac_hit = (total_basal > 0.15f && apical > 0.02f);
    float bac_gain = bac_hit ? (1.0f + 0.75f * tanhf(total_basal * apical * 2.5f)) : 1.0f;

    float l6_gain = 0.85f + 0.30f * tanhf(l6);
    float pe = l6_gain * total_basal - l5;

    float drive_23 = bac_gain * (pe + 0.25f * total_apical) + 0.28f * tanhf(lateral) - (0.55f * inh + global_inh_drive);
    float l23_new = (1.0f - 0.35f * ts_scale) * l23 + (0.35f * ts_scale) * drive_23;
    if (l23_new < -2.0f) l23_new = -2.0f;
    if (l23_new >  4.0f) l23_new =  4.0f;

    float eta_l5 = (0.30f + 0.25f * mass_inertia) * (0.55f + 0.45f * ts_scale);
    float l5_new = l5 + eta_l5 * (l6_gain * total_basal - l5 + 0.15f * tanhf(l23_new));
    float l6_new = 0.92f * l6 + 0.08f * tanhf(fabsf(l23_new));

    float exc_excess = (l23_new > 0.12f) ? (l23_new - 0.12f) : 0.0f;
    float inh_new = 0.72f * inh + 0.28f * (exc_excess + (l4_in > 0.05f ? global_inh_drive : 0.0f));

    d_l23[idx] = l23_new;
    d_l5[idx]  = l5_new;
    d_l6[idx]  = l6_new;
    d_inh[idx] = inh_new;
    d_pe_abs[idx] = fabsf(pe);
    d_bac_flag[idx] = bac_hit ? 1u : 0u;
    d_basal[idx] = 0.0f;
    d_apical[idx] = 0.0f;
    d_lateral[idx] = 0.0f;
}

extern "C" __global__ void k_cortical_ei_stats(
    const float* __restrict__ d_l23,
    const float* __restrict__ d_inh,
    const float* __restrict__ d_pe_abs,
    const u32* __restrict__ d_bac_flag,
    i32 active_nodes,
    u32* __restrict__ d_blk_exc,
    u32* __restrict__ d_blk_inh,
    u32* __restrict__ d_blk_bac,
    float* __restrict__ d_blk_pe
) {
    __shared__ u32   s_exc[256];
    __shared__ u32   s_inh[256];
    __shared__ u32   s_bac[256];
    __shared__ float s_pe[256];

    int tid = threadIdx.x;
    i32 idx = blockIdx.x * blockDim.x + tid;

    u32 e_flag = 0u;
    u32 i_flag = 0u;
    u32 b_flag = 0u;
    float pe_v = 0.0f;
    if (idx < active_nodes) {
        float l23 = d_l23[idx];
        float inh = d_inh[idx];
        if (l23 > 0.05f) e_flag = 1u;
        else if (inh > 0.03f) i_flag = 1u;
        b_flag = d_bac_flag[idx];
        pe_v = d_pe_abs[idx];
    }
    s_exc[tid] = e_flag;
    s_inh[tid] = i_flag;
    s_bac[tid] = b_flag;
    s_pe[tid]  = pe_v;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_exc[tid] += s_exc[tid + stride];
            s_inh[tid] += s_inh[tid + stride];
            s_bac[tid] += s_bac[tid + stride];
            s_pe[tid]  += s_pe[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        d_blk_exc[blockIdx.x] = s_exc[0];
        d_blk_inh[blockIdx.x] = s_inh[0];
        d_blk_bac[blockIdx.x] = s_bac[0];
        d_blk_pe[blockIdx.x]  = s_pe[0];
    }
}
