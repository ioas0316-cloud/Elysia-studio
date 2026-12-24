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
    u16 rel_bits;      // 2B: [0..1] polarity(1=E,2=I,3=mod), [2..3] channel_type, [4..5] timescale_band,
                       //     [6] crosses_bbb, [7] is_reverse, [8] is_vague_assoc, [9..11] rel_class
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
    const float* __restrict__ d_theta_exc,
    float* __restrict__ d_stp_u,
    float* __restrict__ d_stp_x,
    float* __restrict__ d_stp_ltp,
    float* __restrict__ d_basal,
    float* __restrict__ d_apical,
    float* __restrict__ d_lateral,
    i32 active_nodes,
    u32 allowed_comp_mask,
    float humoral_gain,
    float dt_sec,
    u32 edge_flow_flags,
    float neuromod_gain
) {
    i32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= active_nodes) return;

    float a = d_src_act[idx];
    ElysiaNodeSlot64 src = d_nodes[idx];
    if (((allowed_comp_mask >> (src.compartment_id & 7u)) & 1u) == 0u) return;

    u32 start = src.edge_start;
    u32 cnt   = src.edge_count;
    if (cnt == 0u) return;

    // edge_flow_flags: bit0=allow_vague_assoc (relates_to_concept), bit1=allow_reverse
    bool allow_vague   = ((edge_flow_flags & 1u) != 0u);
    bool allow_reverse = ((edge_flow_flags & 2u) != 0u);

    // Spike gate driven strictly by THIS NODE's own plastic threshold d_theta_exc[idx]!
    float src_thr = d_theta_exc[idx];
    bool fired = (a >= src_thr);
    float decay_u = expf(-dt_sec * 1.4f);   // tau_f ~ 0.7s
    float rec_x   = 1.0f - expf(-dt_sec * 2.0f); // tau_d ~ 0.5s
    const float U0 = 0.25f;

    // Count effective allowed outgoing edges so filtered noise (e.g. 53 relates_to_concept backlinks)
    // does NOT crush fan-out normalization of real typed scale/causal edges!
    u32 cnt_eff = 0u;
    if (fired) {
        for (u32 e = 0; e < cnt; ++e) {
            ElysiaEdgeSlot8 ed = d_edges[start + e];
            if (ed.dst_idx >= (u32)active_nodes) continue;
            u32 is_rev   = (ed.rel_bits >> 7) & 1u;
            u32 is_vague = (ed.rel_bits >> 8) & 1u;
            if (is_vague && !allow_vague) continue;
            if (is_rev && !allow_reverse) continue;
            ElysiaNodeSlot64 dst = d_nodes[ed.dst_idx];
            if (((allowed_comp_mask >> (dst.compartment_id & 7u)) & 1u) == 0u) continue;
            u32 crosses_bbb = (ed.rel_bits >> 6) & 1u;
            if (crosses_bbb && ((src.barrier_flags & BARRIER_BBB_PERMITTED) == 0u) && ((dst.barrier_flags & BARRIER_BBB_PERMITTED) == 0u)) continue;
            cnt_eff++;
        }
    }
    float fanout_norm = rsqrtf((float)(cnt_eff > 0u ? cnt_eff : 1u));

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
            u32 is_rev    = (ed.rel_bits >> 7) & 1u;
            u32 is_vague  = (ed.rel_bits >> 8) & 1u;
            u32 rel_class = (ed.rel_bits >> 9) & 7u;
            if ((is_vague && !allow_vague) || (is_rev && !allow_reverse)) {
                d_stp_u[eidx] = u;
                d_stp_x[eidx] = x;
                continue;
            }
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

                    // Slow long-term structural trace driven by DST node's own plastic threshold
                    // AND global top-down neuromodulatory value gate (neuromod_gain from Asang)!
                    float nm_eff = fminf(fmaxf(neuromod_gain, 0.25f), 3.0f);
                    float dst_pre = d_src_act[ed.dst_idx];
                    float dst_thr = d_theta_exc[ed.dst_idx];
                    if (dst_pre >= dst_thr * 0.6f) {
                        ltp += 0.008f * nm_eff * tanhf(a * dst_pre);
                        if (ltp > 0.75f) ltp = 0.75f;
                    }

                    u32 pol = ed.rel_bits & 3u;
                    float sign = (pol == 2u) ? -0.35f : ((pol == 3u) ? 0.50f : 1.0f);
                    u32 ch = (ed.rel_bits >> 2) & 3u;
                    float ch_gain = (ch == 2u) ? humoral_gain : ((ch == 1u) ? ((src.compartment_id == dst.compartment_id) ? 1.25f : 0.45f) : ((ch == 3u) ? 0.78f : 1.0f));
                    // Directional relational momentum: forward > reverse; typed causal/scale > vague association
                    float dir_gain = is_rev ? 0.58f : 1.0f;
                    float rel_gain = (rel_class >= 1u && rel_class <= 3u) ? 1.40f :
                                     ((rel_class == 4u || rel_class == 5u) ? 1.15f :
                                     ((rel_class == 6u) ? 1.00f : (is_vague ? 0.22f : 0.85f)));
                    float w_eff = ((float)ed.weight_q * 0.001f) * (1.0f + ltp) * (release * 3.2f);
                    float msg = sign * ch_gain * dir_gain * rel_gain * a * w_eff * fanout_norm * 3.2f;

                    // Route using actual typed relational direction + REAL scale_mod depth (src_scale vs dst_scale)!
                    //   basal  : bottom-up (src_scale < dst_scale or forward scale/sensory/causal)
                    //   apical : top-down (src_scale > dst_scale or reverse higher-scale return)
                    //   lateral: horizontal same-scale definitional/associative coupling
                    u32 src_scale = (u32)(src.scale_mod & 0xFFu);
                    u32 dst_scale = (u32)(dst.scale_mod & 0xFFu);
                    float fold_bridge = (src.fold_id != 0u && dst.fold_id != 0u && src.fold_id != dst.fold_id) ? 1.15f : 1.0f;
                    msg *= fold_bridge;
                    bool is_apical = (src_scale > dst_scale && rel_class >= 1u && rel_class <= 5u)
                                  || (is_rev != 0u && rel_class >= 1u && rel_class <= 5u)
                                  || (src.compartment_id == 5u || ch == 2u || src.timescale_band > dst.timescale_band);
                    bool is_basal  = (src_scale < dst_scale && rel_class >= 1u && rel_class <= 5u)
                                  || (is_rev == 0u && (rel_class >= 1u && rel_class <= 3u))
                                  || (src.compartment_id == 1u || ch == 0u || src.timescale_band < dst.timescale_band);
                    if (is_basal && !is_apical) {
                        atomicAdd(&d_basal[ed.dst_idx], msg);
                    } else if (is_apical) {
                        atomicAdd(&d_apical[ed.dst_idx], msg);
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
//   Plastic Grammar (per-node persistent VRAM state — replaces fixed compile-time rules!):
//     d_theta_exc  : homeostatic firing/excess threshold (adapts from node firing history)
//     d_theta_bac  : Larkum BAC apical-basal coincidence gate (adapts from BAC/PE history)
//     d_gain_adapt : intrinsic sensory/predictive gain (adapts from prediction error tension)
//     d_inh_tau    : inhibitory memory retention rate (adapts from local E/I balance)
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
    float* __restrict__ d_theta_exc,
    float* __restrict__ d_theta_bac,
    float* __restrict__ d_gain_adapt,
    float* __restrict__ d_inh_tau,
    i32 active_nodes,
    u32 allowed_comp_mask,
    float global_inh_drive,
    float* __restrict__ d_l23_peak,
    u32* __restrict__ d_first_tick,
    u32 cur_step,
    float neuromod_gain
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

    float l4_in      = d_l4[idx];
    float l23        = d_l23[idx];
    float l5         = d_l5[idx];
    float l6         = d_l6[idx];
    float inh        = d_inh[idx];
    float basal      = d_basal[idx];
    float apical     = d_apical[idx];
    float lateral    = d_lateral[idx];
    float theta_exc  = d_theta_exc[idx];
    float theta_bac  = d_theta_bac[idx];
    float gain_adapt = d_gain_adapt[idx];
    float inh_tau    = d_inh_tau[idx];

    // Nonlinear Larkum-style BAC coincidence gated by THIS NODE's plastic theta_bac!
    float total_basal = l4_in + 0.85f * tanhf(basal);
    float total_apical = 0.65f * tanhf(apical) + 0.20f * tanhf(l5);
    float apical_gate = 0.133f * theta_bac; // scales smoothly with node's own BAC threshold (~0.02 when theta_bac=0.15)
    bool bac_hit = (total_basal > theta_bac && apical > apical_gate);
    float bac_gain = bac_hit ? (1.0f + 0.75f * tanhf(total_basal * apical * 2.5f)) : 1.0f;

    // Predictive gain & error modulated by THIS NODE's plastic gain_adapt!
    float l6_gain = gain_adapt * (0.85f + 0.30f * tanhf(l6));
    float pe = l6_gain * total_basal - l5;
    float pe_abs = fabsf(pe);

    // Apply global inhibitory competition ONLY to engaged/active nodes so silent cortex stays at 0.0f
    // instead of uniformly drifting negative and choking single-seed relational waves!
    bool engaged = (l4_in > 0.01f || fabsf(basal) > 1e-4f || fabsf(apical) > 1e-4f || fabsf(lateral) > 1e-4f || fabsf(l23) > 1e-4f);
    if (!engaged) {
        d_pe_abs[idx] = 0.0f;
        d_bac_flag[idx] = 0u;
        d_basal[idx] = 0.0f;
        d_apical[idx] = 0.0f;
        d_lateral[idx] = 0.0f;
        return;
    }
    float gi_eff = (l23 > 0.05f) ? global_inh_drive : 0.0f;
    float drive_23 = bac_gain * (pe + 0.45f * total_apical) + 0.85f * tanhf(lateral) - (0.55f * inh + gi_eff);
    float l23_new = (1.0f - 0.35f * ts_scale) * l23 + (0.35f * ts_scale) * drive_23;
    if (l23_new < -2.0f) l23_new = -2.0f;
    if (l23_new >  4.0f) l23_new =  4.0f;

    float eta_l5 = (0.30f + 0.25f * mass_inertia) * (0.55f + 0.45f * ts_scale);
    float l5_new = l5 + eta_l5 * (l6_gain * total_basal - l5 + 0.15f * tanhf(l23_new));
    float l6_new = 0.92f * l6 + 0.08f * tanhf(fabsf(l23_new));

    // Excess excitation & inhibitory retention driven by THIS NODE's plastic theta_exc & inh_tau!
    float exc_excess = (l23_new > theta_exc) ? (l23_new - theta_exc) : 0.0f;
    float inh_new = inh_tau * inh + (1.0f - inh_tau) * (exc_excess + (l4_in > 0.05f ? global_inh_drive : 0.0f));

    // === SELF-MODIFYING PER-NODE GRAMMAR UPDATE (modulated globally by Asang neuromod_gain!) ===
    float nm_eff = fminf(fmaxf(neuromod_gain, 0.25f), 3.0f);
    float plast_eta = 0.015f * nm_eff * (0.4f + 0.6f * mass_inertia) * ts_scale;
    // Intrinsic excitability homeostasis: sustained excess raises theta_exc; quiet gently sensitizes
    float d_te = plast_eta * ((l23_new > theta_exc) ? (0.45f * (l23_new - theta_exc)) : -0.04f);
    theta_exc = theta_exc + d_te;
    if (theta_exc < 0.03f) theta_exc = 0.03f;
    if (theta_exc > 0.85f) theta_exc = 0.85f;
    // BAC gate tuning: sustained unpredicted error opens gate; repeated coincidence sharpens it
    float d_tb = plast_eta * (bac_hit ? 0.18f : ((pe_abs > 0.08f) ? -0.22f * tanhf(pe_abs) : 0.0f));
    theta_bac = theta_bac + d_tb;
    if (theta_bac < 0.04f) theta_bac = 0.04f;
    if (theta_bac > 0.70f) theta_bac = 0.70f;
    // Predictive gain adaptation: persistent prediction error raises sensitivity; calm relaxes toward 1.0
    float d_gn = plast_eta * ((pe_abs > 0.06f) ? 0.30f * tanhf(pe_abs) : 0.05f * (1.0f - gain_adapt));
    gain_adapt = gain_adapt + d_gn;
    if (gain_adapt < 0.45f) gain_adapt = 0.45f;
    if (gain_adapt > 2.20f) gain_adapt = 2.20f;
    // Inhibitory retention adaptation: chronic E>I lengthens retention; chronic I>E relaxes
    float ei_imbal = tanhf(exc_excess - inh_new);
    float d_it = plast_eta * 0.25f * ei_imbal;
    inh_tau = inh_tau + d_it;
    if (inh_tau < 0.45f) inh_tau = 0.45f;
    if (inh_tau > 0.90f) inh_tau = 0.90f;

    d_l23[idx]        = l23_new;
    if (l23_new > d_l23_peak[idx]) {
        d_l23_peak[idx] = l23_new;
    }
    if (l23_new > 1e-4f && d_first_tick[idx] == 0u) {
        d_first_tick[idx] = cur_step;
    }
    d_l5[idx]         = l5_new;
    d_l6[idx]         = l6_new;
    d_inh[idx]        = inh_new;
    d_pe_abs[idx]     = pe_abs;
    d_bac_flag[idx]   = bac_hit ? 1u : 0u;
    d_theta_exc[idx]  = theta_exc;
    d_theta_bac[idx]  = theta_bac;
    d_gain_adapt[idx] = gain_adapt;
    d_inh_tau[idx]    = inh_tau;
    d_basal[idx]      = 0.0f;
    d_apical[idx]     = 0.0f;
    d_lateral[idx]    = 0.0f;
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

// ============================================================================
// Hierarchical Scale-Fold Coordinate Jump (O(1) Macro Jump -> Parallel Micro Unfold)
// Uses ElysiaNodeSlot64.fold_id & scale_mod directly in GPU registers so moving
// between two distant domains collapses flat N-hop CSR walks into 1-2 coarse
// fold coordinate jumps + a single microsecond parallel unfold on GTX 1060!
// ============================================================================
extern "C" __global__ void k_scale_fold_coordinate_jump(
    const ElysiaNodeSlot64* __restrict__ d_nodes,
    i32 active_nodes,
    u32 target_fold_id,
    i32 target_scale,
    u32 src_lo,
    u32 src_hi,
    const float* __restrict__ d_src_phase,
    u32* __restrict__ d_match_count,
    float* __restrict__ d_fold_act
) {
    i32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= active_nodes) return;

    ElysiaNodeSlot64 node = d_nodes[idx];
    if ((u32)node.fold_id != target_fold_id) {
        d_fold_act[idx] = 0.0f;
        return;
    }
    if (target_scale >= 0 && (i32)(node.scale_mod & 0xFFu) != target_scale) {
        d_fold_act[idx] = 0.0f;
        return;
    }

    u32 m_lo = (u32)(node.bitmask & 0xFFFFFFFFULL);
    u32 m_hi = (u32)((node.bitmask >> 32) & 0xFFFFFFFFULL);
    float j_lo = (float)__popc(m_lo & src_lo) / ((float)__popc(m_lo | src_lo) + 1.0f);
    float j_hi = (float)__popc(m_hi & src_hi) / ((float)__popc(m_hi | src_hi) + 1.0f);
    float ph_res = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        ph_res += ((float)node.phase_q[k] * (1.0f / 32767.0f)) * d_src_phase[k];
    }
    if (ph_res < 0.0f) ph_res = 0.0f;
    if (ph_res > 1.0f) ph_res = 1.0f;
    float mass_w = log1pf((float)node.mass_q) * 0.10f;
    d_fold_act[idx] = 0.10f + j_lo * 1.2f + j_hi * 0.8f + ph_res * 1.0f + mass_w;
    atomicAdd(d_match_count, 1u);
}
