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
    u64 bitmask;       // 8B: 64-bit structural Lock-and-Key mask
    i16 phase_q[8];    // 16B: 8D quantized rotor phase [-32767..32767]
    u32 edge_start;    // 4B: CSR start offset
    u32 edge_count;    // 4B: CSR out-degree
    u16 scale_mod;     // 2B: scale + modality
    i32 organ_slot;    // 4B: compiled executable organ slot (-1 if none)
    u64 ssd_offset;    // 8B: zero-copy SSD address pointer
    u32 mass_q;        // 4B: semantic mass
    u32 flags;         // 4B: reflection/revision counter
    u8  reserved[10];  // 10B: exact 64B cache-line alignment pad
};

struct ElysiaEdgeSlot8 {
    u32 dst_idx;       // 4B: target node slot index
    u16 weight_q;      // 2B: fixed-point conductance (1000 = 1.0)
    u16 rel_bits;      // 2B: relation polarity bitflags
};
#pragma pack(pop)

static const u32 CORE_STRUCT_MASK_LO =
    (1u << 1) | (1u << 2) | (1u << 3) | (1u << 22) | (1u << 28) | (1u << 30) | (1u << 31);
static const u32 ACTIVE_HOT_BIT_LO = (1u << 4);

extern "C" __global__ void k_hologram_resonance_64b(
    const ElysiaNodeSlot64* __restrict__ d_nodes,
    i32 active_nodes,
    u32 q_lo,
    u32 q_hi,
    const float* __restrict__ d_q_phase,
    float* __restrict__ d_act
) {
    i32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= active_nodes) return;

    ElysiaNodeSlot64 node = d_nodes[idx];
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

    d_act[idx] = (jacc_lo * 4.5f + and_lo * 0.45f + jacc_hi * 2.2f + ph_dot * 1.4f)
               * (0.20f + 0.80f * is_hot)
               * (0.45f + 0.55f * has_core);
}

extern "C" __global__ void k_hologram_csr_scatter(
    const ElysiaNodeSlot64* __restrict__ d_nodes,
    const ElysiaEdgeSlot8* __restrict__ d_edges,
    const float* __restrict__ d_act,
    float* __restrict__ d_prop,
    i32 active_nodes,
    float threshold
) {
    i32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= active_nodes) return;

    float a = d_act[idx];
    if (a < threshold) return;

    u32 start = d_nodes[idx].edge_start;
    u32 cnt   = d_nodes[idx].edge_count;
    for (u32 e = 0; e < cnt; ++e) {
        ElysiaEdgeSlot8 ed = d_edges[start + e];
        if (ed.dst_idx < (u32)active_nodes) {
            float w = (float)ed.weight_q * 0.001f;
            atomicAdd(&d_prop[ed.dst_idx], a * w * 0.22f);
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
    __shared__ float s_oval[256];
    __shared__ i32   s_oidx[256];

    int tid = threadIdx.x;
    i32 idx = blockIdx.x * blockDim.x + tid;

    float v = -1e9f;
    i32   vi = -1;
    float ov = -1e9f;
    i32   ovi = -1;

    if (idx < active_nodes) {
        v = d_act[idx];
        vi = idx;
        if (d_nodes[idx].organ_slot >= 0) {
            ov = v;
            ovi = idx;
        }
    }
    s_val[tid] = v;
    s_idx[tid] = vi;
    s_oval[tid] = ov;
    s_oidx[tid] = ovi;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_val[tid + stride] > s_val[tid]) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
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
