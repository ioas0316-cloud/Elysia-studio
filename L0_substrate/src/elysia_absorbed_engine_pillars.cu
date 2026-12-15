// Autonomously absorbed by Elysia (Tier-1 Engine Pillars: Jolt BroadPhase + XPBD + Three.js SkinnedMesh)
struct BVHNode {
    float min_x, min_y, min_z;
    float max_x, max_y, max_z;
    int left_child, right_child;
};

struct SkinnedMesh {
    int vertex_count;
    int bone_count;
};

__device__ __forceinline__ int broadphase_aabb_overlap(
    const float* bmin, const float* bmax, int i, int j
) {
    int i3 = i * 3, j3 = j * 3;
    return (bmin[i3] <= bmax[j3] && bmax[i3] >= bmin[j3] &&
            bmin[i3+1] <= bmax[j3+1] && bmax[i3+1] >= bmin[j3+1] &&
            bmin[i3+2] <= bmax[j3+2] && bmax[i3+2] >= bmin[j3+2]) ? 1 : 0;
}

extern "C" __global__ void k_broadphase_aabb_cull(
    const float* bmin, const float* bmax, int* overlap_counts, int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int cnt = 0;
    for (int j = 0; j < N; ++j) {
        if (j != i) cnt += broadphase_aabb_overlap(bmin, bmax, i, j);
    }
    overlap_counts[i] = cnt;
}

__device__ __forceinline__ void solvePosition(
    float ax, float ay, float az, float bx, float by, float bz,
    float wA, float wB, float restLen, float alpha_tilde,
    float* out_ax, float* out_ay, float* out_az,
    float* out_bx, float* out_by, float* out_bz
) {
    float dx = bx - ax, dy = by - ay, dz = bz - az;
    float dist = sqrtf(dx*dx + dy*dy + dz*dz + 1e-12f);
    float C = dist - restLen;
    float w_sum = wA + wB + alpha_tilde;
    float dlambda = -C / fmaxf(w_sum, 1e-8f);
    float nx = dx / dist, ny = dy / dist, nz = dz / dist;
    *out_ax = ax - wA * dlambda * nx;
    *out_ay = ay - wA * dlambda * ny;
    *out_az = az - wA * dlambda * nz;
    *out_bx = bx + wB * dlambda * nx;
    *out_by = by + wB * dlambda * ny;
    *out_bz = bz + wB * dlambda * nz;
}

__device__ __forceinline__ void solveVelocity(
    float vx, float vy, float vz, float damping, float* ovx, float* ovy, float* ovz
) {
    *ovx = vx * damping; *ovy = vy * damping; *ovz = vz * damping;
}

extern "C" __global__ void k_xpbd_distance_constraints(
    const float* posA, const float* posB, const float* wA, const float* wB,
    const float* restLen, float alpha_tilde,
    float* outA, float* outB, int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int i3 = i * 3;
    solvePosition(
        posA[i3], posA[i3+1], posA[i3+2],
        posB[i3], posB[i3+1], posB[i3+2],
        wA[i], wB[i], restLen[i], alpha_tilde,
        &outA[i3], &outA[i3+1], &outA[i3+2],
        &outB[i3], &outB[i3+1], &outB[i3+2]
    );
}

__device__ __forceinline__ void skinVertex(
    float vx, float vy, float vz,
    const float* boneMats16, int b0, int b1, float wt0, float wt1,
    float* ox, float* oy, float* oz
) {
    const float* m0 = boneMats16 + b0 * 16;
    const float* m1 = boneMats16 + b1 * 16;
    float x0 = m0[0]*vx + m0[1]*vy + m0[2]*vz + m0[3];
    float y0 = m0[4]*vx + m0[5]*vy + m0[6]*vz + m0[7];
    float z0 = m0[8]*vx + m0[9]*vy + m0[10]*vz + m0[11];
    float x1 = m1[0]*vx + m1[1]*vy + m1[2]*vz + m1[3];
    float y1 = m1[4]*vx + m1[5]*vy + m1[6]*vz + m1[7];
    float z1 = m1[8]*vx + m1[9]*vy + m1[10]*vz + m1[11];
    *ox = wt0 * x0 + wt1 * x1;
    *oy = wt0 * y0 + wt1 * y1;
    *oz = wt0 * z0 + wt1 * z1;
}

extern "C" __global__ void k_skeletal_lbs_skinning(
    const float* verts, const int* boneIdx2, const float* boneWt2,
    const float* boneMats16, float* outVerts, int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int i3 = i * 3, i2 = i * 2;
    skinVertex(
        verts[i3], verts[i3+1], verts[i3+2],
        boneMats16, boneIdx2[i2], boneIdx2[i2+1], boneWt2[i2], boneWt2[i2+1],
        &outVerts[i3], &outVerts[i3+1], &outVerts[i3+2]
    );
}
