extern "C" __global__ void k_video_world_constraint_solve(
    float* ent_x, float* ent_y, float* ent_z, int* ent_snapped,
    const unsigned char* solid_mask, const float* dist_to_solid,
    const float* depth_map,
    int N, int W, int H
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float x = ent_x[i];
    float y = ent_y[i];
    int snapped = 0;

    // Descend distance-to-SOLID field until the non-buoyant entity converges onto a load-bearing SOLID surface!
    for (int step = 0; step < 96; ++step) {
        int ix = (int)(x * (float)(W - 1)); if (ix < 1) ix = 1; if (ix > W - 2) ix = W - 2;
        int iy = (int)(y * (float)(H - 1)); if (iy < 1) iy = 1; if (iy > H - 2) iy = H - 2;
        if (solid_mask[iy * W + ix] > 128) {
            snapped = 1;
            break;
        }
        float dR = dist_to_solid[iy * W + (ix + 1)];
        float dL = dist_to_solid[iy * W + (ix - 1)];
        float dD = dist_to_solid[(iy + 1) * W + ix];
        float dU = dist_to_solid[(iy - 1) * W + ix];
        float gx = dR - dL;
        float gy = dD - dU;
        float gl = sqrtf(gx * gx + gy * gy) + 1e-5f;
        x -= (gx / gl) * (2.2f / (float)W);
        y -= (gy / gl) * (2.2f / (float)H);
        if (x < 0.04f) x = 0.04f; if (x > 0.96f) x = 0.96f;
        if (y < 0.12f) y = 0.12f; if (y > 0.94f) y = 0.94f;
    }

    int fx = (int)(x * (float)(W - 1)); if (fx < 0) fx = 0; if (fx >= W) fx = W - 1;
    int fy = (int)(y * (float)(H - 1)); if (fy < 0) fy = 0; if (fy >= H) fy = H - 1;
    ent_x[i] = x;
    ent_y[i] = y;
    ent_z[i] = depth_map[fy * W + fx];
    ent_snapped[i] = (solid_mask[fy * W + fx] > 128) ? 1 : snapped;
}
