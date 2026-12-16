extern "C" __global__ void k_db_rotor_field_propagate(
    const float* state_in,      // [N, 16]
    const float* coupling_w,    // [N, N]
    const float* coupling_ang,  // [N, N] rotation angle in radians (perspective shift!)
    const float* impulse_in,    // [N, 16] external perturbation / perspective shift
    float* state_out,           // [N, 16]
    int N, int D
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float acc[16];
    for (int d = 0; d < 16; ++d) {
        acc[d] = state_in[i * D + d] * 0.62f + impulse_in[i * D + d];
    }
    // Coupled rotational wave transfer from EVERY connected entity j in the DB matrix!
    for (int j = 0; j < N; ++j) {
        float w = coupling_w[j * N + i]; // directed j -> i from DB matrix
        if (fabsf(w) < 1e-5f) continue;
        float theta = coupling_ang[j * N + i];
        float c = cosf(theta), s = sinf(theta);
        // Apply 2D SO(2) Givens rotor rotation inside each 4-scale block [S4, S3, S2, S1]!
        for (int blk = 0; blk < 4; ++blk) {
            int b = blk * 4;
            float x0 = state_in[j * D + b + 0];
            float x1 = state_in[j * D + b + 1];
            float x2 = state_in[j * D + b + 2];
            float x3 = state_in[j * D + b + 3];
            acc[b + 0] += w * (c * x0 - s * x1);
            acc[b + 1] += w * (s * x0 + c * x1);
            acc[b + 2] += w * (c * x2 - s * x3);
            acc[b + 3] += w * (s * x2 + c * x3);
        }
    }
    for (int d = 0; d < 16; ++d) {
        // Bounded continuous phase manifold [-1, 1] (no runaway explosion, smooth nonlinear saturation)
        state_out[i * D + d] = tanhf(acc[d]);
    }
}
