// C-ABI Native DLL Bridge for L0_substrate -> L1_causal_core runtime linkage
#include "nexus_betti.h"
#include <cstdint>
#include <vector>

#ifdef _WIN32
#define ELYSIA_API extern "C" __declspec(dllexport)
#else
#define ELYSIA_API extern "C" __attribute__((visibility("default")))
#endif

ELYSIA_API void elysia_compute_betti_2d(
    const uint8_t* grid_ptr,
    int H,
    int W,
    int* out_b0,
    int* out_b1
) {
    if (!grid_ptr || H <= 0 || W <= 0 || !out_b0 || !out_b1) {
        if (out_b0) *out_b0 = 0;
        if (out_b1) *out_b1 = 0;
        return;
    }
    std::vector<uint8_t> grid(grid_ptr, grid_ptr + static_cast<size_t>(H) * static_cast<size_t>(W));
    CausalNexus::BettiNumbers res = CausalNexus::CalculateBetti2D(grid, H, W);
    *out_b0 = res.betti_0;
    *out_b1 = res.betti_1;
}
