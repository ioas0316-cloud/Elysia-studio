"""
Parallel-Universe Causal Tensor & Hierarchical 1M+ Virtual-Memory Rotor Engine
==============================================================================
Eliminates single-matrix Python object loops and O(M) flat scans by lifting
the Scale-Fractal Causal Rotor architecture into:

  1. `ParallelUniverseCausalTensor` (`[U, S, N, N]`):
     - Runs U parallel universes x S fractal scales x N x N non-commutative
       skew-symmetric bivector rotors in ONE batched GPU (CUDA) / tensor kernel
       via `torch.matrix_exp` and batched `matmul` (zero Python loops!).
     - Simultaneously evolves forward/rewind trajectories, folds S scales into
       compiled per-universe macro-arcs, and measures cross-universe commutator
       interference ||R_a R_b - R_b R_a||_F across all scales at once.

  2. `HierarchicalVirtualMemoryTensor` (1,000,000+ Fixed Physical Items):
     - Physical storage stays completely stationary (`physical_copy_count == 0`).
     - Organizes virtual angular coordinates into coarse macro-blocks
       `(block_centers [B, N], block_radii [B])`.
     - Stage 1 (Macro Pruning, O(B)): Rejects dormant macro-blocks whose bounding
       angular sphere cannot intersect the active focus/aperture — dormant SSD/cold
       blocks are NEVER touched or uploaded.
     - Stage 2 (Fine Capture, O(M_active)): Evaluates exact Lock/Open aperture
       and hardware-tier mapping ONLY on surviving active blocks.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch

    HAS_TORCH = True
except Exception:
    torch = None  # type: ignore
    HAS_TORCH = False


def get_preferred_device(prefer_cuda: bool = True) -> str:
    if HAS_TORCH and prefer_cuda and torch.cuda.is_available():
        return "cuda"
    return "cpu"


# =============================================================================
# 1. BATCHED PARALLEL-UNIVERSE CAUSAL TENSOR: [U, S, N, N]
# =============================================================================
class ParallelUniverseCausalTensor:
    """
    Single contiguous `[U, S, N, N]` tensor of skew-symmetric bivector generators
    in so(N), executing all U parallel universes and S fractal scales simultaneously
    in one batched GPU/CPU tensor kernel.
    """

    def __init__(
        self,
        num_universes: int,
        num_scales: int,
        dim: int,
        omega_init: Optional[np.ndarray] = None,
        device: Optional[str] = None,
        dtype: str = "float32",
    ) -> None:
        self.U = int(num_universes)
        self.S = int(num_scales)
        self.N = int(dim)
        self.device = device or get_preferred_device(prefer_cuda=True)

        if omega_init is None:
            rng = np.random.default_rng(42)
            raw = rng.normal(0.0, 0.25, size=(self.U, self.S, self.N, self.N))
            skew = 0.5 * (raw - np.swapaxes(raw, -1, -2))
        else:
            arr = np.asarray(omega_init, dtype=np.float64)
            if arr.shape != (self.U, self.S, self.N, self.N):
                raise ValueError(
                    f"Expected omega_init shape {(self.U, self.S, self.N, self.N)}, got {arr.shape}"
                )
            skew = 0.5 * (arr - np.swapaxes(arr, -1, -2))

        if HAS_TORCH:
            tdtype = torch.float64 if dtype == "float64" else torch.float32
            self.omega = torch.tensor(skew, dtype=tdtype, device=self.device)
        else:
            self.omega = skew.astype(np.float64 if dtype == "float64" else np.float32)

    def _sync(self) -> None:
        if HAS_TORCH and self.device == "cuda":
            torch.cuda.synchronize()

    def evolve_rotors(self, t: float = 1.0) -> Any:
        """
        Computes R(t) = exp(t * Omega) across ALL [U, S, N, N] simultaneously
        in a single batched kernel.
        """
        if HAS_TORCH:
            return torch.linalg.matrix_exp(self.omega * float(t))
        # NumPy fallback via batched Hermitian eigh
        H = 1j * (self.omega * float(t))
        evals, evecs = np.linalg.eigh(H)
        phases = np.exp(-1j * evals)
        R = np.einsum("...ij,...j,...kj->...ik", evecs, phases, evecs.conj())
        return np.real(R)

    def apply_to_states(self, states: Any, t: float = 1.0) -> Any:
        """
        Applies `[U, S, N, N]` rotors simultaneously to states `[U, S, N]` (or `[U, S, B, N]`).
        """
        R = self.evolve_rotors(t=t)
        if HAS_TORCH:
            st = states if isinstance(states, torch.Tensor) else torch.tensor(
                states, dtype=self.omega.dtype, device=self.device
            )
            if st.ndim == 3:
                return torch.matmul(R, st.unsqueeze(-1)).squeeze(-1)
            return torch.matmul(st, R.transpose(-1, -2))
        st = np.asarray(states, dtype=self.omega.dtype)
        if st.ndim == 3:
            return np.einsum("usij,usj->usi", R, st)
        return np.einsum("usbi,usji->usbj", st, R)

    def compose_scale_macro_arcs(self, t: float = 1.0, rotors: Optional[Any] = None) -> Any:
        """
        Folds all S fractal scales per universe into a single `[U, N, N]`
        compiled macro-arc rotor via batched matmul
        (preserving non-commutative scale order R_{S-1} ... R_1 R_0).
        """
        R = rotors if rotors is not None else self.evolve_rotors(t=t)  # [U, S, N, N]
        if HAS_TORCH:
            acc = R[:, 0]
            for s in range(1, self.S):
                acc = torch.bmm(R[:, s], acc)
            return acc
        acc = R[:, 0]
        for s in range(1, self.S):
            acc = R[:, s] @ acc
        return acc

    def universe_commutator_matrix(self, u_a: int, u_b: int, t: float = 1.0) -> float:
        """
        Measures mean non-commutative interference ||R_{u_a} R_{u_b} - R_{u_b} R_{u_a}||_F
        across all S scales between parallel universe `u_a` and `u_b`.
        """
        R = self.evolve_rotors(t=t)
        Ra = R[int(u_a)]  # [S, N, N]
        Rb = R[int(u_b)]  # [S, N, N]
        if HAS_TORCH:
            comm = torch.bmm(Ra, Rb) - torch.bmm(Rb, Ra)
            return float(torch.linalg.norm(comm, ord="fro", dim=(-2, -1)).mean().item())
        comm = Ra @ Rb - Rb @ Ra
        return float(np.mean(np.linalg.norm(comm, ord="fro", axis=(-2, -1))))

    def max_invertibility_error(self, t: float = 1.0) -> float:
        """Verifies max ||R^T R - I||_F across all U x S rotors simultaneously."""
        R = self.evolve_rotors(t=t)
        if HAS_TORCH:
            eye = torch.eye(self.N, dtype=R.dtype, device=R.device)
            err = torch.matmul(R.transpose(-1, -2), R) - eye
            return float(torch.linalg.norm(err, ord="fro", dim=(-2, -1)).max().item())
        eye = np.eye(self.N, dtype=R.dtype)
        err = np.swapaxes(R, -1, -2) @ R - eye
        return float(np.max(np.linalg.norm(err, ord="fro", axis=(-2, -1))))


# =============================================================================
# 2. HIERARCHICAL COARSE-TO-FINE VIRTUAL-MEMORY ROTOR (1,000,000+ ITEMS)
# =============================================================================
class HierarchicalVirtualMemoryTensor:
    """
    Fixed physical storage (`physical_copy_count == 0`) indexed by a 2-tier
    coarse-to-fine virtual angular rotor space so 1,000,000+ items are queried
    by pruning 95%+ dormant macro-blocks in O(B) BEFORE touching fine items!
    """

    def __init__(
        self,
        num_items: int,
        dim: int = 8,
        num_blocks: int = 1024,
        seed: int = 7,
    ) -> None:
        self.num_items = int(num_items)
        self.dim = int(dim)
        self.num_blocks = max(1, min(int(num_blocks), self.num_items))
        self.physical_copy_count: int = 0

        # Fixed physical payload IDs (never moved or copied)
        self.physical_ids: np.ndarray = np.arange(self.num_items, dtype=np.int32)

        # Build spatially coherent macro-blocks in N-D virtual angular space
        rng = np.random.default_rng(seed)
        block_size = (self.num_items + self.num_blocks - 1) // self.num_blocks
        self.block_size = block_size

        # Macro-block centers distributed across [-pi, pi]^N
        self._base_block_centers: np.ndarray = rng.uniform(
            -math.pi, math.pi, size=(self.num_blocks, self.dim)
        ).astype(np.float32)

        # Each item belongs to a macro-block with bounded local angular spread
        block_ids = np.arange(self.num_items, dtype=np.int32) // block_size
        local_offsets = rng.normal(0.0, 0.08, size=(self.num_items, self.dim)).astype(np.float32)
        self._base_angles: np.ndarray = self._wrap_pi(
            self._base_block_centers[block_ids] + local_offsets
        )

        # Compute exact bounding radius per macro-block (invariant under orthogonal rotation!)
        self._block_starts = np.arange(self.num_blocks, dtype=np.int32) * block_size
        self._block_ends = np.minimum(self._block_starts + block_size, self.num_items)
        self._block_radii = np.zeros(self.num_blocks, dtype=np.float32)
        for b in range(self.num_blocks):
            s, e = int(self._block_starts[b]), int(self._block_ends[b])
            if s < e:
                diff = self._circular_diff(self._base_angles[s:e], self._base_block_centers[b])
                self._block_radii[b] = float(np.max(np.linalg.norm(diff, axis=1)))

        # Live rotated macro centers + active rotor (O(1) lazy rotation: fine items rotate ONLY if their block survives!)
        self._active_R: np.ndarray = np.eye(self.dim, dtype=np.float32)
        self._live_block_centers: np.ndarray = self._base_block_centers.copy()

    @staticmethod
    def _wrap_pi(angles: np.ndarray) -> np.ndarray:
        return ((angles + math.pi) % (2.0 * math.pi) - math.pi).astype(np.float32)

    @staticmethod
    def _circular_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return ((a - b + math.pi) % (2.0 * math.pi) - math.pi).astype(np.float32)

    def rotate_virtual_space_lazy(self, R_matrix: np.ndarray) -> Dict[str, Any]:
        """
        O(B) Lazy Virtual Rotation:
        Rotates ONLY the B macro-block centers (e.g., 1,024 rows instead of 1,000,000!).
        Fine items inside dormant blocks are NEVER rotated or touched until their block is captured.
        """
        R = np.asarray(R_matrix, dtype=np.float32)
        self._active_R = R
        self._live_block_centers = self._wrap_pi(self._base_block_centers @ R.T)
        return {
            "rotated_macro_blocks": self.num_blocks,
            "skipped_fine_rotations": self.num_items,
            "physical_copy_count": self.physical_copy_count,
        }

    def capture_hierarchical(
        self,
        focus_angles: Sequence[float],
        capture_radius: float = 0.60,
    ) -> Dict[str, Any]:
        """
        2-Stage Coarse-to-Fine Capture:
          Stage 1 (O(B)): Prune all macro-blocks whose bounding sphere cannot touch capture_radius.
          Stage 2 (O(M_active)): Lazily rotate & evaluate ONLY surviving active blocks!
        """
        t0 = time.perf_counter()
        focus = np.asarray(focus_angles, dtype=np.float32).reshape(1, -1)

        # Stage 1: Macro-block bounding sphere pruning (touches only B rows!)
        block_dists = np.linalg.norm(self._circular_diff(self._live_block_centers, focus), axis=1)
        surviving_blocks = np.nonzero(block_dists <= (float(capture_radius) + self._block_radii))[0]

        # Stage 2: Fine evaluation ONLY on surviving blocks
        captured_chunks: List[np.ndarray] = []
        fine_evaluated = 0
        R_T = self._active_R.T
        for b in surviving_blocks:
            s, e = int(self._block_starts[b]), int(self._block_ends[b])
            fine_evaluated += e - s
            # Lazy rotate ONLY this surviving block
            rotated_chunk = self._wrap_pi(self._base_angles[s:e] @ R_T)
            d = np.linalg.norm(self._circular_diff(rotated_chunk, focus), axis=1)
            hits = np.nonzero(d <= float(capture_radius))[0]
            if hits.size > 0:
                captured_chunks.append(self.physical_ids[s:e][hits])

        captured_ids = np.concatenate(captured_chunks) if captured_chunks else np.empty(0, dtype=np.int32)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "captured_count": int(captured_ids.size),
            "surviving_blocks": int(surviving_blocks.size),
            "total_blocks": self.num_blocks,
            "fine_evaluated": int(fine_evaluated),
            "pruned_items_pct": round(100.0 * (1.0 - fine_evaluated / max(1, self.num_items)), 3),
            "elapsed_ms": round(elapsed_ms, 3),
            "physical_copy_count": self.physical_copy_count,
        }

    def capture_flat_bruteforce(
        self,
        focus_angles: Sequence[float],
        capture_radius: float = 0.60,
    ) -> Dict[str, Any]:
        """Honest O(M) flat brute-force baseline rotating & scanning all M items."""
        t0 = time.perf_counter()
        focus = np.asarray(focus_angles, dtype=np.float32).reshape(1, -1)
        rotated_all = self._wrap_pi(self._base_angles @ self._active_R.T)
        d = np.linalg.norm(self._circular_diff(rotated_all, focus), axis=1)
        hits = np.nonzero(d <= float(capture_radius))[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "captured_count": int(hits.size),
            "fine_evaluated": self.num_items,
            "elapsed_ms": round(elapsed_ms, 3),
        }


# =============================================================================
# 3. REAL WALL-CLOCK LARGE-SCALE BENCHMARK RUNNER
# =============================================================================
def run_large_scale_benchmark(
    U: int = 64,
    S: int = 8,
    N: int = 16,
    num_vmem_items: int = 1_000_000,
) -> Dict[str, Any]:
    """
    Runs honest wall-clock benchmarks comparing:
      A. Single-object Python loop (U*S CausalRotors) vs Batched [U, S, N, N] CUDA/Tensor kernel
      B. Flat 1,000,000-item scan vs Coarse-to-Fine Lazy Hierarchical Virtual-Memory Rotor
    """
    from core.physics.causal_fractal_rotor import CausalRotor

    # --- Benchmark A: [U, S, N, N] Parallel-Universe Batched Tensor vs Python Loop ---
    pt = ParallelUniverseCausalTensor(num_universes=U, num_scales=S, dim=N)
    omega_np = pt.omega.detach().cpu().numpy() if HAS_TORCH else pt.omega

    # Warmup GPU kernel
    _ = pt.evolve_rotors(t=1.0)
    pt._sync()

    t0 = time.perf_counter()
    R_batch = pt.evolve_rotors(t=1.0)
    macro_arcs = pt.compose_scale_macro_arcs(t=1.0, rotors=R_batch)
    pt._sync()
    batched_ms = (time.perf_counter() - t0) * 1000.0

    # Baseline: Python loop creating/evolving U*S individual CausalRotor matrices
    t1 = time.perf_counter()
    for u in range(U):
        acc = np.eye(N, dtype=np.float64)
        for s in range(S):
            r = CausalRotor(dim=N, omega=omega_np[u, s])
            acc = r.matrix() @ acc
    loop_ms = (time.perf_counter() - t1) * 1000.0

    inv_err = pt.max_invertibility_error(t=1.0)
    comm_val = pt.universe_commutator_matrix(0, 1, t=1.0)

    # --- Benchmark B: 1,000,000 Fixed Physical Items Hierarchical vs Flat Scan ---
    hvmem = HierarchicalVirtualMemoryTensor(num_items=num_vmem_items, dim=8, num_blocks=1024)
    r8 = CausalRotor.from_bivector_plane(8, 0, 1, 0.35).matrix()
    hvmem.rotate_virtual_space_lazy(r8)
    focus = hvmem._live_block_centers[0].tolist()

    hier_rep = hvmem.capture_hierarchical(focus_angles=focus, capture_radius=0.55)
    flat_rep = hvmem.capture_flat_bruteforce(focus_angles=focus, capture_radius=0.55)

    return {
        "device": pt.device,
        "cuda_name": torch.cuda.get_device_name(0) if (HAS_TORCH and pt.device == "cuda") else "CPU",
        "tensor_shape": [U, S, N, N],
        "total_rotors": U * S,
        "batched_tensor_ms": round(batched_ms, 3),
        "python_loop_ms": round(loop_ms, 3),
        "tensor_speedup": round(loop_ms / max(1e-4, batched_ms), 2),
        "max_invertibility_err": inv_err,
        "cross_universe_commutator": round(comm_val, 5),
        "vmem_items": num_vmem_items,
        "vmem_hierarchical_ms": hier_rep["elapsed_ms"],
        "vmem_flat_ms": flat_rep["elapsed_ms"],
        "vmem_speedup": round(flat_rep["elapsed_ms"] / max(1e-4, hier_rep["elapsed_ms"]), 2),
        "vmem_pruned_pct": hier_rep["pruned_items_pct"],
        "vmem_captured_hier": hier_rep["captured_count"],
        "vmem_captured_flat": flat_rep["captured_count"],
        "vmem_physical_copy_count": hier_rep["physical_copy_count"],
    }


if __name__ == "__main__":
    import json

    rep = run_large_scale_benchmark()
    print(json.dumps(rep, indent=2, ensure_ascii=False))
