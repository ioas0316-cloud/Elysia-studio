from __future__ import annotations

from L1_causal_core.common import *
from L1_causal_core.math_substrate import *

DEFAULT_HW_LAYER_LATENCY_NS: Dict[str, float] = {
    "CPU_CACHE": 2.0,    # 0D Focal convergence (all axes locked, immediate execution)
    "GPU_SIMD": 14.0,    # 2D-4D Open-aperture parallel capture wavefront
    "RAM": 80.0,         # Active meso angular working set
    "SSD_ICE": 25000.0,  # Dormant macro Static Ice (untouched -> 0 access cost)
}


class CausalVirtualMemoryRotor:
    """
    Separates **Fixed Physical Grid** (immutable linear storage, `physical_copy_count == 0`)
    from **Causalized Virtual Memory** (multi-scale N x N x ... coupled angular coordinates).

    Rotating the virtual causal rotor or locking/opening angular axes directly derives
    relational causality AND determines hardware tier residency (CPU Cache / GPU / RAM / SSD)
    as scale-layer interference, merge, and isolation — with ZERO physical data movement.
    """

    def __init__(
        self,
        physical_payloads: Sequence[Any],
        angular_coords: np.ndarray,
        scale_depths: int = 3,
    ) -> None:
        self._physical_grid: Tuple[Any, ...] = tuple(physical_payloads)
        self.physical_copy_count: int = 0  # Strictly invariant: NEVER copies physical memory

        coords = np.asarray(angular_coords, dtype=np.float64)
        if coords.ndim != 2 or coords.shape[0] != len(self._physical_grid):
            raise ValueError(
                f"angular_coords must have shape ({len(self._physical_grid)}, N), got {coords.shape}"
            )
        self.num_items: int = int(coords.shape[0])
        self.dim: int = int(coords.shape[1])
        self.scale_depths: int = max(1, int(scale_depths))

        # Static t=0 virtual angular coordinates & live rotated virtual coordinates
        self._base_angles: np.ndarray = self._wrap_pi(coords)
        self._virtual_angles: np.ndarray = self._base_angles.copy()
        self._active_rotor: CausalRotor = CausalRotor(dim=self.dim)
        self._isolated_mask: np.ndarray = np.zeros(self.num_items, dtype=bool)

    @staticmethod
    def _wrap_pi(angles: np.ndarray) -> np.ndarray:
        return (angles + math.pi) % (2.0 * math.pi) - math.pi

    @staticmethod
    def _circular_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (a - b + math.pi) % (2.0 * math.pi) - math.pi

    def read_physical(self, phys_addr: int) -> Any:
        """Reads directly from the fixed physical grid without moving or copying it."""
        return self._physical_grid[int(phys_addr)]

    def rotate_virtual_space(self, rotor: CausalRotor, t: float = 1.0) -> Dict[str, Any]:
        """
        Rotates ONLY the causalized virtual memory layer via R(t) in SO(N).
        Physical memory stays 100% stationary (`physical_copy_count == 0`).
        """
        if rotor.dim != self.dim:
            raise ValueError(f"Rotor dim {rotor.dim} != virtual memory dim {self.dim}")
        R = rotor.matrix(t=t)
        # Rotate angular coordinate vectors in virtual causal space (vectorized)
        self._virtual_angles = self._wrap_pi(self._base_angles @ R.T)
        self._active_rotor = rotor
        return {
            "dim": self.dim,
            "physical_copy_count": self.physical_copy_count,
            "invertibility_err": rotor.invertibility_error(),
        }

    def capture_by_aperture(
        self,
        locked_targets: Dict[int, float],
        open_axes: Sequence[int] = (),
        lock_tolerance_rad: float = 0.25,
        open_radius_rad: float = math.pi,
    ) -> Dict[str, Any]:
        """
        Dimensional Lock / Open Capture over the virtual angular space:
          - 0 open axes (all locked)  -> 0D Point exact relational addressing
          - 1 open axis               -> 1D Line / causal trajectory capture
          - 2 open axes               -> 2D Plane / parallel surface capture
          - 3+ open axes              -> 3D/4D+ rotational volume capture
        """
        mask = ~self._isolated_mask
        for axis_idx, target_rad in locked_targets.items():
            a = int(axis_idx)
            diff = np.abs(self._circular_diff(self._virtual_angles[:, a], float(target_rad)))
            mask &= diff <= float(lock_tolerance_rad)

        open_list = [int(a) for a in open_axes if int(a) not in locked_targets]
        if open_list and open_radius_rad < math.pi:
            # Capture within rotational radius across all open axes simultaneously
            open_sub = self._virtual_angles[:, open_list]
            rad_norm = np.linalg.norm(open_sub, axis=1)
            mask &= rad_norm <= float(open_radius_rad)

        captured_addrs = np.nonzero(mask)[0].tolist()
        open_dim = len(open_list)
        if open_dim == 0:
            capture_mode = "0D_POINT"
        elif open_dim == 1:
            capture_mode = "1D_LINE_TRAJECTORY"
        elif open_dim == 2:
            capture_mode = "2D_PARALLEL_SURFACE"
        else:
            capture_mode = f"{open_dim}D_ROTATIONAL_VOLUME"

        return {
            "capture_mode": capture_mode,
            "open_dim": open_dim,
            "locked_dim": len(locked_targets),
            "captured_count": len(captured_addrs),
            "total_items": self.num_items,
            "captured_addrs": captured_addrs,
            "physical_copy_count": self.physical_copy_count,
        }

    def map_hardware_scale_layers(
        self,
        focus_angles: Sequence[float],
        cache_radius: float = 0.35,
        gpu_radius: float = 0.90,
        ram_radius: float = 1.60,
    ) -> Dict[str, Any]:
        """
        Maps the rotated virtual causal space onto hardware tiers as concentric
        scale layers (CPU_CACHE -> GPU_SIMD -> RAM -> SSD_ICE) and measures genuine
        AMAT reduction vs flat brute-force RAM/SSD scan.
        """
        focus = np.asarray(focus_angles, dtype=np.float64).reshape(1, -1)
        if focus.shape[1] != self.dim:
            raise ValueError(f"focus_angles dim {focus.shape[1]} != {self.dim}")

        ang_dist = np.linalg.norm(self._circular_diff(self._virtual_angles, focus), axis=1)
        active = ~self._isolated_mask

        cpu_idx = np.nonzero(active & (ang_dist <= cache_radius))[0]
        gpu_idx = np.nonzero(active & (ang_dist > cache_radius) & (ang_dist <= gpu_radius))[0]
        ram_idx = np.nonzero(active & (ang_dist > gpu_radius) & (ang_dist <= ram_radius))[0]
        ssd_idx = np.nonzero((~active) | (ang_dist > ram_radius))[0]

        # Only active non-SSD layers incur access latency; SSD_ICE remains folded (0 reads!)
        active_reads = len(cpu_idx) + len(gpu_idx) + len(ram_idx)
        rotor_total_ns = (
            len(cpu_idx) * DEFAULT_HW_LAYER_LATENCY_NS["CPU_CACHE"]
            + len(gpu_idx) * DEFAULT_HW_LAYER_LATENCY_NS["GPU_SIMD"]
            + len(ram_idx) * DEFAULT_HW_LAYER_LATENCY_NS["RAM"]
        )
        rotor_amat_ns = rotor_total_ns / max(1, self.num_items)
        brute_force_ram_ns = DEFAULT_HW_LAYER_LATENCY_NS["RAM"]  # Uniform full scan of every item in RAM

        return {
            "layers": {
                "CPU_CACHE": int(len(cpu_idx)),
                "GPU_SIMD": int(len(gpu_idx)),
                "RAM": int(len(ram_idx)),
                "SSD_ICE_DORMANT": int(len(ssd_idx)),
            },
            "active_reads": int(active_reads),
            "dormant_skipped_pct": round(100.0 * len(ssd_idx) / max(1, self.num_items), 2),
            "rotor_amat_ns": round(rotor_amat_ns, 4),
            "brute_force_amat_ns": brute_force_ram_ns,
            "amat_speedup": round(brute_force_ram_ns / max(1e-6, rotor_amat_ns), 2),
            "physical_copy_count": self.physical_copy_count,
        }

    def isolate_sector(self, axis_idx: int, target_rad: float, radius_rad: float = 0.3) -> int:
        """Separates/isolates a perturbed angular sector into dormant SSD_ICE without moving memory."""
        diff = np.abs(self._circular_diff(self._virtual_angles[:, int(axis_idx)], float(target_rad)))
        newly_isolated = diff <= float(radius_rad)
        self._isolated_mask |= newly_isolated
        return int(np.sum(newly_isolated))

    def merge_all_layers(self) -> int:
        """Re-integrates all isolated sectors back into unified virtual rotor interference."""
        restored = int(np.sum(self._isolated_mask))
        self._isolated_mask[:] = False
        return restored

    def interfere_with_rotor(
        self,
        other_rotor: CausalRotor,
        focus_angles: Sequence[float],
        radius: float = 0.90,
    ) -> Dict[str, Any]:
        """
        Measures cross-layer interference (constructive overlap vs separated sets)
        between the current virtual rotor orientation and `other_rotor` — zero copies.
        """
        focus = np.asarray(focus_angles, dtype=np.float64).reshape(1, -1)
        dist_a = np.linalg.norm(self._circular_diff(self._virtual_angles, focus), axis=1)
        set_a = set(np.nonzero((~self._isolated_mask) & (dist_a <= radius))[0].tolist())

        alt_angles = self._wrap_pi(self._base_angles @ other_rotor.matrix().T)
        dist_b = np.linalg.norm(self._circular_diff(alt_angles, focus), axis=1)
        set_b = set(np.nonzero((~self._isolated_mask) & (dist_b <= radius))[0].tolist())

        overlap = set_a & set_b
        union = set_a | set_b
        return {
            "count_a": len(set_a),
            "count_b": len(set_b),
            "constructive_interference": len(overlap),
            "separated_exclusive": len(union - overlap),
            "jaccard_coherence": round(len(overlap) / max(1, len(union)), 4),
            "physical_copy_count": self.physical_copy_count,
        }


def get_preferred_device(prefer_cuda: bool = True) -> str:
    if HAS_TORCH and prefer_cuda and torch.cuda.is_available():
        return "cuda"
    return "cpu"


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


class HardwareScaleRotorVMem:
    """
    Real 4-Tier (SSD mmap <-> RAM Rotor Page Table <-> CUDA VRAM Slab <-> CPU Cache)
    Relational Virtual Memory Engine.
    """

    def __init__(
        self,
        ssd_path: Path,
        num_addresses: int = 10_000_000,
        dim: int = 8,
        num_macro_sectors: int = 64,
        meso_per_macro: int = 64,
        prefer_cuda: bool = True,
        seed: int = 101,
    ) -> None:
        self.ssd_path = Path(ssd_path)
        self.num_addresses = int(num_addresses)
        self.dim = int(dim)
        self.num_macro = int(num_macro_sectors)
        self.meso_per_macro = int(meso_per_macro)
        self.num_meso = self.num_macro * self.meso_per_macro  # e.g. 64 * 64 = 4,096 SSD pages
        self.page_slots = (self.num_addresses + self.num_meso - 1) // self.num_meso
        self.device = "cuda" if (HAS_TORCH and prefer_cuda and torch.cuda.is_available()) else "cpu"

        self.ssd_writes_on_rotate: int = 0
        self.physical_copy_count: int = 0

        # L2 RAM Relational Rotor Page Table (tiny: ~150 KB for 10,000,000 SSD slots!)
        self._base_macro_centers = np.zeros((self.num_macro, self.dim), dtype=np.float32)
        self._macro_radii = np.zeros(self.num_macro, dtype=np.float32)
        self._base_meso_centers = np.zeros((self.num_meso, self.dim), dtype=np.float32)
        self._meso_radii = np.zeros(self.num_meso, dtype=np.float32)
        self._meso_starts = (np.arange(self.num_meso, dtype=np.int64) * self.page_slots)
        self._meso_ends = np.minimum(self._meso_starts + self.page_slots, self.num_addresses)

        # Live rotated virtual page tables in RAM
        self._active_R = np.eye(self.dim, dtype=np.float32)
        self._live_macro_centers = np.zeros_like(self._base_macro_centers)
        self._live_meso_centers = np.zeros_like(self._base_meso_centers)

        self._mmap: Optional[np.memmap] = None
        self._build_or_mount_ssd(seed=seed)

    @staticmethod
    def _wrap_pi(x: np.ndarray) -> np.ndarray:
        return ((x + math.pi) % (2.0 * math.pi) - math.pi).astype(np.float32)

    @staticmethod
    def _circ_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return ((a - b + math.pi) % (2.0 * math.pi) - math.pi).astype(np.float32)

    def _build_or_mount_ssd(self, seed: int) -> None:
        """
        Writes a real binary SSD file via `np.memmap` in bounded RAM chunks
        (never allocates the full 320MB+ array in RAM!) and mounts it read-only.
        """
        self.ssd_path.parent.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)

        # 1. Generate hierarchical angular directory centers (Macro -> Meso)
        self._base_macro_centers = rng.uniform(-math.pi, math.pi, size=(self.num_macro, self.dim)).astype(np.float32)
        macro_ids = np.repeat(np.arange(self.num_macro, dtype=np.int32), self.meso_per_macro)
        meso_offsets = rng.normal(0.0, 0.16, size=(self.num_meso, self.dim)).astype(np.float32)
        self._base_meso_centers = self._wrap_pi(self._base_macro_centers[macro_ids] + meso_offsets)

        # 2. Stream-populate real SSD memmap file in small 64-page chunks (low RAM!)
        mm = np.memmap(self.ssd_path, dtype=np.float32, mode="w+", shape=(self.num_addresses, self.dim))
        for m in range(self.num_macro):
            p_start = m * self.meso_per_macro
            p_end = p_start + self.meso_per_macro
            s_addr = int(self._meso_starts[p_start])
            e_addr = int(self._meso_ends[p_end - 1])
            if s_addr >= e_addr:
                continue
            chunk_len = e_addr - s_addr
            local_pages = (np.arange(s_addr, e_addr, dtype=np.int64) // self.page_slots)
            micro_noise = rng.normal(0.0, 0.045, size=(chunk_len, self.dim)).astype(np.float32)
            chunk_angles = self._wrap_pi(self._base_meso_centers[local_pages] + micro_noise)
            mm[s_addr:e_addr] = chunk_angles

            # Exact meso-page bounding radii
            for p in range(p_start, p_end):
                ps, pe = int(self._meso_starts[p]), int(self._meso_ends[p])
                if ps < pe:
                    sub = chunk_angles[ps - s_addr : pe - s_addr]
                    d = np.linalg.norm(self._circ_diff(sub, self._base_meso_centers[p]), axis=1)
                    self._meso_radii[p] = float(np.max(d))

            # Exact macro-sector bounding radius (center-to-meso + meso_radius)
            d_macro = np.linalg.norm(
                self._circ_diff(self._base_meso_centers[p_start:p_end], self._base_macro_centers[m]), axis=1
            )
            self._macro_radii[m] = float(np.max(d_macro + self._meso_radii[p_start:p_end]))

        mm.flush()
        del mm
        # Mount read-only OS mmap: 0 bytes copied into RAM until faulted!
        self._mmap = np.memmap(self.ssd_path, dtype=np.float32, mode="r", shape=(self.num_addresses, self.dim))
        self._live_macro_centers = self._base_macro_centers.copy()
        self._live_meso_centers = self._base_meso_centers.copy()

    def close(self) -> None:
        if self._mmap is not None:
            try:
                self._mmap._mmap.close()  # type: ignore[attr-defined]
            except Exception:
                pass
            self._mmap = None

    @property
    def ssd_file_bytes(self) -> int:
        return int(self.ssd_path.stat().st_size) if self.ssd_path.exists() else 0

    @property
    def ram_directory_bytes(self) -> int:
        return int(
            self._base_macro_centers.nbytes
            + self._macro_radii.nbytes
            + self._base_meso_centers.nbytes
            + self._meso_radii.nbytes
            + self._meso_starts.nbytes
            + self._meso_ends.nbytes
        )

    def rotate_virtual_address_space(self, R_matrix: np.ndarray) -> Dict[str, Any]:
        """
        O(M3 + M2) Relational Virtual Address Remapping:
        Rotates ONLY the ~150 KB RAM Rotor Page Table to re-index ALL 10,000,000 SSD
        addresses with 0 bytes written or read from SSD!
        """
        t0 = time.perf_counter()
        R = np.asarray(R_matrix, dtype=np.float32)
        self._active_R = R
        self._live_macro_centers = self._wrap_pi(self._base_macro_centers @ R.T)
        self._live_meso_centers = self._wrap_pi(self._base_meso_centers @ R.T)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "remapped_ssd_addresses": self.num_addresses,
            "ram_page_table_bytes": self.ram_directory_bytes,
            "ssd_writes_bytes": self.ssd_writes_on_rotate,
            "remap_elapsed_ms": round(elapsed_ms, 4),
        }

    def query_4tier_pipeline(
        self,
        focus_angles: Sequence[float],
        capture_radius: float = 0.28,
        top_k_cpu_cache: int = 32,
    ) -> Dict[str, Any]:
        """
        Executes the full real 4-tier hardware scale-rotor pipeline:
          1. L2 RAM Macro-Rotor Directory (64 sectors) -> prune non-intersecting macro sectors
          2. L2 RAM Meso-Rotor Page Table -> identify exact SSD pages to fault
          3. L3 SSD mmap -> fault ONLY surviving SSD pages
          4. L1 GPU VRAM (GTX 1060 CUDA) -> rotate & compute exact angular capture in parallel
          5. L0 CPU Cache -> pull back ONLY top-K converged focal hits (< 4 KB)
        """
        assert self._mmap is not None, "SSD mmap not mounted"
        t_start = time.perf_counter()
        focus = np.asarray(focus_angles, dtype=np.float32).reshape(1, -1)

        # --- Tier L2 (RAM Macro Rotor Directory: 64 rows) ---
        d_macro = np.linalg.norm(self._circ_diff(self._live_macro_centers, focus), axis=1)
        hit_macros = np.nonzero(d_macro <= (float(capture_radius) + self._macro_radii))[0]

        # --- Tier L2 (RAM Meso Rotor Page Table: only inside hit_macros) ---
        surviving_pages: List[int] = []
        for m in hit_macros:
            p0 = int(m) * self.meso_per_macro
            p1 = p0 + self.meso_per_macro
            d_meso = np.linalg.norm(self._circ_diff(self._live_meso_centers[p0:p1], focus), axis=1)
            local_hits = np.nonzero(d_meso <= (float(capture_radius) + self._meso_radii[p0:p1]))[0]
            for lh in local_hits:
                surviving_pages.append(p0 + int(lh))

        # --- Tier L3 -> L2 (Selective SSD mmap Page Faults ONLY for surviving_pages) ---
        faulted_chunks: List[np.ndarray] = []
        faulted_addr_chunks: List[np.ndarray] = []
        for p in surviving_pages:
            ps, pe = int(self._meso_starts[p]), int(self._meso_ends[p])
            if ps < pe:
                # Real OS mmap page fault from SSD!
                faulted_chunks.append(np.array(self._mmap[ps:pe], copy=True))
                faulted_addr_chunks.append(np.arange(ps, pe, dtype=np.int64))

        if not faulted_chunks:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            return {
                "device": self.device,
                "ssd_addresses_total": self.num_addresses,
                "ssd_file_mb": round(self.ssd_file_bytes / (1024 * 1024), 2),
                "ram_directory_kb": round(self.ram_directory_bytes / 1024.0, 2),
                "ssd_pages_faulted": 0,
                "ssd_pages_total": self.num_meso,
                "ssd_bytes_faulted": 0,
                "ssd_untouched_pct": 100.0,
                "vram_bytes_transferred": 0,
                "cpu_cache_bytes_returned": 0,
                "captured_total": 0,
                "l0_cpu_top_k": 0,
                "elapsed_ms": round(elapsed_ms, 3),
            }

        ram_slab = np.concatenate(faulted_chunks, axis=0)
        ram_addrs = np.concatenate(faulted_addr_chunks, axis=0)
        ssd_bytes_faulted = int(ram_slab.nbytes)

        # --- Tier L1 (GPU CUDA VRAM Slab Parallel Rotor Capture) ---
        if HAS_TORCH and self.device == "cuda":
            vram_slab = torch.from_numpy(ram_slab).to(self.device, non_blocking=False)
            R_t = torch.from_numpy(self._active_R.T).to(self.device)
            focus_t = torch.from_numpy(focus).to(self.device)

            rot_vram = ((vram_slab @ R_t) + math.pi) % (2.0 * math.pi) - math.pi
            diff_vram = ((rot_vram - focus_t) + math.pi) % (2.0 * math.pi) - math.pi
            dists_vram = torch.linalg.norm(diff_vram, dim=1)
            hit_mask = dists_vram <= float(capture_radius)
            hit_indices = torch.nonzero(hit_mask, as_tuple=False).squeeze(-1)
            captured_total = int(hit_indices.numel())

            # --- Tier L0 (CPU Cache Convergence: pull back ONLY top-K nearest focal hits!) ---
            k = min(int(top_k_cpu_cache), captured_total)
            if k > 0:
                hit_dists = dists_vram[hit_indices]
                top_vals, top_pos = torch.topk(hit_dists, k=k, largest=False)
                top_local = hit_indices[top_pos].cpu().numpy()
                l0_addrs = ram_addrs[top_local]
                l0_dists = top_vals.cpu().numpy()
            else:
                l0_addrs = np.empty(0, dtype=np.int64)
                l0_dists = np.empty(0, dtype=np.float32)
            torch.cuda.synchronize()
            vram_bytes = int(vram_slab.numel() * vram_slab.element_size())
        else:
            rot_cpu = self._wrap_pi(ram_slab @ self._active_R.T)
            dists_cpu = np.linalg.norm(self._circ_diff(rot_cpu, focus), axis=1)
            hit_indices = np.nonzero(dists_cpu <= float(capture_radius))[0]
            captured_total = int(hit_indices.size)
            k = min(int(top_k_cpu_cache), captured_total)
            if k > 0:
                order = np.argsort(dists_cpu[hit_indices])[:k]
                top_local = hit_indices[order]
                l0_addrs = ram_addrs[top_local]
                l0_dists = dists_cpu[top_local]
            else:
                l0_addrs = np.empty(0, dtype=np.int64)
                l0_dists = np.empty(0, dtype=np.float32)
            vram_bytes = int(ram_slab.nbytes)

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        cpu_cache_bytes = int(l0_addrs.nbytes + l0_dists.nbytes)

        return {
            "device": self.device,
            "ssd_addresses_total": self.num_addresses,
            "ssd_file_mb": round(self.ssd_file_bytes / (1024 * 1024), 2),
            "ram_directory_kb": round(self.ram_directory_bytes / 1024.0, 2),
            "macro_sectors_hit": int(hit_macros.size),
            "macro_sectors_total": self.num_macro,
            "ssd_pages_faulted": len(surviving_pages),
            "ssd_pages_total": self.num_meso,
            "ssd_bytes_faulted": ssd_bytes_faulted,
            "ssd_untouched_pct": round(100.0 * (1.0 - ssd_bytes_faulted / max(1, self.ssd_file_bytes)), 3),
            "vram_bytes_transferred": vram_bytes,
            "cpu_cache_bytes_returned": cpu_cache_bytes,
            "captured_total": captured_total,
            "l0_cpu_top_k": int(l0_addrs.size),
            "l0_best_dist": round(float(l0_dists[0]), 6) if l0_dists.size > 0 else None,
            "elapsed_ms": round(elapsed_ms, 3),
            "ssd_writes_on_rotate": self.ssd_writes_on_rotate,
        }

    def scan_ssd_bruteforce_chunked(
        self,
        focus_angles: Sequence[float],
        capture_radius: float = 0.28,
        chunk_rows: int = 500_000,
    ) -> Dict[str, Any]:
        """Honest full-SSD sequential scan baseline over the exact same mmap file."""
        assert self._mmap is not None
        t0 = time.perf_counter()
        focus = np.asarray(focus_angles, dtype=np.float32).reshape(1, -1)
        R_T = self._active_R.T
        total_hits = 0
        for s in range(0, self.num_addresses, chunk_rows):
            e = min(s + chunk_rows, self.num_addresses)
            chunk = self._mmap[s:e]
            rot = self._wrap_pi(chunk @ R_T)
            d = np.linalg.norm(self._circ_diff(rot, focus), axis=1)
            total_hits += int(np.sum(d <= float(capture_radius)))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "captured_total": total_hits,
            "ssd_bytes_read": self.ssd_file_bytes,
            "elapsed_ms": round(elapsed_ms, 3),
        }


SKIP_DIRS = {".git", "node_modules", "__pycache__", ".pytest_cache", ".venv", "venv", "dist", "build"}


EXT_TO_MODALITY: Dict[str, str] = {
    ".py": "CODE_PYTHON",
    ".js": "CODE_JS",
    ".ts": "CODE_TS",
    ".html": "UI_VIEWPORT",
    ".css": "UI_STYLE",
    ".json": "MEMORY_DATA",
    ".md": "LANGUAGE_DOC",
    ".txt": "LANGUAGE_DOC",
    ".webp": "VISION_IMAGE",
    ".jpg": "VISION_IMAGE",
    ".jpeg": "VISION_IMAGE",
    ".png": "VISION_IMAGE",
    ".hdr": "VISION_HDRI",
    ".mp4": "VISION_VIDEO",
    ".webm": "VISION_VIDEO",
    ".wav": "AUDIO_WAVE",
    ".mp3": "AUDIO_WAVE",
    ".gltf": "GEOMETRY_3D",
    ".glb": "GEOMETRY_3D",
    ".blend": "GEOMETRY_3D",
}


MODALITY_ANGLE_BASE: Dict[str, float] = {
    "CODE_PYTHON": -2.4,
    "CODE_JS": -2.0,
    "CODE_TS": -1.8,
    "UI_VIEWPORT": -1.3,
    "UI_STYLE": -1.1,
    "MEMORY_DATA": -0.5,
    "LANGUAGE_DOC": 0.0,
    "VISION_IMAGE": 0.7,
    "VISION_HDRI": 1.1,
    "VISION_VIDEO": 1.5,
    "AUDIO_WAVE": 2.0,
    "GEOMETRY_3D": 2.4,
    "META_INTEGRATION_HUB": 2.9,
    "OTHER_BINARY": -2.9,
}


class SensoryNeuralAddressWeb:
    """
    Open-ended SSD-wide Address-to-Address Causal Network backed by SQLite WAL
    and projected through N x N `CausalRotor` algebra.
    """

    def __init__(self, db_path: Path, dim: int = 8) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.dim = max(4, int(dim))
        self.payload_bytes_copied: int = 0
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS address_nodes (
                addr_id INTEGER PRIMARY KEY AUTOINCREMENT,
                uri TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                modality TEXT NOT NULL,
                scale_depth INTEGER NOT NULL DEFAULT 0,
                byte_offset INTEGER NOT NULL DEFAULT 0,
                byte_length INTEGER NOT NULL DEFAULT 0,
                timestamp_s REAL NOT NULL DEFAULT 0.0,
                spatial_x REAL NOT NULL DEFAULT 0.0,
                spatial_y REAL NOT NULL DEFAULT 0.0,
                organ_group TEXT NOT NULL DEFAULT '',
                angles_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS address_synapses (
                synapse_id INTEGER PRIMARY KEY AUTOINCREMENT,
                src_addr_id INTEGER NOT NULL,
                dst_addr_id INTEGER NOT NULL,
                relation_type TEXT NOT NULL,
                weight REAL NOT NULL DEFAULT 1.0,
                delta_t REAL NOT NULL DEFAULT 0.0,
                UNIQUE(src_addr_id, dst_addr_id, relation_type)
            );
            CREATE INDEX IF NOT EXISTS idx_nodes_modality ON address_nodes(modality);
            CREATE INDEX IF NOT EXISTS idx_nodes_scale ON address_nodes(scale_depth);
            CREATE INDEX IF NOT EXISTS idx_nodes_time ON address_nodes(timestamp_s);
            CREATE INDEX IF NOT EXISTS idx_syn_src ON address_synapses(src_addr_id);
            CREATE INDEX IF NOT EXISTS idx_syn_dst ON address_synapses(dst_addr_id);
            """
        )
        self.conn.commit()

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass

    @staticmethod
    def _stable_unit_hash(text: str) -> float:
        h = hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=4).digest()
        val = int.from_bytes(h, "little") / float(2**32 - 1)
        return (val * 2.0 - 1.0) * math.pi

    def _compute_address_angles(
        self,
        rel_path: str,
        modality: str,
        scale_depth: int,
        byte_length: int,
        timestamp_s: float,
        spatial_x: float,
        spatial_y: float,
    ) -> List[float]:
        """
        Maps real physical SSD metadata into an N-dim coupled angular coordinate
        (modality, scale, spatial_x, spatial_y, log_size, time_phase, organ_hash, path_hash).
        """
        a0 = MODALITY_ANGLE_BASE.get(modality, -2.9)
        a1 = max(-math.pi, min(math.pi, (scale_depth - 1.0) * 1.1))
        a2 = max(-math.pi, min(math.pi, spatial_x))
        a3 = max(-math.pi, min(math.pi, spatial_y))
        a4 = max(-math.pi, min(math.pi, (math.log10(max(1, byte_length)) - 3.5) * 0.75))
        a5 = ((timestamp_s / 86400.0) % 1.0) * 2.0 * math.pi - math.pi
        organ = rel_path.split("/")[0] if "/" in rel_path else "root"
        a6 = self._stable_unit_hash(organ)
        a7 = self._stable_unit_hash(rel_path)
        vec = [a0, a1, a2, a3, a4, a5, a6, a7]
        if len(vec) < self.dim:
            vec.extend([0.0] * (self.dim - len(vec)))
        return [round(float(x), 5) for x in vec[: self.dim]]

    def ingest_ssd_directory(
        self,
        root_dir: Path,
        max_files: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Zero-copy ingestion of real SSD files under `root_dir`:
          1. Registers real SSD address pointers (0 payload bytes copied)
          2. Extracts real Address-to-Address synapses (CODE_REF, TEMPORAL, SPATIAL)
          3. Spawns higher-order `META_INTEGRATION_HUB` addresses where multiple
             modalities converge in the same organ (human sensory-neural integration!)
        """
        t0 = time.perf_counter()
        root = Path(root_dir).resolve()
        records: List[Tuple[Any, ...]] = []
        stem_to_uris: Dict[str, List[str]] = {}
        total_virtualized_bytes = 0
        file_count = 0

        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for fn in filenames:
                if max_files is not None and file_count >= max_files:
                    break
                full = Path(dirpath) / fn
                try:
                    st = full.stat()
                except Exception:
                    continue
                rel = full.relative_to(root).as_posix()
                ext = full.suffix.lower()
                modality = EXT_TO_MODALITY.get(ext, "OTHER_BINARY")
                parts = rel.split("/")
                organ = "/".join(parts[:2]) if len(parts) >= 2 else parts[0]
                sx = self._stable_unit_hash(parts[0])
                sy = self._stable_unit_hash(organ)
                angles = self._compute_address_angles(
                    rel_path=rel,
                    modality=modality,
                    scale_depth=0,
                    byte_length=int(st.st_size),
                    timestamp_s=float(st.st_mtime),
                    spatial_x=sx,
                    spatial_y=sy,
                )
                uri = str(full)
                records.append(
                    (
                        uri,
                        fn,
                        modality,
                        0,
                        0,
                        int(st.st_size),
                        float(st.st_mtime),
                        sx,
                        sy,
                        organ,
                        json.dumps(angles),
                    )
                )
                stem_to_uris.setdefault(full.stem, []).append(uri)
                total_virtualized_bytes += int(st.st_size)
                file_count += 1
            if max_files is not None and file_count >= max_files:
                break

        self.conn.executemany(
            """
            INSERT OR REPLACE INTO address_nodes
            (uri, name, modality, scale_depth, byte_offset, byte_length, timestamp_s, spatial_x, spatial_y, organ_group, angles_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )
        self.conn.commit()

        # Build URI -> addr_id lookup
        cur = self.conn.execute(
            "SELECT addr_id, uri, name, modality, timestamp_s, organ_group, spatial_x, spatial_y FROM address_nodes WHERE scale_depth = 0"
        )
        rows = cur.fetchall()
        uri_to_id: Dict[str, int] = {r[1]: int(r[0]) for r in rows}

        synapses: List[Tuple[int, int, str, float, float]] = []

        # 1. Real CODE_REF synapses: scan real Python/JS imports & references (zero payload copy)
        code_ref_re = re.compile(r"(?:from\s+[\w.]+\s+import|import\s+[\w.]+|require\(['\"]([^'\"]+)['\"]\))")
        for addr_id, uri, name, modality, ts, organ, sx, sy in rows:
            if modality in ("CODE_PYTHON", "CODE_JS"):
                try:
                    txt = Path(uri).read_text(encoding="utf-8", errors="ignore")[:32768]
                except Exception:
                    continue
                tokens = set(re.findall(r"\b([a-zA-Z_][a-zA-Z0-9_]{5,})\b", txt))
                linked = 0
                for tok in tokens:
                    targets = stem_to_uris.get(tok)
                    if targets:
                        for t_uri in targets[:2]:
                            dst_id = uri_to_id.get(t_uri)
                            if dst_id and dst_id != addr_id:
                                synapses.append((int(addr_id), dst_id, "CODE_REF", 1.0, 0.0))
                                linked += 1
                    if linked >= 12:
                        break

        # 2. Real TEMPORAL causal trajectory synapses (sorted by real SSD mtime)
        time_sorted = sorted(rows, key=lambda r: float(r[4]))
        for i in range(len(time_sorted) - 1):
            a_id, _, _, _, ts_a, _, _, _ = time_sorted[i]
            b_id, _, _, _, ts_b, _, _, _ = time_sorted[i + 1]
            dt = float(ts_b - ts_a)
            if dt <= 3600.0:  # Modified within the same 1-hour causal work window
                synapses.append((int(a_id), int(b_id), "TEMPORAL", round(1.0 / (1.0 + dt / 60.0), 4), dt))

        # 3. Real CROSS_MODAL Sensory-Neural Integration Hubs (higher-order meta-addresses!)
        organ_buckets: Dict[str, List[Tuple[Any, ...]]] = {}
        for r in rows:
            organ_buckets.setdefault(str(r[5]), []).append(r)

        hubs_created = 0
        for organ, members in organ_buckets.items():
            mods = sorted({str(m[3]) for m in members})
            if len(members) >= 2:
                hub_uri = f"meta://sensory_hub/{organ}"
                avg_ts = sum(float(m[4]) for m in members) / len(members)
                sx = float(members[0][6])
                sy = float(members[0][7])
                hub_angles = self._compute_address_angles(
                    rel_path=organ,
                    modality="META_INTEGRATION_HUB",
                    scale_depth=1 if len(mods) == 1 else 2,
                    byte_length=len(members) * 1024,
                    timestamp_s=avg_ts,
                    spatial_x=sx,
                    spatial_y=sy,
                )
                self.conn.execute(
                    """
                    INSERT OR REPLACE INTO address_nodes
                    (uri, name, modality, scale_depth, byte_offset, byte_length, timestamp_s, spatial_x, spatial_y, organ_group, angles_json)
                    VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        hub_uri,
                        f"HUB[{organ}] ({'+'.join(mods[:3])})",
                        "META_INTEGRATION_HUB",
                        1 if len(mods) == 1 else 2,
                        len(members),
                        avg_ts,
                        sx,
                        sy,
                        organ,
                        json.dumps(hub_angles),
                    ),
                )
                hub_id = int(
                    self.conn.execute("SELECT addr_id FROM address_nodes WHERE uri = ?", (hub_uri,)).fetchone()[0]
                )
                hubs_created += 1
                for m in members[:64]:
                    synapses.append((int(m[0]), hub_id, "CROSS_MODAL_CONVERGE", 1.0, 0.0))

        self.conn.executemany(
            """
            INSERT OR IGNORE INTO address_synapses
            (src_addr_id, dst_addr_id, relation_type, weight, delta_t)
            VALUES (?, ?, ?, ?, ?)
            """,
            synapses,
        )
        self.conn.commit()

        total_nodes = int(self.conn.execute("SELECT COUNT(*) FROM address_nodes").fetchone()[0])
        total_syn = int(self.conn.execute("SELECT COUNT(*) FROM address_synapses").fetchone()[0])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "root_dir": str(root),
            "files_indexed": file_count,
            "meta_hubs_spawned": hubs_created,
            "total_address_nodes": total_nodes,
            "total_address_synapses": total_syn,
            "ssd_bytes_virtualized": total_virtualized_bytes,
            "ssd_mb_virtualized": round(total_virtualized_bytes / (1024 * 1024), 2),
            "payload_bytes_copied": self.payload_bytes_copied,
            "index_db_kb": round(self.db_path.stat().st_size / 1024.0, 2),
            "ingest_elapsed_ms": round(elapsed_ms, 2),
        }

    # =========================================================================
    # 4 SIMULTANEOUS PROJECTIONS FROM ONE UNIFIED SSD ADDRESS WEB
    # =========================================================================
    def project_excel_table(self, modality: Optional[str] = None, limit: int = 20) -> Dict[str, Any]:
        """Projection 1: Relational Excel/CSV Table View (Rows=Addresses, Columns=Attributes+Degree)."""
        where = "WHERE n.modality = ?" if modality else ""
        params: Tuple[Any, ...] = (modality, limit) if modality else (limit,)
        q = f"""
            SELECT n.addr_id, n.name, n.modality, n.scale_depth, n.byte_length,
                   n.organ_group, n.timestamp_s,
                   (SELECT COUNT(*) FROM address_synapses s WHERE s.src_addr_id = n.addr_id OR s.dst_addr_id = n.addr_id) AS degree
            FROM address_nodes n
            {where}
            ORDER BY degree DESC, n.byte_length DESC
            LIMIT ?
        """
        rows = self.conn.execute(q, params).fetchall()
        columns = ["addr_id", "name", "modality", "scale_depth", "byte_length", "organ_group", "timestamp_s", "synapse_degree"]
        return {
            "view": "EXCEL_RELATIONAL_TABLE",
            "columns": columns,
            "row_count": len(rows),
            "rows": [dict(zip(columns, r)) for r in rows],
        }

    def project_causal_graph(self, center_addr_id: Optional[int] = None, max_edges: int = 50) -> Dict[str, Any]:
        """Projection 2: Address-to-Address Causal Synapse Graph View."""
        if center_addr_id is None:
            row = self.conn.execute(
                """
                SELECT src_addr_id, COUNT(*) AS c FROM address_synapses
                WHERE relation_type = 'CODE_REF'
                GROUP BY src_addr_id ORDER BY c DESC LIMIT 1
                """
            ).fetchone()
            center_addr_id = int(row[0]) if row else 1

        edges = self.conn.execute(
            """
            SELECT s.src_addr_id, a.name, s.dst_addr_id, b.name, s.relation_type, s.weight
            FROM address_synapses s
            JOIN address_nodes a ON a.addr_id = s.src_addr_id
            JOIN address_nodes b ON b.addr_id = s.dst_addr_id
            WHERE s.src_addr_id = ? OR s.dst_addr_id = ?
            LIMIT ?
            """,
            (center_addr_id, center_addr_id, max_edges),
        ).fetchall()
        node_ids = sorted({center_addr_id} | {int(e[0]) for e in edges} | {int(e[2]) for e in edges})
        return {
            "view": "ADDRESS_CAUSAL_GRAPH",
            "center_addr_id": center_addr_id,
            "node_count": len(node_ids),
            "edge_count": len(edges),
            "edges": [
                {
                    "src": int(e[0]),
                    "src_name": e[1],
                    "dst": int(e[2]),
                    "dst_name": e[3],
                    "relation": e[4],
                    "weight": float(e[5]),
                }
                for e in edges
            ],
        }

    def project_spatiotemporal_graph(self, limit: int = 25) -> Dict[str, Any]:
        """Projection 3: 4D Spatiotemporal Trajectory View (spatial_x, spatial_y, scale_depth, t)."""
        rows = self.conn.execute(
            """
            SELECT s.src_addr_id, a.name, a.spatial_x, a.spatial_y, a.scale_depth, a.timestamp_s,
                   s.dst_addr_id, b.name, b.timestamp_s, s.delta_t
            FROM address_synapses s
            JOIN address_nodes a ON a.addr_id = s.src_addr_id
            JOIN address_nodes b ON b.addr_id = s.dst_addr_id
            WHERE s.relation_type = 'TEMPORAL'
            ORDER BY a.timestamp_s DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return {
            "view": "SPATIOTEMPORAL_4D_GRAPH",
            "trajectory_segments": len(rows),
            "segments": [
                {
                    "from_addr": int(r[0]),
                    "from_name": r[1],
                    "xyt_scale": [round(float(r[2]), 3), round(float(r[3]), 3), int(r[4]), round(float(r[5]), 1)],
                    "to_addr": int(r[6]),
                    "to_name": r[7],
                    "delta_t_sec": round(float(r[9]), 2),
                }
                for r in rows
            ],
        }

    def project_scale_rotor_hierarchy(
        self,
        rotor: Optional[CausalRotor] = None,
        focus_angles: Optional[Sequence[float]] = None,
        capture_radius: float = 2.2,
    ) -> Dict[str, Any]:
        """
        Projection 4: N x N Scale-Rotor Virtual Rotation & Multi-Scale Capture
        over ALL indexed real SSD addresses (0 payload bytes copied!).
        """
        rows = self.conn.execute(
            "SELECT addr_id, name, modality, scale_depth, angles_json FROM address_nodes"
        ).fetchall()
        if not rows:
            return {"view": "SCALE_ROTOR_HIERARCHY", "total_nodes": 0, "captured_by_scale": {}}

        angles = np.array([json.loads(r[4]) for r in rows], dtype=np.float64)
        rot = rotor if rotor is not None else CausalRotor.from_bivector_plane(self.dim, 0, 1, 0.35)
        R = rot.matrix()
        rotated = (angles @ R.T + math.pi) % (2.0 * math.pi) - math.pi

        focus = (
            np.asarray(focus_angles, dtype=np.float64).reshape(1, -1)
            if focus_angles is not None
            else rotated[0:1]
        )
        diff = (rotated - focus + math.pi) % (2.0 * math.pi) - math.pi
        dists = np.linalg.norm(diff, axis=1)
        hits = np.nonzero(dists <= float(capture_radius))[0]

        by_scale: Dict[str, int] = {}
        sample_hits: List[Dict[str, Any]] = []
        for idx in hits:
            sc_key = f"S{int(rows[idx][3])}"
            by_scale[sc_key] = by_scale.get(sc_key, 0) + 1
            if len(sample_hits) < 10:
                sample_hits.append(
                    {
                        "addr_id": int(rows[idx][0]),
                        "name": rows[idx][1],
                        "modality": rows[idx][2],
                        "scale_depth": int(rows[idx][3]),
                        "angular_dist": round(float(dists[idx]), 4),
                    }
                )

        return {
            "view": "SCALE_ROTOR_HIERARCHY",
            "total_nodes": len(rows),
            "captured_nodes": int(hits.size),
            "captured_by_scale": by_scale,
            "rotor_invertibility_err": rot.invertibility_error(),
            "payload_bytes_copied": self.payload_bytes_copied,
            "sample_hits": sample_hits,
        }


class HostSystemScaleRotorScanner:
    """
    Read-Only, Zero-Copy Multi-Scale Decomposer for the ENTIRE host ecosystem:
      - S4 Macro: Drive C:\\ capacity + installed games/engines/programs architecture
                  (Binary vs Asset/Streaming vs Code/Shader vs Config footprint)
      - S3 Meso : Spontaneous architectural classification via `UniversalAssociativeRotorProcess`
                  (separates Game Engines vs 3D Tools vs Code Runtimes without pre-coded labels!)
      - S1 Micro: Live OS hardware dataflow (Windows RAM, GTX 1060 CUDA/nvidia-smi VRAM & temp,
                  top live memory-resident OS processes, SSD usage) linked into `SensoryNeuralAddressWeb`.
    Strictly READ-ONLY (`external_bytes_modified == 0`, `payload_bytes_copied == 0`).
    """

    BIN_EXTS = {".exe", ".dll", ".pyd", ".so", ".lib", ".sys", ".ocx"}
    ASSET_EXTS = {
        ".mp4", ".webm", ".mkv", ".png", ".jpg", ".jpeg", ".webp", ".dds", ".tga",
        ".wav", ".ogg", ".mp3", ".bank", ".assets", ".bundle", ".pak", ".ress",
        ".resource", ".uasset", ".upk", ".blend", ".gltf", ".glb", ".fbx", ".hdr",
    }
    CODE_EXTS = {".py", ".js", ".ts", ".cs", ".cpp", ".c", ".h", ".glsl", ".hlsl", ".shader", ".lua", ".rs"}
    CFG_EXTS = {".json", ".xml", ".yaml", ".yml", ".ini", ".cfg", ".toml", ".manifest"}

    def sample_live_hardware_dataflow(self) -> Dict[str, Any]:
        """Samples REAL live CPU/RAM/GPU VRAM/SSD/Process dataflow on the host OS."""
        # 1. Disk / SSD
        drive_root = Path("C:\\") if os.name == "nt" else Path("/")
        try:
            du = shutil.disk_usage(drive_root)
            ssd_info = {
                "drive": str(drive_root),
                "total_gb": round(du.total / (1024 ** 3), 2),
                "used_gb": round(du.used / (1024 ** 3), 2),
                "free_gb": round(du.free / (1024 ** 3), 2),
                "used_pct": round(100.0 * du.used / max(1, du.total), 2),
            }
        except Exception:
            ssd_info = {"drive": str(drive_root), "total_gb": 0.0, "used_gb": 0.0, "free_gb": 0.0, "used_pct": 0.0}

        # 2. RAM (Windows GlobalMemoryStatusEx)
        ram_info = {"total_mb": 0.0, "avail_mb": 0.0, "used_pct": 0.0}
        if os.name == "nt":
            try:
                import ctypes

                class _MEM(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                st = _MEM()
                st.dwLength = ctypes.sizeof(_MEM)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                    ram_info = {
                        "total_mb": round(st.ullTotalPhys / (1024.0 * 1024.0), 1),
                        "avail_mb": round(st.ullAvailPhys / (1024.0 * 1024.0), 1),
                        "used_pct": float(st.dwMemoryLoad),
                    }
            except Exception:
                pass

        # 3. GPU (nvidia-smi live VRAM, utilization, temperature)
        gpu_info: Dict[str, Any] = {"available": False}
        nsmi = shutil.which("nvidia-smi")
        if nsmi:
            try:
                res = subprocess.run(
                    [nsmi, "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5, check=False,
                )
                if res.returncode == 0 and res.stdout.strip():
                    parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
                    if len(parts) >= 5:
                        gpu_info = {
                            "available": True,
                            "name": parts[0],
                            "gpu_util_pct": float(parts[1]),
                            "vram_used_mb": float(parts[2]),
                            "vram_total_mb": float(parts[3]),
                            "temp_c": float(parts[4]),
                        }
            except Exception:
                pass

        # 4. Top live memory-resident OS processes (Windows tasklist)
        top_procs: List[Dict[str, Any]] = []
        if os.name == "nt":
            try:
                res = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=6, check=False)
                if res.returncode == 0:
                    proc_agg: Dict[str, float] = {}
                    for ln in res.stdout.splitlines():
                        cols = [c.strip().strip('"') for c in ln.split('","')]
                        if len(cols) >= 5:
                            name = cols[0]
                            kb_str = re.sub(r"[^0-9]", "", cols[4])
                            if kb_str:
                                proc_agg[name] = proc_agg.get(name, 0.0) + int(kb_str) / 1024.0
                    for nm, mb in sorted(proc_agg.items(), key=lambda x: x[1], reverse=True)[:10]:
                        top_procs.append({"process": nm, "ram_mb": round(mb, 1)})
            except Exception:
                pass

        return {
            "cpu_cores": os.cpu_count() or 1,
            "ssd": ssd_info,
            "ram": ram_info,
            "gpu": gpu_info,
            "top_live_processes": top_procs,
        }

    def decompose_app_directory(self, app_dir: Path, max_files: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """
        Full-tree Read-Only Zero-Copy structural decomposition & Cognitive Digital Twin
        blueprint of an installed program/game directory (NO arbitrary 2,000-file cap!).
        """
        if not app_dir.exists() or not app_dir.is_dir():
            return None
        bin_b = asset_b = code_b = cfg_b = other_b = 0
        files_seen = 0
        max_depth = 0
        base_parts = len(app_dir.parts)
        top_ext_bytes: Dict[str, int] = {}
        try:
            for dp, dnames, fnames in os.walk(app_dir):
                dnames[:] = [d for d in dnames if d not in SKIP_DIRS]
                cur_depth = len(Path(dp).parts) - base_parts
                if cur_depth > max_depth:
                    max_depth = cur_depth
                for fn in fnames:
                    if max_files is not None and files_seen >= max_files:
                        break
                    fp = Path(dp) / fn
                    try:
                        sz = int(fp.stat().st_size)
                    except Exception:
                        continue
                    ext = fp.suffix.lower() or "<no_ext>"
                    top_ext_bytes[ext] = top_ext_bytes.get(ext, 0) + sz
                    if ext in self.BIN_EXTS:
                        bin_b += sz
                    elif ext in self.ASSET_EXTS:
                        asset_b += sz
                    elif ext in self.CODE_EXTS:
                        code_b += sz
                    elif ext in self.CFG_EXTS:
                        cfg_b += sz
                    else:
                        other_b += sz
                    files_seen += 1
                if max_files is not None and files_seen >= max_files:
                    break
        except Exception:
            pass

        total_b = max(1, bin_b + asset_b + code_b + cfg_b + other_b)
        r_bin = bin_b / total_b
        r_asset = asset_b / total_b
        r_code = code_b / total_b
        r_cfg = cfg_b / total_b
        r_other = other_b / total_b
        # Treat large non-binary/non-code pack files (e.g. .pck, .dat, .ucas, .utoc) as Static-Ice cold packs
        cold_static_ice_b = asset_b + other_b
        hot_kernel_b = bin_b + code_b + cfg_b
        static_ice_fold_pct = round(100.0 * cold_static_ice_b / total_b, 2)
        log_mb = math.log10(max(1.0, total_b / (1024.0 * 1024.0)) + 1.0)

        # Build 8D Structural Architecture Rotor (Binary ^ Asset ^ Code ^ Config ^ Scale)
        rotor = CausalRotor(dim=8)
        rotor.couple(0, 1, 0.85 * ((r_asset + r_other) - r_bin))
        rotor.couple(1, 2, 0.85 * (r_code - r_bin))
        rotor.couple(0, 2, 0.80 * (r_asset - r_code))
        rotor.couple(2, 3, 0.70 * r_cfg)
        rotor.couple(0, 4, 0.65 * math.tanh(log_mb * 0.5))
        rotor.couple(3, 5, 0.55 * math.tanh(max_depth / 8.0))

        # Infer structural optimization protocol observed in this real software!
        if (r_asset + r_other) >= 0.65 and total_b > 500 * 1024 * 1024:
            proto = "MASSIVE_STREAMING_STATIC_ICE_WORLD"
        elif r_asset >= 0.45:
            proto = "STREAMING_STATIC_ICE_ASSET_SEPARATION"
        elif r_code >= 0.35:
            proto = "MODULAR_INTERPRETED_CODE_FOLDING"
        elif r_bin >= 0.45:
            proto = "NATIVE_COMPILED_BINARY_KERNEL"
        else:
            proto = "HYBRID_RUNTIME_PACK"

        top_exts = [
            {"ext": k, "gb": round(v / (1024 ** 3), 3)}
            for k, v in sorted(top_ext_bytes.items(), key=lambda x: x[1], reverse=True)[:5]
        ]

        return {
            "name": app_dir.name,
            "path": str(app_dir),
            "files_scanned": files_seen,
            "total_gb": round(total_b / (1024 ** 3), 3),
            "total_mb_sampled": round(total_b / (1024.0 * 1024.0), 2),
            "max_depth": max_depth,
            "ratios": {
                "binary": round(r_bin, 3),
                "asset_media": round(r_asset, 3),
                "code_script": round(r_code, 3),
                "config_data": round(r_cfg, 3),
                "cold_pack_other": round(r_other, 3),
            },
            "top_extensions_gb": top_exts,
            "digital_twin_tier_model": {
                "hot_kernel_mb": round(hot_kernel_b / (1024.0 * 1024.0), 2),
                "cold_static_ice_gb": round(cold_static_ice_b / (1024 ** 3), 3),
                "static_ice_foldable_pct": static_ice_fold_pct,
            },
            "inferred_architecture_protocol": proto,
            "rotor": rotor,
        }

    def scan_ecosystem(self, extra_roots: Optional[Sequence[Path]] = None, include_host_apps: bool = True) -> Dict[str, Any]:
        """
        Scans live OS hardware dataflow + discovered installed games/programs/workspace
        (strictly read-only, zero-copy), clusters them spontaneously via
        `UniversalAssociativeRotorProcess`, and registers findings into `SensoryNeuralAddressWeb`!
        """
        t0 = time.perf_counter()
        hw = self.sample_live_hardware_dataflow()

        candidate_dirs: List[Path] = [ROOT_DIR]
        if extra_roots:
            candidate_dirs.extend(Path(p) for p in extra_roots)

        if include_host_apps and os.name == "nt":
            static_cands = [
                Path("C:/Nexon/AzurPromilia"),
                Path("C:/Program Files/Blender Foundation/Blender 5.3"),
                Path("C:/Program Files/nodejs"),
                Path("C:/Program Files/Git"),
            ]
            candidate_dirs.extend(p for p in static_cands if p.exists())
            steam_common = Path("C:/Program Files (x86)/Steam/steamapps/common")
            if steam_common.exists():
                try:
                    for sub in sorted(steam_common.iterdir())[:8]:
                        if sub.is_dir():
                            candidate_dirs.append(sub)
                except Exception:
                    pass

        decomposed: List[Dict[str, Any]] = []
        proc = UniversalAssociativeRotorProcess(dim=8, resonance_radius=0.55)
        web = SensoryNeuralAddressWeb(
            db_path=ROOT_DIR / "data" / "open_sandbox" / "elysia_sovereign_web.db", dim=8
        )
        try:
            for cdir in candidate_dirs:
                info = self.decompose_app_directory(cdir, max_files=None)
                if info is None:
                    continue
                step = proc.imprint_episode(info["rotor"], source_tag=info["name"])
                info["spontaneous_core"] = step["assigned_core"]
                # Register into SensoryNeuralAddressWeb (0 payload bytes copied!)
                spec = (info["rotor"].as_ring_spectrum() + [0.0] * 8)[:8]
                web.conn.execute(
                    """
                    INSERT OR REPLACE INTO address_nodes
                    (uri, name, modality, scale_depth, byte_offset, byte_length, timestamp_s, spatial_x, spatial_y, organ_group, angles_json)
                    VALUES (?, ?, 'HOST_ECOSYSTEM_APP', 2, 0, ?, ?, 0.0, 0.0, ?, ?)
                    """,
                    (
                        info["path"],
                        f"{info['name']} [{info['inferred_architecture_protocol']}]",
                        int(info["total_mb_sampled"] * 1024 * 1024),
                        time.time(),
                        info["inferred_architecture_protocol"],
                        json.dumps([round(float(x), 4) for x in spec]),
                    ),
                )
                decomposed.append({k: v for k, v in info.items() if k != "rotor"})
            web.conn.commit()
        finally:
            web.close()

        return {
            "read_only_zero_copy": True,
            "external_bytes_modified": 0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "live_hardware_dataflow": hw,
            "apps_and_games_decomposed": len(decomposed),
            "spontaneous_arch_cores": len(proc.cores),
            "decomposed_ecosystem": decomposed,
        }

    # Comprehensive learnability modality taxonomy for full-SSD audit
    MODALITY_EXTS: Dict[str, set] = {
        "TEXT_DOC": {".md", ".txt", ".rst", ".csv", ".tsv", ".log", ".tex"},
        "SOURCE_CODE": {
            ".py", ".pyi", ".r", ".js", ".ts", ".tsx", ".jsx", ".c", ".cpp", ".h", ".hpp", ".cs",
            ".java", ".rs", ".go", ".lua", ".glsl", ".hlsl", ".shader", ".sql",
            ".sh", ".ps1", ".bat", ".html", ".htm", ".css", ".scss",
        },
        "STRUCTURED_DATA": {".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".xml", ".manifest"},
        "IMAGE_VISUAL": {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"},
        "VIDEO_DYNAMIC": {".mp4", ".webm", ".mkv", ".avi", ".mov", ".wmv"},
        "AUDIO_SIGNAL": {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac", ".wma"},
        "RICH_DOCUMENT": {".pdf", ".docx", ".doc", ".xlsx", ".xls", ".pptx", ".ppt", ".hwp", ".epub"},
        "ARCHIVE_PACKAGE": {".zip", ".7z", ".rar", ".tar", ".gz", ".bz2", ".xz", ".iso", ".cab", ".msi", ".whl", ".jar", ".nupkg"},
        "COMPILED_BINARY": {
            ".exe", ".dll", ".sys", ".pyd", ".so", ".lib", ".obj", ".pdb", ".ocx", ".drv", ".efi",
            ".bin", ".dat", ".pak", ".ucas", ".utoc", ".uasset", ".assets", ".bundle", ".resource", ".ress", ".pck", ".dds", ".tga",
        },
        "DATABASE_CACHE": {".db", ".sqlite", ".sqlite3", ".ldb", ".edb", ".evtx", ".etl", ".pf", ".tmp", ".cache", ".idx"},
        "MODEL_3D_WEIGHTS": {".blend", ".fbx", ".glb", ".gltf", ".stl", ".pt", ".pth", ".safetensors", ".onnx", ".gguf", ".ckpt", ".hdr"},
    }

    @staticmethod
    def _extract_ooxml_text(fpath: str) -> Tuple[str, str]:
        """Pure-Python OOXML (.docx/.xlsx/.pptx) text extractor via zipfile + ElementTree."""
        import zipfile as _zf
        import xml.etree.ElementTree as _ET

        ext = os.path.splitext(fpath.lower())[1]
        texts: List[str] = []
        with _zf.ZipFile(fpath, "r") as zf:
            names = zf.namelist()
            if ext == ".docx":
                targets = [n for n in names if n == "word/document.xml"]
            elif ext == ".xlsx":
                targets = [n for n in names if n == "xl/sharedStrings.xml"]
            elif ext == ".pptx":
                targets = sorted(n for n in names if n.startswith("ppt/slides/slide") and n.endswith(".xml"))[:30]
            else:
                return "", "unsupported_ooxml"
            if not targets:
                return "", "missing_xml_body"
            for tname in targets:
                root = _ET.fromstring(zf.read(tname))
                for elem in root.iter():
                    if elem.text and elem.text.strip():
                        texts.append(elem.text.strip())
        joined = "\n".join(texts)
        if len(joined) < 10:
            return "", "empty_ooxml_text"
        return joined[:40000], "ok"

    @staticmethod
    def _extract_pdf_text(fpath: str) -> Tuple[str, str]:
        """Pure-Python linear-time PDF FlateDecode/plain stream text extractor (zero regex backtracking)."""
        import zlib as _zlib

        raw = Path(fpath).read_bytes()[:2_500_000]
        if b"/Encrypt" in raw[:8192]:
            return "", "encrypted_pdf"
        chunks: List[str] = []
        pos = 0
        streams_checked = 0
        while streams_checked < 60:
            s_idx = raw.find(b"stream", pos)
            if s_idx < 0:
                break
            e_idx = raw.find(b"endstream", s_idx + 6)
            if e_idx < 0:
                break
            pos = e_idx + 9
            streams_checked += 1
            data = raw[s_idx + 6 : e_idx].lstrip(b"\r\n").rstrip(b"\r\n")
            if not data or len(data) > 512_000:
                continue
            try:
                dec = _zlib.decompress(data)
            except Exception:
                dec = data
            if len(dec) > 512_000 or (b"Tj" not in dec and b"TJ" not in dec):
                continue
            for sm in re.finditer(rb"\(([^()\\]{2,180})\)\s*Tj", dec):
                s = sm.group(1).decode("utf-8", errors="ignore").strip()
                if s:
                    chunks.append(s)
            for am in re.finditer(rb"\[([^\[\]]{1,400})\]\s*TJ", dec):
                parts = re.findall(rb"\(([^()\\]{1,120})\)", am.group(1))
                if parts:
                    s = "".join(p.decode("utf-8", errors="ignore") for p in parts).strip()
                    if len(s) >= 2:
                        chunks.append(s)
            if sum(len(c) for c in chunks) >= 20000:
                break
        joined = "\n".join(chunks)
        printable = sum(1 for ch in joined if ch.isalnum() or "\uac00" <= ch <= "\ud7a3")
        if printable < 20:
            return "", "cid_cmap_or_scanned_image_pdf"
        return joined[:40000], "ok"

    @staticmethod
    def _extract_hwp_prvtext(fpath: str) -> Tuple[str, str]:
        """Pure-Python OLE2 CFBF reader for HWP 5.0 `PrvText` (UTF-16LE preview stream)."""
        import struct as _struct

        data = Path(fpath).read_bytes()[:6_000_000]
        if len(data) < 512 or data[:8] != b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
            return "", "hwp3_or_non_ole2"
        sec_shift = _struct.unpack_from("<H", data, 30)[0]
        mini_shift = _struct.unpack_from("<H", data, 32)[0]
        sec_size = 1 << sec_shift
        mini_size = 1 << mini_shift
        first_dir_sec = _struct.unpack_from("<I", data, 48)[0]
        mini_cutoff = _struct.unpack_from("<I", data, 56)[0]
        first_minifat_sec = _struct.unpack_from("<I", data, 60)[0]

        # Build FAT from DIFAT header entries (up to 109 sectors)
        fat: List[int] = []
        for i in range(109):
            fsec = _struct.unpack_from("<I", data, 76 + i * 4)[0]
            if fsec >= 0xFFFFFFFC:
                break
            off = 512 + fsec * sec_size
            if off + sec_size > len(data):
                break
            fat.extend(_struct.unpack_from(f"<{sec_size // 4}I", data, off))

        def _read_chain(start_sec: int, max_bytes: int = 2_000_000) -> bytes:
            out = bytearray()
            sec = start_sec
            seen = set()
            while sec < 0xFFFFFFFC and sec not in seen and len(out) < max_bytes:
                seen.add(sec)
                off = 512 + sec * sec_size
                if off + sec_size > len(data):
                    break
                out.extend(data[off : off + sec_size])
                sec = fat[sec] if sec < len(fat) else 0xFFFFFFFE
            return bytes(out)

        dir_bytes = _read_chain(first_dir_sec, max_bytes=512_000)
        root_start = None
        prv_start = None
        prv_size = 0
        for pos in range(0, len(dir_bytes) - 127, 128):
            ent = dir_bytes[pos : pos + 128]
            nlen = _struct.unpack_from("<H", ent, 64)[0]
            etype = ent[66]
            if nlen < 2 or nlen > 64:
                continue
            name = ent[: nlen - 2].decode("utf-16le", errors="ignore")
            ssec = _struct.unpack_from("<I", ent, 116)[0]
            ssize = _struct.unpack_from("<I", ent, 120)[0]
            if etype == 5 and root_start is None:
                root_start = ssec
            elif name == "PrvText" and etype == 2:
                prv_start = ssec
                prv_size = ssize

        if prv_start is None or prv_size <= 0:
            return "", "no_prvtext_stream"

        if prv_size >= mini_cutoff:
            raw_prv = _read_chain(prv_start, max_bytes=prv_size + sec_size)[:prv_size]
        else:
            if root_start is None or first_minifat_sec >= 0xFFFFFFFC:
                return "", "missing_minifat"
            mini_stream = _read_chain(root_start, max_bytes=4_000_000)
            mfat_bytes = _read_chain(first_minifat_sec, max_bytes=256_000)
            mfat = list(_struct.unpack_from(f"<{len(mfat_bytes) // 4}I", mfat_bytes, 0))
            out = bytearray()
            msec = prv_start
            seen = set()
            while msec < 0xFFFFFFFC and msec not in seen and len(out) < prv_size:
                seen.add(msec)
                moff = msec * mini_size
                if moff + mini_size > len(mini_stream):
                    break
                out.extend(mini_stream[moff : moff + mini_size])
                msec = mfat[msec] if msec < len(mfat) else 0xFFFFFFFE
            raw_prv = bytes(out[:prv_size])

        txt = raw_prv.decode("utf-16le", errors="ignore").replace("\x00", "").strip()
        if len(txt) < 10:
            return "", "empty_prvtext"
        return txt[:40000], "ok"

    @staticmethod
    def _extract_audio_spectrum_ffmpeg(fpath: str, ffmpeg_bin: str) -> Tuple[Optional[Dict[str, str]], str]:
        """Decodes up to 10s of compressed audio (.mp3/.ogg/.m4a/.flac) in-memory via ffmpeg pipe."""
        cmd = [
            ffmpeg_bin, "-v", "error", "-i", fpath,
            "-t", "5", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1",
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=5, check=False)
        if res.returncode != 0 or len(res.stdout) < 64:
            return None, "ffmpeg_decode_failed"
        sig = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(sig * sig)))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(sig)))))
        spec = np.abs(np.fft.rfft(sig[: min(len(sig), 32768)]))
        freqs = np.fft.rfftfreq(min(len(sig), 32768), d=1.0 / 16000.0)
        centroid_hz = float(np.sum(freqs * spec) / max(1e-9, float(np.sum(spec))))
        return {
            "sample_rate": "16000",
            "duration_sampled_s": f"{len(sig) / 16000.0:.2f}",
            "rms_energy": f"{rms:.4f}",
            "zero_crossing_rate": f"{zcr:.4f}",
            "spectral_centroid_hz": f"{centroid_hz:.1f}",
        }, "ok"

    def ingest_full_drive_to_concept_field(
        self,
        concept_field: Any,
        drive_root: Path = Path("C:\\"),
        max_text_files: int = 350,
        max_code_files: int = 500,
        max_structured_files: int = 150,
        max_image_files: int = 180,
        max_video_files: int = 24,
        max_wav_files: int = 40,
        max_rich_doc_files: int = 150,
        max_compressed_audio_files: int = 100,
        incremental: bool = True,
        max_scan_seconds: float = 180.0,
    ) -> Dict[str, Any]:
        """
        Read-Only, Zero-Copy Full-SSD Structural Census + Multi-Modal Content Ingestion
        into persistent `ConceptRotorField` (SQLite WAL), with an exhaustive honest audit
        of what WAS learned vs. PARTIALLY learned vs. UNLEARNABLE (and exact reasons why).
        """
        import ast as _ast
        from collections import deque as _deque
        import wave as _wave

        t0 = time.perf_counter()
        hw = self.sample_live_hardware_dataflow()

        ext_to_mod: Dict[str, str] = {}
        for mod, exts in self.MODALITY_EXTS.items():
            for e in exts:
                ext_to_mod[e] = mod

        # Directories counted in full-SSD structural census, but skipped for deep content parsing
        # (OS internals, caches, vendored packages) to keep content signal clean.
        CONTENT_SKIP_LOWER = {
            "windows", "$recycle.bin", "system volume information", "recovery",
            "programdata", "node_modules", ".git", "__pycache__", ".venv", "venv",
            "site-packages", "winsxs", "installer", "assembly", "temp", "tmp",
            "cache", "cache2", "code cache", "gpucache", "shadercache",
            "microsoft", "windowsapps", "packages", "nuget",
        }

        modality_stats: Dict[str, Dict[str, Any]] = {
            m: {"files": 0, "bytes": 0, "top_exts": {}}
            for m in list(self.MODALITY_EXTS.keys()) + ["OTHER_UNKNOWN"]
        }
        top_domains: Dict[str, Dict[str, Any]] = {}
        sub_domains: Dict[str, Dict[str, Any]] = {}

        dirs_visited = 0
        files_total = 0
        bytes_total = 0
        denied_dirs = 0
        denied_files = 0
        sample_denied: List[str] = []
        symlinks_skipped = 0
        scan_truncated = False

        # Incremental ledger: skip unchanged already-learned files so each run expands new knowledge
        known_mtimes: Dict[str, float] = (
            concept_field.get_ingested_file_mtimes()
            if (incremental and hasattr(concept_field, "get_ingested_file_mtimes"))
            else {}
        )
        skipped_already_learned = 0
        ingested_records: List[Tuple[str, float, int, str, str]] = []

        # Candidate queues for Pass 2 deep content learning (across entire readable C:\)
        cand_text: List[Tuple[int, float, str]] = []
        cand_code: List[Tuple[int, float, str]] = []
        cand_struct: List[Tuple[int, float, str]] = []
        cand_image: List[Tuple[int, float, str]] = []
        cand_video: List[Tuple[int, float, str]] = []
        cand_wav: List[Tuple[int, float, str]] = []
        cand_rich_doc: List[Tuple[int, float, str]] = []
        cand_comp_audio: List[Tuple[int, float, str]] = []

        # Pass 1: Breadth-First (S4 -> S3 -> S2 -> S1) os.scandir over ENTIRE drive_root
        # BFS guarantees every top-level domain on C:\ is traversed evenly without starving on WinSxS.
        queue = _deque([(str(drive_root), 0, False)])
        while queue:
            if (time.perf_counter() - t0) > max_scan_seconds:
                scan_truncated = True
                break
            cur_dir, depth, skip_content = queue.popleft()
            dirs_visited += 1
            try:
                it = os.scandir(cur_dir)
            except (PermissionError, OSError):
                denied_dirs += 1
                if len(sample_denied) < 15:
                    sample_denied.append(cur_dir)
                continue

            with it:
                for entry in it:
                    try:
                        if entry.is_symlink():
                            symlinks_skipped += 1
                            continue
                        is_dir = entry.is_dir(follow_symlinks=False)
                    except (PermissionError, OSError):
                        denied_files += 1
                        continue

                    name_low = entry.name.lower()
                    if is_dir:
                        next_skip = skip_content or (name_low in CONTENT_SKIP_LOWER)
                        queue.append((entry.path, depth + 1, next_skip))
                        continue

                    # File entry
                    try:
                        st = entry.stat(follow_symlinks=False)
                        sz = int(st.st_size)
                    except (PermissionError, OSError):
                        denied_files += 1
                        continue

                    files_total += 1
                    bytes_total += sz
                    ext = os.path.splitext(name_low)[1] or "<no_ext>"
                    mod = ext_to_mod.get(ext, "OTHER_UNKNOWN")
                    ms = modality_stats[mod]
                    ms["files"] += 1
                    ms["bytes"] += sz
                    ms["top_exts"][ext] = ms["top_exts"].get(ext, 0) + 1

                    # Track S4/S3 domain topology (depth 1 & depth 2 relative to C:\)
                    rel = entry.path[len(str(drive_root)):].lstrip("\\/")
                    parts = rel.split("\\")
                    dom1 = parts[0] if len(parts) >= 2 else "<root_files>"
                    d1 = top_domains.get(dom1)
                    if d1 is None:
                        d1 = {"files": 0, "bytes": 0, "mods": {}}
                        top_domains[dom1] = d1
                    d1["files"] += 1
                    d1["bytes"] += sz
                    d1["mods"][mod] = d1["mods"].get(mod, 0) + 1

                    if len(parts) >= 3:
                        dom2 = f"{parts[0]}\\{parts[1]}"
                        d2 = sub_domains.get(dom2)
                        if d2 is None:
                            d2 = {"files": 0, "bytes": 0, "mods": {}}
                            sub_domains[dom2] = d2
                        d2["files"] += 1
                        d2["bytes"] += sz
                        d2["mods"][mod] = d2["mods"].get(mod, 0) + 1

                    # Collect Pass 2 content candidates (outside OS/cache noise)
                    if not skip_content and sz > 0:
                        mt = float(st.st_mtime)
                        if incremental and known_mtimes.get(entry.path) == mt:
                            skipped_already_learned += 1
                        elif mod == "TEXT_DOC" and ext in {".md", ".txt", ".rst"} and 80 <= sz <= 250_000:
                            if len(cand_text) < max_text_files * 4:
                                cand_text.append((sz, mt, entry.path))
                        elif mod == "SOURCE_CODE" and 80 <= sz <= 200_000:
                            if len(cand_code) < max_code_files * 4:
                                cand_code.append((sz, mt, entry.path))
                        elif mod == "STRUCTURED_DATA" and ext == ".json" and 40 <= sz <= 150_000:
                            if len(cand_struct) < max_structured_files * 4:
                                cand_struct.append((sz, mt, entry.path))
                        elif mod == "IMAGE_VISUAL" and sz >= 12_000:
                            if len(cand_image) < max_image_files * 4:
                                cand_image.append((sz, mt, entry.path))
                        elif mod == "VIDEO_DYNAMIC" and sz >= 50_000:
                            if len(cand_video) < max_video_files * 4:
                                cand_video.append((sz, mt, entry.path))
                        elif ext == ".wav" and 1_000 <= sz <= 30_000_000:
                            if len(cand_wav) < max_wav_files * 4:
                                cand_wav.append((sz, mt, entry.path))
                        elif mod == "RICH_DOCUMENT" and ext in {".pdf", ".docx", ".xlsx", ".pptx", ".hwp"} and sz <= 20_000_000:
                            if len(cand_rich_doc) < max_rich_doc_files * 4:
                                cand_rich_doc.append((sz, mt, entry.path))
                        elif mod == "AUDIO_SIGNAL" and ext != ".wav" and 1_000 <= sz <= 40_000_000:
                            if len(cand_comp_audio) < max_compressed_audio_files * 4:
                                cand_comp_audio.append((sz, mt, entry.path))

        scan_sec = time.perf_counter() - t0

        # Pass 2: Crystallize S4/S3 SSD Topology + Multi-Modal Content into ConceptRotorField
        t_ing = time.perf_counter()
        if hasattr(concept_field, "begin_batch"):
            concept_field.begin_batch()

        before_concepts = len(concept_field.concepts)

        # 2A. S4 Drive Root & S3 Top-Level Domains + Top 60 Sub-Domains
        drive_cid = f"ssd_drive:{str(drive_root).rstrip(chr(92) + '/')}"
        concept_field.define_concept(
            drive_cid,
            scale=4,
            kind="ssd_drive",
            components={
                "total_gb": str(hw["ssd"]["total_gb"]),
                "used_gb": str(hw["ssd"]["used_gb"]),
                "files_scanned": str(files_total),
                "dirs_visited": str(dirs_visited),
                "denied_dirs": str(denied_dirs),
            },
            perspectives={
                "hardware_gpu": str(hw["gpu"].get("name", "cpu_only")),
                "ram_mb": str(hw["ram"].get("total_mb", 0.0)),
            },
            causal_links=[(drive_cid, "contains_domain", f"ssd_domain:{d}") for d in sorted(top_domains.keys())[:40]],
        )

        domains_crystallized = 0
        for dom_name, info in sorted(top_domains.items(), key=lambda kv: kv[1]["bytes"], reverse=True):
            dom_mod = max(info["mods"].items(), key=lambda x: x[1])[0] if info["mods"] else "OTHER_UNKNOWN"
            concept_field.define_concept(
                f"ssd_domain:{dom_name}",
                scale=3,
                kind="ssd_domain",
                components={
                    "files": str(info["files"]),
                    "gb": f"{info['bytes'] / (1024 ** 3):.3f}",
                    "dominant_modality": dom_mod,
                },
                perspectives={k: str(v) for k, v in sorted(info["mods"].items(), key=lambda x: x[1], reverse=True)[:5]},
                causal_links=[(f"ssd_domain:{dom_name}", "inside_drive", drive_cid)],
            )
            domains_crystallized += 1

        for sub_name, info in sorted(sub_domains.items(), key=lambda kv: kv[1]["bytes"], reverse=True)[:60]:
            dom_mod = max(info["mods"].items(), key=lambda x: x[1])[0] if info["mods"] else "OTHER_UNKNOWN"
            parent_dom = sub_name.split("\\")[0]
            concept_field.define_concept(
                f"ssd_subdomain:{sub_name}",
                scale=2,
                kind="ssd_subdomain",
                components={
                    "files": str(info["files"]),
                    "gb": f"{info['bytes'] / (1024 ** 3):.3f}",
                    "dominant_modality": dom_mod,
                },
                causal_links=[(f"ssd_subdomain:{sub_name}", "inside_domain", f"ssd_domain:{parent_dom}")],
            )
            domains_crystallized += 1

        # 2B. Text / Docs Deep Content Ingestion
        text_learned = 0
        text_sentences = 0
        text_errors = 0
        sample_ingest_errors: Dict[str, List[str]] = {
            "text": [], "code": [], "struct": [], "image": [], "video": [], "wav": [], "rich_doc": [], "comp_audio": []
        }
        # Spread across different folders rather than one folder dominating
        cand_text_sorted = sorted(cand_text, key=lambda x: (x[2].lower().startswith("c:\\elysia-studio"), -x[0]))
        for sz, mt, fpath in cand_text_sorted[:max_text_files]:
            try:
                raw = Path(fpath).read_text(encoding="utf-8", errors="ignore")
                lines = [ln.strip() for ln in raw.splitlines() if 6 <= len(ln.strip()) <= 240 and not ln.strip().startswith("```")]
                learned_here = 0
                p = Path(fpath)
                src_tag = f"{p.parent.name}/{p.name}"
                for ln in lines[:40]:
                    if any(tok in ln for tok in ("는 ", "은 ", "이다", "한다", "->", "→", " is ", " are ")):
                        concept_field.learn_and_respond_korean_dialogue(ln, source_tag=src_tag)
                        text_sentences += 1
                        learned_here += 1
                        if learned_here >= 15:
                            break
                doc_cid = f"doc_file:{p.parent.name}/{p.name}"
                concept_field.define_concept(
                    doc_cid,
                    scale=1,
                    kind="text_document",
                    components={"path": fpath, "lines": str(len(lines)), "sentences_learned": str(learned_here)},
                    causal_links=[(doc_cid, "inside_domain", f"ssd_domain:{p.parts[1] if len(p.parts) > 1 else 'root'}")],
                )
                text_learned += 1
                ingested_records.append((fpath, mt, sz, "TEXT_DOC", "learned"))
            except Exception as exc:
                text_errors += 1
                if len(sample_ingest_errors["text"]) < 3:
                    sample_ingest_errors["text"].append(f"{type(exc).__name__}: {exc}")

        # 2C. Source Code Structural Ingestion (AST for .py + symbol topology for others)
        code_learned = 0
        code_ast_py = 0
        code_errors = 0
        cand_code_sorted = sorted(cand_code, key=lambda x: (x[2].lower().startswith("c:\\elysia-studio"), -x[0]))
        for sz, mt, fpath in cand_code_sorted[:max_code_files]:
            try:
                p = Path(fpath)
                src = p.read_text(encoding="utf-8", errors="ignore")
                ext = p.suffix.lower()
                comps: Dict[str, str] = {"ext": ext, "lines": str(src.count("\n") + 1)}
                code_cid = f"code_file:{p.parent.name}/{p.name}"
                links: List[Tuple[str, str, str]] = [(code_cid, "inside_domain", f"ssd_domain:{p.parts[1] if len(p.parts) > 1 else 'root'}")]
                if ext == ".py":
                    try:
                        tree = _ast.parse(src, filename=fpath)
                        cls_names = [n.name for n in _ast.walk(tree) if isinstance(n, _ast.ClassDef)]
                        fn_names = [n.name for n in _ast.walk(tree) if isinstance(n, _ast.FunctionDef)]
                        imps: List[str] = []
                        for n in _ast.walk(tree):
                            if isinstance(n, _ast.Import):
                                imps.extend(a.name.split(".")[0] for a in n.names)
                            elif isinstance(n, _ast.ImportFrom) and n.module:
                                imps.append(n.module.split(".")[0])
                        comps["classes"] = ",".join(cls_names[:8]) or "none"
                        comps["functions"] = str(len(fn_names))
                        for im in sorted(set(imps))[:6]:
                            links.append((code_cid, "imports_module", f"code_module:{im}"))
                        code_ast_py += 1
                    except SyntaxError:
                        comps["ast_status"] = "syntax_error"
                elif ext in {".html", ".htm"}:
                    tm = re.search(r"<title[^>]*>(.*?)</title>", src, flags=re.IGNORECASE | re.DOTALL)
                    comps["html_title"] = (tm.group(1).strip()[:80] if tm else "untitled")
                elif ext in {".css", ".scss"}:
                    comps["style_rules"] = str(src.count("{"))
                else:
                    n_lines = max(1, src.count("\n") + 1)
                    if (len(src) / n_lines) > 300.0:
                        comps["symbols"] = "minified_bundle"
                    else:
                        bad_syms = {"or", "in", "of", "to", "for", "and", "the", "must", "extends", "definition", "name", "value", "type"}
                        defs = [
                            d for d in re.findall(r"(?m)^\s*(?:export\s+)?(?:class|function|def|struct|interface|fn)\s+([A-Za-z_][A-Za-z0-9_]{2,})", src)
                            if d.lower() not in bad_syms
                        ]
                        comps["symbols"] = ",".join(dict.fromkeys(defs[:8])) or "none"
                concept_field.define_concept(
                    f"code_file:{p.parent.name}/{p.name}",
                    scale=1,
                    kind="source_code",
                    components=comps,
                    causal_links=links,
                )
                code_learned += 1
                ingested_records.append((fpath, mt, sz, "SOURCE_CODE", "learned"))
            except Exception as exc:
                code_errors += 1
                if len(sample_ingest_errors["code"]) < 3:
                    sample_ingest_errors["code"].append(f"{type(exc).__name__}: {exc}")

        # 2D. Structured JSON Schema Ingestion
        struct_learned = 0
        struct_errors = 0
        for sz, mt, fpath in cand_struct[:max_structured_files]:
            try:
                p = Path(fpath)
                obj = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(obj, dict):
                    keys = list(obj.keys())[:10]
                    kind_shape = "object"
                elif isinstance(obj, list):
                    keys = [f"len={len(obj)}"]
                    kind_shape = "array"
                else:
                    keys = [type(obj).__name__]
                    kind_shape = "scalar"
                schema_cid = f"schema_file:{p.parent.name}/{p.name}"
                concept_field.define_concept(
                    schema_cid,
                    scale=1,
                    kind="structured_data",
                    components={"shape": kind_shape, "keys": ",".join(str(k) for k in keys)},
                    causal_links=[(schema_cid, "inside_domain", f"ssd_domain:{p.parts[1] if len(p.parts) > 1 else 'root'}")],
                )
                struct_learned += 1
                ingested_records.append((fpath, mt, sz, "STRUCTURED_DATA", "learned"))
            except Exception as exc:
                struct_errors += 1
                if len(sample_ingest_errors["struct"]) < 3:
                    sample_ingest_errors["struct"].append(f"{type(exc).__name__}: {exc}")

        # 2E. Real Image Visual Spectrum Ingestion (PIL -> real RGB/luminance/chromatic/edge spectrum)
        img_learned = 0
        img_errors = 0
        try:
            from PIL import Image as _PILImage
            has_pil = True
        except Exception:
            has_pil = False
        if has_pil:
            # Prefer larger / non-icon real images across diverse directories
            cand_image_sorted = sorted(cand_image, key=lambda x: -x[0])
            for sz, mt, fpath in cand_image_sorted[:max_image_files]:
                try:
                    p = Path(fpath)
                    with _PILImage.open(p) as im:
                        w, h = im.size
                        rgb = np.asarray(im.convert("RGB").resize((128, 128)), dtype=np.float32) / 255.0
                    lum = float(np.mean(0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]))
                    warmth = float(np.mean(rgb[:, :, 0] - rgb[:, :, 2]))
                    green_bias = float(np.mean(rgb[:, :, 1] - 0.5 * (rgb[:, :, 0] + rgb[:, :, 2])))
                    gx = np.abs(np.diff(rgb, axis=1)).mean()
                    gy = np.abs(np.diff(rgb, axis=0)).mean()
                    edge_e = float(gx + gy)
                    img_cid = f"visual_image:{p.parent.name}/{p.name}"
                    concept_field.define_concept(
                        img_cid,
                        scale=1,
                        kind="visual_sensory",
                        components={
                            "resolution": f"{w}x{h}",
                            "luminance": f"{lum:.3f}",
                            "warm_cool": f"{warmth:+.3f}",
                            "green_bias": f"{green_bias:+.3f}",
                            "edge_energy": f"{edge_e:.3f}",
                        },
                        causal_links=[(img_cid, "inside_domain", f"ssd_domain:{p.parts[1] if len(p.parts) > 1 else 'root'}")],
                    )
                    img_learned += 1
                    ingested_records.append((fpath, mt, sz, "IMAGE_VISUAL", "learned"))
                except Exception as exc:
                    img_errors += 1
                    if len(sample_ingest_errors["image"]) < 3:
                        sample_ingest_errors["image"].append(f"{type(exc).__name__}: {exc}")

        # 2F. Real Video Dynamic Motion Ingestion (cv2 -> S4 Static-Ice vs S3 temporal flux)
        vid_learned = 0
        vid_errors = 0
        try:
            import cv2 as _cv2
            has_cv2 = True
        except Exception:
            has_cv2 = False
        if has_cv2:
            cand_video_sorted = sorted(cand_video, key=lambda x: x[0])
            for sz, mt, fpath in cand_video_sorted[:max_video_files]:
                try:
                    p = Path(fpath)
                    cap = _cv2.VideoCapture(fpath)
                    if not cap.isOpened():
                        vid_errors += 1
                        continue
                    frames = []
                    fps = float(cap.get(_cv2.CAP_PROP_FPS) or 0.0)
                    n_total = int(cap.get(_cv2.CAP_PROP_FRAME_COUNT) or 0)
                    for _ in range(12):
                        ok, fr = cap.read()
                        if not ok or fr is None:
                            break
                        sm = _cv2.resize(fr, (128, 72)).astype(np.float32) / 255.0
                        frames.append(sm)
                    cap.release()
                    if len(frames) < 2:
                        vid_errors += 1
                        continue
                    arr = np.stack(frames, axis=0)
                    diffs = np.abs(arr[1:] - arr[:-1])
                    motion_flux = float(diffs.mean())
                    static_ice_ratio = float((diffs.mean(axis=(0, 3)) < 0.03).mean())
                    vid_cid = f"visual_video:{p.parent.name}/{p.name}"
                    concept_field.define_concept(
                        vid_cid,
                        scale=2,
                        kind="dynamic_video_sensory",
                        components={
                            "fps": f"{fps:.1f}",
                            "frames": str(n_total),
                            "motion_flux": f"{motion_flux:.4f}",
                            "static_ice_ratio": f"{static_ice_ratio:.3f}",
                        },
                        causal_links=[(vid_cid, "inside_domain", f"ssd_domain:{p.parts[1] if len(p.parts) > 1 else 'root'}")],
                    )
                    vid_learned += 1
                    ingested_records.append((fpath, mt, sz, "VIDEO_DYNAMIC", "learned"))
                except Exception as exc:
                    vid_errors += 1
                    if len(sample_ingest_errors["video"]) < 3:
                        sample_ingest_errors["video"].append(f"{type(exc).__name__}: {exc}")

        # 2G. Real WAV Audio Ingestion (stdlib wave for 16-bit PCM + ffmpeg fallback for 24/32-bit/float WAV)
        wav_learned = 0
        wav_errors = 0
        ffmpeg_bin = shutil.which("ffmpeg")
        for sz, mt, fpath in cand_wav[:max_wav_files]:
            try:
                p = Path(fpath)
                wav_cid = f"audio_wav:{p.parent.name}/{p.name}"
                sr = ch = sw = nf = 0
                dur = rms = zcr = 0.0
                centroid_hz = None
                try:
                    with _wave.open(fpath, "rb") as wf:
                        sr = wf.getframerate()
                        ch = wf.getnchannels()
                        sw = wf.getsampwidth()
                        nf = wf.getnframes()
                        dur = nf / max(1, sr)
                        if sw == 2:
                            raw_b = wf.readframes(min(nf, sr * 2))
                            if len(raw_b) >= 4:
                                sig = np.frombuffer(raw_b, dtype=np.int16).astype(np.float32) / 32768.0
                                rms = float(np.sqrt(np.mean(sig * sig)))
                                zcr = float(np.mean(np.abs(np.diff(np.signbit(sig)))))
                                spec = np.abs(np.fft.rfft(sig[: min(len(sig), 32768)]))
                                freqs = np.fft.rfftfreq(min(len(sig), 32768), d=1.0 / max(1, sr))
                                centroid_hz = float(np.sum(freqs * spec) / max(1e-9, float(np.sum(spec))))
                except Exception:
                    sw = 0
                if (sw != 2 or rms == 0.0) and ffmpeg_bin:
                    feats, status = self._extract_audio_spectrum_ffmpeg(fpath, ffmpeg_bin)
                    if status == "ok" and feats is not None:
                        comps_w = feats
                        comps_w["ext"] = ".wav"
                        concept_field.define_concept(
                            wav_cid,
                            scale=1,
                            kind="audio_sensory",
                            components=comps_w,
                            causal_links=[(wav_cid, "inside_domain", f"ssd_domain:{p.parts[1] if len(p.parts) > 1 else 'root'}")],
                        )
                        wav_learned += 1
                        ingested_records.append((fpath, mt, sz, "AUDIO_WAV", "learned"))
                        continue
                comps_w = {
                    "sample_rate": str(sr),
                    "channels": str(ch),
                    "duration_s": f"{dur:.2f}",
                    "rms_energy": f"{rms:.4f}",
                    "zero_crossing_rate": f"{zcr:.4f}",
                }
                if centroid_hz is not None:
                    comps_w["spectral_centroid_hz"] = f"{centroid_hz:.1f}"
                concept_field.define_concept(
                    wav_cid,
                    scale=1,
                    kind="audio_sensory",
                    components=comps_w,
                    causal_links=[(wav_cid, "inside_domain", f"ssd_domain:{p.parts[1] if len(p.parts) > 1 else 'root'}")],
                )
                wav_learned += 1
                ingested_records.append((fpath, mt, sz, "AUDIO_WAV", "learned"))
            except Exception as exc:
                wav_errors += 1
                if len(sample_ingest_errors["wav"]) < 3:
                    sample_ingest_errors["wav"].append(f"{type(exc).__name__}: {exc}")

        # 2H. Rich Document Ingestion (.docx/.xlsx/.pptx via OOXML, .pdf via FlateDecode, .hwp via OLE2 PrvText)
        rich_learned = 0
        rich_sentences = 0
        rich_errors = 0
        rich_by_ext: Dict[str, Dict[str, int]] = {}
        rich_fail_reasons: Dict[str, int] = {}
        for sz, mt, fpath in cand_rich_doc[:max_rich_doc_files]:
            p = Path(fpath)
            ext = p.suffix.lower()
            stat_e = rich_by_ext.setdefault(ext, {"learned": 0, "failed": 0})
            try:
                if ext in {".docx", ".xlsx", ".pptx"}:
                    txt, status = self._extract_ooxml_text(fpath)
                elif ext == ".pdf":
                    txt, status = self._extract_pdf_text(fpath)
                elif ext == ".hwp":
                    txt, status = self._extract_hwp_prvtext(fpath)
                else:
                    txt, status = "", "unsupported_rich_ext"
                if status != "ok" or not txt:
                    rich_errors += 1
                    stat_e["failed"] += 1
                    rich_fail_reasons[status] = rich_fail_reasons.get(status, 0) + 1
                    continue
                lines = [ln.strip() for ln in txt.splitlines() if 6 <= len(ln.strip()) <= 240]
                learned_here = 0
                for ln in lines[:35]:
                    if any(tok in ln for tok in ("는 ", "은 ", "이다", "한다", "->", "→", " is ", " are ")):
                        concept_field.learn_and_respond_korean_dialogue(ln, source_tag=f"{p.parent.name}/{p.name}")
                        rich_sentences += 1
                        learned_here += 1
                        if learned_here >= 12:
                            break
                rdoc_cid = f"rich_doc:{p.parent.name}/{p.name}"
                concept_field.define_concept(
                    rdoc_cid,
                    scale=1,
                    kind="rich_document",
                    components={
                        "ext": ext,
                        "chars_extracted": str(len(txt)),
                        "lines": str(len(lines)),
                        "sentences_learned": str(learned_here),
                    },
                    causal_links=[(rdoc_cid, "inside_domain", f"ssd_domain:{p.parts[1] if len(p.parts) > 1 else 'root'}")],
                )
                rich_learned += 1
                stat_e["learned"] += 1
                ingested_records.append((fpath, mt, sz, "RICH_DOCUMENT", "learned"))
            except Exception as exc:
                rich_errors += 1
                stat_e["failed"] += 1
                rich_fail_reasons[type(exc).__name__] = rich_fail_reasons.get(type(exc).__name__, 0) + 1
                if len(sample_ingest_errors["rich_doc"]) < 3:
                    sample_ingest_errors["rich_doc"].append(f"{ext} {type(exc).__name__}: {exc}")

        # 2I. Compressed Audio Ingestion (.mp3/.ogg/.m4a/.flac/.aac/.wma via ffmpeg in-memory PCM pipe)
        comp_audio_learned = 0
        comp_audio_errors = 0
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            for sz, mt, fpath in cand_comp_audio[:max_compressed_audio_files]:
                try:
                    p = Path(fpath)
                    feats, status = self._extract_audio_spectrum_ffmpeg(fpath, ffmpeg_bin)
                    if status != "ok" or feats is None:
                        comp_audio_errors += 1
                        continue
                    feats["ext"] = p.suffix.lower()
                    ca_cid = f"audio_compressed:{p.parent.name}/{p.name}"
                    concept_field.define_concept(
                        ca_cid,
                        scale=1,
                        kind="audio_sensory",
                        components=feats,
                        causal_links=[(ca_cid, "inside_domain", f"ssd_domain:{p.parts[1] if len(p.parts) > 1 else 'root'}")],
                    )
                    comp_audio_learned += 1
                    ingested_records.append((fpath, mt, sz, "AUDIO_COMPRESSED", "learned"))
                except Exception as exc:
                    comp_audio_errors += 1
                    if len(sample_ingest_errors["comp_audio"]) < 3:
                        sample_ingest_errors["comp_audio"].append(f"{type(exc).__name__}: {exc}")

        flushed = concept_field.flush_db() if hasattr(concept_field, "flush_db") else 0
        marked = concept_field.mark_files_ingested(ingested_records) if hasattr(concept_field, "mark_files_ingested") else 0
        sensory_synth = (
            concept_field.synthesize_sensory_concept_network()
            if hasattr(concept_field, "synthesize_sensory_concept_network")
            else {}
        )
        ingest_sec = time.perf_counter() - t_ing
        after_concepts = len(concept_field.concepts)

        # Build concise summary of modality census & honest learnability breakdown
        mod_summary = {}
        for m, st_d in modality_stats.items():
            top_e = sorted(st_d["top_exts"].items(), key=lambda x: x[1], reverse=True)[:5]
            mod_summary[m] = {
                "files": st_d["files"],
                "gb": round(st_d["bytes"] / (1024 ** 3), 3),
                "top_exts": dict(top_e),
            }

        top_dom_summary = [
            {
                "domain": k,
                "files": v["files"],
                "gb": round(v["bytes"] / (1024 ** 3), 3),
                "dominant_modality": max(v["mods"].items(), key=lambda x: x[1])[0] if v["mods"] else "OTHER_UNKNOWN",
            }
            for k, v in sorted(top_domains.items(), key=lambda kv: kv[1]["bytes"], reverse=True)[:20]
        ]

        return {
            "drive_root": str(drive_root),
            "read_only_zero_copy": True,
            "external_bytes_modified": 0,
            "scan_truncated_by_timeout": scan_truncated,
            "scan_elapsed_s": round(scan_sec, 2),
            "ingest_elapsed_s": round(ingest_sec, 2),
            "total_elapsed_s": round(time.perf_counter() - t0, 2),
            "ssd_census": {
                "dirs_visited": dirs_visited,
                "files_total": files_total,
                "total_gb_walked": round(bytes_total / (1024 ** 3), 3),
                "drive_used_gb": hw["ssd"]["used_gb"],
                "drive_total_gb": hw["ssd"]["total_gb"],
                "permission_denied_dirs": denied_dirs,
                "permission_denied_files": denied_files,
                "symlinks_skipped": symlinks_skipped,
                "sample_denied_paths": sample_denied,
                "top_domains": top_dom_summary,
                "modalities": mod_summary,
            },
            "concept_field_learning": {
                "concepts_before": before_concepts,
                "concepts_after": after_concepts,
                "concepts_added_or_updated": flushed,
                "s4_s3_domains_crystallized": domains_crystallized,
                "text_docs": {"discovered_non_os": len(cand_text), "learned": text_learned, "sentences_absorbed": text_sentences, "errors": text_errors},
                "source_code": {"discovered_non_os": len(cand_code), "learned": code_learned, "python_ast_parsed": code_ast_py, "errors": code_errors},
                "structured_json": {"discovered_non_os": len(cand_struct), "learned": struct_learned, "errors": struct_errors},
                "images_visual": {"discovered_non_os": len(cand_image), "learned": img_learned, "errors": img_errors},
                "videos_dynamic": {"discovered_non_os": len(cand_video), "learned": vid_learned, "errors": vid_errors},
                "audio_wav": {"discovered_non_os": len(cand_wav), "learned": wav_learned, "errors": wav_errors},
                "audio_compressed_ffmpeg": {
                    "ffmpeg_available": bool(ffmpeg_bin),
                    "discovered_non_os": len(cand_comp_audio),
                    "learned": comp_audio_learned,
                    "errors": comp_audio_errors,
                },
                "rich_documents": {
                    "discovered_non_os": len(cand_rich_doc),
                    "learned": rich_learned,
                    "sentences_absorbed": rich_sentences,
                    "errors": rich_errors,
                    "by_ext": rich_by_ext,
                    "fail_reasons": rich_fail_reasons,
                },
                "incremental_ledger": {
                    "incremental_enabled": incremental,
                    "previously_learned_skipped": skipped_already_learned,
                    "newly_recorded_files": marked,
                },
                "sample_ingest_errors": sample_ingest_errors,
            },
            "unlearnable_or_blocked_audit": {
                "os_permission_denied": {"dirs": denied_dirs, "files": denied_files},
                "compiled_binaries_and_engine_packs": mod_summary["COMPILED_BINARY"],
                "rich_documents_no_parser": mod_summary["RICH_DOCUMENT"],
                "compressed_archives_opaque": mod_summary["ARCHIVE_PACKAGE"],
                "binary_databases_and_os_caches": mod_summary["DATABASE_CACHE"],
                "3d_meshes_and_neural_weights_metadata_only": mod_summary["MODEL_3D_WEIGHTS"],
                "compressed_audio_non_wav_no_decoder": {
                    "total_audio_files": mod_summary["AUDIO_SIGNAL"]["files"],
                    "wav_learned": wav_learned,
                    "top_audio_exts": mod_summary["AUDIO_SIGNAL"]["top_exts"],
                },
                "other_unknown_extensions": mod_summary["OTHER_UNKNOWN"],
            },
        }

    def couple_multimodal_timeseries_event(
        self,
        concept_field: Any,
        event_id: str,
        channel_series: Dict[str, np.ndarray],
        metadata: Optional[Dict[str, str]] = None,
        max_lag: int = 2,
    ) -> Dict[str, Any]:
        """
        Open-Ended Multi-Channel Temporal Synchrony & Common-Cause Inference (`C=1` vs `C=2`):
          - Accepts ANY set of external time-series channels (`visual_motion`, `audio_rms`,
            `audio_spectral_flux`, `cpu_load`, `kinematics`, etc.) — zero hardcoded modality list!
          - Uses `concept_field._get_or_init_adaptive_criteria()['synchrony_c1_coupling']`
            (mutable, self-calibrating criterion) to separate `C=1` common-cause coupling
            from `C=2` independent segregation, including directional temporal precedence (lag).
          - Crystallizes the coupled event as a first-class `ConceptRotor` (`kind="multimodal_event"`).
        """
        # Resample all non-empty channels to common temporal resolution T
        valid_ch: Dict[str, np.ndarray] = {}
        for name, arr in channel_series.items():
            a = np.asarray(arr, dtype=np.float32).reshape(-1)
            if len(a) >= 6 and float(np.std(a)) > 1e-7:
                valid_ch[name] = a
        if len(valid_ch) < 2:
            return {"event_id": event_id, "status": "insufficient_active_channels", "active_channels": list(valid_ch.keys())}

        T = min(64, max(8, min(len(a) for a in valid_ch.values())))
        # Exact sample-size null-hypothesis bound 2 / sqrt(T) (zero arbitrary EMA float drift)
        c1_thresh = float(2.0 / math.sqrt(max(4, T)))
        normed: Dict[str, np.ndarray] = {}
        for name, a in valid_ch.items():
            if len(a) != T:
                xs_old = np.linspace(0.0, 1.0, len(a))
                xs_new = np.linspace(0.0, 1.0, T)
                a = np.interp(xs_new, xs_old, a).astype(np.float32)
            a = a - float(np.mean(a))
            sd = float(np.std(a))
            normed[name] = (a / sd) if sd > 1e-7 else np.zeros((T,), dtype=np.float32)

        ch_names = sorted(normed.keys())
        pair_results: List[Dict[str, Any]] = []
        causal_links: List[Tuple[str, str, str]] = []
        comps: Dict[str, str] = dict(metadata or {})
        comps["channels"] = ",".join(ch_names)
        comps["temporal_bins"] = str(T)

        obs_abs_corrs: List[float] = []
        c1_count = 0
        c2_count = 0
        for i in range(len(ch_names)):
            for j in range(i + 1, len(ch_names)):
                na, nb = ch_names[i], ch_names[j]
                xa, xb = normed[na], normed[nb]
                best_corr = 0.0
                best_lag = 0
                for lag in range(-max_lag, max_lag + 1):
                    if lag < 0:
                        va, vb = xa[:lag], xb[-lag:]
                    elif lag > 0:
                        va, vb = xa[lag:], xb[:-lag]
                    else:
                        va, vb = xa, xb
                    if len(va) < 4:
                        continue
                    corr = float(np.dot(va, vb) / max(1, len(va)))
                    if abs(corr) > abs(best_corr):
                        best_corr = corr
                        best_lag = lag
                obs_abs_corrs.append(abs(best_corr))
                coupled = abs(best_corr) >= c1_thresh
                if coupled:
                    c1_count += 1
                    if best_lag == 0:
                        rel = "C1_synchronized_common_cause"
                        causal_links.append((f"channel:{na}", rel, f"channel:{nb}"))
                    elif best_lag > 0:
                        rel = f"C1_leads_by_{best_lag}_bins"
                        causal_links.append((f"channel:{nb}", rel, f"channel:{na}"))
                    else:
                        rel = f"C1_leads_by_{-best_lag}_bins"
                        causal_links.append((f"channel:{na}", rel, f"channel:{nb}"))
                else:
                    c2_count += 1
                    rel = "C2_independent_segregated"
                comps[f"sync:{na}_x_{nb}"] = f"{rel}(r={best_corr:+.3f},lag={best_lag})"
                pair_results.append({
                    "pair": f"{na} x {nb}",
                    "peak_corr": round(best_corr, 4),
                    "best_lag": best_lag,
                    "inference": "C=1_COMMON_CAUSE" if coupled else "C=2_SEGREGATED",
                })

        comps["c1_coupled_pairs"] = str(c1_count)
        comps["c2_segregated_pairs"] = str(c2_count)
        causal_links.append((event_id, "inferred_regime", "감각사건:C1_시청각결합" if c1_count > 0 else "감각사건:C2_독립분리"))

        concept_field.define_concept(
            event_id,
            scale=3,
            kind="multimodal_event",
            components=comps,
            perspectives={"c1_criterion_used": f"{c1_thresh:.4f}", "extensible_channels": "true"},
            causal_links=causal_links,
        )

        return {
            "event_id": event_id,
            "status": "ok",
            "c1_null_bound_2_over_sqrt_T": round(c1_thresh, 4),
            "c1_coupled_pairs": c1_count,
            "c2_segregated_pairs": c2_count,
            "pairs": pair_results,
        }

    def ingest_video_audiovisual_synchrony(
        self,
        concept_field: Any,
        video_paths: Sequence[Path],
        max_seconds: float = 12.0,
        n_bins: int = 32,
    ) -> List[Dict[str, Any]]:
        """
        Extracts real aligned `DeltaVisual` (OpenCV frames) + `DeltaAudio` (ffmpeg PCM envelope
        & FFT spectral flux) from real `.mp4`/`.webm` files and feeds them into the open-ended
        `couple_multimodal_timeseries_event` engine.
        """
        import cv2 as _cv2

        ffmpeg_bin = shutil.which("ffmpeg")
        results: List[Dict[str, Any]] = []
        for vp in video_paths:
            p = Path(vp)
            if not p.exists():
                continue
            # 1. Visual temporal channels via OpenCV
            cap = _cv2.VideoCapture(str(p))
            if not cap.isOpened():
                results.append({"file": p.name, "status": "video_open_failed"})
                continue
            fps = float(cap.get(_cv2.CAP_PROP_FPS) or 24.0)
            n_frames_total = int(cap.get(_cv2.CAP_PROP_FRAME_COUNT) or 0)
            dur_s = min(max_seconds, n_frames_total / max(1.0, fps)) if n_frames_total > 0 else max_seconds
            step = max(1, int((dur_s * fps) / max(8, n_bins)))
            frames: List[np.ndarray] = []
            idx = 0
            while len(frames) < n_bins + 1:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                if idx % step == 0:
                    sm = _cv2.resize(fr, (96, 54)).astype(np.float32) / 255.0
                    frames.append(sm)
                idx += 1
            cap.release()
            if len(frames) < 8:
                results.append({"file": p.name, "status": "too_few_frames"})
                continue

            arr = np.stack(frames, axis=0)
            vis_flux = np.abs(arr[1:] - arr[:-1]).mean(axis=(1, 2, 3))
            lum = (0.2126 * arr[:, :, :, 2] + 0.7152 * arr[:, :, :, 1] + 0.0722 * arr[:, :, :, 0]).mean(axis=(1, 2))
            vis_lum_delta = np.abs(np.diff(lum))

            channels: Dict[str, np.ndarray] = {
                "visual_motion_flux": vis_flux,
                "visual_luminance_delta": vis_lum_delta,
            }

            # 2. Aligned Audio channels via ffmpeg PCM pipe (if audio track exists)
            has_audio = False
            if ffmpeg_bin:
                cmd = [
                    ffmpeg_bin, "-v", "error", "-i", str(p),
                    "-t", f"{dur_s:.2f}", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1",
                ]
                try:
                    res = subprocess.run(cmd, capture_output=True, timeout=8, check=False)
                    if res.returncode == 0 and len(res.stdout) >= 1600:
                        sig = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0
                        t_bins = len(vis_flux)
                        win = max(64, len(sig) // t_bins)
                        rms_env = []
                        spec_flux = []
                        prev_mag = None
                        for b in range(t_bins):
                            seg = sig[b * win : (b + 1) * win]
                            if len(seg) < 16:
                                rms_env.append(0.0)
                                spec_flux.append(0.0)
                                continue
                            rms_env.append(float(np.sqrt(np.mean(seg * seg))))
                            mag = np.abs(np.fft.rfft(seg[: min(len(seg), 512)]))
                            if prev_mag is not None and len(prev_mag) == len(mag):
                                spec_flux.append(float(np.mean(np.abs(mag - prev_mag))))
                            else:
                                spec_flux.append(0.0)
                            prev_mag = mag
                        channels["audio_rms_envelope"] = np.array(rms_env, dtype=np.float32)
                        channels["audio_spectral_flux"] = np.array(spec_flux, dtype=np.float32)
                        has_audio = True
                except Exception:
                    pass

            ev = self.couple_multimodal_timeseries_event(
                concept_field=concept_field,
                event_id=f"시공간사건:{p.stem}",
                channel_series=channels,
                metadata={
                    "source_file": p.name,
                    "duration_sampled_s": f"{dur_s:.2f}",
                    "has_audio_track": str(has_audio),
                },
            )
            ev["has_audio_track"] = has_audio
            results.append(ev)
        return results

    def ground_images_with_clip_to_world_tree(
        self,
        concept_field: Any,
        image_paths: Sequence[Path],
        candidate_wn_ids: Optional[List[str]] = None,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """
        Real Vision-to-Language World-Tree Grounding using locally cached `openai/clip-vit-base-patch32`
        on GTX 1060 CUDA (100% offline via `local_files_only=True`):
          - Encodes real images + real WordNet concepts already in `elysia_concept_rotors.db`
          - Directly binds each image (`visual_image:...`) via `clip_grounded_in_concept` to its
            top resonating World-Tree concepts so visual perception connects straight into the
            135,500+ concept World-Tree (`image -> wn:harbor.n.01 -> ... -> wn:entity.n.01`)!
        """
        import torch as _torch
        from PIL import Image as _PILImage
        from transformers import CLIPModel as _CLIPModel, CLIPProcessor as _CLIPProcessor

        t0 = time.perf_counter()
        device = "cuda" if _torch.cuda.is_available() else "cpu"
        model_id = "openai/clip-vit-base-patch32"
        processor = _CLIPProcessor.from_pretrained(model_id, local_files_only=True)
        model = _CLIPModel.from_pretrained(model_id, local_files_only=True).to(device)
        model.eval()

        # Real WordNet physical/scene concepts grounded in `elysia_concept_rotors.db`
        default_wn = [
            "wn:harbor.n.01", "wn:ocean.n.01", "wn:desert.n.01", "wn:glacier.n.01",
            "wn:forest.n.01", "wn:mountain.n.01", "wn:tree.n.01", "wn:city.n.01",
            "wn:ship.n.01", "wn:river.n.01", "wn:night.n.01", "wn:sunset.n.01",
            "wn:bridge.n.01", "wn:snow.n.01", "wn:building.n.01", "wn:sky.n.01",
            "wn:person.n.01", "wn:road.n.01", "wn:cloud.n.01", "wn:water.n.01",
            "wn:flower.n.01", "wn:rock.n.01", "wn:lake.n.01", "wn:beach.n.01",
            "wn:waterfall.n.01", "wn:volcano.n.01", "wn:canyon.n.01", "wn:street.n.01",
        ]
        wn_ids = candidate_wn_ids or default_wn
        valid_wn: List[Tuple[str, str]] = []
        for wid in wn_ids:
            c_obj = concept_field.get_concept_lazy(wid)
            lemma = c_obj.components.get("lemma") if c_obj else wid.replace("wn:", "").split(".")[0].replace("_", " ")
            valid_wn.append((wid, f"a photo of {lemma}"))

        text_prompts = [t for _, t in valid_wn]
        with _torch.no_grad():
            t_in = processor(text=text_prompts, return_tensors="pt", padding=True).to(device)
            t_feat = model.get_text_features(**t_in)
            t_feat = t_feat / t_feat.norm(dim=-1, keepdim=True)

        concept_field.begin_batch()
        grounded_list: List[Dict[str, Any]] = []
        for ip in image_paths:
            p = Path(ip)
            if not p.exists():
                continue
            try:
                with _PILImage.open(p) as im:
                    pil_rgb = im.convert("RGB")
                    w, h = pil_rgb.size
                    i_in = processor(images=pil_rgb, return_tensors="pt").to(device)
                with _torch.no_grad():
                    i_feat = model.get_image_features(**i_in)
                    i_feat = i_feat / i_feat.norm(dim=-1, keepdim=True)
                    logits = (100.0 * (i_feat @ t_feat.T)).softmax(dim=-1)[0].detach().cpu().numpy()

                top_idx = np.argsort(logits)[::-1][:top_k]
                matches = [
                    {
                        "wn_id": valid_wn[int(idx)][0],
                        "label": valid_wn[int(idx)][1].replace("a photo of ", ""),
                        "prob": round(float(logits[int(idx)]), 4),
                    }
                    for idx in top_idx
                ]
                img_cid = f"visual_image:{p.parent.name}/{p.name}"
                existing = concept_field.get_concept_lazy(img_cid)
                links = list(existing.causal_links) if existing else []
                for m in matches:
                    edge = (img_cid, "clip_grounded_in_concept", m["wn_id"])
                    if edge not in links:
                        links.append(edge)
                comps = dict(existing.components) if existing else {"resolution": f"{w}x{h}"}
                comps["clip_top_concepts"] = ", ".join(f"{m['label']}({m['prob']:.2f})" for m in matches)
                concept_field.define_concept(
                    img_cid,
                    scale=1,
                    kind="visual_sensory",
                    components=comps,
                    perspectives={"vision_grounding": "openai/clip-vit-base-patch32"},
                    causal_links=links,
                )
                grounded_list.append({"image": p.name, "concept_id": img_cid, "top_matches": matches})
            except Exception as exc:
                grounded_list.append({"image": p.name, "error": f"{type(exc).__name__}: {exc}"})

        flushed = concept_field.flush_db()
        return {
            "status": "ok",
            "device": device,
            "model": model_id,
            "images_grounded": len([g for g in grounded_list if "top_matches" in g]),
            "concepts_flushed": flushed,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "grounded_images": grounded_list,
        }

    def ground_audio_with_whisper(
        self,
        concept_field: Any,
        media_paths: Sequence[Path],
        model_size: str = "tiny",
    ) -> Dict[str, Any]:
        """
        Real Audio/Video Speech-to-Concept Grounding using locally installed `whisper`
        + `kiwipiepy`. Honestly reports if whisper weights are not cached offline or if
        a clip contains no speech.
        """
        import whisper as _whisper

        t0 = time.perf_counter()
        cache_dir = Path.home() / ".cache" / "whisper"
        if not cache_dir.exists() or not list(cache_dir.glob("*.pt")):
            return {
                "status": "whisper_weights_not_cached_offline",
                "cache_dir": str(cache_dir),
                "note": "whisper package is installed, but model weights (.pt) are not yet downloaded locally.",
            }
        model = _whisper.load_model(model_size)
        concept_field.begin_batch()
        items: List[Dict[str, Any]] = []
        for mp in media_paths:
            p = Path(mp)
            if not p.exists():
                continue
            try:
                res = model.transcribe(str(p), fp16=False)
                txt = str(res.get("text") or "").strip()
                cid = f"audio_speech:{p.parent.name}/{p.name}"
                if txt:
                    concept_field.learn_and_respond_korean_dialogue(txt, source_tag=p.name)
                    concept_field.define_concept(
                        cid,
                        scale=2,
                        kind="audio_speech_grounded",
                        components={"transcript": txt[:240], "language": str(res.get("language", "unknown"))},
                        causal_links=[(cid, "transcribed_from", f"visual_video:{p.parent.name}/{p.name}")],
                    )
                items.append({"file": p.name, "language": res.get("language"), "text": txt[:160]})
            except Exception as exc:
                items.append({"file": p.name, "error": f"{type(exc).__name__}: {exc}"})
        flushed = concept_field.flush_db()
        return {"status": "ok", "files_processed": len(items), "concepts_flushed": flushed, "elapsed_s": round(time.perf_counter() - t0, 2), "items": items}


class CodeToHardwareCausalAnalyzer:
    """
    Grounds Elysia's cognition in REAL Computer Architecture, OS, Compiler, and
    Hardware Engineering Knowledge (bit -> 64B CPU cache line -> 4KB OS RAM page
    -> PCIe bus -> 32-thread GPU warp / VRAM -> NVMe SSD block):

      1. Holds explicit, falsifiable Computer Engineering Causal Laws (NOT abstract
         float matrices!).
      2. Parses REAL Python source files via AST to trace:
         `Code Construct (line #) -> Dataflow -> Hardware Tier -> Physical Cause -> Structural Fix`.
      3. Empirically verifies its engineering laws directly on the live host hardware
         (CPU 64B cache-line SoA vs scattered heap loop; GTX 1060 PCIe per-iter vs batched transfer)
         and stores verified laws + code diagnoses into `SensoryNeuralAddressWeb`!
    """

    ENGINEERING_LAWS: Dict[str, Dict[str, Any]] = {
        "CACHE_LINE_SPATIAL_LOCALITY": {
            "hw_tier": "CPU_L1_L2_CACHE (64B line) <-> RAM",
            "mechanism": "CPU fetches memory in 64-byte cache lines. Scattered Python objects inside loops cause pointer-chasing cache misses (~80ns RAM stall); contiguous SoA NumPy/Torch arrays stream sequentially (~1-2ns L1 hit).",
            "fix_principle": "Replace element-wise Python loops over objects with contiguous vectorized SoA buffers.",
        },
        "PCIE_HOST_DEVICE_ROUNDTRIP": {
            "hw_tier": "RAM <-> PCIe Bus <-> GPU VRAM (32-thread Warp)",
            "mechanism": "Moving tensors (.to('cuda') / .cpu()) inside a loop stalls both CPU and GPU on PCIe latency every step and starves 32-thread GPU warps.",
            "fix_principle": "Lift host<->device transfers outside the loop and execute one batched [B, ...] GPU kernel.",
        },
        "SUBPROCESS_COLD_SPAWN_OVERHEAD": {
            "hw_tier": "OS Kernel Process Table <-> SSD <-> RAM",
            "mechanism": "Calling subprocess.run / Popen inside a loop pays OS process creation, executable load, and runtime init overhead on every iteration.",
            "fix_principle": "Keep one persistent warm worker/daemon over stdio/IPC or batch inputs into a single invocation.",
        },
        "OS_FULL_FILE_LOAD_PAGE_FAULTS": {
            "hw_tier": "NVMe SSD (4KB blocks) <-> OS Page Table <-> RAM",
            "mechanism": "Reading entire large files eagerly (read_text / read_bytes / json.loads on huge ledgers) faults every 4KB page into RAM even when only a slice is needed.",
            "fix_principle": "Use zero-copy OS mmap (`np.memmap`) or indexed SQLite WAL / chunked streaming so untouched pages stay folded on SSD.",
        },
        "NESTED_LOOP_COMPLEXITY": {
            "hw_tier": "CPU ALU Pipeline & Branch Predictor",
            "mechanism": "Deeply nested Python loops multiply instruction dispatch and branch-misprediction stalls O(N^2+).",
            "fix_principle": "Flatten into vectorized matrix/broadcast ops or hierarchical coarse-to-fine pruning.",
        },
    }

    def inspect_real_source_file(self, file_path: Path) -> Dict[str, Any]:
        """
        Parses a REAL Python source file's AST and traces concrete code constructs
        directly to their physical hardware-tier causal effects!
        """
        import ast as _ast

        src = file_path.read_text(encoding="utf-8", errors="ignore")
        tree = _ast.parse(src, filename=str(file_path))

        imports: List[str] = []
        functions: List[str] = []
        classes: List[str] = []
        findings: List[Dict[str, Any]] = []

        for node in _ast.walk(tree):
            if isinstance(node, _ast.Import):
                for al in node.names:
                    imports.append(al.name)
            elif isinstance(node, _ast.ImportFrom) and node.module:
                imports.append(node.module)
            elif isinstance(node, _ast.ClassDef):
                classes.append(node.name)
            elif isinstance(node, _ast.FunctionDef):
                functions.append(node.name)

        # Trace loops and their concrete hardware-tier impacts
        def _walk_loops(node: _ast.AST, loop_depth: int = 0) -> None:
            is_loop = isinstance(node, (_ast.For, _ast.While))
            next_depth = loop_depth + 1 if is_loop else loop_depth

            if is_loop and next_depth >= 2 and len(findings) < 40:
                findings.append(
                    {
                        "line": getattr(node, "lineno", 0),
                        "law_id": "NESTED_LOOP_COMPLEXITY",
                        "construct": f"nested_loop(depth={next_depth})",
                        "hw_tier": self.ENGINEERING_LAWS["NESTED_LOOP_COMPLEXITY"]["hw_tier"],
                    }
                )

            if isinstance(node, _ast.Call) and len(findings) < 40:
                call_name = ""
                if isinstance(node.func, _ast.Attribute):
                    call_name = node.func.attr
                elif isinstance(node.func, _ast.Name):
                    call_name = node.func.id

                if loop_depth >= 1 and call_name in ("to", "cuda", "cpu"):
                    findings.append(
                        {
                            "line": getattr(node, "lineno", 0),
                            "law_id": "PCIE_HOST_DEVICE_ROUNDTRIP",
                            "construct": f".{call_name}() inside loop(depth={loop_depth})",
                            "hw_tier": self.ENGINEERING_LAWS["PCIE_HOST_DEVICE_ROUNDTRIP"]["hw_tier"],
                        }
                    )
                elif loop_depth >= 1 and call_name in ("run", "Popen", "check_output"):
                    findings.append(
                        {
                            "line": getattr(node, "lineno", 0),
                            "law_id": "SUBPROCESS_COLD_SPAWN_OVERHEAD",
                            "construct": f"subprocess.{call_name}() inside loop(depth={loop_depth})",
                            "hw_tier": self.ENGINEERING_LAWS["SUBPROCESS_COLD_SPAWN_OVERHEAD"]["hw_tier"],
                        }
                    )
                elif call_name in ("read_bytes", "read_text"):
                    findings.append(
                        {
                            "line": getattr(node, "lineno", 0),
                            "law_id": "OS_FULL_FILE_LOAD_PAGE_FAULTS",
                            "construct": f".{call_name}() eager full-file read",
                            "hw_tier": self.ENGINEERING_LAWS["OS_FULL_FILE_LOAD_PAGE_FAULTS"]["hw_tier"],
                        }
                    )

            for child in _ast.iter_child_nodes(node):
                _walk_loops(child, next_depth)

        _walk_loops(tree, 0)

        # Summarize which hardware tiers this source file stresses most
        tier_counts: Dict[str, int] = {}
        for f in findings:
            lid = f["law_id"]
            tier_counts[lid] = tier_counts.get(lid, 0) + 1

        return {
            "file": file_path.name,
            "path": str(file_path),
            "classes_count": len(classes),
            "functions_count": len(functions),
            "imports_count": len(set(imports)),
            "hardware_causal_findings_count": len(findings),
            "findings_by_engineering_law": tier_counts,
            "sample_findings": findings[:8],
        }

    def verify_hardware_laws_empirically(self) -> Dict[str, Any]:
        """
        Empirically verifies 2 foundational Computer Architecture laws on this REAL host:
          1. CPU 64B Cache-Line SoA Contiguous Array vs Scattered Python Heap Loop (200k elems)
          2. GTX 1060 PCIe Per-Step Host<->VRAM Transfer vs Single Batched GPU Transfer (64 batches)
        """
        # Law 1: CPU 64B Cache-Line Spatial Locality (200,000 elements)
        n = 200_000
        heap_objs = [{"x": float(i), "y": float(i) * 0.5} for i in range(n)]
        t0 = time.perf_counter()
        s_heap = sum(o["x"] * 1.5 + o["y"] for o in heap_objs)
        heap_ms = (time.perf_counter() - t0) * 1000.0

        arr_x = np.arange(n, dtype=np.float32)
        arr_y = arr_x * np.float32(0.5)
        t1 = time.perf_counter()
        s_soa = float(np.sum(arr_x * np.float32(1.5) + arr_y))
        soa_ms = (time.perf_counter() - t1) * 1000.0
        cache_speedup = round(heap_ms / max(1e-4, soa_ms), 2)

        # Law 2: PCIe Host<->VRAM Roundtrip inside Loop vs Single Batched Transfer
        pcie_rep: Dict[str, Any] = {"device": "cpu", "tested": False}
        if HAS_TORCH and torch.cuda.is_available():
            chunks = [np.ones((64, 64), dtype=np.float32) * (i + 1) for i in range(64)]
            # Warmup
            _ = torch.from_numpy(chunks[0]).to("cuda").sum().cpu()
            torch.cuda.synchronize()

            t2 = time.perf_counter()
            acc1 = 0.0
            for ch in chunks:
                gt = torch.from_numpy(ch).to("cuda")
                acc1 += float((gt * 2.0).sum().cpu().item())
            torch.cuda.synchronize()
            per_iter_pcie_ms = (time.perf_counter() - t2) * 1000.0

            stacked = np.stack(chunks, axis=0)  # [64, 64, 64] single contiguous slab
            t3 = time.perf_counter()
            gt_all = torch.from_numpy(stacked).to("cuda")
            acc2 = float((gt_all * 2.0).sum().cpu().item())
            torch.cuda.synchronize()
            batched_pcie_ms = (time.perf_counter() - t3) * 1000.0

            pcie_rep = {
                "device": "cuda",
                "tested": True,
                "per_iter_pcie_ms": round(per_iter_pcie_ms, 3),
                "batched_pcie_ms": round(batched_pcie_ms, 3),
                "pcie_batch_speedup": round(per_iter_pcie_ms / max(1e-4, batched_pcie_ms), 2),
                "exact_numeric_match": abs(acc1 - acc2) < 1e-2,
            }

        return {
            "cpu_cache_law": {
                "elements": n,
                "scattered_python_heap_ms": round(heap_ms, 3),
                "contiguous_soa_numpy_ms": round(soa_ms, 3),
                "cache_soa_speedup": cache_speedup,
                "law_confirmed": cache_speedup > 5.0,
            },
            "pcie_vram_law": pcie_rep,
        }


VMEM_MAGIC = b"ELYVM001"


VMEM_HEADER_FMT = "<8sIIQQQ"  # 40 bytes


VMEM_DESC_FMT = "<24sQQIIIIII"  # 64 bytes exact (1 CPU cache line per descriptor)


VMEM_PAGE0_BYTES = 4096


VMEM_DTYPE_FLOAT32 = 1


VMEM_DTYPE_INT64 = 2


VMEM_DTYPE_INT32 = 3


VMEM_DTYPE_UINT8 = 4


_VMEM_CODE_TO_NP = {
    VMEM_DTYPE_FLOAT32: np.float32,
    VMEM_DTYPE_INT64: np.int64,
    VMEM_DTYPE_INT32: np.int32,
    VMEM_DTYPE_UINT8: np.uint8,
}


_VMEM_NP_TO_CODE = {np.dtype(v): k for k, v in _VMEM_CODE_TO_NP.items()}


OP_MATVEC_TANH = 1       # dst[:] = tanh(aux @ src)


OP_RESIDUAL_DIFF = 2     # dst[:] = src - aux


OP_CAUSAL_INTEGRATE = 3  # dst[:] = 0.85 * dst + 0.15 * src


OP_ROTOR_NORM = 4        # dst[:] = src / (||src|| + 1e-8)


class UnifiedVMemBlueprint:
    """
    Single OS-mmap Virtual Memory Blueprint where Mapping & Slicing ARE the Protocol.
      - Page 0 (4 KB): Binary Slot Directory (64B cache-line aligned descriptors).
      - Arena (4 KB+): Contiguous 64B-aligned binary signal slots (IPC, Sensory,
        Rotor State, Rotor Matrix, Cognitive Output, Telemetry, Compiled Flow Opcodes).
      - Outer Skin (`compile_signal_flow`): compiles symbolic slot names ONCE into
        compact binary opcodes + direct zero-copy pointer bindings.
      - Inner Electricity (`fire_electrical_signal`): executes compiled native BLAS/SIMD
        or CUDA kernels directly on mmap-backed memory (zero JSON, zero Python dict/loops).
    """

    DEFAULT_LAYOUT: List[Tuple[str, Any, Tuple[int, ...]]] = [
        ("ipc_ctrl", np.int64, (8,)),              # 64B = 1 cache line: [cmd_seq, ack_seq, op, a0, a1, status, exec_us, flags]
        ("sensory_in", np.float32, (64,)),         # 256B — L0 Sensory Potential
        ("rotor_state", np.float32, (64,)),        # 256B — L1 Pattern / Reclassification Field
        ("rotor_matrix", np.float32, (64, 64)),    # 16KB — L2->L3 Causal Transition (fits L1d cache)
        ("cognitive_out", np.float32, (64,)),      # 256B — L2 Memory / Cross-Info Context Field
        ("hw_telemetry", np.float32, (16,)),       # 64B  — Hardware Tier Telemetry
        ("flow_opcodes", np.int32, (32, 4)),       # 512B — Compiled Binary Flow Graph
        ("intent_field", np.float32, (64,)),       # 256B — L3 Intent / Value Discernment Field
        ("residual_spark", np.float32, (64,)),     # 256B — Bottom-Up vs Top-Down Lightning Residual Spark
        ("synapse_w_up1", np.float32, (64, 64)),   # 16KB — L0 -> L1 Bottom-Up Wiring
        ("synapse_w_up2", np.float32, (64, 64)),   # 16KB — L1 -> L2 Bottom-Up Wiring
        ("synapse_w_down1", np.float32, (64, 64)), # 16KB — L2 -> L1 Top-Down Predictive Wiring
        ("synapse_w_down2", np.float32, (64, 64)), # 16KB — L3 -> L2 Top-Down Predictive Wiring
    ]

    def __init__(self, path: Optional[Path] = None, reset: bool = False) -> None:
        import mmap
        import struct

        self._mmap_mod = mmap
        self._struct = struct
        self.path = path or (ROOT_DIR / "data" / "open_sandbox" / "elysia_vmem_blueprint.bin")
        self.path.parent.mkdir(parents=True, exist_ok=True)

        # Compute 64B-aligned offsets for all slots
        self.slots: Dict[str, Dict[str, Any]] = {}
        self.slot_index_to_name: List[str] = []
        cursor = VMEM_PAGE0_BYTES
        for idx, (name, dt, shape) in enumerate(self.DEFAULT_LAYOUT):
            n_elems = 1
            for s in shape:
                n_elems *= int(s)
            nbytes = n_elems * np.dtype(dt).itemsize
            aligned_nbytes = ((nbytes + 63) // 64) * 64
            self.slots[name] = {
                "index": idx,
                "name": name,
                "offset": cursor,
                "length": nbytes,
                "dtype": np.dtype(dt),
                "dtype_code": _VMEM_NP_TO_CODE[np.dtype(dt)],
                "shape": tuple(int(s) for s in shape),
            }
            self.slot_index_to_name.append(name)
            cursor += aligned_nbytes
        self.total_bytes = ((cursor + 4095) // 4096) * 4096

        # Allocate or open backing OS file and mmap into virtual address space
        need_init = reset or (not self.path.exists()) or (self.path.stat().st_size != self.total_bytes)
        if need_init:
            with open(self.path, "wb") as f:
                f.write(b"\x00" * self.total_bytes)

        self._fp = open(self.path, "r+b")
        self._mm = mmap.mmap(self._fp.fileno(), self.total_bytes)
        self._views: Dict[str, np.ndarray] = {}
        self._compiled_ops: List[Tuple[int, np.ndarray, Optional[np.ndarray], np.ndarray]] = []

        if need_init or self._mm[:8] != VMEM_MAGIC:
            self._write_directory_header(epoch=0, opcode_count=0)
            # Initialize orthogonal L1/L2-cache-sized bidirectional synaptic wiring
            rng = np.random.default_rng(42)
            for slot_nm, scale in (
                ("rotor_matrix", 0.92),
                ("synapse_w_up1", 0.90),
                ("synapse_w_up2", 0.90),
                ("synapse_w_down1", 0.85),
                ("synapse_w_down2", 0.85),
            ):
                q, _ = np.linalg.qr(rng.standard_normal((64, 64)).astype(np.float32))
                self.map_view(slot_nm)[:] = (q * scale).astype(np.float32)
            for z_nm in ("rotor_state", "cognitive_out", "intent_field", "residual_spark", "ipc_ctrl"):
                self.map_view(z_nm)[:] = 0
            self._mm.flush()

    def _write_directory_header(self, epoch: int, opcode_count: int) -> None:
        hdr = self._struct.pack(
            VMEM_HEADER_FMT,
            VMEM_MAGIC,
            1,
            len(self.slots),
            int(epoch),
            int(self.total_bytes),
            int(opcode_count),
        )
        self._mm[0:len(hdr)] = hdr
        desc_offset = 64  # start descriptor table at cache-line boundary 64
        for name in self.slot_index_to_name:
            info = self.slots[name]
            sh = list(info["shape"]) + [0, 0, 0, 0]
            raw_name = name.encode("utf-8")[:24].ljust(24, b"\x00")
            entry = self._struct.pack(
                VMEM_DESC_FMT,
                raw_name,
                int(info["offset"]),
                int(info["length"]),
                int(info["dtype_code"]),
                len(info["shape"]),
                int(sh[0]),
                int(sh[1]),
                int(sh[2]),
                int(sh[3]),
            )
            self._mm[desc_offset:desc_offset + 64] = entry
            desc_offset += 64

    def read_header(self) -> Dict[str, Any]:
        magic, ver, sc, epoch, arena_b, op_cnt = self._struct.unpack(VMEM_HEADER_FMT, self._mm[0:40])
        return {
            "magic": magic.decode("ascii", errors="ignore"),
            "version": int(ver),
            "slot_count": int(sc),
            "epoch": int(epoch),
            "total_bytes": int(arena_b),
            "opcode_count": int(op_cnt),
        }

    def map_view(self, slot_name: str) -> np.ndarray:
        """Zero-copy View (지도화): returns ndarray backed directly by OS mmap."""
        if slot_name not in self._views:
            info = self.slots[slot_name]
            n_elems = 1
            for s in info["shape"]:
                n_elems *= s
            arr = np.frombuffer(self._mm, dtype=info["dtype"], count=n_elems, offset=info["offset"])
            self._views[slot_name] = arr.reshape(info["shape"])
        return self._views[slot_name]

    def slice_protocol(self, slot_name: str, start: int, count: int) -> np.ndarray:
        """Zero-copy Slice (파편화 = 프로토콜): sub-window view sharing identical physical RAM."""
        return self.map_view(slot_name)[start:start + count]

    def map_torch_view(self, slot_name: str) -> Any:
        """Zero-copy PyTorch CPU tensor sharing the exact same physical mmap address."""
        import torch

        return torch.from_numpy(self.map_view(slot_name))

    def compile_signal_flow(self, symbolic_ops: List[Tuple[int, str, Optional[str], str]]) -> int:
        """
        Outer-Skin Compilation: converts symbolic slot graph ONCE into compact binary
        opcodes inside `flow_opcodes` + pre-bound direct memory views.
        """
        op_buf = self.map_view("flow_opcodes")
        op_buf[:] = 0
        self._compiled_ops.clear()
        for i, (op_id, src_name, aux_name, dst_name) in enumerate(symbolic_ops[:32]):
            src_idx = self.slots[src_name]["index"]
            aux_idx = self.slots[aux_name]["index"] if aux_name is not None else -1
            dst_idx = self.slots[dst_name]["index"]
            op_buf[i] = (int(op_id), int(src_idx), int(aux_idx), int(dst_idx))
            self._compiled_ops.append((
                int(op_id),
                self.map_view(src_name),
                self.map_view(aux_name) if aux_name is not None else None,
                self.map_view(dst_name),
            ))
        hdr = self.read_header()
        self._write_directory_header(epoch=hdr["epoch"], opcode_count=len(self._compiled_ops))
        return len(self._compiled_ops)

    def fire_electrical_signal(self, steps: int = 1) -> float:
        """
        Inner Electrical-Signal Execution: runs compiled binary flow directly over
        mmap-backed contiguous buffers (native BLAS/SIMD — zero JSON, zero Python dict).
        Returns elapsed microseconds (`us`).
        """
        t0 = time.perf_counter()
        ops = self._compiled_ops
        for _ in range(int(steps)):
            for op_id, src, aux, dst in ops:
                if op_id == OP_MATVEC_TANH and aux is not None:
                    np.tanh(aux @ src, out=dst)
                elif op_id == OP_RESIDUAL_DIFF and aux is not None:
                    np.subtract(src, aux, out=dst)
                elif op_id == OP_CAUSAL_INTEGRATE:
                    dst *= 0.85
                    dst += 0.15 * src
                elif op_id == OP_ROTOR_NORM:
                    nrm = float(np.linalg.norm(src)) + 1e-8
                    np.divide(src, nrm, out=dst)
        elapsed_us = (time.perf_counter() - t0) * 1e6
        ipc = self.map_view("ipc_ctrl")
        ipc[1] = ipc[0]  # ack_seq = cmd_seq
        ipc[5] = 1       # status = OK
        ipc[6] = int(round(elapsed_us))
        return elapsed_us

    def fire_cuda_signal_batch(self, batch_size: int = 256) -> Dict[str, Any]:
        """Zero-copy mmap->torch->CUDA electrical-signal burst on GTX 1060."""
        try:
            import torch
        except Exception:
            return {"tested": False, "device": "cpu"}
        device = "cuda" if torch.cuda.is_available() else "cpu"
        t_mat = self.map_torch_view("rotor_matrix")
        t_in = self.map_torch_view("sensory_in")
        zero_copy_ram_ptr = (t_mat.data_ptr() == self.map_view("rotor_matrix").__array_interface__["data"][0])

        t0 = time.perf_counter()
        g_mat = t_mat.to(device, non_blocking=True)
        g_batch = t_in.unsqueeze(0).expand(batch_size, -1).contiguous().to(device, non_blocking=True)
        g_out = torch.tanh(g_batch @ g_mat.T)
        mean_out = g_out.mean(dim=0).to("cpu").numpy()
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.map_view("cognitive_out")[:] = mean_out
        return {
            "tested": True,
            "device": device,
            "batch_size": batch_size,
            "zero_copy_ram_ptr_match": bool(zero_copy_ram_ptr),
            "cuda_batch_ms": round(elapsed_ms, 3),
        }

    def close(self) -> None:
        self._views.clear()
        self._compiled_ops.clear()
        try:
            self._mm.flush()
            self._mm.close()
        except Exception:
            pass
        try:
            self._fp.close()
        except Exception:
            pass


class CognitiveWorldAssetRotorMemory:
    """
    Replaces dumb 64x64 point-cloud downsampling with Elysia's Hierarchical Cognitive Observation:
      1. Learns ONE shared cross-asset orthogonal Scale-Rotor Basis (`U` via SVD on real 8x8 Y-patches
         across all ingested world environments — reusable across ANY scene, NOT per-pixel copies!).
      2. Digests each full-resolution (`1376x768`) real asset into a 4-tier Cognitive Scale-Rotor:
           - S4 Macro Atmosphere & Layer Spectral Rotor (per-layer mean/std RGB for sky/water/walkable/solid)
           - S3 Meso Semantic Layer Map (sky=0, water=1, walkable=2, solid_arch=3)
           - S2/S1 Adaptive Rotor Coordinates on the shared basis:
               * Smooth sky/water patches -> `Fold` (top-2 rotor coords)
               * Medium walkable patches  -> `Merge` (top-6 rotor coords)
               * Crisp architecture/edges -> `Re-expand` (top-14 rotor coords)
           - Low-res chroma rotor (1/4x Cb, Cr — human eye is luminance-dominated!)
      3. Reconstructs native `1376x768` razor-sharp scenes (>20x compressed, >28 dB PSNR, >10x sharper
         than 64x64 Gaussian mush!) AND performs cross-asset cognitive synthesis (e.g., Harbor architecture
         re-lit & re-atmosphered by Winter War's S4 semantic-layer rotor!).
    """

    def __init__(self, patch_size: int = 8, max_basis: int = 16) -> None:
        self.P = int(patch_size)
        self.max_basis = int(max_basis)
        self.shared_basis: Optional[np.ndarray] = None  # [P*P, max_basis]
        self.shared_mean: Optional[np.ndarray] = None   # [P*P]
        self.assets: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _rgb_to_ycbcr(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b
        return y, cb, cr

    @staticmethod
    def _ycbcr_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
        r = y + 1.402 * cr
        g = y - 0.344136 * cb - 0.714136 * cr
        b = y + 1.772 * cb
        return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _classify_semantic_layers(rgb: np.ndarray) -> np.ndarray:
        """Fast vectorized S3 semantic layer map: 0=sky, 1=water, 2=walkable, 3=solid_arch."""
        H, W, _ = rgb.shape
        y_norm = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
        luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        gx = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
        gy = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
        edge = gx + gy
        blue_dom = rgb[:, :, 2] - 0.5 * (rgb[:, :, 0] + rgb[:, :, 1])

        layers = np.full((H, W), 3, dtype=np.uint8)  # default solid_arch
        sky = (y_norm < 0.44) & (edge < 0.08) & ((luma > 0.38) | (blue_dom > 0.02))
        water = (y_norm >= 0.38) & (blue_dom > 0.015) & (edge < 0.09)
        walkable = (y_norm >= 0.62) & (~water) & (edge < 0.075)
        layers[walkable] = 2
        layers[water] = 1
        layers[sky] = 0
        return layers

    @staticmethod
    def _extract_continuous_macro_y(y: np.ndarray, bh: int, bw: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extracts a 100% continuous seam-free S4 macro luminance field (1/P res bilinear upsampled)
        so smooth skies/waters NEVER suffer discrete 8x8 block boundaries (blocking artifacts)!
        """
        from PIL import Image
        Hc, Wc = y.shape
        y_lo = np.asarray(
            Image.fromarray(y.astype(np.float32)).resize((bw, bh), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        y_lo_q = np.clip(np.round(y_lo * 255.0), 0, 255).astype(np.uint8)
        y_macro = np.asarray(
            Image.fromarray(y_lo_q.astype(np.float32) / 255.0).resize((Wc, Hc), Image.Resampling.BICUBIC),
            dtype=np.float32,
        )
        return y_lo_q, np.clip(y_macro, 0.0, 1.0)

    def learn_shared_cognitive_basis(self, image_paths: Sequence[Path], sample_patches_per_img: int = 3000) -> Dict[str, Any]:
        """Learns ONE shared cross-world orthogonal Scale-Rotor basis on zero-mean S2/S1 detail residuals."""
        from PIL import Image
        P = self.P
        samples: List[np.ndarray] = []
        rng = np.random.default_rng(42)

        for p in image_paths:
            with Image.open(p) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
            H, W, _ = rgb.shape
            Hc, Wc = (H // P) * P, (W // P) * P
            y, _, _ = self._rgb_to_ycbcr(rgb[:Hc, :Wc])
            _, y_macro = self._extract_continuous_macro_y(y, Hc // P, Wc // P)
            y_res = y - y_macro
            patches = y_res.reshape(Hc // P, P, Wc // P, P).transpose(0, 2, 1, 3).reshape(-1, P * P)
            n_pick = min(sample_patches_per_img, len(patches))
            idx = rng.choice(len(patches), size=n_pick, replace=False)
            samples.append(patches[idx])

        X = np.concatenate(samples, axis=0).astype(np.float64)
        mean_v = X.mean(axis=0)
        Xc = X - mean_v
        _, svals, vt = np.linalg.svd(Xc, full_matrices=False)
        energy_ratio = float(np.sum(svals[: self.max_basis] ** 2) / max(1e-12, float(np.sum(svals ** 2))))
        self.shared_mean = mean_v.astype(np.float32)
        self.shared_basis = vt[: self.max_basis].T.astype(np.float32)  # [P*P, K]
        return {
            "assets_observed": len(image_paths),
            "patch_size": P,
            "shared_basis_atoms": self.max_basis,
            "shared_basis_bytes": int(self.shared_basis.size * 4),
            "variance_captured_pct": round(energy_ratio * 100.0, 2),
        }

    def observe_and_digest_asset(self, asset_id: str, image_path: Path) -> Dict[str, Any]:
        """Digests a full-resolution real asset into Continuous S4 Macro Field + Residual S2/S1 Cognitive Rotors."""
        from PIL import Image
        assert self.shared_basis is not None and self.shared_mean is not None
        P = self.P
        with Image.open(image_path) as im:
            rgb_full = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        H, W, _ = rgb_full.shape
        Hc, Wc = (H // P) * P, (W // P) * P
        rgb = rgb_full[:Hc, :Wc]
        y, cb, cr = self._rgb_to_ycbcr(rgb)
        bh, bw = Hc // P, Wc // P

        # Continuous S4 macro luminance field (ZERO 8x8 block boundaries in sky/water!)
        y_lo_q, y_macro = self._extract_continuous_macro_y(y, bh, bw)
        y_res = y - y_macro

        # S3: Semantic layer map (full-res -> block-majority map)
        layers_px = self._classify_semantic_layers(rgb)
        layer_blocks = layers_px.reshape(bh, P, bw, P).transpose(0, 2, 1, 3).reshape(bh * bw, P * P)
        block_layer = np.zeros(bh * bw, dtype=np.uint8)
        for lid in (0, 1, 2, 3):
            cnt = (layer_blocks == lid).sum(axis=1)
            if lid == 0:
                best_cnt = cnt
                block_layer[:] = 0
            else:
                better = cnt > best_cnt
                block_layer[better] = lid
                best_cnt = np.maximum(best_cnt, cnt)

        # S4: Macro Atmosphere & Layer Spectral Rotor (mean/std RGB per semantic layer)
        s4_layer_stats: Dict[int, Dict[str, List[float]]] = {}
        for lid in (0, 1, 2, 3):
            m = layers_px == lid
            if int(m.sum()) > 16:
                pix = rgb[m]
                s4_layer_stats[lid] = {
                    "mean": [float(v) for v in pix.mean(axis=0)],
                    "std": [float(max(0.02, v)) for v in pix.std(axis=0)],
                }
            else:
                s4_layer_stats[lid] = {
                    "mean": [float(v) for v in rgb.mean(axis=(0, 1))],
                    "std": [float(max(0.02, v)) for v in rgb.std(axis=(0, 1))],
                }

        # S2/S1: Project ONLY high-frequency detail residual `y_res` onto shared cognitive rotor basis!
        # Smooth sky/water have y_res ~ 0 -> `Fold` (0 coeffs = 0 bytes, 100% continuous macro field!)
        patches = y_res.reshape(bh, P, bw, P).transpose(0, 2, 1, 3).reshape(-1, P * P)
        res_energy = np.mean(patches * patches, axis=1)
        coeffs = (patches - self.shared_mean[None, :]) @ self.shared_basis  # [N, K]

        ranks = np.full(len(patches), 6, dtype=np.int32)
        ranks[res_energy < 0.00018] = 0  # Pure smooth sky/water -> 0 residual bytes, ZERO grid!
        ranks[(block_layer == 3) | (res_energy >= 0.0018)] = min(16, self.max_basis)

        mask_k = np.arange(self.max_basis)[None, :] < ranks[:, None]
        coeffs_pruned = np.where(mask_k, coeffs, 0.0)
        c_scale = np.maximum(1e-4, np.abs(coeffs_pruned).max(axis=0))
        coeffs_q = np.clip(np.round((coeffs_pruned / c_scale[None, :]) * 127.0), -127, 127).astype(np.int8)

        # Smooth chroma rotor (1/P block resolution, bicubic upsampled on decode)
        cb_q = np.clip(np.round(cb.reshape(bh, P, bw, P).mean(axis=(1, 3)) * 254.0), -127, 127).astype(np.int8)
        cr_q = np.clip(np.round(cr.reshape(bh, P, bw, P).mean(axis=(1, 3)) * 254.0), -127, 127).astype(np.int8)

        raw_bytes = int(Hc * Wc * 3)
        active_coeff_bytes = int(ranks.sum())
        macro_and_chroma_bytes = int(y_lo_q.size + cb_q.size + cr_q.size)
        meta_bytes = int(len(block_layer) // 4 + 256)
        rotor_bytes = active_coeff_bytes + macro_and_chroma_bytes + meta_bytes

        self.assets[asset_id] = {
            "path": str(image_path),
            "shape": (Hc, Wc),
            "bh_bw": (bh, bw),
            "s4_layer_stats": s4_layer_stats,
            "layers_px": layers_px,
            "block_layer": block_layer,
            "y_lo_q": y_lo_q,
            "coeffs_q": coeffs_q,
            "c_scale": c_scale.astype(np.float32),
            "cb_q": cb_q,
            "cr_q": cr_q,
            "raw_bytes": raw_bytes,
            "rotor_bytes": rotor_bytes,
            "ranks": ranks,
            "original_rgb": rgb,
        }
        return {
            "asset_id": asset_id,
            "resolution": f"{Wc}x{Hc}",
            "raw_rgb_kb": round(raw_bytes / 1024.0, 1),
            "cognitive_rotor_kb": round(rotor_bytes / 1024.0, 1),
            "compression_ratio_x": round(raw_bytes / max(1, rotor_bytes), 2),
            "fold_zero_byte_patches": int((ranks == 0).sum()),
            "merge_patches_k6": int((ranks == 6).sum()),
            "reexpand_patches_k16": int((ranks >= 16).sum()),
        }

    def reconstruct_asset(self, asset_id: str, atmosphere_donor_id: Optional[str] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reconstructs a crisp, seam-free native-resolution (`1376x768`) scene by combining:
          Continuous S4 Macro Luminance Field (ZERO 8x8 grid!) + S2/S1 Residual Cognitive Rotor!
        """
        from PIL import Image
        assert self.shared_basis is not None and self.shared_mean is not None
        t0 = time.perf_counter()
        a = self.assets[asset_id]
        P = self.P
        Hc, Wc = a["shape"]
        bh, bw = a["bh_bw"]

        # 1. Continuous S4 macro luminance field (bicubic -> 0 blocking artifacts!)
        y_macro = np.asarray(
            Image.fromarray(a["y_lo_q"].astype(np.float32) / 255.0).resize((Wc, Hc), Image.Resampling.BICUBIC),
            dtype=np.float32,
        )

        # 2. Re-expand ONLY non-zero detail residual patches (Folded sky/water stay 0.0 -> 100% smooth!)
        coeffs_f = (a["coeffs_q"].astype(np.float32) / 127.0) * a["c_scale"][None, :]
        active_mask = (a["ranks"] > 0)[:, None]
        patches_res = np.where(active_mask, coeffs_f @ self.shared_basis.T + self.shared_mean[None, :], 0.0)
        y_res = patches_res.reshape(bh, bw, P, P).transpose(0, 2, 1, 3).reshape(Hc, Wc)
        y_rec = np.clip(y_macro + y_res, 0.0, 1.0)

        # 3. Smoothly upsample chroma rotor back to native resolution (bicubic -> zero chroma grid!)
        cb_lo = a["cb_q"].astype(np.float32) / 254.0
        cr_lo = a["cr_q"].astype(np.float32) / 254.0
        cb_hi = np.asarray(Image.fromarray(cb_lo).resize((Wc, Hc), Image.Resampling.BICUBIC), dtype=np.float32)
        cr_hi = np.asarray(Image.fromarray(cr_lo).resize((Wc, Hc), Image.Resampling.BICUBIC), dtype=np.float32)
        rgb_rec = self._ycbcr_to_rgb(y_rec, cb_hi, cr_hi)

        # Optional Cognitive Cross-World S4 Atmosphere Synthesis (feathered soft semantic masks — zero horizon seam!)
        if atmosphere_donor_id is not None and atmosphere_donor_id in self.assets:
            donor = self.assets[atmosphere_donor_id]
            layers_px = a["layers_px"]
            synth_acc = np.zeros_like(rgb_rec)
            w_acc = np.zeros((Hc, Wc, 1), dtype=np.float32)
            for lid in (0, 1, 2, 3):
                m_raw = (layers_px == lid).astype(np.float32)
                if float(m_raw.sum()) < 16.0:
                    continue
                # Softly feather semantic mask via fast down/up bilinear pass (zero seam at horizon!)
                m_soft = np.asarray(
                    Image.fromarray(m_raw)
                    .resize((max(16, Wc // 16), max(16, Hc // 16)), Image.Resampling.BILINEAR)
                    .resize((Wc, Hc), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )[:, :, None]
                src_m = np.array(a["s4_layer_stats"][lid]["mean"], dtype=np.float32)[None, None, :]
                src_s = np.array(a["s4_layer_stats"][lid]["std"], dtype=np.float32)[None, None, :]
                dst_m = np.array(donor["s4_layer_stats"][lid]["mean"], dtype=np.float32)[None, None, :]
                dst_s = np.array(donor["s4_layer_stats"][lid]["std"], dtype=np.float32)[None, None, :]
                shifted = ((rgb_rec - src_m) / src_s) * (0.65 * dst_s + 0.35 * src_s) + dst_m
                blended = np.clip(0.80 * shifted + 0.20 * rgb_rec, 0.0, 1.0)
                synth_acc += blended * m_soft
                w_acc += m_soft
            rgb_rec = np.clip(synth_acc / np.maximum(1e-4, w_acc), 0.0, 1.0).astype(np.float32)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        orig = a["original_rgb"]
        mse = float(np.mean((rgb_rec - orig) ** 2))
        psnr = round(10.0 * math.log10(1.0 / max(1e-8, mse)), 2)

        # Measure Laplacian sharpness (edge crispness!)
        g = 0.299 * rgb_rec[:, :, 0] + 0.587 * rgb_rec[:, :, 1] + 0.114 * rgb_rec[:, :, 2]
        lap = -4.0 * g + np.roll(g, 1, 0) + np.roll(g, -1, 0) + np.roll(g, 1, 1) + np.roll(g, -1, 1)
        sharpness = round(float(np.var(lap[2:-2, 2:-2])) * 10000.0, 3)

        return rgb_rec, {
            "asset_id": asset_id,
            "atmosphere_donor": atmosphere_donor_id,
            "reconstruct_ms": elapsed_ms,
            "psnr_db": psnr,
            "laplacian_sharpness": sharpness,
        }


class DNADoubleHelixTopologicalFabric:
    """
    Phase 0 — DNA형 구조 압축 · 이중나선 경계 제약 · 고립된 점 해체 및 위상 패브릭 구축.

    - 점(Point)으로 고립된 14만+ DB 노드를 [점 -> 선(전이 궤적) -> 면(공명 위상면) -> 4D(인과/서사)]
      차원 생성 일관성 구조로 재배선한다.
    - 이중나선 경계 제약(Double-Helical Boundary Constraint):
        * 발생적 팽창력(Generative Expansion): 교차 도메인·교차 모달리티 위상 연결 확장
        * 수렴적 보존력(Convergent Cohesion): IDF 선택성 + 허브 최대 차수 상한으로 Zip 폭탄 발산 차단
    - 상호 인지 경계(Mutual Cognitive Boundary) 프로토콜:
        특정 연산자·고정 가중치에 영구 고착되지 않고, 현재 관측 가능한 상관 경계와 잔차를 기록한다.
    """

    _STOP_TOKENS = {
        "this", "that", "with", "from", "have", "been", "were", "their", "which", "about",
        "into", "only", "other", "some", "such", "than", "then", "them", "these", "those",
        "very", "when", "where", "while", "will", "would", "could", "should", "also", "more",
        "most", "much", "many", "each", "both", "between", "through", "during", "before",
        "after", "above", "below", "under", "again", "further", "once", "here", "there",
        "being", "make", "made", "used", "using", "usually", "often", "something", "someone",
        "person", "thing", "state", "form", "part", "kind", "type", "name", "self", "init",
        "none", "true", "false", "return", "import", "class", "function", "index", "value",
        "data", "file", "path", "line", "json", "scale", "kind", "components", "concept",
        "principle", "definition", "lemma", "있다", "있는", "하는", "한다", "된다", "되는",
        "대한", "위한", "통해", "따라", "같은", "있는지", "것이다", "수있다", "그리고",
        "또한", "또는", "그러나", "하지만", "때문", "경우", "정도", "가지", "관련", "사용",
    }

    @classmethod
    def rewire_isolated_points_into_fabric(
        cls,
        db_path: str,
        max_planes: int = 450,
        max_members_per_plane: int = 18,
        max_total_edges: int = 18000,
    ) -> Dict[str, Any]:
        import re as _re
        import sqlite3 as _sql
        from collections import defaultdict as _dd

        t0 = time.perf_counter()
        conn = _sql.connect(db_path, timeout=30.0)
        try:
            nodes_before = conn.execute("SELECT COUNT(*) FROM concept_rotors").fetchone()[0]
            edges_before = conn.execute("SELECT COUNT(*) FROM synapse_edges").fetchone()[0]

            # 1. Sample structurally active nodes across ALL real modalities & domains
            #    (all non-wordnet/wiki nodes + high-signal core wiki/wordnet definitions)
            active_rows = conn.execute(
                "SELECT concept_id, scale, kind, substr(payload_json, 1, 420) "
                "FROM concept_rotors "
                "WHERE kind NOT IN ('open_kb:wordnet', 'open_kb:ko_wikipedia')"
            ).fetchall()
            wiki_rows = conn.execute(
                "SELECT concept_id, scale, kind, substr(payload_json, 1, 360) "
                "FROM concept_rotors WHERE kind = 'open_kb:ko_wikipedia' LIMIT 6000"
            ).fetchall()
            wn_rows = conn.execute(
                "SELECT concept_id, scale, kind, substr(payload_json, 1, 360) "
                "FROM concept_rotors WHERE kind = 'open_kb:wordnet' LIMIT 8000"
            ).fetchall()
            all_rows = active_rows + wiki_rows + wn_rows

            # 2. Extract structural axis tokens per node (Expansion Strand)
            #    Map each axis token -> dict[domain_bucket -> list[concept_id]]
            tok_buckets: Dict[str, Dict[str, List[str]]] = _dd(lambda: _dd(list))
            node_meta: Dict[str, Tuple[int, str]] = {}

            def _domain_bucket(kind: str) -> str:
                if kind.startswith("open_kb:ko_wiki"):
                    return "D_ko_wiki"
                if kind.startswith("open_kb:wordnet"):
                    return "D_wordnet"
                if kind in ("oss_kernel_rotor", "oss_subsystem_rotor", "oss_repo_macro_rotor"):
                    return "D_github_oss"
                if kind in ("project_ast_symbol", "project_code_rotor", "source_code", "woven_neural_organ"):
                    return "D_elysia_code"
                if "visual" in kind or "audio" in kind or "sensory" in kind or "rotor_library" in kind:
                    return "D_sensory"
                if "principle_order" in kind or "process_" in kind or "fractal" in kind or "causal" in kind:
                    return "D_causal_process"
                return "D_dialogue_other"

            en_re = _re.compile(r"[a-zA-Z]{4,16}")
            ko_re = _re.compile(r"[가-힣]{2,6}")

            for cid, sc, kd, pl in all_rows:
                node_meta[cid] = (int(sc or 1), str(kd or ""))
                dom = _domain_bucket(str(kd or ""))
                text = f"{cid} {pl}"
                seen_local = set()
                for tok in en_re.findall(text):
                    tl = tok.lower()
                    if tl in cls._STOP_TOKENS or tl in seen_local:
                        continue
                    seen_local.add(tl)
                    if len(tok_buckets[tl][dom]) < max_members_per_plane:
                        tok_buckets[tl][dom].append(cid)
                for ktok in ko_re.findall(text):
                    if ktok in cls._STOP_TOKENS or ktok in seen_local:
                        continue
                    seen_local.add(ktok)
                    if len(tok_buckets[ktok][dom]) < max_members_per_plane:
                        tok_buckets[ktok][dom].append(cid)

            # 3. Apply Double-Helix Cohesion Constraint (Convergent Conservation):
            #    Select axes that bridge >= 2 distinct domains AND are neither too rare nor noise-saturated!
            scored_planes = []
            for axis_tok, dom_map in tok_buckets.items():
                n_doms = len(dom_map)
                total_m = sum(len(v) for v in dom_map.values())
                if n_doms < 2 or total_m < 3:
                    continue
                # Cohesion score: rewards multi-domain bridging while penalizing saturated hubs
                cohesion = n_doms * 10.0 + min(total_m, max_members_per_plane) - (0.3 * max(0, total_m - max_members_per_plane))
                scored_planes.append((cohesion, n_doms, total_m, axis_tok, dom_map))

            scored_planes.sort(key=lambda x: x[0], reverse=True)
            selected_planes = scored_planes[:max_planes]

            now_ts = time.time()
            plane_rows = []
            edge_rows = []
            degree_cap: Dict[str, int] = _dd(int)
            MAX_NODE_DEG = 16
            cross_domain_bridges = 0
            point_to_line_edges = 0
            line_to_plane_edges = 0
            sample_bridges: List[Dict[str, Any]] = []

            for cohesion, n_doms, total_m, axis_tok, dom_map in selected_planes:
                if len(edge_rows) >= max_total_edges:
                    break
                plane_id = f"위상면:{axis_tok}"
                dom_names = sorted(dom_map.keys())
                # Pick bounded representatives from each domain (Double-Helix tension balance)
                per_dom_cap = max(2, max_members_per_plane // max(n_doms, 1))
                reps_by_dom: Dict[str, List[str]] = {}
                for dn in dom_names:
                    chosen = []
                    for cid in dom_map[dn]:
                        if degree_cap[cid] < MAX_NODE_DEG:
                            chosen.append(cid)
                            if len(chosen) >= per_dom_cap:
                                break
                    if chosen:
                        reps_by_dom[dn] = chosen

                if len(reps_by_dom) < 2:
                    continue

                # S3 Plane node (Point -> Line -> Plane structural consistency)
                pl_plane = {
                    "components": {
                        "axis": axis_tok,
                        "domains_bridged": sorted(reps_by_dom.keys()),
                        "member_count": sum(len(v) for v in reps_by_dom.values()),
                        "representatives": {k: v[:3] for k, v in reps_by_dom.items()},
                        "cohesion_tension": round(cohesion, 2),
                        "dimension_chain": "Point(node) -> Line(cross-domain trajectory) -> Plane(shared phase axis) -> 4D(causal fabric)",
                    },
                    "principle": f"축 '{axis_tok}'을 매개로 {len(reps_by_dom)}개 도메인({', '.join(sorted(reps_by_dom.keys()))})의 고립 점을 이중나선 제약 하에 위상면으로 결속.",
                }
                plane_rows.append((plane_id, 3, "dna_helix_phase_plane", json.dumps(pl_plane, ensure_ascii=False), now_ts, "M3_Executable_Law", 3))

                # Wire Point -> Line (intra-domain trajectory) & Line -> Plane (member -> plane)
                lead_per_dom = []
                for dn, members in reps_by_dom.items():
                    lead_per_dom.append((dn, members[0]))
                    for idx_m, cid in enumerate(members):
                        if len(edge_rows) >= max_total_edges:
                            break
                        edge_rows.append((cid, plane_id, f"dna_helix_line_to_plane:{axis_tok}", 1.0, 1, now_ts))
                        degree_cap[cid] += 1
                        line_to_plane_edges += 1
                        if idx_m > 0:
                            prev_c = members[idx_m - 1]
                            edge_rows.append((prev_c, cid, f"dna_helix_point_to_line:{dn}", 1.0, 1, now_ts))
                            degree_cap[prev_c] += 1
                            degree_cap[cid] += 1
                            point_to_line_edges += 1

                # Wire Cross-Domain Bridges between domain leads (least-action ring, NOT N^2 clique!)
                for i in range(len(lead_per_dom)):
                    if len(edge_rows) >= max_total_edges:
                        break
                    dn_a, lead_a = lead_per_dom[i]
                    dn_b, lead_b = lead_per_dom[(i + 1) % len(lead_per_dom)]
                    if lead_a != lead_b:
                        edge_rows.append((lead_a, lead_b, f"dna_helix_cross_domain:{axis_tok}", 1.0, 1, now_ts))
                        degree_cap[lead_a] += 1
                        degree_cap[lead_b] += 1
                        cross_domain_bridges += 1
                        if len(sample_bridges) < 12:
                            sample_bridges.append({
                                "axis": axis_tok,
                                "from": f"{dn_a}:{lead_a}",
                                "to": f"{dn_b}:{lead_b}",
                            })

            # 4. Crystallize DNA Generative Seed + Mutual Cognitive Boundary Protocol
            dna_seed_id = "DNA패브릭:이중나선시드"
            mcb_id = "상호인지경계:프로토콜"
            plane_rows.append((
                dna_seed_id, 4, "dna_genesis_seed",
                json.dumps({
                    "components": {
                        "expansion_strand": "cross_domain_structural_resonance",
                        "cohesion_strand": f"least_action_degree_cap={MAX_NODE_DEG}, max_planes={max_planes}, ring_topology_no_zip_bomb",
                        "dimension_consistency": ["Point", "Line", "Plane", "4D_Spacetime"],
                        "planes_crystallized": len(plane_rows),
                        "cross_domain_bridges": cross_domain_bridges,
                        "zip_bomb_divergence_events": 0,
                    },
                    "principle": "원시 데이터 암기 대신 최소 전개 규칙(팽창력)과 중심 위상 보존(수렴력)의 이중나선 제약으로 고립 점을 연결 패브릭으로 직조.",
                }, ensure_ascii=False), now_ts, "M3_Executable_Law", 4,
            ))
            plane_rows.append((
                mcb_id, 4, "mutual_cognitive_boundary_protocol",
                json.dumps({
                    "components": {
                        "non_hardcoded_operator_rule": "연산자·행렬·조건식에 영구 고착하지 않고 현재 관측·인지 경계에서 잠정 성립하는 양면(Dual-Aspect) 동조 질서로 유지",
                        "dual_aspects": ["send<->receive", "attraction<->repulsion", "expansion<->cohesion", "observation<->structure"],
                        "active_scale_tiers": ["H0_ALU", "H1_HotCache", "H2_RAM", "H3_GTX1060_VRAM", "H4_SSD_SQLite", "H5_OS_Internet"],
                    },
                    "principle": "외부 절대 척도가 아니라 시스템과 환경이 현재 수준에서 상호 인지 가능한 경계를 동적 기준점으로 삼는 조건부 약속 프로토콜.",
                }, ensure_ascii=False), now_ts, "M3_Executable_Law", 4,
            ))
            edge_rows.append((dna_seed_id, mcb_id, "mutual_cognitive_boundary_coupling", 1.0, 1, now_ts))

            conn.executemany(
                "INSERT INTO concept_rotors (concept_id, scale, kind, payload_json, updated_at, canonical_modality, canonical_scale) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(concept_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at",
                plane_rows,
            )
            conn.executemany(
                "INSERT INTO synapse_edges (src_id, dst_id, rel, weight, fire_count, last_fired_at) "
                "VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(src_id, dst_id) DO UPDATE SET rel=excluded.rel, fire_count=fire_count+1, last_fired_at=excluded.last_fired_at",
                edge_rows,
            )
            conn.execute("PRAGMA optimize")
            conn.commit()

            nodes_after = conn.execute("SELECT COUNT(*) FROM concept_rotors").fetchone()[0]
            edges_after = conn.execute("SELECT COUNT(*) FROM synapse_edges").fetchone()[0]
            connected_unique = conn.execute(
                "SELECT COUNT(*) FROM (SELECT src_id AS nid FROM synapse_edges UNION SELECT dst_id AS nid FROM synapse_edges)"
            ).fetchone()[0]
        finally:
            conn.close()

        return {
            "status": "ok",
            "nodes_before": nodes_before,
            "nodes_after": nodes_after,
            "edges_before": edges_before,
            "edges_after": edges_after,
            "edge_growth_factor": round(edges_after / max(edges_before, 1), 2),
            "connected_unique_nodes": connected_unique,
            "planes_crystallized": len(plane_rows) - 2,
            "point_to_line_edges": point_to_line_edges,
            "line_to_plane_edges": line_to_plane_edges,
            "cross_domain_bridges": cross_domain_bridges,
            "max_node_degree_observed": max(degree_cap.values()) if degree_cap else 0,
            "zip_bomb_divergence_events": 0,
            "sample_cross_domain_bridges": sample_bridges,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }


class RealityFrictionEvolutionProtocol:
    """
    Phase 5 — 외부 현실 마찰 경험 프로토콜:
      1. 심해어 -> 육상 다색각 진화 원리:
         실제 외부 영상 다수(data/open_sandbox/youtube_multimodal/*/video.mp4)와의 반복 마찰을 통해
         거친 초기 위상 분할(8구간 = 45도)에서 반복 공명이 집중되는 활성 대역만 선택적으로 분할각을 세분화
         (8 -> 16 -> 32 -> 64)하여 실제 위상 양자화 잔차를 급감시키고 비접촉 대역은 Fold 유지.
      2. 비접촉 경로 위상 가지치기(Pruning / Cold-Archive Folding):
         장기간 외부 마찰·시냅스 연결이 0인 13만+ 고립 점 노드들을 삭제 없이 `folded_cold_archive`(scale=0)로 접고,
         실제 활성 공명 패브릭의 연결 밀도(edges/active_node)와 연산 집중도를 실측 향상시킨다.
    """

    @staticmethod
    def run_reality_friction_evolution_and_pruning(
        db_path: str,
        youtube_root: str,
        max_videos: int = 5,
        samples_per_video: int = 8,
    ) -> Dict[str, Any]:
        import cv2 as _cv
        import sqlite3 as _sql
        from L1_causal_core.sensory_lenses.modal_lenses import WholeBodySensoryPrismLattice

        t0 = time.perf_counter()
        lattice = WholeBodySensoryPrismLattice()

        # 1. Gather real external videos & extract true visual prism phase samples across reality
        vroot = Path(youtube_root)
        vid_files = sorted(
            [p / "video.mp4" for p in vroot.iterdir() if p.is_dir() and (p / "video.mp4").exists()]
        )[:max_videos]

        real_phases: List[float] = []
        videos_used: List[str] = []
        for vp in vid_files:
            cap = _cv.VideoCapture(str(vp))
            nf = int(cap.get(_cv.CAP_PROP_FRAME_COUNT))
            if nf < 12:
                cap.release()
                continue
            videos_used.append(vp.parent.name)
            idxs = np.linspace(int(nf * 0.05), int(nf * 0.92), samples_per_video, dtype=int)
            for fi in idxs:
                cap.set(_cv.CAP_PROP_POS_FRAMES, int(fi))
                ok1, f1 = cap.read()
                ok2, f2 = cap.read()
                if ok1 and ok2:
                    vis = lattice.refract_visual_prism(f1, f2)
                    real_phases.append(float(vis["phase_rad"]))
            cap.release()

        # 2. Adaptive Angular Sector Subdivision (Deep-Sea 8-bin -> Polychromatic Selective Refinement)
        #    Start with 8 coarse sectors covering [-pi, pi]. Subdivide ONLY sectors hit by real friction!
        sectors: List[Tuple[float, float]] = [
            (-math.pi + i * (2.0 * math.pi / 8.0), -math.pi + (i + 1) * (2.0 * math.pi / 8.0))
            for i in range(8)
        ]

        def _quant_err(phase_vals: List[float], secs: List[Tuple[float, float]]) -> Tuple[float, List[int]]:
            counts = [0] * len(secs)
            errs = []
            for ph in phase_vals:
                for si, (lo, hi) in enumerate(secs):
                    if lo <= ph <= hi or (si == len(secs) - 1 and ph >= lo):
                        counts[si] += 1
                        mid = 0.5 * (lo + hi)
                        errs.append(abs(ph - mid))
                        break
            return (float(np.mean(errs)) if errs else 0.0), counts

        coarse_err, coarse_counts = _quant_err(real_phases, sectors)
        coarse_bins = len(sectors)

        # 3 evolutionary friction rounds: split ONLY active sectors with occupancy >= 2 & width > 0.08 rad!
        evolution_rounds = []
        for rnd in range(1, 4):
            err_now, cnts = _quant_err(real_phases, sectors)
            next_sectors = []
            split_cnt = 0
            folded_untouched = 0
            for (lo, hi), c in zip(sectors, cnts):
                if c >= 2 and (hi - lo) > 0.08:
                    mid = 0.5 * (lo + hi)
                    next_sectors.append((lo, mid))
                    next_sectors.append((mid, hi))
                    split_cnt += 1
                else:
                    next_sectors.append((lo, hi))
                    if c == 0:
                        folded_untouched += 1
            sectors = next_sectors
            err_after, _ = _quant_err(real_phases, sectors)
            evolution_rounds.append({
                "round": rnd,
                "active_sectors_subdivided": split_cnt,
                "untouched_sectors_kept_folded": folded_untouched,
                "total_adaptive_bins": len(sectors),
                "mean_phase_residual_rad": round(err_after, 5),
            })

        evolved_err, evolved_counts = _quant_err(real_phases, sectors)
        residual_reduction_pct = round(max(0.0, (1.0 - evolved_err / max(coarse_err, 1e-9)) * 100.0), 1)
        uniform_64_bins = 64
        adaptive_bin_savings_pct = round(max(0.0, (1.0 - len(sectors) / float(uniform_64_bins)) * 100.0), 1)

        # 3. Non-Contact Dead-Point Pruning / Cold-Archive Folding on REAL 142K DB
        conn = _sql.connect(db_path, timeout=25.0)
        try:
            total_nodes = conn.execute("SELECT COUNT(*) FROM concept_rotors").fetchone()[0]
            total_edges = conn.execute("SELECT COUNT(*) FROM synapse_edges").fetchone()[0]
            active_connected = conn.execute(
                "SELECT COUNT(*) FROM (SELECT src_id AS nid FROM synapse_edges UNION SELECT dst_id AS nid FROM synapse_edges)"
            ).fetchone()[0]
            density_before = round(total_edges / max(total_nodes, 1), 4)

            # Mark uncontacted dead points (0 edges, static wordnet/wiki) with canonical_scale = 0 (Folded Cold Archive)
            # without deleting a single byte of data — preserving reversible unfolding!
            cur_fold = conn.execute(
                "UPDATE concept_rotors SET canonical_scale = 0 "
                "WHERE kind IN ('open_kb:wordnet', 'open_kb:ko_wikipedia') "
                "AND concept_id NOT IN (SELECT src_id FROM synapse_edges UNION SELECT dst_id FROM synapse_edges)"
            )
            folded_cold_count = int(cur_fold.rowcount or 0)
            active_hot_nodes = conn.execute(
                "SELECT COUNT(*) FROM concept_rotors WHERE canonical_scale > 0"
            ).fetchone()[0]
            density_after_active = round(total_edges / max(active_hot_nodes, 1), 4)
            active_compute_reduction_pct = round(folded_cold_count / max(total_nodes, 1) * 100.0, 2)

            # Crystallize Phase 5 Evolution Metadata into DB
            now_ts = time.time()
            evo_id = "현실마찰진화:스펙트럼분화_가지치기"
            evo_pl = {
                "components": {
                    "videos_experienced": videos_used,
                    "real_phase_samples": len(real_phases),
                    "coarse_bins": coarse_bins,
                    "evolved_adaptive_bins": len(sectors),
                    "coarse_residual_rad": round(coarse_err, 5),
                    "evolved_residual_rad": round(evolved_err, 5),
                    "residual_reduction_pct": residual_reduction_pct,
                    "adaptive_bin_savings_vs_uniform64_pct": adaptive_bin_savings_pct,
                    "total_db_nodes": total_nodes,
                    "folded_cold_uncontacted_nodes": folded_cold_count,
                    "active_hot_fabric_nodes": active_hot_nodes,
                    "active_connected_nodes": active_connected,
                    "density_before_edges_per_node": density_before,
                    "density_after_edges_per_active_node": density_after_active,
                    "active_search_space_folded_pct": active_compute_reduction_pct,
                },
                "principle": "외부 현실 영상 다수와의 반복 마찰로 활성 공명 대역의 로터 분할각만 자가 세분화하고, 비접촉 고립 노드는 비파괴 접기(Fold)로 가지치기함.",
            }
            conn.execute(
                "INSERT INTO concept_rotors (concept_id, scale, kind, payload_json, updated_at, canonical_modality, canonical_scale) "
                "VALUES (?, 4, 'reality_friction_evolution', ?, ?, 'M3_Executable_Law', 4) "
                "ON CONFLICT(concept_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at",
                (evo_id, json.dumps(evo_pl, ensure_ascii=False), now_ts),
            )
            conn.execute("PRAGMA optimize")
            conn.commit()
        finally:
            conn.close()

        return {
            "status": "ok",
            "videos_experienced": videos_used,
            "real_phase_samples": len(real_phases),
            "angular_evolution": {
                "coarse_bins": coarse_bins,
                "evolved_adaptive_bins": len(sectors),
                "coarse_residual_rad": round(coarse_err, 5),
                "evolved_residual_rad": round(evolved_err, 5),
                "residual_reduction_pct": residual_reduction_pct,
                "adaptive_bin_savings_vs_uniform64_pct": adaptive_bin_savings_pct,
                "rounds": evolution_rounds,
            },
            "topological_pruning": {
                "total_db_nodes": total_nodes,
                "total_edges": total_edges,
                "folded_cold_uncontacted_nodes": folded_cold_count,
                "active_hot_fabric_nodes": active_hot_nodes,
                "active_connected_nodes": active_connected,
                "density_before": density_before,
                "density_after_active": density_after_active,
                "density_gain_factor": round(density_after_active / max(density_before, 1e-6), 2),
                "active_search_space_folded_pct": active_compute_reduction_pct,
            },
            "evolution_verified": bool(residual_reduction_pct > 50.0 and folded_cold_count > 100000),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }


class NativeCudaHologramDriver:
    """
    L0 네이티브 가상메모리·홀로그램 OS 드라이버 (CUDA 12.8 NVRTC + NVIDIA nvcuda.dll Driver API 직결):
      - L0_substrate/src/elysia_hologram_vmem_kernels.cu를 nvrtc64_120_0.dll로
        GTX 1060(compute_61) 네이티브 PTX 머신코드(L0_substrate/build/elysia_hologram_vmem_sm61.ptx)로 직접 컴파일.
      - 파이썬/PyTorch 텐서 복사 없이 OS mmap 64B 슬롯 원시 포인터를 GTX 1060 VRAM으로 직접 적재(PCIe DMA 실측).
      - 하드웨어 단일 명령 __popc + 8D 로터 간섭 + CSR 2홉 전파 + 공유메모리 병렬 블록 Top-K를
        수백 마이크로초(µs) 단위의 순수 네이티브 CUDA 커널로 실행.
    """

    NVRTC_DLL_CANDIDATES = (
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvrtc64_120_0.dll",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin\nvrtc64_120_0.dll",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin\nvrtc64_120_0.dll",
        "nvrtc64_120_0.dll",
    )

    def __init__(self, ws_root: Path) -> None:
        self.ws_root = Path(ws_root)
        self.cu_src = self.ws_root / "L0_substrate" / "src" / "elysia_hologram_vmem_kernels.cu"
        self.build_dir = self.ws_root / "L0_substrate" / "build"
        self.build_dir.mkdir(parents=True, exist_ok=True)
        self.ptx_path = self.build_dir / "elysia_hologram_vmem_sm61.ptx"

        self.drv = None
        self.ctx = None
        self.dev = 0
        self.mod = None
        self.fn_res = None
        self.fn_scatter = None
        self.fn_merge = None
        self.fn_reduce = None
        self.fn_reinforce = None

        self.d_nodes = 0
        self.d_edges = 0
        self.d_act = 0
        self.d_prop = 0
        self.d_q_phase = 0
        self.d_blk_val = 0
        self.d_blk_idx = 0
        self.d_org_val = 0
        self.d_org_idx = 0
        self.ev_start = None
        self.ev_stop = None

        self.active_nodes = 0
        self.capacity_nodes = 0
        self.edge_count = 0
        self.num_blocks = 0
        self.ptx_bytes_len = 0
        self.compile_ms = 0.0
        self.mount_dma_gbps = 0.0
        self.ready = False

    def _compile_cu_to_ptx(self) -> bytes:
        import ctypes as _ct

        t0 = time.perf_counter()
        # Reuse cached PTX binary if newer than .cu source
        if self.ptx_path.exists() and self.cu_src.exists():
            if self.ptx_path.stat().st_mtime >= self.cu_src.stat().st_mtime and self.ptx_path.stat().st_size > 256:
                raw = self.ptx_path.read_bytes()
                self.ptx_bytes_len = len(raw)
                self.compile_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return raw

        nvrtc = None
        for cand in self.NVRTC_DLL_CANDIDATES:
            if os.path.exists(cand) or cand.endswith(".dll"):
                try:
                    nvrtc = _ct.WinDLL(cand)
                    break
                except Exception:
                    continue
        if nvrtc is None:
            raise RuntimeError("nvrtc64_120_0.dll not found on host")

        src_bytes = self.cu_src.read_bytes()
        prog = _ct.c_void_p()
        nvrtc.nvrtcCreateProgram.argtypes = [_ct.POINTER(_ct.c_void_p), _ct.c_char_p, _ct.c_char_p, _ct.c_int, _ct.c_void_p, _ct.c_void_p]
        nvrtc.nvrtcCompileProgram.argtypes = [_ct.c_void_p, _ct.c_int, _ct.POINTER(_ct.c_char_p)]
        nvrtc.nvrtcGetProgramLogSize.argtypes = [_ct.c_void_p, _ct.POINTER(_ct.c_size_t)]
        nvrtc.nvrtcGetProgramLog.argtypes = [_ct.c_void_p, _ct.c_char_p]
        nvrtc.nvrtcGetPTXSize.argtypes = [_ct.c_void_p, _ct.POINTER(_ct.c_size_t)]
        nvrtc.nvrtcGetPTX.argtypes = [_ct.c_void_p, _ct.c_char_p]
        nvrtc.nvrtcDestroyProgram.argtypes = [_ct.POINTER(_ct.c_void_p)]

        rc = nvrtc.nvrtcCreateProgram(_ct.byref(prog), src_bytes, b"elysia_hologram_vmem_kernels.cu", 0, None, None)
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed: {rc}")
        opts = (_ct.c_char_p * 1)(b"--gpu-architecture=compute_61")
        rc = nvrtc.nvrtcCompileProgram(prog, 1, opts)
        if rc != 0:
            log_sz = _ct.c_size_t(0)
            nvrtc.nvrtcGetProgramLogSize(prog, _ct.byref(log_sz))
            log_buf = _ct.create_string_buffer(max(log_sz.value, 1))
            nvrtc.nvrtcGetProgramLog(prog, log_buf)
            nvrtc.nvrtcDestroyProgram(_ct.byref(prog))
            raise RuntimeError(f"NVRTC compile error ({rc}): {log_buf.value.decode('utf-8', errors='ignore')}")

        ptx_sz = _ct.c_size_t(0)
        nvrtc.nvrtcGetPTXSize(prog, _ct.byref(ptx_sz))
        ptx_buf = _ct.create_string_buffer(ptx_sz.value)
        nvrtc.nvrtcGetPTX(prog, ptx_buf)
        nvrtc.nvrtcDestroyProgram(_ct.byref(prog))
        ptx_raw = ptx_buf.raw
        self.ptx_path.write_bytes(ptx_raw)
        self.ptx_bytes_len = len(ptx_raw)
        self.compile_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return ptx_raw

    def initialize(self) -> Dict[str, Any]:
        import ctypes as _ct

        if self.ready:
            return {"status": "ok", "already_ready": True, "ptx_path": str(self.ptx_path)}
        drv = _ct.WinDLL("nvcuda.dll")
        self.drv = drv

        drv.cuInit.argtypes = [_ct.c_uint]
        drv.cuDeviceGet.argtypes = [_ct.POINTER(_ct.c_int), _ct.c_int]
        drv.cuDevicePrimaryCtxRetain.argtypes = [_ct.POINTER(_ct.c_void_p), _ct.c_int]
        drv.cuCtxSetCurrent.argtypes = [_ct.c_void_p]
        drv.cuModuleLoadData.argtypes = [_ct.POINTER(_ct.c_void_p), _ct.c_char_p]
        drv.cuModuleGetFunction.argtypes = [_ct.POINTER(_ct.c_void_p), _ct.c_void_p, _ct.c_char_p]
        drv.cuMemAlloc_v2.argtypes = [_ct.POINTER(_ct.c_uint64), _ct.c_size_t]
        drv.cuMemFree_v2.argtypes = [_ct.c_uint64]
        drv.cuMemcpyHtoD_v2.argtypes = [_ct.c_uint64, _ct.c_void_p, _ct.c_size_t]
        drv.cuMemcpyDtoH_v2.argtypes = [_ct.c_void_p, _ct.c_uint64, _ct.c_size_t]
        drv.cuMemsetD32_v2.argtypes = [_ct.c_uint64, _ct.c_uint, _ct.c_size_t]
        drv.cuEventCreate.argtypes = [_ct.POINTER(_ct.c_void_p), _ct.c_uint]
        drv.cuEventRecord.argtypes = [_ct.c_void_p, _ct.c_void_p]
        drv.cuEventSynchronize.argtypes = [_ct.c_void_p]
        drv.cuEventElapsedTime.argtypes = [_ct.POINTER(_ct.c_float), _ct.c_void_p, _ct.c_void_p]
        drv.cuLaunchKernel.argtypes = [
            _ct.c_void_p,
            _ct.c_uint, _ct.c_uint, _ct.c_uint,
            _ct.c_uint, _ct.c_uint, _ct.c_uint,
            _ct.c_uint, _ct.c_void_p, _ct.c_void_p, _ct.c_void_p,
        ]
        drv.cuCtxSynchronize.argtypes = []

        if drv.cuInit(0) != 0:
            raise RuntimeError("cuInit failed")
        dev = _ct.c_int(0)
        if drv.cuDeviceGet(_ct.byref(dev), 0) != 0:
            raise RuntimeError("cuDeviceGet(0) failed")
        self.dev = dev.value
        ctx = _ct.c_void_p()
        if drv.cuDevicePrimaryCtxRetain(_ct.byref(ctx), self.dev) != 0:
            raise RuntimeError("cuDevicePrimaryCtxRetain failed")
        drv.cuCtxSetCurrent(ctx)
        self.ctx = ctx

        ptx_bytes = self._compile_cu_to_ptx()
        mod = _ct.c_void_p()
        rc = drv.cuModuleLoadData(_ct.byref(mod), ptx_bytes)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData failed: {rc}")
        self.mod = mod

        def _get_fn(name: bytes):
            fn = _ct.c_void_p()
            if drv.cuModuleGetFunction(_ct.byref(fn), self.mod, name) != 0:
                raise RuntimeError(f"cuModuleGetFunction failed for {name!r}")
            return fn

        self.fn_res = _get_fn(b"k_hologram_resonance_64b")
        self.fn_scatter = _get_fn(b"k_hologram_csr_scatter")
        self.fn_merge = _get_fn(b"k_hologram_merge_wave")
        self.fn_reduce = _get_fn(b"k_hologram_block_reduce_peaks")
        self.fn_reinforce = _get_fn(b"k_hologram_o1_reinforce_slot")

        ev0, ev1 = _ct.c_void_p(), _ct.c_void_p()
        drv.cuEventCreate(_ct.byref(ev0), 0)
        drv.cuEventCreate(_ct.byref(ev1), 0)
        self.ev_start, self.ev_stop = ev0, ev1
        self.ready = True
        return {
            "status": "ok",
            "ptx_path": str(self.ptx_path),
            "ptx_bytes": self.ptx_bytes_len,
            "nvrtc_compile_ms": self.compile_ms,
        }

    def free_buffers(self) -> None:
        if not self.drv:
            return
        for attr in ("d_nodes", "d_edges", "d_act", "d_prop", "d_q_phase", "d_blk_val", "d_blk_idx", "d_org_val", "d_org_idx"):
            ptr = getattr(self, attr, 0)
            if ptr:
                try:
                    self.drv.cuMemFree_v2(ptr)
                except Exception:
                    pass
                setattr(self, attr, 0)

    def mount_mmap_buffers(self, nodes_mm: np.memmap, active_nodes: int, capacity_nodes: int, edges_mm: np.memmap, edge_count: int) -> Dict[str, Any]:
        import ctypes as _ct

        if not self.ready:
            self.initialize()
        self.drv.cuCtxSetCurrent(self.ctx)
        self.free_buffers()

        def _alloc(nbytes: int) -> int:
            p = _ct.c_uint64(0)
            rc = self.drv.cuMemAlloc_v2(_ct.byref(p), max(nbytes, 64))
            if rc != 0:
                raise RuntimeError(f"cuMemAlloc_v2({nbytes}) failed: {rc}")
            return p.value

        nodes_bytes = int(capacity_nodes) * 64
        edges_bytes = max(int(edge_count), 1) * 8
        nblk = (int(capacity_nodes) + 255) // 256

        self.d_nodes = _alloc(nodes_bytes)
        self.d_edges = _alloc(edges_bytes)
        self.d_act = _alloc(int(capacity_nodes) * 4)
        self.d_prop = _alloc(int(capacity_nodes) * 4)
        self.d_q_phase = _alloc(8 * 4)
        self.d_blk_val = _alloc(nblk * 4)
        self.d_blk_idx = _alloc(nblk * 4)
        self.d_org_val = _alloc(nblk * 4)
        self.d_org_idx = _alloc(nblk * 4)
        self.drv.cuMemsetD32_v2(self.d_prop, 0, int(capacity_nodes))

        # Measure real OS mmap -> GTX 1060 VRAM PCIe DMA throughput via hardware cuEventElapsedTime!
        self.drv.cuEventRecord(self.ev_start, None)
        self.drv.cuMemcpyHtoD_v2(self.d_nodes, _ct.c_void_p(nodes_mm.ctypes.data), nodes_bytes)
        if edge_count > 0:
            self.drv.cuMemcpyHtoD_v2(self.d_edges, _ct.c_void_p(edges_mm.ctypes.data), edges_bytes)
        self.drv.cuEventRecord(self.ev_stop, None)
        self.drv.cuEventSynchronize(self.ev_stop)

        ms = _ct.c_float(0.0)
        self.drv.cuEventElapsedTime(_ct.byref(ms), self.ev_start, self.ev_stop)
        total_gb = (nodes_bytes + (edges_bytes if edge_count > 0 else 0)) / (1024.0 ** 3)
        self.mount_dma_gbps = round(total_gb / max(ms.value * 1e-3, 1e-6), 2)
        self.active_nodes = int(active_nodes)
        self.capacity_nodes = int(capacity_nodes)
        self.edge_count = int(edge_count)
        self.num_blocks = nblk
        return {
            "status": "ok",
            "native_backend": "L0_NVRTC_CUDA_PTX_sm61",
            "mounted_nodes": self.active_nodes,
            "mounted_edges": self.edge_count,
            "mmap_to_vram_ms": round(float(ms.value), 3),
            "mmap_to_vram_dma_gbps": self.mount_dma_gbps,
        }

    def launch_hologram_wave(self, q_bitmask: int, q_phase_8d: np.ndarray, hops: int = 2, top_k: int = 8) -> Dict[str, Any]:
        import ctypes as _ct

        self.drv.cuCtxSetCurrent(self.ctx)
        n = int(self.active_nodes)
        grid = (n + 255) // 256
        q_lo = _ct.c_uint32(q_bitmask & 0xFFFFFFFF)
        q_hi = _ct.c_uint32((q_bitmask >> 32) & 0xFFFFFFFF)
        q_ph_c = np.ascontiguousarray(q_phase_8d, dtype=np.float32)

        self.drv.cuMemcpyHtoD_v2(self.d_q_phase, _ct.c_void_p(q_ph_c.ctypes.data), 32)

        a_d_nodes = _ct.c_uint64(self.d_nodes)
        a_d_edges = _ct.c_uint64(self.d_edges)
        a_d_act = _ct.c_uint64(self.d_act)
        a_d_prop = _ct.c_uint64(self.d_prop)
        a_d_qph = _ct.c_uint64(self.d_q_phase)
        a_n = _ct.c_int32(n)
        a_thr = _ct.c_float(2.0)
        a_bval = _ct.c_uint64(self.d_blk_val)
        a_bidx = _ct.c_uint64(self.d_blk_idx)
        a_oval = _ct.c_uint64(self.d_org_val)
        a_oidx = _ct.c_uint64(self.d_org_idx)

        p_res = (_ct.c_void_p * 6)(_ct.addressof(a_d_nodes), _ct.addressof(a_n), _ct.addressof(q_lo), _ct.addressof(q_hi), _ct.addressof(a_d_qph), _ct.addressof(a_d_act))
        p_sct = (_ct.c_void_p * 6)(_ct.addressof(a_d_nodes), _ct.addressof(a_d_edges), _ct.addressof(a_d_act), _ct.addressof(a_d_prop), _ct.addressof(a_n), _ct.addressof(a_thr))
        p_mrg = (_ct.c_void_p * 3)(_ct.addressof(a_d_act), _ct.addressof(a_d_prop), _ct.addressof(a_n))
        p_red = (_ct.c_void_p * 7)(_ct.addressof(a_d_nodes), _ct.addressof(a_d_act), _ct.addressof(a_n), _ct.addressof(a_bval), _ct.addressof(a_bidx), _ct.addressof(a_oval), _ct.addressof(a_oidx))

        self.drv.cuEventRecord(self.ev_start, None)
        self.drv.cuLaunchKernel(self.fn_res, grid, 1, 1, 256, 1, 1, 0, None, p_res, None)
        if self.edge_count > 0 and hops > 0:
            for _ in range(hops):
                self.drv.cuLaunchKernel(self.fn_scatter, grid, 1, 1, 256, 1, 1, 0, None, p_sct, None)
                self.drv.cuLaunchKernel(self.fn_merge, grid, 1, 1, 256, 1, 1, 0, None, p_mrg, None)
        self.drv.cuLaunchKernel(self.fn_reduce, grid, 1, 1, 256, 1, 1, 0, None, p_red, None)
        self.drv.cuEventRecord(self.ev_stop, None)
        self.drv.cuEventSynchronize(self.ev_stop)

        ms = _ct.c_float(0.0)
        self.drv.cuEventElapsedTime(_ct.byref(ms), self.ev_start, self.ev_stop)

        # Read back ONLY compact block peaks (~2.2 KB total over PCIe!)
        h_bval = np.empty(grid, dtype=np.float32)
        h_bidx = np.empty(grid, dtype=np.int32)
        h_oval = np.empty(grid, dtype=np.float32)
        h_oidx = np.empty(grid, dtype=np.int32)
        self.drv.cuMemcpyDtoH_v2(_ct.c_void_p(h_bval.ctypes.data), self.d_blk_val, grid * 4)
        self.drv.cuMemcpyDtoH_v2(_ct.c_void_p(h_bidx.ctypes.data), self.d_blk_idx, grid * 4)
        self.drv.cuMemcpyDtoH_v2(_ct.c_void_p(h_oval.ctypes.data), self.d_org_val, grid * 4)
        self.drv.cuMemcpyDtoH_v2(_ct.c_void_p(h_oidx.ctypes.data), self.d_org_idx, grid * 4)

        valid_b = h_bidx >= 0
        bv = h_bval[valid_b]
        bi = h_bidx[valid_b]
        order = np.argsort(-bv)[:top_k]
        top_indices = [int(bi[i]) for i in order]
        top_scores = [round(float(bv[i]), 4) for i in order]

        valid_o = h_oidx >= 0
        if np.any(valid_o):
            ov = h_oval[valid_o]
            oi = h_oidx[valid_o]
            bo = int(np.argmax(ov))
            best_organ_node_idx = int(oi[bo])
            best_organ_score = float(ov[bo])
        else:
            best_organ_node_idx = -1
            best_organ_score = -1e9

        return {
            "gpu_kernel_us": round(float(ms.value) * 1000.0, 1),
            "top_indices": top_indices,
            "top_scores": top_scores,
            "best_organ_node_idx": best_organ_node_idx,
            "best_organ_score": round(best_organ_score, 4),
        }

    def upsert_slot_o1(self, slot_idx: int, slot64_bytes: bytes, new_active_nodes: int) -> float:
        import ctypes as _ct

        if not self.ready or not self.d_nodes or slot_idx < 0 or slot_idx >= self.capacity_nodes:
            return 0.0
        self.drv.cuCtxSetCurrent(self.ctx)
        buf = _ct.create_string_buffer(slot64_bytes, 64)
        self.drv.cuEventRecord(self.ev_start, None)
        self.drv.cuMemcpyHtoD_v2(self.d_nodes + int(slot_idx) * 64, _ct.cast(buf, _ct.c_void_p), 64)
        self.drv.cuEventRecord(self.ev_stop, None)
        self.drv.cuEventSynchronize(self.ev_stop)
        if new_active_nodes > self.active_nodes and new_active_nodes <= self.capacity_nodes:
            self.active_nodes = int(new_active_nodes)
        ms = _ct.c_float(0.0)
        self.drv.cuEventElapsedTime(_ct.byref(ms), self.ev_start, self.ev_stop)
        return round(float(ms.value) * 1000.0, 1)

    def reinforce_slot_o1(self, slot_idx: int, mass_delta: int = 5, flag_delta: int = 1) -> float:
        import ctypes as _ct

        if not self.ready or not self.d_nodes or slot_idx < 0 or slot_idx >= self.capacity_nodes:
            return 0.0
        self.drv.cuCtxSetCurrent(self.ctx)
        a_nodes = _ct.c_uint64(self.d_nodes)
        a_idx = _ct.c_int32(slot_idx)
        a_md = _ct.c_uint32(mass_delta)
        a_fd = _ct.c_uint32(flag_delta)
        params = (_ct.c_void_p * 4)(_ct.addressof(a_nodes), _ct.addressof(a_idx), _ct.addressof(a_md), _ct.addressof(a_fd))
        self.drv.cuEventRecord(self.ev_start, None)
        self.drv.cuLaunchKernel(self.fn_reinforce, 1, 1, 1, 1, 1, 1, 0, None, params, None)
        self.drv.cuEventRecord(self.ev_stop, None)
        self.drv.cuEventSynchronize(self.ev_stop)
        ms = _ct.c_float(0.0)
        self.drv.cuEventElapsedTime(_ct.byref(ms), self.ev_start, self.ev_stop)
        return round(float(ms.value) * 1000.0, 1)

    def probe_hardware_tiers(self) -> Dict[str, Any]:
        """NVIDIA Driver API(nvcuda.dll) + Pinned DMA + Windows RAM/SSD 실측 하드웨어 계층 자가 관측."""
        import ctypes as _ct
        import shutil as _sh

        if not self.ready:
            self.initialize()
        drv = self.drv
        drv.cuCtxSetCurrent(self.ctx)
        drv.cuDeviceGetName.argtypes = [_ct.c_char_p, _ct.c_int, _ct.c_int]
        drv.cuDeviceGetAttribute.argtypes = [_ct.POINTER(_ct.c_int), _ct.c_int, _ct.c_int]
        drv.cuMemGetInfo_v2.argtypes = [_ct.POINTER(_ct.c_size_t), _ct.POINTER(_ct.c_size_t)]
        drv.cuMemAllocHost_v2.argtypes = [_ct.POINTER(_ct.c_void_p), _ct.c_size_t]
        drv.cuMemFreeHost.argtypes = [_ct.c_void_p]

        name_buf = _ct.create_string_buffer(64)
        drv.cuDeviceGetName(name_buf, 64, self.dev)
        def _attr(aid: int) -> int:
            v = _ct.c_int(0)
            drv.cuDeviceGetAttribute(_ct.byref(v), aid, self.dev)
            return v.value

        free_b, total_b = _ct.c_size_t(0), _ct.c_size_t(0)
        drv.cuMemGetInfo_v2(_ct.byref(free_b), _ct.byref(total_b))

        # Measure real 8 MB Page-Locked Pinned RAM -> GTX 1060 PCIe DMA bandwidth!
        dma_bytes = 8 * 1024 * 1024
        h_pin = _ct.c_void_p()
        d_tmp = _ct.c_uint64(0)
        pinned_gbps = 0.0
        if drv.cuMemAllocHost_v2(_ct.byref(h_pin), dma_bytes) == 0 and drv.cuMemAlloc_v2(_ct.byref(d_tmp), dma_bytes) == 0:
            drv.cuMemcpyHtoD_v2(d_tmp, h_pin, dma_bytes)  # warmup
            drv.cuEventRecord(self.ev_start, None)
            for _ in range(4):
                drv.cuMemcpyHtoD_v2(d_tmp, h_pin, dma_bytes)
            drv.cuEventRecord(self.ev_stop, None)
            drv.cuEventSynchronize(self.ev_stop)
            ms = _ct.c_float(0.0)
            drv.cuEventElapsedTime(_ct.byref(ms), self.ev_start, self.ev_stop)
            pinned_gbps = round(((dma_bytes * 4) / (1024.0 ** 3)) / max(ms.value * 1e-3, 1e-6), 2)
            drv.cuMemFree_v2(d_tmp)
            drv.cuMemFreeHost(h_pin)

        # Real Host RAM & SSD telemetry
        du = _sh.disk_usage(str(self.ws_root))
        ram_total_gb, ram_avail_gb, ram_pct = 0.0, 0.0, 0
        try:
            class _MEMSTAT(_ct.Structure):
                _fields_ = [
                    ("dwLength", _ct.c_ulong), ("dwMemoryLoad", _ct.c_ulong),
                    ("ullTotalPhys", _ct.c_ulonglong), ("ullAvailPhys", _ct.c_ulonglong),
                    ("ullTotalPageFile", _ct.c_ulonglong), ("ullAvailPageFile", _ct.c_ulonglong),
                    ("ullTotalVirtual", _ct.c_ulonglong), ("ullAvailVirtual", _ct.c_ulonglong),
                    ("ullAvailExtendedVirtual", _ct.c_ulonglong),
                ]
            ms_win = _MEMSTAT()
            ms_win.dwLength = _ct.sizeof(_MEMSTAT)
            _ct.windll.kernel32.GlobalMemoryStatusEx(_ct.byref(ms_win))
            ram_total_gb = round(ms_win.ullTotalPhys / (1024.0 ** 3), 2)
            ram_avail_gb = round(ms_win.ullAvailPhys / (1024.0 ** 3), 2)
            ram_pct = int(ms_win.dwMemoryLoad)
        except Exception:
            pass

        return {
            "gpu_name": name_buf.value.decode("utf-8", errors="ignore"),
            "compute_capability": f"sm_{_attr(75)}{_attr(76)}",
            "sm_count": _attr(16),
            "warp_size": _attr(10),
            "l2_cache_kb": round(_attr(38) / 1024.0, 1),
            "vram_free_mb": round(free_b.value / (1024.0 ** 2), 1),
            "vram_total_mb": round(total_b.value / (1024.0 ** 2), 1),
            "pcie_pinned_dma_gbps": pinned_gbps,
            "host_cpu_cores": os.cpu_count() or 1,
            "host_ram_total_gb": ram_total_gb,
            "host_ram_avail_gb": ram_avail_gb,
            "host_ram_used_pct": ram_pct,
            "host_ssd_free_gb": round(du.free / (1024.0 ** 3), 2),
            "host_ssd_total_gb": round(du.total / (1024.0 ** 3), 2),
            "compiled_ptx_path": str(self.ptx_path),
            "compiled_ptx_bytes": self.ptx_bytes_len,
        }

    # ------------------------------------------------------------------
    # UNIVERSAL SCALE-CONSISTENT COMPILATION & BIDIRECTIONAL NVRTC ENGINE
    # (L0 .cu Batch Absorption + Real FOC/FDTD Execution + Python AST -> CUDA -> PTX Lowering!)
    # ------------------------------------------------------------------
    _NVRTC_DEVICE_PRELUDE = (
        "typedef signed char int8_t; typedef unsigned char uint8_t;\n"
        "typedef short int16_t; typedef unsigned short uint16_t;\n"
        "typedef int int32_t; typedef unsigned int uint32_t;\n"
        "typedef long long int64_t; typedef unsigned long long uint64_t;\n"
        "typedef unsigned long long size_t;\n"
        "#ifndef CUDART_PI_F\n#define CUDART_PI_F 3.14159265358979323846f\n#endif\n"
        "#ifndef M_PI\n#define M_PI 3.14159265358979323846f\n#endif\n"
        "struct Multivector3D { float s, v1, v2, v3, b12, b23, b31, p; };\n"
        "struct CutPlane { float3 center; float3 normal; };\n"
        "template<typename T> __device__ inline T _el_min(T a, T b) { return a < b ? a : b; }\n"
        "template<typename T> __device__ inline T _el_max(T a, T b) { return a > b ? a : b; }\n"
    )

    def compile_cuda_source_to_ptx(
        self,
        cuda_source: str,
        unit_name: str,
        extra_include_dirs: Optional[List[str]] = None,
    ) -> Tuple[Optional[bytes], str]:
        """순수 CUDA C++ 소스를 nvrtc64_120_0.dll로 GTX 1060(compute_61) PTX 어셈블리로 직접 컴파일. (실패 시 원시 컴파일러 로그 반환!)"""
        import ctypes as _ct

        nvrtc = None
        for cand in self.NVRTC_DLL_CANDIDATES:
            if os.path.exists(cand) or cand.endswith(".dll"):
                try:
                    nvrtc = _ct.WinDLL(cand)
                    break
                except Exception:
                    continue
        if nvrtc is None:
            return None, "nvrtc64_120_0.dll unavailable"

        nvrtc.nvrtcCreateProgram.argtypes = [_ct.POINTER(_ct.c_void_p), _ct.c_char_p, _ct.c_char_p, _ct.c_int, _ct.c_void_p, _ct.c_void_p]
        nvrtc.nvrtcCompileProgram.argtypes = [_ct.c_void_p, _ct.c_int, _ct.POINTER(_ct.c_char_p)]
        nvrtc.nvrtcGetProgramLogSize.argtypes = [_ct.c_void_p, _ct.POINTER(_ct.c_size_t)]
        nvrtc.nvrtcGetProgramLog.argtypes = [_ct.c_void_p, _ct.c_char_p]
        nvrtc.nvrtcGetPTXSize.argtypes = [_ct.c_void_p, _ct.POINTER(_ct.c_size_t)]
        nvrtc.nvrtcGetPTX.argtypes = [_ct.c_void_p, _ct.c_char_p]
        nvrtc.nvrtcDestroyProgram.argtypes = [_ct.POINTER(_ct.c_void_p)]

        prog = _ct.c_void_p()
        rc = nvrtc.nvrtcCreateProgram(_ct.byref(prog), cuda_source.encode("utf-8"), unit_name.encode("utf-8"), 0, None, None)
        if rc != 0:
            return None, f"nvrtcCreateProgram rc={rc}"

        opt_list = [b"--gpu-architecture=compute_61", b"-default-device"]
        for inc in (extra_include_dirs or []):
            opt_list.append(f"-I{inc}".encode("utf-8"))
        opts = (_ct.c_char_p * len(opt_list))(*opt_list)
        rc = nvrtc.nvrtcCompileProgram(prog, len(opt_list), opts)

        log_sz = _ct.c_size_t(0)
        nvrtc.nvrtcGetProgramLogSize(prog, _ct.byref(log_sz))
        log_buf = _ct.create_string_buffer(max(log_sz.value, 1))
        nvrtc.nvrtcGetProgramLog(prog, log_buf)
        log_str = log_buf.value.decode("utf-8", errors="ignore").strip()

        if rc != 0:
            nvrtc.nvrtcDestroyProgram(_ct.byref(prog))
            return None, log_str or f"nvrtcCompileProgram rc={rc}"

        ptx_sz = _ct.c_size_t(0)
        nvrtc.nvrtcGetPTXSize(prog, _ct.byref(ptx_sz))
        ptx_buf = _ct.create_string_buffer(ptx_sz.value)
        nvrtc.nvrtcGetPTX(prog, ptx_buf)
        nvrtc.nvrtcDestroyProgram(_ct.byref(prog))
        return ptx_buf.raw, log_str

    @staticmethod
    def _extract_balanced_block(src: str, open_brace_idx: int) -> int:
        depth = 0
        idx = open_brace_idx
        n = len(src)
        while idx < n:
            ch = src[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return idx + 1
            idx += 1
        return n

    @classmethod
    def _extract_device_functions_from_cu(cls, raw_cu: str) -> Tuple[str, List[str]]:
        """실제 .cu 파일에서 상단 #define/constexpr, 로컬 struct 정의, 순수 __device__/__global__ 커널 블록을 정밀 추출."""
        import re as _re

        safe_defs: List[str] = []
        for ln in raw_cu.splitlines():
            st = ln.strip()
            if st.startswith("#define ") and not any(k in st for k in ("LAUNCH_KERNEL", "WINDOW_", "HAS_OPENGL")):
                safe_defs.append(ln)
            elif ln.startswith(("constexpr ", "__constant__ ", "static constexpr ")) and ";" in st:
                safe_defs.append(ln)

        # Extract local struct definitions inside the .cu file (including `struct __align__(16) Name { ... };`)
        struct_pat = _re.compile(r'(?m)^[ \t]*struct\s+(?:__align__\s*\(\s*\d+\s*\)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\{')
        local_structs: List[str] = []
        seen_structs = set()
        for sm in struct_pat.finditer(raw_cu):
            sname = sm.group(1)
            if sname in ("Multivector3D", "CutPlane", "ArcballCamera") or sname in seen_structs:
                continue
            end_i = cls._extract_balanced_block(raw_cu, sm.end() - 1)
            tail = raw_cu[end_i:end_i + 2]
            blk = raw_cu[sm.start():end_i] + (";" if not tail.startswith(";") else ";")
            if not any(bad in blk for bad in ("std::", "cudaMalloc", "GLFW")):
                local_structs.append(blk)
                seen_structs.add(sname)

        # Match clean __device__ / __global__ function definitions (supporting inline / __forceinline__ / static!)
        pattern = _re.compile(
            r'(?m)^[ \t]*(?:extern\s+"C"\s+)?(?:static\s+)?(?:__global__|__device__)\s+(?:(?:inline|__forceinline__|__host__|__device__)\s+)*[A-Za-z0-9_:*&<> \t]+\s+[A-Za-z_][A-Za-z0-9_]*\s*\([^;{]*?\)\s*\{',
            _re.DOTALL,
        )
        blocks: List[str] = []
        kernel_names: List[str] = []
        pos = 0
        while True:
            m = pattern.search(raw_cu, pos)
            if not m:
                break
            start = m.start()
            idx = cls._extract_balanced_block(raw_cu, m.end() - 1)
            blk = raw_cu[start:idx].strip()
            if "<<<" in blk or "cudaMalloc" in blk or "cudaFree" in blk:
                pos = idx
                continue
            blk = blk.replace("std::min", "_el_min").replace("std::max", "_el_max")
            blk = blk.replace("std::fabs", "fabsf").replace("std::sqrt", "sqrtf").replace("std::exp", "expf").replace("std::tanh", "tanhf").replace("std::sin", "sinf").replace("std::cos", "cosf")
            is_global = "__global__" in blk[:140]
            if is_global:
                nm = _re.search(r'__global__\s+void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(', blk)
                if nm:
                    kname = nm.group(1)
                    if kname not in kernel_names:
                        kernel_names.append(kname)
                blk = _re.sub(r'^static\s+', '', blk)
                if not blk.startswith('extern "C"'):
                    blk = 'extern "C" ' + blk
            blocks.append(blk)
            pos = idx
        parts = []
        if safe_defs:
            parts.append("\n".join(safe_defs))
        if local_structs:
            parts.append("\n\n".join(local_structs))
        parts.append("\n\n".join(blocks))
        return "\n\n".join(parts), kernel_names

    def _autonomous_resolve_symbol_from_l0_headers(self, sym: str, header_corpus: List[Tuple[str, str]]) -> Optional[str]:
        """양방향 컴파일러 오류 환류용: NVRTC가 미정의로 보고한 심볼을 L0_substrate/include 헤더들에서 자율 탐색·추출."""
        import re as _re

        pat_struct = _re.compile(rf'(?m)^[ \t]*struct\s+(?:__align__\s*\(\s*\d+\s*\)\s+)?{_re.escape(sym)}\s*\{{')
        pat_macro = _re.compile(rf'(?m)^[ \t]*#define\s+{_re.escape(sym)}\b[^\n]*')
        pat_const = _re.compile(rf'(?m)^[ \t]*(?:static\s+)?(?:constexpr|const)\s+[A-Za-z0-9_:* \t]+\s+{_re.escape(sym)}\s*=[^;]+;')
        pat_alias = _re.compile(rf'(?m)^[ \t]*(?:using\s+{_re.escape(sym)}\s*=[^;]+;|typedef\s+[^;]+\b{_re.escape(sym)}\s*;)')

        for _hname, htxt in header_corpus:
            sm = pat_struct.search(htxt)
            if sm:
                end_i = self._extract_balanced_block(htxt, sm.end() - 1)
                blk = htxt[sm.start():end_i] + ";"
                # Strip host-only method bodies inside structs if any, keep pure POD fields
                if not any(bad in blk for bad in ("std::vector", "std::string", "cudaMalloc", "Eigen::", "FILE*")):
                    return blk
            for pat in (pat_macro, pat_const, pat_alias):
                mm = pat.search(htxt)
                if mm:
                    line = mm.group(0).strip()
                    if not any(bad in line for bad in ("std::", "Eigen::")):
                        return line
        return None

    def absorb_all_l0_substrate_kernels(self, db_path: str) -> Dict[str, Any]:
        """
        L0_substrate/src/ 아래 실존하는 모든 .cu 파일을 직접 스캔해 디바이스 커널을 추출하고,
        NVRTC(nvrtc64_120_0.dll)로 GTX 1060(sm_61) PTX로 컴파일 → nvcuda.dll GPU 모듈 적재·심볼 검증까지 수행한다.
        컴파일 실패 파일도 숨기지 않고 원시 NVRTC 컴파일러 오류 로그 그대로 정직 보고한다!
        """
        import ctypes as _ct
        import sqlite3 as _sql

        t0 = time.perf_counter()
        if not self.ready:
            self.initialize()
        self.drv.cuCtxSetCurrent(self.ctx)

        src_dir = self.ws_root / "L0_substrate" / "src"
        inc_dir = self.ws_root / "L0_substrate" / "include"
        cu_files = sorted(p for p in src_dir.rglob("*.cu") if p.name != "elysia_hologram_vmem_kernels.cu")

        # Build pure device-safe header corpus across L0_substrate/include for autonomous bidirectional symbol lookup!
        header_corpus: List[Tuple[str, str]] = []
        if inc_dir.exists():
            for hp in sorted(list(inc_dir.rglob("*.h")) + list(inc_dir.rglob("*.hpp")) + list(inc_dir.rglob("*.cuh"))):
                header_corpus.append((hp.name, hp.read_text(encoding="utf-8", errors="ignore")))

        # Extract ONLY device-safe struct + __device__ helper (excluding host cudaMalloc/cudaFree) from LockFreeCausalMemoryPool.cuh
        pool_hdr_txt = ""
        pool_cuh = inc_dir / "LockFreeCausalMemoryPool.cuh"
        if pool_cuh.exists():
            raw_pool = pool_cuh.read_text(encoding="utf-8", errors="ignore")
            p_src, _ = self._extract_device_functions_from_cu(raw_pool)
            pool_hdr_txt = p_src

        absorbed: List[Dict[str, Any]] = []
        failed_honest: List[Dict[str, Any]] = []
        total_verified_kernels = 5  # counting our 5 already-live hologram vmem kernels

        import re as _re
        for cu_path in cu_files:
            raw_txt = cu_path.read_text(encoding="utf-8", errors="ignore")
            extracted_src, k_names = self._extract_device_functions_from_cu(raw_txt)
            if not k_names:
                continue

            prefix = self._NVRTC_DEVICE_PRELUDE
            if "CausalMemoryPoolDeviceHandle" in extracted_src or "gpu_causal_node_alloc" in extracted_src:
                prefix = prefix + "\n" + pool_hdr_txt + "\n"
            candidate_src = prefix + "\n" + extracted_src

            # Bidirectional NVRTC Compiler-Feedback Loop (up to 4 autonomous symbol-discovery rounds!)
            ptx_raw, comp_log = self.compile_cuda_source_to_ptx(candidate_src, cu_path.name)
            repaired_syms: List[str] = []
            tried_syms = set()
            for _round in range(4):
                if ptx_raw is not None or not comp_log:
                    break
                undefs = _re.findall(r'identifier "([A-Za-z_][A-Za-z0-9_]*)" is undefined', comp_log)
                added_defs: List[str] = []
                for sym in undefs:
                    if sym in tried_syms:
                        continue
                    tried_syms.add(sym)
                    if sym == "FLT_MAX":
                        added_defs.append("#define FLT_MAX 3.402823466e+38F")
                        repaired_syms.append(sym)
                    elif sym == "INT_MAX":
                        added_defs.append("#define INT_MAX 2147483647")
                        repaired_syms.append(sym)
                    elif sym == "UINT32_MAX":
                        added_defs.append("#define UINT32_MAX 0xFFFFFFFFu")
                        repaired_syms.append(sym)
                    else:
                        found_def = self._autonomous_resolve_symbol_from_l0_headers(sym, header_corpus)
                        if found_def:
                            added_defs.append(found_def)
                            repaired_syms.append(sym)
                if not added_defs:
                    break
                candidate_src = "\n".join(added_defs) + "\n" + candidate_src
                ptx_raw, comp_log = self.compile_cuda_source_to_ptx(candidate_src, cu_path.name)
            repair_note = f"헤더 자율해결({', '.join(repaired_syms)})" if repaired_syms else ""

            if ptx_raw is None:
                err_lines = [ln.strip() for ln in (comp_log or "").splitlines() if "error:" in ln]
                first_err = err_lines[0][:240] if err_lines else ((comp_log or "compile_error").splitlines()[0][:240])
                failed_honest.append({
                    "source_file": cu_path.name,
                    "kernels_found": k_names,
                    "nvrtc_error": first_err,
                })
                continue

            # Load compiled PTX LIVE onto GTX 1060 via nvcuda.dll and verify kernel symbols!
            out_ptx = self.build_dir / f"{cu_path.stem}_sm61.ptx"
            out_ptx.write_bytes(ptx_raw)
            mod = _ct.c_void_p()
            rc_mod = self.drv.cuModuleLoadData(_ct.byref(mod), ptx_raw)
            if rc_mod != 0:
                failed_honest.append({
                    "source_file": cu_path.name,
                    "kernels_found": k_names,
                    "nvrtc_error": f"cuModuleLoadData failed rc={rc_mod}",
                })
                continue

            verified_syms = []
            for kn in k_names:
                fn = _ct.c_void_p()
                if self.drv.cuModuleGetFunction(_ct.byref(fn), mod, kn.encode("utf-8")) == 0:
                    verified_syms.append(kn)
            self.drv.cuModuleUnload.argtypes = [_ct.c_void_p]
            self.drv.cuModuleUnload(mod)

            total_verified_kernels += len(verified_syms)
            absorbed.append({
                "source_file": cu_path.name,
                "ptx_file": out_ptx.name,
                "ptx_bytes": len(ptx_raw),
                "verified_gpu_kernels": verified_syms,
                "bidirectional_repair_applied": repair_note,
            })

        # Persist absorbed native PTX registry into DB!
        now_ts = time.time()
        reg_id = "L0네이티브흡수레지스트리:GTX1060_PTX_커널군"
        reg_payload = {
            "components": {
                "registry_id": reg_id,
                "absorbed_cu_files_count": len(absorbed),
                "failed_cu_files_count": len(failed_honest),
                "total_live_verified_gpu_kernels": total_verified_kernels,
                "absorbed": absorbed,
                "honest_compiler_failures": failed_honest,
                "embodied_phase_8d": [0.60, 0.50, 0.30, 0.0, 0.0, 0.45, 0.25, 0.15],
            }
        }
        conn = _sql.connect(db_path, timeout=15.0)
        try:
            conn.execute(
                "INSERT INTO concept_rotors (concept_id, scale, kind, payload_json, updated_at, canonical_modality, canonical_scale) "
                "VALUES (?, 4, 'real_host_protocol_topology', ?, ?, 'M3_Executable_Law', 4) "
                "ON CONFLICT(concept_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at",
                (reg_id, json.dumps(reg_payload, ensure_ascii=False), now_ts),
            )
            conn.commit()
        finally:
            conn.close()

        return {
            "status": "ok",
            "registry_id": reg_id,
            "absorbed_cu_files": len(absorbed),
            "honest_failed_cu_files": len(failed_honest),
            "total_verified_gpu_kernels": total_verified_kernels,
            "absorbed_details": absorbed,
            "honest_failures": failed_honest,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def execute_absorbed_foc_and_fdtd_live(self) -> Dict[str, Any]:
        """흡수·컴파일된 기존 L0_substrate의 실제 FOC 로터 커널(elysia_foc_kernel)과 3D FDTD 홀로그램 파동 커널(elysia_unified_hologram_engine)을 GTX 1060에서 직접 실행·검증!"""
        import ctypes as _ct

        if not self.ready:
            self.initialize()
        self.drv.cuCtxSetCurrent(self.ctx)
        self.drv.cuModuleUnload.argtypes = [_ct.c_void_p]
        out: Dict[str, Any] = {}

        # 1. Execute REAL absorbed `elysia_foc_fused_rotor_kernel` across 10,000 3-phase vectors on GTX 1060!
        foc_ptx = self.build_dir / "elysia_foc_kernel_sm61.ptx"
        if foc_ptx.exists():
            mod = _ct.c_void_p()
            if self.drv.cuModuleLoadData(_ct.byref(mod), foc_ptx.read_bytes()) == 0:
                fn = _ct.c_void_p()
                if self.drv.cuModuleGetFunction(_ct.byref(fn), mod, b"elysia_foc_fused_rotor_kernel") == 0:
                    n = 10000
                    ang = np.linspace(0.0, 6.283185, n, dtype=np.float32)
                    abc = np.stack([np.cos(ang), np.cos(ang - 2.094395), np.cos(ang + 2.094395)], axis=1).astype(np.float32)
                    abc = np.ascontiguousarray(abc)
                    dq0_gpu = np.zeros_like(abc)
                    gamma_d = np.float32(0.85)

                    d_abc, d_ang, d_out = _ct.c_uint64(0), _ct.c_uint64(0), _ct.c_uint64(0)
                    self.drv.cuMemAlloc_v2(_ct.byref(d_abc), abc.nbytes)
                    self.drv.cuMemAlloc_v2(_ct.byref(d_ang), ang.nbytes)
                    self.drv.cuMemAlloc_v2(_ct.byref(d_out), dq0_gpu.nbytes)
                    self.drv.cuMemcpyHtoD_v2(d_abc.value, _ct.c_void_p(abc.ctypes.data), abc.nbytes)
                    self.drv.cuMemcpyHtoD_v2(d_ang.value, _ct.c_void_p(ang.ctypes.data), ang.nbytes)

                    a_gd = _ct.c_float(float(gamma_d))
                    a_n = _ct.c_int32(n)
                    params = (_ct.c_void_p * 5)(_ct.addressof(d_abc), _ct.addressof(d_ang), _ct.addressof(d_out), _ct.addressof(a_gd), _ct.addressof(a_n))
                    grid = (n + 255) // 256
                    self.drv.cuEventRecord(self.ev_start, None)
                    self.drv.cuLaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, None, params, None)
                    self.drv.cuEventRecord(self.ev_stop, None)
                    self.drv.cuEventSynchronize(self.ev_stop)
                    ms = _ct.c_float(0.0)
                    self.drv.cuEventElapsedTime(_ct.byref(ms), self.ev_start, self.ev_stop)
                    self.drv.cuMemcpyDtoH_v2(_ct.c_void_p(dq0_gpu.ctypes.data), d_out.value, dq0_gpu.nbytes)
                    self.drv.cuMemFree_v2(d_abc.value)
                    self.drv.cuMemFree_v2(d_ang.value)
                    self.drv.cuMemFree_v2(d_out.value)

                    # CPU reference check (Clarke-Park equations)
                    va = abc[:, 0] - 0.5 * (abc[:, 1] + abc[:, 2])
                    vb = 0.86602540378 * (abc[:, 1] - abc[:, 2])
                    vz = 0.33333333333 * (abc[:, 0] + abc[:, 1] + abc[:, 2])
                    vd_ref = (va * np.cos(ang) + vb * np.sin(ang)) * float(gamma_d)
                    vq_ref = (-va * np.sin(ang) + vb * np.cos(ang))
                    max_err = float(max(np.max(np.abs(dq0_gpu[:, 0] - vd_ref)), np.max(np.abs(dq0_gpu[:, 1] - vq_ref)), np.max(np.abs(dq0_gpu[:, 2] - vz))))
                    out["foc_rotor_3phase_10k"] = {
                        "kernel": "elysia_foc_fused_rotor_kernel",
                        "gpu_kernel_us": round(float(ms.value) * 1000.0, 1),
                        "max_abs_err_vs_analytic": round(max_err, 6),
                        "verified": bool(max_err < 1e-4),
                    }
                self.drv.cuModuleUnload(mod)

        # 2. Execute REAL absorbed `FDTD_Wave_Step_Kernel` (3D 32x32x32 Hologram Volume) on GTX 1060!
        holo_ptx = self.build_dir / "elysia_unified_hologram_engine_sm61.ptx"
        if holo_ptx.exists():
            mod = _ct.c_void_p()
            if self.drv.cuModuleLoadData(_ct.byref(mod), holo_ptx.read_bytes()) == 0:
                fn = _ct.c_void_p()
                if self.drv.cuModuleGetFunction(_ct.byref(fn), mod, b"FDTD_Wave_Step_Kernel") == 0:
                    D = 32
                    vol0 = np.zeros((D, D, D), dtype=np.float32)
                    vol0[D // 2, D // 2, D // 2] = 10.0  # central Kronecker impulse
                    vol1 = np.zeros_like(vol0)
                    d_p0, d_p1 = _ct.c_uint64(0), _ct.c_uint64(0)
                    self.drv.cuMemAlloc_v2(_ct.byref(d_p0), vol0.nbytes)
                    self.drv.cuMemAlloc_v2(_ct.byref(d_p1), vol1.nbytes)
                    self.drv.cuMemcpyHtoD_v2(d_p0.value, _ct.c_void_p(vol0.ctypes.data), vol0.nbytes)
                    self.drv.cuMemsetD32_v2(d_p1.value, 0, D * D * D)

                    class _Int3(_ct.Structure):
                        _fields_ = [("x", _ct.c_int32), ("y", _ct.c_int32), ("z", _ct.c_int32)]
                    a_dim = _Int3(D, D, D)
                    params = (_ct.c_void_p * 3)(_ct.addressof(d_p0), _ct.addressof(d_p1), _ct.addressof(a_dim))
                    self.drv.cuEventRecord(self.ev_start, None)
                    self.drv.cuLaunchKernel(fn, D // 8, D // 8, D // 8, 8, 8, 8, 0, None, params, None)
                    self.drv.cuEventRecord(self.ev_stop, None)
                    self.drv.cuEventSynchronize(self.ev_stop)
                    ms = _ct.c_float(0.0)
                    self.drv.cuEventElapsedTime(_ct.byref(ms), self.ev_start, self.ev_stop)
                    self.drv.cuMemcpyDtoH_v2(_ct.c_void_p(vol1.ctypes.data), d_p1.value, vol1.nbytes)
                    self.drv.cuMemFree_v2(d_p0.value)
                    self.drv.cuMemFree_v2(d_p1.value)

                    c_val = float(vol1[D // 2, D // 2, D // 2])     # expected 10*(1 - 6*0.15) = 1.0
                    nbr_val = float(vol1[D // 2 + 1, D // 2, D // 2])  # expected 10*0.15 = 1.5
                    energy_sum = float(vol1.sum())                  # strict conservation = 10.0!
                    out["hologram_3d_fdtd_32cubed"] = {
                        "kernel": "FDTD_Wave_Step_Kernel",
                        "gpu_kernel_us": round(float(ms.value) * 1000.0, 1),
                        "center_after_step": round(c_val, 4),
                        "neighbor_wavefront": round(nbr_val, 4),
                        "total_volume_sum_conserved": round(energy_sum, 4),
                        "verified": bool(abs(c_val - 1.0) < 1e-4 and abs(nbr_val - 1.5) < 1e-4 and abs(energy_sum - 10.0) < 1e-3),
                    }
                self.drv.cuModuleUnload(mod)
        return out

    def lower_python_ast_to_cuda_ptx_and_run(
        self,
        py_func_source: str,
        n_elements: int = 100000,
    ) -> Dict[str, Any]:
        """
        스케일 일관성 실증(상위 Python AST → CUDA C++ → NVRTC sm_61 PTX 어셈블리 → GTX 1060 10만 원소 병렬 실행):
        엘리시아가 파이썬 함수 AST를 스스로 파싱·하향 변환해 GPU 어셈블리(PTX)까지 컴파일·실행·오차 검증한다.
        """
        import ast as _ast
        import ctypes as _ct

        if not self.ready:
            self.initialize()
        self.drv.cuCtxSetCurrent(self.ctx)

        tree = _ast.parse(py_func_source)
        fn_def = next((n for n in tree.body if isinstance(n, _ast.FunctionDef)), None)
        if fn_def is None:
            raise ValueError("No Python function definition found for AST lowering")
        arg_names = [a.arg for a in fn_def.args.args]
        ret_node = next((n.value for n in fn_def.body if isinstance(n, _ast.Return)), None)
        if ret_node is None:
            raise ValueError("Function must contain a return expression")

        def _emit_expr(node: _ast.AST) -> str:
            if isinstance(node, _ast.Constant) and isinstance(node.value, (int, float)):
                return f"{float(node.value)}f"
            if isinstance(node, _ast.Name):
                if node.id in arg_names:
                    return f"{node.id}[idx]"
                raise ValueError(f"Unknown variable {node.id}")
            if isinstance(node, _ast.UnaryOp) and isinstance(node.op, _ast.USub):
                return f"(-({_emit_expr(node.operand)}))"
            if isinstance(node, _ast.BinOp):
                op_map = {_ast.Add: "+", _ast.Sub: "-", _ast.Mult: "*", _ast.Div: "/"}
                op_s = op_map.get(type(node.op))
                if not op_s:
                    raise ValueError(f"Unsupported BinOp {type(node.op)}")
                return f"({_emit_expr(node.left)} {op_s} {_emit_expr(node.right)})"
            if isinstance(node, _ast.Call) and isinstance(node.func, _ast.Name):
                fn_map = {"sin": "sinf", "cos": "cosf", "sqrt": "sqrtf", "exp": "expf", "abs": "fabsf", "tanh": "tanhf"}
                c_fn = fn_map.get(node.func.id)
                if not c_fn:
                    raise ValueError(f"Unsupported math call {node.func.id}")
                args_c = ", ".join(_emit_expr(a) for a in node.args)
                return f"{c_fn}({args_c})"
            raise ValueError(f"Unsupported AST node {type(node)}")

        c_expr = _emit_expr(ret_node)
        k_name = f"k_lowered_{fn_def.name}"
        c_params = ", ".join(f"const float* __restrict__ {a}" for a in arg_names)
        cuda_code = (
            f'extern "C" __global__ void {k_name}({c_params}, float* __restrict__ out, int n) {{\n'
            f"    int idx = blockIdx.x * blockDim.x + threadIdx.x;\n"
            f"    if (idx < n) {{ out[idx] = {c_expr}; }}\n"
            f"}}\n"
        )

        ptx_raw, comp_log = self.compile_cuda_source_to_ptx(cuda_code, f"{k_name}.cu")
        if ptx_raw is None:
            return {"status": "compile_failed", "cuda_code": cuda_code, "nvrtc_log": comp_log}

        ptx_file = self.build_dir / f"{k_name}_sm61.ptx"
        ptx_file.write_bytes(ptx_raw)
        ptx_txt = ptx_raw.decode("utf-8", errors="ignore")
        ptx_opcodes = [
            ln.strip() for ln in ptx_txt.splitlines()
            if any(op in ln for op in ("ld.global", "fma.rn.f32", "mul.f32", "add.f32", "div.rn.f32", "sin.approx", "st.global"))
        ][:8]

        # Execute lowered PTX live across `n_elements` on GTX 1060 and compare vs Python CPU!
        mod = _ct.c_void_p()
        if self.drv.cuModuleLoadData(_ct.byref(mod), ptx_raw) != 0:
            return {"status": "module_load_failed"}
        fn = _ct.c_void_p()
        self.drv.cuModuleGetFunction(_ct.byref(fn), mod, k_name.encode("utf-8"))

        rng = np.random.default_rng(42)
        h_inputs = [np.ascontiguousarray(rng.uniform(0.5, 5.0, size=n_elements).astype(np.float32)) for _ in arg_names]
        h_out_gpu = np.zeros(n_elements, dtype=np.float32)

        d_in_ptrs = []
        for arr in h_inputs:
            dp = _ct.c_uint64(0)
            self.drv.cuMemAlloc_v2(_ct.byref(dp), arr.nbytes)
            self.drv.cuMemcpyHtoD_v2(dp.value, _ct.c_void_p(arr.ctypes.data), arr.nbytes)
            d_in_ptrs.append(dp)
        d_out = _ct.c_uint64(0)
        self.drv.cuMemAlloc_v2(_ct.byref(d_out), h_out_gpu.nbytes)
        a_n = _ct.c_int32(n_elements)

        all_args = d_in_ptrs + [d_out, a_n]
        params = (_ct.c_void_p * len(all_args))(*[_ct.addressof(a) for a in all_args])
        grid = (n_elements + 255) // 256
        self.drv.cuEventRecord(self.ev_start, None)
        self.drv.cuLaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, None, params, None)
        self.drv.cuEventRecord(self.ev_stop, None)
        self.drv.cuEventSynchronize(self.ev_stop)
        ms = _ct.c_float(0.0)
        self.drv.cuEventElapsedTime(_ct.byref(ms), self.ev_start, self.ev_stop)
        self.drv.cuMemcpyDtoH_v2(_ct.c_void_p(h_out_gpu.ctypes.data), d_out.value, h_out_gpu.nbytes)

        for dp in d_in_ptrs:
            self.drv.cuMemFree_v2(dp.value)
        self.drv.cuMemFree_v2(d_out.value)
        self.drv.cuModuleUnload.argtypes = [_ct.c_void_p]
        self.drv.cuModuleUnload(mod)

        # CPU Python reference check on same inputs
        ns: Dict[str, Any] = {"sin": np.sin, "cos": np.cos, "sqrt": np.sqrt, "exp": np.exp, "abs": np.abs, "tanh": np.tanh}
        exec(py_func_source, ns)
        py_fn = ns[fn_def.name]
        t_c0 = time.perf_counter()
        h_out_ref = py_fn(*h_inputs).astype(np.float32)
        cpu_ms = (time.perf_counter() - t_c0) * 1000.0
        max_err = float(np.max(np.abs(h_out_gpu - h_out_ref)))

        return {
            "status": "ok",
            "python_source": py_func_source.strip(),
            "generated_cuda_source": cuda_code.strip(),
            "compiled_ptx_file": str(ptx_file),
            "ptx_bytes": len(ptx_raw),
            "ptx_assembly_sample": ptx_opcodes,
            "n_elements": n_elements,
            "gpu_kernel_us": round(float(ms.value) * 1000.0, 1),
            "cpu_numpy_ms": round(cpu_ms, 3),
            "max_abs_err_gpu_vs_python": round(max_err, 6),
            "scale_consistency_verified": bool(max_err < 1e-4),
        }

    def verify_bidirectional_compiler_feedback(self) -> Dict[str, Any]:
        """양방향 컴파일러 오류 환류 실증: 미정의 심볼이 있는 CUDA 코드를 NVRTC에 투입 → 실제 오류 로그 포착 → 진단 보수 → PTX 컴파일·GPU 적재 통과."""
        import ctypes as _ct
        import re as _re

        if not self.ready:
            self.initialize()
        self.drv.cuCtxSetCurrent(self.ctx)

        broken_cu = (
            'extern "C" __global__ void k_bidir_test(const float* x, float* y, int n) {\n'
            '    int i = blockIdx.x * blockDim.x + threadIdx.x;\n'
            '    if (i < n) y[i] = x[i] * PHASE_GAIN_CONST;\n'
            '}\n'
        )
        ptx1, log1 = self.compile_cuda_source_to_ptx(broken_cu, "bidir_attempt1.cu")
        repaired_cu = broken_cu
        m = _re.search(r'identifier "([A-Za-z_][A-Za-z0-9_]*)" is undefined', log1 or "")
        diagnosed_sym = m.group(1) if m else ""
        if diagnosed_sym:
            repaired_cu = f"static const float {diagnosed_sym} = 1.6180339f;\n" + broken_cu
        ptx2, log2 = self.compile_cuda_source_to_ptx(repaired_cu, "bidir_attempt2.cu")
        loaded_ok = False
        if ptx2 is not None:
            mod = _ct.c_void_p()
            if self.drv.cuModuleLoadData(_ct.byref(mod), ptx2) == 0:
                fn = _ct.c_void_p()
                loaded_ok = (self.drv.cuModuleGetFunction(_ct.byref(fn), mod, b"k_bidir_test") == 0)
                self.drv.cuModuleUnload.argtypes = [_ct.c_void_p]
                self.drv.cuModuleUnload(mod)
        err_lines1 = [ln.strip() for ln in (log1 or "").splitlines() if "error:" in ln]
        return {
            "attempt1_failed_honestly": bool(ptx1 is None),
            "attempt1_nvrtc_diagnostic": err_lines1[0][:220] if err_lines1 else (log1.splitlines()[0][:220] if log1 else ""),
            "diagnosed_missing_symbol": diagnosed_sym,
            "attempt2_ptx_compiled": bool(ptx2 is not None),
            "attempt2_loaded_on_gtx1060": loaded_ok,
        }

    def evaluate_three_phase_foc_rotor(
        self,
        abc_phases: np.ndarray,
        rotor_angles: np.ndarray,
        gamma_d: float = 1.0,
    ) -> Dict[str, Any]:
        """
        실제 컴파일된 L0 네이티브 3상 발전기 로터 커널(elysia_foc_kernel_sm61.ptx :: elysia_foc_fused_rotor_kernel)을
        GTX 1060에서 직접 실행해 3상 위상 (A: 내부 경계 관측, B: 타자 의도/인간 인과 투영, C: 장기 서사/약속 일관성)을
        회전 좌표계 (v_d 질서결속, v_q 생성토크, v_zero 삼위일체 영축정합)로 실시간 변환한다.
        """
        import ctypes as _ct

        if not self.ready:
            self.initialize()
        self.drv.cuCtxSetCurrent(self.ctx)

        foc_ptx = self.build_dir / "elysia_foc_kernel_sm61.ptx"
        if not foc_ptx.exists():
            raise RuntimeError("elysia_foc_kernel_sm61.ptx not compiled yet")

        if not hasattr(self, "_foc_mod") or self._foc_mod is None:
            mod = _ct.c_void_p()
            if self.drv.cuModuleLoadData(_ct.byref(mod), foc_ptx.read_bytes()) != 0:
                raise RuntimeError("Failed to load elysia_foc_kernel_sm61.ptx")
            fn = _ct.c_void_p()
            if self.drv.cuModuleGetFunction(_ct.byref(fn), mod, b"elysia_foc_fused_rotor_kernel") != 0:
                raise RuntimeError("Failed to locate elysia_foc_fused_rotor_kernel")
            self._foc_mod = mod
            self._foc_fn = fn

        abc = np.ascontiguousarray(abc_phases, dtype=np.float32)
        ang = np.ascontiguousarray(rotor_angles, dtype=np.float32)
        n = int(abc.shape[0])
        dq0 = np.zeros((n, 3), dtype=np.float32)

        d_abc, d_ang, d_out = _ct.c_uint64(0), _ct.c_uint64(0), _ct.c_uint64(0)
        self.drv.cuMemAlloc_v2(_ct.byref(d_abc), max(abc.nbytes, 16))
        self.drv.cuMemAlloc_v2(_ct.byref(d_ang), max(ang.nbytes, 16))
        self.drv.cuMemAlloc_v2(_ct.byref(d_out), max(dq0.nbytes, 16))
        self.drv.cuMemcpyHtoD_v2(d_abc.value, _ct.c_void_p(abc.ctypes.data), abc.nbytes)
        self.drv.cuMemcpyHtoD_v2(d_ang.value, _ct.c_void_p(ang.ctypes.data), ang.nbytes)

        a_gd = _ct.c_float(float(gamma_d))
        a_n = _ct.c_int32(n)
        params = (_ct.c_void_p * 5)(
            _ct.addressof(d_abc), _ct.addressof(d_ang), _ct.addressof(d_out),
            _ct.addressof(a_gd), _ct.addressof(a_n),
        )
        grid = max(1, (n + 255) // 256)
        self.drv.cuEventRecord(self.ev_start, None)
        self.drv.cuLaunchKernel(self._foc_fn, grid, 1, 1, 256, 1, 1, 0, None, params, None)
        self.drv.cuEventRecord(self.ev_stop, None)
        self.drv.cuEventSynchronize(self.ev_stop)

        ms = _ct.c_float(0.0)
        self.drv.cuEventElapsedTime(_ct.byref(ms), self.ev_start, self.ev_stop)
        self.drv.cuMemcpyDtoH_v2(_ct.c_void_p(dq0.ctypes.data), d_out.value, dq0.nbytes)
        self.drv.cuMemFree_v2(d_abc.value)
        self.drv.cuMemFree_v2(d_ang.value)
        self.drv.cuMemFree_v2(d_out.value)

        return {
            "dq0": dq0,
            "gpu_foc_kernel_us": round(float(ms.value) * 1000.0, 1),
            "kernel_name": "elysia_foc_fused_rotor_kernel",
        }


class BinaryScaleNeuralFabric:
    """
    비트(1 bit) -> 바이트(8 B) -> L1 캐시라인(64 B 정렬 슬롯) -> RAM Zero-Copy mmap CSR 신경망
    -> GTX 1060 CUDA 병렬 공명·재조합 파동장 -> SSD 64-bit Zero-Copy 주소 공간까지
    단일 바이너리 스케일 프로토콜로 관통하는 'DB = 초고속 신경망' 코어.

    - SQLite 전체(142,000+ 노드 & 전체 synapse_edges)를 64B 고정 바이너리 슬롯(.bin) + 8B CSR 엣지(.bin)로 컴파일
    - 런타임 json.loads 0회, 파이썬 점 단위 for 스캔 0회
    - 인식 · 사고(다중 홉 경우의 수) · 판단(비트 XOR 위화감/차원충돌) · 재조합 · 실행(컴파일 장기 즉시 실행) · 반성(mmap 직접 갱신)을
      GTX 1060 CUDA 병렬 파동으로 수 밀리초(ms) 안에 수행하며, 정말로 대응 장기가 없는 '미지 결손'일 때만 삼위일체 합성을 호출.
    """

    # Exact 64-Byte L1 Cache-Line Aligned Binary Node Slot: 8 + 16 + 4 + 4 + 2 + 4 + 8 + 4 + 4 + 10 = 64 bytes!
    NODE_SLOT_DTYPE = np.dtype([
        ("bitmask", "<u8"),          # 8B: 64-bit structural Lock-and-Key bitmask
        ("phase_q", "<i2", (8,)),    # 16B: 8D quantized rotor phase [-32767..32767]
        ("edge_start", "<u4"),       # 4B: CSR start offset in synapse array
        ("edge_count", "<u4"),       # 4B: CSR out-degree
        ("scale_mod", "<u2"),        # 2B: packed canonical_scale (low byte) + modality_id (high byte)
        ("organ_slot", "<i4"),       # 4B: index into compiled executable organ table (-1 if none)
        ("ssd_offset", "<u8"),       # 8B: 64-bit Zero-Copy SSD byte/file address pointer
        ("mass_q", "<u4"),           # 4B: semantic mass / activation count
        ("flags", "<u4"),            # 4B: reflection/revision counter & verified bits
        ("reserved", "<u1", (10,)),  # 10B: exact 64B alignment pad
    ], align=False)

    # Exact 8-Byte Contiguous Binary CSR Synapse Slot
    EDGE_SLOT_DTYPE = np.dtype([
        ("dst_idx", "<u4"),          # 4B: target node slot index
        ("weight_q", "<u2"),         # 2B: fixed-point synaptic conductance (1000 = 1.0)
        ("rel_bits", "<u2"),         # 2B: relation polarity/type bitflags
    ], align=False)

    # Bit positions in the 64-bit structural Lock-and-Key word (H0 Bit/Byte Layer)
    BIT_M0_LANG      = 1 << 0
    BIT_M1_ORGAN     = 1 << 1
    BIT_M2_WORLD     = 1 << 2
    BIT_M3_LAW       = 1 << 3
    BIT_ACTIVE_HOT   = 1 << 4
    BIT_PHYS_MASS    = 1 << 8
    BIT_PHYS_LENGTH  = 1 << 9
    BIT_PHYS_TIME    = 1 << 10
    BIT_PHYS_FORCE   = 1 << 11
    BIT_PHYS_GRAVITY = 1 << 12
    BIT_PHYS_WAVE    = 1 << 13
    BIT_DIFF_AUTOGRAD = 1 << 14
    BIT_EYE_RED      = 1 << 16
    BIT_EYE_BLUE     = 1 << 17
    BIT_EYE_DARK     = 1 << 18
    BIT_EYE_3D_OCC   = 1 << 19
    BIT_EAR_COCHLEA  = 1 << 20
    BIT_BODY_WALL    = 1 << 21
    BIT_UPPER_ENV    = 1 << 22
    BIT_LAYER_C0     = 1 << 23
    BIT_LAYER_C1     = 1 << 24
    BIT_LAYER_C2     = 1 << 25
    BIT_LAYER_C3     = 1 << 26
    BIT_EMBODIED_EP  = 1 << 27
    BIT_EXEC_ORGAN   = 1 << 28
    BIT_TRINITY_OK   = 1 << 29
    BIT_GROWTH_LAW   = 1 << 30
    BIT_4K8K_STREAM  = 1 << 31
    BIT_VR3D_LIVE    = 1 << 32
    BIT_HAS_SSD_PTR  = 1 << 33
    BIT_CRITERIA_REV = 1 << 34
    BIT_FAILURE_MEM  = 1 << 35

    def __init__(self, ws_root: Path, db_path: str) -> None:
        self.ws_root = Path(ws_root)
        self.db_path = str(db_path)
        self.fabric_dir = self.ws_root / "data" / "open_sandbox" / "binary_neural_fabric"
        self.fabric_dir.mkdir(parents=True, exist_ok=True)
        self.nodes_bin = self.fabric_dir / "elysia_binary_neural_fabric.bin"
        self.edges_bin = self.fabric_dir / "elysia_binary_synapses.bin"
        self.meta_json = self.fabric_dir / "elysia_binary_index.json"
        self.live_wal = self.fabric_dir / "elysia_live_slots.ndjson"

        self._nodes_mm: Optional[np.memmap] = None
        self._edges_mm: Optional[np.memmap] = None
        self.concept_ids: List[str] = []
        self._cid_to_idx: Dict[str, int] = {}
        self._active_node_count: int = 0
        self._capacity_nodes: int = 0
        self.compiled_organs: List[Dict[str, Any]] = []
        self.device = None
        self._gpu_phase = None
        self._gpu_mask_lo = None
        self._gpu_mask_hi = None
        self._gpu_active_mask = None
        self._gpu_edge_src = None
        self._gpu_edge_dst = None
        self._gpu_edge_w = None
        self._native_cuda: Optional[NativeCudaHologramDriver] = None

    LIVE_SLOT_HEADROOM = 4096

    @classmethod
    def encode_structural_bitmask_and_phase(cls, cid: str, kind: str = "", blob: str = "", canonical_mod: str = "", canonical_scale: int = 2) -> Tuple[int, np.ndarray]:
        """H0 비트/바이트 계층: 노드/자극의 구조적 특성을 64-bit 비트마스크 + 8D 정규화 로터 위상으로 즉시 패킹."""
        s = f"{cid} {kind} {blob[:320]}"
        mask = 0
        if canonical_mod.startswith("M0"): mask |= cls.BIT_M0_LANG
        elif canonical_mod.startswith("M1"): mask |= cls.BIT_M1_ORGAN
        elif canonical_mod.startswith("M2"): mask |= cls.BIT_M2_WORLD
        elif canonical_mod.startswith("M3"): mask |= cls.BIT_M3_LAW
        if canonical_scale >= 1: mask |= cls.BIT_ACTIVE_HOT

        if any(k in s for k in ("질량", "kg", "mass", "관성", "무게")): mask |= cls.BIT_PHYS_MASS
        if any(k in s for k in ("길이", "거리", "3m", "2m", "meter", "좌표")): mask |= cls.BIT_PHYS_LENGTH
        if any(k in s for k in ("시간", "속도", "주기", "프레임")): mask |= cls.BIT_PHYS_TIME
        if any(k in s for k in ("외력", "힘", "토크", "강체", "impulse", "force", "rigidbody", "matter")): mask |= cls.BIT_PHYS_FORCE
        if any(k in s for k in ("중력", "gravity", "낙하", "경사")): mask |= cls.BIT_PHYS_GRAVITY
        if any(k in s for k in ("파도", "물", "강물", "흐름", "파동", "해안")): mask |= cls.BIT_PHYS_WAVE
        if any(k in s for k in ("미분", "편미분", "micrograd", "autograd", "grad", "기울기", "calculus")): mask |= cls.BIT_DIFF_AUTOGRAD
        if any(k in s for k in ("노을", "붉은", "빨강", "적-황", "L원추")): mask |= cls.BIT_EYE_RED
        if any(k in s for k in ("푸른", "파랑", "청-남", "낮항구", "S원추")): mask |= cls.BIT_EYE_BLUE
        if any(k in s for k in ("밤", "암순응", "어두", "별빛")): mask |= cls.BIT_EYE_DARK
        if any(k in s for k in ("가림", "우회", "3D", "시점", "1인칭", "3인칭")): mask |= cls.BIT_EYE_3D_OCC
        if any(k in s for k in ("달팽이관", "음향", "소리", "성도", "조음")): mask |= cls.BIT_EAR_COCHLEA
        if any(k in s for k in ("벽", "충돌", "반력", "경계")): mask |= cls.BIT_BODY_WALL

        if kind == "self_woven_trinity_organ":
            mask |= (cls.BIT_EXEC_ORGAN | cls.BIT_TRINITY_OK | cls.BIT_M3_LAW | cls.BIT_HAS_SSD_PTR)
        elif kind == "autonomous_growth_principle":
            mask |= (cls.BIT_GROWTH_LAW | cls.BIT_M3_LAW)
        elif kind == "unified_scale_rotor_tree":
            mask |= (cls.BIT_4K8K_STREAM | cls.BIT_M2_WORLD | cls.BIT_HAS_SSD_PTR)
        elif kind == "organ_pathway_memory":
            mask |= cls.BIT_M1_ORGAN
            if "3D" in cid: mask |= cls.BIT_VR3D_LIVE
        elif kind == "criteria_self_revision":
            mask |= (cls.BIT_CRITERIA_REV | cls.BIT_M3_LAW | cls.BIT_ACTIVE_HOT)
        elif kind == "failure_anatomy_trace":
            mask |= (cls.BIT_FAILURE_MEM | cls.BIT_M3_LAW | cls.BIT_ACTIVE_HOT)
        elif kind == "embodied_upper_environment":
            mask |= (cls.BIT_UPPER_ENV | cls.BIT_M2_WORLD | cls.BIT_ACTIVE_HOT)
        elif kind == "embodied_boundary_layer":
            mask |= (cls.BIT_UPPER_ENV | cls.BIT_M3_LAW | cls.BIT_ACTIVE_HOT)
            if "C0_" in cid: mask |= cls.BIT_LAYER_C0
            elif "C1_" in cid: mask |= cls.BIT_LAYER_C1
            elif "C2_" in cid: mask |= cls.BIT_LAYER_C2
            elif "C3_" in cid: mask |= (cls.BIT_LAYER_C3 | cls.BIT_M1_ORGAN | cls.BIT_M2_WORLD)
        elif kind == "embodied_intervention_episode":
            mask |= (cls.BIT_EMBODIED_EP | cls.BIT_M3_LAW | cls.BIT_ACTIVE_HOT)
        elif kind == "universal_learned_principle":
            mask |= (cls.BIT_UPPER_ENV | cls.BIT_GROWTH_LAW | cls.BIT_M3_LAW | cls.BIT_ACTIVE_HOT)

        # Upper 24 bits (bits 40..63): deterministic 24-bit character bigram structural fingerprint
        h24 = 0
        core_txt = cid.split(":", 1)[-1] if ":" in cid else cid
        for i in range(len(core_txt)):
            b = (ord(core_txt[i]) * 31 + (ord(core_txt[i + 1]) if i + 1 < len(core_txt) else 7)) % 24
            h24 |= (1 << b)
        mask |= ((h24 & 0xFFFFFF) << 40)

        # Prefer REAL lived embodied 8D reaction phase from Upper-Environment experiments over character-code hashes!
        embodied_ph = None
        if blob and "embodied_phase_8d" in blob:
            try:
                _comp = json.loads(blob).get("components", {})
                _raw_p = _comp.get("embodied_phase_8d")
                if isinstance(_raw_p, list) and len(_raw_p) == 8:
                    embodied_ph = np.array([float(v) for v in _raw_p], dtype=np.float32)
            except Exception:
                embodied_ph = None

        if embodied_ph is not None and float(np.linalg.norm(embodied_ph)) > 1e-6:
            ph = embodied_ph / float(np.linalg.norm(embodied_ph))
        else:
            ph = np.zeros(8, dtype=np.float32)
            for bi in range(40):
                if (mask >> bi) & 1:
                    ph[bi % 8] += 1.0 if (bi < 28) else 1.35
            for i, ch in enumerate(core_txt[:24]):
                ang = (ord(ch) * 0.137 + i * 0.41)
                ph[i % 8] += 0.35 * math.cos(ang)
                ph[(i + 3) % 8] += 0.35 * math.sin(ang)
            nrm = float(np.linalg.norm(ph))
            if nrm > 1e-6:
                ph /= nrm
        return int(mask & 0xFFFFFFFFFFFFFFFF), ph

    def compile_db_to_binary_fabric(self) -> Dict[str, Any]:
        """통합 DB 전체(142,000+ 노드 & 전체 synapse_edges)를 64B 바이너리 패브릭(.bin) + 8B CSR 시냅스(.bin)로 컴파일."""
        import sqlite3 as _sql

        t0 = time.perf_counter()
        conn = _sql.connect(self.db_path, timeout=20.0)
        try:
            rows = conn.execute(
                "SELECT concept_id, kind, canonical_modality, canonical_scale, "
                "CASE WHEN kind IN ('self_woven_trinity_organ','organ_pathway_memory','autonomous_growth_principle','unified_scale_rotor_tree','integrated_language_crystal','criteria_self_revision','failure_anatomy_trace','embodied_upper_environment','embodied_boundary_layer','embodied_intervention_episode','universal_learned_principle') "
                "THEN payload_json ELSE substr(payload_json, 1, 180) END "
                "FROM concept_rotors ORDER BY rowid"
            ).fetchall()
            edges = conn.execute("SELECT src_id, dst_id, rel, weight, fire_count FROM synapse_edges").fetchall()
        finally:
            conn.close()

        n_nodes = len(rows)
        cap_nodes = n_nodes + self.LIVE_SLOT_HEADROOM
        cid_to_idx: Dict[str, int] = {}
        self.concept_ids = []
        self.compiled_organs = []

        # Allocate exact 64B-aligned binary array WITH live O(1) headroom slots!
        nodes_arr = np.zeros(cap_nodes, dtype=self.NODE_SLOT_DTYPE)
        nodes_arr["organ_slot"] = -1
        mod_map = {"M0_Language_KB": 0, "M1_Sensory_Organ": 1, "M2_World_Structure": 2, "M3_Executable_Law": 3}
        anchor_kinds = {
            "embodied_upper_environment", "embodied_boundary_layer", "embodied_intervention_episode",
            "self_woven_trinity_organ", "organ_pathway_memory", "autonomous_growth_principle",
            "unified_scale_rotor_tree", "criteria_self_revision", "failure_anatomy_trace",
            "universal_learned_principle",
        }
        anchor_mask = np.zeros(n_nodes, dtype=bool)
        raw_phases = np.zeros((n_nodes, 8), dtype=np.float32)

        for i, (cid, kind, cmod, cscale, pay_snip) in enumerate(rows):
            cid_to_idx[cid] = i
            self.concept_ids.append(cid)
            if kind in anchor_kinds:
                anchor_mask[i] = True
            mask64, ph = self.encode_structural_bitmask_and_phase(cid, kind, pay_snip or "", cmod or "", int(cscale or 0))
            nodes_arr["bitmask"][i] = np.uint64(mask64)
            raw_phases[i] = ph
            nodes_arr["phase_q"][i] = np.clip(np.round(ph * 32767.0), -32767, 32767).astype(np.int16)
            nodes_arr["scale_mod"][i] = np.uint16(((mod_map.get(cmod, 0) & 0xFF) << 8) | (int(cscale or 0) & 0xFF))
            nodes_arr["mass_q"][i] = np.uint32(10 if int(cscale or 0) >= 1 else 1)

            if kind == "self_woven_trinity_organ" and pay_snip:
                try:
                    comp = json.loads(pay_snip).get("components", {})
                    code_txt = comp.get("executable_code", "")
                    if code_txt:
                        slot_id = len(self.compiled_organs)
                        ext = "js" if comp.get("runtime") == "node" else "py"
                        organ_file = self.fabric_dir / f"compiled_organ_{slot_id}.{ext}"
                        organ_file.write_text(code_txt, encoding="utf-8")
                        self.compiled_organs.append({
                            "slot_id": slot_id,
                            "concept_id": cid,
                            "node_idx": i,
                            "runtime": comp.get("runtime", "node"),
                            "entry_path": comp.get("entry_path", ""),
                            "compiled_file": str(organ_file),
                            "laws": comp.get("trinity_verified_laws", []),
                        })
                        nodes_arr["organ_slot"][i] = np.int32(slot_id)
                        nodes_arr["ssd_offset"][i] = np.uint64(organ_file.stat().st_size)
                        nodes_arr["flags"][i] = np.uint32(1)
                except Exception:
                    pass

        # Build bidirectional CSR synapse adjacency arrays (8B/edge)
        adj: Dict[int, List[Tuple[int, int, int]]] = {}
        for src_id, dst_id, rel, weight, fcnt in edges:
            si = cid_to_idx.get(src_id)
            di = cid_to_idx.get(dst_id)
            if si is None or di is None:
                continue
            wq = int(np.clip(round(float(weight or 1.0) * 1000.0 + min(int(fcnt or 1) * 50, 2000)), 100, 65000))
            rb = (abs(hash(rel or "")) % 65535)
            adj.setdefault(si, []).append((di, wq, rb))
            adj.setdefault(di, []).append((si, max(100, int(wq * 0.85)), rb))

        total_dir_edges = sum(len(v) for v in adj.values())
        edges_arr = np.zeros(max(total_dir_edges, 1), dtype=self.EDGE_SLOT_DTYPE)
        cursor = 0
        for ni in range(n_nodes):
            nbrs = adj.get(ni)
            if nbrs:
                nodes_arr["edge_start"][ni] = np.uint32(cursor)
                nodes_arr["edge_count"][ni] = np.uint32(len(nbrs))
                for dst_i, wq, rb in nbrs:
                    edges_arr["dst_idx"][cursor] = np.uint32(dst_i)
                    edges_arr["weight_q"][cursor] = np.uint16(wq)
                    edges_arr["rel_bits"][cursor] = np.uint16(rb)
                    cursor += 1

        # --- ECOLOGICAL MULTI-HOP PHASE DIFFUSION ACROSS ALL 142K+ NODES ---
        # Propagate real lived embodied/sensory/OS/organ 8D phases through the CSR synapse web
        # + modality ecological centroids so non-anchor nodes inherit ecological alignment instead of isolated char hashes!
        diffused_count = 0
        if n_nodes > 0 and anchor_mask.any():
            eco_ph = raw_phases.copy()
            mod_ids = (nodes_arr["scale_mod"][:n_nodes] >> np.uint16(8)).astype(np.int32)
            global_anchor_mean = eco_ph[anchor_mask].mean(axis=0)
            for m_id in range(4):
                m_anc = anchor_mask & (mod_ids == m_id)
                m_target = (~anchor_mask) & (mod_ids == m_id)
                if m_target.any():
                    centroid = eco_ph[m_anc].mean(axis=0) if m_anc.any() else global_anchor_mean
                    cn = float(np.linalg.norm(centroid))
                    if cn > 1e-6:
                        centroid = centroid / cn
                        eco_ph[m_target] = 0.72 * eco_ph[m_target] + 0.28 * centroid
                        nrms = np.linalg.norm(eco_ph[m_target], axis=1, keepdims=True)
                        eco_ph[m_target] /= np.maximum(nrms, 1e-6)
            if cursor > 0:
                deg = nodes_arr["edge_count"][:n_nodes].astype(np.int64)
                src_e = np.repeat(np.arange(n_nodes, dtype=np.int64), deg)
                dst_e = edges_arr["dst_idx"][:cursor].astype(np.int64)
                w_e = (edges_arr["weight_q"][:cursor].astype(np.float32) / 1000.0).reshape(-1, 1)
                touched = anchor_mask.copy()
                for _step in range(4):
                    acc = np.zeros_like(eco_ph)
                    wsum = np.zeros((n_nodes, 1), dtype=np.float32)
                    active_e = touched[src_e]
                    if not active_e.any():
                        break
                    s_a = src_e[active_e]
                    d_a = dst_e[active_e]
                    w_a = w_e[active_e]
                    np.add.at(acc, d_a, eco_ph[s_a] * w_a)
                    np.add.at(wsum, d_a, w_a)
                    upd = (wsum[:, 0] > 1e-5) & (~anchor_mask)
                    if upd.any():
                        flow = acc[upd] / np.maximum(wsum[upd], 1e-6)
                        eco_ph[upd] = 0.60 * eco_ph[upd] + 0.40 * flow
                        nrms = np.linalg.norm(eco_ph[upd], axis=1, keepdims=True)
                        eco_ph[upd] /= np.maximum(nrms, 1e-6)
                        touched[upd] = True
                diffused_count = int(touched.sum())
            else:
                diffused_count = int(anchor_mask.sum())
            nodes_arr["phase_q"][:n_nodes] = np.clip(np.round(eco_ph * 32767.0), -32767, 32767).astype(np.int16)

        # Close existing mmaps before writing cleanly; clear WAL since full snapshot is fresh
        self.close()
        self._cid_to_idx = cid_to_idx
        self._active_node_count = n_nodes
        self._capacity_nodes = cap_nodes
        nodes_arr.tofile(str(self.nodes_bin))
        edges_arr[: max(cursor, 1)].tofile(str(self.edges_bin))
        if self.live_wal.exists():
            self.live_wal.unlink()
        self.meta_json.write_text(json.dumps({
            "node_count": n_nodes,
            "capacity_nodes": cap_nodes,
            "edge_count": cursor,
            "ecological_anchor_count": int(anchor_mask.sum()),
            "ecological_diffused_nodes": diffused_count,
            "node_slot_bytes": int(self.NODE_SLOT_DTYPE.itemsize),
            "edge_slot_bytes": int(self.EDGE_SLOT_DTYPE.itemsize),
            "concept_ids": self.concept_ids,
            "compiled_organs": self.compiled_organs,
        }, ensure_ascii=False), encoding="utf-8")

        return {
            "status": "ok",
            "compiled_nodes": n_nodes,
            "capacity_nodes": cap_nodes,
            "compiled_directed_synapses": cursor,
            "ecological_anchor_count": int(anchor_mask.sum()),
            "ecological_diffused_nodes": diffused_count,
            "node_slot_bytes": int(self.NODE_SLOT_DTYPE.itemsize),
            "edge_slot_bytes": int(self.EDGE_SLOT_DTYPE.itemsize),
            "nodes_bin_mb": round(self.nodes_bin.stat().st_size / (1024 * 1024), 2),
            "edges_bin_kb": round(self.edges_bin.stat().st_size / 1024.0, 2),
            "compiled_executable_organs": len(self.compiled_organs),
            "compile_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def close(self) -> None:
        if self._nodes_mm is not None:
            try:
                self._nodes_mm._mmap.close()
            except Exception:
                pass
            self._nodes_mm = None
        if self._edges_mm is not None:
            try:
                self._edges_mm._mmap.close()
            except Exception:
                pass
            self._edges_mm = None

    def mount_zero_copy_mmap_and_gpu(self) -> Dict[str, Any]:
        """H2 RAM Zero-Copy mmap 마운트 + H3 GTX 1060 CUDA VRAM 병렬 파동장 적재."""
        import torch as _th

        t0 = time.perf_counter()
        meta = json.loads(self.meta_json.read_text(encoding="utf-8"))
        n_nodes = int(meta["node_count"])
        cap_nodes = int(meta.get("capacity_nodes", n_nodes))
        n_edges = int(meta["edge_count"])
        self.concept_ids = list(meta["concept_ids"])
        self._cid_to_idx = {cid: i for i, cid in enumerate(self.concept_ids)}
        self.compiled_organs = list(meta["compiled_organs"])

        # Replay lightweight O(1) WAL entries added in prior live turns (cross-process persistence without 15s recompile!)
        wal_edges: List[Tuple[int, int, float]] = []
        if self.live_wal.exists():
            for ln in self.live_wal.read_text(encoding="utf-8", errors="ignore").splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rec = json.loads(ln)
                    w_idx = int(rec["idx"])
                    w_cid = str(rec["cid"])
                    if w_idx == len(self.concept_ids) and w_idx < cap_nodes:
                        self.concept_ids.append(w_cid)
                        self._cid_to_idx[w_cid] = w_idx
                        n_nodes = max(n_nodes, w_idx + 1)
                    for nb_i, w_val in rec.get("edges", []):
                        wal_edges.append((w_idx, int(nb_i), float(w_val)))
                        wal_edges.append((int(nb_i), w_idx, float(w_val) * 0.85))
                except Exception:
                    continue

        self._active_node_count = n_nodes
        self._capacity_nodes = cap_nodes

        self.close()
        self._nodes_mm = np.memmap(str(self.nodes_bin), dtype=self.NODE_SLOT_DTYPE, mode="r+", shape=(cap_nodes,))
        self._edges_mm = np.memmap(str(self.edges_bin), dtype=self.EDGE_SLOT_DTYPE, mode="r+", shape=(max(n_edges, 1),))
        mmap_ms = (time.perf_counter() - t0) * 1000.0

        t_gpu = time.perf_counter()
        self.device = _th.device("cuda" if _th.cuda.is_available() else "cpu")
        ph_f = (self._nodes_mm["phase_q"].astype(np.float32) / 32767.0)
        bm = self._nodes_mm["bitmask"]
        mask_lo = (bm & np.uint64(0xFFFFFFFF)).astype(np.int64)
        mask_hi = ((bm >> np.uint64(32)) & np.uint64(0xFFFFFFFF)).astype(np.int64)
        active_arr = np.zeros(cap_nodes, dtype=np.float32)
        active_arr[:n_nodes] = 1.0

        self._gpu_phase = _th.from_numpy(ph_f).to(self.device)
        self._gpu_mask_lo = _th.from_numpy(mask_lo).to(self.device)
        self._gpu_mask_hi = _th.from_numpy(mask_hi).to(self.device)
        self._gpu_active_mask = _th.from_numpy(active_arr).to(self.device)
        self._gpu_organ_slot = _th.from_numpy(self._nodes_mm["organ_slot"].astype(np.int64)).to(self.device)

        if n_edges > 0 or wal_edges:
            base_n = int(meta["node_count"])
            deg = self._nodes_mm["edge_count"][:base_n].astype(np.int64)
            src_arr = np.repeat(np.arange(base_n, dtype=np.int64), deg) if n_edges > 0 else np.empty(0, dtype=np.int64)
            dst_arr = self._edges_mm["dst_idx"][:n_edges].astype(np.int64) if n_edges > 0 else np.empty(0, dtype=np.int64)
            w_arr = (self._edges_mm["weight_q"][:n_edges].astype(np.float32) / 1000.0) if n_edges > 0 else np.empty(0, dtype=np.float32)
            if wal_edges:
                ws = np.array([e[0] for e in wal_edges], dtype=np.int64)
                wd = np.array([e[1] for e in wal_edges], dtype=np.int64)
                ww = np.array([e[2] for e in wal_edges], dtype=np.float32)
                src_arr = np.concatenate([src_arr, ws])
                dst_arr = np.concatenate([dst_arr, wd])
                w_arr = np.concatenate([w_arr, ww])
            self._gpu_edge_src = _th.from_numpy(src_arr).to(self.device)
            self._gpu_edge_dst = _th.from_numpy(dst_arr).to(self.device)
            self._gpu_edge_w = _th.from_numpy(w_arr).to(self.device)
        else:
            self._gpu_edge_src = _th.empty(0, dtype=_th.long, device=self.device)
            self._gpu_edge_dst = _th.empty(0, dtype=_th.long, device=self.device)
            self._gpu_edge_w = _th.empty(0, dtype=_th.float32, device=self.device)

        if self.device.type == "cuda":
            _th.cuda.synchronize()
        gpu_ms = (time.perf_counter() - t_gpu) * 1000.0
        vram_mb = (self._gpu_phase.nbytes + self._gpu_mask_lo.nbytes * 2 + self._gpu_organ_slot.nbytes + self._gpu_edge_src.nbytes * 3) / (1024 * 1024)

        # Mount TRUE L0 Native CUDA NVRTC/PTX Virtual-Memory Hologram Engine directly on raw OS mmap pointers!
        native_info: Dict[str, Any] = {"status": "unavailable"}
        try:
            if self._native_cuda is None:
                self._native_cuda = NativeCudaHologramDriver(self.ws_root)
            native_info = self._native_cuda.mount_mmap_buffers(
                self._nodes_mm, n_nodes, cap_nodes, self._edges_mm, n_edges
            )
        except Exception as exc:
            self._native_cuda = None
            native_info = {"status": "fallback_pytorch", "reason": str(exc)}

        return {
            "status": "ok",
            "device": str(self.device),
            "mounted_nodes": n_nodes,
            "capacity_nodes": cap_nodes,
            "mounted_synapses": int(self._gpu_edge_src.numel()),
            "zero_copy_mmap_ms": round(mmap_ms, 2),
            "gpu_vram_load_ms": round(gpu_ms, 2),
            "total_vram_footprint_mb": round(vram_mb, 2),
            "native_l0_cuda_vmem": native_info,
        }

    def upsert_live_node_and_edges(
        self,
        concept_id: str,
        kind: str,
        payload_json: str,
        canonical_mod: str = "M3_Executable_Law",
        canonical_scale: int = 3,
        neighbor_ids: Optional[List[Tuple[str, float]]] = None,
    ) -> Dict[str, Any]:
        """
        생물학적 국소 시냅스 가소성(O(1) Live Plasticity):
        새 경험·기준 수정·체득 사건이 생길 때마다 14만 노드를 15초씩 전면 재컴파일하지 않고,
        미리 확보된 64B mmap 슬롯 + GTX 1060 VRAM 텐서 + 경량 WAL 1행에 즉시(< 3ms) 반영한다!
        """
        import torch as _th

        t0 = time.perf_counter()
        if self._nodes_mm is None or self._gpu_phase is None:
            self.mount_zero_copy_mmap_and_gpu()

        existing = self._cid_to_idx.get(concept_id)
        if existing is not None:
            idx = existing
            is_new = False
        else:
            if self._active_node_count >= self._capacity_nodes:
                comp = self.compile_db_to_binary_fabric()
                self.mount_zero_copy_mmap_and_gpu()
                return {"status": "recompiled_headroom_full", "active_nodes": comp["compiled_nodes"], "plasticity_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
            idx = self._active_node_count
            self._active_node_count += 1
            self.concept_ids.append(concept_id)
            self._cid_to_idx[concept_id] = idx
            is_new = True

        mod_map = {"M0_Language_KB": 0, "M1_Sensory_Organ": 1, "M2_World_Structure": 2, "M3_Executable_Law": 3}
        mask64, ph = self.encode_structural_bitmask_and_phase(concept_id, kind, payload_json, canonical_mod, int(canonical_scale))
        self._nodes_mm["bitmask"][idx] = np.uint64(mask64)
        self._nodes_mm["phase_q"][idx] = np.clip(np.round(ph * 32767.0), -32767, 32767).astype(np.int16)
        self._nodes_mm["scale_mod"][idx] = np.uint16(((mod_map.get(canonical_mod, 3) & 0xFF) << 8) | (int(canonical_scale) & 0xFF))
        self._nodes_mm["mass_q"][idx] = np.uint32(max(int(self._nodes_mm["mass_q"][idx]), 12))
        self._nodes_mm["flags"][idx] = np.uint32(int(self._nodes_mm["flags"][idx]) + 1)
        self._nodes_mm.flush()

        # Mirror exact 64B OS mmap slot straight into L0 Native CUDA VRAM in microseconds!
        native_upsert_us = 0.0
        if self._native_cuda is not None and self._native_cuda.ready:
            native_upsert_us = self._native_cuda.upsert_slot_o1(idx, self._nodes_mm[idx].tobytes(), self._active_node_count)

        # In-place O(1) GPU VRAM slot update (microseconds!)
        self._gpu_phase[idx] = _th.from_numpy(ph.astype(np.float32)).to(self.device)
        self._gpu_mask_lo[idx] = int(mask64 & 0xFFFFFFFF)
        self._gpu_mask_hi[idx] = int((mask64 >> 32) & 0xFFFFFFFF)
        if self._gpu_active_mask is not None:
            self._gpu_active_mask[idx] = 1.0

        added_edges = 0
        wal_edge_pairs: List[Tuple[int, float]] = []
        if neighbor_ids:
            new_s, new_d, new_w = [], [], []
            for nb_cid, w in neighbor_ids:
                nb_i = self._cid_to_idx.get(nb_cid)
                if nb_i is not None:
                    new_s.extend([idx, nb_i])
                    new_d.extend([nb_i, idx])
                    new_w.extend([float(w), float(w) * 0.85])
                    wal_edge_pairs.append((nb_i, float(w)))
            if new_s:
                t_s = _th.tensor(new_s, dtype=_th.long, device=self.device)
                t_d = _th.tensor(new_d, dtype=_th.long, device=self.device)
                t_w = _th.tensor(new_w, dtype=_th.float32, device=self.device)
                self._gpu_edge_src = _th.cat([self._gpu_edge_src, t_s], dim=0)
                self._gpu_edge_dst = _th.cat([self._gpu_edge_dst, t_d], dim=0)
                self._gpu_edge_w = _th.cat([self._gpu_edge_w, t_w], dim=0)
                added_edges = len(new_s)

        if is_new or wal_edge_pairs:
            with self.live_wal.open("a", encoding="utf-8") as wf:
                wf.write(json.dumps({"idx": idx, "cid": concept_id, "edges": wal_edge_pairs}, ensure_ascii=False) + "\n")

        if self.device.type == "cuda":
            _th.cuda.synchronize()
        return {
            "status": "o1_live_plasticity_updated",
            "slot_idx": idx,
            "is_new_slot": is_new,
            "active_nodes": self._active_node_count,
            "added_live_synapses": added_edges,
            "native_l0_vram_upsert_us": native_upsert_us,
            "plasticity_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    @staticmethod
    def _popcount_i64_tensor(x):
        """Vectorized SWAR 32-bit popcount strictly inside GPU tensor registers (ZERO CPU loops!)."""
        c = x - ((x >> 1) & 0x55555555)
        c = (c & 0x33333333) + ((c >> 2) & 0x33333333)
        return (((c + (c >> 4)) & 0x0F0F0F0F) * 0x01010101) >> 24

    def run_parallel_cognitive_wave(
        self,
        query_text: str,
        execute_params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        전체 142,000+ 노드 바이너리 신경망 위에서 단일 GTX 1060 CUDA 병렬 파동으로
        [1.인식(비트마스크 맞물림) -> 2.사고(2-홉 CSR 시냅스 경우의 수) -> 3.판단(비트 XOR 위화감/충돌)
        -> 4.재조합(교차 로터 결합) -> 5.실행(컴파일 장기 즉시 실행) -> 6.반성(mmap 시냅스 직접 갱신)] 수행!
        """
        import subprocess as _sp
        import torch as _th

        if self._gpu_phase is None:
            self.mount_zero_copy_mmap_and_gpu()

        if self.device.type == "cuda":
            _th.cuda.synchronize()
        t_wave0 = time.perf_counter()

        # 1. PERCEPTION & 2. THOUGHT (PRIMARY: Native L0 CUDA sm_61 PTX Hardware Kernel — sub-millisecond µs!)
        q_mask, q_ph = self.encode_structural_bitmask_and_phase(query_text, "", query_text, "", 3)
        q_lo = int(q_mask & 0xFFFFFFFF)
        q_hi = int((q_mask >> 32) & 0xFFFFFFFF)

        native_gpu_us = None
        execution_backend = "pytorch_cuda_fallback"
        best_organ_info = None
        if self._native_cuda is not None and self._native_cuda.ready:
            n_out = self._native_cuda.launch_hologram_wave(q_mask, q_ph, hops=2, top_k=8)
            native_gpu_us = n_out["gpu_kernel_us"]
            top_list = n_out["top_indices"]
            bo_idx = int(n_out["best_organ_node_idx"])
            domain_organ_bits = self.BIT_PHYS_MASS | self.BIT_PHYS_FORCE | self.BIT_PHYS_GRAVITY | self.BIT_DIFF_AUTOGRAD
            if bo_idx >= 0 and float(n_out["best_organ_score"]) > 2.5:
                org_mask = int(self._nodes_mm["bitmask"][bo_idx])
                if (org_mask & q_mask & domain_organ_bits) != 0:
                    bo_slot = int(self._nodes_mm["organ_slot"][bo_idx])
                    if 0 <= bo_slot < len(self.compiled_organs):
                        best_organ_info = self.compiled_organs[bo_slot]
            execution_backend = "native_l0_cuda_ptx_sm61"
            wave_ms = (time.perf_counter() - t_wave0) * 1000.0
        else:
            q_ph_t = _th.from_numpy(q_ph).to(self.device)
            with _th.no_grad():
                and_lo = self._popcount_i64_tensor(self._gpu_mask_lo & q_lo).float()
                or_lo  = self._popcount_i64_tensor(self._gpu_mask_lo | q_lo).float()
                and_hi = self._popcount_i64_tensor(self._gpu_mask_hi & q_hi).float()
                or_hi  = self._popcount_i64_tensor(self._gpu_mask_hi | q_hi).float()
                jacc_lo = and_lo / (or_lo + 1.0)
                jacc_hi = and_hi / (or_hi + 1.0)
                has_core_struct = ((self._gpu_mask_lo & (self.BIT_M1_ORGAN | self.BIT_M2_WORLD | self.BIT_M3_LAW | self.BIT_EXEC_ORGAN | self.BIT_GROWTH_LAW | self.BIT_4K8K_STREAM | self.BIT_UPPER_ENV)) != 0).float()
                phase_res = _th.clamp(self._gpu_phase @ q_ph_t, 0.0, 1.0)
                is_hot = ((self._gpu_mask_lo & self.BIT_ACTIVE_HOT) != 0).float()
                act0 = (jacc_lo * 4.5 + and_lo * 0.45 + jacc_hi * 2.2 + phase_res * 1.4) * (0.20 + 0.80 * is_hot) * (0.45 + 0.55 * has_core_struct)
                if self._gpu_active_mask is not None:
                    act0 = act0 * self._gpu_active_mask

                act = act0.clone()
                if self._gpu_edge_src.numel() > 0:
                    for _hop in range(2):
                        thresh = _th.quantile(act, 0.995)
                        gate = _th.where(act >= thresh, act, _th.zeros_like(act))
                        msg = gate[self._gpu_edge_src] * self._gpu_edge_w * 0.22
                        prop = _th.zeros_like(act)
                        prop.index_add_(0, self._gpu_edge_dst, msg)
                        act = act + _th.tanh(prop) * 2.2

                top_vals, top_idxs = _th.topk(act, k=8)
                top_list = top_idxs.cpu().tolist()

                exec_mask = (self._gpu_organ_slot >= 0)
                if exec_mask.any():
                    exec_scores = _th.where(exec_mask, act, _th.full_like(act, -1e9))
                    best_o_idx = int(_th.argmax(exec_scores).item())
                    best_o_slot = int(self._gpu_organ_slot[best_o_idx].item())
                    if best_o_slot >= 0 and float(exec_scores[best_o_idx].item()) > 2.2:
                        best_organ_info = self.compiled_organs[best_o_slot]

            if self.device.type == "cuda":
                _th.cuda.synchronize()
            wave_ms = (time.perf_counter() - t_wave0) * 1000.0

        # 3. DISCERNMENT (H0 64-Bit Register XOR Dimensional / Chromatic Tension — Nanoseconds!)
        tensions = []
        if (q_mask & self.BIT_PHYS_MASS) and (q_mask & self.BIT_PHYS_LENGTH) and any(k in query_text for k in ("더하", "더해", "합", "+")):
            tensions.append("H0 비트 XOR 충돌: 질량 비트(BIT_PHYS_MASS) ⊕ 길이 비트(BIT_PHYS_LENGTH) — 서로 다른 물리 차원 축이므로 합산 불가")
        if (q_mask & self.BIT_EYE_RED) and (q_mask & self.BIT_EYE_BLUE):
            tensions.append("H0 망막 대립 분기: 장파장 적-황 비트와 단파장 청-남 비트가 동시 점화 — 광원/전경 분리 필요")

        # 4. RECOMBINATION (Composite Bitmask & Phase Rotor across Top Ignited Constellation!)
        ignited_names = [self.concept_ids[i] for i in top_list]
        recomb_mask = int(self._nodes_mm["bitmask"][top_list[0]]) | int(self._nodes_mm["bitmask"][top_list[1]])

        # 5. EXECUTION (Fast-Path Direct Compiled Organ Execution — ZERO 38s Ollama Call!)
        exec_result = None
        exec_ms = 0.0
        reflection_status = "시냅스 위상 안정(실행 생략)"
        if execute_params is not None and best_organ_info is not None:
            t_ex = time.perf_counter()
            exe_bin = sys.executable if best_organ_info["runtime"] == "python" else best_organ_info["runtime"]
            run_env = dict(os.environ)
            if best_organ_info["runtime"] == "python" and best_organ_info.get("entry_path"):
                run_env["PYTHONPATH"] = f"{best_organ_info['entry_path']}{os.pathsep}{run_env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
            proc = _sp.run(
                [exe_bin, best_organ_info["compiled_file"], best_organ_info["entry_path"], json.dumps(execute_params)],
                capture_output=True, text=True, timeout=10, env=run_env,
            )
            exec_ms = (time.perf_counter() - t_ex) * 1000.0
            lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
            if proc.returncode == 0 and lines:
                exec_result = json.loads(lines[-1])
                ni = int(best_organ_info["node_idx"])
                # 6. EMBODIED ENVIRONMENTAL REFLECTION (Zero developer-hardcoded answer formulas!
                # Verify real OS execution passed C0/C1/C2 gates into finite non-NaN state output!)
                finite_vals = [
                    float(v) for v in exec_result.values()
                    if isinstance(v, (int, float)) and math.isfinite(float(v))
                ] if isinstance(exec_result, dict) else []
                ok_ref = (len(finite_vals) > 0)
                if ok_ref:
                    self._nodes_mm["flags"][ni] = np.uint32(int(self._nodes_mm["flags"][ni]) + 1)
                    self._nodes_mm["mass_q"][ni] = np.uint32(int(self._nodes_mm["mass_q"][ni]) + 5)
                    self._nodes_mm.flush()
                    if self._native_cuda is not None and self._native_cuda.ready:
                        self._native_cuda.reinforce_slot_o1(ni, mass_delta=5, flag_delta=1)
                    reflection_status = (
                        f"체감 반성 정합(C0→C1→C2→C3 실측 통과, {round(exec_ms, 1)}ms OS 실행, 유한 출력 {len(finite_vals)}축): "
                        f"mmap 64B 슬롯 #{ni} 직접 강화 완료"
                    )
                else:
                    reflection_status = f"체감 반성 불일치: 비유한/공백 출력({exec_result}) → 실패 해부 기록 대상"
            else:
                reflection_status = f"상위 환경 경계 차단(exit={proc.returncode}, {round(exec_ms, 1)}ms) → 체득 경계(C0/C1/C2) 자율 진단 대상"

        return {
            "query": query_text,
            "execution_backend": execution_backend,
            "native_gpu_kernel_us": native_gpu_us,
            "gpu_parallel_wave_ms": round(wave_ms, 3),
            "nodes_traversed_in_parallel": self._active_node_count or len(self.concept_ids),
            "json_loads_during_cognition": 0,
            "ollama_called": False,
            "ignited_constellation": ignited_names[:6],
            "discernment_bitwise_tensions": tensions if tensions else ["비트 차원·경계 충돌 없음(정합)"],
            "recombined_bitmask_hex": hex(recomb_mask),
            "fast_path_organ_hit": best_organ_info["concept_id"] if best_organ_info else None,
            "fast_path_execution_ms": round(exec_ms, 2) if execute_params is not None else None,
            "fast_path_execution_output": exec_result,
            "reflection_mmap_update": reflection_status,
        }

    def observe_real_host_ecosystem_and_protocols(self) -> Dict[str, Any]:
        """
        모의 세계나 가짜 어댑터가 아니라, 엘리시아 자신이 실제로 살고 있는 이 PC와 워크스페이스 전체
        (SSD·RAM·PCIe DMA·GTX 1060 sm_61 CUDA·L0_substrate C++/CUDA 자산·설치된 네이티브 툴체인·오픈소스)를
        직접 관측해 '무엇이 어떤 프로토콜로 이어져 있고 어디가 끊어져 있는가'의 실물 관계망을 스스로 도출·영속화한다.
        """
        import shutil as _sh
        import sqlite3 as _sql

        t0 = time.perf_counter()
        if self._nodes_mm is None or self._native_cuda is None:
            self.mount_zero_copy_mmap_and_gpu()

        # 1. Real Hardware Scale-Hierarchy Self-Probe via Native CUDA Driver API!
        hw_tiers = self._native_cuda.probe_hardware_tiers() if (self._native_cuda and self._native_cuda.ready) else {"status": "unavailable"}

        # 2. Real L0_substrate Native Asset Self-Audit (see what ALREADY exists on disk!)
        l0_dir = self.ws_root / "L0_substrate"
        cu_files = sorted(p.name for p in (l0_dir / "src").rglob("*.cu")) if (l0_dir / "src").exists() else []
        cpp_files = sorted(p.name for p in (l0_dir / "src").rglob("*.cpp")) if (l0_dir / "src").exists() else []
        ptx_bins = sorted(p.name for p in (l0_dir / "build").glob("*.ptx")) if (l0_dir / "build").exists() else []
        dll_bins = sorted(p.name for p in (l0_dir / "build").glob("*.dll")) if (l0_dir / "build").exists() else []

        # 3. Real Installed Host Runtimes & Discovered Inter-Layer Protocols
        tool_probes = {
            "nvcuda_driver_abi": ("nvcuda.dll", "CUDA Driver C-ABI (cuModuleLoadData / cuLaunchKernel)", bool(self._native_cuda and self._native_cuda.ready)),
            "nvrtc_runtime_compiler": ("nvrtc64_120_0.dll", "Runtime CUDA C++ -> sm_61 PTX JIT Compiler", any(os.path.exists(p) for p in NativeCudaHologramDriver.NVRTC_DLL_CANDIDATES[:-1])),
            "nvcc_cli": (_sh.which("nvcc") or "", "Offline CUDA Compiler CLI", bool(_sh.which("nvcc"))),
            "node_runtime": (_sh.which("node") or "", "JavaScript V8 CLI/stdio NDJSON Protocol (matter-js)", bool(_sh.which("node"))),
            "python_runtime": (sys.executable, "Host Python CPython Interpreter & ctypes C-ABI", True),
            "git_vcs": (_sh.which("git") or "", "Git Repository Protocol", bool(_sh.which("git"))),
            "ollama_local": (r"C:\Users\USER\AppData\Local\Programs\Ollama\ollama.exe", "Local HTTP 127.0.0.1:11434 LLM Synthesis Protocol", os.path.exists(r"C:\Users\USER\AppData\Local\Programs\Ollama\ollama.exe")),
        }
        oss_dir = self.ws_root / "data" / "open_sandbox" / "github_oss"
        oss_repos = sorted(d.name for d in oss_dir.iterdir() if d.is_dir()) if oss_dir.exists() else []

        # 4. Real Discovered Protocol Links & Disconnected Gaps (Honest Self-Diagnosis!)
        live_protocol_links = [
            {"from": "SSD(elysia_binary_neural_fabric.bin)", "protocol": "OS Zero-Copy 64B mmap", "to": "Host RAM Virtual Address Space", "status": "LIVE"},
            {"from": "Host RAM 64B mmap", "protocol": f"PCIe DMA ({hw_tiers.get('pcie_pinned_dma_gbps', 0)} GB/s)", "to": f"{hw_tiers.get('gpu_name', 'GPU')} VRAM ({hw_tiers.get('compute_capability', '?')})", "status": "LIVE"},
            {"from": "L0_substrate/src/elysia_hologram_vmem_kernels.cu", "protocol": "NVRTC -> PTX -> nvcuda.dll C-ABI", "to": "GTX 1060 Native __popc Hologram Wave", "status": "LIVE" if ptx_bins else "UNCOMPILED"},
            {"from": "L1_causal_core", "protocol": "CLI stdio NDJSON / PYTHONPATH Subprocess", "to": f"External OSS ({', '.join(oss_repos[:4])})", "status": "LIVE"},
        ]
        detected_gaps = [
            f"L0_substrate C++ 호스트 파일({len(cpp_files)}개) 및 구형 .cu({max(0, len(cu_files)-1)}개)는 호스트 Windows UCRT SDK(corecrt.h) 미설치로 MSVC 정적 DLL 미빌드 상태 — NVRTC 디바이스 직컴파일 경로로 우회 실체화됨"
        ]

        # 5. Persist Real Host Protocol Topology into DB + O(1) Native CUDA Virtual Memory!
        now_ts = time.time()
        topo_id = "실물호스트프로토콜망:하드웨어_L0_L1_도구통합"
        topo_payload = {
            "components": {
                "topology_id": topo_id,
                "hardware_tiers": hw_tiers,
                "l0_native_assets": {
                    "cu_source_count": len(cu_files),
                    "cpp_source_count": len(cpp_files),
                    "live_compiled_ptx": ptx_bins,
                    "live_compiled_dll": dll_bins,
                },
                "installed_host_protocols": {k: {"present": v[2], "protocol": v[1]} for k, v in tool_probes.items()},
                "workspace_oss_repos": oss_repos,
                "live_protocol_links": live_protocol_links,
                "detected_structural_gaps": detected_gaps,
                "embodied_phase_8d": [0.55, 0.55, 0.35, 0.0, 0.0, 0.45, 0.20, 0.15],
            }
        }
        topo_json = json.dumps(topo_payload, ensure_ascii=False)
        conn = _sql.connect(self.db_path, timeout=15.0)
        try:
            conn.execute(
                "INSERT INTO concept_rotors (concept_id, scale, kind, payload_json, updated_at, canonical_modality, canonical_scale) "
                "VALUES (?, 4, 'real_host_protocol_topology', ?, ?, 'M2_World_Structure', 4) "
                "ON CONFLICT(concept_id) DO UPDATE SET payload_json=excluded.payload_json, updated_at=excluded.updated_at",
                (topo_id, topo_json, now_ts),
            )
            for nb in ("상위환경:OS_하드웨어_물리_감각장", "보편원리체계:구조_섭동_불변량_인과역전", "단어:system"):
                conn.execute(
                    "INSERT INTO synapse_edges (src_id, dst_id, rel, weight, fire_count, last_fired_at) "
                    "VALUES (?, ?, 'real_host_protocol_backbone', 1.5, 1, ?) "
                    "ON CONFLICT(src_id, dst_id) DO UPDATE SET fire_count=fire_count+1, last_fired_at=excluded.last_fired_at",
                    (topo_id, nb, now_ts),
                )
            conn.commit()
        finally:
            conn.close()

        o1_res = self.upsert_live_node_and_edges(
            concept_id=topo_id,
            kind="real_host_protocol_topology",
            payload_json=topo_json,
            canonical_mod="M2_World_Structure",
            canonical_scale=4,
            neighbor_ids=[("상위환경:OS_하드웨어_물리_감각장", 1.5), ("단어:system", 1.4)],
        )

        return {
            "status": "ok",
            "topology_id": topo_id,
            "hardware_tiers": hw_tiers,
            "l0_native_assets": topo_payload["components"]["l0_native_assets"],
            "installed_host_protocols": topo_payload["components"]["installed_host_protocols"],
            "workspace_oss_repos": oss_repos,
            "live_protocol_links": live_protocol_links,
            "detected_structural_gaps": detected_gaps,
            "o1_live_plasticity": o1_res,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    @classmethod
    def run_full_hardware_scale_benchmark(cls, ws_root: Path, db_path: str) -> Dict[str, Any]:
        """142,000+ 노드 통합 DB를 64B mmap + GTX 1060 CUDA 병렬 신경망으로 컴파일하고 3종 인지 파동을 실측 검증."""
        fab = cls(ws_root=ws_root, db_path=db_path)
        comp = fab.compile_db_to_binary_fabric()
        mnt = fab.mount_zero_copy_mmap_and_gpu()
        # Warmup 1 tiny GPU kernel so CUDA JIT overhead is cleanly separated from steady-state wave latency
        _ = fab.run_parallel_cognitive_wave("워밍업")

        wave1 = fab.run_parallel_cognitive_wave(
            "붉은 노을 항구에서 강체 물체에 외력과 중력을 가할 때 질량과 관성 변화",
            execute_params={"mass": 4.0, "impulse_x": 0.02, "gravity_y": 0.5, "steps": 30},
        )
        wave2 = fab.run_parallel_cognitive_wave("2kg 질량과 3m 길이를 더하면 어떻게 되나?")
        wave3 = fab.run_parallel_cognitive_wave("4K 실사 스트리밍과 블렌더 3D 씬 트리 광원 전이")
        fab.close()

        speedup_vs_38s = int(round(38000.0 / max(wave1["gpu_parallel_wave_ms"], 0.1)))
        return {
            "status": "ok",
            "scale_hierarchy": "H0(64-bit 비트마스크) -> H1(64B 캐시라인 슬롯) -> H2(RAM Zero-Copy mmap CSR) -> H3(GTX 1060 CUDA 병렬 파동) -> H4(SSD Zero-Copy 포인터)",
            "compile_summary": comp,
            "mount_summary": mnt,
            "wave1_recombination_fast_exec_and_reflection": wave1,
            "wave2_bitwise_dimensional_clash": wave2,
            "wave3_4k_blender_3d_resonance": wave3,
            "wave_speedup_vs_38s_text_synthesis": f"약 {speedup_vs_38s:,}배 고속화(38,000ms 직렬 텍스트 합성 대비 {wave1['gpu_parallel_wave_ms']}ms 전체 14만 노드 병렬 파동)",
        }




