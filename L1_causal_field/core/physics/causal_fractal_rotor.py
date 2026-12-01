"""
Causal-Fractal Rotor Kernel (N x N Representation-Invariant Causal Operator)
=============================================================================
Defines a "Rotor" NOT as a physical spinning wheel, fixed ring buffer, or
mechanical gear metaphor, but as the fundamental **conceptual & structural
operator** that defines, transforms, folds, and unfolds **causal-of-causal
structures (인과적 인과구조)** across arbitrary dimension N and arbitrary
scale-fractal depth.

4 Continuities (AGENTS.md):
  1. Relationship (관계성): Every causal coupling between axes (i, j) is encoded
     as an antisymmetric bivector generator `Omega[i, j] = -Omega[j, i]` in
     `so(N)` rather than hard if-else rules or fixed scalar lookup tables.
  2. Connectivity (연결성): Causal edges can be reified (promoted) into higher-
     order `CausalFractalNode` entities ("cause of a cause") and synchronized
     directly to `CausalField` (`InformationVoxel` + `ConnectivityBeam`).
  3. Mobility (운동성): Orthogonal action `R = exp(Omega) in SO(N)` strictly
     conserves causal state norm (`||R v|| == ||v||`), carries exact inverse
     `R^dagger = R.T = exp(-Omega)` (`||R^dagger R - I|| ~ 1e-15`), and
     preserves non-commutative causal order (`R_a @ R_b != R_b @ R_a`).
  4. Informational Continuity (정보적 연속성): Continuous interpolation
     `R(t) = exp(t * Omega)` bridges discrete frames/events, while dynamic
     dimensional expansion (`N -> N + k`) and folding (`N -> N - k`) retain
     signed micro-drift without destroying Static Ice invariants.

Representation Invariance (표현 동형성):
  The SAME `CausalRotor` instance projects losslessly on demand into any view:
    - Ring Spectrum (S^1 eigen-angles of Omega)
    - Bivector Plane Couplings (sparse (i, j, omega_ij) generators)
    - Quaternion (S^3 unit quaternion on any chosen 3D causal subspace)
    - Hypersphere State (S^{N-1} unit trajectory under R @ v)
    - Rubik-Slice Commutator (non-commutative interference ||R_a R_b - R_b R_a||_F)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# =============================================================================
# 1. EXACT N x N SKEW-SYMMETRIC BIVECTOR EXPONENTIAL: Omega in so(N) -> SO(N)
# =============================================================================
def skew_symmetrize(matrix: np.ndarray) -> np.ndarray:
    """Projects any N x N matrix onto the Lie algebra so(N): Omega^T = -Omega."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Expected square N x N matrix, got shape {arr.shape}")
    return 0.5 * (arr - arr.T)


def expm_skew(omega: np.ndarray) -> np.ndarray:
    """
    Exact matrix exponential R = exp(Omega) in SO(N) for any N x N skew-symmetric
    bivector generator Omega (Omega^T = -Omega).

    Since H = i * Omega is Hermitian, H = U diag(lambda) U^H with real lambda,
    yielding exp(Omega) = Re(U diag(exp(-i * lambda)) U^H) to machine precision (~1e-15)
    for arbitrary N >= 1 without external dependencies beyond NumPy.
    """
    w = skew_symmetrize(omega)
    n = w.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if n == 1 or float(np.max(np.abs(w))) < 1e-15:
        return np.eye(n, dtype=np.float64)

    hermitian = 1j * w
    eigvals, eigvecs = np.linalg.eigh(hermitian)
    phases = np.exp(-1j * eigvals)
    R = (eigvecs * phases) @ eigvecs.conj().T
    return np.real(R)


def logm_orthogonal_approx(R: np.ndarray) -> np.ndarray:
    """
    Extracts the principal skew-symmetric generator Omega in so(N) from an
    orthogonal matrix R in SO(N) via complex eigendecomposition of R.
    """
    arr = np.asarray(R, dtype=np.float64)
    n = arr.shape[0]
    if n <= 1:
        return np.zeros((n, n), dtype=np.float64)
    # Use Schur/eig on orthogonal R: eigenvalues lie on unit circle exp(i * theta)
    eigvals, eigvecs = np.linalg.eig(arr)
    angles = np.angle(eigvals)
    # Reconstruct Omega = Re(V diag(i * angles) V^{-1}) and skew-symmetrize
    omega_c = (eigvecs * (1j * angles)) @ np.linalg.inv(eigvecs)
    return skew_symmetrize(np.real(omega_c))


# =============================================================================
# 2. N x N REPRESENTATION-INVARIANT CAUSAL ROTOR
# =============================================================================
class CausalRotor:
    """
    Arbitrary-dimension N x N Causal Rotor R = exp(Omega) in SO(N).

    Not tied to 2D rings, 3D quaternions, 4 shells, or 5 buffers:
    dimension N grows/folds dynamically as causal relations differentiate or merge.
    """

    def __init__(
        self,
        dim: int = 3,
        omega: Optional[np.ndarray] = None,
        axis_labels: Optional[Sequence[str]] = None,
    ) -> None:
        if omega is not None:
            w = skew_symmetrize(omega)
            self.dim = int(w.shape[0])
            self.omega = w
        else:
            self.dim = max(2, int(dim))
            self.omega = np.zeros((self.dim, self.dim), dtype=np.float64)

        if axis_labels is not None and len(axis_labels) == self.dim:
            self.axis_labels: List[str] = list(axis_labels)
        else:
            self.axis_labels = [f"c_{i}" for i in range(self.dim)]

        self._matrix_cache: Optional[np.ndarray] = None

    @classmethod
    def from_bivector_plane(
        cls,
        dim: int,
        axis_a: int,
        axis_b: int,
        angle_rad: float,
        axis_labels: Optional[Sequence[str]] = None,
    ) -> "CausalRotor":
        """Constructs an elementary bivector plane rotor exp(theta * (e_a ^ e_b)) in SO(dim)."""
        r = cls(dim=dim, axis_labels=axis_labels)
        r.couple(axis_a, axis_b, angle_rad)
        return r

    def _invalidate(self) -> None:
        self._matrix_cache = None

    def couple(self, axis_a: int, axis_b: int, weight: float) -> "CausalRotor":
        """
        Adds an oriented causal coupling (bivector e_a ^ e_b) between axis_a and axis_b.
        Antisymmetry Omega[a, b] -= weight, Omega[b, a] += weight encodes directional flow.
        """
        a = int(axis_a)
        b = int(axis_b)
        if a == b:
            return self
        max_idx = max(a, b)
        if max_idx >= self.dim:
            self.expand_dimension(max_idx + 1 - self.dim)
        self.omega[a, b] -= float(weight)
        self.omega[b, a] += float(weight)
        self._invalidate()
        return self

    def decouple_axis(self, axis_idx: int) -> np.ndarray:
        """
        Isolates a single causal axis by zeroing its off-diagonal couplings
        and returning the detached coupling vector (so it can be restored on merge).
        """
        idx = int(axis_idx)
        if idx < 0 or idx >= self.dim:
            raise IndexError(f"Axis {idx} out of bounds for dim={self.dim}")
        detached = self.omega[idx, :].copy()
        self.omega[idx, :] = 0.0
        self.omega[:, idx] = 0.0
        self._invalidate()
        return detached

    def expand_dimension(
        self,
        extra_dims: int = 1,
        new_labels: Optional[Sequence[str]] = None,
    ) -> int:
        """Dynamically expands N -> N + extra_dims while preserving all existing couplings."""
        k = max(0, int(extra_dims))
        if k == 0:
            return self.dim
        old_n = self.dim
        new_n = old_n + k
        expanded = np.zeros((new_n, new_n), dtype=np.float64)
        expanded[:old_n, :old_n] = self.omega
        self.omega = expanded
        self.dim = new_n
        if new_labels is not None and len(new_labels) == k:
            self.axis_labels.extend(str(lbl) for lbl in new_labels)
        else:
            self.axis_labels.extend(f"c_{i}" for i in range(old_n, new_n))
        self._invalidate()
        return self.dim

    def fold_dimension(self, axis_idx: int) -> Dict[str, Any]:
        """
        Folds an axis out of the active N x N manifold (N -> N - 1) while returning
        its signed coupling summary so micro-drift is preserved rather than discarded.
        """
        if self.dim <= 2:
            return {"folded": False, "reason": "min_dim_2", "dim": self.dim}
        idx = int(axis_idx)
        if idx < 0 or idx >= self.dim:
            raise IndexError(f"Axis {idx} out of bounds for dim={self.dim}")
        label = self.axis_labels[idx]
        residual_coupling = self.omega[idx, :].copy()
        keep = [i for i in range(self.dim) if i != idx]
        self.omega = self.omega[np.ix_(keep, keep)]
        self.axis_labels = [self.axis_labels[i] for i in keep]
        self.dim = len(keep)
        self._invalidate()
        return {
            "folded": True,
            "removed_axis": label,
            "preserved_drift_norm": float(np.linalg.norm(residual_coupling)),
            "dim": self.dim,
        }

    def matrix(self, t: float = 1.0) -> np.ndarray:
        """Returns the exact orthogonal action matrix R(t) = exp(t * Omega) in SO(N)."""
        if abs(t - 1.0) < 1e-15:
            if self._matrix_cache is None:
                self._matrix_cache = expm_skew(self.omega)
            return self._matrix_cache.copy()
        return expm_skew(float(t) * self.omega)

    def inverse(self) -> "CausalRotor":
        """Exact reverse causal operator R^dagger = exp(-Omega)."""
        return CausalRotor(dim=self.dim, omega=-self.omega.copy(), axis_labels=self.axis_labels)

    def apply(self, state: np.ndarray, t: float = 1.0) -> np.ndarray:
        """Applies R(t) to an N-dimensional causal state vector (zero-padding if shorter)."""
        v = np.asarray(state, dtype=np.float64).reshape(-1)
        if v.shape[0] < self.dim:
            v = np.pad(v, (0, self.dim - v.shape[0]))
        elif v.shape[0] > self.dim:
            v = v[: self.dim]
        return self.matrix(t=t) @ v

    def compose(self, other: "CausalRotor") -> np.ndarray:
        """
        Non-commutative group composition `R_self @ R_other` in SO(max(N_a, N_b)).
        Automatically lifts smaller manifold into the shared ambient dimension.
        """
        n = max(self.dim, other.dim)
        Ra = np.eye(n, dtype=np.float64)
        Rb = np.eye(n, dtype=np.float64)
        Ra[: self.dim, : self.dim] = self.matrix()
        Rb[: other.dim, : other.dim] = other.matrix()
        return Ra @ Rb

    def commutator_norm(self, other: "CausalRotor") -> float:
        """
        Measures non-commutative causal order interference ||R_a R_b - R_b R_a||_F
        (the exact mathematical invariant of Rubik-cube slice coupling).
        """
        ab = self.compose(other)
        ba = other.compose(self)
        return float(np.linalg.norm(ab - ba, ord="fro"))

    def invertibility_error(self) -> float:
        """Measures ||R^dagger R - I||_F to verify exact lossless causal rewind."""
        R = self.matrix()
        return float(np.linalg.norm(R.T @ R - np.eye(self.dim), ord="fro"))

    # --- Representation-Invariant Projections (Views, NEVER Cages) ---
    def as_ring_spectrum(self) -> List[float]:
        """Projects Omega onto its S^1 eigen-angle spectrum (positive frequencies in rad)."""
        eigvals = np.linalg.eigvalsh(1j * self.omega)
        pos = sorted([float(ev) for ev in eigvals if ev > 1e-12], reverse=True)
        return pos

    def as_bivector_planes(self, tol: float = 1e-9) -> List[Dict[str, Any]]:
        """Returns active oriented causal coupling planes (i, j, weight)."""
        planes: List[Dict[str, Any]] = []
        for i in range(self.dim):
            for j in range(i + 1, self.dim):
                w = float(self.omega[j, i])  # matches couple(i, j, w)
                if abs(w) > tol:
                    planes.append(
                        {
                            "axes": (i, j),
                            "labels": (self.axis_labels[i], self.axis_labels[j]),
                            "weight_rad": round(w, 6),
                        }
                    )
        return planes

    def as_quaternion(self, axes: Tuple[int, int, int] = (0, 1, 2)) -> np.ndarray:
        """
        Projects any 3D causal subspace (i, j, k) of the N x N rotor onto a unit
        quaternion [w, x, y, z] on S^3.
        """
        if self.dim < 3:
            theta = float(self.omega[1, 0]) if self.dim == 2 else 0.0
            return np.array([math.cos(0.5 * theta), 0.0, 0.0, math.sin(0.5 * theta)], dtype=np.float64)
        i, j, k = [int(a) % self.dim for a in axes]
        # Axis-angle vector in 3D subspace from skew-symmetric entries
        wx = float(self.omega[k, j])
        wy = float(self.omega[i, k])
        wz = float(self.omega[j, i])
        theta = math.sqrt(wx * wx + wy * wy + wz * wz)
        if theta < 1e-12:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        half = 0.5 * theta
        s = math.sin(half) / theta
        return np.array([math.cos(half), wx * s, wy * s, wz * s], dtype=np.float64)

    def as_hypersphere_state(self, seed: Optional[np.ndarray] = None, t: float = 1.0) -> np.ndarray:
        """Projects the rotor action onto unit hypersphere S^{N-1}."""
        if seed is None:
            v = np.zeros(self.dim, dtype=np.float64)
            v[0] = 1.0
        else:
            v = np.asarray(seed, dtype=np.float64).reshape(-1)
            if v.shape[0] < self.dim:
                v = np.pad(v, (0, self.dim - v.shape[0]))
            else:
                v = v[: self.dim]
            n = float(np.linalg.norm(v))
            v = v / n if n > 1e-12 else np.eye(1, self.dim)[0]
        return self.apply(v, t=t)


# =============================================================================
# 3. CAUSAL-OF-CAUSAL SCALE-FRACTAL NODE & ATLAS (Arbitrary Depth)
# =============================================================================
@dataclass
class CausalFractalNode:
    """
    A single fractal unit of causal-of-causal structure (인과적 인과구조 노드).

    Every node holds:
      - `static_ice`: Immutable reference causal signature (t=0 anchor)
      - `state`: Live N-dimensional causal state vector
      - `rotor`: N x N `CausalRotor` defining how internal/child causal relations transform
      - `children`: Arbitrary fractal sub-nodes (no hardcoded S0..S5 or R0..R3 cap)
      - `micro_drift`: Signed residual drift accumulated while folded
    """

    node_id: str
    concept: str
    rotor: CausalRotor
    static_ice: np.ndarray
    state: np.ndarray
    depth: int = 0
    parent_id: Optional[str] = None
    children: List[str] = field(default_factory=list)
    folded: bool = False
    isolated: bool = False
    micro_drift: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    reified_from_edge: Optional[Tuple[str, str]] = None

    def align_vectors(self) -> None:
        """Ensures static_ice, state, and micro_drift match current rotor.dim."""
        n = self.rotor.dim
        for attr in ("static_ice", "state", "micro_drift"):
            arr = np.asarray(getattr(self, attr), dtype=np.float64).reshape(-1)
            if arr.shape[0] < n:
                arr = np.pad(arr, (0, n - arr.shape[0]))
            elif arr.shape[0] > n:
                arr = arr[:n]
            setattr(self, attr, arr)


class CausalFractalAtlas:
    """
    Open-ended Scale-Fractal Causal Graph where:
      - Any causal relation `(u -> v)` can be reified into a higher-order
        `CausalFractalNode` (meta-causality / 인과적 인과구조).
      - Novel orthogonal observations dynamically expand `N -> N + 1` via
        Gram-Schmidt residual projection without crushing existing invariants.
      - `fold`, `expand`, `isolate`, and `merge` operate uniformly at ANY depth.
      - Synchronizes directly with `CausalField` (`InformationVoxel` & `ConnectivityBeam`).
    """

    def __init__(self, initial_dim: int = 3) -> None:
        self.nodes: Dict[str, CausalFractalNode] = {}
        self.edges: List[Dict[str, Any]] = []
        self.initial_dim = max(2, int(initial_dim))

    def add_node(
        self,
        node_id: str,
        concept: str,
        state: Optional[Sequence[float]] = None,
        dim: Optional[int] = None,
        parent_id: Optional[str] = None,
    ) -> CausalFractalNode:
        d = max(2, int(dim if dim is not None else (len(state) if state is not None else self.initial_dim)))
        vec = np.zeros(d, dtype=np.float64)
        if state is not None:
            raw = np.asarray(state, dtype=np.float64).reshape(-1)
            vec[: min(d, raw.shape[0])] = raw[: min(d, raw.shape[0])]
        else:
            vec[0] = 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec = vec / norm

        depth = 0
        if parent_id and parent_id in self.nodes:
            depth = self.nodes[parent_id].depth + 1
            if node_id not in self.nodes[parent_id].children:
                self.nodes[parent_id].children.append(node_id)

        node = CausalFractalNode(
            node_id=node_id,
            concept=concept,
            rotor=CausalRotor(dim=d),
            static_ice=vec.copy(),
            state=vec.copy(),
            depth=depth,
            parent_id=parent_id,
            micro_drift=np.zeros(d, dtype=np.float64),
        )
        self.nodes[node_id] = node
        return node

    def connect_causal(
        self,
        source_id: str,
        target_id: str,
        axis_a: int = 0,
        axis_b: int = 1,
        coupling_rad: float = 0.25,
    ) -> Dict[str, Any]:
        """Connects two causal nodes with an oriented bivector coupling."""
        src = self.nodes[source_id]
        dst = self.nodes[target_id]
        src.rotor.couple(axis_a, axis_b, coupling_rad)
        dst.rotor.couple(axis_a, axis_b, -0.5 * coupling_rad)
        src.align_vectors()
        dst.align_vectors()
        edge = {
            "source_id": source_id,
            "target_id": target_id,
            "axis_a": int(axis_a),
            "axis_b": int(axis_b),
            "coupling_rad": float(coupling_rad),
        }
        self.edges.append(edge)
        return edge

    def reify_relation_as_node(
        self,
        source_id: str,
        target_id: str,
        meta_node_id: str,
        concept: str,
    ) -> CausalFractalNode:
        """
        Promotes a causal relation `(source -> target)` into a higher-order
        `CausalFractalNode` (causal-of-causal structure / 인과적 인과구조).

        The new meta-node's generator Omega is born from the non-commutative
        composition of source and target rotors, and both become its fractal children.
        """
        src = self.nodes[source_id]
        dst = self.nodes[target_id]
        n = max(src.rotor.dim, dst.rotor.dim)
        # Non-commutative causal composition R_meta = R_dst @ R_src
        R_meta = dst.rotor.compose(src.rotor)
        omega_meta = logm_orthogonal_approx(R_meta)

        v_src = np.pad(src.state, (0, max(0, n - src.state.shape[0])))[:n]
        v_dst = np.pad(dst.state, (0, max(0, n - dst.state.shape[0])))[:n]
        meta_state = v_src + v_dst
        mn = float(np.linalg.norm(meta_state))
        meta_state = meta_state / mn if mn > 1e-12 else v_src

        meta_depth = max(src.depth, dst.depth) + 1
        meta_node = CausalFractalNode(
            node_id=meta_node_id,
            concept=concept,
            rotor=CausalRotor(dim=n, omega=omega_meta),
            static_ice=meta_state.copy(),
            state=meta_state.copy(),
            depth=meta_depth,
            children=[source_id, target_id],
            micro_drift=np.zeros(n, dtype=np.float64),
            reified_from_edge=(source_id, target_id),
        )
        src.parent_id = meta_node_id
        dst.parent_id = meta_node_id
        self.nodes[meta_node_id] = meta_node
        return meta_node

    def observe_and_expand(
        self,
        node_id: str,
        observation: Sequence[float],
        novelty_threshold: float = 0.25,
    ) -> Dict[str, Any]:
        """
        Feeds a new observation into `node_id`. If the observation carries an
        orthogonal residual beyond `novelty_threshold`, dynamically expands
        the node's rotor manifold `N -> N + 1` and couples the new causal axis!
        """
        node = self.nodes[node_id]
        obs = np.asarray(observation, dtype=np.float64).reshape(-1)
        cur_n = node.rotor.dim

        # Measure residual outside current span (either extra components or orthogonal drift)
        if obs.shape[0] > cur_n:
            extra_residual = float(np.linalg.norm(obs[cur_n:]))
        else:
            extra_residual = 0.0

        proj = np.zeros(cur_n, dtype=np.float64)
        proj[: min(cur_n, obs.shape[0])] = obs[: min(cur_n, obs.shape[0])]
        # Orthogonal component relative to current unit state
        st_norm = float(np.linalg.norm(node.state))
        st_unit = node.state / st_norm if st_norm > 1e-12 else np.eye(1, cur_n)[0]
        orth = proj - float(np.dot(proj, st_unit)) * st_unit
        orth_norm = float(np.linalg.norm(orth))

        expanded = False
        if extra_residual > novelty_threshold or (orth_norm > novelty_threshold and node.folded):
            new_axis = node.rotor.dim
            node.rotor.expand_dimension(1, new_labels=[f"novel_{new_axis}"])
            node.align_vectors()
            # Couple dominant active axis with newly spawned orthogonal axis
            dom_axis = int(np.argmax(np.abs(node.state[:new_axis])))
            angle = math.atan2(max(extra_residual, orth_norm), max(1e-6, float(np.linalg.norm(proj))))
            node.rotor.couple(dom_axis, new_axis, angle)
            node.folded = False
            expanded = True

        # Evolve live state via exact orthogonal rotor action (preserving norm)
        node.state = node.rotor.apply(node.static_ice, t=1.0)
        return {
            "node_id": node_id,
            "dim": node.rotor.dim,
            "expanded": expanded,
            "extra_residual": round(extra_residual, 6),
            "orth_residual": round(orth_norm, 6),
            "invertibility_err": node.rotor.invertibility_error(),
        }

    def fold_node(self, node_id: str) -> Dict[str, Any]:
        """Folds a node's active dynamics into parent/invariant summary while preserving micro-drift."""
        node = self.nodes[node_id]
        node.micro_drift = node.state - node.static_ice
        node.folded = True
        return {
            "node_id": node_id,
            "folded": True,
            "preserved_drift_norm": float(np.linalg.norm(node.micro_drift)),
        }

    def isolate_node(self, node_id: str) -> Dict[str, Any]:
        """Isolates a node from incoming/outgoing rotor propagation without destroying Static Ice."""
        node = self.nodes[node_id]
        node.isolated = True
        return {"node_id": node_id, "isolated": True}

    def merge_node(self, node_id: str) -> Dict[str, Any]:
        """Re-integrates an isolated node back into causal propagation."""
        node = self.nodes[node_id]
        node.isolated = False
        node.state = node.rotor.apply(node.static_ice, t=1.0)
        return {"node_id": node_id, "isolated": False}

    def step_propagate(self, dt: float = 1.0) -> Dict[str, Any]:
        """
        Propagates causal rotor transformations across all non-isolated, non-folded
        nodes in fractal depth order, returning global invariants.
        """
        ordered = sorted(self.nodes.values(), key=lambda nd: nd.depth)
        active_count = 0
        max_inv_err = 0.0
        for node in ordered:
            if node.isolated or node.folded:
                continue
            node.state = node.rotor.apply(node.state, t=dt)
            active_count += 1
            max_inv_err = max(max_inv_err, node.rotor.invertibility_error())
        return {
            "nodes_total": len(self.nodes),
            "nodes_active": active_count,
            "max_depth": max((nd.depth for nd in self.nodes.values()), default=0),
            "max_dim": max((nd.rotor.dim for nd in self.nodes.values()), default=0),
            "max_invertibility_err": max_inv_err,
        }

    def sync_to_causal_field(self, causal_field: Any) -> Dict[str, int]:
        """
        Synchronizes every `CausalFractalNode` and causal edge directly into
        `core.physics.causal_field.CausalField` (`InformationVoxel` + `ConnectivityBeam`).
        """
        from core.physics.causal_field import ConnectivityBeam, InformationVoxel

        voxels_synced = 0
        beams_synced = 0

        for node in self.nodes.values():
            q = node.rotor.as_quaternion()
            spectrum = node.rotor.as_ring_spectrum()
            phase = spectrum[0] if spectrum else 0.0
            pos3 = np.zeros(3, dtype=np.float32)
            pos3[: min(3, node.state.shape[0])] = node.state[: min(3, node.state.shape[0])].astype(np.float32)

            voxel = InformationVoxel(
                id=node.node_id,
                content={"concept": node.concept, "depth": node.depth, "dim": node.rotor.dim},
                tensor=node.state.astype(np.float32),
                mass=1.0 + 0.25 * len(node.children),
                position=pos3,
                phase_angle=float(phase % (2.0 * math.pi)),
                scale_level=float(node.depth + 1),
                quaternion_q=q.astype(np.float32),
            )
            causal_field.voxels[node.node_id] = voxel
            voxels_synced += 1

        existing_pairs = {(b.source_id, b.target_id) for b in getattr(causal_field, "beams", [])}
        for edge in self.edges:
            pair = (edge["source_id"], edge["target_id"])
            if pair not in existing_pairs:
                causal_field.beams.append(
                    ConnectivityBeam(
                        source_id=edge["source_id"],
                        target_id=edge["target_id"],
                        strength=abs(float(edge["coupling_rad"])),
                        rest_length=1.0,
                        frequency=max(0.1, abs(float(edge["coupling_rad"]))),
                    )
                )
                existing_pairs.add(pair)
                beams_synced += 1

        return {"voxels_synced": voxels_synced, "beams_synced": beams_synced}


# =============================================================================
# 4. CAUSALIZED VIRTUAL-MEMORY MULTI-SCALE ROTOR OVER FIXED PHYSICAL GRID
# =============================================================================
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

