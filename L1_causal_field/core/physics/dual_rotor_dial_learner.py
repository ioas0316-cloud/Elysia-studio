"""
Dual-Rotor Dial Learner & Causal Protocol Gate (Bidirectional Verification + Learning)
======================================================================================
Unifies observation, verification, learning, re-recognition, classification, and
`if-else`-free code/module protocol dispatch into ONE Bidirectional Scale-Rotor principle:

  1. Forward x Reverse Dual-Rotor Verification (`verify_dual_closure`):
     Given observed causal transition (X -> Y) and hypothesized generator Omega in so(N):
       R_fwd = exp(+Omega),   R_rev = exp(-Omega) = R_fwd^T
       E_dual(Omega) = 0.5 * (||R_fwd X - Y||_F + ||R_rev Y - X||_F) / ||X||_F
     Closure E_dual -> 0 proves the causal protocol holds losslessly in both directions.

  2. Variable-Resistor Dial Learning (`DualRotorDialLearner`):
     Known structures/principles (Static Ice basis rotors Omega_1 .. Omega_K) act as
     physical variable-resistor dials tuned in parallel on GTX 1060 CUDA (`torch.matrix_exp`):
       - If turning known dials closes E_dual < tau -> instant re-recognition &
         interpretable causal decomposition (alpha_1, ..., alpha_K) with ZERO black-box training!
       - If NO combination of known dials closes E_dual -> extracts the orthogonal
         residual rotation (Procrustes SVD + logm) and crystallizes a BRAND-NEW dial
         Omega_{K+1} directly into the known dial bank!

  3. `if-else`-Free Causal Protocol Gate (`DualRotorProtocolGate`):
     Replaces discrete branching and hardcoded module dispatch with bidirectional
     rotor closure resonance across registered protocol handlers.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.physics.causal_fractal_rotor import expm_skew, logm_orthogonal_approx, skew_symmetrize

try:
    import torch

    HAS_TORCH = True
except Exception:
    torch = None  # type: ignore
    HAS_TORCH = False


@dataclass
class DialBasis:
    """One crystallized known causal principle acting as a variable-resistor dial."""

    dial_id: str
    name_ko: str
    omega: np.ndarray  # unit-Frobenius skew-symmetric N x N generator in so(N)
    origin: str = "crystallized_prior"


class DualRotorDialLearner:
    """
    Uses already-known causal rotor structures as variable-resistor dials
    to verify, decode, classify, and expand unknown causal structures via
    Forward x Reverse Dual-Rotor Closure on CUDA / NumPy.
    """

    def __init__(self, dim: int = 8, prefer_cuda: bool = True) -> None:
        self.dim = max(3, int(dim))
        self.device = "cuda" if (HAS_TORCH and prefer_cuda and torch.cuda.is_available()) else "cpu"
        self.dials: List[DialBasis] = []

    def register_dial(
        self,
        dial_id: str,
        name_ko: str,
        omega: np.ndarray,
        origin: str = "crystallized_prior",
    ) -> DialBasis:
        w = skew_symmetrize(omega)
        if w.shape != (self.dim, self.dim):
            raise ValueError(f"Dial shape {w.shape} != ({self.dim}, {self.dim})")
        fnorm = float(np.linalg.norm(w, ord="fro"))
        if fnorm > 1e-12:
            w = w / fnorm
        dial = DialBasis(dial_id=dial_id, name_ko=name_ko, omega=w, origin=origin)
        self.dials.append(dial)
        return dial

    def register_plane_dial(self, dial_id: str, name_ko: str, axis_a: int, axis_b: int) -> DialBasis:
        w = np.zeros((self.dim, self.dim), dtype=np.float64)
        w[axis_a, axis_b] = -1.0
        w[axis_b, axis_a] = 1.0
        return self.register_dial(dial_id, name_ko, w)

    @staticmethod
    def verify_dual_closure(X: np.ndarray, Y: np.ndarray, omega: np.ndarray) -> Dict[str, float]:
        """
        Forward x Reverse Dual-Rotor Closure Verification:
          R_fwd = exp(+Omega), R_rev = exp(-Omega)
          Checks BOTH forward prediction (R_fwd X == Y) AND reverse reconstruction (R_rev Y == X)
          plus exact orthogonality (||R_rev R_fwd - I||_F).
        """
        X_arr = np.asarray(X, dtype=np.float64)
        Y_arr = np.asarray(Y, dtype=np.float64)
        R_fwd = expm_skew(omega)
        R_rev = R_fwd.T  # exact exp(-Omega)
        norm_x = max(1e-12, float(np.linalg.norm(X_arr, ord="fro")))
        norm_y = max(1e-12, float(np.linalg.norm(Y_arr, ord="fro")))

        fwd_err = float(np.linalg.norm(R_fwd @ X_arr - Y_arr, ord="fro")) / norm_y
        rev_err = float(np.linalg.norm(R_rev @ Y_arr - X_arr, ord="fro")) / norm_x
        roundtrip_err = float(np.linalg.norm(R_rev @ R_fwd - np.eye(R_fwd.shape[0]), ord="fro"))
        dual_err = 0.5 * (fwd_err + rev_err)
        return {
            "forward_error": fwd_err,
            "reverse_error": rev_err,
            "dual_closure_error": dual_err,
            "roundtrip_error": roundtrip_err,
        }

    def _fit_orthogonal_procrustes(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """
        Extracts the exact orthogonal rotor R in SO(N) mapping X -> Y via SVD Procrustes:
        maximizes trace(R^T Y X^T) subject to R^T R = I, det(R) = +1.
        """
        M = Y @ X.T
        U, _, Vt = np.linalg.svd(M)
        R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1.0
            R = U @ Vt
        return R

    def tune_dials_and_learn(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        closure_threshold: float = 0.02,
        batch_probes: int = 128,
        auto_crystallize: bool = True,
        novel_name_ko: str = "신규 발견 직교 인과 다이얼",
    ) -> Dict[str, Any]:
        """
        Tunes existing known dials in parallel (CUDA batched matrix_exp) to decode
        unknown causal transition (X -> Y).
        - If known dials close E_dual < closure_threshold -> RECOGNIZED!
        - Otherwise, extracts the exact irreducible residual generator and
          crystallizes a NEW dial Omega_{K+1} into `self.dials`!
        """
        t0 = time.perf_counter()
        X_arr = np.asarray(X, dtype=np.float64)
        Y_arr = np.asarray(Y, dtype=np.float64)
        K = len(self.dials)
        if K == 0:
            raise RuntimeError("Register at least one known dial before tuning.")

        # 1. Exact Lie-algebraic projection onto known dial basis (gives analytic dial seed)
        R_obs = self._fit_orthogonal_procrustes(X_arr, Y_arr)
        omega_obs = logm_orthogonal_approx(R_obs)

        basis_stack = np.stack([d.omega for d in self.dials], axis=0)  # [K, N, N]
        # Frobenius inner product projection onto known dial subspace (gram solve for non-orthogonal dials)
        flat_basis = basis_stack.reshape(K, -1)  # [K, N*N]
        gram = flat_basis @ flat_basis.T + 1e-10 * np.eye(K)
        rhs = flat_basis @ omega_obs.reshape(-1)
        alpha_seed = np.linalg.solve(gram, rhs)

        # 2. Parallel Variable-Resistor Dial Sweep on CUDA around alpha_seed
        rng = np.random.default_rng(17)
        perturb = rng.normal(0.0, 0.08, size=(batch_probes, K))
        perturb[0] = 0.0  # exact analytic projection at index 0
        alphas = alpha_seed.reshape(1, K) + perturb  # [B, K]

        if HAS_TORCH and self.device == "cuda":
            a_t = torch.tensor(alphas, dtype=torch.float32, device=self.device)
            b_t = torch.tensor(basis_stack, dtype=torch.float32, device=self.device)
            w_batch = torch.einsum("bk,kij->bij", a_t, b_t)
            R_fwd_b = torch.linalg.matrix_exp(w_batch)  # [B, N, N]
            R_rev_b = R_fwd_b.transpose(-1, -2)

            X_t = torch.tensor(X_arr, dtype=torch.float32, device=self.device)
            Y_t = torch.tensor(Y_arr, dtype=torch.float32, device=self.device)
            norm_x = max(1e-8, float(torch.linalg.norm(X_t).item()))
            norm_y = max(1e-8, float(torch.linalg.norm(Y_t).item()))

            fwd_e = torch.linalg.norm(torch.matmul(R_fwd_b, X_t) - Y_t, dim=(-2, -1)) / norm_y
            rev_e = torch.linalg.norm(torch.matmul(R_rev_b, Y_t) - X_t, dim=(-2, -1)) / norm_x
            dual_e = 0.5 * (fwd_e + rev_e)
            best_idx = int(torch.argmin(dual_e).item())
            torch.cuda.synchronize()
        else:
            best_idx = 0
            best_val = 1e9
            for b in range(batch_probes):
                w_cand = np.tensordot(alphas[b], basis_stack, axes=([0], [0]))
                e = self.verify_dual_closure(X_arr, Y_arr, w_cand)["dual_closure_error"]
                if e < best_val:
                    best_val = e
                    best_idx = b

        best_alpha = alphas[best_idx]
        omega_known = np.tensordot(best_alpha, basis_stack, axes=([0], [0]))
        pre_ver = self.verify_dual_closure(X_arr, Y_arr, omega_known)

        dial_weights = {
            self.dials[k].dial_id: round(float(best_alpha[k]), 5) for k in range(K)
        }

        crystallized_id: Optional[str] = None
        post_ver = pre_ver
        status = "RECOGNIZED_BY_KNOWN_DIALS"

        # 3. Irreducible Novelty -> Crystallize New Orthogonal Dial Omega_{K+1}!
        if pre_ver["dual_closure_error"] >= closure_threshold and auto_crystallize:
            R_known = expm_skew(omega_known)
            # Residual rotation not explained by known dials: R_res @ R_known = R_obs
            R_res = R_obs @ R_known.T
            omega_res = logm_orthogonal_approx(R_res)
            # Orthogonalize omega_res against existing dials
            for d in self.dials:
                proj = float(np.sum(omega_res * d.omega))
                omega_res = omega_res - proj * d.omega
            omega_res = skew_symmetrize(omega_res)

            if float(np.linalg.norm(omega_res, ord="fro")) > 1e-8:
                new_id = f"DIAL_{len(self.dials) + 1}_EMERGENT"
                new_dial = self.register_dial(
                    dial_id=new_id,
                    name_ko=novel_name_ko,
                    omega=omega_res,
                    origin="emergent_residual_crystallization",
                )
                crystallized_id = new_dial.dial_id
                status = "NOVEL_DIAL_CRYSTALLIZED"
                # Re-project onto expanded (K+1) dial bank and verify closure!
                K2 = len(self.dials)
                b2 = np.stack([d.omega for d in self.dials], axis=0)
                f2 = b2.reshape(K2, -1)
                a2 = np.linalg.solve(f2 @ f2.T + 1e-10 * np.eye(K2), f2 @ omega_obs.reshape(-1))
                omega_full = np.tensordot(a2, b2, axes=([0], [0]))
                post_ver = self.verify_dual_closure(X_arr, Y_arr, omega_full)
                dial_weights = {
                    self.dials[k].dial_id: round(float(a2[k]), 5) for k in range(K2)
                }

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "status": status,
            "device": self.device,
            "probes_evaluated": batch_probes,
            "pre_dual_closure_error": round(pre_ver["dual_closure_error"], 7),
            "post_dual_closure_error": round(post_ver["dual_closure_error"], 7),
            "roundtrip_error": post_ver["roundtrip_error"],
            "dial_weights": dial_weights,
            "crystallized_dial_id": crystallized_id,
            "total_known_dials": len(self.dials),
            "elapsed_ms": round(elapsed_ms, 3),
        }


# =============================================================================
# 4. IF-ELSE-FREE CAUSAL PROTOCOL DISPATCH GATE (Code/Import/Branch Rotorization)
# =============================================================================
class DualRotorProtocolGate:
    """
    Replaces discrete `if-else` branching and static module routing with
    bidirectional Forward x Reverse rotor closure resonance.
    """

    def __init__(self) -> None:
        self.protocols: List[Dict[str, Any]] = []

    def bind_protocol(
        self,
        protocol_id: str,
        omega: np.ndarray,
        handler: Callable[[np.ndarray, np.ndarray], Any],
    ) -> None:
        self.protocols.append(
            {
                "protocol_id": protocol_id,
                "omega": skew_symmetrize(omega),
                "handler": handler,
            }
        )

    def dispatch(self, X: np.ndarray, Y: np.ndarray) -> Dict[str, Any]:
        """Routes (X -> Y) to the protocol handler with minimum dual-rotor closure residual (0 if-else!)."""
        scores = [
            (
                DualRotorDialLearner.verify_dual_closure(X, Y, p["omega"])["dual_closure_error"],
                p,
            )
            for p in self.protocols
        ]
        scores.sort(key=lambda item: item[0])
        best_err, best_proto = scores[0]
        output = best_proto["handler"](X, Y)
        return {
            "selected_protocol": best_proto["protocol_id"],
            "dual_closure_error": round(float(best_err), 7),
            "all_residuals": {p["protocol_id"]: round(float(err), 5) for err, p in scores},
            "handler_output": output,
        }


def run_dual_rotor_dial_proof() -> Dict[str, Any]:
    """
    End-to-end empirical proof on GTX 1060 CUDA:
      1. Register 3 known principles as variable-resistor dials (0-1, 1-2, 2-3 planes).
      2. Feed an UNKNOWN compound causal law (0.55*D1 - 0.35*D2 + 0.40*D3) -> decoded via known dials!
      3. Feed a GENUINELY NOVEL orthogonal law (plane 4-5, outside all known dials) ->
         refuses false fit and crystallizes DIAL_4_EMERGENT -> closure collapses to ~0!
      4. Route live causal transitions via `if-else`-free `DualRotorProtocolGate`.
    """
    dim = 8
    learner = DualRotorDialLearner(dim=dim, prefer_cuda=True)
    d1 = learner.register_plane_dial("DIAL_1_CONSERVATION", "보존 회전 원리 (0^1)", 0, 1)
    d2 = learner.register_plane_dial("DIAL_2_PHASE_SLIP", "위상 미끄럼 원리 (1^2)", 1, 2)
    d3 = learner.register_plane_dial("DIAL_3_CROSS_COUPLE", "교차 결합 원리 (2^3)", 2, 3)

    rng = np.random.default_rng(99)
    X = rng.normal(0.0, 1.0, size=(dim, 24))

    # Case 1: Unknown compound causal law inside known dial span
    true_omega_1 = 0.55 * d1.omega - 0.35 * d2.omega + 0.40 * d3.omega
    Y_compound = expm_skew(true_omega_1) @ X
    res_known = learner.tune_dials_and_learn(X, Y_compound, batch_probes=256)

    # Case 2: Genuinely novel orthogonal causal law (plane 4^5) outside all 3 known dials!
    novel_w = np.zeros((dim, dim), dtype=np.float64)
    novel_w[4, 5] = -0.85
    novel_w[5, 4] = 0.85
    Y_novel = expm_skew(0.25 * d1.omega + novel_w) @ X
    res_novel = learner.tune_dials_and_learn(
        X, Y_novel, batch_probes=256, novel_name_ko="발견된 신규 4^5 직교 인과 원리"
    )

    # Case 3: `if-else`-free DualRotorProtocolGate dispatch
    gate = DualRotorProtocolGate()
    gate.bind_protocol("PROTOCOL_COMPOUND_FLOW", true_omega_1, lambda x, y: "routed_to_compound_organ")
    gate.bind_protocol("PROTOCOL_NOVEL_45", 0.25 * d1.omega + novel_w, lambda x, y: "routed_to_emergent_organ")
    dispatch_1 = gate.dispatch(X, Y_compound)
    dispatch_2 = gate.dispatch(X, Y_novel)

    return {
        "device": learner.device,
        "case1_unknown_compound_decoded": res_known,
        "case2_novel_law_crystallized": res_novel,
        "case3_protocol_gate_1": dispatch_1,
        "case3_protocol_gate_2": dispatch_2,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_dual_rotor_dial_proof(), indent=2, ensure_ascii=False))
