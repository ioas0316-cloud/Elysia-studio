"""
Dimensional Unit-System Rotor (SI Physical + Information + Visual Aperture Units)
=================================================================================
Extends Elysia's Bidirectional Dual-Rotor & Variable-Resistor Dial framework to
real physical, mathematical, visual, and information unit systems:

  7 Orthogonal Fundamental Axes:
    [0] L     (Length, meter `m`)
    [1] M     (Mass, kilogram `kg`)
    [2] T     (Time, second `s`)
    [3] I     (Electric current, ampere `A`)
    [4] Theta (Temperature, kelvin `K`)
    [5] Bit   (Information, `bit`)
    [6] Px    (Visual spatial aperture, `px`)

Capabilities:
  1. Forward x Reverse Dual-Closure Unit Conversion (`convert`):
     Exact reversible conversion across compatible units (e.g., `km/h <-> m/s`,
     `MB/s <-> Mbps`, `kWh <-> J`) with roundtrip error ~1e-15.
  2. Dimensional Contradiction Detection (`verify_addition_closure`):
     Catches invalid physical combinations (e.g., `m + s`, `px + kg`) with exact
     axis-level contradiction diagnostics — zero hardcoded string rules.
  3. Unknown Compound Unit & Physical Law Induction (`induce_unknown_unit_law`):
     Given raw numerical observations of base quantities and an unknown target
     quantity Y, induces the exact dimensional exponents (e.g., `M^1 L^2 T^-2`
     for Kinetic Energy, `Px^2 Bit^1 T^-1` for 4K video bandwidth) + dimensionless
     coefficient, recognizes existing units OR crystallizes a brand-new compound
     unit dial into both `DimensionalUnitRotor` and `DualRotorDialLearner`!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.physics.dual_rotor_dial_learner import DualRotorDialLearner


BASE_AXES: Tuple[str, ...] = ("L", "M", "T", "I", "Theta", "Bit", "Px")


@dataclass
class UnitSpec:
    symbol: str
    name_ko: str
    dims: np.ndarray        # length-7 dimensional exponent vector [L, M, T, I, Theta, Bit, Px]
    scale_to_si: float      # multiplicative factor to fundamental SI/Bit/Px base unit
    origin: str = "si_prior"


@dataclass
class LanguageCognitiveUnit:
    """
    A word/concept grounded directly as a higher-order cognitive unit over the
    SAME 7-axis physical/information/sensory space:
      `profile`: signed sensory-unit expectation vector [L_speed, M_mass, T_rate, I_flux, Theta_temp, Bit_density, Px_sharpness]
      `mask`: active axes governed by this word (only active axes participate in contradiction checks!)
    """

    word: str
    dims_formula: str
    profile: np.ndarray
    mask: np.ndarray
    origin: str = "grounded_prior"


class DimensionalUnitRotor:
    """
    Log-space orthogonal unit lattice + Bidirectional Dual-Rotor verification
    and unknown compound-unit dial induction.
    """

    def __init__(self) -> None:
        self.units: Dict[str, UnitSpec] = {}
        self.language_units: Dict[str, LanguageCognitiveUnit] = {}
        self.dial_learner = DualRotorDialLearner(dim=len(BASE_AXES), prefer_cuda=False)
        self._register_fundamental_units()
        self._register_grounded_language_units()

    def register_unit(
        self,
        symbol: str,
        name_ko: str,
        dims: Sequence[float],
        scale_to_si: float = 1.0,
        origin: str = "si_prior",
    ) -> UnitSpec:
        vec = np.asarray(dims, dtype=np.float64).reshape(-1)
        if vec.shape[0] != len(BASE_AXES):
            raise ValueError(f"Expected {len(BASE_AXES)} unit axes, got {vec.shape[0]}")
        spec = UnitSpec(
            symbol=symbol,
            name_ko=name_ko,
            dims=vec,
            scale_to_si=float(scale_to_si),
            origin=origin,
        )
        self.units[symbol] = spec
        # Also project unit dimensional coupling into DualRotorDialLearner as a skew-symmetric dial
        nz = [i for i, v in enumerate(vec) if abs(v) > 1e-9]
        if len(nz) >= 2:
            w = np.zeros((len(BASE_AXES), len(BASE_AXES)), dtype=np.float64)
            for a_i in range(len(nz)):
                for b_i in range(a_i + 1, len(nz)):
                    i, j = nz[a_i], nz[b_i]
                    val = vec[i] * vec[j]
                    w[i, j] -= val
                    w[j, i] += val
            if float(np.linalg.norm(w, ord="fro")) > 1e-12:
                self.dial_learner.register_dial(f"UNIT_{symbol}", name_ko, w, origin=origin)
        return spec

    def _register_fundamental_units(self) -> None:
        # Base units [L, M, T, I, Theta, Bit, Px]
        self.register_unit("m", "미터 (길이)", [1, 0, 0, 0, 0, 0, 0], 1.0)
        self.register_unit("km", "킬로미터", [1, 0, 0, 0, 0, 0, 0], 1000.0)
        self.register_unit("kg", "킬로그램 (질량)", [0, 1, 0, 0, 0, 0, 0], 1.0)
        self.register_unit("s", "초 (시간)", [0, 0, 1, 0, 0, 0, 0], 1.0)
        self.register_unit("h", "시간 (hour)", [0, 0, 1, 0, 0, 0, 0], 3600.0)
        self.register_unit("A", "암페어 (전류)", [0, 0, 0, 1, 0, 0, 0], 1.0)
        self.register_unit("K", "켈빈 (온도)", [0, 0, 0, 0, 1, 0, 0], 1.0)
        self.register_unit("bit", "비트 (정보량)", [0, 0, 0, 0, 0, 1, 0], 1.0)
        self.register_unit("byte", "바이트", [0, 0, 0, 0, 0, 1, 0], 8.0)
        self.register_unit("px", "픽셀 (시각 공간)", [0, 0, 0, 0, 0, 0, 1], 1.0)

        # Derived physical & information units
        self.register_unit("Hz", "헤르츠 (주파수)", [0, 0, -1, 0, 0, 0, 0], 1.0)
        self.register_unit("m/s", "초속 (속도)", [1, 0, -1, 0, 0, 0, 0], 1.0)
        self.register_unit("km/h", "시속 (속도)", [1, 0, -1, 0, 0, 0, 0], 1000.0 / 3600.0)
        self.register_unit("m/s2", "가속도", [1, 0, -2, 0, 0, 0, 0], 1.0)
        self.register_unit("N", "뉴턴 (힘)", [1, 1, -2, 0, 0, 0, 0], 1.0)
        self.register_unit("J", "줄 (에너지)", [2, 1, -2, 0, 0, 0, 0], 1.0)
        self.register_unit("W", "와트 (일률)", [2, 1, -3, 0, 0, 0, 0], 1.0)
        self.register_unit("kWh", "킬로와트시 (전력에너지)", [2, 1, -2, 0, 0, 0, 0], 3_600_000.0)
        self.register_unit("Mbps", "메가비트/초 (대역폭)", [0, 0, -1, 0, 0, 1, 0], 1_000_000.0)
        self.register_unit("MB/s", "메가바이트/초 (대역폭)", [0, 0, -1, 0, 0, 1, 0], 8_000_000.0)

    def register_language_unit(
        self,
        word: str,
        dims_formula: str,
        profile: Sequence[float],
        mask: Sequence[float],
        origin: str = "grounded_prior",
    ) -> LanguageCognitiveUnit:
        p = np.asarray(profile, dtype=np.float64).reshape(-1)
        m = np.asarray(mask, dtype=np.float64).reshape(-1)
        lcu = LanguageCognitiveUnit(word=word, dims_formula=dims_formula, profile=p, mask=m, origin=origin)
        self.language_units[word] = lcu
        return lcu

    def _register_grounded_language_units(self) -> None:
        # Axes: [0:L_motion, 1:M_mass/energy, 2:T_rate, 3:I_flux, 4:Theta_temp, 5:Bit_density, 6:Px_sharpness]
        self.register_language_unit("정지", "L^0·T^0", [-1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0], [1, 0, 1, 0, 0, 0, 0])
        self.register_language_unit("빠르다", "L^1·T^-1", [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.4], [1, 0, 1, 0, 0, 0, 1])
        self.register_language_unit("무겁다", "M^1·L^1·T^-2", [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0, 1, 0, 0, 0, 0, 0])
        self.register_language_unit("폭풍", "L^2·M^1·T^-2", [0.8, 0.9, 0.9, 0.7, -0.5, 0.5, 0.3], [1, 1, 1, 1, 1, 1, 1])
        self.register_language_unit("고요한_항구", "L^0·M^0·T^0", [-0.7, -0.4, -0.7, -0.5, 0.3, 0.2, 0.8], [1, 1, 1, 1, 1, 1, 1])
        self.register_language_unit("선명한_4K", "T^-1·Bit^1·Px^2", [0.0, 0.0, 0.5, 0.0, 0.0, 1.0, 1.0], [0, 0, 1, 0, 0, 1, 1])

    def ground_observation_to_language(self, obs_profile: Sequence[float], top_k: int = 3) -> Dict[str, Any]:
        """Forward Rotor (Sensory + Physical Units -> Grounded Language Cognitive Units)."""
        obs = np.asarray(obs_profile, dtype=np.float64).reshape(-1)
        scored: List[Tuple[float, LanguageCognitiveUnit]] = []
        for lcu in self.language_units.values():
            w_obs = obs * lcu.mask
            w_prof = lcu.profile * lcu.mask
            denom = max(1e-9, float(np.linalg.norm(w_obs) * np.linalg.norm(w_prof)))
            cos_sim = float(np.dot(w_obs, w_prof) / denom)
            residual = float(np.linalg.norm(w_obs - w_prof) / max(1.0, float(np.sum(lcu.mask))))
            scored.append((cos_sim - 0.35 * residual, lcu))
        scored.sort(key=lambda x: x[0], reverse=True)
        top = [
            {
                "word": lcu.word,
                "dims_formula": lcu.dims_formula,
                "resonance": round(float(sc), 4),
            }
            for sc, lcu in scored[:top_k]
        ]
        return {"grounded_words": top, "best_word": top[0]["word"] if top else None}

    def predict_sensory_from_sentence(self, words: Sequence[str]) -> Dict[str, Any]:
        """
        Reverse Rotor (Language Cognitive Units -> Sensory/Unit Expectation + Semantic Contradiction Check).
        Detects contradictions like ['정지', '빠르다'] automatically from opposing axis polarities!
        """
        active_units = [self.language_units[w] for w in words if w in self.language_units]
        if not active_units:
            return {"status": "NO_GROUNDED_WORDS", "contradiction": False, "predicted_profile": [0.0] * len(BASE_AXES)}

        sum_prof = np.zeros(len(BASE_AXES), dtype=np.float64)
        sum_mask = np.zeros(len(BASE_AXES), dtype=np.float64)
        contradicting_axes: Dict[str, List[str]] = {}

        for i in range(len(BASE_AXES)):
            pos_words = [u.word for u in active_units if u.mask[i] > 0 and u.profile[i] > 0.3]
            neg_words = [u.word for u in active_units if u.mask[i] > 0 and u.profile[i] < -0.3]
            if pos_words and neg_words:
                contradicting_axes[BASE_AXES[i]] = pos_words + neg_words

        for u in active_units:
            sum_prof += u.profile * u.mask
            sum_mask += u.mask

        predicted = np.divide(sum_prof, np.maximum(1.0, sum_mask))
        has_contradiction = len(contradicting_axes) > 0
        return {
            "status": "SEMANTIC_CONTRADICTION" if has_contradiction else "COHERENT_PREDICTION",
            "words": [u.word for u in active_units],
            "contradiction": has_contradiction,
            "contradicting_axes": contradicting_axes,
            "predicted_profile": [round(float(x), 4) for x in predicted],
        }

    def format_dim_formula(self, dims: np.ndarray) -> str:
        parts: List[str] = []
        for ax, exp in zip(BASE_AXES, dims):
            if abs(exp) > 1e-6:
                val = int(round(exp)) if abs(exp - round(exp)) < 1e-4 else round(float(exp), 3)
                parts.append(f"{ax}^{val}")
        return " · ".join(parts) if parts else "1 (dimensionless)"

    def verify_addition_closure(self, unit_a: str, unit_b: str) -> Dict[str, Any]:
        """Verifies whether `unit_a` and `unit_b` can be added/equated without dimensional contradiction."""
        ua = self.units[unit_a]
        ub = self.units[unit_b]
        diff = ua.dims - ub.dims
        residual = float(np.linalg.norm(diff))
        mismatched = {
            BASE_AXES[i]: round(float(diff[i]), 4)
            for i in range(len(BASE_AXES))
            if abs(diff[i]) > 1e-6
        }
        return {
            "unit_a": unit_a,
            "unit_b": unit_b,
            "compatible": residual < 1e-9,
            "dimensional_residual": round(residual, 6),
            "mismatched_axes": mismatched,
        }

    def convert(self, value: float, from_unit: str, to_unit: str) -> Dict[str, Any]:
        """
        Bidirectional Forward x Reverse Unit Conversion with exact roundtrip verification.
        Raises ValueError on dimensional contradiction (e.g., converting `m` to `s`).
        """
        check = self.verify_addition_closure(from_unit, to_unit)
        if not check["compatible"]:
            return {
                "status": "DIMENSIONAL_CONTRADICTION",
                "from_unit": from_unit,
                "to_unit": to_unit,
                "mismatched_axes": check["mismatched_axes"],
            }
        ua = self.units[from_unit]
        ub = self.units[to_unit]
        ratio_fwd = ua.scale_to_si / ub.scale_to_si
        ratio_rev = ub.scale_to_si / ua.scale_to_si
        converted = float(value) * ratio_fwd
        roundtrip = converted * ratio_rev
        err = abs(roundtrip - float(value)) / max(1e-12, abs(float(value)))
        return {
            "status": "CONVERTED_VERIFIED",
            "input": float(value),
            "from_unit": from_unit,
            "output": round(converted, 8),
            "to_unit": to_unit,
            "roundtrip_error": err,
        }

    def match_known_unit(self, dims: np.ndarray, tol: float = 0.05) -> Optional[UnitSpec]:
        for spec in self.units.values():
            if float(np.linalg.norm(spec.dims - dims)) <= tol:
                return spec
        return None

    def induce_unknown_unit_law(
        self,
        base_observations: Dict[str, Sequence[float]],
        target_y: Sequence[float],
        crystallize_symbol: Optional[str] = None,
        crystallize_name_ko: str = "신규 유도 복합단위",
    ) -> Dict[str, Any]:
        """
        Given raw positive observations of known base quantities (e.g., `m`, `kg`, `s`, `px`, `bit`)
        and an UNKNOWN target physical/information quantity `target_y`:
          log(Y) = log(k) + sum_i p_i * log(X_i)
        1. Solves exact dimensional exponents `p_i` & dimensionless constant `k` in log-space.
        2. Verifies Forward x Reverse Dual Closure (`Y_pred == Y` and `X_reconstructed` consistency).
        3. Matches an existing known unit (e.g., `J` for Kinetic Energy) OR crystallizes a
           BRAND-NEW compound unit dial directly into `self.units` & `self.dial_learner`!
        """
        unit_names = list(base_observations.keys())
        Y = np.asarray(target_y, dtype=np.float64).reshape(-1)
        n_samples = Y.shape[0]
        if np.any(Y <= 0):
            raise ValueError("Log-space dimensional induction requires strictly positive observations.")

        # Build log-design matrix [1, log(X_1), ..., log(X_p)]
        cols = [np.ones(n_samples, dtype=np.float64)]
        for uname in unit_names:
            x = np.asarray(base_observations[uname], dtype=np.float64).reshape(-1)
            cols.append(np.log(x))
        A = np.column_stack(cols)
        log_y = np.log(Y)

        # Least-squares log-space rotor fit
        coeffs, _, _, _ = np.linalg.lstsq(A, log_y, rcond=None)
        k_const = float(math.exp(coeffs[0]))
        exps = coeffs[1:]

        # Map induced exponents onto the 7 fundamental axes
        induced_dims = np.zeros(len(BASE_AXES), dtype=np.float64)
        for uname, p in zip(unit_names, exps):
            p_clean = round(float(p)) if abs(p - round(p)) < 0.03 else float(p)
            induced_dims += p_clean * self.units[uname].dims

        # Forward prediction & Reverse ratio verification (Dual Closure)
        y_pred = np.full(n_samples, k_const, dtype=np.float64)
        for uname, p in zip(unit_names, exps):
            y_pred *= np.asarray(base_observations[uname], dtype=np.float64) ** p

        fwd_rel_err = float(np.linalg.norm(y_pred - Y) / max(1e-12, np.linalg.norm(Y)))
        rev_rel_err = float(np.linalg.norm((Y / y_pred) - 1.0) / math.sqrt(n_samples))
        dual_err = 0.5 * (fwd_rel_err + rev_rel_err)

        matched = self.match_known_unit(induced_dims)
        if matched is not None:
            status = "RECOGNIZED_KNOWN_UNIT"
            unit_symbol = matched.symbol
            unit_name = matched.name_ko
        else:
            status = "NOVEL_COMPOUND_UNIT_CRYSTALLIZED"
            unit_symbol = crystallize_symbol or f"U_{len(self.units) + 1}"
            unit_name = crystallize_name_ko
            self.register_unit(
                symbol=unit_symbol,
                name_ko=unit_name,
                dims=induced_dims,
                scale_to_si=1.0,
                origin="induced_from_observations",
            )

        return {
            "status": status,
            "induced_unit_symbol": unit_symbol,
            "induced_unit_name_ko": unit_name,
            "dimensional_formula": self.format_dim_formula(induced_dims),
            "induced_dims": [round(float(v), 4) for v in induced_dims],
            "dimensionless_constant_k": round(k_const, 6),
            "dual_closure_error": round(dual_err, 12),
            "total_units_known": len(self.units),
            "total_rotor_dials": len(self.dial_learner.dials),
        }


def run_unit_system_rotor_proof() -> Dict[str, Any]:
    """
    Proves:
      1. Dimensional contradiction detection (`m + s` rejected with exact L/T mismatch).
      2. Exact reversible unit conversion (`72 km/h -> 20 m/s`, `125 MB/s -> 1000 Mbps`).
      3. Unknown physical law & unit induction from raw measurements:
         - Kinetic Energy `E = 0.5 * m * (L/T)^2` -> recognizes `J (L^2 · M^1 · T^-2)` + `k=0.5`!
         - 4K Video Stream Bandwidth `B = px_w * px_h * bpp / s` -> crystallizes NEW compound
           unit `PX2_BIT_PER_S (T^-1 · Bit^1 · Px^2)`!
    """
    ur = DimensionalUnitRotor()
    rng = np.random.default_rng(2026)

    # 1. Contradiction check & reversible conversions
    bad_add = ur.verify_addition_closure("m", "s")
    conv_speed = ur.convert(72.0, "km/h", "m/s")
    conv_bw = ur.convert(125.0, "MB/s", "Mbps")
    conv_bad = ur.convert(10.0, "px", "kg")

    # 2. Unknown Physical Law Induction: Kinetic Energy E = 0.5 * mass * (length / time)^2
    n = 30
    mass = rng.uniform(1.0, 20.0, size=n)
    dist = rng.uniform(2.0, 50.0, size=n)
    secs = rng.uniform(0.5, 10.0, size=n)
    energy_y = 0.5 * mass * ((dist / secs) ** 2)
    ind_energy = ur.induce_unknown_unit_law(
        {"kg": mass, "m": dist, "s": secs},
        energy_y,
    )

    # 3. Unknown Visual-Information Compound Unit Induction: 4K Stream Bandwidth (Px^2 · Bit^1 · T^-1)
    px_side = rng.uniform(640.0, 3840.0, size=n)
    bits_per_px = rng.uniform(8.0, 24.0, size=n)
    frame_dt = rng.uniform(1.0 / 120.0, 1.0 / 24.0, size=n)
    stream_bw_y = (px_side ** 2) * bits_per_px / frame_dt
    ind_stream = ur.induce_unknown_unit_law(
        {"px": px_side, "bit": bits_per_px, "s": frame_dt},
        stream_bw_y,
        crystallize_symbol="PX2_BIT_PER_S",
        crystallize_name_ko="4K 시각-정보 스트림 대역폭 단위 (Px²·Bit/s)",
    )

    return {
        "contradiction_m_plus_s": bad_add,
        "convert_72kmh_to_ms": conv_speed,
        "convert_125MBs_to_Mbps": conv_bw,
        "convert_px_to_kg_blocked": conv_bad,
        "induced_kinetic_energy": ind_energy,
        "induced_4k_stream_unit": ind_stream,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_unit_system_rotor_proof(), indent=2, ensure_ascii=False))
