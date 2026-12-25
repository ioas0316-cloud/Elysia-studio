from collections import deque
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

try:
    from core.physics.causal_field import InformationVoxel
except ImportError:  # pragma: no cover - alternate package import root
    from L1_causal_field.core.physics.causal_field import InformationVoxel


CONTAINMENT_ACTIONS = ("pass", "attenuate", "reflect", "inverse_cancel")
BOUNDARY_TYPES = ("static_occlusion", "dynamic_occlusion", "echo_shadow", "scale_limit")
BREATH_PHASES = ("exhale", "pause", "inhale")
LAYER_ORDER = ("L0", "L1", "L2", "L3", "L4", "L5")


@dataclass
class ScaleUnitRatio:
    """
    Existing physical/runtime units (s, m, B, frame) ARE the scale axes.
    Never flattened into a unitless scalar envelope.
    """
    dt_s: float = 1.0 / 60.0
    spatial_m: float = 1.0
    payload_bytes: int = 0
    frame_stride: int = 1
    phase_offset_rad: float = 0.0

    @property
    def frame_rate_hz(self) -> float:
        return float(1.0 / max(self.dt_s * max(1, self.frame_stride), 1e-6))

    @property
    def bytes_per_second(self) -> float:
        return float(self.payload_bytes / max(self.dt_s * max(1, self.frame_stride), 1e-6))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dt_s": round(float(self.dt_s), 6),
            "spatial_m": round(float(self.spatial_m), 4),
            "payload_bytes": int(self.payload_bytes),
            "frame_stride": int(self.frame_stride),
            "phase_offset_rad": round(float(self.phase_offset_rad), 5),
            "frame_rate_hz": round(self.frame_rate_hz, 3),
            "bytes_per_s": round(self.bytes_per_second, 1),
        }

    def add_axis_value(self, axis: str, a: float, unit_a: str, b: float, unit_b: str) -> float:
        """
        Real runtime unit boundary (NOT decorative metadata!):
        Refuses invalid cross-unit addition (e.g. 's' + 'm', 'B' + 'frame')
        using DimensionalQuantity from L1_causal_core.
        """
        from L1_causal_core.math_substrate.rotor_math import DimensionalQuantity, DimensionMismatchError
        if unit_a != unit_b:
            # Verify via DimensionalQuantity if both are registered SI units
            try:
                qa = DimensionalQuantity(a, unit=unit_a)
                qb = DimensionalQuantity(b, unit=unit_b)
                return float((qa + qb).base_value)
            except KeyError as exc:
                raise DimensionMismatchError(
                    f"Unit boundary blocked invalid mix on '{axis}': {unit_a} + {unit_b}"
                ) from exc
        return float(a + b)


@dataclass
class ScaleFrameContract:
    """
    Revised containment contract (docs/09 §3):
      - scale_unit_ratio: unit relationships across s, m, B, frame
      - containment_boundary: parent layer + boundary action
      - projection_contract: upward invariants & downward resolution rule
      - causal_witness: prior error & sync anchor layer (L2 anchors L3 drift)
    """
    layer: str
    parent_layer: str
    unit_ratio: ScaleUnitRatio
    boundary_action: str = "pass"
    preserved_invariants: List[str] = field(
        default_factory=lambda: ["causal_order", "unobserved_phase_kept", "bounded_delta"]
    )
    downward_resolution_scale: float = 1.0
    sync_anchor_layer: str = "L2"
    prior_residual: float = 0.0
    witness_note: str = ""
    nested_child: Optional[Dict[str, Any]] = None

    def validate_containment(self) -> Dict[str, Any]:
        """Verify Part 2 §6 contract failure conditions."""
        violations: List[str] = []
        if self.unit_ratio.dt_s <= 0.0 or self.unit_ratio.spatial_m <= 0.0:
            violations.append("unit_flattening")
        if self.layer in LAYER_ORDER and self.parent_layer in LAYER_ORDER:
            if LAYER_ORDER.index(self.layer) > LAYER_ORDER.index(self.parent_layer):
                violations.append("lower_layer_inversion")
        if self.boundary_action not in CONTAINMENT_ACTIONS:
            violations.append("invalid_boundary_action")
        if self.downward_resolution_scale <= 0.0 or not math.isfinite(self.downward_resolution_scale):
            violations.append("invalid_resolution_scale")
        return {
            "ok": len(violations) == 0,
            "violations": violations,
        }

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "layer": self.layer,
            "parent_layer": self.parent_layer,
            "scale_unit_ratio": self.unit_ratio.to_dict(),
            "containment_boundary": {
                "parent": self.parent_layer,
                "action": self.boundary_action,
            },
            "projection_contract": {
                "preserved_invariants": list(self.preserved_invariants),
                "downward_resolution_scale": round(float(self.downward_resolution_scale), 4),
            },
            "causal_witness": {
                "sync_anchor_layer": self.sync_anchor_layer,
                "prior_residual": round(float(self.prior_residual), 5),
                "note": self.witness_note,
            },
            "contract_check": self.validate_containment(),
        }
        if self.nested_child is not None:
            out["nested_child"] = self.nested_child
        return out


@dataclass
class ShadowBoundary:
    """
    Preserves occlusion & reflectance loss (48-98% dark/glass/mirror echo loss)
    as 'phase of absence' + spatial prediction band instead of zeroing/nulling.
    """
    boundary_type: str  # static_occlusion | dynamic_occlusion | echo_shadow | scale_limit
    band_min_m: np.ndarray
    band_max_m: np.ndarray
    echo_loss_ratio: float
    attenuation_gain: float
    origin_scale: str = "L2"
    age_s: float = 0.0
    unobserved_phase_kept: bool = True

    def expand_with_inertia(self, velocity_mps: np.ndarray, dt_s: float, max_radius_m: float) -> None:
        """During occlusion, grow prediction band using inertia clamped inside L2/L4 bound."""
        drift = np.asarray(velocity_mps, dtype=np.float32) * float(dt_s)
        spread = np.maximum(np.abs(drift) * 0.5, np.float32(0.05 * dt_s))
        self.band_min_m = np.clip(self.band_min_m + drift - spread, -max_radius_m, max_radius_m)
        self.band_max_m = np.clip(self.band_max_m + drift + spread, -max_radius_m, max_radius_m)
        self.age_s += float(dt_s)
        self.unobserved_phase_kept = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "boundary_type": self.boundary_type,
            "origin_scale": self.origin_scale,
            "prediction_band_m": {
                "min": [round(float(x), 4) for x in self.band_min_m.tolist()],
                "max": [round(float(x), 4) for x in self.band_max_m.tolist()],
            },
            "echo_loss_ratio": round(float(self.echo_loss_ratio), 4),
            "attenuation_gain": round(float(self.attenuation_gain), 4),
            "age_s": round(float(self.age_s), 4),
            "unobserved_phase_kept": bool(self.unobserved_phase_kept),
        }


@dataclass
class TrajectoryHypothesis:
    """
    One of multiple superposed internal prediction trajectories (docs/09 §4).
    Prevents linear single-path collapse when boundaries/goals shift.
    """
    name: str
    state: np.ndarray
    velocity: np.ndarray
    weight: float
    residual: float = 0.0
    arrival_phase: str = "in_transit"  # pre_departure | in_transit | arriving | settled | diverging


class OnlineAxisStats:
    """
    Replaces hardcoded magic thresholds with robust online distribution statistics
    (median + MAD) derived strictly from real observed residuals.
    Persisted to & reloaded from elysia_concept_rotors.db (self_criteria:*).
    """
    def __init__(self, window: int = 128, min_samples: int = 8):
        self.window = int(max(16, window))
        self.min_samples = int(max(3, min_samples))
        self.samples: Deque[float] = deque(maxlen=self.window)
        self.revisions: int = 0

    def observe(self, value: float) -> None:
        v = float(value)
        if math.isfinite(v):
            self.samples.append(v)

    @property
    def median(self) -> float:
        if not self.samples:
            return 0.0
        return float(np.median(np.asarray(self.samples, dtype=np.float64)))

    @property
    def mad(self) -> float:
        if len(self.samples) < 2:
            return 0.0
        arr = np.asarray(self.samples, dtype=np.float64)
        med = float(np.median(arr))
        return float(np.median(np.abs(arr - med)))

    def dynamic_threshold(self, z_k: float = 2.0, floor: float = 1e-3) -> float:
        """Threshold = median + z_k * (1.4826 * MAD) from actual observed distribution."""
        if len(self.samples) < self.min_samples:
            # Cold-start: derive strictly from observed dispersion so far
            return max(floor, self.median + max(self.mad * 1.4826, floor))
        sigma_r = max(1.4826 * self.mad, floor)
        return float(max(floor, self.median + z_k * sigma_r))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "window": self.window,
            "samples": [round(float(x), 6) for x in list(self.samples)[-64:]],
            "median": round(self.median, 6),
            "mad": round(self.mad, 6),
            "revisions": self.revisions,
        }

    def load_dict(self, state: Dict[str, Any]) -> None:
        raw = state.get("samples") or []
        self.samples.clear()
        for v in raw[-self.window :]:
            try:
                fv = float(v)
                if math.isfinite(fv):
                    self.samples.append(fv)
            except (TypeError, ValueError):
                continue
        self.revisions = int(state.get("revisions") or 0)


class DeltaEventLogger:
    """
    In-memory delta ring buffer gated by self-revising median/MAD threshold.
    Disk persistence is NOT a separate JSONL silo: warm_sensory_worker commits
    transitions & synapse_edges directly into elysia_concept_rotors.db.
    """
    def __init__(
        self,
        log_path: Optional[Path] = None,
        residual_threshold: Optional[float] = None,
        ring_capacity: int = 256,
        max_file_bytes: int = 2 * 1024 * 1024,
    ):
        self.log_path = Path(log_path) if log_path is not None else None
        self.residual_threshold = float(residual_threshold) if residual_threshold is not None else None
        self.stats_tracker = OnlineAxisStats(window=128, min_samples=6)
        self.ring: Deque[Dict[str, Any]] = deque(maxlen=max(16, int(ring_capacity)))
        self.max_file_bytes = int(max_file_bytes)
        self.frames_seen = 0
        self.events_logged = 0

    @property
    def active_threshold(self) -> float:
        if self.residual_threshold is not None:
            return self.residual_threshold
        return self.stats_tracker.dynamic_threshold(z_k=1.8, floor=0.05)

    def maybe_log(
        self,
        event: Dict[str, Any],
        residual: float,
        force: bool = False,
    ) -> bool:
        self.frames_seen += 1
        thr = self.active_threshold
        should_emit = force or (float(residual) >= thr)
        self.stats_tracker.observe(residual)
        if not should_emit:
            return False

        self.events_logged += 1
        serialized = json.dumps(event, ensure_ascii=False)
        payload_bytes = len(serialized.encode("utf-8"))
        enriched = dict(event)
        enriched["serialized_bytes"] = payload_bytes
        enriched["gate_threshold_used"] = round(float(thr), 5)
        self.ring.append(enriched)

        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            if self.log_path.exists() and self.log_path.stat().st_size >= self.max_file_bytes:
                backup = self.log_path.with_suffix(self.log_path.suffix + ".prev")
                if backup.exists():
                    backup.unlink()
                self.log_path.replace(backup)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(enriched, ensure_ascii=False) + "\n")
        return True

    def stats(self) -> Dict[str, Any]:
        suppressed = max(0, self.frames_seen - self.events_logged)
        return {
            "frames_seen": self.frames_seen,
            "events_logged": self.events_logged,
            "steady_frames_suppressed": suppressed,
            "compression_ratio": round(
                float(self.events_logged / max(1, self.frames_seen)), 4
            ),
            "active_threshold": round(float(self.active_threshold), 5),
            "threshold_source": "explicit_override" if self.residual_threshold is not None else "online_median_mad",
            "ring_size": len(self.ring),
        }


class PredictiveProcessingEngine:
    """
    [Predictive Processing, Containment & Multi-Trajectory Rotor Engine]
    Extends the original top-down vs bottom-up engine with docs/09 rules:
      1. Multi-trajectory internal prediction variables (superposition + discard/resync)
      2. Breath-cycle coupled observation rhythm (exhale -> pause -> inhale)
      3. Echo-shadow / occlusion boundary preservation (never 0/null deletion)
      4. Selective 1st (shape) / 2nd (chroma) / 3rd (acoustic) channel gating
      5. Explicit physical scale units (s, m, B, frame) & L2 containment contract
      6. Event/delta-only JSONL logging (L0/L1 serialization medium only)
    """
    def __init__(
        self,
        dimensions: int = 3,
        learning_rate: float = 0.15,
        max_spatial_radius_m: float = 25.0,
        resync_threshold: Optional[float] = None,
        chroma_gate_threshold: Optional[float] = None,
        acoustic_gate_threshold: Optional[float] = None,
        logger: Optional[DeltaEventLogger] = None,
    ):
        self.dimensions = int(dimensions)
        self.learning_rate = float(learning_rate)
        self.max_spatial_radius_m = float(max_spatial_radius_m)
        # Optional explicit overrides; None means self-derived from real online median/MAD
        self._resync_override = float(resync_threshold) if resync_threshold is not None else None
        self._chroma_override = float(chroma_gate_threshold) if chroma_gate_threshold is not None else None
        self._acoustic_override = float(acoustic_gate_threshold) if acoustic_gate_threshold is not None else None
        self.residual_stats = OnlineAxisStats(window=128, min_samples=6)
        self.ambiguity_stats = OnlineAxisStats(window=128, min_samples=6)
        self.echo_loss_stats = OnlineAxisStats(window=128, min_samples=6)
        self.criteria_revisions: int = 0
        self.logger = logger if logger is not None else DeltaEventLogger()

        # Backward-compatible primary top-down expectation state
        self.expected_state = np.zeros(self.dimensions, dtype=np.float32)
        self.static_baseline = np.zeros(self.dimensions, dtype=np.float32)
        self.sliding_threshold = 0.5
        self.prediction_error = 0.0

        # Breath-cycle rhythm state (exhale -> pause -> inhale)
        self.breath_idx = 0
        self.breath_phase = BREATH_PHASES[0]
        self.breath_rate_hz = 0.25
        self.phase_angle_rad = 0.0
        self.scale_radius_m = 4.0
        self.expansion_dir = "expand"
        self.sampling_stride = 1
        self.frame_id = 0
        self.resync_count = 0

        # Multi-trajectory hypotheses (never collapsed to one linear vector)
        self.hypotheses: List[TrajectoryHypothesis] = [
            TrajectoryHypothesis(
                name="continue",
                state=np.zeros(self.dimensions, dtype=np.float32),
                velocity=np.zeros(self.dimensions, dtype=np.float32),
                weight=0.45,
            ),
            TrajectoryHypothesis(
                name="occluded_inertia",
                state=np.zeros(self.dimensions, dtype=np.float32),
                velocity=np.zeros(self.dimensions, dtype=np.float32),
                weight=0.25,
            ),
            TrajectoryHypothesis(
                name="detour",
                state=np.zeros(self.dimensions, dtype=np.float32),
                velocity=np.zeros(self.dimensions, dtype=np.float32),
                weight=0.20,
            ),
            TrajectoryHypothesis(
                name="shock_evasion",
                state=np.zeros(self.dimensions, dtype=np.float32),
                velocity=np.zeros(self.dimensions, dtype=np.float32),
                weight=0.10,
            ),
        ]

        # Active shadow/occlusion boundaries (keyed by region/source label)
        self.shadow_boundaries: Dict[str, ShadowBoundary] = {}
        self._last_observed: Optional[np.ndarray] = None
        self._last_velocity = np.zeros(self.dimensions, dtype=np.float32)
        self._last_residual_vec = np.zeros(self.dimensions, dtype=np.float32)
        self.channel_gates: Dict[str, bool] = {
            "primary_shape": True,
            "secondary_chroma": False,
            "tertiary_acoustic": False,
        }
        self.active_contract: Optional[ScaleFrameContract] = None

    @property
    def resync_threshold(self) -> float:
        if self._resync_override is not None:
            return self._resync_override
        return self.residual_stats.dynamic_threshold(z_k=3.0, floor=0.35)

    @property
    def chroma_gate_threshold(self) -> float:
        if self._chroma_override is not None:
            return self._chroma_override
        return self.ambiguity_stats.dynamic_threshold(z_k=1.2, floor=0.05)

    @property
    def acoustic_gate_threshold(self) -> float:
        if self._acoustic_override is not None:
            return self._acoustic_override
        return self.residual_stats.dynamic_threshold(z_k=1.5, floor=0.10)

    def dynamic_echo_loss_gate(self) -> float:
        return float(np.clip(self.echo_loss_stats.dynamic_threshold(z_k=1.0, floor=0.25), 0.15, 0.85))

    def export_learned_criteria(self) -> Dict[str, Any]:
        """Serialize self-revised distribution baselines for elysia_concept_rotors.db."""
        self.criteria_revisions += 1
        return {
            "schema": "SelfCriteriaScaleContainment.v1",
            "revisions": self.criteria_revisions,
            "active_thresholds": {
                "resync": round(self.resync_threshold, 5),
                "chroma_gate": round(self.chroma_gate_threshold, 5),
                "acoustic_gate": round(self.acoustic_gate_threshold, 5),
                "echo_loss_gate": round(self.dynamic_echo_loss_gate(), 5),
                "delta_log_gate": round(self.logger.active_threshold, 5),
            },
            "residual_stats": self.residual_stats.to_dict(),
            "ambiguity_stats": self.ambiguity_stats.to_dict(),
            "echo_loss_stats": self.echo_loss_stats.to_dict(),
            "logger_stats": self.logger.stats_tracker.to_dict(),
            "static_baseline": [round(float(x), 5) for x in self.static_baseline.tolist()],
            "last_resync_count": self.resync_count,
        }

    def load_learned_criteria(self, state: Dict[str, Any]) -> None:
        """Restore Elysia's previously revised criteria from elysia_concept_rotors.db."""
        if not isinstance(state, dict):
            return
        self.criteria_revisions = int(state.get("revisions") or 0)
        if isinstance(state.get("residual_stats"), dict):
            self.residual_stats.load_dict(state["residual_stats"])
        if isinstance(state.get("ambiguity_stats"), dict):
            self.ambiguity_stats.load_dict(state["ambiguity_stats"])
        if isinstance(state.get("echo_loss_stats"), dict):
            self.echo_loss_stats.load_dict(state["echo_loss_stats"])
        if isinstance(state.get("logger_stats"), dict):
            self.logger.stats_tracker.load_dict(state["logger_stats"])
        sb = state.get("static_baseline")
        if isinstance(sb, list) and len(sb) == self.dimensions:
            self.static_baseline = np.asarray(sb, dtype=np.float32)

    def compute_prediction_error(self, actual_sensory_vector: np.ndarray) -> float:
        """
        [예측 오차 계측]
        Computes residual vector & magnitude against weighted multi-trajectory expectation.
        """
        obs = np.asarray(actual_sensory_vector, dtype=np.float32).reshape(-1)[: self.dimensions]
        if obs.shape[0] < self.dimensions:
            pad = np.zeros(self.dimensions, dtype=np.float32)
            pad[: obs.shape[0]] = obs
            obs = pad
        diff = obs - self.expected_state
        self._last_residual_vec = diff
        self.prediction_error = float(np.linalg.norm(diff))
        return self.prediction_error

    def adapt_expectation(self, actual_sensory_vector: np.ndarray) -> None:
        """
        [탑다운 가설 학습/수정]
        Updates multi-trajectory expectation while preserving slow static baseline.
        """
        obs = np.asarray(actual_sensory_vector, dtype=np.float32).reshape(-1)[: self.dimensions]
        if obs.shape[0] < self.dimensions:
            pad = np.zeros(self.dimensions, dtype=np.float32)
            pad[: obs.shape[0]] = obs
            obs = pad
        self.expected_state = (
            (1.0 - self.learning_rate) * self.expected_state + self.learning_rate * obs
        ).astype(np.float32)
        # Slow static baseline adapts only gently so dynamic deltas stay visible
        self.static_baseline = (0.985 * self.static_baseline + 0.015 * obs).astype(np.float32)

    def adjust_scale_lens(self) -> float:
        """
        [동적 슬라이딩 임계치 조절]
        High Error -> Fine-Graining (zoom-in), Low Error -> Coarse-Graining (zoom-out).
        """
        target_threshold = 1.0 / (1.0 + self.prediction_error * 2.0 + 1e-9)
        target_threshold = float(np.clip(target_threshold, 0.05, 1.5))
        self.sliding_threshold = float(0.8 * self.sliding_threshold + 0.2 * target_threshold)
        return self.sliding_threshold

    def _update_breath_rhythm(self, residual: float, occlusion_active: bool, dt_s: float) -> None:
        """exhale (expand) -> pause (cross-check) -> inhale (contract delta)."""
        urgency = min(1.0, residual / max(self.resync_threshold, 1e-6))
        if occlusion_active:
            urgency = min(1.0, urgency + 0.25)

        # Calm = 0.22Hz (conserve compute), Spike = up to 2.4Hz (rapid focus)
        target_rate = 0.22 + 2.18 * urgency
        self.breath_rate_hz = float(0.7 * self.breath_rate_hz + 0.3 * target_rate)
        self.phase_angle_rad = float((self.phase_angle_rad + 2.0 * math.pi * self.breath_rate_hz * dt_s) % (2.0 * math.pi))

        # Cycle phase strictly along exhale -> pause -> inhale
        third = (2.0 * math.pi) / 3.0
        self.breath_idx = int(self.phase_angle_rad // third) % 3
        self.breath_phase = BREATH_PHASES[self.breath_idx]

        if self.breath_phase == "exhale":
            target_r = min(self.max_spatial_radius_m, 4.0 + 14.0 * (0.4 + 0.6 * urgency))
            self.expansion_dir = "expand"
        elif self.breath_phase == "pause":
            target_r = self.scale_radius_m
            self.expansion_dir = "hold"
        else:
            target_r = max(1.0, 2.5 + 4.0 * (1.0 - urgency))
            self.expansion_dir = "contract"
        self.scale_radius_m = float(0.75 * self.scale_radius_m + 0.25 * target_r)

        # Self-regulate L0-L2 observation cadence (stride 1 = full frame rate on spikes, stride 4 when calm)
        if urgency >= 0.45:
            self.sampling_stride = 1
        elif urgency >= 0.20:
            self.sampling_stride = 2
        else:
            self.sampling_stride = 4

    def _gate_sensory_channels(
        self,
        residual: float,
        shape_ambiguity: float,
        occlusion_active: bool,
        echo_loss_ratio: float,
    ) -> Dict[str, bool]:
        """
        1st shape channel always active.
        2nd chroma/contrast opens ONLY when shape ambiguity/residual exceeds threshold.
        3rd acoustic/wave opens ONLY on persistent occlusion, high echo loss, or residual spike.
        """
        secondary = (shape_ambiguity >= self.chroma_gate_threshold) or (residual >= self.chroma_gate_threshold * 1.4)
        echo_gate = self.dynamic_echo_loss_gate()
        tertiary = occlusion_active or (echo_loss_ratio >= echo_gate) or (residual >= self.acoustic_gate_threshold)
        self.channel_gates = {
            "primary_shape": True,
            "secondary_chroma": bool(secondary),
            "tertiary_acoustic": bool(tertiary),
        }
        return dict(self.channel_gates)

    def _step_multi_trajectories(
        self,
        obs: Optional[np.ndarray],
        dt_s: float,
        occlusion_active: bool,
        shock_impulse: float,
    ) -> Dict[str, Any]:
        """
        Maintains multiple candidate phase trajectories simultaneously.
        Discards stale trajectories and resynchronizes if residual > resync_threshold.
        """
        resynced = False
        if obs is not None:
            if self._last_observed is not None:
                measured_vel = (obs - self._last_observed) / max(dt_s, 1e-4)
                self._last_velocity = (0.65 * self._last_velocity + 0.35 * measured_vel).astype(np.float32)
            self._last_observed = obs.copy()

        # Advance each hypothesis according to its own physical trajectory role
        vel = self._last_velocity
        vel_norm = float(np.linalg.norm(vel))
        ortho = np.zeros(self.dimensions, dtype=np.float32)
        if self.dimensions >= 2 and vel_norm > 1e-4:
            ortho[0], ortho[1] = -vel[1], vel[0]
            ortho /= max(float(np.linalg.norm(ortho)), 1e-6)

        for hyp in self.hypotheses:
            if hyp.name == "continue":
                hyp.velocity = vel.copy()
                hyp.state = hyp.state + hyp.velocity * dt_s
                hyp.arrival_phase = "in_transit" if vel_norm > 0.05 else "settled"
            elif hyp.name == "occluded_inertia":
                hyp.velocity = hyp.velocity * 0.96 + vel * 0.04
                hyp.state = hyp.state + hyp.velocity * dt_s
                hyp.arrival_phase = "arriving" if occlusion_active else "in_transit"
            elif hyp.name == "detour":
                hyp.velocity = 0.6 * vel + 0.4 * ortho * max(vel_norm, 0.2)
                hyp.state = hyp.state + hyp.velocity * dt_s
                hyp.arrival_phase = "in_transit"
            else:  # shock_evasion
                evasion_dir = -ortho if shock_impulse > 0.0 else ortho
                hyp.velocity = evasion_dir * max(vel_norm, 0.5 + shock_impulse)
                hyp.state = hyp.state + hyp.velocity * dt_s
                hyp.arrival_phase = "diverging" if shock_impulse > 0.25 else "pre_departure"

            if obs is not None and not occlusion_active:
                hyp.residual = float(np.linalg.norm(obs - hyp.state))
            elif occlusion_active and hyp.name == "occluded_inertia":
                hyp.residual *= 0.85

        # Update superposition weights smoothly via softmax over negative residual
        raw_logits = np.array([-h.residual * 2.5 for h in self.hypotheses], dtype=np.float64)
        if occlusion_active:
            raw_logits[1] += 1.2  # boost occluded_inertia phase persistence
        if shock_impulse > 0.25:
            raw_logits[3] += 1.6  # boost shock_evasion phase branch
        raw_logits -= np.max(raw_logits)
        exps = np.exp(raw_logits)
        weights = exps / max(float(np.sum(exps)), 1e-12)
        for h, w in zip(self.hypotheses, weights):
            h.weight = float(w)

        # Weighted expectation across superposed trajectories
        blended = np.zeros(self.dimensions, dtype=np.float32)
        for h in self.hypotheses:
            blended += h.weight * h.state
        self.expected_state = blended

        # Discard stale trajectory inertia & resync when error breaks containment bound
        if obs is not None and not occlusion_active:
            res = float(np.linalg.norm(obs - self.expected_state))
            self.prediction_error = res
            if res >= self.resync_threshold or shock_impulse >= 0.75:
                resynced = True
                self.resync_count += 1
                for h in self.hypotheses:
                    h.state = obs.copy()
                    h.velocity = (0.3 * vel).astype(np.float32)
                    h.residual = 0.0
                self.expected_state = obs.copy()
                self.prediction_error = res  # preserve pre-resync residual as witness signal
            elif self.breath_phase == "inhale":
                # Inhale selectively absorbs delta residuals
                gain = min(0.45, self.learning_rate * (1.0 + res))
                for h in self.hypotheses:
                    h.state = ((1.0 - gain) * h.state + gain * obs).astype(np.float32)

        return {
            "resynced": resynced,
            "resync_count": self.resync_count,
            "dominant_trajectory": max(self.hypotheses, key=lambda h: h.weight).name,
            "hypotheses": [
                {
                    "name": h.name,
                    "weight": round(h.weight, 4),
                    "residual": round(h.residual, 4),
                    "arrival_phase": h.arrival_phase,
                }
                for h in self.hypotheses
            ],
        }

    def step_observation(
        self,
        observed_vector: Optional[np.ndarray],
        dt_s: float = 1.0 / 60.0,
        boundary_type: Optional[str] = None,
        echo_loss_ratio: float = 0.0,
        shape_ambiguity: float = 0.0,
        shock_impulse: float = 0.0,
        source_id: str = "primary_field",
        affected_domain: str = "physical",
        observer_scale: str = "individual",
        reference_frame: str = "personality_hobby_value",
        shift_meaning: str = "",
        payload_bytes: int = 0,
        external_timestamp_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Single containment-safe L2 predictive step driven by real sensory/media signals.
        Never zeroes occluded or low-reflectance regions: keeps ShadowBoundary + prediction_band.
        """
        self.frame_id += 1
        dt_clamped = max(1e-4, float(dt_s))
        loss = float(np.clip(echo_loss_ratio, 0.0, 1.0))
        echo_gate = self.dynamic_echo_loss_gate()
        occlusion_active = (observed_vector is None) or (
            boundary_type in ("static_occlusion", "dynamic_occlusion", "echo_shadow") and loss >= echo_gate
        )

        obs: Optional[np.ndarray] = None
        if observed_vector is not None:
            raw = np.asarray(observed_vector, dtype=np.float32).reshape(-1)[: self.dimensions]
            obs = np.zeros(self.dimensions, dtype=np.float32)
            obs[: raw.shape[0]] = raw
            self.compute_prediction_error(obs)

        # Preserve or expand shadow boundary (never delete missing phase as 0/null)
        # Self-revising online echo-loss gate replaces hardcoded 0.40/0.45 constants
        echo_gate = self.dynamic_echo_loss_gate()
        occlusion_active = (observed_vector is None) or (
            boundary_type in ("static_occlusion", "dynamic_occlusion", "echo_shadow") and loss >= echo_gate
        )
        active_btype = boundary_type
        if active_btype is None and loss >= echo_gate:
            active_btype = "echo_shadow"
        elif active_btype is None and occlusion_active:
            active_btype = "static_occlusion"

        shadow_out: Optional[Dict[str, Any]] = None
        if active_btype in BOUNDARY_TYPES and (occlusion_active or loss >= echo_gate):
            att_gain = float(np.clip(1.0 - 0.72 * loss, 0.12, 1.0))
            if source_id not in self.shadow_boundaries:
                anchor = self.expected_state.copy()
                half = np.float32(0.25 + 0.5 * loss)
                self.shadow_boundaries[source_id] = ShadowBoundary(
                    boundary_type=active_btype,
                    band_min_m=anchor - half,
                    band_max_m=anchor + half,
                    echo_loss_ratio=loss,
                    attenuation_gain=att_gain,
                    origin_scale="L2",
                )
            else:
                sb = self.shadow_boundaries[source_id]
                sb.boundary_type = active_btype
                sb.echo_loss_ratio = loss
                sb.attenuation_gain = att_gain
                sb.expand_with_inertia(self._last_velocity, dt_clamped, self.max_spatial_radius_m)
            shadow_out = self.shadow_boundaries[source_id].to_dict()
        elif source_id in self.shadow_boundaries and obs is not None:
            # Re-exposure: capture re-exposure residual before clearing active shadow
            sb = self.shadow_boundaries.pop(source_id)
            band_center = 0.5 * (sb.band_min_m + sb.band_max_m)
            reexp_res = float(np.linalg.norm(obs - band_center))
            self.prediction_error = max(self.prediction_error, reexp_res)
            shadow_out = {
                **sb.to_dict(),
                "reexposed": True,
                "reexposure_residual": round(reexp_res, 4),
            }

        # Multi-trajectory update & resync check
        traj_state = self._step_multi_trajectories(
            obs=obs,
            dt_s=dt_clamped,
            occlusion_active=occlusion_active,
            shock_impulse=float(shock_impulse),
        )
        effective_residual = max(self.prediction_error, float(shock_impulse))

        # Feed real observations into self-revising online median/MAD trackers
        self.residual_stats.observe(effective_residual)
        self.ambiguity_stats.observe(float(shape_ambiguity))
        self.echo_loss_stats.observe(loss)

        # Breath rhythm & coarse/fine lens self-regulation
        self._update_breath_rhythm(effective_residual, occlusion_active, dt_clamped)
        lens_thresh = self.adjust_scale_lens()
        gates = self._gate_sensory_channels(effective_residual, float(shape_ambiguity), occlusion_active, loss)

        # Boundary action derived directly from containment condition
        if traj_state["resynced"]:
            b_action = "inverse_cancel"
        elif occlusion_active or loss >= echo_gate:
            b_action = "attenuate"
        elif effective_residual >= self.acoustic_gate_threshold:
            b_action = "reflect"
        else:
            b_action = "pass"

        unit_ratio = ScaleUnitRatio(
            dt_s=dt_clamped,
            spatial_m=self.scale_radius_m,
            payload_bytes=int(payload_bytes),
            frame_stride=self.sampling_stride,
            phase_offset_rad=self.phase_angle_rad,
        )
        contract = ScaleFrameContract(
            layer="L2",
            parent_layer="L3",
            unit_ratio=unit_ratio,
            boundary_action=b_action,
            downward_resolution_scale=float(np.clip(1.0 / max(lens_thresh, 0.05), 0.5, 4.0)),
            sync_anchor_layer="L2",
            prior_residual=effective_residual,
            witness_note="resync_discard" if traj_state["resynced"] else ("shadow_attenuate" if occlusion_active else "synced"),
        )
        self.active_contract = contract

        # Autonomous intervention selection grounded in residual & occlusion phase
        if occlusion_active and self.breath_phase == "exhale":
            intervention = "rotate_view"
        elif effective_residual >= self.resync_threshold * 0.75:
            intervention = "zoom_in"
        elif occlusion_active:
            intervention = "shift_pos"
        elif effective_residual < 0.08:
            intervention = "zoom_out"
        else:
            intervention = "none"

        delta_event: Dict[str, Any] = {
            "timestamp_s": round(float(external_timestamp_s if external_timestamp_s is not None else time.time()), 4),
            "frame_id": self.frame_id,
            "source_id": source_id,
            "boundary_type": active_btype or "clear",
            "unobserved_phase_kept": True if (occlusion_active or shadow_out is not None) else True,
            "rotor_state": {
                "scale_radius_m": round(self.scale_radius_m, 4),
                "phase_angle_rad": round(self.phase_angle_rad, 5),
                "expansion_dir": self.expansion_dir,
                "breath_phase": self.breath_phase,
                "breath_rate_hz": round(self.breath_rate_hz, 4),
            },
            "delta_scope": {
                "origin_scale": "L2",
                "affected_domain": affected_domain,
                "sampling_stride": self.sampling_stride,
                "channel_gates": gates,
            },
            "scale_context": {
                "observer_scale": observer_scale,
                "reference_frame": reference_frame,
                "shift_meaning": shift_meaning,
            },
            "prediction_band": shadow_out.get("prediction_band_m") if shadow_out else {
                "min": [round(float(x - lens_thresh * 0.5), 4) for x in self.expected_state.tolist()],
                "max": [round(float(x + lens_thresh * 0.5), 4) for x in self.expected_state.tolist()],
            },
            "observed_residual": round(effective_residual, 5),
            "adaptive_thresholds": {
                "resync": round(self.resync_threshold, 5),
                "chroma_gate": round(self.chroma_gate_threshold, 5),
                "acoustic_gate": round(self.acoustic_gate_threshold, 5),
                "echo_loss_gate": round(echo_gate, 5),
                "delta_log_gate": round(self.logger.active_threshold, 5),
            },
            "shock_impulse": round(float(shock_impulse), 4),
            "intervention": intervention,
            "trajectories": traj_state,
            "scale_contract": contract.to_dict(),
        }
        if shadow_out is not None:
            delta_event["shadow_boundary"] = shadow_out

        logged = self.logger.maybe_log(
            delta_event,
            residual=effective_residual,
            force=bool(traj_state["resynced"] or shock_impulse > 0.25 or (shadow_out is not None and shadow_out.get("reexposed"))),
        )
        delta_event["delta_logged"] = logged
        return delta_event

    def process_coarse_graining(self, voxels: List[InformationVoxel]) -> List[List[InformationVoxel]]:
        """
        [조상화 그룹핑 프로토콜]
        Groups voxels into "Sameness Clusters" based on the dynamic sliding threshold.
        """
        if not voxels:
            return []

        clusters: List[List[InformationVoxel]] = []
        for vox in voxels:
            added = False
            for cluster in clusters:
                rep = cluster[0]
                dist = np.linalg.norm(vox.tensor[:self.dimensions] - rep.tensor[:self.dimensions])
                if dist < self.sliding_threshold:
                    cluster.append(vox)
                    added = True
                    break
            if not added:
                clusters.append([vox])
        return clusters


def _rank_columns(X: np.ndarray) -> np.ndarray:
    """Vectorized average-free column ranking for Spearman monotonic co-variation."""
    order = np.argsort(X, axis=0, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    n_rows = X.shape[0]
    row_idx = np.arange(n_rows, dtype=np.float64)[:, None]
    np.put_along_axis(ranks, order, np.broadcast_to(row_idx, X.shape), axis=0)
    return ranks


def discover_unlabeled_causal_relations(
    stream: np.ndarray,
    channel_ids: Optional[List[str]] = None,
    max_lag: int = 3,
    min_monotonic_corr: float = 0.85,
    min_axis_variance: float = 0.08,
) -> Dict[str, Any]:
    """
    SINGLE domain-agnostic relational discovery engine (ZERO domain if-else,
    ZERO hardcoded formulas, ZERO pre-fed labels like 'distance' or 'color').

    Given ANY anonymous observation matrix X of shape [T, C]:
      1. Separates invariant boundary channels (constant) vs dynamic channels.
      2. Extracts monotonic co-variation (Spearman) + lead->lag order (cross-corr).
      3. Fits log-space power-law relations log(y) = c + alpha * log(x) + R^2/RMSE.
      4. Crystallizes shared latent axes via SVD (signed polarities, member sets).
      5. Detects abrupt regime-break / fracture indices using median+MAD of ||dZ||.
    """
    X = np.asarray(stream, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 6 or X.shape[1] < 2:
        return {"status": "insufficient_shape", "shape": list(X.shape)}
    T, C = X.shape
    names = list(channel_ids) if (channel_ids and len(channel_ids) == C) else [f"ch_{i}" for i in range(C)]

    # 1. Separate invariant boundary axes from dynamic axes
    means = np.mean(X, axis=0)
    stds = np.std(X, axis=0)
    rel_var = stds / (np.abs(means) + 1e-9)
    invariant_idx = [i for i in range(C) if (stds[i] < 1e-9) or (rel_var[i] < 1e-5)]
    dynamic_idx = [i for i in range(C) if i not in invariant_idx]

    invariants = [
        {"channel": names[i], "constant_value": round(float(means[i]), 6), "std": round(float(stds[i]), 9)}
        for i in invariant_idx
    ]
    if len(dynamic_idx) < 2:
        return {
            "status": "ok",
            "shape": [T, C],
            "invariant_channels": invariants,
            "dynamic_channels": [names[i] for i in dynamic_idx],
            "latent_axes": [],
            "power_laws": [],
            "lead_lag_edges": [],
            "fracture_indices": [],
        }

    Xd = X[:, dynamic_idx]
    dyn_names = [names[i] for i in dynamic_idx]
    D = Xd.shape[1]
    Zd = (Xd - np.mean(Xd, axis=0)) / (np.std(Xd, axis=0) + 1e-12)

    # 2. Vectorized Spearman monotonic correlation + lead->lag linear cross-corr
    R = _rank_columns(Xd)
    Rc = R - np.mean(R, axis=0, keepdims=True)
    Rn = Rc / (np.linalg.norm(Rc, axis=0, keepdims=True) + 1e-12)
    spearman = Rn.T @ Rn  # [D, D]

    lead_lag_edges: List[Dict[str, Any]] = []
    for i in range(D):
        for j in range(i + 1, D):
            rho = float(spearman[i, j])
            best_lag = 0
            best_abs = abs(float(np.corrcoef(Zd[:, i], Zd[:, j])[0, 1]))
            best_val = float(np.corrcoef(Zd[:, i], Zd[:, j])[0, 1])
            for lag in range(-max_lag, max_lag + 1):
                if lag == 0:
                    continue
                if lag > 0:
                    a, b = Zd[:-lag, i], Zd[lag:, j]
                else:
                    a, b = Zd[-lag:, i], Zd[:lag, j]
                if np.std(a) < 1e-9 or np.std(b) < 1e-9:
                    continue
                val = float(np.dot(a - a.mean(), b - b.mean()) / (np.linalg.norm(a - a.mean()) * np.linalg.norm(b - b.mean()) + 1e-12))
                if abs(val) > best_abs + 0.015:
                    best_abs = abs(val)
                    best_val = val
                    best_lag = lag
            if abs(rho) >= 0.55 or best_abs >= 0.60:
                lead_lag_edges.append({
                    "src": dyn_names[i] if best_lag >= 0 else dyn_names[j],
                    "dst": dyn_names[j] if best_lag >= 0 else dyn_names[i],
                    "lag_steps": abs(best_lag),
                    "spearman_rho": round(rho, 4),
                    "lagged_corr": round(best_val, 4),
                    "polarity": "+" if rho >= 0 else "-",
                })

    # 3. Domain-agnostic log-space power-law extraction: log(y) = c + alpha * log(x)
    power_laws: List[Dict[str, Any]] = []
    for i in range(D):
        xi = Xd[:, i]
        if np.any(xi <= 1e-9):
            continue
        lx = np.log(xi)
        lx_c = lx - np.mean(lx)
        denom = float(np.dot(lx_c, lx_c))
        if denom < 1e-10:
            continue
        for j in range(D):
            if i == j:
                continue
            rho = float(spearman[i, j])
            if abs(rho) < min_monotonic_corr:
                continue
            yj = Xd[:, j]
            if np.any(yj <= 1e-9):
                continue
            ly = np.log(yj)
            ly_c = ly - np.mean(ly)
            alpha = float(np.dot(lx_c, ly_c) / denom)
            intercept = float(np.mean(ly) - alpha * np.mean(lx))
            pred = intercept + alpha * lx
            ss_res = float(np.sum((ly - pred) ** 2))
            ss_tot = float(np.sum(ly_c ** 2)) + 1e-12
            r2 = 1.0 - ss_res / ss_tot
            log_rmse = float(np.sqrt(ss_res / T))
            if r2 >= 0.90:
                power_laws.append({
                    "cause": dyn_names[i],
                    "effect": dyn_names[j],
                    "exponent": round(alpha, 4),
                    "intercept": round(intercept, 4),
                    "r2": round(r2, 5),
                    "log_rmse": round(log_rmse, 5),
                    "spearman_rho": round(rho, 4),
                })

    # 4. Latent shared-axis crystallization via SVD
    u, s, vt = np.linalg.svd(Zd, full_matrices=False)
    var_total = float(np.sum(s ** 2)) + 1e-12
    latent_axes: List[Dict[str, Any]] = []
    for k in range(len(s)):
        exp_ratio = float((s[k] ** 2) / var_total)
        if exp_ratio < min_axis_variance:
            continue
        loadings = vt[k]
        # Canonicalize sign so largest absolute loading is positive
        anchor = int(np.argmax(np.abs(loadings)))
        if loadings[anchor] < 0:
            loadings = -loadings
        members = []
        for idx_c, load in enumerate(loadings):
            if abs(float(load)) >= 0.22:
                members.append({
                    "channel": dyn_names[idx_c],
                    "loading": round(float(load), 4),
                    "polarity": "+" if load >= 0 else "-",
                })
        member_set = {m["channel"] for m in members}
        axis_laws = [
            pl for pl in power_laws
            if (pl["cause"] in member_set) and (pl["effect"] in member_set)
        ]
        # Collect unique rounded exponents for index-invariant structural matching
        exponents_present = sorted({round(pl["exponent"], 2) for pl in axis_laws})
        latent_axes.append({
            "axis_id": f"latent_axis_{k}",
            "explained_variance_ratio": round(exp_ratio, 4),
            "members": members,
            "has_opposite_polarity": any(m["polarity"] == "+" for m in members) and any(m["polarity"] == "-" for m in members),
            "power_law_count": len(axis_laws),
            "exponents_present": exponents_present,
        })

    # 5. Regime-break / fracture detection (median + 3 * MAD of ||dZ||)
    dz = np.linalg.norm(np.diff(Zd, axis=0), axis=1)
    dz_med = float(np.median(dz))
    dz_mad = float(np.median(np.abs(dz - dz_med)))
    frac_thr = dz_med + 3.0 * max(1.4826 * dz_mad, 1e-4)
    fractures = [int(idx + 1) for idx in np.where(dz > frac_thr)[0].tolist()]

    return {
        "status": "ok",
        "shape": [T, C],
        "invariant_channels": invariants,
        "dynamic_channels": dyn_names,
        "latent_axes": latent_axes,
        "power_laws": power_laws,
        "lead_lag_edges": lead_lag_edges,
        "fracture_indices": fractures[:24],
        "fracture_count": len(fractures),
        "fracture_threshold_used": round(frac_thr, 4),
    }


def verify_or_bind_convention(
    discovery: Dict[str, Any],
    convention_name: str,
    required_min_members: int = 3,
    require_opposite_polarity: bool = True,
    expected_exponents: Optional[List[float]] = None,
    exponent_tolerance: float = 0.25,
) -> Dict[str, Any]:
    """
    Post-hoc promise/definition binding:
    NEVER inspects channel names or domain labels. Matches a convention strictly
    against the discovered label-free relational signature (latent axis size,
    mixed +/- polarities, and log-space power-law exponents).
    Flags CONTRADICTION cleanly whenever the stream violates the promise.
    """
    axes = discovery.get("latent_axes") or []
    req_exp = list(expected_exponents or [])
    best_match: Optional[Dict[str, Any]] = None
    rejection_reasons: List[str] = []

    for ax in axes:
        members = ax.get("members") or []
        reasons: List[str] = []
        if len(members) < required_min_members:
            reasons.append(f"member_count={len(members)}<{required_min_members}")
        if require_opposite_polarity and not ax.get("has_opposite_polarity"):
            reasons.append("missing_opposite_polarity")
        exp_present = ax.get("exponents_present") or []
        matched_exponents: List[Dict[str, float]] = []
        missing_exponents: List[float] = []
        for target_e in req_exp:
            if not exp_present:
                missing_exponents.append(target_e)
                continue
            nearest = min(exp_present, key=lambda x: abs(x - target_e))
            err = abs(nearest - target_e)
            if err <= exponent_tolerance:
                matched_exponents.append({"target": target_e, "observed": nearest, "error": round(err, 4)})
            else:
                missing_exponents.append(target_e)
        if missing_exponents:
            reasons.append(f"missing_exponents={missing_exponents}")

        if not reasons:
            best_match = {
                "axis_id": ax["axis_id"],
                "explained_variance_ratio": ax["explained_variance_ratio"],
                "bound_channels": [m["channel"] for m in members],
                "matched_exponents": matched_exponents,
                "invariant_context_count": len(discovery.get("invariant_channels") or []),
            }
            break
        rejection_reasons.append(f"{ax['axis_id']}: {', '.join(reasons)}")

    if best_match is not None:
        return {
            "convention_name": convention_name,
            "status": "matched",
            "bound": True,
            "binding": best_match,
            "note": "bound_by_unlabeled_relational_signature",
        }
    return {
        "convention_name": convention_name,
        "status": "contradicted",
        "bound": False,
        "rejection_reasons": rejection_reasons,
        "note": "stream_lacks_promised_relational_structure",
    }


def factor_common_denominator_hierarchy(
    records: List[Dict[str, Any]],
    axis_names: List[str],
    zero_tol: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Universal structural expansion (NOT scalar error minimization to 0!).
    Given ANY collection of records each carrying:
      - "id": entity/pair label
      - "anchor": parent/baseline label (optional)
      - "delta": numeric vector across `axis_names` (difference from anchor/baseline)
    Discovers:
      1. Common-denominator axes (axes that stay invariant / unchanged together across records)
      2. Divergence branch signatures (exact subset + direction of axes that branch together)
      3. Hierarchical tree: Root(common invariants) -> Shared Branch(active diverging axes + sign) -> Members
    Works identically across phonology (b/ㅂ, d/ㄷ, g/ㄱ), vision objects, physics, or code!
    """
    if not records or not axis_names:
        return {"status": "empty", "branches": [], "global_invariant_axes": []}

    mat = np.asarray([r["delta"] for r in records], dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] != len(axis_names):
        return {"status": "shape_mismatch", "shape": list(mat.shape), "expected_axes": len(axis_names)}

    # Derive zero/noise tolerance empirically from the observed nonzero distribution when omitted
    if zero_tol is None:
        abs_m = np.abs(mat)
        nz = abs_m[abs_m > 1e-9]
        if nz.size >= 4:
            tol = float(min(0.05, np.percentile(nz, 10) * 0.5))
        else:
            tol = 1e-4
    else:
        tol = float(zero_tol)

    n_rec, n_ax = mat.shape
    active_mask = np.abs(mat) > tol  # [N, D]
    signs = np.where(active_mask, np.sign(mat), 0.0).astype(np.int32)

    # Global invariant axes = axes that NEVER diverge across any record in this cohort
    global_invariants = [axis_names[j] for j in range(n_ax) if not bool(np.any(active_mask[:, j]))]

    # Group records by IDENTICAL structural divergence signature (shared branching axes + direction!)
    groups: Dict[Tuple[Tuple[str, str], ...], List[int]] = {}
    for i in range(n_rec):
        sig = tuple(
            (axis_names[j], "+" if signs[i, j] > 0 else "-")
            for j in range(n_ax)
            if active_mask[i, j]
        )
        groups.setdefault(sig, []).append(i)

    branches: List[Dict[str, Any]] = []
    for sig, idxs in sorted(groups.items(), key=lambda kv: (-len(kv[1]), len(kv[0]))):
        sub = mat[idxs]
        active_axis_set = {name for name, _ in sig}
        branch_invariants = [ax for ax in axis_names if ax not in active_axis_set]
        # Compute mean delta & consistency spread (std) strictly along diverging axes
        branch_deltas = {
            ax: {
                "mean_delta": round(float(np.mean(sub[:, axis_names.index(ax)])), 4),
                "spread_std": round(float(np.std(sub[:, axis_names.index(ax)])), 4),
            }
            for ax, _ in sig
        }
        members = [
            {
                "id": records[i]["id"],
                "anchor": records[i].get("anchor"),
            }
            for i in idxs
        ]
        branches.append({
            "branch_signature": [f"{ax}({sgn})" for ax, sgn in sig] if sig else ["identical_no_divergence"],
            "member_count": len(idxs),
            "shared_invariant_axes": branch_invariants,
            "diverging_axis_deltas": branch_deltas,
            "is_shared_law": len(idxs) >= 2,
            "members": members,
        })

    shared_law_count = sum(1 for b in branches if b["is_shared_law"])
    return {
        "status": "ok",
        "records_observed": n_rec,
        "axis_names": list(axis_names),
        "derived_zero_tol": round(tol, 5),
        "global_invariant_axes": global_invariants,
        "unique_branch_count": len(branches),
        "shared_branch_law_count": shared_law_count,
        "compression_from_points_to_branches": f"{n_rec} points -> {len(branches)} structural branches",
        "branches": branches,
    }


def discover_emergent_axes_from_raw(
    raw_matrix: np.ndarray,
    raw_feature_names: List[str],
    variance_target: float = 0.85,
    collinear_corr: float = 0.96,
) -> Dict[str, Any]:
    """
    Replaces developer-handpicked 6-axis summaries with automatic axis discovery
    directly from raw high-dimensional observation arrays [N, F]:
      1. Prunes dead/constant raw features (std ~ 0).
      2. Merges near-duplicate collinear features (|r| >= collinear_corr).
      3. Extracts minimal orthogonal emergent axes (SVD) covering `variance_target`
         of real observed dispersion, naming each axis strictly by its top-loading
         raw constituents — ZERO pre-authored semantic labels!
    """
    X = np.asarray(raw_matrix, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 4 or X.shape[1] < 2:
        return {"status": "insufficient_shape", "shape": list(X.shape)}
    N, F = X.shape
    names = list(raw_feature_names) if len(raw_feature_names) == F else [f"raw_{i}" for i in range(F)]

    stds = np.std(X, axis=0)
    pruned_dead = [names[i] for i in range(F) if stds[i] < 1e-9]
    alive_idx = [i for i in range(F) if stds[i] >= 1e-9]
    if len(alive_idx) < 2:
        return {"status": "too_few_alive_features", "pruned_dead": pruned_dead, "alive_count": len(alive_idx)}

    Xa = X[:, alive_idx]
    anames = [names[i] for i in alive_idx]
    Za = (Xa - np.mean(Xa, axis=0)) / (np.std(Xa, axis=0) + 1e-12)
    corr = (Za.T @ Za) / float(N)

    # Greedy collinearity pruning (keep representative, log merged duplicates)
    kept_local: List[int] = []
    merged_collinear: List[Dict[str, str]] = []
    for i in range(len(anames)):
        dup_of = None
        for k in kept_local:
            if abs(float(corr[i, k])) >= collinear_corr:
                dup_of = anames[k]
                break
        if dup_of is not None:
            merged_collinear.append({"dropped": anames[i], "merged_into": dup_of})
        else:
            kept_local.append(i)

    Zk = Za[:, kept_local]
    knames = [anames[i] for i in kept_local]
    _, s, vt = np.linalg.svd(Zk, full_matrices=False)
    var_tot = float(np.sum(s ** 2)) + 1e-12
    cum = 0.0
    emergent_axes: List[Dict[str, Any]] = []
    for k in range(len(s)):
        ev = float((s[k] ** 2) / var_tot)
        cum += ev
        load = vt[k]
        top_idx = np.argsort(-np.abs(load))[:3]
        top_parts = [
            {"raw_feature": knames[int(ti)], "loading": round(float(load[int(ti)]), 4)}
            for ti in top_idx
            if abs(float(load[int(ti)])) >= 0.15
        ]
        emergent_axes.append({
            "axis_id": f"emergent_axis_{k}",
            "explained_ratio": round(ev, 4),
            "cumulative_ratio": round(cum, 4),
            "top_constituents": top_parts,
        })
        if cum >= variance_target or len(emergent_axes) >= 8:
            break

    return {
        "status": "ok",
        "raw_feature_count": F,
        "pruned_dead_count": len(pruned_dead),
        "merged_collinear_count": len(merged_collinear),
        "kept_feature_count": len(knames),
        "emergent_axis_count": len(emergent_axes),
        "cumulative_variance_explained": round(cum, 4),
        "emergent_axes": emergent_axes,
        "merged_collinear_sample": merged_collinear[:8],
    }


def verify_structural_rule_transfer(
    rule_name: str,
    train_pairs: List[Tuple[np.ndarray, np.ndarray]],
    held_out_anchor: np.ndarray,
    held_out_actual: np.ndarray,
    mode: str = "additive",
) -> Dict[str, Any]:
    """
    Tests REAL functional causal transfer (NOT string/topology coincidence!):
      1. Extracts ONE shared transformation operator strictly from `train_pairs`:
           - mode='additive': delta = mean(target - anchor)
           - mode='ratio':    scale = mean(target / anchor) (positive ratios)
      2. Predicts unseen `held_out_actual` ZERO-SHOT from `held_out_anchor`.
      3. Compares real prediction error against unguided baseline (predicting anchor unchanged).
    """
    if not train_pairs:
        return {"status": "empty_train"}
    anc_tr = np.asarray([p[0] for p in train_pairs], dtype=np.float64)
    tgt_tr = np.asarray([p[1] for p in train_pairs], dtype=np.float64)
    h_anc = np.asarray(held_out_anchor, dtype=np.float64)
    h_act = np.asarray(held_out_actual, dtype=np.float64)

    if mode == "ratio":
        ratios = tgt_tr / np.where(np.abs(anc_tr) < 1e-9, 1e-9, anc_tr)
        op_vec = np.mean(ratios, axis=0)
        op_std = np.std(ratios, axis=0)
        pred = h_anc * op_vec
    else:
        deltas = tgt_tr - anc_tr
        op_vec = np.mean(deltas, axis=0)
        op_std = np.std(deltas, axis=0)
        pred = h_anc + op_vec

    err_baseline = float(np.linalg.norm(h_act - h_anc))
    err_transfer = float(np.linalg.norm(h_act - pred))
    reduction_pct = float((1.0 - err_transfer / max(err_baseline, 1e-9)) * 100.0)
    return {
        "status": "ok",
        "rule_name": rule_name,
        "mode": mode,
        "train_pair_count": len(train_pairs),
        "learned_operator": [round(float(x), 5) for x in op_vec.reshape(-1).tolist()],
        "operator_std": [round(float(x), 5) for x in op_std.reshape(-1).tolist()],
        "predicted": [round(float(x), 5) for x in pred.reshape(-1).tolist()],
        "actual": [round(float(x), 5) for x in h_act.reshape(-1).tolist()],
        "error_without_transfer": round(err_baseline, 5),
        "error_with_transfer": round(err_transfer, 5),
        "error_reduction_pct": round(reduction_pct, 2),
        "transfer_verified": bool(err_transfer < err_baseline * 0.5),
    }


class StructuralCausalModel:
    """
    Pearl's Structural Causal Model M = <U, V, F> (external literature grounded):
      - U: exogenous background conditions (unobserved environment/friction/context)
      - V: endogenous variables ordered topologically (DAG)
      - F: autonomous modular structural equations V_i = f_i(parents, U)
      - do(X = x): creates submodel M_x severing incoming arrows to X
      - counterfactual(evidence, do_assign, target):
          1. Abduction  : infer U consistent with observed evidence E = e
          2. Action     : apply do(X = x') to replace f_X (modular stability)
          3. Prediction : evaluate remaining structural equations under abducted U
    """
    def __init__(
        self,
        order: List[str],
        equations: Dict[str, Any],
        u_candidates: Optional[List[Dict[str, float]]] = None,
    ):
        self.order = list(order)
        self.equations = dict(equations)
        self.u_candidates = list(u_candidates or [{}])

    def evaluate(
        self,
        u_state: Dict[str, float],
        do_assign: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        intervened = dict(do_assign or {})
        v: Dict[str, float] = {}
        for var in self.order:
            if var in intervened:
                # do(X = x): sever incoming parent arrows and assign directly
                v[var] = float(intervened[var])
            else:
                v[var] = float(self.equations[var](v, u_state))
        return v

    def counterfactual(
        self,
        evidence: Dict[str, float],
        do_assign: Dict[str, float],
        target: str,
        abduction_tol: float = 0.08,
    ) -> Dict[str, Any]:
        """Exact 3-step Pearl counterfactual: Abduction -> Action -> Prediction."""
        # 1) Abduction: score exogenous U candidates by fit to observed evidence E=e
        scored: List[Tuple[float, Dict[str, float], Dict[str, float]]] = []
        for u in self.u_candidates:
            pred_e = self.evaluate(u_state=u, do_assign=None)
            err = float(np.sqrt(np.mean([(pred_e[k] - float(val)) ** 2 for k, val in evidence.items()])))
            scored.append((err, u, pred_e))
        scored.sort(key=lambda x: x[0])
        best_err, best_u, _ = scored[0]

        # Weight compatible exogenous worlds (soft posterior over U given evidence)
        weights = np.exp(-np.array([s[0] for s in scored], dtype=np.float64) / max(abduction_tol, 1e-4))
        weights /= max(float(np.sum(weights)), 1e-12)

        # 2) Action (do-operator) + 3) Prediction under abducted U posterior
        cf_vals: List[float] = []
        for _, u, _ in scored:
            cf_out = self.evaluate(u_state=u, do_assign=do_assign)
            cf_vals.append(float(cf_out[target]))
        cf_mean = float(np.dot(weights, np.asarray(cf_vals, dtype=np.float64)))
        cf_best = float(self.evaluate(u_state=best_u, do_assign=do_assign)[target])

        return {
            "mechanism": "Pearl_SCM_Abduction_Action_Prediction",
            "evidence_given": {k: round(float(val), 5) for k, val in evidence.items()},
            "intervention_do": {k: round(float(val), 5) for k, val in do_assign.items()},
            "target": target,
            "abducted_u_best": {k: round(float(val), 5) for k, val in best_u.items()},
            "abduction_rmse": round(best_err, 5),
            "counterfactual_best": round(cf_best, 5),
            "counterfactual_posterior_mean": round(cf_mean, 5),
            "severed_incoming_edges_of": sorted(do_assign.keys()),
        }


import threading


class IntersectingRingFabric:
    """
    Rubik's-cube intersecting-ring data structure (docs/09, zero-copy coupled orbits):
      1. Fixed circular slot pool owned by this parent container (no per-tick alloc/GC).
      2. Fixed-stride cyclic rotation over handle/index tables (NO physical payload copying).
      3. Shared intersection junctions: rotating ring A automatically updates what ring B
         sees at their shared junction(s) — zero event broadcast boilerplate.
      4. Reversible command stack (finite depth cap) for exact C^-1 -> B^-1 -> A^-1 rollback
         and sandwich commutator (B * A * B^-1 * A^-1) for local edits.
      5. Boundary guarantees:
           - Single RLock serializes rotations (non-commutativity: A->B != B->A).
           - Reference counting protects shared slots from premature release.
           - Hot `rotate()` performs ONLY offset/handle shifts; heavy invariant audits
             live strictly in `verify_invariants()`.
    """
    def __init__(self, pool_capacity: int = 36, max_op_stack: int = 256):
        self._lock = threading.RLock()
        self.pool_capacity = int(max(4, pool_capacity))
        self.max_op_stack = int(max(8, max_op_stack))
        # Parent-owned fixed slot storage (payloads mutated in-place or swapped by handle ID)
        self._slots: List[Any] = [None] * self.pool_capacity
        self._slot_meta: List[Dict[str, Any]] = [{"id": i, "refs": 0} for i in range(self.pool_capacity)]
        self._free_ids: Deque[int] = deque(range(self.pool_capacity))
        # Ring logical handle table: ring_name -> list of slot_ids
        self._rings: Dict[str, List[int]] = {}
        # Shared junctions: list of ((ring_a, idx_a), (ring_b, idx_b))
        self._junctions: List[Tuple[Tuple[str, int], Tuple[str, int]]] = []
        # Finite reversible command stack: (ring_name, stride)
        self._op_stack: Deque[Tuple[str, int]] = deque(maxlen=self.max_op_stack)
        self._checkpoints: Dict[str, int] = {}
        self.total_rotations = 0
        self.payload_copies_during_rotate = 0

    def _alloc_slot(self, initial_payload: Any = None) -> int:
        if not self._free_ids:
            raise MemoryError("IntersectingRingFabric fixed slot pool exhausted")
        sid = self._free_ids.popleft()
        self._slots[sid] = initial_payload
        self._slot_meta[sid]["refs"] = 0
        return sid

    def create_ring(
        self,
        ring_name: str,
        length: int = 12,
        initial_payloads: Optional[List[Any]] = None,
    ) -> List[int]:
        """Registers a fixed-length closed ring inside the parent container."""
        with self._lock:
            if ring_name in self._rings:
                return list(self._rings[ring_name])
            ln = int(max(2, length))
            handles: List[int] = []
            for i in range(ln):
                pay = initial_payloads[i] if (initial_payloads and i < len(initial_payloads)) else f"{ring_name}:{i}"
                sid = self._alloc_slot(pay)
                self._slot_meta[sid]["refs"] += 1
                handles.append(sid)
            self._rings[ring_name] = handles
            return list(handles)

    def bind_junction(self, ring_a: str, idx_a: int, ring_b: str, idx_b: int) -> int:
        """
        Shares ONE exact slot handle between ring_a[idx_a] and ring_b[idx_b].
        Releases the replaced slot from ring_b only if its refcount drops to 0.
        """
        with self._lock:
            ra = self._rings[ring_a]
            rb = self._rings[ring_b]
            ia = idx_a % len(ra)
            ib = idx_b % len(rb)
            shared_sid = ra[ia]
            old_b_sid = rb[ib]
            if old_b_sid != shared_sid:
                # Increment refcount on shared slot, decrement on replaced slot
                self._slot_meta[shared_sid]["refs"] += 1
                rb[ib] = shared_sid
                self._slot_meta[old_b_sid]["refs"] -= 1
                if self._slot_meta[old_b_sid]["refs"] == 0:
                    self._slots[old_b_sid] = None
                    self._free_ids.append(old_b_sid)
            pair = ((ring_a, ia), (ring_b, ib))
            if pair not in self._junctions:
                self._junctions.append(pair)
            return shared_sid

    def _sync_junctions_from(self, moved_ring: str) -> None:
        """Propagates the new slot handles at shared junctions (handle-only, refcount-balanced)."""
        for (ra, ia), (rb, ib) in self._junctions:
            if ra == moved_ring and rb in self._rings:
                new_sid = self._rings[ra][ia]
                old_sid = self._rings[rb][ib]
                if new_sid != old_sid:
                    self._slot_meta[new_sid]["refs"] += 1
                    self._rings[rb][ib] = new_sid
                    self._slot_meta[old_sid]["refs"] -= 1
            elif rb == moved_ring and ra in self._rings:
                new_sid = self._rings[rb][ib]
                old_sid = self._rings[ra][ia]
                if new_sid != old_sid:
                    self._slot_meta[new_sid]["refs"] += 1
                    self._rings[ra][ia] = new_sid
                    self._slot_meta[old_sid]["refs"] -= 1

    def rotate(self, ring_name: str, stride: int = 3, record_history: bool = True) -> None:
        """
        Hot-path cyclic handle shift (e.g. 90deg on 12-slot ring = stride 3).
        Moves ONLY integer slot handles — zero physical payload copy or allocation!
        """
        with self._lock:
            ring = self._rings[ring_name]
            n = len(ring)
            s = int(stride) % n
            if s == 0:
                return
            # Cyclic shift (pure handle permutation)
            self._rings[ring_name] = ring[-s:] + ring[:-s]
            self._sync_junctions_from(ring_name)
            self.total_rotations += 1
            if record_history:
                self._op_stack.append((ring_name, s))

    def write_at(self, ring_name: str, idx: int, payload: Any) -> int:
        """Updates payload in-place at the referenced slot (shared rings immediately observe it)."""
        with self._lock:
            ring = self._rings[ring_name]
            sid = ring[idx % len(ring)]
            self._slots[sid] = payload
            return sid

    def read_at(self, ring_name: str, idx: int) -> Any:
        with self._lock:
            ring = self._rings[ring_name]
            return self._slots[ring[idx % len(ring)]]

    def slot_id_at(self, ring_name: str, idx: int) -> int:
        with self._lock:
            ring = self._rings[ring_name]
            return ring[idx % len(ring)]

    def checkpoint(self, name: str) -> int:
        with self._lock:
            pos = len(self._op_stack)
            self._checkpoints[name] = pos
            return pos

    def rollback_steps(self, steps: int) -> int:
        """Exact reverse recovery: C^-1 -> B^-1 -> A^-1 (finite bounded stack)."""
        with self._lock:
            undone = 0
            while undone < int(steps) and self._op_stack:
                rname, stride = self._op_stack.pop()
                if rname in self._rings:
                    self.rotate(rname, -stride, record_history=False)
                undone += 1
            return undone

    def sandwich_commutator(
        self,
        ring_a: str,
        stride_a: int,
        ring_b: str,
        stride_b: int,
    ) -> Dict[str, Any]:
        """
        Executes B * A * B^-1 * A^-1 commutator:
        Localizes disturbance strictly around shared intersection(s) while leaving
        non-intersecting regions intact.
        """
        with self._lock:
            before = self.snapshot_handles()
            self.rotate(ring_b, stride_b, record_history=True)
            self.rotate(ring_a, stride_a, record_history=True)
            self.rotate(ring_b, -stride_b, record_history=True)
            self.rotate(ring_a, -stride_a, record_history=True)
            after = self.snapshot_handles()
            changed = {
                rn: [i for i in range(len(before[rn])) if before[rn][i] != after[rn][i]]
                for rn in before
            }
            untouched_slots = sum(
                len(before[rn]) - len(changed[rn]) for rn in before
            )
            return {
                "op": f"{ring_b}({stride_b})*{ring_a}({stride_a})*{ring_b}({-stride_b})*{ring_a}({-stride_a})",
                "changed_positions_by_ring": changed,
                "changed_count": sum(len(v) for v in changed.values()),
                "untouched_positions": untouched_slots,
            }

    def release_ring(self, ring_name: str) -> Dict[str, int]:
        """
        Lifecycle-safe ring teardown: shared intersection slots with refcount > 0
        are NEVER prematurely freed!
        """
        with self._lock:
            if ring_name not in self._rings:
                return {"freed": 0, "protected_shared": 0}
            handles = self._rings.pop(ring_name)
            freed = 0
            protected = 0
            for sid in set(handles):
                # Count how many handles of this ring pointed at sid
                cnt = handles.count(sid)
                self._slot_meta[sid]["refs"] = max(0, self._slot_meta[sid]["refs"] - cnt)
                if self._slot_meta[sid]["refs"] == 0:
                    self._slots[sid] = None
                    self._free_ids.append(sid)
                    freed += 1
                else:
                    protected += 1
            # Remove junctions referencing released ring
            self._junctions = [j for j in self._junctions if j[0][0] != ring_name and j[1][0] != ring_name]
            return {"freed": freed, "protected_shared": protected}

    def snapshot_handles(self) -> Dict[str, List[int]]:
        """Lightweight handle-only snapshot (never copies payloads)."""
        with self._lock:
            return {k: list(v) for k, v in self._rings.items()}

    def verify_invariants(self) -> Dict[str, Any]:
        """Separated cold-path audit tool (never called inside hot rotate loop)."""
        with self._lock:
            junction_mismatches = []
            for (ra, ia), (rb, ib) in self._junctions:
                if ra in self._rings and rb in self._rings:
                    if self._rings[ra][ia] != self._rings[rb][ib]:
                        junction_mismatches.append(((ra, ia), (rb, ib)))
            live_refs = sum(m["refs"] for m in self._slot_meta)
            total_handles = sum(len(v) for v in self._rings.values())
            ref_balanced = (live_refs == total_handles)
            return {
                "ok": (len(junction_mismatches) == 0) and ref_balanced,
                "rings": {k: len(v) for k, v in self._rings.items()},
                "junction_count": len(self._junctions),
                "junction_mismatches": junction_mismatches,
                "ref_balanced": ref_balanced,
                "op_stack_depth": len(self._op_stack),
                "max_op_stack": self.max_op_stack,
                "total_rotations": self.total_rotations,
                "payload_copies_during_rotate": self.payload_copies_during_rotate,
            }


class FrameSyncInterpreter:
    """
    Replaces Bayesian/probabilistic RSA (`L0 -> S1 -> L1`, softmax, log-odds) with
    pure STRUCTURAL FRAME SYNCHRONIZATION (docs/09, AGENTS.md §1/§10):
      - No probability distributions, no rationality parameter alpha, no recursive odds loop.
      - Aligns two live structural frames directly:
          1. Active Situation Frame (context boundary: what state/scope holds now)
          2. Incoming Utterance Frame (what state/scope the utterance projects)
      - Three structural outcomes:
          1. `aligned_sync`      : utterance frame and situation frame coincide.
          2. `scope_partition`   : bounded marker ("일부/몇/-만") splits a whole into
                                   `included_scope` vs `excluded_absence_phase` (NOT P=0.8692!).
          3. `frame_opposition`  : utterance frame and active situation frame collide on
                                   the same axis with opposite polarity -> structural torsion
                                   (irony/sarcasm/contradiction) without Bayes math!
    """
    def align(
        self,
        utterance_frame: Dict[str, Any],
        situation_frame: Dict[str, Any],
    ) -> Dict[str, Any]:
        u_scope = str(utterance_frame.get("scope") or "unbounded")
        u_axis = str(utterance_frame.get("axis") or "general")
        u_pol = int(utterance_frame.get("polarity") or 0)     # -1, 0, +1
        s_pol = int(situation_frame.get("polarity") or 0)     # -1, 0, +1
        u_terms = list(utterance_frame.get("terms") or [])
        s_terms = list(situation_frame.get("terms") or [])

        # 1) Scope partition -> preserve excluded complement as phase of absence
        if u_scope == "bounded_subset":
            return {
                "mechanism": "FrameSync_ScopePartition_NoBayes",
                "relation": "scope_partition",
                "axis": u_axis,
                "included_scope": utterance_frame.get("raw_text", ""),
                "excluded_absence_phase": "unbounded_complement_kept_excluded",
                "limiting_cues": u_terms,
                "probabilities_used": False,
            }

        # 2) Direct polarity collision between utterance frame & active situation frame
        if u_pol != 0 and s_pol != 0 and (u_pol * s_pol) < 0:
            return {
                "mechanism": "FrameSync_OppositionTear_NoBayes",
                "relation": "frame_opposition",
                "axis": u_axis,
                "situation_frame_polarity": s_pol,
                "utterance_frame_polarity": u_pol,
                "situation_anchors": s_terms,
                "utterance_anchors": u_terms,
                "structural_state": "torsion_opposition_irony_or_contradiction",
                "probabilities_used": False,
            }

        # 3) Co-directional or open alignment
        return {
            "mechanism": "FrameSync_Aligned_NoBayes",
            "relation": "aligned_sync",
            "axis": u_axis,
            "situation_frame_polarity": s_pol,
            "utterance_frame_polarity": u_pol,
            "situation_anchors": s_terms,
            "utterance_anchors": u_terms,
            "probabilities_used": False,
        }


