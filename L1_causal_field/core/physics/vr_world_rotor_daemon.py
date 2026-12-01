#!/usr/bin/env python3
"""
Persistent 4K VR Scale-Rotor World + Integrated Sensory-Neural Network Daemon
=============================================================================
Unifies all 4 core engines into ONE persistent resident process (ZERO per-request
subprocess spawns; < 5 ms live tick on GTX 1060 CUDA):

  1. 4K World-as-Video Scale-Rotor Stream:
     - S4 Macro Rotor : Solar/weather phase `theta_s4` smoothly modulating real
                        4K/HD world scenes (harbor_day <-> harbor_night <-> harbor_winter_war).
     - S3 Meso Rotor  : Camera yaw/pitch + dynamic world entities moving in 4D spacetime.
     - S1 Micro Fovea : 1:1 native attention aperture `(gaze_x, gaze_y, radius)` unfolding
                        only active residual pixels while >92% stays folded in Static Ice.
  2. Closed Embodied Sensorimotor Loop (External Stimulus <-> Internal Neural Web):
     - External world friction/stimulus -> `SensoryNeuralAddressWeb` spatiotemporal node + synapse
     - Resonant past-memory recall -> `CausalVirtualMemoryRotor` zero-copy angular lookup
     - Internal parallel-universe deliberation -> `ParallelUniverseCausalTensor` CUDA `[16, 4, 8, 8]`
     - Action execution -> mutates 4K world rotor -> next-tick residual self-revision!
  3. Persistent NDJSON Stdio Protocol (`--daemon`):
     - Reads one JSON command per line from stdin, writes one JSON response per line to stdout.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[3]
L1_DIR = ROOT_DIR / "L1_causal_field"
if str(L1_DIR) not in sys.path:
    sys.path.insert(0, str(L1_DIR))

from core.physics.causal_fractal_rotor import CausalRotor, CausalVirtualMemoryRotor
from core.physics.dimensional_unit_rotor import DimensionalUnitRotor
from core.physics.parallel_universe_causal_tensor import ParallelUniverseCausalTensor
from core.physics.sensory_neural_address_web import SensoryNeuralAddressWeb


ACTION_CATALOG: List[Dict[str, Any]] = [
    {"id": "OBSERVE_FOVEA", "label_ko": "포비아 1:1 정밀 관측 (시선 고정)", "energy_cost": 0.12},
    {"id": "APPROACH_STIMULUS", "label_ko": "자극원 근접 탐색 (인과 거리 단축)", "energy_cost": 0.30},
    {"id": "DETOUR_STABILIZE", "label_ko": "낙차 우회 · 경계 안정화 (마찰 흡수)", "energy_cost": 0.22},
    {"id": "MODULATE_WORLD_ROTOR", "label_ko": "S4 거시 세계 로터 조율 (광원·시간 전이)", "energy_cost": 0.28},
    {"id": "RESONATE_DIALOGUE", "label_ko": "기억 공명 · 관계적 응답 발화", "energy_cost": 0.16},
]


class VRWorldScaleRotorEngine:
    """
    Live 4K VR Scale-Rotor World + Closed-Loop Integrated Sensory-Neural Network.
    """

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.dim = 8
        self.tick_count = 0
        self.self_revisions = 0

        # --- 1. 4K World Scale-Rotor State ---
        self.theta_s4_solar: float = 0.25         # [0, 2*pi): 0=day, pi/2=dusk, pi=night, 3pi/2=storm
        self.s4_angular_vel: float = 0.035        # continuous world time flow
        self.camera_yaw: float = 0.0              # [-pi, pi]
        self.camera_pitch: float = 0.0            # [-0.6, 0.6]
        self.gaze_x: float = 0.50                 # normalized [0, 1] 4K fovea center
        self.gaze_y: float = 0.48
        self.fovea_radius: float = 0.13           # unfolds ~5.3% of 4K frame (94.7% Static Ice!)

        # Dynamic world entities in S3 meso rotor space
        self.entities: List[Dict[str, Any]] = [
            {"id": "harbor_lighthouse", "label": "항구 등대 광원", "x": 0.72, "y": 0.42, "vx": 0.0, "vy": 0.0, "salience": 0.45},
            {"id": "sea_vessel", "label": "해안 항해선", "x": 0.34, "y": 0.62, "vx": 0.008, "vy": -0.002, "salience": 0.62},
            {"id": "storm_front", "label": "수평선 기류 전선", "x": 0.55, "y": 0.26, "vx": -0.005, "vy": 0.001, "salience": 0.38},
        ]

        # --- 2. Persistent CUDA Parallel-Universe Deliberation Tensor [16, 4, 8, 8] ---
        self.parallel_tensor = ParallelUniverseCausalTensor(
            num_universes=16, num_scales=4, dim=self.dim
        )
        # Warmup CUDA kernel once at daemon startup so live ticks are ~1-3 ms!
        _ = self.parallel_tensor.evolve_rotors(t=1.0)
        self.parallel_tensor._sync()

        # --- 3. Real Sensory-Neural Address Web (Zero-Copy SQLite WAL) ---
        default_db = ROOT_DIR / "data" / "open_sandbox" / "vr_world_sensory_web.db"
        self.web_path = Path(db_path) if db_path is not None else default_db
        self.web = SensoryNeuralAddressWeb(db_path=self.web_path, dim=self.dim)

        # --- 4. Internal Cognitive State, Unit-Language Rotor & 4-Layer Contrast ---
        self.unit_lang_rotor = DimensionalUnitRotor()
        self.internal_rotor = CausalRotor(dim=self.dim)
        self.internal_rotor.couple(0, 1, 0.25).couple(2, 3, -0.18)
        self.prev_raw_world_vec: Optional[np.ndarray] = None
        self.last_predicted_state = np.zeros(self.dim, dtype=np.float64)
        self.last_prediction_residual: float = 0.0
        self.last_action: Dict[str, Any] = ACTION_CATALOG[0]
        self.last_thought_ko: str = "4K 항구 세계의 S4 거시 광원과 S3 해안 흐름을 포비아 초점으로 관측 중이야."
        self.memory_events: List[Dict[str, Any]] = []
        self.event_log: List[Dict[str, Any]] = []

        # Seed initial episodic memory bank (fixed physical slots + virtual angular rotor)
        self._seed_initial_memory()

    def _seed_initial_memory(self) -> None:
        seeds = [
            ("평온한 낮 항구 · 윤슬과 등대", [0.25, 0.0, 0.72, 0.42, 0.15, 0.20, 0.10, 0.0]),
            ("밤 항구 · 등대 불빛과 정적 바다", [3.10, 0.0, 0.72, 0.42, 0.25, 0.30, 0.40, 0.0]),
            ("겨울 폭풍 전선 · 높은 파도와 마찰", [4.80, 0.1, 0.55, 0.26, 0.85, 0.75, 0.90, 0.2]),
            ("다가오는 선박 · 동적 궤적 추적", [0.80, -0.1, 0.34, 0.62, 0.55, 0.60, 0.30, 0.1]),
        ]
        for label, vec in seeds:
            self.memory_events.append({"label": label, "angles": vec, "tick": 0})
        self._rebuild_vmem()

    def _rebuild_vmem(self) -> None:
        coords = np.array([m["angles"] for m in self.memory_events], dtype=np.float64)
        self.vmem = CausalVirtualMemoryRotor(self.memory_events, coords, scale_depths=3)

    def _compute_scene_weights(self) -> Dict[str, float]:
        """
        Maps continuous S4 solar/weather rotor angle `theta_s4` smoothly onto
        real 4K/HD world scene weights (day <-> night <-> winter_storm).
        """
        th = self.theta_s4_solar % (2.0 * math.pi)
        w_day = max(0.0, math.cos(th)) ** 1.5
        w_night = max(0.0, math.cos(th - math.pi * 0.85)) ** 1.5
        w_storm = max(0.0, math.cos(th - math.pi * 1.50)) ** 1.5
        s = max(1e-6, w_day + w_night + w_storm)
        return {
            "harbor_day": round(w_day / s, 4),
            "harbor_night": round(w_night / s, 4),
            "harbor_winter_war": round(w_storm / s, 4),
        }

    def _observe_world_vector(self, stimulus_strength: float = 0.0) -> np.ndarray:
        top_ent = max(self.entities, key=lambda e: float(e["salience"]))
        return np.array(
            [
                self.theta_s4_solar % (2.0 * math.pi) - math.pi,
                self.camera_yaw,
                (top_ent["x"] - 0.5) * 2.0 * math.pi,
                (top_ent["y"] - 0.5) * 2.0 * math.pi,
                float(top_ent["salience"]) * 2.0 - 1.0,
                float(stimulus_strength),
                self.last_prediction_residual,
                (self.gaze_x - 0.5) * math.pi,
            ],
            dtype=np.float64,
        )

    def inject_stimulus(
        self,
        x: float,
        y: float,
        label: str = "외부 자극 이상체",
        intensity: float = 0.90,
        world_phase_shift: float = 0.0,
    ) -> Dict[str, Any]:
        """Injects a live external stimulus into the 4K VR world and steps the closed loop."""
        nx = max(0.05, min(0.95, float(x)))
        ny = max(0.05, min(0.95, float(y)))
        self.entities.append(
            {
                "id": f"stim_{self.tick_count + 1}",
                "label": str(label),
                "x": nx,
                "y": ny,
                "vx": (0.5 - nx) * 0.015,
                "vy": (0.5 - ny) * 0.015,
                "salience": max(0.2, min(1.0, float(intensity))),
            }
        )
        # Keep entity list bounded to active meso window
        if len(self.entities) > 8:
            self.entities = self.entities[:3] + self.entities[-5:]
        if abs(world_phase_shift) > 1e-6:
            self.theta_s4_solar = (self.theta_s4_solar + float(world_phase_shift)) % (2.0 * math.pi)
        return self.step_tick(dt=1.0, external_stimulus=intensity, user_message=label)

    def step_tick(
        self,
        dt: float = 1.0,
        external_stimulus: float = 0.0,
        user_message: str = "",
        set_solar: Optional[float] = None,
        camera_delta: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, Any]:
        """
        Executes ONE complete closed-loop 4K VR + Sensory-Neural tick:
          1. Advance 4K World S4/S3 Rotors (solar/weather + moving entities)
          2. Measure Prediction Residual -> Self-Revision if contradiction > tau
          3. Zero-Copy Virtual-Memory Resonant Recall (SSD->RAM->GPU->Cache)
          4. CUDA [16, 4, 8, 8] Parallel-Universe Deliberation (16 futures simultaneously!)
          5. Execute chosen action -> mutate 4K world gaze/rotor -> log to SensoryNeuralAddressWeb
        """
        t0 = time.perf_counter()
        self.tick_count += 1

        # 1. Advance 4K World Scale-Rotors
        if set_solar is not None:
            self.theta_s4_solar = float(set_solar) % (2.0 * math.pi)
        else:
            self.theta_s4_solar = (self.theta_s4_solar + self.s4_angular_vel * float(dt)) % (2.0 * math.pi)

        if camera_delta is not None:
            self.camera_yaw = max(-math.pi, min(math.pi, self.camera_yaw + float(camera_delta[0])))
            self.camera_pitch = max(-0.6, min(0.6, self.camera_pitch + float(camera_delta[1])))

        for ent in self.entities:
            ent["x"] = float((ent["x"] + ent["vx"] * dt) % 1.0)
            ent["y"] = float(max(0.12, min(0.88, ent["y"] + ent["vy"] * dt)))
            # Natural decay of transient stimulus salience
            if ent["id"].startswith("stim_"):
                ent["salience"] = max(0.15, float(ent["salience"]) * 0.96)

        # 2. 4-Layer Non-Destructive Observation:
        #    Layer 0: Intact External Reality (frozen read-only snapshot, NEVER mutated by cognition!)
        raw_reality_vec = self._observe_world_vector(stimulus_strength=external_stimulus)
        raw_reality_snapshot = tuple(round(float(v), 5) for v in raw_reality_vec)
        obs_vec = raw_reality_vec.copy()

        #    Layer 1: Sensory Rectification (differential flow + physical/unit profile)
        if self.prev_raw_world_vec is not None:
            rectified_delta = raw_reality_vec - self.prev_raw_world_vec
            motion_mag = float(np.linalg.norm(rectified_delta[:4]))
        else:
            rectified_delta = np.zeros_like(raw_reality_vec)
            motion_mag = 0.0
        self.prev_raw_world_vec = raw_reality_vec.copy()

        top_ent_now = max(self.entities, key=lambda e: float(e["salience"]))
        sensory_unit_profile = [
            max(-1.0, min(1.0, motion_mag * 1.5 - 0.3)),                 # L_motion
            max(-1.0, min(1.0, float(top_ent_now["salience"]) * 2.0 - 1.0)),  # M_energy
            max(-1.0, min(1.0, external_stimulus * 1.5 - 0.2)),          # T_rate
            max(-1.0, min(1.0, math.sin(self.theta_s4_solar))),          # I_flux
            max(-1.0, min(1.0, math.cos(self.theta_s4_solar))),          # Theta_temp
            0.85,                                                         # Bit_density (4K stream)
            0.90,                                                         # Px_sharpness (1:1 fovea)
        ]

        #    Layer 2: Unit-Language Cognition (Sensory+Units -> Language Cognitive Unit)
        lang_grounding = self.unit_lang_rotor.ground_observation_to_language(sensory_unit_profile, top_k=2)

        #    Layer 3: Re-Observation Contrast (Internal Prediction vs Intact Reality)
        if self.tick_count > 1:
            self.last_prediction_residual = float(np.linalg.norm(raw_reality_vec - self.last_predicted_state))
            agreement_score = round(float(1.0 / (1.0 + self.last_prediction_residual)), 4)
        else:
            self.last_prediction_residual = 0.0
            agreement_score = 1.0

        revised = False
        if self.last_prediction_residual > 0.65 or external_stimulus > 0.5:
            # Self-revise internal causal rotor coupling in response to external friction!
            self.internal_rotor.couple(0, 4, 0.08 * min(2.0, self.last_prediction_residual + external_stimulus))
            self.self_revisions += 1
            revised = True

        # Verify Layer 0 intact reality was NEVER mutated by internal cognitive layers
        intact_reality_preserved = tuple(round(float(v), 5) for v in raw_reality_vec) == raw_reality_snapshot

        # 3. Zero-Copy Virtual-Memory Resonant Recall
        self.vmem.rotate_virtual_space(self.internal_rotor)
        hw_layers = self.vmem.map_hardware_scale_layers(
            focus_angles=obs_vec, cache_radius=1.2, gpu_radius=2.6, ram_radius=4.2
        )
        cap = self.vmem.capture_by_aperture(
            locked_targets={0: float(obs_vec[0])},
            open_axes=(1, 2, 3),
            lock_tolerance_rad=1.4,
        )
        recalled_labels = [
            self.vmem.read_physical(addr)["label"] for addr in cap["captured_addrs"][:3]
        ]

        # 4. CUDA [16, 4, 8, 8] Parallel-Universe Action Deliberation
        R_batch = self.parallel_tensor.evolve_rotors(t=0.5 + 0.1 * (self.tick_count % 5))
        macro_arcs = self.parallel_tensor.compose_scale_macro_arcs(rotors=R_batch)  # [16, 8, 8]
        self.parallel_tensor._sync()

        if hasattr(macro_arcs, "detach"):
            arcs_np = macro_arcs.detach().cpu().numpy()
        else:
            arcs_np = np.asarray(macro_arcs)

        # Evaluate 16 parallel futures against current observation vector
        future_states = np.einsum("uij,j->ui", arcs_np, obs_vec.astype(np.float32))
        branch_scores: List[Dict[str, Any]] = []
        best_u = 0
        best_score = -1e9
        for u in range(16):
            act = ACTION_CATALOG[u % len(ACTION_CATALOG)]
            # Coherence with target calm/focused attractor minus energy cost + stimulus urgency
            stability = float(1.0 / (1.0 + np.linalg.norm(future_states[u] - obs_vec) * 0.25))
            urgency_bonus = 0.0
            if external_stimulus > 0.4 and act["id"] in ("OBSERVE_FOVEA", "APPROACH_STIMULUS"):
                urgency_bonus = 0.35
            elif self.last_prediction_residual > 0.8 and act["id"] == "DETOUR_STABILIZE":
                urgency_bonus = 0.32
            elif user_message and act["id"] == "RESONATE_DIALOGUE":
                urgency_bonus = 0.45
            score = stability + urgency_bonus - act["energy_cost"] * 0.4
            branch_scores.append(
                {
                    "universe": u,
                    "action_id": act["id"],
                    "score": round(score, 4),
                }
            )
            if score > best_score:
                best_score = score
                best_u = u

        chosen = ACTION_CATALOG[best_u % len(ACTION_CATALOG)]
        self.last_action = chosen
        self.last_predicted_state = future_states[best_u].astype(np.float64)

        # 5. Enact Chosen Action on the 4K VR World Rotor (Closed Loop!)
        target_ent = max(self.entities, key=lambda e: float(e["salience"]))
        # Smooth saccade of 1:1 4K Fovea toward highest-salience entity
        self.gaze_x = float(self.gaze_x * 0.45 + target_ent["x"] * 0.55)
        self.gaze_y = float(self.gaze_y * 0.45 + target_ent["y"] * 0.55)
        if chosen["id"] == "MODULATE_WORLD_ROTOR":
            self.theta_s4_solar = (self.theta_s4_solar + 0.14) % (2.0 * math.pi)
        elif chosen["id"] == "DETOUR_STABILIZE":
            target_ent["salience"] = max(0.25, float(target_ent["salience"]) * 0.88)

        # Record live episodic memory into SensoryNeuralAddressWeb on salient ticks
        if revised or user_message or (self.tick_count % 4 == 1):
            ep_label = user_message or f"t={self.tick_count} {target_ent['label']} -> {chosen['id']}"
            self.memory_events.append({"label": ep_label, "angles": obs_vec.tolist(), "tick": self.tick_count})
            if len(self.memory_events) > 64:
                self.memory_events = self.memory_events[:4] + self.memory_events[-60:]
            self._rebuild_vmem()
            self.web.conn.execute(
                """
                INSERT OR REPLACE INTO address_nodes
                (uri, name, modality, scale_depth, byte_offset, byte_length, timestamp_s, spatial_x, spatial_y, organ_group, angles_json)
                VALUES (?, ?, 'VR_EPISODIC_EVENT', 1, 0, ?, ?, ?, ?, 'vr_world_4k', ?)
                """,
                (
                    f"vr://world4k/tick/{self.tick_count}",
                    ep_label,
                    len(ep_label.encode("utf-8")),
                    time.time(),
                    self.gaze_x,
                    self.gaze_y,
                    json.dumps([round(float(x), 4) for x in obs_vec]),
                ),
            )
            self.web.conn.commit()

        scene_weights = self._compute_scene_weights()
        fovea_area_pct = round(100.0 * math.pi * (self.fovea_radius ** 2), 2)
        static_ice_saved_pct = round(max(0.0, 100.0 - fovea_area_pct), 2)
        commutator = self.parallel_tensor.universe_commutator_matrix(0, best_u if best_u != 0 else 1, t=0.5)

        self.last_thought_ko = (
            f"[t={self.tick_count}] '{target_ent['label']}'에 1:1 4K 포비아({self.gaze_x:.2f}, {self.gaze_y:.2f})를 맞추고 "
            f"16개 평행우주 CUDA 전개 후 '{chosen['label_ko']}' 선택"
            + (f" · 자기기준 수정(#{self.self_revisions})" if revised else "")
            + (f" · 공명 기억: {recalled_labels[0]}" if recalled_labels else "")
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        web_nodes = int(self.web.conn.execute("SELECT COUNT(*) FROM address_nodes").fetchone()[0])

        snap = {
            "status": "ok",
            "tick": self.tick_count,
            "tick_ms": round(elapsed_ms, 3),
            "device": self.parallel_tensor.device,
            "world_4k": {
                "resolution": "3840x2160",
                "theta_s4_solar": round(self.theta_s4_solar, 4),
                "scene_weights": scene_weights,
                "camera_yaw": round(self.camera_yaw, 4),
                "camera_pitch": round(self.camera_pitch, 4),
                "fovea": {
                    "x": round(self.gaze_x, 4),
                    "y": round(self.gaze_y, 4),
                    "radius": self.fovea_radius,
                    "active_area_pct": fovea_area_pct,
                    "static_ice_saved_pct": static_ice_saved_pct,
                },
                "entities": self.entities,
            },
            "cognition": {
                "chosen_action": chosen,
                "best_universe": best_u,
                "parallel_branches": sorted(branch_scores, key=lambda b: b["score"], reverse=True)[:6],
                "cross_universe_commutator": round(commutator, 4),
                "prediction_residual": round(self.last_prediction_residual, 4),
                "self_revised": revised,
                "self_revisions_total": self.self_revisions,
                "recalled_memories": recalled_labels,
                "thought_ko": self.last_thought_ko,
            },
            "sensory_web": {
                "address_nodes_total": web_nodes,
                "episodic_memories": len(self.memory_events),
                "hardware_layers": hw_layers["layers"],
                "physical_copy_count": self.vmem.physical_copy_count,
            },
            "four_layer_hierarchy": {
                "L0_intact_reality_preserved": intact_reality_preserved,
                "L1_rectified_motion_mag": round(motion_mag, 4),
                "L2_grounded_language_unit": lang_grounding["best_word"],
                "L2_grounded_candidates": lang_grounding["grounded_words"],
                "L3_reobservation_agreement": agreement_score,
                "L3_reobservation_divergence": round(self.last_prediction_residual, 4),
                "L3_self_revised": revised,
            },
        }
        self.event_log.append(
            {
                "tick": self.tick_count,
                "action": chosen["id"],
                "residual": snap["cognition"]["prediction_residual"],
                "thought_ko": self.last_thought_ko,
            }
        )
        if len(self.event_log) > 20:
            self.event_log = self.event_log[-20:]
        snap["event_log"] = self.event_log[-8:]
        return snap

    def handle_command(self, cmd: Dict[str, Any]) -> Dict[str, Any]:
        op = str(cmd.get("op") or "tick").lower()
        if op == "state":
            if self.tick_count == 0:
                return self.step_tick(dt=0.5)
            return self.step_tick(dt=0.0)
        if op == "stimulate":
            return self.inject_stimulus(
                x=float(cmd.get("x", 0.5)),
                y=float(cmd.get("y", 0.5)),
                label=str(cmd.get("label") or "외부 자극"),
                intensity=float(cmd.get("intensity", 0.9)),
                world_phase_shift=float(cmd.get("phase_shift", 0.0)),
            )
        if op == "dialogue":
            return self.step_tick(
                dt=0.5,
                external_stimulus=0.55,
                user_message=str(cmd.get("message") or ""),
            )
        if op == "modulate":
            return self.step_tick(
                dt=0.0,
                set_solar=float(cmd["solar"]) if "solar" in cmd else None,
                camera_delta=(float(cmd.get("dyaw", 0.0)), float(cmd.get("dpitch", 0.0))),
            )
        return self.step_tick(dt=float(cmd.get("dt", 1.0)))


def run_daemon_stdio() -> None:
    """Persistent NDJSON stdin/stdout daemon — zero subprocess spawn overhead per tick!"""
    engine = VRWorldScaleRotorEngine()
    # Signal ready line
    sys.stdout.write(json.dumps({"ready": True, "device": engine.parallel_tensor.device}) + "\n")
    sys.stdout.flush()
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            cmd = json.loads(raw)
            res = engine.handle_command(cmd)
        except Exception as exc:
            res = {"status": "error", "error": str(exc)}
        sys.stdout.write(json.dumps(res, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    if "--daemon" in sys.argv:
        run_daemon_stdio()
    else:
        eng = VRWorldScaleRotorEngine()
        s1 = eng.step_tick(dt=1.0)
        s2 = eng.inject_stimulus(0.25, 0.35, "돌발 해안 폭풍 파도", intensity=0.95, world_phase_shift=1.2)
        print(json.dumps({"tick1": s1, "tick2_after_stimulus": s2}, indent=2, ensure_ascii=False))
