"""
causal_mmorpg_sandbox.py
===========================
시공간 인과 텐서 MMORPG 가상 샌드박스 (Spatiotemporal Causal Tensor MMORPG Sandbox)

핵심 철학:
- "Do not calculate, let it flow."
- "판단과 분별 자체를 공간의 곡률이나 텐서의 기하학적 결합으로 내장한다."
- 1차원 이진 스캔(Polling)과 조건문(if-else)을 완전히 거세하고,
  고차원 연속 매니폴드 장(Continuous Manifold Field)의 구속적 동역학(Constrained Dynamics)과
  텐서 로터(Tensor Rotor)의 위상 회전, 위상 공명(Phase Resonance)으로 시스템을 구동합니다.
- NPC는 플레이어를 단순 ID나 거리 좌표가 아닌 접근 속도, 공격성향 등을 담은 '상대적 파동 벡터'로 수용합니다.
- 모든 존재는 RGB 크로매틱 벡터(Flux, Order, Entropy)를 보존하고 상호작용합니다.
- [Dimensional Phase Inversion] 물리 공간의 낙하(Gravity)와 대비되는, 추상적/감정적 전이 장(Mental/Conceptual Field)을 모델링하여
  개념(예: "생각", "은혜")이 입력될 때 텐서 영향력을 추상 위상 축으로 굴절(Refraction)시킵니다.
"""

import math
import numpy as np
from typing import Dict, List, Tuple, Any, Optional

class CausalSandboxAgent:
    """
    [Causal Sandbox Agent]
    3D 위치, 속도, 쿼터니언/클리포드 텐서 로터, 그리고 RGB 크로매틱 벡터를 지닌 지각 주체.
    - [Dimensional Phase Inversion] 추상/정신 위상 공간(Mental Coordinate) 탑재.
    - [Fractal Invariance Forces] 결핍(Void), 진정성(Authenticity), 자성(Magnetism), 장력 진동(Vibration) 탑재.
    """
    def __init__(
        self,
        agent_id: str,
        name: str,
        is_player: bool = False,
        position: Optional[np.ndarray] = None,
        velocity: Optional[np.ndarray] = None,
        chromatic_vector: Optional[np.ndarray] = None,
        mass: float = 1.0,
        perspective: str = "Neutral",
        void_vector: Optional[np.ndarray] = None,
        authenticity: float = 1.0
    ):
        self.id = agent_id
        self.name = name
        self.is_player = is_player
        self.mass = mass
        self.perspective = perspective

        # 3D 위치 및 속도 (Continuous spatial state)
        self.position = np.array(position, dtype=np.float32) if position is not None else np.zeros(3, dtype=np.float32)
        self.velocity = np.array(velocity, dtype=np.float32) if velocity is not None else np.zeros(3, dtype=np.float32)

        # [Dimensional Phase Inversion] 추상/정신 공간 상의 3D 좌표 및 속도 (감정 활성화, 인지 긴밀도 등)
        self.mental_position = np.zeros(3, dtype=np.float32)
        self.mental_velocity = np.zeros(3, dtype=np.float32)

        # 3D 쿼터니언 로터: [w, x, y, z] - 내면의 감정/행동 상태 (공포, 호의, 적대 등)
        # 기본적으로 neutral 상태로 초기화 [1.0, 0.0, 0.0, 0.0]
        self.rotor = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        # RGB 크로매틱 벡터: [Red (Flux), Blue (Order/Resistance), Yellow (Entropy)]
        self.chromatic_vector = np.array(chromatic_vector, dtype=np.float32) if chromatic_vector is not None else np.array([0.33, 0.33, 0.34], dtype=np.float32)

        # [Fractal Invariance] 개체의 결핍(Void) 3D 벡터: 상대방이 메워줄 때 상생(인력) 발현
        self.void_vector = np.array(void_vector, dtype=np.float32) if void_vector is not None else np.zeros(3, dtype=np.float32)

        # [Fractal Invariance] 개체의 진정성 및 명예/역사 가중치 (자성장 형성 모멘트)
        self.authenticity = float(authenticity)

        # 관계의 실(Tension)에서 전달되는 미세 진동 에너지
        self.tension_vibration = 0.0

        # 시스템 완충을 위한 임피던스
        self.impedance = 0.1

        # === docs/09 L3 Containment, Asymmetric Mapping, Growth Rings & Skepticism ===
        self.role_profile: str = "neutral"
        self.reference_frame: str = "default_frame"  # defensive_functional | social_persona
        self.fov_rad: float = math.pi * 0.65
        self.hearing_radius_m: float = 12.0
        # Asymmetric channel gains (1st shape/FOV, 2nd chroma/contrast, 3rd acoustic/wave)
        self.channel_gains: Dict[str, float] = {
            "primary_shape": 1.0,
            "secondary_chroma": 0.4,
            "tertiary_acoustic": 0.4,
        }
        self.skepticism: float = 0.25
        self.verification_resistance: float = 0.20
        self.alertness: float = 0.0
        self.breath_phase: str = "exhale"
        self.breath_rate_hz: float = 0.25
        self.search_attempts: int = 0
        self.growth_rings: List[Dict[str, Any]] = []
        self.last_l2_fold: Dict[str, Any] = {}
        self.trust_links: Dict[str, float] = {}

    def fold_l2_stimulus(
        self,
        shape_residual: float,
        chroma_residual: float,
        acoustic_residual: float,
        relative_angle_rad: float = 0.0,
        distance_m: float = 1.0,
        occluded: bool = False,
        echo_loss_ratio: float = 0.0,
        stimulus_id: str = "l2_stimulus",
    ) -> Dict[str, Any]:
        """
        Asymmetric L2 -> L3 projection contract (docs/09 §4.1):
          - Occluded stimuli NEVER enter at full visual resolution; only attenuated
            tertiary acoustic/vibration residual phase penetrates the boundary.
          - Same L2 stimulus folds into different L3 causal axes depending on
            this agent's profile, channel gains, skepticism, and reference frame.
        """
        in_fov = abs(float(relative_angle_rad)) <= (0.5 * self.fov_rad)
        in_hearing = float(distance_m) <= self.hearing_radius_m

        # Boundary containment attenuation (no full-resolution penetration behind occlusion)
        loss = float(np.clip(echo_loss_ratio, 0.0, 1.0))
        vis_gate = 0.0 if (occluded or not in_fov) else max(0.0, 1.0 - loss * 0.85)
        aud_gate = (max(0.15, 1.0 - 0.55 * loss) if occluded else 1.0) if in_hearing else 0.05

        eff_shape = float(shape_residual) * self.channel_gains["primary_shape"] * vis_gate
        eff_chroma = float(chroma_residual) * self.channel_gains["secondary_chroma"] * vis_gate
        eff_acoustic = float(acoustic_residual) * self.channel_gains["tertiary_acoustic"] * aud_gate

        # Bounded L3 state delta modulated by skepticism (slow rotor dampening)
        raw_drive = eff_shape + eff_chroma + eff_acoustic
        damped_drive = float(np.clip(raw_drive * (1.0 - 0.55 * self.skepticism), 0.0, 1.0))

        if self.reference_frame == "defensive_functional":
            threat_axis = damped_drive
            curiosity_axis = damped_drive * 0.15
            self.alertness = float(np.clip(self.alertness * 0.82 + threat_axis * 0.65, 0.0, 1.0))
            if threat_axis > 0.12:
                self.rotate_rotor(threat_axis * 0.25, np.array([1.0, 0.0, 0.0], dtype=np.float32))
        else:
            threat_axis = damped_drive * (0.35 if self.role_profile == "harin" else 0.18)
            curiosity_axis = damped_drive * (1.0 - 0.45 * self.verification_resistance)
            self.alertness = float(np.clip(self.alertness * 0.85 + max(threat_axis, curiosity_axis) * 0.5, 0.0, 1.0))
            if curiosity_axis > 0.10:
                self.rotate_rotor(curiosity_axis * 0.22, np.array([0.0, 0.0, 1.0], dtype=np.float32))

        self.breath_rate_hz = float(0.22 + 1.98 * self.alertness)
        self.breath_phase = "exhale" if self.alertness < 0.30 else ("pause" if self.alertness < 0.62 else "inhale")
        if damped_drive >= 0.18 and not occluded:
            self.search_attempts += 1

        fold = {
            "agent_id": self.id,
            "role_profile": self.role_profile,
            "reference_frame": self.reference_frame,
            "stimulus_id": stimulus_id,
            "occluded": bool(occluded),
            "penetration_mode": "attenuated_residual_only" if occluded else ("fov_direct" if in_fov else "peripheral_wave"),
            "effective_channels": {
                "shape": round(eff_shape, 4),
                "chroma": round(eff_chroma, 4),
                "acoustic": round(eff_acoustic, 4),
            },
            "folded_axes": {
                "threat": round(threat_axis, 4),
                "curiosity": round(curiosity_axis, 4),
            },
            "alertness": round(self.alertness, 4),
            "skepticism": round(self.skepticism, 4),
            "breath_phase": self.breath_phase,
            "breath_rate_hz": round(self.breath_rate_hz, 4),
        }
        self.last_l2_fold = fold
        return fold

    def revise_precision_from_error(
        self,
        shape_err: float,
        chroma_err: float,
        acoustic_err: float,
        lr: float = 0.06,
    ) -> Dict[str, float]:
        """
        Predictive-coding precision weighting:
        Revises channel gains online from real observed residual variance so
        channels are NOT frozen at hardcoded initial dicts.
        """
        errs = np.array([
            max(0.0, float(shape_err)),
            max(0.0, float(chroma_err)),
            max(0.0, float(acoustic_err)),
        ], dtype=np.float64)
        mean_e = float(np.mean(errs)) + 1e-6
        keys = ("primary_shape", "secondary_chroma", "tertiary_acoustic")
        for k, e in zip(keys, errs):
            # Shift gain smoothly toward channels carrying informative residual
            rel = float(np.clip(e / mean_e, 0.2, 2.0))
            updated = (1.0 - lr) * self.channel_gains[k] + lr * rel
            self.channel_gains[k] = round(float(np.clip(updated, 0.05, 2.0)), 5)
        return dict(self.channel_gains)

    def export_agent_state(self) -> Dict[str, Any]:
        """Persist evolved L3 rotor/precision/skepticism/rings to elysia_concept_rotors.db."""
        return {
            "agent_id": self.id,
            "role_profile": self.role_profile,
            "reference_frame": self.reference_frame,
            "channel_gains": dict(self.channel_gains),
            "skepticism": round(float(self.skepticism), 5),
            "verification_resistance": round(float(self.verification_resistance), 5),
            "alertness": round(float(self.alertness), 5),
            "rotor": [round(float(x), 5) for x in self.rotor.tolist()],
            "search_attempts": int(self.search_attempts),
            "growth_rings": list(self.growth_rings[-32:]),
            "trust_links": {k: round(float(v), 5) for k, v in self.trust_links.items()},
        }

    def load_agent_state(self, state: Dict[str, Any]) -> None:
        """Restore persisted L3 state so Run N+1 continues from Run N's experience."""
        if not isinstance(state, dict):
            return
        cg = state.get("channel_gains")
        if isinstance(cg, dict):
            for k in ("primary_shape", "secondary_chroma", "tertiary_acoustic"):
                if k in cg:
                    self.channel_gains[k] = float(np.clip(float(cg[k]), 0.05, 2.0))
        if "skepticism" in state:
            self.skepticism = float(np.clip(float(state["skepticism"]), 0.0, 0.95))
        if "verification_resistance" in state:
            self.verification_resistance = float(np.clip(float(state["verification_resistance"]), 0.0, 0.95))
        if "alertness" in state:
            self.alertness = float(np.clip(float(state["alertness"]), 0.0, 1.0))
        if isinstance(state.get("rotor"), list) and len(state["rotor"]) == 4:
            r = np.asarray(state["rotor"], dtype=np.float32)
            rn = float(np.linalg.norm(r))
            if rn > 1e-6:
                self.rotor = r / rn
        if isinstance(state.get("growth_rings"), list):
            self.growth_rings = list(state["growth_rings"][-64:])
        if isinstance(state.get("trust_links"), dict):
            self.trust_links = {str(k): float(v) for k, v in state["trust_links"].items()}

    def imprint_growth_ring(
        self,
        event_kind: str,
        residual: float,
        was_decoy: bool = False,
        cycle_index: int = 0,
    ) -> Dict[str, Any]:
        """
        Slow-timescale growth ring imprinting (Exp D/F/I):
        Repeated decoy deceptions permanently raise skepticism & bias threshold
        so exploration effort shrinks on subsequent similar stimuli.
        """
        if was_decoy:
            delta_s = min(0.18, 0.04 + 0.12 * float(residual))
            self.skepticism = float(np.clip(self.skepticism + delta_s, 0.0, 0.92))
            self.verification_resistance = float(np.clip(self.verification_resistance + delta_s * 0.6, 0.0, 0.95))
            # Reduce wasted reactive search attempts as skepticism consolidates
            self.search_attempts = max(1, int(round(self.search_attempts * (1.0 - 0.15))))
        else:
            self.skepticism = float(np.clip(self.skepticism - 0.015, 0.05, 0.92))

        ring = {
            "ring_index": len(self.growth_rings),
            "cycle_index": int(cycle_index),
            "event_kind": event_kind,
            "residual": round(float(residual), 4),
            "was_decoy": bool(was_decoy),
            "skepticism_after": round(self.skepticism, 4),
            "verification_resistance_after": round(self.verification_resistance, 4),
        }
        self.growth_rings.append(ring)
        if len(self.growth_rings) > 64:
            self.growth_rings = self.growth_rings[-64:]
        return ring

    @property
    def magnetic_moment(self) -> float:
        """
        자성장 형성 모멘트 = mass * authenticity * (1.0 + chromatic_vector[1] Order) * ||rotor||
        """
        return self.mass * self.authenticity * (1.0 + self.chromatic_vector[1])

    def rotate_rotor(self, angle: float, axis: np.ndarray) -> None:
        """
        주어진 축(axis)과 각도(angle)에 따라 텐서 로터를 회전시킵니다 (Quaternion rotation).
        """
        norm = np.linalg.norm(axis)
        if norm < 1e-6:
            return
        axis_normalized = axis / norm
        sin_half = math.sin(angle / 2.0)
        cos_half = math.cos(angle / 2.0)

        r_new = np.array([
            cos_half,
            axis_normalized[0] * sin_half,
            axis_normalized[1] * sin_half,
            axis_normalized[2] * sin_half
        ], dtype=np.float32)

        # Quaternion Multiplication: self.rotor = r_new * self.rotor
        w1, x1, y1, z1 = r_new
        w2, x2, y2, z2 = self.rotor

        self.rotor = np.array([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2
        ], dtype=np.float32)

        # Normalize rotor to avoid precision decay
        r_norm = np.linalg.norm(self.rotor)
        if r_norm > 1e-6:
            self.rotor /= r_norm

    def get_action_state(self) -> Tuple[str, float]:
        """
        로터의 성분(위상)에 따라 어떠한 조건문(if-else) 분기도 없이
        내적과 내면의 좌표 사영을 통해 가장 강렬하게 활성화된 상태를 출력합니다.
        - [1.0, 0.0, 0.0, 0.0]에 가까울수록 PEACEFUL
        - x가 높을수록 AGGRESSIVE / FIGHT
        - y가 높을수록 FLEE / FEAR
        - z가 높을수록 COOPERATIVE / COMPROMISE
        """
        w, x, y, z = self.rotor
        states = ["PEACEFUL", "AGGRESSIVE", "FLEE", "COOPERATIVE"]
        scores = [w, x, y, z]
        idx = int(np.argmax(scores))
        return states[idx], float(scores[idx])


class ContinuousWorldManifold:
    """
    [Continuous World Manifold]
    격자가 존재하지 않는 연속적인 가우시안 포텐셜 장(Potential Field).
    영토 자원 및 기후의 흐름, 플레이어의 사냥 행위에 따른 인과 전위차를 계산합니다.
    """
    def __init__(self, size: float = 100.0, sigma: float = 15.0):
        self.size = size
        self.sigma = sigma
        # 자원의 소스/싱크 노드: {"pos": np.ndarray, "intensity": float, "type": str}
        self.potential_nodes: List[Dict[str, Any]] = []

    def inject_potential(self, pos: np.ndarray, intensity: float, node_type: str = "resource") -> None:
        self.potential_nodes.append({
            "pos": np.array(pos, dtype=np.float32),
            "intensity": intensity,
            "type": node_type
        })

    def get_potential_at(self, pos: np.ndarray) -> float:
        """
        주어진 3D 위치에서 모든 포텐셜 노드들이 발생시키는 전위차의 가우시안 합을 구합니다.
        (O(N) computation over nodes, no grids)
        """
        total_pot = 0.0
        for node in self.potential_nodes:
            diff = pos - node["pos"]
            dist_sq = np.sum(diff ** 2)
            # Gaussian distribution: V = intensity * exp(-d^2 / (2 * sigma^2))
            val = node["intensity"] * math.exp(-dist_sq / (2.0 * (self.sigma ** 2)))
            total_pot += val
        return total_pot

    def get_gradient_at(self, pos: np.ndarray) -> np.ndarray:
        """
        특정 위치에서 포텐셜의 그래디언트(경사도)를 해석적으로 구합니다 (Force field).
        V_grad = - (diff / sigma^2) * V
        """
        grad = np.zeros(3, dtype=np.float32)
        for node in self.potential_nodes:
            diff = pos - node["pos"]
            dist_sq = np.sum(diff ** 2)
            val = node["intensity"] * math.exp(-dist_sq / (2.0 * (self.sigma ** 2)))
            # Analytical gradient of Gaussian
            node_grad = - (diff / (self.sigma ** 2)) * val
            grad += node_grad
        return grad


class BranchlessResonanceScheduler:
    """
    [Branchless Resonance Scheduler]
    조건문(if-else) 없이 순수 텐서 수축(Tensor Contraction)과 라그랑지안 구속조건 동역학으로
    세상을 흐르게 만드는 무분기 연산 장치.
    """
    def __init__(self, manifold: ContinuousWorldManifold, learning_rate: float = 0.05):
        self.manifold = manifold
        self.agents: List[CausalSandboxAgent] = []
        self.lr = learning_rate

    def add_agent(self, agent: CausalSandboxAgent) -> None:
        self.agents.append(agent)

    def step(self, dt: float, input_concept: Optional[str] = None) -> Dict[str, Any]:
        """
        단 하나의 프레임도 조건문 분기나 O(N^2) 거리 검색 루프 없이,
        전체 개체를 텐서 행렬로 묶어 대수적으로 해결합니다.
        - [Dimensional Phase Inversion] 입력 개념(input_concept)의 추상성/비유성을
          자동 감지(Refraction)하여 물리 축과 추상 정신 축 간의 전위 정렬을 동적으로 결정합니다.
        """
        num_agents = len(self.agents)
        if num_agents == 0:
            return {"status": "empty"}

        # 1. 추상 비유 굴절률(Metaphorical Refraction Index) 판별
        # "생각", "감정", "은혜" 등의 추상 단어는 1.0(완전 비유), "사과", "돌" 등의 단어는 0.0(완전 물리)
        refraction_index = 0.0
        if input_concept:
            abstract_keywords = ["thought", "emotion", "grace", "love", "spirit", "생각", "감정", "은혜", "사랑", "영혼"]
            if any(kw in input_concept.lower() for kw in abstract_keywords):
                refraction_index = 1.0

        # 2. 속성들을 텐서 행렬로 정렬
        # Positions: [N, 3]
        positions = np.array([a.position for a in self.agents], dtype=np.float32)
        mental_positions = np.array([a.mental_position for a in self.agents], dtype=np.float32)

        # Rotors: [N, 4]
        rotors = np.array([a.rotor for a in self.agents], dtype=np.float32)
        chromatics = np.array([a.chromatic_vector for a in self.agents], dtype=np.float32)

        # 3. 개체 간의 상호작용 위상 공명 계산 (O(N^2) tensor contraction)
        diff_pos = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]
        dist_sq = np.sum(diff_pos ** 2, axis=-1)

        sigma_sq = self.manifold.sigma ** 2
        influence_matrix = np.exp(-dist_sq / (2.0 * sigma_sq))
        np.fill_diagonal(influence_matrix, 0.0)

        # 4. 로터 내적 및 위상차 계산 (Resonance vs Mismatch)
        rotor_inner_product = np.dot(rotors, rotors.T)
        resonance_tension = influence_matrix * (1.0 - (rotor_inner_product ** 2))
        max_tension_gap = float(np.max(resonance_tension)) if num_agents > 0 else 0.0

        # ---------------------------------------------------------------------
        # [Fractal Invariance 4 Causal Force Field Dynamics]
        # ---------------------------------------------------------------------
        # 1) 상생(상충 결핍 메움)과 상극(척력 및 마찰/열 생성)
        #    - 상생(인력 F_attraction): 상대방의 chromatic / rotor가 내 void_vector를 충족할 때 발생
        #    - 상극(척력 F_repulsion & Friction Heat): 방향성 및 결핍의 거부/충돌 시 발생
        void_vectors = np.array([a.void_vector for a in self.agents], dtype=np.float32) # [N, 3]
        magnetic_moments = np.array([a.magnetic_moment for a in self.agents], dtype=np.float32) # [N]

        # Void alignment dot product: [N, N]
        # j가 i의 void_vector 방향과 정렬된 방향성을 제공할 때 (Void Resonance)
        void_complementarity = np.dot(void_vectors, chromatics.T) # [N, N]

        # 인력-척력 계수 M_ij:
        # rotor_inner_product > 0 이고 void_complementarity > 0 일수록 인력(Attraction, 상생)
        # rotor_inner_product < 0 이거나 세력 충돌 시 척력(Repulsion, 상극)
        attraction_repulsion_scalar = (rotor_inner_product + void_complementarity) - (1.0 - rotor_inner_product)

        # distance unit vectors: [N, N, 3]
        dists = np.sqrt(dist_sq + 1e-6)
        dir_unit = diff_pos / np.expand_dims(dists, axis=-1) # direction from j to i

        # F_att_rep = M_ij * influence_matrix * dir_unit
        attraction_repulsion_forces = np.sum(
            np.expand_dims(attraction_repulsion_scalar * influence_matrix, axis=-1) * dir_unit,
            axis=1
        ) # [N, 3]

        # 2) 장력(Tension)과 파동(Vibration) 전파
        #    상생과 상극이 동시 상충할 때 관계의 실(Tension) 형성.
        #    장력 T_ij = influence_matrix * |rotor_inner_product| * (1.0 + |attraction_repulsion_scalar|)
        #    파동 전파: 미세 자극(max_tension_gap) 시 네트워크 전체로 진동 전파
        tension_matrix = influence_matrix * np.abs(rotor_inner_product) * (1.0 + np.abs(attraction_repulsion_scalar))
        vibration_transfer = np.sum(tension_matrix * max_tension_gap, axis=1)

        # 3) 자성(Magnetism) 궤정 인력 (Magnetic Alignment & Gravitational Pull)
        #    F_mag_ij = (m_i * m_j) / (dist^2 + sigma) * dir_unit
        mag_matrix = (magnetic_moments[:, np.newaxis] * magnetic_moments[np.newaxis, :]) / (dist_sq + 10.0)
        np.fill_diagonal(mag_matrix, 0.0)
        magnetic_forces = np.sum(np.expand_dims(mag_matrix, axis=-1) * dir_unit, axis=1) # [N, 3]

        # 4) 회전력(Torque) & 공명/상쇄 (Constructive / Destructive Interference)
        #    의도 벡터와 거시적 시스템 파동(mean_velocity)의 외적 및 내적
        velocities = np.array([a.velocity for a in self.agents], dtype=np.float32)
        macro_flow = np.mean(velocities, axis=0) if num_agents > 0 else np.zeros(3, dtype=np.float32)
        macro_flow_norm = np.linalg.norm(macro_flow)

        torques = np.zeros((num_agents, 3), dtype=np.float32)
        interference_scores = np.zeros(num_agents, dtype=np.float32)

        if macro_flow_norm > 1e-5:
            macro_unit = macro_flow / macro_flow_norm
            for i, agent in enumerate(self.agents):
                agent_intent_vec = agent.velocity * agent.chromatic_vector[0] + agent.rotor[1:]
                intent_norm = np.linalg.norm(agent_intent_vec)
                if intent_norm > 1e-5:
                    intent_unit = agent_intent_vec / intent_norm
                    # Torque = intent x macro_flow
                    torques[i] = np.cross(intent_unit, macro_unit) * agent.magnetic_moment
                    # Constructive (> 0) vs Destructive (< 0) Interference = intent . macro_flow
                    interference_scores[i] = float(np.dot(intent_unit, macro_unit))

        # 5. 환경 포텐셜 그래디언트 및 외력 (경사 하강)
        env_forces = np.zeros_like(positions)
        for i, agent in enumerate(self.agents):
            env_forces[i] = - self.manifold.get_gradient_at(agent.position)

        mutual_forces = attraction_repulsion_forces + magnetic_forces

        # 6. 상태 업데이트 (무분기 동역학 및 Dimensional Phase Inversion)
        for i, agent in enumerate(self.agents):
            total_force = env_forces[i] + mutual_forces[i]
            agent.tension_vibration = float(vibration_transfer[i])

            # Apply torque to agent rotor (Quaternion rotational acceleration)
            torque_mag = np.linalg.norm(torques[i])
            if torque_mag > 1e-5:
                agent.rotate_rotor(torque_mag * dt * 0.1, torques[i])

            # 붉은색(Flux)은 운동성을 증폭시키고 푸른색(Order)은 감쇄(Damping)를 적용
            flux_boost = 1.0 + agent.chromatic_vector[0]
            order_damping = 0.95 * (1.0 - (agent.chromatic_vector[1] * 0.2))

            # [Dimensional Phase Inversion]
            # 굴절률(refraction_index)이 0.0일 때는 물리 좌표(position)만 변화시킵니다.
            # 굴절률이 1.0일 때는 물리 좌표의 이동을 100% 억제하고, 그 포스를 "추상 정신 공간(mental_position)"으로 사영합니다.
            phys_ratio = 1.0 - refraction_index
            ment_ratio = refraction_index

            # Perspective-based action adaptation
            if hasattr(agent, "perspective"):
                if agent.perspective == "Causalist":
                    # Causalist: Direct sequentials -> High Aggressiveness / Force reaction
                    # Tilt rotor towards AGGRESSIVE [w, x, y, z] by rotating around Y axis
                    if max_tension_gap > 0.1:
                        agent.rotate_rotor(0.3, np.array([0.0, 1.0, 0.0], dtype=np.float32))
                elif agent.perspective == "Structuralist":
                    # Structuralist: Topology balance -> Cooperative / Compromise reaction
                    # Tilt rotor towards COOPERATIVE by rotating around Z axis
                    if max_tension_gap > 0.1:
                        agent.rotate_rotor(0.3, np.array([0.0, 0.0, 1.0], dtype=np.float32))

            # 물리 좌표 갱신
            acceleration = total_force / agent.mass
            agent.velocity = (agent.velocity + acceleration * dt) * order_damping
            agent.position += agent.velocity * flux_boost * dt * phys_ratio

            # 추상/정신 좌표 갱신 (전위력이 정신적인 차원의 전이로 굴절되어 미끄러짐)
            agent.mental_velocity = (agent.mental_velocity + acceleration * dt) * order_damping
            agent.mental_position += agent.mental_velocity * flux_boost * dt * ment_ratio

            # 7. 로터의 위상각 회전 (User Wave Interaction)
            if not agent.is_player:
                for j, other in enumerate(self.agents):
                    if other.is_player:
                        inf = influence_matrix[i, j]
                        player_wave = other.velocity * other.chromatic_vector[0]
                        rotation_angle = inf * np.linalg.norm(player_wave) * dt * 2.0
                        if rotation_angle > 1e-5:
                            rot_axis = np.cross(diff_pos[i, j], player_wave)
                            if np.linalg.norm(rot_axis) < 1e-5:
                                rot_axis = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                            agent.rotate_rotor(rotation_angle, rot_axis)

            # 8. 크로매틱 벡터의 보존 및 전이 (Self-Outpouring Flow)
            for j, other in enumerate(self.agents):
                inf = influence_matrix[i, j]
                if inf > 1e-4:
                    entropy_diff = other.chromatic_vector[2] - agent.chromatic_vector[2]
                    flow = entropy_diff * inf * 0.1 * dt
                    agent.chromatic_vector[2] += flow
                    other.chromatic_vector[2] -= flow

            tot = np.sum(agent.chromatic_vector)
            if tot > 0:
                agent.chromatic_vector /= tot

        mean_resonance = float(np.mean(rotor_inner_product)) if num_agents > 0 else 0.0
        max_tension_gap = float(np.max(resonance_tension)) if num_agents > 0 else 0.0

        mean_vibration = float(np.mean(vibration_transfer)) if num_agents > 0 else 0.0
        mean_interference = float(np.mean(interference_scores)) if num_agents > 0 else 0.0

        return {
            "mean_resonance": round(mean_resonance, 4),
            "max_tension_gap": round(max_tension_gap, 4),
            "mean_vibration": round(mean_vibration, 4),
            "mean_interference": round(mean_interference, 4),
            "active_agents": num_agents,
            "positions": positions.tolist(),
            "mental_positions": [a.mental_position.tolist() for a in self.agents],
            "refraction_index": refraction_index,
            "rotors": rotors.tolist(),
            "chromatics": chromatics.tolist(),
            "mean_velocity_norm": float(np.mean(np.linalg.norm(np.array([a.velocity for a in self.agents]), axis=1))) if num_agents > 0 else 0.0
        }


class CausalDirectorOrchestrator:
    """
    [Causal Director Orchestrator]
    물리/정신 텐서 흐름과 크로매틱(RGB) 에너지를 실시간 연출 지시문으로 변환하는 오케스트레이터.
    - "Do not calculate, let it flow." 철학을 극대화하여 조건문(if-else) 없이 순수 대수적 수식(Branchless)으로 작동합니다.
    - 샌드박스의 위상, 공명, 맥동 엔트로피를 실시간 렌더링/연출 파라미터 JSON 구조로 무분기 변환해 냅니다.
    """
    def __init__(self):
        pass

    def orchestrate(self, report: Dict[str, Any]) -> Dict[str, Any]:
        """
        샌드박스 리포트 데이터를 실시간 연출 파라미터 구조로 대수 변환합니다.

        대수적 변환 규칙:
        - camera.shake_intensity: max_tension_gap에 비례하여 부드럽게 Sigmoid 및 1.0 클리핑
        - camera.field_of_view: mean_velocity_norm(평균 속력)에 따라 기본값 60도에서 45도(Zoom-in)까지 비선형적으로 굴절
        - camera.color_tint: chromatics의 평균 RGB 값에서 Red(Flux) 성분에 따라 붉은 화면 톤 보간
        - vfx.particle_emission_rate: max_tension_gap에 비례하여 기본 1.0배에서 최대 10.0배까지 지수적으로 폭발
        - vfx.shader_distortion: max_tension_gap에 비례하여 최대 1.0까지 선형 보간
        - audio.low_pass_cutoff: Entropy(Yellow) 고조 시 저음역 필터 컷오프 (5000Hz -> 300Hz로 깎임)
        - audio.reverb_decay: Entropy / Tension 에 비례하여 잔향 지속 시간 (1.0초 -> 6.0초)
        """
        # 입력 파라미터 추출
        tension = float(report.get("max_tension_gap", 0.0))
        resonance = float(report.get("mean_resonance", 1.0))
        refraction = float(report.get("refraction_index", 0.0))
        velocity_norm = float(report.get("mean_velocity_norm", 0.0))

        chromatics_list = report.get("chromatics", [[0.33, 0.33, 0.34]])
        chromatics_arr = np.array(chromatics_list, dtype=np.float32)
        mean_chromatic = np.mean(chromatics_arr, axis=0) if len(chromatics_arr) > 0 else np.array([0.33, 0.33, 0.34], dtype=np.float32)

        r_flux, b_order, y_entropy = mean_chromatic[0], mean_chromatic[1], mean_chromatic[2]

        # 1. camera.shake_intensity
        # Sigmoid-like mapping: tanh to smoothly scale tension to [0, 1.0]
        shake_intensity = float(math.tanh(tension * 1.5))

        # 2. camera.field_of_view
        # Base FOV: 60 degrees. High velocity zooms in down to 45.
        # Use exponential decay: 45.0 + 15.0 * exp(-velocity_norm * 0.5)
        field_of_view = float(45.0 + 15.0 * math.exp(-velocity_norm * 0.3))

        # 3. camera.color_tint
        # Base color is [1.0, 1.0, 1.0]. Red tint increases with r_flux.
        # Blue tint decreases, Green tint decreases slightly as Red increases.
        # Branchless interpolation:
        color_tint = [
            float(0.8 + 0.2 * r_flux),
            float(0.8 * (1.0 - 0.5 * r_flux)),
            float(0.8 * (1.0 - 0.7 * r_flux))
        ]

        # 4. vfx.particle_emission_rate
        # Exponential explosion based on tension: 1.0 + 9.0 * (1.0 - exp(-tension * 2.0))
        particle_emission_rate = float(1.0 + 9.0 * (1.0 - math.exp(-tension * 1.5)))

        # 5. vfx.shader_distortion
        # Pure linear mapping capped at 1.0: min(1.0, tension)
        shader_distortion = float(min(1.0, tension))

        # 6. audio.low_pass_cutoff
        # High Entropy (y_entropy) lowers the cutoff from 5000Hz down to 300Hz.
        # Formula: 300.0 + 4700.0 * exp(-y_entropy * 3.0)
        low_pass_cutoff = float(300.0 + 4700.0 * math.exp(-y_entropy * 2.5))

        # 7. audio.reverb_decay
        # Decay time scales from 1.0s to 6.0s based on entropy and tension.
        # Decay = 1.0 + 5.0 * tanh(y_entropy * 1.5 + tension * 0.5)
        reverb_decay = float(1.0 + 5.0 * math.tanh(y_entropy * 1.2 + tension * 0.4))

        return {
            "camera": {
                "shake_intensity": round(shake_intensity, 4),
                "field_of_view": round(field_of_view, 4),
                "color_tint": [round(c, 4) for c in color_tint]
            },
            "vfx": {
                "particle_emission_rate": round(particle_emission_rate, 4),
                "shader_distortion": round(shader_distortion, 4)
            },
            "audio": {
                "low_pass_cutoff": round(low_pass_cutoff, 4),
                "reverb_decay": round(reverb_decay, 4)
            }
        }


def build_exp_f_agents() -> List[CausalSandboxAgent]:
    """
    Exp F canonical multi-agent profiles sharing one L2 boundary field:
      - Guard: static occlusion FOV cone + moderate acoustic threshold
      - Wave-Stalker: visual blindspot + 360deg extreme sensitivity to 3rd acoustic/wave channel
      - Chroma-Sentinel: extreme sensitivity to 2nd chroma/contrast channel
    """
    guard = CausalSandboxAgent(
        agent_id="exp_f_guard",
        name="Guard",
        position=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        chromatic_vector=np.array([0.25, 0.55, 0.20], dtype=np.float32),
        mass=1.4,
        perspective="Causalist",
    )
    guard.role_profile = "guard"
    guard.reference_frame = "defensive_functional"
    guard.fov_rad = math.radians(95.0)
    guard.hearing_radius_m = 10.0
    guard.channel_gains = {"primary_shape": 1.0, "secondary_chroma": 0.35, "tertiary_acoustic": 0.55}
    guard.skepticism = 0.30

    stalker = CausalSandboxAgent(
        agent_id="exp_f_wave_stalker",
        name="Wave-Stalker",
        position=np.array([4.0, 0.0, 2.0], dtype=np.float32),
        chromatic_vector=np.array([0.60, 0.15, 0.25], dtype=np.float32),
        mass=1.1,
        perspective="Causalist",
    )
    stalker.role_profile = "wave_stalker"
    stalker.reference_frame = "defensive_functional"
    stalker.fov_rad = math.radians(20.0)  # severe visual blindspot
    stalker.hearing_radius_m = 22.0
    stalker.channel_gains = {"primary_shape": 0.12, "secondary_chroma": 0.08, "tertiary_acoustic": 1.45}
    stalker.skepticism = 0.15

    sentinel = CausalSandboxAgent(
        agent_id="exp_f_chroma_sentinel",
        name="Chroma-Sentinel",
        position=np.array([-4.0, 0.0, 2.5], dtype=np.float32),
        chromatic_vector=np.array([0.30, 0.45, 0.25], dtype=np.float32),
        mass=1.2,
        perspective="Structuralist",
    )
    sentinel.role_profile = "chroma_sentinel"
    sentinel.reference_frame = "defensive_functional"
    sentinel.fov_rad = math.radians(130.0)
    sentinel.hearing_radius_m = 6.0
    sentinel.channel_gains = {"primary_shape": 0.55, "secondary_chroma": 1.50, "tertiary_acoustic": 0.12}
    sentinel.skepticism = 0.22

    return [guard, stalker, sentinel]


def build_persona_plaza_agents() -> List[CausalSandboxAgent]:
    """
    Exp I Living Persona Plaza (4 asymmetric personas sharing one L4 plaza):
      - Jian (지안): architectural/spatial occlusion mapping
      - Harin (하린): rapid reflex/TTC/balance recovery
      - Doyun (도윤): skeptical verification anchor (echo-chamber resistance)
      - Seoa (서아): high-curiosity tertiary acoustic tracker
    """
    specs = [
        ("plaza_jian", "지안 (Jian)", "jian", [-3.0, 0.0, -2.0], [0.22, 0.56, 0.22], 110.0, 10.0,
         {"primary_shape": 1.25, "secondary_chroma": 0.55, "tertiary_acoustic": 0.35}, 0.38, 0.45),
        ("plaza_harin", "하린 (Harin)", "harin", [3.0, 0.0, -2.0], [0.58, 0.22, 0.20], 120.0, 12.0,
         {"primary_shape": 1.15, "secondary_chroma": 0.45, "tertiary_acoustic": 0.70}, 0.20, 0.22),
        ("plaza_doyun", "도윤 (Doyun)", "doyun", [0.0, 0.0, 3.0], [0.18, 0.64, 0.18], 100.0, 9.0,
         {"primary_shape": 0.90, "secondary_chroma": 0.50, "tertiary_acoustic": 0.30}, 0.72, 0.82),
        ("plaza_seoa", "서아 (Seoa)", "seoa", [0.5, 0.0, -3.5], [0.46, 0.20, 0.34], 95.0, 20.0,
         {"primary_shape": 0.55, "secondary_chroma": 0.40, "tertiary_acoustic": 1.35}, 0.12, 0.14),
    ]
    agents: List[CausalSandboxAgent] = []
    for aid, name, role, pos, chroma, fov_deg, hear_r, gains, skep, v_res in specs:
        a = CausalSandboxAgent(
            agent_id=aid,
            name=name,
            position=np.array(pos, dtype=np.float32),
            chromatic_vector=np.array(chroma, dtype=np.float32),
            mass=1.0,
            perspective="Structuralist",
        )
        a.role_profile = role
        a.reference_frame = "social_persona"
        a.fov_rad = math.radians(fov_deg)
        a.hearing_radius_m = hear_r
        a.channel_gains = dict(gains)
        a.skepticism = skep
        a.verification_resistance = v_res
        agents.append(a)
    # Initialize peer trust links
    for a in agents:
        for b in agents:
            if a.id != b.id:
                a.trust_links[b.id] = 0.55
    return agents


def propagate_social_parallax_event(
    agents: List[CausalSandboxAgent],
    source_agent_id: str,
    signal_strength: float,
    damping: float = 0.62,
    echo_chamber_cap: float = 0.85,
) -> Dict[str, Any]:
    """
    Event-based epistemic dialogue/alert propagation decoupled from 60Hz physics tick.
    Applies distance attenuation AND Doyun/skeptic verification resistance to prevent
    runaway echo-chamber amplification.
    """
    src = next((a for a in agents if a.id == source_agent_id), None)
    if src is None:
        return {"status": "missing_source", "propagated": []}

    propagated: List[Dict[str, Any]] = []
    anchor_damping = 1.0
    for a in agents:
        if a.id == src.id:
            continue
        dist = float(np.linalg.norm(a.position - src.position))
        spatial_decay = math.exp(-dist / max(a.hearing_radius_m, 1.0))
        trust = float(a.trust_links.get(src.id, 0.5))
        # Skeptical anchor dampens unverified rumor spread
        resistance = float(np.clip(a.verification_resistance, 0.0, 0.95))
        received = float(np.clip(signal_strength * spatial_decay * trust * damping * (1.0 - resistance), 0.0, echo_chamber_cap))
        a.alertness = float(np.clip(a.alertness + received, 0.0, echo_chamber_cap))
        a.breath_rate_hz = float(0.22 + 1.98 * a.alertness)
        if a.role_profile == "doyun":
            # Compute damping directly from Doyun's live verification_resistance (no magic 0.72!)
            live_damp = float(np.clip(1.0 - resistance * min(1.0, signal_strength) * 0.55, 0.25, 1.0))
            anchor_damping = min(anchor_damping, live_damp)
        propagated.append({
            "target_id": a.id,
            "role": a.role_profile,
            "distance_m": round(dist, 3),
            "received_parallax": round(received, 4),
            "verification_resistance": round(resistance, 4),
            "alertness_after": round(a.alertness, 4),
        })

    if anchor_damping < 1.0:
        for a in agents:
            if a.id != src.id and a.role_profile != "doyun":
                a.alertness = float(a.alertness * anchor_damping)

    return {
        "status": "ok",
        "source_id": src.id,
        "source_role": src.role_profile,
        "input_strength": round(float(signal_strength), 4),
        "anchor_damping_applied": round(anchor_damping, 4),
        "propagated": propagated,
    }


def build_coherence_sync_chain(
    l0_hw: Dict[str, Any],
    l1_runtime: Dict[str, Any],
    l2_event: Dict[str, Any],
    agents: List[CausalSandboxAgent],
    observer_note: str = "l5_observer_pending",
) -> Dict[str, Any]:
    """
    Replaces flat hardcoded Korean prose templates / arbitrary single coherence score
    with a factual L0 -> L1 -> L2 -> L3 -> L4 -> L5 causal witness synchronization chain.
    """
    alert_values = [round(a.alertness, 4) for a in agents]
    asymmetry_spread = float(max(alert_values) - min(alert_values)) if len(alert_values) >= 2 else 0.0
    l2_occluded = bool(l2_event.get("boundary_type") in ("static_occlusion", "dynamic_occlusion", "echo_shadow"))
    occluded_violations = [
        a.id for a in agents
        if l2_occluded and a.last_l2_fold.get("penetration_mode") == "fov_direct"
    ]
    chain_nodes = [
        {"layer": "L0", "unit": "MiB/Hz", "state": l0_hw},
        {"layer": "L1", "unit": "ms/B", "state": l1_runtime},
        {
            "layer": "L2",
            "unit": "s/m/frame",
            "boundary_type": l2_event.get("boundary_type", "clear"),
            "breath_phase": l2_event.get("rotor_state", {}).get("breath_phase"),
            "observed_residual": l2_event.get("observed_residual"),
            "unobserved_phase_kept": l2_event.get("unobserved_phase_kept", True),
            "sync_anchor": True,
        },
        {
            "layer": "L3",
            "unit": "phase/rings",
            "agent_count": len(agents),
            "roles": [
                {
                    "id": a.id,
                    "role": a.role_profile,
                    "reference_frame": a.reference_frame,
                    "alertness": round(a.alertness, 4),
                    "skepticism": round(a.skepticism, 4),
                    "growth_rings": len(a.growth_rings),
                    "penetration_mode": a.last_l2_fold.get("penetration_mode"),
                }
                for a in agents
            ],
        },
        {
            "layer": "L4",
            "unit": "m/parallax",
            "asymmetry_spread": round(asymmetry_spread, 4),
            "max_alertness": round(max(alert_values), 4) if alert_values else 0.0,
        },
        {
            "layer": "L5",
            "unit": "observer_s",
            "observer_boundary": observer_note,
        },
    ]

    # docs/09 §6 contract verification
    contract_violations: List[str] = []
    sc = l2_event.get("scale_contract", {}).get("contract_check", {})
    contract_violations.extend(sc.get("violations", []))
    if len(agents) >= 2 and float(l2_event.get("observed_residual", 0.0)) > 0.15 and asymmetry_spread < 1e-4:
        contract_violations.append("asymmetry_collapse")
    if occluded_violations:
        contract_violations.append(f"unattenuated_occlusion_penetration:{occluded_violations}")

    return {
        "schema": "CoherenceSyncChain.v1",
        "sync_anchor_layer": "L2",
        "chain": chain_nodes,
        "contract_violations": contract_violations,
        "contract_ok": len(contract_violations) == 0,
    }
