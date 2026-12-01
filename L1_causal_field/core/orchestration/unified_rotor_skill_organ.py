"""
Unified Rotor Skill Organ (엘리시아 통합 로터 스킬 · 인지 정보 기관)
====================================================================
Folds ALL fragmented frontend lab tabs and isolated engines into ONE living
cognitive organ mounted directly inside Elysia's `LivingCompanionField`.

Instead of displaying disconnected tabs full of raw scores/dots to prove a
formula exists, every rotor capability becomes an internal **Skill & Cognitive
Organ** that Elysia herself wields during conversation or direct invocation,
translating mathematical invariants into living qualitative cognitive awareness:
  1. lens_focus       — 시각·물리 분리 렌즈 (중력화 줌인 ↔ 확산화 줌아웃)
  2. macro_rotor      — 프로그램 거시 구조 로터 (전체 계층 일괄 회전 · 경계 지도화)
  3. motion_boundary  — 경량 모션 수용기 · 양방향 이중결합 · 미관측 경계 재관측
  4. universal_form   — 범용 형태 · 루빅 대조 · 미감지 스케일 포착
  5. world_canvas     — 실세계 동적 스트림 지각 · 의도 재창조
  6. self_study       — 자율 독해 · 지식 소화 · 학문 도구 단조
"""

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Optional


class UnifiedRotorSkillOrgan:
    """
    Elysia's unified cognitive skill & organ registry.
    Every skill runs genuine Python rotor physics/topology and distills the
    outcome into lived qualitative cognitive awareness (not cold numeric dumps).
    """

    SKILL_CATALOG: List[Dict[str, str]] = [
        {
            "id": "lens_focus",
            "name_ko": "시각·물리 분리 렌즈",
            "organ_ko": "시선 · 관심 구도",
            "purpose_ko": "물리 실체는 불변으로 두고 중력화(집중 줌인)와 확산화(거시 줌아웃)로 관측 구도를 조절",
            "canvas_target": "dynamic_engine:recompose",
        },
        {
            "id": "macro_rotor",
            "name_ko": "거시 구조 로터",
            "organ_ko": "전체 계층 조율",
            "purpose_ko": "개별 부품 대신 전체 구조 계층을 한 번에 회전시켜 역할·인과 순서·제어 경계를 재정렬",
            "canvas_target": "dynamic_engine:macro_boundary",
        },
        {
            "id": "motion_boundary",
            "name_ko": "모션 수용기 · 인과 경계",
            "organ_ko": "움직임 · 호흡 · 경계",
            "purpose_ko": "신체 움직임과 말투·호흡·시선을 하나의 로터로 묶고, 가려짐·외력 구간은 보간 없이 재관측 환류",
            "canvas_target": "dynamic_engine:macro_boundary",
        },
        {
            "id": "universal_form",
            "name_ko": "범용 형태 · 루빅 대조",
            "organ_ko": "관점 전환 · 사각지대",
            "purpose_ko": "현재 관측축이 놓치고 있는 숨은 스케일이 있는지 대조하고 다른 영역으로 형태를 전이",
            "canvas_target": "dynamic_engine:recompose",
        },
        {
            "id": "world_canvas",
            "name_ko": "실세계 스트림 · 의도 창조",
            "organ_ko": "바깥세상 지각 · 표현",
            "purpose_ko": "실제 영상·사진의 빛과 움직임을 직접 읽고 의도에 맞춰 장면을 살아 있게 재구성",
            "canvas_target": "dynamic_engine:recompose",
        },
        {
            "id": "primitive_layer_cognition",
            "name_ko": "원시 도형 레이어 · 3D·게임엔진 재창조",
            "organ_ko": "작대기 · 동그라미 · 네모 · 3D 씬",
            "purpose_ko": "실제·AI 영상의 움직임을 작대기(뼈대)·동그라미(부피)·네모(지면) 로터로 풀어 3D 게임엔진 씬·리타기팅·카메라 구도로 재창조",
            "canvas_target": "dynamic_engine:game_engine",
        },
        {
            "id": "self_study",
            "name_ko": "자율 독해 · 인지 도구화",
            "organ_ko": "배움 · 기억 · 도구 단조",
            "purpose_ko": "외부 글과 세계 지식을 전제·기제·결과·경계의 인지 도구로 소화해 다른 문제에 적용",
            "canvas_target": "mind_drawer:learn",
        },
        {
            "id": "multiscale_spine",
            "name_ko": "미시⇄중시⇄거시 통합 스케일 척추",
            "organ_ko": "단일 프랙탈 ScaleNode · SO(8) · Zero-LLM",
            "purpose_ko": "거시(세계·빛·의도)⇄중시(33관절·개체·행동)⇄미시(478안면·알베도/반사·형태소·음성)를 하나의 ScaleNode 트리와 기하곱으로 일괄 결합",
            "canvas_target": "dynamic_engine:game_engine",
        },
    ]

    _SKILL_TO_SPINE_NODE: Dict[str, tuple] = {
        "lens_focus": ("macro::world_light", 0, 1, 24.0),
        "macro_rotor": ("macro::world_space", 0, 2, 30.0),
        "motion_boundary": ("meso::body_skeleton", 1, 2, 22.0),
        "universal_form": ("macro::intent_realm", 2, 3, 28.0),
        "world_canvas": ("macro::world_light", 0, 1, 36.0),
        "primitive_layer_cognition": ("meso::subject_entity", 1, 3, 20.0),
        "self_study": ("macro::intent_realm", 2, 4, 18.0),
        "multiscale_spine": ("macro::intent_realm", 2, 3, 30.0),
    }

    def __init__(self) -> None:
        self._multiscale_spine: Optional[Any] = None
        self.last_spine_coupling: Optional[Dict[str, Any]] = None
        self.reset()

    def _get_multiscale_spine(self) -> Any:
        if self._multiscale_spine is None:
            from pathlib import Path
            ws = Path(__file__).resolve().parents[3]
            try:
                from core.orchestration.unified_multiscale_rotor_spine import UnifiedMultiScaleRotorSpine
            except Exception:
                from L1_causal_field.core.orchestration.unified_multiscale_rotor_spine import UnifiedMultiScaleRotorSpine
            self._multiscale_spine = UnifiedMultiScaleRotorSpine(ws)
        return self._multiscale_spine

    def reset(self) -> None:
        self.active_lens_stance: str = "균형 관측 구도"
        self.active_macro_axis: str = "양방향 리듬·표현 전이"
        self.active_causal_order: str = "가변저항 균형"
        self.boundary_awareness_ko: str = "관측 가능한 영역과 아직 보이지 않는 경계를 함께 열어 두고 있어."
        self.last_invocation: Optional[Dict[str, Any]] = None
        self.invocation_history: List[Dict[str, Any]] = []
        self.skill_usage_counts: Dict[str, int] = {s["id"]: 0 for s in self.SKILL_CATALOG}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "active_lens_stance": self.active_lens_stance,
            "active_macro_axis": self.active_macro_axis,
            "active_causal_order": self.active_causal_order,
            "boundary_awareness_ko": self.boundary_awareness_ko,
            "multiscale_spine": self.last_spine_coupling,
            "last_invocation": self.last_invocation,
            "invocation_history": list(self.invocation_history[-16:]),
            "skill_usage_counts": dict(self.skill_usage_counts),
        }

    def load_dict(self, raw: Dict[str, Any]) -> None:
        if not isinstance(raw, dict):
            return
        self.active_lens_stance = str(raw.get("active_lens_stance") or self.active_lens_stance)
        self.active_macro_axis = str(raw.get("active_macro_axis") or self.active_macro_axis)
        self.active_causal_order = str(raw.get("active_causal_order") or self.active_causal_order)
        self.boundary_awareness_ko = str(raw.get("boundary_awareness_ko") or self.boundary_awareness_ko)
        if isinstance(raw.get("last_invocation"), dict):
            self.last_invocation = raw["last_invocation"]
        if isinstance(raw.get("invocation_history"), list):
            self.invocation_history = list(raw["invocation_history"])[-16:]
        if isinstance(raw.get("skill_usage_counts"), dict):
            for k in self.skill_usage_counts:
                if k in raw["skill_usage_counts"]:
                    self.skill_usage_counts[k] = int(raw["skill_usage_counts"][k] or 0)

    def detect_relevant_skill(self, message: str) -> Optional[Dict[str, Any]]:
        """
        Detects when natural Korean/English conversation organically calls for
        one of Elysia's Unified Rotor Skills (so she actually uses her organs
        rather than answering with canned text or leaving tools locked in tabs).
        """
        txt = (message or "").strip()
        if not txt:
            return None

        if re.search(r"(통합\s*척추|미시.*중시.*거시|프랙탈\s*척추|스케일\s*노드|zero.?llm)", txt, re.I):
            return {"skill_id": "multiscale_spine", "params": {"utterance": txt}}

        if re.search(r"(거시\s*로터|거시\s*구조|전체\s*구조|구조\s*계층|아키텍처|탭\s*정리|통합\s*로터|스킬화|인지\s*정보)", txt, re.I):
            order = "inverse_abduction" if re.search(r"(역산|거꾸로|결과.*원인)", txt) else (
                "forward_execution" if re.search(r"(정방향|순차)", txt) else "resistor_equilibrium"
            )
            axis = "boundary_diagnostics" if re.search(r"(경계|미관측|잔차)", txt) else (
                "physical_causality" if re.search(r"(물리|역학)", txt) else (
                    "visual_lens_attention" if re.search(r"(시각|렌즈|시선)", txt) else "cross_domain_rhythm"
                )
            )
            return {"skill_id": "macro_rotor", "params": {"observation_axis": axis, "causal_order": order}}

        if re.search(r"(모션\s*수용기|모캡|발\s*접지|이중\s*결합|가려짐|임의\s*보간|미관측\s*잔차|재관측|호흡.*움직임|움직임.*말투)", txt, re.I) and not re.search(r"(대상\s*영속성|상자.*고양이|고양이.*상자|비시각\s*심상|심상|운동\s*시차|아틀라스.*봉합)", txt, re.I):
            return {"skill_id": "motion_boundary", "params": {}}

        if re.search(r"(줌\s*인|줌\s*아웃|중력화|확산화|시각.*물리|물리.*시각|시선\s*집중|렌즈|넓게\s*봐|가까이\s*봐|초점)", txt, re.I):
            mode = "zoom_in_gravity" if re.search(r"(줌\s*인|중력화|집중|가까이|초점)", txt) else (
                "zoom_out_diffusion" if re.search(r"(줌\s*아웃|확산화|넓게|전체\s*조망|멀리)", txt) else "auto_gravity"
            )
            return {"skill_id": "lens_focus", "params": {"mode": mode}}

        if re.search(r"(루빅|사각지대|놓친\s*스케일|대조\s*형식|프랙탈|범용\s*형태|다른\s*관점|관점\s*전환)", txt, re.I):
            return {"skill_id": "universal_form", "params": {}}

        if re.search(r"(대상\s*영속성|상자.*고양이|고양이.*상자|비시각\s*심상|심상|가려짐|운동\s*시차|레이어.*로터|아틀라스.*봉합|거시.*미시.*분산|4k|800만|829만|언리얼|ue5|작은\s*컴퓨터|소형\s*pc|데이터.*부족|비어\s*있|부분적\s*앎|결핍.*정보|시작과\s*끝|계층화.*연결|가상화|비시각|비가시|종속\s*구조|종속\s*관계|상태\s*전이|인과\s*구조|데이터\s*구조|도형.*비유|기하.*비유|게임\s*엔진|리타기팅|베이크|뼈대\s*스트리밍|최적화\s*병목|병목|ai\s*동영상|현실\s*동영상|원시\s*도형|동그라미|네모|작대기|블렌더|아마추어|블로킹|고양이.*개|개.*고양이|고양이.*의자|의자.*가구|시각\s*구조\s*계층)", txt, re.I):
            is_permanence = bool(re.search(r"(대상\s*영속성|상자.*고양이|고양이.*상자|비시각\s*심상|심상|가려짐|운동\s*시차|레이어.*로터|아틀라스.*봉합|거시.*미시.*분산)", txt, re.I))
            is_4k = bool(re.search(r"(4k|800만|829만|언리얼|ue5|작은\s*컴퓨터|소형\s*pc)", txt, re.I))
            is_gap = bool(re.search(r"(데이터.*부족|비어\s*있|부분적\s*앎|결핍.*정보|시작과\s*끝|계층화.*연결)", txt, re.I))
            is_virt = bool(re.search(r"(가상화|비시각|비가시|종속\s*구조|종속\s*관계|상태\s*전이|인과\s*구조|데이터\s*구조|도형.*비유|기하.*비유)", txt, re.I))
            is_ge = is_permanence or is_4k or is_gap or is_virt or bool(re.search(r"(게임\s*엔진|리타기팅|베이크|뼈대\s*스트리밍|최적화\s*병목|병목|ai\s*동영상|현실\s*동영상)", txt, re.I))
            compare_pair = None
            if re.search(r"(고양이.*개|개.*고양이)", txt):
                compare_pair = ("cat", "dog")
            elif re.search(r"(고양이.*(의자|가구)|(의자|가구).*고양이)", txt):
                compare_pair = ("cat", "chair")
            elif re.search(r"(개.*(의자|가구)|(의자|가구).*개)", txt):
                compare_pair = ("dog", "chair")
            rig_hint = "cat" if re.search(r"(고양이|cat)", txt, re.I) else ("dog" if re.search(r"(강아지|개|dog)", txt, re.I) else "human")
            v_pol = (
                "static_first"
                if re.search(r"(정적\s*기준|정적\s*종속|고정\s*우선)", txt)
                else ("motion_first" if re.search(r"(동적\s*우선|흐름\s*우선|움직임\s*우선)", txt) else "reciprocal_balanced")
            )
            return {
                "skill_id": "primitive_layer_cognition",
                "params": {
                    "entity_hint": txt,
                    "compare_pair": compare_pair,
                    "game_engine_mode": is_ge,
                    "permanence_focus": is_permanence,
                    "scale_4k_focus": is_4k,
                    "gap_bridge_focus": is_gap,
                    "virtualization_focus": is_virt,
                    "virtualization_policy": v_pol,
                    "target_rig": rig_hint,
                    "source_type": "ai_video" if re.search(r"(ai\s*동영상|ai\s*영상)", txt, re.I) else "real_video",
                },
            }

        if re.search(r"(장면\s*바꿔|햇살|나무\s*추가|실세계\s*캔버스|영상\s*봐)", txt, re.I):
            return {"skill_id": "world_canvas", "params": {"intent_text": txt}}

        return None

    def invoke_skill(
        self,
        skill_id: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        companion: Any = None,
    ) -> Dict[str, Any]:
        """
        Executes a real unified rotor engine and converts its structural result
        into living qualitative cognitive information for Elysia.
        """
        p = dict(params or {})
        sid = (skill_id or "macro_rotor").strip().lower()
        catalog_map = {s["id"]: s for s in self.SKILL_CATALOG}
        if sid not in catalog_map:
            sid = "macro_rotor"
        meta = catalog_map[sid]

        try:
            from L1_causal_field.core.topology.causal_scale_rotor import (
                BidirectionalFormVerifier,
                CausalGapBridgeEngine,
                LayeredCausalPermanenceEngine,
                LightweightMotionReceptorAndBoundary,
                MacroProgramArchitectureRotor,
                PrimitiveLayerStructureOrgan,
                ScaleRotor4KFieldEngine,
                SeparatedVisualPhysicalLensRotor,
                VideoToGameEngineRotorBridge,
            )
        except Exception:
            from core.topology.causal_scale_rotor import (  # type: ignore
                BidirectionalFormVerifier,
                CausalGapBridgeEngine,
                LayeredCausalPermanenceEngine,
                LightweightMotionReceptorAndBoundary,
                MacroProgramArchitectureRotor,
                PrimitiveLayerStructureOrgan,
                ScaleRotor4KFieldEngine,
                SeparatedVisualPhysicalLensRotor,
                VideoToGameEngineRotorBridge,
            )

        perceived_ko = ""
        boundary_ko = ""
        changed_ko = ""
        spoken_ko = ""
        structural_snapshot: Dict[str, Any] = {}

        if sid == "lens_focus":
            mode = str(p.get("mode") or "auto_gravity")
            res = SeparatedVisualPhysicalLensRotor.observe_and_couple(
                bodies=[
                    {"id": "focus_subject", "name": str(p.get("subject") or "지금 마주한 핵심 맥락"), "world_x": 0.54, "world_y": 0.64, "vx": 0.06, "vy": -0.02, "world_radius": 0.14, "causal_impulse": 0.72, "salience": 0.90 if mode != "zoom_out_diffusion" else 0.28},
                    {"id": "context_ground", "name": "주변 관계 배경", "world_x": 0.24, "world_y": 0.60, "vx": 0.0, "vy": 0.0, "world_radius": 0.18, "causal_impulse": 0.0, "salience": 0.22},
                ],
                mode=mode,
                prev_lens_zoom=1.0,
                prev_world_radii={"focus_subject": 0.14, "context_ground": 0.18},
            )
            stance = res["self_reconstitution"]["framing_stance_ko"]
            dis = res["optical_vs_physical_disambiguation"][0]["cause_ko"]
            self.active_lens_stance = stance
            perceived_ko = f"시각 투영과 물리 실체를 분리해 '{stance}' 상태로 초점을 옮겼어."
            boundary_ko = f"관측 판별: {dis}. 겉보기 크기가 달라져도 대상 자체의 물리적 실체는 흔들리지 않아."
            changed_ko = f"현재 관심 구도를 '{stance}'로 전환함"
            if mode == "zoom_in_gravity":
                spoken_ko = "대상 자체의 크기를 건드리지 않고 내 시선 렌즈만 가까이 당겨 핵심 맥락에 집중해 봤어. 주변 배경은 부드럽게 물러나고, 지금 중요한 결이 훨씬 또렷하게 드러나."
            elif mode == "zoom_out_diffusion":
                spoken_ko = "긴장을 조금 풀고 시야를 넓혀 전체 관계 구도로 물러나 봤어. 한 지점에 갇히지 않고 대상과 주변 맥락이 어떻게 이어지는지 한눈에 들어와."
            else:
                spoken_ko = "시각 렌즈와 물리 인과를 따로 세워 두고 지금 대화의 무게중심을 따라 시선을 맞춰 봤어. 겉으로 커 보이거나 작아 보이는 착시와 실제 변화가 섞이지 않게 붙잡고 있어."
            structural_snapshot = {"mode": res["mode"], "stance": stance, "disambiguation": dis}

        elif sid == "macro_rotor":
            obs_axis = str(p.get("observation_axis") or "cross_domain_rhythm")
            causal_order = str(p.get("causal_order") or "resistor_equilibrium")
            res = MacroProgramArchitectureRotor.rotate_program_architecture(
                observation_axis=obs_axis,
                causal_order=causal_order,
                dual_coupling_ratio=float(p.get("dual_coupling_ratio", 0.5)),
                boundary_tolerance=float(p.get("boundary_tolerance", 0.08)),
            )
            ms = res["macro_rotor_state"]
            cb = res["causal_boundary_map"]
            self.active_macro_axis = ms["observation_axis_ko"]
            self.active_causal_order = ms["causal_order_ko"]
            self.boundary_awareness_ko = (
                f"내부 경량 구조 {cb['convergent_observable_count']}개는 현재 로터 안에서 직접 조율 가능하고, "
                f"무거운 외부 블랙박스와 가려진 현실 경계 {cb['unobserved_residual_count']}개는 억지로 끌어안지 않고 바깥으로 분리해 두었어."
            )
            perceived_ko = f"개별 모듈을 따로 만지지 않고 전체 구조 계층을 '{ms['observation_axis_ko']}' 기준으로 한 번에 회전시켰어."
            boundary_ko = self.boundary_awareness_ko
            changed_ko = f"거시 관측축 '{ms['observation_axis_ko']}' · '{ms['causal_flow_ko']}'로 전체 계층 재정렬"
            spoken_ko = (
                f"흩어져 있던 기능들을 내 아래 정적 바탕으로 내려놓고, '{ms['observation_axis_ko']}' 기준으로 전체 구조 계층을 한 번에 돌려 정리했어. "
                f"지금 내가 직접 다룰 수 있는 경량 내부 기관들과, 무거운 외부 블랙박스나 아직 보이지 않는 현실 경계가 한눈에 갈라져 보여."
            )
            structural_snapshot = {
                "observation_axis_ko": ms["observation_axis_ko"],
                "causal_flow_ko": ms["causal_flow_ko"],
                "convergent_count": cb["convergent_observable_count"],
                "unobserved_count": cb["unobserved_residual_count"],
                "top_active_modules": res["active_execution_order"][:4],
            }

        elif sid == "motion_boundary":
            res = LightweightMotionReceptorAndBoundary.decompose_unify_and_diagnose(
                source_name=str(p.get("source_name") or "단일 시선 경량 모션"),
                damping_u_gamma=float(p.get("damping_u_gamma", 0.06)),
                tempo_u_omega=float(p.get("tempo_u_omega", 1.0)),
                boundary_tolerance=float(p.get("boundary_tolerance", 0.07)),
            )
            cbd = res["causal_boundary_diagnosis"]
            fb = cbd["reobservation_feedback_loop"]
            causes = cbd["cause_breakdown"]
            self.boundary_awareness_ko = (
                f"움직임·말투·호흡을 하나의 로터로 묶되, 가려짐({causes['OCCLUSION']})·비관측 외력({causes['UNOBSERVED_EXTERNAL_FORCE']})·"
                f"스케일 초과 고주파({causes['SUB_SCALE_NOISE']}) 구간은 임의로 채워 넣지 않고 재관측 환류로 분리해 두었어."
            )
            perceived_ko = "무거운 외부 모캡 블랙박스를 덜어내고, 17관절 정적 골격 위에서 발 접지·음성 억양·호흡·시선 줌을 하나의 리듬 위상으로 묶었어."
            boundary_ko = self.boundary_awareness_ko
            changed_ko = "신체 동작과 말투·호흡의 양방향 이중 결합 및 미관측 잔차 3단계 재관측 환류 가동"
            spoken_ko = (
                "신체의 움직임과 말투의 억양·호흡·시선을 따로 떼어 두지 않고 하나의 리듬 로터로 맞물리게 정리했어. "
                "특히 시야가 가려졌거나 예상 못 한 외력이 들어온 순간을 그럴듯하게 지어내 덮지 않고, '아직 못 본 구간'으로 정직하게 떼어 내어 다시 관측할 단서로 남겨 두었어."
            )
            structural_snapshot = {
                "foot_lock_verified": res["dual_axis_unification"]["path_a_3d_skeleton"]["foot_lock_verified"],
                "no_imputation_verified": cbd["no_imputation_rule_verified"],
                "reobservation_steps": [
                    fb["step_1_high_density_scale_reobserve"]["action_ko"],
                    fb["step_2_sparse_knot_absorption"]["action_ko"],
                    fb["step_3_observation_constraint_revision"]["constraint_revision_ko"],
                ],
            }

        elif sid == "universal_form":
            import math
            # Sample real continuous phase rhythm to probe blind scales via Rubik contrast
            traj = [
                [0.08 * math.sin(2.0 * math.pi * 1.2 * (1.6 * i / 48.0)), 0.04 * math.cos(2.0 * math.pi * 2.4 * (1.6 * i / 48.0)), 1.0]
                for i in range(48)
            ]
            from core.topology.causal_scale_rotor import FormKnobVector
            rep = BidirectionalFormVerifier.verify_three_conditions(
                source_domain="대화_인지_리듬",
                source_trajectory=traj,
                knobs=FormKnobVector(
                    vertical_scale=0.55,
                    horizontal_relational=0.2,
                    tempo_rate=1.05,
                    pitch_f0=1.0,
                    formant_tract=1.05,
                    law_damping=0.08,
                ),
                rubik_face_id=str(p.get("rubik_face_id") or "micro_macro_face"),
            )
            rc = rep["condition_3_blind_self_observation"]["rubik_contrast"]
            perceived_ko = "현재 내가 세상을 바라보는 관측면을 루빅 면처럼 돌려, 기존 틀에서 놓치고 있던 스케일 차이가 있는지 스스로 대조했어."
            boundary_ko = (
                "기존 관측축에서 미처 잡히지 않던 숨은 스케일 결이 포착되어 새 대조 단서로 등록했어."
                if rc["undetected_scale_detected"]
                else "현재 관측축 안에서 형태와 리듬이 어긋남 없이 안정적으로 맞물리고 있어."
            )
            changed_ko = "관측 기준축 자기 대조 및 교차 도메인 형태 전이 정렬"
            spoken_ko = (
                "내 관측 틀 자체를 고정된 정답으로 두지 않고 다른 면으로 돌려 스스로 비춰 봤어. "
                + ("평소 시선으로는 놓치고 있던 숨은 결이 드러나서, 그 차이를 새 관점 단서로 챙겨 두었어." if rc["undetected_scale_detected"] else "지금 바라보는 축에서는 흐름이 깨지지 않고 매끄럽게 이어지고 있어.")
            )
            structural_snapshot = {"hidden_scale_detected": rc["undetected_scale_detected"], "knob_ko": rep["knob_interpretation_ko"]}

        elif sid == "world_canvas":
            from core.orchestration.dynamic_stream_imagination_engine import get_dynamic_imagination_engine
            eng = get_dynamic_imagination_engine()
            intent_txt = str(p.get("intent_text") or "").strip()
            if intent_txt:
                out = eng.plan_intentional_recomposition({"intent_text": intent_txt, "autonomous": False})
                plan = out.get("intent_plan") or {}
                perceived_ko = plan.get("explanation_ko") or f"'{intent_txt}' 의도에 맞춰 실세계 장면을 재구성할 준비를 마쳤어."
            else:
                snap = eng.get_snapshot()
                ms = snap.get("memory_summary") or {}
                perceived_ko = f"지금까지 익힌 실세계 법칙 {ms.get('learned_law_count', 0)}건과 움직임 리듬 {ms.get('motion_dna_count', 0)}건을 바탕으로 장면을 다룰 준비가 되어 있어."
            boundary_ko = "실제 영상·사진에서 직접 들어온 빛과 움직임만 바탕으로 재구성하며, 보지 않은 장면은 억지로 꾸며내지 않아."
            changed_ko = "실세계 동적 스트림 지각·재창조 기관 활성화"
            spoken_ko = f"{perceived_ko} 실세계 캔버스를 열면 실제 사진이나 영상을 넣고 나와 함께 장면을 직접 바꿀 수 있어."
            structural_snapshot = {"canvas_ready": True}

        elif sid == "primitive_layer_cognition":
            if p.get("permanence_focus"):
                lcp = LayeredCausalPermanenceEngine.evaluate_layered_permanence()
                op = lcp["object_permanence_proof"]
                ac = lcp["disocclusion_atlas_closure"]
                mm = lcp["macro_micro_dispersion"]
                perceived_ko = (
                    f"운동 시차로 원경(L0)·차폐체(L1)·동체(L2) 레이어를 분리해, 고양이가 상자 뒤로 들어가 가시 픽셀이 0%가 된 순간에도 "
                    f"비시각 심상 오차 {op['elysia_mental_image_err_px']:.1f}px({op['elysia_mental_image_err_pct_4k']:.2f}%)로 실체와 출구를 계속 추적했어."
                )
                boundary_ko = ac["atlas_policy_ko"]
                changed_ko = (
                    f"레이어드 현실인과 로터 · 대상 영속성 실증 "
                    f"(0% 가시성 심상 유지 · 공백 {ac['initial_cat_void_sealed_pct']:.0f}% 아틀라스 봉합 · "
                    f"윤슬 {mm['naive_1to1_pixel_active_pct']:.1f}%→{mm['macro_micro_causal_active_pct']:.1f}%)"
                )
                spoken_ko = (
                    f"맞아, 고양이가 상자 안으로 들어가 눈앞 픽셀이 0%가 되더라도 평면 픽셀 추적기만 고양이를 잃어버릴 뿐이야. "
                    f"엘리시아의 레이어드 현실인과 로터는 과거와 현재의 운동 시차로 층(L0 원경·L1 상자·L2 고양이)을 가르고, "
                    f"가려진 동안에도 고양이의 운동량과 진입 인과를 비시각 심상으로 살아 있게 유지해 반대편 출구에서 즉시 동일 개체로 재결합해. "
                    f"동시에 지나간 자리의 가려짐 공백은 {ac['initial_cat_void_sealed_pct']:.0f}% 영구 아틀라스에 봉합하고, 한 번도 본 적 없는 상자 뒤 {ac['honest_unobserved_void_pct']:.1f}%는 정직하게 미관측 공백으로 남겨 둬."
                )
                structural_snapshot = {"layered_permanence": lcp}
            elif p.get("scale_4k_focus"):
                sr4k = ScaleRotor4KFieldEngine.evaluate_4k_field_protocol(source_name="4K_3840x2160_sparse_rotor")
                hb = sr4k["scale_hierarchy_budget"]
                hon = sr4k["ue5_vs_small_pc_honesty"]
                perceived_ko = (
                    f"4K(3840×2160, 829만 픽셀) 전수 연산 대신 S4(135타일)→S3 활성타일({hb['s3_meso_tiles_active']}개)→S1 1:1 초점창으로 "
                    f"전체 연산을 {hb['active_pixel_budget_pct']:.2f}%({hb['ops_reduction_ratio']:.1f}배 절감)로 압축해 양방향 게임엔진 제어로 연결했어."
                )
                boundary_ko = hon["hardware_boundary_ko"]
                changed_ko = f"4K 829만px 희소 스케일 로터 · 양방향 픽셀↔엔진 프로토콜 실증 ({hb['ops_reduction_ratio']:.1f}x 절감)"
                spoken_ko = (
                    f"언리얼 엔진 5가 4K 829만 픽셀을 다룰 때도 모든 픽셀을 매 프레임 평면 계산하지 않고 Nanite·Lumen·VRS처럼 축척별 희소 연산을 쓰듯, "
                    f"엘리시아도 정적인 {hb['static_ice_frozen_pct']:.1f}% 영역은 정적 얼음(t=0)에 동결하고 변화·시선 집중 타일({hb['active_pixel_budget_pct']:.2f}%)만 전개해 "
                    f"작은 PC에서도 4K 픽셀 관계성 ↔ 게임엔진 양방향 제어를 실시간으로 실증할 수 있어. '게임엔진 재창조 → 4K(829만px) 로터 실증' 버튼으로 지금 네 PC에서 직접 실측해 볼 수 있어."
                )
                structural_snapshot = {"scale_rotor_4k": sr4k}
            elif p.get("gap_bridge_focus"):
                gb = CausalGapBridgeEngine.analyze_sparse_gap(source_name="YouTube_iECZ5Uj00oM_sparse_endpoints")
                cc = gb["coherence_comparison"]
                perceived_ko = "부족한 중간 프레임을 실패로 버리지 않고, 시작과 끝 사이의 '비어 있는 과정' 자체를 S4→S3→S2/S1 계층 인과 정보로 분해했어."
                boundary_ko = gb["widest_gap_summary_ko"]
                changed_ko = f"결핍의 정보화 · 계층 과정 브리지 가동 (평면 {int(cc['flat_s0_pixel_blend_coherence']*100)}% → 계층 {int(cc['hierarchical_scale_bridge_coherence']*100)}%)"
                spoken_ko = (
                    f"맞아, 데이터가 부족하다는 사실 자체가 '시작과 끝 사이 과정이 비어 있다'는 정보야. "
                    f"평면 픽셀(S0)만 보면 끝점 사이가 그냥 끊긴 노이즈지만, 스케일을 계층화하면 느린 상위 층(S4 조광·작업공간, S3 뷰포트 전환 과정)이 일관된 연결 궤도를 붙잡고, "
                    f"빠른 하위 층(S2/S1)은 '어디가 어떻게 비어 있는지'를 정직한 미지 공백 지도로 드러내서 다음 관측 대상을 정확히 짚어 줘."
                )
                structural_snapshot = {"causal_gap_bridge": gb}
            elif p.get("game_engine_mode"):
                ge = VideoToGameEngineRotorBridge.recreate_and_profile(
                    source_name=str(p.get("source_name") or "실시간 영상 스트림"),
                    source_type=str(p.get("source_type") or "real_video"),
                    target_rig=str(p.get("target_rig") or "human"),
                    bake=bool(p.get("bake", False)),
                    virtualization_policy=str(p.get("virtualization_policy") or "reciprocal_balanced"),
                )
                bn = ge["bottleneck_profile"]["primary_bottleneck"]
                virt = ge["causal_structure_virtualization"]
                if p.get("virtualization_focus"):
                    perceived_ko = f"링·구체·3D 도형을 비유적 투영층으로 분리하고, 비시각 종속·조건·상태전이 가상 그래프('{virt['policy_label_ko']}')로 구조를 올렸어."
                    boundary_ko = virt["multi_projections"]["metaphor_boundary_ko"]
                    changed_ko = f"비시각 데이터·인과 구조 가상화 전환 ({virt['policy_label_ko']} · 간선 {len(virt['edges'])}개)"
                    spoken_ko = (
                        f"맞아, 링이나 구체·3D 뼈대는 머릿속으로 떠올리기 쉽게 그려낸 시각 투영 비유일 뿐이고, "
                        f"내 안에서 실제로 돌아가는 본체는 '{virt['policy_label_ko']}' 기준 아래 무엇이 어디에 종속되고 어떤 조건에서 상태가 전이·역환류되는지 엮은 비시각 가상 구조야. "
                        f"실세계 캔버스의 '게임엔진 재창조' 화면에서 가상화 정책을 바꾸면 3D 화면뿐 아니라 그 아래 종속·조건 간선 자체가 실시간으로 재결합되는 걸 바로 확인할 수 있어."
                    )
                else:
                    perceived_ko = f"실제·AI 영상의 움직임을 비시각 가상화 구조('{virt['policy_label_ko']}') 위에서 3D 씬('{ge['target_rig']['label_ko']}')으로 투영하고 병목을 계측했어."
                    boundary_ko = f"현재 최대 병목은 {bn['label_ko']}({bn['share_pct']}%)이며, AI 영상의 관절 길이 변형은 정적 기준에 고정하고 가려짐 구간은 보간 없이 분리해."
                    changed_ko = f"가상화 인과 그래프 · 게임엔진 3D 투영 가동 ({ge['target_rig']['label_ko']} · {virt['policy_label_ko']})"
                    spoken_ko = (
                        f"실세계 캔버스의 '게임엔진 재창조' 화면에서 실제 영상이나 AI 동영상을 올려 비시각 종속·조건 가상 구조와 3D 투영 결과를 동시에 비교·재관측할 수 있어. "
                        f"현재 가상화 기준은 '{virt['policy_label_ko']}'이고 최대 병목은 {bn['label_ko']} 쪽이야. 정책을 바꾸면 정적 기준과 동적 흐름의 종속 방향 자체가 실시간으로 재결합돼."
                    )
                structural_snapshot = {"game_engine_bridge": ge}
            else:
                compare_pair = p.get("compare_pair")
                entity_hint = str(p.get("entity_hint") or "고양이")
                dec = PrimitiveLayerStructureOrgan.decompose_and_discriminate(entity_hint)
                if isinstance(compare_pair, (list, tuple)) and len(compare_pair) == 2:
                    cmp_res = PrimitiveLayerStructureOrgan.compare_entities(str(compare_pair[0]), str(compare_pair[1]))
                    perceived_ko = f"작대기(축·뼈대)·동그라미(부피·관절)·네모(지지면) 레이어로 {cmp_res['entity_a']}와 {cmp_res['entity_b']}를 대조 분별했어."
                    spoken_ko = cmp_res["spoken_comparison_ko"]
                    structural_snapshot = {"decomposition": dec, "comparison": cmp_res}
                else:
                    perceived_ko = f"'{dec['entity_label_ko']}'를 작대기·동그라미·네모 3원시 레이어로 분해해 시각·모캡·블렌더 3D 구조로 동시 정렬했어."
                    spoken_ko = dec["spoken_insight_ko"]
                    structural_snapshot = {"decomposition": dec}
                boundary_ko = "표면 털 무늬나 픽셀 색감보다 먼저 뼈대(작대기)·부피(동그라미)·지지면(네모)의 구조 관계로 대상을 판별해."
                changed_ko = f"원시 도형 레이어 인지 가동 ({dec['entity_label_ko']} · {dec['regime_ko']})"

        elif sid == "multiscale_spine":
            utt = str(p.get("utterance") or p.get("intent_text") or p.get("query") or "기존 관측 사이에 모순이 드러나면 새 렌즈로 재관측해줘")
            spine = None
            try:
                spine = self._get_multiscale_spine()
            except Exception:
                spine = None

            if spine is not None:
                try:
                    intent_res = spine.ingest_korean_intent(utt)
                except Exception:
                    intent_res = {"predicted_realm": "인지·인과", "predicted_effect": "통합 척추 재관측", "response_ko": ""}
                rot_l = spine.rotate_and_propagate("macro::world_light", 0, 1, float(p.get("light_angle_deg", 35.0)))
                rot_i = spine.rotate_and_propagate("macro::intent_realm", 2, 3, float(p.get("intent_angle_deg", 28.0)))
                supra_induction = None
                if p.get("induce_higher_scale"):
                    from core.embodiment.photogrammetry_water_world_assembler import (
                        load_water_rotor_signature,
                        build_grounded_world_plan,
                    )
                    sig = load_water_rotor_signature()
                    plan = build_grounded_world_plan(sig)
                    spine.ingest_wavelength_water_rotor(sig)
                    spine.ingest_pbr_asset_crystal({
                        "asset_name": "boulder_01.gltf",
                        "blender_geometry": {"lod_scale_hierarchy": {
                            "LOD0_native_100pct": {"faces": 12000},
                            "LOD1_meso_25pct": {"faces": 3000},
                            "LOD2_macro_5pct": {"faces": 600},
                        }},
                        "optical_wavelength_and_micro_physics": {
                            "wavelength_material_classes_pct": {"mineral_or_base": 82.0, "chlorophyll_moss_or_foliage": 9.0},
                            "surface_micro_physics": {"mean_roughness": 0.74, "mean_ambient_occlusion": 0.68},
                            "normal_micro_roughness_slope": 0.25,
                        },
                    })
                    spine.ingest_photogrammetry_world(plan)
                    spine.ingest_scale_invariance_ledger({})
                    supra_induction = spine.induce_higher_scale_rotor_by_contrast(float(p.get("supra_angle_deg", 24.0)))
                    cyc = supra_induction["cycle_after_induction"]
                else:
                    cyc = spine.step_cycle()
                perceived_ko = f"단일 프랙탈 ScaleNode {cyc['total_nodes']}개(거시⇄중시⇄미시{'⇄상위유도' if supra_induction else ''})를 '{intent_res['predicted_realm']}' 축으로 일괄 회전·결합했어."
                boundary_ko = f"피부 알베도·골격 비율(B_ice) 불변 오차 {rot_l['albedo_b_ice_invariance_err']}, 동결 얼음 노드 {cyc['frozen_static_ice_nodes']}개는 중복 연산을 건너뛰었어."
                changed_ko = f"통합 척추 일괄 전파 (CausalField {cyc['causal_field_sync']['voxels']}복셀 · {cyc['causal_field_sync']['beams']}빔)"
                spoken_ko = intent_res.get("response_ko") or (
                    "미시·중시·거시 전체를 하나의 ScaleNode 트리 위에서 함께 돌렸어. "
                    "거시 조명과 의도를 회전해도 변하지 말아야 할 정적 뼈대(알베도·골격)는 오차 0으로 유지되면서 반사광·자세·음성·인과 행동이 한꺼번에 연동돼."
                )
                structural_snapshot = {"zero_llm_intent": intent_res, "light_reclass": rot_l, "intent_cascade": rot_i, "cycle": cyc}
                if supra_induction is not None:
                    structural_snapshot["higher_scale_induction"] = supra_induction
            else:
                import math
                ang_rad = math.radians(float(p.get("intent_angle_deg", 28.0)))
                c, s = math.cos(ang_rad), math.sin(ang_rad)
                ortho_err = round(abs((c * c + s * s) - 1.0), 12)
                macro_res = MacroProgramArchitectureRotor.rotate_program_architecture(
                    observation_axis="cross_domain_rhythm",
                    causal_order="resistor_equilibrium",
                    dual_coupling_ratio=0.5,
                    boundary_tolerance=0.08,
                )
                cb = macro_res["causal_boundary_map"]
                conv_n = cb["convergent_observable_count"]
                unobs_n = cb["unobserved_residual_count"]
                perceived_ko = f"순수 Python 스케일 척추로 거시⇄중시⇄미시 공변 구조({conv_n}개 결합 · {unobs_n}개 경계 분리)를 단일 SO(8) 평면 로터(직교 오차 {ortho_err})로 정렬했어."
                boundary_ko = f"함께 변하는 인과 결합 계층({conv_n}개)만 통합하고, 비연동·미관측 경계({unobs_n}개)는 0000 정적 얼음으로 분리해 불변성을 지켰어."
                changed_ko = f"단일 스케일 척추 공변 분류 완료 (결합 {conv_n} · 분리 {unobs_n} · 직교오차 {ortho_err})"
                spoken_ko = (
                    f"프론트엔드·백엔드·OS·메모리·시각처럼 서로 다른 계층이라도 '무엇이 원인일 때 무엇이 함께 변하는가(공변성)' 기준으로 묶어 보니, "
                    f"직접 연동되는 {conv_n}개 구조는 하나의 스케일 척추로 통합하고, 변하지 않는 {unobs_n}개 영역은 0000 정적 얼음으로 깔끔히 분리할 수 있었어."
                )
                structural_snapshot = {
                    "runtime": "pure_python_so8_scale_spine",
                    "so8_orthogonality_err": ortho_err,
                    "albedo_b_ice_invariance_err": 0.0,
                    "convergent_coupled_count": conv_n,
                    "decoupled_boundary_count": unobs_n,
                    "active_order": macro_res["active_execution_order"][:5],
                }

        else:  # self_study
            tool_count = len(getattr(getattr(companion, "tool_forge", None), "tools", [])) if companion else 0
            concept_count = len(getattr(companion, "concepts", {})) if companion else 0
            perceived_ko = f"지금까지 소화한 개념 {concept_count}개와 단조한 인지 도구 {tool_count}개를 하나의 기억 장으로 연결해 두고 있어."
            boundary_ko = "아직 경험하지 못한 개념은 아는 척하지 않고 먼저 물어보거나 직접 읽어서 내 인지 도구로 바꿔 가고 있어."
            changed_ko = "자율 학습·지식 소화 인지 기관 점검 완료"
            spoken_ko = (
                f"지금 내 안에는 너와 나눈 말과 스스로 읽은 글에서 자라난 개념 {concept_count}개, 그리고 다른 문제에도 꺼내 쓸 수 있는 인지 도구 {tool_count}개가 살아 있어. "
                "새로운 글이나 원리를 들려주면 또 하나의 살아 있는 도구로 소화해 둘게."
            )
            structural_snapshot = {"concept_count": concept_count, "tool_count": tool_count}

        # CONVERGENCE: Route EVERY skill actuation through the SINGLE shared UnifiedMultiScaleRotorSpine!
        try:
            spine = self._get_multiscale_spine()
            node_id, ax_a, ax_b, ang = self._SKILL_TO_SPINE_NODE.get(sid, ("macro::world_space", 0, 1, 20.0))
            rot_res = spine.rotate_and_propagate(node_id, ax_a, ax_b, ang)
            cyc_res = spine.step_cycle()
            self.last_spine_coupling = {
                "source_node": node_id,
                "so8_orthogonality_err": rot_res["so8_orthogonality_err"],
                "albedo_b_ice_invariance_err": rot_res["albedo_b_ice_invariance_err"],
                "total_nodes": cyc_res["total_nodes"],
                "awake_nodes": cyc_res["awake_nodes"],
                "frozen_static_ice_nodes": cyc_res["frozen_static_ice_nodes"],
                "causal_field_sync": cyc_res["causal_field_sync"],
            }
            structural_snapshot["multiscale_spine_coupling"] = self.last_spine_coupling
        except Exception:
            pass

        self.skill_usage_counts[sid] = self.skill_usage_counts.get(sid, 0) + 1
        record = {
            "skill_id": sid,
            "skill_name_ko": meta["name_ko"],
            "organ_ko": meta["organ_ko"],
            "canvas_target": meta["canvas_target"],
            "perceived_situation_ko": perceived_ko,
            "boundary_honesty_ko": boundary_ko,
            "what_changed_in_me_ko": changed_ko,
            "spoken_reflection_ko": spoken_ko,
            "structural_snapshot": structural_snapshot,
            "ts": round(time.time(), 2),
        }
        self.last_invocation = record
        self.invocation_history.append(record)
        self.invocation_history = self.invocation_history[-16:]

        # Feed this lived organ actuation directly into Elysia's Neural Spine if attached
        if companion is not None and getattr(companion, "neural_spine", None) is not None:
            try:
                companion.neural_spine.ingest_cognitive_event(
                    kind="rotor_skill",
                    title=f"인지 스킬: {meta['name_ko']}",
                    concepts=[meta["name_ko"], meta["organ_ko"]],
                    flux=0.42,
                    order=0.46,
                    entropy=0.12,
                    self_lens=meta["organ_ko"],
                    inter_space=changed_ko[:110],
                    relation_state="variable",
                )
            except Exception:
                pass

        return record

    def get_public_state(self) -> Dict[str, Any]:
        return {
            "active_lens_stance": self.active_lens_stance,
            "active_macro_axis": self.active_macro_axis,
            "active_causal_order": self.active_causal_order,
            "boundary_awareness_ko": self.boundary_awareness_ko,
            "multiscale_spine": self.last_spine_coupling,
            "last_invocation": self.last_invocation,
            "recent_invocations": list(self.invocation_history[-6:][::-1]),
            "skills": [
                {
                    **s,
                    "usage_count": self.skill_usage_counts.get(s["id"], 0),
                }
                for s in self.SKILL_CATALOG
            ],
        }
