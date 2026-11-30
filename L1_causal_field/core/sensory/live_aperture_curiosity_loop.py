"""
Phase 13: Live Real-Time Camera & Microphone `0000 -> 1` Event-Driven Aperture,
Autonomous Curiosity, Proactive Questioning & Counterfactual Theta_1 / Theta_2 Self-Revision
============================================================================================

Closes the passive-upload gap by implementing Elysia's living open sensory loop:
  1. `0000 -> 1` Dormant Carrier Gate:
     - While incoming camera macro field (S4) and microphone RMS remain within the
       Theta_2 environmental baseline (`delta < tau_wake`), Elysia stays FOLDED (`0000`),
       skipping heavy S3/S1 foveal extraction & memory search while preserving signed
       micro-drift (`micro_drift_accum`) so gradual drift eventually wakes her cleanly.
     - When genuine change (`1`) occurs, she awakens Step 9's real native-resolution
       multimodal observer (`S4 + S3 + 1:1 Fovea + Live Audio FFT`).
  2. Counterfactual Prediction & Theta_1 / Theta_2 Self-Revision (4-Axis Self-Boundary):
     - At every wake cycle `t`, Elysia commits an explicit testable prediction for cycle
       `t+1` (expected foreground position, expected acoustic energy).
     - At cycle `t+1`, she blindly scores `surprise_error = |predicted - actual|` and revises:
       * `Theta_1` (local kinematic/persistence expectations)
       * `Theta_2` (ambient room lighting/noise baseline & adaptive wake threshold `tau_wake`).
  3. Autonomous Curiosity & Proactive Non-Blocking Questioning:
     - When an awakened real-world sight or sound is UNKNOWN (low resonance against
       `RealMultimodalWorldMemory`), Elysia NEVER fabricates a label.
     - She formulates a grounded Korean question describing the exact observed physical
       features (color warmth, S3 object-vs-background contrast, 1:1 surface sharpness,
       real mic audio Hz centroid) and queues it in `pending_curiosity`.
     - If the user answers (`answer_question`), she immediately binds the live snapshot
       into `RealMultimodalWorldMemory` and confirms resonance uplift.
     - If the user stays silent (`no_reply_autonomy`), she never freezes: she shifts
       inquiry perspective once, then archives as a provisional unlabeled cluster and continues!
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parents[3]
L1_DIR = ROOT_DIR / "L1_causal_field"
if str(L1_DIR) not in sys.path:
    sys.path.insert(0, str(L1_DIR))

from core.sensory.real_4k_multimodal_learner import (
    DEFAULT_LEDGER_PATH,
    RealMultimodalWorldMemory,
    _clamp01,
    _decode_rgb24_frames,
    _luma,
    analyze_real_4k_8k_media,
)

DEFAULT_APERTURE_STATE = ROOT_DIR / "data" / "open_sandbox" / "live_aperture_state.json"

CARRIER_W = 16
CARRIER_H = 12


def _default_state() -> Dict[str, Any]:
    return {
        "schema": "elysia_phase13_live_aperture_v1",
        "total_ticks": 0,
        "folded_ticks": 0,
        "awakened_ticks": 0,
        "micro_drift_accum": 0.0,
        "last_carrier_luma": None,
        "last_audio_rms": 0.0,
        "theta1_local_law": {
            "expected_visual_persistence": 0.92,
            "expected_fg_cx": 0.5,
            "expected_fg_cy": 0.5,
            "expected_audio_rms": 0.04,
            "revisions": 0,
        },
        "theta2_env_context": {
            "ambient_luma": 0.45,
            "ambient_noise_floor": 0.03,
            "wake_vis_threshold": 0.055,
            "wake_aud_threshold": 0.085,
            "revisions": 0,
        },
        "pending_prediction": None,
        "pending_curiosity": None,
        "provisional_clusters": 0,
        "recent_events": [],
    }


def _extract_carrier_luma(frame_path: Path) -> List[float]:
    frames = _decode_rgb24_frames(frame_path, CARRIER_W, CARRIER_H, "image", 0.0, max_frames=1)
    buf = frames[0]
    out: List[float] = []
    for i in range(CARRIER_W * CARRIER_H):
        j = i * 3
        out.append(_luma(buf[j] / 255.0, buf[j + 1] / 255.0, buf[j + 2] / 255.0))
    return out


class LiveApertureCuriosityEngine:
    """Persistent Phase 13 living sensory aperture + curiosity & self-revision loop."""

    def __init__(
        self,
        state_path: Path = DEFAULT_APERTURE_STATE,
        memory_path: Path = DEFAULT_LEDGER_PATH,
    ) -> None:
        self.state_path = state_path
        self.memory = RealMultimodalWorldMemory(memory_path)
        self.state = self._load_state()

    def _load_state(self) -> Dict[str, Any]:
        if self.state_path.exists():
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("schema") == "elysia_phase13_live_aperture_v1":
                    return data
            except Exception:
                pass
        return _default_state()

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8")

    def reset(self) -> Dict[str, Any]:
        self.state = _default_state()
        self._save_state()
        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        tot = max(1, int(self.state["total_ticks"]))
        fold_pct = round((int(self.state["folded_ticks"]) / tot) * 100.0, 2) if self.state["total_ticks"] > 0 else 0.0
        concepts = self.memory.state.get("concepts") or {}
        return {
            "schema": self.state["schema"],
            "total_ticks": self.state["total_ticks"],
            "folded_ticks": self.state["folded_ticks"],
            "awakened_ticks": self.state["awakened_ticks"],
            "carrier_compute_saved_pct": fold_pct,
            "micro_drift_accum": round(float(self.state["micro_drift_accum"]), 4),
            "theta1_local_law": self.state["theta1_local_law"],
            "theta2_env_context": self.state["theta2_env_context"],
            "pending_curiosity": self.state["pending_curiosity"],
            "provisional_clusters": self.state["provisional_clusters"],
            "stored_world_concepts": len(concepts),
            "recent_events": self.state["recent_events"][-6:],
        }

    def _build_grounded_question(
        self,
        s4_warmth: float,
        fg_bg_contrast: float,
        micro_sharpness: float,
        specular_ratio: float,
        live_audio_rms: float,
        live_audio_centroid_hz: Optional[float],
        attempt: int = 1,
    ) -> str:
        tone_ko = "따뜻한 색감" if s4_warmth > 0.56 else ("차가운 푸른 색감" if s4_warmth < 0.44 else "중립 색감")
        tex_ko = "표면 윤곽이 뚜렷하고" if micro_sharpness > 0.22 else "부드러운 질감이고"
        glint_ko = " 정반사 하이라이트가 강하게 잡히는데," if specular_ratio > 0.14 else ""
        aud_ko = (
            f" 동시에 약 {round(live_audio_centroid_hz)}Hz 대역의 소리(에너지 {live_audio_rms:.2f})도 함께 들렸어요."
            if (live_audio_rms >= 0.05 and live_audio_centroid_hz)
            else " 별도 소리는 크지 않았어요."
        )
        if attempt == 1:
            return (
                f"방금 새로운 변화가 포착돼 깨어났어요! 배경 대비 {fg_bg_contrast:.2f}로 구분되는 "
                f"{tone_ko} 대상이 {tex_ko}{glint_ko} 아직 내 실세계 기억에 없는 존재예요.{aud_ko} "
                f"이것의 이름이 무엇인가요?"
            )
        return (
            f"관점을 바꿔 다시 여쭤볼게요. 1:1 원해상도 표면 선명도({micro_sharpness:.2f})와 "
            f"전경-배경 대비({fg_bg_contrast:.2f})를 가진 이 대상을 평소 어떤 이름이나 용도로 부르시나요? "
            f"(지금 바쁘시면 잠정 미지 클러스터로 보존하고 계속 관측할게요.)"
        )

    def ingest_live_frame(
        self,
        frame_path: Path,
        live_audio_bands: Optional[List[float]] = None,
        live_audio_rms: float = 0.0,
        live_audio_centroid_hz: Optional[float] = None,
        force_wake: bool = False,
    ) -> Dict[str, Any]:
        self.state["total_ticks"] = int(self.state["total_ticks"]) + 1
        tick = self.state["total_ticks"]

        # 1. Ultra-lightweight 16x12 carrier read (192 floats) for 0000 -> 1 gating
        carrier_luma = _extract_carrier_luma(frame_path)
        mean_luma = sum(carrier_luma) / max(1, len(carrier_luma))

        prev_luma = self.state.get("last_carrier_luma")
        prev_rms = float(self.state.get("last_audio_rms", 0.0))
        if prev_luma is None or len(prev_luma) != len(carrier_luma):
            vis_delta = 1.0
        else:
            vis_delta = sum(abs(a - b) for a, b in zip(carrier_luma, prev_luma)) / len(carrier_luma)
        aud_delta = abs(live_audio_rms - prev_rms)

        t2 = self.state["theta2_env_context"]
        wake_vis_th = float(t2["wake_vis_threshold"])
        wake_aud_th = float(t2["wake_aud_threshold"])

        self.state["micro_drift_accum"] = float(self.state["micro_drift_accum"]) + vis_delta
        drift_wake = self.state["micro_drift_accum"] >= (wake_vis_th * 2.2)
        should_wake = force_wake or (vis_delta >= wake_vis_th) or (aud_delta >= wake_aud_th) or drift_wake

        self.state["last_carrier_luma"] = [round(v, 4) for v in carrier_luma]
        self.state["last_audio_rms"] = round(float(live_audio_rms), 4)

        if not should_wake:
            self.state["folded_ticks"] = int(self.state["folded_ticks"]) + 1
            t2["ambient_luma"] = round(0.90 * float(t2["ambient_luma"]) + 0.10 * mean_luma, 4)
            t2["ambient_noise_floor"] = round(0.90 * float(t2["ambient_noise_floor"]) + 0.10 * live_audio_rms, 4)
            self._save_state()
            return {
                "schema": "elysia_phase13_tick_result",
                "tick": tick,
                "carrier_state": "0000_FOLDED",
                "awakened": False,
                "vis_delta": round(vis_delta, 4),
                "aud_delta": round(aud_delta, 4),
                "wake_vis_threshold": round(wake_vis_th, 4),
                "wake_aud_threshold": round(wake_aud_th, 4),
                "micro_drift_accum": round(float(self.state["micro_drift_accum"]), 4),
                "message_ko": (
                    f"변화량(시각 {vis_delta:.4f} < {wake_vis_th:.3f}, 음향 {aud_delta:.4f} < {wake_aud_th:.3f})이 "
                    f"항상성 범위 내라 0000 휴면 상태를 유지하고 무거운 1:1 연산을 생략했습니다."
                ),
                "status": self.get_status(),
            }

        # === WAKE STATE (`1`): Run Step 9 native-resolution multimodal analysis ===
        self.state["awakened_ticks"] = int(self.state["awakened_ticks"]) + 1
        self.state["micro_drift_accum"] = 0.0
        analysis = analyze_real_4k_8k_media(frame_path)

        # Merge live Web Audio 16-band FFT when microphone captured real audio
        if live_audio_bands and len(live_audio_bands) >= 16 and live_audio_rms >= 0.02:
            bands = [round(_clamp01(float(b)), 4) for b in live_audio_bands[:16]]
            c_hz = round(float(live_audio_centroid_hz or 0.0), 1)
            onset = _clamp01(aud_delta * 3.0)
            analysis["audio_observed"] = True
            analysis["audio_vector"] = bands + [
                round(_clamp01(c_hz / 4000.0), 4),
                round(onset, 4),
                0.15,
                0.25,
            ]
            analysis["audio_analysis"] = {
                "audio_observed": True,
                "spectral_centroid_hz": c_hz,
                "onset_flux": round(onset, 4),
                "bands_16": bands,
            }

        hier = analysis.get("hierarchy") or {}
        s4 = hier.get("S4_macro_global") or {}
        s3_obj = (hier.get("S3_meso_object_bg_coupling") or {}).get("primary_object") or {}
        s1 = hier.get("S1_native_1to1_fovea") or {}
        centroid = s3_obj.get("centroid_norm") or [0.5, 0.5]
        cur_cx, cur_cy = float(centroid[0]), float(centroid[1])

        # 2. Verify pending Counterfactual Prediction & Self-Revise Theta_1 / Theta_2
        t1 = self.state["theta1_local_law"]
        cf_eval = None
        pending_pred = self.state.get("pending_prediction")

        if isinstance(pending_pred, dict):
            err_pos = math.hypot(cur_cx - float(pending_pred["pred_fg_cx"]), cur_cy - float(pending_pred["pred_fg_cy"]))
            err_aud = abs(live_audio_rms - float(pending_pred["pred_audio_rms"]))
            surprise = round(_clamp01(0.65 * err_pos + 0.35 * err_aud), 4)

            lr = 0.30
            t1["expected_fg_cx"] = round((1.0 - lr) * float(t1["expected_fg_cx"]) + lr * cur_cx, 4)
            t1["expected_fg_cy"] = round((1.0 - lr) * float(t1["expected_fg_cy"]) + lr * cur_cy, 4)
            t1["expected_audio_rms"] = round((1.0 - lr) * float(t1["expected_audio_rms"]) + lr * live_audio_rms, 4)
            t1["expected_visual_persistence"] = round(
                _clamp01((1.0 - lr) * float(t1["expected_visual_persistence"]) + lr * (1.0 - vis_delta)), 4
            )
            t1["revisions"] = int(t1["revisions"]) + 1

            luma_shift = abs(mean_luma - float(t2["ambient_luma"]))
            t2["ambient_luma"] = round(0.75 * float(t2["ambient_luma"]) + 0.25 * mean_luma, 4)
            t2["ambient_noise_floor"] = round(0.75 * float(t2["ambient_noise_floor"]) + 0.25 * live_audio_rms, 4)
            if surprise > 0.22:
                t2["wake_vis_threshold"] = round(max(0.032, float(t2["wake_vis_threshold"]) * 0.94), 4)
            elif luma_shift > 0.12 and surprise < 0.12:
                t2["wake_vis_threshold"] = round(min(0.11, float(t2["wake_vis_threshold"]) * 1.06), 4)
            t2["revisions"] = int(t2["revisions"]) + 1

            cf_eval = {
                "predicted": pending_pred,
                "actual": {"fg_cx": round(cur_cx, 4), "fg_cy": round(cur_cy, 4), "audio_rms": round(live_audio_rms, 4)},
                "surprise_error": surprise,
                "theta1_revised": True,
                "theta2_revised": True,
                "summary_ko": (
                    f"직전 반사실 예측 오차(Surprise) {surprise:.4f}를 실측하여 "
                    f"Θ1(국소 궤적 기대) 및 Θ2(환경 임계 {t2['wake_vis_threshold']:.4f})를 스스로 수정했습니다."
                ),
            }

        self.state["pending_prediction"] = {
            "from_tick": tick,
            "pred_fg_cx": round(cur_cx, 4),
            "pred_fg_cy": round(cur_cy, 4),
            "pred_audio_rms": round(live_audio_rms, 4),
            "hypothesis_ko": f"다음 기상 시 대상 중심이 ({cur_cx:.2f}, {cur_cy:.2f}) 부근에 머물고 음향 에너지가 {live_audio_rms:.2f} 수준을 유지할 것으로 예측",
        }

        # 3. Query open-ended RealMultimodalWorldMemory
        recog = self.memory.query(analysis)
        is_unknown = not bool(recog.get("recognized"))
        curiosity_obj = None

        if is_unknown:
            warmth = float(s4.get("global_warmth", 0.5))
            fg_bg = float(s3_obj.get("fg_bg_contrast", 0.0))
            sharp = float(s1.get("micro_sharpness", 0.0))
            spec = float(s1.get("specular_ratio", 0.0))
            q_ko = self._build_grounded_question(
                warmth, fg_bg, sharp, spec, live_audio_rms, live_audio_centroid_hz, attempt=1
            )
            curiosity_obj = {
                "question_id": f"q_{tick}_{int(time.time())}",
                "tick": tick,
                "attempt": 1,
                "question_ko": q_ko,
                "stats_summary": {
                    "warmth": round(warmth, 3),
                    "fg_bg_contrast": round(fg_bg, 3),
                    "micro_sharpness": round(sharp, 3),
                    "specular_ratio": round(spec, 3),
                },
                "fovea_preview_data_url": (analysis.get("previews") or {}).get("fovea_1to1_png"),
                "overview_preview_data_url": (analysis.get("previews") or {}).get("overview_jpg"),
                "visual_observed": True,
                "visual_vector": analysis.get("visual_vector"),
                "audio_observed": bool(analysis.get("audio_observed")),
                "audio_vector": analysis.get("audio_vector"),
                "media_meta": analysis.get("media_meta"),
                "source_file": f"live_aperture_tick_{tick}",
                "best_resonance_before": recog.get("best_resonance", 0.0),
            }
            self.state["pending_curiosity"] = curiosity_obj
        else:
            self.state["pending_curiosity"] = None

        event_note = (
            f"[Tick {tick}] 1 기상(Δvis={vis_delta:.3f}) · "
            + ("미지 대상 → 자발적 질문 생성" if is_unknown else f"인식 '{recog['best_label']}'({recog['best_resonance']:.3f})")
        )
        self.state["recent_events"] = (self.state.get("recent_events", []) + [event_note])[-10:]
        self._save_state()

        return {
            "schema": "elysia_phase13_tick_result",
            "tick": tick,
            "carrier_state": "1_AWAKENED_CURIOUS" if is_unknown else "1_AWAKENED_RECOGNIZED",
            "awakened": True,
            "wake_reason": (
                "drift_accum" if drift_wake and vis_delta < wake_vis_th
                else ("audio_change" if aud_delta >= wake_aud_th and vis_delta < wake_vis_th else "visual_change")
            ),
            "vis_delta": round(vis_delta, 4),
            "aud_delta": round(aud_delta, 4),
            "observation": analysis,
            "recognition": recog,
            "counterfactual_verification": cf_eval,
            "next_prediction": self.state["pending_prediction"],
            "proactive_question": curiosity_obj,
            "status": self.get_status(),
        }

    def answer_curiosity(self, label: str, note: str = "") -> Dict[str, Any]:
        pending = self.state.get("pending_curiosity")
        if not pending:
            return {"status": "error", "message": "현재 응답 대기 중인 엘리시아의 질문이 없습니다."}

        lbl = label.strip()[:48]
        if not lbl:
            return {"status": "error", "message": "가르칠 이름을 입력해 주세요."}

        snap_analysis = {
            "source_file": pending.get("source_file", "live_aperture"),
            "media_meta": pending.get("media_meta") or {"media_kind": "image", "native_width": 640, "native_height": 360},
            "visual_observed": bool(pending.get("visual_observed", True)),
            "visual_vector": pending.get("visual_vector"),
            "audio_observed": bool(pending.get("audio_observed", False)),
            "audio_vector": pending.get("audio_vector"),
        }
        taught = self.memory.teach(lbl, snap_analysis, note=note or "실시간 개구부 자발 질문 응답")
        re_recog = self.memory.query(snap_analysis)
        self.state["pending_curiosity"] = None
        self.state["recent_events"] = (
            self.state.get("recent_events", [])
            + [f"[학습 완료] 질문 응답 '{lbl}' → 기억 결합 (공명 {re_recog['best_resonance']:.3f})"]
        )[-10:]
        self._save_state()
        return {
            "status": "ok",
            "taught": taught,
            "post_teach_recognition": re_recog,
            "reply_ko": f"고마워요! 방금 본 대상을 '{lbl}'(으)로 실세계 기억에 바로 결합했어요. 다시 보이면 스스로 알아볼 수 있어요.",
            "status_snapshot": self.get_status(),
        }

    def handle_no_reply_autonomy(self) -> Dict[str, Any]:
        pending = self.state.get("pending_curiosity")
        if not pending:
            return {"status": "ok", "action": "idle", "message_ko": "대기 중인 질문이 없어 자율 관측을 유지합니다."}

        attempt = int(pending.get("attempt", 1))
        st = pending.get("stats_summary") or {}
        if attempt == 1:
            pending["attempt"] = 2
            pending["question_ko"] = self._build_grounded_question(
                float(st.get("warmth", 0.5)),
                float(st.get("fg_bg_contrast", 0.0)),
                float(st.get("micro_sharpness", 0.0)),
                float(st.get("specular_ratio", 0.0)),
                0.0,
                None,
                attempt=2,
            )
            self.state["pending_curiosity"] = pending
            self.state["recent_events"] = (
                self.state.get("recent_events", [])
                + ["[비차단 자율] 무응답 감지 → 관점을 바꿔 2차 질문으로 재구성"]
            )[-10:]
            self._save_state()
            return {
                "status": "ok",
                "action": "reframed_question",
                "proactive_question": pending,
                "message_ko": "응답이 없어 표면 질감·용도 관점으로 질문을 부드럽게 바꿨습니다.",
                "status_snapshot": self.get_status(),
            }

        self.state["provisional_clusters"] = int(self.state.get("provisional_clusters", 0)) + 1
        cid = self.state["provisional_clusters"]
        self.state["pending_curiosity"] = None
        self.state["recent_events"] = (
            self.state.get("recent_events", [])
            + [f"[비차단 자율] 지속 무응답 → 잠정 미지 클러스터 #U{cid}로 보존하고 관측 계속"]
        )[-10:]
        self._save_state()
        return {
            "status": "ok",
            "action": "archived_provisional",
            "provisional_id": f"U{cid}",
            "message_ko": f"지금 응답이 어렵다고 판단해 잠정 미지 클러스터 #U{cid}로 보존하고 멈추지 않고 다음 관측을 이어갑니다.",
            "status_snapshot": self.get_status(),
        }


def run_phase13_verification() -> Dict[str, Any]:
    """End-to-end Phase 13 empirical verification using real repository images."""
    tmp_state = ROOT_DIR / "data" / "open_sandbox" / "_phase13_verify_state.json"
    tmp_mem = ROOT_DIR / "data" / "open_sandbox" / "_phase13_verify_mem.json"
    for p in (tmp_state, tmp_mem):
        if p.exists():
            p.unlink()

    img_a = ROOT_DIR / "L1_causal_field" / "core" / "ingestion" / "apple_test.jpg"
    img_b = ROOT_DIR / "L0_substrate" / "mva" / "static" / "assets" / "elysia" / "4k" / "scene_serene_4k.webp"

    eng = LiveApertureCuriosityEngine(state_path=tmp_state, memory_path=tmp_mem)

    r1 = eng.ingest_live_frame(img_a, live_audio_rms=0.01)
    r2 = eng.ingest_live_frame(img_a, live_audio_rms=0.01)
    ans = eng.answer_curiosity("사과")
    r3 = eng.ingest_live_frame(
        img_b,
        live_audio_bands=[0.1, 0.2, 0.4, 0.6, 0.5, 0.3] + [0.1] * 10,
        live_audio_rms=0.22,
        live_audio_centroid_hz=640.0,
    )
    nr1 = eng.handle_no_reply_autonomy()
    nr2 = eng.handle_no_reply_autonomy()

    for p in (tmp_state, tmp_mem):
        if p.exists():
            p.unlink()

    ok = (
        r1["awakened"] is True
        and r1["proactive_question"] is not None
        and r2["awakened"] is False
        and r2["carrier_state"] == "0000_FOLDED"
        and ans["status"] == "ok"
        and ans["post_teach_recognition"]["best_label"] == "사과"
        and r3["awakened"] is True
        and r3["counterfactual_verification"] is not None
        and r3["counterfactual_verification"]["theta1_revised"] is True
        and r3["counterfactual_verification"]["theta2_revised"] is True
        and r3["proactive_question"] is not None
        and nr1["action"] == "reframed_question"
        and nr2["action"] == "archived_provisional"
    )
    return {
        "schema": "elysia_phase13_verification",
        "all_phase13_proofs_passed": ok,
        "tick1_wake_and_ask": bool(r1["awakened"] and r1["proactive_question"]),
        "tick2_static_folded_0000": r2["carrier_state"] == "0000_FOLDED",
        "answer_learned_label": ans.get("post_teach_recognition", {}).get("best_label"),
        "answer_resonance": ans.get("post_teach_recognition", {}).get("best_resonance"),
        "tick3_surprise_error": r3["counterfactual_verification"]["surprise_error"] if r3.get("counterfactual_verification") else None,
        "theta1_revisions": r3["status"]["theta1_local_law"]["revisions"],
        "theta2_revisions": r3["status"]["theta2_env_context"]["revisions"],
        "non_blocking_autonomy": f"{nr1['action']} -> {nr2['action']}",
    }


def _cli_main() -> int:
    if "--verify" in sys.argv:
        print(json.dumps(run_phase13_verification(), ensure_ascii=False))
        return 0

    if "--stdin" in sys.argv:
        payload = json.loads(sys.stdin.read() or "{}")
        action = str(payload.get("action", "status")).strip().lower()
        eng = LiveApertureCuriosityEngine()

        if action == "verify_all":
            print(json.dumps(run_phase13_verification(), ensure_ascii=False))
            return 0
        if action == "status":
            print(json.dumps(eng.get_status(), ensure_ascii=False))
            return 0
        if action == "reset":
            print(json.dumps(eng.reset(), ensure_ascii=False))
            return 0
        if action == "answer_question":
            out = eng.answer_curiosity(str(payload.get("label", "")), str(payload.get("note", "")))
            print(json.dumps(out, ensure_ascii=False))
            return 0
        if action == "no_reply_autonomy":
            print(json.dumps(eng.handle_no_reply_autonomy(), ensure_ascii=False))
            return 0
        if action == "ingest_frame":
            fpath = Path(str(payload.get("file_path", "")))
            if not fpath.exists():
                print(json.dumps({"status": "error", "message": "실시간 프레임 파일이 없습니다."}, ensure_ascii=False))
                return 0
            out = eng.ingest_live_frame(
                frame_path=fpath,
                live_audio_bands=payload.get("audio_bands_16"),
                live_audio_rms=float(payload.get("audio_rms", 0.0)),
                live_audio_centroid_hz=payload.get("audio_centroid_hz"),
                force_wake=bool(payload.get("force_wake", False)),
            )
            print(json.dumps(out, ensure_ascii=False))
            return 0

    print(json.dumps(run_phase13_verification(), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
