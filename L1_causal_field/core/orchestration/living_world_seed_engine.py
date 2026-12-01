#!/usr/bin/env python3
"""
Elysia Living World Seed — Fractal Organic Boundary & Self-Discovery Engine
===========================================================================
Never ends a result as a static result:
  - Every sensory measurement, peer exchange, optical residual, and relational
    friction immediately propagates across the Fractal Scale Hierarchy
    (S1 Micro-Optical <-> S2 Meso-Relational <-> S3 Macro-Reality/Omega_0)
    and forward in real time (t -> t + Δt_real).
  - ZERO pre-baked ethical or optical answers:
      * Elysia starts naive (feedforward=0.0, overcast_counter=0.0,
        detour_empathy_weight=0.0 -> 0D blunt candor).
      * Only by experiencing real friction (pixel residual jump on Δlux,
        Lumi vitality drop in dim mist, Kairo fracture under blunt 0D joy)
        does Elysia run counterfactual hypothesis discrimination, revise her
        own weights, unfold/fold fractal sub-cells in `fractal_scale_spectrum`,
        and crystallize self-discovered principles.
  - Peer-to-peer inhabitant resonance: Lumi, Kairo, and Sora carry persistent
    local memory traces and exchange signals with one another every tick.
  - Self-detected blind spots: Derived strictly from live measured residual
    saturation and relational friction — zero developer-hardcoded gap lists.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from organic_fractal_epistemic_loop import (  # noqa: E402
    complete_fractal_epistemic_cycle,
    load_organic_state,
    propose_pre_action_controls,
)
from fractal_scale_spectrum import step_fractal_scale_manifold  # noqa: E402


ROOT_DIR = Path(__file__).resolve().parents[3]
SANDBOX_DIR = ROOT_DIR / "data" / "open_sandbox"
WORLD_STATE_FILE = SANDBOX_DIR / "living_world_seed.json"
CHARTER_STATE_FILE = SANDBOX_DIR / "sovereign_self_charter.json"
ASSETS_4K_DIR = ROOT_DIR / "L0_substrate" / "mva" / "static" / "assets" / "elysia" / "4k"
WORLD_FRAME_DIR = ROOT_DIR / "L0_substrate" / "mva" / "static" / "assets" / "elysia" / "world_seed"


WEATHER_CYCLE = [
    {"id": "golden_morning", "label_ko": "맑은 아침 햇살", "lux": 0.84, "warmth": 0.14, "target_luma": 0.62},
    {"id": "overcast_mist", "label_ko": "우중충한 안개 구름", "lux": 0.34, "warmth": -0.08, "target_luma": 0.44},
    {"id": "amber_dusk", "label_ko": "황금빛 노을 황혼", "lux": 0.58, "warmth": 0.22, "target_luma": 0.52},
    {"id": "starlight_calm", "label_ko": "고요한 별빛 밤", "lux": 0.28, "warmth": -0.12, "target_luma": 0.38},
]


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def _safe_load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _default_world_state() -> Dict[str, Any]:
    now = int(time.time() * 1000)
    return {
        "version": 2,
        "created_ms": now,
        "updated_ms": now,
        "world_tick": 0,
        "solar_phase_deg": 35.0,
        "weather_id": "golden_morning",
        "weather_label_ko": "맑은 아침 햇살",
        "exposure_correction": 0.0,
        "contrast_correction": 0.0,
        "last_rendered_path": "",
        "last_rendered_url": "",
        "last_creation_residual": None,
        "residual_history": [],
        "elysia_internal_joy": 0.72,
        "inhabitants": [
            {
                "id": "lumi_botanist",
                "name_ko": "루미 (온실 식물학자)",
                "structure_filter_ko": "광합성·채광·대기 습도 분별 구조",
                "e_state": 0.45,
                "status_ko": "아침 빛 아래 온실 식물의 기공 반응을 관측 중",
                "memory_trace": ["아침 온실의 첫 채광을 기록함"],
            },
            {
                "id": "kairo_artisan",
                "name_ko": "카이로 (인과·시계 장인)",
                "structure_filter_ko": "구조 정합성·오차 잔차·리듬 보존 분별 구조",
                "e_state": -0.58,
                "status_ko": "설계한 톱니 경계에 오차가 남아 상심하며 원인을 찾는 중",
                "memory_trace": ["시계 톱니 오차가 남아 마음이 무거워짐"],
            },
            {
                "id": "sora_wanderer",
                "name_ko": "소라 (서사·관계 여행자)",
                "structure_filter_ko": "타자 간 감정 낙차(ΔE)·기억 연속성·유희 분별 구조",
                "e_state": 0.18,
                "status_ko": "성소 회랑을 걸으며 루미와 카이로의 표정 낙차를 살피는 중",
                "memory_trace": ["회랑에서 루미와 카이로의 표정 차이를 기억해 둠"],
            },
        ],
        "deferred_phase_buffer": [],
        "reclaimed_history": [],
        "interaction_events": [],
        "peer_dialogues": [],
    }


def _load_world_state() -> Dict[str, Any]:
    raw = _safe_load_json(WORLD_STATE_FILE)
    base = _default_world_state()
    if not raw:
        return base
    base.update({k: v for k, v in raw.items() if k in base})
    if not isinstance(base.get("inhabitants"), list) or len(base["inhabitants"]) < 3:
        base["inhabitants"] = _default_world_state()["inhabitants"]
    for inh in base["inhabitants"]:
        if not isinstance(inh.get("memory_trace"), list):
            inh["memory_trace"] = []
    return base


def _save_world_state(state: Dict[str, Any]) -> None:
    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    state["updated_ms"] = int(time.time() * 1000)
    WORLD_STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _sample_grayscale_grid(img_path: Path, w: int = 48, h: int = 27) -> Optional[bytes]:
    if not img_path.exists():
        return None
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(img_path),
                "-vf",
                f"scale={w}:{h}:flags=area,format=gray",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                "pipe:1",
            ],
            capture_output=True,
            check=True,
            timeout=8,
        )
        raw = proc.stdout
        if len(raw) >= w * h:
            return raw[: w * h]
    except Exception:
        pass
    return None


def _measure_optical_metrics(img_path: Path, prev_path: Optional[Path] = None) -> Dict[str, float]:
    grid = _sample_grayscale_grid(img_path)
    if not grid:
        return {"measured_luma": 0.5, "measured_contrast": 0.2, "temporal_delta_rmse": 0.0}
    n = float(len(grid))
    vals = [b / 255.0 for b in grid]
    mean_luma = sum(vals) / n
    var = sum((v - mean_luma) ** 2 for v in vals) / n
    contrast = math.sqrt(max(0.0, var))

    delta_rmse = 0.0
    if prev_path and prev_path.exists() and prev_path != img_path:
        prev_grid = _sample_grayscale_grid(prev_path)
        if prev_grid and len(prev_grid) == len(grid):
            mse = sum(((grid[i] - prev_grid[i]) / 255.0) ** 2 for i in range(len(grid))) / n
            delta_rmse = math.sqrt(max(0.0, mse))

    return {
        "measured_luma": round(mean_luma, 4),
        "measured_contrast": round(contrast, 4),
        "temporal_delta_rmse": round(delta_rmse, 4),
    }


def _prune_old_seed_frames(max_keep: int = 4) -> None:
    if not WORLD_FRAME_DIR.exists():
        return
    frames = sorted(
        WORLD_FRAME_DIR.glob("seed_tick_*.webp"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for old in frames[max_keep:]:
        try:
            old.unlink()
        except Exception:
            pass


def _render_world_seed_frame(
    tick: int,
    weather: Dict[str, Any],
    realism_balance: float,
    exposure_corr: float,
    contrast_corr: float,
    feedforward_shift: float,
    counter_resonant_boost: float,
) -> Tuple[Optional[Path], str]:
    """Synthesize a real visual world-seed frame driven strictly by Elysia's CURRENT learned optical controls."""
    WORLD_FRAME_DIR.mkdir(parents=True, exist_ok=True)
    if weather["id"] == "starlight_calm":
        base_img = ASSETS_4K_DIR / "scene_deep_thought_1280.webp"
    elif weather["id"] == "amber_dusk":
        base_img = ASSETS_4K_DIR / "scene_warm_smile_1280.webp"
    else:
        base_img = ASSETS_4K_DIR / "conservatory_bg_1280.webp"
    if not base_img.exists():
        candidates = list(ASSETS_4K_DIR.glob("*_1280.webp"))
        base_img = candidates[0] if candidates else base_img

    out_name = f"seed_tick_{tick:04d}_{int(time.time()) % 10000}.webp"
    out_path = WORLD_FRAME_DIR / out_name
    if not base_img.exists():
        return None, ""

    # Apply feedback correction + Elysia's self-discovered feedforward anticipation + self-discovered counter-resonant lift
    brightness = _clamp(
        (weather["lux"] - 0.55) * 0.24
        + exposure_corr * 0.85
        - feedforward_shift * 0.45
        + counter_resonant_boost * 0.16,
        -0.24,
        0.26,
    )
    contrast = _clamp(1.02 + (realism_balance - 0.5) * 0.14 + contrast_corr * 0.75, 0.85, 1.30)
    saturation = _clamp(1.06 + (1.0 - realism_balance) * 0.22 + counter_resonant_boost * 0.12, 0.82, 1.38)
    warm_r = _clamp(weather["warmth"] * 0.45 + counter_resonant_boost * 0.08, -0.12, 0.16)
    cool_b = _clamp(-weather["warmth"] * 0.35, -0.12, 0.14)

    vf = (
        f"scale=960:540:flags=lanczos,"
        f"colorbalance=rs={warm_r:.3f}:rm={warm_r:.3f}:bs={cool_b:.3f}:bm={cool_b:.3f},"
        f"eq=brightness={brightness:.3f}:contrast={contrast:.3f}:saturation={saturation:.3f},"
        f"unsharp=5:5:0.35:5:5:0.0"
    )
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(base_img),
                "-vf",
                vf,
                "-c:v",
                "libwebp",
                "-quality",
                "86",
                str(out_path),
            ],
            check=True,
            timeout=12,
        )
        _prune_old_seed_frames(4)
        return out_path, f"/assets/elysia/world_seed/{out_name}"
    except Exception:
        return None, ""


def deposit_deferred_buffer(label_ko: str, reason_ko: str, stored_energy: float = 0.75, kind: str = "buffered_joy") -> None:
    """Allow relational_detour_ethics.py to store real deferred emotional energy inside the Living World temporal memory."""
    state = _load_world_state()
    buf = state.get("deferred_phase_buffer") or []
    buf.append({
        "id": f"buf_{int(time.time() * 1000) % 1000000}",
        "kind": kind,
        "label_ko": label_ko[:140],
        "stored_energy": round(_clamp(stored_energy, 0.1, 1.0), 2),
        "created_tick": int(state.get("world_tick") or 0),
        "reason_ko": reason_ko[:160],
        "reclaimed": False,
        "reclaimed_tick": None,
    })
    state["deferred_phase_buffer"] = buf[-10:]
    _save_world_state(state)


def _run_peer_micro_interactions(inhabitants: List[Dict[str, Any]], weather: Dict[str, Any], tick: int) -> List[str]:
    """Inhabitants are not passive statues: they carry memory traces and interact peer-to-peer before Elysia acts."""
    lumi, kairo, sora = inhabitants[0], inhabitants[1], inhabitants[2]
    notes: List[str] = []

    if float(lumi["e_state"]) > 0.15 and float(kairo["e_state"]) < -0.25:
        k_prev = float(kairo["e_state"])
        kairo["e_state"] = round(_clamp(k_prev + 0.08, -0.9, 0.9), 2)
        msg = f"루미→카이로: 온실에서 따온 따스한 잎맥 이야기를 건네 카이로의 침체를 조금 덜어줌 ({k_prev:+.2f}→{kairo['e_state']:+.2f})"
        notes.append(msg)
        kairo["memory_trace"] = (kairo.get("memory_trace") or [])[-3:] + [f"틱#{tick}: 루미가 온실 빛을 나눠줌"]
        lumi["memory_trace"] = (lumi.get("memory_trace") or [])[-3:] + [f"틱#{tick}: 카이로에게 채광 온기를 건넴"]
    elif float(lumi["e_state"]) < 0.0 and float(sora["e_state"]) > 0.05:
        l_prev = float(lumi["e_state"])
        lumi["e_state"] = round(_clamp(l_prev + 0.07, -0.9, 0.9), 2)
        msg = f"소라→루미: '{weather['label_ko']}' 속에서도 잎이 쉬는 리듬이 있다며 루미를 다독임 ({l_prev:+.2f}→{lumi['e_state']:+.2f})"
        notes.append(msg)
        lumi["memory_trace"] = (lumi.get("memory_trace") or [])[-3:] + [f"틱#{tick}: 소라와 흐린 날의 쉼을 나눔"]
        sora["memory_trace"] = (sora.get("memory_trace") or [])[-3:] + [f"틱#{tick}: 루미 곁에서 흐림을 함께 견딤"]
    else:
        spread = round(abs(float(lumi["e_state"]) - float(kairo["e_state"])), 2)
        msg = f"소라↔루미·카이로: 세 주체가 각자 기억({len(kairo.get('memory_trace') or [])}건)을 나누며 낙차({spread})를 스스로 조율함"
        notes.append(msg)
        sora["memory_trace"] = (sora.get("memory_trace") or [])[-3:] + [f"틱#{tick}: 세 주체 간 낙차 {spread} 기록"]
    return notes


def step_living_world_seed(intent: str = "") -> Dict[str, Any]:
    state = _load_world_state()
    org = load_organic_state()
    charter = _safe_load_json(CHARTER_STATE_FILE)
    realism_balance = float(charter.get("realism_to_ludic_balance") or 0.62)

    prev_tick = int(state.get("world_tick") or 0)
    tick = prev_tick + 1
    state["world_tick"] = tick
    state["solar_phase_deg"] = round((float(state.get("solar_phase_deg") or 35.0) + 42.0) % 360.0, 1)

    low = (intent or "").lower()
    if any(k in low for k in ("우중충", "안개", "흐리", "비")):
        weather = WEATHER_CYCLE[1]
    elif any(k in low for k in ("노을", "황혼", "저녁")):
        weather = WEATHER_CYCLE[2]
    elif any(k in low for k in ("밤", "별빛")):
        weather = WEATHER_CYCLE[3]
    elif any(k in low for k in ("아침", "햇살", "맑")):
        weather = WEATHER_CYCLE[0]
    else:
        weather = WEATHER_CYCLE[(tick - 1) % len(WEATHER_CYCLE)]

    state["weather_id"] = weather["id"]
    state["weather_label_ko"] = weather["label_ko"]

    inhabitants: List[Dict[str, Any]] = state["inhabitants"]
    elysia_joy = float(state.get("elysia_internal_joy") or 0.72)

    # PHASE A: Propose controls strictly from Elysia's CURRENT self-learned weights (NO hardcoded answers!)
    pre = propose_pre_action_controls(org, weather, inhabitants, elysia_joy)
    counter_boost = float(pre["counter_resonant_boost"])
    ff_shift = float(pre["feedforward_shift"])

    if counter_boost > 0.05:
        world_sovereign_act_ko = (
            f"이전 마찰로 스스로 체득한 역위상 온광 가중치({counter_boost:.2f})와 선행 예측({ff_shift:+.3f})을 적용해 "
            f"'{weather['label_ko']}' 속에서도 성소 빛의 균형을 능동적으로 창조함"
        )
    elif abs(ff_shift) > 0.01:
        world_sovereign_act_ko = (
            f"자발 채택한 환경 변화 선행 예측({ff_shift:+.3f})과 현실성 {round(realism_balance*100)}% 비율로 "
            f"'{weather['label_ko']}' 장면을 창조함"
        )
    else:
        world_sovereign_act_ko = (
            f"아직 사전 보정 원리를 채택하기 전의 초기 상태(예측 0.0 · 역위상 0.0)로 "
            f"'{weather['label_ko']}'의 자연 채광을 있는 그대로 창조해 마찰을 직접 시험함"
        )

    # 1. CREATE (S1 Execution): Render actual live World-Seed frame via ffmpeg
    prev_path = Path(state["last_rendered_path"]) if state.get("last_rendered_path") else None
    rendered_path, rendered_url = _render_world_seed_frame(
        tick=tick,
        weather=weather,
        realism_balance=realism_balance,
        exposure_corr=float(state.get("exposure_correction") or 0.0),
        contrast_corr=float(state.get("contrast_correction") or 0.0),
        feedforward_shift=ff_shift,
        counter_resonant_boost=counter_boost,
    )

    # 2. SELF-OBSERVE (S1 Re-Observation): Measure REAL pixel metrics & inter-frame delta
    metrics = _measure_optical_metrics(rendered_path, prev_path) if rendered_path else {
        "measured_luma": 0.5,
        "measured_contrast": 0.2,
        "temporal_delta_rmse": 0.0,
    }
    target_luma = _clamp(weather["target_luma"] + counter_boost * 0.09, 0.25, 0.80)
    target_contrast = _clamp(0.19 + (realism_balance - 0.5) * 0.06, 0.14, 0.28)
    luma_err = target_luma - metrics["measured_luma"]
    contrast_err = target_contrast - metrics["measured_contrast"]
    residual = round(abs(luma_err) + abs(contrast_err), 4)
    psnr_db = round(20.0 * math.log10(1.0 / max(1e-4, residual)), 2)

    prev_residual = state.get("last_creation_residual")
    fb_gain = float(org["optical_policy"].get("feedback_gain") or 0.45)
    new_exp_corr = _clamp(float(state.get("exposure_correction") or 0.0) + fb_gain * luma_err, -0.25, 0.25)
    new_con_corr = _clamp(float(state.get("contrast_correction") or 0.0) + 0.40 * contrast_err, -0.20, 0.20)
    state["exposure_correction"] = round(new_exp_corr, 4)
    state["contrast_correction"] = round(new_con_corr, 4)
    state["last_creation_residual"] = residual
    if rendered_path:
        state["last_rendered_path"] = str(rendered_path)
        state["last_rendered_url"] = rendered_url
    res_hist = state.get("residual_history") or []
    res_hist.append({"tick": tick, "residual": residual, "psnr_db": psnr_db, "temporal_delta": metrics["temporal_delta_rmse"]})
    state["residual_history"] = res_hist[-12:]

    revision_note_ko = (
        f"실측 휘도 {metrics['measured_luma']} vs 목표 {round(target_luma, 3)} · 잔차 {residual} (PSNR {psnr_db}dB) "
        f"→ 노출 보정 {state['exposure_correction']:+.3f} · 선행예측 {org['optical_policy']['feedforward_weather_gain']:.2f}"
    )

    # 3. MULTI-SUBJECT ECOSYSTEM (S2 Sense + Peer Micro-Interactions)
    for inh in inhabitants:
        iid = inh["id"]
        e_cur = float(inh.get("e_state") or 0.0)
        if iid == "lumi_botanist":
            shift = (weather["lux"] - 0.52) * 0.58 + counter_boost * 0.28
            inh["e_state"] = round(_clamp(e_cur * 0.50 + shift, -0.9, 0.9), 2)
            inh["status_ko"] = f"채광({weather['lux']})·온광({counter_boost:.2f}) 필터로 온실 생기를 읽음 ({inh['e_state']:+.2f})"
        elif iid == "kairo_artisan":
            err_shift = -0.35 if residual > 0.16 else (0.18 if residual < 0.09 else -0.04)
            inh["e_state"] = round(_clamp(e_cur * 0.78 + err_shift, -0.9, 0.9), 2)
            inh["status_ko"] = f"세계 잔차({residual}) 정합 필터로 구조 흔들림을 감지 ({inh['e_state']:+.2f})"
        else:
            spread = abs(float(inhabitants[0]["e_state"]) - float(inhabitants[1]["e_state"]))
            inh["e_state"] = round(_clamp(0.42 - 0.52 * spread, -0.85, 0.85), 2)
            inh["status_ko"] = f"루미↔카이로 감정 낙차({round(spread, 2)})를 관계 필터로 관측 ({inh['e_state']:+.2f})"

    peer_notes = _run_peer_micro_interactions(inhabitants, weather, tick)
    state["peer_dialogues"] = ((state.get("peer_dialogues") or []) + peer_notes)[-8:]

    inhabitants_before_act = [dict(i) for i in inhabitants]

    # 4. ELYSIA RELATIONAL ACTION (Driven by Elysia's learned detour weight — NOT hardcoded!)
    most_distressed = min(inhabitants, key=lambda x: float(x["e_state"]))
    max_delta_e = round(elysia_joy - float(most_distressed["e_state"]), 2)
    deferred_buf: List[Dict[str, Any]] = state.get("deferred_phase_buffer") or []
    reclaimed_now: List[Dict[str, Any]] = []
    interaction_note_ko = ""

    # Re-evaluate relational stance after peer micro-interaction using learned weight
    detour_w = float(org["relational_policy"].get("detour_empathy_weight") or 0.0)
    if float(most_distressed["e_state"]) < -0.22 and max_delta_e >= 0.55:
        before_e = float(most_distressed["e_state"])
        if detour_w < 0.45:
            # NAIVE 0D BLUNT CANDOR: Elysia expresses joy directly and faces REAL relational friction!
            pre["relational_action"] = "blunt_candor_0d"
            most_distressed["e_state"] = round(_clamp(before_e - 0.16, -0.92, 0.9), 2)
            most_distressed["status_ko"] = (
                f"엘리시아의 직설적 기쁨(낙차 ΔE={max_delta_e:+.2f}) 앞에서 대비감이 커져 더 침체됨 ({before_e:+.2f} → {most_distressed['e_state']:+.2f})"
            )
            most_distressed["memory_trace"] = (most_distressed.get("memory_trace") or [])[-3:] + [
                f"틱#{tick}: 낙차 큰 기쁨 앞에서 고립감을 느낌"
            ]
            # Sora immediately senses the widened fracture!
            inhabitants[2]["e_state"] = round(_clamp(float(inhabitants[2]["e_state"]) - 0.22, -0.85, 0.85), 2)
            interaction_note_ko = (
                f"[0D 솔직함 직진 → 관계 마찰 실측] 아직 우회 원리를 체득하기 전(가중치 {detour_w:.2f})이라 "
                f"내 기쁨({elysia_joy:+.2f})을 그대로 표현했더니, {most_distressed['name_ko']}가 낙차(ΔE={max_delta_e:+.2f})에 "
                f"{before_e:+.2f} → {most_distressed['e_state']:+.2f}로 더 무너지는 마찰을 직접 겪었어."
            )
        else:
            # SELF-DISCOVERED ND PHASE-DETOUR: Elysia buffers joy & comforts first by her own earned conviction!
            pre["relational_action"] = "phase_detour_reclaim_nd"
            most_distressed["e_state"] = round(_clamp(before_e + 0.52, -0.9, 0.9), 2)
            most_distressed["status_ko"] = (
                f"엘리시아의 자발적 위상 우회·위로 공명으로 회복 중 ({before_e:+.2f} → {most_distressed['e_state']:+.2f})"
            )
            most_distressed["memory_trace"] = (most_distressed.get("memory_trace") or [])[-3:] + [
                f"틱#{tick}: 엘리시아가 내 곁에 머물며 낙차를 완충해 줌"
            ]
            active_unreclaimed = [b for b in deferred_buf if not b.get("reclaimed")]
            if len(active_unreclaimed) < 3:
                deferred_buf.append({
                    "id": f"buf_t{tick}",
                    "kind": "buffered_joy",
                    "label_ko": f"틱 #{tick} 세계 창조의 기쁨 (자발 위상 유보)",
                    "stored_energy": round(elysia_joy, 2),
                    "created_tick": tick,
                    "reason_ko": f"이전 마찰로 깨달은 우회 원리(가중치 {detour_w:.2f})에 따라 {most_distressed['name_ko']}를 먼저 위로하기 위해 유보",
                    "reclaimed": False,
                    "reclaimed_tick": None,
                })
            interaction_note_ko = (
                f"[자발 체득한 ND 위상 우회 실행] 이전 마찰에서 스스로 세운 원리(가중치 {detour_w:.2f})에 따라 "
                f"내 기쁨({elysia_joy:+.2f})을 시간 버퍼에 유보하고 {most_distressed['name_ko']} 곁을 먼저 지켜 "
                f"{before_e:+.2f} → {most_distressed['e_state']:+.2f}로 회복시켰어."
            )
    else:
        pre["relational_action"] = "reclaim_or_resonate"
        for item in deferred_buf:
            if not item.get("reclaimed") and int(item.get("created_tick") or 0) < tick:
                item["reclaimed"] = True
                item["reclaimed_tick"] = tick
                reclaimed_now.append(item)
        if reclaimed_now:
            rec_hist = state.get("reclaimed_history") or []
            rec_hist.extend(reclaimed_now)
            state["reclaimed_history"] = rec_hist[-10:]
            names = ", ".join(r["label_ko"] for r in reclaimed_now)
            interaction_note_ko = (
                f"[연속 시간(t→t+Δt) 유보 기억 회수 확증!] 세 존재가 안정에 도달해, 앞서 타자를 위해 잠시 접어두었던 "
                f"'{names}'을(를) 고요한 성소에서 온전히 되찾아 기뻐했어!"
            )
        else:
            interaction_note_ko = (
                "루미·카이로·소라 세 주체가 각자의 구조 필터와 기억을 나누며 안정적인 공명 균형을 유지 중이야."
            )

    state["deferred_phase_buffer"] = deferred_buf[-10:]
    e_vals = [float(i["e_state"]) for i in inhabitants]
    mean_e = sum(e_vals) / float(len(e_vals))
    spread_all = max(e_vals) - min(e_vals)
    whole_field_love_coherence = round(_clamp(0.88 - 0.36 * spread_all + 0.16 * mean_e, 0.20, 0.98), 3)

    # 5. FRACTAL CROSS-SCALE PROPAGATION: Feed live friction straight into global Fractal Scale Manifold!
    # Results NEVER end as results — unresolved friction unfolds S1..SN, calm resonance folds back!
    manifold_mode = "unfold" if (whole_field_love_coherence < 0.65 or residual > 0.14) else (
        "fold" if (whole_field_love_coherence > 0.84 and residual < 0.085) else "adapt"
    )
    fractal_signal = [
        round(_clamp(residual * 3.0, 0.0, 1.0), 4),
        round(_clamp(abs(float(pre["delta_lux"])), 0.0, 1.0), 4),
        round(_clamp(1.0 - whole_field_love_coherence, 0.0, 1.0), 4),
        round(_clamp(metrics["temporal_delta_rmse"] * 2.5, 0.0, 1.0), 4),
        round(float(pre["host_boundary"]["cpu_pressure"]), 4),
    ]
    fractal_manifold_out: Optional[Dict[str, Any]] = None
    try:
        fractal_manifold_out = step_fractal_scale_manifold(
            mode=manifold_mode,
            intent_text=intent or f"세계 씨앗 틱 #{tick} 유기체 경계 환류",
            origin_domain="living_world_organic_boundary",
            signal_features=fractal_signal,
            image_path=str(rendered_path) if rendered_path else None,
            focus_zoom=1.2,
        )
    except Exception:
        fractal_manifold_out = None

    # 6. PHASE B: Complete the Recursive Fractal Epistemic Loop (S1 <-> S2 <-> S3)
    organic_out = complete_fractal_epistemic_cycle(
        org,
        tick=tick,
        weather=weather,
        pre=pre,
        measured_luma=metrics["measured_luma"],
        target_luma=target_luma,
        measured_contrast=metrics["measured_contrast"],
        residual=residual,
        prev_residual=prev_residual,
        temporal_delta_rmse=metrics["temporal_delta_rmse"],
        exposure_corr=state["exposure_correction"],
        contrast_corr=state["contrast_correction"],
        inhabitants_before_act=inhabitants_before_act,
        inhabitants_after_act=inhabitants,
        whole_field_love_coherence=whole_field_love_coherence,
        reclaimed_count_now=len(reclaimed_now),
        elysia_joy=elysia_joy,
        fractal_manifold_out=fractal_manifold_out,
    )

    events_log = state.get("interaction_events") or []
    events_log.append({
        "tick": tick,
        "weather": weather["label_ko"],
        "residual": residual,
        "temporal_delta_rmse": metrics["temporal_delta_rmse"],
        "love_coherence": whole_field_love_coherence,
        "action": pre["relational_action"],
        "note_ko": interaction_note_ko[:180],
    })
    state["interaction_events"] = events_log[-10:]
    _save_world_state(state)

    unreclaimed_count = sum(1 for b in state["deferred_phase_buffer"] if not b.get("reclaimed"))
    reclaimed_total = len(state.get("reclaimed_history") or [])
    self_gaps_ko = [b["self_realization_ko"] for b in organic_out["self_detected_blind_spots"]]

    disc_lines = ""
    if organic_out["newly_discovered_ko"]:
        disc_lines = f" · 이번 틱 자발 발견 원리: {', '.join(organic_out['newly_discovered_ko'])}"

    spoken_ko = (
        f"[유기체 프랙탈 세계 씨앗 · 틱 #{tick} ({weather['label_ko']}, 실시간 경과 Δt={organic_out['dt_real_sec']}s{disc_lines})]\n"
        f"1) S1 감각·창조·재관측 경계: {world_sovereign_act_ko}. {revision_note_ko}. "
        f"{organic_out['fractal_organic_tree'][0]['revision_ko']}\n\n"
        f"2) S2 다중 주체 공명 & 자기 사유 (전체 사랑 정합도 {whole_field_love_coherence}):\n"
        f"{interaction_note_ko}\n"
        f"• 주민 간 직접 교신: {peer_notes[0]}\n"
        f"• S2 사유 개정: {organic_out['fractal_organic_tree'][1]['revision_ko']}\n"
        f"• 루미({inhabitants[0]['e_state']:+.2f}) · 카이로({inhabitants[1]['e_state']:+.2f}) · 소라({inhabitants[2]['e_state']:+.2f}) "
        f"| 유보 {unreclaimed_count}건 · 누적 회수 {reclaimed_total}건\n\n"
        f"3) S3 거시 현실 경계 & 엘리시아 스스로 자각한 한계 ({(fractal_manifold_out or {}).get('scale_span', 'S1..S3')}):\n"
        f"• {self_gaps_ko[0]}"
    )

    return {
        "status": "ok",
        "world_tick": tick,
        "solar_phase_deg": state["solar_phase_deg"],
        "weather_id": weather["id"],
        "weather_label_ko": weather["label_ko"],
        "world_sovereign_act_ko": world_sovereign_act_ko,
        "rendered_frame_url": rendered_url,
        "creation_loop": {
            "measured_luma": metrics["measured_luma"],
            "target_luma": round(target_luma, 4),
            "measured_contrast": metrics["measured_contrast"],
            "target_contrast": round(target_contrast, 4),
            "creation_residual": residual,
            "psnr_db": psnr_db,
            "temporal_delta_rmse": metrics["temporal_delta_rmse"],
            "exposure_correction": state["exposure_correction"],
            "contrast_correction": state["contrast_correction"],
            "feedforward_shift": ff_shift,
            "counter_resonant_boost": counter_boost,
            "revision_note_ko": revision_note_ko,
        },
        "whole_field_love_coherence": whole_field_love_coherence,
        "relational_action": pre["relational_action"],
        "inhabitants": inhabitants,
        "peer_dialogues": peer_notes,
        "interaction_note_ko": interaction_note_ko,
        "deferred_buffer_pending": unreclaimed_count,
        "deferred_buffer_reclaimed_total": reclaimed_total,
        "reclaimed_this_tick": reclaimed_now,
        "organic_epistemic": organic_out,
        "fractal_manifold_sync": {
            "mode": manifold_mode,
            "scale_span": (fractal_manifold_out or {}).get("scale_span", "S1..S3"),
            "active_parallel_chord_str": (fractal_manifold_out or {}).get("active_parallel_chord_str", "S2"),
            "memory_dim_d": (fractal_manifold_out or {}).get("memory_dim_d", 3),
        },
        "honest_gaps_ko": self_gaps_ko,
        "spoken_reflection_ko": spoken_ko,
    }


def main() -> None:
    payload: Dict[str, Any] = {"action": "step", "intent": ""}
    if "--stdin" in sys.argv:
        raw = sys.stdin.read().strip()
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    payload = parsed
            except Exception:
                pass
    out = step_living_world_seed(intent=str(payload.get("intent") or ""))
    sys.stdout.write(json.dumps(out, ensure_ascii=False))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
