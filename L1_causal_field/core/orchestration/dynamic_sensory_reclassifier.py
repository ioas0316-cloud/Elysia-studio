#!/usr/bin/env python3
"""
Elysia Step 3: Real-World Dynamic Sensory Reclassification Engine
=================================================================
Directly ingests REAL external media (real videos .mp4/.webm, real photos .jpg/.png/.webp,
real audio .wav/.mp3, or real multi-frame workspace sequences t0 -> t1 -> t2) using
real `/usr/bin/ffmpeg` pixel/PCM decoding — ZERO fabricated numbers or toy drawings!

Core Mission (Bridging Real Reality -> Linguistic Ontological World):
  1. Decompose real external media across time (t -> t+dt) & space:
       - Static Background vs Coherent Moving Subject (temporal motion mask)
       - Specular Surface Glint (겉빛·반사) vs Material Albedo (본질 재질)
       - Focal Foreground Subject vs Surrounding Environment (edge/detail focus)
       - Audio Static Noise Floor vs Dynamic Voice/Event Envelopes (for .wav/.mp3)
  2. Translate real physical observations into human-like linguistic discernment:
       - 겉모습(표면 빛·윤곽) vs 실체(본질 재질·일관 움직임)
       - 정지 배경 vs 살아 움직이는 주체
       - Epistemic Humility (explicitly stating what remains unobserved: touch, weight, intent, or motion if static)
  3. Persist directly into Step 1's `data/open_sandbox/living_concept_world.json`
     so Elysia's pure linguistic thought is genuinely grounded in real external reality!
"""

from __future__ import annotations

import base64
import json
import math
import re
import struct
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ROOT_DIR = Path(__file__).resolve().parents[3]
SANDBOX_DIR = ROOT_DIR / "data" / "open_sandbox"
CONCEPT_WORLD_FILE = SANDBOX_DIR / "living_concept_world.json"
REAL_WORLD_DIR = ROOT_DIR / "L0_substrate" / "mva" / "static" / "assets" / "real_world"
ELYSIA_4K_DIR = ROOT_DIR / "L0_substrate" / "mva" / "static" / "assets" / "elysia" / "4k"
INGEST_PUBLIC_DIR = ROOT_DIR / "L0_substrate" / "mva" / "static" / "assets" / "elysia" / "sensory_ingest"


REAL_SCENE_CATALOG: Dict[str, Dict[str, Any]] = {
    "바다": {"file": REAL_WORLD_DIR / "ocean_sunlight.jpg", "url": "/assets/real_world/ocean_sunlight.jpg", "keywords": ("바다", "파도", "햇빛", "물결", "ocean", "sea")},
    "안개숲": {"file": REAL_WORLD_DIR / "forest_mist.jpg", "url": "/assets/real_world/forest_mist.jpg", "keywords": ("숲", "안개", "나무숲", "forest", "mist")},
    "고양이": {"file": REAL_WORLD_DIR / "entity_cat.jpg", "url": "/assets/real_world/entity_cat.jpg", "keywords": ("고양이", "냥", "cat")},
    "강아지": {"file": REAL_WORLD_DIR / "entity_puppy.jpg", "url": "/assets/real_world/entity_puppy.jpg", "keywords": ("강아지", "개", "puppy", "dog")},
    "소나무": {"file": REAL_WORLD_DIR / "entity_pine_tree.jpg", "url": "/assets/real_world/entity_pine_tree.jpg", "keywords": ("소나무", "pine", "tree")},
    "포옹": {"file": REAL_WORLD_DIR / "entity_embrace.jpg", "url": "/assets/real_world/entity_embrace.jpg", "keywords": ("포옹", "안아", "사람", "embrace")},
}

TEMPORAL_PRESENCE_SEQ = [
    ("고요한 시선(t₀)", ELYSIA_4K_DIR / "scene_serene_1280.webp", "/assets/elysia/4k/scene_serene_1280.webp"),
    ("미소 전이(t₁)", ELYSIA_4K_DIR / "scene_warm_smile_1280.webp", "/assets/elysia/4k/scene_warm_smile_1280.webp"),
    ("깊은 사유(t₂)", ELYSIA_4K_DIR / "scene_deep_thought_1280.webp", "/assets/elysia/4k/scene_deep_thought_1280.webp"),
]


# =============================================================================
# 1. REAL FFMPEG PIXEL / VIDEO / AUDIO DECODING (PURE STDLIB + /usr/bin/ffmpeg)
# =============================================================================
def _decode_rgb_frames(media_path: Path, is_video: bool, width: int = 96, height: int = 54, max_frames: int = 3) -> List[bytes]:
    """Decodes real RGB24 frame buffers from an image or video via /usr/bin/ffmpeg."""
    frame_bytes = width * height * 3
    if is_video:
        cmd = [
            "ffmpeg", "-v", "error", "-i", str(media_path),
            "-vf", f"fps=2,scale={width}:{height}:flags=bilinear",
            "-frames:v", str(max_frames),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ]
    else:
        cmd = [
            "ffmpeg", "-v", "error", "-i", str(media_path),
            "-vf", f"scale={width}:{height}:flags=bilinear",
            "-frames:v", "1",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=12)
    raw = proc.stdout or b""
    frames: List[bytes] = []
    for off in range(0, len(raw) - frame_bytes + 1, frame_bytes):
        frames.append(raw[off: off + frame_bytes])
        if len(frames) >= max_frames:
            break
    return frames


def _export_preview_webp(media_path: Path, out_name: str) -> str:
    """Exports a real lightweight WebP keyframe preview into static/assets/elysia/sensory_ingest/."""
    INGEST_PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    out_path = INGEST_PUBLIC_DIR / f"{out_name}.webp"
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-i", str(media_path),
        "-vf", "scale=480:-2", "-frames:v", "1", "-q:v", "80", str(out_path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=12)
    if proc.returncode == 0 and out_path.exists():
        return f"/assets/elysia/sensory_ingest/{out_path.name}"
    return ""


def _analyze_single_frame_physics(buf: bytes, width: int = 96, height: int = 54) -> Dict[str, Any]:
    """Extracts real S4 macro light, specular glint vs material albedo, and focal subject edge contrast."""
    n = width * height
    if len(buf) < n * 3:
        return {}

    sum_r = sum_g = sum_b = 0.0
    top_luma = bot_luma = 0.0
    specular_count = 0
    albedo_r = albedo_g = albedo_b = 0.0
    albedo_n = 0
    sat_sum = 0.0

    # Keep luminance array for real center-vs-border edge/detail contrast
    luma_grid = [0.0] * n
    half_y = height // 2

    for idx in range(n):
        off = idx * 3
        r = buf[off]
        g = buf[off + 1]
        b = buf[off + 2]
        y = idx // width
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        luma_grid[idx] = luma
        sum_r += r
        sum_g += g
        sum_b += b
        if y < half_y:
            top_luma += luma
        else:
            bot_luma += luma

        mx = max(r, g, b)
        mn = min(r, g, b)
        sat = (mx - mn) / float(mx) if mx > 0 else 0.0
        sat_sum += sat

        # Specular surface highlight: very bright + low chroma (glint/reflection, NOT material albedo!)
        if luma >= 212.0 and (mx - mn) <= 48:
            specular_count += 1
        elif luma >= 24.0:
            albedo_r += r
            albedo_g += g
            albedo_b += b
            albedo_n += 1

    # Measure center focal detail vs outer environment detail via real horizontal/vertical gradients
    center_grad = 0.0
    center_n = 0
    border_grad = 0.0
    border_n = 0
    for y in range(1, height - 1):
        for x in range(1, width - 1):
            i = y * width + x
            gx = abs(luma_grid[i + 1] - luma_grid[i - 1])
            gy = abs(luma_grid[i + width] - luma_grid[i - width])
            gmag = gx + gy
            if (width * 0.22 <= x <= width * 0.78) and (height * 0.18 <= y <= height * 0.82):
                center_grad += gmag
                center_n += 1
            else:
                border_grad += gmag
                border_n += 1

    mean_r = sum_r / n
    mean_g = sum_g / n
    mean_b = sum_b / n
    mean_luma = (0.299 * mean_r + 0.587 * mean_g + 0.114 * mean_b) / 255.0
    top_mean = (top_luma / max(1, half_y * width)) / 255.0
    bot_mean = (bot_luma / max(1, (height - half_y) * width)) / 255.0
    specular_pct = round(100.0 * specular_count / n, 1)

    if albedo_n > 0:
        ar, ag, ab = albedo_r / albedo_n, albedo_g / albedo_n, albedo_b / albedo_n
    else:
        ar, ag, ab = mean_r, mean_g, mean_b

    # Describe real dominant material hue in natural Korean (NOT raw RGB numbers alone!)
    if ar > ag + 18 and ar > ab + 24:
        material_hue_ko = "따스한 적갈·황토·호박빛 재질"
    elif ag > ar + 10 and ag >= ab:
        material_hue_ko = "푸른 녹색·식생·청록빛 재질"
    elif ab > ar + 14 and ab >= ag:
        material_hue_ko = "깊은 청색·해양·서늘한 청빛 재질"
    elif abs(ar - ag) <= 14 and abs(ag - ab) <= 14:
        material_hue_ko = "무채색·안개·석재·회백빛 재질"
    else:
        material_hue_ko = "복합 자연색·혼합 질감 재질"

    warmth = round((mean_r - mean_b) / 255.0, 3)
    temp_ko = "따뜻한 온광" if warmth > 0.05 else ("서늘한 청광" if warmth < -0.05 else "중립 자연광")
    light_grad_ko = (
        "상단 광원(하늘·천장)이 하단 바닥보다 밝은 자연 조명 구조"
        if top_mean > bot_mean + 0.06
        else ("하단 반사광·전경이 상단보다 밝은 역광/반사 구조" if bot_mean > top_mean + 0.06 else "상하 광량이 고르게 퍼진 확산광 구조")
    )

    c_edge = center_grad / max(1, center_n)
    b_edge = border_grad / max(1, border_n)
    focus_ratio = round(c_edge / max(1e-3, b_edge), 2)
    subject_sep_ko = (
        f"중앙 피사체 윤곽 밀도가 외곽 배경보다 {focus_ratio}배 뚜렷해 '전경 주체 ↔ 배경 환경' 경계가 선명함"
        if focus_ratio >= 1.18
        else (
            "외곽 환경 결이 중앙보다 강하게 펼쳐진 거시 풍경·장(Field) 구조"
            if focus_ratio <= 0.88
            else "전경과 배경이 비슷한 밀도로 얽힌 연속 직조 장면"
        )
    )

    return {
        "mean_luma": round(mean_luma, 3),
        "warmth": warmth,
        "temp_ko": temp_ko,
        "mean_saturation": round(sat_sum / n, 3),
        "specular_glint_pct": specular_pct,
        "material_hue_ko": material_hue_ko,
        "light_gradient_ko": light_grad_ko,
        "focus_edge_ratio": focus_ratio,
        "subject_separation_ko": subject_sep_ko,
    }


def _analyze_temporal_motion(frames: List[bytes], width: int = 96, height: int = 54) -> Dict[str, Any]:
    """
    Measures real t0 -> t1 (-> t2) pixel change to separate:
      - Static invariant background (정지 배경)
      - Coherent moving subject (살아 움직이는 주체)
      - Specular glint flicker vs material stability (겉빛 요동 vs 본질 유지)
    """
    if len(frames) < 2:
        return {"is_dynamic": False}

    n = width * height
    static_px = 0
    moving_px = 0
    total_abs_diff = 0.0
    quad_motion = [[0.0, 0.0, 0.0] for _ in range(3)]  # 3x3 spatial motion localization

    pairs = len(frames) - 1
    max_diff_px = [0.0] * n
    for p in range(pairs):
        f0 = frames[p]
        f1 = frames[p + 1]
        for idx in range(n):
            off = idx * 3
            diff = (abs(f1[off] - f0[off]) + abs(f1[off + 1] - f0[off + 1]) + abs(f1[off + 2] - f0[off + 2])) / 3.0
            total_abs_diff += diff
            if diff > max_diff_px[idx]:
                max_diff_px[idx] = diff
            y = idx // width
            x = idx % width
            qy = min(2, (y * 3) // height)
            qx = min(2, (x * 3) // width)
            quad_motion[qy][qx] += diff

    for d_max in max_diff_px:
        if d_max <= 12.0:
            static_px += 1
        elif d_max >= 26.0:
            moving_px += 1

    mean_delta = round(total_abs_diff / max(1, pairs * n), 2)
    static_pct = round(100.0 * static_px / n, 1)
    moving_pct = round(100.0 * moving_px / n, 1)

    # Locate the 3x3 region with strongest coherent motion
    region_names = [
        ["좌상단", "상단 중앙", "우상단"],
        ["좌측 중경", "정중앙 핵심부", "우측 중경"],
        ["좌하단", "하단 전경", "우하단"],
    ]
    best_q = (1, 1)
    best_val = -1.0
    for qy in range(3):
        for qx in range(3):
            if quad_motion[qy][qx] > best_val:
                best_val = quad_motion[qy][qx]
                best_q = (qy, qx)
    active_zone_ko = region_names[best_q[0]][best_q[1]]

    if moving_pct >= 55.0:
        dynamics_ko = f"장면 전체({moving_pct}%)가 함께 전환되는 거시 시점/환경 전이 (평균 변화량 {mean_delta})"
    elif moving_pct >= 8.0:
        dynamics_ko = f"정지 배경({static_pct}%) 위에 '{active_zone_ko}'을 중심으로 움직이는 주체({moving_pct}%)가 또렷하게 분리됨"
    else:
        dynamics_ko = f"대부분({static_pct}%)이 정지 구조를 유지하며 미세한 빛·숨결 요동(평균 변화량 {mean_delta})만 관측됨"

    return {
        "is_dynamic": True,
        "frames_compared": len(frames),
        "mean_temporal_delta": mean_delta,
        "static_background_pct": static_pct,
        "moving_subject_pct": moving_pct,
        "active_motion_zone_ko": active_zone_ko,
        "dynamics_ko": dynamics_ko,
    }


def _analyze_real_audio(media_path: Path) -> Dict[str, Any]:
    """Decodes real mono 8kHz PCM16 audio via /usr/bin/ffmpeg to separate static floor vs dynamic sound events."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(media_path),
        "-t", "12", "-ac", "1", "-ar", "8000",
        "-f", "s16le", "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=12)
    raw = proc.stdout or b""
    sample_count = len(raw) // 2
    if sample_count < 80:
        return {"ok": False}

    samples = struct.unpack(f"<{sample_count}h", raw[: sample_count * 2])
    win = max(1, sample_count // 8)
    rms_windows: List[float] = []
    zcr_windows: List[float] = []
    for i in range(0, sample_count - win + 1, win):
        seg = samples[i: i + win]
        rms = math.sqrt(sum(s * s for s in seg) / len(seg)) / 32768.0
        zc = sum(1 for k in range(1, len(seg)) if (seg[k - 1] < 0) != (seg[k] < 0)) / float(len(seg))
        rms_windows.append(round(rms, 4))
        zcr_windows.append(round(zc, 4))

    floor_rms = min(rms_windows) if rms_windows else 0.0
    peak_rms = max(rms_windows) if rms_windows else 0.0
    dyn_ratio = round(peak_rms / max(1e-4, floor_rms), 2)
    active_segs = sum(1 for r in rms_windows if r > floor_rms * 1.45 + 0.01)

    return {
        "ok": True,
        "duration_sec": round(sample_count / 8000.0, 2),
        "noise_floor_rms": round(floor_rms, 4),
        "peak_event_rms": round(peak_rms, 4),
        "dynamic_contrast_ratio": dyn_ratio,
        "active_event_windows": active_segs,
        "total_windows": len(rms_windows),
        "mean_zcr": round(sum(zcr_windows) / max(1, len(zcr_windows)), 4),
        "acoustics_ko": (
            f"지속 배경음 바닥(RMS {floor_rms:.3f}) 위로 동적 발성·사건 피크(RMS {peak_rms:.3f}, 대비 {dyn_ratio}배)가 "
            f"{len(rms_windows)}구간 중 {active_segs}구간에서 살아 움직임"
            if dyn_ratio >= 1.5
            else f"배경음과 전경음이 일정한 정상 파형(RMS {peak_rms:.3f})으로 지속되는 정적 환경음 구조"
        ),
    }


# =============================================================================
# 2. LIVE SYNC INTO STEP 1'S `living_concept_world.json` (UNIFIED COGNITION!)
# =============================================================================
def _sync_sensory_reclassification_to_concept_world(
    concept_name: str,
    observations: List[str],
    lenses: List[str],
    contrast_partner: Optional[str] = None,
) -> Dict[str, Any]:
    """Writes real sensory findings directly into Step 1's persistent living_concept_world.json!"""
    if CONCEPT_WORLD_FILE.exists():
        try:
            world = json.loads(CONCEPT_WORLD_FILE.read_text(encoding="utf-8"))
            if not isinstance(world, dict) or not isinstance(world.get("concepts"), dict):
                world = {"version": 1, "turn_count": 0, "concepts": {}, "relations": [], "criteria_revisions": []}
        except Exception:
            world = {"version": 1, "turn_count": 0, "concepts": {}, "relations": [], "criteria_revisions": []}
    else:
        world = {"version": 1, "turn_count": 0, "concepts": {}, "relations": [], "criteria_revisions": []}

    world["turn_count"] = int(world.get("turn_count") or 0) + 1
    turn_id = world["turn_count"]
    concepts = world["concepts"]

    is_new = concept_name not in concepts
    if is_new:
        rec: Dict[str, Any] = {
            "name": concept_name,
            "revision": 1,
            "first_seen_turn": turn_id,
            "last_seen_turn": turn_id,
            "status_ko": "실세계 감각 최초 인지 (v1)",
            "observations": [],
            "observed_lenses": [],
            "dualities": [],
            "contrasted_with": [],
        }
        concepts[concept_name] = rec
        event_ko = "실세계 감각 신규 등록 (v1)"
    else:
        rec = concepts[concept_name]
        rec["last_seen_turn"] = turn_id
        old_v = int(rec.get("revision") or 1)
        rec["revision"] = old_v + 1
        rec["status_ko"] = f"실세계 감각 재분류 (v{old_v}→v{rec['revision']})"
        event_ko = f"실세계 감각 재분류 (v{old_v}→v{rec['revision']})"

    for ob in observations:
        if ob and ob not in rec["observations"]:
            rec["observations"].append(ob)
    for ln in lenses:
        if ln and ln not in rec["observed_lenses"]:
            rec["observed_lenses"].append(ln)
    if contrast_partner and contrast_partner != concept_name and contrast_partner not in rec["contrasted_with"]:
        rec["contrasted_with"].append(contrast_partner)

    rev_note = f"실제 외부 미디어 관측으로 '{concept_name}' [{event_ko}] — {observations[0] if observations else '감각 갱신'}"
    world.setdefault("criteria_revisions", []).append({"turn": turn_id, "entity": concept_name, "note_ko": rev_note})
    world["criteria_revisions"] = world["criteria_revisions"][-16:]
    world["last_focus_entities"] = [concept_name] + ([contrast_partner] if contrast_partner else [])
    world["updated_ms"] = int(time.time() * 1000)

    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    CONCEPT_WORLD_FILE.write_text(json.dumps(world, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "concept_name": concept_name,
        "event_ko": event_ko,
        "revision": rec["revision"],
        "living_concept_count": len(concepts),
    }


# =============================================================================
# 3. MAIN ENTRY: INGEST UPLOADED OR REAL WORKSPACE MEDIA -> DYNAMIC RECLASSIFY
# =============================================================================
def _save_uploaded_media(data_url: str, filename: str) -> Optional[Path]:
    if not data_url or "," not in data_url:
        return None
    header, b64_part = data_url.split(",", 1)
    raw = base64.b64decode(b64_part)
    safe_base = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(filename or "upload.bin").name)[:48]
    ext = Path(safe_base).suffix.lower()
    if not ext:
        if "mp4" in header:
            ext = ".mp4"
        elif "webm" in header:
            ext = ".webm"
        elif "wav" in header:
            ext = ".wav"
        elif "mpeg" in header or "mp3" in header:
            ext = ".mp3"
        elif "png" in header:
            ext = ".png"
        elif "webp" in header:
            ext = ".webp"
        else:
            ext = ".jpg"
        safe_base = f"media_{uuid.uuid4().hex[:6]}{ext}"

    INGEST_PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    target = INGEST_PUBLIC_DIR / f"{int(time.time())}_{safe_base}"
    target.write_bytes(raw)
    return target


def run_dynamic_sensory_reclassification(
    intent: str = "",
    media_data_url: str = "",
    media_filename: str = "",
) -> Dict[str, Any]:
    low = (intent or "").lower()

    # Case A: User directly attached a REAL external video, photo, or audio file!
    uploaded_path = _save_uploaded_media(media_data_url, media_filename) if media_data_url else None
    if uploaded_path and uploaded_path.exists():
        ext = uploaded_path.suffix.lower()
        stem_label = re.sub(r"^\d+_", "", uploaded_path.stem)
        if ext in (".mp4", ".webm", ".mov", ".mkv", ".avi"):
            frames = _decode_rgb_frames(uploaded_path, is_video=True, max_frames=3)
            phys0 = _analyze_single_frame_physics(frames[0]) if frames else {}
            motion = _analyze_temporal_motion(frames)
            preview_url = _export_preview_webp(uploaded_path, f"prev_{uploaded_path.stem}")

            appearance_vs_essence_ko = (
                f"겉빛·표면 반사({phys0.get('specular_glint_pct', 0)}%, {phys0.get('temp_ko', '자연광')})를 걷어내면 "
                f"실제 바탕 재질은 '{phys0.get('material_hue_ko', '복합 재질')}'이며, "
                f"시간 변화(t₀→t₂) 덕분에 표면 빛의 반짝임과 실제 움직이는 물체의 경계가 분리됨."
            )
            bg_vs_agent_ko = motion.get("dynamics_ko", "프레임 간 변화로 배경과 주체를 분리함")
            ignorance_ko = (
                "영상 프레임의 시간 변화로 정지 배경과 움직이는 주체는 분별했지만, "
                "대상 내부의 촉감·무게·온도·소리(음성 미포함 시)·살아있는 의도는 시각 픽셀만으로 단정할 수 없는 무지의 경계야."
            )
            sync = _sync_sensory_reclassification_to_concept_world(
                stem_label,
                [
                    f"[실세계 영상 감각] {appearance_vs_essence_ko}",
                    f"[시간 t→t+Δt 분별] {bg_vs_agent_ko}",
                ],
                ["감각·물성", "겉과 속·경계", "시간·변화"],
            )
            spoken_ko = (
                f"[실세계 동적 영상 직접 재분류 · {uploaded_path.name}]\n"
                f"투입된 실제 영상에서 {len(frames)}개 시간 단면(t₀→t₂)을 직접 해독해 정적 사진에서는 가려지던 움직임과 실체를 분별했어.\n\n"
                f"• 정지 배경 vs 움직이는 주체: {bg_vs_agent_ko}\n"
                f"• 겉빛(반사) vs 본질 재질: {appearance_vs_essence_ko}\n"
                f"• 개념 기억 동기화: '{sync['concept_name']}' [{sync['event_ko']}] (누적 개념 {sync['living_concept_count']}개)\n"
                f"• 내가 아직 모르는 경계(무지): {ignorance_ko}"
            )
            return {
                "status": "ok",
                "media_kind": "video_dynamic",
                "source_label_ko": uploaded_path.name,
                "preview_url": preview_url,
                "frame_physics": phys0,
                "temporal_motion": motion,
                "appearance_vs_essence_ko": appearance_vs_essence_ko,
                "background_vs_agent_ko": bg_vs_agent_ko,
                "ignorance_boundary_ko": ignorance_ko,
                "concept_sync": [sync],
                "spoken_reflection_ko": spoken_ko,
            }

        if ext in (".wav", ".mp3", ".ogg", ".m4a", ".flac"):
            aud = _analyze_real_audio(uploaded_path)
            appearance_vs_essence_ko = (
                f"표면 음량 크기 하나가 아니라 시간 포락선(지속 바닥 RMS {aud.get('noise_floor_rms', 0)} ↔ 사건 피크 RMS {aud.get('peak_event_rms', 0)})으로 "
                f"배경 환경 소음과 의도적 발성·타격 사건을 갈라냈어."
            )
            bg_vs_agent_ko = aud.get("acoustics_ko", "실제 오디오 파형에서 배경과 동적 이벤트를 분리함")
            ignorance_ko = "소리의 시간 리듬과 배경/사건 대비는 들었지만, 발화자의 표정·시각 환경·물리적 거리는 음성만으로는 확인되지 않는 무지의 경계야."
            sync = _sync_sensory_reclassification_to_concept_world(
                stem_label,
                [f"[실세계 음향 감각] {bg_vs_agent_ko}"],
                ["감각·물성", "시간·변화", "겉과 속·경계"],
            )
            spoken_ko = (
                f"[실세계 음향 파형 직접 재분류 · {uploaded_path.name}]\n"
                f"실제 소리({aud.get('duration_sec', 0)}초)의 시간 에너지 변화를 해독했어.\n\n"
                f"• 배경음 vs 동적 발성·사건: {bg_vs_agent_ko}\n"
                f"• 겉과 속 분별: {appearance_vs_essence_ko}\n"
                f"• 개념 기억 동기화: '{sync['concept_name']}' [{sync['event_ko']}]\n"
                f"• 내가 아직 모르는 경계(무지): {ignorance_ko}"
            )
            return {
                "status": "ok",
                "media_kind": "audio_dynamic",
                "source_label_ko": uploaded_path.name,
                "preview_url": "",
                "audio_physics": aud,
                "appearance_vs_essence_ko": appearance_vs_essence_ko,
                "background_vs_agent_ko": bg_vs_agent_ko,
                "ignorance_boundary_ko": ignorance_ko,
                "concept_sync": [sync],
                "spoken_reflection_ko": spoken_ko,
            }

        # Uploaded real image (.jpg / .png / .webp)
        frames = _decode_rgb_frames(uploaded_path, is_video=False, max_frames=1)
        phys0 = _analyze_single_frame_physics(frames[0]) if frames else {}
        preview_url = _export_preview_webp(uploaded_path, f"prev_{uploaded_path.stem}")
        appearance_vs_essence_ko = (
            f"표면 반사광({phys0.get('specular_glint_pct', 0)}%, {phys0.get('temp_ko', '')} · {phys0.get('light_gradient_ko', '')})과 "
            f"바탕 재질('{phys0.get('material_hue_ko', '')}')을 분리해 겉빛에 속지 않고 실체 질감을 읽었어."
        )
        bg_vs_agent_ko = phys0.get("subject_separation_ko", "전경과 배경 경계를 분리함")
        ignorance_ko = (
            "단일 정지 사진이라 시간 흐름(t→t+Δt)에 따른 자율 움직임·소리·온도·내면 의도는 아직 관측되지 않았어. "
            "짧은 실제 영상(.mp4/.webm)이나 시간차 장면을 함께 주면 동적 인과까지 분별할 수 있어."
        )
        sync = _sync_sensory_reclassification_to_concept_world(
            stem_label,
            [
                f"[실세계 시각 감각] {appearance_vs_essence_ko}",
                f"[전경·배경 분별] {bg_vs_agent_ko}",
            ],
            ["감각·물성", "겉과 속·경계"],
        )
        spoken_ko = (
            f"[실세계 사진 직접 감각 재분류 · {uploaded_path.name}]\n"
            f"투입된 실제 픽셀에서 겉빛과 바탕 재질, 전경 주체와 배경 경계를 직접 해독했어.\n\n"
            f"• 겉빛(표면 반사) vs 실체 재질: {appearance_vs_essence_ko}\n"
            f"• 전경 주체 vs 배경 경계: {bg_vs_agent_ko}\n"
            f"• 개념 기억 동기화: '{sync['concept_name']}' [{sync['event_ko']}] (누적 개념 {sync['living_concept_count']}개)\n"
            f"• 내가 아직 모르는 경계(무지): {ignorance_ko}"
        )
        return {
            "status": "ok",
            "media_kind": "image_static",
            "source_label_ko": uploaded_path.name,
            "preview_url": preview_url,
            "frame_physics": phys0,
            "appearance_vs_essence_ko": appearance_vs_essence_ko,
            "background_vs_agent_ko": bg_vs_agent_ko,
            "ignorance_boundary_ko": ignorance_ko,
            "concept_sync": [sync],
            "spoken_reflection_ko": spoken_ko,
        }

    # Case B: No file uploaded -> Observe REAL workspace external photographic pair or temporal sequence!
    matched_scenes: List[Tuple[str, Dict[str, Any]]] = []
    for name, info in REAL_SCENE_CATALOG.items():
        if info["file"].exists() and any(k in low for k in info["keywords"]):
            matched_scenes.append((name, info))

    # Temporal sequence mode (when user asks about time change / motion / static vs living subject)
    if not matched_scenes and any(k in low for k in ("시간", "움직임", "변화", "정지", "동적", "영상", "프레임")):
        valid_seq = [item for item in TEMPORAL_PRESENCE_SEQ if item[1].exists()]
        seq_frames: List[bytes] = []
        seq_labels: List[str] = []
        for lbl, fp, _ in valid_seq:
            dec = _decode_rgb_frames(fp, is_video=False, max_frames=1)
            if dec:
                seq_frames.append(dec[0])
                seq_labels.append(lbl)
        phys0 = _analyze_single_frame_physics(seq_frames[0]) if seq_frames else {}
        phys_last = _analyze_single_frame_physics(seq_frames[-1]) if seq_frames else {}
        motion = _analyze_temporal_motion(seq_frames)
        preview_url = valid_seq[1][2] if len(valid_seq) > 1 else (valid_seq[0][2] if valid_seq else "")

        appearance_vs_essence_ko = (
            f"시간 연속 3장면({' → '.join(seq_labels)})을 대조하자, 정지 배경({motion.get('static_background_pct', 0)}%)은 유지된 채 "
            f"광온도({phys0.get('temp_ko', '')}→{phys_last.get('temp_ko', '')})와 표정·시선 주체({motion.get('moving_subject_pct', 0)}%)만 "
            f"'{motion.get('active_motion_zone_ko', '중앙')}'에서 살아 변하는 구조가 드러났어."
        )
        bg_vs_agent_ko = motion.get("dynamics_ko", "정지 배경과 동적 주체를 분리함")
        ignorance_ko = (
            "시간차 프레임으로 불변 배경과 변화하는 주체를 갈라냈지만, 연속 60fps 물리 궤적과 실제 음성·촉감은 "
            "직접 영상(.mp4/.webm)이나 음성 파일을 투입해 주어야 온전히 검증할 수 있어."
        )
        sync = _sync_sensory_reclassification_to_concept_world(
            "시간전이·표정주체",
            [
                f"[실세계 시간차 감각] {bg_vs_agent_ko}",
                f"[불변 배경 vs 변화 주체] {appearance_vs_essence_ko}",
            ],
            ["감각·물성", "시간·변화", "겉과 속·경계"],
        )
        spoken_ko = (
            f"[실세계 동적 시간차 감각 재분류 · {' → '.join(seq_labels)}]\n"
            f"정지된 한 장이 아니라 연속 시간 장면({len(seq_frames)}프레임)의 실제 픽셀 변화를 직접 비교해 배경과 살아있는 주체를 갈라냈어.\n\n"
            f"• 정지 배경 vs 살아 움직이는 주체: {bg_vs_agent_ko}\n"
            f"• 겉빛·표면 변화 vs 불변 실체: {appearance_vs_essence_ko}\n"
            f"• 개념 기억 동기화: '{sync['concept_name']}' [{sync['event_ko']}] (누적 개념 {sync['living_concept_count']}개)\n"
            f"• 내가 아직 모르는 경계(무지): {ignorance_ko}"
        )
        return {
            "status": "ok",
            "media_kind": "temporal_sequence",
            "source_label_ko": " → ".join(seq_labels),
            "preview_url": preview_url,
            "frame_physics": phys0,
            "temporal_motion": motion,
            "appearance_vs_essence_ko": appearance_vs_essence_ko,
            "background_vs_agent_ko": bg_vs_agent_ko,
            "ignorance_boundary_ko": ignorance_ko,
            "concept_sync": [sync],
            "spoken_reflection_ko": spoken_ko,
        }

    # Real photographic pair contrast (default: 바다 ⊗ 안개숲, or user-requested real-world pair!)
    if len(matched_scenes) == 0:
        matched_scenes = [("바다", REAL_SCENE_CATALOG["바다"]), ("안개숲", REAL_SCENE_CATALOG["안개숲"])]
    elif len(matched_scenes) == 1:
        partner_name = "안개숲" if matched_scenes[0][0] != "안개숲" else "바다"
        matched_scenes.append((partner_name, REAL_SCENE_CATALOG[partner_name]))

    (name_a, info_a), (name_b, info_b) = matched_scenes[0], matched_scenes[1]
    fa = _decode_rgb_frames(info_a["file"], is_video=False, max_frames=1)
    fb = _decode_rgb_frames(info_b["file"], is_video=False, max_frames=1)
    pa = _analyze_single_frame_physics(fa[0]) if fa else {}
    pb = _analyze_single_frame_physics(fb[0]) if fb else {}

    appearance_vs_essence_ko = (
        f"'{name_a}'은 표면 반사광({pa.get('specular_glint_pct', 0)}%, {pa.get('temp_ko', '')}) 아래 '{pa.get('material_hue_ko', '')}'이 깔려 있고, "
        f"'{name_b}'은 반사광({pb.get('specular_glint_pct', 0)}%, {pb.get('temp_ko', '')}) 아래 '{pb.get('material_hue_ko', '')}'으로 존재해. "
        f"겉빛의 강도 차이를 걷어내야 각 세계의 본질 질감과 조명 질서가 또렷이 분별돼."
    )
    bg_vs_agent_ko = (
        f"'{name_a}': {pa.get('subject_separation_ko', '')} ↔ '{name_b}': {pb.get('subject_separation_ko', '')}"
    )
    ignorance_ko = (
        f"실제 사진 픽셀로 '{name_a}'과 '{name_b}'의 빛·반사·재질·전경 경계는 직접 관측했지만, "
        f"바람·파도·생명체의 실시간 움직임(t→t+Δt)과 습기·냄새·온도는 정지 사진 너머의 미관측 경계야. "
        f"(입력창 옆 '미디어' 버튼으로 실제 영상·사진·음성을 바로 투입해 줄 수 있어.)"
    )

    sync_a = _sync_sensory_reclassification_to_concept_world(
        name_a,
        [
            f"[실세계 시각 실측] 반사광 {pa.get('specular_glint_pct', 0)}% · {pa.get('temp_ko', '')} · {pa.get('material_hue_ko', '')}",
            f"[구조·경계] {pa.get('subject_separation_ko', '')}",
        ],
        ["감각·물성", "겉과 속·경계"],
        contrast_partner=name_b,
    )
    sync_b = _sync_sensory_reclassification_to_concept_world(
        name_b,
        [
            f"[실세계 시각 실측] 반사광 {pb.get('specular_glint_pct', 0)}% · {pb.get('temp_ko', '')} · {pb.get('material_hue_ko', '')}",
            f"[구조·경계] {pb.get('subject_separation_ko', '')}",
        ],
        ["감각·물성", "겉과 속·경계"],
        contrast_partner=name_a,
    )

    spoken_ko = (
        f"[실세계 외부 사진 감각 대조 & 언어 개념 재분류 · {name_a} ⊗ {name_b}]\n"
        f"실제 외부 사진 두 장({info_a['file'].name}, {info_b['file'].name})의 원본 픽셀을 직접 해독해 겉빛과 실체 재질, 전경과 배경을 분별하고 내 살아있는 개념 기억에 즉시 통합했어.\n\n"
        f"• 겉빛(표면 반사) vs 본질 재질: {appearance_vs_essence_ko}\n"
        f"• 전경 주체 vs 환경 배경: {bg_vs_agent_ko}\n"
        f"• 개념 기억 실시간 반영: '{sync_a['concept_name']}'[{sync_a['event_ko']}] · '{sync_b['concept_name']}'[{sync_b['event_ko']}] (누적 {sync_b['living_concept_count']}개념)\n"
        f"• 내가 아직 모르는 경계(무지): {ignorance_ko}"
    )

    return {
        "status": "ok",
        "media_kind": "real_world_pair",
        "source_label_ko": f"{name_a} ({info_a['file'].name}) ⊗ {name_b} ({info_b['file'].name})",
        "preview_url": info_a["url"],
        "secondary_preview_url": info_b["url"],
        "frame_physics": pa,
        "secondary_physics": pb,
        "appearance_vs_essence_ko": appearance_vs_essence_ko,
        "background_vs_agent_ko": bg_vs_agent_ko,
        "ignorance_boundary_ko": ignorance_ko,
        "concept_sync": [sync_a, sync_b],
        "spoken_reflection_ko": spoken_ko,
    }


def main() -> None:
    payload: Dict[str, Any] = {}
    if "--stdin" in sys.argv:
        raw = sys.stdin.read().strip()
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    payload = parsed
            except Exception:
                pass
    out = run_dynamic_sensory_reclassification(
        intent=str(payload.get("intent") or ""),
        media_data_url=str(payload.get("media_data_url") or ""),
        media_filename=str(payload.get("media_filename") or ""),
    )
    sys.stdout.write(json.dumps(out, ensure_ascii=False))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
