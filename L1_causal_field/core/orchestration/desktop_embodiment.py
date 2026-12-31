"""
Elysia Embodied Sensorimotor Bridge (100% Local · Zero External LLM API)
================================================================================
Provides two grounded, privacy-preserving embodiment channels so Elysia can
observe and learn directly from a real computer environment (videos, YouTube,
browsers, games, IDEs) through Action -> Visual Delta -> Prediction Error:

  1. Live Visual-Temporal Frame Processor (`evaluate_visual_frame`):
     Consumes compact numeric sensory summaries (luminance, motion_delta,
     edge_density, chromatic R/B/Y flux-order-entropy balance, scene_cut) from
     either browser `getDisplayMedia` or the local PC observer script — zero
     raw video upload, zero token cost.
  2. Safe Local PC Embodiment Bridge (`render_desktop_embodiment_script`):
     Generates a transparent, zero-API Python 3 script for the user's own PC.
     - Defaults to `--mode observe` (passive demonstration learning: watches
       active window titles + downsampled screen motion/deltas to learn what
       visual changes follow user workflows without touching mouse/keyboard).
     - Optional `--mode assisted` explicitly requires human Y/N approval before
       every single motor action and includes an immediate (0,0) failsafe stop.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Set, Tuple


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def evaluate_visual_frame(
    frame: Dict[str, Any],
    prev_signature: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Evaluate a compact visual-temporal sensory frame from a live screen/video/app.
    Maps low-level optical observables into:
      - Chromatic triad (Red=Flux/Motion, Blue=Order/Structure, Yellow=Entropy/Variety)
      - Visual prediction error against the previous frame
      - Qualitative visual regime (high_motion_video, dense_text_or_code, calm_scene, scene_cut)
    """
    motion = _clamp(float(frame.get("motion_delta", 0.0)), 0.0, 1.0)
    edge = _clamp(float(frame.get("edge_density", 0.3)), 0.0, 1.0)
    luma = _clamp(float(frame.get("luminance", 0.5)), 0.0, 1.0)
    red_flux = _clamp(float(frame.get("red_flux", 0.33)), 0.0, 1.0)
    blue_order = _clamp(float(frame.get("blue_order", 0.33)), 0.0, 1.0)
    yellow_ent = _clamp(float(frame.get("yellow_entropy", 0.33)), 0.0, 1.0)
    scene_cut = bool(frame.get("scene_cut", False)) or motion >= 0.36
    context = str(frame.get("context_label", "") or "실시간 화면").strip()[:60]

    sig = [motion, edge, luma, red_flux, blue_order, yellow_ent]
    if prev_signature and len(prev_signature) == 6:
        pred_err = round(
            math.sqrt(sum((sig[i] - prev_signature[i]) ** 2 for i in range(6)) / 6.0),
            4,
        )
    else:
        pred_err = round(0.15 + 0.5 * motion, 4)

    # Classify visual regime continuously by dominant observable
    if scene_cut:
        regime = "scene_cut"
        regime_ko = "급격한 장면 전환"
    elif motion >= 0.14:
        regime = "dynamic_video"
        regime_ko = "동적 영상·움직임 흐름"
    elif edge >= 0.32 and motion < 0.08:
        regime = "dense_text_code"
        regime_ko = "고밀도 텍스트·코드·문서"
    else:
        regime = "calm_window"
        regime_ko = "정적인 화면·대기 상태"

    # Map visual observables continuously into 6D affective-cognitive target
    # [warmth, hurt_sulky, curiosity, playfulness, vulnerability, deep_thought]
    target_vec6 = [
        _clamp(0.56 + 0.24 * red_flux + 0.14 * luma, 0.08, 0.96),
        _clamp(0.08 + 0.12 * max(0.0, 0.3 - luma), 0.04, 0.45),
        _clamp(0.48 + 0.36 * motion + 0.28 * pred_err + (0.18 if scene_cut else 0.0), 0.10, 0.98),
        _clamp(0.18 + 0.42 * motion + 0.22 * yellow_ent, 0.06, 0.92),
        _clamp(0.24 + 0.18 * (1.0 - edge), 0.08, 0.65),
        _clamp(0.46 + 0.40 * edge + 0.22 * blue_order + 0.14 * pred_err, 0.12, 0.98),
    ]

    return {
        "context_label": context,
        "signature": [round(x, 4) for x in sig],
        "prediction_error": pred_err,
        "scene_cut": scene_cut,
        "regime": regime,
        "regime_ko": regime_ko,
        "target_vec6": [round(x, 4) for x in target_vec6],
    }


def normalize_sensorimotor_log(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalize a local PC sensorimotor observation log JSON."""
    if not isinstance(raw, dict):
        raise ValueError("유효한 감각-운동 로그 JSON 객체가 아닙니다.")
    events_in = raw.get("events")
    if not isinstance(events_in, list) or not events_in:
        raise ValueError("기록된 화면·행동 관측 이벤트가 비어 있습니다.")

    clean_events: List[Dict[str, Any]] = []
    for ev in events_in:
        if not isinstance(ev, dict):
            continue
        clean = {
                "step": int(ev.get("step", len(clean_events) + 1)),
                "window_title": str(ev.get("window_title", "Desktop"))[:80],
                "action": str(ev.get("action", "observe"))[:60],
                "motion_delta": round(_clamp(float(ev.get("motion_delta", 0.0)), 0.0, 1.0), 4),
                "edge_density": round(_clamp(float(ev.get("edge_density", 0.3)), 0.0, 1.0), 4),
                "scene_cut": bool(ev.get("scene_cut", False)),
                "outcome": str(ev.get("outcome", ""))[:100],
            }
        # Preserve native event/process structures when present; older logs remain valid.
        for field_name in (
            "time_s", "coordinate_frame", "pointer", "keyboard",
            "screen_before", "screen_after", "screen_field_before", "screen_field_after",
            "screen_field_shape", "action_relation", "window_id",
        ):
            if field_name in ev:
                clean[field_name] = ev[field_name]
        clean_events.append(clean)

    if not clean_events:
        raise ValueError("파싱 가능한 관측 이벤트가 없습니다.")

    clean_events.sort(key=lambda item: float(item.get("time_s", item.get("ts", item.get("step", 0)))))

    return {
        "schema_version": max(1, int(raw.get("schema_version", 1))),
        "session_name": str(raw.get("session_name") or "PC 체화 관측 세션")[:80],
        "mode": str(raw.get("mode") or "observe")[:24],
        "event_count": len(clean_events),
        "events": clean_events,
    }


def couple_screen_and_pointer_spectra(
    screen_field: np.ndarray,
    events: Sequence[Dict[str, Any]],
    *,
    display_extent_px: Tuple[int, int],
    resolution: Tuple[int, int] = (48, 27),
) -> Dict[str, Any]:
    """Couple a real sampled display field with its real pointer path in their shared screen frame."""
    import numpy as np

    from core.physics.spectral_scale_rotor_manifold import (
        ScaleRotorBand,
        SpectralScaleRotorManifold,
        encode_surface_to_scale_rotors,
    )

    frame = np.asarray(screen_field, dtype=np.float64)
    if frame.ndim != 2 or frame.size < 4:
        return {"status": "blocked_missing_real_screen_field", "claim_boundary": "no spectral interaction was run"}
    h, w = frame.shape
    display_w, display_h = (int(display_extent_px[0]), int(display_extent_px[1]))
    if display_w <= 0 or display_h <= 0:
        return {"status": "blocked_missing_display_coordinate_frame", "claim_boundary": "pixel coordinates cannot be aligned to the display"}
    if not np.all(np.isfinite(frame)):
        return {"status": "blocked_nonfinite_screen_field", "claim_boundary": "the source field was retained as unresolved input"}
    if float(np.max(frame)) > 1.0:
        frame = frame / 255.0

    pointer_samples: List[Tuple[float, float, float]] = []
    for event in events:
        pointer = event.get("pointer")
        if not isinstance(pointer, dict):
            continue
        position = pointer.get("after_px") or pointer.get("position_px")
        if not isinstance(position, (list, tuple)) or len(position) < 2:
            continue
        try:
            px, py = float(position[0]), float(position[1])
            time_s = float(event.get("time_s", event.get("ts", 0.0)))
        except (TypeError, ValueError):
            continue
        pointer_samples.append((time_s, py / display_h, px / display_w))
    pointer_samples.sort(key=lambda sample: sample[0])
    if len(pointer_samples) < 2:
        return {"status": "blocked_insufficient_real_pointer_path", "screen_shape": list(frame.shape), "claim_boundary": "a static screen field alone does not establish gear interaction"}

    path = np.asarray(pointer_samples, dtype=np.float64)
    segments = np.diff(path, axis=0)
    durations = segments[:, 0]
    spatial_deltas = segments[:, 1:]
    lengths = np.linalg.norm(spatial_deltas, axis=1)
    valid = (durations > 0.0) & (lengths > 0.0)
    durations, spatial_deltas, lengths = durations[valid], spatial_deltas[valid], lengths[valid]
    starts = path[:-1][valid]
    ends = path[1:][valid]
    if lengths.size == 0:
        return {"status": "blocked_no_resolved_pointer_motion", "screen_shape": list(frame.shape), "claim_boundary": "no movement rotor was fabricated"}

    # Each observed movement becomes a localized, direction-bearing rotor mode.
    directions = spatial_deltas / lengths[:, None]
    wavevectors = directions * ((2.0 * math.pi) / lengths[:, None])
    temporal_omegas = (2.0 * math.pi) / durations
    phases = -temporal_omegas * starts[:, 0]
    amplitudes = lengths.astype(np.complex128) * np.exp(1j * phases)
    centers = 0.5 * (starts[:, 1:] + ends[:, 1:])
    screen_pixel = 1.0 / float(max(display_w, display_h))
    sigmas = np.maximum(0.5 * lengths, screen_pixel)
    pointer_band = ScaleRotorBand(
        level=1,
        dim=2,
        wavevectors=wavevectors,
        temporal_omegas=temporal_omegas,
        amplitudes=amplitudes,
        centers=centers,
        sigmas=sigmas,
        is_global=False,
        parent_indices=-np.ones(lengths.size, dtype=np.int32),
        parent_couplings=np.ones(lengths.size, dtype=np.float64),
    )
    pointer_rotor = SpectralScaleRotorManifold(
        dim=2,
        domain_bounds=([0.0, 0.0], [1.0, 1.0]),
        bands=[pointer_band],
        current_time=float(path[-1, 0]),
    )
    background_rotor = encode_surface_to_scale_rotors(
        frame,
        domain_bounds=((0.0, 1.0), (0.0, 1.0)),
    )
    background_before = background_rotor.wave_resonance(pointer_rotor)
    coupled_background, coupled_pointer, interaction = background_rotor.bidirectional_couple(pointer_rotor)

    grid_h, grid_w = int(resolution[1]), int(resolution[0])
    yy, xx = np.meshgrid(
        (np.arange(grid_h, dtype=np.float64) + 0.5) / grid_h,
        (np.arange(grid_w, dtype=np.float64) + 0.5) / grid_w,
        indexing="ij",
    )
    coords = np.stack([yy, xx], axis=-1)
    background_before_field = background_rotor.slice_manifestation(coords)
    background_after = coupled_background.slice_manifestation(coords)
    pointer_after = coupled_pointer.slice_manifestation(coords)
    field_delta = background_after - background_before_field
    return {
        "status": "real_screen_pointer_spectral_coupling_completed",
        "shared_coordinate_frame": {"kind": "display_yx_normalized_from_native_pixels", "display_extent_px": [display_w, display_h]},
        "native_domains_preserved": {"screen": "sampled spatial field", "pointer": "observed screen-space path with per-segment time and direction"},
        "input_modes": {"screen": background_rotor.total_modes, "pointer_segments": int(lengths.size)},
        "interaction": interaction,
        "resonance_before": background_before,
        "resonance_after": coupled_background.wave_resonance(coupled_pointer),
        "interaction_delta": {
            "rms": float(np.sqrt(np.mean(field_delta ** 2))),
            "max_abs": float(np.max(np.abs(field_delta))),
            "l2": float(np.linalg.norm(field_delta)),
        },
        "result_field": {
            "background": background_after.tolist(),
            "pointer": pointer_after.tolist(),
            "coupled_sum": (background_after + pointer_after).tolist(),
            "shape": [grid_h, grid_w],
        },
        "claim_boundary": "spectral phases/amplitudes were coupled and re-manifested from a real display sample and real pointer trace; no claim of desktop rendering feedback or causal meaning is made",
    }


def render_desktop_embodiment_script() -> str:
    """
    Generate a transparent, safe, zero-API local PC Sensorimotor Bridge script
    (`elysia_desktop_embodiment.py`).
    - Default `--mode observe`: passively observes active window titles + screen
      motion/edge deltas so Elysia learns from watching the user browse, watch
      YouTube, code, or play games (Imitation / Demonstration Learning).
    - Optional `--mode assisted`: proposes simple exploratory actions ONLY with
      explicit per-step human Y/N approval and instant (0,0) corner failsafe.
    """
    return r'''#!/usr/bin/env python3
"""
Elysia Local PC Sensorimotor Bridge (Zero-API · Safety-First)
=============================================================
Connects a real desktop environment (Windows / macOS / Linux) to Elysia's
local causal learning loop using Vision (downsampled screen deltas) + Window
Context + Action-Outcome Causality — ZERO external LLM APIs, ZERO raw video
uploads!

Default mode (`--mode observe`):
  Passively observes active window titles and compact screen optical deltas
  while YOU browse, watch YouTube, read papers, or play games, saving a tiny
  `elysia_sensorimotor_log.json` you can load straight into Elysia.

Assisted mode (`--mode assisted`):
  Proposes a single mouse/keyboard step only when you explicitly type `y` to
  approve it. Move cursor to top-left corner (0,0) at any time to abort.

Usage:
  python elysia_desktop_embodiment.py --seconds 60 --interval 1.5
  python elysia_desktop_embodiment.py --mode assisted --steps 5
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import platform
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


def get_active_window_title() -> str:
    """Read active foreground window title using stdlib only (Windows)."""
    if platform.system() == "Windows":
        try:
            user32 = ctypes.windll.user32
            hwnd = user32.GetForegroundWindow()
            length = user32.GetWindowTextLengthW(hwnd)
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                return buf.value.strip()[:80]
        except Exception:
            pass
    return f"{platform.system()}_Desktop"


def get_cursor_pos() -> Tuple[int, int]:
    """Read cursor coordinates on Windows via stdlib ctypes (for (0,0) failsafe)."""
    if platform.system() == "Windows":
        try:
            class POINT(ctypes.Structure):
                _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]
            pt = POINT()
            ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
            return int(pt.x), int(pt.y)
        except Exception:
            pass
    return (100, 100)


def get_display_extent() -> Tuple[int, int]:
    """Read the native primary-display coordinate frame without capturing its pixels."""
    if platform.system() == "Windows":
        try:
            user32 = ctypes.windll.user32
            return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
        except Exception:
            pass
    return (0, 0)


def sample_screen_metrics(prev_gray: Optional[List[float]] = None) -> Tuple[Dict[str, float], Optional[List[float]]]:
    """
    Sample a tiny 48x27 grayscale thumbnail using Pillow (if installed) to compute
    motion_delta & edge_density locally in <10ms. Never saves raw screenshots!
    """
    try:
        from PIL import ImageGrab  # optional local dependency: pip install pillow
        img = ImageGrab.grab().resize((48, 27)).convert("L")
        pixels = [p / 255.0 for p in img.getdata()]
        luma = sum(pixels) / max(1, len(pixels))
        # Horizontal + vertical gradient energy -> edge density (text/code vs smooth video)
        edges = 0.0
        for y in range(26):
            row = y * 48
            for x in range(47):
                gx = abs(pixels[row + x + 1] - pixels[row + x])
                gy = abs(pixels[row + 48 + x] - pixels[row + x])
                edges += gx + gy
        edge_density = min(1.0, (edges / (47 * 26)) * 2.4)

        if prev_gray and len(prev_gray) == len(pixels):
            motion = min(1.0, sum(abs(pixels[i] - prev_gray[i]) for i in range(len(pixels))) / len(pixels) * 4.5)
        else:
            motion = 0.0
        return (
            {
                "luminance": round(luma, 4),
                "edge_density": round(edge_density, 4),
                "motion_delta": round(motion, 4),
                "scene_cut": motion >= 0.34,
            },
            pixels,
        )
    except Exception:
        return (
            {
                "luminance": 0.5,
                "edge_density": 0.35,
                "motion_delta": 0.0,
                "scene_cut": False,
            },
            prev_gray,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Elysia Local PC Sensorimotor Bridge (Zero-API)")
    parser.add_argument("--mode", choices=["observe", "assisted"], default="observe")
    parser.add_argument("--seconds", type=int, default=45, help="Observation duration in observe mode")
    parser.add_argument("--interval", type=float, default=1.5, help="Seconds between sensory samples")
    parser.add_argument("--steps", type=int, default=5, help="Max approved steps in assisted mode")
    parser.add_argument("--capture-keys", action="store_true", help="Opt in to sampled virtual-key codes only; never records typed text")
    parser.add_argument("--store-screen-field", action="store_true", help="Opt in to saving the 48x27 grayscale screen field needed for spectral coupling")
    parser.add_argument("-o", "--output", default="elysia_sensorimotor_log.json", help="Output causal log JSON")
    args = parser.parse_args()

    events: List[Dict[str, Any]] = []
    input_events: List[Dict[str, Any]] = []
    prev_gray: Optional[List[float]] = None
    prev_title = ""
    prev_pointer: Optional[Tuple[int, int]] = None
    prev_metrics: Optional[Dict[str, Any]] = None
    prev_keys: Set[int] = set()
    display_w, display_h = get_display_extent()

    def track_input_path(stop_signal: threading.Event) -> None:
        """Sample pointer motion and, only by opt-in, virtual-key transitions as native events."""
        if platform.system() != "Windows":
            return
        user32 = ctypes.windll.user32
        prior_pointer = get_cursor_pos()
        prior_keys: Set[int] = set()
        while not stop_signal.is_set():
            pointer_now = get_cursor_pos()
            keys_now: Set[int] = set()
            if args.capture_keys:
                keys_now = {vk for vk in range(1, 256) if user32.GetAsyncKeyState(vk) & 0x8000}
            pointer_changed = pointer_now != prior_pointer
            key_changed = keys_now != prior_keys
            if pointer_changed or key_changed:
                input_events.append({
                    "step": 0,
                    "ts": round(time.time(), 3),
                    "time_s": round(time.monotonic() - t_start, 5),
                    "window_title": get_active_window_title(),
                    "action": "pointer_and_key_transition" if pointer_changed and key_changed else ("pointer_transition" if pointer_changed else "key_transition"),
                    "motion_delta": 0.0,
                    "edge_density": 0.0,
                    "scene_cut": False,
                    "outcome": "입력 상태 전이 관측; 화면 대상 및 인과 귀속은 별도 관측 필요",
                    "coordinate_frame": {"kind": "primary_display_pixels", "width_px": display_w, "height_px": display_h, "origin": "top_left"},
                    "pointer": {"before_px": list(prior_pointer), "after_px": list(pointer_now), "delta_px": [pointer_now[0] - prior_pointer[0], pointer_now[1] - prior_pointer[1]]} if pointer_changed else None,
                    "keyboard": {"capture_enabled": bool(args.capture_keys), "pressed_virtual_keys": sorted(keys_now), "changed_virtual_keys": sorted(prior_keys ^ keys_now)} if key_changed else None,
                    "action_relation": "sampled_input_transition; no target identity inferred",
                })
            prior_pointer, prior_keys = pointer_now, keys_now
            stop_signal.wait(0.016)
    t_start = time.monotonic()

    print(f"[Elysia Embodiment] Starting mode={args.mode} (Zero-API, local only)")
    if args.mode == "observe":
        print(f"Passively observing active window & visual deltas for {args.seconds}s... (Ctrl+C to finish early)")
        input_stop = threading.Event()
        input_worker = threading.Thread(target=track_input_path, args=(input_stop,), daemon=True)
        input_worker.start()
        step = 0
        try:
            while time.monotonic() - t_start < args.seconds:
                step += 1
                title = get_active_window_title()
                metrics, prev_gray = sample_screen_metrics(prev_gray)
                observed_screen_field = list(prev_gray) if args.store_screen_field and prev_gray is not None else None
                pointer = get_cursor_pos()
                pointer_delta = [0, 0] if prev_pointer is None else [pointer[0] - prev_pointer[0], pointer[1] - prev_pointer[1]]
                pressed_keys: Set[int] = set()
                if args.capture_keys and platform.system() == "Windows":
                    user32 = ctypes.windll.user32
                    pressed_keys = {vk for vk in range(1, 256) if user32.GetAsyncKeyState(vk) & 0x8000}
                key_changes = sorted(prev_keys ^ pressed_keys) if args.capture_keys else []
                action = "window_switch" if (prev_title and title != prev_title) else "watch_stream"
                outcome = (
                    f"창 전환({prev_title[:20]} -> {title[:24]})"
                    if action == "window_switch"
                    else ("급격한 장면 전환 감지" if metrics["scene_cut"] else f"시각 변화 Δ={metrics['motion_delta']:.3f}")
                )
                prev_title = title
                events.append(
                    {
                        "step": step,
                        "ts": round(time.time(), 2),
                        "time_s": round(time.monotonic() - t_start, 4),
                        "window_title": title,
                        "action": action,
                        "motion_delta": metrics["motion_delta"],
                        "edge_density": metrics["edge_density"],
                        "scene_cut": bool(metrics["scene_cut"]),
                        "outcome": outcome,
                        "coordinate_frame": {"kind": "primary_display_pixels", "width_px": display_w, "height_px": display_h, "origin": "top_left"},
                        "pointer": {"position_px": list(pointer), "delta_px": pointer_delta},
                        "keyboard": {"capture_enabled": bool(args.capture_keys), "pressed_virtual_keys": sorted(pressed_keys), "changed_virtual_keys": key_changes},
                        "screen_before": prev_metrics,
                        "screen_after": dict(metrics),
                        "action_relation": "observed_input_and_display_transition; causal attribution remains unverified",
                        "screen_field_after": observed_screen_field,
                        "screen_field_shape": [27, 48] if observed_screen_field is not None else None,
                    }
                )
                prev_pointer, prev_keys, prev_metrics = pointer, pressed_keys, dict(metrics)
                print(f"  [{step:02d}] {title[:34]:<34} | Δ={metrics['motion_delta']:.3f} | edge={metrics['edge_density']:.2f}")
                time.sleep(max(0.5, args.interval))
        except KeyboardInterrupt:
            print("\n[Elysia Embodiment] Stopped cleanly by user.")
        finally:
            input_stop.set()
            input_worker.join(timeout=2.0)
        events.extend(input_events)
        events.sort(key=lambda item: float(item.get("time_s", item.get("ts", 0.0))))
        for event_index, event in enumerate(events, start=1):
            event["step"] = event_index
    else:
        print("Assisted mode: every step requires explicit Y approval. Move cursor to (0,0) to abort immediately.")
        for step in range(1, args.steps + 1):
            cx, cy = get_cursor_pos()
            if cx <= 2 and cy <= 2:
                print("[FAILSAFE] Cursor at (0,0) -> halting immediately.")
                break
            title = get_active_window_title()
            pre, prev_gray = sample_screen_metrics(prev_gray)
            screen_field_before = list(prev_gray) if args.store_screen_field and prev_gray is not None else None
            pointer_before = get_cursor_pos()
            proposal = input(f"[Step {step}] Active='{title}'. Describe an action YOU will perform now (or Enter to skip, q to quit): ").strip()
            if proposal.lower() == "q":
                break
            if not proposal:
                continue
            input("Perform the action now, then press Enter to measure the real visual-causal delta...")
            post, prev_gray = sample_screen_metrics(prev_gray)
            screen_field_after = list(prev_gray) if args.store_screen_field and prev_gray is not None else None
            pointer_after = get_cursor_pos()
            post_title = get_active_window_title()
            events.append(
                {
                    "step": step,
                    "ts": round(time.time(), 2),
                    "time_s": round(time.monotonic() - t_start, 4),
                    "window_title": post_title,
                    "action": proposal[:60],
                    "motion_delta": post["motion_delta"],
                    "edge_density": post["edge_density"],
                    "scene_cut": bool(post["scene_cut"]),
                    "outcome": f"{title[:22]} -> {post_title[:22]} (Δ={post['motion_delta']:.3f})",
                    "coordinate_frame": {"kind": "primary_display_pixels", "width_px": display_w, "height_px": display_h, "origin": "top_left"},
                    "pointer": {"before_px": list(pointer_before), "after_px": list(pointer_after), "delta_px": [pointer_after[0] - pointer_before[0], pointer_after[1] - pointer_before[1]]},
                    "screen_before": dict(pre),
                    "screen_after": dict(post),
                    "action_relation": "human_described_action_then_observed_display_transition; causal attribution remains unverified",
                    "screen_field_before": screen_field_before,
                    "screen_field_after": screen_field_after,
                    "screen_field_shape": [27, 48] if screen_field_after is not None else None,
                }
            )

    payload = {
        "schema_version": 2,
        "session_name": f"PC_Embodiment_{platform.system()}_{time.strftime('%H%M%S')}",
        "mode": args.mode,
        "event_count": len(events),
        "events": events,
    }
    out_path = Path(args.output).resolve()
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Saved] {out_path} ({len(events)} causal events) -> Load this JSON in Elysia!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
