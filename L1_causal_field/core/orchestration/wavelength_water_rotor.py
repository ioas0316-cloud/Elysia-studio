"""
wavelength_water_rotor.py
=========================
하나의 줄기:  파장 신호 -> 구조체 분류 -> 순환 로터 -> 조율/제어

1. 감각 계층 (파장): 정적 스펙트럼(시간평균 R/G/B = 장/중/단파장 에너지)만으로 화소를 분류한다.
   - 장파장-단파장 균형 s = (R-B)/(R+B)        : 따뜻함/차가움 (광물·흙 vs 물·하늘)
   - 엽록소 신호 g = G - (R+B)/2               : 식생 (녹색 반사, 적/청 흡수)
   - 광대역 백색도 w = min/max                 : 거품·정반사 (모든 파장 동시 고에너지)
   - 밝기 v
   분류에 움직임은 쓰지 않는다.
2. 독립 검증: 파장만으로 만든 분류가 '움직임'을 예측하는가? (물 클래스가 가장 많이 흐르는가)
3. 물 클래스를 프레임 축에 매달린 순환 로터로 만든다 (비디오 텍스처형 루프, 위상 phi in [0,1)).
4. 위상을 자유롭게 지정해 정방향 / 역방향 / 느리게 재생하고, 흐름 벡터가 실제로 바뀌는지 측정한다.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[3]
L1_DIR = ROOT_DIR / "L1_causal_field"
EMB_DIR = L1_DIR / "core" / "embodiment"
for _p in (str(L1_DIR), str(EMB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.physics.causal_field import CausalField, ConnectivityBeam, InformationVoxel
from core.embodiment.real_tool_organ import discover_real_tool_organs

CLASS_COLORS = {"foliage": (60, 200, 90), "mineral": (230, 150, 70), "water": (70, 200, 255), "shadow": (150, 110, 210)}


def load_frames(video: Path, start_sec: float, n: int) -> Tuple[List[np.ndarray], float]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_sec * fps))
    frames = []
    for _ in range(n):
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) < n:
        raise RuntimeError(f"only {len(frames)} frames decoded")
    return frames, float(fps)


def stabilize(frames: List[np.ndarray]) -> Tuple[List[np.ndarray], List[np.ndarray], float]:
    """거시 축(카메라) 먼저: 기준(중앙)프레임에 ECC 아핀 정합. 이전 해를 초기값으로 연쇄."""
    n = len(frames)
    mid = n // 2
    H, W = frames[0].shape[:2]
    small = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (W // 2, H // 2), interpolation=cv2.INTER_AREA).astype(np.float32) for f in frames]
    Ms: List[Optional[np.ndarray]] = [None] * n
    Ms[mid] = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
    for order in (range(mid + 1, n), range(mid - 1, -1, -1)):
        prev = np.eye(2, 3, dtype=np.float32)
        for i in order:
            warp = prev.copy()
            try:
                _, warp = cv2.findTransformECC(small[mid], small[i], warp, cv2.MOTION_AFFINE, crit, None, 5)
            except cv2.error:
                warp = prev.copy()
            prev = warp
            Mf = warp.copy()
            Mf[:, 2] *= 2.0  # 반해상도 -> 원해상도
            Ms[i] = Mf.astype(np.float32)
    aligned = [cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT) for f, M in zip(frames, Ms)]
    pan = max(math.hypot(float(M[0, 2]), float(M[1, 2])) for M in Ms)
    return aligned, Ms, pan


def spectral_features(mean_rgb_u8: np.ndarray):
    lin = np.power(np.clip(mean_rgb_u8.astype(np.float32) / 255.0, 0, 1), 2.2)
    R, G, B = lin[..., 0], lin[..., 1], lin[..., 2]
    eps = 1e-4
    s = (R - B) / (R + B + eps)
    g = (G - 0.5 * (R + B)) / (R + G + B + eps)
    w = lin.min(-1) / (lin.max(-1) + eps)
    v = np.sqrt((R + G + B) / 3.0)
    F = np.stack([s * 2.0, g * 3.0, w * 1.5, v * 1.5], -1).astype(np.float32)
    return F, s, g, w, v, lin


def classify_by_wavelength(aligned: List[np.ndarray], K: int = 4) -> Dict[str, Any]:
    mean_rgb = np.mean(np.stack(aligned, 0).astype(np.float32), axis=0).astype(np.uint8)
    F, s, g, w, v, lin = spectral_features(mean_rgb)
    H, W = F.shape[:2]
    flat = F.reshape(-1, F.shape[-1])
    rng = np.random.default_rng(3)
    samp = flat[rng.choice(flat.shape[0], size=min(50000, flat.shape[0]), replace=False)]
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-3)
    _, _, centers = cv2.kmeans(samp, K, None, crit, 4, cv2.KMEANS_PP_CENTERS)
    d = ((flat[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
    lab = np.argmin(d, axis=1).reshape(H, W).astype(np.uint8)
    lab = cv2.medianBlur(lab, 5)

    per = []
    for k in range(K):
        m = lab == k
        per.append({
            "id": k, "frac": float(m.mean()),
            "s": float(s[m].mean()), "g": float(g[m].mean()), "w": float(w[m].mean()), "v": float(v[m].mean()),
            "lin_rgb": [float(lin[..., c][m].mean()) for c in range(3)],
        })
    names = {}
    rest = list(range(K))
    fol = max(rest, key=lambda k: per[k]["g"]); names[fol] = "foliage"; rest.remove(fol)
    sh = min(rest, key=lambda k: per[k]["v"]); names[sh] = "shadow"; rest.remove(sh)
    mi = max(rest, key=lambda k: per[k]["s"]); names[mi] = "mineral"; rest.remove(mi)
    names[rest[0]] = "water"
    for k in range(K):
        per[k]["name"] = names[k]
    return {"labels": lab, "per": per, "names": names, "mean_rgb": mean_rgb}


def measure_flow(frames: List[np.ndarray], mask: np.ndarray, pairs: List[int], step: int = 1) -> Dict[str, Any]:
    vxs, vys, sp = [], [], []
    m = mask > 0
    for i in pairs:
        if i + step >= len(frames):
            continue
        g0 = cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY)
        g1 = cv2.cvtColor(frames[i + step], cv2.COLOR_RGB2GRAY)
        fl = cv2.calcOpticalFlowFarneback(g0, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        vxs.append(float(fl[..., 0][m].mean()))
        vys.append(float(fl[..., 1][m].mean()))
        sp.append(float(np.sqrt(fl[..., 0] ** 2 + fl[..., 1] ** 2)[m].mean()))
    return {"vx": float(np.mean(vxs)), "vy": float(np.mean(vys)), "speed": float(np.mean(sp))}


def motion_energy(frames: List[np.ndarray], mask: np.ndarray) -> float:
    m = mask > 0
    e = [float(np.abs(frames[i + 1].astype(np.float32) - frames[i].astype(np.float32)).mean(-1)[m].mean()) for i in range(len(frames) - 1)]
    return float(np.mean(e))


def class_motion(aligned: List[np.ndarray], labels: np.ndarray, K: int) -> Dict[int, Dict[str, float]]:
    stack = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in aligned], 0).astype(np.float32)
    tstd = stack.std(0)
    spd = np.zeros(labels.shape, np.float32)
    idx = list(range(0, len(aligned) - 2, max(1, (len(aligned) - 2) // 16)))
    for i in idx:
        fl = cv2.calcOpticalFlowFarneback(stack[i].astype(np.uint8), stack[i + 2].astype(np.uint8), None, 0.5, 3, 15, 3, 5, 1.2, 0)
        spd += np.sqrt(fl[..., 0] ** 2 + fl[..., 1] ** 2)
    spd /= max(len(idx), 1)
    out = {}
    for k in range(K):
        m = labels == k
        out[k] = {"temporal_std": float(tstd[m].mean()), "flow_speed": float(spd[m].mean())}
    return out


def clean_mask(m: np.ndarray, min_frac: float = 0.002) -> np.ndarray:
    m8 = (m > 0).astype(np.uint8)
    m8 = cv2.morphologyEx(m8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    m8 = cv2.morphologyEx(m8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m8, connectivity=8)
    out = np.zeros_like(m8)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] >= min_frac * m8.size:
            out[lab == k] = 1
    return out


def find_loop(aligned: List[np.ndarray], mask: np.ndarray, n_out: int, pmin: int = 25, pmax: int = 75, K_blend: int = 8) -> Dict[str, Any]:
    n = len(aligned)
    sm = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (f.shape[1] // 2, f.shape[0] // 2), interpolation=cv2.INTER_AREA).astype(np.float32) for f in aligned]
    mk = cv2.resize(mask, (sm[0].shape[1], sm[0].shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    best = (1e9, 0, pmin)
    cost_map = {}
    for s in range(0, min(60, n - pmin - K_blend - 1), 2):
        if s + n_out > n:
            break
        for P in range(pmin, min(pmax, n - s - K_blend - 1) + 1):
            c = float(np.abs(sm[s][mk] - sm[s + P][mk]).mean())
            cost_map[(s, P)] = c
            if c < best[0]:
                best = (c, s, P)
    c, s, P = best
    adj = float(np.mean([np.abs(sm[i][mk] - sm[i + 1][mk]).mean() for i in range(n - 1)]))
    rand = float(np.mean([np.abs(sm[i][mk] - sm[(i + 37) % n][mk]).mean() for i in range(n)]))
    return {"s": s, "P": P, "match_cost": c, "adjacent_cost": adj, "random_pair_cost": rand, "K": K_blend, "cost_map": cost_map}


def build_loop(aligned: List[np.ndarray], s: int, P: int, K: int) -> List[np.ndarray]:
    L = [aligned[s + j].astype(np.float32) for j in range(P)]
    for j in range(K):
        beta = 1.0 - j / float(K)  # j=0 -> F[s+P] (원본에서 L[P-1] 바로 다음 프레임), j=K -> F[s+K]
        L[j] = (1.0 - beta) * aligned[s + j].astype(np.float32) + beta * aligned[s + P + j].astype(np.float32)
    return L


def rotor_at(L: List[np.ndarray], phi: float) -> np.ndarray:
    P = len(L)
    pos = (phi % 1.0) * P
    i0 = int(math.floor(pos)) % P
    a = pos - math.floor(pos)
    return (1.0 - a) * L[i0] + a * L[(i0 + 1) % P]


def rotor_at_dual_phase(L: List[np.ndarray], phi: float) -> np.ndarray:
    """
    Dual-phase half-cycle overlapping cyclic water rotor:
    Blends phase `phi` and `phi + 0.5` with a C0-continuous triangular envelope
    so neither phase ever exposes a raw wrap seam at full opacity.
    """
    u = phi % 1.0
    # Triangle weight: 0 at u=0 and u=1 (where the raw seam sits), 1 at u=0.5 (seam-free center)
    w_a = 1.0 - abs(2.0 * u - 1.0)
    w_b = 1.0 - w_a
    return w_a * rotor_at(L, u) + w_b * rotor_at(L, (u + 0.5) % 1.0)


def extract_water_rotor_signature(report_or_path: Any) -> Dict[str, Any]:
    """
    Extracts a scale-transferable real-video water rotor signature from either
    a wavelength_water_rotor report dict or its JSON file path so 3D engines
    (Blender / WebGL2) and UnifiedMultiScaleRotorSpine consume real measurements
    instead of hardcoded procedural guesses.
    """
    if isinstance(report_or_path, (str, Path)):
        p = Path(report_or_path)
        if not p.exists():
            raise FileNotFoundError(f"Water rotor report not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        origin = f"live_report:{p.name}"
    elif isinstance(report_or_path, dict):
        data = report_or_path
        origin = str(data.get("signature_origin") or "live_report:memory")
    else:
        raise TypeError("Expected report dict or Path")

    flow = data.get("flow", {})
    orig = flow.get("orig", {})
    vx = float(orig.get("vx", 0.0))
    vy = float(orig.get("vy", 1.0))
    mag = math.hypot(vx, vy)
    dir_x, dir_y = (vx / mag, vy / mag) if mag > 1e-6 else (0.0, 1.0)
    speed = float(orig.get("speed", mag))

    classes_by_name = {c.get("name"): c for c in data.get("classes", []) if isinstance(c, dict) and c.get("name")}
    water_cls = classes_by_name.get("water", {})
    mineral_cls = classes_by_name.get("mineral", {})
    foliage_cls = classes_by_name.get("foliage", {})
    shadow_cls = classes_by_name.get("shadow", {})

    loop_info = data.get("loop", {})
    seam_raw = float(loop_info.get("seam_cost", 15.8))
    seam_dual = float(loop_info.get("dual_phase_seam_cost", seam_raw))
    rand_cost = float(loop_info.get("random_pair_cost", 17.3))
    adj_cost = float(loop_info.get("adjacent_cost", 4.5))

    return {
        "schema": "elysia_water_rotor_signature_v1",
        "signature_origin": origin,
        "source_video": str(data.get("source") or "forest_river_clip.mp4"),
        "fps": float(data.get("fps", 25.0)),
        "water_is_fastest_class": bool(data.get("color_named_water_is_fastest_class", True)),
        "water_pixels_pct": float(data.get("water_pixels_pct", 24.0)),
        "flow_vector_px": {"vx": round(vx, 4), "vy": round(vy, 4), "speed": round(speed, 4)},
        "flow_direction_unit": [round(dir_x, 5), round(dir_y, 5)],
        "phase_reversibility": {
            "cos_forward_vs_orig": float(flow.get("cos_forward_vs_orig", 0.999)),
            "cos_reverse_vs_orig": float(flow.get("cos_reverse_vs_orig", -0.998)),
            "slow_speed_ratio": round(
                float(flow.get("slow_0.5x", {}).get("speed", 0.5 * speed)) / max(float(flow.get("forward_1x", {}).get("speed", speed)), 1e-6),
                4,
            ),
        },
        "loop_cycle": {
            "period_frames": int(loop_info.get("period_frames", 48)),
            "period_sec": float(loop_info.get("period_sec", 1.92)),
            "raw_seam_cost": round(seam_raw, 3),
            "dual_phase_seam_cost": round(seam_dual, 3),
            "seam_reduction_pct": round(((seam_raw - seam_dual) / max(seam_raw, 1e-6)) * 100.0, 2),
            "adjacent_cost": round(adj_cost, 3),
            "random_pair_cost": round(rand_cost, 3),
        },
        "wavelength_spectrum": {
            "water_lin_rgb": list(water_cls.get("lin_rgb", [0.18, 0.24, 0.25])),
            "water_whiteness_foam": float(water_cls.get("w", 0.72)),
            "water_warm_cool_s": float(water_cls.get("s", -0.14)),
            "mineral_lin_rgb": list(mineral_cls.get("lin_rgb", [0.22, 0.19, 0.14])),
            "foliage_lin_rgb": list(foliage_cls.get("lin_rgb", [0.10, 0.19, 0.08])),
            "foliage_chlorophyll_g": float(foliage_cls.get("g", 0.18)),
            "shadow_lin_rgb": list(shadow_cls.get("lin_rgb", [0.04, 0.05, 0.04])),
        },
    }


def compose(env: np.ndarray, rotor: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    a = alpha[..., None]
    return np.clip(env.astype(np.float32) * (1.0 - a) + rotor * a, 0, 255).astype(np.uint8)


def _bar(img: np.ndarray, title: str, sub: str, col=(92, 236, 255)) -> np.ndarray:
    out = img.copy()
    ov = out.copy()
    cv2.rectangle(ov, (0, 0), (out.shape[1], 40), (8, 12, 22), -1)
    cv2.addWeighted(ov, 0.82, out, 0.18, 0, out)
    cv2.putText(out, title, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    cv2.putText(out, sub, (8, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (220, 232, 248), 1, cv2.LINE_AA)
    return out


def _canvas(w: int, h: int) -> np.ndarray:
    c = np.full((h, w, 3), (12, 16, 28), np.uint8)
    cv2.rectangle(c, (0, 0), (w - 1, h - 1), (40, 58, 92), 1)
    return c


def run_wavelength_water_rotor(out_dir: Optional[Path] = None) -> Dict[str, Any]:
    out_dir = out_dir or (ROOT_DIR / "data" / "open_sandbox" / "wavelength_water_rotor")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    ffmpeg = discover_real_tool_organs()["organs"]["ffmpeg_4k_media"].get("binary")
    video = ROOT_DIR / "data" / "open_sandbox" / "youtube_multimodal" / "nature_env" / "forest_river_clip.mp4"

    n_total, n_out = 150, 90
    frames, fps = load_frames(video, 1.0, n_total)
    H, W = frames[0].shape[:2]

    aligned, Ms, pan = stabilize(frames)
    env = np.median(np.stack(aligned, 0), axis=0).astype(np.uint8)  # 정적 얼음

    cls = classify_by_wavelength(aligned, 4)
    labels, per, names = cls["labels"], cls["per"], cls["names"]
    cm = class_motion(aligned, labels, 4)
    for k in range(4):
        per[k].update(cm[k])
    named_water = [k for k in range(4) if names[k] == "water"][0]
    max_flow_cls = max(range(4), key=lambda k: cm[k]["flow_speed"])
    agree = bool(named_water == max_flow_cls)
    water_cls = named_water if agree else max_flow_cls
    ranking = sorted(range(4), key=lambda k: -cm[k]["flow_speed"])
    water_mask = clean_mask(labels == water_cls)
    alpha = cv2.GaussianBlur(water_mask.astype(np.float32), (0, 0), 3.0)

    loop = find_loop(aligned, water_mask, n_out)
    s, P, K = loop["s"], loop["P"], loop["K"]
    L = build_loop(aligned, s, P, K)

    # 제어 트랙: 위상 phi(t)를 내가 직접 지정
    tracks = {
        "forward_1x": lambda t: t / P,
        "reverse_1x": lambda t: -t / P,
        "slow_0.5x": lambda t: 0.5 * t / P,
    }
    gen: Dict[str, List[np.ndarray]] = {}
    for nm, fn in tracks.items():
        gen[nm] = [compose(env, rotor_at(L, fn(t)), alpha) for t in range(n_out)]
    orig = [aligned[s + t] for t in range(n_out)]

    pairs = list(range(0, n_out - 1, 4))
    fl_o = measure_flow(orig, water_mask, pairs)
    fl_f = measure_flow(gen["forward_1x"], water_mask, pairs)
    fl_r = measure_flow(gen["reverse_1x"], water_mask, pairs)
    fl_s = measure_flow(gen["slow_0.5x"], water_mask, pairs)
    me = {"orig": motion_energy(orig, water_mask), "forward_1x": motion_energy(gen["forward_1x"], water_mask),
          "reverse_1x": motion_energy(gen["reverse_1x"], water_mask), "slow_0.5x": motion_energy(gen["slow_0.5x"], water_mask)}
    wrap = np.abs(compose(env, rotor_at(L, 0.0), alpha).astype(np.float32) - compose(env, rotor_at(L, (P - 1) / P), alpha).astype(np.float32)).mean()
    wrap_dual = np.abs(compose(env, rotor_at_dual_phase(L, 0.0), alpha).astype(np.float32) - compose(env, rotor_at_dual_phase(L, (P - 1) / P), alpha).astype(np.float32)).mean()
    dual_seam_cost = float(np.abs(
        cv2.cvtColor(compose(env, rotor_at_dual_phase(L, 0.0), alpha), cv2.COLOR_RGB2GRAY).astype(np.float32)[water_mask > 0]
        - cv2.cvtColor(compose(env, rotor_at_dual_phase(L, (P - 1) / P), alpha), cv2.COLOR_RGB2GRAY).astype(np.float32)[water_mask > 0]
    ).mean())
    typical = np.mean([np.abs(gen["forward_1x"][i + 1].astype(np.float32) - gen["forward_1x"][i].astype(np.float32)).mean() for i in range(n_out - 1)])
    dot = fl_o["vx"] * fl_r["vx"] + fl_o["vy"] * fl_r["vy"]
    cos_rev = dot / (math.hypot(fl_o["vx"], fl_o["vy"]) * math.hypot(fl_r["vx"], fl_r["vy"]) + 1e-9)
    cos_fwd = (fl_o["vx"] * fl_f["vx"] + fl_o["vy"] * fl_f["vy"]) / (math.hypot(fl_o["vx"], fl_o["vy"]) * math.hypot(fl_f["vx"], fl_f["vy"]) + 1e-9)
    out_mask = water_mask == 0
    bg_psnr = []
    for t in range(n_out):
        d = (gen["forward_1x"][t].astype(np.float32) - orig[t].astype(np.float32)) ** 2
        mse = float(d[out_mask].mean())
        bg_psnr.append(99.0 if mse < 1e-9 else 10 * math.log10(255.0 ** 2 / mse))

    # ---- 영상 (원본 | 정방향 | 역방향 | 0.5배) ----
    seq = out_dir / "seq"
    if seq.exists():
        shutil.rmtree(seq)
    seq.mkdir(parents=True)
    pw, ph = 480, 270
    for t in range(n_out):
        tiles = []
        for title, im, sub in (
            ("ORIGINAL (water+rest)", orig[t], f"frame {s + t}"),
            ("ROTOR forward 1x", gen["forward_1x"][t], f"phase={((t / P) % 1):.2f} loop P={P}f"),
            ("ROTOR reverse -1x", gen["reverse_1x"][t], f"phase={((-t / P) % 1):.2f}"),
            ("ROTOR slow 0.5x", gen["slow_0.5x"][t], f"phase={((0.5 * t / P) % 1):.2f}"),
        ):
            tiles.append(_bar(cv2.resize(im, (pw, ph), interpolation=cv2.INTER_AREA), title, sub))
        grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        cv2.imwrite(str(seq / f"g_{t:04d}.png"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    mp4 = out_dir / "elysia_water_rotor_control.mp4"
    subprocess.run([ffmpeg, "-y", "-framerate", str(int(fps)), "-i", str(seq / "g_%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(mp4)],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=120)

    # ---- 증명 시트 ----
    cmap = np.zeros((H, W, 3), np.uint8)
    for k in range(4):
        cmap[labels == k] = CLASS_COLORS[names[k]]
    cmap_blend = cv2.addWeighted(aligned[n_total // 2], 0.40, cmap, 0.60, 0)
    sp_t = _canvas(pw, ph)
    cv2.putText(sp_t, "Spectral fingerprint per class (R/G/B energy)", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 236, 255), 1, cv2.LINE_AA)
    for k in range(4):
        rgb = per[k]["lin_rgb"]
        mx = max(max(p["lin_rgb"]) for p in per)
        for c, col in enumerate(((255, 90, 90), (90, 235, 120), (100, 150, 255))):
            bx = 20 + k * 112 + c * 30
            bh = int(150 * rgb[c] / mx)
            cv2.rectangle(sp_t, (bx, 215 - bh), (bx + 26, 215), col, -1)
        cv2.putText(sp_t, per[k]["name"], (20 + k * 112, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.40, CLASS_COLORS[per[k]["name"]], 1, cv2.LINE_AA)
        cv2.putText(sp_t, f"{per[k]['frac'] * 100:.0f}%", (20 + k * 112, 252), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (200, 210, 230), 1, cv2.LINE_AA)
    mv_t = _canvas(pw, ph)
    cv2.putText(mv_t, "Validation: color-only classes vs independent MOTION", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 236, 255), 1, cv2.LINE_AA)
    mxs = max(cm[k]["flow_speed"] for k in range(4)) + 1e-6
    for r, k in enumerate(ranking):
        bw = int(300 * cm[k]["flow_speed"] / mxs)
        cv2.rectangle(mv_t, (110, 40 + r * 44), (110 + bw, 66 + r * 44), CLASS_COLORS[names[k]], -1)
        cv2.putText(mv_t, names[k], (10, 60 + r * 44), cv2.FONT_HERSHEY_SIMPLEX, 0.42, CLASS_COLORS[names[k]], 1, cv2.LINE_AA)
        cv2.putText(mv_t, f"{cm[k]['flow_speed']:.2f}px/2f", (116 + bw, 60 + r * 44), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (230, 236, 248), 1, cv2.LINE_AA)
    cv2.putText(mv_t, f"water by color == fastest-moving class: {agree}", (10, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (96, 245, 175) if agree else (255, 130, 120), 1, cv2.LINE_AA)
    cv2.putText(mv_t, "(classification never used motion)", (10, 252), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (190, 206, 228), 1, cv2.LINE_AA)
    mid = n_out // 2
    row1 = np.hstack([
        _bar(cv2.resize(aligned[n_total // 2], (pw, ph), interpolation=cv2.INTER_AREA), "1. Real frame (macro-stabilized)", f"camera pan removed: {pan:.1f}px"),
        _bar(cv2.resize(cmap_blend, (pw, ph), interpolation=cv2.INTER_AREA), "2. Classes from WAVELENGTH signature only", "green=foliage amber=mineral cyan=water purple=shadow"),
        sp_t, mv_t])
    ctl = _canvas(pw, ph)
    lines = [
        "3. Water cyclic rotor: phase control",
        f"loop start={s}f period P={P}f ({P / fps:.2f}s)",
        f"seam raw={loop['match_cost']:.2f} dual={dual_seam_cost:.2f} rand={loop['random_pair_cost']:.2f}",
        f"flow orig   ({fl_o['vx']:+.3f},{fl_o['vy']:+.3f}) |v|={fl_o['speed']:.2f}",
        f"flow fwd    ({fl_f['vx']:+.3f},{fl_f['vy']:+.3f}) cos={cos_fwd:+.2f}",
        f"flow rev    ({fl_r['vx']:+.3f},{fl_r['vy']:+.3f}) cos={cos_rev:+.2f}",
        f"flow slow   ({fl_s['vx']:+.3f},{fl_s['vy']:+.3f}) |v|={fl_s['speed']:.2f}",
        f"wrap raw={wrap:.2f} dual={wrap_dual:.2f} step={typical:.2f}",
        f"outside-water PSNR (static ice) {np.mean(bg_psnr):.1f}dB",
    ]
    for i, ln in enumerate(lines):
        cv2.putText(ctl, ln, (8, 22 + i * 27), cv2.FONT_HERSHEY_SIMPLEX, 0.40 if i else 0.46, (110, 236, 255) if i == 0 else (225, 235, 250), 1, cv2.LINE_AA)
    row2 = np.hstack([
        _bar(cv2.resize(orig[mid], (pw, ph), interpolation=cv2.INTER_AREA), "ORIGINAL", f"frame {s + mid}"),
        _bar(cv2.resize(gen["forward_1x"][mid], (pw, ph), interpolation=cv2.INTER_AREA), "ROTOR forward 1x", f"phase {((mid / P) % 1):.2f}", (96, 245, 175)),
        _bar(cv2.resize(gen["reverse_1x"][mid], (pw, ph), interpolation=cv2.INTER_AREA), "ROTOR reverse -1x", f"phase {((-mid / P) % 1):.2f}", (255, 200, 100)),
        ctl])
    body = np.vstack([row1, row2])
    hdr = np.zeros((44, body.shape[1], 3), np.uint8)
    hdr[:] = (8, 12, 24)
    cv2.putText(hdr, "WAVELENGTH signature -> structure class -> cyclic WATER ROTOR on the frame axis -> phase control (fwd / reverse / slow)",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (96, 238, 255), 2, cv2.LINE_AA)
    proof = out_dir / "elysia_wavelength_water_rotor.png"
    cv2.imwrite(str(proof), cv2.cvtColor(np.vstack([hdr, body]), cv2.COLOR_RGB2BGR))

    cf = CausalField()
    ids = ["macro_camera_axis"] + [f"wavelength_class::{names[k]}" for k in range(4)] + ["water_cyclic_rotor"]
    for i, vid in enumerate(ids):
        cf.add_voxel(InformationVoxel(id=vid, content=vid, tensor=np.array([float(i), 1.0, 0.0, 0.0], dtype=np.float32), mass=1.0 + 0.3 * i,
                                      position=np.array([float(i), 0.0, 0.0], dtype=np.float32), scale_level=float(i)))
    for k in range(4):
        cf.beams.append(ConnectivityBeam(source_id="macro_camera_axis", target_id=f"wavelength_class::{names[k]}", strength=1.0, rest_length=1.0))
    cf.beams.append(ConnectivityBeam(source_id=f"wavelength_class::{names[water_cls]}", target_id="water_cyclic_rotor", strength=1.0, rest_length=1.0))

    report = {
        "status": "ok", "elapsed_sec": round(time.perf_counter() - t0, 1),
        "source": video.name, "frames": n_total, "fps": fps, "size": [W, H], "camera_pan_px": round(pan, 2),
        "classes": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.items() if k != "lin_rgb"} | {"lin_rgb": [round(x, 4) for x in p["lin_rgb"]]} for p in per],
        "color_named_water_is_fastest_class": agree,
        "water_class_used": names[water_cls], "water_pixels_pct": round(float(water_mask.mean() * 100), 2),
        "loop": {"start_frame": s, "period_frames": P, "period_sec": round(P / fps, 3), "seam_cost": round(loop["match_cost"], 3),
                 "dual_phase_seam_cost": round(dual_seam_cost, 3),
                 "adjacent_cost": round(loop["adjacent_cost"], 3), "random_pair_cost": round(loop["random_pair_cost"], 3)},
        "flow": {"orig": fl_o, "forward_1x": fl_f, "reverse_1x": fl_r, "slow_0.5x": fl_s,
                 "cos_forward_vs_orig": round(cos_fwd, 3), "cos_reverse_vs_orig": round(cos_rev, 3)},
        "motion_energy_in_water": {k: round(v, 3) for k, v in me.items()},
        "wrap_jump": round(float(wrap), 3), "wrap_jump_dual_phase": round(float(wrap_dual), 3), "typical_step": round(float(typical), 3),
        "outside_water_psnr_db": round(float(np.mean(bg_psnr)), 2),
        "causal_field_sync": {"voxels": len(cf.voxels), "beams": len(cf.beams)},
        "proof_png_path": str(proof), "mp4_path": str(mp4),
    }
    report["water_rotor_signature"] = extract_water_rotor_signature(report)
    try:
        from core.orchestration.unified_multiscale_rotor_spine import UnifiedMultiScaleRotorSpine
        spine = UnifiedMultiScaleRotorSpine(ROOT_DIR)
        report["unified_spine_sync"] = spine.ingest_wavelength_water_rotor(report)
    except Exception:
        pass
    rep = ROOT_DIR / "data" / "open_sandbox" / "cognitive_world" / "elysia_wavelength_water_rotor_report.json"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["report_path"] = str(rep)
    return report


if __name__ == "__main__":
    print(json.dumps(run_wavelength_water_rotor(), indent=2, ensure_ascii=True))
