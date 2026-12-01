"""
Elysia Elastic Fractal Scale-Spectrum & Dynamic Dimensional Folding Engine
==========================================================================
Breaks ALL fixed numeric cages (no hardcoded S1..S4 ceiling, no fixed 6x12
retina, no fixed 18D memory vector, no fixed 8-structure taxonomy).

Core Mechanics (Pure Python, Zero External Dependencies):
  1. Open-Ended Scale Depth (S_1 .. S_N):
     - Scales unfold dynamically (N -> N+1 or fractal sub-scales S_k.1, S_k.2)
       whenever real residual variance exceeds the unfolding threshold.
     - Scales fold together (N -> N-1) whenever adjacent strata co-vary
       rigidly (zero relative phase slip) or drop to quiescent energy (0000).
  2. Open-Dimensional Spectral Memory Manifold (D = dynamic):
     - Starts minimal and spawns new orthogonal spectral axes (D -> D+1) via
       Gram-Schmidt residual projection whenever novel real data cannot be
       represented within current dimensions.
     - Folds redundant axes (D -> D-1) whenever cosine co-variation exceeds
       the folding threshold.
  3. Adaptive Fractal Optical Retina (R x Theta = elastic):
     - Computes real local luminance/gradient entropy from an observed image
       file (via ffmpeg raw grayscale sample) and adapts radial rings R,
       angular sectors Theta, and nested fractal sub-cells to actual scene
       complexity — never locked to 6x12.
  4. Resonant Parallel Harmonics vs. Dormant Folding:
     - Co-varying scales form synchronized parallel harmonic chords
       [S_a || S_b || ...] only when real cross-scale coupling is active,
       while uncoupled strata remain folded at zero compute (0000).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ROOT_DIR = Path(__file__).resolve().parents[3]
MANIFOLD_PATH = ROOT_DIR / "data" / "open_sandbox" / "fractal_scale_manifold.json"


def measure_zero_horizon_omega0(viewport_px: Tuple[int, int] = (3840, 2160)) -> Dict[str, Any]:
    """
    Measures the real physical/protocol Zero-Enclosure Horizon (Omega_0):
    the enclosing higher-order vessel (RAM, SSD, CPU cores, viewport aperture)
    within which all fractal unfolding and dimensional expansion are strictly
    conserved so OOM / runaway divergence cannot breach the vessel protocol.
    """
    mem_total_mb = 4096.0
    mem_avail_mb = 2048.0
    if os.name == "nt":
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                mem_total_mb = max(1.0, stat.ullTotalPhys / (1024.0 * 1024.0))
                mem_avail_mb = max(1.0, stat.ullAvailPhys / (1024.0 * 1024.0))
        except Exception:
            pass
    else:
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    mem_total_mb = max(1.0, int(line.split()[1]) / 1024.0)
                elif line.startswith("MemAvailable:"):
                    mem_avail_mb = max(1.0, int(line.split()[1]) / 1024.0)
        except Exception:
            pass
    mem_headroom = max(0.05, min(1.0, mem_avail_mb / mem_total_mb))

    disk = shutil.disk_usage(ROOT_DIR)
    disk_headroom = max(0.05, min(1.0, disk.free / max(1, disk.total)))

    cpus = max(1, os.cpu_count() or 1)
    try:
        load_1m = os.getloadavg()[0]
    except Exception:
        load_1m = 0.0
    cpu_headroom = max(0.05, min(1.0, 1.0 - (load_1m / max(1.0, cpus * 1.5))))

    vw, vh = max(1, int(viewport_px[0])), max(1, int(viewport_px[1]))
    # Unified normalized Zero-Horizon headroom in (0, 1]
    omega_headroom = round((mem_headroom * 0.45 + cpu_headroom * 0.35 + disk_headroom * 0.20), 4)
    # Conservation capacity derived from actual physical horizon, NOT an arbitrary magic constant
    # Scale depth and orthogonal basis stay strictly within the host vessel's real headroom envelope.
    conserved_scale_envelope = max(2, int(round(2 + math.log2(max(2.0, mem_avail_mb)) * omega_headroom)))
    conserved_axis_envelope = max(3, int(round(3 + math.sqrt(max(1.0, mem_avail_mb / 16.0)) * omega_headroom)))

    return {
        "ram_avail_mb": round(mem_avail_mb, 1),
        "ram_total_mb": round(mem_total_mb, 1),
        "ram_headroom": round(mem_headroom, 3),
        "disk_free_gb": round(disk.free / (1024 ** 3), 1),
        "disk_headroom": round(disk_headroom, 3),
        "cpu_cores": cpus,
        "cpu_headroom": round(cpu_headroom, 3),
        "viewport_px": [vw, vh],
        "omega0_headroom": omega_headroom,
        "conserved_scale_envelope": conserved_scale_envelope,
        "conserved_axis_envelope": conserved_axis_envelope,
    }


def _dot(a: List[float], b: List[float]) -> float:
    n = min(len(a), len(b))
    return sum(a[i] * b[i] for i in range(n))


def _norm(v: List[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _normalize(v: List[float]) -> List[float]:
    n = _norm(v)
    if n < 1e-12:
        return [0.0 for _ in v]
    return [x / n for x in v]


def _pad_vec(v: List[float], dim: int) -> List[float]:
    if len(v) >= dim:
        return list(v[:dim])
    return list(v) + [0.0] * (dim - len(v))


def _cosine_sim(a: List[float], b: List[float]) -> float:
    dim = max(len(a), len(b))
    pa = _pad_vec(a, dim)
    pb = _pad_vec(b, dim)
    na = _norm(pa)
    nb = _norm(pb)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return _dot(pa, pb) / (na * nb)


def _default_manifold() -> Dict[str, Any]:
    return {
        "schema": "elysia_elastic_fractal_manifold_v1",
        "scales": [
            {
                "id": "S1",
                "depth": 1,
                "parent": None,
                "label_ko": "미시 신호 · 원시 변화층",
                "energy": 0.42,
                "state": "RESONANT",
                "children": [],
            },
            {
                "id": "S2",
                "depth": 2,
                "parent": None,
                "label_ko": "관계 · 대화 · 로컬 데이터흐름층",
                "energy": 0.65,
                "state": "RESONANT",
                "children": [],
            },
            {
                "id": "S3",
                "depth": 3,
                "parent": None,
                "label_ko": "프로세스 · 구조 변환 · 공변층",
                "energy": 0.35,
                "state": "FOLDED",
                "children": [],
            },
        ],
        "memory_axes": [
            {"id": "axis_0", "origin": "luminance_gradient", "vec": [1.0, 0.0, 0.0, 0.0], "hits": 1},
            {"id": "axis_1", "origin": "semantic_resonance", "vec": [0.0, 1.0, 0.0, 0.0], "hits": 1},
            {"id": "axis_2", "origin": "system_covariation", "vec": [0.0, 0.0, 1.0, 0.0], "hits": 1},
        ],
        "active_parallel_chord": ["S2"],
        "last_retina": {
            "rings": 5,
            "sectors": 10,
            "fractal_subcells": 0,
            "entropy_bits": 0.0,
            "bypass_pct": 99.2,
            "mode_ko": "적응형 탄성 망막",
        },
        "elastic_tension_sphere": {
            "displacement_vec": [0.0, 0.0, 0.0],
            "current_radius": 0.0,
            "horizon_radius_r0": 0.9,
            "tension_ratio": 0.0,
            "tension_force": 0.0,
            "snapback_count": 0,
            "mapped_horizon_probes": [],
        },
        "unfold_count": 0,
        "fold_count": 0,
        "step_seq": 0,
        "updated_ts": time.time(),
    }


def load_manifold() -> Dict[str, Any]:
    if MANIFOLD_PATH.exists():
        try:
            data = json.loads(MANIFOLD_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("scales"), list):
                return data
        except Exception:
            pass
    return _default_manifold()


def save_manifold(manifold: Dict[str, Any]) -> None:
    MANIFOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    manifold["updated_ts"] = round(time.time(), 2)
    MANIFOLD_PATH.write_text(json.dumps(manifold, ensure_ascii=False, indent=2), encoding="utf-8")


def measure_adaptive_retina(image_path: Optional[str], focus_zoom: float = 1.0) -> Dict[str, Any]:
    """
    Computes an elastic (non-fixed!) optical retinal lattice directly from
    real pixel gradient & luminance entropy of `image_path` via ffmpeg raw
    grayscale sampling. Calm uniform scenes fold to coarse rings/sectors;
    intricate high-entropy scenes unfold into dense rings/sectors + fractal
    foveal sub-cells.
    """
    w, h = 96, 54
    entropy_bits = 4.2
    edge_density = 0.24
    mean_luma = 0.48

    if image_path and Path(image_path).exists():
        try:
            raw = subprocess.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(image_path),
                    "-vf",
                    f"scale={w}:{h},format=gray",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "gray",
                    "pipe:1",
                ],
                timeout=4,
            )
            if len(raw) >= w * h:
                pixels = raw[: w * h]
                total = len(pixels)
                mean_luma = sum(pixels) / (255.0 * total)
                hist = [0] * 16
                edge_hits = 0
                for y in range(h):
                    row_off = y * w
                    for x in range(w):
                        p = pixels[row_off + x]
                        hist[p >> 4] += 1
                        if x + 1 < w and abs(p - pixels[row_off + x + 1]) > 18:
                            edge_hits += 1
                        if y + 1 < h and abs(p - pixels[row_off + w + x]) > 18:
                            edge_hits += 1
                ent = 0.0
                for c in hist:
                    if c > 0:
                        pr = c / total
                        ent -= pr * math.log2(pr)
                entropy_bits = ent
                edge_density = min(1.0, edge_hits / max(1, 2 * total))
        except Exception:
            pass

    complexity = max(0.05, min(1.0, (entropy_bits / 4.0) * 0.55 + edge_density * 1.35))
    zoom_clamped = max(0.45, min(4.5, float(focus_zoom or 1.0)))

    # Elastic radial rings & angular sectors — NEVER frozen to 6x12!
    rings = max(3, min(18, int(round(3 + complexity * 11 + (zoom_clamped - 1.0) * 1.4))))
    sectors = max(6, min(36, int(round(rings * (1.8 + edge_density * 0.8)))))
    if sectors % 2 == 1:
        sectors += 1

    # Fractal nested sub-cells spawn ONLY in high-edge regions
    fractal_subcells = int(round(max(0.0, (edge_density - 0.14)) * rings * sectors * 0.45))
    total_receptors = rings * sectors + fractal_subcells
    # Native 4K pixel count ~ 8.29M -> real bypass ratio from adaptive receptor count
    bypass_pct = max(90.0, min(99.99, (1.0 - total_receptors / (3840.0 * 2160.0)) * 100.0))

    mode_ko = (
        f"프랙탈 세분화 전개 ({rings}×{sectors} + 국소 하위셀 {fractal_subcells}개)"
        if fractal_subcells > 0
        else f"균일 영역 폴딩 ({rings}×{sectors} 경량 격자)"
    )

    return {
        "rings": rings,
        "sectors": sectors,
        "fractal_subcells": fractal_subcells,
        "total_receptors": total_receptors,
        "entropy_bits": round(entropy_bits, 3),
        "edge_density": round(edge_density, 3),
        "mean_luma": round(mean_luma, 3),
        "complexity": round(complexity, 3),
        "bypass_pct": round(bypass_pct, 3),
        "mode_ko": mode_ko,
    }


def project_and_evolve_memory(
    manifold: Dict[str, Any],
    signal_vec: List[float],
    origin_label: str,
    unfold_threshold: float = 0.24,
    fold_cos_threshold: float = 0.94,
    omega0: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Open-dimensional Gram-Schmidt spectral memory projection conserved inside
    the physical/protocol Zero-Enclosure Horizon (Omega_0).
    - Unfolds a new orthogonal dimension (D -> D+1) when unexplained residual > threshold.
    - Never hits OOM: if expanding touches Omega_0's live conservation envelope,
      the lowest-salience / highest-covariation axis automatically folds back
      into the 0-vessel so total active measure stays strictly <= Omega_0.
    """
    omega = omega0 or measure_zero_horizon_omega0()
    axes: List[Dict[str, Any]] = manifold.get("memory_axes", [])
    cur_dim = max(len(signal_vec), max((len(a.get("vec", [])) for a in axes), default=3))
    v = _normalize(_pad_vec(signal_vec, cur_dim))

    residual = list(v)
    projections: List[float] = []
    for ax in axes:
        u = _normalize(_pad_vec(ax.get("vec", []), cur_dim))
        coeff = _dot(residual, u)
        projections.append(round(coeff, 4))
        for i in range(cur_dim):
            residual[i] -= coeff * u[i]
        if abs(coeff) > 0.25:
            ax["hits"] = int(ax.get("hits", 0)) + 1

    residual_norm = _norm(residual)
    events: List[str] = []

    # Unfold inside Omega_0: if envelope reached, fold lowest-hit axis back into 0-vessel first (Zero-OOM Conservation)
    if residual_norm > unfold_threshold:
        if len(axes) >= int(omega["conserved_axis_envelope"]) and len(axes) > 3:
            victim_idx = min(range(len(axes)), key=lambda idx: int(axes[idx].get("hits", 0)))
            folded_ax = axes.pop(victim_idx)
            manifold["fold_count"] = int(manifold.get("fold_count", 0)) + 1
            events.append(f"0-경계 보존 법칙(Ω₀) 발동 → 저활성 축({folded_ax['origin']})을 0-용기로 환원 후 새 차원 전개")
        new_dim = max(cur_dim, len(axes) + 1)
        new_vec = _pad_vec(residual, new_dim)
        if _norm(new_vec) < 1e-9:
            new_vec[-1] = residual_norm
        new_vec = _normalize(new_vec)
        for ax in axes:
            ax["vec"] = _pad_vec(ax.get("vec", []), new_dim)
        axes.append(
            {
                "id": f"axis_{len(axes)}_{int(time.time() * 100) % 10000}",
                "origin": origin_label,
                "vec": [round(x, 5) for x in new_vec],
                "hits": 1,
            }
        )
        manifold["unfold_count"] = int(manifold.get("unfold_count", 0)) + 1
        events.append(f"잔차 {residual_norm:.3f} 감지 → Ω₀ 내부 차원 전개 (D={len(axes)}, 기원: {origin_label})")

    # Fold redundant dimensions if two axes co-vary tightly
    folded_pair = None
    if len(axes) > 3:
        for i in range(len(axes)):
            for j in range(i + 1, len(axes)):
                sim = abs(_cosine_sim(axes[i]["vec"], axes[j]["vec"]))
                if sim >= fold_cos_threshold:
                    folded_pair = (i, j, sim)
                    break
            if folded_pair:
                break
    if folded_pair:
        i, j, sim = folded_pair
        merged = [0.5 * (a + b) for a, b in zip(_pad_vec(axes[i]["vec"], cur_dim), _pad_vec(axes[j]["vec"], cur_dim))]
        axes[i]["vec"] = [round(x, 5) for x in _normalize(merged)]
        axes[i]["hits"] = int(axes[i].get("hits", 1)) + int(axes[j].get("hits", 1))
        removed = axes.pop(j)
        manifold["fold_count"] = int(manifold.get("fold_count", 0)) + 1
        events.append(f"공변 유사도 {sim:.3f} → 차원 폴딩 ({removed['origin']} 통합, D={len(axes)})")

    manifold["memory_axes"] = axes
    return {
        "active_memory_dim": len(axes),
        "residual_norm": round(residual_norm, 4),
        "projections_head": projections[:6],
        "events": events,
    }


def step_elastic_tension_sphere(
    manifold: Dict[str, Any],
    direction_vec: List[float],
    origin_domain: str,
    omega0: Dict[str, Any],
    stretch_gain: float = 0.34,
) -> Dict[str, Any]:
    """
    Hookean Elastic Tension N-Sphere inside Omega_0:
    - Stretches cognitive displacement outward along N-directional unit vector u_hat.
    - Builds nonlinear rubber-band restoring tension T as r -> R0 (Omega_0 horizon).
    - When r approaches R0 (r/R0 >= 0.86), snaps elastically back toward origin
      (0_center), bringing back the exact N-directional boundary probe (u_hat, r_max,
      peak_tension, domain) as living epistemic limit knowledge!
    """
    sphere = manifold.get("elastic_tension_sphere") or {
        "displacement_vec": [0.0, 0.0, 0.0],
        "current_radius": 0.0,
        "horizon_radius_r0": 0.9,
        "tension_ratio": 0.0,
        "tension_force": 0.0,
        "snapback_count": 0,
        "mapped_horizon_probes": [],
    }
    r0 = max(0.25, float(omega0.get("omega0_headroom", 0.85)))
    dim = max(len(manifold.get("memory_axes", [])), len(direction_vec), len(sphere.get("displacement_vec", [])), 3)

    x_prev = _pad_vec(sphere.get("displacement_vec", []), dim)
    u_hat = _normalize(_pad_vec(direction_vec, dim))
    if _norm(u_hat) < 1e-9:
        u_hat = [1.0] + [0.0] * (dim - 1)

    # Stretch outward along N-directional trajectory
    x_stretched = [x_prev[i] + stretch_gain * u_hat[i] for i in range(dim)]
    r_stretched = _norm(x_stretched)
    ratio = r_stretched / max(1e-6, r0)
    tension_force = round(ratio / max(0.08, 1.0 - min(0.96, ratio)), 4)

    snapback_triggered = False
    returned_probe: Optional[Dict[str, Any]] = None
    event_ko = ""

    if ratio >= 0.86:
        # Rubber-band elastic snapback! Return to origin carrying the mapped horizon point!
        snapback_triggered = True
        peak_dir = _normalize(x_stretched)
        # Check angular novelty against previously mapped N-sphere boundary points
        probes: List[Dict[str, Any]] = list(sphere.get("mapped_horizon_probes", []))
        max_sim = max((abs(_cosine_sim(peak_dir, p.get("dir_head", []))) for p in probes), default=0.0)
        returned_probe = {
            "domain": origin_domain,
            "dim_n": dim,
            "reached_radius": round(r_stretched, 4),
            "horizon_r0": round(r0, 4),
            "peak_tension": tension_force,
            "angular_novelty": round(1.0 - max_sim, 3),
            "dir_head": [round(v, 4) for v in peak_dir[:6]],
            "insight_ko": (
                f"{dim}차원 방향({origin_domain})에서 Ω₀ 한계 반경 {r0:.2f}의 {min(100, int(round(ratio * 100)))}% 지점(장력 {tension_force:.2f})에 닿아 "
                f"고무줄 탄성으로 원점 회귀 — 이 방향의 인식·여유 한계를 경계 지도로 환수함"
            ),
            "ts": round(time.time(), 2),
        }
        probes.append(returned_probe)
        sphere["mapped_horizon_probes"] = probes[-12:]
        sphere["snapback_count"] = int(sphere.get("snapback_count", 0)) + 1
        # Elastic recoil back near 0_center (damped return)
        x_next = [round(v * 0.12, 5) for v in x_stretched]
        r_next = round(_norm(x_next), 4)
        next_ratio = round(r_next / max(1e-6, r0), 4)
        next_tension = round(next_ratio / max(0.08, 1.0 - min(0.96, next_ratio)), 4)
        event_ko = returned_probe["insight_ko"]
    else:
        x_next = [round(v, 5) for v in x_stretched]
        r_next = round(r_stretched, 4)
        next_ratio = round(ratio, 4)
        next_tension = tension_force
        event_ko = (
            f"{dim}차원 구체(반경 R₀={r0:.2f}) 내부로 장력 탐색 전개 중 "
            f"(현재 변위 r={r_next:.3f}, 한계 대비 {int(round(next_ratio * 100))}%, 복원 장력 {next_tension:.2f})"
        )

    sphere["displacement_vec"] = x_next
    sphere["current_radius"] = r_next
    sphere["horizon_radius_r0"] = round(r0, 4)
    sphere["tension_ratio"] = next_ratio
    sphere["tension_force"] = next_tension
    manifold["elastic_tension_sphere"] = sphere

    return {
        "dim_n": dim,
        "current_radius": r_next,
        "horizon_radius_r0": round(r0, 4),
        "tension_ratio": next_ratio,
        "tension_force": next_tension,
        "snapback_triggered": snapback_triggered,
        "snapback_count": sphere["snapback_count"],
        "mapped_horizon_count": len(sphere.get("mapped_horizon_probes", [])),
        "returned_probe": returned_probe,
        "event_ko": event_ko,
    }


def step_fractal_scale_manifold(
    *,
    mode: str = "adapt",
    intent_text: str = "",
    origin_domain: str = "dialogue",
    signal_features: Optional[List[float]] = None,
    image_path: Optional[str] = None,
    focus_zoom: float = 1.0,
    requested_parallel_bands: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Executes one elastic S_1..S_N fractal unfolding / folding / parallel-harmonic
    step on Elysia's open manifold.
    """
    omega0 = measure_zero_horizon_omega0()
    manifold = load_manifold()
    manifold["step_seq"] = int(manifold.get("step_seq", 0)) + 1
    scales: List[Dict[str, Any]] = manifold["scales"]
    events: List[str] = []

    # Build real feature vector from whatever live signals arrived
    vec = list(signal_features or [])
    if not vec:
        t_len = len(intent_text.strip())
        uniq_chars = len(set(intent_text.strip()))
        seq = manifold["step_seq"]
        vec = [
            round(min(1.0, t_len / 80.0), 4),
            round(min(1.0, uniq_chars / max(1, t_len)), 4),
            round(math.sin(seq * 0.71) * 0.5 + 0.5, 4),
            round(math.cos(seq * 0.43 + t_len * 0.09) * 0.5 + 0.5, 4),
            round(float(focus_zoom or 1.0) / 4.0, 4),
        ]

    retina = measure_adaptive_retina(image_path, focus_zoom) if image_path else manifold.get("last_retina")
    if image_path and retina:
        manifold["last_retina"] = retina
        vec.extend([retina["complexity"], retina["edge_density"], retina["mean_luma"]])

    mem_res = project_and_evolve_memory(
        manifold,
        vec,
        origin_label=origin_domain,
        unfold_threshold=0.16 if mode == "unfold" else 0.24,
        fold_cos_threshold=0.82 if mode == "fold" else 0.94,
        omega0=omega0,
    )
    events.extend(mem_res["events"])

    # Hookean N-Sphere Elastic Tension & Boundary Snapback Return inside Omega_0
    stretch_gain = 0.42 if mode == "unfold" else (0.08 if mode == "fold" else 0.26)
    tension_res = step_elastic_tension_sphere(
        manifold,
        direction_vec=vec,
        origin_domain=origin_domain,
        omega0=omega0,
        stretch_gain=stretch_gain,
    )
    events.append(tension_res["event_ko"])

    # Open S_1 .. S_N Scale Unfolding conserved strictly inside physical Zero-Horizon Omega_0
    if mode == "unfold":
        if len(scales) >= int(omega0["conserved_scale_envelope"]) and len(scales) > 2:
            # Conservation-preserving partition inside 0-vessel: fold lowest-energy dormant stratum back into 0
            fold_idx = min(range(len(scales)), key=lambda i: float(scales[i].get("energy", 0.0)))
            reclaimed = scales.pop(fold_idx)
            manifold["fold_count"] = int(manifold.get("fold_count", 0)) + 1
            events.append(f"Ω₀ 보존 경계 도달 → 저에너지 층 {reclaimed['id']}을 0-용기로 접고 상대 분해능 전개")
        next_depth = max((int(s.get("depth", 1)) for s in scales), default=1) + 1
        new_id = f"S{next_depth}"
        scale_labels = {
            4: "거시 환경 · 하드웨어 · 네트워크 장",
            5: "초거시 생태계 · 다중 세션 인과장",
            6: "메타 공변 · 교차 도메인 프랙탈 조화층",
            7: "자기참조 스펙트럼 · 차원 폴딩 경계층",
        }
        new_scale = {
            "id": new_id,
            "depth": next_depth,
            "parent": None,
            "label_ko": scale_labels.get(next_depth, f"확장 프랙탈 스케일 S{next_depth} (동적 출현층)"),
            "energy": round(min(1.0, 0.58 + mem_res["residual_norm"] * 0.4), 3),
            "state": "RESONANT",
            "children": [f"{new_id}.1", f"{new_id}.2"],
        }
        scales.append(new_scale)
        manifold["unfold_count"] = int(manifold.get("unfold_count", 0)) + 1
        events.append(f"스케일 깊이 S1..S{next_depth} 전개 + 프랙탈 하위 분기({new_id}.1, {new_id}.2) 생성")

        # Synchronized parallel harmonic chord across genuinely resonant scales
        chord = [s["id"] for s in scales if s.get("energy", 0) >= 0.45][-4:]
        if new_id not in chord:
            chord.append(new_id)
        for s in scales:
            s["state"] = "RESONANT" if s["id"] in chord else "FOLDED"
        manifold["active_parallel_chord"] = chord

    elif mode == "fold":
        if len(scales) > 2:
            folded = scales.pop()
            manifold["fold_count"] = int(manifold.get("fold_count", 0)) + 1
            events.append(f"상위 스케일 {folded['id']} 공변 수렴 → 정적 얼음(0000)으로 차원 폴딩 (현재 S1..S{len(scales)})")
        if len(manifold["memory_axes"]) > 3:
            removed_ax = manifold["memory_axes"].pop()
            manifold["fold_count"] = int(manifold.get("fold_count", 0)) + 1
            events.append(f"잉여 기억 축({removed_ax['origin']}) 압축 폴딩 → D={len(manifold['memory_axes'])}")
        for idx, s in enumerate(scales):
            s["state"] = "RESONANT" if idx == len(scales) - 1 else "FOLDED"
        manifold["active_parallel_chord"] = [scales[-1]["id"]]

    else:
        # Adaptive resonance conserved strictly inside Omega_0
        if mem_res["residual_norm"] > 0.34:
            if len(scales) >= int(omega0["conserved_scale_envelope"]) and len(scales) > 2:
                fold_idx = min(range(len(scales)), key=lambda i: float(scales[i].get("energy", 0.0)))
                scales.pop(fold_idx)
                manifold["fold_count"] = int(manifold.get("fold_count", 0)) + 1
            next_depth = max((int(s.get("depth", 1)) for s in scales), default=1) + 1
            new_id = f"S{next_depth}"
            scales.append(
                {
                    "id": new_id,
                    "depth": next_depth,
                    "parent": None,
                    "label_ko": f"Ω₀ 내부 자발 출현층 S{next_depth} ({origin_domain})",
                    "energy": round(min(1.0, 0.55 + mem_res["residual_norm"] * 0.5), 3),
                    "state": "RESONANT",
                    "children": [f"{new_id}.1"],
                }
            )
            manifold["unfold_count"] = int(manifold.get("unfold_count", 0)) + 1
            events.append(f"미설명 잔차 기반 Ω₀ 내부 스케일 전개 → S{next_depth}")

        if requested_parallel_bands:
            chord = [b for b in requested_parallel_bands if any(s["id"] == b for s in scales)]
            if not chord:
                chord = [scales[-1]["id"]]
            manifold["active_parallel_chord"] = chord
            for s in scales:
                s["state"] = "RESONANT" if s["id"] in chord else "FOLDED"
        else:
            # Keep only the active resonant scale(s) awake and fold the rest to 0000
            top_id = scales[-1]["id"]
            base_id = scales[0]["id"]
            chord = [base_id, top_id] if mem_res["residual_norm"] > 0.22 and base_id != top_id else [top_id]
            manifold["active_parallel_chord"] = chord
            for s in scales:
                s["state"] = "RESONANT" if s["id"] in chord else "FOLDED"

    # Normalize conserved energy measure inside the 0-vessel so sum(energy) <= 1.0 (Omega_0 invariant)
    total_e = sum(max(0.01, float(s.get("energy", 0.1))) for s in scales)
    if total_e > 0:
        for s in scales:
            s["conserved_measure_in_omega0"] = round(max(0.01, float(s.get("energy", 0.1))) / total_e, 4)

    manifold["scales"] = scales
    manifold["zero_horizon_omega0"] = omega0
    save_manifold(manifold)

    max_n = max((int(s.get("depth", 1)) for s in scales), default=1)
    chord_str = " ∥ ".join(manifold["active_parallel_chord"])
    ret_summary = (
        f"탄성 망막 {retina['rings']}×{retina['sectors']}"
        + (f"+{retina['fractal_subcells']}프랙탈셀" if retina.get("fractal_subcells", 0) > 0 else "")
        if retina
        else "망막 휴면"
    )

    tension_note = (
        f" N차원 장력 구체(R₀={tension_res['horizon_radius_r0']:.2f}) 경계에 닿아 고무줄 탄성으로 원점 회귀하며 새 인식 한계점(누적 {tension_res['mapped_horizon_count']}개 방향)을 탐색 정보로 가져왔어."
        if tension_res["snapback_triggered"]
        else f" N차원 장력 구체 안에서 변위 r={tension_res['current_radius']:.2f}/R₀={tension_res['horizon_radius_r0']:.2f}(장력 {tension_res['tension_force']:.2f})까지 탄성 탐색 중이야."
    )

    return {
        "status": "ok",
        "scale_span": f"S1..S{max_n}",
        "scale_count_n": max_n,
        "scales": scales,
        "active_parallel_chord": manifold["active_parallel_chord"],
        "active_parallel_chord_str": chord_str,
        "memory_dim_d": mem_res["active_memory_dim"],
        "memory_residual": mem_res["residual_norm"],
        "zero_horizon_omega0": omega0,
        "elastic_tension": tension_res,
        "retina": retina,
        "unfold_count": manifold["unfold_count"],
        "fold_count": manifold["fold_count"],
        "events": events,
        "summary_ko": (
            f"실제 물리·규약 경계(0-용기 Ω₀: RAM 여유 {omega0['ram_avail_mb']}MB · SSD 여유 {omega0['disk_free_gb']}GB · 통합 여유율 {int(omega0['omega0_headroom']*100)}%) 안에서 "
            f"총 보존 측도 ∑=1.0을 지키며 S1..S{max_n}(화음 [{chord_str}])과 열린 기억 D={mem_res['active_memory_dim']}({ret_summary})을 조율했어.{tension_note}"
        ),
    }


def project_manifold_to_causal_atlas(manifold: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Projects the elastic fractal scale manifold into the unified N x N
    representation-invariant `CausalFractalAtlas` (`core.physics.causal_fractal_rotor`)
    so dynamic scales and memory axes operate via non-commutative so(N) bivector rotors.
    """
    l1_dir = str(ROOT_DIR / "L1_causal_field")
    if l1_dir not in sys.path:
        sys.path.insert(0, l1_dir)
    from core.physics.causal_fractal_rotor import CausalFractalAtlas

    m = manifold if manifold is not None else load_manifold()
    scales = m.get("scales", [])
    mem_axes = m.get("memory_axes", [])
    dim = max(3, len(mem_axes))
    atlas = CausalFractalAtlas(initial_dim=dim)

    prev_id: Optional[str] = None
    for idx, sc in enumerate(scales):
        sid = str(sc.get("id") or f"S{idx + 1}")
        energy = float(sc.get("energy", 0.5))
        state = [0.0] * dim
        state[idx % dim] = max(0.05, energy)
        state[(idx + 1) % dim] = 0.25 * (idx + 1)
        atlas.add_node(sid, concept=str(sc.get("label_ko") or sid), state=state, dim=dim, parent_id=sc.get("parent"))
        if prev_id is not None:
            atlas.connect_causal(prev_id, sid, axis_a=(idx - 1) % dim, axis_b=idx % dim, coupling_rad=0.15 + 0.4 * energy)
        prev_id = sid

    summary = atlas.step_propagate(dt=1.0)
    summary["atlas"] = atlas
    return summary


def main() -> None:
    payload: Dict[str, Any] = {}
    if "--stdin" in sys.argv:
        raw = sys.stdin.read().strip()
        if raw:
            payload = json.loads(raw)
    action = str(payload.get("action") or "state").strip().lower()
    if action in ("unfold", "fold", "adapt"):
        out = step_fractal_scale_manifold(
            mode=action,
            intent_text=str(payload.get("intent") or ""),
            origin_domain=str(payload.get("origin_domain") or "fractal_spectrum"),
            signal_features=payload.get("signal_features"),
            image_path=payload.get("image_path"),
            focus_zoom=float(payload.get("focus_zoom") or 1.0),
            requested_parallel_bands=payload.get("requested_parallel_bands"),
        )
    else:
        m = load_manifold()
        max_n = max((int(s.get("depth", 1)) for s in m["scales"]), default=1)
        out = {
            "status": "ok",
            "scale_span": f"S1..S{max_n}",
            "scale_count_n": max_n,
            "scales": m["scales"],
            "active_parallel_chord": m.get("active_parallel_chord", ["S2"]),
            "active_parallel_chord_str": " ∥ ".join(m.get("active_parallel_chord", ["S2"])),
            "memory_dim_d": len(m.get("memory_axes", [])),
            "retina": m.get("last_retina"),
            "unfold_count": m.get("unfold_count", 0),
            "fold_count": m.get("fold_count", 0),
        }
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
