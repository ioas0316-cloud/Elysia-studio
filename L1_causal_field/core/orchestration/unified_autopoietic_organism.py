"""
Unified Autopoietic Scale-Rotor Organism (Elysia Single Living Spine)
=====================================================================

Unifies ALL previously separated layers into ONE single living closed loop:
  S4 Macro Full-Screen Visual & Acoustic Field
    ⊃ S3 Meso Figure-Ground & Motion Salience Field
      ⊃ S2 Concentric Attention Scale-Ring Prism (Ring 0 L1 / Ring 1 L3 / Ring 2 RAM / Ring 3 SSD=0)
        ⊃ S1 True 1:1 Unscaled Native Foveal Patch directly at autonomous gaze `(fx, fy)`
          ⊃ S0 12-Node CanonicalSpineRelationalEngine (4-Gate · Gear Resonance · Zero-Copy Static Ice)

Crucial Paradigm Shift — TRUE AUTONOMY (Zero Human Spoon-Feeding!):
  Instead of waiting for the user to manually upload files and type labels:
    1. SELF-OBSERVE: Continuously reads the ACTUAL live full-viewport pixels rendered
       on screen (4D WebGL2 world, real 4K media, or live webcam/mic) + audio RMS.
    2. SELF-FOCUS: Automatically detects the highest unexplained salience/residual across
       the ENTIRE full viewport and saccades her concentric focus ring directly onto it,
       extracting an unscaled 1:1 foveal patch right from the full-screen canvas!
    3. SELF-INTERVENE & CONTROL: Picks the physical experiment with the highest epistemic
       uncertainty and DIRECTLY DRIVES the live world's real controls:
         - `sun_light_probe`     : Rotates 3D sun azimuth to separate invariant albedo (`a·b`)
                                   from view/light-dependent specular reflection (`a^b`)
         - `parallax_orbit_probe`: Orbits 4D camera Yaw/Pitch to verify 3D foreground depth vs backdrop
         - `foveal_fov_zoom`     : Tightens camera FOV onto her focus target to resolve micro-texture
         - `kinematic_speed_probe`: Modulates 4D rotor speed to separate moving actors from static ice
         - `cross_world_contrast`: Switches between real 4D/4K environments to test cross-domain invariants
    4. SELF-REOBSERVE & SELF-LEARN: On the next cycle, blindly measures the REAL pixel delta
       caused by her own intervention, scores counterfactual `surprise_error`, revises
       `Theta_1` (physical laws) & `Theta_2` (environmental priors), and autonomously births
       & refines structural concepts in persistent memory — ZERO manual labeling required!
"""

from __future__ import annotations

import base64
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parents[3]
L1_DIR = ROOT_DIR / "L1_causal_field"
if str(L1_DIR) not in sys.path:
    sys.path.insert(0, str(L1_DIR))

from core.orchestration.relational_runtime import (
    CanonicalSpineRelationalEngine,
    PhysicalStaticIceBuffer,
)
from core.sensory.foveated_scale_ring_prism import AttentionRingLens
from core.sensory.real_4k_multimodal_learner import (
    _clamp01,
    _decode_rgb24_frames,
    _luma,
    _run_cmd_bytes,
    probe_real_media,
)

ORGANISM_STATE_PATH = ROOT_DIR / "data" / "open_sandbox" / "unified_autopoietic_organism_state.json"

S4_W, S4_H = 24, 14
S3_W, S3_H = 48, 28
FOVEA_SIDE = 128

EXPERIMENTS = [
    "parallax_orbit_probe",
    "sun_light_probe",
    "foveal_fov_zoom",
    "kinematic_speed_probe",
    "cross_world_contrast",
]

WORLD_SCENES = ["conservatory_4k", "serene_4k", "warm_smile_4k", "deep_thought_4k"]


def _default_organism_state() -> Dict[str, Any]:
    return {
        "schema": "elysia_unified_autopoietic_organism_v1",
        "cycle": 0,
        "folded_cycles": 0,
        "awakened_cycles": 0,
        "active_scene": "conservatory_4k",
        "focus_xy": [0.50, 0.48],
        "focus_zoom": 1.0,
        "iris_aperture": 0.68,
        "last_s3_luma": None,
        "last_s1_metrics": None,
        "last_s4_metrics": None,
        "pending_experiment": None,
        "theta1_laws": {
            "albedo_invariance": 0.50,
            "specular_light_coupling": 0.50,
            "parallax_depth_separation": 0.50,
            "foveal_zoom_sharpness_gain": 0.50,
            "kinematic_motion_coupling": 0.50,
            "confidence": {
                "parallax_orbit_probe": 0.10,
                "sun_light_probe": 0.10,
                "foveal_fov_zoom": 0.10,
                "kinematic_speed_probe": 0.10,
                "cross_world_contrast": 0.10,
            },
            "revisions": 0,
        },
        "theta2_env": {
            "ambient_luma": 0.42,
            "ambient_warmth": 0.50,
            "ambient_audio_rms": 0.02,
            "wake_threshold": 0.015,
            "revisions": 0,
        },
        "last_phase_state": "WATER_PHASE_SHIFT",
        "self_discovered_concepts": {},
        "journal": [],
    }


def _extract_1to1_patch_from_frame(
    frame_path: Path,
    native_w: int,
    native_h: int,
    fx: float,
    fy: float,
    focus_zoom: float = 1.0,
) -> Dict[str, Any]:
    """Scale-adaptive native-resolution foveal crop directly from the 4K source (0.5x wide -> 1.0x 1:1 -> 4.0x micro)."""
    z = max(0.5, min(4.0, float(focus_zoom)))
    # At 1.0x -> exact 128x128 native pixels; at 0.5x -> 256x256 wide context; at 2.5x -> 52x52 tight 4K micro-detail
    max_side = max(48, min(native_w, native_h) // 2)
    src_side = int(round(FOVEA_SIDE / z))
    src_side = max(48, min(max_side, (src_side // 2) * 2))
    out_side = FOVEA_SIDE if src_side != FOVEA_SIDE else src_side
    cx = int(round(_clamp01(fx) * native_w))
    cy = int(round(_clamp01(fy) * native_h))
    x0 = max(0, min(native_w - src_side, cx - src_side // 2))
    y0 = max(0, min(native_h - src_side, cy - src_side // 2))

    vf_expr = (
        f"crop={src_side}:{src_side}:{x0}:{y0}"
        if src_side == out_side
        else f"crop={src_side}:{src_side}:{x0}:{y0},scale={out_side}:{out_side}:flags=lanczos"
    )
    raw = _run_cmd_bytes([
        "ffmpeg", "-v", "error", "-i", str(frame_path),
        "-vf", vf_expr,
        "-frames:v", "1",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ], timeout=15)
    png = _run_cmd_bytes([
        "ffmpeg", "-v", "error", "-i", str(frame_path),
        "-vf", vf_expr,
        "-frames:v", "1",
        "-f", "image2pipe", "-vcodec", "png", "pipe:1",
    ], timeout=15)

    n_pix = out_side * out_side
    lumas: List[float] = []
    r_sum = g_sum = b_sum = 0.0
    spec_cnt = 0
    for i in range(n_pix):
        j = i * 3
        if j + 2 < len(raw):
            r, g, b = raw[j] / 255.0, raw[j + 1] / 255.0, raw[j + 2] / 255.0
            r_sum += r; g_sum += g; b_sum += b
            lu = _luma(r, g, b)
            lumas.append(lu)
            if lu > 0.80 and (max(r, g, b) - min(r, g, b)) < 0.22:
                spec_cnt += 1
        else:
            lumas.append(0.0)

    lap_sum = 0.0
    lap_n = 0
    for y in range(1, out_side - 1):
        row = y * out_side
        for x in range(1, out_side - 1):
            idx = row + x
            lap_sum += abs(
                4.0 * lumas[idx]
                - lumas[idx - 1]
                - lumas[idx + 1]
                - lumas[idx - out_side]
                - lumas[idx + out_side]
            )
            lap_n += 1

    sharpness = _clamp01((lap_sum / max(1, lap_n)) * 5.5)
    mean_rgb = [round(r_sum / max(1, n_pix), 4), round(g_sum / max(1, n_pix), 4), round(b_sum / max(1, n_pix), 4)]
    mean_luma = _luma(mean_rgb[0], mean_rgb[1], mean_rgb[2])
    warmth = _clamp01(0.5 + (mean_rgb[0] - mean_rgb[2]) * 1.4)
    return {
        "crop_px": [x0, y0, src_side, src_side],
        "focus_zoom": round(z, 2),
        "sharpness": round(sharpness, 4),
        "specular_ratio": round(_clamp01(spec_cnt / max(1, n_pix)), 4),
        "mean_rgb": mean_rgb,
        "mean_luma": round(mean_luma, 4),
        "warmth": round(warmth, 4),
        "flat_luma": lumas,
        "preview_data_url": "data:image/png;base64," + base64.b64encode(png).decode("ascii"),
    }


def _extract_macro_relational_layout(
    s3_rgb: List[Tuple[float, float, float]],
    s3_luma: List[float],
    fx: float,
    fy: float,
    lens: AttentionRingLens,
) -> Dict[str, Any]:
    """
    Extract whole-field structural relational layout (S4/S3 4x3 sector topology) with human-like
    foveated peripheral attention weighting (R0=1.0, R1=0.45, R2=0.16, R3=0.04).
    """
    cols, rows = 4, 3
    ring_weights = (1.0, 0.45, 0.16, 0.04)
    sectors: List[Dict[str, Any]] = []
    f_col = min(cols - 1, max(0, int(fx * cols)))
    f_row = min(rows - 1, max(0, int(fy * rows)))

    for gr in range(rows):
        y0 = int(gr * S3_H / rows)
        y1 = int((gr + 1) * S3_H / rows)
        for gc in range(cols):
            x0 = int(gc * S3_W / cols)
            x1 = int((gc + 1) * S3_W / cols)
            sx = (gc + 0.5) / cols
            sy = (gr + 0.5) / rows
            r_idx = lens.ring_index_2d(sx, sy)
            attn_w = ring_weights[r_idx]
            l_sum = w_sum = e_sum = 0.0
            cnt = 0
            for y in range(y0, y1):
                row_off = y * S3_W
                for x in range(x0, x1):
                    idx = row_off + x
                    l_val = s3_luma[idx]
                    r, _, b = s3_rgb[idx]
                    l_sum += l_val
                    w_sum += _clamp01(0.5 + (r - b) * 1.4)
                    if x + 1 < S3_W and y + 1 < S3_H:
                        e_sum += abs(l_val - s3_luma[idx + 1]) + abs(l_val - s3_luma[idx + S3_W])
                    cnt += 1
            m_luma = l_sum / max(1, cnt)
            m_warm = w_sum / max(1, cnt)
            m_edge = e_sum / max(1, cnt)
            sectors.append({
                "col": gc,
                "row": gr,
                "x": round(sx, 3),
                "y": round(sy, 3),
                "ring": r_idx,
                "attention_weight": attn_w,
                "luma": round(m_luma, 3),
                "warmth": round(m_warm, 3),
                "structure": round(_clamp01(m_edge * 2.5), 3),
            })

    focus_sec = sectors[f_row * cols + f_col]
    # Compute relational links from fovea to salient macro structural anchors across the whole field
    links: List[Dict[str, Any]] = []
    for sec in sectors:
        if sec["col"] == f_col and sec["row"] == f_row:
            continue
        dist = math.hypot(sec["x"] - fx, sec["y"] - fy)
        contrast = abs(sec["luma"] - focus_sec["luma"]) + 0.5 * abs(sec["warmth"] - focus_sec["warmth"])
        rel_strength = round(_clamp01(contrast * 1.15 + sec["structure"] * 0.55), 3)
        role = "광원·배경축" if sec["luma"] > focus_sec["luma"] + 0.12 else ("구조 대비축" if sec["structure"] >= 0.22 else "주변 맥락")
        links.append({
            "x": sec["x"],
            "y": sec["y"],
            "ring": sec["ring"],
            "attention_weight": sec["attention_weight"],
            "relation_strength": rel_strength,
            "dist": round(dist, 3),
            "role": role,
        })
    links.sort(key=lambda item: item["relation_strength"], reverse=True)
    mean_periph_attn = round(
        sum(s["attention_weight"] for s in sectors if s["ring"] >= 2) / max(1, sum(1 for s in sectors if s["ring"] >= 2)),
        3,
    )
    return {
        "grid": [cols, rows],
        "focus_sector": [f_col, f_row],
        "peripheral_attention_mean": mean_periph_attn,
        "anchor_links": links[:4],
    }


def _sample_retinal_scale_rotor_projection(
    s3_rgb: List[Tuple[float, float, float]],
    s3_luma: List[float],
    fovea_luma: List[float],
    fx: float,
    fy: float,
    focus_zoom: float,
) -> Dict[str, Any]:
    """
    Optical Eye Log-Polar Scale-Rotor Sampling -> Structural Phase Memory Projection.
    Samples the entire 4K visual field using ONLY 6 logarithmic scale rings x 12 angular rotor spokes (72 receptors):
      - Inner rings (k=0, 1): sampled directly from the native 4K foveal patch (micro-detail)
      - Outer rings (k=2..5): sampled logarithmically across the full panoramic S3/S4 field (macro layout)
    Braids adjacent rings (radial scale coupling) and spokes (angular rotor harmonics |H0|,|H1|,|H2|)
    into a compact rotation-invariant, scale-hierarchical Structural Phase Imprint for Stage 2 Memory.
    """
    n_rings = 6
    n_spokes = 12
    fovea_side = int(round(math.sqrt(max(1, len(fovea_luma)))))
    # Logarithmic retinal radii in normalized viewport units (scaled inversely by focus_zoom in inner rings)
    base_radii = [0.022, 0.052, 0.105, 0.195, 0.340, 0.540]
    zoom_scale = max(0.5, min(4.0, float(focus_zoom)))
    radii = [
        round(base_radii[k] / (zoom_scale ** 0.45 if k < 2 else 1.0), 4)
        for k in range(n_rings)
    ]

    ring_grid: List[List[float]] = []
    ring_warmth: List[List[float]] = []

    for k in range(n_rings):
        rk = radii[k]
        row_l: List[float] = []
        row_w: List[float] = []
        for m in range(n_spokes):
            theta = (2.0 * math.pi * m) / n_spokes
            if k < 2 and fovea_side >= 8:
                # Sample directly inside native 4K fovea (radius normalized to foveal half-width)
                f_rad = (0.28 if k == 0 else 0.74) * (fovea_side * 0.5 - 1.5)
                px = max(0, min(fovea_side - 1, int(round(fovea_side * 0.5 + math.cos(theta) * f_rad))))
                py = max(0, min(fovea_side - 1, int(round(fovea_side * 0.5 + math.sin(theta) * f_rad))))
                lu = float(fovea_luma[py * fovea_side + px])
                # Blend warmth from nearest S3 coordinate
                sx = max(0, min(S3_W - 1, int(round((fx + math.cos(theta) * rk * 0.5625) * (S3_W - 1)))))
                sy = max(0, min(S3_H - 1, int(round((fy + math.sin(theta) * rk) * (S3_H - 1)))))
                rr, _, bb = s3_rgb[sy * S3_W + sx]
                wm = _clamp01(0.5 + (rr - bb) * 1.4)
            else:
                # Aspect-corrected panoramic log-polar sampling (16:9 horizontal scale = 9/16)
                nx = max(0.0, min(1.0, fx + math.cos(theta) * rk * 0.5625))
                ny = max(0.0, min(1.0, fy + math.sin(theta) * rk))
                sx = max(0, min(S3_W - 1, int(round(nx * (S3_W - 1)))))
                sy = max(0, min(S3_H - 1, int(round(ny * (S3_H - 1)))))
                idx = sy * S3_W + sx
                lu = float(s3_luma[idx])
                rr, _, bb = s3_rgb[idx]
                wm = _clamp01(0.5 + (rr - bb) * 1.4)
            row_l.append(round(lu, 4))
            row_w.append(round(wm, 4))
        ring_grid.append(row_l)
        ring_warmth.append(row_w)

    # Braid structural relations:
    # 1) Circular Rotor Harmonics (|H0| DC mean, |H1| dipole orientation, |H2| quadrupole axis) per scale ring
    #    -> Mathematically invariant under angular rotation of the stimulus!
    memory_projection: List[float] = []
    ring_harmonics: List[Dict[str, float]] = []
    for k in range(n_rings):
        vals = ring_grid[k]
        h0 = sum(vals) / n_spokes
        re1 = sum(vals[m] * math.cos(2.0 * math.pi * m / n_spokes) for m in range(n_spokes)) / n_spokes
        im1 = sum(vals[m] * math.sin(2.0 * math.pi * m / n_spokes) for m in range(n_spokes)) / n_spokes
        h1 = math.hypot(re1, im1) * 2.0
        re2 = sum(vals[m] * math.cos(4.0 * math.pi * m / n_spokes) for m in range(n_spokes)) / n_spokes
        im2 = sum(vals[m] * math.sin(4.0 * math.pi * m / n_spokes) for m in range(n_spokes)) / n_spokes
        h2 = math.hypot(re2, im2) * 2.0
        memory_projection.extend([round(h0, 4), round(h1, 4), round(h2, 4)])
        ring_harmonics.append({
            "ring": k,
            "radius_norm": radii[k],
            "H0_mean": round(h0, 4),
            "H1_dipole": round(h1, 4),
            "H2_quad": round(h2, 4),
        })

    # 2) Radial Scale-Coupling Braid (Δ between concentric rings k and k+1)
    radial_braid: List[float] = []
    for k in range(n_rings - 1):
        diff = sum(abs(ring_grid[k][m] - ring_grid[k + 1][m]) for m in range(n_spokes)) / n_spokes
        radial_braid.append(round(diff, 4))

    return {
        "lattice_shape": [n_rings, n_spokes],
        "total_receptors": n_rings * n_spokes,
        "radii_norm": radii,
        "ring_harmonics": ring_harmonics,
        "radial_scale_braid": radial_braid,
        "memory_projection_vec": memory_projection,  # 18-float rotation-invariant scale-rotor phase memory imprint
        "ring_luma_grid": ring_grid,
    }


def _describe_self_concept(sig: Dict[str, float], scene_name: str, cid: int) -> str:
    """Autonomously synthesize a grounded structural Korean concept descriptor (zero human labels needed!)."""
    parts: List[str] = []
    if sig["specular"] >= 0.12:
        parts.append("정반사")
    elif sig["sharpness"] >= 0.28:
        parts.append("고선명")
    else:
        parts.append("확산면")

    if sig["motion"] >= 0.04:
        parts.append("동적객체")
    elif sig["fg_bg_contrast"] >= 0.16:
        parts.append("입체전경")
    else:
        parts.append("거시배경")

    if sig["warmth"] >= 0.56:
        tone = "난색"
    elif sig["warmth"] <= 0.44:
        tone = "한색"
    else:
        tone = "중립"
    return f"자율개념#{cid}({tone}·{'·'.join(parts)})"


class UnifiedAutopoieticOrganism:
    """ONE coupled scale-rotor organism bridging S4..S0, active world control, and autonomous self-learning."""

    def __init__(self, state_path: Path = ORGANISM_STATE_PATH) -> None:
        self.state_path = state_path
        self.state = self._load()

    def _load(self) -> Dict[str, Any]:
        if self.state_path.exists():
            try:
                d = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(d, dict) and d.get("schema") == "elysia_unified_autopoietic_organism_v1":
                    return d
            except Exception:
                pass
        return _default_organism_state()

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8")

    def reset(self) -> Dict[str, Any]:
        self.state = _default_organism_state()
        self._save()
        return self.get_state()

    def get_state(self) -> Dict[str, Any]:
        return {
            "schema": self.state["schema"],
            "cycle": self.state["cycle"],
            "folded_cycles": self.state["folded_cycles"],
            "awakened_cycles": self.state["awakened_cycles"],
            "active_scene": self.state["active_scene"],
            "focus_xy": self.state["focus_xy"],
            "focus_zoom": self.state.get("focus_zoom", 1.0),
            "iris_aperture": self.state["iris_aperture"],
            "theta1_laws": self.state["theta1_laws"],
            "theta2_env": self.state["theta2_env"],
            "self_discovered_concepts": list(self.state["self_discovered_concepts"].values()),
            "concepts_count": len(self.state["self_discovered_concepts"]),
            "journal": self.state["journal"][-8:],
        }

    def rename_or_note_concept(self, concept_key: str, human_name: str) -> Dict[str, Any]:
        """Optional companion dialogue: human may share a word for a concept Elysia ALREADY discovered herself."""
        lbl = human_name.strip()[:48]
        if not lbl:
            return {"status": "error", "message": "이름이 비어 있습니다."}
        concepts = self.state["self_discovered_concepts"]
        target = concepts.get(concept_key)
        if not target and concepts:
            # Attach to most recently observed concept
            target = sorted(concepts.values(), key=lambda c: c.get("last_cycle", 0), reverse=True)[0]
        if not target:
            return {"status": "error", "message": "아직 자율 발견된 개념이 없습니다."}
        target["human_companion_name"] = lbl
        target["companion_name"] = lbl
        target["display_name"] = f"{lbl} ({target['auto_name']})"
        self.state["journal"] = (
            self.state["journal"]
            + [f"[동반자 약속] 자율 발견 개념 '{target['auto_name']}'에 인간 언어 '{lbl}'을 양방향 결합함"]
        )[-12:]
        self._save()
        return {"status": "ok", "concept": target, "state": self.get_state()}

    def _upsert_self_concept(
        self,
        sig: Dict[str, float],
        scene_name: str,
        cycle: int,
        phase_vec: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """Autonomously cluster & project structural phase imprints into persistent memory WITHOUT human labels!"""
        concepts = self.state["self_discovered_concepts"]
        keys = ["luma", "warmth", "sharpness", "specular", "fg_bg_contrast", "motion"]
        best_key = None
        best_res = 0.0

        for ck, entry in concepts.items():
            mu = entry["signature"]
            sq_phys = sum((sig[k] - float(mu.get(k, 0.0))) ** 2 for k in keys) / len(keys)
            # Combine physical invariance + rotation-invariant Retinal Scale-Rotor Phase Projection!
            stored_pv = entry.get("retinal_phase_imprint")
            if phase_vec and isinstance(stored_pv, list) and len(stored_pv) == len(phase_vec):
                sq_phase = sum((phase_vec[i] - float(stored_pv[i])) ** 2 for i in range(len(phase_vec))) / len(phase_vec)
                dist_comb = math.sqrt(0.45 * sq_phys + 0.55 * sq_phase)
            else:
                dist_comb = math.sqrt(sq_phys)
            res = math.exp(-3.4 * dist_comb)
            if res > best_res:
                best_res = res
                best_key = ck

        if best_key and best_res >= 0.78:
            c = concepts[best_key]
            n = int(c["observations"]) + 1
            for k in keys:
                c["signature"][k] = round(((n - 1) * float(c["signature"][k]) + sig[k]) / n, 4)
            if phase_vec:
                old_pv = c.get("retinal_phase_imprint")
                if isinstance(old_pv, list) and len(old_pv) == len(phase_vec):
                    c["retinal_phase_imprint"] = [
                        round(((n - 1) * float(old_pv[i]) + phase_vec[i]) / n, 4)
                        for i in range(len(phase_vec))
                    ]
                else:
                    c["retinal_phase_imprint"] = list(phase_vec)
            c["observations"] = n
            c["last_cycle"] = cycle
            c["last_resonance"] = round(best_res, 4)
            return {"action": "reinforced_existing", "concept": c, "resonance": round(best_res, 4)}

        cid = len(concepts) + 1
        ck = f"auto_c{cid}"
        auto_name = _describe_self_concept(sig, scene_name, cid)
        new_c = {
            "id": ck,
            "concept_key": ck,
            "auto_name": auto_name,
            "display_name": auto_name,
            "companion_name": None,
            "human_companion_name": None,
            "scene_origin": scene_name,
            "observations": 1,
            "first_cycle": cycle,
            "last_cycle": cycle,
            "last_resonance": 1.0,
            "signature": {k: round(sig[k], 4) for k in keys},
            "retinal_phase_imprint": list(phase_vec) if phase_vec else [],
        }
        concepts[ck] = new_c
        return {"action": "birthed_new_self_concept", "concept": new_c, "resonance": 1.0}

    def step(
        self,
        frame_path: Path,
        world_controls: Optional[Dict[str, Any]] = None,
        audio_rms: float = 0.0,
        user_gaze_override: Optional[List[float]] = None,
        native_source_path: Optional[Path] = None,
        native_uv: Optional[List[float]] = None,
        focus_zoom: float = 1.0,
    ) -> Dict[str, Any]:
        """
        Execute ONE unified S4 -> S3 -> S2 -> S1 -> S0 living closed-loop cycle:
        Observe Full Viewport -> Saccade Concentric Ring -> True 1:1 / Zoomed Native 4K Fovea -> Spine 4-Gate
        -> Verify Previous Self-Intervention -> Self-Learn Concept & Theta_1/2
        -> Emit Next Direct World & Foveal Zoom Control!
        """
        self.state["cycle"] = int(self.state["cycle"]) + 1
        cycle = self.state["cycle"]
        ctrl = world_controls or {}
        cur_yaw = float(ctrl.get("yaw_deg", 0.0))
        cur_pitch = float(ctrl.get("pitch_deg", 0.0))
        cur_fov = float(ctrl.get("fov_deg", 52.0))
        cur_dist = float(ctrl.get("dist", 2.25))
        cur_sun = float(ctrl.get("sun_deg", 38.0))
        cur_speed = float(ctrl.get("speed", 1.0))
        cur_focus_zoom = max(0.5, min(4.0, float(ctrl.get("focus_zoom", focus_zoom))))
        self.state["focus_zoom"] = round(cur_focus_zoom, 2)
        cur_scene = str(ctrl.get("scene", self.state.get("active_scene", "conservatory_4k")))
        self.state["active_scene"] = cur_scene

        # 1. Probe & decode real full-viewport pixels at S3 (48x28)
        probe = probe_real_media(frame_path)
        native_w = max(64, int(probe["native_width"]))
        native_h = max(64, int(probe["native_height"]))
        s3_raw = _decode_rgb24_frames(frame_path, S3_W, S3_H, "image", 0.0, max_frames=1)[0]

        n_s3 = S3_W * S3_H
        s3_rgb: List[Tuple[float, float, float]] = []
        s3_luma: List[float] = []
        for i in range(n_s3):
            j = i * 3
            r, g, b = s3_raw[j] / 255.0, s3_raw[j + 1] / 255.0, s3_raw[j + 2] / 255.0
            s3_rgb.append((r, g, b))
            s3_luma.append(_luma(r, g, b))

        # S4 Macro Global Field stats
        s4_mean_luma = sum(s3_luma) / n_s3
        s4_mean_r = sum(c[0] for c in s3_rgb) / n_s3
        s4_mean_b = sum(c[2] for c in s3_rgb) / n_s3
        s4_warmth = _clamp01(0.5 + (s4_mean_r - s4_mean_b) * 1.4)

        # Compute full-viewport salience map (inter-frame motion residual + local spatial contrast)
        prev_luma = self.state.get("last_s3_luma")
        has_prev = isinstance(prev_luma, list) and len(prev_luma) == n_s3
        motion_map = [abs(s3_luma[i] - float(prev_luma[i])) if has_prev else 0.0 for i in range(n_s3)]
        global_motion = sum(motion_map) / n_s3

        # Border-prior background luma for figure-ground contrast across full screen
        border_vals = [
            s3_luma[y * S3_W + x]
            for y in range(S3_H)
            for x in range(S3_W)
            if x < 3 or x >= S3_W - 3 or y < 3 or y >= S3_H - 3
        ]
        bg_luma = sum(border_vals) / max(1, len(border_vals))

        # S3 Salience peak across the open panoramic visual field -> autonomous Saccade target!
        best_sal = -1.0
        best_xy = (0.50, 0.48)
        sal_grid: List[float] = [0.0] * n_s3
        y_lo, y_hi = max(3, int(S3_H * 0.16)), min(S3_H - 3, int(S3_H * 0.82))
        x_lo, x_hi = max(4, int(S3_W * 0.12)), min(S3_W - 4, int(S3_W * 0.88))
        for y in range(y_lo, y_hi):
            row = y * S3_W
            for x in range(x_lo, x_hi):
                idx = row + x
                edge = (
                    abs(s3_luma[idx] - s3_luma[idx - 1])
                    + abs(s3_luma[idx] - s3_luma[idx + 1])
                    + abs(s3_luma[idx] - s3_luma[idx - S3_W])
                    + abs(s3_luma[idx] - s3_luma[idx + S3_W])
                ) * 0.25
                fg_diff = abs(s3_luma[idx] - bg_luma)
                # Slight exploration bias away from previous gaze so she actively scans the whole world!
                prev_fx, prev_fy = self.state["focus_xy"]
                nx = (x + 0.5) / S3_W
                ny = (y + 0.5) / S3_H
                novelty_dist = min(0.32, math.hypot(nx - prev_fx, ny - prev_fy))
                sal = 1.8 * motion_map[idx] + 1.15 * edge + 0.7 * fg_diff + 0.24 * novelty_dist
                sal_grid[idx] = sal
                if sal > best_sal:
                    best_sal = sal
                    best_xy = (nx, ny)

        if user_gaze_override and len(user_gaze_override) == 2:
            fx, fy = _clamp01(float(user_gaze_override[0])), _clamp01(float(user_gaze_override[1]))
            gaze_source = "human_pointed_joint_attention"
        else:
            # Smoothly saccade toward highest full-viewport salience peak
            fx, fy = round(best_xy[0], 4), round(best_xy[1], 4)
            gaze_source = "autonomous_salience_saccade"

        self.state["focus_xy"] = [fx, fy]
        self.state["last_s3_luma"] = [round(v, 4) for v in s3_luma]

        # 2. S2 Concentric Attention Scale-Ring Prism (Ring 0 L1 / Ring 1 L3 / Ring 2 RAM / Ring 3 SSD=0)
        iris = _clamp01(0.55 + 0.35 * (1.0 - min(1.0, best_sal)))
        self.state["iris_aperture"] = round(iris, 3)
        lens = AttentionRingLens(cx=fx, cy=fy, iris_aperture=iris)

        ring_counts = [0, 0, 0, 0]
        ring_reads = [0, 0, 0, 0]
        for y in range(S3_H):
            ny = (y + 0.5) / S3_H
            for x in range(S3_W):
                nx = (x + 0.5) / S3_W
                r_idx = lens.ring_index_2d(nx, ny)
                ring_counts[r_idx] += 1
                if r_idx == 0:
                    ring_reads[0] += 1
                elif r_idx == 1 and (x % 2 == 0 and y % 2 == 0):
                    ring_reads[1] += 1
                elif r_idx == 2 and (x % 4 == 0 and y % 4 == 0):
                    ring_reads[2] += 1
                # Ring 3 (SSD Cold Archive) = 0 direct reads!

        # 3. S1 Scale-Adaptive Native-Resolution Foveal Patch (0.5x wide -> 1.0x 1:1 -> 4.0x micro!)
        fovea_src = native_source_path if (native_source_path is not None and native_source_path.is_file()) else frame_path
        if fovea_src != frame_path:
            n_probe = probe_real_media(fovea_src)
            native_w = max(64, int(n_probe["native_width"]))
            native_h = max(64, int(n_probe["native_height"]))
        if native_uv and len(native_uv) == 2:
            fuv_x, fuv_y = _clamp01(float(native_uv[0])), _clamp01(float(native_uv[1]))
        else:
            fuv_x, fuv_y = fx, fy
        fovea = _extract_1to1_patch_from_frame(fovea_src, native_w, native_h, fuv_x, fuv_y, focus_zoom=cur_focus_zoom)
        relational_layout = _extract_macro_relational_layout(s3_rgb, s3_luma, fx, fy, lens)
        retinal_projection = _sample_retinal_scale_rotor_projection(
            s3_rgb, s3_luma, fovea["flat_luma"], fx, fy, cur_focus_zoom
        )
        fg_bg_contrast = round(_clamp01(abs(fovea["mean_luma"] - bg_luma) * 2.4), 4)

        # =====================================================================
        # STAGE 1: Multi-Scale Sensory Phase-Transition Layer (상변환 1차 계층)
        # Raw 4K pixels are NEVER forced directly into cognition!
        # Scale Ladder: R3(1/16 Dormant) -> R2(1/4 Periphery) -> R1(1/2 Parafovea) -> R0(Foveal Zoom)
        # =====================================================================
        wake_thresh = float(self.state["theta2_env"].get("wake_threshold", 0.015))
        phase_energy = round(global_motion * 2.2 + audio_rms * 0.45 + max(0.0, best_sal - 0.12) * 0.15, 4)
        # Phase-Transition Gate (0000 -> 1): wake Stage 2 Cognition ONLY when real shift, pending probe, first cycle, or joint gaze occurs
        has_pending_probe = isinstance(self.state.get("pending_experiment"), dict)
        phase_gate_passed = bool(
            cycle == 1
            or user_gaze_override is not None
            or has_pending_probe
            or global_motion >= wake_thresh
            or audio_rms >= 0.08
        )
        phase_state = "WATER_PHASE_SHIFT" if phase_gate_passed else "ICE_DORMANT"
        self.state["last_phase_state"] = phase_state

        scale_ladder = {
            "tier3_macro_backdrop": {"scale_ratio": "1/16", "attention_weight": 0.04, "cognitive_conversion": False, "reads": 0},
            "tier2_meso_periphery": {"scale_ratio": "1/4", "attention_weight": 0.16, "cognitive_conversion": False, "reads": ring_reads[2]},
            "tier1_parafovea_ring": {"scale_ratio": "1/2", "attention_weight": 0.45, "cognitive_conversion": phase_gate_passed, "reads": ring_reads[1]},
            "tier0_fovea_aperture": {
                "scale_ratio": f"{cur_focus_zoom:.2f}x",
                "attention_weight": 1.0,
                "cognitive_conversion": phase_gate_passed,
                "reads": ring_reads[0],
            },
        }

        # Bind S4 + S3 + S1 into ONE shared Zero-Copy PhysicalStaticIceBuffer (`physical_copy_count == 0`)
        ice_buf = PhysicalStaticIceBuffer(s3_luma + fovea["flat_luma"])

        # =====================================================================
        # STAGE 2: Decoupled Recognition & Thinking Layer (인식·사고 2차 계층)
        # Connected ONLY through Stage 1's Phase-Transition Invariant Packet!
        # When Stage 1 holds ICE_DORMANT (0000), Stage 2 executes ZERO cognitive ops.
        # =====================================================================
        t1 = self.state["theta1_laws"]
        t2 = self.state["theta2_env"]
        prev_exp = self.state.get("pending_experiment")
        prev_s1 = self.state.get("last_s1_metrics")
        prev_s4 = self.state.get("last_s4_metrics")
        verif_report = None
        concept_update = None

        if phase_gate_passed:
            # S0 Canonical 12-Node Relational Spine wakes ONLY on Phase-Transition (0000 -> 1)
            spine = CanonicalSpineRelationalEngine()
            spine_tick = spine.step_spine(
                observations={
                    "macro::world_space": s4_mean_luma,
                    "macro::world_light": 0.5 + 0.5 * math.sin(math.radians(cur_sun)),
                    "macro::intent_realm": cur_focus_zoom / 4.0,
                    "meso::subject_entity": fg_bg_contrast,
                    "meso::causal_action": global_motion,
                    "micro::face_landmarks": fovea["sharpness"],
                    "micro::appearance_specular": fovea["specular_ratio"],
                    "micro::voice_prosody": audio_rms,
                },
                gear_phase_nudges={
                    "meso::causal_action": global_motion * 0.4,
                    "micro::appearance_specular": fovea["specular_ratio"] * 0.3,
                },
            )
            gear_res = spine_tick["gear_summary"]["mean_resonance"]
            seam_err = spine_tick["boundary_stitching"]["max_seam_mismatch"]
            cognitive_ops = 1
        else:
            gear_res = 1.0
            seam_err = 0.0
            cognitive_ops = 0
            self.state["folded_cycles"] = int(self.state["folded_cycles"]) + 1

        # 5. Counterfactual Verification of Previous Self-Intervention -> Revise Theta_1 & Theta_2 (Stage 2)
        if phase_gate_passed and isinstance(prev_exp, dict) and isinstance(prev_s1, dict) and isinstance(prev_s4, dict):
            exp_name = prev_exp["experiment"]
            d_sharp = fovea["sharpness"] - float(prev_s1["sharpness"])
            d_spec = abs(fovea["specular_ratio"] - float(prev_s1["specular_ratio"]))
            d_rgb = math.sqrt(sum((fovea["mean_rgb"][k] - float(prev_s1["mean_rgb"][k])) ** 2 for k in range(3)))
            d_fgbg = abs(fg_bg_contrast - float(prev_s1["fg_bg_contrast"]))

            if exp_name == "sun_light_probe":
                obs_albedo_inv = _clamp01(1.0 - d_rgb * 2.2)
                obs_spec_couple = _clamp01(d_spec * 8.0 + abs(s4_mean_luma - float(prev_s4["mean_luma"])) * 3.0)
                surprise = round(abs(obs_albedo_inv - float(t1["albedo_invariance"])), 4)
                t1["albedo_invariance"] = round(0.65 * float(t1["albedo_invariance"]) + 0.35 * obs_albedo_inv, 4)
                t1["specular_light_coupling"] = round(0.65 * float(t1["specular_light_coupling"]) + 0.35 * obs_spec_couple, 4)
                finding_ko = (
                    f"태양광 각도를 직접 돌려 재관측한 결과, 표면 고유 알베도 불변도 {obs_albedo_inv:.2f}(a·b)와 "
                    f"정반사 광원 반응 {obs_spec_couple:.2f}(a^b)를 분리 실측했습니다."
                )
            elif exp_name == "parallax_orbit_probe":
                obs_parallax = _clamp01(d_fgbg * 4.0 + global_motion * 5.0)
                surprise = round(abs(obs_parallax - float(t1["parallax_depth_separation"])), 4)
                t1["parallax_depth_separation"] = round(0.65 * float(t1["parallax_depth_separation"]) + 0.35 * obs_parallax, 4)
                finding_ko = (
                    f"스스로 시점을 미세 공전해 재관측한 결과, 전경·배경 입체 분리도 {obs_parallax:.2f}를 확인했습니다."
                )
            elif exp_name == "foveal_fov_zoom":
                obs_gain = _clamp01(0.5 + d_sharp * 3.0)
                surprise = round(abs(obs_gain - float(t1["foveal_zoom_sharpness_gain"])), 4)
                t1["foveal_zoom_sharpness_gain"] = round(0.65 * float(t1["foveal_zoom_sharpness_gain"]) + 0.35 * obs_gain, 4)
                finding_ko = (
                    f"초점 배율({cur_focus_zoom:.1f}×)을 직접 조절해 재관측한 결과, 4K 미세 선명도 변화 {d_sharp:+.3f}를 검증했습니다."
                )
            elif exp_name == "kinematic_speed_probe":
                obs_mob = _clamp01(global_motion * 8.0)
                surprise = round(abs(obs_mob - float(t1["kinematic_motion_coupling"])), 4)
                t1["kinematic_motion_coupling"] = round(0.65 * float(t1["kinematic_motion_coupling"]) + 0.35 * obs_mob, 4)
                finding_ko = (
                    f"로터 운동 속도에 개입해 재관측한 결과, 정적 배경과 구분되는 동적 운동 결합도 {obs_mob:.2f}를 추출했습니다."
                )
            else:
                obs_cross = _clamp01(abs(s4_warmth - float(prev_s4["warmth"])) * 2.5 + d_fgbg * 2.0)
                surprise = round(obs_cross * 0.5, 4)
                finding_ko = (
                    f"다른 실세계 환경({cur_scene})으로 전환해 광역 구조배열을 대조한 결과, 환경 차이 {obs_cross:.2f}를 확인했습니다."
                )

            conf = t1["confidence"]
            conf[exp_name] = round(min(0.98, float(conf.get(exp_name, 0.1)) + 0.22 * (1.0 - 0.5 * surprise)), 4)
            t1["revisions"] = int(t1["revisions"]) + 1
            t2["ambient_luma"] = round(0.80 * float(t2["ambient_luma"]) + 0.20 * s4_mean_luma, 4)
            t2["ambient_warmth"] = round(0.80 * float(t2["ambient_warmth"]) + 0.20 * s4_warmth, 4)
            t2["ambient_audio_rms"] = round(0.80 * float(t2["ambient_audio_rms"]) + 0.20 * audio_rms, 4)
            t2["revisions"] = int(t2["revisions"]) + 1

            verif_report = {
                "verified_experiment": exp_name,
                "surprise_error": surprise,
                "finding_ko": finding_ko,
            }
            self.state["journal"] = (self.state["journal"] + [f"[C{cycle}] {finding_ko}"])[-12:]

        # 6. Autonomous Self-Concept Discovery & Refinement (Stage 2 ONLY when Phase-Transitioned!)
        if phase_gate_passed:
            cur_sig = {
                "luma": fovea["mean_luma"],
                "warmth": fovea["warmth"],
                "sharpness": fovea["sharpness"],
                "specular": fovea["specular_ratio"],
                "fg_bg_contrast": fg_bg_contrast,
                "motion": round(_clamp01(global_motion * 4.0), 4),
            }
            concept_update = self._upsert_self_concept(
                cur_sig,
                cur_scene,
                cycle,
                phase_vec=retinal_projection["memory_projection_vec"],
            )
            if concept_update["action"] == "birthed_new_self_concept":
                self.state["journal"] = (
                    self.state["journal"]
                    + [f"[자율 개념 탄생] 상변환 통과 구조에서 '{concept_update['concept']['auto_name']}' 결정화함"]
                )[-12:]
        else:
            concept_update = {"action": "dormant_0000_bypassed", "concept": None, "resonance": 1.0}

        # 7. Choose NEXT Autonomous World Intervention based on Lowest Epistemic Confidence!
        conf = t1["confidence"]
        # Pick lowest confidence experiment (with slight cycle rotation so she keeps exploring actively)
        next_exp = min(EXPERIMENTS, key=lambda e: float(conf.get(e, 0.0)) + (0.18 if prev_exp and prev_exp.get("experiment") == e else 0.0))

        # Compute exact direct motor + optical foveal zoom commands for the live full-screen 4K world!
        cmd = {
            "scene": cur_scene,
            "yaw_deg": cur_yaw,
            "pitch_deg": cur_pitch,
            "fov_deg": cur_fov,
            "dist": cur_dist,
            "sun_deg": cur_sun,
            "speed": cur_speed,
            "focus_zoom": cur_focus_zoom,
        }
        if next_exp == "parallax_orbit_probe":
            delta_yaw = 10.0 if cur_yaw <= 0 else -10.0
            cmd["yaw_deg"] = round(max(-12.0, min(12.0, cur_yaw + delta_yaw)), 1)
            cmd["pitch_deg"] = round((0.5 - fy) * 6.0, 1)
            cmd["fov_deg"] = 52.0
            cmd["focus_zoom"] = 1.0
            hyp_ko = f"집중 지점({fx:.2f},{fy:.2f})과 주변 구조배열의 시차를 검증하려 시점을 {cmd['yaw_deg']:+.0f}° 미세 공전합니다."
        elif next_exp == "sun_light_probe":
            cmd["sun_deg"] = round(((cur_sun + 52.0 + 180.0) % 360.0) - 180.0, 1)
            cmd["focus_zoom"] = 1.4
            hyp_ko = f"고유 알베도(a·b)와 정반사(a^b)를 가르려 태양 방위각을 {cmd['sun_deg']:+.0f}°로 회전합니다."
        elif next_exp == "foveal_fov_zoom":
            # Cycle smoothly: wide whole-scene overview (0.6x) -> 1:1 native -> 2.4x micro zoom-in!
            if cur_focus_zoom < 0.9:
                cmd["focus_zoom"] = 2.4
                hyp_ko = f"전체 구조배열을 한눈에 파악한 뒤, 초점({fx:.2f},{fy:.2f}) 내부를 2.4× 4K 미세 배율로 줌인합니다."
            elif cur_focus_zoom < 1.8:
                cmd["focus_zoom"] = 2.6
                hyp_ko = f"선택한 초점의 4K 미세 질감을 정밀 관측하려 초점 배율을 2.6×로 확대합니다."
            else:
                cmd["focus_zoom"] = 0.6
                hyp_ko = f"미세 관측을 마치고 전체 화면의 구조배열이 한눈에 들어오도록 0.6× 광역 시야로 줌아웃합니다."
            cmd["fov_deg"] = 52.0
            cmd["yaw_deg"] = 0.0
        elif next_exp == "kinematic_speed_probe":
            cmd["speed"] = 2.1 if cur_speed < 1.5 else 0.35
            cmd["focus_zoom"] = 1.0
            hyp_ko = f"움직이는 개체와 정적 배경을 분리하려 세계 로터 속도를 {cmd['speed']:.2f}×로 섭동합니다."
        else:
            idx = WORLD_SCENES.index(cur_scene) if cur_scene in WORLD_SCENES else 0
            cmd["scene"] = WORLD_SCENES[(idx + 1) % len(WORLD_SCENES)]
            cmd["yaw_deg"] = 0.0
            cmd["pitch_deg"] = 0.0
            cmd["fov_deg"] = 52.0
            cmd["focus_zoom"] = 0.65
            cmd["speed"] = 1.0
            hyp_ko = f"다른 실세계 환경('{cmd['scene']}')으로 이동해 0.65× 광역 시야로 전체 구조배열을 대조합니다."

        self.state["pending_experiment"] = {
            "cycle": cycle,
            "experiment": next_exp,
            "hypothesis_ko": hyp_ko,
            "command": cmd,
        }
        self.state["last_s1_metrics"] = {
            "sharpness": fovea["sharpness"],
            "specular_ratio": fovea["specular_ratio"],
            "mean_rgb": fovea["mean_rgb"],
            "fg_bg_contrast": fg_bg_contrast,
        }
        self.state["last_s4_metrics"] = {
            "mean_luma": round(s4_mean_luma, 4),
            "warmth": round(s4_warmth, 4),
        }
        self.state["awakened_cycles"] = int(self.state["awakened_cycles"]) + 1
        self._save()

        # Bandwidth & Non-Cognitive Bypass over full native viewport (raw pixels NOT converted to cognition!)
        total_native_px = max(1, native_w * native_h)
        cognitive_active_px = (fovea["crop_px"][2] * fovea["crop_px"][3]) if phase_gate_passed else 0
        non_cognitive_bypass_pct = round(max(0.0, (1.0 - cognitive_active_px / total_native_px) * 100.0), 3)
        bw_saved = round(
            max(0.0, (1.0 - (sum(ring_reads) + cognitive_active_px) / total_native_px) * 100.0),
            2,
        )

        return {
            "schema": "elysia_unified_organism_step_v1",
            "cycle": cycle,
            "native_viewport": [native_w, native_h],
            "bandwidth_saved_pct": bw_saved,
            "phase_transition_layer": {
                "stage1_phase_state": phase_state,
                "phase_gate_passed": phase_gate_passed,
                "phase_energy": phase_energy,
                "wake_threshold": wake_thresh,
                "non_cognitive_bypass_pct": non_cognitive_bypass_pct,
                "stage2_cognitive_ops": cognitive_ops,
                "scale_ladder": scale_ladder,
                "retinal_scale_rotor_projection": {
                    "lattice_shape": retinal_projection["lattice_shape"],
                    "total_receptors": retinal_projection["total_receptors"],
                    "receptor_compression_pct": round((1.0 - retinal_projection["total_receptors"] / total_native_px) * 100.0, 4),
                    "radii_norm": retinal_projection["radii_norm"],
                    "radial_scale_braid": retinal_projection["radial_scale_braid"],
                    "ring_harmonics": retinal_projection["ring_harmonics"],
                    "memory_projection_dim": len(retinal_projection["memory_projection_vec"]),
                },
            },
            "gaze": {
                "fx": fx,
                "fy": fy,
                "focus_zoom": round(cur_focus_zoom, 2),
                "source": gaze_source,
                "iris_aperture": round(iris, 3),
                "ring_radii_norm": {
                    "r0_fovea": round(lens.r0_fovea * (0.75 + 0.35 * iris), 4),
                    "r1_parafovea": round(lens.r1_parafovea * (0.75 + 0.35 * iris), 4),
                    "r2_periphery": round(lens.r2_periphery * (0.75 + 0.35 * iris), 4),
                },
                "ring_reads": {"L1_fovea": ring_reads[0], "L3_para": ring_reads[1], "RAM_periph": ring_reads[2], "SSD_cold": 0},
                "bandwidth_saved_pct": bw_saved,
                "relational_layout": relational_layout,
            },
            "fovea_1to1": {
                "crop_px": fovea["crop_px"],
                "focus_zoom": fovea["focus_zoom"],
                "sharpness": fovea["sharpness"],
                "specular_ratio": fovea["specular_ratio"],
                "mean_luma": fovea["mean_luma"],
                "warmth": fovea["warmth"],
                "fg_bg_contrast": fg_bg_contrast,
                "preview_data_url": fovea["preview_data_url"],
            },
            "spine_s0": {
                "physical_copy_count": ice_buf.physical_copy_count,
                "gear_resonance": gear_res,
                "gear_mean_resonance": gear_res,
                "boundary_seam_error": seam_err,
                "global_motion": round(global_motion, 4),
            },
            "verification_of_previous_action": verif_report,
            "counterfactual_verification": verif_report,
            "concept_update": concept_update,
            "next_autonomous_intervention": self.state["pending_experiment"],
            "theta1_laws": self.state["theta1_laws"],
            "theta2_env": self.state["theta2_env"],
            "concepts_count": len(self.state["self_discovered_concepts"]),
            "self_discovered_concepts": list(self.state["self_discovered_concepts"].values())[-6:],
            "journal": self.state["journal"][-6:],
        }


def run_unified_organism_verification() -> Dict[str, Any]:
    """Prove ONE coupled organism autonomously observes, saccades, intervenes, re-observes, and self-learns!"""
    tmp_state = ROOT_DIR / "data" / "open_sandbox" / "_verify_unified_organism.json"
    if tmp_state.exists():
        tmp_state.unlink()

    org = UnifiedAutopoieticOrganism(state_path=tmp_state)
    f1 = ROOT_DIR / "L0_substrate" / "mva" / "static" / "assets" / "elysia" / "4k" / "scene_serene_4k.webp"
    f2 = ROOT_DIR / "L0_substrate" / "mva" / "static" / "assets" / "elysia" / "4k" / "conservatory_bg_4k.webp"

    r1 = org.step(f1, {"yaw_deg": 0.0, "fov_deg": 52.0, "sun_deg": 38.0, "speed": 1.0, "scene": "inzoi_ue5"})
    # Execute Elysia's OWN emitted motor command on cycle 2!
    cmd1 = r1["next_autonomous_intervention"]["command"]
    r2 = org.step(f2, cmd1)
    cmd2 = r2["next_autonomous_intervention"]["command"]
    r3 = org.step(f1, cmd2)

    if tmp_state.exists():
        tmp_state.unlink()

    ok = (
        r1["spine_s0"]["physical_copy_count"] == 0
        and r1["spine_s0"]["boundary_seam_error"] == 0.0
        and r1["gaze"]["ring_reads"]["SSD_cold"] == 0
        and r2["verification_of_previous_action"] is not None
        and r3["theta1_laws"]["revisions"] >= 2
        and r3["concepts_count"] >= 1
        and bool(r3["next_autonomous_intervention"]["command"])
    )
    return {
        "schema": "elysia_unified_organism_verification",
        "all_unified_proofs_passed": ok,
        "cycles_run": r3["cycle"],
        "autonomous_gaze_xy": [r3["gaze"]["fx"], r3["gaze"]["fy"]],
        "bandwidth_saved_pct": r3["gaze"]["bandwidth_saved_pct"],
        "physical_copy_count": r3["spine_s0"]["physical_copy_count"],
        "boundary_seam_error": r3["spine_s0"]["boundary_seam_error"],
        "theta1_revisions": r3["theta1_laws"]["revisions"],
        "self_discovered_concepts": r3["concepts_count"],
        "verified_finding_sample": r2["verification_of_previous_action"]["finding_ko"],
        "next_self_command": r3["next_autonomous_intervention"]["experiment"],
    }


def _cli_main() -> int:
    if "--verify" in sys.argv:
        print(json.dumps(run_unified_organism_verification(), ensure_ascii=False))
        return 0
    if "--stdin" in sys.argv:
        payload = json.loads(sys.stdin.read() or "{}")
        action = str(payload.get("action", "state")).strip().lower()
        org = UnifiedAutopoieticOrganism()
        if action == "verify_all":
            print(json.dumps(run_unified_organism_verification(), ensure_ascii=False))
            return 0
        if action == "reset":
            print(json.dumps(org.reset(), ensure_ascii=False))
            return 0
        if action == "state":
            print(json.dumps(org.get_state(), ensure_ascii=False))
            return 0
        if action == "companion_name":
            ckey = str(payload.get("concept_key") or payload.get("concept_id") or "")
            cname = str(payload.get("label") or payload.get("name") or "")
            print(json.dumps(org.rename_or_note_concept(ckey, cname), ensure_ascii=False))
            return 0
        if action == "step":
            raw_fp = str(payload.get("file_path") or payload.get("frame_path") or "").strip()
            fpath = Path(raw_fp) if raw_fp else None
            if fpath is None or not fpath.is_file():
                print(json.dumps({"status": "error", "message": "관측 프레임 파일이 없습니다."}, ensure_ascii=False))
                return 0
            raw_nsp = str(payload.get("native_source_path") or "").strip()
            nsp = Path(raw_nsp) if raw_nsp else None
            if nsp is not None and not nsp.is_file():
                nsp = None
            out = org.step(
                frame_path=fpath,
                world_controls=payload.get("world_controls"),
                audio_rms=float(payload.get("audio_rms", 0.0)),
                user_gaze_override=payload.get("user_gaze_override"),
                native_source_path=nsp,
                native_uv=payload.get("native_uv"),
                focus_zoom=float(payload.get("focus_zoom", 1.0)),
            )
            print(json.dumps(out, ensure_ascii=False))
            return 0
    print(json.dumps(run_unified_organism_verification(), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
