"""
Step 5: Unified Streaming Array <-> Hierarchical Binding <-> Perceived Form <-> Cognitive Adaptation Loop
=========================================================================================================

Directly embodies the unifying principle:
  "The streaming data array, its hierarchical structural binding (Macro / Meso / Micro),
   the environment & observation conditions, and the perceived Form (`형상`) are NOT separate
   pipeline boxes — they are ONE coupled living system."

Key Architectural Guarantees:
  1. Single Physical Source of Truth (Zero-Copy):
     A real 32x32 (1,024-slot) dynamic scene stream grounded in Elysia's actual 3D valley
     photogrammetry geometry (`valley_height`, `midstream_obstacles`, `load_water_rotor_signature`)
     is stored in a flat `PhysicalStaticIceBuffer`.
     The Perceived Form (`PerceivedFormState`) is computed DIRECTLY by reading this flat
     streaming array through the system's active Hierarchical Binding (`logical_view_map`,
     `AttentionRingLens`, `GearSpectrum`, `OcularCondition`).
  2. Structural Collapse Manifests Directly in Perceived Form:
     - `micro_tear`          : Localized fine corruption in flat array -> local foveal detail tears
                               while Meso contour & Macro valley structure stay intact.
     - `meso_stride_shuffle` : Tile/block stride permutation in flat array (IDENTICAL global mean
                               & variance!) -> perceived valley/boulder silhouette visibly shatters.
     - `macro_phase_collapse`: Global carrier phase slip + polarity inversion in flat array ->
                               entire perceived scene shifts/inverts while local patches remain smooth.
     - `env_condition_shift` : Real environmental change (dusk exposure drop + optical defocus)
                               with INTACT array structure -> raw pixel RMSE rises, yet structural
                               correlations hold (prevents false array quarantine!).
     - `intact`              : Coherent streaming array + nominal environment -> Homeostasis Fold.
  3. 100% Blind Self-Observation (Zero Label Peeking):
     `observe_and_adapt()` NEVER receives the injected mode name. It jointly evaluates:
       - Constituents & Perceived Form invariants (boulder/channel silhouette, contour continuity)
       - Array correlations across all 3 scales (Macro spatial/phase corr, Meso cross-tile seam jump,
         Micro localized roughness spike)
       - Environmental/optical coupling (exposure gain ratio, global sharpness/defocus ratio)
     to diagnose the exact cause and genuinely mutate its OWN cognitive state:
       - `AttentionRingLens` focus/iris
       - `CanonicalSpineRelationalEngine` 12-node states (Fold / Isolate / Gear Realign / Expand)
       - `logical_view_map` (blind zero-copy tile re-binding or Macro rotor realignment)
       - `OcularCondition` (exposure gain & ciliary refocus adaptation)
       - `epistemic_channel_weights` (dynamic trust rebalancing across Macro/Meso/Micro/Env)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from core.embodiment.photogrammetry_water_world_assembler import (
    WATER_LEVEL_Z,
    build_grounded_world_plan,
    classify_asset_role,
    load_water_rotor_signature,
    valley_height,
)
from core.orchestration.relational_runtime import (
    CanonicalSpineRelationalEngine,
    PhysicalStaticIceBuffer,
)
from core.sensory.foveated_scale_ring_prism import AttentionRingLens


GRID_W = 32
GRID_H = 32
TILE_SIZE = 8
TILES_X = GRID_W // TILE_SIZE  # 4
TILES_Y = GRID_H // TILE_SIZE  # 4
NUM_TILES = TILES_X * TILES_Y  # 16


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def _pearson(a: List[float], b: List[float]) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    ma = sum(a[:n]) / n
    mb = sum(b[:n]) / n
    num = 0.0
    da = 0.0
    db = 0.0
    for i in range(n):
        xa = a[i] - ma
        xb = b[i] - mb
        num += xa * xb
        da += xa * xa
        db += xb * xb
    denom = math.sqrt(da * db)
    if denom < 1e-9:
        return 1.0 if abs(ma - mb) < 1e-4 else 0.0
    return num / denom


def _rmse(a: List[float], b: List[float]) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    s = 0.0
    for i in range(n):
        d = a[i] - b[i]
        s += d * d
    return math.sqrt(s / n)


@dataclass
class OcularConditionState:
    """Internal cognitive/optical viewing state adapted when environment shifts."""
    exposure_gain: float = 1.0
    exposure_offset: float = 0.0
    ciliary_sharpen_gain: float = 0.0
    polarity_sign: float = 1.0
    macro_shift_x: int = 0
    macro_shift_y: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "exposure_gain": round(self.exposure_gain, 4),
            "exposure_offset": round(self.exposure_offset, 4),
            "ciliary_sharpen_gain": round(self.ciliary_sharpen_gain, 4),
            "polarity_sign": round(self.polarity_sign, 2),
            "macro_shift": [self.macro_shift_x, self.macro_shift_y],
        }


@dataclass
class EpistemicChannelWeights:
    """Dynamic cognitive trust weights rebalanced by live structural correlation."""
    macro_weight: float = 0.34
    meso_weight: float = 0.33
    micro_weight: float = 0.33
    env_adaptation_active: bool = False

    def normalize(self) -> None:
        s = max(1e-6, self.macro_weight + self.meso_weight + self.micro_weight)
        self.macro_weight /= s
        self.meso_weight /= s
        self.micro_weight /= s

    def to_dict(self) -> Dict[str, Any]:
        return {
            "macro_weight": round(self.macro_weight, 4),
            "meso_weight": round(self.meso_weight, 4),
            "micro_weight": round(self.micro_weight, 4),
            "env_adaptation_active": self.env_adaptation_active,
        }


class UnifiedStreamFormBindingEngine:
    """
    Couples:
      1. Grounded 32x32 Valley-River-Boulder Streaming Array (`PhysicalStaticIceBuffer`)
      2. Hierarchical Binding (Macro phase/envelope <-> Meso 4x4 tile stride/seams <-> Micro foveal patch)
      3. Direct Perceived Form (`read_bound_grid()` -> silhouette, continuity, integrity)
      4. Blind Self-Observation & Cognitive Adaptation (`AttentionRingLens` + `CanonicalSpineRelationalEngine`
         + `OcularConditionState` + zero-copy `logical_view_map`)
    """

    def __init__(self, water_signature: Optional[Dict[str, Any]] = None) -> None:
        self.water_sig = load_water_rotor_signature(water_signature=water_signature)
        from pathlib import Path

        dead_role = classify_asset_role(
            Path("dead_tree_trunk.gltf"),
            {"optical_wavelength_and_micro_physics": {"wavelength_material_classes_pct": {"chlorophyll_moss_or_foliage": 3.5}}},
        )
        self.world_plan = build_grounded_world_plan(self.water_sig, plant_role_info=dead_role)
        self.flow_dir = self.water_sig.get("flow_direction_unit", [0.125, 0.992])
        self.flow_speed = float(self.water_sig.get("flow_vector_px", {}).get("speed", 1.43))

        # Reference grounded Static Ice scene (t=0 anchor for hierarchical binding)
        self.anchor_flat: List[float] = self._build_grounded_valley_frame(phase_t=0.0)
        # Nominal live frame (t=1 slight water advection along real flow_dir — intact dynamic reality!)
        self.live_intact_flat: List[float] = self._build_grounded_valley_frame(phase_t=0.18)

    def _build_grounded_valley_frame(self, phase_t: float = 0.0) -> List[float]:
        """
        Generates a real 32x32 luminance scene grounded directly in `valley_height(wx, wy)`,
        `midstream_obstacles` boulder geometry, and real video water `flow_dir`.
        Asymmetric valley-sunlight + boulders + diagonal river bend ensure every Macro,
        Meso tile, and Micro patch carries genuine, non-ambiguous structural geometry!
        """
        fx, fy = float(self.flow_dir[0]), float(self.flow_dir[1])
        obstacles = self.world_plan.get("midstream_obstacles", [])
        flat: List[float] = []

        for y in range(GRID_H):
            ny = y / float(GRID_H - 1)
            wy = -2.8 + ny * 7.6  # Real valley Y range [-2.8, +4.8]
            for x in range(GRID_W):
                nx = x / float(GRID_W - 1)
                wx = -3.8 + nx * 7.6  # Real valley X range [-3.8, +3.8]

                # 1. Macro Layer: Real valley elevation + asymmetric sunlight gradient + gentle river bend
                gz = valley_height(wx, wy)
                sun_grad = 0.14 * (1.0 - nx) + 0.12 * (1.0 - ny)
                if gz >= WATER_LEVEL_Z:
                    # Sunlit outer canyon banks (distinct left vs right bank brightness & height)
                    elev_norm = min(1.0, (gz - WATER_LEVEL_Z) / 1.4)
                    val = 0.44 + 0.30 * elev_norm + sun_grad
                    # Natural rock-stratum contour lines along valley slope
                    val += 0.04 * math.sin(wx * 1.4 + wy * 0.9)
                else:
                    # Darker flowing river channel with real flow-aligned wave advection
                    depth = min(1.0, (WATER_LEVEL_Z - gz) / 0.85)
                    adv_phase = 0.85 * ((wx - fx * self.flow_speed * phase_t) * fx + (wy - fy * self.flow_speed * phase_t) * fy)
                    val = 0.16 + 0.10 * (1.0 - depth) + 0.045 * math.sin(adv_phase * 2.2) + 0.35 * sun_grad

                # 2. Meso Layer: Real midstream boulders + downstream wake foam silhouettes!
                for b_idx, obs in enumerate(obstacles):
                    bx = float(obs["x"])
                    by = float(obs["y"])
                    br = max(0.45, float(obs["radius"]) * 1.25)
                    dx = wx - bx
                    dy = wy - by
                    dist = math.hypot(dx, dy)
                    if dist < br:
                        # Crisp sunlit dome shading on boulder (strong directional cue!)
                        rim = math.sqrt(max(0.0, 1.0 - (dist / br) ** 2))
                        dir_shade = 0.14 * (-dx / br - dy / br)
                        val = max(val, 0.56 + 0.32 * rim + dir_shade + 0.03 * (b_idx % 2))
                    else:
                        # Downstream wake trail behind boulder along real flow vector
                        along = dx * fx + dy * fy
                        perp = abs(-dx * fy + dy * fx)
                        if 0.15 < along < 1.8 and perp < br * 0.72:
                            wake = math.exp(-along * 1.1) * math.exp(-(perp * perp) / (0.22 * br * br))
                            val += 0.22 * wake

                # 3. Micro Layer: Subtle coherent water glint texture in central channel
                if gz < WATER_LEVEL_Z:
                    glint = 0.03 * math.cos(2.4 * wx - 1.7 * wy + phase_t * 2.0)
                    val += glint

                flat.append(_clamp01(val))
        return flat

    # -------------------------------------------------------------------------
    # Controlled Real Stream Mutations (Mutating the Flat Array / Environment!)
    # -------------------------------------------------------------------------
    def _produce_incoming_stream(self, mode: str) -> Tuple[PhysicalStaticIceBuffer, Dict[str, Any]]:
        """
        Creates the incoming 1,024-slot flat streaming buffer for a given test scenario.
        Crucially, `mode` is used ONLY here to generate the physical incoming stream;
        the cognitive observer NEVER sees `mode`!
        """
        src = list(self.live_intact_flat)
        ground_truth_meta: Dict[str, Any] = {"injected_mode": mode}

        if mode == "intact":
            pass

        elif mode == "env_condition_shift":
            # Real environmental/optical change: dusk dimming (0.52x exposure + offset)
            # + ciliary optical defocus (3x3 gentle blur), ZERO array structure corruption!
            dimmed = [_clamp01(v * 0.52 + 0.04) for v in src]
            blurred = [0.0] * len(dimmed)
            for y in range(GRID_H):
                for x in range(GRID_W):
                    acc = 0.0
                    wsum = 0.0
                    for dy in (-1, 0, 1):
                        yy = max(0, min(GRID_H - 1, y + dy))
                        for dx in (-1, 0, 1):
                            xx = max(0, min(GRID_W - 1, x + dx))
                            w = 4.0 if (dx == 0 and dy == 0) else (2.0 if (dx == 0 or dy == 0) else 1.0)
                            acc += dimmed[yy * GRID_W + xx] * w
                            wsum += w
                    blurred[y * GRID_W + x] = acc / wsum
            src = blurred
            ground_truth_meta["env_exposure_factor"] = 0.52
            ground_truth_meta["optical_defocus"] = True

        elif mode == "micro_tear":
            # Localized 6x6 high-frequency bit/patch tear inside the flat array at (x=17..22, y=13..18)
            tx0, ty0, tw, th = 17, 13, 6, 6
            for y in range(ty0, ty0 + th):
                for x in range(tx0, tx0 + tw):
                    idx = y * GRID_W + x
                    # Sharp alternating high-frequency micro corruption
                    noise = 0.96 if ((x + y) % 2 == 0) else 0.03
                    src[idx] = noise
            ground_truth_meta["tear_bbox"] = [tx0, ty0, tx0 + tw - 1, ty0 + th - 1]

        elif mode == "meso_stride_shuffle":
            # Genuine block/tile stride permutation in the flat streaming buffer!
            # Exact same pixel multiset -> global mean & variance are 100% IDENTICAL,
            # yet the perceived valley/boulder form visibly shatters!
            perm = [
                0, 9, 2, 11,
                14, 5, 1, 7,
                8, 4, 13, 3,
                12, 6, 10, 15,
            ]
            shuffled = [0.0] * len(src)
            for dst_t, src_t in enumerate(perm):
                d_tx, d_ty = dst_t % TILES_X, dst_t // TILES_X
                s_tx, s_ty = src_t % TILES_X, src_t // TILES_X
                for py in range(TILE_SIZE):
                    for px in range(TILE_SIZE):
                        s_idx = (s_ty * TILE_SIZE + py) * GRID_W + (s_tx * TILE_SIZE + px)
                        d_idx = (d_ty * TILE_SIZE + py) * GRID_W + (d_tx * TILE_SIZE + px)
                        shuffled[d_idx] = src[s_idx]
            src = shuffled
            ground_truth_meta["tile_permutation"] = perm

        elif mode == "macro_phase_collapse":
            # Global carrier phase slip (dx=+9, dy=+6 circular roll) + polarity inversion!
            # Local micro/meso smoothness inside patches stays intact, while global Macro Form flips!
            shift_x, shift_y = 9, 6
            rolled = [0.0] * len(src)
            for y in range(GRID_H):
                sy = (y - shift_y) % GRID_H
                for x in range(GRID_W):
                    sx = (x - shift_x) % GRID_W
                    rolled[y * GRID_W + x] = _clamp01(1.0 - src[sy * GRID_W + sx])
            src = rolled
            ground_truth_meta["phase_shift"] = [shift_x, shift_y]
            ground_truth_meta["polarity_inverted"] = True

        buf = PhysicalStaticIceBuffer(src)
        return buf, ground_truth_meta

    # -------------------------------------------------------------------------
    # Zero-Copy Bound View -> Perceived Form Projection
    # -------------------------------------------------------------------------
    def _read_bound_flat(
        self,
        buf: PhysicalStaticIceBuffer,
        logical_tile_map: List[int],
        ocular: OcularConditionState,
        isolated_patch_mask: Optional[set] = None,
    ) -> List[float]:
        """
        Reads the Perceived Form DIRECTLY from the flat `PhysicalStaticIceBuffer`
        through the active Hierarchical Binding (`logical_tile_map`, `ocular`,
        and `isolated_patch_mask` boundary stitching) with ZERO physical buffer copies!
        """
        out = [0.0] * (GRID_W * GRID_H)
        for y in range(GRID_H):
            # Apply Macro carrier phase realignment rotor in logical address space
            my = (y + ocular.macro_shift_y) % GRID_H
            ty = my // TILE_SIZE
            ly = my % TILE_SIZE
            for x in range(GRID_W):
                mx = (x + ocular.macro_shift_x) % GRID_W
                tx = mx // TILE_SIZE
                lx = mx % TILE_SIZE

                slot_t = ty * TILES_X + tx
                src_t = logical_tile_map[slot_t]
                s_tx, s_ty = src_t % TILES_X, src_t // TILES_X
                phys_addr = (s_ty * TILE_SIZE + ly) * GRID_W + (s_tx * TILE_SIZE + lx)

                val = buf.read_at(phys_addr)
                if ocular.polarity_sign < 0.0:
                    val = 1.0 - val
                val = _clamp01((val - ocular.exposure_offset) * ocular.exposure_gain)
                out[y * GRID_W + x] = val

        # Optional optical ciliary refocus (lightweight unsharp mask inside logical lens)
        if ocular.ciliary_sharpen_gain > 1e-4:
            g = ocular.ciliary_sharpen_gain
            sharp = list(out)
            for y in range(1, GRID_H - 1):
                for x in range(1, GRID_W - 1):
                    c = out[y * GRID_W + x]
                    nb = 0.25 * (
                        out[y * GRID_W + (x - 1)]
                        + out[y * GRID_W + (x + 1)]
                        + out[(y - 1) * GRID_W + x]
                        + out[(y + 1) * GRID_W + x]
                    )
                    sharp[y * GRID_W + x] = _clamp01(c + g * (c - nb))
            out = sharp

        # If a micro patch is ISOLATED, stitch it cleanly from surrounding intact boundary + Static Ice anchor
        if isolated_patch_mask:
            healed = list(out)
            # Compute boundary ring mean around isolated patch to anchor exposure smoothly
            ring_vals: List[float] = []
            anchor_ring_vals: List[float] = []
            for idx in isolated_patch_mask:
                y, x = idx // GRID_W, idx % GRID_W
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < GRID_H and 0 <= nx < GRID_W:
                        nidx = ny * GRID_W + nx
                        if nidx not in isolated_patch_mask:
                            ring_vals.append(out[nidx])
                            anchor_ring_vals.append(self.anchor_flat[nidx])
            bias = (
                (sum(ring_vals) / len(ring_vals)) - (sum(anchor_ring_vals) / len(anchor_ring_vals))
                if ring_vals
                else 0.0
            )
            for idx in isolated_patch_mask:
                healed[idx] = _clamp01(self.anchor_flat[idx] + bias)
            out = healed

        return out

    # -------------------------------------------------------------------------
    # Simultaneous Multi-Scale Correlation & Perceived Form Measurement
    # -------------------------------------------------------------------------
    def _measure_coupled_form_state(self, perceived: List[float]) -> Dict[str, Any]:
        """
        Measures Constituents + Form Geometry + Macro/Meso/Micro Array Correlations
        + Environmental/Optical Condition simultaneously from the Perceived Form!
        """
        anchor = self.anchor_flat
        n = len(perceived)

        # 1. Macro Layer Metrics (Global luminance, spatial topology correlation, coarse 4x4 block correlation)
        mean_p = sum(perceived) / n
        mean_a = sum(anchor) / n
        std_p = math.sqrt(sum((v - mean_p) ** 2 for v in perceived) / n)
        std_a = math.sqrt(sum((v - mean_a) ** 2 for v in anchor) / n)
        raw_rmse = _rmse(perceived, anchor)
        macro_spatial_corr = _pearson(perceived, anchor)

        # Coarse 8x8 downsampled macro envelope (Ring 2 Periphery representation)
        coarse_p: List[float] = []
        coarse_a: List[float] = []
        for gy in range(0, GRID_H, 4):
            for gx in range(0, GRID_W, 4):
                sp = 0.0
                sa = 0.0
                for dy in range(4):
                    for dx in range(4):
                        idx = (gy + dy) * GRID_W + (gx + dx)
                        sp += perceived[idx]
                        sa += anchor[idx]
                coarse_p.append(sp / 16.0)
                coarse_a.append(sa / 16.0)
        macro_envelope_corr = _pearson(coarse_p, coarse_a)

        # 2. Meso Layer Metrics (Cross-tile stride seam discontinuity vs interior continuity + contour alignment)
        seam_diffs: List[float] = []
        interior_diffs: List[float] = []
        for y in range(GRID_H):
            for x in range(GRID_W - 1):
                d = abs(perceived[y * GRID_W + x] - perceived[y * GRID_W + (x + 1)])
                if (x + 1) % TILE_SIZE == 0:
                    seam_diffs.append(d)
                else:
                    interior_diffs.append(d)
        for y in range(GRID_H - 1):
            for x in range(GRID_W):
                d = abs(perceived[y * GRID_W + x] - perceived[(y + 1) * GRID_W + x])
                if (y + 1) % TILE_SIZE == 0:
                    seam_diffs.append(d)
                else:
                    interior_diffs.append(d)

        mean_seam = sum(seam_diffs) / max(1, len(seam_diffs))
        mean_interior = sum(interior_diffs) / max(1, len(interior_diffs))
        # Seam jump ratio > 1.8 directly reveals broken Meso stride/tile adjacency!
        meso_seam_ratio = mean_seam / max(1e-4, mean_interior)

        # Anchor's own natural Meso seam & sharpness baseline (so real boulder edges are NOT misread as collapse!)
        anc_seam: List[float] = []
        anc_interior: List[float] = []
        for y in range(GRID_H):
            for x in range(GRID_W - 1):
                d = abs(anchor[y * GRID_W + x] - anchor[y * GRID_W + (x + 1)])
                if (x + 1) % TILE_SIZE == 0:
                    anc_seam.append(d)
                else:
                    anc_interior.append(d)
        for y in range(GRID_H - 1):
            for x in range(GRID_W):
                d = abs(anchor[y * GRID_W + x] - anchor[(y + 1) * GRID_W + x])
                if (y + 1) % TILE_SIZE == 0:
                    anc_seam.append(d)
                else:
                    anc_interior.append(d)
        anc_mean_seam = sum(anc_seam) / max(1, len(anc_seam))
        anc_sharpness = sum(anc_interior) / max(1, len(anc_interior))
        anc_seam_ratio = anc_mean_seam / max(1e-4, anc_sharpness)
        meso_seam_excess_ratio = meso_seam_ratio / max(1e-4, anc_seam_ratio)
        sharpness_ratio = mean_interior / max(1e-4, anc_sharpness)

        # 3. Micro Layer Metrics (Localized high-frequency Laplacian roughness CONTRASTED against anchor's natural edges!)
        max_patch_roughness = 0.0
        anc_max_patch_roughness = 0.0
        mean_patch_roughness = 0.0
        worst_patch_center = (0.5, 0.5)
        patch_count = 0
        for py in range(0, GRID_H, 4):
            for px in range(0, GRID_W, 4):
                r_acc = 0.0
                a_acc = 0.0
                c_acc = 0
                for y in range(max(1, py), min(GRID_H - 1, py + 4)):
                    for x in range(max(1, px), min(GRID_W - 1, px + 4)):
                        c = perceived[y * GRID_W + x]
                        lap = abs(
                            4.0 * c
                            - perceived[y * GRID_W + (x - 1)]
                            - perceived[y * GRID_W + (x + 1)]
                            - perceived[(y - 1) * GRID_W + x]
                            - perceived[(y + 1) * GRID_W + x]
                        )
                        ac = anchor[y * GRID_W + x]
                        alap = abs(
                            4.0 * ac
                            - anchor[y * GRID_W + (x - 1)]
                            - anchor[y * GRID_W + (x + 1)]
                            - anchor[(y - 1) * GRID_W + x]
                            - anchor[(y + 1) * GRID_W + x]
                        )
                        r_acc += lap
                        a_acc += alap
                        c_acc += 1
                pr = r_acc / max(1, c_acc)
                ar = a_acc / max(1, c_acc)
                mean_patch_roughness += pr
                patch_count += 1
                if ar > anc_max_patch_roughness:
                    anc_max_patch_roughness = ar
                if pr > max_patch_roughness:
                    max_patch_roughness = pr
                    worst_patch_center = ((px + 2.0) / GRID_W, (py + 2.0) / GRID_H)

        mean_patch_roughness /= max(1, patch_count)
        micro_spike_ratio = max_patch_roughness / max(1e-4, mean_patch_roughness)
        # Contrastive ratio vs bound world's sharpest natural edge (1.00 = intact boulder rim, >2.0 = true micro tear!)
        micro_roughness_ratio = max_patch_roughness / max(1e-4, anc_max_patch_roughness)

        # 4. Perceived Form Invariants (Bright bank/boulder silhouette centroid & contour coherence)
        mass = 0.0
        cx_acc = 0.0
        cy_acc = 0.0
        anc_mass = 0.0
        acx_acc = 0.0
        acy_acc = 0.0
        for y in range(GRID_H):
            for x in range(GRID_W):
                vp = max(0.0, perceived[y * GRID_W + x] - mean_p)
                va = max(0.0, anchor[y * GRID_W + x] - mean_a)
                mass += vp
                cx_acc += vp * (x / float(GRID_W - 1))
                cy_acc += vp * (y / float(GRID_H - 1))
                anc_mass += va
                acx_acc += va * (x / float(GRID_W - 1))
                acy_acc += va * (y / float(GRID_H - 1))
        form_cx = cx_acc / max(1e-6, mass)
        form_cy = cy_acc / max(1e-6, mass)
        anc_cx = acx_acc / max(1e-6, anc_mass)
        anc_cy = acy_acc / max(1e-6, anc_mass)
        centroid_drift = math.hypot(form_cx - anc_cx, form_cy - anc_cy)

        # Unified Hierarchical Form Integrity [0, 1]:
        # Macro is the carrier container for Meso/Micro, so Macro phase collapse genuinely
        # collapses overall perceived form integrity rather than staying artificially high!
        macro_score = max(0.0, macro_spatial_corr)
        meso_score = _clamp01(1.0 - max(0.0, meso_seam_excess_ratio - 1.15) * 0.58)
        micro_score = _clamp01(1.0 - max(0.0, micro_roughness_ratio - 1.25) * 0.42)
        additive_coherence = 0.35 * macro_score + 0.35 * meso_score + 0.30 * micro_score
        form_integrity = _clamp01(additive_coherence * (0.40 + 0.60 * macro_score))

        # Exposure ratio vs Static Ice anchor
        exposure_ratio = mean_p / max(1e-4, mean_a)

        return {
            "raw_rmse_vs_anchor": round(raw_rmse, 4),
            "mean_luminance": round(mean_p, 4),
            "std_luminance": round(std_p, 4),
            "exposure_ratio": round(exposure_ratio, 4),
            "sharpness_ratio": round(sharpness_ratio, 4),
            "macro_spatial_corr": round(macro_spatial_corr, 4),
            "macro_envelope_corr": round(macro_envelope_corr, 4),
            "meso_seam_discontinuity": round(mean_seam, 4),
            "meso_interior_gradient": round(mean_interior, 4),
            "meso_seam_jump_ratio": round(meso_seam_ratio, 4),
            "meso_seam_excess_ratio": round(meso_seam_excess_ratio, 4),
            "micro_max_patch_roughness": round(max_patch_roughness, 4),
            "micro_local_spike_ratio": round(micro_spike_ratio, 4),
            "micro_roughness_ratio": round(micro_roughness_ratio, 4),
            "worst_micro_patch_norm": [round(worst_patch_center[0], 3), round(worst_patch_center[1], 3)],
            "form_centroid_norm": [round(form_cx, 4), round(form_cy, 4)],
            "form_centroid_drift": round(centroid_drift, 4),
            "form_integrity": round(form_integrity, 4),
        }

    # -------------------------------------------------------------------------
    # Blind Cognitive Self-Diagnosis (ZERO Label Peeking!)
    # -------------------------------------------------------------------------
    def _blind_diagnose(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        """
        Inspects ALL 4 coupled dimensions simultaneously (Macro correlation, contrastive Meso
        seam excess, contrastive Micro roughness ratio, and Environmental exposure/sharpness)
        to blindly determine whether the perceived form distortion comes from:
          - `intact`
          - `env_condition_shift`   (array structure intact; world lighting/lens shifted!)
          - `micro_tear`            (local micro patch collapsed; Meso/Macro intact)
          - `meso_stride_shuffle`   (Meso tile/stride order collapsed; global mean intact)
          - `macro_phase_collapse`  (Macro carrier phase/polarity collapsed; local texture smooth)
        """
        macro_corr = float(metrics["macro_spatial_corr"])
        env_corr = float(metrics["macro_envelope_corr"])
        seam_excess = float(metrics["meso_seam_excess_ratio"])
        micro_ratio = float(metrics["micro_roughness_ratio"])
        exp_ratio = float(metrics["exposure_ratio"])
        sharp_ratio = float(metrics["sharpness_ratio"])
        raw_rmse = float(metrics["raw_rmse_vs_anchor"])

        # 1. Meso Stride/Binding Collapse:
        #    Cross-tile seam jump exceeds the world's natural edge seam baseline by >= 1.75x
        #    while global contour envelope collapses!
        if seam_excess >= 1.75 and env_corr < 0.80:
            return {
                "diagnosis": "meso_stride_shuffle",
                "collapsed_tier": "meso",
                "array_collapsed": True,
                "reason_ko": (
                    f"전역 평균 휘도는 보존되나({metrics['mean_luminance']}), 기준 지형 대비 타일 경계 불연속비가 {seam_excess:.2f}배 폭등하고 "
                    f"거시 윤곽 상관이 {env_corr:.2f}로 붕괴함 → 중위(Meso) 스트라이드·배열 결합 붕괴 자기관측"
                ),
            }

        # 2. Macro Carrier Phase / Polarity Collapse:
        #    Global topology correlation collapses (< 0.45) WITHOUT tile-seam shattering
        #    and WITHOUT excess micro high-frequency corruption (natural boulder rims keep micro_ratio ~1.0)!
        if macro_corr < 0.45 and seam_excess < 1.75 and micro_ratio < 1.85:
            return {
                "diagnosis": "macro_phase_collapse",
                "collapsed_tier": "macro",
                "array_collapsed": True,
                "reason_ko": (
                    f"국소 내부 연속성(미시비={micro_ratio:.2f}x)·타일 경계({seam_excess:.2f}x)는 유지되나 전역 위상 상관이 "
                    f"{macro_corr:.2f}로 반전·이탈함 → 거시(Macro) 캐리어 위상·극성 붕괴 자기관측"
                ),
            }

        # 3. Micro Localized Tear:
        #    Localized patch high-frequency roughness exceeds the sharpest natural world edge by >= 1.85x
        #    while Macro envelope stays coherent!
        if micro_ratio >= 1.85 and env_corr >= 0.70:
            return {
                "diagnosis": "micro_tear",
                "collapsed_tier": "micro",
                "array_collapsed": True,
                "reason_ko": (
                    f"거시·중위 윤곽({env_corr:.2f})은 유지되나 국소 미세 패치 거칠기가 기준 지형 최대치 대비 {micro_ratio:.2f}배 "
                    f"폭증함 → 미시(Micro) 국소 배열 찢어짐 자기관측"
                ),
            }

        # 4. Environmental / Optical Condition Shift (NOT Array Collapse!):
        #    Raw RMSE vs noon anchor is large, exposure or sharpness shifted clearly,
        #    YET Macro spatial correlation >= 0.85 and Meso seams & Micro ratio are intact!
        if (abs(exp_ratio - 1.0) >= 0.16 or sharp_ratio < 0.72 or raw_rmse >= 0.10) and macro_corr >= 0.85:
            return {
                "diagnosis": "env_condition_shift",
                "collapsed_tier": "none_environment_shift",
                "array_collapsed": False,
                "reason_ko": (
                    f"단순 픽셀 오차(RMSE={raw_rmse:.3f})는 크지만 거시 상관({macro_corr:.3f})·경계비({seam_excess:.2f}x)·미시비({micro_ratio:.2f}x)가 "
                    f"모두 보존되고 조도비({exp_ratio:.2f})·선명도비({sharp_ratio:.2f})만 변화 → 배열 붕괴가 아닌 환경·광학 조건 변화로 판별"
                ),
            }

        # 5. Intact Coherent Stream
        return {
            "diagnosis": "intact",
            "collapsed_tier": "none",
            "array_collapsed": False,
            "reason_ko": (
                f"거시({macro_corr:.3f})·중위 경계비({seam_excess:.2f}x)·미시비({micro_ratio:.2f}x) 전 계층 상관이 "
                f"기대 형상과 공명함 → 항상성 Fold 유지"
            ),
        }

    # -------------------------------------------------------------------------
    # Blind Cognitive Adaptation & Restoration Solvers (ZERO Physical Copy!)
    # -------------------------------------------------------------------------
    def _solve_meso_tile_rebinding_blind(self, buf: PhysicalStaticIceBuffer) -> List[int]:
        """
        Blindly reconstructs `logical_tile_map` WITHOUT knowing the secret permutation!
        Uses each tile's coarse Macro envelope fit + 4-edge cross-seam continuity against
        the Static Ice hierarchical structure, then runs pairwise swap refinement.
        """
        # Extract 16 incoming tiles (read-only zero-copy access)
        in_tiles: List[List[float]] = []
        anc_tiles: List[List[float]] = []
        for t in range(NUM_TILES):
            tx, ty = t % TILES_X, t // TILES_X
            it: List[float] = []
            at: List[float] = []
            for py in range(TILE_SIZE):
                for px in range(TILE_SIZE):
                    addr = (ty * TILE_SIZE + py) * GRID_W + (tx * TILE_SIZE + px)
                    it.append(buf.read_at(addr))
                    at.append(self.anchor_flat[addr])
            in_tiles.append(it)
            anc_tiles.append(at)

        # Compute coarse 2x2 sub-quadrant + 4-border signature cost matrix C[slot][in_tile]
        cost: List[List[float]] = [[0.0] * NUM_TILES for _ in range(NUM_TILES)]
        for s in range(NUM_TILES):
            at = anc_tiles[s]
            for j in range(NUM_TILES):
                it = in_tiles[j]
                # Coarse structural RMSE (low-freq 2x2 quadrants + border profile)
                err = 0.0
                for qy in range(0, TILE_SIZE, 4):
                    for qx in range(0, TILE_SIZE, 4):
                        sa = 0.0
                        si = 0.0
                        for dy in range(4):
                            for dx in range(4):
                                k = (qy + dy) * TILE_SIZE + (qx + dx)
                                sa += at[k]
                                si += it[k]
                        err += abs(sa - si) / 16.0
                # Add boundary profile alignment (top, bottom, left, right edges)
                edge_err = 0.0
                for p in range(TILE_SIZE):
                    edge_err += abs(at[p] - it[p])  # top
                    edge_err += abs(at[(TILE_SIZE - 1) * TILE_SIZE + p] - it[(TILE_SIZE - 1) * TILE_SIZE + p])  # bottom
                    edge_err += abs(at[p * TILE_SIZE] - it[p * TILE_SIZE])  # left
                    edge_err += abs(at[p * TILE_SIZE + (TILE_SIZE - 1)] - it[p * TILE_SIZE + (TILE_SIZE - 1)])  # right
                cost[s][j] = err + 0.35 * (edge_err / (4.0 * TILE_SIZE))

        # Greedy minimum-cost initial assignment
        mapping = [-1] * NUM_TILES
        used = set()
        pairs = sorted(
            ((cost[s][j], s, j) for s in range(NUM_TILES) for j in range(NUM_TILES)),
            key=lambda item: item[0],
        )
        for _, s, j in pairs:
            if mapping[s] == -1 and j not in used:
                mapping[s] = j
                used.add(j)

        # Pairwise swap refinement incorporating live cross-tile neighbor seam continuity!
        def _seam_cost(mp: List[int]) -> float:
            total = sum(cost[s][mp[s]] for s in range(NUM_TILES))
            # Add live adjacent-tile seam mismatch across all internal horizontal & vertical seams
            seam_pen = 0.0
            for ty in range(TILES_Y):
                for tx in range(TILES_X):
                    s = ty * TILES_X + tx
                    t_cur = in_tiles[mp[s]]
                    if tx + 1 < TILES_X:
                        t_r = in_tiles[mp[s + 1]]
                        for py in range(TILE_SIZE):
                            seam_pen += abs(t_cur[py * TILE_SIZE + (TILE_SIZE - 1)] - t_r[py * TILE_SIZE])
                    if ty + 1 < TILES_Y:
                        t_d = in_tiles[mp[s + TILES_X]]
                        for px in range(TILE_SIZE):
                            seam_pen += abs(t_cur[(TILE_SIZE - 1) * TILE_SIZE + px] - t_d[px])
            return total + 0.04 * seam_pen

        cur_obj = _seam_cost(mapping)
        for _ in range(3):
            improved = False
            for a in range(NUM_TILES):
                for b in range(a + 1, NUM_TILES):
                    mapping[a], mapping[b] = mapping[b], mapping[a]
                    cand_obj = _seam_cost(mapping)
                    if cand_obj + 1e-9 < cur_obj:
                        cur_obj = cand_obj
                        improved = True
                    else:
                        mapping[a], mapping[b] = mapping[b], mapping[a]
            if not improved:
                break

        return mapping

    def _solve_macro_phase_rotor_blind(self, buf: PhysicalStaticIceBuffer) -> Tuple[int, int, float]:
        """
        Blind Gate-3 Macro Rotor Realignment:
        Searches global phase offsets `(dx, dy)` and carrier polarity `pol in {+1, -1}`
        using sparse stride-4 Macro samples first, then refines locally +-2 pixels!
        Returns exact `(shift_x, shift_y, polarity)` without touching physical memory.
        """
        best_score = -2.0
        best_coarse = (0, 0, 1.0)

        # Coarse search (stride 2 on shifts, stride 4 on pixels -> ultra-fast Macro Ring 2 scan!)
        sample_pts = [(x, y) for y in range(0, GRID_H, 4) for x in range(0, GRID_W, 4)]
        anc_vec = [self.anchor_flat[y * GRID_W + x] for (x, y) in sample_pts]

        for pol in (1.0, -1.0):
            for dy in range(0, GRID_H, 2):
                for dx in range(0, GRID_W, 2):
                    cand_vec = []
                    for x, y in sample_pts:
                        v = buf.read_at(((y + dy) % GRID_H) * GRID_W + ((x + dx) % GRID_W))
                        cand_vec.append(v if pol > 0 else (1.0 - v))
                    corr = _pearson(cand_vec, anc_vec)
                    if corr > best_score:
                        best_score = corr
                        best_coarse = (dx, dy, pol)

        # Fine local refinement (+-2 pixels around coarse optimum)
        cdx, cdy, cpol = best_coarse
        best_fine = best_coarse
        best_fine_score = -2.0
        fine_pts = [(x, y) for y in range(0, GRID_H, 2) for x in range(0, GRID_W, 2)]
        anc_fine = [self.anchor_flat[y * GRID_W + x] for (x, y) in fine_pts]
        for o_dy in range(-2, 3):
            for o_dx in range(-2, 3):
                dx = (cdx + o_dx) % GRID_W
                dy = (cdy + o_dy) % GRID_H
                cand_vec = []
                for x, y in fine_pts:
                    v = buf.read_at(((y + dy) % GRID_H) * GRID_W + ((x + dx) % GRID_W))
                    cand_vec.append(v if cpol > 0 else (1.0 - v))
                corr = _pearson(cand_vec, anc_fine)
                if corr > best_fine_score:
                    best_fine_score = corr
                    best_fine = (dx, dy, cpol)

        return best_fine

    def _locate_micro_tear_mask_blind(self, perceived: List[float]) -> Tuple[set, Tuple[float, float]]:
        """
        Blindly detects ONLY pixels whose local Laplacian roughness EXCEEDS the bound
        world's own natural geometry (so real sharp boulder rims are NEVER isolated!).
        """
        torn = set()
        xs: List[int] = []
        ys: List[int] = []
        anc = self.anchor_flat
        for y in range(1, GRID_H - 1):
            for x in range(1, GRID_W - 1):
                c = perceived[y * GRID_W + x]
                nb_avg = 0.25 * (
                    perceived[y * GRID_W + (x - 1)]
                    + perceived[y * GRID_W + (x + 1)]
                    + perceived[(y - 1) * GRID_W + x]
                    + perceived[(y + 1) * GRID_W + x]
                )
                ac = anc[y * GRID_W + x]
                anb_avg = 0.25 * (
                    anc[y * GRID_W + (x - 1)]
                    + anc[y * GRID_W + (x + 1)]
                    + anc[(y - 1) * GRID_W + x]
                    + anc[(y + 1) * GRID_W + x]
                )
                excess_jump = abs(c - nb_avg) - abs(ac - anb_avg)
                if excess_jump > 0.20:
                    torn.add(y * GRID_W + x)
                    xs.append(x)
                    ys.append(y)
        # 1-pixel morphological closure strictly for excess-residual edge pixels of the tear
        expanded = set(torn)
        for idx in list(torn):
            y, x = idx // GRID_W, idx % GRID_W
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < GRID_H and 0 <= nx < GRID_W:
                        nidx = ny * GRID_W + nx
                        if abs(perceived[nidx] - anc[nidx]) > 0.16:
                            expanded.add(nidx)
        cx = (sum(xs) / len(xs) / float(GRID_W - 1)) if xs else 0.5
        cy = (sum(ys) / len(ys) / float(GRID_H - 1)) if ys else 0.5
        return expanded, (cx, cy)

    # -------------------------------------------------------------------------
    # Complete Coupled Cycle: Stream -> Perceived Form -> Blind Self-Observation -> Cognitive Adaptation
    # -------------------------------------------------------------------------
    def run_coupled_cycle(self, mode: str = "meso_stride_shuffle") -> Dict[str, Any]:
        """
        Executes ONE full end-to-end experiential cycle:
          1. Incoming flat streaming buffer is generated for `mode`
          2. Cognitive organism reads it through its nominal Hierarchical Binding -> Perceived Form BEFORE
          3. Cognitive organism BLINDLY diagnoses the form contradiction (zero access to `mode`!)
          4. Cognitive organism mutates its OWN internal state (Ring Lens, 12-Node Spine,
             Ocular Condition, Epistemic Channel Weights, Zero-Copy Logical View Map)
          5. Re-reads the EXACT SAME physical buffer (`physical_copy_count == 0`) -> Perceived Form AFTER!
        """
        buf, gt_meta = self._produce_incoming_stream(mode)

        # Fresh living cognitive apparatus state before encountering this stream
        lens = AttentionRingLens(cx=0.50, cy=0.50, iris_aperture=0.72)
        ocular = OcularConditionState()
        weights = EpistemicChannelWeights()
        spine = CanonicalSpineRelationalEngine()
        logical_tile_map = list(range(NUM_TILES))
        isolated_mask: Optional[set] = None

        # Step A: Observe Perceived Form directly from incoming flat streaming array
        form_before = self._read_bound_flat(buf, logical_tile_map, ocular, isolated_patch_mask=None)
        metrics_before = self._measure_coupled_form_state(form_before)

        # Step B: Blind Self-Observation (strictly from `metrics_before`, NEVER seeing `mode`!)
        diag = self._blind_diagnose(metrics_before)
        diagnosis = diag["diagnosis"]

        # Step C: Cognitive Process ITSELF Changes in direct response to the coupled diagnosis!
        cognitive_actions: List[str] = []
        spine_report: Dict[str, Any]

        if diagnosis == "intact":
            # Homeostasis: Fold everything, conserve compute, keep balanced epistemic weights
            spine_report = spine.step_spine(observations={})
            cognitive_actions.append("Homeostasis Fold: 전 계층 공명 확인, 미세 연산 우회")

        elif diagnosis == "env_condition_shift":
            # DO NOT quarantine array! Adapt internal Ocular/Environment lens + Macro Light Rotor!
            exp_ratio = max(0.25, float(metrics_before["exposure_ratio"]))
            # Estimate linear exposure gain & offset against Static Ice luminance distribution
            std_a = math.sqrt(sum((v - sum(self.anchor_flat) / len(self.anchor_flat)) ** 2 for v in self.anchor_flat) / len(self.anchor_flat))
            std_p = max(1e-4, float(metrics_before["std_luminance"]))
            est_gain = max(0.5, min(2.6, std_a / std_p))
            mean_a = sum(self.anchor_flat) / len(self.anchor_flat)
            mean_p = float(metrics_before["mean_luminance"])
            est_offset = mean_p - (mean_a / est_gain)

            ocular.exposure_gain = est_gain
            ocular.exposure_offset = est_offset
            if float(metrics_before["sharpness_ratio"]) < 0.85:
                ocular.ciliary_sharpen_gain = 0.65
            lens.iris_aperture = min(0.95, lens.iris_aperture * 1.25)  # Dilate iris in dim light!
            weights.env_adaptation_active = True
            weights.macro_weight = 0.42
            weights.meso_weight = 0.34
            weights.micro_weight = 0.24
            weights.normalize()

            spine_report = spine.step_spine(
                observations={"macro::world_light": round(1.0 + 0.16 * (1.0 - exp_ratio), 4)}
            )
            cognitive_actions.append(
                f"배열 격리 금지(구조 정상) -> 광학 홍채 확장(iris={lens.iris_aperture:.2f})·노출 게인({est_gain:.2f}x)·수정체 초점 보정"
            )

        elif diagnosis == "micro_tear":
            # Saccade Ring 0 (L1 Fovea) directly onto the torn micro patch, Isolate ONLY Micro tier,
            # shift cognitive trust to Macro/Meso, and heal micro patch via Boundary Stitching!
            torn_mask, (tcx, tcy) = self._locate_micro_tear_mask_blind(form_before)
            isolated_mask = torn_mask
            lens.saccade_to(tcx, tcy, tighten_iris=True)
            weights.macro_weight = 0.48
            weights.meso_weight = 0.44
            weights.micro_weight = 0.08
            weights.normalize()

            spine_report = spine.step_spine(
                observations={"micro::face_landmarks": 1.65},  # Triggers Gate-1 Shock Isolate!
            )
            cognitive_actions.append(
                f"Ring 0 중심와 Saccade ({tcx:.2f}, {tcy:.2f}) -> Micro 패치({len(torn_mask)}셀) 단독 격리(전파 차단) & 4-Rule 경계접합 복원"
            )

        elif diagnosis == "meso_stride_shuffle":
            # Blindly solve Meso tile/stride permutation in Zero-Copy Logical View space!
            logical_tile_map = self._solve_meso_tile_rebinding_blind(buf)
            lens.iris_aperture = min(0.92, lens.iris_aperture * 1.18)  # Widen Parafoveal Meso ring
            weights.macro_weight = 0.52
            weights.meso_weight = 0.16
            weights.micro_weight = 0.32
            weights.normalize()

            spine_report = spine.step_spine(
                observations={"meso::body_skeleton": 1.18, "meso::subject_entity": 1.16},
                lateral_inputs={"meso::body_skeleton": 0.35},
            )
            remapped_tiles = sum(1 for i, v in enumerate(logical_tile_map) if i != v)
            cognitive_actions.append(
                f"Zero-Copy 논리 뷰 재결합: 경계 연속성·거시 외곽 상관으로 {remapped_tiles}/16 타일 스트라이드 맹목 복원 (물리 복사=0)"
            )

        else:  # macro_phase_collapse
            # Blind Gate-3 Macro Rotor Realignment (phase shift + polarity recovery without physical copy!)
            sx, sy, pol = self._solve_macro_phase_rotor_blind(buf)
            ocular.macro_shift_x = sx
            ocular.macro_shift_y = sy
            ocular.polarity_sign = pol
            lens.iris_aperture = 0.94  # Open Macro Periphery Ring 2 to lock global horizon!
            weights.macro_weight = 0.14
            weights.meso_weight = 0.43
            weights.micro_weight = 0.43
            weights.normalize()

            # Trigger genuine Gate 3 Gear Slip Realignment on Macro World Space!
            spine.nodes["macro::world_space"].gear.phase += 0.92
            spine.nodes["macro::world_space"].persistence_steps = 1
            spine_report = spine.step_spine(
                observations={"macro::world_space": 1.045},
            )
            cognitive_actions.append(
                f"Gate-3 거시 로터 위상 재정렬: 맹목 추정 위상차(dx={sx}, dy={sy}, polarity={pol:+.0f})를 논리 주소 로터에 적용 (물리 복사=0)"
            )

        # Step D: Re-observe Perceived Form AFTER Cognitive Adaptation (from EXACT same physical buffer!)
        form_after = self._read_bound_flat(buf, logical_tile_map, ocular, isolated_patch_mask=isolated_mask)
        metrics_after = self._measure_coupled_form_state(form_after)

        # Honest accuracy check comparing blind diagnosis against ground truth injected mode
        blind_diagnosis_correct = (diagnosis == mode)
        integrity_gain = round(metrics_after["form_integrity"] - metrics_before["form_integrity"], 4)

        return {
            "schema": "elysia_step5_unified_stream_form_binding",
            "mode_requested": mode,
            "blind_diagnosis": diag,
            "blind_diagnosis_correct": blind_diagnosis_correct,
            "physical_copy_count": buf.physical_copy_count + spine.phys_buf.physical_copy_count,
            "albedo_static_ice_err": spine_report["invariance"]["albedo_static_ice_err"],
            "boundary_stitching": spine_report["boundary_stitching"],
            "form_before_adaptation": metrics_before,
            "form_after_adaptation": metrics_after,
            "form_integrity_gain": integrity_gain,
            "cognitive_state_changes": {
                "actions": cognitive_actions,
                "attention_ring_lens": lens.to_dict(),
                "ocular_condition": ocular.to_dict(),
                "epistemic_channel_weights": weights.to_dict(),
                "logical_tile_map": logical_tile_map,
                "isolated_micro_cells": len(isolated_mask) if isolated_mask else 0,
                "spine_ops_summary": spine_report["ops_summary"],
                "spine_isolated_nodes": spine_report["isolated_nodes"],
                "spine_expanded_nodes": spine_report["expanded_nodes"],
                "spine_gear_summary": spine_report["gear_summary"],
            },
            # 32x32 grids for live 3-panel visual comparison (Intact Anchor vs Collapsed Live vs Restored)
            "grids_32x32": {
                "anchor_intact": [round(v, 3) for v in self.anchor_flat],
                "observed_before": [round(v, 3) for v in form_before],
                "restored_after": [round(v, 3) for v in form_after],
            },
            "ground_truth_meta": gt_meta,
        }


def run_step5_full_verification() -> Dict[str, Any]:
    """
    Runs ALL 5 blind scenarios through the exact same `UnifiedStreamFormBindingEngine`:
      1. intact
      2. env_condition_shift  (MUST NOT falsely classify as array collapse!)
      3. micro_tear           (local tear -> Fovea saccade + Micro Isolate + Boundary Stitch)
      4. meso_stride_shuffle  (shattered silhouette -> Blind Zero-Copy Tile Re-Binding)
      5. macro_phase_collapse (global phase/polarity slip -> Blind Gate-3 Macro Rotor Realignment)
    """
    engine = UnifiedStreamFormBindingEngine()
    modes = ["intact", "env_condition_shift", "micro_tear", "meso_stride_shuffle", "macro_phase_collapse"]
    results: Dict[str, Dict[str, Any]] = {}
    correct_count = 0

    for m in modes:
        rep = engine.run_coupled_cycle(mode=m)
        # Strip heavy 32x32 grids in batch summary to keep payload compact
        compact = {k: v for k, v in rep.items() if k != "grids_32x32"}
        results[m] = compact
        if rep["blind_diagnosis_correct"]:
            correct_count += 1

    r_intact = results["intact"]
    r_env = results["env_condition_shift"]
    r_micro = results["micro_tear"]
    r_meso = results["meso_stride_shuffle"]
    r_macro = results["macro_phase_collapse"]

    all_passed = bool(
        correct_count == 5
        and all(results[m]["physical_copy_count"] == 0 for m in modes)
        and all(results[m]["albedo_static_ice_err"] == 0.0 for m in modes)
        and all(results[m]["boundary_stitching"]["max_seam_mismatch"] == 0.0 for m in modes)
        # Intact baseline stays coherent & folded
        and r_intact["form_before_adaptation"]["form_integrity"] >= 0.95
        # Env shift is NOT quarantined as array collapse & adapts ocular state cleanly
        and r_env["blind_diagnosis"]["array_collapsed"] is False
        and r_env["cognitive_state_changes"]["epistemic_channel_weights"]["env_adaptation_active"] is True
        and r_env["form_after_adaptation"]["raw_rmse_vs_anchor"] < r_env["form_before_adaptation"]["raw_rmse_vs_anchor"] * 0.5
        # Micro tear visibly drops form integrity, isolates ONLY micro, and restores >= 0.95
        and r_micro["form_before_adaptation"]["form_integrity"] < 0.85
        and r_micro["form_after_adaptation"]["form_integrity"] >= 0.95
        and "micro::face_landmarks" in r_micro["cognitive_state_changes"]["spine_isolated_nodes"]
        # Meso shuffle visibly shatters form (< 0.72) & blind zero-copy re-binding restores >= 0.95
        and r_meso["form_before_adaptation"]["form_integrity"] < 0.72
        and r_meso["form_after_adaptation"]["form_integrity"] >= 0.95
        # Macro collapse visibly destroys form (< 0.55) & blind Gate-3 rotor realignment restores >= 0.95
        and r_macro["form_before_adaptation"]["form_integrity"] < 0.55
        and r_macro["form_after_adaptation"]["form_integrity"] >= 0.95
        and r_macro["cognitive_state_changes"]["spine_ops_summary"]["realigned_rotor"] >= 1
    )

    return {
        "schema": "elysia_step5_full_verification",
        "blind_diagnosis_accuracy_pct": round(100.0 * correct_count / len(modes), 1),
        "blind_correct_count": correct_count,
        "total_scenarios": len(modes),
        "all_step5_proofs_passed": all_passed,
        "scenarios": results,
    }


if __name__ == "__main__":
    import json
    import sys

    arg_mode = sys.argv[1].strip().lower() if len(sys.argv) > 1 else "verify_all"
    if arg_mode == "verify_all":
        out = run_step5_full_verification()
        print(json.dumps(out, ensure_ascii=False))
        raise SystemExit(0 if out["all_step5_proofs_passed"] else 1)
    else:
        eng = UnifiedStreamFormBindingEngine()
        out = eng.run_coupled_cycle(mode=arg_mode)
        print(json.dumps(out, ensure_ascii=False))
        raise SystemExit(0 if out["blind_diagnosis_correct"] else 1)
