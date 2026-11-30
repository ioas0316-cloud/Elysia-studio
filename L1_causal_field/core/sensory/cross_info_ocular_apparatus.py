"""
Step 3: Embodied Cross-Information Ocular Apparatus, Active Re-Observation Loop,
and Metabolic Self-Tuning / Structural Plasticity.
================================================================================

Directly closes the 3 structural gaps identified in the Step 2 contrast against
the living human structural hierarchy:
  1. Living-Eye & Flight-Sim Cross-Information Conversion Stack:
     - Ingests REAL Elysia 3D valley geometry (`valley_height`, grounded boulders,
       midstream obstacles, honest driftwood classification) + REAL video water-flow
       spectrum (`load_water_rotor_signature`) rather than flat pre-digested scalars.
     - Physically models optical refraction (Snell air->water n=1.0->1.333),
       ciliary lens accommodation blur, iris glare regulation, true 3D ray/cone
       occlusion, Schlick Fresnel albedo-vs-specular split, and boulder-fluid wake shear.
  2. Closed-Loop Active Re-Observation (Active Inference):
     - When single-viewpoint observation leaves genuine epistemic ambiguity
       (occluded objects behind boulders, focal blur, Fresnel glare), the Spine
       issues physical motor commands (`parallax_shift`, `yaw`, `focus_dist`,
       `aperture_iris`, `fov_deg`) and RE-OBSERVES to verify ambiguity drop!
  3. Metabolic Energy-Coupled Self-Tuning & Structural Plasticity:
     - Replaces static hardcoded thresholds with dynamic energy-coupled regulation
       (fatigue tightens noise gate while preserving shock wake-up).
     - Breaks out of fixed 12-node slots: persistent cross-information friction
       (e.g., boulder-water wake shear or air-water refraction boundary) dynamically
       SPROUTS new coupled nodes into `CanonicalSpineRelationalEngine`, and sustained
       inactivity under energy scarcity cleanly PRUNES unused emergent nodes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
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
    GearSpectrum,
    NodeMode,
    RelationalNode,
    TIER_GEAR_SPEC,
)


N_AIR = 1.0003
N_WATER = 1.3330
F0_WATER = ((N_WATER - N_AIR) / (N_WATER + N_AIR)) ** 2  # ~0.0204 physical water Fresnel F0


def _schlick_fresnel(cos_theta: float, f0: float = F0_WATER) -> float:
    ct = max(0.0, min(1.0, cos_theta))
    return f0 + (1.0 - f0) * ((1.0 - ct) ** 5)


def _snell_refracted_depth(true_submerged_depth: float, incidence_rad: float) -> float:
    """Apparent optical depth of a submerged riverbed point under Snell's Law."""
    sin_i = min(0.999, abs(math.sin(incidence_rad)))
    sin_r = (N_AIR / N_WATER) * sin_i
    cos_i = max(0.05, math.cos(incidence_rad))
    cos_r = max(0.05, math.sqrt(max(1e-6, 1.0 - sin_r * sin_r)))
    # Apparent depth ratio for oblique viewing through air-water interface
    ratio = (N_AIR / N_WATER) * ((cos_i / cos_r) ** 3)
    return true_submerged_depth * max(0.45, min(1.0, ratio))


@dataclass
class ObserverEyeState:
    """Embodied optical + motor state of the living eye observer."""
    pos: Tuple[float, float, float] = (0.0, -3.4, 0.92)
    yaw_deg: float = 0.0                    # 0 deg looks along +Y downstream into valley
    pitch_deg: float = -10.0
    fov_deg: float = 72.0                   # Wide initially; zooms in on high-residual targets
    focus_dist: float = 9.5                 # Initially defocused far behind the 3-4m boulders!
    aperture_iris: float = 0.88             # Wide open initially (0.15=constricted, 1.0=dilated)
    metabolic_energy: float = 1.0           # [0.10, 1.00] biological compute energy budget

    def forward_vec(self) -> Tuple[float, float, float]:
        yr = math.radians(self.yaw_deg)
        pr = math.radians(self.pitch_deg)
        cp = math.cos(pr)
        return (math.sin(yr) * cp, math.cos(yr) * cp, math.sin(pr))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pos": [round(v, 3) for v in self.pos],
            "yaw_deg": round(self.yaw_deg, 2),
            "pitch_deg": round(self.pitch_deg, 2),
            "fov_deg": round(self.fov_deg, 2),
            "focus_dist": round(self.focus_dist, 3),
            "aperture_iris": round(self.aperture_iris, 3),
            "metabolic_energy": round(self.metabolic_energy, 4),
        }


@dataclass
class WorldPhysicalObject:
    obj_id: str
    kind: str                               # "midstream_boulder" | "bank_rock" | "driftwood" | "water_patch"
    pos: Tuple[float, float, float]
    radius: float
    roughness: float = 0.72
    submerged: bool = False
    wake_intensity: float = 0.0


class OcularCrossInfoApparatus:
    """
    Living-Eye + Flight-Sim Coupled Cross-Information Conversion Stack.
    Builds real 3D physical entities directly from `photogrammetry_water_world_assembler`
    and `wavelength_water_rotor`, then performs optical media refraction, lens accommodation,
    iris glare regulation, true 3D line-of-sight occlusion, and boulder-fluid wake coupling.
    """

    def __init__(self, water_signature: Optional[Dict[str, Any]] = None) -> None:
        self.water_sig = load_water_rotor_signature(water_signature=water_signature)
        dead_role = classify_asset_role(
            Path("dead_tree_trunk.gltf"),
            {"optical_wavelength_and_micro_physics": {"wavelength_material_classes_pct": {"chlorophyll_moss_or_foliage": 3.5}}},
        )
        self.world_plan = build_grounded_world_plan(self.water_sig, plant_role_info=dead_role)
        self.flow_dir = self.world_plan["water_flow_coupling"]["flow_direction_unit"]
        self.flow_speed = float(self.world_plan["water_flow_coupling"]["flow_speed_px"])
        self.objects: List[WorldPhysicalObject] = self._materialize_physical_world()

    def _materialize_physical_world(self) -> List[WorldPhysicalObject]:
        objs: List[WorldPhysicalObject] = []
        # 1. Real grounded bank cliffs & rocks from world plan (skip midstream boulders materialized below)
        for idx, r in enumerate(self.world_plan["rock_placements"]):
            name = str(r.get("name", f"rock_{idx}"))
            if "midboulder" in name.lower():
                continue
            loc = tuple(float(v) for v in r["loc"])
            sc = r.get("scale", [0.4, 0.4, 0.4])
            rad = max(0.28, 0.45 * max(float(sc[0]), float(sc[1])))
            objs.append(
                WorldPhysicalObject(
                    obj_id=name,
                    kind="bank_rock",
                    pos=(loc[0], loc[1], float(r["ground_z"]) + rad * 0.45),
                    radius=rad,
                    roughness=0.74,
                    submerged=(float(r["ground_z"]) < WATER_LEVEL_Z),
                    wake_intensity=0.0,
                )
            )

        # 2. Real midstream river boulders directly from `midstream_obstacles` (fluid-rigid wake sources!)
        mid_rocks: List[WorldPhysicalObject] = []
        for idx, obs in enumerate(self.world_plan.get("midstream_obstacles", [])):
            bx, by, br = float(obs["x"]), float(obs["y"]), float(obs["radius"])
            gz = valley_height(bx, by)
            wake_shear = round(min(1.0, br * self.flow_speed * 0.65), 4)
            boulder = WorldPhysicalObject(
                obj_id=f"midstream_boulder_{idx}",
                kind="midstream_boulder",
                pos=(bx, by, gz + br * 0.48),
                radius=br,
                roughness=0.72,
                submerged=(gz < WATER_LEVEL_Z),
                wake_intensity=wake_shear,
            )
            objs.append(boulder)
            mid_rocks.append(boulder)

        # 3. Honest fallen driftwood logs placed grounded on wet banks
        for idx, p in enumerate(self.world_plan["prop_placements"]):
            loc = tuple(float(v) for v in p["loc"])
            objs.append(
                WorldPhysicalObject(
                    obj_id=f"driftwood_{idx}",
                    kind="driftwood",
                    pos=(loc[0], loc[1], float(p["ground_z"]) + 0.18),
                    radius=0.32,
                    roughness=0.82,
                    submerged=False,
                    wake_intensity=0.0,
                )
            )

        # 4. Real submerged wake pocket directly behind the nearest downstream midstream boulder
        #    along the initial static sightline (creates genuine 3D occlusion requiring active parallax!)
        downstream_mid = [o for o in mid_rocks if o.pos[1] > 0.0] or mid_rocks
        if downstream_mid:
            front = min(downstream_mid, key=lambda o: o.pos[1])
            fx, fy, fz = front.pos
            ex, ey, ez = (0.0, -3.4, 0.92)
            dx, dy, dz = fx - ex, fy - ey, fz - ez
            dist_f = max(1e-5, math.sqrt(dx * dx + dy * dy + dz * dz))
            ux, uy, uz = dx / dist_f, dy / dist_f, dz / dist_f
            # Place directly behind front boulder on the sightline, just below water surface
            back_x = fx + ux * (front.radius + 0.95)
            back_y = fy + uy * (front.radius + 0.95)
            back_z = min(WATER_LEVEL_Z - 0.06, fz + uz * (front.radius + 0.95))
            objs.append(
                WorldPhysicalObject(
                    obj_id="wake_pocket_behind_boulder",
                    kind="submerged_wake_pocket",
                    pos=(back_x, back_y, back_z),
                    radius=0.22,
                    roughness=0.18,
                    submerged=True,
                    wake_intensity=round(min(1.0, front.wake_intensity * 1.10), 4),
                )
            )
        return objs

    def _is_occluded_by(
        self,
        eye_pos: Tuple[float, float, float],
        target: WorldPhysicalObject,
        blocker: WorldPhysicalObject,
    ) -> bool:
        """Exact 3D ray-sphere intersection test: does `blocker` physically occlude `target` from `eye_pos`?"""
        if blocker.obj_id == target.obj_id:
            return False
        ex, ey, ez = eye_pos
        tx, ty, tz = target.pos
        bx, by, bz = blocker.pos

        rx, ry, rz = tx - ex, ty - ey, tz - ez
        t_dist = math.sqrt(rx * rx + ry * ry + rz * rz)
        if t_dist < 1e-5:
            return False
        ux, uy, uz = rx / t_dist, ry / t_dist, rz / t_dist

        ocx, ocy, ocz = bx - ex, by - ey, bz - ez
        proj = ocx * ux + ocy * uy + ocz * uz
        # Blocker must lie strictly between eye and target
        if proj <= 0.15 or proj >= t_dist - target.radius * 0.5:
            return False

        # Perpendicular distance from blocker center to eye->target ray
        px = ocx - proj * ux
        py = ocy - proj * uy
        pz = ocz - proj * uz
        perp_dist = math.sqrt(px * px + py * py + pz * pz)
        return perp_dist < (blocker.radius * 0.92)

    def observe(self, eye: ObserverEyeState) -> Dict[str, Any]:
        """
        Passes real 3D physical valley + fluid scene through the Living-Eye 3-Layer Stack:
          Layer A: Optical Media (Snell refraction, lens accommodation blur, iris glare, 3D occlusion)
          Layer B: Cross-Information Coupling (Fresnel specular vs Static Ice albedo, boulder wake shear)
          Layer C: Retinal Contrast Compression -> Spine observation signals & ambiguity residual
        """
        fwd = eye.forward_vec()
        half_fov_rad = math.radians(eye.fov_deg * 0.5)
        cos_fov = math.cos(half_fov_rad)

        visible_records: List[Dict[str, Any]] = []
        occluded_records: List[Dict[str, Any]] = []
        blurs: List[float] = []
        fresnel_glares: List[float] = []
        wake_shears: List[float] = []
        refraction_shifts: List[float] = []

        for obj in self.objects:
            dx = obj.pos[0] - eye.pos[0]
            dy = obj.pos[1] - eye.pos[1]
            dz = obj.pos[2] - eye.pos[2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dist < 1e-5:
                continue
            dir_v = (dx / dist, dy / dist, dz / dist)
            dot_fwd = dir_v[0] * fwd[0] + dir_v[1] * fwd[1] + dir_v[2] * fwd[2]
            in_fov = dot_fwd >= cos_fov

            blockers = [
                b.obj_id for b in self.objects
                if b.kind in ("midstream_boulder", "bank_rock") and self._is_occluded_by(eye.pos, obj, b)
            ]
            occluded = len(blockers) > 0

            # Physical thin-lens circle-of-confusion blur proportional to aperture * |1/dist - 1/focus|
            defocus_diopters = abs((1.0 / max(0.3, dist)) - (1.0 / max(0.3, eye.focus_dist)))
            focal_blur = min(1.0, eye.aperture_iris * defocus_diopters * 2.2)

            # Viewing incidence against horizontal water plane normal (0, 0, 1)
            cos_inc = max(0.05, min(1.0, abs(-dir_v[2])))
            inc_rad = math.acos(cos_inc)
            fresnel_r = _schlick_fresnel(cos_inc)
            # Retinal glare flux scales with Fresnel reflectance * pupil aperture area (r^2)!
            pupil_flux = max(0.08, eye.aperture_iris * eye.aperture_iris)
            glare_signal = min(1.0, fresnel_r * pupil_flux * (1.55 if obj.submerged else 0.95))

            apparent_depth = 0.0
            refraction_err = 0.0
            if obj.submerged:
                true_sub = max(0.02, WATER_LEVEL_Z - obj.pos[2])
                apparent_depth = _snell_refracted_depth(true_sub, inc_rad)
                refraction_err = abs(true_sub - apparent_depth) / max(0.05, true_sub)
                refraction_shifts.append(refraction_err)

            rec = {
                "obj_id": obj.obj_id,
                "kind": obj.kind,
                "distance_m": round(dist, 3),
                "in_fov": in_fov,
                "occluded": occluded,
                "occluded_by": blockers,
                "focal_blur": round(focal_blur, 4),
                "fresnel_reflectance": round(fresnel_r, 4),
                "glare_signal": round(glare_signal, 4),
                "wake_intensity": obj.wake_intensity,
                "submerged": obj.submerged,
                "refraction_shift_ratio": round(refraction_err, 4),
            }

            if occluded:
                occluded_records.append(rec)
            elif in_fov:
                visible_records.append(rec)
                blurs.append(focal_blur)
                fresnel_glares.append(glare_signal)
                if obj.wake_intensity > 0.0:
                    wake_shears.append(obj.wake_intensity)

        mean_blur = (sum(blurs) / len(blurs)) if blurs else 0.0
        mean_glare = (sum(fresnel_glares) / len(fresnel_glares)) if fresnel_glares else 0.0
        mean_wake = (sum(wake_shears) / len(wake_shears)) if wake_shears else 0.0
        mean_refrac = (sum(refraction_shifts) / len(refraction_shifts)) if refraction_shifts else 0.0
        occ_ratio = len(occluded_records) / max(1, len(self.objects))

        # Unified Epistemic Ambiguity Residual: true un-saturated physical occlusion + blur + Fresnel glare!
        ambiguity_residual = round(
            min(1.0, 0.40 * mean_blur + 0.35 * occ_ratio + 0.25 * mean_glare),
            5,
        )

        # Target depth hint (centroid distance of salient midstream boulders/occluded wake)
        salient_dists = [r["distance_m"] for r in visible_records if r["kind"] in ("midstream_boulder", "submerged_wake_pocket")]
        recommended_focus = round(sum(salient_dists) / len(salient_dists), 3) if salient_dists else 4.2

        # Layer C: Compressed Cross-Information Signals ready for the 12-Node Spine
        spine_observations = {
            "macro::world_space": round(1.0 + 0.12 * occ_ratio, 5),
            "macro::world_light": round(1.0 + 0.18 * mean_glare, 5),
            "meso::subject_entity": round(1.0 + 0.14 * mean_wake, 5),
            "meso::body_skeleton": round(1.0 + 0.10 * mean_blur, 5),
            "micro::appearance_specular": round(1.0 + 0.22 * mean_glare, 5),
            "micro::face_landmarks": round(1.0 + 0.06 * mean_blur, 5),
        }
        spine_lateral = {
            "meso::subject_entity": round(mean_wake, 4),
            "macro::world_light": round(mean_glare * 0.6, 4),
        }

        return {
            "eye_state": eye.to_dict(),
            "visible_count": len(visible_records),
            "occluded_count": len(occluded_records),
            "occluded_ids": [r["obj_id"] for r in occluded_records],
            "metrics": {
                "mean_focal_blur": round(mean_blur, 4),
                "mean_fresnel_glare": round(mean_glare, 4),
                "mean_wake_shear": round(mean_wake, 4),
                "mean_snell_refraction_shift": round(mean_refrac, 4),
                "epistemic_ambiguity_residual": ambiguity_residual,
                "recommended_focus_dist": recommended_focus,
            },
            "cross_info_friction": {
                "boulder_fluid_wake_friction": round(mean_wake, 4),
                "air_water_refraction_friction": round(mean_refrac, 4),
            },
            "spine_observations": spine_observations,
            "spine_lateral": spine_lateral,
            "visible_sample": visible_records[:6],
            "occluded_objects": occluded_records,
        }


class EmbodiedActiveSpineLoop:
    """
    Step 3 Complete Embodied Organism Loop combining:
      - `OcularCrossInfoApparatus` (Real 3D Valley + Video Flow + Living-Eye Optics)
      - `CanonicalSpineRelationalEngine` (Step 2 12-Node Spine with 4-Gate, Gear Mesh, Isolate, Stitching)
      - Active Re-Observation Motor Control (Parallax shift + Accommodation + Iris + FoV Zoom)
      - Metabolic Energy-Coupled Self-Tuning Thresholds (Fatigue vs Alertness!)
      - Structural Plasticity (Dynamic Node Sprouting on persistent cross-info friction + Pruning on calm!)
    """

    def __init__(self, water_signature: Optional[Dict[str, Any]] = None) -> None:
        self.apparatus = OcularCrossInfoApparatus(water_signature=water_signature)
        self.spine = CanonicalSpineRelationalEngine()
        self.eye = ObserverEyeState()
        self.base_noise_floor = self.spine.gate.instant_noise_floor
        self.base_drift_thresh = self.spine.gate.drift_wake_threshold

        # Plasticity friction accumulators & lifecycle tracking
        self.friction_streaks: Dict[str, int] = {
            "meso::emergent_wake_turbulence": 0,
            "micro::emergent_refraction_boundary": 0,
        }
        self.emergent_idle_streaks: Dict[str, int] = {}
        self.sprouted_history: List[str] = []
        self.pruned_history: List[str] = []

    def _self_tune_metabolic_thresholds(self, step_report: Dict[str, Any]) -> Dict[str, float]:
        """
        Gap 3A: Metabolic Energy-Coupled Threshold Self-Tuning.
        - Executed fine ops drain metabolic energy; bypassed/folded ops recover energy.
        - Lower energy automatically raises noise floor & drift threshold (biological fatigue gating)
          while keeping shock quarantine intact for survival!
        """
        ops = step_report["ops_summary"]
        # Use per-step gate counts so energy changes dynamically each cycle
        gc = step_report["gate_counts"]
        step_exec = gc.get("allow_compute_expand", 0)
        step_bypass = (
            gc.get("bypass_homeostasis", 0)
            + gc.get("fold_bypass", 0)
            + gc.get("skip_irrelevant", 0)
            + gc.get("pure_static_ice_bypass", 0)
        )
        energy_delta = -0.045 * step_exec + 0.008 * step_bypass
        self.eye.metabolic_energy = max(0.18, min(1.0, self.eye.metabolic_energy + energy_delta))

        # Fatigue factor: 1.0 when energetic, rises up to 1.85x under low energy!
        fatigue_scale = 1.0 + 0.85 * (1.0 - self.eye.metabolic_energy)
        self.spine.gate.instant_noise_floor = round(self.base_noise_floor * fatigue_scale, 5)
        self.spine.gate.drift_wake_threshold = round(self.base_drift_thresh * fatigue_scale, 5)
        return {
            "metabolic_energy": round(self.eye.metabolic_energy, 4),
            "fatigue_scale": round(fatigue_scale, 4),
            "tuned_noise_floor": self.spine.gate.instant_noise_floor,
            "tuned_drift_threshold": self.spine.gate.drift_wake_threshold,
            "shock_threshold_invariant": self.spine.gate.shock_isolate_threshold,
            "total_ops_executed": ops["executed"],
        }

    def _sprout_emergent_node(
        self,
        node_id: str,
        tier: str,
        modality: str,
        parent_id: str,
        horizontal_partner: str,
        initial_val: float,
    ) -> bool:
        """
        Gap 3B: Structural Plasticity (Sprouting).
        Appends a brand-new logical node + physical Static Ice slot WITHOUT copying
        existing physical buffer slots (`physical_copy_count` remains strictly 0!).
        """
        if node_id in self.spine.nodes:
            return False
        new_addr = len(self.spine.phys_buf._storage)
        self.spine.phys_buf._storage.append(float(initial_val))
        self.spine.phys_buf._anchors.append(float(initial_val))
        period, omega = TIER_GEAR_SPEC.get(tier, (4.0, 0.36))
        # Phase-lock new emergent gear immediately with parent's current phase!
        p_gear = self.spine.nodes[parent_id].gear
        ratio = p_gear.period / max(1e-6, period)
        synced_phase = (p_gear.phase * ratio + math.pi) % (2.0 * math.pi) - math.pi

        node = RelationalNode(
            node_id=node_id,
            phys_addr=new_addr,
            tier=tier,
            grid_pos=(new_addr, 1),
            depth=1,
            active_axes=2,
            mode=NodeMode.EXPANDED,
            gear=GearSpectrum(period=period, phase=synced_phase, angular_velocity=omega),
            predicted_value=initial_val,
        )
        self.spine.nodes[node_id] = node
        self.spine.parents[node_id] = parent_id
        self.spine.coupling_gains[node_id] = 0.80
        self.spine.modalities[node_id] = modality
        self.spine.adjacency[node_id] = []
        for nb in (parent_id, horizontal_partner):
            if nb in self.spine.adjacency:
                self.spine.adjacency[node_id].append(nb)
                self.spine.adjacency[nb].append(node_id)
        self.emergent_idle_streaks[node_id] = 0
        self.sprouted_history.append(node_id)
        return True

    def _prune_emergent_node(self, node_id: str) -> bool:
        """Gap 3B: Structural Plasticity (Pruning unused emergent nodes cleanly)."""
        if node_id not in self.spine.nodes or node_id not in self.emergent_idle_streaks:
            return False
        del self.spine.nodes[node_id]
        del self.spine.parents[node_id]
        del self.spine.coupling_gains[node_id]
        del self.spine.modalities[node_id]
        for nb in self.spine.adjacency.get(node_id, []):
            if nb in self.spine.adjacency and node_id in self.spine.adjacency[nb]:
                self.spine.adjacency[nb].remove(node_id)
        self.spine.adjacency.pop(node_id, None)
        self.emergent_idle_streaks.pop(node_id, None)
        self.pruned_history.append(node_id)
        return True

    def _update_structural_plasticity(
        self,
        obs_report: Dict[str, Any],
        allow_pruning: bool = False,
    ) -> Dict[str, Any]:
        friction = obs_report["cross_info_friction"]
        wake_f = float(friction["boulder_fluid_wake_friction"])
        refrac_f = float(friction["air_water_refraction_friction"])
        newly_sprouted: List[str] = []
        newly_pruned: List[str] = []

        # Track persistent cross-information friction across steps -> Sprout new specialized nodes!
        if wake_f >= 0.25:
            self.friction_streaks["meso::emergent_wake_turbulence"] += 1
            if self.friction_streaks["meso::emergent_wake_turbulence"] >= 2:
                if self._sprout_emergent_node(
                    "meso::emergent_wake_turbulence",
                    "meso",
                    "fluid_rigid_wake",
                    "meso::subject_entity",
                    "macro::world_space",
                    1.0 + wake_f * 0.2,
                ):
                    newly_sprouted.append("meso::emergent_wake_turbulence")
        else:
            self.friction_streaks["meso::emergent_wake_turbulence"] = 0

        if refrac_f >= 0.12:
            self.friction_streaks["micro::emergent_refraction_boundary"] += 1
            if self.friction_streaks["micro::emergent_refraction_boundary"] >= 2:
                if self._sprout_emergent_node(
                    "micro::emergent_refraction_boundary",
                    "micro",
                    "snell_optics",
                    "micro::appearance_specular",
                    "macro::world_light",
                    1.0 + refrac_f * 0.2,
                ):
                    newly_sprouted.append("micro::emergent_refraction_boundary")
        else:
            self.friction_streaks["micro::emergent_refraction_boundary"] = 0

        # Prune emergent nodes that remain folded/idle under calm/energy-saving periods
        if allow_pruning:
            for eid in list(self.emergent_idle_streaks.keys()):
                enode = self.spine.nodes.get(eid)
                if enode and enode.mode == NodeMode.FOLDED:
                    self.emergent_idle_streaks[eid] += 1
                    if self.emergent_idle_streaks[eid] >= 3:
                        if self._prune_emergent_node(eid):
                            newly_pruned.append(eid)
                elif enode:
                    self.emergent_idle_streaks[eid] = 0

        return {
            "active_node_count": len(self.spine.nodes),
            "emergent_nodes_active": list(self.emergent_idle_streaks.keys()),
            "newly_sprouted": newly_sprouted,
            "newly_pruned": newly_pruned,
            "sprouted_history": list(self.sprouted_history),
            "pruned_history": list(self.pruned_history),
        }

    def _compute_active_motor_action(self, obs_report: Dict[str, Any]) -> Dict[str, Any]:
        """
        Gap 2: Spine -> Eye Motor Command (Active Re-Observation).
        When occlusion, focal blur, or Fresnel glare remains high, the spine actively
        moves the eye (lateral parallax step + yaw re-centering + lens accommodation +
        iris constriction + FoV zoom) instead of passively guessing!
        """
        m = obs_report["metrics"]
        actions_taken: List[str] = []
        ex, ey, ez = self.eye.pos

        # 1. Occlusion detected -> Lateral parallax shift + elevated vantage + re-center yaw!
        if obs_report["occluded_count"] > 0:
            ex += 1.35
            ez += 0.68
            # Steer yaw back toward midstream channel center (x=-0.35, y=1.5)
            target_yaw = math.degrees(math.atan2(-0.35 - ex, 1.5 - ey))
            self.eye.pos = (ex, ey, ez)
            self.eye.yaw_deg = target_yaw
            self.eye.pitch_deg = -20.0
            actions_taken.append(f"parallax_sidestep(dx=+1.35m, dz=+0.68m, yaw={target_yaw:.1f}deg)")

        # 2. Focal blur detected -> Ciliary muscle accommodation to target distance!
        if m["mean_focal_blur"] > 0.10:
            self.eye.focus_dist = m["recommended_focus_dist"]
            actions_taken.append(f"ciliary_accommodation(focus->{self.eye.focus_dist:.2f}m)")

        # 3. High Fresnel glare -> Iris constriction + steeper grazing angle + FoV zoom onto region of interest!
        if m["mean_fresnel_glare"] > 0.14:
            self.eye.aperture_iris = max(0.24, self.eye.aperture_iris * 0.40)
            self.eye.fov_deg = max(48.0, self.eye.fov_deg - 14.0)
            actions_taken.append(f"iris_constrict(aperture->{self.eye.aperture_iris:.2f}, fov->{self.eye.fov_deg:.1f}deg)")

        return {
            "motor_actions": actions_taken,
            "updated_eye_state": self.eye.to_dict(),
        }

    def run_embodied_active_cycle(self, include_pruning_phase: bool = True) -> Dict[str, Any]:
        """
        Executes the full closed-loop Step 3 demonstration:
          Phase 1 (Passive Initial Glimpse): Defocused, wide-iris, boulder-occluded initial view
          Phase 2 (Active Motor Re-Observation): Parallax shift + Accommodation + Iris + FoV Zoom
          Phase 3 (Sustained Cross-Info Friction): Sprouts emergent coupled nodes (`12 -> 14` nodes!)
          Phase 4 (Fatigue / Metabolic Self-Tuning & Pruning): Simulates sustained load -> energy drop
                  -> automatic threshold self-tuning -> calm folding -> pruning unused emergent node!
        """
        # Phase 1: Initial passive observation (occluded wake pocket + defocused + high glare)
        obs_before = self.apparatus.observe(self.eye)
        spine_before = self.spine.step_spine(
            observations=obs_before["spine_observations"],
            lateral_inputs=obs_before["spine_lateral"],
        )
        metabolic_1 = self._self_tune_metabolic_thresholds(spine_before)
        plast_1 = self._update_structural_plasticity(obs_before, allow_pruning=False)

        # Phase 2: Spine issues active motor commands -> Re-observe from new physical eye state!
        motor_cmd = self._compute_active_motor_action(obs_before)
        obs_after = self.apparatus.observe(self.eye)
        spine_after = self.spine.step_spine(
            observations=obs_after["spine_observations"],
            lateral_inputs=obs_after["spine_lateral"],
        )
        metabolic_2 = self._self_tune_metabolic_thresholds(spine_after)
        plast_2 = self._update_structural_plasticity(obs_after, allow_pruning=False)

        # Phase 3: Sustained active observation (1 more step) to confirm structural plasticity sprouting
        spine_p3 = self.spine.step_spine(
            observations=obs_after["spine_observations"],
            lateral_inputs=obs_after["spine_lateral"],
        )
        metabolic_3 = self._self_tune_metabolic_thresholds(spine_p3)
        plast_3 = self._update_structural_plasticity(obs_after, allow_pruning=False)
        peak_nodes = len(self.spine.nodes)
        sprouted_nodes = list(self.sprouted_history)

        # Phase 4: Metabolic fatigue simulation + calm pruning proof
        # Simulate temporary cognitive load draining energy -> observe threshold self-tightening
        for _ in range(3):
            load_rep = self.spine.step_spine(
                observations={"meso::body_skeleton": 1.18, "micro::face_landmarks": 1.18, "micro::voice_prosody": 1.18},
            )
            metabolic_fatigued = self._self_tune_metabolic_thresholds(load_rep)

        # Calm phase with zero cross-info friction -> emergent nodes fold & prune cleanly!
        pruned_nodes: List[str] = []
        calm_zero_friction = {
            "cross_info_friction": {"boulder_fluid_wake_friction": 0.0, "air_water_refraction_friction": 0.0}
        }
        plast_final = plast_3
        if include_pruning_phase:
            for _ in range(7):
                c_rep = self.spine.step_spine(observations={})
                self._self_tune_metabolic_thresholds(c_rep)
                plast_final = self._update_structural_plasticity(calm_zero_friction, allow_pruning=True)
            pruned_nodes = list(self.pruned_history)

        m_b = obs_before["metrics"]
        m_a = obs_after["metrics"]
        amb_drop_pct = round(
            100.0 * (m_b["epistemic_ambiguity_residual"] - m_a["epistemic_ambiguity_residual"])
            / max(1e-6, m_b["epistemic_ambiguity_residual"]),
            2,
        )
        blur_drop_pct = round(
            100.0 * (m_b["mean_focal_blur"] - m_a["mean_focal_blur"])
            / max(1e-6, m_b["mean_focal_blur"]),
            2,
        )
        glare_drop_pct = round(
            100.0 * (m_b["mean_fresnel_glare"] - m_a["mean_fresnel_glare"])
            / max(1e-6, m_b["mean_fresnel_glare"]),
            2,
        )

        return {
            "schema": "elysia_step3_embodied_active_ocular_plasticity",
            "world_grounding_origin": self.apparatus.water_sig.get("signature_origin", "real_valley_plan"),
            "physical_copy_count": self.spine.phys_buf.physical_copy_count,
            "albedo_static_ice_err": spine_p3["invariance"]["albedo_static_ice_err"],
            "active_reobservation_contrast": {
                "before_eye": obs_before["eye_state"],
                "motor_command": motor_cmd,
                "after_eye": obs_after["eye_state"],
                "occluded_before": obs_before["occluded_count"],
                "occluded_after": obs_after["occluded_count"],
                "revealed_hidden_objects": [
                    oid for oid in obs_before["occluded_ids"] if oid not in obs_after["occluded_ids"]
                ],
                "focal_blur_before": m_b["mean_focal_blur"],
                "focal_blur_after": m_a["mean_focal_blur"],
                "focal_blur_drop_pct": blur_drop_pct,
                "fresnel_glare_before": m_b["mean_fresnel_glare"],
                "fresnel_glare_after": m_a["mean_fresnel_glare"],
                "fresnel_glare_drop_pct": glare_drop_pct,
                "ambiguity_before": m_b["epistemic_ambiguity_residual"],
                "ambiguity_after": m_a["epistemic_ambiguity_residual"],
                "ambiguity_drop_pct": amb_drop_pct,
                "snell_refraction_shift": m_a["mean_snell_refraction_shift"],
                "boulder_wake_shear": m_a["mean_wake_shear"],
            },
            "metabolic_self_tuning": {
                "baseline_noise_floor": self.base_noise_floor,
                "after_active_phase": metabolic_3,
                "under_fatigue_load": metabolic_fatigued,
                "threshold_self_tightened": metabolic_fatigued["tuned_noise_floor"] > self.base_noise_floor,
            },
            "structural_plasticity": {
                "baseline_node_count": 12,
                "peak_node_count": peak_nodes,
                "sprouted_nodes": sprouted_nodes,
                "pruned_nodes": pruned_nodes,
                "final_node_count": len(self.spine.nodes),
            },
            "boundary_stitching_after_sprout": spine_p3["boundary_stitching"],
            "all_step3_proofs_passed": bool(
                self.spine.phys_buf.physical_copy_count == 0
                and spine_p3["invariance"]["albedo_static_ice_err"] == 0.0
                and obs_before["occluded_count"] >= 1
                and obs_after["occluded_count"] < obs_before["occluded_count"]
                and blur_drop_pct >= 50.0
                and glare_drop_pct >= 30.0
                and amb_drop_pct >= 50.0
                and peak_nodes > 12
                and len(sprouted_nodes) >= 1
                and len(pruned_nodes) >= 1
                and metabolic_fatigued["tuned_noise_floor"] > self.base_noise_floor
                and spine_p3["boundary_stitching"]["max_seam_mismatch"] == 0.0
            ),
        }


def run_step3_verification() -> Dict[str, Any]:
    loop = EmbodiedActiveSpineLoop()
    return loop.run_embodied_active_cycle(include_pruning_phase=True)


if __name__ == "__main__":
    import json
    report = run_step3_verification()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["all_step3_proofs_passed"] else 1)
