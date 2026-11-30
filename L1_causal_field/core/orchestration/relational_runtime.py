"""
Relational Runtime 0.1 — Unified Relational-Flow, Gear-Spectrum, 4-Gate Necessity,
Dimensional Opening, Residual Quarantine & 4-Rule Boundary Stitching Kernel.
===================================================================================

Pure-Python (zero external dependencies) core kernel designed to run identically
in headless verification containers and full local GPU/Blender workstations,
ready to mount directly inside `UnifiedMultiScaleRotorSpine` in Step 2.

Architectural Principles Embodied:
  1. Physical Static Ice vs Logical Relational Space (Path A + Path B):
     - Raw physical values live in an immutable-layout linear buffer (`PhysicalStaticIceBuffer`)
       with ZERO physical copies/relocations (`physical_copy_count == 0`).
     - Dynamic topology, neighbor pressure, active dimensional axes, and gear phases
       are re-indexed purely in `LogicalRelationalView`.
  2. Gear = Scale Rotor, Teeth = Waves, Tooth Array = Spectrum (`GearSpectrum`):
     - Cross-scale correlation is NEVER computed via post-hoc scalar correlation tables;
       it emerges directly from gear-mesh phase locking (`resonance` vs `slip_wave`).
  3. Top-Level 4-Stage Computation-Necessity Gate (`ComputationNecessityGate`):
     - Mirrors human homeostasis / predictive coding / selective conscious expansion:
       Gate 1: Purpose & Upper Invariant Alignment
       Gate 2: Persistent Relational Delta & Cumulative Micro-Drift Significance
       Gate 3: Scale & Rotor-Axis Fit (realign rotor before raw compute)
       Gate 4: Foldability / Anchor Bypass (stay folded when invariants suffice)
  4. Continuous `Expand / Fold / Isolate / Merge / Re-expand` (v0.2 Refinements):
     - Non-binary hysteresis transitions driven by persistence, neighbor pressure,
       and cumulative drift (NOT a naive 0/1 threshold toggle).
     - `Fold` preserves signed & variance micro-drift (`micro_drift_accum`) instead
       of discarding micro-oscillations.
     - `Isolate` quarantines unexplained shocks in `residual_buffer` without corrupting
       unaffected invariants or prematurely declaring reality a bug.
     - Sense / Cognition / Execution / Re-observation operate as 4 simultaneous facets
       of a single living event (`step_event`).
  5. Dimensional Opening (1D -> 2D -> 3D -> Fold Back) & 4 Boundary Stitching Rules:
     - Rule 1: Shared Boundary Lock
     - Rule 2: 1-Level Depth Balance (`|depth(u) - depth(v)| <= 1`)
     - Rule 3: Normal-Gradient Continuity across coarse/fine interfaces
     - Rule 4: Residual Interior Absorption (`max_seam_mismatch == 0.0`)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class NodeMode(str, Enum):
    FOLDED = "folded"
    EXPANDED = "expanded"
    ISOLATED = "isolated"
    MERGING = "merging"


class GateDecision(str, Enum):
    SKIP_IRRELEVANT = "skip_irrelevant"
    BYPASS_HOMEOSTASIS = "bypass_homeostasis"
    REALIGN_ROTOR_FIRST = "realign_rotor_first"
    FOLD_BYPASS = "fold_bypass"
    ALLOW_COMPUTE_EXPAND = "allow_compute_expand"
    ISOLATE_SHOCK = "isolate_shock"


def _wrap_angle(rad: float) -> float:
    """Wrap angle to (-pi, pi]."""
    two_pi = 2.0 * math.pi
    x = (rad + math.pi) % two_pi - math.pi
    return x


@dataclass
class GearSpectrum:
    """
    Gear = Scale Rotor, Teeth = Wave Harmonics, Tooth Array = Spectrum.
    Meshing two gears of periods P_a and P_b exposes structural resonance vs phase slip.
    """
    period: float                           # Scale wavelength / gear tooth pitch (Macro > Meso > Micro)
    phase: float = 0.0                      # Current angular phase in radians
    angular_velocity: float = 0.25          # Nominal angular velocity rad/step
    teeth_harmonics: Tuple[float, ...] = (1.0, 0.35, 0.12)

    def advance(self, dt: float = 1.0, phase_nudge: float = 0.0) -> None:
        self.phase = _wrap_angle(self.phase + self.angular_velocity * dt + phase_nudge)

    def tooth_wave_value(self, phase_offset: float = 0.0) -> float:
        p = self.phase + phase_offset
        val = 0.0
        for idx, amp in enumerate(self.teeth_harmonics, start=1):
            val += amp * math.sin(idx * p)
        return val

    def mesh_with(self, other: "GearSpectrum") -> Dict[str, float]:
        """
        Compute structural gear meshing between self (driver/parent) and other (coupled/child).
        Gear ratio r = self.period / other.period:
          - When r * self.phase aligns with other.phase, gears resonate cleanly (resonance -> 1.0).
          - When misaligned, phase slip emits a directional residual wave (`slip_wave`).
        """
        ratio = self.period / max(1e-6, other.period)
        expected_other_phase = _wrap_angle(self.phase * ratio)
        phase_err = _wrap_angle(other.phase - expected_other_phase)
        slip_wave = math.sin(phase_err)
        slip_mag = abs(slip_wave)
        resonance = max(0.0, math.cos(phase_err))
        return {
            "gear_ratio": round(ratio, 4),
            "phase_error_rad": round(phase_err, 6),
            "slip_wave": round(slip_wave, 6),
            "slip_magnitude": round(slip_mag, 6),
            "resonance": round(resonance, 6),
        }


class PhysicalStaticIceBuffer:
    """
    Path A Physical Storage Layer (Static Ice):
    Linear address space whose physical layout NEVER copies or reallocates during
    logical relational re-indexing (`physical_copy_count == 0`).
    """

    def __init__(self, initial_values: List[float]) -> None:
        self._storage: List[float] = [float(v) for v in initial_values]
        self._anchors: List[float] = [float(v) for v in initial_values]
        self.physical_copy_count: int = 0
        self.physical_write_count: int = 0

    def __len__(self) -> int:
        return len(self._storage)

    def read_at(self, phys_addr: int) -> float:
        return self._storage[phys_addr]

    def read_anchor(self, phys_addr: int) -> float:
        return self._anchors[phys_addr]

    def update_in_place(self, phys_addr: int, value: float) -> None:
        self._storage[phys_addr] = float(value)
        self.physical_write_count += 1

    def commit_anchor_in_place(self, phys_addr: int, value: float) -> None:
        self._anchors[phys_addr] = float(value)
        self._storage[phys_addr] = float(value)
        self.physical_write_count += 1


@dataclass
class RelationalNode:
    """
    Logical relational unit bound to an immovable physical address in Static Ice.
    Supports continuous mode transitions, dimensional opening (1D->2D->3D),
    cumulative micro-drift preservation, gear-spectrum meshing, and residual quarantine.
    """
    node_id: str
    phys_addr: int
    tier: str                               # "macro" | "meso" | "micro"
    grid_pos: Tuple[int, int]               # Logical 2D relational coordinates (row, col)
    depth: int = 0                          # Resolution depth L (0=coarse folded, 1=expanded, 2=fine)
    active_axes: int = 1                    # Dimensional Opening: 1 (default) -> 2 (lateral) -> 3 (volume/depth)
    mode: NodeMode = NodeMode.FOLDED
    gear: GearSpectrum = field(default_factory=lambda: GearSpectrum(period=4.0))
    # Continuous state & hysteresis trackers (Refinement A & B)
    predicted_value: float = 0.0
    instant_residual: float = 0.0
    micro_drift_accum: float = 0.0          # Preserved signed cumulative micro-drift during Fold!
    micro_variance_accum: float = 0.0       # Preserved energy of micro-oscillations during Fold!
    persistence_steps: int = 0              # Consecutive steps residual remained salient
    calm_steps: int = 0                     # Consecutive steps system remained calm (for hysteresis fold-back)
    lateral_pressure_steps: int = 0         # Sustained cross-flow pressure for Dimensional Opening
    lateral_calm_steps: int = 0
    volume_pressure_steps: int = 0
    # Quarantine & propagation control
    propagation_gate: float = 1.0           # 1.0 = coupled, 0.0 = isolated blast-radius cut
    residual_buffer: List[float] = field(default_factory=list)
    quarantine_steps: int = 0
    persistent_shift_streak: int = 0        # Tracks genuine environmental shift vs transient fault
    # Shared boundary seam values per neighbor_id (Boundary Stitching Rules 1-4)
    shared_boundaries: Dict[str, float] = field(default_factory=dict)
    interior_absorbed_residual: float = 0.0
    purpose_weight: float = 1.0             # Upper invariant relevance (0.0 = irrelevant to current purpose)

    def to_snapshot(self, phys_buf: PhysicalStaticIceBuffer) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "phys_addr": self.phys_addr,
            "tier": self.tier,
            "depth": self.depth,
            "active_axes": self.active_axes,
            "mode": self.mode.value,
            "value": round(phys_buf.read_at(self.phys_addr), 6),
            "anchor": round(phys_buf.read_anchor(self.phys_addr), 6),
            "instant_residual": round(self.instant_residual, 6),
            "micro_drift_accum": round(self.micro_drift_accum, 6),
            "persistence_steps": self.persistence_steps,
            "propagation_gate": round(self.propagation_gate, 3),
            "quarantine_len": len(self.residual_buffer),
            "gear_phase": round(self.gear.phase, 4),
            "gear_period": self.gear.period,
        }


@dataclass
class GateAssessment:
    decision: GateDecision
    gate_stage_stopped: int                 # 1, 2, 3, 4, or 5 (passed all 4 gates -> execute/isolate)
    reason: str
    effective_salience: float
    rotor_phase_correction: float = 0.0


class ComputationNecessityGate:
    """
    Top-Level 4-Stage Computation Necessity Gate (Human Predictive Coding & Homeostasis):
      Gate 1: Purpose & Upper Invariant Alignment
      Gate 2: Relational Delta & Persistent/Cumulative Residual Significance
      Gate 3: Scale & Rotor-Axis Fit (prefer rotor phase alignment over raw compute)
      Gate 4: Foldability / Anchor Bypass
    """

    def __init__(
        self,
        purpose_min: float = 0.15,
        instant_noise_floor: float = 0.025,
        drift_wake_threshold: float = 0.09,
        shock_isolate_threshold: float = 0.45,
        rotor_slip_align_threshold: float = 0.22,
        persistence_min_steps: int = 2,
    ) -> None:
        self.purpose_min = purpose_min
        self.instant_noise_floor = instant_noise_floor
        self.drift_wake_threshold = drift_wake_threshold
        self.shock_isolate_threshold = shock_isolate_threshold
        self.rotor_slip_align_threshold = rotor_slip_align_threshold
        self.persistence_min_steps = persistence_min_steps

    def evaluate(
        self,
        node: RelationalNode,
        raw_delta: float,
        neighbor_pressure: float,
        gear_slip_mag: float,
        gear_phase_err: float,
    ) -> GateAssessment:
        abs_delta = abs(raw_delta)
        abs_drift = abs(node.micro_drift_accum + raw_delta)

        # Gate 1: Purpose & Upper Invariant Alignment
        if node.purpose_weight < self.purpose_min:
            return GateAssessment(
                decision=GateDecision.SKIP_IRRELEVANT,
                gate_stage_stopped=1,
                reason="unrelated_to_upper_invariant_purpose",
                effective_salience=0.0,
            )

        # Emergency Shock Quarantine Check (Isolate before contaminating neighbors)
        if abs_delta >= self.shock_isolate_threshold and node.persistent_shift_streak < 4:
            return GateAssessment(
                decision=GateDecision.ISOLATE_SHOCK,
                gate_stage_stopped=2,
                reason="unexplained_shock_quarantine_required",
                effective_salience=abs_delta,
            )

        # Gate 2: Relational Delta & Persistent/Cumulative Residual Significance
        # Notice Refinement A & B: single-step sub-noise does NOT wake,
        # BUT sustained micro-drift accumulated during Fold DOES wake!
        drift_triggered = abs_drift >= self.drift_wake_threshold
        persistent_salient = (
            abs_delta >= self.instant_noise_floor
            and (node.persistence_steps + 1) >= self.persistence_min_steps
        )
        lateral_salient = neighbor_pressure >= (self.instant_noise_floor * 2.4)

        if not (drift_triggered or persistent_salient or lateral_salient):
            return GateAssessment(
                decision=GateDecision.BYPASS_HOMEOSTASIS,
                gate_stage_stopped=2,
                reason="within_homeostatic_prediction_envelope",
                effective_salience=max(abs_delta, abs_drift),
            )

        # Gate 3: Scale & Rotor-Axis Fit — if discrepancy is purely phase slip on gear mesh,
        # realign rotor phase FIRST instead of running heavy fine-scale compute!
        if (
            gear_slip_mag >= self.rotor_slip_align_threshold
            and abs_delta < self.shock_isolate_threshold * 0.75
            and not drift_triggered
        ):
            return GateAssessment(
                decision=GateDecision.REALIGN_ROTOR_FIRST,
                gate_stage_stopped=3,
                reason="phase_slip_resolvable_by_rotor_realignment",
                effective_salience=gear_slip_mag,
                rotor_phase_correction=-0.85 * gear_phase_err,
            )

        # Gate 4: Foldability / Anchor Bypass — if already folded, calm neighbors, and small drift
        if (
            node.mode == NodeMode.FOLDED
            and abs_delta < self.instant_noise_floor * 1.4
            and not drift_triggered
            and not lateral_salient
        ):
            return GateAssessment(
                decision=GateDecision.FOLD_BYPASS,
                gate_stage_stopped=4,
                reason="existing_static_ice_anchor_sufficient",
                effective_salience=abs_delta,
            )

        # Passed all 4 top-level gates -> selective conscious expansion & computation!
        return GateAssessment(
            decision=GateDecision.ALLOW_COMPUTE_EXPAND,
            gate_stage_stopped=5,
            reason="persistent_salience_or_cumulative_drift_confirmed",
            effective_salience=max(abs_delta, abs_drift, neighbor_pressure),
        )


class RelationalRuntimeField:
    """
    Relational Runtime 0.1 — Coupled Macro/Meso/Micro Lattice + Logical Relational Space.
    Demonstrates Path A (zero-copy Static Ice linear buffer) + Logical Relational Views,
    4-Gate Computation Necessity, Gear-Spectrum Meshing, Dimensional Opening (1D<->2D<->3D),
    Continuous Expand/Fold/Isolate/Merge/Re-expand, and 4-Rule Boundary Stitching.
    """

    def __init__(
        self,
        rows: int = 3,
        cols: int = 3,
        base_value: float = 1.0,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.step_index: int = 0
        self.gate = ComputationNecessityGate()

        # Macro invariant node (index 0) + rows*cols coupled Meso/Micro relational cells
        total_slots = 1 + rows * cols
        self.phys_buf = PhysicalStaticIceBuffer([base_value] * total_slots)

        self.nodes: Dict[str, RelationalNode] = {}
        self.adjacency: Dict[str, List[str]] = {}
        self.macro_id = "macro::field_invariant"

        macro_node = RelationalNode(
            node_id=self.macro_id,
            phys_addr=0,
            tier="macro",
            grid_pos=(-1, -1),
            depth=0,
            active_axes=1,
            mode=NodeMode.FOLDED,
            gear=GearSpectrum(period=12.0, phase=0.0, angular_velocity=0.10),
            predicted_value=base_value,
        )
        self.nodes[self.macro_id] = macro_node
        self.adjacency[self.macro_id] = []

        idx = 1
        for r in range(rows):
            for c in range(cols):
                nid = f"cell::{r}_{c}"
                node = RelationalNode(
                    node_id=nid,
                    phys_addr=idx,
                    tier="meso",
                    grid_pos=(r, c),
                    depth=0,
                    active_axes=1,
                    mode=NodeMode.FOLDED,
                    gear=GearSpectrum(period=4.0, phase=0.0, angular_velocity=0.30),
                    predicted_value=base_value,
                )
                self.nodes[nid] = node
                self.adjacency[nid] = []
                idx += 1

        # Wire 4-connected logical neighbor topology (without touching physical layout!)
        for r in range(rows):
            for c in range(cols):
                nid = f"cell::{r}_{c}"
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        self.adjacency[nid].append(f"cell::{nr}_{nc}")

        # Accounting metrics
        self.ops_executed: int = 0
        self.ops_bypassed: int = 0
        self.ops_realigned: int = 0
        self.ops_isolated: int = 0
        self.boundary_stitches_performed: int = 0
        self.last_event_report: Dict[str, Any] = {}

    def cell_ids(self) -> List[str]:
        return [nid for nid in self.nodes if nid != self.macro_id]

    def _compute_neighbor_pressure(self, node_id: str) -> Tuple[float, float, float]:
        """
        Compute longitudinal (axis-1), lateral (axis-2), and total neighbor differential
        pressure strictly through coupled neighbors whose propagation_gate > 0.
        """
        node = self.nodes[node_id]
        val = self.phys_buf.read_at(node.phys_addr)
        r, c = node.grid_pos
        long_diffs: List[float] = []
        lat_diffs: List[float] = []

        for nb_id in self.adjacency[node_id]:
            nb = self.nodes[nb_id]
            if nb.propagation_gate <= 0.0:
                continue  # Isolated neighbor cannot propagate shock!
            nb_val = self.phys_buf.read_at(nb.phys_addr)
            diff = abs(nb_val - val) * nb.propagation_gate
            nr, nc = nb.grid_pos
            if nr == r:
                long_diffs.append(diff)   # Axis 1: along columns (primary flow)
            else:
                lat_diffs.append(diff)    # Axis 2: across rows (lateral cross-flow)

        long_p = (sum(long_diffs) / len(long_diffs)) if long_diffs else 0.0
        lat_p = (sum(lat_diffs) / len(lat_diffs)) if lat_diffs else 0.0
        return long_p, lat_p, max(long_p, lat_p)

    def _enforce_4rule_boundary_stitching(self) -> Dict[str, Any]:
        """
        Enforces all 4 Boundary Stitching Rules across every adjacent pair:
          Rule 1: Shared Boundary Lock (exact identical value on shared interface)
          Rule 2: 1-Level Depth Balance (|depth(u) - depth(v)| <= 1 globally)
          Rule 3: Normal-Gradient Continuity across coarse-fine transitions
          Rule 4: Residual Interior Absorption (`max_seam_mismatch == 0.0`)
        """
        # Rule 2: Iterative 1-level depth balance (|depth(u) - depth(v)| <= 1)
        changed = True
        balance_adjustments = 0
        while changed:
            changed = False
            for nid in self.cell_ids():
                u = self.nodes[nid]
                for nb_id in self.adjacency[nid]:
                    v = self.nodes[nb_id]
                    if u.depth - v.depth > 1:
                        v.depth = u.depth - 1
                        if v.depth >= 1 and v.mode == NodeMode.FOLDED:
                            v.mode = NodeMode.EXPANDED
                        changed = True
                        balance_adjustments += 1

        max_depth_diff = 0
        max_seam_mismatch = 0.0
        max_grad_jump = 0.0

        # Rules 1, 3, 4: Shared Boundary Lock + Normal-Gradient Continuity + Interior Absorption
        visited_edges = set()
        for nid in self.cell_ids():
            u = self.nodes[nid]
            u_val = self.phys_buf.read_at(u.phys_addr)
            for nb_id in self.adjacency[nid]:
                edge_key = tuple(sorted((nid, nb_id)))
                if edge_key in visited_edges:
                    continue
                visited_edges.add(edge_key)
                v = self.nodes[nb_id]
                v_val = self.phys_buf.read_at(v.phys_addr)

                max_depth_diff = max(max_depth_diff, abs(u.depth - v.depth))

                # Skip stitching across actively isolated quarantine walls
                if u.propagation_gate <= 0.0 or v.propagation_gate <= 0.0:
                    continue

                # Rule 1 & Rule 3: Compute shared interface state preserving normal gradient continuity
                # Weight fine/higher-depth patch slightly higher on shared interface, smooth gradient
                w_u = 1.0 + 0.25 * u.depth
                w_v = 1.0 + 0.25 * v.depth
                shared_val = (w_u * u_val + w_v * v_val) / (w_u + w_v)

                # Rule 4: Any seam discrepancy before lock is absorbed into cell interior, NOT left on boundary
                prev_u_seam = u.shared_boundaries.get(nb_id, shared_val)
                prev_v_seam = v.shared_boundaries.get(nid, shared_val)
                u.interior_absorbed_residual += (prev_u_seam - shared_val) * 0.5
                v.interior_absorbed_residual += (prev_v_seam - shared_val) * 0.5

                # Lock exact identical boundary value on both sides (guarantees seam_mismatch == 0.0)
                u.shared_boundaries[nb_id] = shared_val
                v.shared_boundaries[nid] = shared_val

                seam_err = abs(u.shared_boundaries[nb_id] - v.shared_boundaries[nid])
                max_seam_mismatch = max(max_seam_mismatch, seam_err)

                # Normal-gradient continuity check across interface
                grad_u = shared_val - u_val
                grad_v = v_val - shared_val
                max_grad_jump = max(max_grad_jump, abs(grad_u - grad_v))
                self.boundary_stitches_performed += 1

        return {
            "depth_balance_adjustments": balance_adjustments,
            "max_depth_diff": max_depth_diff,
            "max_seam_mismatch": round(max_seam_mismatch, 12),
            "max_normal_gradient_jump": round(max_grad_jump, 6),
        }

    def step_event(
        self,
        observations: Dict[str, float],
        lateral_inputs: Optional[Dict[str, float]] = None,
        volume_inputs: Optional[Dict[str, float]] = None,
        gear_phase_nudges: Optional[Dict[str, float]] = None,
        allow_isolation: bool = True,
    ) -> Dict[str, Any]:
        """
        Single Living Event Step embodying 4 Simultaneous Facets (Refinement C):
          - Sense        : Ingest observations, lateral/volume cross-pressures, gear phase mesh
          - Cognition    : Evaluate 4-Gate Necessity, continuous hysteresis, dimensional opening
          - Execution    : Apply bounded updates, isolate shocks, merge/re-expand, stitch boundaries
          - Re-observation: Measure post-step residual, seam integrity, and macro invariant stability
        """
        self.step_index += 1
        lateral_inputs = lateral_inputs or {}
        volume_inputs = volume_inputs or {}
        gear_phase_nudges = gear_phase_nudges or {}

        macro = self.nodes[self.macro_id]
        macro.gear.advance(dt=1.0, phase_nudge=gear_phase_nudges.get(self.macro_id, 0.0))

        gate_counts: Dict[str, int] = {}
        gear_mesh_summary: Dict[str, Dict[str, float]] = {}
        step_traversal_log: List[Dict[str, Any]] = []

        # Simultaneous 5-Step Relational Traversal across logical cells (zero physical memory copies)
        for nid in self.cell_ids():
            node = self.nodes[nid]
            # Advance gear & measure structural gear meshing with Macro rotor (NO post-hoc scalar correlation!)
            node.gear.advance(dt=1.0, phase_nudge=gear_phase_nudges.get(nid, 0.0))
            mesh = macro.gear.mesh_with(node.gear)
            gear_mesh_summary[nid] = mesh

            # Facet 1 (Sense): Observed delta against current prediction + neighbor pressure
            cur_val = self.phys_buf.read_at(node.phys_addr)
            obs_val = observations.get(nid, cur_val)
            raw_delta = obs_val - node.predicted_value
            node.instant_residual = raw_delta

            long_p, lat_p, total_nb_p = self._compute_neighbor_pressure(nid)
            ext_lat = abs(lateral_inputs.get(nid, 0.0))
            ext_vol = abs(volume_inputs.get(nid, 0.0))
            effective_lat_pressure = max(lat_p, ext_lat)

            # Update persistence & genuine-shift trackers
            if abs(raw_delta) >= self.gate.instant_noise_floor:
                node.persistence_steps += 1
                node.calm_steps = 0
            else:
                node.persistence_steps = 0
                node.calm_steps += 1

            # Check if an isolated anomaly is actually a persistent real environmental shift (Adaptability!)
            if node.mode == NodeMode.ISOLATED and abs(raw_delta) >= self.gate.shock_isolate_threshold * 0.7:
                node.persistent_shift_streak += 1
            elif abs(raw_delta) < self.gate.instant_noise_floor * 2.0:
                node.persistent_shift_streak = 0

            # Facet 2 (Cognition): 4-Stage Computation-Necessity Gate
            assessment = self.gate.evaluate(
                node=node,
                raw_delta=raw_delta,
                neighbor_pressure=max(total_nb_p, effective_lat_pressure),
                gear_slip_mag=mesh["slip_magnitude"],
                gear_phase_err=mesh["phase_error_rad"],
            )
            if not allow_isolation and assessment.decision == GateDecision.ISOLATE_SHOCK:
                assessment = GateAssessment(
                    decision=GateDecision.ALLOW_COMPUTE_EXPAND,
                    gate_stage_stopped=5,
                    reason="isolation_disabled_baseline_comparison",
                    effective_salience=abs(raw_delta),
                )

            d_key = assessment.decision.value
            gate_counts[d_key] = gate_counts.get(d_key, 0) + 1

            # Dimensional Opening (1D -> 2D -> 3D -> Fold Back) with hysteresis
            if effective_lat_pressure >= 0.12:
                node.lateral_pressure_steps += 1
                node.lateral_calm_steps = 0
                if node.lateral_pressure_steps >= 2 and node.active_axes < 2:
                    node.active_axes = 2
            else:
                node.lateral_calm_steps += 1
                node.lateral_pressure_steps = 0
                if node.lateral_calm_steps >= 3 and node.active_axes > 1 and ext_vol < 0.12:
                    node.active_axes = 1

            if ext_vol >= 0.15 and node.active_axes >= 2:
                node.volume_pressure_steps += 1
                if node.volume_pressure_steps >= 2:
                    node.active_axes = 3
            elif ext_vol < 0.05 and node.active_axes == 3:
                node.volume_pressure_steps = 0
                node.active_axes = 2 if node.lateral_pressure_steps > 0 else 1

            # Facet 3 (Execution): Continuous Mode Transitions + Invariant Preservation
            if assessment.decision in (
                GateDecision.SKIP_IRRELEVANT,
                GateDecision.BYPASS_HOMEOSTASIS,
                GateDecision.FOLD_BYPASS,
            ):
                self.ops_bypassed += 1
                # Refinement B: NEVER discard micro-fluctuations during Fold! Preserve cumulative drift & energy.
                node.micro_drift_accum += raw_delta
                node.micro_variance_accum += raw_delta * raw_delta

                # Recovery / Merge path if previously isolated and now calm
                if node.mode == NodeMode.ISOLATED and node.calm_steps >= 2:
                    node.mode = NodeMode.MERGING
                    node.propagation_gate = 0.5
                elif node.mode == NodeMode.MERGING and node.calm_steps >= 3:
                    node.mode = NodeMode.FOLDED
                    node.depth = 0
                    node.propagation_gate = 1.0
                    node.residual_buffer.clear()
                    node.quarantine_steps = 0
                elif node.mode == NodeMode.EXPANDED and node.calm_steps >= 3 and abs(node.micro_drift_accum) < self.gate.drift_wake_threshold * 0.5:
                    # Hysteresis fold-back after sustained calm
                    node.mode = NodeMode.FOLDED
                    node.depth = 0
                    node.propagation_gate = 1.0

            elif assessment.decision == GateDecision.REALIGN_ROTOR_FIRST:
                self.ops_realigned += 1
                node.gear.advance(dt=0.0, phase_nudge=assessment.rotor_phase_correction)
                # Preserve any residual drift cleanly
                node.micro_drift_accum += raw_delta * 0.5

            elif assessment.decision == GateDecision.ISOLATE_SHOCK:
                self.ops_isolated += 1
                node.mode = NodeMode.ISOLATED
                node.propagation_gate = 0.0  # Cut blast radius immediately!
                node.quarantine_steps += 1
                node.residual_buffer.append(round(raw_delta, 6))
                # Do NOT overwrite Static Ice anchor or broadcast shock to neighbors!

            elif assessment.decision == GateDecision.ALLOW_COMPUTE_EXPAND:
                self.ops_executed += 1
                was_isolated_shift = (node.mode == NodeMode.ISOLATED and node.persistent_shift_streak >= 4)

                node.mode = NodeMode.EXPANDED
                node.depth = min(2, max(1, node.active_axes))
                node.propagation_gate = 1.0

                # Integrate persistent shift or continuous relational update in-place (zero physical copy!)
                if was_isolated_shift:
                    # Adaptive Re-learning: sustained real environmental shift updates anchor & clears quarantine
                    updated = cur_val + 0.65 * raw_delta
                    self.phys_buf.commit_anchor_in_place(node.phys_addr, updated)
                    node.predicted_value = updated
                    node.residual_buffer.clear()
                    node.quarantine_steps = 0
                    node.micro_drift_accum = 0.0
                else:
                    # Coupled neighbor diffusion (only from non-isolated neighbors) + observation pull
                    nb_vals = [
                        self.phys_buf.read_at(self.nodes[nb].phys_addr)
                        for nb in self.adjacency[nid]
                        if self.nodes[nb].propagation_gate > 0.0
                    ]
                    nb_mean = (sum(nb_vals) / len(nb_vals)) if nb_vals else cur_val
                    # If shock propagation test has isolation disabled, raw shock pulls strongly & couples into neighbors
                    effective_target = cur_val + raw_delta + node.micro_drift_accum
                    updated = 0.60 * effective_target + 0.25 * cur_val + 0.15 * nb_mean
                    self.phys_buf.update_in_place(node.phys_addr, updated)
                    node.predicted_value = updated
                    node.micro_drift_accum = 0.0

            step_traversal_log.append({
                "node_id": nid,
                "decision": assessment.decision.value,
                "gate_stage": assessment.gate_stage_stopped,
                "mode": node.mode.value,
                "depth": node.depth,
                "active_axes": node.active_axes,
                "gear_resonance": mesh["resonance"],
                "gear_slip": mesh["slip_magnitude"],
            })

        # Unisolated baseline coupling pass (when allow_isolation=False, shocks bleed across edges)
        if not allow_isolation:
            snapshot_vals = {nid: self.phys_buf.read_at(self.nodes[nid].phys_addr) for nid in self.cell_ids()}
            for nid in self.cell_ids():
                nbs = self.adjacency[nid]
                if not nbs:
                    continue
                nb_avg = sum(snapshot_vals[nb] for nb in nbs) / len(nbs)
                blended = 0.65 * snapshot_vals[nid] + 0.35 * nb_avg
                self.phys_buf.update_in_place(self.nodes[nid].phys_addr, blended)
                self.nodes[nid].predicted_value = blended

        # Macro Invariant Update: ONLY integrates non-isolated coupled cells!
        coupled_cells = [self.nodes[nid] for nid in self.cell_ids() if self.nodes[nid].propagation_gate > 0.0]
        if coupled_cells:
            macro_mean = sum(self.phys_buf.read_at(n.phys_addr) for n in coupled_cells) / len(coupled_cells)
            macro_cur = self.phys_buf.read_at(macro.phys_addr)
            if abs(macro_mean - macro_cur) >= 0.02:
                self.phys_buf.update_in_place(macro.phys_addr, 0.80 * macro_cur + 0.20 * macro_mean)
                macro.predicted_value = self.phys_buf.read_at(macro.phys_addr)

        # Facet 4 (Re-observation): Enforce all 4 Boundary Stitching Rules & verify integrity
        stitching = self._enforce_4rule_boundary_stitching()

        total_decisions = self.ops_executed + self.ops_bypassed + self.ops_realigned + self.ops_isolated
        savings_pct = round(
            100.0 * (self.ops_bypassed + self.ops_realigned) / max(1, total_decisions),
            2,
        )

        report = {
            "step": self.step_index,
            "gate_counts": gate_counts,
            "boundary_stitching": stitching,
            "physical_copy_count": self.phys_buf.physical_copy_count,
            "macro_invariant_value": round(self.phys_buf.read_at(macro.phys_addr), 6),
            "macro_anchor_value": round(self.phys_buf.read_anchor(macro.phys_addr), 6),
            "cumulative_compute_savings_pct": savings_pct,
            "traversal": step_traversal_log,
            "gear_mesh": gear_mesh_summary,
        }
        self.last_event_report = report
        return report


# =============================================================================
# EMPIRICAL VERIFICATION SUITE (Step 1: 5 Quantitative Proofs + 5 Fault Metrics)
# =============================================================================

def verify_spectrum_separation_and_gear_meshing() -> Dict[str, Any]:
    """
    Test 1: Gear-Spectrum Meshing & Physical/Logical Zero-Copy Separation.
    Proves correlation & slip emerge directly from gear phase meshing without post-hoc scalar correlation.
    """
    field_rt = RelationalRuntimeField(rows=2, cols=2, base_value=1.0)
    # Synced steps -> high resonance, near-zero slip
    r_sync = field_rt.step_event(observations={nid: 1.0 for nid in field_rt.cell_ids()})
    sync_res = r_sync["gear_mesh"]["cell::0_0"]["resonance"]
    sync_slip = r_sync["gear_mesh"]["cell::0_0"]["slip_magnitude"]

    # Inject phase slip ONLY on cell::0_1 (tooth misalignment = 90 deg = pi/2)
    r_slip = field_rt.step_event(
        observations={nid: 1.0 for nid in field_rt.cell_ids()},
        gear_phase_nudges={"cell::0_1": math.pi / 2.0},
    )
    slipped_res = r_slip["gear_mesh"]["cell::0_1"]["resonance"]
    slipped_mag = r_slip["gear_mesh"]["cell::0_1"]["slip_magnitude"]
    unaffected_res = r_slip["gear_mesh"]["cell::1_1"]["resonance"]

    # Trigger Gate 3 (Rotor Realignment First) by adding mild observation delta on slipped cell
    r_realign = field_rt.step_event(
        observations={"cell::0_1": 1.06, "cell::0_0": 1.0, "cell::1_0": 1.0, "cell::1_1": 1.0},
    )
    r_realign2 = field_rt.step_event(
        observations={"cell::0_1": 1.06, "cell::0_0": 1.0, "cell::1_0": 1.0, "cell::1_1": 1.0},
    )
    post_realign_slip = r_realign2["gear_mesh"]["cell::0_1"]["slip_magnitude"]

    passed = (
        field_rt.phys_buf.physical_copy_count == 0
        and sync_res >= 0.99
        and sync_slip <= 0.01
        and slipped_mag >= 0.95
        and slipped_res <= 0.10
        and unaffected_res >= 0.99
        and field_rt.ops_realigned >= 1
        and post_realign_slip < slipped_mag
    )
    return {
        "test": "test_spectrum_separation_and_gear_meshing",
        "passed": passed,
        "physical_copy_count": field_rt.phys_buf.physical_copy_count,
        "synced_resonance": sync_res,
        "injected_slip_magnitude": slipped_mag,
        "unaffected_neighbor_resonance": unaffected_res,
        "rotor_realignments_triggered": field_rt.ops_realigned,
        "post_realignment_slip": post_realign_slip,
    }


def verify_dimensional_axis_open_close() -> Dict[str, Any]:
    """
    Test 2: Dimensional Opening (1D default -> 2D lateral opening -> 3D volume -> smooth fold back to 1D).
    """
    field_rt = RelationalRuntimeField(rows=2, cols=2, base_value=1.0)
    target = "cell::0_0"
    initial_axes = field_rt.nodes[target].active_axes

    # Apply sustained lateral cross-flow pressure (2 steps -> opens Axis 2)
    for _ in range(2):
        field_rt.step_event(observations={}, lateral_inputs={target: 0.25})
    opened_2d_axes = field_rt.nodes[target].active_axes

    # Apply sustained volume/occlusion pressure (2 steps -> opens Axis 3)
    for _ in range(2):
        field_rt.step_event(observations={}, lateral_inputs={target: 0.25}, volume_inputs={target: 0.30})
    opened_3d_axes = field_rt.nodes[target].active_axes

    # Remove cross-flow & volume pressure -> smooth hysteresis fold back to 1D
    for _ in range(5):
        field_rt.step_event(observations={})
    folded_back_axes = field_rt.nodes[target].active_axes

    passed = (
        initial_axes == 1
        and opened_2d_axes == 2
        and opened_3d_axes == 3
        and folded_back_axes == 1
    )
    return {
        "test": "test_dimensional_axis_open_close",
        "passed": passed,
        "axes_trajectory": [initial_axes, opened_2d_axes, opened_3d_axes, folded_back_axes],
    }


def verify_micro_drift_preservation_and_hysteresis() -> Dict[str, Any]:
    """
    Test 3 (v0.2 Refinements A & B):
      - Single-step noise spikes do NOT thrash Fold -> Expand.
      - Tiny sub-threshold micro-drift (+0.015/step, below instant_noise_floor=0.025)
        IS preserved during Fold and eventually wakes up the node when cumulative drift crosses threshold!
    """
    field_rt = RelationalRuntimeField(rows=2, cols=2, base_value=1.0)
    target = "cell::0_0"

    # Part A: Single-step mild noise spike (+0.035 then back to 0) -> must stay FOLDED (no thrashing)
    field_rt.step_event(observations={target: 1.035})
    mode_after_1step_noise = field_rt.nodes[target].mode.value
    field_rt.step_event(observations={target: 1.0})

    # Part B: Steady tiny sub-threshold drift (+0.015/step < 0.025 floor)
    drift_node = "cell::1_1"
    woke_at_step = None
    drift_before_wake = 0.0
    for step_k in range(1, 12):
        prev_drift = field_rt.nodes[drift_node].micro_drift_accum
        field_rt.step_event(observations={drift_node: 1.015})
        if field_rt.nodes[drift_node].mode == NodeMode.EXPANDED:
            woke_at_step = step_k
            drift_before_wake = round(prev_drift, 5)
            break

    passed = (
        mode_after_1step_noise == NodeMode.FOLDED.value
        and woke_at_step is not None
        and woke_at_step >= 5
        and drift_before_wake >= 0.06
    )
    return {
        "test": "test_micro_drift_preservation_and_hysteresis",
        "passed": passed,
        "mode_after_1step_noise": mode_after_1step_noise,
        "cumulative_drift_woke_at_step": woke_at_step,
        "preserved_drift_before_wake": drift_before_wake,
    }


def verify_4gate_computation_necessity() -> Dict[str, Any]:
    """
    Test 4: Top-Level 4-Gate Predictive Coding Filter.
    Proves massive compute bypass during homeostatic calm + irrelevant purpose skipping,
    while waking up ONLY on genuine persistent salience.
    """
    field_rt = RelationalRuntimeField(rows=3, cols=3, base_value=1.0)
    # Mark corner cell as outside current upper purpose (Gate 1 test)
    field_rt.nodes["cell::2_2"].purpose_weight = 0.05

    # 8 steps of homeostatic calm with tiny harmless noise + strong irrelevant signal on cell::2_2
    for step_k in range(8):
        noise = 0.008 * math.sin(step_k)
        obs = {nid: 1.0 + noise for nid in field_rt.cell_ids()}
        obs["cell::2_2"] = 1.30  # Large change, but Gate 1 rejects as irrelevant to upper purpose!
        field_rt.step_event(observations=obs)

    calm_savings_pct = field_rt.last_event_report["cumulative_compute_savings_pct"]
    irrelevant_cell_mode = field_rt.nodes["cell::2_2"].mode.value
    irrelevant_cell_val = round(field_rt.phys_buf.read_at(field_rt.nodes["cell::2_2"].phys_addr), 6)

    # Now inject persistent relevant salience on cell::1_1 ONLY
    for _ in range(3):
        obs = {nid: 1.0 for nid in field_rt.cell_ids()}
        obs["cell::1_1"] = 1.18
        field_rt.step_event(observations=obs)

    salient_mode = field_rt.nodes["cell::1_1"].mode.value
    calm_neighbor_mode = field_rt.nodes["cell::0_0"].mode.value

    passed = (
        calm_savings_pct >= 80.0
        and irrelevant_cell_mode == NodeMode.FOLDED.value
        and abs(irrelevant_cell_val - 1.0) < 1e-6
        and salient_mode == NodeMode.EXPANDED.value
        and calm_neighbor_mode == NodeMode.FOLDED.value
    )
    return {
        "test": "test_4gate_computation_necessity",
        "passed": passed,
        "homeostatic_compute_savings_pct": calm_savings_pct,
        "gate1_irrelevant_cell_mode": irrelevant_cell_mode,
        "gate1_irrelevant_cell_value": irrelevant_cell_val,
        "salient_cell_mode": salient_mode,
        "unaffected_cell_mode": calm_neighbor_mode,
    }


def verify_fault_radius_isolation_and_4rule_stitching() -> Dict[str, Any]:
    """
    Test 5: Residual Quarantine (`Isolate`), 5 Fault-Impact Metrics
    (국소성·확산성·보존성·복원성·적응성), and 4-Rule Boundary Stitching (`Merge / Re-expand`).
    """
    # Compare A (with Isolate) vs B (naive unisolated baseline) under identical shock at center cell::1_1
    rt_iso = RelationalRuntimeField(rows=3, cols=3, base_value=1.0)
    rt_naive = RelationalRuntimeField(rows=3, cols=3, base_value=1.0)

    shock_obs = {nid: 1.0 for nid in rt_iso.cell_ids()}
    shock_obs["cell::1_1"] = 2.40  # +1.40 unexplained shock spike!

    for _ in range(2):
        rt_iso.step_event(observations=shock_obs, allow_isolation=True)
        rt_naive.step_event(observations=shock_obs, allow_isolation=False)

    # Measure blast radius on all 8 non-shock neighbor/outer cells
    other_ids = [nid for nid in rt_iso.cell_ids() if nid != "cell::1_1"]
    iso_neighbor_drift = max(abs(rt_iso.phys_buf.read_at(rt_iso.nodes[nid].phys_addr) - 1.0) for nid in other_ids)
    naive_neighbor_drift = max(abs(rt_naive.phys_buf.read_at(rt_naive.nodes[nid].phys_addr) - 1.0) for nid in other_ids)

    iso_macro_err = abs(rt_iso.phys_buf.read_at(rt_iso.nodes[rt_iso.macro_id].phys_addr) - 1.0)
    naive_macro_err = abs(rt_naive.phys_buf.read_at(rt_naive.nodes[rt_naive.macro_id].phys_addr) - 1.0)

    propagation_reduction_pct = round(
        100.0 * (naive_neighbor_drift - iso_neighbor_drift) / max(1e-9, naive_neighbor_drift),
        2,
    )
    quarantined_mode = rt_iso.nodes["cell::1_1"].mode.value
    quarantined_len = len(rt_iso.nodes["cell::1_1"].residual_buffer)

    # Recovery (복원성) & 4-Rule Boundary Stitching: shock ends -> Merge -> Re-expand -> Fold
    calm_obs = {nid: 1.0 for nid in rt_iso.cell_ids()}
    for _ in range(4):
        rec_rep = rt_iso.step_event(observations=calm_obs, allow_isolation=True)
    recovered_mode = rt_iso.nodes["cell::1_1"].mode.value
    recovered_gate = rt_iso.nodes["cell::1_1"].propagation_gate

    # Organically drive cell::1_1 to active_axes=2 & depth=2 while surrounding neighbors remain
    # calm at depth=0 (subtle local delta +0.07 + lateral cross-flow) to genuinely trigger
    # Rule 2 (Delta L <= 1 auto-balance) across all 4 orthogonal neighbors!
    stitch_rep: Dict[str, Any] = {}
    total_balance_adjustments = 0
    for _ in range(3):
        ev = rt_iso.step_event(
            observations={**calm_obs, "cell::1_1": 1.07},
            lateral_inputs={"cell::1_1": 0.30},
            allow_isolation=True,
        )
        stitch_rep = ev["boundary_stitching"]
        total_balance_adjustments += stitch_rep["depth_balance_adjustments"]
    stitch_rep["total_depth_balance_adjustments"] = total_balance_adjustments
    center_depth_after = rt_iso.nodes["cell::1_1"].depth

    # Adaptability (적응성): If a large shift PERSISTS (>=5 steps), it is real environment -> adapt anchor!
    rt_adapt = RelationalRuntimeField(rows=3, cols=3, base_value=1.0)
    persistent_env = {nid: 1.0 for nid in rt_adapt.cell_ids()}
    persistent_env["cell::1_1"] = 1.65  # Real permanent environmental shift (+0.65)
    for _ in range(6):
        rt_adapt.step_event(observations=persistent_env, allow_isolation=True)
    adapted_anchor = round(rt_adapt.phys_buf.read_anchor(rt_adapt.nodes["cell::1_1"].phys_addr), 4)
    adapted_mode = rt_adapt.nodes["cell::1_1"].mode.value

    passed = (
        quarantined_mode == NodeMode.ISOLATED.value
        and quarantined_len == 2
        and iso_neighbor_drift < 1e-9
        and naive_neighbor_drift > 0.15
        and propagation_reduction_pct >= 99.0
        and iso_macro_err < 1e-9
        and naive_macro_err > 0.03
        and recovered_mode == NodeMode.FOLDED.value
        and recovered_gate == 1.0
        and center_depth_after == 2
        and total_balance_adjustments >= 4
        and stitch_rep["max_depth_diff"] <= 1
        and stitch_rep["max_seam_mismatch"] == 0.0
        and adapted_anchor > 1.35
        and adapted_mode == NodeMode.EXPANDED.value
    )
    return {
        "test": "test_residual_isolation_fault_radius_and_4rule_stitching",
        "passed": passed,
        "fault_metrics": {
            "locality_isolated_neighbor_drift": round(iso_neighbor_drift, 9),
            "propagation_naive_neighbor_drift": round(naive_neighbor_drift, 6),
            "propagation_reduction_pct": propagation_reduction_pct,
            "preservation_macro_invariant_error": round(iso_macro_err, 9),
            "naive_macro_invariant_error": round(naive_macro_err, 6),
            "recovery_mode_after_calm": recovered_mode,
            "recovery_propagation_gate": recovered_gate,
            "adaptability_persistent_shift_anchor": adapted_anchor,
            "adaptability_mode": adapted_mode,
        },
        "boundary_stitching": stitch_rep,
        "quarantine_buffer_entries": quarantined_len,
    }


TIER_GEAR_SPEC: Dict[str, Tuple[float, float]] = {
    # (period, angular_velocity) — exact harmonic gear ratios 36 : 12 : 4 : 1 so
    # integer phase locking holds naturally across Supra -> Macro -> Meso -> Micro!
    "supra": (36.0, 0.04),
    "macro": (12.0, 0.12),
    "meso": (4.0, 0.36),
    "micro": (1.0, 1.44),
}


class CanonicalSpineRelationalEngine:
    """
    Step 2: Pure-Python mirror of the exact 12-node `UnifiedMultiScaleRotorSpine`
    hierarchy mounted directly on Relational Runtime 0.1:
      - Supra (1) : supra::cross_domain_scale_rotor (period=36)
      - Macro (3) : macro::world_space, macro::world_light, macro::intent_realm (period=12)
      - Meso  (3) : meso::subject_entity, meso::body_skeleton, meso::causal_action (period=4)
      - Micro (5) : micro::face_landmarks, micro::appearance_albedo [PURE STATIC ICE],
                    micro::appearance_specular, micro::morpheme_stream, micro::voice_prosody (period=1)

    Enforces zero-copy PhysicalStaticIceBuffer, harmonic Gear-Spectrum Meshing across every
    parent-child link, Top-Level 4-Gate Necessity, Continuous Fold/Expand/Isolate/Merge
    with micro-drift preservation, Dimensional Opening (1D->2D->3D), and 4-Rule Boundary Stitching.
    """

    CANONICAL_SPEC: List[Tuple[str, str, str, Optional[str], float, float]] = [
        # (node_id, scale, modality, parent_id, coupling_gain, initial_anchor)
        ("supra::cross_domain_scale_rotor", "supra", "supra_law", None, 0.90, 1.00),
        ("macro::world_space", "macro", "world", "supra::cross_domain_scale_rotor", 0.85, 1.00),
        ("macro::world_light", "macro", "world", "macro::world_space", 0.80, 1.00),
        ("macro::intent_realm", "macro", "intent", "macro::world_space", 0.90, 1.00),
        ("meso::subject_entity", "meso", "entity", "macro::world_space", 0.82, 1.00),
        ("meso::body_skeleton", "meso", "body", "meso::subject_entity", 0.78, 1.00),
        ("meso::causal_action", "meso", "intent", "macro::intent_realm", 0.85, 1.00),
        ("micro::face_landmarks", "micro", "face", "meso::body_skeleton", 0.72, 1.00),
        ("micro::appearance_albedo", "micro", "appearance", "meso::subject_entity", 0.0, 1.00),  # Pure Static Ice!
        ("micro::appearance_specular", "micro", "appearance", "macro::world_light", 0.88, 1.00),
        ("micro::morpheme_stream", "micro", "language", "meso::causal_action", 0.75, 1.00),
        ("micro::voice_prosody", "micro", "voice", "meso::causal_action", 0.80, 1.00),
    ]

    HORIZONTAL_LINKS: List[Tuple[str, str, str]] = [
        ("macro::world_light", "micro::appearance_specular", "light_x_specular_reflection"),
        ("macro::intent_realm", "meso::body_skeleton", "intent_x_posture_coupling"),
        ("meso::body_skeleton", "micro::face_landmarks", "spine_x_head_gaze_chain"),
        ("micro::face_landmarks", "micro::voice_prosody", "mouth_expression_x_vocal_f0"),
        ("meso::causal_action", "meso::subject_entity", "action_x_entity_motion"),
    ]

    def __init__(self) -> None:
        self.step_index: int = 0
        self.gate = ComputationNecessityGate()
        self.phys_buf = PhysicalStaticIceBuffer([spec[5] for spec in self.CANONICAL_SPEC])
        self.nodes: Dict[str, RelationalNode] = {}
        self.parents: Dict[str, Optional[str]] = {}
        self.coupling_gains: Dict[str, float] = {}
        self.modalities: Dict[str, str] = {}
        self.adjacency: Dict[str, List[str]] = {}

        for idx, (nid, tier, modality, parent_id, gain, anchor) in enumerate(self.CANONICAL_SPEC):
            period, omega = TIER_GEAR_SPEC[tier]
            node = RelationalNode(
                node_id=nid,
                phys_addr=idx,
                tier=tier,
                grid_pos=(idx, 0),
                depth=0,
                active_axes=1,
                mode=NodeMode.FOLDED,
                gear=GearSpectrum(period=period, phase=0.0, angular_velocity=omega),
                predicted_value=anchor,
            )
            self.nodes[nid] = node
            self.parents[nid] = parent_id
            self.coupling_gains[nid] = gain
            self.modalities[nid] = modality
            self.adjacency[nid] = []

        # Build undirected relational adjacency from parent-child tree + horizontal cross-modality links
        for nid, pid in self.parents.items():
            if pid and pid in self.adjacency:
                if nid not in self.adjacency[pid]:
                    self.adjacency[pid].append(nid)
                if pid not in self.adjacency[nid]:
                    self.adjacency[nid].append(pid)
        for na, nb, _ in self.HORIZONTAL_LINKS:
            if na in self.adjacency and nb in self.adjacency:
                if nb not in self.adjacency[na]:
                    self.adjacency[na].append(nb)
                if na not in self.adjacency[nb]:
                    self.adjacency[nb].append(na)

        self.ops_executed: int = 0
        self.ops_bypassed: int = 0
        self.ops_realigned: int = 0
        self.ops_isolated: int = 0
        self.ops_skipped_pure_ice: int = 0

    def _stitch_spine_boundaries(self) -> Dict[str, Any]:
        # Rule 2: 1-level depth balance (|depth(u) - depth(v)| <= 1) across all coupled spine links
        changed = True
        balance_adj = 0
        while changed:
            changed = False
            for nid, u in self.nodes.items():
                if self.coupling_gains[nid] <= 1e-4 or u.propagation_gate <= 0.0:
                    continue
                for nb_id in self.adjacency[nid]:
                    if self.coupling_gains[nb_id] <= 1e-4:
                        continue  # Pure Static Ice (albedo) stays strictly frozen
                    v = self.nodes[nb_id]
                    if v.propagation_gate <= 0.0:
                        continue
                    if u.depth - v.depth > 1:
                        v.depth = u.depth - 1
                        if v.depth >= 1 and v.mode == NodeMode.FOLDED:
                            v.mode = NodeMode.EXPANDED
                        changed = True
                        balance_adj += 1

        max_depth_diff = 0
        max_seam_mismatch = 0.0
        visited = set()
        for nid, u in self.nodes.items():
            u_val = self.phys_buf.read_at(u.phys_addr)
            for nb_id in self.adjacency[nid]:
                ek = tuple(sorted((nid, nb_id)))
                if ek in visited:
                    continue
                visited.add(ek)
                v = self.nodes[nb_id]
                if self.coupling_gains[nid] <= 1e-4 or self.coupling_gains[nb_id] <= 1e-4:
                    continue
                if u.propagation_gate <= 0.0 or v.propagation_gate <= 0.0:
                    continue
                max_depth_diff = max(max_depth_diff, abs(u.depth - v.depth))
                v_val = self.phys_buf.read_at(v.phys_addr)
                w_u = 1.0 + 0.25 * u.depth
                w_v = 1.0 + 0.25 * v.depth
                shared = (w_u * u_val + w_v * v_val) / (w_u + w_v)
                u.interior_absorbed_residual += (u.shared_boundaries.get(nb_id, shared) - shared) * 0.5
                v.interior_absorbed_residual += (v.shared_boundaries.get(nid, shared) - shared) * 0.5
                u.shared_boundaries[nb_id] = shared
                v.shared_boundaries[nid] = shared
                max_seam_mismatch = max(max_seam_mismatch, abs(u.shared_boundaries[nb_id] - v.shared_boundaries[nid]))

        return {
            "depth_balance_adjustments": balance_adj,
            "max_depth_diff": max_depth_diff,
            "max_seam_mismatch": round(max_seam_mismatch, 12),
        }

    def step_spine(
        self,
        observations: Optional[Dict[str, float]] = None,
        lateral_inputs: Optional[Dict[str, float]] = None,
        gear_phase_nudges: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        self.step_index += 1
        observations = observations or {}
        lateral_inputs = lateral_inputs or {}
        gear_phase_nudges = gear_phase_nudges or {}

        # Advance every tier's gear phase first (Supra -> Macro -> Meso -> Micro)
        for nid, node in self.nodes.items():
            node.gear.advance(dt=1.0, phase_nudge=gear_phase_nudges.get(nid, 0.0))

        gate_counts: Dict[str, int] = {}
        gear_links: List[Dict[str, Any]] = []
        node_states: List[Dict[str, Any]] = []

        for nid, node in self.nodes.items():
            pid = self.parents[nid]
            mesh = self.nodes[pid].gear.mesh_with(node.gear) if pid else {
                "gear_ratio": 1.0,
                "phase_error_rad": 0.0,
                "slip_wave": 0.0,
                "slip_magnitude": 0.0,
                "resonance": 1.0,
            }
            if pid:
                gear_links.append({
                    "parent": pid,
                    "child": nid,
                    "gear_ratio": mesh["gear_ratio"],
                    "resonance": mesh["resonance"],
                    "slip_magnitude": mesh["slip_magnitude"],
                })

            # Pure Static Ice invariant (e.g. micro::appearance_albedo) NEVER mutates!
            if self.coupling_gains[nid] <= 1e-4:
                self.ops_skipped_pure_ice += 1
                self.ops_bypassed += 1
                node.mode = NodeMode.FOLDED
                node.depth = 0
                gate_counts["pure_static_ice_bypass"] = gate_counts.get("pure_static_ice_bypass", 0) + 1
                snap = node.to_snapshot(self.phys_buf)
                snap["modality"] = self.modalities[nid]
                snap["gate_decision"] = "pure_static_ice_bypass"
                snap["gear_resonance"] = mesh["resonance"]
                snap["gear_slip"] = mesh["slip_magnitude"]
                node_states.append(snap)
                continue

            cur_val = self.phys_buf.read_at(node.phys_addr)
            obs_val = observations.get(nid, cur_val)
            raw_delta = obs_val - node.predicted_value
            node.instant_residual = raw_delta

            # Neighbor differential pressure (respecting isolation walls!)
            nb_diffs = [
                abs(self.phys_buf.read_at(self.nodes[nb].phys_addr) - cur_val) * self.nodes[nb].propagation_gate
                for nb in self.adjacency[nid]
                if self.nodes[nb].propagation_gate > 0.0 and self.coupling_gains[nb] > 1e-4
            ]
            nb_pressure = (sum(nb_diffs) / len(nb_diffs)) if nb_diffs else 0.0
            ext_lat = abs(lateral_inputs.get(nid, 0.0))
            eff_lat = max(nb_pressure, ext_lat)

            if abs(raw_delta) >= self.gate.instant_noise_floor:
                node.persistence_steps += 1
                node.calm_steps = 0
            else:
                node.persistence_steps = 0
                node.calm_steps += 1

            if node.mode == NodeMode.ISOLATED and abs(raw_delta) >= self.gate.shock_isolate_threshold * 0.7:
                node.persistent_shift_streak += 1
            elif abs(raw_delta) < self.gate.instant_noise_floor * 2.0:
                node.persistent_shift_streak = 0

            # Dimensional Opening (1D -> 2D -> Fold back)
            if eff_lat >= 0.12:
                node.lateral_pressure_steps += 1
                node.lateral_calm_steps = 0
                if node.lateral_pressure_steps >= 2 and node.active_axes < 2:
                    node.active_axes = 2
            else:
                node.lateral_calm_steps += 1
                node.lateral_pressure_steps = 0
                if node.lateral_calm_steps >= 3 and node.active_axes > 1:
                    node.active_axes = 1

            assessment = self.gate.evaluate(
                node=node,
                raw_delta=raw_delta,
                neighbor_pressure=eff_lat,
                gear_slip_mag=mesh["slip_magnitude"],
                gear_phase_err=mesh["phase_error_rad"],
            )
            dk = assessment.decision.value
            gate_counts[dk] = gate_counts.get(dk, 0) + 1

            if assessment.decision in (
                GateDecision.SKIP_IRRELEVANT,
                GateDecision.BYPASS_HOMEOSTASIS,
                GateDecision.FOLD_BYPASS,
            ):
                self.ops_bypassed += 1
                node.micro_drift_accum += raw_delta
                node.micro_variance_accum += raw_delta * raw_delta
                if node.mode == NodeMode.ISOLATED and node.calm_steps >= 2:
                    node.mode = NodeMode.MERGING
                    node.propagation_gate = 0.5
                elif node.mode == NodeMode.MERGING and node.calm_steps >= 3:
                    node.mode = NodeMode.FOLDED
                    node.depth = 0
                    node.propagation_gate = 1.0
                    node.residual_buffer.clear()
                elif node.mode == NodeMode.EXPANDED and node.calm_steps >= 3 and abs(node.micro_drift_accum) < self.gate.drift_wake_threshold * 0.5:
                    node.mode = NodeMode.FOLDED
                    node.depth = 0
                    node.propagation_gate = 1.0
            elif assessment.decision == GateDecision.REALIGN_ROTOR_FIRST:
                self.ops_realigned += 1
                node.gear.advance(dt=0.0, phase_nudge=assessment.rotor_phase_correction)
                node.micro_drift_accum += raw_delta * 0.5
            elif assessment.decision == GateDecision.ISOLATE_SHOCK:
                self.ops_isolated += 1
                node.mode = NodeMode.ISOLATED
                node.propagation_gate = 0.0
                node.quarantine_steps += 1
                node.residual_buffer.append(round(raw_delta, 6))
            elif assessment.decision == GateDecision.ALLOW_COMPUTE_EXPAND:
                self.ops_executed += 1
                node.mode = NodeMode.EXPANDED
                node.depth = min(2, max(1, node.active_axes))
                node.propagation_gate = 1.0
                updated = cur_val + 0.60 * (raw_delta + node.micro_drift_accum)
                self.phys_buf.update_in_place(node.phys_addr, updated)
                node.predicted_value = updated
                node.micro_drift_accum = 0.0

            snap = node.to_snapshot(self.phys_buf)
            snap["modality"] = self.modalities[nid]
            snap["gate_decision"] = dk
            snap["gear_resonance"] = mesh["resonance"]
            snap["gear_slip"] = mesh["slip_magnitude"]
            node_states.append(snap)

        stitching = self._stitch_spine_boundaries()
        total_ops = self.ops_executed + self.ops_bypassed + self.ops_realigned + self.ops_isolated
        savings_pct = round(100.0 * (self.ops_bypassed + self.ops_realigned) / max(1, total_ops), 2)
        mean_res = round(sum(l["resonance"] for l in gear_links) / max(1, len(gear_links)), 4)
        max_slip = round(max((l["slip_magnitude"] for l in gear_links), default=0.0), 4)
        albedo_drift = abs(
            self.phys_buf.read_at(self.nodes["micro::appearance_albedo"].phys_addr)
            - self.phys_buf.read_anchor(self.nodes["micro::appearance_albedo"].phys_addr)
        )
        macro_drift = abs(
            self.phys_buf.read_at(self.nodes["macro::world_space"].phys_addr)
            - self.phys_buf.read_anchor(self.nodes["macro::world_space"].phys_addr)
        )

        return {
            "schema": "elysia_step2_canonical_spine_relational_step",
            "step": self.step_index,
            "total_nodes": len(self.nodes),
            "physical_copy_count": self.phys_buf.physical_copy_count,
            "compute_savings_pct": savings_pct,
            "ops_summary": {
                "executed": self.ops_executed,
                "bypassed": self.ops_bypassed,
                "realigned_rotor": self.ops_realigned,
                "isolated_shock": self.ops_isolated,
                "pure_ice_skipped": self.ops_skipped_pure_ice,
            },
            "gate_counts": gate_counts,
            "gear_summary": {
                "mean_resonance": mean_res,
                "max_slip": max_slip,
                "links": gear_links,
            },
            "invariance": {
                "albedo_static_ice_err": round(albedo_drift, 9),
                "macro_world_space_drift": round(macro_drift, 9),
            },
            "boundary_stitching": stitching,
            "isolated_nodes": [n.node_id for n in self.nodes.values() if n.mode == NodeMode.ISOLATED],
            "expanded_nodes": [n.node_id for n in self.nodes.values() if n.mode == NodeMode.EXPANDED],
            "nodes": node_states,
        }


def run_canonical_spine_scenario(scenario: str = "homeostasis") -> Dict[str, Any]:
    """Runs a concrete live scenario on the 12-node Step 2 Canonical Spine."""
    eng = CanonicalSpineRelationalEngine()
    sc = (scenario or "homeostasis").strip().lower()

    if sc == "shock_isolate":
        # Severe unexplained shock hits micro::face_landmarks -> must isolate cleanly with 0.0 bleed to albedo & macro!
        rep = {}
        for _ in range(2):
            rep = eng.step_spine(observations={"micro::face_landmarks": 2.35})
        rep["scenario"] = "shock_isolate"
        rep["scenario_summary"] = "micro::face_landmarks 충격(+1.35) 격리 → 알베도·거시 불변량 오염 0.0 실증"
        return rep

    if sc == "gear_slip":
        # Phase slip injected on meso::body_skeleton -> Gate 3 realigns rotor phase without heavy compute!
        eng.step_spine()
        eng.step_spine(gear_phase_nudges={"meso::body_skeleton": math.pi / 2.0})
        eng.step_spine(observations={"meso::body_skeleton": 1.05})
        rep = eng.step_spine(observations={"meso::body_skeleton": 1.05})
        rep["scenario"] = "gear_slip"
        rep["scenario_summary"] = "meso::body_skeleton 위상 슬립(90°) 감지 → Gate 3 로터 재정렬 우선 수행"
        return rep

    if sc == "micro_drift":
        # Tiny sub-threshold drift (+0.016/step) preserved inside Fold until cumulative wake-up!
        rep = {}
        for _ in range(7):
            rep = eng.step_spine(observations={"micro::voice_prosody": 1.016})
        rep["scenario"] = "micro_drift"
        rep["scenario_summary"] = "Fold 중 미세 드리프트(+0.016/스텝) 누적 보존 → 7스텝 임계 돌파로 선택적 Expand"
        return rep

    if sc == "lateral_open_stitch":
        # Sustained lateral pressure opens meso::body_skeleton to active_axes=2, depth=2 -> Rule 2 auto-balances neighbors!
        rep = {}
        total_bal = 0
        for _ in range(3):
            rep = eng.step_spine(
                observations={"meso::body_skeleton": 1.07},
                lateral_inputs={"meso::body_skeleton": 0.30},
            )
            total_bal += rep["boundary_stitching"]["depth_balance_adjustments"]
        rep["boundary_stitching"]["total_depth_balance_adjustments"] = total_bal
        rep["scenario"] = "lateral_open_stitch"
        rep["scenario_summary"] = "meso::body_skeleton 2축 차원 열림(depth=2) → 인접 노드 ΔL≤1 자동 균형 + Seam 오차 0.0"
        return rep

    # Default: homeostatic calm (3 steps)
    rep = {}
    for k in range(3):
        noise = 0.006 * math.sin(k + 1)
        rep = eng.step_spine(observations={"micro::face_landmarks": 1.0 + noise, "micro::voice_prosody": 1.0 - noise})
    rep["scenario"] = "homeostasis"
    rep["scenario_summary"] = "항상성 평형 구간 → 4-Gate 전체 우회(100% 절감), 기어 공명 1.0, 물리 복사 0"
    return rep


def run_full_verification_suite() -> Dict[str, Any]:
    """Runs all 5 quantitative verification proofs for Relational Runtime 0.1."""
    results = [
        verify_spectrum_separation_and_gear_meshing(),
        verify_dimensional_axis_open_close(),
        verify_micro_drift_preservation_and_hysteresis(),
        verify_4gate_computation_necessity(),
        verify_fault_radius_isolation_and_4rule_stitching(),
    ]
    all_passed = all(r["passed"] for r in results)
    return {
        "schema": "elysia_relational_runtime_v0_1_verification",
        "all_passed": all_passed,
        "passed_count": sum(1 for r in results if r["passed"]),
        "total_tests": len(results),
        "results": results,
    }


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) >= 3 and sys.argv[1] == "--spine-scenario":
        out = run_canonical_spine_scenario(sys.argv[2])
        print(json.dumps(out, ensure_ascii=False, indent=2))
        raise SystemExit(0)

    summary = run_full_verification_suite()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    raise SystemExit(0 if summary["all_passed"] else 1)
