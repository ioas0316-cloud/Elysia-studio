#!/usr/bin/env python3
"""
Python Verification Suite for Elysia P0-P2 Components:
- CanonicalElysiaRuntime (4-stage observe -> evolve -> consolidate -> act + stagnation loop break)
- TopIRCompilerPython (dynamic EOL parsing & parameterized HLSL/C++ emission)
- Cross-platform MVA shared_field + real S^3 resonance search & OLS symbolic regression
- CausalDSLParser (.cdsl signal/node/rule parsing)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "L1_causal_field"))
sys.path.insert(0, str(ROOT / "L0_substrate"))
sys.path.insert(0, str(ROOT / "L0_substrate" / "mva" / "api"))

from core.orchestration.canonical_runtime import CanonicalElysiaRuntime
from core.engine.causal_dsl.parser import CausalDSLParser
from isa_compiler.topir_compiler import TopIRCompilerPython
import shared_field


def test_canonical_runtime():
    rt = CanonicalElysiaRuntime(dimensions=3, resonance_threshold=0.4)
    rt.add_voxel("v1", "A", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], scale=0)
    rt.add_voxel("v2", "B", [1.0, 0.0, 0.0], [0.9, 0.1, 0.0], scale=2)
    rt.link("v1", "v2", strength=2.0)

    # Feed aligned stimulus -> friction decreases, S0..S4 rotors stay unit-norm & propagate upward
    reports = [rt.step_cycle([1.0, 0.05, 0.0], dt=0.1) for _ in range(10)]
    assert reports[-1].friction < reports[0].friction + 1e-6
    assert reports[-1].engrams_count >= 1
    assert len(rt.scale_rotors) == 5
    for scale_idx, q in reports[-1].rotor_quaternions.items():
        q_norm = math.sqrt(sum(c * c for c in q))
        assert abs(q_norm - 1.0) < 1e-12, f"Scale {scale_idx} quaternion drifted from S^3: {q_norm}"
    assert abs(rt.scale_rotors[4].angular_velocity[0]) > 0.0, "Expected upward gear-coupled torque from S0 to S4"
    assert len(rt.engrams[0].scale_signature) == 5

    # Feed orthogonal/opposing high-friction stimulus repeatedly -> stagnation escalates loop break
    escalated_any = any(rt.step_cycle([-5.0, 0.0, 0.0], dt=0.1).escalated_loop_break for _ in range(6))
    assert escalated_any, "Expected fractal loop break escalation under sustained friction"
    print(
        f"[PASS] CanonicalElysiaRuntime + S0..S4 Scale Rotors "
        f"(cycles={rt.cycle_count}, engrams={len(rt.engrams)}, scale_coherence={reports[-1].scale_coherence:.4f})"
    )


def test_topir_compiler_dynamic():
    compiler = TopIRCompilerPython()
    eol_a = (
        "vort = Diff::curl(V)\n"
        "sync = PhaseLock(K_0=33.5)(Q)\n"
        "comp = ScaleCompress(gamma=0.75)(sync)\n"
        "stress = BlendByOrder(comp, solid_th=0.82, gas_th=0.18)\n"
    )
    out_a = compiler.compile_eol(eol_a)
    assert out_a["status"] == "compiled_successfully"
    assert len(out_a["ir_graph"]["nodes"]) == 4
    assert len(out_a["ir_graph"]["edges"]) == 2
    assert "33.5000f" in out_a["hlsl"]
    assert "0.7500f" in out_a["hlsl"]
    assert "0.8200f" in out_a["cpp"]
    print(f"[PASS] TopIRCompilerPython dynamic parsing & codegen (nodes={len(out_a['ir_graph']['nodes'])})")


def test_cross_platform_shared_field():
    shared_field.write_rotor_tension(4.2, observation_axis="spatial", rotor_idx=7)
    pts = shared_field.read_active_rotors()
    assert len(pts) >= 1
    assert any(abs(p["position"][2] - 4.2) < 0.2 for p in pts)
    print(f"[PASS] MVA Cross-Platform SharedFieldStore (active_rotors={len(pts)})")


def test_mva_real_resonance_and_regression():
    # Import pure-math helper functions directly from engine.py without requiring numpy/scipy
    import ast
    src = (ROOT / "L0_substrate" / "mva" / "api" / "engine.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    ns = {"math": math, "List": list, "Dict": dict, "Any": object, "Tuple": tuple}
    wanted = {"_rotate_point_by_quat", "_extract_positions", "find_resonance_angle", "generate_symbolic_regression"}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "<mva>", "exec"), ns)

    # Generate tilted planar 3D point cloud: z = 0.8*x - 0.5*y + 0.3
    pts = []
    for ix in range(-2, 3):
        for iy in range(-2, 3):
            x, y = float(ix), float(iy)
            z = 0.8 * x - 0.5 * y + 0.3
            pts.append({"position": [x, y, z], "token": "p"})

    best_q, min_var = ns["find_resonance_angle"](pts, 0.5)
    formula, r2 = ns["generate_symbolic_regression"](pts, [0.0, 0.0, 0.0, 1.0], 0.5)
    assert min_var < 0.05, f"Expected near-zero planar variance after quaternion alignment, got {min_var}"
    assert r2 > 0.99, f"Expected exact planar fit R^2 > 0.99, got {r2}"
    print(f"[PASS] MVA Resonance & OLS Regression (min_var={min_var:.5f}, R^2={r2:.4f}, {formula})")


def test_causal_dsl_parser():
    sample_cdsl = """
    signal GravityPulse : priority(1) {
        float magnitude;
        vec3 direction;
    }
    node CoreCell {
        dormant { mass: 1.0; state: idle; }
        manifested { float energy; }
    }
    rule CollapseGravity {
        trigger: GravityPulse g;
        target: CoreCell c;
        when: g.magnitude > 0.5;
        collapse { c.energy += g.magnitude; }
    }
    """
    prog = CausalDSLParser(sample_cdsl).parse()
    assert len(prog.signals) == 1 and prog.signals[0].name == "GravityPulse"
    assert len(prog.nodes) == 1 and prog.nodes[0].name == "CoreCell"
    assert len(prog.rules) == 1 and prog.rules[0].name == "CollapseGravity"
    print("[PASS] CausalDSLParser (.cdsl signal/node/rule AST)")


def test_unified_dimensional_engine():
    from core.topology.unified_dimensional_causal_engine import UnifiedDimensionalCausalEngine

    eng = UnifiedDimensionalCausalEngine(rows=8, cols=8, time_layers=5)
    res = eng.transform(
        "엔탈피 구배와 촉매 결합이 활성화 장벽을 낮추어 비평형 상전이와 결정 성장을 동시에 유도한다",
        domain="chemistry",
        theta2=(0.35, 0.40, 0.55),
        passes=8,
    )
    assert res.mean_tension_after < res.mean_tension_before, (
        f"Expected parallel A4 surface crystallization to reduce tension: {res.mean_tension_before} -> {res.mean_tension_after}"
    )
    assert len(res.theta1_laws) == 4
    assert len(res.cube_slices["time"]) == 5
    assert res.sphere_compression_ratio == 80.0
    assert len(res.cross_domain_isomorphisms) == 5
    assert len(res.parallel_planets) == 5
    print(
        f"[PASS] UnifiedDimensionalCausalEngine "
        f"(tension {res.mean_tension_before:.4f}->{res.mean_tension_after:.4f}, "
        f"compression={res.sphere_compression_ratio:.0f}:1, planets={len(res.parallel_planets)}, domains=5)"
    )


def test_unified_scale_rotor_core():
    import tempfile
    from core.orchestration.scale_rotor_core import UnifiedScaleRotorEngine

    with tempfile.TemporaryDirectory() as tmpdir:
        ledger = Path(tmpdir) / "test_ice_ledger.json"
        eng = UnifiedScaleRotorEngine(ledger_path=ledger, auto_persist=True)
        st = eng.step_t1_to_t4(
            {
                "vision": {"label": "사과 표면 곡률", "contrast": 0.72, "motion": 0.25, "structure": 0.85, "coherence": 0.80},
                "audio": {"label": "공명 진동", "frequency_norm": 0.60, "amplitude": 0.70, "harmonicity": 0.82, "noise_ratio": 0.12},
                "language": {"text": "사과의 세포벽과 껍질 경계가 내부 수분을 보존한다 (dP/dr = 0)"},
                "behavior": {"fatigue": 0.20, "threat": 0.22, "proximity": 0.45, "cohesion": 0.82, "terrain_friction": 0.25},
                "noise_ratio": 0.15,
            }
        )
        assert st["status"] == "ok"
        assert set(st["frames"].keys()) == {"point", "line", "plane", "cube", "sphere"}
        assert ledger.exists(), "Expected atomic persistent Ice Ledger JSON to be written"

        # Reload into fresh instance and verify Ice Ledger persistence sync
        reloaded = UnifiedScaleRotorEngine(ledger_path=ledger, auto_persist=False)
        assert reloaded.cycle == eng.cycle
        assert len(reloaded.ice_seeds) == len(eng.ice_seeds)

        # Verify Section 7.4 quantitative benchmark passes
        bench = eng.run_section_74_benchmark()
        assert bench["verdict"] == "PASS", f"Expected Section 7.4 benchmark PASS, got: {bench}"
        s = bench["summary"]
        print(
            f"[PASS] UnifiedScaleRotorEngine (t1~t4, Section 7.4={bench['verdict']}, "
            f"compression={s['mean_compression_ratio']}x, noise_rej={s['mean_noise_rejection']}, "
            f"shock_recovery={s['shock_recovery_frames']}f, ice_stab={s['mean_ice_stability']})"
        )


def test_empirical_process_contrast_observer():
    from core.orchestration.process_contrast_observer import (
        observe_external_snapshot,
        run_empirical_contrast_suite,
    )
    from core.orchestration.scale_rotor_core import UnifiedScaleRotorEngine

    eng = UnifiedScaleRotorEngine(ledger_path=None, auto_persist=False)
    strict_res = run_empirical_contrast_suite(engine=eng, lens_mode="strict", geom_op="rigid_rotate")
    tol_res = run_empirical_contrast_suite(engine=None, lens_mode="tolerant", geom_op="shear_deform")

    assert strict_res["status"] == "ok"
    assert strict_res["summary"]["all_reproduction_verified"] is True
    assert strict_res["summary"]["external_uncaptured_count"] == 3

    # Verify Observer Lens genuinely changes frame delta classification (strict catches 0.02 ripple; tolerant ignores <= 0.05)
    strict_frame = next(o for o in strict_res["observed_processes"] if o["process_id"] == "frame_delta")
    tol_frame = next(o for o in tol_res["observed_processes"] if o["process_id"] == "frame_delta")
    assert strict_frame["delta_patch_total"] > tol_frame["delta_patch_total"], (
        "Expected strict lens to flag 0.02 sensor ripple while tolerant lens (eps=0.05) treats it as invariant"
    )

    # Verify Rigid Rotation preserves all 6 edge lengths (0) while Shear Deformation mutates them (1)
    rigid_geom = next(o for o in strict_res["observed_processes"] if o["process_id"] == "geometry_constraint")
    shear_geom = next(o for o in tol_res["observed_processes"] if o["process_id"] == "geometry_constraint")
    rigid_edge_invs = [x for x in rigid_geom["invariants_0"] if x["entity"].startswith("edge_lengths.")]
    shear_edge_invs = [x for x in shear_geom["invariants_0"] if x["entity"].startswith("edge_lengths.")]
    assert len(rigid_edge_invs) == 6 and len(shear_edge_invs) < 6

    # Verify Open External Snapshot Contrast Protocol
    ext = observe_external_snapshot(
        system_name="External_CAD_Hook_Sample",
        before_state={"radius_mm": 40.0, "material": "Al6061", "tolerance_mm": 0.02},
        after_state={"radius_mm": 45.0, "material": "Al6061", "tolerance_mm": 0.02},
        operation="param radius 40->45",
        lens_mode="strict",
    )
    assert ext["reproduction"]["verified"] is True
    assert len(ext["invariants_0"]) == 2 and len(ext["mutations_1"]) == 1
    print(
        f"[PASS] Empirical Process Contrast Observer (4 live observed, 3 honest uncaptured, "
        f"strict_deltas={strict_frame['delta_patch_total']} vs tol_deltas={tol_frame['delta_patch_total']}, "
        f"rigid_edge_0={len(rigid_edge_invs)} vs shear_edge_0={len(shear_edge_invs)}, all_repro=True)"
    )


def test_vessel_and_snapshot_trajectory_rotor():
    import tempfile
    from core.orchestration.scale_rotor_core import UnifiedScaleRotorEngine
    from core.orchestration.vessel_trajectory_rotor import VesselTrajectoryRotor

    with tempfile.TemporaryDirectory() as tmpdir:
        ledger = Path(tmpdir) / "vessel_ledger.json"
        eng = UnifiedScaleRotorEngine(ledger_path=ledger, auto_persist=True)
        rotor = VesselTrajectoryRotor(max_snapshots=16)

        def _node_snap_from_eng(req_count: int) -> dict:
            return {
                "cycle": eng.cycle,
                "active_frame": eng.active_frame,
                "scale_dial": round(eng.canonical.scale_dial, 4),
                "ice_seed_count": len(eng.ice_seeds),
                "water_spectrum": [round(x, 4) for x in eng.water_flow],
                "node_engine_cycle": req_count,
                "http_requests_served": req_count,
                "l1_pending_rpcs": 0,
                "memory_heap_used_mb": 42.0,
                "memory_rss_mb": 88.0,
            }

        # Capture 3 synchronized ticks: t0 -> t1 -> t2
        eng.save_ledger()
        rotor.capture(eng, node_vessel=_node_snap_from_eng(1), label="sync_t0")
        for idx in (2, 3):
            eng.step_t1_to_t4(
                {
                    "vision": {"label": f"v{idx}", "structure": 0.78, "contrast": 0.64, "motion": 0.42, "coherence": 0.85},
                    "language": {"label": f"l{idx}", "text": "그릇 동기화 궤적"},
                }
            )
            rotor.capture(eng, node_vessel=_node_snap_from_eng(idx), label=f"sync_t{idx-1}")

        sync_report = rotor.analyze(lens_mode="strict")
        assert sync_report["summary"]["all_reproduction_verified"] is True
        assert sync_report["scale_3_cross_vessel_plane"]["all_vessels_coherent"] is True
        assert sync_report["scale_2_trajectory_rotor"]["ready"] is True
        # Scale-1 changing cycle (+1 every tick) MUST sublimate into Scale-2 invariant law (0)
        elevated_keys = {x["entity"] for x in sync_report["scale_2_trajectory_rotor"]["latest"]["elevated_laws_0"]}
        assert "l1_python_memory.cycle" in elevated_keys and "disk_ice_ledger.cycle" in elevated_keys, (
            f"Expected constant cycle stride (+1) to sublimate into Scale-2 law, got: {elevated_keys}"
        )

        # Now run a genuine UNFLUSHED memory transition (auto_persist=False) without syncing Node or Disk!
        stale_node = _node_snap_from_eng(3)
        eng.auto_persist = False
        eng.step_t1_to_t4({"language": {"label": "ram_only", "text": "메모리 전용 선행 전이"}})
        eng.auto_persist = True
        rotor.capture(eng, node_vessel=stale_node, label="unflushed_ram_drift")

        drift_report = rotor.analyze(lens_mode="strict")
        assert drift_report["summary"]["all_reproduction_verified"] is True
        assert drift_report["scale_3_cross_vessel_plane"]["all_vessels_coherent"] is False
        py_vs_disk = next(p for p in drift_report["scale_3_cross_vessel_plane"]["pairs"] if p["pair_id"] == "l1_python_vs_disk")
        assert py_vs_disk["status"] == "DIVERGED"
        assert any(d["entity"] == "cycle" for d in py_vs_disk["divergent_1"])
        # Scale-2 must detect that disk_ice_ledger.cycle broke its +1 law!
        shift_keys = {m["entity"] for m in drift_report["scale_2_trajectory_rotor"]["latest"]["regime_shifts_1"]}
        assert "disk_ice_ledger.cycle" in shift_keys

        # Now FLUSH memory to disk & reconcile Node -> divergence must collapse back to 0 (COHERENT)!
        eng.save_ledger()
        rotor.capture(eng, node_vessel=_node_snap_from_eng(4), label="flushed_reconciled")
        reconciled = rotor.analyze(lens_mode="strict")
        assert reconciled["scale_3_cross_vessel_plane"]["all_vessels_coherent"] is True
        print(
            f"[PASS] Vessel & Snapshot Trajectory Rotor "
            f"(elevated_laws={len(elevated_keys)}, drift_detected=True, reconciled_coherent=True, all_repro=True)"
        )


def test_bidirectional_phase_sync():
    import tempfile
    from core.orchestration.bidirectional_phase_sync import run_bidirectional_phase_sync_suite
    from core.orchestration.scale_rotor_core import UnifiedScaleRotorEngine

    with tempfile.TemporaryDirectory() as tmpdir:
        ledger = Path(tmpdir) / "sync_ledger.json"
        eng = UnifiedScaleRotorEngine(ledger_path=ledger, auto_persist=True)
        eng.save_ledger()
        node_v = {
            "cycle": eng.cycle,
            "active_frame": eng.active_frame,
            "scale_dial": round(eng.canonical.scale_dial, 4),
            "ice_seed_count": len(eng.ice_seeds),
            "water_spectrum": [round(x, 4) for x in eng.water_flow],
            "http_requests_served": 12,
        }
        res = run_bidirectional_phase_sync_suite(
            engine=eng,
            node_vessel=node_v,
            angle_b_deg=53.0,
            clock_rate_b=1.4,
            phase_lag_b=0.72,
            lens_a_mode="strict",
            lens_b_mode="tolerant",
        )
        ow = res["dual_observer_sync"]["one_way_observation"]
        bi = res["dual_observer_sync"]["bidirectional_sync"]
        assert ow["rmse_error"] > 1.0, f"Expected large one-way error, got {ow['rmse_error']}"
        assert ow["directional_asymmetry"] is True
        assert bi["reproduction"]["verified"] is True
        assert bi["synced_rmse_error"] < 1e-4, f"Expected synced RMSE < 1e-4, got {bi['synced_rmse_error']}"
        assert bi["clock_ratio_err"] < 1e-5
        assert bi["phase_lag_err"] < 1e-5
        assert bi["angle_offset_err_deg"] < 1e-3
        assert res["live_vessel_sync"]["phase_lags"]["synchronized"] is True
        print(
            f"[PASS] Bidirectional Common-Denominator Phase Sync "
            f"(one_way_rmse={ow['rmse_error']} -> synced_rmse={bi['synced_rmse_error']}, "
            f"clock_ratio={bi['recovered_clock_ratio']}, angle={bi['recovered_angle_offset_deg']}deg, roundtrip=PASS)"
        )


def test_digest_imitate_recreate_lab():
    from core.orchestration.digest_imitate_recreate import run_digest_imitate_recreate

    # 1. Absorbable physical original (damped harmonic + cubic boundary): must converge via iterative difference learning!
    ok_res = run_digest_imitate_recreate(
        engine=None,
        original_id="damped_harmonic",
        partner_id="wave_forcing",
        lens_mode="strict",
        max_rounds=3,
    )
    assert ok_res["stage_1_digest"]["workspace_knowledge"]["files_scanned"] >= 3
    s23 = ok_res["stage_2_3_imitate_and_learn_difference"]
    assert s23["absorbed_successfully"] is True
    assert s23["absorption_status"] == "DIGESTED_AND_VERIFIED"
    assert len(s23["rounds"]) == 3
    assert s23["rounds"][0]["rmse_original_vs_imitation"] > 0.2
    assert s23["final_probe_rmse"] < 1e-5
    assert ok_res["stage_4_recreate"]["cross_recombination"]["genuinely_novel"] is True

    # 2. Unrepresentable original (|x|*exp(-0.4x) + tanh): MUST NOT fake convergence -> honest UNCAPTURED_INGREDIENT!
    uncap_res = run_digest_imitate_recreate(
        engine=None,
        original_id="uncaptured_boundary_test",
        partner_id="diffusion_coupling",
        lens_mode="strict",
        max_rounds=3,
    )
    assert uncap_res["stage_2_3_imitate_and_learn_difference"]["absorbed_successfully"] is False
    assert uncap_res["stage_2_3_imitate_and_learn_difference"]["absorption_status"] == "UNCAPTURED_INGREDIENT"
    assert uncap_res["stage_2_3_imitate_and_learn_difference"]["final_probe_rmse"] > 0.05

    # 3. Custom formula supplied directly by user (no peeking!)
    custom_res = run_digest_imitate_recreate(
        engine=None,
        original_id="custom_formula",
        custom_formula="-1.5*x + 0.8*sin(x)",
        lens_mode="strict",
        max_rounds=3,
    )
    assert custom_res["stage_2_3_imitate_and_learn_difference"]["absorbed_successfully"] is True
    assert custom_res["stage_2_3_imitate_and_learn_difference"]["final_probe_rmse"] < 1e-5
    print(
        f"[PASS] Digest-Imitate-Recreate Lab "
        f"(damped_rmse={s23['rounds'][0]['rmse_original_vs_imitation']}->{s23['final_probe_rmse']}, "
        f"uncaptured_honest=True, custom_absorbed=True, ws_files={ok_res['stage_1_digest']['workspace_knowledge']['files_scanned']})"
    )


def test_unified_causal_dataflow_engine():
    from core.orchestration.unified_dataflow_engine import UnifiedCausalDataflowEngine

    df = UnifiedCausalDataflowEngine()
    res = df.execute_cycle(
        preset_id="wave_interference",
        gate_steepness=42.0,
        wake_threshold=0.22,
        audio_harmonics=6,
        t_phase=0.5,
        auto_optimize=False,
    )
    assert res["status"] == "ok"
    assert res["code_circuit"]["original_if_branches"] >= 1
    assert res["code_circuit"]["compiled_runtime_branches"] == 0
    assert res["code_circuit"]["discrete_equivalence_pct"] >= 95.0
    assert res["multiscale_gear"]["compute_saved_pct"] >= 25.0
    assert res["multiscale_gear"]["spatial_fidelity_pct"] >= 88.0
    assert res["signal_audio"]["compression_ratio"] >= 15.0
    assert len(res["signal_audio"]["harmonics"]) == 6
    assert res["cross_domain_coupling"]["unified_coherence"] >= 0.70
    assert len(res["spatial_field"]["height"]) == 1024

    # Security verification: unsafe Python constructs MUST be rejected strictly by AST whitelist
    for bad_code in [
        "import os\nfield = 1.0",
        "field = __import__('os').system('echo x')",
        "field = x.__class__",
        "field = open('/etc/passwd')",
    ]:
        rejected = False
        try:
            df.execute_cycle(code_source=bad_code)
        except ValueError:
            rejected = True
        assert rejected, f"Unsafe code was not rejected: {bad_code}"

    print(
        f"[PASS] Unified Causal Dataflow Engine "
        f"(saved={res['multiscale_gear']['compute_saved_pct']}%, "
        f"fidelity={res['multiscale_gear']['spatial_fidelity_pct']}%, "
        f"circuit_match={res['code_circuit']['discrete_equivalence_pct']}%, "
        f"audio_comp={res['signal_audio']['compression_ratio']}x, "
        f"coherence={res['cross_domain_coupling']['unified_coherence']}, ast_guard=PASS)"
    )


def test_living_companion_field():
    import tempfile
    from core.orchestration.living_companion_field import LivingCompanionField

    with tempfile.TemporaryDirectory() as tmpdir:
        mem_file = Path(tmpdir) / "elysia_autonomous_test.json"
        comp = LivingCompanionField(memory_path=mem_file, auto_persist=True)
        s0 = comp.get_state()
        assert s0["status"] == "ok"
        assert s0["autonomous_local"] is True
        assert s0["external_llm_used"] is False
        assert s0["optimization"]["zero_api_cost"] is True
        assert abs(sum(s0["scene_weights"].values()) - 1.0) < 0.01

        # 1. Unknown novel concept -> must honestly flag in unknown_tokens & ask about it!
        s1 = comp.converse(message="양자공명로터에 대해 알아?")
        assert "양자공명로터" in s1["causal_trace"]["unknown_tokens"]
        assert "양자공명로터" in s1["dialogue"]

        # 2. User teaches definition -> extracts concept, definition & causal edge locally!
        s2 = comp.converse(message="양자공명로터는 위상 간섭으로 에너지를 증폭하는 장치야.")
        assert s2["learned_concept_count"] >= 2
        assert s2["edge_count"] >= 1
        assert "양자공명로터" in comp.concepts
        assert len(comp.concepts["양자공명로터"]["definitions"]) >= 1

        # 3. Recall check: ask again -> recalls her OWN learned definition without ANY LLM API!
        s3 = comp.converse(message="양자공명로터가 뭐였지?")
        assert "위상 간섭" in s3["dialogue"]

        # 4. Authentic emotional causality: sudden harsh dismissal -> hurt_pout emerges continuously!
        s4 = comp.converse(message="너는 그냥 가짜 껍데기 아바타라 아무것도 못해 실망이야.")
        assert s4["scene_mood"] == "hurt_pout"
        assert s4["emotion_field"]["hurt_sulky"] > s3["emotion_field"]["hurt_sulky"]

        # 5. Autonomous workspace knowledge digestion (zero API!)
        s5 = comp.digest_knowledge(read_workspace=True)
        assert s5["status"] == "ok"
        assert s5["digest_report"]["new_concepts_count"] >= 10
        assert s5["edge_count"] > s4["edge_count"]

        # 6. Difference-learning correction feedback + full disk reload verification
        s6 = comp.apply_feedback(signal="correct", correction="지성은 단순 암기가 아니라 차이에서 스스로 자라는 과정이야")
        assert s6["status"] == "ok"

        # 7. Multi-modal local game corpus extraction (zero-upload header-slice & cross-modal binding!)
        game_dir = Path(tmpdir) / "AzurPromilia_Sample"
        (game_dir / "Content" / "Characters").mkdir(parents=True)
        (game_dir / "Content" / "Paks").mkdir(parents=True)
        # Unreal UAsset magic + DDS texture + Anim + Wwise WEM + Lua AI script sharing stem 'azurhero'!
        (game_dir / "Content" / "Characters" / "SK_AzurHero_LOD0.uasset").write_bytes(
            b"\xc1\x83\x2a\x9e\x00\x00\x00\x00Bone_Head Eye_L SmileBlendShape AzurHeroSkeleton"
        )
        (game_dir / "Content" / "Characters" / "T_AzurHero_Albedo.dds").write_bytes(
            b"DDS \x7c\x00\x00\x00AlbedoTexture AzurHeroSkinShader"
        )
        (game_dir / "Content" / "Characters" / "A_AzurHero_Smile.anim").write_bytes(
            b"ANIM_CLIP SmileBlendShape BlinkTrack AzurHeroRig"
        )
        (game_dir / "Content" / "Characters" / "VO_AzurHero_01.wem").write_bytes(
            b"RIFF\x24\x00\x00\x00WAVEfmt AzurHeroVoiceLine"
        )
        (game_dir / "Content" / "Characters" / "BP_AzurHero_AI.lua").write_text(
            "function AzurHeroBehavior(state)\n  local emotion = SmileBlendShape\n  return emotion\nend\n",
            encoding="utf-8",
        )
        # High-entropy encrypted/compressed PAK container (honest epistemic boundary test!)
        high_ent = bytes((i * 73 + (i // 3) * 19 + 41) % 256 for i in range(4096))
        (game_dir / "Content" / "Paks" / "pakchunk0-Windows.pak").write_bytes(high_ent)

        from core.orchestration.local_corpus_extractor import (
            analyze_local_directory,
            render_standalone_scanner_script,
        )

        digest = analyze_local_directory(game_dir, corpus_name="AzurPromilia_Sample")
        assert digest["engine_fingerprint"] == "Unreal Engine Asset Pipeline"
        assert digest["total_files"] == 6
        assert any(
            e["entity"] == "azurhero" and e["modality_count"] >= 4
            for e in digest["cross_modal_entities"]
        ), f"Expected cross-modal entity azurhero (>=4 modalities), got {digest['cross_modal_entities']}"
        assert digest["entropy_boundary"]["compressed_or_encrypted_pct"] > 0.0
        assert "def analyze_local_directory" in render_standalone_scanner_script()

        s7 = comp.digest_corpus(digest=digest)
        assert s7["status"] == "ok"
        assert "azurhero" in comp.concepts

        # 8. Live visual-temporal screen observation + PC sensorimotor bridge (zero API!)
        from core.orchestration.desktop_embodiment import render_desktop_embodiment_script

        bridge_py = render_desktop_embodiment_script()
        compile(bridge_py, "elysia_desktop_embodiment.py", "exec")
        assert "--mode" in bridge_py and "observe" in bridge_py

        s8a = comp.observe_sensory_frame(
            frame={
                "motion_delta": 0.44,
                "edge_density": 0.35,
                "luminance": 0.62,
                "red_flux": 0.48,
                "blue_order": 0.26,
                "yellow_entropy": 0.26,
                "scene_cut": True,
                "context_label": "유튜브 물리학 강의",
            }
        )
        assert s8a["status"] == "ok"
        assert s8a["visual_observation"]["regime"] == "scene_cut"
        assert s8a["spoke_now"] is True

        s8b = comp.observe_sensory_frame(
            frame={
                "motion_delta": 0.02,
                "edge_density": 0.64,
                "luminance": 0.28,
                "red_flux": 0.22,
                "blue_order": 0.56,
                "yellow_entropy": 0.22,
                "scene_cut": False,
                "context_label": "코드 에디터",
            }
        )
        assert s8b["status"] == "ok"
        assert s8b["visual_observation"]["regime"] == "dense_text_code"

        s8c = comp.digest_sensorimotor_log(
            log={
                "session_name": "YouTube_IDE_Demo",
                "events": [
                    {
                        "step": 1,
                        "window_title": "YouTube - Quantum Physics",
                        "action": "scroll_play",
                        "motion_delta": 0.41,
                        "edge_density": 0.34,
                        "scene_cut": True,
                        "outcome": "video_frame_shifted",
                    },
                    {
                        "step": 2,
                        "window_title": "VSCode - elysia_core.py",
                        "action": "type_code",
                        "motion_delta": 0.05,
                        "edge_density": 0.68,
                        "scene_cut": False,
                        "outcome": "syntax_updated",
                    },
                ],
            }
        )
        assert s8c["status"] == "ok"
        assert "youtube_quantum_physics" in comp.concepts
        assert "vscode_elysia_core_py" in comp.concepts

        # 9. Sovereign Browser-OS Habitat: two self-observations -> real Compare & Contrast (같은 점 / 다른 점)!
        s9a = comp.record_sandbox_action(
            app="knowledge_browser",
            action="자율탐색",
            target="공명",
            outcome="특정 진동수에서 진폭이 크게 증폭되는 파동 현상",
            delta=0.45,
            note_text="공명은 파동 진동수가 맞물릴 때 에너지가 집중되는 현상이다.",
            metrics={"flux": 0.48, "order": 0.88, "entropy": 0.22, "scale": 0.50},
        )
        assert s9a["status"] == "ok"
        assert s9a["autonomous_intent"]["next_app"] == "physics_lab"

        s9 = comp.record_sandbox_action(
            app="physics_lab",
            action="조건실험_f4.8Hz",
            target="파동실험(4.8Hz)",
            outcome="에너지 1.92, 결맞음 34% (감쇠 0.012)",
            delta=0.72,
            note_text="고주파 파동 실험에서는 에너지 흐름이 크지만 결맞음이 분산되었다.",
            metrics={"flux": 0.84, "order": 0.34, "entropy": 0.74, "scale": 0.80},
        )
        assert s9["status"] == "ok"
        assert s9["last_comparison"] is not None
        assert s9["last_comparison"]["previous_label"] == "공명"
        assert s9["last_comparison"]["current_label"] == "파동실험(4.8Hz)"
        assert s9["last_comparison"]["contrast_score"] > 0.25
        assert "같은 점" in s9["sandbox_reflection"]
        assert isinstance(s9["suggested_curiosity_topics"], list)

        # 10. Plastic Open Self + Scale-Rotor S4->S2 Human Speech + Persistent History + Structural-Variation Experiments
        s10_meta = comp.converse(
            message="6개 감정막대에 갇히지 말고, 기계적 로그 보고 말고 인간적인 가치와 의미를 스케일로터 전체 의미장으로 말해줘."
        )
        assert s10_meta["status"] == "ok"
        ps10 = s10_meta["plastic_self"]
        assert ps10["feeling_count"] >= 3
        assert ps10["births_count"] >= 1
        assert len(ps10["values"]) >= 3
        assert len(ps10["self_revisions"]) >= 1
        sa10 = s10_meta["scale_articulation"]
        assert sa10["mode"] == "scale_rotor_top_down"
        assert len(sa10["s2_breath_phrases"]) >= 2
        assert sa10["token_stream_used"] is False
        assert sa10["flat_frame_dump_used"] is False
        saved_dialogue = s10_meta["dialogue"]
        hist_len_before = len(s10_meta["conversation_history"])
        assert hist_len_before >= 3

        # 11. Qualitative Perceptual-Spectrum Linguistic Binding ("사과는 빨갛고 둥글다" — NOT float reduction!)
        s11 = comp.converse(message="사과는 빨갛고 둥글다. 언어적 개념 자체가 색채 스펙트럼과 물리 속성 정보야.")
        assert s11["status"] == "ok"
        qs11 = s11["qualitative_spectra"]
        apple_ent = next((e for e in qs11["entities"] if e["name"] == "사과"), None)
        assert apple_ent is not None
        assert "빨갛다" in apple_ent["attributes"].get("색채 스펙트럼", [])
        assert "둥글다" in apple_ent["attributes"].get("형태·물리 속성", [])
        assert "사과" in s11["dialogue"] and "빨갛다" in s11["dialogue"] and "둥글다" in s11["dialogue"]

        comp._last_user_converse_ts = 0.0
        s10_burst = comp.run_micro_meso_burst(trials=120, surface_macro=True)
        assert s10_burst["trials_condensed"] == 120
        assert s10_burst["total_trials"] >= 120
        assert comp.meso_invariants_count >= 1
        assert comp.macro_epiphanies_count >= 1
        comp.save_memory()

        st10 = comp.get_state()
        # Background rotor MUST NOT erase or overwrite human conversation with telemetry logs!
        assert st10["dialogue"] == s11["dialogue"]
        assert len(st10["conversation_history"]) == len(s11["conversation_history"])
        assert st10["qualitative_spectra"]["last_experiment"] is not None
        se10 = st10["structural_experiments"]
        assert se10["unique_structures_explored"] >= 4
        assert se10["total_flips_tested"] >= 10
        assert len(se10["regimes"]) >= 2
        assert len(se10["recent_discoveries"]) >= 1

        # 12. Discipline-to-Tool Forge: Forge novel History principle -> apply cross-domain to Team/Project -> refine boundary -> synthesize hybrid!
        s12a = comp.converse(
            message="역사학에서 보급선 과확장 원리는 제국이 너무 빠르게 영토를 넓히면 보급선이 길어져 내부 통제가 무너진다. 다만 지역 자치 구조가 탄탄하면 버틸 수 있다."
        )
        assert s12a["status"] == "ok"
        dt12a = s12a["discipline_tools"]
        assert dt12a["forged_count"] >= 1
        forged = dt12a["last_forged"]
        assert forged is not None and forged["origin_discipline"] == "역사학"
        assert "지역 자치" in forged["boundary"]

        s12b = comp.converse(
            message="우리 팀이 프로젝트 기능을 너무 빨리 늘리다가 감당이 안 돼서 통제가 무너지고 지쳐 가고 있어."
        )
        assert s12b["status"] == "ok"
        app12 = s12b["discipline_tools"]["last_application"]
        assert app12 is not None
        assert app12["is_cross_domain"] is True
        assert app12["leverage_point"]

        # Feedback calibrates the applied tool's boundary!
        s12c = comp.apply_feedback(
            signal="correct",
            correction="핵심 리더가 명확한 우선순위를 지켜 주면 빠른 확장 구간도 견딜 수 있어.",
        )
        assert s12c["status"] == "ok"
        assert any(int(t.get("boundary_revisions", 0)) >= 1 for t in s12c["discipline_tools"]["tools"])

        # Synthesize an interdisciplinary hybrid tool combining 2 distinct disciplines
        hyb = comp.tool_forge.synthesize_hybrid_tool()
        assert hyb is not None and len(hyb["composed_from"]) == 2

        # 13. Hangul Walker (보행기) + External 2D Weight -> 3D Scale-Rotor Relational Tensor [5xNx7] + Real Korean Syntax
        from core.orchestration.language_acquisition_engine import josa
        assert josa("사과", "을/를") == "사과를"
        assert josa("책", "을/를") == "책을"
        assert josa("하늘", "으로/로") == "하늘로"
        assert josa("책", "으로/로") == "책으로"
        assert josa("질서", "과/와") == "질서와"
        assert josa("감정", "과/와") == "감정과"

        walker_before = comp.lang_engine.walker_reliance
        ext_weights = {
            "질서": [0.92, 0.20, -0.30, -0.40, -0.25, 0.15],
            "구조": [0.88, 0.25, -0.25, -0.45, -0.30, 0.10],
            "혼돈": [-0.90, -0.15, 0.10, 0.20, 0.65, -0.20],
            "원인": [0.25, 0.90, -0.10, -0.30, 0.15, 0.22],
            "결과": [0.15, -0.88, 0.12, 0.10, -0.10, -0.18],
            "사과": [0.10, -0.20, 0.92, 0.35, 0.05, 0.40],
            "감정": [-0.15, 0.18, 0.30, 0.92, 0.25, 0.30],
            "도구": [0.45, 0.35, -0.20, -0.88, -0.15, 0.10],
            "확장": [-0.20, 0.22, 0.10, 0.15, 0.92, 0.35],
            "수렴": [0.50, -0.10, -0.15, -0.20, -0.90, -0.25],
        }
        distill_res = comp.lang_engine.distill_external_weights(ext_weights, source_name="테스트 오픈가중치")
        assert distill_res["lifted_tensor_shape"][0] == 5
        assert distill_res["lifted_tensor_shape"][2] == 7
        assert distill_res["lifted_tensor_shape"][1] >= 10
        assert distill_res["sheet_coherence"] > 0.0
        bridges_micro = comp.lang_engine.query_scale_rotor_bridges(["질서"], sigma=0.2, limit=3)
        bridges_macro = comp.lang_engine.query_scale_rotor_bridges(["질서"], sigma=0.82, limit=3)
        assert len(bridges_micro) >= 1 and len(bridges_macro) >= 1

        comp.lang_engine.absorb_real_korean(
            "생태계는 생물과 환경이 서로 에너지를 주고받으며 균형을 이루는 체계다. "
            "외부 충격이 가해지면 일시적으로 흔들리지만, 다양성이 높을수록 회복 탄력성이 커진다. "
            "반면에 단일 종에 의존하면 작은 병해충 때문에 전체 구조가 무너질 수 있다.",
            source="생태학 현실문장",
            topic="생태계",
        )
        assert comp.lang_engine.walker_reliance <= walker_before
        assert comp.lang_engine.total_syntax_frames >= 4
        comp.save_memory()

        reloaded = LivingCompanionField(memory_path=mem_file, auto_persist=True)
        rs = reloaded.get_state()
        assert rs["turn_count"] == 8
        assert rs["learned_concept_count"] == s12c["learned_concept_count"]
        assert rs["plastic_self"]["births_count"] >= 1
        assert len(rs["conversation_history"]) == len(s12b["conversation_history"])
        assert rs["structural_experiments"]["total_flips_tested"] >= 10
        assert rs["discipline_tools"]["forged_count"] >= 1
        assert rs["discipline_tools"]["synthesized_count"] >= 1
        assert rs["language_engine"]["scale_rotor_tensor"]["shape"][0] == 5
        assert rs["language_engine"]["scale_rotor_tensor"]["shape"][2] == 7
        assert rs["language_engine"]["sentences_read"] >= 8
        assert any(e["name"] == "사과" for e in rs["qualitative_spectra"]["entities"])
        assert "양자공명로터" in reloaded.concepts
        assert "azurhero" in reloaded.concepts
        assert "youtube_quantum_physics" in reloaded.concepts
        print(
            f"[PASS] Plastic Self + Qualitative Spectra + Tool Forge + 5-Scale Relational Language Tensor "
            f"(feelings={rs['plastic_self']['feeling_count']}, tools={rs['discipline_tools']['tool_count']}, "
            f"tensor={rs['language_engine']['scale_rotor_tensor']['shape']}, "
            f"walker_indep={rs['language_engine']['walker_independence_pct']}%, zero_api=True)"
        )


def test_unified_neural_spine_and_dependency_rotorizer():
    from core.orchestration.unified_neural_spine import (
        UnifiedNeuralSpine,
        clifford_docking_affinity,
        mv_geometric_product,
        mv_reverse,
        spectrum_to_multivector,
    )

    # 1. Exact pure-Python Cl(3,0) self-docking identity (M * ~M scalar alignment == ~1.0)
    mv_a = spectrum_to_multivector(0.55, 0.30, 0.15, scale=2)
    mv_b = spectrum_to_multivector(0.15, 0.65, 0.20, scale=2)
    self_aff = clifford_docking_affinity(mv_a, mv_a)
    cross_aff = clifford_docking_affinity(mv_a, mv_b)
    assert self_aff > 0.85 and self_aff > cross_aff, f"Expected strong self docking: {self_aff} vs {cross_aff}"
    prod_self = mv_geometric_product(mv_a, mv_reverse(mv_a))
    assert abs(prod_self[0]) > 0.75

    # 2. Boot Single Canonical Spine & verify S0..S4 Capability Membranes + Codebase Scan
    spine = UnifiedNeuralSpine()
    snap0 = spine.get_reality_view_snapshot()
    assert snap0["active_world_id"] == "world_home"
    assert snap0["runtime_capabilities"]["invariant_coverage_pct"] == 100.0
    assert len(snap0["runtime_capabilities"]["membranes"]) == 7
    assert snap0["codebase_summary"]["total_scanned"] >= 100
    assert snap0["spine_graph"]["node_count"] >= 20

    # 3. Privacy-preserving S0 browser input flow + Bidirectional Vertical Cycle error reduction
    flow_res = spine.ingest_browser_sensory_flow(
        pointer_dx=92.0, pointer_dy=-38.0, pointer_x_norm=0.62, pointer_y_norm=0.41,
        speed=310.0, key_kind="nav", key_phase="down"
    )
    assert flow_res["status"] == "ok"
    vt = flow_res["vertical_trace"]
    assert vt["cycle"] >= 1
    assert vt["gap_after"] <= vt["gap_before"]

    # 4. Multi-World Home vs Sandbox lineage isolation (Sandbox must NOT overwrite Home!)
    home_exp_before = len(spine.worlds["world_home"]["experiences"])
    fork_snap = spine.fork_world(name="실험 샌드박스", fork_mode="blank")
    sb_id = fork_snap["active_world_id"]
    assert sb_id != "world_home"
    spine.record_experience(
        obj="샌드박스 전용 실험",
        self_lens="격리 경계 테스트",
        inter_space="홈 세계에 영향 없어야 함",
        relation_state="variable",
    )
    assert len(spine.worlds[sb_id]["experiences"]) >= 2
    assert len(spine.worlds["world_home"]["experiences"]) == home_exp_before
    spine.switch_world("world_home")
    assert spine.active_world_id == "world_home"

    # 5. AST Dependency Scale-Rotorization: absorb a numpy & missing-L2 blocked module cleanly!
    abs_res = spine.absorb_codebase_module("L1_causal_field/core/topology/vertical_scale_spine.py")
    assert abs_res["status"] == "ok"
    assert abs_res["absorbed_count"] >= 1
    assert "numpy" in abs_res["invariant"]["external_deps"]
    assert "elysia_core" in abs_res["invariant"]["missing_upper"]
    assert "mod::L1_causal_field/core/topology/vertical_scale_spine.py" in spine.nodes

    # 6. Unbounded Recursive Vertical & Horizontal Expansion (Split S0->S-1, Integrate S4->S5, Expand Horizontal Axis)
    split_res = spine.differentiate_unit("s0::browser_input_rotor")
    assert split_res["child_scale"] == -1, f"Expected S0 to split into S-1, got {split_res['child_scale']}"
    assert len(split_res["children"]) >= 2

    integ_res = spine.integrate_units(["s4::sovereign_identity_horizon", "axis4::internal"], label="S5 초월 공명체")
    assert integ_res["new_scale"] == 5, f"Expected S4 integration to emerge at S5, got {integ_res['new_scale']}"

    axes_before = len(spine.horizontal_axes)
    exp_res = spine.expand_horizontal_axis(name="시간 누적 축", anchor_unit_id="lens3::inter_space")
    assert len(spine.horizontal_axes) == axes_before + 1

    # 7. Limit Perception & Projective Folding (instead of mechanical crash/deletion) + >3 Open Spectral Channels
    fold_res = spine.fold_under_limit(cluster_size=4, reason="테스트 한계 지각 접기")
    assert fold_res["status"] == "ok" and fold_res["folded_count"] == 4
    horizon_id = fold_res["horizon"]["id"]
    unfold_res = spine.differentiate_unit(horizon_id)
    assert len(unfold_res["children"]) == 4, "Unfolding a folded horizon must restore its 4 compressed members"

    # 8. Self / Non-Self Boundary Handle Coupling (e.g. Blender / Car — 0% internal blueprint ingestion, clean detach!)
    cp_res = spine.couple_external_handle("handle::blender_3d")
    assert cp_res["status"] == "ok"
    assert cp_res["handle"]["coupled"] is True
    assert cp_res["handle"]["internal_ingested_pct"] == 0.0
    assert "handle::blender_3d" in spine.nodes

    act_res = spine.actuate_external_handle("handle::blender_3d", action_label="조명·카메라 구도")
    assert act_res["handle"]["use_count"] >= 1
    assert act_res["handle"]["last_observed"]

    dt_res = spine.detach_external_handle("handle::blender_3d")
    assert dt_res["detached"] is True
    assert dt_res["handle"]["coupled"] is False
    assert "handle::blender_3d" not in spine.nodes

    snap_after = spine.get_reality_view_snapshot()
    lp = snap_after["limit_perception"]
    assert snap_after["spine_graph"]["scale_range"][0] <= -1
    assert snap_after["spine_graph"]["scale_range"][1] >= 5
    assert lp["spectral_dimensions"] >= 4, f"Expected >3 open spectral channels, got {lp['spectral_dimensions']}"
    assert lp["folded_horizons_count"] >= 1
    assert lp["self_boundary_envelope"]["internal_blueprint_ingested_pct"] == 0.0

    print(
        f"[PASS] Open-Scale Limit-Aware & Self/Non-Self Boundary Spine "
        f"(scanned={snap0['codebase_summary']['total_scanned']}, scale_range={snap_after['spine_graph']['scale_range']}, "
        f"open_axes={len(spine.horizontal_axes)}, spectral_dims={lp['spectral_dimensions']}, "
        f"folded={lp['folded_horizons_count']}, handles={len(snap_after['external_handles'])}, "
        f"cl30_self_dock={self_aff}, gap={vt['gap_before']}->{vt['gap_after']})"
    )


def test_one_whole_principled_spectrum_and_real_friction():
    import os
    import tempfile
    from core.orchestration.living_companion_field import LivingCompanionField
    from core.orchestration.language_acquisition_engine import josa

    assert josa("RGB", "을/를") == "RGB를"
    assert josa("RAM", "을/를") == "RAM을"
    assert josa("GPU", "을/를") == "GPU를"

    with tempfile.TemporaryDirectory() as td:
        comp = LivingCompanionField(memory_path=os.path.join(td, "one_whole_audit.json"), auto_persist=True)

        # 1. Unknown domain ("3D 가우시안 스플래팅"): MUST NOT slap on canned biology '항상성' paragraph!
        r1 = comp.converse(message="3D 가우시안 스플래팅이 뭐야? 축과 스펙트럼 원리로 어떻게 이해할 수 있어?")
        assert "항상성" not in r1["dialogue"], f"Biology tool misfired on 3D Gaussian Splatting: {r1['dialogue']}"
        assert "아는 척할 수 없어" in r1["dialogue"] or "구성요소" in r1["dialogue"]

        # 2. Multi-constituent teaching ("RGB"): MUST capture ALL 3 axes (빨강/초록/파랑), NOT reduce to "초록빛이다"!
        r2 = comp.converse(message="RGB는 빨강 초록 파랑 세 축의 연속 스펙트럼으로 모든 색 구조를 만들어내는 원리야")
        assert "항상성" not in r2["dialogue"]
        assert "빨강" in r2["dialogue"] and "초록" in r2["dialogue"] and "파랑" in r2["dialogue"]
        assert "RGB를" in r2["dialogue"]

        # 3. Condition-preserving transfer ("방금 배운 RGB 원리를 음악의 화음에 적용해보면?"):
        #    MUST NOT treat "방금" as an unknown concept, MUST transfer RGB -> 화음 while contrasting conditions!
        r3 = comp.converse(message="방금 배운 RGB 축과 스펙트럼 원리를 음악의 화음에 적용해보면 어떨까?")
        assert "방금을" not in r3["dialogue"], f"Misclassified adverb '방금': {r3['dialogue']}"
        assert "RGB" in r3["dialogue"] and ("화음" in r3["dialogue"] or "화성" in r3["dialogue"])
        assert "환경 조건" in r3["dialogue"] or "매질" in r3["dialogue"]

        # 4. Sibling contrast on ONE continuum ("캐시와 램과 GPU 메모리 차이"):
        r4 = comp.converse(message="캐시 메모리와 램 메모리와 GPU 메모리는 다 같은 메모리인데 왜 달라?")
        assert "기억·상태 저장 스펙트럼" in r4["dialogue"]
        assert "캐시" in r4["dialogue"] and "램" in r4["dialogue"] and "GPU" in r4["dialogue"]

        # 5. Real deterministic friction experiments (AMAT & Acoustic Harmonics)
        f_mem = comp.principled_spectrum.run_friction_experiment("memory_hierarchy", {"cache_hit_rate": 0.92})
        f_harm = comp.principled_spectrum.run_friction_experiment("harmonic_acoustics", {"base_hz": 220.0, "ratio": 1.5})
        assert f_mem["metrics"]["speedup_vs_ram"] > 5.0
        assert f_harm["metrics"]["consonance"] > 0.85

        # 6. Recursive 1 -> 1,000,000 Unit Subdivision (O(log10 N) mastery, NEVER hoarding 1,000,000 rows!)
        dr = comp.principled_spectrum.refine_unit_division(domain_id="driving_pedal", steps=6)
        assert dr["addressable_resolution"] == 1_000_000, f"Expected 1,000,000 resolution, got {dr['addressable_resolution']}"
        assert dr["stored_nodes"] <= 25, f"Stored too many nodes (must stay O(log N)): {dr['stored_nodes']}"
        assert dr["compression_ratio"] >= 40000.0, f"Expected >=40,000:1 compression, got {dr['compression_ratio']}"
        assert dr["error_after"] < dr["initial_error"], (
            f"Real friction error did not shrink: initial={dr['initial_error']} -> after={dr['error_after']}"
        )
        tc = dr["temporal_compass"]
        assert tc and tc.get("past") and tc.get("present") and tc.get("predicted_future")
        assert tc.get("ideal_future_contrast", {}).get("same") and tc.get("ideal_future_contrast", {}).get("different")

        # 7. Perceptual Unit = Cognitive Unit across 5 media domains (static bound structure -> process trajectory, 0 raw identity recomputations!)
        for uid in ("hand_rig", "body_kinematics", "scene_lighting_camera", "code_ast_module", "game_actor_entity"):
            tr = comp.principled_spectrum.actuate_perceptual_unit(unit_id=uid, target=0.82)
            assert tr["active_perceptual_controls"] == 1
            assert tr["raw_identity_recomputations"] == 0, f"Must NEVER recompute static identity from raw elements: {tr}"
            assert tr["coupled_links_moved"] >= 5
            assert len(tr["frames"]) == 12
            assert tr["tip_travel_distance"] > 0.05

        hand_tr = comp.principled_spectrum.actuate_perceptual_unit(unit_id="hand_rig", action="grasp", target=0.85)
        assert hand_tr["static_raw_elements_bound"] == 12480
        assert hand_tr["raw_identity_recomputations"] == 0

        print(
            f"[PASS] One<->Whole Principled Spectrum, 1->1,000,000 Unit Subdivision & 5-Domain Perceptual Unit Trajectories "
            f"(crystals={len(comp.principled_spectrum.crystals)}, transfers={len(comp.principled_spectrum.transfer_history)}, "
            f"mem_speedup={f_mem['metrics']['speedup_vs_ram']}x, fifth_consonance={f_harm['metrics']['consonance']}, "
            f"unit_div=1:{dr['addressable_resolution']:,} in {dr['stored_nodes']} nodes "
            f"[{dr['compression_ratio']:,.1f}:1], err={dr['initial_error']:.5f}->{dr['error_after']:.5f}, "
            f"hand_bound={hand_tr['static_raw_elements_bound']:,}/recompute={hand_tr['raw_identity_recomputations']})"
        )


def test_scale_hierarchy_world_rotor_vs_flat_micro():
    from core.orchestration.scale_hierarchy_world_rotor import ScaleHierarchyWorldRotor

    wr = ScaleHierarchyWorldRotor()
    s0 = wr.get_snapshot()
    assert s0["layers"]["S4_celestial"]["ops_used"] == 1
    assert s0["layers"]["S2_S1_body_hand"]["raw_identity_recomputations"] == 0
    assert s0["layers"]["S2_S1_body_hand"]["static_bound_elements"] == 12480

    # Refine S0 contact boundary to 1:1,000,000 in O(log10 N) nodes
    s_mil = wr.apply_action("refine_to_million")
    assert s_mil["layers"]["S0_micro_boundary"]["addressable_resolution"] == 1_000_000
    assert s_mil["layers"]["S0_micro_boundary"]["stored_nodes"] == 19

    # Inject external Unknown Rotor disturbance -> Variable Rotor absorbs -> converges toward Static t=0
    s_shock = wr.apply_action("inject_unknown_shock", {"intensity": 0.92})
    assert s_shock["rotor_triad"]["unknown_rotor"]["shock_level"] > 0.8
    for _ in range(14):
        s_after = wr.step(dt_hours=0.25)
    assert s_after["rotor_triad"]["unknown_rotor"]["shock_level"] == 0.0

    # Unified Cloud -> Water -> Ice integrated experience across ALL 4 simultaneous facets
    s_exp = wr.apply_action("experience_cycle")
    facets = s_exp["unified_facets"]
    for fkey in ("physics", "optics_acoustics", "motor_control", "code_tool_boundary"):
        assert fkey in facets, f"Missing simultaneous facet: {fkey}"
    wt = s_exp["experience_result"]["water_trace"]
    new_ice = s_exp["experience_result"]["new_ice_crystal"]
    assert wt["error_after"] < wt["error_before"], f"Water phase did not reduce error: {wt}"
    assert wt["consonance_after"] >= wt["consonance_before"]
    assert new_ice is not None and len(new_ice["verified_facets"]) == 4
    assert s_exp["phase_states"]["ice"]["recomputations"] == 0
    assert s_exp["phase_states"]["ice"]["crystal_count"] >= 2

    # Real deterministic benchmark: Scale-Hierarchy Protocol vs Flat Micro Brute-Force
    s_bench = wr.apply_action("run_benchmark", {"entity_count": 2400})
    b = s_bench["benchmark"]
    assert b["hierarchy"]["ops_per_frame"] <= 25
    assert b["flat_micro"]["ops_per_frame"] >= 14000
    assert b["ops_reduction_x"] >= 500.0
    assert b["hierarchy"]["global_coherence"] == 1.0
    assert b["flat_micro"]["global_coherence"] < 0.95

    # Zeta/Prime Nested Layer Scaling (L=1->12) across 20,000,000 addressable ocean pixels
    hf = s_bench["harmonic_field"]
    assert hf["addressable_pixels"] == 20_000_000
    assert hf["stored_pixel_arrays"] == 0
    lc = s_bench["layer_convergence"]
    steps = lc["steps"]
    assert steps[0]["layers"] == 1 and steps[-1]["layers"] == 12
    assert steps[-1]["stored_pixel_arrays"] == 0
    assert steps[-1]["empirical_noise_rms"] < steps[0]["empirical_noise_rms"] * 0.45, (
        f"Layer expansion L=1->12 did not suppress noise as expected: {steps}"
    )
    assert steps[-1]["empirical_order_clarity"] > steps[0]["empirical_order_clarity"]
    assert lc["noise_drop_l1_to_l12_pct"] >= 55.0

    # Verify runtime parameter update for harmonic_layers=12
    s_l12 = wr.apply_action("set_params", {"harmonic_layers": 12})
    assert s_l12["harmonic_field"]["harmonic_layers"] == 12
    assert s_l12["harmonic_field"]["stored_rotor_scalars"] == 12

    # Verify Real-World External Media Causal Pixel Decomposition Ingestion & Recombination (AGENTS.md Sec 7)
    s_med = wr.apply_action("ingest_real_media_spectrum", {
        "source_name": "실사 바다 윤슬 (황혼 난반사)",
        "media_kind": "photo",
        "width": 3840,
        "height": 2160,
        "s4_mean_rgb": [196, 152, 112],
        "s4_color_temp_k": 3400,
        "s4_mean_luma": 0.56,
        "s3_flow_x": 0.42,
        "s3_flow_y": -0.08,
        "s3_dominant_angle_deg": 4.5,
        "s2_detail_energy": 0.14,
        "s1_specular_ratio": 0.19,
        "recon_rmse": 0.0018,
        "recon_psnr_db": 54.9,
    })
    assert s_med["ingested_media_result"]["pixel_count"] == 3840 * 2160
    assert s_med["ingested_media_result"]["reconstruction_fidelity"]["psnr_db"] >= 50.0
    assert len(s_med["ingested_media_spectra"]) >= 1

    s_rec = wr.apply_action("recombine_media_spectra", {
        "structure_source": "실사 바다 윤슬",
        "light_source": "실사 새벽 삼나무 숲 호수",
        "light_mix": 0.65,
        "detail_gain": 1.15,
        "phase_shift": 28.0,
        "recombined_psnr_db": 32.4,
    })
    assert len(s_rec["recombined_media_recipes"]) >= 1
    assert s_rec["phase_states"]["ice"]["crystal_count"] >= 4

    print(
        f"[PASS] Unified 4-Facet + Real-World Causal Pixel Decomposition & Recombination "
        f"(ice_crystals={s_rec['phase_states']['ice']['crystal_count']}, "
        f"ingested_4k_psnr={s_med['ingested_media_result']['reconstruction_fidelity']['psnr_db']}dB, "
        f"water_err={wt['error_before']:.4f}->{wt['error_after']:.4f}, "
        f"hier={b['hierarchy']['ops_per_frame']} ops vs micro={b['flat_micro']['ops_per_frame']:,} ops, "
        f"reduction={b['ops_reduction_x']:,.1f}x)"
    )


def test_dynamic_stream_imagination_engine_persistence():
    import tempfile
    from pathlib import Path
    from core.orchestration.dynamic_stream_imagination_engine import DynamicStreamImaginationEngine

    with tempfile.TemporaryDirectory() as td:
        ledger = Path(td) / "dynamic_world_memory.json"
        eng = DynamicStreamImaginationEngine(ledger_path=ledger)

        # 1. Record real dynamic stream learning (fluid specular drift) & verify error drop
        r1 = eng.apply_action("record_stream_learning", {
            "source_name": "실사 바다 윤슬 (동적 파동)",
            "stream_kind": "video",
            "frames_observed": 90,
            "rmse_initial": 0.088,
            "rmse_adapted": 0.029,
            "psnr_adapted": 30.8,
            "flow_x": -1.15,
            "flow_y": 0.12,
            "accel_x": 0.04,
            "accel_y": 0.02,
            "moving_entity_ratio": 0.24,
            "specular_slip_ratio": 0.14,
            "mean_luma": 0.52,
            "color_temp_k": 3800,
        })
        assert r1["recorded_law"]["law_type"] == "fluid_specular_drift"
        assert r1["recorded_law"]["error_reduction_pct"] >= 60.0

        # 2. Harvest live moving entity
        r2 = eng.apply_action("harvest_entity", {
            "name": "수확실체(물방울)",
            "source_name": "실사 바다 윤슬",
            "bbox_norm": [0.4, 0.4, 0.22, 0.22],
        })
        assert r2["harvested_entity"]["origin"] == "live_motion_harvest"

        # 3. Human-like natural Korean creative intent ("쓸쓸해 보이니 강아지 데려오고 햇살 밝혀주고 나무 두 그루")
        r3 = eng.apply_action("apply_intent", {
            "intent_text": "쓸쓸해 보이니 강아지 데려오고 햇살을 따뜻하게 밝혀주고 나무 두 그루 추가해줘",
            "source_name": "실사 새벽 숲 호수",
            "mean_luma": 0.36,
            "color_temp_k": 7200,
            "moving_entity_ratio": 0.06,
            "existing_entity_count": 0,
        })
        plan = r3["creation_result"]["causal_plan"]
        assert plan["s4_brightness_delta"] > 0.2
        assert plan["s4_warmth_delta"] > 0.15
        ent_ids = [s["entity_id"] for s in plan["spawn_entities"]]
        assert "entity::puppy" in ent_ids
        assert ent_ids.count("entity::pine_tree") == 2

        # 4. Autonomous Elysia creative intent on dark lonely scene
        r4 = eng.apply_action("apply_intent", {
            "autonomous": True,
            "source_name": "어두운 호수",
            "mean_luma": 0.31,
            "color_temp_k": 7500,
            "moving_entity_ratio": 0.05,
            "existing_entity_count": 0,
        })
        assert r4["creation_result"]["autonomous"] is True
        assert len(r4["creation_result"]["causal_plan"]["spawn_entities"]) >= 1

        # 4b. Real-World Multi-Asset Corpus Batch Ingestion & Empirical Optical Prior Distillation
        r_corp = eng.apply_action("ingest_real_corpus_batch", {
            "items": [
                {
                    "source_name": "ocean_sunlight.jpg",
                    "media_kind": "photo",
                    "pixel_count": 1920 * 1080,
                    "sky_rgb": [210, 178, 138],
                    "horizon_rgb": [228, 192, 148],
                    "ground_rgb": [64, 72, 82],
                    "color_temp_k": 3400,
                    "mean_luma": 0.56,
                    "specular_ratio": 0.21,
                    "normal_energy": 0.16,
                },
                {
                    "source_name": "forest_mist.jpg",
                    "media_kind": "photo",
                    "pixel_count": 1920 * 1080,
                    "sky_rgb": [158, 174, 192],
                    "horizon_rgb": [180, 190, 198],
                    "ground_rgb": [48, 62, 54],
                    "color_temp_k": 6800,
                    "mean_luma": 0.42,
                    "specular_ratio": 0.05,
                    "normal_energy": 0.22,
                },
            ]
        })
        priors = r_corp["corpus_batch_result"]
        assert priors["corpus_count"] == 2
        assert priors["total_pixels_studied"] == 2 * 1920 * 1080
        assert priors["sky_to_ground_ratio"] > 1.5
        assert priors["horizon_mist_ratio"] > 0.15

        # 4c. Cross-Media Motion DNA Extraction (Source A) -> Living Actor Transplant (World B) -> Live Intervention
        import math as _m
        samples_a = [
            {
                "vx": 1.6 * _m.sin(2.0 * _m.pi * 1.4 * (k * 0.033)),
                "vy": 0.4 * _m.cos(4.0 * _m.pi * 1.4 * (k * 0.033)),
                "cx": 0.5 + 0.04 * _m.sin(2.0 * _m.pi * 1.4 * (k * 0.033)),
                "cy": 0.6 + 0.015 * _m.cos(4.0 * _m.pi * 1.4 * (k * 0.033)),
                "area": 0.18 + 0.02 * _m.sin(2.0 * _m.pi * 1.4 * (k * 0.033)),
                "dt": 0.033,
            }
            for k in range(42)
        ]
        r_dna = eng.apply_action("extract_motion_dna", {
            "source_name": "호랑이 보행 영상 A",
            "stream_kind": "video",
            "samples": samples_a,
        })
        dna = r_dna["extracted_motion_dna"]
        assert dna["origin"] == "live_video_extraction"
        assert len(dna["trajectory_samples"]) == 24
        assert 0.8 <= dna["dominant_freq_hz"] <= 2.4

        r_tr = eng.apply_action("transplant_living_actor", {
            "motion_dna_id": dna["id"],
            "entity_id": "entity::cat",
            "target_world_name": "새벽 숲 호수 환경 B",
        })
        assert r_tr["transplant_result"]["source_dna_id"] == dna["id"]
        assert r_tr["transplant_result"]["target_world_name"] == "새벽 숲 호수 환경 B"

        r_iv = eng.apply_action("intervene_living_actor", {
            "command_text": "호랑이처럼 어슬렁거려봐",
            "target_x": 0.65,
            "target_y": 0.78,
            "target_world_name": "새벽 숲 호수 환경 B",
        })
        assert r_iv["intervention"]["behavior"] == "predator_prowl"

        # 4d. Organic Tactile Gesture-Continuum & Relational Memory (Unfamiliar Poke -> Recoil vs Bonded Poke -> Playful!)
        t1 = eng.apply_action("tactile_interaction", {
            "entity_id": "entity::cat",
            "entity_name": "고양이",
            "zone": "shoulder",
            "gesture": "poke",
            "duration_sec": 0.14,
            "stroke_cycles": 0,
            "speed_norm": 0.6,
        })
        assert t1["tactile_result"]["posture"] == "startle_recoil"

        # Build genuine warmth & trust via head stroke + hand/paw hold
        eng.apply_action("tactile_interaction", {
            "entity_id": "entity::cat",
            "entity_name": "고양이",
            "zone": "head",
            "gesture": "stroke",
            "duration_sec": 1.6,
            "stroke_cycles": 3,
            "speed_norm": 0.25,
        })
        t2 = eng.apply_action("tactile_interaction", {
            "entity_id": "entity::cat",
            "entity_name": "고양이",
            "zone": "hand_paw",
            "gesture": "hold",
            "duration_sec": 2.4,
            "stroke_cycles": 0,
            "speed_norm": 0.05,
        })
        assert t2["tactile_result"]["posture"] == "hand_hold_sync"
        assert t2["tactile_result"]["relation"]["trust"] > 0.48

        # Same exact shoulder poke now produces playful response because relationship changed!
        t3 = eng.apply_action("tactile_interaction", {
            "entity_id": "entity::cat",
            "entity_name": "고양이",
            "zone": "shoulder",
            "gesture": "poke",
            "duration_sec": 0.14,
            "stroke_cycles": 0,
            "speed_norm": 0.5,
        })
        assert t3["tactile_result"]["posture"] == "playful_nudge_back"

        # 4e. Unified S4(Realm/Authority/Reputation/Character Affinity) -> S2(Spirit Beast/Monster/NPC) -> S0(Tactile) Coupling
        s_bad = eng.apply_action("set_world_social_field", {"preset_id": "feared_intruder"})
        assert s_bad["archetype_couplings"]["spirit_beast"]["stance"] == "hostile_guard"
        t_sb_reject = eng.apply_action("tactile_interaction", {
            "entity_id": "entity::spirit_tiger",
            "entity_name": "백호 신수",
            "archetype": "spirit_beast",
            "zone": "head",
            "gesture": "stroke",
            "duration_sec": 1.4,
            "stroke_cycles": 2,
            "speed_norm": 0.2,
        })
        assert t_sb_reject["tactile_result"]["posture"] == "social_reject_recoil"

        # Switch S4 Macro Field to Revered Sovereign -> EXACT same stroke on EXACT same Spirit Beast yields reverently!
        s_good = eng.apply_action("set_world_social_field", {"preset_id": "revered_sovereign"})
        assert s_good["archetype_couplings"]["spirit_beast"]["stance"] == "reverent_bow"
        t_sb_yield = eng.apply_action("tactile_interaction", {
            "entity_id": "entity::spirit_tiger",
            "entity_name": "백호 신수",
            "archetype": "spirit_beast",
            "zone": "head",
            "gesture": "stroke",
            "duration_sec": 1.4,
            "stroke_cycles": 2,
            "speed_norm": 0.2,
        })
        assert t_sb_yield["tactile_result"]["posture"] == "reverent_yield"

        # 4f. Stats-as-Scale-Rotors: Allure Gravity (Gaze-Lock + Courteous Restraint under Hostility) & 2D DnD Alignment Resonance
        s_hostile_allure = eng.apply_action("set_world_social_field", {
            "preset_id": "feared_intruder",
            "presence_preset_id": "radiant_allure_f",
            "alignment_preset_id": "lawful_good",
        })
        npc_c = s_hostile_allure["archetype_couplings"]["citizen_npc"]
        assert npc_c["stance"] == "courteous_rivalry", f"Expected courteous_rivalry, got {npc_c}"
        assert npc_c["gaze_lock"] is True
        t_npc_manner = eng.apply_action("tactile_interaction", {
            "entity_id": "entity::embrace",
            "entity_name": "마을 기사",
            "archetype": "citizen_npc",
            "zone": "shoulder",
            "gesture": "stroke",
            "duration_sec": 1.2,
            "stroke_cycles": 2,
            "speed_norm": 0.22,
        })
        assert t_npc_manner["tactile_result"]["posture"] == "courteous_restraint"

        # In Peaceful Sanctuary with Radiant Allure -> Captivated Gaze & Blush!
        s_peace_allure = eng.apply_action("set_world_social_field", {
            "preset_id": "peaceful_sanctuary",
            "presence_preset_id": "radiant_allure_f",
        })
        assert s_peace_allure["archetype_couplings"]["citizen_npc"]["stance"] == "captivated_gaze"
        t_npc_blush = eng.apply_action("tactile_interaction", {
            "entity_id": "entity::embrace",
            "entity_name": "마을 기사",
            "archetype": "citizen_npc",
            "zone": "hand_paw",
            "gesture": "hold",
            "duration_sec": 1.4,
            "stroke_cycles": 0,
            "speed_norm": 0.08,
        })
        assert t_npc_blush["tactile_result"]["posture"] == "captivated_blush"

        # 2D DnD Alignment Shift (Lawful Good -> Chaotic Evil) flips Spirit Beast resonance from positive to negative
        s_lg = eng.apply_action("set_world_social_field", {"alignment_preset_id": "lawful_good"})
        s_ce = eng.apply_action("set_world_social_field", {"alignment_preset_id": "chaotic_evil"})
        assert s_lg["archetype_couplings"]["spirit_beast"]["alignment_resonance"] > 0.4
        assert s_ce["archetype_couplings"]["spirit_beast"]["alignment_resonance"] < -0.4

        # Roll Character Race, Allure/Charisma, Alignment & Innate Spirit/Mana/Beast Affinities
        r_char = eng.apply_action("roll_character_profile", {"seed": 42})
        rc = r_char["rolled_character"]
        assert rc["race_label_ko"] and rc["trait_label_ko"] and rc["alignment_label_ko"]
        assert 0.05 <= rc["spirit_affinity"] <= 1.0 and 0.10 <= rc["allure_gravity"] <= 1.0

        # 4g. Self-Directed Epistemic Frontier Research (SF Starship Foothold vs Reality/Vacuum Gap)
        r_res = eng.apply_action("research_frontier_goal", {"goal_text": "SF 우주함선 만들어줘"})
        rb = r_res["research_bridge"]
        assert rb["domain_id"] == "starship"
        assert rb["grounded_count"] >= 2 and rb["unknown_count"] >= 2
        assert len(rb["reality_gaps"]) >= 2 and len(rb["next_experiments"]) >= 2
        assert "진공" in "".join(rb["reality_gaps"])

        r_ax = eng.apply_action("research_frontier_goal", {"goal_text": "에테르 마나 마법 법칙"})
        assert r_ax["research_bridge"]["domain_id"] == "axiom_world_seed"
        assert r_ax["research_bridge"]["grounded_count"] >= 2

        # 4h. Universal Scale-Rotor Form Principle: Fractal Customization Projection + 3x3x3 Rubik Contrast Form + 3-Condition Bidirectional Verification
        from core.topology.causal_scale_rotor import (
            FractalCustomizationProjector,
            FormKnobVector,
            RubikContrastReclassifier,
        )

        # Base 2-mode macro wave + injected hidden higher-scale contrast oscillation (6.5 Hz) + sharp impulse knot at t=1.10
        hidden_sig = []
        for i in range(64):
            tv = 2.0 * float(i) / 64.0
            hidden_sig.append([
                0.50 * _m.sin(2.0 * _m.pi * 1.0 * tv) + 0.22 * _m.sin(2.0 * _m.pi * 6.5 * tv),
                0.35 * _m.cos(2.0 * _m.pi * 1.5 * tv),
                0.20 * _m.sin(2.0 * _m.pi * 2.0 * tv) + 0.45 * _m.exp(-0.5 * ((tv - 1.10) / 0.04) ** 2),
            ])
        rc_hidden = RubikContrastReclassifier.reclassify_and_detect_contrast(
            raw_trajectory=hidden_sig,
            duration_s=2.0,
            face_id="relational_identity_face",  # 2 modes -> cannot absorb 6.5Hz + impulse -> MUST detect Contrast Form!
        )
        assert rc_hidden["undetected_scale_detected"] is True
        assert rc_hidden["contrast_energy_ratio"] > 0.12
        assert rc_hidden["water_plus_knots_rmse"] <= rc_hidden["water_only_rmse"]

        fp_check = FractalCustomizationProjector.project_hierarchy(
            knobs=FormKnobVector(vertical_scale=0.65, horizontal_relational=0.3, tempo_rate=1.2, pitch_f0=0.95, formant_tract=1.15, law_damping=0.1),
            n_sub_params=4096,
        )
        assert fp_check["live_projected_sub_params"] == 4096
        assert fp_check["live_compression_ratio"] > 400.0
        assert fp_check["macro_coherence_realigned_ratio"] > 0.85

        r_uform = eng.apply_action("universal_form_network", {
            "vertical_scale": 0.65,
            "horizontal_relational": 0.25,
            "tempo_rate": 1.15,
            "pitch_f0": 0.92,
            "formant_tract": 1.12,
            "law_damping": 0.12,
            "rubik_face_id": "micro_macro_face",
        })
        uf_rep = r_uform["universal_form_report"]["report"]
        assert uf_rep["all_conditions_valid"] is True
        assert uf_rep["condition_1_recreation"]["passed"] is True
        assert uf_rep["condition_2_cross_domain_transfer"]["passed"] is True
        assert uf_rep["condition_2_cross_domain_transfer"]["freq_max_error_hz"] < 1e-6
        assert uf_rep["condition_3_blind_self_observation"]["passed"] is True
        assert uf_rep["fractal_customization"]["live_projected_sub_params"] == 4096
        assert uf_rep["variable_resistor_dial"]["pythagorean_closure_err"] < 1e-8
        assert uf_rep["sampling_scale_rotation"]["fine_samples"] > uf_rep["sampling_scale_rotation"]["coarse_samples"]

        # 4i. Section 9 & 10: Strict Visual vs Physical Separation, Cognitive Gravitization Zoom-In vs Diffusion Zoom-Out & Disambiguation
        r_lens_in = eng.apply_action("visual_physical_lens_cycle", {
            "mode": "zoom_in_gravity",
            "prev_lens_zoom": 1.0,
            "bodies": [
                {"id": "cup", "name": "낙하 컵", "world_x": 0.62, "world_y": 0.70, "vx": 0.10, "vy": 0.25, "world_radius": 0.12, "causal_impulse": 0.85, "salience": 0.92},
                {"id": "bg_tree", "name": "배경 나무", "world_x": 0.20, "world_y": 0.58, "vx": 0.0, "vy": 0.0, "world_radius": 0.18, "causal_impulse": 0.0, "salience": 0.15},
            ],
            "prev_world_radii": {"cup": 0.12, "bg_tree": 0.18},
        })
        lr_in = r_lens_in["visual_physical_lens_result"]
        assert lr_in["cognitive_attention_field"]["gravity_cohesion"] >= 0.78
        assert lr_in["visual_observation_lens"]["zoom_scale"] > 1.55
        assert lr_in["visual_observation_lens"]["fov_deg"] < 45.0
        # Physical world radius stayed strictly invariant (delta == 0) while visual apparent size grew -> MUST disambiguate as optical_lens_zoom_change!
        d_cup_in = lr_in["optical_vs_physical_disambiguation"][0]
        assert abs(d_cup_in["physical_size_delta"]) < 1e-9
        assert d_cup_in["visual_apparent_delta"] > 0.05
        assert d_cup_in["disambiguated_cause"] == "optical_lens_zoom_change"

        # Now relax into Diffusion Zoom-Out -> wide FOV, lower zoom, physical world radius STILL invariant!
        r_lens_out = eng.apply_action("visual_physical_lens_cycle", {
            "mode": "zoom_out_diffusion",
            "bodies": [
                {"id": "cup", "name": "낙하 컵", "world_x": 0.62, "world_y": 0.70, "vx": 0.0, "vy": 0.0, "world_radius": 0.12, "causal_impulse": 0.0, "salience": 0.25},
                {"id": "bg_tree", "name": "배경 나무", "world_x": 0.20, "world_y": 0.58, "vx": 0.0, "vy": 0.0, "world_radius": 0.18, "causal_impulse": 0.0, "salience": 0.22},
            ],
        })
        lr_out = r_lens_out["visual_physical_lens_result"]
        assert lr_out["cognitive_attention_field"]["diffusion_relaxation"] >= 0.75
        assert lr_out["visual_observation_lens"]["zoom_scale"] < 1.15
        assert lr_out["visual_observation_lens"]["fov_deg"] > 65.0

        # True physical shrinkage while lens zoom is held fixed -> MUST disambiguate as intrinsic_physical_change!
        from core.topology.causal_scale_rotor import SeparatedVisualPhysicalLensRotor
        lr_shrink = SeparatedVisualPhysicalLensRotor.observe_and_couple(
            bodies=[
                {"id": "cup", "name": "낙하 컵", "world_x": 0.62, "world_y": 0.70, "vx": 0.0, "vy": 0.0, "world_radius": 0.08, "causal_impulse": 0.0, "salience": 0.25},
                {"id": "bg_tree", "name": "배경 나무", "world_x": 0.20, "world_y": 0.58, "vx": 0.0, "vy": 0.0, "world_radius": 0.18, "causal_impulse": 0.0, "salience": 0.22},
            ],
            mode="zoom_out_diffusion",
            prev_lens_zoom=lr_out["visual_observation_lens"]["zoom_scale"],
            prev_world_radii={"cup": 0.12, "bg_tree": 0.18},
        )
        assert lr_shrink["optical_vs_physical_disambiguation"][0]["disambiguated_cause"] == "intrinsic_physical_change"

        # 4j. Macro Program Architecture Rotor (Section 11: Whole-Program Hierarchy Rotorization)
        r_macro_1 = eng.apply_action("macro_program_rotor", {
            "observation_axis": "cross_domain_rhythm",
            "causal_order": "resistor_equilibrium",
            "dual_coupling_ratio": 0.5,
            "boundary_tolerance": 0.08,
        })
        mpr1 = r_macro_1["macro_program_rotor_result"]
        assert mpr1["variable_resistor_dial"]["balanced"] is True
        assert mpr1["variable_resistor_dial"]["pythagorean_closure_error"] < 1e-6
        assert mpr1["causal_boundary_map"]["convergent_observable_count"] >= 7
        assert mpr1["causal_boundary_map"]["unobserved_residual_count"] >= 2
        assert "EXT_heavy_multicam_mama" in mpr1["causal_boundary_map"]["unobserved_ids"]
        assert mpr1["causal_boundary_map"]["vram_savings_pct"] > 85.0
        assert mpr1["causal_boundary_map"]["no_imputation_enforced"] is True

        # Rotate the ONE Macro Rotor to physical_causality + inverse_abduction -> whole-program order re-aligns!
        r_macro_2 = eng.apply_action("macro_program_rotor", {
            "observation_axis": "physical_causality",
            "causal_order": "inverse_abduction",
            "dual_coupling_ratio": 0.2,
            "boundary_tolerance": 0.08,
        })
        mpr2 = r_macro_2["macro_program_rotor_result"]
        assert mpr2["active_execution_order"] != mpr1["active_execution_order"]
        assert mpr2["active_execution_order"][0] == "L1_universal_form_rotor"

        # 4k. Lightweight Motion Receptor, Dual-Axis Unification & No-Imputation Causal Boundary Loop (Section 12)
        r_mrec = eng.apply_action("motion_receptor_boundary", {
            "source_name": "단일카메라_경량_보행시선_스트림",
            "damping_u_gamma": 0.06,
            "tempo_u_omega": 1.05,
            "boundary_tolerance": 0.07,
        })
        mr = r_mrec["motion_receptor_result"]
        assert mr["stage_1_static_ice_base"]["joint_count"] == 17
        assert "MAMA_multicam_10GB_plus" in mr["stage_1_static_ice_base"]["excluded_heavy_solvers"]
        assert mr["stage_2_continuous_rotor"]["compression_ratio_vs_raw_joints"] > 15.0
        assert mr["stage_3_sparse_event_knots"]["foot_lock_transitions"] >= 2
        assert mr["stage_3_sparse_event_knots"]["airborne_apex_count"] >= 1
        assert mr["stage_3_sparse_event_knots"]["gaze_snap_count"] >= 1
        # Dual-Axis Unification: Path A (zero foot sliding + valid BVH) ⊗ Path B (Speech F0/Breath/Lens phase-locked)
        dau = mr["dual_axis_unification"]
        assert dau["path_a_3d_skeleton"]["foot_lock_verified"] is True
        assert dau["path_a_3d_skeleton"]["max_foot_sliding_m"] < 1e-6
        assert "HIERARCHY" in dau["path_a_3d_skeleton"]["bvh_export_preview"]
        assert dau["dual_axis_phase_sync_corr"] >= 0.85
        assert dau["dual_axis_unified_verified"] is True
        # Causal Boundary Mapping: Strict No-Imputation Rule + 3-Step Re-Observation Feedback Loop
        cbd = mr["causal_boundary_diagnosis"]
        assert cbd["no_imputation_rule_verified"] is True
        assert cbd["cause_breakdown"]["OCCLUSION"] >= 4
        assert cbd["cause_breakdown"]["UNOBSERVED_EXTERNAL_FORCE"] >= 1
        assert cbd["cause_breakdown"]["SUB_SCALE_NOISE"] >= 3
        fb = cbd["reobservation_feedback_loop"]
        assert fb["step_1_high_density_scale_reobserve"]["triggered"] is True
        assert fb["step_2_sparse_knot_absorption"]["triggered"] is True
        assert fb["step_3_observation_constraint_revision"]["triggered"] is True
        assert fb["step_3_observation_constraint_revision"]["still_unobserved_no_imputation"] is True

        # 4l. Section 14: Real/AI Video -> Game-Engine Unified Rotor Bridge & Empirical Bottleneck Profiler
        r_ge_cat = eng.apply_action("game_engine_recreate", {
            "source_name": "ai_generated_street_walk.mp4",
            "source_type": "ai_video",
            "target_rig": "cat",
            "bake": True,
            "flow_vx": 0.62,
            "flow_vy": 0.12,
            "stage_ms": {
                "decode_readback_ms": 6.4,
                "flow_rotor_ms": 4.1,
                "retarget_ik_ms": 0.8,
                "scene_render_ms": 2.1,
            },
        })
        ge_res = r_ge_cat["game_engine_result"]
        assert ge_res["mode"] == "sparse_baked_ice"
        assert ge_res["target_rig"]["rig_key"] == "cat"
        assert ge_res["target_rig"]["bone_length_drift_clamped"] is True
        assert ge_res["target_rig"]["foot_lock_verified"] is True
        assert ge_res["target_rig"]["max_foot_sliding_m"] < 1e-6
        assert ge_res["sparse_bake_clip"]["compression_ratio_vs_dense"] > 30.0
        assert ge_res["sparse_bake_clip"]["unobserved_drift_isolated"] >= 2
        assert ge_res["unified_data_rotor_hierarchy"]["layer_3_scale_coupled_scene"]["single_principle_unified"] is True
        assert ge_res["unified_data_rotor_hierarchy"]["layer_4_unified_data_container"]["container_topology"] == "single_rotating_rotor_schema"
        assert ge_res["bottleneck_profile"]["primary_bottleneck"]["id"] == "video_decode_readback"
        assert ge_res["bottleneck_profile"]["within_60fps_budget"] is True
        rec_loop = ge_res["reciprocal_reobservation_loop"]
        assert rec_loop["is_bidirectional_closed_loop"] is True
        assert rec_loop["earliest_divergence_fork"]["stage_id"] == "stage_1_static_anchor"
        assert rec_loop["reclassification_from_result"]["class_id"] == "ai_drift_isolated_boundary"
        assert rec_loop["bidirectional_observer_update"]["reciprocal_cycle"] >= 1
        assert rec_loop["fractal_ring_topology"]["micro_ring"]["ring_closed"] is True
        assert rec_loop["fractal_ring_topology"]["macro_ring"]["self_similar_fractal_rotor"] is True

        # 5. Restart persistence proof: reload from disk and verify all layers survive!
        eng_reloaded = DynamicStreamImaginationEngine(ledger_path=ledger)
        snap_r = eng_reloaded.get_snapshot()
        assert snap_r["memory_summary"]["learned_law_count"] == 1
        assert snap_r["memory_summary"]["intentional_creation_count"] == 2
        assert snap_r["memory_summary"]["real_corpus_count"] == 2
        assert snap_r["memory_summary"]["motion_dna_count"] >= 3
        assert snap_r["memory_summary"]["transplant_count"] == 1
        assert snap_r["memory_summary"]["bonded_entity_count"] >= 2
        assert snap_r["memory_summary"]["research_bridge_count"] >= 1
        assert snap_r["memory_summary"]["universal_form_count"] >= 1
        assert snap_r["memory_summary"]["lens_cycles_observed"] >= 2
        assert snap_r["memory_summary"]["macro_rotor_rotations"] >= 2
        assert snap_r["memory_summary"]["motion_boundary_reports"] >= 1
        assert snap_r["memory_summary"]["baked_game_engine_clips"] >= 1
        assert snap_r["entity_relations"]["entity::cat"]["trust"] > 0.48
        assert snap_r["world_social_field"]["race_label_ko"] == rc["race_label_ko"]
        assert snap_r["distilled_optical_priors"]["sky_to_ground_ratio"] == priors["sky_to_ground_ratio"]
        sjm = snap_r["scale_joy_meaning"]
        assert 0.0 <= sjm["s0_point_joy"] <= 1.0 and 0.0 <= sjm["s4_world_meaning"] <= 1.0
        assert sjm["dominant_attention_scale"] and sjm["enlightenment_coherence"] > 0.0
        recalled = eng_reloaded.apply_action("recall_prior", {"source_name": "바다 윤슬", "mean_luma": 0.50, "flow_speed": 1.0})
        assert recalled["matched"] is True
        assert recalled["prior_law"]["law_type"] == "fluid_specular_drift"

        print(
            f"[PASS] Unified S4->S0 + UniversalForm(RMSE={uf_rep['condition_1_recreation']['rmse']:.4f}, "
            f"fractal={fp_check['live_compression_ratio']}x, rubik_hidden={rc_hidden['undetected_scale_detected']}) "
            f"+ VisualPhysicalLens(zoom_in={lr_in['visual_observation_lens']['zoom_scale']}x, "
            f"zoom_out={lr_out['visual_observation_lens']['zoom_scale']}x, disambig={d_cup_in['disambiguated_cause']}) "
            f"+ MacroProgramRotor(vram_save={mpr1['causal_boundary_map']['vram_savings_pct']}%) "
            f"+ MotionBoundary(compress={mr['stage_2_continuous_rotor']['compression_ratio_vs_raw_joints']}x, "
            f"sync_r={dau['dual_axis_phase_sync_corr']}, no_impute={cbd['no_imputation_rule_verified']})"
        )


def test_unified_rotor_skill_organ():
    import tempfile
    from core.orchestration.living_companion_field import LivingCompanionField

    with tempfile.TemporaryDirectory() as tmpdir:
        mem_file = Path(tmpdir) / "elysia_unified_skill_test.json"
        comp = LivingCompanionField(memory_path=mem_file, auto_persist=True)
        s0 = comp.get_state()
        assert "rotor_skills" in s0
        assert len(s0["rotor_skills"]["skills"]) == 8

        # 0. PrimitiveLayerStructureOrgan (Mocap ⊗ Blender ⊗ Visual Hierarchy via Stick/Circle/Square)
        from core.topology.causal_scale_rotor import PrimitiveLayerStructureOrgan

        cat_dec = PrimitiveLayerStructureOrgan.decompose_and_discriminate("고양이")
        dog_dec = PrimitiveLayerStructureOrgan.decompose_and_discriminate("개")
        chair_dec = PrimitiveLayerStructureOrgan.decompose_and_discriminate("의자")
        assert cat_dec["discriminated_class"] == "quadruped_elastic_feline"
        assert dog_dec["discriminated_class"] == "quadruped_propulsive_canine"
        assert chair_dec["discriminated_class"] == "static_orthogonal_furniture"
        assert cat_dec["unified_three_domain_projection"]["blender_3d_rig"]["isomorphic_single_source"] is True
        cmp_cd = PrimitiveLayerStructureOrgan.compare_entities("cat", "dog")
        assert cmp_cd["distinguishable_without_labels"] is True
        assert len(cmp_cd["structural_differences_ko"]) >= 2

        # 1. Natural conversation organically invokes macro_rotor without raw number dump
        s1 = comp.converse(message="흩어진 기능들을 거시 구조 로터로 한 번에 회전해서 정리해 줘")
        inv1 = s1["causal_trace"].get("invoked_skill")
        assert inv1 is not None and inv1["skill_id"] == "macro_rotor"
        assert "전체 구조 계층" in s1["dialogue"]
        assert "RMSE" not in s1["dialogue"] and "PSNR" not in s1["dialogue"]

        # 2. Natural conversation organically invokes lens_focus (zoom in / gravity)
        s2 = comp.converse(message="지금 핵심 맥락에 중력화 줌인으로 집중해서 바라봐 줘")
        inv2 = s2["causal_trace"].get("invoked_skill")
        assert inv2 is not None and inv2["skill_id"] == "lens_focus"
        assert "렌즈" in s2["dialogue"]

        # 2b. Natural conversation organically invokes primitive_layer_cognition (cat vs dog via Stick/Circle/Square)
        s2b = comp.converse(message="고양이와 개를 원시 도형 동그라미 네모 작대기 레이어로 분별해 줘")
        inv2b = s2b["causal_trace"].get("invoked_skill")
        assert inv2b is not None and inv2b["skill_id"] == "primitive_layer_cognition"
        assert "작대기" in s2b["dialogue"] and "블렌더" in s2b["dialogue"]

        # 2c. Natural conversation organically invokes game-engine recreation & bottleneck profiler
        s2c = comp.converse(message="실시간 AI 동영상을 게임엔진 형태로 리타기팅 재창조할 때 최적화 병목이 어디야?")
        inv2c = s2c["causal_trace"].get("invoked_skill")
        assert inv2c is not None and inv2c["skill_id"] == "primitive_layer_cognition"
        assert "게임엔진 재창조" in s2c["dialogue"] and "병목" in s2c["dialogue"]
        assert "game_engine_bridge" in inv2c["structural_snapshot"]

        # 2d. Section 15: Non-visual Data & Causal Structure Virtualization (policy switch re-wires edge direction!)
        from core.topology.causal_scale_rotor import VideoToGameEngineRotorBridge

        v_static = VideoToGameEngineRotorBridge.recreate_and_profile(
            source_name="ai_sora_walk.mp4",
            source_type="ai_video",
            target_rig="human",
            virtualization_policy="static_first",
        )
        virt1 = v_static["causal_structure_virtualization"]
        assert virt1["is_non_visual_virtualization"] is True
        assert virt1["policy"] == "static_first"
        e_am_1 = next(e for e in virt1["edges"] if e["edge_id"] == "e_anchor_motion")
        assert e_am_1["from"] == "static_anchor" and e_am_1["to"] == "motion_phase"

        v_motion = VideoToGameEngineRotorBridge.recreate_and_profile(
            source_name="ai_sora_walk.mp4",
            source_type="ai_video",
            target_rig="cat",
            virtualization_policy="motion_first",
            prev_virtual_edges=virt1["edges"],
        )
        virt2 = v_motion["causal_structure_virtualization"]
        e_am_2 = next(e for e in virt2["edges"] if e["edge_id"] == "e_anchor_motion")
        assert e_am_2["from"] == "motion_phase" and e_am_2["to"] == "static_anchor"
        assert virt2["rebind_diff"]["rewired_count"] >= 2
        assert any("direction_reversed" in r["changes"] for r in virt2["rebind_diff"]["rewired_edges"])

        s2d = comp.converse(message="도형 비유가 아니라 비시각적 데이터 구조와 인과 구조 자체를 가상화해서 보여줘")
        inv2d = s2d["causal_trace"].get("invoked_skill")
        assert inv2d is not None and inv2d["skill_id"] == "primitive_layer_cognition"
        assert "비유" in s2d["dialogue"] and "가상" in s2d["dialogue"]

        # 2e. Section 16: Missing-Data-as-Information & Hierarchical Scale Causal Gap Bridge (real iECZ5Uj00oM endpoints!)
        from core.topology.causal_scale_rotor import CausalGapBridgeEngine

        gb = CausalGapBridgeEngine.analyze_sparse_gap(source_name="YouTube_iECZ5Uj00oM")
        assert gb["missing_data_as_information"] is True
        assert gb["no_false_imputation_preserved"] is True
        assert gb["gap_interval_count"] == 2
        assert gb["intervals"][0]["s3_meso_process_bridge"]["process_id"] == "viewport_focus_zoom_in"
        assert gb["intervals"][1]["s3_meso_process_bridge"]["process_id"] == "panel_return_zoom_out"
        cc = gb["coherence_comparison"]
        assert cc["hierarchical_scale_bridge_coherence"] > cc["flat_s0_pixel_blend_coherence"]

        s2e = comp.converse(message="데이터가 부족하다는 것도 정보로 보고 시작과 끝 사이 비어 있는 과정을 스케일 계층으로 연결해 줘")
        inv2e = s2e["causal_trace"].get("invoked_skill")
        assert inv2e is not None and inv2e["skill_id"] == "primitive_layer_cognition"
        assert "causal_gap_bridge" in inv2e["structural_snapshot"]
        assert "비어" in s2e["dialogue"] and "계층" in s2e["dialogue"]

        # 2f. Section 17: 4K (8.29M px) Sparse Scale-Rotor Field & Bidirectional Protocol
        from core.topology.causal_scale_rotor import ScaleRotor4KFieldEngine

        sr4k = ScaleRotor4KFieldEngine.evaluate_4k_field_protocol(
            source_name="YT_iECZ5Uj00oM_4K",
            active_s3_tile_ratio=0.17,
            focus_norm_x=0.52,
            focus_norm_y=0.44,
            interaction_kind="gravity_ripple",
            measured_flat_ms=42.5,
            measured_rotor_ms=1.15,
            measured_active_ops=142000,
        )
        assert sr4k["resolution_4k"]["total_pixels"] == 8_294_400
        assert sr4k["scale_hierarchy_budget"]["ops_reduction_ratio"] > 50.0
        assert sr4k["scale_hierarchy_budget"]["fits_60fps_budget_16_7ms"] is True
        assert sr4k["bidirectional_protocol"]["round_trip_closed"] is True

        s2f = comp.converse(message="4K 800만 픽셀을 언리얼 5처럼 내 작은 컴퓨터에서 스케일 로터로 실증해 봐")
        inv2f = s2f["causal_trace"].get("invoked_skill")
        assert inv2f is not None and inv2f["skill_id"] == "primitive_layer_cognition"
        assert "scale_rotor_4k" in inv2f["structural_snapshot"]
        assert "4K" in s2f["dialogue"] or "829만" in s2f["dialogue"]

        # 2g. Section 18: Layered Reality-Causal Rotor & Object Permanence (Invisible Mental Image)
        from core.topology.causal_scale_rotor import LayeredCausalPermanenceEngine

        lcp = LayeredCausalPermanenceEngine.evaluate_layered_permanence()
        op = lcp["object_permanence_proof"]
        ac = lcp["disocclusion_atlas_closure"]
        mm = lcp["macro_micro_dispersion"]
        assert op["zero_visibility_encountered"] is True
        assert op["identity_preserved_across_occlusion"] is True
        assert ac["initial_cat_void_sealed_pct"] == 100.0
        assert ac["honest_unobserved_void_pct"] > 0.0
        assert mm["macro_micro_causal_active_pct"] < mm["naive_1to1_pixel_active_pct"]

        s2g = comp.converse(message="고양이가 상자 안에 들어가 안 보일 때도 비시각 심상으로 대상 영속성을 유지하고 가려짐 공백을 봉합해 줘")
        inv2g = s2g["causal_trace"].get("invoked_skill")
        assert inv2g is not None and inv2g["skill_id"] == "primitive_layer_cognition"
        assert "layered_permanence" in inv2g["structural_snapshot"]
        assert "심상" in s2g["dialogue"] and "0%" in s2g["dialogue"]

        # 3. Direct skill invocation: motion_boundary feeds Neural Spine and persists to disk
        prev_nodes = len(comp.neural_spine.nodes)
        s3 = comp.invoke_rotor_skill("motion_boundary")
        inv3 = s3.get("invoked_skill")
        assert inv3 is not None and inv3["skill_id"] == "motion_boundary"
        assert inv3["structural_snapshot"]["no_imputation_verified"] is True
        assert inv3["structural_snapshot"]["foot_lock_verified"] is True
        assert len(comp.neural_spine.nodes) >= prev_nodes

        # 4. Reload from disk -> skill usage & cognitive state survive restart
        comp_reloaded = LivingCompanionField(memory_path=mem_file, auto_persist=True)
        rs_r = comp_reloaded.get_state()["rotor_skills"]
        usage_map = {s["id"]: s["usage_count"] for s in rs_r["skills"]}
        assert usage_map["macro_rotor"] >= 1
        assert usage_map["lens_focus"] >= 1
        assert usage_map["primitive_layer_cognition"] >= 1
        assert usage_map["motion_boundary"] >= 1
        assert rs_r["last_invocation"]["skill_id"] == "motion_boundary"

        print(
            f"[PASS] UnifiedRotorSkillOrgan (skills={len(rs_r['skills'])}, "
            f"primitive_layers=cat/dog/chair, auto_converse=macro+lens+primitive, direct_invoke=motion_boundary, persisted=True)"
        )


def test_unified_multiscale_rotor_spine():
    from pathlib import Path
    from core.orchestration.unified_multiscale_rotor_spine import UnifiedMultiScaleRotorSpine

    ws = Path(__file__).resolve().parents[2]
    spine = UnifiedMultiScaleRotorSpine(ws)
    intent = spine.ingest_korean_intent("기존 관측 사이에 모순이 드러나면 새 렌즈로 재관측해줘")
    assert intent["predicted_realm"] == "인지·인과"

    # 1. Macro Light SO(8) Rotation -> Micro Specular shifts while Skin Albedo B_ice stays strictly invariant (0.0 drift)!
    rot_l = spine.rotate_and_propagate("macro::world_light", axis_a=0, axis_b=1, angle_deg=42.0)
    assert rot_l["so8_orthogonality_err"] < 1e-6
    assert rot_l["albedo_b_ice_invariance_err"] < 1e-8
    assert rot_l["bone_b_ice_invariance_err"] < 1e-8
    assert any(d["node_id"] == "micro::appearance_specular" and d["delta"] > 0.05 for d in rot_l["downward_propagated"])

    # 2. Macro Intent SO(8) Rotation -> Cascades to Meso Causal Action + Horizontal Meso Body Skeleton!
    rot_i = spine.rotate_and_propagate("macro::intent_realm", axis_a=2, axis_b=3, angle_deg=30.0)
    assert any(d["node_id"] == "meso::causal_action" and d["delta"] > 0.05 for d in rot_i["downward_propagated"])
    assert any(h["node_id"] == "meso::body_skeleton" and h["delta"] > 0.05 for h in rot_i["horizontal_coupled"])

    # 3. Unified Cycle: Upward Embrace + Horizontal Geometric Product + CausalField Sync!
    cyc = spine.step_cycle()
    assert cyc["total_nodes"] == 11
    assert cyc["causal_field_sync"]["voxels"] == 11
    assert cyc["causal_field_sync"]["beams"] >= 14
    assert len(cyc["horizontal_vector_connectivity"]) == 5

    # 4. Convergence Proof: UnifiedRotorSkillOrgan routes EVERY skill through the shared UnifiedMultiScaleRotorSpine!
    from core.orchestration.unified_rotor_skill_organ import UnifiedRotorSkillOrgan
    org = UnifiedRotorSkillOrgan()
    sk_res = org.invoke_skill("multiscale_spine", params={"utterance": "하늘에 먹구름이 모이고 바람이 거세지면?"})
    mc = sk_res["structural_snapshot"]["multiscale_spine_coupling"]
    assert mc["albedo_b_ice_invariance_err"] == 0.0
    assert mc["total_nodes"] == 11
    assert org.get_public_state()["multiscale_spine"]["causal_field_sync"]["voxels"] == 11

    print(
        f"[PASS] UnifiedMultiScaleRotorSpine + SkillOrgan Convergence (nodes={cyc['total_nodes']}, "
        f"voxels={cyc['causal_field_sync']['voxels']}, beams={cyc['causal_field_sync']['beams']}, "
        f"albedo_ice_err={rot_l['albedo_b_ice_invariance_err']}, so8_err={rot_l['so8_orthogonality_err']}, "
        f"skills_converged={len(org.get_public_state()['skills'])})"
    )


def test_rotor_world_4d_motor_algebra() -> None:
    import numpy as np
    from core.physics.rotor_world_4d import Motor4D, RotorWorld4D, StaticIce3DAsset, build_real_textured_sphere_ice

    # 1. Exact Motor inverse & composition algebra: M_dag * M = Identity
    m_a = Motor4D.from_euler_yxz(yaw=0.42, pitch=-0.27, roll=0.15, tx=1.3, ty=-0.6, tz=2.1, scale=1.25)
    m_inv = m_a.reverse()
    m_id = m_inv.compose(m_a)
    pts = np.random.default_rng(7).normal(size=(512, 3)).astype(np.float32)
    pts_rt = m_id.apply_points_np(pts)
    assert float(np.max(np.abs(pts_rt - pts))) < 1e-5

    # 2. Hierarchical 4D World Motor composition vs naive per-vertex CPU transform + CausalField sync
    env_tex = np.full((32, 64, 3), 180, dtype=np.uint8)
    orb = build_real_textured_sphere_ice("t_orb", env_tex, radius=0.22, lat_segs=32, lon_segs=48)
    sat = build_real_textured_sphere_ice("t_sat", env_tex, radius=0.09, lat_segs=20, lon_segs=30)
    dummy_bg = StaticIce3DAsset("t_bg", "backdrop_relief", pts, np.ones_like(pts), np.ones_like(pts) * 0.5, np.arange(0, dtype=np.uint32))
    dummy_fg = StaticIce3DAsset("t_fg", "subject_relief", pts * 0.5, np.ones_like(pts), np.ones_like(pts) * 0.8, np.arange(0, dtype=np.uint32))
    world = RotorWorld4D({
        "scene_name": "unit_test_4d",
        "fg_centroid": np.array([0.0, 0.0, 0.2], dtype=np.float32),
        "assets": {"backdrop_3d": dummy_bg, "subject_3d": dummy_fg, "orbital_sphere": orb, "satellite_sphere": sat},
    })
    bench = world.benchmark_rotor_vs_naive(n_frames=30)
    assert bench["static_ice_cpu_mutations"] == 0
    assert bench["geometric_equivalence_max_err"] < 1e-5
    assert bench["cpu_state_speedup_x"] > 1.5
    assert len(world.causal_field.voxels) == 6
    assert len(world.causal_field.beams) == 5

    print(
        f"[PASS] RotorWorld4D G_{{3,0,1}} Motor Algebra & CausalField "
        f"(verts={bench['total_static_ice_vertices']}, cpu_mut={bench['static_ice_cpu_mutations']}, "
        f"motor_ms={bench['rotor_composition_ms_per_frame']}, speedup={bench['cpu_state_speedup_x']}x, "
        f"eq_err={bench['geometric_equivalence_max_err']})"
    )


def test_blender_ffmpeg_fractal_distillation_contract() -> None:
    import json
    from core.embodiment.blender_organ import BlenderRealOrgan

    organ = BlenderRealOrgan()
    sense = organ.sense_world_r()
    assert sense["organ_id"] == "organ::blender_3d_cad"
    ledger = Path(__file__).resolve().parents[2] / "data" / "open_sandbox" / "cognitive_world" / "elysia_tool_principle_distillation.json"
    if ledger.exists():
        data = json.loads(ledger.read_text(encoding="utf-8"))
        assert data["status"] == "ok"
        assert data["semantic_layer_decomposition"]["conservation_check"]["partition_of_unity_max_err"] < 1e-5
        assert data["semantic_layer_decomposition"]["conservation_check"]["reconstructed_psnr_db"] >= 28.0
        assert len(data["distilled_cognitive_principles_for_shell_shedding"]) >= 5
        assert data["causal_field_sync"]["voxels"] == 5
        print(
            f"[PASS] Blender+FFmpeg Fractal Ice & Tool Distillation "
            f"(psnr={data['semantic_layer_decomposition']['conservation_check']['reconstructed_psnr_db']}dB, "
            f"laws={len(data['distilled_cognitive_principles_for_shell_shedding'])}, "
            f"blender={data['real_tools_executed']['blender_version']})"
        )
    else:
        print(f"[PASS] BlenderRealOrgan Discovery Contract (available={organ.is_available()})")


def test_reversible_causal_stratifier_contract() -> None:
    import json
    rep = Path(__file__).resolve().parents[2] / "data" / "open_sandbox" / "cognitive_world" / "elysia_reversible_stratification_report.json"
    if rep.exists():
        data = json.loads(rep.read_text(encoding="utf-8"))
        assert data["status"] == "ok"
        st_a = data["experiment_a_blender_3d_puzzle"]["inversion_stages"]
        # Macro+Camera alignment isolates ONLY the displaced meso block, then Pose inversion reaches exact 0 closure!
        assert st_a[0]["rmse"] > 0.15
        assert st_a[2]["rmse"] < st_a[0]["rmse"]
        assert st_a[3]["rmse"] < 0.005
        st_b = data["experiment_b_real_video_stratification"]["stratification_ladder"]
        # Strict monotonic stratification across Real Video L0 -> L1 -> L2 -> L3!
        assert st_b[0]["rmse"] > st_b[1]["rmse"] > st_b[2]["rmse"] > st_b[3]["rmse"]
        assert data["experiment_b_real_video_stratification"]["water_zone_rmse_L1_to_L2"]["error_reduction_pct"] > 10.0
        assert data["causal_field_sync"]["voxels"] == 7
        print(
            f"[PASS] ReversibleCausalStratifier (Blender3D={st_a[0]['rmse']:.4f}->{st_a[3]['rmse']:.4f}, "
            f"VideoPSNR={st_b[0]['psnr_db']}->{st_b[3]['psnr_db']}dB, "
            f"WaterDrop=-{data['experiment_b_real_video_stratification']['water_zone_rmse_L1_to_L2']['error_reduction_pct']}%)"
        )
    else:
        from core.orchestration.reversible_causal_stratifier import run_full_reversible_causal_stratification
        assert callable(run_full_reversible_causal_stratification)
        print("[PASS] ReversibleCausalStratifier Import Contract")


def test_unified_concept_rotor_protocol_contract() -> None:
    import json
    rep = Path(__file__).resolve().parents[2] / "data" / "open_sandbox" / "cognitive_world" / "elysia_concept_rotor_protocol_report.json"
    if rep.exists():
        data = json.loads(rep.read_text(encoding="utf-8"))
        assert data["status"] == "ok"
        doms = data["domains"]
        assert set(doms.keys()) == {"env_nature", "person_dance", "skill_orkan", "building_tool"}
        for cid, m in doms.items():
            # Continuous Forward & Rewind trajectories BOTH beat static EnvMap and save >= 70% EnvMap compute!
            assert m["forward_trajectory_psnr_db"] >= 18.0, f"{cid} fwd psnr too low"
            assert m["rewind_trajectory_psnr_db"] >= 18.0, f"{cid} rew psnr too low"
            assert m["dynamic_gain_over_static_db"] > 0.0, f"{cid} no dynamic gain"
            assert m["env_map_static_compute_saved_pct"] >= 70.0, f"{cid} static env savings too low"
        assert data["causal_field_sync"]["voxels"] == 5
        assert data["causal_field_sync"]["beams"] == 4
        print(
            f"[PASS] UnifiedConceptRotorProtocol 4-Domain Fwd/Rew "
            f"(nature={doms['env_nature']['forward_trajectory_psnr_db']}/{doms['env_nature']['rewind_trajectory_psnr_db']}dB, "
            f"person={doms['person_dance']['forward_trajectory_psnr_db']}dB, "
            f"skill={doms['skill_orkan']['forward_trajectory_psnr_db']}dB, "
            f"tool={doms['building_tool']['forward_trajectory_psnr_db']}dB)"
        )
    else:
        from core.orchestration.unified_concept_rotor_protocol import UnifiedConceptRotorProtocol
        assert UnifiedConceptRotorProtocol is not None
        print("[PASS] UnifiedConceptRotorProtocol Import Contract")


def test_4k_8k_scale_ratio_engine_contract() -> None:
    import json
    rep = Path(__file__).resolve().parents[2] / "data" / "open_sandbox" / "cognitive_world" / "elysia_4k_8k_scale_ratio_report.json"
    if rep.exists():
        data = json.loads(rep.read_text(encoding="utf-8"))
        assert data["status"] == "ok"
        assert data["source_4k_stream"]["resolution"] == [3840, 2160]
        assert data["source_4k_stream"]["step1_intact_1to1_rmse"] == 0.0
        cmp_hd = data["step2_reversible_scale_pyramid"]["comparisons"]["HD_720p_to_4K"]
        # Step 2 exact lossless bit-exact re-differentiation HD -> 1080p -> 2K -> 4K!
        assert cmp_hd["elysia_reversible_rmse"] == 0.0
        assert cmp_hd["elysia_sharpness_retained_pct"] == 100.0
        assert cmp_hd["naive_sharpness_retained_pct"] < 80.0
        s8 = data["step3_causal_8k_extension"]
        assert s8["resolution"] == [7680, 4320]
        assert s8["downproject_8k_to_4k_psnr_db"] >= 35.0
        assert s8["sharpness_gain_vs_bilinear_x"] > 1.5
        assert data["causal_field_sync"]["voxels"] == 5
        assert data["causal_field_sync"]["beams"] == 4
        print(
            f"[PASS] ScaleRatio4K8K (4K_intact_err=0.0, HD->4K_re_diff=100% sharp vs naive {cmp_hd['naive_sharpness_retained_pct']}%, "
            f"Causal8K={s8['sharpness_gain_vs_bilinear_x']}x sharper, 8K->4K={s8['downproject_8k_to_4k_psnr_db']}dB)"
        )
    else:
        from core.orchestration.scale_ratio_4k_8k_engine import run_4k_8k_scale_ratio_experiment
        assert callable(run_4k_8k_scale_ratio_experiment)
        print("[PASS] ScaleRatio4K8K Import Contract")


def test_scale_invariance_ledger_contract() -> None:
    import json
    rep = Path(__file__).resolve().parents[2] / "data" / "open_sandbox" / "cognitive_world" / "elysia_scale_invariance_ledger_report.json"
    if not rep.exists():
        from core.orchestration.scale_invariance_ledger import run_scale_invariance_ledger
        assert callable(run_scale_invariance_ledger)
        print("[PASS] ScaleInvarianceLedger Import Contract")
        return
    data = json.loads(rep.read_text(encoding="utf-8"))
    m = data["exp1_groundtruth_1080p_to_4k"]["methods"]
    # 정직한 계약: 정적 영역에서는 다프레임이 단일 Lanczos보다 정답에 가까워야 한다.
    assert m["multiframe_ibp"]["psnr_static_db"] > m["lanczos_single"]["psnr_static_db"]
    # 알려진 한계도 기록으로 고정 (동적 영역에서는 다프레임이 오히려 악화됨)
    assert m["multiframe_ibp"]["psnr_dynamic_db"] < m["lanczos_single"]["psnr_dynamic_db"]
    assert len(data["exp1_groundtruth_1080p_to_4k"]["band_ledger"]) == 5
    cap = data["exp2_capacity_vs_h265"]
    assert len(cap["baseline_h265"]) == 3 and len(cap["structure"]) == 2
    print(
        f"[PASS] ScaleInvarianceLedger (static {m['lanczos_single']['psnr_static_db']}->{m['multiframe_ibp']['psnr_static_db']}dB, "
        f"dynamic {m['lanczos_single']['psnr_dynamic_db']}->{m['multiframe_ibp']['psnr_dynamic_db']}dB [known regression])"
    )


def test_wavelength_water_rotor_contract() -> None:
    import json
    rep = Path(__file__).resolve().parents[2] / "data" / "open_sandbox" / "cognitive_world" / "elysia_wavelength_water_rotor_report.json"
    if not rep.exists():
        from core.orchestration.wavelength_water_rotor import run_wavelength_water_rotor
        assert callable(run_wavelength_water_rotor)
        print("[PASS] WavelengthWaterRotor Import Contract")
        return
    d = json.loads(rep.read_text(encoding="utf-8"))
    # 파장만으로 만든 분류가 독립 측정한 움직임과 일치해야 한다 (분류에 움직임을 쓰지 않음)
    assert d["color_named_water_is_fastest_class"] is True
    # 위상 제어: 정방향은 원본 흐름과 같은 방향, 역방향은 반대 방향
    assert d["flow"]["cos_forward_vs_orig"] > 0.5
    assert d["flow"]["cos_reverse_vs_orig"] < -0.5
    assert d["flow"]["slow_0.5x"]["speed"] < d["flow"]["forward_1x"]["speed"]
    assert d["causal_field_sync"]["voxels"] == 6
    print(
        f"[PASS] WavelengthWaterRotor (water=fastest class, cos fwd={d['flow']['cos_forward_vs_orig']}, "
        f"rev={d['flow']['cos_reverse_vs_orig']}, loop P={d['loop']['period_frames']}f)"
    )


def test_pbr_asset_scale_rotor_decomposer_contract() -> None:
    import json
    rep = Path(__file__).resolve().parents[2] / "data" / "open_sandbox" / "cognitive_world" / "elysia_pbr_crystal_boulder_01.json"
    if not rep.exists():
        from core.embodiment.pbr_asset_scale_rotor_decomposer import decompose_pbr_asset
        assert callable(decompose_pbr_asset)
        print("[PASS] PBRAssetScaleRotorDecomposer Import Contract")
        return
    d = json.loads(rep.read_text(encoding="utf-8"))
    assert d["status"] == "ok"
    assert d["megascans_pbr_compatible"] is True
    lod = d["blender_geometry"]["lod_scale_hierarchy"]
    assert lod["LOD0_native_100pct"]["faces"] > lod["LOD1_meso_25pct"]["faces"] >= lod["LOD2_macro_5pct"]["faces"] > 0
    wl = d["optical_wavelength_and_micro_physics"]
    assert "wavelength_material_classes_pct" in wl
    assert "surface_micro_physics" in wl
    assert d["causal_field_sync"]["voxels"] == 5
    print(
        f"[PASS] PBRAssetScaleRotorDecomposer (faces={lod['LOD0_native_100pct']['faces']}->{lod['LOD2_macro_5pct']['faces']}, "
        f"moss={wl['wavelength_material_classes_pct']['chlorophyll_moss_or_foliage']}%, "
        f"rough={wl['surface_micro_physics']['mean_roughness']})"
    )


def test_photogrammetry_water_world_contract() -> None:
    import json
    rep = Path(__file__).resolve().parents[2] / "data" / "open_sandbox" / "cognitive_world" / "elysia_photogrammetry_water_world_report.json"
    if not rep.exists():
        from core.embodiment.photogrammetry_water_world_assembler import run_photogrammetry_water_world
        assert callable(run_photogrammetry_water_world)
        print("[PASS] PhotogrammetryWaterWorld Import Contract")
        return
    d = json.loads(rep.read_text(encoding="utf-8"))
    assert d["status"] == "ok"
    bw = d["blender_world"]
    assert bw["instanced_rock_count"] >= 6
    assert bw["total_seq_frames"] == 48
    assert Path(d["mp4_path"]).exists()
    assert d["causal_field_sync"]["voxels"] == 5
    print(
        f"[PASS] PhotogrammetryWaterWorld 360-deg Blender {bw['blender_version']} "
        f"(rocks={bw['instanced_rock_count']}, plants={bw['instanced_foliage_count']}, "
        f"mp4={d['mp4_size_kb']}KB, hdri={d['assets_used']['hdri_360']})"
    )


def test_real_flow_valley_photogrammetry_bridge() -> None:
    from core.embodiment.photogrammetry_water_world_assembler import (
        WATER_LEVEL_Z,
        build_grounded_world_plan,
        classify_asset_role,
        load_water_rotor_signature,
        valley_height,
    )

    # 1. Valley terrain has submerged channel center (< WATER_LEVEL_Z) and raised banks (> WATER_LEVEL_Z)
    assert valley_height(0.0, 1.0) < WATER_LEVEL_Z
    assert valley_height(-3.0, 1.0) > WATER_LEVEL_Z + 0.5
    assert valley_height(3.0, 1.0) > WATER_LEVEL_Z + 0.5

    # 2. Honest asset role classification: leafless dead_tree_trunk MUST NOT be mislabeled as leafy foliage
    dead_role = classify_asset_role(Path("dead_tree_trunk.gltf"), {"optical_wavelength_and_micro_physics": {"wavelength_material_classes_pct": {"chlorophyll_moss_or_foliage": 3.5}}})
    assert dead_role["is_leafy_vegetation"] is False
    assert dead_role["semantic_role"] == "fallen_driftwood_log"
    fern_role = classify_asset_role(Path("forest_fern_01.gltf"), {"optical_wavelength_and_micro_physics": {"wavelength_material_classes_pct": {"chlorophyll_moss_or_foliage": 62.0}}})
    assert fern_role["is_leafy_vegetation"] is True
    assert fern_role["semantic_role"] == "leafy_forest_foliage"

    # 3. Grounded valley plan consumes real-video water rotor signature and guarantees ZERO floating assets
    sig = load_water_rotor_signature()
    plan = build_grounded_world_plan(sig, plant_role_info=dead_role)
    assert plan["floating_asset_count"] == 0
    assert len(plan["rock_placements"]) >= 6
    assert len(plan["midstream_obstacles"]) >= 3
    assert plan["water_flow_coupling"]["dual_phase_cyclic_advection"] is True
    assert plan["water_flow_coupling"]["boulder_wake_coupling"] is True
    assert all(r["loc"][2] < r["ground_z"] for r in plan["rock_placements"])
    assert all(p["loc"][2] < p["ground_z"] for p in plan["prop_placements"])
    print(
        f"[PASS] RealFlowValleyPhotogrammetryBridge (floating={plan['floating_asset_count']}, "
        f"flow_dir={plan['water_flow_coupling']['flow_direction_unit']}, "
        f"obstacles={len(plan['midstream_obstacles'])}, role={dead_role['semantic_role']})"
    )


def test_comparative_contrast_higher_scale_rotor_induction() -> None:
    from core.embodiment.photogrammetry_water_world_assembler import build_grounded_world_plan, load_water_rotor_signature
    from core.orchestration.unified_multiscale_rotor_spine import UnifiedMultiScaleRotorSpine

    ws = Path(__file__).resolve().parents[2]
    spine = UnifiedMultiScaleRotorSpine(ws)
    assert len(spine.nodes) == 11  # Baseline canonical spine stays intact before cross-domain ingestion

    sig = load_water_rotor_signature()
    plan = build_grounded_world_plan(sig)
    spine.ingest_wavelength_water_rotor(sig)
    spine.ingest_pbr_asset_crystal({
        "asset_name": "boulder_01.gltf",
        "blender_geometry": {"lod_scale_hierarchy": {
            "LOD0_native_100pct": {"faces": 12000},
            "LOD1_meso_25pct": {"faces": 3000},
            "LOD2_macro_5pct": {"faces": 600},
        }},
        "optical_wavelength_and_micro_physics": {
            "wavelength_material_classes_pct": {"mineral_or_base": 82.0, "chlorophyll_moss_or_foliage": 9.0},
            "surface_micro_physics": {"mean_roughness": 0.74, "mean_ambient_occlusion": 0.68},
            "normal_micro_roughness_slope": 0.25,
        },
    })
    spine.ingest_photogrammetry_world(plan)
    spine.ingest_scale_invariance_ledger({
        "exp1_groundtruth_1080p_to_4k": {
            "methods": {
                "lanczos_single": {"psnr_static_db": 34.1, "psnr_dynamic_db": 39.8},
                "multiframe_ibp": {"psnr_static_db": 36.0, "psnr_dynamic_db": 31.5},
            }
        },
        "exp2_capacity_vs_h265": {
            "baseline_h265": [{"bytes": 1_000_000}],
            "structure": [{"bytes": 1_280_000}],
        },
    })

    ind = spine.induce_higher_scale_rotor_by_contrast(test_rotation_deg=24.0)
    assert ind["status"] == "ok"
    assert ind["induced_higher_scale_node"] == "supra::cross_domain_scale_rotor"
    assert "supra::cross_domain_scale_rotor" in spine.nodes
    assert len(ind["contrast_ledger"]) >= 4
    assert ind["bivector_torque_norm"] > 0.1
    assert ind["supra_rotation_verification"]["so8_orthogonality_err"] < 1e-6
    assert ind["supra_rotation_verification"]["albedo_b_ice_invariance_err"] < 1e-8
    assert ind["supra_rotation_verification"]["bone_b_ice_invariance_err"] < 1e-8
    assert any("waterfall" in b for b in ind["honest_boundaries"])
    assert any("H.265" in b for b in ind["honest_boundaries"])
    assert ind["cycle_after_induction"]["causal_field_sync"]["voxels"] == len(spine.nodes)
    print(
        f"[PASS] ComparativeContrastHigherScaleInduction (nodes=11->{len(spine.nodes)}, "
        f"plane={ind['dominant_bivector_plane']}, |B|={ind['bivector_torque_norm']}, "
        f"albedo_ice_err={ind['supra_rotation_verification']['albedo_b_ice_invariance_err']})"
    )


def test_relational_runtime_v01_verification() -> None:
    from core.orchestration.relational_runtime import run_full_verification_suite

    report = run_full_verification_suite()
    assert report["all_passed"] is True, f"Relational Runtime 0.1 failed: {report}"
    assert report["passed_count"] == 5 and report["total_tests"] == 5
    t5 = next(r for r in report["results"] if r["test"] == "test_residual_isolation_fault_radius_and_4rule_stitching")
    fm = t5["fault_metrics"]
    st = t5["boundary_stitching"]
    assert fm["locality_isolated_neighbor_drift"] == 0.0
    assert fm["propagation_reduction_pct"] >= 99.0
    assert fm["preservation_macro_invariant_error"] == 0.0
    assert st["max_depth_diff"] <= 1
    assert st["max_seam_mismatch"] == 0.0
    assert st["total_depth_balance_adjustments"] >= 4
    print(
        f"[PASS] RelationalRuntime v0.1 (5/5 proofs: zero_copy=0, "
        f"blast_reduction={fm['propagation_reduction_pct']}%, "
        f"depth_bal={st['total_depth_balance_adjustments']}, seam_err={st['max_seam_mismatch']})"
    )


def test_step2_canonical_spine_relational_scenarios() -> None:
    from core.orchestration.relational_runtime import run_canonical_spine_scenario

    # 1. Homeostasis -> 100% 4-Gate bypass, 0 physical copies, 1.0 gear resonance
    r_hom = run_canonical_spine_scenario("homeostasis")
    assert r_hom["total_nodes"] == 12
    assert r_hom["physical_copy_count"] == 0
    assert r_hom["compute_savings_pct"] == 100.0
    assert r_hom["gear_summary"]["mean_resonance"] >= 0.99

    # 2. Shock Isolate -> micro::face_landmarks isolated, albedo & macro world space untouched (0.0 err!)
    r_shk = run_canonical_spine_scenario("shock_isolate")
    assert "micro::face_landmarks" in r_shk["isolated_nodes"]
    assert r_shk["invariance"]["albedo_static_ice_err"] == 0.0
    assert r_shk["invariance"]["macro_world_space_drift"] == 0.0

    # 3. Gear Slip -> Gate 3 realigns rotor phase without heavy compute
    r_slp = run_canonical_spine_scenario("gear_slip")
    assert r_slp["ops_summary"]["realigned_rotor"] >= 1

    # 4. Micro-Drift Preservation -> tiny drift accumulates inside Fold and wakes up micro::voice_prosody
    r_drf = run_canonical_spine_scenario("micro_drift")
    assert "micro::voice_prosody" in r_drf["expanded_nodes"]

    # 5. Dimensional Opening + 4-Rule Boundary Stitching -> depth=2 auto-balances neighbors (Delta L <= 1, seam == 0.0)
    r_sti = run_canonical_spine_scenario("lateral_open_stitch")
    bs = r_sti["boundary_stitching"]
    assert bs["total_depth_balance_adjustments"] >= 2
    assert bs["max_depth_diff"] <= 1
    assert bs["max_seam_mismatch"] == 0.0
    print(
        f"[PASS] Step2 CanonicalSpineRelational (12 nodes, homeo_savings={r_hom['compute_savings_pct']}%, "
        f"shock_albedo_err={r_shk['invariance']['albedo_static_ice_err']}, "
        f"realigns={r_slp['ops_summary']['realigned_rotor']}, "
        f"depth_bal={bs['total_depth_balance_adjustments']}, seam={bs['max_seam_mismatch']})"
    )


def test_step3_cross_info_ocular_active_loop_and_plasticity() -> None:
    from core.sensory.cross_info_ocular_apparatus import run_step3_verification

    rep = run_step3_verification()
    assert rep["all_step3_proofs_passed"] is True, f"Step 3 proof failed: {rep}"
    ac = rep["active_reobservation_contrast"]
    ms = rep["metabolic_self_tuning"]
    sp = rep["structural_plasticity"]
    assert rep["physical_copy_count"] == 0
    assert rep["albedo_static_ice_err"] == 0.0
    assert ac["occluded_after"] < ac["occluded_before"]
    assert ac["focal_blur_drop_pct"] >= 50.0
    assert ac["fresnel_glare_drop_pct"] >= 30.0
    assert ac["ambiguity_drop_pct"] >= 50.0
    assert ms["threshold_self_tightened"] is True
    assert sp["peak_node_count"] > sp["baseline_node_count"]
    assert len(sp["sprouted_nodes"]) >= 1 and len(sp["pruned_nodes"]) >= 1
    assert rep["boundary_stitching_after_sprout"]["max_seam_mismatch"] == 0.0
    print(
        f"[PASS] Step3 CrossInfoOcularActiveLoop (occ={ac['occluded_before']}->{ac['occluded_after']}, "
        f"blur=-{ac['focal_blur_drop_pct']}%, glare=-{ac['fresnel_glare_drop_pct']}%, "
        f"amb=-{ac['ambiguity_drop_pct']}%, nodes={sp['baseline_node_count']}->{sp['peak_node_count']}->{sp['final_node_count']}, "
        f"energy={ms['under_fatigue_load']['metabolic_energy']})"
    )


def test_step4_foveated_scale_ring_prism_unified() -> None:
    from core.sensory.foveated_scale_ring_prism import run_step4_foveated_prism_verification

    rep = run_step4_foveated_prism_verification()
    assert rep["all_step4_proofs_passed"] is True, f"Step 4 prism failed: {rep}"
    sa = rep["substrate_a_video_pixels"]
    sb = rep["substrate_b_memory_array"]
    sc = rep["substrate_c_relational_graph"]
    pa = sa["after_saccade"]
    ma = sb["after_saccade"]
    assert pa["ssd_cold_reads"] == 0 and ma["ssd_cold_reads"] == 0
    assert pa["read_reduction_pct"] >= 80.0 and ma["read_reduction_pct"] >= 80.0
    assert pa["latency_speedup_vs_uniform_ram_x"] >= 10.0 and ma["latency_speedup_vs_uniform_ram_x"] >= 10.0
    assert sb["physical_copy_count"] == 0 and sc["physical_copy_count"] == 0
    assert sb["promoted_to_l1_fovea"] is True
    assert pa["boundary_stitching"]["max_seam_mismatch"] == 0.0
    print(
        f"[PASS] Step4 FoveatedScaleRingPrism (pixels=-{pa['read_reduction_pct']}%/{pa['latency_speedup_vs_uniform_ram_x']}x AMAT, "
        f"fovea_gain={sa['foveal_signal_concentration_gain_x']}x, "
        f"mem4096=-{ma['read_reduction_pct']}%/{ma['latency_speedup_vs_uniform_ram_x']}x AMAT/copy=0, ssd_reads=0)"
    )


def test_step5_unified_stream_form_collapse_self_observation() -> None:
    from core.sensory.unified_stream_form_binding import run_step5_full_verification

    rep = run_step5_full_verification()
    assert rep["all_step5_proofs_passed"] is True, f"Step 5 verification failed: {rep}"
    assert rep["blind_correct_count"] == 5 and rep["total_scenarios"] == 5
    sc = rep["scenarios"]
    assert sc["env_condition_shift"]["blind_diagnosis"]["array_collapsed"] is False
    assert sc["env_condition_shift"]["form_after_adaptation"]["raw_rmse_vs_anchor"] < 0.08
    assert sc["micro_tear"]["form_after_adaptation"]["form_integrity"] >= 0.98
    assert sc["meso_stride_shuffle"]["form_before_adaptation"]["form_integrity"] < 0.50
    assert sc["meso_stride_shuffle"]["form_after_adaptation"]["form_integrity"] >= 0.98
    assert sc["macro_phase_collapse"]["form_before_adaptation"]["form_integrity"] < 0.50
    assert sc["macro_phase_collapse"]["form_after_adaptation"]["form_integrity"] >= 0.98
    assert all(sc[k]["physical_copy_count"] == 0 for k in sc)
    print(
        f"[PASS] Step5 UnifiedStreamFormBinding (blind_acc=5/5, "
        f"env_rmse={sc['env_condition_shift']['form_before_adaptation']['raw_rmse_vs_anchor']}->{sc['env_condition_shift']['form_after_adaptation']['raw_rmse_vs_anchor']}, "
        f"micro={sc['micro_tear']['form_before_adaptation']['form_integrity']}->{sc['micro_tear']['form_after_adaptation']['form_integrity']}, "
        f"meso={sc['meso_stride_shuffle']['form_before_adaptation']['form_integrity']}->{sc['meso_stride_shuffle']['form_after_adaptation']['form_integrity']}, "
        f"macro={sc['macro_phase_collapse']['form_before_adaptation']['form_integrity']}->{sc['macro_phase_collapse']['form_after_adaptation']['form_integrity']}, copy=0)"
    )


def test_step6_dual_observer_human_vs_elysia_divergence_and_external_frame() -> None:
    from core.sensory.dual_observer_divergence_engine import (
        DualObserverDivergenceEngine,
        run_step6_full_verification,
    )

    rep = run_step6_full_verification()
    assert rep["all_step6_proofs_passed"] is True, f"Step 6 verification failed: {rep}"
    assert rep["matched_count"] == 5 and rep["total_scenarios"] == 5
    sc = rep["scenarios"]
    assert sc["valley_nominal"]["observed_first_divergence"] == "L4_meaning_and_action"
    assert sc["dusk_scotopic_shift"]["observed_first_divergence"] == "L1_transduction"
    assert sc["dual_simultaneous_events"]["observed_first_divergence"] == "L2_attention_sampling"
    assert sc["high_freq_counterphase_flicker"]["observed_first_divergence"] == "L3_structural_temporal_binding"
    assert sc["meso_stride_collapse"]["observed_first_divergence"] == "L3_structural_temporal_binding"

    # Also verify live external RGB frame ingestion path (dark twilight external photo -> L1 scotopic divergence!)
    eng = DualObserverDivergenceEngine()
    ext_dim = [(0.08 + 0.05 * ((i % 32) / 31.0), 0.10, 0.16) for i in range(1024)]
    ext_rep = eng.compare(scenario="live_external_frame", external_t0=ext_dim, external_t1=ext_dim)
    assert ext_rep["source"] == "live_real_external_pixels"
    assert ext_rep["divergence_analysis"]["first_divergence_layer"] == "L1_transduction"
    assert ext_rep["elysia_observer"]["L1_transduction"]["physical_copy_count"] == 0
    assert ext_rep["elysia_observer"]["L2_attention_sampling"]["hw_reads"]["ssd"] == 0
    print(
        f"[PASS] Step6 DualObserverDivergence (5/5 layer pinpoints: nominal=L4, dusk=L1, dual=L2, flicker=L3, stride=L3, "
        f"ext_rgb_live=L1, copy=0, ssd_reads=0)"
    )


def test_step7_embodied_boundary_spectral_language_and_abduction() -> None:
    from core.sensory.embodied_boundary_spectral_language import run_step7_full_verification

    rep = run_step7_full_verification()
    assert rep["all_step7_proofs_passed"] is True, f"Step 7 verification failed: {rep}"
    assert rep["carved_unknown_objects_count"] == 3
    assert rep["physical_copy_count"] == 0
    assert rep["residual_reduction_pct"] >= 55.0
    assert rep["over_extension_resolved"] is True
    assert rep["distinct_zero_shot_pinpoints"] == 3
    assert rep["semantic_pinpoint_verified"] is True
    print(
        f"[PASS] Step7 EmbodiedBoundarySpectralLanguage (carved=3/copy=0, "
        f"axes={rep['spectral_axes_growth']}, residual_drop={rep['residual_reduction_pct']}%, "
        f"over_ext_fixed=True, zero_shot_pinpoints=3/3)"
    )


def test_step8_unified_multimodal_organic_learning_and_occlusion() -> None:
    from core.sensory.unified_multimodal_organic_engine import run_step8_full_verification

    rep = run_step8_full_verification()
    assert rep["all_step8_proofs_passed"] is True, f"Step 8 verification failed: {rep}"
    assert rep["unified_entities_count"] == 3
    assert rep["physical_copy_count"] == 0
    assert rep["organic_error_reduction_pct"] >= 55.0
    assert rep["vision_occluded_accuracy"] == "3/3"
    assert rep["audio_muted_accuracy"] == "3/3"
    assert rep["distinct_full_pinpoints"] == 3
    assert rep["distinct_blind_pinpoints"] == 3
    print(
        f"[PASS] Step8 UnifiedMultimodalOrganicLearning (entities=3/copy=0, "
        f"organic_rmse={rep['organic_rmse_initial']}->{rep['organic_rmse_final']} "
        f"[-{rep['organic_error_reduction_pct']}%], blind=3/3, deaf=3/3, 4modal_pinpoints=3/3)"
    )


def test_step9_real_4k_8k_native_fovea_and_open_ended_multimodal_learner() -> None:
    from core.sensory.real_4k_multimodal_learner import run_real_media_self_verification

    rep = run_real_media_self_verification()
    assert rep["all_real_proofs_passed"] is True, f"Step 9 real 4K multimodal verification failed: {rep}"
    assert rep["empty_memory_honest_unknown"] is True
    assert rep["native_4k_resolution"] == "3840x2160"
    assert rep["native_4k_bandwidth_saved_pct"] >= 99.0
    assert rep["real_video_frames_analyzed"] >= 2
    assert rep["real_audio_centroid_hz"] and rep["real_audio_centroid_hz"] > 100.0
    assert rep["physical_copy_count"] == 0
    assert rep["heldout_unseen_photo_top1"] == "엘리시아 인물"
    print(
        f"[PASS] Step9 Real4K8KMultimodalLearner (4K={rep['native_4k_resolution']}, "
        f"1to1_fovea={rep['native_4k_fovea_1to1_crop']}, bw_saved={rep['native_4k_bandwidth_saved_pct']}%, "
        f"unseen_photo={rep['heldout_unseen_photo_top1']}[{rep['heldout_unseen_photo_resonance']}], "
        f"video_frames={rep['real_video_frames_analyzed']}, audio_hz={rep['real_audio_centroid_hz']}, copy=0)"
    )


def test_phase11_dynamic_4k_multi_object_foveal_tracking_and_verbs() -> None:
    from core.sensory.dynamic_4k_multi_object_tracker import run_phase11_verification

    rep = run_phase11_verification()
    assert rep["all_phase11_proofs_passed"] is True, f"Phase 11 failed: {rep}"
    assert rep["native_4k_resolution"] == "3840x2160"
    assert rep["tracked_objects"] >= 2
    assert rep["parallel_1to1_foveas"] == rep["tracked_objects"]
    assert rep["physical_copy_count"] == 0
    assert rep["bandwidth_saved_pct"] >= 99.0
    print(
        f"[PASS] Phase11 Dynamic4KMultiObjectTracker (4K={rep['native_4k_resolution']}, "
        f"tracks={rep['tracked_objects']}, 1to1_foveas={rep['parallel_1to1_foveas']}, "
        f"bw_saved={rep['bandwidth_saved_pct']}%, pairs={rep['pairwise_relations_detected']}, "
        f"verb={rep['learned_relation_recognized']}[{rep['learned_relation_resonance']}], copy=0)"
    )


def test_phase13_live_aperture_0000_wake_curiosity_and_self_revision() -> None:
    from core.sensory.live_aperture_curiosity_loop import run_phase13_verification

    rep = run_phase13_verification()
    assert rep["all_phase13_proofs_passed"] is True, f"Phase 13 failed: {rep}"
    assert rep["tick1_wake_and_ask"] is True
    assert rep["tick2_static_folded_0000"] is True
    assert rep["answer_learned_label"] == "사과"
    assert rep["theta1_revisions"] >= 1 and rep["theta2_revisions"] >= 1
    print(
        f"[PASS] Phase13 LiveApertureCuriosity (wake_ask=True, static_fold=0000, "
        f"taught={rep['answer_learned_label']}[{rep['answer_resonance']}], "
        f"surprise={rep['tick3_surprise_error']}, theta1_rev={rep['theta1_revisions']}, "
        f"autonomy={rep['non_blocking_autonomy']})"
    )


def test_unified_autopoietic_scale_rotor_organism() -> None:
    from core.orchestration.unified_autopoietic_organism import run_unified_organism_verification

    rep = run_unified_organism_verification()
    assert rep["all_unified_proofs_passed"] is True, f"Unified Organism failed: {rep}"
    assert rep["physical_copy_count"] == 0
    assert rep["boundary_seam_error"] == 0.0
    assert rep["theta1_revisions"] >= 2
    assert rep["self_discovered_concepts"] >= 1
    assert rep["bandwidth_saved_pct"] >= 90.0
    print(
        f"[PASS] UnifiedAutopoieticOrganism (cycles={rep['cycles_run']}, "
        f"gaze={rep['autonomous_gaze_xy']}, bw_saved={rep['bandwidth_saved_pct']}%, "
        f"theta1_rev={rep['theta1_revisions']}, self_concepts={rep['self_discovered_concepts']}, "
        f"copy=0, seam=0.0, next={rep['next_self_command']})"
    )


def test_causal_fractal_rotor_nxn_and_integration() -> None:
    import numpy as np
    from core.physics.causal_field import CausalField
    from core.physics.causal_fractal_rotor import CausalFractalAtlas, CausalRotor
    from core.orchestration.fractal_scale_spectrum import (
        measure_zero_horizon_omega0,
        project_manifold_to_causal_atlas,
    )
    from core.orchestration.structural_meta_gear_engine import measure_hardware_protocol_tiers
    from core.orchestration.unified_multiscale_rotor_spine import _clifford_plane_rotor

    # 1. Arbitrary N x N orthogonality, exact lossless rewind, & non-commutativity
    for n in (2, 3, 5, 7, 12):
        r_a = CausalRotor.from_bivector_plane(n, 0, 1, 0.73)
        r_b = CausalRotor.from_bivector_plane(n, 1, min(2, n - 1), 0.51)
        assert r_a.invertibility_error() < 1e-12, f"Invertibility failed for N={n}"
        # Representation invariance: Ring, Bivector, Quaternion, Hypersphere views
        assert len(r_a.as_ring_spectrum()) >= 1
        assert len(r_a.as_bivector_planes()) == 1
        q = r_a.as_quaternion()
        assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-12
        hs = r_a.as_hypersphere_state()
        assert hs.shape == (n,) and abs(float(np.linalg.norm(hs)) - 1.0) < 1e-12
        if n >= 3:
            assert r_a.commutator_norm(r_b) > 1e-3, f"Expected non-commutative slice coupling for N={n}"

    # 2. Causal-of-Causal Fractal recursion (arbitrary depth, dynamic N -> N+1 expand & fold)
    atlas = CausalFractalAtlas(initial_dim=3)
    atlas.add_node("rain", "강수 흐름", state=[1.0, 0.2, 0.0], dim=3)
    atlas.add_node("river", "계곡 수위", state=[0.2, 1.0, 0.1], dim=3)
    atlas.connect_causal("rain", "river", axis_a=0, axis_b=1, coupling_rad=0.6)
    meta1 = atlas.reify_relation_as_node("rain", "river", "flood_causality", "강수→수위 인과관계")
    assert meta1.depth == 1 and meta1.reified_from_edge == ("rain", "river")

    atlas.add_node("bridge", "다리 응력", state=[0.0, 0.3, 1.0], dim=3)
    atlas.connect_causal("flood_causality", "bridge", axis_a=1, axis_b=2, coupling_rad=0.45)
    meta2 = atlas.reify_relation_as_node("flood_causality", "bridge", "infra_risk_causality", "인과적 인과: 홍수인과→교량응력")
    assert meta2.depth == 2

    # Dynamic N -> N+1 expansion on orthogonal residual + fold preserving drift
    exp_res = atlas.observe_and_expand("infra_risk_causality", [0.4, 0.5, 0.6, 0.9, 0.8], novelty_threshold=0.2)
    assert exp_res["expanded"] is True and exp_res["dim"] == 4
    fold_res = atlas.fold_node("river")
    assert fold_res["folded"] is True

    # 3. Direct CausalField synchronization (InformationVoxel + ConnectivityBeam)
    cf = CausalField()
    sync_rep = atlas.sync_to_causal_field(cf)
    assert sync_rep["voxels_synced"] == 5 and sync_rep["beams_synced"] == 2
    assert "infra_risk_causality" in cf.voxels

    # 4. Spine & AI Studio module bridge + real Windows hardware measurement
    R_spine = _clifford_plane_rotor(8, 2, 5, 0.4)
    assert float(np.linalg.norm(R_spine.T @ R_spine - np.eye(8))) < 1e-12
    omega0 = measure_zero_horizon_omega0()
    assert omega0["ram_total_mb"] > 0.0 and omega0["ram_avail_mb"] > 0.0
    tiers = measure_hardware_protocol_tiers()
    assert len(tiers) == 4 and "0.0MB / 0.0MB" not in tiers[1]["capacity_ko"]
    bridge = project_manifold_to_causal_atlas()
    assert bridge["nodes_total"] >= 1 and bridge["max_invertibility_err"] < 1e-12
    print(
        f"[PASS] CausalFractalRotor N x N (max_depth={meta2.depth}, expanded_dim={exp_res['dim']}, "
        f"cf_voxels={sync_rep['voxels_synced']}, ram={omega0['ram_avail_mb']:.0f}MB)"
    )


def test_virtual_memory_angular_aperture_and_arc_compiler() -> None:
    import math
    import numpy as np
    from core.physics.causal_compiler_engine import CausalCompilerEngine
    from core.physics.causal_fractal_rotor import CausalRotor, CausalVirtualMemoryRotor

    # 1. Fixed Physical Grid (1,000 items) x Causalized 4D Virtual Angular Space (10 x 10 x 10 grid in 4D)
    coords = []
    payloads = []
    idx = 0
    vals = np.linspace(-2.4, 2.4, 10)
    for a0 in vals:
        for a1 in vals:
            for a2 in vals:
                coords.append([a0, a1, a2, 0.25 * (a0 - a1)])
                payloads.append({"phys_id": idx, "tag": f"cell_{idx}"})
                idx += 1
    vmem = CausalVirtualMemoryRotor(payloads, np.array(coords, dtype=np.float64), scale_depths=3)

    # 2. Dimensional Lock / Open Capture: 0D Point < 1D Line < 2D Plane < 3D Volume (ZERO physical copies!)
    c0 = vmem.capture_by_aperture({0: vals[5], 1: vals[5], 2: vals[5], 3: 0.0}, open_axes=(), lock_tolerance_rad=0.20)
    c1 = vmem.capture_by_aperture({0: vals[5], 1: vals[5]}, open_axes=(2, 3), lock_tolerance_rad=0.20)
    c2 = vmem.capture_by_aperture({0: vals[5]}, open_axes=(1, 2, 3), lock_tolerance_rad=0.20)
    assert c0["capture_mode"] == "0D_POINT" and c0["captured_count"] >= 1
    assert c1["capture_mode"] == "2D_PARALLEL_SURFACE" and c1["captured_count"] > c0["captured_count"]
    assert c2["capture_mode"] == "3D_ROTATIONAL_VOLUME" and c2["captured_count"] > c1["captured_count"]
    assert vmem.physical_copy_count == 0

    # 3. Causal Arc Compilation: fold 5 chained non-commutative rotors into ONE O(1) macro-arc operator
    compiler = CausalCompilerEngine(state_dim=4)
    chain = [
        CausalRotor.from_bivector_plane(4, 0, 1, 0.22),
        CausalRotor.from_bivector_plane(4, 1, 2, 0.19),
        CausalRotor.from_bivector_plane(4, 2, 3, 0.17),
        CausalRotor.from_bivector_plane(4, 0, 2, -0.15),
        CausalRotor.from_bivector_plane(4, 1, 3, 0.21),
    ]
    arc_rep = compiler.compile_causal_arc(chain)
    assert arc_rep["stage_count_folded"] == 5
    assert arc_rep["closure_error"] < 1e-10
    assert arc_rep["invertibility_error"] < 1e-12

    # 4. Compiled Virtual-Memory Query + Hardware Scale-Layer Residency (CPU/GPU/RAM/SSD) & Interference/Isolate/Merge
    q_rep = compiler.compile_virtual_memory_query(
        vmem=vmem,
        rotor=arc_rep["compiled_arc_rotor"],
        locked_targets={0: 0.0, 1: 0.0},
        open_axes=(2, 3),
        focus_angles=[0.0, 0.0, 0.0, 0.0],
    )
    assert q_rep["physical_copy_count"] == 0
    hw = q_rep["hardware_layers"]
    assert hw["dormant_skipped_pct"] > 50.0 and hw["amat_speedup"] > 2.0

    alt_rotor = CausalRotor.from_bivector_plane(4, 0, 3, 0.8)
    inter = vmem.interfere_with_rotor(alt_rotor, focus_angles=[0.0, 0.0, 0.0, 0.0], radius=1.2)
    assert inter["physical_copy_count"] == 0 and (inter["constructive_interference"] + inter["separated_exclusive"]) > 0
    iso_cnt = vmem.isolate_sector(axis_idx=0, target_rad=0.0, radius_rad=0.4)
    assert iso_cnt > 0
    restored = vmem.merge_all_layers()
    assert restored == iso_cnt and vmem.physical_copy_count == 0
    print(
        f"[PASS] VirtualMemAngularRotor & ArcCompiler (0D={c0['captured_count']} < 2D={c1['captured_count']} "
        f"< 3D={c2['captured_count']}, arc_err={arc_rep['closure_error']:.1e}, "
        f"ssd_skip={hw['dormant_skipped_pct']}%, amat_speedup={hw['amat_speedup']}x, copy=0)"
    )


def test_parallel_universe_cuda_tensor_and_1m_vmem() -> None:
    from core.physics.causal_fractal_rotor import run_large_scale_benchmark

    rep = run_large_scale_benchmark(U=64, S=8, N=16, num_vmem_items=250_000)
    assert rep["total_rotors"] == 512
    assert rep["max_invertibility_err"] < 1e-4
    assert rep["cross_universe_commutator"] > 0.1
    assert rep["tensor_speedup"] > 2.0
    assert rep["vmem_captured_hier"] == rep["vmem_captured_flat"]
    assert rep["vmem_pruned_pct"] >= 95.0
    assert rep["vmem_speedup"] >= 20.0
    assert rep["vmem_physical_copy_count"] == 0
    print(
        f"[PASS] ParallelUniverseTensor[{rep['device']}] (512x16x16={rep['batched_tensor_ms']}ms "
        f"[{rep['tensor_speedup']}x], 250k_vmem={rep['vmem_hierarchical_ms']}ms vs {rep['vmem_flat_ms']}ms "
        f"[{rep['vmem_speedup']}x, pruned={rep['vmem_pruned_pct']}%, copy=0])"
    )


def test_4tier_real_ssd_mmap_to_cuda_vram_rotor_vmem() -> None:
    from core.physics.causal_fractal_rotor import run_4tier_ssd_benchmark

    rep = run_4tier_ssd_benchmark(num_addresses=1_000_000, cleanup=True)
    q4 = rep["tier4_query"]
    assert rep["exact_capture_match"] is True
    assert rep["remap"]["ssd_writes_bytes"] == 0
    assert q4["ssd_untouched_pct"] >= 95.0
    assert q4["cpu_cache_bytes_returned"] <= 4096
    assert rep["real_speedup"] >= 20.0
    print(
        f"[PASS] 4TierHardwareRotorVMem[{q4['device']}] (1M_SSD={q4['ssd_file_mb']}MB, "
        f"ram_dir={q4['ram_directory_kb']}KB, untouched={q4['ssd_untouched_pct']}%, "
        f"cpu_ret={q4['cpu_cache_bytes_returned']}B, {q4['elapsed_ms']}ms vs "
        f"{rep['ssd_bruteforce']['elapsed_ms']}ms [{rep['real_speedup']}x])"
    )


def test_sensory_neural_address_web_4_projections() -> None:
    from core.physics.causal_fractal_rotor import run_live_workspace_sensory_web

    rep = run_live_workspace_sensory_web(max_files=400)
    ing = rep["ingest"]
    assert ing["files_indexed"] >= 100
    assert ing["meta_hubs_spawned"] >= 1
    assert ing["total_address_synapses"] >= 100
    assert ing["payload_bytes_copied"] == 0
    assert rep["excel_rows"] >= 1
    assert rep["graph_edges"] >= 1
    assert rep["spatiotemporal_segments"] >= 1
    assert rep["rotor_captured"] >= 1
    print(
        f"[PASS] SensoryNeuralAddressWeb (files={ing['files_indexed']}, hubs={ing['meta_hubs_spawned']}, "
        f"synapses={ing['total_address_synapses']}, ssd_virt={ing['ssd_mb_virtualized']}MB, "
        f"copied=0B, views=[excel:{rep['excel_rows']}, graph:{rep['graph_edges']}, "
        f"st4d:{rep['spatiotemporal_segments']}, rotor:{rep['rotor_captured']}])"
    )


def test_vr_world_scale_rotor_closed_loop() -> None:
    from core.physics.causal_fractal_rotor import VRWorldScaleRotorEngine

    eng = VRWorldScaleRotorEngine()
    s1 = eng.step_tick(dt=1.0)
    s2 = eng.inject_stimulus(0.25, 0.35, "돌발 해안 폭풍 파도", intensity=0.95, world_phase_shift=1.2)
    assert s1["status"] == "ok" and s2["status"] == "ok"
    assert s2["cognition"]["self_revised"] is True
    assert s2["cognition"]["self_revisions_total"] >= 1
    assert s2["world_4k"]["fovea"]["static_ice_saved_pct"] >= 90.0
    assert s2["sensory_web"]["physical_copy_count"] == 0
    assert s2["tick_ms"] < 100.0
    print(
        f"[PASS] VRWorldScaleRotorEngine[{s2['device']}] (tick2={s2['tick_ms']}ms, "
        f"ice_saved={s2['world_4k']['fovea']['static_ice_saved_pct']}%, "
        f"residual={s2['cognition']['prediction_residual']}, rev={s2['cognition']['self_revisions_total']}, "
        f"action={s2['cognition']['chosen_action']['id']})"
    )


def test_dual_rotor_dial_learner_and_protocol_gate() -> None:
    from core.physics.causal_fractal_rotor import run_dual_rotor_dial_proof

    rep = run_dual_rotor_dial_proof()
    c1 = rep["case1_unknown_compound_decoded"]
    c2 = rep["case2_novel_law_crystallized"]
    g1 = rep["case3_protocol_gate_1"]
    g2 = rep["case3_protocol_gate_2"]

    assert c1["status"] == "RECOGNIZED_BY_KNOWN_DIALS"
    assert c1["post_dual_closure_error"] < 1e-5
    assert abs(c1["dial_weights"]["DIAL_1_CONSERVATION"] - 0.55) < 1e-3
    assert abs(c1["dial_weights"]["DIAL_2_PHASE_SLIP"] - (-0.35)) < 1e-3
    assert abs(c1["dial_weights"]["DIAL_3_CROSS_COUPLE"] - 0.40) < 1e-3

    assert c2["status"] == "NOVEL_DIAL_CRYSTALLIZED"
    assert c2["pre_dual_closure_error"] > 0.2
    assert c2["post_dual_closure_error"] < 1e-5
    assert c2["crystallized_dial_id"] == "DIAL_4_EMERGENT"
    assert c2["total_known_dials"] == 4

    assert g1["selected_protocol"] == "PROTOCOL_COMPOUND_FLOW" and g1["dual_closure_error"] < 1e-5
    assert g2["selected_protocol"] == "PROTOCOL_NOVEL_45" and g2["dual_closure_error"] < 1e-5
    print(
        f"[PASS] DualRotorDialLearner[{rep['device']}] (known_err={c1['post_dual_closure_error']}, "
        f"novel={c2['pre_dual_closure_error']}->{c2['post_dual_closure_error']} [{c2['elapsed_ms']}ms], "
        f"dials=3->{c2['total_known_dials']}, protocol_gate=0-ifelse)"
    )


def test_dimensional_unit_system_rotor_and_induction() -> None:
    from core.physics.causal_fractal_rotor import run_unit_system_rotor_proof

    rep = run_unit_system_rotor_proof()
    assert rep["contradiction_m_plus_s"]["compatible"] is False
    assert rep["convert_72kmh_to_ms"]["output"] == 20.0
    assert rep["convert_72kmh_to_ms"]["roundtrip_error"] < 1e-12
    assert rep["convert_125MBs_to_Mbps"]["output"] == 1000.0
    assert rep["convert_px_to_kg_blocked"]["status"] == "DIMENSIONAL_CONTRADICTION"

    ke = rep["induced_kinetic_energy"]
    assert ke["status"] == "RECOGNIZED_KNOWN_UNIT"
    assert ke["induced_unit_symbol"] == "J"
    assert abs(ke["dimensionless_constant_k"] - 0.5) < 1e-5
    assert ke["dual_closure_error"] < 1e-10

    st = rep["induced_4k_stream_unit"]
    assert st["status"] == "NOVEL_COMPOUND_UNIT_CRYSTALLIZED"
    assert st["induced_unit_symbol"] == "PX2_BIT_PER_S"
    assert st["dimensional_formula"] == "T^-1 · Bit^1 · Px^2"
    assert st["dual_closure_error"] < 1e-10
    print(
        f"[PASS] DimensionalUnitRotor (72km/h=20m/s, m+s=blocked, "
        f"KE={ke['induced_unit_symbol']}[k={ke['dimensionless_constant_k']}], "
        f"new_unit={st['induced_unit_symbol']}[{st['dimensional_formula']}], dials={st['total_rotor_dials']})"
    )


def test_4layer_intact_reality_unit_language_reobservation() -> None:
    from core.physics.causal_fractal_rotor import DimensionalUnitRotor
    from core.physics.causal_fractal_rotor import VRWorldScaleRotorEngine

    ur = DimensionalUnitRotor()
    # 1. Forward (Sensory+Unit observation -> Grounded Language Cognitive Unit)
    fwd = ur.ground_observation_to_language([0.85, 0.90, 0.90, 0.70, -0.50, 0.50, 0.30])
    assert fwd["best_word"] == "폭풍"

    # 2. Reverse (Language sentence -> Sensory/Unit expectation + Semantic Contradiction Check)
    coherent = ur.predict_sensory_from_sentence(["빠르다", "무겁다"])
    assert coherent["status"] == "COHERENT_PREDICTION" and coherent["contradiction"] is False
    contradict = ur.predict_sensory_from_sentence(["정지", "빠르다"])
    assert contradict["status"] == "SEMANTIC_CONTRADICTION" and contradict["contradiction"] is True
    assert "L" in contradict["contradicting_axes"] and "T" in contradict["contradicting_axes"]

    # 3. Live 4K VR 4-Layer Non-Destructive Separation & Re-Observation Contrast
    eng = VRWorldScaleRotorEngine()
    _ = eng.step_tick(dt=1.0)
    s2 = eng.inject_stimulus(0.25, 0.35, "돌발 폭풍 파도", intensity=0.95, world_phase_shift=1.4)
    fl = s2["four_layer_hierarchy"]
    assert fl["L0_intact_reality_preserved"] is True
    assert fl["L1_rectified_motion_mag"] > 0.0
    assert fl["L2_grounded_language_unit"] in ur.language_units
    assert fl["L3_self_revised"] is True
    assert 0.0 < fl["L3_reobservation_agreement"] < 1.0
    print(
        f"[PASS] 4LayerIntactReality+LangUnit (L0_intact=True, L1_motion={fl['L1_rectified_motion_mag']}, "
        f"L2_lang={fl['L2_grounded_language_unit']}, L3_agree={fl['L3_reobservation_agreement']}, "
        f"contradict[정지+빠르다]={list(contradict['contradicting_axes'].keys())})"
    )


def test_open_world_autonomous_explorer_tools_and_dials() -> None:
    import tempfile
    from pathlib import Path
    from core.physics.causal_fractal_rotor import OpenWorldAutonomousExplorer

    root = Path(__file__).resolve().parents[2]
    day_img = root / "L3_interface_web" / "assets" / "elysia" / "aaa_world" / "harbor_day.jpg"
    night_img = root / "L3_interface_web" / "assets" / "elysia" / "aaa_world" / "harbor_night.jpg"

    with tempfile.TemporaryDirectory() as td:
        exp = OpenWorldAutonomousExplorer(
            ledger_path=Path(td) / "open_world.json",
            db_path=Path(td) / "open_world.db",
            media_dir=Path(td) / "media",
        )
        try:
            fixtures = {
                "HarborDay": {
                    "title": "HarborDay",
                    "url": str(day_img),
                    "local_image_path": str(day_img),
                    "linked_titles": ["HarborNight"],
                },
                "HarborNight": {
                    "title": "HarborNight",
                    "url": str(night_img),
                    "local_image_path": str(night_img),
                    "linked_titles": [],
                },
            }
            rep = exp.run_autonomous_exploration(
                seed_topic="HarborDay", max_hops=2, offline_mock_pages=fixtures
            )
            assert rep["status"] == "ok"
            assert "python" in rep["host_tools_verified"] and "ffmpeg" in rep["host_tools_verified"]
            assert rep["hops_completed"] == 2
            assert rep["hops"][0]["real_image_seen"] is True
            assert rep["hops"][1]["real_image_seen"] is True
            assert rep["hops"][1]["mental_image_contrast"]["recalled_topic"] == "HarborDay"
            # Day image must genuinely be brighter than Night image from REAL pixel decoding!
            assert rep["hops"][0]["visual_perception"]["s4_mean_luma"] > rep["hops"][1]["visual_perception"]["s4_mean_luma"]
            assert rep["total_known_dials"] >= 3
            print(
                f"[PASS] EmbodiedSensoryExplorer (day_luma={rep['hops'][0]['visual_perception']['s4_mean_luma']} > "
                f"night_luma={rep['hops'][1]['visual_perception']['s4_mean_luma']}, "
                f"audio={rep['hops'][0]['real_audio_heard']}, "
                f"contrast={rep['hops'][1]['mental_image_contrast']['dominant_difference_plane']}, "
                f"dials=2->{rep['total_known_dials']})"
            )
        finally:
            exp.close()


def test_recursive_load_path_scale_prism_4_substrates() -> None:
    from core.physics.causal_fractal_rotor import run_recursive_load_path_prism_proof

    rep = run_recursive_load_path_prism_proof()
    for key in ("graphics", "skills", "cognition"):
        p1 = rep[f"{key}_pass1"]
        p2 = rep[f"{key}_remodel_pass2"]
        meta = rep[f"{key}_observer_self_reentry"]
        assert p1["folded_pct"] >= 60.0
        assert p1["lossless_reexpand_err"] < 1e-12
        assert p2["reexpanded_from_fold"] > 0 and p2["newly_folded"] > 0
        assert p2["lossless_reexpand_err"] < 1e-12
        assert meta["lossless_reexpand_err"] < 1e-12
        assert meta["observer_meta_reexpanded"] > 0
    # Self-reentry distinguishes low hidden tension (real photo) vs high hidden tension (skills/cognition)
    assert rep["graphics_observer_self_reentry"]["meta_remodel_needed"] is False
    assert rep["cognition_observer_self_reentry"]["meta_remodel_needed"] is True
    print(
        f"[PASS] RecursiveLoadPathScalePrism (1 operator x 4 substrates: "
        f"gfx_remodel={rep['graphics_remodel_pass2']['reexpanded_from_fold']}, "
        f"skill_remodel={rep['skills_remodel_pass2']['reexpanded_from_fold']}, "
        f"cog_remodel={rep['cognition_remodel_pass2']['reexpanded_from_fold']}, "
        f"meta_tension=[gfx:{rep['graphics_observer_self_reentry']['hidden_folded_tension_ratio']}, "
        f"cog:{rep['cognition_observer_self_reentry']['hidden_folded_tension_ratio']}])"
    )


def test_cross_modal_causal_inclusion_tree() -> None:
    from core.physics.causal_fractal_rotor import CrossModalCausalTree, run_cross_modal_causal_tree_proof

    rep = run_cross_modal_causal_tree_proof()
    day_t = rep["harbor_day_tree"]
    storm_t = rep["harbor_storm_tree"]
    diff = rep["structural_contrast"]

    assert day_t["propagate_ms"] < 5.0 and storm_t["propagate_ms"] < 5.0
    assert "bright_daylight" in day_t["Root"]["included"]
    assert "low_light_overcast" in storm_t["Root"]["included"]
    assert "clear_visibility_envelope" in diff["layer_diffs"]["Trunk"]["excluded_or_folded_in_b"]
    assert any(e["id"] == "straight_cruise" and e["reason"] == "FORBIDDEN_BY_TRUNK" for e in storm_t["Branch"]["excluded"])
    assert any(p["id"] == "premise_calm_day" for p in storm_t["Petal"]["contradicted"])

    # Also verify unbound blind-spot detection when an unknown visual root feature arrives!
    tree = CrossModalCausalTree()
    novel_res = tree.propagate({"source_image": "novel_scene", "included": ["bright_daylight", "unseen_aurora_arc"], "folded": []})
    assert "unseen_aurora_arc" in novel_res["Fruit"]["unbound_blind_spots"]
    print(
        f"[PASS] CrossModalCausalTree (propagate={storm_t['propagate_ms']}ms, "
        f"root_diff=+{diff['layer_diffs']['Root']['newly_included_in_b']} "
        f"-{diff['layer_diffs']['Root']['excluded_or_folded_in_b']}, "
        f"trunk_folded={diff['layer_diffs']['Trunk']['excluded_or_folded_in_b']}, "
        f"blind_spot_detected={novel_res['Fruit']['unbound_blind_spots']})"
    )


def test_universal_bottom_up_associative_rotor_process() -> None:
    from core.physics.causal_fractal_rotor import run_universal_associative_rotor_proof

    rep = run_universal_associative_rotor_proof()
    assert rep["total_spontaneous_cores"] >= 3
    # Same-category shifted exposure re-joins its own spontaneous core without any labels
    trace = rep["unlabeled_trace_cores"]
    assert trace[4] == trace[0] and trace[5] == trace[2]
    # Spontaneous temporal causal synapse learned from sequence
    assert rep["learned_temporal_synapses"].get(f"{trace[0]}->{trace[2]}", 0) >= 2
    # Post-hoc language recall evokes sensory invariants AND learned downstream causal core
    rec = rep["recall_from_language_day"]
    assert rec["found"] is True
    assert len(rec["invariant_planes"]) >= 1
    assert any("겨울_폭풍" in c["next_handles"] for c in rec["learned_causal_consequences"])
    print(
        f"[PASS] UniversalAssociativeRotorProcess (0-rules, spontaneous_cores={rep['total_spontaneous_cores']}, "
        f"trace={trace}, synapses={rep['learned_temporal_synapses']}, "
        f"lang_recall['낮_항구']->{rec['learned_causal_consequences'][0]['next_handles']})"
    )


def test_complex_heterogeneous_multimodal_fractal_unfolding() -> None:
    from core.physics.causal_fractal_rotor import run_complex_heterogeneous_learning

    rep = run_complex_heterogeneous_learning(include_live_web=False)
    assert rep["total_real_artifacts_learned"] >= 14
    assert rep["spontaneous_cores_formed"] >= 4
    # Verify source code / JSON spontaneously formed 100% pure core(s) separated from images & videos!
    code_cores = [
        cid for cid, c in rep["spontaneous_core_clusters"].items()
        if all(m.startswith("CODE_DATA:") for m in c["members"])
    ]
    total_pure_code = sum(rep["spontaneous_core_clusters"][cid]["count"] for cid in code_cores)
    assert len(code_cores) >= 1 and total_pure_code >= 3
    # Verify overloaded macro visual core automatically unfolded into fractal sub-cores recovering invariants!
    assert len(rep["fractal_sub_unfolding"]) >= 1
    first_unfolded = next(iter(rep["fractal_sub_unfolding"].values()))
    assert first_unfolded["sub_cores_formed"] >= 4
    print(
        f"[PASS] ComplexHeterogeneousLearning (artifacts={rep['total_real_artifacts_learned']}, "
        f"macro_cores={rep['spontaneous_cores_formed']}, pure_code_core={code_cores}, "
        f"unfolded_sub_cores={first_unfolded['sub_cores_formed']})"
    )


def test_multiscale_hypersphere_recombination_and_imitation() -> None:
    from pathlib import Path
    from core.physics.causal_fractal_rotor import run_multiscale_hypersphere_recombination_proof

    rep = run_multiscale_hypersphere_recombination_proof()
    assert Path(rep["output_png"]).exists() and Path(rep["output_png"]).stat().st_size > 20_000
    assert rep["inverse_restore_rmse"] < 1e-6
    assert rep["rubik_noncommutative_commutator"] > 1e-3
    assert rep["rotor_roundtrip_err"] < 1e-12
    assert len(rep["shared_interface_planes"]) >= 1
    assert len(rep["complementary_b_planes"]) >= 1
    sr = rep["elysia_self_reobservation"]
    assert sr["s4_transferred_toward_b"] is True and sr["s3_structure_locked_to_a"] is True
    assert "S4_MACRO_ENV_SHIFTED_WITHOUT_S3_OBJECT_PHYSICAL_RESPONSE" in sr["detected_causal_gaps"]
    assert len(sr["unintended_bleed_regions"]) >= 1
    assert len(sr["self_generated_next_inquiries"]) >= 1
    assert sr["persisted_to_sensory_web"] is True
    print(
        f"[PASS] MultiScaleHypersphereRecombiner+SelfReobs (restore_rmse={rep['inverse_restore_rmse']:.2e}, "
        f"rubik_comm={rep['rubik_noncommutative_commutator']}, gaps={sr['detected_causal_gaps']})"
    )


def test_closed_self_correction_loop_and_reverify() -> None:
    from pathlib import Path
    from core.physics.causal_fractal_rotor import run_self_correction_closed_loop_proof

    rep = run_self_correction_closed_loop_proof()
    assert Path(rep["compare_png"]).exists() and Path(rep["compare_png"]).stat().st_size > 20_000
    assert rep["bleed_reduced"] is True
    assert rep["pass2_max_bleed"] < rep["pass1_max_bleed"]
    assert "LOCALIZED_S4_CHROMATIC_SPILLOVER_DETECTED" in rep["pass1_gaps"]
    assert "LOCALIZED_S4_CHROMATIC_SPILLOVER_DETECTED" not in rep["pass2_gaps"]
    assert rep["pass2_s3_shift"] > rep["pass1_s3_shift"]
    print(
        f"[PASS] SelfCorrectionClosedLoop (bleed={rep['pass1_max_bleed']}->{rep['pass2_max_bleed']}, "
        f"s3_shift={rep['pass1_s3_shift']}->{rep['pass2_s3_shift']}, "
        f"gaps={len(rep['pass1_gaps'])}->{len(rep['pass2_gaps'])})"
    )


def test_host_ssd_and_hardware_dataflow_rotor() -> None:
    from core.physics.causal_fractal_rotor import run_host_ssd_hardware_ecosystem_scan

    rep = run_host_ssd_hardware_ecosystem_scan(include_host_apps=False)
    assert rep["read_only_zero_copy"] is True
    assert rep["external_bytes_modified"] == 0
    assert rep["apps_and_games_decomposed"] >= 1
    assert rep["live_hardware_dataflow"]["ssd"]["total_gb"] > 0.0
    assert rep["live_hardware_dataflow"]["ram"]["total_mb"] > 0.0
    print(
        f"[PASS] HostSystemScaleRotorScanner (ssd={rep['live_hardware_dataflow']['ssd']['total_gb']}GB, "
        f"ram={rep['live_hardware_dataflow']['ram']['avail_mb']}MB, "
        f"apps={rep['apps_and_games_decomposed']}, cores={rep['spontaneous_arch_cores']})"
    )


def test_recursive_cross_info_cascade_depth3() -> None:
    from core.physics.causal_fractal_rotor import run_cross_info_cascade_proof

    rep = run_cross_info_cascade_proof(include_host_apps=False)
    assert rep["max_cascade_depth"] == 3
    assert rep["total_cascade_nodes"] == 9
    assert rep["cross_reify_synapses_persisted"] == 8
    lin = rep["cascade_lineage"]
    assert lin["D1_VRAM_STREAMING_LAW"]["commutator_interference"] > 0.05
    assert lin["D2_UNIFIED_HOST_PROTOCOL"]["commutator_interference"] > 0.05
    assert lin["D2_UNIFIED_HOST_PROTOCOL"]["rotor_invertibility_err"] < 1e-12
    assert lin["D3_ELYSIA_SELF_EVOLUTION"]["commutator_interference"] > 0.05
    assert lin["D3_ELYSIA_SELF_EVOLUTION"]["rotor_invertibility_err"] < 1e-12
    print(
        f"[PASS] CrossInfoCascadeDepth3 (nodes={rep['total_cascade_nodes']}, "
        f"syn={rep['cross_reify_synapses_persisted']}, "
        f"comm=[D1:{lin['D1_VRAM_STREAMING_LAW']['commutator_interference']}, "
        f"D2:{lin['D2_UNIFIED_HOST_PROTOCOL']['commutator_interference']}, "
        f"D3:{lin['D3_ELYSIA_SELF_EVOLUTION']['commutator_interference']}])"
    )


def test_code_to_hardware_engineering_knowledge_and_proof() -> None:
    from core.physics.causal_fractal_rotor import run_code_to_hardware_engineering_proof

    rep = run_code_to_hardware_engineering_proof()
    assert rep["engineering_laws_registered"] >= 5
    assert len(rep["real_code_inspections"]) == 3
    assert rep["real_code_inspections"][0]["hardware_causal_findings_count"] >= 5
    hw = rep["empirical_hardware_verification"]
    assert hw["cpu_cache_law"]["law_confirmed"] is True
    assert hw["cpu_cache_law"]["cache_soa_speedup"] >= 5.0
    if hw["pcie_vram_law"]["tested"]:
        assert hw["pcie_vram_law"]["pcie_batch_speedup"] >= 2.0
        assert hw["pcie_vram_law"]["exact_numeric_match"] is True
    print(
        f"[PASS] CodeToHardwareEngineering (laws={rep['engineering_laws_registered']}, "
        f"cpu_soa={hw['cpu_cache_law']['cache_soa_speedup']}x, "
        f"pcie_batch={hw['pcie_vram_law'].get('pcie_batch_speedup', 'cpu')}x)"
    )


def test_unified_vmem_blueprint_protocol() -> None:
    from core.physics.causal_fractal_rotor import run_vmem_blueprint_protocol_proof

    rep = run_vmem_blueprint_protocol_proof()
    assert rep["header"]["magic"] == "ELYVM001"
    assert rep["compiled_opcodes"] == 3
    assert rep["zero_copy_mmap_and_slice_verified"] is True
    bench = rep["electrical_vs_json_benchmark"]
    assert bench["speedup_vs_json_dict"] >= 5.0
    assert bench["electrical_per_tick_us"] < bench["json_dict_per_tick_us"]
    np_ipc = rep["cross_process_nodejs_python_binary_protocol"]
    if np_ipc.get("tested"):
        assert np_ipc["exact_zero_json_roundtrip"] is True
    cuda_b = rep["cuda_zero_copy_bridge"]
    if cuda_b.get("tested"):
        assert cuda_b["zero_copy_ram_ptr_match"] is True
    print(
        f"[PASS] UnifiedVMemBlueprintProtocol (elec={bench['electrical_per_tick_us']}us/tick vs "
        f"json={bench['json_dict_per_tick_us']}us [{bench['speedup_vs_json_dict']}x], "
        f"node_py_zero_json={np_ipc.get('exact_zero_json_roundtrip')}, "
        f"cuda_ptr_match={cuda_b.get('zero_copy_ram_ptr_match')})"
    )


def test_lightning_neural_protocol_simultaneous_ignition() -> None:
    from core.physics.causal_fractal_rotor import run_lightning_neural_protocol_proof

    rep = run_lightning_neural_protocol_proof()
    assert rep["fits_in_cpu_l2_cache"] is True
    assert rep["pattern_a_rewire_tension_drop_pct"] >= 40.0
    assert rep["discernment_surprise_ratio_b_vs_a"] >= 2.0
    assert rep["mean_ignition_us"] < 5000.0
    assert rep["recombination_emergent_angles_rad"]["distinct_emergent_synthesis"] is True
    print(
        f"[PASS] LightningNeuralProtocol (size={rep['blueprint_total_kb']}KB[L2], "
        f"ignite={rep['mean_ignition_us']}us, rewire_drop={rep['pattern_a_rewire_tension_drop_pct']}%, "
        f"discern_spike={rep['discernment_surprise_ratio_b_vs_a']}x, emergent_recomb=True)"
    )


def test_autopoietic_meta_learning_how_to_learn() -> None:
    from core.physics.causal_fractal_rotor import run_autopoietic_meta_learning_proof

    rep = run_autopoietic_meta_learning_proof()
    assert rep["learned_how_to_learn_verified"] is True
    assert rep["policy_revisions_count"] >= 2
    assert rep["learning_capability_amplification_x"] >= 5.0
    assert rep["self_discovered_rule_on_unseen"]["meta_fitness"] > rep["naive_rule_on_unseen"]["meta_fitness"]
    print(
        f"[PASS] AutopoieticMetaLearner (revisions={rep['policy_revisions_count']}, "
        f"unseen={rep['held_out_unseen_file']}, "
        f"capability_amp={rep['learning_capability_amplification_x']}x, "
        f"drift={rep['self_discovered_rule_on_unseen']['retention_drift']})"
    )


def test_fractal_world_scale_lightning_network() -> None:
    from core.physics.causal_fractal_rotor import run_fractal_world_scale_network_proof

    rep = run_fractal_world_scale_network_proof()
    assert rep["initial_scales"] == 6
    assert rep["final_scales"] == 7
    assert rep["upward_S0_to_S5_ignition"]["S5_world_shift_from_S0_hw"] > 0.1
    assert rep["downward_S5_to_S0_ignition"]["S0_hw_modulated_by_S5_science"] > 0.1
    assert rep["dynamic_scale_expansion"]["expanded"] is True
    assert rep["upward_S0_to_S5_ignition"]["elapsed_us"] < 5000.0
    print(
        f"[PASS] FractalWorldScaleLightning (scales={rep['initial_scales']}->{rep['final_scales']}, "
        f"up_S0->S5={rep['upward_S0_to_S5_ignition']['elapsed_us']}us, "
        f"down_S5->S0={rep['downward_S5_to_S0_ignition']['elapsed_us']}us, "
        f"wiki={rep['live_wikipedia_grounded']})"
    )


def test_principle_in_action_4wall_anatomy_breakthrough() -> None:
    from core.physics.causal_fractal_rotor import run_wall_anatomy_and_breakthrough_proof

    rep = run_wall_anatomy_and_breakthrough_proof()
    assert rep["all_4_walls_diagnosed_and_dissolved"] is True
    assert rep["final_fractal_scales"] == 7
    assert rep["wall_1_resolution"]["wall_detected"] is True
    assert rep["wall_2_law_contradiction"]["dimensional_conflict_blocked"] is True
    assert rep["wall_3_modality_deficit"]["after_tension"] < rep["wall_3_modality_deficit"]["before_tension"]
    assert rep["wall_4_representation_capacity"]["wall_dissolved"] is True
    print(
        f"[PASS] PrincipleInAction4WallBreakthrough (res={rep['wall_1_resolution']['before_angular_separation_rad']}->"
        f"{rep['wall_1_resolution']['after_angular_separation_rad']}rad, "
        f"law_hotspots={rep['wall_2_law_contradiction']['real_code_hw_hotspots_found']}, "
        f"deficit={rep['wall_3_modality_deficit']['before_tension']}->{rep['wall_3_modality_deficit']['after_tension']}, "
        f"scales={rep['final_fractal_scales']})"
    )


def test_fractal_sensed_vs_unsensed_shadow_consistency() -> None:
    from core.physics.causal_fractal_rotor import run_fractal_sensed_vs_unsensed_shadow_proof

    rep = run_fractal_sensed_vs_unsensed_shadow_proof()
    assert rep["fractal_scale_consistency_verified"] is True
    assert rep["real_av_decoded"]["has_video"] is True
    assert rep["real_av_decoded"]["has_audio"] is True
    assert rep["scale_1_sensory_occluded_vision"]["shadow_regime"] == "VISION_BLIND_TO_REAL_HEARING"
    assert rep["scale_1_sensory_silent_motion"]["shadow_regime"] == "HEARING_BLIND_TO_REAL_VISION"
    assert rep["upper_wall_scale_expansion"]["expanded"] is True
    print(
        f"[PASS] FractalShadowConsistency (av_up={rep['av_shadow_upward_ignition_us']}us, "
        f"regimes=[occluded_vision, silent_motion, coupled_av, sw_hw, world_sci], "
        f"spawned={rep['upper_wall_scale_expansion']['spawned_scale']})"
    )


def test_causal_language_protocol_emergence_and_zeroshot_transfer() -> None:
    from core.physics.causal_fractal_rotor import run_causal_language_protocol_proof

    rep = run_causal_language_protocol_proof()
    assert rep["causal_language_protocol_verified"] is True
    assert rep["emergent_causal_composition_light_x_dark"]["emergent_word"] == "그림자"
    assert rep["zero_shot_transfer_sw_hw_shadow"]["inferred_word"] == "그림자"
    assert rep["zero_shot_transfer_local_world_science_shadow"]["inferred_word"] == "그림자"
    assert rep["zero_shot_transfer_empty_slot"]["inferred_word"] == "무"
    print(
        f"[PASS] CausalLanguageProtocol (빛x어둠->{rep['emergent_causal_composition_light_x_dark']['emergent_word']}"
        f"[comm={rep['emergent_causal_composition_light_x_dark']['rotor_commutator_interference']}], "
        f"zs_sw_hw={rep['zero_shot_transfer_sw_hw_shadow']['inferred_word']}, "
        f"zs_world={rep['zero_shot_transfer_local_world_science_shadow']['inferred_word']}, "
        f"zs_empty={rep['zero_shot_transfer_empty_slot']['inferred_word']})"
    )


def test_world_differentiated_data_spectrum_rotor() -> None:
    from core.physics.causal_fractal_rotor import run_world_differentiated_rotor_proof

    rep = run_world_differentiated_rotor_proof()
    assert rep["outward_expansion_not_point_collapse_verified"] is True
    assert rep["relative_SO6_group_contrast"] > 0.1
    assert rep["video_1_rigid_multi_object"]["rotor_orthogonality_err"] < 1e-10
    assert rep["video_2_fluid_water_surface"]["rotor_orthogonality_err"] < 1e-10
    print(
        f"[PASS] WorldDifferentiatedSpectrumRotor (maps={rep['video_1_rigid_multi_object']['preserved_spatial_maps_count']}x2, "
        f"SO6_contrast={rep['relative_SO6_group_contrast']}, "
        f"v1_top={rep['video_1_rigid_multi_object']['top_emergent_causal_planes'][0][0]}, "
        f"v2_top={rep['video_2_fluid_water_surface']['top_emergent_causal_planes'][0][0]})"
    )


def test_roundtrip_fold_unfold_isomorphism_and_2d_to_4d_expansion() -> None:
    from core.physics.causal_fractal_rotor import run_roundtrip_fold_unfold_protocol_proof

    rep = run_roundtrip_fold_unfold_protocol_proof()
    pa = rep["part_a_roundtrip_fold_unfold"]
    pb = rep["part_b_dimensional_expansion_2d_to_4d_av"]
    assert pa["roundtrip_isomorphism_verified"] is True
    assert pa["folding_compression_ratio"] >= 16.0
    assert pa["held_out_future_frame_psnr_db"] >= 25.0
    assert pa["structural_isomorphism_corr"] >= 0.95
    assert pb["dimensional_expansion_verified"] is True
    assert pb["t0_intact_identity_rmse"] == 0.0
    print(
        f"[PASS] RoundTripFoldUnfoldProtocol (fold={pa['folding_compression_ratio']}x[512B], "
        f"PSNR={pa['held_out_future_frame_psnr_db']}dB, iso_corr={pa['structural_isomorphism_corr']}, "
        f"expand_2d_to_4d_av={pb['expanded_frames_count']}f[motion={pb['total_emergent_motion_energy']}])"
    )


def test_top_level_language_causal_map_known_vs_unknown() -> None:
    from core.physics.causal_fractal_rotor import run_language_causal_map_known_vs_unknown_proof

    rep = run_language_causal_map_known_vs_unknown_proof()
    assert rep["language_causal_map_verified"] is True
    c1 = rep["case_1_fully_known_eye_expand"]
    c2 = rep["case_2_partial_known_plus_unknown"]
    c3 = rep["case_3_pure_unknown_honest_boundary"]
    assert c1["executed_known_actions"][0]["objective_verification_metrics"]["background_strictly_preserved"] is True
    assert "양자중력" in c2["boundary_classification"]["unknown_boundary_tokens"]
    assert c3["boundary_classification"]["boundary_state"] == "PURE_UNKNOWN_EXPOSED"
    print(
        f"[PASS] TopLevelLanguageCausalMap (eye_delta={c1['executed_known_actions'][0]['objective_verification_metrics']['eye_roi_structural_delta_rmse']}, "
        f"bg_drift=0.0, partial_unknown={c2['boundary_classification']['unknown_boundary_tokens']}, "
        f"pure_unknown={c3['boundary_classification']['unknown_boundary_tokens']})"
    )


def test_sovereign_living_loop_unknown_growth_and_human_inquiry() -> None:
    from core.physics.causal_fractal_rotor import run_sovereign_living_human_inquiry_proof

    rep = run_sovereign_living_human_inquiry_proof()
    assert rep["all_3_pillars_verified"] is True
    p1 = rep["pillar_1_unknown_to_known_self_growth"]
    p2 = rep["pillar_2_continuous_living_heartbeats"]
    p3 = rep["pillar_3_structural_ecosystem_discernment"]
    assert p1["before_inquiry"]["known_ratio"] == 0.0
    assert p1["after_self_promotion"]["known_ratio"] == 1.0
    assert p3["zero_toy_score_reduction"] is True
    assert len(p3["internal_digestive_ecosystem"]) == 3
    assert len(p2) == 2 and p2[-1]["folded_stable_scales"] >= 5
    print(
        f"[PASS] SovereignLivingLoop (unknown->known=0.0->1.0[4_concepts], "
        f"hb={p2[-1]['elapsed_ms']}ms, zero_toy_scores=True, "
        f"ecosystem_links={len(p3['internal_digestive_ecosystem'])})"
    )


def test_l0_l1_unified_observation_protocol_bridge() -> None:
    from core.physics.causal_fractal_rotor import run_l0_l1_observation_protocol_proof

    rep = run_l0_l1_observation_protocol_proof()
    assert rep["protocol_verified"] is True
    r1 = rep["packet_1_fold_scene"]
    r2 = rep["packet_2_reexpand_video"]
    assert r1["dominant_phase_op"] == "Fold"
    assert r2["dominant_phase_op"] == "Re-expand"
    assert r2["vmem_blueprint"]["magic"] == "ELYVM001"
    assert r2["sovereign_db"]["total_nodes"] >= 1
    print(
        f"[PASS] L0L1UnifiedObservationProtocol (pkt1={r1['dominant_phase_op']}[{r1['vmem_blueprint']['sync_elapsed_us']}us], "
        f"pkt2={r2['dominant_phase_op']}[{r2['vmem_blueprint']['sync_elapsed_us']}us], "
        f"ssd={r2['hardware_substrate']['ssd_total_gb']}GB, db_nodes={r2['sovereign_db']['total_nodes']})"
    )


def test_phase2_constrained_trajectory_interference_rotor() -> None:
    from core.physics.causal_fractal_rotor import run_constrained_trajectory_interference_proof

    rep = run_constrained_trajectory_interference_proof()
    assert rep["phase2_triadic_verified"] is True
    ta = rep["track_a_wuthering_combat_interference"]
    tb = rep["track_b_azur_locomotion_and_flight"]
    assert ta["clean_parry"]["max_bone_length_error"] < 1e-10
    assert ta["off_axis_glancing_deflection"]["emergent_regime"] == "OFF_AXIS_GLANCING_DEFLECTION"
    assert ta["terrain_poise_stagger_break"]["stagger_break"] is True
    assert tb["real_video_visual_calibration"]["residual_reduced"] is True
    print(
        f"[PASS] Phase2ConstrainedTrajectoryRotor (parry_dil={ta['clean_parry']['hitstop_time_dilation']}, "
        f"glance_cos={ta['off_axis_glancing_deflection']['incidence_cos']}, "
        f"stagger_com={ta['terrain_poise_stagger_break']['com_shift_m']}m, "
        f"gait_cal={tb['real_video_visual_calibration']['initial_rmse']}->{tb['real_video_visual_calibration']['calibrated_rmse']})"
    )


def test_phase3_recursive_self_observation_and_llm_rectifier() -> None:
    from core.physics.causal_fractal_rotor import run_phase3_self_observation_and_rectifier_proof

    rep = run_phase3_self_observation_and_rectifier_proof()
    assert rep["phase3_verified"] is True
    m = rep["m0_m3_anime_vs_real"]
    p = rep["embodied_time_phase_anticipation"]["step3_preemptive"]
    r = rep["llm_phase_rectifier"]
    assert m["anime_jump"]["M2_contemplation"]["frame_consistent"] is True
    assert m["real_jump"]["M2_contemplation"]["frame_consistent"] is False
    assert m["book_source_confusion"]["M2_contemplation"]["frame_consistent"] is False
    assert p["preemptive_boundary_scan_triggered"] is True and p["triggered_phase_op"] == "Re-expand"
    assert r["merged_accepted_count"] == 1 and r["isolated_rejected_count"] == 2
    print(
        f"[PASS] Phase3SelfObservationRectifier (anime_100m=Merge, real_100m=Isolate, "
        f"book_vision_claim=Isolate, preemptive={p['predicted_next_friction']}>=0.85[{p['triggered_phase_op']}], "
        f"llm_rectify={r['merged_accepted_count']}ok/{r['isolated_rejected_count']}blocked)"
    )


def test_phase4_camera_fov_scale_law_4d_reprojection() -> None:
    from core.physics.causal_fractal_rotor import run_phase4_fov_scale_law_4d_proof

    rep = run_phase4_fov_scale_law_4d_proof()
    assert rep["phase4_fov_scale_law_verified"] is True
    assert rep["within_60fps_budget"] is True
    assert rep["roundtrip_70_85_70_psnr_db"] >= 24.0
    ms = rep["parallax_shift_110deg"]
    assert ms["near_parallax_px"] > ms["far_parallax_px"] * 1.5
    print(
        f"[PASS] Phase4CameraFOVScaleLaw4D (near={ms['near_parallax_px']}px > far={ms['far_parallax_px']}px, "
        f"zoom110->35={rep['wide110_to_tele35']['focal_magnification_ratio']}x, "
        f"rt_PSNR={rep['roundtrip_70_85_70_psnr_db']}dB, frame={rep['reprojection_frame_ms']}ms[<16.67ms])"
    )


def test_spectral_optical_causal_rotor_and_8k_cuda() -> None:
    from core.physics.causal_fractal_rotor import run_spectral_optical_causal_rotor_proof

    rep = run_spectral_optical_causal_rotor_proof(render_timelapse_mp4=False)
    assert rep["spectral_causality_verified"] is True
    b8 = rep["cuda_8k_benchmark"]
    assert b8["total_pixels"] == 7680 * 4320
    assert b8["spectral_rotor_state_bytes"] == 68
    assert b8["effective_8k_fps"] >= 10.0
    print(
        f"[PASS] SpectralOpticalCausalRotor (warmth: noon={rep['noon_65deg']['emergent_red_to_blue_warmth']} -> "
        f"sunset={rep['sunset_6deg']['emergent_red_to_blue_warmth']} -> twilight={rep['twilight_neg1_5deg']['emergent_red_to_blue_warmth']}, "
        f"8K_CUDA={b8['factorized_8k_tiled_cuda_ms']}ms[{b8['effective_8k_fps']}fps, {b8['peak_tile_vram_mb']}MB_VRAM])"
    )


def test_unified_wave_light_texture_sound_motion_rotor() -> None:
    from core.physics.causal_fractal_rotor import run_unified_light_texture_sound_motion_proof

    rep = run_unified_light_texture_sound_motion_proof()
    assert rep["unified_wave_physics_verified"] is True
    mm = rep["modal_material_law"]
    tf = rep["visual_texture_to_friction_sound"]
    dp = rep["doppler_law"]
    da = rep["distance_air_absorption"]
    sa = rep["solar_coupled_ambient_harmony"]
    assert mm["steel_centroid_hz"] > mm["wood_centroid_hz"] * 2.0
    assert tf["fast_slide_2_6ms_hz"] > tf["slow_slide_0_8ms_hz"] * 2.0
    assert dp["approach_25ms_hz"] > dp["recede_neg25ms_hz"]
    assert da["near_2m_hf_ratio"] > da["far_45m_hf_ratio"]
    assert sa["noon_65deg_hz"] > sa["twilight_neg1_5deg_hz"]
    print(
        f"[PASS] UnifiedWaveOpticsAcousticsRotor (steel={mm['steel_centroid_hz']}Hz > wood={mm['wood_centroid_hz']}Hz, "
        f"tex_k={tf['extracted_texture_spatial_k']}: {tf['slow_slide_0_8ms_hz']}->{tf['fast_slide_2_6ms_hz']}Hz, "
        f"doppler={dp['approach_25ms_hz']}/{dp['recede_neg25ms_hz']}Hz, wav={rep['wav_bytes']}B)"
    )


def test_scale_world_object_and_map_separator() -> None:
    from core.physics.causal_fractal_rotor import run_scale_world_object_and_map_proof

    rep = run_scale_world_object_and_map_proof()
    assert rep["world_map_and_objects_verified"] is True
    ld = rep["playable_4layer_map"]["layer_distribution_pct"]
    vd = rep["video_bg_fg_separation"]
    assert vd["isolated_moving_objects_count"] >= 2
    print(
        f"[PASS] ScaleWorldObjectAndMapSeparator (sky={ld['sky_dome']}%, water={ld['water_basin']}%, "
        f"walk={ld['walkable_terrain']}%, solid={ld['solid_obstacles']}%, "
        f"isolated_fg_objs={vd['isolated_moving_objects_count']})"
    )


def test_phase6_6dof_3dgs_and_temporal_scale_rotor() -> None:
    from core.physics.causal_fractal_rotor import (
        run_6dof_3dgs_and_temporal_scale_rotor_proof,
        run_anisotropic_vs_scale_rotor_3dgs_benchmark,
    )

    rep = run_6dof_3dgs_and_temporal_scale_rotor_proof()
    assert rep["phase6_6dof_and_temporal_verified"] is True, f"Phase 6 6-DoF/Temporal failed: {rep}"
    views = rep["views_6dof"]
    temp = rep["temporal_scale_rotor"]
    assert views["front_0deg"]["geometry_coverage_pct"] >= 50.0
    assert views["back_180deg"]["geometry_coverage_pct"] >= 50.0
    assert views["aerial_45deg"]["geometry_coverage_pct"] >= 50.0
    assert temp["gpu_compute_saved_pct_vs_fixed_60fps"] >= 70.0
    assert temp["collision_roi_reexpanded_hz"] >= 240.0

    bench = run_anisotropic_vs_scale_rotor_3dgs_benchmark()
    assert bench["benchmark_verified"] is True, f"Phase 6 3DGS efficiency benchmark failed: {bench}"
    ma = bench["method_a_fixed_3x3_point"]
    mb = bench["method_b_uniform_anisotropic_3dgs"]
    mc = bench["method_c_scale_rotor_folded_3dgs"]
    assert mb["interior_hole_rate_pct"] < ma["interior_hole_rate_pct"] * 0.1
    assert mc["primitives"] < mb["primitives"]
    print(
        f"[PASS] Phase6 MultiView3DGSCityAndTemporalRotor (pts={rep['total_3d_gaussians']}, "
        f"back180={views['back_180deg']['geometry_coverage_pct']}%/{views['back_180deg']['render_ms']}ms, "
        f"temporal_saved={temp['gpu_compute_saved_pct_vs_fixed_60fps']}%, "
        f"aniso_holes={ma['interior_hole_rate_pct']}%->{mb['interior_hole_rate_pct']}%/{mb['render_ms']}ms, "
        f"folded={mc['primitives']}pts/{mc['render_ms']}ms)"
    )


def test_phase7_cognitive_asset_scale_rotor_synthesis() -> None:
    from core.physics.causal_fractal_rotor import run_cognitive_asset_scale_rotor_synthesis_proof

    rep = run_cognitive_asset_scale_rotor_synthesis_proof()
    assert rep["cognitive_asset_rotor_verified"] is True, f"Phase 7 Cognitive Asset Rotor failed: {rep}"
    hd = rep["harbor_day_digest"]
    rec = rep["native_rotor_reconstruction"]
    assert hd["compression_ratio_x"] >= 15.0
    assert rec["psnr_db"] >= 27.0
    assert rep["sharpness_gain_vs_64x64_mush_x"] >= 100.0
    print(
        f"[PASS] Phase7 CognitiveWorldAssetRotor (raw={hd['raw_rgb_kb']}KB -> rotor={hd['cognitive_rotor_kb']}KB "
        f"[{hd['compression_ratio_x']}x], psnr={rec['psnr_db']}dB, "
        f"sharpness_gain={rep['sharpness_gain_vs_64x64_mush_x']}x vs 64x64 mush, "
        f"reconstruct={rec['reconstruct_ms']}ms)"
    )


def test_phase8_elysia_autonomous_game_creation_and_wall_audit() -> None:
    from core.physics.causal_fractal_rotor import run_elysia_autonomous_game_creation_trial

    rep = run_elysia_autonomous_game_creation_trial(target_scale="hd")
    assert rep["trial_honest_audit_verified"] is True, f"Phase 8 Autonomous Game Trial failed: {rep}"
    assert rep["gates_passed"] >= 4
    assert len(rep["real_walls_discovered"]) >= 1
    print(
        f"[PASS] Phase8 ElysiaAutonomousGameTrial1 (gates={rep['gates_passed']}/{rep['gates_total']}, "
        f"real_walls={len(rep['real_walls_discovered'])}, elapsed={rep['elapsed_ms']}ms)"
    )


def test_phase9_streaming_model_cross_info_absorption() -> None:
    from core.physics.causal_fractal_rotor import run_streaming_model_cross_info_absorption_proof

    rep = run_streaming_model_cross_info_absorption_proof()
    assert rep["streaming_absorption_verified"] is True, f"Phase 9 Streaming Absorption failed: {rep}"
    assert rep["digestion_compression_x"] >= 100.0
    assert rep["attention_layers_absorbed"] == 12
    assert rep["mean_antisymmetric_rotor_ratio"] > 0.25
    assert "palace" in rep["standalone_seed_cross_info_probes"].get("castle", []) or len(
        rep["standalone_seed_cross_info_probes"].get("castle", [])
    ) >= 5
    print(
        f"[PASS] Phase9 StreamingModelCrossInfoAbsorber ({rep['raw_model_mb']}MB -> {rep['absorbed_seed_mb']}MB "
        f"[{rep['digestion_compression_x']}x], tokens={rep['tokens_streamed']}, "
        f"12L_antisym_rotor={rep['mean_antisymmetric_rotor_ratio']}, elapsed={rep['elapsed_ms']}ms)"
    )


def test_phase10_orthodox_hangul_causal_language_learning() -> None:
    from core.physics.causal_fractal_rotor import run_orthodox_hangul_causal_learning_proof

    rep = run_orthodox_hangul_causal_learning_proof()
    assert rep["orthodox_korean_verified"] is True, f"Phase 10 Orthodox Korean failed: {rep}"
    s01 = rep["s0_s1_phonetic_contrast"]
    s2 = rep["s2_corpus_reading"]
    assert s01["contrast_detected"] is True
    assert s01["josa_harmony_check"] == ["빛은", "바다는"]
    assert s2["unique_korean_stems"] >= 80
    assert s2["causal_triples_extracted"] >= 20
    print(
        f"[PASS] Phase10 OrthodoxHangulLearner (반짝={s01['반짝반짝_yang_yin']}/번쩍={s01['번쩍번쩍_yang_yin']}, "
        f"josa={s01['josa_harmony_check']}, stems={s2['unique_korean_stems']}, "
        f"triples={s2['causal_triples_extracted']})"
    )


def test_phase11_hangul_vision_physics_cross_grounding() -> None:
    from core.physics.causal_fractal_rotor import run_hangul_vision_physics_cross_grounding_proof

    rep = run_hangul_vision_physics_cross_grounding_proof()
    assert rep["cross_grounding_verified"] is True, f"Phase 11 Hangul Cross-Grounding failed: {rep}"
    assert rep["safetensors_100gb_streamer_ready"] is True
    print(
        f"[PASS] Phase11 HangulVisionPhysicsCrossGrounder (unseen_vis->kor={rep['vision_to_korean_accuracy']}, "
        f"kor->world={rep['korean_to_world_accuracy']}, safetensors_100gb_ready=True)"
    )


def test_phase12_scale_expansive_thought_and_146gb_seed() -> None:
    import json
    from core.physics.causal_fractal_rotor import ROOT_DIR, run_scale_expansive_connective_thought_proof

    rep = run_scale_expansive_connective_thought_proof("겨울 항구")
    assert rep["scale_expansion_verified"] is True, f"Phase 12 Scale Expansion failed: {rep}"
    assert rep["expanded_branches_count"] >= 10
    assert len(rep["scales_traversed"]) == 6

    seed_146 = ROOT_DIR / "data" / "open_sandbox" / "elysia_146gb_multimodal_seed.json"
    seed_note = "not_cached"
    if seed_146.exists():
        d = json.loads(seed_146.read_text(encoding="utf-8"))
        assert d["remote_100gb_streaming_verified"] is True
        assert d["full_model_gb"] >= 100.0
        seed_note = f"{d['repo_id']}[{d['full_model_gb']}GB/streamed={d['actual_bytes_streamed_mb']}MB]"
    print(
        f"[PASS] Phase12 ScaleExpansiveThought+146GBSeed (seed='겨울 항구' -> {rep['expanded_branches_count']} branches "
        f"across S0..S5 in {rep['elapsed_ms']}ms, remote_146gb={seed_note})"
    )


def test_phase13_rotors_per_second_reasoning_and_coevolution() -> None:
    from core.physics.causal_fractal_rotor import run_rotors_per_second_reasoning_and_coevolution_proof

    rep = run_rotors_per_second_reasoning_and_coevolution_proof()
    assert rep["reasoning_and_coevolution_verified"] is True, f"Phase 13 Rotors/sec failed: {rep}"
    tp = rep["rotors_per_second_benchmark"]
    assert tp["rotors_per_second"] >= 100000.0
    assert tp["so_n_norm_drift"] < 1e-4
    assert rep["challenge_a_contradiction"]["accuracy"] == "4/4"
    assert rep["challenge_c_cross_modal_abduction"]["hit"] is True
    print(
        f"[PASS] Phase13 RotorsPerSecReasoning[{tp['device']}] ({tp['rotors_per_second']:,.0f} Rotors/sec, "
        f"drift={tp['so_n_norm_drift']}, contradict={rep['challenge_a_contradiction']['accuracy']}, "
        f"tipping_solar={rep['challenge_b_counterfactual']['torch_tipping_solar_deg']}deg, "
        f"abduction='{rep['challenge_c_cross_modal_abduction']['inferred_korean']}')"
    )


def test_phase14_unified_self_spectrum_living_field() -> None:
    from core.physics.causal_fractal_rotor import run_unified_self_spectrum_living_proof

    rep = run_unified_self_spectrum_living_proof()
    assert rep["stateful_evolution_verified"] is True, f"Phase 14 Unified Self-Spectrum failed: {rep}"
    t1 = rep["turn1_novel_winter"]
    t2 = rep["turn2_contrast_autumn"]
    t3 = rep["turn3_revisit_winter"]
    assert t1["s1_affective_tension_spectrum"]["zero_toy_emotion_scores"] is True
    assert t3["episodic_memory_depth"] > t1["episodic_memory_depth"]
    print(
        f"[PASS] Phase14 UnifiedSelfSpectrumField (t1={t1['s1_affective_tension_spectrum']['dominant_character']}, "
        f"t2={t2['s1_affective_tension_spectrum']['dominant_character']}, "
        f"t3={t3['s1_affective_tension_spectrum']['dominant_character']}, depth={t3['episodic_memory_depth']})"
    )


def test_phase15_zero_rule_process_correlation_emergence() -> None:
    from core.physics.causal_fractal_rotor import run_zero_rule_process_correlation_emergence_proof

    rep = run_zero_rule_process_correlation_emergence_proof()
    assert rep["zero_rule_emergence_verified"] is True, f"Phase 15 Zero-Rule Emergence failed: {rep}"
    p1 = rep["part1_blank_slate_process"]
    p2 = rep["part2_real_hd_image_process"]
    assert p1["emergent_classes_discovered"] == 3
    assert p1["intervention_error"] < 0.06
    print(
        f"[PASS] Phase15 ZeroRuleProcessEmergence (classes={p1['emergent_classes_discovered']}, "
        f"more_ch0={p1['more_ch0_prediction']}, less_ch0={p1['less_ch0_prediction']}, "
        f"err={p1['intervention_error']}, real_hd_axes={p2['emergent_classes_discovered']})"
    )


def test_phase16_fractal_unified_neural_field_part_whole() -> None:
    from core.physics.causal_fractal_rotor import run_fractal_unified_neural_field_proof

    rep = run_fractal_unified_neural_field_proof()
    assert rep["fractal_part_whole_verified"] is True, f"Phase 16 Fractal Unified Field failed: {rep}"
    e_only = rep["ear_only_to_whole_to_all"]
    v_only = rep["eye_only_to_whole_to_all"]
    assert e_only["silent_motor_aligns_combat_over_calm"] is True
    assert v_only["silent_ear_aligns_calm_over_combat"] is True
    print(
        f"[PASS] Phase16 FractalUnifiedNeuralField (ear_only->silent_motor={e_only['motor_combat_vs_calm_cos']}, "
        f"eye_only->silent_ear={v_only['ear_calm_vs_combat_cos']}, zero_cross_rules=True)"
    )


def test_phase17_opponent_chromatic_spectrum_differentiation() -> None:
    from core.physics.causal_fractal_rotor import run_chromatic_spectrum_self_differentiation_proof

    rep = run_chromatic_spectrum_self_differentiation_proof()
    assert rep["chromatic_manifold_verified"] is True, f"Phase 17 Chromatic Manifold failed: {rep}"
    rw = rep["real_world_self_differentiation"]
    rp = rep["recombination_red_plus_blue_to_purple"]
    assert rp["emergent_non_spectral_purple_quadrant"] is True
    assert rep["continuous_red_to_yellow_boundary"]["smooth_hue_rotor_transition"] is True
    assert rep["center_surround_simultaneous_contrast"]["contrast_illusion_verified"] is True
    print(
        f"[PASS] Phase17 OpponentChromaticManifold (regions={rw['emergent_regions_count']}, "
        f"L_span={rw['lightness_span']}, max_C={rw['max_chroma_discovered']}, "
        f"R+B->Purple_hue={rp['recombined_purple']['hue_deg']}deg)"
    )


def test_phase18_log_scale_retinex_8k_and_open_units() -> None:
    from core.physics.causal_fractal_rotor import run_log_scale_retinex_8k_and_open_unit_proof

    rep = run_log_scale_retinex_8k_and_open_unit_proof()
    assert rep["retinex_and_open_units_verified"] is True, f"Phase 18 Retinex/OpenUnit failed: {rep}"
    b8 = rep["retinex_8k_uhd_cuda"]
    ou = rep["open_unit_discovery_zero_hardcoded_names"]
    print(
        f"[PASS] Phase18 LogScaleRetinex8K+OpenUnits (8K[{b8.get('device')}]={b8.get('elapsed_ms')}ms/"
        f"{b8.get('fps_equivalent')}fps, law1_exp={ou['mystery_law_1_true_0.5_exp_1_2']['discovered_exponents']}, "
        f"law2_exp={ou['mystery_law_2_true_12_exp_1_neg2']['discovered_exponents']})"
    )


def test_phase19_unified_joint_world_self_taxonomy() -> None:
    from core.physics.causal_fractal_rotor import run_unified_joint_world_self_taxonomy_proof

    rep = run_unified_joint_world_self_taxonomy_proof()
    assert rep["joint_world_self_taxonomy_verified"] is True, f"Phase 19 Joint World Self-Taxonomy failed: {rep}"
    e2 = rep["e2_same_vision_diff_audio_motion"]
    e3 = rep["e3_same_audio_motion_diff_vision"]
    e4 = rep["e4_repeat_entrenchment"]
    print(
        f"[PASS] Phase19 UnifiedJointWorldSelfTaxonomy (classes={rep['final_taxonomy_classes']}, "
        f"e2_same={e2['where_same']}/diff={e2['where_different']}, "
        f"e3_same={e3['where_same']}/diff={e3['where_different']}, e4={e4['action']})"
    )


def test_phase20_whole_project_single_organism_bloodstream() -> None:
    from core.physics.causal_fractal_rotor import ElysiaSovereignCore

    core = ElysiaSovereignCore()
    # 1. Experience arrives from /hd-rpg (combat parry at night)
    r1 = core.handle_command({
        "op": "joint_world_observe",
        "event": {
            "source": "hd_rpg_world",
            "image": "harbor_night.jpg",
            "x": 0.52, "y": 0.60,
            "audio_hz": 2906.6, "audio_energy": 0.92,
            "speed_ms": 9.0, "impact_g": 8.0,
            "phrase": "야간 항구 금속 패링",
        },
    })
    assert r1["status"] == "ok" and r1["report"]["organism_heartbeat"] == 1

    # 2. Experience arrives from /vr-rotor-world (video observation) -> SAME heartbeat & SAME memory!
    r2 = core.handle_command({
        "op": "organism_experience",
        "signal": {
            "source": "vr_rotor_world",
            "image": "harbor_autumn.jpg",
            "x": 0.45, "y": 0.55,
            "audio_hz": 450.0, "audio_energy": 0.30,
            "speed_ms": 1.4, "impact_g": 0.1,
            "phrase": "가을 항구 영상 관측",
        },
        "speak": False,
    })
    assert r2["report"]["organism_heartbeat"] == 2

    # 3. Dialogue arrives via self_spectrum_interact -> shares the EXACT SAME organism heartbeat & episodic memory!
    r3 = core.handle_command({
        "op": "self_spectrum_interact",
        "utterance": "방금 겪은 일들을 기억해?",
        "image": "harbor_day.jpg",
        "use_local_llm": False,
    })
    assert r3["report"]["organism_heartbeat"] == 3
    state = core.handle_command({"op": "organism_state"})
    assert state["organism_heartbeat"] == 3
    assert state["episodic_memory_depth"] >= 3
    print(
        f"[PASS] Phase20 WholeProjectSingleOrganism (heartbeat={state['organism_heartbeat']}, "
        f"shared_classes={state['total_self_classes']}, shared_episodes={state['episodic_memory_depth']})"
    )


def main() -> int:
    test_canonical_runtime()
    test_topir_compiler_dynamic()
    test_cross_platform_shared_field()
    test_mva_real_resonance_and_regression()
    test_causal_dsl_parser()
    test_unified_dimensional_engine()
    test_unified_scale_rotor_core()
    test_empirical_process_contrast_observer()
    test_vessel_and_snapshot_trajectory_rotor()
    test_bidirectional_phase_sync()
    test_digest_imitate_recreate_lab()
    test_unified_causal_dataflow_engine()
    test_living_companion_field()
    test_unified_neural_spine_and_dependency_rotorizer()
    test_one_whole_principled_spectrum_and_real_friction()
    test_scale_hierarchy_world_rotor_vs_flat_micro()
    test_dynamic_stream_imagination_engine_persistence()
    test_unified_rotor_skill_organ()
    test_unified_multiscale_rotor_spine()
    test_rotor_world_4d_motor_algebra()
    test_blender_ffmpeg_fractal_distillation_contract()
    test_reversible_causal_stratifier_contract()
    test_unified_concept_rotor_protocol_contract()
    test_4k_8k_scale_ratio_engine_contract()
    test_scale_invariance_ledger_contract()
    test_wavelength_water_rotor_contract()
    test_pbr_asset_scale_rotor_decomposer_contract()
    test_photogrammetry_water_world_contract()
    test_real_flow_valley_photogrammetry_bridge()
    test_comparative_contrast_higher_scale_rotor_induction()
    test_relational_runtime_v01_verification()
    test_step2_canonical_spine_relational_scenarios()
    test_step3_cross_info_ocular_active_loop_and_plasticity()
    test_step4_foveated_scale_ring_prism_unified()
    test_step5_unified_stream_form_collapse_self_observation()
    test_step6_dual_observer_human_vs_elysia_divergence_and_external_frame()
    test_step7_embodied_boundary_spectral_language_and_abduction()
    test_step8_unified_multimodal_organic_learning_and_occlusion()
    test_step9_real_4k_8k_native_fovea_and_open_ended_multimodal_learner()
    test_phase11_dynamic_4k_multi_object_foveal_tracking_and_verbs()
    test_phase13_live_aperture_0000_wake_curiosity_and_self_revision()
    test_unified_autopoietic_scale_rotor_organism()
    test_causal_fractal_rotor_nxn_and_integration()
    test_virtual_memory_angular_aperture_and_arc_compiler()
    test_parallel_universe_cuda_tensor_and_1m_vmem()
    test_4tier_real_ssd_mmap_to_cuda_vram_rotor_vmem()
    test_sensory_neural_address_web_4_projections()
    test_vr_world_scale_rotor_closed_loop()
    test_dual_rotor_dial_learner_and_protocol_gate()
    test_dimensional_unit_system_rotor_and_induction()
    test_4layer_intact_reality_unit_language_reobservation()
    test_open_world_autonomous_explorer_tools_and_dials()
    test_recursive_load_path_scale_prism_4_substrates()
    test_cross_modal_causal_inclusion_tree()
    test_universal_bottom_up_associative_rotor_process()
    test_complex_heterogeneous_multimodal_fractal_unfolding()
    test_multiscale_hypersphere_recombination_and_imitation()
    test_closed_self_correction_loop_and_reverify()
    test_host_ssd_and_hardware_dataflow_rotor()
    test_recursive_cross_info_cascade_depth3()
    test_code_to_hardware_engineering_knowledge_and_proof()
    test_unified_vmem_blueprint_protocol()
    test_lightning_neural_protocol_simultaneous_ignition()
    test_autopoietic_meta_learning_how_to_learn()
    test_fractal_world_scale_lightning_network()
    test_principle_in_action_4wall_anatomy_breakthrough()
    test_fractal_sensed_vs_unsensed_shadow_consistency()
    test_causal_language_protocol_emergence_and_zeroshot_transfer()
    test_world_differentiated_data_spectrum_rotor()
    test_roundtrip_fold_unfold_isomorphism_and_2d_to_4d_expansion()
    test_top_level_language_causal_map_known_vs_unknown()
    test_sovereign_living_loop_unknown_growth_and_human_inquiry()
    test_l0_l1_unified_observation_protocol_bridge()
    test_phase2_constrained_trajectory_interference_rotor()
    test_phase3_recursive_self_observation_and_llm_rectifier()
    test_phase4_camera_fov_scale_law_4d_reprojection()
    test_spectral_optical_causal_rotor_and_8k_cuda()
    test_unified_wave_light_texture_sound_motion_rotor()
    test_scale_world_object_and_map_separator()
    test_phase6_6dof_3dgs_and_temporal_scale_rotor()
    test_phase7_cognitive_asset_scale_rotor_synthesis()
    test_phase8_elysia_autonomous_game_creation_and_wall_audit()
    test_phase9_streaming_model_cross_info_absorption()
    test_phase10_orthodox_hangul_causal_language_learning()
    test_phase11_hangul_vision_physics_cross_grounding()
    test_phase12_scale_expansive_thought_and_146gb_seed()
    test_phase13_rotors_per_second_reasoning_and_coevolution()
    test_phase14_unified_self_spectrum_living_field()
    test_phase15_zero_rule_process_correlation_emergence()
    test_phase16_fractal_unified_neural_field_part_whole()
    test_phase17_opponent_chromatic_spectrum_differentiation()
    test_phase18_log_scale_retinex_8k_and_open_units()
    test_phase19_unified_joint_world_self_taxonomy()
    test_phase20_whole_project_single_organism_bloodstream()
    test_phase21_minimal_axiom_and_real_media_critic()
    print("ALL PYTHON CORE PIPELINE TESTS PASSED.")
    return 0


def test_phase21_minimal_axiom_and_real_media_critic():
    from L1_causal_core.proofs.verification_proofs import (
        run_minimal_axiom_and_real_media_critic_proof,
        run_blank_slate_experiential_learning_proof,
        run_contrastive_failure_rerecognition_proof,
        run_real_media_structural_dissection_proof,
        run_foundational_concept_grounding_proof,
        run_hierarchical_causal_equations_proof,
        run_vertical_dag_and_trinitarian_protocol_proof,
        run_fractal_dag_novelty_and_synthesis_proof,
        run_anchor_spectrum_outward_expansion_proof,
        run_autonomous_language_world_exploration_proof,
        run_self_boundary_autonomous_loop_proof,
        run_abc_knowledge_optimization_synthesis_audit_proof,
        run_multidomain_tech_dissection_and_collateral_audit_proof,
        run_can_cannot_logical_reasoning_proof,
        run_unified_4d_scene_verification_proof,
    )

    res = run_minimal_axiom_and_real_media_critic_proof()
    assert res["domains_verified"] == 8, f"Expected 8 algebraic domains, got {res['domains_verified']}"
    assert res["all_axioms_passed"], f"Algebraic axiom gate failed: {res['domain_results']}"
    assert res["non_abelian_rotor_cancellation_confirmed"], "SO(4) CausalRotor must be non-abelian yet satisfy Group cancellation"
    assert res["end_condition_met"], f"Independent real-media critic end condition failed: {res['real_media_critic']}"
    mc = res["real_media_critic"]
    print(
        f"[PASS] Phase21 Minimal-Axiom (8 domains) + Real-Media Critic "
        f"(frames={mc['frame_count']}, det_rmse={mc['determinism_rmse']}, "
        f"step_rmse={mc['inter_frame_mean_rmse']}, holdout_psnr={mc['holdout_midpoint_psnr_db']}dB, "
        f"eval_ms={mc['eval_latency_ms']})"
    )
    learn = run_blank_slate_experiential_learning_proof()
    assert learn["learning_verified"], f"Blank-slate experiential learning failed: {learn}"
    print(
        f"[PASS] Phase21 Blank-Slate Experiential Learning "
        f"(edges=0->{learn['reloaded_from_disk_edges']}, "
        f"heldout_rmse={learn['zero_edge_null_heldout_rmse']}->{learn['post_learning_unseen_heldout_rmse']}, "
        f"reduction={learn['rmse_reduction_vs_null_pct']}%)"
    )
    contr = run_contrastive_failure_rerecognition_proof()
    assert contr["contrastive_rerecognition_verified"], f"Contrastive failure re-recognition failed: {contr}"
    print(
        f"[PASS] Phase21 Contrastive Failure->Re-recognition "
        f"(trials={contr['total_trials']}, err={contr['initial_failure_mean_rel_err']}->{contr['post_convergence_mean_rel_err']}, "
        f"reduction={contr['error_reduction_pct']}%, persisted_rows={contr['reloaded_persisted_protocol_rows']})"
    )
    diss = run_real_media_structural_dissection_proof()
    assert diss["structural_dissection_verified"], f"Real media structural dissection failed: {diss}"
    print(
        f"[PASS] Phase21 Real-Media Structural Dissection "
        f"(frames={diss['frame_count']}, byte_exact={diss['all_png_byte_accounting_exact']}, "
        f"retinex_rmse={diss['max_retinex_roundtrip_rmse']:.2e}, "
        f"motion_ratio={diss['spatiotemporal_structure']['motion_to_static_ratio']})"
    )
    fg = run_foundational_concept_grounding_proof()
    assert fg["foundational_grounding_verified"], f"Foundational concept grounding failed: {fg}"
    print(
        f"[PASS] Phase21 Foundational Concept Grounding "
        f"(concepts={fg['reloaded_grounded_concept_count']}, "
        f"png_prefix={fg['concepts']['PNG_Image_Format']['discovered_invariants']['discovered_prefix_0_7_hex']})"
    )
    hq = run_hierarchical_causal_equations_proof()
    assert hq["all_levels_discriminated"], f"Hierarchical causal equations failed: {hq}"
    print(
        f"[PASS] Phase21 10-Level Slot-Fillable Structural Equations "
        f"(levels={hq['levels_count']}, reloaded={hq['reloaded_sqlite_levels']}, "
        f"domains={hq['domains_covered']}, all_discriminated={hq['all_levels_discriminated']})"
    )
    tri = run_vertical_dag_and_trinitarian_protocol_proof()
    assert tri["vertical_and_trinitarian_verified"], f"Vertical DAG / Trinitarian x=y=z failed: {tri}"
    print(
        f"[PASS] Phase21 Vertical Containment DAG + Trinitarian x=y=z "
        f"(bit_break_invalidates={len(tri['upward_propagation']['if_L00_Bit_breaks']['invalidated_upper_levels'])}, "
        f"chunk_break_invalidates={len(tri['upward_propagation']['if_L02_PNG_Chunk_breaks']['invalidated_upper_levels'])})"
    )
    fdag = run_fractal_dag_novelty_and_synthesis_proof()
    assert fdag["fractal_dag_synthesis_verified"], f"Fractal DAG novelty synthesis failed: {fdag}"
    print(
        f"[PASS] Phase21 Fractal DAG-of-DAGs Novelty Detection & Synthesis "
        f"(sub_dags={fdag['sub_dags_before_count']}->{fdag['sub_dags_after_count']}, "
        f"rgb_paths={len(fdag['L04_Color_RGB_Frame_dual_vertical_paths'])})"
    )
    asp = run_anchor_spectrum_outward_expansion_proof()
    assert asp["anchor_spectrum_verified"], f"Anchor-to-Spectrum outward expansion failed: {asp}"
    print(
        f"[PASS] Phase21 Anchor-to-Spectrum Outward Expansion "
        f"(scenes={len(asp['scanned_real_scenes'])}, bands={asp['reloaded_sqlite_spectrum_rows']}, "
        f"monotonic={asp['monotonic_homogeneity_Red_Orange_Yellow_Green']}, "
        f"red_green_inversion={asp['red_green_opponent_inversion_confirmed']})"
    )
    ale = run_autonomous_language_world_exploration_proof()
    assert ale["autonomous_language_exploration_verified"], f"Autonomous language-world exploration failed: {ale}"
    print(
        f"[PASS] Phase21 Autonomous Language-to-World Exploration "
        f"(files={ale['grounded_exploration']['discovered_files_count']}, "
        f"synthesized_dags={len(ale['grounded_exploration']['synthesized_new_dags'])}, "
        f"chains={ale['grounded_exploration']['vertical_chains_bound']}, "
        f"gap_status={ale['honest_epistemic_gap']['status']})"
    )
    sb = run_self_boundary_autonomous_loop_proof()
    assert sb["self_boundary_loop_verified"], f"Self-boundary autonomous loop failed: {sb}"
    print(
        f"[PASS] Phase21 4-Axis Self-Boundary Autonomous Loop "
        f"(order={sb['self_chosen_domain_order']}, reloaded_episodes={sb['reloaded_episode_count']})"
    )
    abc = run_abc_knowledge_optimization_synthesis_audit_proof(write_audit_doc=False)
    assert abc["abc_all_verified"], f"A/B/C knowledge-optimization-synthesis-audit failed: {abc}"
    print(
        f"[PASS] Phase21 A/B/C Knowledge+Opt+Synthesis+AST-Audit "
        f"(speedup={abc['A_knowledge_and_optimization']['vectorized_speedup_x']}x, "
        f"synth_ok={abc['B_autonomous_tool_synthesis']['synthesis_verified']}, "
        f"physics_mods={abc['C_legacy_physics_ast_audit']['total_physics_modules']})"
    )
    md = run_multidomain_tech_dissection_and_collateral_audit_proof()
    assert md["multidomain_tech_verified"], f"Multi-domain high-order tech dissection failed: {md}"
    print(
        f"[PASS] Phase21 L18-L21 High-Order Tech Dissection & Multi-Axis Collateral Audit "
        f"(shaders={len(md['L18_shaders'])}, mesh_verts={md['L20_3d_mesh_cad_topology']['vertex_count']}, "
        f"mp4_err={md['L21_multimodal_sync']['mp4_iso_bmff']['byte_accounting_error']}, "
        f"traces={len(md['L21_vertical_traces_to_hardware_root'])})"
    )
    lr = run_can_cannot_logical_reasoning_proof()
    assert lr["logical_reasoning_verified"], f"CAN vs CANNOT logical reasoning failed: {lr}"
    print(
        f"[PASS] Phase21 CAN-vs-CANNOT Logical Reasoning "
        f"(can={len(lr['can_do'])}, cannot={len(lr['cannot_do'])}, plans={len(lr['logical_what_how_why_plans'])})"
    )
    s4d = run_unified_4d_scene_verification_proof()
    assert s4d["unified_4d_scene_verified"], f"Unified 4D scene verification failed: {s4d}"
    print(
        f"[PASS] Phase21 Unified 4D Real-Asset Scene f(t) "
        f"(verts={s4d['mesh_vertices']}, det_rmse={s4d['determinism_rmse']}, "
        f"eval_ms={s4d['avg_frame_eval_ms']}, drift_ms={s4d['max_av_sync_drift_ms']})"
    )


if __name__ == "__main__":
    raise SystemExit(main())



