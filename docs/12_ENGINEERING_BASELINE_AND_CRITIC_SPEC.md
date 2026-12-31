# 12. Engineering Baseline, Minimal-Axiom Contract, & Independent Critic Spec

This document is the **Single Source of Truth** for architectural discipline and verification baselines in `Elysia-studio`.

---

## 1. Minimal-Axiom Algebraic Contract (No Surface-Type Duplication)

Before writing any new class, engine, or module for a new data modality (scalars, vectors, functions, matrices, image/video frames, audio waveforms, `SO(N)` rotors, ASTs):

1. **Check the minimal algebraic structure first** (`L1_causal_core/math_substrate/rotor_math.py`):
   - **Group (`AlgebraicGroup[T]`)**: requires ONLY `(op, identity, inv, distance)` satisfying associativity, identity, and inverse. Does **not** require commutativity or scalar multiplication.
     - Universal cancellation (`A ∘ B = S ⇒ A = S ∘ B⁻¹` and `B = A⁻¹ ∘ S`) is proven **once** and applies identically to `R`, `Z`, `R^n`, functions, matrices, pixel fields, and non-abelian `SO(N)` `CausalRotor`s.
   - **Vector Space (`AlgebraicVectorSpace[T]`)**: adds `scale(alpha, v)` + commutativity + distributivity only when linear combination is actually defined.
2. **Freeze rule on `L1_causal_field/core/physics/`**:
   - Do **not** add new standalone `.py` physics/rotor engines under `L1_causal_field/core/physics/` (44 legacy modules already exist, ~28 with only 1 reference).
   - If a domain only needs composition/differencing/scaling, write a 5-line adapter to `AlgebraicGroup` or `AlgebraicVectorSpace` inside `L1_causal_core/math_substrate/rotor_math.py`.

---

## 2. Execution & Verification Discipline

1. **Single Spec & Scope Lock First**:
   - Fix units, coordinates, random seeds, priority order (e.g., `1. Axiom/Physical Accuracy → 2. Frame Stability/Latency → 3. Size`), and non-editable shared boundaries before editing.
2. **Strict Fix Order**:
   - Always build and fix in order: **Structure / Geometry → Detail → Lighting & Camera**.
   - Validate single-unit invariants in a light prototype before scaling to full scenes or CUDA kernels.
3. **Deterministic Time-Function `f(t)`**:
   - Model 4D scenes (`3D Structure × Causal Time Axis`) as deterministic functions of causal time `t` so individual frames/branches can be re-evaluated and diffed with `0.0` reproducibility drift.
4. **Independent Critic & Explicit End Condition**:
   - The builder never self-grades with prose.
   - Run `run_minimal_axiom_and_real_media_critic_proof()` (`L1_causal_core/proofs/verification_proofs.py`) against **real external workspace media** (`data/blender_embodiment/.../ffmpeg_frames/`) and require all numeric end conditions to pass:
     - All 7 algebraic domains pass axiom verification (`tol <= 1e-7` for `SO(N)`, `1e-8` for linear spaces).
     - Non-abelian `CausalRotor` cancellation passes while confirming `is_abelian == False`.
     - `determinism_rmse == 0.0`, finite real-frame `PSNR`/`RMSE`, and `eval_latency_ms <= 50.0`.
5. **Human Checkpoints**:
   - Audio quality is always verified by human ear (models cannot hear).
   - Irreversible actions (destructive deletes, force pushes, external side effects) require explicit human confirmation.

---

## 3. Abandoned Approaches Log (Do Not Repeat)

| Date | Abandoned Approach | Why It Failed / Was Replaced | Current Canonical Path |
|---|---|---|---|
| 2026-12-30 | Returning raw `np.ndarray` from `CausalRotor.compose` as the only composition API | Broke Group closure (`(A ∘ B) ∘ C` couldn't chain on `CausalRotor` directly), while changing `compose` return type would break legacy callers (`rotor_math.py:214,417`, `test_core_pipeline.py:1803`). | Keep `compose()` for legacy callers; use `CausalRotor.identity()`, `compose_rotor()`, `solve_left()`, `solve_right()`. |
| 2026-12-30 | Spawning per-metaphor standalone `.py` engines in `L1_causal_field/core/physics/` | Created 44 fragmented files (~28 with `refs=1`) duplicating addition/differencing/rotation logic per domain. | Use `AlgebraicGroup` / `AlgebraicVectorSpace` adapters in `L1_causal_core/math_substrate/rotor_math.py`. |
| 2026-12-30 | Self-confirming synthetic toy tests as proof of visual/physical correctness | Masked real temporal flicker, real pixel residuals, and non-determinism. | Use `run_minimal_axiom_and_real_media_critic_proof()` on real workspace PNG sequences. |
