"""
Compatibility Facade for Elysia L1 Causal Core.

The 16,700-line monolith has been decomposed into 6 DAG-verified layers under `L1_causal_core/`:
  1. `L1_causal_core.math_substrate`    (SO(N) rotors, dual-rotor dials, units, opponent color)
  2. `L1_causal_core.memory_vmem`       (4-tier VMem, address web, host/code scanners)
  3. `L1_causal_core.sensory_lenses`    (optical, acoustic, trajectory, 3DGS, Hangul lenses)
  4. `L1_causal_core.cognition_loop`    (neural field, joint-world taxonomy, self-spectrum, protocol bridge)
  5. `L1_causal_core.proofs`            (standalone verification proofs & benchmarks)
  6. `L1_causal_core.sovereign_runtime` (ElysiaSovereignCore & NDJSON stdio daemon)

All existing imports (`from core.physics.causal_fractal_rotor import ...`) and
`python L1_causal_field/core/physics/causal_fractal_rotor.py --daemon` remain 100% compatible.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT_DIR = Path(__file__).resolve().parents[3]
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from L1_causal_core import *  # noqa: F401, F403

if __name__ == "__main__":
    if "--daemon" in sys.argv:
        run_daemon_stdio()
    elif "--shell" in sys.argv:
        core = ElysiaSovereignCore()
        print("Elysia Unified Protocol Shell ready (141K DB + Codebase + SSD + World Tree). Type 'exit' to quit.")
        while True:
            try:
                line = input("elysia> ").strip()
            except EOFError:
                break
            if not line or line.lower() in ("exit", "quit"):
                break
            out = core.respond_unified(line)
            print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        core = ElysiaSovereignCore()
        s1 = core.step_tick(dt=1.0)
        s2 = core.inject_stimulus(
            0.25,
            0.35,
            "storm_front_shock",
            intensity=0.95,
            world_phase_shift=1.2,
        )
        print(json.dumps({"tick1": s1, "tick2": s2}, indent=2, ensure_ascii=False))
