#!/usr/bin/env python3
"""
Scale-Rotor Static-Ice Causal Dependency Test Runner
====================================================
Applies Elysia's own Scale-Rotor principle to verification itself:
  - Extracts each test's exact causal dependency subgraph (AST + imported local files).
  - Tests whose causal subgraph has ZERO delta remain folded in Static Ice (0000 -> 0 ms!).
  - ONLY tests with actual code/dependency residual wake up and execute.
  - Use `--full` to force cold verification of all tests and crystallize Static Ice.
"""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set

ROOT_DIR = Path(__file__).resolve().parents[2]
L1_DIR = ROOT_DIR / "L1_causal_field"
TEST_FILE = ROOT_DIR / "tests" / "python" / "test_core_pipeline.py"
LEDGER_PATH = ROOT_DIR / "data" / "open_sandbox" / "rotor_test_static_ice.json"


def _file_sha256(path: Path) -> str:
    if not path.exists():
        return "missing"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _resolve_module_path(mod_name: str) -> Path | None:
    rel = Path(*mod_name.split("."))
    for base in (L1_DIR, ROOT_DIR):
        p_py = base / rel.with_suffix(".py")
        if p_py.exists():
            return p_py
        p_init = base / rel / "__init__.py"
        if p_init.exists():
            return p_init
    return None


def analyze_test_fingerprints(test_file: Path = TEST_FILE) -> Dict[str, str]:
    src = test_file.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(test_file))
    file_hash_cache: Dict[Path, str] = {}

    def get_hash(p: Path) -> str:
        if p not in file_hash_cache:
            file_hash_cache[p] = _file_sha256(p)
        return file_hash_cache[p]

    fingerprints: Dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            h = hashlib.sha256()
            h.update(ast.dump(node).encode("utf-8"))
            deps: Set[Path] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.ImportFrom) and sub.module:
                    mp = _resolve_module_path(sub.module)
                    if mp:
                        deps.add(mp)
                elif isinstance(sub, ast.Import):
                    for alias in sub.names:
                        mp = _resolve_module_path(alias.name)
                        if mp:
                            deps.add(mp)
            for dep in sorted(deps):
                h.update(f"{dep.as_posix()}:{get_hash(dep)}".encode("utf-8"))
            fingerprints[node.name] = h.hexdigest()[:20]
    return fingerprints


def run_rotor_tests(force_full: bool = False) -> Dict[str, Any]:
    t0 = time.perf_counter()
    current_fps = analyze_test_fingerprints()
    ledger: Dict[str, str] = {}
    if LEDGER_PATH.exists() and not force_full:
        try:
            ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
        except Exception:
            ledger = {}

    to_run: List[str] = []
    folded: List[str] = []
    for name, fp in current_fps.items():
        if force_full or ledger.get(name) != fp:
            to_run.append(name)
        else:
            folded.append(name)

    exit_code = 0
    if to_run:
        expr = " or ".join(to_run)
        cmd = [sys.executable, "-m", "pytest", str(TEST_FILE), "-k", expr, "-q"]
        res = subprocess.run(cmd, cwd=str(ROOT_DIR))
        exit_code = res.returncode
        if exit_code == 0:
            for name in to_run:
                ledger[name] = current_fps[name]
            LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
            LEDGER_PATH.write_text(json.dumps(ledger, indent=2), encoding="utf-8")

    elapsed_s = round(time.perf_counter() - t0, 3)
    return {
        "exit_code": exit_code,
        "total_tests": len(current_fps),
        "folded_static_ice": len(folded),
        "woken_executed": len(to_run),
        "woken_names": to_run[:10],
        "elapsed_s": elapsed_s,
    }


if __name__ == "__main__":
    full = "--full" in sys.argv
    rep = run_rotor_tests(force_full=full)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    sys.exit(int(rep["exit_code"]))
