#!/usr/bin/env python3
"""
Scale-Rotor Static-Ice Symbol-Level Causal Dependency Test Runner
=================================================================
Applies Elysia's own Scale-Rotor hierarchy to verification & live cognition:
  1. Symbol-Level AST Causal Closure (NOT coarse whole-file hashing!):
     - Parses each local dependency module ONCE into a symbol graph
       (functions, classes, module constants + intra-file reference edges).
     - Computes the exact BFS transitive closure of ONLY the symbols each
       test calls/imports. Editing Section 18 wakes ONLY Section 18's test
       (1 test instead of 19!), keeping all unrelated tests in Static Ice (0 ms).
  2. Direct In-Process Execution (zero subprocess/pytest collection overhead).
  3. Warm Resident CUDA Daemon Bridge (`--resident-bench`):
     - Keeps `torch` + `numpy` + GTX 1060 VRAM resident inside
       `causal_fractal_rotor.py --daemon`, eliminating the ~4.7s cold OS/DLL
       startup penalty so cognitive verification runs in sub-second latency.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT_DIR = Path(__file__).resolve().parents[2]
L1_DIR = ROOT_DIR / "L1_causal_field"
TEST_FILE = ROOT_DIR / "tests" / "python" / "test_core_pipeline.py"
LEDGER_PATH = ROOT_DIR / "data" / "open_sandbox" / "rotor_test_static_ice.json"
GRAPH_CACHE_PATH = ROOT_DIR / "data" / "open_sandbox" / "rotor_symbol_graph_cache.json"
CORE_SCRIPT = L1_DIR / "core" / "physics" / "causal_fractal_rotor.py"


def _file_sha256(path: Path) -> str:
    if not path.exists():
        return "missing"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _resolve_module_path(mod_name: str) -> Optional[Path]:
    rel = Path(*mod_name.split("."))
    for base in (L1_DIR, ROOT_DIR):
        p_py = base / rel.with_suffix(".py")
        if p_py.exists():
            return p_py
        p_init = base / rel / "__init__.py"
        if p_init.exists():
            return p_init
    return None


class _ModuleSymbolGraph:
    """AST symbol table + intra-file reference graph with mtime-cached Static Ice."""

    def __init__(self, path: Path, cached_entry: Optional[Dict[str, Any]] = None) -> None:
        self.path = path
        self.file_hash = ""
        self.symbol_hashes: Dict[str, str] = {}
        self.symbol_refs: Dict[str, Set[str]] = {}
        self.imports_hash: str = ""
        self.stat_sig: str = ""
        self.rebuilt: bool = False
        self._load_or_build(cached_entry)

    def _load_or_build(self, cached_entry: Optional[Dict[str, Any]]) -> None:
        if not self.path.exists():
            self.file_hash = "missing"
            return
        st = self.path.stat()
        self.stat_sig = f"{st.st_mtime_ns}:{st.st_size}"
        if cached_entry and cached_entry.get("stat_sig") == self.stat_sig:
            self.file_hash = str(cached_entry.get("file_hash", ""))
            self.imports_hash = str(cached_entry.get("imports_hash", ""))
            self.symbol_hashes = dict(cached_entry.get("symbol_hashes", {}))
            self.symbol_refs = {k: set(v) for k, v in cached_entry.get("symbol_refs", {}).items()}
            return
        self.rebuilt = True
        self.file_hash = _file_sha256(self.path)
        self._build()

    def to_cache_dict(self) -> Dict[str, Any]:
        return {
            "stat_sig": self.stat_sig,
            "file_hash": self.file_hash,
            "imports_hash": self.imports_hash,
            "symbol_hashes": self.symbol_hashes,
            "symbol_refs": {k: sorted(v) for k, v in self.symbol_refs.items()},
        }

    def _build(self) -> None:
        if not self.path.exists():
            return
        try:
            src = self.path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(self.path))
        except Exception:
            return

        imp_h = hashlib.sha256()
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                imp_h.update(ast.dump(node).encode("utf-8"))
                continue

            names: List[str] = []
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names = [node.name]
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        names.append(tgt.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names = [node.target.id]

            if not names:
                continue

            node_hash = hashlib.sha256(ast.dump(node).encode("utf-8")).hexdigest()[:16]
            refs: Set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    refs.add(sub.id)
            for nm in names:
                self.symbol_hashes[nm] = node_hash
                self.symbol_refs.setdefault(nm, set()).update(refs)

        self.imports_hash = imp_h.hexdigest()[:16]

    def closure_digest(self, seed_symbols: Set[str]) -> str:
        """Exact transitive closure hash of ONLY the reachable symbols."""
        h = hashlib.sha256()
        h.update(self.imports_hash.encode("utf-8"))
        visited: Set[str] = set()
        q: deque[str] = deque(sorted(seed_symbols))
        missing_any = False

        while q:
            sym = q.popleft()
            if sym in visited:
                continue
            visited.add(sym)
            if sym not in self.symbol_hashes:
                # Re-exported or dynamic attribute -> safe fallback to whole file hash
                missing_any = True
                continue
            for nxt in self.symbol_refs.get(sym, ()):
                if nxt in self.symbol_hashes and nxt not in visited:
                    q.append(nxt)

        if missing_any:
            h.update(f"FULL:{self.file_hash}".encode("utf-8"))
            return h.hexdigest()[:20]

        for sym in sorted(visited):
            h.update(f"{sym}:{self.symbol_hashes[sym]}|".encode("utf-8"))
        return h.hexdigest()[:20]


def analyze_test_fingerprints(test_file: Path = TEST_FILE) -> Dict[str, str]:
    src = test_file.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(test_file))
    disk_cache: Dict[str, Any] = {}
    if GRAPH_CACHE_PATH.exists():
        try:
            disk_cache = json.loads(GRAPH_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            disk_cache = {}
    graph_cache: Dict[Path, _ModuleSymbolGraph] = {}
    cache_dirty = False

    def get_graph(p: Path) -> _ModuleSymbolGraph:
        nonlocal cache_dirty
        if p not in graph_cache:
            key = p.as_posix()
            g = _ModuleSymbolGraph(p, cached_entry=disk_cache.get(key))
            graph_cache[p] = g
            if g.rebuilt:
                disk_cache[key] = g.to_cache_dict()
                cache_dirty = True
        return graph_cache[p]

    # Map top-level imports in test_core_pipeline.py so tests using them are tracked accurately
    top_symbol_imports: Dict[str, Tuple[Path, str]] = {}
    top_module_imports: Dict[str, Path] = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            mp = _resolve_module_path(node.module)
            if mp:
                for alias in node.names:
                    local_name = alias.asname or alias.name
                    top_symbol_imports[local_name] = (mp, alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                mp = _resolve_module_path(alias.name)
                if mp:
                    local_name = alias.asname or alias.name.split(".")[0]
                    top_module_imports[local_name] = mp

    fingerprints: Dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            h = hashlib.sha256()
            h.update(b"v2_symbol_closure:")
            h.update(ast.dump(node).encode("utf-8"))

            mod_symbols: Dict[Path, Set[str]] = {}
            full_file_deps: Set[Path] = set()
            used_names: Set[str] = set()

            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    used_names.add(sub.id)
                elif isinstance(sub, ast.ImportFrom) and sub.module:
                    mp = _resolve_module_path(sub.module)
                    if mp:
                        for alias in sub.names:
                            if alias.name == "*":
                                full_file_deps.add(mp)
                            else:
                                mod_symbols.setdefault(mp, set()).add(alias.name)
                elif isinstance(sub, ast.Import):
                    for alias in sub.names:
                        mp = _resolve_module_path(alias.name)
                        if mp:
                            full_file_deps.add(mp)

            for nm in used_names:
                if nm in top_symbol_imports:
                    mp, orig = top_symbol_imports[nm]
                    if orig == "*":
                        full_file_deps.add(mp)
                    else:
                        mod_symbols.setdefault(mp, set()).add(orig)
                elif nm in top_module_imports:
                    full_file_deps.add(top_module_imports[nm])

            for mp in sorted(full_file_deps):
                g = get_graph(mp)
                h.update(f"FULL:{mp.as_posix()}:{g.file_hash}|".encode("utf-8"))

            for mp in sorted(mod_symbols):
                if mp in full_file_deps:
                    continue
                g = get_graph(mp)
                digest = g.closure_digest(mod_symbols[mp])
                h.update(f"SYM:{mp.as_posix()}:{digest}|".encode("utf-8"))

            fingerprints[node.name] = h.hexdigest()[:20]
    if cache_dirty:
        GRAPH_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        GRAPH_CACHE_PATH.write_text(json.dumps(disk_cache), encoding="utf-8")
    return fingerprints


def _run_tests_in_process(test_names: List[str], test_file: Path = TEST_FILE) -> Tuple[int, List[Dict[str, Any]]]:
    """Run woken tests directly inside this Python process (zero pytest subprocess overhead)."""
    if str(L1_DIR) not in sys.path:
        sys.path.insert(0, str(L1_DIR))
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))

    spec = importlib.util.spec_from_file_location("_elysia_test_suite_inproc", str(test_file))
    if spec is None or spec.loader is None:
        return 1, [{"name": "_loader", "passed": False, "error": f"Cannot load {test_file}"}]
    tmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tmod)

    results: List[Dict[str, Any]] = []
    failed = 0
    for name in test_names:
        fn = getattr(tmod, name, None)
        t0 = time.perf_counter()
        if not callable(fn):
            failed += 1
            results.append({"name": name, "passed": False, "elapsed_ms": 0.0, "error": "not_found"})
            continue
        try:
            fn()
            results.append({
                "name": name,
                "passed": True,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            })
        except Exception as exc:
            failed += 1
            results.append({
                "name": name,
                "passed": False,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-500:],
            })
    return (0 if failed == 0 else 1), results


def run_rotor_tests(force_full: bool = False, use_pytest: bool = False) -> Dict[str, Any]:
    t0 = time.perf_counter()
    current_fps = analyze_test_fingerprints()
    t_ast = time.perf_counter()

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
    per_test: List[Dict[str, Any]] = []
    if to_run:
        if use_pytest:
            expr = " or ".join(to_run)
            cmd = [sys.executable, "-m", "pytest", str(TEST_FILE), "-k", expr, "-q"]
            res = subprocess.run(cmd, cwd=str(ROOT_DIR))
            exit_code = res.returncode
        else:
            exit_code, per_test = _run_tests_in_process(to_run)

        if exit_code == 0:
            for name in to_run:
                ledger[name] = current_fps[name]
            LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
            LEDGER_PATH.write_text(json.dumps(ledger, indent=2), encoding="utf-8")

    elapsed_s = round(time.perf_counter() - t0, 3)
    out: Dict[str, Any] = {
        "exit_code": exit_code,
        "granularity": "symbol_ast_causal_closure",
        "execution_mode": "pytest_subprocess" if use_pytest else "direct_in_process",
        "total_tests": len(current_fps),
        "folded_static_ice": len(folded),
        "woken_executed": len(to_run),
        "woken_names": to_run[:10],
        "ast_analysis_ms": round((t_ast - t0) * 1000.0, 2),
        "elapsed_s": elapsed_s,
    }
    if per_test:
        out["per_test_ms"] = [{r["name"]: r.get("elapsed_ms", 0.0)} for r in per_test[:10]]
        if exit_code != 0:
            out["failures"] = [r for r in per_test if not r.get("passed")]
    return out


def run_resident_daemon_benchmark(test_names: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Boots Elysia's living resident CUDA daemon ONCE, then runs woken cognitive/HW
    tests directly inside her warm RAM + GTX 1060 VRAM without ever reloading torch/CUDA.
    """
    names = test_names or ["test_code_to_hardware_engineering_knowledge_and_proof"]
    t_boot0 = time.perf_counter()
    proc = subprocess.Popen(
        [sys.executable, str(CORE_SCRIPT), "--daemon"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(ROOT_DIR),
    )
    try:
        assert proc.stdout is not None and proc.stdin is not None
        ready_line = proc.stdout.readline().strip()
        ready_msg = json.loads(ready_line) if ready_line else {}
        boot_ms = round((time.perf_counter() - t_boot0) * 1000.0, 2)

        # Warm cycle 1 (loads test module into resident RAM)
        req = json.dumps({"op": "eval_tests", "test_file": str(TEST_FILE), "test_names": names}) + "\n"
        t1 = time.perf_counter()
        proc.stdin.write(req)
        proc.stdin.flush()
        r1 = json.loads(proc.stdout.readline().strip())
        warm1_ms = round((time.perf_counter() - t1) * 1000.0, 2)

        # Warm cycle 2 (living resident RAM + CUDA VRAM already hot)
        t2 = time.perf_counter()
        proc.stdin.write(req)
        proc.stdin.flush()
        r2 = json.loads(proc.stdout.readline().strip())
        warm2_ms = round((time.perf_counter() - t2) * 1000.0, 2)

        return {
            "device": ready_msg.get("device", "unknown"),
            "one_time_daemon_boot_ms": boot_ms,
            "warm_cycle_1_ms": warm1_ms,
            "warm_cycle_2_ms": warm2_ms,
            "cycle_1_result": r1,
            "cycle_2_result": r2,
        }
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    if "--resident-bench" in sys.argv:
        rep = run_resident_daemon_benchmark()
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        sys.exit(int(rep.get("cycle_2_result", {}).get("exit_code", 1)))
    full = "--full" in sys.argv
    use_pytest = "--pytest" in sys.argv
    rep = run_rotor_tests(force_full=full, use_pytest=use_pytest)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    sys.exit(int(rep["exit_code"]))
