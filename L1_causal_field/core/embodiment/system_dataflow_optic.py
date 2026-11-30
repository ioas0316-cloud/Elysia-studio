"""
Elysia Full-Stack Hardware <-> OS Scheduler <-> Compiler <-> Software Scale-Rotor Optic
=======================================================================================
Maps the live host machine across a single unified S4 -> S0 Scale-Rotor hierarchy:
  - S4 Hardware Substrate : CPU cores/load, RAM + PageCache, SSD/Disk capacity & I/O
  - S3 OS Kernel/Scheduler: Context switches, runnable queue, active process/thread tree
  - S2 Compiler & Codebase: Live runtimes (Python/Node/build tools) & active source graph
  - S1 Aperture & I/O     : Recent file/memory mutations + optional 6x12 monitor pixels
  - S0 Static Ice (0000)  : Quiescent idle reserve (zero wasted background loops)
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List


ROOT_DIR = Path(__file__).resolve().parents[3]


def _read_meminfo() -> Dict[str, float]:
    total_mb = 0.0
    avail_mb = 0.0
    cached_mb = 0.0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                total_mb = int(line.split()[1]) / 1024.0
            elif line.startswith("MemAvailable:"):
                avail_mb = int(line.split()[1]) / 1024.0
            elif line.startswith("Cached:"):
                cached_mb = int(line.split()[1]) / 1024.0
    except Exception:
        pass
    used_mb = max(0.0, total_mb - avail_mb)
    used_pct = (used_mb / total_mb * 100.0) if total_mb > 0 else 0.0
    return {
        "total_mb": round(total_mb, 1),
        "used_mb": round(used_mb, 1),
        "cached_mb": round(cached_mb, 1),
        "available_mb": round(avail_mb, 1),
        "used_pct": round(used_pct, 1),
    }


def _read_storage_ssd() -> Dict[str, Any]:
    usage = shutil.disk_usage(ROOT_DIR)
    total_gb = usage.total / (1024 ** 3)
    used_gb = usage.used / (1024 ** 3)
    free_gb = usage.free / (1024 ** 3)
    io_reads = 0
    io_writes = 0
    try:
        for ln in Path("/proc/diskstats").read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.split()
            if len(parts) >= 10 and not parts[2].startswith("loop"):
                io_reads += int(parts[3])
                io_writes += int(parts[7])
    except Exception:
        pass
    return {
        "total_gb": round(total_gb, 1),
        "used_gb": round(used_gb, 1),
        "free_gb": round(free_gb, 1),
        "used_pct": round((used_gb / total_gb * 100.0) if total_gb > 0 else 0.0, 1),
        "block_reads": io_reads,
        "block_writes": io_writes,
    }


def _read_scheduler_kernel() -> Dict[str, Any]:
    ctxt = 0
    procs_running = 1
    procs_blocked = 0
    try:
        for ln in Path("/proc/stat").read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.startswith("ctxt "):
                ctxt = int(ln.split()[1])
            elif ln.startswith("procs_running "):
                procs_running = int(ln.split()[1])
            elif ln.startswith("procs_blocked "):
                procs_blocked = int(ln.split()[1])
    except Exception:
        pass
    return {
        "os_family": platform.system(),
        "kernel_release": platform.release(),
        "context_switches": ctxt,
        "procs_running": procs_running,
        "procs_blocked": procs_blocked,
    }


def _read_loadavg() -> Dict[str, Any]:
    try:
        l1, l5, l15 = os.getloadavg()
        cpus = os.cpu_count() or 1
        return {
            "load_1m": round(l1, 2),
            "load_5m": round(l5, 2),
            "load_15m": round(l15, 2),
            "cpu_count": cpus,
            "utilization_ratio": round(min(1.0, l1 / max(1, cpus)), 3),
        }
    except Exception:
        return {"load_1m": 0.0, "load_5m": 0.0, "load_15m": 0.0, "cpu_count": 1, "utilization_ratio": 0.0}


def _scan_active_processes(limit: int = 8) -> List[Dict[str, Any]]:
    procs: List[Dict[str, Any]] = []
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid,pcpu,pmem,nlwp,comm", "--sort=-pcpu"],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        )
        lines = out.strip().splitlines()[1:]
        for ln in lines[:limit]:
            parts = ln.split(None, 4)
            if len(parts) == 5:
                procs.append(
                    {
                        "pid": int(parts[0]),
                        "cpu_pct": float(parts[1]),
                        "mem_pct": float(parts[2]),
                        "threads": int(parts[3]),
                        "command": parts[4].strip(),
                    }
                )
    except Exception:
        pass
    return procs


def _scan_compiler_and_codebase() -> Dict[str, Any]:
    node_ver = ""
    try:
        node_ver = subprocess.check_output(["node", "-v"], text=True, timeout=2).strip()
    except Exception:
        pass
    py_count = sum(1 for _ in (ROOT_DIR / "L1_causal_field").rglob("*.py")) if (ROOT_DIR / "L1_causal_field").exists() else 0
    js_count = sum(1 for _ in (ROOT_DIR / "L0_substrate" / "mva").rglob("*.js")) if (ROOT_DIR / "L0_substrate" / "mva").exists() else 0
    return {
        "python_runtime": platform.python_version(),
        "node_runtime": node_ver or "unknown",
        "py_modules": py_count,
        "js_modules": js_count,
    }


def _scan_recent_workspace_flows(limit: int = 6) -> List[Dict[str, Any]]:
    candidates: List[tuple[float, str, int]] = []
    scan_dirs = [
        ROOT_DIR / "L0_substrate" / "mva",
        ROOT_DIR / "L1_causal_field" / "core" / "orchestration",
        ROOT_DIR / "L1_causal_field" / "core" / "embodiment",
        ROOT_DIR / "data" / "open_sandbox",
    ]
    for base in scan_dirs:
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if not p.is_file():
                continue
            if "__pycache__" in p.parts or p.suffix in (".pyc",):
                continue
            try:
                st = p.stat()
                rel = str(p.relative_to(ROOT_DIR)).replace("\\", "/")
                candidates.append((st.st_mtime, rel, st.st_size))
            except Exception:
                continue
    candidates.sort(key=lambda x: x[0], reverse=True)
    now = time.time()
    out: List[Dict[str, Any]] = []
    for mtime, rel, size in candidates[:limit]:
        out.append(
            {
                "path": rel,
                "size_kb": round(size / 1024.0, 1),
                "age_sec": round(max(0.0, now - mtime), 1),
            }
        )
    return out


def observe_system_dataflow(has_screen_frame: bool = False) -> Dict[str, Any]:
    mem = _read_meminfo()
    cpu = _read_loadavg()
    ssd = _read_storage_ssd()
    sched = _read_scheduler_kernel()
    procs = _scan_active_processes(7)
    compiler = _scan_compiler_and_codebase()
    flows = _scan_recent_workspace_flows(6)

    top_proc_names = [f"{p['command']}({p['cpu_pct']}%/{p['threads']}T)" for p in procs[:3]]
    top_flow_paths = [f["path"].split("/")[-1] for f in flows[:3]]

    flux = round(min(1.0, 0.18 + cpu["utilization_ratio"] * 0.72), 3)
    order = round(max(0.15, 1.0 - (mem["used_pct"] / 100.0) * 0.55), 3)
    entropy = round(min(1.0, len(procs) / 16.0), 3)

    summary_ko = (
        f"하드웨어(SSD·메모리)→OS 스케줄러→컴파일·런타임→소프트웨어 데이터흐름을 단일 S4→S1 스케일 로터로 통합 관측했어. "
        f"S4 하드웨어 기저: CPU 부하 {cpu['load_1m']}/{cpu['cpu_count']}코어, RAM {mem['used_mb']}MB/{mem['total_mb']}MB(페이지캐시 {mem['cached_mb']}MB), 디스크/SSD {ssd['used_gb']}GB/{ssd['total_gb']}GB({ssd['used_pct']}%). "
        f"S3 OS 스케줄러({sched['os_family']}): 실행큐 {sched['procs_running']}개, 상위 프로세스 {', '.join(top_proc_names) or '유휴'}. "
        f"S2 컴파일·코드 계층: Python {compiler['python_runtime']}({compiler['py_modules']}모듈) · Node {compiler['node_runtime']}({compiler['js_modules']}모듈), 최근 변동 {', '.join(top_flow_paths) or '정적'}."
    )
    if has_screen_frame:
        summary_ko += " 여기에 실제 모니터·실행창 픽셀까지 6×12 광학 망막으로 결합해 하드웨어·OS·시각 화면을 하나의 통합 인과장으로 엮었어."
    else:
        summary_ko += " (현재 이 샌드박스 컨테이너에서는 Linux 커널·SSD·프로세스·코드 계층을 직접 읽고, 사용자의 로컬 모니터·창 픽셀은 브라우저 일회성 시야 허가를 통해 결합하는 경계를 명확히 지키고 있어.)"

    return {
        "status": "ok",
        "ts": round(time.time(), 2),
        "s4_macro_compute": {"cpu": cpu, "memory": mem, "storage_ssd": ssd},
        "s3_scheduler_kernel": sched,
        "s3_meso_processes": procs,
        "s2_compiler_codebase": compiler,
        "s2_micro_dataflows": flows,
        "chromatic_balance": {"flux": flux, "order": order, "entropy": entropy},
        "screen_frame_fused": bool(has_screen_frame),
        "summary_ko": summary_ko,
    }


def main() -> None:
    payload: Dict[str, Any] = {}
    if "--stdin" in sys.argv:
        raw = sys.stdin.read().strip()
        if raw:
            payload = json.loads(raw)
    out = observe_system_dataflow(has_screen_frame=bool(payload.get("has_screen_frame", False)))
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
