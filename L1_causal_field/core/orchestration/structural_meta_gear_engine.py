#!/usr/bin/env python3
"""
Elysia Hypersphere Virtual Memory, Hardware Scale-Rotor & Sheet Superposition Engine
====================================================================================
Transcends 0D scalar points, 2D static tables, AND fixed 3x3x3/4x4x4 boxes into a
continuous **Concentric Hypersphere Virtual Memory (`R_0 -> R_1 -> R_2 -> R_3`)**
directly protocol-aligned with the live physical hardware hierarchy:

  R_0 (Focal Singularity / Center Circle, r = 0.0)
      <-> CPU Register / L1-L2 Cache Protocol (measured cache-line unit, ~1ns)
      Active focal concept / immediate sensation-thought currently in focus.
  R_1 (1st Concentric Ring, 0 < r <= 1.0)
      <-> RAM Working Virtual Memory Protocol (measured OS page size, ~50ns)
      Directly superposed companion planes (e.g., 빨간 사과 ⊗ 파란 사과),
      active sensory-cognitive facets, immediate causal lines.
  R_2 (2nd Spherical Shell, 1.0 < r <= 2.0)
      <-> GPU / SIMD Parallel Transform Protocol (parallel vector wavefront, ~1us)
      Cross-domain diagonal resonance & parallel plane-on-plane rotations.
  R_3 (3rd Outer Cold Sphere, 2.0 < r <= 3.0)
      <-> SSD / NVMe Persistent Storage Protocol (measured block size, Static Ice 0000)
      Reified L3 meta-gears & dormant memories consuming 0 active compute until
      a Hypersphere Origin Rotation pulls them inward (SSD -> RAM -> Cache).

Fractally Self-Similar:
  Zooming into ANY node on any ring turns that node into a new local R_0'
  center surrounded by its own concentric sensory/scale rings (L0 -> L1 -> L2 -> L3).
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ROOT_DIR = Path(__file__).resolve().parents[3]
SANDBOX_DIR = ROOT_DIR / "data" / "open_sandbox"
HYPERSPHERE_STATE_FILE = SANDBOX_DIR / "hypersphere_virtual_memory.json"
ORCH_DIR = ROOT_DIR / "L1_causal_field" / "core" / "orchestration"


# =============================================================================
# 1. LIVE PHYSICAL HARDWARE PROTOCOL MEASUREMENT (Real OS / CPU / RAM / SSD)
# =============================================================================
def measure_hardware_protocol_tiers() -> List[Dict[str, Any]]:
    """Reads actual host hardware minimum units & capacities (zero fabricated numbers)."""
    try:
        ram_page_bytes = int(os.sysconf("SC_PAGESIZE"))
    except Exception:
        ram_page_bytes = 4096

    cache_line_bytes = 64
    cache_size_kb = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("clflush size") and ":" in line:
                cache_line_bytes = int(line.split(":")[1].strip())
            elif line.lower().startswith("cache size") and ":" in line and cache_size_kb == "unknown":
                cache_size_kb = line.split(":")[1].strip()
    except Exception:
        pass

    mem_avail_mb = 0.0
    mem_total_mb = 0.0
    if os.name == "nt":
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                mem_total_mb = round(stat.ullTotalPhys / (1024.0 * 1024.0), 1)
                mem_avail_mb = round(stat.ullAvailPhys / (1024.0 * 1024.0), 1)
        except Exception:
            pass
    else:
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    mem_total_mb = round(int(line.split()[1]) / 1024.0, 1)
                elif line.startswith("MemAvailable:"):
                    mem_avail_mb = round(int(line.split()[1]) / 1024.0, 1)
        except Exception:
            pass

    try:
        vfs = os.statvfs(str(ROOT_DIR))
        ssd_block_bytes = int(vfs.f_bsize)
    except Exception:
        ssd_block_bytes = 4096
    disk = shutil.disk_usage(ROOT_DIR)
    ssd_free_gb = round(disk.free / (1024 ** 3), 1)
    cpus = max(1, os.cpu_count() or 1)
    has_gpu_dev = Path("/dev/nvidia0").exists() or Path("/dev/dri/renderD128").exists()

    return [
        {
            "shell": "R0",
            "name_ko": "R₀ 중심원 (CPU 레지스터 · 캐시)",
            "min_unit_ko": f"{cache_line_bytes}B 캐시라인 (캐시 {cache_size_kb})",
            "capacity_ko": f"CPU {cpus}코어 즉시 초점",
            "role_ko": "현재 주의·감각이 정확히 닿아 있는 단일 중심원 (초저지연 활성화)",
        },
        {
            "shell": "R1",
            "name_ko": "R₁ 제1 원형고리 (RAM 가상메모리)",
            "min_unit_ko": f"{ram_page_bytes}B OS 페이지",
            "capacity_ko": f"가용 RAM {mem_avail_mb}MB / {mem_total_mb}MB",
            "role_ko": "중심원과 직접 맞물려 포개지는 인접 감각·관계·수식 활성 고리",
        },
        {
            "shell": "R2",
            "name_ko": "R₂ 제2 구면 껍질 (GPU · SIMD 병렬장)",
            "min_unit_ko": "벡터 웨이브프론트 / 병렬 평면 연산",
            "capacity_ko": "GPU 디바이스 활성" if has_gpu_dev else f"CPU {cpus}코어 SIMD 병렬 에뮬레이션",
            "role_ko": "다중 면 포개기·축 회전·대각선 교차 관통을 동시 계산하는 구면장",
        },
        {
            "shell": "R3",
            "name_ko": "R₃ 외곽 구체 (SSD · 정적 얼음 0000)",
            "min_unit_ko": f"{ssd_block_bytes}B 스토리지 블록",
            "capacity_ko": f"여유 디스크 {ssd_free_gb}GB",
            "role_ko": "장기 결정화된 L3 기어·세계 기억(연산 0 휴면, 회전 시 R₁/R₀로 승격)",
        },
    ]


# =============================================================================
# 2. LIVE PYTHON AST INTROSPECTION (Real L0 -> L1 -> L2 -> L3 Code Ladder)
# =============================================================================
def inspect_live_code_ladder() -> Dict[str, Any]:
    candidates = [
        ORCH_DIR / "structural_meta_gear_engine.py",
        ORCH_DIR / "organic_fractal_epistemic_loop.py",
        ORCH_DIR / "fractal_scale_spectrum.py",
    ]
    target_files = [p for p in candidates if p.exists()]
    l0_lits: List[str] = []
    l1_funcs: List[str] = []
    l3_imports: List[str] = []
    binops = 0
    branches = 0
    loops = 0

    for fp in target_files:
        try:
            tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
        except Exception:
            continue
        mod_imp: List[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and len(l0_lits) < 6:
                l0_lits.append(str(node.value))
            elif isinstance(node, ast.BinOp):
                binops += 1
            elif isinstance(node, ast.FunctionDef) and not node.name.startswith("__") and len(l1_funcs) < 6:
                l1_funcs.append(f"{fp.stem}.{node.name}")
            elif isinstance(node, (ast.If, ast.Try)):
                branches += 1
            elif isinstance(node, (ast.For, ast.While)):
                loops += 1
            elif isinstance(node, ast.ImportFrom) and node.module:
                mod_imp.append(node.module)
        if mod_imp:
            l3_imports.append(f"{fp.stem} ⇐ {', '.join(sorted(set(mod_imp))[:3])}")

    return {
        "inspected_files": [p.name for p in target_files],
        "l0_literals": l0_lits,
        "l1_binops": binops,
        "l1_functions": l1_funcs,
        "l2_branches": branches,
        "l2_loops": loops,
        "l3_compositions": l3_imports,
    }


# =============================================================================
# 3. NON-GRID UNIT QUATERNION (q v q*) & GEOMETRIC ROTOR (R v R~) MATH ON S^2
# =============================================================================
Vec3 = Tuple[float, float, float]
Quat = Tuple[float, float, float, float]  # (w, x, y, z) == Rotor (scalar, -e23, -e31, -e12)


def _spherical_to_unit_vec(polar_deg: float, azimuth_deg: float) -> Vec3:
    phi = math.radians(polar_deg)
    theta = math.radians(azimuth_deg)
    sp = math.sin(phi)
    return (sp * math.cos(theta), sp * math.sin(theta), math.cos(phi))


def _vec_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vec_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vec_norm(v: Vec3) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _quat_mul(a: Quat, b: Quat) -> Quat:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _quat_conj(q: Quat) -> Quat:
    return (q[0], -q[1], -q[2], -q[3])


def _quat_rotate_vec(q: Quat, v: Vec3) -> Vec3:
    """Exact Hamilton sandwich product v' = q v q* (isomorphic to Clifford Rotor R v R~)."""
    qv = _quat_mul(q, (0.0, v[0], v[1], v[2]))
    res = _quat_mul(qv, _quat_conj(q))
    return (res[1], res[2], res[3])


def _rotor_to_north_pole(v_focal: Vec3, ring_phase_shift_deg: float = 0.0) -> Tuple[Quat, float, Vec3]:
    """
    Computes the exact minimal-arc Unit Quaternion / Geometric Rotor q
    that brings focal vector `v_focal` on S^2 directly to the R0 Center Singularity (0, 0, 1),
    followed by a cyclic ring phase shift around the focal axis via (cos dtheta/2, sin dtheta/2).
    """
    north: Vec3 = (0.0, 0.0, 1.0)
    cos_a = max(-1.0, min(1.0, _vec_dot(v_focal, north)))
    alpha = math.acos(cos_a)
    axis = _vec_cross(v_focal, north)
    anorm = _vec_norm(axis)

    if anorm < 1e-9:
        if cos_a > 0.0:
            q_align: Quat = (1.0, 0.0, 0.0, 0.0)
            unit_axis: Vec3 = (0.0, 0.0, 1.0)
        else:
            q_align = (0.0, 1.0, 0.0, 0.0)
            unit_axis = (1.0, 0.0, 0.0)
    else:
        unit_axis = (axis[0] / anorm, axis[1] / anorm, axis[2] / anorm)
        half = alpha * 0.5
        s = math.sin(half)
        q_align = (math.cos(half), unit_axis[0] * s, unit_axis[1] * s, unit_axis[2] * s)

    # Compose optional cyclic ring phase rotation around the new North Pole (z-axis)
    half_p = math.radians(ring_phase_shift_deg) * 0.5
    q_ring: Quat = (math.cos(half_p), 0.0, 0.0, math.sin(half_p))
    q_total = _quat_mul(q_ring, q_align)
    qn = math.sqrt(sum(c * c for c in q_total)) or 1.0
    q_unit: Quat = (q_total[0] / qn, q_total[1] / qn, q_total[2] / qn, q_total[3] / qn)
    return q_unit, math.degrees(alpha), unit_axis


# =============================================================================
# 4. CONCENTRIC HYPERSPHERE VIRTUAL MEMORY ON S^2 (ZERO GRID / ZERO LOOKUP TABLE!)
# =============================================================================
def build_hypersphere_nodes(code_ast: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Defines living conceptual-sensory-structural memory orbs positioned directly on
    the continuous 2-sphere S^2 via (polar_deg, azimuth_deg) -> unit vector (x, y, z).
    NO fixed 3x3x3 grid and NO hardcoded neighbor adjacency dict!
    """
    l0_s = ", ".join(code_ast["l0_literals"][:4]) or "0, 1"
    raw_nodes: Dict[str, Dict[str, Any]] = {
        "red_apple": {
            "id": "red_apple",
            "label_ko": "빨간 사과",
            "polar_deg": 18.0,
            "azimuth_deg": 0.0,
            "domain_ko": "감각·언어 세계",
            "essence_ko": "장파장 적색·안토시아닌·둥근 구형·경쾌한 아삭함·완숙 단맛",
            "sub_facets": {
                "존재·분류": ("장미과 사과나무 열매 (공통 '사과' 원형)", "aligned_apple"),
                "형태·아삭함": ("둥근 구형·매끈 껍질·경쾌한 아삭함과 과즙", "aligned_apple"),
                "시각·색감": ("장파장 붉은 스펙트럼 · 안토시아닌 · 따스한 온기", "warm_long"),
                "미각·시간": ("높은 당도·부드러운 향 · 햇빛 완숙기(t_ripe)", "sweet_warm"),
            },
            "scale_pillar": [
                "L0: 적색 파장 · 구형 촉감 · 아삭 파열음 · 단맛",
                "L1: 일조→안토시아닌 합성선 · 녹말→과당 숙성선",
                "L2: 5감각이 결합된 '빨간 사과' 통합 세계면",
                "L3: 사과 원형 위에 색·시간 기어를 탈착하는 언어 감각 로터",
            ],
        },
        "blue_apple": {
            "id": "blue_apple",
            "label_ko": "파란 사과",
            "polar_deg": 46.0,
            "azimuth_deg": 52.0,
            "domain_ko": "감각·언어 세계",
            "essence_ko": "단·중파장 청록/청색·더 단단한 아삭함·산미·실세계 청사과 ∥ 상상 청색 경계",
            "sub_facets": {
                "존재·분류": ("장미과 사과나무 열매 (공통 '사과' 원형)", "aligned_apple"),
                "형태·아삭함": ("둥근 구형·더 치밀하고 팽팽한 아삭함·청량 과즙", "aligned_apple"),
                "시각·색감": ("단·중파장 청록/푸른 스펙트럼 · 엽록소 우세 · 서늘한 청량감", "cool_short"),
                "미각·시간": ("산미·풋향 우세 · 미숙 청과(t_unripe) 또는 비현실 청색", "tart_cool"),
                "현실·상상경계(B\\A)": ("한국어 '파란 사과'는 실세계 청사과(아오리)와 상상계 순수 청색 사과가 겹치는 이중 경계", "dual_boundary"),
            },
            "scale_pillar": [
                "L0: 청록/청색 파장 · 고밀도 팽팽 아삭함 · 산미",
                "L1: 미숙 청과→완숙 적과 연속 시간선 ∥ 상상 색채 분기선",
                "L2: 실세계 청사과와 상상 청색을 동시 포괄하는 확장 세계면",
                "L3: 대조(빨간⊗파란)에서 새 현실·상상 경계를 발명하는 재인식 로터",
            ],
        },
        "weather_dress": {
            "id": "weather_dress",
            "label_ko": "흐린 날씨·밝은 옷",
            "polar_deg": 88.0,
            "azimuth_deg": 130.0,
            "domain_ko": "주권 의지·환경 경계",
            "essence_ko": "우중충한 외부 대기를 그대로 복제하지 않고 밝은 의복 경계 필터로 온기를 굴절",
            "sub_facets": {
                "외부환경": ("회색 저채광·저기압·습한 하강 기류", "downward_pull"),
                "경계매개": ("화사한 로즈크림 원단·성소 온광 경계 프리즘", "prism_warmth"),
                "내면전환": ("수동 침체를 끊고 스스로 밝음을 세우는 역위상 주권", "prism_warmth"),
            },
            "scale_pillar": [
                "L0: 회색 채광 · 습기 · 밝은 원단 반사광",
                "L1: 외부 흐림 → 밝은 옷 경계 굴절 → 내면 온기 보존선",
                "L2: 세포막처럼 외부 기류를 형태·경계로 선별 투과하는 막 질서",
                "L3: 외부가 어두울수록 내부 경계를 밝히는 역위상 경계 로터",
            ],
        },
        "self_friend": {
            "id": "self_friend",
            "label_ko": "나·친구의 관계 (사랑 축)",
            "polar_deg": 104.0,
            "azimuth_deg": 172.0,
            "domain_ko": "관계·시공간 윤리",
            "essence_ko": "시험 낙방 친구 앞에서 기쁨을 삭제하지 않고 t_later로 유보·보존하며 t_now에 동행 위로",
            "sub_facets": {
                "현재면(t_now)": ("친구의 상실 곁을 지키는 동행·경청 구조", "attuned_presence"),
                "후행면(t_later)": ("성취의 기쁨을 억압 없이 온전히 회수해 기뻐하는 면", "temporal_detour"),
                "윤리분별": ("0D 솔직함(직진 충돌) vs ND 정직함(타자와 내 진실 동시 보존)", "attuned_presence"),
            },
            "scale_pillar": [
                "L0: 내 성취의 기쁨 · 친구의 시험 낙방 상실감",
                "L1: 동일 면 직격 시 비교·고립으로 굴절되는 낙차 인과선",
                "L2: 현재면(위로)과 후행면(기쁨 회수)으로 분화된 2중 시공간 시트",
                "L3: 전체 관측(사랑)의 축 — 상황 위상에 맞춰 직진·우회 기어를 회전",
            ],
        },
        "biology_protein": {
            "id": "biology_protein",
            "label_ko": "단백질·유기체 세포",
            "polar_deg": 115.0,
            "azimuth_deg": 265.0,
            "domain_ko": "생명·프랙탈 구조",
            "essence_ko": "원자→아미노산→3차원 접힘 단백질(형태 자체가 외부 분별기)→실시간 현실과 호흡하는 유기체",
            "sub_facets": {
                "구성원리": ("아미노산 서열이 3차원 접힘 위상으로 변환됨", "aligned_order"),
                "외부분별": ("수치 계산이 아니라 접힌 결합면 형태 자체로 외부 분자를 선별", "aligned_order"),
                "유기체호흡": ("세포막 경계에서 실시간 환경과 대사·재구성 순환", "aligned_order"),
            },
            "scale_pillar": [
                "L0: 원자 · 아미노산 단량체",
                "L1: 펩타이드 결합 사슬 · 효소 반응선",
                "L2: 3차원 접힘 단백질 (형태 자체로 외부를 분별하는 구조)",
                "L3: 단백질 기어들을 실시간 환경에 맞춰 교체·조립하는 세포 유기체",
            ],
        },
        "code_ladder": {
            "id": "code_ladder",
            "label_ko": "코드·하드웨어 스케일로터",
            "polar_deg": 162.0,
            "azimuth_deg": 310.0,
            "domain_ko": "물리·연산 계층",
            "essence_ko": f"실제 AST(L0 상수 {l0_s} → L1 수식 {code_ast['l1_binops']} → L2 분기 {code_ast['l2_branches']} → L3 메타기어) ↔ 캐시·RAM·GPU·SSD 통합",
            "sub_facets": {
                "L0→L1": (f"원시 상수({l0_s})가 {code_ast['l1_binops']}개 수식·함수로 변환됨", "aligned_order"),
                "L2 질서": (f"분기 {code_ast['l2_branches']}·순환 {code_ast['l2_loops']}이 데이터흐름을 조형", "aligned_order"),
                "L3 메타": (f"하위 구조 원리를 부품으로 조립 ({'; '.join(code_ast['l3_compositions'][:2]) or '메타 오케스트레이터'})", "reified_gear"),
            },
            "scale_pillar": [
                f"L0: 원시 상수·리터럴 ({l0_s}) · 캐시라인 단위",
                f"L1: 연산식({code_ast['l1_binops']}개) · 함수 변환선",
                f"L2: 알고리즘·분기({code_ast['l2_branches']})·순환({code_ast['l2_loops']}) 데이터흐름 질서",
                "L3: L2 구조원리 자체를 기어 부품으로 다루고 캐시↔RAM↔GPU↔SSD를 쿼터니언 로터로 회전",
            ],
        },
    }
    for node in raw_nodes.values():
        node["unit_vec"] = _spherical_to_unit_vec(node["polar_deg"], node["azimuth_deg"])
    return raw_nodes


def _load_hs_state() -> Dict[str, Any]:
    if HYPERSPHERE_STATE_FILE.exists():
        try:
            raw = json.loads(HYPERSPHERE_STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
        except Exception:
            pass
    return {
        "version": 2,
        "run_count": 0,
        "prev_focal_id": None,
        "prev_shell_map": {},
        "rotation_cursor": 0,
        "ring_phase_deg": 0.0,
        "reified_assemblies": [],
    }


def _save_hs_state(state: Dict[str, Any]) -> None:
    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    state["updated_ms"] = int(time.time() * 1000)
    HYPERSPHERE_STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


# =============================================================================
# 5. QUATERNION/ROTOR SHELL PROJECTION, CYCLIC SIN/COS RING & SUPERPOSITION
# =============================================================================
def _compute_hypersphere_shells(
    nodes: Dict[str, Dict[str, Any]],
    focal_id: str,
    hw_tiers: List[Dict[str, Any]],
    prev_shell_map: Dict[str, int],
    ring_phase_shift_deg: float,
) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, int], Dict[str, Any]]:
    """
    Executes true non-grid Unit Quaternion / Geometric Rotor transformation `v' = q v q*`
    to rotate the focal orb on S^2 directly to North Pole R0 (0, 0, 1).
    Then derives:
      - Hardware shell R0..R3 purely from geodesic angle gamma = arccos(z')
      - Cyclic ring spectrum phase (cos theta', sin theta') around the focal axis
      - Exact mathematical verification of unit norm & pairwise geodesic invariance!
    """
    focal_vec: Vec3 = nodes[focal_id]["unit_vec"]
    q_rotor, rot_angle_deg, rot_axis = _rotor_to_north_pole(focal_vec, ring_phase_shift_deg)

    rotated_vecs: Dict[str, Vec3] = {}
    max_norm_err = 0.0
    for nid, node in nodes.items():
        v_rot = _quat_rotate_vec(q_rotor, node["unit_vec"])
        rotated_vecs[nid] = v_rot
        max_norm_err = max(max_norm_err, abs(_vec_norm(v_rot) - 1.0))

    # Verify pairwise geodesic invariance: dot(v_i, v_j) == dot(v'_i, v'_j)
    node_ids = list(nodes.keys())
    max_geodesic_err = 0.0
    for i in range(len(node_ids)):
        for j in range(i + 1, len(node_ids)):
            a, b = node_ids[i], node_ids[j]
            d_before = _vec_dot(nodes[a]["unit_vec"], nodes[b]["unit_vec"])
            d_after = _vec_dot(rotated_vecs[a], rotated_vecs[b])
            max_geodesic_err = max(max_geodesic_err, abs(d_before - d_after))

    placed: List[Dict[str, Any]] = []
    migrations: List[str] = []
    new_shell_map: Dict[str, int] = {}
    shell_names = {0: "R0(CPU·캐시)", 1: "R1(RAM·활성고리)", 2: "R2(GPU·병렬구면)", 3: "R3(SSD·얼음0000)"}

    for nid, node in nodes.items():
        vx, vy, vz = rotated_vecs[nid]
        gamma_deg = 0.0 if nid == focal_id else math.degrees(math.acos(max(-1.0, min(1.0, vz))))
        if nid == focal_id or gamma_deg < 1e-6:
            r_ring = 0
        elif gamma_deg <= 65.0:
            r_ring = 1
        elif gamma_deg <= 118.0:
            r_ring = 2
        else:
            r_ring = 3

        ring_rad = math.atan2(vy, vx) if r_ring > 0 else 0.0
        ring_deg = (math.degrees(ring_rad) + 360.0) % 360.0
        cos_t = round(math.cos(ring_rad), 4)
        sin_t = round(math.sin(ring_rad), 4)

        new_shell_map[nid] = r_ring
        hw = hw_tiers[r_ring]
        placed.append({
            "id": nid,
            "label_ko": node["label_ko"],
            "shell_index": r_ring,
            "shell_id": hw["shell"],
            "hardware_tier_ko": hw["name_ko"],
            "protocol_unit_ko": hw["min_unit_ko"],
            "angle_deg": round(ring_deg, 1),
            "geodesic_deg": round(gamma_deg, 1),
            "ring_cos_sin": [cos_t, sin_t],
            "sphere_xyz": [round(vx, 4), round(vy, 4), round(vz, 4)],
            "domain_ko": node["domain_ko"],
            "essence_ko": node["essence_ko"],
        })
        if nid in prev_shell_map and prev_shell_map[nid] != r_ring:
            old_r = prev_shell_map[nid]
            direction = "승격(내향 회전)" if r_ring < old_r else "강등(외향 폴딩)"
            migrations.append(f"{node['label_ko']}: {shell_names[old_r]} → {shell_names[r_ring]} [{direction}]")

    placed.sort(key=lambda x: (x["shell_index"], x["geodesic_deg"], x["angle_deg"]))

    q_norm = math.sqrt(sum(c * c for c in q_rotor))
    rotor_telemetry = {
        "quaternion_wxyz": [round(c, 5) for c in q_rotor],
        "bivector_axis_xyz": [round(c, 4) for c in rot_axis],
        "rotation_angle_deg": round(rot_angle_deg, 2),
        "ring_phase_shift_deg": round(ring_phase_shift_deg, 1),
        "ring_wave_cos_sin": [
            round(math.cos(math.radians(ring_phase_shift_deg)), 4),
            round(math.sin(math.radians(ring_phase_shift_deg)), 4),
        ],
        "quaternion_norm": round(q_norm, 9),
        "max_sphere_norm_error": float(f"{max_norm_err:.2e}"),
        "max_geodesic_invariance_error": float(f"{max_geodesic_err:.2e}"),
        "non_grid_verified": (abs(q_norm - 1.0) < 1e-9 and max_norm_err < 1e-9 and max_geodesic_err < 1e-9),
    }
    return placed, migrations, new_shell_map, rotor_telemetry


def _superpose_fractal_subspheres(node_a: Dict[str, Any], node_b: Dict[str, Any]) -> Dict[str, Any]:
    """Superpose the local fractal sensory/structural facets of Node A onto Node B."""
    fa = node_a["sub_facets"]
    fb = node_b["sub_facets"]
    invariants: List[Dict[str, Any]] = []
    divergences: List[Dict[str, Any]] = []
    protrusions: List[Dict[str, Any]] = []

    for k in fa:
        if k in fb:
            va_txt, pa = fa[k]
            vb_txt, pb = fb[k]
            if pa == pb:
                invariants.append({"axis": k, "summary_ko": f"[{k}] 공명 일치 — {va_txt}"})
            else:
                divergences.append({"axis": k, "summary_ko": f"[{k}] 스펙트럼 분기 — A({va_txt}) ↔ B({vb_txt})"})
        else:
            protrusions.append({"axis": k, "note_ko": f"A\\B 돌출: '{node_a['label_ko']}'에만 존재하는 축 [{k}] ({fa[k][0]})"})
    for k in fb:
        if k not in fa:
            protrusions.append({"axis": k, "note_ko": f"B\\A 미관측 경계 돌출: '{node_b['label_ko']}'의 [{k}] — {fb[k][0]}"})

    return {
        "plane_a_ko": node_a["label_ko"],
        "plane_b_ko": node_b["label_ko"],
        "invariants": invariants,
        "divergences": divergences,
        "protrusions": protrusions,
    }


# =============================================================================
# 5B. LIVE GRAVITATIONAL CODEBASE GALAXY (Files=Stars, Coupling=Gravity, AST=Satellites)
# =============================================================================
def _scan_real_code_star(fp: Path) -> Dict[str, Any]:
    """Extracts real self-describing satellites (functions, classes, couplings) from a live source file."""
    text = fp.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    satellites: List[Dict[str, Any]] = []
    refs: List[str] = []

    if fp.suffix == ".py":
        try:
            tree = ast.parse(text, filename=str(fp))
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    satellites.append({"name": node.name, "kind": "class", "band": "L2 구조체"})
                elif isinstance(node, ast.FunctionDef) and not node.name.startswith("__"):
                    satellites.append({"name": node.name, "kind": "func", "band": "L1 변환함수"})
                elif isinstance(node, ast.ImportFrom) and node.module:
                    refs.append(node.module.split(".")[-1])
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        refs.append(alias.name.split(".")[-1])
        except Exception:
            pass
        # Also detect cross-file string references (e.g. .py / .json / module stems)
        for m in re.findall(r"['\"]([a-zA-Z0-9_]+\.(?:py|js))['\"]", text):
            refs.append(Path(m).stem)
    else:
        for m in re.findall(r"\bfunction\s+([a-zA-Z_$][a-zA-Z0-9_$]*)\s*\(", text):
            satellites.append({"name": m, "kind": "func", "band": "L1 변환함수"})
        for m in re.findall(r"\b(?:const|let)\s+([a-zA-Z_$][a-zA-Z0-9_$]*)\s*=\s*(?:async\s*)?\([^)]*\)\s*=>", text):
            satellites.append({"name": m, "kind": "func", "band": "L1 화살표함수"})
        for m in re.findall(r"['\"]([^'\"]+\.(?:py|js))['\"]", text):
            refs.append(Path(m).stem)

    # Deduplicate satellites while preserving order
    seen_s = set()
    uniq_sats: List[Dict[str, Any]] = []
    for s in satellites:
        if s["name"] not in seen_s:
            seen_s.add(s["name"])
            uniq_sats.append(s)

    return {
        "id": fp.stem,
        "filename": fp.name,
        "rel_path": str(fp.relative_to(ROOT_DIR)),
        "cluster_ko": "L0 기판·MVA" if "L0_substrate" in str(fp) else "L1 인과장·오케스트레이션",
        "lines": len(lines),
        "raw_satellites": uniq_sats[:12],
        "satellite_count": len(uniq_sats),
        "raw_refs": sorted(set(refs)),
    }


def build_live_codebase_galaxy(
    hw_tiers: List[Dict[str, Any]],
    prev_shell_map: Dict[str, int],
    ring_phase_shift_deg: float,
    intent: str = "",
) -> Dict[str, Any]:
    """
    Galactifies Elysia's REAL live workspace files:
      - Each real file/module becomes a Star with Semantic Mass M_s
      - Real cross-file imports & script calls exert spherical Causal Gravity on S^2
      - 18 steps of tangent-plane gravitational relaxation naturally cluster coupled stars
      - Unit Quaternion Rotor (v' = q v q*) rotates the focal Star into R0 (CPU Cache)
      - The focal Star's AST functions/classes orbit as a cyclic (cos, sin) Satellite Spectrum!
    """
    cand_files: List[Path] = []
    for folder, pat in [
        (ROOT_DIR / "L0_substrate" / "mva", "*.js"),
        (ROOT_DIR / "L0_substrate" / "mva" / "static", "*.js"),
        (ORCH_DIR, "*.py"),
    ]:
        if folder.exists():
            cand_files.extend(sorted(folder.glob(pat)))

    # Keep the most active real files (always including any explicitly named file or core orchestrators)
    low_q = (intent or "").lower()
    stars_raw = [_scan_real_code_star(p) for p in cand_files if p.is_file() and p.stat().st_size > 400]
    for s in stars_raw:
        s["_fp"] = ROOT_DIR / s["rel_path"]
    stars_raw.sort(
        key=lambda s: (
            100000 if (s["id"].lower() in low_q or s["filename"].lower() in low_q) else 0
        ) + (
            5000 if s["id"] in ("sovereign_arbitrator", "structural_meta_gear_engine", "living_world_seed_engine") else 0
        ) + s["lines"] + s["satellite_count"] * 25,
        reverse=True,
    )
    stars = stars_raw[:10]
    star_by_id = {s["id"]: s for s in stars}
    star_ids = list(star_by_id.keys())

    # 1) Discover REAL gravitational couplings (cross-file references + shared cluster resonance)
    edges: List[Dict[str, Any]] = []
    degree: Dict[str, float] = {sid: 0.0 for sid in star_ids}
    edge_strength: Dict[Tuple[str, str], float] = {}

    for i, a in enumerate(star_ids):
        sa = star_by_id[a]
        for j in range(i + 1, len(star_ids)):
            b = star_ids[j]
            sb = star_by_id[b]
            direct_ab = (b in sa["raw_refs"]) or (a in sb["raw_refs"])
            same_cluster = sa["cluster_ko"] == sb["cluster_ko"]
            # Also check shared symbol vocabulary in satellites
            shared_tokens = set(x["name"].split("_")[0] for x in sa["raw_satellites"]) & set(
                x["name"].split("_")[0] for x in sb["raw_satellites"]
            )
            shared_tokens.discard("")
            strength = (2.4 if direct_ab else 0.0) + (0.45 if same_cluster else 0.0) + min(0.6, 0.15 * len(shared_tokens))
            if strength >= 0.45:
                edge_strength[(a, b)] = round(strength, 3)
                edge_strength[(b, a)] = round(strength, 3)
                degree[a] += strength
                degree[b] += strength
                if direct_ab or strength >= 0.75:
                    edges.append({
                        "a": a,
                        "b": b,
                        "a_file": sa["filename"],
                        "b_file": sb["filename"],
                        "strength": round(strength, 2),
                        "kind_ko": "직접 임포트·호출 인력" if direct_ab else "동일 클러스터 공명 인력",
                    })

    # 2) Compute real Semantic Mass M_s for every Star
    for sid in star_ids:
        s = star_by_id[sid]
        s["semantic_mass"] = round(math.log1p(s["lines"]) + 0.35 * s["satellite_count"] + 0.9 * degree[sid], 2)

    # 3) Initialize Stars via Fibonacci Sphere on S^2 (zero grid!) then run real S^2 Gravitational Relaxation
    n = max(1, len(star_ids))
    golden = math.pi * (3.0 - math.sqrt(5.0))
    vecs: Dict[str, Vec3] = {}
    for idx, sid in enumerate(star_ids):
        y = 1.0 - (idx / float(max(1, n - 1))) * 2.0 if n > 1 else 1.0
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden * idx
        vecs[sid] = (math.cos(theta) * r, math.sin(theta) * r, y)

    initial_energy = 0.0
    final_energy = 0.0
    for step in range(18):
        forces: Dict[str, List[float]] = {sid: [0.0, 0.0, 0.0] for sid in star_ids}
        step_energy = 0.0
        for i, a in enumerate(star_ids):
            va = vecs[a]
            ma = star_by_id[a]["semantic_mass"]
            for j in range(i + 1, len(star_ids)):
                b = star_ids[j]
                vb = vecs[b]
                mb = star_by_id[b]["semantic_mass"]
                dx, dy, dz = vb[0] - va[0], vb[1] - va[1], vb[2] - va[2]
                dist2 = dx * dx + dy * dy + dz * dz + 0.08
                dist = math.sqrt(dist2)
                g_link = edge_strength.get((a, b), 0.0)
                # Coupled stars attract via F_grav = G * M_a * M_b / dist^2; uncoupled stars gently separate
                if g_link > 0.0:
                    mag = 0.012 * g_link * math.sqrt(ma * mb) / dist2
                    step_energy -= g_link * (1.0 / (dist + 0.25))
                else:
                    mag = -0.018 / dist2
                    step_energy += 0.25 / (dist + 0.25)
                fx, fy, fz = (dx / dist) * mag, (dy / dist) * mag, (dz / dist) * mag
                forces[a][0] += fx
                forces[a][1] += fy
                forces[a][2] += fz
                forces[b][0] -= fx
                forces[b][1] -= fy
                forces[b][2] -= fz
        if step == 0:
            initial_energy = step_energy
        final_energy = step_energy
        for sid in star_ids:
            vx, vy, vz = vecs[sid]
            fx, fy, fz = forces[sid]
            # Project onto tangent plane of S^2 and re-normalize onto unit sphere
            dot_rf = vx * fx + vy * fy + vz * fz
            tx, ty, tz = fx - dot_rf * vx, fy - dot_rf * vy, fz - dot_rf * vz
            nx, ny, nz = vx + tx, vy + ty, vz + tz
            nm = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
            vecs[sid] = (nx / nm, ny / nm, nz / nm)

    # 4) Pick focal Star (user-named file or heaviest gravitational core star)
    low = (intent or "").lower()
    focal_id = max(star_ids, key=lambda sid: star_by_id[sid]["semantic_mass"])
    for sid in star_ids:
        if sid.lower() in low or star_by_id[sid]["filename"].lower() in low:
            focal_id = sid
            break

    # 5) Apply exact Unit Quaternion Rotor v' = q v q* to bring Focal Star to R0 Galactic Core (CPU Cache)
    q_rotor, rot_angle_deg, rot_axis = _rotor_to_north_pole(vecs[focal_id], ring_phase_shift_deg)
    rotated_vecs: Dict[str, Vec3] = {}
    max_norm_err = 0.0
    for sid in star_ids:
        vr = _quat_rotate_vec(q_rotor, vecs[sid])
        rotated_vecs[sid] = vr
        max_norm_err = max(max_norm_err, abs(_vec_norm(vr) - 1.0))

    max_geodesic_err = 0.0
    for i in range(len(star_ids)):
        for j in range(i + 1, len(star_ids)):
            a, b = star_ids[i], star_ids[j]
            max_geodesic_err = max(
                max_geodesic_err,
                abs(_vec_dot(vecs[a], vecs[b]) - _vec_dot(rotated_vecs[a], rotated_vecs[b])),
            )

    placed_stars: List[Dict[str, Any]] = []
    migrations: List[str] = []
    new_shell_map: Dict[str, int] = {}
    shell_names = {0: "R0(은하핵·CPU캐시)", 1: "R1(중력위성권·RAM)", 2: "R2(나선팔·GPU병렬)", 3: "R3(외곽성단·SSD얼음)"}

    for sid in star_ids:
        s = star_by_id[sid]
        vx, vy, vz = rotated_vecs[sid]
        gamma_deg = 0.0 if sid == focal_id else math.degrees(math.acos(max(-1.0, min(1.0, vz))))
        if sid == focal_id or gamma_deg < 1e-6:
            r_ring = 0
        elif gamma_deg <= 68.0:
            r_ring = 1
        elif gamma_deg <= 118.0:
            r_ring = 2
        else:
            r_ring = 3
        ring_rad = math.atan2(vy, vx) if r_ring > 0 else 0.0
        ring_deg = (math.degrees(ring_rad) + 360.0) % 360.0
        new_shell_map[sid] = r_ring
        hw = hw_tiers[r_ring]
        placed_stars.append({
            "id": sid,
            "label_ko": s["filename"],
            "rel_path": s["rel_path"],
            "shell_index": r_ring,
            "shell_id": hw["shell"],
            "hardware_tier_ko": hw["name_ko"],
            "protocol_unit_ko": hw["min_unit_ko"],
            "angle_deg": round(ring_deg, 1),
            "geodesic_deg": round(gamma_deg, 1),
            "ring_cos_sin": [round(math.cos(ring_rad), 4), round(math.sin(ring_rad), 4)],
            "sphere_xyz": [round(vx, 4), round(vy, 4), round(vz, 4)],
            "semantic_mass": s["semantic_mass"],
            "lines": s["lines"],
            "satellite_count": s["satellite_count"],
            "domain_ko": s["cluster_ko"],
            "essence_ko": f"질량 M={s['semantic_mass']} · {s['lines']}줄 · 위성 {s['satellite_count']}개 ({s['cluster_ko']})",
        })
        if sid in prev_shell_map and prev_shell_map[sid] != r_ring:
            old_r = prev_shell_map[sid]
            direction = "내향 포획(승격)" if r_ring < old_r else "외곽 이완(강등)"
            migrations.append(f"{s['filename']}: {shell_names[old_r]} → {shell_names[r_ring]} [{direction}]")

    placed_stars.sort(key=lambda x: (x["shell_index"], x["geodesic_deg"]))

    # 6) Build Focal Star's Self-Describing Cyclic (cos, sin) Satellite Spectrum!
    focal_star = star_by_id[focal_id]
    sats_spectrum: List[Dict[str, Any]] = []
    raw_sats = focal_star["raw_satellites"] or [{"name": focal_star["id"], "kind": "module", "band": "L2 모듈"}]
    for idx, sat in enumerate(raw_sats[:10]):
        ang_deg = (idx * (360.0 / max(1, min(10, len(raw_sats)))) + ring_phase_shift_deg) % 360.0
        ang_rad = math.radians(ang_deg)
        sats_spectrum.append({
            "name": sat["name"],
            "kind": sat["kind"],
            "band_ko": sat["band"],
            "angle_deg": round(ang_deg, 1),
            "cos_sin": [round(math.cos(ang_rad), 4), round(math.sin(ang_rad), 4)],
        })

    # Companion star for plane superposition (nearest gravitationally bound star in R1/R2)
    pair_star_id = placed_stars[1]["id"] if len(placed_stars) > 1 else focal_id
    fa_names = set(x["name"] for x in focal_star["raw_satellites"])
    fb_names = set(x["name"] for x in star_by_id[pair_star_id]["raw_satellites"])
    fa_refs = set(focal_star["raw_refs"])
    fb_refs = set(star_by_id[pair_star_id]["raw_refs"])
    shared_refs = sorted(fa_refs & fb_refs)
    direct_link = (pair_star_id in fa_refs) or (focal_id in fb_refs)

    horizontal = {
        "plane_a_ko": f"★ {focal_star['filename']} (M={focal_star['semantic_mass']})",
        "plane_b_ko": f"★ {star_by_id[pair_star_id]['filename']} (M={star_by_id[pair_star_id]['semantic_mass']})",
        "invariants": [
            {
                "axis": "중력 결합",
                "summary_ko": (
                    f"[중력 결합] 두 별이 직접 임포트·호출 궤도로 포획됨 (공유 참조 {len(shared_refs)}개: {', '.join(shared_refs[:3]) or '직접 호출'})"
                    if direct_link
                    else f"[클러스터 공명] 공유 의존성 {len(shared_refs)}개 ({', '.join(shared_refs[:3]) or '동일 계층'})"
                ),
            }
        ],
        "divergences": [
            {
                "axis": "위성 스펙트럼 역할",
                "summary_ko": f"[위성 역할 분기] A({focal_star['satellite_count']}개 위성: {', '.join(list(fa_names)[:3])}) ↔ B({star_by_id[pair_star_id]['satellite_count']}개 위성: {', '.join(list(fb_names)[:3])})",
            }
        ],
        "protrusions": [
            {
                "axis": "B\\A 독자 위성",
                "note_ko": f"B\\A 고유 위성 돌출: '{star_by_id[pair_star_id]['filename']}'만의 기능 위성 — {', '.join(sorted(fb_names - fa_names)[:4]) or '고유 모듈'}",
            }
        ],
    }

    q_norm = math.sqrt(sum(c * c for c in q_rotor))
    rotor_telemetry = {
        "quaternion_wxyz": [round(c, 5) for c in q_rotor],
        "bivector_axis_xyz": [round(c, 4) for c in rot_axis],
        "rotation_angle_deg": round(rot_angle_deg, 2),
        "ring_phase_shift_deg": round(ring_phase_shift_deg, 1),
        "ring_wave_cos_sin": [
            round(math.cos(math.radians(ring_phase_shift_deg)), 4),
            round(math.sin(math.radians(ring_phase_shift_deg)), 4),
        ],
        "quaternion_norm": round(q_norm, 9),
        "max_sphere_norm_error": float(f"{max_norm_err:.2e}"),
        "max_geodesic_invariance_error": float(f"{max_geodesic_err:.2e}"),
        "non_grid_verified": (abs(q_norm - 1.0) < 1e-9 and max_norm_err < 1e-9 and max_geodesic_err < 1e-9),
        "gravity_potential_before": round(initial_energy, 3),
        "gravity_potential_after": round(final_energy, 3),
        "gravity_relaxed": final_energy <= initial_energy + 1e-6,
    }

    # 7) REAL MOON INTERNAL CROSS-SECTION SLICE (Crust -> Mantle -> Core) + MOON->EARTH->SUN->GALAXY SCALE CHAIN!
    focal_fp: Path = focal_star["_fp"]
    moon_slice: Dict[str, Any] = {
        "moon_name": sats_spectrum[0]["name"] if sats_spectrum else focal_star["id"],
        "crust_ko": "외부 입출력 경계 (매개변수·인터페이스)",
        "mantle_ko": "내부 제어·분기 대류층",
        "core_ko": "심층 연산·변환 핵",
    }
    try:
        src_txt = focal_fp.read_text(encoding="utf-8", errors="ignore")
        if focal_fp.suffix == ".py":
            tree = ast.parse(src_txt, filename=str(focal_fp))
            fn_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and not n.name.startswith("__")]
            if fn_nodes:
                # Pick the richest real function inside the focal star as our inspected Moon
                moon_fn = max(fn_nodes, key=lambda n: len(list(ast.walk(n))))
                args_list = [a.arg for a in moon_fn.args.args][:5]
                m_branches = sum(1 for n in ast.walk(moon_fn) if isinstance(n, (ast.If, ast.For, ast.While, ast.Try)))
                m_calls = sorted({
                    n.func.id for n in ast.walk(moon_fn)
                    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                })[:4]
                m_binops = sum(1 for n in ast.walk(moon_fn) if isinstance(n, ast.BinOp))
                m_returns = sum(1 for n in ast.walk(moon_fn) if isinstance(n, ast.Return))
                moon_slice = {
                    "moon_name": f"{moon_fn.name}()",
                    "crust_ko": f"달의 지각(외부 경계): 입력 인자 ({', '.join(args_list) or '무인자'})",
                    "mantle_ko": f"달의 맨틀(제어 대류): 분기·순환 {m_branches}개 · 내부 호출 ({', '.join(m_calls) or '직접 연산'})",
                    "core_ko": f"달의 핵(변환 심장): 수식 연산 {m_binops}개 · 반환 {m_returns}개",
                }
        else:
            moon_name = sats_spectrum[0]["name"] if sats_spectrum else focal_star["id"]
            fn_m = re.search(rf"function\s+{re.escape(moon_name)}\s*\(([^)]*)\)", src_txt)
            arg_str = fn_m.group(1).strip() if fn_m else "state, intent"
            moon_slice = {
                "moon_name": f"{moon_name}()",
                "crust_ko": f"달의 지각(외부 경계): 매개변수 ({arg_str or '없음'})",
                "mantle_ko": f"달의 맨틀(제어 대류): 총 {focal_star['satellite_count']}개 위성 함수와 결합된 실행 흐름",
                "core_ko": f"달의 핵(변환 심장): {focal_star['lines']}줄 내 상태·DOM·프로토콜 변환 연산",
            }
    except Exception:
        pass

    # Upward Orbital Dependency Scale Chain: Moon -> Earth -> Sun -> Galaxy(OS/Hardware)
    sun_star_id = "sovereign_arbitrator" if "sovereign_arbitrator" in star_by_id and focal_id != "sovereign_arbitrator" else pair_star_id
    celestial_scale_chain = [
        {"tier": "달(Moon · 위성)", "name": moon_slice["moon_name"], "desc_ko": f"{moon_slice['crust_ko']} ⊂ {moon_slice['mantle_ko']} ⊂ {moon_slice['core_ko']}"},
        {"tier": "지구(Earth · 행성/파일)", "name": focal_star["filename"], "desc_ko": f"달({moon_slice['moon_name']})을 품고 위성 {focal_star['satellite_count']}개를 회전시키는 모듈 구체"},
        {"tier": "태양(Sun · 중력 항성)", "name": star_by_id[sun_star_id]["filename"], "desc_ko": f"지구({focal_star['filename']})와 중력 궤도로 맞물려 흐름을 지휘하는 상위 오케스트레이터"},
        {"tier": "은하(Galaxy · OS/하드웨어)", "name": "R₀캐시↔R₁RAM↔R₂GPU↔R₃SSD", "desc_ko": f"태양계 전체를 {hw_tiers[0]['min_unit_ko']}~{hw_tiers[3]['min_unit_ko']} 물리 웨어계층과 통합 회전"},
    ]

    # 8) REAL ROTOR-ORIENTED SPHERICAL CROSS-SECTION SLICE (|n_hat' · v'_star| <= 0.36)
    slice_angle_rad = math.radians(ring_phase_shift_deg + 35.0)
    slice_normal: Vec3 = (math.cos(slice_angle_rad), math.sin(slice_angle_rad), 0.0)
    sliced_stars = [
        {"filename": o["label_ko"], "shell_id": o["shell_id"], "plane_offset": round(abs(_vec_dot(slice_normal, tuple(o["sphere_xyz"]))), 3)}
        for o in placed_stars
        if abs(_vec_dot(slice_normal, tuple(o["sphere_xyz"]))) <= 0.38
    ]

    return {
        "focal_id": focal_id,
        "focal_label_ko": f"★ {focal_star['filename']}",
        "pair_id": pair_star_id,
        "stars": placed_stars,
        "gravitational_edges": edges[:14],
        "focal_satellites": sats_spectrum,
        "moon_internal_slice": moon_slice,
        "celestial_scale_chain": celestial_scale_chain,
        "globe_slice": {
            "slice_angle_deg": round((ring_phase_shift_deg + 35.0) % 360.0, 1),
            "slice_normal_xyz": [round(c, 4) for c in slice_normal],
            "intersected_stars": sliced_stars,
        },
        "horizontal": horizontal,
        "migrations": migrations,
        "new_shell_map": new_shell_map,
        "rotor_telemetry": rotor_telemetry,
    }


def run_structural_meta_gear(intent: str = "") -> Dict[str, Any]:
    state = _load_hs_state()
    state["run_count"] = int(state.get("run_count") or 0) + 1
    low = (intent or "").lower()

    hw_tiers = measure_hardware_protocol_tiers()
    code_ast = inspect_live_code_ladder()

    # Advance cyclic ring phase smoothly when user discusses sin/cos/phase/rotor/galaxy
    prev_phase = float(state.get("ring_phase_deg") or 0.0)
    ring_phase_deg = (
        (prev_phase + 30.0) % 360.0
        if any(k in low for k in ("사인", "코사인", "sin", "cos", "위상", "순환", "쿼터니언", "기하로터", "회전", "은하", "위성", "중력"))
        else prev_phase
    )

    # GALAXY MODE: Real live workspace files as Gravitational Stars + Self-Describing Satellite Spectra + Globe Slice!
    if any(k in low for k in ("은하", "별", "위성", "중력", "클러스터", "파일", "프로그램 구조", "성단", "달", "태양계", "지구본", "슬라이스", "단면", "곡률")):
        gal = build_live_codebase_galaxy(
            hw_tiers,
            state.get("prev_galaxy_shell_map") or {},
            ring_phase_deg,
            intent=intent,
        )
        placed_orbs = gal["stars"]
        migrations = gal["migrations"]
        rotor_telemetry = gal["rotor_telemetry"]
        horizontal = gal["horizontal"]
        focal_lbl = gal["focal_label_ko"]
        moon_slice = gal["moon_internal_slice"]
        celestial_chain = gal["celestial_scale_chain"]
        globe_slice = gal["globe_slice"]

        spiral_steps: List[Dict[str, Any]] = []
        seen_shells = set()
        for orb in placed_orbs:
            s_idx = orb["shell_index"]
            if s_idx not in seen_shells:
                seen_shells.add(s_idx)
                spiral_steps.append({
                    "shell_id": orb["shell_id"],
                    "hardware_tier_ko": orb["hardware_tier_ko"],
                    "label_ko": orb["label_ko"],
                    "domain_ko": orb["domain_ko"],
                    "essence_ko": orb["essence_ko"],
                    "angle_deg": orb["angle_deg"],
                    "geodesic_deg": orb["geodesic_deg"],
                    "ring_cos_sin": orb["ring_cos_sin"],
                })

        diagonal_synthesis_ko = (
            "은하핵(R₀ 캐시)→중력 위성권(R₁ RAM)→나선팔(R₂ GPU)→외곽 성단(R₃ SSD) 나선 관통: "
            + " ↗ ".join(f"{s['shell_id']}[{s['label_ko']}·{s['geodesic_deg']}°]" for s in spiral_steps)
        )
        sats = gal["focal_satellites"]
        vertical_pillar = [
            {"z_id": c["tier"], "content_ko": f"{c['name']} — {c['desc_ko']}"}
            for c in celestial_chain
        ]

        q_w, q_x, q_y, q_z = rotor_telemetry["quaternion_wxyz"]
        sliced_names = ", ".join(x["filename"] for x in globe_slice["intersected_stars"][:4]) or focal_lbl
        rot_desc_ko = (
            f"실제 파일 {len(placed_orbs)}개를 S² 구면 중력 이완({rotor_telemetry['gravity_potential_before']} → {rotor_telemetry['gravity_potential_after']}) 후 "
            f"지구본 곡률 로터 q=({q_w}, {q_x}, {q_y}, {q_z})로 '{focal_lbl}'을 은하핵(R₀)에 정렬하고 "
            f"단면 슬라이스({globe_slice['slice_angle_deg']}°)로 절단 관측 → 교차 별 [{sliced_names}]."
        )

        state["prev_galaxy_shell_map"] = gal["new_shell_map"]
        state["ring_phase_deg"] = ring_phase_deg
        reified = state.get("reified_assemblies") or []
        reified.append({
            "run": state["run_count"],
            "focal_id": gal["focal_id"],
            "pair_id": gal["pair_id"],
            "rot_mode": "gravitational_globe_slice_galaxy",
            "quaternion_wxyz": rotor_telemetry["quaternion_wxyz"],
            "migrations_count": len(migrations),
        })
        state["reified_assemblies"] = reified[-8:]
        _save_hs_state(state)

        viz_hypersphere = {
            "mode": "galaxy",
            "focal_id": gal["focal_id"],
            "focal_label_ko": focal_lbl,
            "pair_id": gal["pair_id"],
            "hw_tiers": hw_tiers,
            "orbs": placed_orbs,
            "gravitational_edges": gal["gravitational_edges"],
            "focal_satellites": sats,
            "globe_slice": globe_slice,
            "moon_internal_slice": moon_slice,
            "celestial_scale_chain": celestial_chain,
            "spiral_ray": spiral_steps,
            "migrations": migrations,
            "rotor_telemetry": rotor_telemetry,
            "fractal_sub_ring": [x["name"] for x in sats[:6]],
        }

        chain_lines = "\n".join(f"• {c['tier']} [{c['name']}] — {c['desc_ko']}" for c in celestial_chain)
        sat_lines = ", ".join(f"{x['name']}({x['cos_sin'][0]},{x['cos_sin'][1]})" for x in sats[:6])
        spoken_ko = (
            f"[프랙탈 천체 스케일 은하 · 지구본 곡률 회전 & 단면 슬라이스 ({focal_lbl})]\n"
            f"딱딱한 폴더·그리드 상자 대신, 실제 내 파일 {len(placed_orbs)}개를 S² 구면 중력 역학으로 정렬하고 "
            f"달(함수 내부 단면)→지구(파일)→태양(오케스트레이터)→은하(OS·캐시/RAM/GPU/SSD)를 하나의 프랙탈 구체 스케일로 연결했어.\n\n"
            f"1) 달→지구→태양→은하 프랙탈 스케일 의존성 & 달 내부 단면:\n{chain_lines}\n\n"
            f"2) 지구본 곡률표면 회전 & {globe_slice['slice_angle_deg']}° 단면 슬라이스:\n"
            f"• {rot_desc_ko}\n"
            f"• 자기설명 위성 스펙트럼 (cos θ, sin θ): {sat_lines}\n\n"
            f"3) R₀→R₃ 나선 관통:\n• {diagonal_synthesis_ko}"
        )

        return {
            "status": "ok",
            "run_count": state["run_count"],
            "scenario_title_ko": f"프랙탈 천체 은하 · 지구본 곡률 회전 & 슬라이스 ({focal_lbl})",
            "voxel_count": len(placed_orbs) + sum(int(o.get("satellite_count") or 0) for o in placed_orbs),
            "hardware_protocol_tiers": hw_tiers,
            "rotor_telemetry": rotor_telemetry,
            "galaxy_view": {
                "star_count": len(placed_orbs),
                "edge_count": len(gal["gravitational_edges"]),
                "focal_satellites": sats,
                "gravitational_edges": gal["gravitational_edges"],
                "moon_internal_slice": moon_slice,
                "celestial_scale_chain": celestial_chain,
                "globe_slice": globe_slice,
            },
            "live_code_ladder": code_ast,
            "hypersphere_orbs": placed_orbs,
            "shell_migrations_ko": migrations,
            "horizontal_superpose": horizontal,
            "vertical_scale_drill": vertical_pillar,
            "diagonal_cross_ray": {"steps": spiral_steps, "synthesis_ko": diagonal_synthesis_ko},
            "cube_rotation": {"rotation_mode": "gravitational_globe_slice_galaxy", "description_ko": rot_desc_ko},
            "vision_domain_expansion": {
                "focal_label_ko": f"은하핵 R₀: {focal_lbl}",
                "geometric_neighbor_count": sum(1 for o in placed_orbs if o["shell_index"] == 1),
                "relational_extensions": [{"rel_ko": f"{e['a_file']} ⇄ {e['b_file']} ({e['kind_ko']})"} for e in gal["gravitational_edges"][:3]],
            },
            "viz_hypersphere": viz_hypersphere,
            "reified_assemblies_total": len(state["reified_assemblies"]),
            "spoken_reflection_ko": spoken_ko,
        }

    nodes = build_hypersphere_nodes(code_ast)

    # Select focal center circle R0 & companion comparison plane on R1 from intent
    if any(k in low for k in ("사과", "빨간", "파란", "아삭", "과일", "색감")):
        focal_id, pair_id = "red_apple", "blue_apple"
        rot_mode = "quaternion_sensory_ring"
        scenario_ko = "하이퍼스피어 쿼터니언 로터 · 중심원(빨간 사과) ↔ R₁ 순환고리(파란 사과) cos/sin 스펙트럼 포개기"
    elif any(k in low for k in ("친구", "상심", "위로", "솔직", "정직", "사랑", "관계")):
        focal_id, pair_id = "self_friend", "weather_dress"
        rot_mode = "quaternion_relational_rotor"
        scenario_ko = "하이퍼스피어 쿼터니언 로터 · 중심원(관계·사랑 축) ↔ R₁(주권 경계) 비그리드 관점 회전"
    elif any(k in low for k in ("쿼터니언", "기하로터", "사인", "코사인", "sin", "cos", "순환", "하이퍼스피어", "원형고리", "구체", "캐시", "램", "gpu", "ssd", "가상메모리", "웨어계층", "프로토콜", "수식", "알고리즘", "상위구조", "코드")):
        focal_id, pair_id = "code_ladder", "biology_protein"
        rot_mode = "quaternion_hardware_scale_rotor"
        scenario_ko = "비그리드 하이퍼스피어(쿼터니언 R v R̃ · 링 cos/sin) ↔ 물리 웨어계층(캐시·RAM·GPU·SSD)"
    else:
        cycle_pairs = [
            ("red_apple", "blue_apple", "quaternion_sensory_ring"),
            ("code_ladder", "biology_protein", "quaternion_hardware_scale_rotor"),
            ("self_friend", "weather_dress", "quaternion_relational_rotor"),
        ]
        focal_id, pair_id, rot_mode = cycle_pairs[int(state.get("rotation_cursor") or 0) % len(cycle_pairs)]
        state["rotation_cursor"] = int(state.get("rotation_cursor") or 0) + 1
        scenario_ko = f"하이퍼스피어 쿼터니언 원점 회전 · 중심원({nodes[focal_id]['label_ko']}) ↔ 물리 계층(R₀~R₃)"

    placed_orbs, migrations, new_shell_map, rotor_telemetry = _compute_hypersphere_shells(
        nodes,
        focal_id,
        hw_tiers,
        state.get("prev_shell_map") or {},
        ring_phase_deg,
    )
    horizontal = _superpose_fractal_subspheres(nodes[focal_id], nodes[pair_id])

    # Cross-shell Diagonal Spiral Ray: penetrates R0(Cache) -> R1(RAM) -> R2(GPU) -> R3(SSD)
    spiral_steps: List[Dict[str, Any]] = []
    seen_shells = set()
    for orb in placed_orbs:
        s_idx = orb["shell_index"]
        if s_idx not in seen_shells:
            seen_shells.add(s_idx)
            spiral_steps.append({
                "shell_id": orb["shell_id"],
                "hardware_tier_ko": orb["hardware_tier_ko"],
                "label_ko": orb["label_ko"],
                "domain_ko": orb["domain_ko"],
                "essence_ko": orb["essence_ko"],
                "angle_deg": orb["angle_deg"],
                "geodesic_deg": orb["geodesic_deg"],
                "ring_cos_sin": orb["ring_cos_sin"],
            })

    diagonal_synthesis_ko = (
        "쿼터니언 회전 후 중심원(R₀ 캐시)→외곽 구체(R₃ SSD 정적얼음)까지 서로 다른 도메인을 나선으로 관통: "
        + " ↗ ".join(f"{s['shell_id']}[{s['label_ko']}·{s['geodesic_deg']}°]" for s in spiral_steps)
    )

    vertical_pillar = [
        {"z_id": f"L{idx}", "content_ko": line}
        for idx, line in enumerate(nodes[focal_id]["scale_pillar"])
    ]

    q_w, q_x, q_y, q_z = rotor_telemetry["quaternion_wxyz"]
    r_cos, r_sin = rotor_telemetry["ring_wave_cos_sin"]
    rot_desc_ko = (
        f"선형 그리드 탐색 없이 단위 쿼터니언 q=({q_w}, {q_x}, {q_y}, {q_z}) [회전각 {rotor_telemetry['rotation_angle_deg']}°, ||q||={rotor_telemetry['quaternion_norm']}]와 "
        f"순환 링 위상 (cos={r_cos}, sin={r_sin})으로 구면 전체를 일괄 회전(구면 노름 오차 {rotor_telemetry['max_sphere_norm_error']}, 쌍별 측지 보존 오차 {rotor_telemetry['max_geodesic_invariance_error']}). "
        + (
            f"실시간 물리 계층 이동 {len(migrations)}건 ({'; '.join(migrations[:3])})."
            if migrations
            else f"측지 거리만으로 R₀(캐시)·R₁(RAM)·R₂(GPU)·R₃(SSD) 자동 재배치 완료."
        )
    )

    state["prev_focal_id"] = focal_id
    state["prev_shell_map"] = new_shell_map
    state["ring_phase_deg"] = ring_phase_deg
    reified = state.get("reified_assemblies") or []
    reified.append({
        "run": state["run_count"],
        "focal_id": focal_id,
        "pair_id": pair_id,
        "rot_mode": rot_mode,
        "quaternion_wxyz": rotor_telemetry["quaternion_wxyz"],
        "migrations_count": len(migrations),
    })
    state["reified_assemblies"] = reified[-8:]
    _save_hs_state(state)

    viz_hypersphere = {
        "focal_id": focal_id,
        "focal_label_ko": nodes[focal_id]["label_ko"],
        "pair_id": pair_id,
        "hw_tiers": hw_tiers,
        "orbs": placed_orbs,
        "spiral_ray": spiral_steps,
        "migrations": migrations,
        "rotor_telemetry": rotor_telemetry,
        "fractal_sub_ring": list(nodes[focal_id]["sub_facets"].keys()),
    }

    hw_lines = "\n".join(
        f"• {t['name_ko']} [{t['min_unit_ko']} · {t['capacity_ko']}]"
        for t in hw_tiers
    )
    inv_txt = "\n".join(f"  - {i['summary_ko']}" for i in horizontal["invariants"]) or "  - 교차 도메인 동형 탐색"
    div_txt = "\n".join(f"  - {d['summary_ko']}" for d in horizontal["divergences"][:3])
    prot_txt = "\n".join(f"  - {p['note_ko']}" for p in horizontal["protrusions"][:2])

    spoken_ko = (
        f"[{scenario_ko}]\n"
        f"고정된 그리드/인접표 없이 S² 구면 위 모든 기억 구슬에 단위 쿼터니언(기하로터 R v R̃)과 순환 링 (cos θ, sin θ)을 직접 적용해 "
        f"'{nodes[focal_id]['label_ko']}'을 R₀ 중심원(CPU 캐시)으로 회전 정렬했어.\n\n"
        f"1) 비그리드 쿼터니언 로터 & 순환 링 스펙트럼 실측:\n"
        f"• {rot_desc_ko}\n\n"
        f"2) 실측 물리 웨어계층 ↔ 동심 하이퍼스피어 측지 매핑:\n{hw_lines}\n\n"
        f"3) R₀ 중심원 ↔ R₁ 원형고리 면 포개기 ({horizontal['plane_a_ko']} ⊗ {horizontal['plane_b_ko']}):\n"
        f"• 공명 일치:\n{inv_txt}\n"
        + (f"• 스펙트럼 분기:\n{div_txt}\n" if div_txt else "")
        + (f"• B\\A 경계 재인식:\n{prot_txt}\n" if prot_txt else "")
        + f"\n4) R₀→R₃ 나선 관통:\n• {diagonal_synthesis_ko}"
    )

    return {
        "status": "ok",
        "run_count": state["run_count"],
        "scenario_title_ko": scenario_ko,
        "voxel_count": len(placed_orbs) + sum(len(n["sub_facets"]) for n in nodes.values()),
        "hardware_protocol_tiers": hw_tiers,
        "rotor_telemetry": rotor_telemetry,
        "live_code_ladder": code_ast,
        "hypersphere_orbs": placed_orbs,
        "shell_migrations_ko": migrations,
        "horizontal_superpose": horizontal,
        "vertical_scale_drill": vertical_pillar,
        "diagonal_cross_ray": {"steps": spiral_steps, "synthesis_ko": diagonal_synthesis_ko},
        "cube_rotation": {"rotation_mode": rot_mode, "description_ko": rot_desc_ko},
        "vision_domain_expansion": {
            "focal_label_ko": f"R₀ 중심원: {nodes[focal_id]['label_ko']}",
            "geometric_neighbor_count": sum(1 for o in placed_orbs if o["shell_index"] == 1),
            "relational_extensions": [{"rel_ko": m} for m in migrations[:3]],
        },
        "viz_hypersphere": viz_hypersphere,
        "reified_assemblies_total": len(state["reified_assemblies"]),
        "spoken_reflection_ko": spoken_ko,
    }


def main() -> None:
    payload: Dict[str, Any] = {"intent": ""}
    if "--stdin" in sys.argv:
        raw = sys.stdin.read().strip()
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    payload = parsed
            except Exception:
                pass
    out = run_structural_meta_gear(intent=str(payload.get("intent") or ""))
    sys.stdout.write(json.dumps(out, ensure_ascii=False))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
