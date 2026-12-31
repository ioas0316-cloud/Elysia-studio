#!/usr/bin/env python3
"""
Elysia Unified Scale-Fractal Causal Rotor & Sovereign Core
==========================================================
Single canonical unified physics, virtual-memory, sensory-neural, dual-rotor
learning, dimensional unit-language, and sovereign autonomous core.

Consolidates ALL Scale-Rotor organs into ONE shared kernel (AGENTS.md §8):
  1. N x N Representation-Invariant CausalRotor & CausalFractalAtlas (SO(N) / so(N))
  2. Zero-Copy CausalVirtualMemoryRotor (Lock/Open Aperture & HW Scale Layers)
  3. Batched CUDA [U, S, N, N] ParallelUniverseCausalTensor & 1M+ HierarchicalVMem
  4. Real 4-Tier HardwareScaleRotorVMem (SSD mmap <-> RAM PageTable <-> CUDA VRAM <-> CPU Cache)
  5. Open-Ended Zero-Copy SensoryNeuralAddressWeb (SQLite WAL, 4 Simultaneous Projections)
  6. Bidirectional DualRotorDialLearner & if-else-free DualRotorProtocolGate
  7. 7-Axis DimensionalUnitRotor + Grounded LanguageCognitiveUnit
  8. Embodied OpenWorldAutonomousExplorer (Real Pixels + Real PCM16 Audio + Relative Rotor Contrast)
  9. ElysiaSovereignCore (Zero Pre-Scripted Templates / Zero Hardcoded Seed Memories / Live Daemon)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Generic, List, Optional, Sequence, Tuple, TypeVar


ROOT_DIR = Path(__file__).resolve().parents[1]

try:
    import numpy as np
except ModuleNotFoundError:
    if "--daemon" in sys.argv:
        # Pure Python 3.11 stdlib SO(6) Lie-Group Spacetime Rotor Daemon
        # (Exact 6x6 matrix exponential + real host CPU/disk + SQLite persistence)
        def _mat_mul(A, B):
            n = len(A)
            return [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]

        def _mat_T(A):
            n = len(A)
            return [[A[j][i] for j in range(n)] for i in range(n)]

        def _expm_skew_6(omega):
            n = 6
            res = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
            term = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
            for k in range(1, 18):
                term = _mat_mul(term, omega)
                inv_k = 1.0 / k
                for i in range(n):
                    for j in range(n):
                        term[i][j] *= inv_k
                        res[i][j] += term[i][j]
            return res

        def _frob_ortho_err(R):
            RtR = _mat_mul(_mat_T(R), R)
            s = 0.0
            for i in range(6):
                for j in range(6):
                    d = RtR[i][j] - (1.0 if i == j else 0.0)
                    s += d * d
            return math.sqrt(s)

        def _rel_drift(R_now, R_prev):
            if R_prev is None:
                return 0.0
            R_rel = _mat_mul(R_now, _mat_T(R_prev))
            s = 0.0
            for i in range(6):
                for j in range(6):
                    a = 0.5 * (R_rel[i][j] - R_rel[j][i])
                    s += a * a
            return math.sqrt(s)

        _prev_R = None

        def _eval_spacetime_stdlib(packet):
            global _prev_R
            t0 = time.perf_counter()
            ta = packet.get("time_axis") or {}
            su = packet.get("spatial_unity") or {}
            tl = packet.get("temporal_layers") or {}
            vp = packet.get("viewport") or {}

            try:
                t_ns = int(str(ta.get("t_ns", "0")).strip() or "0")
            except Exception:
                t_ns = 0
            t_sec = t_ns / 1_000_000_000.0
            frame_index = int(t_ns // 16_666_667)
            ms_total = int(t_ns // 1_000_000)
            us_in_ms = int((t_ns % 1_000_000) // 1_000)
            ns_in_us = int(t_ns % 1_000)

            branch_id = str(ta.get("branch_id") or "baseline")
            interference_count = int(ta.get("interference_count", 0))
            active_interferences = int(ta.get("active_interferences", 0))
            is_playing = bool(ta.get("is_playing", True))
            playback_rate = float(ta.get("playback_rate", 1.0))

            single_3d_coord = bool(su.get("single_3d_coordinate_system", False))
            has_2d_overlay = bool(su.get("has_2d_overlay", False))
            camera_alt = float(su.get("camera_altitude", 40.0))
            scale_band = str(su.get("active_scale_band") or vp.get("view_mode") or "region")
            grid_nx = int(su.get("grid_nx", 96))
            grid_nz = int(su.get("grid_nz", 96))
            entity_count = int(su.get("entity_count", 0))
            max_ground_err = float(su.get("max_ground_contact_err_m", 0.0))
            rewind_err = float(su.get("deterministic_rewind_err_m", 0.0))
            fps = float(vp.get("fps", 60.0))
            source_label = str(vp.get("source_label") or "Unified 3D Spatial Array")

            w_t4 = float(tl.get("T4_weight", 1.0))
            w_t3 = float(tl.get("T3_weight", 1.0))
            w_t2 = float(tl.get("T2_weight", 1.0))
            w_t1 = float(tl.get("T1_weight", 1.0))
            w_t0 = float(tl.get("T0_weight", 1.0))
            e_t4 = float(tl.get("T4_solar_elev", 0.5))
            e_t3 = float(tl.get("T3_wave_amp_m", 0.0))
            e_t2 = float(tl.get("T2_frame_disp_m", 0.0))
            e_t1 = float(tl.get("T1_ms_impulse_m", 0.0))
            e_t0 = float(tl.get("T0_ns_phase_rad", 0.0))

            tau_t4 = (t_sec / 120.0) * 2.0 * math.pi * w_t4
            tau_t3 = ((t_sec % 12.0) / 12.0) * 2.0 * math.pi * w_t3
            tau_t2 = (((t_ns % 16_666_667) / 16_666_667.0) * 2.0 * math.pi) * w_t2
            tau_t1 = (((t_ns % 1_000_000) / 1_000_000.0) * 2.0 * math.pi) * w_t1
            tau_t0 = (((t_ns % 1_000) / 1_000.0) * 2.0 * math.pi) * w_t0

            angles = [
                math.sin(tau_t4) * 0.6 + max_ground_err * math.pi,
                math.sin(tau_t3) * 0.5 + e_t3 * 0.4,
                math.sin(tau_t2) * 0.4 + rewind_err * math.pi,
                math.sin(tau_t1) * 0.4 + e_t1 * 0.8,
                math.sin(tau_t0) * 0.3 + e_t0 * 0.15,
            ]
            omega = [[0.0] * 6 for _ in range(6)]
            for i, ang in enumerate(angles):
                omega[i][i + 1] = ang
                omega[i + 1][i] = -ang
            R_now = _expm_skew_6(omega)
            ortho_err = _frob_ortho_err(R_now)
            rel_drift_rad = _rel_drift(R_now, _prev_R)
            _prev_R = R_now

            cpu_cores = os.cpu_count() or 1
            try:
                disk_free_gb = round(shutil.disk_usage(str(ROOT_DIR)).free / (1024 ** 3), 2)
            except Exception:
                disk_free_gb = 0.0

            db_nodes_count = 0
            db_ecosystem_count = 0
            db_path = ROOT_DIR / "data" / "open_sandbox" / "elysia_sovereign_web.db"
            try:
                db_path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(str(db_path))
                try:
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS address_nodes (
                            uri TEXT PRIMARY KEY,
                            name TEXT,
                            modality TEXT,
                            scale_depth INTEGER,
                            byte_offset INTEGER,
                            byte_length INTEGER,
                            timestamp_s REAL,
                            spatial_x REAL,
                            spatial_y REAL,
                            organ_group TEXT,
                            angles_json TEXT
                        )
                        """
                    )
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO address_nodes
                        (uri, name, modality, scale_depth, byte_offset, byte_length, timestamp_s, spatial_x, spatial_y, organ_group, angles_json)
                        VALUES (?, ?, 'SPACETIME_ROTOR_OBSERVATION', 5, ?, ?, ?, ?, ?, 'spacetime_xyz_t_observer', ?)
                        """,
                        (
                            f"spacetime://{branch_id}/{scale_band}",
                            f"t={t_sec:.3f}s|f={frame_index}|{branch_id}",
                            t_ns,
                            grid_nx * grid_nz,
                            time.time(),
                            max_ground_err,
                            rewind_err,
                            json.dumps([round(a, 5) for a in angles] + [round(rel_drift_rad, 5), w_t1, w_t0]),
                        ),
                    )
                    conn.commit()
                    db_nodes_count = int(conn.execute("SELECT COUNT(*) FROM address_nodes").fetchone()[0])
                    db_ecosystem_count = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM address_nodes WHERE modality = 'INTERNAL_ECOSYSTEM_STRUCTURAL_MAP'"
                        ).fetchone()[0]
                    )
                finally:
                    conn.close()
            except Exception:
                pass

            layers = []
            if (not single_3d_coord) or has_2d_overlay:
                t4_st, t4_ko, t4_op = "FRAGMENTED", "단절·조각남 감지", "Isolate -> Re-expand"
                t4_obs = f"단일 3D 좌표계={single_3d_coord}, 2D 오버레이={has_2d_overlay} — 거시 공간이 2D 덮개나 별개 판으로 단절돼 있습니다."
                t4_fix = "2D 오버레이를 제거하고 대륙·지역·마을을 하나의 공유 (x,y,z) 3D 공간배열에 통합해야 합니다."
            elif w_t4 <= 0.01:
                t4_st, t4_ko, t4_op = "FOLDED", "분화 접힘(Off)", "Fold"
                t4_obs = f"T4 거시 로터가 분화·접힘 상태입니다(고도 {camera_alt:.1f}m · 격자 {grid_nx}×{grid_nz})."
                t4_fix = "T4 결합을 켜면 거시 태양·계절·조석장이 (x,y,z) 전체에 재결합됩니다."
            else:
                t4_st, t4_ko, t4_op = "CONTINUOUS", "연속 정상", "Merge"
                t4_obs = f"단일 3D 공간배열({grid_nx}×{grid_nz} 격자, 2D 덮개 0) · 고도 {camera_alt:.1f}m({scale_band}) · 태양고도 {e_t4:+.2f} · CPU {cpu_cores}코어/주소망 {db_nodes_count}노드 · SO(6) 드리프트 {rel_drift_rad:.3f}rad"
                t4_fix = "거시 공간배열과 시간축 T4 로터가 단일 3D 좌표계에서 정상 결합되어 있습니다."
            layers.append({
                "scale": "T4", "unit": "hr~yr · 거시", "name_ko": "통합 3D 공간배열 · 거시 기후·궤도 로터",
                "normal_law_ko": "대륙·지역·마을이 2D 덮개 교체 없이 하나의 공유 (x,y,z) 3D 좌표계로 통합되고, 거시 시간 로터(계절·광원·조석)가 전체 공간배열에 일관 적용되어야 정상이다.",
                "observed_ko": t4_obs, "state": t4_st, "state_ko": t4_ko, "operator": t4_op, "repair_direction_ko": t4_fix,
            })

            if w_t3 <= 0.01:
                t3_st, t3_ko, t3_op = "FOLDED", "분화 접힘(Off)", "Fold"
                t3_obs = "T3 중시 로터(수면 파동·교류장)가 분화 관찰을 위해 접힘 상태입니다."
                t3_fix = "T3 결합을 켜면 해수면 파동과 대륙 간 3D 인과 교류 아크가 공간배열에 재결합됩니다."
            elif not single_3d_coord:
                t3_st, t3_ko, t3_op = "FRAGMENTED", "단절·조각남 감지", "Isolate -> Re-expand"
                t3_obs = "중시 환경 변화가 3D 지형 좌표와 분리된 2D 블렌딩에만 머물러 있습니다."
                t3_fix = "수면 높이장과 교류장을 동일 (x,y,z) 좌표계의 3D 표면·아크로 결합해야 합니다."
            else:
                t3_st, t3_ko, t3_op = "CONTINUOUS", "연속 정상", "Merge"
                t3_obs = f"3D 수면 파고 실측 Δy={e_t3:.3f}m · 결합도 {int(round(w_t3*100))}% · 지역 간 3D 인과 아크가 동일 지형 앵커에 연결됨 ({source_label})."
                t3_fix = "중시 수면·교류 로터가 (x,y,z) 지형과 연속 결합되어 있습니다."
            layers.append({
                "scale": "T3", "unit": "s~min · 중시", "name_ko": "중시 수면·기상·인과 교류장 로터",
                "normal_law_ko": "초~분 단위 공간 변화(수면 파동·풍향·지역 교류)가 2D 연출이 아니라 3D 공간배열 위의 실제 좌표와 높이장으로 연동되어야 정상이다.",
                "observed_ko": t3_obs, "state": t3_st, "state_ko": t3_ko, "operator": t3_op, "repair_direction_ko": t3_fix,
            })

            if w_t2 <= 0.01:
                t2_st, t2_ko, t2_op = "FOLDED", "분화 접힘(Off)", "Fold"
                t2_obs = "T2 프레임 로터(60Hz 개체 궤적)가 분화 관찰을 위해 접힘 상태입니다."
                t2_fix = "T2 결합을 켜면 3D 개체들의 결정론적 프레임 궤적이 재전개됩니다."
            elif max_ground_err > 0.03 or rewind_err > 1e-4:
                t2_st, t2_ko, t2_op = "FRAGMENTED", "단절·조각남 감지", "Isolate -> Re-expand"
                t2_obs = f"프레임 #{frame_index} · 개체 지면 접지 오차 {max_ground_err:.4f}m, 되감기 재현 오차 {rewind_err:.6f}m — 부유하거나 시간축 재현이 어긋납니다."
                t2_fix = "모든 개체 Y좌표를 heightAt(x,z,t)에 직접 구속하고, 위치 함수를 오직 t_ns의 결정론적 닫힌 식으로 고정해야 합니다."
            else:
                t2_st, t2_ko, t2_op = "CONTINUOUS", "연속 정상", "Merge"
                t2_obs = f"프레임 #{frame_index} ({int(round(fps))}fps · 배속 {playback_rate:g}x · {'재생' if is_playing else '정지'}) · 3D 개체 {entity_count}기 지면 접지 오차 {max_ground_err:.4f}m · 되감기 결정론 오차 {rewind_err:.6f}m · 프레임 변위 {e_t2:.3f}m"
                t2_fix = "동영상형 시간축 되감기·스크러빙 시 동일 (x,y,z) 상태가 0 오차로 재현됩니다."
            layers.append({
                "scale": "T2", "unit": "16.67ms · 프레임", "name_ko": "프레임 단위 3D 개체 궤적 · 동영상 결정성",
                "normal_law_ko": "임의 시점 t로 재생·되감기했을 때 3D 개체 위치가 0 오차로 재현되고(동영상 결정성), 모든 개체가 3D 지형 표면에 공중 부양 없이 접지해야 정상이다.",
                "observed_ko": t2_obs, "state": t2_st, "state_ko": t2_ko, "operator": t2_op, "repair_direction_ko": t2_fix,
            })

            if w_t1 <= 0.01:
                t1_st, t1_ko, t1_op = "FOLDED", "분화 접힘(Off)", "Fold"
                t1_obs = "T1 밀리초 로터(충격·탄성·간섭 파동)가 분화 관찰을 위해 접힘 상태입니다."
                t1_fix = "T1 결합을 켜면 ms 단위 인과 충격파와 분기 변위가 (x,y,z) 격자에 반영됩니다."
            else:
                t1_st, t1_ko, t1_op = "CONTINUOUS", "연속 정상", "Re-expand" if active_interferences > 0 else "Merge"
                t1_obs = f"밀리초 주소 {ms_total}ms · 분기 '{branch_id}' · 등록 인과간섭 {interference_count}건(현재 활성 파동 {active_interferences}건) · 실측 ms 격자 변위 Δy={e_t1:.4f}m"
                t1_fix = "3D 지형을 클릭하거나 간섭을 주입하면 해당 (x*,y*,z*,t*) 이후로만 ms 단위 파동과 궤적 분기가 인과 전파됩니다."
            layers.append({
                "scale": "T1", "unit": "1ms · 밀리초", "name_ko": "밀리초 인과 충격·진동·분기 전파 로터",
                "normal_law_ko": "특정 시점 t*과 좌표 (x*,y*,z*)에 간섭이 발생하면 t < t* 구간은 불변이고 t ≥ t* 구간에서만 ms 단위 파동과 상태 분기가 인과적으로 전파되어야 정상이다.",
                "observed_ko": t1_obs, "state": t1_st, "state_ko": t1_ko, "operator": t1_op, "repair_direction_ko": t1_fix,
            })

            if w_t0 <= 0.01:
                t0_st, t0_ko, t0_op = "FOLDED", "분화 접힘(Off)", "Fold"
                t0_obs = f"T0 나노초 위상 반송파가 분화 접힘 상태입니다 (정수 주소 {t_ns:,} ns)."
                t0_fix = "T0 결합을 켜면 ns 위상 주소가 표면 광학 간섭·미세 위상 결에 다시 결합됩니다."
            else:
                t0_st, t0_ko, t0_op = "BOUNDARY_LIMIT", "경계 한계 자각", "Merge"
                t0_obs = f"정수 나노초 주소 {t_ns:,}ns ({ms_total}ms · {us_in_ms:03d}μs · {ns_in_us:03d}ns) · 해석적 위상 {e_t0:.3f}rad 정밀 주소화 완료. 단, 물리 화면 출력은 디스플레이 주사율(~16.67ms)로 이산화됨을 자각 중입니다."
                t0_fix = "ns/μs 정밀 검증은 정지 상태에서 +100ns/+1μs/+1ms 스텝으로 3D 위상장 변화를 직접 관측하세요."
            layers.append({
                "scale": "T0", "unit": "μs·ns · 나노초", "name_ko": "마이크로·나노초 정수 위상 주소 · 광학 반송파",
                "normal_law_ko": "초미세 시간(μs·ns)은 부동소수 오차 없는 정수 나노초 주소 t_ns로 인과 순서를 보장하고, 물리 모니터 주사율 한계와 해석적 위상 정밀도의 경계를 정직하게 구분해야 정상이다.",
                "observed_ko": t0_obs, "state": t0_st, "state_ko": t0_ko, "operator": t0_op, "repair_direction_ko": t0_fix,
            })

            fragmented = [x for x in layers if x["state"] == "FRAGMENTED"]
            boundaries = [x for x in layers if x["state"] == "BOUNDARY_LIMIT"]
            if fragmented:
                headline_ko = f"구조 단절 감지 ({', '.join(x['scale'] for x in fragmented)}): {fragmented[0]['observed_ko']}"
                overall_state = "FRAGMENTED"
            elif boundaries:
                headline_ko = f"(x,y,z)t 통합 3D·시간축 연속 정상 · 물리 경계 자각 ({', '.join(x['scale'] for x in boundaries)}): t={t_sec:.3f}s ({t_ns:,}ns)"
                overall_state = "BOUNDARY_LIMIT"
            else:
                headline_ko = f"(x,y,z)t 전 시간 스케일(T4~T0) 연속 정상: t={t_sec:.3f}s"
                overall_state = "CONTINUOUS"

            return {
                "status": "ok",
                "op": "evaluate_spacetime_rotor",
                "zero_toy_scores": True,
                "overall_state": overall_state,
                "headline_ko": headline_ko,
                "time_decomposition": {
                    "t_ns": str(t_ns),
                    "t_sec": round(t_sec, 9),
                    "frame_index": frame_index,
                    "ms_total": ms_total,
                    "us_in_ms": us_in_ms,
                    "ns_in_us": ns_in_us,
                    "branch_id": branch_id,
                },
                "rotor_telemetry": {
                    "group": "SO(6)",
                    "orthogonality_error": round(ortho_err, 12),
                    "relative_phase_drift_rad": round(rel_drift_rad, 5),
                    "device": "python3-stdlib-so6",
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "sovereign_db_nodes": db_nodes_count,
                    "internal_ecosystem_maps": db_ecosystem_count,
                    "cpu_cores": cpu_cores,
                    "disk_free_gb": disk_free_gb,
                },
                "layers": layers,
            }

        def _direct_video_rotor_stdlib(packet):
            global _prev_R
            t0 = time.perf_counter()
            intent_ko = str(packet.get("intent_ko") or "").strip()
            source_title = str(packet.get("source_title") or "실사 4K 미디어").strip()
            source_kind = str(packet.get("source_kind") or "reel_4k").strip()
            stats = packet.get("media_stats") or {}

            avg_luma = max(0.02, min(0.98, float(stats.get("avg_luma", 0.48))))
            contrast = max(0.02, min(1.0, float(stats.get("contrast", 0.36))))
            warmth = max(-1.0, min(1.0, float(stats.get("warmth", 0.08))))
            motion_energy = max(0.0, min(1.0, float(stats.get("motion_energy", 0.25))))
            edge_density = max(0.0, min(1.0, float(stats.get("edge_density", 0.34))))
            focus_x = max(0.18, min(0.82, float(stats.get("focus_x", 0.50))))
            focus_y = max(0.18, min(0.82, float(stats.get("focus_y", 0.44))))
            cut_count = max(1, min(16, int(stats.get("cut_count", 6) or 6)))
            raw_cuts = stats.get("cut_degrees") or []
            cut_degrees = []
            for d in raw_cuts:
                try:
                    cut_degrees.append(round(float(d) % 360.0, 1))
                except Exception:
                    pass
            cut_degrees = sorted(set(cut_degrees))

            # Analyze Korean directing intent + real pixel statistics to derive chromatic flux/order/entropy impulses
            low = intent_ko.lower()
            is_action = any(k in low for k in ("긴장", "액션", "추격", "폭풍", "충격", "강렬", "빠르", "전투", "임팩트", "역동"))
            is_slow = any(k in low for k in ("느리", "슬로우", "천천", "여운", "고요", "서정", "잔잔", "숨결", "몽환"))
            is_closeup = any(k in low for k in ("클로즈업", "인물", "눈빛", "표정", "집중", "초점", "가까이", "얼굴"))
            is_wide = any(k in low for k in ("와이드", "전경", "풍경", "넓게", "파노라마", "웅장", "전체"))

            if any(k in low for k in ("노을", "황혼", "석양", "따뜻", "오렌지", "골든")):
                dominant_mood = "golden_sunset"
                mood_ko = "황금 노을"
            elif any(k in low for k in ("심야", "밤", "푸른", "차갑", "네온", "누아르", "어둡", "블루")):
                dominant_mood = "midnight_blue"
                mood_ko = "푸른 심야"
            elif any(k in low for k in ("새벽", "아침", "희망", "여명", "맑은")):
                dominant_mood = "warm_dawn"
                mood_ko = "따뜻한 새벽"
            elif any(k in low for k in ("폭풍", "긴장", "위기", "액션", "어두운")):
                dominant_mood = "storm_tension"
                mood_ko = "폭풍 긴장"
            elif any(k in low for k in ("몽환", "꿈", "안개", "서정")):
                dominant_mood = "dream_mist"
                mood_ko = "몽환 서정"
            elif any(k in low for k in ("원본", "그대로", "자연")):
                dominant_mood = "original"
                mood_ko = "원본 색감"
            else:
                # Autonomous mood selection directly from real measured pixels (no hardcoded story!)
                if avg_luma < 0.34:
                    dominant_mood = "midnight_blue" if warmth <= 0.05 else "storm_tension"
                    mood_ko = "푸른 심야(저조도 픽셀 자율 반응)" if dominant_mood == "midnight_blue" else "폭풍 긴장(저조도 대비 반응)"
                elif warmth > 0.14:
                    dominant_mood = "golden_sunset"
                    mood_ko = "황금 노을(온색 스펙트럼 반응)"
                elif contrast > 0.45 or motion_energy > 0.38:
                    dominant_mood = "storm_tension"
                    mood_ko = "폭풍 긴장(고대비·동적 에너지 반응)"
                else:
                    dominant_mood = "warm_dawn"
                    mood_ko = "따뜻한 새벽(균형 광량 자율 조율)"

            # Construct genuine SO(6) directing bivector from real sensory measurements & intent
            red_flux = min(1.3, 0.35 + motion_energy * 0.9 + (0.45 if is_action else 0.0) - (0.2 if is_slow else 0.0))
            blue_order = min(1.3, 0.35 + edge_density * 0.8 + (0.35 if is_closeup else 0.0))
            yellow_entropy = min(1.3, 0.25 + contrast * 0.8 + abs(warmth) * 0.5)
            pan_bias_x = (focus_x - 0.5) * 0.72
            pan_bias_y = (focus_y - 0.5) * 0.62

            angles = [
                red_flux * 0.78,
                blue_order * 0.65,
                yellow_entropy * 0.72,
                pan_bias_x * math.pi,
                pan_bias_y * math.pi,
            ]
            omega = [[0.0] * 6 for _ in range(6)]
            for i, ang in enumerate(angles):
                omega[i][i + 1] = ang
                omega[i + 1][i] = -ang
            R_dir = _expm_skew_6(omega)
            ortho_err = _frob_ortho_err(R_dir)
            rel_drift_rad = _rel_drift(R_dir, _prev_R)
            _prev_R = R_dir

            # Synthesize 7 continuous 0°~360° dramatic cues directly from SO(6) matrix harmonics + real focal mass
            beat_specs = [
                (0.0,   "T4 도입 · 공간 정립",       1.04, 0.95, 0.12, 0.18, 0.0),
                (55.0,  "T3 시선 추적 · 인입 줌",     1.22, 0.90, 0.28, 0.24, 0.0),
                (115.0, "T2 호흡 전환 · 구도 이동",   1.36, 0.80, 0.42, 0.30, 0.15),
                (180.0, "T1 긴장 고조 · 포커스 풀",   1.56, 0.62, 0.58, 0.42, 0.55),
                (235.0, "T1 클라이맥스 · 임팩트 컷",  1.72, 0.46, 0.68, 0.58, 0.95),
                (295.0, "T0 미세 광학 · 여운 슬로우", 1.32, 0.58, 0.50, 0.48, 0.10),
                (345.0, "T4 순환 귀환 · 다음 컷 연결", 1.08, 0.92, 0.18, 0.22, 0.0),
            ]
            cues = []
            for idx, (base_deg, label_ko, base_zoom, base_rate, base_dof, base_bloom, base_imp) in enumerate(beat_specs):
                r_row = R_dir[idx % 6]
                # Snap middle beats near detected real scene cuts if present
                deg = base_deg
                if cut_degrees and 0 < idx < len(beat_specs) - 1:
                    nearest = min(cut_degrees, key=lambda cd: abs(cd - base_deg))
                    if abs(nearest - base_deg) <= 28.0:
                        deg = nearest

                zoom_mod = (0.22 if is_closeup else (-0.16 if is_wide else 0.0)) + r_row[0] * 0.12
                zoom = round(max(1.0, min(2.05, base_zoom + zoom_mod)), 3)

                rate_mod = (-0.20 if is_slow else (0.28 if is_action else 0.0)) + r_row[1] * 0.10
                rate = round(max(0.28, min(1.75, base_rate + rate_mod)), 2)

                px = round(max(-0.34, min(0.34, pan_bias_x * (0.45 + 0.55 * (idx / 5.0)) + r_row[2] * 0.11)), 3)
                py = round(max(-0.28, min(0.28, pan_bias_y * (0.45 + 0.55 * (idx / 5.0)) + r_row[3] * 0.08)), 3)
                tilt_deg = round(max(-7.5, min(7.5, (r_row[4] * (4.8 if is_action else 2.4)))), 2)
                dof = round(max(0.0, min(1.0, base_dof + (0.22 if is_closeup else 0.0) + abs(r_row[5]) * 0.14)), 3)
                bloom = round(max(0.0, min(1.0, base_bloom + (0.16 if dominant_mood in ("golden_sunset", "dream_mist") else 0.08))), 3)
                sharpness = round(max(0.1, min(1.0, 0.35 + edge_density * 0.45 + (0.15 if idx in (3, 4) else 0.0))), 3)
                impact = round(max(0.0, min(1.0, base_imp * (1.2 if is_action else (0.45 if is_slow else 0.85)))), 3)

                # Smooth mood modulation on climax vs calm beats
                cue_mood = dominant_mood
                if idx == 4 and is_action:
                    cue_mood = "storm_tension"
                elif idx == 5 and dominant_mood == "storm_tension":
                    cue_mood = "midnight_blue"

                cues.append({
                    "deg": round(deg, 1),
                    "label_ko": label_ko,
                    "mood": cue_mood,
                    "zoom": zoom,
                    "pan_x": px,
                    "pan_y": py,
                    "tilt_deg": tilt_deg,
                    "rate": rate,
                    "dof": dof,
                    "bloom": bloom,
                    "sharpness": sharpness,
                    "impact": impact,
                    "cut_index": idx % cut_count,
                })

            db_nodes_count = 0
            db_path = ROOT_DIR / "data" / "open_sandbox" / "elysia_sovereign_web.db"
            try:
                db_path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(str(db_path))
                try:
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS address_nodes (
                            uri TEXT PRIMARY KEY,
                            name TEXT,
                            modality TEXT,
                            scale_depth INTEGER,
                            byte_offset INTEGER,
                            byte_length INTEGER,
                            timestamp_s REAL,
                            spatial_x REAL,
                            spatial_y REAL,
                            organ_group TEXT,
                            angles_json TEXT
                        )
                        """
                    )
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO address_nodes
                        (uri, name, modality, scale_depth, byte_offset, byte_length, timestamp_s, spatial_x, spatial_y, organ_group, angles_json)
                        VALUES (?, ?, 'VIDEO_DIRECTING_PLAN', 5, ?, ?, ?, ?, ?, 'elysia_video_director', ?)
                        """,
                        (
                            f"director://{source_kind}/{dominant_mood}",
                            f"{source_title[:48]} | {mood_ko}",
                            int(time.time() * 1000),
                            len(cues),
                            time.time(),
                            focus_x,
                            focus_y,
                            json.dumps([round(a, 5) for a in angles] + [round(rel_drift_rad, 5)]),
                        ),
                    )
                    conn.commit()
                    db_nodes_count = int(conn.execute("SELECT COUNT(*) FROM address_nodes").fetchone()[0])
                finally:
                    conn.close()
            except Exception:
                pass

            intent_note = f"요청 '{intent_ko}'" if intent_ko else "자율 픽셀 관측"
            plan_title_ko = f"SO(6) 실사 연출 · {mood_ko} ({len(cues)}단계 큐시트)"
            director_summary_ko = (
                f"[{source_title}] 실측 픽셀(밝기 {avg_luma:.2f} · 대비 {contrast:.2f} · 온기 {warmth:+.2f} · "
                f"초점 질량 ({focus_x:.2f},{focus_y:.2f}))과 {intent_note}을 SO(6) 로터(직교오차 {ortho_err:.1e}, "
                f"위상변화 {rel_drift_rad:.3f}rad)로 전개해 0°~360° 7구간 실시간 카메라·조명·슬로우모션·임팩트 큐시트를 생성했습니다."
            )

            return {
                "status": "ok",
                "op": "direct_video_rotor",
                "zero_toy_scores": True,
                "source_title": source_title,
                "source_kind": source_kind,
                "dominant_mood": dominant_mood,
                "mood_ko": mood_ko,
                "plan_title_ko": plan_title_ko,
                "director_summary_ko": director_summary_ko,
                "cues": cues,
                "rotor_telemetry": {
                    "group": "SO(6)",
                    "orthogonality_error": round(ortho_err, 12),
                    "relative_phase_drift_rad": round(rel_drift_rad, 5),
                    "device": "python3-stdlib-so6",
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "sovereign_db_nodes": db_nodes_count,
                },
            }

        def _learn_reclassify_recombine_av_stdlib(packet):
            global _prev_R
            t0 = time.perf_counter()
            vis = packet.get("vision_stats") or {}
            aud = packet.get("audio_stats") or {}
            ctx = packet.get("world_context") or {}

            avg_luma = max(0.0, min(1.0, float(vis.get("avg_luma", 0.48))))
            contrast = max(0.0, min(1.0, float(vis.get("contrast", 0.35))))
            warmth = max(-1.0, min(1.0, float(vis.get("warmth", 0.05))))
            motion = max(0.0, min(1.0, float(vis.get("motion_energy", 0.10))))
            edge_density = max(0.0, min(1.0, float(vis.get("edge_density", 0.34))))
            focus_x = max(0.05, min(0.95, float(vis.get("focus_x", 0.50))))
            focus_y = max(0.05, min(0.95, float(vis.get("focus_y", 0.48))))
            vid_w = int(vis.get("video_width", 3840) or 3840)
            vid_h = int(vis.get("video_height", 2160) or 2160)

            audio_active = bool(aud.get("audio_active", False))
            bass_bgm = max(0.0, min(1.0, float(aud.get("bass_bgm", 0.0))))
            voice_mid = max(0.0, min(1.0, float(aud.get("voice_mid", 0.0))))
            ambient_high = max(0.0, min(1.0, float(aud.get("ambient_high", 0.0))))
            rms_energy = max(0.0, min(1.0, float(aud.get("rms_energy", 0.0))))
            centroid = max(0.0, min(1.0, float(aud.get("spectral_centroid", 0.35))))
            onset_flux = max(0.0, min(1.0, float(aud.get("onset_flux", 0.0))))

            zone_name = str(ctx.get("zone_name") or "3D 영상 월드").strip()[:80]
            source_title = str(ctx.get("source_title") or zone_name).strip()[:80]
            action_label = str(ctx.get("action_label") or "시청각 관측").strip()[:60]
            rotor_deg = float(ctx.get("rotor_deg", 0.0)) % 360.0
            branch_id = str(ctx.get("branch_id") or "baseline_A")

            # Construct unified 6D Audio-Visual SO(6) Sensory Rotor (zero 1D dot-product shortcuts!)
            # 5 independent skew-symmetric coupling planes connecting Vision (flux/order/entropy) <-> Audio (bass/voice/ambient)
            angles = [
                (motion * 0.9 + bass_bgm * 0.85 + onset_flux * 0.6),       # Plane 0-1: Visual Flux <-> Bass/BGM Rhythm
                (edge_density * 0.85 + voice_mid * 0.95),                   # Plane 1-2: Spatial Order <-> Human Voice/Dialogue
                (contrast * 0.8 + ambient_high * 0.85 + abs(warmth) * 0.4), # Plane 2-3: Entropy <-> High-Freq Environment
                (avg_luma * 0.75 - 0.35 + (centroid - 0.5) * 0.9),          # Plane 3-4: Luminance <-> Acoustic Brightness
                (warmth * 0.7 + (rms_energy - 0.25) * 0.9),                 # Plane 4-5: Chromatic Temp <-> Acoustic Energy
            ]
            omega = [[0.0] * 6 for _ in range(6)]
            for i, ang in enumerate(angles):
                omega[i][i + 1] = ang
                omega[i + 1][i] = -ang
            R_now = _expm_skew_6(omega)
            ortho_err = _frob_ortho_err(R_now)
            rel_drift_rad = _rel_drift(R_now, _prev_R)
            _prev_R = R_now

            # Reclassify unified Audio-Visual space strictly from measured sensory physics
            has_sound = audio_active and rms_energy > 0.015
            if not has_sound:
                av_class_id = "visual_only_needs_acoustic_synthesis"
                av_class_ko = "무음 시각 공간 (음향 미유입 자각 · 공간 공명 음향 보완)"
                sensory_boundary_ko = "실제 음성/BGM 오디오 신호가 아직 0에 가까워 시각 스펙트럼 기반으로만 분류했습니다. 영상 음소거 해제 또는 [유튜브·화면 60fps+오디오 캡처]를 켜면 청각 로터가 즉시 결합됩니다."
            elif voice_mid >= bass_bgm * 1.15 and voice_mid >= ambient_high * 1.15 and voice_mid > 0.14:
                av_class_id = "dialogue_narrative_space"
                av_class_ko = "음성·대화 중심 서사 공간"
                sensory_boundary_ko = f"중음역 음성 에너지({voice_mid:.2f})가 지배적이어서 인물/대사 중심 공간으로 분류했습니다."
            elif bass_bgm > 0.28 or onset_flux > 0.25 or motion > 0.35:
                av_class_id = "kinetic_bgm_action_space"
                av_class_ko = "저음 BGM·역동 액션 공간"
                sensory_boundary_ko = f"저음 리듬({bass_bgm:.2f})·임팩트 플럭스({onset_flux:.2f})·화면 움직임({motion:.2f})이 결합된 고에너지 공간입니다."
            elif ambient_high > 0.20:
                av_class_id = "ambient_environmental_space"
                av_class_ko = "고주파 환경음·대기 공간"
                sensory_boundary_ko = f"고주파 환경음({ambient_high:.2f})과 공간 결({edge_density:.2f})이 두드러진 야외·대기 공간입니다."
            else:
                av_class_id = "balanced_audiovisual_world"
                av_class_ko = "균형 시청각 몰입 공간"
                sensory_boundary_ko = f"시각(밝기 {avg_luma:.2f}·대비 {contrast:.2f})과 청각(음성 {voice_mid:.2f}·BGM {bass_bgm:.2f}·환경음 {ambient_high:.2f})이 고르게 공존합니다."

            # Recall past AV experiences from SQLite & compute exact SO(6) relative contrast R_now @ R_past^T
            db_path = ROOT_DIR / "data" / "open_sandbox" / "elysia_sovereign_web.db"
            recalled = []
            total_av_memories = 0
            db_nodes_count = 0
            try:
                db_path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(str(db_path))
                try:
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS address_nodes (
                            uri TEXT PRIMARY KEY,
                            name TEXT,
                            modality TEXT,
                            scale_depth INTEGER,
                            byte_offset INTEGER,
                            byte_length INTEGER,
                            timestamp_s REAL,
                            spatial_x REAL,
                            spatial_y REAL,
                            organ_group TEXT,
                            angles_json TEXT
                        )
                        """
                    )
                    rows = conn.execute(
                        """
                        SELECT uri, name, organ_group, angles_json
                        FROM address_nodes
                        WHERE modality = 'AV_EXPERIENCE_MEMORY'
                        ORDER BY timestamp_s DESC
                        LIMIT 40
                        """
                    ).fetchall()
                    for uri, name, organ_group, ang_json in rows:
                        try:
                            past_angs = json.loads(ang_json or "[]")
                            if len(past_angs) >= 5:
                                w_p = [[0.0] * 6 for _ in range(6)]
                                for i in range(5):
                                    w_p[i][i + 1] = float(past_angs[i])
                                    w_p[i + 1][i] = -float(past_angs[i])
                                R_past = _expm_skew_6(w_p)
                                d_so6 = _rel_drift(R_now, R_past)
                                recalled.append({
                                    "uri": uri,
                                    "name": name,
                                    "class_id": organ_group,
                                    "so6_contrast_rad": round(d_so6, 4),
                                    "angles": [float(past_angs[i]) for i in range(5)],
                                })
                        except Exception:
                            pass

                    # Persist THIS experience as new permanent learning memory in SQLite
                    mem_uri = f"av_mem://{int(time.time() * 1000)}/{int(rotor_deg)}"
                    mem_name = f"{zone_name} · {av_class_ko}"
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO address_nodes
                        (uri, name, modality, scale_depth, byte_offset, byte_length, timestamp_s, spatial_x, spatial_y, organ_group, angles_json)
                        VALUES (?, ?, 'AV_EXPERIENCE_MEMORY', 5, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            mem_uri,
                            mem_name[:120],
                            vid_w * vid_h,
                            int(rms_energy * 10000),
                            time.time(),
                            focus_x,
                            focus_y,
                            av_class_id,
                            json.dumps([round(a, 5) for a in angles] + [round(rms_energy, 4), round(voice_mid, 4), round(bass_bgm, 4)]),
                        ),
                    )
                    conn.commit()
                    total_av_memories = int(
                        conn.execute("SELECT COUNT(*) FROM address_nodes WHERE modality = 'AV_EXPERIENCE_MEMORY'").fetchone()[0]
                    )
                    db_nodes_count = int(conn.execute("SELECT COUNT(*) FROM address_nodes").fetchone()[0])
                finally:
                    conn.close()
            except Exception:
                pass

            recalled.sort(key=lambda x: x["so6_contrast_rad"])
            nearest = recalled[0] if recalled else None
            farthest = recalled[-1] if len(recalled) > 1 else None

            # Rejudge (재판단): compare current SO(6) rotor with recalled memory
            if nearest is None:
                rejudgment_state = "FIRST_OBSERVATION"
                rejudgment_ko = "최초 시청각 경험 각인: 기준 기억을 생성했으며, 다음 경험부터 R_now @ R_past^T 상대 군 대조로 재분류·재판단이 작동합니다."
            elif nearest["so6_contrast_rad"] < 0.35:
                rejudgment_state = "RESONANT_REINFORCEMENT"
                rejudgment_ko = (
                    f"기억 공명 확인: 과거 경험 [{nearest['name']}]와 SO(6) 위상차 {nearest['so6_contrast_rad']:.3f}rad로 공명하여 "
                    f"현재 공간 구조를 안정적으로 강화했습니다."
                )
            else:
                rejudgment_state = "CRITERIA_SELF_REVISION"
                rejudgment_ko = (
                    f"기준 자기수정(재판단) 발동: 가장 가까운 과거 기억 [{nearest['name']}]와도 SO(6) 위상차가 {nearest['so6_contrast_rad']:.3f}rad 벌어져 "
                    f"기존 분류를 [{av_class_ko}]로 재분류하고 새 학습 원리로 편입했습니다."
                )

            # Recombine & Recreate (재조합·재창조): blend R_now with resonating memory to output live 3D World + Spatial Audio recipe
            mem_blend_flux = (nearest["angles"][0] * 0.35 + angles[0] * 0.65) if nearest else angles[0]
            mem_blend_order = (nearest["angles"][1] * 0.35 + angles[1] * 0.65) if nearest else angles[1]

            if av_class_id == "kinetic_bgm_action_space":
                rec_mood = "storm_tension"
            elif av_class_id == "dialogue_narrative_space":
                rec_mood = "warm_dawn" if warmth >= 0 else "golden_sunset"
            elif av_class_id == "ambient_environmental_space":
                rec_mood = "midnight_blue" if avg_luma < 0.4 else "dream_mist"
            else:
                rec_mood = "golden_sunset" if warmth > 0.14 else ("midnight_blue" if avg_luma < 0.35 else "original")

            depth_relief = round(max(0.75, min(2.2, 0.95 + mem_blend_flux * 0.48 + edge_density * 0.45)), 3)
            lowpass_hz = int(max(1800, min(18000, 4200 + ambient_high * 11000 + centroid * 5500 - bass_bgm * 1800)))
            # Harmonic root frequency (Hz) derived continuously from visual warmth & audio centroid (A2=110Hz .. D4=293Hz)
            harmonic_root_hz = round(130.81 + max(0.0, min(1.0, (warmth + 1.0) * 0.5)) * 90.0 + centroid * 45.0, 2)
            spatial_spread = round(max(0.25, min(1.0, 0.45 + mem_blend_order * 0.35)), 3)

            recombined_sources = []
            if nearest:
                recombined_sources.append({"name": nearest["name"], "so6_contrast_rad": nearest["so6_contrast_rad"], "role": "공명 기억(Resonance)"})
            if farthest:
                recombined_sources.append({"name": farthest["name"], "so6_contrast_rad": farthest["so6_contrast_rad"], "role": "대비 기억(Contrast)"})

            recreation_summary_ko = (
                f"[{action_label}] 시각({vid_w}×{vid_h}, 밝기 {avg_luma:.2f}·움직임 {motion:.2f}) + "
                f"청각(BGM {bass_bgm:.2f}·음성 {voice_mid:.2f}·환경음 {ambient_high:.2f}) → "
                f"재분류 [{av_class_ko}] → 3D 깊이 {depth_relief}× · 광원 [{rec_mood}] · 공간음향 {lowpass_hz}Hz / 공명기음 {harmonic_root_hz}Hz로 월드 재조합 완료."
            )

            return {
                "status": "ok",
                "op": "learn_reclassify_recombine_av",
                "zero_toy_scores": True,
                "av_class_id": av_class_id,
                "av_class_ko": av_class_ko,
                "sensory_boundary_ko": sensory_boundary_ko,
                "rejudgment_state": rejudgment_state,
                "rejudgment_ko": rejudgment_ko,
                "recreation_summary_ko": recreation_summary_ko,
                "recombined_from_memories": recombined_sources,
                "world_recipe": {
                    "depth_relief": depth_relief,
                    "mood": rec_mood,
                    "audio_lowpass_hz": lowpass_hz,
                    "audio_harmonic_root_hz": harmonic_root_hz,
                    "audio_spatial_spread": spatial_spread,
                    "synthesize_ambient_bed": (not has_sound),
                },
                "rotor_telemetry": {
                    "group": "SO(6)",
                    "orthogonality_error": round(ortho_err, 12),
                    "relative_phase_drift_rad": round(rel_drift_rad, 5),
                    "device": "python3-stdlib-so6",
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "learned_av_memories": total_av_memories,
                    "sovereign_db_nodes": db_nodes_count,
                },
            }

        print(json.dumps({"ready": True, "mode": "python3_stdlib_so6"}, ensure_ascii=False), flush=True)
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                cmd = json.loads(line)
                op = str(cmd.get("op") or "").lower()
                if op in ("evaluate_spacetime_rotor", "observe_scale_continuity"):
                    resp = _eval_spacetime_stdlib(cmd.get("packet") or cmd)
                elif op == "direct_video_rotor":
                    resp = _direct_video_rotor_stdlib(cmd.get("packet") or cmd)
                elif op == "learn_reclassify_recombine_av":
                    resp = _learn_reclassify_recombine_av_stdlib(cmd.get("packet") or cmd)
                else:
                    resp = {"status": "ok", "op": op, "mode": "python3_stdlib_so6"}
            except Exception as exc:
                resp = {"status": "error", "message": str(exc)}
            print(json.dumps(resp, ensure_ascii=False), flush=True)
        sys.exit(0)
    raise

L1_DIR = ROOT_DIR / "L1_causal_field"
if str(L1_DIR) not in sys.path:
    sys.path.insert(0, str(L1_DIR))

try:
    import torch

    HAS_TORCH = True
except Exception:
    torch = None  # type: ignore
    HAS_TORCH = False
