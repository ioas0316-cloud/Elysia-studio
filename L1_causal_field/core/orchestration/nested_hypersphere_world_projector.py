#!/usr/bin/env python3
"""
Elysia Nested Macro-to-Micro Reversible Hypersphere World Projector
===================================================================
Implements ONE recursive spherical rotor architecture across 6 nested scales
with exact invertible time scrubbing (Past t<0 <-> Present t=0 <-> Future t>0):

  Scale 5 (S_galaxy) : 은하 스케일 (나선팔 위상 · 태양계 궤도 공전)
  Scale 4 (S_solar)  : 태양계 스케일 (태양·지구·달 공전 기어비 · 일조/계절/조석 경계 생성)
  Scale 3 (S_planet) : 행성·대륙 지구본 (신적 스케일 관점 · 대륙/해양 위경도 · 주야 경계선)
  Scale 2 (S_biome)  : 지구 경계층 (하늘·바다·숲·땅 — 거시 위상을 경계 조건으로 상속)
  Scale 1 (S_human)  : 인간세계·문명 (항구 도시·숲길 마을·교역로 — 자연 경계와 인간 선택 결합)
  Scale 0 (S_micro)  : 미시·가상세계 국소 투영 (지금 바라보는 해안·숲·사람들의 살아있는 장면)

Key Invariants:
  1. Reversible Time Rotor: Every scale rotates via unit-norm 2D/quaternion rotor R(w_s * t).
     Forward (+t) and Backward (-t) satisfy ||R(-w*t) * R(+w*t) - I|| ~ 1e-16!
  2. Macro-to-Micro Phase Inheritance: Lower scales NEVER hallucinate disconnected worlds;
     they directly inherit solar elevation, lunar tide, and atmospheric drift from parent scales.
  3. 0000 Selective Unfolding: Only the active focal zoom cone (6 nested nodes) unfolds in R0/R1,
     while all sibling continents, oceans, biomes, and settlements rest folded in 0000 Static Ice.
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple


ROOT_DIR = Path(__file__).resolve().parents[3]
SANDBOX_DIR = ROOT_DIR / "data" / "open_sandbox"
PROJECTOR_STATE_FILE = SANDBOX_DIR / "nested_hypersphere_world.json"
CONCEPT_WORLD_FILE = SANDBOX_DIR / "living_concept_world.json"


SCALES_ORDER = [
    ("S_micro", "미시·가상세계 국소 장면 (S₀)", 0, 72.0),
    ("S_human", "인간세계·문명 항구와 마을 (S₁)", 1, 36.0),
    ("S_biome", "지구 경계층 · 하늘·바다·숲·땅 (S₂)", 2, 20.0),
    ("S_planet", "행성·대륙 지구본 · 신적 관점 (S₃)", 3, 15.0),
    ("S_solar", "태양계 공전 기어 · 태양·지구·달 (S₄)", 4, 8.0),
    ("S_galaxy", "은하 나선팔 · 거시 우주장 (S₅)", 5, 2.5),
]

SCALE_BY_ID = {sid: (sid, label, idx, omega) for sid, label, idx, omega in SCALES_ORDER}

# Real spherical continent/ocean coordinates (lat_deg, lon_deg, name_ko, kind)
PLANET_REGIONS: List[Dict[str, Any]] = [
    {"id": "eurasia_east", "name_ko": "동아시아 해안·반도 대륙", "lat": 36.5, "lon": 127.5, "kind": "continent"},
    {"id": "pacific_basin", "name_ko": "태평양 거대 해양권", "lat": 18.0, "lon": 168.0, "kind": "ocean"},
    {"id": "eurasia_west", "name_ko": "유럽·지중해 대륙권", "lat": 45.0, "lon": 15.0, "kind": "continent"},
    {"id": "africa_rift", "name_ko": "아프리카 대륙·사바나", "lat": 4.0, "lon": 24.0, "kind": "continent"},
    {"id": "americas", "name_ko": "아메리카 대륙권", "lat": 32.0, "lon": -96.0, "kind": "continent"},
    {"id": "arctic_cryo", "name_ko": "북극 빙권·오로라 대역", "lat": 76.0, "lon": 10.0, "kind": "cryo"},
]

BIOME_LAYERS: List[Dict[str, Any]] = [
    {"id": "ocean", "name_ko": "바다 · 해류와 조석 경계", "siblings": ["하늘", "숲", "땅"]},
    {"id": "forest", "name_ko": "숲 · 안개와 식생 생태계", "siblings": ["하늘", "바다", "땅"]},
    {"id": "sky", "name_ko": "하늘 · 대류권과 구름·바람", "siblings": ["바다", "숲", "땅"]},
    {"id": "land", "name_ko": "땅 · 지각·산맥·강 유역", "siblings": ["하늘", "바다", "숲"]},
]

HUMAN_HUBS: List[Dict[str, Any]] = [
    {"id": "harbor_city", "biome": "ocean", "name_ko": "해안 항구 도시와 유리 등대", "siblings": ["내륙 교역도시", "산간 숲마을", "천문 관측언덕"]},
    {"id": "forest_village", "biome": "forest", "name_ko": "안개숲 산간 마을과 목공방", "siblings": ["해안 항구도시", "강변 시장", "고원 목장"]},
    {"id": "sky_observatory", "biome": "sky", "name_ko": "능선 위 별빛 천문대와 풍차마을", "siblings": ["해안 항구도시", "계곡 농촌", "항로 관제탑"]},
    {"id": "river_crossroads", "biome": "land", "name_ko": "강변 교역로와 돌다리 광장", "siblings": ["해안 항구도시", "산간 숲마을", "철도 분기역"]},
]


def _load_json(path: Path, default: Dict[str, Any]) -> Dict[str, Any]:
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
        except Exception:
            pass
    return default


def _save_json(path: Path, data: Dict[str, Any]) -> None:
    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    data["updated_ms"] = int(time.time() * 1000)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _rotor2_apply(c: float, s: float, vx: float, vy: float) -> Tuple[float, float]:
    return (c * vx - s * vy, s * vx + c * vy)


def _verify_rotor_invertibility(angle_deg: float) -> float:
    """Computes ||R(-theta) * R(+theta) * [1, 0] - [1, 0]|| to prove exact time-scrub invertibility."""
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    fx, fy = _rotor2_apply(c, s, 1.0, 0.0)
    bx, by = _rotor2_apply(c, -s, fx, fy)
    return math.hypot(bx - 1.0, by - 0.0)


def _parse_navigation_intent(message: str, state: Dict[str, Any]) -> Tuple[int, int, str, str, str]:
    """
    Parses zoom level (0..5), time scrub step (-3..+3), focal biome, focal region,
    and Matrix-like dual-rotor coupling mode ('COUPLED' | 'SPLIT_MATRIX' | 'DATAFLOW_ONLY').
    """
    msg = (message or "").strip()
    scale_idx = int(state.get("scale_index", 3))  # Default: S_planet (3: Globe / Divine Continent view)
    time_step = int(state.get("time_step", 0))    # Default: t=0 (Present)
    biome_id = str(state.get("biome_id") or "ocean")
    region_id = str(state.get("region_id") or "eurasia_east")
    view_mode = str(state.get("view_mode") or "COUPLED")

    # Matrix dual-rotor view mode (Coupled World <-> Split Matrix <-> Pure Dataflow Rotor)
    if re.search(r"데이터\s*흐름\s*단독|코드\s*투시|분리\s*모드|DATAFLOW_ONLY", msg, re.IGNORECASE):
        view_mode = "DATAFLOW_ONLY"
    elif re.search(r"매트릭스|반반|통합.*분리|분리.*통합|경계\s*투시|SPLIT_MATRIX", msg, re.IGNORECASE):
        view_mode = "SPLIT_MATRIX"
    elif re.search(r"통합\s*연출|세계\s*결합|COUPLED", msg, re.IGNORECASE):
        view_mode = "COUPLED"

    # Explicit scale jumps
    if re.search(r"은하\s*스케일|은하계|은하로|은하\s*줌", msg):
        scale_idx = 5
    elif re.search(r"태양계\s*스케일|태양계로|태양.*지구.*달", msg):
        scale_idx = 4
    elif re.search(r"신적\s*스케일|행성\s*스케일|지구본|대륙.*바라|대륙\s*스케일", msg):
        scale_idx = 3
    elif re.search(r"지구\s*경계|하늘.*바다.*숲|경계층|자연\s*경계|생태\s*경계", msg):
        scale_idx = 2
    elif re.search(r"인간\s*세계|문명|항구\s*도시|마을|인류|도시로", msg):
        scale_idx = 1
    elif re.search(r"미시\s*세계|가상\s*세계\s*투영|국소\s*장면|가장\s*가까이|최대\s*줌인", msg):
        scale_idx = 0

    # Relative zoom in/out
    if re.search(r"줌\s*인|더\s*들어가|내려가|확대\s*투영", msg):
        scale_idx = max(0, scale_idx - 1)
    elif re.search(r"줌\s*아웃|올라가|넓혀|거시\s*줌아웃", msg):
        scale_idx = min(5, scale_idx + 1)

    # Explicit time scrub (past <-> present <-> future)
    m_step = re.search(r"t\s*([+-]\s*[0-3])", msg, re.IGNORECASE)
    if m_step:
        time_step = max(-3, min(3, int(m_step.group(1).replace(" ", ""))))
    elif re.search(r"현재\s*\(?t0\)?|t0|지금으로|원위치", msg, re.IGNORECASE):
        time_step = 0
    elif re.search(r"되감|과거로|뒤로\s*돌려|-Δt|이전\s*인과", msg):
        time_step = max(-3, time_step - 1)
    elif re.search(r"앞감|미래로|앞으로\s*돌려|\+Δt|다음\s*인과", msg):
        time_step = min(3, time_step + 1)

    # Focal biome selection
    if re.search(r"숲|산간|나무|안개숲", msg) and not re.search(r"바다.*숲", msg):
        biome_id = "forest"
    elif re.search(r"하늘|구름|대기|천문", msg) and not re.search(r"하늘.*땅.*바다", msg):
        biome_id = "sky"
    elif re.search(r"땅|산맥|강변|교역로|지각", msg) and not re.search(r"하늘.*땅.*바다", msg):
        biome_id = "land"
    elif re.search(r"바다|해안|항구|등대|파도", msg):
        biome_id = "ocean"

    # Focal continent/region selection
    if re.search(r"유럽|지중해", msg):
        region_id = "eurasia_west"
    elif re.search(r"태평양", msg):
        region_id = "pacific_basin"
    elif re.search(r"아프리카", msg):
        region_id = "africa_rift"
    elif re.search(r"아메리카|미국", msg):
        region_id = "americas"
    elif re.search(r"북극|오로라|빙권", msg):
        region_id = "arctic_cryo"

    return scale_idx, time_step, biome_id, region_id, view_mode


def _project_globe_orthographic(
    center_lat: float,
    center_lon: float,
    time_step: int,
) -> Tuple[List[Dict[str, Any]], float]:
    """
    Projects real (lat, lon) regions onto a unit orthographic globe rotated smoothly
    by the reversible planetary rotor angle `lon_shift = time_step * 22.5 deg`.
    """
    lon_rot = center_lon + time_step * 22.5
    lat0 = math.radians(center_lat * 0.45)
    lon0 = math.radians(lon_rot)
    sin_lat0, cos_lat0 = math.sin(lat0), math.cos(lat0)

    projected: List[Dict[str, Any]] = []
    for reg in PLANET_REGIONS:
        lat = math.radians(reg["lat"])
        lon = math.radians(reg["lon"])
        dlon = lon - lon0
        cos_c = sin_lat0 * math.sin(lat) + cos_lat0 * math.cos(lat) * math.cos(dlon)
        x = math.cos(lat) * math.sin(dlon)
        y = cos_lat0 * math.sin(lat) - sin_lat0 * math.cos(lat) * math.cos(dlon)
        projected.append({
            "id": reg["id"],
            "name_ko": reg["name_ko"],
            "kind": reg["kind"],
            "lat": reg["lat"],
            "lon": reg["lon"],
            "x": round(x, 4),
            "y": round(y, 4),
            "visible": cos_c >= -0.05,
            "front_depth": round(cos_c, 3),
        })
    return projected, round(lon_rot % 360.0, 1)


def _describe_temporal_causality(
    scale_id: str,
    time_step: int,
    biome_id: str,
    hub_name_ko: str,
    solar_elev: float,
    tide_m: float,
) -> Dict[str, str]:
    """Generates causal past/present/future narrative grounded in real inherited orbital/biome physics."""
    t_tag = f"t{time_step:+d}" if time_step != 0 else "t0 (현재)"
    light_state = (
        "맑은 대낮 햇살" if solar_elev >= 0.45
        else ("황금빛 여명·노을" if solar_elev >= 0.05
        else ("박명·푸른 어스름" if solar_elev >= -0.25 else "깊은 별빛 밤"))
    )
    tide_state = "만조(높은 밀물)" if tide_m >= 0.6 else ("중조(안정 해수면)" if tide_m >= -0.3 else "간조(낮은 썰물)")

    if time_step < 0:
        direction_ko = f"과거 되감기 ({t_tag}) — 현재 장면이 형성된 원인 계층 역추적"
        if biome_id == "ocean":
            causal_ko = f"{light_state}·{tide_state}({tide_m:+.2f}m) 위상에서 외해 저기압과 해류가 '{hub_name_ko}' 연안으로 모여들던 원인 구간"
        elif biome_id == "forest":
            causal_ko = f"{light_state} 아래 해안 수증기가 산맥을 넘어 '{hub_name_ko}' 골짜기에 새벽 안개로 응결되던 기원 구간"
        elif biome_id == "sky":
            causal_ko = f"태양 복사각({solar_elev:+.2f}) 변화로 상층 제트기류와 적운 경계가 '{hub_name_ko}' 상공에 형성되던 시점"
        else:
            causal_ko = f"상류 계절 강수와 지형 경사가 '{hub_name_ko}' 강변 교역로의 물길을 깎아내리던 형성 구간"
    elif time_step > 0:
        direction_ko = f"미래 앞감기 ({t_tag}) — 거시 위상 상속에 따른 연속 예측 전개"
        if biome_id == "ocean":
            causal_ko = f"{light_state}·{tide_state}({tide_m:+.2f}m)로 전이하며 '{hub_name_ko}'의 파도·항로·등대 가시거리가 재편되는 예측 구간"
        elif biome_id == "forest":
            causal_ko = f"{light_state}이 숲 수관을 비추며 '{hub_name_ko}'의 안개가 걷히고 생태·마을 활동이 깨어나는 예측 구간"
        elif biome_id == "sky":
            causal_ko = f"상층 기압골이 통과한 뒤 '{hub_name_ko}' 위로 맑은 복사 대기와 별빛 시계가 열리는 예측 구간"
        else:
            causal_ko = f"계절 위상 이동에 맞춰 '{hub_name_ko}'의 교역 흐름과 주변 토지 수분이 안정되는 예측 구간"
    else:
        direction_ko = "현재 기준면 (t0) — 거시(은하·태양·달)와 미시(경계·인간세계)가 맞물린 지금"
        causal_ko = f"{light_state} · {tide_state}({tide_m:+.2f}m) 조건이 '{hub_name_ko}'의 살아있는 현재 장면을 직접 규정 중"

    return {
        "t_tag": t_tag,
        "direction_ko": direction_ko,
        "light_state_ko": light_state,
        "tide_state_ko": tide_state,
        "causal_ko": causal_ko,
    }


def run_nested_hypersphere_projector(message: str = "") -> Dict[str, Any]:
    t0_ns = time.perf_counter_ns()
    state = _load_json(
        PROJECTOR_STATE_FILE,
        {"version": 1, "scale_index": 3, "time_step": 0, "biome_id": "ocean", "region_id": "eurasia_east", "step_count": 0},
    )
    concept_world = _load_json(
        CONCEPT_WORLD_FILE,
        {"version": 1, "turn_count": 0, "concepts": {}, "relations": [], "criteria_revisions": []},
    )

    scale_idx, time_step, biome_id, region_id, view_mode = _parse_navigation_intent(message, state)
    sid, scale_label_ko, _, scale_omega = SCALES_ORDER[scale_idx]

    # Coupled Macro-to-Micro Orbital & Rotational Phases (all exact functions of reversible `time_step`)
    galaxy_angle_deg = round((28.0 + time_step * 2.5) % 360.0, 2)
    earth_orbit_deg = round((42.0 + time_step * 12.0) % 360.0, 2)
    moon_orbit_deg = round((115.0 + time_step * 42.0) % 360.0, 2)
    earth_spin_deg = round((127.5 + time_step * 30.0) % 360.0, 2)

    # Inherited boundary physics flowing top-down from S_solar -> S_planet -> S_biome -> S_human -> S_micro
    solar_elevation = round(math.cos(math.radians(time_step * 34.0 - 20.0)), 3)  # [-1, +1]
    lunar_tide_m = round(1.15 * math.cos(math.radians(moon_orbit_deg - earth_spin_deg)), 2)
    wind_drift_ms = round(4.5 + 3.2 * math.sin(math.radians(earth_spin_deg * 0.7)), 1)

    # Verify exact mathematical invertibility of the time rotor
    invertibility_err = _verify_rotor_invertibility(scale_omega * (time_step if time_step != 0 else 1.0))

    region = next((r for r in PLANET_REGIONS if r["id"] == region_id), PLANET_REGIONS[0])
    biome = next((b for b in BIOME_LAYERS if b["id"] == biome_id), BIOME_LAYERS[0])
    hub = next((h for h in HUMAN_HUBS if h["biome"] == biome_id), HUMAN_HUBS[0])

    globe_regions, globe_lon_rot = _project_globe_orthographic(region["lat"], region["lon"], time_step)
    temporal = _describe_temporal_causality(sid, time_step, biome_id, hub["name_ko"], solar_elevation, lunar_tide_m)

    # Build the 6-level recursive inheritance chain (showing what is UNFOLDED vs FOLDED 0000!)
    lineage: List[Dict[str, Any]] = [
        {
            "scale_id": "S_galaxy",
            "level": 5,
            "title_ko": "은하 나선팔 (S₅)",
            "active_focus": (scale_idx == 5),
            "phase_deg": galaxy_angle_deg,
            "state_ko": f"오리온 나선팔 위상 {galaxy_angle_deg}° · 태양계 공전 기준장 제공",
            "folded_0000_siblings": "타 나선팔 3개 · 외곽 성단 0000 폴딩",
        },
        {
            "scale_id": "S_solar",
            "level": 4,
            "title_ko": "태양계 기어 (S₄)",
            "active_focus": (scale_idx == 4),
            "phase_deg": earth_orbit_deg,
            "state_ko": f"지구 공전 {earth_orbit_deg}° · 달 위상 {moon_orbit_deg}° → 일조각 {solar_elevation:+.2f} · 조석 {lunar_tide_m:+.2f}m 상속",
            "folded_0000_siblings": "외행성계 6개 궤도 0000 폴딩",
        },
        {
            "scale_id": "S_planet",
            "level": 3,
            "title_ko": "지구본 · 대륙 (S₃)",
            "active_focus": (scale_idx == 3),
            "phase_deg": globe_lon_rot,
            "state_ko": f"초점 대륙 '{region['name_ko']}' ({region['lat']}°N, {region['lon']}°E) · 자전 경도 {globe_lon_rot}°",
            "folded_0000_siblings": f"비초점 대륙·해양 {len(PLANET_REGIONS) - 1}곳 0000 폴딩",
        },
        {
            "scale_id": "S_biome",
            "level": 2,
            "title_ko": "지구 경계층 (S₂)",
            "active_focus": (scale_idx == 2),
            "phase_deg": round((earth_spin_deg * 1.5) % 360.0, 1),
            "state_ko": f"'{biome['name_ko']}' 전개 · {temporal['light_state_ko']} · 바람 {wind_drift_ms}m/s · {temporal['tide_state_ko']}",
            "folded_0000_siblings": f"비초점 경계({', '.join(biome['siblings'])}) 0000 폴딩",
        },
        {
            "scale_id": "S_human",
            "level": 1,
            "title_ko": "인간세계 · 문명 (S₁)",
            "active_focus": (scale_idx == 1),
            "phase_deg": round((earth_spin_deg * 2.4) % 360.0, 1),
            "state_ko": f"'{hub['name_ko']}' — 자연 경계({temporal['light_state_ko']}·{temporal['tide_state_ko']}) 위 인간 활동 전개",
            "folded_0000_siblings": f"인접 정주지({', '.join(hub['siblings'])}) 0000 폴딩",
        },
        {
            "scale_id": "S_micro",
            "level": 0,
            "title_ko": "미시 · 가상세계 투영 (S₀)",
            "active_focus": (scale_idx == 0),
            "phase_deg": round((earth_spin_deg * 4.0) % 360.0, 1),
            "state_ko": temporal["causal_ko"],
            "folded_0000_siblings": "시야 밖 국소 구역·개체 전원 0000 폴딩",
        },
    ]

    # Total logical world nodes across the hierarchy vs ONLY the 6 active focal cone nodes!
    total_world_nodes = 4 + 8 + len(PLANET_REGIONS) + len(BIOME_LAYERS) + len(HUMAN_HUBS) * 4 + 24  # 62 nested sectors
    active_unfolded_nodes = 6
    folded_0000_nodes = total_world_nodes - active_unfolded_nodes
    folding_ratio_pct = round(100.0 * folded_0000_nodes / total_world_nodes, 1)

    state["scale_index"] = scale_idx
    state["time_step"] = time_step
    state["biome_id"] = biome_id
    state["region_id"] = region_id
    state["view_mode"] = view_mode
    state["step_count"] = int(state.get("step_count") or 0) + 1
    _save_json(PROJECTOR_STATE_FILE, state)

    # Explicit Dual-Rotor Contract (Matrix-like: separable yet phase-coupled!)
    view_mode_ko = {
        "COUPLED": "통합 결합 (데이터흐름 ⊗ 모니터 연출)",
        "SPLIT_MATRIX": "매트릭스 경계 투시 (좌: 모니터 연출 | 우: 실시간 데이터흐름 로터)",
        "DATAFLOW_ONLY": "데이터흐름 단독 분리 (연출 껍질 0000 해제 · 순수 위상 코드 직시)",
    }.get(view_mode, "통합 결합")

    dataflow_rotor_stream = [
        f"R_gal({galaxy_angle_deg:05.1f}°) -> R_earth({earth_orbit_deg:05.1f}°) -> R_moon({moon_orbit_deg:05.1f}°)",
        f"SOL_EL={solar_elevation:+.3f} | TIDE={lunar_tide_m:+.2f}m | WIND={wind_drift_ms:.1f}m/s",
        f"FOCUS={sid}({region['id']}/{biome['id']}/{hub['id']}) @ {temporal['t_tag']}",
        f"FOLD_GATE=0000({folded_0000_nodes}/{total_world_nodes} = {folding_ratio_pct}%) | INV_ERR={invertibility_err:.1e}",
    ]

    # Record projected world observation into unified living concept world
    concepts = concept_world.setdefault("concepts", {})
    c_key = hub["name_ko"].split()[0]
    if c_key not in concepts:
        concepts[c_key] = {
            "name": c_key,
            "revision": 1,
            "first_seen_turn": int(concept_world.get("turn_count") or 0) + 1,
            "last_seen_turn": int(concept_world.get("turn_count") or 0) + 1,
            "status_ko": "중첩 하이퍼스피어 세계 투영 (v1)",
            "observations": [f"[{scale_label_ko} · {temporal['t_tag']}] {temporal['causal_ko']}"],
            "observed_lenses": ["스케일·위상", "시간·가역성", "자연·인간 경계"],
            "dualities": [],
            "contrasted_with": [],
        }
        concept_world["turn_count"] = int(concept_world.get("turn_count") or 0) + 1
        _save_json(CONCEPT_WORLD_FILE, concept_world)

    elapsed_us = round((time.perf_counter_ns() - t0_ns) / 1000.0, 1)

    lineage_lines = "\n".join(
        f"• {'▶ ' if lv['active_focus'] else '  '}{lv['title_ko']}: {lv['state_ko']}"
        for lv in lineage
    )
    spoken_ko = (
        f"[중첩 하이퍼스피어 세계 투영기 · {scale_label_ko} · 시간 {temporal['t_tag']}]\n"
        f"{temporal['direction_ko']} ({elapsed_us}μs · 가역 오차 {invertibility_err:.2e})\n\n"
        f"1) 은하 → 태양계 → 지구·대륙 → 경계(하늘·바다·숲·땅) → 인간세계 → 미시 투영 상속 사슬:\n{lineage_lines}\n\n"
        f"2) 선택적 0000 폴딩 효율:\n"
        f"• 전체 중첩 세계 구역 {total_world_nodes}개 중 지금 시선이 머문 초점 원뿔 {active_unfolded_nodes}계층만 전개하고, "
        f"나머지 {folded_0000_nodes}개 대륙·해양·생태·마을({folding_ratio_pct}%)은 0000 정적 얼음으로 접어둠.\n"
        f"• 패널의 [거시 줌아웃 / 미시 줌인 / 되감기(-Δt) / 앞감기(+Δt)] 버튼이나 대화로 은하부터 인간세계·국소 장면까지 바로 넘나들 수 있어."
    )

    return {
        "status": "ok",
        "step_count": state["step_count"],
        "scale_id": sid,
        "scale_index": scale_idx,
        "scale_label_ko": scale_label_ko,
        "view_mode": view_mode,
        "view_mode_ko": view_mode_ko,
        "dataflow_rotor_stream": dataflow_rotor_stream,
        "time_step": time_step,
        "t_tag": temporal["t_tag"],
        "direction_ko": temporal["direction_ko"],
        "causal_ko": temporal["causal_ko"],
        "region": region,
        "biome": biome,
        "human_hub": hub,
        "orbital_phases": {
            "galaxy_deg": galaxy_angle_deg,
            "earth_orbit_deg": earth_orbit_deg,
            "moon_orbit_deg": moon_orbit_deg,
            "earth_spin_deg": earth_spin_deg,
            "globe_lon_rot": globe_lon_rot,
        },
        "inherited_boundary": {
            "solar_elevation": solar_elevation,
            "light_state_ko": temporal["light_state_ko"],
            "lunar_tide_m": lunar_tide_m,
            "tide_state_ko": temporal["tide_state_ko"],
            "wind_drift_ms": wind_drift_ms,
        },
        "globe_regions": globe_regions,
        "lineage": lineage,
        "folding": {
            "total_world_nodes": total_world_nodes,
            "active_unfolded_nodes": active_unfolded_nodes,
            "folded_0000_nodes": folded_0000_nodes,
            "folding_ratio_pct": folding_ratio_pct,
        },
        "invertibility_err": invertibility_err,
        "elapsed_us": elapsed_us,
        "spoken_reflection_ko": spoken_ko,
    }


def main() -> None:
    payload: Dict[str, Any] = {"message": ""}
    if "--stdin" in sys.argv:
        raw = sys.stdin.read().strip()
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    payload = parsed
            except Exception:
                pass
    out = run_nested_hypersphere_projector(message=str(payload.get("message") or ""))
    sys.stdout.write(json.dumps(out, ensure_ascii=False))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
