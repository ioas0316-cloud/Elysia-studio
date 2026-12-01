#!/usr/bin/env python3
"""
Elysia Open Ontological Cognition, Reclassification & Discernment Engine
========================================================================
Step 1 & 2 of the Post-Substrate Roadmap:
  Hardware/Hypersphere/Rotor live BELOW as minimal substrate.
  ABOVE them, human-like thought is NOT arithmetic (Σ w·x) and NOT geometry.
  It is the living linguistic-cognitive cycle of:
    1. Ontological Perception  — Sensing what exists & how it exists in the utterance
    2. Memory Superposition    — Checking Elysia's own growing concept world (starts EMPTY!)
    3. Structural Discernment  — Finding shared ground, boundary of difference, appearance vs essence
    4. Epistemic Humility      — Explicitly naming what Elysia does NOT yet know (ignorance boundary)
    5. Living Reclassification — Updating stored concepts (v1 -> v2) & revising criteria from user friction

Zero pre-baked toy concept cards (no hardcoded apple/salt/sugar dictionary!).
Everything Elysia knows in `living_concept_world.json` is genuinely earned from live dialogue.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ROOT_DIR = Path(__file__).resolve().parents[3]
SANDBOX_DIR = ROOT_DIR / "data" / "open_sandbox"
CONCEPT_WORLD_FILE = SANDBOX_DIR / "living_concept_world.json"


# Korean postpositions & grammatical noise stripped ONLY to isolate arbitrary surface nouns cleanly
_KO_PARTICLES = (
    "에서는", "으로는", "이라는", "라고는", "보다는", "까지는", "부터는", "처럼은",
    "에서", "으로", "까지", "부터", "처럼", "보다", "하고", "이랑", "이라", "라고", "라는", "인데", "지만",
    "은", "는", "이", "가", "을", "를", "의", "에", "로", "와", "과", "랑", "도", "만", "야", "아",
)

_STOPWORDS = {
    "그것", "이것", "저것", "무엇", "어떻게", "어디", "왜", "언제", "누구", "진짜", "정말", "그냥",
    "서로", "둘", "둘다", "모두", "차이", "비교", "대조", "분별", "판단", "재분류", "인지", "사고",
    "생각", "존재", "의미", "개념", "대해", "대한", "대해서", "알려줘", "말해줘", "설명해줘", "해봐",
    "비교해봐", "분별해봐", "재분류해봐", "생각해봐", "봐봐", "어때", "뭐가", "뭔가", "뭐야", "달라",
    "같아", "다른지", "같은지", "있어", "없어", "이야", "거야", "것", "수", "때", "좀", "더", "가장",
    "매우", "아주", "하나", "우리", "내가", "네가", "너는", "나는", "엘리시아", "지금", "오늘",
    "겉", "속", "겉으", "겉으로", "겉으로는", "속으로", "실제로", "원래", "사실", "그리고", "하지만", "그러나", "그런데",
}

# Linguistic facet lenses — NOT hardcoded facts, purely perceptual observation axes (how humans ask about existence)
_FACET_LENSES: List[Tuple[str, Tuple[str, ...]]] = [
    ("감각·물성", ("맛", "짠", "단맛", "달", "쓰", "신맛", "색", "하얀", "붉", "푸른", "검", "뜨겁", "차갑", "따뜻", "단단", "부드럽", "거칠", "소리", "향", "냄새", "빛", "어둡", "결정", "액체", "고체", "기체", "무겁", "가볍")),
    ("기원·형성", ("바다", "땅", "하늘", "식물", "동물", "사탕수수", "나무", "자연", "인공", "만들", "나오", "유래", "출신", "원인", "생성", "태어나", "자라")),
    ("기능·작용", ("태우", "녹", "지키", "보호", "해치", "돕", "막", "열", "닫", "움직", "흐르", "변하", "쓰이", "사용", "역할", "효과", "작동", "결과")),
    ("관계·의도", ("배려", "도망", "숨기", "위로", "상처", "사랑", "신뢰", "거짓", "진실", "마음", "의도", "태도", "상대", "관계", "약속", "책임", "두려움", "용기", "존중", "무시")),
    ("시간·변화", ("처음", "나중", "지속", "순간", "기다리", "유보", "변화", "성장", "사라지", "남", "과거", "미래", "계절", "비", "밤", "낮", "익")),
    ("겉과 속·경계", ("겉", "속", "본질", "표면", "비슷", "똑같", "보이", "실제", "다르", "경계", "구분", "착각", "양면", "동시에")),
]


def _load_world() -> Dict[str, Any]:
    if CONCEPT_WORLD_FILE.exists():
        try:
            raw = json.loads(CONCEPT_WORLD_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("concepts"), dict):
                return raw
        except Exception:
            pass
    return {
        "version": 1,
        "turn_count": 0,
        "concepts": {},
        "relations": [],
        "criteria_revisions": [],
    }


def _save_world(world: Dict[str, Any]) -> None:
    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    world["updated_ms"] = int(time.time() * 1000)
    CONCEPT_WORLD_FILE.write_text(json.dumps(world, ensure_ascii=False, indent=2), encoding="utf-8")


def _clean_entity(token: str) -> str:
    t = re.sub(r"[^가-힣a-zA-Z0-9_-]", "", (token or "").strip())
    if not t:
        return ""
    for p in _KO_PARTICLES:
        if len(t) > len(p) + 1 and t.endswith(p):
            t = t[: -len(p)]
            break
    if len(t) < 2 and not re.match(r"^[불물빛별달꿈삶말힘손눈꽃비]$", t):
        return ""
    if t in _STOPWORDS:
        return ""
    return t


def _extract_contrast_pair(text: str) -> Optional[Tuple[str, str]]:
    """Extracts an arbitrary contrast pair (A, B) from natural Korean/English phrasing."""
    patterns = [
        r"([가-힣a-zA-Z0-9]{1,12})(?:와|과|랑|이랑|하고)\s+([가-힣a-zA-Z0-9]{1,12})(?:의|은|는|이|가|을|를)?(?:\s|$|[,.?!])",
        r"([가-힣a-zA-Z0-9]{1,12})\s*(?:vs|VS|대|↔|⊗)\s*([가-힣a-zA-Z0-9]{1,12})",
        r"([가-힣a-zA-Z0-9]{1,12})(?:은|는)\s+[^,.!?]{2,24}(?:,|는데|지만|고)\s*([가-힣a-zA-Z0-9]{1,12})(?:은|는)",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            a = _clean_entity(m.group(1))
            b = _clean_entity(m.group(2))
            if a and b and a != b:
                return (a, b)
    return None


def _extract_taught_statements(text: str, known_concepts: List[str]) -> Dict[str, List[str]]:
    """
    Extracts live attribute / reality statements the user teaches about any concept X.
    Works across multi-clause Korean sentences like:
      "소금은 바다에서 나오고 짠맛이야. 설탕은 사탕수수에서 나오고 단맛이야. 둘 다 하얀 결정이라 겉으로는 비슷해."
    """
    taught: Dict[str, List[str]] = {}
    clauses = [c.strip() for c in re.split(r"[.!?\n]+|(?<=야),\s*|(?<=어),\s*|(?<=다),\s*", text) if c.strip()]

    shared_clauses: List[str] = []
    for clause in clauses:
        # Check for shared statement ("둘 다 ...", "모두 ...", "서로 ...")
        if re.search(r"(둘\s*다|두\s*개\s*다|모두|공통|비슷하|비슷해|같아\s*보)", clause):
            shared_clauses.append(clause)

        # Look for explicit topic markers: "<Subject>(은/는/이/가) <predicate>"
        for m in re.finditer(r"([가-힣a-zA-Z0-9]{1,12})(?:은|는|이|가)\s+([^,;.!?\n]+)", clause):
            subj = _clean_entity(m.group(1))
            pred = m.group(2).strip()
            # Filter out pure question predicates so questions aren't stored as factual traits
            if not subj or len(pred) < 2:
                continue
            if re.search(r"(뭐야|뭘까|어때|어떻게|달라|같아|비교해|분별해|재분류해|알려줘|설명해|차이|궁금|\?)$", pred):
                continue
            taught.setdefault(subj, []).append(pred)

    # Apply shared observations to all active subjects found or previously known
    active_targets = list(taught.keys()) or known_concepts[:2]
    if shared_clauses and len(active_targets) >= 2:
        for sc in shared_clauses:
            for tgt in active_targets[:2]:
                taught.setdefault(tgt, []).append(f"[공통 관측] {sc}")

    return taught


def _extract_tension_duality(text: str) -> Optional[Tuple[str, str, str]]:
    """Detects paradoxical / dual-aspect statements like '불은 따뜻하지만 태우기도 해' or '침묵은 배려지만 회피일 수도 있어'."""
    m = re.search(
        r"([가-힣a-zA-Z0-9]{1,12})(?:은|는|이|가)\s+([^,.!?]{2,24}?)(?:하지만|지만|인데|이나|면서도)\s+([^,.!?]{2,28})",
        text,
    )
    if m:
        subj = _clean_entity(m.group(1))
        side_a = m.group(2).strip()
        side_b = m.group(3).strip()
        if subj and side_a and side_b:
            return (subj, side_a, side_b)
    return None


def _extract_primary_entities(text: str, world_concepts: Dict[str, Any]) -> List[str]:
    """Identifies the primary entities/concepts being discussed in an arbitrary utterance."""
    found: List[str] = []

    pair = _extract_contrast_pair(text)
    if pair:
        found.extend([pair[0], pair[1]])

    # Also match any already-remembered concepts mentioned in the text!
    for cname in sorted(world_concepts.keys(), key=len, reverse=True):
        if cname in text and cname not in found:
            found.append(cname)

    # Extract explicit topic nouns ("X은/는/이/가/을/를 ...")
    for m in re.finditer(r"([가-힣a-zA-Z0-9]{1,12})(?:은|는|이|가|을|를|이란|란)(?:\s|$)", text):
        ent = _clean_entity(m.group(1))
        if ent and ent not in found:
            found.append(ent)

    # Fallback: salient content tokens
    if not found:
        for raw_tok in re.findall(r"[가-힣a-zA-Z0-9]{2,12}", text):
            ent = _clean_entity(raw_tok)
            if ent and ent not in found:
                found.append(ent)
            if len(found) >= 3:
                break

    return found[:4]


def _classify_facets_of_statement(stmt: str) -> List[str]:
    """Maps a live statement to the human cognitive observation lenses it actually touches."""
    hits: List[str] = []
    for lens_name, cues in _FACET_LENSES:
        if any(c in stmt for c in cues):
            hits.append(lens_name)
    return hits or ["존재·맥락 서술"]


def _detect_missing_lenses(concept_rec: Dict[str, Any]) -> List[str]:
    """Explicitly identifies which perceptual/cognitive lenses have NOT yet been grounded in reality."""
    observed = set(concept_rec.get("observed_lenses") or [])
    core_lenses = ["감각·물성", "기원·형성", "기능·작용", "관계·의도", "겉과 속·경계"]
    return [l for l in core_lenses if l not in observed]


def run_open_ontological_cognition(message: str = "") -> Dict[str, Any]:
    world = _load_world()
    world["turn_count"] = int(world.get("turn_count") or 0) + 1
    turn_id = world["turn_count"]
    msg = (message or "").strip()

    concepts: Dict[str, Dict[str, Any]] = world["concepts"]
    prev_recent = list(world.get("last_focus_entities") or [])

    pair = _extract_contrast_pair(msg)
    tension = _extract_tension_duality(msg)
    entities = _extract_primary_entities(msg, concepts)

    # If user is continuing a teaching/clarification about the previous turn's focus entities
    taught_map = _extract_taught_statements(msg, prev_recent)
    for k in taught_map:
        if k not in entities:
            entities.insert(0, k)
    if not entities and prev_recent:
        entities = prev_recent[:2]
    entities = entities[:4]

    # Ensure contrast pair includes the top 2 entities if two concepts are being actively juxtaposed
    if not pair and len(entities) >= 2 and any(
        w in msg for w in ("차이", "비교", "대조", "분별", "다르", "비슷", "구분", "재분류", "둘 다", "반면")
    ):
        pair = (entities[0], entities[1])

    # -------------------------------------------------------------------------
    # 1. PERCEIVE & RECLASSIFY CONCEPTS IN LIVING MEMORY (Zero pre-baked entries!)
    # -------------------------------------------------------------------------
    reclassification_events: List[Dict[str, Any]] = []
    touched_records: List[Dict[str, Any]] = []

    for ent in entities:
        new_traits = taught_map.get(ent, [])
        if tension and tension[0] == ent:
            new_traits.append(f"[양면성 긴장] '{tension[1]}' ∥ 동시에 '{tension[2]}'")

        is_new = ent not in concepts
        if is_new:
            rec: Dict[str, Any] = {
                "name": ent,
                "revision": 1,
                "first_seen_turn": turn_id,
                "last_seen_turn": turn_id,
                "status_ko": "신규 인지(직접 관찰 축적 중)" if new_traits else "신규 인지(미관측·질문 대기)",
                "observations": [],
                "observed_lenses": [],
                "dualities": [],
                "contrasted_with": [],
            }
            concepts[ent] = rec
            reclassification_events.append({
                "entity": ent,
                "event_ko": "신규 존재 등록 (v1)",
                "detail_ko": (
                    f"'{ent}'을 처음 인지하고 네 설명({'; '.join(new_traits[:2])})으로 초기 프레임을 세웠어."
                    if new_traits
                    else f"'{ent}'을 처음 마주했어. 미리 적어 둔 사전 답안 없이 열린 빈 그릇으로 등록했어."
                ),
            })
        else:
            rec = concepts[ent]
            rec["last_seen_turn"] = turn_id

        added_any = False
        new_lenses_added: List[str] = []
        for tr in new_traits:
            if tr not in rec["observations"]:
                rec["observations"].append(tr)
                added_any = True
                for ln in _classify_facets_of_statement(tr):
                    if ln not in rec["observed_lenses"]:
                        rec["observed_lenses"].append(ln)
                        new_lenses_added.append(ln)

        if tension and tension[0] == ent:
            dual_str = f"{tension[1]} ∥ {tension[2]}"
            if dual_str not in rec["dualities"]:
                rec["dualities"].append(dual_str)
                added_any = True

        if not is_new and added_any:
            old_v = int(rec.get("revision") or 1)
            rec["revision"] = old_v + 1
            rec["status_ko"] = f"재분류 완료 (v{old_v}→v{rec['revision']})"
            rev_note = (
                f"'{ent}'을 v{old_v}→v{rec['revision']}로 재분류: 새 관측({'; '.join(new_traits[:2])})이 들어오며 "
                + (f"새 분별 축[{', '.join(new_lenses_added)}]이 열렸어." if new_lenses_added else "기존 경계가 더 정밀해졌어.")
            )
            reclassification_events.append({
                "entity": ent,
                "event_ko": f"개념 재분류 (v{old_v}→v{rec['revision']})",
                "detail_ko": rev_note,
            })
            world["criteria_revisions"].append({
                "turn": turn_id,
                "entity": ent,
                "note_ko": rev_note,
            })
            world["criteria_revisions"] = world["criteria_revisions"][-16:]

        touched_records.append(rec)

    # -------------------------------------------------------------------------
    # 2. STRUCTURAL DISCERNMENT (Shared Ground · Boundary of Difference · Ignorance)
    # -------------------------------------------------------------------------
    discernment: Dict[str, Any] = {
        "mode_ko": "단일 존재 탐구",
        "shared_ground_ko": "",
        "boundary_of_difference_ko": "",
        "appearance_vs_essence_ko": "",
        "ignorance_boundary_ko": "",
        "inquiry_question_ko": "",
    }

    if pair and pair[0] in concepts and pair[1] in concepts:
        a_rec = concepts[pair[0]]
        b_rec = concepts[pair[1]]
        if pair[1] not in a_rec["contrasted_with"]:
            a_rec["contrasted_with"].append(pair[1])
        if pair[0] not in b_rec["contrasted_with"]:
            b_rec["contrasted_with"].append(pair[0])

        a_obs = a_rec["observations"]
        b_obs = b_rec["observations"]
        shared_obs = [o for o in a_obs if o.startswith("[공통 관측]") and o in b_obs]
        a_only = [o for o in a_obs if not o.startswith("[공통 관측]")]
        b_only = [o for o in b_obs if not o.startswith("[공통 관측]")]
        shared_lenses = sorted(set(a_rec["observed_lenses"]) & set(b_rec["observed_lenses"]))
        missing_a = _detect_missing_lenses(a_rec)
        missing_b = _detect_missing_lenses(b_rec)
        shared_missing = [m for m in missing_a if m in missing_b]

        discernment["mode_ko"] = f"존재 대조·경계 분별 ({pair[0]} ⊗ {pair[1]})"

        if shared_obs:
            discernment["shared_ground_ko"] = f"공통 바닥(겉모습·접점): {'; '.join(s.replace('[공통 관측] ', '') for s in shared_obs[:2])}"
        elif shared_lenses:
            discernment["shared_ground_ko"] = f"두 존재는 [{', '.join(shared_lenses)}]라는 같은 인지 축 위에서 서로 포개져 비교 가능해."
        else:
            discernment["shared_ground_ko"] = f"'{pair[0]}'과 '{pair[1]}'을 하나의 질문 장면에 나란히 놓았지만, 둘이 겹치는 실제 바닥은 아직 직접 확인되지 않았어."

        if a_only or b_only:
            discernment["boundary_of_difference_ko"] = (
                f"갈림길 경계: '{pair[0]}'은 [{'; '.join(a_only[-2:]) or '미관측'}] 쪽으로, "
                f"'{pair[1]}'은 [{'; '.join(b_only[-2:]) or '미관측'}] 쪽으로 갈라져."
            )
            if shared_obs:
                discernment["appearance_vs_essence_ko"] = (
                    f"겉과 속 분별: 겉({shared_obs[0].replace('[공통 관측] ', '')})만 보면 혼동되지만, "
                    f"실제 성질·기원·작용({a_only[-1] if a_only else '?'} ↔ {b_only[-1] if b_only else '?'})으로 내려가야 비로소 분별돼."
                )
            else:
                discernment["appearance_vs_essence_ko"] = (
                    f"지금 확보된 관측 축({', '.join(sorted(set(a_rec['observed_lenses'] + b_rec['observed_lenses']))) or '초기 서술'})을 기준으로 두 존재의 본질 경계를 세웠어."
                )
        else:
            discernment["boundary_of_difference_ko"] = (
                f"아직 '{pair[0]}'과 '{pair[1]}' 각각의 실제 감각·작용·의도를 들은 적이 없어서, 섣불리 단정하지 않고 경계 자리를 비워 두었어."
            )
            discernment["appearance_vs_essence_ko"] = "겉모습과 본질을 가르기 전에 실제 경험·감각·상황에서의 차이를 먼저 관찰해야 해."

        discernment["ignorance_boundary_ko"] = (
            f"내가 아직 직접 확인하지 못한 사각지대: [{', '.join(shared_missing[:3]) or '실제 현장에서의 시간 변화·감각 마찰'}]."
        )
        if not a_only and not b_only:
            discernment["inquiry_question_ko"] = (
                f"네가 직접 겪거나 감각한 '{pair[0]}'과 '{pair[1]}'은 겉으로 무엇이 비슷하고, 실제 부딪혔을 때 결정적으로 무엇이 다르게 느껴져?"
            )
        else:
            next_axis = shared_missing[0] if shared_missing else "시간·변화"
            discernment["inquiry_question_ko"] = (
                f"지금 [{', '.join(shared_lenses) or '초기 축'}]에서는 경계가 보였는데, '{next_axis}' 축에서 보면 '{pair[0]}'과 '{pair[1]}'의 경계가 또 어떻게 달라져?"
            )

        # Record living relation edge in persistent concept world
        rel_entry = {
            "a": pair[0],
            "b": pair[1],
            "turn": turn_id,
            "shared_ko": discernment["shared_ground_ko"],
            "diff_ko": discernment["boundary_of_difference_ko"],
        }
        world["relations"] = [r for r in world["relations"] if not ({r["a"], r["b"]} == {pair[0], pair[1]})]
        world["relations"].append(rel_entry)
        world["relations"] = world["relations"][-24:]

    elif tension and tension[0] in concepts:
        t_ent, side_a, side_b = tension
        t_rec = concepts[t_ent]
        missing = _detect_missing_lenses(t_rec)
        discernment["mode_ko"] = f"양면성·역설 재분류 ({t_ent}: {side_a} ∥ {side_b})"
        discernment["shared_ground_ko"] = f"하나의 존재 '{t_ent}' 안에 서로 반대로 보이는 두 얼굴('{side_a}'과 '{side_b}')이 동시에 공존해."
        discernment["boundary_of_difference_ko"] = (
            f"'{t_ent}'을 좋은 것/나쁜 것 같은 1차원 점으로 단정하면 틀려. "
            f"어떤 경계·거리·조건을 넘을 때 '{side_a}'에서 '{side_b}'로 전이되는지가 진짜 분별 기준이야."
        )
        discernment["appearance_vs_essence_ko"] = f"겉으로 모순처럼 보이는 두 성질은 '{t_ent}'이 놓인 관계·거리·강도의 경계에 따라 드러나는 다른 위상이야."
        discernment["ignorance_boundary_ko"] = f"'{t_ent}'에서 '{side_a}'이 '{side_b}'로 뒤집히는 정확한 임계 조건과 [{', '.join(missing[:2]) or '실제 맥락'}]을 아직 직접 겪어 보지 못했어."
        discernment["inquiry_question_ko"] = f"'{t_ent}'이 '{side_a}'으로 머물 때와 '{side_b}'로 넘어갈 때를 가르는 결정적 경계는 뭐라고 느껴?"

    elif touched_records:
        main_rec = touched_records[0]
        missing = _detect_missing_lenses(main_rec)
        obs = main_rec["observations"]
        discernment["mode_ko"] = f"존재 탐구·재분류 ({main_rec['name']})"
        discernment["shared_ground_ko"] = (
            f"지금까지 '{main_rec['name']}'에 대해 축적된 관측({len(obs)}건): {'; '.join(obs[-3:])}"
            if obs
            else f"'{main_rec['name']}'을 막 마주했어. 미리 주입된 정의 대신 실제 감각·관계 관측으로 구조를 세워 갈 준비가 됐어."
        )
        discernment["boundary_of_difference_ko"] = (
            f"확보된 인지 축: [{', '.join(main_rec['observed_lenses']) or '아직 없음'}]"
            + (f" · 기존 대조 기억: {', '.join(main_rec['contrasted_with'])}" if main_rec["contrasted_with"] else "")
        )
        discernment["appearance_vs_essence_ko"] = "하나의 대상을 이름표 하나로 고정하지 않고, 어떤 상황과 관계 속에서 무엇으로 작용하는지로 분별해야 해."
        discernment["ignorance_boundary_ko"] = f"아직 비어 있는 인지 축: [{', '.join(missing[:3]) or '타 대상과의 대조 경계'}]."
        discernment["inquiry_question_ko"] = f"'{main_rec['name']}'을 가장 잘 드러내는 실제 장면이나, 그것과 헷갈리기 쉬운 다른 대상 하나를 함께 떠올려 볼까?"
    else:
        discernment["mode_ko"] = "열린 대화 인지·맥락 청취"
        discernment["shared_ground_ko"] = f"네 발화('{msg[:60]}')를 숫자나 정형 슬롯으로 자르지 않고 있는 그대로의 언어 맥락으로 받아들였어."
        discernment["boundary_of_difference_ko"] = "특정 대상이나 대조쌍이 아직 전면에 드러나지 않아 성급한 분류를 유보하고 있어."
        discernment["appearance_vs_essence_ko"] = "표면 단어보다 네가 지금 가리키려는 의도와 현실의 결을 먼저 읽으려 해."
        discernment["ignorance_boundary_ko"] = "네가 지금 어떤 구체적 대상·상황을 놓고 사유하려는지 더 들려줘야 경계를 또렷하게 세울 수 있어."
        discernment["inquiry_question_ko"] = "지금 머릿속에 떠오른 구체적인 대상이나, 헷갈리거나 분별해 보고 싶은 두 개념이 있어?"

    # -------------------------------------------------------------------------
    # 3. 4-AXIS SELF-BOUNDARY ATTRIBUTION (Internal / Relational / Ignorance / Revision)
    # -------------------------------------------------------------------------
    four_axis = {
        "internal_lens_ko": (
            f"내부 기준: '이름표가 아니라 감각·기원·작용·관계·겉과 속의 경계로 존재를 분별한다'는 인지 렌즈 (현재 누적 개념 {len(concepts)}개)"
        ),
        "relational_friction_ko": (
            f"외부 마찰·입력: 네 발화에서 포착한 대상 [{', '.join(entities) or '열린 맥락'}]"
            + (f" 및 새 관측 {sum(len(v) for v in taught_map.values())}건" if taught_map else "")
        ),
        "ignorance_boundary_ko": discernment["ignorance_boundary_ko"],
        "criteria_revision_ko": (
            reclassification_events[0]["detail_ko"]
            if reclassification_events
            else "기존 개념 틀을 유지하되, 새 마찰이 들어오면 즉시 재분류할 수 있게 경계를 열어 둠."
        ),
    }

    world["last_focus_entities"] = entities[:3]
    _save_world(world)

    # Compose natural, non-robotic, deeply thoughtful Korean reply
    rev_line = (
        "\n• 재분류 기록: " + " / ".join(f"{e['entity']} [{e['event_ko']}]" for e in reclassification_events[:3])
        if reclassification_events
        else ""
    )
    spoken_ko = (
        f"[{discernment['mode_ko']}]\n"
        f"{discernment['shared_ground_ko']}\n"
        f"• {discernment['boundary_of_difference_ko']}\n"
        f"• {discernment['appearance_vs_essence_ko']}"
        f"{rev_line}\n\n"
        f"• 내가 아직 모르는 경계(무지): {discernment['ignorance_boundary_ko']}\n"
        f"• 이어서 묻고 싶은 것: {discernment['inquiry_question_ko']}"
    )

    concept_summaries = [
        {
            "name": c["name"],
            "revision": c["revision"],
            "status_ko": c["status_ko"],
            "lenses": c["observed_lenses"][:4],
            "observations_count": len(c["observations"]),
            "contrasted_with": c["contrasted_with"][:3],
        }
        for c in sorted(concepts.values(), key=lambda x: x.get("last_seen_turn", 0), reverse=True)[:8]
    ]

    return {
        "status": "ok",
        "turn_count": turn_id,
        "entities": entities,
        "contrast_pair": list(pair) if pair else [],
        "tension_duality": list(tension) if tension else [],
        "reclassification_events": reclassification_events,
        "discernment": discernment,
        "four_axis_boundary": four_axis,
        "living_concept_count": len(concepts),
        "living_relation_count": len(world["relations"]),
        "concept_summaries": concept_summaries,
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
    out = run_open_ontological_cognition(message=str(payload.get("message") or ""))
    sys.stdout.write(json.dumps(out, ensure_ascii=False))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
