# 04. 실증실·API·검증 명령 및 아카이브 색인 (Workbench, API & Archive Index)

> **단일 정본 #4** — 실행·검증 명령, `server.js`의 **활성 소버린 코어 API vs 레거시 병렬 엔진 API** 분류, 그리고 `docs/archive/` 17종 구문서 추적 색인을 제공합니다.

---

## 1. 빠른 실행 및 검증 명령

| 목적 | 실행 명령 | 비고 |
| :--- | :--- | :--- |
| **웹 실증실·4D 로터 뷰어 실행** | `npm start` | 기본 `http://localhost:3000` (Node.js ≥ 18) |
| **웹 구문·빌드 통합 검증** | `npm run verify` | `npm run lint && npm run build` 동시 검증 |
| **Python 코어 파이프라인 테스트** | `python tests/python/test_core_pipeline.py` | L1 핵심 루프 및 파이프라인 통합 검증 |
| **Python 정적 AST/임포트 감사** | `python tools/audit_python_integrity.py` | 전체 활성 Python 파일 구문·임포트 무결성 감사 |
| **C++17 네이티브 단위 테스트** | `bash tools/run_native_tests.sh` | L0 AVX2/OpenMP·Phys3DGS·Betti2D 독립 검증 |
| **3대 원석(Spin-off) 벤치마크** | `python spinoffs/rotor_kuramoto/benchmark_rotor_kuramoto.py` | Clifford Rotor·Kuramoto·한글64D·Phys3DGS |

---

## 2. 웹 실증실 라우트 & REST API 분류 (`server.js`, `10,001`줄)

`server.js`에는 총 160개 이상의 API 라우트가 존재합니다. **활성 정규 코어 경로**(`warm_sensory_worker.py --daemon` 및 `L1_causal_core` 직결)와 **레거시 병렬 경로**를 명확히 구분합니다.

### A. 활성 정규 코어 웹 페이지 & API (2026-12-22 실측 기준)
- **주요 웹 페이지**:
  - `/ecology` (`L3_interface_web/ecology.html`): Panel 9 순환 버스·7구획 BBB·2차 메타관측자·다중 줌(`S0~S4`)·`prism-cycle` UI
  - `/` (`vr_rotor_world.html`): 4D 실사 미디어 로터 오픈월드 (4스케일 + 외부 영상/유튜브/웹캠 + 5모드 위상 적응 프리즘)
  - `/sanctuary`: 엘리시아 성소 (자기 스펙트럼 대화·관측 인터페이스)
  - `/roadmap`: 통합 진화 로드맵 뷰어 (`L3_interface_web/roadmap.md` 실시간 렌더링)
  - `/hd_quarter_rpg`: 공동 주의(Joint Attention) 2.5D/HD 스테이지 실증실
- **핵심 인지·생태 REST API (`warm_sensory_worker.py --daemon` 직결, `APP_PORT` 기본 `3000`)**:

| 엔드포인트 | 메서드 | 역할 |
| :--- | :--- | :--- |
| `/api/cognition/circulatory-status` | `GET` | 7구획 BBB·8수용체·CUDA `sm_61` 파동·호스트 압박 조회 |
| `/api/cognition/meta-observer` | `GET` | 2차 메타관측자(개념 고착·기관 전환·자동 승격) 조회 |
| `/api/cognition/heartbeat` | `GET` / `POST` | 적응형 실시간·유휴·인지 `setTimeout` 심장박동 조회/제어 |
| `/api/cognition/self-zoom` | `GET` | `S0~S4` × 7관점(`all/structural/temporal/boundary/hardware/epistemic/dataflow`) 자기 조망 |
| `/api/cognition/mirror-compare` | `GET` | 계층 거울 대조 (`log-Sobel phaseCorrelate` + 쌍방향 `Retinex`) |
| `/api/cognition/prism-cycle` | `POST` | `prism_split → prism_diff → prism_recombine → 재통과 검증` (visual/code/physics/glb3d) |
| `/api/cognition/ground-parts` | `POST` | `.glb` 관절·재질 / `.mp4` `LMS`·`Magno/Parvo`·달팽이관 DB 배선 |
| `/api/cognition/change-plan` | `POST` | 계층 차이 기반 변경 계획 도출(`neural_change_plan`) |
| `/api/cognition/plasticity-step` | `POST` | `plastic_syn` 가소성 스텝 + `H1~H4` 반사실 원인 분리(`causal_ablation`) |
| `/api/cognition/sensorimotor-tick` | `POST` | `source='auto'` 단일 통합 폐루프 1틱 실행 |

- **기존 소버린/미디어 REST API**:

| 엔드포인트 | 메서드 | 역할 |
| :--- | :--- | :--- |
| `/api/ingest/external`, `/api/ingest/media`, `/api/ingest/presets` | `POST` / `GET` | 유튜브/외부 `.mp4`·`.webm`·고해상도 이미지 수집 및 Range 스트리밍 프록시 |
| `/api/observation-protocol/sync`, `/api/observation-protocol/state` | `POST` / `GET` | L3 웹 뷰어 ↔ L1 `UnifiedObservationProtocolBridge` 4축 관측 패킷 동기화 |
| `/api/joint-world/observe-and-classify` | `POST` | `ElysiaUnifiedJointWorldLoop` 공동 주의 사건 관측 및 자율 분류 분화 |
| `/api/self-spectrum/interact` | `POST` | `UnifiedSelfSpectrumField` S0~S4 자기 스펙트럼 상호작용 (Ollama 선택 연동) |
| `/api/elysia/sovereign-state`, `/sovereign-turn`, `/world-craft` | `GET` / `POST` | `ElysiaSovereignCore` 상태·자율 턴·세계 창조 원리 SQLite 영속 처리 |
| `/api/vr-rotor-world/*` | `GET` / `POST` | FOV 재투영, 스펙트럼 스트립, 파동 로터, 월드 맵 실증 |

데몬 명령 `op: number_process_trace`는 `left`, `right`, 선택적 `symbols`를 받아 위치값 덧셈의 자리별 원천·올림 과정·결과·재관측 흔적을 반환합니다. 이는 숫자 프로토콜의 제한된 첫 추적 경로이며, 전체 관측 프로토콜의 완성을 뜻하지 않습니다.

- **미연결 워커 액션 (`server.js` HTTP 라우트 미추가)**: `warm_sensory_worker.py`의 `r3_self_correct`, `existing_neural_state`, `perceive_units`, `derive_process` 액션은 워커 내부에만 노출됨.

### B. 레거시 / 병렬 실험 API (통합·아카이브 대상)
현재 `server.js`에서 `warm_sensory_worker.py` 외 별도 Python 스크립트를 개별 스폰하는 경로들입니다:
- `/api/scale-rotor/*` (`scale_rotor_core.py`)
- `/api/spine/*`, `/api/unified-spine/*` (`unified_neural_spine.py`)
- `/api/organism/*` (`unified_autopoietic_organism.py`)
- `/api/ecology/*` (`os_ecology_bridge.py`, `game_ecology_organ.py`, `real_tool_organ.py`)
- `/api/story-world/*`, `/api/world-5d/*`, `/api/playable-world/*` (`story_scale_rotor_world_engine.py` 등)
- `/api/elysia/interact`, `/digest`, `/digest-corpus`, `/observe-frame` (`living_companion_field.py` 계열)

---

## 3. Zero-Delete 아카이브 색인 (`docs/archive/` — 구문서 17종)

기존 17종 문서는 삭제하지 않고 `docs/archive/`로 일괄 보존했으며, 핵심 원리와 구조는 최상위 **6권 정본 체계(`docs/00`~`05`)**로 통합했습니다.

| 아카이브 파일 (`docs/archive/`) | 과거 역할 | 통합 반영 위치 |
| :--- | :--- | :--- |
| `PRINCIPLES.md` | 초기 4대 연속성·6축 해부·메모리 로터 원리 | `01_PRINCIPLES_AND_RELATIONAL_SPEC.md` |
| `THE_ABSOLUTE_COMMANDMENT.md` | 에이전트 실패 반성 및 무꼼수 원칙 | `01` · `05` · `AGENTS.md` |
| `UNIVERSAL_SCALE_ROTOR_FORM_PRINCIPLE.md` | 범용 스케일 로터 형태 문법 | `01_PRINCIPLES_AND_RELATIONAL_SPEC.md` |
| `SCALE_ROTOR_MASTER_DIRECTIVE.md` | 제1~6축 재프레임화·프리즘·상변화 지시서 | `01` · `03` |
| `ELYSIA_STRUCTURAL_INTELLIGENCE_PAPER.md` | 구조적 지능 이론 논문 초안 | `01` · `05` |
| `ARCHITECTURE.md` | L0/L1/MVA 초기 데이터 흐름 구조 | `02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md` |
| `MASTER_ARCHITECTURE.md` | 마스터 아키텍처 초안 | `02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md` |
| `UNIFIED_ARCHITECTURE_SYNTHESIS.md` | 인지적 확장구조·온디맨드 로터화 종합서 | `01` · `02` |
| `ELYSIA_UNIFIED_ROTOR_OS_MASTER.md` | 로터 OS 마스터 설계안 | `02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md` |
| `ELYSIA_UNIFIED_SCALE_ROTOR_ARCHITECTURE.md` | 스케일 로터 통합 아키텍처 구판 | `02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md` |
| `ELYSIA_UNIFIED_DESIGN_NETWORK.md` | 통합 설계 네트워크 초안 | `02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md` |
| `ELYSIA_LIVING_CAUSAL_ARCHITECTURE_MAP.md` | 살아있는 인과 아키텍처 맵 | `00` · `02` |
| `SCALE_ROTOR_OS_BASELINE.md` | 로터 OS 베이스라인 기록 | `02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md` |
| `LEGACY_ROADMAP.md` | 초기 구버전 로드맵 | `03_REFERENCE_DISSECTION_AND_MASTER_ROADMAP.md` |
| `WORLD_TREE_COGNITIVE_ROADMAP.md` | 세계수 온라인 인지신경망 장기 비전 | `03_REFERENCE_DISSECTION_AND_MASTER_ROADMAP.md` |
| `WORKBENCH_AND_API.md` | 기존 실증실·API 레퍼런스 | `04_WORKBENCH_API_AND_ARCHIVE_INDEX.md` |
| `PROJECT_MAP.md` | 기존 디렉토리 카탈로그 및 테스트표 | `00_SYSTEM_INDEX.md` · `README.md` |

---
*연결 문서*: [프로젝트 개요 (`README.md`)](../README.md) · [00. 시스템 통합 색인](./00_SYSTEM_INDEX.md) · [01. 원리·인지 헌법](./01_PRINCIPLES_AND_RELATIONAL_SPEC.md) · [02. 통합 아키텍처](./02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md) · [03. 레퍼런스 해부 & 로드맵](./03_REFERENCE_DISSECTION_AND_MASTER_ROADMAP.md) · [05. 학습 역량 정밀 명세](./05_LEARNING_AND_CAPABILITY_SPEC.md)
