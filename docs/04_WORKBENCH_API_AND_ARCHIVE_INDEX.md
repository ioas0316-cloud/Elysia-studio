# 04. 실증실·API·검증 명령 및 아카이브 색인 (Workbench, API & Archive Index)

> **단일 정본 #4** — 실행·검증 명령, 웹 실증실 라우트 및 REST API 명세, 그리고 단일 체계 재구성 과정에서 `docs/archive/` 로 무손실 보존된 기존 17종 문서의 추적 색인을 제공합니다.

---

## 1. 빠른 실행 및 검증 명령

| 목적 | 실행 명령 | 비고 |
| :--- | :--- | :--- |
| **웹 실증실·4D 로터 뷰어 실행** | `npm start` | 기본 `http://localhost:3000` (Node.js ≥ 18) |
| **웹 구문·빌드 통합 검증** | `npm run verify` | `npm run lint && npm run build` 동시 검증 |
| **Python 코어 파이프라인 테스트** | `python3 tests/python/test_core_pipeline.py` | L1 정규 인과 코어 핵심 루프 검증 |
| **Python 정적 AST/임포트 감사** | `python3 tools/audit_python_integrity.py` | 전체 활성 Python 파일 구문·임포트 무결성 감사 |
| **C++17 네이티브 단위 테스트** | `bash tools/run_native_tests.sh` | L0 AVX2/OpenMP·Phys3DGS·Betti2D 검증 |
| **3대 원석(Spin-off) 벤치마크** | `python3 spinoffs/rotor_kuramoto/benchmark_rotor_kuramoto.py` | Clifford Rotor·Kuramoto·한글64D·Phys3DGS 벤치마크 |

---

## 2. 웹 실증실 주요 라우트 & REST API

### 주요 웹 페이지 (`server.js`)
- **`/`**: 엘리시아 4D 실사 미디어 로터 오픈월드 (`vr_rotor_world.html`) — 4스케일(대륙·천체·지역·마을), 외부 실세계 영상/유튜브/웹캠 투입, 5모드 위상 적응 프리즘.
- **`/sanctuary`**: 엘리시아 성소 (대화·자율 주권 관측 인터페이스).
- **`/roadmap`**: 통합 진화 로드맵 뷰어 (`L0_substrate/mva/static/roadmap.md` 실시간 렌더링, 본 정본 #3과 동기화).
- **`/topology` · `/dashboard` · `/manifestation` · `/ecology` · `/world-tree` · `/game4k`**: 위상장·공명 대시보드·현현 캔버스·생태/4K 영상 로터 보조 실증 페이지.

### 핵심 REST API
| 엔드포인트 | 메서드 | 역할 |
| :--- | :--- | :--- |
| `/api/ingest/external` | `POST` | 유튜브 URL(oEmbed + 고해상도 프레임), 공개 `.mp4`/`.webm` 영상, 고해상도 외부 이미지 수집 및 프록시 메타 반환 |
| `/api/ingest/media` | `GET` | 외부 실사 영상/이미지 Range 스트리밍 프록시 (CORS 안전 GPU 텍스처 공급) |
| `/api/ingest/presets` | `GET` | 실세계 미디어 검증 프리셋 목록 반환 |
| `/api/elysia/world-craft` | `POST` | 세계 창조 원리(`bootstrap`, `from_image`, `from_intent`, `from_uploaded_image`, `self_revise`, `combine`, `project_seasonal_rotor`, `load_organ`) SQLite 영속 처리 |
| `/api/elysia/sovereign-state` · `/sovereign-turn` · `/digest` | `GET` / `POST` | 엘리시아 소버린 상태 조회, 자율 턴 실행, 외부 자원 소화 처리 |
| `/api/scale-rotor/*` | `GET` / `POST` | 스케일 로터 상태·스텝·벤치마크·대조 관측·통합 데이터플로우 실증 API |

---

## 3. Zero-Delete 아카이브 색인 (`docs/archive/` — 구문서 17종)

`AGENTS.md` 제8원칙(파편화 금지)에 따라 중복·경쟁하던 기존 17종 문서를 삭제하지 않고 `docs/archive/` 로 일괄 보존했으며, 모든 핵심 원리와 설계 맥락은 최상위 **4권 단일 정본 체계(`01`~`04`)** 로 통합했습니다.

| 아카이브 파일 (`docs/archive/`) | 과거 역할 | 통합 반영 위치 |
| :--- | :--- | :--- |
| `PRINCIPLES.md` | 초기 4대 연속성·6축 해부·메모리 로터 원리 | `01_PRINCIPLES_AND_RELATIONAL_SPEC.md` |
| `THE_ABSOLUTE_COMMANDMENT.md` | 에이전트 실패 반성 및 무꼼수 원칙 | `01_PRINCIPLES_AND_RELATIONAL_SPEC.md` & `AGENTS.md` |
| `UNIVERSAL_SCALE_ROTOR_FORM_PRINCIPLE.md` | 범용 스케일 로터 형태 문법 | `01_PRINCIPLES_AND_RELATIONAL_SPEC.md` |
| `SCALE_ROTOR_MASTER_DIRECTIVE.md` | 제1~6축 재프레임화·프리즘·상변화 지시서 | `01` · `03` |
| `ELYSIA_STRUCTURAL_INTELLIGENCE_PAPER.md` | 구조적 지능 이론 논문 초안 | `01_PRINCIPLES_AND_RELATIONAL_SPEC.md` |
| `ARCHITECTURE.md` | L0/L1/MVA 초기 데이터 흐름 구조 | `02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md` |
| `MASTER_ARCHITECTURE.md` | 마스터 아키텍처 초안 | `02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md` |
| `UNIFIED_ARCHITECTURE_SYNTHESIS.md` | 인지적 확장구조·온디맨드 로터화 종합서 | `01` · `02` |
| `ELYSIA_UNIFIED_ROTOR_OS_MASTER.md` | 로터 OS 마스터 설계안 | `02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md` |
| `ELYSIA_UNIFIED_SCALE_ROTOR_ARCHITECTURE.md` | 스케일 로터 통합 아키텍처 구판 | `02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md` |
| `ELYSIA_UNIFIED_DESIGN_NETWORK.md` | 통합 설계 네트워크 초안 | `02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md` |
| `ELYSIA_LIVING_CAUSAL_ARCHITECTURE_MAP.md` | 살아있는 인과 아키텍처 맵 | `02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md` |
| `SCALE_ROTOR_OS_BASELINE.md` | 로터 OS 베이스라인 기록 | `02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md` |
| `LEGACY_ROADMAP.md` | 초기 구버전 로드맵 | `03_REFERENCE_DISSECTION_AND_MASTER_ROADMAP.md` |
| `WORLD_TREE_COGNITIVE_ROADMAP.md` | 세계수 온라인 인지신경망 장기 비전 | `03_REFERENCE_DISSECTION_AND_MASTER_ROADMAP.md` |
| `WORKBENCH_AND_API.md` | 기존 실증실·API 레퍼런스 | `04_WORKBENCH_API_AND_ARCHIVE_INDEX.md` |
| `PROJECT_MAP.md` | 기존 디렉토리 카탈로그 및 테스트표 | `04_WORKBENCH_API_AND_ARCHIVE_INDEX.md` & `README.md` |

---
*연결 문서*: [프로젝트 개요 (`README.md`)](../README.md) · [01. 원리·인지 헌법](./01_PRINCIPLES_AND_RELATIONAL_SPEC.md) · [02. Python↔Web 통합 아키텍처](./02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md) · [03. 레퍼런스 해부 & 통합 로드맵](./03_REFERENCE_DISSECTION_AND_MASTER_ROADMAP.md)
