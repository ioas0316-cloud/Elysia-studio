# Elysia — Relational Phase-Adaptive & Spatiotemporal Scale-Rotor Engine

> **"연산하지 말고 흐르게 하라 (Do not calculate, let it flow)."**
>
> **Elysia**는 고정된 규칙(`if-else`), 수작업 3D 코드 모델링 병목, 임의의 장난감 수치를 벗어나 **보편 인장력·결속력 원리**, **관계적 관측·위상 적응 4연산(`Fold · Isolate · Merge · Re-expand`)**, **실세계 미디어 다중 스케일 로터화**, **바닥부터 자라는 내적 소화 생태계(Python L1)** 를 하나로 통합하는 인지-물리-공간 엔진 프로젝트입니다.

---

## 6권 단일 정본 문서 체계 (`docs/`)

흩어져 있던 기존 17종 문서를 `docs/archive/` 로 무손실 보존하고, 실제 저장소 코드·AST 호출 그래프·런타임 연결과 100% 일치하는 **6권의 정본 체계(`00`~`05`)**로 정렬했습니다.

| 정본 문서 | 핵심 내용 |
| :--- | :--- |
| **[`docs/00_SYSTEM_INDEX.md`](docs/00_SYSTEM_INDEX.md)** | **시스템 통합 색인 & 스케일 일관성 지도** — 원리↔실제 코드(파일·클래스·라인)↔런타임 상태↔테스트 1:1 추적표 및 계층화 청사진 |
| **[`docs/01_PRINCIPLES_AND_RELATIONAL_SPEC.md`](docs/01_PRINCIPLES_AND_RELATIONAL_SPEC.md)** | **원리·인지 헌법 통합 명세서** — 보편 인장력·결속력, 관계적 관측·위상 적응 4연산, 내적 소화 생태계, LLM 정류 역할, 삼위일체 교차정보 |
| **[`docs/02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md`](docs/02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md)** | **Python 코어 ↔ 웹 엔진 통합 아키텍처** — 실제 런타임 연결(As-Is), `causal_fractal_rotor.py` 55클래스 계층 분류, L0~L3 통합 규격 |
| **[`docs/03_REFERENCE_DISSECTION_AND_MASTER_ROADMAP.md`](docs/03_REFERENCE_DISSECTION_AND_MASTER_ROADMAP.md)** | **구체 레퍼런스 해부 & 현행화 실행 로드맵** — 《명조》·《아주르 프로밀리아》·GTA 6 실구조 해부 + Phase 0~4 실제 통합 과제 |
| **[`docs/04_WORKBENCH_API_AND_ARCHIVE_INDEX.md`](docs/04_WORKBENCH_API_AND_ARCHIVE_INDEX.md)** | **실증실·API·검증 명령 및 아카이브 색인** — 활성 코어 API vs 레거시 병렬 API 구분, 검증 명령, `docs/archive/` 17종 색인 |
| **[`docs/05_LEARNING_AND_CAPABILITY_SPEC.md`](docs/05_LEARNING_AND_CAPABILITY_SPEC.md)** | **엘리시아 학습 역량 정밀 명세** — 코드 실측 기반 **현재 배울 수 있는 것 vs 배울 수 없는 것** 및 돌파 선결 조건 |
| **[`AGENTS.md`](AGENTS.md)** | Continuous Causal Intelligence 개발 헌법 (외부 실세계 자원 직접 투입, 단일 통합 코어, 원본 기전 선행 분석) |

---

## 전체 시스템 아키텍처 한눈에 보기

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  L0-Web: 실세계 미디어 로터 & 5모드 위상 적응 4D 뷰어 (Node.js · Port 3000)   │
│  server.js + L3_interface_web/                                        │
│  ├─ /             : 4D 실사 로터 오픈월드 (대륙·천체·지역·마을 + 5모드 프리즘  │
│  │                  + 외부 유튜브/MP4/WebM/라이브 웹캠 실시간 로터화)         │
│  ├─ /sanctuary    : 엘리시아 성소 (주권 대화·관측 인터페이스)                 │
│  ├─ /roadmap      : 정본 #3과 동기화된 라이브 통합 로드맵 뷰어                │
│  └─ /topology · /dashboard · /manifestation · /ecology · /world-tree · /game4k│
├──────────────────────────────────────────────────────────────────────────────┤
│  L1-Python: 단일 정규 인과 코어 & 내적 소화 생태계                            │
│  L1_causal_field/core/physics/causal_fractal_rotor.py                        │
│  · SO(N) CausalRotor · 4계층 VMem(SSD~Reg) · DualRotorProtocolGate           │
│  · LoadPathScalePrism · HostSystemScaleRotorScanner · SovereignLivingLoop    │
│  · 실체적 육체 ↔ 지식적 육체 ↔ 자기 실체 기반 (INTERNAL_ECOSYSTEM, 장난감점수 0)│
├──────────────────────────────────────────────────────────────────────────────┤
│  L0-Native & 정량 벤치마크 원석 (Spin-offs)                                  │
│  L0_substrate/ (C++17/AVX2, Phys3DGS, Betti2D, CUDA, TopIR, Verilog RTL)     │
│  spinoffs/ · tests/ · tools/ · docs/archive/ (Zero-Delete 보존 아카이브)     │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 빠른 시작 (Quick Start)

### 1. 인터랙티브 4D 실사 미디어 로터 뷰어 & 실증실 실행 (Node.js ≥ 18)
```bash
npm start
# → http://localhost:3000          (4D 실사 로터 오픈월드 & 5모드 위상 적응 프리즘)
# → http://localhost:3000/roadmap  (통합 실행 로드맵)
# → http://localhost:3000/sanctuary (엘리시아 성소)
```

### 2. 웹 구문·빌드 통합 검증
```bash
npm run verify
```

### 3. Python 코어 · C++17 네이티브 · 정량 벤치마크 검증
```bash
python3 tests/python/test_core_pipeline.py
python3 tools/audit_python_integrity.py
bash tools/run_native_tests.sh
```

---

## 검증된 정량 벤치마크 요약

| 영역 | 테스트 / 벤치마크 | 실측 결과 |
| :--- | :--- | :--- |
| **L0 SIMD ECS** | AVX2/FMA 토크 물리 (100,003 엔티티) | **0.15 ms/step** (~650M entities/s), 스칼라 오차 `0.0` |
| **Spin-off #1** | Phys3DGS 7-DOF 캡슐 충돌 미분 (100k Gaussians) | **1.22 ms/step** (82.2M Gaussians/s), 유한차분 오차 `7.1e-4` |
| **Spin-off #1** | 2D Betti 수 추출 (`1024×1024`, $\beta_0=64, \beta_1=64$) | **8.02 ms** (130.8 MPix/s) |
| **Spin-off #2** | Clifford Rotor $R v R^\dagger$ ($D=8\sim128$) | 노름 보존 오차 `≤ 7.1e-15`, 역변환 오차 `≤ 3.0e-15` |
| **Spin-off #2** | Dual-Timescale Kuramoto ($N=24$) | Slow $R: 0.216 \to 0.9984$, Fast $R: 0.304 \to 0.9981$ |
| **Spin-off #3** | 한글 자모 크로네커 64-D (11,172음절 전수) | Eikonal 노름 오차 `1.78e-15`, 1자모 오타 분리 마진 **`+1.1509`** |
| **L1 Python 무결성** | Section 27 내적 소화 생태계 & 정적 감사 | 장난감 수치 **0건** (`zero_toy_scores=True`), 524개 활성 파일 구문 오류 **0건** |
| **L0 Web 뷰어** | Node.js 서버 + 5모드 위상 적응 미디어 로터 엔진 | `npm run verify` 통과 · 유튜브/MP4/웹캠 실시간 로터화 |
