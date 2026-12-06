# 00. 시스템 통합 색인 및 스케일 일관성 지도 (System Index & Scale-Consistency Map)

> **단일 정본 #0 (Master Index)** — 이 문서는 Elysia 프로젝트 전체의 **원리 ↔ 실제 코드(파일·클래스·라인) ↔ 런타임 연결 상태 ↔ 검증 테스트**를 1:1로 추적하는 단일 진실 표(Single Source of Truth)입니다.  
> 문서에 적힌 이상적 설계가 아니라 **현재 저장소에서 실제로 작동하는 것과 단절된 것**을 투명하게 구분합니다.

---

## 1. 6권 정본 문서 체계 (`docs/`)

| 번호 | 문서 | 역할 |
| :--- | :--- | :--- |
| **00** | [`00_SYSTEM_INDEX.md`](./00_SYSTEM_INDEX.md) *(본 문서)* | 전체 지도 — 원리↔코드↔런타임↔테스트 1:1 추적표 및 스케일 일관성 감사 기준 |
| **01** | [`01_PRINCIPLES_AND_RELATIONAL_SPEC.md`](./01_PRINCIPLES_AND_RELATIONAL_SPEC.md) | 최상위 원리·인지 헌법 — 4대 연속성, 인장력·결속력, 위상 적응 4연산, 삼위일체 게이트 |
| **02** | [`02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md`](./02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md) | 실제 아키텍처(As-Is) & 계층화 목표(To-Be) — L0/L1/L2/L3 연결 현황 및 55클래스 분류표 |
| **03** | [`03_REFERENCE_DISSECTION_AND_MASTER_ROADMAP.md`](./03_REFERENCE_DISSECTION_AND_MASTER_ROADMAP.md) | 구체 레퍼런스 해부 & 현행화 실행 로드맵 — 완료된 프로토타입 vs 실제 남은 통합 과제 |
| **04** | [`04_WORKBENCH_API_AND_ARCHIVE_INDEX.md`](./04_WORKBENCH_API_AND_ARCHIVE_INDEX.md) | 실증실·API(활성 코어 vs 레거시 병렬)·검증 명령 및 `docs/archive/` 17종 색인 |
| **05** | [`05_LEARNING_AND_CAPABILITY_SPEC.md`](./05_LEARNING_AND_CAPABILITY_SPEC.md) | 엘리시아 학습 역량 정밀 명세 — 현재 **배울 수 있는 것** vs **배울 수 없는 것**과 돌파 조건 |
| **헌법** | [`AGENTS.md`](../AGENTS.md) | 개발 에이전트 실행 규칙 (외부 실세계 자원 직접 투입, 단일 통합 코어, 원본 기전 선행 분석) |

---

## 2. 계층별 실측 현황 (As-Is Scale-Consistency Audit)

| 계층 | 현재 저장소 위치 | 실측 규모 | 런타임 연결 상태 | 스케일 일관성 이슈 |
| :--- | :--- | :--- | :--- | :--- |
| **L0-Native (하드웨어·연산 기판)** | `L0_substrate/` (`include/`, `src/`, `kernels/`, `isa_compiler/`, `rtl_hardware/`, `minimal_rotor_os/`) | 308 파일 (`.cu` 36개 포함) | **독립 테스트만 실행** (`tests/cpp/`, `spinoffs/`). Python L1에서 런타임 호출 **0건** (`.dll`/`.pyd` 미빌드) | L0 네이티브 기판과 L1 코어 사이가 물리적으로 단절됨 |
| **L1-Core (정규 인과 코어)** | `L1_causal_core/` (6개 DAG 계층 패키지) + `L1_causal_field/core/physics/causal_fractal_rotor.py` (호환 파사드) | **6계층 분해 완료** (`math_substrate`, `memory_vmem`, `sensory_lenses`, `cognition_loop`, `proofs`, `sovereign_runtime`) | `server.js`가 `--daemon` NDJSON 상주 프로세스로 실행 (CUDA 검증 완료). `ElysiaSovereignCore` 연결 9클래스 + 증명/보조 계층 분리 | 단일 파일 모놀리스 해체 완료 — 다음 과제는 `sensory_lenses`/`cognition_loop`의 숫자 계산 착시 제거 및 개입-관측 구조 전환 |
| **L1-Legacy (병렬/중복 Python)** | `L1_causal_field/core/` 하위 23개 폴더 (`orchestration/`, `embodiment/`, `topology/` 등) | 312 `.py` 파일 (빈 폴더 `meta`/`sovereignty` 제거 완료) | `server.js`가 23개의 별도 Python 스크립트를 개별 subprocess로 스폰 | 구버전 병렬 코어 정리 및 기억 저장소 단일화 필요 |
| **L2-Bridge (Node.js 서버)** | `server.js` | **9,494줄 / 160+ API 라우트** | 포트 3000에서 `L3_interface_web/` 서빙 + 외부 미디어 Range 프록시 + Python 브리지 중계 | 활성 소버린 코어 API와 레거시 실험 API 분리 예정 |
| **L3-Web UI (관측·4D 뷰어)** | `L3_interface_web/` *(L0에서 분리 완료)* | 108 파일 (HTML 14, JS/MJS 27, 미디어 59) | `server.js`가 정적 서빙 (`/`, `/sanctuary`, `/roadmap`, `/hd_quarter_rpg` 등) | L0 물리 기판과의 계층 분리 완료 (`npm run verify` 통과) |

---

## 3. 원리 ↔ 코드 ↔ 검증 1:1 추적표

| 핵심 원리 (`docs/01`) | 실제 구현 클래스 (`causal_fractal_rotor.py` 기준) | 데몬 상주 연결 여부 | 검증 위치 |
| :--- | :--- | :---: | :--- |
| **SO(N) 표현 불변 로터 & 상대 군 대조** | `CausalRotor` (L896), `DualRotorDialLearner` (L2859), `DualRotorProtocolGate` (L3063) | **연결됨** | `test_core_pipeline.py` · `spinoffs/rotor_kuramoto/` |
| **4계층 VMem & 제로-카피 주소망** | `SensoryNeuralAddressWeb` (L2378), `ParallelUniverseCausalTensor` (L1662), `HardwareScaleRotorVMem` (L1994) | **부분 연결** (Web/Tensor 연결, VMem 고립) | `run_4tier_ssd_benchmark` · `run_vmem_blueprint_protocol_proof` |
| **시야-데이터 단일 관측 프로토콜** | `UnifiedObservationProtocolBridge` (L10592) ↔ `voxel_world_3d.mjs` + `vr_scale_world.mjs` | **연결됨** (`/api/observation-protocol/sync`) | `run_l0_l1_observation_protocol_proof` |
| **제약 궤적 간섭 로터 (전투·보행)** | `ConstrainedTrajectoryInterferenceRotor` (L10861) | 미연결 (`handle_command` 일회성 proof) | `run_constrained_trajectory_interference_proof` |
| **신체·시간 예측 & 자기 관측 정류** | `RecursiveSelfObservationStack` (L11181), `EmbodiedTimePhasePredictor` (L11311) | 미연결 (일회성 proof) | `run_phase3_self_observation_and_rectifier_proof` |
| **다중모달 헵 통합 & C=1/C=2·능동추론** | `FractalUnifiedNeuralField` (L15560), `OpponentChromaticSpectrumManifold` (L15935) | **연결됨** | `run_fractal_unified_neural_field_proof` |
| **공동 주의(Joint Attention) 자율 분류 분화** | `ElysiaUnifiedJointWorldLoop` (L16369) | **연결됨** (`/api/joint-world/observe-and-classify`) | `run_unified_joint_world_self_taxonomy_proof` |
| **오감 계층 관측·재관측 통합 신경망** | `ElysiaSovereignCore.weave_existing_pipeline` + `overlay_and_expand_prism` (`L1_causal_core/sovereign_runtime/sovereign_core.py`) — 기존 `CausalField` + `UnifiedScaleRotorEngine` + `CausalRotor` + 다중 스케일 경험 프리즘 직결 | **연결됨** (`op: observe_packet`, `weave_field`, `experience_prism`) | `--daemon` 3스텝 연속 직조 & 6편 실사 영상 미관측 잔차 단조 감소 검증 통과 |
| **개념 로터 대수 (`Concept × Concept → Concept`)** | `ConceptRotor` & `ConceptRotorField` (`L1_causal_core/cognition_loop/concept_rotor.py`) — 스칼라 유사도 0건, 개념↔개념 대조·통합·분리·변환·분별 결과를 다시 개념 로터로 산출하여 `CausalField`(Voxel/Beam) + SQLite 영속화 | **연결됨** (`op: concept_rotor`) | 정의·대조·통합·분리·변환·미지 분별 + `CausalField`(19 Voxels, 39 Beams) + SQLite 재로드 통과 |
| **정통 한글 자모 물리 & 자기 스펙트럼 발화** | `OrthodoxHangulCausalLanguageLearner` (L14376), `UnifiedSelfSpectrumField` (L15079) | **연결됨** (`/api/self-spectrum/interact`, 발화는 Ollama 위임) | `run_orthodox_hangul_causal_learning_proof` |
| **실세계 미디어 다중 스케일 분해·재조합** | `MultiScaleHypersphereRecombiner` (L6309), `LogScaleRetinexAndUniversalUnitEngine` (L16151) | 미연결 (일회성 proof) | `run_multiscale_hypersphere_recombination_proof` |

---

## 4. 목표 계층화 기준 (2단계 리팩토링 청사진)

1. **`L0_substrate/`**: 순수 C++/CUDA/TopIR/RTL 네이티브 기판만 유지 (웹 정적 UI 분리).
2. **`L1_causal_core/`**: 16,700줄 단일 모놀리스를 `math_substrate` · `memory_vmem` · `sensory_lenses` · `cognition_loop` · `sovereign_runtime` · `proofs` 로 계층 분해 (기존 import 호환 유지).
3. **`L2_bridge_server/`**: `server.js`의 활성 소버린 코어 브리지와 레거시 23개 스크립트 경로 분리.
4. **`L3_interface_web/`**: `L3_interface_web/`의 4D 뷰어·성소 UI·실사 미디어 자산 이관.
5. **`archive/`**: 미사용/경쟁 레거시 Python 엔진 및 빈 폴더 무손실 정리.

---
*연결 문서*: [01. 원리·인지 헌법](./01_PRINCIPLES_AND_RELATIONAL_SPEC.md) · [02. 통합 아키텍처](./02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md) · [03. 레퍼런스 해부 & 로드맵](./03_REFERENCE_DISSECTION_AND_MASTER_ROADMAP.md) · [04. 실증실·API·아카이브](./04_WORKBENCH_API_AND_ARCHIVE_INDEX.md) · [05. 학습 역량 정밀 명세](./05_LEARNING_AND_CAPABILITY_SPEC.md)
