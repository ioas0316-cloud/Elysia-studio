# 02. Python 코어 ↔ 웹 엔진 통합 아키텍처 (Unified Core & Engine Architecture)

> **단일 정본 #2** — 이 문서는 저장소에 실제로 구현된 **L0 네이티브 기판**, **L1 Python 정규 인과 코어(55클래스 실측 분류)**, **L2 Node.js 런타임 브리지(`server.js`)**, **L3 WebGL 4D 뷰어**의 **현재 실측 연결 구조(As-Is)**와 **목표 계층 통합 구조(To-Be)**를 함께 기술합니다.

---

## 1. 실제 런타임 통합 구조도 (As-Is)

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  L3-Web UI (현재 위치: L3_interface_web/ — 14 HTML, 27 JS/MJS)         │
│  ├─ /             : vr_rotor_world.html + voxel_world_3d.mjs + vr_scale_world │
│  │                  (5모드 위상 적응 프리즘, 64×36 픽셀 토폴로지 계측,          │
│  │                   외부 유튜브/MP4/WebM/라이브 웹캠 실시간 텍스처 로터화)     │
│  ├─ /sanctuary    : 엘리시아 성소 (자기 스펙트럼 대화·관측 UI)                  │
│  ├─ /roadmap      : 라이브 로드맵 뷰어 (L3_interface_web/roadmap.md)    │
│  └─ /hd_quarter_rpg · /topology · /dashboard · /manifestation · /world-tree  │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        │ HTTP / Range Media Stream / JSON
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  L2-Bridge: Node.js MVA 서버 (server.js — 9,494줄, 160+ API 라우트)           │
│  ├─ 활성 소버린 코어 브리지: causal_fractal_rotor.py --daemon (NDJSON 상주)    │
│  │    (/api/observation-protocol/*, /api/joint-world/*, /api/self-spectrum/*) │
│  ├─ 외부 미디어 프록시: /api/ingest/external, /api/ingest/media, /presets     │
│  └─ [정리 대상] 레거시/병렬 Python 23종 개별 subprocess 스폰                    │
│       (scale_rotor_core, living_companion_field, unified_neural_spine 등)    │
└────────────────────────┬──────────────────────────────┬──────────────────────┘
                         │ NDJSON stdio (--daemon)      │ 개별 subprocess (정리 대상)
                         ▼                              ▼
┌─────────────────────────────────────────────┐ ┌──────────────────────────────┐
│  L1-Core: causal_fractal_rotor.py           │ │  L1-Legacy (312 .py / 25폴더) │
│  (16,700줄 / 55클래스 / 60함수)              │ │  경쟁 코어 6종 + 중복 폴더    │
│  ├─ [실제 데몬 연결 — 9클래스]               │ │  (embodied vs embodiment,    │
│  │   ElysiaSovereignCore (엔진 진입점)       │ │   layer_0..3, 빈 meta 등)    │
│  │   CausalRotor · DimensionalUnitRotor      │ └──────────────────────────────┘
│  │   ParallelUniverseCausalTensor            │
│  │   SensoryNeuralAddressWeb                 │
│  │   TopLevelLanguageCausalMapEngine         │
│  │   UnifiedObservationProtocolBridge        │
│  │   UnifiedSelfSpectrumField (→Ollama 선택) │
│  │   FractalUnifiedNeuralField               │
│  │   ElysiaUnifiedJointWorldLoop             │
│  └─ [일회성 proof / 고립 — 46클래스]          │
│      12개 완전 고립 섬 + 34개 증명용 클래스    │
└─────────────────────────────────────────────┘

    [단절 상태: 런타임 FFI/DLL 호출 0건 — 2~3단계 연결 대상]
┌──────────────────────────────────────────────────────────────────────────────┐
│  L0-Native: C++17/AVX2 · 36 CUDA .cu · TopIR · Verilog RTL (L0_substrate/)   │
│  · 현재 tests/cpp/ 및 spinoffs/ 독립 벤치마크로만 검증되며 L1과 미연결         │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. L1 정규 인과 코어(`causal_fractal_rotor.py`, 16,700줄) 55클래스 계층 분류

기존 문서에서 누락되었던 후반 6,200줄(L10592~L16700)을 포함해, 전체 55개 클래스를 **실제 역할과 데몬 연결 여부**로 분류합니다. (2단계 파일 계층화 시 이 6개 패키지로 분해할 기준 지도입니다.)

| 목표 패키지 (`L1_causal_core/`) | 소속 클래스 (라인 범위) | 데몬 상주 연결 |
| :--- | :--- | :--- |
| **`math_substrate/`** (수학·위상 기판) | `CausalRotor` (L896), `CausalFractalNode` (L1129), `CausalFractalAtlas` (L1166), `DialBasis` (L2850), `DualRotorDialLearner` (L2859), `DualRotorProtocolGate` (L3063), `UnitSpec` (L3161), `DimensionalUnitRotor` (L3185), `LoadPathScalePrism` (L5446), `OpponentChromaticSpectrumManifold` (L15935), `LogScaleRetinexAndUniversalUnitEngine` (L16151) | 핵심 기저 연결 (`CausalRotor`, `DimensionalUnitRotor`, `OpponentChromatic`) |
| **`memory_vmem/`** (메모리·주소망·자기실측) | `CausalVirtualMemoryRotor` (L1447), `ParallelUniverseCausalTensor` (L1662), `HierarchicalVirtualMemoryTensor` (L1782), `HardwareScaleRotorVMem` (L1994), `SensoryNeuralAddressWeb` (L2378), `HostSystemScaleRotorScanner` (L6675), `CodeToHardwareCausalAnalyzer` (L7184), `UnifiedVMemBlueprint` (L7469), `CognitiveWorldAssetRotorMemory` (L13198) | 부분 연결 (`ParallelTensor`, `AddressWeb` 연결 / `HardwareVMem` 등 고립) |
| **`sensory_lenses/`** (광학·음향·운동·한글 렌즈) | `LanguageCognitiveUnit` (L3170), `CrossModalCausalTree` (L5657), `MultiScaleHypersphereRecombiner` (L6309), `ConstrainedTrajectoryInterferenceRotor` (L10861), `CameraFOVScaleLawProjector` (L11457), `SpectralOpticalCausalRotor` (L11802), `UnifiedWaveModalOpticsAcousticsRotor` (L12123), `ScaleWorldObjectAndMapSeparator` (L12347), `MultiView3DGSCityBlockAndTemporalRotor` (L12569), `OrthodoxHangulCausalLanguageLearner` (L14376), `HangulVisionPhysicsCrossGrounder` (L14625) | `Hangul` 계열 연결 / 광학·3DGS·궤적 클래스는 일회성 proof |
| **`cognition_loop/`** (통합 인지·분류·스펙트럼) | `OpenWorldAutonomousExplorer` (L3538), `UniversalAssociativeRotorProcess` (L5873), `CrossInfoCascadeEngine` (L6980), `LightningNeuralProtocol` (L7857), `AutopoieticMetaLearner` (L8088), `FractalScaleLightningNetwork` (L8436), `FractalShadowObserver` (L9011), `CausalLanguageProtocolEmergence` (L9288), `WorldDifferentiatedSpectrumRotor` (L9547), `TopLevelLanguageCausalMapEngine` (L9949), `RecursiveSelfObservationStack` (L11181), `EmbodiedTimePhasePredictor` (L11311), `StreamingModelCrossInfoAbsorber` (L14002), `ScaleExpansiveConnectiveThoughtEngine` (L14766), `RotorsPerSecondReasoningAndCoEvolutionLoop` (L14884), `UnifiedSelfSpectrumField` (L15079), `ZeroRuleProcessCorrelationEmergence` (L15399), `FractalUnifiedNeuralField` (L15560), `ElysiaUnifiedJointWorldLoop` (L16369) | `TopLevelLanguage`, `UnifiedSelfSpectrum`, `FractalUnifiedNeuralField`, `JointWorldLoop` 연결 |
| **`sovereign_runtime/`** (단일 데몬 & 브리지) | `ElysiaSovereignCore` (L4135), `ElysiaPrincipleInActionCore` (L8743), `ElysiaSovereignLivingLoop` (L10211), `UnifiedObservationProtocolBridge` (L10592), `ElysiaAutonomousGameCreatorLoop` (L13681) | `ElysiaSovereignCore` + `UnifiedObservationProtocolBridge`가 `--daemon` 상주 실행 |

---

## 3. 시야-데이터 단일 관측 프로토콜 규격 (Unified Observation Protocol)

웹 뷰어(`voxel_world_3d.mjs` + `vr_scale_world.mjs`)와 Python L1 데몬(`UnifiedObservationProtocolBridge`, `/api/observation-protocol/sync`)이 공유하는 4축 패킷입니다:

```text
ObservationPacket {
  viewport_scale : { mode, scale_depth, focus_uv, depth_relief, inspect_mode(0..4) }
  media_source   : { kind, label, resolution, temporal_live }
  phase_topology : { fold_pct, merge_pct, isolate_pct, reexpand_pct, dominant_deg }
  causal_context : { season_phase, day_phase, layer_couplings[self..cosmos], friction_events }
}
```

- **단일 진실 규칙**: 모든 수치 필드는 실제 픽셀 차분·OS/하드웨어 계측·위상각 연산에서만 생성됩니다.
- **현재 한계**: 프로토콜 동기화는 구현되었으나, `ElysiaSovereignCore` 외 23개 레거시 Python 스크립트가 별도로 동작하고 있어 시스템 전체의 기억 저장소가 아직 단일화되지 않았습니다. (2단계 정리 대상)

---
*연결 문서*: [00. 시스템 통합 색인](./00_SYSTEM_INDEX.md) · [01. 원리·인지 헌법](./01_PRINCIPLES_AND_RELATIONAL_SPEC.md) · [03. 레퍼런스 해부 & 로드맵](./03_REFERENCE_DISSECTION_AND_MASTER_ROADMAP.md) · [04. 실증실·API·아카이브](./04_WORKBENCH_API_AND_ARCHIVE_INDEX.md) · [05. 학습 역량 정밀 명세](./05_LEARNING_AND_CAPABILITY_SPEC.md)
