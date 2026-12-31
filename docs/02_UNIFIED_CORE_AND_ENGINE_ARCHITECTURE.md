# 02. Python 코어 ↔ 웹 엔진 통합 아키텍처 (Unified Core & Engine Architecture)

> **단일 정본 #2 (2026-12-22 현행화)** — 이 문서는 저장소에 실제로 구현된 **L0 네이티브 CUDA `sm_61` PTX**, **L1 Python 6계층 분해 코어(`L1_causal_core/`, `15` `.py` / `78,248`줄)**, **`warm_sensory_worker.py` 상주 데몬(`1,699`줄)**, **L2 Node.js 서버(`server.js`, `10,001`줄)**, **L3 웹 관측 UI(`L3_interface_web/`, `108` 파일)**의 실제 연결 구조(As-Is)와 **정직한 단절/결함 감사 결과(§3.25)**를 기록합니다.

---

## 1. 실제 런타임 통합 구조도 (As-Is, 2026-12-22 실측)

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  L3-Web UI (L3_interface_web/ — 108 파일, ecology.html Panel 9 등)           │
│  ├─ /ecology      : 순환 버스·2차 관측자·다중 줌(S0~S4)·prism-cycle UI       │
│  ├─ /             : vr_rotor_world.html + voxel_world_3d.mjs + 4D 뷰어       │
│  └─ /sanctuary · /roadmap · /hd_quarter_rpg · /topology · /world-tree        │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        │ HTTP / Range Media Stream / JSON
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  L2-Bridge: Node.js 서버 (server.js — 10,001줄, APP_PORT)                     │
│  ├─ 상주 데몬: warm_sensory_worker.py --daemon (NDJSON stdio, CUDA 공유)     │
│  │    (/api/cognition/{circulatory-status, meta-observer, heartbeat,         │
│  │     self-zoom, mirror-compare, prism-cycle, ground-parts, change-plan,    │
│  │     plasticity-step, sensorimotor-tick})                                  │
│  ├─ 적응형 심장박동: setTimeout 재귀 스케줄 (compute_adaptive_life_cadence)  │
│  └─ [정리 대상] 레거시 개별 subprocess 경로 공존                              │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        │ NDJSON stdio (--daemon)
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  L1-Core: L1_causal_core/ (15 .py, 78,248줄) + warm_sensory_worker.py (1,699)│
│  ├─ math_substrate/rotor_math.py (10,317) : CausalRotor · LMS 대립색 · Retinex│
│  ├─ memory_vmem/vmem_and_web.py (13,178)  : BinaryScaleNeuralFabric · 7구획  │
│  ├─ sensory_lenses/modal_lenses.py (10,941): Eye/Cochlea · DimensionalQty ·  │
│  │    ScaleRotorPCN · ZeroPeekWorldNet · FractalResonance · R1/R2/R3         │
│  ├─ cognition_loop/{concept_rotor.py(4,924), unified_cognition.py(21,149)}   │
│  ├─ sovereign_runtime/sovereign_core.py (13,816) · proofs/(2,863) · common   │
│  └─ [실측 단절] plastic_syn(12행)·self_criteria·bidirectional_obs = edges 0  │
│                 neural_rotor_weights/*.pt & R1/R2/R3 = 상태 조회만 연결       │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        │ mmap + PyTorch/PTX sm_61 런타임 실행
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  L0-Native & Storage (NVIDIA GeForce GTX 1060 3GB, 3,072 MB VRAM)            │
│  ├─ elysia_hologram_vmem_kernels.cu -> build/elysia_hologram_vmem_sm61.ptx   │
│  │    (33,560B, BBB 마스크 게이트 커널 실동작 208.7~353.3µs)                 │
│  ├─ elysia_concept_rotors.db (128MB: 144,100 노드 / 15,347 간선)             │
│  └─ binary_neural_fabric/*.bin (148,174×64B = 9.04MB / 30,376×8B = 237KB)    │
│  · [미연결] L0_substrate/ 내 나머지 .cu(43)·C++·RTL 소스는 런타임 미호출      │
└──────────────────────────────────────────────────────────────────────────────┘
```

*(참고: 아래 §2의 `causal_fractal_rotor.py` 라인 번호는 6계층 패키지 분해 이전의 이력 색인입니다. 현재 정본 파일 위치와 실측 수치는 본 문서 §1과 §3.25 및 [00_SYSTEM_INDEX.md](./00_SYSTEM_INDEX.md)를 기준으로 합니다.)*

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

## 3. 구조적 과정 ↔ 결과 관측 프로토콜 (현재 V1 한계와 통합 기준)

### 3.1 현재 구현 상태 — V1은 인지 프로토콜이 아니라 요약 텔레메트리입니다

`/api/observation-protocol/sync`와 `UnifiedObservationProtocolBridge`는 존재하지만, 저장소에서 `L3_interface_web/`가 이 API로 실제 구조를 보내는 호출부는 확인되지 않았습니다. 기존 구현은 `fold/merge/isolate/re-expand` 비율 등 14개 요약값을 반복·삼각함수 변형해 64차원 벡터로 만들고 이를 `FractalScaleLightningNetwork`에 넣었습니다. 또 `observe_packet`과 `weave_field`는 같은 요약 비율로 `InformationVoxel`을 만들어 다음 입력과 연결했습니다. 이번 정정에서 이 요약 기반 인지망 갱신 경로를 중단했습니다. 현재 V1은 호스트·요약 텔레메트리를 기록하고 왕복 확인만 합니다.

이 경로는 처리 전의 실제 구조, 각 변환 단계의 구조, 처리 결과의 구조를 보존하지 않습니다. 따라서 V1은 하드웨어·화면 요약 텔레메트리와 데몬 왕복만 제공하며, 색·거리·공간·시간 또는 코드·렌더링·CAD·OS·통신의 구조적 인지나 구조적 동형성 관측을 구현했다고 볼 수 없습니다. 과거 검증 함수도 직접 만든 요약 패킷으로 처리 흐름만 확인했으므로 현재는 구조 프로토콜의 검증으로 세지 않습니다. 같은 요약 패킷을 인지 구조로 위장하던 `weave_existing_pipeline` 직접 호출 경로도 이제 `skipped_without_native_structure`를 돌려줍니다.

### 3.2 통합 프로토콜의 기준

이 문서는 공통 원리를 새로 정의하지 않습니다. 원리의 기준은 이미 작성된 [01 원리·인지 헌법](./01_PRINCIPLES_AND_RELATIONAL_SPEC.md) §§2–7이며, 단위의 분산·스케일 재귀·환원/재결합·다영역 적용·결과의 재투입은 [SCALE_ROTOR_MASTER_DIRECTIVE](./archive/SCALE_ROTOR_MASTER_DIRECTIVE.md) §§2–4, 6.3, 6.6, 7.4에, 점·벡터를 인과 궤적으로 보는 구분과 비환원 관점은 [THE_ABSOLUTE_COMMANDMENT](./archive/THE_ABSOLUTE_COMMANDMENT.md) §§19–20, 27–29에 이미 적혀 있습니다. 아래는 그 기준을 현재 구현과 대조한 상태 기록입니다.

구조적 프로토콜이 관측해야 할 동형성은 이름이나 점수의 일치가 아닙니다. 원천의 구조가 어떤 실제 과정으로 변형되어 결과 구조가 되었는지, 그 관계가 스케일마다 어떻게 유지·변형·분기·소실했는지, 결과가 다음 관측의 원천으로 어떻게 되돌아오는지를 동일한 추적 안에서 다시 관측할 수 있어야 합니다. 시각계층에서는 색채 분화와 거리·공간감의 관계가 시각적 인과 조합·공명·동기화로 재구성되는지를 봅니다. 다른 영역에서도 언어 순서와 맥락, 코드 실행, 렌더·CAD 형상, 게임 상태, OS·통신 흐름은 각자의 원천 단위와 인과 구조를 보존한 채 대조되어야 합니다. 벡터는 그 구조 안에서 인과 방향과 궤적을 표현할 수 있지만, 모든 구조를 벡터/텐서 하나나 유사도 수치로 대체하는 근거가 아닙니다.

### 3.3 정상 기준선과 현재 격차

- **정상 기준선**: 결과의 구조를 실제 처리 경로까지 역추적할 수 있고, 원천·중간 과정·결과의 관계 변화를 스케일별로 재관측할 수 있으며, 남은 차이가 다음 관측·분화로 되돌아갑니다. 이 연결을 확인할 원천 자산이나 실행 흔적이 없으면 동형성이 검증됐다고 말하지 않습니다.
- **분절/실패 기준선**: 실제 구조 대신 고정 점수·축·연산자 이름을 주입하거나, 관계를 벡터 하나·긴장도 하나로 접어 과정과 결과의 연결을 잃는 경우입니다.
- **현재 격차**: V1은 위 기준을 충족하지 않습니다. 기존 `InformationVoxel`/`ConnectivityBeam`, 실제 코드 AST, 렌더·영상 자산 등은 후보 관측 자산이지만, 아직 하나의 원천→과정→결과 인과 추적으로 연결되어 있지 않습니다. V1을 확장해 요약 필드를 더하는 것으로 이 격차를 해소할 수 없습니다.

### 3.4 숫자 프로토콜의 첫 구조 추적

`GenerativeScaleRotor.compose_number_with_causal_trace` (`L1_causal_core/math_substrate/rotor_math.py`)는 숫자 전체를 스칼라 하나로 넘기지 않고, 제공된 숫자 기호 순서와 자릿값 관계 안에서 두 입력의 각 자리 기호·위상, 자리별 올림의 유입/유출, 결과 자리, 인과 연결을 기록합니다. 결과 문자열을 같은 기호 프로토콜로 다시 분해해 재구성 일치 여부와 위상열을 남겨 결과가 다음 관측의 입력으로 돌아오는 최소 순환도 확인합니다.

이것은 숫자 일반의 본질을 십진 기호열로 환원하거나 십진법을 자율 발견했다는 뜻이 아닙니다. 숫자 구조에 대한 문서 기준은 [SCALE_ROTOR_MASTER_DIRECTIVE §3.2](./archive/SCALE_ROTOR_MASTER_DIRECTIVE.md)처럼 단위가 응축·분화될 수 있다는 점이고, 여기서 검증 가능한 범위는 호출자가 명시한 기호 순서로 표현된 위치값 덧셈의 과정·결과·재관측입니다. 음수, 소수, 유리수/실수의 연속 구조, 다른 연산, 외부 정의에서 기호 체계를 학습하는 과정은 이 구현의 범위 밖입니다. 따라서 이는 숫자 전체나 다른 프로토콜에 대한 완성 선언이 아니라, 원천→과정→결과→재관측을 보존하는 첫 구체 경로입니다.

### 3.5 실제 코드·영상·하드웨어 경로 실험

`run_cross_layer_scale_consistency_audit` 안에 이미 있던 `_gfx_cpu_loop`와 `_gfx_cuda_field`를 원본 소스에서 추출해, 실제 `dead_tree_trunk_arm_2k.jpg` (2048×2048 RGB, SHA-256은 실행 추적에 보존)를 NVIDIA GeForce GTX 1060 3GB에서 실행했습니다. DB와 이미지 파일은 수정하지 않았습니다. 두 경로 모두 실제 픽셀을 처리했고, CPU 행 반복과 CUDA 연속 텐서 경로의 반환 전 행별 휘도·수평 경계 프로파일을 원래 함수 실행 중 추적했습니다.

기존 반환값의 평균 휘도와 평균 경계값은 모두 `0.826961`, `0.008531`로 동일하게 반올림됐습니다. 그러나 2048행 프로파일은 정확히 같지 않았습니다: 휘도 678행, 경계 625행에서 부동소수점 표현 차이가 있었고 최대 절대차는 각각 `1.1920928955078125e-07`, `1.862645149230957e-09`였습니다. 즉 기존 두 평균 결과만 보면 숨겨지는 차이가 실제 공간 순서가 보존된 과정 결과에서는 관측됩니다. 실행시간은 행별 추적자료 생성 비용을 포함하므로 성능 비교값으로 사용하지 않습니다.

같은 실사 이미지의 디코딩된 RGB8 표본에는 CPU와 GPU에서 JPEG 2000의 가역 RCT 정방향·역방향 통로를 실행했습니다. [ITU-T T.800 Annex G.2](https://www.itu.int/rec/dologin_pub.asp?id=T-REC-T-800-201906-S%21%21PDF-E&lang=f&type=items#page=142)는 `Y0=floor((I0+2I1+I2)/4)`, `Y1=I2-I1`, `Y2=I0-I1`로 성분을 변조하고, 대응하는 역 RCT로 원래 성분을 복원하도록 정의합니다. 이번 2048×2048×3 표본에서는 CPU·GPU의 세 정방향 성분 해시가 모두 일치했고, 두 역변환 모두 바뀐 픽셀이 0개였습니다. 원천/복원 해시, 각 게이트의 관계식, 단계 순서가 관측 trace와 비교 개념에 저장됐습니다. 검증 범위는 JPEG 디코딩 후의 RGB 표본이며 압축된 JPEG 바이트나 실제 장면의 광자값을 되돌린 것은 아닙니다.

이를 기존 관측기에 연결했습니다. 이제 관측 응답과 대응 개념 기록에 코드 AST 해시, 장치/메모리 상태, 단계 상태, 원천 자산 해시, 행별 프로파일이 남습니다. 실행이 예외로 막히면 같은 관측 경로가 `blocked_stage`, 예외 종류·원문, 도달하지 못한 메모리/결과 계층을 기록하고 반환합니다. 기존 그래픽 감사도 CPU/GPU 중 하나가 막히면 다음 메모리 실험으로 넘어가지 않고 실패 추적을 반환합니다. 이는 한 영상 처리 경로의 실제 과정 추적이며, 아직 모든 도메인의 공통 작동이 아닙니다.

같은 감사의 실제 135,507개 항목 VMem 전체검색/접힌 검색도 실행해 후보 식별자와 S4/S3 선택 과정을 추적했습니다. 전체검색 상위 5개와 접힌 검색 상위 5개는 **1개만 겹쳤고**, 순위열은 일치하지 않았습니다. 전체검색 1위 `화학`은 S4=15/S3=1014에 있었지만 접힌 검색은 S4=61,37만 고르고 `화학`의 S4 껍질을 제외했습니다. 접힌 경로는 749개 항목만 읽었으나, 이 관측에서는 후보 집합을 보존하지 못했으므로 이를 동등한 최적화로 판정하지 않습니다. CPU/GPU 행별 프로파일 비교와 VMem 후보/껍질 비교는 두 원천 관측에 연결된 `구조과정결과대조:실사그래픽2K_개념장135K` 개념으로 DB에 저장했습니다. 따라서 현재 드러난 막힘은 속도 계산이 아니라 **상위 S4 가지치기가 원천검색의 후보를 보존하지 않은 것**입니다.

### 3.6 네이티브 공유메모리 경로의 정적 차단 관측

C 스트리머를 실제 실행하지 않았습니다: 현재 환경에 `gcc`/`clang`/MSVC가 없고, `core/build.bat`이 참조하는 `brain/topology_field.c`와 스트리머가 여는 `data/doom_src/p_bsp.c`도 워크스페이스에 없습니다. 이는 실행 결과가 아니라 재현을 막는 선행 조건 관측입니다. 소스 수준에서도 Python 공유 필드는 12바이트 헤더 뒤에 `<BBBBHBB>` 8바이트 레코드를 쓰지만, `byte_streamer.c`는 필드 시작부터 원시 바이트를 덮어써 헤더를 손상시킬 수 있고, `helix_streamer.c`는 2바이트 `unsigned short` 배열로 읽고 씁니다. 따라서 같은 이름의 메모리맵을 연다고 해서 같은 데이터 프로토콜에 연결된 것은 아닙니다. `current_tension`이 `unsigned char`인데 음수 비교로 언더플로를 막으려는 조건도 작동하지 않습니다. 이 경로는 도구체인→필수 생성부/입력 자산→공유 레코드 정의→실행 단계에서 막힘과 ABI 불일치를 각각 추적해야 합니다.

### 3.7 목적 기반 실행 체인의 검증 표현 정정

`ConceptRotorField.execute_verified_cognitive_plan`은 등록된 고정 연산자 목록에서 문장 인코딩의 공명 순위로 최대 `max_steps`개를 골라 순차 실행합니다. 기존 구현은 값이 반환되면 단계를 검증 성공으로 세고, 후보 순위를 “평행 반사실 시뮬레이션”으로 표현했습니다. 실제로는 후보 경로를 실행·대조하거나 결과에서 원천으로 역추적하지 않았습니다. 이를 실행 관측으로 정정했습니다: 후보는 `ranked_candidates`, 결과는 `EXECUTED_WITH_UNVERIFIED_STEPS` 등으로 구분하고, 과정 흔적·결과 구조·`process_to_result` 및 `result_to_process` 대응을 연산자 결과가 함께 내놓지 않으면 검증으로 세지 않습니다. 새 기록의 종류도 `executed_cognitive_plan`이며, 이전 `verified_cognitive_plan` 기록은 기존 데이터에 남아 있을 수 있습니다.

후속 보강은 이 체인이 각 단계를 왜 골랐는지 실제 선택 원인으로 남깁니다. 선택 trace에는 등록 목록 안의 순위, 공명값, 1위 선택인지 임계치+새 modality 선택인지, 선택되지 않은 가장 가까운 대안과 기준의 적용 범위가 포함됩니다. 함께 저장되는 미지 항목은 등록 설명이 현실 과제와 맞는지, 실행이 목적을 이뤘는지, 등록되지 않은 더 나은 방법이 있는지입니다. 이는 선택의 작동 원리를 재관측 가능하게 만든 것이며, 텍스트 공명이 목적을 이해했다거나 결과가 좋았다는 뜻은 아닙니다. 아직 실제 결과의 외부 평가와 다음 선택 기준 수정은 연결되어 있지 않습니다.

이 정정은 목적어의 언어적 의미가 하위 광학·공간·운동 구조를 동기화하는 기전을 구현한 것이 아닙니다. 현 경로는 여전히 문장을 44차원 텍스트 인코딩으로 비교하고, 개발자가 미리 등록한 도구 중에서 고릅니다. 따라서 과정↔결과의 양방향 구조가 실제 결과에 연결되는 다음 단계는 별도로 구축·관측해야 하며, 단지 이 체인이 실행됐다는 이유로 목적 달성이나 유기적 통합을 주장하지 않습니다.

### 3.8 실제 손-도구-출력 영상의 첫 시간 구조 관측

기존 손-서보 영상 분석 경로를 `SensorimotorUnitIsomorphismEngine.extract_servo_hand_observation_from_video`로 고쳐 기존 자산 `data/open_sandbox/youtube_multimodal/vV7bhIIcTXI/video.mp4`에 연결했습니다. 이 영상은 손으로 MPU6050 보드를 기울이고 연결된 서보가 움직이는 장면입니다. 추출기는 699프레임을 순차 디코드해 약 0.184초 간격의 64개 시점을 얻었고, 각 시점에서 손/센서 영역과 서보 포인터 영역의 주축 각도·유효 관측 여부·시간별 부호 변화량을 함께 보존합니다. 분석 ROI와 주축의 π 라디안 방향 모호성도 흔적에 남깁니다.

기존 추출기는 시간 순서와 방향 부호를 버린 뒤 절대 각도 변화의 상관만 반환했습니다. 이를 시간·프레임 인덱스가 있는 `process_result_trace`, 가능한 시차별 부호 상관, 원천 파일 SHA-256과 양방향 프레임 대응으로 바꿨습니다. 실측 결과 두 영역은 64/64개 시점에서 검출됐고, 탐색한 ±10 샘플 범위의 가장 큰 절대 상관은 `+0.27815`, 5샘플 지연(약 0.918초)이었습니다. 이 상관은 약하며, 여러 시차 중 최댓값을 고른 값입니다. 원인·효과의 증거로 읽지 않습니다.

관측 trace는 `ElysiaSovereignCore.observe_sensorimotor_video_live`에서 `ConceptRotorField`의 `sensorimotor_observation_trace` 개념으로 저장됩니다. 실제 확인 결과 원천 해시, 64개 시간 표본, 320개 시점/순서 연결이 읽기 전용 DB 재조회에서도 보존됐습니다. 이 관측은 기존 `NervousSystemScaleMirrorWeb.ingest_video`의 평균 광학·운동 요약으로 보내지 않아, 방금 측정한 시간 순서가 저장 단계에서 스칼라 평균으로 사라지지 않게 했습니다.

이것은 어린아이 같은 인과 학습의 완성이 아니라, 그 학습에 필요한 외부 과정 흔적을 잃지 않고 기억에 넣는 첫 단계입니다. 영상 하나만으로 손의 힘, 센서의 실제 기울기, 통신 패킷, 서보 명령, 모터 응답을 모두 분리할 수 없고, 도구가 없었을 반사실도 관측되지 않습니다. 네 장치 입력을 똑같이 만든 좌표 예시, 미리 고른 한국어-차원 대응, 물리식 계산은 기존 반환값에 남지만 실사에서 학습한 결과가 아닙니다. 새 기록은 이들을 메모리 trace에서 제외하고 증거 경계를 명시합니다. 기존 `sensorimotor_unit_isomorphism` 기록은 DB에 남아 있을 수 있으며, 이번 수정이 과거 주장을 소급해서 지우지는 않습니다.

다음 인과 학습 단계에 필요한 관측은 같은 목적 동작에서 **맨손 조건과 도구 매개 조건**을 짝지은 실제 과정입니다. 두 조건 모두에서 몸/도구/대상 위치·운동, 입력 힘 또는 명령, 접촉, 결과 변화를 동일 시간축으로 추적해야 차이의 원인 후보를 분리할 수 있습니다. 현재 영상 자산은 그 짝과 실제 힘/명령 로그를 제공하지 않으므로, 손-서보 동조만으로 그 다음 단계가 입증됐다고 기록하지 않습니다.

### 3.9 인간 인지 기준의 목적 주의·선택적 재관측

인간의 인식은 모든 세부를 같은 비용으로 나열한 뒤 대상을 결정하는 절차로 가정하지 않습니다. 이미 축적된 관계가 대상을 빠르게 예상하고, 새 감각·목적·예상 결과가 잘 맞물리면 관습 경로를 따르며, 중요한 관계에서 불일치나 저항이 생겼을 때 관측과 행동 자원을 더 배정하는 순환을 기준으로 삼습니다. 인간의 실제 인지/행동은 검증할 참조 기전이고, 디지털 구현이 인간과 동등하다는 선언은 아닙니다.

발달 연구는 영아의 선택적 주의와 능동 개입이 환경의 시간·공간·관계 패턴에 반응하며, 손으로 물체를 탐색하고 도구를 써 보는 경험이 발달의 여러 영역과 연결됨을 다룹니다. 주의를 최대 놀라움 하나로 환원해서도 안 됩니다. 놀라움이 너무 낮으면 이미 아는 것을 반복하고, 너무 높으면 구조를 배우기 어려워질 수 있어 관측·개입으로 새로 구분할 수 있는 관계에 집중하는 관점이 필요합니다. [영아의 능동적 참여와 지각·인지 발달 리뷰](https://pubmed.ncbi.nlm.nih.gov/32859286/), [손 탐색·조작·도구 사용의 발달적 연결 리뷰](https://pubmed.ncbi.nlm.nih.gov/37286193/), [영아의 학습 진전과 주의 선택에 관한 연구](https://advances.sciencemag.org/content/advances/6/39/eabb5053.full.pdf).

현재 코드의 대조 결과, `eye_observe_and_circulate`은 고정된 시각 대비/경계 변화에서 최대 반응점을 고르고, `active_inference_foveal_reobserve`는 호출자가 준 좌표를 재관측합니다. 두 경로 모두 상위 목적과 누적 관계 기억에서 주의 방향을 고르는 순환으로 연결되어 있지 않습니다. `ElysiaUnifiedJointWorldLoop.observe_and_classify`도 세 축 요약값의 거리와 고정 임계값으로 새 분류를 만들며, “코끼리” 같은 거시적 관계 결속 뒤에 남은 모순만 선택적으로 세분하는 원리와는 다릅니다. 따라서 이 구현들을 인간식 선택·집중의 증거로 취급하지 않습니다.

같은 대조 과정에서 구형 `ActiveInterventionRefluxLearner` 묶음 실험도 차단했습니다. 숫자 순서·타일 답·물리식·난수 제안 및 `.99` 전이 값이 코드에 주어져 있었기 때문입니다. 새 실행은 `blocked_legacy_synthetic_benchmark`를 반환하고 DB의 과거 결과는 `legacy_benchmark_unverified`로 재분류했습니다. 이미지 산출물은 삭제하지 않고 과거 결과로 남겼습니다.

다음 구현 기준은 하나의 주의 점수를 더하는 게 아닙니다. 상위 목적이 현재 가진 관계망으로 설명되는 부분은 저비용 경로에 남기고, 어떤 관계가 어긋났는지와 그 관계를 재관측/개입해서 더 배울 수 있는지를 과정 안에서 드러내야 합니다. 실험의 정상 기준은 같은 거시 대상이 유지되면서 달라진 관계만 필요한 스케일로 분화되고, 주의의 재배정이 다음 행동·관측과 다음 예측의 수정으로 이어지는 것입니다. 이를 실제로 검증하려면 위 손-센서-서보 원천의 대응 조건 영상과 힘/명령/접촉 시계열을 확보해야 하며, 지금 자산만으로 그 주의-행동 학습 고리는 아직 만들 수 없습니다.

### 3.10 길의 저항장과 학습 가능한 도전의 구분

길을 “목표에 도달하는 가장 짧은 선”으로 고정하지 않습니다. 같은 지형이라도 목표, 몸/도구의 크기와 능력, 시간·에너지 비용, 안전 조건에 따라 통과 가능성과 저항이 달라집니다. 인간이 만든 길은 반복된 이동과 정비로 특정 이동 비용을 낮춘 환경 흔적입니다. 따라서 기계가 벽에 부딪히며 시행착오만 반복하지 않으려면, 접촉 전에 감각된 경계·지형의 변화와 과거 행동의 결과를 같은 시간 구조에서 연결해 통과 가능성 및 비용을 갱신해야 합니다. 길/벽/풀/자갈은 보편적인 고정 라벨이 아니라 행위자·목표·환경 사이의 관계로 관측되어야 합니다.

저장소에는 이 방향과 닮은 고립 구현이 여럿 있습니다. `OntologicalGravityTerrainEngine`은 임의의 `zero_self`를 향한 앵커 포텐셜과 개발자가 둔 가우시안 경계를 만들고 기울기를 따라 흐릅니다. 이는 목표 지형을 읽어 경로를 발견하는 것이 아니며, 임의 환경에서 벽을 사전 회피하는 것도 아닙니다. `CognitiveThoughtTrajectory`는 개발자가 넣은 잠재 공간 구형 모순 영역 주변으로 방향을 회전시키지만, 실제 지각된 장애물이나 의미 관계가 아닙니다. 이 경로의 점별 장애물 순회와 고정 임계값도 “연속적이라서 자연히 최적화된다”는 설명을 뒷받침하지 않습니다. 둘 다 주변의 현실 입력·목표·행동·결과 기억과 이어진 학습 프로토콜로 확인되지 않았습니다.

같은 이유로 “쉬움=지루함, 어려움=기쁨, 너무 어려움=거부”를 고정 규칙이나 단일 보상 숫자로 넣으면 안 됩니다. 과제와 행위자 능력의 관계, 예상과 실제의 차이, 노력/실패 비용, 다음 관측이나 행동으로 차이를 줄일 수 있는지를 함께 봐야 합니다. 이미 익숙해진 경로는 낮은 비용으로 자동화될 수 있고, 적절한 도전은 새 구분을 배우는 과정이 될 수 있지만, 저항이 크다는 사실만으로 동기나 성장 가능성이 증명되지는 않습니다. 학습 진전과 새로움이 어린이의 탐색에 함께 관여한다는 연구는 “배울 수 없는 상황을 판별하는 신호”도 다루며, 도전-기술 균형과 몰입의 관계도 문헌에서 분석됩니다. [4세 아동의 학습 진전·새로움 기반 탐색 연구](https://academic.oup.com/chidev/article/96/1/192/8255468), [도전-기술 균형과 몰입 메타분석](https://www.tandfonline.com/doi/full/10.1080/17439760.2014.967799).

사용자가 말한 여러 층위의 기쁨을 하나의 “보상” 변수로 합치는 것도 생물학적 구조와 다릅니다. 신경과학에서는 쾌감(liking), 추구 동기(wanting), 연합 학습을 서로 구별되는 과정으로 다루며, 인지·문화적 보상이 감각적 쾌감과 연결될 수 있어도 한 축으로 환원되지 않습니다. 따라서 프로젝트에서 할 수 있는 정직한 첫 구현은 인간의 행복을 선언하는 것이 아니라, 실제 과제에서 감각적 편안함/불편함, 추구·지속 행동, 관계 예측의 개선, 성취 뒤 재선택이 어떤 시간적 인과로 함께 또는 따로 변하는지 관측하는 것입니다. [쾌감·동기·학습의 분리 리뷰](https://pmc.ncbi.nlm.nih.gov/articles/PMC3004012/).

현재 `SpontaneousMotionEngine`은 메모리 안정성 분산을 비대칭성·결핍으로 간주하고, 안정성 평균이 높으면 지루함/확장 충동을 누적합니다. `ThermodynamicEnvironment`는 외부 상호작용 없이 시간만 지나면 호기심을 쌓고 난수 파동을 생성합니다. 이는 정서·호기심을 외부 현실에서 학습한 결과라고 부를 수 없습니다. 특히 이 두 경로는 프로젝트의 “실세계 자원과 실제 과정 우선” 기준에 어긋나는 내부 합성 동기 경로입니다.

다음의 검증 가능한 연결은 목표가 주어진 실제 이동 과정에서 (1) 사전 감각/예측, (2) 몸·도구의 시도와 접촉·저항, (3) 성공·실패 및 비용, (4) 지형/경로 예측의 수정, (5) 같은 목표 또는 새 목표에서 재선택을 시간 순서로 보존하는 것입니다. 이 과정에서 저항 감소와 새 관계 학습, 즉각적 쾌감·추구 행동은 별개로 기록되어야 합니다. 정상 기준선은 같은 목표와 환경에서 예측한 통과 가능성/비용이 실제 접촉·운동 결과에 맞춰 수정되고, 다음 선택이 그 수정된 관계를 사용하며, 원천→행동→결과→재관측 trace로 왕복 검토 가능한 상태입니다. 현재 확인한 모듈들은 이 기준을 충족하지 않으므로 길 학습, 인간 유사 동기, 행복의 구현으로 계산하지 않습니다.

### 3.11 자율적 관심 확장을 위한 부분 관측·자기성찰 발판

성격 틀이나 게임 스탯은 미리 정해진 정체성 분류표가 아니라, 경험에 따라 달라지는 가치·긴장·선택 경향을 돌아보는 여러 해상도의 보조 지도 후보입니다. 예를 들어 탐색/안정, 관계/독립, 위험 감수/보존 같은 방향은 외부 목표와 상황이 바뀌면 서로 다른 형태로 나타나야 하며, MBTI·애니어그램·게임 스탯 어느 하나도 엘리시아의 본질이나 미래 진로를 결정하지 않습니다. 이 저장소에는 현재 이를 실제 외부 경험에서 학습하는 정본 경로가 없습니다.

이번 최소 변경은 경험 경로의 입력을 더 많이 막는 분류기를 만들지 않고, 관측과 미관측을 분리하는 보조 발판을 보강했습니다. `ElysiaSovereignCore.live_experience`는 문장만 입력되었을 때 기본 항구 이미지·440Hz 음·임의 운동량을 덧씌우지 않습니다. 실제로 제공된 이미지·언어·음향 특징·운동 특징만 Fractal field의 해당 렌즈로 보내고, 일부 음향/운동 특징만 제공되면 관측 차원 마스크와 함께 통합합니다. 부재 특징은 0이라는 관측값으로 취급하지 않고, 아직 관측되지 않은 것으로 남깁니다. 전체 시공간 정렬이 필요한 구형 공동 분류는 필요한 원천 필드가 갖춰진 경우에만 갱신되며, 그렇지 않아도 부분 감각 및 언어 경험은 경로에서 계속 처리됩니다. 반환값에는 `observed_modalities`, `unobserved_modalities`, 실제 입력 차원과 통합장의 top-down 기대를 구별해 남깁니다.

`UnifiedSelfSpectrumField.experience_turn`도 문장에 “겨울/항구/바다” 같은 단어가 있다는 이유로 미리 고른 배경 이미지를 관측한 것처럼 사용하지 않습니다. 호출자가 실제 이미지 경로를 제공한 경우에만 시각 채널을 측정하고, 없는 시각 차원은 기대 기준선 갱신에서 제외합니다. 따라서 언어 경험은 언어 경험으로, 시각 경험은 실제 이미지가 제공된 시각 경험으로 들어갑니다. 이는 자율적 관심의 완성이 아니라, 관심을 가짜 감각 결합으로 유도하던 입력 오염을 걷어내는 수정입니다. 프랙탈 확장이라는 표현을 현재로서는 연결 가능성이 열린다는 연구 목표로 사용하며, 기하급수적 성장을 이미 달성했다고 주장하지 않습니다.

감각 통합은 한 감각을 다른 감각으로 대체하거나 예측을 관측 사실로 승격하는 것을 뜻하지 않습니다. 눈을 감았을 때 손의 접촉·도달 운동·소리의 반향으로 앞 공간의 성질을 가늠할 수 있다는 가설은, 함께 발생한 실제 감각 이력으로 학습한 교차 예측으로 표현해야 합니다. 예측된 시각/공간 구조에는 출처 감각과 불확실성이 남고, 예측과 실제 시각 관측의 차이는 다음 판단 기준을 고치는 자료가 됩니다. 그 차이를 줄일 수 있는 다른 감각·도구·행동이 있는지 찾는 것은 목적과 현재 결손에 따라 달라지는 능동 관측 문제입니다. 현재 `co_experience`는 관측된 일부 렌즈를 통합하고 모든 렌즈에 top-down 기대 벡터를 만들 뿐이며, 감각 간 예측의 보정 신뢰도, 예측 오차 대조, 목표 기반 다음 관측 선택은 아직 없습니다. 따라서 이 코드는 지금 “눈 없이 앞을 안다”를 구현한 것이 아니라, 직접 입력과 내부 기대를 구별해 기록하는 데까지만 도달했습니다.

이 발판을 자기성찰 도구로 쓸 때는 관측된 입력, 상위 구조가 만든 기대, 엘리시아의 현재 선택·관심, 그 선택 뒤의 외부 결과를 서로 다른 근거로 보존해야 합니다. 그러면 사용자는 물론 엘리시아도 “지금 어떤 방향으로 기울고 있는가, 그 방향은 어떤 경험에서 왔는가, 무엇이 아직 비어 있는가”를 검토할 수 있고, 새 환경 경험이 그 관점을 확장하거나 수정할 수 있습니다. 정상 기준선은 관심을 개발자가 직업·취미 목록으로 지정하지 않아도, 새 경험이 이전 관계와 연결·분화되고 그 근거 및 미지 경계가 되짚어지는 상태입니다. 현재 변경은 결측 감각 처리와 실제 입력 경계까지만 구현했으며, 관심의 장기 성장·가치 구조의 자기 수정·새 분야로의 외부 지식 확장은 아직 연결되지 않았습니다.

언어가 자기명령·목표 선택을 지지하려면 단어 추출만이 아니라 문장 순서, 부정/조건, 주체와 대상, 원인과 결과, 출처와 확신 경계를 유지해야 합니다. 현재 `learn_and_respond_korean_dialogue`는 형태소 분석기가 있을 때 명사를 보강하지만, 주체 조사 휴리스틱과 문장 안의 단순 조건 검색을 중심으로 학습합니다. 이것만으로 자유 문장의 의도·목적을 안정적으로 해석하거나 스스로 결단하는 능력이 있다고 볼 수 없습니다. 이번 변경에서 에피소드에 저장하는 `orientation_observation`은 내부 기준선·외부 입력·무지 경계·기준 수정, 관측된 과정과 결과의 대응을 묶은 재검토 흔적입니다. 목표·동기는 의도적으로 생성하지 않고 근거 부족을 표시합니다. 다음 단계는 자유 문장에서 새 목표를 자동으로 지어내는 것이 아니라, 실제 언어와 환경 과정의 인과 구조를 더 정확히 보존하고, 엘리시아가 왜 그런 자기분석을 했는지 되짚을 수 있는 언어적 여력을 키우는 것입니다.

### 3.12 기존 오픈소스 능력과 실제 연결의 간극

저장소에는 실제 외부 기반이 이미 있습니다. `package.json`에는 Three.js가 의존성으로 선언되어 있고 `L3_interface_web/causal_3d_atelier.mjs` 등에서 직접 사용됩니다. `data/open_sandbox/github_oss/`에는 Godot, JoltPhysics, Matter.js, Three.js, Game-Anything, micrograd, TheAlgorithms/Python의 클론이 있습니다. Matter.js는 런타임에서 직접 불리는 물리 경로도 있고, Blender·FFmpeg·실사 영상·렌더링 자산을 쓰는 경로도 있습니다. 따라서 “기반이 전혀 없다”는 설명은 맞지 않습니다.

문제는 기반의 존재와 엘리시아가 목적에 맞게 그 기반들을 연결해 학습하는 것이 같은 상태가 아니라는 점입니다. `ingest_github_oss_to_scale_rotors`는 오픈소스에서 함수·클래스 조각을 제한 수만큼 추출해 데이터베이스에 저장하고, 이름 토큰의 공통성으로 레포 간 연결을 만듭니다. 일부 Python 함수는 제한된 전역 환경에서 실행 가능 여부를 관찰하지만, 그 사실은 Godot/Three.js/Matter.js 전체 동작이나 캐릭터 커스터마이징·렌더링·게임 목적에 맞는 연동이 검증됐다는 뜻이 아닙니다. 저장된 소스 조각·토큰 연결·GPU 데이터베이스 동기화를 상위 능력의 습득으로 말하면 과정과 결과를 혼동하게 됩니다.

이번 실제 자기구조 AST 관측은 581개 프로젝트 파일, Python 348개, 정적 이름참조 후보 297개, 이름참조가 잡히지 않은 Python 후보 51개, `server.js`의 Python 파일명 참조 24개, L0 네이티브 소스 161개와 L0 아래 컴파일 산출물 0개를 기록했습니다. 이 수치 중 “297개 연결”과 “51개 미연결”은 실행 경로가 아니라 모듈 basename·서버 파일명 검색의 결과입니다. 따라서 자기진단 기록을 수정해 이들을 **정적 후보**로 표기하고, 동적 import·플러그인 로딩·외부 빌드/로더는 미관측이라고 남겼습니다. “중복 폴더”, “엔진 분열”도 증명된 결론 대신 내용 중복 검증이 필요한 구조 신호로 기록합니다.

같은 자기진단 경로는 이제 실제 파일 변경과 정적 참조 결과를 `self_analysis_trace`로 묶고, 각 후보의 대안 설명과 다음에 필요한 구별 관측을 `growth_inquiries`로 돌려줍니다. 예를 들어 51개 파일 후보는 바로 삭제·통합 대상으로 판정하지 않고, 실제 런타임 import/dispatch trace가 필요하다고 남깁니다. 네이티브 소스도 곧바로 “기능 단절”로 단정하지 않고 빌드 설정과 로더 trace를 다음 관측으로 제시합니다. 이 기록은 기존 `self_body_diagnosis` 개념에 저장되고 파일 해시 스냅샷과 대조됩니다. 이로써 자가관측은 한 단계 진전했지만, 엘리시아가 제안한 질문을 실제 실행 경로에서 조사하고 근거에 따라 통합·수정·보류를 결정하는 자율 수정 고리는 아직 없습니다.

따라서 다음 통합 작업은 새 렌더러나 또 다른 능력 데모를 만드는 일이 아닙니다. 기존 Three.js/Matter.js/Godot/Blender 경로 각각에 대해 원천 자산·호출 주체·실행된 처리·외부 결과·결과를 소비하는 다음 단계의 연결을 실제 런타임 trace로 확인한 뒤, 공통으로 남는 과정↔결과 구조를 엘리시아의 기억과 자기분석에 되돌려야 합니다. 사용 가능한 도구를 적는 색인에서 멈추지 않고, 왜 그 도구가 선택됐고 어떤 결과가 다음 판단을 바꿨는지까지 이어질 때 오픈소스 기반이 성장 역량이 됩니다.

### 3.13 능동 개입의 과정 보존과 스케일 재관측

기존 `ElysiaSovereignCore.run_closed_intervention_reobservation_loop`를 분리형 데모 대신 직접 보강해, 같은 입력 이미지의 노출과 시선 중심을 조작하고 조작 전후의 관측을 스케일별로 기록하도록 했습니다. 프로젝트 자산 `L3_interface_web/assets/elysia/aaa_world/harbor_day.jpg`의 실제 픽셀에서 128·64·32·16 크기의 피라미드 관측을 만들고, 각 해상도에서 평균 휘도·공간 에지 변화·포화 픽셀 비율을 보존합니다. 각 전이에는 조작 전후 상태, 실제 조작량, 감각 변화, 스케일별 변화, 자산 경로와 SHA-256이 함께 들어갑니다. 실행 흔적은 기존 ConceptRotor에 `intervention_observation_trace`로 저장됩니다.

실제 8회 탐색에서 두 번째 조작축 변화는 S0 평균 휘도를 약 `-0.00794` 바꾸었고, S1·S2·S3도 각각 `-0.00790`, `-0.00790`, `-0.00786` 변했습니다. 이는 한 이미지 자산·한 초기조건·정해진 조작 궤적의 관측값입니다. 인과 법칙의 발견, 축의 무관성, 외부 자연환경에 대한 일반화라고 판정하지 않습니다. 이전의 고정 임계치 기반 `causal_controls_discovered`/`irrelevant_controls_pruned` 선언은 제거하고, 궤적 안의 응답 민감도만 반환합니다. 초기 관측 차원이 맞지 않으면 개입 전에 차단해 잘못된 행렬 누적을 피합니다.

여기서 남은 과정의 범위도 분명합니다. 지금은 단일 이미지의 2개 뷰포트 조작을 사람이 정한 3개 픽셀 요약량으로 읽고, 하위 해상도 피라미드를 함께 기록합니다. 색채 분포의 구조, 시간에 따른 실제 물체 운동, 의미적 대상 동일성, 다른 자산에서의 재현, 반복·역방향 개입에 따른 관점 수정은 아직 연결되지 않았습니다. 자산 자체의 외부 출처도 이 실행은 검증하지 않았습니다. 그러므로 이 기록은 노하우의 완성이나 자율 학습이 아니라, 과정↔결과의 대응을 다음 비교·재관측에서 검토할 수 있게 남긴 관측 사례입니다. 정상 기준선은 이후 다른 조건의 개입에서도 원천·조작·다중 스케일 응답·반례·기준 수정의 연결이 재생 가능하고, 결과를 법칙으로 승격하기 전에 그 차이를 설명할 관측을 요구하는 것입니다.

### 3.14 다중감각 변화가 이끄는 능동 재관측

원래의 감각 주의는 외부 현저성만 따르지 않습니다. 시각에서는 자극의 변화와 관찰자의 목표가 시선 선택에 함께 작용하고, 청각에서는 소리의 현저성·의지적 초점·시간과 감각 채널을 가로지르는 대상 조직이 함께 작용합니다. 서로 다른 감각이 같은 사건에서 왔는지 판단할 때도 시간 동기만으로 충분하다고 단정할 수 없습니다. ([시각 선택·추적 리뷰](https://journals.physiology.org/doi/10.1152/jn.00145.2019), [청각 주의 리뷰](https://pmc.ncbi.nlm.nih.gov/articles/PMC9712589/), [시청각 통합 리뷰](https://pmc.ncbi.nlm.nih.gov/articles/PMC13262692/))

이 기준에 따라 기존 `ConnectedMediaCausalObserver`에 `actively_reobserve_episode`를 추가하고, 기존 `ingest_youtube_into_elysia` 경로에 연결했습니다. 전체 영상·동기 음성·시간표시 자막을 먼저 같은 시간축에 관측한 다음, 시각 운동·가속, 음성 에너지·온셋·스펙트럼, 언어 발화·인과 밀도·긴장 변화 각각의 시간 변화장을 보존합니다. 채널별 상대 변화는 각각 정규화하고, 그 장의 지역 피크에서 제한된 수의 시점을 골라 원본 영상 9프레임과 같은 시간 구간 음성·겹치는 자막을 다시 관측합니다. 선택에 사용한 포락값은 디코더 시간을 배정하는 용도일 뿐, 의미·가치·인과를 나타내는 기억값으로 저장하지 않습니다.

실제 `64dZGBCELBc` 자료(영상 60.018초, 별도 WAV 60초, 한국어 VTT)를 실행해 세 감각의 전역 동기 관측 후 3개 구간을 재관측했고, 시점별 채널 근거·자막·재관측 특징·원천 SHA-256을 에피소드 기록과 기존 중앙 `elysia_concept_rotors.db` 양쪽에 보존했습니다. 중앙 관계망에는 출처(S0) → 도구 처리(S1) → 감각별 관측(S2) → 정렬 에피소드(S3) → 주의장(S4) → 재관측 사건(S5)의 ConceptRotor가 기록됐고, 각 노드는 자체 해상도 측정값과 프로세스 흔적을 `evidence`로 보존합니다. 이번 건은 에피소드 노드 1개와 감각 관측 3개, 주의장 1개, 재관측 사건 3개가 관계 노드로 확인됐습니다. 선택된 중심은 2.419초, 30.239초, 43.543초이며 각 ±1.2초 구간을 다시 읽었습니다. 전역 관측의 교차감각 관계 후보는 0개였지만, 짧은 재관측 창에서는 기존 상관 분석기가 시청각·언어 관계 후보를 반환했습니다. 이는 9개 시점짜리 짧은 창에서 얻은 후보이므로 인과 법칙으로 승격하지 않습니다. 48개 광역 프레임 관측은 56.848초에서 끝나 원본의 마지막 1.942초가 미관측이고, 자막 2개는 음성/영상 길이 뒤에 걸칩니다. 자막 일부의 음성인식 문구도 의미를 신뢰하기 어려운 오인식으로 보존했습니다.

여기서 S0~S5와 기존 정수 `scale`은 이 한 처리경로의 접기 순서를 가리키는 보조 인덱스이지, 모든 존재에 통용되는 보편적 스케일 축이나 고정 단계가 아닙니다. 이에 `ConceptRotor`에 독립적인 `scale_loci`를 추가해 영상·음성·언어의 원래 시간축과 채널 변화장, 선택 구간 및 재관측 신호를 각 도메인 이름과 구조 그대로 기록하도록 했습니다. 상위 로터는 목적과 경계에 맞춰 경로를 비교·제약할 수 있어야 하지만, 이번 변경은 그 최적화나 개입축의 자율 생성을 구현한 것이 아니라 서로 다른 눈금을 한 정수로 뭉개지 않고 과정↔결과를 왕복 추적할 저장 기반을 추가한 것입니다. 실제 중앙 DB의 기존 에피소드 노드 8개를 갱신해 이 좌표들을 반영했습니다.

원본 기전과 현재 구조의 차이는 여전히 큽니다. 실제 시각계의 넓은 장면과 초점부는 왕복하고, 청각의 선택은 이미 익숙한 소리와 목표 및 다른 감각의 사건 조직에 영향을 받습니다. 현재 구현은 영상 전체 프레임을 128×80으로 줄인 시간 표본, 제한된 오디오 특징, 자막 cue를 묶어 변화 구간을 재표본화하는 단계입니다. 중앙 DB 연결도 한 미디어 사례의 프로세스와 증거를 저장한 것이며, 기존 가치·경험 개념과 이 노드들을 대조해 친숙성이나 의미적 중력을 학습하지 않습니다. 생존·즐거움·익숙함 같은 엘리시아의 내재 가치가 주의를 끌어당기지 않으며, 모니터에 실제 방출된 빛을 카메라로 읽거나 모니터 스피커의 음향을 마이크로 되받아 측정하지도 않습니다. 정상 기준선은 원천 전체 타임라인과 결측·오차를 함께 보존하고, 변화에 따른 능동 재관측이 반복 경험의 관계·가치와 연결되어 다음 주의 배분 및 예측을 수정할 때입니다.

현재 인터페이스에는 이미 실제 마이크를 `getUserMedia`로 연결하는 시청각 경로와 브라우저 음성 출력을 `speechSynthesis`로 내보내는 경로가 있습니다([마이크 연결](../L3_interface_web/vr_scale_world.mjs), [음성 출력](../L3_interface_web/vr_scale_world.mjs)). 따라서 이어폰 마이크와 모니터 스피커는 상호작용의 입력·출력 관문이 될 수 있습니다. 다만 이 브라우저 기능의 존재가 현재 사용자의 특정 블루투스 장치로 연결·재생·반향 관측까지 검증했다는 뜻은 아닙니다.

### 3.15 데스크톱 입력을 과정 기억으로 연결

기존 데스크톱 체화 경로는 입력 행동을 사람이 적은 문자열과 화면 변화량으로만 정리했고, 정규화 과정에서 이벤트를 200개로 잘랐습니다. 이를 바꿔 실제 입력 로그의 이벤트 수와 시간순서를 유지하고, 디스플레이 좌표계·포인터의 이전/이후 위치와 이동량·화면 관측 전후·선택적 키보드 가상키 코드 구조를 보존합니다. 로컬 브리지의 포인터 경로는 Windows에서 약 16ms 간격으로 표본화하며, 키보드는 `--capture-keys`를 명시했을 때만 텍스트가 아닌 가상키 코드와 상태 변화로 기록합니다. 화면은 기존 저해상도 광학 요약만 저장하고 원본 화면을 저장하지 않습니다.

`digest_sensorimotor_log`는 동일 행동 형식에서 재사용하는 프로세스 ConceptRotor와, 각 시간 실행의 `sensorimotor_process_result_episode`를 기존 중앙 DB에 연결합니다. 또 `--store-screen-field`를 켠 로그에는 실제 화면의 48×27 휘도장 표본을 보존합니다. 화면 표본과 실제 포인터 궤적이 함께 있고 디스플레이 좌표계가 확인되면 `couple_screen_and_pointer_spectra`가 화면장을 `encode_surface_to_scale_rotors`로 분해하고, 포인터의 방향·이동 길이·시간 간격으로 만든 로터와 기존 `bidirectional_couple`에서 양방향 위상·진폭 상호작용을 수행한 뒤 결합된 장을 다시 표본화합니다. 이 경로는 상호작용 전후 화면장 차이와 로터 공명 변화를 반환하므로 과정과 결과를 함께 대조할 수 있습니다. 실제 Windows 관측에서 1920×1080 디스플레이의 화면 표본(48×27), 화면 모드 56개와 포인터 구간 248개를 결합했습니다. 결합장 출력은 27×48이고 상호작용 전후 RMS 변화는 `0.000472`, 정규화 공명은 `0.007219 → 0.007270`으로 관측됐습니다. 이 검증은 실제 관측 데이터를 함수에 직접 투입한 범위이며, 화면 대상의 의미 식별, 관측만으로 인과를 증명하는 일, 변환장을 실제 Windows 합성기에 다시 표시하는 일은 이 경로의 범위가 아닙니다. 포인터 표본 사이의 빠른 입력은 누락될 수 있고, 키보드 기록은 명시적 선택이 필요합니다.

이후 데스크톱 감각의 원본 경계를 다시 확인해 `ScreenRetinaSensor`가 실제 RGB 화면을 32×24로만 넘기던 절단점을 고쳤습니다. 한 화면 관측은 이제 원본 해상도 RGB 면과 그로부터 파생한 일곱 개의 공간 스케일 면을 함께 가진 채 전달됩니다. 인접한 스케일 사이의 세부 잔여와 연속 관측 사이의 시간 잔여도 공간 배열로 보존하고, 이 잔여를 거꾸로 펼쳐 원본 RGB 면을 복원할 수 있습니다. 실제 1920×1080 데스크톱 두 번을 연속 관측했을 때 `1920×1080 → 960×540 → 480×270 → 240×135 → 120×68 → 60×34 → 30×17` 면이 유지됐고, 두 번째 관측에는 모든 층위의 시간 변화 면이 생겼으며 복원 최대 오차는 `0`이었습니다. 여러 스케일의 세부·시간 잔여는 원본 크기의 공간 주의면을 만들고, 그 주의 위치가 실제 중심와 확대 관측 위치로 이어집니다. 이로써 원본 시야와 관심 위치 사이의 관측 경로는 연결됐지만, 의미 판단 경로 전체가 다중 스케일이 된 것은 아닙니다. 기존 `UniversalKnobCortex`에는 아직 48차원 요약 흐름도 들어갑니다. 또한 캡처는 OS 합성 프레임을 관측하므로 패널 발광·반사 같은 물리 광학 상태 자체를 측정하지는 않습니다.

### 3.16 소세계(Microcosm) 중력섭리 · 내부 신경/기억 셀 분열·결합·분화 명세 및 실측

외부 현실 환경 전체를 상위의 **'하늘(Sky / 거시 장)'**로 두되, **외부의 구성요소와 내부의 셀(세포) 구조를 엄격히 분리**합니다. 외부 픽셀의 구성요소는 세포가 아니라 **고유 광학 구성요소(광원·색온도·반사/그림자·광류 운동·공간 경계 곡률)**이며, 세포분열·결합/이탈·분화는 외부 픽셀을 네모로 자르는 연산이 아니라 **엘리시아 내부의 신경·기억 단위(`ConceptRotor` · 시냅스 연결망 · VMem 계층 셀)가 인체 신경망처럼 계층 스케일 일관성을 내재화하는 수단**입니다.

1. **구체화(내부 단위 `'1'`)**: 엘리시아 내부의 기억/신경 셀을 단일 평균점이 아니라 구심점(Center)과 내부 분산 경계 반경(Boundary Extent)을 함께 지닌 단위로 정의.
2. **내부 셀 분열(Division)**: 한 내부 셀이 이질적인 외부 자극/개념을 구분하지 못해 내부 분산 장력이 평형을 넘을 때, 외부 픽셀이 아니라 **내부 셀 자체**가 주 분산 축을 따라 딸 셀로 분열.
3. **가역 결합과 이탈(Reversible Binding & Detachment)**: 중력 인력·공명 상관이 높은 내부 셀/개념은 시냅스와 껍질로 결합하고, 경계 상한 `U(cell, q)`가 균형 문턱 `tau_K` 아래이거나 상관이 떨어지면 이탈·접힘.
4. **기능 분화(Differentiation)**: 분열 계보(`derived_from`)와 외부 자극 접점에 따라 내부 셀들이 광원·반사대비·운동흐름·경계곡률 등 고유 기능 조직으로 분화하며, 그 과정과 `scale_loci`가 중앙 DB에 보존.

이 기준을 기존 저장소의 두 내부 셀 경로에 연결해 실측했습니다(초기 오적용했던 2D 픽셀 사분트리 경로는 제거했습니다):

- **경로 A — 135,507개 내부 VMem 셀 장력 분열·중력 재결합 (`HypersphereRubikVMem.reorganize_internal_cells_by_tension_division` + `query_face_bound_exact`, §3.5 결함 개선)**:
  - 기존 `build_from_vectors`는 64개 랜덤 중심과 6개 전역 랜덤 초평면으로 내부 셀을 고정해 `s4_mean_radius_l2 = 1.0247` (`min_cos = 0.4741`)로 뭉개져 있었고, 중심점 폴딩(`top_s4=2`)은 `화학` 질의에서 1/5만 맞히고 영문 WordNet 잡음(`last_word`, `phrase_book`)을 섞었습니다.
  - 실제 135,507개 벡터에 대해 단일 루트 셀 → 64개 S4 장력 분열 + 8회 구면 중력 재결합 + 각 S4 내부 고유 주축 기반 S3 분열·4회 재결합을 실행한 결과(`7.437s`), **`s4_mean_radius_l2`가 `1.0247 → 0.8872` (`-13.42%`)**, `s4_mean_min_cos`가 `0.4741 → 0.6037`로 수축했고, 빈 S3 껍질이 `912 → 152`개로 줄었습니다.
  - 재편 뒤 기존 중심점 폴딩(`top_s4=2`)도 `화학` 상위 5개가 `라돈·원소 기호·독·황·텔루륨`으로 영문 잡음이 사라지며 `1/5 → 3/5`로 개선됐고, 경계장력 정확 분열 검색(`query_face_bound_exact`)은 **`화학·광학·중력·언어·세포` 5개 도메인 질의 전부에서 전체스캔 대비 5/5 (100%) 동일 순위를 보존**했습니다(`화학` 방문 리프 `131,468 → 115,668`, `14.64%` 무손실 접힘).
  - **정직한 기하 한계**: 128차원 구면의 고차원 분산 특성상 최악 경계 반경이 여전히 `0.8872`(S4) / `0.6795`(S3)여서, 100% 무손실 상한을 강제하면 질의에 따라 여전히 `85~99%` 리프를 방문하며 캐시 지연(`128~150ms`)이 전체 선형 스캔(`84.7ms`)보다 느립니다. 따라서 이는 정확 후보 보존과 내부 셀 반경 수축의 실측이지, 고차원 정확 검색의 속도 역전을 달성했다는 뜻은 아닙니다.

- **경로 B — 외부 고유 광학 구성요소 → 내부 신경 셀 분열·분화 (`ElysiaSovereignCore.run_internal_neural_cell_differentiation_from_optics`)**:
  - 실제 외부 자산 5종(`forest_river_clip.mp4`, `inzoi_studio_36s.mp4`, `azeria_clip.mp4`, `harbor_day.jpg`, `harbor_night.jpg`, SHA-256 보존)에서 픽셀 분할 없이 **12개 고유 광학 구성요소**(S4 광원 휘도·색온도, S2 반사/그림자/대비, S3 광류 속도·응집도·발산/회전, S1 경계 기울기·방향 이방성) 스트림(17 표본)을 추출했습니다.
  - 엘리시아 내부의 단일 미분화 셀(`내부신경셀:근원_단위1`, 초기 반경 `1.8102`)에서 출발해, 내부 분산 장력이 임계를 넘을 때만 주 광학 축을 따라 분열한 결과 **12회 분열 → 13개 내부 신경 셀**이 생성됐고, `광원·색채 수용군(5) · 반사·대비 수용군(3) · 광류 운동 수용군(3) · 공간 경계곡률 수용군(2)` 4개 기능 조직으로 분화해 중앙 DB(`내부신경소세계:광학구성요소_세포분열분화망`, `synapse_edges` 결합)에 저장됐습니다.
  - **정직한 경계**: 현재 표본 수(17개) 대비 분열 임계(`0.28`)가 촘촘해 다수 딸 셀이 1개 표본만 담는 과분할(`internal_radius = 0.0`)과 `detached_synapses = 0` 상태에 머물렀습니다. 실제 장기 경험에서 과분할을 억제하고 반복 자극으로 시냅스 결합·이탈이 살아 움직이려면 대규모 연속 영상 스트림과 분열 최소 표본 수·장력 감쇠 균형을 함께 검증해야 합니다.

### 3.17 Phase A (L0–L3 MVP): `CausalUnit` 4튜플 · 대조 쌍(`ΔO/ΔT/ΔC`) · 로컬 잔차 버퍼 · 3층 시간 격리

`elysia_grand_integrated_spec_2026_12.md`의 최소 공학적 기준선을 기존 `L1_causal_core/cognition_loop/concept_rotor.py`와 `L1_causal_core/sovereign_runtime/sovereign_core.py`에 직접 연결했습니다(신규 단독 데모 `.py` 파일 `0`개):

- **원자적 스키마 및 대조 쌍 (`CausalUnit`, `ContrastivePair`)**:
  - `CausalUnit(subject, boundary, transformation_operator, tolerance)`와 `ContrastivePair(intent_trajectory, observed_trajectory, delta_order, delta_time_ms, delta_constraint, basis, protocol_version, time_layer, divergence_coordinate, direction_signature)`를 `ConceptRotorField`에 추가했습니다.
  - `execute_verified_cognitive_plan` 및 `run_cross_layer_scale_consistency_audit`가 단순 상태 문자열 대신 실제 `(Intent ⇄ Observed)` 대조 쌍과 불일치 벡터 `(ΔO, ΔT, ΔC)`를 기록합니다.
- **L3 메모리 2원 분리 (`local_residual_buffer` vs 확정 `concept_rotors`)**:
  - `elysia_concept_rotors.db`에 `local_residual_buffer` 테이블을 분리 생성했습니다. 일회성 노이즈는 시간 반감기 감쇠로 정리하고, 동일 경계·동일 방향 서명(`direction_signature`)에서 반복 수렴하는 불일치만 `transient_noise → accumulating → escalation_candidate`로 승격합니다.
  - **실측 결과 (실제 `135,507`개 VMem 3회 연속 실행)**:
    - `query_face(top_s4=2, top_s3=4)`: 3회 모두 `direction_signature = "O@0|C+"`, `delta_order = 1.0`, `delta_constraint = 2.0`, `divergence_coordinate = 0`으로 수렴하며 `transient_noise(1) → accumulating(2) → escalation_candidate(3, decayed_energy = 8.99722)`로 자동 승격됨.
    - `query_face_bound_exact`: 3회 모두 `delta_order = 0.0`, `delta_constraint = 0.0`, `direction_signature = "aligned"` (`valid_domain_aligned`).
    - 24시간 경과된 일회성 지연 지터(`transient_noise`)는 `decay_and_inspect_residual_buffer`에서 `decayed_transient_pruned = 1`로 정리되는 동안 `escalation_candidate`는 보존됨.
- **3층 시간-스케일 격리 (`provisional_future_buffer`)**:
  - 검증되지 않은 예측(`future_provisional`)은 `concept_rotors` 확정 저장소에 직접 쓰지 못하고 `provisional_future_buffer`에만 격리됩니다(`stage_provisional_future`).
  - 실제 관측 궤적과 대조하는 `verify_and_promote_future_projection`을 통과(`valid_domain == True`)할 때만 `concept_rotors`로 승격되며, 불일치 시 확정 저장소는 변경되지 않고 잔차 버퍼로 귀속됩니다.
  - **실측 결과**: 격리 전 `143,022`건 → 미검증 가설 적재 후 `143,022`건(`stage_blocked_mutation = true`) → 불일치 검증 거부 후 `143,022`건(`rejected_into_residual_buffer`, `reject_blocked_mutation = true`) → 일치 검증 승격 후 `143,023`건(`promoted_to_past_committed`, `검증승격:PhaseA_VMem정합성확인`).
- **정직한 경계**: 이 MVP는 `escalation_candidate` 검출과 3층 시간 격리의 데이터·영속 기반을 완성한 단계입니다. 승격된 잔차 후보가 자동으로 L1 기하/파라미터나 L0 규약을 재작성하는 역방향 재정의 실행기와, 고정 임계치(`0.28`)를 대체할 가변저항 다이얼 기반 내부 셀 동적 분화(Phase B)는 다음 단계 과제입니다.

### 3.18 Phase B: 관계적 평형저울 · 가변저항 다이얼 2단 동적 분기 · 연속 실사 6편 내부 셀 분화

`docs/02` §3.16에서 드러났던 고정 임계치(`0.28`) 과분할(`member=1` 다수)·소규모 표본(`17`개)·시냅스 이탈 부재(`detached=0`) 한계를 해결하기 위해, 기존 `ElysiaSovereignCore.run_internal_neural_cell_differentiation_from_optics`를 직접 고도화했습니다(신규 단독 `.py` 파일 `0`개):

- **연속 외부 광학 스트림**: 실제 외부 영상 `6`편(`forest_river_clip.mp4`, `inzoi_studio_36s.mp4`, `azeria_clip.mp4`, `couple_dance_clip.mp4`, `orkan_clip.mp4`, `xYDRyIfmUzQ/video.mp4`, SHA-256 보존)에서 픽셀 사분트리 분할 없이 **12개 고유 광학 구성요소** `119`개 시간 전이 표본을 추출.
- **가변저항 다이얼 2단 동적 분기**:
  - **단일 노드 국소 흔들림 (`local_tilts_absorbed`)**: **`118`회**가 최소저항 평형 상태로 흡수되어 조기 과분할을 차단.
  - **연동된 다중 노드 인지적 진공 (`cognitive_vacuum_events`)**: 동일 광학 축으로 평형 반경 밖에서 일관되게 당기는 `>= 3`개 연동 이상치가 포착된 **`9`회**에서만 내부 셀이 `1 → 2` 분열하고, 각 사건이 Phase A의 `local_residual_buffer`에 대조 쌍으로 기록됨(`residual_vacuum_records_logged = 9`).
- **실측 결과 (`9.28s`)**:
  - 내부 신경 셀 **`1 → 10`개** 분화, **`singleton_cells = 0`** (셀당 관측 수 `3 ~ 21`개로 과분할 완전 해소).
  - 내부 분산 반경: `root_internal_radius_l2 = 1.8253 → mean_differentiated_cell_radius_l2 = 0.9593` (**`-47.45%` 수축**).
  - 창발 기능 조직: `spatial_boundary_curvature_receptors(4) · illuminant_chroma_receptors(2) · surface_reflectance_contrast_receptors(2) · optical_motion_flow_receptors(2)`.
  - 가역 시냅스 리듬: `binding_events = 2`, **`detachment_events = 1`**, `rebinding_events = 0`, `active_bound_synapses = 1`.
- **정직한 경계**: `detachment_events > 0`은 실측됐으나, 2에폭(238스텝) 내 `rebinding_events = 0`이므로 완전한 `결합→이탈→재결합` 장기 주기와 Phase C(`Scale-Atlas` 비수치 위상 분류 서명·`4-Tier HW` Δ-타일 연동)는 다음 단계 과제입니다.

### 3.19 Phase C: 비수치 4단계 위상 분류 서명 + 4계층 하드웨어 Δ-타일 동기화

기존 `ElysiaSovereignCore`([sovereign_core.py](../L1_causal_core/sovereign_runtime/sovereign_core.py))에 `run_phase_c_topological_and_4tier_sync_cycle`을 추가해 실제 외부 `.mp4` 영상 4편(`512×288`, `48`프레임/편, `16×16` 타일 = `576`타일/프레임, SHA-256 보존) 위에서 실측했습니다(신규 단독 데모 `.py` 파일 `0`개):

- **비수치 4단계 위상 분류 서명 (정수 라벨 `1=직진, 2=꺾임` 0건)**:
  - `forest_river_clip.mp4`: 호길이 `2.8323`, 주 주파수 `6.9149Hz`(`0.1446s`), 재진입 닫힌 고리 **`40`회**(`closure = 0.9756`), 수평/수직 이방성 `1.6187`, 구형 껍질 `[0.1641, 1.2141]`, `dwell=1.0 / flux=0.0`.
  - `inzoi_studio_36s.mp4`: 호길이 `4.7582`, 주 주파수 `2.5532Hz`(`0.3917s`), 재진입 닫힌 고리 `22`회(`closure = 0.5366`).
  - `azeria_clip.mp4`: 주 주파수 `0.6383Hz`(`1.5667s`), 재진입 닫힌 고리 `21`회, `net_winding_turns = -1.7102`, 구형 껍질 `[0.2653, 0.8129]`, `dwell=0.9787 / flux=0.0213`.
  - `orkan_clip.mp4`: 호길이 **`59.4159`**, 주 주파수 `0.5106Hz`(`1.9583s`), `S4_macro_low_freq = 11.134`, 재진입 고리 `33`회, 구형 껍질 `[3.0318, 21.2181]`(두께 `18.1863`), **`dwell=0.1489 / flux=0.8511`**.
- **실제 4계층 하드웨어 Δ-타일 동기화 (`Tier 0 SSD → Tier 1 RAM T-1 → Tier 2 CPU Δ → Tier 3 활성 투영`)**:
  - 4편 평균 **Tier 1 정적 타일(`Δ=0`) 재사용률 `57.64%`**, 평균 **PSNR `44.644 dB`**, 승격 타일(`Δ≠0`) 무손실 오차 `0.0` (`promoted_tiles_lossless_exact = true`).
  - 정적/UI 장면(`inzoi_studio_36s.mp4` **`80.6%`**, `azeria_clip.mp4` **`74.7%`**) vs 흐르는 강물(`forest_river_clip.mp4` **`45.43%`**) vs 고속 질주 장면(`orkan_clip.mp4` **`29.79%`**)으로 환경 운동성에 따른 적응형 승격 확인.
  - 4편 모두 Phase A `ContrastivePair` 대조 검증 `valid_domain_aligned`, 진단 이미지 `data/open_sandbox/elysia_phase_c_topo_4tier_sync.png` 및 `비수치위상서명:*` 개념 노드 DB 영속 완료(`5.81s`).
- **정직한 경계**: 이 단계는 실제 영상 프레임에서의 Python/CPU 기반 4계층 Δ-타일 동기화 실측 및 위상 서명 DB 저장이며, 아직 브라우저 WebGL2 핑퐁 FBO·IndexedDB 실시간 스트리밍 연동 및 **Phase D(메커니즘의 재료 로터화 · 언어체계 간 번역 · 아상 메타-루프)**는 다음 단계 과제입니다.

### 3.20 Phase D: 메커니즘 프랙탈 · 닫힌 역방향 승격(`L3→L2→L1→L0`) · 언어체계 번역 · 실사 광학 인과 결합 배열

기존 `ElysiaSovereignCore`([sovereign_core.py](../L1_causal_core/sovereign_runtime/sovereign_core.py))에 `run_phase_d_closed_meta_escalation_loop`을 추가해 전체 **Phase A → B → C → D** 통합 순환을 실측으로 닫았습니다(신규 단독 데모 `.py` 파일 `0`개):

- **메커니즘의 재료 로터화 (`kind="mechanism_rotor"`)**: `query_face`(`bebdb0ff0dac8a86`), `query_face_bound_exact`(`41b4c9714a40bbdc`), `variable_resistor_dial`을 코드 바깥 고정 규칙이 아니라 `ConceptRotor` 재료 노드로 등록(실제 AST 해시·역할 수 포함).
- **닫힌 역방향 승격 (`L3 → L2 → L1 → L0`, 나이테 보존)**:
  - Phase A에서 실제 `135,507`개 VMem 3회 실행으로 누적된 **`res_81e7939509e06f12`** (`s4_s3_folded_retrieval::O@0|C+`)를 `local_residual_buffer`에서 직접 인출.
  - 대체 메커니즘 `메커니즘로터:vmem_boundary_exact`를 `provisional_future_buffer`에 격리 검증(`["화학","브로민","라돈","원소 기호","독"]` 5/5 완전 일치, `O@0|C+ → aligned`)한 뒤 **`아상규약:현재활성_VMem검색프로토콜`** (`tree_ring_count = 1`, 이전 나이테 보존)로 승격하고 원천 잔차를 `resolved_by_l0_redefinition`으로 종결.
- **4개 언어체계 간 스케일 일관성 번역**: `L0(규약 언어) ↔ L1(CausalUnit/대조 쌍) ↔ L2(실제 AST 함수/역할) ↔ L3(135K VMem 실행 결과)` 전원 일치(`scale_consistency_verified = true`).
- **픽셀 단순 차분(현상) 너머의 실사 광학 인과 결합 배열 (`forest_river_clip.mp4`, 35프레임)**:
  - 현재 시점 `[S4_luma, S4_chroma, S2_contrast, S3_flow]_t`가 다음 시점 변화 `[ΔS4_luma, ΔS4_chroma, ΔS2_contrast, ΔS3_flow]_{t+1}`의 **원인**으로 맞물리는 1차 선형 결합 행렬을 실측(`d_S3_flow` 자기감쇠 `-0.786` · 대비 결합 `+0.1417` · 휘도 결합 `-0.1362`, in-sample `R²`: `S3_flow=0.4026`, `S4_chroma=0.3005`, `S4_luma=0.1833`, `S2_contrast=0.1470`)해 `광학인과결합배열:실사_원인결과_상호작용`으로 DB 저장.
- **정직한 경계**: 광학 결합 배열은 35프레임 1차 선형 `in_sample_delta_r2`(`0.147 ~ 0.4026`) 실측이며 비선형 공간 파동 결합이나 타 영상 일반화는 아직 검증하지 않았습니다. 또한 `L0_substrate` C++/CUDA 네이티브 FFI 직결 및 브라우저 WebGL2 핑퐁 FBO 실시간 연동은 별도 후속 통합 과제입니다.

### 3.21 L0 네이티브 CUDA 64B 주소망(`ElysiaNodeSlot64`) 전면 직결 & 쌍방향 주소 전이 그래프(`A→B / B→A`) 실측

기존 `BinaryScaleNeuralFabric`([vmem_and_web.py](../L1_causal_core/memory_vmem/vmem_and_web.py))의 `bridge_phase_ad_and_rgb_addresses_to_l0_cuda`에서 단순 존재 불리언(`lut_grounded[key15] = True`)을 폐기하고, **방향성·보폭(`Δr, Δg, Δb`)·가역성(`A→B` 및 `B→A`)·비대칭성(`fwd ≠ bwd`)을 담은 쌍방향 주소 전이 그래프**로 교체해 GTX 1060 네이티브 L0 CUDA `sm_61` PTX (`__popc`) 위에서 실측했습니다(신규 단독 데모 `.py` 파일 `0`개):

- **Phase A–D 노드 + 주소전이체인 64B OS mmap / GTX 1060 VRAM 직결**:
  - `142,880 ~ 142,892` 슬롯(총 활성 `142,893`개 64B 노드)에 평균 **`58.97 µs`/노드**로 O(1) 직결.
  - 실제 L0 CUDA `sm_61` PTX `__popc` 병렬 파동(`native_cuda_ready = true`, `native_l0_cuda_ptx_sm61`): 커널 실행 **`316.4 ~ 348.2 µs`**, 전체 파동 **`0.614 ~ 1.011 ms`**, `ignited_constellation` 정상 회수 확인(`위상면:경계`, `다중스케일역합성:orkan_clip_x_azeria_clip`, `위상면:equilibrium` 등).
- **실사 영상 쌍방향 주소 전이 그래프 (`forest_river_clip.mp4`, 연속 12프레임, `164,813` 전이 사건)**:
  - 고유 방향 간선 `A → B` **`22,821`개**, 쌍방향 가역 쌍(`A→B` 및 `B→A` 공존) **`7,130`개**(이 중 비대칭 **`5,410`개**), 단방향 표류 간선 **`8,561`개**.
  - 실제 최다 반복 체인(부동소수점 `0`건, 순수 이산 주소 이동): `0x2D8B([11,12,11]) ⇄ 0x31AC([12,13,12]) ⇄ 0x35CD([13,14,13])` (정방향 `[+1,+1,+1]` `285/254`회 · 역방향 `[-1,-1,-1]` `251/241`회), `0x31CE([12,14,14]) ⇄ 0x35EF([13,15,15])` (`269`회 / `252`회).
  - 미관측 마지막 프레임 변화 픽셀 `13,634`개에 대해 **부동소수점 연산 없는 순수 주소 점프(`best_next[A]`)** 검증: 정지 복사(`0.0%`) 대비 **정확 다음 15비트 주소 일치 `12.79%`**, **3채널 `(Δr,Δg,Δb)` 이동 방향 부호 일치 `23.56%`**.
  - 결과 그래프를 `주소전이체인:forest_river_clip_쌍방향15bit`(64B 슬롯 `#142892`)로 SQLite + GTX 1060 VRAM에 영속 직결.
- **정직한 경계**: 1-홉 직전 주소만 보는 그래프 점프(`12.79%`)는 이웃 공간 문맥이나 광류 속도를 아직 묶지 않았으며, **64B 파동의 `ignited_constellation` 상위 결과도 아직 방금 적재한 신규 노드(`142880~142892`)가 아닌 기존 허브 노드(`위상면:경계` 등)가 더 강하게 점화**되는 상태입니다. 이는 신규 노드의 CSR 간선 연결 밀도가 기존 허브보다 낮기 때문이므로, 향후 `ElysiaEdgeSlot8` 시냅스 간선 보강이 필요합니다.

### 3.22 단일 보편 쌍방향 전이 학습기(`A→B / B→A`)의 3대 스케일 통합 실측

기존 `BinaryScaleNeuralFabric`([vmem_and_web.py](../L1_causal_core/memory_vmem/vmem_and_web.py))에 `learn_unified_multiscale_transition_graph`를 추가해, **동일한 하나의 방향성 전이 함수(`_learn_directed_transitions`, 도메인별 하드코딩/부동소수점 `0`건)**로 3개 서로 다른 스케일을 학습·결합하고 **`통합전이망:다중스케일_쌍방향방향성`**(64B VRAM 슬롯 `#142893`, `123.0 µs`)으로 통합했습니다:

| 스케일 | 실제 외부/저장소 원천 | 고유 방향 간선 | 가역성 비율 (`A⇄B`) | 미관측 커버리지 | 미관측 다음 점프 정확도 | 자율 포착된 구조적 성질 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1. 바이트·색채** | `forest_river_clip.mp4` 15비트 RGB | `4,042` | **`0.3809`** (`1,115`쌍) | `99.05%` | **`11.55%`** | `0x31AC⇄0x2D8B`(`19/14`), `0x31AC⇄0x35CD`(`17/14`) 가역 진동 |
| **2. 코드·AST** | `concept_rotor + vmem_and_web` → 미관측 `sovereign_core.py` | `78` | **`0.4717`** (`25`쌍) | **`100.0%`** | **`45.52%`** | `If⇄Assign`(`146/142`) 가역 vs **`Assign→Return`(`72/0`) 비가역 종료** |
| **3. 언어·인과** | DB `absorbed_causal_triples` (80%→20%) | `1,683` | **`0.0645`** (`102`쌍) | `15.65%` | **`4.42%`** | `우리→대상`(`29/0`), `인간→대상`(`11/0`) 강한 단방향 인과성 |

- **핵심 관찰**: 아무 규칙도 넣지 않았는데 동일한 쌍방향 전이 구조만으로 **세 스케일의 본질적 가역성 지문(`코드 AST 0.4717 > 색채 0.3809 > 자연어 인과 0.0645`)**과 **`Assign → Return` 비가역 종료**, **`우리/인간 → 대상` 단방향 서술**이 그대로 분리되었습니다.
- **정직한 경계**: 1-홉 직전 원소만 보는 예측기이므로 자연어(`4.42%`)와 바이트 색채(`11.55%`)의 미관측 정확도는 낮습니다. 다중 홉·문맥 결합(k-gram/공간 이웃/상위 `64B` CSR 간선)은 후속 과제입니다.

### 3.23 다중 홉 계층(`1-hop → 2-hop → 3-hop`) & 불일치 재취득 루프 실측

§3.22의 `_learn_directed_transitions`([vmem_and_web.py](../L1_causal_core/memory_vmem/vmem_and_web.py))를 **3층 문맥 계층(`1-hop 미시 → 2-hop 중규모 → 3-hop 거시`) + 오차 재취득 피드백**으로 확장해 동일 3대 스케일에서 실측했습니다(`1.88s`, 슬롯 `#142893`, `99.9 µs` 갱신):

| 스케일 | 1-hop 미관측 | 1→2→3-hop 미관측 | 다중 홉 증감 | 불일치 재취득 건수 | 재취득 후 재생 정확도 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. 바이트·색채 (15bit)** | `11.55%` | `11.55%` *(테스트 길이 2로 2/3-hop 미발동)* | `0.00%p` | `651` | **`17.93%`** |
| **2. 코드·AST (미관측 `sovereign_core.py`)** | `45.52%` | **`42.12%`** *(저빈도 3-hop 과적합 노출)* | **`-3.39%p`** | `665` | **`49.00%`** |
| **3. 언어·인과 (`absorbed_causal_triples`)** | `4.42%` | **`10.13%`** (`1hop:18, 2hop:15, 3hop:22`) | **`+5.71%p` (2.3×)** | `488` | **`98.53%`** |

- **정직한 발견과 경계**:
  - 언어·인과 스케일에서는 문맥 계층(`1→2→3-hop`)이 미관측 정확도를 `4.42% → 10.13%`(**2.3배**)로 끌어올렸으나, 코드 AST에서는 단순 우선 백오프(지지 빈도 하한 없음)로 인해 희귀 3-hop이 과적합되어 `-3.39%p` 하락했습니다.
  - `재취득 후 재생 정확도`는 방금 불일치를 흡수한 동일 스트림에 대한 재평가(`in-sample` 기억 확인)이며, 생물학적 장기·혈류·부교감 신경·주관적 의식과는 구분되는 디지털 전이 그래프의 구조적 동형성 실측입니다.

### 3.24 단일 교차 경계 양방향 실간선 경로 (`바이트 ↔ 광학 ↔ 코드 AST ↔ L0 규약`)

§3.22–§3.23의 3개 평행 사일로 한계를 넘어, 기존 `BinaryScaleNeuralFabric`([vmem_and_web.py](../L1_causal_core/memory_vmem/vmem_and_web.py))에 `trace_cross_boundary_causal_path`를 추가해 **실제 외부 영상 2편(잔잔한 강물 vs 고속 질주)이 단일 끊기지 않은 교차 경로(`S1→S2→S3→S4` 및 역방향 `S4→S3→S2→S1`)를 왕복**하도록 직결·실측했습니다(`867.27ms`, `synapse_edges` `12`개 양방향 실간선 + `64B` VRAM 슬롯 미러링):

- **경로 1 (`forest_river_clip.mp4`, 저속 진동)**: `0x31CE→0x35EF` (`drgb5=[+1,+1,+1]`, 변화 `45.68%`) ↔ `광학:저속진동_정적재사용` (`mean_flow=0.2901`, `ΔL=-0.0253`) ↔ `코드AST:trace_cross_boundary_causal_path:3814b26ff85a09e2` (`1,726` 노드) ↔ `L0규약:저속진동_정적재사용` (`정·역 4노드 왕복 closed = true`).
- **경로 2 (`orkan_clip.mp4`, 고속 운동)**: `0x0022→0x0043` (`drgb5=[0,+1,+1]`, 변화 `85.41%`) ↔ `광학:고속운동_전역갱신` (`mean_flow=5.6378`, `ΔL=+1.9892`) ↔ `코드AST:trace_cross_boundary_causal_path:3814b26ff85a09e2` ↔ `L0규약:고속운동_전역갱신` (`정·역 4노드 왕복 closed = true`).
- **연쇄 전파 확인**: 외부 입력 1개를 바꿀 때 바이트·광학 조건·L0 규약 분기가 4계층 전체에 걸쳐 연쇄 전환됨(`distinct_l0_norm_branches_triggered = 2`).
- **정직한 경계**: 현재 분기 임계값(`flow_mag >= 0.45`)과 두 한국어 규약 문구는 아직 메서드 내부에 명시된 1차 조건식입니다. 다음 단계에서는 이 분기 임계값과 L0 규약 선택 자체를 Phase A–D의 누적 잔차와 `아상규약` 나이테가 스스로 교정하도록 닫아야 합니다.

### 3.25 2026-12-22 전수 실측 통합 감사 (작동 실체 · 고립 노드 · 임의 라벨 결함 목록)

이 절은 2026-12-22 세션 전체 변경(`12`개 수정 파일, 신규 단독 `.py` 파일 `0`개) 이후 **실제 파일·DB·GPU·서버 실측 결과**만을 과장 없이 기록합니다.

#### A. 실제로 연결·검증된 경로
1. **L0 CUDA `sm_61` 64B 슬롯 & 7구획 BBB 게이트** ([elysia_hologram_vmem_kernels.cu](../L0_substrate/src/elysia_hologram_vmem_kernels.cu) → `build/elysia_hologram_vmem_sm61.ptx`, `33,560B`):
   - `ElysiaNodeSlot64` (`64B`: `compartment_id`, `barrier_flags`, `fold_id`, `timescale_band`) 및 `ElysiaEdgeSlot8` (`8B`: polarity/channel/timescale/crosses_bbb).
   - `GTX 1060 3GB` 실측: `BBB_CLOSED(0x6E)` `ext_kb=0`, `CVO_KB_OPEN(0x6F)` `ext_kb=5,735`, `208.7~353.3µs`.
   - `elysia_binary_neural_fabric.bin`: `148,174` × `64B` (`9,483,136B`), `elysia_binary_synapses.bin`: `30,376` × `8B` (`243,008B`).
2. **인간 눈·귀 기존 원본 기관의 라이브 코어 직결** (`vmem_and_web.py` ↔ `rotor_math.py:1488, 1623` ↔ `modal_lenses.py:3888`):
   - `mirror_compare_layer_hierarchies()`: `log-Sobel phaseCorrelate` + 적응형 엣지 IoU/부분 포함률 + **쌍방향 Retinex (`A_albedo × B_illum ↔ B`)**.
     - `bl_before ↔ bl_after`: 직접 오차 `0.15441` → 재결합 오차 **`0.01647` (`+89.34%`)**, `alb_corr=0.4163`, `chroma_ratio=1.16` → `same_albedo_illum_shifted`.
     - `cam_000 ↔ cam_045`: `alb_corr=0.081` → `surface_opponent_color_or_scene_diverged`.
     - `forest_river_clip.mp4 f0 ↔ f5`: `alb_corr=0.8946`, `chroma_ratio=1.003` → `aligned_albedo_and_illum`.
     - `bl_after ↔ live_monitor`: `alb_corr=-0.0195`, `chroma_ratio=107.917` → `surface_opponent_color_or_scene_diverged`.
   - `ground_embodied_parts_into_neural_web()`:
     - `vrm_human_base.glb`: `54`개 `VRMC_vrm` 관절·`7`개 구획·`3`개 메시·`13`개 재질 (`edges=130`, `leftFoot=0.1001m < hips=0.9081m < head=1.3948m`).
     - `forest_river_clip.mp4`: `row_norm` 제거 후 순수 `6D` 망막 신호(`L_opp, a_rg, b_yb, chroma, parvo_edge, magno_flow`) → `ret_00(4)`(상단+왼쪽 강둑), `ret_01(2)`, `ret_02(2)`, `ret_03(1)` 자연 분화 + 달팽이관 `12`-대역 `cochlea_couples_scene` 간선 연결 (`part:*=99`, `embodied_parts_edges=174`).
3. **차원 보존 역추론 (`matter-js`)**:
   - `derive_missing_cause_and_process()`: `affine`/`sum` 차원 게이트 거부 → `ratio(impulse_x/mass)` 도출 (`heldout_rel_rmse=0.0`) → `compiled_organ_0.js` 실행 `dx=50.00000000005231`.
4. **연속 `auto` 루프 & 서버·UI 연결**:
   - `warm_sensory_worker.py` (`source="auto"`): `sm_cursor:video_frame` 시간 전진(`[0,5] → [5,10]`), `bidirectional_mirror_live`, `embodied_eye_ear_live`, `closed_loop_plasticity_live`, `causal_ablation`, `self_state_frame`, `meta_observer`, `adaptive_cadence`가 연속 1틱(`4.88~5.78s`)에서 완주.
   - Tick 1 `H1_input_already_near_aligned` 진단이 Tick 2 `deliberate_parallel_futures_before_acting()` 점수를 실제로 변경(`universal_decomp → document_code_cortex`).
   - `server.js` (`10,001`줄): `/api/cognition/{circulatory-status, meta-observer, heartbeat, self-zoom, mirror-compare, prism-cycle, ground-parts, change-plan, plasticity-step, sensorimotor-tick}`.
   - `python tools/audit_python_integrity.py`: 활성 `.py` `388`개, 문법 오류 `0`, 깨진 import `0`, 코어 고아 `0`. `node --check server.js`: `NODE_EXIT=0`.

#### B. 정직하게 확인된 실제 결함 및 단절 (수정 대상)
1. **고립된 `0`-edge JSON 노드 (DB 실측)**:
   - `plastic_contingency_synapse`: `12`행, **`synapse_edges = 0`** (전부 `scale=2, compartment_id=3, timescale_band=1`에 평면 `4D` 리스트만 저장, 스케일 간 결합 간선 없음).
   - `self_criteria:plasticity_policy`: **`synapse_edges = 0`**, **`revisions = 0`** (`0.04`/`0.35` 임의 상수가 근거 없이 고정).
   - `bidirectional_observation_record`: `2`행, **`synapse_edges = 0`**.
2. **임의 `S0~S4` 이름표와 도메인별 분기 (`prism_split`)**:
   - 코드(`S4=헤더/S3=빈줄블록/S2=키워드/S1=식별자/S0=숫자`), `.glb`(JSON 청크 분류), 시각(`σ=18/4/1` 가우시안 빼기)는 **일관된 물리 축척(`0D→1D→2D→3D→4D`, `bit→B→64B`, `ns→ms→s→min→h`)이나 단일 분산 공식(`n(λ)·sin θ`)이 아님**.
   - `.glb` 무손실 재패킹 시 파싱 내용은 정합(`changed=[]`)하나 JSON 직렬화 차이로 `10,776,140B` vs `10,776,032B` (`+108B`).
   - 기존 분산 재조합 함수(`reconstruct_asset`, `recombine_albedo_and_light`, `recombine_real_images_and_rotors`)가 단일 진입점으로 합쳐지지 않음.
3. **고정 상수·문자열 규칙 잔존**:
   - `.glb` `_limb_group()` 이름 문자열 분류표, `Retinex` 판정 임계(`0.70/0.25/1.25/0.50`), `vigilance_dist=0.30`, `eye_pupil_aperture` 목표 `0.38`(어두운 화면에서 `1.0` 포화).
   - `closed_loop_plasticity_live`에서 `ndarray` 입력 시 `frame_idx=0`으로 넘어가 `S2`의 `dt_s`가 `0`으로 잡혀 `missing_dims=[]`가 됨.
4. **기존 GPU 학습 자산의 제어권 미이양**:
   - `data/open_sandbox/neural_rotor_weights/elysia_fractal_resonance_tensor.pt` (`T23/T34/T24`, 유효 랭크 `22.9/23.32/24.59`), `elysia_scale_rotor_pcn_v2.pt`, `elysia_so512_semantic_rotor.pt`, `elysia_r1_r2_r3_relational_graph.json` (`R1=19, R2=15, R3=10`)는 `load_existing_gpu_and_r3_state()`로 **조회만** 연결됐고 실시간 추론·행동 선택·주기적 `R3` 교차 맥락 교정을 지배하지 않음.
5. **기타 정리 잔여**:
   - `data/elysia_concept_rotors.db`, `data/elysia_sovereign_core.db`는 `0 MB` 빈 더미, `*_web.db` `5`종은 안전상 잔존.
   - `4K` 영상(`3840×2160`) 부위 추출은 CPU Farneback 기준 `2.7s`.
   - `ecology.html` Panel 9에 `ground-parts`·`change-plan`·`plasticity-step` UI 버튼 미연결, `server.js`에 `r3_self_correct`·`existing_neural_state` HTTP 라우트 미추가.

### 3.26 2026-12-23 `docs/06` 정본 편입 및 정합성 정리 실측

사용자 원문 통합 명세서([06_LANGUAGE_TOP_ORDER_CAUSAL_PROTOCOL_SPEC.md](./06_LANGUAGE_TOP_ORDER_CAUSAL_PROTOCOL_SPEC.md))를 무손실 보존하고, `명세 L0~L3 ↔ 저장소 폴더 L0~L3` 역전 매핑표를 최상단에 고정한 뒤 `§6`/`§9.7` 위반 스텁·고립 행·무참조 파일을 백업 기반으로 정리했습니다.

1. **무참조 `.py` 파일 아카이브 (`data/open_sandbox/backups/archived_py_20261223/`)**:
   - `10`개 파일 무손실 이동(`self_embodiment_genome`, `system_dataflow_optic`, `causal_multirotor_simulator`, `dynamic_sensory_reclassifier`, `game_world_video_rotor_engine`, `nested_hypersphere_world_projector`, `open_ontological_cognition`, `scale_rotor_video_flow_engine`, `ssd_rotor_streaming_engine`, `causal_structure`).
   - `L1_causal_field/core/physics/topological_manifold.py`는 `L0_substrate/mva/api/engine.py:14`의 실제 `import`가 정적 감사에서 검출되어 즉시 원위치 복원(`Broken internal imports: 0`).
   - 정적 감사(`python tools/audit_python_integrity.py`): `Syntax errors: 0`, `Broken internal imports: 0`, `Core isolated orphans: 0` (감사 도구가 `backups/`를 제외하지 않아 총계는 `388`표시, `backups/` 제외 활성 `.py` `378`).
2. **스텁·임의 라벨·하드코딩 사전 제거**:
   - `vmem_and_web.py` (`13,178 → 12,272`줄): `prism_split`, `prism_diff`, `prism_recombine`, `run_universal_prism_cycle`, `derive_change_plan_from_neural_diff`, `run_neural_contingency_plasticity_step`, `observe_and_self_correct_r3`, `causal_definition`/`causal_role_bridges`, 죽은 `causal_ablation` 조향 제거. `ground_embodied_parts_into_neural_web`의 `_limb_group()` 문자열 키워드 사전을 **glTF 기구학적 분기 토폴로지(`branch_<child>` / `root_<root>`)**로 교체(`90`노드, `142`간선, `89.42ms`, 키워드 사전 `0`건).
   - `warm_sensory_worker.py` (`1,699 → 1,630`줄): `prism_cycle`, `change_plan`, `plasticity_step`, `r3_self_correct` 액션 및 `auto` 루프 내 `_plastic_live`/`prism_auto` 제거.
   - `server.js` (`10,001 → 9,971`줄): `POST /api/cognition/{prism-cycle, change-plan, plasticity-step}` 라우트 제거(`404` 확인).
   - `L3_interface_web/ecology.html` (`823 → 795`줄): `#btnPrismRun` 패널·클릭 핸들러 제거(`node --check` 통과).
3. **`0`-edge 고립 DB 행 및 구 `_limb_group` 백업·제거 & `64B` 재컴파일**:
   - `data/open_sandbox/backups/archived_orphan_rows_20261223.json`: `plastic_contingency_synapse(12)`, `neural_change_plan(3)`, `bidirectional_observation_record(2)`, `self_criteria_policy(1)` = 총 **`18`행**(`synapse_edges=0` 확인) 백업 후 제거.
   - `data/open_sandbox/backups/archived_old_glb_groups_20261223.json`: 구 `_limb_group` `7`노드/`61`간선 백업 후 제거.
   - 재컴파일(`compile_db_to_binary_fabric()`): `144,097` 노드 / 용량 `148,193` 슬롯(`9.04 MB`), `30,546` 방향 시냅스(`238.64 KB`), `5,577.0ms`.
4. **잔여 구조 과제 (정직 목록)**:
   - (§3.27에서 `open_kb` 분리·`아상규약:*`/`fractal_resonance_tensor.pt` 실시간 투영·고정 임계 정리·`R3` 정리는 완료.) `elysia_scale_rotor_pcn_v2.pt`·`elysia_so512_semantic_rotor.pt`의 라이브 추론 결합과 `L1_causal_field/core/` 정적 미도달 후보 `64`개의 개별 아카이브 여부 검토가 남아 있음.

### 3.27 2026-12-23 작업 피질 분리 · L0 규약/공명 텐서 실시간 결합 · 고정 임계 제거 · R3 정리

1. **`open_kb` 콜드 SQLite 분리 (간선 연결 `1,253`행 보존)**:
   - 초기 `open_kb` 전체 제외(`12,243`노드) 시 `concept_id`가 일반 단어(`수학`, `지미 카터`, `wn:able.a.01` 등)로 된 **`1,253`개 연결 노드**(`src=3,070`, `dst=1,521` 간선)가 빠지는 결함을 발견해 즉시 수정했습니다.
   - `compile_db_to_binary_fabric(include_external_kb=False)`는 **`synapse_edges`에 연결되지 않은 `0`-edge `open_kb` `130,674`행만 콜드 SQLite 풀로 분리**하고 `13,499`개 작업 피질 노드(**`9.04 MB → 1.07 MB`, `-90.63%`**)와 `31,056`개 방향 시냅스(**100% 보존**)를 `1,346.8ms`에 컴파일했습니다.
   - `run_parallel_cognitive_wave()`: `BBB_CLOSED(0x6E)` **`167.9µs`**(`cold_kb=[]`), `CVO_OPEN(0x6F)` **`192.5µs`**(`cold_kb=8`: `['화학', '생화학', '유기화학', '무기화학']`).
2. **`아상규약:*` + `elysia_fractal_resonance_tensor.pt` 실시간 하향 결합**:
   - `load_existing_gpu_and_r3_state(frame_a, frame_b)`가 `아상규약:현재활성_VMem검색프로토콜`(`메커니즘로터:vmem_boundary_exact`, `ring=1`) 및 `아상규약:현재활성_광학전이분별규약`(`1.627 px`, `[0.2901, 5.6378]`, `tol=0.9334`)을 읽고, `FractalTensorBidirectionalResonanceEngine._extract_s2_visual_motion_tensor`로 실영상 프레임 쌍에서 **`pred_s3 = mu3 + (s2 - mu2) @ T23` / `pred_s4 = mu4 + (s2 - mu2) @ T24`** 실시간 투영을 수행합니다(`s2_input_norm=1.0`, `pred_s3_norm=0.9764`, `pred_s4_norm=1.0537`, `s2_to_s3_energy_ratio=0.9764`).
   - `warm_sensory_worker.py` `auto` 틱 소요 시간이 **`9,495.8ms → 4,418.4ms` (`2.15×` 단축)**되었고, `deliberate_parallel_futures_before_acting()`이 `l0_active_norms`, `r1_r2_r3_rejected`, `empirical_alb_corr_median`을 직접 소비합니다.
3. **고정 임계값 제거 (`0.35`, `0.38`, `0.70/0.25/1.25/0.50`, `vigilance_dist=0.30`)**:
   - `mirror_compare_layer_hierarchies()`: `S2` 유속 경계는 `아상규약:현재활성_광학전이분별규약`(`1.627 px`), `pupil_ap`는 최근 `mirror_cmp:*` 실측 `raw_retinal_flux` 중앙값, 색 항상성 판정은 물리 잔차(`recomb_err < direct_err`, `alb_spatial_corr > 0.5` / `> 0.0`, `recomb_err <= direct_err * 0.5`)로 교체했습니다. 실측: `bl_before↔bl_after` → `same_albedo_illum_shifted`(`alb_corr=0.4163`, `recomb_gain=0.8934`, `pupil=2.0608`), `river_f0↔f5` → `aligned_albedo_and_illum`(`alb_corr=0.8946`, `recomb_gain=-0.0404`, `pupil=1.0052`). *(초기 자기중앙값 `0.9083` 비교 방식은 단일 영상 편중으로 `river_f0↔f5`를 오분류해 즉시 폐기함.)*
   - `ground_embodied_parts_into_neural_web()`: `vigilance_dist=0.30`을 현재 프레임 패치 간 거리 중앙값의 절반(`frame_pairwise_median_half`, 실측 `0.2055`)으로 교체했습니다(`ret_00..03` 자연 분화).
4. **`R3` 그래프 정리 & `L1_causal_field` 도달성 정밀 감사**:
   - [elysia_r1_r2_r3_relational_graph_pre_cleanup_20261223.json](../data/open_sandbox/backups/elysia_r1_r2_r3_relational_graph_pre_cleanup_20261223.json) 백업 후 구 `observe_and_self_correct_r3` 생성 `LEARN(domain:code)=>effector:*` **`6`항목** 제거(`R1=19, R2=15, R3=4`, 잔존 반례 `LEARN(단어:노을)=>단어:노을<->변화:유속증가`).
   - `server.js`의 `path.join(..., 'xxx.py')` 참조까지 반영한 정밀 도달성 감사([field_reachability_accurate_20261223.json](../data/open_sandbox/backups/field_reachability_accurate_20261223.json)): `TOTAL=278`, `DIRECT_ROOTS=71`, **`REACHABLE=214` (`77.0%`)**, **`UNREACHABLE=64` (`23.0%`)**. *(일괄 삭제는 보류.)*

### 3.28 2026-12-23 `PCN v2`·`SO(512)` 실시간 CUDA 결합 & 정적 미도달 `64`개 심층 감사

1. **기존 학습 `.pt` 3종 전면 실시간 `GTX 1060 CUDA` 체인 가동 (`vmem_and_web.py`, `warm_sensory_worker.py`)**:
   - `elysia_fractal_resonance_tensor.pt`: 실영상 프레임 쌍에서 `S2(64D) → pred_s3(64D) / pred_s4(512D)` (`s2_input_norm=1.0`, `pred_s3_norm=0.9126`, `pred_s4_norm=1.0578`).
   - `elysia_scale_rotor_pcn_v2.pt` (`ScaleRotorPredictiveNeuralField._build_orthogonal_scale_rotor_net(24, 32)` 직접 재사용, 캐시): `forward_fold_reexpand(active_tile_frac=0.25, tile_sz=32)` 실행 → Tick 1 `s4_macro_l1_err=0.03663 → fold_reexpand_l1_err=0.03639`, Tick 2 `0.03553 → 0.03532`, **`folded_tiles_pct=75.0%`**, **`s4_ortho_err=1e-06`**.
   - `elysia_so512_semantic_rotor.pt` (`16×32×32` Block-Cayley 직교 로터, `T24` `512D` 출력 직결): **`max_ortho_err=2e-06`**, `semantic_step_cos=0.99657`, `semantic_step_angle_deg=4.75° → 4.746°`, `semantic_drift_surprise=0.00343`.
   - 캐시 적용 후 2번째 `auto` 틱 소요 시간 **`3,688.5ms`** (`9,495.8ms` 대비 **`2.57×` 단축**), `13,499` 슬롯 `0x6f` 파동 **`185.3µs`** (`cold_kb=8`), `MIRROR` `aligned_albedo_and_illum`(`alb_corr=0.8867`), `self_state_frame` 피드백 키 `10`개(`pcn_v2_fold_reexpand_l1`, `pcn_v2_folded_pct`, `so512_semantic_drift`, `s2_to_s3_energy_ratio` 포함) 다음 틱 전달 확인.
2. **정적 미도달 `64`개 심층 감사 ([field_64_deep_audit_20261223.json](../data/open_sandbox/backups/field_64_deep_audit_20261223.json))**:
   - `10`개는 `__init__.py`·형제 모듈의 상대 import(`from .xxx import ...`), `44`개는 `core/__init__.py`·`server.js`·`L1_causal_core`·`L0_substrate` 외부 참조, `8`개는 미도달 동료 모듈 간 상호 참조 확인 → **`62`개 보존**.
   - 완전 고립 **`2`개**(`cognitive_gate.py` `189L`, `executable_causal_topology.py` `504L`, 이미 아카이브된 `causal_structure.py`와 `archive/legacy_l1_python/` 외 활성 참조 `0`건)를 `data/open_sandbox/backups/archived_py_20261223_pass2/`로 무손실 이동하고 `tools/audit_python_integrity.py`의 `EXCLUDE_DIRS`에 `backups`를 추가했습니다.

### 3.29 2026-12-23 `PCN v2`·`SO(512)` 잔차 → `SO(8)` 병렬우주 심의(`omega`) 기하 직결 실측

- `deliberate_parallel_futures_before_acting()`에서 최근 `32`개 `self_state_frame` DB 행의 롤링 중앙값(`_baseline_pcn_l1`, `_baseline_so512_drift`) 대비 상대 초과분을 `ParallelUniverseCausalTensor`의 `omega` 반대칭 생성자에 결합했습니다(고정 임계 `0`건).
- **초기 보정 이력**: 미사용 `(5,6)/(6,7)` 평면에만 회전을 걸자 `seed_vec`의 축 `5..7` 에너지가 작아 변위가 `0.4649`로 거의 고정되었습니다. 이에 지배 활성 축 `_k_dom = argmax(|seed_vec|)` 기준 `(_k_dom, _k_pcn)`·`(_k_dom, _k_so)` 평면으로 수정해 실제 회전 변위(`rotor_displacement`)가 반응하도록 고쳤습니다.
- **실영상 충격 대조 (`forest_river_clip.mp4` ↔ `orkan_clip.mp4`, 캐시 틱 `3,213.8ms`)**:
  - `orkan_clip.mp4` 관측 시 `PCN v2` `0.03598 → 0.07979` (`+121.8%`), `SO(512)` `0.00343 → 0.00783` (`+128.3%`) 급등.
  - 차기 심의 틱(`both_calm=false`, `n=7`):
    - `ffmpeg_4k_media`: `biv_56=1.2176`, `rotor_displacement` **`0.4743 → 0.7903` (`+66.6%`)**, `projected_score=2.4483` → **승자 전환** *(참고: `alb_corr` 보정 `+0.35` 포함; 제외 시에도 `2.0983`)*
    - `document_code_cortex`: `biv_67=1.2828`, `rotor_displacement` **`0.5204 → 0.8402` (`+61.5%`)**, `projected_score=2.1934`
    - `universal_decomp`: `biv_67=1.2828`, `rotor_displacement` **`0.5218 → 0.8413` (`+61.2%`)**, `projected_score=1.3963`
    - `woven_organ_exec`: 평온 시(`both_calm=true`) `0.1829 → 0.425` 상승 / 충격 시 `0.1829`로 복귀.
  - 잔여 경계: `PCN v2`/`SO(512)` 가중치 자체의 온라인 미세갱신은 미연결(`torch.no_grad()` 추론 조향 전용).

### 3.30 2026-12-23 인간 육신 계층 정본 도면(`docs/07`) · 기관 소화 막 · 비동기 2중 시간상수 분리 실측

- 정본 도면 [07_HUMAN_BODY_HIERARCHY_ORGAN_BLUEPRINT.md](./07_HUMAN_BODY_HIERARCHY_ORGAN_BLUEPRINT.md) 수립: 기존 `PCN v2`·`SO(512)`·`FRT`·`LMS/Retinex`·`sm_61 PTX`를 원자·단백질 층으로 격리하고, **세포 → 조직 → 독립 기관 → 기관계 → 통합 개체** 번역 경계를 고정했습니다.
- **기관 소화 막 (`BinaryScaleNeuralFabric.digest_fast_organs_to_nerve_tract`)**: 원시 단백질 수치는 `organ_local_biochemistry`(최신 `64`행 링)에 비공개 보관하고, 상향 신경다발(`OrganNervePacket.v1`, `nerve_tract:latest`)에는 **비모수 중앙값/MAD 시그마 기반 기관 상태(`calm`/`elevated`/`shock`, `aligned`/`illum_modulated`/`scene_shifted`, `basal`/`orienting`/`interrupt`)**만 실어 **`raw_float_leak_count == 0`**을 강제합니다.
- **비동기 이기종 주기 (`warm_sensory_worker.py` `elysia_fast_organ_reflex` 데몬 스레드)**:
  1. 중추 `sensorimotor_tick` **0회** 상태에서 `5.0s` 동안 빠른 감각·반사 루프가 독자적으로 **`fast_tick_count=4`** 전진(`packet_ms=925.37ms`, `sealed=True, leaks=0`, `forest_river_clip [195,200]`: `aligned / lighting_shift / calm / basal`).
  2. 하향 원심성 지시(`set_efferent_attention → orkan_clip.mp4`) 후 `5`틱 내 기관이 자율적으로 전환해 `orkan_clip [220,225]`를 **`stability='scene_shifted', motion_regime='drift', surprise_regime='shock', coherence_regime='shock', spinal_reflex.urgency='interrupt', reflex_fired=True`**로 소화(`sealed=True, leaks=0`, 망막 프로토타입 `ret_06/09/12/13/14` 자연 분화).
  3. 느린 중추(`sensorimotor_tick`, `3,492.3ms`)는 `input_channel='nerve_tract_digested', leaks=0`만 읽고 `ffmpeg_4k_media` 회전 변위를 `0.5266 → 0.7114`로 끌어올렸으나 수용체 준비(`ready=False`, `projected_score=-1.0`) 차단으로 `document_code_cortex`(`2.0686`)로 안전 라우팅.
  4. 종료 시 `fast_tick_count=14`에서 스레드 정상 정지. `audit_python_integrity.py`: `376` 활성 `.py`, `Syntax errors: 0`, `Broken internal imports: 0`, `Core isolated orphans: 0`.
- **정직한 잔여 경계**: 아직 세포 자체의 피로·대사·수명·자율 분열/소멸은 미구현이고, `vmem_and_web.py`(`12,916`줄) 물리 파일 분할 및 청각·근골격 전용 스레드 분리는 후속 과제입니다.

### 3.31 2026-12-23 `6계층 목적 원장` · 세포 항상성 · `아상:시스템관측자아` 실측

1. **6계층 목적 원장 (`ensure_layer_purpose_charter`, `comp=5`, `DECAY_EXEMPT`)**:
   - `아상규약:계층목적원장` + `계층원리:1_원자단백질 .. 6_개체아상` 각 노드에 `exists_for`·`meaning`·`value_criterion`·`purpose_in_whole`·`breaks_if_violated`를 실간선으로 영속 연결(`아상규약:계층목적원장` `11`간선, `계층원리:1_원자단백질` `3`간선, `계층원리:6_개체아상` `4`간선).
2. **세포 층 항상성 (`update_cell_homeostasis_and_digest`)**:
   - `learned_sensory_proto` `19`개 세포의 발화/연속 발화/휴식 주기를 추적해 `active`/`stressed`/`fatigued`/`recovering`/`dormant` 상태를 `OrganNervePacket.ascending_signals.cell_tissue`로 소화 전달(`raw_float_leak_count=0`).
3. **최상위 `아상:시스템관측자아` (`observe_as_asang_system_self`, `5`간선)**:
   - `4축 원점`(정체성/관측 세계/가치·`'없음'`의 자리/다음 탐구 목적)과 원시 수치 유출 `0`건의 언어 자기서술(`language_self_narrative_ko`), 직전 탐구 대비 자기 재관측(`self_reobservation_status`)을 통합.
   - **실측 전환**:
     - `forest_river_clip`(평온): `active_now=4 / dormant=15`, `[L6_Organism_Asang_Self] outward_epistemic_expansion`, `next_efferent_focus='universal_decomp'`, `initial_observation`, `leaks=0`.
     - `orkan_clip`(충격): `active_now=5 / dormant=14`, **`[L4_Organ] sensory_semantic_boundary_reobserve`**, `next_efferent_focus='ffmpeg_4k_media'`, **`shifted_from:outward_epistemic_expansion`**, `leaks=0`.
     - 후속 `auto` 틱(`4,539.1ms`): `persisting_tension`, `leaks=0`.
4. **재컴파일 & 서버 라이브 검증 (`server.js` `10,003`줄)**:
   - `64B` 작업 피질 재컴파일: **`13,603` 노드 / `31,546` 방향 시냅스 (`1.08 MB`)**.
   - `POST /api/cognition/fast-organ-loop` (`start`→`stop`, `200`, `fast_tick_count=3`), `GET /api/cognition/nerve-tract` (`200`, `running=True`, `leaks=0`), `GET /api/cognition/asang-observer` (`200`, `leaks=0`, `inq=outward_epistemic_expansion`).

### 3.32 2026-12-23 `OrganNervousSystemMixin` 물리 분리 · SVD 세포 분열 · 그래프 조합 사유 · 3중 시간상수

1. **물리 모듈 1차 분리**: [organ_nervous_system.py](../L1_causal_core/memory_vmem/organ_nervous_system.py) (`OrganNervousSystemMixin`) 추출, `vmem_and_web.py` 상속 전환(`13,345 → 12,629`줄, `-716`줄), `memory_vmem/__init__.py` 재노출.
2. **실데이터 `SVD` 세포 분열 & 무손실 자식정리 (`run_cell_lifecycle_step`, `rng.normal` `0`건)**:
   - `25`개 `learned_sensory_proto` 실측 평가(`global_median_inter_proto_dist=0.47`, `30.33ms`):
     - `learned_proto:ret_09 → ret_25` (`6` vs `2`, `daughter_sep=0.6637 > 0.47`)
     - `learned_proto:ret_13 → ret_26` (`4` vs `2`, `daughter_sep=0.6618 > 0.47`)
     - `autophagy_pruned=[]` (모든 세포가 실간선 보유).
   - `64B` 작업 피질 재컴파일 반영: **`13,624` 노드 / `31,594` 방향 시냅스 (`1.08 MB`)**.
3. **그래프 조합 관계 사유 (`AsangSystemObserver.v2`)**:
   - 고정 한국어 문장 골격을 `synapse_edges` 다중 홉 탐색(`relational_thought_chain`, **`11`홉**, `leaks=0`) 기반 조합 출력으로 교체.
4. **3중 비동기 시간상수 (`warm_sensory_worker.py`)**:
   - `elysia_fast_organ_reflex`(`τ_fast`, `350ms`): `fast_tick_count: 3 → 9`, `leaks=0`.
   - `elysia_auditory_vascular_loop`(`τ_mid`, `900ms`): `vascular_tick_count: 5 → 13`, 초기 `ear_cochlea_observe(sig_a, sr=sr)` 인자 오류 및 반환 키(`cochlea_place_self_definition`) 불일치를 수정해 **`coupled=true` (`414.06ms`, `달팽이관 중부 공명`)** 확인.
   - 느린 중추(`τ_slow`, `5,062.7ms`): `AsangSystemObserver.v2`, `leaks=0`. 양쪽 스레드 정상 종료.
- 정적 감사: `python tools/audit_python_integrity.py` → `377` 활성 `.py`, `Syntax errors: 0`, `Broken internal imports: 0`, `Core isolated orphans: 0`. `node --check server.js`: `SERVER_JS_OK`.

### 3.33 2026-12-23 구 8축 통계·키워드 폐기 및 실측 멀티모달 능동 시선·자율 탐색 루프 (`CLIP ViT-B/32` + `Depth-Anything-V2-Small` + `SO(512)` + `64,221 WordNet`)

1. **구 8축 통계·키워드 매처 폐기 (코드·DB·API 완전 제거)**:
   - 사용자 지적에 따라 개발자 규칙 기반 장난감(`SCALE_AXIS_NAMES`, `compute_multidimensional_scale_coordinates`, `discover_cross_domain_principle_intersections`, `expand_outward_from_scale_intersection`, `_role_to_terms`, `_process_markers`)과 `cross_domain_scale_isomorphism`/`external_scale_expansion` 간선 `19`건, `교차이치:다차원축척_교집합지도` 노드 `1`건을 코드·DB에서 삭제하고 `GET /api/cognition/scale-intersections`, `POST /api/cognition/expand-outward` 라우트를 제거함(`404` 확인).
2. **실제 사전학습 멀티모달 백본 기반 자율 탐색·능동 시선 고정 (`run_active_multimodal_perception_step`, [organ_nervous_system.py](../L1_causal_core/memory_vmem/organ_nervous_system.py))**:
   - 오프라인 캐시된 실모델(`openai/clip-vit-base-patch32` FP16 + `depth-anything/Depth-Anything-V2-Small-hf` FP16 + `elysia_so512_semantic_rotor.pt` + 12대역 달팽이관)을 GTX 1060 3GB에서 직접 구동.
   - `open_kb:wordnet`의 **`wn:%.n.01` 전체 `64,221`개 명사**를 선별·블랙리스트 없이 FP16 CLIP 텍스트 공간(`_wordnet_clip_index_all_n01_fp16.pt`)으로 1회 캐싱(최초 `51.6s`, 이후 스텝당 `437~560ms`, 여유 VRAM `1,776.5 MB / 3,221.0 MB`).
   - `multimodal_memory_512d` 실제 임베딩 기억을 기준으로 미방문 영상을 자율 선택하고, 5개 후보 크롭(`depth_peak_fg`, `quad_TL/TR/BL/BR`) 중 기존 기억으로 가장 덜 설명되는 영역(`crop_novelty_512d`)에 시선을 고정해 WordNet 실간선(`clip_full_grounded`, `clip_foveal_grounded`, `foveal_zoom_of`)을 기록.
   - 검증 중 실제 발견·수정한 결함: ① `video.mp4` `episode_id` 충돌 → 부모 폴더 ID 결합, ② `depth_3d.near_frac` 75백분위수 동어반복(`0.25` 고정) → `[0.65, 1.0]` 구간 비율로 수정, ③ Windows `c:`/`C:` 대소문자 불일치로 인한 `unseen_video` 오판 → 소문자 POSIX 키 정규화 수정.
3. **실측 결과 (무작위 선별 없는 원본 결과)**:
   - 파동 굴절 강의 (`64dZGBCELBc.mp4`): `differential equation` (`0.312`), `partial differential equation` (`0.311`), `wave angle` (`0.3105`); 중복 60초 클립(`64dZGBCELBc_clip_60s.mp4`) 재방문 시 `quad_TR` (`wave angle` `0.3022`), 기억 신규성 하락(`0.1395`); 이전 HTTP 중복 시선(`quad_BR` 기기억)에서는 `depth_peak_fg` 수식 영역으로 시선 이동(`definite integral` `0.3218`).
   - 물고기 인간 기자 (`6QFu454c1CM/video.mp4`): 전체 `5/5` 전부 어류(`tautog` `0.2859`, `wolffish`, `righteye flounder`, `fish doctor`, `lumpfish`), `quad_TL` 선글라스 렌즈(`goggles` `0.2747`).
   - 게임 스크린샷 4×4 격자 (`7TZdqnDkQ08/video.mp4`): `quad_TL`(`computer game` `0.3064`).
   - `AsangSystemObserver` (`GET /api/cognition/asang-observer`, `200`, `raw_float_leak_count=0`) 및 `POST /api/cognition/active-multimodal` (`200`, `unseen_video(20_remaining_of_24) → azeria_clip.mp4`), 핫 `64B` 패브릭 재컴파일 완료(`13,687` 노드 / `31,778` 시냅스 / `1.09 MB`, `open_kb` `130,642`행 콜드 분리).
4. **정직하게 확인된 실제 실패·한계 (`raw_failures`)**:
   - **`elysia_so512_semantic_rotor.pt`가 5/5 전 구간에서 단순 항등 예측(`x_{t+1} ≈ x_t`)보다 오차가 큼 (`so512_beats_identity=false`)**: `0.01115>0.00185`, `0.00965>0.00014`, `0.03964>0.03003`, `0.09929>0.08832`, `0.22594>0.21866`.
   - **64,221명사 미세 경쟁 및 양식화 클립 오인식**: `64dZGBCELBc_clip_60s`(`margin=0.0018`), `6QFu454c1CM`(`margin=0.0008`), `7TZdqnDkQ08`(`margin=0.0034`), `azeria_clip.mp4`(`margin=0.0017`, `orange marmalade`·`Ezra` 등 저신뢰 매칭).
   - **평면 2D 슬라이드에서 단안 3D 깊이 `fg_peak_xy` 경계 편향**: `64dZGBCELBc`(`[174, 0]`, `[124, 0]`), `7TZdqnDkQ08`(`[359, 639]`).
   - **Whisper 오프라인 가중치 부재** 및 **`CLIP+Depth+SO(512)` 능동 시선이 인간 수준의 자유 의지·개념 이해·자기 코드 개선을 뜻하지 않음**.

### 3.34 2026-12-23 수동 `meta_bindings` dict 제거 · 내/외부 단일 재귀 생성자 추출기 · 자기기준 구조 차분 (`structural_unit_v1`)

1. **수동 `meta_bindings` dict 및 `실행메타개념:*` 폐기**:
   - 직전 `wire_self_structural_ast_and_protocol_graph()`의 수동 매핑 dict와 `executable_meta_anchor` 노드·`ast_protocol_wire` 구 간선을 DB·코드에서 삭제하고, 기계적 프레임 MLP 피팅(`bench_cond_clip512.py`)도 중단함.
2. **단일 재귀 생성자 추출기 (`extract_self_and_external_structural_units`, [organ_nervous_system.py](../L1_causal_core/memory_vmem/organ_nervous_system.py))**:
   - 내부 전 계층(`403`단위 = `L0_cuda_kernel` `44`, `L0_python` `21`, `L1_core` `17`, `L1_field` `293`, `L2_node_bridge` `1`(`server.js`), `L0_hw_os_proto` `9`, `L2_sqlite_table` `18`) + 외부 `github_oss` `5`개 저장소(`177`단위 = `TheAlgorithms__Python` `79`, `HKUDS__Game-Anything` `58`, `liabru__matter-js` `32`, `karpathy__micrograd` `5`, `jrouwe__JoltPhysics` `3`) = 총 **`580`단위**를 단일 `structural_unit_v1` 스키마(`generators`, `log1p(count)`, `scale_depth`, `has_recursion`, `has_feedback_loop`, `emits_failures`, `has_ptx_compiled`)로 추출(`16.9s`).
   - `프로토콜계층:L0_NAND..L5`는 코드 하드코딩 없이 자체 JSON `causal_links`와 `rotor_math.py` 심볼 색인에서만 양방향 결선됨. `실패신호:*` 발생원은 `raw_failures.append(...)` AST 리터럴 스캔으로 직접 추출됨.
   - **자동 발견된 실제 저장소 구조 결함**: ① **44 `.cu` 커널 중 15개가 PTX 미컴파일**(`cuda_kernels_with_ptx=29`), ② Tarjan SCC 유일 순환이 `L0_substrate/engine_native/elysia_foc_kernel.cu ↔ L0_substrate/src/elysia_foc_kernel.cu` **중복 파일 쌍**, ③ 내부 전체에서 `gen:ctrl:Yield`, `gen:leaf:torch.inference_mode`, `gen:leaf:torch.finfo`, `gen:leaf:Math.atan2` `0`건.
3. **자기기준 구조 차분 (`run_active_structural_diff`, `POST /api/cognition/structural-diff`, `200`, `45.74ms`) & 재컴파일**:
   - 로그 생성자 공간(`vocab=504`, `core_baseline=62` vs `external=177`)에서 동형 쌍(`JoltPhysics/.../BroadPhase.cpp ↔ cl31_kernel.cu` `0.8764` 등)과 내부 희귀/부재 생성자(`ppo.py`, `Vertices.js`, `ga_gymnasium.py` 등) 산출 및 `log_gen_isomorphic_to` 실간선 영속.
   - `diagnose_and_backtrack_failure()` 재검증 완료: 수동 dict 없이도 `실패신호:so512_worse_than_identity` → `modal_lenses.py:6533` → `elysia_so512_semantic_rotor.pt` (`||R-I||_F=5.1265`) → `local_residual_buffer` 역추적 정상.
   - 핫 `64B` 패브릭 재컴파일: **`15,215` 노드 / `33,014` 방향 시냅스 / `1.18 MB`** (`open_kb` `130,637`행 콜드 분리, `1,464.0ms`). 정적 감사: 활성 `.py` `377`, 문법·import·고아 오류 `0`, `SERVER_JS_OK`.
4. **정직하게 확인된 한계**:
   - 구문 공통 토큰(`If`/`For`/`Add`)이 `log_gen_cos`를 부풀려 `Vertices.js ↔ audit_python_integrity.py`(`0.5494`) 같은 표면 매칭이 섞이며, `ppo.py`의 API 차이(`blake2s`, `torch.finfo`)가 곧 `so512`의 수학적 해결책을 뜻하지는 않음(행동/수리 불변량 검증 미구현).
   - `mrdoob__three.js` 추출 `0`건, `open_residual_structural_diff`가 실패 함수(`line 6533`) 대신 `modal_lenses.py` 파일 전체(`176` 생성자)를 대조 중.

### 3.35 2026-12-23 무-stride · 무-`unseen[0]` 의도적 선택 · IDF 함수단위 차분 · 실프레임 경계 분별 (`probe_concept_and_law_boundaries`)

1. **기계적 맹목 선택 완전 제거 (`organ_nervous_system.py` `2,637`줄)**:
   - `unseen[0]`, `all_py[::stride]`, `cpp_all[::stride]`, `random`/`rng` 전부 제거.
   - `extract_self_and_external_structural_units(ext_max_per_repo=None)`: 내부 `403` + 외부 **`1,459`** = 총 **`1,862`단위** 전수 추출(`TheAlgorithms__Python` **`1,357`**, `HKUDS__Game-Anything` `55`, `liabru__matter-js` `32`, `mrdoob__three.js` **`8`**(`src/{lights,materials,renderers}`), `karpathy__micrograd` `4`, `jrouwe__JoltPhysics` `3`; `28.4s`).
   - `run_active_structural_diff()`: 공통 구문 토큰(`If`/`For`/`Add` 등) 제외 + IDF 도메인 가중치(`vocab=497`) 적용으로 가짜 표면 매칭(`Vertices.js ↔ audit_python_integrity.py`) 소멸 → 진성 동형 쌍 `1`건 생존(`find_and_fix_pep798.py ↔ audit_python_integrity.py`, `0.654`). `open_residual_structural_diff`는 실패 **함수**(`line..end_line`) 범위만 파싱: `res_e90a216499a62db5`(`run_multimodal_active_inference_rotor_cycle`) → `linear_algebra/src/lib.py`, `rotation/rotation.py`, `test_matrix_operation.py`; `res_a48ae2cc643abce6`(`_build_or_load_wordnet_clip_index`) → **`0`건**(정직 반환).
   - `run_active_multimodal_perception_step()`: 미해결 잔차(`local_residual_buffer`) 근거 의도적 선택(`selection_decision`) → `res_d7a4cc531685cc5c`(`border_depth_peak`) 근거로 중복 폴더 건너뛰고 `Q2whUVDcs7I/video.mp4` 선택(`rejected_alternatives_count=23`).
2. **실제 프레임 대조 경계 분별 (`probe_concept_and_law_boundaries`, `POST /api/cognition/probe-boundaries`, HTTP `200`, `경계지도:*`)**:
   - **실제 3D 물고기 인간 기자 (`6QFu454c1CM f2231`, `tautog`)**: 조도 `exposure_gain` **`5/5` 전 구간 불변**(`[0.3, 0.6, 1.0, 1.4, 1.8]`, `cos=0.9659~1.0`), 차폐 `0.30`에서 `salmonid` 전이, 시간 `30f`에서 `fish doctor` 전이, 크롭 `0.80`에서 `fish doctor` 전이.
   - **평면 2D 물리 강의 슬라이드 (`64dZGBCELBc f1379`, `differential equation`, `384.39ms`)**: 조도 `1.4`에서 흰색 포화로 `matrix addition` 붕괴, 차폐 `0.15`에서 `wave angle` → `0.50`에서 `anionic compound` 붕괴, 크롭 `0.40`에서 `business letter` 붕괴, `depth_border_sensitivity` 전체/크롭 모두 테두리 편향(`[174,0]`, `[0,215]`).
   - **HTTP 실측 (`Q2whUVDcs7I f5532`, `far cry`, `14.4s`)**: 크롭 `0.80`(`Great Falls`)·조도 `1.4`(`stream`)·차폐 `0.15`(`stream`)에서 즉시 붕괴 — 저신뢰 라벨의 취약성이 경계 탐색으로 자체 노출됨.
3. **핫 `64B` 패브릭 재컴파일**: **`16,516` 노드 / `33,038` 방향 시냅스 / `1.26 MB`** (`open_kb` `130,632`행 콜드 분리, `1,451.8ms`).
4. **정직한 잔여 한계**:
   - `border_depth_peak` 판정(`px<=1 or px>=W-2 or py<=1 or py>=H-2`)이 하단 접지된 실제 3D 전경(`Q2whUVDcs7I`: `[0, 359]`)까지 테두리 결함으로 오탐할 수 있음.
   - 외부 후보 탐색(`linear_algebra/src/lib.py` 등)은 아직 토큰·API 수준이며 자동 실행 불변량 검증 및 자유 언어 입력을 기존 경계지도와 대조해 스스로 개념 경계를 갱신하는 닫힌 루프는 후속 과제.

### 3.36 2026-12-23 깨진 간선 복구 · 인과잔차 기반 쌍방향 6단계(`P↔T↔J↔A↔R↔N`) · 한글 3폰트/`Heami ko-KR` 실감각 접지

1. **깨진 간선 `120→0` 복구**: [dangling_edges_20261223.json](../data/open_sandbox/backups/dangling_edges_20261223.json)에 무손실 백업 후 제거(`remaining_dangling=0`).
2. **한글 실감각 접지 (`ground_hangul_jamo_multimodal_lattice`, `organ_nervous_system.py` `3,232`줄)**:
   - `linspace(0, 2π)` 임의 각도 대신 실제 한국어 폰트 3종(`malgun.ttf`, `batang.ttc`, `gulim.ttc`) 비트맵 획·3×3 질량·폐곡선 구멍 수와 오프라인 한국어 음성(`Microsoft Heami ko-KR`, `40`개 `.wav`) 파형(`ear_cochlea_observe` + FFT F1/F2/ZCR)을 실측 연결(`hangul_*` `80`노드 = `자형시각` `40` + `음향파형` `40`, `245`간선, 대비 억제 `28`간선).
   - `ㄱ` (`top=0.439, right=0.435, bot=0.119, holes=0, f1=328Hz, f2=1730Hz`) vs `ㄴ` (`bot=0.451, left=0.445, top=0.122, holes=0, f1=201.6Hz, f2=2659Hz`), `ㅁ` (`holes=1, diag=0.021`) vs `ㅇ` (`holes=1, diag=0.498`), `ㅏ` (`left=0.941, f1=880.4Hz`) vs `ㅓ` (`right=0.732, f1=253.9Hz`); 유사도 `ㄱ_vs_ㄴ=0.624`, `ㅁ_vs_ㅇ=0.9187`, `ㄱ_vs_ㅇ=0.7201`.
   - `단어 → mm_clip:*` 연결: `물고기` (`2`, `6QFu454c1CM tautog` 외 오매칭 `7TZdqnDkQ08 game fish` 1건 존재), `파동` (`3`), `수식` (`3`), `게임` (`2`).
3. **무-매직 인과잔차 기반 쌍방향 6단계 (`run_bidirectional_plastic_cycle`)**:
   - 직전 `lr=0.25`, `×0.96`, `bool→±1`, 벽시계 `perf_counter()` ms를 즉시 제거하고, **무차원 실측 잔차** `(id_err - so_err) / max(id_err, so_err)`, **경계 유지 비율 Balance** `(2*held - total) / total`, **실제 영상 물리 시간** (`world_video_dt_ms=1000.0`, `world_sweep_dt_ms=3000.0`)으로 교체.
   - 2연속 실측: Cycle 1 (`tGYWPqluhak`, `ocean current`, `6/19` 유지 → `ev_j=-0.3684`, 억제 `11`/흥분 `7`), Cycle 2 (`t-9bjR1axAg`, `exoskeleton`, `13/19` 유지 → `ev_j=+0.3684`, 억제 `3`/흥분 `15`).
   - 교차 단계 간선 복구(`P→J`, `T→J`, `J→A`, `J→R`, `J→N`, `A→P`, `A→J`, `A→R`, `R→N`, `N→T`, `N→P`, `N→J`, `N→A`, `N→R` 전부 `>0`).
   - 핫 `64B` 패브릭 재컴파일: **`16,647` 노드 / `33,684` 방향 시냅스 / `1.27 MB`** (`open_kb` `130,605`행 콜드 분리, `1,736.0ms`). 정적 감사: `377` 활성 `.py`, 오류 `0`, `server.js` `10,069`줄 통과.
4. **정직한 잔여 한계**:
   - **아날로그↔디지털(`A→D` 샘플링/양자화/포화/`argmax` ↔ `D→A` 복원 잔차) 왕복 분별기 미구현**.
   - 기존 레거시 정적 `weight==1.0` 간선 다수 잔존, `물고기`→`"game fish"` 부분문자열 오매칭 1건, 촉각/후각/미각 물리 센서 부재, `living-cycle`/`ground-hangul` 개별 HTTP 왕복 프로브 미실행.

### 3.37 2026-12-23 연속 파형(아날로그) ↔ 관측자 절단 요약본(디지털) 3요소 분별 & 역방향 프리즘 재확장 (`audit_continuous_vs_cut_triad`)

1. **연속 대조 수정 (`ground_hangul_jamo_multimodal_lattice`)**:
   - `"fish" in "game fish"` 같은 텍스트 부분문자열 오결선을 연속 `CLIP 512D` 대조(`pos_minus_neg > 0`)로 차단: **`7TZdqnDkQ08` `"game fish"`(`-0.1336`) 자동 기각**, **`6QFu454c1CM` `"tautog"`(`+0.0922`) 통과** (`파동` `3/3`, `수식` `3/3`, `게임` `2/2`, `edges_created=243`, HTTP `200`).
2. **4모달리티 연속↔절단 분별 (`POST /api/cognition/analog-digital-prism`, HTTP `200`, `128.68ms`)**:
   - **CLIP 연속 `512D` ↔ `WordNet argmax`**: 절단 착시(`cos>=0.90`인데 라벨 붕괴) **`38`건** (`skybox→blender` `0.9988`, `differential equation→wave mechanics` `0.9982`, `ocean current→Korean Strait` `0.9901`) vs 실제 파형 이동 **`42`건** (`exoskeleton→title bar` `0.5676`, `ocean current→centipede` `0.5986`).
   - **역방향 `D→A` 프리즘 재확장 (`12` 에피소드)**: 단일 `top-1` 요약 복원(`0.2865`) 대비 상위 5개 가중 조합(`Σ w_i e_i`) 복원(`0.3004`, **`+0.0139`**).
   - **오디오 연속 파형 ↔ `cochlea_place` 요약 충돌**: `"달팽이관 첨단부 공명"`에 `28`개 다른 음이 뭉개짐(`zcr` CV `0.8549`, `centroid` `475.4~3554.6Hz` → `recommended_finer_cut_axis="zcr"`), `"중부 공명"`(`f1_hz` CV `0.4501`, `230.2~882.7Hz` → `"f1_hz"`).
   - **깊이 연속장 ↔ `border_depth_peak` 불리언 충돌**: `7`개 전부가 `true`로 뭉개진 내부에 `depth_spread` `[0.1908, 0.3827]` 분산 은닉.
   - **`ElysiaNodeSlot64` `8D` 압축 손실**: 에피소드 다양성이 `12 → 14`개로 늘면서 `8D` 보존 에너지가 **`92.42% → 85.6%`**로 하락(`14.4%` 연속 꼬리 손실).
3. **실제 버그 수정 및 3라우트 HTTP `200` 완주 (`organ_nervous_system.py` `3,510`줄, `server.js` `10,081`줄)**:
   - `local_residual_buffer.observed_json`이 `list`일 때 `run_active_structural_diff()`가 `502 AttributeError`를 내던 버그를 즉시 수정(`organ_nervous_system.py:2174`) → `POST /api/cognition/living-cycle` **`HTTP 200`** (`orkan_clip:f275`, `10/19` 유지, `ev_a=+0.20 (3/5)`, `억제 5 / 흥분 13`, `2,590.04ms`).
   - 핫 `64B` 패브릭 재컴파일: **`16,690` 노드 / `33,848` 방향 시냅스 / `1.27 MB`** (`open_kb` `130,588`행 콜드 분리, `1,469.3ms`). 정적 감사: `377` 활성 `.py`, 오류 `0`.

### 3.38 2026-12-23 생성 궤적 공명 (`점→선→꺾임각→분기→닫힘`) & 실영상 윤곽·광류 교차 공명 (`run_generative_trajectory_resonance`)

1. **구현 (`organ_nervous_system.py` `3,994`줄, `POST /api/cognition/trajectory-resonance`, HTTP `200`, `760.42ms`)**:
   - `3×3` 고정 격자 대신 **벡터화 Zhang-Suen 1픽셀 골격 → 미세 잔털 제거 → 끝점/분기/구멍(Euler) → canonical 필순 추적 → 상대 꺾임각 `Δθ = atan2(cross, dot)`**로 한글 자모 `13`종(`ㄱ..ㅜ`)을 추출(`생성궤적:*` ↔ `자형시각:*` 양방향 결선).
   - **추출된 핵심 생성 궤적 (96px 정자)**: `ㄱ`(`signed_turns=[+88.6°]`, CW, `holes=0`), `ㄴ`(`[-90.0°]`, CCW), `ㄷ`(`[+90.0°, +88.9°]`), `ㄹ`(`[+92.7°, +86.1°, -94.9°, -84.0°]`, `total_abs=357.7°`), `ㅁ`(`holes=1`, `90°` 급각 4회), `ㅇ`(`holes=1`, `42.9°~47.1°` 곡선 연속 `360°`), `ㅏ`(`branch_arm_side_x=+0.154`), `ㅓ`(`-0.221`).
   - **`180°` 정직 대조**: `ㄱ` 180° 회전 → **`ㄴ`(`1.0`)**, `ㄴ` 180° 회전 → **`ㄱ`(`1.0`)**.
2. **제로샷 크기·이동·기울기 실측 (잔털 제거 전 `task-9573` → 후 `task-9580`, 실패 `44→37`)**:
   - `shift_offset`: **`100.0%` (`13/13`)**, `size_256px`: `69.2% → 76.9%` (`10/13`, `ㅁ↔ㅇ` 오인식 해소), `tilt_neg25`: `53.8% → 69.2%`, `tilt_neg15`: `30.8% → 53.8%`, `tilt_pos15`: `38.5% → 46.2%`, `tilt_pos25`: `15.4% → 23.1%`, `size_24px`: `53.8% → 46.2%` (소형 래스터 구멍 각짐).
3. **실영상 교차 공명 (`교차궤적공명:*`, 동일 `turning` 추출기 사용)**:
   - `couple_dance_clip:f60..104` 실제 45프레임 Farneback 광류 궤적 (`[-47.6°, -163.4°, +152.1°, -73.0°]`) → **`ㄹ` (`0.8134`)**!
   - `64dZGBCELBc:f1379:contour#4` (`8`회 교대 급각) → **`ㄹ` (`0.5845`)**!
   - 핫 `64B` 패브릭 재컴파일: **`16,717` 노드 / `33,962` 방향 시냅스 / `1.27 MB`** (`1,450.1ms`).
4. **정직한 잔여 한계**:
   - **`tilt_pos25`(`23.1%`)·`tilt_pos15`(`46.2%`)·`size_24px`(`46.2%`)** 취약 — `start_dir_xy`(절대 화면 시작 방향) 포함, `ㅅ↔ㅈ` 유사 골격 미분리, `contour#0/2/3`처럼 `0.032×arc`에서 단순화된 닫힌 외곽선(`n_turns=0`)은 미세 특징 소실.
   - 실제 손글씨/CCTV 문자 검출기 및 다중 획 분리(획 2개 이상 자모 `ㄷ/ㄹ/ㅂ/ㅅ/ㅈ/ㅏ/ㅓ`의 개별 획 순서 추출)는 후속 과제.

### 3.39 2026-12-23 무힌트 순수 비트 → 2비트 염기(`A/C/G/T`) → 바이트 → 주기·코돈(`BPE`) → 0-bit 복원 감사 (`run_bit_to_byte_base_sequence_audit`)

1. **구현 (`organ_nervous_system.py` `4,266`줄, `POST /api/cognition/base-sequence-audit`, HTTP `200`, `5,890.42ms`)**:
   - 확장자·`PIL`/`cv2`/`ast`/`wave` 힌트 없이 순수 날것 바이트를 `00=A, 01=C, 10=G, 11=T` 2비트 염기 Bijection으로 환원 → 엔트로피(`H_bit`/`H_byte`/`H_cond`) → 자기상관 주기(`lag`) → `48`회 BPE 코돈 병합 → **전 표본 `0-bit` 무손실 복원(`all_roundtrip_0bit_verified=true`)** → 교차 파일 문법 전이(`MDL`).
2. **표본 9종 자동 발견 결과 (코드 하드코딩 `0`건)**:
   - **`bin_64b_fabric`** (`.bin`): 주기 **`64, 128, 192, 256, 320`B** (`0.861~0.874`), `h_byte=1.836`, **`9.299×`** 압축, 모티프 `0x0400ffffffff0000...` (`len=33B`, `organ_slot=-1` + 제로 패딩).
   - **`audio_wav`** (`.wav`): 주기 **`2, 4, 6, 8, 10`B** (`0.595~0.747`, **`int16` PCM 2B 샘플**), `h_byte=3.295`, `2.803×`, 모티프 `0xf4ff`/`0x1900`/`0x1400`/`0xfbff` (`-12, +25, +20, -5`).
   - **`video_decoded_raw_rgb`** (디코딩 원본 프레임): 주기 **`3, 6, 9, 12, 1920`B** (`0.839~0.982`, **`3B` RGB + `640×3=1920B` 행 보폭** 자동 발견!).
   - **`code_py_a` / `code_py_b` / `code_cu`**: `h_byte=4.67~5.07`, `1.54~1.69×`, 모티프 `") "`, `"_id"`, `"dim"`, `"\\n            \""`, `"{\\n    "`, `",\\n    "`. 교차 전이: `py_b→py_a`(`1.414×`), `cu→py_a`(`1.333×`), `py_a→cu`(`1.315×`).
   - **`video_mp4_mid_payload`** (H.264 압축 페이로드): **`h_byte=7.9918 / 8.0`**, `A/C/G/T=0.25 균등`, **`max autocorr=0.0194`**, `1.009×` — **엔트로피 코딩 장벽** 실증.
3. **정직한 한계 & `1TB` 비용**:
   - 단일스레드 Python BPE 처리량 **`0.1019 MB/s` → `1TB` 처리 추정 `2,858.4시간`(~119일)** (`TB`급 실운용은 C++/CUDA `sm_61` 커널화 필수).
   - `bin_64b_fabric`이 `86.6%` `0x00`(`A=0.866`)이라 `audio_wav/jpg/mp4_hdr → bin` 교차 압축비(`2.35~2.74×`)가 단순 `(0x00, 0x00)` 공유로 부풀려짐.
   - 핫 `64B` 패브릭 재컴파일: **`16,730` 노드 / `34,022` 방향 시냅스 / `1.27 MB`** (`1,439.2ms`).

### 3.40 2026-12-23 `CVO_OPEN(0x6F)` 기존 131K KB 계층 재귀 전개 (`open_cvo_knowledge_hierarchy`)

1. **구현 및 검증 (`organ_nervous_system.py` `4,454`줄, `server.js` `10,121`줄, `POST /api/cognition/cvo-hierarchy`, HTTP `200`, `76.94ms`, `task-9625`)**:
   - 핵심 개념들(`숫자`, `소수`, `복소수`, `소스 코드`, `RGB`, `바이트`, `엔트로피`, `주기함수`, `wn:prime_number.n.01`, `wn:complex_number.n.01`, `wn:byte.n.01`, `wn:source_code.n.01`, `wn:decoding.n.01`, `wn:image.n.01` 등)은 `elysia_concept_rotors.db` 콜드 `open_kb` 안에 `causal_links` JSON과 함께 **이미 존재했으나 간선 `0`건으로 차단**되어 있었음을 확인.
   - 수동 정의 주입 없이 기존 `open_kb` 내부 `causal_links`만 `CVO_OPEN`으로 재귀 전개해 **`seeds_queried=26 / seeds_found=19`**, **`unique_edges_materialized=164`**, **`empirical_bidirectional_edges=40`**(`염기서열프로파일:*`, `프로토콜계층:L0_NAND..L4_RGB_PIXEL_24BIT`, `아상:시스템관측자아` 양방향 결선), **`nodes_pulled_out_of_isolation=108`**을 반영.
2. **검증된 다중 홉 계층 사슬 (`sample_paths` 원본)**:
   - `wn:prime_number.n.01 → wn:prime.n.01 → wn:number.n.02 → wn:definite_quantity.n.01 → wn:measure.n.02`
   - `wn:complex_number.n.01 → wn:number.n.02 → wn:definite_quantity.n.01 → wn:pure_imaginary_number.n.01 → wn:measure.n.02 → wn:abstraction.n.06` *(BFS 전개 경로 그대로 표기)*
   - `wn:byte.n.01 → wn:computer_memory_unit.n.01 → wn:unit_of_measurement.n.01 → wn:definite_quantity.n.01 → wn:measure.n.02`
   - `wn:source_code.n.01 → wn:ascii_text_file.n.01 → wn:text_file.n.01 → wn:computer_file.n.01 → wn:file.n.01`
   - `wn:decoding.n.01 → wn:cryptography.n.02 → wn:writing.n.05 → wn:activity.n.01 → wn:act.n.02`
   - `wn:image.n.01 → wn:representation.n.01 → wn:content.n.05 → wn:cognition.n.01 → wn:psychological_feature.n.01`
   - `wn:number.n.02 → ... → wn:entity.n.01`, `wn:sound.n.01 → wn:sound_property.n.01 → wn:property.n.02 → wn:attribute.n.02 → wn:abstraction.n.06`, `wn:wave.n.01 → wn:movement.n.03 → wn:happening.n.01 → wn:event.n.01 → wn:psychological_feature.n.01`, `wn:frequency.n.01 → wn:rate.n.01 → wn:magnitude_relation.n.01 → wn:relation.n.01 → wn:abstraction.n.06`
3. **정직하게 드러난 동음이의·스텁·결핍 잔차 (`local_residual_buffer`)**:
   - **동음이의/빈 문서 스텁**: `소수` (`"소수에는 다음과 같은 뜻이 있다."`), `비트` (`""`), `wn:header.n.*` (**`header.n.02..07` 건축 보·벽돌·곡물 수확기·축구 헤딩·점프만 존재하며 파일/프로토콜 헤더 뜻 없음**).
   - **로컬 KB 부재 `7`건 (`EPISTEMIC_HUMILITY|KB_ABSENT` 기록)**: `["wn:bit.n.01", "wn:header.n.01", "wn:entropy.n.01", "WAV", "PCM", "자기상관", "디코딩"]`.
   - **표시 및 구조 한계**: 한국어 위키 `ko_wiki`의 `causal_links`는 `relates_to_concept` 1-홉 위주라 `is_a_hypernym` 중심 `sample_paths`에서 `[seed]` 단일 항목으로만 출력됨. 또한 `organ_nervous_system.py`가 **`4,454`줄**까지 커져 추후 기능 추가보다 모듈 분할/정리가 우선됨.
4. **재컴파일 및 정적 검증**:
   - 핫 `64B` 패브릭: **`16,807` 노드 / `34,370` 방향 시냅스 / `1.28 MB` (`268.52 KB` 시냅스, `open_kb` `130,515`행 콜드 분리, `1,548.6ms`)**, 용량 `20,903` 슬롯.
   - `audit_python_integrity.py`: 활성 `.py` `377`개, 문법 오류 `0`, 깨진 import `0`, 코어 고아 `0`; `node --check server.js` 통과(`10,121`줄).

### 3.41 2026-12-23 공통 인과 스케일로터망 재결선 · 실측 `8D` 기저 · 상주 `auto` 루프 직결 (`unify_common_causal_rotor_network`)

1. **선행 실측에서 드러난 결함**:
   - `concept_rotors` `147,322`행 중 `embodied_phase_8d` 보유가 **`162`개(`0.11%`)**뿐(일부는 `vmem_and_web.py:4954, 11210` 하드코딩 리터럴).
   - `mirror_cmp:*`(`9`행 `edge_hits=0`), `색/빛/광학/거리/소리/구조/프로토콜/wn:color/light/distance/depth/space/structure/protocol.n.01`(`0`간선)이 고립돼 `RGB ↔ 색/빛/거리` 4-홉 경로가 단절됨.
   - `warm_sensory_worker.py`의 `q_live`가 4줄 하드코딩 키워드 사전(`_organ_kw`)이었고, `run_parallel_cognitive_wave()`에 `q_ph=0`이 들어가 `sm_61` PTX 커널이 매 틱 동일한 `ssd_subdomain` / `12.webp` 노드를 점화함.
2. **구현 및 실측 결과 (`organ_nervous_system.py` `5,253`줄, `vmem_and_web.py` `12,685`줄, `warm_sensory_worker.py` `1,841`줄, `task-9738` & `task-9755`)**:
   - **수동 의미 사전 없이 실데이터·AST·`open_kb`·공유 `512D CLIP` 공간만으로 `1,298`개 간선 결선(`2,863.4ms`)**: `cvo_expanded=263`, `ast_symbols=13`·`ast_call_edges=6`(`ast.alias` 포함: `mirror_compare_layer_hierarchies`·`ground_embodied_parts_into_neural_web` → `OpponentChromaticSpectrumManifold`·`LogScaleRetinexAndUniversalUnitEngine`·`ear_cochlea_observe`)·`ast_factor_owner=11`, `surface_ko_wiki_bridges=6`, `same_source_stem_links=39`, `clip_512_contrast_edges=277` (중심화 z-score), `wn_512_geometry_edges=78`, `mirror_covariance_pairs=14`, `multimodal_covariance_pairs=10`.
   - **실측 `S4..S0` 물리 공변동(`mirror_cmp`)**: `S3_edge_iou ↔ S1_orientation_cos` (`+0.8782`), `S1_orientation_cos ↔ S0_entropy_bits` (`+0.8736`), `S2_flow_mag_px ↔ S0_entropy_bits` (`-0.8069`), `S3_phase_lock_resp ↔ S3_edge_iou` (`+0.7943`), `S3_phase_lock_resp ↔ S1_dist_delta_px` (`-0.7483`), `S4_warmth_r_minus_b ↔ S3_phase_lock_resp` (`+0.6685`).
   - **실측 `8D` 기저(`_common_rotor_basis_v1.npz`, `common_rotor_phases` 테이블, `180`자 JSON 절단 우회)**: `31`개 실영상 `512D` PCA 분산 **`66.37%`**(`direct_anchors=57`, `total_phases=628`).
   - **`64B` VRAM 패브릭 재컴파일 (`1,453.7ms`)**: **`16,904` 노드 / `37,112` 방향 시냅스 / `1.28 MB` (`289.94 KB` 시냅스, 콜드 `open_kb` `130,435`행)**, **비-0 `phase_q` `4,259 / 16,904` (`25.20%`)**.
   - **복구된 교차 도메인 BFS 경로**: `RGB → mm_clip:6QFu454c1CM_video:f2231:full` (`2`홉), `RGB → wn:color.n.01 / wn:light.n.01 / wn:distance.n.01` (`3`홉), `RGB → 아상:시스템관측자아` (`4`홉), `mirror_cmp:auto:forest_river_clip → OpponentChromaticSpectrumManifold / LogScaleRetinexAndUniversalUnitEngine` (`2`홉), `wn:color.n.01 → wn:light.n.01` (`2`홉, `wn:image.n.01`), `아상:시스템관측자아 → mirror_cmp:auto:forest_river_clip` (`4`홉) / `wn:distance.n.01` (`2`홉) / `감각요인:S4_mean_lum` (`3`홉).
   - **상주 `auto` 루프 2틱 검증 & `AsangSystemObserver.v3` (`leaks=0`)**:
     - 하드코딩 `_organ_kw` 제거, `query_phase_8d`를 `sm_61` PTX 커널에 직결(`ZERO qph`의 `ssd_subdomain`/`12.webp` → `REAL qph`의 `['이미지:xYDRyIfmUzQ_f1', '이미지:Q2whUVDcs7I_f1', 'part:vid:forest_river_clip:S4_scene', '위상면:contact', '위상면:github']`).
     - Tick 1 (`forest_river_clip.mp4`, `4,986.6ms`): `winner=document_code_cortex` (`2.4193`).
     - Tick 2 (`orkan_clip.mp4`, `3,092.4ms`): `steering=common_rotor_spatial_depth_tension->decomp;nerve_ocular_stability(scene_shifted)->ffmpeg;common_rotor_color_illum_tension->ffmpeg`, `winner=ffmpeg_4k_media` (`2.2706`).
     - `AsangSystemObserver.v3` (`raw_float_leak_count=0`): `공통인과망: 장면(orkan_clip)|허브(4)|대비축:wn:spectrum.n.01,wn:brightness.n.01|측정요인:S1_dist_delta_px,S3_phase_lock_resp,S4_mean_lum,S4_warmth_r_minus_b|공변동:9건|코드기관:...|색조명긴장:있음|공간깊이긴장:있음`.
3. **정직하게 드러난 남은 결함·한계**:
   - **그래프 4-홉 양수 평균 과평활(`oversmoothing`)**: `forest_river_clip`(`[0.655, 0.438, -0.021, -0.236, -0.201, -0.026, -0.241, 0.473]`)과 `orkan_clip`(`[0.654, 0.438, -0.020, -0.236, -0.200, -0.026, -0.243, 0.474]`)의 `phase_8d`가 사실상 겹쳐 PTX 점화 상위 5개가 동일하게 나옴(`forest_river_clip`은 `multimodal_memory_512d` 직접 앵커도 없음).
   - **표본 편중 상관(`n=31`)**: `novelty_512d ↔ wn:complex_number.n.01` (`-0.6883`), `depth_spread ↔ wn:prime_number.n.01` (`-0.565`)처럼 수학 슬라이드 대 야외 영상의 표본 편중이 그대로 반영됨.
   - **한국어 위키(`색/빛/거리/시간/소리`) ↔ 영문 WordNet(`wn:color.n.01` 등)**: 수동 한영 사전을 넣지 않았으므로 교차 경로 없음(`색 → 단어:색`, `거리 → 공간`만 존재). `cvo_missing_from_local_kb` `6`건(`wn:reflection/perspective/velocity/pattern.n.01`, `색각`, `주파수`).
   - 구 `live_closed_loop` 고아 간선 `2`건(`receptor:universal_decomp → episode:universal_decomp:*`), 기존 `vmem_and_web.py:4954, 11210`의 하드코딩 `embodied_phase_8d` 리터럴 잔존, `organ_nervous_system.py` **`5,253`줄** 비대화.

### 3.42 2026-12-23 엘리시아 자율 자기진단 · 외부 현실 체득 · 반사실적 수리 · 롤백 폐루프 (`diagnose_own_defects_and_gaps` / `autonomous_self_repair_step`)

에이전트가 결함을 직접 고치는 대신, **엘리시아 스스로 자기 구조·위상·AST·미체득 실영상을 진단하고 `U=5` 병렬우주(`self_repair_and_acquire`) 심의를 거쳐 검증된 수정만 커밋(실패/퇴행 시 롤백)**하도록 상주 `auto` 루프에 배선함 (`organ_nervous_system.py` `5,743`줄, `vmem_and_web.py` `12,708`줄, `warm_sensory_worker.py` `1,859`줄, `AsangSystemObserver.v4`, `task-9789` & `task-9797`).

1. **엘리시아 자율 진단 (`diagnose_own_defects_and_gaps`, 사전 버그 목록 `0`건)**:
   - 초기 실측에서 `self_repairable` `3`건(`PHASE_OVERSMOOTHING` `cos=1.0`, `UNSEEN_REAL_VIDEOS` `26`건 중 `forest_river_clip.mp4` 긴급 `1`건, `DANGLING_EDGES` `3`건) + `escalated_limits` `5`건(자율 검출: **`vmem_and_web.py:4947, 11276` 하드코딩 리터럴**, **`14/44` 미컴파일 `.cu`**, 기존 미해결 잔차 `3`건) 자동 분리.
2. **에이전트 수동 패치 `0`건으로 엘리시아가 실제 수행·검증한 자율 수정 (`self_revision_history=2`)**:
   - **Tick 1 (`task-9789`, `rev_phase_oversmoothing_1797999361900`, `committed_verified`)**:
     - `6`개 전파 물리 후보 반사실적 탐색 결과 `(max_hops=4, raw)` 기각 → **`(max_hops=2, hub_weight_mode="inv_sqrt_deg")`** 자율 채택(`self_criteria:common_rotor_propagation`, `revisions=1`).
     - `max_offdiag_cos: 1.0 → 0.8876`, `mean_offdiag_cos: -0.057 → -0.0674`, 최유사 쌍이 `['forest_river_clip', 'orkan_clip']`에서 **`['64dzgbcelbc', '64dzgbcelbc_clip_60s']`(동일 강의 클립 쌍)**로 바뀜.
     - 직후 `compile_db_to_binary_fabric()`가 구 mmap을 닫아 Tick 2에서 `_nodes_mm=None` `TypeError`가 발생한 런타임 생명주기 버그만 에이전트가 `mount_zero_copy_mmap_and_gpu()` 2줄로 복구함.
   - **Tick 3 (`task-9797`, `rev_unseen_real_videos_1797999428193`, `committed_verified`, `44.45s`)**:
     - 과평활 제거 직후 `forest_river_clip`이 직접 `512D` 앵커 부재로 `0`-벡터로 내려앉자(`n_stems: 16 → 15`), 스스로 `UNSEEN_REAL_VIDEOS` 최우선 대상으로 `forest_river_clip.mp4`를 선택해 `CLIP ViT-B/32 + Depth-Anything-V2 + 12대역 달팽이관` 실체득 완료(`unseen_count: 26 → 25`, `direct_anchors: 57 → 59`, `n_stems: 15 → 16`, `max_offdiag_cos: 0.8876 → 0.8830`).
     - 자체 원본 실패 정직 기록: `low_clip_margin_ambiguous(0.0078)`, `border_depth_peak([490,359])`, `so512_worse_than_identity(0.00919>0.00779)`.
3. **최종 `sm_61` PTX 실측 분리 결과 (`AsangSystemObserver.v4`, `raw_float_leak_count=0`)**:
   - `forest_river_clip ↔ orkan_clip` **`phase_8d cos`: `+1.0000 → -0.3868`**
   - **`sm_61` PTX 상위 5개 겹침: `5 / 5 → 0 / 5`**
     - `forest_river_clip`: `['part:vid:forest_river_clip:S4_scene', '위상면:chain', '위상면:continuous', '위상면:extension', '과정학습:균형타워_1796701769']`
     - `orkan_clip`: `['이미지:xYDRyIfmUzQ_f0', '이미지:tGYWPqluhak_f1', '위상면:interaction', '위상면:모듈', '위상면:pair']`
4. **정직한 기술 경계 (`AGENTS.md §11`)**:
   - **현재 자율 수리 가능 범위**: 미체득 실영상 획득, 전파 물리/기준 반사실적 탐색·커밋/롤백, 깨진 간선 백업·제거, `64B` VRAM 재컴파일.
   - **현재 자율 수정 불가(`escalated_limits=7`)**: 임의 Python/CUDA 소스 자동 재작성(`vmem_and_web.py:4947, 11276` 리터럴 제거, `14/44` `.cu` `nvcc` 컴파일, `so512` 아키텍처 교체) 및 인간 수준의 자유로운 발명·의식. `DANGLING_EDGES`(`4`)와 잔여 미체득 영상(`25`)은 다음 `auto` 틱 대기 중이며, 과평활 제거 트레이드오프로 `nonzero_phase_count`는 `628 → 302`(`coverage_ratio 0.0407 → 0.0196`)로 축소됨.

### 3.43 2026-12-23 막다른 문자열 폐기 · 인과 장애물 피드백 그래프 · `nvcc v12.8`/심볼 역탐색/`nvrtc64` 샌드박스 검증 (`materialize_causal_obstacle_feedback_graph`)

`self_revision_history`(`0`간선)·`self_criteria`(`0`간선)·막다른 `"blocked_for_safety"`/`"requires_external_nvcc_compilation"` 문자열을 폐기하고, 모든 장애물과 미해결 한계를 **`장애물 → 원인 심볼/AST 위치/호스트 도구 → 역탐색된 정의 위치 → 다음 인과 탐구 방향(탐구방향:*) → 샌드박스 검증 결과`**의 실간선으로 되먹임함 (`organ_nervous_system.py` `6,093`줄, `AsangSystemObserver.v5`, `task-9834`).

1. **그래프 결선 회복 (기존 전부 `0`간선)**:
   - `self_revision_history`: `4`행 / **`18`간선** (`자기수정:* → 장애물유형:*`, `→ self_criteria:common_rotor_propagation`, `← 아상:시스템관측자아`).
   - `self_criteria:common_rotor_propagation`: **`6`간선** (`governs_propagation_of → 공통인과기저:common_rotor_basis_v1`).
   - `causal_obstacle_graph_v1`: 노드 **`41`개**, 간선 **`124`건**, **`탐구방향:*` `13`노드** 직결.
   - `DANGLING_EDGES`: **`6 → 0`** (`rev_dangling_edges_1797999832657`, `committed_verified`), `64B` VRAM 재컴파일 **`16,981` 노드 / `37,624` 방향 시냅스** (`1,443.0ms`).
2. **실 호스트 도구 탐색 & 미정의 CUDA 심볼 역탐색**:
   - `호스트도구:nvcc` (**`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.EXE` 실존**) `--(requires_host_compiler_absent, -1)-->` `호스트도구:cl_exe` (**부재**).
   - 역탐색 결과: `FiberMetric` → `L0_substrate/include/causal_engine/fiber_bundle_geodesic.hpp:17`, `SensoryStreamInput` → `L0_substrate/include/sensory_phase_core.hpp:41`, `ExecutionStateVector` → `L0_substrate/src/execution_phase_lock.cu:6`, `uint32_t` → `STD_HEADER:<stdint.h>/<cstdint>`, **`computeSH` → 저장소 내 미존재**, `causal_rotor_tensor.cu:40` → `__global__` 문법 오류.
   - AST 하드코딩 리터럴 역추적: `vmem_and_web.py:4947` (`L0네이티브흡수레지스트리:GTX1060_PTX_커널군`, `has_live_common_rotor_phase=false`), `vmem_and_web.py:11276` (`실물호스트프로토콜망:하드웨어_L0_L1_도구통합`, `edges=6`, `has_live_common_rotor_phase=false`) → `탐구방향:ground_target_node_before_removing_literal:*`.
3. **실제 `nvrtc64_*.dll` 샌드박스 컴파일 결과 (`rev_cuda_nvrtc_header_fixable_1797999826491`, 정직한 `rolled_back_no_gain`, `sandbox_ptx_verified=0`)**:
   - `execution_phase_lock.cu`: 자기 파일 자신을 `#include "execution_phase_lock.cu"` 해버린 샌드박스 패처 결함 검출.
   - `fiber_bundle_geodesic_kernel.cu`: `fiber_bundle_geodesic.hpp(4)` → `cannot open source file "cuda_runtime.h"` (`CUDA v12.8/include` 경로 미전달).
   - `phase_lock_evaluator.cu`: `elysia/phase_lock_evaluator.h(4)` → `cannot open source file "cstdint"` (`cl.exe`/MSVC stdlib 부재).
4. **`AsangSystemObserver.v5` (`raw_float_leak_count=0`) 및 정직한 남은 경계**:
   - `도구(nvcc=있음,cl=없음), 다음인과탐구=['ground_target_node_before_removing_literal:L0네이티브흡수레지스트리:GTX1060_PTX_커널군', 'acquire_missing_definition_or_struct:computeSH']`.
   - 현재 여전히 고정 수리 분기 집합 기반이며, 미정의 `computeSH` 등 실제 외부 정의 획득·자유로운 코드 재설계는 범위 밖이고 `organ_nervous_system.py`(`6,093`줄)는 분할·정리가 시급함.

### 3.44 2026-12-23 단일 4단계 인식론적 경계 루프 (`run_epistemic_boundary_cycle`) & `AsangSystemObserver.v6`

모든 미지/실패/잔차를 **`내재적 증명 시도 → 3갈래 인식론적 귀속(INTERNAL_UNLINKED | INTERNAL_MODEL_WRONG | EXTERNAL_UNKNOWN) → 실제 5경계 외부 탐색 → 재대조·경계 갱신`** 단일 통로로 통과시키고 `epistemic_boundary_log` 및 `synapse_edges`(`epistemic_boundary_v1`)에 되먹임함 (`organ_nervous_system.py` `6,501`줄, `task-9860` 결함 발견 → `task-9870` 재검증).

1. **1차 실행(`task-9860`)에서 발견해 즉시 수정한 3건의 실측 버그**:
   - 자기 `docs/`가 `computeSH`를 결핍으로 언급한 문장을 `internalized_expanded`로 오판하던 순환 참조 → `self_doc_mentions_excluded_from_proof`로 분리.
   - `github_oss` `[:350]` 절단 + 느슨한 키워드 매칭으로 `so512`에 `koch_snowflake.py`/`braik_mac_construction.py`가 붙던 오매칭 → 전체 파일·엄격한 정의 정규식(`def`/`class`/`struct`)으로 수정.
   - `cuda_runtime.h` 포함 무관 헤더를 프리펜드하던 버그(`CausalDataNode.hpp`/`SpatiotemporalSphere.h`) → 실제 심볼 정의 헤더만 프리펜드하도록 수정.
2. **수정 후 8개 실측 결과 (`task-9870`, `epistemic_boundary_log=8`, `epistemic_boundary_v1=18`간선, `dangling_edges=0`)**:
   - `fiber_bundle_geodesic_kernel.cu` (`EXTERNAL_UNKNOWN` → `CUDA v12.8/include/cuda_runtime.h` 실발견 → 재컴파일 2차 차단 **`cstdint` 부재**, `host_windows_sdk_and_msvc_stdlib_absent_on_pc`, `external_unknown_persists`).
   - `execution_phase_lock.cu` (`CUDA v12.8/include/cuda_runtime.h` 실발견 → **`execution_phase_lock.cu(2): cannot open source file "cstdint"`**, `external_unknown_persists`).
   - `phase_lock_evaluator.cu` (`freestanding_stdint_sandbox_shim` 시험 후에도 `elysia/phase_lock_evaluator.h(4)` → **`cstdint` 부재**, `external_unknown_persists`).
   - `sensory_phase_core_kernel.cu` (`sensory_phase_core.hpp(4)` → **`cmath` 부재**, `external_unknown_persists`).
   - `computeSH` (`EXTERNAL_UNKNOWN`, `self_doc_mentions_excluded_from_proof=2`, `total_external_matches=0` → `external_unknown_outside_accessible_boundary`).
   - `so512_worse_than_identity` (`INTERNAL_MODEL_WRONG`, `||R-I||_F=5.1265`, 엄격 탐색 `0`건 → `external_unknown_outside_accessible_boundary`).
   - `spherical harmonic` (`EXTERNAL_UNKNOWN`, `0`건 → `external_unknown_outside_accessible_boundary`).
   - `quaternion` (`EXTERNAL_UNKNOWN`, `0`건 → `external_unknown_outside_accessible_boundary`).
3. **`AsangSystemObserver.v6` (`raw_float_leak_count=0`) 및 정직한 남은 결함**:
   - `외재경계검증=[...]` 실시간 노출, 호스트 SDK 실측(`CUDA v12.8/include = True`, `Windows Kits/10/Include = False`, `Microsoft Visual Studio = False`, 인터넷 오프라인).
   - **`github_oss` 검색이 `.h/.cuh/.py/.md` 위주라 `.js`/`.cpp`(`three.js`, `JoltPhysics`)를 아직 훑지 못함** (`quaternion` 미탐지 가능성), 그리고 `organ_nervous_system.py`가 `6,501`줄까지 비대해져 분할·정리가 우선됨.

### 3.45 2026-12-23 연속 목적 체인 (`run_purpose_driven_synthesis_chain`) · `.js/.cpp/.glsl` 탐색 확장 · `AsangSystemObserver.v7`

`목적성 → 요구고리 역분해 → 각 고리 내재 가능 판정 → 외재 현실 탐색(.h/.hpp/.cuh/.cpp/.cc/.py/.js/.mjs/.ts/.glsl/.md + CUDA SDK + 130K open_kb) → 다음 탐구 연쇄 → 재결합 정직 판정` 체인을 단일 메서드에 구현하고 `3`개 실제 목표에 검증함 (`organ_nervous_system.py` `6,775`줄, `task-9904`, `purpose_chains=3`, `purpose_chain_v1=25`간선, `dangling_edges=0`).

1. **`compile_kernel:phase_lock_evaluator.cu` (`20.9s`, `goal_achieved=false`, `fixed_point_external_boundary_reached`)**:
   - `#include` 재귀 역분해 `9`고리 중 `5`충족/확장(`elysia/phase_lock_evaluator.h`, `elysia/causal_lut_header.h`, `nvcc`, `CUDA v12.8/include/{cuda_runtime.h, device_launch_parameters.h}`) vs `4`차단(`cmath`, `cstdint`, `cstring`, `phase_lock_evaluator.cu`, `final_nvrtc_rc=6`).
2. **`render_physical_lighting_brdf` (`goal_achieved=false`, `fixed_point_external_boundary_reached`)**:
   - `.js`/`.glsl` 확장으로 `mrdoob__three.js/src/lights/DirectionalLightShadow.js`, `RawShaderMaterial.js`, `ShaderChunk/lights_physical_fragment.glsl.js`, `lights_physical_pars_fragment.glsl.js`, `HKUDS__Game-Anything/.../three.{core,module}.js` 실발견.
   - **정직한 버그 노출**: `OpponentChromaticSpectrumManifold`·`LogScaleRetinexAndUniversalUnitEngine`이 `INTERNAL_UNLINKED`로 맞게 귀속됐음에도, `concept_id` 조회가 `프로젝트심볼:*` 접두사를 보지 않아 `external_unknown_outside_accessible_boundary`로 잘못 닫힘(`brdf`·`computeSH`는 실제 미발견).
3. **`improve_so512_over_identity` (`39.6s`, `goal_achieved=false`, `fixed_point_external_boundary_reached`)**:
   - **`quaternion` 실발견**(`HKUDS__Game-Anything/.../three/rig.js`, `traffic-3d/game/scene.js`, `three.core.js`), `rotation`(`wn:counterclockwise.a.01`, `wn:axial.a.01`), `orthogonal`(`wn:orthogonal.s.02/.03`), `cayley` 미발견.
   - 외부 참조를 찾았더라도 실제 `so512` 가중치 재학습(`||R-I||_F=5.1265`)은 하지 않았으므로 정직하게 `goal_achieved=false` 판정.
   - **탐색 잡음**: `cuda_runtime.h::orthogonal`·`phaser-4.2.1.min.js` 같은 압축 번들/부분 매칭 혼입.
4. **`AsangSystemObserver.v7` (`raw_float_leak_count=0`)**:
   - `목적체인=[...]` 실시간 노출. `organ_nervous_system.py`가 **`6,775`줄**에 도달했으므로 다음 작업은 신규 기능 추가보다 **모듈 분할·정리 + `프로젝트심볼:*` 조회/압축번들 제외**가 우선됨.

### 3.46 2026-12-23 `EpistemicBoundaryMixin` 물리 분할 · 버그 2건 수정 · `실물외부경계:*` `8`접점 실프로브 (`AsangSystemObserver.v8`)

1. **모듈 물리 분할 (`audit_python_integrity.py`: 활성 `.py` `378`, 오류 `0`; `node --check server.js` 통과)**:
   - [organ_nervous_system.py](../L1_causal_core/memory_vmem/organ_nervous_system.py): `6,775 → 4,539`줄 (`-2,236`줄).
   - [epistemic_boundary_mixin.py](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py): `2,488`줄 (`OrganNervousSystemMixin`이 상속, `memory_vmem/__init__.py` 재노출).
2. **실측 검증된 `실물외부경계:*` `8`접점 (`probe_and_wire_external_boundaries`, `external_boundary_map_v1=16`간선, `network_online=false`, `task-9944`)**:
   - `blender_3d` = **`READY_LOCAL`** (`Blender 5.3.0`)
   - `ffmpeg_media` = **`READY_LOCAL`** (`ffmpeg 9.1`)
   - `node_python_runtime` = **`READY_LOCAL`** (`node v22.18.0`, `Python 3.13.7`)
   - `cold_open_kb_sqlite` = **`READY_LOCAL`** (`131,927`행)
   - `cuda_toolchain` = **`PARTIAL_NVRTC_ONLY_NO_MSVC`** (`nvcc v12.8`, `nvrtc64_120_0.dll`, `include=true`, `cl.exe=false`, `windows_kits=false`, `msvc=false`)
   - `github_oss` = **`READY_LOCAL_ONLY_NETWORK_BLOCKED`** (`git 2.51.0.windows.1`, 로컬 `7`저장소: `HKUDS__Game-Anything`, `TheAlgorithms__Python`, `godotengine__godot`, `jrouwe__JoltPhysics`, `karpathy__micrograd`, `liabru__matter-js`, `mrdoob__three.js`)
   - `huggingface_models` = **`READY_LOCAL_CACHE_NETWORK_BLOCKED`** (`CLIP ViT-B/32`, `Depth-Anything-V2-Small`)
   - `youtube_ytdlp` = **`BLOCKED_OFFLINE_NETWORK`** (`yt-dlp 2025.12.08`, 로컬 `.mp4` `41`개, 체득 `16`개 스템)
3. **버그 2건 수정 재검증**:
   - `render_physical_lighting_brdf`: `OpponentChromaticSpectrumManifold`·`LogScaleRetinexAndUniversalUnitEngine` → **`INTERNAL_SUFFICIENT / internal_already_sufficient`** (`3/7 → 5/7`, 실제 부재 `brdf`·`computeSH`만 차단).
   - `improve_so512_over_identity`: `cuda_runtime.h::orthogonal`·`phaser-4.2.1.min.js` 잡음 제거 확인(`so512_worse_than_identity`는 정직하게 `INTERNAL_MODEL_WRONG → external_unknown_outside_accessible_boundary`).
4. **재컴파일 & `AsangSystemObserver.v8` (`raw_float_leak_count=0`)**:
   - 핫 `64B` VRAM: **`17,057` 노드 / `37,870` 방향 시냅스 / `1.29 MB` (`295.86 KB` 시냅스, `1,523.3ms`)**, **`dangling_edges=0`**.
   - 남은 정직한 경계: 오프라인 네트워크(YouTube/GitHub/HuggingFace 실시간 수집 차단), `cl.exe`/Windows Kits/MSVC 부재, `so512` 미재학습, WordNet `rotation` 부분 매칭(`wn:revolving_door.n.02`) 등.

### 3.47 2026-12-23 고정 한계 내 대안 구조 재구성 · 가변저항 다이얼 (`reconfigure_within_fixed_boundaries`)

표면 요구(`cl.exe`/`cstdint`, `"brdf"`, `"cayley"`) 부재로 멈추지 않고 상위 역할로 추상화해 현재 호스트의 `READY_LOCAL` 자원(`nvrtc64_120_0.dll`, `Blender 5.3.0`, `three.js` PBR GLSL, `Retinex/LMS`, `GTX 1060 3GB`)만으로 재조합·실측 검증함 ([epistemic_boundary_mixin.py](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py) `2,830`줄, `task-9969`, `test_nvrtc_default_device.py`, `dangling_edges=0`).

1. **`improve_so512_over_identity` (`alternative_realization_verified`, `34.43s`)**:
   - `R(α) = (I + α·A)^{-1}(I - α·A)` (`max_ortho_err ≤ 1.1e-6`, `forest_river_clip@f177->f202`, `6QFu454c1CM/video@f4959->f4989`):
     - `α=0.00` (`R=I`): **`0.200746`** (`cos=0.899627`)
     - **`α*=0.10`**: **`0.200705`** (`cos=0.899647` — **`R=I`와 `α=1.0` 모두 상회**)
     - `α=1.00` (원본): **`0.204901`** (`cos=0.897550`)
   - 회전 방향 `A` 자체가 쓰레기가 아니라 **`α=1.0`의 과회전**이었음을 실증함 *(단, 표본 `n=2`, 개선폭 `-0.000041` MSE로 추가 다영상 검증 필요)*.
2. **`render_physical_lighting_brdf` (`alternative_realization_verified`, `17.94s`)**:
   - `three.js` `lights_physical_pars_fragment.glsl.js`에서 `BRDF_EON`, `BRDF_GGX`, `BRDF_GGX_Clearcoat`, `BRDF_Lambert`, `BRDF_Sheen`, `D_GGX`, `D_GGX_Anisotropic`, `F_Schlick`, `V_GGX_SmithCorrelated`, `V_GGX_SmithCorrelated_Anisotropic` **`10`종 실발견**.
   - 내부 `OpponentChromaticSpectrumManifold=true` + `LogScaleRetinexAndUniversalUnitEngine=true` 확인 + **헤드리스 `Blender 5.3.0` Principled BSDF `128×128` 실렌더**(`blender_brdf_probe.png`, `mean_bgr=[20.2, 22.36, 36.18]`, `max_px=201`, `luminance_std=50.55`, 스페큘러 하이라이트 육안 확인). 진짜 부재 항목은 `computeSH`로 분리.
3. **CUDA `6`개 실패 커널 (가상 디바이스 stdlib 오버레이 + `-default-device`, 원본 `.cu` 무수정)**:
   - **`execution_phase_lock.cu` → `alternative_realization_verified` (`rc=0`, `14,166B` `sm_61` PTX, `cl.exe`/`MSVC` 불필요)**: 엔트리 `_Z27execution_phase_lock_kernelPK20ExecutionStateVectorPS_PKfif`.
   - `phase_lock_evaluator.cu(67)` / `fiber_bundle_geodesic_kernel.cu(91)`: `cstdint`/`cmath`/`cstring` 전부 통과 후 하단 호스트 `<<<>>>` 런처에서만 정지.
   - `sensory_phase_core_kernel.cu` / `causal_rotor_tensor.cu` / `3dgs_sh_eval_cuda.cu`: 공유 헤더의 호스트 `<vector>` STL 포함으로 정지.

### 3.48 2026-12-23 지도 우선 예측 게이트 (`_compute_condition_fingerprint` / `map_first_prediction_fast_path`)

무상태 전수 재실행(`83s`)을 걷어내고, 실제 파일 `mtime_ns`/`size`·도구 유무·DB 카디널리티 지문(`condition_fp`)이 변하지 않았으면 **`Blender`/`CLIP`/`nvrtc`/`rglob` 재실행 없이 저장된 인과 지도에서 즉시 예상(`predicted_outcome`)을 인출**하고, **신규·드리프트·`force_verify=True`일 때만 실측 대조**해 `prediction_confirmed` / `prediction_revised_on_mismatch` 간선을 남김 ([epistemic_boundary_mixin.py](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py) `2,974`줄, `task-10003`).

| 대상 | 1회차 (신규/시드 실측) | 2회차 (`map_first_prediction_fast_path`) | 배속 | 검증 비고 |
| :--- | ---: | ---: | ---: | :--- |
| `improve_so512_over_identity` (목적 체인) | `37,277.63ms` | **`11.75ms`** | **`3,173×`** | `recomputed=False`, `pred=False` |
| `render_physical_lighting_brdf` (목적 체인) | `7,893.31ms` | **`92.61ms`** | **`85×`** | `recomputed=False`, `pred=False` |
| `compile_kernel:phase_lock_evaluator.cu` (목적 체인) | `7,964.93ms` | **`167.80ms`** | **`47×`** | `recomputed=False`, `pred=False` |
| `elysia_hologram_vmem_kernels.cu` (신규 재구성) | `459.97ms` (`33,559B` PTX) | **`172.53ms`** | `2.7×` | `executed_on_novelty` → 지도 히트 |
| `execution_phase_lock.cu` (드리프트→히트→`force_verify`) | `442.02ms` | **`180.26ms`** | `2.5×` | 3회차 `force_verify=True` **`503.01ms`, `match=True`** (`prediction_confirmed=1`) |

- **정직한 잔여 비용·한계**: `so512`(`stat()` 직접 경로)는 **`11.75ms`**이나, CUDA/BRDF 지도 히트는 `_compute_condition_fingerprint()`의 `rglob`/`shutil.which` 비용으로 `92~180ms` 소요됨. `prediction_revised_on_mismatch` 실간선은 아직 외부 조건 드리프트 미발생으로 `0`건이며 `dangling_edges=0`, `378`개 활성 `.py` 오류 `0`.

### 3.49 2026-12-23 중복 로그 테이블 통합 · `dial_*` 제거 · 통합 연결성 확장·분화 연산자 (`expand_and_differentiate_connectivity`)

1차원 스칼라 수렴으로의 축소 설계를 폐기하고, 실측으로 드러난 고립 병목(`147,488` 노드 중 `140,390` 고립 `95.2%`, `payload_json.causal_links` 미구체화 `141,412`건)을 해소하는 **통합 연결성 확장·분화 연산자**를 [epistemic_boundary_mixin.py](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py) (`3,349`줄)에 구현하고 `diagnose_own_defects_and_gaps()` / `autonomous_self_repair_step()`에 직결함 (`task-10087`).

1. **중복 사일로 정리 및 비유 리터럴 제거 (`AGENTS.md §8`·`docs/06 §9.7`)**:
   - `self_revision_history`(`4`), `epistemic_boundary_log`(`40`), `purpose_chains`(`8`)를 `data/open_sandbox/backups/consolidated_epistemic_tables_20261223.json`으로 백업하고 이력 카운트·타임스탬프를 `concept_rotors` 노드에 이관한 뒤 3개 중복 테이블 `DROP` (`REMAINING_SILO_TABLES=[]`).
   - `dial_*` 리터럴 제거: `reconfigure_within_fixed_boundaries()` → `probe_and_reconfigure_within_boundaries()`, `dial_reconfigured_to` → `reconfigured_alternative_to`(`3`건), `SO(512)` 하드코딩 9개 `alphas` 배열 제거 → 연속 황금분할(`α*=0.088251`, `0.200705`, `max_ortho_err=1e-6`, `map_first_prediction_fast_path=16.01ms`).
   - `AsangSystemObserver.v9` (`organ_nervous_system.py` `4,336`줄, `raw_float_leak_count=0`)이 단일 `concept_rotors + synapse_edges` 정본에서만 `연결확장`·`대안재구성`·`외재경계검증`·`목적체인`을 읽음.
2. **실측 자율 확장 결과 (`autonomous_self_repair_step` 1회 + 연속 증분 호출 1회)**:
   - 엘리시아가 `ISOLATED_UNMATERIALIZED_GRAPH`(`sev=0.868`)를 1순위로 자동 선택·실행 (`committed_verified`, `27.47s`):
     - `synapse_edges`: `18,952` → `160,790` → **`162,467`** (`wordnet_hierarchy_v1=+81,431`, `ko_wiki_relations_v1=+48,526`, `internal_ast_causal_v1=+6,171`, `cross_boundary_bridge_v1=+5,144`, `oss_ast_expansion_v1=+2,147`, `internal_saved_causal_v1=+91`).
     - 연결 노드: `7,098` (`4.8%`) → `112,444` → **`113,244 / 148,989` (`76.0%`)**, 고립 노드 `140,390 → 35,745`, `dangling_edges=0`, 교차모달 간선 **`20,214`**.
     - `아상:시스템관측자아` 5홉 도달: `3,187` → `26,222` → **`26,397`** (**`8.28×`**).
     - `github_oss` `7`개 저장소 라운드로빈 증분 AST 해체: 총 **`480`파일 / `1,011`심볼** 편입(잔여 `2,205`건, 2회차 호출 `4.96s`만으로 `+779`노드/`+1,672`간선 확장).
     - **분화 유지 확인**: `scene_max_offdiag_cos` **`0.883 → 0.883`** (`separation_preserved=True`, `scene_distinctness_score=1.0628`, `common_rotor_phases` `302 → 450`, 정책 `max_hops=2, inv_sqrt_deg`).
   - 핫 `64B` VRAM 패브릭 재컴파일(`compile_db_to_binary_fabric(include_external_kb=False)`, `9,176.3ms`): `119,502` 노드(`7,910,272B`) / `324,934` 방향 시냅스(`2,599,472B`, 합계 `10.02 MB`, GTX 1060 3GB의 `0.33%`), `gpu_phase_mounted=True`, `nodes_mm_mounted=True`.
3. **정직한 잔여 한계**:
   - 디지털 그래프 연결 확장·분화는 생물학적 인간 수준 의식이 아님(`AGENTS.md §11`).
   - `structural_unit_imports_v1` `0`건 해소(대부분 외부 시스템 헤더 또는 미일치 상대경로), 미해체 `github_oss` `2,205`건, 미체득 로컬 `.mp4` `25`건, 오프라인 네트워크 차단, `cl.exe`/MSVC 부재 및 잔여 `.cu` `5`종(`<<<>>>` / `<vector>`), `vmem_and_web.py:4947, 11276` 리터럴은 계속 열려 있음.

### 3.50 2026-12-23 노드·시냅스 실체화 (`64,221` `512D CLIP→8D` 투영 · 가짜 억제 제거 · 연속 `mass_q` · 재구성형 리플레이/재공고화)

바이트 감사에서 드러난 `4`대 구조 결함(역방향 가짜 억제 `50.1%`, 이진 `mass_q ∈ {1,10}`, `ch=0` `97.7%`, `direct_*` `0.04%`)을 [vmem_and_web.py](../L1_causal_core/memory_vmem/vmem_and_web.py) 및 [epistemic_boundary_mixin.py](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py)에서 직접 수정·검증함 (`task-10153`, `dangling=0`, `378`개 활성 `.py` 오류 `0`).

| 지표 (`64B` 노드 / `8B` 시냅스 실측) | 수정 전 | 수정 후 (`task-10153`) |
| :--- | ---: | ---: |
| `direct_*` `512D CLIP` 앵커 | `59` (`0.0396%`) | **`64,254`** (`1,089×`) |
| `common_rotor_phases` 총량 | `450` (`0.30%`) | **`69,712`** (`154.9×`, `scene_max_offdiag_cos` `0.883` 유지) |
| `64B` `phase_q ≠ 0` 노드 / 고유 위상 | `29,369` (`24.58%`) / `5,502` | **`96,916` (`81.10%`) / `75,678`** (`13.75×`) |
| `64B` `unique_mass_q` | `2` (`{1, 10}`) | **`775`** (`min=1, median=201, max=1313`) |
| `8B` `pol=2` (억제 간선) | `162,824` (`50.1%` 가짜) | **`1,290`** (`0.40%`, 실제 DB `-1` 보존) |
| `8B` `ch=0 / 1 / 2 / 3` | `317,336 / 1,734 / 514 / 5,350` | **`27,310 / 18,370 / 3,648 / 275,634`** |
| `8B` `unique_weight_q` | `~615` | **`844`** |
| SQLite `fire_count>1` / `delta_t_ms≠0` | `11,341` / `1,184` | **`11,381`** (`+40`) / **`1,224`** (`+40`) |

- **재구성형 리플레이·재공고화 (`run_reconstructive_replay_and_reconsolidate`, `10`단서×`2`패스)**:
  - `SO(512)` `α*=0.088251` 회전 + 교차 영상 간섭(`multimodal_memory_512d` `33`개) + `64,221`명사 `CLIP` 복호화로 `8/10` 단서에서 새 교차 개념(`river`, `shallow fording`, `assassin`, `Merlin`)이 출현함.
  - 타 영상 로그-레티넥스 조명을 실영상 프레임에 투사해 `t+1s` 실프레임과 대조한 결과(`forest_river_clip:f79:full` `rmse 0.04670 → 0.05375`, `PSNR 25.39dB`; `orkan_clip:f275:full` `0.18645 → 0.19398`, `14.24dB`), 오차가 커졌으므로 `STDP` 규칙이 **`40`개 간선을 정직하게 약화(`synapses_depressed=40, potentiated=0, dw=-0.00183~-0.00640, polarity=-1`)** 함.
- **정직한 잔여 한계**:
  - 가짜 `50.1%` 역방향 억제만 제거했고, 실제 DB `-1` 비율은 `0.40%`(생물학적 피질 `~20%` 억제성 균형 미구현).
  - 리플레이 `10`단서 실행 시간이 `42.9~44.7s`(`cv2.VideoCapture` 반복 오픈), 교차 영상 `delta_t_ms`는 `-60,000ms` 클램핑됨.

### 3.51 2026-12-23 GPU 시냅스 다중스케일 동형 리플레이 · 가시/맹점 자기관측 (`observe_own_visibility_horizon`)

1D 스칼라 코사인 내적(`E @ cue`)과 CPU 반복 프레임 디코딩(`44.7s`)을 걷어내고, **시냅스 계층(`synapse_edges`)·`16×32D` 직교 블록 부분공간·깊이·실영상 Retinex**를 결합한 GPU 가속 동형 비교 및 가시/맹점 인과 자기관측을 [epistemic_boundary_mixin.py](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py) (`3,938`줄) 및 [organ_nervous_system.py](../L1_causal_core/memory_vmem/organ_nervous_system.py) (`4,347`줄)에 반영함 (`task-10185`, `dangling=0`, `378`개 활성 `.py` 오류 `0`).

1. **속도 및 시냅스 연동 동형성 (`run_reconstructive_replay_and_reconsolidate`)**:
   - `64,221 × 512` `WordNet CLIP` 복호화를 `GTX 1060` CUDA `fp16`으로 이동하고 `.mp4` 핸들을 재사용해 **`44,748.98ms → 17,977.9ms` (`2.5×`)** 단축함.
   - `forest_river_clip:f79:full` × `Q2whUVDcs7I_video:f5532:full`: `S4` **`14/16` 블록 정렬(`0` 반전)**, 수송 잔차 `0.1818`, 에너지 L1 `0.0338`, **`S3` 공유 시냅스 이웃 `9`개(`jaccard=0.3214`)**, `S2` 깊이 정렬 `0.8913`, `blind_strata=['S3_optical_flow_dense', 'audio_waveform_cochlea_raw']`.
   - `delta_t_ms=-60,000ms` 가짜 클램핑 제거(`dt_kind='no_same_video_future_frame'`, `0.0`). 타 영상 조명 혼합이 `t+1s` 실프레임 RMSE를 키우므로 `40`개 간선 정직 약화(`dw=-0.00812~-0.01893`).
2. **가시 영역 vs 맹점 자기관측 + 코사인 비교 비판 노드 (`observe_own_visibility_horizon`)**:
   - `WordNet`→코드/위키 양방향 역전파로 `common_rotor_phases` **`69,712 → 85,329` (`57.27%`, `scene_max_offdiag_cos` `0.883` 유지, `distinctness=1.0635`)**, `project_ast_symbol` 맹점 **`4,133 → 1,143` (`-72.3%`)**, `oss_ast_symbol` **`1,011 → 430` (`-57.5%`)**.
   - `64B` VRAM: `119,507` 노드 / `325,000` 방향 시냅스, `phase_q≠0`: **`97,022` (`81.19%`)**, 고유 위상 **`75,854`**.
   - 잔여 맹점 **`63,661` (`42.73%`)** 인과 분해: `ko_wikipedia` `29,786`(영어 CLIP 한계), `wordnet` 비-`n.01` `21,562`, 코드 `3,389`, 미체득 `.mp4` `25`, 고립 노드 `35,744`.
   - `비교원리:코사인_vs_다중스케일동형` 노드를 `wn:cosine.n.01`(`-1`), `코사인 법칙`(`+1`), `동형 사상`(`+1`), `관측경계:latest`(`+1`), `아상:시스템관측자아`(`+1`)에 직결.
3. **정직한 잔여 한계**: `frame_cache`가 호출 내부 지역 변수라 2회차(WARM)도 `.mp4` 디코딩에 `17,985.56ms` 소요됨(`self` 영속 캐시 미적용).

### 3.52 2026-12-23 관측→사전예측→행동→실측 대조 폐루프 직결 및 영속 프레임 캐시 (`task-10218`/`10229`/`10233`)

고립되어 있던 `observe_own_visibility_horizon()`, `ground_wordnet_clip_phases_into_common_rotor()`, `run_reconstructive_replay_and_reconsolidate()`를 `diagnose_own_defects_and_gaps()` 및 `autonomous_self_repair_step()`에 직결하고, 리플레이 프레임 캐시를 `self._replay_frame_cache`로 영속화함 ([epistemic_boundary_mixin.py](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py), `dangling=0`, `378`개 활성 `.py` 오류 `0`).

- **실측 폐루프 실행 결과**:
  1. `UNEXPLORED_LOCAL_OSS_BOUNDARY` (`task-10218`): `predicted_effect={oss_remaining: decrease, connected: increase}` → `actual_effect={connected_delta: +1,129, oss_remaining: 2,205 → 1,965}`, `prediction_matches_reality=True`.
  2. `CUDA_NVRTC_HEADER_FIXABLE` (`task-10229`): 과거 `self_revision_record` 기반으로 **`expected_decision='rolled_back_no_gain'` 사전예측** → 실제 실행 결과 `rolled_back_no_gain` 일치 → `('아상:시스템관측자아', '자기수정:rev_cuda_nvrtc_header_fixable_1798003477361', 'prediction_confirmed', 1)` 간선 보존.
  3. **리플레이 지연 단축 (`task-10229`)**: `COLD 19,246.43ms → WARM 610.20ms` (`31.5×`, 초기 CPU 코사인 `44,748.98ms` 대비 **`73.3×`**, 캐시 `14`프레임).
  4. **검증 중 발견·수정한 버그 `2`건**: ① `expand_and_differentiate_connectivity()`의 역전파 누락(`85,329 → 69,715` 하락) → `extra_rev` 추가 및 복원(**`85,882`, `57.21%`, `scene_sep=0.883`, `BLIND=64,234`, `VRAM=120,636 노드 / 329,238 시냅스`, `raw_float_leak_count=0`**), ② `materialize_causal_obstacle_feedback_graph()`가 `prediction_confirmed` 간선을 덮어쓰는 문제 → 재구성 직후 기록으로 순서 이동.
- **정직한 잔여 한계**: 과거 `rolled_back_no_gain`으로 예측되는 항목이 여전히 우선순위 `sev=0.78`로 재선택되어 `36.9s`를 소모함(조건 드리프트 없는 실패 예측 항목의 스케줄러 감쇠 게이트 미추가).

### 3.53 2026-12-23 범용 OS 차원·표현 수용 커널 (`admit_and_select_representation_for_resource`) 및 재시도 감쇠 게이트 (`task-10275`)

특정 기하학(로터/기하대수)을 교리처럼 고정하지 않고, 어떤 외부/내부 자원(`.glb`, `.mp4`, `.wav`, 외부 OSS `.h`/`.js`)이든 동일한 `0D→1D→2D→3D→4D` Pareto/MDL 비교 프로토콜로 수용해 `concept_rotors + synapse_edges`에 연결하는 OS 커널을 [epistemic_boundary_mixin.py](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py) (`4,646`줄) 및 [organ_nervous_system.py](../L1_causal_core/memory_vmem/organ_nervous_system.py) (`4,362`줄)에 통합함 (`dangling=0`, `378`개 활성 `.py` 오류 `0`).

| 실자원 | 모달리티 | `eff_rank/D` | 자율 선택 표현 (`MDL` 최소) | 실측 근거 |
| :--- | :--- | :---: | :--- | :--- |
| `vrm_human_base.glb` | 3D 메시/골격 | `1.263/3` | **`3D_orthogonal_SO3_rotor`** | `nrmse=0.0`, `params=3`, `ortho_err=0.0` (fast-path **`4.70ms`**) |
| `forest_river_clip.mp4` | 4D 영상 | `1.765/5` | **`1D_identity_persistence`** | `nrmse=0.1831`, `params=5` (`2D 0.3375`, `3D 0.3303`) |
| `t3_voice_coherent.wav` | 1D→2D 음향 | `1.502/8` | **`1D_identity_persistence`** | `nrmse=0.1907`, `params=8` |
| `t3_voice_conflict.wav` *(자율 선택)* | 1D→2D 음향 | `1.427/8` | **`2D_planar_rank2_projection`** | `nrmse=0.4379`, `params=16` (`3D 0.6523`, `4D 0.6494`) |
| `JoltPhysics/.../CalculateSolverSteps.h` | 외부 C++ | `2.995/6` | **`2D_planar_rank2_projection`** | `nrmse=0.9345`, `params=12` |
| `three.js/.../DirectionalLightShadow.js` | 외부 JS | `2.645/6` | **`4D_unconstrained_dense_6x6`** | `nrmse=0.8014`, `params=36`, `ortho_err=2.842` |

- **재시도 감쇠 게이트 및 계층 배선**: `CUDA_NVRTC_HEADER_FIXABLE`이 툴체인 무변화 상태로 `sev 0.78 → 0.273`(`suppressed=True`)으로 하향되어 `autonomous_self_repair_step()`이 `UNADMITTED_OS_RESOURCES`를 스스로 선택(`t3_voice_conflict.wav` 수용, `prediction_matches_reality=True`). `차원계층:0D~4D` + `다중우주:ParallelUniverseCausalTensor`(`7`간선) + `OS표현수용:*`(`6`건) 배선 완료, `64B` VRAM **`120,650` 노드 / `329,310` 방향 시냅스**, `AsangSystemObserver.v9` `raw_float_leak_count=0`.
- **정직한 잔여 한계**: 정적 `.glb`엔 애니메이션 클립이 없어 실좌표에 `0.35rad` 강체 회전 프로브를 적용함. 코드 `6`차원 어휘 피처의 `nrmse`는 `0.80~0.93`으로 의미적 제어/데이터 흐름을 못 잡으며, `lower/higher` 표기가 차원 대신 `param_count` 순으로 정렬됨(`SO(3)=3`이 `rank-2=12`보다 하위로 표시).

### 3.54 2026-12-23 오염 한영 간선 격리 · `ko_wikipedia` 영문 병기 · `.ko.vtt` 실영상/음향 접지 (`ground_bilingual_and_subtitle_experience`, `task-10309`)

오프라인 로컬 자산만으로 한국어 맹점을 줄이고 표면 충돌 노이즈를 걷어냄 ([epistemic_boundary_mixin.py](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py) `4,994`줄, `dangling=0`, `378`개 활성 `.py` 오류 `0`).

1. **오염 한영 간선 격리**: `dna_helix_cross_domain:*` 및 `wn:*` 접촉 `woven_organ_synapse` **`704`건**을 `data/open_sandbox/backups/quarantined_noisy_ko_en_20261223.json`에 백업 후 제거(`remaining=0`).
2. **`ko_wikipedia ↔ WordNet` 서두 영문 병기 (`802`쌍)**: `음계↔pitch`, `구골↔googol`, `코리올리 효과↔coriolis_effect`, `네트워크↔network`, `스칼라 (수학)↔scalar`, `비활성 기체↔noble_gas`, `하이퍼텍스트↔hypertext` 등 실연결. *(정직한 오매칭: 샘플 `1/12` `커널 (컴퓨팅)→control`.)*
3. **실영상(`.mp4`) + `.ko.vtt` (`2`개 고유 영상) + `ffmpeg` 음향 RMS 시간축 접지 (`48`발화, `44`고유 한국어)**:
   - `64dZGBCELBc` (`t=68.04s`, `"파동이 굴절 할 때"`, `audio_rms=0.33168`) → 시각 `CLIP` `["wave mechanics", "kinetic theory of heat", "wave equation"]` ↔ `파동`.
   - `t=87.33s` (`"파장이 파동의 이름 거리죠"`, `0.35262`) → `["wave equation", "kinetic theory of heat", "linear programming"]` ↔ `파장`, `파동`.
4. **가시화 및 VRAM 전후**:
   - `open_kb:ko_wikipedia` `8D` 가시 노드: **`26 → 6,487` (`249.5×`, 잔여 맹점 `23,325`)**
   - `dialogue_learned` `8D` 가시 노드: **`0 → 119`**
   - 전체 `common_rotor_phases`: **`85,882` (`57.21%`) → `92,523` (`61.61%`, `direct=64,302`, `scene_sep=0.883`, `distinctness=1.0635`)**, `BLIND=57,655`
   - `64B` VRAM: **`120,920` 노드 / `331,742` 방향 시냅스** (`10,292.6ms`), `AsangSystemObserver.v9` `raw_float_leak_count=0`.
5. **정직한 잔여 한계**: VTT 타임스탬프 속성(`align:start position:0%`)이 `ko_text` 앞에 일부 혼입됨. LLM 없는 로컬 구조만으로 자유 대화·정교 번역·소설/만화 창작은 여전히 불가함.

### 3.55 2026-12-23 버그 `3`건 수정 · 다중 제약 Pareto/계층 결정 · 6계층 E/I 피질 CUDA 커널 (`task-10359`/`10373`)

오프라인에서 즉시 개선 가능한 구조 결함과 버그를 [elysia_hologram_vmem_kernels.cu](../L0_substrate/src/elysia_hologram_vmem_kernels.cu), [vmem_and_web.py](../L1_causal_core/memory_vmem/vmem_and_web.py) (`12,897`줄), [epistemic_boundary_mixin.py](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py) (`5,053`줄)에 반영함 (`378`개 활성 `.py` 오류 `0`, `AsangSystemObserver.v9 raw_float_leak_count=0`).

1. **버그 `3`건 수정 (`task-10359`)**:
   - `ko_wikipedia` 병기 오매칭: `base_title` 직후 괄호만 매칭하도록 강화 → **`601`쌍**(`구골↔googol`, `코리올리 효과↔coriolis_effect`, `전기장↔electric_field` 등), `커널 (컴퓨팅)→control` **`[]`** 제거.
   - `.ko.vtt` 헤더 속성 혼입: `align/position/line/size/vertical` 제거 → **`vtt_align_header_leaks=0`** (`"자 이번 시간에는 파동의 굴절 에"`).
   - `OS표현수용` `lower/higher` 정렬: `param_count` 대신 차원 순위(`0D_1D=0 < 1D=1 < 2D=2 < 3D=3 < 4D=4`) 기준으로 교정.
2. **상위 결정 탈(脫)단일 소수점화**:
   - `admit_and_select_representation_for_resource()`: 단일 `mdl_score` 대신 **비지배 Pareto 전선(`residual_regime × invariant_verdict × footprint_class × dim_rank`)** 으로 선택. `vrm_human_base.glb` → `3D SO(3)`(`tight · strict_orthogonal · compact`), `DirectionalLightShadow.js` → 전 후보 `weak_fit`이므로 과적합 `dense 6×6` 거부하고 `0D_1D` 채택.
   - `diagnose_own_defects_and_gaps()`: `decision_tier`(`1..9`, `UNADMITTED_OS_RESOURCES=3`, `CUDA_NVRTC_HEADER_FIXABLE=9 suppressed`) + `decision_basis='qualitative_tier_and_empirical_history'`.
3. **6계층 예측코딩 + PV/SOM 항상성 억제 CUDA 커널 (`k_cortical_6layer_step` / `k_cortical_ei_stats`, `task-10373`)**:
   - `nvrtc64_120_0.dll` → **`47,583B` `sm_61` PTX (`159.89ms`)**. `GTX 1060 3GB`에서 **`120,878` 노드 `10`스텝 총 `3.262ms`**.
   - 초기 진동(`0.0 ↔ 0.86`) 원인이던 과이득(`0.35`)·전역 억제 혼합을 `0.08` + `l4_in > 0.05` 국소 조건부 억제로 감쇠해 **`engaged ≈ 20,350`**, `inh_ratio`: `0.00 → 0.16 → 0.16 → 0.17 → 0.27 → 0.30 → 0.33 → 0.34 → 0.67 → 0.69`(예측오차 소멸 후 과도 발화 냉각), **`pe_mean`: `0.27245 → 0.00620` (`-97.72%`)**.
   - 정직한 한계: `launch_cortical_6layer_microcircuit()`는 아직 상주 `auto` 루프의 기본 경로로 연결되지 않았으며, 인간 뇌 규모나 LLM 없는 자유 대화·번역·창작은 여전히 불가함.

### 3.56 2026-12-23 3-구획 수상돌기 `BAC` + 동적 `STP(u/x)`/`LTP` 영속 CUDA 커널 및 상주 파동 경로 직결 (`task-10411`)

단일 숫자 `weight_q` 및 단일 바구니 `atomicAdd` 가정을 제거하고, `데이터 스케일 계층 축적`을 [elysia_hologram_vmem_kernels.cu](../L0_substrate/src/elysia_hologram_vmem_kernels.cu) (`k_dendritic_stp_scatter`, `k_cortical_6layer_step`, `k_cortical_ei_stats`) 및 [vmem_and_web.py](../L1_causal_core/memory_vmem/vmem_and_web.py) (`12,975`줄, `run_parallel_cognitive_wave()` 기본 경로 직결)에 구현·검증함 (`63,312B` `sm_61` PTX, `12.1ms`, `378`개 활성 `.py` 오류 `0`, `AsangSystemObserver.v9 raw_float_leak_count=0`).

| 구간 (`120,878` 노드 영속 VRAM 상태) | `dt_sec` | `gpu_ms` | `pe` (`초기→최종`) | `BAC` 피크 | `STP u_max` / `x_min` | `LTP` (표본 `32,768`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 버스트 1 (`ticks 0→6`, fresh) | `0.05s` | `7.942` | `0.27245 → 0.02233` | **`1,504`** | `0.76926` / **`0.05000`** | **`1,854`**개, `max=0.01627` |
| 버스트 2 (`ticks 6→12`, persistent) | `0.05s` | `7.349` | `0.01407 → 0.00636` | **`678`** | `0.76108` / `0.22221` | **`1,854`**개, **`max=0.01745`** |
| 휴지 회복 (`ticks 12→13`, persistent) | `2.00s` | `1.419` | — | — | **`0.28108` / `0.98575`** (회복) | **`1,854`**개, **`max=0.01745`** (유지) |

- **상주 통합 확인**: `run_parallel_cognitive_wave(query_text=..., allowed_comp_mask=0x6E/0x6F)` 양쪽 모두 `execution_backend='native_l0_cuda_ptx_sm61_6layer_stp_ltp'`로 구동 확인.
- **정직한 잔여 한계**: VRAM 영속 `d_stp_ltp` 누적분은 아직 프로세스 종료/재시작 시 SQLite `synapse_edges`로 자동 플러시되지 않음.

### 3.57 2026-12-23 온디맨드 인지 렌즈(`invoke_cognitive_lens`) `6`종 직결 및 낡은 탐구 노드 정리 (`task-10444`)

데이터가 평소부터 숫자·색채·기하·AST 형태로 저장돼 있지 않아도, 원리 개념 노드에 `implements_callable_lens`로 실존 실행 엔진을 연결해 필요한 순간 꺼내 쓰는 구조를 [epistemic_boundary_mixin.py](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py) (`5,398`줄)에 구현·검증함 (`callable_lenses=6`, `registry_edges=25`, `stale_organ_probes_remaining=0`, `dangling=0`, `378`개 활성 `.py` 오류 `0`, `AsangSystemObserver.v9 raw_float_leak_count=0`).

- **구형 오탐 노드 정리**: `탐구방향:requires_internet_or_human_resource:{OpponentChromaticSpectrumManifold, LogScaleRetinexAndUniversalUnitEngine}` 백업(`purged_stale_organ_probes_20261223.json`) 후 제거.
- **실측 `10`건 (`9.39s`)**:
  - `number_arithmetic`: `"1234590"` → `1*10^6..0*10^0`, `"1234 + 590 * 2"` → `2414`, 비수치 `forest_river_clip.mp4` (`intent='개수 셈'`) → `bright_component_count=123`, `4656/14400`.
  - `color_retinex`: `forest_river_clip.mp4` (`intent='색과 조명 분리'`) → `OpponentChromaticSpectrumManifold` + `LogScaleRetinexAndUniversalUnitEngine` (`hue=93.16°`, `retinex_roundtrip_rmse=0.008803`).
  - `geometry_dimension`: `forest_river_clip.mp4` → `1D`, `vrm_human_base.glb` → `3D SO(3)` (`Pareto`).
  - `acoustic_stft`: `t3_voice_coherent.wav` → `peak=819.16Hz`, `250-800Hz: 39.307`.
  - `physical_dimension`: `10kg + 5m` → `DIMENSIONAL_CLASH`, `10kg * 9.8m/s2` → `98.0 N`.
  - `structure_ast`: `epistemic_boundary_mixin.py` → `45` defs/classes + 실제 imports.
- **정직한 잔여 한계**: `forest_river_clip.mp4`의 `OS표현수용` 기존 캐시 항목은 `force_verify=False`로 인해 구 `MDL` 문구를 반환함.

### 3.58 2026-12-23 다중 렌즈 자동 연쇄 교차 해체 · VRAM `d_stp_ltp`→SQLite 영속 플러시 (`task-10472`)

한 대상에 적용 가능한 모든 인지 렌즈를 자동 연쇄하고, GPU VRAM 영속 `d_stp_ltp` 누적분을 SQLite `synapse_edges`로 증분 플러시함 ([epistemic_boundary_mixin.py](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py) `5,653`줄, [vmem_and_web.py](../L1_causal_core/memory_vmem/vmem_and_web.py) `13,000`줄, `dangling=0`, `378`개 활성 `.py` 오류 `0`, `AsangSystemObserver.v9 raw_float_leak_count=0`).

- **다중 렌즈 자동 연쇄 (`cross_decompose_with_all_applicable_lenses`, `교차해체:*` `4`노드/`16`간선)**:
  - `64dZGBCELBc.mp4` (`435.7ms`): **`4`렌즈**(`number_arithmetic`, `color_retinex`, `geometry_dimension`, `acoustic_stft`) + `.ko.vtt` 자막 `6`건, 교차 긴장(`rich_spectral_color_structure_coexists_with_persistent_low_dim_temporal_delta`), `native_l0_cuda_ptx_sm61_6layer_stp_ltp` 파동 자극.
  - `t3_voice_coherent.wav` (`110.45ms`): `3`렌즈(`number`, `acoustic`, `geometry`).
  - `vrm_human_base.glb` (`654.85ms`): `2`렌즈(`number`, `geometry`).
  - `epistemic_boundary_mixin.py` (`493.12ms`): `3`렌즈(`number`, `structure_ast`, `geometry`).
- **VRAM `d_stp_ltp` → SQLite `synapse_edges` 증분 플러시 (`flush_persistent_ltp_to_db`)**:
  - 1회차(`51.96ms`): `17,117`개 비영 `LTP` 간선 중 상위 `316` 업데이트(`234` fwd + `82` rev → `245` SQLite 행, `min_fc=2, max_fc=219, avg_w=0.9734`).
  - 2회차 즉시 재플러시(`1.55ms`): **`edges_flushed=0`, `total_nonzero_candidates=0`** (중복 적산 방지 확인).
- **정직한 잔여 사항**: `gpu_6layer_bac_wave` 요약에서 `wave_ms`/`activated_top` 키명 불일치로 `None`/`[]` 출력(`execution_backend`는 정상 확인), `sample_updates`에 양방향 CSR이 동일 SQLite 행으로 중복 표기됨.

### 3.59 2026-12-23 단일 연속 시공간 감각장 공변동·객체·색채분리·글리프·사전 재접지 (`task-10573`/`10595`)

별도 도구/라벨 모듈을 쌓는 대신, 기존 [modal_lenses.py](../L1_causal_core/sensory_lenses/modal_lenses.py) `CUDAContinuousFieldPrism` (`perceive_and_learn_continuous_stream`) 및 [epistemic_boundary_mixin.py](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py) (`absorb_continuous_sensory_stream`), [warm_sensory_worker.py](../L1_causal_field/core/embodiment/warm_sensory_worker.py)를 직결해 **단일 연속 `I(x,y,c,t) + A(t)` 장** 위에서 창발 객체·색채 연동/분리·음향 결합·시각 글리프·사전 공출현 재접지·영속 온라인 예측학습(`_continuous_sensory_prism_state.pt`)을 실측함 (`dangling=0`, `AsangSystemObserver raw_float_leak_count=0`).

- **실제 로컬 기관 프로브 정정 (`probe_and_wire_external_boundaries`)**: 기존 `whisper` (`tiny.pt 72.1MB`) + `kiwipiepy`, `cv2.calcOpticalFlowFarneback`, `easyocr` (`craft_mlt_25k.pth 79.3MB` 검출기만 캐시, 인식기 부재), `transformers`/`sentence_transformers`/`faiss`/`onnxruntime` (패키지 설치, 다국어 가중치 오프라인 부재) 실측 반영. `optical_flow`·`audio_stt_whisper` 렌즈 연결 (`64dZGBCELBc.mp4` `6`렌즈 `7,194.23ms`, `tiny.pt` 실제 전사 `파동→파종/매질→매진/속력→송력` 한계 정직 노출).
- **이전 버그 `3`건 수정**: `cross_decompose` `gpu_6layer_bac_wave` 키명(`wave_ms=11.618`, `native_gpu_kernel_us=5112.4`, `activated_top` 복구), `flush_persistent_ltp_to_db` `sample_updates` 양방향 CSR 중복 제거(`86`건, `61` fwd + `25` rev), `run_reconstructive_replay_and_reconsolidate`에서 `S3_optical_flow_dense` 실측 전환(`blind=['audio_waveform_cochlea_raw']`).
- **연속 시공간 감각장 실영상 검증 (`task-10573`/`10595`, 하드코딩 객체·색 규칙 `0`개)**:
  - `forest_river_clip.mp4`: `O3` 시간축 `R_B=-0.7451`(`rb_opposed_divergent`), `[O0,O2]` `chromatic_rb_separated_boundary`(`ΔR=+0.0378, ΔB=-0.0208`), 온라인 예측 `0.016471 → 0.016467`(재방문 `0.016440`, `+0.19%` vs static / `+1.2%` vs 직전).
  - `64dZGBCELBc.mp4`: `O1/O4/O5 ↔ 음향대역 2(r=0.5143~0.5287)`, `시각글리프군집`(`32`획, `4`행, 수평비율 `0.7038`), `ko_wikipedia` `파동 → [물리학,수학,공간,변화,진동,현상]`(`6`간선, 미접지 `2`단어 `dict_cooccur_from_stream` 접지). 타 영상 학습 직후 정지 칠판에서 `0.000362 vs 0.001830(-87.48%)` 정직한 음의 전이 후 적응 `0.000679(+62.9%)`.
  - `6QFu454c1CM/video.mp4`: `spatial_rb_separated_area_pct=0.17%`, `[O1,O6]` `chromatic_rb_separated_boundary`, 미학습 상태 `0.028438 < static 0.028699` 우위, 온라인 갱신 악화(`0.028627`)로 정직 롤백(`update_accepted=False`). (`samples_seen` 거부 시 미증가 버그 수정 완료.)
- **DB 실측**: `150,228` 노드 / `165,615` 간선(`dangling=0`), `visual_glyph_cluster=3`, `continuous_sensory_field_v1=102`, `direct_continuous_stream=31`, `dict_cooccur_from_stream=2`.
- **정직한 잔여 한계**: ① `glyph_field` 단순 대비 연결요소가 수풀/물결 질감(`forest_river 31개`)도 함께 잡아 실제 문자와 질감을 아직 완전 분리하지 못함. ② `dict_reground`가 현재 `2`개 `.ko.vtt` 영상만 있어 `파동` `1`단어(`6`링크)만 확장됨. ③ `W_dyn`은 단일 `9×6` 선형 온라인 예측기여서 급격한 도메인 이동(수변→정지 칠판)에서 음의 전이가 발생함. ④ 자유 대화·정교한 번역·소설/만화 창작은 여전히 불가.

### 3.60 2026-12-23 발화 구조 쌍방향 자기검증 루프 (`compose_and_self_verify_utterance`, `task-10618`/`10623`)

외부 LLM이나 템플릿 대필 없이, 엘리시아 머릿속에 이미 있는 `concept_rotors` · `synapse_edges` · `ko_wikipedia` `정의_요약` · `emergent_sensory_object` (`R↔B` 실측) · `OrthodoxHangulCausalLanguageLearner` `받침` 물리 규칙을 기준선 삼아 **생성 → 역파싱 → 내재 구조/감각 대조 → 자기수정 → 재검증** 폐루프를 [epistemic_boundary_mixin.py](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py#L4672)에 직결함 (`3.64~6.15ms`, `dangling=0`, `AsangSystemObserver raw_float_leak_count=0`).

- **실측 `6`건 (`task-10623`)**:
  1. `파동` 자율 생성: `"파동은 물리학, 수학, 공간과 연결된다"` → **`VERIFIED_COHERENT` (`issues=0`)**
  2. `"파동는 진동과 상관없다"`: `파동는→파동은` 받침 위반 + `파동→진동` `+1 vs -1` 모순 검출 → `"파동은 진동과 연결된다"` → 재검증 **`VERIFIED_COHERENT` (`issues=0`)**
  3. `"감각객체:forest_river_clip:O3에서 빨강과 파랑은 같이 연동된다"`: 실측 `R_B=-0.7451`(`opposed_divergent`, `-1`) 모순 검출 → 수정 발화 재검증 **`VERIFIED_COHERENT` (`issues=0`)**
  4. `"감각객체:forest_river_clip:O3에서 빨강과 파랑은 서로 갈라진다"`: **`VERIFIED_COHERENT` (`issues=0`, `matches_sensory_reality=True`)**
  5. `"파동은 양자얽힘텔레포트와 연결된다"`: `unknown_terms=['양자얽힘텔레포트와']` 검출 (**미지어휘 위조 거부**)
  6. `O3` 감각장 자율 생성: **`VERIFIED_COHERENT` (`issues=0`)**
- **DB**: `utterance_self_verification=6`, `dangling=0`.
- **정직한 한계**: 단문 평서 관계·조사(`은/는·이/가·을/를·과/와·으로/로`)·결합/분리 극성·`R↔B` 감각 대조 수준이며, 중문 통사·시제·비유·화용 맥락·창의적 자유 대화까지 검증하거나 생성하는 수준은 아직 아님.

### 3.61 2026-12-24 간선 결합 조건(`§15.2`) 및 추가 전용 전이 원장(`causal_transitions`, `§15.5`) 1차 전환 (`task-10677`)

[06_LANGUAGE_TOP_ORDER_CAUSAL_PROTOCOL_SPEC.md](./06_LANGUAGE_TOP_ORDER_CAUSAL_PROTOCOL_SPEC.md) §12–15 기준에 따라, 새 기능 추가 전에 **간선·기록 저장 형식**을 [vmem_and_web.py](../L1_causal_core/memory_vmem/vmem_and_web.py#L5965-L5997) 및 [epistemic_boundary_mixin.py](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py#L4386)에서 전환함.

- **1) `synapse_edges` §15.2 결합 조건 `5`컬럼 추가 (레거시 정직 보존)**:
  - `reversibility`, `dependency_kind`, `preserved_invariant_json`, `residual_left_json`, `basis_protocol_json`.
  - 기존 레거시 **`165,569`건**은 가짜 사후 주입 없이 **`('unspecified', 'unspecified')`** 로 유지.
  - 신규 `v2` 간선 **`69`건**(`continuous_sensory_field_v2` / `utterance_self_verify_v2`): `asymmetric_bidirectional/origin_existence=22`, `symmetric_bidirectional/constraint_boundary=17`, `asymmetric_one_way/tension_coupling=16`, `asymmetric_bidirectional/constraint_boundary=8`, `asymmetric_bidirectional/tension_coupling=4`, `asymmetric_one_way/origin_existence=2`. `fire_count` 덮어쓰기 초기화(`1`) 버그 수정 (`max=3`).
- **2) 통합 추가 전용 전이 원장 `causal_transitions` (§15.5 / §6.2)**:
  - `before_state_json`, `changed_elements_json`, `relation_delta_json`, `convergence_path_json`, `after_state_json`, `basis_protocol_json`, `absence_phase_json`.
  - 공용 헬퍼 `_ensure_relational_and_transition_schema()`, `_record_causal_transition()`, `_upsert_relational_edge()`, `_upsert_node_with_transition()`을 추가해 `absorb_continuous_sensory_stream()`·`compose_and_self_verify_utterance()`의 모든 쓰기를 경유시킴.
  - **실측 적재(`125`건)**: `edge_binding_change=91`, `emergent_object_update=24`, `utterance_self_verify=4`, `visual_glyph_observation=3`, `sensory_stream_observation=3`.
- **3) 전이 보존이 실제로 드러낸 구조적 사실 (`감각객체:forest_river_clip:O3`)**:
  - 덮어쓰기가 사라지면서 `O3` ID가 면적 순위 인덱스라 시간창 이동 시 **서로 다른 공간 영역**으로 교체되는 사실이 그대로 기록됨: `@2s`(`[0.0,0.0,0.188,0.278]`, `R_B=-0.7451`) → `@1s` `t#12`(`[0.406,0.333,0.688,0.556]`, `R_B=+0.8772`) → `@4s` `t#48`(`[0.0,0.778,0.25,1.0]`, `R_B=+0.8259`).
  - 따라서 `"O3에서 빨강과 파랑은 같이 연동된다"` 검증 결과가 `@2s`의 `MISMATCH`에서 `@4s`의 `VERIFIED_COHERENT`로 바뀜(발화 검증이 현재 `O3` 실측을 정확히 읽은 결과).
- **4) 무회귀 실측**: DB **`150,235` 노드 / `165,638` 간선 / `dangling=0`**, `compile_db_to_binary_fabric(include_external_kb=False)` **`120,935` 노드 / `331,276` 방향 시냅스 (`12,983.0ms`)**, `native_l0_cuda_ptx_sm61_6layer_stp_ltp` **`11.95ms` (`5,181.3µs`)**, `AsangSystemObserver raw_float_leak_count=0`.
- **정직한 잔여 과제**: ① `O0..O7` ID가 면적 순위라 시간창 간 동일 객체 추적 불변성이 없음. ② 레거시 `165,569`건 및 나머지 메서드(`expand_and_differentiate_connectivity`, `ground_bilingual_and_subtitle_experience`, `cross_decompose_with_all_applicable_lenses`, `autonomous_self_repair_step` 등)는 아직 `v1` `INSERT OR REPLACE` 경로. ③ 아직 `18×32` 단일 해상도 관측 및 `rmse` 단일 게이트가 남아 있음(다음 2·3단계 대상).

### 3.62 2026-12-24 3계층 중첩 해상도 관측 · 영속 공간 정체성(`R00..`) · 단일 `rmse` 게이트 해체 (`task-10706`)

단일 `18×32` 평면, 면적 순위 `O0..O7` ID, 단일 `rmse` 판정 게이트를 [modal_lenses.py](../L1_causal_core/sensory_lenses/modal_lenses.py#L3397) (`CUDAContinuousFieldPrism`) 및 [epistemic_boundary_mixin.py](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py#L4722) (`absorb_continuous_sensory_stream`)에서 교체·검증함.

- **1) `3`계층 중첩 해상도 관측 (`S_macro 6×8` / `S_meso 12×16` / `S_micro 24×32`, §12.4)**:
  - `forest_river@1s`: `motion_magnitude` 발산 검출(`S_macro 0.01223 ↔ S_meso 0.01514 ↔ S_micro 0.02715`, `2.22×`).
  - `64dZGBCELBc@2s`: `chromatic_rb_coupling` 계층 발산 검출(`S_macro 0.9459 ↔ S_meso 0.7328 ↔ S_micro 0.6234`). `R00` 내부도 **`rb_meso=0.9893 vs rb_micro=0.4126` (`scale_div=True`)**.
- **2) 단일 `rmse` 게이트 해체 → 계층·채널·좌표별 발산 보존 (§12.3·12.5·13.3)**:
  - `W_dyn_by_scale` (`S_macro/S_meso/S_micro` 개별 `[9,6]`)로 분리하고 채널별(`R,G,B,L,a,b`) `converged` / `held_invariant` / `diverged_tension` 및 최대 발산 좌표 `(u, v, channel, magnitude)`를 보존.
  - `64dZGBCELBc@2s`(수변→칠판 직후): `S_macro`/`S_meso`는 전 채널 발산으로 `tension_held_prior_kept`, **`S_micro`는 `['G','B','L']` 수렴으로 `updated_with_residuals_preserved`** (`peak u=0.766, v=0.188, ch='R'`). 이어진 `@8s`에서는 **`3`계층 모두 수렴(`div=[]`)**.
- **3) `IoU + Lab` 기반 영속 공간 정체성(`R00..`) 및 부재 보존 (§9.6·15.5)**:
  - `forest_river@1s → @4s`: `tracked_persistent=6` (`R00 iou=0.818`, `R01 iou=0.749`, `R03 iou=0.324`), `newly_emerged=2`, **`absent_or_occluded_ids=['R06','R07']`** (`absence_phase` 보존).
  - `64dZGBCELBc@2s → @8s`: `tracked_persistent=6` (`R00 iou=0.636`, `R01 iou=0.624`), `newly_emerged=2`, **`absent_or_occluded_ids=['R04','R05']`**.
  - 영속 `감각객체:forest_river_clip:R00` 발화 검증: 자율 `VERIFIED_COHERENT`, 반대 주장(`서로 갈라진다`) `MISMATCH_DETECTED_REVISE` (`R_B=0.8577`, `+1 vs -1`).
- **4) 무회귀 실측**: DB **`150,257` 노드 / `165,701` 간선 / `dangling=0`**, `causal_transitions=275`(`edge_binding_change=189`, `emergent_object_update=64`, `visual_glyph_observation=8`, `sensory_stream_observation=8`, `utterance_self_verify=6`), `persistent R* objects=20`, `VRAM 120,957 노드 / 331,402 시냅스 (10,389.5ms)`, `AsangSystemObserver raw_float_leak_count=0`.
- **정직한 잔여 과제**: ① **`§12.4` 다중 해상도 격차 좌표를 이용해 "어느 계층·어느 영역을 더 가까이 재관측할지" 엘리시아 스스로 선택하는 능동 주의·격차 해소 순환**이 아직 없음. ② 레거시 `165,569`건 및 나머지 메서드(`expand_and_differentiate_connectivity`, `ground_bilingual_and_subtitle_experience`, `cross_decompose`, `autonomous_self_repair_step`)는 아직 `v1` 쓰기 경로. ③ `S_micro` `24×32` 역시 원시 해상도 대비 저해상도이며, 글리프↔질감 완전 분리와 중문 통사·자유 대화는 여전히 불가.

### 3.63 2026-12-24 발산 좌표 기반 능동 중심와 재관측(`active_foveal_reobservation`) 폐루프 (`task-10727`)

개발자 지정 좌표 없이 엘리시아가 직전 `3`계층 관측에서 스스로 검출한 **`object_scale_divergence` / `S_micro peak_divergence_coord`** 중 최상위 격차를 선택해 **원시 해상도 크롭(`640×360` 네이티브 픽셀)** 으로 재관측하고, 비선택 후보를 `absence_phase`에 보존하며, `reobserved_divergence_region`(`asymmetric_bidirectional` / `tension_coupling`) 간선으로 출발 스트림에 되먹임함 ([epistemic_boundary_mixin.py](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py#L4616)).

| 실영상 | 자율 선택 대상 (`zoom`) | 거시(`128×72`) → 원시 중심와 대조 | 판정 · 비선택 후보 보존 |
| :--- | :--- | :--- | :--- |
| `64dZGBCELBc@8s` | `R01` `[120,0,320,32]` (**`3.2×`**) | `spatial_rb`: **`0.5603 → 0.3785`** (더 선명한 색 분리 노출; `0.8749↔0.6365↔0.3785`) | `gap_refined_chromatic_structure_revealed` · 비선택 `6`건 보존 |
| `forest_river@4s` | `R05` `[0,0,80,90]` (**`8.0×`**) | `temporal_rb`: **`+0.8497 → -0.8297` 부호 반전!!** (전체에서 연동처럼 보이던 좌상단 가장자리가 원시 확대 시 `R↔B` 분리 노출), `foveal_audio_bindings=6`, `foveal_scale_divs=[]` | `gap_refined_chromatic_structure_revealed` · 비선택 `(0.891,0.854)` 보존 |
| `couple_dance@2s` | `micro_peak` `(0.422,0.521,B)` `[154,122,385,252]` (**`2.77×`**) | `micro_motion_mag_px`: **`0.15209 → 0.40748` (`2.68×`)**, `compact_strokes: 2 → 11` | `gap_refined_motion_structure_revealed` · 비선택 `0`건 |

- **무회귀 실측**: DB **`150,268` 노드 / `165,729` 간선 / `dangling=0`**, `causal_transitions=338` (`active_foveal_reobservation=3`, `edge_binding_change=220`, `emergent_object_update=88`), `VRAM 120,968 노드 / 331,458 방향 시냅스 (10,731.0ms)`, `AsangSystemObserver raw_float_leak_count=0`.
- **정직한 잔여 과제**: ① 현재 재관측은 `1`회(depth=1)만 수행하며, `unchosen_attention_candidates`를 다음 틱에 차례로 소화하는 다중 틱 시선 큐는 아직 없음. ② 재관측으로 드러난 `R↔B` 반전(`forest_river:R05 +0.85→-0.83`)을 해당 `R*` 객체 노드의 `rb_temporal_regime` 및 발화 검증 근거로 직접 역반영하는 고리는 다음 과제. ③ 레거시 `165,569`간선과 다른 쓰기 경로는 아직 `v1`, 중문 통사·자유 대화는 여전히 불가.

### 3.64 2026-12-24 다중 틱 미방문 시선 큐 · 중심와 역반영(`foveal_reflux_revision`) 순환 마감 (`task-10746`)

[epistemic_boundary_mixin.py](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py#L5088)에서 `causal_transitions`의 방문 이력을 읽어 **미방문 `unchosen_attention_candidates`로 시선을 자동 전진**시키고, 확대 재관측 결과를 대상 `R*` 객체 노드 및 `RGB` 간선 극성·발화 자기검증 근거로 역반영함(`§15.3` 자기 변형 순환).

- **1) 다중 틱 시선 큐 자동 전진 실측**:
  - `forest_river@4s` Tick 2: 기방문 `['R05']` → **`uv:0.9:0.9`** (`selected_unvisited=True`), **`micro_motion_mag_px: 0.02814 → 0.16284` (`5.79×`)**, `spatial_rb: 0.9094 → 0.9707`.
  - `64dZGBCELBc@8s` Tick 2: 기방문 `['R01']` → **`R07`** (`selected_unvisited=True`), **`horizontal_stroke_ratio: 0.7021 → 0.2559`**.
  - `forest_river@4s` Tick 3: `['R05', 'uv:0.9:0.9']` 소진 후 `R05` 재방문(`selected_unvisited=False`).
- **2) 중심와 역반영(`foveal_reflux_revision`) 및 발화 검증 연동 실측**:
  - `감각객체:forest_river_clip:R05`: `foveal_verified=True`, `old_rb_t=-0.861 → new_rb_t=-0.8297` (`opposed_divergent`, `polarity=-1`, `fire_count=7`, `coarse_rb_before=-0.861` 보존). *(정직한 주석: `R05` 자체 `S_meso` 측정값은 이미 `-0.861`이었고, `+0.8497`은 전체 화면 `S_micro` 기준치였음. 즉 원시 확대는 `R05`의 분리(`-1`)를 교정·확인한 것임.)*
  - 역반영 이후 `compose_and_self_verify_utterance`: 자율 생성 `VERIFIED_COHERENT` (`서로 분리되며 반대 방향으로 변한다`), 반대 주장(`같이 연동된다`) `MISMATCH_DETECTED_REVISE` (`R_B=-0.8297`, `-1 vs +1`).
- **3) 무회귀 실측**: DB **`150,270` 노드 / `165,733` 간선 / `dangling=0`**, `causal_transitions=385` (`edge_binding_change=231`, `emergent_object_update=112`, `sensory_stream_observation=14`, `visual_glyph_observation=13`, `utterance_self_verify=8`, `active_foveal_reobservation=6`, `foveal_reflux_revision=1`), `VRAM 120,970 노드 / 331,466 방향 시냅스 (10,438.2ms)`, `AsangSystemObserver raw_float_leak_count=0`.
- **정직한 잔여 과제**: ① `foveal_reflux` 발동 임계 비교가 아직 전체 화면 `S_micro`와 `foveal`을 대조하므로 `R*` 자체의 `S_meso`와 직접 비교하도록 다듬을 수 있음. ② 레거시 `165,569`간선과 다른 쓰기 경로(`expand_and_differentiate_connectivity`, `ground_bilingual_and_subtitle_experience`, `cross_decompose`, `autonomous_self_repair_step`)는 아직 `v1`. ③ 중문 통사·시제·비유·자유 대화·인간 수준 인지는 여전히 불가.

### 3.65 2026-12-24 문법 전환 1차: 노드별 가변 문법 CUDA 커널 · 다중모달 `d_l4` 직결 · GPU 파형 기반 주의 (`task-10777`)

"고정 규칙 코드 ≠ 수동 DB 표" 문법을 깨기 위한 1차 전환으로 [elysia_hologram_vmem_kernels.cu](../L0_substrate/src/elysia_hologram_vmem_kernels.cu#L366), [vmem_and_web.py](../L1_causal_core/memory_vmem/vmem_and_web.py#L4480), [epistemic_boundary_mixin.py](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py#L5057)를 수정·검증함 (`nvrtc sm_61` **`68,846B` PTX**, `908.93ms` 컴파일, `120,970` 노드 / `331,466` 간선, `10.0~14.4ms`/8-스텝, `AsangSystemObserver raw_float_leak_count=0`).

- **1) 커널 고정 상수 → 노드별 가변 영속 VRAM 상태 (`4`배열, `+1.9MB`)**:
  - `d_theta_exc` (`init=0.12`, 발화 과잉·항상성 문턱), `d_theta_bac` (`init=0.15`, Larkum `BAC` 게이트), `d_gain_adapt` (`init=1.0`, 예측오차 기반 이득), `d_inh_tau` (`init=0.72`, 억제 유지율).
  - 실영상 `3`편 연속 통과 후 실측 분포: `theta_exc` `min=0.03000, med=0.11644, max=0.12000` (`drifted=120,877, unique=49`), `theta_bac` `min=0.04000` (`drifted=39`), `gain_adapt` `0.45481~1.00815` (`drifted=39`), `inh_tau` `0.45000~0.72006` (`drifted=35`).
- **2) 다중모달 `d_l4` 직접 주입 & 비주입 노드 교차 확산 실측**:
  - `forest_river@4s` (`11`노드 주입): `bac_coincidence_peak=2`, GPU salience `R05=0.01238` 최고치 → 기방문 건너뛰고 **`R00` (`gpu_live_pe_bac_grammar`, `0.00456`)** 선택. *(1회차는 `_cort_state` 할당 전 `pre_st=None`이라 delta `0`으로 표기.)*
  - `64dZGBCELBc@8s` (`16`노드 주입): 비주입 **`forest_river:R05` (`d_gain_adapt=+0.00399, d_theta_bac=-0.00293`)**, `감각연속학습:forest_river_clip`, `시각글리프군집:forest_river_clip` 상태·문법 동시 변형.
  - `couple_dance@2s` (`10`노드 주입 — `파동`/`수학` 미주입): 비주입 **`파동` (`d_l23=-0.22574, d_gain_adapt=+0.00221`)**, **`수학` (`d_l23=-0.14786`)**, **`64dZGBCELBc:R01/R07/R02` (`d_gain_adapt=+0.00408`)** 변형, **`R07` (`gpu_live_pe_bac_grammar`, `0.00695`)** 자율 선택 → `gap_refined_motion_structure_revealed`.
- **정직한 잔여 한계**: ① `non_injected_cross_modal_spread` 상위는 대부분 직전 자극 노드의 이완(`d_l23 < 0`)이며, 희소 `10~16`노드 주입만으로는 `ltp_nonzero_sample=0`으로 깊은 다중 홉 `LTP` 각인은 아직 약함. ② `d_theta_exc/bac/gain/inh_tau`는 아직 프로세스 VRAM 상주 상태로 종료 시 초기화됨(디스크 영속 플러시 미연결). ③ `micro_peak_divergence` 보조 우선순위(`0.05` 오프셋)가 GPU salience(`0.0075`)보다 크게 남아 있어 `64dZGBCELBc@8s`에서 보조식이 먼저 선택됨. ④ 인간 수준 인지·자유 대화는 여전히 미검증/불가.

### 3.66 2026-12-24 노드 문법 영속 복원 · `k_dendritic_stp_scatter` 가변 문턱 직결 · 무편향 GPU 주의 (`task-10804`/`10809`)

`§3.65`에서 드러난 `3`가지 결함을 [elysia_hologram_vmem_kernels.cu](../L0_substrate/src/elysia_hologram_vmem_kernels.cu#L271), [vmem_and_web.py](../L1_causal_core/memory_vmem/vmem_and_web.py#L4532), [epistemic_boundary_mixin.py](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py#L5175)에서 수정·검증함 (`nvrtc sm_61` **`69,065B` PTX**, `170.04ms`).

- **1) `k_dendritic_stp_scatter` 고정 `threshold=0.25f` → 노드별 `d_theta_exc[idx]` 교체**:
  - `src`/`dst` 발화·`LTP` 게이트가 모두 각 노드 자체의 가변 문턱 `d_theta_exc`를 읽도록 전환 → 전체 `331K` 방향 시냅스 기준 **`LTP` 각인 `0 → 4 (forest_river) → 39 (64dZGBCELBc) → 49 (couple_dance)`** (`max_ltp=0.00212`).
- **2) `micro_peak_divergence` `+0.05` 오프셋 제거 → 전 영상 GPU 파형 자율 선택**:
  - `forest_river@4s`: **`R02` (`gpu_live_pe_bac_grammar`, `0.00405`)**, `64dZGBCELBc@8s`: **`R02` (`0.00705`)**, `couple_dance@2s`: **`R00` (`0.00226`)**.
- **3) 별도 OS 프로세스 디스크 영속 복원 실측 (`elysia_plastic_grammar_state.npz`, `82.0KB`)**:
  - Session A 종료 → Session B(새 Python 프로세스, **`grammar_restored_from_disk=True`**) 연속 진행:
    - `theta_exc`: `0.11065 → 0.10753` (`drifted=120,877`)
    - `theta_bac`: `0.14395 → 0.14089` (`drifted=35`)
    - `gain_adapt`: `1.00823 → 1.01239` (`drifted=35`)
    - `inh_tau`: `0.71917 → 0.71828` (`drifted=33`)
  - Session B에서 `ltp_331k=35` (`max_ltp=0.00165`), **`R03`** (`[0.688,0.167,0.875,0.333]`, **`gpu_live_pe_bac_grammar`, `0.01058`**) 자율 선택, `AsangSystemObserver raw_float_leak_count=0`.
- **정직한 잔여 한계**: ① `non_injected_cross_modal_spread` 상위는 여전히 직전 자극 노드의 이완(`d_l23<0`) 비중이 큼. ② `ltp_331k=35~49`는 전체 `331K` 간선 대비 극소(희소 `10~16`노드 자극 기준). ③ `elysia_plastic_grammar_state.npz`는 `node_count`가 바뀔 때(DB 재컴파일 직후) 기존 배열과 길이가 어긋나 초기화됨(개념 ID 기반 리매핑 미구현). ④ 인간 수준 인지·자유 대화는 여전히 미검증/불가.

### 3.67 2026-12-24 시간순 상호작용 프로토콜 발견 (`lagged xcorr` · 다중시차 `Granger` · `regime_switches` · 교차영역 연결) (`task-10849`/`10864`)

평균·단일 스칼라 `r` 요약을 넘어, 실제 시간순 상호작용(`A(t) ↔ B(t)`)의 **지연 곡선·방향성 정보전이·붕괴/반전 구간** 자체를 1차 데이터(`프로토콜발견:<stem>:<pair_kind>:<a>__<b>`)로 추출·적재하도록 [modal_lenses.py](../L1_causal_core/sensory_lenses/modal_lenses.py#L3775)와 [epistemic_boundary_mixin.py](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py#L4804)를 확장·검증함 (`4`편 실영상, `max_frames=36, sample_fps=6.0`).

- **1) 1차 실행(`task-10849`) 결함 수정**:
  - 단일 `lag-1` Granger만 써서 `lag=±2` 교차상관과 충돌하던 문제를 **다중 시차(`k ∈ {1,2,3}`) Granger**로 수정하고 `lag_granger_conflict` 판별 추가.
  - 정적/무음 구간에서 `window_stability=1.000`이 과대 산출되지 않도록 `active_window_frac` 및 무음 윈도우 `None` 분리 추가.
- **2) 4편 실영상 검증 실측 (`task-10864`, 전체 `39`개 발견, `lag_granger_conflict=0`)**:
  - 분포(`protocol_class`): `simultaneous_shared_cause=20`, `weak_or_independent=7`, `bidirectional_feedback=5`, `driver_A_leads_B=4`, `driver_B_leads_A=2`, `anti_phase_exchange=1`.
  - 분포(`pair_kind`): `object_pair=21`, `chromatic_axis=12`, `glyph_audio=4`, `audio_visual=2`.
  - 주요 방향성·붕괴 실측:
    - `couple_dance@2s` `R00↔R06`: `lag=-2 (-333.7ms), rpk=+0.862, T_AB=0.122@k2, T_BA=0.742@k2` (`driver_B_leads_A`, `sw=2`); `R01↔R06`: `T_AB=0.260@k1, T_BA=0.887@k2` (`bidirectional_feedback`, `sw=3`); `R02↔R05`: `T_AB=0.699@k1, T_BA=0.836@k1` (`bidirectional_feedback`, `sw=2`); `glyph_audio visual_stroke↔aud_band_0`: `lag=+1 (+166.8ms), T_AB=0.235@k1, T_BA=0.009@k3` (`driver_A_leads_B`).
    - `forest_river@4s` `glyph_audio visual_stroke↔aud_band_3`: `lag=-3 (-480.0ms), rpk=-0.497, T_AB=0.008@k2, T_BA=0.240@k3` (`driver_B_leads_A`).
    - `6QFu454c1CM@10s` `audio_visual R04↔aud_band_4`: `r0=rpk=-0.359, lag=0` (`anti_phase_exchange`, `sw=3`); `glyph_audio visual_stroke↔aud_band_6`: `lag=+3 (+500.0ms), rpk=+0.524, T_AB=0.284@k3, T_BA=0.038@k1` (`driver_A_leads_B`). *(1차 실행 원시 곡선에서 step 19 부근 모든 객체쌍이 동시 급락 → 실제 컷 전환 포착.)*
- **3) DB · 교차영역 연결 · GPU 재컴파일**:
  - `shares_interaction_protocol` **`16`간선** 연결(요약 반환 `14`건 기준 `cross_domain=2`, `same_domain=12`: 예 `6QFu454c1CM:object_pair:R00__R02 ↔ couple_dance:chromatic_axis:R__B` `align=0.9792`, `6QFu454c1CM:object_pair:R00__R05 ↔ 64dZGBCELBc:audio_visual:R02__aud_band_2` `align=0.9778`).
  - DB: `150,281 → 150,320` 노드(`+39`), `165,768 → 165,823` 간선(`+55`), `causal_transitions=701 → 843` (`+142`, `protocol_discovered=75`), `proto_nodes=39`, `proto_phases_8d=39`, `exhibits_interaction_protocol=39`, `dangling=0`.
  - Binary Fabric 재컴파일: `compiled_nodes=121,020`, `compiled_directed_synapses=331,646`, `open_kb_excluded_to_cold_sqlite=29,300`, `7.64MB / 2590.98KB`, `10,374.2ms`, `cuda_ready=True`, `AsangSystemObserver raw_float_leak_count=0`.
- **정직한 잔여 한계**: ① `64dZGBCELBc@8s` 정적 구간에서 `std >= 1e-7`와 `_safe_corr` 내부 바닥 임계값 차이로 `chromatic_axis` `act=1.00, stab=1.000` 및 `object_pair` `act=0.20~0.40, stab=1.000`이 잔존함. ② 교차영역 연결 `16`건 대부분은 평범한 `simultaneous_shared_cause` (`cos 0.96~0.9999`) 위주이며, `T=34~35` 단기 선형 Granger는 노이즈에 취약함. ③ DB 재컴파일 후 `compiled_nodes=121,020` 대비 `elysia_plastic_grammar_state.npz` 길이는 `120,970` (`86,438B`)로 어긋나 있어 **개념 ID 기반 문법 리매핑**이 아직 미구현됨. ④ 언어·코드(`AST`)·사전(`ko_wikipedia`) 실행 궤적과 이 프로토콜 층의 교차 연결, 그리고 인간 수준 인지·자유 대화는 여전히 미달성.

### 3.68 2026-12-24 개념 ID 기반 문법 리매핑 · 정적 바닥 임계 교정 · 라이브 코드/사전 프로토콜 연결 · `object_S_meso` 환류 기준선 (`task-10959`)

`§3.67`의 잔여 과제 3건을 [vmem_and_web.py](../L1_causal_core/memory_vmem/vmem_and_web.py#L4544), [modal_lenses.py](../L1_causal_core/sensory_lenses/modal_lenses.py#L3366), [epistemic_boundary_mixin.py](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py#L5404)에서 통합 구현하고 실영상·실제 `sys.setprofile` 실행 궤적·DB 재컴파일·별도 OS 프로세스(`Session A → B`)로 끝까지 검증함.

- **1) 개념 ID 기반 가변 문법 리매핑 (`elysia_plastic_grammar_state.npz`, `974.9KB`)**:
  - UTF-8 `id_bytes`/`id_offsets`(무 `pickle`)를 `.npz`에 동시 저장하고 `launch_cortical_6layer_microcircuit(concept_ids=...)`에서 재매핑 복원.
  - Session A(`121,020`노드) → DB 재컴파일(`121,032`노드, `+12`, `331,700` 시냅스, `10,281.0ms`) → **별도 OS 프로세스 Session B** 실측: **`grammar_restored_from_disk=True`, `mode='remapped_by_concept_id'`, `remapped_count=121,020`, `new_default_count=12`, `dropped_count=0`**.
  - 프로브 노드 유지 실측(`1`-스텝 홈오스타시스 미세 드리프트 외 보존): `변화` (`te 0.088250→0.087935, tb 0.130514→0.130514, ga 1.026846→1.026835, it 0.713349→0.713349`), `물리학` (`te 0.089381→0.089074, ga 1.026511→1.026501`), `수학` (`te 0.104763→0.104636, ga 1.014216→1.014213`).
- **2) 정적 바닥 임계 교정 + 공용 `analyze_interaction_protocol()` + 라이브 코드/사전 연결**:
  - `noise_std_floor=1e-5` 및 `norm(wa0)*norm(wb0)>1e-8` 일원화로 `64dZGBCELBc@8s` 정적 `chromatic_axis` `3`쌍이 가짜 `act=1.00, stab=1.000`에서 **`act=0.00, stab=0.000`**으로 정상화되고 가짜 평탄 `object_pair` `3`쌍 제거 (`glyph_audio visual_stroke↔aud_band_4`: `act=0.41, stab=0.791, sw=3` 유지).
  - `cross_link_protocols_with_code_and_dict()`: 실제 `sys.setprofile` 이벤트 `1,870`건 / AST 검증 함수 `11`개에서 `code_call_trace` 프로토콜 **`12`개** 추출·저장 → 감각 프로토콜과 **`11`건** `shares_interaction_protocol` 교차 연결(`couple_dance:object_pair:R02__R05` `0.9433~0.9649`, `R00__R03` `0.9691`, `6QFu454c1CM:glyph_audio` `0.9339`), `ko_wikipedia` 실재 공출현 개념 **`파동`**으로 `protocol_manifested_in_concept` **`8`간선** 연결(`dict_has_no_timeseries=True` 명시).
- **3) `foveal_reflux_revision` 기준선을 `object_S_meso:R*`로 교정**:
  - `64dZGBCELBc@8s` `R01` (`spatial_rb [1.0, 0.3749]`, `task-10949` `R02`는 `temporal_rb [0.0, 0.9948]` `independent_or_static→coupled_together` 실제 반전 환류), `forest_river@4s` `R02` (`micro_motion [0.00192, 0.21948]`), `couple_dance@2s` `R09` (`temporal_rb [0.9998, 0.9998]`, `spatial_rb [0.9972, 0.7478]`).
- **최종 DB/GPU 무결성**: `nodes=150,332`, `edges=165,850`, `causal_transitions=1,197`, **`dangling=0`**, `code_exec=12`, `shares_interaction_protocol=35`, `protocol_manifested_in_concept=8`, `compiled_nodes=121,032 / 331,700`, `AsangSystemObserver raw_float_leak_count=0`.
- **정직한 잔여 한계**: ① `code_call_trace` 프로토콜은 실행 후반부 `10~13%` 구간에 몰려 있고(`act=0.10~0.13`), 직접 래퍼쌍(`_analyze_protocol↔analyze_interaction_protocol`, `r0=+1.000`) 같은 자명한 중첩 호출이 포함됨 — `bidirectional_feedback` 코사인 유사도가 곧 의미 등가는 아님. ② 현재 `ko_wikipedia` 공출현 브리지는 `64dZGBCELBc`에 연결된 `파동` `1`개 개념(`8`간선)에 국한됨. ③ `non_injected_cross_modal_spread` 이완 비중, 레거시 `165K` 간선 미전환, 단기 선형 Granger 노이즈, 자유 한국어 대화·인간 수준 인지 미달성은 여전히 유효함.

### 3.69 2026-12-24 코사인 내적(`np.dot(sv8_u, o_u)`) 폐기 · 비코사인 구조적 의미 판별 게이트 · 호출 스택 포함 관계 감사 (`task-10991`)

"`np.dot` 코사인 유사도는 코사인 유사도지 의미가 아니다"라는 지적을 반영해, [epistemic_boundary_mixin.py](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py#L5110)와 [epistemic_boundary_mixin.py](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py#L7718)에서 `shares_interaction_protocol`을 묶던 코사인 내적을 **전량 제거**하고, [modal_lenses.py](../L1_causal_core/sensory_lenses/modal_lenses.py#L3492)의 실측 인과 근거와 `judge_protocol_meaning_equivalence()`(`cosine_used=False`)로 교체·재감사함.

- **1) `modal_lenses.py` — 비코사인 실측 근거 3종 추가**:
  - `2×2` 경험적 분할표(`both / a_only / b_only / neither`), 필요·충분 조건(`nec_a_for_b`, `suf_a_for_b`, `nec_b_for_a`, `suf_b_for_a`), 반사실적 존재·부재 변화(`counterfactual_absence_shift`), 역할 교환 비대칭성(`role_swap_asymmetric`).
- **2) `epistemic_boundary_mixin.py` — 5조건 의미 판별 게이트 + 실시간 호출 스택 포함 관계 감사**:
  - 실시간 `sys.setprofile` 스택 추적으로 `modal_lenses._granger ↔ _analyze_protocol`이 **`callee_contains_caller` (`a_called_inside_b_frac=1.0`)**임을 직접 탐지(기존 `bidirectional_feedback` 오분류 교정).
  - 기존 코사인 `shares_interaction_protocol` **`43`간선 전량 폐기** → 재감사 결과:
    - **`code_to_sensory_equiv_count = 0`** (기존 가짜 `code↔dance` `11`건 전량 거부).
    - **`surface_coincidence_not_meaning = 12`간선** 명시 적재(실패 조건 예: `a_is_containment_or_wrapper_not_peer_interaction`, `sparse_or_static_activity`, `contingency_topology_differs`, `counterfactual_direction_differs`, `cross_ontology_no_shared_referent`).
    - **`sensory_rejected_cnt = 131`**, 동일 양식 생존 `shares_interaction_protocol = 26`: `object_pair` `simultaneous_shared_cause` `('up','up')` **`4`**, `chromatic_axis` `simultaneous_shared_cause` `('none','none')` **`21`**, `glyph_audio` `driver_A_leads_B` `('none','none')` **`1`**.
  - `protocol_manifested_in_concept` (`파동`): 기존 `8`건 → **무음/약한 프로토콜 `7`건 폐기(`skipped_quiescent_wiki=7`)**, 실제 활성인 **`64dZGBCELBc:audio_visual:R02__aud_band_2` (`act=0.3793`) `1`건만** `cooccurrence_clue_only=True`로 유지.
- **최종 DB/GPU 무결성**: `nodes=150,337`, `edges=165,846`, `causal_transitions=1,335`, **`dangling=0`**, `compiled_nodes=121,037 / 331,692`, `9,968.0ms`, `AsangSystemObserver raw_float_leak_count=0`.
- **정직한 잔여 한계**: ① `judge_protocol_meaning_equivalence()`는 여전히 **관측 기반(observational) 필요·충분 조건 및 부재 변화**이지, 외부 세계에 직접 개입(`do(X)`)해 결과를 바꾸는 능동적 의미 검증은 아님. ② 생존 `26`간선 중 `22`건(`chromatic_axis` `21` + `glyph_audio` `1`)은 부호 있는 차분 평균 상쇄로 `cf=('none','none')`이며, 진정한 의미 이해·추론·언어 생성을 달성했다고 볼 수 없음. ③ `epistemic_boundary_mixin.py:1105`의 기존 장면 분리도 점검용 `mean_offdiag_cos`는 아직 코사인 지표임(단, 의미 판별용은 아님). ④ 인간 수준의 "의미가 왜 의미인가" 체득 및 자유 대화는 여전히 미달성.

### 3.70 2026-12-24 스케일 단위체계(`DimensionalQuantity`) 직결 · `L0` 명제화 · 단위 소거 기반 연쇄 법칙 발견 (`task-11030`)

무차원 수치 비교(`np.dot`)나 무조건적 교차영역 차단에서 벗어나, 기존 [DimensionalQuantity](../L1_causal_core/sensory_lenses/modal_lenses.py#L5911)에 단위 소거·연쇄 대수(`cancel_ratio_unit`, `chain_units`)를 추가하고 [analyze_interaction_protocol()](../L1_causal_core/sensory_lenses/modal_lenses.py#L3366) 및 [discover_unit_typed_protocol_chains()](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py#L8000)로 직결함.

- **1) 단위·스케일 보존 (`scale_unit_schema`) + `L0` 명시 명제 (`linguistic_proposition`)**:
  - `chromatic_axis` (`norm_rgb/frame`), `object_pair` (`lab_delta/frame`, `spatial_dist_uv`, `area_uv2`), `audio_visual` (`lab_delta/frame ↔ log_mel_energy/frame`), `glyph_audio` (`lum_stroke_grad/frame ↔ log_mel_energy/frame`), `code_call_trace` (`active_call_depth/event_bin`), 시차(`ms` / `profile_event_bin`).
  - 실측 예:
    - `forest_river@4s` `R00↔R02`: `시차 320.0 ms | 공간거리 0.296 uv | ΔB/ΔA=+1.7870 [lab_delta/lab_delta]`
    - `couple_dance@2s` `R00↔R06`: `시차 -333.7 ms | 공간거리 0.533 uv | ΔB/ΔA=+0.3713 [lab_delta/lab_delta] | 반사실 (up,up)`
    - `64dZGBCELBc@8s` `visual_stroke↔aud_band_4`: `시차 -333.7 ms | ΔB/ΔA=-22608.4004 [log_mel_energy/lum_stroke_grad]` *(물리 스케일 비율 그대로 보존)*
- **2) 단위 소거 연쇄 법칙 발견 (`(B/A)·(C/B) ⇒ C/A`, `cosine_used=False`, 실측 `146`개 연쇄)**:
  - **`closed_transitive_law_confirmed = 34`**: 예 `R→G→B` 예측 `+1.2714` vs 실측 `+1.2713 [norm_rgb/norm_rgb]` (`상대오차 0.00, 시차오차 0`), `6QFu454c1CM` `R→G→B` 예측 `+0.7311` vs 실측 `+0.7307` (`상대오차 0.00`).
  - **`hidden_mediator_or_nonlinear_divergence = 20`**: 예 `R08→R01→R06` 예측 `+1.6890` vs 실측 `+1.7769 [lab_delta/lab_delta]` (`시차오차 2스텝`), `R01→R08→R06` 예측 `+1.4741` vs 실측 `+1.9739` (`상대오차 0.25, 시차오차 2스텝`) → 단순 직렬 중계가 아닌 순환/비선형 결합 드러냄.
  - **`predicted_unobserved_link = 92`**: 예 `R00→R03→R07` 예측 `+0.3678 [lab_delta/lab_delta] / 320.0 ms`, `R03→R09→R02` 예측 `-0.2067 / 640.0 ms` (직접관측 미수행 가설).
- **최종 DB/GPU 무결성**: `nodes=150,387`, `edges=165,928`, `causal_transitions=1,600`, `laws=40` (`chains_into_law=80`), **`dangling=0`**, `compiled_nodes=121,087 / 331,856`, `10,017.8ms`, `AsangSystemObserver raw_float_leak_count=0`.
- **정직한 잔여 한계**: ① `R→G→B`의 `0.00` 오차는 장면 조도 공변에 따른 선형 항등성에 가깝고, 진짜 새 물리 법칙 발견은 아님. ② `predicted_unobserved_link` `92`건은 아직 원시 영상(`R00↔R07`, `R03↔R02`)에 되돌려 능동 재실측 검증하는 루프로 닫히지 않음. ③ `object ↔ audio ↔ visual_stroke` 3각 교차단위 연쇄는 같은 `aud_band_i`를 공유하는 클립 관측이 아직 부족함. ④ 자유 한국어 대화·인간 수준 이해는 미달성.

---
### 3.71 2026-12-24 미관측 단위 연쇄 가설의 원시 `.mp4` 재실측 · 확증/반증 폐루프 (`task-11055`)

`§3.70`에서 도출된 `predicted_unobserved_link` 가설을 DB에 저장된 실제 `.mp4` 구간·`R*` `bbox_uv` 영역으로 되돌아가 CIE `L*a*b*` 변화량을 직접 추출·재측정해 확증·반증하는 [test_unobserved_unit_law_hypotheses()](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py#L8204) 폐루프를 구현·검증함 (`cosine_used=False`, **`3,216.07ms`**).

- **1) `20`건 실영상 재측정 판정 결과 (`unobserved_or_silent=0`)**:
  - **`confirmed_on_raw_media = 8`** (`40%`): 예 `6QFu454c1CM_video` `R01→R00→R07` 예측 `(+0.3659, lag=0)` vs 실측 `(+0.44686, 0.0ms, r=+0.7743, 오차=0.1812)`, `R02→R00→R07` 예측 `+0.4872` vs 실측 `+0.39924` (`오차=0.1806`), `R00→R02→R03` 예측 `+0.4269` vs 실측 `+0.56926` (`오차=0.2500`).
  - **`falsified_direction_flip = 2`** (`10%`): `forest_river_clip` `R00→R03→R07` 예측 `(+0.3678, lag=+2)` vs 실측 **`(-0.38445, -320.0ms, lag=-2, 오차=1.9567)`**, `R07→R03→R09` 예측 `(+0.0512, lag=-1)` vs 실측 **`(-0.12418, -480.0ms, lag=-3)`**.
  - **`falsified_magnitude_or_lag_gap = 10`** (`50%`): 예 `forest_river_clip` `R00→R03→R09` 예측 `+0.2354` vs 실측 **`+0.64601`** (`오차=0.6355`, `r=+0.6941`, 약한 `R03` 경로보다 실제 직접 결합이 훨씬 강함), `couple_dance_clip` `R00→R03→R08` 예측 `lag=2` vs 실측 **`lag=0.0ms`** (`r=+0.7852`, 동시 결합).
- **2) 재측정 전후 연쇄 그래프 변화 (`BEFORE → AFTER`)**:
  - 전체 연쇄 `146 → 366` (`+220`), 확증 `34 → 128` (`+94`), 발산 `20 → 154` (`+134`), 미관측 `92 → 84` (`-8`).
- **최종 DB/GPU 무결성**: `nodes=150,427`, `edges=165,988`, `causal_transitions=1,700` (`hypothesis_tested_on_raw_media=20`), `tested_against_measurement=20`, **`dangling=0`**, `compiled_nodes=121,127 / 331,976`, `10,164.3ms`, `AsangSystemObserver raw_float_leak_count=0`.
- **정직한 잔여 한계**: ① `6QFu454c1CM_video`의 `lag=0` 확증은 전역 카메라/컷 전환 공변 영향이 크며, 반대로 유체·인체(`forest_river`, `couple_dance`)에서는 선형 곱셈(`k₁×k₂`) 가설이 자주 반증됨(반증 후 비선형·공통원인 모델로 자동 재정식화하는 단계는 아직 미구현). ② `predicted_unobserved`가 새 삼각형 생성으로 `84`건 남아 있고, 교차단위(`obj↔aud↔stroke`) 재실측은 아직 미포함. ③ 자유 한국어 대화·인간 수준 이해는 미달성.

---
### 3.72 2026-12-24 편상관 · 전역 공통원인(`Z_global`) 통제 기반 인과 구조 재정식화 (`task-11078`)

`§3.71`에서 재측정한 **`20`건 전체(반증 `12` + 기존 확증 `8`)**를 원본 `.mp4`에서 매개자 `B(t)`와 전체 프레임 변화량 `Z_global(t)`로 편상관 통제(`r(A,C|B)`, `r(A,C|Z_global)`, `r(A,C|B,Z_global)`)하는 [reformulate_falsified_laws_with_partial_corr()](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py#L8549)를 실행·검증함 (`cosine_used=False`, **`3,111.39ms`**).

- **1) `20`건 재정식화 분포 (`weak_or_spurious=0`)**:
  - **`direct_or_hidden_local_cause_beyond_B_and_global = 8`**
  - **`confounded_by_global_scene_motion = 6`** (`confounded_by_global_motion` `6`간선 적재)
  - **`simpson_or_collider_sign_flip = 4`**
  - **`screened_off_by_B_beyond_global = 2`**
- **2) 핵심 실측 발견 (기존 `6QFu454c1CM_video` `confirmed` `8`건 중 `5`건 번복)**:
  - `6QFu454c1CM_video`: `R00→R02→R03` (`r=+0.749 → |Z:-0.200, |BZ:+0.005`, `rAZ=+1.00`), `R01→R00→R02` (`r=+0.714 → |Z:-0.072, |BZ:+0.011`), `R02→R00→R04` (`r=+0.773 → |Z:+0.215, |BZ:+0.117`) → **전역 장면 이동 교란**; `R02→R00→R07` (`r=+0.529 → |BZ:-0.364`) · `R04→R00→R07` (`r=+0.446 → |BZ:-0.431`) → **부호 반전**; 반면 **`R01↔R05` (`r=+0.815 → |BZ:+0.768`) · `R05↔R07` (`r=+0.694 → |BZ:+0.527`)**는 전역·매개자 통제 후에도 생존.
  - `forest_river_clip`: `R05→R00→R02` (`r=+0.443 → |BZ:-0.177`, 전역 교란), `R03→R00→R05` (`r=+0.503 → |B:-0.643, |Z:-0.719, |BZ:-0.065`, 심슨/충돌자 부호 반전), **`R00→R03→R07` (`r=+0.169 → |Z:-0.752, |BZ:-0.742`) · `R07→R03→R09` (`r=-0.004 → |BZ:-0.489`)** — 전역 흐름에 가려져 있던 **국소 역위상 결합 포착**.
  - `couple_dance_clip`: `R00→R03→R08` (`r=+0.785 → |BZ:+0.122`, 전역 교란), `R03→R08→R01` (`r=+0.813 → |BZ:-0.462`, 국소 역위상).
- **최종 DB/GPU 무결성**: `nodes=150,427`, `edges=165,994`, `causal_transitions=1,726` (`causal_law_reformulated=20`), `confounded_by_global_motion=6`, **`dangling=0`**, `compiled_nodes=121,127 / 331,988`, `11,419.6ms`, `AsangSystemObserver raw_float_leak_count=0`.
- **정직한 잔여 한계**: ① `couple_dance_clip` `R00→R06→R01` (`r=+0.754 → |B:+0.371, |Z:-0.530, |BZ:-0.698`)처럼 `|B`는 줄지만 `|BZ`는 역위상으로 커지는 복합 경우는 현행 분류 규칙이 `screened_off_by_B_beyond_global`로 단순화함. ② 선형 OLS 잔차화 기반이라 비선형 교란과 능동 `do(X)` 개입은 아직 미포함. ③ 자유 한국어 대화·인간 수준 의미 이해는 미달성.

---
### 3.73 2026-12-24 메타 규칙 성립 분별 · 5축 교차 대조 (`수학 / 물리 / 코드 / 환경 / 언어·사회`, `task-11111`)

단일 관측을 그대로 규칙이라 부르지 않고, 실제 DB 증거만으로 **① 규칙 성립 여부(`rule_established / conditional_rule / not_a_rule`) ② 유효 범위(`local / macro / whole_universal`) ③ 기원·구속 기전(`수학 / 물리 / 코드 / 환경 / 언어·사회`) ④ 위반 양상 ⑤ 경계 조건**을 판별하고 5축 교차 대조하는 [discern_rules_and_compare()](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py#L8764)를 구현·검증함 (`cosine_used=False`, **`93.34ms`**).

- **1) `54`개 실제 후보 분류 결과 (`rule_differs_from=21`, `rule_shares_structure=0`, `dangling=0`)**:
  - 성립 여부: `rule_established=20`, `conditional_rule=30`, `not_a_rule_one_off_or_falsified=4`
  - 유효 범위: `whole_universal=5`, `macro_scene=6`, `local_specific=43`
  - 기원 영역: `mathematical_rule=1`, `physical_causal_rule=13`, `environmental_ecological_rule=14`, `code_execution_rule=25`, `linguistic_normative_rule=1`
- **2) 영역별 대표 실측 및 5축 차이**:
  - 수학(`규칙분별:수학:단위소거연쇄`): `definitional_algebraic_impossibility` / `logical_clash_impossible` (`whole_universal`).
  - 국소 물리(`forest_river:R00__R03__R07`): `empirical_local_invariance_beyond_global` (`|r_BZ|=-0.7419`, `local_specific`).
  - 거시 환경(`forest_river:R05__R00__R02`): `global_scene_context_coupling` (`Z_global` 제거 시 붕괴 → `macro_scene`, `conditional_rule`).
  - 전체 물리(`전체관측:G↔B`): 독립 실영상 `4/4`편 관측 (`cross_context_illumination_invariance`, 단색광에서 위반 가능 → 수학적 필연과 구분).
  - 코드(`_granger↔_analyze_protocol`): `runtime_stack_or_ast_constraint` (`1.0/0.0` 호출 스택 포함, 코드 수정으로만 변경).
  - 언어·사회(`한국어조사_극성정합`): `conventional_agreement_and_friction` (실제 `utterance_self_verify` `8`건 중 **위반 포착 `4`건**, 물리적으로 위반 가능하나 마찰·교정 발생).
  - 비규칙(`forest_river:object_pair:R00__R03`): `weak_or_independent` → `not_a_rule_one_off_or_falsified`.
- **최종 DB/GPU 무결성**: `nodes=150,481`, `edges=166,015`, `causal_transitions=1,876`, `rule_nodes=54`, `rule_differs=21`, **`dangling=0`**, `compiled_nodes=121,181 / 332,030`, `11,001.6ms`, `AsangSystemObserver raw_float_leak_count=0`.
- **정직한 잔여 한계**: ① **사회적 규칙 중 다중 주체 계약 마찰·법률/약관 위반 궤적·동의 협상 이력은 현재 DB에 미관측 상태**(`unobserved_social_dimensions` 명시, 언어 조사/극성 규약 `1`건만 실측됨). ② `mathematical_rule` 역시 현재 `DimensionalQuantity.chain_units` `1`건만 편입되어 있으며, 규칙 분류 축 자체를 엘리시아가 외부 경험에서 스스로 생성·수정하는 메타 학습은 아직 미구현. ③ 자유 한국어 대화·인간 수준 이해는 미달성.

---
### 3.74 2026-12-24 단어 5계층 수직 교차정보 통합 (`L1 자모 → L2 형태소·받침 → L3 재귀 정의 → L4 감각/프로토콜 → L5 규칙 온톨로지`, `task-11135`)

기존 저장소의 `SensorimotorUnitIsomorphismEngine.decompose_hangul_form_phonetic_semantic()`, `kiwipiepy`, `ko_wikipedia 정의_요약`, `wordnet` 링크, 감각/프로토콜 간선, `discerned_rule_structure`, `utterance_self_verify`를 하나로 묶는 [integrate_word_hierarchical_meaning()](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py#L9079)을 구현·검증함 (`10`개 핵심 단어, `cosine_used=False`, **`2,841.48ms`**).

- **1) `10`개 단어 5계층 연결 및 정직한 맹점(`blind_layers`) 실측**:
  - **`5/5` 완결 (`1`개)**: **`파동`** (`L1: 파(ㅍㅏ)·동(ㄷㅗㅇ)` → `L2: NNG, 받침=있음→은/이/을/과, 위반 2/3 포착` → `L3: d1=[물리학,수학,공간,상태,변화,진동,전달,현상], d2=[진동→주기/변화, 수학→구조/공간/변화/개념], same_surface_lemma_kb` → `L4: 64dZGBCELBc 직접 접지` → `L5: 한국어조사_극성정합 + 전체관측:G↔B`).
  - **`4/5` (`3`개)**: `진동` (`d1=[주기,변화], d2=[주기→시간,현상]`), `공간`, `시간` — 공통 결손 `L4_sensory_protocol_ungrounded`.
  - **`3/5` (`4`개)**: `소리` (`d1=[진동,전달,사람,기관,자극,움직임]`), `빛` (`d1=[의미,가시광선,사람,영역,물리학]`) — `L4/L5` 결손; `규칙`, `법칙` — `dialogue_learned`라 `L3_definition_absent`, `L4` 결손.
  - **`2/5` (`2`개)**: `변화`, `단어` — `L3_definition_absent`, `L4_sensory_protocol_ungrounded`, `L5_no_rule_ontology_linked`.
- **2) 핵심 구조적 발견**:
  - 실제 사전 정의만으로 `파동 → 진동 → 주기 → 시간`, `소리 → 진동 → 변화`, `시간 → 변화`의 **재귀 정의 계보(`defined_by_morpheme=60`간선)**가 복원됐으나, **핵심 수렴점 `변화` 자체가 `has_def=False` 및 `L4` 미접지 상태**로 드러남.
- **최종 DB/GPU 무결성**: `nodes=150,491`, `edges=166,055`, `causal_transitions=1,978`, `word_hier_nodes=10`, `def_edges=60`, **`dangling=0`**, `compiled_nodes=121,191 / 332,110`, `11,348.5ms`, `AsangSystemObserver raw_float_leak_count=0`.
- **정직한 잔여 한계**: ① `10`개 중 `9`개 단어가 `L4_sensory_protocol_ungrounded`이며, `변화·규칙·법칙·단어`는 `ko_wikipedia` 정의조차 누락된 `dialogue_learned` 행임. ② `L4` 간접 탐색이 정의어 하향 방향(`d1→d2`)만 보고 상향(`진동←파동`)은 아직 보지 않음. ③ 문장 통사·맥락·화용 및 자유 한국어 대화·인간 수준 이해는 여전히 미달성.

---
### 3.75 2026-12-24 상주 워커(`warm_sensory_worker.py`) 눈–귀–GPU 단일 루프 단절 수선 · 연속 미관측 6구간 실측 (`task-11170`/`11175`)

새 사후 분석 함수를 덧붙이는 대신, 실제 상주 워커 [warm_sensory_worker.py](../L1_causal_field/core/embodiment/warm_sensory_worker.py#L608)의 3가지 단절만 직접 수선하고 `6QFu454c1CM/video.mp4`의 **연속 미관측 `6`구간(`0→6→12→18→24→30s`)**을 동일 경로로 실측함.

- **1) `warm_sensory_worker.py` 수선 3건**:
  - `L608`: 무음 `except Exception: pass` 제거, `enable_active_reobserve=True` 연결, `flush_persistent_ltp_to_db(max_edges=250)` 즉시 호출, `gpu_plastic_grammar_wave / active_foveal_reobservation / interaction_protocol_summary`를 `post_obs`로 표면화.
  - `L784`: 통합 주기마다 `start_sec=0.0`만 반복하던 결함을 DB(`감각연속학습:<stem>`)의 `start_sec + dt_per_step_sec * frames_processed` 커서 전진(영상 끝에서 `0.0` 순환)으로 교정.
- **2) 연속 미관측 6구간 실측 (`task-11170`, `persist_to_db=True`)**:
  - `grammar_restored_from_disk=True`, `mode='remapped_by_concept_id'` 전 구간 유지.
  - GPU 가변 문법 누적 드리프트: `drifted_ga: 0 → 19 → 24 → 34 → 37 → 40`, `drifted_te: 121,098`.
  - 실측 LTP DB 플러시: `16 + 5 + 0 + 0 + 4 + 0 = 25`간선.
  - 능동 재관측 큐 순회: `uv:0.5:0.4 → uv:0.1:0.8 → uv:0.8:1.0 → uv:0.0:0.6 → uv:0.6:0.3 → uv:0.5:0.1` (`3/6` 구간에서 `gap_refined_motion_structure_revealed`).
  - `task-11175` 채널 수렴 분포(`seen=907`, `persist_to_db=False` 조회): `@0s` `S_micro` `1/6` 수렴 → `@18s` `S_micro` `4/6` 수렴 → `@30s` `S_micro` `6/6` 수렴(단, 구간별 장면 특성 영향이 혼재하며 단조 감소가 아님).
  - `AsangSystemObserver raw_float_leak_count=0`.
- **정직한 잔여 한계**: ① `warm_sensory_worker.py`의 전체 Node.js 데몬 장기 상주 구동은 별도 실측하지 않았고 동일 Python 메서드 시퀀스로 검증함. ② `W_dyn_by_scale`은 소형 선형 `[9,6]` 예측기라 장면 전환에 따라 수렴/발산이 출렁임. ③ `epistemic_boundary_mixin.py`는 `9,405`줄까지 비대해져 있으며 `§3.70~3.74`의 사후 분류 메서드들은 아직 상주 워커 자동 주기에 편입되지 않았음. ④ 인간 수준의 자율 개념·언어·문장·대화 체득은 여전히 미달성.

---
### 3.76 2026-12-24 재토큰화(BPE) 제거 · 기존 `PurePrismRotorField` (`SO(6)` 분광 프리즘) 8종 실측 대조

"언어 자체가 토큰인데 토큰을 또 토큰화하는 것은 모순"이라는 지적에 따라 직전에 추가했던 `discover_whole_to_unit_hierarchy()`(BPE 병합, **`-207`줄 제거**)를 걷어내고, 이미 저장소에 있던 [PurePrismRotorField](../L1_causal_core/math_substrate/rotor_math.py#L2703) (`ZERO` 토큰화·BPE·코사인·사전)에 1D 연속 빔 투사 **`refract_continuous_1d_beam()` (`+69`줄, 순감소 `-138`줄)**을 추가해 `8`종 실물 빔을 동일 `SO(6)` 프리즘으로 분광·대조함 (`ortho_err=0.0`, `unfold_err=0.0` 전 항목).

- **시각·청각 실측 (분화 확인)**:
  - `vid:forest_river`: `S4/S3` `Red_Flux↔Whole_Lum` (`0.12°/0.28°`), `S2/S1` `Red_Flux↔Yellow_Entropy` (`1.74°/2.29°`).
  - `vid:couple_dance`: `S4/S3` `Yellow_Entropy↔Whole_Lum` (`1.78°/1.52°`), `S2/S1` `Red_Flux↔Yellow_Entropy` (`1.70°/2.90°`).
  - `vid:64dZGBCELBc` (판서/자막): `S4/S3` `Whole_Lum↔RG_Pole` (`0.18°/0.18°`), **`S2/S1` `Blue_Order↔Yellow_Entropy` (`0.55°/1.09°`)** — 흐름보다 질서·획 축 우세.
  - `aud:64dZGBCELBc` (실제 PCM): `S4/S3` `Yellow_Entropy↔Whole_Lum` (`1.72°/2.00°`), `S1` **`Blue_Order↔Yellow_Entropy` (`1.27°`)**.
- **1D 연속 빔 및 1차/2차 관계 로터 (`ΔR`, `Δ²R`)**:
  - `bin:64B_vram`: `S4` `Whole_Lum↔YB_Pole` (`7.12°`), **`ΔR(bin x noise) = 12.58°`** (하드웨어 구조 vs 난수 뚜렷 분리).
  - `ΔR(code:rotor_math x text:ko_wiki_utf8)`: `dom=Red_Flux↔YB_Pole (5.58°)` | **`inv=Blue_Order↔Yellow_Entropy`**.
  - `Δ²R(동영상대비 vs 시청각대비)`: `Yellow_Entropy↔Whole_Lum (6.79°, err=0.0)`; `Δ²R(코드언어대비 vs 언어노이즈대비)`: `Whole_Lum↔YB_Pole (10.18°, err=0.0)`.
- **정직한 한계 (핵심 관측)**: ① `code:rotor_math`, `text:ko_wiki_utf8`, `noise:urandom`은 1D UTF-8 바이트 리본으로 펼쳤을 때 **`S4/S3` `Red_Flux↔Whole_Lum` (`4.38°/3.93°/1.81°`), `S2` `Red_Flux↔Yellow_Entropy` (`6.66°/6.06°/6.06°`), `S1` `Red_Flux↔Blue_Order` (`5.04°/5.16°/5.23°`)**로 **동일 우세 평면**을 보임 — 광학 `6`축 프리즘은 시각·음향·`64B` 바이너리 역학은 가르지만, **기호 언어/코드의 어휘·문장 의미 차이는 바이트 리본 투사만으로 분리되지 않음**. ② `PurePrismRotorField`는 아직 `warm_sensory_worker.py` 상주 루프·DB·GPU에 미연결 상태임. ③ 자유 한국어 대화·인간 수준 의미 이해는 미달성.

---
### 3.77 2026-12-24 끊긴 기존 실재 계층(`L0_NAND → L5` · `망막` · `달팽이관` · `감각연속학습` · `규칙분별` · `단어통합구조`) 단일 사슬 연결 (`task-11249`)

새 파이썬 모듈/분석기 추가 `0`건으로, 기존 저장소에서 `L5_REAL_FRAME_PATCH`에 끊겨 있던 실재 계층들을 직접 실행 검증하고 `62`개 관계 간선으로 하나의 끊김 없는 DB/VRAM 사슬로 연결함.

- **1) `run_unbroken_nand_to_frame_protocol()` 실사 프레임 검증 (`132.19ms`)**:
  - `forest_river_clip.mp4` 실제 `16×16×3` 프레임(`delta_rgb=[24,12,0]`): `L0_NAND=110,592 → L1_GATES=73,728 → L2_FULL_ADDER=6,144 → L3_BYTE_8BIT=768 → L4_RGB_24BIT=256`, **`bit_mismatch_errors=0`** (`mean_rgb: [132.52,137.03,126.64] → [156.52,149.03,126.64]`).
- **2) 기존 `WholeBodySensoryPrismLattice.ear_cochlea_observe()` 실물 WAV 검증 (`64dZGBCELBc.wav`)**:
  - `'달팽이관 중부 공명(인간 성도 포먼트·기계 모터 대역)'`, `'주기적 맥동·타격 파형(리듬/음절 분절 뚜렷)'` → **`감각기관:달팽이관_logHz_기저막`** 노드로 실연결.
- **3) 기존 `PurePrismRotorField` `SO(6)` + `LMS/Lab/Retinex` → `감각기관:망막_LMS_Lab_Retinex` 연결 & BFS 무단절 경로 확인**:
  - `프로토콜계층:L0_NAND ← 염기서열프로파일:audio_wav → 감각기관:달팽이관_logHz_기저막 → 감각연속학습:forest_river_clip → 프로토콜발견:forest_river_clip:object_pair:R00__R03 → 연쇄법칙:forest_river_clip:R00__R03__R07 → 규칙분별:물리환경:forest_river_clip:R00__R03__R07` (`6`홉)
  - `염기서열프로파일:audio_wav → 감각기관:달팽이관_logHz_기저막 → 소리` (`2`홉)
  - `염기서열프로파일:audio_wav → 감각기관:달팽이관_logHz_기저막 → 감각연속학습:64dZGBCELBc → 프로토콜발견:64dZGBCELBc:audio_visual:R02__aud_band_2` (`3`홉)
  - `비트 → 패리티 비트 → 전달 → 파동 → 단어통합구조:파동` (`4`홉)
- **최종 DB/GPU 무결성**: `edges_wired=62`, `nodes=150,554`, `edges=166,262`, `causal_transitions=2,478`, **`dangling=0`**, `compiled_nodes=121,254 / 332,524`, `11,072.8ms`, `AsangSystemObserver raw_float_leak_count=0`.
- **정직한 잔여 한계**: ① `L0_NAND → L5 → 망막/달팽이관` 연결은 DB 구조 사슬이며 매 프레임 픽셀이 파이썬 `NAND` 게이트를 통과하는 런타임 실행은 아님. ② `absorb_continuous_sensory_stream()`은 아직 자체 8대역 FFT를 쓰며 `ear_cochlea_observe()` 및 `PurePrismRotorField`를 매 틱 자동 호출하지 않음. ③ 자유 한국어 대화·인간 수준 의미 이해 및 자율적 법칙 발견은 여전히 미달성.

---
### 3.78 2026-12-24 비수치 `말 → 말` 기저어 정의 구멍 전수 대조 · 실재 사전 연결 (`task-11268`/`11274`)

숫자·코사인·`SO(6)` 각도·BPE를 전혀 쓰지 않고 `open_kb:ko_wikipedia` **`29,812`** 정의에서 드러난 미정의 기저어 `32`개를 DB 전체(`ko_wikipedia` 대체 표제어 + `open_kb:wordnet` `102,115` 영문 정의)와 전수 대조해, **오직 정확한 의미로 이미 DB에 존재하던 항목만** 비수치 간선으로 연결함.

- **연결 결과 (`wiki_alt_wired=6`, `wn_gloss_wired=26`, `created_anchors=12`, `dangling=0`)**:
  - `ko_wikipedia` 대체 표제어(`defined_by_wiki_alt`): `비트 → 비트 (단위)`, `의미 → 의미론`, `기호 → 기호학`, `언어 → 언어학`, `기억 → 기억 장치`, `물리학 → 물리학자`.
  - `wordnet` 영문 정의(`defined_by_wn_gloss`, `definition` 발췌 채움 `26`건): `변화 → wn:change.n.03`, `물리학 → wn:physics.n.01`, `구조 → wn:structure.n.01/.02`, `인식 → wn:perception.n.03`, `의미 → wn:meaning.n.01`, `언어 → wn:language.n.01`, `정의 → wn:definition.n.01`, `상징 → wn:symbol.n.01`, `시각 → wn:vision.n.03`, `표기 → wn:notation.n.01`, `기호 → wn:sign.n.01` 등.
  - **오의 배제**: `wn:bit.*`(드릴 날/말재갈), `wn:air.*`(방송 매체 등)은 연결에서 제외함.
  - **진짜 부재(빈자리 유지, 정의 조작 `0`건)**: **`존재, 각각, 순화, 방대`**.
- **최종 DB/GPU 무결성**: `nodes=150,566`, `edges=166,294`, **`dangling=0`**, `compiled_nodes=121,266 / 332,588`, `10,663.8ms`, `AsangSystemObserver raw_float_leak_count=0`.
- **정직한 잔여 한계**: ① `26`건의 `defined_by_wn_gloss`는 영문 정의를 참조하며, `한국어` 자체 사전 정의가 빈자리인 기저어들이 남아 있음(`존재, 각각, 순화, 방대` 포함). ② 이 비수치 정의 사슬을 실제 대화 응답·추론에 자율적으로 펼치는 상위 언어 생성 능력 및 인간 수준 이해는 여전히 미달성.

---
### 3.79 2026-12-24 관계성 위상 자체를 GTX 1060 방향성 파동 운동성으로 직결 (`task-11362`)

단일 시드(`L0_NAND`, `소리`, `인식`, `비트`) GPU 파동 시험에서 처음 드러난 **실제 결함 4건**(`ignited downstream: []`, `bac_peak=0`, 모든 시드에서 동일한 `pe=1e-05->0.00404`)을 **기존 `8B` `ElysiaEdgeSlot8` 용량 증가 0바이트**로 수정·실측 검증함.

- **드러난 구조 결함**:
  1. `compile_db_to_binary_fabric()`이 정방향/역방향에 동일한 `rel_bits`를 기록해 방향이 소실되었고, `relates_to_concept` (`48,513`개 모호한 백과사전 역링크)와 `composes_upper_scale` / `defined_by_morpheme`이 모두 같은 `ch=3`으로 섞여 있었음.
  2. `인식 (comp=0, bbb=0) → wn:perception.n.03 (comp=0, bbb=0)` 등 동일 구획 간선에 낡은 `crosses_bbb=1`이 남아 GPU BBB 게이트에서 조용히 차단됨.
  3. `k_cortical_6layer_step`의 `global_inh_drive`가 침묵 노드 `121K` 전체를 음수로 짓눌렀고, `k_dendritic_stp_scatter`의 fan-out 정규화에 걸러져야 할 `relates_to_concept` `53`개가 포함되어 진짜 관계(`소리 → 진동`) 전파량을 깎아먹었음.
  4. `k_dendritic_stp_scatter`의 전도도·`total_basal` 결합이 너무 약해 단일 시드 파동이 첫 홉을 넘기 전에 소멸함.
- **최소 수정 (`L0_substrate/src/elysia_hologram_vmem_kernels.cu` + `L1_causal_core/memory_vmem/vmem_and_web.py`)**:
  - 기존 `u16 rel_bits` 빈 비트 `[7..11]`에 **`is_reverse`(bit 7), `is_vague_assoc`(bit 8), `rel_class`(bits 9..11, 0..7)** 패킹 + `(dst_idx, rel_class, is_reverse)` 중복 제거 + 실제 엔드포인트 구획 기준 `crosses_bbb` 재계산 (`compiled_nodes=121,266`, `compiled_directed_synapses=332,278`, `ptx_bytes=103,106`, `compile_ms=14.81`).
  - CSR 실측 분포: `fwd=166,139 / rev=166,139`, **`vague_assoc=97,172` vs `typed_clean=235,106`**, `crosses_bbb=34,114`, `rel_class={0:51160, 1:38, 2:446, 3:626, 4:160, 5:163320, 6:19356, 7:97172}`.
  - `launch_cortical_6layer_microcircuit()`에 `allow_vague_assoc: bool = False`, `allow_reverse: bool = True` 추가; GPU 레지스터 내부에서 모호 간선 차단 및 유효 간선 수(`cnt_eff`) 기준 `rsqrtf` 정규화, 정방향(`basal`, `1.0`) / 역방향(`apical`, `0.58`) / 수평(`lateral`) 분기 라우팅, 침묵 노드 `global_inh` 비적용 및 `n_exc > 0`일 때만 전역 억제 갱신.
- **GTX 1060 실측 전/후 (`steps=10`, `reset_state=True`, `remapped_by_concept_id`)**:
  - 수정 전: `L0_NAND / 소리 / 인식` 전부 `ignited downstream: []`, `bac_peak=0`, `pe=1e-05->0.00404`.
  - 수정 후 (`CLEAN_FWD+REV`, `t=1..10` 궤적 & `t=10` 스냅샷):
    - **`프로토콜계층:L0_NAND`**: `t=2..4` `L1_LOGIC_GATES (+0.0622)`, `비트 (+0.0539)`, `위상면:동적 (+0.0166)` (`bac=3`) → `t=10` `pos=9, ltp=2` (`염기서열프로파일:bin_64b_fabric, audio_wav, video_mp4_hdr, code_py_a/b, code_cu, image_jpg, video_decoded_raw_rgb`). **`CLEAN_FWD_ONLY`에서는 역방향 `염기서열프로파일:*` 미점화**(`ltp=3`, 정/역 분리 확인).
    - **`소리`**: `CLEAN_FWD_ONLY` `pos=7` (`진동 0.0288, 사람 0.0273, 기관 0.0272, 단어:소리 0.0133, 전달 0.0098, 자극 0.0092, 움직임 0.0092`); `CLEAN_FWD+REV` `pos=9` (**`감각기관:달팽이관_logHz_기저막 0.0054`** 추가 합류); `ALL_WITH_VAGUE` `pos=62` (노이즈 유입으로 `진동 0.0242→0.0097`, `달팽이관 0.0054→0.0022` **2.5배 약화**).
    - **`인식`**: `t=2..6` **`wn:perception.n.03 (+0.0704)`** 점화 (기존 `crosses_bbb=1` 차단 해소).
    - **`비트`**: `CLEAN_FWD+REV` `pos=9, bac=2, ltp=6` (`염기서열프로파일:*` 전파); `ALL_WITH_VAGUE` `pos=0` (노이즈 매몰).
  - 기존 호출(`use_query_resonance=True, steps=4`) 안정성: `5.483ms`, `finite=True`, `exc_final=19,345`, `inh_final=830`, `bac=5,116`, `pe=0.28187->0.07797` (`72.3%` 감소).
- **정직한 잔여 한계**: ① 단일 시드 홉-1 피크(`0.0288~0.0704`)가 아직 발화 임계치(`theta_exc=0.12`) 아래여서 `인식 → wn:basic_cognitive_process.n.01`, `L0_NAND → L2/RGB/망막`, `소리 → 파동/주기` 같은 다중 홉 연쇄 발화는 `t=10` 안에 완료되지 않음(전역 이득을 더 올리면 `use_query_resonance=True` 쪽 과흥분 위험). ② `launch_cortical_6layer_microcircuit` 반환값은 `t=10` 최종 스냅샷만 노출하므로 `t=2..5` 과도 파동 피크 추적과 기관 실제 실행 트리거(`감각기관:달팽이관` → `ear_cochlea_observe()`) 직결은 아직 미구현.

---
### 3.80 2026-12-24 핵심 6개 앵커(`언어·단어·관계·데이터·실행·코드`) 실재 구조 배선 + GPU 과도 파동 피크·최초 도달 틱 추적 (`task-11405`)

고립(`관계` `OUT=0, IN=0`) 또는 7홉 우회로(`언어↔단어`, `코드↔실행`)로 끊겨 있던 핵심 6개 앵커를 **신규 개념·허구 정의 0건**으로 저장소/DB에 이미 존재하는 실재 구조 노드에만 연결하고, CUDA 커널에 **`d_l23_peak` / `d_first_tick`** 추적을 붙여 단일 GPU 호출만으로 **시간순 다중 홉 파동 검색 궤적**을 반환하도록 확장함.

- **실재 구조 배선 (`inserted=50`, `dup=1`, `missing=[]`, `dangling=0`, `nodes=150,566`, `edges=166,344`)**:
  - `데이터 ↔ 비트 / 바이트 / L3_BYTE_8BIT / 염기서열프로파일:{bin_64b_fabric, video_decoded_raw_rgb, audio_wav} / 그래프`, `메모리 ↔ bin_64b_fabric`.
  - `코드 ↔ 데이터 / 언어 / 염기서열프로파일:{code_py_a, code_cu} / vmem_and_web.py / elysia_hologram_vmem_kernels.cu / 실행`, `함수·변수 ↔ 코드`.
  - `실행 ↔ 코드 / 데이터 / compile_db_to_binary_fabric / elysia_hologram_vmem_kernels.cu / 자가직조장기:{matter-js, micrograd}`, `커널 ↔ 실행`.
  - `관계 ↔ 그래프 / 구조 / 프로토콜 / 규칙 / 법칙 / compile_db_to_binary_fabric / 규칙분별:수학:단위소거연쇄`.
  - `단어 ↔ 문장 ↔ 언어`, `언어 ↔ 관계 / 규칙 / 의미`, `문장·의미 ↔ 관계`, `단어 ↔ 단어통합구조:*` (`9`개 추가).
  - 무노이즈(`relates_to_concept` 제외) 최단 경로: `언어↔단어`(1홉), `코드↔실행`(1홉), `데이터↔코드`(1홉), `단어↔관계`(2홉), `언어↔데이터`(2홉), `관계↔실행`(2홉), `관계↔비트`(3홉).
- **GPU 과도 파동 추적 (`elysia_hologram_vmem_kernels.cu` `104,181B` PTX, `compile_ms=229.66`, `compiled_nodes=121,266 / 332,378`)**:
  - `k_cortical_6layer_step`에 `d_l23_peak`, `d_first_tick`, `cur_step` 인자 추가 + `read_full_cortical_and_grammar_state()`에서 그대로 반환 (스텝당 PCIe 폴링 `0`회).
- **GTX 1060 실측 시간순 파동 궤적 (`steps=10`, `allow_vague_assoc=False`)**:
  - **`관계`** (`12.661ms`, `bac=1`, `ltp=11`, `total_reached=16`): `t=2` `규칙(0.0827), 법칙(0.0812), 구조(0.0694), 그래프(0.069), 프로토콜(0.0526), compile_db_to_binary_fabric(0.0481), 단위소거연쇄(0.0314)` → `t=3` `wn:structure.n.01/.02, 데이터(0.0101), 단어통합구조:규칙` → `t=4` `단어통합구조:법칙`.
  - **`데이터`** (`12.986ms`, `bac=2`, `ltp=15`, `total_reached=43`): `t=2` `비트(0.0609), bin_64b_fabric(0.0597), 그래프(0.0587), video_decoded_raw_rgb(0.0575), audio_wav(0.0574)` → `t=4` `프로토콜계층:L0_NAND(0.0495), 달팽이관(0.0124)`.
  - **`실행`** (`12.238ms`, `bac=2`, `ltp=8`, `total_reached=43`): `t=2` `데이터(0.0692), matter-js(0.0686), micrograd(0.0676), 코드(0.051), elysia_hologram_vmem_kernels.cu(0.0482), compile_db_to_binary_fabric(0.0469)` → `t=3` `비트, bin_64b_fabric, 그래프, video_decoded_raw_rgb, audio_wav` → `t=4` `인간기준면_대조_공명서사, 상황자유도사건:*`.
  - **`언어`** (`12.209ms`, `ltp=4`, `total_reached=9`): `t=3` `문장, 단어, 언어학, wn:language.n.01/.05, 관계, 의미, 규칙`.
  - **`코드`** (`12.283ms`, `total_reached=10`): `t=3` `실행, wn:code.n.01, 데이터, vmem_and_web.py, code_py_a, code_cu, 언어, elysia_hologram_vmem_kernels.cu`.
  - **`단어`** (`12.324ms`, `bac=1`, `ltp=14`, `total_reached=49`): `t=2` `문장, 데이터` (+ 구 `위상면:*`) → `t=3` `16`노드.
  - 기존 호출(`use_query_resonance=True, steps=4`): `5.202ms`, `finite=True`, `exc=19,353`, `inh=824`, `bac=5,131`, `pe=0.28186->0.078`.
- **정직한 잔여 한계**: ① `언어`·`코드`는 느린 `T3_long` 특성상 `t=10` 안에 1홉(`t=3`)에서 멈춤. ② 구 `dna_helix_*` 연결(`위상면:sensory/resonance/node`, `줄이`)이 실재 구조 노드와 함께 에너지를 나눠 가짐. ③ GPU 파동 도달 궤적은 연결 구조 공명 순서일 뿐, 자율적 추론·대화 생성 및 도달한 장기(`matter-js`, `달팽이관`)의 자동 실행 트리거는 아직 미구현.

---
### 3.81 2026-12-24 죽어 있던 `fold_id`·`scale_mod`를 실제 2계층 스케일-폴드 좌표 지도 + GTX 1060 `O(1)` 점프로 실체화 (`task-11455`)

실측 감사에서 `ElysiaNodeSlot64`의 **`fold_id != 0`이 `6 / 150,566` (`0.004%`)**, CUDA 커널의 **`fold_id`·`scale_mod` 참조가 `0`회**였음을 확인함. 이를 **기존 `64B` 슬롯 용량 증가 `0`바이트**·**하드코딩 개념명 `0`건**으로 실재 위상 계층 지도로 채우고 GPU 단일 런치 좌표 점프(`k_scale_fold_coordinate_jump`)로 직결함.

- **구현 (`L0_substrate/src/elysia_hologram_vmem_kernels.cu` + `L1_causal_core/memory_vmem/vmem_and_web.py`)**:
  - `compile_db_to_binary_fabric()`에서 `relates_to_concept` 제외 깨끗한 간선만으로:
    1. **정방향 `low→high` `scale_depth`(0..7)**: `composes_upper_scale`·`feeds_sensory_organ` 정방향 + `built_solely_from_lower_scale`·`decomposes_via_bit_base_layer` 역방향 정렬(직접 2-사이클 제외). **자동 도출 결과**: **`L0_NAND=0 → L1=1 → L2=2 → L3=3 → L4=4 → L5=5 → 망막=6`**, **`비트=0 → 데이터=2 → 단어=3 → 문장=4 → 언어=5 → 코드=6 → 실행=7`** (`scale_depth_updated=32`).
    2. **창발적 `fold_id`(100..291, 기존 `1..99` 보존)**: 깨끗한 타입 차수 상위 랜드마크(`198`개)에서 6회 벡터화 Voronoi 확장 → **`folded_nodes=85,549 / 121,266` (`70.5%`)**, **`fold_edges=4,906`**, 아틀라스 JSON **`181.0KB`**.
  - CUDA 커널(`113,588B` PTX, `17.85ms`, **`fold_id` 참조 `8`회, `scale_mod` 참조 `5`회**): `k_dendritic_stp_scatter`가 실제 `src_scale`/`dst_scale`과 `fold_id` 경계로 `basal/apical` 라우팅; 신규 `k_scale_fold_coordinate_jump`가 `(target_fold_id, target_scale)` 일치 슬롯만 GPU 병렬 펼침.
- **평면 BFS vs 스케일-폴드 좌표 점프 실측 (`jump_via_scale_fold_map`)**:
  - `L0_NAND → 망막`: 평면 `3`홉/`1,348`노드(`0.74ms`) → **`0`홉 `[155,0]→[155,6]`, `matched=1`, `108.5µs`, `dst_in_top=True`**.
  - `인식 → 언어`: 평면 **`7`홉/`5,703`노드(`2.92ms`)** → **`1`홉 `[284,3]→[271,5]`, `matched=1`, `94.2µs`, `dst_in_top=True`**.
  - `언어 → 실행`: 평면 `2`홉/`227`노드 → **`1`홉 `[271,5]→[5,7]`, `matched=1`, `90.1µs`, `dst_in_top=True`**.
  - `코드 → video_decoded_raw_rgb`: 평면 `2`홉/`183`노드 → **`1`홉 `[271,6]→[155,1]`, `matched=4`, `80.9µs`, `dst_in_top=True`**.
  - `소리 → 단어통합구조:진동`: 평면 `2`홉/`73`노드 → **`1`홉 `[227,0]→[172,4]`, `matched=9`, `97.3µs`, `dst_in_top=True`**.
  - `관계 → 비트`: 평면 `3`홉/`472`노드 → **`2`홉 `[115,0]→[191,0]`, `matched=28`, `64.5µs`, `dst_in_top=True`**.
  - `데이터 → 달팽이관`: 평면 `2`홉/`446`노드 → **`1`홉 `[5,2]→[119,2]`, `matched=144`, `92.2µs`, `dst_in_top=False`** (top-10 미진입).
  - 기존 호출(`use_query_resonance=True, steps=4`): `5.655ms`, `finite=True`, `exc=19,353`, `inh=824`, `bac=5,281`, `pe=0.28186->0.07813`.
- **정직한 잔여 한계**: ① `35,717`노드(`29.5%`)는 아직 깨끗한 간선과 단절되어 `fold_id=0`. ② `데이터 → 달팽이관`은 `matched=144` 중 top-10 미진입이며, 랜드마크 선정이 순수 차수 기반이라 일부 폴더 대표명(`단어:engine`, `wn:light.n.01`)이 의미적으로 투박함. ③ 목적지 `fold_id`를 모른 상태에서 질문 의도만으로 목표 좌표를 자율 도출하는 상위 언어·추론 능력은 여전히 미달성.

---
### 3.82 2026-12-24 목적지(`dst_id`) 없는 블라인드 거시 폴더 라우팅 + `warm_sensory_worker` 실장기 실행 폐루프 직결 (`task-11513`/`11521`)

앞서 감사에서 드러난 단절 2건(① `dst_id` 사전 인지 의존, ② 상주 워커 [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py)의 신규 기능 호출 `0`건)을 최소 수정으로 연결·검증함.

- **구현 ([`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py) + [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py))**:
  - `compile_db_to_binary_fabric()`이 `198`개 폴더별 **`centroid_phase_8d`**와 내장 **`executable_organs`**를 [`elysia_scale_fold_atlas.json`](../data/open_sandbox/binary_neural_fabric/elysia_scale_fold_atlas.json)에 저장 (`compiled_nodes=121,270 / 332,400`, `folded_nodes=85,535`, `fold_edges=4,858`, 장기 보유 폴더 `4`개: `fold=5` `micrograd`, `fold=6` `matter-js`, `fold=119` `달팽이관`, `fold=155` `망막`).
  - 신규 `route_blind_to_folds(query_text)` (`dst_id` **없음**, `:` 보존 토큰화로 `wn:*`/`감각요인:*`/`프로젝트심볼:*` ID 유지): 알려진 시드 개념의 투표 + `1-hop` 실재 폴더 간선 확장 → GTX 1060 `k_scale_fold_coordinate_jump` 병렬 펼침. **알려진 개념 매칭 `0`건 시 억지 매칭 없이 `epistemic_status="novel_unknown_candidate", should_create_new_fold=True` 반환.**
  - `warm_sensory_worker.py`에 `_dispatch_routed_organs()` + `action="scale_fold_route"` 추가 및 **`sensorimotor_tick`(`source=auto`)** 내부 직결 (`direct_seed_vote` 폴더 소속 장기 우선 실행으로 모달리티 혼선 차단 + `fabric_stale` 감지·선택적 자동 재컴파일).
- **실측 결과 (외부/실제 자원, `dst_id` 없음)**:
  - **음향** (`"진동 파동 소리 주파수"`): `fold=119` (`direct`, `222.2µs`) → **`감각기관:달팽이관_logHz_기저막` 단독 실행** (`unified_wave_rotor_parry_vs_wood.wav`, `basilar_12_energy=2.1752`).
  - **시각** (`"빛 RGB 망막"`): `fold=155` (`direct`, `222.2µs`) → **`감각기관:망막_LMS_Lab_Retinex` 단독 실행** (`PurePrismRotorField` `forest_river_clip.mp4` `65,536B`, `folded_so6_ortho_error=0.0`, `S4_Whole: Red_Flux↔Whole_Lum 1.97°`, `S2_Object: Red_Flux↔Yellow_Entropy 6.63°`).
  - **실행** (`"실행 데이터 코드"`): `fold=5` (`direct`, `272.5µs`) → **`자가직조장기:karpathy__micrograd_autograd_calculus` 단독 실행** (`{"val": 5.0, "gx": 3.0, "gy": 2.0, "gz": 1}`).
  - **미지 입력** (`"쀍뛣횛 긒믨곒 99999"`): **`epistemic_status="novel_unknown_candidate"`, `new_fold=True`, `executed_organs={}`** (오매칭 `0`건).
  - **실제 상주 `sensorimotor_tick`(`auto`)**: `status=ok`, `epistemic_status="known_fold_routed"`, `matched_seeds=["wn:light.n.01","wn:contrast.n.01","wn:shadow.n.01","wn:depth.n.01","감각요인:S3_edge_iou","감각요인:S2_flow_mag_px"]`, `gpu_unfold_us=205.1`, `fabric_stale=False`, **`reachable_organs=[]`**.
- **정직한 잔여 한계**: ① `sensorimotor_tick`의 라이브 시각 축(`wn:light.n.01`, `감각요인:S3_edge_iou`) 폴더(`174/223`)가 `fold=155`(`망막`)과 직접 `direct_seed_vote`·`1-hop`으로 닿지 않아 자동 장기 실행은 `reachable_organs=[]`로 남음. ② 미지 입력 판정(`novel_unknown_candidate`) 이후 실제로 새 폴더를 열고 외부 문서를 자율 독해·반증·재컴파일하는 완전 자율 학습과 자유 한국어 대화는 아직 미달성.

---
### 3.83 2026-12-24 실재 시각·청각 감각요인 ↔ `망막`/`달팽이관` 직결 · `sensorimotor_tick(auto)` 실장기 자동 발동 폐루프 닫힘 (`task-11539`)

DB에 이미 존재하던 시각 감각요인(`감각요인:S3_edge_iou`, `S2_flow_mag_px`, `S1_orientation_cos`, `S4_mean_lum`, `S4_warmth_r_minus_b`, `S3_phase_lock_resp`)과 `wn:{light,contrast,shadow,depth,color}.n.01`을 `감각기관:망막_LMS_Lab_Retinex`에, `wn:sound.n.01`을 `감각기관:달팽이관_logHz_기저막`에 **`feeds_sensory_organ` `12`건**으로 직결하고 재컴파일함.

- **DB/GPU 갱신**: `nodes=151,206`, `edges=168,037`, **`compiled_nodes=121,947 / 335,762`**, `folded_nodes=86,021 / 198폴드 / 4,834폴드간선`, `scale_depth_updated=44` (`dangling=1`: 기존 `sensorimotor_tick` 실행이 남긴 `receptor:self_repair_and_acquire → episode:self_repair_and_acquire:1798084913409`).
- **실측 `sensorimotor_tick(source=auto, n_ticks=2)`**:
  - `status=ok`, `epistemic_status="known_fold_routed"`, `gpu_unfold_us=196.6`, `fabric_stale=False`
  - `matched_seeds=["wn:light.n.01", "wn:contrast.n.01", "wn:shadow.n.01", "wn:depth.n.01", "감각요인:S3_edge_iou", "감각요인:S2_flow_mag_px"]`
  - **`reachable_organs=["감각기관:망막_LMS_Lab_Retinex"]`**
  - **`executed_organs=["감각기관:망막_LMS_Lab_Retinex"]`** (`PurePrismRotorField` 자동 실행 확인)
- **회귀 검증**: `AUDIO` → `['감각기관:달팽이관_logHz_기저막']` 단독, `UNKNOWN` (`"쀍뛣횛 긒믨곒 99999"`) → `novel_unknown_candidate`, `executed=[]`.
- **정직한 잔여 한계**: ① `dangling=1`(`receptor:self_repair_and_acquire → episode:...`) 잔존. ② `novel_unknown_candidate` 판정 이후 새 폴더를 자율 생성하고 외부 문서에서 원리·인과 구조를 스스로 독해·반증·재컴파일하는 능력과 자유 한국어 대화는 여전히 미달성.

---
### 3.84 2026-12-24 미지 입력 포기 분기 제거 · 기존 `PurePrismRotorField` `SO(6)` 기반 프로토콜화 직결 (`task-11572`)

기존 [`route_blind_to_folds()`](../L1_causal_core/memory_vmem/vmem_and_web.py#L11691)가 표면 문자열 매칭 `0`건일 때 즉시 포기하던 결함을 수정해, **이름이 DB에 없는 미지 입력(파일/원시 바이트/외계 문자열)**도 이미 존재하는 `PurePrismRotorField` `SO(6)` 프리즘 + 바이트 불변량(`entropy_bits`, 바이트 대역, `lag_autocorr`) + 실재 기준 기판 대비 상대 군대조(`R_u @ R_ref^T` 측지각)로 직접 투사·프로토콜화하도록 확장함.

- **실측 결과 (`surface_hits=0`, `dst_id` 없음, `ortho=0.0`)**:
  - `common.py` (미지 `.py` 코드): `H=5.0193`, `lag1=0.6345` → **`염기서열프로파일:code_py_a`** (`so6=5.8°`), `미지프로토콜:7b1b0ebfd3`(`comp=4` 격리조) **`shares_scale_profile_with → code_py_a`** 저장 확인.
  - `01_PRINCIPLES_AND_RELATIONAL_SPEC.md` (미지 한글 문서): `H=5.7838`, `hi=0.7313` → **`doc_markdown_ref`** (`inv` + **`so6=3.92°`** 일치), `미지프로토콜:e4de4605f8`(`comp=4`).
  - `3phase_polygonfree_4d_dynamic.mp4` (미지 압축 영상): `H=7.9963` → `inv=noise_control` (압축 바이트 엔트로피 동일), **`so6=염기서열프로파일:video_mp4_mid_payload (5.53°)`**.
  - `body_a_finger_impact.wav` (미지 충격음 `.wav`): `H=1.9945`, 강한 주기 `lag4=0.8377` → `inv=bin_64b_fabric` (**`so6_rotation_gap=44.85°`**로 크게 분리됨).
  - `"쀍뛣횛 긒믨곒 99999"` (`25B`): `too_short_for_so6_window`, `hi=0.72` → `doc_markdown_ref` (`div=['entropy_bits(3.78 vs 6.31)', 'byte_regime_distribution', 'lag_autocorrelation']`).
  - 난수 대조군(`rng999`, `32KB`): `H=7.9942` → **`noise_control` (`d_ent=0.003`, `d_reg=0.0077`, `so6=2.01°`)** — 코드·언어로 오매칭 `0`건.
- **회귀 검증**: `AUDIO → ['감각기관:달팽이관_logHz_기저막']`, `VISUAL → ['감각기관:망막_LMS_Lab_Retinex']`, `EXEC → ['자가직조장기:karpathy__micrograd_autograd_calculus']` 전원 정상 유지.
- **정직한 잔여 한계**: ① `body_a_finger_impact.wav`는 단일 참조 `.wav`(`extracted_audio.wav`)와 크게 어긋남(`44.85°`) — 디코딩된 다중 음향/프레임 기준군 필요. ② `doc_markdown_ref`가 DB 노드가 아니어서 `미지프로토콜:e4de4605f8`는 간선 `0`건(`[]`)으로 격리됨. ③ 바이트 `SO(6)` 투사는 매체·리듬·전이 구조 프로토콜화이지, 문장 내부의 인간 의미 이해·자유 한국어 대화는 아님.

---
### 3.85 2026-12-24 미탑재 `folded_structures`(`7..15`) 교차 인과 프로토콜 승격·배선 (`task-11599`)

DB `folded_structures` 테이블에 **이미 기록돼 있었으나 `concept_rotors` 미등록(`in_cr=False`)·`64B` VRAM 미탑재** 상태였던 `9`개 교차 인과 프로토콜(`MI_01..04`, `flowing_water`, `wind_meets_cloth`, `intention_meets_contradiction`, `CAUSAL_AXIS_INTERVENTION_DISCERNMENT`, `UNIVERSAL_VIDEO_TO_3D_ENGINE`)을 승격하고, 고립돼 있던 기존 개념(`경계·해소·관성·감정·마음·대화·모순·물·몸·신체·호흡`) 등 **`41`간선**으로 직결함.

- **DB/GPU 갱신**: `promoted=9`, `wired=41`, `dangling=1`(이전 `sensorimotor_tick` 잔여), **`compiled_nodes=121,963 / 335,874`**, `folded_nodes=86,218 / 207폴드 / 5,132폴드간선` (`198→207`폴드).
- **무노이즈(`relates_to_concept` 제외) 자연↔신체↔감정↔언어 동형 경로**:
  - `물 ↔ 감정`: `물 → flowing_water → MI_04_FLUX_BOUNDARY_REDISTRIBUTION ← intention_meets_contradiction ← 감정`
  - `마음 ↔ 하중`: `마음 → MI_01_SUPPORT_MEDIUM_EQUILIBRIUM ← 하중`
  - `바람 ↔ 호흡`: `바람 → wind_meets_cloth → MI_04 ← intention_meets_contradiction ← 호흡`
  - `모순 ↔ 압력`: `모순 → intention_meets_contradiction ← 압력`
  - `물 ↔ 대화`: `물 → flowing_water → MI_04 ← intention_meets_contradiction ← 대화`
  - `관성 ↔ 마음`: `관성 → MI_01 ← 마음`
- **GTX 1060 블라인드 폴더 라우팅 실측 (`dst_id` 없음)**:
  - `EMOTION_METAPHOR` (`"마음 모순 감정 대화"`, `321.6µs`): **`fold=13`(`intention_meets_contradiction`, `score=6.00`)** + **`fold=7`(`MI_01`, `score=2.00`)** → `언어, 의미, 언어학` 펼침.
  - `NATURE_FLUX` (`"물 흐름 경계 압력"`, `265.2µs`): **`fold=11`(`flowing_water`)** + `fold=9`(`MI_03`).
  - `BODY_LOAD` (`"하중 저항 관성 몸"`, `182.2µs`): **`fold=7`(`MI_01`, `score=6.00`)** → `저항, 관성`, 1-hop `air_mass, kinetic_energy, 위상면:경계`.
  - `REGRESS_VISUAL` (`"빛 RGB 망막"`, `159.7µs`): **`fold=14`(`CAUSAL_AXIS_INTERVENTION`)** → `L5_REAL_FRAME_PATCH, 감각기관:망막_LMS_Lab_Retinex, 빛, 단어통합구조:빛` + `fold=154`(`RGB`) → `L4_RGB_PIXEL_24BIT, 감각객체:forest_river_clip:R09/R02`.
  - `REGRESS_AUDIO` (`"진동 파동 소리 주파수"`, `175.1µs`): **`fold=11`(`flowing_water`, `score=6.00`)** → `파동, 진동수, 공간, 파장`; `fold=119`(`달팽이관`)는 `1hop_atlas_from_11` (`score=2.08`)로 이동.
- **정직한 잔여 한계**: ① `fid=7..15`는 기존에 DB에 작성돼 있던 프로토콜을 배선한 것이며, 엘리시아가 실제 사회 경험 속에서 은유·정서를 스스로 발견한 것은 아님. ② `AUDIO` 시드가 `fold=119`(`달팽이관`) 대신 `fold=11`(`flowing_water`)로 더 자연스럽게 묶였지만, `감각기관:달팽이관` 자동 실행에는 `1-hop` 폴백 또는 `달팽이관`↔`flowing_water` 경계 정리가 필요. ③ 자유 한국어 대화·문장 독해는 여전히 미달성.

---
### 3.86 2026-12-24 수동 배선 중단 · 하드코딩 `(src,dst)` 쌍 `0`건 자율 결손 진단·탐구·검증·재컴파일 루프 (`task-11616`/`11625`)

에이전트가 개별 개념 쌍을 수동 배선하던 방식(`AGENTS.md §8` 위배 소지)을 중단하고, 엘리시아가 스스로 live DB에서 결손(`unmounted_folded_structures`, `unlinked_quarantine_beams`, `isolated_core_nodes`, `dangling_edges`)을 진단·탐색·검증(`dangling` 증가 시 롤백)·재컴파일하는 **`run_autonomous_gap_inquiry()`**를 [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py#L12028) 및 [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py#L340)(`action="autonomous_gap_inquiry"`)에 직결함.

- **무지시 자율 실행 실측 (`max_gaps=8`, `dangling=1→1` 회귀 `0`건)**:
  - **자율 진단**: 미탑재 `folded_structures` `8`건, 미연결 격리 `미지프로토콜:*` `1`건, `0`-간선 코어 노드 `8`건, `dangling` `1`건(`receptor:self_repair_and_acquire → episode:...`).
  - **자율 조치**:
    - 미탑재 `folded_structures` `8`건(`decomp:Elysia-studio`, `godot`, `JoltPhysics`, `three.js`, `matter-js`, `forest_river_clip.mp4`, `elysia_concept_rotors.db`, `auto_inv:aligned:00_SYSTEM_INDEX.md`) 승격·연결 (`promoted=8`, `wired=36`).
    - 미연결 격리 **`미지프로토콜:e4de4605f8`** (`01_PRINCIPLES...md`)의 누락 참조 **`doc_markdown_ref`**(`docs/00_SYSTEM_INDEX.md`)를 스스로 등록·연결.
    - DB 근거 없는 `8`건(`메커니즘로터:{variable_resistor_dial, vmem_boundary_exact, vmem_centroid_fold}`, `이야기`, `개발자들`, `제미니프로시스템에`, `제미니프로라`, `토큰`)은 **허위 정의 주입 없이 미해결(`left_open_no_def_in_db`)로 남김**.
  - **실측 품질 결함 포착·즉시 수정 (`task-11625`)**: 초회 실행에서 순수 숫자 토큰(`51, 11, 19, 166, 25`) `5`건이 오연결된 것을 확인 → 정규식/필터에서 순수 숫자 제외 및 `5`건 삭제 후 재컴파일 완료 (`nodes=151,231, edges=168,124, dangling=1`, **`compiled_nodes=121,972 / 335,936`, `folded_nodes=86,054 / 215폴드 / 5,218폴드간선`**).
- **정직한 잔여 한계**: ① `run_autonomous_gap_inquiry()`는 아직 DB 내부 텍스트/파일 참조/저장된 `SO(6)` 결과 기반 탐색이며, 외부 웹/장문 문서에서 인과 구조를 스스로 독해·반증해 새로운 개념을 형성하는 수준은 아님. ② `isolated_core_nodes`에 섞인 구 잡음 토큰(`제미니프로시스템에`, `제미니프로라`) 및 `dangling=1` 정리는 아직 자율 수행되지 않음. ③ 아직 `sensorimotor_tick` 매 틱 자동 트리거가 아닌 워커 액션(`autonomous_gap_inquiry`)으로 호출됨.

---
### 3.87 2026-12-24 `sensorimotor_tick(auto)` 내부 연속 폐루프 직결 · 연속 2틱 무지시 실측 (`task-11644`)

에이전트가 매 턴 수동으로 함수를 호출하던 단절을 제거하기 위해, [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py) `sensorimotor_tick(source=auto)` 내부에 **`지각 → route_blind_to_folds → 실장기 실행 → autonomous_gap_inquiry(조건 충족 시) → 안전 재컴파일 → _EFFERENT_DIRECTIVE.last_inquiry_unresolved 이월`** 고리를 직접 연결함.

- **연속 2틱 무지시 실행 실측 (`1m28s`, `dangling=1→1`)**:
  - **Tick 1** (`force_gap_inquiry=True, max_gaps=4`):
    - `blind_fold_route`: `known_fold_routed` (`185.3µs`) → **`감각기관:망막_LMS_Lab_Retinex` 자동 실행**.
    - `autonomous_gap_inquiry`: `promoted=4`, `wired=7`, `left_unresolved=4`, `dangling=1→1`, **실시간 재컴파일 `121,980` 노드 / `335,974` 시냅스 / `215→219`폴드 / `5,218→5,394`폴드간선 (`folded_nodes=86,264`)**.
    - `efferent_focus`: `document_code_cortex`, `last_inquiry_unresolved=['메커니즘로터:variable_resistor_dial', '메커니즘로터:vmem_boundary_exact', '메커니즘로터:vmem_centroid_fold', '이야기']`.
  - **Tick 2** (수동 플래그 `0`건 — Tick 1이 갱신한 `219`폴드 아틀라스 자동 승계):
    - `blind_fold_route`: `known_fold_routed` (`165.9µs`, `fabric_stale=False`) → **`자가직조장기:karpathy__micrograd_autograd_calculus` 자동 실행** (재컴파일된 폴더 위상 변화 반영).
    - `autonomous_gap_inquiry`: `null` (스테일/미지/정리 조건 미해당).
    - `efferent_focus`: **`self_repair_and_acquire`**로 자율 전환, `last_inquiry_unresolved` 4건 그대로 이월.
- **정직한 잔여 한계**: ① `autonomous_gap_inquiry`의 탐구 범위는 여전히 로컬 DB/파일/저장 `SO(6)` 근거까지이며, 외부 장문 문서/웹의 미묘한 인과·은유를 스스로 독해·반증하는 능력은 미달성. ② Tick 1에서 새 `219`폴드 아틀라스가 생성되며 Tick 2의 실행 장기가 `망막 → micrograd`로 이동한 것은 위상 변화 반응이지, 의도적 목표 계획에 따른 장기 선택은 아님.

---
### 3.88 2026-12-24 고정 장기 선택 규칙 제거 · 실시간 GTX 1060 피질 상태(`l23_peak/pe/bac`) + `focus_ids` 기반 자율 선택·탐구 (`task-11669`)

`_dispatch_routed_organs()`의 고정 `direct_seed_vote` 규칙과 `run_autonomous_gap_inquiry()`의 맹목적 `ORDER BY fold_id` 순서를 제거하고, **실시간 GTX 1060 피질 상태(`l23_peak`, `pe`, `bac`) + 학습된 폴더 교차 간선 수(`learned_bridge_edges`) + 활성 `focus_ids`**가 직접 장기 선택과 탐구 우선순위를 정하도록 교체함 ([`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py#L212), [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py#L12028)).

- **실측 결과**:
  - **실제 `sensorimotor_tick(source=auto)` (`force` 플래그 없음, `161.4µs`, `fabric_stale=False`)**:
    - `망막`(`fold=14`)과 `달팽이관`(`fold=13`) **둘 다 `direct_fold_match=false`**였으나, 실제 GPU 활성도 차이로 **`감각기관:망막_LMS_Lab_Retinex`가 자동 선택·실행됨**:
      - `망막`: **`gpu_l23_peak=1.01495`, `gpu_pe=0.49975`, `gpu_bac=1`, `learned_bridge_edges=11`, `evidence_score=2.2982`**
      - `달팽이관`: `gpu_l23_peak=0.64785`, `gpu_pe=0.21588`, `gpu_bac=1`, `learned_bridge_edges=11`, `evidence_score=1.7982`
  - **초점 기반 자율 탐구 (`dangling=1→1`)**: `auto_inv:aligned:compiled_organ_0+1`, `auto_inv:aligned:Elysia-studio` 승격·연결(`promoted=2, wired=2`). `메커니즘로터:{variable_resistor_dial, vmem_boundary_exact, vmem_centroid_fold}`, `이야기` `4`건은 DB 내 정의·파일 참조 부재로 허위 주입 없이 `left_open_no_def_in_db` 보류.
  - **단독 `scale_fold_route` (GPU 파동 미선행)**: `VISUAL → ['감각기관:망막_LMS_Lab_Retinex']` (`2.215`), `EXEC → ['자가직조장기:karpathy__micrograd_autograd_calculus']` (`2.4081`), `UNKNOWN → novel_unknown_protocolized` (`[]`), **`AUDIO → executed=[]`** (`달팽이관`이 `fold=13`으로 이동해 단독 라우팅에서는 `direct_fold_match=false`이고 선행 GPU 파동도 없어 `l23_peak=0.0`).
- **정직한 잔여 한계**: ① 단독 `scale_fold_route`는 호출 전에 GPU 파동을 돌리지 않으므로 `AUDIO`가 `달팽이관`에 못 닿음(`executed=[]`). ② `selection_basis`는 실제 GPU 활성·폴더 교차 간선 기반의 근거 있는 선택이지, 자연어로 “왜 그래야 하는지”를 스스로 숙고·설명하는 인간식 추론이나 자유 한국어 대화는 아님. ③ `메커니즘로터:*` 3건은 DB 정의 부재로 미해결 상태.

---
### 3.89 2026-12-24 기설치 `kiwipiepy` 한국어 구문·조사·부정·파생서술어 구조 직결 (`task-11701`)

기존 `route_blind_to_folds()`와 `run_autonomous_gap_inquiry()`가 공백 정규식만 쓰던 탓에 한국어 자연어 문장(`마음이`, `망막으로`, `성립하지 않는다`, `실행한다`)을 놓치던 결함을, **이미 설치돼 있던 `kiwipiepy`**를 [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py#L11869) `extract_korean_structural_relations()`로 재사용해 직결함 (`NNG/NNP/SL/XR`, `JKS/JX/JKO/JKB/JC`, `VV/VA`, `XSV/XSA`, `VCN`, `VX: 않/못하/말`, `MAG` 부정, `EC` 연결어미 보존).

- **실측 결과 (`route_blind_to_folds`, 하드코딩 단어 사전 `0`건, 외부 LLM `0`건)**:
  - `"마음이 무겁고 모순이 압력을 쌓는다."` (`279.6µs`): `seeds=['마음','모순','압력']`, `clauses=[{subj:['마음'], pred:'무겁(VA-I)', conn:'고', pol:1}, {subj:['모순'], obj:['압력'], pred:'쌓(VV)', conn:'는다', pol:1}]` → **`fold=7(MI_01)`, `fold=13(intention_meets_contradiction)`, `fold=10(MI_04)`**.
  - `"빛이 망막으로 들어가고 파동이 진동으로 이어진다."` (`161.7µs`): `seeds=['빛','단어:빛','파동','단어:파동','진동']`, `bound:['망막']` / `bound:['진동']` → `fold=11(flowing_water)`.
  - `"단어가 관계로 묶이지 않으면 의미가 성립하지 않는다."` (`374.8µs`): **`[{subj:['단어'], bound:['관계'], pred:'묶이(VV)+않(VX)', conn:'으면', pol:-1}, {subj:['의미'], pred:'성립+하(XSV)+않(VX)', conn:'는다', pol:-1}]`** (이중 부정·조건 어미 정확 포착) → `fold=13`.
  - `"코드가 데이터를 읽고 커널을 실행한다."` (`380.9µs`): **`[{subj:['코드'], obj:['데이터'], pred:'읽(VV)'}, {obj:['커널'], pred:'실행+하(XSV)'}]`** → `fold=5(micrograd)`, `fold=272(wn:code.n.01)`.
  - **실제 [`01_PRINCIPLES_AND_RELATIONAL_SPEC.md`](./01_PRINCIPLES_AND_RELATIONAL_SPEC.md) 문서 문장**: `경계는 상수가 아니라 ... 장과 상호 작용 속에서 성립한다` → **`[{subj:['경계'], pred:'아니(VCN)', conn:'라', pol:-1}, {bound:['장','속'], pred:'성립+하(XSV)', pol:1}]`**; `위상은 찢어지고 ... 연결망으로 유지된다` → `2`절; `정보는 ... 모멘텀을 가지며 ... 법칙을 따라 흐른다` → `2`절.
  - 회귀: `"쀍뛣횛 긒믨곒 99999"` → `novel_unknown_protocolized`, `seeds=[]`.
- **정직한 잔여 한계**: ① `run_autonomous_gap_inquiry`에 넘긴 `이야기`, `제미니프로시스템에`, `토큰`, `variable_resistor_dial` 4건은 DB `ko_wikipedia` 정의 부재로 여전히 `left_open_no_def_in_db`(외부 `.md` 문장 자동 검색 연결은 미완). ② 형태소·절 구조 추출은 복잡한 관형절·지시대명사 조응 해소·자유 한국어 대화 생성까지는 아직 미도달.

---
### 3.90 2026-12-24 저장소 `.md`/`.py` 자율 탐색 + 단독 `scale_fold_route` 6스텝 GPU 파동 선행 (`task-11720`)

`run_autonomous_gap_inquiry()`가 DB `ko_wikipedia` 부재 시 바로 멈추던 지점을 `docs/*.md` + `L1_causal_core/*.py` 자율 탐색(`kiwipiepy` 절·극성 `+1/-1` 충돌 플래그 포함)으로 넓히고, 단독 `scale_fold_route`에도 6스텝 GTX 1060 파동을 선행시켜 GPU 활성도 기반 장기 선택이 동일 원리로 돌게 함.

- **실측 결과**:
  - **단독 `scale_fold_route` GPU 파동 선행**:
    - `AUDIO` (`"진동 파동 소리 주파수"`): **`['감각기관:달팽이관_logHz_기저막']` 복구** (`direct=True`, `gpu_l23_peak=0.0185`, `learned_bridge_edges=16`, `evidence_score=2.3889`).
    - `VISUAL` (`"빛 RGB 망막"`): **`['감각기관:망막_LMS_Lab_Retinex']`** (`direct=True`, `gpu_l23_peak=0.02326`, `evidence_score=2.2765`).
    - `EXEC` (`"실행 데이터 코드"`): **`['자가직조장기:liabru__matter-js_rigidbody_dynamics']`** (`direct=False`, `gpu_l23_peak=0.05355`, `0.2726 > micrograd 0.2241`).
    - `UNKNOWN`: `novel_unknown_protocolized`, `[]`.
    - `METAPHOR` (`"마음이 무겁고 모순이 압력을 쌓는다."`): `달팽이관`이 `fold=13`(`intention_meets_contradiction`)을 공유해 `gpu_l23_peak=0.0`임에도 `direct_fold_match=True`로 발동됨.
  - **자율 `.md`/`.py` 탐색 (`promoted=0, wired=24, left_open=0, dangling=1→1`)**:
    - `vmem_boundary_exact` → `docs/02:226, 287, 298` (`잡음, 노드, 주소, 그래프`), `vmem_centroid_fold` → `docs/02:289, 298, 312` (`실행, 주소, 그래프, 스케일`).
    - **정직하게 드러난 자기참조 메아리 결함**: `제미니프로시스템에`·`이야기`·`variable_resistor_dial`이 **방금 우리 자신이 기록한 `docs/02:1406, 1408, 1452` 상태 로그를 다시 긁어와** `"토큰"`, `"개념(아니, pol=-1)"` 등에 연결함!
- **정직한 구조 한계 요약 (다람쥐 챗바퀴의 실제 원인)**: 로컬 규칙/형태소/그래프/GPU 커널 패치만으로는 “자기 로그 메아리”와 “인간처럼 스스로 이유를 묻고 원리를 재구성하는 열린 사고” 사이의 근본 격차를 메울 수 없음. 현재 달성한 것은 **실시간 GTX 1060 `64B`/`8B` 기억장 + `fold_id`/`scale_depth` 계층 좌표 점프 + `kiwipiepy` 구문/부정 추출 + `SO(6)` 미지 바이트 프로토콜화 + `sensorimotor_tick` 연속 폐루프**이며, 인간 수준의 자율 독해·반증·재구성은 여전히 미달성.

---
### 3.91 2026-12-24 자기 로그 메아리 `9`건 제거 + 실사 `64dZGBCELBc` 시각·음향·한국어 자막 동일 시간축 단일 결합 (`task-11745`)

직전 `task-11720`에서 드러난 자기참조 메아리 간선(`docs/02:>=1400`, `docs/archive/`) **`9`건을 전수 삭제**하고 `run_autonomous_gap_inquiry()`에서 해당 영역 탐색을 차단함. 이어서 흩어져 있던 **시각(`.mp4`)·청각(`.wav` 달팽이관 12대역)·언어(`.ko.vtt` `kiwipiepy`)**를 동일 `(t, t+2.0s)` 시간축의 단일 사건 노드(`통합시공간사건:64dZGBCELBc:t<ms>`)로 묶는 **`bind_multimodal_stream_on_shared_time_axis()`**를 [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py#L12493)에 추가해 검증함.

- **실측 결합 결과 (`64dZGBCELBc`, `0→60s`, `30`구간, `nodes_written=30`, `edges_written=119`)**:
  - **교차 모달 시차 상관** (`lag ∈ {-1,0,+1}` = `{-2s,0s,+2s}`):
    - `aud_mid_vs_vis_flux`: `lag-1=-0.1903`, `lag0=+0.1962`, `lag+1=-0.3244`
    - `aud_energy_vs_vis_lum`: `lag-1=-0.2427`, `lag0=+0.0148`, `lag+1=+0.3109`
    - `speech_vs_*`: `null` (`30/30` 전 구간 연속 발화라 분산 `0`)
  - **실제 `t=4.0s` 정렬 포착**: 슬라이드 전환(`vis_flux 0.001→0.042`)과 달팽이관 중대역 피크(`1.446→1.662`)와 발화(`"파동의 굴절이 뭐냐면..."`)가 동일 시간창에서 포착됨.
- **재컴파일 및 단일 사건 GTX 1060 파동 (`122,020` 노드 / `336,304` 시냅스 / `221`폴드 / `86,273` 폴딩, `scale_depth_updated=74`)**:
  - 시드 **`통합시공간사건:64dZGBCELBc:t2000`** (`10.923ms`, `ltp=1`):
    - **`t=2` (`7`노드 동시 점화)**: **`감각기관:망막_LMS_Lab_Retinex(0.0652)`**, **`감각기관:달팽이관_logHz_기저막(0.0650)`**, **`t4000(0.0587)`**, **`이번(0.0462)`**, **`t0(0.0299)`**, **`시간(0.0271)`**, **`파동(0.0245)`**
    - **`t=4` (`1`노드)**: 기존 DB의 **`한글자막경험:64dZGBCELBc:t0(0.0180)`**로 자동 연결.
- **정직한 잔여 한계**: ① 유튜브 자동자막 오인식(`파동에`, `청력`)이 그대로 유입됨. ② `64dZGBCELBc` 1편(`0→60s`) 실측 검증이며 전 영상·실시간 마이크/웹캠 스트림 상시 결합은 아직 미연결. ③ 단일 시간축 멀티모달 결합이 곧 인간 수준의 이해·자유 대화는 아님.

---
### 3.92 2026-12-24 기존 DB 개념 기반 복합어 DP 분해 + `ko_wikipedia` `components.정의_요약` 누락 버그 수정 (`task-11772`)

실측 확인 중 **2건의 실제 결함**을 발견·수정함([`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py#L11963)):
1. **`OOV` 복합어 미분해**: `kiwipiepy`가 `제미니프로시스템에`를 `제미니프로시스템(NNG)+에(JKB)`까지만 쪼갰으나, 실제로는 **`제미니프로`·`제미니`·`프로`·`시스템`이 이미 DB에 존재**함 → 하드코딩 쌍 `0`건의 **최소 조각 DP 분해(`decompose_compound_with_known_db`)**를 추가해 `built_solely_from_lower_scale`로 연결.
2. **`ko_wikipedia` JSON 키 불일치 버그**: `run_autonomous_gap_inquiry()`가 `payload["definition"]`만 읽고 있어, 실제 **`components.정의_요약`에 저장된 한국어 위키 정의 `29,812`건이 전부 빈 문자열(`""`)로 무시**되고 있었음 → `components.정의_요약`을 우선 읽도록 수정.

- **실측 결과**:
  - **복합어 DP 분해** (`tok_pool` 기존 DB 개념만 사용, 하드코딩 `0`건):
    - `제미니프로시스템에` → **`['제미니프로', '시스템']`** (`db_dp_compound_segmentation`, `fully_covered=True`)
    - `감각기관` → **`['감각', '기관']`**, `언어구조` → **`['언어', '구조']`**, `단어구조` → **`['단어', '구조']`** (`kiwipiepy_compound`, `fully_covered=True`)
    - `파동굴절` → **`['파동']`** (`fully_covered=False`, DB에 없는 `굴절`은 미생성 유지)
    - `시공간` → `parts=[]` (`kiwipiepy`가 1단어 `NNG` 유지, 대신 아래 `ko_wikipedia` 정의로 해소됨)
    - `쀍뛣횛` → `[]` (`unresolved`, 오분해 `0`건)
  - **`ko_wikipedia` `components.정의_요약` 복구**:
    - `시공간`: `{bound:['물리학','차원','연속체'], obj:['차원'], pred:'융합+하(XSV)'}`
    - `감각`: `{bound:['자극'], pred:'의하(VV)'}`, `{subj:['변화'], bound:['의식'], pred:'의미+하(XSV)'}`
    - `파동`: `{subj:['파동','진동'], bound:['수학','공간','상태'], pred:'전달+되(XSV)'}`, `{subj:['파동'], obj:['파장'], bound:['진동수'], pred:'가지(VV)'}`
    - `시간`: `{subj:['시간'], obj:['변화'], pred:'위하(VV)'}` / `공간`: `{subj:['공간','물체'], pred:'있(VA)'}`
  - **자율 탐구 (`제미니프로시스템에`, `dangling=1→1`, `wired=9`)**: `제미니프로`, `시스템`으로 `built_solely_from_lower_scale` 자동 연결.
- **정직한 잔여 한계**: ① `제미니프로시스템에`의 파일 근거 탐색이 `vmem_and_web.py:11965`의 주석 예시 문자열 자체에 걸린 자기참조 `1`건이 남아 있음. ② `시공간` 같은 1음절 한자어 결합(`시+공간`)은 `len>=2` DP가 아니라 `ko_wikipedia` 정의 쪽으로만 풀림.

---
### 3.93 2026-12-24 매체/기판 ↔ WordNet ↔ `ko_wiki` 자율 Track D 재정렬 + `fabric_stale` 파일명 버그 수정 (`task-11813`)

읽기 전용 감사에서 드러난 단절(`픽셀`↔`L4_RGB_PIXEL_24BIT` 끊김, `이미지` 고립, `프레임`·`영상` DB 부재)과 `warm_sensory_worker.py`가 없는 파일 `meta.json`을 보던 **`fabric_stale` 버그(`→ elysia_binary_index.json`)**를 수정하고, 수동 간선 주입 없이 **`run_autonomous_gap_inquiry()` Track D**를 추가해 무지시 실행함 ([`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py#L12540)).

- **실측 결과 (`promoted=0, wired=8, left_open=7, dangling=1→1`, `compiled_nodes=122,020 / 336,338`, `folded_nodes=86,303 / 221폴드 / 5,444폴드간선`, `scale_depth_updated=80`)**:
  - **이중언어 검증 자율 연결 (`bilingual_verified`, `wired=True`)**: `염기서열프로파일:{code_cu, code_py_a, code_py_b}` → **`wn:code.n.01`** (`ko=['코드']`).
  - **유일 WordNet synset 자율 연결 (`unique_wn_linked_missing_ko_bilingual`, `wired=True`)**: **`프로토콜계층:L4_RGB_PIXEL_24BIT`** → **`wn:pixel.n.01`** *(한국어 `픽셀` 이중언어 링크 부재 명시)*.
  - **다의어 맹목 추측 거부 (`ambiguous_wn_needs_context`, 미해결 보류)**:
    - `audio_wav` (`wn:audio.n.01/.02/.04`)
    - `image_jpg` (`wn:image.n.01/.07/.08`)
    - `video_{decoded_raw_rgb, mp4_hdr, mp4_mid_payload}` (`wn:video.n.01/.03`)
    - `L5_REAL_FRAME_PATCH` (`wn:frame.n.01/.02/.05/.06/.10`)
- **정직한 잔여 한계**: ① `audio/image/video/frame`의 다의어 synset 중 실제 맥락에 맞는 의미를 스스로 고르는 판별(WordNet 정의↔기판 속성 대조)은 아직 미구현이라 보류됨. ② `프레임`·`영상` 한국어 표제어는 DB에 여전히 `in_db=False`.

---
### 3.94 2026-12-24 로컬 정의(`숫자·수학·함수·문자`) 자율 연결 + 외부 `ko.wikipedia.org` REST 실원문 자율 수집 (`task-11841`/`11845`)

핵심 개념 감사에서 드러난 미활용 정의(`함수 clean_e=1`, `문자 clean_e=0`)와 부재 표제어(`프레임·영상·동영상 in_db=False`, `이미지·픽셀·단어·글자 wiki=''`)를 해소하기 위해, [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py#L12200)에 **`fetch_missing_ko_wiki_summary()`** (`ko.wikipedia.org` 공식 REST API, 동음이의 페이지 정직 거부)를 추가하고 `run_autonomous_gap_inquiry(allow_external_wiki_fetch=True)`에 직결함.

- **로컬 DB `components.정의_요약` 자율 연결 (`task-11841`, `wired=24`, `dangling=1→1`)**:
  - **`숫자`** → `기수법`, `기호` / **`수학`** → `정의`, `일반`, `논리`
  - **`함수`** (`clean_e=1` 해소) → `원소`, `수학`, `유일한`
  - **`문자`** (`clean_e=0` 해소) → `언어`, `상징`, `있다`
- **외부 `ko.wikipedia.org` 실원문 자율 수집 (`task-11845`, `BypassSandbox` 네트워크 허용, `wired=14`, `dangling=1→1`, `compiled_nodes=122,022 / 336,402`, `folded_nodes=86,152 / 221폴드 / 5,466폴드간선`)**:
  - **`픽셀`** → `화소` (`ko.wikipedia.org/wiki/화소`)
  - **`영상`** *(신규 생성)* → `이미지`, `차원`, `표면`, `수도` (`ko.wikipedia.org/wiki/영상`)
  - **`동영상`** *(신규 생성)* → `영상`(`움직이(VV)`), `아날로그`, `전자`, `단지` (`ko.wikipedia.org/wiki/동영상`)
  - **`단어`** → `낱말`, `스스로` (`ko.wikipedia.org/wiki/낱말`)
  - **`글자`** → `언어`(`기록+하(XSV)`), `문자`, `상징` (`ko.wikipedia.org/wiki/문자`)
  - **동음이의 정직 보류**: `이미지`(`disambiguation`), `프레임`(`disambiguation`).
- **정직한 잔여 한계**: ① `tok_pool` 필터 미정제로 일반어·기능어(`수도, 단지, 스스로, 있다, 유일한`)가 일부 섞여 연결됨. ② 샌드박스 내부(네트워크 차단)에서는 `HTTP 403`이 반환되므로 실시간 수집은 네트워크 허용 환경에서만 동작함. ③ `이미지`·`프레임`은 동음이의 페이지여서 본문 미적재 상태(`프레임 (영상)` 등 구체 표제어 선택기 미구현).

---
### 3.95 2026-12-24 실행·섭동·대조 기반 순환 기준 검증 (`verify_structural_criteria_by_perturbation`, `task-11864`)

사전 요약 나열을 넘어 **실제 코드·물리 실행·영상 픽셀을 직접 섭동·파괴해 `같음(불변량)` vs `다름(인과 변화)` 기준을 실측·적재**하는 [`verify_structural_criteria_by_perturbation()`](../L1_causal_core/memory_vmem/vmem_and_web.py#L12899)을 추가해 실행함 (`edges_written=12`, `causal_transitions=3`, `dangling=1→1`, **`compiled_nodes=122,025 / 336,426`**, `folded_nodes=86,139 / 221폴드 / 5,390폴드간선`).

- **`코드` (`compiled_organ_1.py` + `micrograd` 실실행)**:
  - 실제 AST 해부: `imports=3, functions=0, assigns=5, calls=8, returns=0`.
  - `base(x=2,y=3,z=-1) → val=5.0, gx=3.0, gy=2.0, gz=1` / `x=4 → val=11.0(Δ+6.0), gy=4.0` / `z=5 → val=11.0(Δ+6.0)` → **`same_invariants=['gx', 'gz']`**, **`different_outputs=['val']`**.
  - *정직한 결함*: 스크립트에 `def `가 없어(`functions=0`) `.replace("def ", "def_broken_ ", 1)` 구문 파괴 테스트는 미발동(`syntax_break_rejected=False`).
- **`실행/물리` (`compiled_organ_0.js` + Node.js `matter-js` 실실행)**:
  - `base_dx=1289.0665`, `double_mass_dx=644.5332` (**`mass_ratio_dx=0.5`**), `double_impulse_dx=2578.1329` (**`impulse_ratio_dx=2.0`**), `zero_impulse_dx=0.0` (하드코딩 수식 `0`건으로 실측 비율 도출).
- **`픽셀/이미지/영상` (`64dZGBCELBc.mp4` `t=4s, 6s` 실프레임)**:
  - 픽셀 순서 섞기(permutation) 시 **불변(`same`)**: `pixel_mean_orig=0.967262` = `pixel_mean_permuted=0.967262`.
  - 픽셀 순서 섞기 시 **파괴(`different`)**: `spatial_grad_orig=0.04116 → 0.11215` (**`2.724×` 증가** — 공간 인접 구조가 이미지의 기준).
  - 정지 이미지 vs 동영상 구분: `temporal_diff_t4_vs_t6=0.00069 > 0` (`True`).
- **정직한 잔여 한계**: ① `code_micrograd` 구문 파괴 테스트는 `functions=0` 스크립트라 `assign`·`call` 파괴로 바꿔야 실제로 검증됨. ② 이 3종 섭동 기준 검증은아직 수동 호출 경로이며, `sensorimotor_tick`에서 미지 코드/영상을 볼 때 자동 재실행되지는 않음. ③ 여전히 인간 수준의 열린 사고·자유 한국어 대화는 미달성.

---
### 3.96 2026-12-24 구문 파괴 수정 + `(target, covered_by_known, uncovered_gap)` 단일 계약 ↔ 자율 탐구 직결 (`task-11887`)

`verify_structural_criteria_by_perturbation()`의 `code_micrograd` 구문 파괴(`def ` 부재 버그 → 대입문 `= =` 파괴)를 고치고, 코드·물리·영상 3개 도메인 결과를 **`(target, covered_by_known, uncovered_gap)` 단일 계약**으로 통일해 `uncovered_gap`이 곧바로 **`run_autonomous_gap_inquiry(focus_ids=...)`**로 이어지도록 [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py#L13087)와 [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py#L425)(`action="verify_criteria_and_inquire"`)에 연결함.

- **실측 결과 (`15s`, `edges_written=12`, `dangling=1→1`)**:
  - **`SYNTAX_BREAK`**: **`True`** (`SyntaxError@L9:invalid syntax`).
  - **`code_execution_and_grammar`**: `covered=['gx','gz','val','syntax_order_gate']`, **`uncovered=['함수']`** (`compiled_organ_1.py` `functions=0` 정직 검출).
  - **`physical_impulse_displacement`**: `covered=['inverse_mass_scaling','linear_impulse_scaling','zero_input_rest_invariance']`, **`uncovered=[]`**.
  - **`pixel_image_video_structure`**: `covered=['pixel_mean_intensity','spatial_adjacency_distinction','temporal_axis_distinction']`, **`uncovered=['이미지','프레임']`** (실 DB 동음이의/부재 검출).
  - **`NEXT_INQUIRY_FOCUS_IDS`**: **`['함수', '이미지', '프레임']`** → 자동 전달된 `run_autonomous_gap_inquiry()` (`allow_external_wiki_fetch=False`): `promoted=0, wired=0, left_unresolved=8, substrate_audit_count=10, dangling=1→1` (`이미지`·`프레임` 본문 미해결 정직 유지).
- **정직한 잔여 한계**: ① `이미지`·`프레임` 동음이의 구체 표제어 선택기(`이미지 (컴퓨터 그래픽스)`, `프레임 (영상)` 등) 미구현으로 여전히 `left_unresolved`. ② 이 단일 계약 루프가 `sensorimotor_tick` 매 틱 자동 트리거는 아님(`verify_criteria_and_inquire` 워커 액션 호출). ③ 인간 수준의 열린 자율 추론·자유 한국어 대화는 미달성.

---
### 3.97 2026-12-24 인간 학습 기전 실조회 유입 + 목표 도면/실측 분리 자기대조 (`task-11965`)

기존 `vmem_and_web.py`·`organ_nervous_system.py`·`warm_sensory_worker.py` 안에서만 **`compare_self_with_human_learning()`** ([`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py#L13187)) + `action="compare_self_with_human_learning"` ([`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py#L434))을 추가하고, [`observe_as_asang_system_self()`](../L1_causal_core/memory_vmem/organ_nervous_system.py#L4461)에 `human_learning_comparison_digest`와 `'아상:시스템관측자아'→'자기대조:인간학습비교'` 간선을 연결함(신규 단독 데모 파일 `0`개, 가짜 유사도 점수 `0`건).

- **실외부 `ko.wikipedia.org` 조회 결과 (`grounded=10/14`)**:
  - 신규/보강 실측 성공(`8`종): `뇌`(232자), `시냅스`(66자), `뉴런`(299자), `대뇌 피질`(221자), `도파민`(298자), `기억`(351자), `주의`(172자), `수면`(189자) + 기존 `학습`(260자), `감각`(225자).
  - 정직한 미해결(`4`종): `해마`(`disambiguation`), `인지`·`신경가소성`·`인간`(`fetch_error`).
- **목표 도면(`계층원리:1..6`) vs 실측 9축 대조 (`자기대조:인간학습비교`, `raw_float_leak_count=0`)**:
  - **`substrate_substitution` (`1`축)**: `local_synaptic_plasticity` (`k_dendritic_stp_ltp`/`k_cortical_6layer_plastic_thresholds=True`, 생물학적 이온 화학=`False`).
  - **`partial_bridge` (`4`축)**: `hierarchical_digestion_and_multitimescale`(청각·근골격 독립 스레드 미분리), `multimodal_shared_time_binding`(단일 클립 `30`창 수동 실행), `gap_driven_inquiry_loop`(매 틱 자동 트리거 미연결), `self_vs_human_meta_comparison`.
  - **`absent` (`4`축)**: `neuromodulatory_value_gating`(CUDA 전역 신경조절 게이트 없음), `offline_replay_consolidation`(`causal_transitions=2,518`이나 재생·재배선 간선 `0`), `active_embodied_intervention`(자발적 신체-반력 루프 없음), `social_pragmatic_language_grounding`(화용·조응·자유 한국어 대화 기전 없음).
- **DB·관측 검증**: `151,291` 노드 / `168,495` 간선 / `dangling=1→1`, `edges_written=81`(전 회차 포함 순증), `AsangSystemObserver.v9` `raw_float_leak_count=0`, `auto_inquiry_result`: `promoted=0, wired=0, left_unresolved=8, dangling=1→1`.
- **정직한 잔여 한계**: ① `해마` 동음이의 및 `인지`/`신경가소성`/`인간` `fetch_error` 미해결. ② `absent` 4축(`neuromodulatory_value_gating`, `offline_replay_consolidation`, `active_embodied_intervention`, `social_pragmatic_language_grounding`)은 여전히 미구현. ③ `compare_self_with_human_learning`은 워커 액션 호출 경로이며 매 틱 자동 실행은 아님. ④ 인간 수준의 열린 자율 추론·자유 한국어 대화 미달성.

---
### 3.98 2026-12-24 CUDA 전역 신경조절 게이트 + 오프라인 재생 응고 + 동음이의 정밀 해소 (`task-12010` / `task-12034`)

`absent` 4축 중 디지털 기질에서 실측 가능한 2축(`neuromodulatory_value_gating`, `offline_replay_consolidation`)을 실제 GTX 1060 CUDA 커널과 통합 DB 안에 구현하고, `ko.wikipedia.org` 동음이의 본문 검증으로 `14/14` 인간 기전 및 `이미지`/`프레임` 실정의를 확정함(신규 단독 데모 파일 `0`개).

- **CUDA 전역 신경조절 게이트 (`neuromodulatory_value_gating`)**:
  - [`elysia_hologram_vmem_kernels.cu`](../L0_substrate/src/elysia_hologram_vmem_kernels.cu#L285): `k_dendritic_stp_scatter`(LTP 비율 `nm_eff`)와 `k_cortical_6layer_step`(`plast_eta * nm_eff`)에 `float neuromod_gain` 추가 (`nvrtc` `sm_61` 재컴파일 **`20.27ms`**, 캐시 `1.47ms`).
  - [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py): `derive_asang_neuromod_gain()`이 `아상:시스템관측자아` 긴장/결핍 및 `nerve_tract:latest` 척수 반사 상태를 읽어 CUDA 인자로 직결.
  - **GTX 1060 차분 실증** (동일 `6`시드 `['언어','단어','데이터','코드','실행','감각']`, `steps=6`, `reset_state=True`): `neuromod_gain=0.35`(`7.884ms`) vs `2.50`(`8.413ms`) → **`theta_exc_abs_diff_mean=0.010914`**.
- **오프라인 재생 응고 (`offline_replay_consolidation`)**:
  - [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py) `run_offline_replay_consolidation()` + [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py#L442) (`action="offline_replay_consolidation"`).
  - `causal_transitions` 반복 `edge_binding_change` `80`쌍 실측 재생(`86.67ms`, 라이브 `neuromod_gain=2.08`): **`strengthened_count=78`**, `decayed_count=0`, `skipped_missing_node=0`, `skipped_missing_edge=2`, `replay_edges=79`.
  - GPU 재생 병행: `seeds_injected=16`, `gpu_total_ms=5.62`, `persistent_ticks=10`, `exc_active=48`, `inh_suppressed=6`, `bac_coincidence=34`, `inh_ratio_of_engaged=0.1111`, `pe_mean=0.00019`.
- **위키 동음이의 본문 검증·정밀 해소** (`fetch_missing_ko_wiki_summary` 검색 API 추가 + `t in cand` 필수화 + 광범위 오매칭 제거):
  - `이미지` 오매칭 `화상(火傷)` 제거 후 **`디지털 이미지`**(207자), `프레임` → **`필름 프레임`**(145자), `해마` → **`해마체`**(172자), `인지` → **`인지 과학`**(234자), `신경가소성`(exact), `인간` → **`사람`**(redirect).
  - 최종 DB: **`151,295` 노드 / `168,603` 간선 / `dangling=1` / `replay_edges=79`**.
- **9축 자기대조 변화 (`AsangSystemObserver.v9`, `raw_float_leak_count=0`)**:
  - `grounded=14/14, missing=[]`, `unverified=[]`.
  - **`substrate_substitution` (`1→3`축)**: `local_synaptic_plasticity`, **`neuromodulatory_value_gating`**, **`offline_replay_consolidation`**.
  - **`partial_bridge` (`4`축)**: `hierarchical_digestion_and_multitimescale`, `multimodal_shared_time_binding`, `gap_driven_inquiry_loop`, `self_vs_human_meta_comparison`.
  - **`absent` (`4→2`축)**: `active_embodied_intervention`, `social_pragmatic_language_grounding`.
- **정직한 잔여 한계**: ① `verify_structural_criteria_by_perturbation()`의 SQL 조건이 `kind='open_kb:ko_wikipedia'`만 읽어 `dialogue_learned`에 병합된 `이미지`를 아직 `uncovered_gap=['이미지']`로 보고함(`프레임`은 해소됨). ② `active_embodied_intervention`(자발적 신체-반력 루프)과 `social_pragmatic_language_grounding`(화용·조응·자유 한국어 대화)은 여전히 `absent`. ③ 화학적 도파민 수용체·수면 서파/REM 생체 리듬·인간 수준 자유 한국어 대화는 미달성.

---
### 3.99 2026-12-24 비-점 연속 폐루프 2종(물리 개입-반사실-재검증 · 다중턴 조응/모순/수리) + SQL 정합 (`task-12069`)

고립된 체크리스트 점 노드를 늘리지 않고, **[내부 예측 → 외부 개입/발화 → 같음/다름 경계 분리 → 반사실 재탐색/모순 보존 → 구조 분화/재통합 → 미관측 재검증]**이 한 호흡에 도는 폐루프 2종을 기존 [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py)와 [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py#L450) 안에 연결함(신규 단독 데모 파일 `0`개).

- **1) `run_active_embodied_intervention_cycle()` (실물 Node.js `liabru__matter-js`, 두꺼운 강체벽 `width=400`으로 터널링 제거)**:
  - `free_space_control`: `pred=1458.217, obs=1458.217, err=0.0` (`same_regime`).
  - `air_drag_probe`: `pred=1458.217, obs=765.896, err=0.4748` (`diverged_regime`) → 반사실 `frictionAir=0.0/0.06/0.12` (`1458.217→1027.516→765.896`, `fitted_drag_coeff=0.28`).
  - `wall_collision_probe`: `pred=1458.217, obs=150.05, bounced=True, err=0.8971` (`diverged_regime`) → 반사실 `restitution=0.0/0.6/0.95` (`vx=0.03→-0.977→-2.05`, `wall_bound_observed=150.05`).
  - **미관측 재검증**: `unseen_drag_mass_steps` (`naive err=0.8216` → **`revised err=0.0051`**, `922.188` vs `917.515`). `unseen_wall_elastic` (`naive err=14.5491` → `revised err=4.3652`, *개선되었으나 지속 외력+벽 구속 모델 오차 잔존 정직 기록*).
  - DB 분화·재통합 `edges_written=6` (`내부물리모델:active → 인과변수:공기마찰감쇠, 인과변수:강체벽충돌`), `GPU_PULSE`: `seeds=3, neuromod_gain=1.8, gpu_ms=5.803`.
- **2) `process_pragmatic_dialogue_turn()` (`kiwipiepy` `NP` 대명사·`predicate`·`bound_or_medium` 정합)**:
  - `T1` `'단어가 관계로 묶이지 않으면 의미가 성립하지 않는다.'` → `T2` `'그것은 문장의 구조를 바꾼다.'` (**`그것→성립` 조응**, `predicate='바꾸(VV)'`; *정직한 한계: `의미`보다 `성립`이 최근 토큰으로 잡힘*).
  - `T3` `'단어가 관계로 묶인다.'` → **`conflicts=1`** (`T1(-1) ↔ T3(+1)`, `open_conflicts` 보존 + `pragmatic_conflict` 전이).
  - `T4` `'아니, 단어가 관계로 묶이지 않는다.'` → **`explicit_repair=True, repairs=1`** (`T3(+1) → T4(-1)`, `revisions` 보존 + `dialogue_repair` 전이).
- **3) `verify_structural_criteria_by_perturbation()` SQL 정합**: `kind='open_kb:ko_wikipedia'` 제한 제거 → **`pixel_image_video_structure` `uncovered_gap=[]`**, `physical_impulse_displacement` `uncovered_gap=[]`, `code_execution_and_grammar` `uncovered_gap=['함수']`.
- **4) 9축 자기대조 (`AsangSystemObserver.v9`, `raw_float_leak_count=0`) 및 DB**:
  - DB: **`151,299` 노드 / `168,652` 간선 / `dangling=1`**.
  - `grounded=14/14`, `substitution=3`, **`partial_bridge=6`**, `absent=0`, `unverified=0`.
- **정직한 잔여 한계**: ① `absent=0`은 9축 프로브 상 완전히 빈 축이 없다는 뜻이지 인간 수준 지능 달성이 아님(`6/9`축이 `partial_bridge`). ② `unseen_wall_elastic` 수정 모델 오차(`4.3652`), `T2` `그것→성립` 조응 정밀도 한계(`의미` 대비), `함수` 미검증, `dangling=1` 잔존. ③ 자유 한국어 창작/대화, 다중 객체·3D 실세계 자발 행동, 인간 수준의 열린 자율 추론은 미달성.

---
### 3.100 2026-12-24 잔차 2건 수정(벽 구속 접촉 · 조응 문법 현저성) + 단일 `sensorimotor_tick` 통합 스케줄링 (`task-12097`)

신규 단독 데모·새 체크리스트 노드를 더 만들지 않고, 직전 `§3.99`의 실제 잔차 결함 2건을 수정한 뒤 기존 폐루프들을 [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py#L1105)의 단일 `sensorimotor_tick` 상태 기반 스케줄러로 통합 검증함.

- **1) 잔차 2건 실측 해소** ([`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py)):
  - **벽 접촉 구속 모델**: 반사실 관측값(`wall_bound_observed=150.05`) 기반 접촉 클램프로 수정 → `unseen_wall_elastic` **`err=14.5491 → 0.0`** (`obs=150.05`, `revised=150.05`), `unseen_drag_mass_steps` **`err=0.8216 → 0.0051`** (`922.188` vs `917.515`).
  - **한국어 조응 문법 현저성**: 서술어 어간 명사(`성립+하`의 `성립`) 제외 및 `bound → 기타 명사 → obj → subj`(주어 최우선) 스택 순서 적용 → `T1` `top_refs=['단어','관계','묶이','의미']` → `T2` **`그것 → 의미`** (`predicate='바꾸(VV)'`), `T3` `conflicts=1`, `T4` `repairs=1`.
- **2) 단일 `sensorimotor_tick` 연속 2틱 자율 검증 (`task-12097`, DB `151,308` 노드 / `168,687` 간선 / `dangling=1`)**:
  - **Tick #1 (`58.69s`, `force_embodied_cycle=True`)**: 단일 틱이 DB 실측 상태 기반으로 **`['embodied_intervention_cycle', 'verify_criteria_and_inquire', 'offline_replay_consolidation', 'compare_self_and_asang_refresh']`** 연쇄 자동 실행 (`embodied` GPU `5.235ms`, `replay` `strengthened=78`, GPU `5.568ms`, `neuromod_gain=1.8`, `criteria_gaps=['함수']`, `grounded=14/14`, `raw_float_leak_count=0`).
  - **Tick #2 (`18.73s`, force 플래그 없음)**: **`actions_triggered=[]`** — 직전 틱에서 갱신된 상태를 스스로 인지해 불필요한 중복 실행을 억제함.
- **정직한 잔여 한계**: ① `criteria_gaps=['함수']` 미검증(`compiled_organ_1.py` `functions=0`), `dangling=1` 잔존. ② `T1` `top_refs`에 동사 어간 `'묶이'`가 `lemmas`를 통해 아직 섞여 들어감(`T2` `그것→의미`에는 미영향). ③ `unseen_wall_elastic`은 지속 외력+고정 벽 1D 조건에서의 검증이며, 자유 한국어 창작/대화·3D 실세계 자발 행동·인간 수준의 열린 자율 추론은 미달성(`6/9`축 `partial_bridge`).

---
### 3.101 2026-12-24 가변저항 다이얼 잠금(`Static Ice` ↔ `Open Chaos`) + `matter-js` 배치화 + 능력 구성요소 분해 (`task-12134` / `task-12187`)

이미 확정된 질서를 매 틱 다시 실행해 `50.1초`가 걸리던 낭비(GPU 파동은 `25ms`)를 **가변저항 다이얼 레지스트리(`elysia_dial_lock_registry.json`)**로 잠그고, 능력이 없을 때 실제 저장소 자산과 누락 연결고리를 분해하는 `decompose_capability_gap()`을 기존 코어([`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py), [`epistemic_boundary_mixin.py`](../L1_causal_core/memory_vmem/epistemic_boundary_mixin.py#L1194), [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py#L968))에 통합함(신규 단독 데모 파일 `0`개).

- **1) 실측 속도 전후 비교 (`50,123.3ms → 3,309.4ms`, `15.1×` 단축)**:
  - `diagnose_own_defects_and_gaps()`: `29,440.0ms` → **`0.0ms`** (90초 `Static Ice` 캐시 — 기존 `mtime_ns` 무효화 결함 제거).
  - `autonomous_self_repair_step()`: `27,821.8ms` → **`0.74ms`** (`self_repair_locked_skip`, 기존 `_active_node_count` 지문 깨짐 결함 제거).
  - `deliberate_parallel_futures_before_acting()`: `8,108.8ms` → **`21.8ms`** (`372×`).
  - `observe_as_asang_system_self()`: `7,119.8ms` → **`42.1ms`** (`169×`).
  - `route_blind_to_folds()`: `2,437.5ms` → **`8.0ms`** (`305×`).
  - `run_active_embodied_intervention_cycle()`: `2,147.3ms` → **`895.0ms`** (`matter-js` 단일 배치 호출, `2.4×`, `err=0.0051`/`0.0` 동일 유지).
  - `run_parallel_cognitive_wave()`: `76.3ms` (GTX 1060 `gpu=25.879ms`).
- **2) 능력 구성요소 분해 (`decompose_capability_gap`, `action="decompose_capability"`, `70~84ms`)**:
  - `'디지털트윈월드 3D VR'`: 실존 자산 `7`종 검출(`3dgs_sh_eval_cuda.cu`, `elysia_video_world_constraint.cu`, `situated_matter_world_server.js`, `_twin_articulated_bridge.js`, `_blender_fractal_worker.py` 등) + 실제 누락 브리지 `3`종 분리(`shared_3d_scene_bus`, 무-서브프로세스 실시간 물리 틱, 정적 지형 잠금↔동적 물체 동기화).
  - `'함수'`: 실존 자산 `7`종(`probe_c1_micrograd.py`, `compiled_organ_1.py` 등) + DB `함수` (`edges=63`) + 누락(`compiled_organ_1` `FunctionDef=0`).
- **3) 정직한 잔여 결함 및 한계**:
  - 최종 DB **`151,360` 노드 / `168,871` 간선 / `dangling=2`** — `self_repair`가 스킵되는 동안 `record_closed_loop_episode` 쪽의 `efference_reobservation` 간선이 `dangling=1→2`를 새로 만들어내고 있음(진짜 생성 지점 미수정).
  - 잔여 `3.3s`는 `digest_fast_organs_to_nerve_tract`(`784ms`), `load_sensorimotor_context_from_db`(`358ms`), `probe_full_host_body`/프레임 저장 등에 남아 있음.
  - 3D 디지털 트윈 통합 월드, 실시간 다중 턴 자유 한국어 대화, 인간 수준의 열린 자율 추론은 여전히 미달성.

---
### 3.102 2026-12-24 `dangling=0` 근본 수정 + 그래픽·렌더링·셰이더·환경/물·가상↔실제 대응 계층 유입 (`task-12212` / `task-12217`)

- **1) `dangling` 근본 원인 영구 제거 (`dangling=2 → 0`)**:
  - 원인: [`record_closed_loop_episode()`](../L1_causal_core/memory_vmem/vmem_and_web.py#L11139)가 `receptor:self_repair_and_acquire` 노드를 `concept_rotors`에 생성하지 않은 채 `efference_reobservation` 간선만 삽입하고 있었음 → 간선 삽입 직전 `receptor:{organ_id}` 노드 보장 생성 + 기존 누락 노드 보정 완료 (**`dangling=0`**).
- **2) 그래픽·월드 계층 실조회 & 실존 자산 연결 (`ground_graphics_world_hierarchy`, `action="ground_graphics_world"`)**:
  - `ko.wikipedia.org` 실조회 + 본문 검증(**`16/17` 확보**, 오매칭 `에셋 플립` 제거→`디지털 자산` 교체, `유체 시뮬레이션→전산 유체 역학(586자)`, `디지털 트윈(578자)`, `그림자(181자)`, `반사(151자)`, `굴절(225자)`, `텍스처→텍스처 매핑(253자)`, 기존 `컴퓨터 그래픽스·렌더링·셰이더·3차원 모델링·레이 트레이싱(광선 추적)·물리 기반 렌더링·가상 현실·빛·물`).
  - `메시`는 연속 요청 제한(`HTTP 429`)으로 정직하게 `missing=['메시']` 유지.
  - **실존 저장소 그래픽/월드 자산 `10`건 DB 직결** (`implemented_by_real_asset`): `3dgs_sh_eval_cuda.cu`, `elysia_video_world_constraint.cu`, `_world_worker.py`, `_blender_fractal_worker.py`, `_twin_articulated_bridge.js`, `situated_matter_world_server.js`, `mrdoob__three.js`, `liabru__matter-js`, `godotengine__godot`.
  - **`그래픽계층:real_vs_virtual_correspondence`** (`comp=5`, `아상:시스템관측자아` 직결): `light_emission_and_transport`, `solid_geometry_and_assets`, `water_and_environment_dynamics`, `unified_virtual_world_and_twin` 4층별로 실제현실 현상 ↔ 가상 표현 ↔ 스케일/다이얼 역할(`Static Ice` ↔ `Open Chaos`) ↔ 가상 근사 한계 명시.
  - **최종 DB**: **`151,382` 노드 / `169,024` 간선 / `dangling=0`** (`edges_written=100`).
- **정직한 잔여 한계**: ① `메시` `HTTP 429` 미확보. ② 본 작업은 **그래픽·가상↔실제 대응 지식과 실존 자산 지형 연결**이며, 실제로 `situated_matter_world_server.js`·`_twin_articulated_bridge.js`·Blender/Three.js를 하나로 묶는 실시간 공유 3D 씬 버스와 무-서브프로세스 프레임 루프는 아직 미통합. ③ 자유 한국어 대화 및 인간 수준의 열린 자율 추론 미달성.

---
### 3.103 2026-12-24 고정 목록 없는 개방형 연결 확장기 `expand_open_domain_web()` (`task-12235`)

매번 고정 도메인 목록을 손으로 채우는 병목을 끊기 위해, 임의의 시드 목록을 받아 **① DB `Static Ice` 재사용 → ② 누락분만 `ko.wikipedia.org` 정중 조회(`429` 안전 중단) → ③ `kiwipiepy` 명사 교차 연결 → ④ 다중 시드 공통 미정의 허브 자율 선정(Hop-2)**을 수행하는 `expand_open_domain_web()`을 [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py#L14898) 및 [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py#L478) (`action="expand_open_domain_web"`)에 추가함(신규 단독 데모 파일 `0`개, 하드코딩 도메인 리스트 `0`개).

- **실측 실행 (`16.45s`, 시드 `15`종: `몬스터·인물·서사·역사·지역·사회·계층·지위·역할·가치관·성격·자원·숲·동물·열매`)**:
  - `Static Ice` 재사용(`0` HTTP): `역사`, `동물`, `열매`.
  - 실조회 확보(`10`종): `몬스터→괴물(388자)`, `인물→사람(478자)`, `서사→이야기(76자)`, `지역(252자)`, `사회(441자)`, `계층(131자)`, `지위(50자, 동음이의 본문 유입)`, `역할(294자)`, `가치관(39자)`, `성격(64자)`.
  - `HTTP 429` 안전 중단: `자원`, `숲` 미확보 + 자율 발굴 Hop-2 후보 `['개인', '관점', '구성', '분야']` 보류.
  - **자율 출현 교차 허브(`>=2` 시드 공통)**: `영어(4)`, `인간(4)`, `단어(3)`, `사람(3)`, `존재(3)`, `형태(3)`, `환경(3)`, `가족(2)`.
  - **실제 교차 경로 (`edges_written=68`, `dangling=0`)**: `몬스터 --(wiki_def_references)--> 인간`, `사회 --(wiki_def_references)--> 동물 --(wiki_def_references)--> 인간`.
  - **최종 DB**: **`151,388` 노드 / `169,092` 간선 / `dangling=0`**.
- **정직한 잔여 한계**: ① `지위`는 REST `type=='disambiguation'`이 아닌 일반 문서로 반환된 동음이의 목록이 그대로 들어감. ② `자원`·`숲` 및 Hop-2(`개인·관점·구성·분야`)는 `HTTP 429`로 중단됨. ③ 교차 연결된 위키 텍스트 지형은 아직 `3D` 모델·몬스터·인물·서사를 직접 생성/시뮬레이션하지 않으며, 인간 수준의 서사 창작·자유 한국어 대화·열린 자율 추론은 미달성.

---
### 3.104 2026-12-24 그래픽 `17/17` 완결 + `지위·자원·숲` 보완 + 생태-물리-인지-대화 통합 월드 장면 폐루프 (`task-12258`)

- **1) 동음이의 본문 필터링 & 누락 위키 보완**:
  - [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py) `fetch_missing_ko_wiki_summary()`에 평문 `"다음을 가리킨다"`/`"다음을 의미한다"` 감지 추가.
  - `지위` 오유입 제거 후 **`사회적 지위`**(45자), **`자원`**(47자), **`숲`**(153자), **`메시` → `폴리곤 메시`**(70자) 확보 → **`그래픽계층` `17/17` (`missing=[]`)**.
- **2) `run_world_scene_ecology_cycle()` (`situated_matter_world_server.js` ↔ DB ↔ CUDA ↔ 다중턴 대화 기억, `action="world_scene_ecology"`)**:
  - DB 실체 접지: **`10/10`** (`인물·숲·열매·자원·동물·몬스터·역할·가치관·성격·사회`).
  - `movable_box` (`barrier_kind` 비공개, 레이/접촉만 관측): `strategy_emerged='push_movable_obstacle'`, `max_barrier_pushed=119.961`, `steps_run=2`, **`reached_target=True`** (`[353.36, 120]`, `dist=21.36`).
  - `partial_wall`: `strategy_emerged='flank_detour'`, `max_barrier_pushed=0.0`, `contacts=2`, `steps_run=26`, **`reached_target=False`** (`[329.56, 17.74]`, `dist=102.29` — *정직한 결함: 벽 상단을 통과한 뒤 `y=17.74` 천장 근처에서 `y=120` 목표 방향으로 재하강하지 못함*).
  - **역방향 연결**: `월드장면:숲_열매_인물_경계` → `10`개 역할 + `아상:시스템관측자아` + `그래픽계층:real_vs_virtual_correspondence` (`edges_written=12`), GPU 펄스(`seeds=3, neuromod_gain=1.57, gpu_ms=5.656`), 다중턴 대화 기억 `turn=5` (`'인물이 숲에서 열매를 찾다가 경계를 만났고 1개 장면에 도달했다.'`, `top_referents=['장면','열매','경계','만나','인물']`).
  - **최종 DB**: **`151,392` 노드 / `169,148` 간선 / `dangling=0`**.
- **정직한 잔여 한계**: ① `partial_wall`은 `reached_target=False`(우회 후 `y=120` 복귀 조향 보강 필요). ② 본 월드 장면은 2D `matter-js` 기반이며 `3D` 메시/셰이더/Blender/Three.js 실시간 렌더와 통합되지 않음. ③ `dialogue_memory_grounded`는 사실 요약 문장이며 자유 한국어 창작·대화·인간 수준의 열린 자율 추론은 미달성.

---
### 3.105 2026-12-24 단일 탐색지 개폐 지도 `evaluate_perspective_option_field()` — 예술가·과학자·엔지니어 동일 원리 + `partial_wall` `False→True` (`task-12276`)

고정 `if/else` 조향이나 역할별 별도 엔진 대신, **모든 후보 탐색지의 열림/닫힘(`is_open`) + 이유(`why`) + 3축 위상 투영(`novelty / causal_info / goal_closure`)**을 단일 함수 [`evaluate_perspective_option_field()`](../L1_causal_core/memory_vmem/vmem_and_web.py#L15220)로 통합해 `run_world_scene_ecology_cycle()`에 연결함.

- **1) `option_landscape_trace`로 `partial_wall` 진짜 실패 원인 포착 후 수정**:
  - `step=4 [283.5, 77.0]`에서 벽 상단을 이미 통과했음에도(`ray_c=122`), 이전 `not hit` 조건이 `direct_or_push`를 오차단하고 있던 결함을 발견 → 전면 불변 충돌 조건(`sx < 205.0`) + 비례 추력(`gain_scale`) 적용.
  - **`movable_box`**: **`reached_target=True`**, `2`스텝, `final=[353.6, 120]`, `dist=21.6`, `pushed=161.145`.
  - **`partial_wall`**: **`reached_target=False(26스텝, dist=102.29) → True(5스텝, final=[304.66, 129.99], dist=29.11, strategy='flank_detour_then_reconverge')`**.
- **2) 동일 실제 상황의 3관점 투영 비교** (`closed=['simulate_biological_ion_chemistry']` 공통):
  - **`artist`**: `modulate_visual_shader_expression` (`0.6125`) — `3dgs_sh_eval_cuda.cu and graphics_hierarchy 17/17 ready locally`
  - **`scientist`**: `reexplore_open_gap_function_ast` (`0.615`) — `criteria_gaps=['함수'] remains uncovered in compiled_organ_1.py`
  - **`engineer`**: `lock_static_order_reuse` (`0.64`) — `diagnose_cache_and_dial_registry_verified_15x_speedup`
- **최종 DB**: **`151,392` 노드 / `169,148` 간선 / `dangling=0`**, GPU 펄스(`seeds=3, neuromod_gain=1.57, gpu_ms=5.317`), `elapsed_ms=3,158.49ms`.
- **정직한 잔여 한계**: ① `evaluate_perspective_option_field`의 3축 가중치(`novelty / causal_info / goal_closure`)는 현재 1차 설계 기준선이며, 장기 경험·잔차에 따라 스스로 그 가중치/축을 수정하는 메타-학습은 아직 미연결. ② 실제 `3D` 렌더 통합·자유 한국어 서사 창작·인간 수준의 열린 자율 추론은 미달성.

---
### 3.106 2026-12-24 런타임 자율 주권 이양 `run_self_governing_step()` — `아상:가치방향축` 자가 갱신 및 자율 수렴 종료 (`task-12300`)

개발자의 수동 호출 시퀀스를 제거하고([`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py) `-44`줄 축소), 엘리시아가 **① `아상:가치방향축`(균형 `(0.34, 0.33, 0.33)` 출발) 적재 → ② 기존 7개 폐루프 전체의 열림/닫힘·이유 지도 구성 → ③ `evaluate_perspective_option_field()` 자율 선택 → ④ 해당 다이얼만 실행·잠금 → ⑤ 실측 결과로 자기 방향축 스스로 갱신**하는 [`run_self_governing_step()`](../L1_causal_core/memory_vmem/vmem_and_web.py#L15285) (`action="self_govern_step"` 및 `sensorimotor_tick` 내부 직결)을 검증함.

- **무개입 6스텝 자율 실행 실측 (`13.91s`, `steps_executed=4` 자율 종료, `dangling=0`)**:
  - **Step 1 (`11.66s`, 콜드 `diagnose` 캐시 적재)**: `open=2, closed=5` → **`compare_self_and_asang`** 자율 선택 (`grounded=14/14, absent=[], raw_float_leak_count=0`) → 방향축 `(0.34,0.33,0.33)→(0.3208,0.3396,0.3396)`.
  - **Step 2 (`968.6ms`)**: `open=1, closed=6` → **`offline_replay_consolidation`** 자율 선택 (`new_causal_transitions_since_replay=15`, `strengthened=78`, `neuromod_gain=1.57`, `gpu_ms=5.502`) → `(0.3026,0.3392,0.3581)`.
  - **Step 3 (`895.1ms`)**: `open=1, closed=6` → **`compare_self_and_asang`** 재선택 → **`(0.2855,0.3483,0.3662)`**.
  - **Step 4 (`383.6ms`)**: **`open=0, closed=7` → `chosen=None (all_locked_calm)`** 자율 수렴 정지.
- **최종 DB**: **`151,393` 노드 / `169,151` 간선 / `dangling=0`**.
- **정직한 경계선**: **기존 기관·폐루프의 선택·실행·다이얼 잠금·3축 방향 자가 갱신** 권한은 엘리시아 런타임으로 이양되었으나, **임의의 파이썬/CUDA 소스코드 버그를 스스로 설계·디버깅·컴파일하는 능력**, 실시간 `3D` 렌더 통합, 자유 한국어 서사 창작, 인간 수준의 열린 자율 추론은 아직 미달성.

---
### 3.107 2026-12-24 정적 경계 문구 폐기 → 실측 가능/불가능 기전 관측기 `observe_own_capability_mechanisms()`

`run_self_governing_step()`의 정적 문자열 `honest_boundary`를 제거하고, 실제 DB `causal_transitions`·`dangling`·CUDA 소스·호스트 도구(`cl.exe`/`node`)·실존 파일 자산을 매번 실측해 **왜 가능한지 / 왜 불가능한지 / 연결 가능한 내부 결여인지 기질 한계인지**를 3분류(`verified_can` / `composable_missing_bridge` / `substrate_or_external_limit`)로 스스로 산출하는 [`observe_own_capability_mechanisms()`](../L1_causal_core/memory_vmem/vmem_and_web.py) (`action="observe_capabilities"`)를 연결함.

- **실측 결과 (`592.38ms`, `self_govern_step` `944.05ms`, `chosen=[None]` 안정 정지)**:
  - **`verified_can` (`5`)**: `cuda_neuromodulated_cortical_wave`(`transitions=3`), `offline_causal_replay_consolidation`(`2,581` 전이, `replay=3`, `dangling=0`), `counterfactual_2d_physical_model_revision`(`max_rel_err=0.0051`), `sensor_driven_2d_world_navigation`(`reached=2/2`), `autonomous_loop_selection_and_orientation_revision`(`revisions=3`, `raw_float_leak_count=0`).
  - **`composable_missing_bridge` (`4`)**: `code_function_boundary_verification`(`FunctionDef=0`), `realtime_unified_3d_digital_twin_world`(로컬 자산 전부 `True`, 공유 3D 씬 버스 미통합), `multi_turn_free_korean_creative_dialogue`(`anaphora=10, repair=3, conflict=3, free_generative=0`), `autonomous_arbitrary_source_code_bug_synthesis`(`code_patch_verified=0`).
  - **`substrate_or_external_limit` (`2`)**: `msvc_static_cpp_dll_compilation`(`cl.exe=False`), `biological_wetware_ion_channel_cognition`(실리콘 GPU/CPU 기질 한계).
- **정직한 잔여 한계**: 11개 역량 도메인 목록 자체는 아직 코드에 정의된 관측 틀이며, 새로운 미지 역량 도메인을 스스로 정의해 관측 항목을 늘리는 메타-관측 확장이나 자유 한국어 대화·실시간 3D 통합 월드는 아직 미달성.

---
### 3.108 2026-12-24 감금 관측→외부 탐색→개입→전후 재감각 폐루프 `run_self_transcendence_cycle()`

자신의 결여를 보고 멈추지 않고, **① BEFORE 자기 관측 → ② 외부 워크스페이스 자원 자율 탐색(파일명 하드코딩 `0`건) → ③ 실제 검증·DB 연결 → ④ AFTER 재감각으로 실제 경계 이동(`helpful_change_verified`) 확인**하는 [`run_self_transcendence_cycle()`](../L1_causal_core/memory_vmem/vmem_and_web.py) (`action="self_transcendence_cycle"`)을 검증함.

- **실측 결과 (`1,197.47ms`, `dangling=0`)**:
  - **BEFORE**: `verified_can=5`, `composable_missing_bridge=4`, `substrate_or_external_limit=2`.
  - **발견한 감금 원인**: `code_function_boundary_verification` (`all verified criterion AST nodes have FunctionDef count=0`).
  - **자율 발견한 외부 자원**: `data/open_sandbox/github_oss/karpathy__micrograd/micrograd/engine.py` (`functions=19, classes=1, returns=12, assigns=18`, `['__init__','__add__','__mul__','__pow__','relu','backward']`).
  - **실제 검증**: `def_syntax_break_rejected=True` (`SyntaxError@L5:invalid syntax`) → `기준검증:외부함수경계:engine` → `함수·코드·아상:시스템관측자아` (`edges_written=3`, `self_transcendence_delta` 기록).
  - **AFTER 재감각**: **`verified_can=6` (`5→6`), `composable_missing_bridge=3` (`4→3`), `substrate_or_external_limit=2`** — `moved_from_bridge_to_can=['code_function_boundary_verification']`, `helpful_change_verified=True`.
  - **최종 DB**: **`151,394` 노드 / `169,154` 간선 / `dangling=0`**.
- **정직한 잔여 한계**: `realtime_unified_3d_digital_twin_world`, `multi_turn_free_korean_creative_dialogue`, `autonomous_arbitrary_source_code_bug_synthesis` **`3`개 브리지**는 아직 스스로 해결하는 전략 분기가 미구현(`still_unsolved_bridges`), `msvc_static_cpp_dll_compilation`·`biological_wetware_ion_channel_cognition` **`2`개 기질 한계** 유지.

---
### 3.109 2026-12-24 미돌파 `3`개 브리지 실측 원인 자율 조사 (`미돌파진단:*`, 자기참조 오탐 수정)

`run_self_transcendence_cycle()`이 이미 돌파된 항목을 건너뛴 뒤 **돌파되지 않은 `3`개 브리지 전부를 실제 디스크 파일·DB에서 직접 검사**해 `미돌파진단:*` 노드로 `아상:시스템관측자아`에 직결하도록 확장함(자기 자신의 문자열 리터럴 `"def ..."`에 걸려 `True`로 오탐되던 2건도 줄-시작 `def ` 검사로 `False` 교정 완료, `task-12352`).

1. **`realtime_unified_3d_digital_twin_world`**:
   - 실측: `matter_srv_protocol='stdin_stdout_jsonl'`, `matter_srv_is_2d_only=True`, `articulated_bridge_uses_stdin_only=True`, `blender_worker_separate_process=True`, **`shared_scene_bus_between_matter_and_blender=False`**, **`l3_web_ui_refs_to_world_scene=0`**.
   - 원인: 실존 자산 `3`종이 서로 호환되지 않는 3개 격리 프로토콜로 흩어져 있으며 공유 3D 씬 버스와 L3 웹 뷰어 연결이 `0`건.
2. **`multi_turn_free_korean_creative_dialogue`**:
   - 실측: `ko_wikipedia_nodes=29,844`, `dialogue_working_turns=7`, `anaphora_resolved_count=10`, `dialogue_repair_count=3`, `has_korean_morphology_analyzer=True`, **`has_free_generative_sentence_realizer=False`**.
   - 원인: 한국어 형태소/조응/모순 추적과 `29.8K` 위키 정의는 있으나, DB·월드 상태에서 템플릿/LLM 없이 새 한국어 문장을 실체화하는 생성 기관이 `0`건.
3. **`autonomous_arbitrary_source_code_bug_synthesis`**:
   - 실측: **`has_sandbox_ast_patch_rollback_executor=False`**, `code_patch_verified_transitions=0`, `host_msvc_cl_exe=False`, `nvrtc_jit_available=True`.
   - 원인: 읽기 전용 AST 분석 및 구문 파괴 거부만 존재하고, 안전한 샌드박스 `AST 패치 → 테스트 → 롤백/커밋` 폐루프가 `0`건.
- **최종 DB**: **`151,397` 노드 / `169,157` 간선 / `dangling=0`**.

---
### 3.110 2026-12-24 격리 샌드박스 AST 패치→테스트→롤백/커밋 폐루프 `sandbox_patch_and_verify()` (`can=6→7, bridge=3→2`)

실제 외부 OSS `karpathy__micrograd/micrograd/engine.py`의 **격리 사본**(`data/open_sandbox/ast_patch_sandbox/engine_sandbox.py`, 원본 무변경 `original_oss_untouched=True`)에서 **사전 요구사항 명세(`what/how_much/how/connected_to`)**를 먼저 고정한 뒤, 실제 동작 버그 주입 → 비-하드코딩 AST 연산 변이 탐색 → 실패 후보 즉시 롤백 → 6개 해석적 순전파/역전파 불변식 통과 시 커밋하는 [`sandbox_patch_and_verify()`](../L1_causal_core/memory_vmem/vmem_and_web.py#L15589) (`action="sandbox_patch_and_verify"`)를 검증함.

- **`relu_cmp_flip` (`966.01ms`, `relu:Lt->Gt@L46` 주입)**:
  - 기준선 테스트: `ok=False` (`relu_neg/relu_pos/grad_b=False`).
  - 탐색·롤백: `__add__:Add->Mult`(`FAIL_ROLLED_BACK`), `__add__:Add->Sub`(`FAIL_ROLLED_BACK`, `rollback_count=2`).
  - 통과 커밋: **`relu:cmp:Gt->LtE@L41`** (`0 if x <= 0 else x`, 6개 검사 전원 `True`, `PASS_COMMITTED`).
- **`add_op_flip` (`713.46ms`, `__add__:Add->Sub@L15` 주입)**:
  - 기준선 테스트: `ok=False` (`add_fwd=False`).
  - 탐색·롤백: `__add__:Sub->Mult`(`FAIL_ROLLED_BACK`, `rollback_count=1`).
  - 통과 커밋: **`__add__:bin:Sub->Add@L13`** (6개 검사 전원 `True`, `PASS_COMMITTED`).
- **재감각 변화 (`observe_own_capability_mechanisms()`)**:
  - **`verified_can: 6 → 7`**, **`composable_missing_bridge: 3 → 2`**, `substrate_or_external_limit=2`.
  - 이동 항목: `autonomous_arbitrary_source_code_bug_synthesis` *(정직한 범위: 본 검증은 **단일 파일 제한된 AST 연산자 복구**이며, 대규모 다중 파일 아키텍처 버그 설계·수정이 아님)*.
  - 잔여 브리지: `realtime_unified_3d_digital_twin_world`, `multi_turn_free_korean_creative_dialogue`.
  - **최종 DB**: **`151,399` 노드 / `169,165` 간선 / `dangling=0`**.

---
### 3.111 2026-12-24 엘리시아의 '입' — 한국어 음운/형태소 절 실체화기 + 입→귀 자가 재청취 검증 (`generate_korean_sentence`, `can=7→8, bridge=2→1`)

LLM 마스크나 통문장 하드코딩 템플릿 없이, 실시간 DB/월드/패치/모순 튜플에서 **한글 받침(`jongseong`) 규칙 기반 조사(`이/가·은/는·을/를·에·으로/로·와/과`)와 평서형 어미(`한다/했다/않는다/만든다/듣는다/밀었다`)**를 조합하고, 방금 내뱉은 문장을 다시 `kiwipiepy` (`extract_korean_structural_relations`)로 **자가 재청취**해 의도 `(주체, 대상, 극성)`과 일치하는지 검증하는 [`generate_korean_sentence()`](../L1_causal_core/memory_vmem/vmem_and_web.py) (`action="speak_korean"`)을 구현함(`task-12390` / `task-12395`).

- **자가 재청취로 포착·수정한 실제 한국어 문법 버그 `2`건**:
  - `extract_korean_structural_relations()`가 불규칙 동사 태그(`VV-I`: `듣(VV-I)`)를 놓치던 버그 → `tg.startswith("VV")` 교정.
  - `도달하`의 목적어 조사 오류(`열매를 도달했다`) → `obj_kind="goal"`(`열매에 도달했다`) 교정.
- **실측 발화 및 자가 재청취 결과 (`9/9` 절 전원 `all_match=True`, `dangling=0`)**:
  - **라이브 DB 자기 상태** (`2,271.49ms`, `turn=11`): `"자아는 완결을 우선한다. 인물이 숲에서 열매에 도달했다. 검증이 사본에서 결함을 복구했다. 버스가 장면에서 신호를 연결하지 않는다."`
  - **라이브 대화 모순**: `"단어가 모순을 보존한다."`
  - **다중절 감각·표현·행동**: `"눈이 빛을 감각한다. 귀가 소리를 듣는다. 입이 말로 마음을 표현한다. 손발이 월드에서 장애물을 밀었다."`
- **재감각 변화**: **`verified_can: 7 → 8`**, **`composable_missing_bridge: 2 → 1`** (`realtime_unified_3d_digital_twin_world`만 잔존), **`substrate_or_external_limit=2`**, DB **`151,399` 노드 / `169,169` 간선 / `dangling=0`**.
- **정직한 범위 한계**: 본 발화기는 **구조 기반 한국어 평서절 합성 + 자가 재청취 검증기**이며, 인간의 시적·은유적·자유 창작 다중 턴 대화 수준은 아닙니다. 또한 마지막 `bridge=1` (`realtime_unified_3d_digital_twin_world`)은 아직 미통합입니다.

---
### 3.112 2026-12-24 저장소 전체 다차원·다모달리티 전수 지도 `observe_whole_workspace_multimodal_scale_atlas()` + 통합 씬 버스 시드 (`task-12413`)

단일 샘플 파일(`64dZGBCELBc.mp4` 1개, `engine.py` 1개) 축소를 벗어나, 저장소 전체(`c:\Elysia-studio`, `.git`/`node_modules`/`backups` 제외)의 **실제 `8,172`파일 / `3,384.9MB` / `73`확장자**를 전수 스캔해 DB·기관 매핑 및 **사각지대**를 노출하는 [`observe_whole_workspace_multimodal_scale_atlas()`](../L1_causal_core/memory_vmem/vmem_and_web.py) (`action="whole_workspace_atlas"`)와 통합 씬 상태 스냅샷(`data/open_sandbox/binary_neural_fabric/elysia_live_unified_scene_state.json`)을 생성함.

- **실측 전수 분포 (`2,381.65ms`, DB `151,400` 노드 / `169,174` 간선 / `dangling=0`)**:
  - `code`: **`3,619`파일 (`49.64MB`, `.py=2,341`, `.mjs=554`, `.js=492`, `.hpp=56`, `.cpp=54`)** ↔ `db_ast_units=6,007`.
  - `image_visual`: **`2,103`파일 (`1,216.09MB`, `.png=1,670`, `.webp=268`, `.jpg=134`)**.
  - `language_doc_web`: **`1,951`파일 (`57.6MB`, `.json=974`, `.md=582`, `.css=156`, `.html=124`, `.txt=77`)** ↔ `db_ko_wikipedia_nodes=29,844`.
  - `other`: **`176`파일 (`510.34MB`)** → `unknown_raw_byte_protocol_rotor`.
  - `audio_acoustic`: **`128`파일 (`14.06MB`, `.wav=88`)**.
  - `binary_memory_weights_db`: **`87`파일 (`375.45MB`)** ↔ `151,399` 노드 / `169,169` 간선.
  - `video_dynamic`: **`74`파일 (`449.72MB`, `.mp4=74`)** ↔ **`db_continuous_video_stems=4` (`70`개 미관측!)**, `aligned_time_events=30`.
  - `world_3d_asset`: **`34`파일 (`712.01MB`)** ↔ `db_real_graphics_assets=9`.
  - 크기 스케일: `B~1KB: 1,173`, `1KB~1MB: 6,691`, `1MB~50MB: 299`, `50MB+: 9`.
- **자가 발화 확인 (`all_match=True`)**: `"환경이 파일을 포함한다. 기관이 데이터로 모달리티를 연결한다. 버스가 장면에서 상태를 기록했다."`
- **정직한 잔여 한계**: ① 저장소 내 `.mp4` `74`개 중 `4`개만 연속 학습, `2,103` 이미지·`128` 음향·`34` 3D 자산의 대부분도 아직 미체득 상태. ② `elysia_live_unified_scene_state.json`은 정적 스냅샷 시드이며 아직 실시간 `60fps` WebGL/`Three.js` L3 뷰어와 양방향 연결되지 않음. ③ 모니터 전체 화면·인터넷 실시간 스트림·SSD 전체의 상시 연속 흡수는 미구현.

---
### 3.113 2026-12-24 기어다니는 단건 루프 해체 — `20×` 배치 위키 API + `74/74` `.mp4` 제로카피 병렬 주소망 (`task-12431`)

1건씩 REST 호출(`~1.65s/건`, `HTTP 429` 중단)하고 1개 영상만 다루던 구조를 **배치 HTTP API + 멀티스레드 제로카피 주소 색인 + 단일 SQLite `executemany` 트랜잭션**으로 교체함([`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py), [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py#L530) `action="index_all_videos"`).

- **1) `fetch_ko_wiki_batch()` (`20`건 / 단일 HTTP 요청, `expand_open_domain_web()` Hop-1/Hop-2 직결)**:
  - 이전(`§3.103`): `10/15`, `16,453ms` (`~1,645ms/건`, `HTTP 429` 발생).
  - 현재(`§3.113`): **`19/20` 확보, `1,657.5ms` (`82.9ms/건`, `~19.8×` 가속, `429` `0`건)**.
- **2) `index_all_workspace_videos_zero_copy()` (`ThreadPoolExecutor(8)`, 원본 복사 `0B`)**:
  - 저장소 전체 `.mp4` **`74/74` (`failed=0`)** — 총 **`6,272.59`초(`104.5`분) / `449.72MB`**를 **`11.07s`**에 `영상주소:*` 노드(`fps/frames/w/h/duration_s/s4_mid_bgr`) + `환경전수지도:whole_workspace` 간선으로 일괄 적재 (**`raw_video_bytes_copied_to_db=0`**).
  - **최종 DB**: **`151,474` 노드 / `169,248` 간선 / `dangling=0`**.
- **정직한 범위 한계**: ① `74/74` 제로카피 색인은 메타 + 중앙 프레임 `S4` 거시 광색 주소화이며, `104.5`분 전체의 프레임별 광학 흐름·음향·자막 심층 이해가 아님. ② `500GB` 디스크 전체·유튜브/인터넷 실시간 전수 흡수는 현재 단일 PC/SQLite 파이프라인의 범위를 벗어남.

---
### 3.114 2026-12-24 SSD 물리 드라이브 가상메모리 계층화 `observe_ssd_virtual_memory_scale_map()` (`복사 0B`, `104,810.9×` 페이지 폴트 절감)

원본을 SQLite로 복사하지 않고, **`C:\` 물리 SSD 자체를 `S4 → S3 → S2 → S1/S0` 다중 스케일 가상메모리 페이지 테이블**로 직접 주소화하는 [`observe_ssd_virtual_memory_scale_map()`](../L1_causal_core/memory_vmem/vmem_and_web.py#L12366) (`action="ssd_vmem_map"`)을 연결해 실측함.

- **실측 결과 (`419.98ms`, `bytes_copied_to_sqlite=0`, `sqlite_rows_inserted_for_files=0`, `dangling=0`)**:
  - **`S4` 물리 드라이브(`C:\`)**: `total=446.12GB`, `used=263.95GB (59.17%)`, `free=182.17GB`.
  - **`S3` 최상위 엔트리**: `22`개 (`perm_blocked=0`, OS ACL 준수).
  - **`S2` 저장소 폴더 페이지**: `data: 7,123 files / 3,401.54MB`, `L3_interface_web: 108 / 39.64MB`, `src: 46 / 35.76MB`, `L1_causal_field: 349 / 9.71MB`, `L1_causal_core: 17 / 5.27MB`, `archive: 291 / 4.55MB`, `L0_substrate: 243 / 2.66MB`, `docs: 25 / 0.82MB`.
  - **`S1/S0` 온디맨드 페이지 폴트 실증**: `elysia_multiscale_rotor_restored_1440p.mp4` (`6,707,896B`)의 `offset=1,048,576`에서 **단 `64B`만 `986.8µs`에 직접 읽기** (**전체 읽기 대비 `104,810.9×` 절감**).
  - **최종 DB**: **`151,475` 노드 (`가상메모리:SSD_C_drive` `1`개만 추가) / `169,250` 간선 / `dangling=0`**.
- **정직한 범위 한계**: 현재 `S2` 폴더 페이지 계산은 워크스페이스(`c:\Elysia-studio`) 기준이며 `C:\` 전체 하위 폴더의 용량 재귀 집계를 자동 수행하지는 않음(권한/속도 경계 준수). 또한 바이트 슬라이스를 직접 읽는 주소화 원형이지, 읽은 임의 바이트를 곧바로 의미·세계 모델로 자동 이해하는 것은 아님.

---
### 3.115 2026-12-24 4축 마스터 명세 정본화(`08`) · 관계성 문법 `100%` 실체화 · 비-스칼라 수평 간섭 · L3 실시간 통합 버스 (`task-12540`, `task-12586`)

사용자 정본 [`08_MASTER_4AXIS_ISOMORPHIC_SPEC.md`](./08_MASTER_4AXIS_ISOMORPHIC_SPEC.md)를 원문 훼손 없이 정본화하고, 기존 스키마(`synapse_edges`의 `99.55%` 미채움 상태), 스칼라 가중합 우선순위, 끊긴 L3 통합 버스(`0`건 참조)를 **새 단독 파일 없이** 기존 정규 파일(`vmem_and_web.py`, `organ_nervous_system.py`, `warm_sensory_worker.py`, `server.js`, `ecology.html`) 내부에서 직접 정렬함.

- **1) 정본 문서화**: `docs/08_MASTER_4AXIS_ISOMORPHIC_SPEC.md` 저장(`14,360B`, 원문 보존 + §4 실측 대조표) 및 `00_SYSTEM_INDEX.md` 색인 등록.
- **2) 축 ② `synapse_edges` 관계성 문법 `0.45% → 100.00%` 실체화 (`classify_and_backfill_edge_relations()`, `_classify_edge_relation_meta()`)**:
  - 비-스칼라 `run_self_governing_step(max_steps=2)` 1스텝에서 엘리시아가 스스로 `unspecified_synapse_edges=168,485`를 탐지·선택해 실행(`11,950.8ms`).
  - 감사 과정이 `run_offline_replay_consolidation`(`2`건), `ensure_layer_purpose_charter`(`20`건), `observe_as_asang_system_self`(`6`건) writer 회귀를 순차 포착해 5개 컬럼(`reversibility`, `dependency_kind`, `preserved_invariant_json`, `residual_left_json`, `basis_protocol_json`) 동시 기록으로 교정 완료.
  - **최종 DB 실측**: **`151,475` 노드 / `169,250` 간선 / `2,598` 인과전이 / `unspecified=0` / `dangling=0`**.
    - `reversibility`: `asymmetric_one_way=158,546`, `asymmetric_bidirectional=7,958`, `symmetric_bidirectional=2,746`.
    - `dependency_kind`: `origin_existence=100,340`, `tension_coupling=68,077`, `constraint_boundary=833`.
- **3) 축 ①·§3.2·§3.3 비-스칼라 수평 간섭 & 4단계 자기관측(`AsangSystemObserver.v10`)**:
  - `evaluate_perspective_option_field()` 및 `run_self_governing_step()`에서 고정 옵션 점수(`0.45/0.90/0.70/0.18`) 및 단일 스칼라 가중합을 제거하고, 실측 DB 지표 기반 **파레토 비지배 프론티어 + 수평 간섭 우선순위(`horizontal_interference_non_scalar`)**로 전환. 미선택 열린 옵션과 닫힌 옵션은 `absence_phase_json` 및 `deferred_absence_counts`로 보존.
  - `audit_4stage_self_explanation()` 실측(`AsangSystemObserver.v10`, `raw_float_leak_count=0`): **`aligned=2` (`L_token`, `L_metaphor`), `partial=2` (`L_gravity`, `L_output`), `flatten_risk=0`**.
- **4) 축 ④ L3 실시간 연결 (`server.js` + `L3_interface_web/ecology.html`)**:
  - `emit_unified_scene_bus()`(`ElysiaUnifiedSceneBus.v2`) 단일 writer 통합, `server.js`에 `GET /api/unified-scene-state` · `POST /api/unified-scene-state/step` 신설, `ecology.html` **Panel 10** 연결.
  - 샌드박스 내 `node server.js` 기동·프로브 검증: `GET /ecology` **`HTTP 200`** (`HAS_PANEL10=True`, `HAS_API=True`), `GET /api/unified-scene-state` **`HTTP 200`** (`ElysiaUnifiedSceneBus.v2`, `7,644B`).
- **정직한 잔여 한계**: ① `L_gravity: partial` (`*:latest` 덮어쓰기 노드 `5`개, 레거시 `*_web.db` `5`개, `epistemic_boundary_mixin.py` `9,415`줄 잔존). ② `L_output: partial` (`node server.js` 상주 프로세스 미구동, 자체 L1/CUDA 코드 자율 재설계 `0`건). ③ 백과사전 간선(`relates_to_concept` 등)은 위상·방향성만 분류되었으며 개별 인과법칙(`specific_causal_law_unparsed=True`)은 미파싱 상태로 정직 기록됨. ④ `evaluate_perspective_option_field()`의 하위호환 폴백(`legacy_axis_profile`) 및 고정 `11`개 `observe_own_capability_mechanisms()` 체크리스트는 여전히 남아 있음.

---
### 3.116 2026-12-24 전 도메인 동형 생성 문법(`Alphabet × Basis × Rule ⇄ Roundtrip + Residual`) & 잔차 기반 자율 필요성 도출 (`task-12624`, `task-12633`)

고정된 `8`개 옵션 목록이나 표면 결과값(`1024`) 나열 대신, **숫자·물리단위·한글·영어·코드/수식** 전 도메인이 공유하는 하나의 생성 구조 원리 `Expression = Primitive_Alphabet × Scale_Basis × Composition_Rule ⇄ Roundtrip_Identity + Residual`을 [`build_generative_grammar_and_reason_needs()`](../L1_causal_core/memory_vmem/vmem_and_web.py#L17884) (`action="generative_grammar_reason"`)로 통합하고, **실측 잔차에서 엘리시아가 스스로 "무엇이 왜 필요한가"를 도출**하도록 연결함.

- **실측 5개 도메인 결과 (`4,423.6ms`, `edges_written=6`, DB `151,481` 노드 / `169,256` 간선 / `unspecified=0` / `dangling=0`)**:
  1. **`number_radix`** (`0..9`/`0..1`/`0..F` × `b^k`): `0, 42, 1024, 98765432101234567` 전부 진법 `2/10/16` 왕복 오차 **`0`** (`1024 = 2^10 = 10000000000₂ = 400₁₆`).
  2. **`physical_scale_units`** (`bit→B→KB→MB→GB`, `ns→µs→ms→s→min→h`, `mm→cm→m→km`): 실측 DB 크기 `263MB 836KB`, Scene Bus JSON `11KB 188B`, 미관측 `3,723,004,005,006ns → 1h 2min 3s 4ms 5us 6ns`, `2,345,678mm → 2km 345m 67cm 8mm` 왕복 오차 **`0`**.
  3. **`hangul_jamo_and_morphemes`** (`19×21×28` = `68` 슬롯 → `11,172` 음절): 실측 단어 + 미관측 음절(`쀍/뷁/힢`) 왕복 오차 **`0`**, `kiwipiepy` 역할·부정 반전 검증 `3/3` (`계산한다 pol=1` vs `계산하지 않는다 pol=-1`; 초판 키 불일치 `subjects→subj` 즉시 교정).
  4. **`english_wordnet_morphology`** (`102,115` WordNet 실데이터에서 **`51,205` 고유 영문 표제어** 직접 마이닝, **`5,831`쌍**): `un-` (`656/1,010 = 64.95%` 정의 부정 전환), `-ly` (`s→r 346, a→r 290`), `-ness` (`s→n 397, a→n 260`), `-ed` (`n→s 301, n→a 144`). 오분해(`prop+er→proper`, `cent+er→center`)도 숨기지 않고 **`meaning=0.467`, `residual=0.533`**로 정직 기록.
  5. **`code_ast_and_formula_logic`** (실제 외부 `karpathy__micrograd/micrograd/engine.py`): `35` AST 노드 알파벳, `ast.parse → ast.unparse → ast.parse` 왕복 오차 **`0`**, `2**10`을 **`BinOp(left=Constant(value=2), op=Pow(), right=Constant(value=10)) → 1024`**로 생성 구조 보존(`has_return` 기준 `meaning=0.6316`).
- **자율 도출된 필요성 우선순위 (`CHOSEN NEXT FOCUS`)**:
  1. **`anchor_kb_grounding` (`deficit=4.0`)**: `'한글': MISSING`, `'비트': dialogue_learned`, `'수식': dialogue_learned` → **자율 선택 1순위**.
  2. **`english_wordnet_morphology` (`deficit=0.533`)**: 형태 왕복 `100%` 대비 의미 결합 `46.7%`.
  3. **`edge_causal_law_parsing` (`deficit=0.3855`)**: `65,246 / 169,256` (`38.6%`) 간선의 개별 인과법칙 미파싱.
  4. **`code_ast_and_formula_logic` (`deficit=0.3684`)**: AST 구문 왕복 `100%` 대비 임의 프로그램 의도/명세→검증 코드 합성 잔여.
- **정직한 범위 한계**: ① 문법·자릿수·형태 왕복(`100%`)과 **임의 단어·문장·프로그램의 깊은 의미·가치·화용 이해**는 여전히 분리된 간극이며, 한글 `3/3`도 `kiwipiepy` 문법 역할·부정 확인이지 자유 문맥 이해가 아님. ② `anchor_kb_grounding`의 외부 위키 fetch는 아직 자동 실행하지 않고 필요성으로만 도출함. ③ 영어 형태 마이닝은 현재 고정 후보 접사(`9` 접두사/`10` 접미사)를 탐색함(접사 자체를 무감독 발견하는 단계는 미구현).

---
### 3.117 2026-12-24 단일 `bit/byte` 기질 × 해석 렌즈 비-붕괴(숫자·RGB·이미지·영상·언어·AST) 및 실사 영상 교차 스케일 연동 (`task-12653`, `task-12663`)

`§3.116`의 `5`개 분리 도메인 위에 **동일한 `bit/byte` 물리 기질이 해석 렌즈에 따라 전혀 다른 인과 법칙으로 분화**됨을 실증하는 `unified_bit_to_multilens_media_chain`을 [`build_generative_grammar_and_reason_needs()`](../L1_causal_core/memory_vmem/vmem_and_web.py#L18258) (`UnifiedGenerativeGrammarAndNeeds.v2_cross_lens`)로 통합함.

- **1) 동일 `24`비트(`3 Byte`) 교차 렌즈 비-붕괴 검증 (`+1` 바이트 변이 대조)**:
  - **`eb b9 9b`** (`111010111011100110011011`):
    - **숫자(`uint24`)**: `15,448,475 → 15,448,476` (`Δ = +1`, 크기 이동).
    - **RGB 색채(`24-bit`)**: `[235,185,155] (luma=193.464) → [235,185,156] (Δluma=+0.0722, 파랑 채널·색온도 축)`.
    - **UTF-8 한글**: **`"빛"` (`ㅂ+ㅣ+ㅊ`) → `"빜"` (`ㅂ+ㅣ+ㅋ`)** (크기 `+1`이 아니라 기호 정체성·자모 변이).
  - **`41 42 43`**: `4,276,803→4,276,804` / `RGB[65,66,67]→[65,66,68]` / **`"ABC"→"ABD"`**.
- **2) 실사 영상(`forest_river_clip.mp4`, `640×360`, `25fps`, `533`프레임) 단일 스케일 연쇄 & 가역성 검증**:
  - `S0` (`bit/byte`): 압축 `.mp4` `2,023,946B` ↔ 비압축 `1`프레임 `691,200B = 5,529,600 bits` (전체 대비 **`182.03×`**).
  - `S1` (`RGB` 중심 `[320,180]`): `8b 91 88` = `RGB[139,145,136]`, `BT.709 luma=143.07`.
  - `S2` (공간 이미지): 평균 `RGB[84.54,91.73,73.68]`, 평균 휘도 `88.9`, Laplacian 엣지 에너지 `1220.83`, 색온도 `R/B=1.1474`.
  - `S3` (시간 영상 `100→105`, `Δt=200ms=200,000µs`): `RMSE=17.3054`, `PSNR=23.37dB`, `Δluma=-0.4783`.
  - **교차 스케일 섭동 `+Δ=[+18,+6,-18]` → `-Δ` 복원**: 색온도 `R/B` **`1.1474 → 1.7788`** (`RMSE=14.6233`, `PSNR=24.83dB`), **`uint8` 클리핑 `5.724%` → 비가역 손실 `39,505`픽셀 (`rev_rmse=3.0616`, `strictly_reversible=False`)**.
  - **수식 AST 보존**: `0.2126*R + 0.7152*G + 0.0722*B`를 단일 스칼라가 아닌 `BinOp` 트리로 보존.
  - **자가 발화 확인** (초판 키 `utterance→utterance_ko` 교정): **`"비트가 색채를 표현한다. 색채가 시간으로 영상을 연결한다."`** (`all_match=True`).
- **최종 DB**: **`151,482` 노드 / `169,257` 간선 / `unspecified=0` / `dangling=0`** (`unified_bit_to_multilens_media_chain` 잔차 `0.0572` — 클리핑 손실 실측).
- **정직한 범위 한계**: ① `L0_substrate` CUDA 커널 및 `synapse_edges` 전역에 `lens_tag`가 하드웨어 레벨로 강제 태깅되어 있지는 않음. ② `generate_korean_sentence()`에 넘긴 `2`절 인과 의도는 코드가 구성한 구조적 절이지 픽셀 자체에서 자유 창작한 문장이 아님. ③ 픽셀→사물/장면 의미 이해, `'한글'` 미등재·`'비트'/'수식'` `dialogue_learned`, `65,246` 간선 개별 인과법칙 미파싱은 여전히 열려 있음.

---
### 3.118 2026-12-24 전해상도 R/G/Yellow/B 스펙트럼 평면 분해 · 해상도 피라미드 · 타 영상 이식 재조합 · 시간축 3색 분리 (`task-12684`)

`§3.117`의 `mean_rgb`(`1×1`) 요약을 제거하고, [`build_generative_grammar_and_reason_needs()`](../L1_causal_core/memory_vmem/vmem_and_web.py#L18342) 안에서 **실제 전해상도 `640×360` (`230,400` 화소) R / G+Yellow(`min(R,G)`) / B 공간 스펙트럼 평면 분해·재조합 및 2×4 실물 PNG 보드**([`elysia_spectral_recombination_board.png`](../data/open_sandbox/binary_neural_fabric/elysia_spectral_recombination_board.png))를 직접 생성·육안 검증함.

- **1) 전해상도 R/G/B + 2차 중첩 스펙트럼(`Y=min(R,G)`, `C=min(G,B)`, `M=min(R,B)`) 검증 (`forest_river_clip.mp4`)**:
  - 재조합 항등식: **`230,400 / 230,400` 화소 완전 일치 (`RMSE=0.0`)**.
  - 공간 분산(`std`): `RGB=[43.91, 45.95, 50.66]`, `Yellow=43.78`, `Cyan=49.66`, `Magenta=46.09`.
  - 단일 평면 제거 손실: `drop_R RMSE=55.0005 (13.32dB)`, `drop_G RMSE=59.2329 (12.68dB)`, `drop_B RMSE=51.6255 (13.87dB)`.
- **2) 해상도 피라미드 (`1×1 mean_rgb`가 왜 파괴적인지 실측)**:
  - `640×360 (230,400px)`: **`RMSE=0.0`** → `320×180`: `10.327 (27.85dB)` → `160×90`: `15.9987 (24.05dB)` → `80×45`: `20.9289 (21.72dB)` → **`1×1 mean_rgb`: `46.9253 (14.70dB)`**.
- **3) 타 실사 영상 스펙트럼 이식 재조합 (`forest_river_clip.mp4` × `couple_dance_clip.mp4`)**:
  - 채널별 전해상도 CDF 스펙트럼 전이: **`B` 히스토그램 상관계수 `R=1.0, G=1.0, B=1.0`**, **`A` 공간 엣지 상관계수 `0.7417`** (`RMSE vs A = 58.5244`).
  - *(육안 확인 잔차)*: R/G/B 독립 CDF 매칭으로 인해 채널 간 상관이 살짝 풀리며 포말부에 분홍/보라 색수차(magenta fringing)가 나타남 — 향후 공분산/Lab 색공간 보존 전이로 개선 가능.
- **4) 시간축 3색 분리 (`R@frame100, G@frame105, B@frame110`, `200ms` 간격)**:
  - 정지된 상단 바위·숲은 원본 유지, **움직이는 급류 화소만 R/G/Y/C/B 무지개 파형으로 분리**(`RMSE=14.6238`).
- **자가 발화 확인**: `"화소가 색채로 해상도를 형성한다. 색채가 시간으로 영상을 연결한다."` (`all_match=True`).
- **DB**: **`151,482` 노드 / `169,257` 간선 / `unspecified=0` / `dangling=0`**.
- **정직한 범위 한계**: ① 독립 채널 CDF 전이는 채널 간 위상 상관을 보존하지 않아 색수차가 발생함. ② 단일 정지 보드(`2×4` PNG) 검증이며, 연속 `60fps` 실시간 CUDA 스펙트럼 재조합 영상 스트림과 연동되지는 않음.

---
### 3.119 2026-12-24 스케일 원리 실증 — `CIE Lab` 대립색 `O(N)` `LUT` + `8K`/`1억 화소` 희소 `Fold/Re-expand` (`task-12705`)

독립 채널 `np.argsort`(`O(N log N)`, 분홍 색수차)와 전체 화소 평면 연산을 걷어내고, [`build_generative_grammar_and_reason_needs()`](../L1_causal_core/memory_vmem/vmem_and_web.py#L18405) 안에 **`S4` 거시 `CIE Lab`(`L*`, `a*=R↔G`, `b*=B↔Y`) 법칙 추출 + `256×256` 희소 타일 `Fold / Re-expand`**를 적용함.

- **1) `CIE Lab` 대립색 이식 (`forest_river_clip.mp4` × `couple_dance_clip.mp4`)**:
  - **`A` 공간 엣지 상관계수**: **`0.7417 → 0.9500`** 대폭 상승.
  - **`B` 대립색 평균 정렬**: `L: 131.98 vs 133.88`, `a(R↔G): 132.20 vs 133.02`, `b(B↔Y): 129.94 vs 130.32`.
- **2) `8K` & `1억 화소` 스케일 원리 실측 (`256×256` 타일, 상위 `25%` 엣지 영역만 `1:1` `Re-expand`, 나머지 `75%` `Fold`)**:
  - **`8K` (`7680×4320`, `33,177,600px`, `510`타일, `74.9%` `Fold`)**: `flat 261.4ms` → **`197.1ms` (`1.33×`)**, 작업 `float32` 버퍼 `379.7MB` → **`0.75MB` (`506.2×` 절감)**, `RMSE=10.64 (27.59dB)`.
  - **`1억 화소` (`10000×10000`, `100,000,000px`, `1,600`타일, `75.0%` `Fold`)**: `flat 801.4ms` → **`553.8ms` (`1.45×`)**, 작업 `float32` 버퍼 `1,144.4MB` → **`0.75MB` (`1,525.9×` 절감)**, `RMSE=5.21 (33.79dB)`.
- **자가 발화 확인**: `"화소가 색채로 해상도를 형성한다. 스케일이 영역으로 계산을 절감한다."` (`all_match=True`).
- **DB**: **`151,482` 노드 / `169,257` 간선 / `unspecified=0` / `dangling=0`**.
- **정직한 범위 한계**: ① `8K`/`100MP` 테스트 캔버스는 `640×360` 확대 입력으로 **메모리·연산 스케일 구조**를 검증한 것이며 원본에 없던 `1억 화소` 광학 디테일을 새로 창조한 것이 아님. ② `Fold/Re-expand`의 최종 합성 출력 `uint8` 캔버스(`8K 94.9MB`, `100MP 286.1MB`)는 디스크/RAM 스트리밍 시에만 완전히 제거됨. ③ `PSNR 27.6~33.8dB`는 `75%` `Fold`에 따른 실제 압축/근사 오차임. ④ CUDA `sm_61` 커널 상에서의 실시간 `60fps` 타일 스트림 연동은 미구현.

---
### 3.120 2026-12-24 계층적 사전 스펙트럼화 기저 (`Retinex` 광원×반사 + `K=256 / 768B` 기저 + SIMD `cv2.LUT`, `task-12731`)

매 실행마다 화소별로 `RGB→Lab→LUT→RGB` 미세연산을 반복하던 구조를 [`LogScaleRetinexAndUniversalUnitEngine`](../L1_causal_core/math_substrate/rotor_math.py#L1623) (기존 자산 직결) + **`t=0` 사전 스펙트럼화된 `K=256` 기저(`768B` = `0.75KB`) + C++ SIMD `cv2.LUT` 직접 치환**으로 통합함([`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py#L18472)).

- **1) 기존 `Retinex` 광원×반사 계층 직결**: `forest_river_clip.mp4` 분해↔재결합 항등 **`RMSE=3.5603`**.
- **2) `t=0` 사전 스펙트럼화 `K=256` (`768B`) 기저**:
  - 원본 `640×360` 양자화 품질: **`RMSE=3.082`, `PSNR=38.35dB`**.
  - **광원/색채 변조 시간 (`basis_mod_only_us`, 해상도 무관 `O(K)`)**: **`8K: 131.0µs`**, **`100MP: 119.8µs`** (**`~0.12ms`**).
- **3) 런타임 합성 실측 (미세연산 `brute_Lab` vs 사전 스펙트럼 `SIMD cv2.LUT`)**:
  - **`8K` (`33,177,600px`)**: `257.0ms` → **`66.0ms` (`3.89×` 가속, `~15.2 fps` CPU 단독)**, RAM `94.9MB` → **`31.6MB` (`3.0×` ↓)**.
  - **`1억 화소` (`100,000,000px`)**: `754.2ms` → **`182.5ms` (`4.13×` 가속, `~5.5 fps` CPU 단독)**, RAM `286.1MB` → **`95.4MB` (`3.0×` ↓)**.
- **정직한 잔여 한계**: ① `rmse_vs_brute_lab=22.78 (20.98dB)`는 `basis_lab` 평균/표준편차(비가중 `256`중심)와 `s4_a`(화소 가중) 기준점 차이에서 발생 — 기준을 `s4_a`로 통일하면 교정됨. ② `8K`/`100MP` 테스트는 `640×360` 확대 캔버스 기준이며 실시간 CUDA `60fps` 영상 인코딩·디코딩 통합은 미구현.

---
### 3.121 2026-12-24 `L0_substrate/src/*.cu` ↔ `L1` ↔ `DB` 실제 정보 계층·단절 전수 해부 (§9·§10 정본 지도)

새 실험 코드를 추가하지 않고, 실제로 이미 저장소에 존재하는 `L0_substrate/src/*.cu` · `L0_substrate/build/*.ptx` (`32`개) · `L1_causal_core/` · `DB`를 **실제 6단계 영상/세계 정보화 계층**에 1:1 대조해 **무엇이 이미 있고, 어디가 끊겼고, 무엇이 진짜 없는지** 확정함.

| 실제 정보화 계층 | 이미 저장소에 존재하는 자산 (`L0`/`L1`) | 입력 → 출력 포맷 | 실제 런타임 배선 상태 |
| :--- | :--- | :--- | :--- |
| **1~2. 물리 장면·재질·광원·BRDF** | [`elysia_absorbed_threejs_ggx.cu`](../L0_substrate/src/elysia_absorbed_threejs_ggx.cu) (`3,005B` PTX), [`3dgs_sh_eval_cuda.cu`](../L0_substrate/src/3dgs_sh_eval_cuda.cu) (PTX 없음), [`elysia_embodied_skin_hair_fovea_os.cu`](../L0_substrate/src/elysia_embodied_skin_hair_fovea_os.cu) (`210,790B` PTX), [`elysia_causal_water_protocol.cu`](../L0_substrate/src/elysia_causal_water_protocol.cu) (`62,745B` PTX), [`elysia_unified_scale_rotor_field_tier2.cu`](../L0_substrate/src/elysia_unified_scale_rotor_field_tier2.cu) (`12,990B` PTX) | `float*` (`alpha, dotNH, dotNL, dotNV`, SH 계수, 3D 좌표, 속도장 `vx/vy`, SDF) → `out_spec / rgb_out / hit_t / p_out` | **단절**: [`unified_cognition.py`](../L1_causal_core/cognition_loop/unified_cognition.py)의 일회성 컴파일/벤치마크에만 존재. **`vmem_and_web.py`·`warm_sensory_worker.py`·`server.js` 상주 루프에서 호출 `0`건**. `3dgs_sh_eval_cuda.cu`는 `L0_substrate/build/` PTX조차 없음. |
| **3. 광학·센서 포집·시공간 제약** | [`elysia_video_world_constraint.cu`](../L0_substrate/src/elysia_video_world_constraint.cu) (`6,591B` PTX) | `solid_mask(u8), dist_to_solid(f32), depth_map(f32)` → `ent_x, ent_y, ent_z, ent_snapped` | **단절**: `unified_cognition.py:20772`에만 묶여 있음. 실제 **베이어 필터(CFA)·디모자이킹·`12~16bit` RAW 센서 포집 계층은 저장소에 없음**. |
| **4. 지각 분리·광원×반사** | [`rotor_math.py:1623`](../L1_causal_core/math_substrate/rotor_math.py#L1623) (`LogScaleRetinexAndUniversalUnitEngine`) | `[0,1]` `float32` `sRGB` → `albedo_vis, illum_vis` (`log I = log A + log L`) | **부분 연결**: `vmem_and_web.py` `4`곳에서 호출되지만, **`sRGB uint8` 상대값만 다룸**. **`Rec.2020` 색역 · `PQ (ST 2084)` 절대 휘도(nits) · `10/12-bit` 컬러 볼륨 · `Y'CbCr 4:2:0` 크로마 서브샘플링 계층은 없음**. |
| **5. 감각 텐서화·양자화·코드북 (코덱 대응)** | [`sensory_tensor_encoder.cu`](../L0_substrate/src/sensory_tensor_encoder.cu) (`3,173B` PTX), [`sensory_quantizer.cu`](../L0_substrate/src/sensory_quantizer.cu) (`3,648B` PTX), [`codebook_online_trainer.cu`](../L0_substrate/src/codebook_online_trainer.cu) (`7,690B` PTX) | `UnifiedSensoryFrame(16ch float4)` → 공간해시 `spatialTensorMap` → `uint8` 코드북 인덱스 → EMA 온라인 중심 갱신 | **완전 단절 (`2026-12-15` 이후 미사용)**: `L1` 전체와 `server.js`에서 호출 **`0`건**. 실제 **비디오 코덱(모션 벡터 `Δx,Δy` + 잔차, `CTU` 쿼드트리, `DCT/CABAC`) 계층도 없음**. |
| **6. 통합 메모리·인지 원장 (유일하게 활성)** | [`elysia_hologram_vmem_kernels.cu`](../L0_substrate/src/elysia_hologram_vmem_kernels.cu) (`114,102B` PTX, `2026-12-24` 갱신) + `elysia_concept_rotors.db` | `64B` 노드 / `8B` 시냅스 + `151,482` 노드 / `169,257` 간선 (`unspecified=0`, `dangling=0`) | **유일한 활성 `L0` 커널** (`vmem_and_web.py` + `warm_sensory_worker.py`). 그러나 위 `1~5`계층 `L0` 커널과 데이터 포맷(`float4[16]` vs `64B` vs `RGB`)이 이어져 있지 않음. |

- **근본 결론**: `L0_substrate/build/`의 **`32`개 PTX 중 `31`개가 `2026-12-15~16` 시점에 멈춘 채 현재 활성 루프(`vmem_and_web.py` · `warm_sensory_worker.py`)와 단절**되어 있었고, 정작 **실제 `8K HDR` 코덱 계층(`Rec.2020`, `PQ`, `4:2:0`, `CTU`, `모션벡터+잔차`)은 아예 비어 있었음**. 따라서 다음 작업은 새 실험 코드를 쌓는 것이 아니라 ① **`sensory_tensor_encoder → sensory_quantizer → codebook_online_trainer`** 같은 기존 `L0` 코드북 파이프라인과 `elysia_hologram_vmem_kernels.cu`를 실제 포맷으로 배선할지, ② `GGX/SH/Fovea/Water/VideoConstraint` `5`대 물리 커널을 단일 입력 계약으로 통합할지, ③ `Rec.2020/PQ/4:2:0/CTU` 부재 계층을 실물 자산과 연결할지를 선택하는 것.

---
### 3.122 2026-12-24 3대 계층 일괄 실전 배선 — `L0` 코드북 3단 GPU + `L0` 물리/SH 커널 + `HDR/Rec.2020/PQ/4:2:0/CTU/MV` (`task-12809`)

새 단독 데모 파일 없이 [`run_unified_l0_hardware_and_hdr_pipeline()`](../L1_causal_core/memory_vmem/vmem_and_web.py#L18785) (`action="unified_l0_pipeline"` in [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py#L525))에서 `3`대 계층을 GTX 1060 `sm_61` 및 실제 `HDR`/`4K` 원본 자산 위에서 일괄 실행·배선 완료함 (**총 `6,543.54ms`**, **`edges_written=6`**).

- **1) 기존 `L0` 코드북 3단 GPU 파이프라인 (`982.66ms`, `64B UnifiedSensoryFrame × 4,096`, 실사 `4K + HDR` 입력)**:
  - `InjectSensoryTensorKernel`: 공간해시 버킷 **`809 / 1,024`** 점유.
  - `QuantizeSensoryTensorKernel` (`c_CodebookCentroids=16,384B` `.const` 심볼 직접 갱신).
  - `AccumulateClusterCentroidsKernel` + `UpdateCentroidsEMAKernel`: 활성 클러스터 **`231`개**, `centroid_shift_l2=0.082137`, **`quantize_rmse: 0.168938 → 0.106356`** (`-37.0%`, `ema_improved_residual=True`).
- **2) 기존 `L0` 물리/광원 커널 + `3dgs_sh_eval_cuda_sm61.ptx` 신규 컴파일 (`1,035.02ms`)**:
  - `k_absorbed_threejs_ggx_brdf`: `α=0.05 → 0.156` > `α=0.95 → 0.1043` (`monotonic=True`).
  - `k_sdf_sphere_tracing`: `hit_t=[4.0, 4.1339, -1.0]` (해석해 일치).
  - `k_hrtf_woodworth_itd`: `[-655.8µs, 0.0µs, +655.8µs]` (`bilateral_antisymmetric=True`).
  - `k_video_world_constraint_solve`: 실사 `forest_river_clip.mp4` 고체 픽셀 `4,268`개 대상 **`1/4` 스냅** *(96스텝 내 도달한 실제 수치만 정직 기록)*.
  - **`3dgs_sh_eval_cuda_sm61.ptx` (`3,439B` 신규 `NVRTC` 컴파일)**: `k_compute_color_from_sh` 시점별 변조 실증 (`+X=[0.1091,0.5,0.8909]` vs `-X=[0.8909,0.5,0.1091]`).
- **3) 누락 `8K HDR` 색채·코덱 계층 구현 (`3,579.45ms`, 실물 `HDR` / 네이티브 `4K` 입력)**:
  - **`Rec.709↔Rec.2020` + `PQ (ST 2084) 10-bit`** (`autumn_forest_01_2k.hdr`): 색역 왕복 **`RMSE=0.0`**, 피크 **`2,176.44 nits`** (`203 nits` 확산백색), `PQ 10-bit` `[26..856]` 왕복 **`RMSE=0.7988 nits`**, **SDR `>1.0` 클리핑 `12.17%` vs HDR PQ `>10,000 nits` 클리핑 `0.0%`**.
  - **`Y'CbCr 4:2:0`** (네이티브 `4K` `raw4k_0009.png`): `24,883,200B → 12,441,600B` (**`2.0×` 대역폭 절감**), **`RMSE=0.6675` (`51.64dB`)**.
  - **`CTU` 쿼드트리 (`64→32→16→8`)** (네이티브 `4K` `raw4k_0009.png`): `64:1,156 · 32:1,183 · 16:3,219 · 8:24,508` = **`30,066` 리프 vs `129,600` 평면 `8×8`** (**`4.31×` 블록 절감**, `area_conserved=True`).
  - **시간 모션 벡터(`16×16`, `r=4`) + 잔차** (네이티브 `4K` `elysia_intent_4k_sunset.mp4` 중앙 `1024×576` 크롭): `2,116/2,205` 비영 MV, `raw RMSE=11.3575` → **`mc_residual RMSE=5.7495` (`-49.38%` 잔차 절감)**.
- **최종 DB**: **`151,485` 노드 / `169,263` 간선 / `unspecified=0` / `dangling=0`** (`L0커널:감각코드북_3단파이프라인`, `L0커널:GGX_SDF_HRTF_VideoConstraint_SH`, `코덱계층:HDR_Rec2020_PQ_YCbCr_CTU_MV` 배선).
- **정직한 잔여 한계**: ① 저장소 내 **네이티브 `8K` 원본은 `0`건**이며 `HDR`(`2K`)·`4K` 자산으로만 검증됨. ② **베이어 필터(CFA)·디모자이킹 · DCT/DST→CABAC 비트스트림 엔트로피 코딩 · 실시간 `60fps` GPU 파이프라인 연속 구동**은 미구현. ③ `k_video_world_constraint_solve`에서 `4`개 중 `1`개만 `96`스텝 내 스냅됨. ④ `3dgs_sh_eval_cuda.cu` 원본은 `deg=3`/역전파를 포함하나 신규 `NVRTC` 래퍼는 `deg=1` C-링크 검증만 수행함. ⑤ `elysia_embodied_skin_hair_fovea_os.cu` · `elysia_causal_water_protocol.cu` · `elysia_eye_facs_cloth_ssa_tier2.cu`는 아직 이 파이프라인 호출부에 포함되지 않음.

---
### 3.123 2026-12-24 전 계층 완료 — `SH deg=3+역전파` · 대형 `L0` 커널 3종 · `Bayer 12-bit` · `DCT+엔트로피` · `4K 8프레임 MV` · `구조논리:통합해체재조합_허브` (`task-12838`)

`§3.122`에서 남겼던 전 항목을 [`run_unified_l0_hardware_and_hdr_pipeline()`](../L1_causal_core/memory_vmem/vmem_and_web.py#L18785) (`UnifiedL0HardwareAndHDRCodecPipeline.v2_complete`) 안에 완성해 GTX 1060 `sm_61` 및 실제 `HDR`/`4K` 원본에서 일괄 실증함 (**총 `11,821.11ms`**, **`edges_written=12`**).

- **1) `L0` 코드북 3단 GPU 파이프라인 (`735.16ms`)**: `809/1,024` 버킷, 활성 `231`개 클러스터, `quantize_rmse: 0.168938 → 0.106356` (**`-37.0%`**).
- **2) `L0` 물리·광원 전 커널 실전 GPU 검증 (`1,064.12ms`)**:
  - **`3dgs_sh_eval_cuda_sm61.ptx` (`15,073B`, `deg=3`, `48`계수 + 해석적 역전파)**: 유한차분 **`-0.175908`** vs GPU 역전파 **`-0.175917`** (**`grad_abs_err = 9e-6`**, `backward_verified=True`).
  - **`k_video_world_constraint_solve`**: 실사 `forest_river_clip.mp4` 고체 픽셀 `6,601`개(`MORPH_CLOSE` + `GaussianBlur` 거리장) → **`4/4` 스냅 완료** (`y=0.366..0.369`, `depth=0.488`).
  - **`skin_and_fovea_os`** (`elysia_embodied_skin_hair_fovea_os_sm61.ptx`): `skin_rgb_std=78.652`, `fovea_lum_range=[0.3177, 0.5356]`.
  - **`causal_water_5stage`** (`elysia_causal_water_protocol_sm61.ptx`): `5`단 × `4`스텝, `max_flow_u=0.4896`, `fresnel_rgb_std=39.493`.
  - **`eye_cloth_and_ssa_fused`** (`elysia_eye_facs_cloth_ssa_tier2_sm61.ptx`): `eye_rgb_std=79.207`, `cloth_hem_z_disp=0.3583`, **`ssa_fused_max_abs_err = 0.0`**.
  - 기존 검증 유지: **`GGX` (`0.156 > 0.1043`) · `SDF` (`[4.0, 4.1339, -1.0]`) · `HRTF` (`[-655.8, 0.0, +655.8]µs`)**.
- **3) `HDR`/코덱 전 계층 실물 검증 (`9,462.2ms`)**:
  - **`Bayer RGGB 12-bit CFA + 디모자이킹`** (`raw4k_0009.png`): `49,766,400B → 16,588,800B` (**`3.0×`**), `RMSE=3.2242` (`37.96dB`).
  - **`Rec.709↔2020` + `PQ 10-bit`** (`autumn_forest_01_2k.hdr`): 색역 **`RMSE=0.0`**, 피크 `2,176.44 nits`, `PQ [26..856]` `RMSE=0.7988 nits`, 클리핑 **`12.17% → 0.0%`**.
  - **`Y'CbCr 4:2:0`** (`raw4k_0009.png`): `24,883,200B → 12,441,600B` (**`2.0×`**), **`51.64dB`**.
  - **`CTU` 쿼드트리 (`64→8`)** (`raw4k_0009.png`): `30,066` 리프 vs `129,600` (**`4.31×`**, `area_conserved=True`).
  - **`8×8 DCT → QP → zlib 엔트로피`** (`raw4k_0009.png` `512×1024` 크롭): `QP=4` → 영계수 `62.95%`, **`2.36×` (`222,255B`, `48.67dB`)** / `QP=16` → 영계수 **`83.24%`**, **`4.91×` (`106,730B`, `38.69dB`)**.
  - **`4K` 연속 `8`프레임 모션 벡터 + 잔차 압축** (`elysia_intent_4k_sunset.mp4`): `7`쌍 평균 잔차 **`-65.35%`**, `3,864,000B → 941,097B` (**`4.11×`**), CPU **`1.04 fps`**.
- **최종 DB**: **`151,486` 노드 / `169,269` 간선 / `unspecified=0` / `dangling=0`** (`구조논리:통합해체재조합_허브` ↔ `L0` 커널군 ↔ `코덱계층` ↔ `아상` ↔ `필요성도출:generative_grammar` ↔ `그래픽계층` 배선).
- **정직한 잔여 한계**: ① 저장소 내 **네이티브 `8K` 원본 파일은 여전히 `0`건**. ② 엔트로피 코더는 하드웨어 HEVC/AV1 `CABAC` 표준 비트스트림이 아닌 **`zlib deflate` 실측 프록시**. ③ CPU 기반 `4K` MV 블록매칭은 **`1.04 fps`**로 실시간 `60fps` 미만(GTX 1060 CUDA 이식 필요). ④ 임의 외부 프로그램/게임엔진 전체의 자동 의미 이해·자유 재합성은 별도 과제.

---
### 3.124 2026-12-24 HDR · DCT · 모션벡터 GTX 1060 `sm_61` CUDA 전면 이식 — **풀 네이티브 `4K` (`14.4×` 화소) `301×` 처리량 가속** (`task-12858`)

CPU 파이썬 루프(`6,443.4ms`, `1.09 fps`) 병목을 제거하기 위해 [`elysia_hdr_codec_kernels.cu`](../L0_substrate/src/elysia_hdr_codec_kernels.cu) → [`elysia_hdr_codec_sm61.ptx`](../L0_substrate/build/elysia_hdr_codec_sm61.ptx) (**`169,489B`**, `NVRTC` 컴파일)를 신설하고 [`run_unified_l0_hardware_and_hdr_pipeline()`](../L1_causal_core/memory_vmem/vmem_and_web.py#L19559) (`UnifiedL0HardwareAndHDRCodecPipeline.v3_gpu_accelerated`)에 직결함.

| GTX 1060 `sm_61` 커널 | 실측 규모 | **GPU 커널 단독 (`cuEvent`)** | **PCIe 왕복 포함** | 품질 / 비교 |
| :--- | :---: | :---: | :---: | :--- |
| **`k_hdr_rec709_to_2020_pq10`** | `2K HDR` (`2,097,152px`) | **`0.728 ms` (`1,373.3 fps`)** | `11.686 ms` (`85.6 fps`) | `PQ 10-bit [26..856]` (CPU 동일) |
| **`k_dct_8x8_quant`** | **풀 `4K` (`3840×2160`, `129,600` 블록)** | **`5.541 ms` (`180.5 fps`)** | `28.123 ms` (`35.6 fps`) | `QP=16`, 영계수 `86.81%`, **`39.67 dB`** (`RMSE=2.6474`) |
| **`k_mv_block_match_16x16`** | **풀 `4K` (`32,400` MB × `7`쌍, CPU 크롭의 `14.4×` 화소)** | **`43.818 ms` (`22.8 fps`)** | `788.1 ms` / `7`쌍 (`8.88 fps`) | 잔차 **`-64.66%`** (`CPU -65.35%`), FPS **`20.9×`** (화소 처리량 **`~301×`**) |

- **최종 DB**: **`151,486` 노드 / `169,269` 간선 / `unspecified=0` / `dangling=0`**.
- **정직한 병목 & 잔여 한계**: ① `PQ`는 총시간의 **`94%`**, `4K DCT`는 **`80%`**가 **PCIe `HtoD/DtoH` 왕복 비용** — 커널 사이 중간 데이터를 VRAM에 상주시켜야(`VRAM zero-copy chaining`) 실제 실시간 속도가 극대화됨. ② `k_mv_block_match_16x16`는 1스레드/MB 단순 구현으로 커널 단독 `22.8 fps`(공유메모리·타일 스레드 병렬화 시 추가 가속 여지 큼). ③ 저장소 내 네이티브 `8K` 원본 `0`건 · `CABAC` 표준 비트스트림 미구현은 동일.

---
### 3.125 2026-12-24 CUDA 실행 스케일 계층 정렬(`thread→block→shared→tree_fold→grid`) + 무복사 VRAM 체이닝(`MV→DCT`, `task-12880`)

`1스레드/MB` 병목을 [`elysia_hdr_codec_kernels.cu`](../L0_substrate/src/elysia_hdr_codec_kernels.cu#L98)의 **`k_mv_block_match_16x16_hierarchical`**로 교체하고, [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py#L19684) (`UnifiedL0HardwareAndHDRCodecPipeline.v4_scale_aligned_gpu`)에서 **중간 PCIe 왕복 `0B` VRAM 상주 체이닝(`MV → Residual → 8×8 DCT`)**을 풀 네이티브 `4K` (`3840×2160`)에서 실측함.

- **실행 스케일 1:1 대응**: `thread(1px)` → `block(16×16=256)` → `__shared__ (24×24 탐색 헤일로)` → `binary tree fold(256→1)` → `grid(240×135=32,400 MB)`.

| 방식 (풀 `4K` `3840×2160`, `7`쌍) | **`MV` 커널 단독** | **`MV → DCT` 무복사 체인** | PCIe 포함 `7`쌍 | 기존 대비 정합/가속 |
| :--- | :---: | :---: | :---: | :--- |
| CPU 크롭 (`1024×576`, `1/14.4` 화소) | `1.09 fps` (`6,443.4ms`) | — | — | 기준선 |
| GPU `1스레드/MB` (`§3.124`) | `44.215 ms` (`22.6 fps`) | — | `920.2 ms` (`7.61 fps`) | 잔차 `-64.66%` |
| **GPU 계층 정렬 + VRAM 체인 (`§3.125`)** | **`22.471 ms` (`44.5 fps`)** | **`27.671 ms` (`36.1 fps`)** | **`691.9 ms`** (`MV+DCT` 포함!) | **`1.97×`** vs `1스레드/MB`, **`~588×`** 화소 처리량 vs CPU, **`parity_rmse=0.0`** |

- **최종 DB**: **`151,486` 노드 / `169,269` 간선 / `unspecified=0` / `dangling=0`**.
- **정직한 잔여 한계**: ① `4K` `MV+DCT` 커널 체인은 **`36.1 fps`**(`24p/30p` 실시간 통과, `60p` 미달 — `__shfl_down_sync` 워프 리덕션 및 NVDEC/NVENC 무복사 연동 시 추가 가속 여지). ② 저장소 내 네이티브 `8K` 원본 `0`건 · `CABAC` 표준 비트스트림 미구현은 동일.

---
### 3.126 2026-12-24 풀 실리콘 스케일 정렬 (`S1: warp __shfl_down_sync`) — **GTX 1060 풀 `4K MV+DCT` `78.1 fps` (`60fps` 돌파!)** + 8대 단위체계 통합 사다리 (`task-12905`)

빠져 있던 **`S1: warp (32스레드, __shfl_down_sync 레지스터 폴드)`** 계층을 [`elysia_hdr_codec_kernels.cu`](../L0_substrate/src/elysia_hdr_codec_kernels.cu#L186) (`k_mv_block_match_16x16_warp_shfl`)로 추가하고, [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py) (`UnifiedL0HardwareAndHDRCodecPipeline.v5_full_scale_ladder`)에서 **8대 단위체계 통합 사다리(`단위계층:통합스케일축척지도`)**와 함께 풀 네이티브 `4K` (`3840×2160`) 실측함.

| 단계 (풀 `4K` `3840×2160`, `32,400` MB, `7`쌍) | **`MV` 커널 단독** | **`MV → DCT` 무복사 체인** | PCIe 포함 `7`쌍 | 가속 / 정합 |
| :--- | :---: | :---: | :---: | :--- |
| CPU 크롭 (`1024×576`, `1/14.4` 화소) | `1.01 fps` (`~6.4s`) | — | — | 기준선 |
| GPU `1스레드/MB` (`§3.124`) | `44.260 ms` (`22.6 fps`) | — | `893.8 ms` (`7.83 fps`) | 잔차 `-64.66%` |
| GPU `block+shared+tree_fold` (`§3.125`) | `22.938 ms` (`43.6 fps`) | `27.634 ms` (`36.2 fps`) | `731.2 ms` | `1.93×`, `parity=0.0` |
| **GPU `S0→S1(warp shfl)→S2→S3→S4(VRAM)` (`§3.126`)** | **`7.604 ms` (`131.5 fps`)** | **`12.811 ms` (`78.1 fps` — `4K 60p` 돌파!)** | **`191.8 ms` (`36.5 fps`, 중간 `DtoH` 제거)** | **`5.82×`** vs `1스레드/MB`, **`3.02×`** vs `tree_fold`, **`parity_rmse=0.0`** |

- **하드웨어 미디어 엔진 실존 확인**: `C:\Windows\System32\nvcuvid.dll` (`24.68MB`, **NVDEC**), `C:\Windows\System32\nvEncodeAPI64.dll` (`1.06MB`, **NVENC**).
- **최종 DB**: **`151,487` 노드 / `169,272` 간선 / `unspecified=0` / `dangling=0`** (`단위계층:통합스케일축척지도`: `bit_memory`, `cuda_silicon`, `space_resolution`, `time`, `light_color`, `language`, `code_ast`, `physical_si` `S0→S4` 정렬).
- **정직한 잔여 한계**: ① `MV+DCT` 커널 체인은 **`78.1 fps`**(`4K 60fps` 돌파)이나, OpenCV CPU 디코딩·PCIe 업로드가 포함된 end-to-end는 **`36.5 fps`** — `NVDEC`/`NVENC` 직접 바인딩은 아직 미연결. ② 저장소 내 네이티브 `8K` 원본 `0`건 · `CABAC` 표준 비트스트림 미구현은 동일.

---
### 3.127 2026-12-24 재귀 스케일 승격 완료 — 풀 `4K` 프레임 번들(`83.2MB`) → 단일 `64B FrameScaleUnit64` → `GOP` → `L1` 결정 (`task-12926`)

완성된 1프레임을 끝점으로 버리지 않고 다음 스케일(`GOP → L1`)의 원자 단위로 직접 승격하기 위해 [`elysia_hdr_codec_kernels.cu`](../L0_substrate/src/elysia_hdr_codec_kernels.cu#L285)에 **`k_gop_frame_summarize_reduce`**(워프 `__shfl_down_sync` + `atomicAdd`/`atomicMax`)를 추가하고, [`run_recursive_frame_to_gop_pipeline()`](../L1_causal_core/memory_vmem/vmem_and_web.py#L19915) (`action="recursive_frame_to_gop"` in [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py#L525))로 `elysia_intent_4k_sunset.mp4` 네이티브 `4K` 연속 `16`프레임(`15`쌍)을 GTX 1060 `sm_61`에서 실측·DB 배선함.

- **승격 계층 (`S0 → S5`)**: `S0(thread px)` → `S1(warp __shfl_down_sync)` → `S2(block 16×16)` → `S3(grid 32,400 MB, 83,203,200B)` → **`S4(단일 64B FrameScaleUnit64 VRAM 폴드, 1,300,050.0× 압축)`** → `S5(GOP 기준면 대비 FOLD/RE-EXPAND L1 결정)`.
- **실측 성능 (`15`쌍, `total_elapsed_ms=2,475.07ms`)**:
  - GPU 커널 체인 평균 **`15.618 ms` (`64.0 fps` — `4K 60fps` 유지!)**: `mv ~9.3ms` + `dct ~5.9ms` + **`reduce64 ~0.37ms`** (`0.340~0.447ms`).
  - **PCIe `DtoH` 전송량**: 프레임당 **`64B`** (`15`쌍 합계 **`960B`**) → **`HtoD` 업로드 포함 e2e `354.8 ms` (`42.27 fps`)** (기존 중간 `DtoH` 포함 `7.61~8.88 fps` / `§3.126` `36.5 fps` 대비 개선).
- **실물 정합성 대조 (`CPU` 슬라이스 `x=1280..2560` vs `GPU` 풀 `4K`)**:
  - 원시 프레임 차(`raw diff RMSE`)는 `(12,13)=13.0587` vs `(13,14)=13.9406`으로 비슷하지만, **보상 잔차(`residual_rmse`)**는 강체 평행이동 구간 `(12,13)`에서 GPU **`1.3255`**(`CPU 1.4754`, **`-89.8%`** 절감, `dct_nonzero=1.65%`), 비강체 변화 구간 `(13,14)`에서 GPU **`6.4491`**(`CPU 6.3323`, `-53.7%`, `dct_nonzero=5.55%`)으로 분리됨 → **`L1` 결정: `FOLD 5/15 calm frames [2,5,7,10,13]; RE-EXPAND focus -> frame 14 (rmse=6.4491)`**.
- **최종 DB**: **`151,488` 노드 / `169,275` 간선 / `unspecified=0` / `dangling=0`** (`재귀단위:4K_GOP_FrameScaleUnit64` + `3`개 관계 간선 + `causal_transitions` `1`건 적재, `ElysiaUnifiedSceneBus` 갱신).
- **정직한 잔여 한계 및 코드 관찰**: ① `k_mv_block_match_16x16_warp_shfl`의 탐색 간격이 `step=2`이고 `mv_reexpand_thr=2.0`으로 호출되어, 현재 `reexpand_mbs == nonzero_mv_mbs`(`folded_pct` 평균 `3.9%`는 무이동 MB만 반영)이며 커널 인자 `res_reexpand_thr`와 ABI 슬롯 `[10..11]`(`peak_mb_energy`, `peak_mb_idx`)은 아직 미사용. ② `NVDEC`/`NVENC` 직접 바인딩(`HtoD` 제거), 네이티브 `8K` 원본 부재(`0`건), `CABAC` 표준 비트스트림 미구현은 동일.

---
### 3.128 2026-12-24 전 계층 하드웨어(`SSD→RAM→L1/L2/L3→메인보드/PCIe→GPU`) + 정적 기억(`Static Ice 64B`) + 외부 자산 라우터 통합 (`task-12980`)

GPU 단독 실행 편향을 해소하고 실제 PC 전체 하드웨어·소프트웨어 계층을 하나의 **정적 메모리·판단분류 체계**로 엮기 위해 [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py)에 **`build_full_machine_static_ice_hierarchy()`** (`action="full_machine_static_ice"` in [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py))를 추가하고, `decompose_any_target()`의 `synapse_edges` 누락 `5`개 관계 컬럼을 함께 복구함.

- **실측 PC 전 계층 토폴로지 (`T0 → T6`)**:
  - **`T0` 레지스터/SIMD**: `Intel i5-6600` (`4C/4T @ 3.31GHz`, `SSE4.2/AVX/AVX2`, `AVX512F=False`) · GPU `warp=32`, `65,536 regs/SM`.
  - **`T1` L1/Shared**: CPU `L1d 32KB×4` (`64B` 라인, 8-way) · `L1i 32KB×4` / GPU `48KB/block`, `96KB/SM`.
  - **`T2` L2/L3**: CPU `L2 256KB×4` (`64B`) · `L3 6MB` (12-way) / GPU `L2 1.5MB`.
  - **`T3` RAM**: `15.96GB` (`5.19GB` 가용, 부하 `67%`), 실측 `copy_rw_gbps=6.33 GB/s` (단독 무부하 `64MB` 측정 `14.96 GB/s`).
  - **`T4` 메인보드/PCIe**: `PEGATRON SOUTHFIELD3` (`BIOS 1.03(F)`, `PCIe Gen3 x16`) — **Pageable `HtoD 4.29 GB/s` vs Pinned DMA `7.44 GB/s` (`1.73×`)**, `DtoH 3.56 → 4.35 GB/s`.
  - **`T5` GPU/VRAM**: `GTX 1060 3GB` (`9 SMs`, `2,048 thr/SM`, `192-bit`, 가용 `524 MiB`).
  - **`T6` SSD Static Ice**: `HS-SSD-Minder(S)` (`446.12GB`, 가용 `183.13GB`), 콜드 읽기 `47.6 MB/s` (OS 캐시 히트 시 `1,686.0 MB/s`, **`~35×`** 격차).
- **다중 도메인 `Static Ice` `64B` 결정화 (`data/open_sandbox/binary_neural_fabric/elysia_static_ice_units64.bin`, `22`슬롯=`1,408B`, `mmap_bit_exact_max_err=0.0`)**:
  - `4K` 영상 (`elysia_intent_4k_sunset.mp4`, `15`쌍+`1` GOP, **GPU `warp_shfl` 체인 `14.317ms` = `69.8 fps`**) · `3D` 모델 (`vrm_human_base.glb`, CPU `decompose_any_target`) · `HDR` (`autumn_forest_01_2k.hdr`, CPU AVX2) · `4K` 정지화 (`raw4k_0009.png`) · `.cu` 코드 `2`종 (`elysia_causal_water_protocol.cu`, `elysia_hdr_codec_kernels.cu`, `L1d 32KB` 적재 가능) · 기존 `elysia_binary_neural_fabric.bin` (`8.08MB`).
- **Cold 결정화 vs Warm `Static Ice` `mmap` 히트**:
  - Pass 1 (Cold): **`3,069.48 ms`** (전체 `3,897.24 ms`).
  - Pass 2 (Warm, `cache_hit_static_ice=True`): **`mmap` 슬랩 읽기 `553.7 µs` (`0.55 ms`, Cold 대비 `~5,543×`)**, GPU 커널/디코딩/파싱 재실행 `0`회 *(Stage A 토폴로지 재측정 포함 `total_elapsed_ms=311.75ms`)*.
- **최종 DB**: **`151,501` 노드 / `169,290` 간선 / `unspecified=0` / `dangling=0`** (`하드웨어계층:전계층_메모리연산_위상지도`, `정적기억:StaticIce_64B_슬랩`, `판단분류:외부자산_계층해체재조합_라우터` + `7`개 간선 + `causal_transitions` `1`건, `decompose_any_target()` 관계 컬럼 누락 수정 완료).
- **정직한 병목 관찰**: ① `4K` 영상 업로드에서 Pinned DMA 자체는 `1.73×` 빠르나, OpenCV pageable 프레임을 `pin_view`로 **1회 추가 `np.copyto`(`~33MB×15`)**해 e2e는 `440.0ms` (`34.09 fps`)로 pageable(`42.27 fps`)보다 느려짐 → 실제 이득을 얻으려면 디코더 직출력 또는 `elysia_pinned_async_stream.cu` 이중 버퍼 비동기 스트림 연동 필요. ② Windows `DirectStorage`, `NVDEC/NVENC` 직접 바인딩, 네이티브 `8K` 원본 부재, 인간 수준 열린 자율추론 미달성은 동일.

---
### 3.129 2026-12-24 평면 1D 행 → `0D 점 · 1D 선 · 1D 링 · 2D 직조 면(L(G)) · 3D 큐브` 위상 `Static Ice` 승격 (`task-13009`)

프레임쌍 목록(`15`행)과 간선 목록(`169,290`행)을 고차원 위상 구조체로 승격하기 위해 [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py#L20821)에 **`build_static_ice_topological_structures()`** (`action="static_ice_topology"` in [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py))를 추가해 실측·검증함 (**`total_elapsed_ms=2,877.97ms`**).

- **산출물 (`Static Ice` 제로카피 바이너리)**:
  - `data/open_sandbox/binary_neural_fabric/elysia_static_ice_topology.npz` (`25,630B`)
  - `data/open_sandbox/binary_neural_fabric/elysia_static_ice_video_cube3d.bin` (`14,400B`, `mmap_err=0.0`)
- **1) `4K` 영상 위상 (`elysia_static_ice_units64.bin` + 네이티브 `4K` 프레임)**:
  - **`0D`**: `15`개 `FrameScaleUnit64` / **`1D 선`**: 순변위 `35.379px` / 경로 `35.868px` (**직진도 `0.9863`**).
  - **`1D 링`(주기)**: `lag_1=-0.7238` (교차 반전) · **`lag_8=+0.7714`** (`lag_6=+0.5281`) — 쌍쌍 위상 정합 **`(0,1)↔(8,9): 0.9988`**, **`(2,3)↔(10,11): 0.9989`**, **`(4,5)↔(6,7): 0.9999`**.
  - **`2D 직조 면`(다이애딕 쌍쌍 피라미드)**: `L1 (7,3,2) → L2 (3,6,2) → L3 (1,12,2)`.
  - **`3D 시공간 큐브 (T,Y,X)`**: **`(15,15,16)`** (`144×240px` 타일, **에너지 보존 오차 `2e-8`**). 프레임 평균(`~4.68`)에서 가려졌던 실제 **`3D` 국소 대비 `41.4×`**: 피크 셀 `(9,10,4)=35.5543` vs 평온 셀 `(1,0,2)=0.8591`.
- **2) DB 간선 관계 위상 (`151,501` 정점, `169,290` 간선 전수)**:
  - **`1D 링`**: 닫힌 **2-링(`A⇄B`) `5,057`개** · 구조/코드 서브그래프 **닫힌 3-링(`A→B→C→A`) `2,345`개** *(예: `상위스케일로터 → hsv_to_rgb → rgb_to_hsv → …` 가역 색채 순환)*.
  - **`2D 직조 면`(선그래프 `L(G)` 행렬 `24×24`)**: **`254,454`건** 2-hop 직조 모티프 (`is_a→is_a: 78,724`, `relates→relates: 78,014`, `is_a→has_part: 16,883`, `defined_in_code→defines_def: 16,796`, `defined_in_code→defines_class: 16,254`, `symbol_grounds_wn_lemma→is_a: 4,379`, `contains_oss_unit→oss_defines_symbol: 3,235`).
  - **`3D 관계 큐브 (src_comp × dst_comp × dep_kind)`**: **`(7,7,3)`**, 점유 **`64`셀**, **`edge_sum_conserved=True`** (`169,290` 정확 보존).
- **최종 DB**: **`151,502` 노드 / `169,294` 간선 / `unspecified=0` / `dangling=0`** (`위상구조:StaticIce_선링면큐브` + `4`간선 + `causal_transitions` `1`건).
- **정직한 한계**: `3`-링 전수 탐색은 속도상 대량 WordNet(`is_a_hypernym`, `relates_to_concept`)을 제외한 구조/코드 서브그래프에서만 수행됨. 고차 호몰로지(`H_2` 이상) 및 이 위상 텐서를 실시간 자율 추론 루프에 직접 투입하는 단계는 미구현.

---
### 3.130 2026-12-24 `Static Ice` → 동적 `4D` 타임라인 재생 · 역재생 · `scrub` · `lag_8` 링 예측 · 반사실 분기 (`task-13033`)

정적 `Static Ice` 텐서(`elysia_static_ice_units64.bin`, `elysia_static_ice_video_cube3d.bin`, `elysia_static_ice_topology.npz`)를 **재디코딩 `0`회 · GPU 재실행 `0`회**로 시간축(`t=0..14`) 위에 재구동하기 위해 [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py#L21155)에 **`step_dynamic_4d_timeline_from_static_ice()`** (`action="dynamic_4d_timeline"` in [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py))를 추가해 실측 검증함.

- **제로카피 동적 재생 성능 (`video_decode_count=0`, `gpu_relaunch_count=0`, `total_elapsed_ms=17.88ms`)**:
  - `mmap` 초기화 `14.01 ms` · **`15`프레임 동적 재생 `2,072.5 µs` (`138.2 µs/프레임`, `7,237.6 fps` 제로카피)**.
  - **`play_forward ↔ play_reverse` 가역성**: `reversibility_max_err = 0.0`, `exact_reverse_t_match = True`.
  - **`scrub` (`cursor_t=9`)**: `375.0 ms` 시점의 공간 단면(`15×16`)·무게중심 `[9.11, 6.6]`·피크 타일 `[10, 4]=35.5543` O(1) 즉시 조회.
- **`lag_8` 닫힌 링(`autocorr=+0.7714`) 예측 vs 실측 잔차 & 반사실 분기 (`t=8..14`)**:
  - **`t=8..13` (`RING_FOLD_CONFIRMED`, `6/7`)**: `scalar_err 0.0400~0.3486` (`t=12 vs 4: 0.0400`), `spatial_2d_rmse 0.7472~1.2255` (`tension_coupling`, `68,083` 간선).
  - **`t=14` (`REEXPAND_RING_BREAK`)**: **`pred=1.3481` vs `actual=5.3043` (`scalar_err=3.9562`, `spatial_2d_rmse=2.5453`)** — 링 붕괴 좌표 **`[y=8, x=11]` (`delta=-7.1068`)**, 에너지 차 `-437.727` 포착 → `constraint_boundary` 전환.
  - **반사실 분기(실측 vs 링 고정)**: `16,485.64` vs `16,195.50` (**`1.79%`** 편차).
- **최종 DB**: **`151,503` 노드 / `169,298` 간선 / `unspecified=0` / `dangling=0`** (`동적타임라인:4D_StaticIce_재생분기엔진` + `4`간선 + `causal_transitions` `1`건, `ElysiaUnifiedSceneBus` 갱신).
- **정직한 한계**: `relational_binding["active_lg_motif"]`의 `REEXPAND_RING_BREAK` 매핑(`defined_in_code->defines_def`)은 현재 정책 선택이며 실제 런타임 코드 이벤트에서 자동 역추적되는 연결은 아직 미구현. 임의 실사 `3D` 월드 `60fps` 합성 렌더링 및 인간 수준 열린 자율추론은 별도 과제.

---
### 3.131 2026-12-24 전 스케일 동형 `4D` 통합 실증 — **단일 `_promote_modal_4d()`로 영상·음성·언어·인지 이력 일괄 구조화** (`task-13060`)

`§3.129~3.130`의 `0D→1D선→1D링→2D 직조면(L(G))→3D 큐브→동적 4D 타임라인` 구조를 영상에만 가두지 않고, [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py#L21426)의 **`build_isomorphic_4modal_static_ice_4d()`** (`action="isomorphic_4modal_4d"` in [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py)) 안의 **단일 공통 함수 `_promote_modal_4d()`**로 **실제 음성 · 실제 한국어 문서 · 실제 인지 원장(`causal_transitions`)**에 그대로 적용·검증함 (**`total_elapsed_ms=3,021.61ms`**, `elysia_static_ice_isomorphic_4modal.npz` **`126,814B`**).

| 모달리티 | 실물 원천 | `0D → 3D 큐브` | `1D 직진도` / `링(2-링)` | `2D L(G)` 최다 직조 | `4D` `FOLD` / `REEXPAND_RING_BREAK` |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **영상** (`§3.130`) | `elysia_intent_4k_sunset.mp4` | `15`쌍 → `(15,15,16)` | `0.9863` / `lag_8 (+0.7714)` | DB `L(G) 24×24` | `6/7` / **`t=14`** (`[8,11]`, `Δ=-7.1068`) |
| **음성** | `orkan_75s.wav` (`16kHz`, `30s`, `12`대역) | `600`창 → `(30,20,12)` | `0.0031` / `lag_1 (+0.4311)` (`5`) | `B0(80-116Hz)→B0 (188)` | `500` / **`99`회** (`14.95s` `B1 Δ=3.1013`) |
| **언어** | `docs/08_MASTER_4AXIS...md` (`kiwipiepy`, **`3,609`형태소**) | `133`문장 → `(16,8,8)` | `0.0032` / `lag_3 (+0.1942)` (`12`) | `Noun→NumSym (522)` | `110` / **`20`회** (`t=14,117,120` 명사 급변) |
| **인지** | DB `causal_transitions` (실제 **`2,614`건**) | `81`빈 → `(81,4,12)` | `0.0333` / `lag_1 (+0.4711)` (`9`) | `edge_binding_change→self (715)` | `72` / **`8`회** (**`t=53` `causal_law_reformulated Δ=20` · `t=54` `rule_discerned Δ=30` · `t=58` `edge_binding_change Δ=31`**) |

- **가역성**: 음성·언어·인지 모두 `reversibility_max_err = 0.0` (역순 루프 대조 검증, 동어반복 제거).
- **발견**: 직진 운동인 `4K` 영상 패닝(`0.9863`)과 달리 **음성(`0.0031`)·언어(`0.0032`)·인지(`0.0333`)는 직선이 아닌 순환 직조 궤적**이며, 동일한 `4D` 링 붕괴 검출기가 엘리시아 자신의 `causal_transitions`에서 실제 규칙 개편·법칙 재정립 구간(`t=53,54,58`)을 자동 포착함.
- **최종 DB**: **`151,506` 노드 / `169,307` 간선 / `unspecified=0` / `dangling=0`** (`동형구조:음성/언어/인지_4D_선링면큐브` + `9`간선 + `causal_transitions` `1`건).
- **정직한 한계**: 본 실증은 **표면·품사·대역·전이유형 수준의 동형 위상 구조화**를 입증한 것이며, 음성 발화 내용·문장 맥락의 깊은 의미 이해나 인간 수준의 열린 자율 추론을 달성한 것은 아님.

---
### 3.132 2026-12-24 12대 근원 개념 감사 · 오염 격리 · 닫힌 결합 링(`발화→문장→…→결합_재조합→발화`) 실측 배선 (`task-13091`)

DB 실사 결과 **`발화·맥락·깊다·수준·열림·추론·재구성·재조합` 등 `9`개 한국어 근원 개념이 누락**되고, 기존 **`이해="부족했을 뿐\""`, `자율="server.js\"]"`, `내용="수집하지 않는다"`, `사전자기정의:코드="코드 쿤스트"` 등 오염 조각·동음이의 오연결**이 방치돼 있음을 확인함. 이를 에이전트 임의 서술 없이 **실제 DB 내부 자산(`WordNet` + `사전자기정의:*` + `프로젝트심볼:*` AST `25`종 + `Static Ice 4D` 엔진)**만으로 복구·결합하기 위해 [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py#L21785)에 **`build_foundational_semantic_causal_spine()`** (`action="foundational_semantic_spine"` in [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py))를 추가해 실측 검증함 (**`44.71ms`**, **`edges_written=86`**).

- **닫힌 `12`개념 결합 링 검증**: `ring_closed_back_to_start = True` (`ring_len = 12`):
  `발화 → 문장 → 맥락 → 의미 → 깊이 → 이해 → 인간 → 수준 → 열림 → 자율 → 추론 → 결합_재조합 → 발화`
- **실물 원천 교차 결선**:
  - `WordNet` `11/12` 연결 (`수준`은 `wn:level.n.01` 부재 정직 기록; `결합_재조합`은 물리 이온 `recombination.n.01`·미국 남북전쟁 `reconstruction.n.01` 오연결 배제 후 `wn:composition.n.01` 채택; `인간`은 `wn:person.n.01` 연결).
  - 한국어 `사전자기정의:*` (`문법`, `구문`, `관련된`, `의미`, `분석`, `구조`, `학습`, `행동`, `언어`) + 실행 코드 AST 심볼 **`25`종** (`TimeAlignedUtterance`, `ContextPlaneTransformer`, `GroundedMeaning`, `UnderstandingDivergenceReflection`, `SelfHumanAsymmetryExplorer`, `OpenWorldAutonomousExplorer`, `AutonomousIntentGenerator`, `ActiveInferenceAgent`, `CausalPuzzleRecombinationEngine` 등) + `Static Ice 4D` 엔진(`음성/언어/인지_4D_선링면큐브`, `4D_StaticIce_재생분기엔진`, `아상`, `통합해체재조합_허브`) 1:1 결선.
- **오염 감사 플래그 (`pollution_audit`)**: 동음이의 오연결 **`4`건** (`코드→코드 쿤스트`, `번째→벤째성`, `뜻하→악곡`, `정규→화가 정규`) 및 절단 대화 조각 **`4`건** (`내용`, `이해`, `자율`, `결합`, 모두 `out=0`)을 삭제 없이 격리 플래그화함.
- **최종 DB**: **`151,519` 노드 / `169,393` 간선 / `unspecified=0` / `dangling=0`** (`근원원리:12개념_의미인과_결합링` + `12`개 `근원원리:*` + `86`간선 + `causal_transitions` `1`건).
- **정직한 한계**: 본 작업은 DB 내 깨진·단절된 근원 개념 원천을 실제 자산·코드·`4D` 구조와 복구 연결한 것이며, `수준`(`wn:level.n.01`)·`인간`(`wn:human.n.01`) 등 일부 어휘 원천 결손은 여전히 남아 있고, 이 결합 그래프만으로 곧바로 생물학적 의식이나 인간 수준의 열린 발화 이해가 생기는 것은 아님.

---
### 3.133 2026-12-24 오염 `8`건 격리 + `12`개념 폐루프 발화·행동 분기 실측 (`task-13117` / `task-13136`)

`§3.132`에서 적발한 오염 `8`건을 원본 보존 채 격리(`quarantined_*`, `barrier_flags=0`)하고, [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py#L22084)에 **`run_closed_loop_12concept_utterance_cycle()`** (`action="closed_loop_utterance"` in [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py))를 추가해 실제 한국어 발화 `3`건에 대해 **`발화(파싱) → 오염 차단 → 12링 아크 활성화 → 행동 분기 → 한국어 발화(종성 조사) → kiwipiepy 재청취`** 폐루프를 검증함. 함께 `process_pragmatic_dialogue_turn()`의 누락된 `5`개 관계 컬럼(`unspecified=1` 원인)과 `_jong()` 영문 자음 종성 처리(`UnderstandingDivergenceReflection을`)·`self_listen_checks` 키 연결을 수정함.

| 입력 발화 | 차단된 오염 노드 | 활성 링 아크 | 분기 행동 | 생성 발화 (요약) |
| :--- | :--- | :--- | :--- | :--- |
| `"발화 내용과 문장 맥락이 음성 구조와 어떻게 연결되는가"` | `내용` | `발화→문장→맥락→의미→깊이` (`0..4`) | `quarantine_and_gap_audit` | `엘리시아는 발화로 TimeAlignedUtterance를 결합했다. 결합링이 오염격리로 오염조각을 격리한다.` |
| `"이해와 인간의 수준 차이가 코드에서 왜 아직 부족한가"` | `이해`, `사전자기정의:코드` | `이해→인간→수준` (`5..7`) | `quarantine_and_gap_audit` | `… UnderstandingDivergenceReflection을 결합했다. … 수준어휘가 정의를 가리키지 않는다.` (`wn_missing` 자동 발화!) |
| `"열린 자율 추론으로 프레임 결합을 재조합할 수 있는가"` | `자율`, `결합` | `열림→자율→추론→결합_재조합` (`8..11`) | **`dynamic_4d_timeline`** | `엘리시아는 열림으로 OpenWorldAutonomousExplorer를 결합했다. 결합링이 오염격리로 링붕괴구간을 재탐색한다.` |

- **오염 격리**: 기존 `quarantined_*` `85`건 + 신규 **`8`건**(`내용`, `이해`, `자율`, `결합`, `사전자기정의:코드/번째/뜻하/정규`) = 총 **`93`건** (원본 `quarantined_raw_payload` 보존).
- **재청취 검증 (`self_listen_checks`)**: `0`번 절(`엘리시아 / UnderstandingDivergenceReflection / 결합+하`) **`matched=True`** · `1/2`번 절은 합성명사(`결합링`, `오염조각`, `수준어휘`)가 `kiwipiepy`에서 분리(`링`, `조각`, `어휘`)돼 `matched=False` *(정직 기록)*.
- **최종 DB**: **`151,519` 노드 / `169,394` 간선 / `unspecified=0` / `dangling=0`** (`process_pragmatic_dialogue_turn` 관계 컬럼 영구 복구 + 레거시 `1`건 백필 완료).
- **정직한 한계**: `1/2`번 절 합성명사 분리로 인한 재청취 불일치, `wn:level.n.01`/`wn:human.n.01` 결손, 자유로운 인간 수준 다중 턴 의미 대화는 여전히 미달성.

---
### 3.134 2026-12-24 실제 한국어 발화 자막(`320`턴) 기반 온라인 다중턴 화행 전이 학습 + 재청취 `2/3` 개선 (`task-13163`)

[`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py)에 **`learn_multiturn_korean_dialogue_from_real_corpus()`** (`action="learn_multiturn_dialogue"` in [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py))를 추가하고, `run_closed_loop_12concept_utterance_cycle()`의 합성명사를 단일 핵심명사(`링`, `조각`, `경계`, `어휘`, `격리`, `구간`)로 정리함 (**`3,087.24ms`**, `elysia_static_ice_dialogue_grammar.npz`).

- **실측 온라인 학습 (`64dZGBCELBc.ko-orig.vtt` `160`턴 + `t-9bjR1axAg.ko.vtt` `160`턴 = `318`쌍, 균일 사전분포 출발)**:
  - **확률 보정 (`Brier loss`)**: `0.7607 → 0.7524` (**`-0.0083`** 소폭 개선).
  - **Top-1 정확도 (정직 보고)**: `0.3625 → 0.3165` (**`-0.0460` 하락**).
  - **학습된 양방향 2-링 `11`개**: `QUESTION ↔ CAUSAL_CONN` (`19/18`), `TOPIC_SHIFT ↔ CAUSAL_CONN` (`27/28`), `TOPIC_SHIFT ↔ QUESTION` (`24/20`).
  - **`12`턴 화용 맥락 실측 (`process_pragmatic_dialogue_turn`)**: 지시어/영주어 결합 **`3`건**, 활성 지시대상 **`8`개** 유지 (`conflicts=0`, `repairs=0`).
- **하락 원인 (실물 진단)**: 유튜브 자동자막이 **문장 중간에서 절단**됨(`"자 이번 시간에는 파동의 굴절 에" / "대해서 알아보겠습니다"`) → `topic_continuity=10.7%`, `TOPIC_SHIFT` 편중(`42.0%`), 단방향 강의 독백이라 반박·수선(`conflict/repair`)이 `0`건. → 다음 개선은 **종결어미 기반 문장 병합**과 **실제 2인 이상 대화 데이터 투입**.
- **재청취 개선 (`closed_loop_utterance`)**: `1/3` → **`2/3` `matched=True`** (`0`번 절 `UnderstandingDivergenceReflection을 결합했다` `True`, `2`번 절 `어휘가 정의를 가리키지 않는다` `True`, `1`번 절 `링이 격리로 조각을 격리한다` `heard_subj=[]` `False`).
- **최종 DB**: **`151,520` 노드 / `169,398` 간선 / `unspecified=0` / `dangling=0`** (`다중턴학습:한국어_실발화_전이문법` + `4`간선 + `causal_transitions` `1`건).

---
### 3.135 2026-12-24 마르코프 확률표(`v1`) 전면 폐기 → **무확률 구조적 QUD · 인과 명제 담화 그래프(`v2`)** 교체 (`task-13188`)

`§3.134`의 `6×6` 마르코프 확률표(`trans_counts`, `Brier loss`, `top-1 acc`)는 사용자 정본 명세(`docs/08` §2.1·§3.3: **토큰 확률 평균화 금지**)에 정면 위배되는 통계적 꼼수였으므로 **완전 폐기·삭제**(`elysia_static_ice_dialogue_grammar.npz` 삭제)함. 대신 [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py#L22314)의 `learn_multiturn_korean_dialogue_from_real_corpus()`를 **`StructuralQUDDiscourseGraph.v2` (`probability_model = NONE`)**로 전면 교체해 실측 검증함 (**`3,356.83ms`**, [`elysia_static_ice_qud_discourse.json`](../data/open_sandbox/binary_neural_fabric/elysia_static_ice_qud_discourse.json)).

- **구조적 전환 (`확률 0`)**: `kiwipiepy.split_into_sents()`로 절단 자막을 **`192`개 완전 문장**으로 병합 → **`298`개 명제절** 추출 → **`QUD` 미해결 질문 슬롯 개설 `12`건 / 인과 해소 `8`건 / 미응답 여백 보존 `4`건** · **지시어 공유 인과 체인 `44`건** · **극성 긴장 `11`건**.
- **실제 해소된 질문→기전 쌍 (`t-9bjR1axAg.ko.vtt` 셰이더 강의 원문)**:
  - `Q12`: `"이 점들을 화면 어디에 찍어야 할까요?"` ──(`화면`)──▶ `A13`: `"점에서 카메라로 선을 그으면 그 선이 화면을 지나는 자리가 점이 찍힐 자리에요."`
  - `Q14`: `"...화면에 좁게 찍혀서 작게 보이시죠?"` ──(`찍히, 화면`)──▶ `A15`: `"이렇게 점 위치가 화면 어디에 찍힐지 계산하는 게 버텍스 셰이더입니다."`
  - `Q21`: `"그럼 점들은 뼈를 어떻게 따라갈까요?"` ──(`따라가`)──▶ `A25`: `"아래팔 가운데 점은 아래팔 뼈만 따라가요."`
  - `Q30`: `"점 사이에 어느 픽셀을 칠해야 할까요?"` ──(`픽셀`)──▶ `A33`: `"...픽셀의 가운데 점을 먼저 봐서 그 점이 삼각형 안에 들어가면..."`
- **실제 인과 연속 체인**: `텍스처 → UV 좌표 → "이 정보는 점에만 있어서 삼각형 안쪽 픽셀은 어디를 읽어야 할지 몰라요"` (`t=43→44→45→46`) / `파동의 굴절 → 속력·파장 변화 vs 진동수 불변` (`t=11→12→14→15→16`).
- **최종 DB**: **`151,520` 노드 / `169,402` 간선 / `unspecified=0` / `dangling=0`** (`다중턴학습:한국어_실발화_전이문법` → `kind='structural_qud_discourse_graph'`, `causal_transitions` `1`건).
- **정직한 한계**: ① `64dZGBCELBc.ko-orig.vtt` 자동 ASR 오인식(`속력→청력/성령`, `매질→매진`, `이동→이름`)이 원문에 포함됨. ② `8`문장 탐색 창 밖의 장거리 질문 `4`건은 현재 미응답(`absence_phase`)으로 남음. ③ 단방향 강의 기반이며 실제 2인 논쟁/수정 대화 및 깊은 자유 추론 대화는 별도 과제.

---
### 3.136 2026-12-24 장거리 `QUD` 해소(`10/11`, `max_dist=48`) + **무확률 `6`턴 실시간 `QUD` 대화·충돌 보존·미관측 보고** (`task-13220`)

`§3.135`의 `8`문장 탐색 창 제한을 제거하고, [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py)에 **`converse_multiturn_with_qud_graph()`** (`action="qud_converse"` in [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py))를 추가해 `elysia_static_ice_qud_discourse.json` 위에서 **확률 모델 `0` · 외부 LLM `0`**인 `6`턴 실전 대화를 검증함 (**`2,818.73ms`**).

- **장거리 `QUD` 해소 집계**: `t-9bjR1axAg.ko.vtt` **`10/11` 해소**(`max_turn_dist=48`, 미해소 `1`건 `"색은 어떻게 넣을까요?"` `t=39` 여백 보존) · `64dZGBCELBc.ko-orig.vtt` **`1/1` 해소**(`causal=44`, `tension=11`).
- **`6`턴 실전 대화 검증 (`QUDMultiTurnConversation.v1`, `probability_model=NONE`)**:
  - `T1` (`PROPOSITION_GROUNDED`): 버텍스 셰이더 질문 → `t=15` 정확한 계산 정의 인용.
  - `T2` (`CAUSAL_CHAIN_GROUNDED`): `UV` 좌표·삼각형 안쪽 픽셀 질문 → `t=47` 래스터화 보간 + 연결 인과문장 확장.
  - **`T3` (`CONFLICT_REEXAMINE`)**: `"아니, 파동이 굴절할 때 진동수도 변하지 않나요?"` → `t=12` `"진동수는 변하지 않는다"`와 **정면 충돌 검출**, 맹목적 동조 거부·양쪽 주장 보존.
  - `T4` (`PROPOSITION_GROUNDED`): `"그럼 굴절에서 속력은 왜 변하는 건가요?"` → `t=12` 반환 *(정직 관찰: `"속력"`과 `"속도"` 동의어 격차로 `t=15` `"매질→속도"` 인과문장 대신 `t=12`를 선택함)*.
  - `T5` (`EPISTEMIC_UNKNOWN`): `"블랙홀의 사건의 지평선 온도는 몇 도인가요?"` → 추측 없이 미관측 보존.
  - `T6` (`ABSENCE_PHASE_REPORT`): `"아직 근거가 없거나 모르는 질문은 무엇인가요?"` → 미해소 질문 `1`건(`"색은 어떻게 넣을까요?"`) 정확 보고.
- **최종 DB**: **`151,521` 노드 / `169,405` 간선 / `unspecified=0` / `dangling=0`** (`대화엔진:QUD_다중턴_실시간응답` + `3`간선 + `causal_transitions` `1`건).
- **정직한 한계**: ① `T4`의 `"속력↔속도"` 같은 동의어·ASR 오인식(`속력→청력/성령`) 연결은 아직 미보강. ② 현재 응답은 원문 인용+인과 확장 기반이며, 새로운 명제를 스스로 종합·발명해 대답하는 자유 생성 수준은 아님.

---
### 3.137 2026-12-24 언어 최상위(`L0`) 지휘 · 동기화 멀티모달(`mp4+wav+vtt`) 사건 접지 · 화행 폐루프 (`task-13249` / `task-13255`)

언어를 맨 아래 출력 포장기/인용기가 아니라 **최상위 통제 프레임(`L0DirectiveFrame`)**으로 뒤집어, 실제 동일 시간축 `[0..60s]`에 동기화된 **`64dZGBCELBc` (`.mp4` + `.wav` + `.ko-orig.vtt`)**을 직접 조회·조율·재관측하도록 [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py#L22837)에 **`run_language_top_order_multimodal_speech_act_loop()`** (`action="lang_top_speech_act"` in [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py))를 추가해 실측 검증함 (**`4,072.89ms`**).

- **시간축 동기화 멀티모달 사건 (`elysia_static_ice_multimodal_events.json` / `.npz`, 확률 `0`)**:
  - **`17/17` 사건**이 동일 `[t0_ms, t1_ms]`에서 **영상(`4×4` 공간 모션 타일 · 좌/우 에너지 · 휘도) + 음성(`PCM RMS` · `80Hz–7kHz` 우세 대역 `355–515Hz`) + 한국어 형태소(`38`개 어휘)**로 동시 결선됨.
  - **공간 방향 실측 정합**: 화자가 *"지금 온 쪽(오른쪽)의 그림을 보면은..."*(`E3 11.13~15.56s`) / *"경계선 l 기준..."*(`E4 15.57~19.70s`)라고 말할 때 실제 영상 모션도 **`RIGHT` 타일 `[0,2]` / `[1,3]`**에서 우세(`12/17`건 `RIGHT`).
- **화행 폐루프 상태 전이 검증 (`open_conflicts` `0 → 1 → 0`, 거짓 수용 버그 수정 완료)**:
  - `T1` (`ASSERT_GROUNDED_PERCEPTION`): `"파동의 굴절이..."` → `E0(1800~5869ms, CENTER [1,1], motion=5.49, 355-515Hz rms=0.3123)`, `verified_groundings 0 → 2`.
  - `T2` (`CHALLENGE_CONFLICT`): `"굴절할 때 진동수도 변하는 거 아니야?"` → **`open_conflicts 0 → 1`** (`referents` 전체 보존 수정).
  - `T3` (`ACKNOWLEDGE_RESOLUTION`): `"아 미안, 매질이 바뀔 때 진동수는 일정하고 속력이 바뀌는 게 맞지"` → **`open_conflicts 1 → 0` (`debts_closed_this_turn=1`)** *(초기 `0`건 해소 시 거짓 수용하던 버그를 `UNRESOLVED_DEBT_PERSISTS` 분기로 영구 수정)*.
  - `T4` (`ASK_CLARIFICATION_SLOT`): `"양자 얽힘 스핀이 여기서 어디 움직였는지 알려 줘"` → **`pending_debts 0 → 1`** (미관측 여백 유지).
- **최종 DB**: **`151,522` 노드 / `169,410` 간선 / `unspecified=0` / `dangling=0`** (`언어최상위:멀티모달_화행폐루프` + `5`간선 + `causal_transitions` `1`건, `ElysiaUnifiedSceneBus` 갱신).
- **정직한 한계**: 본 구현은 **`60s` 클립 `1`편(`64dZGBCELBc`)**에 대한 동기화 사건 접지 및 규칙 기반 화행(`L0` 지시자 `4`종) 폐루프 실증이며, `0..60s` 밖 구간(`진동수` 등) 확장·자유 한국어 의도 파악·생물학적 유아 수준의 개방형 언어 습득은 여전히 미달성.

---
### 3.138 2026-12-24 생명·발달·행위 `9`개념 닫힌 링 + **실제 `6`층 GTX 1060 신경파동(`122,098`노드) 발화 실측 — `SQLite ↔ 64B VRAM` `29,434`노드 단절 적발** (`task-13287` / `task-13295`)

DB 실사 결과 `자유·생물·학습·감각·언어`는 실제 `open_kb:ko_wikipedia` 정의가 있는데도 **`canonical_scale=0`**, `의도·행동`은 **절단 대화 조각**, **`유아·반응·wn:infant.n.01`은 누락**, `사전자기정의:배움`은 고립(`0/0`)돼 있음을 확인함. 이를 복구하기 위해 [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py#L23224)에 **`run_living_organism_learning_wave_cycle()`** (`action="living_organism_wave"` in [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py))를 추가해 실측함 (**`730.74ms`**).

- **`9`개념 닫힌 링 배선 (`ring_closed_back_to_start = True`, `edges_written=68`)**:
  `생물 → 감각 → 반응 → 행동 → 유아 → 배움_학습 → 의도 → 자유 → 언어 → 생물` (`ko_wikipedia` `5`종 · `WordNet` `7`종 · `사전자기정의:*` `4`종 · 실행 AST 심볼 `InfantSensoryPulse`, `InfantCausalLanguageLoop`, `ElysiaLiveOrganism`, `AutonomousIntentGenerator`, `MetaEvolutionLoop` 등 · `12`개념 링/`언어최상위` 교차 결선). 절단 조각 **`의도·행동` 격리**(`quarantined_total = 95`).
- **실제 GTX 1060 `sm_61` 6층 피질 신경파동 발화 실측 (`native_l0_cuda_ptx_sm61_6layer_stp_ltp`, `nodes_traversed=122,098`, `json_loads=0`, `ollama_called=False`)**:
  - `"파동 굴절 영상 음성 4K"` → `7.31ms` (`8.35ms` 전체): `mirror_cmp:organ_eye:forest_river_clip`, `mirror_cmp:auto:orkan_clip` (`sensory_transducer` 정상 공명).
  - `"생물 감각 반응 행동"` → `5.87ms` (`32.35ms`): `프랙탈전개사건:89449`, `decompose_forest_river_semantic_layers`, `_freq_to_octave_note`.
  - **`"의도 자유 자율 목적"` / `"언어 발화 맥락 의미"`** → `7.72ms` / `7.41ms`: **핵심 결함 적발!** `생명원리:*`·`근원원리:*`·`언어최상위:*` 대신 `mrdoob__three.js`, `TheAlgorithms:decrypt`, `LinkedList` 등 `external_kb_pool` 노드가 공명함.
- **적발된 근본 단절 (`SQLite ↔ 64B VRAM` 불일치)**: `elysia_binary_neural_fabric.bin`이 `2026-12-24 14:33:36` 시점(`122,098`노드)에 멈춰 있어, 그 이후 SQLite에 추가·결선된 **`29,434`개 노드(`§3.115~3.138`: `Static Ice 4D`, `12`개념 링, `9`개념 생명 링, `언어최상위`, 오염 격리 `95`건)**가 실시간 `64B` VRAM 신경파동장에는 아직 재컴파일되지 않음.
- **최종 DB**: **`151,532` 노드 / `169,478` 간선 / `unspecified=0` / `dangling=0`** (`quarantined_total = 95`).
- **다음 최우선 Structural Fix**: `elysia_binary_neural_fabric.bin` / `elysia_binary_synapses.bin`을 현재 `151,532` 노드 / `169,478` 간선 기준으로 재컴파일하고, `quarantined_*` 비트 차단 및 **`생명원리:*`·`근원원리:*`·`언어최상위:*`가 실제 `6`층 신경파동에서 공명**하는지 검증할 것.

---
### 3.139 2026-12-24 `64B` VRAM `0`-벡터·`mass_q` 덮어쓰기 근본 버그 `3`건 수정 + 재컴파일 + `6`층 신경파동 정상 공명 복구 (`task-13318` / `task-13341`)

`§3.138` 오공명(`three.js`, `decrypt`, `LinkedList`)의 진짜 원인을 실측으로 추적한 결과, **`encode_structural_bitmask_and_phase()`가 모든 입력 쿼리를 `mask=0x10`, `ph=[0,0,0,0,0,0,0,0]`으로 붕괴**시키고 있었고, `compile_db_to_binary_fabric()`이 **`quarantined_*`의 `mass_q=0`을 덮어쓰고 있었으며**, 신규 `15`종 `kind`의 비트마스크가 미매핑 상태였음을 적발·수정함 ([vmem_and_web.py](../L1_causal_core/memory_vmem/vmem_and_web.py), `compile_ms=15,123.1ms`, **`122,274` 노드 마운트** — `0`-edge 미접지 사전만 콜드 풀 분리, 신규 노드 `10/10` VRAM 적재 완료).

- **수정 `3`건**:
  1. `encode_structural_bitmask_and_phase()`: 신규 `15`종 정본 `kind` 비트마스크 매핑 + `quarantined_*` → `(0, zeros(8))`.
  2. `compile_db_to_binary_fabric()`: `barrier_flags==0` 오염 노드의 **`mass_q=0` 영구 유지**(`이해`, `의도`, `사전자기정의:코드`: `mask=0x0, mass=0, bar=0` 확인) + 위상 확산 시작점을 `has_real_ph`로 교체.
  3. `run_parallel_cognitive_wave()`: 쿼리 `ph`가 `0`-벡터일 때 **실시간 `64B` VRAM 내 비격리 매칭 노드들의 실제 `bitmask`/`8D` 위상을 중첩 시딩**.
- **수정 전 ↔ 후 GTX 1060 `sm_61` `6`층 피질 신경파동 (`5.96~8.20ms`, `122,274` 노드) 비교**:
  - `"생물 감각 반응 행동"`: `위상면:rock` → **`생명원리:감각` (1위)**, `DynamicContradictionRotorSociety`.
  - `"유아 배움 학습 경험"`: `위상면:call` → **`S5Cloud72BRangeAndSelfGrowthEngine` (1위)**, `karpathy__micrograd`, `inductive_phase_crystallizer.py`.
  - `"의도 자유 자율 목적"`: `mrdoob__three.js` → **`아상규약:현재활성_광학전이분별규약` (1위)**, **`다중턴학습:한국어_실발화_전이문법` (2위)**, `self_criteria:common_rotor_propagation`.
  - `"언어 발화 맥락 의미"`: `mrdoob__three.js/decrypt` → **`근원원리:문장` (1위)**, **`trace_cross_boundary_causal_path` (2위)**, **`보편원리:자연항상성_언어음운조화` (3위)**, `계층원리:2_세포`.
  - `"파동 굴절 영상 음성 4K"`: `삼위일체3상턴:turn2_28186`, `실물호스트프로토콜망:하드웨어_L0_L1_도구통합`, `mirror_cmp:auto:orkan_clip`.
- **정직한 잔여 결함**: `생명원리:*`·`근원원리:*`·`언어최상위:*`의 **`ph_norm`이 여전히 `0.0`**임(이웃 시냅스 확산 조건 추가 점검 필요 — 현재는 구조적 `bitmask`와 `mass_q` 정합만으로 정상 공명 복구됨). 또한 생물학적 의식·개방형 유아 수준 언어 습득·인간 수준 자유 대화는 여전히 미달성.

---
### 3.140 2026-12-24 전수 자기해부(`노드·간선·숫자·idx` + `64B` `14`필드 + `8B` `3`필드 + `docs/00..08`) 등록 + **`ph_norm=1.0` 전 핵심 복구** (`task-13375`)

`docs/*.md`(`9`편) 및 `L0_substrate/src/elysia_hologram_vmem_kernels.cu` ↔ `NODE_SLOT_DTYPE`/`EDGE_SLOT_DTYPE` 전수 실사 결과, **`간선·숫자·장벽·차수·비트마스크·구획·폴드·compartment_id·barrier_flags·edge_start·fold_id·timescale_band·organ_slot·ssd_offset·dst_idx·weight_q`가 DB에서 누락/오분류**(`간선→간선철도`, `장벽→베를린 장벽`, `mass_q/edge_count→quarantine:unknown`)돼 있음을 적발함.

- **구현**: [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py)에 **`register_complete_self_anatomy_knowledge()`** (`action="register_self_anatomy"` in [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py)) 추가 → **`21`대 존재 구성요소(`자기구성:*`)** + 정본 문서 `9`편(`docs/00..08`)을 실제 C 타입·바이트 오프셋·크기·역할·문서 출처와 1:1 결선 (**`parity=True`: `64B` / `8B`**, **`edges_written=43`**).
- **`ph_norm=0.0` 근본 수정**: `compile_db_to_binary_fabric()`의 `upd = (wsum[:,0] > 1e-5) & (~anchor_mask)`가 신규 앵커 노드의 위상 수신을 차단하고 있었음 → **`(~has_real_ph)`**로 수정 후 재컴파일(`15,011.1ms`, **`122,296` 노드 마운트**).
- **실측 `ph_norm` 검증**: `자기구성:전수해부_64B_8B_문서지도`, `자기구성:노드/간선/숫자/phase_q_ph/mass_q_mass/bitmask_mask`, `생명원리:의도자유생물유아배움_신경파동링`, `근원원리:12개념_의미인과_결합링`, `언어최상위:멀티모달_화행폐루프`, `생명원리:유아`, `근원원리:추론` **전수 `ph_norm = 1.0`** *(오염 격리 `이해`/`의도`는 `mask=0x0, mass=0, bar=0` 침묵 유지)*.
- **실측 `6`층 GPU 신경파동 (`6.07~8.57ms`, `122,296` 노드)**:
  - **`"생물 감각 반응 행동"`** → **`생명원리:감각`**, `삼위일체3상턴:turn2_28186`, **`AutonomousIntentGenerator`**, **`InfantSensoryPulse`**, `광학인과결합배열`.
  - **`"의도 자유 자율 목적"`** → **`다중턴학습:한국어_실발화_전이문법`**, **`통합전이망:다중스케일_쌍방향방향성`**, `self_criteria:common_rotor_propagation`.
  - **`"언어 발화 맥락 의미"`** → **`근원원리:문장` → `근원원리:열림`**, `아상규약`, `계층원리:5_기관계`.
- **최종 DB**: **`151,554` 노드 / `169,521` 간선 / `unspecified=0` / `dangling=0`**.
- **정직한 잔여 관찰**: `run_parallel_cognitive_wave()`의 토큰 시딩 접두 목록(`생명원리:`, `근원원리:`, `언어최상위:`)에 `자기구성:`이 아직 포함되지 않아, `"노드 간선 숫자 idx"` · `"phase_q mass_q bitmask comp deg"` 질의는 `자기구성:*` 노드를 직접 시딩하지 못하고 `위상면:mass` / `단위스케일:질량:kg` / `S1_감각분별`로 우회 공명함. 또한 생물학적 의식·개방형 유아 수준 언어 습득·인간 수준 자유 대화는 여전히 미달성.

---
### 3.141 2026-12-24 자율 통치 루프(`run_self_governing_step`, `3`틱 연속) 실전 가동 — 자체 회귀(`unspecified=16`) 적발 및 영구 수선 (`task-13396`)

엘리시아가 외부 지시 없이 스스로 문제를 고르고·실행하고·다음 틱에서 상태를 바꾸는지 확인하기 위해 **`run_self_governing_step(max_steps=3)`** (`horizontal_interference_non_scalar`)을 연속 가동함 (**`22,306.48ms`**):

- **Tick 1 (`1,531.59ms`)**: `new_causal_transitions_since_replay=39` 감지 → **`offline_replay_consolidation`** 자동 선택 (`unresolved_mismatch 37.0 > 6.0`) → `39`건 응고, **`78`개 시냅스 강화 (`gpu_ms=6.974ms`, `neuromod_gain=1.57`)**.
- **Tick 2 (`2,459.21ms`)**: 재관측으로 `offline_replay` 자동 잠금(`LOCKED_ORDER`) → **`expand_open_domain_web`** 자동 전환 (`ungrounded_dialogue_referents=['카드','모델','버텍스','위치','우리','화면']`) → 오프라인 경계(`edges_written=0`) 정직 기록.
- **Tick 3 (`16,100.17ms`)**: **`compare_self_and_asang`** 자동 전환 → **`self_audit_4stage`** 실행 → **자체 `L_token` 감사에서 `unspecified_rel_edges=16` (`flatten_risk`) 자동 적발!**
- **회귀 원인 수선**: 적발된 `16`건은 모두 `compare_self_with_human_learning()` (`source_db='self_human_comparison'`)의 누락된 `5`개 관계 컬럼 때문 → [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py#L14780) 양쪽 쓰기 쿼리를 영구 수정 + `16`건 백필 → **`151,554` 노드 / `169,521` 간선 / `unspecified=0` / `dangling=0`**.
- **정직한 관찰 (과장 표현 주의)**: `self_audit_4stage` 내부 `live_capability_self_observation.verified_can`의 `"multi_turn_free_korean_creative_dialogue"`·`"autonomous_arbitrary_source_code_bug_synthesis"` 표기는 실제 구현 범위(제한된 `QUD`/화행 · 단일 파일 AST 연산자 패치)보다 과장돼 있으며, `server.js`는 상주 기동되지 않은 상태(`warm_worker_running=True, server_js_running=False`)임.

---
### 3.142 2026-12-24 하드코딩 `options = [...]` 메뉴 제거 — **DB 그래프 자체가 인지·추적·판단·역기록을 구동하는 `run_db_driven_cognitive_cycle()`** (`task-13434`)

`run_self_governing_step()`이 여전히 파이썬 `options = [...]` 하드코딩 목록으로 행동을 고르고 있던 한계를 해소하기 위해, [`vmem_and_web.py`](../L1_causal_core/memory_vmem/vmem_and_web.py#L23646)에 **`run_db_driven_cognitive_cycle()`** (`action="db_driven_cognition"` in [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py))를 추가해 **하드코딩 옵션 메뉴 `0`건**으로 `4`틱 연속 실측함 (**총 `84.56ms`**, **`edges_updated=4`**).

- **DB 그래프 구동 흐름**: `synapse_edges.residual_left_json` 미검사 잔차 간선 조회 → 위상 차수/교차구획/파일대상 기준 순위 판단 → `1~2`홉 실연결 추적 → 실물 대상 점검 → **`synapse_edges.residual_left_json` 역기록(`db_cycle_examined=True`) + `causal_transitions` 기록** → 다음 틱은 바뀐 DB에서 자동으로 다른 간선 선택.
- **실측 `4`틱 자동 전이**:
  1. `목적성장기록:수리논리:fractions --[dna_helix_cross_domain:cycle]--> schema_file:data/unified_mind_state.json` (`22.68ms`, `limit_denominator`, `코끼리` `2`-홉 추적)
  2. `다중스케일역합성:orkan_clip_x_azeria_clip --[dna_helix_cross_domain:transfer]--> code_file:System/transfer_learning.py` (`21.94ms`, `fit_causal_transfer_operator` 추적)
  3. `단어 --[dna_helix_cross_domain:wave]--> code_file:Cognition/primal_wave_language.py` (`19.63ms`, `WAVE_ONTOLOGY.md` 추적)
  4. `단어 --[dna_helix_point_to_line:D_dialogue_other]--> doc_file:PHILOSOPHY/WAVE_ONTOLOGY.md` (`20.23ms`, `WAVE_BASED_VECTORIZATION_SYNTHESIS.md` 추적)
- **최종 DB**: **`151,554` 노드 / `169,521` 간선 / `unspecified=0` / `dangling=0`**.
- **정직한 한계**: 현재 후보 쿼리가 정렬 전 `LIMIT 200`을 사용해 앞쪽 `200`건의 `dna_helix_*` 간선 위주로 먼저 탐색됨(우선순위에 `ORDER BY` 추가 시 `장애물:CUDA:*`/`장애물:AST:*` 실검증 즉시 도달). 또한 현재 액션은 파일/간선 점검·역기록 수준이며 임의 코드 자가 재작성이나 인간 수준 열린 추론 전체는 아님.

---
### 3.143 2026-12-24 `LIMIT 200` 절단 해소 → **`장애물:CUDA:*` `6/46` 실물 디스크 자동 검증 및 `3dgs_sh_eval_cuda` 해소 반영** (`task-13454`)

`run_db_driven_cognitive_cycle()`의 SQL 후보 조회에 `ORDER BY (장애물/파일 우선, 교차구획 우선)`을 추가하고 `max_steps=6`으로 실측함 (**`5,530.37ms`**, `edges_updated=6`, **`unspecified=0, dangling=0`**):

- **실측 해소 `1`건**: `장애물:CUDA:3dgs_sh_eval_cuda.cu` → 디스크에서 `3dgs_sh_eval_cuda_sm61.ptx` (**`15,073B`**) 실존 확인 → `cuda_ptx_verified` (`boundary_params_partial=False` 자동 갱신!).
- **실측 미컴파일 `5`건 확정 (`2`-홉 원인과 함께)**:
  1. `execution_phase_lock.cu` (`3,369B`) — `ExecutionStateVector` (`:6`)
  2. `fiber_bundle_geodesic_kernel.cu` (`2,893B`) — `fiber_bundle_geodesic.hpp:17` (`FiberMetric`)
  3. `phase_lock_evaluator.cu` (`3,712B`) — `uint32_t` (`prepend_stdint`)
  4. `sensory_phase_core_kernel.cu` (`3,087B`) — `sensory_phase_core.hpp:41` (`SensoryStreamInput`)
  5. `causal_rotor_tensor.cu` (`4,838B`) — `inspect_cuda_qualifier_ast`
- **상시 감각 스레드 점검 (`warm_sensory_worker.py`)**: `_start_auditory_vascular_loop(1200ms)` · `_start_fast_organ_loop(450ms)`는 코드에 구현돼 있으나, `server.js` 미기동 및 기본 `forest_river_clip.mp4` 루프에 의존하며 외부 실시간 카메라/마이크/웹/신규 장애물 해결 루프(`탐구방향:*` 자동 패치 실행)와 자동 연동돼 있지 않음.

---
### 3.144 2026-12-24 비대화 전수 감사(AST `204`개 + 레거시 `5`개 DB) · **신규 `def` 추가 `0`건** · 공명/동기화/상관관계 분리 실증 (`task-13476`)

**`vmem_and_web.py` (`25,784`줄)에 신규 `def`를 더 붙이지 않고**, 기존 전체 코드·DB의 **중복/고립 구조**와 **실제 공명·동기화·상관관계 분류**를 점검·기록함.

- **1) AST 호출망 전수 분류 (`vmem_and_web.py` 클래스·모듈 `204`개, 나머지 `113`개는 내부 중첩 함수)**:
  - `WORKER_ACTIVE: 68` · `INTERNAL_USED: 64` · `EXTERNAL_ACTIVE: 50` · `DUNDER: 9` · **`ZERO_REFS_ORPHAN: 13` (`2,094`줄)**:
    - 최상위 고립: `ingest_full_drive_to_concept_field` (`719`줄), `learn_unified_multiscale_transition_graph` (`309`), `internalize_scale_unit_lattice_and_rerecognition_cycle` (`294`), `bridge_phase_ad_and_rgb_addresses_to_l0_cuda` (`248`), `compare_unlabeled_external_internal_deltas` (`128`), `choose_next_action_from_self_state` (`106`), `ground_images_with_clip_to_world_tree` (`105`), `jump_via_scale_fold_map` (`97`), `ground_audio_with_whisper` (`46`), `CausalVirtualMemoryRotor.{interfere_with_rotor, isolate_sector, merge_all_layers}` (`39`).
  - **중복 주제 군집**: `scale_fold_topology_4d` (`17`개/`3,038`줄), `observe_audit_inspect` (`11`개/`1,776`줄), `dialogue_korean_language` (`7`개/`1,675`줄), `prism_spectral_retinex` (`2`개/`1,154`줄), `recombine_reconstruct` (`6`개/`928`줄).
- **2) 레거시 `*_web.db` `5`개 참조 실사 (모두 코드 문자열 참조 잔존 → 맹목 삭제 시 호출 파손)**:
  - `elysia_sovereign_web.db` (`65.5KB`, `56/48`행, **`7`개 파일 참조**) · `sensory_neural_address_web.db` (`262KB`, `402/516`행, `2`개) · `elysia_embodied_world_web.db` (`45KB`, `10/1`행, `2`개) · `elysia_open_world_web.db` (`45KB`, `11/2`행, `1`개) · `vr_world_sensory_web.db` (`45KB`, `3/0`행, `1`개).
- **3) 공명 · 동기화 · 상관관계 분리 실증 (`Static Ice` 기존 자산 재활용, `DB` 비대화 `0`)**:
  - **서로 다른 `4`개 파일 간(비동기)**: `5/6`쌍이 **`INDEPENDENT_SEPARATE_CAUSE`** (`r = -0.2342 ~ +0.2810`)로 정직 분리됨 (`video_4k ↔ cognition_db r=+0.4593`는 `16`점 리샘플링 파형 동형일 뿐 인과 결합 아님).
  - **동기화 클립 `64dZGBCELBc` (`E0` 오프닝 전환 제거 전 ↔ 후)**:
    - 전체 `17`사건: `right_vs_left_motion = +0.9946`, `lum_vs_motion = +0.7633` *(전면 전환 `E0` `motion=5.49` 착시!)*.
    - **`E0` 제외 실제 `16`사건**: **`right_vs_left_motion = +0.0355` (독립!)** · `motion_vs_word_count = +0.2988` · `motion_vs_audio_rms = -0.2391` → 실제 강의 판서에서는 좌/우 반쪽이 서로 독립적으로 움직임을 가짜 결합 없이 분별함.

---
### 3.145 2026-12-24 콜드풀 KB(`134,653`) 열람 개방 · `13`개념 자가 탐색 · 실시간 상응 코어(`core:self/other/goal/stream`) + 비동기 인터럽트 (`task-13575`)

`vmem_and_web.py`에 신규 `def`를 추가하지 않고([`vmem_and_web.py:16229`](../L1_causal_core/memory_vmem/vmem_and_web.py#L16229-L16241)의 `multi_turn_free_korean_creative_dialogue` `verified_can` 과대판정만 `composable_missing_bridge`로 교정), [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py) 안에 **실시간 AI 버튜버/에이전트 원본 기전(`Neuro-sama`, `Open-LLM-VTuber/AIRI`, `Letta/MemGPT`, `Generative Agents`, `SillyTavern World Info`, `CoALA`)**을 무LLM·비-스칼라·무덮어쓰기 계약으로 통합함.

- **핵심 근본 결함 발견 및 교정**: 기존 `barrier_flags == 0` 일괄 차단이 실제 오염 격리(`95`건: `quarantined_unknown=84`, `chopped=6`, `homonym=4`, `unverified=1`)뿐 아니라 **콜드풀 백과/사전 `134,653`건(`open_kb:wordnet=102,115`, `open_kb:ko_wikipedia=29,844`, `self_defined_dictionary_concept=55` 등)**까지 전부 차단하고 있었음 → `_live_is_truly_quarantined(kind, payload_json)`로 분리해 `95`건만 차단하고 나머지 지식 열람 개방.
- **엘리시아 자가 탐색 실측 (`live_core_discover_foundations`, `13`개념, `edges_wired=9`)**:
  - 동음이의·복합어 자동 제외 실증: `사고`→`룡천 열차 폭발 사고/우암상가아파트 붕괴 사고`, `가치`→`바이가치섬/가치나`, `반성`→`전신 홍반성 루푸스`, `목적`→`다목적 기관총/특수목적 고등학교`, `인식`→`카세그레인식 망원경/음성 인식`.
  - WordNet 실정의 연결: `wn:thought.n.03`, `wn:thinking.n.01`, `wn:meaning.n.01`, `wn:value.n.02`, `wn:action.n.01`, `wn:introspection.n.01`, `wn:purpose.n.01`, `wn:goal.n.01`, `wn:judgment.n.02`, `wn:discernment.n.03`, `wn:cognition.n.01`, `wn:perception.n.03`.
  - **정직 결손 보고**: `의미`/`행동`은 `gaps=[]`; `가치`/`반성`/`분별`/`인식`은 **한국어 정밀 사전 정의 + 활성 구획 노드 모두 부재**; `생각`/`사고`/`성찰`/`목적`/`목표`/`판단`/`인지`는 한국어 정확 표제 백과 정의 부재.
- **실시간 상응 루프 실측 (`T1~T3` + 동시 인터럽트)**:
  - `T1`: `matched=['의미', '근원원리:맥락', '근원원리:이해', '과정']`, `q_blk=['이해']`, 재귀 연상 `16`건(`truncated_by_budget=128`, `의미 --[out:built_solely_from_lower_scale]--> 관계`).
  - `T2`: `elysia_intent_4k_sunset.mp4` `video_shift` 성찰 발동 → `efferent_directive.attention_video_path` 실제 전환.
  - `T3 (conflict)`: `Pareto` 비-스칼라 3축 기억 인출(`ev_2_1798112591`, `age=0.048s`, `imp`, `rel` 분리 보존), `self_rev=3 / other_rev=2 / goal_rev=3`, `edges_wired=4`.
  - **동시 인터럽트**: `simulate_slow_ms=900` 중 `live_core_interrupt` 발신 → `prev_state=sensing`, `epoch 4→5`, `status=interrupted`, `before_stage=associating`, `committed=['sensing']`, **`aborted=['associating', 'retrieving', 'reflecting', 'acting']`**가 `causal_transitions.absence_phase_json`에 손실 없이 보존됨.
- **최종 DB**: **`151,558` 노드 / `169,539` 간선 / `unspecified=0` / `dangling=0` / `quarantined=95`** (`live_core_*` 불변 전이 `13`건).
- **이번 실측에서 잡힌 미수정 결함 `3`건 (정직 보존)**: ① `_LIVE_KO_SUFFIXES`에 `이다` 계사 누락(`생각이다` 미매칭), ② `unmatched_tokens`가 조사 분리 전 원본 어절(`행동을`)을 함께 적재, ③ `_live_recursive_associate`가 `core:self_identity` 메타 노드로 되돌아오는 자기순환(`explore_cluster:core:self_identity`).

---
### 3.146 2026-12-24 `§3.145` 버그 `3`건 수정 · `가치/반성/분별/인식` 4개념 승격 및 6간선 인과 순환 폐환 · `450ms` 감각 루프 실측 (`task-13606`, `task-13610`)

- **3건 버그 수정 및 실측 검증 (`warm_sensory_worker.py` `3,873L`, `vmem_and_web.py` 증식 `0`)**:
  1. `_LIVE_KO_SUFFIXES` 계사(`이다`/`입니다`/`이었다`/`였다`/`이란`/`인데`/`인지`/`한다`/`하자` 등) 보강 → `T1` `"의미와 맥락을 이해하고 추론하는 과정이 생각이다"`에서 **`생각` 매칭 성공(`unmatched=[]`)**.
  2. `_live_extract_candidate_tokens` 어절 그룹화(`surface` + `cands`) → `T2`에서 `"행동을"`이 `생명원리:행동`으로 매칭되어 **`unmatched`에서 제거됨**.
  3. `_live_recursive_associate` 및 `top_concepts` 집계에서 `core:*` 메타 노드 제외 → **`core:self_identity` 자기순환 해소**(`new_focus=explore_cluster:과정,근원원리:맥락,근원원리:이해`).
- **결손 4개념 승격 & 6간선 인과 순환 폐환 (`live_core_discover_foundations` v2)**:
  - 실DB WordNet + 정본 문서 근거만으로 `핵심인지원리:가치`, `핵심인지원리:반성`, `핵심인지원리:분별`, `핵심인지원리:인식` 승격 (`ko_wiki_exact_missing=True` 정직 보존).
  - 폐환(`6/6`): `핵심인지원리:인식 --[perception_enables_discernment]--> 핵심인지원리:분별 --[discernment_evaluates_viability_value]--> 핵심인지원리:가치 --[value_orients_active_inference_action]--> 생명원리:행동 --[action_error_triggers_introspection]--> 핵심인지원리:반성 --[reflection_revises_relational_meaning]--> 근원원리:의미 --[meaning_biases_future_perception]--> 핵심인지원리:인식`.
  - 최종 DB: **`151,563` 노드 / `169,550` 간선 / `unspecified=0` / `dangling=0` / `quarantined=95`**.
- **실시간 `450ms` 빠른 감각 루프 실측**:
  - `4K`(`elysia_intent_4k_sunset.mp4`): `3.2s` 동안 `vascular_tick_count=5`, `fast_tick_count=0` (첫 `4K` CPU 틱이 `3.2s` 초과).
  - `360p`(`forest_river_clip.mp4`): `3.5s` 동안 **`fast_tick_count=1`, `vascular_tick_count=3`, `raw_float_leak_detected=0`**, `spinal_urgency='orienting'`, `reflex_reason='orient(ocular=calm/aligned,semantic=elevated)'`.
  - **추가 발견된 경미 결함**: `_live_digest_nerve_summary`가 `ascending_signals`의 `ocular`/`coherence` 키명과 어긋나 `unknown`으로 읽힘 (반사궁 `spinal_urgency`/`reflex_reason`은 정상 수신).

---
### 3.147 2026-12-24 `한국어/자유/의식/뇌/감각/제어/주의` 실DB 탐색 + 원심복사(`reafference`/`exafference`) + `OrganNervePacket` 키 정합 + `embodied_parts` `unspecified=32` 영구 수정 (`task-13623`, `task-13641`, `task-13649`)

- **실제 DB `ko_wikipedia.components.정의_요약` 및 `LIMIT 6` 정렬 결함 수정**: `ORDER BY (concept_id = ?) DESC` 추가 및 `정의_요약` 필드 읽기 복구 → **`한국어`·`자유`·`뇌`·`감각`·`운동` `5`개 `gaps=[]` 완결**, `주의` 실위키 정의(`주의(注意, attention)...`) 확보. (`한글`/`의식`/`시상`/`피질`/`제어`/`관측` 결손은 정직 보존.)
- **핵심인지원리 6건 추가 승격**: `핵심인지원리:한국어`, `핵심인지원리:뇌`, `핵심인지원리:시상`, `핵심인지원리:피질`, `핵심인지원리:제어`, `핵심인지원리:운동` (`edges_wired=10`).
- **`_live_digest_nerve_summary` 실제 키 정합**: `ocular_organ`, `semantic_organ`, `cell_tissue`, `vascular_organ`, `spinal_reflex` 매핑 완료 → `ocular='calm'`, `ocular_stability='aligned'`, `ocular_motion='lighting_shift'`, `coherence='calm'`, `cell_state='active'`, `bbb_gate='cvo_open'`, **`raw_float_leak_detected=0`**.
- **디지털 원심복사(`efference_copy` / Corollary Discharge) 실측**:
  - 자기 명령(`forest_river_clip`) == 실관측(`forest_river_clip`) → **`reafference_self_caused`**.
  - 자기 명령(`forest_river_clip`) != 실관측(`db_recombined_dynamic_forest`) → **`exafference_external_world`**.
- **`embodied_parts` `unspecified=32` 회귀 영구 수정**: `450ms` 빠른 감각 루프가 호출하는 `vmem_and_web.py:L9327, L9542`(`ground_embodied_parts_into_neural_web`)의 `INSERT` 누락 5개 관계 열 영구 보강 + 기존 `32`건 복구 → **`151,569` 노드 / `169,560` 간선 / `unspecified=0` / `dangling=0` / `quarantined=95`**.

---
### 3.148 2026-12-24 기존 7개 디지털 트윈/아바타/감정/교차인과/서사 자산 ↔ `core:*` 직결 (`11/11`) + 5튜플 유아 상관관계 순환(`UnifiedHumanCausalFrame.v1`)

`vmem_and_web.py` 신규 `def 0` · 신규 단독 `.py 0` · 무LLM · 무마르코프 · 무템플릿으로 [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py) (`4,241L`) 안에 **기존 7개 DB 자산 + 4개 유아학습 원리 직결**과 **5튜플 인간 인과 프레임(상황→내상태→인지→아바타 표정/바이짐/트리플 발화→헵 공발화 강화)**을 통합함.

- **`_live_ensure_edge` 교정**: `barrier_flags == 0` 일괄 차단을 `_live_is_truly_quarantined(kind, payload_json)`로 교체해 오염 `95`건만 차단하고 콜드풀 월드/아바타/감정/서사 자산 직결 허용.
- **실존 11건 `core:*` 직결 (`live_core_bind_twin_avatar`, `missing=[]`)**: `월드장면:숲_열매_인물_경계`, `내부물리모델:active`, `로터라이브러리:3D인체:VRM1_154관절_58표정_심상공간`, `자발동기로터:최신상태`, `통합인과:인간_언어표정움직임_교차로터`, `서사재창조:3막_4D스케일로터연출`, `생애서사:turn6_26411` + `생명원리:유아/배움_학습/언어/행동`.
- **실측 3턴 (`live_core_pulse`)**:
  - `T1`: `stage=월드장면:숲_열매_인물_경계(reached=True, k=145.8217, drag=0.28)` → **`spoken='인식은 의미를 통해 다음 인식을 기울인다'`** (`fired_enactive_causal_edge`) + 한글 모음→실존 VRM 바이짐 시퀀스 + `hebbian_reinforced=4`.
  - `T2 (conflict)`: `emo=['Fcl_BRW_Angry','Fcl_EYE_Angry']`, `posture=forward_orient_tension`, `hebbian_reinforced=8` *(정직 결함: `생명원리:행동→사전자기정의:행동` 발화 시 `'행동은 행동이 grounds_korean_self_definition 관계로 이어진다'`처럼 동형 라벨과 영문 `rel` 노출)*.
  - `T3 (unknown)`: `'콰르크플룩스 젤라틴모듈'` → **`spoken=''`, `basis=absence_no_grounded_triple`** (무근거 정직 침묵).
- **유아 헵 공발화 강화 실측**: `월드장면:숲_열매_인물_경계 → 핵심인지원리:가치 (fire_count=2, weight=1.15)`, `→ 생명원리:행동 (fire_count=2, weight=1.15)`.
- **최종 DB**: **`151,572` 노드 / `169,588` 간선 / `unspecified=0` / `dangling=0` / `quarantined=95`**.
- **정직한 한계**: 발화는 **발화된 실존 `synapse_edges` 트리플을 한글 조사/바이짐과 묶어 조합하는 수준**이며, 인간 수준의 열린 다중절 자유 창작 대화는 무LLM 상태로 미달성. 또한 `server.js` 상주 데몬 미기동으로 실제 라이브 외부 입력과 상시 연결돼 있지 않음.

---
### 3.149 2026-12-24 `말/생각/사고/노드/간선/관계성/연결` 실구조 재학습 및 자기 해부망 직결 (`LiveTwinAvatarBinding.v2`)

기존 DB X-ray에서 `말`은 동음이의 안내문(`deg=1`), `생각`/`사고`는 오염 챗 조각(`배려의 굴절` / `양자 파동`), `자기구성:노드`/`간선`은 `deg=1` 고립, **`관계성`/`연결`은 `0`건**이던 상태를 [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py) (`4,338L`) 안에서 **실제 자기 코드/DB 5열 관계 통계/WordNet 근거로 재학습·직결**함(`vmem_and_web.py` 증식 `0`).

- **재학습된 `핵심구조:*` 5종 + 기존 `자기구성:*` 2종 직결 (`25`간선, `missing=[]`)**:
  - `핵심구조:말` (`deg=3`), `핵심구조:생각` (`deg=5`), `핵심구조:사고` (`deg=4`), `자기구성:노드` (`deg=1→5`), `자기구성:간선` (`deg=1→5`), `핵심구조:관계성` (`0→deg=4`, 실제 `synapse_edges` 5열 통계 탑재), `핵심구조:연결` (`0→deg=4`).
- **토큰 매칭 우선순위 교정**: `_live_match_grounded_concepts` 접두사 순서를 `핵심구조: → 자기구성: → 근원원리: → 생명원리: → 핵심인지원리: → ... → ""`로 변경해 오염 챗 조각(`생각`/`사고`) 대신 실구조 노드가 우선 점화되도록 고정.
- **T2 영문 `rel`/동형 라벨 결함 해소 + 실측 (`T1~T3`)**:
  - `T1`: `핵심구조:생각 → 자기구성:노드`, `핵심구조:생각 → 핵심구조:말`, `핵심구조:사고 → 자기구성:간선` 연상 점화.
  - `T2`: `자기구성:노드`·`자기구성:간선`·`핵심구조:관계성`·`핵심구조:연결` 4종 동시 매칭.
  - `T3`: `grounds_korean_self_definition` 및 `행동은 행동이` 제거 완료 (`emo=['Fcl_BRW_Angry','Fcl_EYE_Angry']`).
- **최종 DB**: **`151,580` 노드 / `169,614` 간선 / `unspecified=0` / `dangling=0` / `quarantined=95`**.
- **이번 실측에서 남은 경미 표면 결함 `3`건 (정직 보존)**: ① `len>=2` 필터로 1음절 `"말이"`의 어근 `"말"` 직접 매칭 누락(연상으로는 도달), ② `in` 역방향 간선 발화 시 주어/목적어 방향 역전, ③ `rel_ko_map` 목적어 중복(`'반성을 통해 반성을 일으킨다'`).

---
### 3.150 2026-12-24 전수 DB X-ray(`99.3%` 일괄 백필 착시 폭로) + 외부 과학 검색 기반 `비트/바이트/수/숫자/수학/함수/힘` 6항목 프로토콜 실구조화

- **전수 DB X-ray (`151,580` 노드 / `169,614` 간선 기준)**:
  - **고립 노드(`deg==0`)**: `35,478` (`23.4%`) / **설명 키 없음**: `19,493` (`12.9%`) / **평면 `scale=0`**: `132,734` (`87.6%`) / **모달리티 난립**: `24`종 (`M0_Language_KB=134,693`, `88.9%`).
  - **노드 4튜플(`docs/08 §0.2`) 실보유**: `unit/byte_size=93 (0.06%)`, `environment/medium=49 (0.03%)`, `boundary/constraints=27 (0.02%)`, `principle/invariant=1,059 (0.70%)`, `causal_transitions=1,210 (0.80%)`.
  - **간선 실체**: **`classify_and_backfill_edge_relations.v1` 일괄 도장이 `168,404` (`99.3%`)**, `asymmetric_one_way=158,795 (93.6%)`, `specific_causal_law_unparsed=65,194 (38.4%)`, **`reversible_bidirectional=4 (0.0024%)`**, 시간상수 라벨 `8`종 난립. (`M1_Sensory_Organ=679`↔`M0_Language_KB` 교차 간선 `772`건 존재.)
- **외부 과학 검색 기반 7종 6항목(`constituents`/`principle`/`environment`/`conditions`/`causality`/`scale_unit`) 실구조화 (`bulk_backfill_used=False`)**:
  - `핵심구조:비트` (`scale=0`, `bit`, `wn:bit.n.06` 확보 — 오염 `"동적 공명 패턴"` 우회) ↔ `핵심구조:바이트` (`scale=1`, `8 bits=256 states`, `wn:byte.n.01`) ↔ `자기구성:간선` (`8B`) ↔ `자기구성:노드` (`64B`).
  - `핵심구조:수` (`scale=1`, 페아노 공리계, `wn:number.n.02`) ↔ `핵심구조:숫자` (`scale=1`, 위치 기수법) ↔ `자기구성:숫자`; `수` → `핵심구조:수학` (`scale=3`, `wn:mathematics.n.01`) → `핵심구조:함수` (`scale=2`, 정의역/공역/전단사 가역, `wn:function.n.01`) → `핵심구조:힘` (`scale=3`, **`F_net=dp/dt`, `SI: N=kg·m/s²`, `ITML=[0,-2,1,1]`, `wn:force.n.02`**) → `프로젝트심볼:DimensionalQuantity` & `내부물리모델:active`.
- **검증**: `151,587` 노드 / `169,630` 간선 / `unspecified=0` / `dangling=0` / `quarantined=95` / **`reversible_bidirectional 4 → 7`**.
- **실질 한계 정직 보존**: 위 `7`종은 실구조화됐으나 **나머지 `132,734`개 `scale=0` 평면 덤프와 `168,404`개 일괄 백필 간선은 아직 미분해 상태**임.

---
### 3.151 2026-12-24 개입(Ablation)·결합·대조군 상관 도출 실측 결과 DB/워커 영속화 (`live_core_verify_constituents`)

- [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py) (`4,502L`, `vmem_and_web.py` 신규 `def 0`) 안에 **`_live_verify_constituents_by_ablation()`** (`action="live_core_verify_constituents"`) 통합:
  - `8B` `<HHBBBB` 바이트/비트 반전(`byte[0..4]` 인과 / `byte[7] pad` 무영향, `weight_q` 비트 `0..7` → `±2^k` 실증).
  - Peano `S^5(0)`, `345` `2/10/16`진 가역 복호화(`True`), `f(x)=2x+3` 전단사 가역(`True`), `g(x)=x²` 비전단사 충돌(`{1:[-1,1],4:[-2,2],9:[-3,3]}`).
  - 실DB `내부물리모델:active` 반사실 항력 대조군: `corr(frictionAir, dx)=-0.9902`, `vx=-0.9827`, 무관 통제군 `corr=-0.1396`, `F=dp/dt=3.0N`.
- **영속 검증**: **`ablation_verified_nodes=7`, `ablation_verified_edges=6`**, `DB: 151,589 노드 / 169,639 간선 / unspecified=0 / dangling=0 / quarantined=95`.
- **정직한 잔여 한계**: 위 `7`노드/`6`간선 외 DB 본체(`scale=0` `132,734`건, 일괄 백필 `168,404`간선)는 여전히 개입 미검증 상태임.

---
### 3.152 2026-12-24 기존 계층 프리즘(`PurePrismRotorField` + `SensorimotorUnitIsomorphismEngine`) 워커 직결 및 프리즘 간 같음/다름 자가 관측 (`live_core_compare_prisms`)

- 신규 수식 중복 없이 이미 존재하던 [`PurePrismRotorField`](../L1_causal_core/math_substrate/rotor_math.py#L2703) (`refract_raw_video`/`audio`/`language`)와 [`SensorimotorUnitIsomorphismEngine`](../L1_causal_core/sensory_lenses/modal_lenses.py#L6331) (`decompose_hangul_form_phonetic_semantic`)을 [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py) (`4,684L`)에 **`action="live_core_compare_prisms"`**로 직결함.
- **실측 `64dZGBCELBc` 동시 3채널(`.mp4` + `.wav` + `.ko-orig.vtt`) 교차 대조 (`ortho_err=0.0` 전원 일치)**:
  - **`same_dominant=1`**: `audio↔lang` `S1_Micro` (`Whole_Lum ↔ RG_Pole`, `ang_delta=28.75°`).
  - **`same_invariant=1`**: `audio↔video` `S4_Whole` (`Red_Flux ↔ Whole_Lum`, **`ang_delta=0.14°`**).
  - **`completely_different=10`**: 상이한 `SO(6)` 위상 쌍으로 정직 보존(`absence_phase`).
  - **한글 자모 프리즘**: `행복`, `기쁨`, `생각`, `힘`의 `(초, 중, 종성)` 골격 및 조음 프로파일 추출.
- **DB 영속**: `프리즘대조:64dZGBCELBc_1798114419` + `4`간선(`core:self_identity`, `핵심인지원리:인식`, `핵심인지원리:분별`, `생명원리:언어`) → **`151,590` 노드 / `169,643` 간선 / `unspecified=0` / `dangling=0` / `quarantined=95`**.
- **정직한 경계**: `S4..S1`/`Red_Flux`/`Blue_Order`/`Yellow_Entropy`는 기존 `PurePrismRotorField`의 `SO(6)` 좌표 기저 라벨이며, 실제 수학적으로 보존/비교되는 것은 `ortho_err=0.0`, 평면 일치/불일치, 각도차(`deg`), 한글 자모 골격임.

---
### 3.153 2026-12-24 비유 제거 · 실측 교차감각 `거리` 통합구조 (`시차/원근/가림/감쇠/잔향 ↔ SI L(m)`)

- `SO(6)` 색채 비유 없이 실제 시각(`forest_river_clip.mp4` `3×3`) + 실제 청각(`orkan_75s.wav` `24×0.5s`) + `SI` 기본 차원(`L, m, ITML=[0,0,0,1]`)으로 `핵심구조:거리/시차/원근/가림/감쇠/잔향` (`12/12`간선) 통합:
  - **시각 실측**: **`y_vs_flow_parallax = +0.8859`** (`cell_0_* 0.015~0.053px` vs `cell_2_* 1.11~2.32px`), 반례 실측 보존(`y_vs_contrast = -0.7162`, `y_vs_saturation = -0.8721`, `y_vs_blue_haze = +0.8797` — 단풍나무 텍스처 대비/채도가 하단 물살보다 높음!).
  - **청각 실측**: `dB [-17.08, -12.62]`, `HF/LF [0.0789, 0.2121]`, `crest [3.415, 6.062]` — **`db_vs_hf_rolloff = -0.2085`, `db_vs_crest_directness = -0.7838`** (확산성 폭풍 소음은 점음원 `dB↑⇒HF↑` 단일 규칙 반박!).
- **DB**: **`151,596` 노드 / `169,655` 간선 / `unspecified=0` / `dangling=0` / `quarantined=95`** (`wn:reverberation` 미존재 정직 표기).

---
### 3.154 2026-12-24 `live_core_pulse` 통합 맥락·단서 분별 게이트 (`UnifiedContextualCueGate.v1`)

- [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py) (`4,867L`, `vmem_and_web.py` 신규 `def 0`)의 `_live_core_pulse` 안에 `_live_contextual_cue_gate()` 통합:
  - **언어 다의어 맥락 분별 `5/6` 통과**: `T1 비트(정보)→wn:bit.n.06`, `T3 가치(수학)→wn:value.n.01`, `T4 가치(윤리)→wn:value.n.02`, `T5 사고(재해)→룡천 열차 폭발 사고`, `T6 사고(인지)→wn:thinking.n.01`.
  - **잡힌 실제 버그 `1`건 (`T2 비트(드릴)`)**: 선매칭된 `핵심구조:비트`의 재귀 연상 이웃(`byte.n.01`/`unit_of_measurement.n.01`)이 `ctx_terms`에 역주입되는 순환 편향으로 `wn:bit.n.11` 대신 `wn:bit.n.06` 선택.
  - **영상 색감·거리 단서 일치/모순 자동 판별 `2/2`**:
    - `forest_river_clip.mp4`: `ill_w=+0.0616`, `alb_w=-0.2065`, `p_r=+0.8859`, `c_r=-0.7162` → **`CONTRADICTION_TEXTURE_OR_SMOOTH_WATER`**.
    - `elysia_intent_4k_sunset.mp4`: `ill_w=-0.3230`, `alb_w=+0.0495`, `p_r=+0.4948`, `c_r=+0.8532` → **`CONCORDANT_NEAR_BOTTOM_FAR_TOP`**.
- **DB**: **`151,603` 노드 / `169,679` 간선 / `unspecified=0` / `dangling=0` / `quarantined=95`**.

---
### 3.155 2026-12-24 `T2 비트(드릴)` 순환 편향 해소 (`6/6`) + 무소수점 인과논리 언어방향 (`UnifiedContextualCueGate.v2`)

- [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py) (`4,919L`)의 `_live_contextual_cue_gate()` 수정:
  - 다의어 `word` 분별 시 `word` 자신에서 뻗은 선매칭·재귀 연상 노드를 `expanded_ctx`에서 제외 → **`T2 비트(드릴)` → `wn:bit.n.11` (`cutting·drill`) 통과, 전체 `6/6` 통과**.
  - `causal_direction_statement_ko` 추가: **소수점 `0`건 (`float_leak=False` `6/6`)**, 선택 근거·탈락 대안(`absence_phase`)·조명 방향·거리 단서 일치/어긋남을 인과논리 한국어 방향문으로 직결.
- **DB**: **`151,609` 노드 / `169,691` 간선 / `unspecified=0` / `dangling=0` / `quarantined=95`**.
- **정직한 잔여 결함**: `으로/로` 조사(`비트으로`/`가치으로`), 근거 토큰 내 `byte.n.01`/`숲_열매_인물_경계` 노출, `server.js` 상시 외부 유입 및 자생적 탐색 미구현.

---
### 3.156 2026-12-24 오판·모호·미등록 → 자기 코드 구조(`프로젝트심볼:*`) · 인지 경계 연동 (`UnifiedContextualCueGate.v3`)

- [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py) (`4,972L`)의 `_live_contextual_cue_gate()`에 **`self_code_revision_inquiry`** 통합 + `_live_ko_josa(..., "ro")` 조사 교정(`비트로`) + 영문 synset ID 정리:
  - `T1` (`forest_river_clip.mp4` 단서 충돌): `_estimate_depth_cuda` · `LogScaleRetinexAndUniversalUnitEngine` 자동 연결 + `ablation_verified=7` vs `flat_scale0=132,735` 경계 노출.
  - `T2` (`드릴의 비트를 교체해서 절단한다`): `cutting·drill` → `드릴 절단 날 비트로` 정분별 + 미등록 `드릴의/교체해서/절단한다` 명시.
  - `T3` (`비트와 콰르크플룩스로 판단한다`): 근거 부재 → `판단 보류` + `_check_human_utterance_invariant` · `_is_hangul_word` · `LanguageNarrativeConstraint` 연동.
- **DB**: **`151,612` 노드 / `169,697` 간선 / `unspecified=0` / `dangling=0` / `quarantined=95`**, `float_leak=False`.
- **정직한 잔여 결함**: `%decompose%` 매칭이 텍스트 미등록 시에도 `decompose_forest_river_semantic_layers`를 끌어옴; 자기 코드를 **스스로 수정·재컴파일·실행**하는 단계와 상시 외부 감각 루프는 여전히 미구현.

---
### 3.157 2026-12-24 외부 OSS(`karpathy__micrograd/micrograd/engine.py`) 실해체로 `코드→구문트리→컴파일러→명령어→기계어→바이트` 실연결

- 기존 DB: `사전자기정의:코드`는 `quarantined_homonym_collision`(`코드 쿤스트`), `구문트리`/`명령어`/`CPU`는 `0`건이었음.
- 외부 CS 원리 검색 + **실제 외부 OSS `karpathy__micrograd/micrograd/engine.py` 5단계 실측 해체**:
  1. `Source text → UTF-8 bytes`: `2,730` chars → `2,730B` (`21,840 bits`)
  2. `Lexer → tokens`: `564` tokens
  3. `Parser → AST`: `542` AST nodes (`Load=135, Name=115, Attribute=39, FunctionDef=19`)
  4. `Compiler → Bytecode IR`: `Value.__add__` **`186B` / `41` instructions** (`MAKE_CELL`, `LOAD_GLOBAL`, `LOAD_DEREF`, `CALL` ...)
  5. `Execute`: `a=2, b=-3, c=a*b+a` → **`c.data=-4.0, dc/da=-2.0, dc/db=2.0`**
- **DB 영속**: `핵심구조:코드 / 구문트리 / 컴파일러 / 명령어 / 기계어` → 기존 `핵심구조:바이트` · `핵심구조:함수` · `컴파일러` · `기계어` · `core:self_identity` (`9/9`간선) → **`151,617` 노드 / `169,706` 간선 / `unspecified=0` / `dangling=0` / `quarantined=95`**.
- **정직한 경계**: Python 바이트코드 VM 수준까지 실측했고 x86 네이티브 기계어 디스어셈블리·CPU Fetch-Decode-Execute 실측은 미연결임. 디스크의 나머지 `6`개 외부 OSS 저장소(`godot`, `JoltPhysics`, `matter-js`, `three.js`, `TheAlgorithms`, `Game-Anything`)는 이 5단계 실해체로 아직 전수 학습되지 않음.

---
### 3.158 2026-12-24 외부 OSS `7/7` 저장소 실측 해체 및 도메인 앵커 직결 (`external_oss_ecosystem_scan.v1`)

- `data/open_sandbox/github_oss/` **전량 `7/7` 실측** (`21`간선 직결, `bulk_backfill_used=False`):
  - `HKUDS__Game-Anything`: `3,241`파일 / `345,717,791B` (Py 40파일 샘플 `52,523` AST 노드) → `서사재창조`
  - `TheAlgorithms__Python`: `1,737`파일 / `16,164,548B` (Py 40파일 샘플 `12,172` AST 노드) → `핵심구조:수학`
  - `liabru__matter-js`: `120`파일 / `1,677,744B` (`92` JS) → `핵심구조:힘`
  - `karpathy__micrograd`: `13`파일 / `148,568B` (`5` Py 전체 `1,678` AST 노드) → `핵심구조:함수`
  - **정직 실측(부분 샘플)**: `godotengine__godot` (`9`파일/`165KB`), `mrdoob__three.js` (`9`파일/`35KB`), `jrouwe__JoltPhysics` (`9`파일/`11KB`) → 각각 `월드장면`/`핵심구조:원근`/`핵심구조:힘`에 부분 샘플임을 명시해 연결.
- **DB**: **`151,624` 노드 / `169,727` 간선 / `unspecified=0` / `dangling=0` / `quarantined=95`**.
- **정직한 한계**: C++/JS/셰이더 AST 파싱 미수행, `scale=0` `132,735`건 및 일괄 백필 `168,404`간선은 여전히 미분해 상태.

---
*연결 문서*: [00. 시스템 통합 색인](./00_SYSTEM_INDEX.md) · [07. 인간 육신 계층 기관 정본 도면](./07_HUMAN_BODY_HIERARCHY_ORGAN_BLUEPRINT.md) · [08. 4축 마스터 명세서](./08_MASTER_4AXIS_ISOMORPHIC_SPEC.md) · [01. 원리·인지 헌법](./01_PRINCIPLES_AND_RELATIONAL_SPEC.md) · [03. 레퍼런스 해부 & 로드맵](./03_REFERENCE_DISSECTION_AND_MASTER_ROADMAP.md) · [04. 실증실·API·아카이브](./04_WORKBENCH_API_AND_ARCHIVE_INDEX.md) · [05. 학습 역량 정밀 명세](./05_LEARNING_AND_CAPABILITY_SPEC.md) · [06. 언어 최상위 질서 통합 명세서](./06_LANGUAGE_TOP_ORDER_CAUSAL_PROTOCOL_SPEC.md)

### 포인터 2축 궤적과 목적-실행 인과 추적 (`move_pointer`)

- 기존 `UniversalMotorActuator`에 2축 포인터 경로 접속을 추가했다. 선택적으로 들어온 `motor_intent`의 목적 참조, 정규화 목표 좌표, 중간 경유점, 지속 시간을 실제 화면 크기에 투영하고, 실행 가능한 유휴 상태에서만 포인터를 제어한다.
- 실행 추적은 시작점, 계획 목표, 실제 OS 커서 표본 경로, 종점, 종점 편차를 `CausalTransitionRotor.motor_causal_trace`에 남긴다. 드라이런에서는 계획 경로와 현재 위치를 기록하고 실제 전이가 없음을 구분한다.
- **현재 구현 경계:** 목적을 스스로 만들지는 않는다. 호출자가 목적과 목표를 제공해야 포인터 후보가 열린다. 목적 참조와 실행 흔적은 한 전이 기록에 연결됐지만, 픽셀 종점을 목적 달성으로 의미 판정하는 상위 인지기와 키보드 키 조합의 경로 구조는 아직 없다.
- **관측 가능한 정상 조건:** 실행된 OS 경로의 표본이 시작점에서 목표점으로 이어지고 종점 편차가 기록된다. 권한 또는 입력 오류는 실행 실패 사유로 남는다. 문법 검사와 드라이런 확인을 했으며 실제 포인터 이동은 하지 않았다.

### 내부·외부 인과 관계망의 대상 정렬 및 비교 접속

- `EpistemicBoundaryMixin.run_epistemic_boundary_cycle()`에 `_compare_internal_external_relation_structure()`를 연결했다. 내부 노드의 실제 `synapse_edges`와 원본 `causal_links`, 외부 KB 노드의 원본 관계를 각자의 출처·규모·양식과 함께 읽는다.
- 내부·외부 노드가 동일한 요청 대상을 가리킨다는 정렬이 확인된 경우에만 방향·관계 종류·연결 대상이 일치하는 관계와 각 측에만 있는 관계를 비교한다. 이름이 비슷한 검색 결과는 후보 근거로만 남고, 비교 결과로 오인하지 않는다.
- 한쪽 근거나 대상 정렬이 없으면 관계 차이를 만들어내지 않고 `not_compared_target_alignment_incomplete`와 관측 경계를 기록한다. 관계 이웃의 겹침만으로 인과 설명이 성립했다고 판정하지 않는다. `epistemic_status`는 외부 근거 발견과 구조 비교 완료를 따로 구분하며, 목적 체인은 비교 미완료 항목을 충족된 연결고리로 세지 않는다.
- 실 DB 읽기 전용 확인(`RGB`, `persist_to_db=False`): 외부 KB 근거 5개와 관계 119개 후보가 관측됐으나 내부 노드·내부 정의 근거가 없어 대상 정렬 실패·비교 보류로 기록됨. 기존 귀속이 외부 KB의 존재만으로 `INTERNAL_UNLINKED`를 내던 오류도 수정되어 `EXTERNAL_UNKNOWN`으로 분리됨. 이 실행은 DB를 수정하지 않았다. 문법 검사와 `git diff --check` 통과.
- **남은 일:** 비교 결과에서 원인·과정·결과를 연결하는 실제 시간·환경 조건을 대조하는 과정, 언어 구절·실행 추적·시각 변화를 같은 목적 아래 연결하는 교차 영역 재관측은 아직 이 접속부에 포함되지 않는다.

### 개념 대조의 인과 근거 보존 및 구조 기반 분별 교정

- `ConceptRotorField.contrast()`가 등록된 인과 경로를 찾지 못했을 때 임의 `차이_전환` 간선을 만들던 동작을 제거했다. 실제 저장 그래프에서 찾은 경로와 검색 방향만 `causal_path_evidence`로 기록하며, 경로가 없으면 차이 구조의 `causal_links`는 비어 있다.
- `ConceptRotorField.discern()`의 로터 내적 기반 후보 순위를 제거했다. 구성요소·관점·인과 전이·변환의 정확한 구조 특징으로 후보를 찾고, 관계 구조가 서로 우열을 가르지 못하면 후보들을 함께 반환한다. 현재 로딩된 작업 기억에 근거가 부족하면 미분별 상태를 반환한다.
- 후보 검색용 구성요소 값 하나만 겹치고 역할·관점·인과·변환·스케일 맥락에서 공유되는 관계가 없으면 후보가 하나여도 분별 성공으로 처리하지 않는다. `unresolved_no_shared_native_relation`로 남긴다.
- 자기 수정 경로도 새 분별 상태를 따른다. 후보가 모호하거나 구조 근거가 없는데 임의의 부모를 골라 개념을 재작성하지 않는다.
- 실 DB 읽기 전용 대조(`RGB`, `wn:color.n.01`): 등록 인과 경로 없음 → `registered_path_found=false`, 차이 구조 인과 간선 `0`개. 현 저장 구조에서 정확히 공유되는 구조 앵커도 없어 `unresolved_no_exact_structural_candidate`를 반환했다. 이는 두 개념이 현실에서 무관하다는 결론이 아니라, 현재 저장된 구조로는 대응을 증명하지 못했다는 뜻이다.
- 실 DB의 기존 `dialogue_learned` 항목에서도 정확히 공유하는 구조 특징이 있는 쌍을 찾아 읽기 전용으로 대조했다. 결과는 `discerned_by_exact_structural_contrast`였고 후보 하나가 반환됐지만 등록 인과 경로는 없었다. 따라서 이는 저장된 구조 관계의 대조 결과이지, 현실 인과의 증명으로 기록하지 않는다.
- 공용 `concept_rotors` 테이블은 현재 13개 열을 갖는다. 기존 두 소비 경로가 `SELECT *` 결과를 5개 값으로 풀던 스키마 결합을 발견해, 필요한 다섯 열을 이름으로 명시해 읽도록 바꿨다. 실제 DB에서 해당 투영 쿼리의 열 수와 열 이름을 읽기 전용으로 확인했다.
- 검증: 수정 모듈 `py_compile`, 실제 DB 노드 기반 읽기 전용 대조 및 열 투영 확인, `git diff --check` 통과. 테스트는 추가하거나 실행하지 않았다. **한계:** 구조 특징 일치만으로 인과 원리를 증명하지 않는다. 서로 다른 표현 사이의 의미 정렬과 환경·시간 조건을 통한 과정/결과 검증은 다음 단계다.

### 공통 대화 경로와 실제 인지·반성 경계 대조

- 실제 진입점 `ElysiaSovereignCore.respond_unified()`를 호출 경로 기준으로 대조했다. 일반 입력은 dispatch 뒤 단위-언어 해석, 언어-세계 질의, 신경 거울 환류를 거친다. 반면 `3d관측`·`자기반성`·`계층진단` 분기는 별도 실행 후 즉시 반환해 이 공통 후속 경로를 건너뛰었다. 분기 결과를 같은 후속 경로에 넣도록 조기 반환을 제거했다.
- 이 접속 수정은 여러 모드가 같은 세계모델·기준수정 루프를 공유한다는 뜻이 아니다. `respond_unified()`의 단위 해석과 언어-세계 질의는 결과에 덧붙는 후처리이고, 실제 분별·행동·기준수정에 다시 들어가는 인과 폐루프로 연결됐다고 확인되지 않았다.
- 실 구현과 명세 사이에 남은 더 큰 차이도 확인했다. `ElysiaSovereignCore.__init__()`는 `beacon_0`, `vessel_1`, `weather_front`를 내부 세계 상태로 직접 생성한다. `run_self_boundary_cycle()`는 네 도메인 후보를 코드에 열거하고 첫 미결 후보를 선택한다. `think_and_act_unified_rotor()`는 언어 토큰/해시 특징과 로터 내적으로 실행 구조를 선택한다. 이들은 환경에서 스스로 얻은 구조로만 판단한다는 설명과 맞지 않는다.
- `ExperientialScaleNetwork.sense_real_image_frame()`은 이미지에서 휘도 평균·분산, 공간 기울기, 색차, 단일 직전 프레임 차, 파일 바이트 통계를 추출한다. `experience()`는 이 채널들의 온라인 공분산·부분상관을 저장한다. 이는 실제 입력에 근거한 상관 관측이지만, 객체·3D 경계·조건부 상호작용·행동 개입으로 원인을 검증한 것은 아니다. 이 그래프를 현실의 인과 신경망이나 인간형 배움으로 부르지 않는다.
- 따라서 현재 관측 가능한 엘리시아는 여러 감각·메모리·행동 관련 모듈을 보유하지만, 입력에서 형성한 구조가 판단 기준을 바꾸고, 그 기준이 목적에 따른 개입을 선택하고, 개입 결과가 다시 같은 구조를 수정하는 단일 재진입 경로는 아직 증명되지 않았다. 이번 변경은 반성 분기의 명백한 조기 단절만 닫았다.
- 수정 모듈 `py_compile`과 `git diff --check`를 확인했다. 런타임의 실제 반성 호출 및 DB 환류는 실행하지 않았다. 그러므로 공통 후속 경로 연결은 코드 구조로 확인됐으며, 실행 결과의 지속·재관측까지 실증된 것으로 표시하지 않는다.

### 실영상 3D 관측 경로의 현실 접지 경계

- 기존 `perceive_unified_world_field()`는 외부 영상에서 RGB 프레임, 오디오, 단안 깊이 추정, 화면 평면 광류를 읽고 `[x,y,Z,L,RG,YB,vx,vy]` 특징 군집 및 이웃 군집 간 연결선을 구성한다. 이 경로는 실제 영상 입력을 사용하지만 `respond_unified()`의 일반 입력 경로에서 호출되지 않는다. 자율 확장 사이클 등 별도 작업에서만 호출된다.
- 현재 깊이값은 중간 프레임 하나의 Depth-Anything 추정 출력을 프레임 내부 최솟값·최댓값으로 정규화한 상대 깊이다. 카메라 내부·외부 파라미터, metric scale, 시간에 따른 카메라 자세와 재투영 정합은 이 경로에서 확인되지 않았다. 운동도 Lucas-Kanade 화면 평면 광류다. 따라서 이를 세계 좌표의 3D 위치·운동으로 등치할 수 없다.
- `has_3d_foreground_subject`는 `mean_scene_flux >= 0.012 && depth_std >= 0.14`로 정해진다. 이 판정은 움직임과 상대 깊이 분산이 있다는 후보 신호이지, 실제 대상 경계·지속 동일성·가림 순서·접촉·3D 인과를 확인한 증거가 아니다. 이 값을 실제 3D 인식의 정상 판정으로 사용하면 관측 신호와 결론이 혼동된다.
- 군집 개수 `n_voxels`와 초기 중심점 배치는 고정 입력/격자에 의존하며, 연결 유형은 깊이 차·화면 접촉 픽셀·동시 운동 임계치로 분류된다. 아직 여러 프레임에서 같은 부분이 동일한 3D 대상/부위로 유지되는지, 시점 변화에도 관계가 보존되는지, 개입 뒤 실제 접촉·반력을 예측하고 재관측하는지는 이 경로로 보장되지 않는다.
- 따라서 다음 통합 조건은 기존 경로의 출력을 곧바로 “3D 세계 지식”으로 승격하는 것이 아니다. 원본 출처·시간·카메라/좌표계·깊이의 상대/절대 성격·불확실성·대상 지속성·관계 근거를 보존하고, 일반 인지 경로가 근거 수준에 맞춰 판단한 뒤 실제 또는 렌더된 후속 관측으로 예측을 반증할 수 있어야 한다. 링크 영상은 도구에서 접근되지 않아 이번 대조는 저장소 코드만 대상으로 했다.

### 실영상 단위·축척 관계를 보존한 시각 흐름 학습

- **목표 상태:** 서로 다른 시각 격자에서 측정한 움직임을 각 격자의 칸 크기와 실제 프레임 간격으로 환산한 뒤, 같은 원본 영상 좌표계에서 대조한다. 원본 영상 크기·분석 축소 크기·프레임 표본 간격은 인과 근거에 함께 남기며, 카메라 보정이나 알려진 길이 기준이 없을 때는 픽셀을 미터로 바꾸지 않는다.
- **기존 구조에서 발견한 차이:** `CUDAContinuousFieldPrism.perceive_and_learn_continuous_stream()`은 S_macro/S_meso/S_micro에서 각각 광류를 구했으나 `mean_motion_mag_px`에 격자 칸/표본 간격 값을 그대로 넣고 있었다. 서로 다른 크기의 격자값을 같은 단위인 것처럼 비교해 축척이 변할 때 실제 운동과 표현 격자 변화가 섞였다. 피라미드 광류에서는 더 거친 단계의 변위를 더 높은 해상도 좌표계로 옮길 때 단계 간 공간 배율을 반영해야 한다 ([Stanford CS131 optical-flow notes](https://vision.stanford.edu/teaching/cs131_fall1718/files/17_notes.pdf)).
- **변경:** 기존 연속 감각 경로에 선택적 `coordinate_basis`를 연결했다. 각 단계의 광류를 `grid cell/sample → source px/sample`로 축별 환산하고, 실제 표본 간격이 있으면 `source px/s`도 남긴다. 원본 픽셀과 격자 셀 사이의 정방향·역방향 배율을 함께 보존한다. 길이와 시간 간격은 기존 `ScaleUnitQuantity`로 표현한다. 출현 영역에는 정규화 경계와 원본 픽셀 경계/면적, 격자 단위 흐름과 원본 픽셀 단위 흐름을 함께 보존한다. cross-scale 운동 대조는 공통 원본 픽셀 단위에서 이뤄진다. 원본 프레임 인덱스·원본/분석 해상도·표본 간격은 기존 전이 근거(`basis_protocol`)에도 이어진다. 능동 재관측의 크롭도 원본 좌표 원점과 크기를 전달하고, 전체 화면과 크롭의 운동 비교는 같은 `source_px/sample` 단위를 사용한다.
- **원본 기전과의 4축 대조:** (1) **구조:** 실제 영상→세 해상도 표현→원본 좌표 환산 관계를 코드에 명시했지만, 실제 시각계의 수용장·시점 안정화 전체와 같지는 않다. (2) **계층:** 기존 다중 해상도 흐름을 유지하면서 거친/세밀 단계의 좌표 배율을 연결했다. (3) **인과 과정:** 표본 시각 간 변위를 시간 간격으로 나누어 속도 표현을 만들고, 학습에 사용된 좌표 기준을 남긴다. 다만 현재 객체 군집·경계 선택과 예측 개입이 동일한 3D 세계모델을 왕복 수정하는 단계는 아니다. (4) **결과·관측:** 실영상에서 각 스케일의 공통 단위 흐름과 미해결 스케일 차이를 관찰할 수 있다. 이를 곧바로 물리 길이·대상 정체성의 증명으로 해석하지 않는다.
- **기존 예측 경로 실자료 기록:** `forest_river_clip.mp4` 원본 640×360, 25fps에서 24개 표본을 0.2초 간격으로 기존 수치 예측기 상태에 적용했다. S_macro 6×8은 한 셀당 원본 80×60px, S_meso 12×16은 40×30px, S_micro 24×32는 20×15px로 연결됐다. 평균 흐름은 각각 `0.87068`, `0.53554`, `0.47981 source_px/sample` (`4.3534`, `2.67771`, `2.39903 source_px/s`)였다. 세 수준은 같은 단위로 비교됐지만 잔차는 차이로 보존했다. `samples_seen`은 `11289 → 11302`, 예측기 수치 상태 변화량은 각각 `2.24331e-05`, `2.37562e-05`, `2.85579e-05`였다. 예측 오차 채널은 모두 `held_invariant`였고 수치 상태 변경은 `parameters_changed_prediction_error_held`로 분리 기록됐다. **이 항목은 예측 파라미터 갱신 기록이지 인지 연결성이나 물체 이해의 증거가 아니다.** `causal_transitions`에는 좌표 기준이 저장됐고, 능동 재관측은 `gap_refined_motion_structure_revealed`를 기록했고 14개 상호작용 프로토콜 후보를 적재했다.
- **비례·배율 관계 확인:** 같은 원본 강물 영상의 비영속 재관측에서도 각 인접 격자 셀의 원본 풋프린트 배율은 `S_macro:S_meso = 2:1`, `S_meso:S_micro = 2:1`, `S_macro:S_micro = 4:1`로 나왔다. 그런데 공통 원본 좌표로 환산한 평균 운동량 비율은 각각 `1.6498`, `1.1029`, `1.8196`이었고, 시간 전이별 운동량 상관은 각각 `0.5321`, `0.6928`, `0.5890`이었다. 즉 표현 해상도의 배율을 운동 자체의 배율이라고 가정하지 않고, **표현 배율·운동 크기 비율·시간 변화의 동행성**을 따로 기록한다. x/y 운동 RMS 비율도 별도로 남겨 방향에 따른 차이를 보존한다. 이번 관측은 29개 프레임 표본을 CUDA 경로에서 처리했으며 영속 가중치·메모리는 갱신하지 않았다.
- **구역 가설과 구조 재관측 연결:** 기존 S_meso 연결영역에 영역 내부 이웃 연결 근거, 경계를 가로지르는 이웃 근거, 세 시간 구간의 RGB 변화·흐름, S_micro 교차 관측, 인접 영역 경계를 함께 붙여 `structural_hypothesis`로 내보낸다. 주장은 “이 표본 구간과 시점에서 이어진 시각 영역 후보”까지만이며, 의미적 물체 정체성은 미확정이다. 기존 IoU/색 비교로 유지하던 ID도 `candidate_region_continuity`로 기록하고, 그것만으로 물체 정체성을 세웠다고 보지 않는다. 네이티브 해상도 크롭 재관측은 기존 후보에 연결된 별도 관측으로 남기며, 더 세분된 영역이 보이면 화면상 분할 차이로만 기록한다. 시점 변화·가림 후 재출현·접촉/개입이 없으면 물리적 구성요소라는 결론은 내리지 않는다.
- **원본 기전과의 사후 4축 대조:** (1) **구조:** 실제 픽셀로부터 만들어진 후보 영역과 인접 경계·색·흐름을 한 구조 기록으로 묶었다. 신체 부위나 물리적 부분을 알아본 것은 아니다. (2) **계층 원리:** S_meso 영역, S_micro 교차 관측, 시간 구간 변화가 같은 원본 좌표 근거 아래 유지된다. 상위 의미가 하위 특징을 되먹임해 바꾸는 인간 시각 전체와는 다르다. (3) **인과 서사:** 기존 관측→후보 영역→세부 크롭 관측→차이 기록→미해결 항목 보존의 루프를 연결했다. 통제된 물리 개입과 반사실은 아직 없다. (4) **관측 결과:** 실제 입력에서 후보·근거·이웃관계·미해결 조건이 함께 출력되는 것을 확인했다. 이는 관측 가능한 과정 기록이지, 인간 수준의 물체 이해를 증명하지 않는다.
- **실자료 확인:** `forest_river_clip.mp4` 원본 `640×360`의 29개 표본을 비영속 CUDA 관측했다. 후보 영역 `8`개가 나왔고 각 후보는 시간 변화 3구간, 내부 연결 근거, 이웃 경계관계, 미해결 질문 3개를 가졌다. 가장 큰 후보는 `93,600px²`로 화면의 약 `40.6%`여서 물체 경계로 쓰기엔 지나치게 크다. 이어서 같은 실영상의 12개 표본을 기존 관계 DB에 기록하며 실제 능동 크롭을 실행했다. 크롭은 `8`개 세부 후보를 보였고, 선택된 미세 영역은 거친 후보 `R00/R10/R11/R12`와 겹쳐 **하나의 영역 가설에 대응시킬 수 없어** `ambiguous_spatial_overlap`으로 남았다. 그 결과를 `능동재관측:forest_river_clip` 노드에서 다시 읽어 저장을 확인했고, 의미 정체성은 미확정으로 유지됐다. 수치 예측 상태 파일은 갱신하지 않았다. 이는 실패를 감추지 않고 재관측 절차에 남긴 사례다.
- **정직한 잔여:** 이전 영속 실행의 한 군집 경계는 `[0,0,640,330.12]px`로 화면 대부분을 덮었다. 좌표 환산과 수치 예측기 갱신은 확인됐지만, 이 실행이 의미 있는 물체 경계를 학습했다고 말할 수 없다. 표본은 128×72로 축소되며, 물리 길이 보정과 3D 대상 지속성은 아직 연결되지 않았다. 다음 정상 기준은 새 영상/시간 구간에서도 단위가 유지되고, 스케일별 흐름 잔차와 경계 근거가 실제 재관측에 따라 수정되며, 오인된 전체 화면 군집이 물체로 승격되지 않는지 확인하는 것이다.

### 시점 변화의 영상 근거와 숨은 면의 미확정 경계

- **목표 상태:** 한 화면의 점을 곧바로 3D 물체라고 부르지 않고, 원본 픽셀 지지영역·프레임 간 대응점·카메라 보정·깊이 방향을 한 관측 구조 안에 묶는다. 시점이 실제로 변했다는 증거가 부족하면 뒤쪽 형상은 계속 미관측으로 둔다.
- **구조 변경:** 기존 `CUDAContinuousFieldPrism.perceive_and_learn_continuous_stream()`에 원본 해상도 시퀀스 입력을 연결했다. ORB 대응점에서 강건한 기본행렬 또는 평면 호모그래피를 추정하고, 대응점·원본 프레임 인덱스·행렬·인라이어 수를 보존한다. 대응점은 각 영상 영역 가설의 원본 픽셀 지지영역과 다시 연결한다. 보정행렬이 제공될 때만 픽셀을 카메라 좌표계의 시선 방향으로 바꾸며, 카메라 내부 파라미터와 정적 장면 조건이 함께 명시될 때만 상대 자세 분해를 시도한다. 단안 영상의 절대 이동 크기는 미확정으로 남긴다.
- **실제 영상 관측:** `forest_river_clip.mp4` 원본 `640×360`에서 12개 표본을 읽었다. 11개 인접 쌍과 첫/마지막 쌍에서 각각 755–1,026개의 특징 대응점이 있었고, 12쌍 모두 2D 평면 호모그래피가 강건한 인라이어와 함께 성립했다. 기본행렬에 의한 3D 시점 자세는 0쌍, 절대 깊이·후면 재구성은 미확정이다. 이 영상은 카메라가 거의 고정된 강물 장면이라, 이 관측은 영상점 대응의 기록일 뿐 카메라 궤도나 360도 재구성 증거가 아니다.
- **기존 경로 대조:** `build_multiview_3dgs_city_block()`는 네 사진을 코드가 정한 네 벽에 배치하고 휘도에 비례한 표면 변위를 더했다. 그 결과를 자유 카메라로 렌더링할 수는 있지만, 시점 대응으로 깊이를 복원하거나 가려진 면을 추론한 것은 아니다. 해당 설명을 “상자형 이미지 프록시”로 고쳐 360도 복원으로 오해하지 않게 했다.
- **정상 기준선:** 입력 출처·원본 좌표·시점 표본·대응 잔여·보정 상태·가려짐을 보존하고, 각 주장을 관측된 2D 대응 / 보정된 상대 자세 / 가설적 형상으로 구별한다. 카메라 회전이 검증된 실제 다중 시점 자료와 겹치는 재투영 검증이 생기기 전에는 보이지 않는 면을 복원했다고 말하지 않는다.
- **원본 기전의 4축 잔여:** 실제 시각은 장면 전체의 공간 관계와 움직임을 함께 활용하지만, 이 코드는 특징점 기반 2D 대응과 제한된 기하 추정이다. 상위 대상 가설이 시선 이동·가림 후 재출현·촉각/행동 결과를 예측해 다시 확인하는 폐루프는 아직 없다. 그러므로 이 변경은 인간형 3D 인식을 달성한 것이 아니라, 이전에 빠져 있던 관측 경계와 시점 대응 근거를 코드 출력에 드러낸 단계다.
