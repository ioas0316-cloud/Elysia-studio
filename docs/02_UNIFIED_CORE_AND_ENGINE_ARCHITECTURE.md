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

`digest_sensorimotor_log`는 동일 행동 형식에서 재사용하는 프로세스 ConceptRotor와, 각 시간 실행의 `sensorimotor_process_result_episode`를 기존 중앙 DB에 연결합니다. 각 사건에는 시간·맥락·입력 구조·화면 전후 근거 및 직전 사건과의 순서가 보존됩니다. 이는 계산 과정과 결과를 다시 대조할 수 있는 기억 기반이며, 아직 기록된 계산을 자동 재생해 연산을 생략하는 최적화 캐시도 아니고, 화면 속 대상을 식별하거나 인과를 증명하는 기능도 아닙니다. 포인터 표본 사이의 빠른 입력은 누락될 수 있고, 키보드 기록은 명시적 선택이 필요합니다. 실제 사용자 데스크톱을 이 도구로 관측해 검증하지 않았으며, 구현 경로의 문법만 확인했습니다.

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

---
*연결 문서*: [00. 시스템 통합 색인](./00_SYSTEM_INDEX.md) · [01. 원리·인지 헌법](./01_PRINCIPLES_AND_RELATIONAL_SPEC.md) · [03. 레퍼런스 해부 & 로드맵](./03_REFERENCE_DISSECTION_AND_MASTER_ROADMAP.md) · [04. 실증실·API·아카이브](./04_WORKBENCH_API_AND_ARCHIVE_INDEX.md) · [05. 학습 역량 정밀 명세](./05_LEARNING_AND_CAPABILITY_SPEC.md)
