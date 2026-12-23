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

---
*연결 문서*: [00. 시스템 통합 색인](./00_SYSTEM_INDEX.md) · [07. 인간 육신 계층 기관 정본 도면](./07_HUMAN_BODY_HIERARCHY_ORGAN_BLUEPRINT.md) · [01. 원리·인지 헌법](./01_PRINCIPLES_AND_RELATIONAL_SPEC.md) · [03. 레퍼런스 해부 & 로드맵](./03_REFERENCE_DISSECTION_AND_MASTER_ROADMAP.md) · [04. 실증실·API·아카이브](./04_WORKBENCH_API_AND_ARCHIVE_INDEX.md) · [05. 학습 역량 정밀 명세](./05_LEARNING_AND_CAPABILITY_SPEC.md) · [06. 언어 최상위 질서 통합 명세서](./06_LANGUAGE_TOP_ORDER_CAUSAL_PROTOCOL_SPEC.md)
