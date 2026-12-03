# 02. Python 코어 ↔ 웹 엔진 통합 아키텍처 (Unified Core & Engine Architecture)

> **단일 정본 #2** — 이 문서는 현재 저장소에 실제로 구현·검증된 **L1 Python 정규 인과 코어**, **Node.js 미디어·주권 브리지**, **L0 WebGL 실세계 미디어 로터 뷰어**, **네이티브 C++/CUDA 기판**이 하나의 시스템으로 어떻게 맞물려 있는지 기술합니다.

---

## 1. 전체 계층 통합 구조도

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  L0-Web: 인터랙티브 실세계 미디어 로터 & 5모드 위상 적응 4D 뷰어 (Port 3000)   │
│  ├─ L0_substrate/mva/static/voxel_world_3d.mjs                               │
│  │    · GPU 다중 스케일 구조 텐서 (cos 2θ / sin 2θ)                           │
│  │    · 5모드 위상 적응 프리즘 (0:실사4D / 1:접힘·하중 / 2:분리·통합 /          │
│  │      3:공간깊이S3 / 4:법선·광원S2·S1)                                      │
│  │    · 시선 기반 하중 재전개(Re-expand) + 64×36 실시간 픽셀 토폴로지 계측     │
│  │    · 외부 영상·유튜브·로컬 MP4/WebM·라이브 웹캠 직접 텍스처 로터화          │
│  ├─ L0_substrate/mva/static/vr_scale_world.mjs                               │
│  │    · 단일 시간 로터(계절·낮밤·행성) + 112셀 양자 대륙 관측(미관측 연산 0)   │
│  │    · 5계층 환경 로터 정체성 결합(자아·고향·계층·왕국·우주) & 경험 가소성    │
│  │    · 시야-데이터 단일 상태 브리지 (worldState + phaseTopology)             │
│  └─ L0_substrate/mva/static/vr_rotor_world.html (+ /sanctuary, /roadmap 등)  │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        │ HTTP / Range Media Stream / JSON State
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  Runtime Bridge: Node.js MVA 서버 & 외부 현실 감각 프록시 (server.js)         │
│  ├─ 외부 실세계 수집: POST /api/ingest/external · GET /api/ingest/media       │
│  │    (유튜브 oEmbed/HD 프레임, 공개 MP4/WebM Range 스트리밍, 고해상도 사진)  │
│  ├─ 세계 원리 기억 & 주권 API: /api/elysia/world-craft, /sovereign-state,     │
│  │    /sovereign-turn, /digest, /api/scale-rotor/*                           │
│  └─ 영속 저장소: SQLite (세계 창조 원리 · 소버린 웹 · 내적 생태계 지도 연동)   │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        │ 통합 프로토콜 브리지 (Phase 1 직결 대상)
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  L1-Python: 단일 정규 인과 코어 (L1_causal_field/core/physics/               │
│             causal_fractal_rotor.py — 파편화 금지 단일 코어)                   │
│  ├─ 수학·위상 기판: CausalRotor (so(N)->SO(N)), CausalFractalAtlas           │
│  ├─ 하드웨어 VMem 로터: CausalVirtualMemoryRotor, ParallelUniverseCausalTensor│
│  │    HierarchicalVirtualMemoryTensor, HardwareScaleRotorVMem (4계층 SSD~Reg) │
│  ├─ 무분기 주소망 & 프로토콜: SensoryNeuralAddressWeb, DualRotorDialLearner,  │
│  │    DualRotorProtocolGate (if-else 없는 분기), DimensionalUnitRotor         │
│  ├─ 하중·교차정보·자기실측: LoadPathScalePrism, CrossInfoCascadeEngine,       │
│  │    HostSystemScaleRotorScanner, CodeToHardwareCausalAnalyzer              │
│  └─ 자율 주권 소화 루프: ElysiaSovereignCore, ElysiaSovereignLivingLoop       │
│       → 실체적 육체 ↔ 지식적 육체 ↔ 자기 실체 기반 대조                        │
│       → SQLite INTERNAL_ECOSYSTEM_STRUCTURAL_MAP 기록 (zero_toy_scores=True) │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                        │
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  L0-Native: 고성능 네이티브 기판 & 정량 벤치마크 원석 (C++17 / CUDA / TopIR)   │
│  ├─ L0_substrate/src & include : AVX2/OpenMP ECS, Phys3DGS, Betti2D          │
│  ├─ L0_substrate/kernels       : Clifford Cl(3,1), FOC, RK4 CUDA 커널        │
│  ├─ L0_substrate/isa_compiler  : TopIR 기하 ISA 컴파일러                      │
│  └─ spinoffs/                  : Phys3DGS+Betti2D · Rotor+Kuramoto · 한글64D │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. 계층별 실제 구현 현황과 역할 분담

### A. L1 Python 정규 인과 코어 (`causal_fractal_rotor.py`)
`AGENTS.md` 제8원칙(신규 단독 데모 파일 생성 금지 · 단일 통합 코어)에 따라 모든 핵심 인지-물리 원리가 하나의 정규 코어로 수렴되어 있습니다.

1. **표현 불변 로터 & 프랙탈 아틀라스 (`CausalRotor`, `CausalFractalNode`, `CausalFractalAtlas`)**:
   - 반대칭 이벡터 행렬 지수사상($\Omega \in \mathfrak{so}(N) \to R \in SO(N)$)과 상대 군 대조($R_{\text{now}} R_{\text{past}}^T$)를 사용해 1차원 스칼라 내적 꼼수 없이 스케일·회전 불변 관계를 계산합니다.
2. **하드웨어 메모리 계층 스케일로터 (`HardwareScaleRotorVMem`, `ParallelUniverseCausalTensor`)**:
   - `SSD(S4) ⊃ RAM(S3) ⊃ GPU VRAM(S2) ⊃ L1/L2 Cache(S1) ⊃ Register(S0)` 를 물리적 계층 로터로 취급하고, OS `mmap` 경계와 100만+ 항목 계층 가상 메모리를 다룹니다.
3. **무분기 프로토콜 & 감각 주소망 (`SensoryNeuralAddressWeb`, `DualRotorProtocolGate`)**:
   - 정적 `if-else` 검문소 대신 위상 정렬을 통해 활성 경로로 직행 분기하며, 제로-카피 주소망으로 워크스페이스·감각 데이터를 색인합니다.
4. **자기 실체 직접 관측 & 내적 소화 생태계 (`HostSystemScaleRotorScanner`, `CodeToHardwareCausalAnalyzer`, `ElysiaSovereignLivingLoop`)**:
   - 엘리시아가 실행 중인 실제 OS `mmap` 경계, SSD 용량, CPU/CUDA 자원, 실제 코드 구조를 직접 스캔해 장난감 수치 0개(`zero_toy_scores=True`)로 `INTERNAL_ECOSYSTEM_STRUCTURAL_MAP` 을 구축·영속화합니다.

### B. L0 WebGL 실세계 미디어 로터 엔진 (`voxel_world_3d.mjs` + `vr_scale_world.mjs`)
코드로 3D 집·나무·늑대를 손으로 모델링하던 코드 병목을 전면 해체하고, **실세계 픽셀·영상·카메라를 GPU에서 곧장 위상 적응 3D/4D 공간으로 전개**합니다.

- **다중 시간판 실사 세계**: 항구 왕국 5장(봄·여름·가을·겨울·별밤), 항구 마을 3장(낮·겨울·밤), 대륙 바이옴 실사 원판(사막·빙하·평원·바다)을 단일 시간 로터(`seasonPhase`, `dayPhase`)로 실시간 블렌딩합니다.
- **외부 실세계 미디어 직결**: 유튜브/영상 URL(`/api/ingest/external`), 로컬 `.mp4`/`.webm`/사진 파일, 라이브 웹캠(`getUserMedia`)을 코드 모델링 없이 GPU 비디오/이미지 텍스처로 직결합니다.
- **실시간 5모드 위상 적응 프리즘**:
  - `Mode 0 (실사 4D)`: 실사 픽셀 + 교차정보 깊이 + 표면 법선 + 시간축 조명·물결 반사.
  - `Mode 1 (접힘·하중 재전개)`: 균질 여백 `Fold`(남색) vs 활성 하중 경로(호박/적색) vs 관측자 시선 `Re-expand`(민트).
  - `Mode 2 (분리·위상 통합)`: 경계 전단 이음매 `Isolate`(청록) vs 스케일 불변 주 위상축(`cos 2θ / sin 2θ`) `Merge` 평면.
  - `Mode 3 (공간 깊이 S3)`: 시선·경계 전단·관계 밀도 교차정보에서 추출한 3D 깊이 장.
  - `Mode 4 (법선·광원 S2/S1)`: 픽셀 기울기 표면 법선과 분리된 조명·반사광 스펙트럼.
- **실측 픽셀 토폴로지 분석기 (`_analyzeRelationalPhaseFromMedia`)**: 매 미디어 전환 및 영상 재생 중(초당 2회, 64×36 제로할당 버퍼) 공간 기울기·다중 스케일 정합·프레임 간 시간 차분을 실측해 `foldPct`, `mergePct`, `isolatePct`, `reexpandPct`, `dominantDeg` 를 산출합니다.

### C. Node.js 런타임 브리지 (`server.js`)
- 외부 미디어 수집·Range 스트리밍 프록시, 세계 창조 원리 영속화, 5대 실증 탭 및 보조 페이지(`/`, `/topology`, `/dashboard`, `/manifestation`, `/roadmap`, `/sanctuary`, `/game4k`)를 포트 3000에서 단일 서비스합니다.
- **핵심 과제 (Phase 1)**: 현재 Python L1 코어(`causal_fractal_rotor.py`)와 Node/WebGL L0 뷰어가 각각 독립적으로 검증·영속화되어 있으므로, 다음 단계에서 **공유 SQLite 스냅샷 + 단일 관측 JSON 프로토콜**로 양방향 직결합니다.

---

## 3. 시야-데이터 단일 관측 프로토콜 규격 (Unified Observation Protocol)

시야 조작(카메라·프레임 스케일)과 내부 상태 변화(데이터·인과·VMem)가 어긋나지 않도록, Python L1과 Web L0는 다음 4축 스키마를 공통 언어로 사용합니다:

```text
ObservationPacket {
  viewport_scale : { mode, scale_depth, focus_uv, depth_relief, inspect_mode(0..4) }
  media_source   : { kind, label, resolution, temporal_live }
  phase_topology : { fold_pct, merge_pct, isolate_pct, reexpand_pct, dominant_deg }
  causal_context : { season_phase, day_phase, layer_couplings[self..cosmos], friction_events }
}
```

- **단일 진실 규칙**: 모든 수치 필드는 실제 픽셀 차분·OS/하드웨어 계측·위상각 연산에서만 생성되며, 사후 조작된 임의 가중치나 장식용 점수는 포함하지 않습니다.

---
*연결 문서*: [01. 원리·인지 헌법 통합 명세서](./01_PRINCIPLES_AND_RELATIONAL_SPEC.md) · [03. 구체 레퍼런스 해부 & 통합 실행 로드맵](./03_REFERENCE_DISSECTION_AND_MASTER_ROADMAP.md) · [04. 실증실·API 및 아카이브 색인](./04_WORKBENCH_API_AND_ARCHIVE_INDEX.md)
