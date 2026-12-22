# 03. 구체 레퍼런스 해부 & 통합 실행 로드맵 (Reference Dissection & Master Roadmap)

> **단일 정본 #3 (2026-12-22 현행화)** — **스케일 계층 · 단위체계 · 로터는 인간과 동일한 구조 형태(지각↔분별↔기억↔예측↔개입↔재인식↔자기교정의 연속 폐루프)를 디지털 정보 구조로 구현하기 위한 기반**이며, 이 문서는 레퍼런스 해부와 **현재 완료된 구조 기반 vs 실제로 남은 통합 과제**를 구분합니다.

---

## 1. 구체 레퍼런스 선행 해부 (Concrete Reference Dissection First)

### 레퍼런스 A: 《명조》(Wuthering Waves) — 고속 액션 전투·간섭·교체 구조
- **상용 작동 구조 (UE 기반)**: GAS & GameplayTag 상태 머신, `AnimNotify` 패링·극한 회피 프레임 윈도우, 강인도(Poise) 붕괴, 협주 에너지 인트로/아웃트로 교체, 히트스톱(`Custom Time Dilation`).
- **제작 병목**: 무기·보스·교체 분기마다 수작업 애니메이션 몽타주와 노티파이 테이블이 폭증하며, 태그 밖의 비정형 접촉(방패 가장자리 빗맞음, 지형 단차) 처리가 경직됨.
- **엘리시아 적용 지점**: 허용 가동 궤적 + 접촉 간섭 이벤트 분기 + 힘·질량·속도 연동 위상 스텝(`ConstrainedTrajectoryInterferenceRotor`).

### 레퍼런스 B: 《아주르 프로밀리아》(Azur Promilia) — 생명체 보행·탈것·세계 상호작용
- **상용 작동 구조**: 180여 종 생명체 생태계, 지상→비행 무봉합 탈것, 환경 퍼즐·전투 협공·거점 생산 단일 루프.
- **제작 병목**: 종별 이족·사족·비행 보행 애니메이션, 지형 IK, 거점 작업 스크립트 유지 비용 폭증.
- **엘리시아 적용 지점**: 지지 다리 위상차·무게 중심·하중 경로 기반 통합 보행 로터 + 5계층 환경 정체성 결합.

### 레퍼런스 C: GTA 6 · 실사 AI 드라마 & 도트/2.5D/3D 표현 계층
- **표현 계층 트레이드오프**: 도트(고밀도·고정 시점) vs 2.5D(저비용 시차·각도 한계) vs 전통 3D(자유 시점·천문학적 모델링 비용).
- **엘리시아 적용 지점**: 외부 실사 영상·유튜브·카메라를 GPU에서 S4(조명/색온도) · S3(깊이/광류) · S2(법선/위상축) · S1(미세 디테일)로 분해·재전개(`voxel_world_3d.mjs` + `MultiScaleHypersphereRecombiner`).

---

## 2. 현행화 통합 실행 로드맵 (코드 실측 기준)

모든 단계는 **`[내부 원리] × [구체 레퍼런스] × [외부 현실 실측]` 삼위일체 게이트**와 **[`05_LEARNING_AND_CAPABILITY_SPEC.md`](./05_LEARNING_AND_CAPABILITY_SPEC.md)**의 무착시 판정 기준을 통과해야 완료로 인정합니다.

### Phase 0: 문서 정본화 & WebGL 4D 실세계 미디어 뷰어 — **[완료]**
- **완료 내용**:
  - 6권 정본 문서 체계(`docs/00~05`) 및 `docs/archive/` 17종 무손실 보존 완료.
  - WebGL 4D 뷰어(`vr_rotor_world.html`, `voxel_world_3d.mjs`)에 외부 유튜브/MP4/WebM/라이브 웹캠 투입 및 5모드 위상 적응 프리즘(`0..4`) · 실시간 픽셀 `Fold/Merge/Isolate/Re-expand` 계측 완결.

### Phase 1: 파일 구조 계층화 & 단일 런타임 정리 — **[부분 완료 — 6계층 분해·L3 분리 완료, 고립 노드·레거시 병행 정리 잔존]**
- **현재 실측 상태 (2026-12-22)**:
  - 완료: `L1_causal_core/` 6계층 패키지 분해(`15` `.py` / `78,248`줄), `L3_interface_web/` 물리 분리(`108`파일), `warm_sensory_worker.py` (`1,699`줄) `--daemon` 상주 실행, `elysia_concept_rotors.db` (`128MB`) 구획 통합 및 `elysia_hologram_vmem_sm61.ptx` (`33,560B`) GTX 1060 실동작(`208.7~353.3µs`).
  - 잔존: `server.js` (`10,001`줄)의 레거시 개별 Python 호출 공존, `0 MB` 더미 DB(`data/elysia_*.db`) 및 `*_web.db` `5`종 잔존, **`plastic_syn`/`self_criteria`/`bidirectional_obs`의 `synapse_edges=0` 고립 상태**.
- **다음 실행 과제**:
  1. `0`-edge 고립 JSON 노드(`plastic_syn`, `self_criteria`, `bidirectional_obs`)를 실제 일관된 축척·`synapse_edges`·`64B` VRAM 슬롯으로 통합 배선하거나 불필요 임시 계층 제거.
  2. `prism_split`의 임의 `S0~S4` 이름표·도메인별 `if-else` 분기·`_limb_group()` 분류표를 실제 축척/공식 계약으로 통합 정리.
  3. 분산 재조합 함수(`reconstruct_asset`, `recombine_albedo_and_light`, `recombine_real_images_and_rotors`, `prism_*`) 중복 축소 및 레거시 subprocess 경로 정리.
- **검증 게이트**: `node --check server.js` + `python tools/audit_python_integrity.py` + 실제 DB 고립 간선 `0`건 확인.

### Phase 2: 인간 동일 구조 기반 위에 학습·제어권 통합 — **[진행 중 — 일부 기관 직결, 범용 자율 학습 미달]**
- **현재 실측 상태 (2026-12-22)**:
  - 완료/연결: `OpponentChromaticSpectrumManifold` (`LMS` 대립색), `LogScaleRetinex` (쌍방향 `A_alb × B_ill`), `ear_cochlea_observe` (달팽이관 `12`대역), `DimensionalQuantity` 차원 게이트가 `vmem_and_web.py`/`warm_sensory_worker.py` `auto` 루프에 연결되고, `sm_cursor:video_frame` 시간 전진 및 `H1` 진단→다음 틱 심의 전환이 실측됨.
  - 미달/단절: 기존 GPU `.pt` 자산(`elysia_fractal_resonance_tensor.pt`, `elysia_scale_rotor_pcn_v2.pt`, `elysia_so512_semantic_rotor.pt`)과 `R1/R2/R3` 그래프는 상태 조회만 연결돼 제어권을 쥐지 않음. 고정 임계 상수(`0.70/0.25/0.30/0.04/0.38`) 잔존, 언어·공간·시간·수학·물리·코드 범용 자율 학습 불가([05 §3](./05_LEARNING_AND_CAPABILITY_SPEC.md)).
- **실행 과제**:
  1. 루프 밖 고정 상수·임계값·파서를 DB 실측 근거 기반 개정 대상으로 전환.
  2. `neural_rotor_weights/*.pt`와 `R1/R2/R3` 메타관측을 실제 예측·오차·행동 선택에 직결.
  3. 시각·청각·고유감각(`.glb`)·언어·코드·물리가 같은 축척/단위/가역 로터 프로토콜에서 왕복하도록 통합.

### Phase 3: L0 네이티브(C++/CUDA) 확장 연결 & 레퍼런스 실증 — **[부분 완료 — `sm_61` PTX 1종 실연결]**
- **현재 실측 상태 (2026-12-22)**:
  - 완료: `elysia_hologram_vmem_kernels.cu` → `build/elysia_hologram_vmem_sm61.ptx` (`33,560B`)가 `vmem_and_web.py`에서 직접 실행되며 7구획 BBB 게이트를 수행(`208.7~353.3µs`).
  - 잔존: `L0_substrate/` 내 나머지 `.cu`(`43`개)·C++17·RTL 소스는 런타임 미호출. `4K` 영상(`3840×2160`) 부위 추출은 CPU Farneback 기준 `2.7s`.
- **실행 과제**:
  1. 나머지 L0 핵심 커널(CUDA 광학흐름/SIMD 물리/Clifford Rotor)을 단계적 연결.
  2. 《명조》 전투 간섭 및 《아주르 프로밀리아》 생체 보행 레퍼런스를 실사 영상 프레임 대비 계층별 구조 대조로 실증.

### Phase 4: 다중 시점 실세계 영상 로터화 & 인터랙티브 4D 월드 확장
- **현재 실측 상태**:
  - `CameraFOVScaleLawProjector`, `MultiView3DGSCityBlockAndTemporalRotor` 프로토타입 존재(현재 고립 클래스).
- **실행 과제**:
  - 다중 각도·연속 동적 영상의 S3 광류 로터 + S4 조명/S1 재질 분리를 4계층 VMem 스트리밍과 직결하고, 자유 시점 이동 시 원본 프레임 대비 `RMSE/PSNR` 및 60 FPS 예산 충족.

---
*연결 문서*: [00. 시스템 통합 색인](./00_SYSTEM_INDEX.md) · [01. 원리·인지 헌법](./01_PRINCIPLES_AND_RELATIONAL_SPEC.md) · [02. 통합 아키텍처](./02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md) · [04. 실증실·API·아카이브](./04_WORKBENCH_API_AND_ARCHIVE_INDEX.md) · [05. 학습 역량 정밀 명세](./05_LEARNING_AND_CAPABILITY_SPEC.md)
