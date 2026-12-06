# 03. 구체 레퍼런스 해부 & 통합 실행 로드맵 (Reference Dissection & Master Roadmap)

> **단일 정본 #3** — 실제 상용 게임·영상·렌더링 체계의 작동 구조와 병목을 선행 해부한 뒤, **현재 저장소에서 이미 프로토타입 구현된 범위**와 **실제 시스템 통합을 위해 남은 과제**를 구분한 현행화 로드맵을 제시합니다.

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

### Phase 1: 파일 구조 계층화 & 단일 런타임 정리 — **[진행 예정 · 최우선]**
- **현재 실측 상태**:
  - `UnifiedObservationProtocolBridge`와 `causal_fractal_rotor.py --daemon`은 이미 구현·연결되어 있음.
  - 그러나 `causal_fractal_rotor.py`가 **16,700줄 단일 모놀리스**(55클래스 중 46개 미연결/증명용)로 비대화되었고, `server.js`가 **23개 레거시 Python 스크립트**를 병렬 스폰하며, 웹 UI가 `L0_substrate/`에 섞여 있음.
- **실행 과제**:
  1. `L1_causal_field/core/` 빈 폴더(`meta`, `sovereignty`)·중복 폴더(`embodied`/`embodiment`, `layer_0..3`) 및 레거시 병렬 코어 정리.
  2. `causal_fractal_rotor.py`를 `L1_causal_core/` 하위 5계층 패키지 + `proofs/`로 계층 분해 (기존 import 호환 유지).
  3. `L3_interface_web/` 웹 UI를 `L3_interface_web/`으로 분리하고 `server.js` 라우트 정리.
- **검증 게이트**: `npm run verify` + `python tests/python/test_core_pipeline.py` + `python tools/audit_python_integrity.py` 전부 통과.

### Phase 2: 학습 한계 돌파 — 공간 특징 · 비선형 학습 · 장기 기억 통합
- **현재 실측 상태**:
  - `ConstrainedTrajectoryInterferenceRotor`, `FractalUnifiedNeuralField`, `ElysiaUnifiedJointWorldLoop` 프로토타입은 구현되었으나, 입력이 6개 전역 색/엣지 스칼라로 압축되고 역전파/신용할당 학습이 없으며 기억이 24턴으로 절단됨(`docs/05` 참조).
- **실행 과제**:
  1. `kw_map` 하드코딩 및 6D 전역 평균 압축 폐기 → 공간 보존 패치/스펙트럼 특징 추출기로 전환.
  2. 24턴 JSON 절단 폐기 → 단일 SQLite 기억 계층 + 에피소드 → 불변 구조(Static Ice) 장기 통합 파이프라인 구현.
  3. 예측 오차(`obs - pred`) 기반의 실제 가중치 갱신 루프 구축(단순 1층 선형 헵 투영 돌파).
- **검증 게이트**: 미지 시각/행동 입력에서 반복 경험에 따른 실제 예측 오차 감소 곡선 및 100턴+ 기억 유지 검증.

### Phase 3: L0 네이티브(C++/CUDA) ↔ L1 Python 실연결 & 레퍼런스 실증
- **현재 실측 상태**:
  - `L0_substrate/`의 C++17 AVX2·Phys3DGS·Betti2D·CUDA 커널은 독립 테스트만 통과하며 Python L1에서 런타임 호출 0건.
- **실행 과제**:
  1. CMake/pybind11 또는 `ctypes` 공유 라이브러리(`.dll`/`.pyd`) 빌드로 `L0_substrate` 핵심 커널(SIMD 물리·Betti2D·Clifford Rotor)을 `L1_causal_core`에서 직접 호출.
  2. 《명조》 전투 간섭 및 《아주르 프로밀리아》 생체 보행 레퍼런스를 실사 영상 프레임 대비 픽셀·관절 잔차로 정량 대조.
  3. 로컬 LLM(`exaone3.5:2.4b`) 출력에 대한 엘리시아 위상 정류기(Rectifier) 일관성 벤치마크.

### Phase 4: 다중 시점 실세계 영상 로터화 & 인터랙티브 4D 월드 확장
- **현재 실측 상태**:
  - `CameraFOVScaleLawProjector`, `MultiView3DGSCityBlockAndTemporalRotor` 프로토타입 존재(현재 고립 클래스).
- **실행 과제**:
  - 다중 각도·연속 동적 영상의 S3 광류 로터 + S4 조명/S1 재질 분리를 4계층 VMem 스트리밍과 직결하고, 자유 시점 이동 시 원본 프레임 대비 `RMSE/PSNR` 및 60 FPS 예산 충족.

---
*연결 문서*: [00. 시스템 통합 색인](./00_SYSTEM_INDEX.md) · [01. 원리·인지 헌법](./01_PRINCIPLES_AND_RELATIONAL_SPEC.md) · [02. 통합 아키텍처](./02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md) · [04. 실증실·API·아카이브](./04_WORKBENCH_API_AND_ARCHIVE_INDEX.md) · [05. 학습 역량 정밀 명세](./05_LEARNING_AND_CAPABILITY_SPEC.md)
