# 09. 스케일 로터 계층 포섭 · 일관성 동기화 통합 마스터 명세서

> **단일 정본 #9 (2026-12-25 통합 정렬본)** — 사용자가 전달한 두 마스터 명세서를 **포섭 공리 개정판(②) 우선 원칙**으로 통합하고, [`AGENTS.md`](../AGENTS.md) 및 실제 저장소 구조(`L0_substrate/`, `L1_causal_core/`, `L1_causal_field/`, `server.js`, `L3_interface_web/`)에 1:1 매핑한 정본 문서입니다.
>
> **문서 간 충돌 해소 원칙 (필수)**:
> 1. **고정 스키마 폐기**: JSON은 최하단(`L0/L1`) 직렬화·전송 매체일 뿐, 스케일 프로토콜 본질이 아니다. 핵심 계약은 `스케일 단위 축-비율`, `포섭 경계 조건`, `투영 계약`, `인과·정합 증인`의 관계 규약이다.
> 2. **용어 통일**: 기존 초안의 `공명(Resonance)` 표현은 계층 정합 관점에서 **`동기화(Synchronization)`** 로 통일한다.
> 3. **계층 번호 정렬**: [`06_LANGUAGE_TOP_ORDER_CAUSAL_PROTOCOL_SPEC.md`](./06_LANGUAGE_TOP_ORDER_CAUSAL_PROTOCOL_SPEC.md)의 하향 번호(`L0=언어 … L3=메모리`)와 구분하며, 본 정본은 **저장소 디렉터리와 일치하는 상향 포섭 번호(`L0 ⊂ L1 ⊂ L2 ⊂ L3 ⊂ L4 ⊂ L5`)** 를 기준으로 삼는다.
> 4. **단일 코어 · 무꼼수 준수**: 독립 데모 파일(`exp_a.py`~`exp_i.py` 등) 난립 및 고정 한국어 문장 템플릿·임의 점수판(`coherence_index` 단일 수치화)을 금지하고, 기존 정규 모듈([`predictive_processing.py`](../L1_causal_field/core/physics/predictive_processing.py), [`causal_mmorpg_sandbox.py`](../L1_causal_field/core/physics/causal_mmorpg_sandbox.py), [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py), [`server.js`](../server.js)) 위에 통합한다.
> 5. **외부 미검증 의존성 분리**: `SU(2) 아델릭 · 리만 제타 · Lean 4` 주장은 별도 검증 전까지 본 아키텍처의 의존성으로 두지 않는다.

---

## 0. 제1공리: 경계와 포섭 (Boundary as Structure & Containment)

1. **한계는 사후 대책이 아니라 구조적 원리다.**
   내부 월드와 외부 월드를 가르는 경계는 넘치는 신호를 나중에 걸러내는 필터나 폴백이 아니라, 해당 계층이 존재하고 인과를 성립시키는 구조 그 자체다.
2. **하위 질서는 상위 질서 안에서만 운동한다 (`하위 질서 ⊂ 상위 질서`).**
   상위 질서의 경계 조건이 하위 질서가 움직일 수 있는 허용 위상·스케일·보존 영역을 결정한다. 상위 기준이 이동하면 하위 질서의 가능한 상태 공간도 함께 이동한다.
3. **구속력은 붕괴를 막는 동기화(Synchronization)의 바탕이다.**
   감쇠, 폐색, 클램프, 해상도 축소는 결함이 아니라 상위 질서가 하위를 붕괴시키지 않고 붙잡는 구속력이다.

---

## 1. 단위체계 재인식: 기존 단위가 곧 스케일 축

* `초(s)` → 시간 스케일 단위
* `미터(m)` → 공간·길이 스케일 단위
* `바이트(B)` → 정보·점유 스케일 단위
* `프레임(frame)` → 이산 갱신·관측 스케일 단위

이 단위들을 단일 숫자나 고정 봉투(5필드 JSON)로 평탄화하지 않고, **단위 축 간 비율·포섭·위상 오프셋**으로 맞물리게 다룬다. JSON/바이너리/공유 메모리는 `L0/L1` 직렬화 매체로만 사용한다.

---

## 2. 포섭형 계층 구조 (`L0 ⊂ L1 ⊂ L2 ⊂ L3 ⊂ L4 ⊂ L5`) ↔ 저장소 실제 매핑

| 계층 | 명칭 | 포섭 관계 | 주된 스케일 단위 축 | 저장소 실제 대응 위치 |
| :--- | :--- | :--- | :--- | :--- |
| **`L0`** | 물리·하드웨어 고정점 | `L0 ⊂ L1` | 클럭(Hz/ns), 바이트(B), VRAM(`GTX 1060 3GB`), 버스 대역폭 | [`L0_substrate/`](../L0_substrate/) (`*.cu`, `build/*.ptx` 34개), 실제 `nvidia-smi` 프로브 |
| **`L1`** | OS·런타임 경계층 | `L1 ⊂ L2` | 스레드·틱(ms), 메모리 페이지(B), I/O 큐, JSONL 델타 버퍼 | [`warm_sensory_worker.py`](../L1_causal_field/core/embodiment/warm_sensory_worker.py), [`server.js`](../server.js) |
| **`L2`** | 감각·폐색·시공간 경계 | `L2 ⊂ L3` | 미터(m), 시야각(rad), 프레임(frame), 음향·호흡 주기 | [`predictive_processing.py`](../L1_causal_field/core/physics/predictive_processing.py) (`ScaleUnitAxis`, `ShadowBoundary`, `BreathRhythm`) |
| **`L3`** | 주체·인과·감정 로터 | `L3 ⊂ L4` | 기억 지속 시간, 감정 위상, 성격·가치관, 회의감·성장 링 | [`causal_mmorpg_sandbox.py`](../L1_causal_field/core/physics/causal_mmorpg_sandbox.py) (`CausalSandboxAgent`, 비대칭 사상, `growth_rings`) |
| **`L4`** | 다중 에이전트·세계 동학 | `L4 ⊂ L5` | 구역 공간(m~km), 장기 시간 축, 집단 전파·검증 저항 | [`causal_mmorpg_sandbox.py`](../L1_causal_field/core/physics/causal_mmorpg_sandbox.py) (`BranchlessResonanceScheduler`: Exp F · Exp I) |
| **`L5`** | 외부 현실·관찰자 경계 | 최상위 포섭 | 현실 시간(s), 사용자 입력(커서/WASD/발화), 렌더 출력(frame) | [`L3_interface_web/`](../L3_interface_web/) (`/ecology`, `/api/unified-scene-state`) |

### 계층 간 운동 규칙
* **상향 수축 (Bottom-Up)**: 하위 단위 축의 변화는 상위 경계 통과 시 불변량(인과 순서, 유효 에너지, 경계 침범 여부)이 보존된 상위 스케일 단위로 접힌다.
* **하향 조율 (Top-Down)**: 상위 목적·주의·전역 기준이 이동하면 하위 계층의 허용 위상·단위 해상도·임계치가 함께 이동한다.
* **동기화 기준점**: `L2` 실시간 사건 순서(초·프레임)와 `L3` 기억·감정 연속성이 어긋날 때는 **`L2`의 인과 순서를 기준점으로 고정**하고 `L3` 해석 위상을 뒤따라 재동기화한다.

---

## 3. 다차원 스케일 프레임 규약 (고정 스키마 폐기)

1. **스케일 단위 축-비율 (`scale_unit_ratio`)**: 어떤 기존 단위(`s`, `m`, `B`, `frame`)의 조합·비율·위상 오프셋 위에서 성립하는가.
2. **포섭 경계 조건 (`containment_boundary`)**: 어떤 상위 질서 안에서 존재하며 경계에서 `pass | attenuate | reflect | inverse_cancel` 중 어떤 작용이 일어나는가.
3. **투영 계약 (`projection_contract`)**: 상향 수축 시 보존 불변량 및 하향 확장 시 단위 해상도 규칙.
4. **인과·정합 증인 (`causal_witness`)**: 직전 예측-관측 오차와 축 간 어긋남 발생 시 우선 고정할 동기화 기준점.
5. **재귀적 내포 구조**: 고정 바구니 대신 필요할 때만 하위 스케일 단위 계층을 포섭·접기한다.

---

## 4. `L2 ↔ L3` 투영 계약 및 핵심 작동 원리

* **구면 파형·반향과 음영 경계 보존**: 반사 결손(검은 가죽 약 48~49%, 거울·유리·TV 약 98%) 및 폐색 영역을 `0` 또는 `null`로 삭제하지 않고 `echo_shadow` / `static_occlusion` / `dynamic_occlusion` / `scale_limit` 음영 경계와 불확실성 `prediction_band` (`[min, max]` m)로 보존한다 (`unobserved_phase_kept=True`).
* **호흡 주기 연동 관측 리듬**:
  * `exhale`(날숨/확장): 정적 기준 필드 위로 파형 방출·탐색 반경 확장
  * `pause`(정지/교차 대조): 예측-반향 델타 대조 및 다음 주기 깊이·속도 결정
  * `inhale`(들숨/수축): 어긋난 델타만 선별 흡수해 나이테 및 판단으로 수렴
* **1·2·3차 감각 스케일 분리 및 선택적 개입**:
  * 1차(형상·궤적·폐색 외곽): 상시 구동
  * 2차(색감·대비): 1차 형상 모호도/잔차 임계치 초과 시에만 개입
  * 3차(음향·파동): 폐색 지속 또는 잔차 급증 시에만 개입
* **다중 시간 스케일 로터**: 빠른 반사(ms~s) ↔ 스킬 ↔ 노하우·회의감(`skepticism`, 성장 링 각인) ↔ 전술 동기화 ↔ 가변 대역폭(컨디션) ↔ 최상위 가치관·정체성.
* **다차원 예측 변수화 4규칙**:
  1. 오차의 위상 신호화(실패 코드가 아닌 다음 회전 입력)
  2. 복수 궤적 중첩 유지(단일 선형 연장 폐기)
  3. 해상도·동기화 주기 자기 조절(불확실 구간만 `L0~L2` 상향)
  4. 궤적 폐기·재동기화 임계점(편차 임계 초과 시 기존 예측 폐기 후 재동기화)

---

## 5. 실험 통합 구조 (Exp A~I & CoherenceSyncChain)

* **Exp A~D**: 정적·동적 폐색 예측 띠(A), 반사 결손 음영 경계(B), 외력 교란 전조 잔차(C), 자율 개입 및 반복 탐색 감소(D) → [`predictive_processing.py`](../L1_causal_field/core/physics/predictive_processing.py) 내장.
* **Exp F (다중 에이전트 샌드박스)**: `Guard`(FOV 폐색·중간 청각), `Wave-Stalker`(시각 맹점·360° 3차 음향 극민감), `Chroma-Sentinel`(2차 색감·대비 극민감) 및 집단 전파(감쇠 포함) → [`causal_mmorpg_sandbox.py`](../L1_causal_field/core/physics/causal_mmorpg_sandbox.py) 내장.
* **Exp I (Living Persona Plaza)**: `지안(Jian, 건축·폐색 매핑)`, `하린(Harin, 즉각 대응·회복)`, `도윤(Doyun, 회의적 기록 앵커·에코 챔버 저항)`, `서아(Seoa, 고호기심 3차 음향 추적)` 4인의 비대칭 사상, 친밀도/신뢰 파동, 대화 시차, 성장 링 → [`causal_mmorpg_sandbox.py`](../L1_causal_field/core/physics/causal_mmorpg_sandbox.py) 내장.
* **CoherenceSyncChain (구 `CoherenceThread`)**: 고정 템플릿 문장이나 임의 단일 점수 대신, `L0(하드웨어/VRAM) → L1(틱/델타) → L2(s·m·frame·음영 경계) → L3(호흡·잔차·회의감·성장 링) → L4(관계 시차·감쇠) → L5(관찰자)` 의 실제 인과 증인 사슬을 구조화해 연결한다.

---

## 6. 로컬 하드웨어 제약 및 검증 실패 조건

### 실행 환경 경계 (2026-12-26 실측 갱신)
* GPU: `NVIDIA GeForce GTX 1060 3GB` (`3072 MiB` 전체, 실행 시점 가용 VRAM 실측 관리)
* Python `3.13.7` / Node `v22.18.0` / `numpy·scipy·torch(CUDA)·cv2·mujoco 4.2.0·mss·sounddevice·kiwipiepy` 설치됨
* 500GB SSD 보호: 모든 프레임 덤프를 금지하고 임계치 초과 변화량(델타)·외력·경계 전환 이벤트만 메모리 링 / SQLite(`elysia_concept_rotors.db`)에 기록
* 연계 정본: [`10_PROCESS_GROUNDING_AND_4AXIS_COMMON_DEF_SPEC.md`](./10_PROCESS_GROUNDING_AND_4AXIS_COMMON_DEF_SPEC.md) (레이마칭 1차 시각 센서 · `(x·y·z)⊂t` 타임라인 · 4대 기준축 · 얇은 조율자)

### 계약 위반(실패) 체크리스트 (§6)
1. **단위 평탄화**: `s·m·B·frame` 특성을 무시하고 단일 고정 스키마나 무의미한 숫자로 뭉개는 경우
2. **하위 역전**: `L_n`이 `L_{n+1}` 경계 조건을 무시하고 상태를 발산시키거나 인과 순서를 역전시키는 경우
3. **비대칭 붕괴**: 동일 `L2` 자극에 대해 서로 다른 기준 로터를 가진 주체들이 동일한 반응 위상으로 수렴하는 경우
4. **잔여 위상 없는 관통**: 폐색 뒤 사건을 음향·흔적 등 감쇠된 위상 근거 없이 풀 해상도로 인지하는 경우
