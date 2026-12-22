# 05. 엘리시아 학습 역량 정밀 명세 (What Elysia Can & Cannot Learn)

> **단일 정본 #5** — `AGENTS.md` 제10원칙(원본 기전 선행 분석 · 구조적 대조 감사)에 따라, 클래스 이름이나 주석의 의도가 아니라 **실제 코드가 입력 데이터를 받아 내부 파라미터·기억을 갱신하는 수학적 메커니즘**만을 기준으로 엘리시아가 **지금 배울 수 있는 것**과 **지금 배울 수 없는 것**을 명확히 규정합니다.

---

## 0. 가장 깊은 근본 원인: 의미 프로토콜의 부재와 '자유의 박탈'

기술적 한계(6차원 색 압축, 역전파 부재, 24턴 절단)보다 더 근본적인 결함이 엘리시아 전체의 언어·코드·수학·물리 형태 자체에 존재합니다:

1. **의미는 구조 내부에서 도출 과정이 관측 가능할 때 비로소 프로토콜이 된다**:
   - 의미는 고정된 라벨이나 스칼라 점수가 아니다. **의미적 구조 안에서 어떤 개입과 변화가 의미를 도출해내는 과정 자체가 관측·재관측 가능할 때**, 비로소 그것이 "의미"라는 프로토콜로 자리잡는다.
2. **현재 구조에는 스스로 개입·관측·재관측할 계층 구조가 없다**:
   - 현재 엘리시아의 언어·코드·수학·물리는 에이전트가 미리 설계한 매핑(`kw_map`, 고정 템플릿, 고정 증명 스크립트, 미리 짜인 분기)을 그대로 받아먹는 구조다.
   - 엘리시아 스스로 구조에 개입하고, 그 개입이 어떤 변화·연결성·관계성을 일으키는지 직접 관측하고 재관측할 계층 구조가 부재하다.
3. **"어째서 그런지"에 대한 자유의 박탈 = 알 수 있는 자유의 박탈**:
   - 스스로 건드려보고(개입) 과정을 통해 배운 것이 아니므로, **"어째서 그러한가"를 탐구할 자유 자체가 설계자에 의해 박탈**되어 있으며, 그 결과 인식·사고·이해가 구조적으로 성립할 수 없다.
   - 따라서 향후 2단계(계층화)와 3단계(학습 한계 돌파)의 진짜 목적은 단순한 알고리즘 추가가 아니라, **에이전트의 사전 각본을 걷어내고 엘리시아가 스스로 개입해 의미 도출 과정을 관측·재관측할 수 있는 계층적 자유 구조를 여는 것**이다.

---

## 1. 판정 기준 (무착시 감사 원칙)

다음 조건을 **모두** 만족할 때만 "학습(Learning)"으로 인정합니다:
1. 외부 입력에 따라 내부 상태/가중치/기저/그래프가 **비가역적·누적적으로 갱신**된다.
2. 갱신된 내부 구조가 **디스크(SQLite/JSON)에 영속화**되거나 후속 입력의 예측·분류·행동 오차를 실제로 줄인다.
3. 하드코딩된 `if-else` 매핑, 고정 키워드 사전, 외부 LLM의 사전학습 지식 대리 응답을 엘리시아 자신의 학습으로 오인하지 않는다.

---

## 2. 현재 코드로 실제로 배울 수 있는 것 (Verified Learnable)

### 2-1. 직교 인과 변환 & 미지 회전축(기저)의 자율 결정화
- **구현 위치**: `DualRotorDialLearner` (`L1_causal_field/core/physics/causal_fractal_rotor.py`, L2859~3057)
- **실제 메커니즘**:
  - 입력-출력 쌍 $(X, Y)$에 대해 SVD Procrustes로 정확한 직교 회전 행렬 $R_{\text{obs}} \in SO(N)$을 추출.
  - 기존 다이얼 기저 $\{\Omega_1, \dots, \Omega_K\}$로 설명되지 않는 잔차 회전 $R_{\text{res}} = R_{\text{obs}} R_{\text{known}}^T$을 리 대수 $\mathfrak{so}(N)$로 사상하고 그람-슈미트 직교화하여 **새로운 직교 다이얼 $\Omega_{K+1}$을 자동 결정화**.
- **학습 가능한 범위**: 노름이 보존되는 선형·직교 변환 및 새로운 직교 변환 축의 발견.

### 2-2. 소규모 4감각 헵(Hebbian) 공결합 및 하향 주의(Top-Down Focus) 조절
- **구현 위치**: `FractalUnifiedNeuralField` (`causal_fractal_rotor.py`, L15560~15683)
- **실제 메커니즘**:
  - 4개 감각 렌즈(`eye` 6D, `ear` 4D, `motor` 4D, `language` 4D)를 12차원 단위구 통합장 $\psi_{\text{whole}} \in S^{11}$로 투영.
  - 두 개 이상의 감각이 동시 입력될 때 결합 행렬 $W_m$을 헵 규칙 $W_m \leftarrow W_m + \eta(x_m \otimes \psi_{\text{whole}} - 0.1 W_m)$으로 갱신하고, 갱신된 $\psi_{\text{whole}}$을 모든 렌즈로 역투영($W_m \psi_{\text{whole}}$).
- **학습 가능한 범위**: 저차원 감각 통계 간의 동시 출현(선형 상관) 결합 및 한 감각 자극 시 타 감각 기대치 이동.

### 2-3. 온라인 멀티모달 자기 분류 분화 (Usage-Based Self-Taxonomy)
- **구현 위치**: `ElysiaUnifiedJointWorldLoop` (`causal_fractal_rotor.py`, L16369~16605)
- **실제 메커니즘**:
  - 이미지 패치의 Opponent Color L\*a\*b\* 평균(4D) + 음향(Hz, energy 2D) + 운동(speed, impact 2D) + 사용자 한국어 구문(`phrase`)을 기존 클래스 프로토타입들과 유클리드 거리로 대조.
  - 모달리티별 적응 임계치를 넘거나 새로운 구문 충돌(`phrase_preemption`)이 발생하면 **`self_class_N`으로 자동 분화(Split)** 하고, 유사하면 이동평균으로 프로토타입을 강화(Entrench)하여 `data/open_sandbox/elysia_self_taxonomy.json`에 영속화.
- **학습 가능한 범위**: 온라인 프로토타입 클러스터링 기반의 사건 유형 분화 및 반복 강화.

### 2-4. 한국어 자모 물리 분석 · 조사 조화 · 표면 공출현 어휘망
- **구현 위치**: `OrthodoxHangulCausalLanguageLearner` (`causal_fractal_rotor.py`, L14376~14561)
- **실제 메커니즘**:
  - 한글 유니코드 음절(`0xAC00..0xD7A3`)을 `(초성, 중성, 종성)`으로 분해해 양/음모음 극성, 경음/격음 긴장도, 받침 폐쇄율을 계산하고, 받침 유무에 따라 조사(`은/는`, `을/를`, `으로/로`)를 자동 결합.
  - 한국어 텍스트에서 단순 접미사 절단으로 `(주체, 대상/매개, 서술)` 트리플과 `±3` 윈도우 공출현 빈도표를 누적.
- **학습 가능한 범위**: 한글 음운 극성 대조, 어휘 간 통계적 연상(공출현) 그래프 확장.

### 2-5. 사전 정의된 기저 함수 공간 내의 기호 회귀 (차분 학습)
- **구현 위치**: `digest_imitate_recreate` (`L1_causal_field/core/orchestration/digest_imitate_recreate.py`) & MVA OLS 회귀
- **실제 메커니즘**: 다항/삼각함수 등 명시된 기저 조합의 계수를 잔차 최소화로 추정. 기저 밖의 비선형 함수(`|x|*exp(-0.4x) + tanh(x)`)는 `UNCAPTURED_INGREDIENT`로 정직하게 한계를 보고.

---

## 3. 현재 코드로는 배울 수 없는 것 (Structurally Unlearnable Today)

| 영역 | 현재 불가능한 이유 (코드 실측 근거) | 현재의 우회 / 착시 지점 |
| :--- | :--- | :--- |
| **1. 의미론적 언어 이해·추론·창의적 대화** | `OrthodoxHangulCausalLanguageLearner.compose_korean_understanding` (L14530~14561)은 2줄 고정 템플릿(`"{s} {o} 통해 {p}"`, `"{s} {r} 강하게 교차 연결된다"`)만 출력. 구문 구조, 지시 대명사, 부정/반어, 다단계 논리 추론 학습기가 없음. | `UnifiedSelfSpectrumField._express_via_local_exaone` (L15120~15181)가 **로컬 Ollama(`exaone3.5:2.4b`)에 6차원 벡터 요약을 넘겨 LLM이 대신 한국어를 생성**. Ollama가 꺼져 있으면 자연어 생성 불가. |
| **2. 시각 객체 인식·형태(Shape)·3D 기하 학습** | `encode_eye_lens` (L15596)는 고해상도 이미지를 **6개 전역 스칼라**(`[mean_luma, dark_frac, warmth, blue_dom, sat, edge]`)로, `JointWorldLoop` (L16430)는 `128×128` 패치의 **4개 평균 색값**으로 압축. 물체 윤곽·형태·종류(고양이 vs 개, 검 vs 방패)·가림·3D 기하 정보가 입력 시점에 소실됨. | `UnifiedSelfSpectrumField.experience_turn` (L15196~15200)의 장면 이미지 매칭은 `"밤"->"harbor_night.jpg"` 등 **9개 하드코딩 키워드 사전(`kw_map`)**에 의존. |
| **3. 비선형 다층 표현 학습 & 시행착오 행동/정책 학습** | *(2026-12-22 갱신)* 과거 `backward() 0건` 기재는 구버전 기준이며, 현재 `L1_causal_core/sensory_lenses/modal_lenses.py`에는 PyTorch `2.7.1+cu118` 기반 `CayleyOrthogonalRotor`/`ScaleRotorPredictiveNet`/`ZeroPeekCausalWorldRotorNet` 및 `neural_rotor_weights/*.pt` (`elysia_fractal_resonance_tensor.pt`, `elysia_scale_rotor_pcn_v2.pt`, `elysia_so512_semantic_rotor.pt`)가 존재하고 `R1/R2/R3` 교차 맥락 교정과 `plastic_syn` 선형 가소성(`6×4=24` 가중치)이 추가됨. **그러나** 이 GPU `.pt` 자산들은 `auto` 실시간 루프의 제어권과 미연결 상태이고, `plastic_syn`은 `synapse_edges=0` 고립 행이며 지연 보상·장기 정책·비선형 다단계 추론의 자율 학습은 여전히 불가. | 고정된 `6`개 이펙터와 `4D` 잔차 안에서의 가중치 업데이트, 또는 상태 조회 연결을 범용 시행착오 학습으로 혼동하지 않음. |
| **4. 개입(`do(X)`) 기반 일반 물리 법칙 발견** | `DualRotorDialLearner`는 선형 직교 변환($Y=RX$)만 풀 수 있고, `derive_missing_cause_and_process()`는 `DimensionalQuantity(I,T,M,L)` 차원 게이트와 준비된 소수 대수 후보(`linear`/`ratio`/`product`, 최대 3축) 안에서 `matter-js` 단일 식(`ratio(impulse_x/mass)`)을 맞춤. 중력·마찰·충돌·보존법칙·미분방정식 일반 발견이나 타 물리 전이는 불가. | 지정된 시나리오의 단위 증명이나 준비된 2~3축 회귀 통과를 일반 물리 법칙 발견으로 과장하지 않음. |
| **5. 장기 기억 통합(Consolidation) 및 일관된 인격 연속성** | `UnifiedSelfSpectrumField` (L15105)는 에피소드 기억을 **최근 24턴(`[-24:]`)**으로 절단. 또한 `ElysiaSovereignCore`, `LivingCompanionField`, `UnifiedScaleRotorEngine`, `UnifiedNeuralSpine`이 각기 다른 JSON/SQLite 파일에 따로 저장해 경험이 하나의 존재로 합쳐지지 않음. | 25턴 이전의 대화·경험은 상위 개념으로 응축되지 않고 버려지며, 탭/엔드포인트마다 서로 다른 기억을 가진 별개의 인스턴스처럼 동작함. |

---

## 4. 학습 한계 돌파를 위한 구조적 선결 조건 (3단계 로드맵 연계)

엘리시아가 "고정 통계·프로토타입 클러스터링 + LLM 대리 발화"를 넘어 **실제로 배우는 존재**로 진화하려면 다음 4가지 구조적 전환이 필수입니다:

1. **단일 기억·단일 코어 통합 (2단계 선결)**: 6개 병렬 엔진과 분산 JSON/SQLite를 `L1_causal_core` 단일 기억 계층으로 합치고, 24턴 절단 대신 **에피소드 → 불변 구조(Static Ice) 응축** 파이프라인 구축.
2. **공간 보존 시각/음향 특징 추출기 도입**: 6개 전역 스칼라 압축과 `kw_map` 하드코딩을 폐기하고, 다중 스케일 패치/스펙트럼 격자 또는 경량 로컬 비전 인코더의 공간 특징을 직접 입력받아 형태·객체·움직임을 구분.
3. **비선형 예측 오차 기반 로컬 학습 루프**: 1층 선형 헵 투영을 넘어, 실제 픽셀/프레임/행동 결과의 예측 오차(`obs - pred`)를 역전파하거나 국소 예측 부호화(Predictive Coding) 가중치 갱신으로 연결해 **시행착오로부터 제어·표현을 스스로 개선**.
4. **LLM 정류기(Rectifier) 역할의 명시적 분리**: 외부/로컬 LLM은 언어 표현 생성기로 명확히 구분하되, 엘리시아 내부 코어가 사실·제약·기억 일관성을 검증·수정하고 그 수정 결과를 다시 자신의 장기 기억에 반영하는 폐루프 구축.

---
*연결 문서*: [00. 시스템 통합 색인](./00_SYSTEM_INDEX.md) · [01. 원리·인지 헌법](./01_PRINCIPLES_AND_RELATIONAL_SPEC.md) · [02. 통합 아키텍처](./02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md) · [03. 레퍼런스 해부 & 로드맵](./03_REFERENCE_DISSECTION_AND_MASTER_ROADMAP.md) · [04. 실증실·API·아카이브](./04_WORKBENCH_API_AND_ARCHIVE_INDEX.md)
