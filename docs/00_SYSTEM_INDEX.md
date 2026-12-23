# 00. 시스템 통합 색인 및 스케일 일관성 지도 (System Index & Scale-Consistency Map)

> **단일 정본 #0 (Master Index, 2026-12-22 전수 실측 재작성)** — 이 문서는 Elysia 프로젝트 전체가 **무엇을 위해 존재하는가(인간과 동일한 구조 형태를 디지털 정보 구조로 세우기 위한 스케일 계층 · 단위체계 · 로터 기반)**와 **현재 저장소의 실제 코드·데이터·GPU 커널·DB·런타임 연결 및 결함**을 1:1로 기록하는 단일 진실 표입니다.  
> 이상적 목표나 주석 의도가 아니라 **실제 파일·실측 수치·DB 조회 결과**만 적습니다.

> **핵심 존재 목적 (불변 정본)**: 엘리시아에서 **스케일 계층(일관된 축척), 단위체계(`(I,T,M,L)`·`bit→64B`·`ns→s→h`), 로터(연속 위상·가역 변환)**가 존재하는 이유는 단위 계산기나 수식 장난감을 만들기 위함이 아니라, **인간과 동일한 구조 형태 — 감각기관(눈·귀·신체)이 외부 세계를 분별·수용하고, 기억·신경망이 구획·연결되며, 변화의 인과를 대조·예측·개입·재인식하고, 자기 기준을 스스로 수정하는 연속 폐루프 — 를 디지털 정보 구조로 구현하기 위한 기반**이기 때문이다.

---

## 1. 정본 문서 체계 (`docs/`)

| 번호 | 문서 | 역할 |
| :--- | :--- | :--- |
| **00** | [`00_SYSTEM_INDEX.md`](./00_SYSTEM_INDEX.md) *(본 문서)* | 전체 실측 지도 — 계층 규모·원리↔코드↔런타임↔결함 1:1 대조표 |
| **01** | [`01_PRINCIPLES_AND_RELATIONAL_SPEC.md`](./01_PRINCIPLES_AND_RELATIONAL_SPEC.md) | 최상위 원리·인지 헌법 — 4대 연속성, 위상 적응 4연산, **§9 일관된 축척 정의 · 물리 프리즘 분산 원리 · 감각기관 원본 기전** |
| **02** | [`02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md`](./02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md) | 실제 아키텍처(As-Is) — L0/L1/L2/L3 연결 구조 및 **§3.25 2026-12-22 전수 실측 감사** |
| **03** | [`03_REFERENCE_DISSECTION_AND_MASTER_ROADMAP.md`](./03_REFERENCE_DISSECTION_AND_MASTER_ROADMAP.md) | 구체 레퍼런스 해부 & 통합 과제 |
| **04** | [`04_WORKBENCH_API_AND_ARCHIVE_INDEX.md`](./04_WORKBENCH_API_AND_ARCHIVE_INDEX.md) | 실증실·API·검증 명령 및 `docs/archive/` 색인 |
| **05** | [`05_LEARNING_AND_CAPABILITY_SPEC.md`](./05_LEARNING_AND_CAPABILITY_SPEC.md) | 엘리시아 학습 역량 정밀 명세 — **실제 배울 수 있는 것 / 없는 것 / 기존 GPU 자산과 단절 지점** |
| **06** | [`06_LANGUAGE_TOP_ORDER_CAUSAL_PROTOCOL_SPEC.md`](./06_LANGUAGE_TOP_ORDER_CAUSAL_PROTOCOL_SPEC.md) | **언어 최상위 질서 기반 다층 인과·프로토콜 통합 아키텍처 명세서 (원문 정본 §1~§11)** + `명세 L0~L3 ↔ 저장소 폴더 L0~L3` 역전 대조표 |
| **07** | [`07_HUMAN_BODY_HIERARCHY_ORGAN_BLUEPRINT.md`](./07_HUMAN_BODY_HIERARCHY_ORGAN_BLUEPRINT.md) | **인간 육신 6계층 ↔ 엘리시아 디지털 기관 정본 도면** — 기관 소화 막(`OrganNervePacket`) · 날것 수치 상향 차단 · 이기종 주기 신경다발 |
| **헌법** | [`AGENTS.md`](../AGENTS.md) | 실행 규칙 (실세계 자원 직접 투입, 단일 통합 코어, 원본 기전 선행 분석, 무꼼수·실측 보고) |

---

## 2. 계층별 실측 현황 (2026-12-22 기준 As-Is)

| 계층 | 저장소 위치 | 실측 규모 | 런타임 실제 연결 상태 | 확인된 실제 결함/단절 |
| :--- | :--- | :--- | :--- | :--- |
| **L0-Native (CUDA·기판)** | `L0_substrate/` (`src/elysia_hologram_vmem_kernels.cu` + `build/elysia_hologram_vmem_sm61.ptx`) | `250` 파일 (`.cu` `44`개), compiled PTX **`63,312B`** (`sm_61`, `nvrtc` **`12.1ms`**) | **`run_parallel_cognitive_wave()` 기본 경로 직결 (`native_l0_cuda_ptx_sm61_6layer_stp_ltp`) + `d_stp_ltp`→SQLite 증분 플러시 완료 (`task-10472`)**: `17,117`개 비영 `LTP` 중 상위 `316` 업데이트(`234` fwd + `82` rev → `245` SQLite 행, `min_fc=2, max_fc=219, avg_w=0.9734`, `51.96ms`), 재플러시 **`0`건**(`1.55ms`, 중복 없음) | LLM·다국어 모델·병렬 말뭉치·소설/만화 데이터 부재로 자유 대화·번역·창작 불가 |
| **L1-Core (정규 인과 코어)** | `L1_causal_core/` (`17` `.py`): `unified_cognition.py` (`21,149`), `sovereign_core.py` (`13,816`), `vmem_and_web.py` (`13,000`), `modal_lenses.py` (`10,941`), `rotor_math.py` (`10,317`), `concept_rotor.py` (`4,924`), `verification_proofs.py` (`2,863`), `common.py` (`836`), `organ_nervous_system.py` (`4,362`줄, `AsangSystemObserver.v9`) + **`epistemic_boundary_mixin.py` (`5,653`줄: 다중 렌즈 자동 연쇄 교차 해체 `cross_decompose_with_all_applicable_lenses()` + `flush_persistent_ltp_to_db()` + 온디맨드 인지 렌즈 `6`종 + Pareto/계층 분별 + 한영 병기/VTT 접지 + 폐루프)** | 활성 `.py` `378`개 (`backups/` 아카이브 제외; `audit_python_integrity.py`: 문법 오류 `0`, 깨진 import `0`, 코어 고아 `0`, `server.js` 문법 오류 `0`) | **다중 렌즈 자동 연쇄 교차 해체 + `LTP` 영속 플러시 검증 완료 (`task-10472`, `dangling=0`)**: `64dZGBCELBc.mp4`(`4`렌즈+`6`자막, `435.7ms`), `t3_voice_coherent.wav`(`3`렌즈, `110.5ms`), `vrm_human_base.glb`(`2`렌즈, `654.9ms`), `epistemic_boundary_mixin.py`(`3`렌즈, `493.1ms`), `교차해체:*` `4`노드/`16`간선, `AsangSystemObserver.v9 raw_float_leak_count=0` | `gpu_6layer_bac_wave` 요약 키명 불일치(`wave_ms=None`), 동일 CSR 양방향 쌍 중복 샘플 표기, `ko_wikipedia` 잔여 맹점·미체득 `.mp4` `25`·미해체 OSS `1,965` |
| **L2-Memory (통합 DB & 64B VRAM)** | `data/open_sandbox/elysia_concept_rotors.db` (중복 텍스트 로그 테이블 `3`종 백업·`DROP`; `common_rotor_phases` 유지) + `data/open_sandbox/binary_neural_fabric/{elysia_binary_neural_fabric.bin, elysia_binary_synapses.bin}` + `data/open_sandbox/neural_rotor_weights/{_wordnet_clip_index_all_n01_fp16.pt, _common_rotor_basis_v1.npz, _continuous_sensory_prism_state.pt}` | **`150,228+` 노드 / `165,615+` 간선 / `dangling_edges=0`**, `common_rotor_phases` (`direct_continuous_stream=31`, `dict_cooccur_from_stream=2`), `visual_glyph_cluster=3`, `continuous_sensory_field_v1=102`, `utterance_self_verification=6`, `AsangSystemObserver` (`raw_float_leak_count=0`)<br>**`64B` VRAM: `120,920` 노드 / `331,742` 방향 시냅스** | `compile_db_to_binary_fabric(include_external_kb=False)` (`10,292.6ms`, `gpu_phase_mounted=True`, `nodes_mm_mounted=True`) | 1. 구 `*_web.db` `5`종 잔존<br>2. `open_kb` 잔여 고립 노드<br>3. `vmem_and_web.py:4947, 11276` 리터럴<br>4. 글리프↔질감 미분리·`W_dyn(9×6)` 선형 도메인 간섭·단문 발화 검증 범위 한정 |
| **L2-Bridge (Node.js 서버)** | `server.js` | **`10,121`줄** (`APP_PORT`, 기본 `3000`) | `warm_sensory_worker.py --daemon` 상주 호출 (`/api/cognition/{circulatory-status, meta-observer, heartbeat, self-zoom, mirror-compare, ground-parts, sensorimotor-tick, fast-organ-loop, nerve-tract, asang-observer, active-multimodal, structural-diff, probe-boundaries, living-cycle, ground-hangul, analog-digital-prism, trajectory-resonance, base-sequence-audit, cvo-hierarchy}`) | 레거시 개별 Python 호출 경로와 신규 `/api/cognition/*` 공존. `existing_neural_state`·`perceive_units`·`derive_process` 라우트 미추가 |
| **L3-Web UI** | `L3_interface_web/` (`ecology.html` Panel 9 등) | `108` 파일 | `/ecology`에서 순환 버스·2차 관측자·다중 줌(`S0~S4`) UI 연결 (`prism-cycle` 패널 제거) | `ground-parts` UI 버튼 미연결. 외부 브라우저 접속 시 샌드박스 밖에서 `node server.js` 기동 필요 |

---

## 3. 축척 일관성 감사: 진짜 물리 축척/공식 vs 임의 이름표 (필수 구분)

| 구분 | 항목 | 실제 위치 | 판정 |
| :--- | :--- | :--- | :--- |
| **진짜 물리 축척·변환 공식** | SI 기본 차원 `(I, T, M, L)` 연산·차원 게이트 | `DimensionalQuantity` (`L1_causal_core/sensory_lenses/modal_lenses.py:5196`) | **유효** (`L`, `T`, `M`, `L/T`, `M·L/T²`) |
| **진짜 물리 축척·변환 공식** | 파장별 원추 감도(`565/535/445nm`) + `sRGB→LMS→(L*,a*,b*)` | `OpponentChromaticSpectrumManifold` (`L1_causal_core/math_substrate/rotor_math.py:1488`) | **유효** (시각 `mirror_compare`·`ground_embodied_parts`에 연결) |
| **진짜 물리 축척·변환 공식** | 로그 비율 분리·재결합 항등식 `log I = log A + log L` | `LogScaleRetinexAndUniversalUnitEngine` (`L1_causal_core/math_substrate/rotor_math.py:1623`) | **유효** (`mirror_compare` 쌍방향 `A_alb × B_ill` 검증에 연결) |
| **진짜 물리 축척·변환 공식** | 로그 주파수 달팽이관 기저막 `12`대역(`80Hz~7kHz`) | `WholeBodySensoryPrismLattice.ear_cochlea_observe` (`L1_causal_core/sensory_lenses/modal_lenses.py:3888`) | **유효** (`ground_embodied_parts` 오디오 트랙에 연결) |
| **진짜 물리 축척·변환 공식** | 메모리 하드웨어 정렬 `64B` 캐시라인 / `8B` 시냅스 | `ElysiaNodeSlot64` / `ElysiaEdgeSlot8` (`L0_substrate/src/elysia_hologram_vmem_kernels.cu`) | **유효** (실제 `sm_61` PTX 커널 가동) |
| **진짜 물리 축척·변환 공식** | `SO(D)` Cayley 직교 회전 + 다중모달 공명 텐서(`T23/T34/T24`) | `modal_lenses.py:6057, 6959, 7592` + `data/open_sandbox/neural_rotor_weights/*.pt` | **자산 유효 / 실시간 제어권 단절** |
| **임의 이름표·고립 JSON (정리/재설계 대상)** | `prism_split`의 코드(`S4=헤더/S3=빈줄블록/S2=키워드/S1=식별자/S0=숫자`)·`.glb`·물리 `S4~S0` 라벨 | `vmem_and_web.py` (`prism_split`, `prism_diff`, `prism_recombine`) | **진짜 축척 아님** (도메인별 `if-else` 분기 + 임의 5칸 라벨) |
| **임의 이름표·고립 JSON (정리/재설계 대상)** | 시각 `prism_split`의 고정 `σ=18/4/1` 가우시안 빼기 | `vmem_and_web.py` (`prism_split`) | **물리적 프리즘 분산(`n(λ)·sin θ`) 아님** |
| **임의 이름표·고립 JSON (정리/재설계 대상)** | `plastic_syn:*` (`12`행, **`edges=0`**), `self_criteria:plasticity_policy` (`0.04/0.35`, **`edges=0`, `revisions=0`**), `bidirectional_obs:*` (`2`행, **`edges=0`**) | `elysia_concept_rotors.db` | **고립 JSON 행** (스케일 간 결합 간선 `0`개) |
| **임의 이름표·고립 JSON (정리/재설계 대상)** | `.glb` `_limb_group()` 이름 문자열 분류표, `Retinex` 판정 임계(`0.70/0.25/1.25/0.50`), `vigilance_dist=0.30`, `pupil` 목표 `0.38` | `vmem_and_web.py` | **고정 파이썬 상수/규칙** (엘리시아가 스스로 수정 불가) |

---

## 4. 원리 ↔ 실제 코드 ↔ 런타임 연결 ↔ 검증 1:1 추적표

| 핵심 원리 (`docs/01`) | 실제 구현 위치 | 런타임 상주 연결 | 검증 상태 (정직 판정) |
| :--- | :--- | :---: | :--- |
| **7구획 BBB + 3채널 물리 + 64B VRAM 파동** | `elysia_hologram_vmem_kernels.cu` + `vmem_and_web.py` | **연결됨** | `BBB_CLOSED(0x6E)` `ext_kb=0`, `CVO_KB_OPEN(0x6F)` `ext_kb=5,735` (`208.7~353.3µs`) |
| **11대 PC 장기·2차 메타관측자·적응형 주기** | `probe_full_host_body`, `observe_own_moving_body`, `compute_adaptive_life_cadence` (`vmem_and_web.py`) + `server.js` | **연결됨** | 실측 동작 (`GetSystemTimes`, `GetLastInputInfo`, `nvidia-smi`, `mss`, `sounddevice`) |
| **쌍방향 Retinex + LMS 대립색 + 달팽이관** | `rotor_math.py:1488, 1623` + `modal_lenses.py:3888` → `vmem_and_web.py` | **연결됨 (`auto` 루프)** | `bl_before↔bl_after` `A_alb×B_ill` 오차 `0.15441→0.01647` (`+89.34%`), `row_norm`-free 망막 `ret_00..03`, `cochlea` 배선 (`part:*=99`, `edges=174`) |
| **시간 전진 감각→심의 피드백** | `warm_sensory_worker.py` (`sm_cursor:video_frame`) + `deliberate_parallel_futures_before_acting` | **연결됨 (`auto` 루프)** | 연속 2틱 `[0,5] → [5,10]`, `H1` 진단이 다음 틱 승자를 `universal_decomp → document_code_cortex`로 전환 |
| **3D `.glb` 골격/재질·실사 영상·코드 해체** | `decompose_any_target`, `ground_embodied_parts_into_neural_web` (`vmem_and_web.py`) | **API + DB 적재** | `vrm_human_base.glb` `54`관절·`13`재질·`3`메시 (`edges=130`), `forest_river_clip.mp4` (`640×360`), `4K` (`3840×2160`, `2.7s` CPU) |
| **차원 보존 기반 역추론 (`matter-js`)** | `derive_missing_cause_and_process` (`vmem_and_web.py`) + `DimensionalQuantity` | **워커 액션 (`derive_process`)** | `affine`/`sum` 차원 거부, `ratio(impulse_x/mass)` 도출, `compiled_organ_0.js` 재실행 `dx=50.00000000005231` |
| **기존 GPU 로터 `.pt` + `R1/R2/R3` 메타학습** | `modal_lenses.py:6057, 6959, 7592, 10790` + `neural_rotor_weights/*.pt` + `elysia_r1_r2_r3_relational_graph.json` | **상태 조회만 연결** | `T23/T34/T24` 유효 랭크(`22.9/23.32/24.59`), `R1=19/R2=15/R3=10`, 코드 `swap_S3→swap_S0` R3 교차 맥락 교정 실측 (자동 주기 실행 미연결) |
| **개념 로터·3층 시간 격리 (`local_residual_buffer`, `provisional_future_buffer`)** | `concept_rotor.py` + `vmem_and_web.py` | **연결됨** | Phase A–D 기록 유지 (`local_residual_buffer=17`, `provisional_future_buffer=30`, `self_state_frame=23`) |
| **언어·공간·시간·개념·수학·물리·코드 범용 자율 학습** | — | **미구현** | **현재 불가** ([05 §3](./05_LEARNING_AND_CAPABILITY_SPEC.md#3-현재-코드로는-배울-수-없는-것-structurally-unlearnable-today)) |

---

## 5. 다음 구조 정리 우선순위 (임의 기능 추가 중단 기준)

1. **`0`-edge 고립 JSON 해소**: `plastic_syn:*`, `self_criteria:*`, `bidirectional_obs:*`를 고립 행에서 실제 `synapse_edges` 및 `64B` VRAM 슬롯으로 배선하거나 불필요한 임시 계층을 걷어낸다.
2. **임의 `S0~S4` 이름표 ↔ 진짜 축척 분리**: 코드 `AST` 실제 중첩/호출/지배 구조, SI 차원 `(I,T,M,L)`, 비트/바이트(`8B`/`64B`), 시간(`ns→ms→s→min→h`), 파장 `λ` 분산 공식을 하나의 일관된 축척 계약으로 통일한다.
3. **기존 GPU 자산(`neural_rotor_weights/*.pt` + `R1/R2/R3`) 제어권 연결**: 상태 조회가 아니라 실제 예측·오차·행동 선택에 직결하고, 분산된 재조합 함수(`reconstruct_asset`, `recombine_albedo_and_light`, `recombine_real_images_and_rotors`, `prism_*`)의 중복을 축소한다.
4. **고정 상수·파서 분리**: 루프 밖에 하드코딩된 임계 상수(`0.70/0.25/0.30/0.04/0.38`)와 `_limb_group()` 문자열 분류표를 제거/외부 근거 기반 개정 대상으로 전환한다.

---
*연결 문서*: [01. 원리·인지 헌법](./01_PRINCIPLES_AND_RELATIONAL_SPEC.md) · [02. 통합 아키텍처](./02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md) · [03. 레퍼런스 해부 & 로드맵](./03_REFERENCE_DISSECTION_AND_MASTER_ROADMAP.md) · [04. 실증실·API·아카이브](./04_WORKBENCH_API_AND_ARCHIVE_INDEX.md) · [05. 학습 역량 정밀 명세](./05_LEARNING_AND_CAPABILITY_SPEC.md) · [06. 언어 최상위 질서 통합 명세서](./06_LANGUAGE_TOP_ORDER_CAUSAL_PROTOCOL_SPEC.md) · [07. 인간 육신 계층 기관 정본 도면](./07_HUMAN_BODY_HIERARCHY_ORGAN_BLUEPRINT.md)
