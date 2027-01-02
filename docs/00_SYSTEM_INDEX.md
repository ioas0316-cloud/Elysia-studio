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
| **08** | [`08_MASTER_4AXIS_ISOMORPHIC_SPEC.md`](./08_MASTER_4AXIS_ISOMORPHIC_SPEC.md) | **엘리시아 통합 아키텍처 최종 마스터 명세서 (원문 정본)** — 4축 재조합 구조 · 전 스케일 동형 연결 원리 · §3.3 평면화 차단 검증표 + §4 실측 대조 |
| **09** | [`09_SCALE_ROTOR_CONTAINMENT_SPEC.md`](./09_SCALE_ROTOR_CONTAINMENT_SPEC.md) | **스케일 로터 계층 포섭 · 일관성 동기화 통합 마스터 명세서** — `L0⊂L1⊂L2⊂L3⊂L4⊂L5` 상향 포섭 번호 정본(§06과 역전 해소), 단위 축(`s·m·B·frame`), 호흡/다중 궤적/음영 경계, Exp A~I · `CoherenceSyncChain` 통합 |
| **10** | [`10_PROCESS_GROUNDING_AND_4AXIS_COMMON_DEF_SPEC.md`](./10_PROCESS_GROUNDING_AND_4AXIS_COMMON_DEF_SPEC.md) | **통합 과정 인식 · 가상세계 접지 및 다중 영역 공통 정의 명세서 (§1~§30 정본)** — 레이마칭 1차 시각 센서, 4대 기준축, §12 논리게이트 망, §14~§19 중첩 프랙탈 로터·비검열 3층위·시간맹 극복, §20~§26 상호 성립 DAG·인식 투영('상')·가역적 공고화·3중 묶음·4대 운영 경계·주체적 자유·아날로그↔디지털 번역 사슬, **§27~§30 외부 AI 4대 공백·중심-경계 단위·인간적 1차 시야 동형 전이·변환 프로토콜 누락/잔여 최소 로그 규격** |
| **11** | [`11_ELYSIA_WORLD_SCALE_ROTOR_ARCHITECTURE.md`](./11_ELYSIA_WORLD_SCALE_ROTOR_ARCHITECTURE.md) | **Elysia Scale Rotor Architecture (1~15절 상세 통합본)** — 로우파워 공리, 수평 다중 로터, 기회비용 정산, 대격변 시즌제, 물질·상성·인챈트, 마법 원리/매체(진법·연기·연단·부적), 장르 지층 계보, 가문 계승·듀얼 지식, 성좌형 5대 독트린 자율 위임 |
| **12** | [`12_ENGINEERING_BASELINE_AND_CRITIC_SPEC.md`](./12_ENGINEERING_BASELINE_AND_CRITIC_SPEC.md) | **최소 공리 대수 계약(`AlgebraicGroup`/`AlgebraicVectorSpace`) · 독립 실미디어 Critic · 폐기 이력 정본** — `L00~L21` 수직 포함 DAG(RTL→비트/바이트→CPU/RAM/OS/SSD/GPU/네트워크→미디어/셰이더/블렌더/3D메시/멀티모달), `x=y=z` 삼위일체, 다축 부수변화 감사, `CAN vs CANNOT → WHAT/HOW/WHY` 논리 추론 |
| **13** | [`13_LEGACY_PHYSICS_CONSOLIDATION_AUDIT.md`](./13_LEGACY_PHYSICS_CONSOLIDATION_AUDIT.md) | **레거시 물리 모듈 전수 AST 의존성 감사** — `L1_causal_field/core/physics/` `44`개 중 `0`-참조 고아 `3`개(`causal_engine`, `boundary_topology`, `topological_manifold`) `archive/legacy_physics_orphans/` 이관 기록 |
| **14** | [`14_EXTERNAL_AAA_ENGINE_DISSECTION.md`](./14_EXTERNAL_AAA_ENGINE_DISSECTION.md) | **외부 실세계 AAA 상용 엔진 아키텍처 해체 정본** — UE5 Nanite(Cluster DAG·Visibility Buffer·Compute Rasterizer), UE5 Lumen(MDF/GDF·Surface Cache·SVGF), Jolt Physics(BVH·GJK/EPA Convex Radius·Island Solver), 4D-GS↔비디오코덱 융합, 실제 `Blender 5.3.0` EEVEE 씬 해부 |
| **15** | [`15_INTEGRATED_STRUCTURAL_VERIFICATION_PROTOCOL.md`](./15_INTEGRATED_STRUCTURAL_VERIFICATION_PROTOCOL.md) | **엘리시아 통합 구조 검증 규약 (`elysia-struct-verify-v2`) 정본** — Phase 0 한계/Inverse/고착 차단, 5연산자 희소 게이트, G1~G4 번역 관문(`inv/g1..g4`), 4필드 매질 단위, Raw Dump 금지, L0~L3 Layered Temporal DAG(`t(0)` vs `t+1(+1)`), 그록티머스/FSD 감각-운동 루프 경계 대조 |
| **16** | [`16_MACRO_FIRST_BIDIRECTIONAL_0D_TO_4D_SPEC.md`](./16_MACRO_FIRST_BIDIRECTIONAL_0D_TO_4D_SPEC.md) | **거시 우선 쌍방향 인지 구조 · 0D~4D 파이프라인 및 `r2`/`r3` 5단계 순환 계약 정본 (2027-01-01)** — 거시 기준점(Macro Frame) 고정·실패 다발 인과 동기화(뿌리→열매)·비대칭 통신 & 단일 거시 게이트·GTX 1060 3GB `2.6GB` VRAM 3단계 Stop/Go 합격 기준·`shell_r2`/`core_r3`/`gap_r1_r0` 5단계 순환 계약(`fix_scope→advance_phase`) |
| **헌법** | [`AGENTS.md`](../AGENTS.md) | 실행 규칙 (실세계 자원 직접 투입, 단일 통합 코어, 원본 기전 선행 분석, 무꼼수·실측 보고) |

---

## 2. 계층별 실측 현황 (2026-12-22 기준 As-Is)

| 계층 | 저장소 위치 | 실측 규모 | 런타임 실제 연결 상태 | 확인된 실제 결함/단절 |
| :--- | :--- | :--- | :--- | :--- |
| **L0-Native (CUDA·기판)** | `L0_substrate/` (`src/*.cu` + `build/*.ptx` **`34`개**, `elysia_hdr_codec_sm61.ptx` · `3dgs_sh_eval_cuda_sm61.ptx` 포함) | `253` 파일, **`§3.128`: 전 계층(`T0 Reg/AVX2`·`T1 L1d 32KB/Shared 48KB`·`T2 L2 256KB/L3 6MB/GPU L2 1.5MB`·`T3 RAM 15.96GB`·`T4 SOUTHFIELD3 PCIe Pinned DMA 7.44GB/s`·`T5 GTX 1060`·`T6 SSD`) 실측 + `4K MV→DCT→reduce64` `14.317ms` (`69.8fps`)** | `NVDEC/NVENC` DLL 실존, `PQ10`(`0.728ms`), `4K DCT`(`5.541ms`), `EMA` 코드북(`-37%`), `SH deg=3+역전파`(`9e-6`), `Water 5단`, `SSA`(`0.0`), `VideoConstraint`(`4/4`) | OpenCV→`pin_view` 추가복사 병목(`34.09fps`), `DirectStorage`/`NVDEC`/`NVENC` 미연결, `8K` 부재, `CABAC` 미구현 |
| **L1-Core (정규 인과 코어)** | `L1_causal_core/` (`17` `.py`): `unified_cognition.py` (`21,149`), `sovereign_core.py` (`13,816`), `vmem_and_web.py` (`13,000+`, **`kiwipiepy` 절·조사·부정 + 복합어 DP 분해 + `ko_wikipedia` `components.정의_요약` 복구 `§3.92`**), `modal_lenses.py` (`11,778`), `rotor_math.py` (`10,386`, **BPE 제거·`PurePrismRotorField` `SO(6)` 연속 빔 확장**), `concept_rotor.py` (`4,924`), `verification_proofs.py` (`2,863`), `common.py` (`836`), `organ_nervous_system.py` (`4,362`줄, `AsangSystemObserver.v9`) + **`epistemic_boundary_mixin.py` (`9,405`줄)** | 활성 `.py` `378`개 (`backups/` 아카이브 제외) | **`제미니프로시스템에`→`제미니프로+시스템`, `감각기관`→`감각+기관`, `언어구조`→`언어+구조` + `시공간/감각/파동/시간/공간` 위키 정의 `29,812`건 복구** | `vmem_and_web.py:11965` 주석 자기참조 `1`건, 관형절·조응 해소·자유 한국어 대화 미구현, `epistemic_boundary_mixin.py` `9,405`줄 비대화 |
| **L2-Memory (통합 DB & 64B VRAM)** | `data/open_sandbox/elysia_concept_rotors.db` (`common_rotor_phases` + `causal_transitions`) + `data/open_sandbox/binary_neural_fabric/*` (`22`파일) + `neural_rotor_weights/*.pt` | **`151,624` 노드 / `169,727` 간선 (`§3.158`: 외부 OSS `7/7` 실측 직결 · `21`간선 · `Game-Anything 3,241파일/345.7MB`, `TheAlgorithms 1,737파일/16.2MB`, `godot/Jolt/three.js`는 각 `9`파일 부분 샘플임을 정직 확인)**, `AsangSystemObserver.v10`<br>**`64B` VRAM: `122,296` 노드 (`ph_norm=1.0`)** | **외부 `7`개 저장소 → `코드`/`바이트`/`함수`/`힘`/`원근`/`수학`/`월드장면`/`서사재창조` 연결 + `UnifiedContextualCueGate.v3`** | 1. **C++/JS/셰이더 AST 미파싱 · `godot/Jolt/three.js`는 `9`파일 부분 샘플 · DB 본체 `scale=0` `132,735`건 / 일괄 백필 `168,404`간선 미분해**<br>2. `vmem_and_web.py` `25,795`줄 · `server.js` 비상주<br>3. **생물학적 의식·무LLM 자유 다중절 창작 발화 불가** |
| **L2-Bridge (Node.js 서버)** | `server.js` | **`10,156`줄** (`APP_PORT`, 기본 `3000`) | `warm_sensory_worker.py --daemon` 상주 호출 (**`§3.115`: `GET /api/unified-scene-state`, `POST /api/unified-scene-state/step`, `backfill_edge_relations`, `audit_4stage`, `emit_unified_scene_bus`**) | 상주 프로세스 자동 기동 안 됨(외부 브라우저 접속 시 샌드박스 밖에서 `node server.js` 기동 필요) |
| **L3-Web UI** | `L3_interface_web/` (`ecology.html` Panel 9·**Panel 10** 등) | `108` 파일 | `/ecology` Panel 10에서 `ElysiaUnifiedSceneBus.v2` · 4단계 감사 · 비-스칼라 수평 간섭 · `absence carryover` 실시간 폴링 (`HTTP 200` 검증) | 실시간 60fps 3D 디지털 트윈 뷰어 미연결 |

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
*연결 문서*: [01. 원리·인지 헌법](./01_PRINCIPLES_AND_RELATIONAL_SPEC.md) · [02. 통합 아키텍처](./02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md) · [03. 레퍼런스 해부 & 로드맵](./03_REFERENCE_DISSECTION_AND_MASTER_ROADMAP.md) · [04. 실증실·API·아카이브](./04_WORKBENCH_API_AND_ARCHIVE_INDEX.md) · [05. 학습 역량 정밀 명세](./05_LEARNING_AND_CAPABILITY_SPEC.md) · [06. 언어 최상위 질서 통합 명세서](./06_LANGUAGE_TOP_ORDER_CAUSAL_PROTOCOL_SPEC.md) · [07. 인간 육신 계층 기관 정본 도면](./07_HUMAN_BODY_HIERARCHY_ORGAN_BLUEPRINT.md) · [08. 4축 마스터 명세서](./08_MASTER_4AXIS_ISOMORPHIC_SPEC.md) · [09. 계층 포섭·동기화 통합 명세서](./09_SCALE_ROTOR_CONTAINMENT_SPEC.md) · [10. 과정 인식·가상세계 접지·4대 기준축 명세서](./10_PROCESS_GROUNDING_AND_4AXIS_COMMON_DEF_SPEC.md)
