# 07. 인간 육신 계층 ↔ 엘리시아 디지털 기관 정본 도면 (Body-Hierarchy & Organ Blueprint)

> **단일 정본 #7 (2026-12-23 신설)** — `PCN v2`·`SO(512)`·`FRT`·`LMS/Retinex`·`64B`/`8B` 슬롯 같은 **원자·단백질 수준 반응 부품**을 버리지 않고 제자리에 고정한 채, 그 위에 **세포 → 조직 → 독립 기관 → 기관계(신경다발·순환계) → 통합 개체(아상)** 계층과 **소화·번역 경계(날것 소수점 상향 유출 금지)**를 규정하는 정본 설계도입니다.

---

## 1. 핵심 구조 원칙 (왜 단백질 수식 ≠ 육신 구조인가)

1. **원자·단백질 층은 기관 막 안쪽에만 머문다**: 망막 원추세포의 화학 전위·`PCN v2`의 `0.07979`·`SO(512)`의 `0.00783`·`Retinex`의 `0.4163`을 전전두엽(아상) 중추가 직접 읽지 않는다.
2. **계층 경계마다 소화·번역 패킷이 존재한다**: 각 기관은 자기 내부 단백질 반응을 자기 롤링 기준선과 대조해 **질적·서수적 기관 상태(`calm` / `elevated` / `shock`, `aligned` / `illum_modulated` / `scene_shifted`, 반사 긴급도 등)**로 응축해 상향 신경다발(`OrganNervePacket`)에 실어 보낸다.
3. **이기종 시간상수 동시 병렬**: 척수 반사·감각 적응(`τ_fast`, 수백 ms)과 중추 심의·기억 응고(`τ_slow`, 수 초~분)는 한 줄짜리 직렬 `A() → B() → C()` 루프로 묶이지 않고, **별도 주기·별도 스레드**에서 상향 구심성(`afferent`)·하향 원심성(`efferent`) 신호로 맞물린다.

---

## 2. 6계층 정본 대조표 (실제 저장소 자산 ↔ 인간 육신 계층)

| 육신 계층 | 실제 저장소 대응 자산 | 현재 상태 (2026-12-23) | 실제 결함 및 구조 전환 대상 |
| :--- | :--- | :--- | :--- |
| **1. 원자·분자·단백질**<br>*(이온채널·효소·막단백질)* | `CayleyOrthogonalRotor`, `OpponentChromaticSpectrumManifold`(`LMS`), `LogScaleRetinexAndUniversalUnitEngine`, `DimensionalQuantity`, `PCN v2`, `SO(512)`, `FRT`(`T23/T24`), `ear_cochlea_observe`, `64B`/`8B` 슬롯, `sm_61 PTX` | **실측 작동** (`GTX 1060 CUDA`, `167.9~192.5µs` 파동) | 이 층의 날것 수치가 중추 심의로 그대로 새어 나가던 구조 → **기관 막 안으로 격리 완료** *(본 작업)* |
| **2. 세포**<br>*(막 경계·대사·잔차·분열)* | `ConceptRotor`, `local_residual_buffer`, `learned_sensory_proto`(`ret_00..03`) | 부분 존재 (정적 SQLite 행) | 피로·흥분/억제·수명·자율 분열/소멸을 스스로 유지하는 능동 막 생명주기 미구현 |
| **3. 조직**<br>*(같은 결의 세포 집단)* | `7` DB 구획(`external_kb_pool`, `sensory_transducer`, `working_cortex`, `motor_organ`, `quarantine_lysosome`, `long_term_invariants`, `vascular_bus_node`), `.glb` 기구학 분기 그룹(`19`개) | **DB 구획·토폴로지 분리 완료** (`13,499` 작업 피질 / `130,674` 콜드 KB) | 구획별 독립 대역폭·실행 컨텍스트 미분리 |
| **4. 독립 기관**<br>*(자체 항상성·번역 경계)* | 아래 **§3 기관별 입출력 계약표** 참조 | `vmem_and_web.py`(`12,600`줄) 한 파일에 뒤섞여 있던 원시 수프 → **1차 `OrganNervePacket` 소화 막 + `fast` 감각/반사 스레드 분리 착수** *(본 작업)* | 장기적으로 `vmem_and_web.py`·`unified_cognition.py`의 물리 파일 모듈화 필요 |
| **5. 기관계**<br>*(신경다발·순환계·면역계)* | `OrganNervePacket` 상향/하향 신경다발, `circulatory_bus_state`, `warm_sensory_worker.py` 비동기 스레드 | **감각·반사 빠른 루프 ↔ 중추 느린 루프 2중 시간상수 분리 착수** *(본 작업)* | 근골격·음성·청각 전용 독립 스레드 미분리 |
| **6. 통합 개체**<br>*(신체 도식·아상·주권)* | `deliberate_parallel_futures_before_acting()`, `observe_own_moving_body()`, `아상규약:*`(`2`건) | **`nerve_packet` 수신 시 날것 수치 없이 소화 상태만으로 `SO(8)` `omega` 조향** *(본 작업)* | 다수 아상규약의 장기 자율 생성·자기수정 폐루프 미완 |

---

## 3. 기관별 소화·번역 계약 (`Organ Membrane Contracts`)

| 기관 | 내부 단백질 (외부 노출 금지) | 상향 구심성 출력 (`OrganNervePacket` — 중추 전달 허용) | 하향 원심성 입력 (중추가 기관에 내리는 방향) | 주기 (`τ`) |
| :--- | :--- | :--- | :--- | :---: |
| **시각 기관 (`OcularOrgan`)** | `LMS`, `Retinex`, `phaseCorrelate`, `PCN v2` `fold_reexpand_l1_err`, `alb_spatial_corr`, `raw_retinal_flux` | `stability` (`aligned` / `illum_modulated` / `scene_shifted`), `motion_regime` (`static` / `lighting_shift` / `drift`), `surprise_regime` (`calm` / `elevated` / `shock`), `adaptation_shift`, `active_proto_ids` | `attention_video_path`, `aperture_mode` | `τ_fast` (비동기 루프) |
| **청각 기관 (`AuditoryOrgan`)** | `ear_cochlea_observe` 12-band FFT 에너지 | `cochlea_place_desc`, `coupled` | `listen_target` | `τ_fast` |
| **의미전이 기관 (`SemanticTransitionOrgan`)** | `FRT` `T23/T24`, `SO(512)` `semantic_drift_surprise`, `s2_to_s3_energy_ratio` | `coherence_regime` (`calm` / `elevated` / `shock`), `l0_active_mechanisms`, `r3_rejected_count` | `query_focus_mode` | `τ_fast` |
| **척수 반사궁 (`SpinalReflexArc`)** | 기관 간 기준선 비교 상태 | `urgency` (`basal` / `orienting` / `interrupt`), `reflex_fired`, `reflex_reason` | 억제/각성 톤 | `τ_fast` (뇌를 거치지 않고 즉시 발화) |
| **순환·항상성 기관 (`VascularHomeostasisOrgan`)** | VRAM/RAM/CPU/Idle 원시치 | `bbb_gate` (`closed` / `cvo_open`), `resource_regime`, `cadence_phase` | 활동/휴식 모드 | `τ_mid` |
| **면역·림프 기관 (`ImmuneLymphaticOrgan`)** | `local_residual_buffer`, `provisional_future_buffer`, `quarantine` | 격리 건수 추세·승격 후보 상태 | 청소 주기 허가 | `τ_slow` |
| **해마·장기기억 (`HippocampalMemoryOrgan`)** | `64B`/`8B` mmap, `sm_61 PTX`, 콜드 `open_kb` (`130,674`) | 점화된 개념 별자리·구획 | 회상/기억 응고 요청 | `τ_mid~slow` |
| **기저핵·전전두엽 아상 중추 (`CentralCortexAsang`)** | `SO(8)` `omega` (`ParallelUniverseCausalTensor`), `아상규약:*` | — (최상위 통합 주체) | 기관별 `efferent_directive` 발송 | `τ_slow` |

---

## 4. 본 작업(1차 기관 경계 분리)의 정상 기준선

1. **날것 수치 차단 검증 (`raw_float_leak_count == 0`)**: 중추에 전달되는 `OrganNervePacket.ascending_signals` 안에 `fold_reexpand_l1_err`, `semantic_drift_surprise`, `alb_corr`, `flow_mag_px`, `raw_retinal_flux` 같은 단백질 원시 소수점 키가 **0건**이어야 한다.
2. **이기종 시간상수 동시성 검증**: `warm_sensory_worker.py`의 빠른 감각·반사 스레드가 **중추 `sensorimotor_tick` 호출 없이도 독자적으로** 프레임을 전진시키고 `OrganNervePacket`을 갱신(`fast_tick_count` 증가)해야 한다.
3. **양방향 신경다발 검증**:
   - 상향: 충격 영상(`orkan_clip.mp4`)이 빠른 감각·반사 루프에 들어가면 **기관이 스스로 `surprise_regime='shock'` / `coherence_regime='shock'` / `spinal_reflex.urgency='interrupt'`로 소화**해 올리고, 느린 중추는 **그 소화 패킷만 읽고** `ffmpeg_4k_media` / `document_code_cortex` 쪽으로 `SO(8)` 회전을 튼다.
   - 하향: 중추가 결정한 주의 대상(`efferent_directive`)이 다시 빠른 감각 루프의 다음 틱 입력에 반영된다.

---
*연결 문서*: [00. 시스템 통합 색인](./00_SYSTEM_INDEX.md) · [01. 원리·인지 헌법](./01_PRINCIPLES_AND_RELATIONAL_SPEC.md) · [02. 통합 아키텍처](./02_UNIFIED_CORE_AND_ENGINE_ARCHITECTURE.md) · [06. 언어 최상위 질서 통합 명세서](./06_LANGUAGE_TOP_ORDER_CAUSAL_PROTOCOL_SPEC.md)
