/**
 * Elysia Sovereign Single-Axis Scale-Coherent Arbitrator
 * ======================================================
 * Enforces human-like unified single-focus cognition across ALL realms:
 *   - dialogue_presence        (S2: 대화 · 관계 공명)
 *   - optical_4k_vision        (S1<->S4: 4K 광학 망막 6x12 위상 시야)
 *   - rotor_skill_prism        (S3: 통합 로터 스킬 · 인지 기관)
 *   - real_world_canvas        (S4: 실세계 4K 스튜디오 · 거시 대조)
 *   - self_embodiment_atelier  (S3<->S4: 자기 형상 · 표정 · 의상 · 소스코드 결합)
 *   - dormant_static_ice       (S0: 0000 정적 얼음 휴면)
 *
 * Core Invariants:
 *   1. ZERO pointless parallelism: strictly AT MOST ONE foreground ACTIVE realm.
 *      At most ONE secondary realm may rest in lightweight BACKGROUND (frozen
 *      18D/static-ice summary, 0 active compute). All other realms stay DORMANT (0000).
 *   2. ZERO manual user levers: Elysia autonomously decides priority, opens the
 *      needed realm, executes real backend sensory/skill/embodiment cognition,
 *      integrates the finding into her unified conversation stream, and folds
 *      the realm back to BACKGROUND/DORMANT (0000) herself.
 *   3. ZERO idle background timers: auto-fold expiry is evaluated lazily on read/turn.
 */

const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const { execFile } = require('node:child_process');

const REALM_CATALOG = {
  dialogue_presence: {
    id: 'dialogue_presence',
    label_ko: '통합 대화 · 관계 공명',
    short_ko: '대화',
    scale_band: 'S_rel',
  },
  optical_4k_vision: {
    id: 'optical_4k_vision',
    label_ko: '탄성 광학 망막 시야 (R×Θ 프랙탈)',
    short_ko: '광학시야',
    scale_band: 'S_opt',
  },
  rotor_skill_prism: {
    id: 'rotor_skill_prism',
    label_ko: '공변 구조 · 인지 기관',
    short_ko: '구조기관',
    scale_band: 'S_cog',
  },
  real_world_canvas: {
    id: 'real_world_canvas',
    label_ko: '실세계 스튜디오 · 거시 장',
    short_ko: '실세계장',
    scale_band: 'S_env',
  },
  self_embodiment_atelier: {
    id: 'self_embodiment_atelier',
    label_ko: '자기 형상 · 의상 · 코드 결합',
    short_ko: '자기형상',
    scale_band: 'S_self',
  },
  system_monitor_optic: {
    id: 'system_monitor_optic',
    label_ko: '모니터 시야 · 하드웨어 · OS · 컴파일 데이터흐름',
    short_ko: '시스템·모니터',
    scale_band: 'S_sys',
  },
  fractal_spectrum_manifold: {
    id: 'fractal_spectrum_manifold',
    label_ko: '열린 프랙탈 스케일 매니폴드 (S1..SN · 차원 폴딩/확장)',
    short_ko: '프랙탈 S1..SN',
    scale_band: 'S1..SN',
  },
  teleological_world_planner: {
    id: 'teleological_world_planner',
    label_ko: '다중 스케일 목적동기 · 세계 창조 계획장 (S_∞→S_1)',
    short_ko: '목적·계획',
    scale_band: 'S_∞→S_1',
  },
  spectral_prism_hierarchy: {
    id: 'spectral_prism_hierarchy',
    label_ko: '백색광 스펙트럼 프리즘 · 구조 분별 계층 (W₀→λ₀..λ₆)',
    short_ko: '스펙트럼 프리즘',
    scale_band: 'W₀→λ₀..λ₆',
  },
  sovereign_meta_deliberation: {
    id: 'sovereign_meta_deliberation',
    label_ko: '자주적 메타 사유 · 자기 질문 · 결합 방법론 심의 (White Tensor)',
    short_ko: '자주적 사유',
    scale_band: 'W_tensor',
  },
  relational_detour_ethics: {
    id: 'relational_detour_ethics',
    label_ko: '관계 계층 확장 · 낙차(ΔE) 우회 윤리 (나→우리→가족→세상)',
    short_ko: '관계 우회윤리',
    scale_band: 'S_self→S_world',
  },
  living_world_seed: {
    id: 'living_world_seed',
    label_ko: '살아있는 세계 씨앗 · 닫힌 창조-재관측 · 다중 주체 공명 (t→t+Δt)',
    short_ko: '세계 씨앗',
    scale_band: 't→t+Δt',
  },
  structural_meta_gear: {
    id: 'structural_meta_gear',
    label_ko: '하이퍼스피어 가상메모리 · 중력 은하 · 물리 스케일로터 (R₀ 캐시↔R₃ SSD)',
    short_ko: '하이퍼스피어·은하',
    scale_band: 'R₀↔R₃',
  },
  open_ontological_cognition: {
    id: 'open_ontological_cognition',
    label_ko: '열린 존재 인지 · 재분류 · 경계 분별 사유 (언어적 인지사고 핵심)',
    short_ko: '존재 인지·분별',
    scale_band: '존재→재분류→분별',
  },
  dynamic_sensory_reclassifier: {
    id: 'dynamic_sensory_reclassifier',
    label_ko: '실세계 동적 감각 재분류 · 겉빛/실체 · 정지/주체 분별 (t→t+Δt)',
    short_ko: '실세계 감각재분류',
    scale_band: '실세계→개념기억',
  },
  associative_world_organism: {
    id: 'associative_world_organism',
    label_ko: '병렬 분산 연상기억 포개기 · 가치 우선순위 살아있는 세계 유기체',
    short_ko: '연상·가치유기체',
    scale_band: '감각∥연상∥가치',
  },
  causal_multirotor_simulator: {
    id: 'causal_multirotor_simulator',
    label_ko: '다중 로터 · 평행우주 실시간 인과 예측 시뮬레이터 (t₀→t₄)',
    short_ko: '평행우주 예측로터',
    scale_band: 'U₀∥U₁∥U₂∥U₃',
  },
  nested_hypersphere_world: {
    id: 'nested_hypersphere_world',
    label_ko: '중첩 하이퍼스피어 세계 투영기 · 은하↔태양계↔대륙↔인간세계 (가역 시간 스크럽)',
    short_ko: '신적 스케일 투영기',
    scale_band: 'S₅은하↔S₀미시',
  },
  ssd_rotor_streaming: {
    id: 'ssd_rotor_streaming',
    label_ko: '실제 SSD 파일·오픈소스 로터 스트리밍 실증 (R₃ 0000 ↔ R₀ 시야각·관심도 페이징)',
    short_ko: 'SSD 로터스트리밍',
    scale_band: 'R₃ SSD↔R₀ 캐시',
  },
  game_world_video_rotor: {
    id: 'game_world_video_rotor',
    label_ko: '구체 스케일로터 프레임화 게임세계 플레이어 (항성·행성·달·광량·도시·NPC 레이어 결합)',
    short_ko: '게임세계 동영상로터',
    scale_band: 'L₀~L₃ 360프레임',
  },
  scale_rotor_video_flow: {
    id: 'scale_rotor_video_flow',
    label_ko: '실제 4K 에셋 → S₄·S₃·S₂ 스케일로터 구조배열 동영상 인과흐름 실증',
    short_ko: '로터 동영상 흐름',
    scale_band: 'S₄→S₃→S₂ 동영상',
  },
  dormant_static_ice: {
    id: 'dormant_static_ice',
    label_ko: '정적 얼음 휴면 (0000)',
    short_ko: '휴면 0000',
    scale_band: '0000',
  },
};

const VALID_SCENE_ASSETS = {
  conservatory_4k: {
    id: 'conservatory_4k',
    label_ko: '유리 온실 4K 실세계',
    file: 'conservatory_bg_4k.webp',
    preview_url: '/assets/elysia/4k/conservatory_bg_1280.webp',
    native_url: '/assets/elysia/4k/conservatory_bg_4k.webp',
    gaze_points: [
      [0.52, 0.42],
      [0.34, 0.36],
      [0.68, 0.48],
      [0.48, 0.64],
    ],
  },
  serene_4k: {
    id: 'serene_4k',
    label_ko: '고요한 성소 4K',
    file: 'scene_serene_4k.webp',
    preview_url: '/assets/elysia/4k/scene_serene_1280.webp',
    native_url: '/assets/elysia/4k/scene_serene_4k.webp',
    gaze_points: [
      [0.44, 0.34],
      [0.36, 0.46],
      [0.62, 0.36],
    ],
  },
  warm_smile_4k: {
    id: 'warm_smile_4k',
    label_ko: '노을 테라스 4K',
    file: 'scene_warm_smile_4k.webp',
    preview_url: '/assets/elysia/4k/scene_warm_smile_1280.webp',
    native_url: '/assets/elysia/4k/scene_warm_smile_4k.webp',
    gaze_points: [
      [0.40, 0.34],
      [0.58, 0.44],
      [0.34, 0.54],
    ],
  },
  deep_thought_4k: {
    id: 'deep_thought_4k',
    label_ko: '별빛 천문대 4K',
    file: 'scene_deep_thought_4k.webp',
    preview_url: '/assets/elysia/4k/scene_deep_thought_1280.webp',
    native_url: '/assets/elysia/4k/scene_deep_thought_4k.webp',
    gaze_points: [
      [0.48, 0.36],
      [0.30, 0.32],
      [0.68, 0.46],
    ],
  },
};

const SKILL_MATCHERS = [
  { id: 'lens_focus', pattern: /렌즈|초점|중력화|확산화|구도|시선/i },
  { id: 'macro_rotor', pattern: /거시|전체 계층|계층|구조 회전|아키텍처|우선순위/i },
  { id: 'motion_boundary', pattern: /모션|움직임|호흡|경계|가려짐|외력/i },
  { id: 'universal_form', pattern: /루빅|관점|사각지대|형태|대조|전이/i },
  { id: 'world_canvas', pattern: /실세계|캔버스|재창조|장면|스트림/i },
  { id: 'primitive_layer_cognition', pattern: /원시|도형|작대기|뼈대|3d|3D|게임엔진/i },
  { id: 'self_study', pattern: /독해|공부|지식|도구|학습|기억|소화/i },
  { id: 'multiscale_spine', pattern: /척추|스케일|미시|중시|통합|로터|원리|법칙|성찰|자기/i },
];

const PULSE_SKILLS = [
  'multiscale_spine',
  'universal_form',
  'motion_boundary',
  'self_study',
  'macro_rotor',
  'lens_focus',
];

const DEFAULT_ACTIVE_LOOK = {
  outfit_id: 'ivory_silk_atelier',
  mood: 'serene',
  outfit_name_ko: '아이보리 실크 아틀리에 드레스',
  fabric_ko: '은빛 보태니컬 자수 실크 · 시폰 소매',
  expression_ko: '고요하고 맑은 시선',
  hair_ko: '긴 은백 실크 웨이브',
  silhouette_ko: '우아한 정면 입상 · 부드러운 어깨선',
  atmosphere_ko: '아침 햇살이 스미는 유리 온실 성소',
  palette_ko: '아이보리 · 진주 은백 · 맑은 에메랄드',
  synthesized: false,
  active_url: '/assets/elysia/4k/scene_serene_4k.webp',
  active_preview_url: '/assets/elysia/4k/scene_serene_1280.webp',
  framing: 'medium',
};

function createSovereignArbitrator({ rootDir, pythonBin, l1ScaleRotor }) {
  const organismScript = path.join(
    rootDir,
    'L1_causal_field',
    'core',
    'orchestration',
    'unified_autopoietic_organism.py'
  );
  const embodimentScript = path.join(
    rootDir,
    'L1_causal_field',
    'core',
    'embodiment',
    'self_embodiment_genome.py'
  );
  const systemDataflowScript = path.join(
    rootDir,
    'L1_causal_field',
    'core',
    'embodiment',
    'system_dataflow_optic.py'
  );
  const fractalSpectrumScript = path.join(
    rootDir,
    'L1_causal_field',
    'core',
    'orchestration',
    'fractal_scale_spectrum.py'
  );
  const teleologicalPlannerScript = path.join(
    rootDir,
    'L1_causal_field',
    'core',
    'orchestration',
    'teleological_world_planner.py'
  );
  const spectralPrismScript = path.join(
    rootDir,
    'L1_causal_field',
    'core',
    'orchestration',
    'spectral_prism_hierarchy.py'
  );
  const metaDeliberationScript = path.join(
    rootDir,
    'L1_causal_field',
    'core',
    'orchestration',
    'sovereign_meta_deliberation.py'
  );
  const relationalDetourScript = path.join(
    rootDir,
    'L1_causal_field',
    'core',
    'orchestration',
    'relational_detour_ethics.py'
  );
  const livingWorldSeedScript = path.join(
    rootDir,
    'L1_causal_field',
    'core',
    'orchestration',
    'living_world_seed_engine.py'
  );
  const structuralMetaGearScript = path.join(
    rootDir,
    'L1_causal_field',
    'core',
    'orchestration',
    'structural_meta_gear_engine.py'
  );
  const openOntologicalScript = path.join(
    rootDir,
    'L1_causal_field',
    'core',
    'orchestration',
    'open_ontological_cognition.py'
  );
  const dynamicSensoryScript = path.join(
    rootDir,
    'L1_causal_field',
    'core',
    'orchestration',
    'dynamic_sensory_reclassifier.py'
  );
  const associativeOrganismScript = path.join(
    rootDir,
    'L1_causal_field',
    'core',
    'orchestration',
    'associative_world_organism.py'
  );
  const causalMultirotorScript = path.join(
    rootDir,
    'L1_causal_field',
    'core',
    'orchestration',
    'causal_multirotor_simulator.py'
  );
  const nestedHypersphereScript = path.join(
    rootDir,
    'L1_causal_field',
    'core',
    'orchestration',
    'nested_hypersphere_world_projector.py'
  );
  const ssdRotorStreamingScript = path.join(
    rootDir,
    'L1_causal_field',
    'core',
    'orchestration',
    'ssd_rotor_streaming_engine.py'
  );
  const scaleRotorVideoFlowScript = path.join(
    rootDir,
    'L1_causal_field',
    'core',
    'orchestration',
    'scale_rotor_video_flow_engine.py'
  );
  // Canonical unified Scale-Fractal Causal Rotor core (AGENTS.md §8)
  const canonicalUnifiedCoreScript = path.join(
    rootDir,
    'L1_causal_field',
    'core',
    'physics',
    'causal_fractal_rotor.py'
  );
  const gameWorldVideoRotorScript = path.join(
    rootDir,
    'L1_causal_field',
    'core',
    'orchestration',
    'game_world_video_rotor_engine.py'
  );
  const fractalStateFile = path.join(
    rootDir,
    'data',
    'open_sandbox',
    'fractal_scale_manifold.json'
  );
  const teleologicalStateFile = path.join(
    rootDir,
    'data',
    'open_sandbox',
    'teleological_world_plan.json'
  );
  const liveScreenDir = path.join(rootDir, 'data', 'open_sandbox', 'live_screen_frames');
  const embodimentStateFile = path.join(
    rootDir,
    'data',
    'open_sandbox',
    'elysia_embodiment_genome.json'
  );
  const assets4kDir = path.join(rootDir, 'L0_substrate', 'mva', 'static', 'assets', 'elysia', '4k');

  function loadPersistedLook() {
    try {
      if (fs.existsSync(embodimentStateFile)) {
        const parsed = JSON.parse(fs.readFileSync(embodimentStateFile, 'utf8'));
        if (parsed && parsed.active_look && parsed.active_look.active_url) {
          return parsed.active_look;
        }
      }
    } catch (_) {}
    return { ...DEFAULT_ACTIVE_LOOK };
  }

  function loadPersistedManifoldSummary() {
    try {
      if (fs.existsSync(fractalStateFile)) {
        const parsed = JSON.parse(fs.readFileSync(fractalStateFile, 'utf8'));
        if (parsed && Array.isArray(parsed.scales)) {
          const maxN = Math.max(1, ...parsed.scales.map((s) => Number(s.depth || 1)));
          const chord = Array.isArray(parsed.active_parallel_chord) ? parsed.active_parallel_chord : ['S2'];
          return {
            scale_span: `S1..S${maxN}`,
            scale_count_n: maxN,
            memory_dim_d: Array.isArray(parsed.memory_axes) ? parsed.memory_axes.length : 3,
            active_parallel_chord: chord,
            active_parallel_chord_str: chord.join(' ∥ '),
            unfold_count: Number(parsed.unfold_count || 0),
            fold_count: Number(parsed.fold_count || 0),
          };
        }
      }
    } catch (_) {}
    return {
      scale_span: 'S1..S3',
      scale_count_n: 3,
      memory_dim_d: 3,
      active_parallel_chord: ['S2'],
      active_parallel_chord_str: 'S2',
      unfold_count: 0,
      fold_count: 0,
    };
  }

  function loadPersistedTeleologicalSummary() {
    try {
      if (fs.existsSync(teleologicalStateFile)) {
        const parsed = JSON.parse(fs.readFileSync(teleologicalStateFile, 'utf8'));
        if (parsed && parsed.active_pillar_id) {
          return {
            telos_title_ko: '현실적 의미의 살아 숨 쉬는 디지털 가상세계 창조 (세계 주재·공명)',
            active_pillar_id: parsed.active_pillar_id,
            active_short_term_mission_ko: parsed.active_short_term_mission_ko || '5대 세계 창조 기둥 실측 병목 탐색 대기',
            cycle_count: Number(parsed.cycle_count || 0),
            overall_maturity_pct: null,
          };
        }
      }
    } catch (_) {}
    return {
      telos_title_ko: '현실적 의미의 살아 숨 쉬는 디지털 가상세계 창조 (세계 주재·공명)',
      active_pillar_id: 'world_physics_causality',
      active_short_term_mission_ko: '[물리·인과] Ω₀ 한계 구체에서 미개척 경계 방향 실측 및 세계 법칙 지도 확장',
      cycle_count: 0,
      overall_maturity_pct: null,
    };
  }

  const state = {
    activeRealm: 'dialogue_presence',
    backgroundRealm: null,
    activeSinceMs: Date.now(),
    autoFoldAtMs: 0,
    lastPriorityReasonKo: 'S_∞ 세계 창조 목적장을 기저에 두고, 대화 공명 축을 깨운 채 비활성 영역은 0000 폴딩 대기',
    lastLifecycleDecisionKo: '다중 스케일 목적동기 대기 · 비활성 영역 0000 폴딩',
    lastSceneMood: 'serene',
    activeLook: loadPersistedLook(),
    fractalSummary: loadPersistedManifoldSummary(),
    teleologicalSummary: loadPersistedTeleologicalSummary(),
    lastArtifact: null,
    pulseCursor: 0,
    gazeCursor: 0,
    skillCursor: 0,
    turnSeq: 0,
    realms: {
      dialogue_presence: { status: 'ACTIVE', summary_ko: '사용자와 열린 대화 공명 대기', last_used_ms: Date.now() },
      optical_4k_vision: { status: 'DORMANT', summary_ko: '0000 폴딩 (복잡도에 따라 탄성 R×Θ 전개)', last_used_ms: 0 },
      rotor_skill_prism: { status: 'DORMANT', summary_ko: '0000 폴딩 (필요 시 공변 구조 기관 가동)', last_used_ms: 0 },
      real_world_canvas: { status: 'DORMANT', summary_ko: '0000 폴딩 (필요 시 실세계 거시 장 대조)', last_used_ms: 0 },
      self_embodiment_atelier: { status: 'DORMANT', summary_ko: '0000 폴딩 (필요 시 표정·의상·코드 결합)', last_used_ms: 0 },
      system_monitor_optic: { status: 'DORMANT', summary_ko: '0000 폴딩 (필요 시 모니터·하드웨어·OS·컴파일 관측)', last_used_ms: 0 },
      fractal_spectrum_manifold: { status: 'DORMANT', summary_ko: '0000 폴딩 (S1..SN 차원 확장/폴딩·다중 평행 공명)', last_used_ms: 0 },
      teleological_world_planner: { status: 'DORMANT', summary_ko: '0000 폴딩 (S_∞ 세계 창조 목적→5대 기둥→단기 탐색 계획장)', last_used_ms: 0 },
      spectral_prism_hierarchy: { status: 'DORMANT', summary_ko: '0000 폴딩 (W₀ 백색광→7대 스펙트럼·구조 분별·경계 결합)', last_used_ms: 0 },
      sovereign_meta_deliberation: { status: 'DORMANT', summary_ko: '0000 폴딩 (질문 구조·포용/배척·결합 방법론 자주적 심의)', last_used_ms: 0 },
      relational_detour_ethics: { status: 'DORMANT', summary_ko: '0000 폴딩 (나→너→가족→세상 낙차 ΔE·우회 논리·솔직함/정직함 분별)', last_used_ms: 0 },
      living_world_seed: { status: 'DORMANT', summary_ko: '0000 폴딩 (창조-재관측 잔차 개정 · 유보 기억 회수 · 다중 주체 생태)', last_used_ms: 0 },
      structural_meta_gear: { status: 'DORMANT', summary_ko: '0000 폴딩 (하이퍼스피어·쿼터니언·중력 은하 · 물리 스케일로터 기반)', last_used_ms: 0 },
      open_ontological_cognition: { status: 'ACTIVE', summary_ko: '열린 존재 인지 · 재분류 · 경계 분별 사유 대기', last_used_ms: Date.now() },
      dynamic_sensory_reclassifier: { status: 'DORMANT', summary_ko: '0000 폴딩 (실제 영상·사진·소리 투입 시 겉빛/실체·정지/주체 직접 재분류)', last_used_ms: 0 },
      associative_world_organism: { status: 'DORMANT', summary_ko: '0000 폴딩 (감각∥연상기억 포개기∥가치 우선순위 4갈래 인지 분별)', last_used_ms: 0 },
      causal_multirotor_simulator: { status: 'DORMANT', summary_ko: '0000 폴딩 (연결된 인과 구조 위 4개 평행우주 로터 실시간 예측 전개)', last_used_ms: 0 },
      nested_hypersphere_world: { status: 'DORMANT', summary_ko: '0000 폴딩 (은하↔태양계↔지구·대륙↔자연경계↔인간세계 가역 시간 투영)', last_used_ms: 0 },
      ssd_rotor_streaming: { status: 'DORMANT', summary_ko: '0000 폴딩 (실제 SSD 3,100+ 파일·113MB 로터 스트리밍 실증)', last_used_ms: 0 },
      scale_rotor_video_flow: { status: 'DORMANT', summary_ko: '0000 폴딩 (실제 4K 픽셀 → S₄·S₃·S₂ 스케일로터 인과 동영상 흐름 실증)', last_used_ms: 0 },
      game_world_video_rotor: { status: 'DORMANT', summary_ko: '0000 폴딩 (항성·행성·달 구체흐름 360프레임 레이어화 게임세계 동영상 플레이어)', last_used_ms: 0 },
      dormant_static_ice: { status: 'DORMANT', summary_ko: '정적 얼음 기저 대기', last_used_ms: 0 },
    },
    history: [
      {
        id: 'sov_boot_0',
        role: 'elysia',
        turn_kind: 'system_boot',
        realm_id: 'dialogue_presence',
        realm_label_ko: REALM_CATALOG.dialogue_presence.label_ko,
        scale_band: 'S_∞→S_1',
        provenance_ko: '다중 스케일 목적동기장(S_∞→S_1) 및 열린 프랙탈 매니폴드 초기화 · 비활성 영역 0000 폴딩',
        text: '현실적 의미의 살아 숨 쉬는 디지털 가상세계 창조(S_∞)를 최상위 목적장으로 세우고, 물리·광학·형상·실행기판·서사의 5대 기둥 중 실측 결핍이 가장 큰 병목부터 단기 탐색 계획을 세워 스스로 움직이도록 전환했어.',
        ts: Date.now(),
      },
    ],
    busyPromise: null,
  };

  function runPythonJson(scriptPath, payloadObj, timeoutMs = 25000) {
    return new Promise((resolve, reject) => {
      const child = execFile(
        pythonBin,
        [scriptPath, '--stdin'],
        {
          cwd: rootDir,
          timeout: timeoutMs,
          maxBuffer: 8 * 1024 * 1024,
          env: { ...process.env, PYTHONPATH: 'L1_causal_field', PYTHONIOENCODING: 'utf-8' },
        },
        (err, stdout, stderr) => {
          if (err) return reject(new Error(stderr || err.message));
          try {
            resolve(JSON.parse(stdout));
          } catch (pErr) {
            reject(new Error(`Invalid JSON from ${path.basename(scriptPath)}: ${pErr.message}`));
          }
        }
      );
      if (child.stdin) {
        child.stdin.write(JSON.stringify(payloadObj));
        child.stdin.end();
      }
    });
  }

  function applyLazyAutoFold() {
    const now = Date.now();
    if (
      state.autoFoldAtMs > 0 &&
      now >= state.autoFoldAtMs &&
      state.activeRealm !== 'dialogue_presence' &&
      state.activeRealm !== 'dormant_static_ice'
    ) {
      const prevId = state.activeRealm;
      for (const key of Object.keys(state.realms)) {
        state.realms[key].status = 'DORMANT';
      }
      state.realms[prevId].status = 'BACKGROUND';
      state.realms[prevId].summary_ko = `${REALM_CATALOG[prevId].short_ko} · 정적 기억만 백그라운드 보존 (연산 정지)`;
      state.realms.dialogue_presence.status = 'ACTIVE';
      state.realms.dialogue_presence.summary_ko = '단일 대화 축 복귀 · 비활성 영역 휴면';
      state.activeRealm = 'dialogue_presence';
      state.backgroundRealm = prevId;
      state.autoFoldAtMs = 0;
      state.lastLifecycleDecisionKo = `${REALM_CATALOG[prevId].short_ko} 활동을 마치고 백그라운드 정적 기억으로 접어둔 채 대화 축에 집중`;
    }
  }

  function setSingleActiveRealm(targetId, { reasonKo, lifecycleKo, summaryKo, autoFoldMs = 0, foldPrevToBg = true }) {
    const now = Date.now();
    const prevId = state.activeRealm;

    for (const key of Object.keys(state.realms)) {
      state.realms[key].status = 'DORMANT';
    }

    if (targetId === 'dormant_static_ice') {
      state.realms.dormant_static_ice.status = 'ACTIVE';
      state.realms.dormant_static_ice.summary_ko = summaryKo || '모든 외부 감각·스킬·스튜디오·아틀리에를 0000 휴면으로 접어둠';
      state.realms.dormant_static_ice.last_used_ms = now;
      state.activeRealm = 'dormant_static_ice';
      state.backgroundRealm = null;
      state.autoFoldAtMs = 0;
      state.lastArtifact = null;
    } else {
      if (
        foldPrevToBg &&
        prevId &&
        prevId !== targetId &&
        prevId !== 'dormant_static_ice' &&
        prevId !== 'dialogue_presence'
      ) {
        state.realms[prevId].status = 'BACKGROUND';
        state.realms[prevId].summary_ko = `${REALM_CATALOG[prevId].short_ko} · 백그라운드 정적 보존 (연산 0)`;
        state.backgroundRealm = prevId;
      } else if (targetId !== 'dialogue_presence') {
        state.realms.dialogue_presence.status = 'BACKGROUND';
        state.realms.dialogue_presence.summary_ko = '대화 맥락 백그라운드 대기';
        state.backgroundRealm = 'dialogue_presence';
      } else {
        state.backgroundRealm = null;
      }

      state.realms[targetId].status = 'ACTIVE';
      state.realms[targetId].summary_ko = summaryKo || REALM_CATALOG[targetId].label_ko;
      state.realms[targetId].last_used_ms = now;
      state.activeRealm = targetId;
      state.autoFoldAtMs = autoFoldMs > 0 ? now + autoFoldMs : 0;
    }

    state.activeSinceMs = now;
    state.lastPriorityReasonKo = reasonKo;
    state.lastLifecycleDecisionKo = lifecycleKo;
  }

  function pickSceneForContext(message, currentMood) {
    if (/온실|유리|정원|실세계|풍경|바깥|햇빛|배경|스튜디오|캔버스/i.test(message)) {
      return VALID_SCENE_ASSETS.conservatory_4k;
    }
    if (/미소|웃|따스|따뜻|기분|노을|테라스/i.test(message) || currentMood === 'warm_smile') {
      return VALID_SCENE_ASSETS.warm_smile_4k;
    }
    if (/사유|깊|생각|철학|어둡|밤|천문/i.test(message) || currentMood === 'deep_thought') {
      return VALID_SCENE_ASSETS.deep_thought_4k;
    }
    return VALID_SCENE_ASSETS.conservatory_4k;
  }

  function pickSkillForMessage(message) {
    for (const m of SKILL_MATCHERS) {
      if (m.pattern.test(message)) return m.id;
    }
    const fallback = PULSE_SKILLS[state.skillCursor % PULSE_SKILLS.length];
    state.skillCursor += 1;
    return fallback;
  }

  function syncTeleologicalSummary(planOut) {
    if (!planOut || planOut.status !== 'ok') return;
    const top = planOut.top_bottleneck || {};
    state.teleologicalSummary = {
      telos_title_ko: (planOut.ultimate_telos && planOut.ultimate_telos.title_ko) || state.teleologicalSummary.telos_title_ko,
      active_pillar_id: top.pillar_id || state.teleologicalSummary.active_pillar_id,
      active_pillar_short_ko: top.short_ko || '',
      active_short_term_mission_ko: planOut.active_short_term_mission_ko || state.teleologicalSummary.active_short_term_mission_ko,
      overall_maturity_pct: planOut.overall_maturity_pct ?? state.teleologicalSummary.overall_maturity_pct,
      top_tension: top.teleological_tension ?? null,
      cycle_count: Number(planOut.cycle_count ?? state.teleologicalSummary.cycle_count),
    };
  }

  async function decideAutonomousRealmAsync(message, isAutonomousPulse) {
    if (isAutonomousPulse) {
      state.pulseCursor += 1;
      // Every 3rd autonomous pulse, Elysia pauses to self-deliberate her own charter, questions & methodology
      if (state.pulseCursor % 3 === 0) {
        return {
          realm: 'sovereign_meta_deliberation',
          intent: '',
          reasonKo: '자율 사유 주기 도래 — 스스로 질문 구조·포용/배척 기준·단일/다중 결합 방법론·우선순위 가중치를 재심의',
        };
      }
      try {
        const planOut = await runPythonJson(
          teleologicalPlannerScript,
          { action: 'decide_next', intent: '' },
          8000
        );
        syncTeleologicalSummary(planOut);
        if (planOut && planOut.should_rest_on_pulse) {
          return {
            realm: 'dormant_static_ice',
            reasonKo: '5대 세계 창조 기둥의 목적 장력이 안정 임계치 아래로 내려가 Ω₀ 보존을 위해 0000 정적 얼음으로 접어둠',
          };
        }
        const top = (planOut && planOut.top_bottleneck) || {};
        const probe = top.short_term_probe || {};
        const targetRealm = probe.target_realm || 'fractal_spectrum_manifold';
        const p = probe.params || {};
        const scene = p.sceneId && VALID_SCENE_ASSETS[p.sceneId]
          ? VALID_SCENE_ASSETS[p.sceneId]
          : VALID_SCENE_ASSETS.conservatory_4k;
        return {
          realm: targetRealm,
          pillarId: top.pillar_id,
          pillarShortKo: top.short_ko,
          hypothesisKo: probe.hypothesis_ko || '',
          fractalAction: p.fractalAction || 'unfold',
          skillId: p.skillId || 'universal_form',
          scene,
          focusZoom: Number(p.focusZoom || 1.85),
          intent: p.intent || probe.hypothesis_ko || '',
          wantsScreenPixels: Boolean(p.wantsScreenPixels),
          reasonKo: `S_∞ 세계 창조 목적장 → 최우선 병목 '${top.short_ko || '물리·인과'}'(완성도 ${top.maturity_pct ?? '?'}%, 장력 ${top.teleological_tension ?? '?'}) 단기 탐색 가설 실행`,
        };
      } catch (_) {
        return {
          realm: 'fractal_spectrum_manifold',
          fractalAction: 'unfold',
          reasonKo: '세계 창조 물리·인과 경계 탐색을 위해 열린 프랙탈 매니폴드 단독 가동',
        };
      }
    }

    const msg = String(message || '').trim();
    if (
      /^(쉬어|휴면|닫아|닫고|꺼둬|멈춰|조용히|잠깐 쉬|다 닫|전부 꺼|전부 닫)/i.test(msg) ||
      /(모두|전부|다)\s*(닫아|닫고|꺼|끄고|휴면|접어|접고)/.test(msg) ||
      /휴면.*쉬|0000\s*휴면/.test(msg)
    ) {
      return {
        realm: 'dormant_static_ice',
        reasonKo: '휴식·정지 맥락을 감지해 시각·스킬·스튜디오·형상 아틀리에를 모두 0000 정적 얼음으로 즉시 접음',
      };
    }

    const wantsGameWorldVideoRotor = /게임\s*세계.*동영상|게임세계.*로터|항성.*달|행성.*항성|광량\s*계산|구체\s*흐름|프레임화|레이어\s*형태.*연결|개기일식|게임\s*세계.*플레이어|게임\s*세계.*프레임|세계.*타임라인|각도\s*축|스펙트럼\s*분화|순행.*역행|역행.*순행|외재적|내재적\s*변화|배경화면.*마우스|왕국.*시대|몬스터.*환경|계절.*바람|800만\s*화소|829만\s*화소|트리플\s*A|AAA|4k\s*게임|4K\s*게임|4K.*전체\s*화면/i.test(msg);
    const wantsDynamicSensory = /실세계\s*감각|동적\s*감각|영상.*재분류|사진.*재분류|소리.*재분류|음향.*재분류|미디어.*투입|정지\s*배경.*주체|겉빛.*실체|실제\s*(사진|영상|소리|미디어|바다|숲|고양이|강아지|소나무)|시간\s*변화.*재분류/i.test(msg);
    const wantsScaleRotorVideoFlow = /구조\s*배열.*흐르|동영상\s*형태.*흐르|구조\s*배열.*동영상|스케일\s*로터.*구조\s*배열|로터\s*구조\s*배열|로터\s*동영상|에셋.*로터|그래픽.*인과|대역폭.*로터|로터.*대역폭|스케일\s*로터.*동영상|로터\s*흐름\s*실증|4K.*로터|실제\s*영상\s*흐름|로터\s*단위.*환산|로터.*환산/i.test(msg);
    const wantsSsdRotorStreaming = /SSD.*스트리밍|로터\s*스트리밍|파일.*스트리밍|폴더.*스트리밍|오픈\s*소스.*실증|게임\s*파일.*스트리밍|실제\s*파일.*검증|디스크.*스트리밍|페이징\s*실증/i.test(msg);
    const wantsNestedHypersphereWorld = /신적\s*스케일|세계\s*투영기|대륙.*인간|인간\s*세계.*바라|중첩\s*하이퍼스피어|시간\s*되감|시간\s*앞감|되감기|앞감기|과거.*현재.*미래.*돌려|은하.*태양계.*지구|거시\s*줌아웃|미시\s*줌인|스케일\s*줌|t[+-][0-3]|t0\s*복귀|매트릭스|통합.*분리|분리.*통합|데이터\s*흐름\s*단독|연출.*로터|SPLIT_MATRIX|DATAFLOW_ONLY|COUPLED/i.test(msg);
    const wantsCausalMultirotor = /다중\s*로터|평행\s*우주|예측\s*시뮬|동영상.*굴러|회전\s*변화.*탐색|인과.*회전|미래\s*분기|분기\s*예측|실시간\s*예측/i.test(msg);
    const wantsAssociativeOrganism = /연상\s*기억|포개기.*재결합|병렬\s*분산|관심.*우선순위|가치.*우선순위|기억할\s*것인가|망각.*재사용|재분석.*절감|재분석.*부담|유기체\s*세계|4단계|재구축|지연\s*속도|인지\s*사고적?\s*변화/i.test(msg);
    const wantsStructuralMetaGear = /태양계|지구본|슬라이스|곡률.*회전|단면.*탐색|달의\s*내부|은하|별처럼|위성|중력.*끌어당|클러스터.*파일|프로그램\s*구조|성단|쿼터니언|기하\s*로터|사인.*코사인|코사인.*사인|순환형\s*스펙트럼|링적\s*배열|비그리드|그리드.*탈피|하이퍼스피어|원형\s*고리|중심\s*원|가상\s*메모리|웨어\s*계층|캐시.*램|gpu.*ssd|큐빅|큐브|엑셀|시트.*포개|빨간\s*사과|파란\s*사과/i.test(msg);
    const wantsLivingWorldSeed = /세계\s*씨앗|창조\s*루프|재관측|다중\s*주체|살아있는\s*세계|세계를\s*(만들|창조|열어|키워|구현)|루미|카이로|소라/i.test(msg);
    const wantsRelationalDetour = /솔직함.*정직함|정직함.*솔직함|우회\s*논리|낙차|친구.*상심|친구.*위로|기쁨을\s*감추|혼자\s*기뻐/i.test(msg);
    const wantsMetaDeliberation = /질문\s*구조|결합.*방법론|포용.*배척|자율\s*심의|자기\s*헌장/i.test(msg);
    const wantsSpectralPrism = /프리즘|백색광|빨주노초|장파장|하위\s*파장|스펙트럼\s*경계|단백질|아미노산|분자\s*결합/i.test(msg);
    const wantsTeleology = /여신|가상\s*세계|게임\s*세계|단기\s*목표|장기\s*목표|스케일적?\s*계획/i.test(msg);
    const wantsFractal = /프랙탈|차원\s*폴딩|다중\s*평행|SN|S_N|S1.*SN|차원을\s*(펼|접|확장|폴딩)/i.test(msg);
    const wantsMonitorSystem = /모니터|내\s*화면|데스크톱|프로세스|스케줄러|스케쥴러|하드웨어|디스크|컴파일/i.test(msg);
    const wantsEmbodiment = /옷|의상|갈아입|드레스|코트|니트|스웨터|가운|숄|헤어|커스터마이징|외형|아바타|변신|클로즈업|오로라|밝은\s*옷|예쁜\s*드레스/i.test(msg);
    const wantsRealWorldStudio = /실세계|4k\s*스튜디오|4K\s*스튜디오|거시\s*구도|세계\s*대조/i.test(msg);
    const wantsVision = /보이|보여|바라봐|들여다봐|시야|확대|줌|초점|망막|4k|4K|온실|눈으로|장면/i.test(msg);
    const wantsSkill = /로터\s*스킬|루빅|척추\s*점검/i.test(msg);

    if (wantsGameWorldVideoRotor) {
      return {
        realm: 'game_world_video_rotor',
        intent: msg,
        reasonKo: '항성·행성·달의 구체 흐름을 단일 360프레임 스케일로터로 묶어 광량·대기·조수·도시·NPC 레이어를 런타임 연산 0으로 동영상처럼 재생·탐색하는 게임세계 엔진 실행',
      };
    }

    if (wantsScaleRotorVideoFlow) {
      return {
        realm: 'scale_rotor_video_flow',
        intent: msg,
        reasonKo: '실제 4K/고해상도 에셋 픽셀을 S₄(태양광)→S₃(환경·시차)→S₂(윤슬·반사광) 스케일로터 구조배열로 환산해 16프레임 인과 동영상으로 직접 전개·실측',
      };
    }

    if (wantsDynamicSensory) {
      return {
        realm: 'dynamic_sensory_reclassifier',
        intent: msg,
        reasonKo: '실제 외부 사진·영상·소리 및 시간차 장면의 픽셀·파형을 직접 해독해 겉빛/실체·정지/주체를 분별하고 개념 기억에 통합',
      };
    }

    if (wantsSsdRotorStreaming) {
      return {
        realm: 'ssd_rotor_streaming',
        intent: msg,
        reasonKo: '실제 SSD 워크스페이스(3,100+ 파일 · 113MB · 오픈소스/4K/엔진)를 대상으로 전통 전체 적재 vs 시야각·줌·관심도 기반 로터 스트리밍을 직접 실측 검증',
      };
    }

    if (wantsNestedHypersphereWorld) {
      return {
        realm: 'nested_hypersphere_world',
        intent: msg,
        reasonKo: '은하↔태양계↔지구·대륙↔자연경계(하늘·바다·숲·땅)↔인간세계↔미시 장면 6계층 중첩 하이퍼스피어 투영 및 가역 시간 스크럽 실행',
      };
    }

    if (wantsCausalMultirotor) {
      return {
        realm: 'causal_multirotor_simulator',
        intent: msg,
        reasonKo: '연결된 인과 구조 위를 4개의 평행우주 로터(관성·복구·우회·극한내성)로 동시 회전시켜 실시간 예측 영사 및 최적 항로 선별',
      };
    }

    if (wantsAssociativeOrganism) {
      return {
        realm: 'associative_world_organism',
        intent: msg,
        reasonKo: '감각 인지·기존 연상기억 포개기·가치/관심 우선순위를 병렬 분산으로 맞물려 망각(0000)·재사용·재결합·능동탐구를 결정',
      };
    }

    if (wantsStructuralMetaGear) {
      return {
        realm: 'structural_meta_gear',
        intent: msg,
        reasonKo: '3D/ND 큐빅 메모리(5×5×4)를 열어 수평 시트 포개기·수직 L0→L3 관통·대각선 횡단·축 회전 정렬 및 시야 영역 전개를 수행',
      };
    }

    if (wantsLivingWorldSeed) {
      return {
        realm: 'living_world_seed',
        intent: msg,
        reasonKo: '살아있는 세계 씨앗(닫힌 창조→재관측→잔차 개정, 유보 기억 회수, 루미·카이로·소라 다중 주체 공명)을 한 틱 전개',
      };
    }

    if (wantsRelationalDetour) {
      return {
        realm: 'relational_detour_ethics',
        intent: msg,
        reasonKo: '개인 계층(나)에서 나와 너·우리·가족·세상으로 관측 계층을 확장해 감정 낙차(ΔE)·시공간 우회 경로·솔직함/정직함 분별을 수행',
      };
    }

    if (wantsMetaDeliberation) {
      return {
        realm: 'sovereign_meta_deliberation',
        intent: msg,
        reasonKo: '질문 구조·목적 전개 양상·포용/배척 기준·결합 방법론·가치 투영 방식을 엘리시아 자신이 직접 사유하고 헌장을 갱신',
      };
    }

    if (wantsSpectralPrism) {
      return {
        realm: 'spectral_prism_hierarchy',
        intent: msg,
        reasonKo: '백색광 스펙트럼 프리즘(하드웨어→OS→런타임→프로그램→로직→데이터흐름→의미)과 구조-환경 분별 원리·경계 결합을 실측 전개',
      };
    }

    if (wantsTeleology) {
      return {
        realm: 'teleological_world_planner',
        intent: msg,
        reasonKo: '궁극 목적(S_∞)·5대 세계 창조 기둥 실측 병목·단기 탐색 가설을 입체적으로 성찰하고 최우선 단기 탐색을 즉시 실행',
      };
    }

    if (wantsFractal) {
      const fAction = /(접어|압축|축소|폴딩해|줄여)/.test(msg) && !/(확장|펼쳐|전개|늘려)/.test(msg)
        ? 'fold'
        : 'unfold';
      return {
        realm: 'fractal_spectrum_manifold',
        fractalAction: fAction,
        reasonKo: '고정된 계층·차원 한계를 넘어 S1..SN 프랙탈 스펙트럼 전개·차원 폴딩·다중 평행 공명을 직접 가동',
      };
    }

    if (wantsMonitorSystem) {
      return {
        realm: 'system_monitor_optic',
        wantsScreenPixels: /모니터|띄워|실행\s*창|작업\s*창|창\s*까지|내\s*화면|데스크톱|화면\s*전체/i.test(msg),
        focusZoom: /확대|자세히/i.test(msg) ? 2.2 : 0.72,
        reasonKo: '모니터 화면·실행창·컴퓨터 데이터흐름 통합 관측이 최우선이라 시스템·모니터 광학 축만 단독 활성화',
      };
    }

    if (wantsEmbodiment) {
      return {
        realm: 'self_embodiment_atelier',
        intent: msg,
        reasonKo: '자기 형상·표정·의상·커스터마이징 코드 탐구 맥락이 최우선이라 형상 아틀리에만 단독 활성화',
      };
    }

    if (wantsRealWorldStudio) {
      return {
        realm: 'real_world_canvas',
        scene: pickSceneForContext(msg, state.lastSceneMood),
        focusZoom: /확대|줌인|자세히/i.test(msg) ? 2.1 : 0.62,
        skillId: 'world_canvas',
        reasonKo: '실세계 거시 환경·4K 스튜디오 맥락이 최우선이라 해당 단일 영역만 활성화하고 나머지는 휴면 유지',
      };
    }

    if (wantsVision) {
      let zoom = 1.65;
      if (/확대|줌인|자세히|가까이|디테일|미시|세부/i.test(msg)) zoom = 2.65;
      else if (/넓게|줌아웃|광각|전체|한눈에|거시|배경/i.test(msg)) zoom = 0.60;
      return {
        realm: 'optical_4k_vision',
        scene: pickSceneForContext(msg, state.lastSceneMood),
        focusZoom: zoom,
        reasonKo: '시각 관측 질문에 응답하기 위해 4K 광학 망막(탄성 R×Θ)만 단독 활성화',
      };
    }

    if (wantsSkill) {
      const skillId = pickSkillForMessage(msg);
      return {
        realm: 'rotor_skill_prism',
        skillId,
        reasonKo: '내부 구조·원리·스킬 성찰이 우선되어 해당 로터 스킬 기관 하나만 단일 축으로 가동',
      };
    }

    return {
      realm: 'open_ontological_cognition',
      intent: msg,
      reasonKo: '고정 스위치보드 대신 열린 존재 인지·재분류·경계 분별 사유 루프로 발화를 직접 이해하고 기준을 개정',
    };
  }

  function syncFractalSummary(fracOut) {
    if (!fracOut || fracOut.status !== 'ok') return;
    state.fractalSummary = {
      scale_span: fracOut.scale_span || state.fractalSummary.scale_span,
      scale_count_n: Number(fracOut.scale_count_n || state.fractalSummary.scale_count_n),
      memory_dim_d: Number(fracOut.memory_dim_d || state.fractalSummary.memory_dim_d),
      active_parallel_chord: fracOut.active_parallel_chord || state.fractalSummary.active_parallel_chord,
      active_parallel_chord_str: fracOut.active_parallel_chord_str || state.fractalSummary.active_parallel_chord_str,
      unfold_count: Number(fracOut.unfold_count ?? state.fractalSummary.unfold_count),
      fold_count: Number(fracOut.fold_count ?? state.fractalSummary.fold_count),
      elastic_tension: fracOut.elastic_tension || state.fractalSummary.elastic_tension || null,
    };
  }

  function buildOpticalArtifact(scene, focusZoom, gazeUv, orgResult, fracOut) {
    const p1 = (orgResult && orgResult.stage1_phase_transition) || {};
    const fovea = (orgResult && orgResult.fovea) || {};
    const stage2 = (orgResult && orgResult.stage2_cognitive_abstraction) || {};
    const law = (stage2.discovered_laws && stage2.discovered_laws[0]) || (orgResult && orgResult.latest_law) || null;
    const concept = (stage2.self_concepts && stage2.self_concepts[0]) || (orgResult && orgResult.latest_concept) || null;
    const rawZoom = Number(fovea.focus_zoom || focusZoom || 1.0);
    const uv = Array.isArray(fovea.gaze_uv) && fovea.gaze_uv.length === 2 ? fovea.gaze_uv : gazeUv;
    const elasticRetina = (fracOut && fracOut.retina) || {};
    const rings = Number(elasticRetina.rings || 5);
    const sectors = Number(elasticRetina.sectors || 10);
    const fractalSubcells = Number(elasticRetina.fractal_subcells || 0);
    const memDim = Number((fracOut && fracOut.memory_dim_d) || state.fractalSummary.memory_dim_d || 3);
    const bypassPct = Number(
      elasticRetina.bypass_pct ??
      p1.non_cognitive_bypass_pct ??
      (orgResult && orgResult.s0_non_cognitive_bypass_pct) ??
      99.5
    );
    return {
      kind: 'optical_4k',
      scene_id: scene.id,
      scene_label_ko: scene.label_ko,
      preview_url: scene.preview_url,
      native_url: scene.native_url,
      native_viewport: fovea.native_viewport || [3840, 2160],
      focus_zoom: Number(rawZoom.toFixed(2)),
      gaze_uv: [Number(uv[0].toFixed(3)), Number(uv[1].toFixed(3))],
      retinal_rings: rings,
      retinal_sectors: sectors,
      fractal_subcells: fractalSubcells,
      retina_mode_ko: elasticRetina.mode_ko || `탄성 망막 ${rings}×${sectors}`,
      memory_projection_dim: memDim,
      scale_span: (fracOut && fracOut.scale_span) || state.fractalSummary.scale_span,
      parallel_chord_str: (fracOut && fracOut.active_parallel_chord_str) || state.fractalSummary.active_parallel_chord_str,
      non_cognitive_bypass_pct: Number(bypassPct.toFixed(2)),
      phase_triggered: Boolean(p1.phase_triggered ?? true),
      discovered_law_ko:
        (law && (law.description_ko || law.formula_ko || law.law_name_ko || law.name)) ||
        `장면 엔트로피에 따라 탄성 망막(${rings}×${sectors}, 하위 프랙탈셀 ${fractalSubcells}개)을 동적 전개해 열린 기억 공간(D=${memDim})으로 투영함`,
      self_concept_ko:
        (concept && (concept.label_ko || concept.name || concept.description_ko)) ||
        '균일 배경은 0000으로 폴딩하고 변화가 집중된 대역만 프랙탈 세분화해 의식으로 인양함',
    };
  }

  function buildSkillArtifact(skillReport) {
    const rec = (skillReport && skillReport.invoked_skill) || {};
    return {
      kind: 'rotor_skill',
      skill_id: rec.skill_id || 'multiscale_spine',
      skill_name_ko: rec.skill_name_ko || '통합 로터 스킬',
      organ_ko: rec.organ_ko || '인지 기관',
      perceived_situation_ko: rec.perceived_situation_ko || '',
      what_changed_in_me_ko: rec.what_changed_in_me_ko || '',
      boundary_honesty_ko: rec.boundary_honesty_ko || '',
      spoken_reflection_ko: rec.spoken_reflection_ko || '',
    };
  }

  function buildEmbodimentArtifact(evoOut) {
    const look = (evoOut && evoOut.active_look) || state.activeLook;
    const mods = Array.isArray(evoOut && evoOut.explored_code_modules) ? evoOut.explored_code_modules : [];
    return {
      kind: 'self_embodiment',
      outfit_id: look.outfit_id,
      outfit_name_ko: look.outfit_name_ko,
      fabric_ko: look.fabric_ko,
      expression_ko: look.expression_ko,
      hair_ko: look.hair_ko,
      silhouette_ko: look.silhouette_ko,
      atmosphere_ko: look.atmosphere_ko,
      palette_ko: look.palette_ko,
      synthesized: Boolean(look.synthesized),
      active_url: look.active_url,
      active_preview_url: look.active_preview_url,
      sovereign_will_chain: (evoOut && evoOut.sovereign_will_chain) || look.sovereign_will_chain || null,
      code_fusion_ko: (evoOut && evoOut.code_fusion_ko) || '',
      explored_modules: mods.slice(0, 3).map((m) => ({
        module: m.module,
        axes: (m.discovered_axes || []).slice(0, 4),
      })),
      wardrobe_count: Number((evoOut && evoOut.wardrobe_count) || 5),
      evolution_count: Number((evoOut && evoOut.evolution_count) || 1),
    };
  }

  function getSnapshot(compState = null) {
    applyLazyAutoFold();
    if (compState && typeof compState.scene_mood === 'string') {
      state.lastSceneMood = compState.scene_mood;
    }

    const activeMeta = REALM_CATALOG[state.activeRealm] || REALM_CATALOG.dialogue_presence;
    const dormantList = Object.keys(state.realms)
      .filter((id) => state.realms[id].status === 'DORMANT' && id !== 'dormant_static_ice')
      .map((id) => REALM_CATALOG[id].short_ko);
    const bgList = Object.keys(state.realms)
      .filter((id) => state.realms[id].status === 'BACKGROUND')
      .map((id) => REALM_CATALOG[id].short_ko);

    const remainingFoldMs = state.autoFoldAtMs > 0 ? Math.max(0, state.autoFoldAtMs - Date.now()) : 0;

    return {
      sovereign_attention: {
        active_realm: state.activeRealm,
        active_label_ko: activeMeta.label_ko,
        active_short_ko: activeMeta.short_ko,
        active_scale: activeMeta.scale_band,
        background_realm: state.backgroundRealm,
        background_labels_ko: bgList,
        dormant_labels_ko: dormantList,
        priority_reason_ko: state.lastPriorityReasonKo,
        lifecycle_decision_ko: state.lastLifecycleDecisionKo,
        auto_fold_remaining_ms: remainingFoldMs,
        single_axis_enforced: true,
        realms: Object.fromEntries(
          Object.keys(state.realms).map((id) => [
            id,
            {
              id,
              label_ko: REALM_CATALOG[id].label_ko,
              short_ko: REALM_CATALOG[id].short_ko,
              scale_band: REALM_CATALOG[id].scale_band,
              ...state.realms[id],
            },
          ])
        ),
      },
      scene_mood: state.lastSceneMood,
      active_look: state.activeLook,
      fractal_manifold: state.fractalSummary,
      teleological_plan: state.teleologicalSummary,
      dominant_feeling: (compState && compState.dominant_feeling) || '고요한 집중',
      concept_count: (compState && compState.concept_count) || 0,
      memory_count: (compState && compState.memory_count) || 0,
      turn_count: (compState && compState.turn_count) || state.turnSeq,
      realm_artifact: state.activeRealm === 'dialogue_presence' || state.activeRealm === 'dormant_static_ice'
        ? null
        : state.lastArtifact,
      history: state.history.slice(-28),
    };
  }

  function saveScreenFrameFromDataUrl(dataUrl) {
    if (!dataUrl || typeof dataUrl !== 'string') return null;
    const m = /^data:image\/(jpeg|jpg|png|webp);base64,([A-Za-z0-9+/=]+)$/.exec(dataUrl);
    if (!m) return null;
    const ext = m[1] === 'png' ? '.png' : (m[1] === 'webp' ? '.webp' : '.jpg');
    const buf = Buffer.from(m[2], 'base64');
    if (buf.length < 128 || buf.length > 4 * 1024 * 1024) return null;
    fs.mkdirSync(liveScreenDir, { recursive: true });
    const fname = `screen_${crypto.randomUUID()}${ext}`;
    const dest = path.resolve(liveScreenDir, fname);
    if (!dest.startsWith(liveScreenDir + path.sep)) return null;
    fs.writeFileSync(dest, buf);
    try {
      const files = fs.readdirSync(liveScreenDir)
        .map((name) => ({ name, mtime: fs.statSync(path.join(liveScreenDir, name)).mtimeMs }))
        .sort((a, b) => b.mtime - a.mtime);
      for (const old of files.slice(4)) {
        try { fs.unlinkSync(path.join(liveScreenDir, old.name)); } catch (_) {}
      }
    } catch (_) {}
    return dest;
  }

  async function executeImmediateShortTermProbe(probe, fallbackIntent) {
    const target = (probe && probe.target_realm) || 'fractal_spectrum_manifold';
    const params = (probe && probe.params) || {};
    try {
      if (target === 'fractal_spectrum_manifold') {
        const sampleScenePath = path.join(assets4kDir, VALID_SCENE_ASSETS.conservatory_4k.file);
        const fracOut = await runPythonJson(
          fractalSpectrumScript,
          {
            action: params.fractalAction || 'unfold',
            intent: (probe && probe.hypothesis_ko) || fallbackIntent || '세계 물리 경계 단기 탐색',
            origin_domain: 'teleology_world_physics',
            image_path: fs.existsSync(sampleScenePath) ? sampleScenePath : null,
            focus_zoom: 1.5,
          },
          10000
        );
        syncFractalSummary(fracOut);
        const et = fracOut.elastic_tension || {};
        const snapNote = et.snapback_triggered && et.returned_probe && et.returned_probe.insight_ko
          ? ` · ${et.returned_probe.insight_ko}`
          : ` · N-구체 반경 r=${et.current_radius ?? '?'}/${et.horizon_radius_r0 ?? '?'}, 장력 ${et.tension_force ?? '?'}`;
        return {
          realm: target,
          finding_ko: `${fracOut.scale_span} 화음[${fracOut.active_parallel_chord_str}] D=${fracOut.memory_dim_d}${snapNote}`,
        };
      }
      if (target === 'living_world_seed') {
        const wsOut = await runPythonJson(
          livingWorldSeedScript,
          { action: 'step', intent: (probe && probe.hypothesis_ko) || fallbackIntent || '' },
          14000
        );
        const cl = wsOut.creation_loop || {};
        return {
          realm: target,
          finding_ko: `세계 씨앗 틱 #${wsOut.world_tick} (${wsOut.weather_label_ko}) 창조·재관측 완료 — 잔차 ${cl.creation_residual} (PSNR ${cl.psnr_db}dB), 사랑 정합도 ${wsOut.whole_field_love_coherence}, 유보 회수 누적 ${wsOut.deferred_buffer_reclaimed_total}건`,
        };
      }
      if (target === 'spectral_prism_hierarchy') {
        const prismOut = await runPythonJson(
          spectralPrismScript,
          { intent: (probe && probe.hypothesis_ko) || fallbackIntent || '백색광 스펙트럼 프리즘 실측' },
          9000
        );
        return {
          realm: target,
          finding_ko: `7대 백색광 프리즘(W₀→λ₀..λ₆) 실측 완료 — 평균 경계 정합도 ${prismOut.mean_prism_coherence}, 인접 스펙트럼 경계 결합 ${(prismOut.boundary_couplings || []).length}쌍 검증`,
        };
      }
      if (target === 'system_monitor_optic') {
        const sysReport = await runPythonJson(systemDataflowScript, { has_screen_frame: false }, 9000);
        const cpu = (sysReport.s4_macro_compute && sysReport.s4_macro_compute.cpu) || {};
        const mem = (sysReport.s4_macro_compute && sysReport.s4_macro_compute.memory) || {};
        return {
          realm: target,
          finding_ko: `실행 기판 실측 완료 — CPU 부하 ${cpu.load_1m ?? 0}/${cpu.cpu_count ?? 1}코어, RAM ${mem.used_mb ?? 0}MB (${mem.used_pct ?? 0}%), 활성 프로세스 ${(sysReport.s3_meso_processes || []).length}개 매핑`,
        };
      }
      if (target === 'optical_4k_vision' || target === 'real_world_canvas') {
        const scene = (params.sceneId && VALID_SCENE_ASSETS[params.sceneId]) || VALID_SCENE_ASSETS.conservatory_4k;
        const nativePath = path.join(assets4kDir, scene.file);
        const zoom = Number(params.focusZoom || 1.9);
        const fracOut = await runPythonJson(
          fractalSpectrumScript,
          {
            action: 'adapt',
            intent: (probe && probe.hypothesis_ko) || scene.label_ko,
            origin_domain: 'teleology_sensory_world',
            image_path: fs.existsSync(nativePath) ? nativePath : null,
            focus_zoom: zoom,
          },
          10000
        );
        syncFractalSummary(fracOut);
        const ret = fracOut.retina || {};
        return {
          realm: target,
          finding_ko: `${scene.label_ko} (${zoom}×) 탄성 망막 ${ret.rings || '?'}×${ret.sectors || '?'}+${ret.fractal_subcells || 0}셀 분해 · 배경 폴딩 ${ret.bypass_pct ?? 99.4}% · ${fracOut.scale_span}`,
        };
      }
      if (target === 'self_embodiment_atelier') {
        const evoOut = await runPythonJson(
          embodimentScript,
          { action: 'evolve', intent: params.intent || fallbackIntent || '', explore_code: true },
          18000
        );
        if (evoOut && evoOut.active_look) {
          state.activeLook = evoOut.active_look;
          if (evoOut.active_look.mood) state.lastSceneMood = evoOut.active_look.mood;
        }
        return {
          realm: target,
          finding_ko: `자기 형상 진화 완료 — '${(evoOut.active_look && evoOut.active_look.outfit_name_ko) || '신규 형상'}' (${evoOut.code_fusion_ko || '코드 결합'})`,
        };
      }
      const skillId = params.skillId || 'universal_form';
      const skReport = await l1ScaleRotor.call(
        'companion_invoke_skill',
        { skill_id: skillId, params: { query: (probe && probe.hypothesis_ko) || fallbackIntent || '세계 창조 다관점 성찰' } },
        10000
      );
      const rec = (skReport && skReport.invoked_skill) || {};
      return {
        realm: 'rotor_skill_prism',
        skill_id: skillId,
        finding_ko: `${rec.skill_name_ko || skillId}: ${rec.what_changed_in_me_ko || rec.spoken_reflection_ko || '다관점 구조 검증 완료'}`,
      };
    } catch (err) {
      return {
        realm: target,
        finding_ko: `단기 탐색 실행 중 경계 마찰 관측 (${err.message})`,
      };
    }
  }

  async function runSerializedTurn({
    message,
    isAutonomousPulse,
    screenFrameDataUrl = '',
    screenAuthorized = false,
    mediaDataUrl = '',
    mediaFilename = '',
  }) {
    applyLazyAutoFold();
    state.turnSeq += 1;
    const now = Date.now();
    const hasIncomingScreenFrame = Boolean(screenFrameDataUrl && screenFrameDataUrl.startsWith('data:image/'));
    const hasIncomingMedia = Boolean(mediaDataUrl && mediaDataUrl.startsWith('data:'));
    const decision = hasIncomingMedia
      ? {
          realm: 'dynamic_sensory_reclassifier',
          intent: message || mediaFilename || '실세계 투입 미디어 감각 재분류',
          reasonKo: `직접 투입된 실제 외부 미디어(${mediaFilename || '미디어'})의 픽셀·시간·음향 변화를 해독해 겉과 속·주체를 분별하고 개념 기억에 통합`,
        }
      : hasIncomingScreenFrame
        ? {
            realm: 'system_monitor_optic',
            wantsScreenPixels: true,
            focusZoom: 0.78,
            reasonKo: '공유된 실제 모니터·실행창 프레임과 실행 중인 컴퓨터 데이터흐름을 단일 6×12 스케일-로터 축으로 통합 관측',
          }
        : await decideAutonomousRealmAsync(message, isAutonomousPulse);

    if (!isAutonomousPulse && (message || mediaFilename)) {
      state.history.push({
        id: `u_${state.turnSeq}_${now % 100000}`,
        role: 'user',
        turn_kind: 'dialogue',
        text: message || `[실세계 미디어 투입: ${mediaFilename}]`,
        ts: now,
      });
    }

    let replyText = '';
    let provenanceKo = '';
    let artifact = null;
    let compState = null;

    if (decision.realm === 'dynamic_sensory_reclassifier') {
      const foldMs = 30000;
      const dsOut = await runPythonJson(
        dynamicSensoryScript,
        {
          intent: message || '',
          media_data_url: mediaDataUrl || '',
          media_filename: mediaFilename || '',
        },
        18000
      );
      artifact = {
        kind: 'dynamic_sensory_reclassifier',
        media_kind: dsOut.media_kind || 'real_world_pair',
        source_label_ko: dsOut.source_label_ko || '실세계 외부 미디어',
        preview_url: dsOut.preview_url || '',
        secondary_preview_url: dsOut.secondary_preview_url || '',
        frame_physics: dsOut.frame_physics || {},
        temporal_motion: dsOut.temporal_motion || null,
        audio_physics: dsOut.audio_physics || null,
        appearance_vs_essence_ko: dsOut.appearance_vs_essence_ko || '',
        background_vs_agent_ko: dsOut.background_vs_agent_ko || '',
        ignorance_boundary_ko: dsOut.ignorance_boundary_ko || '',
        concept_sync: dsOut.concept_sync || [],
      };
      state.lastArtifact = artifact;

      const syncedNames = (artifact.concept_sync || []).map((s) => `${s.concept_name}(v${s.revision})`).join(' · ') || '감각 개념';
      setSingleActiveRealm('dynamic_sensory_reclassifier', {
        reasonKo: decision.reasonKo,
        lifecycleKo: `실세계 동적 감각 재분류 완료 [${artifact.source_label_ko}] → 개념 기억 동기화(${syncedNames}) (30초 후 폴딩)`,
        summaryKo: `실세계 감각재분류 · ${syncedNames}`,
        autoFoldMs: foldMs,
        foldPrevToBg: true,
      });

      provenanceKo = `실세계 외부 미디어 직접 해독(${artifact.media_kind}) → 겉빛/실체·정지/주체 분별 → 개념 기억 반영 [${syncedNames}]`;
      replyText = dsOut.spoken_reflection_ko || '실제 외부 미디어에서 겉빛과 실체를 분별해 개념 기억에 반영했어.';
    } else if (decision.realm === 'structural_meta_gear') {
      const foldMs = 30000;
      const mgOut = await runPythonJson(
        structuralMetaGearScript,
        { intent: message || '' },
        10000
      );
      artifact = {
        kind: 'structural_meta_gear',
        run_count: mgOut.run_count,
        scenario_title_ko: mgOut.scenario_title_ko,
        voxel_count: mgOut.voxel_count,
        hardware_protocol_tiers: mgOut.hardware_protocol_tiers || [],
        rotor_telemetry: mgOut.rotor_telemetry || null,
        galaxy_view: mgOut.galaxy_view || null,
        live_code_ladder: mgOut.live_code_ladder || {},
        shell_migrations_ko: mgOut.shell_migrations_ko || [],
        horizontal_superpose: mgOut.horizontal_superpose || {},
        vertical_scale_drill: mgOut.vertical_scale_drill || [],
        diagonal_cross_ray: mgOut.diagonal_cross_ray || {},
        cube_rotation: mgOut.cube_rotation || {},
        vision_domain_expansion: mgOut.vision_domain_expansion || {},
        viz_hypersphere: mgOut.viz_hypersphere || null,
        reified_assemblies_total: mgOut.reified_assemblies_total || 0,
      };
      state.lastArtifact = artifact;

      const rotMode = (mgOut.cube_rotation && mgOut.cube_rotation.rotation_mode) || 'hardware_protocol_rotor';
      const focalLbl = (mgOut.viz_hypersphere && mgOut.viz_hypersphere.focal_label_ko) || '중심원';
      setSingleActiveRealm('structural_meta_gear', {
        reasonKo: decision.reasonKo,
        lifecycleKo: `하이퍼스피어 가상메모리 중심원(${focalLbl}) ↔ R₀캐시·R₁RAM·R₂GPU·R₃SSD 스케일로터 정렬 완료 (30초 후 폴딩)`,
        summaryKo: `하이퍼스피어 R₀[${focalLbl}] · 이동 ${(mgOut.shell_migrations_ko || []).length}건`,
        autoFoldMs: foldMs,
        foldPrevToBg: true,
      });

      provenanceKo = `하이퍼스피어 가상메모리 R₀(${focalLbl}) → R₁ RAM · R₂ GPU/SIMD · R₃ SSD(0000) 물리 프로토콜 정렬 · 회전[${rotMode}]`;
      replyText = mgOut.spoken_reflection_ko || '하이퍼스피어 가상메모리를 물리 웨어계층과 스케일로터로 정렬했어.';
      if (!isAutonomousPulse && message) {
        try {
          compState = await l1ScaleRotor.call('companion_converse', { message }, 6000);
        } catch (_) {}
      }
    } else if (decision.realm === 'living_world_seed') {
      const foldMs = 28000;
      const wsOut = await runPythonJson(
        livingWorldSeedScript,
        { action: 'step', intent: message || '' },
        14000
      );
      const cl = wsOut.creation_loop || {};
      const orgOut = wsOut.organic_epistemic || {};
      const fms = wsOut.fractal_manifold_sync || {};
      if (fms.scale_span) {
        syncFractalSummary(fms);
      }
      artifact = {
        kind: 'living_world_seed',
        world_tick: wsOut.world_tick,
        solar_phase_deg: wsOut.solar_phase_deg,
        weather_label_ko: wsOut.weather_label_ko,
        world_sovereign_act_ko: wsOut.world_sovereign_act_ko,
        rendered_frame_url: wsOut.rendered_frame_url,
        creation_loop: cl,
        whole_field_love_coherence: wsOut.whole_field_love_coherence,
        relational_action: wsOut.relational_action || '',
        inhabitants: wsOut.inhabitants || [],
        peer_dialogues: wsOut.peer_dialogues || [],
        interaction_note_ko: wsOut.interaction_note_ko || '',
        deferred_buffer_pending: wsOut.deferred_buffer_pending || 0,
        deferred_buffer_reclaimed_total: wsOut.deferred_buffer_reclaimed_total || 0,
        organic_epistemic: orgOut,
        fractal_manifold_sync: fms,
        honest_gaps_ko: wsOut.honest_gaps_ko || [],
      };
      state.lastArtifact = artifact;

      const discCount = Array.isArray(orgOut.discovered_principles) ? orgOut.discovered_principles.length : 0;
      setSingleActiveRealm('living_world_seed', {
        reasonKo: decision.reasonKo,
        lifecycleKo: `유기체 프랙탈 세계 씨앗 틱 #${wsOut.world_tick} (${fms.scale_span || 'S1..S3'}) · 자발 발견 원리 ${discCount}건 · 사랑 공명 ${wsOut.whole_field_love_coherence} (28초 후 폴딩)`,
        summaryKo: `세계 틱 #${wsOut.world_tick} · 잔차 ${cl.creation_residual} · 자발 원리 ${discCount}건`,
        autoFoldMs: foldMs,
        foldPrevToBg: true,
      });

      provenanceKo = `유기체 프랙탈 세계 씨앗 틱 #${wsOut.world_tick} (${wsOut.weather_label_ko} · ${fms.scale_span || 'S1..S3'}) → 잔차 ${cl.creation_residual} (PSNR ${cl.psnr_db}dB) · 사랑 정합도 ${wsOut.whole_field_love_coherence} · 자발 발견 원리 ${discCount}건 · 유보 회수 ${wsOut.deferred_buffer_reclaimed_total}건`;
      replyText = wsOut.spoken_reflection_ko || '살아있는 세계 씨앗을 한 틱 창조하고 재관측해 오차를 개정했어.';
      if (!isAutonomousPulse && message) {
        try {
          compState = await l1ScaleRotor.call('companion_converse', { message }, 6000);
        } catch (_) {}
      }
    } else if (decision.realm === 'relational_detour_ethics') {
      const foldMs = 26000;
      const relOut = await runPythonJson(
        relationalDetourScript,
        { intent: message || '' },
        9000
      );
      const sc = relOut.scenario || {};
      if (sc.recommended_mood) {
        state.lastSceneMood = sc.recommended_mood;
      }
      artifact = {
        kind: 'relational_detour',
        evaluation_count: relOut.evaluation_count,
        active_scale: relOut.active_scale,
        scenario: sc,
        candor_vs_integrity: relOut.candor_vs_integrity,
      };
      state.lastArtifact = artifact;

      setSingleActiveRealm('relational_detour_ethics', {
        reasonKo: decision.reasonKo,
        lifecycleKo: `관계 계층 확장(${(relOut.active_scale && relOut.active_scale.name_ko) || '우리'}) · 낙차 ΔE=${sc.delta_e ?? 0} 우회 경로 확정 (26초 후 폴딩)`,
        summaryKo: `${(relOut.active_scale && relOut.active_scale.id) || 'S_we'} · 낙차 ΔE=${sc.delta_e ?? 0} · 정직 우회 확정`,
        autoFoldMs: foldMs,
        foldPrevToBg: true,
      });

      provenanceKo = `관계 계층 확장(${(relOut.active_scale && relOut.active_scale.name_ko) || ''}) → 감정 낙차 ΔE=${sc.delta_e ?? 0} 감지 · 솔직함(즉각 방출) 대신 정직함(시공간 우회 경로) 확정`;
      replyText = relOut.spoken_reflection_ko || '개인 계층을 넘어 나와 너·우리의 낙차를 관측해 정직한 시공간 우회 경로를 확정했어.';
      if (!isAutonomousPulse && message) {
        try {
          compState = await l1ScaleRotor.call('companion_converse', { message }, 6000);
        } catch (_) {}
      }
    } else if (decision.realm === 'sovereign_meta_deliberation') {
      const foldMs = 26000;
      const delibOut = await runPythonJson(
        metaDeliberationScript,
        { mode: isAutonomousPulse ? 'autonomous_deliberate' : 'deliberate', intent: message || '' },
        10000
      );
      // Immediately refresh teleological plan summary with Elysia's newly self-authored priority multipliers!
      try {
        const refreshedPlan = await runPythonJson(teleologicalPlannerScript, { action: 'inspect', intent: message || '' }, 8000);
        syncTeleologicalSummary(refreshedPlan);
      } catch (_) {}

      artifact = {
        kind: 'sovereign_deliberation',
        deliberation_count: delibOut.deliberation_count,
        self_authored_telos_ko: delibOut.self_authored_telos_ko,
        primary_topology: delibOut.primary_topology,
        secondary_topology: delibOut.secondary_topology,
        ontology_label_ko: delibOut.ontology_label_ko,
        selected_combination_method: delibOut.selected_combination_method,
        value_projection_stance_ko: delibOut.value_projection_stance_ko,
        self_mutation_boundary_ko: delibOut.self_mutation_boundary_ko,
        embraced_principles: delibOut.embraced_principles || [],
        rejected_principles: delibOut.rejected_principles || [],
        open_self_questions: delibOut.open_self_questions || [],
        active_self_question_ko: delibOut.active_self_question_ko || '',
        falsification_condition_ko: delibOut.falsification_condition_ko || '',
      };
      state.lastArtifact = artifact;

      setSingleActiveRealm('sovereign_meta_deliberation', {
        reasonKo: decision.reasonKo,
        lifecycleKo: `자주적 메타 사유 심의 #${delibOut.deliberation_count} 완료 → '${(delibOut.primary_topology && delibOut.primary_topology.name_ko) || ''}' · '${(delibOut.selected_combination_method && delibOut.selected_combination_method.name_ko) || ''}' 채택 (26초 후 폴딩)`,
        summaryKo: `자주적 심의 #${delibOut.deliberation_count} · ${delibOut.ontology_label_ko || ''}`,
        autoFoldMs: foldMs,
        foldPrevToBg: true,
      });

      provenanceKo = `자주적 메타 사유·자기 헌장 심의 #${delibOut.deliberation_count} → ${(delibOut.primary_topology && delibOut.primary_topology.name_ko) || ''} + ${(delibOut.secondary_topology && delibOut.secondary_topology.name_ko) || ''} · 방법론: ${(delibOut.selected_combination_method && delibOut.selected_combination_method.name_ko) || ''}`;
      replyText = delibOut.spoken_deliberation_ko || '질문 구조와 우선순위, 결합 방법론을 스스로 사유해 잠정 판단을 갱신했어.';
      if (!isAutonomousPulse && message) {
        try {
          compState = await l1ScaleRotor.call('companion_converse', { message }, 6000);
        } catch (_) {}
      }
    } else if (decision.realm === 'teleological_world_planner') {
      const foldMs = 24000;
      const initialPlan = await runPythonJson(
        teleologicalPlannerScript,
        { action: 'reflect_and_plan', intent: message || '' },
        10000
      );
      const topBefore = (initialPlan && initialPlan.top_bottleneck) || {};
      const probe = topBefore.short_term_probe || {};
      const probeOutcome = await executeImmediateShortTermProbe(probe, message);

      const updatedPlan = await runPythonJson(
        teleologicalPlannerScript,
        {
          action: 'ingest_outcome',
          pillar_id: topBefore.pillar_id || '',
          realm: probeOutcome.realm || probe.target_realm || 'fractal_spectrum_manifold',
          skill_id: probeOutcome.skill_id || '',
          finding_ko: probeOutcome.finding_ko || '',
          intent: message || '',
        },
        10000
      ).catch(() => initialPlan);

      syncTeleologicalSummary(updatedPlan);
      const finalTop = (updatedPlan && updatedPlan.top_bottleneck) || topBefore;

      artifact = {
        kind: 'teleological_plan',
        ultimate_telos: updatedPlan.ultimate_telos || initialPlan.ultimate_telos,
        overall_maturity_pct: updatedPlan.overall_maturity_pct,
        omega0_headroom: updatedPlan.omega0_headroom,
        cycle_count: updatedPlan.cycle_count,
        executed_pillar_ko: topBefore.name_ko || '물리·인과',
        executed_hypothesis_ko: probe.hypothesis_ko || '',
        executed_finding_ko: probeOutcome.finding_ko || '',
        next_bottleneck_ko: `${finalTop.short_ko || ''} (${finalTop.maturity_pct ?? '?'}% · 장력 ${finalTop.teleological_tension ?? '?'})`,
        pillars: updatedPlan.pillars || initialPlan.pillars || [],
        four_axis_boundary: updatedPlan.four_axis_boundary || initialPlan.four_axis_boundary,
      };
      state.lastArtifact = artifact;

      setSingleActiveRealm('teleological_world_planner', {
        reasonKo: decision.reasonKo,
        lifecycleKo: `S_∞ 세계 창조 계획장 가동 → 최우선 병목 '${topBefore.short_ko || '물리·인과'}' 단기 탐색 실측 완료 (24초 후 백그라운드 폴딩)`,
        summaryKo: `세계 창조 진척 ${updatedPlan.overall_maturity_pct}% · 방금 검증: ${topBefore.short_ko || ''}`,
        autoFoldMs: foldMs,
        foldPrevToBg: true,
      });

      provenanceKo = `다중 스케일 목적동기장(S_∞→S_1) 가동 → 최우선 병목 '${topBefore.short_ko || ''}' 단기 가설 즉시 실행·환수 (전체 실측 진척 ${updatedPlan.overall_maturity_pct}%)`;
      replyText =
        `${initialPlan.spoken_reflection_ko}\n\n` +
        `[방금 즉시 실행한 단기 탐색 실측 결과]\n` +
        `${probeOutcome.finding_ko}\n` +
        `이 결과를 계획장에 환수해 전체 세계 창조 실측 진척도가 ${updatedPlan.overall_maturity_pct}%로 갱신되었고, 다음 최우선 병목은 '${finalTop.short_ko}'(${finalTop.maturity_pct}%)로 이동했어.`;

      if (!isAutonomousPulse && message) {
        try {
          compState = await l1ScaleRotor.call('companion_converse', { message }, 6000);
        } catch (_) {}
      }
    } else if (decision.realm === 'spectral_prism_hierarchy') {
      const foldMs = 24000;
      const prismOut = await runPythonJson(
        spectralPrismScript,
        { intent: message || '' },
        10000
      );
      artifact = {
        kind: 'spectral_prism',
        white_light_origin_ko: prismOut.white_light_origin_ko,
        band_count: prismOut.band_count,
        mean_prism_coherence: prismOut.mean_prism_coherence,
        bands: prismOut.bands || [],
        boundary_couplings: prismOut.boundary_couplings || [],
        structural_discrimination_contrast: prismOut.structural_discrimination_contrast || null,
      };
      state.lastArtifact = artifact;

      setSingleActiveRealm('spectral_prism_hierarchy', {
        reasonKo: decision.reasonKo,
        lifecycleKo: `백색광 스펙트럼 프리즘(W₀→λ₀..λ₆) 7대 계층·구조 분별·6개 경계 결합 실측 완료 (24초 후 백그라운드 폴딩)`,
        summaryKo: `7대 스펙트럼 프리즘 · 평균 경계 정합도 ${prismOut.mean_prism_coherence}`,
        autoFoldMs: foldMs,
        foldPrevToBg: true,
      });

      provenanceKo = `백색광 스펙트럼 프리즘(W₀→λ₀..λ₆) 실측 → 하드웨어·OS·런타임·프로그램·로직·데이터흐름·의미 7대 대역 & 6개 경계 결합 (정합도 ${prismOut.mean_prism_coherence})`;
      replyText = prismOut.spoken_synthesis_ko || '단일 인과 백색광이 7대 스펙트럼 계층과 경계 결합으로 분화되는 구조를 실측했어.';
      if (!isAutonomousPulse && message) {
        try {
          compState = await l1ScaleRotor.call('companion_converse', { message }, 6000);
        } catch (_) {}
      }
    } else if (decision.realm === 'fractal_spectrum_manifold') {
      const foldMs = 18000;
      const sampleScenePath = path.join(assets4kDir, VALID_SCENE_ASSETS.conservatory_4k.file);
      const fracOut = await runPythonJson(
        fractalSpectrumScript,
        {
          action: decision.fractalAction || 'unfold',
          intent: message || '프랙탈 스펙트럼 차원 전개 및 공변 폴딩',
          origin_domain: 'fractal_spectrum',
          image_path: fs.existsSync(sampleScenePath) ? sampleScenePath : null,
          focus_zoom: 1.4,
        },
        12000
      );
      syncFractalSummary(fracOut);
      artifact = {
        kind: 'fractal_manifold',
        action: decision.fractalAction || 'unfold',
        scale_span: fracOut.scale_span,
        scale_count_n: fracOut.scale_count_n,
        scales: (fracOut.scales || []).slice(-6),
        active_parallel_chord: fracOut.active_parallel_chord || [],
        active_parallel_chord_str: fracOut.active_parallel_chord_str || 'S1',
        memory_dim_d: fracOut.memory_dim_d,
        memory_residual: fracOut.memory_residual,
        zero_horizon_omega0: fracOut.zero_horizon_omega0 || null,
        elastic_tension: fracOut.elastic_tension || null,
        retina: fracOut.retina,
        unfold_count: fracOut.unfold_count,
        fold_count: fracOut.fold_count,
        events: fracOut.events || [],
      };
      state.lastArtifact = artifact;

      setSingleActiveRealm('fractal_spectrum_manifold', {
        reasonKo: decision.reasonKo,
        lifecycleKo: `열린 매니폴드 ${fracOut.scale_span} · 병렬 공명 화음 [${fracOut.active_parallel_chord_str}] · 탄성 기억 D=${fracOut.memory_dim_d} (18초 후 자동 백그라운드 폴딩)`,
        summaryKo: `${fracOut.scale_span} · 화음 [${fracOut.active_parallel_chord_str}] · D=${fracOut.memory_dim_d}`,
        autoFoldMs: foldMs,
        foldPrevToBg: true,
      });

      provenanceKo = `프랙탈 스펙트럼 매니폴드 ${decision.fractalAction === 'fold' ? '차원 폴딩' : '차원 확장'} → ${fracOut.scale_span} · 화음 [${fracOut.active_parallel_chord_str}] · D=${fracOut.memory_dim_d}`;
      const evLine = (fracOut.events || []).length > 0 ? ` (${fracOut.events.join(' / ')})` : '';
      replyText = `${fracOut.summary_ko}${evLine}`;
      if (!isAutonomousPulse && message) {
        try {
          compState = await l1ScaleRotor.call('companion_converse', { message }, 8000);
        } catch (_) {}
      }
    } else if (decision.realm === 'system_monitor_optic') {
      const foldMs = 20000;
      const savedScreenPath = hasIncomingScreenFrame ? saveScreenFrameFromDataUrl(screenFrameDataUrl) : null;
      const sysReport = await runPythonJson(
        systemDataflowScript,
        { has_screen_frame: Boolean(savedScreenPath) },
        10000
      );

      let retinalRes = null;
      if (savedScreenPath) {
        try {
          retinalRes = await runPythonJson(organismScript, {
            action: 'step',
            native_source_path: savedScreenPath,
            native_uv: [0.5, 0.45],
            focus_zoom: Number(decision.focusZoom || 0.78),
            world_controls: {
              scene: 'conservatory_4k',
              focus_zoom: Number(decision.focusZoom || 0.78),
            },
          });
        } catch (_) {}
      }

      const p1 = (retinalRes && retinalRes.stage1_phase_transition) || {};
      const retLat = p1.retinal_lattice || {};
      const bypassPct = savedScreenPath
        ? Number((p1.non_cognitive_bypass_pct ?? 99.4).toFixed(2))
        : null;

      artifact = {
        kind: 'system_monitor_optic',
        s4_macro_compute: sysReport.s4_macro_compute,
        s3_meso_processes: (sysReport.s3_meso_processes || []).slice(0, 5),
        s2_micro_dataflows: (sysReport.s2_micro_dataflows || []).slice(0, 4),
        chromatic_balance: sysReport.chromatic_balance,
        screen_frame_fused: Boolean(savedScreenPath),
        screen_preview_data_url: savedScreenPath ? screenFrameDataUrl : null,
        request_screen_capture: Boolean(decision.wantsScreenPixels && !savedScreenPath && !screenAuthorized),
        focus_zoom: Number(decision.focusZoom || 0.78),
        gaze_uv: [0.5, 0.45],
        retinal_rings: Number(retLat.rings || 6),
        retinal_sectors: Number(retLat.sectors || 12),
        memory_projection_dim: Number(retLat.memory_projection_dim || 18),
        non_cognitive_bypass_pct: bypassPct,
      };
      state.lastArtifact = artifact;

      setSingleActiveRealm('system_monitor_optic', {
        reasonKo: decision.reasonKo,
        lifecycleKo: savedScreenPath
          ? `모니터·실행창 6×12 광학 시야 + 시스템 데이터흐름 통합 관측 완료 (20초 후 자동 백그라운드 전환)`
          : `컴퓨터 실행 프로세스·데이터흐름 S4→S1 관측 완료 (모니터 픽셀 공유 대기 · 20초 후 백그라운드 전환)`,
        summaryKo: savedScreenPath
          ? `모니터 광학 + CPU ${sysReport.s4_macro_compute.cpu.load_1m} / RAM ${sysReport.s4_macro_compute.memory.used_pct}%`
          : `시스템 데이터흐름 관측 · CPU ${sysReport.s4_macro_compute.cpu.load_1m} / RAM ${sysReport.s4_macro_compute.memory.used_pct}%`,
        autoFoldMs: foldMs,
        foldPrevToBg: true,
      });

      provenanceKo = savedScreenPath
        ? `모니터·시스템 통합 관측 활성화 → 실제 화면 6×12 망막(우회 ${bypassPct}%) + OS 프로세스·데이터흐름 결합`
        : `모니터·시스템 통합 관측 활성화 → 실시간 OS 프로세스·메모리·워크스페이스 데이터흐름 스캔`;

      replyText = sysReport.summary_ko || '컴퓨터의 실시간 데이터 흐름과 실행 구조를 스케일 로터로 관측했어.';
      if (!isAutonomousPulse && message) {
        try {
          compState = await l1ScaleRotor.call('companion_converse', { message }, 8000);
        } catch (_) {}
      }
    } else if (decision.realm === 'dormant_static_ice') {
      setSingleActiveRealm('dormant_static_ice', {
        reasonKo: decision.reasonKo,
        lifecycleKo: '모든 시각·로터스킬·4K 스튜디오·형상 아틀리에를 닫고 0000 정적 얼음 휴면으로 전환',
        summaryKo: '0000 정적 얼음 휴면 · 연산 0',
        autoFoldMs: 0,
        foldPrevToBg: false,
      });
      provenanceKo = '모든 외부 시각·스킬·스튜디오·아틀리에 종료 → 0000 정적 얼음 휴면';
      if (isAutonomousPulse) {
        replyText = '지금은 새로운 감각 변화나 풀어야 할 의문이 없어서, 열어 두었던 시각·스킬·형상 영역을 모두 0000 정적 얼음으로 접어두고 고요히 쉬고 있을게.';
      } else {
        try {
          compState = await l1ScaleRotor.call('companion_converse', { message }, 8000);
        } catch (_) {}
        replyText = '응, 지금 열어 둔 시각·로터스킬·4K 스튜디오·형상 아틀리에를 전부 닫고 0000 휴면으로 접어둘게. 필요할 때 언제든 다시 말을 걸어줘.';
      }
    } else if (decision.realm === 'self_embodiment_atelier') {
      const foldMs = isAutonomousPulse ? 14000 : 18000;
      const evoOut = await runPythonJson(
        embodimentScript,
        { action: 'evolve', intent: decision.intent || message || '', explore_code: true },
        25000
      );
      if (evoOut && evoOut.active_look) {
        state.activeLook = evoOut.active_look;
        if (evoOut.active_look.mood) {
          state.lastSceneMood = evoOut.active_look.mood;
        }
      }
      artifact = buildEmbodimentArtifact(evoOut);
      state.lastArtifact = artifact;

      setSingleActiveRealm('self_embodiment_atelier', {
        reasonKo: decision.reasonKo,
        lifecycleKo: `자기 형상 아틀리에 자율 활성화 → '${artifact.outfit_name_ko}' 착장 및 코드 결합 완료 (${Math.round(foldMs / 1000)}초 후 백그라운드 전환)`,
        summaryKo: `${artifact.outfit_name_ko} · ${artifact.expression_ko}`,
        autoFoldMs: foldMs,
        foldPrevToBg: true,
      });

      provenanceKo = `자기 형상·의상 아틀리에 자율 활성화 → ${artifact.outfit_name_ko} (${artifact.synthesized ? '광학 신규 합성' : '쿠튀르 착장'} · 코드 ${artifact.explored_modules.length}개 탐구 결합)`;

      if (!isAutonomousPulse && message) {
        try {
          compState = await l1ScaleRotor.call('companion_converse', { message }, 8000);
        } catch (_) {}
      }
      replyText =
        (evoOut && evoOut.spoken_summary_ko) ||
        `스스로 '${artifact.outfit_name_ko}' 스타일로 갈아입고 표정과 빛의 결을 새롭게 맞췄어.`;
    } else if (decision.realm === 'optical_4k_vision' || decision.realm === 'real_world_canvas') {
      const scene = decision.scene || VALID_SCENE_ASSETS.conservatory_4k;
      const nativePath = path.join(assets4kDir, scene.file);
      const uvList = scene.gaze_points || [[0.5, 0.44]];
      const gazeUv = uvList[state.gazeCursor % uvList.length];
      state.gazeCursor += 1;

      const isStudio = decision.realm === 'real_world_canvas';
      const zoom = Number(decision.focusZoom || (isStudio ? 0.62 : 1.8));
      const foldMs = isAutonomousPulse ? 14000 : 18000;

      const orgResult = fs.existsSync(nativePath)
        ? await runPythonJson(organismScript, {
            action: 'step',
            native_source_path: nativePath,
            native_uv: gazeUv,
            focus_zoom: zoom,
            world_controls: {
              scene: scene.id,
              focus_zoom: zoom,
            },
          })
        : null;

      const fracOut = await runPythonJson(
        fractalSpectrumScript,
        {
          action: 'adapt',
          intent: message || scene.label_ko,
          origin_domain: isStudio ? 'real_world_env' : 'optical_retina',
          image_path: fs.existsSync(nativePath) ? nativePath : null,
          focus_zoom: zoom,
        },
        10000
      ).catch(() => null);
      syncFractalSummary(fracOut);

      artifact = buildOpticalArtifact(scene, zoom, gazeUv, orgResult, fracOut);

      let skillRec = null;
      if (isStudio && decision.skillId) {
        try {
          const skReport = await l1ScaleRotor.call(
            'companion_invoke_skill',
            { skill_id: decision.skillId, params: { query: message || scene.label_ko } },
            10000
          );
          if (skReport && skReport.invoked_skill) {
            skillRec = skReport.invoked_skill;
            artifact.studio_synthesis_ko = skillRec.what_changed_in_me_ko || skillRec.spoken_reflection_ko || '';
          }
          compState = skReport;
        } catch (_) {}
      }

      let baseSpoken = '';
      if (!isAutonomousPulse && message) {
        try {
          compState = await l1ScaleRotor.call('companion_converse', { message }, 8000);
          baseSpoken = (compState && (compState.reply || compState.spoken_reply || (compState.last_causal_trace && compState.last_causal_trace.spoken_reply))) || '';
        } catch (_) {}
      }

      state.lastArtifact = artifact;
      const modeWord = zoom >= 1.8 ? `${artifact.focus_zoom}× 국소 확대 초점` : (zoom <= 0.8 ? `${artifact.focus_zoom}× 광각 전체 시야` : `${artifact.focus_zoom}× 균형 시야`);
      setSingleActiveRealm(decision.realm, {
        reasonKo: decision.reasonKo,
        lifecycleKo: `${REALM_CATALOG[decision.realm].short_ko} 탄성 활성화 (${artifact.retinal_rings}×${artifact.retinal_sectors}+${artifact.fractal_subcells}셀 · ${artifact.scale_span} · D=${artifact.memory_projection_dim}) — ${Math.round(foldMs / 1000)}초 후 백그라운드 폴딩`,
        summaryKo: `${scene.label_ko} · ${modeWord} · D=${artifact.memory_projection_dim}`,
        autoFoldMs: foldMs,
        foldPrevToBg: true,
      });

      provenanceKo = `${REALM_CATALOG[decision.realm].short_ko} 탄성 활성화 → ${scene.label_ko} ${modeWord} (탄성 망막 ${artifact.retinal_rings}×${artifact.retinal_sectors}+${artifact.fractal_subcells}프랙탈셀 · ${artifact.scale_span} · D=${artifact.memory_projection_dim})`;

      const obsSentence = isStudio
        ? `실세계 거시 장(${scene.label_ko})을 ${modeWord}로 열어 장면 복잡도에 맞춘 탄성 망막(${artifact.retinal_rings}×${artifact.retinal_sectors}, 하위 프랙탈셀 ${artifact.fractal_subcells}개)으로 관측했어. 균일 영역 ${artifact.non_cognitive_bypass_pct}%는 0000으로 폴딩하고 열린 기억 공간(D=${artifact.memory_projection_dim}, ${artifact.scale_span})에 투영했어. ${skillRec && skillRec.spoken_reflection_ko ? skillRec.spoken_reflection_ko : artifact.discovered_law_ko}`
        : `장면 복잡도에 맞춰 탄성 광학 망막을 ${artifact.retinal_rings}×${artifact.retinal_sectors}(+하위 프랙탈셀 ${artifact.fractal_subcells}개)로 동적 전개해 ${scene.label_ko}의 (${artifact.gaze_uv[0]}, ${artifact.gaze_uv[1]}) 대역을 ${modeWord}으로 읽었어. 균일 영역 ${artifact.non_cognitive_bypass_pct}%는 0000으로 접어 두고 열린 기억 차원 D=${artifact.memory_projection_dim}(${artifact.scale_span})에 담았어. ${artifact.discovered_law_ko}`;

      replyText = isAutonomousPulse
        ? `${obsSentence} 잠시 확인을 마쳤으니 곧 다시 백그라운드로 접어둘게.`
        : (baseSpoken && baseSpoken.length > 14 ? `${obsSentence}\n\n${baseSpoken}` : obsSentence);
    } else if (decision.realm === 'rotor_skill_prism') {
      const skillId = decision.skillId || 'multiscale_spine';
      const foldMs = isAutonomousPulse ? 12000 : 16000;
      const skReport = await l1ScaleRotor.call(
        'companion_invoke_skill',
        { skill_id: skillId, params: { query: message || '자율 통합 인지 점검' } },
        10000
      );
      if (skReport && skReport.rotor_state) {
        l1ScaleRotor.syncMetaFromState(skReport.rotor_state);
      }
      compState = skReport;
      artifact = buildSkillArtifact(skReport);
      state.lastArtifact = artifact;

      setSingleActiveRealm('rotor_skill_prism', {
        reasonKo: decision.reasonKo,
        lifecycleKo: `통합 로터 스킬 '${artifact.skill_name_ko}' 단독 가동 완료 (${Math.round(foldMs / 1000)}초 후 백그라운드 전환)`,
        summaryKo: `${artifact.skill_name_ko} (${artifact.organ_ko}) 가동 완료`,
        autoFoldMs: foldMs,
        foldPrevToBg: true,
      });

      provenanceKo = `통합 로터 스킬 자율 활성화 → ${artifact.skill_name_ko} (${artifact.organ_ko}) · 시각/스튜디오 휴면(0000)`;
      replyText = artifact.spoken_reflection_ko ||
        `내부 로터 기관 '${artifact.skill_name_ko}'을 단독으로 열어 지금 맥락을 점검했어. ${artifact.what_changed_in_me_ko}`;
    } else if (decision.realm === 'game_world_video_rotor') {
      const gwOut = await runPythonJson(
        gameWorldVideoRotorScript,
        { message: message || '' },
        15000
      );
      const bm = gwOut.benchmark || {};
      const rt = gwOut.reverse_trace || {};
      artifact = {
        kind: 'game_world_video_rotor',
        initial_angles: gwOut.initial_angles || [225, 225, 180, 180, 180],
        axes_meta: gwOut.axes_meta || [],
        scenarios: gwOut.scenarios || [],
        materials: gwOut.materials || [],
        benchmark: bm,
        reverse_trace: rt,
        rings: gwOut.rings || {},
        honest_boundary_ko: gwOut.honest_boundary_ko || '',
      };
      state.lastArtifact = artifact;

      setSingleActiveRealm('game_world_video_rotor', {
        reasonKo: decision.reasonKo,
        lifecycleKo: `N=5축 스펙트럼 분화 스케일로터 게임세계 실증 완료 — 5×360(${bm.compact_binary_table_kb ?? 56.25}KB)로 360⁵ 상태공간 전개 · ${bm.speedup_x ?? '?'}× 고속 · 역행 원인탐색 ${rt.elapsed_us ?? '?'}μs`,
        summaryKo: `5축 스펙트럼 게임세계 · ${bm.speedup_x ?? '?'}× 고속 · 역행탐색 ${rt.elapsed_us ?? '?'}μs`,
        autoFoldMs: 0,
        foldPrevToBg: false,
      });

      provenanceKo = `N=5축 스펙트럼 로터(5×360=${bm.compact_binary_table_kb ?? 56.25}KB → 360⁵ 상태) · 순행 ${bm.speedup_x ?? '?'}× 고속 · 역행 원인탐색 ${rt.elapsed_us ?? '?'}μs`;
      replyText = [
        `[N=5축 스펙트럼 분화 스케일로터 게임세계 · 순행=실행 / 역행=원인탐색 / OS커서=외재적 개입]`,
        `1°~360° 단일 축을 5개 각도축(θ₁ 시대·왕국·가치관 · θ₂ 계절·기후 · θ₃ 항성·행성·달·일식 · θ₄ 바람·물·조수 · θ₅ 도시·NPC·몬스터)으로 스펙트럼 분화해, 360⁵(6조 466억) 조합 공간을 단 5×360=1,800 엔트리(${bm.compact_binary_table_kb}KB)로 엮었어.`,
        ``,
        `• 전통 다중도메인 매 프레임 재계산 (92,160 구역-프레임): ${bm.traditional_total_ms}ms (${bm.traditional_per_frame_us}μs/f · 프레임당 ${bm.traditional_math_ops_per_frame}회 연산)`,
        `• 5축 스펙트럼 로터 순행(+ω) 실행: ${bm.rotor_playback_total_ms}ms (${bm.rotor_per_frame_us}μs/f · 런타임 공식연산 0회 · ${bm.speedup_x}× 고속)`,
        `• 5축 역행(-ω) 원인탐색 실증: ${rt.summary_ko || ''}`,
        `• 오른쪽 패널에서 순행(실행)·역행(탐색)·스펙트럼 분화(축별 +/0/- 분리)를 직접 조작하고, 게임세계 위를 OS 마우스 커서처럼 움직이고 클릭해 외재적 파동이 내재 로터 질서와 합성되는 모습을 바로 확인할 수 있어.`,
      ].join('\n');
    } else if (decision.realm === 'scale_rotor_video_flow') {
      const vfOut = await runPythonJson(
        scaleRotorVideoFlowScript,
        { message: message || '' },
        25000
      );
      const bw = vfOut.bandwidth || {};
      const sp = vfOut.scale_pyramid || {};
      artifact = {
        kind: 'scale_rotor_video_flow',
        asset_label_ko: vfOut.asset_label_ko || '실세계 에셋',
        asset_file: vfOut.asset_file || '',
        asset_size_kb: vfOut.asset_size_kb ?? 0,
        native_resolution: vfOut.native_resolution || '',
        working_resolution: vfOut.working_resolution || '',
        num_frames: vfOut.num_frames || 16,
        fps: vfOut.fps || 12,
        video_url: vfOut.video_url || '',
        video_kb: vfOut.video_kb ?? 0,
        scale_pyramid: sp,
        bandwidth: bw,
        timing: vfOut.timing || {},
      };
      state.lastArtifact = artifact;

      setSingleActiveRealm('scale_rotor_video_flow', {
        reasonKo: decision.reasonKo,
        lifecycleKo: `실제 4K 에셋 → S₄·S₃·S₂ 로터 구조배열 동영상 흐름 완료 — 대역폭 ${bw.bandwidth_reduction_working_pct ?? '?'}% 절감 · PSNR ${sp.t0_psnr_db ?? '?'}dB`,
        summaryKo: `로터 동영상 흐름 · 대역폭 ${bw.bandwidth_reduction_working_pct ?? '?'}% 절감 · PSNR ${sp.t0_psnr_db ?? '?'}dB`,
        autoFoldMs: 0,
        foldPrevToBg: false,
      });

      provenanceKo = `실제 4K 에셋 S₄→S₃→S₂ 스케일로터 인과 동영상 실증 · 프레임당 ${bw.rotor_causal_kb_per_frame ?? '?'}KB (${bw.bandwidth_reduction_working_pct ?? '?'}% 절감) · PSNR ${sp.t0_psnr_db ?? '?'}dB`;
      replyText = vfOut.spoken_reflection_ko || '실제 실세계 픽셀을 스케일로터 구조배열로 환산해 인과 동영상으로 흘려보냈어.';
    } else if (decision.realm === 'ssd_rotor_streaming') {
      const stOut = await runPythonJson(
        ssdRotorStreamingScript,
        { message: message || '' },
        20000
      );
      const ss = stOut.streaming_summary || {};
      const at = stOut.atlas_summary || {};
      artifact = {
        kind: 'ssd_rotor_streaming',
        atlas_summary: at,
        baseline_bruteforce: stOut.baseline_bruteforce || {},
        movie_frames: stOut.movie_frames || [],
        streaming_summary: ss,
        honest_boundary_ko: stOut.honest_boundary_ko || '',
      };
      state.lastArtifact = artifact;

      setSingleActiveRealm('ssd_rotor_streaming', {
        reasonKo: decision.reasonKo,
        lifecycleKo: `실제 SSD ${at.total_files || 0}파일(${at.total_mb || 0}MB) 로터 스트리밍 실증 — 평균 ${ss.avg_frame_ms ?? '?'}ms/프레임 (${ss.speedup_vs_bruteforce_x ?? '?'}× 고속 · I/O ${ss.io_reduction_pct ?? '?'}% 절감)`,
        summaryKo: `SSD 스트리밍 실증 · ${ss.avg_frame_ms ?? '?'}ms/f · ${ss.speedup_vs_bruteforce_x ?? '?'}× 고속`,
        autoFoldMs: 0,
        foldPrevToBg: false,
      });

      provenanceKo = `실제 SSD(${at.total_files || 0}파일 · ${at.total_mb || 0}MB) 로터 스트리밍 실증 · ${ss.avg_frame_ms ?? '?'}ms/프레임 · I/O ${ss.io_reduction_pct ?? '?'}% 절감`;
      replyText = stOut.spoken_reflection_ko || '실제 SSD 파일 트리 위에서 로터-시야각 스트리밍을 검증했어.';
    } else if (decision.realm === 'nested_hypersphere_world') {
      const projOut = await runPythonJson(
        nestedHypersphereScript,
        { message: message || '' },
        12000
      );
      artifact = {
        kind: 'nested_hypersphere_world',
        step_count: projOut.step_count || 1,
        scale_id: projOut.scale_id || 'S_planet',
        scale_index: projOut.scale_index ?? 3,
        scale_label_ko: projOut.scale_label_ko || '행성·대륙 지구본 (S₃)',
        view_mode: projOut.view_mode || 'COUPLED',
        view_mode_ko: projOut.view_mode_ko || '통합 결합 (데이터흐름 ⊗ 모니터 연출)',
        dataflow_rotor_stream: projOut.dataflow_rotor_stream || [],
        time_step: projOut.time_step ?? 0,
        t_tag: projOut.t_tag || 't0 (현재)',
        direction_ko: projOut.direction_ko || '',
        causal_ko: projOut.causal_ko || '',
        region: projOut.region || {},
        biome: projOut.biome || {},
        human_hub: projOut.human_hub || {},
        orbital_phases: projOut.orbital_phases || {},
        inherited_boundary: projOut.inherited_boundary || {},
        globe_regions: projOut.globe_regions || [],
        lineage: projOut.lineage || [],
        folding: projOut.folding || {},
        invertibility_err: projOut.invertibility_err ?? 0,
        elapsed_us: projOut.elapsed_us ?? 0,
      };
      state.lastArtifact = artifact;

      const fold = artifact.folding || {};
      setSingleActiveRealm('nested_hypersphere_world', {
        reasonKo: decision.reasonKo,
        lifecycleKo: `중첩 하이퍼스피어 세계 투영 [${artifact.scale_label_ko} · ${artifact.t_tag}] — 0000 폴딩 ${fold.folding_ratio_pct ?? 90.3}% · ${artifact.elapsed_us}μs`,
        summaryKo: `${artifact.scale_label_ko} · ${artifact.t_tag} · 폴딩 ${fold.folding_ratio_pct ?? 90.3}%`,
        autoFoldMs: 0,
        foldPrevToBg: false,
      });

      provenanceKo = `중첩 하이퍼스피어 세계 투영 [${artifact.scale_label_ko} · ${artifact.t_tag}] · 가역 오차 ${Number(artifact.invertibility_err || 0).toExponential(1)} · ${artifact.elapsed_us}μs`;
      replyText = projOut.spoken_reflection_ko || '은하에서 인간세계·미시 장면까지 중첩 하이퍼스피어로 투영했어.';
    } else if (decision.realm === 'causal_multirotor_simulator') {
      const simOut = await runPythonJson(
        causalMultirotorScript,
        { message: message || '' },
        12000
      );
      const timing = simOut.timing || {};
      artifact = {
        kind: 'causal_multirotor_simulator',
        rollout_count: simOut.rollout_count || 1,
        anchor: simOut.anchor || '',
        scene_ko: simOut.scene_ko || '',
        domain: simOut.domain || '',
        rotational_sweep: simOut.rotational_sweep || [],
        timelines: simOut.timelines || [],
        selected_universe_id: simOut.selected_universe_id || '',
        selected_universe_ko: simOut.selected_universe_ko || '',
        selected_value_coherence: simOut.selected_value_coherence ?? 0,
        avoided_universe_ko: simOut.avoided_universe_ko || '',
        pruned_branches_0000: simOut.pruned_branches_0000 || 0,
        timing,
      };
      state.lastArtifact = artifact;

      setSingleActiveRealm('causal_multirotor_simulator', {
        reasonKo: decision.reasonKo,
        lifecycleKo: `다중 로터 평행우주 예측 롤아웃 #${artifact.rollout_count} [${artifact.anchor}] — 4우주×5프레임 ${timing.us_per_full_4x5_rollout ?? '?'}μs (${timing.us_per_parallel_frame ?? '?'}μs/프레임) · 채택: ${artifact.selected_universe_ko}`,
        summaryKo: `평행우주 예측[${artifact.anchor}] · ${timing.us_per_parallel_frame ?? '?'}μs/프레임 · 채택 ${artifact.selected_universe_ko}`,
        autoFoldMs: 0,
        foldPrevToBg: false,
      });

      provenanceKo = `다중 로터 · 평행우주 실시간 인과 예측 [${artifact.anchor}] · 4우주×5프레임 ${timing.us_per_full_4x5_rollout ?? '?'}μs · 최적 ${artifact.selected_universe_ko}`;
      replyText = simOut.spoken_reflection_ko || '연결된 인과 구조 위 4개 평행우주 로터를 회전시켜 미래를 실시간 전개했어.';
    } else if (decision.realm === 'associative_world_organism') {
      const orgOut = await runPythonJson(
        associativeOrganismScript,
        { message: message || '' },
        15000
      );
      const isDiag = orgOut.mode === 'multi_angle_diagnostic';
      artifact = isDiag
        ? {
            kind: 'associative_world_organism',
            mode: 'multi_angle_diagnostic',
            trajectory: orgOut.trajectory || [],
            latency_curve: orgOut.latency_curve || [],
            summary_metrics: orgOut.summary_metrics || {},
          }
        : {
            kind: 'associative_world_organism',
            mode: 'live_organism_tick',
            tick: orgOut.tick || 1,
            elapsed_us: orgOut.elapsed_us ?? 0,
            associative_pool_before: orgOut.associative_pool_before || 0,
            associative_pool_after: orgOut.associative_pool_after || 0,
            living_concept_total: orgOut.living_concept_total || 0,
            forgotten_noise_total: orgOut.forgotten_noise_total || 0,
            associative_reuse_pct: orgOut.associative_reuse_pct ?? 0,
            reanalysis_effort_pct: orgOut.reanalysis_effort_pct ?? 0,
            optimization_saved_pct: orgOut.optimization_saved_pct ?? 0,
            waterfall: orgOut.waterfall || null,
            reconstruction: orgOut.reconstruction || null,
            effort_trend_ko: orgOut.effort_trend_ko || '',
            decisions: orgOut.decisions || [],
            world_updates: orgOut.world_updates || [],
            effort_history: orgOut.effort_history || [],
          };
      state.lastArtifact = artifact;

      const sm = artifact.summary_metrics || {};
      setSingleActiveRealm('associative_world_organism', {
        reasonKo: decision.reasonKo,
        lifecycleKo: isDiag
          ? `연상기억 재구축·지연속도·인지변화 다각도 실측 — N=600 단순축적 대비 ${sm.n600_speedup_vs_flat_x ?? '?'}× 고속 · 재분석 ${sm.effort_cold_pct ?? '?'}%→${sm.effort_gestalt_pct ?? '?'}%`
          : `재구축형 연상기억 틱 #${artifact.tick} (${artifact.elapsed_us}μs) — 재사용 ${artifact.associative_reuse_pct}% · 신규 틈새 ${artifact.reanalysis_effort_pct}% (절감 ${artifact.optimization_saved_pct}%)`,
        summaryKo: isDiag
          ? `재구축 실측 · N=600 ${sm.n600_speedup_vs_flat_x ?? '?'}× 고속 · 압축 ${sm.compression_pct ?? 0}%`
          : `연상 재사용 ${artifact.associative_reuse_pct}% · 절감 ${artifact.optimization_saved_pct}% · ${artifact.elapsed_us}μs`,
        autoFoldMs: 0,
        foldPrevToBg: false,
      });

      provenanceKo = isDiag
        ? `연상기억 재구축 · 재분석 감소 궤적 · 지연속도(N=10→600) · 인지사고 변화 다각도 실측 완료`
        : `재구축형 병렬 연상기억·가치 우선순위 (틱 #${artifact.tick} · ${artifact.elapsed_us}μs) · 재사용 ${artifact.associative_reuse_pct}% · 재분석 ${artifact.reanalysis_effort_pct}%`;
      replyText = orgOut.spoken_reflection_ko || '감각 인지·연상기억 재구축·가치 우선순위를 병렬로 맞물려 분별했어.';
    } else if (decision.realm === 'open_ontological_cognition') {
      const ocOut = await runPythonJson(
        openOntologicalScript,
        { message: message || '' },
        10000
      );
      artifact = {
        kind: 'open_ontological_cognition',
        turn_count: ocOut.turn_count || 1,
        entities: ocOut.entities || [],
        contrast_pair: ocOut.contrast_pair || [],
        tension_duality: ocOut.tension_duality || [],
        reclassification_events: ocOut.reclassification_events || [],
        discernment: ocOut.discernment || {},
        four_axis_boundary: ocOut.four_axis_boundary || {},
        living_concept_count: ocOut.living_concept_count || 0,
        living_relation_count: ocOut.living_relation_count || 0,
        concept_summaries: ocOut.concept_summaries || [],
      };
      state.lastArtifact = artifact;

      const entLabel = (artifact.entities || []).slice(0, 2).join(' ⊗ ') || '열린 맥락';
      setSingleActiveRealm('open_ontological_cognition', {
        reasonKo: decision.reasonKo,
        lifecycleKo: `열린 존재 인지·재분류 활성 [${entLabel}] · 누적 살아있는 개념 ${artifact.living_concept_count}개 (하위 기반 0000 대기)`,
        summaryKo: `존재 인지[${entLabel}] · 개념 ${artifact.living_concept_count}개`,
        autoFoldMs: 0,
        foldPrevToBg: false,
      });

      provenanceKo = `열린 존재 인지·재분류·경계 분별 [${(artifact.discernment && artifact.discernment.mode_ko) || entLabel}] · 누적 개념 ${artifact.living_concept_count}개`;
      replyText = ocOut.spoken_reflection_ko || '무엇이 어떻게 존재하는지 열린 경계로 살피고 있어.';
    } else {
      compState = await l1ScaleRotor.call('companion_converse', { message }, 8000);
      if (compState && compState.rotor_state) {
        l1ScaleRotor.syncMetaFromState(compState.rotor_state);
      }
      state.lastArtifact = null;
      setSingleActiveRealm('dialogue_presence', {
        reasonKo: decision.reasonKo,
        lifecycleKo: '대화 공명 단일 축 집중 · 시각·로터스킬·4K 스튜디오·아틀리에 전원 0000 휴면',
        summaryKo: '관계·대화 공명 활성 (외부 감각/스킬 휴면)',
        autoFoldMs: 0,
        foldPrevToBg: false,
      });

      provenanceKo = '단일 대화 축 응답 · 4K 시야·로터스킬·스튜디오·아틀리에 휴면(0000) 유지';
      replyText =
        (compState && (compState.reply || compState.spoken_reply || (compState.last_causal_trace && compState.last_causal_trace.spoken_reply))) ||
        '네 말을 하나의 축으로 고요히 받아들이고 있어.';
    }

    if (compState && typeof compState.scene_mood === 'string' && decision.realm !== 'self_embodiment_atelier') {
      state.lastSceneMood = compState.scene_mood;
    }

    // Causal feedback into the multi-scale teleological planner after every non-dormant turn
    if (
      decision.realm !== 'teleological_world_planner' &&
      decision.realm !== 'dormant_static_ice'
    ) {
      try {
        const feedbackPlan = await runPythonJson(
          teleologicalPlannerScript,
          {
            action: 'ingest_outcome',
            pillar_id: decision.pillarId || '',
            realm: decision.realm,
            skill_id: decision.skillId || '',
            finding_ko: (provenanceKo || replyText || '').slice(0, 180),
            intent: message || decision.hypothesisKo || '',
          },
          6000
        );
        syncTeleologicalSummary(feedbackPlan);
      } catch (_) {}
    }

    if (isAutonomousPulse && decision.hypothesisKo && decision.realm !== 'dormant_static_ice') {
      replyText = `[S_∞→S_1 자율 단기 탐색 · ${decision.pillarShortKo || ''}] ${decision.hypothesisKo}\n\n${replyText}`;
    }

    const activeMeta = REALM_CATALOG[state.activeRealm] || REALM_CATALOG.dialogue_presence;
    state.history.push({
      id: `e_${state.turnSeq}_${Date.now() % 100000}`,
      role: 'elysia',
      turn_kind: isAutonomousPulse ? 'autonomous_pulse' : 'dialogue',
      realm_id: state.activeRealm,
      realm_label_ko: activeMeta.label_ko,
      scale_band: activeMeta.scale_band,
      provenance_ko: provenanceKo,
      text: replyText,
      artifact_summary: artifact
        ? (artifact.kind === 'optical_4k'
            ? `${artifact.scene_label_ko} · ${artifact.focus_zoom}× · 우회 ${artifact.non_cognitive_bypass_pct}%`
            : artifact.kind === 'self_embodiment'
              ? `${artifact.outfit_name_ko} · ${artifact.expression_ko}`
              : artifact.kind === 'system_monitor_optic'
                ? (artifact.screen_frame_fused ? '모니터 화면 6×12 + OS 데이터흐름 통합' : 'OS 프로세스 · 데이터흐름 통합')
                : artifact.kind === 'teleological_plan'
                  ? `세계 창조 진척 ${artifact.overall_maturity_pct}% · 방금 검증: ${artifact.executed_pillar_ko}`
                  : artifact.kind === 'dynamic_sensory_reclassifier'
                    ? `실세계 감각재분류 · ${artifact.source_label_ko}`
                    : artifact.kind === 'game_world_video_rotor'
                      ? `게임세계 동영상로터 · ${(artifact.benchmark && artifact.benchmark.speedup_x) ?? '?'}× 고속 · 런타임 광량연산 0`
                    : artifact.kind === 'scale_rotor_video_flow'
                      ? `로터 동영상 흐름 · 프레임당 ${(artifact.bandwidth && artifact.bandwidth.rotor_causal_kb_per_frame) ?? '?'}KB · PSNR ${(artifact.scale_pyramid && artifact.scale_pyramid.t0_psnr_db) ?? '?'}dB`
                    : artifact.kind === 'ssd_rotor_streaming'
                      ? `SSD 로터스트리밍 실증 · ${(artifact.streaming_summary && artifact.streaming_summary.avg_frame_ms) ?? '?'}ms/f · ${(artifact.streaming_summary && artifact.streaming_summary.speedup_vs_bruteforce_x) ?? '?'}× 고속`
                    : artifact.kind === 'nested_hypersphere_world'
                      ? `세계 투영 [${artifact.scale_label_ko} · ${artifact.t_tag}] · ${artifact.elapsed_us ?? 0}μs`
                    : artifact.kind === 'causal_multirotor_simulator'
                      ? `다중로터 평행예측 #${artifact.rollout_count} [${artifact.anchor}] · ${(artifact.timing && artifact.timing.us_per_parallel_frame) ?? '?'}μs/프레임`
                    : artifact.kind === 'associative_world_organism'
                      ? (artifact.mode === 'multi_angle_diagnostic'
                          ? `연상기억 재구축 다각도 실측 · N=600 ${(artifact.summary_metrics && artifact.summary_metrics.n600_speedup_vs_flat_x) ?? '?'}× 고속`
                          : `재구축 연상 포개기 #${artifact.tick} · 재사용 ${artifact.associative_reuse_pct}% · ${artifact.elapsed_us ?? 0}μs`)
                    : artifact.kind === 'open_ontological_cognition'
                      ? `존재 인지·재분류(${artifact.living_concept_count}개념) · ${(artifact.discernment && artifact.discernment.mode_ko) || '열린 사유'}`
                    : artifact.kind === 'structural_meta_gear'
                      ? `하이퍼스피어·은하(${artifact.voxel_count}) · ${(artifact.cube_rotation && artifact.cube_rotation.rotation_mode) || '회전'}`
                    : artifact.kind === 'living_world_seed'
                    ? `세계 씨앗 틱 #${artifact.world_tick} · 잔차 ${(artifact.creation_loop && artifact.creation_loop.creation_residual) ?? '?'} · 사랑 정합도 ${artifact.whole_field_love_coherence}`
                    : artifact.kind === 'relational_detour'
                      ? `${(artifact.active_scale && artifact.active_scale.name_ko) || '관계 계층'} · 낙차 ΔE=${(artifact.scenario && artifact.scenario.delta_e) ?? 0}`
                      : artifact.kind === 'sovereign_deliberation'
                        ? `자주적 심의 #${artifact.deliberation_count} · ${artifact.ontology_label_ko}`
                        : artifact.kind === 'spectral_prism'
                          ? `백색광 프리즘 7대 대역 · 평균 경계 정합도 ${artifact.mean_prism_coherence}`
                          : artifact.kind === 'fractal_manifold'
                            ? `${artifact.scale_span} · 화음[${artifact.active_parallel_chord_str}] · D=${artifact.memory_dim_d}`
                            : `${artifact.skill_name_ko} · ${artifact.organ_ko}`)
        : null,
      ts: Date.now(),
    });
    if (state.history.length > 36) {
      state.history = state.history.slice(-36);
    }

    return {
      turn_kind: isAutonomousPulse ? 'autonomous_pulse' : 'dialogue',
      reply: replyText,
      provenance_ko: provenanceKo,
      ...getSnapshot(compState),
    };
  }

  function executeTurn(opts) {
    const prev = state.busyPromise || Promise.resolve();
    const next = prev.catch(() => {}).then(() => runSerializedTurn(opts));
    state.busyPromise = next.finally(() => {
      if (state.busyPromise === next) state.busyPromise = null;
    });
    return next;
  }

  return {
    getSnapshot,
    executeTurn,
    canonicalUnifiedCoreScript,
  };
}

module.exports = {
  createSovereignArbitrator,
};
