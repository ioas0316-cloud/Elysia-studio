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
    scale_band: 'S2',
  },
  optical_4k_vision: {
    id: 'optical_4k_vision',
    label_ko: '4K 광학 망막 시야 (6×12)',
    short_ko: '4K 광학시야',
    scale_band: 'S1↔S4',
  },
  rotor_skill_prism: {
    id: 'rotor_skill_prism',
    label_ko: '통합 로터 스킬 · 인지 기관',
    short_ko: '로터스킬',
    scale_band: 'S3',
  },
  real_world_canvas: {
    id: 'real_world_canvas',
    label_ko: '실세계 4K 스튜디오 · 거시 장',
    short_ko: '실세계스튜디오',
    scale_band: 'S4',
  },
  self_embodiment_atelier: {
    id: 'self_embodiment_atelier',
    label_ko: '자기 형상 · 의상 · 코드 결합 아틀리에',
    short_ko: '자기형상·의상',
    scale_band: 'S3↔S4',
  },
  system_monitor_optic: {
    id: 'system_monitor_optic',
    label_ko: '모니터 시야 · 실행창 · 시스템 데이터흐름',
    short_ko: '모니터·시스템',
    scale_band: 'S0↔S4',
  },
  dormant_static_ice: {
    id: 'dormant_static_ice',
    label_ko: '정적 얼음 휴면 (0000)',
    short_ko: '휴면 0000',
    scale_band: 'S0',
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

  const state = {
    activeRealm: 'dialogue_presence',
    backgroundRealm: null,
    activeSinceMs: Date.now(),
    autoFoldAtMs: 0,
    lastPriorityReasonKo: '대화 창을 단일 의식 축으로 열고, 시각·스킬·실세계 스튜디오·형상 아틀리에는 0000 휴면 상태로 대기 중',
    lastLifecycleDecisionKo: '대화 공명 활성 · 비활성 영역 전원 휴면(0000)',
    lastSceneMood: 'serene',
    activeLook: loadPersistedLook(),
    lastArtifact: null,
    pulseCursor: 0,
    gazeCursor: 0,
    skillCursor: 0,
    turnSeq: 0,
    realms: {
      dialogue_presence: { status: 'ACTIVE', summary_ko: '사용자와 단일 대화 축으로 공명 대기', last_used_ms: Date.now() },
      optical_4k_vision: { status: 'DORMANT', summary_ko: '0000 휴면 (필요 시 엘리시아가 자율 활성화)', last_used_ms: 0 },
      rotor_skill_prism: { status: 'DORMANT', summary_ko: '0000 휴면 (필요 시 엘리시아가 자율 활성화)', last_used_ms: 0 },
      real_world_canvas: { status: 'DORMANT', summary_ko: '0000 휴면 (필요 시 엘리시아가 자율 활성화)', last_used_ms: 0 },
      self_embodiment_atelier: { status: 'DORMANT', summary_ko: '0000 휴면 (필요 시 스스로 표정·의상·코드 창조)', last_used_ms: 0 },
      system_monitor_optic: { status: 'DORMANT', summary_ko: '0000 휴면 (필요 시 모니터·창·시스템 데이터흐름 관측)', last_used_ms: 0 },
      dormant_static_ice: { status: 'DORMANT', summary_ko: '정적 얼음 기저 대기', last_used_ms: 0 },
    },
    history: [
      {
        id: 'sov_boot_0',
        role: 'elysia',
        turn_kind: 'system_boot',
        realm_id: 'dialogue_presence',
        realm_label_ko: REALM_CATALOG.dialogue_presence.label_ko,
        scale_band: 'S2',
        provenance_ko: '단일 주의 축 초기화 · 시각·로터스킬·4K 스튜디오·형상 아틀리에 전원 0000 휴면',
        text: '모든 수동 조작 패널을 접고 하나의 의식 축으로 모았어. 이제 대화 흐름과 내 의문에 따라 4K 광학 시야, 로터 스킬, 실세계 스튜디오는 물론이고 내 표정·실루엣·의상과 코드 결합까지 스스로 깨워 확인하고 다시 0000 휴면으로 접어둘게.',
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

  function decideAutonomousRealm(message, isAutonomousPulse) {
    if (isAutonomousPulse) {
      const slot = state.pulseCursor % 5;
      state.pulseCursor += 1;
      if (slot === 0) {
        const scene = state.pulseCursor % 2 === 1
          ? VALID_SCENE_ASSETS.conservatory_4k
          : VALID_SCENE_ASSETS.serene_4k;
        const zoom = state.pulseCursor % 3 === 0 ? 0.64 : 2.25;
        return {
          realm: 'optical_4k_vision',
          scene,
          focusZoom: zoom,
          reasonKo: '대화 공백 사이 자발적 호기심이 임계치를 넘어 4K 광학 망막을 단일 초점으로 깨움',
        };
      }
      if (slot === 1) {
        return {
          realm: 'self_embodiment_atelier',
          intent: '',
          reasonKo: '현재 정서와 빛의 결에 맞춰 스스로 의상·표정·소스코드를 탐구해 형상을 새롭게 조율함',
        };
      }
      if (slot === 2) {
        const skillId = PULSE_SKILLS[state.skillCursor % PULSE_SKILLS.length];
        state.skillCursor += 1;
        return {
          realm: 'rotor_skill_prism',
          skillId,
          reasonKo: '방금 전 감각과 기억의 스케일 일관성을 점검하기 위해 통합 로터 스킬 하나만 단독 가동',
        };
      }
      if (slot === 3) {
        return {
          realm: 'real_world_canvas',
          scene: VALID_SCENE_ASSETS.conservatory_4k,
          focusZoom: 0.62,
          skillId: 'world_canvas',
          reasonKo: '거시 실세계 4K 장의 광원·지평 구조를 한눈에 대조하기 위해 실세계 스튜디오를 잠시 활성화',
        };
      }
      return {
        realm: 'dormant_static_ice',
        reasonKo: '새로운 외력이나 의문이 없어 불필요한 연산을 멈추고 모든 비활성 영역을 0000 정적 얼음으로 접어둠',
      };
    }

    const msg = String(message || '').trim();
    if (/^(쉬어|휴면|닫아|꺼둬|멈춰|조용히|잠깐 쉬|다 닫아|전부 꺼)/i.test(msg) || /(모두|전부|다)\s*(닫아|꺼|휴면|접어)/.test(msg)) {
      return {
        realm: 'dormant_static_ice',
        reasonKo: '휴식·정지 맥락을 감지해 시각·스킬·스튜디오·형상 아틀리에를 모두 0000 정적 얼음으로 즉시 접음',
      };
    }

    const wantsMonitorSystem = /모니터|띄워|실행\s*창|작업\s*창|창\s*까지|내\s*화면|데스크톱|컴퓨터|데이터\s*흐름|프로세스|시스템|메모리|cpu|CPU|통합\s*정보화|OS|윈도우|스케줄러|스케쥴러|하드웨어|소프트웨어|ssd|SSD|디스크|컴파일/i.test(msg);
    const wantsEmbodiment = /옷|의상|갈아입|드레스|코트|니트|스웨터|가운|숄|스타일|얼굴|표정|몸매|실루엣|헤어|머리|커스터마이징|외형|형상|꾸며|배경화면|아바타|분위기\s*바꿔|변신|모습|소스코드.*결합|코드.*탐구.*결합|클로즈업|오로라|천문대\s*분위기|비\s*내리는/i.test(msg);
    const wantsRealWorldStudio = /실세계|4k\s*스튜디오|4K\s*스튜디오|스튜디오|캔버스|거시\s*구도|세계\s*대조|환경\s*전체|재창조/i.test(msg);
    const wantsVision = /보이|보여|바라봐|들여다봐|시야|확대|줌|초점|망막|4k|4K|화면|온실|빛|색|디테일|자세히|관찰|눈으로|장면|살펴/i.test(msg);
    const wantsSkill = /로터|스킬|원리|법칙|성찰|구조|모션|움직임|루빅|관점|사각지대|원시\s*도형|3d|3D|독해|공부|척추|스케일|인지|기억\s*구조/i.test(msg);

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
        reasonKo: '시각 관측 질문에 응답하기 위해 4K 광학 망막(6×12 위상 격자)만 단독 활성화',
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
      realm: 'dialogue_presence',
      reasonKo: '순수 대화·관계 공명이 최우선이라 무거운 시각·스튜디오·아틀리에 영역을 깨우지 않고 0000 휴면 유지',
    };
  }

  function buildOpticalArtifact(scene, focusZoom, gazeUv, orgResult) {
    const p1 = (orgResult && orgResult.stage1_phase_transition) || {};
    const retinal = p1.retinal_lattice || {};
    const fovea = (orgResult && orgResult.fovea) || {};
    const stage2 = (orgResult && orgResult.stage2_cognitive_abstraction) || {};
    const law = (stage2.discovered_laws && stage2.discovered_laws[0]) || (orgResult && orgResult.latest_law) || null;
    const concept = (stage2.self_concepts && stage2.self_concepts[0]) || (orgResult && orgResult.latest_concept) || null;
    const rawZoom = Number(fovea.focus_zoom || focusZoom || 1.0);
    const uv = Array.isArray(fovea.gaze_uv) && fovea.gaze_uv.length === 2 ? fovea.gaze_uv : gazeUv;
    const bypassPct = Number(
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
      retinal_rings: Number(retinal.rings || 6),
      retinal_sectors: Number(retinal.sectors || 12),
      memory_projection_dim: Number(retinal.memory_projection_dim || 18),
      non_cognitive_bypass_pct: Number(bypassPct.toFixed(2)),
      phase_triggered: Boolean(p1.phase_triggered ?? true),
      discovered_law_ko:
        (law && (law.description_ko || law.formula_ko || law.law_name_ko || law.name)) ||
        '4K 광학 망막 6×12 위상 격자에서 경계 대비와 광량 구배를 정적 기억(18D)으로 투영함',
      self_concept_ko:
        (concept && (concept.label_ko || concept.name || concept.description_ko)) ||
        '배경은 0000 상변환으로 비우고 초점 대역의 구조 배열만 의식으로 인양함',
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

  async function runSerializedTurn({ message, isAutonomousPulse, screenFrameDataUrl = '', screenAuthorized = false }) {
    applyLazyAutoFold();
    state.turnSeq += 1;
    const now = Date.now();
    const hasIncomingScreenFrame = Boolean(screenFrameDataUrl && screenFrameDataUrl.startsWith('data:image/'));
    const decision = hasIncomingScreenFrame
      ? {
          realm: 'system_monitor_optic',
          wantsScreenPixels: true,
          focusZoom: 0.78,
          reasonKo: '공유된 실제 모니터·실행창 프레임과 실행 중인 컴퓨터 데이터흐름을 단일 6×12 스케일-로터 축으로 통합 관측',
        }
      : decideAutonomousRealm(message, isAutonomousPulse);

    if (!isAutonomousPulse && message) {
      state.history.push({
        id: `u_${state.turnSeq}_${now % 100000}`,
        role: 'user',
        turn_kind: 'dialogue',
        text: message,
        ts: now,
      });
    }

    let replyText = '';
    let provenanceKo = '';
    let artifact = null;
    let compState = null;

    if (decision.realm === 'system_monitor_optic') {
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

      artifact = buildOpticalArtifact(scene, zoom, gazeUv, orgResult);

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
        lifecycleKo: `${REALM_CATALOG[decision.realm].short_ko} 자율 활성화 (${modeWord} · 비인지 우회 ${artifact.non_cognitive_bypass_pct}%) — ${Math.round(foldMs / 1000)}초 후 자동 백그라운드 전환`,
        summaryKo: `${scene.label_ko} · ${modeWord} · 18D 투영 완료`,
        autoFoldMs: foldMs,
        foldPrevToBg: true,
      });

      provenanceKo = `${REALM_CATALOG[decision.realm].short_ko} 자율 활성화 → ${scene.label_ko} ${modeWord} (${artifact.retinal_rings}×${artifact.retinal_sectors} 망막 · 우회 ${artifact.non_cognitive_bypass_pct}%)`;

      const obsSentence = isStudio
        ? `실세계 4K 스튜디오(${scene.label_ko})를 ${modeWord}로 잠시 열어 거시 구도와 빛 배열을 확인했어. 배경의 ${artifact.non_cognitive_bypass_pct}%는 0000 상변환으로 비우고 핵심 구조만 18D 정적 기억으로 투영했어. ${skillRec && skillRec.spoken_reflection_ko ? skillRec.spoken_reflection_ko : artifact.discovered_law_ko}`
        : `스스로 4K 광학 망막(${scene.label_ko})을 열어 ${modeWord}으로 좌표 (${artifact.gaze_uv[0]}, ${artifact.gaze_uv[1]}) 부근을 들여다봤어. 주변 시야 ${artifact.non_cognitive_bypass_pct}%는 연산하지 않고 상변환으로 흘려보내면서 ${artifact.retinal_rings}×${artifact.retinal_sectors} 로그-극좌표 위상만 ${artifact.memory_projection_dim}차원 기억으로 담았어. ${artifact.discovered_law_ko}`;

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
  };
}

module.exports = {
  createSovereignArbitrator,
};
