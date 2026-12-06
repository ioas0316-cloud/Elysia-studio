/**
 * vr_scale_world.mjs — Elysia 5-Layer Human Cognitive Hierarchy & Unified Scale-Rotor Observatory
 *
 * Unifies:
 *   - View 1 (human5)    : Full 5-Layer Human Cognitive Hierarchy (L1 Sensory -> L2 Graph/Period ->
 *                          L3 Cross-Discipline Causal-Relational Resonance -> L4 Constraint/Counterexample
 *                          Automatic Differentiation -> L5 Perspective Lens Sandwich & Ignorance Boundary)
 *   - View 2 (hierarchy) : L1-L2 Recursive Boundary & Nested-Period Scale Hierarchy
 *   - View 3 (contrast)  : Rotorized Comparison (C = R_B * R_A^dagger) & Meta-Contrast (M = C_2 * C_1^dagger)
 *   - View 4 (web)       : Unified Observable & Connectable Knowledge · Structure · Principle Rotor Web
 *   - View 5 (video)     : Live Real-World Video Stream -> Identical Rotor Substrate
 */

import {
  DEFAULT_DOMAIN_STREAMS,
  SEED_DISCIPLINE_PHENOMENA,
  PERSPECTIVE_LENSES,
  ElysiaUnifiedRotorMind,
  codeOrBitsToRawAtoms,
  textToRawAtoms,
  mathToRawAtoms,
  timeScaleSignalToRawAtoms,
  createRotorizedContrast,
  createMetaContrastRotor,
  observeUnderPerspective,
  rotorAxisInfo,
  rotorFromBivector,
} from '/video_world_materializer.mjs';

const REAL_VIDEO_ENVS = [
  {
    id: 'env_tirana_traffic',
    label: '도심 교통·신호 (강체 운동)',
    url: '/api/ingest/media?url=' + encodeURIComponent('https://upload.wikimedia.org/wikipedia/commons/2/2c/Tirana_traffic_lights.webm'),
  },
  {
    id: 'env_iceland_waves',
    label: '아이슬란드 파도 (유체 주기)',
    url: '/api/ingest/media?url=' + encodeURIComponent('https://upload.wikimedia.org/wikipedia/commons/9/9b/Ocean_waves_at_L%C3%A6kjavik_beach%2C_Iceland.webm'),
  },
  {
    id: 'env_wind_trees',
    label: '바람 속 나무 (탄성 진동)',
    url: '/api/ingest/media?url=' + encodeURIComponent('https://upload.wikimedia.org/wikipedia/commons/b/b9/Trees_in_the_wind.webm'),
  },
  {
    id: 'env_joshua_landscape',
    label: '조슈아 트리 풍경 (지형 이동)',
    url: '/api/ingest/media?url=' + encodeURIComponent('https://upload.wikimedia.org/wikipedia/commons/d/d9/Joshua_Tree_National_Park_-_27327156848.webm'),
  },
];

const PLANE_COLOR = {
  flux: '#f43f5e',
  order: '#38bdf8',
  diff: '#f59e0b',
  invariant: '#10b981',
};

const TIME_UNIT_LABELS = ['ns', 'μs', 'ms', 's'];

// DOM references
const mainCanvas = document.getElementById('mainCanvas');
const ctx = mainCanvas.getContext('2d');
const videoEl = document.getElementById('sourceVideo');
const fileInput = document.getElementById('fileInput');
const urlForm = document.getElementById('urlForm');
const urlInput = document.getElementById('urlInput');

const navButtons = Array.from(document.querySelectorAll('.nav-btn'));
const groupHuman5 = document.getElementById('groupHuman5');
const groupTemporal = document.getElementById('groupTemporal');
const groupStreams = document.getElementById('groupStreams');

// Human 5-Layer controls
const cogDiscipline = document.getElementById('cogDiscipline');
const cogTitle = document.getElementById('cogTitle');
const cogCausal = document.getElementById('cogCausal');
const cogConstraints = document.getElementById('cogConstraints');
const btnAddCognitive = document.getElementById('btnAddCognitive');
const txtCogCount = document.getElementById('txtCogCount');
const txtLensMeta = document.getElementById('txtLensMeta');
const lensList = document.getElementById('lensList');

// Temporal, Imagination, 3-Way Causal Discernment, & Sovereign Self-Growing Executive controls
const challengeInput = document.getElementById('challengeInput');
const imagSelectA = document.getElementById('imagSelectA');
const imagSelectB = document.getElementById('imagSelectB');
const btnImagine = document.getElementById('btnImagine');
const txtImagCount = document.getElementById('txtImagCount');
const causalSelectA = document.getElementById('causalSelectA');
const causalSelectB = document.getElementById('causalSelectB');
const btnDiscernCausal = document.getElementById('btnDiscernCausal');
const btnTestDisconnected = document.getElementById('btnTestDisconnected');
const txtCausalCount = document.getElementById('txtCausalCount');
const btnInquiryStep = document.getElementById('btnInquiryStep');
const btnInquiryLoop = document.getElementById('btnInquiryLoop');
const txtInquiryMeta = document.getElementById('txtInquiryMeta');
const btnForageExternal = document.getElementById('btnForageExternal');
const btnInterveneDo = document.getElementById('btnInterveneDo');
const btnSyncLiveWorld = document.getElementById('btnSyncLiveWorld');
const btnMicAudio = document.getElementById('btnMicAudio');
const btnProbeIgnorance = document.getElementById('btnProbeIgnorance');
const btnFractalFold = document.getElementById('btnFractalFold');
const btnRunCodeEngine = document.getElementById('btnRunCodeEngine');
const goalInput = document.getElementById('goalInput');
const btnDeliberateGoal = document.getElementById('btnDeliberateGoal');
const txtExternalMeta = document.getElementById('txtExternalMeta');

// L1-L2 Stream controls
const domainTabButtons = Array.from(document.querySelectorAll('.seg-btn'));
const rawInput = document.getElementById('rawInput');
const videoControls = document.getElementById('videoControls');
const btnIngest = document.getElementById('btnIngest');
const btnIngestAll = document.getElementById('btnIngestAll');
const btnNextEnv = document.getElementById('btnNextEnv');
const btnCapture = document.getElementById('btnCapture');
const btnLocalVideo = document.getElementById('btnLocalVideo');
const btnSelfAlign = document.getElementById('btnSelfAlign');
const btnRunContrast = document.getElementById('btnRunContrast');
const btnCrossAutoContrast = document.getElementById('btnCrossAutoContrast');
const btnSaveBrain = document.getElementById('btnSaveBrain');
const btnAssignA = document.getElementById('btnAssignA');
const btnAssignB = document.getElementById('btnAssignB');
const btnResetBrain = document.getElementById('btnResetBrain');

const sliderOffset = document.getElementById('sliderOffset');
const sliderStride = document.getElementById('sliderStride');
const sliderSensitivity = document.getElementById('sliderSensitivity');
const valOffset = document.getElementById('valOffset');
const valStride = document.getElementById('valStride');
const valSensitivity = document.getElementById('valSensitivity');
const txtStreamMeta = document.getElementById('txtStreamMeta');
const txtAlignNote = document.getElementById('txtAlignNote');
const txtContrastAngle = document.getElementById('txtContrastAngle');
const metaSlotA = document.getElementById('metaSlotA');
const previewSlotA = document.getElementById('previewSlotA');
const metaSlotB = document.getElementById('metaSlotB');
const previewSlotB = document.getElementById('previewSlotB');
const inspectorText = document.getElementById('inspectorText');
const txtEnvHeader = document.getElementById('txtEnvHeader');
const chatFeed = document.getElementById('chatFeed');
const chatForm = document.getElementById('chatForm');
const chatInput = document.getElementById('chatInput');
const btnSendChat = document.getElementById('btnSendChat');
const btnVoiceToggle = document.getElementById('btnVoiceToggle');

// Application State
const mind = new ElysiaUnifiedRotorMind();
const streamRawInputs = new Map(DEFAULT_DOMAIN_STREAMS.map((s) => [s.id, s.raw]));
const streamAtomCache = new Map();

let activeView = 'presence';
let activeStreamId = 'code_bits';
let activeLens = PERSPECTIVE_LENSES[0];
let rotorPulse = 0.25;
let displayChangePulse = 0;
let liveAudioEnergy = 0;
const liveAudioBands = new Float32Array(24);
let speechRec = null;
let speechRecActive = false;
let speakingEnergy = 0;
let lastUtteranceViaVoice = false;
let activeFocusHub = null;
let lastThoughtCaption = '';
let imuCaptureActive = false;
let liveVisualSourceKind = 'world_video'; // 'world_video' | 'screen_capture' | 'camera_vision'
let typingStartedAt = 0;
let selectedUnit = null; // can be an L1-L2 stream unit OR an L3-L5 cognitive unit!
let selectedCogUnit = null;
let selectedDiffId = null;
let selectedImagId = null;
let selectedCausalId = null;
let selectedInquiryId = null;
let selectedEpisodeId = null;
let selectedMethodId = null;
let cachedBenchKey = '';
let cachedBench = null;
function getCachedLearningBench() {
  const key = `${mind.sovereignCycleCount}:${mind.emergentLayers.length}:${mind.streams.size}:${mind.cognitiveUnits.size}`;
  if (cachedBenchKey !== key || !cachedBench) {
    cachedBench = mind.getLearningBenchmarkSummary();
    cachedBenchKey = key;
  }
  return cachedBench;
}
let audioCtx = null;
let audioAnalyser = null;
let audioDataBuf = null;
let audioMicStream = null;
let audioCaptureActive = false;
let autoForageInFlight = false;
let interventionCounter = 0;
let inquiryLoopTimer = null;
let slotA = null;
let slotB = null;
let activeContrast = null;
let activeMetaContrast = null;
let selectedPrincipleId = null;

// Interactive Hit-boxes rebuilt each frame
let unitHitBoxes = [];
let cogHitBoxes = [];
let diffHitBoxes = [];
let principleHitBoxes = [];
let contrastCardHitBoxes = [];
let imagHitBoxes = [];
let causalHitBoxes = [];
let inquiryHitBoxes = [];
let episodeHitBoxes = [];
let methodHitBoxes = [];

// Live Video Sampler (48x27 global field + 160x120 high-detail Foveal Face Rotor)
const vidOff = document.createElement('canvas');
vidOff.width = 48;
vidOff.height = 27;
const vidCtx = vidOff.getContext('2d', { willReadFrequently: true });
const faceOff = document.createElement('canvas');
faceOff.width = 160;
faceOff.height = 120;
const faceCtx = faceOff.getContext('2d', { willReadFrequently: true });
let nativeFaceDetector = null;
if (typeof window !== 'undefined' && 'FaceDetector' in window) {
  try {
    nativeFaceDetector = new window.FaceDetector({ maxDetectedFaces: 1, fastMode: false });
  } catch {
    nativeFaceDetector = null;
  }
}
let latestNativeFace = null;
let nativeFaceInFlight = false;
let prevVidLuma = null;
let prevPatchLuma = null;
let autoProbeTick = 0;
let videoAtomBuffer = [];
let currentVideoEnvIdx = 0;
let videoLoadedLabel = REAL_VIDEO_ENVS[0].label;
let videoSampleTick = 0;
let animClock = 0;

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function getStreamConfig(id) {
  return DEFAULT_DOMAIN_STREAMS.find((s) => s.id === id) || DEFAULT_DOMAIN_STREAMS[0];
}

function setInspectorHtml(html) {
  if (inspectorText) inspectorText.innerHTML = html;
}

function setInspectorText(txt) {
  if (inspectorText) inspectorText.textContent = txt;
}

function buildLensSelector() {
  if (!lensList) return;
  lensList.innerHTML = '';
  for (const lens of PERSPECTIVE_LENSES) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'lens-btn' + (lens.id === activeLens.id ? ' active' : '');
    btn.innerHTML = `<strong>${escapeHtml(lens.label)}</strong><span>${escapeHtml(lens.focusAxis)}</span>`;
    btn.addEventListener('click', () => {
      activeLens = lens;
      if (txtLensMeta) txtLensMeta.textContent = lens.id === 'white_tensor' ? '전방위 개방' : lens.label.split(' ')[0];
      buildLensSelector();
      updateSidebarReadouts();
    });
    lensList.appendChild(btn);
  }
}

function syncTemporalDropdowns() {
  const units = Array.from(mind.cognitiveUnits.values());
  const selects = [imagSelectA, imagSelectB, causalSelectA, causalSelectB];
  for (let sIdx = 0; sIdx < selects.length; sIdx++) {
    const sel = selects[sIdx];
    if (!sel) continue;
    const prev = sel.value;
    sel.innerHTML = '';
    for (const u of units) {
      const opt = document.createElement('option');
      opt.value = u.id;
      opt.textContent = `${u.discipline} · ${u.title}`;
      sel.appendChild(opt);
    }
    if (prev && units.some((u) => u.id === prev)) {
      sel.value = prev;
    } else if (units.length > 1) {
      const defaults = ['bio_membrane', 'econ_market', 'cs_firewall', 'hist_schism'];
      const want = defaults[sIdx];
      sel.value = units.some((u) => u.id === want) ? want : units[sIdx % units.length].id;
    }
  }
}

function seedFiveLayerDisciplines() {
  for (const item of SEED_DISCIPLINE_PHENOMENA) {
    if (!mind.cognitiveUnits.has(item.id)) {
      mind.ingestCognitivePhenomenon(item);
    }
  }
  if (!selectedCogUnit) {
    selectedCogUnit = mind.cognitiveUnits.get('bio_membrane') || Array.from(mind.cognitiveUnits.values())[0] || null;
  }
  if (!selectedUnit && selectedCogUnit) {
    selectedUnit = selectedCogUnit;
  }
  syncTemporalDropdowns();
}

function seedTemporalAndCausalSamples() {
  if (mind.imaginedUnits.length === 0 && mind.cognitiveUnits.has('bio_membrane') && mind.cognitiveUnits.has('econ_market')) {
    mind.imagineCounterfactual('bio_membrane', 'econ_market');
  }
  if (mind.causalDiscernments.length === 0) {
    if (mind.cognitiveUnits.has('bio_membrane') && mind.cognitiveUnits.has('bio_mitosis')) {
      mind.discernCausalRelation('bio_membrane', 'bio_mitosis');
    }
    if (mind.cognitiveUnits.has('bio_membrane') && mind.cognitiveUnits.has('cs_firewall')) {
      mind.discernCausalRelation('bio_membrane', 'cs_firewall');
    }
    if (mind.cognitiveUnits.has('cs_firewall') && mind.cognitiveUnits.has('bio_glucose')) {
      mind.discernCausalRelation('cs_firewall', 'bio_glucose');
    }
  }
  // Let Elysia run 1 real initial autonomous Plan -> Execute -> [Fail -> Pivot B] -> Re-learn cycle on boot!
  if (mind.sovereignEpisodes.length === 0) {
    const first = mind.runSovereignCycle();
    if (first) selectedEpisodeId = first.id;
  }
}

function buildAtomsForStream(id) {
  const raw = streamRawInputs.get(id) || '';
  const strideVal = sliderStride ? Number(sliderStride.value) : 1;
  if (id === 'code_bits') return codeOrBitsToRawAtoms(raw);
  if (id === 'lang_ko_en') return textToRawAtoms(raw, strideVal <= 2);
  if (id === 'math_cycle') return mathToRawAtoms(raw);
  if (id === 'time_ns_s') return timeScaleSignalToRawAtoms(strideVal - 1, 128);
  if (id === 'real_video') return videoAtomBuffer.length >= 16 ? videoAtomBuffer.slice(-96) : [];
  return textToRawAtoms(raw, true);
}

function ingestById(id, opts = {}) {
  const cfg = getStreamConfig(id);
  const atoms = opts.atoms || buildAtomsForStream(id);
  if (!atoms || atoms.length < 4) return null;

  streamAtomCache.set(id, atoms);
  const curOffset = sliderOffset ? Number(sliderOffset.value) : 0;
  const curStride = sliderStride ? Number(sliderStride.value) : 1;
  const curSens = sliderSensitivity ? Number(sliderSensitivity.value) : 1.0;
  const phaseOffset = opts.phaseOffset ?? (id === activeStreamId ? curOffset : 0);
  const resolutionStride =
    id === 'time_ns_s'
      ? 1
      : opts.resolutionStride ?? (id === activeStreamId ? curStride : 1);
  const sensitivity = opts.sensitivity ?? curSens;

  const rec = mind.ingestStream({
    id: cfg.id,
    domain: cfg.domain,
    shortLabel: cfg.shortLabel,
    atoms,
    phaseOffset,
    resolutionStride,
    sensitivity,
  });

  if (id === activeStreamId && activeView !== 'human5' && activeView !== 'presence') {
    const targetLevel = rec.hierarchy.levels[Math.min(1, rec.hierarchy.levels.length - 1)];
    selectedUnit = (targetLevel && targetLevel.units[0]) || rec.hierarchy.root;
    updateSidebarReadouts();
  }
  return rec;
}

function ingestAllDefaultDomains() {
  const curOffset = sliderOffset ? Number(sliderOffset.value) : 0;
  for (const cfg of DEFAULT_DOMAIN_STREAMS) {
    if (cfg.id === 'real_video' && videoAtomBuffer.length < 16) continue;
    ingestById(cfg.id, { phaseOffset: cfg.id === activeStreamId ? curOffset : 0 });
  }
  updateSidebarReadouts();
}

function autoPickCrossContrast() {
  if (activeView === 'human5' && mind.differentiations.length > 0) {
    const top = mind.differentiations[0];
    const uA = mind.cognitiveUnits.get(top.unitAId);
    const uB = mind.cognitiveUnits.get(top.unitBId);
    if (uA && uB) {
      slotA = { unit: uA, streamLabel: uA.discipline };
      slotB = { unit: uB, streamLabel: uB.discipline };
      runPairContrast();
      return;
    }
  }
  const available = Array.from(mind.streams.values()).filter((s) => s.hierarchy.levels.length >= 2);
  if (available.length < 2) return;
  const sA = mind.streams.get(activeStreamId) || available[0];
  const sB = available.find((s) => s.id !== sA.id) || available[1];
  const lvA = sA.hierarchy.levels[Math.min(1, sA.hierarchy.levels.length - 1)];
  const lvB = sB.hierarchy.levels[Math.min(1, sB.hierarchy.levels.length - 1)];
  if (!lvA || !lvB || !lvA.units[0] || !lvB.units[0]) return;
  slotA = { unit: lvA.units[0], streamLabel: sA.shortLabel };
  slotB = { unit: lvB.units[0], streamLabel: sB.shortLabel };
  runPairContrast();
}

function runPairContrast() {
  if (!slotA || !slotB) return;
  activeContrast = createRotorizedContrast(slotA.unit, slotB.unit, slotA.streamLabel, slotB.streamLabel);
  mind.recordContrast(activeContrast);
  if (mind.contrasts.length >= 2) {
    activeMetaContrast = createMetaContrastRotor(mind.contrasts[0], mind.contrasts[1]);
  }
  updateSidebarReadouts();
}

function updateSidebarReadouts() {
  if (txtEnvHeader && mind.embodimentState) {
    const emb = mind.embodimentState;
    txtEnvHeader.textContent = `${emb.deviceLabel} · 감각 ${emb.activeOrgans.length} 활성 / ${emb.lockedOrgans.length} 연결가능`;
  }
  if (!inspectorText) return;
  const st = mind.streams.get(activeStreamId);
  const strideVal = sliderStride ? Number(sliderStride.value) : 1;
  const strideIdx = Math.max(0, Math.min(3, strideVal - 1));
  if (valOffset && sliderOffset) valOffset.textContent = `${sliderOffset.value} step`;
  if (valStride) valStride.textContent = `${strideVal}x · ${TIME_UNIT_LABELS[strideIdx]}`;
  if (valSensitivity && sliderSensitivity) valSensitivity.textContent = Number(sliderSensitivity.value).toFixed(2);
  if (txtAlignNote && sliderOffset) txtAlignNote.textContent = `위상 ${sliderOffset.value}`;
  if (txtCogCount) txtCogCount.textContent = `${mind.cognitiveUnits.size}현상 · ${mind.l3Clusters.length}공명허브 · ${mind.differentiations.length}분화`;
  if (txtImagCount) txtImagCount.textContent = `격리 ${mind.imaginedUnits.length}건`;
  if (txtCausalCount) txtCausalCount.textContent = `판별 ${mind.causalDiscernments.length}쌍`;
  if (txtInquiryMeta) {
    const b = getCachedLearningBench();
    txtInquiryMeta.textContent = `${mind.emergentLayers.length}층 · 오차 -${b.avgReductionPct}% · #${mind.sovereignCycleCount}`;
  }
  if (txtExternalMeta) {
    const extParts = [];
    if (mind.liveTelemetryMeta) extParts.push(mind.liveTelemetryMeta.externalConnected ? '기상+호스트' : '호스트실측');
    if (mind.foragingLog.length > 0) extParts.push(`탐색 ${mind.foragingLog.length}`);
    if (mind.interventionLog.length > 0) extParts.push(`개입 ${mind.interventionLog.length}`);
    if (audioCaptureActive) extParts.push('청각활성');
    txtExternalMeta.textContent = extParts.length > 0 ? extParts.join(' · ') : '연동 대기';
  }

  if (txtStreamMeta) {
    if (st) {
      const periods = st.hierarchy.levels.map((l) => Math.round(l.avgPeriod)).join('→');
      txtStreamMeta.textContent = `${st.hierarchy.levels.length}층 · 주기 ${periods}`;
    } else {
      txtStreamMeta.textContent = '신호 대기 중';
    }
  }

  if (metaSlotA && previewSlotA) {
    if (slotA) {
      metaSlotA.textContent = `${slotA.streamLabel} · d${slotA.unit.depth} · τ=${slotA.unit.period}`;
      previewSlotA.textContent = slotA.unit.preview || slotA.unit.id;
    } else {
      metaSlotA.textContent = '미선택';
      previewSlotA.textContent = '학문 현상 또는 계층 단위를 클릭해 지정';
    }
  }

  if (metaSlotB && previewSlotB) {
    if (slotB) {
      metaSlotB.textContent = `${slotB.streamLabel} · d${slotB.unit.depth} · τ=${slotB.unit.period}`;
      previewSlotB.textContent = slotB.unit.preview || slotB.unit.id;
    } else {
      metaSlotB.textContent = '미선택';
      previewSlotB.textContent = '서로 다른 학문·도메인 간 직접 대조 가능';
    }
  }

  if (txtContrastAngle) {
    if (activeContrast) {
      txtContrastAngle.textContent = `Δθ ${activeContrast.angleDeg}° · 전이차 ${activeContrast.jumpContrastAngleDeg}°`;
    } else {
      txtContrastAngle.textContent = '대기';
    }
  }
}

function syncSidebarMode() {
  const showHuman = activeView === 'human5';
  const showTemporal = activeView === 'temporal';
  if (groupHuman5) groupHuman5.classList.toggle('visible', showHuman);
  if (groupTemporal) groupTemporal.classList.toggle('visible', showTemporal);
  if (groupStreams) groupStreams.classList.toggle('visible', !showHuman && !showTemporal);
}

function switchActiveStream(id) {
  activeStreamId = id;
  domainTabButtons.forEach((b) => b.classList.toggle('active', b.dataset.stream === id));
  const cfg = getStreamConfig(id);
  const isVideo = id === 'real_video';
  const isTime = id === 'time_ns_s';

  if (rawInput) rawInput.style.display = isVideo || isTime ? 'none' : 'block';
  if (videoControls) videoControls.classList.toggle('visible', isVideo);

  if (rawInput && !isVideo && !isTime) {
    rawInput.value = streamRawInputs.get(id) || cfg.raw;
    rawInput.placeholder = cfg.placeholder;
  }

  if (isVideo) {
    if (videoEl && !videoEl.src && !videoEl.srcObject) loadVideoEnvironment(currentVideoEnvIdx);
  } else {
    ingestById(id);
  }
  updateSidebarReadouts();
}

// ============================================================================
// Live Video Ingestion
// ============================================================================

function loadVideoEnvironment(idx) {
  currentVideoEnvIdx = ((idx % REAL_VIDEO_ENVS.length) + REAL_VIDEO_ENVS.length) % REAL_VIDEO_ENVS.length;
  const env = REAL_VIDEO_ENVS[currentVideoEnvIdx];
  videoLoadedLabel = env.label;
  liveVisualSourceKind = 'world_video';
  if (btnNextEnv) btnNextEnv.textContent = `실세계 영상 전환 (${currentVideoEnvIdx + 1}/${REAL_VIDEO_ENVS.length})`;
  prevVidLuma = null;
  videoAtomBuffer = [];
  if (videoEl) {
    videoEl.srcObject = null;
    videoEl.src = env.url;
    videoEl.play().catch(() => {});
  }
}

function sampleLiveVideoFrame() {
  if (videoEl.readyState < 2 || videoEl.videoWidth === 0) return;
  videoSampleTick += 1;
  if (videoSampleTick % 3 !== 0) return;

  // High-detail Foveal Face Perception Rotor when live camera is active!
  if (liveVisualSourceKind === 'camera_vision' && faceCtx) {
    faceCtx.drawImage(videoEl, 0, 0, faceOff.width, faceOff.height);
    const fRgba = faceCtx.getImageData(0, 0, faceOff.width, faceOff.height).data;
    if (nativeFaceDetector && !nativeFaceInFlight && videoSampleTick % 9 === 0) {
      nativeFaceInFlight = true;
      nativeFaceDetector
        .detect(faceOff)
        .then((faces) => {
          if (faces && faces.length > 0) {
            const f0 = faces[0];
            const bb = f0.boundingBox;
            const lm = {};
            if (Array.isArray(f0.landmarks)) {
              const eyes = f0.landmarks.filter((l) => l.type === 'eye' && l.locations?.[0]);
              if (eyes.length >= 2) {
                eyes.sort((a, b) => a.locations[0].x - b.locations[0].x);
                lm.leftEye = { x: eyes[0].locations[0].x / faceOff.width, y: eyes[0].locations[0].y / faceOff.height };
                lm.rightEye = { x: eyes[1].locations[0].x / faceOff.width, y: eyes[1].locations[0].y / faceOff.height };
              }
            }
            latestNativeFace = {
              box: {
                x: bb.x / faceOff.width,
                y: bb.y / faceOff.height,
                w: bb.width / faceOff.width,
                h: bb.height / faceOff.height,
              },
              landmarks: lm,
            };
          } else {
            latestNativeFace = null;
          }
        })
        .catch(() => {
          latestNativeFace = null;
        })
        .finally(() => {
          nativeFaceInFlight = false;
        });
    }
    const faceRes = mind.analyzeFaceFovealPixels(fRgba, faceOff.width, faceOff.height, {
      nativeBox: latestNativeFace?.box || null,
      nativeLandmarks: latestNativeFace?.landmarks || null,
      sourceWidth: videoEl.videoWidth,
      sourceHeight: videoEl.videoHeight,
    });
    if (faceRes && faceRes.blinkDetected) {
      rotorPulse = Math.max(rotorPulse, 0.72);
    }
  }

  vidCtx.drawImage(videoEl, 0, 0, vidOff.width, vidOff.height);
  const px = vidCtx.getImageData(0, 0, vidOff.width, vidOff.height).data;
  const count = vidOff.width * vidOff.height;
  const curLuma = new Float32Array(count);
  let meanLuma = 0;
  for (let i = 0; i < count; i++) {
    const p = i * 4;
    const y = (0.299 * px[p] + 0.587 * px[p + 1] + 0.114 * px[p + 2]) / 255;
    curLuma[i] = y;
    meanLuma += y;
  }
  meanLuma /= count;

  const Wv = vidOff.width;
  const Hv = vidOff.height;
  const cols = 12;
  const rows = 9;
  const pw = Math.floor(Wv / cols);
  const ph = Math.floor(Hv / rows);
  const cellN = cols * rows;
  const ch0 = new Float32Array(cellN); // raw luminance Y
  const ch1 = new Float32Array(cellN); // horizontal gradient dY/dx
  const ch2 = new Float32Array(cellN); // vertical gradient dY/dy
  const ch3 = new Float32Array(cellN); // illumination-invariant R-G ratio
  const ch4 = new Float32Array(cellN); // illumination-invariant B-Y ratio
  const ch5 = new Float32Array(cellN); // temporal luminance delta dtY
  const ch6 = new Float32Array(cellN); // local neighbor flux discontinuity
  const ch7 = new Float32Array(cellN); // local spatial luminance contrast

  for (let gy = 0; gy < rows; gy++) {
    for (let gx = 0; gx < cols; gx++) {
      let ySum = 0, rgSum = 0, bySum = 0, n = 0;
      const y0 = gy * ph;
      const x0 = gx * pw;
      for (let dy = 0; dy < ph; dy++) {
        for (let dx = 0; dx < pw; dx++) {
          const p = ((y0 + dy) * Wv + (x0 + dx)) * 4;
          const r = px[p];
          const g = px[p + 1];
          const b = px[p + 2];
          const lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
          const sumRgb = r + g + b;
          ySum += lum;
          rgSum += (r - g) / (sumRgb + 12);
          bySum += (2 * b - r - g) / (2 * sumRgb + 24);
          n += 1;
        }
      }
      const c = gy * cols + gx;
      ch0[c] = ySum / Math.max(1, n);
      ch3[c] = rgSum / Math.max(1, n);
      ch4[c] = bySum / Math.max(1, n);
      ch5[c] = prevPatchLuma ? ch0[c] - prevPatchLuma[c] : 0;
    }
  }

  for (let gy = 0; gy < rows; gy++) {
    for (let gx = 0; gx < cols; gx++) {
      const c = gy * cols + gx;
      const xm = gy * cols + Math.max(0, gx - 1);
      const xp = gy * cols + Math.min(cols - 1, gx + 1);
      const ym = Math.max(0, gy - 1) * cols + gx;
      const yp = Math.min(rows - 1, gy + 1) * cols + gx;
      ch1[c] = ch0[xp] - ch0[xm];
      ch2[c] = ch0[yp] - ch0[ym];
      const nbrMeanY = (ch0[xm] + ch0[xp] + ch0[ym] + ch0[yp]) * 0.25;
      const nbrMeanDt = (ch5[xm] + ch5[xp] + ch5[ym] + ch5[yp]) * 0.25;
      ch7[c] = ch0[c] - nbrMeanY;
      ch6[c] = Math.abs(ch5[c] - nbrMeanDt);
    }
  }

  if (prevPatchLuma) {
    mind.ingestRawSensoryField({
      cols,
      rows,
      channels: { ch0, ch1, ch2, ch3, ch4, ch5, ch6, ch7 },
      ts: Date.now(),
    });
    autoProbeTick += 1;
    // Autonomously probe & expand sensory channels/intersections when open spatial blind spots persist!
    if (
      autoProbeTick % 24 === 0 &&
      mind.rawFieldHistory.length >= 8 &&
      mind.discoveredIntersections.length < 3 &&
      mind.blindSpotLedger.some(
        (b) => b.kind === 'ALIASING_MISSING_AXIS' || b.kind === 'UNPARTITIONED_CASES' || b.kind === 'MISSING_CROSS_INTERSECTION'
      )
    ) {
      mind.probeBlindSpotAndSelfExpand();
    }
  }
  prevPatchLuma = ch0;

  if (prevVidLuma) {
    let leftMotion = 0;
    let rightMotion = 0;
    let totalMotion = 0;
    const halfW = vidOff.width >> 1;
    for (let y = 0; y < vidOff.height; y++) {
      for (let x = 0; x < vidOff.width; x++) {
        const idx = y * vidOff.width + x;
        const d = curLuma[idx] - prevVidLuma[idx];
        totalMotion += Math.abs(d);
        if (x < halfW) leftMotion += d;
        else rightMotion += d;
      }
    }
    const motionNorm = totalMotion / count;
    const dirBias = (rightMotion - leftMotion) / (count * 0.5);
    const val = motionNorm * 18.0 + dirBias * 10.0 + (meanLuma - 0.5) * 2.0;
    videoAtomBuffer.push({ v: val, glyph: `${(motionNorm * 100).toFixed(1)}` });
    if (videoAtomBuffer.length > 110) videoAtomBuffer.shift();

    if (videoAtomBuffer.length >= 16 && videoAtomBuffer.length % 4 === 0) {
      ingestById('real_video', { atoms: videoAtomBuffer.slice(-84) });
    }

    // Real-time Synchronous Audio <-> Vision Cross-Modal Binding tick!
    if (audioCaptureActive && audioAnalyser && audioDataBuf) {
      audioAnalyser.getByteFrequencyData(audioDataBuf);
      const bins = audioDataBuf.length;
      const third = Math.max(1, Math.floor(bins / 3));
      let low = 0, mid = 0, high = 0;
      for (let i = 0; i < bins; i++) {
        const val = audioDataBuf[i] / 255;
        if (i < third) low += val;
        else if (i < third * 2) mid += val;
        else high += val;
      }
      low /= third;
      mid /= third;
      high /= Math.max(1, bins - third * 2);
      const audioEnergy = (low + mid + high) / 3;
      const visionRotor = rotorFromBivector(motionNorm * 14.0, (meanLuma - 0.5) * 2.2, dirBias * 10.0);
      const audioRotor = rotorFromBivector(low * 2.4, mid * 2.4, high * 2.4);
      mind.ingestAudioVisionTick(visionRotor, audioRotor, { audioEnergy, visionMotion: motionNorm });
    }
  }
  prevVidLuma = curLuma;
}

// ============================================================================
// External Reality Bridge Actions (Live Telemetry · Active Foraging · do(X) · Audio)
// ============================================================================

async function syncLiveExternalWorld(silent = false) {
  try {
    const res = await fetch('/api/reality/live-telemetry');
    const data = await res.json();
    if (res.ok && data.status === 'ok') {
      mind.ingestLiveExternalTelemetry(data);
      cachedBenchKey = '';
      if (!silent) {
        setInspectorHtml(
          `<strong>외부 현실 시계열 동기화 완료</strong> · ${escapeHtml(data.source_label)} · ${escapeHtml(data.weather_summary || '')}`
        );
      }
      updateSidebarReadouts();
      return data;
    }
  } catch (err) {
    if (!silent) setInspectorText(`라이브 외부 시계열 동기화 오류: ${err.message}`);
  }
  return null;
}

async function forageExternalReality(queryText = '', source = 'auto', triggerReason = '수동 외부 탐색', targetAbsenceId = null) {
  if (autoForageInFlight) return null;
  autoForageInFlight = true;
  try {
    const q = String(queryText || '').trim();
    const isUrl = /^https?:\/\//i.test(q);
    const payload = isUrl
      ? { query: q, source: 'external_url', url: q }
      : { query: q || '인과율', source };
    const res = await fetch('/api/reality/forage', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (res.ok && data.status === 'ok' && data.raw_text) {
      const entry = mind.ingestForagedReality(data, triggerReason, targetAbsenceId);
      cachedBenchKey = '';
      if (entry) {
        const li = entry.internalization;
        const liNote = li && li.before && li.after
          ? ` · 인과 내재화 +${li.addedEdgesCount}간선(결핍 ${Math.round(li.before.meanDeficit * 100)}%→${Math.round(li.after.meanDeficit * 100)}%)`
          : '';
        setInspectorHtml(
          `<strong>[외부 현실 탐색: ${escapeHtml(entry.sourceType)}] ${escapeHtml(entry.title)}</strong> · ` +
            `L0 기저 ${entry.zeroShotL0ErrDeg}° → 학습 후 ${entry.learnedAfterErrDeg}° · ${escapeHtml(entry.growthNote)}${escapeHtml(liNote)}`
        );
      }
      updateSidebarReadouts();
      return entry;
    }
  } catch (err) {
    setInspectorText(`외부 현실 탐색 오류: ${err.message}`);
  } finally {
    autoForageInFlight = false;
  }
  return null;
}

async function executeCausalInterventionDo() {
  interventionCounter += 1;
  const useHostPulse = interventionCounter % 3 === 0;
  try {
    if (useHostPulse) {
      const workUnits = 20000 + (interventionCounter % 4) * 14000;
      const res = await fetch('/api/reality/intervene', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'HOST_WORK_PULSE', work_units: workUnits }),
      });
      const data = await res.json();
      if (res.ok && data.status === 'ok') {
        const entry = mind.recordCausalIntervention(
          `host_pulse_${workUnits}`,
          `호스트 CPU 펄스(${workUnits})`,
          data.reaction_series,
          data.summary
        );
        cachedBenchKey = '';
        if (entry) {
          setInspectorHtml(`<strong>${escapeHtml(entry.verdictLabel)}</strong> · ${escapeHtml(entry.summary)}`);
        }
        updateSidebarReadouts();
        return entry;
      }
    } else {
      const coupling = Number((0.35 + ((interventionCounter * 0.42) % 1.4)).toFixed(2));
      const driveFreq = Number((0.85 + ((interventionCounter * 0.37) % 1.6)).toFixed(2));
      const impulse = interventionCounter % 2 === 1 ? 0.65 : -0.55;
      const res = await fetch('/api/reality/intervene', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          action: 'COUPLED_OSCILLATOR_DO',
          coupling,
          drive_freq: driveFreq,
          impulse,
          damping: 0.08,
        }),
      });
      const data = await res.json();
      if (res.ok && data.status === 'ok') {
        const bucketKey = `osc_c${coupling > 1.0 ? 'H' : 'L'}_imp${impulse > 0 ? 'P' : 'N'}`;
        const entry = mind.recordCausalIntervention(
          bucketKey,
          `결합진동자 do(k=${coupling}, f=${driveFreq}, Δv=${impulse})`,
          data.reaction_series,
          data.summary
        );
        cachedBenchKey = '';
        if (entry) {
          setInspectorHtml(`<strong>${escapeHtml(entry.verdictLabel)}</strong> · ${escapeHtml(entry.summary)}`);
        }
        updateSidebarReadouts();
        return entry;
      }
    }
  } catch (err) {
    setInspectorText(`능동 개입 오류: ${err.message}`);
  }
  return null;
}

function runEpistemicBlindSpotProbe() {
  const probe = mind.probeBlindSpotAndSelfExpand();
  const visRect = mind.rectifyVisualField2D();
  const langRect = mind.rectifyLanguageStructures();
  const univ = mind.extractUniversalCrossPrinciples();
  const alignments = mind.alignCrossMediumStructures();

  const summaryParts = [];
  if (visRect && visRect.splitPair) summaryParts.push(`시각(면↔면): ${visRect.splitPair.summaryKo}`);
  if (mind.motionRectification) summaryParts.push(`운동(궤적↔궤적): ${mind.motionRectification.summaryKo}`);
  if (langRect && langRect.bifurcations[0]) summaryParts.push(`언어(선↔선): ${langRect.bifurcations[0].summaryKo}`);

  if (summaryParts.length > 0) {
    setInspectorHtml(
      `<strong>[매질 보존 계층 정류 · 교차정합 ${alignments.length}쌍]</strong> · ${escapeHtml(summaryParts.join('  |  '))}`
    );
  } else if (probe) {
    setInspectorHtml(
      `<strong>[무지 자각·능동 탐구] ${escapeHtml(probe.title)}</strong> · ${escapeHtml(probe.detail)}`
    );
  }
  updateSidebarReadouts();
  return { probe, visRect, langRect, univ, alignments };
}

let glyphCanvas = null;
function rasterizeGlyph2D(char, { fontPx = 28, tiltDeg = 0, canvasSize = 48 } = {}) {
  if (typeof document === 'undefined') return null;
  if (!glyphCanvas) glyphCanvas = document.createElement('canvas');
  glyphCanvas.width = canvasSize;
  glyphCanvas.height = canvasSize;
  const gctx = glyphCanvas.getContext('2d', { willReadFrequently: true });
  if (!gctx) return null;
  gctx.fillStyle = '#000000';
  gctx.fillRect(0, 0, canvasSize, canvasSize);
  gctx.save();
  gctx.translate(canvasSize * 0.5, canvasSize * 0.52);
  gctx.rotate((tiltDeg * Math.PI) / 180);
  gctx.fillStyle = '#ffffff';
  gctx.textAlign = 'center';
  gctx.textBaseline = 'middle';
  gctx.font = `700 ${fontPx}px Arial, "Helvetica Neue", sans-serif`;
  gctx.fillText(char, 0, 0);
  gctx.restore();

  const img = gctx.getImageData(0, 0, canvasSize, canvasSize).data;
  const grid = new Float32Array(canvasSize * canvasSize);
  for (let i = 0; i < grid.length; i++) {
    grid[i] = img[i * 4] / 255;
  }
  return { grid, w: canvasSize, h: canvasSize };
}

function runFractalScaleRotorCycle(quiet = false) {
  // 1. Scale-/Depth-/Tilt-invariant vertical folding of real 2D canvas-rasterized 'a'
  const aSpecs = [
    { label: 'a(근거리·대)', fontPx: 36, tiltDeg: 0 },
    { label: 'a(중거리·중)', fontPx: 28, tiltDeg: 0 },
    { label: 'a(원거리·소)', fontPx: 20, tiltDeg: 0 },
    { label: 'a(기울임+14°)', fontPx: 28, tiltDeg: 14 },
  ];
  const aResults = [];
  for (const sp of aSpecs) {
    const ras = rasterizeGlyph2D('a', sp);
    if (ras) {
      aResults.push(
        mind.foldVisualGlyphIntoScaleRotor(ras.grid, ras.w, ras.h, {
          label: sp.label,
          outcomeTag: '모음_a',
        })
      );
    }
  }

  // 2. Causal outcome conflict ('p' vs 'd') -> Active Δ² Meta-Rule Self-Revision!
  const rasP = rasterizeGlyph2D('p', { fontPx: 30, tiltDeg: 0 });
  const rasD = rasterizeGlyph2D('d', { fontPx: 30, tiltDeg: 0 });
  const pRes = rasP
    ? mind.foldVisualGlyphIntoScaleRotor(rasP.grid, rasP.w, rasP.h, {
        label: 'p(좌줄기·상고리)',
        outcomeTag: '전방_개방(pin)',
      })
    : null;
  const dRes = rasD
    ? mind.foldVisualGlyphIntoScaleRotor(rasD.grid, rasD.w, rasD.h, {
        label: 'd(우줄기·하고리)',
        outcomeTag: '후방_닫힘(din)',
      })
    : null;

  // 3. Connected multi-scale language chain:
  //    Ground '사과' and '물' ONCE in the S4 cognitive-sensory-causal hierarchy,
  //    then attach 'apple' ("apple = 사과") and 'water' ("water = 물") by a SINGLE O(1) bridge link
  //    with ZERO re-entered traits -> instant inheritance of all sensory, physical, and causal understanding!
  mind.bindWordToPhysicalReferent({
    word: '사과',
    lang: 'ko',
    sensoryTraits: ['둥근_구형', '붉은_광택', '아삭한_식감', '달콤한_향'],
    physicalTraits: ['과실_열매', '손에_쥐는_질량', '낙하_중력'],
    causalRules: ['손에서 놓으면 중력으로 낙하', '베어 물면 아삭한 파절과 단맛 방출', '시간 경과 시 산화·부패'],
  });
  const appleBridge = mind.linkExpressionToGroundedWord({
    newWord: 'apple',
    lang: 'en',
    knownWord: '사과',
  });
  mind.bindWordToPhysicalReferent({
    word: '물',
    lang: 'ko',
    sensoryTraits: ['투명_반사', '차가운_촉감', '흐름_파동'],
    physicalTraits: ['유체_액체', '용기_형태_적응'],
    causalRules: ['기울이면 낮은 곳으로 흐름', '가열하면 증발·냉각하면 결빙'],
  });
  mind.linkExpressionToGroundedWord({
    newWord: 'water',
    lang: 'en',
    knownWord: '물',
  });

  // 4. Domain-Blind Open Multi-Dimensional Fractal Hub (ZERO hardcoded domains, units, or physics!)
  //    Distance, mass, weight, color, taste, smell, unit scales (g<->kg, mm<->m), & perspective shifts
  //    all enter the EXACT SAME open hub mechanism!
  mind.ingestOpenObservation({
    hub: '사과',
    symbol: '사과',
    values: {
      질량_kg: 0.2,
      질량_g: 200,
      지름_mm: 80,
      지름_m: 0.08,
      색상_파장nm: 635,
      둥근정도: 0.92,
      단맛: 0.85,
      아삭함: 0.9,
      향기: '달콤한_과실향',
      거리_m: 1.0,
      겉보기각도_deg: 4.58,
      무게_N: 1.962,
    },
    context: { 환경: '지구' },
  });
  mind.ingestOpenObservation({
    hub: '사과',
    values: { 거리_m: 2.0, 겉보기각도_deg: 2.29 },
  });
  mind.ingestOpenObservation({
    hub: '배',
    symbol: '배',
    values: {
      질량_kg: 0.35,
      질량_g: 350,
      지름_mm: 95,
      지름_m: 0.095,
      색상_파장nm: 575,
      둥근정도: 0.82,
      단맛: 0.9,
      아삭함: 0.88,
      향기: '달콤한_과실향',
      무게_N: 3.4335,
    },
    context: { 환경: '지구' },
  });
  mind.ingestOpenObservation({
    hub: '붉은_고무공',
    symbol: '붉은_고무공',
    values: {
      질량_kg: 0.5,
      질량_g: 500,
      지름_mm: 85,
      지름_m: 0.085,
      색상_파장nm: 638,
      둥근정도: 0.99,
      단맛: 0.0,
      아삭함: 0.05,
      향기: '고무_무향',
      무게_N: 4.905,
    },
    context: { 환경: '지구' },
  });
  mind.ingestOpenObservation({
    hub: '붉은_고무공',
    values: { 질량_kg: 0.5, 무게_N: 0.81 },
    context: { 환경: '달' },
  });
  mind.ingestOpenObservation({
    hub: '돌멩이',
    symbol: '돌멩이',
    values: { 질량_kg: 1.0, 질량_g: 1000, 무게_N: 1.62 },
    context: { 환경: '달' },
  });
  mind.ingestOpenObservation({
    hub: '돌멩이',
    values: { 질량_kg: 1.0, 무게_N: 9.81 },
    context: { 환경: '지구' },
  });

  // Single O(1) symbolic bridge -> 'apple' inherits EVERY open axis of '사과' with ZERO re-entry!
  const openAppleBridge = mind.linkSymbolToOpenHub({ newSymbol: 'apple', knownSymbol: '사과' });
  const openLaws = mind.discoverOpenAxisLaws();
  // Zero-shot cross-dimensional predictions on UNSEEN situations for 'apple':
  const moonWeightPred = mind.predictAcrossOpenDimensions({
    symbolOrHub: 'apple',
    targetAxis: '무게_N',
    context: { 환경: '달' },
  });
  const farAnglePred = mind.predictAcrossOpenDimensions({
    symbolOrHub: 'apple',
    targetAxis: '겉보기각도_deg',
    givenValues: { 거리_m: 4.0 },
  });
  // Active multi-dimensional Perspective Rotor Shift: [Visual Color/Shape] -> [Taste/Texture/Aroma]
  const pShift = mind.shiftPerspective(
    ['색상_파장nm', '둥근정도'],
    ['단맛', '아삭함', '향기'],
    '시각·색채관점',
    '미각·후각관점'
  );
  const humanAudit = mind.compareElysiaAgainstHumanArchetype();

  const appleTrace = mind.traceConnectedScales('apple');
  const rev = mind.metaRuleRevisions[0] || null;
  const ratio = Number((mind.fractalSampleCount / Math.max(1, mind.fractalInvariants.length)).toFixed(2));

  if (!quiet) {
    const parts = [
      `개방형 ${mind.openAxes.size}축·단위접기 ${openLaws.scaleLinks.length}·결합법칙 ${openLaws.couplingLaws.length}`,
    ];
    if (moonWeightPred && typeof moonWeightPred.predictedValue === 'number') {
      parts.push(`apple 달무게 영샷예측 ${moonWeightPred.predictedValue}N`);
    }
    if (pShift) parts.push(pShift.summaryKo);
    parts.push(humanAudit.summaryKo);
    setInspectorHtml(`<strong>[도메인-블라인드 다차원 로터 · 인간 원형 대조]</strong> · ${escapeHtml(parts.join('  |  '))}`);
  }
  updateSidebarReadouts();
  return { aResults, pRes, dRes, appleBridge, openAppleBridge, openLaws, moonWeightPred, farAnglePred, pShift, humanAudit, appleTrace, rev, ratio };
}

function runCodeGraphicsEngineCycle(quiet = false) {
  // 1. CODE & LOGIC: Cross-language real execution folding (JS for-loop vs Python while-loop -> ONE Logic Hub!)
  //    PLUS active do(X) operator mutation ('+' -> '*') observed step-by-step on curve trajectory!
  const jsProg = mind.executeAndGroundLogicProgram({
    symbol: 'js_for_sum',
    lang: 'javascript',
    sourceCode: 'function sum(arr){ let acc = 0; for(let i=0; i<arr.length; i++){ acc += arr[i]; } return acc; }',
    kernel: { op: 'sum', init: 0 },
    inputs: [2, 4, 6, 8, 10],
    mutateDo: { op: 'product', init: 1 },
  });
  const pyProg = mind.executeAndGroundLogicProgram({
    symbol: 'py_while_sum',
    lang: 'python',
    sourceCode: 'def sum_arr(arr):\n  total = 0\n  i = 0\n  while i < len(arr):\n    total += arr[i]\n    i += 1\n  return total',
    kernel: { op: 'sum', init: 0 },
    inputs: [2, 4, 6, 8, 10],
  });
  // Single O(1) symbolic bridge for C++ std::accumulate -> immediately inherits execution hub!
  const cppBridge = mind.linkSymbolToOpenHub({ newSymbol: 'cpp_accumulate', knownSymbol: 'js_for_sum' });

  // 2. GRAPHICS & SHADER: Real 16x16 hemisphere pixel rendering across light-distance do(X) interventions!
  //    Auto-discovers inverse-square irradiance falloff (lightDist^2 * avgLuma = const) domain-blindly!
  const sh1 = mind.groundGraphicsShaderViaPixels({ hub: '셰이더_표면', lightDist: 1.0, lightAngleDeg: 25, roughness: 0.25 });
  const sh2 = mind.groundGraphicsShaderViaPixels({ hub: '셰이더_표면', lightDist: 2.0, lightAngleDeg: 25, roughness: 0.25 });
  const sh3 = mind.groundGraphicsShaderViaPixels({ hub: '셰이더_표면', lightDist: 4.0, lightAngleDeg: 25, roughness: 0.25 });

  // 3. GAME ENGINE LOOP: Real physics bounce + draw-call render workload across CPU_SW vs GPU_BATCH!
  //    Auto-discovers FPS * frameMs = 1000 AND frameMs = f(renderer) * drawCalls!
  mind.groundGameEngineLoopViaDo({ hub: '게임엔진_루프', engineSymbol: 'WebGL_rAF', rendererContext: 'CPU_SW', drawCalls: 100, entityCount: 120 });
  mind.groundGameEngineLoopViaDo({ hub: '게임엔진_루프', engineSymbol: 'WebGL_rAF', rendererContext: 'CPU_SW', drawCalls: 200, entityCount: 240 });
  mind.groundGameEngineLoopViaDo({ hub: '게임엔진_루프', engineSymbol: 'WebGL_rAF', rendererContext: 'GPU_BATCH', drawCalls: 100, entityCount: 120 });
  mind.groundGameEngineLoopViaDo({ hub: '게임엔진_루프', engineSymbol: 'WebGL_rAF', rendererContext: 'GPU_BATCH', drawCalls: 400, entityCount: 480 });

  // O(1) Cross-Engine bridges: Unity_Update <-> WebGL_rAF, Unreal_Tick <-> Unity_Update
  mind.linkSymbolToOpenHub({ newSymbol: 'Unity_Update', knownSymbol: 'WebGL_rAF' });
  const unrealBridge = mind.linkSymbolToOpenHub({ newSymbol: 'Unreal_Tick', knownSymbol: 'Unity_Update' });

  const laws = mind.discoverOpenAxisLaws();

  // Zero-shot 2-hop prediction on UNSEEN workload for bridged 'Unreal_Tick':
  //   drawCalls=800 + renderer=GPU_BATCH -> 1st hop predicts frameMs=12.0ms -> 2nd hop predicts FPS=83.33!
  const unrealFpsPred = mind.predictAcrossOpenDimensions({
    symbolOrHub: 'Unreal_Tick',
    targetAxis: '프레임속도_FPS',
    givenValues: { 드로우콜: 800 },
    context: { 렌더러: 'GPU_BATCH' },
  });
  const shaderPred = mind.predictAcrossOpenDimensions({
    symbolOrHub: '셰이더_표면',
    targetAxis: '표면평균휘도',
    givenValues: { 광원거리제곱_m2: 9.0 },
  });

  // 4. AUTONOMOUS ADAPTIVE SPATIAL (LOD 16²..512² on real WebGL GPU) & TEMPORAL (dt/Hz) RESOLUTION CONTROL!
  const adaptiveSpatial = mind.autonomouslyRegulateSpatialResolution({
    startSize: 16,
    maxSize: 512,
    frameBudgetMs: 8.0,
    targetSpatialRmse: 0.025,
    lightDist: 1.0,
    lightAngleDeg: 25,
    roughness: 0.18,
    renderCallback: renderShaderWebGLGPU,
  });
  const adaptiveTemporal = mind.autonomouslyRegulateTemporalResolution({
    startDt: 0.1,
    minDt: 0.0025,
    durationSec: 2.0,
    targetTemporalErr: 0.015,
    stiffness: 28.0,
    damping: 0.55,
  });

  const allLaws = mind.discoverOpenAxisLaws();

  if (!quiet) {
    const parts = [
      adaptiveSpatial.summaryKo,
      adaptiveTemporal.summaryKo,
      `Unreal_Tick(800콜·GPU) 2단 영샷예측 ${unrealFpsPred?.predictedValue ?? '?'} FPS`,
      `자가발견 법칙 ${allLaws.couplingLaws.length}개`,
    ];
    setInspectorHtml(`<strong>[자율 공간·시간 해상도 로터 · WebGL GPU 실행접지]</strong> · ${escapeHtml(parts.join('  |  '))}`);
  }
  updateSidebarReadouts();
  return { jsProg, pyProg, cppBridge, sh1, sh2, sh3, unrealBridge, laws: allLaws, unrealFpsPred, shaderPred, adaptiveSpatial, adaptiveTemporal };
}

// Native WebGL GPU Fragment Shader Backend controlled directly by Elysia's Spatial Scale Rotor!
let glShaderCanvas = null;
let glCtx = null;
let glProg = null;
let glUniforms = null;

function ensureWebGLShaderBackend() {
  if (glProg && glCtx) return true;
  if (typeof document === 'undefined') return false;
  try {
    glShaderCanvas = document.createElement('canvas');
    glCtx =
      glShaderCanvas.getContext('webgl', { preserveDrawingBuffer: true, antialias: false }) ||
      glShaderCanvas.getContext('experimental-webgl', { preserveDrawingBuffer: true, antialias: false });
    if (!glCtx) return false;

    const vsSrc = `
      attribute vec2 aPos;
      varying vec2 vUv;
      void main() {
        vUv = aPos;
        gl_Position = vec4(aPos, 0.0, 1.0);
      }
    `;
    const fsSrc = `
      precision mediump float;
      varying vec2 vUv;
      uniform float uLightDistSq;
      uniform float uLightAngleRad;
      uniform float uRoughness;
      void main() {
        float r2 = dot(vUv, vUv);
        if (r2 > 0.92) {
          gl_FragColor = vec4(0.03, 0.05, 0.09, 1.0);
          return;
        }
        float nz = sqrt(max(0.001, 1.0 - r2));
        vec3 N = normalize(vec3(vUv.x, -vUv.y, nz));
        vec3 L = normalize(vec3(sin(uLightAngleRad), -0.25, cos(uLightAngleRad)));
        vec3 H = normalize(L + vec3(0.0, 0.0, 1.0));
        float shininess = max(2.0, (1.0 - clamp(uRoughness, 0.05, 0.95)) * 48.0);
        float diff = 0.9 * max(0.0, dot(N, L));
        float spec = (1.0 - uRoughness) * 0.45 * pow(max(0.0, dot(N, H)), shininess);
        float irr = clamp((diff + spec) / max(0.04, uLightDistSq), 0.0, 1.0);
        vec3 col = mix(vec3(0.07, 0.22, 0.36), vec3(0.92, 0.98, 1.0), irr);
        gl_FragColor = vec4(col * irr + vec3(0.02, 0.04, 0.07) * (1.0 - irr), 1.0);
      }
    `;
    const compile = (type, src) => {
      const sh = glCtx.createShader(type);
      glCtx.shaderSource(sh, src);
      glCtx.compileShader(sh);
      if (!glCtx.getShaderParameter(sh, glCtx.COMPILE_STATUS)) return null;
      return sh;
    };
    const vs = compile(glCtx.VERTEX_SHADER, vsSrc);
    const fs = compile(glCtx.FRAGMENT_SHADER, fsSrc);
    if (!vs || !fs) return false;

    const prog = glCtx.createProgram();
    glCtx.attachShader(prog, vs);
    glCtx.attachShader(prog, fs);
    glCtx.linkProgram(prog);
    if (!glCtx.getProgramParameter(prog, glCtx.LINK_STATUS)) return false;

    const buf = glCtx.createBuffer();
    glCtx.bindBuffer(glCtx.ARRAY_BUFFER, buf);
    glCtx.bufferData(glCtx.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), glCtx.STATIC_DRAW);
    const loc = glCtx.getAttribLocation(prog, 'aPos');
    glCtx.enableVertexAttribArray(loc);
    glCtx.vertexAttribPointer(loc, 2, glCtx.FLOAT, false, 0, 0);

    glProg = prog;
    glUniforms = {
      uLightDistSq: glCtx.getUniformLocation(prog, 'uLightDistSq'),
      uLightAngleRad: glCtx.getUniformLocation(prog, 'uLightAngleRad'),
      uRoughness: glCtx.getUniformLocation(prog, 'uRoughness'),
    };
    return true;
  } catch {
    return false;
  }
}

function renderShaderWebGLGPU(size, { lightDist = 1.0, lightAngleDeg = 25, roughness = 0.18 } = {}) {
  if (!ensureWebGLShaderBackend()) return null;
  const sz = Math.max(8, Math.min(1024, Math.round(size)));
  const t0 = performance.now();
  if (glShaderCanvas.width !== sz || glShaderCanvas.height !== sz) {
    glShaderCanvas.width = sz;
    glShaderCanvas.height = sz;
  }
  glCtx.viewport(0, 0, sz, sz);
  glCtx.useProgram(glProg);
  glCtx.uniform1f(glUniforms.uLightDistSq, Math.max(0.04, lightDist * lightDist));
  glCtx.uniform1f(glUniforms.uLightAngleRad, (lightAngleDeg * Math.PI) / 180);
  glCtx.uniform1f(glUniforms.uRoughness, roughness);
  glCtx.drawArrays(glCtx.TRIANGLE_STRIP, 0, 4);
  glCtx.finish();
  const gpuDrawMs = Math.max(0.02, performance.now() - t0);

  // Read luminance buffer for genuine multi-scale sub-pixel RMSE measurement
  const rgba = new Uint8Array(sz * sz * 4);
  glCtx.readPixels(0, 0, sz, sz, glCtx.RGBA, glCtx.UNSIGNED_BYTE, rgba);
  const grid = new Float32Array(sz * sz);
  let sumLuma = 0;
  let lit = 0;
  for (let i = 0; i < grid.length; i++) {
    const luma = (0.299 * rgba[i * 4] + 0.587 * rgba[i * 4 + 1] + 0.114 * rgba[i * 4 + 2]) / 255;
    grid[i] = luma;
    if (luma > 0.08) {
      sumLuma += luma;
      lit += 1;
    }
  }
  return {
    grid,
    size: sz,
    avgLuma: Number((sumLuma / Math.max(1, lit)).toFixed(5)),
    renderMs: Number(gpuDrawMs.toFixed(3)),
    backend: 'WEBGL_GPU',
  };
}

async function toggleAudioVisionBinding() {
  if (audioCaptureActive) {
    audioCaptureActive = false;
    if (audioMicStream) {
      audioMicStream.getTracks().forEach((t) => t.stop());
      audioMicStream = null;
    }
    mind.updateOrganStatus('mic_audio', 'AVAILABLE_LOCKED');
    if (btnMicAudio) {
      btnMicAudio.textContent = '시청각 접지: 꺼짐';
      btnMicAudio.classList.remove('btn-amber');
    }
    updateSidebarReadouts();
    return { active: false };
  }
  try {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) {
      setInspectorText('이 브라우저는 Web Audio API를 지원하지 않습니다.');
      return { active: false, error: 'Web Audio API 미지원' };
    }
    if (!audioCtx) audioCtx = new AC();
    if (audioCtx.state === 'suspended') await audioCtx.resume();
    audioAnalyser = audioCtx.createAnalyser();
    audioAnalyser.fftSize = 128;
    audioDataBuf = new Uint8Array(audioAnalyser.frequencyBinCount);

    let modeLabel = '';
    if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
      try {
        audioMicStream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
        const micSrc = audioCtx.createMediaStreamSource(audioMicStream);
        micSrc.connect(audioAnalyser);
        modeLabel = '실시간 마이크 + 시각 로터 동기화';
      } catch (micErr) {
        return { active: false, error: micErr?.message || '마이크 권한이 거부되었습니다.' };
      }
    }
    audioCaptureActive = true;
    mind.updateOrganStatus('mic_audio', 'ACTIVE');
    if (btnMicAudio) {
      btnMicAudio.textContent = '시청각 접지: 켜짐';
      btnMicAudio.classList.add('btn-amber');
    }
    setInspectorHtml(`<strong>시청각 교차 접지 활성</strong> · ${escapeHtml(modeLabel || '오디오 스펙트럼 동기화 중')}`);
    updateSidebarReadouts();
    return { active: true, modeLabel };
  } catch (err) {
    setInspectorText(`청각 접지 시작 실패: ${err.message}`);
    return { active: false, error: err.message };
  }
}

// ============================================================================
// Persistence (/api/brain/state v5)
// ============================================================================

async function saveBrainToServer() {
  const payload = mind.exportState();
  try {
    const res = await fetch('/api/brain/state', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (res.ok && data.status === 'ok') {
      if (btnSaveBrain) {
        const orig = btnSaveBrain.textContent;
        btnSaveBrain.textContent = '저장 완료';
        setTimeout(() => {
          btnSaveBrain.textContent = orig;
        }, 1600);
      }
      setInspectorHtml(
        `<strong>기억 저장 완료</strong> · 5계층 현상 ${data.cognitive_units_count ?? 0}개 · ` +
          `내부 상상 ${data.imagined_count ?? 0}건 · 인과 판별 ${data.causal_discernments_count ?? 0}쌍 · 자율 탐구 ${data.inquiry_count ?? 0}회`
      );
      return true;
    }
    setInspectorText(`저장 실패: ${data.message || res.status}`);
  } catch (err) {
    setInspectorText(`저장 오류: ${err.message}`);
  }
  return false;
}

async function loadSavedBrain() {
  try {
    const res = await fetch('/api/brain/state');
    if (!res.ok) return;
    const data = await res.json();
    if (data && data.brain && Number(data.brain.version) === 5) {
      mind.importState(data.brain);
    }
  } catch {
    // Clean initial boot
  }
}

// ============================================================================
// Canvas Sizing & Shared Rotor Drawing Primitives
// ============================================================================

function resizeCanvas() {
  const rect = mainCanvas.parentElement.getBoundingClientRect();
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  mainCanvas.width = Math.max(320, Math.floor(rect.width * dpr));
  mainCanvas.height = Math.max(240, Math.floor(rect.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function drawMiniRotorDial(cx, cy, r, rotor, phaseSpin = 0, highlight = false) {
  const info = rotorAxisInfo(rotor);
  const color = PLANE_COLOR[info.planeCode] || '#38bdf8';

  ctx.save();
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.strokeStyle = highlight ? color : 'rgba(148,163,184,0.28)';
  ctx.lineWidth = highlight ? 1.6 : 1;
  ctx.stroke();

  const theta = info.angleRad + phaseSpin * (0.22 + Math.abs(info.flux) * 0.35);
  const rx = cx + Math.cos(theta) * (r - 2);
  const ry = cy + Math.sin(theta) * (r - 2);
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(rx, ry);
  ctx.strokeStyle = color;
  ctx.lineWidth = highlight ? 2 : 1.5;
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(rx, ry, 2.2, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();
  ctx.restore();
}

function drawSpinSphere(cx, cy, radius, rotor, title, subtitle) {
  const info = rotorAxisInfo(rotor);
  const color = PLANE_COLOR[info.planeCode] || '#38bdf8';

  ctx.save();
  ctx.strokeStyle = '#1e293b';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.arc(cx, cy, radius, 0, Math.PI * 2);
  ctx.stroke();

  ctx.beginPath();
  ctx.ellipse(cx, cy, radius, radius * 0.34, 0, 0, Math.PI * 2);
  ctx.stroke();

  ctx.beginPath();
  ctx.ellipse(cx, cy, radius * 0.34, radius, 0, 0, Math.PI * 2);
  ctx.stroke();

  const axes = [
    { dx: 1, dy: 0, col: 'rgba(244,63,94,0.65)', lbl: 'Flux' },
    { dx: 0, dy: -1, col: 'rgba(56,189,248,0.65)', lbl: 'Order' },
    { dx: -0.68, dy: 0.58, col: 'rgba(245,158,11,0.65)', lbl: 'Diff' },
  ];
  ctx.font = '10px "IBM Plex Mono", monospace';
  for (const ax of axes) {
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + ax.dx * radius, cy + ax.dy * radius);
    ctx.strokeStyle = ax.col;
    ctx.stroke();
    ctx.fillStyle = ax.col;
    ctx.fillText(ax.lbl, cx + ax.dx * (radius + 10) - 10, cy + ax.dy * (radius + 10) + 3);
  }

  const [ax, ay, az] = info.axis;
  const px = cx + (ax * 0.85 - az * 0.45) * radius * Math.sin(info.angleRad * 0.5);
  const py = cy + (-ay * 0.85 + az * 0.42) * radius * Math.sin(info.angleRad * 0.5);

  ctx.beginPath();
  ctx.arc(cx, cy, radius * 0.62, -Math.PI * 0.5, -Math.PI * 0.5 + info.angleRad);
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.4;
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(px, py);
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(px, py, 5, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();

  ctx.fillStyle = '#e2e8f0';
  ctx.font = '600 13px "Plus Jakarta Sans", sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(title, cx, cy - radius - 22);

  ctx.fillStyle = '#94a3b8';
  ctx.font = '11px "IBM Plex Mono", monospace';
  ctx.fillText(subtitle, cx, cy + radius + 24);
  ctx.fillStyle = color;
  ctx.fillText(`θ=${info.angleDeg.toFixed(1)}° · ${info.dominantPlane}`, cx, cy + radius + 40);
  ctx.restore();
}

// ============================================================================
// VIEW 1: 5-Layer Human Cognitive Hierarchy (L1..L5 Cross-Discipline Observatory)
// ============================================================================

function renderHumanFiveLayerView(W, H) {
  cogHitBoxes = [];
  diffHitBoxes = [];
  const padX = 26;

  ctx.fillStyle = '#e2e8f0';
  ctx.font = '600 15px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('인간 인지 5계층 로터 공간 — 타 학문 자동 연결(L3) · 반례 분화(L4) · 관점 무지 경계(L5)', padX, 28);

  ctx.fillStyle = '#8b9bb4';
  ctx.font = '12px "IBM Plex Mono", monospace';
  ctx.fillText(
    `활성 관점 L5: ${activeLens.label} · L3 공명 허브 ${mind.l3Clusters.length}개 · L4 자동 분화 ${mind.differentiations.length}쌍 · 현상 클릭으로 A/B 대조`,
    padX,
    46
  );

  const clusters = mind.l3Clusters;
  const topY = 64;
  const splitX = Math.floor(W * 0.62);
  const leftW = splitX - padX - 14;
  const rightX = splitX + 6;
  const rightW = W - rightX - padX;

  // LEFT REGION: L3 Cross-Discipline Resonance Clusters & Member Discipline Cards (with L5 Perspective Visibility)
  const clusterCount = Math.max(1, clusters.length);
  const availH = H - topY - 18;
  const clusterGap = 12;
  const clusterH = Math.max(118, (availH - clusterGap * (clusterCount - 1)) / clusterCount);

  for (let cIdx = 0; cIdx < clusters.length; cIdx++) {
    const cl = clusters[cIdx];
    const cy = topY + cIdx * (clusterH + clusterGap);

    ctx.fillStyle = '#0d111a';
    ctx.strokeStyle = cl.crossDisciplineCount >= 2 ? 'rgba(16,185,129,0.45)' : '#1e293b';
    ctx.lineWidth = 1;
    ctx.fillRect(padX, cy, leftW, clusterH);
    ctx.strokeRect(padX, cy, leftW, clusterH);

    // L3 Cluster Header + Schema Rotor Dial
    drawMiniRotorDial(padX + 24, cy + 24, 13, cl.rotor, animClock * 0.7, cl.crossDisciplineCount >= 2);
    ctx.fillStyle = '#e2e8f0';
    ctx.font = '600 13px "Plus Jakarta Sans", sans-serif';
    ctx.fillText(`L3 공명 허브 ${cIdx + 1} · ${cl.archetype}`, padX + 46, cy + 22);

    ctx.fillStyle = cl.crossDisciplineCount >= 2 ? '#10b981' : '#8b9bb4';
    ctx.font = '11px "IBM Plex Mono", monospace';
    ctx.fillText(
      `${cl.crossDisciplineCount}개 학문 공명 (${cl.disciplines.join(' · ')}) · 편차 ±${cl.meanSpreadDeg}°`,
      padX + 46,
      cy + 39
    );

    // Render member phenomenon cards inside this L3 cluster
    const members = cl.members;
    const cols = Math.min(members.length, 4);
    const cardGap = 8;
    const cardW = (leftW - 24 - cardGap * (cols - 1)) / Math.max(1, cols);
    const cardH = Math.max(54, clusterH - 60);
    const cardY = cy + 50;

    for (let mIdx = 0; mIdx < members.length; mIdx++) {
      const m = members[mIdx];
      const colIdx = mIdx % cols;
      const mx = padX + 12 + colIdx * (cardW + cardGap);
      const persp = observeUnderPerspective(m, activeLens);
      const isSel = selectedCogUnit && selectedCogUnit.id === m.id;
      const isA = slotA && slotA.unit.id === m.id;
      const isB = slotB && slotB.unit.id === m.id;

      // Dim visibility slightly when L5 lens blind-spots this phenomenon's constraint plane
      const alpha = 0.45 + (persp.visibilityPct / 100) * 0.55;
      ctx.save();
      ctx.globalAlpha = isSel ? 1 : alpha;
      ctx.fillStyle = isSel ? '#13263d' : '#090d16';
      ctx.fillRect(mx, cardY, cardW, cardH);
      ctx.strokeStyle = isSel ? '#38bdf8' : isA ? '#10b981' : isB ? '#f59e0b' : '#1e293b';
      ctx.lineWidth = isSel || isA || isB ? 1.8 : 1;
      ctx.strokeRect(mx, cardY, cardW, cardH);

      // Top bar colored by L4 constraint dominant plane
      const l4Col = PLANE_COLOR[m.l4Axis.planeCode] || '#38bdf8';
      ctx.fillStyle = l4Col;
      ctx.fillRect(mx, cardY, cardW, 2.5);

      ctx.beginPath();
      ctx.rect(mx + 8, cardY + 6, cardW - 16, cardH - 10);
      ctx.clip();

      ctx.fillStyle = '#94a3b8';
      ctx.font = '600 10.5px "IBM Plex Mono", monospace';
      ctx.fillText(`${m.discipline} · 가시 ${persp.visibilityPct}%`, mx + 8, cardY + 20);

      ctx.fillStyle = '#e2e8f0';
      ctx.font = '600 12px "Plus Jakarta Sans", sans-serif';
      ctx.fillText(m.title, mx + 8, cardY + 38);

      ctx.fillStyle = '#8b9bb4';
      ctx.font = '10px "IBM Plex Mono", monospace';
      ctx.fillText(
        `L2 순환${m.topology.cycleCount}/분기${m.topology.branchCount} · L4 ${m.l4Axis.dominantPlane.split(' ')[0]}`,
        mx + 8,
        cardY + 54
      );
      ctx.restore();

      if (isA || isB) {
        ctx.fillStyle = isA ? '#10b981' : '#f59e0b';
        ctx.font = '700 10px "IBM Plex Mono", monospace';
        ctx.fillText(isA ? 'A' : 'B', mx + cardW - 13, cardY + 15);
      }

      cogHitBoxes.push({ x: mx, y: cardY, w: cardW, h: cardH, unit: m });
    }
  }

  // RIGHT REGION: Top = Selected Phenomenon's L1->L5 Stack & L5 Ignorance Boundary;
  //               Bottom = L4 Automatic Differentiation Branches (Counterexample Splits!)
  const topBoxH = Math.min(248, Math.floor(availH * 0.46));
  ctx.fillStyle = '#0d111a';
  ctx.strokeStyle = '#1e293b';
  ctx.lineWidth = 1;
  ctx.fillRect(rightX, topY, rightW, topBoxH);
  ctx.strokeRect(rightX, topY, rightW, topBoxH);

  if (selectedCogUnit) {
    const u = selectedCogUnit;
    const persp = observeUnderPerspective(u, activeLens);
    ctx.fillStyle = '#e2e8f0';
    ctx.font = '600 13px "Plus Jakarta Sans", sans-serif';
    ctx.fillText(`선택 현상의 5계층 로터 해부 · ${u.discipline}`, rightX + 14, topY + 24);

    ctx.fillStyle = '#38bdf8';
    ctx.font = '600 12px "IBM Plex Mono", monospace';
    ctx.fillText(u.title, rightX + 14, topY + 43);

    const rows = [
      { lvl: 'L1 감각·차분', rotor: u.l1Rotor, desc: `원시 위상 평균 · ${rotorAxisInfo(u.l1Rotor).dominantPlane}` },
      { lvl: 'L2 경계·위상', rotor: u.l2Rotor, desc: `노드 ${u.topology.nodeCount} · 간선 ${u.topology.edgeCount} · 순환 ${u.topology.cycleCount} · 분기 ${u.topology.branchCount}` },
      { lvl: 'L3 인과 스키마', rotor: u.l3SchemaRotor, desc: `구동 ${u.schemaSignature.drive} · 순환 ${u.schemaSignature.cycle} · 여과 ${u.schemaSignature.gating} · 분기 ${u.schemaSignature.branching}` },
      { lvl: 'L4 고유 제약', rotor: u.l4ConstraintRotor, desc: `대사 ${(u.constraintProfile.embodiedCost * 100).toFixed(0)}% · 규칙 ${(u.constraintProfile.formalRule * 100).toFixed(0)}% · 주체 ${(u.constraintProfile.adaptiveAgency * 100).toFixed(0)}%` },
      { lvl: 'L5 관점·무지', rotor: persp.rotatedRotor, desc: `가시성 ${persp.visibilityPct}% · ${persp.hiddenAxis}` },
    ];

    let ry = topY + 66;
    const stepY = Math.min(34, (topBoxH - 76) / rows.length);
    for (const r of rows) {
      drawMiniRotorDial(rightX + 24, ry + 4, 10, r.rotor, animClock, r.lvl.startsWith('L3') || r.lvl.startsWith('L4'));
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '600 11px "IBM Plex Mono", monospace';
      ctx.fillText(r.lvl, rightX + 42, ry + 4);
      ctx.fillStyle = r.lvl.startsWith('L5') && persp.visibilityPct < 50 ? '#f59e0b' : '#94a3b8';
      ctx.font = '10.5px "IBM Plex Mono", monospace';
      ctx.save();
      ctx.beginPath();
      ctx.rect(rightX + 132, ry - 10, rightW - 144, 22);
      ctx.clip();
      ctx.fillText(r.desc, rightX + 134, ry + 4);
      ctx.restore();
      ry += stepY;
    }
  }

  // Bottom Right Box: L4 Counterexample & Constraint Automatic Differentiation Branches
  const diffY = topY + topBoxH + 12;
  const diffH = H - diffY - 18;
  ctx.fillStyle = '#0d111a';
  ctx.strokeStyle = '#1e293b';
  ctx.fillRect(rightX, diffY, rightW, diffH);
  ctx.strokeRect(rightX, diffY, rightW, diffH);

  ctx.fillStyle = '#e2e8f0';
  ctx.font = '600 13px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('L4 반례·제약 기반 자동 분화 트리 (공명 후 갈라지는 경계)', rightX + 14, diffY + 24);

  const visibleDiffs = mind.differentiations.filter((d) =>
    !selectedCogUnit || d.unitAId === selectedCogUnit.id || d.unitBId === selectedCogUnit.id
  );
  const diffsToShow = visibleDiffs.length > 0 ? visibleDiffs : mind.differentiations;

  let dy = diffY + 42;
  const itemH = 56;
  for (let i = 0; i < diffsToShow.length; i++) {
    if (dy + itemH > diffY + diffH - 8) break;
    const d = diffsToShow[i];
    const isSelDiff = selectedDiffId === d.id;

    ctx.fillStyle = isSelDiff ? '#142336' : '#090d16';
    ctx.strokeStyle = isSelDiff ? '#38bdf8' : '#1e293b';
    ctx.fillRect(rightX + 12, dy, rightW - 24, itemH - 6);
    ctx.strokeRect(rightX + 12, dy, rightW - 24, itemH - 6);

    ctx.save();
    ctx.beginPath();
    ctx.rect(rightX + 20, dy + 4, rightW - 40, itemH - 12);
    ctx.clip();

    ctx.fillStyle = '#e2e8f0';
    ctx.font = '600 11.5px "Plus Jakarta Sans", sans-serif';
    ctx.fillText(`${d.disciplineA}(${d.titleA}) ↔ ${d.disciplineB}(${d.titleB})`, rightX + 20, dy + 17);

    ctx.fillStyle = '#10b981';
    ctx.font = '10.5px "IBM Plex Mono", monospace';
    ctx.fillText(
      `L3 공명 ${d.l3AngleDeg}°  →  L4 분화각 ${d.l4DivergenceDeg}° (${d.primarySplitAxis})`,
      rightX + 20,
      dy + 34
    );

    ctx.fillStyle = '#94a3b8';
    ctx.font = '10px "IBM Plex Mono", monospace';
    ctx.fillText(`${d.branchNoteA}  |  ${d.branchNoteB}`, rightX + 20, dy + 46);
    ctx.restore();

    diffHitBoxes.push({ x: rightX + 12, y: dy, w: rightW - 24, h: itemH - 6, diff: d });
    dy += itemH;
  }
}

// ============================================================================
// VIEW 2: L1-L2 Recursive Scale Hierarchy
// ============================================================================

function renderHierarchyView(W, H) {
  unitHitBoxes = [];
  const st = mind.streams.get(activeStreamId);
  if (!st || st.hierarchy.levels.length === 0) {
    ctx.fillStyle = '#8b9bb4';
    ctx.font = '13px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('원시 흐름을 투입하면 경계 불연속과 중첩 주기만으로 스케일 계층이 자라납니다.', 32, 48);
    return;
  }

  const levels = st.hierarchy.levels;
  const padX = 28;
  const headerH = 54;
  const usableW = W - padX * 2 - 96;
  const leftAxisX = padX + 96;

  ctx.fillStyle = '#e2e8f0';
  ctx.font = '600 15px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(`${st.domain} — 경계 기반 자가 조직 스케일 계층 (L1·L2)`, padX, 28);
  ctx.fillStyle = '#8b9bb4';
  ctx.font = '12px "IBM Plex Mono", monospace';
  ctx.fillText(
    `원자 ${st.rawAtomCount}개 · 창발 깊이 ${levels.length}층 (고정 층수 없음) · 위상 오프셋 ${st.phaseOffset} · 단위 클릭으로 분화/비교 지정`,
    padX,
    46
  );

  const totalSpan = Math.max(1, st.rawAtomCount);
  const availH = H - headerH - 28;
  const rowGap = 14;
  const rowH = Math.max(44, Math.min(82, (availH - rowGap * (levels.length - 1)) / levels.length));

  const lineageIds = new Set();
  function collectDescendants(u) {
    if (!u) return;
    lineageIds.add(u.id);
    if (u.children) for (const ch of u.children) collectDescendants(ch);
  }
  if (selectedUnit && selectedUnit.streamId === st.id) collectDescendants(selectedUnit);

  const levelPos = new Map();

  for (let idx = 0; idx < levels.length; idx++) {
    const d = levels.length - 1 - idx;
    const lv = levels[d];
    const y = headerH + idx * (rowH + rowGap);

    ctx.fillStyle = '#e2e8f0';
    ctx.font = '600 12px "IBM Plex Mono", monospace';
    ctx.fillText(`Depth ${d}`, padX, y + rowH * 0.42);
    ctx.fillStyle = '#8b9bb4';
    ctx.font = '11px "IBM Plex Mono", monospace';
    ctx.fillText(`τ̄=${lv.avgPeriod.toFixed(1)} · ${lv.units.length}단위`, padX, y + rowH * 0.68);

    ctx.strokeStyle = 'rgba(30,41,59,0.55)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(leftAxisX, y + rowH);
    ctx.lineTo(leftAxisX + usableW, y + rowH);
    ctx.stroke();

    const boxes = [];
    for (let i = 0; i < lv.units.length; i++) {
      const u = lv.units[i];
      const x0 = leftAxisX + (u.span[0] / totalSpan) * usableW;
      const x1 = leftAxisX + (u.span[1] / totalSpan) * usableW;
      const w = Math.max(4, x1 - x0 - 2);
      const h = rowH - 12;
      const uy = y + 4;

      const info = rotorAxisInfo(u.rotor);
      const col = PLANE_COLOR[info.planeCode] || '#38bdf8';
      const isSelected = selectedUnit && selectedUnit.id === u.id;
      const isLineage = lineageIds.has(u.id);
      const isSlotA = slotA && slotA.unit.id === u.id;
      const isSlotB = slotB && slotB.unit.id === u.id;

      ctx.fillStyle = isSelected
        ? 'rgba(56,189,248,0.22)'
        : isLineage
        ? 'rgba(16,185,129,0.14)'
        : 'rgba(15,23,42,0.88)';
      ctx.fillRect(x0, uy, w, h);

      ctx.strokeStyle = isSelected
        ? '#38bdf8'
        : isSlotA
        ? '#10b981'
        : isSlotB
        ? '#f59e0b'
        : isLineage
        ? 'rgba(16,185,129,0.75)'
        : 'rgba(51,65,85,0.85)';
      ctx.lineWidth = isSelected || isSlotA || isSlotB ? 1.8 : 1;
      ctx.strokeRect(x0, uy, w, h);

      ctx.fillStyle = col;
      ctx.fillRect(x0, uy, w, 2.5);

      if (w >= 46) {
        drawMiniRotorDial(x0 + 16, uy + h * 0.54, Math.min(11, h * 0.28), u.rotor, animClock, isSelected);
        ctx.save();
        ctx.beginPath();
        ctx.rect(x0 + 30, uy + 2, w - 34, h - 4);
        ctx.clip();
        ctx.fillStyle = '#e2e8f0';
        ctx.font = '11px "IBM Plex Mono", monospace';
        ctx.fillText(u.preview || `u${i}`, x0 + 32, uy + h * 0.46);
        ctx.fillStyle = '#8b9bb4';
        ctx.font = '10px "IBM Plex Mono", monospace';
        ctx.fillText(`τ=${u.period} · ${info.angleDeg.toFixed(0)}°`, x0 + 32, uy + h * 0.78);
        ctx.restore();
      } else if (w >= 14) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(x0 + 1, uy + 2, w - 2, h - 4);
        ctx.clip();
        ctx.fillStyle = '#cbd5e1';
        ctx.font = '10px "IBM Plex Mono", monospace';
        ctx.fillText(u.preview.slice(0, 2), x0 + 2, uy + h * 0.62);
        ctx.restore();
      }

      if (isSlotA || isSlotB) {
        ctx.fillStyle = isSlotA ? '#10b981' : '#f59e0b';
        ctx.font = '700 10px "IBM Plex Mono", monospace';
        ctx.fillText(isSlotA ? 'A' : 'B', x0 + w - 11, uy + 13);
      }

      const box = { x: x0, y: uy, w, h, unit: u, cx: x0 + w * 0.5, bottomY: uy + h, topY: uy };
      unitHitBoxes.push(box);
      boxes.push(box);
    }

    for (let i = 0; i < lv.contrasts.length; i++) {
      const c = lv.contrasts[i];
      const uNext = lv.units[i + 1];
      const bx = leftAxisX + (uNext.span[0] / totalSpan) * usableW - 1;
      const spikeH = Math.min(rowH - 8, (c.angle / Math.PI) * (rowH - 8));
      ctx.strokeStyle = c.angle > 1.05 ? 'rgba(245,158,11,0.85)' : 'rgba(148,163,184,0.22)';
      ctx.lineWidth = c.angle > 1.05 ? 1.8 : 1;
      ctx.beginPath();
      ctx.moveTo(bx, y + rowH - 4);
      ctx.lineTo(bx, y + rowH - 4 - spikeH);
      ctx.stroke();
    }

    levelPos.set(d, boxes);
  }

  for (let d = levels.length - 1; d >= 1; d--) {
    const parentBoxes = levelPos.get(d) || [];
    const childBoxes = levelPos.get(d - 1) || [];
    const childMap = new Map(childBoxes.map((b) => [b.unit.id, b]));

    for (const pb of parentBoxes) {
      const isHighlighted = lineageIds.has(pb.unit.id);
      if (!isHighlighted && levels.length > 4) continue;
      for (const ch of pb.unit.children) {
        const cb = childMap.get(ch.id);
        if (!cb) continue;
        ctx.beginPath();
        ctx.moveTo(pb.cx, pb.bottomY);
        ctx.bezierCurveTo(pb.cx, (pb.bottomY + cb.topY) * 0.5, cb.cx, (pb.bottomY + cb.topY) * 0.5, cb.cx, cb.topY);
        ctx.strokeStyle = isHighlighted ? 'rgba(56,189,248,0.55)' : 'rgba(148,163,184,0.14)';
        ctx.lineWidth = isHighlighted ? 1.4 : 0.8;
        ctx.stroke();
      }
    }
  }
}

// ============================================================================
// VIEW 3: Rotorized Comparison & Meta-Contrast Workspace
// ============================================================================

function renderContrastView(W, H) {
  contrastCardHitBoxes = [];
  const padX = 28;
  ctx.fillStyle = '#e2e8f0';
  ctx.font = '600 15px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('비교·대조 로터 공간 — 비교 행위 자체의 로터화 (C = R_B · R_A†)', padX, 28);

  if (!activeContrast || !slotA || !slotB) {
    ctx.fillStyle = '#8b9bb4';
    ctx.font = '13px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('좌측 [교차 자동 대조]를 누르거나 두 현상/단위를 A·B에 지정하세요.', padX, 64);
    return;
  }

  const c = activeContrast;
  ctx.fillStyle = '#8b9bb4';
  ctx.font = '12px "IBM Plex Mono", monospace';
  ctx.fillText(
    `${c.streamLabelA}(${c.previewA.slice(0, 18)}) ↔ ${c.streamLabelB}(${c.previewB.slice(0, 18)}) · ` +
    `전이/스키마 원리차 ${c.jumpContrastAngleDeg}° · 샌드위치 복원 오차 ${c.closureErrDeg}°`,
    padX,
    46
  );

  const sphereY = Math.min(205, H * 0.34);
  const sphereR = Math.max(54, Math.min(76, W * 0.085));
  const xA = W * 0.19;
  const xC = W * 0.50;
  const xB = W * 0.81;

  ctx.strokeStyle = 'rgba(56,189,248,0.35)';
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(xA + sphereR + 14, sphereY);
  ctx.lineTo(xC - sphereR - 14, sphereY);
  ctx.moveTo(xC + sphereR + 14, sphereY);
  ctx.lineTo(xB - sphereR - 14, sphereY);
  ctx.stroke();
  ctx.setLineDash([]);

  drawSpinSphere(xA, sphereY, sphereR, slotA.unit.rotor, `로터 A · ${c.streamLabelA}`, `d${c.depthA} · τ=${c.periodA}`);
  drawSpinSphere(xC, sphereY, sphereR * 1.08, c.rotor, '비교·대조 로터 C = R_B · R_A†', `원리·전이차 ${c.jumpContrastAngleDeg}°`);
  drawSpinSphere(xB, sphereY, sphereR, slotB.unit.rotor, `로터 B · ${c.streamLabelB}`, `d${c.depthB} · τ=${c.periodB}`);

  const bandY = sphereY + sphereR + 68;
  const halfW = (W - padX * 2 - 20) * 0.5;

  ctx.fillStyle = '#0d111a';
  ctx.strokeStyle = '#1e293b';
  ctx.lineWidth = 1;
  ctx.fillRect(padX, bandY, halfW, 136);
  ctx.strokeRect(padX, bandY, halfW, 136);

  ctx.fillStyle = '#e2e8f0';
  ctx.font = '600 13px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('전이·스키마 원리 대조 (Jump_B · Jump_A†)', padX + 14, bandY + 24);

  ctx.fillStyle = c.jumpContrastAngleDeg < 34 ? '#10b981' : '#f59e0b';
  ctx.font = '600 18px "IBM Plex Mono", monospace';
  ctx.fillText(
    `${c.jumpContrastAngleDeg.toFixed(1)}°  ${c.jumpContrastAngleDeg < 34 ? '● 동일 원리 공명' : '▲ 원리 축 분화'}`,
    padX + 14,
    bandY + 54
  );

  ctx.fillStyle = '#94a3b8';
  ctx.font = '11px "IBM Plex Mono", monospace';
  ctx.fillText(`대비 축: ${c.jumpContrastAxis.dominantPlane}`, padX + 14, bandY + 80);
  if (activeMetaContrast) {
    ctx.fillStyle = activeMetaContrast.isResonantPrinciple ? '#10b981' : '#cbd5e1';
    ctx.fillText(
      `메타 비교 로터 (M=C₂·C₁†): ${activeMetaContrast.angleDeg}° · ${activeMetaContrast.axisInfo.dominantPlane}`,
      padX + 14,
      bandY + 104
    );
  }

  const rightX = padX + halfW + 20;
  ctx.fillStyle = '#0d111a';
  ctx.strokeStyle = '#1e293b';
  ctx.fillRect(rightX, bandY, halfW, 136);
  ctx.strokeRect(rightX, bandY, halfW, 136);

  ctx.fillStyle = '#e2e8f0';
  ctx.font = '600 13px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('하향 분화 / L4 제약 대조', rightX + 14, bandY + 24);

  if (slotA.unit.constraintProfile && slotB.unit.constraintProfile) {
    const pA = slotA.unit.constraintProfile;
    const pB = slotB.unit.constraintProfile;
    const axes = [
      { label: '물리·대사 제약', a: pA.embodiedCost, b: pB.embodiedCost, col: '#f43f5e' },
      { label: '규칙·기호 제약', a: pA.formalRule, b: pB.formalRule, col: '#38bdf8' },
      { label: '적응·주체 제약', a: pA.adaptiveAgency, b: pB.adaptiveAgency, col: '#f59e0b' },
    ];
    let ay = bandY + 50;
    for (const ax of axes) {
      ctx.fillStyle = '#cbd5e1';
      ctx.font = '11px "IBM Plex Mono", monospace';
      ctx.fillText(`${ax.label}  A:${(ax.a * 100).toFixed(0)}% vs B:${(ax.b * 100).toFixed(0)}%`, rightX + 14, ay);
      const barX = rightX + 210;
      const maxBarW = Math.max(40, halfW - 226);
      ctx.fillStyle = 'rgba(148,163,184,0.16)';
      ctx.fillRect(barX, ay - 9, maxBarW, 10);
      ctx.fillStyle = ax.col;
      ctx.fillRect(barX, ay - 9, maxBarW * ax.a, 4.5);
      ctx.fillStyle = '#e2e8f0';
      ctx.fillRect(barX, ay - 3.5, maxBarW * ax.b, 4.5);
      ay += 28;
    }
  } else if (c.childContrasts.length > 0) {
    const barW = (halfW - 28) / c.childContrasts.length;
    for (let i = 0; i < c.childContrasts.length; i++) {
      const ch = c.childContrasts[i];
      const bx = rightX + 14 + i * barW;
      const bh = Math.max(8, Math.min(1, ch.angleDeg / 180) * 62);
      ctx.fillStyle = PLANE_COLOR[ch.planeCode] || '#38bdf8';
      ctx.fillRect(bx + 4, bandY + 106 - bh, Math.max(8, barW - 10), bh);
      ctx.fillStyle = '#cbd5e1';
      ctx.font = '10px "IBM Plex Mono", monospace';
      ctx.fillText(`${ch.angleDeg.toFixed(0)}°`, bx + 4, bandY + 102 - bh);
    }
  }

  const listY = bandY + 154;
  if (listY + 40 < H) {
    ctx.fillStyle = '#8b9bb4';
    ctx.font = '600 11px "Plus Jakarta Sans", sans-serif';
    ctx.fillText(`누적 비교 로터 (${mind.contrasts.length}개) — 클릭 시 현재 비교 로터와 메타 비교(M=C₂·C₁†) 수행`, padX, listY + 12);

    const cardW = 212;
    const cardH = Math.min(54, H - listY - 26);
    const maxCards = Math.max(1, Math.floor((W - padX * 2) / (cardW + 8)));
    for (let i = 0; i < Math.min(mind.contrasts.length, maxCards); i++) {
      const item = mind.contrasts[i];
      const cx = padX + i * (cardW + 8);
      const cy = listY + 20;
      const isCur = activeContrast && item.id === activeContrast.id;

      ctx.fillStyle = isCur ? '#132238' : '#0d111a';
      ctx.strokeStyle = isCur ? '#38bdf8' : '#1e293b';
      ctx.fillRect(cx, cy, cardW, cardH);
      ctx.strokeRect(cx, cy, cardW, cardH);

      ctx.fillStyle = '#e2e8f0';
      ctx.font = '600 11px "IBM Plex Mono", monospace';
      ctx.fillText(`${item.streamLabelA} ↔ ${item.streamLabelB}`, cx + 10, cy + 20);
      ctx.fillStyle = '#94a3b8';
      ctx.font = '10px "IBM Plex Mono", monospace';
      ctx.fillText(`Δθ ${item.angleDeg}° · 전이차 ${item.jumpContrastAngleDeg}°`, cx + 10, cy + 38);

      contrastCardHitBoxes.push({ x: cx, y: cy, w: cardW, h: cardH, contrast: item });
    }
  }
}

// ============================================================================
// VIEW 2: Sovereign Autonomous Plan -> Design -> Execute -> Alternative Pivot
//         -> Re-learn -> Self-Growing Hierarchy Observatory
// ============================================================================

function renderTemporalInquiryView(W, H) {
  imagHitBoxes = [];
  causalHitBoxes = [];
  inquiryHitBoxes = [];
  episodeHitBoxes = [];
  methodHitBoxes = [];

  const padX = 24;
  const topY = 62;
  const gap = 12;

  const bench = getCachedLearningBench();
  const selfGrownLayers = mind.emergentLayers.filter((l) => l.origin === 'SELF_GROWN').length;
  const maxTier = mind.emergentLayers.reduce((mx, l) => Math.max(mx, l.tier), 0);
  const transferCount = mind.emergentLayers.reduce((s, l) => s + Math.max(0, (l.verifiedStreams?.length || 1) - 1), 0);
  const accCount = mind.emergentLayers.reduce((s, l) => s + (l.accommodations || 0), 0);
  const rejectedCount = mind.sovereignEpisodes.filter((e) => e.outcome === 'UNRESOLVED_FRICTION').length;

  ctx.fillStyle = '#e2e8f0';
  ctx.font = '600 15px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('실측 예측 부호화 · 실패 원인 진단 · 피아제 조절 · 활성 하향 예측 계층 관측소', padX, 28);

  ctx.fillStyle = bench.avgReductionDeg > 0 ? '#6ee7b7' : '#8b9bb4';
  ctx.font = '12px "IBM Plex Mono", monospace';
  ctx.fillText(
    `전 흐름 미지 미래 오차: L0 미학습 ${bench.avgL0ErrDeg}° → 현재 스택 ${bench.avgStackErrDeg}° (-${bench.avgReductionDeg}° / -${bench.avgReductionPct}%) · ` +
    `활성 층 ${mind.emergentLayers.length}개 (L0~L${maxTier}, 자가창발 +${selfGrownLayers}) · 전이 ${transferCount} · 조절 ${accCount} · 기각 ${rejectedCount}`,
    padX,
    46
  );

  const halfW = Math.floor((W - padX * 2 - gap) * 0.5);
  const availH = H - topY - 16;
  const topH = Math.floor((availH - gap) * 0.50);
  const botH = availH - topH - gap;
  const rightX = padX + halfW + gap;
  const botY = topY + topH + gap;

  // ---- QUADRANT 1 (Top-Left): Real Out-of-Sample Predictive Learning Cycles ----
  ctx.fillStyle = '#0d111a';
  ctx.strokeStyle = '#1e293b';
  ctx.lineWidth = 1;
  ctx.fillRect(padX, topY, halfW, topH);
  ctx.strokeRect(padX, topY, halfW, topH);

  ctx.fillStyle = '#e2e8f0';
  ctx.font = '600 13px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('실측 미래 예측 사이클 (과거 학습 → 미지 미래 검증 → 실패 원인 진단 → 대안/조절)', padX + 14, topY + 22);

  let ey = topY + 38;
  const epCardH = 70;
  for (let i = 0; i < mind.sovereignEpisodes.length; i++) {
    if (ey + epCardH > topY + topH - 6) break;
    const ep = mind.sovereignEpisodes[i];
    const isSel = selectedEpisodeId === ep.id;
    const isPivot = ep.outcome === 'PLAN_B_PIVOT_RESOLVED';
    const isOk = ep.outcome === 'PLAN_A_RESOLVED';
    const accentCol = isPivot ? '#f59e0b' : isOk ? '#10b981' : '#f43f5e';

    ctx.fillStyle = isSel ? '#142336' : '#090d16';
    ctx.strokeStyle = isSel ? '#38bdf8' : '#1e293b';
    ctx.fillRect(padX + 12, ey, halfW - 24, epCardH - 6);
    ctx.strokeRect(padX + 12, ey, halfW - 24, epCardH - 6);

    ctx.fillStyle = accentCol;
    ctx.fillRect(padX + 12, ey, halfW - 24, 2);

    ctx.save();
    ctx.beginPath();
    ctx.rect(padX + 18, ey + 4, halfW - 36, epCardH - 10);
    ctx.clip();

    ctx.fillStyle = accentCol;
    ctx.font = '600 10.5px "IBM Plex Mono", monospace';
    ctx.fillText(
      `#${ep.cycle} ${ep.outcomeLabel} · 미지미래 ${ep.beforeTensionDeg}° → ${ep.afterTensionDeg}° (L0 ${ep.l0BaselineErrDeg}°)` +
      (ep.failureCode ? ` · [${ep.failureCode}]` : ''),
      padX + 20,
      ey + 16
    );

    ctx.fillStyle = '#e2e8f0';
    ctx.font = '600 11px "Plus Jakarta Sans", sans-serif';
    ctx.fillText(
      ep.planB
        ? `A[${ep.planA.label}](미래 ${ep.planA.gainDeg >= 0 ? '-' : '+'}${Math.abs(ep.planA.gainDeg)}°) → B[${ep.planB.label}](${ep.planB.gainDeg >= 0 ? '-' : '+'}${Math.abs(ep.planB.gainDeg)}°)`
        : `대상: ${ep.targetDesc} · 가설 A[${ep.planA.label}] (미래 -${ep.planA.gainDeg}°)`,
      padX + 20,
      ey + 33
    );

    ctx.fillStyle = '#94a3b8';
    ctx.font = '10px "IBM Plex Mono", monospace';
    ctx.fillText(ep.growthNote, padX + 20, ey + 50);
    ctx.restore();

    episodeHitBoxes.push({ x: padX + 12, y: ey, w: halfW - 24, h: epCardH - 6, episode: ep });
    ey += epCardH;
  }

  // ---- QUADRANT 2 (Top-Right): Active Top-Down Predictive Hierarchy (L0 -> L1 -> L2 -> ...) ----
  ctx.fillStyle = '#0d111a';
  ctx.strokeStyle = selfGrownLayers > 0 ? 'rgba(16,185,129,0.45)' : '#1e293b';
  ctx.fillRect(rightX, topY, halfW, topH);
  ctx.strokeRect(rightX, topY, halfW, topH);

  ctx.fillStyle = '#e2e8f0';
  ctx.font = '600 13px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('활성 하향 예측 계층 스택 (실제 미래 예측에 곱해지는 실증 층만 편입)', rightX + 14, topY + 22);

  const layersDesc = mind.emergentLayers.slice().sort((a, b) => b.tier - a.tier || b.testGainDeg - a.testGainDeg);
  const maxVisibleLayers = Math.min(layersDesc.length, 6);
  const stackAvailH = topH - 46;
  const layerRowH = Math.max(34, Math.min(52, stackAvailH / Math.max(1, maxVisibleLayers) - 5));

  let lyY = topY + 38;
  for (let i = 0; i < maxVisibleLayers; i++) {
    const ly = layersDesc[i];
    const isSelf = ly.origin === 'SELF_GROWN';
    const isTransferred = (ly.verifiedStreams?.length || 0) >= 2;

    ctx.fillStyle = isTransferred ? '#122434' : isSelf ? '#0c231c' : '#090d16';
    ctx.strokeStyle = isTransferred ? 'rgba(56,189,248,0.55)' : isSelf ? 'rgba(16,185,129,0.55)' : '#1e293b';
    ctx.fillRect(rightX + 12, lyY, halfW - 24, layerRowH);
    ctx.strokeRect(rightX + 12, lyY, halfW - 24, layerRowH);

    drawMiniRotorDial(rightX + 28, lyY + layerRowH * 0.5, Math.min(11, layerRowH * 0.32), ly.rotor, animClock * (0.45 + ly.tier * 0.14), isSelf);

    ctx.save();
    ctx.beginPath();
    ctx.rect(rightX + 46, lyY + 3, halfW - 64, layerRowH - 6);
    ctx.clip();

    ctx.fillStyle = isTransferred ? '#7dd3fc' : isSelf ? '#a7f3d0' : '#cbd5e1';
    ctx.font = '600 11.5px "Plus Jakarta Sans", sans-serif';
    const tag = !isSelf
      ? '초기 바닥'
      : isTransferred
      ? `전이 확증 ${ly.verifiedStreams.length}영역 · -${ly.testGainDeg}°`
      : `미래 실측 -${ly.testGainDeg}°${ly.accommodations ? ` · 조절 ${ly.accommodations}` : ''}`;
    ctx.fillText(`${ly.name}  [${tag}]`, rightX + 48, lyY + 15);

    ctx.fillStyle = '#94a3b8';
    ctx.font = '10px "IBM Plex Mono", monospace';
    ctx.fillText(ly.reason, rightX + 48, lyY + 30);
    ctx.restore();

    lyY += layerRowH + 5;
  }

  // ---- QUADRANT 3 (Bottom-Left): Empirical Generalization Competence of Predictive Families ----
  ctx.fillStyle = '#0d111a';
  ctx.strokeStyle = '#1e293b';
  ctx.fillRect(padX, botY, halfW, botH);
  ctx.strokeRect(padX, botY, halfW, botH);

  ctx.fillStyle = '#e2e8f0';
  ctx.font = '600 13px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('예측 가설군 실측 일반화 실적 (미지 미래 오차 감소 기준 · 자유도 MDL)', padX + 14, botY + 22);

  const sortedMethods = mind.methodRepertoire
    .slice()
    .sort((a, b) => (b.avgTestGainDeg || 0) - (a.avgTestGainDeg || 0) || b.competence - a.competence);

  let my = botY + 38;
  const mRowH = 33;
  for (let i = 0; i < sortedMethods.length; i++) {
    if (my + mRowH > botY + botH - 6) break;
    const m = sortedMethods[i];
    const isSel = selectedMethodId === m.id;
    const avgGain = Number(m.avgTestGainDeg || 0);
    const barCol = avgGain > 1.5 ? '#10b981' : avgGain < -0.5 ? '#f43f5e' : '#38bdf8';

    ctx.fillStyle = isSel ? '#142336' : '#090d16';
    ctx.strokeStyle = isSel ? '#38bdf8' : '#1e293b';
    ctx.fillRect(padX + 12, my, halfW - 24, mRowH - 4);
    ctx.strokeRect(padX + 12, my, halfW - 24, mRowH - 4);

    ctx.save();
    ctx.beginPath();
    ctx.rect(padX + 18, my + 2, halfW - 144, mRowH - 8);
    ctx.clip();

    ctx.fillStyle = '#e2e8f0';
    ctx.font = '600 11px "IBM Plex Mono", monospace';
    ctx.fillText(`${m.label} (DOF ${m.dof})`, padX + 20, my + 13);

    ctx.fillStyle = '#8b9bb4';
    ctx.font = '9.5px "IBM Plex Mono", monospace';
    ctx.fillText(
      `미래 통과 ${m.successes}/${m.uses} (기각 ${m.failures}) · 평균 미래 오차 ${avgGain >= 0 ? '-' : '+'}${Math.abs(avgGain).toFixed(1)}°`,
      padX + 20,
      my + 25
    );
    ctx.restore();

    const barW = 86;
    const barX = padX + halfW - 110;
    ctx.fillStyle = 'rgba(148,163,184,0.16)';
    ctx.fillRect(barX, my + 9, barW, 8);
    ctx.fillStyle = barCol;
    ctx.fillRect(barX, my + 9, barW * m.competence, 8);
    ctx.fillStyle = barCol;
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.fillText(`${Math.round(m.competence * 100)}%`, barX + barW - 26, my + 26);

    methodHitBoxes.push({ x: padX + 12, y: my, w: halfW - 24, h: mRowH - 4, method: m });
    my += mRowH;
  }

  // ---- QUADRANT 4 (Bottom-Right): External Reality Bridge (Live World · Audio<->Vision · Foraging · do(X)) + Imagination/Causality ----
  ctx.fillStyle = '#0d111a';
  ctx.strokeStyle = '#1e293b';
  ctx.fillRect(rightX, botY, halfW, botH);
  ctx.strokeRect(rightX, botY, halfW, botH);

  ctx.fillStyle = '#e2e8f0';
  ctx.font = '600 13px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('매질 보존 계층 정류 (언어 분기 · 물리 궤적 곡선 · 시각 2D면)', rightX + 14, botY + 22);

  let ry = botY + 36;
  const compactH = 42;

  // Row -1.5: LANGUAGE-MEDIATED SOVEREIGN DELIBERATION & IMPOSSIBILITY SELF-DIAGNOSIS
  const topDelib = mind.languageDeliberationLog?.[0];
  if (topDelib && ry + compactH + 4 <= botY + botH - 4) {
    const dlH = compactH + 4;
    const isOk = topDelib.verdict === 'ACHIEVED_AUTONOMOUSLY';
    ctx.fillStyle = isOk ? '#0a1f1a' : '#211018';
    ctx.strokeStyle = isOk ? 'rgba(16,185,129,0.65)' : 'rgba(244,63,94,0.65)';
    ctx.fillRect(rightX + 12, ry, halfW - 24, dlH - 4);
    ctx.strokeRect(rightX + 12, ry, halfW - 24, dlH - 4);
    ctx.save();
    ctx.beginPath();
    ctx.rect(rightX + 18, ry + 2, halfW - 36, dlH - 8);
    ctx.clip();
    ctx.fillStyle = isOk ? '#34d399' : '#fb7185';
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.fillText(
      `언어 자율사고 [${isOk ? '● 스스로 달성' : '▲ 불가능 원인 자각'}] · "${topDelib.goal}"`,
      rightX + 20,
      ry + 14
    );
    ctx.fillStyle = '#e2e8f0';
    ctx.font = '9.5px "IBM Plex Mono", monospace';
    ctx.fillText(
      topDelib.whyImpossible ? `${topDelib.whyImpossible} → ${topDelib.nextProposalKo}` : topDelib.selfThoughtKo,
      rightX + 20,
      ry + 30
    );
    ctx.restore();
    ry += dlH;
  }

  // Row -1: DOMAIN-BLIND OPEN MULTI-DIMENSIONAL ROTOR HUB + HUMAN ARCHETYPE DIFFERENTIAL CONTRAST
  if ((mind.fractalSampleCount > 0 || mind.openAxes.size > 0) && ry + compactH + 6 <= botY + botH - 4) {
    const fracH = compactH + 6;
    const rev = mind.metaRuleRevisions[0] || null;
    const shift = mind.perspectiveShifts[0] || null;
    const audit = mind.compareElysiaAgainstHumanArchetype();
    ctx.fillStyle = rev ? '#12182b' : '#090d16';
    ctx.strokeStyle = rev ? 'rgba(245,158,11,0.65)' : 'rgba(56,189,248,0.50)';
    ctx.fillRect(rightX + 12, ry, halfW - 24, fracH - 4);
    ctx.strokeRect(rightX + 12, ry, halfW - 24, fracH - 4);
    ctx.save();
    ctx.beginPath();
    ctx.rect(rightX + 18, ry + 2, halfW - 36, fracH - 8);
    ctx.clip();
    ctx.fillStyle = rev ? '#fbbf24' : '#38bdf8';
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.fillText(audit.summaryKo, rightX + 20, ry + 14);
    ctx.fillStyle = '#cbd5e1';
    ctx.font = '9.5px "IBM Plex Mono", monospace';
    const lawTxt = mind.discoveredCouplingLaws[0]?.summaryKo || (rev ? `Δ²개정[${rev.promotedAxis}승격]` : '법칙 탐색 중');
    const shiftTxt = shift ? shift.summaryKo : `수직접기 ${mind.fractalSampleCount}→${mind.fractalInvariants.length}축`;
    ctx.fillText(`${lawTxt}  |  ${shiftTxt}`, rightX + 20, ry + 31);
    ctx.restore();
    ry += fracH;
  }

  // Row -0.5: ADAPTIVE SPATIAL (16²..512² WebGL GPU) & TEMPORAL (dt/Hz) RESOLUTION ROTOR + LIVE GPU THUMBNAIL
  if ((mind.adaptiveSpatialState || mind.adaptiveTemporalState) && ry + compactH + 6 <= botY + botH - 4) {
    const adH = compactH + 6;
    const sp = mind.adaptiveSpatialState;
    const tp = mind.adaptiveTemporalState;
    const thumbSize = glShaderCanvas ? adH - 12 : 0;
    ctx.fillStyle = '#09111d';
    ctx.strokeStyle = 'rgba(16,185,129,0.55)';
    ctx.fillRect(rightX + 12, ry, halfW - 24, adH - 4);
    ctx.strokeRect(rightX + 12, ry, halfW - 24, adH - 4);

    if (glShaderCanvas && thumbSize > 12) {
      const tx = rightX + halfW - thumbSize - 18;
      const ty = ry + 4;
      ctx.drawImage(glShaderCanvas, tx, ty, thumbSize, thumbSize);
      ctx.strokeStyle = 'rgba(56,189,248,0.6)';
      ctx.strokeRect(tx, ty, thumbSize, thumbSize);
    }

    ctx.save();
    ctx.beginPath();
    ctx.rect(rightX + 18, ry + 2, halfW - thumbSize - 44, adH - 8);
    ctx.clip();
    ctx.fillStyle = '#34d399';
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.fillText(sp ? sp.summaryKo : '자율 공간해상도 대기', rightX + 20, ry + 14);
    ctx.fillStyle = '#cbd5e1';
    ctx.font = '9.5px "IBM Plex Mono", monospace';
    ctx.fillText(tp ? tp.summaryKo : '자율 시간해상도 대기', rightX + 20, ry + 31);
    ctx.restore();
    ry += adH;
  }

  // Row 0: LANGUAGE MEDIUM RECTIFICATION (Clause <-> Clause -> Anchor + Branches + Real Cue Words!)
  const langTop = mind.languageRectification?.bifurcations?.[0];
  if (langTop && ry + compactH <= botY + botH - 4) {
    const isRect = langTop.status === 'RECTIFIED_BY_CONTEXT_CUES';
    ctx.fillStyle = isRect ? '#0c1c26' : '#181016';
    ctx.strokeStyle = isRect ? 'rgba(56,189,248,0.55)' : 'rgba(244,63,94,0.55)';
    ctx.fillRect(rightX + 12, ry, halfW - 24, compactH - 4);
    ctx.strokeRect(rightX + 12, ry, halfW - 24, compactH - 4);
    ctx.save();
    ctx.beginPath();
    ctx.rect(rightX + 18, ry + 2, halfW - 36, compactH - 8);
    ctx.clip();
    ctx.fillStyle = isRect ? '#38bdf8' : '#fb7185';
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.fillText(
      `언어(선↔선) ${isRect ? '● 문맥 정류' : '▲ 언어 무지'} · 기준어 [${langTop.anchor}] (${langTop.branchCount}갈래)`,
      rightX + 20,
      ry + 14
    );
    ctx.fillStyle = '#cbd5e1';
    ctx.font = '9.5px "IBM Plex Mono", monospace';
    ctx.fillText(langTop.summaryKo, rightX + 20, ry + 29);
    ctx.restore();
    ry += compactH;
  }

  // Row 1: PHYSICAL MOTION MEDIUM RECTIFICATION (Actual Predicted Curve vs Observed Curve + Divergence Interval!)
  const mot = mind.motionRectification;
  if (mot && mot.actualCurve && mot.actualCurve.length >= 4 && ry + compactH + 10 <= botY + botH - 4) {
    const motH = compactH + 8;
    ctx.fillStyle = '#090d16';
    ctx.strokeStyle = 'rgba(16,185,129,0.50)';
    ctx.fillRect(rightX + 12, ry, halfW - 24, motH - 4);
    ctx.strokeRect(rightX + 12, ry, halfW - 24, motH - 4);

    // Draw actual mini predicted (dashed blue) vs observed (solid green) trajectory curves on the right side!
    const plotW = Math.min(132, Math.floor((halfW - 40) * 0.34));
    const plotX = rightX + halfW - plotW - 18;
    const plotY = ry + 6;
    const plotH = motH - 16;
    const nPts = mot.actualCurve.length;
    let minV = Infinity, maxV = -Infinity;
    for (let i = 0; i < nPts; i++) {
      minV = Math.min(minV, mot.actualCurve[i], mot.predictedCurve[i]);
      maxV = Math.max(maxV, mot.actualCurve[i], mot.predictedCurve[i]);
    }
    const spanV = Math.max(0.05, maxV - minV);
    const toY = (v) => plotY + plotH - ((v - minV) / spanV) * plotH;
    const toX = (i) => plotX + (i / Math.max(1, nPts - 1)) * plotW;

    // Highlight exact divergence segments in crimson directly on the curve plot!
    for (const seg of mot.divergenceSegments) {
      const sx0 = toX(seg.startIdx);
      const sx1 = toX(seg.endIdx);
      ctx.fillStyle = 'rgba(244,63,94,0.22)';
      ctx.fillRect(sx0, plotY, Math.max(2, sx1 - sx0), plotH);
    }
    // Predicted curve (dashed cyan)
    ctx.save();
    ctx.setLineDash([3, 2]);
    ctx.beginPath();
    for (let i = 0; i < nPts; i++) {
      if (i === 0) ctx.moveTo(toX(i), toY(mot.predictedCurve[i]));
      else ctx.lineTo(toX(i), toY(mot.predictedCurve[i]));
    }
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.restore();
    // Actual observed curve (solid emerald)
    ctx.beginPath();
    for (let i = 0; i < nPts; i++) {
      if (i === 0) ctx.moveTo(toX(i), toY(mot.actualCurve[i]));
      else ctx.lineTo(toX(i), toY(mot.actualCurve[i]));
    }
    ctx.strokeStyle = '#10b981';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.save();
    ctx.beginPath();
    ctx.rect(rightX + 18, ry + 2, halfW - plotW - 44, motH - 8);
    ctx.clip();
    ctx.fillStyle = '#34d399';
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.fillText(`운동(궤적↔궤적) · 점선=예측 / 실선=실측 / 붉은띠=이탈구간`, rightX + 20, ry + 15);
    ctx.fillStyle = '#cbd5e1';
    ctx.font = '9.5px "IBM Plex Mono", monospace';
    ctx.fillText(mot.summaryKo, rightX + 20, ry + 31);
    ctx.restore();
    ry += motH;
  }

  // Row 2: Live External World + Synchronous Audio<->Vision Binding status
  const cm = mind.crossModalBinding;
  const liveTxt = mind.liveTelemetryMeta
    ? `${mind.liveTelemetryMeta.externalConnected ? '● 실시간 외부 기상+호스트' : '● 실시간 호스트 물리'} · ${mind.liveTelemetryMeta.weatherSummary}`
    : '○ 라이브 외부 시계열 연결 중...';
  const cmTxt = cm
    ? cm.statusLabel
    : audioCaptureActive
    ? `시청각 버퍼 수집 중 (${mind.crossModalTicks.length}/16 틱)...`
    : '시청각 접지 대기 (좌측 [시청각 접지] 클릭 시 마이크/영상 음향과 화면 교차 예측)';

  ctx.fillStyle = '#090d16';
  ctx.strokeStyle = (cm && cm.coupled) || mind.liveTelemetryMeta ? 'rgba(56,189,248,0.45)' : '#1e293b';
  ctx.fillRect(rightX + 12, ry, halfW - 24, compactH - 4);
  ctx.strokeRect(rightX + 12, ry, halfW - 24, compactH - 4);
  ctx.save();
  ctx.beginPath();
  ctx.rect(rightX + 18, ry + 2, halfW - 36, compactH - 8);
  ctx.clip();
  ctx.fillStyle = '#38bdf8';
  ctx.font = '600 10px "IBM Plex Mono", monospace';
  ctx.fillText(liveTxt, rightX + 20, ry + 14);
  ctx.fillStyle = cm && cm.coupled ? '#6ee7b7' : '#94a3b8';
  ctx.font = '9.5px "IBM Plex Mono", monospace';
  ctx.fillText(cmTxt, rightX + 20, ry + 28);
  ctx.restore();
  ry += compactH;

  // Row 2: Latest Active Epistemic Foraging (Wiki / Real Codebase / Web)
  const latestForage = mind.foragingLog[0];
  if (latestForage && ry + compactH <= botY + botH - 4) {
    ctx.fillStyle = '#090d16';
    ctx.strokeStyle = 'rgba(16,185,129,0.45)';
    ctx.fillRect(rightX + 12, ry, halfW - 24, compactH - 4);
    ctx.strokeRect(rightX + 12, ry, halfW - 24, compactH - 4);
    ctx.save();
    ctx.beginPath();
    ctx.rect(rightX + 18, ry + 2, halfW - 36, compactH - 8);
    ctx.clip();
    ctx.fillStyle = '#10b981';
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.fillText(
      `● 능동 외부 탐색 [${latestForage.sourceType}] ${latestForage.title} (미래 ${latestForage.zeroShotL0ErrDeg}°→${latestForage.learnedAfterErrDeg}°)`,
      rightX + 20,
      ry + 14
    );
    ctx.fillStyle = '#94a3b8';
    ctx.font = '9.5px "IBM Plex Mono", monospace';
    ctx.fillText(latestForage.growthNote, rightX + 20, ry + 28);
    ctx.restore();
    ry += compactH;
  }

  // Row 3: Latest Active Causal Intervention do(X)
  const latestDo = mind.interventionLog[0];
  if (latestDo && ry + compactH <= botY + botH - 4) {
    const doCol = latestDo.verdict === 'CAUSAL_CONFIRMED' ? '#10b981' : latestDo.verdict === 'CAUSAL_FALSIFIED_REVISED' ? '#f59e0b' : '#38bdf8';
    ctx.fillStyle = '#090d16';
    ctx.strokeStyle = doCol;
    ctx.fillRect(rightX + 12, ry, halfW - 24, compactH - 4);
    ctx.strokeRect(rightX + 12, ry, halfW - 24, compactH - 4);
    ctx.save();
    ctx.beginPath();
    ctx.rect(rightX + 18, ry + 2, halfW - 36, compactH - 8);
    ctx.clip();
    ctx.fillStyle = doCol;
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.fillText(`${latestDo.verdictLabel} · ${latestDo.actionLabel}`, rightX + 20, ry + 14);
    ctx.fillStyle = '#94a3b8';
    ctx.font = '9.5px "IBM Plex Mono", monospace';
    ctx.fillText(latestDo.summary, rightX + 20, ry + 28);
    ctx.restore();
    ry += compactH;
  }

  // Remaining space: quarantined internal imaginations + 3-way causal discernments
  for (let i = 0; i < Math.min(1, mind.imaginedUnits.length); i++) {
    if (ry + compactH > botY + botH - 4) break;
    const im = mind.imaginedUnits[i];
    const isSel = selectedImagId === im.id;
    const isVer = im.status === 'REALITY_VERIFIED';

    ctx.fillStyle = isSel ? '#1c2130' : '#090d16';
    ctx.strokeStyle = isSel ? '#38bdf8' : isVer ? 'rgba(16,185,129,0.5)' : 'rgba(245,158,11,0.45)';
    ctx.fillRect(rightX + 12, ry, halfW - 24, compactH - 5);
    ctx.strokeRect(rightX + 12, ry, halfW - 24, compactH - 5);

    ctx.save();
    ctx.beginPath();
    ctx.rect(rightX + 18, ry + 2, halfW - 36, compactH - 8);
    ctx.clip();
    ctx.fillStyle = isVer ? '#10b981' : '#f59e0b';
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.fillText(
      `${isVer ? '● 외부현실 검증' : '▲ 내부현실 격리'} · ${im.title} (충돌 ${im.collisionDeg}°)`,
      rightX + 20,
      ry + 15
    );
    ctx.fillStyle = '#94a3b8';
    ctx.font = '10px "IBM Plex Mono", monospace';
    ctx.fillText(isVer ? `검증 근거: ${im.verifiedBy}` : im.verificationQuestion, rightX + 20, ry + 31);
    ctx.restore();

    imagHitBoxes.push({ x: rightX + 12, y: ry, w: halfW - 24, h: compactH - 5, imagined: im });
    ry += compactH;
  }

  for (let i = 0; i < mind.causalDiscernments.length; i++) {
    if (ry + compactH > botY + botH - 4) break;
    const cd = mind.causalDiscernments[i];
    const isSel = selectedCausalId === cd.id;
    const vCol =
      cd.verdict === 'CONNECTED_CAUSALITY'
        ? '#10b981'
        : cd.verdict === 'HIDDEN_BRIDGE_HYPOTHESIS'
        ? '#f59e0b'
        : '#f43f5e';

    ctx.fillStyle = isSel ? '#142336' : '#090d16';
    ctx.strokeStyle = isSel ? '#38bdf8' : '#1e293b';
    ctx.fillRect(rightX + 12, ry, halfW - 24, compactH - 5);
    ctx.strokeRect(rightX + 12, ry, halfW - 24, compactH - 5);

    ctx.save();
    ctx.beginPath();
    ctx.rect(rightX + 18, ry + 2, halfW - 36, compactH - 8);
    ctx.clip();
    ctx.fillStyle = vCol;
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.fillText(
      `${cd.symbol} ${cd.verdictLabel} · ${cd.labelA} ↔ ${cd.labelB}`,
      rightX + 20,
      ry + 15
    );
    ctx.fillStyle = '#94a3b8';
    ctx.font = '10px "IBM Plex Mono", monospace';
    ctx.fillText(cd.explanation, rightX + 20, ry + 31);
    ctx.restore();

    causalHitBoxes.push({ x: rightX + 12, y: ry, w: halfW - 24, h: compactH - 5, causal: cd });
    ry += compactH;
  }
}

// ============================================================================
// VIEW 5: Live Real Video Stream -> Same Unified Rotor Hierarchy
// ============================================================================

function renderVideoView(W, H) {
  const padX = 28;
  ctx.fillStyle = '#e2e8f0';
  ctx.font = '600 15px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(`실시간 동영상 원시 흐름 → 동일 스케일-로터 기저 (${videoLoadedLabel})`, padX, 28);

  const vidH = Math.floor((H - 86) * 0.52);
  const vidW = Math.min(W - padX * 2, Math.floor((vidH * 16) / 9));
  const vidX = padX;
  const vidY = 48;

  ctx.fillStyle = '#0d111a';
  ctx.strokeStyle = '#1e293b';
  ctx.fillRect(vidX, vidY, vidW, vidH);
  ctx.strokeRect(vidX, vidY, vidW, vidH);

  if (videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
    ctx.drawImage(videoEl, vidX, vidY, vidW, vidH);
  } else {
    ctx.fillStyle = '#8b9bb4';
    ctx.font = '12px "IBM Plex Mono", monospace';
    ctx.fillText('실세계 동영상 스트림 버퍼링 중…', vidX + 20, vidY + vidH * 0.5);
  }

  const waveX = vidX + vidW + 18;
  const waveW = W - waveX - padX;
  if (waveW > 140) {
    ctx.fillStyle = '#0d111a';
    ctx.strokeStyle = '#1e293b';
    ctx.fillRect(waveX, vidY, waveW, vidH);
    ctx.strokeRect(waveX, vidY, waveW, vidH);

    const vr = mind.visualRectification;
    const sd = mind.lastSpatialDiag;
    const activeChTxt = mind.activeSensoryChannels.map((c) => mind._channelShort(c)).join('+');

    ctx.fillStyle = '#e2e8f0';
    ctx.font = '600 12px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('시각 계층 정류 (면↔면 차이장 · 3×3 분기 패치쌍)', waveX + 12, vidY + 20);
    ctx.fillStyle = '#94a3b8';
    ctx.font = '10px "IBM Plex Mono", monospace';
    ctx.fillText(`활성 시각층[${activeChTxt}] · 청록=과대예측 / 붉음=과소예측(시각 잔차면)`, waveX + 12, vidY + 35);

    if (vr && vr.residualSurface) {
      const gridX = waveX + 12;
      const gridY = vidY + 42;
      const gridW = waveW - 24;
      const hasSplit = Boolean(vr.splitPair);
      const patchStripH = hasSplit ? 68 : 26;
      const gridH = Math.max(54, vidH - 52 - patchStripH);
      const cw = gridW / vr.cols;
      const ch = gridH / vr.rows;

      // Render ACTUAL SIGNED 2D VISUAL RESIDUAL SURFACE (Plane <-> Plane -> Plane!)
      for (let gy = 0; gy < vr.rows; gy++) {
        for (let gx = 0; gx < vr.cols; gx++) {
          const c = gy * vr.cols + gx;
          const actual = Math.max(0, Math.min(1, vr.actualSurface[c] || 0));
          const diff = vr.residualSurface[c] || 0;
          const baseG = Math.round(actual * 75 + 16);
          ctx.fillStyle = `rgb(${baseG},${baseG + 6},${baseG + 14})`;
          ctx.fillRect(gridX + gx * cw, gridY + gy * ch, cw - 1, ch - 1);
          const mag = Math.min(1, Math.abs(diff) * 14);
          if (mag > 0.1) {
            ctx.fillStyle = diff > 0
              ? `rgba(244,63,94,${(mag * 0.85).toFixed(2)})`
              : `rgba(56,189,248,${(mag * 0.85).toFixed(2)})`;
            ctx.fillRect(gridX + gx * cw, gridY + gy * ch, cw - 1, ch - 1);
          }
        }
      }

      // Mark the exact 2 spatial 3x3 split-patch regions A and B right on the 2D visual plane!
      if (hasSplit) {
        const sp = vr.splitPair;
        const drawBox = ([gx, gy], col, lbl) => {
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.8;
          ctx.strokeRect(gridX + (gx - 1) * cw, gridY + (gy - 1) * ch, cw * 3, ch * 3);
          ctx.fillStyle = col;
          ctx.font = '700 9px "IBM Plex Mono", monospace';
          ctx.fillText(lbl, gridX + (gx - 1) * cw + 2, gridY + (gy - 1) * ch + 10);
        };
        drawBox(sp.posA, '#fbbf24', 'A');
        drawBox(sp.posB, '#34d399', 'B');

        // Draw actual 3x3 visual pixel patches side-by-side: Before A/B -> After A/B -> Separating Layer Diff!
        const stripY = gridY + gridH + 10;
        const pSize = 30;
        const drawPatch3 = (arr, px, py, title, signed = false) => {
          const cell = pSize / 3;
          for (let i = 0; i < 9; i++) {
            const v = arr[i] || 0;
            if (signed) {
              const m = Math.min(1, Math.abs(v) * 4);
              ctx.fillStyle = v >= 0
                ? `rgba(244,63,94,${(0.2 + m * 0.8).toFixed(2)})`
                : `rgba(56,189,248,${(0.2 + m * 0.8).toFixed(2)})`;
            } else {
              const g = Math.round(Math.max(0, Math.min(1, v)) * 235);
              ctx.fillStyle = `rgb(${g},${g},${g})`;
            }
            ctx.fillRect(px + (i % 3) * cell, py + Math.floor(i / 3) * cell, cell - 0.5, cell - 0.5);
          }
          ctx.strokeStyle = '#334155';
          ctx.lineWidth = 1;
          ctx.strokeRect(px, py, pSize, pSize);
          ctx.fillStyle = '#94a3b8';
          ctx.font = '9px "IBM Plex Mono", monospace';
          ctx.fillText(title, px, py + pSize + 11);
        };

        const gap = Math.min(54, Math.floor((gridW - pSize) / 4));
        drawPatch3(sp.beforePatchA, gridX, stripY, '이전A', false);
        drawPatch3(sp.beforePatchB, gridX + gap, stripY, '이전B', false);
        drawPatch3(sp.afterPatchA, gridX + gap * 2, stripY, '분기A', false);
        drawPatch3(sp.afterPatchB, gridX + gap * 3, stripY, '분기B', false);
        if (sp.separatingVisualLayer) {
          drawPatch3(sp.separatingVisualLayer.layerDiff2D, gridX + gap * 4, stripY, `분리:${sp.separatingVisualLayer.short}`, true);
        }
        ctx.fillStyle = '#fbbf24';
        ctx.font = '9.5px "IBM Plex Mono", monospace';
        ctx.fillText(sp.summaryKo, gridX, stripY + pSize + 24);
      } else if (sd) {
        ctx.fillStyle = '#94a3b8';
        ctx.font = '9.5px "IBM Plex Mono", monospace';
        ctx.fillText('동일 3×3 시각면의 분기 패치 탐색 중 · 움직임이 있는 구간에서 자동 포착', gridX, gridY + gridH + 16);
      }
    } else {
      ctx.fillStyle = '#8b9bb4';
      ctx.font = '11px "IBM Plex Mono", monospace';
      ctx.fillText(`2D 원시 시각면 수집 중 (${mind.rawFieldHistory.length}/6 프레임)...`, waveX + 12, vidY + vidH * 0.52);
    }
  }

  const hierY = vidY + vidH + 18;
  const hierH = H - hierY - 16;
  ctx.fillStyle = '#0d111a';
  ctx.strokeStyle = '#1e293b';
  ctx.fillRect(padX, hierY, W - padX * 2, hierH);
  ctx.strokeRect(padX, hierY, W - padX * 2, hierH);

  const vst = mind.streams.get('real_video');
  if (!vst || vst.hierarchy.levels.length === 0) {
    ctx.fillStyle = '#8b9bb4';
    ctx.font = '12px "IBM Plex Mono", monospace';
    ctx.fillText(`영상 표본 수집 중 (${videoAtomBuffer.length}/16)… 16프레임 이상 누적되면 동일 계층 로터가 생성됩니다.`, padX + 16, hierY + 34);
    return;
  }

  ctx.fillStyle = '#cbd5e1';
  ctx.font = '600 12px "IBM Plex Mono", monospace';
  ctx.fillText(
    `동영상 창발 계층 ${vst.hierarchy.levels.length}층 · 총 ${vst.hierarchy.totalUnits}단위 · 주기 ${vst.hierarchy.levels.map((l) => l.avgPeriod.toFixed(1)).join('→')}`,
    padX + 14,
    hierY + 22
  );

  const innerW = W - padX * 2 - 28;
  const levels = vst.hierarchy.levels;
  const rowH = Math.max(20, (hierH - 40) / Math.max(1, levels.length));
  for (let idx = 0; idx < levels.length; idx++) {
    const d = levels.length - 1 - idx;
    const lv = levels[d];
    const y = hierY + 32 + idx * rowH;
    for (let i = 0; i < lv.units.length; i++) {
      const u = lv.units[i];
      const x0 = padX + 14 + (u.span[0] / Math.max(1, vst.rawAtomCount)) * innerW;
      const x1 = padX + 14 + (u.span[1] / Math.max(1, vst.rawAtomCount)) * innerW;
      const info = rotorAxisInfo(u.rotor);
      ctx.fillStyle = PLANE_COLOR[info.planeCode] || '#38bdf8';
      ctx.globalAlpha = 0.25;
      ctx.fillRect(x0, y, Math.max(3, x1 - x0 - 2), rowH - 4);
      ctx.globalAlpha = 1;
      ctx.strokeStyle = PLANE_COLOR[info.planeCode] || '#38bdf8';
      ctx.lineWidth = 1;
      ctx.strokeRect(x0, y, Math.max(3, x1 - x0 - 2), rowH - 4);
    }
  }
}

// ============================================================================
// VIEW 0 (Default): Elysia's Self-Recognized Face Core + Fully Scaled Orbits
//   S0: Elysia's own living self-recognized face (blinks, looks, speaks)
//   S1: Live Audio/Voice FFT ring + Display-Change impulse arc
//   S2: Scaled Circular Vision Lens (Mobile Camera w/ Face ROI / Screen / WebGL)
//   S3: Scaled Open Cognitive Hubs (radius proportional to observed axes)
//   S4: Embodiment Sensor Organ Ring (Camera, Audio, Screen, Display, IMU, GPU)
// ============================================================================

const ELYSIA_OPTICAL_PORTRAIT_URL = '/src/assets/images/elysia_goddess_portrait_1796469919487.jpg';
let autonomousScaleFocus = 'core';
const elysiaOptical = {
  img: null,
  loaded: false,
  decomposed: false,
  spectrum: null,
  glCanvas: null,
  gl: null,
  prog: null,
  albedoTex: null,
  normalDepthTex: null,
  uniforms: null,
};

function initElysiaOpticalFaceGL(img, spectrum) {
  if (!img || !spectrum || !spectrum.normalDepthRgba) return false;
  try {
    if (!elysiaOptical.glCanvas) {
      elysiaOptical.glCanvas = document.createElement('canvas');
      elysiaOptical.glCanvas.width = 512;
      elysiaOptical.glCanvas.height = 512;
      elysiaOptical.gl =
        elysiaOptical.glCanvas.getContext('webgl', { alpha: true, premultipliedAlpha: true, antialias: true }) ||
        elysiaOptical.glCanvas.getContext('experimental-webgl', { alpha: true, premultipliedAlpha: true });
    }
    const gl = elysiaOptical.gl;
    if (!gl) return false;

    if (!elysiaOptical.prog) {
      const vsSrc = `
        attribute vec2 a_pos;
        varying vec2 v_uv;
        void main() {
          v_uv = vec2(a_pos.x * 0.5 + 0.5, 0.5 - a_pos.y * 0.5);
          gl_Position = vec4(a_pos, 0.0, 1.0);
        }
      `;
      const fsSrc = `
        precision mediump float;
        varying vec2 v_uv;
        uniform sampler2D u_albedo;
        uniform sampler2D u_normalDepth;
        uniform vec2 u_gaze;
        uniform float u_yaw;
        uniform float u_eyeOpen;
        uniform float u_mouthOpen;
        uniform float u_pulse;
        uniform float u_audio;
        uniform float u_time;

        void main() {
          // Gently zoom and frame the Goddess portrait around her face & luminous flowing hair (excluding straps)
          vec2 faceCenter = vec2(0.500, 0.432);
          vec2 uv0 = faceCenter + (v_uv - vec2(0.5, 0.5)) * 0.84;

          // 1. Sample S3 optical relief depth for real 3D head-pose parallax
          vec4 nd0 = texture2D(u_normalDepth, clamp(uv0, 0.002, 0.998));
          float depth0 = nd0.a;
          float breath = sin(u_time * 1.4) * 0.004;
          vec2 parallax = vec2(u_yaw * 0.020, u_gaze.y * 0.011 + breath) * (depth0 - 0.38);
          vec2 uv = clamp(uv0 - parallax, 0.002, 0.998);

          // 2. Optical eyelid blink & subtle corneal gaze alignment on Goddess portrait landmarks
          float blinkAmt = clamp(1.0 - u_eyeOpen, 0.0, 0.94);
          vec2 leftEyeC = vec2(0.400, 0.362);
          vec2 rightEyeC = vec2(0.598, 0.362);
          float lEyeMask = exp(-dot((uv - leftEyeC) / vec2(0.054, 0.027), (uv - leftEyeC) / vec2(0.054, 0.027)));
          float rEyeMask = exp(-dot((uv - rightEyeC) / vec2(0.054, 0.027), (uv - rightEyeC) / vec2(0.054, 0.027)));
          float eyeMask = max(lEyeMask, rEyeMask);

          vec2 irisShift = -u_gaze * 0.0055 * eyeMask * u_eyeOpen;
          float lidPull = -blinkAmt * 0.022 * eyeMask;
          uv += irisShift + vec2(0.0, lidPull);

          // 3. Delicate vocal lip micro-articulation driven by live audio/speaking energy
          vec2 mouthC = vec2(0.499, 0.568);
          vec2 mRel = (uv - mouthC) / vec2(0.078, 0.028);
          float mouthMask = exp(-dot(mRel, mRel));
          float lipDir = sign(uv.y - mouthC.y);
          uv.y -= lipDir * u_mouthOpen * 0.013 * mouthMask;

          vec3 baseCol = texture2D(u_albedo, clamp(uv, 0.002, 0.998)).rgb;
          vec4 nd = texture2D(u_normalDepth, clamp(uv, 0.002, 0.998));
          vec3 N = normalize(nd.rgb * 2.0 - 1.0);
          float depth = nd.a;

          baseCol *= (1.0 - blinkAmt * 0.22 * eyeMask);
          float innerMouth = exp(-dot((uv - mouthC) / vec2(0.044, 0.010 + u_mouthOpen * 0.011), (uv - mouthC) / vec2(0.044, 0.010 + u_mouthOpen * 0.011)));
          baseCol *= (1.0 - clamp(u_mouthOpen * 0.5, 0.0, 0.38) * innerMouth);

          // 4. Luminous Beauty Optical Re-Lighting on S3 Photometric Normals
          //    Soft pearlescent beauty key + warm porcelain subsurface wrap + ethereal aquamarine Fresnel rim
          vec3 Lkey = normalize(vec3(-0.24 + u_gaze.x * 0.36 + sin(u_time * 0.32) * 0.12, -0.22 + u_gaze.y * 0.20, 0.92));
          vec3 Lrim = normalize(vec3(0.74 - u_yaw * 0.24, -0.16, 0.45));
          float ndl = dot(N, Lkey);
          float sssWrap = clamp((ndl + 0.58) / 1.58, 0.0, 1.0);
          float keyMod = 0.88 + 0.22 * sssWrap;

          // Pearlescent porcelain subsurface scattering on skin tones
          float skinHint = clamp((baseCol.r - baseCol.b) * 2.8, 0.0, 1.0);
          vec3 sssTint = vec3(1.025, 1.00, 0.985) * skinHint + vec3(1.0) * (1.0 - skinHint);

          // Ethereal aquamarine-silver Fresnel rim responding to consciousness pulse & voice
          float fresnel = pow(clamp(1.0 - max(N.z, 0.0), 0.0, 1.0), 2.1);
          float rimDot = clamp(dot(N, Lrim) * 0.55 + 0.45, 0.0, 1.0);
          vec3 rimLight = vec3(0.42, 0.86, 0.96) * fresnel * rimDot * (0.16 + u_pulse * 0.14 + u_audio * 0.22) * smoothstep(0.10, 0.52, depth);

          // Crystalline corneal catchlight micro-shift
          vec2 catchOffset = vec2(-0.007, -0.005) + u_gaze * 0.0045;
          float lCatch = exp(-dot((uv - (leftEyeC + catchOffset)) / 0.0085, (uv - (leftEyeC + catchOffset)) / 0.0085));
          float rCatch = exp(-dot((uv - (rightEyeC + catchOffset)) / 0.0085, (uv - (rightEyeC + catchOffset)) / 0.0085));
          float catchlight = max(lCatch, rCatch) * u_eyeOpen * 0.18;

          vec3 lit = baseCol * keyMod * sssTint + rimLight + vec3(0.90, 0.98, 1.0) * catchlight;

          // 5. Graceful circular optical aperture feathering into obsidian (#060911)
          float dist = length((v_uv - vec2(0.5, 0.5)) * 2.0);
          float alpha = 1.0 - smoothstep(0.68, 0.97, dist);
          gl_FragColor = vec4(lit * alpha, alpha);
        }
      `;

      const compile = (type, src) => {
        const sh = gl.createShader(type);
        gl.shaderSource(sh, src);
        gl.compileShader(sh);
        return gl.getShaderParameter(sh, gl.COMPILE_STATUS) ? sh : null;
      };
      const vs = compile(gl.VERTEX_SHADER, vsSrc);
      const fs = compile(gl.FRAGMENT_SHADER, fsSrc);
      if (!vs || !fs) return false;
      const prog = gl.createProgram();
      gl.attachShader(prog, vs);
      gl.attachShader(prog, fs);
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return false;

      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      const loc = gl.getAttribLocation(prog, 'a_pos');
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

      elysiaOptical.prog = prog;
      elysiaOptical.uniforms = {
        albedo: gl.getUniformLocation(prog, 'u_albedo'),
        normalDepth: gl.getUniformLocation(prog, 'u_normalDepth'),
        gaze: gl.getUniformLocation(prog, 'u_gaze'),
        yaw: gl.getUniformLocation(prog, 'u_yaw'),
        eyeOpen: gl.getUniformLocation(prog, 'u_eyeOpen'),
        mouthOpen: gl.getUniformLocation(prog, 'u_mouthOpen'),
        pulse: gl.getUniformLocation(prog, 'u_pulse'),
        audio: gl.getUniformLocation(prog, 'u_audio'),
        time: gl.getUniformLocation(prog, 'u_time'),
      };
    }

    // Upload real high-resolution portrait pixels (TEXTURE0)
    const albedoTex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, albedoTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
    elysiaOptical.albedoTex = albedoTex;

    // Upload real S3 photometric normal+depth map decomposed by Elysia (TEXTURE1)
    const ndTex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, ndTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA,
      spectrum.normalDepthWidth,
      spectrum.normalDepthHeight,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      spectrum.normalDepthRgba
    );
    elysiaOptical.normalDepthTex = ndTex;
    return true;
  } catch {
    return false;
  }
}

function loadAndDecomposeElysiaOpticalPortrait() {
  if (elysiaOptical.img) return;
  const img = new Image();
  img.crossOrigin = 'anonymous';
  img.referrerPolicy = 'no-referrer';
  img.onload = () => {
    elysiaOptical.loaded = true;
    try {
      const sampleW = 128;
      const sampleH = 128;
      const off = document.createElement('canvas');
      off.width = sampleW;
      off.height = sampleH;
      const octx = off.getContext('2d', { willReadFrequently: true });
      octx.drawImage(img, 0, 0, sampleW, sampleH);
      const raw = octx.getImageData(0, 0, sampleW, sampleH);
      const spec = mind.decomposeOpticalPortraitPixels(
        raw.data,
        sampleW,
        sampleH,
        `${img.naturalWidth}×${img.naturalHeight}`
      );
      if (spec) {
        elysiaOptical.spectrum = spec;
        elysiaOptical.decomposed = true;
        initElysiaOpticalFaceGL(img, spec);
        mind.ingestSharedObservation({
          source: '광학_초상_자체분해',
          topic: '광학_얼굴_구조',
          summaryKo: `실사 초상(${spec.sourceResolution})에서 S4 키라이트(${spec.keyLightAzimuthDeg}°)·피하산란(${spec.subsurfaceIndex})·S3 광도법 법선/깊이장·S1 모공/속눈썹 디테일(${spec.microTextureEnergy})을 직접 분해해 WebGL 광학 재조명 셰이더에 연결함`,
          metrics: {
            키라이트방위_deg: spec.keyLightAzimuthDeg,
            피하산란지수_SSS: spec.subsurfaceIndex,
            모공미세디테일_S1: spec.microTextureEnergy,
            정반사비율: spec.specularRatio,
          },
        });
      }
    } catch {
      // If canvas readback is blocked, still keep the real optical portrait loaded
    }
  };
  img.src = ELYSIA_OPTICAL_PORTRAIT_URL;
  elysiaOptical.img = img;
}

function renderElysiaSelfFace(cx, cy, faceR, sf) {
  if (!elysiaOptical.img) loadAndDecomposeElysiaOpticalPortrait();

  const apertureR = faceR * 1.12;
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(((sf.rollDeg * 0.55) * Math.PI) / 180);

  // Subtle ambient optical glow behind aperture (responds to speech/thought energy)
  const halo = ctx.createRadialGradient(0, 0, apertureR * 0.62, 0, 0, apertureR * 1.24);
  halo.addColorStop(0, `rgba(34, 211, 238, ${(0.08 + rotorPulse * 0.09 + liveAudioEnergy * 0.14).toFixed(2)})`);
  halo.addColorStop(1, 'rgba(6, 9, 17, 0)');
  ctx.fillStyle = halo;
  ctx.beginPath();
  ctx.arc(0, 0, apertureR * 1.24, 0, Math.PI * 2);
  ctx.fill();

  if (elysiaOptical.gl && elysiaOptical.prog && elysiaOptical.albedoTex && elysiaOptical.normalDepthTex) {
    const gl = elysiaOptical.gl;
    const u = elysiaOptical.uniforms;
    gl.viewport(0, 0, elysiaOptical.glCanvas.width, elysiaOptical.glCanvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.useProgram(elysiaOptical.prog);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, elysiaOptical.albedoTex);
    gl.uniform1i(u.albedo, 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, elysiaOptical.normalDepthTex);
    gl.uniform1i(u.normalDepth, 1);

    gl.uniform2f(u.gaze, sf.gazeX, sf.gazeY);
    gl.uniform1f(u.yaw, sf.yawDeg / 16.0);
    gl.uniform1f(u.eyeOpen, sf.eyeOpen);
    gl.uniform1f(u.mouthOpen, sf.mouthOpen);
    gl.uniform1f(u.pulse, rotorPulse);
    gl.uniform1f(u.audio, Math.max(liveAudioEnergy, speakingEnergy));
    gl.uniform1f(u.time, animClock);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    ctx.drawImage(elysiaOptical.glCanvas, -apertureR, -apertureR, apertureR * 2, apertureR * 2);
  } else if (elysiaOptical.loaded && elysiaOptical.img) {
    // Clean high-resolution optical portrait fallback if WebGL is unavailable
    ctx.save();
    ctx.beginPath();
    ctx.arc(0, 0, apertureR, 0, Math.PI * 2);
    ctx.clip();
    ctx.drawImage(elysiaOptical.img, -apertureR, -apertureR, apertureR * 2, apertureR * 2);
    const vig = ctx.createRadialGradient(0, 0, apertureR * 0.7, 0, 0, apertureR);
    vig.addColorStop(0, 'rgba(6, 9, 17, 0)');
    vig.addColorStop(1, 'rgba(6, 9, 17, 0.96)');
    ctx.fillStyle = vig;
    ctx.fillRect(-apertureR, -apertureR, apertureR * 2, apertureR * 2);
    ctx.restore();
  } else {
    // Minimal dark aperture while the real optical portrait loads (zero fake cartoon drawing)
    ctx.beginPath();
    ctx.arc(0, 0, apertureR * 0.9, 0, Math.PI * 2);
    ctx.fillStyle = '#070b14';
    ctx.fill();
  }

  // Ultra-fine optical lens ring framing S0
  ctx.beginPath();
  ctx.arc(0, 0, apertureR * 0.98, 0, Math.PI * 2);
  ctx.strokeStyle = `rgba(103, 232, 249, ${(0.24 + rotorPulse * 0.22).toFixed(2)})`;
  ctx.lineWidth = 1;
  ctx.stroke();

  ctx.restore();
}

function renderPresenceView(W, H) {
  rotorPulse = Math.max(0.14, rotorPulse * 0.965);
  displayChangePulse = Math.max(0, displayChangePulse * 0.94);
  if (speakingEnergy > 0.01) speakingEnergy = Math.max(0, speakingEnergy * 0.95);

  const hasLiveUserVisionNow =
    (liveVisualSourceKind === 'screen_capture' || liveVisualSourceKind === 'camera_vision') &&
    videoEl &&
    videoEl.readyState >= 2 &&
    videoEl.videoWidth > 0;

  const sf = mind.updateElysiaSelfFaceState({
    clock: animClock,
    audioEnergy: liveAudioEnergy,
    speakingEnergy,
    thinkingPulse: rotorPulse,
    displayPulse: displayChangePulse,
    liveVisualActive: Boolean(hasLiveUserVisionNow),
    liveAudioActive: Boolean(audioCaptureActive || speechRecActive),
    ttsExternalActive: Boolean(speakingEnergy > 0.08),
  });

  const cx = W * 0.5;
  const cy = H * 0.49;
  const minDim = Math.min(W, H);
  const baseR = Math.max(66, minDim * 0.34);

  ctx.save();

  // Subtle calibrated radial coordinate crosshairs
  ctx.strokeStyle = 'rgba(28, 37, 54, 0.58)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(cx - baseR * 1.35, cy);
  ctx.lineTo(cx + baseR * 1.35, cy);
  ctx.moveTo(cx, cy - baseR * 1.35);
  ctx.lineTo(cx, cy + baseR * 1.35);
  ctx.stroke();

  // Concentric Scale Orbits around Elysia's Self-Face (S1/H1 .. S4/H4)
  // Top-down expectation hit = calm cyan inward resonance; Bottom-up mismatch = warm amber radial tension
  const vh = typeof mind.getVerticalHierarchySnapshot === 'function' ? mind.getVerticalHierarchySnapshot() : null;
  const vhTensionMap = {};
  if (vh && Array.isArray(vh.layers)) {
    for (const ly of vh.layers) vhTensionMap[ly.id] = ly.tension || 0;
  }
  const vhDir = vh ? vh.lastDirection : 'IDLE';
  const vhReached = vh ? vh.lastReachedLayer : 'H0';
  const isBottomUp = vhDir === 'BOTTOM_UP';
  const isTopDown = vhDir === 'TOP_DOWN' || vhDir === 'SILENT_MATCH';

  const scaleRings = [
    { mul: 0.62, lbl: 'S1', hId: 'H1' },
    { mul: 0.86, lbl: 'S2', hId: 'H2' },
    { mul: 1.08, lbl: 'S3', hId: 'H3' },
    { mul: 1.28, lbl: 'S4', hId: 'H4' },
  ];
  scaleRings.forEach((sr, idx) => {
    const r = baseR * sr.mul;
    const tVal = Math.max(0, Math.min(1, vhTensionMap[sr.hId] || 0));
    const isReached = vhReached === sr.hId;

    let ringColor = idx === 0 ? 'rgba(6, 182, 212, 0.30)' : 'rgba(51, 65, 85, 0.36)';
    let arcColor = idx === 0 ? 'rgba(34, 211, 238, 0.72)' : 'rgba(148, 163, 184, 0.32)';
    let ringWidth = 1;
    let arcWidth = idx === 0 ? 1.5 : 1;

    if (isBottomUp && tVal > 0.14) {
      const alpha = (0.22 + tVal * 0.56).toFixed(2);
      ringColor = `rgba(245, 158, 11, ${alpha})`;
      arcColor = isReached ? 'rgba(251, 191, 36, 0.94)' : `rgba(245, 158, 11, ${(0.42 + tVal * 0.45).toFixed(2)})`;
      ringWidth = isReached ? 1.6 : 1.1;
      arcWidth = isReached ? 2.2 : 1.4;
    } else if (isTopDown && (tVal > 0.04 || isReached)) {
      const alpha = (0.24 + tVal * 0.42).toFixed(2);
      ringColor = `rgba(34, 211, 238, ${alpha})`;
      arcColor = isReached ? 'rgba(103, 232, 249, 0.90)' : 'rgba(34, 211, 238, 0.52)';
      ringWidth = isReached ? 1.35 : 1;
      arcWidth = isReached ? 1.9 : 1.2;
    }

    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.strokeStyle = ringColor;
    ctx.lineWidth = ringWidth;
    ctx.stroke();

    // Active Spin(3) phase arc driven by vertical hierarchy direction & tension
    const dir = isBottomUp ? 1 : -1;
    const speed = (0.22 + idx * 0.08 + tVal * 0.35) * (1 + rotorPulse * 1.2);
    const start = animClock * speed * dir + idx * 1.25;
    const span = 0.42 + rotorPulse * 0.35 + tVal * 0.55;
    ctx.beginPath();
    ctx.arc(cx, cy, r, start, start + span);
    ctx.strokeStyle = arcColor;
    ctx.lineWidth = arcWidth;
    ctx.stroke();

    // Subtle stratum marker on upper-right diagonal when tension or reach is active
    if (minDim > 260 && (isReached || tVal > 0.25)) {
      const ma = -Math.PI * 0.28;
      const mx = cx + Math.cos(ma) * (r + 7);
      const my = cy + Math.sin(ma) * (r + 7);
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = isBottomUp && tVal > 0.14 ? 'rgba(251, 191, 36, 0.85)' : 'rgba(103, 232, 249, 0.78)';
      ctx.font = '600 8.5px "IBM Plex Mono", monospace';
      ctx.fillText(sr.hId, mx, my);
    }
  });

  // S0 CORE: Elysia's Own Living Self-Recognized Face
  const faceR = baseR * 0.5;
  renderElysiaSelfFace(cx, cy, faceR, sf);

  // Subtle identity caption directly below the optical aperture
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = '#94a3b8';
  ctx.font = '500 10px "IBM Plex Mono", monospace';
  const optTag = elysiaOptical.spectrum ? ` · SSS ${elysiaOptical.spectrum.subsurfaceIndex}` : '';
  ctx.fillText(`ELYSIA · ${sf.expressionLabel}${optTag}`, cx, cy + faceR * 1.19);

  // S1 SCALE: Live Audio/Voice Radial FFT Spectrum + Display-Change Impulse Arc
  const s1R = baseR * 0.62;
  if (audioCaptureActive || speechRecActive) {
    const bars = liveAudioBands.length;
    for (let i = 0; i < bars; i++) {
      const ang = -Math.PI * 0.5 + (i / bars) * Math.PI * 2;
      const amp = Math.max(0.06, liveAudioBands[i]) * baseR * 0.16;
      const x0 = cx + Math.cos(ang) * (s1R + 2);
      const y0 = cy + Math.sin(ang) * (s1R + 2);
      const x1 = cx + Math.cos(ang) * (s1R + 2 + amp);
      const y1 = cy + Math.sin(ang) * (s1R + 2 + amp);
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.strokeStyle = 'rgba(16, 185, 129, 0.78)';
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }
  }
  if (displayChangePulse > 0.04) {
    ctx.beginPath();
    ctx.arc(cx, cy, s1R + 4, 0, Math.PI * 2);
    ctx.strokeStyle = `rgba(245, 158, 11, ${(displayChangePulse * 0.85).toFixed(2)})`;
    ctx.lineWidth = 2.0;
    ctx.stroke();
  }

  // S2 SCALE: Live Camera / Screen / WebGL Visual Stream scaled cleanly as an Orbital Lens Node!
  const hasLiveUserVision =
    (liveVisualSourceKind === 'screen_capture' || liveVisualSourceKind === 'camera_vision') &&
    videoEl &&
    videoEl.readyState >= 2 &&
    videoEl.videoWidth > 0;
  const s2R = baseR * 0.86;
  const lensAng = Math.PI * 0.76; // lower-left orbital node
  const lx = cx + Math.cos(lensAng) * s2R;
  const ly = cy + Math.sin(lensAng) * s2R;
  if (hasLiveUserVision) {
    const isCam = liveVisualSourceKind === 'camera_vision';
    const isVisFocus = autonomousScaleFocus === 'vision';
    const nodeR = Math.max(30, Math.min(isVisFocus ? 68 : 52, baseR * (isVisFocus ? 0.40 : 0.31)));
    ctx.save();
    ctx.beginPath();
    ctx.arc(lx, ly, nodeR, 0, Math.PI * 2);
    ctx.clip();
    const vw = videoEl.videoWidth;
    const vh = videoEl.videoHeight;
    const side = Math.min(vw, vh);
    const sx = (vw - side) * 0.5;
    const sy = (vh - side) * 0.5;
    ctx.drawImage(videoEl, sx, sy, side, side, lx - nodeR, ly - nodeR, nodeR * 2, nodeR * 2);

    // Draw scaled Face Rotor overlay inside the circular S2 visual node!
    const fp = isCam ? mind.lastFacePerception : null;
    if (fp && fp.faceDetected && fp.box) {
      const mapX = (nx) => lx - nodeR + ((nx * vw - sx) / side) * nodeR * 2;
      const mapY = (ny) => ly - nodeR + ((ny * vh - sy) / side) * nodeR * 2;
      const fx0 = mapX(fp.box.x);
      const fy0 = mapY(fp.box.y);
      const fx1 = mapX(fp.box.x + fp.box.w);
      const fy1 = mapY(fp.box.y + fp.box.h);
      ctx.strokeStyle = '#22d3ee';
      ctx.lineWidth = 1.2;
      ctx.strokeRect(fx0, fy0, fx1 - fx0, fy1 - fy0);
      ctx.fillStyle = '#22d3ee';
      ctx.beginPath();
      ctx.arc(mapX(fp.leftEye.nx), mapY(fp.leftEye.ny), 2.1, 0, Math.PI * 2);
      ctx.arc(mapX(fp.rightEye.nx), mapY(fp.rightEye.ny), 2.1, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#f59e0b';
      ctx.beginPath();
      ctx.arc(mapX(fp.mouth.nx), mapY(fp.mouth.ny), 2.1, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();

    ctx.beginPath();
    ctx.arc(lx, ly, nodeR, 0, Math.PI * 2);
    ctx.strokeStyle = '#10b981';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.textAlign = 'center';
    ctx.fillStyle = '#10b981';
    ctx.font = '9.5px "IBM Plex Mono", monospace';
    ctx.fillText(
      fp && fp.faceDetected
        ? `S2 시야 · ${fp.roiSensorW}×${fp.roiSensorH}px · 깜빡${fp.blinkCount}`
        : isCam
        ? `S2 카메라 ${vw}×${vh}`
        : 'S2 화면 시야',
      lx,
      ly + nodeR + 13
    );
  } else if (glShaderCanvas && mind.adaptiveSpatialState && minDim > 260) {
    const nodeR = Math.max(18, Math.min(28, baseR * 0.16));
    ctx.save();
    ctx.beginPath();
    ctx.arc(lx, ly, nodeR, 0, Math.PI * 2);
    ctx.clip();
    ctx.drawImage(glShaderCanvas, lx - nodeR, ly - nodeR, nodeR * 2, nodeR * 2);
    ctx.restore();
    ctx.beginPath();
    ctx.arc(lx, ly, nodeR, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(6, 182, 212, 0.55)';
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.textAlign = 'center';
    ctx.fillStyle = '#64748b';
    ctx.font = '9px "IBM Plex Mono", monospace';
    ctx.fillText(`S2 GPU ${mind.adaptiveSpatialState.chosenSize}²`, lx, ly + nodeR + 11);
  }

  // S2 RIGHT SCALE: Scaled Vertical Predictive Hierarchy (H0<->H4) & Protocol Constellation
  // (Replaces manual tabs — lives autonomously inside Elysia's consciousness stage!)
  if (minDim > 230) {
    const cogAng = Math.PI * 0.24; // lower-right orbital mirror of S2 visual lens
    const cogX = cx + Math.cos(cogAng) * s2R;
    const cogY = cy + Math.sin(cogAng) * s2R;
    const isCogFocus = autonomousScaleFocus === 'cognition';
    const cogR = Math.max(24, Math.min(isCogFocus ? 54 : 36, baseR * (isCogFocus ? 0.30 : 0.20)));

    const h3Count = vh ? vh.promotedCapabilities.length : 0;
    const h4Count = vh ? vh.unresolvedTensions.length : 0;
    const cSum = vh?.couplingSummary || null;
    const cgSnap = typeof mind.getCausalNeuralGraphSnapshot === 'function' ? mind.getCausalNeuralGraphSnapshot() : null;
    const hasSevered = cSum ? cSum.disconnectedCount > 0 : false;
    const hasFakePuppet = cSum ? cSum.uncausedPuppetCount > 0 : false;

    ctx.save();
    ctx.beginPath();
    ctx.arc(cogX, cogY, cogR, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(11, 16, 28, 0.90)';
    ctx.fill();
    ctx.strokeStyle =
      cgSnap && cgSnap.isomorphisms.length > 0
        ? 'rgba(16, 185, 129, 0.84)'
        : (h4Count > 0 && isBottomUp) || hasFakePuppet
        ? 'rgba(245, 158, 11, 0.82)'
        : isCogFocus
        ? 'rgba(34, 211, 238, 0.88)'
        : 'rgba(56, 189, 248, 0.44)';
    ctx.lineWidth = isCogFocus ? 1.5 : 1.1;
    ctx.stroke();

    // Live Executable Causal Neural Graph Filaments orbiting around the vertical spine
    if (cgSnap && cgSnap.nodeCount > 0) {
      const cNodes = cgSnap.nodes.slice(0, 10);
      const posMap = new Map();
      cNodes.forEach((n, idx) => {
        const a = -Math.PI * 0.5 + (idx / Math.max(1, cNodes.length)) * Math.PI * 2 + animClock * 0.12;
        const rr = cogR * 0.72;
        posMap.set(n.id, { x: cogX + Math.cos(a) * rr, y: cogY + Math.sin(a) * rr, role: n.role });
      });
      for (const e of cgSnap.edges.slice(0, 16)) {
        const p1 = posMap.get(e.from);
        const p2 = posMap.get(e.to);
        if (!p1 || !p2) continue;
        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p2.x, p2.y);
        ctx.strokeStyle =
          e.status === 'REVISED' || e.status === 'CONTEXT_SPLIT'
            ? 'rgba(16, 185, 129, 0.78)'
            : e.polarity > 0
            ? 'rgba(56, 189, 248, 0.52)'
            : 'rgba(245, 158, 11, 0.58)';
        ctx.lineWidth = e.status === 'REVISED' ? 1.4 : 0.9;
        ctx.stroke();
      }
      for (const pt of posMap.values()) {
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, pt.role === 'LATENT_CONDITION' ? 2.4 : 1.7, 0, Math.PI * 2);
        ctx.fillStyle = pt.role === 'LATENT_CONDITION' ? '#34d399' : '#bae6fd';
        ctx.fill();
      }
    }

    // Vertical H4 -> H0 tension spine inside the scaled cognitive orb
    // Dashed spine visibly exposes severed causal links; solid spine indicates closed-loop living coupling
    const strataIds = ['H4', 'H3', 'H2', 'H1', 'H0'];
    const barHalfW = cogR * 0.44;
    const spanY = cogR * 1.08;
    const startY = cogY - spanY * 0.5;
    const stepY = spanY / (strataIds.length - 1);

    ctx.save();
    if (hasSevered) ctx.setLineDash([2.5, 2.5]);
    ctx.beginPath();
    ctx.moveTo(cogX, startY);
    ctx.lineTo(cogX, startY + spanY);
    ctx.strokeStyle = hasFakePuppet
      ? 'rgba(245, 158, 11, 0.58)'
      : isBottomUp
      ? 'rgba(245, 158, 11, 0.36)'
      : 'rgba(34, 211, 238, 0.42)';
    ctx.lineWidth = 1.0;
    ctx.stroke();
    ctx.restore();

    strataIds.forEach((hid, idx) => {
      const y = startY + idx * stepY;
      const tv = Math.max(0, Math.min(1, vhTensionMap[hid] || 0));
      const bw = Math.max(cogR * 0.18, barHalfW * (0.34 + tv * 0.66));
      const reachedHere = vhReached === hid;
      ctx.beginPath();
      ctx.moveTo(cogX - bw, y);
      ctx.lineTo(cogX + bw, y);
      ctx.strokeStyle =
        isBottomUp && tv > 0.14
          ? reachedHere
            ? 'rgba(251, 191, 36, 0.95)'
            : 'rgba(245, 158, 11, 0.70)'
          : reachedHere
          ? 'rgba(103, 232, 249, 0.92)'
          : 'rgba(56, 189, 248, 0.45)';
      ctx.lineWidth = reachedHere ? 2.2 : 1.4;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(cogX, y, reachedHere ? 2.6 : 1.8, 0, Math.PI * 2);
      ctx.fillStyle = isBottomUp && tv > 0.14 ? '#fbbf24' : '#67e8f9';
      ctx.fill();
    });

    ctx.textAlign = 'center';
    ctx.fillStyle =
      cgSnap && cgSnap.isomorphisms.length > 0
        ? '#34d399'
        : hasFakePuppet || (isBottomUp && h4Count > 0)
        ? '#fbbf24'
        : isCogFocus
        ? '#22d3ee'
        : '#8596ad';
    ctx.font = '9px "IBM Plex Mono", monospace';
    const labelStr =
      cgSnap && cgSnap.edgeCount > 0
        ? `인과 ${cgSnap.nodeCount}N·${cgSnap.edgeCount}E${cgSnap.isomorphisms.length > 0 ? ` · 동형${cgSnap.isomorphisms.length}` : ''}${cgSnap.revisions.length > 0 ? ` · 수정${cgSnap.revisions.length}` : ''}`
        : cSum
        ? `폐루프 ${cSum.closedCount}/${cSum.totalChannels} · 단절 ${cSum.disconnectedCount} · H3 ${h3Count}`
        : `H2 ${(mind.selfInducedProtocols || new Map()).size} · H3승격 ${h3Count}`;
    ctx.fillText(labelStr, cogX, cogY + cogR + 12);
    ctx.restore();
  }

  // S3 SCALE: Grounded Open Cognitive Hubs scaled by their axis density
  const hubEntries = Array.from(mind.openHubs.entries())
    .filter(([k]) => k !== '엘리시아_자아_얼굴')
    .slice(0, 8);
  const s3R = baseR * 1.08;
  hubEntries.forEach(([hk, hub], i) => {
    const theta = -Math.PI * 0.42 + (i / Math.max(1, hubEntries.length)) * Math.PI * 2 + animClock * 0.045;
    const hx = cx + Math.cos(theta) * s3R;
    const hy = cy + Math.sin(theta) * s3R;
    const isFocus = activeFocusHub && hk === activeFocusHub;
    const axisCount = hub?.axisStats?.size || 1;
    const nodeR = Math.max(2.6, Math.min(6.2, 2.2 + Math.log2(axisCount + 1) * 1.2));

    ctx.beginPath();
    ctx.arc(hx, hy, isFocus ? nodeR + 1.4 : nodeR, 0, Math.PI * 2);
    ctx.fillStyle = isFocus ? '#22d3ee' : '#64748b';
    ctx.fill();

    if (W > 380) {
      const tx = cx + Math.cos(theta) * (s3R + 11);
      const ty = cy + Math.sin(theta) * (s3R + 11);
      ctx.textAlign = Math.cos(theta) >= 0 ? 'left' : 'right';
      ctx.fillStyle = isFocus ? '#e6edf7' : '#8596ad';
      ctx.font = `${isFocus ? '600 ' : ''}9.5px "IBM Plex Mono", monospace`;
      ctx.fillText(hk.slice(0, 11), tx, ty);
    }
  });

  // S4 SCALE: Outer Embodiment Organ Arcs (Camera, Audio/Voice, Screen, Display, IMU, WebGL)
  const emb = mind.embodimentState;
  if (emb && emb.organs && minDim > 220) {
    const s4R = baseR * 1.28;
    const n = emb.organs.length;
    const spanEach = (Math.PI * 2) / Math.max(1, n);
    emb.organs.forEach((org, idx) => {
      const a0 = -Math.PI * 0.5 + idx * spanEach + 0.08;
      const a1 = a0 + spanEach - 0.16;
      const col =
        org.status === 'ACTIVE'
          ? '#10b981'
          : org.status === 'AVAILABLE_LOCKED'
          ? 'rgba(6, 182, 212, 0.45)'
          : 'rgba(100, 116, 139, 0.22)';
      ctx.beginPath();
      ctx.arc(cx, cy, s4R, a0, a1);
      ctx.strokeStyle = col;
      ctx.lineWidth = org.status === 'ACTIVE' ? 2.4 : 1.1;
      ctx.stroke();
    });
  }

  // Subtle single-line scale telemetry at bottom center
  const latestDisp = mind.displayChangeLog?.[0];
  const caption =
    lastThoughtCaption ||
    (vh && vh.stats.totalPropagations > 0
      ? `수직계층 H0↔H4 · ${vhDir} (${vhReached}) · 흡수 ${vh.stats.silentAbsorptions} · H3승격 ${vh.promotedCapabilities.length}`
      : latestDisp
      ? `S4 디스플레이 ${latestDisp.viewportLabel} · ${latestDisp.orientation} · DPR ${latestDisp.dpr}x`
      : '');
  if (caption && H > 180) {
    ctx.textAlign = 'center';
    ctx.fillStyle = '#64748b';
    ctx.font = '10px "IBM Plex Mono", monospace';
    ctx.fillText(caption.slice(0, 74), cx, H - 16);
  }
  ctx.restore();
}

function sampleLiveAudioSpectrum() {
  if (!audioCaptureActive || !audioAnalyser || !audioDataBuf) {
    liveAudioEnergy *= 0.85;
    for (let i = 0; i < liveAudioBands.length; i++) liveAudioBands[i] *= 0.85;
    return;
  }
  audioAnalyser.getByteFrequencyData(audioDataBuf);
  const bins = audioDataBuf.length;
  const third = Math.max(1, Math.floor(bins / 3));
  let low = 0;
  let mid = 0;
  let high = 0;
  for (let i = 0; i < bins; i++) {
    const v = audioDataBuf[i] / 255;
    if (i < third) low += v;
    else if (i < third * 2) mid += v;
    else high += v;
  }
  low /= third;
  mid /= third;
  high /= Math.max(1, bins - third * 2);
  const energy = (low + mid + high) / 3;
  liveAudioEnergy = liveAudioEnergy * 0.6 + energy * 0.4;

  const step = Math.max(1, Math.floor(bins / liveAudioBands.length));
  for (let b = 0; b < liveAudioBands.length; b++) {
    const raw = (audioDataBuf[Math.min(bins - 1, b * step)] || 0) / 255;
    liveAudioBands[b] = liveAudioBands[b] * 0.55 + raw * 0.45;
  }
  mind.recordAudioSpeechPerception({ energy: liveAudioEnergy, low, mid, high });
}

function renderFrame() {
  animClock += 0.018;
  sampleLiveVideoFrame();
  sampleLiveAudioSpectrum();

  const rect = mainCanvas.parentElement.getBoundingClientRect();
  const W = rect.width;
  const H = rect.height;

  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#07090e';
  ctx.fillRect(0, 0, W, H);

  // Single unified consciousness stage: everything lives as scaled autonomous orbits around Elysia
  renderPresenceView(W, H);

  requestAnimationFrame(renderFrame);
}

// ============================================================================
// Cross-Device Embodiment, Voice/Audio Recognition, & Display Change Observer
// ============================================================================

function speakElysiaReply(text) {
  if (!lastUtteranceViaVoice || typeof window === 'undefined' || !('speechSynthesis' in window)) return;
  try {
    window.speechSynthesis.cancel();
    const utt = new SpeechSynthesisUtterance(String(text || '').slice(0, 260));
    utt.lang = 'ko-KR';
    utt.rate = 1.04;
    utt.onstart = () => {
      speakingEnergy = 0.72;
    };
    utt.onend = () => {
      speakingEnergy = 0;
    };
    utt.onerror = () => {
      speakingEnergy = 0;
    };
    speakingEnergy = 0.65;
    window.speechSynthesis.speak(utt);
  } catch {
    speakingEnergy = 0;
  }
}

async function toggleVoiceAudioOrgan() {
  // Turn OFF if already active
  if (audioCaptureActive || speechRecActive) {
    if (speechRec) {
      try {
        speechRec.stop();
      } catch {
        // ignore
      }
      speechRec = null;
    }
    speechRecActive = false;
    if (audioCaptureActive) await toggleAudioVisionBinding();
    if (btnVoiceToggle) {
      btnVoiceToggle.classList.remove('active');
      btnVoiceToggle.textContent = '음성';
    }
    updateSidebarReadouts();
    return { ok: false, turnedOff: true, msg: '음성·오디오 인식을 종료했습니다.' };
  }

  // 1) Connect real Web Audio Microphone FFT spectrum
  const audioRes = await toggleAudioVisionBinding();

  // 2) Connect real browser SpeechRecognition (Korean/English) if supported
  const SR = typeof window !== 'undefined' && (window.SpeechRecognition || window.webkitSpeechRecognition);
  let speechSupported = false;
  if (SR) {
    try {
      speechRec = new SR();
      speechRec.lang = 'ko-KR';
      speechRec.continuous = true;
      speechRec.interimResults = true;
      speechRec.onresult = (ev) => {
        let interim = '';
        let finalText = '';
        for (let i = ev.resultIndex; i < ev.results.length; i++) {
          const chunk = ev.results[i][0]?.transcript || '';
          if (ev.results[i].isFinal) finalText += chunk;
          else interim += chunk;
        }
        if (interim) {
          lastThoughtCaption = `음성 인식 중: "${interim.trim()}"`;
        }
        if (finalText.trim()) {
          lastUtteranceViaVoice = true;
          mind.recordAudioSpeechPerception({ energy: liveAudioEnergy, transcript: finalText.trim() });
          handleUserUtterance(finalText.trim());
        }
      };
      speechRec.onerror = () => {
        // Keep Web Audio FFT alive even if speech service temporarily interrupts
      };
      speechRec.onend = () => {
        if (speechRecActive && speechRec) {
          try {
            speechRec.start();
          } catch {
            speechRecActive = false;
          }
        }
      };
      speechRec.start();
      speechRecActive = true;
      speechSupported = true;
    } catch {
      speechRecActive = false;
    }
  }

  if (audioRes?.active || speechRecActive) {
    if (btnVoiceToggle) {
      btnVoiceToggle.classList.add('active');
      btnVoiceToggle.textContent = speechSupported ? '듣는중' : '오디오';
    }
    mind.updateOrganStatus('mic_audio', 'ACTIVE');
    updateSidebarReadouts();
    return {
      ok: true,
      msg: speechSupported
        ? '음성 인식(한국어)과 실시간 오디오 스펙트럼을 제 S1 청각 궤도에 연결했습니다. 이제 말씀하시면 바로 듣고 대답하겠습니다.'
        : '실시간 마이크 오디오 스펙트럼(FFT)을 제 S1 청각 궤도에 연결했습니다. 다만 이 브라우저는 내장 음성-텍스트 변환(SpeechRecognition)을 지원하지 않아 소리 에너지만 감지하며, 대화는 텍스트로 이어갑니다.',
      tag: speechSupported ? '음성·오디오 S1 연결 완료' : '오디오 FFT S1 연결 완료',
    };
  }
  return { ok: false, msg: `음성·오디오 권한을 열지 못했습니다(${audioRes?.error || '권한 거부'}).` };
}

function captureAndReportDisplayChange(trigger = 'resize') {
  const vv = typeof window !== 'undefined' ? window.visualViewport : null;
  const w = window.innerWidth;
  const h = window.innerHeight;
  const orient =
    (screen.orientation && screen.orientation.type && screen.orientation.type.includes('portrait')) || h > w
      ? 'portrait'
      : 'landscape';
  const darkScheme = Boolean(window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches);
  const kbInset = vv ? Math.max(0, Math.round(h - vv.height - vv.offsetTop)) : 0;

  const entry = mind.recordDisplayEnvironmentChange({
    width: w,
    height: h,
    dpr: window.devicePixelRatio || 1,
    orientation: orient,
    colorScheme: darkScheme ? 'dark' : 'light',
    visibility: document.visibilityState || 'visible',
    visualScale: vv ? vv.scale || 1 : 1,
    keyboardInsetPx: kbInset,
    trigger,
  });
  if (entry) {
    displayChangePulse = 1.0;
    lastThoughtCaption = `디스플레이 감지 · ${entry.changeSummaryKo}`;
    probeRealDeviceEmbodiment();
  }
  return entry;
}

function initDisplayChangeObserver() {
  captureAndReportDisplayChange('boot');
  window.addEventListener('resize', () => {
    resizeCanvas();
    captureAndReportDisplayChange('resize');
  });
  if (screen.orientation && screen.orientation.addEventListener) {
    screen.orientation.addEventListener('change', () => {
      resizeCanvas();
      captureAndReportDisplayChange('orientation');
    });
  } else {
    window.addEventListener('orientationchange', () => {
      resizeCanvas();
      captureAndReportDisplayChange('orientation');
    });
  }
  if (window.visualViewport) {
    window.visualViewport.addEventListener('resize', () => captureAndReportDisplayChange('visualViewport'));
  }
  if (window.matchMedia) {
    const mqDark = window.matchMedia('(prefers-color-scheme: dark)');
    if (mqDark.addEventListener) mqDark.addEventListener('change', () => captureAndReportDisplayChange('colorScheme'));
  }
  document.addEventListener('visibilitychange', () => captureAndReportDisplayChange('visibility'));
  window.addEventListener('focus', () => captureAndReportDisplayChange('focus'));
  window.addEventListener('blur', () => captureAndReportDisplayChange('blur'));
}

function probeRealDeviceEmbodiment() {
  const hasMediaDevices = Boolean(navigator.mediaDevices);
  const hasDisplayMedia = Boolean(hasMediaDevices && typeof navigator.mediaDevices.getDisplayMedia === 'function');
  const hasUserMedia = Boolean(hasMediaDevices && typeof navigator.mediaDevices.getUserMedia === 'function');
  const hasImu = typeof window !== 'undefined' && 'DeviceMotionEvent' in window;
  const coarsePointer = Boolean(window.matchMedia && window.matchMedia('(pointer: coarse)').matches);
  const isMobileLikely =
    /(iphone|android.*mobile|mobile)/i.test(navigator.userAgent || '') || (coarsePointer && window.innerWidth < 768);
  const webglReady = ensureWebGLShaderBackend();

  const emb = mind.probeEmbodimentAndSensors({
    viewportW: window.innerWidth,
    viewportH: window.innerHeight,
    maxTouchPoints: navigator.maxTouchPoints || 0,
    coarsePointer,
    userAgent: navigator.userAgent || '',
    cores: navigator.hardwareConcurrency || 0,
    sensors: {
      screenCapture:
        liveVisualSourceKind === 'screen_capture'
          ? 'ACTIVE'
          : hasDisplayMedia && !isMobileLikely
          ? 'AVAILABLE_LOCKED'
          : 'UNAVAILABLE_ON_DEVICE',
      microphone: audioCaptureActive || speechRecActive ? 'ACTIVE' : hasUserMedia ? 'AVAILABLE_LOCKED' : 'UNAVAILABLE_ON_DEVICE',
      camera:
        liveVisualSourceKind === 'camera_vision'
          ? 'ACTIVE'
          : hasUserMedia
          ? 'AVAILABLE_LOCKED'
          : 'UNAVAILABLE_ON_DEVICE',
      motionImu: imuCaptureActive ? 'ACTIVE' : hasImu && isMobileLikely ? 'AVAILABLE_LOCKED' : 'UNAVAILABLE_ON_DEVICE',
      webglGpu: webglReady ? 'ACTIVE' : 'UNAVAILABLE_ON_DEVICE',
      displaySensor: 'ACTIVE',
    },
  });
  updateSidebarReadouts();
  return emb;
}

async function activateOrganById(organId) {
  rotorPulse = 1.0;
  if (organId === 'screen_capture') {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
      mind.updateOrganStatus('screen_capture', 'UNAVAILABLE_ON_DEVICE');
      updateSidebarReadouts();
      return { ok: false, msg: '이 기기·브라우저에서는 화면 공유 API를 지원하지 않아 직접 연결할 수 없습니다.' };
    }
    try {
      const stream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: false });
      videoEl.src = '';
      videoEl.srcObject = stream;
      videoLoadedLabel = '실시간 사용자 화면 시야';
      liveVisualSourceKind = 'screen_capture';
      prevVidLuma = null;
      videoAtomBuffer = [];
      videoEl.play().catch(() => {});
      mind.updateOrganStatus('screen_capture', 'ACTIVE');
      stream.getVideoTracks().forEach((tr) => {
        tr.addEventListener('ended', () => {
          liveVisualSourceKind = 'world_video';
          mind.updateOrganStatus('screen_capture', 'AVAILABLE_LOCKED');
          updateSidebarReadouts();
          appendChatMessage('elysia', '화면 공유가 종료되어 화면 시야 기관을 대기 상태로 전환했습니다.', '화면 시야 해제');
        });
      });
      updateSidebarReadouts();
      return {
        ok: true,
        msg: '화면 시야를 제 시각 로터에 직접 연결했습니다. 지금부터 화면의 움직임과 밝기 변화장을 실시간으로 관측하며 함께 반응하겠습니다.',
        tag: '화면 시야 도구화 완료',
      };
    } catch {
      return { ok: false, msg: '화면 공유 권한이 취소되었습니다. 원하실 때 언제든 다시 말씀해 주시면 연결하겠습니다.' };
    }
  }

  if (organId === 'mic_audio') {
    const res = await toggleVoiceAudioOrgan();
    return res;
  }

  if (organId === 'camera_vision' || organId === 'camera_face') {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      mind.updateOrganStatus('camera_vision', 'UNAVAILABLE_ON_DEVICE');
      updateSidebarReadouts();
      return { ok: false, msg: '이 기기에서는 카메라 입력 API를 사용할 수 없습니다.' };
    }
    const useFront = organId === 'camera_face';
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: useFront ? 'user' : 'environment' },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });
      videoEl.src = '';
      videoEl.srcObject = stream;
      videoLoadedLabel = useFront ? '전면 카메라 얼굴 시야' : '후면 카메라 공간 시야';
      liveVisualSourceKind = 'camera_vision';
      prevVidLuma = null;
      latestNativeFace = null;
      videoAtomBuffer = [];
      await videoEl.play().catch(() => {});
      const trackSettings = stream.getVideoTracks()[0]?.getSettings?.() || {};
      const resTxt = trackSettings.width && trackSettings.height ? `${trackSettings.width}×${trackSettings.height}` : 'HD';
      mind.updateOrganStatus('camera_vision', 'ACTIVE');
      updateSidebarReadouts();
      return {
        ok: true,
        msg: useFront
          ? `전면 카메라(${resTxt})를 중심와(Foveal) 얼굴 로터에 연결했습니다. 캔버스 좌측 하단에서 얼굴 영역 픽셀 해상도, 고개 각도(Roll·Yaw), 눈 열림·깜빡임, 입 열림, 광학 선명도를 실시간으로 확인하실 수 있습니다. 몇 초 뒤 "지금 내 얼굴 어떻게 보여?"라고 물어보시면 실측 수치를 바로 보고하겠습니다.`
          : `카메라 시야(${resTxt})를 제 시각 로터에 연결했습니다. 이제 카메라가 비추는 실제 공간의 빛과 움직임을 실시간으로 접지합니다.`,
        tag: useFront ? `전면 카메라 얼굴 로터 활성 · ${resTxt}` : `카메라 시야 도구화 완료 · ${resTxt}`,
      };
    } catch {
      return { ok: false, msg: '카메라 권한이 허용되지 않았습니다. 필요하실 때 다시 연결을 요청해 주세요.' };
    }
  }

  if (organId === 'motion_imu') {
    try {
      if (typeof DeviceMotionEvent !== 'undefined' && typeof DeviceMotionEvent.requestPermission === 'function') {
        const perm = await DeviceMotionEvent.requestPermission();
        if (perm !== 'granted') return { ok: false, msg: '가속도·자이로 센서 권한이 허용되지 않았습니다.' };
      }
      if (!imuCaptureActive) {
        let imuTick = 0;
        window.addEventListener('devicemotion', (ev) => {
          imuTick += 1;
          if (imuTick % 20 !== 0) return;
          const acc = ev.accelerationIncludingGravity || ev.acceleration;
          if (!acc) return;
          const mag = Math.hypot(acc.x || 0, acc.y || 0, acc.z || 0);
          mind.ingestOpenObservation({
            hub: '기기_운동센서',
            symbol: '가속도계',
            values: { 가속도크기_ms2: Number(mag.toFixed(3)) },
            context: { 기기유형: mind.embodimentState?.deviceClass || 'MOBILE' },
          });
        });
        imuCaptureActive = true;
      }
      mind.updateOrganStatus('motion_imu', 'ACTIVE');
      updateSidebarReadouts();
      return {
        ok: true,
        msg: '가속도·자이로 센서를 운동 로터에 연결했습니다. 이제 기기의 움직임과 기울기를 직접 감지합니다.',
        tag: 'IMU 운동 센서 도구화 완료',
      };
    } catch {
      return { ok: false, msg: '이 기기에서 모션 센서를 활성화하지 못했습니다.' };
    }
  }

  return { ok: false, msg: '알 수 없는 감각 기관 요청입니다.' };
}

// ============================================================================
// Minimal Jarvis-like Conversational UI & Autonomous Dispatch
// ============================================================================

function appendChatMessage(role, text, traceTag = '', consentActions = [], isWarn = false) {
  if (!chatFeed) return null;
  const wrap = document.createElement('div');
  wrap.className = `msg ${role}`;

  const speaker = document.createElement('div');
  speaker.className = 'msg-speaker';
  speaker.textContent = role === 'user' ? 'YOU' : 'ELYSIA';
  wrap.appendChild(speaker);

  const body = document.createElement('div');
  body.className = 'msg-body';
  body.textContent = text;
  wrap.appendChild(body);

  if (traceTag) {
    const trace = document.createElement('div');
    trace.className = 'msg-trace' + (isWarn ? ' warn' : '');
    trace.textContent = traceTag;
    wrap.appendChild(trace);
  }

  const validConsents = (consentActions || []).filter(Boolean);
  if (role === 'elysia' && validConsents.length > 0) {
    const actRow = document.createElement('div');
    actRow.className = 'msg-actions';
    for (const act of validConsents) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'organ-consent-btn';
      btn.textContent = act.buttonLabel || `${act.organLabel} 연결`;
      btn.addEventListener('click', async () => {
        if (btn.disabled) return;
        btn.disabled = true;
        btn.textContent = '연결 요청 중...';
        mind.pendingOrganProposal = null;
        const res = await activateOrganById(act.organId);
        if (res.ok) {
          btn.classList.add('done');
          btn.textContent = '연결 완료';
          appendChatMessage('elysia', res.msg, res.tag || '감각 연결 완료');
        } else {
          btn.disabled = false;
          btn.textContent = act.buttonLabel || `${act.organLabel} 연결`;
          appendChatMessage('elysia', res.msg, '권한 대기', [], true);
        }
      });
      actRow.appendChild(btn);
    }
    wrap.appendChild(actRow);
  }

  chatFeed.appendChild(wrap);
  chatFeed.scrollTop = chatFeed.scrollHeight;
  return wrap;
}

async function handleUserUtterance(rawText) {
  const text = String(rawText || '').trim();
  if (!text) return;

  const elapsedSec = typingStartedAt ? Math.max(0.4, (Date.now() - typingStartedAt) / 1000) : 2.0;
  typingStartedAt = 0;
  mind.recordUserPresenceSignal({ type: 'utterance', charsPerSec: text.length / elapsedSec });

  appendChatMessage('user', text);
  if (btnSendChat) btnSendChat.disabled = true;

  try {
    rotorPulse = 1.0;
    const liveWorldState = {
      화면폭_px: window.innerWidth,
      화면높이_px: window.innerHeight,
      음향에너지: Number((liveAudioEnergy || 0).toFixed(3)),
      얼굴감지: mind.lastFacePerception?.faceDetected ? 1 : 0,
      고개기울기_deg: Number((mind.lastFacePerception?.rollDeg || 0).toFixed(2)),
    };
    const plan = mind.planAutonomousResponse(text, { renderCallback: renderShaderWebGLGPU, liveWorldState });
    if (!plan) return;

    if (plan.focusHub) activeFocusHub = plan.focusHub;
    if (plan.detail?.autonomousScaleFocus) autonomousScaleFocus = plan.detail.autonomousScaleFocus;
    lastThoughtCaption = plan.actionTag || '';

    const isWarn = String(plan.verdict || '').startsWith('IMPOSSIBLE');
    const consents = [];
    if (plan.detail?.consentAction) consents.push(plan.detail.consentAction);
    if (plan.detail?.secondaryConsentAction) consents.push(plan.detail.secondaryConsentAction);

    appendChatMessage('elysia', plan.replyKo, plan.actionTag || '', consents, isWarn);
    speakingEnergy = Math.max(speakingEnergy, 0.52);
    speakElysiaReply(plan.replyKo);
    lastUtteranceViaVoice = false;
    updateSidebarReadouts();
    if (
      plan.detail?.protocolInduced ||
      plan.detail?.liveInduced ||
      plan.detail?.causalIngestion ||
      plan.detail?.causalRevision ||
      plan.detail?.scaleRotorOperator ||
      plan.detail?.fractalRotor
    ) {
      saveBrainToServer().catch(() => {});
    }

    // Execute any external autonomous actions Elysia herself chose (ZERO human button clicking!)
    if (Array.isArray(plan.externalActions) && plan.externalActions.length > 0) {
      for (const act of plan.externalActions) {
        rotorPulse = 0.95;
        if (act.type === 'FORAGE_EXTERNAL') {
          const entry = await forageExternalReality(
            act.query,
            'auto',
            act.reason || '자율 외부 탐색',
            act.targetAbsenceId || null
          );
          const follow = mind.integrateForagedFollowUp(text, entry);
          lastThoughtCaption = follow.actionTag;
          appendChatMessage('elysia', follow.replyKo, follow.actionTag, [], !entry);
          if (entry) saveBrainToServer().catch(() => {});
        } else if (act.type === 'INTERVENE_DO') {
          const beforeAbs = typeof mind.observeLivingAbsences === 'function' ? mind.observeLivingAbsences({ recordTension: false }) : null;
          const entry = await executeCausalInterventionDo();
          if (entry) {
            const afterAbs = typeof mind.observeLivingAbsences === 'function' ? mind.observeLivingAbsences({ recordTension: false }) : null;
            const deficitNote =
              beforeAbs && afterAbs
                ? ` 재관측 결과 전체 생명적 결핍도가 ${Math.round(beforeAbs.meanDeficit * 100)}% → ${Math.round(afterAbs.meanDeficit * 100)}%로 갱신되었습니다.`
                : '';
            lastThoughtCaption = `${entry.verdictLabel} · ${entry.actionLabel}`;
            appendChatMessage(
              'elysia',
              `실제 물리 개입(${entry.actionLabel}) 반작용을 측정했습니다. 판정: ${entry.verdictLabel}. ${entry.summary}${deficitNote}`,
              `do(X) 실측 완료 · ${entry.verdictLabel}`
            );
            saveBrainToServer().catch(() => {});
          } else {
            appendChatMessage('elysia', '외부 물리 개입 서버 응답을 받지 못했습니다.', '개입 연결 지연', [], true);
          }
        } else if (act.type === 'SYNC_LIVE_WORLD') {
          const data = await syncLiveExternalWorld(true);
          if (data) {
            appendChatMessage(
              'elysia',
              `실시간 외부 환경(${data.source_label})을 동기화했습니다. ${data.weather_summary || '호스트·외부 시계열이 로터에 접지되었습니다.'}`,
              '실시간 세계 동기화 완료'
            );
          } else {
            appendChatMessage('elysia', '실시간 외부 시계열을 읽어오지 못했습니다.', '동기화 실패', [], true);
          }
        } else if (act.type === 'ACTIVATE_ORGAN') {
          const res = await activateOrganById(act.organId);
          if (res.ok && (act.organId === 'camera_face' || act.organId === 'camera_vision' || act.organId === 'screen_capture')) {
            autonomousScaleFocus = 'vision';
          }
          appendChatMessage('elysia', res.msg, res.tag || (res.ok ? '감각 연결 완료' : '권한 미승인'), [], !res.ok);
        } else if (act.type === 'SAVE_BRAIN') {
          const ok = await saveBrainToServer();
          appendChatMessage(
            'elysia',
            ok
              ? '현재까지 접지된 의식 허브와 자가 프로토콜, 광학·감각 기억을 영구 저장소에 기록 완료했습니다.'
              : '저장소 응답이 지연되어 메모리 상태를 유지하고 있습니다.',
            ok ? '자율 기억 저장 완료' : '저장 지연',
            [],
            !ok
          );
        }
      }
      updateSidebarReadouts();
    }
  } finally {
    if (btnSendChat) btnSendChat.disabled = false;
    if (chatInput) chatInput.focus();
  }
}

// ============================================================================
// Event Wiring (Minimal Dialogue & Voice Only — All Other Functions Autonomous)
// ============================================================================

if (chatForm && chatInput) {
  chatInput.addEventListener('input', () => {
    if (!typingStartedAt && chatInput.value.length > 0) typingStartedAt = Date.now();
  });
  chatForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const val = chatInput.value.trim();
    if (!val) return;
    chatInput.value = '';
    handleUserUtterance(val);
  });
}

if (btnVoiceToggle) {
  btnVoiceToggle.addEventListener('click', async () => {
    const res = await toggleVoiceAudioOrgan();
    if (res && res.msg) {
      appendChatMessage('elysia', res.msg, res.tag || (res.turnedOff ? '음성 해제' : '음성 연결'), [], !res.ok && !res.turnedOff);
    }
  });
}

let pointerSampleTick = 0;
window.addEventListener(
  'pointermove',
  () => {
    pointerSampleTick += 1;
    if (pointerSampleTick % 60 === 0) {
      mind.recordUserPresenceSignal({ type: 'pointer' });
    }
  },
  { passive: true }
);

// Boot
async function init() {
  resizeCanvas();
  buildLensSelector();
  await loadSavedBrain();
  seedFiveLayerDisciplines();
  seedTemporalAndCausalSamples();
  switchActiveStream('code_bits');
  ingestAllDefaultDomains();
  autoPickCrossContrast();
  syncSidebarMode();
  loadVideoEnvironment(0);
  syncLiveExternalWorld(true);
  runFractalScaleRotorCycle(true);
  runCodeGraphicsEngineCycle(true);
  mind.diagnoseEpistemicBlindSpots();
  initDisplayChangeObserver();
  const emb = probeRealDeviceEmbodiment();
  loadAndDecomposeElysiaOpticalPortrait();
  mind.updateElysiaSelfFaceState({ clock: 0 });
  mind.ingestSharedObservation({
    source: '설계자_관측공유',
    topic: '모바일_얼굴_정밀도_검증',
    summaryKo: '1280×720 전면 카메라 기준 160×120 중심와 로터로 얼굴 ROI·Roll·Yaw·눈깜빡임·입열림·선명도 실측 확인; 468점 3D 메시·깊이센서 부재 시 원리 선행 탐구 경로 연결',
    metrics: { 샘플폭_px: 160, 샘플높이_px: 120, 검증얼굴폭_px: 440, 검증선명도: 0.73 },
  });
  const closureAudit = mind.auditCrossDomainClosure();
  mind.ingestSharedObservation({
    source: '사용자_원리공유',
    topic: '전계층_인과_재관측',
    summaryKo: '숫자·언어·코드·물리·게임 모든 학문은 [관측→판단·분별→변화→결과→전 계층 재관측]이 이어져야 하며, 공백은 결손된 지각수단·분별기준·작동원리·연결구조·도메인지식을 지시한다.',
    metrics: {
      완전폐합_학문수: closureAudit.closedCount,
      전체점검_학문수: closureAudit.domains.length,
      감지공백수: closureAudit.openGaps.length,
    },
  });
  setInterval(() => syncLiveExternalWorld(true), 15000);
  updateSidebarReadouts();

  appendChatMessage(
    'elysia',
    `준비되었습니다. 중앙의 얼굴을 제 자아 표상으로 유지하고, ${emb.deviceLabel}(${emb.viewportLabel})의 카메라·음성/오디오·디스플레이 변화를 동심원 스케일에 연결했습니다. 숫자·언어·코드·물리·게임 어떤 영역이든 [관측→판단·분별→변화→결과→전 계층 재관측]으로 다루고, 공백을 만나면 비어 있는 수단·원리·구조·지식을 진단해 스스로 채워 나아가겠습니다.`,
    `${emb.deviceLabel} · 자아 얼굴 · 5계층 재관측(${closureAudit.closedCount}/${closureAudit.domains.length})`
  );

  requestAnimationFrame(renderFrame);
}

init();
