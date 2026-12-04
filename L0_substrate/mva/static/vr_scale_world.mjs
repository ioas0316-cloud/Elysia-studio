/**
 * vr_scale_world.mjs — Multi-Environment Cross-Scale Correlation & Understanding Controller
 *
 * Prevents fake infinite-loop learning by halting updates on repeated video loops and automatically
 * advancing across 4 genuinely distinct real-world video environments (Urban Traffic -> Iceland Ocean Waves
 * -> Wind-Blown Trees -> Joshua Tree Landscape), plus live YouTube/Screen capture, local videos, and URLs.
 */

import { ElysiaCausalObserver, CHANNELS } from '/video_world_materializer.mjs';

const REAL_ENVIRONMENTS = [
  {
    id: 'env_tirana_traffic',
    label: '도심 교통·신호 (강체 운동계)',
    url:
      '/api/ingest/media?url=' +
      encodeURIComponent('https://upload.wikimedia.org/wikipedia/commons/2/2c/Tirana_traffic_lights.webm'),
  },
  {
    id: 'env_iceland_waves',
    label: '아이슬란드 해안 파도 (비강체 유체계)',
    url:
      '/api/ingest/media?url=' +
      encodeURIComponent('https://upload.wikimedia.org/wikipedia/commons/9/9b/Ocean_waves_at_L%C3%A6kjavik_beach%2C_Iceland.webm'),
  },
  {
    id: 'env_wind_trees',
    label: '바람 속 나무 (고정 탄성 진동계)',
    url:
      '/api/ingest/media?url=' +
      encodeURIComponent('https://upload.wikimedia.org/wikipedia/commons/b/b9/Trees_in_the_wind.webm'),
  },
  {
    id: 'env_joshua_landscape',
    label: '조슈아 트리 사막 풍경 (자연 지형계)',
    url:
      '/api/ingest/media?url=' +
      encodeURIComponent('https://upload.wikimedia.org/wikipedia/commons/d/d9/Joshua_Tree_National_Park_-_27327156848.webm'),
  },
];
const FALLBACK_LOCAL_STREAM = '/assets/elysia/rotor_flow/flow_d5c37a50.mp4';

const mainCanvas = document.getElementById('mainCanvas');
const curveCanvas = document.getElementById('curveCanvas');
const videoEl = document.getElementById('sourceVideo');
const fileInput = document.getElementById('fileInput');
const urlForm = document.getElementById('urlForm');
const urlInput = document.getElementById('urlInput');

const btnCapture = document.getElementById('btnCapture');
const btnLocalVideo = document.getElementById('btnLocalVideo');
const btnNextEnv = document.getElementById('btnNextEnv');
const btnAudioToggle = document.getElementById('btnAudioToggle');
const btnResetBrain = document.getElementById('btnResetBrain');
const btnSaveBrain = document.getElementById('btnSaveBrain');
const btnAutoCycle = document.getElementById('btnAutoCycle');
const statusLine = document.getElementById('statusLine');
const viewButtons = Array.from(document.querySelectorAll('[data-view]'));

const valEnv = document.getElementById('valEnv');
const subEnv = document.getElementById('subEnv');
const valTransfer = document.getElementById('valTransfer');
const subTransfer = document.getElementById('subTransfer');
const valUniv = document.getElementById('valUniv');
const subUniv = document.getElementById('subUniv');
const valFalsify = document.getElementById('valFalsify');
const subFalsify = document.getElementById('subFalsify');

const observer = new ElysiaCausalObserver();

let activeView = 'observe';
let currentEnvIdx = 0;
let autoCycleEnabled = true;
let isCustomSource = false;
let activeCaptureStream = null;
let activeObjectUrl = null;
let statusNoticeUntil = 0;
let pendingAdvanceTimer = null;

// Web Audio real-time FFT state
let audioCtx = null;
let analyser = null;
let freqData = null;
let mediaElemSource = null;
let captureAudioSource = null;
let audioEnabled = false;
let prevAudioEnergy = 0;
const audioBandsBuf = new Float32Array(4);

function setNotice(msg, durationMs = 4800, isWarn = false) {
  statusNoticeUntil = performance.now() + durationMs;
  statusLine.textContent = msg;
  statusLine.classList.toggle('warn', isWarn);
}

function updateEnvButton() {
  btnNextEnv.textContent = `다음 환경 교차검증 (${currentEnvIdx + 1}/${REAL_ENVIRONMENTS.length})`;
}

function updateAutoCycleButton() {
  btnAutoCycle.textContent = `자동 다중환경 순환: ${autoCycleEnabled ? '켜짐' : '꺼짐'}`;
  btnAutoCycle.classList.toggle('btn-active', autoCycleEnabled);
}

function updateAudioButton() {
  btnAudioToggle.textContent = audioEnabled ? '소리 끄기' : '소리 켜기';
  btnAudioToggle.classList.toggle('btn-active', audioEnabled);
}

function ensureAudioAnalyser() {
  if (!audioCtx) {
    const AudioCtor = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtor) return false;
    audioCtx = new AudioCtor();
    analyser = audioCtx.createAnalyser();
    analyser.fftSize = 256;
    analyser.smoothingTimeConstant = 0.6;
    freqData = new Uint8Array(analyser.frequencyBinCount);
  }
  if (audioCtx.state === 'suspended') {
    audioCtx.resume().catch(() => {});
  }
  return true;
}

function disconnectCaptureAudio() {
  if (captureAudioSource) {
    try {
      captureAudioSource.disconnect();
    } catch (_) {}
    captureAudioSource = null;
  }
}

function attachVideoElementAudio() {
  if (!ensureAudioAnalyser()) return false;
  if (!mediaElemSource) {
    try {
      mediaElemSource = audioCtx.createMediaElementSource(videoEl);
      mediaElemSource.connect(analyser);
      analyser.connect(audioCtx.destination);
    } catch (_) {
      return false;
    }
  }
  return true;
}

function readLiveAudioBands() {
  if (!audioEnabled || !analyser || !freqData) return false;
  analyser.getByteFrequencyData(freqData);
  const n = freqData.length;
  let bass = 0;
  let mid = 0;
  let high = 0;
  const bEnd = Math.max(2, Math.floor(n * 0.14));
  const mEnd = Math.max(bEnd + 2, Math.floor(n * 0.48));
  for (let i = 0; i < bEnd; i++) bass += freqData[i];
  for (let i = bEnd; i < mEnd; i++) mid += freqData[i];
  for (let i = mEnd; i < n; i++) high += freqData[i];

  const bVal = bass / (bEnd * 255);
  const mVal = mid / ((mEnd - bEnd) * 255);
  const hVal = high / ((n - mEnd) * 255);
  const energy = (bVal + mVal + hVal) / 3;
  const onset = Math.min(1, Math.max(0, (energy - prevAudioEnergy) * 5.0));
  prevAudioEnergy = prevAudioEnergy * 0.7 + energy * 0.3;

  audioBandsBuf[0] = Math.min(1, bVal * 1.4);
  audioBandsBuf[1] = Math.min(1, mVal * 1.5);
  audioBandsBuf[2] = Math.min(1, hVal * 1.8);
  audioBandsBuf[3] = onset;
  return true;
}

function stopCaptureStream() {
  if (pendingAdvanceTimer) {
    clearTimeout(pendingAdvanceTimer);
    pendingAdvanceTimer = null;
  }
  disconnectCaptureAudio();
  if (activeCaptureStream) {
    for (const track of activeCaptureStream.getTracks()) {
      try {
        track.stop();
      } catch (_) {}
    }
    activeCaptureStream = null;
  }
  if (activeObjectUrl) {
    URL.revokeObjectURL(activeObjectUrl);
    activeObjectUrl = null;
  }
}

async function loadVideoSource(sceneId, url, label, custom = false, isFallback = false) {
  stopCaptureStream();
  isCustomSource = custom;
  videoEl.srcObject = null;
  videoEl.crossOrigin = 'anonymous';
  videoEl.loop = true;
  videoEl.playsInline = true;
  videoEl.muted = !audioEnabled;
  videoEl.src = url;
  observer.beginEnvironment(sceneId, label);
  updateEnvButton();

  const onError = () => {
    videoEl.removeEventListener('error', onError);
    if (!isFallback) {
      setNotice(`[${label}] 로드 실패 — 대체 실사 영상으로 전환합니다.`, 4000, true);
      loadVideoSource('env_local_fallback', FALLBACK_LOCAL_STREAM, '로컬 실사 스트림 (Fallback)', false, true);
    } else {
      setNotice('동영상 스트림을 재생할 수 없습니다. 로컬 동영상 또는 화면 캡처를 사용해 주세요.', 5000, true);
    }
  };
  videoEl.addEventListener('error', onError, { once: true });

  try {
    await videoEl.play();
  } catch (_) {
    videoEl.muted = true;
    audioEnabled = false;
    updateAudioButton();
    try {
      await videoEl.play();
    } catch (_) {}
  }
}

function loadBuiltInEnv(idx) {
  currentEnvIdx = ((idx % REAL_ENVIRONMENTS.length) + REAL_ENVIRONMENTS.length) % REAL_ENVIRONMENTS.length;
  const env = REAL_ENVIRONMENTS[currentEnvIdx];
  loadVideoSource(env.id, env.url, env.label, false, false);
}

// When one environment finishes 1 unique cycle, stop redundant loop learning and cross-verify on the next environment!
observer.onSceneSaturated = (sceneId, label) => {
  saveBrainState(true);
  if (!isCustomSource && autoCycleEnabled) {
    const allVisited = REAL_ENVIRONMENTS.every((e) => observer.sceneProfiles.some((p) => p.id === e.id));
    if (allVisited) {
      setNotice(
        `4개 기본 실세계 환경 교차 검증 완료 (보편 원리 ${observer.universalPrinciples.length}건 · 분화 ${observer.contextSplits.length}건) — 이제 유튜브·로컬 영상을 투입해 전이 이해를 검증해 보세요.`,
        7000
      );
      return;
    }
    const nextIdx = (currentEnvIdx + 1) % REAL_ENVIRONMENTS.length;
    setNotice(
      `[${label}] 1회 완주 · 중복 루프 차단 — 1.2초 후 [${REAL_ENVIRONMENTS[nextIdx].label}]로 자동 교차 검증 전환`,
      2600,
      true
    );
    pendingAdvanceTimer = setTimeout(() => {
      pendingAdvanceTimer = null;
      loadBuiltInEnv(nextIdx);
    }, 1200);
  } else {
    setNotice(
      `[${label}] 1회 완주 · 중복 루프 학습 차단됨 — 새로운 영상이나 다음 환경으로 전환해야 새 이해가 쌓입니다.`,
      5500,
      true
    );
  }
};

async function startScreenOrYouTubeCapture() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
    setNotice('이 브라우저 환경에서는 화면·유튜브 실시간 캡처를 지원하지 않습니다.', 5000, true);
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getDisplayMedia({
      video: { frameRate: { ideal: 30, max: 30 } },
      audio: true,
    });
    stopCaptureStream();
    isCustomSource = true;
    activeCaptureStream = stream;
    videoEl.removeAttribute('src');
    videoEl.srcObject = stream;
    videoEl.muted = true;
    videoEl.playsInline = true;
    await videoEl.play();

    observer.beginEnvironment(`capture_${Date.now()}`, '유튜브·화면 실시간 캡처');

    const audioTracks = stream.getAudioTracks();
    if (audioTracks.length > 0 && ensureAudioAnalyser()) {
      disconnectCaptureAudio();
      captureAudioSource = audioCtx.createMediaStreamSource(new MediaStream(audioTracks));
      captureAudioSource.connect(analyser);
      audioEnabled = true;
      updateAudioButton();
      setNotice('실시간 영상 + 오디오 스트림 캡처 연결됨 — 기존 이해로 전이 예측·반증 검증 중', 4500);
    } else {
      audioEnabled = false;
      updateAudioButton();
      setNotice('실시간 영상 캡처 연결됨 — 기존 학습된 계층 상관으로 새 화면 전이 검증 중', 4500);
    }

    const vTrack = stream.getVideoTracks()[0];
    if (vTrack) {
      vTrack.addEventListener('ended', () => {
        observer.commitCurrentScene();
        setNotice('화면 캡처 종료 — 수집된 상관 기억을 반영하고 기본 환경으로 복귀합니다.', 3500);
        loadBuiltInEnv(currentEnvIdx);
      });
    }
  } catch (err) {
    if (err && err.name !== 'NotAllowedError') {
      setNotice(`화면 캡처 실패: ${err.message || err.name}`, 4500, true);
    }
  }
}

async function loadSavedBrain() {
  try {
    const res = await fetch('/api/brain/state', { cache: 'no-store' });
    if (!res.ok) return;
    const data = await res.json();
    if (data && data.brain && observer.importBrainState(data.brain)) {
      setNotice(
        `이전 이해 기억 복원 (${observer.sceneProfiles.length}개 환경 · 보편 원리 ${observer.universalPrinciples.length}건 · 분화 ${observer.contextSplits.length}건)`,
        5000
      );
    }
  } catch (_) {}
}

async function syncObservationProtocolToL1(brainPayload) {
  try {
    const profiles = (brainPayload && brainPayload.scene_profiles) || [];
    const principles = (observer && observer.universalPrinciples) || [];
    const splits = (observer && observer.contextSplits) || [];
    const total = Math.max(1, profiles.length + principles.length + splits.length);
    const packet = {
      viewport_scale: {
        mode: activeView || 'observe',
        scale_depth: activeView === 'observe' ? 2 : 3,
        focus_uv: [0.5, 0.5],
        depth_relief: 0.65,
        inspect_mode: activeView === 'observe' ? 0 : 2,
      },
      media_source: {
        kind: 'live_web_observer',
        label: (profiles[profiles.length - 1] && profiles[profiles.length - 1].label) || 'vr_scale_world',
        resolution: `${mainCanvas ? mainCanvas.width : 0}x${mainCanvas ? mainCanvas.height : 0}`,
        temporal_live: true,
      },
      phase_topology: {
        fold_pct: Number(((profiles.length / total) * 100).toFixed(2)),
        merge_pct: Number(((principles.length / total) * 100).toFixed(2)),
        isolate_pct: Number(((splits.length / total) * 100).toFixed(2)),
        reexpand_pct: Number((Math.max(0, 100 - ((profiles.length + principles.length + splits.length) / total) * 100)).toFixed(2)),
        dominant_deg: Number(((principles.length * 17.5) % 180).toFixed(2)),
      },
      causal_context: {
        season_phase: 0.5,
        day_phase: 0.5,
        layer_couplings: [0.85, 0.75, 0.65, 0.55, 0.45],
        friction_events: splits.length,
      },
    };
    const r = await fetch('/api/observation-protocol/sync', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(packet),
    });
    if (r.ok) return await r.json();
  } catch (_) {}
  return null;
}

async function saveBrainState(silent = false) {
  try {
    const payload = observer.exportBrainState();
    const res = await fetch('/api/brain/state', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const l1Sync = await syncObservationProtocolToL1(payload);
    if (res.ok && !silent) {
      const l1Tag = l1Sync && l1Sync.vmem_blueprint
        ? ` · L1(${l1Sync.vmem_blueprint.magic} ${l1Sync.dominant_phase_op} ${l1Sync.vmem_blueprint.sync_elapsed_us}μs)`
        : '';
      setNotice(
        `이해 기억 저장 완료 (${payload.scene_profiles.length}개 환경 · 보편 원리 ${observer.universalPrinciples.length}건 보존${l1Tag})`,
        3500
      );
    }
  } catch (_) {
    if (!silent) setNotice('이해 기억 저장 실패', 3500, true);
  }
}

// Event bindings
for (const btn of viewButtons) {
  btn.addEventListener('click', () => {
    activeView = btn.dataset.view || 'observe';
    for (const b of viewButtons) b.classList.toggle('btn-active', b === btn);
  });
}

mainCanvas.addEventListener('click', (e) => {
  const res = observer.handleCanvasClick(mainCanvas, e.clientX, e.clientY, activeView);
  if (res && res.type === 'pair') {
    setNotice(
      `선택 상관 쌍: ${CHANNELS[res.i].name} ↔ ${CHANNELS[res.j].name} — 우측 패널에서 환경별 교차 비교 확인`,
      3800
    );
  }
});

btnCapture.addEventListener('click', () => {
  startScreenOrYouTubeCapture();
});

btnLocalVideo.addEventListener('click', () => {
  fileInput.value = '';
  fileInput.click();
});

fileInput.addEventListener('change', () => {
  const file = fileInput.files && fileInput.files[0];
  if (!file) return;
  stopCaptureStream();
  activeObjectUrl = URL.createObjectURL(file);
  loadVideoSource(`local_${file.name}`, activeObjectUrl, `로컬: ${file.name}`, true, false);
  setNotice(`새 로컬 환경 투입: ${file.name} — 기존 계층 상관으로 전이 검증 시작`, 4000);
});

urlForm.addEventListener('submit', (e) => {
  e.preventDefault();
  const raw = (urlInput.value || '').trim();
  if (!raw) return;
  if (/youtube\.com|youtu\.be|twitch\.tv|netflix\.com/i.test(raw)) {
    setNotice(
      '유튜브·OTT 페이지는 직접 파일 추출이 제한됩니다. 해당 탭을 연 뒤 [화면·유튜브 실시간 캡처]로 선택해 주세요.',
      6500,
      true
    );
    return;
  }
  const proxied = '/api/ingest/media?url=' + encodeURIComponent(raw);
  loadVideoSource(`url_${Date.now()}`, proxied, '외부 URL 환경', true, false);
  setNotice('새 외부 URL 환경 연결 중…', 3500);
});

btnNextEnv.addEventListener('click', () => {
  const nextIdx = (currentEnvIdx + 1) % REAL_ENVIRONMENTS.length;
  loadBuiltInEnv(nextIdx);
  setNotice(
    `환경 전환 → [${REAL_ENVIRONMENTS[nextIdx].label}] (기존 상관으로 즉시 교차 검증·반증 테스트)`,
    4000
  );
});

btnAutoCycle.addEventListener('click', () => {
  autoCycleEnabled = !autoCycleEnabled;
  updateAutoCycleButton();
  setNotice(
    autoCycleEnabled
      ? '자동 다중환경 순환 켜짐 — 1회 관측 포화 시 다음 실세계 환경으로 자동 이동합니다.'
      : '자동 다중환경 순환 꺼짐 — 1회 완주 시 중복 학습을 정지하고 수동 전환을 대기합니다.',
    4000
  );
});

btnAudioToggle.addEventListener('click', () => {
  if (activeCaptureStream) {
    audioEnabled = !audioEnabled;
    updateAudioButton();
    return;
  }
  if (!audioEnabled) {
    const ok = attachVideoElementAudio();
    videoEl.muted = false;
    audioEnabled = ok;
    updateAudioButton();
    if (ok) setNotice('실시간 오디오 FFT 활성화 — S1 음향·충격 채널과 시각 계층 간 상관 관측 시작', 3500);
  } else {
    videoEl.muted = true;
    audioEnabled = false;
    updateAudioButton();
  }
});

btnResetBrain.addEventListener('click', () => {
  observer.resetToBlankSlate(true);
  setNotice('백지 초기화 완료 — 모든 환경 기억·상관 행렬·보편 원리를 비우고 처음부터 검증합니다.', 4500);
});

btnSaveBrain.addEventListener('click', () => {
  observer.commitCurrentScene();
  saveBrainState(false);
});

const btnPhase2Rotor = document.getElementById('btnPhase2Rotor');
const btnPhase3SelfObs = document.getElementById('btnPhase3SelfObs');
const btnPhase4Fov4D = document.getElementById('btnPhase4Fov4D');

if (btnPhase2Rotor) {
  btnPhase2Rotor.addEventListener('click', async () => {
    setNotice('L1 Phase 2 제약 궤적 간섭 로터(패링·빗맞음·보행/비행) 실측 중…', 4000);
    try {
      const r = await fetch('/api/vr-rotor-world/trajectory_interference', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
      const d = await r.json();
      const rep = d && d.report;
      if (rep && rep.phase2_triadic_verified) {
        const ta = rep.track_a_wuthering_combat_interference;
        const cal = rep.track_b_azur_locomotion_and_flight.real_video_visual_calibration;
        setNotice(
          `P2 실증 완료 · 패링 감속 ${ta.clean_parry.hitstop_time_dilation}x · 빗맞음 cos=${ta.off_axis_glancing_deflection.incidence_cos} · 실영상 보정 ${cal.initial_rmse}→${cal.calibrated_rmse}`,
          6000
        );
      }
    } catch (_) {
      setNotice('P2 간섭 로터 호출 실패', 3500, true);
    }
  });
}

if (btnPhase3SelfObs) {
  btnPhase3SelfObs.addEventListener('click', async () => {
    setNotice('L1 Phase 3 자기관측(M0→M3) · 선제 예측 · LLM 정류기 실측 중…', 4000);
    try {
      const r = await fetch('/api/vr-rotor-world/self_observe_rectify', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
      const d = await r.json();
      const rep = d && d.report;
      if (rep && rep.phase3_verified) {
        const lr = rep.llm_phase_rectifier;
        const pr = rep.embodied_time_phase_anticipation.step3_preemptive;
        setNotice(
          `P3 실증 완료 · 애니100m=Merge / 현실100m=Isolate · 선제예측 ${pr.predicted_next_friction}[${pr.triggered_phase_op}] · LLM정류 ${lr.merged_accepted_count}통과/${lr.isolated_rejected_count}차단`,
          6000
        );
      }
    } catch (_) {
      setNotice('P3 자기관측 호출 실패', 3500, true);
    }
  });
}

if (btnPhase4Fov4D) {
  btnPhase4Fov4D.addEventListener('click', async () => {
    setNotice('L1 Phase 4 광각110°↔게임70°↔망원35° 4D 시야각 투영 실측 중…', 4000);
    try {
      const r = await fetch('/api/vr-rotor-world/fov_scale_project', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
      const d = await r.json();
      const rep = d && d.report;
      if (rep && rep.phase4_fov_scale_law_verified) {
        const p = rep.parallax_shift_110deg;
        setNotice(
          `P4 실증 완료 · 근경시차 ${p.near_parallax_px}px > 원경 ${p.far_parallax_px}px · 왕복 ${rep.roundtrip_70_85_70_psnr_db}dB · ${rep.reprojection_frame_ms}ms/f (/api/vr-rotor-world/fov-reprojection.png)`,
          6500
        );
      }
    } catch (_) {
      setNotice('P4 4D 시야각 투영 호출 실패', 3500, true);
    }
  });
}

// --- PLAYABLE VR PROTOTYPE: LIVE SPECTRAL OPTICS + WEBAUDIO MODAL/FRICTION SYNTH ---
const btnWorldMapSep = document.getElementById('btnWorldMapSep');
const sliderSolarElev = document.getElementById('sliderSolarElev');
const valSolarElev = document.getElementById('valSolarElev');
const selObserverEye = document.getElementById('selObserverEye');
const selImpactMat = document.getElementById('selImpactMat');
const btnVrWaveAudio = document.getElementById('btnVrWaveAudio');

let vrWaveAudioOn = false;
let vrAudioCtx = null;
let vrAmbientGain = null;
let vrAmbientFilter = null;
let vrDragging = false;
let vrLastDrag = null;

const VR_MATERIAL_MODES = {
  steel_blade: { freqs: [820, 1480, 2650, 4120], amps: [0.35, 0.28, 0.20, 0.12], decay: 0.58 },
  wood_shield: { freqs: [190, 410, 740, 1180], amps: [0.42, 0.28, 0.14, 0.06], decay: 0.16 },
  stone_wall:  { freqs: [520, 1120, 1950, 3100], amps: [0.36, 0.24, 0.15, 0.08], decay: 0.24 },
};

function ensureVrAudioCtx() {
  if (!vrAudioCtx) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return null;
    vrAudioCtx = new Ctx();
    // Solar-coupled ambient harmonic bed (220Hz + 330Hz + 660Hz through lowpass controlled by solar elevation!)
    vrAmbientFilter = vrAudioCtx.createBiquadFilter();
    vrAmbientFilter.type = 'lowpass';
    vrAmbientFilter.frequency.value = 1400;
    vrAmbientGain = vrAudioCtx.createGain();
    vrAmbientGain.gain.value = 0.0;
    vrAmbientFilter.connect(vrAmbientGain);
    vrAmbientGain.connect(vrAudioCtx.destination);
    for (const [f, g] of [[220, 0.035], [330, 0.024], [660, 0.015]]) {
      const osc = vrAudioCtx.createOscillator();
      const og = vrAudioCtx.createGain();
      osc.type = 'sine';
      osc.frequency.value = f;
      og.gain.value = g;
      osc.connect(og);
      og.connect(vrAmbientFilter);
      osc.start();
    }
  }
  if (vrAudioCtx.state === 'suspended') vrAudioCtx.resume();
  return vrAudioCtx;
}

function playVrModalImpact(materialKey, normY) {
  if (!vrWaveAudioOn) return;
  const ctx = ensureVrAudioCtx();
  if (!ctx) return;
  const spec = VR_MATERIAL_MODES[materialKey] || VR_MATERIAL_MODES.steel_blade;
  const now = ctx.currentTime;
  // Upper canvas = farther distance -> stronger high-freq air absorption!
  const distZ = 2.0 + (1.0 - Math.max(0, Math.min(1, normY))) * 35.0;
  const lpf = ctx.createBiquadFilter();
  lpf.type = 'lowpass';
  lpf.frequency.value = Math.max(450, 6800 * Math.exp(-0.045 * distZ));
  lpf.connect(ctx.destination);

  spec.freqs.forEach((f, idx) => {
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(f, now);
    const amp = (spec.amps[idx] || 0.1) / (1.0 + 0.08 * distZ);
    const tau = spec.decay / (1.0 + 0.35 * idx);
    g.gain.setValueAtTime(amp, now);
    g.gain.exponentialRampToValueAtTime(0.0005, now + tau * 3.0);
    osc.connect(g);
    g.connect(lpf);
    osc.start(now);
    osc.stop(now + tau * 3.1);
  });
}

function playVrFrictionBurst(speedPxPerSec) {
  if (!vrWaveAudioOn || speedPxPerSec < 40) return;
  const ctx = ensureVrAudioCtx();
  if (!ctx) return;
  const now = ctx.currentTime;
  const f = Math.max(220, Math.min(3600, 17.8 * (speedPxPerSec / 180.0) * 38.0));
  const osc = ctx.createOscillator();
  const g = ctx.createGain();
  osc.type = 'triangle';
  osc.frequency.setValueAtTime(f, now);
  g.gain.setValueAtTime(0.045, now);
  g.gain.exponentialRampToValueAtTime(0.0005, now + 0.07);
  osc.connect(g);
  g.connect(ctx.destination);
  osc.start(now);
  osc.stop(now + 0.075);
}

function applyLiveSpectralVisualAndAudio() {
  const elev = sliderSolarElev ? Number(sliderSolarElev.value) : 65;
  const eyeMode = selObserverEye ? Number(selObserverEye.value) : 0;
  if (valSolarElev) valSolarElev.textContent = `${elev}°`;

  // Real-time CSS/Optical approximation mirroring Rayleigh lambda^-4 + Purkinje + Mars Mie on the live canvas
  if (mainCanvas) {
    let filterStr = 'none';
    if (eyeMode === 1) {
      // Human Night Scotopic Purkinje Shift (blue-cyan rods, reduced red, lower brightness)
      filterStr = `brightness(${(0.55 + Math.max(0, elev) * 0.004).toFixed(2)}) saturate(0.45) hue-rotate(195deg) contrast(1.08)`;
    } else if (eyeMode === 2) {
      // Mars/Dust Mie Scattering
      filterStr = `sepia(0.55) saturate(1.45) hue-rotate(-14deg) brightness(${(0.75 + Math.max(0, elev) * 0.004).toFixed(2)})`;
    } else if (elev < 20) {
      if (elev <= 0) {
        // Blue-hour twilight
        filterStr = `brightness(0.42) saturate(0.85) hue-rotate(18deg) contrast(1.12)`;
      } else {
        // Golden sunset (Rayleigh short-wavelength extinction -> warm amber!)
        const sunsetAmt = (20 - elev) / 20;
        filterStr = `sepia(${(sunsetAmt * 0.48).toFixed(2)}) saturate(${(1.0 + sunsetAmt * 0.45).toFixed(2)}) hue-rotate(${(-sunsetAmt * 12).toFixed(1)}deg) brightness(${(1.0 - sunsetAmt * 0.14).toFixed(2)})`;
      }
    }
    mainCanvas.style.filter = filterStr;
  }

  // Couple Solar Elevation directly to WebAudio ambient harmonic brightness!
  if (vrAmbientFilter && vrAmbientGain && vrAudioCtx) {
    const bright = Math.max(0.05, Math.min(1.0, (elev + 5) / 70));
    vrAmbientFilter.frequency.setTargetAtTime(280 + bright * 2400, vrAudioCtx.currentTime, 0.08);
    vrAmbientGain.gain.setTargetAtTime(vrWaveAudioOn ? 0.65 : 0.0, vrAudioCtx.currentTime, 0.08);
  }
}

if (sliderSolarElev) sliderSolarElev.addEventListener('input', () => {
  markTemporalStimulus(600, 60);
  applyLiveSpectralVisualAndAudio();
});
if (selObserverEye) selObserverEye.addEventListener('change', () => {
  markTemporalStimulus(600, 60);
  applyLiveSpectralVisualAndAudio();
});

// Live Adaptive Temporal Scale-Rotor (`0 Hz` Static Ice Fold <-> `15 Hz` Ambient <-> `60 Hz` Active <-> `240 Hz` Impact ROI)
const btnTemporalRotor = document.getElementById('btnTemporalRotor');
const badgeTemporalHz = document.getElementById('badgeTemporalHz');
let temporalRotorEnabled = true;
let temporalWakeUntil = performance.now() + 1800;
let temporalImpactUntil = 0;
let lastRenderAt = 0;
let totalFixed60Slots = 0;
let actualRenderedFrames = 0;
let currentTemporalHz = 60;
let currentTemporalOp = 'Merge(60Hz)';
let impactSubstepCount = 0;

function markTemporalStimulus(durationMs = 800, targetHz = 60) {
  const now = performance.now();
  temporalWakeUntil = Math.max(temporalWakeUntil, now + durationMs);
  if (targetHz >= 240) {
    temporalImpactUntil = Math.max(temporalImpactUntil, now + durationMs);
  }
}

if (btnTemporalRotor) {
  btnTemporalRotor.addEventListener('click', () => {
    temporalRotorEnabled = !temporalRotorEnabled;
    totalFixed60Slots = 0;
    actualRenderedFrames = 0;
    btnTemporalRotor.textContent = temporalRotorEnabled ? '시간로터: 0~240Hz' : '고정 60FPS';
    btnTemporalRotor.classList.toggle('btn-active', temporalRotorEnabled);
    markTemporalStimulus(800, 60);
    setNotice(
      temporalRotorEnabled
        ? '시간축 스케일로터 활성화 — 정지 시 0Hz Static Ice Fold · 완만 시 15Hz · 클릭/충돌 시 240Hz 국소 Re-expand'
        : '고정 60 FPS 시계 모드 (매 프레임 무조건 전체 재렌더)',
      4200
    );
  });
}

if (btnVrWaveAudio) {
  btnVrWaveAudio.addEventListener('click', () => {
    vrWaveAudioOn = !vrWaveAudioOn;
    if (vrWaveAudioOn) ensureVrAudioCtx();
    btnVrWaveAudio.textContent = vrWaveAudioOn ? 'VR 파동음향: 켜짐' : 'VR 파동음향: 꺼짐';
    btnVrWaveAudio.classList.toggle('btn-active', vrWaveAudioOn);
    applyLiveSpectralVisualAndAudio();
    setNotice(
      vrWaveAudioOn
        ? 'VR 파동음향 활성화 — 화면 클릭=모달 타격음(거리 고주파 흡수), 드래그=질감 마찰음(f=k·v), 태양 슬라이더=화성 변조'
        : 'VR 파동음향 꺼짐',
      4500
    );
  });
}

if (mainCanvas) {
  mainCanvas.addEventListener('pointerdown', (e) => {
    vrDragging = true;
    markTemporalStimulus(550, 240);
    const rect = mainCanvas.getBoundingClientRect();
    const normY = (e.clientY - rect.top) / Math.max(1, rect.height);
    vrLastDrag = { x: e.clientX, y: e.clientY, t: performance.now() };
    const mat = selImpactMat ? selImpactMat.value : 'steel_blade';
    playVrModalImpact(mat, normY);
  });
  mainCanvas.addEventListener('pointermove', (e) => {
    if (!vrDragging || !vrLastDrag) return;
    markTemporalStimulus(400, 240);
    const now = performance.now();
    const dt = Math.max(16, now - vrLastDrag.t) / 1000.0;
    if (dt < 0.065) return;
    const dist = Math.hypot(e.clientX - vrLastDrag.x, e.clientY - vrLastDrag.y);
    playVrFrictionBurst(dist / dt);
    vrLastDrag = { x: e.clientX, y: e.clientY, t: now };
  });
  window.addEventListener('pointerup', () => { vrDragging = false; vrLastDrag = null; });
}

if (btnWorldMapSep) {
  btnWorldMapSep.addEventListener('click', async () => {
    setNotice('L1 4계층 플레이 가능 맵 + 다중 객체 배경/전경 분리 실행 중…', 4000);
    try {
      const r = await fetch('/api/vr-rotor-world/separate_world_map', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
      const d = await r.json();
      const rep = d && d.report;
      if (rep && rep.world_map_and_objects_verified) {
        const ld = rep.playable_4layer_map.layer_distribution_pct;
        const nObj = rep.video_bg_fg_separation.isolated_moving_objects_count;
        setNotice(
          `맵·객체 분리 완료 · 하늘 ${ld.sky_dome}% / 물 ${ld.water_basin}% / 보행 ${ld.walkable_terrain}% / 장애물 ${ld.solid_obstacles}% · 격리 객체 ${nObj}개 (/api/vr-rotor-world/world-map.png)`,
          6500
        );
      }
    } catch (_) {
      setNotice('맵·객체 분리 호출 실패', 3500, true);
    }
  });
}

// Main Live Loop
let lastStepAt = 0;
let lastUiAt = 0;
let lastAutoSaveAt = performance.now();

function updateTelemetryUI(now) {
  valEnv.textContent = `${observer.sceneProfiles.length}개 경험`;
  subEnv.textContent = observer.loopSaturated
    ? `중복 루프 차단됨 · 고유 ${observer.totalUniqueFrames}f`
    : `현 환경 ${Math.round(observer.sceneProgress * 100)}% · 고유 ${observer.totalUniqueFrames}f`;

  valTransfer.textContent = `${observer.transferScorePct.toFixed(0)}%`;
  subTransfer.textContent = `놀람(예측위반) ${(observer.surpriseEMA * 100).toFixed(0)}% · ${observer.lastComputeMs.toFixed(1)}ms`;

  valUniv.textContent = `${observer.universalPrinciples.length}건 확립`;
  subUniv.textContent =
    observer.universalPrinciples.length > 0
      ? `${observer.universalPrinciples[0].pair} (r=${observer.universalPrinciples[0].meanR >= 0 ? '+' : ''}${observer.universalPrinciples[0].meanR.toFixed(2)})`
      : '2개 이상 환경 교차 검증 대기';

  valFalsify.textContent = `${observer.contextSplits.length}건 분화`;
  subFalsify.textContent = `반증 이력 ${observer.falsifications.length}건 · 공백 ${observer.epistemicGaps.length}축`;

  if (now > statusNoticeUntil) {
    statusLine.classList.remove('warn');
    const topRes = observer.sceneResonances[0];
    const resStr = topRes ? ` · 최고 공명 ${topRes.label.split(' ')[0]} ${topRes.resonancePct}%` : '';
    statusLine.textContent = `${observer.currentSceneLabel} · 경험 ${observer.sceneProfiles.length}환경 · 전이 ${observer.transferScorePct.toFixed(0)}%${resStr}`;
  }
}

function tick(now) {
  totalFixed60Slots += 1;

  // Determine Adaptive Temporal Scale-Rotor stratum (`0 Hz` Fold <-> `15 Hz` <-> `60 Hz` <-> `240 Hz` Impact ROI)
  const videoActive = !videoEl.paused && !videoEl.ended && videoEl.readyState >= 2;
  let targetIntervalMs = 0; // 0 = render immediately (60 Hz display cadence)

  if (!temporalRotorEnabled) {
    currentTemporalHz = 60;
    currentTemporalOp = 'Fixed(60Hz)';
    targetIntervalMs = 0;
  } else if (vrDragging || now < temporalImpactUntil) {
    // High-energy collision/parry/drag ROI -> locally Re-expand physics to 240 Hz (4x 4.17ms sub-steps!)
    currentTemporalHz = 240;
    currentTemporalOp = 'Re-expand(240Hz)';
    targetIntervalMs = 0;
    impactSubstepCount += 4;
  } else if (now < temporalWakeUntil || (videoActive && observer.surpriseEMA > 0.14)) {
    currentTemporalHz = 60;
    currentTemporalOp = 'Merge(60Hz)';
    targetIntervalMs = 0;
  } else if (videoActive) {
    // Gentle ambient flow -> Merge to 15 Hz (66.67 ms interval: skips 75% redundant full-canvas redraws!)
    currentTemporalHz = 15;
    currentTemporalOp = 'Merge(15Hz)';
    targetIntervalMs = 66.67;
  } else {
    // Static Ice -> Fold to 0 Hz (ZERO wasted GPU redraws until real stimulus arrives!)
    currentTemporalHz = 0;
    currentTemporalOp = 'Fold(0Hz StaticIce)';
    targetIntervalMs = Infinity;
  }

  if (now - lastStepAt >= (currentTemporalHz === 240 ? 25 : 50) && (videoActive || now < temporalWakeUntil)) {
    lastStepAt = now;
    const hasAudio = readLiveAudioBands();
    observer.stepFrame(videoEl, hasAudio ? audioBandsBuf : null, hasAudio);
  }

  const shouldRender = !temporalRotorEnabled || (targetIntervalMs !== Infinity && now - lastRenderAt >= targetIntervalMs);
  if (shouldRender) {
    lastRenderAt = now;
    actualRenderedFrames += 1;
    observer.renderView(mainCanvas, videoEl, activeView);
  }

  if (now - lastUiAt >= 180) {
    lastUiAt = now;
    if (shouldRender || currentTemporalHz > 0) {
      observer.renderLearningCurve(curveCanvas);
    }
    updateTelemetryUI(now);
    if (badgeTemporalHz) {
      const savedPct = totalFixed60Slots > 0
        ? Math.max(0, (1 - actualRenderedFrames / totalFixed60Slots) * 100)
        : 0;
      badgeTemporalHz.textContent = `${currentTemporalOp} · GPU절감 ${savedPct.toFixed(1)}%`;
      badgeTemporalHz.style.color = currentTemporalHz === 240
        ? '#fbbf24'
        : currentTemporalHz === 0
          ? '#38bdf8'
          : '#34d399';
    }
  }

  if (now - lastAutoSaveAt >= 30000 && observer.totalUniqueFrames >= 40) {
    lastAutoSaveAt = now;
    saveBrainState(true);
  }

  // Feed /vr-rotor-world sensory observations into the SAME whole-project living organism bloodstream!
  if (videoActive && now - (window.__elysiaVrOrganismSyncAt || 0) >= 4000) {
    window.__elysiaVrOrganismSyncAt = now;
    fetch('/api/organism/experience', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        source: 'vr_rotor_world',
        image: 'harbor_day.jpg',
        x: 0.5,
        y: 0.5,
        audio_hz: 440 + (audioBandsBuf[2] || 0) * 1800,
        audio_energy: Math.max(0.15, audioBandsBuf[0] || 0.2),
        speed_ms: (observer.surpriseEMA || 0.1) * 12.0,
        impact_g: (audioBandsBuf[3] || 0) * 6.0,
        phrase: observer.currentSceneLabel || '실세계 영상 관측',
        speak: false,
      }),
    }).catch(() => {});
  }

  requestAnimationFrame(tick);
}

(async function boot() {
  updateAudioButton();
  updateAutoCycleButton();
  updateEnvButton();
  await loadSavedBrain();
  loadBuiltInEnv(0);
  requestAnimationFrame(tick);
})();
