/**
 * hd_quarter_rpg.mjs — Elysia Native HD (1376x768) Quarter-View Action RPG Vertical Slice
 *
 * Unifies:
 *  1. Autonomous HD Asset Discovery (/api/hd-rpg/discover-assets -> 14 HD world stages + 4K portraits + videos)
 *  2. Section 34 Live 4-Layer Physical Terrain Extraction (sky / water / walkable / solid) on native HD pixels
 *  3. Phase 2 Constrained Trajectory Interference Parry + 3-Hit Slash Combo + Dash i-frames + Wave Skill
 *  4. Section 32 Spectral Optical Rotor (Solar Elevation -5..70 deg: Noon -> Golden Sunset -> Blue-Hour Night + Torch)
 *  5. Section 33 Unified Wave Modal Acoustics (zero .wav files: steel 2906Hz / wood 719Hz / stone / footsteps / solar pad)
 *  6. Section 35 Live Temporal Scale-Rotor (0Hz Static Fold <-> 60Hz Active <-> 240Hz Parry ROI Re-expand)
 */

const canvas = document.getElementById('gameCanvas');
const ctx = canvas.getContext('2d', { alpha: false });
// Logical scale-invariant coordinate space (always 1376x768) while backing buffer scales HD -> FHD -> 4K UHD!
const W = 1376;
const H = 768;
let renderScaleTier = 'hd';
let backingW = 1376;
let backingH = 768;
canvas.width = backingW;
canvas.height = backingH;

const selStage = document.getElementById('selStage');
const selScale = document.getElementById('selScale');
const inputWorldIntent = document.getElementById('inputWorldIntent');
const btnElysiaGenWorld = document.getElementById('btnElysiaGenWorld');
const resBadge = document.getElementById('resBadge');
const sliderSolar = document.getElementById('sliderSolar');
const valSolar = document.getElementById('valSolar');
const btnAutoDay = document.getElementById('btnAutoDay');
const btnAudio = document.getElementById('btnAudio');
const btnCollisionOverlay = document.getElementById('btnCollisionOverlay');
const btnPauseFold = document.getElementById('btnPauseFold');
const btnLoadVideo = document.getElementById('btnLoadVideo');
const videoInput = document.getElementById('videoInput');
const btnRestart = document.getElementById('btnRestart');

const elysiaPortrait = document.getElementById('elysiaPortrait');
const barHp = document.getElementById('barHp');
const barSkill = document.getElementById('barSkill');
const txtHp = document.getElementById('txtHp');
const txtWave = document.getElementById('txtWave');
const txtScore = document.getElementById('txtScore');
const txtElysiaLine = document.getElementById('txtElysiaLine');
const txtTemporal = document.getElementById('txtTemporal');
const txtOptics = document.getElementById('txtOptics');
const txtAudio = document.getElementById('txtAudio');
const centerBanner = document.getElementById('centerBanner');

// ---------------------------------------------------------------------------
// 1. Unified Wave Modal Acoustics (Section 33 — Zero .wav files!)
// ---------------------------------------------------------------------------
let audioCtx = null;
let audioEnabled = true;
let ambientOsc1 = null;
let ambientOsc2 = null;
let ambientFilter = null;
let ambientGain = null;

function ensureAudio() {
  if (!audioEnabled) return false;
  if (!audioCtx) {
    const Ctor = window.AudioContext || window.webkitAudioContext;
    if (!Ctor) return false;
    audioCtx = new Ctor();
    ambientFilter = audioCtx.createBiquadFilter();
    ambientFilter.type = 'lowpass';
    ambientFilter.frequency.value = 950;
    ambientGain = audioCtx.createGain();
    ambientGain.gain.value = 0.032;

    ambientOsc1 = audioCtx.createOscillator();
    ambientOsc2 = audioCtx.createOscillator();
    ambientOsc1.type = 'triangle';
    ambientOsc2.type = 'sine';
    ambientOsc1.frequency.value = 146.83; // D3
    ambientOsc2.frequency.value = 220.0;  // A3
    ambientOsc1.connect(ambientFilter);
    ambientOsc2.connect(ambientFilter);
    ambientFilter.connect(ambientGain);
    ambientGain.connect(audioCtx.destination);
    ambientOsc1.start();
    ambientOsc2.start();
  }
  if (audioCtx.state === 'suspended') audioCtx.resume().catch(() => {});
  return true;
}

function playModalSound(material, intensity = 1.0, distNorm = 0.2) {
  if (!audioEnabled || !ensureAudio()) return;
  const now = audioCtx.currentTime;
  const profiles = {
    steel_parry: { freqs: [1453, 2906.6, 4360, 5812], decay: 0.55, gain: 0.24, label: '금속 패링 2906Hz' },
    steel_slash: { freqs: [820, 1940, 3120], decay: 0.16, gain: 0.14, label: '검격 1940Hz' },
    wood_shield: { freqs: [360, 719.0, 1180], decay: 0.18, gain: 0.20, label: '목재 방패 719Hz' },
    stone_siege: { freqs: [110, 240, 490], decay: 0.32, gain: 0.26, label: '석재 충격 240Hz' },
    wave_burst:  { freqs: [220, 440, 880, 1760], decay: 0.48, gain: 0.20, label: '스펙트럼 파동참' },
    footstep:    { freqs: [190, 420], decay: 0.045, gain: 0.05, label: '지형 마찰음' },
  };
  const p = profiles[material] || profiles.steel_slash;
  const distCutoff = Math.max(450, 9000 * Math.exp(-distNorm * 2.2));
  const lpf = audioCtx.createBiquadFilter();
  lpf.type = 'lowpass';
  lpf.frequency.setValueAtTime(distCutoff, now);
  lpf.connect(audioCtx.destination);

  for (let i = 0; i < p.freqs.length; i++) {
    const osc = audioCtx.createOscillator();
    const g = audioCtx.createGain();
    osc.type = i === 0 ? 'triangle' : 'sine';
    osc.frequency.setValueAtTime(p.freqs[i] * (0.97 + Math.random() * 0.06), now);
    const amp = (p.gain * intensity) / (i + 1.2);
    g.gain.setValueAtTime(Math.max(0.0005, amp), now);
    g.gain.exponentialRampToValueAtTime(0.0001, now + p.decay / (1 + i * 0.3));
    osc.connect(g);
    g.connect(lpf);
    osc.start(now);
    osc.stop(now + p.decay + 0.04);
  }
  txtAudio.textContent = `WAVE AUDIO: ${p.label}`;
}

function updateSolarAudio(elevDeg) {
  if (!ambientFilter || !ambientGain || !audioCtx) return;
  const norm = Math.max(0, Math.min(1, (elevDeg + 5) / 75));
  ambientFilter.frequency.setTargetAtTime(240 + norm * 1600, audioCtx.currentTime, 0.1);
  ambientGain.gain.setTargetAtTime(audioEnabled ? 0.028 : 0.0, audioCtx.currentTime, 0.1);
}

// ---------------------------------------------------------------------------
// 2. Autonomous HD Asset Discovery + Live 4-Layer Map Mask Extraction
// ---------------------------------------------------------------------------
let discoveredAssets = { stages: [], portraits: [], videos: [] };
let stageImg = new Image();
let stageLoaded = false;
let stageVideo = null;
let useVideoStage = false;
let showCollisionOverlay = false;

// Elysia-forged RGBA character & enemy sprites (replaces flat circles!)
const entitySprites = {};
for (const key of ['hero', 'raider', 'shield', 'siege']) {
  const sp = new Image();
  sp.crossOrigin = 'anonymous';
  sp.src = `/api/hd-rpg/self-made/sprites/${key}.png`;
  entitySprites[key] = sp;
}

// 172x96 NavGrid (1 cell = 8x8 HD pixels)
const GW = 172;
const GH = 96;
let navLayer = new Uint8Array(GW * GH); // 0=sky, 1=water, 2=walkable, 3=solid
let overlayCanvas = document.createElement('canvas');
overlayCanvas.width = GW;
overlayCanvas.height = GH;
const overlayCtx = overlayCanvas.getContext('2d');

function extract4LayerNavMap(imgEl) {
  const tmp = document.createElement('canvas');
  tmp.width = GW;
  tmp.height = GH;
  const tctx = tmp.getContext('2d');
  tctx.drawImage(imgEl, 0, 0, GW, GH);
  const data = tctx.getImageData(0, 0, GW, GH).data;
  const ov = overlayCtx.createImageData(GW, GH);

  for (let y = 0; y < GH; y++) {
    const yn = y / GH;
    for (let x = 0; x < GW; x++) {
      const idx = y * GW + x;
      const p = idx * 4;
      const r = data[p] / 255;
      const g = data[p + 1] / 255;
      const b = data[p + 2] / 255;
      const luma = 0.299 * r + 0.587 * g + 0.114 * b;
      const blueDom = b - 0.5 * (r + g);

      // Horizontal gradient proxy
      const pR = Math.min(GW - 1, x + 1) * 4 + y * GW * 4;
      const lumaR = (0.299 * data[pR] + 0.587 * data[pR + 1] + 0.114 * data[pR + 2]) / 255;
      const edge = Math.abs(lumaR - luma);

      let layer = 2; // default walkable courtyard
      if (yn < 0.34) {
        layer = 0; // sky dome (non-walkable)
      } else if (blueDom > 0.08 && yn < 0.85 && edge < 0.09) {
        layer = 1; // deep water basin (non-walkable)
      } else if (edge > 0.14 && yn < 0.52) {
        layer = 3; // high architecture obstacle
      } else {
        layer = 2; // walkable arena
      }

      // Guarantee central playable courtyard corridor on every discovered HD stage
      const cx = (x / GW - 0.5) * 2;
      const cy = (y / GH - 0.68) * 2;
      if (cx * cx * 0.9 + cy * cy * 2.2 < 0.52) {
        layer = 2;
      }

      navLayer[idx] = layer;
      const colors = [
        [56, 189, 248, 85],  // sky
        [37, 99, 235, 110],  // water
        [52, 211, 153, 55],  // walkable
        [244, 63, 94, 115],  // solid
      ];
      const c = colors[layer];
      ov.data[p] = c[0];
      ov.data[p + 1] = c[1];
      ov.data[p + 2] = c[2];
      ov.data[p + 3] = c[3];
    }
  }
  overlayCtx.putImageData(ov, 0, 0);
}

function isWalkable(px, py) {
  const gx = Math.floor((px / W) * GW);
  const gy = Math.floor((py / H) * GH);
  if (gx < 3 || gx >= GW - 3 || gy < Math.floor(GH * 0.36) || gy >= GH - 3) return false;
  return navLayer[gy * GW + gx] === 2;
}

function setPortraitMood(mood) {
  const list = discoveredAssets.portraits || [];
  if (list.length === 0) return;
  const pick =
    list.find((p) => p.id.includes(mood) && p.is_4k) ||
    list.find((p) => p.id.includes(mood)) ||
    list[0];
  if (pick && elysiaPortrait.src !== location.origin + pick.url) {
    elysiaPortrait.src = pick.url;
  }
}

function loadStageByUrl(url, label) {
  useVideoStage = false;
  stageLoaded = false;
  const img = new Image();
  img.crossOrigin = 'anonymous';
  img.onload = () => {
    stageImg = img;
    stageLoaded = true;
    extract4LayerNavMap(img);
    txtElysiaLine.textContent = `HD 무대 로드: ${label} (${img.naturalWidth}×${img.naturalHeight})`;
    wakeTemporal(800, 60);
  };
  img.src = url;
}

async function discoverAndBootAssets() {
  try {
    const r = await fetch('/api/hd-rpg/discover-assets');
    const d = await r.json();
    discoveredAssets = d;
    selStage.innerHTML = '';
    for (const st of d.stages || []) {
      const opt = document.createElement('option');
      opt.value = st.url;
      opt.textContent = `HD 스테이지: ${st.label} (${st.width}×${st.height})`;
      selStage.appendChild(opt);
    }
    if (d.stages && d.stages.length > 0) {
      loadStageByUrl(d.stages[0].url, d.stages[0].label);
    }
    setPortraitMood('serene');
    txtElysiaLine.textContent = `자율 탐색 완료: HD무대 ${d.discovered.stages_count}개 · 4K초상 ${d.discovered.portraits_count}개 · 영상 ${d.discovered.videos_count}개`;
  } catch (_) {
    loadStageByUrl('/assets/elysia/aaa_world/harbor_day.jpg', 'harbor day');
  }
}

// ---------------------------------------------------------------------------
// 3. Game State: Player, Enemies, Projectiles, Particles, Combat Feel
// ---------------------------------------------------------------------------
const keys = {};
const mouse = { x: W * 0.55, y: H * 0.68 };

let solarElev = 58;
let autoDayCycle = false;
let pausedFold = false;
let bannerTimer = 0;
let hitstopUntil = 0;
let screenShake = 0;

// Temporal Scale-Rotor telemetry
let temporalImpactUntil = 0;
let temporalWakeUntil = performance.now() + 2000;
let fixed60Slots = 0;
let actualRenders = 0;
let currentTemporalOp = 'Merge(60Hz)';
let currentDtMs = 16.67;

// Unified Nervous System Closed-Loop State (ALL events -> Elysia -> Reverse World Staging!)
let lastJointSyncAt = 0;
let jointSyncInFlight = false;
let elysiaStaging = { aura_rgb: [56, 189, 248], aura_alpha: 0.0, ambient_filter_hz: 950, temporal_hint_hz: 60 };

function streamJointWorldEvent(audioHz, audioEnergy, speedMs, impactG, phrase = '', forceImmediate = false) {
  const now = performance.now();
  if (jointSyncInFlight) return;
  if (!forceImmediate && now - lastJointSyncAt < 1400) return;
  lastJointSyncAt = now;
  jointSyncInFlight = true;
  const curStageFile = (selStage.value || 'harbor_day.jpg').split('/').pop();
  fetch('/api/joint-world/observe-and-classify', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      image: curStageFile,
      x: player ? player.x / W : 0.5,
      y: player ? player.y / H : 0.65,
      audio_hz: audioHz,
      audio_energy: audioEnergy,
      speed_ms: speedMs,
      impact_g: impactG,
      phrase,
    }),
  })
    .then((r) => r.json())
    .then((d) => {
      const rep = d && d.report;
      if (!rep) return;
      if (rep.world_staging_recombination) {
        elysiaStaging = rep.world_staging_recombination;
        if (ambientFilter && audioCtx && audioEnabled) {
          ambientFilter.frequency.setTargetAtTime(elysiaStaging.ambient_filter_hz, audioCtx.currentTime, 0.15);
        }
        if (elysiaStaging.temporal_hint_hz >= 240) wakeTemporal(450, 240);
      }
      txtElysiaLine.textContent = `통합분류 ${rep.assigned_class} (${rep.total_self_classes}종) · 같음:[${(rep.where_same || []).join(',')}] 다름:[${(rep.where_different || []).join(',')}]`;
    })
    .catch(() => {})
    .finally(() => { jointSyncInFlight = false; });
}

function wakeTemporal(ms = 600, hz = 60) {
  const now = performance.now();
  temporalWakeUntil = Math.max(temporalWakeUntil, now + ms);
  if (hz >= 240) temporalImpactUntil = Math.max(temporalImpactUntil, now + ms);
}

function showBanner(text, ms = 750) {
  centerBanner.textContent = text;
  centerBanner.classList.add('show');
  bannerTimer = performance.now() + ms;
}

let player = null;
let enemies = [];
let slashes = [];
let particles = [];
let wave = 1;
let kills = 0;
let parries = 0;
let waveCooldown = 0;
let footstepTimer = 0;

function resetGame() {
  player = {
    x: W * 0.5,
    y: H * 0.68,
    vx: 0,
    vy: 0,
    angle: 0,
    hp: 100,
    maxHp: 100,
    skill: 100,
    combo: 0,
    attackCd: 0,
    dashCd: 0,
    dashTimer: 0,
    parryWindow: 0,
    parryCd: 0,
    invuln: 0,
    trail: [],
  };
  enemies = [];
  slashes = [];
  particles = [];
  wave = 1;
  kills = 0;
  parries = 0;
  waveCooldown = 0.6;
  setPortraitMood('serene');
  spawnWave(1);
  wakeTemporal(1200, 60);
}

function spawnWave(wNum) {
  const count = 3 + wNum * 2;
  const types = ['raider', 'shield', 'siege'];
  for (let i = 0; i < count; i++) {
    const t = i % 5 === 4 ? 'siege' : types[i % 2];
    // Pick a walkable spawn point around the perimeter of the arena
    let sx = W * (0.18 + Math.random() * 0.64);
    let sy = H * (0.50 + Math.random() * 0.36);
    for (let tries = 0; tries < 24; tries++) {
      const candX = W * (0.12 + Math.random() * 0.76);
      const candY = H * (0.44 + Math.random() * 0.44);
      if (isWalkable(candX, candY) && Math.hypot(candX - player.x, candY - player.y) > 220) {
        sx = candX;
        sy = candY;
        break;
      }
    }
    const spec = {
      raider: { hp: 48 + wNum * 8, speed: 155, radius: 18, reach: 64, windup: 0.52, dmg: 12, color: '#f97316', mat: 'steel_parry', label: '검사' },
      shield: { hp: 82 + wNum * 12, speed: 118, radius: 22, reach: 66, windup: 0.65, dmg: 15, color: '#eab308', mat: 'wood_shield', label: '방패병' },
      siege:  { hp: 145 + wNum * 20, speed: 88, radius: 28, reach: 95, windup: 0.85, dmg: 24, color: '#ef4444', mat: 'stone_siege', label: '공성거인' },
    }[t];
    enemies.push({
      type: t,
      x: sx,
      y: sy,
      vx: 0,
      vy: 0,
      angle: 0,
      hp: spec.hp,
      maxHp: spec.hp,
      speed: spec.speed,
      radius: spec.radius,
      reach: spec.reach,
      windupDuration: spec.windup,
      dmg: spec.dmg,
      color: spec.color,
      mat: spec.mat,
      label: spec.label,
      state: 'chase', // chase | windup | recover | staggered
      timer: 0,
      attackAngle: 0,
    });
  }
  showBanner(`WAVE ${wNum} · 적 ${count}기 출현`, 1200);
}

function spawnParticles(x, y, color, count = 14, speed = 220) {
  for (let i = 0; i < count; i++) {
    const a = Math.random() * Math.PI * 2;
    const sp = speed * (0.35 + Math.random() * 0.85);
    particles.push({
      x, y,
      vx: Math.cos(a) * sp,
      vy: Math.sin(a) * sp,
      life: 0.25 + Math.random() * 0.28,
      maxLife: 0.53,
      color,
      size: 2.5 + Math.random() * 3.5,
    });
  }
}

function triggerSlash() {
  if (pausedFold || player.attackCd > 0 || player.hp <= 0) return;
  wakeTemporal(500, 240);
  player.combo = (player.combo + 1) % 3;
  player.attackCd = player.combo === 2 ? 0.34 : 0.22;
  const arc = player.combo === 2 ? 2.1 : 1.35;
  const range = player.combo === 2 ? 118 : 96;
  const dmg = player.combo === 2 ? 34 : 22;

  slashes.push({
    x: player.x,
    y: player.y,
    angle: player.angle,
    arc,
    range,
    life: 0.16,
    maxLife: 0.16,
    color: player.combo === 2 ? '#fbbf24' : '#38bdf8',
  });
  playModalSound('steel_slash', player.combo === 2 ? 1.15 : 0.85, 0.1);
  streamJointWorldEvent(1940, 0.65, Math.hypot(player.vx, player.vy) / 30, player.combo === 2 ? 4.5 : 2.5, '검격', false);

  for (const e of enemies) {
    const dx = e.x - player.x;
    const dy = e.y - player.y;
    const dist = Math.hypot(dx, dy);
    if (dist <= range + e.radius) {
      let diff = Math.atan2(dy, dx) - player.angle;
      while (diff > Math.PI) diff -= Math.PI * 2;
      while (diff < -Math.PI) diff += Math.PI * 2;
      if (Math.abs(diff) <= arc * 0.62) {
        const mult = e.state === 'staggered' ? 2.0 : 1.0;
        e.hp -= dmg * mult;
        const nx = dx / Math.max(1, dist);
        const ny = dy / Math.max(1, dist);
        e.vx += nx * 240;
        e.vy += ny * 240;
        player.skill = Math.min(100, player.skill + 8);
        playModalSound(e.mat === 'steel_parry' ? 'steel_slash' : e.mat, 0.9, dist / W);
        spawnParticles(e.x, e.y, e.state === 'staggered' ? '#fbbf24' : '#7dd3fc', 12, 240);
        screenShake = Math.max(screenShake, player.combo === 2 ? 6 : 3);
      }
    }
  }
}

function triggerParry() {
  if (pausedFold || player.parryCd > 0 || player.hp <= 0) return;
  wakeTemporal(600, 240);
  player.parryWindow = 0.28; // generous tactile parry window
  player.parryCd = 0.42;
  slashes.push({
    x: player.x,
    y: player.y,
    angle: player.angle,
    arc: Math.PI * 2,
    range: 54,
    life: 0.24,
    maxLife: 0.24,
    color: '#fde047',
    isRing: true,
  });
}

function triggerDash() {
  if (pausedFold || player.dashCd > 0 || player.hp <= 0) return;
  wakeTemporal(450, 240);
  player.dashTimer = 0.18;
  player.dashCd = 0.65;
  player.invuln = 0.26;
  let mx = (keys.KeyD || keys.ArrowRight ? 1 : 0) - (keys.KeyA || keys.ArrowLeft ? 1 : 0);
  let my = (keys.KeyS || keys.ArrowDown ? 1 : 0) - (keys.KeyW || keys.ArrowUp ? 1 : 0);
  if (mx === 0 && my === 0) {
    mx = Math.cos(player.angle);
    my = Math.sin(player.angle);
  }
  const len = Math.hypot(mx, my) || 1;
  player.vx = (mx / len) * 620;
  player.vy = (my / len) * 620;
  playModalSound('footstep', 1.3, 0.1);
  streamJointWorldEvent(320, 0.4, 8.5, 1.0, '회피 대시', false);
}

function triggerWaveSkill() {
  if (pausedFold || player.skill < 100 || player.hp <= 0) return;
  wakeTemporal(900, 240);
  player.skill = 0;
  slashes.push({
    x: player.x,
    y: player.y,
    angle: 0,
    arc: Math.PI * 2,
    range: 240,
    life: 0.36,
    maxLife: 0.36,
    color: '#38bdf8',
    isRing: true,
  });
  playModalSound('wave_burst', 1.2, 0.05);
  streamJointWorldEvent(1760, 0.95, 6.0, 9.0, '스펙트럼 파동참', true);
  screenShake = 11;
  showBanner('SPECTRUM ROTOR BURST!', 700);
  for (const e of enemies) {
    const dx = e.x - player.x;
    const dy = e.y - player.y;
    const dist = Math.hypot(dx, dy);
    if (dist <= 245) {
      e.hp -= 55;
      e.state = 'staggered';
      e.timer = 1.6;
      e.vx += (dx / Math.max(1, dist)) * 380;
      e.vy += (dy / Math.max(1, dist)) * 380;
      spawnParticles(e.x, e.y, '#38bdf8', 18, 300);
    }
  }
}

// ---------------------------------------------------------------------------
// 4. Simulation Sub-Step (runs at 60Hz normally, 240Hz = 4x substeps on Impact/Parry!)
// ---------------------------------------------------------------------------
function stepPhysics(dt) {
  if (player.hp <= 0) return;

  if (autoDayCycle) {
    solarElev -= dt * 3.2;
    if (solarElev < -5) solarElev = 70;
    sliderSolar.value = Math.round(solarElev);
    valSolar.textContent = `${Math.round(solarElev)}°`;
    updateSolarAudio(solarElev);
  }

  player.attackCd = Math.max(0, player.attackCd - dt);
  player.dashCd = Math.max(0, player.dashCd - dt);
  player.dashTimer = Math.max(0, player.dashTimer - dt);
  player.parryWindow = Math.max(0, player.parryWindow - dt);
  player.parryCd = Math.max(0, player.parryCd - dt);
  player.invuln = Math.max(0, player.invuln - dt);
  player.skill = Math.min(100, player.skill + dt * 5.5);

  // Aim toward cursor
  player.angle = Math.atan2(mouse.y - player.y, mouse.x - player.x);

  // Movement
  if (player.dashTimer <= 0) {
    const mx = (keys.KeyD || keys.ArrowRight ? 1 : 0) - (keys.KeyA || keys.ArrowLeft ? 1 : 0);
    const my = (keys.KeyS || keys.ArrowDown ? 1 : 0) - (keys.KeyW || keys.ArrowUp ? 1 : 0);
    const len = Math.hypot(mx, my);
    const moveSpeed = 265;
    if (len > 0) {
      player.vx = (mx / len) * moveSpeed;
      player.vy = (my / len) * moveSpeed;
      footstepTimer -= dt;
      if (footstepTimer <= 0) {
        footstepTimer = 0.28;
        playModalSound('footstep', 0.65, 0.1);
      }
    } else {
      player.vx *= Math.pow(0.001, dt);
      player.vy *= Math.pow(0.001, dt);
    }
  } else {
    player.trail.push({ x: player.x, y: player.y, life: 0.2 });
  }

  // Apply terrain collision (4-layer walkable check)
  const nx = player.x + player.vx * dt;
  const ny = player.y + player.vy * dt;
  if (isWalkable(nx, player.y)) player.x = nx;
  if (isWalkable(player.x, ny)) player.y = ny;

  for (let i = player.trail.length - 1; i >= 0; i--) {
    player.trail[i].life -= dt;
    if (player.trail[i].life <= 0) player.trail.splice(i, 1);
  }

  // Enemies AI & Telegraph -> Constrained Trajectory Interference Parry!
  for (let i = enemies.length - 1; i >= 0; i--) {
    const e = enemies[i];
    if (e.hp <= 0) {
      kills += 1;
      spawnParticles(e.x, e.y, e.color, 20, 260);
      enemies.splice(i, 1);
      continue;
    }
    const dx = player.x - e.x;
    const dy = player.y - e.y;
    const dist = Math.hypot(dx, dy);
    e.angle = Math.atan2(dy, dx);

    // Decay knockback
    e.vx *= Math.pow(0.01, dt);
    e.vy *= Math.pow(0.01, dt);

    if (e.state === 'staggered') {
      e.timer -= dt;
      if (e.timer <= 0) e.state = 'chase';
    } else if (e.state === 'chase') {
      if (dist <= e.reach * 0.92) {
        e.state = 'windup';
        e.timer = e.windupDuration;
        e.attackAngle = e.angle;
      } else {
        const mx = (dx / Math.max(1, dist)) * e.speed;
        const my = (dy / Math.max(1, dist)) * e.speed;
        e.vx += (mx - e.vx) * Math.min(1, dt * 6);
        e.vy += (my - e.vy) * Math.min(1, dt * 6);
      }
    } else if (e.state === 'windup') {
      e.timer -= dt;
      if (e.timer <= 0) {
        // Strike lands! Check P2 Constrained Trajectory Interference (Parry vs Hit)
        if (dist <= e.reach + 24) {
          if (player.parryWindow > 0) {
            // PERFECT PARRY!! -> 240Hz Re-expand + Hitstop + Poise Break!
            parries += 1;
            e.state = 'staggered';
            e.timer = 2.4;
            e.hp -= 18;
            e.vx = -(dx / Math.max(1, dist)) * 420;
            e.vy = -(dy / Math.max(1, dist)) * 420;
            player.skill = Math.min(100, player.skill + 35);
            player.invuln = 0.4;
            hitstopUntil = performance.now() + 95;
            screenShake = 10;
            wakeTemporal(900, 240);
            playModalSound('steel_parry', 1.35, 0.05);
            spawnParticles(player.x + Math.cos(e.angle) * 20, player.y + Math.sin(e.angle) * 20, '#fde047', 26, 360);
            slashes.push({ x: player.x, y: player.y, angle: 0, arc: Math.PI * 2, range: 135, life: 0.28, maxLife: 0.28, color: '#fde047', isRing: true });
            showBanner('PERFECT PARRY · 240Hz POISE BREAK!', 850);
            setPortraitMood('warm_smile');
            streamJointWorldEvent(2906.6, 0.95, 9.2, 8.5, solarElev < 15 ? '야간 금속 패링' : '금속 패링', true);
          } else if (player.invuln <= 0) {
            player.hp = Math.max(0, player.hp - e.dmg);
            player.invuln = 0.48;
            screenShake = 9;
            wakeTemporal(600, 240);
            playModalSound(e.mat, 1.1, 0.05);
            spawnParticles(player.x, player.y, '#fb7185', 16, 250);
            setPortraitMood('hurt_pout');
            streamJointWorldEvent(e.mat === 'wood_shield' ? 719 : 240, 0.85, 4.0, 7.2, '피격 충격', true);
            txtElysiaLine.textContent = `피격 (-${e.dmg} HP)! 붉은 예고선이 차오를 때 우클릭/K로 패링하세요.`;
            if (player.hp <= 0) {
              showBanner('전투 불능 — 재시작 버튼을 누르세요', 6000);
            }
          }
        }
        if (e.state !== 'staggered') {
          e.state = 'recover';
          e.timer = 0.55;
        }
      }
    } else if (e.state === 'recover') {
      e.timer -= dt;
      if (e.timer <= 0) e.state = 'chase';
    }

    const ex = e.x + e.vx * dt;
    const ey = e.y + e.vy * dt;
    if (isWalkable(ex, e.y)) e.x = ex;
    if (isWalkable(e.x, ey)) e.y = ey;
  }

  // Next Wave
  if (enemies.length === 0) {
    waveCooldown -= dt;
    if (waveCooldown <= 0) {
      wave += 1;
      player.hp = Math.min(player.maxHp, player.hp + 25);
      spawnWave(wave);
      waveCooldown = 1.4;
      setPortraitMood('playful');
      txtElysiaLine.textContent = `WAVE ${wave} 돌입! HP +25 회복되었습니다.`;
    }
  }

  for (let i = slashes.length - 1; i >= 0; i--) {
    slashes[i].life -= dt;
    if (slashes[i].life <= 0) slashes.splice(i, 1);
  }
  for (let i = particles.length - 1; i >= 0; i--) {
    const p = particles[i];
    p.x += p.vx * dt;
    p.y += p.vy * dt;
    p.vx *= Math.pow(0.05, dt);
    p.vy *= Math.pow(0.05, dt);
    p.life -= dt;
    if (p.life <= 0) particles.splice(i, 1);
  }
  screenShake *= Math.pow(0.0005, dt);
}

// ---------------------------------------------------------------------------
// 5. Native HD 1376x768 Renderer + S4 Spectral Optical Atmosphere & Dynamic Torch
// ---------------------------------------------------------------------------
function applyGraphicsScaleTier(tier) {
  const map = {
    hd: { w: 1376, h: 768, label: 'Native HD 1376×768' },
    fhd: { w: 1920, h: 1080, label: 'FHD 1920×1080 (Scale-Rotor)' },
    '4k': { w: 3840, h: 2160, label: '4K UHD 3840×2160 (Scale-Rotor)' },
  };
  const cfg = map[tier] || map.hd;
  renderScaleTier = tier;
  backingW = cfg.w;
  backingH = cfg.h;
  canvas.width = backingW;
  canvas.height = backingH;
  if (resBadge) resBadge.textContent = `${cfg.label} · 자율 에셋 탐색/생성`;
  const firstResLine = document.querySelector('#telemetryBox div');
  if (firstResLine) firstResLine.textContent = `RES: ${backingW}×${backingH} (${tier.toUpperCase()})`;
  wakeTemporal(600, 60);
}

function renderScene() {
  ctx.save();
  ctx.setTransform(backingW / W, 0, 0, backingH / H, 0, 0);
  if (screenShake > 0.4) {
    ctx.translate((Math.random() - 0.5) * screenShake * 2, (Math.random() - 0.5) * screenShake * 2);
  }

  // 1. Native HD Stage Background (ZERO downsampling!)
  if (useVideoStage && stageVideo && stageVideo.readyState >= 2) {
    ctx.drawImage(stageVideo, 0, 0, W, H);
  } else if (stageLoaded) {
    ctx.drawImage(stageImg, 0, 0, W, H);
  } else {
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, W, H);
  }

  // 2. Section 32 Spectral Optical Rotor (Solar Elevation S4 Atmospheric Tint)
  if (solarElev < 22) {
    if (solarElev < 2) {
      // Blue-hour twilight / Night Purkinje
      const nightAmt = Math.min(0.68, (2 - solarElev) / 10 * 0.48 + 0.22);
      ctx.fillStyle = `rgba(8, 18, 46, ${nightAmt.toFixed(3)})`;
      ctx.fillRect(0, 0, W, H);
      txtOptics.textContent = `OPTICS S4: ${Math.round(solarElev)}° 야간 Purkinje`;
    } else {
      // Golden Sunset (Rayleigh short-wavelength extinction)
      const sunsetAmt = (22 - solarElev) / 20;
      ctx.fillStyle = `rgba(245, 115, 22, ${(sunsetAmt * 0.28).toFixed(3)})`;
      ctx.fillRect(0, 0, W, H);
      txtOptics.textContent = `OPTICS S4: ${Math.round(solarElev)}° 황금 노을 Rayleigh`;
    }
  } else {
    txtOptics.textContent = `OPTICS S4: ${Math.round(solarElev)}° 주간 LMS`;
  }

  // 3. Optional 4-Layer Physical Terrain Collision Overlay
  if (showCollisionOverlay) {
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(overlayCanvas, 0, 0, W, H);
    ctx.imageSmoothingEnabled = true;
  }

  // 4. Dynamic Night/Sunset Radial Torch & Sword Aura around Hero
  if (solarElev < 24) {
    const glowStr = Math.min(0.45, (24 - solarElev) / 28 * 0.45);
    const grad = ctx.createRadialGradient(player.x, player.y, 16, player.x, player.y, 260);
    grad.addColorStop(0, `rgba(253, 224, 71, ${glowStr.toFixed(3)})`);
    grad.addColorStop(0.5, `rgba(56, 189, 248, ${(glowStr * 0.35).toFixed(3)})`);
    grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.globalCompositeOperation = 'lighter';
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, W, H);
    ctx.globalCompositeOperation = 'source-over';
  }

  // 4b. Elysia Closed-Loop Reverse Staging Optical Aura (modulated by her live self-taxonomy!)
  if (elysiaStaging && elysiaStaging.aura_alpha > 0.01) {
    const [ar, ag, ab] = elysiaStaging.aura_rgb;
    const gAura = ctx.createRadialGradient(player.x, player.y, 18, player.x, player.y, 340);
    gAura.addColorStop(0, `rgba(${ar}, ${ag}, ${ab}, ${elysiaStaging.aura_alpha.toFixed(3)})`);
    gAura.addColorStop(1, 'rgba(0, 0, 0, 0)');
    ctx.globalCompositeOperation = 'lighter';
    ctx.fillStyle = gAura;
    ctx.fillRect(0, 0, W, H);
    ctx.globalCompositeOperation = 'source-over';
  }

  // 5. Dash Afterimages
  for (const t of player.trail) {
    ctx.fillStyle = `rgba(56, 189, 248, ${(t.life * 2.5).toFixed(2)})`;
    ctx.beginPath();
    ctx.arc(t.x, t.y, 16, 0, Math.PI * 2);
    ctx.fill();
  }

  // 6. Enemies + Attack Telegraph Arcs
  for (const e of enemies) {
    // Ground contact shadow
    ctx.fillStyle = 'rgba(0, 0, 0, 0.42)';
    ctx.beginPath();
    ctx.ellipse(e.x, e.y + e.radius * 0.72, e.radius * 1.15, e.radius * 0.5, 0, 0, Math.PI * 2);
    ctx.fill();

    // Attack Windup Telegraph (Crucial for tactile Parry!)
    if (e.state === 'windup') {
      const prog = 1 - Math.max(0, e.timer / e.windupDuration);
      ctx.fillStyle = `rgba(239, 68, 68, ${(0.18 + prog * 0.36).toFixed(2)})`;
      ctx.beginPath();
      ctx.moveTo(e.x, e.y);
      ctx.arc(e.x, e.y, e.reach * (0.45 + prog * 0.55), e.attackAngle - 0.58, e.attackAngle + 0.58);
      ctx.closePath();
      ctx.fill();
      ctx.strokeStyle = prog > 0.7 ? '#fde047' : '#fb7185';
      ctx.lineWidth = prog > 0.7 ? 3 : 1.5;
      ctx.stroke();
    }

    // Body (Elysia-forged RGBA Sprite if loaded, fallback circle)
    const eSprite = entitySprites[e.type];
    if (eSprite && eSprite.complete && eSprite.naturalWidth > 0) {
      ctx.save();
      ctx.translate(e.x, e.y);
      ctx.rotate(e.angle);
      const sz = e.radius * 2.55;
      if (e.state === 'staggered') ctx.filter = 'brightness(1.45) sepia(0.8)';
      ctx.drawImage(eSprite, -sz / 2, -sz / 2, sz, sz);
      ctx.restore();
    } else {
      ctx.fillStyle = e.state === 'staggered' ? '#fde047' : e.color;
      ctx.beginPath();
      ctx.arc(e.x, e.y, e.radius, 0, Math.PI * 2);
      ctx.fill();
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = '#0f172a';
      ctx.stroke();
    }

    // Weapon direction indicator
    ctx.strokeStyle = '#f8fafc';
    ctx.lineWidth = 3.5;
    ctx.beginPath();
    ctx.moveTo(e.x, e.y);
    ctx.lineTo(e.x + Math.cos(e.angle) * (e.radius + 14), e.y + Math.sin(e.angle) * (e.radius + 14));
    ctx.stroke();

    // HP Bar
    const bw = 42;
    ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
    ctx.fillRect(e.x - bw / 2, e.y - e.radius - 14, bw, 5);
    ctx.fillStyle = e.state === 'staggered' ? '#fde047' : '#ef4444';
    ctx.fillRect(e.x - bw / 2, e.y - e.radius - 14, bw * Math.max(0, e.hp / e.maxHp), 5);
  }

  // 7. Hero (Elysia Guardian)
  ctx.fillStyle = 'rgba(0, 0, 0, 0.48)';
  ctx.beginPath();
  ctx.ellipse(player.x, player.y + 16, 22, 10, 0, 0, Math.PI * 2);
  ctx.fill();

  if (player.parryWindow > 0) {
    ctx.strokeStyle = '#fde047';
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.arc(player.x, player.y, 32, 0, Math.PI * 2);
    ctx.stroke();
  }

  const hSprite = entitySprites.hero;
  if (hSprite && hSprite.complete && hSprite.naturalWidth > 0) {
    ctx.save();
    ctx.translate(player.x, player.y);
    ctx.rotate(player.angle);
    if (player.invuln > 0) ctx.filter = 'brightness(1.4)';
    ctx.drawImage(hSprite, -26, -26, 52, 52);
    ctx.restore();
  } else {
    ctx.fillStyle = player.invuln > 0 ? '#7dd3fc' : '#e0f2fe';
    ctx.beginPath();
    ctx.arc(player.x, player.y, 18, 0, Math.PI * 2);
    ctx.fill();
    ctx.lineWidth = 3;
    ctx.strokeStyle = '#0284c7';
    ctx.stroke();
  }

  // Hero Spectral Blade
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 4.5;
  ctx.beginPath();
  ctx.moveTo(player.x, player.y);
  ctx.lineTo(player.x + Math.cos(player.angle) * 34, player.y + Math.sin(player.angle) * 34);
  ctx.stroke();

  // 8. Slash Arcs & Shockwave Rings
  for (const s of slashes) {
    const alpha = Math.max(0, s.life / s.maxLife);
    ctx.save();
    ctx.globalAlpha = alpha;
    if (s.isRing) {
      const rNow = s.range * (1.15 - alpha * 0.45);
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 5 * alpha + 1.5;
      ctx.beginPath();
      ctx.arc(s.x, s.y, rNow, 0, Math.PI * 2);
      ctx.stroke();
    } else {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 14 * alpha + 3;
      ctx.beginPath();
      ctx.arc(s.x, s.y, s.range * 0.82, s.angle - s.arc * 0.5, s.angle + s.arc * 0.5);
      ctx.stroke();
    }
    ctx.restore();
  }

  // 9. Particles
  for (const p of particles) {
    ctx.globalAlpha = Math.max(0, p.life / p.maxLife);
    ctx.fillStyle = p.color;
    ctx.beginPath();
    ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.globalAlpha = 1;
  ctx.restore();
}

// ---------------------------------------------------------------------------
// 6. Main Loop with Live Adaptive Temporal Scale-Rotor (0Hz / 60Hz / 240Hz)
// ---------------------------------------------------------------------------
let lastFrameAt = performance.now();
let lastHudAt = 0;

function mainLoop(now) {
  fixed60Slots += 1;
  const rawDt = Math.min(0.05, (now - lastFrameAt) / 1000);
  lastFrameAt = now;

  if (bannerTimer > 0 && now > bannerTimer) {
    centerBanner.classList.remove('show');
    bannerTimer = 0;
  }

  if (pausedFold) {
    // 0 Hz Static Ice Fold -> ZERO GPU canvas redraws!
    currentTemporalOp = 'Fold(0Hz StaticIce)';
    currentDtMs = 0;
  } else {
    const isImpactROI = now < temporalImpactUntil;
    const substeps = isImpactROI ? 4 : 1; // 240Hz local Re-expand (4x 4.17ms) vs 60Hz (16.67ms)
    currentTemporalOp = isImpactROI ? 'Re-expand(240Hz ROI)' : 'Merge(60Hz Active)';
    currentDtMs = isImpactROI ? 4.17 : 16.67;

    if (now >= hitstopUntil) {
      const subDt = rawDt / substeps;
      for (let s = 0; s < substeps; s++) stepPhysics(subDt);
    }
    actualRenders += 1;
    renderScene();
  }

  if (now - lastHudAt > 100) {
    lastHudAt = now;
    barHp.style.width = `${Math.max(0, (player.hp / player.maxHp) * 100)}%`;
    barSkill.style.width = `${Math.max(0, player.skill)}%`;
    txtHp.textContent = `HP ${Math.ceil(player.hp)}/${player.maxHp}`;
    txtWave.textContent = `WAVE ${wave}`;
    txtScore.textContent = `처치 ${kills} · 패링 ${parries}`;
    const savedPct = fixed60Slots > 0 ? Math.max(0, (1 - actualRenders / fixed60Slots) * 100) : 0;
    txtTemporal.textContent = `TIME ROTOR: ${currentTemporalOp} · dt ${currentDtMs}ms · GPU절감 ${savedPct.toFixed(1)}%`;
    // Continuous ambient/walking nervous-system observation (never limited to parry!)
    if (!pausedFold && stageLoaded) {
      const sp = Math.hypot(player.vx, player.vy) / 30.0;
      const ambHz = solarElev < 15 ? 280 : 480;
      streamJointWorldEvent(ambHz, sp > 1.0 ? 0.32 : 0.15, sp, 0.05, sp > 1.0 ? '이동 탐색' : '정적 관측', false);
    }
  }

  requestAnimationFrame(mainLoop);
}

// ---------------------------------------------------------------------------
// 7. Input & UI Wiring
// ---------------------------------------------------------------------------
window.addEventListener('keydown', (e) => {
  keys[e.code] = true;
  if (e.code === 'Space' || e.code === 'ShiftLeft') { e.preventDefault(); triggerDash(); }
  if (e.code === 'KeyJ') triggerSlash();
  if (e.code === 'KeyK') triggerParry();
  if (e.code === 'KeyQ') triggerWaveSkill();
});
window.addEventListener('keyup', (e) => { keys[e.code] = false; });

canvas.addEventListener('mousemove', (e) => {
  const rect = canvas.getBoundingClientRect();
  mouse.x = ((e.clientX - rect.left) / rect.width) * W;
  mouse.y = ((e.clientY - rect.top) / rect.height) * H;
});
canvas.addEventListener('mousedown', (e) => {
  ensureAudio();
  if (e.button === 0) triggerSlash();
  if (e.button === 2) triggerParry();
});
canvas.addEventListener('contextmenu', (e) => e.preventDefault());

selStage.addEventListener('change', () => {
  const opt = selStage.options[selStage.selectedIndex];
  loadStageByUrl(selStage.value, opt ? opt.textContent : 'stage');
});
if (selScale) {
  selScale.addEventListener('change', () => {
    applyGraphicsScaleTier(selScale.value);
    txtElysiaLine.textContent = `그래픽 스케일 전환: ${backingW}×${backingH} (${renderScaleTier.toUpperCase()})`;
  });
}
if (btnElysiaGenWorld) {
  btnElysiaGenWorld.addEventListener('click', async () => {
    const intent = inputWorldIntent ? inputWorldIntent.value.trim() : '';
    btnElysiaGenWorld.disabled = true;
    btnElysiaGenWorld.textContent = `엘리시아 ${renderScaleTier.toUpperCase()} 생성 중…`;
    txtElysiaLine.textContent = `엘리시아가 인지 스케일로터로 새 ${renderScaleTier.toUpperCase()} 월드를 스스로 생성 중…`;
    showBanner(`ELYSIA GENERATING ${renderScaleTier.toUpperCase()} WORLD…`, 3500);
    try {
      const r = await fetch('/api/hd-rpg/elysia-generate-world', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ target_scale: renderScaleTier, intent }),
      });
      const d = await r.json();
      const rep = d && d.report;
      if (rep && rep.url) {
        const opt = document.createElement('option');
        opt.value = rep.url;
        opt.textContent = `${rep.stage_title} (${rep.resolution}, ${rep.file_kb}KB)`;
        selStage.insertBefore(opt, selStage.firstChild);
        selStage.value = rep.url;
        if (typeof rep.derived_solar_elev === 'number') {
          solarElev = rep.derived_solar_elev;
          sliderSolar.value = solarElev;
          valSolar.textContent = `${solarElev}°`;
          updateSolarAudio(solarElev);
        }
        loadStageByUrl(rep.url, rep.stage_title);
        setPortraitMood('warm_smile');
        showBanner(`새 ${rep.scale_tier} 월드 생성 완료 (${rep.generation_ms}ms)`, 1800);
        txtElysiaLine.textContent = `엘리시아 자율 생성: ${rep.structure_donor} × ${rep.atmosphere_donor} (${rep.resolution}, 태양 ${rep.derived_solar_elev}°)`;
      } else {
        txtElysiaLine.textContent = '월드 생성 응답 오류';
      }
    } catch (_) {
      txtElysiaLine.textContent = '엘리시아 월드 생성 호출 실패';
    } finally {
      btnElysiaGenWorld.disabled = false;
      btnElysiaGenWorld.textContent = '엘리시아 자율 월드 생성';
    }
  });
}
sliderSolar.addEventListener('input', () => {
  solarElev = Number(sliderSolar.value);
  valSolar.textContent = `${solarElev}°`;
  updateSolarAudio(solarElev);
  streamJointWorldEvent(solarElev < 15 ? 240 : 620, 0.28, 0.5, 0.0, `태양고도 ${solarElev}도`, false);
});
btnAutoDay.addEventListener('click', () => {
  autoDayCycle = !autoDayCycle;
  btnAutoDay.textContent = autoDayCycle ? '주야순환: 켬' : '주야순환: 끔';
  btnAutoDay.classList.toggle('active', autoDayCycle);
});
btnAudio.addEventListener('click', () => {
  audioEnabled = !audioEnabled;
  if (audioEnabled) ensureAudio();
  updateSolarAudio(solarElev);
  btnAudio.textContent = audioEnabled ? '파동음향: 켬' : '파동음향: 끔';
  btnAudio.classList.toggle('active', audioEnabled);
});
btnCollisionOverlay.addEventListener('click', () => {
  showCollisionOverlay = !showCollisionOverlay;
  btnCollisionOverlay.classList.toggle('active', showCollisionOverlay);
});
btnPauseFold.addEventListener('click', () => {
  pausedFold = !pausedFold;
  btnPauseFold.textContent = pausedFold ? '재개(60~240Hz)' : '일시정지(0Hz Fold)';
  btnPauseFold.classList.toggle('active', pausedFold);
});
btnLoadVideo.addEventListener('click', () => videoInput.click());
videoInput.addEventListener('change', () => {
  const file = videoInput.files && videoInput.files[0];
  if (!file) return;
  if (!stageVideo) {
    stageVideo = document.createElement('video');
    stageVideo.loop = true;
    stageVideo.muted = true;
    stageVideo.playsInline = true;
  }
  stageVideo.src = URL.createObjectURL(file);
  stageVideo.play().then(() => {
    useVideoStage = true;
    txtElysiaLine.textContent = `HD 동영상 배경 투입 완료: ${file.name}`;
  }).catch(() => {});
});
btnRestart.addEventListener('click', resetGame);

// Boot
resetGame();
discoverAndBootAssets();
requestAnimationFrame(mainLoop);
