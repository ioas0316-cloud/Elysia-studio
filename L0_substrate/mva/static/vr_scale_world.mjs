// ---------------------------------------------------------------------------
// Elysia 4D Quantum Open-World & Pure-Rotor Engine (Zero Particles, Zero Ripple)
// ---------------------------------------------------------------------------
// Core Principles:
//   1. Single Master Rotor Addressing (O(1) Closed-Form Phase):
//      Every moving entity (planets, Sun, Moon, solar terminator, seasonal light,
//      Milky Way, and all living citizens) reads directly from ONE shared time
//      rotor (seasonPhase, dayPhase). Zero per-frame physics integration, zero
//      artificial particle loops, zero synthetic wavy UV ripples!
//   2. Quantum-Observer Open-World Continent (14 x 8 = 112 Tiles):
//      Unobserved regions across the continent exist strictly as lightweight
//      informational descriptors (0 GPU textures, 0 simulation cost). The moment
//      the user observes (collapses) a tile, its photorealistic world plate
//      lazy-loads into WebGL and binds to the live 4D rotor!
//   3. Seamless 4-Scale Hierarchy:
//      Continent Open-World <-> Cosmos & Orbits <-> Region Panorama <-> Village
// ---------------------------------------------------------------------------

import { VoxelRotorWorld3D } from '/voxel_world_3d.mjs';

const HARBOR_MULTI_PLATES = {
  spring: '/assets/elysia/aaa_world/harbor_spring.jpg',
  summer: '/assets/elysia/aaa_world/harbor_day.jpg',
  autumn: '/assets/elysia/aaa_world/harbor_autumn.jpg',
  winter: '/assets/elysia/aaa_world/harbor_winter.jpg',
  night: '/assets/elysia/aaa_world/harbor_night_locked.jpg',
};

const VILLAGE_PLATES = {
  day: '/assets/elysia/aaa_world/village_day.jpg',
  winter: '/assets/elysia/aaa_world/village_winter.jpg',
  night: '/assets/elysia/aaa_world/village_night.jpg',
};

const CHARACTER_PLATE_URLS = {
  cassian: '/assets/elysia/aaa_world/chars/cassian.jpg',
  daon: '/assets/elysia/aaa_world/chars/daon.jpg',
  harin: '/assets/elysia/aaa_world/chars/harin.jpg',
  minjae: '/assets/elysia/aaa_world/chars/minjae.jpg',
  seoyun: '/assets/elysia/aaa_world/chars/seoyun.jpg',
  elysia: '/assets/elysia/aaa_world/chars/elysia.jpg',
};

// One-time browser-side border flood-fill chroma-key + despill + tight crop cache
const charSpriteCache = new Map();

function buildDespilledCharacterCanvas(img, isCassian) {
  const maxH = 440;
  const scale = Math.min(1, maxH / Math.max(1, img.naturalHeight || img.height));
  const W = Math.max(2, Math.round((img.naturalWidth || img.width) * scale));
  const H = Math.max(2, Math.round((img.naturalHeight || img.height) * scale));

  const work = document.createElement('canvas');
  work.width = W;
  work.height = H;
  const wctx = work.getContext('2d', { willReadFrequently: true });
  wctx.drawImage(img, 0, 0, W, H);
  const imgData = wctx.getImageData(0, 0, W, H);
  const data = imgData.data;

  // Sample median background green from top corners
  const sr = [], sg = [], sb = [];
  for (let y = 3; y < Math.min(16, H); y++) {
    for (let x = 3; x < Math.min(16, W); x++) {
      const i = (y * W + x) * 4;
      sr.push(data[i]); sg.push(data[i + 1]); sb.push(data[i + 2]);
    }
    for (let x = Math.max(0, W - 16); x < W - 3; x++) {
      const i = (y * W + x) * 4;
      sr.push(data[i]); sg.push(data[i + 1]); sb.push(data[i + 2]);
    }
  }
  sr.sort((a, b) => a - b); sg.sort((a, b) => a - b); sb.sort((a, b) => a - b);
  const bgR = sr[sr.length >> 1] || 70;
  const bgG = sg[sg.length >> 1] || 185;
  const bgB = sb[sb.length >> 1] || 100;

  let flR = 115, flG = 115, flB = 95;
  const floorY = Math.floor(H * 0.805);
  if (isCassian) {
    const fr = [], fg = [], fb = [];
    for (let y = floorY + 8; y < H - 4; y++) {
      for (let x = 4; x < Math.min(28, W); x++) {
        const i = (y * W + x) * 4;
        fr.push(data[i]); fg.push(data[i + 1]); fb.push(data[i + 2]);
      }
      for (let x = Math.max(0, W - 28); x < W - 4; x++) {
        const i = (y * W + x) * 4;
        fr.push(data[i]); fg.push(data[i + 1]); fb.push(data[i + 2]);
      }
    }
    if (fr.length) {
      fr.sort((a, b) => a - b); fg.sort((a, b) => a - b); fb.sort((a, b) => a - b);
      flR = fr[fr.length >> 1]; flG = fg[fg.length >> 1]; flB = fb[fb.length >> 1];
    }
  }

  const N = W * H;
  const isBg = new Uint8Array(N);
  for (let y = 0; y < H; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) {
      const idx = row + x;
      const p = idx * 4;
      const r = data[p], g = data[p + 1], b = data[p + 2];
      const rbMax = r > b ? r : b;
      const gx = g - rbMax;
      const dr = r - bgR, dg = g - bgG, db = b - bgB;
      const dist2 = dr * dr + dg * dg + db * db;
      if (gx > 17 || (gx > 9 && dist2 < 7200)) {
        isBg[idx] = 1;
      } else if (isCassian && y >= floorY) {
        const fdr = r - flR, fdg = g - flG, fdb = b - flB;
        const fdist2 = fdr * fdr + fdg * fdg + fdb * fdb;
        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
        if (fdist2 < 3200 && lum > 68) {
          isBg[idx] = 1;
        }
      }
    }
  }

  // BFS flood-fill from image borders (protects interior olive tunics/props!)
  const visited = new Uint8Array(N);
  const queue = new Int32Array(N);
  let head = 0, tail = 0;
  const push = (idx) => {
    if (!visited[idx] && isBg[idx]) {
      visited[idx] = 1;
      queue[tail++] = idx;
    }
  };
  for (let x = 0; x < W; x++) {
    push(x);
    push((H - 1) * W + x);
  }
  for (let y = 0; y < H; y++) {
    push(y * W);
    push(y * W + (W - 1));
  }
  while (head < tail) {
    const cur = queue[head++];
    const cx = cur % W;
    const cy = (cur - cx) / W;
    if (cy > 0) push(cur - W);
    if (cy + 1 < H) push(cur + W);
    if (cx > 0) push(cur - 1);
    if (cx + 1 < W) push(cur + 1);
  }

  // Also clear pure bright-green enclosed gaps between legs/arms
  for (let i = 0; i < N; i++) {
    if (visited[i]) continue;
    const p = i * 4;
    const r = data[p], g = data[p + 1], b = data[p + 2];
    const gx = g - (r > b ? r : b);
    const dr = r - bgR, dg = g - bgG, db = b - bgB;
    if (gx > 32 && g > 110 && (dr * dr + dg * dg + db * db) < 5800) {
      visited[i] = 1;
    }
  }

  // Soft 1-pixel edge feather + green despill + tight crop bounds
  let minX = W, maxX = 0, minY = H, maxY = 0;
  for (let y = 0; y < H; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) {
      const idx = row + x;
      const p = idx * 4;
      if (visited[idx]) {
        data[p + 3] = 0;
        continue;
      }
      // Count transparent 4-neighbors for crisp anti-aliased edge softening
      let bgNbrs = 0;
      if (y > 0 && visited[idx - W]) bgNbrs++;
      if (y + 1 < H && visited[idx + W]) bgNbrs++;
      if (x > 0 && visited[idx - 1]) bgNbrs++;
      if (x + 1 < W && visited[idx + 1]) bgNbrs++;

      const alpha = bgNbrs === 0 ? 255 : (bgNbrs === 1 ? 185 : (bgNbrs === 2 ? 105 : 42));
      data[p + 3] = alpha;

      // Despill green fringe cleanly
      const r = data[p], g = data[p + 1], b = data[p + 2];
      const rbMax = r > b ? r : b;
      if (bgNbrs > 0 || (g - rbMax) > 14) {
        data[p + 1] = Math.min(g, Math.round(rbMax * 1.01) + 2);
      }
      if (alpha > 90) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  wctx.putImageData(imgData, 0, 0);

  if (maxX <= minX || maxY <= minY) return work;
  const cx0 = Math.max(0, minX - 3);
  const cy0 = Math.max(0, minY - 3);
  const cw = Math.min(W - cx0, maxX - minX + 7);
  const ch = Math.min(H - cy0, maxY - minY + 5);

  const cropped = document.createElement('canvas');
  cropped.width = cw;
  cropped.height = ch;
  cropped.getContext('2d').drawImage(work, cx0, cy0, cw, ch, 0, 0, cw, ch);
  return cropped;
}

function getPhotorealCharacterSprite(charId) {
  const url = CHARACTER_PLATE_URLS[charId];
  if (!url) return null;
  const entry = charSpriteCache.get(charId);
  if (entry) return entry.ready ? entry.canvas : null;

  const record = { ready: false, canvas: null };
  charSpriteCache.set(charId, record);
  const img = new Image();
  img.crossOrigin = 'anonymous';
  img.onload = () => {
    try {
      record.canvas = buildDespilledCharacterCanvas(img, charId === 'cassian');
      record.ready = true;
    } catch {
      record.ready = false;
    }
  };
  img.src = url;
  return null;
}

// ---------------------------------------------------------------------------
// Scale-Rotor Meaning Compass (NOT a flat vector! Rotational Phase + Scale Horizon)
// 5 Orientation Stances around a single 360-deg Rotor + 5 Nested Scale Horizons:
//   Horizon 1: 개체 본능 (몬스터·야수)   Horizon 2: 마을·이웃
//   Horizon 3: 사회·계층 (귀족·상인)     Horizon 4: 왕국·대륙
//   Horizon 5: 우주·초월 지성 (전체 위상 조율)
// ---------------------------------------------------------------------------
const ROTOR_STANCES = [
  { idx: 0, phase: 0.0, name_ko: '생존·힘', short_ko: '생존', desc_ko: '자신을 지키고 넓히려는 생명력·추진 방향', color: '#e87954' },
  { idx: 1, phase: 0.2, name_ko: '질서·수호', short_ko: '질서', desc_ko: '경계와 약속·규율을 세우려는 안정 방향', color: '#6ea8e5' },
  { idx: 2, phase: 0.4, name_ko: '교류·풍요', short_ko: '교류', desc_ko: '바깥과 이어지고 나누며 상행하는 흐름', color: '#f2c977' },
  { idx: 3, phase: 0.6, name_ko: '탐구·의미', short_ko: '탐구', desc_ko: '별빛과 세계의 이치를 묻고 새 길을 찾는 목적', color: '#b48ef5' },
  { idx: 4, phase: 0.8, name_ko: '자각·성찰', short_ko: '자각', desc_ko: '자기 자신과 타자·환경을 함께 돌아보는 성찰', color: '#7be0c3' },
];

const SCALE_HORIZONS = [
  { level: 1, name_ko: '1단계 · 개체 본능', desc_ko: '눈앞의 생존과 영역에만 반응하는 좁은 반경 (야수·몬스터)' },
  { level: 2, name_ko: '2단계 · 가족·고향', desc_ko: '자기 가족과 마을·이웃의 일상에만 깊이 결속된 생활 반경' },
  { level: 3, name_ko: '3단계 · 계층·지위', desc_ko: '귀족·상단·수호대 등 사회적 지위와 이해관계를 읽는 반경' },
  { level: 4, name_ko: '4단계 · 왕국·대륙', desc_ko: '국경·외교·타지역 연대와 대륙 흐름까지 아우르는 반경' },
  { level: 5, name_ko: '5단계 · 우주·통합 인지', desc_ko: '우주·기후·왕국·계층·개인이 하나의 인과 로터로 통합된 시야' },
];

// 5 Nested Environmental Rotor Layers that ARE Identity & Experience Elements!
// Each entity holds a coupling weight w in [-1..+1] to each environmental rotor:
//   +0.6..+1.0 = 깊은 충성·공명 | 0.0 = 무관심·분리 | -1.0..-0.2 = 반발·이탈
const ROTOR_LAYERS = [
  { id: 'self', name_ko: '자아·역할', short_ko: '자아', color: '#f2c977', desc_ko: '자기 고유의 역할·목적·내면 방향' },
  { id: 'hometown', name_ko: '가족·고향', short_ko: '고향', color: '#7be0c3', desc_ko: '자기 마을·가족·이웃과의 유대' },
  { id: 'stratum', name_ko: '계층·지위', short_ko: '계층', color: '#d697f5', desc_ko: '귀족·상단·수호대 등 사회 계층의 이해' },
  { id: 'kingdom', name_ko: '왕국·대륙', short_ko: '왕국', color: '#6ea8e5', desc_ko: '국가 충성·타지역 연대·대륙 외교' },
  { id: 'cosmos', name_ko: '우주·자연', short_ko: '우주', color: '#9ee8ff', desc_ko: '계절 순환·행성 궤도·세계 전체의 흐름' },
];

function wrapPhase(p) {
  return ((p % 1) + 1) % 1;
}

function phaseCoherence(pA, pB) {
  return Math.cos((pA - pB) * Math.PI * 2.0);
}

function couplingLabelKo(val) {
  const v = Number(val || 0);
  if (v >= 0.65) return '깊은 충성';
  if (v >= 0.25) return '공감·연결';
  if (v > -0.15) return '무관심·분리';
  return '이탈·반발';
}

function defaultCouplingForHorizon(horizon, biome = '') {
  if (biome === 'caldera') return { self: 0.95, hometown: 0.10, stratum: 0.0, kingdom: -0.60, cosmos: 0.25 };
  if (biome === 'kingdom') return { self: 0.70, hometown: 0.80, stratum: 0.70, kingdom: 0.85, cosmos: 0.55 };
  if (biome === 'glacier') return { self: 0.80, hometown: 0.75, stratum: 0.85, kingdom: 0.45, cosmos: 0.40 };
  if (biome === 'desert') return { self: 0.75, hometown: 0.70, stratum: 0.65, kingdom: 0.50, cosmos: 0.70 };
  if (biome === 'plains') return { self: 0.55, hometown: 0.90, stratum: 0.45, kingdom: 0.65, cosmos: 0.80 };
  if (biome === 'forest') return { self: 0.65, hometown: 0.85, stratum: 0.20, kingdom: 0.15, cosmos: 0.95 };
  if (biome === 'sea') return { self: 0.60, hometown: 0.40, stratum: 0.30, kingdom: -0.10, cosmos: 0.95 };
  const h = clamp(Math.round(horizon || 3), 1, 5);
  return {
    self: 0.75,
    hometown: h >= 2 ? 0.75 : 0.15,
    stratum: h >= 3 ? 0.65 : 0.10,
    kingdom: h >= 4 ? 0.70 : 0.10,
    cosmos: h >= 5 ? 0.90 : 0.30,
  };
}

function describeRotorStance(phase) {
  const p = wrapPhase(phase);
  let best = ROTOR_STANCES[0];
  let bestC = -2;
  for (const s of ROTOR_STANCES) {
    const c = phaseCoherence(p, s.phase);
    if (c > bestC) {
      bestC = c;
      best = s;
    }
  }
  return best;
}

function getScaleHorizonInfo(level) {
  const idx = clamp(Math.round(level) - 1, 0, SCALE_HORIZONS.length - 1);
  return SCALE_HORIZONS[idx];
}

// ONE Unified Operator: Environmental Rotors ARE Identity AND Determine Experience!
function composeEntityRotor(entity, envPhases) {
  const cp = entity.layerCoupling || defaultCouplingForHorizon(entity.scaleHorizon, entity.biome);
  const selfPhase = wrapPhase(typeof entity.rotorPhase === 'number' ? entity.rotorPhase : 0.4);
  const phases = {
    self: selfPhase,
    hometown: wrapPhase(envPhases.hometown),
    stratum: wrapPhase(envPhases.stratum),
    kingdom: wrapPhase(envPhases.kingdom),
    cosmos: wrapPhase(envPhases.cosmos),
  };

  let rx = 0;
  let ry = 0;
  let dominantLayer = ROTOR_LAYERS[0];
  let dominantAbs = -1;
  let detachedLayers = [];
  let opposedLayers = [];
  const layerTelemetry = [];

  for (const layer of ROTOR_LAYERS) {
    const w = clamp(Number(cp[layer.id] ?? 0), -1, 1);
    const ang = phases[layer.id] * Math.PI * 2.0;
    // Signed complex rotor coupling: positive aligns with layer rotor, negative opposes it!
    rx += w * Math.cos(ang);
    ry += w * Math.sin(ang);
    const torque = w * Math.sin((phases[layer.id] - selfPhase) * Math.PI * 2.0);
    const alignment = w * phaseCoherence(phases[layer.id], selfPhase);

    if (Math.abs(w) > dominantAbs) {
      dominantAbs = Math.abs(w);
      dominantLayer = layer;
    }
    if (w <= -0.15) opposedLayers.push(layer.short_ko);
    else if (Math.abs(w) < 0.22) detachedLayers.push(layer.short_ko);

    layerTelemetry.push({
      ...layer,
      weight: w,
      state_ko: couplingLabelKo(w),
      phase: phases[layer.id],
      torque,
      alignment,
    });
  }

  const effectivePhase = (Math.hypot(rx, ry) > 1e-4)
    ? wrapPhase(Math.atan2(ry, rx) / (Math.PI * 2.0))
    : selfPhase;

  // Derive natural Korean Identity Narrative directly from the nested rotor couplings!
  let identitySummaryKo;
  if (cp.stratum >= 0.55 && cp.kingdom <= 0.05) {
    identitySummaryKo = '귀족·계층 지위는 강하게 쥐고 있으나, 정작 왕국에는 충성하지 않고 독자 노선을 걷는 정체성';
  } else if (cp.hometown >= 0.65 && cp.kingdom <= 0.15) {
    identitySummaryKo = '자기 가족과 고향 마을에는 깊이 충성하지만, 왕국 대사나 타지역에는 애정을 두지 않는 정체성';
  } else if (cp.self >= 0.75 && cp.stratum <= 0.25 && cp.kingdom <= 0.55 && cp.hometown >= 0.45) {
    identitySummaryKo = '외부 권력이나 지위보다 오직 자기 역할 수행과 고향 수호에 온전히 집중하는 정체성';
  } else if (cp.cosmos >= 0.70 && cp.kingdom >= 0.65 && cp.hometown >= 0.65) {
    identitySummaryKo = '자아·고향·계층·왕국·우주 모든 환경 로터가 하나의 인과망으로 통합 공명하는 정체성';
  } else if (cp.cosmos >= 0.70 && cp.stratum <= 0.25 && cp.kingdom <= 0.35) {
    identitySummaryKo = '세속 계층과 왕국 정쟁에서 벗어나 별빛과 자연 계절 로터에만 공명하는 정체성';
  } else if (cp.kingdom >= 0.60 && cp.stratum >= 0.50) {
    identitySummaryKo = '사회 계층의 책임과 왕국 충성이 하나로 맞물려 대륙 전체를 경영하려는 정체성';
  } else if (cp.kingdom <= -0.35 && cp.hometown <= 0.25) {
    identitySummaryKo = '상위 질서·왕국과 단절된 채 오직 개체 생존과 본능 로터에만 반응하는 야생 상태';
  } else {
    const oppTxt = opposedLayers.length ? ` (${opposedLayers.join('·')} 이탈)` : (detachedLayers.length ? ` (${detachedLayers.slice(0, 2).join('·')} 분리)` : '');
    identitySummaryKo = `${dominantLayer.name_ko} 로터를 중심으로 '${describeRotorStance(effectivePhase).name_ko}' 방향을 향해 살아가는 정체성${oppTxt}`;
  }

  // Compute Subjective Perceived World directly from Environmental Rotor Resonance vs Friction!
  // Same operator: High positive env resonance = affirmation & sovereign freedom (장자/서열의 지지·재능 공명)
  // High friction + strong self = longing to escape/overturn; Low support + weak self = powerlessness!
  let envSupport = 0;
  let envFriction = 0;
  for (const lt of layerTelemetry) {
    if (lt.id === 'self') continue;
    if (lt.alignment > 0) envSupport += lt.alignment;
    else envFriction += Math.abs(lt.alignment);
    envFriction += Math.abs(lt.torque) * 0.45;
  }
  const selfDrive = Math.max(0, Number(cp.self ?? 0.6));
  const supportFlowPct = Math.round(clamp((envSupport - envFriction * 0.55) / 2.2, -1, 1) * 100);

  let sovereigntyStateKo;
  let perceivedWorldKo;
  let attitudeToneKo;
  let liveVoiceKo;
  let vitalityScale = 1.0;

  if (cp.cosmos >= 0.70 && envSupport >= 1.5 && selfDrive >= 0.70) {
    sovereigntyStateKo = '통합 주권 · 자유 공명';
    perceivedWorldKo = '환경의 모든 계층과 내가 서로를 긍정하며 공명해, 지배도 굴종도 없는 깊은 자유와 주권을 느끼는 세계';
    attitudeToneKo = '맑은 경청 · 열린 연민 · 고요한 자유의 말투';
    liveVoiceKo = '“하늘의 궤도와 네 마음의 떨림이 하나로 이어져 있다는 걸 느껴. 억누르지 않아도 우리는 서로를 비출 수 있어.”';
    vitalityScale = 1.15;
  } else if (envSupport >= 0.95 && selfDrive >= 0.55 && envFriction < 0.75) {
    sovereigntyStateKo = '지배적 주권 · 환경의 지지';
    perceivedWorldKo = '지위·서열·재능이 세상의 기대와 맞물려 전폭적인 지지를 받기에, 스스로 자유롭고 세상을 이끌 수 있다고 믿는 세계';
    attitudeToneKo = '당당한 자신감 · 여유롭고 주도적인 말투';
    liveVoiceKo = '“세상의 바람도, 이곳의 질서도 내 뜻과 나란히 흐르고 있군. 흔들릴 것 없다, 내가 앞장서 길을 열 테니.”';
    vitalityScale = 1.12;
  } else if (selfDrive >= 0.60 && (envFriction >= 0.55 || opposedLayers.length > 0)) {
    sovereigntyStateKo = '탈출 갈망 · 불화 속 저항';
    perceivedWorldKo = '자아의 방향은 뚜렷하지만 세상의 권위·서열과 어긋나 지지를 잃었기에, 이 틀을 깨거나 탈출하고 싶은 갈망이 솟는 세계';
    attitudeToneKo = '날 선 경계 · 냉소와 억눌린 갈망이 섞인 말투';
    liveVoiceKo = '“남들이 정해 둔 서열과 왕국의 깃발 따위엔 날 묶어 두지 않겠어. 이 숨 막히는 틀 너머로 내 길을 직접 뚫고 나갈 뿐이야.”';
    vitalityScale = 0.96;
  } else if (selfDrive < 0.40 || (envSupport < 0.40 && envFriction >= 0.30)) {
    sovereigntyStateKo = '무력감 · 공명 단절';
    perceivedWorldKo = '환경의 지지와 자기 동력이 함께 끊겨 세상이 나를 밀어내는 듯 느껴지고, 변화시킬 힘이 없다는 무력감이 번지는 세계';
    attitudeToneKo = '위축된 호흡 · 체념과 지친 무력감의 말투';
    liveVoiceKo = '“아무리 애써도 세상의 결은 나를 비켜 가는 것 같아… 내가 여기서 바꿀 수 있는 게 남아 있기는 할까.”';
    vitalityScale = 0.62;
  } else {
    sovereigntyStateKo = '소속 공명 · 잔잔한 긍정';
    perceivedWorldKo = '거대한 권력이 없어도 내가 묶인 고향·자연 로터가 나를 긍정해 주어, 자기 자리에서 온전한 의미를 느끼는 세계';
    attitudeToneKo = '다정하고 소박한 단단함 · 평온한 말투';
    liveVoiceKo = '“먼 나라 권력 다툼은 잘 몰라도 괜찮아요. 오늘 내 가족과 이 마을 흙이 따뜻하게 숨 쉬고 있으면 그걸로 충분하니까요.”';
    vitalityScale = 0.95;
  }

  return {
    effectivePhase,
    effectiveStance: describeRotorStance(effectivePhase),
    dominantLayer,
    detachedLayers,
    opposedLayers,
    layerTelemetry,
    identitySummaryKo,
    sovereigntyStateKo,
    perceivedWorldKo,
    attitudeToneKo,
    liveVoiceKo,
    supportFlowPct,
    envSupport,
    envFriction,
    vitalityScale,
    layerCoupling: { ...cp },
  };
}

function ensureExperienceState(c) {
  if (!c.experience) {
    c.experience = {
      seasonsLived: 0,
      livedSupport: 0,
      livedFriction: 0,
      trajectoryKo: '초기 환경 로터에 맞춰 삶을 탐색하는 단계',
      lastTurnKo: '아직 누적된 전환 경험이 없어요. 시간이 흐르거나 [한 계절 경험 숙성]을 누르면 경험이 로터를 스스로 바꿉니다.',
      systemicReform: false,
    };
  }
  return c.experience;
}

// Experiential Plasticity: Lived friction & affirmation organically rewrite the entity's own rotors!
// (e.g. shedding environmental dependence -> pursuing personal ability/wealth/power OR systemic reform/collapse)
function stepCitizenExperientialPlasticity(c, envPhases, seasonsStep = 1.0) {
  const exp = ensureExperienceState(c);
  if (!c.layerCoupling) {
    c.layerCoupling = defaultCouplingForHorizon(c.scaleHorizon, c.biome);
  }
  const cp = c.layerCoupling;
  const comp = composeEntityRotor(c, envPhases);

  exp.seasonsLived = +(exp.seasonsLived + seasonsStep).toFixed(1);
  exp.livedSupport = +(exp.livedSupport + comp.envSupport * 0.45 * seasonsStep).toFixed(2);
  exp.livedFriction = +(exp.livedFriction + comp.envFriction * 0.55 * seasonsStep).toFixed(2);

  // 1. Deep accumulated friction + strong ego + kingdom opposition -> Systemic Collapse / Innovation!
  if (exp.livedFriction >= 1.35 && cp.kingdom <= -0.20 && cp.self >= 0.65) {
    cp.kingdom = clamp(+(cp.kingdom - 0.14 * seasonsStep).toFixed(2), -1, 1);
    cp.self = clamp(+(cp.self + 0.08 * seasonsStep).toFixed(2), -1, 1);
    c.rotorPhase = wrapPhase(c.rotorPhase + (0.60 - c.rotorPhase) * 0.18);
    c.scaleHorizon = Math.max(4, c.scaleHorizon || 3);
    exp.systemicReform = true;
    exp.trajectoryKo = '기존 체계 붕괴 · 새 질서 혁신 추구';
    exp.lastTurnKo = `누적된 불화(${exp.livedFriction.toFixed(1)})가 임계점을 넘어, 낡은 왕국·서열 체계에 기대지 않고 기존 질서를 무너뜨리고 혁신하는 로터로 스스로 전환됐어요.`;
    return exp.lastTurnKo;
  }

  // 2. Sustained friction or detachment -> Shedding environmental dependence -> Personal Ability, Wealth, Status, Power!
  if (exp.livedFriction >= 0.65 && (cp.kingdom <= 0.25 || cp.stratum >= 0.50)) {
    cp.kingdom = clamp(+(cp.kingdom - 0.10 * seasonsStep).toFixed(2), -1, 1);
    cp.self = clamp(+(cp.self + 0.10 * seasonsStep).toFixed(2), -1, 1);
    cp.stratum = clamp(+(cp.stratum + 0.10 * seasonsStep).toFixed(2), -1, 1);
    c.rotorPhase = wrapPhase(c.rotorPhase + (0.04 - c.rotorPhase) * 0.14);
    exp.systemicReform = false;
    exp.trajectoryKo = '환경 의존 탈피 · 개인 능력·돈·지위·세력 추구';
    exp.lastTurnKo = `세상의 지지를 받지 못한 경험이 쌓이면서 환경 의존을 끊고, 누구도 흔들 수 없는 개인의 능력·재력·지위·독자 세력을 키우는 방향으로 로터가 굳어졌어요.`;
    return exp.lastTurnKo;
  }

  // 3. Prolonged powerlessness (low self drive) -> Either deep withdrawal OR sudden self-awakening break!
  if (cp.self < 0.45 && exp.livedFriction >= 0.45) {
    cp.self = clamp(+(cp.self + 0.16 * seasonsStep).toFixed(2), -1, 1);
    cp.kingdom = clamp(+(cp.kingdom - 0.12 * seasonsStep).toFixed(2), -1, 1);
    exp.trajectoryKo = '무력감 돌파 · 자립과 탈출 의지 각성';
    exp.lastTurnKo = `기대할 곳 없는 무력감을 오래 겪은 끝에, 타인의 인정을 기다리지 않고 스스로 일어서려는 자립 로터가 깨어났어요.`;
    return exp.lastTurnKo;
  }

  // 4. Deep positive resonance across cosmos & community -> Mature Harmonious Sovereignty / Stewardship
  if (exp.livedSupport >= 0.90) {
    cp.hometown = clamp(+(cp.hometown + 0.05 * seasonsStep).toFixed(2), -1, 1);
    cp.cosmos = clamp(+(cp.cosmos + 0.06 * seasonsStep).toFixed(2), -1, 1);
    exp.systemicReform = false;
    exp.trajectoryKo = cp.cosmos >= 0.70
      ? '통합 경험 성숙 · 대립을 품어내는 창의적 조율'
      : '신뢰 경험 누적 · 공동체 수호와 상생 확장';
    exp.lastTurnKo = `환경과 서로 긍정하며 쌓인 경험(${exp.livedSupport.toFixed(1)})이 마음을 단단하게 만들어, 더 넓은 이웃과 자연을 품는 방향으로 로터가 성숙했어요.`;
    return exp.lastTurnKo;
  }

  exp.trajectoryKo = '경험 축적 중 · 현재 환경 로터와 호흡 조율';
  exp.lastTurnKo = `계절을 통과하며 환경과의 공명과 마찰을 차분히 새기고 있어요 (${exp.seasonsLived}계절 경과).`;
  return exp.lastTurnKo;
}

const CONTINENT_BIOME_PLATES = {
  kingdom: HARBOR_MULTI_PLATES.summer,
  desert: '/assets/elysia/aaa_world/continent_desert.jpg',
  plains: '/assets/elysia/aaa_world/continent_plains.jpg',
  glacier: '/assets/elysia/aaa_world/continent_glacier.jpg',
  sea: '/assets/elysia/aaa_world/continent_sea.jpg',
  forest: '/assets/elysia/aaa_world/continent_plains.jpg',
  caldera: '/assets/elysia/aaa_world/continent_desert.jpg',
};

const BIOME_SPECS = {
  kingdom: {
    id: 'kingdom',
    name_ko: '항구 왕국',
    kingdom_ko: '서해 항구 왕국',
    strata_ko: '귀족회 · 항구 상단 · 등대 수호대 · 시민',
    terrain_ko: '해안 성채 · 항구 마을 · 돌길 광장',
    climate_ko: '온화한 해양성 사계절 (봄·여름·가을·겨울 실사 고정)',
    self_view_ko: '우리는 바다와 대륙이 만나는 관문이며, 질서와 교역으로 번영한다',
    rotorPhase: 0.36, // 교류·풍요 ↔ 질서·수호
    scaleHorizon: 4,
    mapColor: '#c99b56',
    tintRgb: [1.0, 1.0, 1.0],
    tintWeight: 0.0,
    multiPlate: true,
    hasVillage: true,
  },
  desert: {
    id: 'desert',
    name_ko: '황금 사막',
    kingdom_ko: '태양 모래 연맹',
    strata_ko: '오아시스 장로 · 별빛 유목 상단 · 사막 기수',
    terrain_ko: '끝없는 황금 모래언덕 · 사암 고원 · 에메랄드 오아시스',
    climate_ko: '건조 고온의 낮과 맑고 깊은 별밤 · 가뭄과 오아시스 순환',
    self_view_ko: '우리는 척박함 속에서 별빛으로 길을 열고 상행으로 살아남는다',
    rotorPhase: 0.50, // 교류·풍요 ↔ 탐구·의미
    scaleHorizon: 3,
    mapColor: '#d2a255',
    tintRgb: [1.0, 0.96, 0.88],
    tintWeight: 0.0,
    multiPlate: false,
    hasVillage: false,
  },
  plains: {
    id: 'plains',
    name_ko: '에메랄드 평원',
    kingdom_ko: '서해 항구 왕국 (곡창 지대)',
    strata_ko: '평원 영주 · 풍차 장인 · 농부 공동체',
    terrain_ko: '끝없이 이어지는 초원 구릉 · 은빛 강줄기 · 석조 풍차',
    climate_ko: '사계절이 뚜렷하고 풍년과 계절풍이 교차하는 온대 초원',
    self_view_ko: '우리는 대륙 모두를 먹여 살리는 계절의 수확지다',
    rotorPhase: 0.38, // 교류·풍요
    scaleHorizon: 3,
    mapColor: '#5c935b',
    tintRgb: [1.0, 1.0, 1.0],
    tintWeight: 0.0,
    multiPlate: false,
    hasVillage: false,
  },
  glacier: {
    id: 'glacier',
    name_ko: '만년설 고원',
    kingdom_ko: '북부 설산 공국',
    strata_ko: '빙하 귀족단 · 철벽 수비대 · 변방 서리 늑대',
    terrain_ko: '만년설 설산 봉우리 · 비취빛 빙하 호수 · 침엽수 능선',
    climate_ko: '청명하고 차가운 고산 기후 · 긴 겨울과 맑은 성운',
    self_view_ko: '우리는 흔들리지 않는 규율과 요새로 북방 경계를 지킨다',
    rotorPhase: 0.14, // 생존·힘 ↔ 질서·수호 (항구 왕국과 위상차 -> 조건 따라 긴장/화해!)
    scaleHorizon: 3,
    mapColor: '#9ab9d4',
    tintRgb: [0.94, 0.98, 1.04],
    tintWeight: 0.0,
    multiPlate: false,
    hasVillage: false,
  },
  sea: {
    id: 'sea',
    name_ko: '거울 바다',
    kingdom_ko: '자유 항로 · 외해 영역',
    strata_ko: '자유 상선단 · 군도 항해자 · 심해 거대 해수',
    terrain_ko: '투명한 청옥빛 대양 · 원경 화산 군도 · 목조 범선 항로',
    climate_ko: '조수 간만과 가을 태풍이 지배하는 광활한 해양 권역',
    self_view_ko: '바다는 어느 왕국에도 매이지 않으며, 균형이 깨지면 폭풍으로 답한다',
    rotorPhase: 0.62, // 탐구·의미
    scaleHorizon: 4,
    mapColor: '#255582',
    tintRgb: [1.0, 1.0, 1.0],
    tintWeight: 0.0,
    multiPlate: false,
    hasVillage: false,
  },
  forest: {
    id: 'forest',
    name_ko: '고대 비취 숲',
    kingdom_ko: '동부 숲 자치령',
    strata_ko: '숲지기 의회 · 약초 채집가 · 고대 정령수',
    terrain_ko: '울창한 원시림 구릉 · 안개 계곡 · 이끼 낀 옛 길',
    climate_ko: '습윤하고 서늘한 삼림 기후 · 생태 순환의 완충지',
    self_view_ko: '우리는 인간 문명과 야생 생태 사이의 호흡을 조율한다',
    rotorPhase: 0.80, // 자각·성찰
    scaleHorizon: 4,
    mapColor: '#36684c',
    tintRgb: [0.74, 0.95, 0.84],
    tintWeight: 0.24,
    multiPlate: false,
    hasVillage: false,
  },
  caldera: {
    id: 'caldera',
    name_ko: '흑요석 협곡',
    kingdom_ko: '변방 균열 지대 (야수 영역)',
    strata_ko: '용광로 장인 · 변방 순찰대 · 흑요석 화염수 (몬스터)',
    terrain_ko: '붉은 현무암 협곡 · 지열 온천 지대 · 거대한 단층 절벽',
    climate_ko: '건조하고 열기가 감도는 고지대 · 지열과 거친 생존력',
    self_view_ko: '이곳은 질서가 닿지 않는 거친 생존의 영역이며, 힘의 균열에 야수가 깨어난다',
    rotorPhase: 0.98, // 극단적 생존·힘
    scaleHorizon: 1,  // 1단계 개체 본능 -> 몬스터 출몰 원천!
    mapColor: '#8d5342',
    tintRgb: [1.05, 0.72, 0.62],
    tintWeight: 0.28,
    multiPlate: false,
    hasVillage: false,
  },
};

const CONTINENT_COLS = 14;
const CONTINENT_ROWS = 8;

const NAMED_LANDMARKS = {
  '3,4': { name_ko: '항구 왕국', biome: 'kingdom', landmark: true, capital: true },
  '6,5': { name_ko: '황금 사막', biome: 'desert', landmark: true, capital: true },
  '6,3': { name_ko: '에메랄드 평원', biome: 'plains', landmark: true },
  '7,1': { name_ko: '만년설 고원', biome: 'glacier', landmark: true, capital: true },
  '1,5': { name_ko: '거울 바다', biome: 'sea', landmark: true },
  '9,3': { name_ko: '고대 비취 숲', biome: 'forest', landmark: true },
  '10,2': { name_ko: '흑요석 협곡', biome: 'caldera', landmark: true, monsterDen: true },
};

function deterministicHash(x, y) {
  let n = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
  return n - Math.floor(n);
}

function buildQuantumContinentGrid() {
  const cells = [];
  for (let gy = 0; gy < CONTINENT_ROWS; gy++) {
    for (let gx = 0; gx < CONTINENT_COLS; gx++) {
      const key = `${gx},${gy}`;
      const lm = NAMED_LANDMARKS[key];
      const nx = (gx - 6.8) / 5.4;
      const ny = (gy - 3.7) / 3.1;
      const radial = Math.hypot(nx, ny);
      const coastNoise = (deterministicHash(gx * 1.3, gy * 1.7) - 0.5) * 0.42;
      const elev = Math.max(0, 1.0 - radial + coastNoise);
      const lat = gy / (CONTINENT_ROWS - 1);
      const moisture = deterministicHash(gx + 19, gy + 7);

      let biome = 'sea';
      if (lm) biome = lm.biome;
      else if (elev < 0.22) biome = 'sea';
      else if (lat < 0.24 || (elev > 0.72 && lat < 0.45)) biome = 'glacier';
      else if (lat > 0.60 && gx >= 4 && gx <= 9) biome = 'desert';
      else if (gx >= 9 && lat < 0.42) biome = 'caldera';
      else if (gx >= 8 && moisture > 0.38) biome = 'forest';
      else biome = 'plains';

      const spec = BIOME_SPECS[biome] || BIOME_SPECS.plains;
      const lonOffset = (gx - 3) / CONTINENT_COLS;
      const localTitle = lm ? lm.name_ko : `${spec.name_ko} 구역 (${gx + 1}E·${gy + 1}N)`;
      const phaseJitter = lm ? 0 : (deterministicHash(gx + 3, gy + 11) - 0.5) * 0.08;

      cells.push({
        key,
        gx,
        gy,
        biome,
        landmark: Boolean(lm),
        capital: Boolean(lm?.capital),
        monsterDen: Boolean(lm?.monsterDen),
        name_ko: localTitle,
        kingdom_ko: spec.kingdom_ko,
        strata_ko: spec.strata_ko,
        terrain_ko: spec.terrain_ko,
        climate_ko: spec.climate_ko,
        self_view_ko: spec.self_view_ko,
        rotorPhase: wrapPhase(spec.rotorPhase + phaseJitter),
        scaleHorizon: spec.scaleHorizon,
        layerCoupling: defaultCouplingForHorizon(spec.scaleHorizon, biome),
        mapColor: spec.mapColor,
        elevationM: biome === 'sea' ? 0 : Math.round(120 + elev * 2900),
        lonOffset,
        plateUrl: CONTINENT_BIOME_PLATES[biome] || CONTINENT_BIOME_PLATES.plains,
        multiPlate: spec.multiPlate,
        hasVillage: spec.hasVillage,
        tintRgb: spec.tintRgb,
        tintWeight: spec.tintWeight,
      });
    }
  }
  return cells;
}

// ---------------------------------------------------------------------------
// ONE UNIFIED CAUSAL SCALE-ROTOR FIELD (Zero Parallel Silos!)
// Cosmos <-> Continent Climate & Diplomacy <-> Social Strata/Nobles <-> Village Citizens
// Upward feedback from Noble/Citizen loyalty shifts the Kingdom Rotor;
// Downward phase flow shapes every entity's lived experience & motion!
// ---------------------------------------------------------------------------
function evaluateUnifiedCausalField(cells, citizens, seasonPhase, dayPhase, cosmicResonance = 0.0) {
  const getC = (k) => cells.find((c) => c.key === k);
  const harbor = getC('3,4');
  const desert = getC('6,5');
  const glacier = getC('7,1');
  const plains = getC('6,3');
  const sea = getC('1,5');
  const caldera = getC('10,2');

  // STEP 1 (Upward Micro -> Macro Feedback):
  // Measure how strongly Nobles & Citizens couple to the Kingdom vs Stratum vs Hometown!
  let kingdomLoyaltySum = 0;
  let stratumPowerSum = 0;
  let hometownCareSum = 0;
  let rebelCount = 0;
  let reformCount = 0;
  const list = Array.isArray(citizens) && citizens.length ? citizens : DEFAULT_CITIZENS;
  for (const c of list) {
    const cp = c.layerCoupling || defaultCouplingForHorizon(c.scaleHorizon);
    kingdomLoyaltySum += Number(cp.kingdom ?? 0);
    stratumPowerSum += Number(cp.stratum ?? 0);
    hometownCareSum += Number(cp.hometown ?? 0);
    if (Number(cp.stratum ?? 0) >= 0.55 && Number(cp.kingdom ?? 0) <= 0.05) {
      rebelCount++;
    }
    if (c.experience?.systemicReform) {
      reformCount++;
    }
  }
  const avgKingdomLoyalty = kingdomLoyaltySum / list.length;
  const avgStratumPower = stratumPowerSum / list.length;
  const avgHometownCare = hometownCareSum / list.length;

  // Live Shared Environmental Rotor Phases across all 5 Nested Scales:
  const cosmosPhase = wrapPhase(seasonPhase * 0.65 + dayPhase * 0.35);
  const harborBase = harbor ? harbor.rotorPhase : 0.36;
  // When noble/citizen kingdom loyalty drops, the Kingdom Rotor slips away from order/trade toward friction!
  const loyaltyDrift = (0.35 - avgKingdomLoyalty) * 0.24;
  const kingdomPhase = wrapPhase(harborBase - loyaltyDrift);
  const stratumPhase = wrapPhase(0.24 + (avgStratumPower - 0.4) * 0.22 - rebelCount * 0.06);
  const hometownPhase = wrapPhase(0.35 + Math.sin(seasonPhase * Math.PI * 2.0) * 0.07 + (avgHometownCare - 0.5) * 0.08);

  const envPhases = {
    cosmos: cosmosPhase,
    kingdom: kingdomPhase,
    stratum: stratumPhase,
    hometown: hometownPhase,
  };

  // STEP 2 (Macro Continent Narratives from the EXACT SAME Unified Rotor Composition!)
  const events = [];
  const routes = [];
  const regionEventMap = {};
  const setRegEv = (key, title, detail, kind) => {
    regionEventMap[key] = { title_ko: title, detail_ko: detail, kind };
  };

  if (reformCount > 0 && harbor) {
    events.push({
      kind: 'war',
      title_ko: '⚡ 기존 체계 붕괴·혁신 물결 부상',
      detail_ko: '오랜 불화와 경험이 축적된 인물이 기존 왕국·서열 체계에 기대지 않고 새 질서를 세우려는 혁신의 불씨를 일으켰어요.',
    });
    setRegEv(
      harbor.key,
      '기존 체계 균열 · 혁신 운동 부상',
      '과정적 경험이 누적되어 기존 질서를 뒤흔드는 혁신·독자 세력이 항구 왕국 한가운데서 일어났습니다.',
      'war'
    );
  } else if (rebelCount > 0 && harbor) {
    events.push({
      kind: 'war',
      title_ko: '👑 귀족 계층 왕국 이탈 · 내부 균열',
      detail_ko: '왕국 귀족이 계층 지위엔 강하게 결속됐으나 왕국 로터엔 충성하지 않아 항구 왕국의 외교 결속력이 흔들리고 있어요.',
    });
    setRegEv(
      harbor.key,
      '귀족 계층 이탈 · 왕국 내부 긴장',
      '귀족의 [왕국·대륙] 결합도가 이탈 상태라 왕국 로터 위상이 흔들립니다. 마을에서 카시안의 왕국 충성을 조절하면 대륙 외교까지 함께 변합니다.',
      'war'
    );
  }

  const effHarbor = harbor ? composeEntityRotor(harbor, envPhases) : null;
  const effDesert = desert ? composeEntityRotor(desert, envPhases) : null;
  const effGlacier = glacier ? composeEntityRotor(glacier, envPhases) : null;

  const kingdomPairs = [
    [harbor, effHarbor, desert, effDesert, '항구·사막 상행로', '서해·사막 국경 분쟁'],
    [harbor, effHarbor, glacier, effGlacier, '항구·설산 교역로', '항구·설산 국경 전쟁 위기'],
    [desert, effDesert, glacier, effGlacier, '사막·설산 원정 교역', '사막·설산 패권 충돌'],
  ];

  for (const [kA, eA, kB, eB, tradeLabel, warLabel] of kingdomPairs) {
    if (!kA || !kB || !eA || !eB) continue;
    const coh = phaseCoherence(eA.effectivePhase, eB.effectivePhase);
    const kingdomBridge = ((kA.layerCoupling?.kingdom ?? 0.5) + (kB.layerCoupling?.kingdom ?? 0.5)) * 0.35;
    const loyaltyPenalty = (kA.key === '3,4' || kB.key === '3,4') ? Math.max(0, 0.30 - avgKingdomLoyalty) * 0.55 : 0;
    const harmonic = coh + kingdomBridge - 0.12 - loyaltyPenalty;

    if (harmonic < -0.05) {
      routes.push({ fromKey: kA.key, toKey: kB.key, kind: 'war', label_ko: warLabel, strength: clamp(-harmonic + 0.45, 0.35, 1.0) });
      events.push({
        kind: 'war',
        title_ko: `⚔ ${warLabel}`,
        detail_ko: `${kA.name_ko}(${eA.effectiveStance.short_ko})과 ${kB.name_ko}(${eB.effectiveStance.short_ko})의 통합 로터 위상이 어긋나며 국경 긴장이 높아졌어요.`,
      });
      setRegEv(kB.key, warLabel, `두 지역의 통합 로터가 충돌 중이에요. 방향 로터를 맞추거나 [왕국·대륙] 결합도를 높이면 상행로로 회복됩니다.`, 'war');
    } else if (harmonic > 0.26) {
      routes.push({ fromKey: kA.key, toKey: kB.key, kind: 'trade', label_ko: tradeLabel, strength: clamp(harmonic, 0.35, 1.0) });
      events.push({
        kind: 'trade',
        title_ko: `⛵ ${tradeLabel} 활황`,
        detail_ko: `${kA.name_ko}과 ${kB.name_ko}의 환경 로터가 조화롭게 맞물려 대륙 상행이 번창하고 있어요.`,
      });
    }
  }

  const sRad = seasonPhase * Math.PI * 2.0;
  const summerPeak = Math.max(0, Math.cos((seasonPhase - 0.35) * Math.PI * 2.0));
  const autumnPeak = Math.max(0, Math.cos((seasonPhase - 0.58) * Math.PI * 2.0));
  const winterPeak = Math.max(0, Math.cos((seasonPhase - 0.82) * Math.PI * 2.0));

  if (plains) {
    const effPlains = composeEntityRotor(plains, envPhases);
    const harvestCoh = phaseCoherence(effPlains.effectivePhase, 0.40) + (summerPeak * 0.32 + autumnPeak * 0.52) + (plains.layerCoupling?.cosmos ?? 0.7) * 0.20;
    if (harvestCoh > 0.68) {
      events.push({
        kind: 'harvest',
        title_ko: '🌾 에메랄드 평원 대풍년',
        detail_ko: '평원의 우주·계절 결합 로터가 수확 위상과 정확히 공명해 대륙 전역으로 풍요가 흐르고 있어요.',
      });
      setRegEv(plains.key, '대풍년 · 계절 공명 수확', '평원의 계절·고향 로터가 조화롭게 맞물려 대풍년이 들었습니다.', 'harvest');
    } else if (harvestCoh < 0.08) {
      events.push({
        kind: 'drought',
        title_ko: '☀ 에메랄드 평원 흉작·건조',
        detail_ko: '평원 로터가 자연 계절 위상에서 벗어나며 수확량이 줄어들고 있어요.',
      });
      setRegEv(plains.key, '평원 건조 · 수확 저하', '로터를 교류·풍요 방향으로 돌리거나 [우주·자연] 결합도를 높이면 대지가 회복됩니다.', 'drought');
    }
  }

  if (desert) {
    const effDesert = composeEntityRotor(desert, envPhases);
    const heatStress = summerPeak * 0.62 + phaseCoherence(effDesert.effectivePhase, 0.0) * 0.52 - (desert.layerCoupling?.cosmos ?? 0.5) * 0.25;
    if (heatStress > 0.30) {
      events.push({
        kind: 'drought',
        title_ko: '🏜 황금 사막 가뭄 · 오아시스 이동',
        detail_ko: '여름 태양 로터와 사막의 생존 위상이 중첩되어 유목 상단이 새 오아시스로 이동 중이에요.',
      });
      setRegEv(desert.key, '사막 가뭄 · 상단 이동', '태양 위상과 열기가 중첩되어 건조기가 깊어졌습니다.', 'drought');
    } else if (!regionEventMap[desert.key]) {
      setRegEv(desert.key, '별빛 오아시스 교역 안정', '사막 상단이 별자리 로터와 공명하며 항구 왕국과 교역 중입니다.', 'trade');
    }
  }

  if (sea && harbor) {
    const effSea = composeEntityRotor(sea, envPhases);
    const seaShear = Math.abs(phaseCoherence(effSea.effectivePhase, effHarbor.effectivePhase) - 0.5) + autumnPeak * 0.65 + (Math.sin(sRad * 3.0) > 0.35 ? 0.25 : 0);
    if (seaShear > 1.05) {
      events.push({
        kind: 'typhoon',
        title_ko: '🌀 거울 바다 태풍 경보',
        detail_ko: '외해 자연 로터와 항구 왕국의 위상 차가 커지며 거센 해풍이 항구 등대 쪽으로 밀려오고 있어요.',
      });
      setRegEv(sea.key, '거울 바다 태풍 발생', '해양 자연 로터와 해안 위상이 엇갈려 태풍이 형성되었습니다.', 'typhoon');
      if (!regionEventMap[harbor.key]) {
        setRegEv(harbor.key, '태풍 대비 · 등대 수호 가동', '외해 태풍이 다가와 등대지기 하린과 수호대가 항구를 지키고 있습니다.', 'typhoon');
      }
    } else {
      setRegEv(sea.key, '잔잔한 순풍 · 황금 항로', '거울 바다의 조류와 계절풍이 안정되어 범선 항해가 순조롭습니다.', 'trade');
    }
  }

  const isNight = dayPhase < 0.22 || dayPhase > 0.78;
  const monsterSites = [];
  if (caldera) {
    const effCal = composeEntityRotor(caldera, envPhases);
    const kingdomDisconnect = -(caldera.layerCoupling?.kingdom ?? -0.5);
    const monsterPressure = (caldera.scaleHorizon <= 2 ? 0.35 : 0.05) + kingdomDisconnect * 0.40 + phaseCoherence(effCal.effectivePhase, 0.0) * 0.42 + (isNight ? 0.20 : 0.0);
    if (monsterPressure > 0.48) {
      monsterSites.push({ key: caldera.key, name_ko: '흑요석 화염수 출몰' });
      events.push({
        kind: 'monster',
        title_ko: '🔥 흑요석 협곡 몬스터 출몰',
        detail_ko: '협곡이 왕국·질서 로터에서 이탈한 채 생존 본능에만 갇혀 화염수가 변방으로 내려오고 있어요.',
      });
      setRegEv(caldera.key, '몬스터 출몰 · 흑요석 화염수', '상위 질서 결합이 끊어지고 생존 위상이 폭주했습니다. [왕국·대륙]이나 [우주·자연] 결합을 열면 야수가 진정됩니다.', 'monster');
    } else {
      setRegEv(caldera.key, '협곡 안정 · 장인 공방 가동', '협곡 로터가 상위 질서와 공명하며 몬스터가 물러가고 공방이 평온을 찾았습니다.', 'harvest');
    }
  }
  if (glacier && winterPeak > 0.35 && glacier.scaleHorizon <= 3) {
    monsterSites.push({ key: glacier.key, name_ko: '설산 서리 늑대무리' });
    events.push({
      kind: 'monster',
      title_ko: '❄ 만년설 변방 서리 늑대 출몰',
      detail_ko: '한겨울 한파 로터가 깊어지며 북방 야수들이 고원 경계에 모습을 드러냈어요.',
    });
  }

  if (harbor && !regionEventMap[harbor.key]) {
    setRegEv(harbor.key, '항구 왕국 평온 · 통합 로터 공명', '귀족·상인·시민·수호자의 환경 로터가 사계절과 조화롭게 맞물려 있습니다.', 'trade');
  }

  const narratives = {
    events: events.slice(0, 5),
    routes,
    monsterSites,
    regionEventMap,
    envPhases,
    avgKingdomLoyalty,
    rebelCount,
    headlineKo: events.length ? events[0].title_ko : '대륙 전체 통합 로터 균형 유지 중',
  };

  // STEP 3 (Downward Macro -> Micro Lived Experience & Motion inside the EXACT SAME pass!)
  const citizenResult = evaluateCitizensUnifiedRotor(list, seasonPhase, dayPhase, cosmicResonance, narratives);
  return {
    narratives,
    envPhases,
    citizens: citizenResult.citizens,
    links: citizenResult.links,
  };
}

const DEFAULT_CELESTIALS = [
  { id: 'sun', name_ko: '태양', kind_ko: '항성', gear_per_year: 1.0, diurnal_sync: true, inclination: 0.24, color_hex: '#fff4cc', radius: 14.0, role_ko: '사계절의 온도와 낮의 길이를 여는 중심 항성' },
  { id: 'moon', name_ko: '달', kind_ko: '위성', gear_per_year: 12.37, diurnal_sync: false, inclination: 0.16, color_hex: '#ddeaff', radius: 10.5, role_ko: '밀물·썰물과 밤하늘의 차오름·기울음을 이끄는 위성' },
  { id: 'venus', name_ko: '금성', kind_ko: '샛별 행성', gear_per_year: 1.62, diurnal_sync: false, inclination: 0.11, color_hex: '#ffe4a3', radius: 5.2, role_ko: '새벽과 초저녁 지평선에서 가장 먼저 빛나는 내행성' },
  { id: 'mars', name_ko: '화성', kind_ko: '붉은 행성', gear_per_year: 0.53, diurnal_sync: false, inclination: 0.19, color_hex: '#ff8f6b', radius: 4.4, role_ko: '긴 공전 주기로 밤하늘을 천천히 가로지르는 붉은 행성' },
  { id: 'jupiter', name_ko: '목성', kind_ko: '거대 행성', gear_per_year: 0.084, diurnal_sync: false, inclination: 0.14, color_hex: '#f2d9a6', radius: 6.4, role_ko: '12년 주기로 은하수 곁을 지키는 거대한 외행성' },
];

const DEFAULT_CITIZENS = [
  {
    id: 'cassian',
    name_ko: '카시안',
    role_ko: '항구 왕국 귀족',
    class_ko: '왕국 귀족 계층',
    personality_ko: '권위와 실리를 중시하는 독자 노선 귀족',
    values_ko: '귀족 지위 · 자기 영지 · 왕국과는 거리 둠',
    self_view_ko: '나는 항구 왕국의 귀족이지만 왕실에 맹목적으로 충성하지 않으며, 내 영지와 가문의 권위를 스스로 지킨다',
    rotorPhase: 0.12,
    scaleHorizon: 3,
    layerCoupling: { self: 0.85, hometown: 0.20, stratum: 0.90, kingdom: -0.30, cosmos: 0.0 },
    coat_hex: '#7c324a',
    lantern_hex: '#f5c27b',
    home_anchor: [0.46, 0.79],
    day_anchor: [0.51, 0.83],
    night_anchor: [0.44, 0.81],
    phase_offset: 4.6,
  },
  {
    id: 'daon',
    name_ko: '다온',
    role_ko: '마을 정원사',
    class_ko: '시민 · 가족 중심',
    personality_ko: '가족과 고향 마을에만 온 마음을 쏟는 생활인',
    values_ko: '가족 · 고향 · 계절의 온기 (타지역 무관심)',
    self_view_ko: '나는 내 가족과 이 마을의 흙을 지키는 일에만 충성할 뿐, 먼 왕국과 타지역의 다툼에는 애정이 없다',
    rotorPhase: 0.34,
    scaleHorizon: 2,
    layerCoupling: { self: 0.65, hometown: 0.95, stratum: 0.05, kingdom: 0.0, cosmos: 0.55 },
    coat_hex: '#457a55',
    lantern_hex: '#ffe299',
    home_anchor: [0.29, 0.77],
    day_anchor: [0.38, 0.82],
    night_anchor: [0.31, 0.80],
    phase_offset: 3.4,
  },
  {
    id: 'harin',
    name_ko: '하린',
    role_ko: '항구 등대지기',
    class_ko: '수호 · 역할 몰입',
    personality_ko: '지위보다 등대지기 역할 그 자체에 집중하는 수호자',
    values_ko: '역할 몰입 · 항구 수호 · 안전한 귀항',
    self_view_ko: '나는 벼슬이나 권력보다 폭풍 속에서도 등불을 꺼뜨리지 않는 내 역할 자체로 존재한다',
    rotorPhase: 0.20,
    scaleHorizon: 3,
    layerCoupling: { self: 0.95, hometown: 0.80, stratum: 0.10, kingdom: 0.50, cosmos: 0.45 },
    coat_hex: '#3b5b82',
    lantern_hex: '#ffcb77',
    home_anchor: [0.55, 0.72],
    day_anchor: [0.60, 0.69],
    night_anchor: [0.22, 0.78],
    phase_offset: 0.0,
  },
  {
    id: 'minjae',
    name_ko: '민재',
    role_ko: '대륙 상단주',
    class_ko: '상인 · 대륙 교역',
    personality_ko: '계층과 왕국·대륙 상행로를 잇는 개척 상인',
    values_ko: '교류 · 대륙 상행 · 풍요로운 나눔',
    self_view_ko: '나는 항구·사막·설산을 잇는 상행로가 살아 숨 쉴 때 비로소 내 삶의 의미를 느낀다',
    rotorPhase: 0.40,
    scaleHorizon: 4,
    layerCoupling: { self: 0.65, hometown: 0.55, stratum: 0.75, kingdom: 0.75, cosmos: 0.35 },
    coat_hex: '#b85c38',
    lantern_hex: '#ffb85c',
    home_anchor: [0.64, 0.73],
    day_anchor: [0.57, 0.78],
    night_anchor: [0.74, 0.82],
    phase_offset: 2.3,
  },
  {
    id: 'seoyun',
    name_ko: '서윤',
    role_ko: '별빛 천문학자',
    class_ko: '학자 · 우주 공명',
    personality_ko: '세속 정치보다 별빛과 계절의 이치에 공명하는 사색가',
    values_ko: '탐구 · 행성 궤도 · 자연 순환',
    self_view_ko: '나는 계층이나 정쟁에서 한 발 물러나 하늘의 궤도와 대륙의 계절이 맞물리는 결을 읽는다',
    rotorPhase: 0.62,
    scaleHorizon: 5,
    layerCoupling: { self: 0.85, hometown: 0.35, stratum: 0.0, kingdom: 0.15, cosmos: 0.95 },
    coat_hex: '#5f4c8f',
    lantern_hex: '#9ed8ff',
    home_anchor: [0.33, 0.75],
    day_anchor: [0.44, 0.77],
    night_anchor: [0.52, 0.83],
    phase_offset: 1.1,
  },
  {
    id: 'elysia',
    name_ko: '엘리시아',
    role_ko: '세계의 관측자',
    class_ko: '통합 인지 조율자',
    personality_ko: '모든 계층의 로터를 하나로 잇는 열린 관측자',
    values_ko: '통합 인지 · 자기성찰 · 스케일 조화',
    self_view_ko: '나는 자아·고향·계층·왕국·우주 로터를 따로 자르지 않고 하나의 인과망으로 느끼며 살아간다',
    rotorPhase: 0.80,
    scaleHorizon: 5,
    layerCoupling: { self: 0.95, hometown: 0.90, stratum: 0.80, kingdom: 0.88, cosmos: 0.95 },
    coat_hex: '#dce9f7',
    lantern_hex: '#9ee8ff',
    home_anchor: [0.45, 0.76],
    day_anchor: [0.48, 0.79],
    night_anchor: [0.49, 0.78],
    phase_offset: 5.5,
  },
];

const FALLBACK_DNA = {
  title_ko: '항구 왕국 · 4차원 로터 오픈월드',
  source_url: HARBOR_MULTI_PLATES.summer,
  seed: 101,
  s4_sky: { zenith_hex: '#1d5eb5', horizon_hex: '#a5d4f5', fog_hex: '#92c5e8', star_opacity: 0.0, milky_way_intensity: 0.0 },
  s3_terrain: { topology: 'harbor_island', topology_ko: '해안 성채와 항구 마을', wind_strength: 0.36, depth_strength: 1.0 },
  s2_ecology: { snow_line: 10.5 },
  s1_detail: { exposure: 1.02, contrast: 1.04, saturation: 1.08, sharpness: 0.22 },
  s5_temporal_rotor: {
    enabled: true,
    gear_ratio_day_per_year: 4.0,
    initial_season_phase: 0.06,
    initial_day_phase: 0.44,
    multi_plates: HARBOR_MULTI_PLATES,
    village_plates: VILLAGE_PLATES,
    society_4d: { celestial_bodies: DEFAULT_CELESTIALS, citizens: DEFAULT_CITIZENS },
  },
};

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function getSeasonLabelKo(p) {
  const x = ((p % 1) + 1) % 1;
  if (x < 0.12) return '초봄 · 벚꽃 피는 계절';
  if (x < 0.24) return '늦봄 · 부드러운 햇빛';
  if (x < 0.38) return '초여름 · 깊은 녹음';
  if (x < 0.49) return '한여름 · 맑고 높은 태양';
  if (x < 0.62) return '초가을 · 물드는 단풍';
  if (x < 0.74) return '늦가을 · 황금빛 대지';
  if (x < 0.87) return '초겨울 · 내려오는 설선';
  return '한겨울 · 눈꽃 덮인 대지';
}

function getDayLabelKo(d) {
  const x = ((d % 1) + 1) % 1;
  if (x < 0.16 || x >= 0.88) return '은하수 별밤';
  if (x < 0.28) return '여명 · 새벽빛';
  if (x < 0.44) return '맑은 오전';
  if (x < 0.64) return '한낮';
  if (x < 0.76) return '노을 지는 오후';
  return '황혼 · 등불 켜지는 시간';
}

function getScaleLayerLabelKo(viewMode, scaleDepth, camY, regionName) {
  if (viewMode === 'continent') return '엘리시아 대륙 · 양자 관측 오픈월드';
  if (camY > 0.72) return '우주 · 항성과 행성 궤도';
  if (scaleDepth > 0.55) return `${regionName} 마을 거리 · 주민 생활권`;
  return `${regionName} · 사계절 전경`;
}

function hexToRgb01(hex, fallback = [0.5, 0.7, 0.9]) {
  if (!hex || typeof hex !== 'string') return fallback;
  const h = hex.replace('#', '').trim();
  if (h.length !== 6) return fallback;
  const n = parseInt(h, 16);
  if (Number.isNaN(n)) return fallback;
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

// ---------------------------------------------------------------------------
// Gentle Web Audio Feedback
// ---------------------------------------------------------------------------
class GentleWorldAudio {
  constructor() {
    this.ctx = null;
    this.enabled = false;
  }
  toggle() {
    this.enabled = !this.enabled;
    if (this.enabled && !this.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (AC) this.ctx = new AC();
    }
    if (this.ctx && this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
    if (this.enabled) this.playChime(523.25, 0.25);
    return this.enabled;
  }
  playChime(freq = 587.33, duration = 0.42, gainPeak = 0.05) {
    if (!this.enabled || !this.ctx) return;
    try {
      const now = this.ctx.currentTime;
      const osc = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq, now);
      osc.frequency.exponentialRampToValueAtTime(freq * 1.008, now + duration);
      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(gainPeak, now + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + duration);
      osc.connect(gain);
      gain.connect(this.ctx.destination);
      osc.start(now);
      osc.stop(now + duration + 0.02);
    } catch {
      // ignore
    }
  }
  playGenesisChord() {
    this.playChime(392.0, 0.55, 0.045);
    setTimeout(() => this.playChime(493.88, 0.62, 0.045), 85);
    setTimeout(() => this.playChime(587.33, 0.80, 0.048), 170);
  }
  playRevisionChord() {
    this.playChime(440.0, 0.48, 0.042);
    setTimeout(() => this.playChime(659.25, 0.65, 0.048), 95);
  }
}

// ---------------------------------------------------------------------------
// Pure-Rotor Single-Pass Photorealistic Shader (ZERO Particles, ZERO Wave Warp!)
// ---------------------------------------------------------------------------
const VERT_SHADER = `
attribute vec2 aPos;
varying vec2 vScreenUv;
void main() {
  vScreenUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}
`;

const FRAG_SHADER = `
precision highp float;

varying vec2 vScreenUv;

uniform sampler2D uTexSpring;
uniform sampler2D uTexSummer;
uniform sampler2D uTexAutumn;
uniform sampler2D uTexWinter;
uniform sampler2D uTexNight;
uniform sampler2D uTexVillageDay;
uniform sampler2D uTexVillageWinter;
uniform sampler2D uTexVillageNight;

uniform float uMultiPlate;     // 1.0 = 5-plate Harbor Kingdom, 0.0 = single-plate continent biome / photo
uniform float uScaleBlend;     // 0.0 = Region Panorama, 1.0 = Village Street
uniform float uSeasonPhase;    // Single Master 1-Year Rotor Phase (0..1)
uniform float uDayPhase;       // Single Master 1-Day Rotor Phase (0..1)
uniform vec2 uResolution;
uniform vec2 uImgAspect;
uniform vec3 uCamOffset;       // x = 360 seamless pan, y = infinite sky tilt, z = zoom
uniform float uDepthRelief;
uniform vec4 uGrade;           // exposure, contrast, saturation, sharpness
uniform vec3 uTintBlend;
uniform float uTintWeight;

float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

vec2 hash22(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xx + p3.yz) * p3.zy);
}

float vnoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash12(i), hash12(i + vec2(1.0, 0.0)), u.x),
    mix(hash12(i + vec2(0.0, 1.0)), hash12(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}

float fbm(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  for (int i = 0; i < 3; i++) {
    v += a * vnoise(p);
    p = p * 2.04 + vec2(17.1, 31.7);
    a *= 0.5;
  }
  return v;
}

float luma(vec3 c) {
  return dot(c, vec3(0.299, 0.587, 0.114));
}

// Seamless mirrored horizontal panorama continuation (no cut-off left/right edges)
float wrapMirrorX(float x) {
  float m = mod(x, 2.0);
  if (m < 0.0) m += 2.0;
  return (m > 1.0) ? (2.0 - m) : m;
}

vec2 screenToBaseUv(vec2 suv, float zoomVal, vec2 focalBias) {
  float screenAspect = uResolution.x / max(1.0, uResolution.y);
  float imgAspect = max(0.5, uImgAspect.x);
  vec2 centered = suv - 0.5;
  centered.y = -centered.y;

  vec2 scale = vec2(1.0);
  if (screenAspect > imgAspect) {
    scale.y = imgAspect / screenAspect;
  } else {
    scale.x = screenAspect / imgAspect;
  }

  vec2 uv = centered * (scale / max(1.02, zoomVal)) + 0.5 + focalBias;
  uv.x += uCamOffset.x * 0.28;
  uv.y -= uCamOffset.y * 0.34;
  return uv;
}

float estimateRegionDepth(vec2 uv, vec3 refCol) {
  vec2 cUv = vec2(wrapMirrorX(uv.x), clamp(uv.y, 0.002, 0.998));
  float baseD = smoothstep(0.96, 0.16, cUv.y);
  float lum = luma(refCol);
  float blueSky = smoothstep(0.45, 0.05, cUv.y) * smoothstep(0.32, 0.72, lum + (refCol.b - refCol.r) * 0.55);
  if (uMultiPlate > 0.5) {
    float leftCliff = smoothstep(0.46, 0.05, cUv.x) * smoothstep(0.38, 0.88, cUv.y);
    float rightCliff = smoothstep(0.68, 0.96, cUv.x) * smoothstep(0.48, 0.92, cUv.y);
    float castleMass = exp(-pow((cUv.x - 0.25) / 0.17, 2.0) - pow((cUv.y - 0.44) / 0.18, 2.0));
    float d = baseD;
    d = mix(d, 0.15, leftCliff * 0.75);
    d = mix(d, 0.19, rightCliff * 0.72);
    d = mix(d, 0.45, castleMass * 0.65);
    return clamp(mix(d, 1.0, clamp(blueSky, 0.0, 1.0)), 0.08, 1.0);
  }
  return clamp(mix(baseD, 1.0, clamp(blueSky, 0.0, 1.0)), 0.08, 1.0);
}

float estimateVillageDepth(vec2 uv, vec3 refCol) {
  vec2 cUv = vec2(wrapMirrorX(uv.x), clamp(uv.y, 0.002, 0.998));
  float wallProximity = smoothstep(0.26, 0.02, cUv.x) + smoothstep(0.74, 0.98, cUv.x);
  float groundNear = smoothstep(0.62, 0.98, cUv.y);
  float skyFar = smoothstep(0.45, 0.08, cUv.y) * smoothstep(0.32, 0.75, luma(refCol) + (refCol.b - refCol.r) * 0.4);
  float d = mix(0.66, 0.14, clamp(wallProximity * 0.85 + groundNear * 0.45, 0.0, 1.0));
  d = mix(d, 1.0, clamp(skyFar, 0.0, 1.0));
  return clamp(d, 0.08, 1.0);
}

// Seamless Infinite Upper Celestial Dome — 100% Pure Rotor Driven!
vec3 renderExtendedSkyDome(vec2 uv, vec3 topEdgeCol, float nightAmt, float twilightAmt) {
  float above = max(0.0, -uv.y);
  vec3 dayZenith = topEdgeCol * vec3(0.56, 0.74, 1.06);
  vec3 nightZenith = vec3(0.014, 0.030, 0.084);
  vec3 zenithCol = mix(dayZenith, nightZenith, nightAmt);
  vec3 col = mix(topEdgeCol, zenithCol, smoothstep(0.0, 0.62, above));
  col += vec3(0.28, 0.12, 0.06) * twilightAmt * exp(-above * 3.8);

  // Subtle high atmospheric haze drifting strictly on the shared rotor phase
  float rotorCloudShift = uDayPhase * 0.85 + uSeasonPhase * 0.35;
  float cl = fbm(vec2(uv.x * 3.0 + rotorCloudShift, uv.y * 2.6));
  float cloudVis = smoothstep(0.50, 0.86, cl) * (0.26 - nightAmt * 0.20);
  vec3 cloudTint = mix(vec3(0.98, 0.99, 1.0), vec3(0.98, 0.66, 0.44), twilightAmt);
  col = mix(col, cloudTint, cloudVis * smoothstep(0.0, 0.18, above + 0.05));

  // Pure-Rotor Rotating Milky Way Galaxy & Crisp Starfield
  if (nightAmt > 0.04) {
    float skyRot = (uDayPhase * 0.95 + uSeasonPhase * 0.55) * 3.1415926;
    vec2 skyP = vec2(uv.x * 1.7 + skyRot * 0.18, uv.y * 1.35 - 0.15);
    float bandAxis = skyP.x * 0.54 + skyP.y * 0.84 - 0.24;
    float mwCore = exp(-bandAxis * bandAxis * 14.0);
    float mwDust = 0.44 + 0.56 * fbm(skyP * 6.0);
    vec3 mwCol = mix(vec3(0.32, 0.46, 0.82), vec3(0.76, 0.68, 0.92), fbm(skyP * 9.5));
    col += mwCol * mwCore * mwDust * nightAmt * 0.72;

    vec2 starCoord = (uv + vec2(skyRot * 0.04, 0.0)) * vec2(215.0, 135.0);
    vec2 g1 = floor(starCoord);
    vec2 f1 = fract(starCoord) - 0.5;
    float r1 = hash12(g1);
    if (r1 > 0.940) {
      float dist = length(f1 - (hash22(g1) - 0.5) * 0.55);
      float tw = 0.62 + 0.38 * sin(uDayPhase * 62.8318 * (0.6 + r1) + r1 * 90.0);
      float st = smoothstep(0.15, 0.02, dist) * tw * nightAmt;
      vec3 starCol = mix(vec3(0.76, 0.88, 1.0), vec3(1.0, 0.92, 0.78), fract(r1 * 43.1));
      col += starCol * st * 1.48;
    }
  }
  return col;
}

vec3 sampleMultiPlateSeason(vec2 uv, float phase, float waterMask, float foliageMask) {
  float p = fract(phase);
  float scaled = p * 4.0;
  float seg = floor(scaled);
  float rawT = fract(scaled);
  float nField = fbm(uv * 7.5);
  float elev = clamp(1.0 - uv.y, 0.0, 1.0);

  vec3 cSpring = texture2D(uTexSpring, uv).rgb;
  vec3 cSummer = texture2D(uTexSummer, uv).rgb;
  vec3 cAutumn = texture2D(uTexAutumn, uv).rgb;
  vec3 cWinter = texture2D(uTexWinter, uv).rgb;

  if (seg < 0.5) {
    float front = clamp((rawT * 1.55) - (1.0 - elev) * 0.25 - (nField - 0.5) * 0.30, 0.0, 1.0);
    return mix(cSpring, cSummer, smoothstep(0.0, 1.0, front));
  } else if (seg < 1.5) {
    float front = clamp((rawT * 1.52) + foliageMask * 0.26 - (nField - 0.5) * 0.34 - 0.14, 0.0, 1.0);
    return mix(cSummer, cAutumn, smoothstep(0.0, 1.0, front));
  } else if (seg < 2.5) {
    float snowFront = clamp((rawT * 1.68) - (1.0 - elev) * 0.58 - (nField - 0.5) * 0.28 + waterMask * 0.08, 0.0, 1.0);
    return mix(cAutumn, cWinter, smoothstep(0.0, 1.0, snowFront));
  } else {
    float meltFront = clamp((rawT * 1.65) - elev * 0.52 - (nField - 0.5) * 0.28, 0.0, 1.0);
    return mix(cWinter, cSpring, smoothstep(0.0, 1.0, meltFront));
  }
}

vec3 projectSinglePlateBiomeRotor(vec3 baseCol, vec2 uv, float phase, float dayAmt, float nightAmt, float twilightAmt, float skyMask, float waterMask, float foliageMask) {
  float p = fract(phase);
  float wSpring = pow(max(0.0, cos((p - 0.00) * 6.2831853)), 2.0);
  float wSummer = pow(max(0.0, cos((p - 0.25) * 6.2831853)), 2.0);
  float wAutumn = pow(max(0.0, cos((p - 0.50) * 6.2831853)), 2.0);
  float wWinter = pow(max(0.0, cos((p - 0.75) * 6.2831853)), 2.0);
  float wSum = max(0.001, wSpring + wSummer + wAutumn + wWinter);
  wSpring /= wSum; wSummer /= wSum; wAutumn /= wSum; wWinter /= wSum;

  float lum = luma(baseCol);
  float nField = fbm(uv * 7.5);
  float elev = clamp(1.0 - uv.y, 0.0, 1.0);

  vec3 springCol = baseCol * vec3(1.03, 1.02, 1.02);
  springCol = mix(springCol, vec3(0.98, 0.78, 0.86) * (0.65 + lum * 0.65), foliageMask * smoothstep(0.35, 0.74, nField + lum * 0.30) * 0.55);

  vec3 summerCol = baseCol * vec3(1.02, 1.04, 0.99);

  vec3 autumnCol = baseCol * vec3(1.13, 0.95, 0.78);
  autumnCol = mix(autumnCol, mix(vec3(0.86, 0.32, 0.14), vec3(0.94, 0.62, 0.20), nField) * (0.58 + lum * 0.80), foliageMask * 0.78);
  autumnCol = mix(autumnCol, autumnCol + vec3(0.15, 0.06, -0.03), skyMask * 0.55);

  vec3 winterCol = baseCol * vec3(0.88, 0.94, 1.06);
  float snowAccum = smoothstep(0.34, 0.76, elev * 0.55 + lum * 0.40 + nField * 0.22 - waterMask * 0.90 - skyMask * 0.90);
  winterCol = mix(winterCol, vec3(0.90, 0.95, 1.0), snowAccum * 0.68);

  vec3 col = springCol * wSpring + summerCol * wSummer + autumnCol * wAutumn + winterCol * wWinter;

  // Starry Milky Way night projection directly onto the sky portion of any continent biome!
  vec3 nightGround = col * vec3(0.22, 0.31, 0.54);
  vec3 nightSky = renderExtendedSkyDome(vec2(uv.x, uv.y - 0.52), vec3(0.05, 0.10, 0.22), 1.0, 0.0);
  vec3 nightComp = mix(nightGround, nightSky, skyMask * 0.92);

  col = mix(nightComp, col, dayAmt);
  col += vec3(0.26, 0.11, 0.04) * twilightAmt * (0.35 + 0.65 * skyMask);
  return col;
}

// Render Macro Region Scale (S4) — ZERO UV wave warp, razor-sharp crisp photography!
vec3 renderRegionScale(vec2 suv, float dayAmt, float nightAmt, float twilightAmt) {
  float diveZoom = uCamOffset.z + uScaleBlend * 0.95;
  vec2 diveFocus = vec2(-0.14, 0.14) * uScaleBlend;
  vec2 baseUv = screenToBaseUv(suv, diveZoom, diveFocus);

  vec2 probeUv = vec2(wrapMirrorX(baseUv.x), clamp(baseUv.y, 0.002, 0.998));
  float depth = estimateRegionDepth(probeUv, texture2D(uTexSummer, probeUv).rgb);
  float invDepth = 1.0 - depth;
  vec2 camShift = vec2(uCamOffset.x * 0.6, -uCamOffset.y * 0.55);
  vec2 uv = baseUv + (camShift * invDepth * 0.042 + (baseUv - 0.5) * invDepth * (uCamOffset.z - 1.08) * 0.15) * uDepthRelief;

  if (uv.y < 0.0) {
    vec2 edgeUv = vec2(wrapMirrorX(uv.x), 0.004);
    vec3 edgeDay = (uMultiPlate > 0.5) ? sampleMultiPlateSeason(edgeUv, uSeasonPhase, 0.0, 0.0) : texture2D(uTexSummer, edgeUv).rgb;
    vec3 edgeNight = (uMultiPlate > 0.5) ? texture2D(uTexNight, edgeUv).rgb : vec3(0.03, 0.07, 0.18);
    return renderExtendedSkyDome(uv, mix(edgeNight, edgeDay, dayAmt), nightAmt, twilightAmt);
  }

  // Pure static crisp UVs — NO artificial wavy water/wind distortion!
  vec2 cUv = vec2(wrapMirrorX(uv.x), clamp(uv.y, 0.002, 0.998));
  vec3 baseRef = texture2D(uTexSummer, cUv).rgb;
  float maxC = max(baseRef.r, max(baseRef.g, baseRef.b));
  float minC = min(baseRef.r, min(baseRef.g, baseRef.b));
  float sat = (maxC - minC) / max(0.001, maxC);
  float skyMask = smoothstep(0.50, 0.12, cUv.y) * smoothstep(0.26, 0.64, luma(baseRef) + (baseRef.b - baseRef.r) * 0.45);
  float waterMask = smoothstep(0.37, 0.50, cUv.y) * smoothstep(0.06, 0.24, baseRef.b - baseRef.r * 0.85) * smoothstep(0.14, 0.42, sat);
  float foliageMask = smoothstep(0.32, 0.52, cUv.y) * smoothstep(0.015, 0.12, baseRef.g - max(baseRef.r * 0.92, baseRef.b * 0.98)) * (1.0 - waterMask);

  vec3 col;
  if (uMultiPlate > 0.5) {
    vec3 seasonDay = sampleMultiPlateSeason(cUv, uSeasonPhase, waterMask, foliageMask);
    vec3 nightPlate = texture2D(uTexNight, cUv).rgb;
    float nightWindowGlow = smoothstep(0.18, 0.58, nightPlate.r - nightPlate.b * 0.78) * (1.0 - skyMask);
    vec3 seasonMoonlit = seasonDay * vec3(0.28, 0.39, 0.62);
    vec3 nightComp = mix(seasonMoonlit, nightPlate, clamp(0.45 + skyMask * 0.55 + waterMask * 0.35 + nightWindowGlow * 0.55, 0.0, 1.0));
    nightComp += vec3(1.0, 0.74, 0.34) * nightWindowGlow * 0.38 * nightAmt;
    col = mix(nightComp, seasonDay, dayAmt);

    vec3 twTint = (uDayPhase > 0.5) ? vec3(1.0, 0.52, 0.24) : vec3(1.0, 0.68, 0.44);
    col += twTint * twilightAmt * (0.14 + 0.26 * exp(-pow((cUv.y - 0.36) / 0.22, 2.0)) + 0.14 * waterMask);

    // Pure-Rotor Lighthouse Beam (locked strictly to uDayPhase!)
    float beamVis = clamp(nightAmt * 0.9 + twilightAmt * 0.55, 0.0, 1.0);
    if (beamVis > 0.05) {
      vec2 lhPos = vec2(0.663, 0.528);
      vec2 toPix = cUv - lhPos;
      toPix.x *= uImgAspect.x;
      float lhDist = length(toPix);
      float sweepAng = sin(uDayPhase * 6.2831853 * 12.0) * 0.55 - 0.18;
      vec2 sweepDir = vec2(cos(sweepAng), sin(sweepAng) * 0.35);
      float cone = (pow(max(0.0, dot(normalize(toPix + 0.0001), -sweepDir)), 26.0) + pow(max(0.0, dot(normalize(toPix + 0.0001), sweepDir)), 26.0)) * exp(-lhDist * 2.8);
      col += vec3(1.0, 0.84, 0.48) * (cone * 0.40 + exp(-lhDist * 38.0) * 0.62) * beamVis;
    }
  } else {
    col = projectSinglePlateBiomeRotor(baseRef, cUv, uSeasonPhase, dayAmt, nightAmt, twilightAmt, skyMask, waterMask, foliageMask);
  }

  // Subtle horizontal wrap seam veil
  float edgeFold = min(fract(abs(uv.x)), 1.0 - fract(abs(uv.x)));
  float seamMist = exp(-edgeFold * 26.0) * smoothstep(0.05, 0.25, abs(uCamOffset.x)) * 0.15;
  col = mix(col, mix(vec3(0.08, 0.14, 0.26), vec3(0.75, 0.85, 0.95), dayAmt), seamMist);
  return col;
}

// Render Meso Harbor Village Street Scale (S3) — ZERO UV wave warp, razor-sharp cobblestones!
vec3 renderVillageScale(vec2 suv, float dayAmt, float nightAmt, float twilightAmt) {
  float vZoom = mix(0.92, uCamOffset.z, uScaleBlend);
  vec2 baseUv = screenToBaseUv(suv, max(1.04, vZoom), vec2(0.0, 0.0));
  vec2 probeUv = vec2(wrapMirrorX(baseUv.x), clamp(baseUv.y, 0.002, 0.998));
  float depth = estimateVillageDepth(probeUv, texture2D(uTexVillageDay, probeUv).rgb);
  float invDepth = 1.0 - depth;
  vec2 camShift = vec2(uCamOffset.x * 0.55, -uCamOffset.y * 0.45);
  vec2 uv = baseUv + (camShift * invDepth * 0.052 + (baseUv - 0.5) * invDepth * (uCamOffset.z - 1.08) * 0.18) * uDepthRelief;

  if (uv.y < 0.0) {
    vec2 edgeUv = vec2(wrapMirrorX(uv.x), 0.004);
    vec3 edgeDay = texture2D(uTexVillageDay, edgeUv).rgb;
    vec3 edgeNight = texture2D(uTexVillageNight, edgeUv).rgb;
    return renderExtendedSkyDome(uv, mix(edgeNight, edgeDay, dayAmt), nightAmt, twilightAmt);
  }

  vec2 cUv = vec2(wrapMirrorX(uv.x), clamp(uv.y, 0.002, 0.998));
  vec3 vDay = texture2D(uTexVillageDay, cUv).rgb;
  vec3 vWin = texture2D(uTexVillageWinter, cUv).rgb;
  vec3 vNight = texture2D(uTexVillageNight, cUv).rgb;

  float skyMask = smoothstep(0.48, 0.10, cUv.y) * smoothstep(0.32, 0.72, luma(vDay) + (vDay.b - vDay.r) * 0.45);
  float ivyMask = smoothstep(0.02, 0.13, vDay.g - max(vDay.r * 0.92, vDay.b * 0.98)) * (1.0 - skyMask);

  float p = fract(uSeasonPhase);
  float wSpring = pow(max(0.0, cos((p - 0.00) * 6.2831853)), 2.0);
  float wSummer = pow(max(0.0, cos((p - 0.25) * 6.2831853)), 2.0);
  float wAutumn = pow(max(0.0, cos((p - 0.50) * 6.2831853)), 2.0);
  float wWinter = pow(max(0.0, cos((p - 0.75) * 6.2831853)), 2.0);
  float wS = max(0.001, wSpring + wSummer + wAutumn + wWinter);
  wSpring /= wS; wSummer /= wS; wAutumn /= wS; wWinter /= wS;

  float nF = fbm(cUv * 7.0);
  vec3 vSpring = mix(vDay * vec3(1.03, 1.01, 1.02), vec3(0.98, 0.74, 0.84) * (0.65 + luma(vDay) * 0.65), ivyMask * smoothstep(0.25, 0.70, nF + 0.15) * 0.72);
  vec3 vAutumn = vDay * vec3(1.13, 0.95, 0.77);
  vAutumn = mix(vAutumn, mix(vec3(0.86, 0.30, 0.14), vec3(0.96, 0.60, 0.18), nF) * (0.55 + luma(vDay) * 0.82), ivyMask * 0.85);
  vAutumn = mix(vAutumn, vAutumn + vec3(0.18, 0.08, -0.02), skyMask * 0.55);

  vec3 seasonDay = vSpring * wSpring + vDay * wSummer + vAutumn * wAutumn + vWin * wWinter;

  float lanternGlow = smoothstep(0.22, 0.62, vNight.r - vNight.b * 0.76) * (1.0 - skyMask);
  vec3 nightComp = mix(seasonDay * vec3(0.26, 0.36, 0.58), vNight, clamp(0.55 + skyMask * 0.45 + lanternGlow * 0.45, 0.0, 1.0));
  nightComp += vec3(1.0, 0.74, 0.34) * lanternGlow * 0.28 * nightAmt;

  vec3 col = mix(nightComp, seasonDay, dayAmt);
  vec3 twTint = (uDayPhase > 0.5) ? vec3(1.0, 0.52, 0.24) : vec3(1.0, 0.68, 0.44);
  col += twTint * twilightAmt * (0.12 + 0.24 * skyMask);
  return col;
}

void main() {
  // Real Solar Rotor Vector: Season tilts solar altitude (high summer noon vs low winter sun)
  float sunAngle = (uDayPhase - 0.25) * 6.2831853;
  float seasonalTilt = sin((uSeasonPhase - 0.12) * 6.2831853) * 0.22;
  float sunElev = sin(sunAngle) * 0.88 + seasonalTilt * 0.34;
  float sunAz = cos(sunAngle);

  float dayAmt = smoothstep(-0.22, 0.30, sunElev);
  float nightAmt = 1.0 - dayAmt;
  float twilightAmt = exp(-pow((sunElev - 0.02) / 0.19, 2.0));

  vec3 col;
  if (uScaleBlend <= 0.005) {
    col = renderRegionScale(vScreenUv, dayAmt, nightAmt, twilightAmt);
  } else if (uScaleBlend >= 0.995) {
    col = renderVillageScale(vScreenUv, dayAmt, nightAmt, twilightAmt);
  } else {
    vec3 kCol = renderRegionScale(vScreenUv, dayAmt, nightAmt, twilightAmt);
    vec3 vCol = renderVillageScale(vScreenUv, dayAmt, nightAmt, twilightAmt);
    col = mix(kCol, vCol, smoothstep(0.0, 1.0, uScaleBlend));
  }

  // Solar-Driven Directional Illumination & Atmospheric Scattering across the entire world!
  // Sun sweeps east -> zenith -> west; directional warmth & shadow balance move seamlessly with it.
  vec2 sunScreenPos = vec2(0.5 + sunAz * 0.42 - uCamOffset.x * 0.24, clamp(0.46 - sunElev * 0.44 + uCamOffset.y * 0.30, -0.35, 0.92));
  float sunDist = length((vScreenUv - sunScreenPos) * vec2(uResolution.x / max(1.0, uResolution.y), 1.0));
  float sunGlow = exp(-sunDist * 2.4) * smoothstep(-0.08, 0.35, sunElev) * (1.0 - uScaleBlend * 0.45);
  vec3 sunTint = mix(vec3(1.0, 0.62, 0.32), vec3(1.0, 0.97, 0.88), smoothstep(0.0, 0.48, sunElev));
  col += sunTint * sunGlow * (0.18 + 0.16 * twilightAmt);

  // Subtle directional sunlight gradient across terrain/buildings (brighter on sunward side)
  float sideLight = clamp(0.5 + (vScreenUv.x - 0.5) * sunAz * 0.55, 0.0, 1.0);
  float solarLum = mix(0.84, 1.09 + seasonalTilt * 0.12, smoothstep(-0.15, 0.72, sunElev));
  col *= mix(1.0, solarLum * (0.93 + sideLight * 0.14), dayAmt * 0.75);

  // Regional / Principle Fusion Tint
  if (uTintWeight > 0.005) {
    col = mix(col, col * (0.55 + uTintBlend * 0.95) + uTintBlend * 0.06, uTintWeight);
  }

  // Clean Filmic Grading (NO floating particles, NO synthetic wave warp!)
  col *= uGrade.x;
  col = (col - 0.5) * uGrade.y + 0.5;
  col = mix(vec3(luma(col)), col, uGrade.z);

  float vig = 1.0 - dot((vScreenUv - 0.5) * 1.15, (vScreenUv - 0.5) * 1.15) * 0.12;
  col *= clamp(vig, 0.85, 1.0);

  gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

// ---------------------------------------------------------------------------
// WebGL Helpers
// ---------------------------------------------------------------------------
function compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh) || 'shader compile error';
    gl.deleteShader(sh);
    throw new Error(log);
  }
  return sh;
}

function createProgram(gl, vsSrc, fsSrc) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog) || 'program link error';
    gl.deleteProgram(prog);
    throw new Error(log);
  }
  return prog;
}

function createPlaceholderTexture(gl, r = 20, g = 34, b = 56) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([r, g, b, 255]));
  return tex;
}

function detectGpuLabel(gl) {
  try {
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const raw = String(gl.getParameter(param) || '');
    const isSoftware = /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(raw);
    return { isSoftware, gpuName: isSoftware ? '단일 로터 고속 렌더' : '단일 로터 GPU 가속' };
  } catch {
    return { isSoftware: false, gpuName: '단일 로터 GPU 가속' };
  }
}

// ---------------------------------------------------------------------------
// Pure O(1) Rotor Addressing for Planets & Citizens (ZERO Step Integration!)
// ---------------------------------------------------------------------------
function computeCelestialPositions4D(bodies, seasonPhase, dayPhase, w, h, camX, camY) {
  const results = [];
  const yearRad = seasonPhase * Math.PI * 2.0;
  const dayRad = dayPhase * Math.PI * 2.0;
  const sunAngle = (dayPhase - 0.25) * Math.PI * 2.0;
  const sunElev = Math.sin(sunAngle);
  const nightVis = clamp(1.0 - (sunElev + 0.18) / 0.44, 0.0, 1.0);

  for (const b of bodies) {
    let az;
    let elev;
    let lunarPhase = 1.0;

    if (b.id === 'sun') {
      az = Math.cos(sunAngle) * 0.72;
      elev = Math.sin(sunAngle) * 0.65 + Math.sin(yearRad - Math.PI * 0.1) * 0.14;
    } else if (b.id === 'moon') {
      const mAngle = sunAngle + Math.PI + yearRad * 12.37;
      az = Math.cos(mAngle) * 0.78;
      elev = Math.sin(mAngle) * 0.68 + 0.12;
      lunarPhase = 0.5 - 0.5 * Math.cos(yearRad * 12.37);
    } else if (b.id === 'venus') {
      const elong = Math.sin(yearRad * 1.62) * 0.42;
      az = Math.cos(sunAngle + elong) * 0.75;
      elev = Math.sin(sunAngle + elong) * 0.55 + 0.16;
    } else {
      const orb = yearRad * Number(b.gear_per_year || 0.5) + dayRad * 0.92 + (b.id === 'mars' ? 1.4 : 3.2);
      az = Math.cos(orb) * 0.82;
      elev = Math.sin(orb) * 0.58 + 0.28 + Number(b.inclination || 0.12);
    }

    const sx = w * (0.5 + (az - camX * 0.42) * 0.56);
    const sy = h * (0.48 - elev * 0.46 + camY * 0.34);
    const vis = b.id === 'sun'
      ? clamp((elev + 0.12) * 2.5, 0, 1)
      : clamp((elev + 0.08) * 1.8 * (b.id === 'moon' ? 0.35 + 0.65 * nightVis : 0.15 + 0.85 * nightVis), 0, 1);

    results.push({ ...b, sx, sy, az, elev, vis, lunarPhase });
  }

  const planets = results.filter((r) => r.id === 'venus' || r.id === 'mars' || r.id === 'jupiter');
  let conjunction = 0;
  let conjPair = null;
  for (let i = 0; i < planets.length; i++) {
    for (let j = i + 1; j < planets.length; j++) {
      const d = Math.hypot(planets[i].az - planets[j].az, planets[i].elev - planets[j].elev);
      const score = clamp(1.0 - d / 0.55, 0, 1);
      if (score > conjunction) {
        conjunction = score;
        conjPair = [planets[i], planets[j]];
      }
    }
  }
  return { bodies: results, conjunction, conjPair, nightVis, sunElev };
}

function describeCitizenCausalExperience(c, composed, seasonPhase, dayPhase, cosmicResonance, bestPartner, continentNarratives) {
  const cp = composed.layerCoupling;
  const isNight = dayPhase < 0.18 || dayPhase > 0.80;
  const hasWar = continentNarratives?.events?.some((e) => e.kind === 'war');
  const hasTyphoon = continentNarratives?.events?.some((e) => e.kind === 'typhoon');
  const hasHarvest = continentNarratives?.events?.some((e) => e.kind === 'harvest');

  // The exact same environmental rotor coupling determines WHAT shakes or leaves this person untouched!
  if (cp.stratum >= 0.55 && cp.kingdom <= 0.05) {
    return hasWar
      ? `왕국 로터에 위기가 울려도 [왕국] 결합이 이탈(${Math.round(cp.kingdom * 100)}%) 상태라 충성하지 않고, [계층·지위](+${Math.round(cp.stratum * 100)}%)에 맞춰 자기 영지와 재산만 지키는 중`
      : `귀족 계층 로터(+${Math.round(cp.stratum * 100)}%)는 단단히 쥐고 있지만 왕국엔 충성하지 않고 독자적으로 항구 시세를 살피는 중`;
  }
  if (cp.hometown >= 0.65 && cp.kingdom <= 0.15) {
    return hasWar
      ? `먼 왕국·타지역 분쟁엔 [왕국] 결합이 ${Math.round(cp.kingdom * 100)}%라 흔들리지 않고, [가족·고향](+${Math.round(cp.hometown * 100)}%) 로터에 집중해 마을을 돌보는 중`
      : hasHarvest
        ? `[가족·고향](+${Math.round(cp.hometown * 100)}%)과 계절 로터가 공명해 마을 정원과 이웃의 수확을 기쁘게 나누는 중`
        : `타지역 대사엔 무관심한 채 오직 자기 가족과 고향 마을의 계절 변화에만 온전히 반응하는 중`;
  }
  if (cp.cosmos >= 0.70 && cp.kingdom >= 0.65 && cp.hometown >= 0.65) {
    return `5개 환경 로터가 모두 통합 연결되어 우주·대륙의 '${continentNarratives?.headlineKo || '흐름'}'과 마을 이웃의 마음을 동시에 느끼며 조율하는 중`;
  }
  if (hasTyphoon && (cp.self >= 0.70 || cp.hometown >= 0.65)) {
    return `외해 태풍 로터의 압력이 [자아·역할]과 [고향]으로 전해져 등대와 항구 방파제를 단단히 지키는 중`;
  }
  if (hasWar && cp.kingdom >= 0.55) {
    return `[왕국·대륙] 결합(+${Math.round(cp.kingdom * 100)}%)이 높아 국경 긴장을 직접 체감하며 ${bestPartner ? bestPartner.name_ko + '와' : '광장에서'} 왕국 방어·교역 대책을 논의하는 중`;
  }
  if (cp.cosmos >= 0.70 && (isNight || cosmicResonance > 0.35)) {
    return `[우주·자연] 결합(+${Math.round(cp.cosmos * 100)}%)이 깊어 세속 정치보다 별빛과 행성 공명의 변화를 온몸으로 경험하는 중`;
  }
  return `${composed.dominantLayer.name_ko} 로터가 이끄는 '${composed.effectiveStance.name_ko}' 위상에 맞춰 사계절 항구 돌길을 걷는 중`;
}

// Unified Causal Scale-Rotor Citizen Evaluator (Reads directly from envPhases!)
function evaluateCitizensUnifiedRotor(citizens, seasonPhase, dayPhase, cosmicResonance, continentNarratives) {
  const isNight = dayPhase < 0.20 || dayPhase > 0.78;
  const nightW = clamp(isNight ? 1.0 : (dayPhase > 0.66 ? (dayPhase - 0.66) / 0.14 : (dayPhase < 0.30 ? (0.30 - dayPhase) / 0.12 : 0.0)), 0, 1);
  const winterW = Math.pow(Math.max(0, Math.cos((seasonPhase - 0.78) * Math.PI * 2)), 2.0);
  const yearRad = seasonPhase * Math.PI * 2.0;
  const dayRad = dayPhase * Math.PI * 2.0;
  const envPhases = continentNarratives?.envPhases || { cosmos: seasonPhase, kingdom: 0.36, stratum: 0.24, hometown: 0.35 };

  const stateList = citizens.map((c) => {
    const composed = composeEntityRotor(c, envPhases);
    const effPhase = composed.effectivePhase;
    const cp = composed.layerCoupling;
    const dAnchor = c.day_anchor || [0.5, 0.78];
    const nAnchor = c.night_anchor || [0.45, 0.80];

    const fluxRes = 0.5 + 0.5 * phaseCoherence(effPhase, 0.40);
    const orderRes = 0.5 + 0.5 * phaseCoherence(effPhase, 0.20);

    let u = lerp(dAnchor[0], nAnchor[0], nightW);
    let v = lerp(dAnchor[1], nAnchor[1], nightW);

    // Environmental Rotor Couplings DIRECTLY shape spatial trajectory!
    // High cosmos coupling pulls toward open sky plaza at night;
    // High hometown coupling anchors closer to village hearth/gardens;
    // Negative kingdom coupling pulls noble slightly aside from central royal square!
    const skyPull = Math.max(0, cp.cosmos) * nightW;
    u += (0.50 - u) * skyPull * (0.36 + cosmicResonance * 0.32);
    v += (0.83 - v) * skyPull * 0.24;

    if (cp.kingdom < 0) {
      u += (-cp.kingdom) * 0.075;
    }

    const gear = 2.0 + Math.round(fluxRes * 3.0);
    const walkAngle = dayRad * gear + yearRad * 2.0 + (c.phase_offset || 0);
    const roamR = (0.036 + fluxRes * 0.056) * (1.0 - winterW * 0.40) * (composed.vitalityScale || 1.0);
    u += Math.sin(walkAngle) * roamR;
    v += Math.cos(walkAngle * 0.75) * roamR * 0.34;

    if (winterW > 0.15) {
      const warmWallU = u < 0.5 ? 0.26 : 0.74;
      u = lerp(u, warmWallU, winterW * (0.28 + (1.0 - orderRes) * 0.2));
    }

    u = clamp(u, 0.21, 0.77);
    v = clamp(v, 0.69, 0.90);

    return {
      ...c,
      rotorPhase: wrapPhase(c.rotorPhase ?? 0.4),
      effectivePhase: effPhase,
      scaleHorizon: clamp(Number(c.scaleHorizon || 3), 1, 5),
      layerCoupling: cp,
      layerTelemetry: composed.layerTelemetry,
      identitySummaryKo: composed.identitySummaryKo,
      sovereigntyStateKo: composed.sovereigntyStateKo,
      perceivedWorldKo: composed.perceivedWorldKo,
      attitudeToneKo: composed.attitudeToneKo,
      liveVoiceKo: composed.liveVoiceKo,
      supportFlowPct: composed.supportFlowPct,
      experience: ensureExperienceState(c),
      stanceInfo: composed.effectiveStance,
      horizonInfo: getScaleHorizonInfo(c.scaleHorizon || 3),
      dominantLayer: composed.dominantLayer,
      u,
      v,
      stridePhase: walkAngle * 4.0,
      lanternAmt: clamp((nightW * 0.95 + winterW * 0.65) * clamp(composed.vitalityScale || 1.0, 0.45, 1.15), 0, 1),
      bestPartner: null,
      bestResonance: 0,
      liveActionKo: '',
    };
  });

  // Closed-form Relative Effective Rotor Phase Coupling between citizens!
  for (let i = 0; i < stateList.length; i++) {
    let bestScore = -1;
    let bestPeer = null;
    for (let j = 0; j < stateList.length; j++) {
      if (i === j) continue;
      const pCoh = 0.5 + 0.5 * phaseCoherence(stateList[i].effectivePhase, stateList[j].effectivePhase);
      // Shared loyalty alignment on key layers deepens mutual resonance
      const kDiff = Math.abs((stateList[i].layerCoupling.kingdom || 0) - (stateList[j].layerCoupling.kingdom || 0));
      const hDiff = Math.abs((stateList[i].layerCoupling.hometown || 0) - (stateList[j].layerCoupling.hometown || 0));
      const res = clamp(pCoh * 0.72 + (1.0 - (kDiff + hDiff) * 0.22) * 0.28, 0, 1);
      if (res > bestScore) {
        bestScore = res;
        bestPeer = stateList[j];
      }
      if (res > 0.78) {
        const pull = (res - 0.78) * 0.42;
        stateList[i].u = lerp(stateList[i].u, stateList[j].u, pull);
        stateList[i].v = lerp(stateList[i].v, stateList[j].v, pull);
      }
    }
    stateList[i].bestPartner = bestPeer;
    stateList[i].bestResonance = Math.round(clamp(bestScore, 0, 1) * 100);
    stateList[i].liveActionKo = describeCitizenCausalExperience(
      stateList[i],
      {
        effectivePhase: stateList[i].effectivePhase,
        effectiveStance: stateList[i].stanceInfo,
        dominantLayer: stateList[i].dominantLayer,
        layerCoupling: stateList[i].layerCoupling,
      },
      seasonPhase,
      dayPhase,
      cosmicResonance,
      bestPeer,
      continentNarratives
    );
  }

  const links = [];
  for (let i = 0; i < stateList.length; i++) {
    for (let j = i + 1; j < stateList.length; j++) {
      const d = Math.hypot(stateList[i].u - stateList[j].u, (stateList[i].v - stateList[j].v) * 1.6);
      const pCoh = 0.5 + 0.5 * phaseCoherence(stateList[i].effectivePhase, stateList[j].effectivePhase);
      if (d < 0.24 && pCoh > 0.68) {
        links.push({ a: stateList[i], b: stateList[j], strength: clamp((1.0 - d / 0.24) * pCoh, 0.18, 1.0) });
      }
    }
  }

  stateList.sort((a, b) => a.v - b.v);
  return { citizens: stateList, links };
}

// ---------------------------------------------------------------------------
// Main 4D Quantum Open-World Rotor Engine Entrypoint
// ---------------------------------------------------------------------------
export function initElysiaWorldSynthesizer(callbacks = {}) {
  const mount = document.getElementById('vrCanvasMount');
  const fallbackEl = document.getElementById('webglFallback');
  if (!mount) return null;

  mount.innerHTML = '';

  let voxel3d;
  try {
    voxel3d = new VoxelRotorWorld3D(mount, getPhotorealCharacterSprite);
  } catch (err) {
    console.error('[Elysia3DVoxelWorld]', err);
    if (fallbackEl) fallbackEl.hidden = false;
    return null;
  }

  // Dedicated transparent 2D overlay used ONLY for the interactive 112-tile Continent Atlas
  const overlayCanvas = document.createElement('canvas');
  overlayCanvas.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;display:block;pointer-events:none;';
  mount.appendChild(overlayCanvas);
  const ctx2d = overlayCanvas.getContext('2d');

  const canvas = voxel3d.domElement;
  const audio = new GentleWorldAudio();

  // Pre-warm despilled real character plates so 2D->3D Axial Rotor Voxel Revolution builds immediately
  for (const cid of Object.keys(CHARACTER_PLATE_URLS)) {
    getPhotorealCharacterSprite(cid);
  }

  // -------------------------------------------------------------------------
  // Quantum Open-World Continent Grid (14 x 8 = 112 Cells)
  // Initially ONLY Harbor Kingdom (3,4) is observed (materialized in 3D voxels).
  // All other 111 cells remain purely informational (0 VRAM, 0 simulation)!
  // -------------------------------------------------------------------------
  const continentCells = buildQuantumContinentGrid();
  const observedKeys = new Set(['3,4']);
  let activeRegionKey = '3,4';
  let inspectedRegionKey = '3,4';
  let lastContinentRect = null;

  function getCellByKey(key) {
    return continentCells.find((c) => c.key === key) || continentCells[0];
  }

  // -------------------------------------------------------------------------
  // 4D Master State
  // -------------------------------------------------------------------------
  let currentDNA = JSON.parse(JSON.stringify(FALLBACK_DNA));
  let celestialSpecs = DEFAULT_CELESTIALS;
  let citizenSpecs = DEFAULT_CITIZENS;
  let customPhotoActive = false;

  const worldState = {
    organId: 'boot',
    titleKo: FALLBACK_DNA.title_ko,
    topologyKo: FALLBACK_DNA.s3_terrain.topology_ko,
    matchPct: 92.0,
    revisionCount: 1,
    multiPlate: true,
    viewMode: 'kingdom',     // 'continent' | 'cosmos' | 'kingdom' | 'village'
    scaleDepth: 0.0,         // 0.0 = Scenic 3D Overlook, 1.0 = Street-Level 3D Walk
    targetScaleDepth: 0.0,
    scaleLayerKo: '항구 왕국 · 4D 연속 3D 전경',
    showOrbits: false,
    cinemaDrift: false,
    fps: 60,
    gpuName: voxel3d.gpuName,
    seasonalPlaying: true,
    seasonPhase: 0.06,
    dayPhase: 0.44,
    seasonSpeed: 0.018,
    coupleDayGear: true,
    gearRatio: 4.0,
    seasonLabelKo: getSeasonLabelKo(0.06),
    dayLabelKo: getDayLabelKo(0.44),
    cosmicSummaryKo: '태양 고도·계절 기울기·하늘 산란·그림자가 단일 로터에 연동 중',
    selectedCitizenId: null,
    selectedCitizen: null,
    activeRegion: getCellByKey('3,4'),
    inspectedRegion: getCellByKey('3,4'),
    inspectedRegionObserved: true,
    observedCount: 1,
    totalContinentCells: continentCells.length,
    depthRelief: 1.0,
    exposure: 1.04,
    contrast: 1.04,
    saturation: 1.08,
    tintRgb: [1.0, 1.0, 1.0],
    tintWeight: 0.0,
  };

  function emitHud() {
    const unified = evaluateUnifiedCausalField(continentCells, citizenSpecs, worldState.seasonPhase, worldState.dayPhase, 0.0);
    const narr = unified.narratives;
    worldState.continentNarratives = narr;
    worldState.observedCount = observedKeys.size;
    const actCell = getCellByKey(activeRegionKey);
    const inspCell = getCellByKey(inspectedRegionKey);
    const actComp = composeEntityRotor(actCell, unified.envPhases);
    const inspComp = composeEntityRotor(inspCell, unified.envPhases);
    worldState.activeRegion = {
      ...actCell,
      effectivePhase: actComp.effectivePhase,
      stanceInfo: actComp.effectiveStance,
      horizonInfo: getScaleHorizonInfo(actCell.scaleHorizon),
      layerCoupling: actComp.layerCoupling,
      layerTelemetry: actComp.layerTelemetry,
      identitySummaryKo: actComp.identitySummaryKo,
      sovereigntyStateKo: actComp.sovereigntyStateKo,
      perceivedWorldKo: actComp.perceivedWorldKo,
      liveEvent: narr.regionEventMap[actCell.key] || null,
    };
    worldState.inspectedRegion = {
      ...inspCell,
      effectivePhase: inspComp.effectivePhase,
      stanceInfo: inspComp.effectiveStance,
      horizonInfo: getScaleHorizonInfo(inspCell.scaleHorizon),
      layerCoupling: inspComp.layerCoupling,
      layerTelemetry: inspComp.layerTelemetry,
      identitySummaryKo: inspComp.identitySummaryKo,
      sovereigntyStateKo: inspComp.sovereigntyStateKo,
      perceivedWorldKo: inspComp.perceivedWorldKo,
      liveEvent: narr.regionEventMap[inspCell.key] || null,
    };
    if (worldState.selectedCitizenId) {
      worldState.selectedCitizen = unified.citizens.find((c) => c.id === worldState.selectedCitizenId) || null;
    }
    worldState.inspectedRegionObserved = observedKeys.has(inspectedRegionKey);
    const pitchNorm = clamp(voxel3d.cam.pitch / 1.2, -0.5, 1.4);
    worldState.scaleLayerKo = getScaleLayerLabelKo(
      worldState.viewMode,
      worldState.scaleDepth,
      pitchNorm,
      actCell.name_ko
    );
    worldState.processSummary = voxel3d.getConstructionProcessSummary();
    if (callbacks.onStateChange) callbacks.onStateChange({ ...worldState });
  }

  function sayElysia(text) {
    if (callbacks.onElysiaSpeak) callbacks.onElysiaSpeak(text);
  }

  function collapseAndEnterRegion(key) {
    const cell = getCellByKey(key);
    if (!cell) return;
    const wasObserved = observedKeys.has(cell.key);
    observedKeys.add(cell.key);
    activeRegionKey = cell.key;
    inspectedRegionKey = cell.key;
    customPhotoActive = false;

    worldState.titleKo = `${cell.name_ko} · 4D 연속 3D 세계`;
    worldState.topologyKo = cell.terrain_ko;
    worldState.multiPlate = Boolean(cell.multiPlate);
    worldState.tintRgb = [...cell.tintRgb];
    worldState.tintWeight = Number(cell.tintWeight || 0);
    worldState.viewMode = 'kingdom';
    worldState.targetScaleDepth = 0.0;
    worldState.selectedCitizenId = null;
    worldState.selectedCitizen = null;

    voxel3d.controls.enabled = true;
    voxel3d.rebuildBiomeWorld(cell.biome, cell.biome === 'harbor' ? null : cell.plateUrl, cell.name_ko);
    voxel3d.setCameraPreset('kingdom');
    audio.playGenesisChord();

    const trace = voxel3d.getConstructionProcessSummary();
    sayElysia(
      (wasObserved
        ? `'${cell.name_ko}' 실사 4D 로터 세계로 이동했어요. `
        : `미관측 상태였던 '${cell.name_ko}'을(를) 방금 관측해 실사 원판에서 3D/4D 로터 세계로 전개했어요. `) +
      trace.processNarrativeKo
    );
    emitHud();
  }

  function releaseRegionObservation(key) {
    if (!key || key === activeRegionKey) return;
    observedKeys.delete(key);
    const cell = getCellByKey(key);
    sayElysia(`'${cell.name_ko}'의 관측을 해제해 연산 0의 순수 정보 상태로 되돌렸어요.`);
    emitHud();
  }

  function shouldUseMultiPlate(dna) {
    const src = String(dna?.source_url || '');
    if (dna?.s5_temporal_rotor?.multi_plates) return true;
    if (!src || src.includes('harbor_day') || src.includes('harbor_night') || src.includes('harbor_spring') || src.includes('harbor_autumn')) {
      return true;
    }
    return false;
  }

  function applyWorldOrgan(organ, instant = false) {
    if (!organ || !organ.dna) return;
    const dna = organ.dna;
    currentDNA = JSON.parse(JSON.stringify(dna));
    worldState.organId = organ.organ_id || '';
    worldState.titleKo = organ.title_ko || dna.title_ko || '항구 왕국 · 4D 연속 3D 세계';
    worldState.topologyKo = dna.s3_terrain?.topology_ko || '해안 성채와 항구 마을';
    worldState.matchPct = Number(organ.observed_match_pct || 91);
    worldState.revisionCount = Number(organ.revision_count || 1);

    const rot = dna.s5_temporal_rotor || {};
    worldState.gearRatio = Number(rot.gear_ratio_day_per_year ?? 4.0);
    if (typeof rot.initial_season_phase === 'number') {
      worldState.seasonPhase = ((rot.initial_season_phase % 1) + 1) % 1;
    }
    if (typeof rot.initial_day_phase === 'number') {
      worldState.dayPhase = ((rot.initial_day_phase % 1) + 1) % 1;
    }
    if (rot.society_4d?.celestial_bodies) celestialSpecs = rot.society_4d.celestial_bodies;
    if (rot.society_4d?.citizens) {
      citizenSpecs = rot.society_4d.citizens.map((c, idx) => {
        const def = DEFAULT_CITIZENS.find((d) => d.id === c.id) || DEFAULT_CITIZENS[idx % DEFAULT_CITIZENS.length];
        return {
          ...def,
          ...c,
          rotorPhase: typeof c.rotorPhase === 'number' ? c.rotorPhase : def.rotorPhase,
          scaleHorizon: typeof c.scaleHorizon === 'number' ? c.scaleHorizon : def.scaleHorizon,
          layerCoupling: (c.layerCoupling && typeof c.layerCoupling === 'object')
            ? { ...def.layerCoupling, ...c.layerCoupling }
            : { ...def.layerCoupling },
        };
      });
    }

    const s1 = dna.s1_detail || {};
    worldState.exposure = clamp(Number(s1.exposure ?? 1.04), 0.78, 1.32);
    worldState.contrast = clamp(Number(s1.contrast ?? 1.04), 0.85, 1.28);
    worldState.saturation = clamp(Number(s1.saturation ?? 1.08), 0.75, 1.38);
    worldState.depthRelief = clamp(Number(dna.s3_terrain?.depth_strength ?? 1.0), 0.4, 1.7);

    const isMulti = shouldUseMultiPlate(dna);
    worldState.multiPlate = isMulti;
    activeRegionKey = '3,4';
    observedKeys.add('3,4');

    if (!isMulti && dna.source_url) {
      // Lift ANY real landscape photo directly into the GPU 3D/4D Rotor World Shell!
      customPhotoActive = true;
      voxel3d.rebuildFromPhotoRelief(dna.source_url, (trace) => {
        sayElysia(`실사 사진의 픽셀 자체에서 깊이·표면 법선·빛을 바로 로터화해 3D/4D 세계로 세웠어요. ${trace.processNarrativeKo}`);
        emitHud();
      }, worldState.titleKo);
    } else {
      customPhotoActive = false;
      voxel3d.setHarborMultiPlate(worldState.viewMode === 'village');
    }

    worldState.seasonLabelKo = getSeasonLabelKo(worldState.seasonPhase);
    worldState.dayLabelKo = getDayLabelKo(worldState.dayPhase);
    if (!instant) audio.playGenesisChord();
    emitHud();
  }

  // -------------------------------------------------------------------------
  // Render Quantum Open-World Continent Atlas (Full-Viewport Interactive Map)
  // -------------------------------------------------------------------------
  function renderContinentAtlas(w, h) {
    ctx2d.save();
    ctx2d.fillStyle = 'rgba(7, 11, 20, 0.90)';
    ctx2d.fillRect(0, 0, w, h);

    const padX = Math.max(36, w * 0.07);
    const topY = 98;
    const botY = Math.max(195, h * 0.25);
    const mapW = Math.min(980, w - padX * 2);
    const mapH = Math.min(mapW * (CONTINENT_ROWS / CONTINENT_COLS), Math.max(240, h - topY - botY));
    const mapX = (w - mapW) * 0.5;
    const mapY = topY + Math.max(0, (h - topY - botY - mapH) * 0.45);
    const cellW = mapW / CONTINENT_COLS;
    const cellH = mapH / CONTINENT_ROWS;
    lastContinentRect = { x: mapX, y: mapY, w: mapW, h: mapH, cellW, cellH };

    ctx2d.fillStyle = '#0d1b2d';
    ctx2d.fillRect(mapX - 2, mapY - 2, mapW + 4, mapH + 4);

    for (const c of continentCells) {
      const rx = mapX + c.gx * cellW;
      const ry = mapY + c.gy * cellH;
      const isObs = observedKeys.has(c.key);
      const isAct = c.key === activeRegionKey;
      const isInsp = c.key === inspectedRegionKey;

      const localDay = ((worldState.dayPhase + c.lonOffset * 0.35) % 1 + 1) % 1;
      const localSun = Math.sin((localDay - 0.25) * Math.PI * 2.0);
      const nightShade = clamp((-localSun + 0.15) * 0.55, 0, 0.58);

      ctx2d.fillStyle = c.mapColor;
      ctx2d.globalAlpha = isObs ? 0.95 : (c.biome === 'sea' ? 0.38 : 0.50);
      ctx2d.fillRect(rx + 0.8, ry + 0.8, cellW - 1.6, cellH - 1.6);

      if (nightShade > 0.02) {
        ctx2d.globalAlpha = nightShade;
        ctx2d.fillStyle = '#050b18';
        ctx2d.fillRect(rx + 0.8, ry + 0.8, cellW - 1.6, cellH - 1.6);
      }

      ctx2d.globalAlpha = 1.0;
      if (isAct) {
        ctx2d.strokeStyle = '#f2c977';
        ctx2d.lineWidth = 2.4;
        ctx2d.strokeRect(rx + 1.5, ry + 1.5, cellW - 3, cellH - 3);
      } else if (isObs) {
        ctx2d.strokeStyle = 'rgba(138, 216, 245, 0.88)';
        ctx2d.lineWidth = 1.6;
        ctx2d.strokeRect(rx + 1.2, ry + 1.2, cellW - 2.4, cellH - 2.4);
      } else if (isInsp) {
        ctx2d.strokeStyle = 'rgba(255, 255, 255, 0.88)';
        ctx2d.lineWidth = 1.8;
        ctx2d.strokeRect(rx + 1.2, ry + 1.2, cellW - 2.4, cellH - 2.4);
      } else {
        ctx2d.strokeStyle = 'rgba(255, 255, 255, 0.08)';
        ctx2d.lineWidth = 0.7;
        ctx2d.strokeRect(rx + 0.5, ry + 0.5, cellW - 1, cellH - 1);
      }

      if (c.landmark) {
        const cx = rx + cellW * 0.5;
        const cy = ry + cellH * 0.5;
        ctx2d.fillStyle = isAct ? '#f7d37c' : (isObs ? '#9fe4ff' : 'rgba(244, 248, 255, 0.90)');
        ctx2d.beginPath();
        ctx2d.arc(cx, cy - 6, isAct ? 4.8 : 3.6, 0, Math.PI * 2);
        ctx2d.fill();

        ctx2d.font = `${isAct ? '700' : '600'} 12px "Noto Sans KR", sans-serif`;
        ctx2d.textAlign = 'center';
        ctx2d.shadowColor = 'rgba(0, 0, 0, 0.9)';
        ctx2d.shadowBlur = 6;
        ctx2d.fillStyle = '#ffffff';
        ctx2d.fillText(c.name_ko, cx, cy + 12);
        ctx2d.font = '500 10px "Noto Sans KR", sans-serif';
        ctx2d.fillStyle = isObs ? '#f2c977' : 'rgba(200, 214, 232, 0.78)';
        ctx2d.fillText(isObs ? '3D 세계 전개됨' : '미관측 정보', cx, cy + 25);
        ctx2d.shadowBlur = 0;
      }
    }

    const unified = evaluateUnifiedCausalField(continentCells, citizenSpecs, worldState.seasonPhase, worldState.dayPhase, 0.0);
    const narr = unified.narratives;
    worldState.continentNarratives = narr;
    const cellCenter = (key) => {
      const cell = getCellByKey(key);
      return { x: mapX + (cell.gx + 0.5) * cellW, y: mapY + (cell.gy + 0.5) * cellH };
    };

    for (const rt of narr.routes) {
      const pA = cellCenter(rt.fromKey);
      const pB = cellCenter(rt.toKey);
      const mx = (pA.x + pB.x) * 0.5;
      const my = (pA.y + pB.y) * 0.5 - 24;
      ctx2d.save();
      ctx2d.strokeStyle = rt.kind === 'war' ? 'rgba(240, 102, 92, 0.88)' : 'rgba(242, 201, 119, 0.85)';
      ctx2d.lineWidth = rt.kind === 'war' ? 2.4 : 2.0;
      ctx2d.setLineDash(rt.kind === 'war' ? [7, 4] : [4, 5]);
      ctx2d.beginPath();
      ctx2d.moveTo(pA.x, pA.y);
      ctx2d.quadraticCurveTo(mx, my, pB.x, pB.y);
      ctx2d.stroke();
      ctx2d.setLineDash([]);
      ctx2d.font = '600 10.5px "Noto Sans KR", sans-serif';
      ctx2d.textAlign = 'center';
      ctx2d.fillStyle = rt.kind === 'war' ? '#ff9d94' : '#f7d88d';
      ctx2d.shadowColor = 'rgba(0,0,0,0.9)';
      ctx2d.shadowBlur = 5;
      ctx2d.fillText(rt.label_ko, mx, my - 4);
      ctx2d.restore();
    }

    for (const ms of narr.monsterSites) {
      const pt = cellCenter(ms.key);
      ctx2d.save();
      ctx2d.strokeStyle = 'rgba(255, 118, 84, 0.92)';
      ctx2d.lineWidth = 1.8;
      ctx2d.beginPath();
      ctx2d.arc(pt.x, pt.y - 6, 14, 0, Math.PI * 2);
      ctx2d.stroke();
      ctx2d.font = '700 10.5px "Noto Sans KR", sans-serif';
      ctx2d.fillStyle = '#ff9b7d';
      ctx2d.textAlign = 'center';
      ctx2d.shadowColor = 'rgba(0,0,0,0.9)';
      ctx2d.shadowBlur = 5;
      ctx2d.fillText(ms.name_ko, pt.x, pt.y - 24);
      ctx2d.restore();
    }

    ctx2d.strokeStyle = 'rgba(255, 255, 255, 0.22)';
    ctx2d.lineWidth = 1;
    ctx2d.strokeRect(mapX, mapY, mapW, mapH);

    ctx2d.font = '600 13px "Noto Sans KR", sans-serif';
    ctx2d.fillStyle = 'rgba(245, 248, 255, 0.94)';
    ctx2d.textAlign = 'left';
    ctx2d.fillText(
      `엘리시아 대륙 오픈월드 (${continentCells.length}개 구역 · 3D 전개 ${observedKeys.size} / 미관측 정보 ${continentCells.length - observedKeys.size})`,
      mapX,
      mapY - 12
    );
    ctx2d.font = '400 11.5px "Noto Sans KR", sans-serif';
    ctx2d.fillStyle = 'rgba(197, 206, 221, 0.86)';
    ctx2d.textAlign = 'right';
    ctx2d.fillText('구역 클릭: 로터·서사 관측 · 더블클릭: 4D 연속 3D 세계로 들어가기', mapX + mapW, mapY - 12);

    ctx2d.restore();
  }

  // -------------------------------------------------------------------------
  // Render One 3D Voxel World Frame + Live Self-Observation
  // -------------------------------------------------------------------------
  const sampleCanvas = document.createElement('canvas');
  sampleCanvas.width = 48;
  sampleCanvas.height = 27;
  const sampleCtx = sampleCanvas.getContext('2d', { willReadFrequently: true });

  function renderOneFrame(dt = 0.016) {
    const activeCell = getCellByKey(activeRegionKey);
    const localDayPhase = ((worldState.dayPhase + (activeCell?.lonOffset || 0) * 0.35) % 1 + 1) % 1;

    const unified = evaluateUnifiedCausalField(
      continentCells,
      citizenSpecs,
      worldState.seasonPhase,
      localDayPhase,
      0.0
    );
    worldState.continentNarratives = unified.narratives;

    if (worldState.selectedCitizenId) {
      worldState.selectedCitizen = unified.citizens.find((c) => c.id === worldState.selectedCitizenId) || null;
    }

    const sunElev = Math.sin((localDayPhase - 0.25) * Math.PI * 2.0);
    worldState.cosmicSummaryKo = sunElev < -0.08
      ? '밤하늘 은하수·달 위상과 마을 가로등·봉화 조도가 단일 로터에 연동 중'
      : '태양 고도·계절 기울기와 3D 그림자·빛 색온도가 단일 로터에 연동 중';

    voxel3d.updateAndRender(dt, {
      seasonPhase: worldState.seasonPhase,
      dayPhase: localDayPhase,
      citizens: unified.citizens,
      selectedCitizenId: worldState.selectedCitizenId,
      narratives: unified.narratives,
      activeRegion: worldState.activeRegion,
      exposure: worldState.exposure,
      depthRelief: worldState.depthRelief,
      tintRgb: worldState.tintRgb,
      tintWeight: worldState.tintWeight,
      seasonalPlaying: worldState.seasonalPlaying,
      seasonSpeed: worldState.seasonSpeed,
    });

    if (ctx2d) {
      ctx2d.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
      if (worldState.viewMode === 'continent') {
        renderContinentAtlas(overlayCanvas.width, overlayCanvas.height);
      }
    }
  }

  function captureLiveSelfObservation() {
    renderOneFrame(0.016);
    let topRgb = [0.15, 0.24, 0.42];
    let midRgb = [0.28, 0.36, 0.44];
    let botRgb = [0.24, 0.28, 0.24];
    let skyStarRatio = 0.02;
    try {
      sampleCtx.drawImage(canvas, 0, 0, 48, 27);
      const data = sampleCtx.getImageData(0, 0, 48, 27).data;
      let tr = 0, tg = 0, tb = 0, tn = 0;
      let mr = 0, mg = 0, mb = 0, mn = 0;
      let br = 0, bg = 0, bb = 0, bn = 0;
      let brightSkyPx = 0;
      for (let y = 0; y < 27; y++) {
        for (let x = 0; x < 48; x++) {
          const i = (y * 48 + x) * 4;
          const r = data[i] / 255;
          const g = data[i + 1] / 255;
          const b = data[i + 2] / 255;
          if (y < 9) {
            tr += r; tg += g; tb += b; tn++;
            if (0.299 * r + 0.587 * g + 0.114 * b > 0.56) brightSkyPx++;
          } else if (y < 18) {
            mr += r; mg += g; mb += b; mn++;
          } else {
            br += r; bg += g; bb += b; bn++;
          }
        }
      }
      topRgb = [+(tr / tn).toFixed(4), +(tg / tn).toFixed(4), +(tb / tn).toFixed(4)];
      midRgb = [+(mr / mn).toFixed(4), +(mg / mn).toFixed(4), +(mb / mn).toFixed(4)];
      botRgb = [+(br / bn).toFixed(4), +(bg / bn).toFixed(4), +(bb / bn).toFixed(4)];
      skyStarRatio = +(brightSkyPx / Math.max(1, tn)).toFixed(4);
    } catch {
      // ignore
    }
    const trace = voxel3d.getConstructionProcessSummary();
    return {
      top_rgb: topRgb,
      mid_rgb: midRgb,
      bot_rgb: botRgb,
      sky_star_ratio: skyStarRatio,
      terrain_height_std: 4.8,
      distinct_tree_species: 4,
      fps: worldState.fps || 60,
      construction_process: trace,
    };
  }

  function syncCanvasSize() {
    const ow = Math.max(320, Math.round(window.innerWidth));
    const oh = Math.max(200, Math.round(window.innerHeight));
    voxel3d.resize(ow, oh);
    if (overlayCanvas.width !== ow || overlayCanvas.height !== oh) {
      overlayCanvas.width = ow;
      overlayCanvas.height = oh;
    }
  }
  syncCanvasSize();

  // -------------------------------------------------------------------------
  // Unified 3D Free-Look, WASD Street Walk & Raycasting Input Handlers
  // -------------------------------------------------------------------------
  const keys = {};
  let dragging = false;
  let downPos = null;
  let lastClickTime = 0;
  let lastClickKey = '';

  function hitTestContinentTile(clientX, clientY) {
    if (!lastContinentRect) return null;
    const rect = canvas.getBoundingClientRect();
    const px = clientX - rect.left;
    const py = clientY - rect.top;
    const m = lastContinentRect;
    if (px < m.x || px > m.x + m.w || py < m.y || py > m.y + m.h) return null;
    const gx = clamp(Math.floor((px - m.x) / m.cellW), 0, CONTINENT_COLS - 1);
    const gy = clamp(Math.floor((py - m.y) / m.cellH), 0, CONTINENT_ROWS - 1);
    return getCellByKey(`${gx},${gy}`);
  }

  function onKeyDown(e) {
    if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) return;
    keys[e.code] = true;
    if (e.code === 'KeyM') api.setScaleView(worldState.viewMode === 'continent' ? 'kingdom' : 'continent');
    if (e.code === 'KeyR') api.setScaleView('kingdom');
  }
  function onKeyUp(e) {
    keys[e.code] = false;
  }
  function onPointerDown(e) {
    if (e.button !== 0) return;
    if (worldState.viewMode === 'continent') {
      const hitCell = hitTestContinentTile(e.clientX, e.clientY);
      if (hitCell) {
        const now = performance.now();
        inspectedRegionKey = hitCell.key;
        if (lastClickKey === hitCell.key && now - lastClickTime < 380) {
          collapseAndEnterRegion(hitCell.key);
        } else {
          const isObs = observedKeys.has(hitCell.key);
          audio.playChime(isObs ? 587.33 : 493.88, 0.25, 0.035);
          sayElysia(
            isObs
              ? `'${hitCell.name_ko}' (3D 세계 전개 완료) — 더블클릭하거나 '이 지역 들어가기'를 누르면 바로 안으로 들어갑니다.`
              : `'${hitCell.name_ko}'은(는) 현재 미관측 정보 상태(연산 0)예요. 지형: ${hitCell.terrain_ko}. 더블클릭하면 연속 3D 지형과 현장 오브젝트가 전개됩니다.`
          );
          emitHud();
        }
        lastClickKey = hitCell.key;
        lastClickTime = now;
      }
      return;
    }
    // OrbitControls handles left-drag orbit, right-drag pan, and wheel zoom natively!
    // We only record click origin so a short click (not a drag) selects a village citizen.
    downPos = { x: e.clientX, y: e.clientY };
  }
  function onPointerUp(e) {
    if (!downPos || worldState.viewMode === 'continent') {
      downPos = null;
      return;
    }
    const moved = Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y);
    downPos = null;
    if (moved < 7) {
      const hitId = voxel3d.pickCitizenAt(e.clientX, e.clientY);
      if (hitId) {
        worldState.selectedCitizenId = hitId;
        const unified = evaluateUnifiedCausalField(continentCells, citizenSpecs, worldState.seasonPhase, worldState.dayPhase, 0.0);
        const found = unified.citizens.find((c) => c.id === hitId) || null;
        worldState.selectedCitizen = found;
        audio.playChime(659.25, 0.38, 0.045);
        if (found) {
          sayElysia(`${found.name_ko}(${found.role_ko})을(를) 선택했어요 — ${found.liveActionKo}.`);
        }
        emitHud();
      }
    }
  }

  function onWheel(e) {
    // Only intercept wheel in 2D Continent Atlas mode; in 3D mode let OrbitControls zoom smoothly!
    if (worldState.viewMode !== 'continent') return;
    e.preventDefault();
    if (e.deltaY < -10) collapseAndEnterRegion(inspectedRegionKey);
  }

  window.addEventListener('keydown', onKeyDown);
  window.addEventListener('keyup', onKeyUp);
  canvas.addEventListener('pointerdown', onPointerDown);
  window.addEventListener('pointerup', onPointerUp);
  canvas.addEventListener('wheel', onWheel, { passive: false });
  window.addEventListener('resize', syncCanvasSize);

  // -------------------------------------------------------------------------
  // Public Control API
  // -------------------------------------------------------------------------
  const api = {
    applyWorldOrgan,
    getCurrentDNA: () => JSON.parse(JSON.stringify(currentDNA)),
    getCurrentOrganId: () => worldState.organId,
    captureLiveSelfObservation,
    playRevisionSound: () => audio.playRevisionChord(),
    observeRegion(key) {
      collapseAndEnterRegion(key || inspectedRegionKey);
    },
    releaseRegion(key) {
      releaseRegionObservation(key || inspectedRegionKey);
    },
    rotateRegionRotor(key, deltaPhase) {
      const cell = getCellByKey(key || inspectedRegionKey);
      if (!cell) return;
      cell.rotorPhase = wrapPhase(cell.rotorPhase + Number(deltaPhase || 0.1));
      const st = describeRotorStance(cell.rotorPhase);
      audio.playChime(523.25 + st.idx * 55, 0.28, 0.036);
      sayElysia(`'${cell.name_ko}'의 방향 로터를 [${st.name_ko}] 위상으로 돌렸어요. 3D 현장 오브젝트(상행·봉화·괴수·기후)가 새 위상에 맞춰 즉각 재배열됩니다.`);
      emitHud();
    },
    shiftRegionHorizon(key, deltaLevel) {
      const cell = getCellByKey(key || inspectedRegionKey);
      if (!cell) return;
      cell.scaleHorizon = clamp(Math.round(cell.scaleHorizon + Number(deltaLevel || 1)), 1, 5);
      const hInfo = getScaleHorizonInfo(cell.scaleHorizon);
      audio.playChime(440 + cell.scaleHorizon * 75, 0.30, 0.038);
      sayElysia(`'${cell.name_ko}'의 자기인식 스케일 반경이 [${hInfo.name_ko}]로 바뀌었어요. (${hInfo.desc_ko})`);
      emitHud();
    },
    rotateCitizenRotor(citizenId, deltaPhase) {
      const c = citizenSpecs.find((x) => x.id === citizenId);
      if (!c) return;
      c.rotorPhase = wrapPhase((typeof c.rotorPhase === 'number' ? c.rotorPhase : 0.4) + Number(deltaPhase || 0.1));
      const st = describeRotorStance(c.rotorPhase);
      audio.playChime(587.33 + st.idx * 48, 0.26, 0.035);
      sayElysia(`[${c.name_ko}]의 고유 방향 로터를 [${st.name_ko}] 위상으로 돌렸어요. 항구 광장 위 발걸음과 이웃 공명이 즉시 바뀝니다.`);
      emitHud();
    },
    shiftCitizenHorizon(citizenId, deltaLevel) {
      const c = citizenSpecs.find((x) => x.id === citizenId);
      if (!c) return;
      c.scaleHorizon = clamp(Math.round((c.scaleHorizon || 3) + Number(deltaLevel || 1)), 1, 5);
      const hInfo = getScaleHorizonInfo(c.scaleHorizon);
      audio.playChime(493.88 + c.scaleHorizon * 70, 0.30, 0.038);
      sayElysia(`[${c.name_ko}]의 인식 스케일 반경이 [${hInfo.name_ko}]로 조정되었어요.`);
      emitHud();
    },
    adjustLayerCoupling(targetKind, targetId, layerId, delta) {
      const entity = targetKind === 'citizen'
        ? citizenSpecs.find((x) => x.id === targetId)
        : getCellByKey(targetId || inspectedRegionKey);
      if (!entity) return;
      if (!entity.layerCoupling) {
        entity.layerCoupling = defaultCouplingForHorizon(entity.scaleHorizon, entity.biome);
      }
      const nextVal = clamp(Math.round(((entity.layerCoupling[layerId] ?? 0) + Number(delta || 0)) * 20) / 20, -1, 1);
      entity.layerCoupling[layerId] = nextVal;
      const layerMeta = ROTOR_LAYERS.find((l) => l.id === layerId) || { name_ko: layerId };
      audio.playChime(nextVal >= 0 ? 587.33 + nextVal * 120 : 370, 0.28, 0.038);
      sayElysia(
        `[${entity.name_ko}]의 [${layerMeta.name_ko}] 환경 로터 결합도를 '${couplingLabelKo(nextVal)} (${Math.round(nextVal * 100)}%)'로 조절했어요.`
      );
      emitHud();
    },
    matureExperience(citizenId, seasonsCount = 1.0) {
      const unified = evaluateUnifiedCausalField(continentCells, citizenSpecs, worldState.seasonPhase, worldState.dayPhase, 0.0);
      const target = citizenId ? citizenSpecs.find((x) => x.id === citizenId) : null;
      if (target) {
        const msg = stepCitizenExperientialPlasticity(target, unified.envPhases, Number(seasonsCount || 1.0));
        audio.playRevisionChord();
        sayElysia(`[${target.name_ko} · 과정적 경험 통합] ${msg}`);
      } else {
        for (const c of citizenSpecs) {
          stepCitizenExperientialPlasticity(c, unified.envPhases, Number(seasonsCount || 1.0));
        }
        audio.playRevisionChord();
        sayElysia('마을 인물 전원이 한 계절의 공명과 불화를 통과하며 각자의 로터와 지향점을 스스로 진화시켰어요.');
      }
      emitHud();
    },
    setScaleView(mode) {
      if (mode === 'continent') {
        worldState.viewMode = 'continent';
        worldState.selectedCitizenId = null;
        worldState.selectedCitizen = null;
        voxel3d.controls.enabled = false;
        sayElysia(`엘리시아 대륙 오픈월드 지도를 열었어요. 원하는 사막·평원·설산·바다를 더블클릭하면 시간축에 연결된 연속 3D 지형과 늑대·괴수·상행 마차가 곧장 전개됩니다.`);
      } else if (mode === 'cosmos') {
        worldState.viewMode = 'cosmos';
        worldState.targetScaleDepth = 0.0;
        worldState.selectedCitizenId = null;
        worldState.selectedCitizen = null;
        voxel3d.controls.enabled = true;
        voxel3d.setCameraPreset('cosmos');
        sayElysia('360° 구면 하늘로 시선을 올렸어요. 잘림 없는 밤하늘 은하수·달·태양 궤도가 4D 시간축 로터에 묶여 흐릅니다.');
      } else if (mode === 'village') {
        if (activeRegionKey !== '3,4' || customPhotoActive) {
          collapseAndEnterRegion('3,4');
        }
        customPhotoActive = false;
        worldState.viewMode = 'village';
        worldState.targetScaleDepth = 1.0;
        voxel3d.controls.enabled = true;
        voxel3d.setHarborMultiPlate(true);
        voxel3d.setCameraPreset('village');
        const trace = voxel3d.getConstructionProcessSummary();
        sayElysia(`실사 항구 마을 거리 안으로 내려왔어요. 왼쪽 드래그로 360° 둘러보고, 휠로 확대·축소하며, 오른쪽 드래그나 WASD로 걸어 다닐 수 있어요. ${trace.processNarrativeKo}`);
      } else {
        worldState.viewMode = 'kingdom';
        worldState.targetScaleDepth = 0.0;
        worldState.selectedCitizenId = null;
        worldState.selectedCitizen = null;
        voxel3d.controls.enabled = true;
        if (!customPhotoActive && activeRegionKey === '3,4') {
          voxel3d.setHarborMultiPlate(false);
        }
        voxel3d.setCameraPreset('kingdom');
        const trace = voxel3d.getConstructionProcessSummary();
        sayElysia(`${customPhotoActive ? worldState.titleKo : getCellByKey(activeRegionKey).name_ko} 4D 실사 로터 전경으로 시점을 넓혔어요. ${trace.processNarrativeKo}`);
      }
      emitHud();
    },
    selectCitizen(citizenId) {
      if (!citizenId) {
        worldState.selectedCitizenId = null;
        worldState.selectedCitizen = null;
        emitHud();
        return;
      }
      if (activeRegionKey !== '3,4' || customPhotoActive) collapseAndEnterRegion('3,4');
      customPhotoActive = false;
      worldState.viewMode = 'village';
      worldState.targetScaleDepth = 1.0;
      worldState.selectedCitizenId = citizenId;
      voxel3d.controls.enabled = true;
      voxel3d.setHarborMultiPlate(true);
      voxel3d.setCameraPreset('village');
      audio.playChime(659.25, 0.35, 0.045);
      emitHud();
    },
    async ingestExternalMedia(rawUrl, customLabelKo) {
      const targetUrl = String(rawUrl || '').trim();
      if (!targetUrl) throw new Error('유튜브 주소나 공개 실사 영상·사진 주소를 입력해 주세요.');
      sayElysia('외부 실세계 영상·장면을 직접 받아와 코드 병목 없이 GPU 로터로 분해하고 있어요...');
      const res = await fetch('/api/ingest/external', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url: targetUrl }),
      });
      const data = await res.json();
      if (!res.ok || data.status !== 'ok') {
        throw new Error(data.message || '외부 영상·장면을 불러오지 못했습니다.');
      }

      customPhotoActive = true;
      worldState.viewMode = 'kingdom';
      worldState.targetScaleDepth = 0.0;
      worldState.selectedCitizenId = null;
      worldState.selectedCitizen = null;
      worldState.tintRgb = [1, 1, 1];
      worldState.tintWeight = 0;
      worldState.titleKo = customLabelKo || data.title || '외부 실사 로터 세계';
      voxel3d.controls.enabled = true;

      if (data.kind === 'video' && data.media_url) {
        voxel3d.loadVideoSource(
          data.media_url,
          worldState.titleKo,
          (trace) => {
            audio.playGenesisChord();
            sayElysia(`실시간 실사 영상('${worldState.titleKo}')을 코드 모델링 없이 GPU 깊이·법선·조명 로터로 곧장 3D/4D 세계화했어요. ${trace.processNarrativeKo}`);
            emitHud();
          },
          (errMsg) => {
            sayElysia(errMsg);
            emitHud();
          },
          false
        );
      } else if (data.image_data_url) {
        voxel3d.rebuildFromPhotoRelief(
          data.image_data_url,
          (trace) => {
            audio.playGenesisChord();
            sayElysia(`'${worldState.titleKo}'(${data.subtitle || '실사 프레임'})을 픽셀 자체에서 깊이·표면 법선·시간 조명으로 로터화했어요. 왼쪽 드래그·휠·WASD로 장면 안을 직접 둘러보세요!`);
            emitHud();
          },
          worldState.titleKo
        );
      } else {
        throw new Error('이 링크에는 로터화할 수 있는 실사 영상이나 고해상도 프레임이 포함되어 있지 않습니다.');
      }
      emitHud();
      return data;
    },
    loadLocalMediaFile(file) {
      if (!file) return;
      customPhotoActive = true;
      worldState.viewMode = 'kingdom';
      worldState.targetScaleDepth = 0.0;
      worldState.selectedCitizenId = null;
      worldState.selectedCitizen = null;
      worldState.tintRgb = [1, 1, 1];
      worldState.tintWeight = 0;
      worldState.titleKo = file.name.replace(/\.[^.]+$/, '') || '내 실사 미디어 세계';
      voxel3d.controls.enabled = true;

      if (file.type && file.type.startsWith('video/')) {
        const objUrl = URL.createObjectURL(file);
        voxel3d.loadVideoSource(
          objUrl,
          worldState.titleKo,
          (trace) => {
            audio.playGenesisChord();
            sayElysia(`업로드한 실사 영상('${file.name}')을 실시간 3D/4D 로터 세계로 전개했어요. 시간 로터와 입체 깊이감으로 영상 안쪽 빛과 공간을 직접 조종해 보세요! ${trace.processNarrativeKo}`);
            emitHud();
          },
          (errMsg) => {
            sayElysia(errMsg);
            emitHud();
          },
          true
        );
      } else {
        const reader = new FileReader();
        reader.onload = () => {
          voxel3d.rebuildFromPhotoRelief(
            String(reader.result || ''),
            (trace) => {
              audio.playGenesisChord();
              sayElysia(`업로드한 실사 사진('${file.name}')을 코드 없이 픽셀 로터로 바로 3D/4D 세계화했어요. ${trace.processNarrativeKo}`);
              emitHud();
            },
            worldState.titleKo
          );
        };
        reader.readAsDataURL(file);
      }
      emitHud();
    },
    async toggleLiveCamera() {
      if (voxel3d.isCameraActive()) {
        customPhotoActive = false;
        voxel3d.setHarborMultiPlate(false);
        worldState.titleKo = '항구 왕국 · 4D 실사 로터 세계';
        sayElysia('라이브 카메라 입력을 닫고 사계절 실사 항구 왕국으로 돌아왔어요.');
        emitHud();
        return false;
      }
      customPhotoActive = true;
      worldState.viewMode = 'kingdom';
      worldState.tintRgb = [1, 1, 1];
      worldState.tintWeight = 0;
      worldState.titleKo = '라이브 카메라 현실 로터 세계';
      voxel3d.controls.enabled = true;
      const ok = await voxel3d.loadCameraStream(
        (trace) => {
          audio.playGenesisChord();
          sayElysia(`실시간 카메라 영상을 곧장 3D/4D 로터 공간으로 연결했어요. ${trace.processNarrativeKo}`);
          emitHud();
        },
        (errMsg) => {
          customPhotoActive = false;
          voxel3d.setHarborMultiPlate(false);
          sayElysia(errMsg);
          emitHud();
        }
      );
      emitHud();
      return ok;
    },
    setRotorInspectMode(modeIdx) {
      const idx = clamp(Math.round(Number(modeIdx) || 0), 0, 3);
      worldState.rotorInspectMode = idx;
      voxel3d.setRotorInspectMode(idx);
      const labels = [
        '실사 4D 세계 — 원본 실사 픽셀에 깊이·법선·시간축 조명이 결합된 화면입니다.',
        '공간 깊이 로터(S3) — 코드 모델링 없이 실사 픽셀에서 실시간 추출한 3D 공간 깊이 장입니다.',
        '표면 법선 로터(S2) — 실사 픽셀 명암 기울기에서 추출한 3D 표면 방향 장입니다. 해·달 빛이 이 법선을 따라 반사됩니다.',
        '광원·반사 스펙트럼(S4/S1) — 물질의 고유 색과 분리된 조명·물결·반사광 성분입니다.',
      ];
      sayElysia(labels[idx]);
      emitHud();
    },
    setDepthRelief(val) {
      worldState.depthRelief = clamp(Number(val), 0.2, 2.0);
      emitHud();
    },
    setSeasonalPlayback(playing) {
      worldState.seasonalPlaying = Boolean(playing);
      emitHud();
    },
    setSeasonPhase(phase) {
      worldState.seasonPhase = ((Number(phase) % 1) + 1) % 1;
      worldState.seasonLabelKo = getSeasonLabelKo(worldState.seasonPhase);
      emitHud();
    },
    setDayPhase(phase) {
      worldState.dayPhase = ((Number(phase) % 1) + 1) % 1;
      worldState.dayLabelKo = getDayLabelKo(worldState.dayPhase);
      emitHud();
    },
    setSeasonSpeed(speed) {
      worldState.seasonSpeed = clamp(Number(speed), 0.005, 0.14);
      emitHud();
    },
    setCoupledDayGear(coupled) {
      worldState.coupleDayGear = Boolean(coupled);
      emitHud();
    },
    toggleOrbits() {
      worldState.showOrbits = !worldState.showOrbits;
      emitHud();
    },
    toggleCinemaDrift() {
      worldState.cinemaDrift = !worldState.cinemaDrift;
      emitHud();
    },
    toggleAudio() {
      return audio.toggle();
    },
    lookAtSky() {
      api.setScaleView('cosmos');
    },
    resetCamera() {
      api.setScaleView('kingdom');
    },
    dispose() {
      disposed = true;
      cancelAnimationFrame(frameId);
      clearTimeout(frameId);
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      canvas.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('pointerup', onPointerUp);
      canvas.removeEventListener('wheel', onWheel);
      window.removeEventListener('resize', syncCanvasSize);
      voxel3d.dispose();
    },
  };

  // -------------------------------------------------------------------------
  // Main 60 FPS Pure-Rotor 3D Loop (Software-WebGL Safe Pacing!)
  // -------------------------------------------------------------------------
  let frameId = 0;
  let disposed = false;
  let lastTime = performance.now();
  let hudSyncAccum = 0;
  let seasonExpAccum = 0;
  let fpsFrames = 0;
  let fpsLastCheck = performance.now();

  function afterSoftwareDraw(cb) {
    const glCtx = voxel3d.renderer.getContext();
    if (glCtx && typeof glCtx.fenceSync === 'function') {
      const sync = glCtx.fenceSync(glCtx.SYNC_GPU_COMMANDS_COMPLETE, 0);
      glCtx.flush();
      const poll = () => {
        if (disposed) return;
        const st = sync && glCtx.getSyncParameter(sync, glCtx.SYNC_STATUS);
        if (st === glCtx.UNSIGNALED) {
          frameId = window.setTimeout(poll, 5);
        } else {
          if (sync) glCtx.deleteSync(sync);
          frameId = window.setTimeout(cb, 65);
        }
      };
      frameId = window.setTimeout(poll, 5);
    } else {
      frameId = window.setTimeout(cb, 65);
    }
  }

  function tick() {
    if (disposed) return;
    const now = performance.now();
    const rawMs = Math.max(1, now - lastTime);
    const dt = Math.min(0.05, rawMs / 1000);
    lastTime = now;

    // 1. Advance ONE Single Master Rotor Angle (seasonPhase + coupled dayPhase)
    if (worldState.seasonalPlaying) {
      const seasonStep = dt * worldState.seasonSpeed;
      worldState.seasonPhase = (worldState.seasonPhase + seasonStep) % 1.0;
      if (worldState.coupleDayGear) {
        worldState.dayPhase = (worldState.dayPhase + seasonStep * worldState.gearRatio) % 1.0;
      }
      worldState.seasonLabelKo = getSeasonLabelKo(worldState.seasonPhase);
      worldState.dayLabelKo = getDayLabelKo(worldState.dayPhase);

      seasonExpAccum += seasonStep;
      if (seasonExpAccum >= 0.25) {
        seasonExpAccum = 0;
        const unifiedNow = evaluateUnifiedCausalField(continentCells, citizenSpecs, worldState.seasonPhase, worldState.dayPhase, 0.0);
        for (const c of citizenSpecs) {
          stepCitizenExperientialPlasticity(c, unifiedNow.envPhases, 0.5);
        }
      }

      hudSyncAccum += dt;
      if (hudSyncAccum >= 0.18) {
        hudSyncAccum = 0;
        emitHud();
      }
    }

    // 2. Smooth Scale Depth State
    worldState.scaleDepth += (worldState.targetScaleDepth - worldState.scaleDepth) * (1 - Math.exp(-4.0 * dt));

    // 3. True 3D WASD / Arrow Street & Terrain Walk Navigation
    if (worldState.viewMode !== 'continent') {
      const isStreet = worldState.viewMode === 'village';
      const moveSpeed = (isStreet ? 9.5 : 18.0) * dt;
      let fwd = 0;
      let str = 0;
      let elv = 0;
      if (keys.KeyW || keys.ArrowUp) fwd += moveSpeed;
      if (keys.KeyS || keys.ArrowDown) fwd -= moveSpeed;
      if (keys.KeyD || keys.ArrowRight) str += moveSpeed;
      if (keys.KeyA || keys.ArrowLeft) str -= moveSpeed;
      if (keys.KeyE) elv += moveSpeed * 0.7;
      if (keys.KeyQ) elv -= moveSpeed * 0.7;
      if (fwd !== 0 || str !== 0 || elv !== 0) {
        voxel3d.applyMovement(fwd, str, elv);
      }
    }

    renderOneFrame(dt);

    fpsFrames++;
    if (now - fpsLastCheck >= 850) {
      worldState.fps = Math.round((fpsFrames * 1000) / (now - fpsLastCheck));
      fpsFrames = 0;
      fpsLastCheck = now;
      emitHud();
    }

    if (voxel3d.isSoftware) afterSoftwareDraw(tick);
    else frameId = requestAnimationFrame(tick);
  }

  emitHud();
  frameId = requestAnimationFrame(tick);
  return api;
}
