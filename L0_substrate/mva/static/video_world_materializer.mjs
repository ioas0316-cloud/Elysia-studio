/**
 * video_world_materializer.mjs — Elysia Hierarchical Sensory Cross-Scale Correlation & Understanding Engine
 *
 * Purpose of the Scale Hierarchy (S4 <-> S3 <-> S2 <-> S1):
 *   Not pixel error minimization, and not passive infinite looping on one clip.
 *   Each scale extracts real continuous sensory observables from live video+audio streams,
 *   computes online simultaneous & time-lagged cross-scale correlations (10x10 matrix),
 *   halts redundant weight inflation when a video loops (Loop-Saturation Guard),
 *   and cross-tests learned correlations across genuinely different real-world environments
 *   to separate:
 *     1) Universal Cross-Scale Principles (survived across >= 2 distinct environments)
 *     2) Falsified / Context-Split Rules (failed or reversed in a new environment -> differentiates physical regimes!)
 *     3) Unresolved Epistemic Gaps (high cross-scale prediction surprise still unexplained)
 */

export const CAMERA_EYE_HEIGHT = 1.65;
export const CAMERA_LOCK_FOV_DEG = 60;

export const FW = 160;
export const FH = 90;
const N_CELLS = FW * FH;

export const CHANNELS = [
  { id: 0, scale: 'S4', short: 'S4.시점', name: 'S4 시점운동', color: '#a78bfa' },
  { id: 1, scale: 'S4', short: 'S4.광도', name: 'S4 광도변동', color: '#a78bfa' },
  { id: 2, scale: 'S4', short: 'S4.질서', name: 'S4 정적질서', color: '#60a5fa' },
  { id: 3, scale: 'S3', short: 'S3.운동', name: 'S3 개체운동', color: '#f43f5e' },
  { id: 4, scale: 'S3', short: 'S3.가림', name: 'S3 전방가림', color: '#fb7185' },
  { id: 5, scale: 'S3', short: 'S3.신호', name: 'S3 신호발산', color: '#f59e0b' },
  { id: 6, scale: 'S2', short: 'S2.강체', name: 'S2 강체결합', color: '#34d399' },
  { id: 7, scale: 'S2', short: 'S2.변형', name: 'S2 내부변형', color: '#2dd4bf' },
  { id: 8, scale: 'S2', short: 'S2.경계', name: 'S2 경계밀도', color: '#38bdf8' },
  { id: 9, scale: 'S1', short: 'S1.충격', name: 'S1 가감속·음향', color: '#fbbf24' },
];
export const N_CH = CHANNELS.length; // 10
const LAG_STEPS = 8; // ~0.4s at 20 Hz

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function buildOrganicContour(pixels, cx, cy, numSectors = 22) {
  const maxR = new Float32Array(numSectors);
  const sumX = new Float32Array(numSectors);
  const sumY = new Float32Array(numSectors);
  const cnt = new Uint16Array(numSectors);

  for (let i = 0; i < pixels.length; i++) {
    const idx = pixels[i];
    const x = idx % FW;
    const y = (idx / FW) | 0;
    const dx = x - cx;
    const dy = y - cy;
    const r = Math.hypot(dx, dy);
    let ang = Math.atan2(dy, dx);
    if (ang < 0) ang += Math.PI * 2;
    const sec = Math.min(numSectors - 1, Math.floor((ang / (Math.PI * 2)) * numSectors));
    if (r >= maxR[sec] * 0.86) {
      if (r > maxR[sec]) maxR[sec] = r;
      sumX[sec] += x;
      sumY[sec] += y;
      cnt[sec]++;
    }
  }

  const pts = [];
  for (let s = 0; s < numSectors; s++) {
    const ang = ((s + 0.5) / numSectors) * Math.PI * 2;
    if (cnt[s] > 0) {
      const mx = sumX[s] / cnt[s];
      const my = sumY[s] / cnt[s];
      const rOuter = maxR[s] + 0.6;
      const px = cx + Math.cos(ang) * rOuter * 0.65 + (mx - cx) * 0.35;
      const py = cy + Math.sin(ang) * rOuter * 0.65 + (my - cy) * 0.35;
      pts.push({ x: clamp(px / FW, 0.002, 0.998), y: clamp(py / FH, 0.002, 0.998) });
    } else {
      let rEst = 1.5;
      for (let d = 1; d <= 5; d++) {
        const l = (s - d + numSectors) % numSectors;
        const r = (s + d) % numSectors;
        if (cnt[l] > 0 && cnt[r] > 0) {
          rEst = 0.5 * (maxR[l] + maxR[r]);
          break;
        }
        if (cnt[l] > 0) {
          rEst = maxR[l];
          break;
        }
        if (cnt[r] > 0) {
          rEst = maxR[r];
          break;
        }
      }
      pts.push({
        x: clamp((cx + Math.cos(ang) * rEst) / FW, 0.002, 0.998),
        y: clamp((cy + Math.sin(ang) * rEst) / FH, 0.002, 0.998),
      });
    }
  }

  for (let pass = 0; pass < 2; pass++) {
    const next = new Array(numSectors);
    for (let s = 0; s < numSectors; s++) {
      const p0 = pts[(s - 1 + numSectors) % numSectors];
      const p1 = pts[s];
      const p2 = pts[(s + 1) % numSectors];
      next[s] = { x: p1.x * 0.5 + (p0.x + p2.x) * 0.25, y: p1.y * 0.5 + (p0.y + p2.y) * 0.25 };
    }
    for (let s = 0; s < numSectors; s++) pts[s] = next[s];
  }
  return pts;
}

/**
 * Exact Online Pearson & Lagged Cross-Correlation Accumulator for one environment (10×10)
 */
class SceneCorrelationAccumulator {
  constructor(id, label) {
    this.id = id;
    this.label = label;
    this.n = 0;
    this.nLag = 0;
    this.sum = new Float64Array(N_CH);
    this.sumSq = new Float64Array(N_CH);
    this.sumProd = new Float64Array(N_CH * N_CH);
    this.lagSumX = new Float64Array(N_CH);
    this.lagSumY = new Float64Array(N_CH);
    this.lagSumSqX = new Float64Array(N_CH);
    this.lagSumSqY = new Float64Array(N_CH);
    this.lagSumProd = new Float64Array(N_CH * N_CH);
    this.corr = new Float32Array(N_CH * N_CH);
    this.lagCorr = new Float32Array(N_CH * N_CH);
    this.meanZ = new Float32Array(N_CH);
  }

  push(z, zPrevLag = null) {
    this.n++;
    for (let i = 0; i < N_CH; i++) {
      const zi = z[i];
      this.sum[i] += zi;
      this.sumSq[i] += zi * zi;
      const row = i * N_CH;
      for (let j = i; j < N_CH; j++) {
        this.sumProd[row + j] += zi * z[j];
      }
    }

    if (zPrevLag) {
      this.nLag++;
      for (let i = 0; i < N_CH; i++) {
        const xi = zPrevLag[i];
        const yi = z[i];
        this.lagSumX[i] += xi;
        this.lagSumY[i] += yi;
        this.lagSumSqX[i] += xi * xi;
        this.lagSumSqY[i] += yi * yi;
        const row = i * N_CH;
        for (let j = 0; j < N_CH; j++) {
          this.lagSumProd[row + j] += xi * z[j];
        }
      }
    }

    if (this.n >= 8) this.recompute();
  }

  recompute() {
    const invN = 1 / Math.max(1, this.n);
    const std = new Float64Array(N_CH);
    for (let i = 0; i < N_CH; i++) {
      const m = this.sum[i] * invN;
      this.meanZ[i] = m;
      const v = Math.max(0, this.sumSq[i] * invN - m * m);
      std[i] = Math.sqrt(v);
    }

    for (let i = 0; i < N_CH; i++) {
      this.corr[i * N_CH + i] = 1;
      for (let j = i + 1; j < N_CH; j++) {
        const denom = std[i] * std[j];
        let r = 0;
        if (denom > 1e-4) {
          const cov = this.sumProd[i * N_CH + j] * invN - this.meanZ[i] * this.meanZ[j];
          r = clamp(cov / denom, -1, 1);
        }
        this.corr[i * N_CH + j] = r;
        this.corr[j * N_CH + i] = r;
      }
    }

    if (this.nLag >= 10) {
      const invL = 1 / this.nLag;
      const stdX = new Float64Array(N_CH);
      const stdY = new Float64Array(N_CH);
      const meanX = new Float64Array(N_CH);
      const meanY = new Float64Array(N_CH);
      for (let i = 0; i < N_CH; i++) {
        meanX[i] = this.lagSumX[i] * invL;
        meanY[i] = this.lagSumY[i] * invL;
        stdX[i] = Math.sqrt(Math.max(0, this.lagSumSqX[i] * invL - meanX[i] * meanX[i]));
        stdY[i] = Math.sqrt(Math.max(0, this.lagSumSqY[i] * invL - meanY[i] * meanY[i]));
      }
      for (let i = 0; i < N_CH; i++) {
        for (let j = 0; j < N_CH; j++) {
          const denom = stdX[i] * stdY[j];
          let r = 0;
          if (denom > 1e-4) {
            const cov = this.lagSumProd[i * N_CH + j] * invL - meanX[i] * meanY[j];
            r = clamp(cov / denom, -1, 1);
          }
          this.lagCorr[i * N_CH + j] = r;
        }
      }
    }
  }

  toProfile() {
    this.recompute();
    return {
      id: this.id,
      label: this.label,
      samples: this.n,
      meanZ: Array.from(this.meanZ),
      corr: Array.from(this.corr),
      lagCorr: Array.from(this.lagCorr),
    };
  }
}

export class ElysiaCausalObserver {
  constructor() {
    this.w = FW;
    this.h = FH;

    this.sampleCanvas = document.createElement('canvas');
    this.sampleCanvas.width = FW;
    this.sampleCanvas.height = FH;
    this.sampleCtx = this.sampleCanvas.getContext('2d', { willReadFrequently: true });

    // Continuous sensory arrays (160×90)
    this.curR = new Float32Array(N_CELLS);
    this.curG = new Float32Array(N_CELLS);
    this.curB = new Float32Array(N_CELLS);
    this.curY = new Float32Array(N_CELLS);
    this.prevY = new Float32Array(N_CELLS);
    this.bgR = new Float32Array(N_CELLS);
    this.bgG = new Float32Array(N_CELLS);
    this.bgB = new Float32Array(N_CELLS);
    this.bgY = new Float32Array(N_CELLS);

    this.grad = new Float32Array(N_CELLS);
    this.vx = new Float32Array(N_CELLS);
    this.vy = new Float32Array(N_CELLS);
    this.relSpeed = new Float32Array(N_CELLS);
    this.fgDiff = new Float32Array(N_CELLS);
    this.stateFlux = new Float32Array(N_CELLS);
    this.visited = new Uint8Array(N_CELLS);
    this.queue = new Int32Array(N_CELLS);

    // S4 & S3 live visual structures
    this.s4 = {
      camVx: 0,
      camVy: 0,
      cameraMode: '고정 시점',
      horizonY: 0.35,
      meanLum: 0.5,
      prevMeanLum: 0.5,
      redFluxRatio: 0,
      blueOrderRatio: 1,
      yellowEntropyRatio: 0,
    };
    this.entities = [];
    this.prevMeanEntitySpeed = 0;

    // 10-Channel Hierarchical Sensory Vector Z(t) & Cross-Scale Predictions Ẑ(t)
    this.zNow = new Float32Array(N_CH);
    this.zPred = new Float32Array(N_CH);
    this.zErrEMA = new Float32Array(N_CH);
    this.zHistory = []; // ring buffer for lagged correlation Z(t - LAG_STEPS)

    // Cross-Scale Predictive Model W_global[10×10] (learned across environments, 0 on same-scale diagonal)
    this.wGlobal = new Float32Array(N_CH * N_CH);
    this.bGlobal = new Float32Array(N_CH);

    // Current Scene Correlation Accumulator + Loop-Saturation Guard
    this.currentSceneId = 'scene_0';
    this.currentSceneLabel = '초기 환경';
    this.sceneAcc = new SceneCorrelationAccumulator(this.currentSceneId, this.currentSceneLabel);
    this.prevVideoTime = -1;
    this.loopCount = 0;
    this.loopSaturated = false;
    this.sceneCommitted = false;
    this.sceneProgress = 0; // 0..1 unique observation progress before saturation
    this.onSceneSaturated = null; // callback for automatic cross-environment progression

    // Accumulated Multi-Environment Knowledge Structures
    this.sceneProfiles = []; // Array of committed SceneProfiles across distinct real-world videos
    this.universalPrinciples = []; // Tier 1: survived across >= 2 distinct environments
    this.contextSplits = []; // Tier 2: reversed/falsified between environments -> physical regime distinctions!
    this.falsifications = []; // Historical revision log
    this.epistemicGaps = []; // Tier 3: sensory dimensions still poorly explained by current correlations
    this.sceneResonances = []; // Resonance % of current stream against every experienced environment

    // Selected pair in the 10×10 Cross-Scale Matrix View
    this.selectedPair = { i: 3, j: 6 }; // default: S3.개체운동 <-> S2.강체결합
    this.matrixCellHits = [];

    // Audio state
    this.audioActive = false;
    this.lastAudioBands = new Float32Array(4);

    // Metrics & History
    this.hasPrev = false;
    this.totalUniqueFrames = 0;
    this.surprise = 0;
    this.surpriseEMA = 0;
    this.transferScorePct = 0;
    this.lastComputeMs = 0;
    this.historyMax = 160;
    this.historyTransfer = [];
    this.historySurprise = [];

    this.resetToBlankSlate(false);
  }

  resetToBlankSlate(clearKnowledge = true) {
    this.hasPrev = false;
    this.entities = [];
    this.vx.fill(0);
    this.vy.fill(0);
    this.zNow.fill(0);
    this.zPred.fill(0);
    this.zErrEMA.fill(0.25);
    this.zHistory = [];
    this.prevVideoTime = -1;
    this.loopCount = 0;
    this.loopSaturated = false;
    this.sceneCommitted = false;
    this.sceneProgress = 0;
    this.sceneAcc = new SceneCorrelationAccumulator(this.currentSceneId, this.currentSceneLabel);
    this.historyTransfer = [];
    this.historySurprise = [];
    this.surprise = 0;
    this.surpriseEMA = 0;
    this.transferScorePct = 0;

    if (clearKnowledge) {
      this.wGlobal.fill(0);
      this.bGlobal.fill(0);
      this.sceneProfiles = [];
      this.universalPrinciples = [];
      this.contextSplits = [];
      this.falsifications = [];
      this.epistemicGaps = [];
      this.sceneResonances = [];
      this.totalUniqueFrames = 0;
    }
  }

  /**
   * Switch to a new real-world environment. Commits the finished environment's correlation fingerprint
   * FIRST (if enough unique frames were observed) so Elysia immediately tests prior knowledge on the new stream!
   */
  beginEnvironment(sceneId, label) {
    if (this.sceneAcc.n >= 35 && !this.sceneCommitted) {
      this.commitCurrentScene();
    }
    this.currentSceneId = String(sceneId || `env_${Date.now()}`).slice(0, 48);
    this.currentSceneLabel = String(label || '실시간 스트림').slice(0, 80);
    this.sceneAcc = new SceneCorrelationAccumulator(this.currentSceneId, this.currentSceneLabel);
    this.hasPrev = false;
    this.entities = [];
    this.zHistory = [];
    this.prevVideoTime = -1;
    this.loopCount = 0;
    this.loopSaturated = false;
    this.sceneCommitted = false;
    this.sceneProgress = 0;
    this.prevMeanEntitySpeed = 0;
    this.synthesizeUnderstanding();
  }

  /**
   * Lock the current environment's empirical 10×10 cross-scale correlations into sceneProfiles
   * and immediately cross-verify against every previously experienced environment!
   */
  commitCurrentScene() {
    if (this.sceneAcc.n < 25) return false;
    const prof = this.sceneAcc.toProfile();
    const existingIdx = this.sceneProfiles.findIndex((p) => p.id === prof.id);

    // Before overwriting, check for direct falsifications against existing distinct environments!
    if (existingIdx < 0 && this.sceneProfiles.length > 0) {
      this._recordCrossSceneFalsifications(prof);
    }

    if (existingIdx >= 0) {
      this.sceneProfiles[existingIdx] = prof;
    } else {
      this.sceneProfiles.push(prof);
      if (this.sceneProfiles.length > 16) this.sceneProfiles.shift();
    }
    this.sceneCommitted = true;
    this.synthesizeUnderstanding();
    return true;
  }

  _recordCrossSceneFalsifications(newProf) {
    for (let i = 0; i < N_CH; i++) {
      for (let j = i + 1; j < N_CH; j++) {
        if (CHANNELS[i].scale === CHANNELS[j].scale && !(i === 3 && j === 4)) continue;
        const rNew = newProf.corr[i * N_CH + j];
        for (const oldProf of this.sceneProfiles) {
          if (oldProf.id === newProf.id) continue;
          const rOld = oldProf.corr[i * N_CH + j];
          const delta = Math.abs(rNew - rOld);
          // Strong correlation in old scene reversed or broke sharply in new scene!
          if (Math.abs(rOld) >= 0.3 && delta >= 0.5) {
            const pairName = `${CHANNELS[i].short} ↔ ${CHANNELS[j].short}`;
            const exists = this.falsifications.some(
              (f) => f.pair === pairName && f.newScene === newProf.label && f.fromScene === oldProf.label
            );
            if (!exists) {
              const lesson =
                rOld * rNew < 0
                  ? `부호 역전 (${rOld > 0 ? '+' : ''}${rOld.toFixed(2)} → ${rNew > 0 ? '+' : ''}${rNew.toFixed(2)}): 두 환경의 물리 계통 분별축 발견`
                  : `상관 붕괴 (${rOld > 0 ? '+' : ''}${rOld.toFixed(2)} → ${rNew.toFixed(2)}): [${oldProf.label}] 한정 맥락 규칙으로 축소`;
              this.falsifications.unshift({
                pair: pairName,
                fromScene: oldProf.label,
                newScene: newProf.label,
                rBefore: rOld,
                rAfter: rNew,
                lesson,
              });
              if (this.falsifications.length > 32) this.falsifications.pop();
            }
          }
        }
      }
    }
  }

  /**
   * Distill all experienced environments (+ live current scene) into 3 honest knowledge tiers:
   *   1) Universal Principles (held across >= 2 distinct environments)
   *   2) Context Splits / Falsified Overgeneralizations (differentiates physical world regimes)
   *   3) Epistemic Gaps (high cross-scale prediction error)
   */
  synthesizeUnderstanding() {
    const allProfs = [...this.sceneProfiles];
    if (this.sceneAcc.n >= 30 && !allProfs.some((p) => p.id === this.currentSceneId)) {
      allProfs.push(this.sceneAcc.toProfile());
    }

    const universals = [];
    const splits = [];

    for (let i = 0; i < N_CH; i++) {
      for (let j = i + 1; j < N_CH; j++) {
        // Focus strictly on cross-scale pairs (plus S3 motion <-> occlusion depth law)
        if (CHANNELS[i].scale === CHANNELS[j].scale && !(i === 3 && j === 4)) continue;

        const vals = [];
        for (const p of allProfs) {
          const r = p.corr[i * N_CH + j];
          const rLagFwd = p.lagCorr[i * N_CH + j];
          const rLagRev = p.lagCorr[j * N_CH + i];
          vals.push({ id: p.id, label: p.label, r, rLagFwd, rLagRev });
        }
        if (vals.length === 0) continue;

        const rList = vals.map((v) => v.r);
        const meanR = rList.reduce((a, b) => a + b, 0) / rList.length;
        const maxR = Math.max(...rList);
        const minR = Math.min(...rList);
        const spread = maxR - minR;

        // Directionality from lagged cross-correlation (who precedes whom by 0.4s?)
        const meanFwd = vals.reduce((a, b) => a + Math.abs(b.rLagFwd), 0) / vals.length;
        const meanRev = vals.reduce((a, b) => a + Math.abs(b.rLagRev), 0) / vals.length;
        const dirText =
          meanFwd > meanRev + 0.06
            ? `${CHANNELS[i].short} → ${CHANNELS[j].short} 선행`
            : meanRev > meanFwd + 0.06
              ? `${CHANNELS[j].short} → ${CHANNELS[i].short} 선행`
              : `${CHANNELS[i].short} ↔ ${CHANNELS[j].short} 동시 연동`;

        // Tier 1: Universal Principle across >= 2 environments with consistent sign!
        if (vals.length >= 2) {
          const sameSignCount = vals.filter((v) => (meanR >= 0 ? v.r >= 0.16 : v.r <= -0.16)).length;
          if (sameSignCount >= 2 && Math.abs(meanR) >= 0.24 && spread < 0.55) {
            universals.push({
              i,
              j,
              pair: `${CHANNELS[i].short} ↔ ${CHANNELS[j].short}`,
              dirText,
              meanR,
              agreeCount: sameSignCount,
              totalScenes: vals.length,
              vals,
            });
            continue;
          }
          // Tier 2: Context Split / Regime Discriminator (strong divergence across environments)
          if (spread >= 0.45 && Math.max(Math.abs(maxR), Math.abs(minR)) >= 0.28) {
            const hiScene = vals.reduce((a, b) => (b.r > a.r ? b : a));
            const loScene = vals.reduce((a, b) => (b.r < a.r ? b : a));
            splits.push({
              i,
              j,
              pair: `${CHANNELS[i].short} ↔ ${CHANNELS[j].short}`,
              spread,
              hiScene: hiScene.label,
              hiR: hiScene.r,
              loScene: loScene.label,
              loR: loScene.r,
              vals,
            });
          }
        }
      }
    }

    universals.sort((a, b) => Math.abs(b.meanR) * b.agreeCount - Math.abs(a.meanR) * a.agreeCount);
    splits.sort((a, b) => b.spread - a.spread);

    this.universalPrinciples = universals.slice(0, 10);
    this.contextSplits = splits.slice(0, 10);

    // Tier 3: Epistemic Gaps (sensory dimensions currently least explained by cross-scale model)
    const gaps = [];
    for (let i = 0; i < N_CH; i++) {
      if (this.zErrEMA[i] > 0.16) {
        gaps.push({
          id: i,
          name: CHANNELS[i].name,
          err: this.zErrEMA[i],
        });
      }
    }
    gaps.sort((a, b) => b.err - a.err);
    this.epistemicGaps = gaps.slice(0, 4);

    // Cross-Scene Structural Resonance (cosine similarity between current live 10×10 correlation structure & past scenes)
    const curCorr = this.sceneAcc.corr;
    const resonances = [];
    for (const prof of this.sceneProfiles) {
      let dot = 0;
      let na = 0;
      let nb = 0;
      for (let i = 0; i < N_CH; i++) {
        for (let j = i + 1; j < N_CH; j++) {
          if (CHANNELS[i].scale === CHANNELS[j].scale) continue;
          const a = curCorr[i * N_CH + j];
          const b = prof.corr[i * N_CH + j];
          dot += a * b;
          na += a * a;
          nb += b * b;
        }
      }
      const sim = na > 1e-4 && nb > 1e-4 ? dot / Math.sqrt(na * nb) : 0;
      resonances.push({
        id: prof.id,
        label: prof.label,
        samples: prof.samples,
        resonancePct: Math.round(clamp((sim + 1) * 50, 0, 100)),
        rawSim: sim,
      });
    }
    resonances.sort((a, b) => b.resonancePct - a.resonancePct);
    this.sceneResonances = resonances;
  }

  exportBrainState() {
    this.synthesizeUnderstanding();
    return {
      version: 4,
      total_unique_frames: this.totalUniqueFrames,
      transfer_score_pct: Math.round(this.transferScorePct * 10) / 10,
      scene_profiles: this.sceneProfiles.map((p) => ({
        id: p.id,
        label: p.label,
        samples: p.samples,
        mean_z: p.meanZ,
        corr: p.corr,
        lag_corr: p.lagCorr,
      })),
      global_weights: Array.from(this.wGlobal, (v) => Math.round(v * 10000) / 10000),
      falsifications: this.falsifications.slice(0, 32).map((f) => ({
        pair: f.pair,
        from_scene: f.fromScene,
        new_scene: f.newScene,
        r_before: f.rBefore,
        r_after: f.rAfter,
        lesson: f.lesson,
      })),
    };
  }

  importBrainState(state) {
    if (!state || state.version !== 4) return false;
    this.totalUniqueFrames = Math.max(0, Number(state.total_unique_frames) || 0);
    if (Array.isArray(state.global_weights) && state.global_weights.length === N_CH * N_CH) {
      for (let i = 0; i < N_CH * N_CH; i++) {
        this.wGlobal[i] = Number.isFinite(state.global_weights[i]) ? state.global_weights[i] : 0;
      }
    }
    if (Array.isArray(state.scene_profiles)) {
      this.sceneProfiles = state.scene_profiles
        .filter((sp) => sp && Array.isArray(sp.corr) && sp.corr.length === N_CH * N_CH)
        .map((sp) => ({
          id: String(sp.id || ''),
          label: String(sp.label || ''),
          samples: Number(sp.samples) || 0,
          meanZ: Array.isArray(sp.mean_z) ? sp.mean_z : new Array(N_CH).fill(0),
          corr: sp.corr,
          lagCorr: Array.isArray(sp.lag_corr) && sp.lag_corr.length === N_CH * N_CH ? sp.lag_corr : new Array(N_CH * N_CH).fill(0),
        }));
    }
    if (Array.isArray(state.falsifications)) {
      this.falsifications = state.falsifications.map((f) => ({
        pair: String(f.pair || ''),
        fromScene: String(f.from_scene || ''),
        newScene: String(f.new_scene || ''),
        rBefore: Number(f.r_before) || 0,
        rAfter: Number(f.r_after) || 0,
        lesson: String(f.lesson || ''),
      }));
    }
    this.synthesizeUnderstanding();
    return true;
  }

  handleCanvasClick(canvas, clientX, clientY, mode) {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const px = (clientX - rect.left) * dpr;
    const py = (clientY - rect.top) * dpr;

    if (mode === 'matrix') {
      for (const cell of this.matrixCellHits) {
        if (px >= cell.x && px <= cell.x + cell.w && py >= cell.y && py <= cell.y + cell.h) {
          if (cell.i !== cell.j) {
            this.selectedPair = { i: Math.min(cell.i, cell.j), j: Math.max(cell.i, cell.j) };
            return { type: 'pair', i: this.selectedPair.i, j: this.selectedPair.j };
          }
        }
      }
    }
    return null;
  }

  /**
   * Process one real video frame (+ optional real Web Audio FFT bands).
   * Enforces Loop-Saturation Guard so repeating the same clip never inflates learning!
   */
  stepFrame(videoEl, audioBands = null, audioIsLive = false) {
    if (!videoEl || videoEl.readyState < 2 || !videoEl.videoWidth || !videoEl.videoHeight) {
      return false;
    }

    const t0 = performance.now();

    // 0. LOOP-SATURATION DETECTION (Stop faking learning on repeated video loops!)
    const isLiveStream = !Number.isFinite(videoEl.duration) || videoEl.duration <= 0;
    if (!isLiveStream) {
      const ct = videoEl.currentTime;
      if (this.prevVideoTime > 1.5 && ct < this.prevVideoTime - 0.8) {
        this.loopCount++;
        if (!this.loopSaturated && this.sceneAcc.n >= 35) {
          this.loopSaturated = true;
          this.sceneProgress = 1;
          this.commitCurrentScene();
          if (typeof this.onSceneSaturated === 'function') {
            this.onSceneSaturated(this.currentSceneId, this.currentSceneLabel);
          }
        }
      }
      this.prevVideoTime = ct;
      if (!this.loopSaturated) {
        const durTarget = Math.min(videoEl.duration, 14);
        this.sceneProgress = clamp(Math.max(ct / Math.max(1, durTarget), this.sceneAcc.n / 180), 0, 1);
        if (this.sceneAcc.n >= 180) {
          this.loopSaturated = true;
          this.sceneProgress = 1;
          this.commitCurrentScene();
          if (typeof this.onSceneSaturated === 'function') {
            this.onSceneSaturated(this.currentSceneId, this.currentSceneLabel);
          }
        }
      }
    } else {
      // Live YouTube/Screen capture stream never loops identically — keep updating continuously!
      this.loopSaturated = false;
      this.sceneProgress = clamp(this.sceneAcc.n / 120, 0, 1);
    }

    // 1. Sample frame at 160×90
    this.sampleCtx.drawImage(videoEl, 0, 0, FW, FH);
    const rgba = this.sampleCtx.getImageData(0, 0, FW, FH).data;

    let lumSum = 0;
    let sceneDelta = 0;
    for (let i = 0; i < N_CELLS; i++) {
      const o = i * 4;
      const r = rgba[o] / 255;
      const g = rgba[o + 1] / 255;
      const b = rgba[o + 2] / 255;
      const y = 0.299 * r + 0.587 * g + 0.114 * b;
      if (this.hasPrev) {
        sceneDelta += Math.abs(y - this.curY[i]);
        this.prevY[i] = this.curY[i];
      } else {
        this.prevY[i] = y;
        this.bgR[i] = r;
        this.bgG[i] = g;
        this.bgB[i] = b;
        this.bgY[i] = y;
      }
      this.curR[i] = r;
      this.curG[i] = g;
      this.curB[i] = b;
      this.curY[i] = y;
      lumSum += y;
    }
    this.s4.prevMeanLum = this.s4.meanLum;
    this.s4.meanLum = lumSum / N_CELLS;
    if (this.hasPrev && sceneDelta / N_CELLS > 0.24) {
      this.bgR.set(this.curR);
      this.bgG.set(this.curG);
      this.bgB.set(this.curB);
      this.bgY.set(this.curY);
    }

    // 2. Spatial gradients + Dense Lucas-Kanade Optical Flow
    let edgeSum = 0;
    for (let y = 1; y < FH - 1; y++) {
      const row = y * FW;
      for (let x = 1; x < FW - 1; x++) {
        const idx = row + x;
        const ix = 0.5 * (this.curY[idx + 1] - this.curY[idx - 1]);
        const iy = 0.5 * (this.curY[idx + FW] - this.curY[idx - FW]);
        const g = Math.hypot(ix, iy);
        this.grad[idx] = g;
        edgeSum += g;
      }
    }

    const sVx = [];
    const sVy = [];
    if (this.hasPrev) {
      for (let by = 0; by < FH; by += 4) {
        for (let bx = 0; bx < FW; bx += 4) {
          let sxx = 0.008;
          let syy = 0.008;
          let sxy = 0;
          let sxt = 0;
          let syt = 0;
          const yEnd = Math.min(FH - 1, by + 4);
          const xEnd = Math.min(FW - 1, bx + 4);
          for (let y = Math.max(1, by); y < yEnd; y++) {
            const row = y * FW;
            for (let x = Math.max(1, bx); x < xEnd; x++) {
              const idx = row + x;
              const ix = 0.5 * (this.curY[idx + 1] - this.curY[idx - 1]);
              const iy = 0.5 * (this.curY[idx + FW] - this.curY[idx - FW]);
              const it = this.curY[idx] - this.prevY[idx];
              sxx += ix * ix;
              syy += iy * iy;
              sxy += ix * iy;
              sxt += ix * it;
              syt += iy * it;
            }
          }
          const det = sxx * syy - sxy * sxy;
          let bvx = 0;
          let bvy = 0;
          if (det > 1e-5) {
            bvx = clamp(-(syy * sxt - sxy * syt) / det, -5.0, 5.0);
            bvy = clamp(-(sxx * syt - sxy * sxt) / det, -5.0, 5.0);
          }
          sVx.push(bvx);
          sVy.push(bvy);
          for (let y = by; y < Math.min(FH, by + 4); y++) {
            const row = y * FW;
            for (let x = bx; x < Math.min(FW, bx + 4); x++) {
              const idx = row + x;
              this.vx[idx] = this.vx[idx] * 0.45 + bvx * 0.55;
              this.vy[idx] = this.vy[idx] * 0.45 + bvy * 0.55;
            }
          }
        }
      }
    }

    // 3. S4 Ego-Motion Separation & Field Classification
    if (sVx.length > 0) {
      sVx.sort((a, b) => a - b);
      sVy.sort((a, b) => a - b);
      const m = sVx.length >> 1;
      this.s4.camVx = this.s4.camVx * 0.65 + sVx[m] * 0.35;
      this.s4.camVy = this.s4.camVy * 0.65 + sVy[m] * 0.35;
    }
    const camSpeed = Math.hypot(this.s4.camVx, this.s4.camVy);
    this.s4.cameraMode = camSpeed > 0.28 ? '이동·패닝 시점' : '고정 시점';

    let redCells = 0;
    let yellowCells = 0;
    let blueCells = 0;
    let occlusionEnergy = 0;
    const bgAlpha = this.sceneAcc.n < 10 ? 0.25 : 0.035;

    for (let i = 0; i < N_CELLS; i++) {
      const rvx = this.vx[i] - this.s4.camVx;
      const rvy = this.vy[i] - this.s4.camVy;
      const spd = Math.hypot(rvx, rvy);
      this.relSpeed[i] = spd;

      const dr = Math.abs(this.curR[i] - this.bgR[i]);
      const dg = Math.abs(this.curG[i] - this.bgG[i]);
      const db = Math.abs(this.curB[i] - this.bgB[i]);
      const fg = Math.max((dr + dg + db) * 0.3333, Math.abs(this.curY[i] - this.bgY[i]));
      this.fgDiff[i] = fg;

      const chromaJump = Math.max(Math.abs(dr - dg), Math.abs(dg - db), Math.abs(db - dr));
      const tJump = Math.abs(this.curY[i] - this.prevY[i]);
      const flux = spd < 0.24 ? Math.max(chromaJump * 1.4, fg * 0.85, tJump * 1.5) : 0;
      this.stateFlux[i] = this.stateFlux[i] * 0.55 + flux * 0.45;

      // Foreground occlusion indicator: moving pixel overriding stable background color
      if (spd > 0.3 && fg > 0.14) occlusionEnergy += spd * fg;

      const a = spd < 0.22 && fg < 0.14 ? bgAlpha : 0.006;
      this.bgR[i] += a * (this.curR[i] - this.bgR[i]);
      this.bgG[i] += a * (this.curG[i] - this.bgG[i]);
      this.bgB[i] += a * (this.curB[i] - this.bgB[i]);
      this.bgY[i] += a * (this.curY[i] - this.bgY[i]);

      if (spd > 0.28 || (fg > 0.13 && spd > 0.15)) redCells++;
      else if (this.stateFlux[i] > 0.12) yellowCells++;
      else blueCells++;
    }

    this.s4.redFluxRatio = redCells / N_CELLS;
    this.s4.yellowEntropyRatio = yellowCells / N_CELLS;
    this.s4.blueOrderRatio = blueCells / N_CELLS;

    // 4. Organic S3 Contours + S2 Internal Rigidity vs Non-Rigid Deformation Measurement!
    const { entities, meanSpeed, rigidLock, deformShear, boundarySharpness } = this._extractOrganicEntitiesAndS2();
    this.entities = entities;

    const accelImpulse = Math.abs(meanSpeed - this.prevMeanEntitySpeed);
    this.prevMeanEntitySpeed = meanSpeed;

    // Audio FFT
    this.audioActive = Boolean(audioIsLive && audioBands && audioBands.length === 4);
    let audioImpulse = 0;
    if (this.audioActive) {
      for (let i = 0; i < 4; i++) this.lastAudioBands[i] = clamp(audioBands[i], 0, 1);
      audioImpulse = 0.5 * this.lastAudioBands[3] + 0.5 * (this.lastAudioBands[0] + this.lastAudioBands[1]) * 0.5;
    } else {
      this.lastAudioBands.fill(0);
    }

    // 5. ASSEMBLE 10-CHANNEL HIERARCHICAL SENSORY VECTOR Z(t) (Normalized cleanly to [0, 1])
    this.zNow[0] = clamp(camSpeed / 1.6, 0, 1); // S4 시점운동
    this.zNow[1] = clamp(Math.abs(this.s4.meanLum - this.s4.prevMeanLum) * 28 + (sceneDelta / N_CELLS) * 2.5, 0, 1); // S4 광도변동
    this.zNow[2] = clamp(this.s4.blueOrderRatio, 0, 1); // S4 정적질서
    this.zNow[3] = clamp(meanSpeed / 1.8 + this.s4.redFluxRatio * 1.4, 0, 1); // S3 개체운동
    this.zNow[4] = clamp((occlusionEnergy / N_CELLS) * 32, 0, 1); // S3 전방가림
    this.zNow[5] = clamp(this.s4.yellowEntropyRatio * 8.0, 0, 1); // S3 신호발산
    this.zNow[6] = clamp(rigidLock, 0, 1); // S2 강체결합
    this.zNow[7] = clamp(deformShear, 0, 1); // S2 내부변형
    this.zNow[8] = clamp(boundarySharpness * 6.5 + (edgeSum / N_CELLS) * 3.0, 0, 1); // S2 경계밀도
    this.zNow[9] = clamp(accelImpulse * 2.8 + (this.audioActive ? audioImpulse * 0.7 : 0), 0, 1); // S1 가감속·음향

    // 6. CROSS-SCALE PREDICTION TEST BEFORE LEARNING (Measures real Surprise & Out-of-Distribution Transfer!)
    let errSqSum = 0;
    let baselineSqSum = 0;
    for (let i = 0; i < N_CH; i++) {
      let pred = this.bGlobal[i];
      const row = i * N_CH;
      for (let j = 0; j < N_CH; j++) {
        if (CHANNELS[i].scale === CHANNELS[j].scale) continue; // STRICTLY cross-scale prediction!
        pred += this.wGlobal[row + j] * this.zNow[j];
      }
      pred = clamp(pred, 0, 1);
      this.zPred[i] = pred;
      const err = Math.abs(this.zNow[i] - pred);
      this.zErrEMA[i] = this.zErrEMA[i] * 0.92 + err * 0.08;
      errSqSum += err * err;
      const dev = this.zNow[i] - 0.5;
      baselineSqSum += dev * dev + 0.03;
    }

    const rmse = Math.sqrt(errSqSum / N_CH);
    this.surprise = clamp(rmse * 2.2, 0, 1);
    this.surpriseEMA = this.surpriseEMA * 0.88 + this.surprise * 0.12;
    const rawTransfer = clamp((1 - errSqSum / Math.max(0.05, baselineSqSum)) * 100, 0, 100);
    // Honest: transfer score is 0 if Elysia has not yet learned any weights
    this.transferScorePct = this.totalUniqueFrames < 10 ? 0 : this.transferScorePct * 0.85 + rawTransfer * 0.15;

    // 7. UPDATE CORRELATION ACCUMULATOR & CROSS-SCALE MODEL ONLY IF NOT LOOP-SATURATED!
    if (!this.loopSaturated) {
      const zLag = this.zHistory.length >= LAG_STEPS ? this.zHistory[0] : null;
      this.sceneAcc.push(this.zNow, zLag);
      this.zHistory.push(Float32Array.from(this.zNow));
      if (this.zHistory.length > LAG_STEPS) this.zHistory.shift();

      // Online cross-scale predictive gradient update (learns how S4/S3/S2/S1 predict each other)
      const lr = this.totalUniqueFrames < 60 ? 0.045 : 0.022;
      for (let i = 0; i < N_CH; i++) {
        const err = this.zNow[i] - this.zPred[i];
        this.bGlobal[i] = clamp(this.bGlobal[i] + lr * 0.5 * err, -1.5, 1.5);
        const row = i * N_CH;
        for (let j = 0; j < N_CH; j++) {
          if (CHANNELS[i].scale === CHANNELS[j].scale) continue;
          this.wGlobal[row + j] = clamp(
            this.wGlobal[row + j] * 0.9985 + lr * err * this.zNow[j],
            -2.0,
            2.0
          );
        }
      }

      this.totalUniqueFrames++;
      if (this.sceneAcc.n % 12 === 0) {
        this.synthesizeUnderstanding();
      }
    }

    this.hasPrev = true;
    this.historyTransfer.push(this.transferScorePct);
    this.historySurprise.push(this.surpriseEMA * 100);
    if (this.historyTransfer.length > this.historyMax) {
      this.historyTransfer.shift();
      this.historySurprise.shift();
    }

    this.lastComputeMs = performance.now() - t0;
    return true;
  }

  /**
   * Extract organic moving/emissive contours AND directly measure S2 internal velocity coherence:
   *   - Rigid objects (cars, buildings): all internal pixels share the same velocity -> HIGH rigidLock, LOW deformShear
   *   - Fluid/organic motion (ocean waves, wind-blown trees): internal pixels shear/oscillate -> LOW rigidLock, HIGH deformShear
   */
  _extractOrganicEntitiesAndS2() {
    this.visited.fill(0);
    const entities = [];
    const dirs = [-1, 1, -FW, FW];

    let speedSum = 0;
    let speedWeight = 0;
    let rigidSum = 0;
    let deformSum = 0;
    let edgeSharpSum = 0;
    let dynCount = 0;

    for (let y = 2; y < FH - 2; y++) {
      const row = y * FW;
      for (let x = 2; x < FW - 2; x++) {
        const seed = row + x;
        if (this.visited[seed]) continue;
        const spd = this.relSpeed[seed];
        const isRed = spd > 0.34 || (this.fgDiff[seed] > 0.14 && spd > 0.18);
        const isYellow = !isRed && this.stateFlux[seed] > 0.14 && spd < 0.25;
        if (!isRed && !isYellow) continue;

        let head = 0;
        let tail = 0;
        this.queue[tail++] = seed;
        this.visited[seed] = 1;
        const pixels = [];
        let sx = 0;
        let sy = 0;
        let svx = 0;
        let svy = 0;
        let sGrad = 0;

        const svx0 = this.vx[seed] - this.s4.camVx;
        const svy0 = this.vy[seed] - this.s4.camVy;
        const sMag0 = Math.max(0.05, Math.hypot(svx0, svy0));

        while (head < tail && pixels.length < 1800) {
          const cur = this.queue[head++];
          pixels.push(cur);
          const cx = cur % FW;
          const cy = (cur / FW) | 0;
          sx += cx;
          sy += cy;
          svx += this.vx[cur] - this.s4.camVx;
          svy += this.vy[cur] - this.s4.camVy;
          sGrad += this.grad[cur];

          for (let d = 0; d < 4; d++) {
            const nxt = cur + dirs[d];
            if (nxt < FW || nxt >= N_CELLS - FW) continue;
            const nx = nxt % FW;
            if (Math.abs(nx - cx) > 1 || this.visited[nxt]) continue;
            if (isRed) {
              const nSpd = this.relSpeed[nxt];
              if (!(nSpd > 0.22 || (this.fgDiff[nxt] > 0.11 && nSpd > 0.12))) continue;
              const nvx = this.vx[nxt] - this.s4.camVx;
              const nvy = this.vy[nxt] - this.s4.camVy;
              const nMag = Math.max(0.05, Math.hypot(nvx, nvy));
              const cos = (svx0 * nvx + svy0 * nvy) / (sMag0 * nMag);
              if (cos >= 0.3 || nMag < 0.25) {
                this.visited[nxt] = 1;
                this.queue[tail++] = nxt;
              }
            } else {
              if (this.stateFlux[nxt] > 0.095 && this.relSpeed[nxt] < 0.28) {
                this.visited[nxt] = 1;
                this.queue[tail++] = nxt;
              }
            }
          }
        }

        const minArea = isRed ? 20 : 10;
        if (pixels.length < minArea) continue;

        const n = pixels.length;
        const cx = sx / n;
        const cy = sy / n;
        const mvx = svx / n;
        const mvy = svy / n;
        const mSpd = Math.hypot(mvx, mvy);

        // Measure S2 internal velocity variance (Rigid vs Deformable/Fluid shear!)
        let vVar = 0;
        for (let i = 0; i < n; i++) {
          const idx = pixels[i];
          const dvx = this.vx[idx] - this.s4.camVx - mvx;
          const dvy = this.vy[idx] - this.s4.camVy - mvy;
          vVar += dvx * dvx + dvy * dvy;
        }
        const internalStd = Math.sqrt(vVar / n);
        const rigid = mSpd > 0.15 ? clamp(1 - internalStd / (mSpd + 0.35), 0, 1) : 0.7;
        const deform = clamp(internalStd / 1.1, 0, 1);

        if (isRed) {
          speedSum += mSpd * n;
          speedWeight += n;
          rigidSum += rigid;
          deformSum += deform;
          edgeSharpSum += sGrad / n;
          dynCount++;
        }

        entities.push({
          kind: isRed ? 'red' : 'yellow',
          cx: cx / FW,
          cy: cy / FH,
          vx: mvx,
          vy: mvy,
          speed: mSpd,
          area: n,
          rigid,
          deform,
          contour: buildOrganicContour(pixels, cx, cy, 20),
        });
      }
    }

    entities.sort((a, b) => b.area - a.area);
    return {
      entities: entities.slice(0, 14),
      meanSpeed: speedWeight > 0 ? speedSum / speedWeight : 0,
      rigidLock: dynCount > 0 ? rigidSum / dynCount : 0.5,
      deformShear: dynCount > 0 ? deformSum / dynCount : 0,
      boundarySharpness: dynCount > 0 ? edgeSharpSum / dynCount : 0,
    };
  }

  // ============================================================================
  // RENDERERS FOR THE 3 FOCUSED CROSS-SCALE CORRELATION & UNDERSTANDING VIEWS
  // ============================================================================

  renderView(canvas, videoEl, mode = 'observe') {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const cw = Math.max(320, Math.round(rect.width * dpr));
    const ch = Math.max(220, Math.round(rect.height * dpr));
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }
    const ctx = canvas.getContext('2d');
    ctx.save();
    ctx.fillStyle = '#090b0f';
    ctx.fillRect(0, 0, cw, ch);

    const pad = Math.round(12 * dpr);
    const gap = Math.round(12 * dpr);

    if (mode === 'observe') {
      this._renderObserveView(ctx, cw, ch, pad, gap, dpr, videoEl);
    } else if (mode === 'matrix') {
      this._renderMatrixView(ctx, cw, ch, pad, gap, dpr);
    } else {
      this._renderUnderstandingView(ctx, cw, ch, pad, gap, dpr);
    }
    ctx.restore();
  }

  _drawContain(ctx, src, bx, by, bw, bh) {
    const sw = src.videoWidth || src.width || FW;
    const sh = src.videoHeight || src.height || FH;
    if (!sw || !sh) return { x: bx, y: by, w: bw, h: bh };
    const scale = Math.min(bw / sw, bh / sh);
    const dw = Math.round(sw * scale);
    const dh = Math.round(sh * scale);
    const dx = Math.round(bx + (bw - dw) * 0.5);
    const dy = Math.round(by + (bh - dh) * 0.5);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(src, dx, dy, dw, dh);
    return { x: dx, y: dy, w: dw, h: dh };
  }

  _drawPanelFrame(ctx, x, y, w, h, title, rightText, accentColor, dpr) {
    const headerH = Math.round(28 * dpr);
    ctx.fillStyle = '#11151d';
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = '#222a38';
    ctx.lineWidth = Math.max(1, dpr);
    ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);

    ctx.fillStyle = '#151a24';
    ctx.fillRect(x + 1, y + 1, w - 2, headerH);
    ctx.fillStyle = accentColor;
    ctx.fillRect(x + 1, y + 1, Math.round(3 * dpr), headerH);

    ctx.font = `600 ${Math.round(12 * dpr)}px "Pretendard", system-ui, sans-serif`;
    ctx.fillStyle = '#e5ebf5';
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    ctx.fillText(title, x + Math.round(12 * dpr), y + headerH * 0.5 + 1);

    if (rightText) {
      ctx.font = `500 ${Math.round(11 * dpr)}px ui-monospace, SFMono-Regular, monospace`;
      ctx.fillStyle = '#9aa8be';
      ctx.textAlign = 'right';
      ctx.fillText(rightText, x + w - Math.round(10 * dpr), y + headerH * 0.5 + 1);
    }

    return {
      x: x + Math.round(6 * dpr),
      y: y + headerH + Math.round(6 * dpr),
      w: w - Math.round(12 * dpr),
      h: h - headerH - Math.round(12 * dpr),
    };
  }

  _renderObserveView(ctx, cw, ch, pad, gap, dpr, videoEl) {
    const rightW = Math.min(Math.round(400 * dpr), Math.floor((cw - pad * 2 - gap) * 0.38));
    const leftW = cw - pad * 2 - gap - rightW;
    const panelH = ch - pad * 2;
    const vidReady = videoEl && videoEl.readyState >= 2 && videoEl.videoWidth > 0;

    const statusBadge = this.loopSaturated
      ? '1회 완주 · 중복 루프 학습 차단됨'
      : `고유 표본 ${this.sceneAcc.n} · 진행 ${Math.round(this.sceneProgress * 100)}%`;

    const leftInner = this._drawPanelFrame(
      ctx,
      pad,
      pad,
      leftW,
      panelH,
      `실시간 계층 감각 관측 — ${this.currentSceneLabel}`,
      statusBadge,
      this.loopSaturated ? '#f59e0b' : '#38bdf8',
      dpr
    );

    if (vidReady) {
      const barSpace = 22 * dpr;
      const vr = this._drawContain(ctx, videoEl, leftInner.x, leftInner.y, leftInner.w, leftInner.h - barSpace);

      // Draw organic S3 contours colored by S2 internal physics (Rigid vs Deformable/Fluid vs Emissive)
      for (const ent of this.entities) {
        if (!ent.contour || ent.contour.length < 3) continue;
        const isFluid = ent.kind === 'red' && ent.deform > ent.rigid * 0.7;
        const stroke = ent.kind === 'yellow' ? '#f59e0b' : isFluid ? '#2dd4bf' : '#f43f5e';
        const fill =
          ent.kind === 'yellow'
            ? 'rgba(245, 158, 11, 0.15)'
            : isFluid
              ? 'rgba(45, 212, 191, 0.14)'
              : 'rgba(244, 63, 94, 0.14)';

        ctx.beginPath();
        ctx.moveTo(vr.x + ent.contour[0].x * vr.w, vr.y + ent.contour[0].y * vr.h);
        for (let i = 1; i < ent.contour.length; i++) {
          ctx.lineTo(vr.x + ent.contour[i].x * vr.w, vr.y + ent.contour[i].y * vr.h);
        }
        ctx.closePath();
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 1.6 * dpr;
        ctx.stroke();

        // Compact physical tag: 강체 vs 비강체/유체 vs 발산
        const cx = vr.x + ent.cx * vr.w;
        const cy = vr.y + ent.cy * vr.h;
        if (ent.kind === 'red' && ent.speed > 0.2) {
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 1.4 * dpr;
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(cx + ent.vx * 12 * dpr, cy + ent.vy * 12 * dpr);
          ctx.stroke();
        }
        const tag = ent.kind === 'yellow' ? '신호·발산' : isFluid ? '비강체·변형' : '강체 이동';
        ctx.font = `600 ${Math.round(9.5 * dpr)}px "Pretendard", system-ui, sans-serif`;
        const tw = ctx.measureText(tag).width + 8 * dpr;
        const th = 14 * dpr;
        ctx.fillStyle = 'rgba(9, 11, 15, 0.8)';
        ctx.fillRect(cx - tw * 0.5, cy - th - 4 * dpr, tw, th);
        ctx.fillStyle = stroke;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(tag, cx, cy - th * 0.5 - 4 * dpr);
      }

      // Bottom unique-experience progress bar (proves we do NOT blindly learn from loops!)
      const py = leftInner.y + leftInner.h - 16 * dpr;
      const pw = leftInner.w;
      ctx.fillStyle = '#18202e';
      ctx.fillRect(leftInner.x, py, pw, 12 * dpr);
      ctx.fillStyle = this.loopSaturated ? '#f59e0b' : '#10b981';
      ctx.fillRect(leftInner.x, py, Math.round(pw * this.sceneProgress), 12 * dpr);
      ctx.font = `600 ${Math.round(9.5 * dpr)}px "Pretendard", system-ui, sans-serif`;
      ctx.fillStyle = '#f8fafc';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(
        this.loopSaturated
          ? '현 환경 1회 관측 포화 완료 — 중복 루프 학습 차단 (다음 환경으로 교차 검증 권장)'
          : `고유 구간 관측 중 ${Math.round(this.sceneProgress * 100)}% (반복 구간 도달 시 자동 학습 정지 · 다음 환경 교차 검증)`,
        leftInner.x + pw * 0.5,
        py + 6 * dpr
      );
    }

    // Right Panel: 10-Channel S4/S3/S2/S1 Live Sensory Vector vs Cross-Scale Predictions + Top Live Correlations
    const rightX = pad + leftW + gap;
    const rightInner = this._drawPanelFrame(
      ctx,
      rightX,
      pad,
      rightW,
      panelH,
      '10축 계층 감각(실측 vs 타계층 예측) · 실시간 상관 도출',
      `전이 ${this.transferScorePct.toFixed(0)}% · 놀람 ${(this.surpriseEMA * 100).toFixed(0)}%`,
      '#10b981',
      dpr
    );

    let y = rightInner.y + 4 * dpr;
    const rowH = Math.max(15 * dpr, Math.min(20 * dpr, Math.floor((rightInner.h * 0.52) / N_CH)));
    const labelW = 92 * dpr;
    const barW = Math.max(60, rightInner.w - labelW - 44 * dpr);

    ctx.font = `500 ${Math.round(10 * dpr)}px ui-monospace, monospace`;
    ctx.textBaseline = 'middle';
    for (let i = 0; i < N_CH; i++) {
      const ch = CHANNELS[i];
      const cy = y + rowH * 0.5;
      ctx.fillStyle = ch.color;
      ctx.textAlign = 'left';
      ctx.fillText(ch.name, rightInner.x + 2 * dpr, cy);

      const bx = rightInner.x + labelW;
      const bh = Math.max(7 * dpr, rowH - 6 * dpr);
      ctx.fillStyle = '#18202e';
      ctx.fillRect(bx, cy - bh * 0.5, barW, bh);

      // Actual observed sensory bar
      ctx.fillStyle = ch.color;
      ctx.fillRect(bx, cy - bh * 0.5, Math.round(barW * this.zNow[i]), bh);

      // White vertical marker = Cross-Scale Predicted value Ẑ_i from OTHER scales!
      const predX = bx + Math.round(barW * this.zPred[i]);
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(predX - 1, cy - bh * 0.5 - 2, Math.max(2, 2 * dpr), bh + 4);

      ctx.fillStyle = '#9aa8be';
      ctx.textAlign = 'right';
      ctx.fillText(`${Math.round(this.zNow[i] * 100)}`, rightInner.x + rightInner.w - 2 * dpr, cy);
      y += rowH;
    }

    y += 8 * dpr;
    ctx.strokeStyle = '#232b3a';
    ctx.beginPath();
    ctx.moveTo(rightInner.x + 2 * dpr, y);
    ctx.lineTo(rightInner.x + rightInner.w - 2 * dpr, y);
    ctx.stroke();
    y += 10 * dpr;

    // Live Top Cross-Scale Correlations in Current Scene
    ctx.font = `600 ${Math.round(11 * dpr)}px "Pretendard", system-ui, sans-serif`;
    ctx.fillStyle = '#e5ebf5';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('현 환경에서 도출 중인 상위 계층 간 상관 (r)', rightInner.x + 2 * dpr, y);
    y += 18 * dpr;

    const livePairs = [];
    for (let i = 0; i < N_CH; i++) {
      for (let j = i + 1; j < N_CH; j++) {
        if (CHANNELS[i].scale === CHANNELS[j].scale && !(i === 3 && j === 4)) continue;
        const r = this.sceneAcc.corr[i * N_CH + j];
        if (Math.abs(r) >= 0.12) {
          livePairs.push({ i, j, r, lagFwd: this.sceneAcc.lagCorr[i * N_CH + j] });
        }
      }
    }
    livePairs.sort((a, b) => Math.abs(b.r) - Math.abs(a.r));

    if (livePairs.length === 0) {
      ctx.font = `500 ${Math.round(11 * dpr)}px "Pretendard", system-ui, sans-serif`;
      ctx.fillStyle = '#6b7991';
      ctx.fillText('계층 감각 표본을 수집해 상관계수를 산출 중…', rightInner.x + 2 * dpr, y);
      return;
    }

    for (const p of livePairs.slice(0, 7)) {
      if (y + 22 * dpr > rightInner.y + rightInner.h) break;
      const isPos = p.r >= 0;
      ctx.fillStyle = '#141a25';
      ctx.fillRect(rightInner.x + 2 * dpr, y, rightInner.w - 4 * dpr, 20 * dpr);
      ctx.fillStyle = isPos ? '#10b981' : '#f43f5e';
      ctx.fillRect(rightInner.x + 2 * dpr, y, 3 * dpr, 20 * dpr);

      ctx.font = `600 ${Math.round(10.5 * dpr)}px ui-monospace, monospace`;
      ctx.fillStyle = '#e5ebf5';
      ctx.textAlign = 'left';
      ctx.fillText(`${CHANNELS[p.i].short} ↔ ${CHANNELS[p.j].short}`, rightInner.x + 10 * dpr, y + 4 * dpr);

      ctx.textAlign = 'right';
      ctx.fillStyle = isPos ? '#34d399' : '#fda4af';
      ctx.fillText(
        `r = ${isPos ? '+' : ''}${p.r.toFixed(2)}  (지연 ${p.lagFwd >= 0 ? '+' : ''}${p.lagFwd.toFixed(2)})`,
        rightInner.x + rightInner.w - 8 * dpr,
        y + 4 * dpr
      );
      y += 23 * dpr;
    }
  }

  /**
   * View 2: Interactive 10×10 Cross-Scale Correlation Matrix + Cross-Environment Comparison Inspector
   */
  _renderMatrixView(ctx, cw, ch, pad, gap, dpr) {
    this.matrixCellHits = [];
    const leftW = Math.floor((cw - pad * 2 - gap) * 0.56);
    const rightW = cw - pad * 2 - gap - leftW;
    const panelH = ch - pad * 2;

    const leftInner = this._drawPanelFrame(
      ctx,
      pad,
      pad,
      leftW,
      panelH,
      '10×10 계층 간 상관 행렬 (S4·S3·S2·S1 · 셀 클릭으로 환경별 비교)',
      '녹색=양의 상관 · 적색=음의 상관 · 금테=보편 원리',
      '#a78bfa',
      dpr
    );

    const labelPad = 62 * dpr;
    const avail = Math.min(leftInner.w - labelPad - 10 * dpr, leftInner.h - labelPad - 10 * dpr);
    const cell = Math.max(14, Math.floor(avail / N_CH));
    const ox = Math.round(leftInner.x + labelPad + (leftInner.w - labelPad - cell * N_CH) * 0.5);
    const oy = Math.round(leftInner.y + labelPad + (leftInner.h - labelPad - cell * N_CH) * 0.5);

    const universalSet = new Set(this.universalPrinciples.map((u) => `${u.i},${u.j}`));
    const splitSet = new Set(this.contextSplits.map((s) => `${s.i},${s.j}`));

    ctx.font = `500 ${Math.round(9.5 * dpr)}px ui-monospace, monospace`;
    for (let i = 0; i < N_CH; i++) {
      // Row & Col labels
      ctx.fillStyle = CHANNELS[i].color;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(CHANNELS[i].short, ox - 6 * dpr, oy + (i + 0.5) * cell);

      ctx.save();
      ctx.translate(ox + (i + 0.5) * cell, oy - 6 * dpr);
      ctx.rotate(-Math.PI / 4);
      ctx.textAlign = 'left';
      ctx.fillText(CHANNELS[i].short, 0, 0);
      ctx.restore();

      for (let j = 0; j < N_CH; j++) {
        const cx = ox + j * cell;
        const cy = oy + i * cell;
        const r = this.sceneAcc.corr[i * N_CH + j];
        const a = Math.min(i, j);
        const b = Math.max(i, j);
        const key = `${a},${b}`;
        const isSel = a === this.selectedPair.i && b === this.selectedPair.j && i !== j;

        if (i === j) {
          ctx.fillStyle = '#1b2232';
        } else {
          const mag = clamp(Math.abs(r), 0, 1);
          ctx.fillStyle =
            r >= 0
              ? `rgba(16, 185, 129, ${(0.08 + mag * 0.82).toFixed(2)})`
              : `rgba(244, 63, 94, ${(0.08 + mag * 0.82).toFixed(2)})`;
        }
        ctx.fillRect(cx + 1, cy + 1, cell - 2, cell - 2);

        if (isSel) {
          ctx.strokeStyle = '#ffffff';
          ctx.lineWidth = 2 * dpr;
          ctx.strokeRect(cx + 1, cy + 1, cell - 2, cell - 2);
        } else if (universalSet.has(key)) {
          ctx.strokeStyle = '#fbbf24';
          ctx.lineWidth = 1.6 * dpr;
          ctx.strokeRect(cx + 1, cy + 1, cell - 2, cell - 2);
        } else if (splitSet.has(key)) {
          ctx.save();
          ctx.setLineDash([3 * dpr, 2 * dpr]);
          ctx.strokeStyle = '#38bdf8';
          ctx.lineWidth = 1.4 * dpr;
          ctx.strokeRect(cx + 1, cy + 1, cell - 2, cell - 2);
          ctx.restore();
        }

        if (cell >= 24 * dpr && i !== j) {
          ctx.fillStyle = Math.abs(r) > 0.35 ? '#ffffff' : '#8b99b0';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(r.toFixed(2), cx + cell * 0.5, cy + cell * 0.5);
        }

        this.matrixCellHits.push({ i, j, x: cx, y: cy, w: cell, h: cell });
      }
    }

    // Right Panel: Cross-Environment Comparison for the Selected Pair
    const { i, j } = this.selectedPair;
    const rightX = pad + leftW + gap;
    const rightInner = this._drawPanelFrame(
      ctx,
      rightX,
      pad,
      rightW,
      panelH,
      `환경 간 교차 검증: ${CHANNELS[i].name} ↔ ${CHANNELS[j].name}`,
      `경험 환경 ${this.sceneProfiles.length}개`,
      '#38bdf8',
      dpr
    );

    const allProfs = [...this.sceneProfiles];
    if (!allProfs.some((p) => p.id === this.currentSceneId)) {
      allProfs.push(this.sceneAcc.toProfile());
    }

    let y = rightInner.y + 10 * dpr;
    ctx.font = `500 ${Math.round(11 * dpr)}px "Pretendard", system-ui, sans-serif`;
    ctx.fillStyle = '#9aa8be';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('같은 계층 쌍의 상관계수(r)가 서로 다른 실세계 환경에서 유지되는지 비교합니다:', rightInner.x + 6 * dpr, y);
    y += 24 * dpr;

    const midX = rightInner.x + rightInner.w * 0.58;
    const halfBar = rightInner.w * 0.34;

    // Zero center line
    ctx.strokeStyle = '#334155';
    ctx.beginPath();
    ctx.moveTo(midX, y - 4 * dpr);
    ctx.lineTo(midX, Math.min(rightInner.y + rightInner.h - 70 * dpr, y + allProfs.length * 36 * dpr));
    ctx.stroke();

    for (const p of allProfs) {
      if (y + 34 * dpr > rightInner.y + rightInner.h - 60 * dpr) break;
      const r = p.corr[i * N_CH + j];
      const lagF = p.lagCorr[i * N_CH + j];
      const lagR = p.lagCorr[j * N_CH + i];
      const isCur = p.id === this.currentSceneId;

      ctx.font = `600 ${Math.round(10.5 * dpr)}px "Pretendard", system-ui, sans-serif`;
      ctx.fillStyle = isCur ? '#fde68a' : '#e2e8f0';
      ctx.textAlign = 'left';
      ctx.fillText(`${isCur ? '▶ ' : ''}${p.label.slice(0, 16)}`, rightInner.x + 6 * dpr, y + 2 * dpr);

      ctx.font = `500 ${Math.round(9.5 * dpr)}px ui-monospace, monospace`;
      ctx.fillStyle = '#64748b';
      ctx.fillText(`표본 ${p.samples} · 지연 ${lagF >= 0 ? '+' : ''}${lagF.toFixed(2)}/${lagR >= 0 ? '+' : ''}${lagR.toFixed(2)}`, rightInner.x + 6 * dpr, y + 16 * dpr);

      const bw = Math.round(Math.abs(r) * halfBar);
      ctx.fillStyle = r >= 0 ? '#10b981' : '#f43f5e';
      ctx.fillRect(r >= 0 ? midX : midX - bw, y + 4 * dpr, Math.max(2, bw), 14 * dpr);

      ctx.fillStyle = '#f8fafc';
      ctx.textAlign = r >= 0 ? 'left' : 'right';
      ctx.fillText(`${r >= 0 ? '+' : ''}${r.toFixed(2)}`, r >= 0 ? midX + bw + 5 * dpr : midX - bw - 5 * dpr, y + 5 * dpr);

      y += 36 * dpr;
    }

    // Verdict Box at bottom of Right Panel
    const vy = rightInner.y + rightInner.h - 54 * dpr;
    const isUniv = universalSet.has(`${i},${j}`);
    const isSplit = splitSet.has(`${i},${j}`);
    ctx.fillStyle = isUniv ? '#102c22' : isSplit ? '#2b210e' : '#141a25';
    ctx.fillRect(rightInner.x + 4 * dpr, vy, rightInner.w - 8 * dpr, 48 * dpr);
    ctx.strokeStyle = isUniv ? '#10b981' : isSplit ? '#f59e0b' : '#2a3548';
    ctx.strokeRect(rightInner.x + 4 * dpr, vy, rightInner.w - 8 * dpr, 48 * dpr);

    ctx.font = `700 ${Math.round(11 * dpr)}px "Pretendard", system-ui, sans-serif`;
    ctx.fillStyle = isUniv ? '#6ee7b7' : isSplit ? '#fcd34d' : '#94a3b8';
    ctx.textAlign = 'left';
    ctx.fillText(
      isUniv
        ? '판정: 보편 원리 (다중 환경에서 부호·상관 유지)'
        : isSplit
          ? '판정: 환경 분별축 (다른 환경에서 반증·역전됨 → 계통 분리)'
          : allProfs.length < 2
            ? '판정: 단일 환경 가설 (다른 환경으로 교차 검증해야 판정 가능)'
            : '판정: 약한 상관 또는 독립 변수',
      rightInner.x + 12 * dpr,
      vy + 8 * dpr
    );
    ctx.font = `500 ${Math.round(10 * dpr)}px "Pretendard", system-ui, sans-serif`;
    ctx.fillStyle = '#cbd5e1';
    ctx.fillText(
      allProfs.length < 2
        ? '상단 [다음 환경 교차검증]으로 전혀 다른 실사 영상을 투입해 반증 테스트를 진행하세요.'
        : '서로 다른 실세계 영상 간 교차 검증 결과를 바탕으로 자동 분류되었습니다.',
      rightInner.x + 12 * dpr,
      vy + 27 * dpr
    );
  }

  /**
   * View 3: Crystallized Understanding Ledger (Universal Principles | Falsifications & Regime Splits | Resonance & Gaps)
   */
  _renderUnderstandingView(ctx, cw, ch, pad, gap, dpr) {
    const colW = Math.floor((cw - pad * 2 - gap * 2) / 3);
    const panelH = ch - pad * 2;

    // Column 1: Universal Principles (Survived >= 2 distinct environments)
    const c1 = this._drawPanelFrame(
      ctx,
      pad,
      pad,
      colW,
      panelH,
      '1. 보편 원리 (다중 환경 생존)',
      `${this.universalPrinciples.length}건 확립`,
      '#10b981',
      dpr
    );
    let y1 = c1.y + 6 * dpr;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    if (this.universalPrinciples.length === 0) {
      ctx.font = `500 ${Math.round(11.5 * dpr)}px "Pretendard", system-ui, sans-serif`;
      ctx.fillStyle = '#6b7991';
      ctx.fillText('아직 2개 이상의 서로 다른 환경에서', c1.x + 8 * dpr, y1);
      ctx.fillText('교차 검증된 보편 원리가 없습니다.', c1.x + 8 * dpr, y1 + 18 * dpr);
      ctx.fillStyle = '#94a3b8';
      ctx.fillText('→ 단일 영상 반복은 보편 원리로 인정하지', c1.x + 8 * dpr, y1 + 42 * dpr);
      ctx.fillText('  않습니다. 다음 환경으로 전환해 검증하세요.', c1.x + 8 * dpr, y1 + 60 * dpr);
    } else {
      for (const u of this.universalPrinciples.slice(0, 9)) {
        if (y1 + 42 * dpr > c1.y + c1.h) break;
        ctx.fillStyle = '#11221b';
        ctx.fillRect(c1.x + 4 * dpr, y1, c1.w - 8 * dpr, 38 * dpr);
        ctx.fillStyle = '#10b981';
        ctx.fillRect(c1.x + 4 * dpr, y1, 3 * dpr, 38 * dpr);

        ctx.font = `600 ${Math.round(11 * dpr)}px ui-monospace, monospace`;
        ctx.fillStyle = '#ecfdf5';
        ctx.fillText(`${u.pair}  (평균 r ${u.meanR >= 0 ? '+' : ''}${u.meanR.toFixed(2)})`, c1.x + 12 * dpr, y1 + 5 * dpr);

        ctx.font = `500 ${Math.round(10 * dpr)}px "Pretendard", system-ui, sans-serif`;
        ctx.fillStyle = '#6ee7b7';
        ctx.fillText(`${u.dirText} · ${u.agreeCount}/${u.totalScenes}개 환경 일치`, c1.x + 12 * dpr, y1 + 21 * dpr);
        y1 += 43 * dpr;
      }
    }

    // Column 2: Falsified / Context-Split Regime Distinctions (What broke & what distinction was learned!)
    const c2 = this._drawPanelFrame(
      ctx,
      pad + colW + gap,
      pad,
      colW,
      panelH,
      '2. 반증 · 물리 계통 분화 (실패로 배운 차이)',
      `분화 ${this.contextSplits.length} · 반증 ${this.falsifications.length}`,
      '#f59e0b',
      dpr
    );
    let y2 = c2.y + 6 * dpr;
    const splitItems = this.contextSplits.length > 0 ? this.contextSplits : [];
    if (splitItems.length === 0 && this.falsifications.length === 0) {
      ctx.font = `500 ${Math.round(11.5 * dpr)}px "Pretendard", system-ui, sans-serif`;
      ctx.fillStyle = '#6b7991';
      ctx.fillText('새로운 환경(예: 교통 → 파도 → 바람 나무)에', c2.x + 8 * dpr, y2);
      ctx.fillText('진입해 기존 상관이 깨지는 순간,', c2.x + 8 * dpr, y2 + 18 * dpr);
      ctx.fillText('강체계 vs 유체계 같은 계통 분별 기준이', c2.x + 8 * dpr, y2 + 36 * dpr);
      ctx.fillText('여기에 자동 기록됩니다.', c2.x + 8 * dpr, y2 + 54 * dpr);
    } else {
      for (const s of splitItems.slice(0, 7)) {
        if (y2 + 52 * dpr > c2.y + c2.h) break;
        ctx.fillStyle = '#241c0f';
        ctx.fillRect(c2.x + 4 * dpr, y2, c2.w - 8 * dpr, 48 * dpr);
        ctx.fillStyle = '#f59e0b';
        ctx.fillRect(c2.x + 4 * dpr, y2, 3 * dpr, 48 * dpr);

        ctx.font = `600 ${Math.round(11 * dpr)}px ui-monospace, monospace`;
        ctx.fillStyle = '#fef3c7';
        ctx.fillText(`${s.pair}  (편차 Δr ${s.spread.toFixed(2)})`, c2.x + 12 * dpr, y2 + 5 * dpr);

        ctx.font = `500 ${Math.round(9.5 * dpr)}px "Pretendard", system-ui, sans-serif`;
        ctx.fillStyle = '#34d399';
        ctx.fillText(`▲ ${s.hiScene.slice(0, 14)}: ${s.hiR >= 0 ? '+' : ''}${s.hiR.toFixed(2)}`, c2.x + 12 * dpr, y2 + 20 * dpr);
        ctx.fillStyle = '#fda4af';
        ctx.fillText(`▼ ${s.loScene.slice(0, 14)}: ${s.loR >= 0 ? '+' : ''}${s.loR.toFixed(2)}`, c2.x + 12 * dpr, y2 + 33 * dpr);
        y2 += 53 * dpr;
      }
    }

    // Column 3: Experienced Environment Resonance Map + Epistemic Gaps
    const c3 = this._drawPanelFrame(
      ctx,
      pad + (colW + gap) * 2,
      pad,
      cw - pad * 2 - (colW + gap) * 2,
      panelH,
      '3. 경험 환경 공명 지도 · 미해결 인식 공백',
      `전이 이해 ${this.transferScorePct.toFixed(0)}%`,
      '#38bdf8',
      dpr
    );
    let y3 = c3.y + 6 * dpr;
    ctx.font = `600 ${Math.round(11 * dpr)}px "Pretendard", system-ui, sans-serif`;
    ctx.fillStyle = '#cbd5e1';
    ctx.fillText(`현재 영상과 과거 경험 환경 간 구조 공명 (${this.sceneResonances.length}개 경험)`, c3.x + 6 * dpr, y3);
    y3 += 20 * dpr;

    if (this.sceneResonances.length === 0) {
      ctx.font = `500 ${Math.round(11 * dpr)}px "Pretendard", system-ui, sans-serif`;
      ctx.fillStyle = '#6b7991';
      ctx.fillText('첫 번째 환경을 관측 중입니다 (완주 시 기억 결정화).', c3.x + 6 * dpr, y3);
      y3 += 28 * dpr;
    } else {
      for (const res of this.sceneResonances.slice(0, 5)) {
        const bw = c3.w - 16 * dpr;
        ctx.fillStyle = '#141a25';
        ctx.fillRect(c3.x + 6 * dpr, y3, bw, 28 * dpr);
        ctx.fillStyle = 'rgba(56, 189, 248, 0.18)';
        ctx.fillRect(c3.x + 6 * dpr, y3, Math.round((bw * res.resonancePct) / 100), 28 * dpr);

        ctx.font = `600 ${Math.round(10.5 * dpr)}px "Pretendard", system-ui, sans-serif`;
        ctx.fillStyle = '#e0f2fe';
        ctx.textAlign = 'left';
        ctx.fillText(res.label.slice(0, 22), c3.x + 12 * dpr, y3 + 6 * dpr);

        ctx.textAlign = 'right';
        ctx.fillStyle = '#38bdf8';
        ctx.fillText(`공명 ${res.resonancePct}%`, c3.x + 6 * dpr + bw - 8 * dpr, y3 + 6 * dpr);
        y3 += 33 * dpr;
      }
    }

    y3 += 10 * dpr;
    ctx.strokeStyle = '#232b3a';
    ctx.beginPath();
    ctx.moveTo(c3.x + 6 * dpr, y3);
    ctx.lineTo(c3.x + c3.w - 6 * dpr, y3);
    ctx.stroke();
    y3 += 12 * dpr;

    ctx.textAlign = 'left';
    ctx.font = `600 ${Math.round(11 * dpr)}px "Pretendard", system-ui, sans-serif`;
    ctx.fillStyle = '#fca5a5';
    ctx.fillText('미해결 인식 공백 (타계층 상관으로 아직 못 예측하는 변동)', c3.x + 6 * dpr, y3);
    y3 += 20 * dpr;

    if (this.epistemicGaps.length === 0) {
      ctx.font = `500 ${Math.round(10.5 * dpr)}px "Pretendard", system-ui, sans-serif`;
      ctx.fillStyle = '#6ee7b7';
      ctx.fillText('현재 환경의 10축 변동은 계층 상관 예측 범위 이내입니다.', c3.x + 6 * dpr, y3);
    } else {
      for (const g of this.epistemicGaps) {
        if (y3 + 22 * dpr > c3.y + c3.h) break;
        ctx.font = `500 ${Math.round(10.5 * dpr)}px ui-monospace, monospace`;
        ctx.fillStyle = '#fecdd3';
        ctx.fillText(`• ${g.name} — 잔여 예측 오차 ${(g.err * 100).toFixed(0)}%`, c3.x + 8 * dpr, y3);
        y3 += 20 * dpr;
      }
    }
  }

  /**
   * Bottom Sparkline: Out-of-Distribution Transfer Understanding % (emerald) vs Surprise % (amber)
   */
  renderLearningCurve(canvas) {
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    const cw = Math.max(160, Math.round(rect.width * dpr));
    const ch = Math.max(40, Math.round(rect.height * dpr));
    if (canvas.width !== cw || canvas.height !== ch) {
      canvas.width = cw;
      canvas.height = ch;
    }
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#0d1118';
    ctx.fillRect(0, 0, cw, ch);

    const n = this.historyTransfer.length;
    if (n >= 2) {
      const drawLine = (arr, color) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = Math.max(1.4, 1.5 * dpr);
        ctx.beginPath();
        for (let i = 0; i < n; i++) {
          const px = (i / (this.historyMax - 1)) * cw;
          const py = ch - 4 * dpr - (clamp(arr[i], 0, 100) / 100) * (ch - 10 * dpr);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      };
      drawLine(this.historySurprise, '#f59e0b');
      drawLine(this.historyTransfer, '#10b981');
    }

    ctx.font = `500 ${Math.round(10 * dpr)}px ui-monospace, monospace`;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'top';
    ctx.fillStyle = '#10b981';
    ctx.fillText(`전이이해 ${this.transferScorePct.toFixed(0)}%`, cw - 6 * dpr, 4 * dpr);
    ctx.fillStyle = '#f59e0b';
    ctx.fillText(`놀람도 ${(this.surpriseEMA * 100).toFixed(0)}%`, cw - 6 * dpr, 17 * dpr);
  }
}

export { ElysiaCausalObserver as ElysiaStreamLearner };
export function buildVideoWorldMaterializer() {
  return new ElysiaCausalObserver();
}
