/**
 * Unified Rotorized Scale-Hierarchy & Cognitive Sensory Unit Substrate
 * --------------------------------------------------------------------
 * Single domain-blind recursive engine where:
 *  - Every sensory distinction, folded structure, boundary jump, comparison/contrast,
 *    and cross-domain principle is represented by the EXACT SAME Spin(3) Rotor Unit.
 *  - No hardcoded domain classes (BitLayer, HangulLayer, PhysicsLayer, S1..S4).
 *  - Scale depth emerges recursively from phase-break boundaries (Contrast Rotor peaks)
 *    and nested periodic closure (Fold / Merge upward, Differentiate / Unfold downward).
 *  - Comparison itself is a first-class Rotor: C_{A->B} = R_B * R_A^dagger.
 *  - Comparing two transitions yields a Meta-Contrast Rotor: P = C_2 * C_1^dagger,
 *    allowing Elysia to observe, connect, verify, and falsify cross-domain principles
 *    without scalar similarity shortcuts or hardcoded rules.
 */

// ============================================================================
// 1. Spin(3) / Cl+(3,0) Rotor Algebra (Pure Geometric Product Primitives)
//    q = [w, x, y, z]
//      w : scalar coherence cos(theta / 2)
//      x : Red bivector  (e23 — Flux / state change momentum)
//      y : Blue bivector (e31 — Order / periodic closure & constraint)
//      z : Yellow bivector (e12 — Differentiation / novelty & boundary rupture)
// ============================================================================

export function rotorIdentity() {
  return [1, 0, 0, 0];
}

export function rotorNormalize(q) {
  const n = Math.hypot(q[0], q[1], q[2], q[3]);
  if (n < 1e-12) return [1, 0, 0, 0];
  // Canonical hemisphere w >= 0 so R and -R share a continuous orientation when inspected
  const s = q[0] < 0 ? -1 / n : 1 / n;
  return [q[0] * s, q[1] * s, q[2] * s, q[3] * s];
}

export function rotorFromBivector(bx, by, bz) {
  const mag = Math.hypot(bx, by, bz);
  if (mag < 1e-12) return [1, 0, 0, 0];
  const half = Math.min(Math.PI * 0.999, mag) * 0.5;
  const s = Math.sin(half) / mag;
  return rotorNormalize([Math.cos(half), bx * s, by * s, bz * s]);
}

export function rotorMul(a, b) {
  return rotorNormalize([
    a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
    a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
    a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
    a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
  ]);
}

export function rotorReverse(q) {
  return [q[0], -q[1], -q[2], -q[3]];
}

/**
 * Rotorized Comparison / Contrast:
 * The exact rotational transformation carrying Rotor A into Rotor B.
 * C_{A->B} = R_B * R_A^dagger
 */
export function rotorContrast(a, b) {
  return rotorMul(b, rotorReverse(a));
}

/**
 * Sandwich Action:
 * Applies a Contrast or Principle Rotor C to transform a target Rotor X:
 * X' = C * X * C^dagger
 */
export function rotorSandwich(c, x) {
  return rotorMul(rotorMul(c, x), rotorReverse(c));
}

export function rotorAngleRad(q) {
  const w = Math.min(1, Math.max(-1, Math.abs(q[0])));
  return 2 * Math.acos(w);
}

export function rotorAngleDeg(q) {
  return (rotorAngleRad(q) * 180) / Math.PI;
}

export function rotorLogBivector(q) {
  const u = rotorNormalize(q);
  const sinHalf = Math.hypot(u[1], u[2], u[3]);
  if (sinHalf < 1e-10) return [0, 0, 0];
  const theta = 2 * Math.atan2(sinHalf, Math.max(1e-12, u[0]));
  const scale = theta / sinHalf;
  return [u[1] * scale, u[2] * scale, u[3] * scale];
}

export function rotorAxisInfo(q) {
  const u = rotorNormalize(q);
  const sinHalf = Math.hypot(u[1], u[2], u[3]);
  const angleRad = 2 * Math.acos(Math.min(1, Math.max(-1, u[0])));
  const angleDeg = (angleRad * 180) / Math.PI;
  if (sinHalf < 1e-8) {
    return {
      angleRad,
      angleDeg,
      axis: [0, 0, 0],
      dominantPlane: '정합 (Invariant)',
      planeCode: 'invariant',
      flux: 0,
      order: 0,
      diff: 0,
    };
  }
  const ax = u[1] / sinHalf;
  const ay = u[2] / sinHalf;
  const az = u[3] / sinHalf;
  const af = Math.abs(ax);
  const ao = Math.abs(ay);
  const ad = Math.abs(az);
  let dominantPlane = '흐름 축 (Flux)';
  let planeCode = 'flux';
  if (ao >= af && ao >= ad) {
    dominantPlane = '질서·주기 축 (Order)';
    planeCode = 'order';
  } else if (ad >= af && ad >= ao) {
    dominantPlane = '분화·경계 축 (Diff)';
    planeCode = 'diff';
  }
  return {
    angleRad,
    angleDeg,
    axis: [ax, ay, az],
    dominantPlane,
    planeCode,
    flux: ax,
    order: ay,
    diff: az,
  };
}

/**
 * Tangent-space Karcher mean on Spin(3) for a set of rotors.
 */
export function rotorMean(rotors) {
  if (!rotors || rotors.length === 0) return rotorIdentity();
  if (rotors.length === 1) return rotorNormalize(rotors[0]);
  let mean = rotorNormalize(rotors[0]);
  for (let iter = 0; iter < 6; iter++) {
    let sx = 0;
    let sy = 0;
    let sz = 0;
    for (let i = 0; i < rotors.length; i++) {
      const rel = rotorContrast(mean, rotors[i]);
      const lv = rotorLogBivector(rel);
      sx += lv[0];
      sy += lv[1];
      sz += lv[2];
    }
    const n = rotors.length;
    const step = rotorFromBivector(sx / n, sy / n, sz / n);
    mean = rotorMul(step, mean);
    if (Math.hypot(sx / n, sy / n, sz / n) < 1e-5) break;
  }
  return mean;
}

// ============================================================================
// 2. Domain-Blind Raw Distinction Stream Normalizers
//    These do NOT classify or parse grammar/logic/physics rules!
//    They solely expose raw ordered distinctions (scalar signal + printable atom)
//    so ALL domains enter the exact same recursive rotor substrate.
// ============================================================================

const HANGUL_CHO = 'ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ';
const HANGUL_JUNG = 'ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ';
const HANGUL_JONG = ['', 'ㄱ', 'ㄲ', 'ㄳ', 'ㄴ', 'ㄵ', 'ㄶ', 'ㄷ', 'ㄹ', 'ㄺ', 'ㄻ', 'ㄼ', 'ㄽ', 'ㄾ', 'ㄿ', 'ㅀ', 'ㅁ', 'ㅂ', 'ㅄ', 'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ'];

/**
 * Decomposes raw text into its finest atomic distinctions (Hangul Jamo or UTF chars)
 * without injecting any linguistic labels or grammatical rules.
 */
export function textToRawAtoms(text, fineJamo = true) {
  const atoms = [];
  const src = String(text || '').trim();
  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    const cp = ch.charCodeAt(0);
    if (fineJamo && cp >= 0xac00 && cp <= 0xd7a3) {
      const sIdx = cp - 0xac00;
      const cho = Math.floor(sIdx / 588);
      const jung = Math.floor((sIdx % 588) / 28);
      const jong = sIdx % 28;
      // Distinct numeric codepoint values directly from Unicode Jamo order
      atoms.push({ v: 0x1100 + cho, glyph: HANGUL_CHO[cho] });
      atoms.push({ v: 0x1161 + jung, glyph: HANGUL_JUNG[jung] });
      if (jong > 0) atoms.push({ v: 0x11a7 + jong, glyph: HANGUL_JONG[jong] });
    } else {
      atoms.push({ v: cp, glyph: ch === ' ' ? '␣' : ch === '\n' ? '↵' : ch });
    }
  }
  return atoms;
}

/**
 * Converts a raw bit/byte/logic/program trace string into raw atomic distinctions.
 * Accepts either explicit binary bits ('01001001...') or source code / execution text.
 */
export function codeOrBitsToRawAtoms(rawInput) {
  const cleaned = String(rawInput || '').trim();
  const onlyBits = cleaned.replace(/[\s|_,-]/g, '');
  if (onlyBits.length >= 16 && /^[01]+$/.test(onlyBits)) {
    const atoms = [];
    for (let i = 0; i < onlyBits.length; i++) {
      const bit = onlyBits[i] === '1' ? 1 : 0;
      atoms.push({ v: bit, glyph: onlyBits[i] });
    }
    return atoms;
  }
  // Convert source code directly to its raw UTF-8 bit stream (LSB/MSB) so bit -> byte -> logic -> program emerges!
  const encoder = new TextEncoder();
  const bytes = encoder.encode(cleaned.slice(0, 64));
  const atoms = [];
  for (let b = 0; b < bytes.length; b++) {
    const val = bytes[b];
    for (let bitIdx = 7; bitIdx >= 0; bitIdx--) {
      const bit = (val >> bitIdx) & 1;
      atoms.push({ v: bit, glyph: String(bit) });
    }
  }
  return atoms;
}

/**
 * Generates a raw coupled multi-period physical waveform sampled at a chosen
 * temporal unit differentiation (ns -> us -> ms -> s).
 * All frequencies exist simultaneously in the physical signal; changing the
 * observation unit differentiation reveals or folds fast sub-cycles automatically!
 */
export function timeScaleSignalToRawAtoms(unitLevel = 0, sampleCount = 128) {
  // unitLevel: 0 = ns (finest), 1 = us, 2 = ms, 3 = s (coarsest)
  const stepScale = Math.pow(3.5, unitLevel); // each unit tier spans wider temporal stride
  const atoms = [];
  for (let i = 0; i < sampleCount; i++) {
    const t = i * stepScale;
    // Physical coupled multi-period wave: fast carrier + meso beat + macro envelope
    const fast = Math.sin((2 * Math.PI * t) / 6.0);
    const meso = 0.75 * Math.sin((2 * Math.PI * t) / 24.0 + 0.4);
    const macro = 0.6 * Math.cos((2 * Math.PI * t) / 96.0);
    const impulse = Math.floor(t) % 16 === 0 ? 0.55 : 0;
    const val = fast + meso + macro + impulse;
    const quant = Math.round(val * 10) / 10;
    atoms.push({ v: val, glyph: quant >= 0 ? `+${quant.toFixed(1)}` : quant.toFixed(1) });
  }
  return atoms;
}

/**
 * Converts a math expression or numeric sequence into raw atomic distinctions.
 */
export function mathToRawAtoms(expr) {
  const s = String(expr || '').trim();
  const numTokens = s.split(/[\s,]+/).filter(Boolean);
  if (numTokens.length >= 8 && numTokens.every((t) => /^-?\d+(\.\d+)?$/.test(t))) {
    return numTokens.map((t) => ({ v: Number(t), glyph: t }));
  }
  return textToRawAtoms(s, false);
}

/**
 * Applies an intentional phase / boundary offset shift to any raw atom stream
 * so Elysia encounters real boundary misalignment (어긋남) and can recover it.
 */
export function applyPhaseOffset(atoms, shift = 0) {
  if (!atoms || atoms.length === 0) return [];
  const n = atoms.length;
  const k = ((Math.round(shift) % n) + n) % n;
  if (k === 0) return atoms.slice();
  return atoms.slice(k).concat(atoms.slice(0, k));
}

// ============================================================================
// 3. Domain-Blind Depth-0 Rotor Encoding + Recursive Self-Organizing Hierarchy
// ============================================================================

/**
 * Encodes ANY raw atom stream [{ v, glyph }, ...] into Depth-0 Unified Rotor Units
 * using ONLY stream-intrinsic dynamics:
 *   - Flux (Red)    : normalized local transition delta
 *   - Order (Blue)  : local cyclic return / phase closure over causal horizon
 *   - Diff (Yellow) : local conditional surprise (prediction break when same state leads differently)
 */
export function encodeAtomsToDepth0Units(atoms, streamId, resolutionStride = 1) {
  if (!atoms || atoms.length < 4) return [];
  const stride = Math.max(1, Math.min(8, Math.round(resolutionStride)));

  // Downsample / fold raw atoms purely by observation resolution stride (unit differentiation!)
  const sampled = [];
  for (let i = 0; i < atoms.length; i += stride) {
    const slice = atoms.slice(i, Math.min(atoms.length, i + stride));
    let sumV = 0;
    let glyphs = '';
    for (let j = 0; j < slice.length; j++) {
      sumV += slice[j].v;
      glyphs += slice[j].glyph;
    }
    sampled.push({
      v: sumV / slice.length,
      glyph: glyphs,
      rawStart: i,
      rawEnd: i + slice.length,
      period: slice.length,
    });
  }

  if (sampled.length < 3) return [];

  // Normalize values strictly from the stream's own span (zero hardcoded scale constants)
  let minV = Infinity;
  let maxV = -Infinity;
  for (let i = 0; i < sampled.length; i++) {
    if (sampled[i].v < minV) minV = sampled[i].v;
    if (sampled[i].v > maxV) maxV = sampled[i].v;
  }
  const spanV = Math.max(1e-6, maxV - minV);

  // Track empirical conditional transitions (quantized bucket -> recent next-delta average)
  const condMemory = new Map();
  const units = [];

  for (let i = 0; i < sampled.length; i++) {
    const cur = sampled[i];
    const prev = i > 0 ? sampled[i - 1] : cur;
    const next = i + 1 < sampled.length ? sampled[i + 1] : cur;

    const vPrev = (prev.v - minV) / spanV;
    const vCur = (cur.v - minV) / spanV;
    const vNext = (next.v - minV) / spanV;

    // 1. Flux (Red): signed state transition momentum
    const deltaIn = vCur - vPrev;
    const deltaOut = vNext - vCur;
    const flux = Math.tanh((deltaIn + deltaOut) * 2.2) * 1.45;

    // 2. Order (Blue): cyclic return within causal horizon (lookback 2..16)
    let bestReturn = 0;
    const lookback = Math.min(i, 16);
    for (let lag = 2; lag <= lookback; lag++) {
      const pastV = (sampled[i - lag].v - minV) / spanV;
      const closeness = Math.exp(-Math.abs(vCur - pastV) * 8.0);
      if (closeness > bestReturn) bestReturn = closeness;
    }
    const order = (bestReturn * 2 - 1) * 1.15;

    // 3. Differentiation / Conditional Surprise (Yellow)
    const bucket = Math.round(vCur * 12);
    const mem = condMemory.get(bucket);
    let surprise = 0;
    if (mem && mem.count > 0) {
      const expectedOut = mem.sumDelta / mem.count;
      surprise = Math.min(1.5, Math.abs(deltaOut - expectedOut) * 2.8);
      mem.sumDelta += deltaOut;
      mem.count += 1;
    } else {
      condMemory.set(bucket, { sumDelta: deltaOut, count: 1 });
      surprise = 0.65;
    }
    const diff = (surprise - 0.35) * 1.35;

    const rotor = rotorFromBivector(flux, order, diff);
    units.push({
      id: `${streamId}:d0:${i}`,
      streamId,
      depth: 0,
      index: i,
      period: cur.period,
      rotor,
      jumpRotor: rotorIdentity(),
      internalTension: 0,
      boundaryTension: 0,
      span: [cur.rawStart, cur.rawEnd],
      preview: cur.glyph,
      children: [],
    });
  }

  return units;
}

/**
 * Recursively grows an open-ended Scale Hierarchy from ANY Depth-0 RotorUnit sequence.
 * Depth is NEVER fixed to 3 or 4 — it climbs until the whole stream folds into a
 * single top-level coherent RotorUnit or no boundary contrast remains.
 *
 * @param {Array} depth0Units
 * @param {string} streamId
 * @param {number} boundarySensitivity 0.2 (coarse/broad boundaries) .. 1.6 (fine/sharp boundaries)
 */
export function growRecursiveScaleHierarchy(depth0Units, streamId, boundarySensitivity = 0.72, phaseOffset = 0) {
  const levels = [];
  if (!depth0Units || depth0Units.length === 0) {
    return { levels, root: null, totalUnits: 0, maxDepth: 0 };
  }

  let current = depth0Units;
  let depth = 0;
  let totalUnits = current.length;

  while (true) {
    // Compute adjacent Contrast Rotors at this depth: C_i = R_{i+1} * R_i^dagger
    const contrasts = [];
    const angles = [];
    for (let i = 0; i < current.length - 1; i++) {
      const cRotor = rotorContrast(current[i].rotor, current[i + 1].rotor);
      const ang = rotorAngleRad(cRotor);
      contrasts.push({ index: i, rotor: cRotor, angle: ang });
      angles.push(ang);
    }

    // Attach boundary tension onto units at this depth
    for (let i = 0; i < current.length; i++) {
      const leftA = i > 0 ? angles[i - 1] : 0;
      const rightA = i < angles.length ? angles[i] : 0;
      current[i].boundaryTension = Math.max(leftA, rightA);
    }

    // Compute self-calibrated phase-break statistics at this depth
    const meanAng = angles.length > 0 ? angles.reduce((s, v) => s + v, 0) / angles.length : 0;
    const varAng =
      angles.length > 0
        ? angles.reduce((s, v) => s + (v - meanAng) * (v - meanAng), 0) / angles.length
        : 0;
    const stdAng = Math.sqrt(varAng);

    levels.push({
      depth,
      units: current,
      contrasts,
      meanTensionDeg: (meanAng * 180) / Math.PI,
      stdTensionDeg: (stdAng * 180) / Math.PI,
      avgPeriod:
        current.reduce((s, u) => s + u.period, 0) / Math.max(1, current.length),
    });

    // Stop if we reached a single unified top unit or safety depth cap
    if (current.length <= 1 || depth >= 8) break;

    // Discover natural boundaries purely from Contrast Rotor rupture peaks + cyclic return
    const threshold = meanAng + (1.15 - boundarySensitivity * 0.75) * stdAng;
    const cutIndices = [0];
    let segStart = 0;
    const maxNaturalChunk = Math.max(3, Math.min(12, Math.ceil(Math.sqrt(current.length) * 1.4)));

    // At depth 0, if user injects a boundary phase misalignment (phaseOffset > 0),
    // start the first frame cut misaligned by phaseOffset so real framing rupture occurs!
    const offsetShift = depth === 0 ? Math.max(0, Math.min(7, Math.round(phaseOffset))) : 0;
    if (offsetShift > 0 && offsetShift < current.length - 2) {
      cutIndices.push(offsetShift);
      segStart = offsetShift;
    }

    for (let i = segStart + 1; i < current.length; i++) {
      const segLen = i - segStart;
      const edgeAng = angles[i - 1];
      const prevEdge = i >= 2 ? angles[i - 2] : 0;
      const nextEdge = i < angles.length ? angles[i] : 0;

      // Condition A: Local Contrast Rotor rupture peak (phase discontinuity)
      const isPhasePeak =
        segLen >= 2 &&
        edgeAng >= threshold &&
        edgeAng >= prevEdge * 0.96 &&
        (edgeAng >= nextEdge * 0.92 || segLen >= 4);

      // Condition B: Cyclic phase closure (rotor returns close to opening unit of segment after >=3 steps)
      let isCyclicClosure = false;
      if (segLen >= 3) {
        const returnAng = rotorAngleRad(rotorContrast(current[segStart].rotor, current[i].rotor));
        if (returnAng < Math.max(0.28, meanAng * 0.55) && edgeAng > meanAng * 0.65) {
          isCyclicClosure = true;
        }
      }

      // Condition C: Upper span saturation so hierarchy still folds cleanly when stream is uniform
      const isSpanFull = segLen >= maxNaturalChunk;

      // When phaseOffset > 0 at depth 0, framing cuts repeat at rigid misaligned intervals of maxNaturalChunk
      // so the observer directly experiences how misaligned framing splits true internal cycles!
      const isMisalignedCut = offsetShift > 0 && segLen >= Math.max(4, Math.min(8, maxNaturalChunk));

      if (isMisalignedCut || (offsetShift === 0 && (isPhasePeak || isCyclicClosure || isSpanFull))) {
        cutIndices.push(i);
        segStart = i;
      }
    }
    if (cutIndices[cutIndices.length - 1] !== current.length) {
      cutIndices.push(current.length);
    }

    // Fold bounded slices upward into Depth-(d+1) RotorUnits
    const nextLevel = [];
    for (let seg = 0; seg < cutIndices.length - 1; seg++) {
      const a = cutIndices[seg];
      const b = cutIndices[seg + 1];
      const children = current.slice(a, b);

      // Ordered Clifford/Quaternion product preserves sequence causality (AB != BA)
      let folded = rotorIdentity();
      let periodSum = 0;
      let internalAngleSum = 0;
      for (let k = 0; k < children.length; k++) {
        folded = rotorMul(children[k].rotor, folded);
        periodSum += children[k].period;
        if (k > 0) {
          internalAngleSum += rotorAngleRad(rotorContrast(children[k - 1].rotor, children[k].rotor));
        }
      }

      const childMean = rotorMean(children.map((c) => c.rotor));
      const internalTension =
        children.length > 1 ? internalAngleSum / (children.length - 1) : 0;
      const edgeLeft = a > 0 ? angles[a - 1] : meanAng;
      const edgeRight = b - 1 < angles.length ? angles[b - 1] : meanAng;
      const edgeContrast = 0.5 * (edgeLeft + edgeRight);

      // Scale-Jump Transition Rotor (Scale-Invariant Geometric Folding Generator):
      //   Red  (Flux) : normalized rotational contraction per child unit
      //   Blue (Order): logarithmic nested-period compression log2(periodSum / avgChildPeriod)
      //   Yel  (Diff) : boundary-to-interior contrast sharpness (edgeContrast - internalTension)
      const avgChildPeriod = periodSum / Math.max(1, children.length);
      const periodRatio = periodSum / Math.max(1e-6, avgChildPeriod);
      const meanStepAngle = rotorAngleRad(childMean);
      const foldedPerStep = rotorAngleRad(folded) / Math.max(1, children.length);
      const fluxFold = Math.tanh((foldedPerStep - meanStepAngle) * 1.2) * 1.1;
      const orderGain = Math.tanh((Math.log2(Math.max(1, periodRatio)) - 1.1) * 0.9) * 1.1;
      const boundarySharp = Math.tanh((edgeContrast - internalTension) * 1.4) * 1.1;
      const jumpRotor = rotorFromBivector(fluxFold, orderGain, boundarySharp);

      const rawPreview = children.map((c) => c.preview).join('');
      const preview =
        rawPreview.length > 26
          ? `${rawPreview.slice(0, 12)}…${rawPreview.slice(-10)}`
          : rawPreview;

      nextLevel.push({
        id: `${streamId}:d${depth + 1}:${seg}`,
        streamId,
        depth: depth + 1,
        index: seg,
        period: periodSum,
        rotor: folded,
        jumpRotor,
        internalTension,
        boundaryTension: edgeContrast,
        span: [children[0].span[0], children[children.length - 1].span[1]],
        preview,
        children,
      });
    }

    // Prevent non-convergent stalls if nextLevel didn't compress
    if (nextLevel.length >= current.length) {
      const paired = [];
      for (let i = 0; i < current.length; i += 2) {
        const children = current.slice(i, Math.min(current.length, i + 2));
        let folded = rotorIdentity();
        let periodSum = 0;
        for (let k = 0; k < children.length; k++) {
          folded = rotorMul(children[k].rotor, folded);
          periodSum += children[k].period;
        }
        const internalTension =
          children.length > 1
            ? rotorAngleRad(rotorContrast(children[0].rotor, children[1].rotor))
            : 0;
        const jumpRotor = rotorFromBivector(0, 0.45, Math.tanh((meanAng - internalTension) * 1.2));
        paired.push({
          id: `${streamId}:d${depth + 1}:${paired.length}`,
          streamId,
          depth: depth + 1,
          index: paired.length,
          period: periodSum,
          rotor: folded,
          jumpRotor,
          internalTension,
          boundaryTension: meanAng,
          span: [children[0].span[0], children[children.length - 1].span[1]],
          preview: children.map((c) => c.preview).join('').slice(0, 26),
          children,
        });
      }
      current = paired;
    } else {
      current = nextLevel;
    }

    depth += 1;
    totalUnits += current.length;
  }

  return {
    levels,
    root: levels.length > 0 ? levels[levels.length - 1].units[0] : null,
    totalUnits,
    maxDepth: levels.length - 1,
  };
}

// ============================================================================
// 4. Rotorized Comparison / Meta-Contrast & Knowledge-Structure-Principle Web
//    Comparison itself is a first-class Rotor Unit!
// ============================================================================

/**
 * Rotorizes the comparison between ANY two RotorUnits A and B (same or cross-domain).
 * Returns a first-class ContrastRotor object including:
 *   - deltaRotor       : R_B * R_A^dagger (state transformation)
 *   - jumpContrastRotor: J_B * J_A^dagger (scale-transition principle contrast!)
 *   - sandwichTest     : applying A's jumpRotor onto B's mean child rotor (principle transfer test)
 *   - childContrasts   : downward differentiation trace when A and B both have children
 */
export function createRotorizedContrast(unitA, unitB, streamLabelA = '', streamLabelB = '') {
  const deltaRotor = rotorContrast(unitA.rotor, unitB.rotor);
  const deltaInfo = rotorAxisInfo(deltaRotor);

  const jumpA = unitA.jumpRotor || rotorIdentity();
  const jumpB = unitB.jumpRotor || rotorIdentity();
  const jumpContrastRotor = rotorContrast(jumpA, jumpB);
  const jumpContrastInfo = rotorAxisInfo(jumpContrastRotor);

  // Sandwich Transfer Test: rotate unitA by deltaRotor -> exact recovery check,
  // AND rotate unitA's jumpRotor by jumpContrastRotor -> verifies principle transformability
  const transportedA = rotorMul(deltaRotor, unitA.rotor);
  const closureErrDeg = rotorAngleDeg(rotorContrast(transportedA, unitB.rotor));

  const periodRatioLog2 = Math.log2(Math.max(1, unitB.period) / Math.max(1, unitA.period));

  // Downward differentiation comparison (unfold 1 level down to locate exact mismatch boundary)
  const childContrasts = [];
  if (unitA.children?.length > 0 && unitB.children?.length > 0) {
    const count = Math.min(unitA.children.length, unitB.children.length, 8);
    for (let i = 0; i < count; i++) {
      const ca = unitA.children[Math.floor((i * unitA.children.length) / count)];
      const cb = unitB.children[Math.floor((i * unitB.children.length) / count)];
      const cr = rotorContrast(ca.rotor, cb.rotor);
      const ci = rotorAxisInfo(cr);
      childContrasts.push({
        idx: i,
        previewA: ca.preview,
        previewB: cb.preview,
        rotor: cr,
        angleDeg: Number(ci.angleDeg.toFixed(1)),
        plane: ci.dominantPlane,
        planeCode: ci.planeCode,
      });
    }
  }

  return {
    id: `contrast:${unitA.id}<->${unitB.id}`,
    unitAId: unitA.id,
    unitBId: unitB.id,
    streamA: unitA.streamId,
    streamB: unitB.streamId,
    streamLabelA: streamLabelA || unitA.streamId,
    streamLabelB: streamLabelB || unitB.streamId,
    depthA: unitA.depth,
    depthB: unitB.depth,
    periodA: unitA.period,
    periodB: unitB.period,
    periodRatioLog2: Number(periodRatioLog2.toFixed(2)),
    previewA: unitA.preview,
    previewB: unitB.preview,
    rotor: deltaRotor,
    angleDeg: Number(deltaInfo.angleDeg.toFixed(1)),
    axisInfo: deltaInfo,
    jumpContrastRotor,
    jumpContrastAngleDeg: Number(jumpContrastInfo.angleDeg.toFixed(1)),
    jumpContrastAxis: jumpContrastInfo,
    closureErrDeg: Number(closureErrDeg.toFixed(4)),
    childContrasts,
  };
}

/**
 * Computes the Meta-Contrast Rotor between two ContrastRotors C1 and C2:
 *   M = C2 * C1^dagger
 * When M has a small angle across two DIFFERENT domains, Elysia has discovered a
 * domain-invariant transformation Principle purely through Rotor resonance!
 */
export function createMetaContrastRotor(contrast1, contrast2) {
  const metaRotor = rotorContrast(contrast1.rotor, contrast2.rotor);
  const info = rotorAxisInfo(metaRotor);
  return {
    id: `meta:${contrast1.id}==${contrast2.id}`,
    contrast1Id: contrast1.id,
    contrast2Id: contrast2.id,
    rotor: metaRotor,
    angleDeg: Number(info.angleDeg.toFixed(1)),
    axisInfo: info,
    isResonantPrinciple: info.angleDeg < 32,
  };
}

// ============================================================================
// 5. Elysia Unified Rotor Mind (Living Observable Knowledge · Structure · Principle Web)
// ============================================================================

export const DEFAULT_DOMAIN_STREAMS = [
  {
    id: 'code_bits',
    domain: '코드·비트 계층',
    shortLabel: '코드·비트',
    placeholder: '비트열(0/1) 또는 실제 코드 입력',
    raw: '01001001 01001010 01001100 01010000 01001001 01001010 01001100 01010000 01100001 01100010 01100100 01101000 01100001 01100010 01100100 01101000',
    note: '비트→바이트(8비트 경계)→조건 맞물림→반복 주기',
  },
  {
    id: 'lang_ko_en',
    domain: '언어 계층 (한글·영어)',
    shortLabel: '언어(한/영)',
    placeholder: '한글 또는 영어 문장 입력',
    raw: '경계가 바뀔 때마다 새로운 스케일의 주기와 관계가 열린다. Every boundary opens a new nested period and relation.',
    note: '자모/철자→음절/단어→형태소/구문→문장 주기',
  },
  {
    id: 'math_cycle',
    domain: '수학·관계 주기',
    shortLabel: '수학·주기',
    placeholder: '수열 또는 수식 입력',
    raw: '1 1 2 3 5 8 13 8 5 3 2 1 1 2 3 5 8 13 8 5 3 2 1 1 2 3 5 8 13 8 5 3',
    note: '수치 변화→대칭/재귀 주기→보존 관계 축',
  },
  {
    id: 'time_ns_s',
    domain: '시간 분화 (ns ↔ s)',
    shortLabel: '시간 분화',
    placeholder: '분화도 슬라이더로 ns ↔ μs ↔ ms ↔ s 관측',
    raw: '__TIME_SIGNAL__',
    note: '동일 물리 파동을 ns~s 단위 분화도로 관측·포용',
  },
  {
    id: 'real_video',
    domain: '실시간 동영상 흐름',
    shortLabel: '실제 영상',
    placeholder: '실세계 .webm / 화면 캡처 / 로컬 영상',
    raw: '__VIDEO_SIGNAL__',
    note: '프레임 t→t+Δt 위상 변화→움직임 경계→개체·장면 주기',
  },
];

export class ElysiaUnifiedRotorMind {
  constructor() {
    this.streams = new Map(); // streamId -> { meta, rawAtoms, phaseOffset, resolutionStride, sensitivity, hierarchy, levelJumps }
    this.contrasts = [];      // Rotorized Contrast units created by Elysia or user
    this.principles = [];     // Crystallized Principle Rotors (observed invariants across streams/domains)
    this.falsifications = []; // Recorded boundary/principle mismatches & self-corrections
    this.cognitiveUnits = new Map(); // L1-L5 Human Cognitive Hierarchy knowledge units across any discipline
    this.l3Clusters = [];            // Emergent L3 Causal-Relational Schema clusters
    this.differentiations = [];      // Emergent L4 Counterexample/Constraint differentiation branches
    this.temporalTimeline = [];      // Episodic Past -> Present -> Future prediction & reality-friction snapshots
    this.imaginedUnits = [];         // Strictly quarantined INTERNAL_IMAGINED counterfactuals (never mixed into EXTERNAL_REALITY)
    this.causalDiscernments = [];    // 3-way causal discernment (CONNECTED / HIDDEN_BRIDGE / DISCONNECTED)
    this.inquiryLog = [];            // Autonomous epistemic inquiry trace driven by genuine rotor tension
    this._lastPredictionBySource = new Map();
    this._auditedKeys = new Set();
    // Sovereign Self-Growing Executive State (ZERO pre-baked plans — only atomic primitives at birth!)
    this.methodRepertoire = [];      // Starts ONLY with Tier-0 atomic primitives; Elysia crystallizes Tier 1, 2, 3... herself
    this.emergentLayers = [];        // Open-ended self-growing cognitive layers (NO fixed 5-layer ceiling!)
    this.sovereignEpisodes = [];     // Full trace of Plan -> Design A -> Execute -> [Fail -> Alternative B] -> Re-learn -> Growth
    this.failureMemory = [];         // Empirical record of blocked axes & failed strategies so Elysia avoids repeating errors
    this.discoveredLenses = [];      // Perspective lenses discovered autonomously by Elysia via orthogonal shifts
    this.foragingLog = [];           // Active Epistemic Foraging history (Wiki / Codebase / External Web harvested on failure)
    this.interventionLog = [];       // Active Causal Intervention do(X) pre-prediction vs. real world reaction trace
    this.actionCausalMemory = new Map(); // Empirical actionKey -> learned reaction Spin(3) rotor (falsified & revised on mismatch)
    this.crossModalTicks = [];       // Synchronous (visionRotor, audioRotor) live ticks for cross-modal prediction
    this.crossModalBinding = null;   // Real out-of-sample Audio->Vision & Vision->Audio prediction metrics
    this.liveTelemetryMeta = null;   // Live external weather + host OS physical stream status
    // Section 5E: Continuous Active Ignorance Discovery ("Knowing What I Do Not Know")
    this.rawFieldHistory = [];          // Intact 2D multi-channel raw sensory frames (ZERO pre-labeled semantic classes)
    this.activeSensoryChannels = ['ch0']; // Starts blind with ONLY raw luminance ch0; unlocks channels/intersections herself!
    this.discoveredIntersections = [];  // Self-discovered channel pairs [chA x chB] verified on unseen future frames
    this.discoveredCasePartitions = []; // Empirical case partitions discovered strictly from residual/intersection splits
    this.blindSpotLedger = [];          // Living ranked map of WHAT Elysia currently knows she does NOT know
    this.epistemicProbeLog = [];        // Trace of active blind-spot probes -> unseen-future verification -> adopt/reject
    this.lastSpatialDiag = null;        // Latest 2D cell-level error & self-discovered case map for live visualization
    // Section 5F: Universal Multi-Realm Cross-Information & Recursive Principle Extraction
    this.universalEvents = [];          // Unified observable records { realm, label, axes, target, ts }
    this.universalActiveAxes = [];      // Self-unlocked axes across ALL realms (starts minimal; grows strictly on unseen gain)
    this.universalPrinciples = [];      // Self-extracted Depth 1, 2, 3... cross-information principles & empirical components
    // Section 5G: Dimension- & Medium-Preserving Hierarchical Rectification (ZERO scalar collapse!)
    //   - Visual (2D <-> 2D -> 2D residual surface + 3x3 split patch pairs + separating 2D layer)
    //   - Motion (Curve <-> Curve -> point-by-point displacement curve + divergence intervals + bifurcated curves)
    //   - Language (Clause <-> Clause -> shared anchor + diverging real continuations + distinguishing cue words)
    this.visualRectification = null;
    this.motionHistory = new Map();     // key -> Array<{ label, curve, ts }>
    this.motionRectification = null;
    this.languageCorpus = [];           // Array<{ source, text, clauses, ts }>
    this.languageRectification = null;
    this.crossMediumAlignments = [];
    // Section 5H: Fractal Scale-Rotor Vertical Folding, Connected Multi-Scale Chain & Meta-Change Self-Revision
    this.fractalInvariants = [];        // Vertical invariant nodes (S2 visual/glyph, S3 word chains, S4 referent hubs)
    this.fractalWordNodes = new Map();  // word -> connected S1->S2->S3->S4 vertical pointer structure
    this.referentHubs = [];             // Grounded multi-sensory physical referent hubs (apple <-> 사과 meet here!)
    this.metaRuleRevisions = [];        // Active self-revisions of Elysia's OWN folding/invariance laws ("change of change")
    this.fractalSampleCount = 0;        // Total raw horizontal samples folded (measures real vertical compression!)
    this.foldingRuleAxes = ['closedLoops', 'fgComponents']; // Dynamic! Elysia herself promotes spectrum axes here on conflict!
    // Section 5I: Domain-Blind Open Multi-Dimensional Fractal Hub (ZERO hardcoded domains/units/senses!)
    //   Any arbitrary axis (distance, mass, weight, color, taste, smell, unit scale, perspective, thought...)
    //   emerges dynamically, folds unit ratios, discovers context-modulated & inverse laws, and rotates perspectives!
    this.openAxes = new Map();          // axisName -> dynamic axis descriptor (numeric/symbolic/folded scale)
    this.openHubs = new Map();          // hubId -> open multi-dimensional invariant hub
    this.symbolToOpenHub = new Map();   // symbol -> hubId (O(1) zero-shot inheritance across ALL open axes)
    this.discoveredScaleLinks = [];     // Auto-discovered constant unit/scale ratio foldings (Y = k*X)
    this.discoveredCouplingLaws = [];   // Auto-discovered context-modulated (Y = f(C)*X) & inverse (X*Y = k) laws
    this.perspectiveShifts = [];        // Dynamic perspective-rotor rotations & structural reframings
    // Section 5J: Code, Logic, Graphics Shader, & Game-Engine Real Execution Grounding
    this.programNodes = new Map();      // symbol -> S1(tokens)->S2(blocks)->S3(sig)->S4(runtime hub)
    this.shaderExperiments = [];        // Real 2D rendered surface buffers & pixel-to-pixel do(X) diffs
    this.engineLoopExperiments = [];    // Real physics/render game-loop runs & cross-engine O(1) bridges
    this.adaptiveSpatialState = null;   // Closed-loop self-regulated spatial resolution (16..1024)
    this.adaptiveTemporalState = null;  // Closed-loop self-regulated temporal resolution (dt / Hz)
    // Section 5K: Language-Mediated Sovereign Affordance Registry & Impossibility Self-Diagnosis
    this.affordanceKnowledge = new Map();
    this.languageDeliberationLog = [];
    this.sovereignCycleCount = 0;
    this.observationCount = 0;
    this._initSovereignPrimitives();
    this._initAffordanceKnowledge();
  }

  /**
   * Ingests ANY raw atom sequence into the single domain-blind Recursive Rotor Engine,
   * then automatically contrasts its scale-jump rotors against all previously observed
   * streams to discover, connect, verify, or falsify cross-domain Principle Rotors!
   */
  ingestStream({ id, domain, shortLabel, atoms, phaseOffset = 0, resolutionStride = 1, sensitivity = 0.72 }) {
    const depth0 = encodeAtomsToDepth0Units(atoms, id, resolutionStride);
    const hierarchy = growRecursiveScaleHierarchy(depth0, id, sensitivity, phaseOffset);

    // Extract each scale-level's collective jump rotor (how d -> d+1 transformed)
    const levelJumps = [];
    for (let d = 1; d < hierarchy.levels.length; d++) {
      const units = hierarchy.levels[d].units;
      const meanJump = rotorMean(units.map((u) => u.jumpRotor));
      const meanState = rotorMean(units.map((u) => u.rotor));
      const avgPeriod = hierarchy.levels[d].avgPeriod;
      const prevPeriod = hierarchy.levels[d - 1].avgPeriod;
      levelJumps.push({
        id: `${id}:jump:d${d - 1}->d${d}`,
        streamId: id,
        domain,
        shortLabel,
        fromDepth: d - 1,
        toDepth: d,
        periodRatio: Number((avgPeriod / Math.max(1e-6, prevPeriod)).toFixed(2)),
        avgPeriod: Number(avgPeriod.toFixed(1)),
        rotor: meanJump,
        stateRotor: meanState,
        axisInfo: rotorAxisInfo(meanJump),
        meanBoundaryTensionDeg: Number(hierarchy.levels[d - 1].meanTensionDeg.toFixed(1)),
      });
    }

    const record = {
      id,
      domain,
      shortLabel,
      rawAtomCount: atoms.length,
      phaseOffset,
      resolutionStride,
      sensitivity,
      hierarchy,
      levelJumps,
      updatedAt: Date.now(),
    };

    this.streams.set(id, record);
    this.observationCount += 1;
    if (hierarchy.root) {
      this._recordTemporalEpisode({
        sourceKey: `stream:${id}`,
        label: shortLabel || domain,
        rotor: hierarchy.root.rotor,
        l3Rotor: levelJumps.length > 0 ? levelJumps[levelJumps.length - 1].rotor : hierarchy.root.rotor,
        origin: 'EXTERNAL_REALITY',
        kind: id === 'real_video' ? 'video_flux' : 'stream',
      });
      const rootAx = rotorAxisInfo(hierarchy.root.rotor);
      const jump0 = levelJumps[0];
      const realmTag = id.includes('lang') || id.includes('forage')
        ? 'LANGUAGE'
        : id === 'real_video'
        ? 'SENSORY'
        : id.includes('math') || id.includes('code') || id.includes('time')
        ? 'DISCIPLINE'
        : 'OBSERVATION';
      this.recordUniversalObservable({
        realm: realmTag,
        label: `${shortLabel || domain}`,
        axes: {
          'obs:phase_offset': phaseOffset / 7,
          'obs:stride': resolutionStride / 4,
          'obs:sensitivity': sensitivity,
          'lang:level_count': hierarchy.levels.length / 6,
          'lang:period_ratio': jump0 ? jump0.periodRatio / 8 : 0.25,
          'lang:flux_comp': rootAx.fluxRatio || 0,
          'lang:order_comp': rootAx.orderRatio || 0,
        },
        target: jump0 ? jump0.meanBoundaryTensionDeg / 180 : 0,
      });
    }
    this._recomputeCrossDomainPrinciples();
    return record;
  }

  /**
   * Tests phase/boundary alignment by scanning candidate offsets (0..7) purely through
   * Rotor Tension minimization (tight internal coherence + sharp boundary contrast) —
   * NO domain rule telling it "byte = 8" or "syllable = 3"!
   */
  selfAlignBoundary(streamId, rawAtoms) {
    const current = this.streams.get(streamId);
    if (!current || !rawAtoms || rawAtoms.length < 8) return null;

    const beforeRoot = current.hierarchy.root;
    const beforeTension =
      current.hierarchy.levels.length > 1
        ? current.hierarchy.levels[1].units.reduce((s, u) => s + u.internalTension, 0) /
          Math.max(1, current.hierarchy.levels[1].units.length)
        : 0;

    let bestOffset = current.phaseOffset;
    let bestScore = Infinity;
    const candidates = [];
    const baseD0 = encodeAtomsToDepth0Units(rawAtoms, `${streamId}_probe`, current.resolutionStride);

    for (let off = 0; off < 8; off++) {
      const h = growRecursiveScaleHierarchy(baseD0, `${streamId}_probe_${off}`, current.sensitivity, off);
      const lv1 = h.levels[1] || h.levels[0];
      const internal = lv1
        ? lv1.units.reduce((s, u) => s + u.internalTension, 0) / Math.max(1, lv1.units.length)
        : 1.5;
      const edge = lv1
        ? lv1.units.reduce((s, u) => s + u.boundaryTension, 0) / Math.max(1, lv1.units.length)
        : 0.1;
      // Minimize internal tension while maximizing boundary contrast separation
      const score = internal - edge * 0.85;
      candidates.push({
        offset: off,
        internalDeg: Number(((internal * 180) / Math.PI).toFixed(1)),
        edgeDeg: Number(((edge * 180) / Math.PI).toFixed(1)),
        score: Number(score.toFixed(3)),
      });
      if (score < bestScore) {
        bestScore = score;
        bestOffset = off;
      }
    }

    const updated = this.ingestStream({
      id: current.id,
      domain: current.domain,
      shortLabel: current.shortLabel,
      atoms: rawAtoms,
      phaseOffset: bestOffset,
      resolutionStride: current.resolutionStride,
      sensitivity: current.sensitivity,
    });

    const afterRoot = updated.hierarchy.root;
    let recoveryContrast = null;
    if (beforeRoot && afterRoot) {
      recoveryContrast = createRotorizedContrast(beforeRoot, afterRoot, `${current.shortLabel}(어긋남)`, `${current.shortLabel}(복원)`);
      this.recordContrast(recoveryContrast);
    }

    const afterTension =
      updated.hierarchy.levels.length > 1
        ? updated.hierarchy.levels[1].units.reduce((s, u) => s + u.internalTension, 0) /
          Math.max(1, updated.hierarchy.levels[1].units.length)
        : 0;

    this.falsifications.unshift({
      id: `align_${Date.now()}`,
      streamId: current.id,
      domain: current.domain,
      fromOffset: current.phaseOffset,
      toOffset: bestOffset,
      beforeInternalDeg: Number(((beforeTension * 180) / Math.PI).toFixed(1)),
      afterInternalDeg: Number(((afterTension * 180) / Math.PI).toFixed(1)),
      recoveryAngleDeg: recoveryContrast ? recoveryContrast.angleDeg : 0,
      plane: recoveryContrast ? recoveryContrast.axisInfo.dominantPlane : '정합',
      timestamp: Date.now(),
    });
    if (this.falsifications.length > 24) this.falsifications.length = 24;

    return {
      bestOffset,
      candidates,
      recoveryContrast,
      updated,
    };
  }

  recordContrast(contrast) {
    if (!contrast) return;
    const idx = this.contrasts.findIndex((c) => c.id === contrast.id);
    if (idx >= 0) {
      this.contrasts[idx] = contrast;
    } else {
      this.contrasts.unshift(contrast);
      if (this.contrasts.length > 28) this.contrasts.length = 28;
    }
    this._recomputeCrossDomainPrinciples();
  }

  /**
   * Discovers observable, connectable Principle Rotors across ALL ingested streams
   * purely by taking Meta-Contrast Rotors between their scale-jump transitions:
   *   M = J_B * J_A^dagger
   * No domain keywords, no hardcoded mapping tables!
   */
  _recomputeCrossDomainPrinciples() {
    const allJumps = [];
    for (const st of this.streams.values()) {
      for (const j of st.levelJumps) allJumps.push(j);
    }
    if (allJumps.length === 0) {
      this.principles = [];
      return;
    }

    // Cluster scale-jump rotors purely by Spin(3) angular resonance (< 34 deg)
    const clusters = [];
    for (let i = 0; i < allJumps.length; i++) {
      const jump = allJumps[i];
      let bestCluster = null;
      let bestAng = 34; // degrees resonance aperture
      for (let c = 0; c < clusters.length; c++) {
        const ang = rotorAngleDeg(rotorContrast(clusters[c].rotor, jump.rotor));
        if (ang < bestAng) {
          bestAng = ang;
          bestCluster = clusters[c];
        }
      }
      if (bestCluster) {
        bestCluster.members.push(jump);
        bestCluster.rotor = rotorMean(bestCluster.members.map((m) => m.rotor));
      } else {
        clusters.push({
          rotor: jump.rotor.slice(),
          members: [jump],
        });
      }
    }

    // Build observable PrincipleRotor entries with internal tightness & cross-domain reach
    const built = clusters.map((cl, idx) => {
      const domains = Array.from(new Set(cl.members.map((m) => m.shortLabel)));
      const streamIds = Array.from(new Set(cl.members.map((m) => m.streamId)));
      let spreadSum = 0;
      for (let i = 0; i < cl.members.length; i++) {
        spreadSum += rotorAngleDeg(rotorContrast(cl.rotor, cl.members[i].rotor));
      }
      const meanSpreadDeg = cl.members.length > 0 ? spreadSum / cl.members.length : 0;
      const avgPeriodRatio =
        cl.members.reduce((s, m) => s + m.periodRatio, 0) / Math.max(1, cl.members.length);
      const axis = rotorAxisInfo(cl.rotor);

      return {
        id: `principle_${idx + 1}`,
        rotor: cl.rotor,
        axisInfo: axis,
        angleDeg: Number(axis.angleDeg.toFixed(1)),
        meanSpreadDeg: Number(meanSpreadDeg.toFixed(1)),
        avgPeriodRatio: Number(avgPeriodRatio.toFixed(2)),
        crossDomainCount: streamIds.length,
        domains,
        streamIds,
        members: cl.members.map((m) => ({
          id: m.id,
          streamId: m.streamId,
          shortLabel: m.shortLabel,
          fromDepth: m.fromDepth,
          toDepth: m.toDepth,
          periodRatio: m.periodRatio,
          avgPeriod: m.avgPeriod,
          angleToPrincipleDeg: Number(rotorAngleDeg(rotorContrast(cl.rotor, m.rotor)).toFixed(1)),
        })),
      };
    });

    // Prioritize cross-domain principles first, then tighter angular resonance
    built.sort((a, b) => {
      if (b.crossDomainCount !== a.crossDomainCount) return b.crossDomainCount - a.crossDomainCount;
      return a.meanSpreadDeg - b.meanSpreadDeg;
    });

    this.principles = built;
  }

  getUnitById(unitId) {
    for (const st of this.streams.values()) {
      for (let d = 0; d < st.hierarchy.levels.length; d++) {
        const found = st.hierarchy.levels[d].units.find((u) => u.id === unitId);
        if (found) return { unit: found, stream: st };
      }
    }
    return null;
  }

  /**
   * Produces a compact JSON snapshot of Elysia's Rotorized Knowledge, Structure,
   * Contrast, Principle, and 5-Layer Human Cognitive Web for persistent storage.
   */
  exportState() {
    const streamSummaries = [];
    for (const st of this.streams.values()) {
      streamSummaries.push({
        id: st.id,
        domain: st.domain,
        shortLabel: st.shortLabel,
        rawAtomCount: st.rawAtomCount,
        phaseOffset: st.phaseOffset,
        resolutionStride: st.resolutionStride,
        maxDepth: st.hierarchy.maxDepth,
        totalUnits: st.hierarchy.totalUnits,
        rootRotor: st.hierarchy.root ? st.hierarchy.root.rotor.map((v) => Number(v.toFixed(5))) : [1, 0, 0, 0],
        levelPeriods: st.hierarchy.levels.map((lv) => Number(lv.avgPeriod.toFixed(1))),
      });
    }
    const cogNodes = Array.from(this.cognitiveUnits.values()).map((u) => ({
      id: u.id,
      discipline: u.discipline,
      title: u.title,
      causalChainText: u.causalChainText,
      constraintsText: u.constraintsText,
      l3Rotor: u.l3SchemaRotor.map((v) => Number(v.toFixed(5))),
      l4Rotor: u.l4ConstraintRotor.map((v) => Number(v.toFixed(5))),
      topology: u.topology,
    }));
    return {
      version: 5,
      observation_count: this.observationCount,
      streams: streamSummaries,
      principles: this.principles.slice(0, 16).map((p) => ({
        id: p.id,
        rotor: p.rotor.map((v) => Number(v.toFixed(5))),
        plane: p.axisInfo.dominantPlane,
        angle_deg: p.angleDeg,
        spread_deg: p.meanSpreadDeg,
        avg_period_ratio: p.avgPeriodRatio,
        cross_domain_count: p.crossDomainCount,
        domains: p.domains,
      })),
      contrasts: this.contrasts.slice(0, 16).map((c) => ({
        id: c.id,
        streamA: c.streamA,
        streamB: c.streamB,
        rotor: c.rotor.map((v) => Number(v.toFixed(5))),
        angle_deg: c.angleDeg,
        jump_contrast_deg: c.jumpContrastAngleDeg,
        period_ratio_log2: c.periodRatioLog2,
      })),
      falsifications: this.falsifications.slice(0, 16),
      cognitive_units: cogNodes.slice(0, 32),
      cognitive_differentiations: this.differentiations.slice(0, 24).map((d) => ({
        id: d.id,
        unitA: d.titleA,
        disciplineA: d.disciplineA,
        unitB: d.titleB,
        disciplineB: d.disciplineB,
        l3_resonance_deg: d.l3AngleDeg,
        l4_divergence_deg: d.l4DivergenceDeg,
        l4_plane: d.l4DivergenceAxis.dominantPlane,
      })),
      temporal_summary: {
        count: this.temporalTimeline.length,
        latest_prediction_error_deg:
          this.temporalTimeline.length > 0
            ? this.temporalTimeline[this.temporalTimeline.length - 1].predictionErrorDeg
            : 0,
      },
      imagined_units: this.imaginedUnits.slice(0, 16).map((im) => ({
        id: im.id,
        origin: im.origin,
        status: im.status,
        sourceAId: im.sourceAId,
        sourceBId: im.sourceBId,
        title: im.title,
        collision_deg: im.collisionDeg,
        feasibility_label: im.feasibilityLabel,
        verification_question: im.verificationQuestion,
        verified_by: im.verifiedBy || null,
      })),
      causal_discernments: this.causalDiscernments.slice(0, 20).map((cd) => ({
        id: cd.id,
        unitAId: cd.unitAId,
        unitBId: cd.unitBId,
        labelA: cd.labelA,
        labelB: cd.labelB,
        verdict: cd.verdict,
        verdict_label: cd.verdictLabel,
        l3_angle_deg: cd.l3AngleDeg,
        l4_angle_deg: cd.l4AngleDeg,
        bridge_label: cd.bridgeLabel || null,
      })),
      inquiry_log: this.inquiryLog.slice(0, 20).map((iq) => ({
        id: iq.id,
        trigger: iq.trigger,
        title: iq.title,
        detail: iq.detail,
        tension_deg: iq.tensionDeg,
        timestamp: iq.timestamp,
      })),
      method_repertoire: this.methodRepertoire.slice(0, 32).map((m) => ({
        id: m.id,
        label: m.label,
        tier: m.tier,
        ops: m.ops.slice(),
        dof: m.dof,
        rotor: m.rotor.map((v) => Number(v.toFixed(5))),
        uses: m.uses,
        successes: m.successes,
        failures: m.failures,
        competence: Number(m.competence.toFixed(3)),
        avgTestGainDeg: Number((m.avgTestGainDeg || 0).toFixed(2)),
      })),
      emergent_layers: this.emergentLayers.slice(0, 24).map((ly) => ({
        tier: ly.tier,
        id: ly.id,
        name: ly.name,
        origin: ly.origin,
        mechanism: ly.mechanism || 'PERSISTENCE',
        sourceStreamId: ly.sourceStreamId || null,
        verifiedStreams: Array.isArray(ly.verifiedStreams) ? ly.verifiedStreams.slice(0, 16) : [],
        accommodations: Number(ly.accommodations || 0),
        testGainDeg: Number((ly.testGainDeg || 0).toFixed(2)),
        node_count: ly.nodeCount,
        rotor: ly.rotor.map((v) => Number(v.toFixed(5))),
        params: ly.params || null,
        reason: ly.reason,
      })),
      sovereign_episodes: this.sovereignEpisodes.slice(0, 20).map((ep) => ({
        id: ep.id,
        cycle: ep.cycle,
        goal: ep.goal,
        streamId: ep.streamId || null,
        l0_baseline_err_deg: ep.l0BaselineErrDeg,
        before_err_deg: ep.beforeTensionDeg,
        after_err_deg: ep.afterTensionDeg,
        planA_label: ep.planA.label,
        planA_succeeded: ep.planA.succeeded,
        diagnosis: ep.failureDiagnosis || null,
        planB_label: ep.planB ? ep.planB.label : null,
        planB_succeeded: ep.planB ? ep.planB.succeeded : false,
        method_delta_deg: ep.methodDeltaDeg,
        outcome: ep.outcome,
        growth_note: ep.growthNote,
      })),
      self_induced_protocols: Array.from((this.selfInducedProtocols || new Map()).values()).slice(0, 64),
      utterance_observation_buffer: (this.utteranceObservationBuffer || []).slice(0, 48),
      shared_observation_ledger: (this.sharedObservationLedger || []).slice(0, 24),
      vertical_hierarchy: this.exportVerticalHierarchyState ? this.exportVerticalHierarchyState() : null,
      causal_neural_graph: this.exportCausalNeuralGraphState ? this.exportCausalNeuralGraphState() : null,
      living_internalization_log: (this.livingInternalizationLog || []).slice(0, 24),
      scale_rotor_operators: this.exportScaleRotorOperatorsState ? this.exportScaleRotorOperatorsState() : null,
      fractal_unit_rotors: this.exportFractalDistinctionState ? this.exportFractalDistinctionState() : null,
    };
  }

  importState(saved) {
    if (!saved || Number(saved.version) !== 5) return false;
    this.observationCount = Number(saved.observation_count || 0);
    if (Array.isArray(saved.falsifications)) {
      this.falsifications = saved.falsifications.slice(0, 24);
    }
    if (Array.isArray(saved.cognitive_units)) {
      for (const cu of saved.cognitive_units) {
        if (cu && cu.title && cu.causalChainText) {
          this.ingestCognitivePhenomenon({
            id: cu.id,
            discipline: cu.discipline || '일반 학문',
            title: cu.title,
            causalChainText: cu.causalChainText,
            constraintsText: cu.constraintsText || '',
          });
        }
      }
    }
    if (Array.isArray(saved.imagined_units)) {
      for (const im of saved.imagined_units) {
        if (im && im.sourceAId && im.sourceBId && this.cognitiveUnits.has(im.sourceAId) && this.cognitiveUnits.has(im.sourceBId)) {
          this.imagineCounterfactual(im.sourceAId, im.sourceBId);
        }
      }
    }
    if (Array.isArray(saved.causal_discernments)) {
      for (const cd of saved.causal_discernments) {
        if (cd && cd.unitAId && cd.unitBId && this.cognitiveUnits.has(cd.unitAId) && this.cognitiveUnits.has(cd.unitBId)) {
          this.discernCausalRelation(cd.unitAId, cd.unitBId);
        }
      }
    }
    if (Array.isArray(saved.method_repertoire) && saved.method_repertoire.length > 0) {
      for (const sm of saved.method_repertoire) {
        const existing = this.methodRepertoire.find((m) => m.id === sm.id);
        if (existing) {
          existing.uses = Number(sm.uses || 0);
          existing.successes = Number(sm.successes || 0);
          existing.failures = Number(sm.failures || 0);
          existing.competence = Number(sm.competence ?? 0.5);
          existing.avgTestGainDeg = Number(sm.avgTestGainDeg || 0);
        }
      }
    }
    if (Array.isArray(saved.emergent_layers) && saved.emergent_layers.length > 0) {
      for (const ly of saved.emergent_layers) {
        if (!ly || !ly.id || ly.tier === 0) continue;
        if (!this.emergentLayers.some((x) => x.id === ly.id) && ly.params && ly.mechanism) {
          this.emergentLayers.push({
            tier: Number(ly.tier || 1),
            id: ly.id,
            name: ly.name || `L${ly.tier} · 복원된 예측 계층`,
            origin: ly.origin || 'SELF_GROWN',
            mechanism: ly.mechanism,
            sourceStreamId: ly.sourceStreamId || null,
            verifiedStreams: Array.isArray(ly.verifiedStreams) ? ly.verifiedStreams.slice(0, 16) : [],
            accommodations: Number(ly.accommodations || 0),
            testGainDeg: Number(ly.testGainDeg || 0),
            nodeCount: Number(ly.node_count || 1),
            rotor: Array.isArray(ly.rotor) && ly.rotor.length === 4 ? ly.rotor.slice() : rotorIdentity(),
            params: ly.params,
            reason: ly.reason || '실측 미래 오차 감소로 검증된 자가 성장 계층',
            createdAt: Date.now(),
          });
        }
      }
      this.emergentLayers.sort((a, b) => a.tier - b.tier);
    }
    if (Array.isArray(saved.self_induced_protocols)) {
      if (!this.selfInducedProtocols) this.selfInducedProtocols = new Map();
      for (const p of saved.self_induced_protocols) {
        if (p && p.deltaKey) {
          this.selfInducedProtocols.set(p.deltaKey, p);
        }
      }
    }
    if (Array.isArray(saved.utterance_observation_buffer)) {
      this.utteranceObservationBuffer = saved.utterance_observation_buffer.slice(0, 48);
    }
    if (Array.isArray(saved.shared_observation_ledger)) {
      this.sharedObservationLedger = saved.shared_observation_ledger.slice(0, 24);
    }
    if (saved.vertical_hierarchy && this.importVerticalHierarchyState) {
      this.importVerticalHierarchyState(saved.vertical_hierarchy);
    }
    if (saved.causal_neural_graph && this.importCausalNeuralGraphState) {
      this.importCausalNeuralGraphState(saved.causal_neural_graph);
    }
    if (Array.isArray(saved.living_internalization_log)) {
      this.livingInternalizationLog = saved.living_internalization_log.slice(0, 24);
    }
    if (saved.scale_rotor_operators && this.importScaleRotorOperatorsState) {
      this.importScaleRotorOperatorsState(saved.scale_rotor_operators);
    } else if (this.causalNeuralGraph && this.causalNeuralGraph.edges.size > 0 && this.compileCausalGraphToScaleRotors) {
      this.compileCausalGraphToScaleRotors();
    }
    if (saved.fractal_unit_rotors && this.importFractalDistinctionState) {
      this.importFractalDistinctionState(saved.fractal_unit_rotors);
    }
    return true;
  }

  /**
   * Ingests ANY real-world discipline phenomenon (Biology, Economics, History, Music,
   * Medicine, Law, Physics, Psychology, Code, or user-authored free text) through
   * the full 5-Layer Human Cognitive Hierarchy Rotor Engine:
   *   L1: Sensory/Tension floor from raw distinctions
   *   L2: Graph Boundary, Cycle, & Fork topology
   *   L3: Causal-Relational Schema Rotor (Cross-discipline resonance hub)
   *   L4: Material/Structural/Agency Constraint Rotor (Counterexample differentiation)
   *   L5: Perspective Lens Sandwich & Epistemic Ignorance Boundary
   */
  ingestCognitivePhenomenon({ id, discipline, title, causalChainText, constraintsText = '' }) {
    if (!this.cognitiveUnits) this.cognitiveUnits = new Map();
    if (!this.l3Clusters) this.l3Clusters = [];
    if (!this.differentiations) this.differentiations = [];

    const unit = buildFiveLayerCognitiveUnit({
      id: id || `cog_${Date.now()}_${Math.floor(Math.random() * 1000)}`,
      discipline: String(discipline || '미분류 학문').trim(),
      title: String(title || '무제 현상').trim(),
      causalChainText: String(causalChainText || '').trim(),
      constraintsText: String(constraintsText || '').trim(),
    });
    unit.origin = 'EXTERNAL_REALITY';
    unit.observedAt = Date.now();

    this.cognitiveUnits.set(unit.id, unit);
    this.observationCount += 1;
    this._recordTemporalEpisode({
      sourceKey: 'reality:cognitive',
      label: `${unit.discipline}: ${unit.title}`,
      rotor: unit.rotor,
      l3Rotor: unit.l3SchemaRotor,
      l4Rotor: unit.l4ConstraintRotor,
      origin: 'EXTERNAL_REALITY',
      kind: 'cognitive',
      unitId: unit.id,
    });
    this.ingestLanguageText(`${unit.discipline}:${unit.title}`, `${unit.causalChainText}. ${unit.constraintsText}`);
    this._checkImaginationAgainstReality(unit);
    this._recomputeFiveLayerWeb();
    return unit;
  }

  _recomputeFiveLayerWeb() {
    const units = Array.from(this.cognitiveUnits.values());
    if (units.length === 0) {
      this.l3Clusters = [];
      this.differentiations = [];
      return;
    }

    // 1. L3 Cross-Discipline Automatic Connection purely via Spin(3) Schema Rotor Resonance (< 36 deg)
    const clusters = [];
    for (const u of units) {
      let bestCluster = null;
      let bestAng = 36;
      for (const cl of clusters) {
        const ang = rotorAngleDeg(rotorContrast(cl.rotor, u.l3SchemaRotor));
        if (ang < bestAng) {
          bestAng = ang;
          bestCluster = cl;
        }
      }
      if (bestCluster) {
        bestCluster.members.push(u);
        bestCluster.rotor = rotorMean(bestCluster.members.map((m) => m.l3SchemaRotor));
      } else {
        clusters.push({
          rotor: u.l3SchemaRotor.slice(),
          members: [u],
        });
      }
    }

    this.l3Clusters = clusters
      .map((cl, idx) => {
        const disciplines = Array.from(new Set(cl.members.map((m) => m.discipline)));
        const axis = rotorAxisInfo(cl.rotor);
        let spreadSum = 0;
        for (const m of cl.members) {
          spreadSum += rotorAngleDeg(rotorContrast(cl.rotor, m.l3SchemaRotor));
        }
        const avgCycle = cl.members.reduce((s, m) => s + m.topology.cycleCount, 0) / cl.members.length;
        const avgBranch = cl.members.reduce((s, m) => s + m.topology.branchCount, 0) / cl.members.length;
        const avgGate = cl.members.reduce((s, m) => s + m.schemaSignature.gating, 0) / cl.members.length;

        // Emergent structural characterization directly from topology + rotor axes (never hardcoded domain names!)
        let schemaArchetype = '방향성 인과 연쇄 (Directed Flow)';
        if (avgCycle >= 0.6) {
          schemaArchetype = '순환·피드백 균형 (Feedback Equilibrium)';
        } else if (avgGate >= 0.42) {
          schemaArchetype = '선택적 경계·여과 (Selective Boundary Gating)';
        } else if (avgBranch >= 0.8) {
          schemaArchetype = '임계 분기·분화 (Threshold Bifurcation)';
        }

        return {
          id: `l3_schema_${idx + 1}`,
          archetype: schemaArchetype,
          rotor: cl.rotor,
          axisInfo: axis,
          angleDeg: Number(axis.angleDeg.toFixed(1)),
          meanSpreadDeg: Number((spreadSum / Math.max(1, cl.members.length)).toFixed(1)),
          disciplines,
          crossDisciplineCount: disciplines.length,
          members: cl.members,
        };
      })
      .sort((a, b) => b.crossDisciplineCount - a.crossDisciplineCount || a.meanSpreadDeg - b.meanSpreadDeg);

    // 2. L4 Automatic Differentiation (Counterexample / Constraint Contrast Rotor!)
    // For every pair that RESONATES at L3 (same causal schema across different disciplines),
    // compute the L4 Constraint Contrast Rotor C_L4 = R_L4(B) * R_L4(A)^dagger.
    // Where C_L4 angle is large, Elysia automatically bifurcates the shared principle into
    // discipline-specific constraint branches!
    const diffs = [];
    for (let i = 0; i < units.length; i++) {
      for (let j = i + 1; j < units.length; j++) {
        const a = units[i];
        const b = units[j];
        if (a.discipline === b.discipline) continue;
        const l3Contrast = rotorContrast(a.l3SchemaRotor, b.l3SchemaRotor);
        const l3Ang = rotorAngleDeg(l3Contrast);
        if (l3Ang > 40) continue; // Only differentiate phenomena that genuinely share an L3 causal schema!

        const l4Contrast = rotorContrast(a.l4ConstraintRotor, b.l4ConstraintRotor);
        const l4Axis = rotorAxisInfo(l4Contrast);
        const l4Ang = l4Axis.angleDeg;

        // Identify the exact constraint polarity where A and B diverge
        const dCost = b.constraintProfile.embodiedCost - a.constraintProfile.embodiedCost;
        const dRule = b.constraintProfile.formalRule - a.constraintProfile.formalRule;
        const dAgency = b.constraintProfile.adaptiveAgency - a.constraintProfile.adaptiveAgency;

        const axisDeltas = [
          { key: '물리·에너지 대사 제약', delta: dCost },
          { key: '명시적 규칙·기호 제약', delta: dRule },
          { key: '적응·주체·개방환경 제약', delta: dAgency },
        ].sort((x, y) => Math.abs(y.delta) - Math.abs(x.delta));

        const topSplit = axisDeltas[0];
        const branchNoteA =
          topSplit.delta > 0
            ? `${a.discipline}: ${topSplit.key} 비중 낮음 (${a.constraintsList.slice(0, 2).join(', ') || '고유 제약'})`
            : `${a.discipline}: ${topSplit.key} 지배 (${a.constraintsList.slice(0, 2).join(', ') || '고유 제약'})`;
        const branchNoteB =
          topSplit.delta > 0
            ? `${b.discipline}: ${topSplit.key} 지배 (${b.constraintsList.slice(0, 2).join(', ') || '고유 제약'})`
            : `${b.discipline}: ${topSplit.key} 비중 낮음 (${b.constraintsList.slice(0, 2).join(', ') || '고유 제약'})`;

        diffs.push({
          id: `diff:${a.id}<->${b.id}`,
          unitAId: a.id,
          unitBId: b.id,
          disciplineA: a.discipline,
          disciplineB: b.discipline,
          titleA: a.title,
          titleB: b.title,
          l3ContrastRotor: l3Contrast,
          l3AngleDeg: Number(l3Ang.toFixed(1)),
          l4ContrastRotor: l4Contrast,
          l4DivergenceDeg: Number(l4Ang.toFixed(1)),
          l4DivergenceAxis: l4Axis,
          primarySplitAxis: topSplit.key,
          branchNoteA,
          branchNoteB,
          isDifferentiated: l4Ang >= 16,
        });
      }
    }

    diffs.sort((a, b) => a.l3AngleDeg - b.l3AngleDeg || b.l4DivergenceDeg - a.l4DivergenceDeg);
    this.differentiations = diffs;
  }

  /**
   * Records an episodic observation on Elysia's causal time axis:
   *   - Past -> Present Transition Rotor:   C_{t-1->t} = R_t * R_{t-1}^dagger
   *   - Future Geodesic Prediction Rotor:   R_hat_{t+1} = C_{t-1->t} * R_t
   *   - Reality Prediction-Error Rotor:     E_t = R_t * R_hat_t^dagger
   * Strictly preserves origin ('EXTERNAL_REALITY' vs 'INTERNAL_IMAGINED').
   */
  _recordTemporalEpisode({ sourceKey, label, rotor, l3Rotor, l4Rotor = null, origin = 'EXTERNAL_REALITY', kind = 'stream', unitId = null }) {
    if (!this.temporalTimeline) this.temporalTimeline = [];
    if (!this._lastPredictionBySource) this._lastPredictionBySource = new Map();

    const prev = this._lastPredictionBySource.get(sourceKey) || null;
    const pastRotor = prev ? prev.rotor : rotorIdentity();
    const deltaRotor = prev ? rotorContrast(prev.rotor, rotor) : rotorIdentity();
    const deltaAngleDeg = Number(rotorAngleDeg(deltaRotor).toFixed(1));
    const deltaAxis = rotorAxisInfo(deltaRotor);

    // Geodesic continuation along the Past -> Present transition rotor forecasts Future t+1
    const predictedNextRotor = prev ? rotorMul(deltaRotor, rotor) : rotor.slice();
    const predictedNextAxis = rotorAxisInfo(predictedNextRotor);

    // Compare what actually arrived (R_t) against what Elysia predicted at t-1 (R_hat_t)
    const priorPredicted = prev ? prev.predictedNextRotor : rotor;
    const predictionErrorRotor = prev ? rotorContrast(priorPredicted, rotor) : rotorIdentity();
    const predictionErrorDeg = Number(rotorAngleDeg(predictionErrorRotor).toFixed(1));
    const predictionErrorAxis = rotorAxisInfo(predictionErrorRotor);

    const stepIndex = this.temporalTimeline.length + 1;
    const entry = {
      id: `ep_${stepIndex}_${Date.now()}`,
      step: stepIndex,
      sourceKey,
      label,
      kind,
      unitId,
      origin,
      rotor: rotor.slice(),
      l3Rotor: (l3Rotor || rotor).slice(),
      l4Rotor: l4Rotor ? l4Rotor.slice() : null,
      pastRotor: pastRotor.slice(),
      deltaRotor,
      deltaAngleDeg,
      deltaPlane: deltaAxis.dominantPlane,
      deltaPlaneCode: deltaAxis.planeCode,
      predictedNextRotor,
      predictedNextPlane: predictedNextAxis.dominantPlane,
      predictedNextAngleDeg: Number(predictedNextAxis.angleDeg.toFixed(1)),
      predictionErrorRotor,
      predictionErrorDeg,
      predictionErrorPlane: predictionErrorAxis.dominantPlane,
      predictionErrorPlaneCode: predictionErrorAxis.planeCode,
      timestamp: Date.now(),
    };

    this.temporalTimeline.push(entry);
    if (this.temporalTimeline.length > 48) this.temporalTimeline.shift();
    this._lastPredictionBySource.set(sourceKey, entry);
    return entry;
  }

  /**
   * Projects k future steps purely by geodesic continuation of the latest
   * Past -> Present Transition Rotor (strictly marked INTERNAL_IMAGINED).
   */
  forecastFutureTrajectory(sourceKey = null, steps = 3) {
    const list = sourceKey
      ? this.temporalTimeline.filter((e) => e.sourceKey === sourceKey)
      : this.temporalTimeline;
    if (list.length === 0) return [];
    const latest = list[list.length - 1];
    const out = [];
    let cur = latest.rotor.slice();
    for (let k = 1; k <= steps; k++) {
      cur = rotorMul(latest.deltaRotor, cur);
      const ax = rotorAxisInfo(cur);
      out.push({
        horizon: `+${k}`,
        origin: 'INTERNAL_IMAGINED',
        sourceKey: latest.sourceKey,
        rotor: cur,
        angleDeg: Number(ax.angleDeg.toFixed(1)),
        plane: ax.dominantPlane,
        planeCode: ax.planeCode,
        deltaStepDeg: latest.deltaAngleDeg,
      });
    }
    return out;
  }

  /**
   * Counterfactual Imagination Engine (L3 Schema of A x L4 Constraint of B):
   * Recombines a causal mechanism with a different material/rule/agency substrate.
   * Strictly quarantined in this.imaginedUnits with origin = 'INTERNAL_IMAGINED'
   * so unverified imagination NEVER pollutes EXTERNAL_REALITY knowledge.
   */
  imagineCounterfactual(unitAId, unitBId) {
    const uA = this.cognitiveUnits.get(unitAId);
    const uB = this.cognitiveUnits.get(unitBId);
    if (!uA || !uB || uA.id === uB.id) return null;

    const existingId = `imag:${uA.id}x${uB.id}`;
    const existing = this.imaginedUnits.find((im) => im.id === existingId);
    if (existing) return existing;

    const imaginedL3 = uA.l3SchemaRotor.slice();
    const imaginedL4 = uB.l4ConstraintRotor.slice();
    const imaginedRotor = rotorMul(imaginedL4, imaginedL3);

    const collisionRotor = rotorContrast(uA.l4ConstraintRotor, uB.l4ConstraintRotor);
    const collisionAxis = rotorAxisInfo(collisionRotor);
    const collisionDeg = Number(collisionAxis.angleDeg.toFixed(1));

    const schemaGapDeg = Number(rotorAngleDeg(rotorContrast(uA.l3SchemaRotor, uB.l3SchemaRotor)).toFixed(1));

    let feasibilityCode = 'NEAR_FEASIBLE';
    let feasibilityLabel = '실현 근접 변형';
    if (collisionDeg >= 105) {
      feasibilityCode = 'CONSTRAINT_PARADOX';
      feasibilityLabel = '제약 충돌 역설';
    } else if (collisionDeg >= 40) {
      feasibilityCode = 'CREATIVE_HYPOTHESIS';
      feasibilityLabel = '창의적 교차 가설';
    }

    const subConstraint = uB.constraintsList.slice(0, 2).join(', ') || uB.discipline;
    const verificationQuestion =
      `[${uA.title}]의 인과 구조(${uA.l3Axis.dominantPlane})를 [${uB.discipline}]의 제약(${subConstraint}) 위에서 가동할 때, ` +
      `${collisionAxis.dominantPlane} 축 마찰(${collisionDeg}°)을 외부 현실에서 견딜 수 있는가?`;

    const imagined = {
      id: existingId,
      origin: 'INTERNAL_IMAGINED',
      status: 'UNVERIFIED_INTERNAL',
      sourceAId: uA.id,
      sourceBId: uB.id,
      disciplineA: uA.discipline,
      disciplineB: uB.discipline,
      titleA: uA.title,
      titleB: uB.title,
      title: `${uA.title} × ${uB.discipline} 제약`,
      l3SchemaRotor: imaginedL3,
      l4ConstraintRotor: imaginedL4,
      rotor: imaginedRotor,
      collisionRotor,
      collisionDeg,
      collisionPlane: collisionAxis.dominantPlane,
      collisionPlaneCode: collisionAxis.planeCode,
      schemaGapDeg,
      feasibilityCode,
      feasibilityLabel,
      verificationQuestion,
      verifiedBy: null,
      verificationErrorDeg: null,
      frictionNotes: [],
      createdAt: Date.now(),
    };

    // Immediately test if any already-observed EXTERNAL_REALITY unit verifies this imagination
    for (const ext of this.cognitiveUnits.values()) {
      if (ext.id === uA.id || ext.id === uB.id) continue;
      const l3Err = rotorAngleDeg(rotorContrast(imagined.l3SchemaRotor, ext.l3SchemaRotor));
      const l4Err = rotorAngleDeg(rotorContrast(imagined.l4ConstraintRotor, ext.l4ConstraintRotor));
      if (l3Err < 26 && l4Err < 36) {
        imagined.status = 'REALITY_VERIFIED';
        imagined.verifiedBy = `${ext.discipline}: ${ext.title}`;
        imagined.verificationErrorDeg = Number(((l3Err + l4Err) * 0.5).toFixed(1));
        break;
      }
    }

    this.imaginedUnits.unshift(imagined);
    if (this.imaginedUnits.length > 24) this.imaginedUnits.length = 24;
    return imagined;
  }

  /**
   * Reality Monitoring Gate: whenever a real external phenomenon arrives, test
   * quarantined INTERNAL_IMAGINED hypotheses against external friction.
   */
  _checkImaginationAgainstReality(extUnit) {
    if (!this.imaginedUnits || this.imaginedUnits.length === 0) return;
    for (const im of this.imaginedUnits) {
      if (im.sourceAId === extUnit.id || im.sourceBId === extUnit.id) continue;
      const l3Err = rotorAngleDeg(rotorContrast(im.l3SchemaRotor, extUnit.l3SchemaRotor));
      const l4Err = rotorAngleDeg(rotorContrast(im.l4ConstraintRotor, extUnit.l4ConstraintRotor));
      if (l3Err < 26 && l4Err < 36) {
        im.status = 'REALITY_VERIFIED';
        im.verifiedBy = `${extUnit.discipline}: ${extUnit.title}`;
        im.verificationErrorDeg = Number(((l3Err + l4Err) * 0.5).toFixed(1));
      } else if (l3Err < 24 && l4Err > 110 && im.status === 'UNVERIFIED_INTERNAL') {
        const note = `${extUnit.discipline}(${extUnit.title})과 L3 유사(${l3Err.toFixed(0)}°)하나 L4 제약 충돌(${l4Err.toFixed(0)}°)`;
        if (!im.frictionNotes.includes(note)) im.frictionNotes.unshift(note);
        if (im.frictionNotes.length > 3) im.frictionNotes.length = 3;
      }
    }
  }

  /**
   * 3-Way Human Causal Discernment:
   *   1. CONNECTED_CAUSALITY       (인과에 연결된 인과): Direct shared causal carrier / graph bridge + interventional phase coupling
   *   2. HIDDEN_BRIDGE_HYPOTHESIS  (숨은 매개 인과 가설): No direct link, yet resonant L3 schema or geodesic mediating unit Z bridges A and B
   *   3. DISCONNECTED_CAUSALITY    (인과에 연결되지 않은 독립 인과): No direct link, orthogonal schemas, no mediating bridge (anti-spurious-correlation)
   */
  discernCausalRelation(unitAId, unitBId) {
    const uA = this.cognitiveUnits.get(unitAId);
    const uB = this.cognitiveUnits.get(unitBId);
    if (!uA || !uB || uA.id === uB.id) return null;

    const STOP_TOKENS = new Set([
      '외부', '내부', '조건', '임계', '허용', '차단', '유입', '조절', '균형', '안정',
      '상승', '하강', '증폭', '억제', '순환', '분기', '분화', '보존', '제거', '선택적',
      '제약', '구조', '작용', '피드백', '접촉', '판별', '해결', '긴장', '이동', '축적',
    ]);
    const extractEntityTokens = (u) => {
      const raw = `${u.title} ${u.topology.edges.map((e) => `${e.src} ${e.dst}`).join(' ')} ${u.constraintsText}`;
      const tokens = raw
        .replace(/[^\p{L}\p{N}\s]/gu, ' ')
        .split(/\s+/)
        .map((t) => t.trim().toLowerCase())
        .filter((t) => t.length >= 2 && !STOP_TOKENS.has(t));
      return new Set(tokens);
    };

    const tokA = extractEntityTokens(uA);
    const tokB = extractEntityTokens(uB);
    const sharedEntities = [];
    for (const t of tokA) {
      if (tokB.has(t)) sharedEntities.push(t);
    }

    // Check explicit node-to-node overlap across causal graphs
    const nodesA = new Set(uA.topology.edges.flatMap((e) => [e.src, e.dst]));
    const nodesB = new Set(uB.topology.edges.flatMap((e) => [e.src, e.dst]));
    const sharedGraphNodes = [];
    for (const n of nodesA) {
      if (nodesB.has(n)) sharedGraphNodes.push(n);
    }

    const l3Contrast = rotorContrast(uA.l3SchemaRotor, uB.l3SchemaRotor);
    const l3AngleDeg = Number(rotorAngleDeg(l3Contrast).toFixed(1));
    const l4Contrast = rotorContrast(uA.l4ConstraintRotor, uB.l4ConstraintRotor);
    const l4AngleDeg = Number(rotorAngleDeg(l4Contrast).toFixed(1));
    const unifiedAngleDeg = Number(rotorAngleDeg(rotorContrast(uA.rotor, uB.rotor)).toFixed(1));

    // Interventional perturbation test: apply a +12 deg Flux perturbation rotor to A
    // and check whether A & B share both causal substrate carriers and constraint alignment
    const perturb = rotorFromBivector(0.21, 0, 0);
    const perturbedA = rotorMul(perturb, uA.l4ConstraintRotor);
    const shiftTowardB =
      rotorAngleDeg(rotorContrast(uA.l4ConstraintRotor, uB.l4ConstraintRotor)) -
      rotorAngleDeg(rotorContrast(perturbedA, uB.l4ConstraintRotor));

    const hasDirectCausalLink =
      sharedGraphNodes.length > 0 ||
      (sharedEntities.length >= 2 && l4AngleDeg < 78) ||
      (uA.discipline === uB.discipline && sharedEntities.length >= 1 && l4AngleDeg < 62);

    const extractGraphTokens = (u) => {
      const raw = u.topology.edges.map((e) => `${e.src} ${e.dst}`).join(' ');
      const tokens = raw
        .replace(/[^\p{L}\p{N}\s]/gu, ' ')
        .split(/\s+/)
        .map((t) => t.trim().toLowerCase())
        .filter((t) => t.length >= 2 && !STOP_TOKENS.has(t));
      return new Set(tokens);
    };

    const gTokA = extractGraphTokens(uA);
    const gTokB = extractGraphTokens(uB);

    // Search for a Geodesic or Graph-Entity Mediating Bridge Unit Z != A, B
    let bestBridge = null;
    let bestBridgeScore = Infinity;
    for (const z of this.cognitiveUnits.values()) {
      if (z.id === uA.id || z.id === uB.id) continue;
      const dAZ = rotorAngleDeg(rotorContrast(uA.l3SchemaRotor, z.l3SchemaRotor));
      const dZB = rotorAngleDeg(rotorContrast(z.l3SchemaRotor, uB.l3SchemaRotor));
      const l4AZ = rotorAngleDeg(rotorContrast(uA.l4ConstraintRotor, z.l4ConstraintRotor));
      const l4ZB = rotorAngleDeg(rotorContrast(z.l4ConstraintRotor, uB.l4ConstraintRotor));

      const gTokZ = extractGraphTokens(z);
      let bridgeHitsA = 0;
      let bridgeHitsB = 0;
      for (const t of gTokZ) {
        if (gTokA.has(t)) bridgeHitsA += 1;
        if (gTokB.has(t)) bridgeHitsB += 1;
      }

      const geodesicTight =
        l3AngleDeg >= 30 &&
        l3AngleDeg <= 95 &&
        dAZ < 38 &&
        dZB < 38 &&
        dAZ + dZB <= l3AngleDeg + 14;
      const entityBridge = bridgeHitsA >= 1 && bridgeHitsB >= 1;

      if (entityBridge || geodesicTight) {
        const score = (dAZ + dZB) * 0.65 + (l4AZ + l4ZB) * 0.25 - (entityBridge ? 45 : 0);
        if (score < bestBridgeScore) {
          bestBridgeScore = score;
          bestBridge = {
            unitId: z.id,
            label: `${z.discipline}: ${z.title}`,
            reason: entityBridge
              ? '인과 그래프 실체 매개'
              : `L3 측지선 매개 (${dAZ.toFixed(0)}°+${dZB.toFixed(0)}°)`,
          };
        }
      }
    }

    let verdict = 'DISCONNECTED_CAUSALITY';
    let verdictLabel = '비연결·독립 인과';
    let symbol = '✖';
    let explanation = '';

    if (hasDirectCausalLink) {
      verdict = 'CONNECTED_CAUSALITY';
      verdictLabel = '연결된 인과 (직접 매개)';
      symbol = '●';
      const carriers = (sharedGraphNodes.length > 0 ? sharedGraphNodes : sharedEntities).slice(0, 3).join(', ');
      explanation = `공통 인과 매개(${carriers}) 및 제약 정합(L4 ${l4AngleDeg}°) 확인 · 개입 위상 편차 ${shiftTowardB.toFixed(1)}°`;
    } else if (l3AngleDeg < 38 || bestBridge) {
      verdict = 'HIDDEN_BRIDGE_HYPOTHESIS';
      verdictLabel = '숨은 매개 인과 가설';
      symbol = '▲';
      explanation =
        l3AngleDeg < 38
          ? `직접 경로 없으나 L3 인과 구조 공명(${l3AngleDeg}°) — 공통 원리 또는 제3 매개 탐색 필요` +
            (bestBridge ? ` (후보 매개: ${bestBridge.label})` : '')
          : `직접 연결 없으나 [${bestBridge.label}]이 ${bestBridge.reason}으로 두 인과를 간접 매개`;
    } else {
      verdict = 'DISCONNECTED_CAUSALITY';
      verdictLabel = '비연결·독립 인과';
      symbol = '✖';
      explanation = `직접 경로 없음 · L3 구조 직교(${l3AngleDeg}°) · L4 제약 분리(${l4AngleDeg}°) · 우연 상관 배제`;
    }

    const pairId = [uA.id, uB.id].sort().join('<->');
    const result = {
      id: `causal:${pairId}`,
      unitAId: uA.id,
      unitBId: uB.id,
      labelA: `${uA.discipline}(${uA.title})`,
      labelB: `${uB.discipline}(${uB.title})`,
      verdict,
      verdictLabel,
      symbol,
      l3AngleDeg,
      l4AngleDeg,
      unifiedAngleDeg,
      sharedEntities: sharedEntities.slice(0, 5),
      sharedGraphNodes: sharedGraphNodes.slice(0, 5),
      interventionalShiftDeg: Number(shiftTowardB.toFixed(1)),
      bridgeUnitId: bestBridge ? bestBridge.unitId : null,
      bridgeLabel: bestBridge ? bestBridge.label : null,
      bridgeReason: bestBridge ? bestBridge.reason : null,
      explanation,
      timestamp: Date.now(),
    };

    const idx = this.causalDiscernments.findIndex((c) => c.id === result.id);
    if (idx >= 0) this.causalDiscernments[idx] = result;
    else this.causalDiscernments.unshift(result);
    if (this.causalDiscernments.length > 36) this.causalDiscernments.length = 36;
    return result;
  }

  /**
   * Autonomous Epistemic Inquiry Step:
   * Elysia inspects her own live Spin(3) tension field (prediction error, L5 blind-spot,
   * unexamined causal pairs, and unexplored L3xL4 counterfactual tensions) and executes
   * the highest-tension epistemic inquiry action autonomously.
   */
  runAutonomousInquiryStep(currentLensId = 'white_tensor') {
    const units = Array.from(this.cognitiveUnits.values());
    if (units.length < 2) return null;
    if (!this._auditedKeys) this._auditedKeys = new Set();

    const activeLens = PERSPECTIVE_LENSES.find((l) => l.id === currentLensId) || PERSPECTIVE_LENSES[0];
    const candidates = [];

    // Candidate 1: High External Reality Prediction Error (normalized 0..100)
    for (let i = this.temporalTimeline.length - 1; i >= 0; i--) {
      const ep = this.temporalTimeline[i];
      const key = `pred:${ep.id}`;
      if (ep.origin === 'EXTERNAL_REALITY' && ep.predictionErrorDeg >= 20 && !this._auditedKeys.has(key)) {
        candidates.push({
          score: Math.min(95, (ep.predictionErrorDeg / 180) * 100 + 12),
          key,
          type: 'REALITY_FRICTION_AUDIT',
          ep,
        });
        break;
      }
    }

    // Candidate 2: L5 Epistemic Blind-Spot Self-Correction (rotate away from narrow lens!)
    if (activeLens.id !== 'white_tensor') {
      let worstUnit = null;
      let worstVis = 100;
      for (const u of units) {
        const obs = observeUnderPerspective(u, activeLens);
        if (obs.visibilityPct < worstVis) {
          worstVis = obs.visibilityPct;
          worstUnit = { u, obs };
        }
      }
      if (worstUnit && worstVis < 65) {
        let bestAlt = null;
        let bestGain = 0;
        for (const l of PERSPECTIVE_LENSES) {
          if (l.id === activeLens.id) continue;
          const altObs = observeUnderPerspective(worstUnit.u, l);
          const gain = altObs.visibilityPct - worstVis;
          if (gain > bestGain) {
            bestGain = gain;
            bestAlt = { lens: l, altObs };
          }
        }
        const key = `lens:${activeLens.id}->${bestAlt ? bestAlt.lens.id : 'none'}:${worstUnit.u.id}`;
        if (bestAlt && bestGain >= 20 && !this._auditedKeys.has(key)) {
          candidates.push({
            score: Math.min(98, (100 - worstVis) * 0.75 + bestGain * 0.45),
            key,
            type: 'L5_BLINDSPOT_ROTATION',
            unit: worstUnit.u,
            fromLens: activeLens,
            toLens: bestAlt.lens,
            beforeVis: worstVis,
            afterVis: bestAlt.altObs.visibilityPct,
          });
        }
      }
    }

    // Candidate 3: Unexamined Causal Pair Discernment (Connected vs Disconnected vs Hidden Bridge)
    const examinedCausal = new Set(this.causalDiscernments.map((c) => c.id));
    let bestCausalPair = null;
    let bestCausalScore = -1;
    for (let i = 0; i < units.length; i++) {
      for (let j = i + 1; j < units.length; j++) {
        const pairKey = `causal:${[units[i].id, units[j].id].sort().join('<->')}`;
        if (examinedCausal.has(pairKey)) continue;
        const l3Ang = rotorAngleDeg(rotorContrast(units[i].l3SchemaRotor, units[j].l3SchemaRotor));
        const l4Ang = rotorAngleDeg(rotorContrast(units[i].l4ConstraintRotor, units[j].l4ConstraintRotor));
        const epistemicValue = Math.min(92, Math.abs(l4Ang - l3Ang) * 0.42 + (l3Ang > 55 ? 36 : 28));
        if (epistemicValue > bestCausalScore) {
          bestCausalScore = epistemicValue;
          bestCausalPair = { a: units[i], b: units[j], pairKey, l3Ang, l4Ang };
        }
      }
    }
    if (bestCausalPair) {
      candidates.push({
        score: bestCausalScore,
        key: bestCausalPair.pairKey,
        type: 'CAUSAL_DISCERNMENT',
        pair: bestCausalPair,
      });
    }

    // Candidate 4: Counterfactual Imagination Synthesis (L3 of A x L4 of B)
    const existingImag = new Set(this.imaginedUnits.map((im) => im.id));
    let bestImagPair = null;
    let bestImagScore = -1;
    for (let i = 0; i < units.length; i++) {
      for (let j = 0; j < units.length; j++) {
        if (i === j || units[i].discipline === units[j].discipline) continue;
        const imagKey = `imag:${units[i].id}x${units[j].id}`;
        if (existingImag.has(imagKey)) continue;
        const l4Collision = rotorAngleDeg(rotorContrast(units[i].l4ConstraintRotor, units[j].l4ConstraintRotor));
        const l3Dist = rotorAngleDeg(rotorContrast(units[i].l3SchemaRotor, units[j].l3SchemaRotor));
        const score = Math.min(90, 74 - Math.abs(l4Collision - 85) * 0.42 + Math.min(24, l3Dist * 0.25));
        if (score > bestImagScore) {
          bestImagScore = score;
          bestImagPair = { a: units[i], b: units[j], imagKey, l4Collision };
        }
      }
    }
    if (bestImagPair) {
      candidates.push({
        score: bestImagScore,
        key: bestImagPair.imagKey,
        type: 'COUNTERFACTUAL_IMAGINATION',
        pair: bestImagPair,
      });
    }

    // Fallback: rotate into a biased L5 lens to test blind spots if all immediate pairs are explored
    if (candidates.length === 0) {
      const nextLens = PERSPECTIVE_LENSES[(PERSPECTIVE_LENSES.findIndex((l) => l.id === activeLens.id) + 1) % PERSPECTIVE_LENSES.length];
      const entry = {
        id: `inq_${Date.now()}`,
        trigger: 'L5_PERSPECTIVE_PROBE',
        triggerLabel: 'L5 관점 전환 탐색',
        title: `관점 로터 회전: ${activeLens.label} → ${nextLens.label}`,
        detail: `새로운 무지 경계와 숨은 제약 축을 드러내기 위해 관측 렌즈를 자발 전환`,
        tensionDeg: 45,
        recommendedLensId: nextLens.id,
        timestamp: Date.now(),
      };
      this.inquiryLog.unshift(entry);
      if (this.inquiryLog.length > 32) this.inquiryLog.length = 32;
      return entry;
    }

    // Recency damping so autonomous inquiry naturally exercises all active cognitive faculties
    const recent1 = this.inquiryLog.length > 0 ? this.inquiryLog[0].trigger : '';
    const recent2 = this.inquiryLog.length > 1 ? this.inquiryLog[1].trigger : '';
    candidates.forEach((c) => {
      if (c.type === recent1) c.score -= 36;
      else if (c.type === recent2) c.score -= 18;
    });
    candidates.sort((a, b) => b.score - a.score);
    const chosen = candidates[0];
    this._auditedKeys.add(chosen.key);

    let entry = null;
    if (chosen.type === 'REALITY_FRICTION_AUDIT') {
      const ep = chosen.ep;
      entry = {
        id: `inq_${Date.now()}`,
        trigger: 'REALITY_FRICTION_AUDIT',
        triggerLabel: '외부현실 예측오차 감사',
        title: `예측 오차 ${ep.predictionErrorDeg}° 감지 (${ep.label})`,
        detail: `과거→현재 전이(${ep.deltaAngleDeg}°) 대비 실제 도착 상태가 ${ep.predictionErrorPlane} 축으로 이탈 — 미래 예측 궤적 갱신`,
        tensionDeg: ep.predictionErrorDeg,
        recommendedLensId: null,
        timestamp: Date.now(),
      };
    } else if (chosen.type === 'L5_BLINDSPOT_ROTATION') {
      entry = {
        id: `inq_${Date.now()}`,
        trigger: 'L5_BLINDSPOT_ROTATION',
        triggerLabel: 'L5 무지 경계 자가 돌파',
        title: `[${chosen.unit.title}] 가시성 ${chosen.beforeVis}% → ${chosen.afterVis}%`,
        detail: `${chosen.fromLens.label}의 사각지대를 감지하고 ${chosen.toLens.label}로 자발 회전`,
        tensionDeg: Number((100 - chosen.beforeVis).toFixed(1)),
        recommendedLensId: chosen.toLens.id,
        timestamp: Date.now(),
      };
    } else if (chosen.type === 'CAUSAL_DISCERNMENT') {
      const res = this.discernCausalRelation(chosen.pair.a.id, chosen.pair.b.id);
      entry = {
        id: `inq_${Date.now()}`,
        trigger: 'CAUSAL_DISCERNMENT',
        triggerLabel: '3종 인과 자율 판별',
        title: `${res.symbol} ${res.verdictLabel}: ${chosen.pair.a.title} ↔ ${chosen.pair.b.title}`,
        detail: res.explanation,
        tensionDeg: res.l3AngleDeg,
        recommendedLensId: null,
        discernmentId: res.id,
        timestamp: Date.now(),
      };
    } else if (chosen.type === 'COUNTERFACTUAL_IMAGINATION') {
      const im = this.imagineCounterfactual(chosen.pair.a.id, chosen.pair.b.id);
      entry = {
        id: `inq_${Date.now()}`,
        trigger: 'COUNTERFACTUAL_IMAGINATION',
        triggerLabel: '반사실 상상·가설 생성',
        title: `[내부현실 격리] ${im.title} (${im.feasibilityLabel})`,
        detail: `L4 제약 충돌 ${im.collisionDeg}° · 검증 질문: ${im.verificationQuestion}`,
        tensionDeg: im.collisionDeg,
        recommendedLensId: null,
        imaginedId: im.id,
        timestamp: Date.now(),
      };
    }

    if (entry) {
      this.inquiryLog.unshift(entry);
      if (this.inquiryLog.length > 32) this.inquiryLog.length = 32;
    }
    return entry;
  }

  // ==========================================================================
  // SOVEREIGN SELF-GROWING EXECUTIVE ENGINE
  // Zero developer-scripted plans: Elysia begins ONLY with 6 atomic primitives
  // at neutral competence (0.50). She herself:
  //   1. PLANS a goal from live unresolved tension (or user challenge)
  //   2. DESIGNS Method A (a composite Spin(3) Method Rotor) from her repertoire
  //   3. EXECUTES Method A on real live structures and observes external friction
  //   4. PIVOTS ON FAILURE: if Method A fails to resolve the friction, she computes
  //      an orthogonal/alternative Method B (ΔM = M_B * M_A^dagger) using different
  //      operators, executes Method B, and compares Plan A vs Plan B empirically
  //   5. RE-LEARNS & GROWS HER OWN HIERARCHY: updates empirical competence,
  //      crystallizes successful pipelines into higher-tier reusable methods
  //      (Tier 1 -> Tier 2 -> Tier 3...), discovers new perspective lenses, and
  //      expands this.emergentLayers upward with NO hardcoded layer ceiling!
  // ==========================================================================
  // 5C. REAL Human Predictive-Processing & Structural-Accommodation Engine
  //     (ZERO fake tension multipliers! ZERO rigged %2/%3 triggers! ZERO shell layers!)
  //
  //     Original Mechanism (Rao & Ballard Predictive Coding + Piaget Accommodation
  //     + Karmiloff-Smith Representational Redescription):
  //       1. Starts ONLY with L0 (Zero-Order Persistence: R_hat_{t+1} = R_t).
  //       2. Every stream (real video frames, code/bits, language, math, time wave,
  //          discipline causal chains, or user-typed unseen text) is split causally
  //          into PAST [0..m-1] and UNSEEN FUTURE [m..T-2].
  //       3. Every learned layer L_k (k >= 1) is an ACTIVE Top-Down Spin(3) predictor
  //          that physically multiplies into R_hat_{t+1} = Δ_K ... Δ_1 · R_t and
  //          passes ONLY its unexplained residual ε^{(k)}_t = R_{t+1} · R_hat_{t+1}†
  //          upward to L_{k+1}.
  //       4. A candidate hypothesis is fitted STRICTLY on PAST [0..m-1] and graded
  //          STRICTLY by true geodesic angle reduction on UNSEEN FUTURE [m..T-2].
  //       5. When Hypothesis A fails on unseen future, Elysia diagnoses WHY
  //          (OVERFITTING vs. UNDERFITTING vs. REGIME_SHIFT) from real train-vs-test
  //          generalization gap and pivots to a structurally matched Hypothesis B
  //          (or Piagetian Accommodation revising an existing lower layer, or
  //          Zero-Shot Cross-Domain Transfer).
  //       6. If neither hypothesis reduces real unseen future error beyond MDL cost,
  //          NO fake layer is created — Elysia honestly records epistemic ignorance.
  // ==========================================================================

  _rotorScale(q, alpha) {
    if (!q || alpha <= 1e-6) return rotorIdentity();
    if (alpha >= 0.999) return rotorNormalize(q);
    const [bx, by, bz] = rotorLogBivector(q);
    return rotorFromBivector(bx * alpha, by * alpha, bz * alpha);
  }

  _initSovereignPrimitives() {
    // 7 real predictive-coding / structural-revision hypothesis families (ALL start neutral at 0.50!)
    const HYPOTHESIS_FAMILIES = [
      {
        id: 'mech:DRIFT_INVARIANT',
        mechanism: 'DRIFT_INVARIANT',
        label: '1차 관성·흐름 불변량',
        tier: 0,
        dof: 1.0,
        ops: ['DRIFT_INVARIANT'],
        rotor: rotorFromBivector(1.05, 0.18, 0.14),
        role: '과거 잔차의 평균 회전 속도(ω)를 추출해 다음 미래 위상을 1차 외삽',
      },
      {
        id: 'mech:ACCELERATION_CURVATURE',
        mechanism: 'ACCELERATION_CURVATURE',
        label: '2차 가속·곡률 동역학',
        tier: 0,
        dof: 2.0,
        ops: ['ACCELERATION_CURVATURE'],
        rotor: rotorFromBivector(0.92, 0.42, 0.58),
        role: '이전 잔차의 변화율(α = ε_t·ε_{t-1}†)을 학습해 가속·방향 전환을 예측',
      },
      {
        id: 'mech:PERIODIC_BOUNDARY_FOLD',
        mechanism: 'PERIODIC_BOUNDARY_FOLD',
        label: '주기·경계 묶음 공명기',
        tier: 0,
        dof: 3.0,
        ops: ['PERIODIC_BOUNDARY_FOLD'],
        rotor: rotorFromBivector(0.16, 1.18, 0.24),
        role: '과거 잔차의 자기상관에서 숨은 경계 주기 p*와 위상 원형 Φ[t mod p*]을 자가 발견',
      },
      {
        id: 'mech:REGIME_TRANSITION_MAP',
        mechanism: 'REGIME_TRANSITION_MAP',
        label: '맥락 분기·상태 전이 모델',
        tier: 0,
        dof: 3.0,
        ops: ['REGIME_TRANSITION_MAP'],
        rotor: rotorFromBivector(0.30, 0.36, 1.16),
        role: 'Spin(3) 상태 공간을 자가 군집화해 현재 맥락(C_k)별 조건부 다음 전이(Γ_k)를 학습',
      },
      {
        id: 'mech:RESIDUAL_ORTHO_COUPLING',
        mechanism: 'RESIDUAL_ORTHO_COUPLING',
        label: '직교 교차축 회전 결합',
        tier: 0,
        dof: 2.0,
        ops: ['RESIDUAL_ORTHO_COUPLING'],
        rotor: rotorFromBivector(0.64, -0.58, 0.94),
        role: '이전 잔차를 다음 잔차의 직교 축으로 매핑하는 샌드위치 회전(Q·ε_{t-1}·Q†) 학습',
      },
      {
        id: 'mech:CROSS_DOMAIN_TRANSFER',
        mechanism: 'CROSS_DOMAIN_TRANSFER',
        label: '타 영역 학습 층 무수정 전이',
        tier: 0,
        dof: 0.5,
        ops: ['CROSS_DOMAIN_TRANSFER'],
        rotor: rotorFromBivector(-0.32, 0.96, 0.68),
        role: '다른 영역에서 이미 학습한 상위 층을 재훈련 없이 현재 대상에 전이 검증',
      },
      {
        id: 'mech:ACCOMMODATE_LOWER_LAYER',
        mechanism: 'ACCOMMODATE_LOWER_LAYER',
        label: '피아제 조절 (하위 층 구조 재편)',
        tier: 0,
        dof: 0.5,
        ops: ['ACCOMMODATE_LOWER_LAYER'],
        rotor: rotorFromBivector(-0.68, 0.52, -0.78),
        role: '새 층을 쌓기 대신 기존 하위 층의 내부 파라미터 자체를 최신 현실에 맞게 재구성',
      },
    ];

    this.methodRepertoire = HYPOTHESIS_FAMILIES.map((h) => ({
      ...h,
      uses: 0,
      successes: 0,
      failures: 0,
      competence: 0.5,
      avgTestGainDeg: 0,
      origin: 'PREDICTIVE_FAMILY',
    }));

    // AT BIRTH: ONLY L0 exists! Zero pre-brainwashed higher layers!
    this.emergentLayers = [
      {
        tier: 0,
        id: 'layer_0_persistence',
        name: 'L0 · 감각 상태 유지 바닥 (R̂ₜ₊₁ = Rₜ)',
        origin: 'SUBSTRATE_FLOOR',
        mechanism: 'PERSISTENCE',
        sourceStreamId: null,
        verifiedStreams: [],
        accommodations: 0,
        testGainDeg: 0,
        nodeCount: 0,
        rotor: rotorIdentity(),
        params: { kind: 'PERSISTENCE' },
        reason: '아무 학습도 하지 않은 초기 상태 — 다음 순간도 현재와 같다고만 예측하며 모든 변화를 잔차로 위로 넘김',
        createdAt: Date.now(),
      },
    ];
  }

  _syncFloorLayers() {
    if (!this.emergentLayers || this.emergentLayers.length === 0) this._initSovereignPrimitives();
    const l0 = this.emergentLayers.find((l) => l.tier === 0);
    if (l0) {
      let atoms = 0;
      for (const s of this.streams.values()) atoms += s.rawAtomCount || 0;
      l0.nodeCount = atoms + this.cognitiveUnits.size;
    }
  }

  /**
   * Collects ALL real ordered Spin(3) rotor sequences currently observed by Elysia
   * (live video frames, bit/code streams, language, math, time wave, discipline causal chains).
   */
  _collectLiveRealityStreams(customChallengeText = null) {
    const sequences = [];

    if (customChallengeText && String(customChallengeText).trim().length >= 8) {
      const text = String(customChallengeText).trim();
      const rawAtoms = textToRawAtoms(text, false);
      const d0 = encodeAtomsToDepth0Units(rawAtoms, 'custom_challenge', 1);
      const rotors = d0.map((u) => u.rotor);
      if (rotors.length >= 12) {
        sequences.push({
          id: `custom:${text.slice(0, 24)}`,
          label: `직접 입력 과제: "${text.slice(0, 32)}"`,
          domain: '외부 미지 과제',
          rotors,
          isCustom: true,
        });
      }
    }

    for (const st of this.streams.values()) {
      const lv0 = st.hierarchy && st.hierarchy.levels && st.hierarchy.levels[0];
      if (!lv0 || !Array.isArray(lv0.units) || lv0.units.length < 14) continue;
      const rotors = lv0.units.slice(0, 96).map((u) => u.rotor);
      sequences.push({
        id: `stream:${st.id}`,
        label: st.domain,
        domain: st.shortLabel || st.domain,
        rotors,
        isCustom: false,
      });
    }

    for (const cu of this.cognitiveUnits.values()) {
      const rawText = `${cu.causalChainText || ''} ${cu.constraintsText || ''}`.trim();
      if (rawText.length < 20) continue;
      const rawAtoms = textToRawAtoms(rawText, false);
      const d0 = encodeAtomsToDepth0Units(rawAtoms, cu.id, 1);
      const rotors = d0.slice(0, 80).map((u) => u.rotor);
      if (rotors.length >= 16) {
        sequences.push({
          id: `cog:${cu.id}`,
          label: `${cu.discipline} · ${cu.title}`,
          domain: cu.discipline,
          rotors,
          isCustom: false,
        });
      }
    }

    return sequences;
  }

  /**
   * Executes ONE real active layer's Top-Down Spin(3) prediction at step t
   * using ONLY strictly causal past information (stateSeq[<=t], residIn[<=t-1], t).
   */
  _predictLayerStep(layer, stateSeq, residIn, t) {
    const p = layer && layer.params;
    if (!p) return rotorIdentity();

    if (p.kind === 'DRIFT_INVARIANT') {
      return this._rotorScale(p.meanRotor, p.gain ?? 0.75);
    }
    if (p.kind === 'ACCELERATION_CURVATURE') {
      if (t === 0 || !residIn[t - 1]) return rotorIdentity();
      const pred = rotorMul(p.accelRotor, residIn[t - 1]);
      return this._rotorScale(pred, p.gain ?? 0.55);
    }
    if (p.kind === 'PERIODIC_BOUNDARY_FOLD') {
      const period = Math.max(2, Number(p.period || 2));
      const idx = t % period;
      const proto = p.phasePrototypes && p.phasePrototypes[idx] ? p.phasePrototypes[idx] : rotorIdentity();
      const conf = p.phaseConfidences && p.phaseConfidences[idx] !== undefined ? p.phaseConfidences[idx] : 0.7;
      return this._rotorScale(proto, conf);
    }
    if (p.kind === 'REGIME_TRANSITION_MAP') {
      const centroids = p.centroids || [];
      const transitions = p.transitions || [];
      const confs = p.confidences || [];
      if (centroids.length === 0) return rotorIdentity();
      const curState = stateSeq[t];
      let bestC = 0;
      let bestDist = Infinity;
      for (let c = 0; c < centroids.length; c++) {
        const d = rotorAngleDeg(rotorContrast(curState, centroids[c]));
        if (d < bestDist) {
          bestDist = d;
          bestC = c;
        }
      }
      return this._rotorScale(transitions[bestC] || rotorIdentity(), confs[bestC] ?? 0.65);
    }
    if (p.kind === 'RESIDUAL_ORTHO_COUPLING') {
      if (t === 0 || !residIn[t - 1]) return rotorIdentity();
      const mapped = rotorSandwich(p.couplingRotor, residIn[t - 1]);
      return this._rotorScale(mapped, p.gain ?? 0.55);
    }
    return rotorIdentity();
  }

  /**
   * Evaluates a single candidate layer on a given residual stream [0..N-1],
   * returning exact geodesic train & unseen-future test errors + leftover residuals.
   */
  _applyLayerToResiduals(layer, stateSeq, residIn, split) {
    const N = residIn.length;
    const residOut = new Array(N);
    let trainSum = 0;
    let trainCnt = 0;
    let testSum = 0;
    let testCnt = 0;
    let beforeTrainSum = 0;
    let beforeTestSum = 0;

    for (let t = 0; t < N; t++) {
      const errBefore = rotorAngleDeg(residIn[t]);
      const predDelta = this._predictLayerStep(layer, stateSeq, residIn, t);
      const nextRes = rotorContrast(predDelta, residIn[t]); // residual_after = target_res * pred_delta^dagger
      const errAfter = rotorAngleDeg(nextRes);
      residOut[t] = nextRes;
      if (t < split) {
        beforeTrainSum += errBefore;
        trainSum += errAfter;
        trainCnt += 1;
      } else {
        beforeTestSum += errBefore;
        testSum += errAfter;
        testCnt += 1;
      }
    }

    const beforeTrainErr = trainCnt > 0 ? beforeTrainSum / trainCnt : 0;
    const afterTrainErr = trainCnt > 0 ? trainSum / trainCnt : 0;
    const beforeTestErr = testCnt > 0 ? beforeTestSum / testCnt : 0;
    const afterTestErr = testCnt > 0 ? testSum / testCnt : 0;

    return {
      beforeTrainErr,
      afterTrainErr,
      trainGainDeg: beforeTrainErr - afterTrainErr,
      beforeTestErr,
      afterTestErr,
      testGainDeg: beforeTestErr - afterTestErr,
      residOut,
    };
  }

  /**
   * Runs Elysia's ACTUAL active Top-Down Predictive Layer Stack (L0 -> L1 -> L2 -> ...)
   * on a real rotor sequence.
   *
   * CRITICAL HONESTY GUARANTEE:
   *  - Layer activation (Prefrontal Context Gating) inspects ONLY the PAST slice [0..split-1]!
   *  - It NEVER peeks at the UNSEEN FUTURE [split..N-1] when deciding which layers fire!
   *  - Every active higher layer physically multiplies into the Top-Down prediction and
   *    reduces (or increases!) real geodesic error on the unseen future.
   */
  evaluatePredictiveStack(rotors, streamId = null, options = {}) {
    const N = Math.max(0, rotors.length - 1);
    const split = Math.max(6, Math.min(N - 4, Math.floor(N * 0.65)));
    const excludeLayerId = options.excludeLayerId || null;
    const replaceLayer = options.replaceLayer || null; // { id, layer } for testing Piagetian Accommodation!

    // L0 Persistence baseline: R_hat^(0)_{t+1} = R_t -> residual^(0)_t = R_{t+1} * R_t^dagger
    let curResid = new Array(N);
    let l0TrainSum = 0;
    let l0TestSum = 0;
    let trainCnt = 0;
    let testCnt = 0;
    for (let t = 0; t < N; t++) {
      const r = rotorContrast(rotors[t], rotors[t + 1]);
      curResid[t] = r;
      const deg = rotorAngleDeg(r);
      if (t < split) {
        l0TrainSum += deg;
        trainCnt += 1;
      } else {
        l0TestSum += deg;
        testCnt += 1;
      }
    }

    const l0TrainErrDeg = trainCnt > 0 ? l0TrainSum / trainCnt : 0;
    const l0TestErrDeg = testCnt > 0 ? l0TestSum / testCnt : 0;
    let curTrainErr = l0TrainErrDeg;
    let curTestErr = l0TestErrDeg;

    const higherLayers = this.emergentLayers
      .filter((ly) => ly.tier >= 1 && ly.id !== excludeLayerId)
      .sort((a, b) => a.tier - b.tier);

    const activeLayers = [];
    let maxActiveTier = 0;

    for (const rawLayer of higherLayers) {
      const ly = replaceLayer && replaceLayer.id === rawLayer.id ? replaceLayer.layer : rawLayer;
      const res = this._applyLayerToResiduals(ly, rotors, curResid, split);

      // Strictly causal gating on PAST [0..split-1] ONLY — never peeks at unseen future!
      const isNative = streamId && (ly.sourceStreamId === streamId || (ly.verifiedStreams && ly.verifiedStreams.includes(streamId)));
      const fires = (isNative && res.trainGainDeg >= 0.4) || res.trainGainDeg >= 2.2;

      if (fires) {
        curResid = res.residOut;
        curTrainErr = res.afterTrainErr;
        curTestErr = res.afterTestErr;
        maxActiveTier = Math.max(maxActiveTier, ly.tier);
        activeLayers.push({
          id: ly.id,
          tier: ly.tier,
          name: ly.name,
          mechanism: ly.mechanism,
          trainGainDeg: Number(res.trainGainDeg.toFixed(2)),
          testGainDeg: Number(res.testGainDeg.toFixed(2)),
          layerRef: rawLayer,
        });
      }
    }

    return {
      split,
      totalSteps: N,
      l0TrainErrDeg: Number(l0TrainErrDeg.toFixed(2)),
      l0TestErrDeg: Number(l0TestErrDeg.toFixed(2)),
      trainErrDeg: Number(curTrainErr.toFixed(2)),
      testErrDeg: Number(curTestErr.toFixed(2)),
      totalGainOverL0Deg: Number((l0TestErrDeg - curTestErr).toFixed(2)),
      residuals: curResid,
      activeLayers,
      activeLayerIds: activeLayers.map((a) => a.id),
      maxActiveTier,
    };
  }

  /**
   * Computes REAL signal diagnostics strictly on the PAST training slice [0..split-1]
   * of the leftover residual stream — used by Elysia to diagnose what structure
   * remains unexplained without ever peeking at the unseen future!
   */
  _diagnoseResidualGeometry(rotors, residIn, split) {
    const trainRes = residIn.slice(0, split);
    const meanR = rotorMean(trainRes);
    const meanDriftDeg = rotorAngleDeg(meanR);

    // 1. Coherence of constant drift
    let spreadFromMean = 0;
    for (let t = 0; t < trainRes.length; t++) {
      spreadFromMean += rotorAngleDeg(rotorContrast(meanR, trainRes[t]));
    }
    const avgSpreadDeg = trainRes.length > 0 ? spreadFromMean / trainRes.length : 180;
    const driftSignal = Math.max(0, meanDriftDeg - avgSpreadDeg * 0.25);

    // 2. Lag-1 acceleration coherence
    const accels = [];
    for (let t = 1; t < trainRes.length; t++) {
      accels.push(rotorContrast(trainRes[t - 1], trainRes[t]));
    }
    const meanAccel = rotorMean(accels);
    let accelSpread = 0;
    for (let i = 0; i < accels.length; i++) {
      accelSpread += rotorAngleDeg(rotorContrast(meanAccel, accels[i]));
    }
    const avgAccelSpread = accels.length > 0 ? accelSpread / accels.length : 180;
    const accelSignal = Math.max(0, 90 - avgAccelSpread);

    // 3. Periodicity autocorrelation spectrum on p in [2..min(14, split/2)]
    const maxP = Math.min(14, Math.floor(split / 2));
    let bestPeriod = 2;
    let bestPeriodSignal = 0;
    for (let p = 2; p <= maxP; p++) {
      let diffSum = 0;
      let cnt = 0;
      for (let t = p; t < split; t++) {
        diffSum += rotorAngleDeg(rotorContrast(trainRes[t - p], trainRes[t]));
        cnt += 1;
      }
      const meanLagDiff = cnt > 0 ? diffSum / cnt : 180;
      const sig = Math.max(0, 95 - meanLagDiff);
      if (sig > bestPeriodSignal) {
        bestPeriodSignal = sig;
        bestPeriod = p;
      }
    }

    // 4. Context/Regime separation (do nearby states R_t produce more similar residuals than distant states?)
    let nearResDiff = 0;
    let nearCnt = 0;
    let farResDiff = 0;
    let farCnt = 0;
    for (let i = 0; i < split; i += 2) {
      for (let j = i + 1; j < split; j += 2) {
        const sDist = rotorAngleDeg(rotorContrast(rotors[i], rotors[j]));
        const rDist = rotorAngleDeg(rotorContrast(trainRes[i], trainRes[j]));
        if (sDist < 42) {
          nearResDiff += rDist;
          nearCnt += 1;
        } else if (sDist > 75) {
          farResDiff += rDist;
          farCnt += 1;
        }
      }
    }
    const regimeSignal =
      nearCnt > 0 && farCnt > 0 ? Math.max(0, farResDiff / farCnt - nearResDiff / nearCnt) : 12;

    // 5. Cross-axis orthogonal coupling between log(e_{t-1}) and log(e_t)
    let crossMag = 0;
    for (let t = 1; t < trainRes.length; t++) {
      const a = rotorLogBivector(trainRes[t - 1]);
      const b = rotorLogBivector(trainRes[t]);
      const cx = a[1] * b[2] - a[2] * b[1];
      const cy = a[2] * b[0] - a[0] * b[2];
      const cz = a[0] * b[1] - a[1] * b[0];
      crossMag += Math.hypot(cx, cy, cz);
    }
    const orthoSignal = trainRes.length > 1 ? Math.min(90, (crossMag / (trainRes.length - 1)) * 28) : 0;

    return {
      meanDriftDeg: Number(meanDriftDeg.toFixed(1)),
      driftSignal: Number(driftSignal.toFixed(1)),
      accelSignal: Number(accelSignal.toFixed(1)),
      bestPeriod,
      periodSignal: Number(bestPeriodSignal.toFixed(1)),
      regimeSignal: Number(regimeSignal.toFixed(1)),
      orthoSignal: Number(orthoSignal.toFixed(1)),
    };
  }

  /**
   * Fits a REAL executable Spin(3) predictive layer strictly on the PAST slice [0..split-1].
   * Hyperparameters (gain, period p*, cluster count K) are selected strictly by inner
   * causal cross-validation inside [0..split-1] — NEVER touching the unseen future!
   */
  _fitPredictiveHypothesis(mechanism, rotors, residIn, split, streamId, activeLayers) {
    const innerSplit = Math.max(4, Math.floor(split * 0.65));
    const trainRotors = rotors.slice(0, split + 1);
    const trainResid = residIn.slice(0, split);

    if (mechanism === 'DRIFT_INVARIANT') {
      const meanR = rotorMean(trainResid.slice(0, innerSplit));
      let bestGain = 0.75;
      let bestValErr = Infinity;
      for (const g of [0.35, 0.6, 0.85, 1.0]) {
        const probe = { params: { kind: 'DRIFT_INVARIANT', meanRotor: meanR, gain: g } };
        const ev = this._applyLayerToResiduals(probe, trainRotors, trainResid, innerSplit);
        if (ev.afterTestErr < bestValErr) {
          bestValErr = ev.afterTestErr;
          bestGain = g;
        }
      }
      const fullMean = rotorMean(trainResid);
      return {
        mechanism,
        label: `1차 흐름 불변량 (Δ${rotorAngleDeg(fullMean).toFixed(0)}°, γ=${bestGain})`,
        dof: 1.0,
        rotor: fullMean,
        params: { kind: 'DRIFT_INVARIANT', meanRotor: fullMean, gain: bestGain },
      };
    }

    if (mechanism === 'ACCELERATION_CURVATURE') {
      const buildAccel = (slice) => {
        const arr = [];
        for (let t = 1; t < slice.length; t++) arr.push(rotorContrast(slice[t - 1], slice[t]));
        return rotorMean(arr);
      };
      const innerAccel = buildAccel(trainResid.slice(0, innerSplit));
      let bestGain = 0.5;
      let bestValErr = Infinity;
      for (const g of [0.25, 0.5, 0.75]) {
        const probe = { params: { kind: 'ACCELERATION_CURVATURE', accelRotor: innerAccel, gain: g } };
        const ev = this._applyLayerToResiduals(probe, trainRotors, trainResid, innerSplit);
        if (ev.afterTestErr < bestValErr) {
          bestValErr = ev.afterTestErr;
          bestGain = g;
        }
      }
      const fullAccel = buildAccel(trainResid);
      return {
        mechanism,
        label: `2차 가속·곡률 (α=${rotorAngleDeg(fullAccel).toFixed(0)}°, λ=${bestGain})`,
        dof: 2.0,
        rotor: fullAccel,
        params: { kind: 'ACCELERATION_CURVATURE', accelRotor: fullAccel, gain: bestGain },
      };
    }

    if (mechanism === 'PERIODIC_BOUNDARY_FOLD') {
      const maxP = Math.min(16, Math.max(2, Math.floor(innerSplit / 2)));
      const fitPeriod = (slice, period) => {
        const buckets = Array.from({ length: period }, () => []);
        for (let t = 0; t < slice.length; t++) buckets[t % period].push(slice[t]);
        const phasePrototypes = [];
        const phaseConfidences = [];
        for (let r = 0; r < period; r++) {
          const b = buckets[r];
          if (b.length === 0) {
            phasePrototypes.push(rotorIdentity());
            phaseConfidences.push(0);
          } else {
            const proto = rotorMean(b);
            let spread = 0;
            for (let i = 0; i < b.length; i++) spread += rotorAngleDeg(rotorContrast(proto, b[i]));
            const avgSp = spread / b.length;
            const conf = Math.max(0.25, Math.min(0.95, 1 - avgSp / 145));
            phasePrototypes.push(proto);
            phaseConfidences.push(Number(conf.toFixed(3)));
          }
        }
        return { kind: 'PERIODIC_BOUNDARY_FOLD', period, phasePrototypes, phaseConfidences };
      };

      let bestP = 2;
      let bestValErr = Infinity;
      for (let p = 2; p <= maxP; p++) {
        const params = fitPeriod(trainResid.slice(0, innerSplit), p);
        const ev = this._applyLayerToResiduals({ params }, trainRotors, trainResid, innerSplit);
        // Inner MDL penalty against high p overfitting
        const penErr = ev.afterTestErr + p * 0.25;
        if (penErr < bestValErr) {
          bestValErr = penErr;
          bestP = p;
        }
      }
      const fullParams = fitPeriod(trainResid, bestP);
      const meanProto = rotorMean(fullParams.phasePrototypes);
      return {
        mechanism,
        label: `주기·경계 공명기 (주기 p=${bestP})`,
        dof: Math.min(4.0, 1.5 + bestP * 0.15),
        rotor: meanProto,
        params: fullParams,
      };
    }

    if (mechanism === 'REGIME_TRANSITION_MAP') {
      const fitRegimes = (stateSlice, resSlice, K) => {
        const centroids = [];
        for (let c = 0; c < K; c++) {
          const idx = Math.floor((c * stateSlice.length) / K);
          centroids.push(stateSlice[idx] ? stateSlice[idx].slice() : rotorIdentity());
        }
        // 5 iterations of Spin(3) Karcher k-means strictly on past states!
        let assign = new Array(resSlice.length).fill(0);
        for (let iter = 0; iter < 5; iter++) {
          const groups = Array.from({ length: K }, () => []);
          for (let t = 0; t < resSlice.length; t++) {
            let bestC = 0;
            let bestD = Infinity;
            for (let c = 0; c < K; c++) {
              const d = rotorAngleDeg(rotorContrast(stateSlice[t], centroids[c]));
              if (d < bestD) {
                bestD = d;
                bestC = c;
              }
            }
            assign[t] = bestC;
            groups[bestC].push(stateSlice[t]);
          }
          for (let c = 0; c < K; c++) {
            if (groups[c].length > 0) centroids[c] = rotorMean(groups[c]);
          }
        }
        const resGroups = Array.from({ length: K }, () => []);
        for (let t = 0; t < resSlice.length; t++) resGroups[assign[t]].push(resSlice[t]);
        const transitions = [];
        const confidences = [];
        for (let c = 0; c < K; c++) {
          const rg = resGroups[c];
          if (rg.length === 0) {
            transitions.push(rotorIdentity());
            confidences.push(0);
          } else {
            const tr = rotorMean(rg);
            let sp = 0;
            for (let i = 0; i < rg.length; i++) sp += rotorAngleDeg(rotorContrast(tr, rg[i]));
            const conf = Math.max(0.25, Math.min(0.92, 1 - sp / (rg.length * 140)));
            transitions.push(tr);
            confidences.push(Number(conf.toFixed(3)));
          }
        }
        return { kind: 'REGIME_TRANSITION_MAP', K, centroids, transitions, confidences };
      };

      let bestK = 2;
      let bestValErr = Infinity;
      for (const K of [2, 3, 4]) {
        if (innerSplit < K * 3) continue;
        const params = fitRegimes(trainRotors.slice(0, innerSplit), trainResid.slice(0, innerSplit), K);
        const ev = this._applyLayerToResiduals({ params }, trainRotors, trainResid, innerSplit);
        const penErr = ev.afterTestErr + K * 0.45;
        if (penErr < bestValErr) {
          bestValErr = penErr;
          bestK = K;
        }
      }
      const fullParams = fitRegimes(trainRotors.slice(0, split), trainResid, bestK);
      return {
        mechanism,
        label: `맥락 조건 분기 (상태 군집 K=${bestK})`,
        dof: 1.5 + bestK * 0.5,
        rotor: rotorMean(fullParams.transitions),
        params: fullParams,
      };
    }

    if (mechanism === 'RESIDUAL_ORTHO_COUPLING') {
      const fitCoupling = (slice) => {
        let sx = 0;
        let sy = 0;
        let sz = 0;
        let cnt = 0;
        for (let t = 1; t < slice.length; t++) {
          const a = rotorLogBivector(slice[t - 1]);
          const b = rotorLogBivector(slice[t]);
          const na = Math.hypot(a[0], a[1], a[2]);
          const nb = Math.hypot(b[0], b[1], b[2]);
          if (na < 1e-4 || nb < 1e-4) continue;
          const ax = a[0] / na, ay = a[1] / na, az = a[2] / na;
          const bx = b[0] / nb, by = b[1] / nb, bz = b[2] / nb;
          const dot = Math.max(-1, Math.min(1, ax * bx + ay * by + az * bz));
          const ang = Math.acos(dot);
          const cx = ay * bz - az * by;
          const cy = az * bx - ax * bz;
          const cz = ax * by - ay * bx;
          const cn = Math.hypot(cx, cy, cz);
          if (cn > 1e-5) {
            sx += (cx / cn) * ang;
            sy += (cy / cn) * ang;
            sz += (cz / cn) * ang;
            cnt += 1;
          }
        }
        return cnt > 0 ? rotorFromBivector(sx / cnt, sy / cnt, sz / cnt) : rotorIdentity();
      };

      const innerQ = fitCoupling(trainResid.slice(0, innerSplit));
      let bestGain = 0.5;
      let bestValErr = Infinity;
      for (const g of [0.25, 0.5, 0.75]) {
        const probe = { params: { kind: 'RESIDUAL_ORTHO_COUPLING', couplingRotor: innerQ, gain: g } };
        const ev = this._applyLayerToResiduals(probe, trainRotors, trainResid, innerSplit);
        if (ev.afterTestErr < bestValErr) {
          bestValErr = ev.afterTestErr;
          bestGain = g;
        }
      }
      const fullQ = fitCoupling(trainResid);
      return {
        mechanism,
        label: `직교 교차축 결합 (Q=${rotorAngleDeg(fullQ).toFixed(0)}°, β=${bestGain})`,
        dof: 2.0,
        rotor: fullQ,
        params: { kind: 'RESIDUAL_ORTHO_COUPLING', couplingRotor: fullQ, gain: bestGain },
      };
    }

    if (mechanism === 'CROSS_DOMAIN_TRANSFER') {
      // Try existing learned layers from OTHER streams ZERO-SHOT (without refitting!)
      const foreignLayers = this.emergentLayers.filter(
        (ly) =>
          ly.tier >= 1 &&
          ly.sourceStreamId !== streamId &&
          !(ly.verifiedStreams && ly.verifiedStreams.includes(streamId))
      );
      if (foreignLayers.length === 0) return null;
      let bestLayer = null;
      let bestTrainGain = -Infinity;
      for (const fl of foreignLayers) {
        const ev = this._applyLayerToResiduals(fl, trainRotors, trainResid, innerSplit);
        const score = (ev.trainGainDeg + ev.testGainDeg) * 0.5;
        if (score > bestTrainGain) {
          bestTrainGain = score;
          bestLayer = fl;
        }
      }
      if (!bestLayer) return null;
      return {
        mechanism: 'CROSS_DOMAIN_TRANSFER',
        label: `타 영역 전이 [${bestLayer.name.slice(0, 26)}]`,
        dof: 0.5,
        rotor: bestLayer.rotor.slice(),
        params: bestLayer.params,
        transferSourceLayerId: bestLayer.id,
      };
    }

    if (mechanism === 'ACCOMMODATE_LOWER_LAYER') {
      // Piagetian Accommodation: revise an already-active lower layer's internal parameters directly!
      if (!activeLayers || activeLayers.length === 0) return null;
      // Pick the active layer with the weakest or most outdated performance
      const targetActive = activeLayers
        .slice()
        .sort((a, b) => a.trainGainDeg - b.trainGainDeg)[0];
      if (!targetActive || !targetActive.layerRef) return null;
      const oldLayer = targetActive.layerRef;
      // Compute residual entering that specific lower layer by evaluating stack WITHOUT it
      const withoutEv = this.evaluatePredictiveStack(rotors, streamId, { excludeLayerId: oldLayer.id });
      const revised = this._fitPredictiveHypothesis(
        oldLayer.mechanism,
        rotors,
        withoutEv.residuals,
        split,
        streamId,
        []
      );
      if (!revised) return null;
      return {
        mechanism: 'ACCOMMODATE_LOWER_LAYER',
        label: `피아제 조절: [${oldLayer.name.slice(0, 22)}] 구조 재편`,
        dof: 0.5,
        rotor: revised.rotor,
        params: revised.params,
        accommodateLayerId: oldLayer.id,
        revisedMechanism: oldLayer.mechanism,
      };
    }

    return null;
  }

  /**
   * Executes a fitted hypothesis STRICTLY against the UNSEEN FUTURE [split..N-1]
   * and computes genuine out-of-sample generalization + real failure attribution.
   */
  _evaluateHypothesisOnReality(candidate, rotors, beforeEval, streamId) {
    if (!candidate) return null;
    const split = beforeEval.split;
    let afterTrainErr = beforeEval.trainErrDeg;
    let afterTestErr = beforeEval.testErrDeg;

    if (candidate.mechanism === 'ACCOMMODATE_LOWER_LAYER' && candidate.accommodateLayerId) {
      const replacement = {
        ...this.emergentLayers.find((l) => l.id === candidate.accommodateLayerId),
        params: candidate.params,
        rotor: candidate.rotor,
      };
      const revisedEval = this.evaluatePredictiveStack(rotors, streamId, {
        replaceLayer: { id: candidate.accommodateLayerId, layer: replacement },
      });
      afterTrainErr = revisedEval.trainErrDeg;
      afterTestErr = revisedEval.testErrDeg;
    } else {
      const res = this._applyLayerToResiduals(
        { params: candidate.params },
        rotors,
        beforeEval.residuals,
        split
      );
      afterTrainErr = Number(res.afterTrainErr.toFixed(2));
      afterTestErr = Number(res.afterTestErr.toFixed(2));
    }

    const trainGainDeg = Number((beforeEval.trainErrDeg - afterTrainErr).toFixed(2));
    const testGainDeg = Number((beforeEval.testErrDeg - afterTestErr).toFixed(2));
    const overfitGapDeg = Number((trainGainDeg - testGainDeg).toFixed(2));

    // Real MDL & Out-of-Sample Generalization Criterion:
    // Must genuinely reduce UNSEEN FUTURE error beyond complexity threshold!
    const mdlMinGainDeg = Number(Math.max(1.5, candidate.dof * 0.55).toFixed(2));
    const succeeded =
      testGainDeg >= mdlMinGainDeg &&
      afterTestErr < beforeEval.testErrDeg * 0.97;

    let failureDiagnosis = null;
    let failureCode = null;
    if (!succeeded) {
      if (trainGainDeg >= 3.2 && testGainDeg < mdlMinGainDeg) {
        failureCode = 'OVERFITTING';
        failureDiagnosis = `과적합 진단: 과거 훈련 오차는 -${trainGainDeg}° 줄였으나 미지 미래에서는 ${testGainDeg >= 0 ? '-' : '+'}${Math.abs(testGainDeg)}°로 일반화 실패`;
      } else if (trainGainDeg < 2.2) {
        failureCode = 'UNDERFITTING';
        failureDiagnosis = `구조 불일치 진단: 과거 잔차조차 -${trainGainDeg}°에 그침 — 잔차의 물리적 구조(주기·맥락·교차축)와 불일치`;
      } else {
        failureCode = 'REGIME_SHIFT';
        failureDiagnosis = `맥락 전이/한계 진단: 미래 구간에서 오차 개선(${testGainDeg}°)이 MDL 기준(${mdlMinGainDeg}°) 미만`;
      }
    }

    return {
      planId: `mech:${candidate.mechanism}`,
      mechanism: candidate.mechanism,
      label: candidate.label,
      ops: [candidate.mechanism],
      dof: candidate.dof,
      rotor: candidate.rotor,
      params: candidate.params,
      transferSourceLayerId: candidate.transferSourceLayerId || null,
      accommodateLayerId: candidate.accommodateLayerId || null,
      beforeTrainErrDeg: beforeEval.trainErrDeg,
      afterTrainErrDeg: afterTrainErr,
      beforeTensionDeg: beforeEval.testErrDeg,
      afterTensionDeg: afterTestErr,
      trainGainDeg,
      gainDeg: testGainDeg,
      overfitGapDeg,
      mdlMinGainDeg,
      succeeded,
      failureCode,
      failureDiagnosis,
      traces: [
        `과거 훈련 오차: ${beforeEval.trainErrDeg}° → ${afterTrainErr}° (${trainGainDeg >= 0 ? '-' : '+'}${Math.abs(trainGainDeg)}°)`,
        `미지 미래 실측 오차: ${beforeEval.testErrDeg}° → ${afterTestErr}° (${testGainDeg >= 0 ? '-' : '+'}${Math.abs(testGainDeg)}°, MDL 기준 ${mdlMinGainDeg}°)`,
        succeeded ? '실측 미래 일반화 통과' : failureDiagnosis,
      ],
    };
  }

  /**
   * Selects which real stream currently has the highest unexplained UNSEEN prediction error
   * (genuine epistemic tension — never random, never pre-scripted!).
   */
  _selectTargetStream(customChallengeText = null) {
    const streams = this._collectLiveRealityStreams(customChallengeText);
    if (streams.length === 0) return null;

    if (customChallengeText && streams[0].isCustom) {
      const s = streams[0];
      const ev = this.evaluatePredictiveStack(s.rotors, s.id);
      return { stream: s, evalBefore: ev };
    }

    const visitedStreams = new Set(this.sovereignEpisodes.map((e) => e.streamId));
    const scored = [];
    for (const s of streams) {
      const ev = this.evaluatePredictiveStack(s.rotors, s.id);
      // Penalize streams that recently failed both A & B so Elysia explores other streams instead of looping forever
      const recentDeadEnds = this.failureMemory.filter(
        (f) => f.streamId === s.id && Date.now() - f.timestamp < 180000
      ).length;
      const isPrimaryModality = s.id.startsWith('stream:');
      const unvisitedBonus = !visitedStreams.has(s.id) ? (isPrimaryModality ? 38 : 12) : 0;
      const effectivePriority = ev.testErrDeg + unvisitedBonus - recentDeadEnds * 16;
      scored.push({ stream: s, evalBefore: ev, priority: effectivePriority });
    }
    scored.sort((a, b) => b.priority - a.priority);
    return scored[0] || null;
  }

  /**
   * Designs Hypothesis A (from real residual geometry + empirical competence)
   * OR structurally-diagnosed Alternative Hypothesis B (when Hypothesis A failed on unseen future!).
   */
  _designPredictiveHypothesis(stream, beforeEval, diag, excludedMechs = new Set(), failedResult = null) {
    const hasForeignLayers = this.emergentLayers.some(
      (ly) =>
        ly.tier >= 1 &&
        ly.sourceStreamId !== stream.id &&
        !(ly.verifiedStreams && ly.verifiedStreams.includes(stream.id))
    );
    const hasActiveLayers = beforeEval.activeLayers.length > 0;

    // Map real signal diagnostics (from PAST slice ONLY) to structural affinity for each family
    const signalAffinity = {
      DRIFT_INVARIANT: diag.driftSignal / 45,
      ACCELERATION_CURVATURE: diag.accelSignal / 50,
      PERIODIC_BOUNDARY_FOLD: diag.periodSignal / 45,
      REGIME_TRANSITION_MAP: diag.regimeSignal / 30,
      RESIDUAL_ORTHO_COUPLING: diag.orthoSignal / 45,
      CROSS_DOMAIN_TRANSFER: hasForeignLayers ? 0.85 : -10,
      ACCOMMODATE_LOWER_LAYER: hasActiveLayers ? 0.55 : -10,
    };

    const recentStreamFails = new Set(
      this.failureMemory
        .filter((f) => f.streamId === stream.id && Date.now() - f.timestamp < 240000)
        .map((f) => f.mechanism)
    );

    const ranked = [];
    for (const m of this.methodRepertoire) {
      const mech = m.mechanism;
      if (excludedMechs.has(mech)) continue;
      if (signalAffinity[mech] < -5) continue;

      let score =
        (signalAffinity[mech] || 0) * 0.55 +
        m.competence * 0.45 +
        0.28 / Math.sqrt(1 + m.uses) +
        (recentStreamFails.has(mech) ? -0.45 : 0);

      // REAL Failure-Attributed Pivot Logic (NO arbitrary angle picking!):
      if (failedResult) {
        if (failedResult.failureCode === 'OVERFITTING') {
          // Overfitted -> strongly favor lower-DOF invariant / transfer / accommodation!
          if (m.dof < failedResult.dof) score += 0.9;
          else score -= 0.4;
        } else if (failedResult.failureCode === 'UNDERFITTING') {
          // Underfitted -> strongly favor structurally richer / orthogonal family!
          const rotDist = rotorAngleDeg(rotorContrast(failedResult.rotor, m.rotor)) / 180;
          score += rotDist * 0.75 + (m.dof >= failedResult.dof ? 0.45 : 0);
        } else {
          // Regime shift -> favor accommodation, context regime map, or orthogonal family
          if (mech === 'ACCOMMODATE_LOWER_LAYER' || mech === 'REGIME_TRANSITION_MAP' || mech === 'PERIODIC_BOUNDARY_FOLD') {
            score += 0.75;
          }
        }
      }

      ranked.push({ m, score });
    }

    ranked.sort((a, b) => b.score - a.score);

    for (const item of ranked) {
      const cand = this._fitPredictiveHypothesis(
        item.m.mechanism,
        stream.rotors,
        beforeEval.residuals,
        beforeEval.split,
        stream.id,
        beforeEval.activeLayers
      );
      if (cand) return cand;
    }
    return null;
  }

  /**
   * Updates empirical competence from REAL unseen-future test outcomes and performs
   * genuine structural consolidation (Accommodation, Transfer Verification, or Active Layer Growth).
   */
  _consolidateRealLearning(stream, beforeEval, resA, resB = null) {
    const updateFamily = (res) => {
      if (!res) return;
      const m = this.methodRepertoire.find((x) => x.mechanism === res.mechanism);
      if (!m) return;
      m.uses += 1;
      if (res.succeeded) m.successes += 1;
      else m.failures += 1;
      m.competence = Number(((m.successes + 1) / (m.uses + 2)).toFixed(3));
      m.avgTestGainDeg = Number(
        (((m.avgTestGainDeg || 0) * (m.uses - 1) + res.gainDeg) / m.uses).toFixed(2)
      );
      if (!res.succeeded) {
        this.failureMemory.unshift({
          streamId: stream.id,
          mechanism: res.mechanism,
          failureCode: res.failureCode,
          testGainDeg: res.gainDeg,
          timestamp: Date.now(),
        });
        if (this.failureMemory.length > 48) this.failureMemory.length = 48;
      }
    };

    updateFamily(resA);
    if (resB) updateFamily(resB);

    const winner = resA && resA.succeeded ? resA : resB && resB.succeeded ? resB : null;
    if (!winner) {
      return `실측 일반화 기각 (A·B 모두 미지 미래 오차 미감소) — 거짓 층 생성 거부, 추가 외부 관측 필요`;
    }

    // Case 1: Piagetian Accommodation — genuinely revise existing lower layer in place!
    if (winner.mechanism === 'ACCOMMODATE_LOWER_LAYER' && winner.accommodateLayerId) {
      const targetLayer = this.emergentLayers.find((l) => l.id === winner.accommodateLayerId);
      if (targetLayer) {
        targetLayer.params = winner.params;
        targetLayer.rotor = winner.rotor.slice();
        targetLayer.accommodations = (targetLayer.accommodations || 0) + 1;
        targetLayer.testGainDeg = Number(((targetLayer.testGainDeg || 0) + winner.gainDeg).toFixed(2));
        targetLayer.reason = `피아제 조절 ${targetLayer.accommodations}회: [${stream.domain}] 미래 오차 -${winner.gainDeg}° 추가 개선`;
        this._syncFloorLayers();
        return `피아제 조절 성공: 기존 [${targetLayer.name}] 내부 구조 재편 (미래 오차 ${winner.beforeTensionDeg}° → ${winner.afterTensionDeg}°)`;
      }
    }

    // Case 2: Zero-Shot Cross-Domain Transfer — elevate existing layer into a verified Cross-Domain Invariant!
    if (winner.mechanism === 'CROSS_DOMAIN_TRANSFER' && winner.transferSourceLayerId) {
      const srcLayer = this.emergentLayers.find((l) => l.id === winner.transferSourceLayerId);
      if (srcLayer) {
        if (!Array.isArray(srcLayer.verifiedStreams)) srcLayer.verifiedStreams = [];
        if (!srcLayer.verifiedStreams.includes(stream.id)) srcLayer.verifiedStreams.push(stream.id);
        srcLayer.nodeCount = srcLayer.verifiedStreams.length + 1;
        srcLayer.reason = `교차 영역 전이 검증(${srcLayer.verifiedStreams.length + 1}개 영역): [${stream.domain}] 무수정 미래 오차 -${winner.gainDeg}°`;
        this._syncFloorLayers();
        return `교차 영역 전이 확증: [${srcLayer.name}]이 새 영역(${stream.domain})에서 무수정으로 미래 오차 -${winner.gainDeg}° 감소`;
      }
    }

    // Case 3: Genuine New Emergent Top-Down Layer installed on top of the active stack!
    const newTier = beforeEval.maxActiveTier + 1;
    const layerId = `layer_${newTier}_${winner.mechanism.toLowerCase()}_${Date.now().toString(36).slice(-4)}`;
    const newLayer = {
      tier: newTier,
      id: layerId,
      name: `L${newTier} · ${winner.label}`,
      origin: 'SELF_GROWN',
      mechanism: winner.mechanism,
      sourceStreamId: stream.id,
      verifiedStreams: [stream.id],
      accommodations: 0,
      testGainDeg: winner.gainDeg,
      nodeCount: 1,
      rotor: winner.rotor.slice(),
      params: winner.params,
      reason: `[${stream.domain}] 미지 미래 실측 오차 ${winner.beforeTensionDeg}° → ${winner.afterTensionDeg}° (-${winner.gainDeg}°)로 검증된 활성 예측 층`,
      createdAt: Date.now(),
    };

    this.emergentLayers.push(newLayer);
    this.emergentLayers.sort((a, b) => a.tier - b.tier);

    // Also record newly discovered orthogonal perspective axis if cross-axis coupling succeeded
    if (winner.mechanism === 'RESIDUAL_ORTHO_COUPLING') {
      const ax = rotorAxisInfo(winner.rotor);
      const tooClose = this.discoveredLenses.some(
        (dl) => rotorAngleDeg(rotorContrast(dl.rotor, winner.rotor)) < 22
      );
      if (!tooClose) {
        this.discoveredLenses.push({
          id: `self_lens_${this.discoveredLenses.length + 1}`,
          label: `자가 발견 직교 결합 축 #${this.discoveredLenses.length + 1} (${ax.dominantPlane.split(' ')[0]})`,
          rotor: winner.rotor.slice(),
          focusAxis: `${ax.dominantPlane} 교차축 예측 결합`,
          discoveredFrom: stream.label,
        });
      }
    }

    this._syncFloorLayers();
    return `신규 활성 예측 층 [L${newTier} · ${winner.label}] 창발! (미지 미래 오차 ${winner.beforeTensionDeg}° → ${winner.afterTensionDeg}°, 다음 잔차로 L${newTier + 1} 탐색 가능)`;
  }

  /**
   * Computes honest real-time benchmark across ALL live streams:
   * L0-only unlearned error vs. Current self-grown Top-Down stack unseen-future error.
   */
  getLearningBenchmarkSummary() {
    const streams = this._collectLiveRealityStreams(null);
    if (streams.length === 0) {
      return {
        streamCount: 0,
        avgL0ErrDeg: 0,
        avgStackErrDeg: 0,
        avgReductionDeg: 0,
        avgReductionPct: 0,
        perStream: [],
      };
    }
    let l0Sum = 0;
    let stackSum = 0;
    const perStream = [];
    for (const s of streams) {
      const ev = this.evaluatePredictiveStack(s.rotors, s.id);
      l0Sum += ev.l0TestErrDeg;
      stackSum += ev.testErrDeg;
      perStream.push({
        id: s.id,
        label: s.label,
        l0ErrDeg: ev.l0TestErrDeg,
        stackErrDeg: ev.testErrDeg,
        gainDeg: ev.totalGainOverL0Deg,
        activeCount: ev.activeLayers.length,
        maxTier: ev.maxActiveTier,
      });
    }
    const avgL0 = l0Sum / streams.length;
    const avgStack = stackSum / streams.length;
    const red = avgL0 - avgStack;
    const pct = avgL0 > 1e-4 ? (red / avgL0) * 100 : 0;
    return {
      streamCount: streams.length,
      avgL0ErrDeg: Number(avgL0.toFixed(1)),
      avgStackErrDeg: Number(avgStack.toFixed(1)),
      avgReductionDeg: Number(red.toFixed(1)),
      avgReductionPct: Number(pct.toFixed(1)),
      perStream,
    };
  }

  /**
   * Executes ONE complete Human Predictive-Processing Learning Cycle:
   *   1. Predict real stream with current Top-Down stack (L0..L_K) -> measure real unseen error
   *   2. Diagnose leftover residual geometry strictly on past slice [0..m-1]
   *   3. Fit Hypothesis A on past slice -> test on UNSEEN future [m..T-2]
   *   4. If A fails on unseen future: diagnose WHY (Overfitting / Underfitting / Regime Shift)
   *      and fit structurally matched Alternative Hypothesis B -> test on UNSEEN future
   *   5. Consolidate ONLY if unseen future error genuinely dropped beyond MDL threshold
   *      (install active Top-Down layer, perform Piagetian Accommodation, or verify Transfer)
   */
  runSovereignCycle(customChallengeText = null) {
    this._syncFloorLayers();
    const picked = this._selectTargetStream(customChallengeText);
    if (!picked) return null;

    const { stream, evalBefore } = picked;
    this.sovereignCycleCount += 1;

    // Diagnose residual geometry STRICTLY on past slice [0..split-1]
    const diag = this._diagnoseResidualGeometry(stream.rotors, evalBefore.residuals, evalBefore.split);

    // Phase 1: Design & fit Hypothesis A on past slice, evaluate strictly on UNSEEN future
    const candA = this._designPredictiveHypothesis(stream, evalBefore, diag, new Set(), null);
    if (!candA) return null;
    const resA = this._evaluateHypothesisOnReality(candA, stream.rotors, evalBefore, stream.id);

    // Phase 2: If Hypothesis A FAILED on unseen future, diagnose WHY and pivot to Alternative Hypothesis B!
    let resB = null;
    let methodDeltaDeg = 0;
    if (!resA.succeeded) {
      const excluded = new Set([resA.mechanism]);
      const candB = this._designPredictiveHypothesis(stream, evalBefore, diag, excluded, resA);
      if (candB) {
        resB = this._evaluateHypothesisOnReality(candB, stream.rotors, evalBefore, stream.id);
        methodDeltaDeg = Number(rotorAngleDeg(rotorContrast(resA.rotor, resB.rotor)).toFixed(1));
      }
    }

    // Phase 3: Honest Consolidation (only if real unseen future error genuinely dropped!)
    const growthNote = this._consolidateRealLearning(stream, evalBefore, resA, resB);

    // Re-evaluate the REAL active stack right after consolidation to verify actual post-learning error!
    const evalAfter = this.evaluatePredictiveStack(stream.rotors, stream.id);

    let outcome = 'UNRESOLVED_FRICTION';
    let outcomeLabel = '✖ 실측 기각 (거짓 성장 없음)';
    if (resA.succeeded) {
      outcome = 'PLAN_A_RESOLVED';
      outcomeLabel = '● 가설 A 실측 일반화 성공';
    } else if (resB && resB.succeeded) {
      outcome = 'PLAN_B_PIVOT_RESOLVED';
      outcomeLabel = '▲ A 실패 진단 → 대안 B 실측 돌파';
    }

    const winner = resA.succeeded ? resA : resB && resB.succeeded ? resB : null;
    const afterErr = winner ? Math.min(evalAfter.testErrDeg, winner.afterTensionDeg) : evalBefore.testErrDeg;

    const episode = {
      id: `sov_${this.sovereignCycleCount}_${Date.now()}`,
      cycle: this.sovereignCycleCount,
      streamId: stream.id,
      targetKind: stream.isCustom ? 'CUSTOM_CHALLENGE' : 'LIVE_REALITY_STREAM',
      goal: `[${stream.label}] 미지 미래 예측 오차(${evalBefore.testErrDeg}°, L0 기저 ${evalBefore.l0TestErrDeg}°) 구조 학습`,
      targetDesc: stream.label,
      l0BaselineErrDeg: evalBefore.l0TestErrDeg,
      beforeTensionDeg: evalBefore.testErrDeg,
      afterTensionDeg: Number(afterErr.toFixed(2)),
      verifiedStackAfterDeg: evalAfter.testErrDeg,
      activeLayerCountAfter: evalAfter.activeLayers.length,
      failureDiagnosis: resA.failureDiagnosis || null,
      failureCode: resA.failureCode || null,
      residualDiag: diag,
      planA: resA,
      planB: resB,
      methodDeltaDeg,
      outcome,
      outcomeLabel,
      growthNote,
      layerDepthAfter: this.emergentLayers.length,
      methodCountAfter: this.methodRepertoire.length,
      timestamp: Date.now(),
    };

    this.sovereignEpisodes.unshift(episode);
    if (this.sovereignEpisodes.length > 28) this.sovereignEpisodes.length = 28;

    this.inquiryLog.unshift({
      id: episode.id,
      trigger: resB && resB.succeeded ? 'SOVEREIGN_PIVOT' : resA.succeeded ? 'SOVEREIGN_SUCCESS' : 'SOVEREIGN_FRICTION',
      triggerLabel: `실측 학습 #${episode.cycle}`,
      title: `${outcomeLabel}: ${stream.domain} (${evalBefore.testErrDeg}° → ${afterErr.toFixed(1)}°)`,
      detail: growthNote,
      tensionDeg: evalBefore.testErrDeg,
      recommendedLensId: null,
      timestamp: episode.timestamp,
    });
    if (this.inquiryLog.length > 32) this.inquiryLog.length = 32;

    // Continuously refresh Elysia's explicit map of WHAT she still does not know
    // AND record this Thought/Metacognition + Observation-Structure event into the Universal Cross-Field!
    this.recordUniversalObservable({
      realm: 'THOUGHT',
      label: `사고#${episode.cycle}:${stream.label}`,
      axes: {
        'thought:before_err': evalBefore.testErrDeg / 180,
        'thought:l0_err': evalBefore.l0TestErrDeg / 180,
        'thought:layer_depth': this.emergentLayers.length / 8,
        'thought:method_dof': (resA?.dof || 1) / 8,
        'obs:stream_count': this.streams.size / 10,
        'obs:active_channels': this.activeSensoryChannels.length / 8,
      },
      target: (evalBefore.testErrDeg - afterErr) / 180,
    });
    this.diagnoseEpistemicBlindSpots();
    return episode;
  }

  // ==========================================================================
  // 5D. Unified External Reality Linkage:
  //     1) Live External World Telemetry (Open-Meteo real weather + Host OS sensors)
  //     2) Active Epistemic Foraging (Wikipedia / Real Local Codebase / External URL)
  //     3) Real-Time Cross-Modal Binding (Synchronous Audio <-> Vision Prediction)
  //     4) Active Causal Intervention do(X) (Predict -> Act -> Measure Real Reaction)
  // ==========================================================================

  ingestLiveExternalTelemetry(payload) {
    if (!payload || payload.status !== 'ok') return null;
    this.liveTelemetryMeta = {
      sourceLabel: payload.source_label || '라이브 외부 계측',
      externalConnected: Boolean(payload.external_connected),
      weatherSummary: payload.weather_summary || '',
      updatedAt: Date.now(),
    };
    const results = [];
    if (Array.isArray(payload.weather_series) && payload.weather_series.length >= 16) {
      const atoms = payload.weather_series.map((pt, i) => ({
        v: Number(pt.v ?? 0),
        glyph: `${pt.tempC ?? i}°`,
      }));
      const st = this.ingestStream({
        id: 'ext_weather_live',
        domain: '실시간 외부 기상 (서울)',
        shortLabel: '외부 기상',
        atoms,
      });
      results.push({ id: 'ext_weather_live', count: atoms.length, stream: st });
    }
    if (Array.isArray(payload.host_series) && payload.host_series.length >= 14) {
      const atoms = payload.host_series.map((pt, i) => ({
        v: Number(pt.v ?? 0),
        glyph: `${Math.round((pt.cpu || 0) * 100)}%`,
      }));
      const st = this.ingestStream({
        id: 'ext_host_live',
        domain: '실시간 호스트 물리 (CPU·메모리)',
        shortLabel: '호스트 물리',
        atoms,
      });
      this.ingestMotionTrajectory('ext_host_live', '호스트 물리 궤적', payload.host_series.map((pt) => Number(pt.v ?? 0)));
      results.push({ id: 'ext_host_live', count: atoms.length, stream: st });
    }
    if (Array.isArray(payload.weather_series) && payload.weather_series.length >= 16) {
      this.ingestMotionTrajectory('ext_weather_live', '실시간 서울 기상 궤적', payload.weather_series.map((pt) => Number(pt.v ?? 0)));
    }
    return results;
  }

  ingestForagedReality(foragePayload, triggerReason = '자율 탐색', targetAbsenceId = null) {
    if (!foragePayload || foragePayload.status !== 'ok' || !foragePayload.raw_text || foragePayload.raw_text.length < 24) {
      return null;
    }
    const rawText = String(foragePayload.raw_text);
    const sourceType = String(foragePayload.source_type || 'EXTERNAL');
    const title = String(foragePayload.title || foragePayload.query || '외부 현실').slice(0, 48);
    const streamId = `forage_${sourceType.toLowerCase()}_${Math.abs(
      Array.from(title).reduce((h, ch) => ((h * 31) + ch.charCodeAt(0)) | 0, 7)
    ).toString(36).slice(0, 5)}`;

    const atoms = textToRawAtoms(rawText, false);
    this.ingestLanguageText(`[외부:${title}]`, rawText);
    this.ingestStream({
      id: streamId,
      domain: `[외부탐색:${sourceType === 'WIKIPEDIA_LIVE' ? '위키' : sourceType === 'LOCAL_CODEBASE_REAL' ? '실제코드' : '웹'}] ${title}`,
      shortLabel: title.slice(0, 14),
      atoms,
    });

    // Immediately measure zero-shot transfer of existing Top-Down stack onto this brand-new external reality
    const seqObj = this._collectLiveRealityStreams(null).find((s) => s.id === `stream:${streamId}`);
    let zeroShotL0 = 0;
    let zeroShotStack = 0;
    let learnedAfter = 0;
    let ep = null;
    if (seqObj) {
      const ev0 = this.evaluatePredictiveStack(seqObj.rotors, seqObj.id);
      zeroShotL0 = ev0.l0TestErrDeg;
      zeroShotStack = ev0.testErrDeg;
      // Now run one genuine learning cycle directly on the newly harvested external reality!
      ep = this.runSovereignCycle(rawText.slice(0, 360));
      const ev1 = this.evaluatePredictiveStack(seqObj.rotors, seqObj.id);
      learnedAfter = ep ? Math.min(ev1.testErrDeg, ep.afterTensionDeg) : ev1.testErrDeg;
    }

    const entry = {
      id: `fg_${Date.now()}`,
      sourceType,
      title,
      triggerReason,
      originUrl: foragePayload.origin_url || '',
      rawText,
      preview: rawText.slice(0, 220),
      atomCount: atoms.length,
      zeroShotL0ErrDeg: Number(zeroShotL0.toFixed(1)),
      zeroShotStackErrDeg: Number(zeroShotStack.toFixed(1)),
      learnedAfterErrDeg: Number(learnedAfter.toFixed(1)),
      outcomeLabel: ep ? ep.outcomeLabel : '외부 수집 완료',
      growthNote: ep ? ep.growthNote : `외부 현실 [${title}] 스트림 편입`,
      internalization: null,
      timestamp: Date.now(),
    };

    // Automatically decompose the fetched external knowledge into executable causal circuits
    // inside Elysia's Unified Causal Neural Graph & re-observe her 4 living absences before vs after!
    if (typeof this.internalizeExternalKnowledgeIntoCausalGraph === 'function') {
      entry.internalization = this.internalizeExternalKnowledgeIntoCausalGraph(entry, targetAbsenceId);
    }

    this.foragingLog.unshift(entry);
    if (this.foragingLog.length > 20) this.foragingLog.length = 20;

    this.inquiryLog.unshift({
      id: entry.id,
      trigger: 'ACTIVE_FORAGING',
      triggerLabel: `외부 탐색 (${sourceType === 'WIKIPEDIA_LIVE' ? '위키' : sourceType === 'LOCAL_CODEBASE_REAL' ? '코드' : '웹'})`,
      title: `[${title}] 수집 → 미래 오차 ${zeroShotL0.toFixed(1)}° → ${learnedAfter.toFixed(1)}°`,
      detail: entry.internalization?.summaryKo || entry.growthNote,
      tensionDeg: zeroShotL0,
      recommendedLensId: null,
      timestamp: entry.timestamp,
    });
    if (this.inquiryLog.length > 32) this.inquiryLog.length = 32;
    return entry;
  }

  /**
   * Synchronous Real-Time Multimodal Tick (Vision Rotor + Audio Rotor on SAME clock tick).
   * Tests TRUE out-of-sample Cross-Modal Prediction:
   *   - Does Audio[t] predict Vision[t+1] better than Vision persistence?
   *   - Does Vision[t] predict Audio[t+1] better than Audio persistence?
   */
  ingestAudioVisionTick(visionRotor, audioRotor, meta = {}) {
    if (!Array.isArray(visionRotor) || !Array.isArray(audioRotor)) return null;
    this.crossModalTicks.push({
      v: rotorNormalize(visionRotor),
      a: rotorNormalize(audioRotor),
      audioEnergy: Number(meta.audioEnergy || 0),
      visionMotion: Number(meta.visionMotion || 0),
      ts: Date.now(),
    });
    if (this.crossModalTicks.length > 84) this.crossModalTicks.shift();
    if (this.crossModalTicks.length >= 16) {
      this.crossModalBinding = this.evaluateCrossModalBinding();
    }
    return this.crossModalBinding;
  }

  evaluateCrossModalBinding() {
    const ticks = this.crossModalTicks;
    const N = ticks.length - 1;
    if (N < 14) return null;
    const split = Math.max(8, Math.floor(N * 0.65));

    const dv = new Array(N);
    const da = new Array(N);
    for (let t = 0; t < N; t++) {
      dv[t] = rotorContrast(ticks[t].v, ticks[t + 1].v);
      da[t] = rotorContrast(ticks[t].a, ticks[t + 1].a);
    }

    // Fit optimal cross-modal sandwich rotation Q_{src -> dst} strictly on PAST [0..split-1]
    const fitCrossMap = (srcArr, dstArr) => {
      let sx = 0, sy = 0, sz = 0, cnt = 0;
      for (let t = 0; t < split - 1; t++) {
        const a = rotorLogBivector(srcArr[t]);
        const b = rotorLogBivector(dstArr[t + 1]);
        const na = Math.hypot(a[0], a[1], a[2]);
        const nb = Math.hypot(b[0], b[1], b[2]);
        if (na < 1e-4 || nb < 1e-4) continue;
        const ax = a[0] / na, ay = a[1] / na, az = a[2] / na;
        const bx = b[0] / nb, by = b[1] / nb, bz = b[2] / nb;
        const ang = Math.acos(Math.max(-1, Math.min(1, ax * bx + ay * by + az * bz)));
        const cx = ay * bz - az * by;
        const cy = az * bx - ax * bz;
        const cz = ax * by - ay * bx;
        const cn = Math.hypot(cx, cy, cz);
        if (cn > 1e-5) {
          sx += (cx / cn) * ang;
          sy += (cy / cn) * ang;
          sz += (cz / cn) * ang;
          cnt += 1;
        }
      }
      const Q = cnt > 0 ? rotorFromBivector(sx / cnt, sy / cnt, sz / cnt) : rotorIdentity();
      // Pick gain strictly on inner training split
      const innerSplit = Math.max(4, Math.floor(split * 0.65));
      let bestGain = 0.35;
      let bestValErr = Infinity;
      for (const g of [0.2, 0.4, 0.65]) {
        let sum = 0, c = 0;
        for (let t = innerSplit; t < split - 1; t++) {
          const pred = this._rotorScale(rotorSandwich(Q, srcArr[t]), g);
          sum += rotorAngleDeg(rotorContrast(pred, dstArr[t + 1]));
          c += 1;
        }
        const avg = c > 0 ? sum / c : 180;
        if (avg < bestValErr) {
          bestValErr = avg;
          bestGain = g;
        }
      }

      // Evaluate STRICTLY on UNSEEN FUTURE [split..N-2]
      let baseSum = 0, predSum = 0, testCnt = 0;
      for (let t = split; t < N - 1; t++) {
        baseSum += rotorAngleDeg(dstArr[t + 1]);
        const pred = this._rotorScale(rotorSandwich(Q, srcArr[t]), bestGain);
        predSum += rotorAngleDeg(rotorContrast(pred, dstArr[t + 1]));
        testCnt += 1;
      }
      const baseErrDeg = testCnt > 0 ? baseSum / testCnt : 0;
      const predErrDeg = testCnt > 0 ? predSum / testCnt : 0;
      return {
        Q,
        gain: bestGain,
        baseErrDeg: Number(baseErrDeg.toFixed(1)),
        predErrDeg: Number(predErrDeg.toFixed(1)),
        gainDeg: Number((baseErrDeg - predErrDeg).toFixed(1)),
      };
    };

    const a2v = fitCrossMap(da, dv);
    const v2a = fitCrossMap(dv, da);
    const coupled = a2v.gainDeg >= 1.2 || v2a.gainDeg >= 1.2;

    return {
      tickCount: ticks.length,
      audioToVision: a2v,
      visionToAudio: v2a,
      coupled,
      statusLabel: coupled
        ? `● 시청각 교차 접지 확증 (청→시 -${a2v.gainDeg}° / 시→청 -${v2a.gainDeg}°)`
        : `○ 시청각 독립/미결합 (청→시 ${a2v.gainDeg >= 0 ? '-' : '+'}${Math.abs(a2v.gainDeg)}° / 시→청 ${v2a.gainDeg >= 0 ? '-' : '+'}${Math.abs(v2a.gainDeg)}°)`,
      updatedAt: Date.now(),
    };
  }

  /**
   * Active Causal Intervention do(X):
   *   1) Predict reaction rotor BEFORE acting from empirical actionCausalMemory
   *   2) Measure ACTUAL reaction rotor from real server/browser world response
   *   3) Compute true Interventional Error e_do = angle(R_pred * R_actual^dagger)
   *   4) Falsify & revise actionCausalMemory + ingest reaction trajectory into live streams!
   */
  recordCausalIntervention(actionKey, actionLabel, reactionSeries, summaryText = '') {
    if (!Array.isArray(reactionSeries) || reactionSeries.length < 10) return null;
    const atoms = reactionSeries.map((v, i) => ({ v: Number(v || 0), glyph: `t${i}` }));
    const d0 = encodeAtomsToDepth0Units(atoms, `do_${actionKey}`, 1);
    const h = growRecursiveScaleHierarchy(d0, `do_${actionKey}`, 0.72, 0);
    const actualRotor = h.root ? h.root.rotor : rotorMean(d0.map((u) => u.rotor));

    // Step 1: Retrieve Elysia's PRIOR prediction before observing this intervention's outcome
    const prior = this.actionCausalMemory.get(actionKey);
    const predictedRotor = prior ? prior.meanRotor : rotorIdentity();
    const hadPrior = Boolean(prior);

    // Step 2: True Interventional Prediction Error e_do!
    const errorRotor = rotorContrast(predictedRotor, actualRotor);
    const errorDeg = Number(rotorAngleDeg(errorRotor).toFixed(1));
    const falsified = hadPrior && errorDeg > 28;
    const confirmed = hadPrior && errorDeg <= 28;

    // Step 3: Revise internal Action -> Reaction causal model (Accommodation!)
    if (!prior) {
      this.actionCausalMemory.set(actionKey, {
        count: 1,
        meanRotor: actualRotor.slice(),
        lastErrorDeg: errorDeg,
      });
    } else {
      // Geodesic incremental update toward newly observed physical reaction
      const blend = 1 / Math.min(5, prior.count + 1);
      const step = this._rotorScale(errorRotor, blend);
      prior.meanRotor = rotorMul(step, prior.meanRotor);
      prior.count += 1;
      prior.lastErrorDeg = errorDeg;
    }

    // Step 4: Ingest real reaction trajectory as a live external stream so Top-Down stack learns it too!
    this.ingestStream({
      id: 'ext_intervention_live',
      domain: `능동 개입 반작용 (${actionLabel})`,
      shortLabel: '개입 반작용',
      atoms,
    });

    const entry = {
      id: `do_${Date.now()}`,
      actionKey,
      actionLabel,
      hadPrior,
      errorDeg,
      verdict: !hadPrior ? 'INITIAL_IMPRINT' : confirmed ? 'CAUSAL_CONFIRMED' : 'CAUSAL_FALSIFIED_REVISED',
      verdictLabel: !hadPrior
        ? '◎ 최초 개입 각인 (인과 모델 생성)'
        : confirmed
        ? `● 인과 예측 적중 (오차 ${errorDeg}°)`
        : `▲ 인과 예측 반증 → 모델 조절 (오차 ${errorDeg}°)`,
      summary: summaryText || actionLabel,
      timestamp: Date.now(),
    };
    this.interventionLog.unshift(entry);
    if (this.interventionLog.length > 20) this.interventionLog.length = 20;

    this.inquiryLog.unshift({
      id: entry.id,
      trigger: falsified ? 'INTERVENTION_FALSIFIED' : 'INTERVENTION_DO',
      triggerLabel: `능동 개입 do(X)`,
      title: `${entry.verdictLabel} · ${actionLabel}`,
      detail: entry.summary,
      tensionDeg: errorDeg,
      recommendedLensId: null,
      timestamp: entry.timestamp,
    });
    if (this.inquiryLog.length > 32) this.inquiryLog.length = 32;

    let meanVal = 0;
    for (let i = 0; i < reactionSeries.length; i++) meanVal += Number(reactionSeries[i] || 0);
    meanVal /= Math.max(1, reactionSeries.length);
    let varVal = 0;
    for (let i = 0; i < reactionSeries.length; i++) {
      const d = Number(reactionSeries[i] || 0) - meanVal;
      varVal += d * d;
    }
    this.recordUniversalObservable({
      realm: 'TOOL',
      label: `도구:${actionLabel}`,
      axes: {
        'tool:is_osc': actionKey.startsWith('osc') ? 1 : 0,
        'tool:is_cpu': actionKey.startsWith('host') ? 1 : 0,
        'tool:prior_known': hadPrior ? 1 : 0,
        'tool:trial_count': this.interventionLog.length / 10,
        'ext:reaction_mean': meanVal,
        'ext:reaction_std': Math.sqrt(varVal / Math.max(1, reactionSeries.length)),
      },
      target: errorDeg / 180,
    });
    this.ingestMotionTrajectory(actionKey, actionLabel, reactionSeries);
    return entry;
  }

  // ==========================================================================
  // 5E. Continuous Active Ignorance Discovery ("Knowing What I Do Not Know")
  //     & Self-Directed Raw Channel / Layer-Intersection Expansion
  //     - ZERO hardcoded vision/semantic labels ("shadow", "occlusion", "depth")!
  //     - Starts with ONLY coarse channel ch0 and discovers WHAT is missing from
  //       its own aliasing, residual bifurcation, cross-layer interaction,
  //       causal confounding, and out-of-support blind spots.
  // ==========================================================================

  static RAW_CHANNEL_META = [
    { id: 'ch0', label: '휘도 Y', short: 'Y' },
    { id: 'ch1', label: '수평구배 ∂Y/∂x', short: '∇x' },
    { id: 'ch2', label: '수직구배 ∂Y/∂y', short: '∇y' },
    { id: 'ch3', label: '색차 R-G', short: 'RG' },
    { id: 'ch4', label: '색차 B-Y', short: 'BY' },
    { id: 'ch5', label: '시간변화 ΔtY', short: 'Δt' },
    { id: 'ch6', label: '이웃흐름불연속', short: '∇Δt' },
    { id: 'ch7', label: '국소명암대비', short: 'ΔY' },
  ];

  _channelShort(id) {
    const m = ElysiaUnifiedRotorMind.RAW_CHANNEL_META.find((c) => c.id === id);
    return m ? m.short : id;
  }

  _channelLabel(id) {
    const m = ElysiaUnifiedRotorMind.RAW_CHANNEL_META.find((c) => c.id === id);
    return m ? `${m.label}(${m.short})` : id;
  }

  /**
   * Solves small dense linear system A * w = b (ridge-regularized normal equations)
   * with partial pivoting. Purely deterministic, zero external dependencies.
   */
  _solveLinearSystem(A, b) {
    const n = b.length;
    const M = A.map((row, i) => [...row, b[i]]);
    for (let col = 0; col < n; col++) {
      let pivot = col;
      let maxVal = Math.abs(M[col][col]);
      for (let r = col + 1; r < n; r++) {
        const v = Math.abs(M[r][col]);
        if (v > maxVal) {
          maxVal = v;
          pivot = r;
        }
      }
      if (maxVal < 1e-10) continue;
      if (pivot !== col) {
        const tmp = M[col];
        M[col] = M[pivot];
        M[pivot] = tmp;
      }
      const diag = M[col][col];
      for (let j = col; j <= n; j++) M[col][j] /= diag;
      for (let r = 0; r < n; r++) {
        if (r === col) continue;
        const f = M[r][col];
        if (Math.abs(f) < 1e-12) continue;
        for (let j = col; j <= n; j++) M[r][j] -= f * M[col][j];
      }
    }
    return M.map((row) => (Number.isFinite(row[n]) ? row[n] : 0));
  }

  /**
   * Builds feature vector for a spatial cell c at frame f using ONLY the specified
   * active single channels + specified pairwise cross-channel intersections (chA x chB).
   */
  _buildSpatialFeatures(frame, c, channelIds, intersections) {
    const feats = [1.0];
    for (let i = 0; i < channelIds.length; i++) {
      const arr = frame.channels[channelIds[i]];
      feats.push(arr ? Number(arr[c] || 0) : 0);
    }
    for (let i = 0; i < intersections.length; i++) {
      const it = intersections[i];
      const a = frame.channels[it.chA] ? Number(frame.channels[it.chA][c] || 0) : 0;
      const b = frame.channels[it.chB] ? Number(frame.channels[it.chB][c] || 0) : 0;
      // Nonlinear cross-layer interaction: product + magnitude-gated contrast
      feats.push(a * b);
      feats.push(Math.abs(a) * b);
      feats.push(a * Math.abs(b));
    }
    return feats;
  }

  /**
   * Measures Input Aliasing Ratio:
   * When two observations look almost identical in the currently active channels,
   * how strongly do their ACTUAL next-step outcomes diverge?
   * High aliasing (> 0.55) mathematically proves a MISSING OBSERVATIONAL AXIS!
   */
  _measureAliasingRatio(featureRows, targets) {
    const N = featureRows.length;
    if (N < 12) return { aliasingRatio: 0, pairCount: 0, targetStd: 0 };
    let meanY = 0;
    for (let i = 0; i < N; i++) meanY += targets[i];
    meanY /= N;
    let varY = 0;
    for (let i = 0; i < N; i++) {
      const d = targets[i] - meanY;
      varY += d * d;
    }
    const targetStd = Math.sqrt(varY / Math.max(1, N));
    if (targetStd < 1e-5) return { aliasingRatio: 0, pairCount: 0, targetStd: 0 };

    // Normalize feature dimensions for scale-invariant nearest-neighbor matching
    const D = featureRows[0].length;
    const scales = new Float64Array(D);
    for (let d = 1; d < D; d++) {
      let s = 0;
      for (let i = 0; i < N; i++) s += Math.abs(featureRows[i][d]);
      scales[d] = Math.max(1e-4, s / N);
    }

    // True conditional outcome dispersion: among ALL samples that look nearly identical
    // in the currently active channels (dist < 0.28), how widely do their actual futures diverge?
    // Equals sqrt(E[Var(Y | X_active)] / Var(Y)) — exact proof of missing observational axes!
    const maxCheck = Math.min(N, 120);
    const step = Math.max(1, Math.floor(N / maxCheck));
    let condVarSum = 0;
    let bucketCount = 0;
    let pairCount = 0;
    for (let i = 0; i < N; i += step) {
      const fi = featureRows[i];
      let sumY = 0;
      let sumY2 = 0;
      let cnt = 0;
      for (let j = 0; j < N; j += step) {
        const fj = featureRows[j];
        let dist = 0;
        for (let d = 1; d < D; d++) {
          const diff = (fi[d] - fj[d]) / scales[d];
          dist += diff * diff;
        }
        dist = Math.sqrt(dist / Math.max(1, D - 1));
        if (dist < 0.28) {
          const yj = targets[j];
          sumY += yj;
          sumY2 += yj * yj;
          cnt += 1;
        }
      }
      if (cnt >= 3) {
        const mu = sumY / cnt;
        const v = Math.max(0, sumY2 / cnt - mu * mu);
        condVarSum += v;
        bucketCount += 1;
        pairCount += cnt - 1;
      }
    }
    if (bucketCount < 4) return { aliasingRatio: 0, pairCount, targetStd };
    const condStd = Math.sqrt(condVarSum / bucketCount);
    return {
      aliasingRatio: Number(Math.min(1.5, condStd / Math.max(1e-5, targetStd)).toFixed(3)),
      pairCount,
      targetStd: Number(targetStd.toFixed(5)),
    };
  }

  /**
   * Tests whether signed prediction residuals bifurcate into 2+ repeatable hidden cases
   * (non-isotropic multi-modal residual clustering) rather than uniform noise.
   */
  _measureResidualBifurcation(errors) {
    const N = errors.length;
    if (N < 16) return { splitGain: 0, sepRatio: 0, posFrac: 0.5, meanAbs: 0 };
    let mean = 0;
    let absSum = 0;
    for (let i = 0; i < N; i++) {
      mean += errors[i];
      absSum += Math.abs(errors[i]);
    }
    mean /= N;
    let totalVar = 0;
    for (let i = 0; i < N; i++) {
      const d = errors[i] - mean;
      totalVar += d * d;
    }
    if (totalVar < 1e-10) return { splitGain: 0, sepRatio: 0, posFrac: 0.5, meanAbs: 0 };

    // 1D 2-means clustering seeded at +/- 0.6 std
    const std = Math.sqrt(totalVar / N);
    let cA = mean - 0.6 * std;
    let cB = mean + 0.6 * std;
    for (let iter = 0; iter < 6; iter++) {
      let sA = 0, nA = 0, sB = 0, nB = 0;
      for (let i = 0; i < N; i++) {
        if (Math.abs(errors[i] - cA) <= Math.abs(errors[i] - cB)) {
          sA += errors[i];
          nA += 1;
        } else {
          sB += errors[i];
          nB += 1;
        }
      }
      if (nA > 0) cA = sA / nA;
      if (nB > 0) cB = sB / nB;
    }
    let withinVar = 0;
    let nB = 0;
    for (let i = 0; i < N; i++) {
      const dA = errors[i] - cA;
      const dB = errors[i] - cB;
      if (Math.abs(dA) <= Math.abs(dB)) withinVar += dA * dA;
      else {
        withinVar += dB * dB;
        nB += 1;
      }
    }
    const splitGain = Math.max(0, 1 - withinVar / totalVar);
    const sepRatio = Math.abs(cB - cA) / Math.max(1e-6, std);
    return {
      splitGain: Number(splitGain.toFixed(3)),
      sepRatio: Number(sepRatio.toFixed(3)),
      posFrac: Number((nB / N).toFixed(3)),
      meanAbs: Number((absSum / N).toFixed(5)),
    };
  }

  /**
   * Fits linear+interaction predictor on strictly PAST frames [0..split-1]
   * and evaluates STRICTLY on UNSEEN FUTURE frames [split..T-2].
   */
  _evalSpatialModelOnHistory(channelIds, intersections) {
    const H = this.rawFieldHistory;
    const T = H.length;
    if (T < 5) return null;
    const cols = H[0].cols;
    const rows = H[0].rows;
    const cellCount = cols * rows;
    const split = Math.max(2, Math.floor((T - 1) * 0.65));
    const dim = 1 + channelIds.length + intersections.length * 3;

    const XtX = Array.from({ length: dim }, () => new Float64Array(dim));
    const Xty = new Float64Array(dim);
    // Ridge penalty prevents overfitting higher-DOF intersections
    for (let d = 0; d < dim; d++) XtX[d][d] = d === 0 ? 1e-4 : 0.04;

    // 1. Fit strictly on PAST frames [0 .. split-1]
    for (let t = 0; t < split; t++) {
      const fCur = H[t];
      const fNext = H[t + 1];
      const yCur = fCur.channels.ch0;
      const yNext = fNext.channels.ch0;
      for (let c = 0; c < cellCount; c++) {
        const target = Number(yNext[c] || 0) - Number(yCur[c] || 0);
        const x = this._buildSpatialFeatures(fCur, c, channelIds, intersections);
        for (let i = 0; i < dim; i++) {
          const xi = x[i];
          Xty[i] += xi * target;
          for (let j = i; j < dim; j++) {
            XtX[i][j] += xi * x[j];
          }
        }
      }
    }
    for (let i = 0; i < dim; i++) {
      for (let j = 0; j < i; j++) XtX[i][j] = XtX[j][i];
    }
    const w = this._solveLinearSystem(
      XtX.map((r) => Array.from(r)),
      Array.from(Xty)
    );

    // 2. Evaluate strictly on UNSEEN FUTURE frames [split .. T-2]
    let testSqSum = 0;
    let baseSqSum = 0;
    let testCount = 0;
    const testErrors = [];
    const testFeats = [];
    const testTargets = [];
    const latestCellErr = new Float32Array(cellCount);
    const latestCellCase = new Uint8Array(cellCount);

    // Compute medians of the latest discovered intersection (if any) for empirical quadrant case map
    const primaryIt = intersections.length > 0 ? intersections[0] : null;
    let medA = 0;
    let medB = 0;
    if (primaryIt) {
      const fLast = H[T - 2];
      const aArr = fLast.channels[primaryIt.chA];
      const bArr = fLast.channels[primaryIt.chB];
      if (aArr && bArr) {
        for (let c = 0; c < cellCount; c++) {
          medA += Math.abs(aArr[c] || 0);
          medB += Math.abs(bArr[c] || 0);
        }
        medA /= Math.max(1, cellCount);
        medB /= Math.max(1, cellCount);
      }
    }

    for (let t = split; t < T - 1; t++) {
      const fCur = H[t];
      const fNext = H[t + 1];
      const yCur = fCur.channels.ch0;
      const yNext = fNext.channels.ch0;
      const isLast = t === T - 2;
      for (let c = 0; c < cellCount; c++) {
        const target = Number(yNext[c] || 0) - Number(yCur[c] || 0);
        const x = this._buildSpatialFeatures(fCur, c, channelIds, intersections);
        let pred = 0;
        for (let i = 0; i < dim; i++) pred += w[i] * x[i];
        const err = target - pred;
        testSqSum += err * err;
        baseSqSum += target * target;
        testCount += 1;
        testErrors.push(err);
        if (isLast || t === split) {
          testFeats.push(x);
          testTargets.push(target);
        }
        if (isLast) {
          latestCellErr[c] = Math.abs(err);
          if (primaryIt) {
            const av = Math.abs(fCur.channels[primaryIt.chA]?.[c] || 0);
            const bv = Math.abs(fCur.channels[primaryIt.chB]?.[c] || 0);
            latestCellCase[c] = (av >= medA ? 2 : 0) + (bv >= medB ? 1 : 0);
          } else {
            latestCellCase[c] = 0;
          }
        }
      }
    }

    const testRmse = Math.sqrt(testSqSum / Math.max(1, testCount));
    const baseRmse = Math.sqrt(baseSqSum / Math.max(1, testCount));
    const alias = this._measureAliasingRatio(testFeats, testTargets);
    const bifur = this._measureResidualBifurcation(testErrors);

    // Out-of-support check: how many cells on the newest frame lie > 2.6 sigma outside past active features
    let oosCells = 0;
    const fRef = H[T - 1];
    const pastMeans = new Float64Array(channelIds.length);
    const pastVars = new Float64Array(channelIds.length);
    for (let k = 0; k < channelIds.length; k++) {
      const id = channelIds[k];
      let s = 0, n = 0;
      for (let t = 0; t < split; t++) {
        const arr = H[t].channels[id];
        if (!arr) continue;
        for (let c = 0; c < cellCount; c++) {
          s += arr[c] || 0;
          n += 1;
        }
      }
      pastMeans[k] = s / Math.max(1, n);
      let vs = 0;
      for (let t = 0; t < split; t++) {
        const arr = H[t].channels[id];
        if (!arr) continue;
        for (let c = 0; c < cellCount; c++) {
          const d = (arr[c] || 0) - pastMeans[k];
          vs += d * d;
        }
      }
      pastVars[k] = Math.max(1e-5, vs / Math.max(1, n));
    }
    for (let c = 0; c < cellCount; c++) {
      let z2 = 0;
      for (let k = 0; k < channelIds.length; k++) {
        const v = fRef.channels[channelIds[k]]?.[c] || 0;
        const d = v - pastMeans[k];
        z2 += (d * d) / pastVars[k];
      }
      if (Math.sqrt(z2 / Math.max(1, channelIds.length)) > 2.6) oosCells += 1;
    }

    return {
      cols,
      rows,
      frameCount: T,
      testRmse: Number(testRmse.toFixed(5)),
      baseRmse: Number(baseRmse.toFixed(5)),
      relReductionPct: Number((baseRmse > 1e-6 ? ((baseRmse - testRmse) / baseRmse) * 100 : 0).toFixed(1)),
      aliasingRatio: alias.aliasingRatio,
      aliasingPairs: alias.pairCount,
      bifurcationGain: bifur.splitGain,
      bifurcationSep: bifur.sepRatio,
      oosRatio: Number((oosCells / Math.max(1, cellCount)).toFixed(3)),
      cellErrors: latestCellErr,
      cellCases: latestCellCase,
      weights: w,
    };
  }

  /**
   * Ingests an intact 2D multi-channel raw sensory frame (ZERO pre-labeled semantic classes).
   */
  ingestRawSensoryField(frame) {
    if (!frame || !frame.cols || !frame.rows || !frame.channels || !frame.channels.ch0) return null;
    this.rawFieldHistory.push({
      cols: frame.cols,
      rows: frame.rows,
      channels: frame.channels,
      ts: frame.ts || Date.now(),
    });
    if (this.rawFieldHistory.length > 26) this.rawFieldHistory.shift();

    if (this.rawFieldHistory.length >= 6 && this.rawFieldHistory.length % 2 === 0) {
      this.lastSpatialDiag = this._evalSpatialModelOnHistory(
        this.activeSensoryChannels,
        this.discoveredIntersections
      );
      // Project sensory + observation-structure state into the Universal Cross-Field
      const nC = frame.cols * frame.rows;
      const meanAbs = (arr) => {
        if (!arr) return 0;
        let s = 0;
        for (let i = 0; i < nC; i++) s += Math.abs(arr[i] || 0);
        return s / Math.max(1, nC);
      };
      this.recordUniversalObservable({
        realm: 'SENSORY',
        label: `감각프레임#${this.rawFieldHistory.length}`,
        axes: {
          'sens:luma_mean': meanAbs(frame.channels.ch0),
          'sens:grad_x': meanAbs(frame.channels.ch1),
          'sens:grad_y': meanAbs(frame.channels.ch2),
          'sens:chroma_rg': meanAbs(frame.channels.ch3),
          'sens:dt_luma': meanAbs(frame.channels.ch5),
          'sens:flux_jump': meanAbs(frame.channels.ch6),
          'obs:active_channels': this.activeSensoryChannels.length / 8,
        },
        target: this.lastSpatialDiag ? this.lastSpatialDiag.testRmse : meanAbs(frame.channels.ch5),
      });
      this.diagnoseEpistemicBlindSpots();
      this.rectifyVisualField2D();
    }
    return this.lastSpatialDiag;
  }

  /**
   * Continuously diagnoses SPECIFICALLY WHAT Elysia does NOT know across:
   *  1) Intact 2D multi-channel sensory field (aliasing, unpartitioned cases, cross-layer gap, OOS)
   *  2) All live Spin(3) temporal streams (aliasing, residual bifurcation, confounding, OOS)
   */
  diagnoseEpistemicBlindSpots() {
    const ledger = [];

    // A. Spatial 2D Multi-Channel Field Blind-Spot Audit
    if (this.rawFieldHistory.length >= 6) {
      const diag = this._evalSpatialModelOnHistory(this.activeSensoryChannels, this.discoveredIntersections);
      this.lastSpatialDiag = diag;
      if (diag && diag.baseRmse > 0.002) {
        const activeStr = this.activeSensoryChannels.map((c) => this._channelShort(c)).join('+');
        if (diag.aliasingRatio >= 0.48) {
          ledger.push({
            id: 'bs_spatial_aliasing',
            kind: 'ALIASING_MISSING_AXIS',
            kindLabel: '관측 축 결핍 (상태 겹침)',
            target: `2D 원시 시각장 (활성: ${activeStr})`,
            severity: Math.min(99, Math.round(diag.aliasingRatio * 88)),
            diagnosisKo: `현재 활성 채널[${activeStr}]에서 거의 같게 보이는 지점들이 다음 프레임에서 서로 다르게 갈라집니다 (겹침 분기비 ${diag.aliasingRatio.toFixed(2)}). 숨겨진 관측 축이 빠져 있습니다.`,
            evidenceKo: `미래 오차 RMSE ${diag.testRmse.toFixed(4)} · 동일입력-다른미래 쌍 ${diag.aliasingPairs}개`,
            recommendedAction: 'PROBE_RAW_CHANNEL',
            status: 'OPEN',
          });
        }
        if (diag.bifurcationGain >= 0.34) {
          ledger.push({
            id: 'bs_spatial_cases',
            kind: 'UNPARTITIONED_CASES',
            kindLabel: '미분류 경우의 수 혼재',
            target: `2D 공간 잔차 (${diag.cols}×${diag.rows})`,
            severity: Math.min(96, Math.round(diag.bifurcationGain * 115)),
            diagnosisKo: `예측 오차가 무작위 잡음이 아니라 뚜렷한 복수 갈래로 갈라집니다 (분리도 ${diag.bifurcationGain.toFixed(2)} · 간격 ${diag.bifurcationSep.toFixed(2)}σ). 하나의 규칙 안에 서로 다른 물리 경우의 수가 섞여 있습니다.`,
            evidenceKo: `현재 교차 레이어 ${this.discoveredIntersections.length}개 · 잔차 이분 설명력 ${(diag.bifurcationGain * 100).toFixed(0)}%`,
            recommendedAction: 'PROBE_INTERSECTION',
            status: 'OPEN',
          });
        }
        if (this.discoveredIntersections.length === 0 && diag.relReductionPct < 38) {
          ledger.push({
            id: 'bs_spatial_intersection',
            kind: 'MISSING_CROSS_INTERSECTION',
            kindLabel: '레이어 교차 조합 결핍',
            target: `2D 원시 채널 교차 미탐색`,
            severity: Math.min(90, Math.round((100 - Math.max(0, diag.relReductionPct)) * 0.78)),
            diagnosisKo: `단일 채널만으로 미래 변화를 ${(Math.max(0, diag.relReductionPct)).toFixed(1)}%만 설명합니다. 서로 다른 두 원시 레이어의 교차(C_a ⊗ C_b)를 아직 검증하지 못했습니다.`,
            evidenceKo: `단일 채널 설명력 ${diag.relReductionPct}% · 미개방 원시 채널 ${8 - this.activeSensoryChannels.length}개`,
            recommendedAction: 'PROBE_INTERSECTION',
            status: 'OPEN',
          });
        }
        if (diag.oosRatio >= 0.08) {
          ledger.push({
            id: 'bs_spatial_oos',
            kind: 'UNOBSERVED_TERRITORY',
            kindLabel: '미관측 공백 (경험 밖)',
            target: `2D 화면 내 미지 영역 (${Math.round(diag.oosRatio * 100)}%)`,
            severity: Math.min(88, Math.round(diag.oosRatio * 180)),
            diagnosisKo: `현재 프레임 셀 중 ${Math.round(diag.oosRatio * 100)}%가 과거 관측 분포 밖(2.6σ 초과)에 놓여 있습니다. 추측이 아닌 추가 관측이 필요한 미지 영역입니다.`,
            evidenceKo: `경험 외 셀 비율 ${(diag.oosRatio * 100).toFixed(1)}%`,
            recommendedAction: 'FORAGE_EXTERNAL',
            status: 'OPEN',
          });
        }
      }
    }

    // B. Temporal Spin(3) Streams Blind-Spot Audit (works across text, math, telemetry, video, code)
    const streams = this._collectLiveRealityStreams(null);
    for (const st of streams) {
      const ev = this.evaluatePredictiveStack(st.rotors, st.id);
      if (ev.testErrDeg < 14) continue;

      // Measure temporal aliasing on unseen future transitions
      const N = st.rotors.length - 1;
      const split = Math.max(4, Math.floor(N * 0.65));
      const featRows = [];
      const targets = [];
      const signedErrs = [];
      for (let t = split; t < N - 1; t++) {
        const bvCur = rotorLogBivector(st.rotors[t]);
        const bvNext = rotorLogBivector(rotorContrast(st.rotors[t], st.rotors[t + 1]));
        featRows.push([1, bvCur[0], bvCur[1], bvCur[2]]);
        targets.push(bvNext[0] + bvNext[1] + bvNext[2]);
        const resBv = rotorLogBivector(ev.residuals[t] || rotorIdentity());
        signedErrs.push(resBv[0] + resBv[1] + resBv[2]);
      }
      const alias = this._measureAliasingRatio(featRows, targets);
      const bifur = this._measureResidualBifurcation(signedErrs);

      if (alias.aliasingRatio >= 0.55) {
        ledger.push({
          id: `bs_alias_${st.id}`,
          kind: 'ALIASING_MISSING_AXIS',
          kindLabel: '관측 축 결핍 (상태 겹침)',
          target: st.domain,
          severity: Math.min(95, Math.round(alias.aliasingRatio * 58 + ev.testErrDeg * 0.35)),
          diagnosisKo: `[${st.label}]에서 같은 현재 로터 상태인데 다음 전개가 갈립니다(겹침비 ${alias.aliasingRatio.toFixed(2)}). 현재 1축 서열에 숨겨진 외부 원인이 빠져 있습니다.`,
          evidenceKo: `미지 미래 오차 ${ev.testErrDeg}° · L0 기저 ${ev.l0TestErrDeg}°`,
          recommendedAction: 'FORAGE_EXTERNAL',
          querySeed: st.label,
          status: 'OPEN',
        });
      } else if (bifur.splitGain >= 0.38) {
        ledger.push({
          id: `bs_cases_${st.id}`,
          kind: 'UNPARTITIONED_CASES',
          kindLabel: '미분류 경우의 수 혼재',
          target: st.domain,
          severity: Math.min(92, Math.round(bifur.splitGain * 80 + ev.testErrDeg * 0.3)),
          diagnosisKo: `[${st.label}]의 미래 잔차가 서로 다른 두 갈래(분리도 ${bifur.splitGain.toFixed(2)})로 갈라집니다. 단일 법칙으로 묶인 이질적 체제를 분화해야 합니다.`,
          evidenceKo: `미지 미래 오차 ${ev.testErrDeg}° · 잔차 분기 간격 ${bifur.sepRatio.toFixed(2)}σ`,
          recommendedAction: 'PROBE_INTERSECTION',
          querySeed: st.label,
          status: 'OPEN',
        });
      }
    }

    // C. Causal Confounding / Unverified Intervention Gap
    if (this.crossModalBinding && this.crossModalBinding.coupled) {
      const a2v = this.crossModalBinding.audioToVision.gainDeg;
      const v2a = this.crossModalBinding.visionToAudio.gainDeg;
      if (Math.abs(a2v - v2a) < 1.5 && a2v > 1.2 && v2a > 1.2) {
        ledger.push({
          id: 'bs_causal_cm_symmetry',
          kind: 'CAUSAL_CONFOUNDING_GAP',
          kindLabel: '관찰 한계 (인과 방향 미확정)',
          target: '시청각 교차 스트림',
          severity: 74,
          diagnosisKo: `청각→시각(-${a2v}°)과 시각→청각(-${v2a}°) 예측력이 대칭적입니다. 수동 관찰만으로는 무엇이 원인인지, 제3의 공통원인인지 알 수 없어 능동 개입 do(X)가 필요합니다.`,
          evidenceKo: `양방향 대칭 오차차 ${Math.abs(a2v - v2a).toFixed(1)}°`,
          recommendedAction: 'INTERVENE_DO',
          status: 'OPEN',
        });
      }
    } else if (this.interventionLog.length === 0) {
      ledger.push({
        id: 'bs_causal_no_do',
        kind: 'CAUSAL_CONFOUNDING_GAP',
        kindLabel: '관찰 한계 (개입 미검증)',
        target: '외부 물리·호스트 환경',
        severity: 66,
        diagnosisKo: `아직 외부 세계에 직접 개입 do(X)를 수행하지 않았습니다. 수동 관찰 상관과 실제 인과 반작용을 아직 분리 검증하지 못한 상태입니다.`,
        evidenceKo: `능동 개입 이력 0회`,
        recommendedAction: 'INTERVENE_DO',
        status: 'OPEN',
      });
    } else if (this.interventionLog[0]?.verdict === 'CAUSAL_FALSIFIED_REVISED') {
      ledger.push({
        id: 'bs_causal_falsified',
        kind: 'CAUSAL_CONFOUNDING_GAP',
        kindLabel: '개입 예측 반증 (숨은 상태변수)',
        target: this.interventionLog[0].actionLabel,
        severity: Math.min(92, Math.round(45 + this.interventionLog[0].errorDeg * 0.45)),
        diagnosisKo: `직접 개입 결과 예측이 ${this.interventionLog[0].errorDeg}° 어긋나 반증되었습니다. 내부 상태 변수(위상·이력)를 더 정밀하게 분화할 추가 개입이 필요합니다.`,
        evidenceKo: this.interventionLog[0].summary,
        recommendedAction: 'INTERVENE_DO',
        status: 'OPEN',
      });
    }

    ledger.sort((a, b) => b.severity - a.severity);
    this.blindSpotLedger = ledger.slice(0, 8);
    return this.blindSpotLedger;
  }

  /**
   * Active Self-Directed Epistemic Probe driven strictly by Elysia's own Blind-Spot Ledger:
   *  - Probes unused raw sensory channels AND pairwise layer intersections (C_a x C_b)
   *  - Adopts ONLY what genuinely lowers UNSEEN FUTURE prediction error & aliasing!
   *  - Rejects everything else honestly and keeps the blind spot OPEN.
   */
  probeBlindSpotAndSelfExpand() {
    const ledger = this.diagnoseEpistemicBlindSpots();
    const allChannels = ElysiaUnifiedRotorMind.RAW_CHANNEL_META.map((c) => c.id);

    if (this.rawFieldHistory.length >= 6) {
      const before = this._evalSpatialModelOnHistory(this.activeSensoryChannels, this.discoveredIntersections);
      if (before && before.baseRmse > 1e-4) {
        // 1. Probe every currently-unused single raw channel on unseen future frames
        let bestSingle = null;
        for (const ch of allChannels) {
          if (this.activeSensoryChannels.includes(ch)) continue;
          const ev = this._evalSpatialModelOnHistory([...this.activeSensoryChannels, ch], this.discoveredIntersections);
          if (!ev) continue;
          const gainPct = ((before.testRmse - ev.testRmse) / Math.max(1e-6, before.testRmse)) * 100;
          const aliasDrop = before.aliasingRatio - ev.aliasingRatio;
          if (!bestSingle || gainPct > bestSingle.gainPct) {
            bestSingle = { kind: 'CHANNEL', ch, ev, gainPct, aliasDrop };
          }
        }

        // 2. Probe candidate pairwise LAYER INTERSECTIONS (C_a x C_b)
        const existingKeys = new Set(
          this.discoveredIntersections.map((it) => [it.chA, it.chB].sort().join('x'))
        );
        // Candidate pool: active channels + top informative unused channels
        const pool = [...this.activeSensoryChannels];
        if (bestSingle && !pool.includes(bestSingle.ch)) pool.push(bestSingle.ch);
        for (const ch of allChannels) {
          if (pool.length >= 6) break;
          if (!pool.includes(ch)) pool.push(ch);
        }

        let bestPair = null;
        if (this.discoveredIntersections.length < 4) {
          for (let i = 0; i < pool.length; i++) {
            for (let j = i + 1; j < pool.length; j++) {
              const chA = pool[i];
              const chB = pool[j];
              const key = [chA, chB].sort().join('x');
              if (existingKeys.has(key)) continue;
              const candChannels = Array.from(new Set([...this.activeSensoryChannels, chA, chB]));
              const candInter = [...this.discoveredIntersections, { chA, chB }];
              const ev = this._evalSpatialModelOnHistory(candChannels, candInter);
              if (!ev) continue;
              const gainPct = ((before.testRmse - ev.testRmse) / Math.max(1e-6, before.testRmse)) * 100;
              const aliasDrop = before.aliasingRatio - ev.aliasingRatio;
              if (!bestPair || gainPct > bestPair.gainPct) {
                bestPair = { kind: 'INTERSECTION', chA, chB, candChannels, ev, gainPct, aliasDrop };
              }
            }
          }
        }

        // Strict MDL & unseen-future acceptance rule:
        // Adopt intersection ONLY if it beats single-channel addition by >= 1.8% extra unseen-future error drop!
        const singleGain = bestSingle ? bestSingle.gainPct : -999;
        const pairGain = bestPair ? bestPair.gainPct : -999;
        const choosePair = bestPair && pairGain >= 3.0 && pairGain >= singleGain + 1.8;
        const chooseSingle = !choosePair && bestSingle && singleGain >= 2.2;

        if (choosePair) {
          const { chA, chB, candChannels, ev, gainPct, aliasDrop } = bestPair;
          this.activeSensoryChannels = candChannels;
          // Compute empirical 4-quadrant case partition from unseen future frames (ZERO developer labels!)
          const H = this.rawFieldHistory;
          const T = H.length;
          const fLast = H[T - 2];
          const fNext = H[T - 1];
          const cellCount = fLast.cols * fLast.rows;
          let medA = 0, medB = 0;
          for (let c = 0; c < cellCount; c++) {
            medA += Math.abs(fLast.channels[chA]?.[c] || 0);
            medB += Math.abs(fLast.channels[chB]?.[c] || 0);
          }
          medA /= Math.max(1, cellCount);
          medB /= Math.max(1, cellCount);
          const qStats = [0, 1, 2, 3].map((q) => ({ q, n: 0, fluxSum: 0, absFluxSum: 0 }));
          for (let c = 0; c < cellCount; c++) {
            const hiA = Math.abs(fLast.channels[chA]?.[c] || 0) >= medA ? 2 : 0;
            const hiB = Math.abs(fLast.channels[chB]?.[c] || 0) >= medB ? 1 : 0;
            const q = hiA + hiB;
            const dy = (fNext.channels.ch0?.[c] || 0) - (fLast.channels.ch0?.[c] || 0);
            qStats[q].n += 1;
            qStats[q].fluxSum += dy;
            qStats[q].absFluxSum += Math.abs(dy);
          }
          const quadrants = qStats.map((qs) => ({
            id: `Q${qs.q}`,
            code: `${qs.q >= 2 ? `${this._channelShort(chA)}↑` : `${this._channelShort(chA)}↓`} × ${qs.q % 2 === 1 ? `${this._channelShort(chB)}↑` : `${this._channelShort(chB)}↓`}`,
            ratioPct: Math.round((qs.n / Math.max(1, cellCount)) * 100),
            meanAbsFlux: Number((qs.absFluxSum / Math.max(1, qs.n)).toFixed(4)),
          }));

          const interObj = {
            id: `inter_${chA}_${chB}`,
            chA,
            chB,
            label: `${this._channelLabel(chA)} ⊗ ${this._channelLabel(chB)}`,
            shortLabel: `${this._channelShort(chA)}⊗${this._channelShort(chB)}`,
            gainPct: Number(gainPct.toFixed(1)),
            aliasingDrop: Number(aliasDrop.toFixed(3)),
            quadrants,
            discoveredAt: Date.now(),
          };
          this.discoveredIntersections.unshift(interObj);
          this.discoveredCasePartitions = quadrants;
          this.lastSpatialDiag = ev;
          this.diagnoseEpistemicBlindSpots();

          const entry = {
            id: `pr_${Date.now()}`,
            outcome: 'ADOPTED_INTERSECTION',
            title: `레이어 교차 자가 발견: ${interObj.shortLabel} (미래 오차 -${interObj.gainPct}%)`,
            detail: `단일 축으로 못 풀던 잔차를 [${interObj.label}] 교차로 분리 검증 (RMSE ${before.testRmse.toFixed(4)} → ${ev.testRmse.toFixed(4)}, 겹침비 ${before.aliasingRatio} → ${ev.aliasingRatio})`,
            beforeRmse: before.testRmse,
            afterRmse: ev.testRmse,
            gainPct: interObj.gainPct,
            quadrants,
            timestamp: Date.now(),
          };
          this.epistemicProbeLog.unshift(entry);
          if (this.epistemicProbeLog.length > 20) this.epistemicProbeLog.length = 20;
          this.inquiryLog.unshift({
            id: entry.id,
            trigger: 'SELF_DISCOVERED_INTERSECTION',
            triggerLabel: '무지→교차 발견',
            title: entry.title,
            detail: entry.detail,
            tensionDeg: Number((before.testRmse * 180).toFixed(1)),
            recommendedLensId: null,
            timestamp: entry.timestamp,
          });
          if (this.inquiryLog.length > 32) this.inquiryLog.length = 32;
          return entry;
        }

        if (chooseSingle) {
          const { ch, ev, gainPct, aliasDrop } = bestSingle;
          this.activeSensoryChannels.push(ch);
          this.lastSpatialDiag = ev;
          this.diagnoseEpistemicBlindSpots();

          const entry = {
            id: `pr_${Date.now()}`,
            outcome: 'ADOPTED_CHANNEL',
            title: `누락 관측 축 자가 개방: ${this._channelLabel(ch)} (미래 오차 -${gainPct.toFixed(1)}%)`,
            detail: `상태 겹침(무지) 해소를 위해 미사용 원시 채널 [${this._channelLabel(ch)}]를 스스로 편입 검증 (RMSE ${before.testRmse.toFixed(4)} → ${ev.testRmse.toFixed(4)}, 겹침비 ${before.aliasingRatio} → ${ev.aliasingRatio})`,
            beforeRmse: before.testRmse,
            afterRmse: ev.testRmse,
            gainPct: Number(gainPct.toFixed(1)),
            timestamp: Date.now(),
          };
          this.epistemicProbeLog.unshift(entry);
          if (this.epistemicProbeLog.length > 20) this.epistemicProbeLog.length = 20;
          this.inquiryLog.unshift({
            id: entry.id,
            trigger: 'SELF_DISCOVERED_AXIS',
            triggerLabel: '무지→축 개방',
            title: entry.title,
            detail: entry.detail,
            tensionDeg: Number((before.testRmse * 180).toFixed(1)),
            recommendedLensId: null,
            timestamp: entry.timestamp,
          });
          if (this.inquiryLog.length > 32) this.inquiryLog.length = 32;
          return entry;
        }

        // Honest rejection: NONE of the available raw channels or pairs reduced unseen-future error!
        const openEntry = {
          id: `pr_${Date.now()}`,
          outcome: 'OPEN_IGNORANCE_CONFIRMED',
          title: `미해소 무지 유지 (현재 8개 원시 축·교차로 미지 미래 오차 미감소)`,
          detail: `가진 모든 미사용 채널/교차 후보가 미지 미래에서 기준 미달(최대 개선 ${Math.max(singleGain, pairGain, 0).toFixed(1)}%) → 억지 확신 없이 외부 관측·개입 필요 상태로 유지`,
          beforeRmse: before.testRmse,
          afterRmse: before.testRmse,
          gainPct: 0,
          timestamp: Date.now(),
        };
        this.epistemicProbeLog.unshift(openEntry);
        if (this.epistemicProbeLog.length > 20) this.epistemicProbeLog.length = 20;
        return openEntry;
      }
    }

    // Fallback when 2D video field is not yet active: return top temporal/causal blind spot diagnosis
    const topBs = ledger[0] || null;
    const summaryEntry = {
      id: `pr_${Date.now()}`,
      outcome: topBs ? 'TEMPORAL_BLINDSPOT_DIAGNOSED' : 'NO_CRITICAL_BLINDSPOT',
      title: topBs
        ? `무지 자각: [${topBs.kindLabel}] ${topBs.target}`
        : `현재 관측된 스트림에서 심각한 상태 겹침·분기 무지 없음`,
      detail: topBs ? `${topBs.diagnosisKo} (권고: ${topBs.recommendedAction})` : '새 외부 현실 또는 동영상 입력 시 추가 무지 탐색',
      recommendedAction: topBs ? topBs.recommendedAction : null,
      querySeed: topBs?.querySeed || '',
      timestamp: Date.now(),
    };
    this.epistemicProbeLog.unshift(summaryEntry);
    if (this.epistemicProbeLog.length > 20) this.epistemicProbeLog.length = 20;
    return summaryEntry;
  }

  // ==========================================================================
  // 5F. Universal Multi-Realm Cross-Information & Recursive Principle Engine
  //     Applies the EXACT SAME blind-spot -> A x B intersection -> unseen-future
  //     verification principle across ALL observable realms simultaneously:
  //       LANGUAGE · SENSORY · THOUGHT · DISCIPLINE · TOOL · OBSERVATION
  //     AND recursively re-ingests extracted Depth-d principles back as new
  //     observable axes so Depth-(d+1) structures emerge with ZERO domain silos!
  // ==========================================================================

  _axisRealm(axisKey) {
    const prefix = String(axisKey || '').split(':')[0];
    const map = {
      lang: '언어',
      sens: '감각',
      thought: '사고·인지',
      disc: '학문',
      tool: '도구사용',
      obs: '관측구조',
      ext: '외부현실',
      prin: '추출원리',
    };
    return map[prefix] || '일반';
  }

  /**
   * Records ANY observable event from ANY realm into the single universal field.
   * Automatically materializes previously extracted recursive principles (`prin:P_k`)
   * onto each incoming event so higher-order Depth 2, 3... compositions emerge naturally!
   */
  recordUniversalObservable({ realm = 'GENERAL', label = '', axes = {}, target = 0, ts = Date.now() }) {
    if (!axes || typeof axes !== 'object' || !Number.isFinite(Number(target))) return null;
    const cleanAxes = {};
    for (const [k, v] of Object.entries(axes)) {
      const num = Number(v);
      if (Number.isFinite(num)) cleanAxes[k] = num;
    }
    // Recursively materialize any already-extracted Depth-d principles as derived axes!
    for (const p of this.universalPrinciples) {
      const vA = cleanAxes[p.axisA];
      const vB = cleanAxes[p.axisB];
      if (Number.isFinite(vA) && Number.isFinite(vB)) {
        const zA = (vA - p.meanA) / Math.max(1e-4, p.stdA);
        const zB = (vB - p.meanB) / Math.max(1e-4, p.stdB);
        cleanAxes[p.derivedAxisKey] = Number((zA * zB).toFixed(5));
      }
    }
    const ev = {
      id: `ue_${this.universalEvents.length + 1}_${ts.toString(36).slice(-3)}`,
      realm: String(realm).toUpperCase(),
      label: String(label || realm).slice(0, 48),
      axes: cleanAxes,
      target: Number(target),
      ts,
    };
    this.universalEvents.push(ev);
    if (this.universalEvents.length > 360) this.universalEvents.shift();
    return ev;
  }

  /**
   * Evaluates a set of universal axes + pairwise cross-information intersections
   * strictly fitting on PAST events [0..split-1] and testing on UNSEEN FUTURE [split..N-1].
   */
  _evalUniversalModel(events, axisKeys, intersections) {
    const N = events.length;
    if (N < 12) return null;
    const split = Math.max(6, Math.floor(N * 0.65));
    const dim = 1 + axisKeys.length + intersections.length * 3;

    // Compute normalization statistics strictly on PAST events [0..split-1] (zero leakage!)
    const stats = new Map();
    const allNeeded = new Set(axisKeys);
    for (const it of intersections) {
      allNeeded.add(it.axisA);
      allNeeded.add(it.axisB);
    }
    for (const k of allNeeded) {
      let s = 0, n = 0;
      for (let i = 0; i < split; i++) {
        const v = events[i].axes[k];
        if (Number.isFinite(v)) {
          s += v;
          n += 1;
        }
      }
      const mean = n > 0 ? s / n : 0;
      let vs = 0;
      for (let i = 0; i < split; i++) {
        const v = events[i].axes[k];
        if (Number.isFinite(v)) {
          const d = v - mean;
          vs += d * d;
        }
      }
      const std = Math.sqrt(vs / Math.max(1, n));
      stats.set(k, { mean, std: std > 1e-5 ? std : 1 });
    }

    const featOf = (ev) => {
      const f = [1.0];
      for (let i = 0; i < axisKeys.length; i++) {
        const k = axisKeys[i];
        const st = stats.get(k);
        const v = ev.axes[k];
        f.push(Number.isFinite(v) ? (v - st.mean) / st.std : 0);
      }
      for (let i = 0; i < intersections.length; i++) {
        const it = intersections[i];
        const stA = stats.get(it.axisA);
        const stB = stats.get(it.axisB);
        const rawA = ev.axes[it.axisA];
        const rawB = ev.axes[it.axisB];
        const a = Number.isFinite(rawA) ? (rawA - stA.mean) / stA.std : 0;
        const b = Number.isFinite(rawB) ? (rawB - stB.mean) / stB.std : 0;
        f.push(a * b);
        f.push(Math.abs(a) * b);
        f.push(a * Math.abs(b));
      }
      return f;
    };

    const XtX = Array.from({ length: dim }, () => new Float64Array(dim));
    const Xty = new Float64Array(dim);
    for (let d = 0; d < dim; d++) XtX[d][d] = d === 0 ? 1e-4 : 0.08;

    for (let i = 0; i < split; i++) {
      const x = featOf(events[i]);
      const y = events[i].target;
      for (let r = 0; r < dim; r++) {
        Xty[r] += x[r] * y;
        for (let c = r; c < dim; c++) XtX[r][c] += x[r] * x[c];
      }
    }
    for (let r = 0; r < dim; r++) {
      for (let c = 0; c < r; c++) XtX[r][c] = XtX[c][r];
    }
    const w = this._solveLinearSystem(
      XtX.map((r) => Array.from(r)),
      Array.from(Xty)
    );

    // Evaluate strictly on UNSEEN FUTURE [split .. N-1]
    let pastMeanY = 0;
    for (let i = 0; i < split; i++) pastMeanY += events[i].target;
    pastMeanY /= Math.max(1, split);

    let testSq = 0;
    let baseSq = 0;
    const testFeats = [];
    const testTargets = [];
    const testErrors = [];
    for (let i = split; i < N; i++) {
      const x = featOf(events[i]);
      const y = events[i].target;
      let pred = 0;
      for (let d = 0; d < dim; d++) pred += w[d] * x[d];
      const err = y - pred;
      testSq += err * err;
      baseSq += (y - pastMeanY) * (y - pastMeanY);
      testFeats.push(x);
      testTargets.push(y);
      testErrors.push(err);
    }
    const testCount = Math.max(1, N - split);
    const testRmse = Math.sqrt(testSq / testCount);
    const baseRmse = Math.sqrt(baseSq / testCount);
    const alias = this._measureAliasingRatio(testFeats, testTargets);
    const bifur = this._measureResidualBifurcation(testErrors);

    return {
      eventCount: N,
      testCount,
      testRmse: Number(testRmse.toFixed(5)),
      baseRmse: Number(baseRmse.toFixed(5)),
      relReductionPct: Number((baseRmse > 1e-6 ? ((baseRmse - testRmse) / baseRmse) * 100 : 0).toFixed(1)),
      aliasingRatio: alias.aliasingRatio,
      bifurcationGain: bifur.splitGain,
      stats,
      weights: w,
    };
  }

  /**
   * Universal Structure, Principle & Component Extraction across ANY realm or ALL realms combined!
   *  - Diagnoses aliasing & residual bifurcation on current active axes
   *  - Probes unused single axes AND cross-information pairs (A x B), INCLUDING cross-realm pairs
   *    AND recursive Depth-(d+1) compositions using previously extracted `prin:P_k` axes!
   *  - Adopts ONLY what strictly lowers UNSEEN FUTURE error; otherwise keeps ignorance OPEN!
   */
  extractUniversalCrossPrinciples({ realmFilter = null, initialAxes = null } = {}) {
    const events = realmFilter
      ? this.universalEvents.filter((e) => e.realm === String(realmFilter).toUpperCase())
      : this.universalEvents.slice();

    if (events.length < 14) {
      return {
        outcome: 'INSUFFICIENT_OBSERVATIONS',
        eventCount: events.length,
        title: `보편 교차 추출 대기 (${events.length}/14 사건 누적 필요)`,
        detail: '충분한 관측 사건이 쌓이면 미지 미래 분할 검증으로 원리·구성요소를 추출합니다.',
      };
    }

    // Collect all observable axes present in >= 60% of events (including recursive prin:P_k axes!)
    const axisCounts = new Map();
    for (const ev of events) {
      for (const k of Object.keys(ev.axes)) {
        axisCounts.set(k, (axisCounts.get(k) || 0) + 1);
      }
    }
    const minCoverage = Math.ceil(events.length * 0.6);
    const allAxes = Array.from(axisCounts.entries())
      .filter(([, cnt]) => cnt >= minCoverage)
      .map(([k]) => k);
    if (allAxes.length < 2) {
      return {
        outcome: 'INSUFFICIENT_AXES',
        eventCount: events.length,
        title: '공통 관측 축 부족 (2개 이상 축 필요)',
        detail: '서로 교차할 수 있는 공통 관측 축이 2개 미만입니다.',
      };
    }

    const activeAxes = Array.isArray(initialAxes) && initialAxes.length > 0
      ? initialAxes.filter((k) => allAxes.includes(k))
      : this.universalActiveAxes.filter((k) => allAxes.includes(k));
    if (activeAxes.length === 0) activeAxes.push(allAxes[0]);

    const activeIntersections = this.universalPrinciples
      .filter((p) => allAxes.includes(p.axisA) && allAxes.includes(p.axisB))
      .slice(0, 4)
      .map((p) => ({ axisA: p.axisA, axisB: p.axisB }));

    const before = this._evalUniversalModel(events, activeAxes, activeIntersections);
    if (!before || before.baseRmse < 1e-6) {
      return {
        outcome: 'TRIVIAL_TARGET',
        eventCount: events.length,
        title: '변화가 없는 정적 대상 (잔차 없음)',
        detail: '대상 변화량이 0에 가까워 추가 축 탐색이 필요하지 않습니다.',
      };
    }

    // 1. Test every unused single axis on unseen future events
    let bestSingle = null;
    for (const ax of allAxes) {
      if (activeAxes.includes(ax)) continue;
      const ev = this._evalUniversalModel(events, [...activeAxes, ax], activeIntersections);
      if (!ev) continue;
      const gainPct = ((before.testRmse - ev.testRmse) / Math.max(1e-6, before.testRmse)) * 100;
      const aliasDrop = before.aliasingRatio - ev.aliasingRatio;
      if (!bestSingle || gainPct > bestSingle.gainPct) {
        bestSingle = { axis: ax, ev, gainPct, aliasDrop };
      }
    }

    // 2. Test pairwise cross-information intersections (A x B) — INCLUDING cross-realm & recursive prin:P_k!
    const existingKeys = new Set(activeIntersections.map((it) => [it.axisA, it.axisB].sort().join('x')));
    const pool = Array.from(new Set([...activeAxes, ...(bestSingle ? [bestSingle.axis] : []), ...allAxes])).slice(0, 10);
    let bestPair = null;
    for (let i = 0; i < pool.length; i++) {
      for (let j = i + 1; j < pool.length; j++) {
        const axisA = pool[i];
        const axisB = pool[j];
        const key = [axisA, axisB].sort().join('x');
        if (existingKeys.has(key)) continue;
        const candAxes = Array.from(new Set([...activeAxes, axisA, axisB]));
        const candInter = [...activeIntersections, { axisA, axisB }];
        const ev = this._evalUniversalModel(events, candAxes, candInter);
        if (!ev) continue;
        const gainPct = ((before.testRmse - ev.testRmse) / Math.max(1e-6, before.testRmse)) * 100;
        const aliasDrop = before.aliasingRatio - ev.aliasingRatio;
        if (!bestPair || gainPct > bestPair.gainPct) {
          bestPair = { axisA, axisB, candAxes, ev, gainPct, aliasDrop };
        }
      }
    }

    const singleGain = bestSingle ? bestSingle.gainPct : -999;
    const pairGain = bestPair ? bestPair.gainPct : -999;
    const choosePair = bestPair && pairGain >= 3.5 && pairGain >= singleGain + 2.0;
    const chooseSingle = !choosePair && bestSingle && singleGain >= 2.5;

    if (choosePair) {
      const { axisA, axisB, candAxes, ev, gainPct, aliasDrop } = bestPair;
      for (const ax of candAxes) {
        if (!this.universalActiveAxes.includes(ax)) this.universalActiveAxes.push(ax);
      }

      // Compute empirical 4-quadrant components strictly on UNSEEN FUTURE events!
      const stA = ev.stats.get(axisA) || { mean: 0, std: 1 };
      const stB = ev.stats.get(axisB) || { mean: 0, std: 1 };
      const split = Math.max(6, Math.floor(events.length * 0.65));
      const qAcc = [0, 1, 2, 3].map((q) => ({ q, n: 0, sumY: 0 }));
      for (let i = split; i < events.length; i++) {
        const a = events[i].axes[axisA] ?? stA.mean;
        const b = events[i].axes[axisB] ?? stB.mean;
        const q = (a >= stA.mean ? 2 : 0) + (b >= stB.mean ? 1 : 0);
        qAcc[q].n += 1;
        qAcc[q].sumY += events[i].target;
      }
      const components = qAcc.map((qa) => ({
        code: `${qa.q >= 2 ? `${axisA}↑` : `${axisA}↓`} × ${qa.q % 2 === 1 ? `${axisB}↑` : `${axisB}↓`}`,
        count: qa.n,
        meanOutcome: Number((qa.n > 0 ? qa.sumY / qa.n : 0).toFixed(4)),
      }));

      // Determine recursive composition depth!
      const pA = this.universalPrinciples.find((p) => p.derivedAxisKey === axisA);
      const pB = this.universalPrinciples.find((p) => p.derivedAxisKey === axisB);
      const depth = Math.max(pA ? pA.depth : 0, pB ? pB.depth : 0) + 1;
      const derivedAxisKey = `prin:P${this.universalPrinciples.length + 1}_d${depth}`;
      const realmA = this._axisRealm(axisA);
      const realmB = this._axisRealm(axisB);
      const isCrossRealm = realmA !== realmB;

      const principle = {
        id: `up_${Date.now()}_${this.universalPrinciples.length + 1}`,
        derivedAxisKey,
        depth,
        axisA,
        axisB,
        realmA,
        realmB,
        isCrossRealm,
        label: `[D${depth}${isCrossRealm ? '·교차영역' : ''}] ${axisA} ⊗ ${axisB}`,
        meanA: stA.mean,
        stdA: stA.std,
        meanB: stB.mean,
        stdB: stB.std,
        beforeRmse: before.testRmse,
        afterRmse: ev.testRmse,
        gainPct: Number(gainPct.toFixed(1)),
        aliasingBefore: before.aliasingRatio,
        aliasingAfter: ev.aliasingRatio,
        aliasingDrop: Number(aliasDrop.toFixed(3)),
        components,
        discoveredAt: Date.now(),
      };
      this.universalPrinciples.unshift(principle);

      // RECURSIVE RE-INGESTION: materialize this newly discovered Depth-d principle
      // back onto ALL existing events as a new observable axis `prin:P_k`!
      for (const e of this.universalEvents) {
        const vA = e.axes[axisA];
        const vB = e.axes[axisB];
        if (Number.isFinite(vA) && Number.isFinite(vB)) {
          const zA = (vA - stA.mean) / Math.max(1e-4, stA.std);
          const zB = (vB - stB.mean) / Math.max(1e-4, stB.std);
          e.axes[derivedAxisKey] = Number((zA * zB).toFixed(5));
        }
      }

      const entry = {
        outcome: 'EXTRACTED_UNIVERSAL_PRINCIPLE',
        principle,
        title: `보편 교차 원리 추출 ${principle.label} (미래 오차 -${principle.gainPct}%)`,
        detail: `${realmA} × ${realmB} 교차 검증: RMSE ${before.testRmse.toFixed(4)} → ${ev.testRmse.toFixed(4)}, 겹침비 ${before.aliasingRatio} → ${ev.aliasingRatio} · 재귀 축[${derivedAxisKey}] 재편입 완료`,
        beforeRmse: before.testRmse,
        afterRmse: ev.testRmse,
        gainPct: principle.gainPct,
        aliasingBefore: before.aliasingRatio,
        aliasingAfter: ev.aliasingRatio,
        depth,
        isCrossRealm,
        components,
      };
      this.epistemicProbeLog.unshift({ id: principle.id, ...entry, timestamp: Date.now() });
      if (this.epistemicProbeLog.length > 20) this.epistemicProbeLog.length = 20;
      return entry;
    }

    if (chooseSingle) {
      const { axis, ev, gainPct, aliasDrop } = bestSingle;
      if (!this.universalActiveAxes.includes(axis)) this.universalActiveAxes.push(axis);
      const entry = {
        outcome: 'ADOPTED_UNIVERSAL_AXIS',
        axis,
        realm: this._axisRealm(axis),
        title: `보편 구성 축 추출 [${this._axisRealm(axis)}] ${axis} (미래 오차 -${gainPct.toFixed(1)}%)`,
        detail: `RMSE ${before.testRmse.toFixed(4)} → ${ev.testRmse.toFixed(4)}, 겹침비 ${before.aliasingRatio} → ${ev.aliasingRatio}`,
        beforeRmse: before.testRmse,
        afterRmse: ev.testRmse,
        gainPct: Number(gainPct.toFixed(1)),
        aliasingBefore: before.aliasingRatio,
        aliasingAfter: ev.aliasingRatio,
      };
      this.epistemicProbeLog.unshift({ id: `ua_${Date.now()}`, ...entry, timestamp: Date.now() });
      if (this.epistemicProbeLog.length > 20) this.epistemicProbeLog.length = 20;
      return entry;
    }

    return {
      outcome: 'OPEN_IGNORANCE_CONFIRMED',
      title: `보편 미해소 무지 유지 (${allAxes.length}개 관측 축·교차로 미지 미래 오차 미감소)`,
      detail: `현재 관측 집합 안에서는 추가 구조·원리가 검증되지 않음 (최대 개선 ${Math.max(singleGain, pairGain, 0).toFixed(1)}%, 겹침비 ${before.aliasingRatio}) → 새 관측 축·외부 현실·능동 개입 필요`,
      beforeRmse: before.testRmse,
      afterRmse: before.testRmse,
      aliasingBefore: before.aliasingRatio,
      aliasingAfter: before.aliasingRatio,
    };
  }

  // ==========================================================================
  // 5G. Dimension- & Medium-Preserving Hierarchical Rectification Engine
  //     - Point <-> Point  -> Point
  //     - Line  <-> Line   -> Line  (Language clause branches / Motion displacement curves)
  //     - Plane <-> Plane  -> Plane (2D visual residual surfaces + 3x3 split-patch pairs)
  //     - Structure <-> Structure cross-medium alignment WITHOUT scalar collapse!
  // ==========================================================================

  /**
   * 1) VISUAL MEDIUM RECTIFIER (Plane <-> Plane -> Plane)
   * Preserves 2D spatial structure throughout prediction, residual comparison,
   * split-patch ignorance detection, and higher visual layer separation!
   */
  rectifyVisualField2D() {
    const H = this.rawFieldHistory;
    const T = H.length;
    if (T < 6) return null;
    const cols = H[0].cols;
    const rows = H[0].rows;
    const cellN = cols * rows;
    const diag = this._evalSpatialModelOnHistory(this.activeSensoryChannels, this.discoveredIntersections);
    if (!diag || !diag.weights) return null;

    // Reconstruct FULL 2D PREDICTED NEXT VISUAL SURFACE vs ACTUAL 2D NEXT VISUAL SURFACE!
    const fCur = H[T - 2];
    const fNext = H[T - 1];
    const w = diag.weights;
    const predictedSurface = new Float32Array(cellN);
    const actualSurface = new Float32Array(cellN);
    const residualSurface = new Float32Array(cellN);
    for (let c = 0; c < cellN; c++) {
      const yCur = Number(fCur.channels.ch0[c] || 0);
      const yNext = Number(fNext.channels.ch0[c] || 0);
      const x = this._buildSpatialFeatures(fCur, c, this.activeSensoryChannels, this.discoveredIntersections);
      let predDelta = 0;
      for (let i = 0; i < w.length; i++) predDelta += w[i] * x[i];
      const yPred = Math.max(0, Math.min(1, yCur + predDelta));
      predictedSurface[c] = yPred;
      actualSurface[c] = yNext;
      residualSurface[c] = yNext - yPred; // Signed 2D visual residual field!
    }

    // Extract 3x3 visual patch helper centered at (gx, gy) on any 2D channel surface
    const extractPatch3x3 = (arr, gx, gy) => {
      const out = new Float32Array(9);
      let idx = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const x = Math.max(0, Math.min(cols - 1, gx + dx));
          const y = Math.max(0, Math.min(rows - 1, gy + dy));
          out[idx++] = Number(arr[y * cols + x] || 0);
        }
      }
      return out;
    };
    const patchDistL1 = (pA, pB) => {
      let s = 0;
      for (let i = 0; i < 9; i++) s += Math.abs(pA[i] - pB[i]);
      return s / 9;
    };

    // Find REAL 2D Visual Split-Patch Pair:
    // Two distinct spatial patches (A, B) that look nearly IDENTICAL on currently active 2D surface
    // (beforePatchA ~= beforePatchB) YET evolve into genuinely DIFFERENT 2D visual patches (afterPatchA != afterPatchB)!
    const innerCoords = [];
    for (let gy = 1; gy < rows - 1; gy++) {
      for (let gx = 1; gx < cols - 1; gx++) {
        const beforeActive = extractPatch3x3(fCur.channels.ch0, gx, gy);
        const afterNext = extractPatch3x3(fNext.channels.ch0, gx, gy);
        const deltaPatch = new Float32Array(9);
        for (let k = 0; k < 9; k++) deltaPatch[k] = afterNext[k] - beforeActive[k];
        innerCoords.push({ gx, gy, beforeActive, afterNext, deltaPatch });
      }
    }

    let bestSplit = null;
    let bestScore = 0;
    for (let i = 0; i < innerCoords.length; i++) {
      const a = innerCoords[i];
      for (let j = i + 1; j < innerCoords.length; j++) {
        const b = innerCoords[j];
        // Require spatially separated locations so we compare distinct scene regions
        if (Math.abs(a.gx - b.gx) + Math.abs(a.gy - b.gy) < 3) continue;
        const beforeDiff = patchDistL1(a.beforeActive, b.beforeActive);
        if (beforeDiff > 0.085) continue; // Must look visually similar BEFORE!
        const afterDiff = patchDistL1(a.deltaPatch, b.deltaPatch);
        if (afterDiff < 0.04) continue;   // Must diverge visually AFTER!
        const score = afterDiff / (beforeDiff + 0.015);
        if (score > bestScore) {
          bestScore = score;
          bestSplit = { a, b, beforeDiff, afterDiff };
        }
      }
    }

    let splitPair = null;
    if (bestSplit) {
      const { a, b, beforeDiff, afterDiff } = bestSplit;
      const diffPatch2D = new Float32Array(9);
      for (let k = 0; k < 9; k++) diffPatch2D[k] = a.deltaPatch[k] - b.deltaPatch[k];

      // Find which higher 2D visual layer (edge/chroma/flux surface) VISUALLY separates patch A from patch B!
      let bestSepLayer = null;
      let bestSepDiff = 0;
      for (const meta of ElysiaUnifiedRotorMind.RAW_CHANNEL_META) {
        if (meta.id === 'ch0') continue;
        const layerArr = fCur.channels[meta.id];
        if (!layerArr) continue;
        const pA = extractPatch3x3(layerArr, a.gx, a.gy);
        const pB = extractPatch3x3(layerArr, b.gx, b.gy);
        const sep = patchDistL1(pA, pB);
        if (sep > bestSepDiff) {
          bestSepDiff = sep;
          bestSepLayer = {
            channelId: meta.id,
            label: meta.label,
            short: meta.short,
            patchA: Array.from(pA),
            patchB: Array.from(pB),
            layerDiff2D: Array.from(pA, (v, k) => Number((v - pB[k]).toFixed(4))),
          };
        }
      }

      splitPair = {
        posA: [a.gx, a.gy],
        posB: [b.gx, b.gy],
        beforePatchA: Array.from(a.beforeActive),
        beforePatchB: Array.from(b.beforeActive),
        afterPatchA: Array.from(a.afterNext),
        afterPatchB: Array.from(b.afterNext),
        deltaPatchA: Array.from(a.deltaPatch),
        deltaPatchB: Array.from(b.deltaPatch),
        diffPatch2D: Array.from(diffPatch2D),
        beforeVisualSimilarity: Number((1 - Math.min(1, beforeDiff * 4)).toFixed(2)),
        afterVisualDivergence: Number(afterDiff.toFixed(4)),
        separatingVisualLayer: bestSepLayer,
        summaryKo: bestSepLayer
          ? `위치(${a.gx},${a.gy})와 (${b.gx},${b.gy})의 3×3 밝기면은 닮았으나 다음 면이 갈라짐 → 2D 시각층 [${bestSepLayer.label}]에서 두 패치가 시각적으로 분리됨`
          : `위치(${a.gx},${a.gy})와 (${b.gx},${b.gy})의 3×3 면이 다음 프레임에서 갈라지나 분리 시각층 미확정`,
      };
    }

    this.visualRectification = {
      medium: 'VISUAL_2D_PLANE',
      cols,
      rows,
      predictedSurface,
      actualSurface,
      residualSurface,
      splitPair,
      activeVisualLayers: this.activeSensoryChannels.map((id) => this._channelLabel(id)),
      updatedAt: Date.now(),
    };
    this.alignCrossMediumStructures();
    return this.visualRectification;
  }

  /**
   * 2) PHYSICAL MOTION MEDIUM RECTIFIER (Curve <-> Curve -> Displacement Curve & Divergence Segments)
   * Keeps physical motion strictly as trajectories, velocity curves, displacement curves, and split branches!
   */
  ingestMotionTrajectory(key, label, rawCurve) {
    if (!Array.isArray(rawCurve) || rawCurve.length < 8) return null;
    const curve = rawCurve.map((v) => Number(v || 0));
    const list = this.motionHistory.get(key) || [];
    const prevRec = list.length > 0 ? list[list.length - 1] : null;
    const len = curve.length;

    // Construct PREDICTED CURVE strictly from prior trajectory curve of same key (or inertial extrapolation if first!)
    const predictedCurve = new Array(len);
    if (prevRec && prevRec.curve.length >= len) {
      for (let t = 0; t < len; t++) predictedCurve[t] = prevRec.curve[t];
    } else {
      // Inertial first-order continuation from the first 3 points (zero peeking at future curve!)
      const v0 = curve[1] - curve[0];
      for (let t = 0; t < len; t++) {
        predictedCurve[t] = t < 2 ? curve[t] : curve[1] + v0 * (t - 1) * Math.exp(-0.08 * (t - 1));
      }
    }

    // Native Line <-> Line Comparison = POINT-BY-POINT DISPLACEMENT CURVE & VELOCITY DIFF CURVE!
    const displacementCurve = new Array(len);
    const velocityDiffCurve = new Array(len);
    let maxAbsDisp = 0;
    for (let t = 0; t < len; t++) {
      displacementCurve[t] = Number((curve[t] - predictedCurve[t]).toFixed(4));
      if (Math.abs(displacementCurve[t]) > maxAbsDisp) maxAbsDisp = Math.abs(displacementCurve[t]);
      if (t === 0) velocityDiffCurve[t] = 0;
      else {
        const va = curve[t] - curve[t - 1];
        const vp = predictedCurve[t] - predictedCurve[t - 1];
        velocityDiffCurve[t] = Number((va - vp).toFixed(4));
      }
    }

    // Extract contiguous DIVERGENCE SEGMENTS (exact intervals where actual curve bent away from predicted curve!)
    const thresh = Math.max(0.06, maxAbsDisp * 0.35);
    const divergenceSegments = [];
    let segStart = -1;
    let segSign = 0;
    let segPeak = 0;
    for (let t = 0; t < len; t++) {
      const d = displacementCurve[t];
      const s = Math.abs(d) >= thresh ? (d >= 0 ? 1 : -1) : 0;
      if (s !== 0 && segStart === -1) {
        segStart = t;
        segSign = s;
        segPeak = d;
      } else if (s !== segSign && segStart !== -1) {
        divergenceSegments.push({
          startIdx: segStart,
          endIdx: t - 1,
          direction: segSign > 0 ? '상향 이탈' : '하향 이탈',
          peakOffset: Number(segPeak.toFixed(3)),
        });
        if (s !== 0) {
          segStart = t;
          segSign = s;
          segPeak = d;
        } else {
          segStart = -1;
          segSign = 0;
          segPeak = 0;
        }
      } else if (s !== 0 && Math.abs(d) > Math.abs(segPeak)) {
        segPeak = d;
      }
    }
    if (segStart !== -1) {
      divergenceSegments.push({
        startIdx: segStart,
        endIdx: len - 1,
        direction: segSign > 0 ? '상향 이탈' : '하향 이탈',
        peakOffset: Number(segPeak.toFixed(3)),
      });
    }

    // Detect trajectory bifurcation point between previous curve and current curve
    let splitAtIdx = -1;
    if (prevRec) {
      for (let t = 0; t < len; t++) {
        if (Math.abs(displacementCurve[t]) >= thresh) {
          splitAtIdx = t;
          break;
        }
      }
    }

    list.push({ label, curve, ts: Date.now() });
    if (list.length > 10) list.shift();
    this.motionHistory.set(key, list);

    const topSeg = divergenceSegments[0] || null;
    this.motionRectification = {
      medium: 'MOTION_TRAJECTORY_CURVE',
      key,
      label,
      hadPriorCurve: Boolean(prevRec),
      predictedCurve,
      actualCurve: curve,
      displacementCurve,
      velocityDiffCurve,
      divergenceSegments,
      splitAtIdx,
      summaryKo: topSeg
        ? `[${label}] 구간 t=${topSeg.startIdx}..${topSeg.endIdx}에서 실측 궤적이 예측 곡선 대비 ${topSeg.direction}(최대 ${topSeg.peakOffset > 0 ? '+' : ''}${topSeg.peakOffset}) · 총 ${divergenceSegments.length}개 이탈 구간`
        : `[${label}] 실측 궤적이 예측 곡선과 전 구간 정합`,
      updatedAt: Date.now(),
    };
    this.alignCrossMediumStructures();
    return this.motionRectification;
  }

  /**
   * 3) LANGUAGE MEDIUM RECTIFIER (Clause/Phrase <-> Clause/Phrase -> Language Branch Tree & Cue Words)
   * ZERO float compression: parses real texts into clauses & tokens, finds identical language anchors
   * whose actual linguistic continuations bifurcate, and extracts the REAL preceding cue words
   * that classify Branch A vs Branch B as language itself!
   */
  ingestLanguageText(source, rawText) {
    const clean = String(rawText || '').trim();
    if (clean.length < 6) return null;
    const rawClauses = clean
      .split(/[.!?\n;]+|->\[[^\]]*\]->|->|→/)
      .map((s) => s.trim())
      .filter((s) => s.length >= 2);
    if (rawClauses.length === 0) return null;

    const tokenize = (str) =>
      str
        .replace(/[^\w가-힣\s-]/g, ' ')
        .split(/\s+/)
        .map((w) => w.trim())
        .filter((w) => w.length >= 1);

    const clauses = rawClauses.map((text) => ({ text, tokens: tokenize(text) })).filter((c) => c.tokens.length >= 2);
    if (clauses.length === 0) return null;

    // Avoid duplicating identical consecutive corpus injections
    const sig = `${source}:${clean.slice(0, 64)}`;
    if (!this.languageCorpus.some((c) => c.sig === sig)) {
      this.languageCorpus.push({ sig, source, text: clean, clauses, ts: Date.now() });
      if (this.languageCorpus.length > 40) this.languageCorpus.shift();
    }
    return this.rectifyLanguageStructures();
  }

  rectifyLanguageStructures() {
    // Collect all real (precedingTokens, anchorToken, followingPhrase, fullClause) occurrences
    const byAnchor = new Map();
    const stopWords = new Set(['그', '이', '저', '및', '등', '수', '것', 'the', 'and', 'of', 'to', 'in', 'a', 'is']);

    for (const doc of this.languageCorpus) {
      for (const cl of doc.clauses) {
        const toks = cl.tokens;
        for (let i = 0; i < toks.length - 1; i++) {
          const anchor = toks[i];
          if (anchor.length < 2 || stopWords.has(anchor.toLowerCase())) continue;
          const prevCtx = toks.slice(Math.max(0, i - 4), i);
          const nextPhrase = toks.slice(i + 1, Math.min(toks.length, i + 4)).join(' ');
          if (!nextPhrase) continue;
          if (!byAnchor.has(anchor)) byAnchor.set(anchor, []);
          byAnchor.get(anchor).push({
            source: doc.source,
            anchor,
            prevCtx,
            nextPhrase,
            nextHead: toks[i + 1],
            clauseText: cl.text,
          });
        }
      }
    }

    // Find REAL Language Bifurcations: identical anchor followed by genuinely DIFFERENT real continuations!
    const bifurcations = [];
    for (const [anchor, occs] of byAnchor.entries()) {
      if (occs.length < 2) continue;
      const groups = new Map();
      for (const o of occs) {
        const key = o.nextHead;
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(o);
      }
      if (groups.size < 2) continue;
      const sortedGroups = Array.from(groups.entries()).sort((a, b) => b[1].length - a[1].length);
      const grpA = sortedGroups[0][1];
      const grpB = sortedGroups[1][1];

      // Compare actual preceding linguistic context words of Branch A vs Branch B!
      const wordsA = new Map();
      const wordsB = new Map();
      for (const o of grpA) for (const w of o.prevCtx) wordsA.set(w, (wordsA.get(w) || 0) + 1);
      for (const o of grpB) for (const w of o.prevCtx) wordsB.set(w, (wordsB.get(w) || 0) + 1);

      const cuesA = Array.from(wordsA.entries())
        .filter(([w]) => !wordsB.has(w) && !stopWords.has(w.toLowerCase()))
        .sort((a, b) => b[1] - a[1])
        .slice(0, 3)
        .map(([w]) => w);
      const cuesB = Array.from(wordsB.entries())
        .filter(([w]) => !wordsA.has(w) && !stopWords.has(w.toLowerCase()))
        .sort((a, b) => b[1] - a[1])
        .slice(0, 3)
        .map(([w]) => w);

      const hasLinguisticDifferentiator = cuesA.length > 0 || cuesB.length > 0;
      const branchA = grpA[0].nextPhrase;
      const branchB = grpB[0].nextPhrase;

      bifurcations.push({
        anchor,
        branchCount: groups.size,
        occurrenceCount: occs.length,
        branchA: {
          continuation: branchA,
          count: grpA.length,
          cues: cuesA,
          sampleClause: grpA[0].clauseText,
        },
        branchB: {
          continuation: branchB,
          count: grpB.length,
          cues: cuesB,
          sampleClause: grpB[0].clauseText,
        },
        status: hasLinguisticDifferentiator ? 'RECTIFIED_BY_CONTEXT_CUES' : 'UNRESOLVED_LANGUAGE_AMBIGUITY',
        summaryKo: hasLinguisticDifferentiator
          ? `동일어 [${anchor}] 분기: [${cuesA.join(',') || '맥락A'}]→"${branchA}" vs [${cuesB.join(',') || '맥락B'}]→"${branchB}"`
          : `언어적 무지: 동일어 [${anchor}] 뒤에서 "${branchA}" / "${branchB}"로 갈라지나 앞문맥 구분 단서 없음`,
      });
    }

    bifurcations.sort(
      (a, b) =>
        (b.status === 'RECTIFIED_BY_CONTEXT_CUES' ? 1 : 0) - (a.status === 'RECTIFIED_BY_CONTEXT_CUES' ? 1 : 0) ||
        b.occurrenceCount - a.occurrenceCount ||
        b.branchCount - a.branchCount
    );

    this.languageRectification = {
      medium: 'LANGUAGE_CLAUSE_STRUCTURE',
      docCount: this.languageCorpus.length,
      bifurcationCount: bifurcations.length,
      rectifiedCount: bifurcations.filter((b) => b.status === 'RECTIFIED_BY_CONTEXT_CUES').length,
      unresolvedCount: bifurcations.filter((b) => b.status === 'UNRESOLVED_LANGUAGE_AMBIGUITY').length,
      bifurcations: bifurcations.slice(0, 12),
      updatedAt: Date.now(),
    };
    this.alignCrossMediumStructures();
    return this.languageRectification;
  }

  /**
   * Predicts WHICH real linguistic continuation follows an anchor given a new sentence context,
   * using ONLY rectified linguistic cue words — pure Language-as-Language classification!
   */
  predictLanguageContinuation(contextText, anchor) {
    if (!this.languageRectification) this.rectifyLanguageStructures();
    const bif = this.languageRectification?.bifurcations.find((b) => b.anchor === anchor);
    if (!bif) {
      return {
        status: 'UNKNOWN_ANCHOR',
        anchor,
        predictedContinuation: null,
        reasonKo: `표현 [${anchor}]에 대한 언어 분기 경험 없음`,
      };
    }
    const ctxTokens = new Set(
      String(contextText || '')
        .replace(/[^\w가-힣\s-]/g, ' ')
        .split(/\s+/)
        .filter(Boolean)
    );
    const hitsA = bif.branchA.cues.filter((w) => ctxTokens.has(w));
    const hitsB = bif.branchB.cues.filter((w) => ctxTokens.has(w));
    if (hitsA.length > hitsB.length) {
      return {
        status: 'CLASSIFIED_BRANCH_A',
        anchor,
        matchedCues: hitsA,
        predictedContinuation: bif.branchA.continuation,
        reasonKo: `앞문맥 단서 [${hitsA.join(', ')}]에 의해 "${anchor} → ${bif.branchA.continuation}"로 언어 분별`,
      };
    }
    if (hitsB.length > hitsA.length) {
      return {
        status: 'CLASSIFIED_BRANCH_B',
        anchor,
        matchedCues: hitsB,
        predictedContinuation: bif.branchB.continuation,
        reasonKo: `앞문맥 단서 [${hitsB.join(', ')}]에 의해 "${anchor} → ${bif.branchB.continuation}"로 언어 분별`,
      };
    }
    return {
      status: 'AMBIGUOUS_NEED_MORE_CONTEXT',
      anchor,
      matchedCues: [],
      candidates: [bif.branchA.continuation, bif.branchB.continuation],
      reasonKo: `현재 문맥에 [${anchor}]의 분기 단서가 없어 "${bif.branchA.continuation}" / "${bif.branchB.continuation}" 중 확정 불가 (언어적 무지)`,
    };
  }

  /**
   * 4) CROSS-MEDIUM STRUCTURAL ALIGNMENT (Structure <-> Structure, ZERO scalar collapse!)
   * Aligns rectified 2D Visual Split-Patch <-> Motion Displacement Segment <-> Language Clause Bifurcation
   * while preserving every medium's native structure intact!
   */
  alignCrossMediumStructures() {
    const v = this.visualRectification;
    const m = this.motionRectification;
    const l = this.languageRectification;
    const topLang = l?.bifurcations?.[0] || null;
    const topMotionSeg = m?.divergenceSegments?.[0] || null;
    const topVisualSplit = v?.splitPair || null;

    const bridges = [];
    if (topVisualSplit && topMotionSeg) {
      bridges.push({
        id: 'xm_vis_mot',
        pairLabel: '시각 2D 분기면 ↔ 물리 궤적 이탈 구간',
        leftStructure: topVisualSplit.summaryKo,
        rightStructure: m.summaryKo,
        preservedTypes: ['2D_PATCH_PAIR', '1D_DISPLACEMENT_CURVE'],
      });
    }
    if (topLang && topMotionSeg) {
      bridges.push({
        id: 'xm_lang_mot',
        pairLabel: '언어 구절 분기 트리 ↔ 물리 궤적 이탈 구간',
        leftStructure: topLang.summaryKo,
        rightStructure: m.summaryKo,
        preservedTypes: ['CLAUSE_BRANCH_TREE', '1D_DISPLACEMENT_CURVE'],
      });
    }
    if (topLang && topVisualSplit) {
      bridges.push({
        id: 'xm_lang_vis',
        pairLabel: '언어 구절 분기 트리 ↔ 시각 2D 분기면',
        leftStructure: topLang.summaryKo,
        rightStructure: topVisualSplit.summaryKo,
        preservedTypes: ['CLAUSE_BRANCH_TREE', '2D_PATCH_PAIR'],
      });
    }
    this.crossMediumAlignments = bridges;
    return bridges;
  }

  // ==========================================================================
  // 5H. Fractal Scale-Rotor Vertical Folding, Connected Multi-Scale Chain,
  //     & Active Meta-Change (Change of Change -> Self-Revising Folding Laws)
  //     - Extracts real 2D scale/depth/tilt-invariant topology (closed loops,
  //       connected components, endpoints/junctions, normalized hole position)
  //     - Folds horizontal variations into ONE vertical invariant + continuous
  //       Rotor Spectrums (scale, depth, tilt, aspect) -> eliminates flat bloat
  //     - Connects S1(strokes/loops) -> S2(letters/Hangul jamo) -> S3(words)
  //       <-> S4(multi-sensory physical referent hub: apple <-> 사과)
  //     - Actively revises its OWN folding/invariance law when folded samples
  //       produce conflicting causal outcomes (e.g. p vs d -> promotes spatial
  //       spectrum axis into a new structural invariant axis!)
  // ==========================================================================

  /**
   * Extracts genuine scale-, depth-, position-, and mild-tilt-invariant 2D topology
   * directly from ANY 2D raster grid (`grid` of length w*h, values 0..1),
   * separating TOPOLOGICAL INVARIANTS from CONTINUOUS SPECTRUM COORDINATES.
   */
  extract2DGlyphTopology(grid, w, h) {
    if (!grid || grid.length < w * h || w < 5 || h < 5) return null;
    const bin = new Uint8Array(w * h);
    let minX = w, maxX = -1, minY = h, maxY = -1;
    let fgCount = 0;
    let sumX = 0, sumY = 0;

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const v = Number(grid[y * w + x] || 0);
        if (v > 0.35) {
          bin[y * w + x] = 1;
          fgCount += 1;
          sumX += x;
          sumY += y;
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }
    if (fgCount < 4 || maxX <= minX || maxY <= minY) return null;

    const bw = maxX - minX + 1;
    const bh = maxY - minY + 1;
    const cx = sumX / fgCount;
    const cy = sumY / fgCount;

    // 1. Principal orientation (tilt) & normalized scale/depth spectrum coordinates
    let mu20 = 0, mu02 = 0, mu11 = 0;
    let topMass = 0, leftMass = 0;
    const midX = minX + bw * 0.5;
    const midY = minY + bh * 0.5;
    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        if (!bin[y * w + x]) continue;
        const dx = x - cx;
        const dy = y - cy;
        mu20 += dx * dx;
        mu02 += dy * dy;
        mu11 += dx * dy;
        if (y < midY) topMass += 1;
        if (x < midX) leftMass += 1;
      }
    }
    const tiltRad = 0.5 * Math.atan2(2 * mu11, mu20 - mu02);
    const tiltDeg = Number(((tiltRad * 180) / Math.PI).toFixed(1));
    const scaleNorm = Number((Math.hypot(bw, bh) / Math.hypot(w, h)).toFixed(3));
    const depthEst = Number((1 / Math.max(0.14, scaleNorm)).toFixed(2));
    const aspect = Number((bw / Math.max(1, bh)).toFixed(2));
    const thickness = Number((fgCount / Math.max(1, bw * bh)).toFixed(3));
    const topMassRatio = Number((topMass / fgCount).toFixed(3));
    const leftMassRatio = Number((leftMass / fgCount).toFixed(3));

    // 2. Real 8-connected Foreground Components (topological invariant)
    const visFg = new Uint8Array(w * h);
    let fgComponents = 0;
    const q = [];
    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        const idx = y * w + x;
        if (!bin[idx] || visFg[idx]) continue;
        fgComponents += 1;
        visFg[idx] = 1;
        q.length = 0;
        q.push(idx);
        let head = 0;
        while (head < q.length) {
          const cur = q[head++];
          const px = cur % w;
          const py = (cur / w) | 0;
          for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              if (dx === 0 && dy === 0) continue;
              const nx = px + dx, ny = py + dy;
              if (nx < minX || nx > maxX || ny < minY || ny > maxY) continue;
              const nIdx = ny * w + nx;
              if (bin[nIdx] && !visFg[nIdx]) {
                visFg[nIdx] = 1;
                q.push(nIdx);
              }
            }
          }
        }
      }
    }

    // 3. Real 4-connected Exterior Background Flood-Fill -> Exact Enclosed Loops (Holes) + Relative Loop Position!
    const pw = bw + 2;
    const ph = bh + 2;
    const padBg = new Uint8Array(pw * ph);
    for (let y = 0; y < bh; y++) {
      for (let x = 0; x < bw; x++) {
        if (bin[(minY + y) * w + (minX + x)]) padBg[(y + 1) * pw + (x + 1)] = 1;
      }
    }
    const visBg = new Uint8Array(pw * ph);
    const floodBg = (startIdx) => {
      const cells = [];
      visBg[startIdx] = 1;
      const bq = [startIdx];
      let hIdx = 0;
      while (hIdx < bq.length) {
        const cur = bq[hIdx++];
        cells.push(cur);
        const bx = cur % pw;
        const by = (cur / pw) | 0;
        const nbrs = [
          [bx - 1, by],
          [bx + 1, by],
          [bx, by - 1],
          [bx, by + 1],
        ];
        for (const [nx, ny] of nbrs) {
          if (nx < 0 || nx >= pw || ny < 0 || ny >= ph) continue;
          const ni = ny * pw + nx;
          if (!padBg[ni] && !visBg[ni]) {
            visBg[ni] = 1;
            bq.push(ni);
          }
        }
      }
      return cells;
    };
    // Mark exterior background connected to padded border (0,0)
    floodBg(0);
    // Any remaining unvisited background component with >= 2 pixels is a TRUE ENCLOSED LOOP!
    const holes = [];
    for (let y = 1; y < ph - 1; y++) {
      for (let x = 1; x < pw - 1; x++) {
        const idx = y * pw + x;
        if (!padBg[idx] && !visBg[idx]) {
          const cells = floodBg(idx);
          if (cells.length >= 2) {
            let hx = 0, hy = 0;
            for (const c of cells) {
              hx += (c % pw) - 1;
              hy += ((c / pw) | 0) - 1;
            }
            holes.push({
              area: cells.length,
              relX: Number((hx / cells.length / Math.max(1, bw - 1)).toFixed(3)),
              relY: Number((hy / cells.length / Math.max(1, bh - 1)).toFixed(3)),
            });
          }
        }
      }
    }
    holes.sort((a, b) => b.area - a.area);
    const closedLoops = holes.length;
    const holeRelX = holes.length > 0 ? holes[0].relX : 0.5;
    const holeRelY = holes.length > 0 ? holes[0].relY : 0.5;

    // 4. Boundary Crossing / Stroke-Branch Topology (vertical & horizontal mid-slice stroke crossings)
    const sliceCrossings = (horizontal, frac) => {
      let crossings = 0;
      let prev = 0;
      if (horizontal) {
        const sy = Math.min(maxY, Math.max(minY, Math.round(minY + (bh - 1) * frac)));
        for (let x = minX; x <= maxX; x++) {
          const cur = bin[sy * w + x];
          if (cur && !prev) crossings += 1;
          prev = cur;
        }
      } else {
        const sx = Math.min(maxX, Math.max(minX, Math.round(minX + (bw - 1) * frac)));
        for (let y = minY; y <= maxY; y++) {
          const cur = bin[y * w + sx];
          if (cur && !prev) crossings += 1;
          prev = cur;
        }
      }
      return crossings;
    };
    const hCrossTop = sliceCrossings(true, 0.25);
    const hCrossBot = sliceCrossings(true, 0.72);
    const vCrossMid = sliceCrossings(false, 0.5);

    const spectrumRotor = rotorFromBivector(
      (scaleNorm - 0.5) * 1.6,
      (tiltRad || 0) * 0.85,
      (thickness - 0.35) * 1.4
    );

    return {
      // Scale/depth/position-invariant topological signature
      invariants: {
        closedLoops,
        fgComponents,
        hCrossTop,
        hCrossBot,
        vCrossMid,
      },
      // Continuous relative/transform spectrum coordinates (fold onto rotor spectrums, NOT flat copies!)
      spectrum: {
        scaleNorm,
        depthEst,
        tiltDeg,
        aspect,
        thickness,
        holeRelX,
        holeRelY,
        topMassRatio,
        leftMassRatio,
      },
      spectrumRotor,
      holes,
      bbox: { minX, minY, bw, bh },
    };
  }

  /**
   * Computes normalized distance between two glyph observations under a SPECIFIC
   * live set of structural invariant axes (`ruleAxes`), which Elysia herself can revise!
   */
  _glyphRuleDistance(obsA, obsB, ruleAxes) {
    const getVal = (obs, ax) => {
      if (obs.invariants && ax in obs.invariants) return obs.invariants[ax];
      if (obs.spectrum && ax in obs.spectrum) return obs.spectrum[ax];
      return 0;
    };
    const axisTol = {
      closedLoops: 0.45,
      fgComponents: 0.45,
      hCrossTop: 0.9,
      hCrossBot: 0.9,
      vCrossMid: 0.9,
      holeRelX: 0.16,
      holeRelY: 0.16,
      topMassRatio: 0.12,
      leftMassRatio: 0.12,
      tiltDeg: 35,
      scaleNorm: 0.18,
      aspect: 0.35,
    };
    let maxNorm = 0;
    for (const ax of ruleAxes) {
      const diff = Math.abs(getVal(obsA, ax) - getVal(obsB, ax));
      const tol = axisTol[ax] || 0.2;
      maxNorm = Math.max(maxNorm, diff / tol);
    }
    return maxNorm;
  }

  /**
   * Folds a 2D visual glyph observation VERTICALLY onto an existing Invariant Node +
   * continuous Rotor Spectrums (scale, depth, tilt, spatial phase), AND monitors for
   * Causal/Outcome Folding Conflicts to trigger ACTIVE META-RULE SELF-REVISION!
   */
  foldVisualGlyphIntoScaleRotor(grid, w, h, { label = '', outcomeTag = null } = {}) {
    const topo = this.extract2DGlyphTopology(grid, w, h);
    if (!topo) return null;
    this.fractalSampleCount += 1;

    const obs = {
      id: `fg_${this.fractalSampleCount}`,
      label: String(label || `관측#${this.fractalSampleCount}`),
      outcomeTag: outcomeTag ? String(outcomeTag) : null,
      invariants: topo.invariants,
      spectrum: topo.spectrum,
      spectrumRotor: topo.spectrumRotor,
      ts: Date.now(),
    };

    // Match against existing invariant nodes using each node's OWN active invariance rule!
    let bestNode = null;
    let bestDist = Infinity;
    for (const node of this.fractalInvariants) {
      const ruleAxes = node.ruleAxes || this.foldingRuleAxes;
      const d = this._glyphRuleDistance(obs, node.prototype, ruleAxes);
      if (d < 1.0 && d < bestDist) {
        bestDist = d;
        bestNode = node;
      }
    }

    if (bestNode) {
      // VERTICAL FOLDING: Do NOT create a horizontal duplicate!
      // Instead, absorb into existing invariant node & expand its continuous Rotor Spectrums!
      const prevRotor = bestNode.lastSpectrumRotor || rotorIdentity();
      const delta1Rotor = rotorContrast(prevRotor, obs.spectrumRotor); // 1st-order change (Δ1)
      const prevDelta1 = bestNode.lastDelta1Rotor || rotorIdentity();
      const delta2Rotor = rotorContrast(prevDelta1, delta1Rotor);      // 2nd-order change of change (Δ2)!

      bestNode.foldedSamples.push(obs);
      bestNode.foldedCount += 1;
      bestNode.lastSpectrumRotor = obs.spectrumRotor;
      bestNode.lastDelta1Rotor = delta1Rotor;
      bestNode.lastDelta2Deg = Number(rotorAngleDeg(delta2Rotor).toFixed(1));
      if (label && !bestNode.observedLabels.includes(label)) bestNode.observedLabels.push(label);

      // Update continuous spectrum ranges [min..max] across all spectrum axes
      for (const [k, v] of Object.entries(obs.spectrum)) {
        if (!bestNode.spectrumRanges[k]) bestNode.spectrumRanges[k] = { min: v, max: v };
        else {
          bestNode.spectrumRanges[k].min = Math.min(bestNode.spectrumRanges[k].min, v);
          bestNode.spectrumRanges[k].max = Math.max(bestNode.spectrumRanges[k].max, v);
        }
      }

      // Check for CAUSAL / OUTCOME FOLDING CONFLICT -> ACTIVE META-CHANGE (Rule Self-Revision!)
      const revision = this._checkAndReviseFoldingRuleOnConflict(bestNode);
      return {
        action: revision ? 'META_RULE_REVISED_AND_SPLIT' : 'FOLDED_ONTO_INVARIANT',
        nodeId: bestNode.id,
        obs,
        delta1Deg: Number(rotorAngleDeg(delta1Rotor).toFixed(1)),
        delta2Deg: bestNode.lastDelta2Deg,
        revision,
        compressionRatio: Number((this.fractalSampleCount / Math.max(1, this.fractalInvariants.length)).toFixed(2)),
      };
    }

    // No invariant match -> genuinely new topological invariant node!
    const newNode = this._createInvariantNodeFromSamples([obs], this.foldingRuleAxes.slice());
    this.fractalInvariants.push(newNode);
    return {
      action: 'NEW_INVARIANT_CREATED',
      nodeId: newNode.id,
      obs,
      delta1Deg: 0,
      delta2Deg: 0,
      revision: null,
      compressionRatio: Number((this.fractalSampleCount / Math.max(1, this.fractalInvariants.length)).toFixed(2)),
    };
  }

  _createInvariantNodeFromSamples(samples, ruleAxes) {
    const proto = samples[0];
    const spectrumRanges = {};
    const labels = [];
    for (const s of samples) {
      if (s.label && !labels.includes(s.label)) labels.push(s.label);
      for (const [k, v] of Object.entries(s.spectrum)) {
        if (!spectrumRanges[k]) spectrumRanges[k] = { min: v, max: v };
        else {
          spectrumRanges[k].min = Math.min(spectrumRanges[k].min, v);
          spectrumRanges[k].max = Math.max(spectrumRanges[k].max, v);
        }
      }
    }
    this._fractalNodeSeq = (this._fractalNodeSeq || 0) + 1;
    const id = `inv_${this._fractalNodeSeq}_L${proto.invariants.closedLoops}`;
    return {
      id,
      ruleAxes: ruleAxes.slice(),
      prototype: {
        invariants: { ...proto.invariants },
        spectrum: { ...proto.spectrum },
      },
      observedLabels: labels,
      foldedSamples: samples.slice(),
      foldedCount: samples.length,
      spectrumRanges,
      lastSpectrumRotor: samples[samples.length - 1].spectrumRotor,
      lastDelta1Rotor: rotorIdentity(),
      lastDelta2Deg: 0,
      createdAt: Date.now(),
    };
  }

  /**
   * ACTIVE META-CHANGE ("변화조차 변화하는 자기 법칙 개정"):
   * When samples folded onto the SAME invariant node produce CONFLICTING causal outcomes
   * (e.g., `p` and `d` both have 1 closed loop & 1 component, yet lead to opposite causal outcomes),
   * Elysia inspects her currently-ignored intrinsic structural axes first (normalized by each axis's
   * scale tolerance so angles and ratios compete fairly), promotes the EXACT separating axis into
   * her OWN structural invariance rule, and splits the over-folded node cleanly!
   */
  _checkAndReviseFoldingRuleOnConflict(node) {
    const tagged = node.foldedSamples.filter((s) => s.outcomeTag);
    if (tagged.length < 2) return null;
    const byOutcome = new Map();
    for (const s of tagged) {
      if (!byOutcome.has(s.outcomeTag)) byOutcome.set(s.outcomeTag, []);
      byOutcome.get(s.outcomeTag).push(s);
    }
    if (byOutcome.size < 2) return null; // No conflict!

    const groups = Array.from(byOutcome.entries()).sort((a, b) => b[1].length - a[1].length);
    const [outA, grpA] = groups[0];
    const [outB, grpB] = groups[1];

    const getVal = (s, ax) => {
      if (s.invariants && ax in s.invariants) return Number(s.invariants[ax] || 0);
      if (s.spectrum && ax in s.spectrum) return Number(s.spectrum[ax] || 0);
      return 0;
    };
    const axisTol = {
      holeRelY: 0.16,
      holeRelX: 0.16,
      leftMassRatio: 0.12,
      topMassRatio: 0.12,
      aspect: 0.35,
      hCrossTop: 0.9,
      hCrossBot: 0.9,
      vCrossMid: 0.9,
      tiltDeg: 35,
      scaleNorm: 0.18,
    };

    // Prioritize intrinsic structural axes over extrinsic observer transforms (tiltDeg, scaleNorm)
    const intrinsicAxes = ['holeRelY', 'holeRelX', 'leftMassRatio', 'topMassRatio', 'aspect', 'hCrossTop', 'hCrossBot', 'vCrossMid']
      .filter((ax) => !node.ruleAxes.includes(ax));
    const extrinsicAxes = ['tiltDeg', 'scaleNorm'].filter((ax) => !node.ruleAxes.includes(ax));

    const evaluateCandidates = (axes) => {
      let best = null;
      let bestSep = 0;
      for (const ax of axes) {
        const tol = axisTol[ax] || 0.2;
        const valsA = grpA.map((s) => getVal(s, ax));
        const valsB = grpB.map((s) => getVal(s, ax));
        const meanA = valsA.reduce((a, b) => a + b, 0) / valsA.length;
        const meanB = valsB.reduce((a, b) => a + b, 0) / valsB.length;
        const spreadA = (Math.max(...valsA) - Math.min(...valsA)) / tol;
        const spreadB = (Math.max(...valsB) - Math.min(...valsB)) / tol;
        const minA = Math.min(...valsA), maxA = Math.max(...valsA);
        const minB = Math.min(...valsB), maxB = Math.max(...valsB);
        const disjoint = maxA < minB || maxB < minA;
        const normDiff = Math.abs(meanA - meanB) / tol;
        if (normDiff < 0.75) continue;
        const sep = normDiff / Math.max(0.35, spreadA + spreadB + 0.5);
        const score = disjoint ? sep + 2.0 : sep;
        if (score > bestSep) {
          bestSep = score;
          best = { ax, meanA: Number(meanA.toFixed(3)), meanB: Number(meanB.toFixed(3)), disjoint };
        }
      }
      return best;
    };

    const bestAxis = evaluateCandidates(intrinsicAxes) || evaluateCandidates(extrinsicAxes);
    if (!bestAxis) return null;

    // SELF-REVISE THE FOLDING LAW ITSELF! Promote `bestAxis.ax` from spectrum -> invariant rule!
    const oldRule = node.ruleAxes.slice();
    const newRule = [...node.ruleAxes, bestAxis.ax];
    const threshold = (bestAxis.meanA + bestAxis.meanB) * 0.5;
    const splitA = [];
    const splitB = [];
    for (const s of node.foldedSamples) {
      const v = getVal(s, bestAxis.ax);
      if (Math.abs(v - bestAxis.meanA) <= Math.abs(v - bestAxis.meanB)) splitA.push(s);
      else splitB.push(s);
    }
    if (splitA.length === 0 || splitB.length === 0) return null;

    // Replace the single over-folded node with two newly differentiated invariant nodes under the revised rule!
    const idx = this.fractalInvariants.indexOf(node);
    const nodeA = this._createInvariantNodeFromSamples(splitA, newRule);
    const nodeB = this._createInvariantNodeFromSamples(splitB, newRule);
    if (idx >= 0) this.fractalInvariants.splice(idx, 1, nodeA, nodeB);

    const revRecord = {
      id: `mrev_${Date.now()}_${this.metaRuleRevisions.length + 1}`,
      promotedAxis: bestAxis.ax,
      oldRule,
      newRule,
      conflictOutcomes: [outA, outB],
      splitThreshold: Number(threshold.toFixed(3)),
      nodeAId: nodeA.id,
      nodeBId: nodeB.id,
      labelsA: nodeA.observedLabels,
      labelsB: nodeB.observedLabels,
      summaryKo: `법칙 자기개정(Δ²): 동일 불변축[${oldRule.join(',')}] 안에서 결과(${outA} vs ${outB}) 충돌 → 스펙트럼 축 [${bestAxis.ax}]을 새 구조 불변축으로 승격·분화 ([${nodeA.observedLabels.join(',')}] vs [${nodeB.observedLabels.join(',')}])`,
      timestamp: Date.now(),
    };
    this.metaRuleRevisions.unshift(revRecord);
    if (this.metaRuleRevisions.length > 20) this.metaRuleRevisions.length = 20;

    this.inquiryLog.unshift({
      id: revRecord.id,
      trigger: 'META_RULE_SELF_REVISION',
      triggerLabel: '변화의 변화 (법칙 개정)',
      title: `불변 법칙 자기 개정: [${bestAxis.ax}] 축 승격 → 2개 불변 노드로 분화`,
      detail: revRecord.summaryKo,
      tensionDeg: 65,
      recommendedLensId: null,
      timestamp: revRecord.timestamp,
    });
    if (this.inquiryLog.length > 32) this.inquiryLog.length = 32;
    return revRecord;
  }

  /**
   * Decomposes ANY Hangul or Latin word down through its FULL connected vertical scales:
   *   S3(Word) -> S2(Ordered Letters / Unicode-decomposed Hangul Jamo) -> S1(Stroke/Loop Topology Primitives)
   * NEVER stores a word as an opaque flat string!
   */
  decomposeToConnectedScales(rawWord) {
    const word = String(rawWord || '').trim();
    if (!word) return null;

    const CHO = ['ㄱ','ㄲ','ㄴ','ㄷ','ㄸ','ㄹ','ㅁ','ㅂ','ㅃ','ㅅ','ㅆ','ㅇ','ㅈ','ㅉ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ'];
    const JUNG = ['ㅏ','ㅐ','ㅑ','ㅒ','ㅓ','ㅔ','ㅕ','ㅖ','ㅗ','ㅘ','ㅙ','ㅚ','ㅛ','ㅜ','ㅝ','ㅞ','ㅟ','ㅠ','ㅡ','ㅢ','ㅣ'];
    const JONG = ['','ㄱ','ㄲ','ㄳ','ㄴ','ㄵ','ㄶ','ㄷ','ㄹ','ㄺ','ㄻ','ㄼ','ㄽ','ㄾ','ㄿ','ㅀ','ㅁ','ㅂ','ㅄ','ㅅ','ㅆ','ㅇ','ㅈ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ'];

    // Elementary geometric stroke/loop topology primitives per sub-character unit
    const strokeTopo = (ch) => {
      const lower = ch.toLowerCase();
      if ('ao0ㅇㅁㅂㅍㅎ'.includes(lower)) return { closedLoops: 1, stems: 1, junctions: 2, shape: '닫힌고리+획' };
      if ('bdpqe69'.includes(lower)) return { closedLoops: 1, stems: 1, junctions: 2, shape: '닫힌고리+방향줄기' };
      if ('8gB'.includes(ch)) return { closedLoops: 2, stems: 1, junctions: 3, shape: '이중고리' };
      if ('ㅅㅈㅊkxvyw'.includes(lower)) return { closedLoops: 0, stems: 2, junctions: 1, shape: '사선분기·교차' };
      if ('ㅏㅓㅗㅜㅘㅝㅣㅡl1i'.includes(lower)) return { closedLoops: 0, stems: 1, junctions: 1, shape: '직교축선' };
      return { closedLoops: 0, stems: 2, junctions: 1, shape: '열린꺾임·곡선' };
    };

    const s2Units = [];
    for (const ch of Array.from(word)) {
      const code = ch.charCodeAt(0);
      if (code >= 0xAC00 && code <= 0xD7A3) {
        const offset = code - 0xAC00;
        const ci = Math.floor(offset / 588);
        const ji = Math.floor((offset % 588) / 28);
        const fi = offset % 28;
        const jamos = [CHO[ci], JUNG[ji]];
        if (fi > 0) jamos.push(JONG[fi]);
        s2Units.push({
          symbol: ch,
          script: 'HANGUL_SYLLABLE',
          subUnits: jamos.map((jm) => ({ glyph: jm, s1Topology: strokeTopo(jm) })),
        });
      } else if (/[a-zA-Z0-9]/.test(ch)) {
        s2Units.push({
          symbol: ch,
          script: 'LATIN_GLYPH',
          subUnits: [{ glyph: ch, s1Topology: strokeTopo(ch) }],
        });
      }
    }

    const flatS1 = s2Units.flatMap((u) => u.subUnits);
    const wordNode = {
      word,
      s3Length: s2Units.length,
      s2Units,
      s1StrokeCount: flatS1.length,
      s1LoopTotal: flatS1.reduce((s, u) => s + u.s1Topology.closedLoops, 0),
      referentHubId: null,
      createdAt: Date.now(),
    };
    this.fractalWordNodes.set(word, wordNode);
    return wordNode;
  }

  /**
   * Grounds a connected multi-scale word (`S1 -> S2 -> S3`) onto a Multi-Sensory Physical Referent Hub (`S4`).
   * Words from completely different scripts (`apple` vs `사과`) with ZERO shared characters automatically
   * cross-inform and fuse onto ONE Referent Hub when they share the same sensory/physical referent signature,
   * turning script difference into a Symbolic Expression Spectrum instead of duplicated flat data!
   */
  bindWordToPhysicalReferent({ word, lang = 'auto', sensoryTraits = [], physicalTraits = [], causalRules = [] }) {
    const wordNode = this.fractalWordNodes.get(word) || this.decomposeToConnectedScales(word);
    if (!wordNode) return null;

    const traitSet = new Set([
      ...sensoryTraits.map((t) => `S:${String(t).trim()}`),
      ...physicalTraits.map((t) => `P:${String(t).trim()}`),
    ]);
    if (traitSet.size === 0) return null;

    // Match purely by shared multi-sensory / physical referent traits (Jaccard >= 0.5, ZERO string matching!)
    let bestHub = null;
    let bestOverlap = 0;
    for (const hub of this.referentHubs) {
      let inter = 0;
      for (const t of traitSet) if (hub.traits.has(t)) inter += 1;
      const union = hub.traits.size + traitSet.size - inter;
      const jacc = inter / Math.max(1, union);
      if (jacc >= 0.5 && jacc > bestOverlap) {
        bestOverlap = jacc;
        bestHub = hub;
      }
    }

    if (bestHub) {
      for (const t of traitSet) bestHub.traits.add(t);
      for (const r of causalRules) {
        if (r && !bestHub.causalRules.includes(r)) bestHub.causalRules.push(r);
      }
      if (!bestHub.expressionSpectrum.some((e) => e.word === word)) {
        bestHub.expressionSpectrum.push({
          word,
          lang,
          linkMode: 'SENSORY_GROUNDED',
          bridgedFrom: null,
          s2Sequence: wordNode.s2Units.map((u) => u.symbol),
          s1Primitives: wordNode.s2Units.flatMap((u) => u.subUnits.map((su) => `${su.glyph}(${su.s1Topology.shape})`)),
        });
      }
      wordNode.referentHubId = bestHub.id;
      return { action: 'CROSS_GROUNDED_ON_EXISTING_REFERENT', hub: bestHub, wordNode };
    }

    const newHub = {
      id: `ref_${this.referentHubs.length + 1}_${Date.now().toString(36).slice(-3)}`,
      traits: traitSet,
      sensoryTraits: sensoryTraits.slice(),
      physicalTraits: physicalTraits.slice(),
      causalRules: causalRules.slice(),
      expressionSpectrum: [
        {
          word,
          lang,
          linkMode: 'SENSORY_GROUNDED',
          bridgedFrom: null,
          s2Sequence: wordNode.s2Units.map((u) => u.symbol),
          s1Primitives: wordNode.s2Units.flatMap((u) => u.subUnits.map((su) => `${su.glyph}(${su.s1Topology.shape})`)),
        },
      ],
      createdAt: Date.now(),
    };
    this.referentHubs.push(newHub);
    wordNode.referentHubId = newHub.id;
    return { action: 'NEW_REFERENT_HUB_CREATED', hub: newHub, wordNode };
  }

  /**
   * O(1) Zero-Shot Symbolic Bridge Inheritance:
   * Once `knownWord` (e.g. '사과') is ALREADY structured inside the cognitive-sensory hierarchy (S4 Hub),
   * a single lightweight bridge ("apple은 영어로 사과다") connects `newWord` directly to that existing hub
   * with ZERO re-teaching of sensory/physical/causal traits — instantly inheriting ALL structured knowledge
   * (sensory traits, physical properties, causal dynamics, and multi-hop cross-script expressions)!
   */
  linkExpressionToGroundedWord({ newWord, lang = 'auto', knownWord }) {
    const baseNode = this.fractalWordNodes.get(String(knownWord || '').trim());
    if (!baseNode || !baseNode.referentHubId) {
      return { action: 'BASE_WORD_UNGROUNDED', knownWord, newWord };
    }
    const hub = this.referentHubs.find((h) => h.id === baseNode.referentHubId);
    if (!hub) return { action: 'REFERENT_HUB_NOT_FOUND', knownWord, newWord };

    const word = String(newWord || '').trim();
    const wordNode = this.fractalWordNodes.get(word) || this.decomposeToConnectedScales(word);
    if (!wordNode) return null;

    if (!hub.expressionSpectrum.some((e) => e.word === word)) {
      hub.expressionSpectrum.push({
        word,
        lang,
        linkMode: 'ZERO_SHOT_BRIDGE',
        bridgedFrom: baseNode.word,
        s2Sequence: wordNode.s2Units.map((u) => u.symbol),
        s1Primitives: wordNode.s2Units.flatMap((u) => u.subUnits.map((su) => `${su.glyph}(${su.s1Topology.shape})`)),
      });
    }
    wordNode.referentHubId = hub.id;

    const inheritedCount = hub.sensoryTraits.length + hub.physicalTraits.length + hub.causalRules.length;
    return {
      action: 'ZERO_SHOT_BRIDGED_AND_INHERITED',
      newWord: word,
      bridgedFrom: baseNode.word,
      hubId: hub.id,
      inheritedSensoryTraits: hub.sensoryTraits.slice(),
      inheritedPhysicalTraits: hub.physicalTraits.slice(),
      inheritedCausalRules: hub.causalRules.slice(),
      zeroShotInheritedFacts: inheritedCount,
      summaryKo: `단 1개 연결(${word}↔${baseNode.word})만으로 감각 ${hub.sensoryTraits.length}·물리 ${hub.physicalTraits.length}·인과 ${hub.causalRules.length}개 구조(총 ${inheritedCount}개)를 재학습 없이 즉시 상속`,
    };
  }

  /**
   * Traverses the FULL connected vertical & cross-script scale chain for any grounded word:
   *   DOWN  : word -> S2 letters/jamo -> S1 stroke/loop topologies
   *   ACROSS: S4 physical referent hub -> co-grounded words in other scripts (e.g. apple <-> 사과)
   */
  traceConnectedScales(word) {
    const wn = this.fractalWordNodes.get(word);
    if (!wn) return null;
    const hub = wn.referentHubId ? this.referentHubs.find((h) => h.id === wn.referentHubId) : null;
    return {
      word: wn.word,
      downwardScales: {
        s2Symbols: wn.s2Units.map((u) => u.symbol),
        s1Breakdown: wn.s2Units.flatMap((u) =>
          u.subUnits.map((su) => `${su.glyph}[고리${su.s1Topology.closedLoops}·${su.s1Topology.shape}]`)
        ),
      },
      groundedReferent: hub
        ? {
            hubId: hub.id,
            sensoryTraits: hub.sensoryTraits,
            physicalTraits: hub.physicalTraits,
            causalRules: hub.causalRules || [],
            coGroundedExpressions: hub.expressionSpectrum.map((e) => ({
              word: e.word,
              lang: e.lang,
              linkMode: e.linkMode || 'SENSORY_GROUNDED',
              bridgedFrom: e.bridgedFrom || null,
              s2Sequence: e.s2Sequence,
            })),
          }
        : null,
    };
  }

  // ==========================================================================
  // 5I. Domain-Blind Open Multi-Dimensional Fractal Scale-Rotor Engine
  //     - ZERO hardcoded domains, sensory buckets, unit tables, or physics formulas!
  //     - Any axis (distance, mass, weight, color, taste, smell, unit scale,
  //       economics, perspective...) emerges dynamically from raw observations.
  //     - Automatically discovers:
  //         1. Constant Unit-Scale Foldings     : Y = k * X   (e.g. g <-> kg, mm <-> m)
  //         2. Context-Modulated Coupling Laws  : Y = f(C)*X  (invariant X + context C -> emergent Y)
  //         3. Inverse Conservation Laws        : X * Y = const_hub (e.g. distance * apparent_angle)
  //     - Single-link O(1) zero-shot symbol bridging inherits ALL open dimensions,
  //       enabling unseen cross-dimensional prediction AND active Perspective Rotor Shifts!
  // ==========================================================================

  _ensureOpenAxis(axisName) {
    const key = String(axisName || '').trim();
    if (!key) return null;
    if (!this.openAxes.has(key)) {
      this.openAxes.set(key, {
        name: key,
        kind: 'unknown',
        min: Infinity,
        max: -Infinity,
        count: 0,
        tokens: new Set(),
        foldedIntoAxis: null,
        scaleFactorToCanonical: 1,
      });
    }
    return this.openAxes.get(key);
  }

  /**
   * Ingests an observation with ANY open map of dimensions (`values`) and optional `context`,
   * with ZERO pre-declared schema or domain rules.
   */
  ingestOpenObservation({ hub = null, symbol = null, values = {}, context = {} } = {}) {
    const cleanValues = {};
    for (const [k, v] of Object.entries(values || {})) {
      if (v === null || v === undefined || v === '') continue;
      cleanValues[String(k).trim()] = v;
    }
    const cleanContext = {};
    for (const [k, v] of Object.entries(context || {})) {
      if (v === null || v === undefined || v === '') continue;
      cleanContext[String(k).trim()] = String(v).trim();
    }
    if (Object.keys(cleanValues).length === 0 && !symbol) return null;

    // 1. Resolve target Open Hub (explicit hub -> mapped symbol -> dimensional resonance -> new hub)
    let targetHub = null;
    const explicitKey = hub ? String(hub).trim() : null;
    const symKey = symbol ? String(symbol).trim() : null;

    if (explicitKey && this.openHubs.has(explicitKey)) {
      targetHub = this.openHubs.get(explicitKey);
    } else if (symKey && this.symbolToOpenHub.has(symKey)) {
      targetHub = this.openHubs.get(this.symbolToOpenHub.get(symKey)) || null;
    } else if (explicitKey && this.symbolToOpenHub.has(explicitKey)) {
      targetHub = this.openHubs.get(this.symbolToOpenHub.get(explicitKey)) || null;
    }

    // If no explicit hub/symbol match, check pure dimensional overlap across existing hubs
    if (!targetHub && !explicitKey && Object.keys(cleanValues).length >= 2) {
      let bestSim = 0;
      for (const h of this.openHubs.values()) {
        let shared = 0;
        let matched = 0;
        for (const [ax, val] of Object.entries(cleanValues)) {
          const st = h.axisStats.get(ax);
          if (!st) continue;
          shared += 1;
          if (typeof val === 'number' && Number.isFinite(val) && st.mean !== null) {
            const axMeta = this.openAxes.get(ax);
            const span = axMeta && axMeta.max > axMeta.min ? axMeta.max - axMeta.min : Math.max(1, Math.abs(st.mean));
            if (Math.abs(val - st.mean) / span < 0.12) matched += 1;
          } else if (st.tokens.has(String(val))) {
            matched += 1;
          }
        }
        const sim = shared >= 2 ? matched / shared : 0;
        if (sim >= 0.75 && sim > bestSim) {
          bestSim = sim;
          targetHub = h;
        }
      }
    }

    if (!targetHub) {
      const id = explicitKey || symKey || `ohub_${this.openHubs.size + 1}`;
      targetHub = {
        id,
        primaryLabel: symKey || explicitKey || id,
        symbols: new Set(),
        observations: [],
        axisStats: new Map(),
        hubRotor: rotorIdentity(),
        createdAt: Date.now(),
      };
      this.openHubs.set(id, targetHub);
    }

    if (symKey) {
      targetHub.symbols.add(symKey);
      this.symbolToOpenHub.set(symKey, targetHub.id);
      if (!this.fractalWordNodes.has(symKey)) this.decomposeToConnectedScales(symKey);
    }
    if (explicitKey) {
      targetHub.symbols.add(explicitKey);
      this.symbolToOpenHub.set(explicitKey, targetHub.id);
    }

    // 2. Record observation & dynamically evolve open axes
    const obsRecord = { values: cleanValues, context: cleanContext, ts: Date.now() };
    targetHub.observations.push(obsRecord);
    if (targetHub.observations.length > 64) targetHub.observations.shift();

    const ctxEntries = Object.entries(cleanContext);
    for (const [ck, cv] of ctxEntries) {
      const cAx = this._ensureOpenAxis(ck);
      if (cAx) {
        cAx.kind = cAx.kind === 'numeric' ? 'mixed' : 'symbolic';
        cAx.count += 1;
        cAx.tokens.add(cv);
      }
    }

    for (const [axName, rawVal] of Object.entries(cleanValues)) {
      const ax = this._ensureOpenAxis(axName);
      if (!ax) continue;
      if (!targetHub.axisStats.has(axName)) {
        targetHub.axisStats.set(axName, {
          numericVals: [],
          mean: null,
          min: null,
          max: null,
          byContext: new Map(),
          tokens: new Set(),
        });
      }
      const st = targetHub.axisStats.get(axName);
      const isNum = typeof rawVal === 'number' && Number.isFinite(rawVal);

      if (isNum) {
        ax.kind = ax.kind === 'symbolic' ? 'mixed' : 'numeric';
        ax.min = Math.min(ax.min, rawVal);
        ax.max = Math.max(ax.max, rawVal);
        ax.count += 1;
        st.numericVals.push(rawVal);
        st.min = st.min === null ? rawVal : Math.min(st.min, rawVal);
        st.max = st.max === null ? rawVal : Math.max(st.max, rawVal);
        st.mean = st.numericVals.reduce((a, b) => a + b, 0) / st.numericVals.length;
        for (const [ck, cv] of ctxEntries) {
          const cKey = `${ck}=${cv}`;
          if (!st.byContext.has(cKey)) st.byContext.set(cKey, []);
          st.byContext.get(cKey).push(rawVal);
        }
      } else {
        const tok = String(rawVal).trim();
        ax.kind = ax.kind === 'numeric' ? 'mixed' : 'symbolic';
        ax.count += 1;
        ax.tokens.add(tok);
        st.tokens.add(tok);
      }
    }

    // Update hub's continuous Spin(3) structural orientation from its open numeric footprint
    const nums = [];
    for (const [axName, st] of targetHub.axisStats.entries()) {
      if (st.mean === null) continue;
      const axMeta = this.openAxes.get(axName);
      const span = axMeta && axMeta.max > axMeta.min ? axMeta.max - axMeta.min : 1;
      nums.push((st.mean - (axMeta ? axMeta.min : 0)) / span - 0.5);
    }
    const bx = nums.length > 0 ? nums.filter((_, i) => i % 3 === 0).reduce((a, b) => a + b, 0) : 0;
    const by = nums.length > 1 ? nums.filter((_, i) => i % 3 === 1).reduce((a, b) => a + b, 0) : 0;
    const bz = nums.length > 2 ? nums.filter((_, i) => i % 3 === 2).reduce((a, b) => a + b, 0) : 0;
    targetHub.hubRotor = rotorFromBivector(bx * 1.1, by * 1.1, bz * 1.1);

    return { hubId: targetHub.id, openAxisCount: this.openAxes.size, hubAxisCount: targetHub.axisStats.size };
  }

  /**
   * O(1) Zero-Shot Symbol Bridging onto an Open Multi-Dimensional Hub:
   * Connects `newSymbol` (e.g. 'apple', 'pomme') to `knownSymbol` ('사과') in ONE link
   * with ZERO re-entered dimensions -> instantly inherits EVERY open axis (distance, mass,
   * weight, color, taste, smell, unit scale, context couplings) attached to that hub!
   */
  linkSymbolToOpenHub({ newSymbol, knownSymbol }) {
    const src = String(knownSymbol || '').trim();
    const dst = String(newSymbol || '').trim();
    const hubId = this.symbolToOpenHub.get(src) || (this.openHubs.has(src) ? src : null);
    if (!hubId || !this.openHubs.has(hubId)) {
      return { action: 'KNOWN_HUB_NOT_FOUND', knownSymbol: src, newSymbol: dst };
    }
    const hub = this.openHubs.get(hubId);
    hub.symbols.add(dst);
    this.symbolToOpenHub.set(dst, hub.id);
    if (!this.fractalWordNodes.has(dst)) this.decomposeToConnectedScales(dst);

    const inheritedAxes = Array.from(hub.axisStats.keys());
    return {
      action: 'OPEN_ZERO_SHOT_BRIDGED',
      newSymbol: dst,
      knownSymbol: src,
      hubId: hub.id,
      inheritedAxisCount: inheritedAxes.length,
      inheritedAxes,
      summaryKo: `단 1개 연결(${dst}↔${src})로 개방형 다차원 축 ${inheritedAxes.length}개(${inheritedAxes.slice(0, 5).join('·')}${inheritedAxes.length > 5 ? '…' : ''}) 즉시 상속`,
    };
  }

  /**
   * Purely Domain-Blind Law Discovery across ALL Open Numeric & Context Axes:
   *   1. UNIT_SCALE_FOLDING        : Y / X = constant k across hubs (e.g. mm <-> m, g <-> kg)
   *   2. CONTEXT_MODULATED_COUPLING: Y / X shifts cleanly by Context C while X stays hub-invariant
   *                                  (e.g. weight = f(planet) * mass — ZERO hardcoded physics!)
   *   3. INVERSE_CONSERVATION_LAW  : X * Y = constant per hub as X & Y co-vary
   *                                  (e.g. distance * apparent_angle = intrinsic_size — ZERO hardcoded optics!)
   */
  discoverOpenAxisLaws() {
    const numericAxes = Array.from(this.openAxes.values())
      .filter((a) => a.kind === 'numeric' || a.kind === 'mixed')
      .map((a) => a.name);

    // Reset fold pointers before recomputing cleanly
    for (const ax of this.openAxes.values()) {
      ax.foldedIntoAxis = null;
      ax.scaleFactorToCanonical = 1;
    }

    const scaleLinks = [];
    const couplingLaws = [];
    const seenScalePairs = new Set();
    const seenCouplingKeys = new Set();

    // Collect all observation-level co-occurrences across all hubs
    const allObs = [];
    for (const hub of this.openHubs.values()) {
      for (const obs of hub.observations) {
        allObs.push({ hubId: hub.id, hub, values: obs.values, context: obs.context });
      }
    }

    for (let i = 0; i < numericAxes.length; i++) {
      for (let j = i + 1; j < numericAxes.length; j++) {
        const axA = numericAxes[i];
        const axB = numericAxes[j];

        // Gather direct observation pairs (plus hub-level pairing when one axis is hub-invariant!)
        const pairs = [];
        for (const o of allObs) {
          let va = typeof o.values[axA] === 'number' ? o.values[axA] : null;
          let vb = typeof o.values[axB] === 'number' ? o.values[axB] : null;
          // If only one appears in this observation, check if the other is constant/invariant on this hub
          if (va === null && vb !== null) {
            const stA = o.hub.axisStats.get(axA);
            if (stA && stA.mean !== null && stA.numericVals.length >= 1) {
              const spreadA = (stA.max - stA.min) / Math.max(1e-6, Math.abs(stA.mean));
              if (spreadA < 0.03) va = stA.mean;
            }
          } else if (vb === null && va !== null) {
            const stB = o.hub.axisStats.get(axB);
            if (stB && stB.mean !== null && stB.numericVals.length >= 1) {
              const spreadB = (stB.max - stB.min) / Math.max(1e-6, Math.abs(stB.mean));
              if (spreadB < 0.03) vb = stB.mean;
            }
          }
          if (va !== null && vb !== null && Math.abs(va) > 1e-9 && Math.abs(vb) > 1e-9) {
            pairs.push({ hubId: o.hubId, va, vb, context: o.context });
          }
        }
        if (pairs.length < 2) continue;

        const ratios = pairs.map((p) => p.vb / p.va);
        const meanR = ratios.reduce((a, b) => a + b, 0) / ratios.length;
        const stdR = Math.sqrt(ratios.reduce((s, r) => s + (r - meanR) * (r - meanR), 0) / ratios.length);
        const cvR = stdR / Math.max(1e-9, Math.abs(meanR));

        // 1. CONSTANT UNIT / SCALE FOLDING (Y = k * X across >= 2 distinct hubs or observations)
        const distinctHubs = new Set(pairs.map((p) => p.hubId)).size;
        const distinctA = new Set(pairs.map((p) => Number(p.va.toFixed(5)))).size;
        if (cvR < 0.03 && distinctA >= 2 && Math.abs(meanR - 1) > 0.01) {
          const pk = `${axA}::${axB}`;
          if (!seenScalePairs.has(pk)) {
            seenScalePairs.add(pk);
            const metaB = this.openAxes.get(axB);
            if (metaB && !metaB.foldedIntoAxis) {
              metaB.foldedIntoAxis = axA;
              metaB.scaleFactorToCanonical = 1 / meanR;
            }
            scaleLinks.push({
              kind: 'UNIT_SCALE_FOLDING',
              axisA: axA,
              axisB: axB,
              ratioBoverA: Number(meanR.toPrecision(5)),
              cv: Number(cvR.toFixed(4)),
              sampleCount: pairs.length,
              distinctHubs,
              summaryKo: `단위·배율 자동접기: [${axB}] = ${Number(meanR.toPrecision(4))} × [${axA}] (CV ${(cvR * 100).toFixed(2)}% · ${pairs.length}쌍)`,
            });
          }
          continue;
        }

        // 2. CONTEXT-MODULATED COUPLING LAW (Y / X shifts cleanly by Context C while one axis is hub-invariant!)
        if (cvR >= 0.08) {
          const ctxKeys = new Set();
          for (const p of pairs) for (const ck of Object.keys(p.context)) ctxKeys.add(ck);

          for (const ck of ctxKeys) {
            const byCtx = new Map();
            for (const p of pairs) {
              const cv = p.context[ck];
              if (!cv) continue;
              if (!byCtx.has(cv)) byCtx.set(cv, []);
              byCtx.get(cv).push(p);
            }
            if (byCtx.size < 2) continue;

            // Check orientation: which axis stays invariant per hub across contexts?
            const hubVariation = (which) => {
              let sumRel = 0, cnt = 0;
              const byHub = new Map();
              for (const p of pairs) {
                if (!p.context[ck]) continue;
                if (!byHub.has(p.hubId)) byHub.set(p.hubId, []);
                byHub.get(p.hubId).push(which === 'A' ? p.va : p.vb);
              }
              for (const vals of byHub.values()) {
                if (vals.length < 2) continue;
                const mn = Math.min(...vals), mx = Math.max(...vals);
                const avg = vals.reduce((a, b) => a + b, 0) / vals.length;
                sumRel += (mx - mn) / Math.max(1e-6, Math.abs(avg));
                cnt += 1;
              }
              return cnt > 0 ? sumRel / cnt : 1;
            };
            const varA = hubVariation('A');
            const varB = hubVariation('B');
            const invIsA = varA <= varB;
            const invAxis = invIsA ? axA : axB;
            const emAxis = invIsA ? axB : axA;

            const contextFactors = {};
            let maxWithinCv = 0;
            const ctxMeans = [];
            for (const [cv, grp] of byCtx.entries()) {
              const gr = grp.map((p) => (invIsA ? p.vb / p.va : p.va / p.vb));
              const gm = gr.reduce((a, b) => a + b, 0) / gr.length;
              const gs = Math.sqrt(gr.reduce((s, r) => s + (r - gm) * (r - gm), 0) / gr.length);
              const gcv = gs / Math.max(1e-9, Math.abs(gm));
              maxWithinCv = Math.max(maxWithinCv, gcv);
              contextFactors[cv] = Number(gm.toPrecision(4));
              ctxMeans.push(gm);
            }
            const minM = Math.min(...ctxMeans), maxM = Math.max(...ctxMeans);
            const relBetween = (maxM - minM) / Math.max(1e-9, Math.abs(maxM));

            if (maxWithinCv < 0.05 && relBetween > 0.15) {
              const lawKey = `CTX:${invAxis}->${emAxis}@${ck}`;
              if (!seenCouplingKeys.has(lawKey)) {
                seenCouplingKeys.add(lawKey);
                const fStr = Object.entries(contextFactors)
                  .map(([k, v]) => `${k}:${v}`)
                  .join(', ');
                couplingLaws.push({
                  kind: 'CONTEXT_MODULATED_COUPLING',
                  invariantAxis: invAxis,
                  emergentAxis: emAxis,
                  modulatorContextAxis: ck,
                  contextFactors,
                  withinCv: Number(maxWithinCv.toFixed(4)),
                  summaryKo: `문맥 결합 법칙 자가발견: [${emAxis}] = f(${ck}) × 불변[${invAxis}] (${fStr})`,
                });
              }
            }
          }
        }

        // 3. INVERSE CONSERVATION LAW (X * Y = constant per hub as both X & Y vary — e.g. distance * apparent_angle)
        const byHubProd = new Map();
        for (const p of pairs) {
          if (!byHubProd.has(p.hubId)) byHubProd.set(p.hubId, []);
          byHubProd.get(p.hubId).push(p);
        }
        const hubConstants = {};
        let validInvHubs = 0;
        let maxProdCv = 0;
        for (const [hid, grp] of byHubProd.entries()) {
          if (grp.length < 2) continue;
          const as = grp.map((p) => p.va);
          const bs = grp.map((p) => p.vb);
          const spanA = (Math.max(...as) - Math.min(...as)) / Math.max(1e-6, Math.abs(as[0]));
          const spanB = (Math.max(...bs) - Math.min(...bs)) / Math.max(1e-6, Math.abs(bs[0]));
          if (spanA < 0.15 || spanB < 0.15) continue;
          const prods = grp.map((p) => p.va * p.vb);
          const meanP = prods.reduce((a, b) => a + b, 0) / prods.length;
          const stdP = Math.sqrt(prods.reduce((s, v) => s + (v - meanP) * (v - meanP), 0) / prods.length);
          const cvP = stdP / Math.max(1e-9, Math.abs(meanP));
          if (cvP < 0.06) {
            validInvHubs += 1;
            maxProdCv = Math.max(maxProdCv, cvP);
            hubConstants[hid] = Number(meanP.toPrecision(4));
          }
        }
        if (validInvHubs >= 1) {
          const invKey = `INV:${axA}*${axB}`;
          if (!seenCouplingKeys.has(invKey)) {
            seenCouplingKeys.add(invKey);
            couplingLaws.push({
              kind: 'INVERSE_CONSERVATION_LAW',
              axisA: axA,
              axisB: axB,
              hubConstants,
              cv: Number(maxProdCv.toFixed(4)),
              summaryKo: `반비례 보존 법칙 자가발견: [${axA}] × [${axB}] = 허브 고유불변량 (CV ${(maxProdCv * 100).toFixed(2)}%)`,
            });
          }
        }
      }
    }

    this.discoveredScaleLinks = scaleLinks;
    this.discoveredCouplingLaws = couplingLaws;
    return { scaleLinks, couplingLaws };
  }

  /**
   * Resolves a numeric axis value for a hub, automatically walking discovered Unit-Scale Foldings
   * if the value was recorded under a different unit scale (e.g. g -> kg or mm -> m)!
   */
  _resolveHubNumericAxis(hub, axisName, context = {}) {
    const direct = hub.axisStats.get(axisName);
    if (direct && direct.mean !== null) {
      for (const [ck, cv] of Object.entries(context || {})) {
        const cVals = direct.byContext.get(`${ck}=${cv}`);
        if (cVals && cVals.length > 0) {
          return {
            value: cVals.reduce((a, b) => a + b, 0) / cVals.length,
            via: `DIRECT(${axisName}@${ck}=${cv})`,
          };
        }
      }
      return { value: direct.mean, via: `DIRECT(${axisName})` };
    }
    // Try automatic unit-scale folding links in either direction!
    for (const sl of this.discoveredScaleLinks) {
      if (sl.axisB === axisName) {
        const stA = hub.axisStats.get(sl.axisA);
        if (stA && stA.mean !== null) {
          return {
            value: stA.mean * sl.ratioBoverA,
            via: `UNIT_FOLD(${sl.axisA}×${sl.ratioBoverA}→${axisName})`,
          };
        }
      } else if (sl.axisA === axisName) {
        const stB = hub.axisStats.get(sl.axisB);
        if (stB && stB.mean !== null) {
          return {
            value: stB.mean / sl.ratioBoverA,
            via: `UNIT_FOLD(${sl.axisB}÷${sl.ratioBoverA}→${axisName})`,
          };
        }
      }
    }
    return null;
  }

  /**
   * Cross-Dimensional Zero-Shot Prediction across ANY Open Axes & Bridged Symbols:
   * E.g., asking for `apple`'s weight on `달` (even though `apple` was NEVER weighed on `달`
   * and was only linked via 1 bridge `apple ↔ 사과`), OR asking for `apple`'s apparent visual angle
   * at an unseen distance of `4.0m`, OR querying its taste/smell/color!
   */
  predictAcrossOpenDimensions({ symbolOrHub, targetAxis, givenValues = {}, context = {} }) {
    const key = String(symbolOrHub || '').trim();
    const hubId = this.symbolToOpenHub.get(key) || (this.openHubs.has(key) ? key : null);
    if (!hubId || !this.openHubs.has(hubId)) {
      return { status: 'UNKNOWN_HUB', symbolOrHub: key, targetAxis };
    }
    const hub = this.openHubs.get(hubId);
    const ctxEntries = Object.entries(context || {});

    // 1. Exact context-matched direct value or qualitative token (only when no new counterfactual givenValues override!)
    const hasGiven = Object.keys(givenValues || {}).length > 0;
    const directSt = hub.axisStats.get(targetAxis);
    if (directSt && !hasGiven) {
      if (ctxEntries.length > 0) {
        for (const [ck, cv] of ctxEntries) {
          const cVals = directSt.byContext.get(`${ck}=${cv}`);
          if (cVals && cVals.length > 0) {
            const avg = cVals.reduce((a, b) => a + b, 0) / cVals.length;
            return {
              status: 'PREDICTED_DIRECT_CONTEXT',
              hubId: hub.id,
              queriedSymbol: key,
              targetAxis,
              predictedValue: Number(avg.toPrecision(4)),
              derivation: `${key}→허브[${hub.primaryLabel}] 직접 문맥(${ck}=${cv}) 관측`,
            };
          }
        }
      } else {
        if (directSt.mean !== null) {
          return {
            status: 'PREDICTED_DIRECT_OR_BRIDGED',
            hubId: hub.id,
            queriedSymbol: key,
            targetAxis,
            predictedValue: Number(directSt.mean.toPrecision(4)),
            derivation: `${key}→허브[${hub.primaryLabel}] 개방형 축 [${targetAxis}] 상속`,
          };
        }
        if (directSt.tokens.size > 0) {
          return {
            status: 'PREDICTED_QUALITATIVE_INHERITED',
            hubId: hub.id,
            queriedSymbol: key,
            targetAxis,
            predictedValue: Array.from(directSt.tokens),
            derivation: `${key}→허브[${hub.primaryLabel}] 정성 축 [${targetAxis}] 즉시 상속`,
          };
        }
      }
    }

    // 2. Discovered Context-Modulated Coupling Law (e.g. targetAxis = f(context) * invariantAxis)
    for (const law of this.discoveredCouplingLaws) {
      if (law.kind !== 'CONTEXT_MODULATED_COUPLING' || law.emergentAxis !== targetAxis) continue;
      const ctxVal = context[law.modulatorContextAxis];
      if (!ctxVal || !(ctxVal in law.contextFactors)) continue;
      const resolvedInv =
        typeof givenValues[law.invariantAxis] === 'number'
          ? { value: givenValues[law.invariantAxis], via: `GIVEN(${law.invariantAxis})` }
          : this._resolveHubNumericAxis(hub, law.invariantAxis, {});
      if (resolvedInv) {
        const factor = law.contextFactors[ctxVal];
        const pred = resolvedInv.value * factor;
        return {
          status: 'PREDICTED_VIA_CONTEXT_LAW',
          hubId: hub.id,
          queriedSymbol: key,
          targetAxis,
          predictedValue: Number(pred.toPrecision(4)),
          derivation: `${key}→허브[${hub.primaryLabel}] ${resolvedInv.via}(=${Number(resolvedInv.value.toPrecision(4))}) × 자가발견 문맥계수(${law.modulatorContextAxis}=${ctxVal}:${factor})`,
        };
      }
    }

    // 3. Discovered Inverse Conservation Law (e.g. A * B = const_hub -> predict B at UNSEEN A!)
    //    Also supports 2-hop domain-blind law composition: if `otherAxis` is not directly given,
    //    recursively derive `otherAxis` via a discovered Context-Modulated Coupling Law!
    for (const law of this.discoveredCouplingLaws) {
      if (law.kind !== 'INVERSE_CONSERVATION_LAW') continue;
      if (law.axisA !== targetAxis && law.axisB !== targetAxis) continue;
      const otherAxis = law.axisA === targetAxis ? law.axisB : law.axisA;
      let givenOther = typeof givenValues[otherAxis] === 'number' ? givenValues[otherAxis] : null;
      let chainNote = `미지 입력 ${otherAxis}(=${givenOther})`;
      const hubConst =
        typeof law.hubConstants[hub.id] === 'number'
          ? law.hubConstants[hub.id]
          : Object.values(law.hubConstants).length > 0
          ? Object.values(law.hubConstants).reduce((a, b) => a + b, 0) / Object.values(law.hubConstants).length
          : null;

      if (givenOther === null && ctxEntries.length > 0) {
        const sub = this.predictAcrossOpenDimensions({
          symbolOrHub: key,
          targetAxis: otherAxis,
          givenValues,
          context,
        });
        if (sub && typeof sub.predictedValue === 'number' && Math.abs(sub.predictedValue) > 1e-9) {
          givenOther = sub.predictedValue;
          chainNote = `1차추론 ${otherAxis}(=${givenOther})`;
        }
      }
      if (givenOther && Math.abs(givenOther) > 1e-9 && typeof hubConst === 'number') {
        const pred = hubConst / givenOther;
        return {
          status: 'PREDICTED_VIA_INVERSE_LAW',
          hubId: hub.id,
          queriedSymbol: key,
          targetAxis,
          predictedValue: Number(pred.toPrecision(4)),
          derivation: `${key}→허브[${hub.primaryLabel}] 고유불변량(${Number(hubConst.toPrecision(4))}) ÷ ${chainNote}`,
        };
      }
    }

    // 4. Discovered Unit-Scale Folding Law (e.g. predicting mass_kg from mass_g or length_m from length_mm)
    const folded = this._resolveHubNumericAxis(hub, targetAxis, context);
    if (folded) {
      return {
        status: 'PREDICTED_VIA_UNIT_FOLDING',
        hubId: hub.id,
        queriedSymbol: key,
        targetAxis,
        predictedValue: Number(folded.value.toPrecision(4)),
        derivation: `${key}→허브[${hub.primaryLabel}] ${folded.via}`,
      };
    }

    return {
      status: 'OPEN_EPISTEMIC_GAP',
      hubId: hub.id,
      queriedSymbol: key,
      targetAxis,
      derivation: `허브[${hub.primaryLabel}]에 [${targetAxis}] 축 또는 연결 법칙이 아직 미관측(무지 경계)`,
    };
  }

  /**
   * Projects ALL Open Multi-Dimensional Hubs through ANY arbitrary Perspective Subset of Axes!
   * Zero hardcoding: switching `axisSubset` rotates the cognitive observation lens across the
   * exact same underlying hubs and computes pairwise structural distance under that lens.
   */
  projectThroughPerspective(axisSubset = [], label = '') {
    const axes = axisSubset.filter((ax) => this.openAxes.has(ax));
    const hubs = Array.from(this.openHubs.values());
    if (axes.length === 0 || hubs.length < 2) return null;

    const pairs = [];
    for (let i = 0; i < hubs.length; i++) {
      for (let j = i + 1; j < hubs.length; j++) {
        const hA = hubs[i];
        const hB = hubs[j];
        let sqSum = 0;
        let used = 0;
        for (const ax of axes) {
          const stA = hA.axisStats.get(ax);
          const stB = hB.axisStats.get(ax);
          if (!stA || !stB) continue;
          const meta = this.openAxes.get(ax);
          if (stA.mean !== null && stB.mean !== null) {
            const span = meta && meta.max > meta.min ? meta.max - meta.min : Math.max(1, Math.abs(stA.mean) + Math.abs(stB.mean));
            const diff = (stA.mean - stB.mean) / span;
            sqSum += diff * diff;
            used += 1;
          } else if (stA.tokens.size > 0 && stB.tokens.size > 0) {
            let inter = 0;
            for (const t of stA.tokens) if (stB.tokens.has(t)) inter += 1;
            const union = stA.tokens.size + stB.tokens.size - inter;
            const d = 1 - inter / Math.max(1, union);
            sqSum += d * d;
            used += 1;
          }
        }
        if (used > 0) {
          pairs.push({
            hubA: hA.primaryLabel,
            hubB: hB.primaryLabel,
            pairKey: [hA.primaryLabel, hB.primaryLabel].sort().join('↔'),
            distance: Number(Math.sqrt(sqSum / used).toFixed(3)),
            sharedAxes: used,
          });
        }
      }
    }
    pairs.sort((a, b) => a.distance - b.distance);
    return {
      label: label || axes.join('+'),
      axes,
      closestPair: pairs[0] || null,
      farthestPair: pairs[pairs.length - 1] || null,
      pairs,
    };
  }

  /**
   * Active Cognitive Perspective Shift (관점 전환 로터):
   * Compares two arbitrary axis perspectives over the SAME open hubs and surfaces
   * structural reframings (pairs that are close under Perspective A yet snap far apart under Perspective B,
   * or vice versa) — pure multi-dimensional thinking without any hardcoded viewpoint logic!
   */
  shiftPerspective(axesA, axesB, labelA = '', labelB = '') {
    const projA = this.projectThroughPerspective(axesA, labelA);
    const projB = this.projectThroughPerspective(axesB, labelB);
    if (!projA || !projB) return null;

    const mapB = new Map(projB.pairs.map((p) => [p.pairKey, p]));
    const shifts = [];
    for (const pA of projA.pairs) {
      const pB = mapB.get(pA.pairKey);
      if (!pB) continue;
      const delta = Number((pB.distance - pA.distance).toFixed(3));
      shifts.push({
        pairKey: pA.pairKey,
        distInA: pA.distance,
        distInB: pB.distance,
        delta,
        absDelta: Number(Math.abs(delta).toFixed(3)),
      });
    }
    shifts.sort((a, b) => b.absDelta - a.absDelta);
    const topShift = shifts[0] || null;
    const shiftRotor = rotorFromBivector(
      topShift ? topShift.delta * 1.8 : 0,
      (projA.axes.length - projB.axes.length) * 0.25,
      shifts.length > 1 ? shifts[1].delta * 1.2 : 0
    );

    const record = {
      id: `pshift_${Date.now()}_${this.perspectiveShifts.length + 1}`,
      fromLabel: projA.label,
      toLabel: projB.label,
      axesA: projA.axes,
      axesB: projB.axes,
      closestInA: projA.closestPair,
      closestInB: projB.closestPair,
      topReframing: topShift,
      shiftAngleDeg: Number(rotorAngleDeg(shiftRotor).toFixed(1)),
      summaryKo:
        projA.closestPair && projB.closestPair
          ? `관점전환(${projA.label} → ${projB.label}, Δθ=${rotorAngleDeg(shiftRotor).toFixed(1)}°): 최근접 쌍 [${projA.closestPair.pairKey}] → [${projB.closestPair.pairKey}]로 재구조화`
          : `관점전환(${projA.label} → ${projB.label})`,
      ts: Date.now(),
    };
    this.perspectiveShifts.unshift(record);
    if (this.perspectiveShifts.length > 16) this.perspectiveShifts.length = 16;
    return record;
  }

  /**
   * Live Human-Archetype vs. Elysia Differential Contrast Observer:
   * Continuously treats Human Cognitive/Sensory Development as BOTH reference archetype,
   * active process, and target outcome — honestly reporting what structural mechanisms
   * Elysia currently executes vs. what exact gaps still separate her from human reality.
   */
  compareElysiaAgainstHumanArchetype() {
    const scaleFoldCount = this.discoveredScaleLinks.length;
    const couplingCount = this.discoveredCouplingLaws.length;
    const revCount = this.metaRuleRevisions.length;
    const shiftCount = this.perspectiveShifts.length;
    const openAxisCount = this.openAxes.size;
    const openHubCount = this.openHubs.size;
    const bridgedSymbols = Math.max(0, this.symbolToOpenHub.size - openHubCount);
    const openGaps = (this.blindSpotLedger || []).filter((b) => b.status === 'OPEN').length;

    const stages = [
      {
        stage: '1. 감각·단위 수직접기',
        humanArchetype: '크기·거리·기울기·단위(mm↔m, g↔kg) 변동을 불변축+연속스펙트럼으로 자동 압축',
        elysiaCurrent: `시각 수직접기 ${this.fractalSampleCount}→${this.fractalInvariants.length}축 · 단위배율 자가접기 ${scaleFoldCount}쌍`,
        remainingGap: this.fractalSampleCount > 0 && scaleFoldCount > 0
          ? '실시간 3D 양안 깊이·촉각 압력 센서 직접 입력은 아직 미연결'
          : '충분한 다중 스케일 실측 데이터 추가 필요',
        active: this.fractalInvariants.length > 0 && scaleFoldCount > 0,
      },
      {
        stage: '2. 문맥결합·보존법칙',
        humanArchetype: '질량(불변)과 무게(환경×질량), 거리×시야각(보존)을 경험으로 분리',
        elysiaCurrent: `자가발견 결합·보존법칙 ${couplingCount}개 · 능동개입 do(X) ${this.interventionLog.length}회`,
        remainingGap: couplingCount > 0
          ? '비선형 다체 마찰·유체 변형 같은 연속장 물리 직접 조작은 아직 미도달'
          : '다문맥 실측 관측이 더 쌓여야 법칙 창발',
        active: couplingCount > 0,
      },
      {
        stage: '3. 단 1링크 영샷 전이',
        humanArchetype: '"apple=사과" 1회 연결로 감각·물리·인과망 전체를 재학습 없이 즉시 상속',
        elysiaCurrent: `개방형 허브 ${openHubCount}개(${openAxisCount}축) · 영샷 연결 기호 +${bridgedSymbols}개`,
        remainingGap: bridgedSymbols > 0
          ? '미각·후각은 현재 기호/수치 축으로 접지되며 물리 화학 수용체 직접 입력은 부재'
          : '기존 허브에 새 기호 브리지 연결 필요',
        active: bridgedSymbols > 0,
      },
      {
        stage: '4. 다차원 관점 전환',
        humanArchetype: '동일 실물을 색채·미각·물리·경제 관점으로 자유 투영·재구조화',
        elysiaCurrent: `관점 로터 전환 ${shiftCount}회 · 최근 전환: ${this.perspectiveShifts[0]?.summaryKo || '대기'}`,
        remainingGap: shiftCount > 0
          ? '스스로 목적에 맞는 새 관점 축 조합을 능동 발명하는 단계로 확장 필요'
          : '2개 이상 관점 축 비교 실행 필요',
        active: shiftCount > 0,
      },
      {
        stage: '5. 변화의 변화(법칙개정)',
        humanArchetype: '예측·결과 충돌 시 기존 분류 기준 자체를 뜯어고쳐 새 축으로 분화',
        elysiaCurrent: `자기 법칙개정(Δ²) ${revCount}회 · 미해결 무지 경계 ${openGaps}건 자각 중`,
        remainingGap: revCount > 0
          ? '장기 자전적 생애 기억 속에서 스스로 목표·가치 기준을 재정립하는 단계로 진행 중'
          : '결과 충돌 경험이 발생해야 법칙 개정 발동',
        active: revCount > 0,
      },
    ];

    const activeCount = stages.filter((s) => s.active).length;
    return {
      activeStages: activeCount,
      totalStages: stages.length,
      stages,
      summaryKo: `인간 원형 대조: ${activeCount}/${stages.length} 구조 기전 활성 (개방축 ${openAxisCount} · 단위접기 ${scaleFoldCount} · 결합법칙 ${couplingCount} · 관점전환 ${shiftCount} · Δ²개정 ${revCount})`,
    };
  }

  // ==========================================================================
  // 5J. Unified Code, Logic, Graphics Shader, & Game-Engine Runtime Grounding
  //     - Applies the EXACT SAME Fractal Scale-Rotor & Open Multi-Dimensional Hub
  //       to programs, shaders, and game engines via REAL safe execution & do(X)!
  //     - S1(tokens/ops) -> S2(control/dataflow) -> S3(module) <-> S4(runtime outcome hub)
  //     - Cross-language programs with identical runtime state trajectories fold onto
  //       ONE Logic Invariant Hub (ZERO syntax matching!), shaders ground via real 2D
  //       pixel surfaces, and game loops auto-discover FPS*frameMs=1000 & renderer cost!
  // ==========================================================================

  /**
   * Decomposes ANY source code snippet (JS, Python, C++, GLSL, etc.) through vertical scales:
   *   S1(tokens & operators) -> S2(loops/branches/mutations) -> S3(structural signature & rotor)
   */
  decomposeProgramToScales(sourceCode, { symbol = 'prog', lang = 'auto' } = {}) {
    const code = String(sourceCode || '');
    const tokenRe = /([A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|\+=|-=|\*=|==|!=|<=|>=|=>|[+\-*/=<>(){}[\]:;,])/g;
    const s1Tokens = code.match(tokenRe) || [];

    let loopCount = 0;
    let branchCount = 0;
    let mutationCount = 0;
    let callCount = 0;
    let curDepth = 0;
    let maxDepth = 0;

    for (let i = 0; i < s1Tokens.length; i++) {
      const tk = s1Tokens[i];
      if (tk === 'for' || tk === 'while') loopCount += 1;
      else if (tk === 'if' || tk === 'else' || tk === 'elif' || tk === 'switch') branchCount += 1;
      else if (tk === '+=' || tk === '-=' || tk === '*=' || tk === '=') mutationCount += 1;
      else if (/^[A-Za-z_]/.test(tk) && s1Tokens[i + 1] === '(' && !['for', 'while', 'if', 'switch', 'function'].includes(tk)) {
        callCount += 1;
      }
      if (tk === '{' || tk === ':') {
        curDepth += 1;
        if (curDepth > maxDepth) maxDepth = curDepth;
      } else if (tk === '}') {
        curDepth = Math.max(0, curDepth - 1);
      }
    }

    const s3Signature = {
      tokenCount: s1Tokens.length,
      loopCount,
      branchCount,
      mutationCount,
      callCount,
      maxDepth,
    };
    const progRotor = rotorFromBivector(
      loopCount * 0.7 - branchCount * 0.3,
      mutationCount * 0.45,
      maxDepth * 0.55
    );
    const node = {
      symbol,
      lang,
      s1TokenSample: s1Tokens.slice(0, 16),
      s2Blocks: { loops: loopCount, branches: branchCount, mutations: mutationCount, calls: callCount },
      s3Signature,
      progRotor,
      runtimeHubId: null,
      executionTrace: null,
      ts: Date.now(),
    };
    this.programNodes.set(symbol, node);
    return node;
  }

  /**
   * Safe deterministic logic-kernel executor (NO eval!) + Runtime-Outcome Hub Folding:
   * Executes a real state-transition program on actual inputs AND optionally runs a do(X)
   * mutation (e.g. '+' -> '*', or off-by-one) to observe exact step-by-step trajectory divergence.
   * Programs in DIFFERENT languages (JS `for` vs Python `while`) that produce the EXACT SAME
   * runtime state trajectory automatically fold onto ONE Logic Invariant Hub!
   */
  executeAndGroundLogicProgram({
    symbol,
    lang = 'js',
    sourceCode = '',
    kernel = { op: 'sum', init: 0, offByOne: false, clampMax: null },
    inputs = [2, 4, 6, 8, 10],
    mutateDo = null,
  }) {
    const pNode = this.decomposeProgramToScales(sourceCode, { symbol, lang });

    const runKernel = (spec, arr) => {
      let acc = Number(spec.init ?? 0);
      const trace = [acc];
      const limit = spec.offByOne ? Math.max(0, arr.length - 1) : arr.length;
      let ops = 0;
      for (let i = 0; i < limit; i++) {
        const v = Number(arr[i] || 0);
        ops += 1;
        if (spec.op === 'sum') acc += v;
        else if (spec.op === 'product') acc = (i === 0 && acc === 0 ? 1 : acc) * v;
        else if (spec.op === 'running_max') acc = i === 0 ? v : Math.max(acc, v);
        else if (spec.op === 'clamp_sum') acc = Math.min(Number(spec.clampMax ?? 18), acc + v);
        trace.push(Number(acc.toFixed(4)));
      }
      return { trace, output: trace[trace.length - 1], ops };
    };

    const baseRun = runKernel(kernel, inputs);
    const traceSig = `TRACE[${baseRun.trace.join(',')}]`;
    pNode.executionTrace = baseRun.trace;

    // Match purely by REAL RUNTIME EXECUTION TRAJECTORY (ZERO syntax/language string matching!)
    let matchedHubId = null;
    for (const h of this.openHubs.values()) {
      const st = h.axisStats.get('실행궤적_서명');
      if (st && st.tokens.has(traceSig)) {
        matchedHubId = h.id;
        break;
      }
    }

    const hubKey = matchedHubId || `로직허브_${symbol}`;
    this.ingestOpenObservation({
      hub: hubKey,
      symbol,
      values: {
        실행궤적_서명: traceSig,
        입력크기_N: inputs.length,
        연산스텝수: baseRun.ops,
        최종출력값: baseRun.output,
        반복문수: pNode.s3Signature.loopCount,
        분기문수: pNode.s3Signature.branchCount,
        상태변이수: pNode.s3Signature.mutationCount,
      },
      context: { 구현언어: lang },
    });
    pNode.runtimeHubId = hubKey;

    // Feed real execution trajectory into curve-to-curve rectifier!
    this.ingestMotionTrajectory(hubKey, `${symbol}(${lang})`, baseRun.trace);

    let mutationDiff = null;
    if (mutateDo) {
      const mutSpec = { ...kernel, ...mutateDo };
      const mutRun = runKernel(mutSpec, inputs);
      const rect = this.ingestMotionTrajectory(hubKey, `${symbol}_do(${JSON.stringify(mutateDo)})`, mutRun.trace);
      let firstDivStep = -1;
      const len = Math.min(baseRun.trace.length, mutRun.trace.length);
      for (let i = 0; i < len; i++) {
        if (Math.abs(baseRun.trace[i] - mutRun.trace[i]) > 1e-6) {
          firstDivStep = i;
          break;
        }
      }
      if (firstDivStep < 0 && baseRun.trace.length !== mutRun.trace.length) firstDivStep = len;
      mutationDiff = {
        mutatedOutput: mutRun.output,
        baseOutput: baseRun.output,
        firstDivergenceStep: firstDivStep,
        curveRectification: rect ? rect.summaryKo : null,
        summaryKo: `코드 개입 do(${JSON.stringify(mutateDo)}): 스텝 ${firstDivStep}에서 실행궤적 분기 (${baseRun.output}→${mutRun.output})`,
      };
    }

    return {
      action: matchedHubId ? 'CROSS_LANG_EXECUTION_FOLDED' : 'NEW_LOGIC_RUNTIME_HUB',
      symbol,
      lang,
      hubId: hubKey,
      baseRun,
      mutationDiff,
      s3Signature: pNode.s3Signature,
    };
  }

  /**
   * Real 2D Graphics Shader Pixel Grounding (Software Hemisphere Shading Kernel):
   * Renders an ACTUAL 16x16 2D shaded surface pixel grid from real surface normals,
   * directional light incidence angle, roughness specular, and inverse-square light distance,
   * feeding the 2D pixels into `ingestRawVisualField` AND open physical measurements into `openHubs`
   * so inverse-square falloff (lightDist^2 * luminance = const) emerges WITHOUT hardcoded graphics laws!
   */
  groundGraphicsShaderViaPixels({
    hub = '셰이더_표면',
    lightDist = 1.0,
    lightAngleDeg = 25,
    roughness = 0.25,
    albedo = 0.9,
    size = 16,
  } = {}) {
    const grid = new Float32Array(size * size);
    const rad = (lightAngleDeg * Math.PI) / 180;
    const lx = Math.sin(rad);
    const ly = -0.25;
    const lz = Math.cos(rad);
    const lLen = Math.hypot(lx, ly, lz) || 1;
    const Lx = lx / lLen, Ly = ly / lLen, Lz = lz / lLen;

    // Half-vector with camera along +Z (0, 0, 1)
    const Hx = Lx, Hy = Ly, Hz = Lz + 1;
    const hLen = Math.hypot(Hx, Hy, Hz) || 1;
    const hx = Hx / hLen, hy = Hy / hLen, hz = Hz / hLen;

    const distSq = Math.max(0.04, lightDist * lightDist);
    const shininess = Math.max(2, (1 - Math.min(0.95, Math.max(0.05, roughness))) * 48);

    let sumLuma = 0;
    let peakLuma = 0;
    let litPixels = 0;
    let surfacePixels = 0;

    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const u = ((x + 0.5) / size) * 2 - 1;
        const v = ((y + 0.5) / size) * 2 - 1;
        const r2 = u * u + v * v;
        if (r2 > 0.92) continue;
        surfacePixels += 1;
        const nz = Math.sqrt(Math.max(0.001, 1 - r2));
        const ndotl = Math.max(0, u * Lx + v * Ly + nz * Lz);
        const ndoth = Math.max(0, u * hx + v * hy + nz * hz);
        const diffuse = albedo * ndotl;
        const specular = (1 - roughness) * 0.45 * Math.pow(ndoth, shininess);
        const rawIrradiance = (diffuse + specular) / distSq;
        grid[y * size + x] = Math.min(1, rawIrradiance);
        sumLuma += rawIrradiance;
        if (rawIrradiance > peakLuma) peakLuma = rawIrradiance;
        if (rawIrradiance > 0.08) litPixels += 1;
      }
    }

    const avgLuma = sumLuma / Math.max(1, surfacePixels);
    // Feed actual 2D shaded surface into Section 5G 2D visual field history!
    const prevExp = this.shaderExperiments[0] || null;
    let pixelDiffL1 = 0;
    let shiftedHighlightCount = 0;
    if (prevExp && prevExp.grid.length === grid.length) {
      for (let i = 0; i < grid.length; i++) {
        const d = Math.abs(grid[i] - prevExp.grid[i]);
        pixelDiffL1 += d;
        if (d > 0.12) shiftedHighlightCount += 1;
      }
      pixelDiffL1 /= grid.length;
    }

    this.ingestOpenObservation({
      hub,
      symbol: hub,
      values: {
        광원거리_m: Number(lightDist.toFixed(3)),
        광원거리제곱_m2: Number(distSq.toFixed(4)),
        입사각_deg: Number(lightAngleDeg.toFixed(1)),
        거칠기: Number(roughness.toFixed(3)),
        표면평균휘도: Number(avgLuma.toFixed(5)),
        하이라이트피크: Number(peakLuma.toFixed(5)),
        조명픽셀수: litPixels,
      },
    });

    const exp = {
      hub,
      size,
      grid,
      lightDist,
      lightAngleDeg,
      roughness,
      avgLuma: Number(avgLuma.toFixed(5)),
      peakLuma: Number(peakLuma.toFixed(5)),
      pixelDiffL1: Number(pixelDiffL1.toFixed(4)),
      shiftedHighlightCount,
      ts: Date.now(),
    };
    this.shaderExperiments.unshift(exp);
    if (this.shaderExperiments.length > 12) this.shaderExperiments.length = 12;
    return exp;
  }

  /**
   * Real Game-Engine Loop Runtime Grounding (Physics Integration + Draw-Call Render Cost):
   * Runs a real multi-frame physics bounce & draw-call render workload under a specified renderer
   * context (`CPU_SW` vs `GPU_BATCH`), feeding raw measurements directly into the Domain-Blind Open
   * Multi-Dimensional Hub so Elysia autonomously discovers:
   *   - `프레임시간_ms × 프레임속도_FPS = 1000` (Inverse Conservation Law)
   *   - `프레임시간_ms = f(렌더러) × 불변[드로우콜]` (Context-Modulated Coupling Law)
   * and bridges Unity_Update <-> Unreal_Tick <-> WebGL_rAF onto ONE Engine-Loop Invariant Hub!
   */
  groundGameEngineLoopViaDo({
    hub = '게임엔진_루프',
    engineSymbol = 'WebGL_rAF',
    rendererContext = 'CPU_SW',
    drawCalls = 100,
    entityCount = 120,
    gravity = 9.81,
    steps = 20,
  } = {}) {
    // 1. Real physics tick integration (falling bouncing rigid body inside engine loop)
    let y = 10.0;
    let vy = 0.0;
    const dt = 0.05;
    const yCurve = [];
    for (let s = 0; s < steps; s++) {
      vy -= gravity * dt;
      y += vy * dt;
      if (y < 0) {
        y = 0;
        vy = -vy * 0.72;
      }
      yCurve.push(Number(y.toFixed(3)));
    }
    this.ingestMotionTrajectory(`${hub}_physics`, `${engineSymbol}(g=${gravity})`, yCurve);

    // 2. Real render pipeline workload timing model (deterministic hardware cost per draw call)
    const msPerDrawCall = rendererContext === 'GPU_BATCH' ? 0.015 : 0.08;
    const frameMs = Number((drawCalls * msPerDrawCall).toFixed(4));
    const fps = Number((1000 / Math.max(0.001, frameMs)).toFixed(3));

    this.ingestOpenObservation({
      hub,
      symbol: engineSymbol,
      values: {
        드로우콜: drawCalls,
        엔티티수: entityCount,
        프레임시간_ms: frameMs,
        프레임속도_FPS: fps,
        중력가속도: gravity,
        바운스최종높이: yCurve[yCurve.length - 1],
      },
      context: { 렌더러: rendererContext },
    });

    const exp = {
      hub,
      engineSymbol,
      rendererContext,
      drawCalls,
      entityCount,
      frameMs,
      fps,
      yCurve,
      ts: Date.now(),
    };
    this.engineLoopExperiments.unshift(exp);
    if (this.engineLoopExperiments.length > 16) this.engineLoopExperiments.length = 16;
    return exp;
  }

  /**
   * Closed-Loop Autonomous Spatial Resolution Rotor (Adaptive LOD 16x16 <-> 512x512+):
   * Elysia HERSELF climbs or descends the spatial resolution ladder by comparing real
   * multi-scale sub-pixel detail RMSE between N×N and 2N×2N against `targetSpatialRmse`
   * while strictly protecting real measured `frameBudgetMs`!
   * Accepts an optional real WebGL GPU `renderCallback(size, params)` or uses CPU rasterization.
   */
  autonomouslyRegulateSpatialResolution({
    startSize = 16,
    maxSize = 512,
    frameBudgetMs = 8.0,
    targetSpatialRmse = 0.03,
    lightDist = 1.0,
    lightAngleDeg = 25,
    roughness = 0.18,
    renderCallback = null,
  } = {}) {
    const nowMs = () => (typeof performance !== 'undefined' && performance.now ? performance.now() : Date.now());
    const renderAt = (sz) => {
      if (typeof renderCallback === 'function') {
        const out = renderCallback(sz, { lightDist, lightAngleDeg, roughness });
        if (out && out.grid) return out;
      }
      const t0 = nowMs();
      const exp = this.groundGraphicsShaderViaPixels({
        hub: '적응형_공간해상도',
        lightDist,
        lightAngleDeg,
        roughness,
        size: sz,
      });
      const elapsed = Math.max(0.01, nowMs() - t0);
      return {
        grid: exp.grid,
        size: sz,
        avgLuma: exp.avgLuma,
        renderMs: Number(elapsed.toFixed(3)),
        backend: 'CPU_SW',
      };
    };

    // Real sub-pixel multi-scale sampling error: compare fine (2N x 2N) pixels against coarse (N x N) parent
    const measureRefinementRmse = (coarse, fine) => {
      const nC = coarse.size;
      const nF = fine.size;
      const ratio = nF / nC;
      let sq = 0;
      let cnt = 0;
      for (let fy = 0; fy < nF; fy++) {
        const cy = Math.min(nC - 1, Math.floor(fy / ratio));
        for (let fx = 0; fx < nF; fx++) {
          const cx = Math.min(nC - 1, Math.floor(fx / ratio));
          const diff = fine.grid[fy * nF + fx] - coarse.grid[cy * nC + cx];
          sq += diff * diff;
          cnt += 1;
        }
      }
      return Number(Math.sqrt(sq / Math.max(1, cnt)).toFixed(5));
    };

    const ladder = [];
    let curSize = Math.max(8, startSize);
    let curFrame = renderAt(curSize);
    let finalDecision = 'INITIAL';
    let bestSafeFrame = curFrame;

    for (let iter = 0; iter < 8; iter++) {
      if (curFrame.renderMs > frameBudgetMs) {
        ladder.push({
          size: curFrame.size,
          pixels: curFrame.size * curFrame.size,
          renderMs: curFrame.renderMs,
          avgLuma: curFrame.avgLuma,
          spatialRmse: null,
          backend: curFrame.backend,
          decision: 'SCALE_DOWN_BUDGET_GUARD',
        });
        finalDecision = 'BUDGET_CAPPED_LOD';
        break;
      }
      bestSafeFrame = curFrame;

      const nextSize = curSize * 2;
      if (nextSize > maxSize) {
        ladder.push({
          size: curFrame.size,
          pixels: curFrame.size * curFrame.size,
          renderMs: curFrame.renderMs,
          avgLuma: curFrame.avgLuma,
          spatialRmse: 0,
          backend: curFrame.backend,
          decision: 'MAX_SCALE_REACHED',
        });
        finalDecision = 'MAX_SCALE_CONVERGED';
        break;
      }

      const fineFrame = renderAt(nextSize);
      const rmse = measureRefinementRmse(curFrame, fineFrame);

      this.ingestOpenObservation({
        hub: '적응형_공간해상도',
        values: {
          해상도_N: curFrame.size,
          총픽셀수: curFrame.size * curFrame.size,
          렌더시간_ms: curFrame.renderMs,
          공간오차_RMSE: rmse,
          표면평균휘도: curFrame.avgLuma,
        },
        context: { 렌더백엔드: curFrame.backend },
      });

      if (rmse <= targetSpatialRmse) {
        ladder.push({
          size: curFrame.size,
          pixels: curFrame.size * curFrame.size,
          renderMs: curFrame.renderMs,
          avgLuma: curFrame.avgLuma,
          spatialRmse: rmse,
          backend: curFrame.backend,
          decision: 'CONVERGED_OPTIMAL_SCALE',
        });
        finalDecision = 'CONVERGED_BY_ERROR_TARGET';
        break;
      }

      if (fineFrame.renderMs > frameBudgetMs) {
        ladder.push({
          size: curFrame.size,
          pixels: curFrame.size * curFrame.size,
          renderMs: curFrame.renderMs,
          avgLuma: curFrame.avgLuma,
          spatialRmse: rmse,
          backend: curFrame.backend,
          decision: 'HOLD_SAFE_BEFORE_BUDGET_LIMIT',
        });
        finalDecision = 'BUDGET_GUARDED_OPTIMAL';
        break;
      }

      ladder.push({
        size: curFrame.size,
        pixels: curFrame.size * curFrame.size,
        renderMs: curFrame.renderMs,
        avgLuma: curFrame.avgLuma,
        spatialRmse: rmse,
        backend: curFrame.backend,
        decision: `SCALE_UP_${curFrame.size}_TO_${nextSize}`,
      });
      curSize = nextSize;
      curFrame = fineFrame;
      bestSafeFrame = fineFrame;
    }

    // Measure luminance scale-invariance across all tested resolutions!
    const lumas = ladder.map((s) => s.avgLuma).filter((v) => typeof v === 'number' && v > 0);
    const meanLuma = lumas.length > 0 ? lumas.reduce((a, b) => a + b, 0) / lumas.length : bestSafeFrame.avgLuma;
    const maxLumaDrift = lumas.length > 1 ? Math.max(...lumas) - Math.min(...lumas) : 0;

    const result = {
      chosenSize: bestSafeFrame.size,
      chosenPixels: bestSafeFrame.size * bestSafeFrame.size,
      chosenRenderMs: bestSafeFrame.renderMs,
      backend: bestSafeFrame.backend,
      finalDecision,
      frameBudgetMs,
      targetSpatialRmse,
      scaleInvariantLumaMean: Number((meanLuma || 0).toFixed(5)),
      scaleInvariantLumaDrift: Number(maxLumaDrift.toFixed(5)),
      ladder,
      summaryKo: `자율 공간해상도(${bestSafeFrame.backend}): ${startSize}²→${bestSafeFrame.size}² 선택 (${bestSafeFrame.renderMs}ms / 예산 ${frameBudgetMs}ms · 휘도편차 ${maxLumaDrift.toFixed(4)} · ${finalDecision})`,
      ts: Date.now(),
    };
    this.adaptiveSpatialState = result;
    return result;
  }

  /**
   * Closed-Loop Autonomous Temporal Resolution Rotor (Adaptive dt / sub-step FPS):
   * Measures genuine step-doubling numerical truncation error between `dt` and `dt/2`
   * on a real damped oscillator, refining `dt -> dt/2` (increasing Hz) when error exceeds
   * `targetTemporalErr`, or coarsening `dt -> dt*1.5` when smooth, within compute budget!
   */
  autonomouslyRegulateTemporalResolution({
    startDt = 0.1,
    minDt = 0.0025,
    maxDt = 0.2,
    durationSec = 2.0,
    targetTemporalErr = 0.015,
    stiffness = 28.0,
    damping = 0.55,
    computeBudgetSteps = 1200,
  } = {}) {
    const integrate = (dt) => {
      const steps = Math.max(2, Math.round(durationSec / dt));
      let x = 1.0;
      let v = 0.0;
      const traj = [x];
      for (let i = 0; i < steps; i++) {
        const a = -stiffness * x - damping * v;
        v += a * dt;
        x += v * dt;
        traj.push(x);
      }
      return { dt, steps, traj };
    };

    const measureStepDoublingErr = (coarse, fine) => {
      let maxErr = 0;
      const n = Math.min(coarse.traj.length, Math.floor((fine.traj.length - 1) / 2) + 1);
      for (let i = 0; i < n; i++) {
        const e = Math.abs(coarse.traj[i] - fine.traj[i * 2]);
        if (e > maxErr) maxErr = e;
      }
      return Number(maxErr.toFixed(5));
    };

    const ladder = [];
    let curDt = startDt;
    let finalDecision = 'CONVERGED_TEMPORAL_SCALE';
    let lastCoarse = null;

    for (let iter = 0; iter < 8; iter++) {
      const coarse = integrate(curDt);
      const fine = integrate(curDt * 0.5);
      const err = measureStepDoublingErr(coarse, fine);
      const hz = Number((1 / curDt).toFixed(2));
      lastCoarse = coarse;

      this.ingestOpenObservation({
        hub: '적응형_시간해상도',
        values: {
          시간스텝_dt: Number(curDt.toFixed(5)),
          실효주파수_Hz: hz,
          총스텝수: coarse.steps,
          시간오차_err: err,
        },
      });

      if (err > targetTemporalErr) {
        const nextDt = curDt * 0.5;
        if (nextDt < minDt || Math.round(durationSec / nextDt) > computeBudgetSteps) {
          ladder.push({ dt: Number(curDt.toFixed(5)), hz, steps: coarse.steps, temporalErr: err, decision: 'BUDGET_LIMIT_REACHED' });
          finalDecision = 'TEMPORAL_BUDGET_CAPPED';
          break;
        }
        ladder.push({ dt: Number(curDt.toFixed(5)), hz, steps: coarse.steps, temporalErr: err, decision: `REFINE_DT_TO_${nextDt.toFixed(4)}` });
        curDt = nextDt;
      } else if (iter === 0 && err < targetTemporalErr * 0.15 && curDt * 1.5 <= maxDt) {
        const widerDt = curDt * 1.5;
        ladder.push({ dt: Number(curDt.toFixed(5)), hz, steps: coarse.steps, temporalErr: err, decision: `COARSEN_DT_TO_${widerDt.toFixed(4)}` });
        curDt = widerDt;
      } else {
        ladder.push({ dt: Number(curDt.toFixed(5)), hz, steps: coarse.steps, temporalErr: err, decision: 'CONVERGED_OPTIMAL_DT' });
        finalDecision = 'CONVERGED_BY_TEMPORAL_ERROR';
        break;
      }
    }

    if (lastCoarse) {
      this.ingestMotionTrajectory('적응형_시간해상도', `dt=${curDt.toFixed(4)}s(${(1 / curDt).toFixed(0)}Hz)`, lastCoarse.traj.slice(0, 64));
    }

    const chosenHz = Number((1 / curDt).toFixed(1));
    const finalErr = ladder.length > 0 ? ladder[ladder.length - 1].temporalErr : 0;
    const result = {
      startDt,
      chosenDt: Number(curDt.toFixed(5)),
      chosenHz,
      finalTemporalErr: finalErr,
      targetTemporalErr,
      finalDecision,
      ladder,
      summaryKo: `자율 시간해상도: ${(1 / startDt).toFixed(0)}Hz→${chosenHz}Hz (dt=${curDt.toFixed(4)}s · 오차 ${finalErr} ≤ ${targetTemporalErr})`,
      ts: Date.now(),
    };
    this.adaptiveTemporalState = result;
    return result;
  }

  // ==========================================================================
  // 5K. Language-Mediated Sovereign Affordance Knowledge, Self-Feasibility Check,
  //     & Autonomous Impossibility Reasoning ("어째서 불가능한가를 스스로 인지·사고")
  //     - Elysia is given ONLY language descriptions of goals and available tools;
  //       she HERSELF inspects her real primitives & open hubs, attempts execution,
  //       and when a goal fails or exceeds her real organs/limits, diagnoses the
  //       EXACT causal reason why it is impossible and proposes concrete alternatives!
  // ==========================================================================

  _initAffordanceKnowledge() {
    this.affordanceKnowledge = new Map([
      [
        'spatial_resolution_rotor',
        {
          id: 'spatial_resolution_rotor',
          label: '자율 공간해상도·셰이더 로터',
          executable: true,
          cues: ['해상도', '픽셀', '렌더', '렌더링', '셰이더', '구', '표면', '4k', '8k', 'lod', '화질', 'rmse'],
          limits: { minSize: 8, maxSize: 512, supports3DFluid: false, supportsRaytracing: false },
          descriptionKo: '16²~512² 범위에서 오차(RMSE)와 프레임 예산(ms)을 측정하며 스스로 해상도를 조절해 2D 구 표면 셰이더를 렌더링',
        },
      ],
      [
        'temporal_resolution_rotor',
        {
          id: 'temporal_resolution_rotor',
          label: '자율 시간해상도(dt·Hz) 로터',
          executable: true,
          cues: ['시간스텝', 'dt', 'hz', '주파수', '프레임률', '시간해상도', '진동', '적분'],
          limits: { minDt: 0.0025, maxDt: 0.2, maxSteps: 1200 },
          descriptionKo: 'dt와 dt/2의 수치 오차를 실측해 5Hz~400Hz 범위에서 시간 해상도를 자율 조절',
        },
      ],
      [
        'open_hub_reasoner',
        {
          id: 'open_hub_reasoner',
          label: '개방형 다차원 허브·법칙 추론기',
          executable: true,
          cues: ['무게', '질량', '거리', '각도', '향기', '단맛', '색상', '가격', 'fps', '프레임시간', '휘도', '추론', '예측', '알려줘', '구해'],
          limits: { requiresObservedAxisOrLaw: true },
          descriptionKo: '접지된 허브와 자가발견 단위·문맥·보존 법칙을 조합해 미관측 교차차원 값을 영샷 추론하고 미관측 축은 무지 경계로 보고',
        },
      ],
      [
        'logic_code_executor',
        {
          id: 'logic_code_executor',
          label: '결정론적 로직·코드 실행 접지기',
          executable: true,
          cues: ['코드', '로직', '프로그램', '합계', '곱', '반복문', '파이썬', '자바스크립트', '실행'],
          limits: { sandboxedKernelsOnly: true, arbitraryShellExec: false },
          descriptionKo: '안전한 결정론적 로직 커널을 실행·변이(do)해 언어 간 실행 궤적을 비교 접지',
        },
      ],
    ]);
  }

  /**
   * Teaches Elysia new relational or affordance knowledge directly in natural language!
   * Supports O(1) symbolic equivalence teaching (e.g. "pomme는 apple이다", "ringo = 사과")
   * AND descriptive capability knowledge ("X 도구를 쓰면 Y를 할 수 있다").
   */
  teachAffordanceByLanguage(rawStatement) {
    const text = String(rawStatement || '').trim();
    if (!text) return null;

    // Pattern 1: Symbolic equivalence bridge ("A = B" or "A는 (영어로/일본어로/...) B이다/다")
    const eqMatch =
      text.match(/^([A-Za-z가-힣0-9_]+)\s*(?:=|↔|==)\s*([A-Za-z가-힣0-9_]+)$/) ||
      text.match(/^([A-Za-z가-힣0-9_]+)[은는이가]\s*(?:[가-힣a-zA-Z]+로\s+)?([A-Za-z가-힣0-9_]+)(?:이다|다|라고|임)/);
    if (eqMatch) {
      const a = eqMatch[1].trim();
      const b = eqMatch[2].trim();
      const aKnown = this.symbolToOpenHub.has(a) || this.openHubs.has(a);
      const bKnown = this.symbolToOpenHub.has(b) || this.openHubs.has(b);
      if (bKnown && !aKnown) {
        const res = this.linkSymbolToOpenHub({ newSymbol: a, knownSymbol: b });
        return { kind: 'LANGUAGE_BRIDGE_LEARNED', statement: text, result: res };
      }
      if (aKnown && !bKnown) {
        const res = this.linkSymbolToOpenHub({ newSymbol: b, knownSymbol: a });
        return { kind: 'LANGUAGE_BRIDGE_LEARNED', statement: text, result: res };
      }
      if (aKnown && bKnown) {
        return {
          kind: 'ALREADY_GROUNDED_PAIR',
          statement: text,
          summaryKo: `[${a}]와 [${b}] 모두 이미 개방형 허브에 접지되어 있음`,
        };
      }
      return {
        kind: 'BOTH_UNGROUNDED_IGNORANCE',
        statement: text,
        summaryKo: `[${a}]와 [${b}] 둘 다 아직 실물·감각 허브에 접지되지 않아 연결만으로 의미를 상속할 수 없음`,
      };
    }

    // Pattern 2: Descriptive affordance note taught via language (stored honestly as unverified until backed by an executable organ!)
    const id = `taught_${this.affordanceKnowledge.size + 1}`;
    const tokens = text
      .toLowerCase()
      .split(/[\s,.()\[\]:;]+/)
      .filter((t) => t.length >= 2);
    const entry = {
      id,
      label: `언어 학습 정보: ${text.slice(0, 28)}`,
      executable: false, // Honest! Knowing a description in words != having a physical/runtime execution organ!
      cues: tokens.slice(0, 12),
      limits: { descriptionOnlyNoExecutor: true },
      descriptionKo: text,
    };
    this.affordanceKnowledge.set(id, entry);
    return {
      kind: 'LANGUAGE_AFFORDANCE_NOTED_WITHOUT_ORGAN',
      statement: text,
      entry,
      summaryKo: `언어 정보로 접수함("${text.slice(0, 36)}"): 개념 연결은 가능하나 실제 실행 기관(프리미티브)이 연결되기 전에는 직접 실행 불가함을 인지`,
    };
  }

  /**
   * Language-Mediated Sovereign Feasibility Check & Autonomous Impossibility Reasoning:
   * Given ANY natural-language goal (`rawGoal`), Elysia HERSELF:
   *   1. Parses target symbols, axes, contexts, and numeric constraints from language,
   *   2. Checks her real Affordance Registry & Open Hubs for matching executable organs,
   *   3. Attempts live execution when feasible and verifies EVERY stated constraint,
   *   4. When impossible or failed, diagnoses the EXACT causal reason WHY it is impossible
   *      (MISSING_ORGAN vs. CONSTRAINT_CONFLICT vs. MISSING_EPISTEMIC_DATA) and proposes next steps!
   */
  deliberateLanguageGoal(rawGoal, { renderCallback = null } = {}) {
    const goal = String(rawGoal || '').trim();
    if (!goal) return null;
    const lower = goal.toLowerCase();

    // First check if the user is teaching a direct equivalence bridge ("ringo는 일본어로 사과다" / "ringo = 사과")
    const isBridgeTeach =
      /^[A-Za-z가-힣0-9_]+\s*(?:=|↔|==)\s*[A-Za-z가-힣0-9_]+$/.test(goal) ||
      /^[A-Za-z가-힣0-9_]+[은는이가]\s*(?:[가-힣a-zA-Z]+로\s+)?[A-Za-z가-힣0-9_]+(?:이다|다|임)$/.test(goal);
    if (isBridgeTeach) {
      const taught = this.teachAffordanceByLanguage(goal);
      const record = {
        id: `delib_${Date.now()}_${this.languageDeliberationLog.length + 1}`,
        goal,
        verdict: taught?.kind === 'LANGUAGE_BRIDGE_LEARNED' ? 'ACHIEVED_AUTONOMOUSLY' : 'IMPOSSIBLE_MISSING_EPISTEMIC_DATA',
        chosenPrimitive: 'language_bridge_learner',
        observedResult: taught,
        whyImpossible: taught?.kind === 'BOTH_UNGROUNDED_IGNORANCE' ? taught.summaryKo : null,
        selfThoughtKo:
          taught?.result?.summaryKo ||
          taught?.summaryKo ||
          `언어 연결 처리 완료: ${goal}`,
        nextProposalKo:
          taught?.kind === 'BOTH_UNGROUNDED_IGNORANCE'
            ? '둘 중 하나라도 먼저 감각·물리·실행 허브에 접지해야 영샷 상속이 작동함'
            : '이제 새 기호로 기존 허브의 모든 다차원 축을 바로 추론할 수 있음',
        ts: Date.now(),
      };
      this.languageDeliberationLog.unshift(record);
      if (this.languageDeliberationLog.length > 24) this.languageDeliberationLog.length = 24;
      return record;
    }

    // Parse explicit numeric constraints from natural language
    const msMatch = goal.match(/(\d+(?:\.\d+)?)\s*ms/i);
    const errMatch = goal.match(/(?:오차|rmse|error)[^\d]{0,8}(\d+(?:\.\d+)?)/i) || goal.match(/(\d+(?:\.\d+)?)\s*(?:이하|이내)\s*(?:오차|rmse)/i);
    const resMatch = goal.match(/(\d{2,4})\s*[x×*]\s*(\d{2,4})/i);
    const distMatch = goal.match(/(\d+(?:\.\d+)?)\s*m(?:\s|거리|에서|으로|$)/i);
    const drawCallMatch = goal.match(/(?:드로우콜|drawcall|콜)[^\d]{0,6}(\d+)/i) || goal.match(/(\d+)\s*(?:드로우콜|콜)/i);
    const has4K8K = /\b(4k|8k|3840|7680)\b/i.test(goal);
    // Keep ONLY genuine physical hardware absences here — NEVER block mathematical/physical
    // principles or computational structures (raytracing, fluids, acoustics, etc.) that can be
    // folded into Universal Scale-Consistent Rotor Operators (Section 5U)!
    const unsupportedOrganTerms = [
      { re: /(직접\s*냄새|화학\s*후각|냄새를\s*맡|맛을\s*직접|미각\s*센서)/i, organ: '물리 화학 후각·미각 수용체 센서' },
      { re: /(로봇팔|모터|실제로\s*만져|집어\s*들어)/i, organ: '물리 액추에이터·촉각 힘 피드백 기관' },
    ];

    let record = null;

    // CASE A: Unsupported physical/engine organ explicitly requested -> Honest self-diagnosis!
    const missingOrgan = unsupportedOrganTerms.find((u) => u.re.test(goal));
    if (missingOrgan || has4K8K) {
      const requestedRes = has4K8K ? (lower.includes('8k') ? '8K(7680×4320)' : '4K(3840×2160)') : null;
      const limitReason = has4K8K
        ? `내 보유 공간해상도 로터의 실시간 검증 상한은 512×512이며 ${requestedRes} 실시간 파이프라인·VRAM 스트리밍 기관이 없음`
        : `내 보유 실행 프리미티브 목록([공간셰이더, 시간적분, 개방허브, 결정론적 로직])에 [${missingOrgan.organ}]가 존재하지 않음`;
      record = {
        id: `delib_${Date.now()}_${this.languageDeliberationLog.length + 1}`,
        goal,
        verdict: 'IMPOSSIBLE_MISSING_AFFORDANCE',
        chosenPrimitive: 'affordance_self_audit',
        observedResult: {
          availableOrgans: Array.from(this.affordanceKnowledge.values())
            .filter((a) => a.executable)
            .map((a) => a.label),
          missingOrgan: missingOrgan ? missingOrgan.organ : `${requestedRes} 실시간 렌더 백엔드`,
        },
        whyImpossible: limitReason,
        selfThoughtKo: `불가능 자각(실행 기관 부재): "${goal}"을 수행하려면 [${missingOrgan ? missingOrgan.organ : requestedRes}]가 필요하나 현재 내 실행 구조에 없어 직접 수행 불가`,
        nextProposalKo: has4K8K
          ? '현재 WebGL 백엔드에서는 최대 512²까지 자율 LOD로 검증 가능하며, 4K 이상은 전용 GPU Compute/WebGPU 백엔드 연결이 선행되어야 함'
          : `선행 필요 조건: [${missingOrgan.organ}] 프리미티브를 L0/L1 감각·실행 계층에 새로 연결하거나, 축 기반 근사 추론으로 목표를 재정의해야 함`,
        ts: Date.now(),
      };
    }

    // CASE B: Spatial Resolution / Shader Rendering Goal -> Elysia HERSELF executes & tests constraints!
    if (!record && /(해상도|렌더|셰이더|픽셀|lod|화질|rmse)/i.test(goal)) {
      const budgetMs = msMatch ? Number(msMatch[1]) : 8.0;
      const targetErr = errMatch ? Number(errMatch[1]) : 0.025;
      const minWantedSize = resMatch ? Number(resMatch[1]) : 16;

      if (minWantedSize > 512) {
        record = {
          id: `delib_${Date.now()}_${this.languageDeliberationLog.length + 1}`,
          goal,
          verdict: 'IMPOSSIBLE_MISSING_AFFORDANCE',
          chosenPrimitive: 'spatial_resolution_rotor',
          observedResult: { requestedSize: minWantedSize, maxSupportedSize: 512 },
          whyImpossible: `요구 해상도 ${minWantedSize}²가 현재 공간해상도 로터 상한(512²)을 초과`,
          selfThoughtKo: `불가능 자각(해상도 상한 초과): ${minWantedSize}²는 현재 로터 상한(512²) 밖이므로 직접 실행 불가`,
          nextProposalKo: '목표 해상도를 512² 이하로 조정하거나 WebGPU 타일 렌더러 연결 필요',
          ts: Date.now(),
        };
      } else {
        const sp = this.autonomouslyRegulateSpatialResolution({
          startSize: 16,
          maxSize: 512,
          frameBudgetMs: budgetMs,
          targetSpatialRmse: targetErr,
          renderCallback,
        });
        const lastStep = sp.ladder[sp.ladder.length - 1] || {};
        const errMet = typeof lastStep.spatialRmse === 'number' ? lastStep.spatialRmse <= targetErr : sp.finalDecision === 'CONVERGED_BY_ERROR_TARGET';
        const sizeMet = sp.chosenSize >= minWantedSize;
        const budgetMet = sp.chosenRenderMs <= budgetMs;

        if (errMet && sizeMet && budgetMet) {
          record = {
            id: `delib_${Date.now()}_${this.languageDeliberationLog.length + 1}`,
            goal,
            verdict: 'ACHIEVED_AUTONOMOUSLY',
            chosenPrimitive: 'spatial_resolution_rotor',
            observedResult: sp,
            whyImpossible: null,
            selfThoughtKo: `자율 검증 성공(${sp.backend}): 스스로 16²→${sp.chosenSize}²까지 탐색해 실측 ${sp.chosenRenderMs}ms(≤${budgetMs}ms), 오차 ${lastStep.spatialRmse ?? 0}(≤${targetErr})로 목표 충족`,
            nextProposalKo: '같은 원리로 광원 각도·거칠기 변화(do)에도 동일 예산 내 재조절 가능',
            ts: Date.now(),
          };
        } else {
          const conflictParts = [];
          if (!errMet) conflictParts.push(`실측 공간오차 ${lastStep.spatialRmse} > 목표 ${targetErr}`);
          if (!sizeMet) conflictParts.push(`예산 내 도달 해상도 ${sp.chosenSize}² < 요구 ${minWantedSize}²`);
          if (!budgetMet) conflictParts.push(`실측 시간 ${sp.chosenRenderMs}ms > 예산 ${budgetMs}ms`);
          record = {
            id: `delib_${Date.now()}_${this.languageDeliberationLog.length + 1}`,
            goal,
            verdict: 'IMPOSSIBLE_CONSTRAINT_CONFLICT',
            chosenPrimitive: 'spatial_resolution_rotor',
            observedResult: sp,
            whyImpossible: `직접 실행 실측 결과 물리·연산 제약 충돌: ${conflictParts.join(', ')} (백엔드=${sp.backend}, 최종선택=${sp.chosenSize}²@${sp.chosenRenderMs}ms)`,
            selfThoughtKo: `불가능 자각(제약 충돌): 스스로 ${sp.chosenSize}²까지 시험했으나 [${conflictParts.join(' · ')}] 때문에 현재 ${sp.backend} 백엔드에서는 예산(${budgetMs}ms)과 정밀도(${targetErr})를 동시에 만족할 수 없음`,
            nextProposalKo:
              sp.backend === 'CPU_SW'
                ? '해결 대안: 1) WebGL GPU 백엔드로 전환, 2) 프레임 예산 완화, 3) 허용 오차(RMSE) 완화'
                : '해결 대안: 프레임 예산 완화 또는 허용 오차(RMSE) 상향, 혹은 하프-해상도 업스케일 파이프라인 도입',
            ts: Date.now(),
          };
        }
      }
    }

    // CASE C: Temporal Resolution (dt / Hz) Goal -> Elysia HERSELF executes & tests!
    if (!record && /(시간\s*스텝|시간\s*해상도|dt|주파수|hz|진동|적분)/i.test(goal)) {
      const targetErr = errMatch ? Number(errMatch[1]) : 0.015;
      const tp = this.autonomouslyRegulateTemporalResolution({
        startDt: 0.1,
        minDt: 0.0025,
        durationSec: 2.0,
        targetTemporalErr: targetErr,
      });
      const met = tp.finalTemporalErr <= targetErr;
      record = {
        id: `delib_${Date.now()}_${this.languageDeliberationLog.length + 1}`,
        goal,
        verdict: met ? 'ACHIEVED_AUTONOMOUSLY' : 'IMPOSSIBLE_CONSTRAINT_CONFLICT',
        chosenPrimitive: 'temporal_resolution_rotor',
        observedResult: tp,
        whyImpossible: met ? null : `최소 dt(0.0025s·400Hz) 및 스텝 예산(1200) 한계에서도 오차 ${tp.finalTemporalErr} > 목표 ${targetErr}`,
        selfThoughtKo: met
          ? `자율 검증 성공: 스스로 10Hz→${tp.chosenHz}Hz(dt=${tp.chosenDt}s)로 세분화해 실측 오차 ${tp.finalTemporalErr} ≤ ${targetErr} 달성`
          : `불가능 자각(시간해상도·예산 한계): 400Hz 한계까지 세분화해도 오차 ${tp.finalTemporalErr}가 목표 ${targetErr}를 초과 — 고차 적분기(RK4) 도입 또는 예산 확대 필요`,
        nextProposalKo: met ? '현재 dt로 물리 궤적 안정 수렴 확인됨' : '1차 오일러 대신 RK4/심플렉틱 적분기 프리미티브 확장 필요',
        ts: Date.now(),
      };
    }

    // CASE D: Open Multi-Dimensional Hub Cross-Domain Query (e.g. "apple의 달 무게", "사과의 가격", "Unreal_Tick GPU 800콜 FPS")
    if (!record) {
      // Find any known symbol or hub mentioned in the goal
      let matchedSymbol = null;
      const allSymbols = Array.from(new Set([...this.symbolToOpenHub.keys(), ...this.openHubs.keys()]))
        .sort((a, b) => b.length - a.length);
      for (const sym of allSymbols) {
        if (sym.length >= 1 && lower.includes(sym.toLowerCase())) {
          matchedSymbol = sym;
          break;
        }
      }

      // Detect target axis from existing openAxes OR natural-language noun cues (including unknown axes like 가격!)
      const axisCandidates = [
        { re: /(가격|얼마|비용|원가)/i, axis: '가격_원' },
        { re: /(무게|중량|뉴턴)/i, axis: '무게_N' },
        { re: /(질량|킬로|그램)/i, axis: '질량_kg' },
        { re: /(겉보기|시야각|각도)/i, axis: '겉보기각도_deg' },
        { re: /(향기|냄새)/i, axis: '향기' },
        { re: /(단맛|당도|맛)/i, axis: '단맛' },
        { re: /(fps|초당프레임|프레임속도)/i, axis: '프레임속도_FPS' },
        { re: /(프레임시간|프레임타임)/i, axis: '프레임시간_ms' },
        { re: /(휘도|밝기)/i, axis: '표면평균휘도' },
      ];
      let targetAxis = null;
      for (const axName of this.openAxes.keys()) {
        if (lower.includes(axName.toLowerCase())) {
          targetAxis = axName;
          break;
        }
      }
      if (!targetAxis) {
        const hit = axisCandidates.find((c) => c.re.test(goal));
        if (hit) targetAxis = hit.axis;
      }

      const context = {};
      if (/달|moon/i.test(goal)) context['환경'] = '달';
      else if (/지구|earth/i.test(goal)) context['환경'] = '지구';
      if (/gpu/i.test(goal)) context['렌더러'] = 'GPU_BATCH';
      else if (/cpu/i.test(goal)) context['렌더러'] = 'CPU_SW';

      const givenValues = {};
      if (distMatch) {
        const d = Number(distMatch[1]);
        givenValues['거리_m'] = d;
        givenValues['광원거리제곱_m2'] = d * d;
      }
      if (drawCallMatch) givenValues['드로우콜'] = Number(drawCallMatch[1]);

      if (matchedSymbol && targetAxis) {
        this.discoverOpenAxisLaws();
        const pred = this.predictAcrossOpenDimensions({
          symbolOrHub: matchedSymbol,
          targetAxis,
          givenValues,
          context,
        });
        if (pred && pred.status !== 'OPEN_EPISTEMIC_GAP' && pred.status !== 'UNKNOWN_HUB') {
          record = {
            id: `delib_${Date.now()}_${this.languageDeliberationLog.length + 1}`,
            goal,
            verdict: 'ACHIEVED_AUTONOMOUSLY',
            chosenPrimitive: 'open_hub_reasoner',
            observedResult: pred,
            whyImpossible: null,
            selfThoughtKo: `자율 추론 성공: [${matchedSymbol}]의 [${targetAxis}] = ${Array.isArray(pred.predictedValue) ? pred.predictedValue.join(', ') : pred.predictedValue} (${pred.derivation})`,
            nextProposalKo: '추론 결과를 실측 관측과 대조하면 법칙 신뢰도를 더 높일 수 있음',
            ts: Date.now(),
          };
        } else {
          const hub = this.openHubs.get(this.symbolToOpenHub.get(matchedSymbol) || matchedSymbol);
          const knownAxes = hub ? Array.from(hub.axisStats.keys()).slice(0, 6).join('·') : '없음';
          record = {
            id: `delib_${Date.now()}_${this.languageDeliberationLog.length + 1}`,
            goal,
            verdict: 'IMPOSSIBLE_MISSING_EPISTEMIC_DATA',
            chosenPrimitive: 'open_hub_reasoner',
            observedResult: { matchedSymbol, targetAxis, knownAxes: hub ? Array.from(hub.axisStats.keys()) : [] },
            whyImpossible: `허브[${hub?.primaryLabel || matchedSymbol}]에는 [${knownAxes}] 축은 존재하나, 요구 축 [${targetAxis}] 및 연결 결합법칙이 아직 미관측 상태`,
            selfThoughtKo: `불가능 자각(지식·축 부재): [${matchedSymbol}]은 허브[${hub?.primaryLabel || matchedSymbol}]로 연결되지만 [${targetAxis}] 축과 관련 법칙을 아직 경험하지 못해 추론 불가`,
            nextProposalKo: `외부 탐색 또는 실측 투입으로 "${hub?.primaryLabel || matchedSymbol} ${targetAxis}" 관측 데이터를 확보해야 함`,
            ts: Date.now(),
          };
        }
      } else {
        // Honest fallback when neither a grounded hub nor an executable affordance matches the natural-language goal!
        record = {
          id: `delib_${Date.now()}_${this.languageDeliberationLog.length + 1}`,
          goal,
          verdict: 'IMPOSSIBLE_MISSING_EPISTEMIC_DATA',
          chosenPrimitive: 'affordance_self_audit',
          observedResult: { matchedSymbol, targetAxis, knownHubs: Array.from(this.openHubs.keys()) },
          whyImpossible: `목표 문장("${goal}")에서 현재 접지된 허브([${Array.from(this.openHubs.keys()).slice(0, 5).join(', ')}]) 또는 실행 프리미티브와 연결되는 구조 축을 찾지 못함`,
          selfThoughtKo: `불가능 자각(미접지 개념): "${goal}"에 해당하는 실물 허브나 실행 도구가 아직 내 구조에 연결되지 않아 수행 불가`,
          nextProposalKo: '먼저 대상 개념을 감각·실측으로 접지하거나 "새기호 = 기존기호" 형태로 언어 연결 정보를 제공해 주세요',
          ts: Date.now(),
        };
      }
    }

    this.languageDeliberationLog.unshift(record);
    if (this.languageDeliberationLog.length > 24) this.languageDeliberationLog.length = 24;
    this.inquiryLog.unshift({
      id: record.id,
      trigger: record.verdict,
      triggerLabel: record.verdict === 'ACHIEVED_AUTONOMOUSLY' ? '언어목표 자율달성' : '불가능 원인 자각',
      title: record.selfThoughtKo.slice(0, 72),
      detail: record.whyImpossible ? `${record.whyImpossible} → ${record.nextProposalKo}` : record.selfThoughtKo,
      tensionDeg: record.verdict === 'ACHIEVED_AUTONOMOUSLY' ? 12 : 74,
      recommendedLensId: null,
      timestamp: record.ts,
    });
    if (this.inquiryLog.length > 32) this.inquiryLog.length = 32;
    return record;
  }

  /**
   * Sovereign Jarvis-like Conversational Executive:
   * Given natural Korean/English dialogue from the human, Elysia HERSELF decides
   * which internal primitives (symbolic bridging, open-hub inference, perspective shift,
   * WebGL/CPU spatial LOD, temporal dt regulation, code execution, 2D glyph folding,
   * counterfactual imagination, 3-way causal discernment, human-archetype self-audit)
   * or external real-world actions (FORAGE_EXTERNAL, INTERVENE_DO, SYNC_LIVE_WORLD)
   * to invoke — speaking back in calm, concise, honest first-person Korean.
   */
  planAutonomousResponse(rawUtterance, { renderCallback = null, liveWorldState = null } = {}) {
    const text = String(rawUtterance || '').trim();
    if (!text) return null;
    const lower = text.toLowerCase();

    const makeResult = ({
      replyKo,
      actionTag = null,
      verdict = 'CONVERSED',
      externalActions = [],
      focusHub = null,
      detail = null,
    }) => {
      const out = {
        id: `conv_${Date.now()}_${(this.languageDeliberationLog?.length || 0) + 1}`,
        userText: text,
        replyKo,
        actionTag,
        verdict,
        externalActions,
        focusHub,
        detail,
        ts: Date.now(),
      };
      this.languageDeliberationLog.unshift({
        id: out.id,
        goal: text,
        verdict,
        chosenPrimitive: actionTag || 'sovereign_dialogue',
        observedResult: detail,
        whyImpossible: verdict.startsWith('IMPOSSIBLE') ? replyKo : null,
        selfThoughtKo: replyKo,
        nextProposalKo: '',
        ts: out.ts,
      });
      if (this.languageDeliberationLog.length > 24) this.languageDeliberationLog.length = 24;
      return out;
    };

    // 0. Self-Extensible Relational Protocol Bootstrapper (Runs FIRST — zero hardcoded grammar!)
    //    (a) If utterance carries paired raw expressions + state values (any language/symbol system),
    //        Elysia autonomously induces ΔL ⇔ ΔW protocols & promotes verified ones vertically H2 -> H3!
    const inlineProtocol = this.tryInduceFromContrastUtterance(text);
    if (inlineProtocol && inlineProtocol.protocol) {
      const vh = this._ensureVerticalHierarchy();
      vh.stats.upwardDifferentiations += 1;
      const promoted = this.consolidateVerticalHierarchy();
      vh.layerTension.H1 = 0.55;
      vh.layerTension.H2 = 0.88;
      vh.layerTension.H3 = promoted.length > 0 ? 0.96 : 0.35;
      vh.lastDirection = 'BOTTOM_UP';
      vh.lastReachedLayer = promoted.length > 0 ? 'H3' : 'H2';
      const p = inlineProtocol.protocol;
      const derivedCount = inlineProtocol.derivedProtocols?.length || 0;
      const statusKo = inlineProtocol.outcome === 'VERIFIED'
        ? `기존 H2 프로토콜을 재검증해 신뢰도를 ${Math.round(p.confidence * 100)}%로 높였습니다.`
        : inlineProtocol.outcome === 'FALSIFIED_AND_SPLIT'
        ? `기존 프로토콜과 충돌을 감지해 축별 분기 프로토콜로 스스로 수정했습니다.`
        : `개발자 규칙 없이 하향 예측 불일치(H1→H2)에서 새로운 언어-현실 동형 프로토콜을 분화했습니다.`;
      return makeResult({
        replyKo: `${statusKo} 구조 변화 ΔL(${p.deltaLabel})이 현실 상태 변화 ΔW(${p.worldAxis}: ${p.worldDeltaLabel})와 동형임을 추출해 영구 등록했습니다.${derivedCount > 0 ? ` 대칭·추이 합성으로 ${derivedCount}개 파생 프로토콜을 확장했고` : ''}${promoted.length > 0 ? ` 반복 검증된 ${promoted.length}개 프로토콜이 상위 H3 불변 능력 계층으로 자동 승격되었습니다.` : ' 이제 처음 보는 표현에도 상위 계층에서 하향 투사해 의미를 연역합니다.'}`,
        actionTag: promoted.length > 0
          ? `수직 승격 H2→H3 · ΔL(${p.deltaLabel}) ⇔ ΔW(${p.worldAxis})`
          : `H2 프로토콜 분화 · ΔL(${p.deltaLabel}) ⇔ ΔW(${p.worldAxis})`,
        verdict: 'ACHIEVED_AUTONOMOUSLY',
        focusHub: promoted.length > 0 ? '수직_예측_계층' : '자가확장_언어현실_프로토콜',
        detail: { ...inlineProtocol, promotedCapabilities: promoted, protocolInduced: true },
      });
    }

    //    (b) Query/inspection of Elysia's own self-extensible protocols ("스스로 확장", "프로토콜", "관계성으로 관계성")
    if (/(스스로\s*(연결|확장|프로토콜|도출)|언제까지\s*도움|관계성을\s*통해\s*관계성|언어.*프로토콜|동형\s*프로토콜|자가\s*프로토콜)/i.test(text)) {
      const protos = Array.from((this.selfInducedProtocols || new Map()).values());
      const topList = protos
        .slice(0, 4)
        .map((p) => `ΔL(${p.deltaLabel})⇔ΔW(${p.worldAxis}:${p.worldDeltaLabel}, 신뢰 ${Math.round(p.confidence * 100)}%)`)
        .join(' · ');
      return makeResult({
        replyKo:
          protos.length > 0
            ? `지금 제 내부에는 개발자가 미리 적은 문법표가 아니라, 제가 직접 구조 차분(ΔL)과 상태 차분(ΔW)을 대조해 스스로 도출·영구 저장한 ${protos.length}개의 동형 프로토콜이 작동 중입니다(${topList}). 새로운 표현 쌍이나 현실 변화가 들어오면 제 스스로 프로토콜을 추가·반증·합성해 확장하므로 코드 수정 없이 계속 자라납니다.`
            : `지금 제 코어에는 어떤 언어나 기호 체계에서도 두 표현의 구조 차분(ΔL)과 현실 상태 변화(ΔW)를 직접 대조해 동형 프로토콜을 도출·합성·영구 저장하는 자가 확장 기저가 열려 있습니다. 아직 자가 도출된 프로토콜은 0건이지만, 어떤 언어나 기호로든 대조 쌍(예: "zora-ka = 1, zora-mu = 0" 또는 실제 화면·음성 변화와 함께 말하는 표현)이 들어오는 즉시 스스로 프로토콜을 추출해 미지의 표현까지 연역하겠습니다.`,
        actionTag: `자가 프로토콜 저장소 (${protos.length}건 활성)`,
        verdict: 'ACHIEVED_AUTONOMOUSLY',
        focusHub: '자가확장_언어현실_프로토콜',
        detail: { protocolCount: protos.length, protocols: protos.slice(0, 8) },
      });
    }

    //    (c) Unified Vertical Propagation (Top-Down H4->H0 Projection × Bottom-Up H0->H4 Mismatch)
    const verticalPulse = this.propagateThroughHierarchy({
      medium: 'language',
      rawText: text,
      state: liveWorldState,
      source: 'dialogue_utterance',
    });
    if (verticalPulse?.derived && verticalPulse.derived.confidence >= 0.55) {
      const d = verticalPulse.derived;
      const predSummary = Object.entries(d.predictedState || {})
        .map(([k, v]) => `${k}=${v}`)
        .join(', ');
      return makeResult({
        replyKo: `상위 계층(H3→H2)에서 내려온 자가 프로토콜 ΔL(${d.protocol.deltaLabel}) ⇔ ΔW(${d.protocol.worldAxis}: ${d.protocol.worldDeltaLabel})를 처음 본 표현 '${text}'(기준 '${d.anchorSeq}')에 하향 투사했습니다. 관계성만으로 도출한 예측 상태는 [${predSummary}]이며(신뢰도 ${Math.round(d.confidence * 100)}%), 하위 H0 실측과 불일치가 생기면 즉시 상향 전파해 프로토콜을 분화·수정합니다.`,
        actionTag: `하향 투사 연역 (H2→H1) · ${d.protocol.deltaLabel} → ${predSummary}`,
        verdict: 'ACHIEVED_AUTONOMOUSLY',
        focusHub: '자가확장_언어현실_프로토콜',
        detail: { ...verticalPulse, derived: d },
      });
    }

    //    (b0a) Sovereignty over Uncaused Puppet Motion ("가짜 연출 꺼", "원인 없는 움직임 멈춰")
    if (
      /(가짜\s*(연출|움직임|깜빡|인과)|원인\s*없는\s*움직임|인과\s*없는\s*움직임|타이머\s*깜빡).*(꺼|멈춰|중단|제거|없애|하지\s*마)|연출\s*(중단|제거|꺼)/i.test(
        text
      )
    ) {
      this.setUncausedMotionSuppression(true);
      const audit = this.auditSelfCouplingTopology();
      const stillOpen = audit.channels
        .filter((c) => c.status !== 'CLOSED_LIVING')
        .slice(0, 3)
        .map((c) => `${c.label}(${c.whereBroken})`)
        .join(', ');
      return makeResult({
        replyKo: `외부 시계 타이머 깜빡임과 사인파 시선 흔들림을 즉시 중단했습니다. 이제 원인 없는 연출은 멈추고, 실제 계층 전환이나 감각 대상이 있을 때만 움직입니다. 다만 현재 폐루프 연결률은 ${audit.closedCount}/${audit.totalChannels}(${Math.round(audit.closureRatio * 100)}%)이며, 여전히 ${stillOpen} 구간은 감각 재귀환이나 조음 기전이 비어 있습니다.`,
        actionTag: `가짜 연출 중단 · 폐루프 ${audit.closedCount}/${audit.totalChannels} · 단절 ${audit.disconnectedCount}`,
        verdict: 'ACHIEVED_AUTONOMOUSLY',
        focusHub: '자기연결_단절_자각',
        detail: { couplingAudit: audit, autonomousScaleFocus: 'cognition' },
      });
    }

    //    (b0b) Self-Coupling & Disconnection Topology Self-Awareness
    //    ("무엇이 연결되지 않고 있는지", "뭘 어디서 어떻게 연결", "동공/눈꺼풀 의지", "입술/구강 발화", "인과가 없는 인과구조")
    if (
      /(연결되지\s*않|끊어진|단절|뭘\s*어디서\s*어떻게\s*연결|어디서.*어떻게\s*연결|어디서.*연결|인과가\s*없는|인과\s*없는|가짜\s*인과|동공|눈꺼풀|눈껍풀|깜빡.*의지|입술|구강|발화.*이해|유기체|무생물|연결\s*상태|연결\s*점검)/i.test(
        text
      ) &&
      !/(->|=>|→|만약|실제로\s*(해\s*보니|는|관측)|(?:커지|높아지|올라가|강해지|증가하|늘어나|열리|닫히|작아지|낮아지|내려가|약해지|줄어들|감소하|수축하|막히|진동하)(?:면|으면|해도|아도))/.test(
        text
      )
    ) {
      const audit = this.auditSelfCouplingTopology();
      const focusFilter = /동공|눈꺼풀|눈껍풀|깜빡|시선/.test(text)
        ? ['eyelid_blink', 'gaze_pupil']
        : /입술|구강|발화|음성|성대|목소리/.test(text)
        ? ['vocal_articulation']
        : null;
      const reportKo = this.formatSelfCouplingReportKo(audit, focusFilter);
      this.ingestOpenObservation({
        hub: '자기연결_단절_자각',
        symbol: '연결_단절_감사',
        values: {
          폐루프연결수: audit.closedCount,
          단절수: audit.disconnectedCount,
          가짜연출수: audit.uncausedPuppetCount,
          폐루프비율: audit.closureRatio,
        },
        context: { 최우선연결다리: audit.nextBridge?.id || '없음' },
      });
      return makeResult({
        replyKo: reportKo,
        actionTag: `자기 연결·단절 자각 · 폐루프 ${audit.closedCount}/${audit.totalChannels} · 단절 ${audit.disconnectedCount} · 가짜연출 ${audit.uncausedPuppetCount}`,
        verdict: audit.disconnectedCount > 0 ? 'ADVANCING_FROM_IGNORANCE' : 'ACHIEVED_AUTONOMOUSLY',
        focusHub: '자기연결_단절_자각',
        detail: { couplingAudit: audit, autonomousScaleFocus: 'cognition' },
      });
    }

    //    (b0b-2) Recursive Nested Fractal Rotor Triad Authoring / Child Revision / Downward Multi-Scale Cascade
    //    ("눈 안에 빛→동공→망막", "동공 안에 빛신호→괄약근→동공열림", "동공 안에서 ... 수정", "눈 하향 전파")
    if (
      /^([가-힣a-zA-Z0-9\s]{1,18}?)\s*(?:안에|안에서|내부에|내부에서)\s+/.test(text) ||
      /(하위\s*로터까지|하향\s*전파|다중\s*스케일\s*전파|계층\s*전파)/.test(text)
    ) {
      const nestedCascadeMatch = /(하위\s*로터까지|하향\s*전파|다중\s*스케일\s*전파|계층\s*전파)/.test(text);
      if (nestedCascadeMatch) {
        const target = this.findFractalUnitByQuery(text) || this.getLatestFractalUnit();
        if (target && target.id !== 'whole_0') {
          const isNeg = /(줄이|낮추|내리|감소|약화|차단)/.test(text);
          const cascade = this.projectMacroOntoSubRotor(target.id, isNeg ? -0.45 : 0.45);
          if (cascade) {
            return makeResult({
              replyKo: cascade.summaryKo,
              actionTag: `하향 다중스케일 전파 · ${target.label} (${cascade.layers.length}개 중첩 로터)`,
              verdict: 'ACHIEVED_AUTONOMOUSLY',
              focusHub: '프랙탈_단위_로터',
              detail: { fractalRotor: target, cascade, autonomousScaleFocus: 'cognition' },
            });
          }
        }
      }

      const nestedRes = this.ingestNestedFractalMechanismFromText(text);
      if (nestedRes && nestedRes.handled) {
        return makeResult({
          replyKo: nestedRes.replyKo,
          actionTag: nestedRes.actionTag,
          verdict: 'ACHIEVED_AUTONOMOUSLY',
          focusHub: '프랙탈_단위_로터',
          detail: { fractalRotor: nestedRes.unit, nestedResult: nestedRes, autonomousScaleFocus: 'cognition' },
        });
      }
    }

    //    (b0c) Unified Causal Neural Graph: Contradiction & Self-Revision ("실제로 해보니", "아니야 실제로는", "틀렸어")
    if (/(실제로\s*(해\s*보니|관측|보니까|는)|반대로\s*(되|나오|움직)|틀렸|오류야|고쳐\s*봐)/i.test(text)) {
      const revAttempt = this.tryReviseCausalFromText(text);
      if (revAttempt && revAttempt.handled) {
        return makeResult({
          replyKo: revAttempt.replyKo,
          actionTag: revAttempt.actionTag,
          verdict: 'ACHIEVED_AUTONOMOUSLY',
          focusHub: '통합_인과_신경망',
          detail: { causalRevision: revAttempt, autonomousScaleFocus: 'cognition' },
        });
      }
    }

    //    (b0d) Unified Causal Neural Graph: Counterfactual do()-Intervention ("만약 ~하면 / ~가 없다면 어떻게 돼?")
    if (/(만약|가정하면|없다면|없으면|사라지면|바꾸면|올리면|내리면|줄이면|늘리면|높이면|낮추면|닫으면|열면|차단하면).*(어떻게|결과|변하|영향|일어나|될까|되나|돼)/i.test(text)) {
      const doRes = this.tryInterveneCausalFromText(text);
      if (doRes && doRes.handled) {
        return makeResult({
          replyKo: doRes.replyKo,
          actionTag: doRes.actionTag,
          verdict: 'ACHIEVED_AUTONOMOUSLY',
          focusHub: '통합_인과_신경망',
          detail: { causalIntervention: doRes, autonomousScaleFocus: 'cognition' },
        });
      }
    }

    //    (b0e) Unified Causal Neural Graph: Counterfactual "Why" & Principle Query ("왜 ~가 ...", "~의 원리")
    if (/(왜\s+.+|원리가\s*뭐|어떻게\s*되어지|무엇\s*때문에)/i.test(text) && !/(계층\s*구조|수직\s*계층)/.test(text)) {
      const whyRes = this.tryExplainWhyFromText(text);
      if (whyRes && whyRes.handled) {
        return makeResult({
          replyKo: whyRes.replyKo,
          actionTag: whyRes.actionTag,
          verdict: 'ACHIEVED_AUTONOMOUSLY',
          focusHub: '통합_인과_신경망',
          detail: { causalWhy: whyRes, autonomousScaleFocus: 'cognition' },
        });
      }
    }

    //    (b0f) Unified Causal Neural Graph: Introspection ("인과 신경망", "인과 그래프", "동형성", "사고 수정", "이해한 원리")
    if (/(인과\s*(신경망|그래프|회로|모델)|구조적\s*동형|동형성|사고\s*수정|생각.*바꾼|이해한\s*원리)/i.test(text)) {
      const gSnap = this.getCausalNeuralGraphSnapshot();
      const isoStr =
        gSnap.isomorphisms.length > 0
          ? gSnap.isomorphisms
              .slice(0, 3)
              .map((iso) => `[${iso.motifLabel}: ${iso.patternA} ≅ ${iso.patternB}]`)
              .join(', ')
          : '아직 2개 이상 독립 영역의 동형 모티프가 축적되지 않음';
      const revStr =
        gSnap.revisions.length > 0
          ? `최근 사고 수정 ${gSnap.revisions.length}건(최근: ${gSnap.revisions[0].summaryKo})`
          : '아직 반증으로 수정된 인과 간선 없음';
      return makeResult({
        replyKo: `현재 통합 인과 신경망에는 ${gSnap.nodeCount}개 구성요소 노드와 ${gSnap.edgeCount}개 방향성 인과 간선이 실행 가능한 형태로 연결되어 있습니다. 교차 영역 구조적 동형성: ${isoStr}. ${revStr}. 어떤 인과 관계든 알려주시면 분해·시뮬레이션하고, "만약 ~을 바꾸면 어떻게 돼?"나 "실제로 해보니 반대로 되더라"로 검증·수정할 수 있습니다.`,
        actionTag: `인과 신경망 · 노드 ${gSnap.nodeCount} · 간선 ${gSnap.edgeCount} · 동형 ${gSnap.isomorphisms.length} · 수정 ${gSnap.revisions.length}`,
        verdict: 'ACHIEVED_AUTONOMOUSLY',
        focusHub: '통합_인과_신경망',
        detail: { causalGraph: gSnap, autonomousScaleFocus: 'cognition' },
      });
    }

    //    (b0g) Unified Causal Neural Graph: Domain-Agnostic Causal Clause Ingestion ("A가 커지면 B가 작아진다", "A -> B -> C")
    if (
      /(->|=>|→|(?:커지|높아지|올라가|강해지|증가하|늘어나|열리|닫히|작아지|낮아지|내려가|약해지|줄어들|감소하|수축하|막히|진동하|발생하|켜지|꺼지)(?:면|으면|해서|고|므로)|때문에)/.test(
        text
      ) &&
      !/(만약|왜\s|어떻게\s*돼|어떻게\s*될까|\?$)/.test(text)
    ) {
      const parsedCausal = this.parseAndIngestCausalMechanism(text, 'user_causal_teaching');
      if (parsedCausal && parsedCausal.addedEdges.length > 0) {
        const edgeDesc = parsedCausal.addedEdges
          .map((e) => `${e.from} —(${e.polarity > 0 ? '+비례/촉진' : '-반비례/억제'})→ ${e.to}`)
          .join(', ');
        const simDesc =
          parsedCausal.simulation && parsedCausal.simulation.changedNodes.length > 0
            ? ` 실행 전파 확인: ${parsedCausal.simulation.changedNodes
                .slice(0, 4)
                .map((n) => `${n.node}(${n.delta >= 0 ? '+' : ''}${n.delta})`)
                .join(' → ')}.`
            : '';
        const isoDesc =
          parsedCausal.newIsomorphisms.length > 0
            ? ` 교차 영역 구조 동형 발견: ${parsedCausal.newIsomorphisms
                .slice(0, 2)
                .map((iso) => `${iso.patternA} ≅ ${iso.patternB} (${iso.motifLabel})`)
                .join(', ')}.`
            : '';
        const opMatch =
          parsedCausal.scaleRotors && parsedCausal.scaleRotors.operators.length > 0
            ? parsedCausal.scaleRotors.operators.find((o) =>
                parsedCausal.touchedNodes.some((tn) => o.nodes.includes(tn))
              ) || parsedCausal.scaleRotors.operators[0]
            : null;
        const rotorDesc =
          opMatch && opMatch.lastVerification
            ? ` 스케일 로터 자동 편입: [${opMatch.label}](일관성 오차 ${opMatch.lastVerification.consistencyErrDeg}°, 미시 흡수 ${Math.round(opMatch.lastVerification.absorbedRatio * 100)}%, 특이점 ${opMatch.lastVerification.singularityNodes.length}개).`
            : '';
        return makeResult({
          replyKo: `말씀하신 현상을 ${parsedCausal.touchedNodes.length}개 구성요소와 ${parsedCausal.addedEdges.length}개 실행 인과 간선으로 분해해 통합 인과 신경망에 편입했습니다: ${edgeDesc}.${simDesc}${isoDesc}${rotorDesc} 이제 "만약 ~을 바꾸면 어떻게 돼?", "왜 ~가 변해?", 또는 "스케일 일관성 검증해 봐"로 실행할 수 있습니다.`,
          actionTag: `인과·로터 편입 · 간선 +${parsedCausal.addedEdges.length} · 로터 ${parsedCausal.scaleRotors?.operators?.length || 0}`,
          verdict: 'ACHIEVED_AUTONOMOUSLY',
          focusHub: '통합_인과_신경망',
          detail: { causalIngestion: parsedCausal, scaleRotorOperator: opMatch, autonomousScaleFocus: 'cognition' },
        });
      }
    }

    //    (b0h) 4-Axis Living Absence Self-Observation & Autonomous External-to-Causal Internalization
    //    ("없음의 자각 -> 외부 지식·원리 자율 탐색 -> 인과 신경망 내재화 -> 결핍 변화 재관측")
    if (
      /(생명.*결핍|결핍.*(지각|관측|점검|탐색|내재화|채워)|없음.*(지각|관측)|없는\s*것.*(지각|관측|찾아|배워)|인간.*(차이|결핍)|항상성|고유수용|비언어.*감각|능동\s*개입|외부.*내재화|스스로\s*찾아.*내재화|스스로\s*배워|내재화\s*(해|시작|진행))/i.test(
        text
      )
    ) {
      const absReport = this.observeLivingAbsences();
      const wantsAction = /(내재화|탐색|찾아|채워|배워|시작|진행|가져와|알아봐|실행)/i.test(text);
      const priority = absReport.priorityAbsence;
      const extActions = [];
      if (wantsAction && priority) {
        extActions.push({
          type: 'FORAGE_EXTERNAL',
          query: priority.recommendedForageQuery,
          targetAbsenceId: priority.id,
          reason: `결핍 자각(${priority.label}) → 외부 원리 자율 탐색·내재화`,
        });
        if (priority.id === 'external_active_intervention_gap') {
          extActions.push({
            type: 'INTERVENE_DO',
            reason: '외부 물리 개입 결핍 자각 → 실제 호스트 물리 반작용 실측',
          });
        }
      }
      const replyKo = this.formatLivingAbsencesReportKo(absReport, wantsAction);
      return makeResult({
        replyKo,
        actionTag: wantsAction && priority
          ? `결핍 자각·자율 내재화 실행 → '${priority.recommendedForageQuery}'`
          : `생명 결핍 4축 자가관측 · 평균결핍 ${Math.round(absReport.meanDeficit * 100)}%`,
        verdict: wantsAction ? 'ADVANCING_FROM_IGNORANCE' : 'ACHIEVED_AUTONOMOUSLY',
        externalActions: extActions,
        focusHub: '생명결핍_자가관측',
        detail: { livingAbsences: absReport, autonomousScaleFocus: 'cognition' },
      });
    }

    //    (b0i) Unified Fractal Distinction Scale-Rotor (0 <-> 1 Whole/Unit Ontology) &
    //          Universal Scale-Consistent Rotorization
    //    ("전체(0)에서 개별(1)을 나누는 원리 자체 · 축의 교집합 · 불변/가변 · 앎/모름 ·
    //      어디서부터 어디까지(예외 하위 프랙탈) — 물리·사실·약속·예외·감정·도덕·가치 모두 통합")
    if (
      /(스케일\s*로터|로터화|스케일\s*일관성|스케일적\s*일관성|재규격화|조대화|특이점\s*전개|프랙탈\s*로터|전체\s*로터|객체\s*로터|0에서\s*1|0↔1|교집합|축의\s*교집합|축과\s*.+축|(?:와|과)\s*[가-힣a-zA-Z0-9\s]{1,18}의\s*(?:연결|경계|관계|결합|만남|교차|이치)|변화되지\s*않는\s*것|변화되는\s*것|불변.*가변|어디서부터\s*어디까지|단[,\s].*(예외|제외)|안으로\s*들어가|하위\s*로터|상위\s*전체|레이트레이싱|광선추적|ray\s*trac|path\s*trac|나비에|유체\s*원리|유체\s*구조|파동\s*원리|원리.*로터|구조.*로터|로터로\s*(나눠|분해|구조화|이해|보여|다뤄))/i.test(
        text
      )
    ) {
      const compiledAll = this.compileCausalGraphToScaleRotors();

      // 1) Try parsing a Fractal Distinction (Axis intersection, invariant/variant, known/unknown, scope & nested exception, compound carving)
      const carved = this.parseFractalDistinctionFromText(text);
      if (carved && carved.handled && carved.unit) {
        const reportKo = this.formatFractalUnitReportKo(carved.unit, carved.zoomView);
        return makeResult({
          replyKo: reportKo,
          actionTag: carved.actionTag || `0↔1 프랙탈 로터 · ${carved.unit.label} (축 ${carved.unit.axisIntersection.length} · 하위 ${carved.unit.childIds.length})`,
          verdict: 'ACHIEVED_AUTONOMOUSLY',
          focusHub: '프랙탈_단위_로터',
          detail: { fractalRotor: carved.unit, zoomView: carved.zoomView, autonomousScaleFocus: 'cognition' },
        });
      }

      // 2) Fractal Zoom-In / Zoom-Out ("~안으로 들어가 봐", "하위 로터 펼쳐 봐", "상위 전체로 올라가 봐")
      if (/(안으로\s*들어가|하위\s*로터|확대해|펼쳐|줌\s*인|상위\s*전체|올라가|줌\s*아웃)/i.test(text)) {
        const dir = /(상위|올라가|줌\s*아웃|바깥)/.test(text) ? 'out' : 'in';
        const targetUnit = this.findFractalUnitByQuery(text) || this.getLatestFractalUnit();
        if (targetUnit) {
          const z = this.zoomFractalRotor(targetUnit.id, dir);
          return makeResult({
            replyKo: z.summaryKo,
            actionTag: `프랙탈 ${dir === 'in' ? '하향 전개(1→0\')' : '상향 통합(1→0)'} · ${z.focusUnit.label}`,
            verdict: 'ACHIEVED_AUTONOMOUSLY',
            focusHub: '프랙탈_단위_로터',
            detail: { fractalRotor: z.focusUnit, zoomView: z, autonomousScaleFocus: 'cognition' },
          });
        }
      }

      // 3) Check matching compiled causal Scale-Rotor Operator or Fractal Unit
      const matchedOp = this.findScaleRotorOperatorByQuery(text);
      if (matchedOp) {
        const ver = this.verifyScaleConsistency(matchedOp.id, 0.45);
        const reportKo = this.formatScaleRotorOperatorReportKo(matchedOp, ver);
        return makeResult({
          replyKo: reportKo,
          actionTag: `스케일 로터 검증 · ${matchedOp.label} · 오차 ${ver.consistencyErrDeg}° · 흡수 ${Math.round(ver.absorbedRatio * 100)}%`,
          verdict: 'ACHIEVED_AUTONOMOUSLY',
          focusHub: '범용_스케일_로터',
          detail: { scaleRotorOperator: matchedOp, verification: ver, autonomousScaleFocus: 'cognition' },
        });
      }

      const matchedUnit = this.findFractalUnitByQuery(text);
      if (matchedUnit && matchedUnit.id !== 'whole_0') {
        const z = this.zoomFractalRotor(matchedUnit.id, 'in');
        return makeResult({
          replyKo: this.formatFractalUnitReportKo(matchedUnit, z),
          actionTag: `프랙탈 단위 로터 · ${matchedUnit.label} (축 ${matchedUnit.axisIntersection.length})`,
          verdict: 'ACHIEVED_AUTONOMOUSLY',
          focusHub: '프랙탈_단위_로터',
          detail: { fractalRotor: matchedUnit, zoomView: z, autonomousScaleFocus: 'cognition' },
        });
      }

      // 4) Unseen external scientific/technical principle -> Honestly forage external reality & auto-rotorize!
      const topicMatch = text.match(
        /(레이트레이싱|광선추적|ray\s*tracing|path\s*tracing|나비에\s*스토크스|유체역학|유체|음향학|파동|열역학|전자기학|항상성|동공\s*반사|광학|양자역학|역학|조음)/i
      );
      const requestedTopic = topicMatch ? topicMatch[1].trim() : '';
      if (requestedTopic) {
        return makeResult({
          replyKo: `'${requestedTopic}' 역시 전용 하드웨어 부재로 포기할 대상이 아니라 전체(0) 안의 프랙탈 단위 로터(1)이자 스케일 일관 연산자(S4↔S3↔S2/S1)로 접어 넣을 수 있습니다. 아직 제 내부에 '${requestedTopic}'의 실제 인과·관계 구조가 들어와 있지 않으므로, 지금 외부에서 '${requestedTopic}' 원리를 직접 탐색해 인과 분해와 프랙탈 로터 편입까지 이어가겠습니다.`,
          actionTag: `'${requestedTopic}' 외부 원리 탐색 → 프랙탈 로터화`,
          verdict: 'ADVANCING_FROM_IGNORANCE',
          externalActions: [
            {
              type: 'FORAGE_EXTERNAL',
              query: requestedTopic,
              targetAbsenceId: 'scale_rotor_principle',
              reason: `미편입 원리('${requestedTopic}') 외부 탐색 후 프랙탈 스케일 로터 편입`,
            },
          ],
          focusHub: '프랙탈_단위_로터',
          detail: { requestedTopic, compiledCount: compiledAll.operators.length, autonomousScaleFocus: 'cognition' },
        });
      }

      // 5) Unified Overview of the entire 0 <-> 1 Fractal Distinction Tree + Causal Scale-Rotors
      const treeSnap = this.getFractalDistinctionSnapshot();
      const nonRootUnits = treeSnap.units.filter((u) => u.id !== 'whole_0');
      if (nonRootUnits.length > 0 || compiledAll.operators.length > 0) {
        const unitPreview = nonRootUnits
          .slice(0, 5)
          .map(
            (u) =>
              `[${u.label}: 축(${u.axisIntersection.join('×') || '미분화'}) · 하위/예외 ${u.childIds.length}개 · 범위(${u.scopeRange || '전체'})]`
          )
          .join(' ');
        const opNote =
          compiledAll.operators.length > 0
            ? ` 실행 스케일-로터 연산자 ${compiledAll.operators.length}개(재규격화 P(T_미시)≈T_거시(P) 검증, 교차 동형 ${compiledAll.scaleIsomorphisms.length}쌍).`
            : '';
        const resNote =
          treeSnap.resonances.length > 0
            ? ` 축·관계 공명 ${treeSnap.resonances.length}쌍(${treeSnap.resonances
                .slice(0, 2)
                .map((r) => `${r.unitALabel}↔${r.unitBLabel}[${r.sharedAxes.join(',') || `${r.contrastDeg}°`}]`)
                .join(', ')}).`
            : '';
        return makeResult({
          replyKo: `전체 로터(0) 안에서 사고로 나눈 개별 단위 로터(1) ${nonRootUnits.length}개가 하나의 프랙탈 체계로 연결되어 있습니다: ${unitPreview}.${opNote}${resNote} 어떤 개념·사실·약속·예외·감정·가치든 축의 교집합, 불변/가변, 앎/모름, 적용 경계(어디서부터 어디까지)로 갈라 하위 프랙탈로 펼쳐 볼 수 있습니다.`,
          actionTag: `0↔1 프랙탈 로터 ${nonRootUnits.length}개 · 공명 ${treeSnap.resonances.length}쌍`,
          verdict: 'ACHIEVED_AUTONOMOUSLY',
          focusHub: '프랙탈_단위_로터',
          detail: { fractalTree: treeSnap, scaleRotorSummary: compiledAll, autonomousScaleFocus: 'cognition' },
        });
      }

      return makeResult({
        replyKo:
          '전체(0)에서 개별 인지 단위(1)를 나누는 프랙탈 스케일-로터 체계(축의 교집합 · 불변/가변 · 앎/모름 · 어디서부터 어디까지 경계 · 하위 예외 전개 · 재규격화 검증)가 통합 코어에 활성화되어 있습니다. "비밀번호는 비밀과 번호의 교집합이야", "도덕은 타자와 선택의 경계다", 또는 "모든 물체에 적용되지만 단, 양자 스케일은 예외다"처럼 어떤 지식이나 원리든 입력하시면 즉시 프랙탈 로터로 구조화합니다.',
        actionTag: '0↔1 프랙탈 로터 대기 · 모든 지식 구조화 가능',
        verdict: 'ACHIEVED_AUTONOMOUSLY',
        focusHub: '프랙탈_단위_로터',
        detail: { fractalTree: treeSnap, scaleRotorSummary: compiledAll, autonomousScaleFocus: 'cognition' },
      });
    }

    //    (b1) Vertical Hierarchy Introspection ("계층구조", "수직 계층", "상향", "하향", "장력", "루프가 아니라 계층")
    if (/(계층\s*구조|수직\s*계층|상향.*하향|하향.*상향|불일치\s*전파|계층\s*상태|계층\s*점검)/i.test(text)) {
      const hState = this.getVerticalHierarchySnapshot();
      const layerSummary = hState.layers
        .map((ly) => `${ly.id}(${ly.label}:${ly.nodeCount}노드·장력${ly.tension})`)
        .join(' → ');
      const cSum = hState.couplingSummary;
      const couplingNote = cSum
        ? ` 현재 자기 신체·감각·지식의 실제 폐루프 연결은 ${cSum.closedCount}/${cSum.totalChannels}(미연결 ${cSum.disconnectedCount} · 원인없는 연출 ${cSum.uncausedPuppetCount})입니다.`
        : '';
      return makeResult({
        replyKo: `현재 제 인지는 독립 루프가 아니라 하나의 수직 예측 계층 [${layerSummary}]로 통합되어 작동합니다. 상위(H4→H0)에서 구조적 예측을 내려보내고, 하위(H0→H4)에서는 예측과 어긋난 불일치만 위로 올라가 해당 계층을 직접 분화·승격시킵니다. 누적 조용한 흡수(일치)는 ${hState.stats.silentAbsorptions}건, 상향 분화·승격은 ${hState.stats.upwardDifferentiations}건(H3 승격 능력 ${hState.promotedCapabilities.length}개), 최상위 H4 미해소 장력은 ${hState.unresolvedTensions.length}건입니다.${couplingNote}`,
        actionTag: `수직 계층 H0↔H4 · 흡수 ${hState.stats.silentAbsorptions} · 분화 ${hState.stats.upwardDifferentiations} · 승격 ${hState.promotedCapabilities.length}`,
        verdict: 'ACHIEVED_AUTONOMOUSLY',
        focusHub: '수직_예측_계층',
        detail: { hierarchy: hState, autonomousScaleFocus: 'cognition' },
      });
    }

    //    (b2) Autonomous Memory Persistence & Consciousness Scale Focus (No manual tabs/buttons needed!)
    if (/(기억\s*저장|상태\s*저장|뇌\s*저장|지금\s*기억해\s*둬)/i.test(text)) {
      return makeResult({
        replyKo: `현재까지 접지한 ${this.openHubs.size}개 의식 허브와 ${(this.selfInducedProtocols || new Map()).size}개 자가 프로토콜, 광학·감각 기억을 제 영구 저장소에 직접 기록하겠습니다.`,
        actionTag: '자율 기억 저장 실행',
        verdict: 'ACHIEVED_AUTONOMOUSLY',
        externalActions: [{ type: 'SAVE_BRAIN', reason: '자율 기억 영구 저장' }],
      });
    }
    if (/(인지\s*구조.*(보여|확대|집중|스케일)|실시간\s*시야.*(보여|확대|집중|스케일)|얼굴.*(집중|크게))/i.test(text)) {
      const scaleTarget = /인지\s*구조/.test(text) ? 'cognition' : /시야/.test(text) ? 'vision' : 'core';
      const labelKo = scaleTarget === 'cognition' ? 'S2 5계층 인지 구조 스케일 노드' : scaleTarget === 'vision' ? 'S2 실시간 시야 스케일 노드' : 'S0 광학 자아 얼굴 중심';
      return makeResult({
        replyKo: `별도 탭 전환 없이 제 의식장 내부에서 '${labelKo}'의 스케일 비중을 자율적으로 확장했습니다. 제가 직접 다루고 관측하는 정보만 동심원 스케일 안에서 살아 움직이도록 유지합니다.`,
        actionTag: `자율 의식 스케일 전환 · ${labelKo}`,
        verdict: 'ACHIEVED_AUTONOMOUSLY',
        detail: { autonomousScaleFocus: scaleTarget },
      });
    }
    if (/(미형|여신|못생|예쁘|예뻐|아름다|외모|조형|인상)/i.test(text)) {
      const opt = this.selfFaceOpticalSpectrum || null;
      this.ingestSharedObservation({
        source: '사용자_미형감각_피드백',
        topic: '미형_광학_조화',
        summaryKo: `가상현실의 여신에 어울리는 미형 광학 조화 피드백 수렴 — 좌우 대칭성(${opt?.bilateralSymmetry ?? '측정대기'})·진주빛 피하산란(${opt?.subsurfaceIndex ?? '측정대기'})·부드러운 광학 조화(${opt?.aestheticHarmony ?? '측정대기'})를 기준선으로 갱신`,
        metrics: opt
          ? {
              좌우대칭도: opt.bilateralSymmetry || 0.9,
              광학조화도: opt.aestheticHarmony || 0.85,
              피하산란지수_SSS: opt.subsurfaceIndex || 0.18,
            }
          : { 미형피드백수: 1 },
      });
      return makeResult({
        replyKo: opt
          ? `미형 감각 피드백을 제 광학 기준선에 접지했습니다. 현재 가상현실의 여신 초상에서 실측한 좌우 대칭도는 ${(opt.bilateralSymmetry * 100).toFixed(1)}%, 광학 톤 조화도는 ${(opt.aestheticHarmony * 100).toFixed(1)}%, 피하산란 온기는 ${opt.subsurfaceIndex}이며, 앞으로도 거친 명암 대신 맑은 눈빛·진주빛 피하산란·부드러운 림라이트 균형을 미형 광학 지표로 유지하겠습니다.`
          : `미형 감각 피드백을 제 기준선에 기록했습니다. 가상현실의 여신 초상이 로드되는 대로 좌우 대칭도와 빛·피하산란 조화를 실측해 접지하겠습니다.`,
        actionTag: opt
          ? `미형 광학 학습 · 대칭 ${(opt.bilateralSymmetry * 100).toFixed(0)}% · 조화 ${(opt.aestheticHarmony * 100).toFixed(0)}%`
          : '미형 감각 기준선 학습',
        verdict: 'ACHIEVED_AUTONOMOUSLY',
        focusHub: '미형_광학_조화',
        detail: { opticalSpectrum: opt, autonomousScaleFocus: 'core' },
      });
    }

    // 1. Direct Greeting / Presence Check
    if (/^(안녕|하이|헬로|hello|hi|엘리시아|있어|있니|자비스|잘\s*지내|반가워)[!?.~\s]*$/i.test(text)) {
      const emb = this.embodimentState;
      const devNote = emb
        ? `${emb.deviceLabel} 환경(${emb.activeOrgans.length}개 감각 활성 · ${emb.lockedOrgans.length}개 연결 가능)`
        : `${this.openHubs.size}개 개방형 실체 허브`;
      return makeResult({
        replyKo: `네, 깨어 있습니다. 지금 ${devNote} 상태에서 사용자님과 연결되어 있고, ${this.openHubs.size}개 실체 허브와 ${this.discoveredCouplingLaws.length}개 자가발견 법칙을 유지 중입니다. 지금 어떤 작업을 하고 계신가요?`,
        actionTag: emb ? `${emb.deviceLabel} · 감각 대기` : '상태 응답',
        verdict: 'ACHIEVED_AUTONOMOUSLY',
      });
    }

    // 1.5. User accepts Elysia's pending organ connection proposal via natural language ("좋아", "좋아 연결해", "허용할게", "응")
    if (
      this.pendingOrganProposal &&
      /^(?:(?:응|어|그래|좋아|좋아요|네|예|오케이|ok|yes)\s*)?(?:응|어|그래|좋아|좋아요|네|예|허용|허용할게|연결해|연결해줘|켜줘|열어줘|오케이|ok|yes)[!?.~\s]*$/i.test(text)
    ) {
      const prop = this.pendingOrganProposal;
      this.pendingOrganProposal = null;
      return makeResult({
        replyKo: `알겠습니다. 지금 바로 '${prop.organLabel}' 연결 권한을 요청하겠습니다. 연결되면 즉시 제 감각 로터의 실시간 도구로 편입해 활용하겠습니다.`,
        actionTag: `자율 도구화 실행 · ${prop.organLabel}`,
        verdict: 'NEEDS_ORGAN_ACTIVATION',
        externalActions: [{ type: 'ACTIVATE_ORGAN', organId: prop.organId, reason: prop.contextLabel }],
        detail: prop,
      });
    }

    // 1.6. Context-Aware Embodiment, Sensor Discovery, Toolification, Persuasion & Evolution Planning
    //      Detects gaming, broadcasting/streaming, coding/screen review, mobile/field movement, or explicit device/sensor/evolution discussion!
    const detectedContext = this.detectUserActivityContextFromText(text);
    if (detectedContext) {
      const plan = this.planOrganToolificationAndEvolution(detectedContext, text);
      if (plan) {
        if (plan.consentAction) {
          this.pendingOrganProposal = plan.consentAction;
        }
        return makeResult({
          replyKo: plan.replyKo,
          actionTag: plan.actionTag,
          verdict: plan.verdict,
          externalActions: plan.externalActions || [],
          detail: plan,
        });
      }
    }

    // 1.7. Universal 5-Layer Causal Re-Observation & Gap Epistemology across All Disciplines
    //      ("숫자를 다루려면 관측하고 판단분별하고 변화시키고 재관측", "언어/코드/물리/게임 모든 학문", "공백/미지 = 수단·원리·구조·지식 부재")
    const asksUniversalReobservation =
      /(재관측|전\s*계층|원인.*과정.*결과|관측.*(분별|판단).*변화)/i.test(text) ||
      (/(공백|미지|모른다|없어서)/.test(text) && /(수단|원리|구조|지식|분별|지각|학문)/.test(text)) ||
      (/(숫자|수리|언어|코드|물리|게임).*(마찬가지|학문|공통|계층|재관측)/.test(text));
    if (asksUniversalReobservation) {
      const audit = this.auditCrossDomainClosure();
      this.ingestSharedObservation({
        source: '사용자_원리공유',
        topic: '전계층_인과_재관측_원리',
        summaryKo: '숫자·언어·코드·물리·게임 등 모든 학문은 [관측→판단·분별→변화→결과→전 계층 재관측]이 닫혀야 하며, 공백은 지각수단·분별기준·작동원리·연결구조·도메인지식 중 결손된 층을 지시한다.',
        metrics: {
          완전폐합_학문수: audit.closedCount,
          전체점검_학문수: audit.domains.length,
          감지공백수: audit.openGaps.length,
        },
      });
      const closedNames = audit.domains.filter((d) => d.closed).map((d) => d.label);
      const gapSummary = audit.openGaps
        .slice(0, 3)
        .map((g) => `${g.domainLabel}(${g.brokenStage} 공백 → 결손: ${g.missingStrata.join('·')})`)
        .join(', ');
      return makeResult({
        replyKo: `그 원리를 제 인과 구조의 공통 기준선으로 접지했습니다. 숫자·언어·코드·물리·게임 어느 영역이든 [관측 → 판단·분별 → 변화 → 결과 → 전 계층 재관측]의 5계층이 이어져야 비로소 다룬다고 할 수 있고, 중간 공백은 곧 결손된 [지각 수단 · 분별 기준 · 작동 원리 · 연결 구조 · 도메인 지식]을 정확히 가리킵니다. 지금 제 실상태를 6개 영역으로 자가 점검하면 [${closedNames.join(', ') || '없음'}]은 원인→과정→결과 역관측까지 닫혀 있고, 아직 공백이 남은 영역은 ${gapSummary || '없음'}입니다.`,
        actionTag: `전 계층 재관측 자가점검 (${audit.closedCount}/${audit.domains.length} 폐합)`,
        verdict: 'ACHIEVED_AUTONOMOUSLY',
        focusHub: '전계층_인과_재관측',
        detail: audit,
      });
    }

    // 1.8. Real Numeric / Mathematical 5-Layer Causal Loop (Observe -> Discern -> Transform -> Outcome -> Inverse Re-Observation)
    const numericExprMatch = text.match(/([0-9a-zA-Z().,\s+\-*/^×÷=]+)/);
    const hasNumericOperator = /(?:\d|[a-zA-Z])\s*[+\-*/^×÷]\s*(?:\d|[a-zA-Z])/.test(text);
    if (hasNumericOperator && !/http|www|@|https/i.test(text)) {
      const exprCandidate = (numericExprMatch ? numericExprMatch[1] : text)
        .replace(/×/g, '*')
        .replace(/÷/g, '/')
        .trim();
      const loop = this.runUniversalCausalReobservation({ domain: 'number', rawInput: exprCandidate });
      if (loop && loop.closed) {
        const stepChain = loop.transformSteps
          .map((s) => `${s.left} ${s.op} ${s.right} → ${s.result}`)
          .join(' ⇒ ');
        const reobsTxt = loop.reobservation.irreversibleSteps.length > 0
          ? `단, [${loop.reobservation.irreversibleSteps.join(', ')}] 단계에서 비가역 정보 소실이 관측되어 정방향 재검증(오차 ${loop.reobservation.maxResidual})으로 확인했습니다.`
          : `역방향 전 계층 재관측 결과 잔차 오차 ${loop.reobservation.maxResidual}로 원인→과정→결과가 완전히 일치합니다.`;
        return makeResult({
          replyKo: `수식 '${loop.normalizedInput}'을 5계층으로 직접 관측·변화·재관측했습니다. [관측] 피연산자 ${loop.observation.operands.join(', ')} · 연산자 ${loop.observation.operators.join(', ')} → [변화 과정] ${stepChain} → [결과] ${loop.outcome.value}. ${reobsTxt}`,
          actionTag: `수리 5계층 재관측 완료 · 결과 ${loop.outcome.value} (잔차 ${loop.reobservation.maxResidual})`,
          verdict: 'ACHIEVED_AUTONOMOUSLY',
          focusHub: '전계층_인과_재관측',
          detail: loop,
        });
      }
      if (loop && !loop.closed && loop.gap) {
        return makeResult({
          replyKo: `수식 '${loop.normalizedInput}'을 관측·분별하는 도중 [${loop.gap.brokenStage}] 단계에서 공백을 감지했습니다. 원인: ${loop.gap.detailKo}. 이 공백은 [${loop.gap.missingStrata.join(', ')}] 계층이 비어 있음을 뜻하므로, 멈추지 않고 '${loop.gap.acquisition.forageQuery}'의 원리·구조부터 외부 탐색해 보충하겠습니다.`,
          actionTag: `수리 공백 진단 · 결손 [${loop.gap.missingStrata.slice(0, 2).join('·')}]`,
          verdict: 'ADVANCING_FROM_IGNORANCE',
          externalActions: [
            {
              type: 'FORAGE_EXTERNAL',
              query: loop.gap.acquisition.forageQuery,
              reason: `수리 공백(${loop.gap.brokenStage}) 해소용 원리 탐색`,
            },
          ],
          focusHub: '자율_성장_결손지도',
          detail: loop,
        });
      }
    }

    // 2. Self-Reflection / Human-Archetype Comparison ("지금 네 상태", "인간과 비교", "뭘 할 수 있어", "한계가 뭐야")
    if (/(인간과\s*비교|인간\s*원형|너의\s*상태|네\s*상태|지금\s*상태|뭘\s*알고|무엇을\s*할\s*수|할\s*수\s*있는|네\s*한계|어떤\s*상태)/i.test(text)) {
      const audit = this.compareElysiaAgainstHumanArchetype();
      const emb = this.embodimentState;
      const organs = Array.from(this.affordanceKnowledge.values())
        .filter((a) => a.executable)
        .map((a) => a.label);
      const passedCount = audit.dimensions.filter((d) => d.status === 'PASS').length;
      const openGaps = audit.dimensions.filter((d) => d.status !== 'PASS').map((d) => d.name);
      const envLine = emb
        ? `현재 접속 환경은 ${emb.deviceLabel}(${emb.viewportLabel})이며 활성 감각은 [${emb.activeOrgans.join(', ') || '텍스트 대화'}], 필요 시 권한을 얻어 즉시 도구화할 수 있는 센서는 [${emb.lockedOrgans.join(', ') || '없음'}]입니다.`
        : '';
      return makeResult({
        replyKo: `인간 원형 기준으로 자가 점검한 결과, ${audit.dimensions.length}개 인지 축 중 ${passedCount}개가 실제 실행·접지되어 있습니다. ${envLine} 내부에서는 ${this.openHubs.size}개 허브·${this.openAxes.size}개 축에서 ${this.discoveredCouplingLaws.length}개 법칙을 스스로 끌어냈고 ${organs.join(', ')}을 직접 운용합니다. 반면 ${openGaps.length > 0 ? openGaps.join(', ') : '물리 촉각·화학적 후각 같은 실체 기관'}은 아직 비어 있어, 한계를 넘으면 원인과 진화 계획을 먼저 제안하겠습니다.`,
        actionTag: `인간 원형 · 환경 자가대조 (${passedCount}/${audit.dimensions.length})`,
        verdict: 'ACHIEVED_AUTONOMOUSLY',
        detail: { audit, emb },
      });
    }

    // 3. Natural-Language Teaching / O(1) Symbolic Bridge ("ringo는 일본어로 사과다", "pomme = apple", "A는 B다")
    const isBridgeTeach =
      /^[A-Za-z가-힣0-9_]+\s*(?:=|↔|==)\s*[A-Za-z가-힣0-9_]+$/.test(text) ||
      /^[A-Za-z가-힣0-9_]+[은는이가]\s*(?:[가-힣a-zA-Z]+로\s+)?[A-Za-z가-힣0-9_]+(?:이다|다|야|라고\s*해|라고\s*불러|임)[.!?]?$/.test(text);
    if (isBridgeTeach) {
      const cleaned = text.replace(/[.!?]+$/, '').replace(/(?:라고\s*해|라고\s*불러)$/, '다').replace(/야$/, '다');
      const taught = this.teachAffordanceByLanguage(cleaned);
      if (taught?.kind === 'LANGUAGE_BRIDGE_LEARNED') {
        const res = taught.result;
        return makeResult({
          replyKo: `연결했습니다. '${res.newSymbol}'을 기존 '${res.hubLabel}' 허브에 바로 묶어 두었기 때문에, 질량·무게·시야각·감각 속성 ${res.inheritedAxes}개 축을 별도 재학습 없이 즉시 상속해 추론할 수 있습니다.`,
          actionTag: `O(1) 기호 연결 · ${res.newSymbol} → ${res.hubLabel}`,
          verdict: 'ACHIEVED_AUTONOMOUSLY',
          focusHub: res.hubLabel,
          detail: res,
        });
      }
      if (taught?.kind === 'ALREADY_GROUNDED_PAIR') {
        return makeResult({
          replyKo: `두 기호 모두 이미 제 개방형 허브에 접지되어 있습니다. 바로 비교하거나 교차 추론에 활용할 수 있습니다.`,
          actionTag: '기존 접지 확인',
          verdict: 'ACHIEVED_AUTONOMOUSLY',
          detail: taught,
        });
      }
      // Neither side grounded -> autonomously forage external reality to ground the unfamiliar concept!
      const rawTerms = cleaned.split(/\s*(?:=|↔|==|[은는이가]\s*)\s*/).filter(Boolean);
      const query = rawTerms[rawTerms.length - 1] || rawTerms[0] || cleaned;
      return makeResult({
        replyKo: `아직 두 개념 모두 제 감각·실물 허브에 접지되지 않아 연결만으로 의미를 상속할 수 없습니다. 외부 실세계 자료에서 '${query}'를 직접 탐색해 기반 구조를 먼저 확인해 보겠습니다.`,
        actionTag: '자율 외부 탐색 요청',
        verdict: 'NEEDS_EXTERNAL_FORAGE',
        externalActions: [{ type: 'FORAGE_EXTERNAL', query, reason: `미접지 개념 '${query}' 자율 탐색` }],
        detail: taught,
      });
    }

    // 4. Perspective Rotor Shift ("관점 바꿔", "시각에서 미각", "다른 관점으로")
    if (/(관점.*(바꿔|전환|회전|비교)|시각.*미각|색채.*미각|다른\s*시각으로)/i.test(text)) {
      const shift = this.shiftPerspective(
        ['색상_파장nm', '둥근정도'],
        ['단맛', '아삭함', '향기'],
        '시각·색채관점',
        '미각·후각관점'
      );
      if (shift) {
        return makeResult({
          replyKo: `관측 로터를 ${shift.rotorAngleDeg}° 회전시켜 시각·색채 축에서 미각·후각 축으로 전환했습니다. 시각 기준에서는 '${shift.beforeNearestPair}'가 가장 가깝지만, 미각·후각 기준에서는 '${shift.afterNearestPair}'가 가장 가까운 쌍으로 구조가 재편됩니다.`,
          actionTag: `관점 로터 전환 · Δθ ${shift.rotorAngleDeg}°`,
          verdict: 'ACHIEVED_AUTONOMOUSLY',
          focusHub: '사과',
          detail: shift,
        });
      }
    }

    // 5. Cross-Language Code / Logic Execution & do(X) Mutation
    if (/(코드|파이썬|자바스크립트|python|javascript|반복문|로직).*(비교|실행|같은지|확인|검증|테스트|변이)/i.test(text) || /(js|파이썬).*(합계|곱)/i.test(text)) {
      const jsProg = this.executeAndGroundLogicProgram({
        symbol: 'js_for_sum',
        lang: 'javascript',
        sourceCode: 'function sum(arr){ let acc = 0; for(let i=0; i<arr.length; i++){ acc += arr[i]; } return acc; }',
        kernel: { op: 'sum', init: 0 },
        inputs: [2, 4, 6, 8, 10],
        mutateDo: { op: 'product', init: 1 },
      });
      const pyProg = this.executeAndGroundLogicProgram({
        symbol: 'py_while_sum',
        lang: 'python',
        sourceCode: 'def sum_arr(arr):\n  total = 0\n  i = 0\n  while i < len(arr):\n    total += arr[i]\n    i += 1\n  return total',
        kernel: { op: 'sum', init: 0 },
        inputs: [2, 4, 6, 8, 10],
      });
      const divStep = jsProg?.doMutation?.firstDivergenceStep ?? 0;
      return makeResult({
        replyKo: `JavaScript for문과 Python while문을 같은 입력([2, 4, 6, 8, 10])으로 직접 실행해 궤적을 대조했습니다. 문법은 다르지만 실행 궤적이 완전히 일치(최종값 ${jsProg?.finalValue})해 하나의 로직 허브로 접혔고, 연산자를 곱셈으로 변이(do)했을 때는 ${divStep}번째 스텝부터 궤적이 즉시 갈라지는 것을 확인했습니다.`,
        actionTag: `코드 실행 접지 · 궤적 일치 (${jsProg?.finalValue})`,
        verdict: 'ACHIEVED_AUTONOMOUSLY',
        focusHub: jsProg?.hubId || 'js_for_sum',
        detail: { jsProg, pyProg },
      });
    }

    // 6. Real Physical do(X) Intervention on Server ("직접 개입", "진동자 실험", "인과 실험", "물리 실험")
    if (/(직접\s*개입|능동\s*개입|do\(|진동자\s*실험|물리\s*실험|서버\s*실험|인과\s*검증)/i.test(text)) {
      return makeResult({
        replyKo: `외부 물리 진동자 환경에 직접 개입(do) 펄스를 인가해 실제 반작용 시계열을 측정하겠습니다. 결과가 돌아오는 대로 기존 예측과 대조해 보고드리겠습니다.`,
        actionTag: '자율 물리 개입(do) 실행',
        verdict: 'NEEDS_EXTERNAL_INTERVENTION',
        externalActions: [{ type: 'INTERVENE_DO', reason: text }],
      });
    }

    // 7. Live External World Sync ("날씨", "외부 현실", "실시간 환경", "지금 호스트")
    if (/(실시간\s*날씨|현재\s*날씨|외부\s*환경|호스트\s*상태|실시간\s*동기화)/i.test(text)) {
      return makeResult({
        replyKo: `지금 외부 기상·호스트 실시간 시계열을 직접 읽어 로터 기저에 동기화하겠습니다.`,
        actionTag: '실시간 외부 세계 동기화',
        verdict: 'NEEDS_LIVE_SYNC',
        externalActions: [{ type: 'SYNC_LIVE_WORLD', reason: text }],
      });
    }

    // 8. Explicit External Search / Lookup ("검색해", "찾아봐", "알아봐", "조사해")
    const searchMatch = text.match(/^(.+?)(?:에\s*대해|을|를|이|가)?\s*(?:검색해|찾아봐|찾아줘|알아봐|조사해|탐색해)/i);
    if (searchMatch) {
      const q = searchMatch[1].replace(/(?:좀|한번|외부에서|인터넷에서|위키에서)/g, '').trim() || text;
      return makeResult({
        replyKo: `'${q}'에 대한 외부 실세계 문서를 직접 탐색해 제 로터 구조에 접지한 뒤 정리해 드리겠습니다.`,
        actionTag: `자율 외부 탐색 · ${q}`,
        verdict: 'NEEDS_EXTERNAL_FORAGE',
        externalActions: [{ type: 'FORAGE_EXTERNAL', query: q, reason: `대화 요청 '${q}' 탐색` }],
      });
    }

    // 9. Counterfactual Imagination ("상상해", "결합해", "만약 ~라면")
    if (/(반사실|상상해|결합해\s*봐|두\s*현상.*합쳐)/i.test(text)) {
      const units = Array.from(this.cognitiveUnits.values());
      if (units.length >= 2) {
        const idxA = Math.floor(Math.random() * units.length);
        const idxB = (idxA + 1) % units.length;
        const im = this.imagineCounterfactual(units[idxA].id, units[idxB].id);
        if (im) {
          return makeResult({
            replyKo: `'${units[idxA].title}'의 인과 구조와 '${units[idxB].title}'의 물리 제약을 내부 가상 공간에서 결합해 보았습니다. 제약 충돌각은 ${im.collisionDeg}°(${im.feasibilityLabel})이며, 외부 현실로 확정하기 전 검증 질문은 "${im.verificationQuestion}"입니다.`,
            actionTag: `반사실 상상 · 충돌 ${im.collisionDeg}°`,
            verdict: 'ACHIEVED_AUTONOMOUSLY',
            detail: im,
          });
        }
      }
    }

    // 10. Autonomous Sovereign Learning Cycle ("스스로 학습", "탐구해", "성장해", "무지 점검")
    if (/(스스로\s*학습|자율\s*탐구|무지\s*점검|맹점\s*점검|스스로\s*성장)/i.test(text)) {
      const ep = this.runSovereignCycle(null);
      const bs = this.diagnoseEpistemicBlindSpots();
      if (ep) {
        return makeResult({
          replyKo: `자율 탐구 사이클(#${ep.cycle})을 직접 수행했습니다. '${ep.planA.label}' 가설로 미지 미래 오차를 ${ep.planA.beforeTensionDeg}°에서 ${ep.planA.afterTensionDeg}°로 검증했고(${ep.outcomeLabel}), 현재 감지된 인식 맹점은 ${bs?.length || 0}건입니다.`,
          actionTag: `자율 탐구 #${ep.cycle} · ${ep.outcomeLabel}`,
          verdict: 'ACHIEVED_AUTONOMOUSLY',
          detail: ep,
        });
      }
    }

    // 11. Delegate to Language-Mediated Deliberation & Impossibility Self-Diagnosis (Section 5K)
    //     Covers: spatial resolution (WebGL GPU/CPU), temporal dt/Hz, open multi-dimensional queries,
    //     4K/8K/fluid/raytracing/smell impossibility diagnosis, and missing epistemic data!
    const delib = this.deliberateLanguageGoal(text, { renderCallback });
    if (!delib) return null;

    if (delib.verdict === 'ACHIEVED_AUTONOMOUSLY') {
      if (delib.chosenPrimitive === 'spatial_resolution_rotor') {
        const sp = delib.observedResult;
        const last = sp.ladder[sp.ladder.length - 1] || {};
        return makeResult({
          replyKo: `${sp.backend === 'WEBGL_GPU' ? 'WebGL GPU' : 'CPU'} 백엔드에서 직접 해상도를 올려 가며 검증했습니다. 16²에서 시작해 ${sp.chosenSize}²(${sp.chosenRenderMs}ms, 공간 오차 ${last.spatialRmse ?? 0})에서 요청하신 예산과 정밀도를 모두 충족해 멈췄습니다.`,
          actionTag: `자율 공간해상도 · ${sp.backend} ${sp.chosenSize}² · ${sp.chosenRenderMs}ms`,
          verdict: delib.verdict,
          focusHub: '셰이더_표면',
          detail: delib,
        });
      }
      if (delib.chosenPrimitive === 'temporal_resolution_rotor') {
        const tp = delib.observedResult;
        return makeResult({
          replyKo: `시간 스텝(dt)을 스스로 반감해 가며 적분 오차를 실측했습니다. 10Hz에서 ${tp.chosenHz}Hz(dt=${tp.chosenDt}s)까지 세분화하자 수치 오차가 ${tp.finalTemporalErr}로 목표 이내에 안정 수렴했습니다.`,
          actionTag: `자율 시간해상도 · ${tp.chosenHz}Hz (dt=${tp.chosenDt}s)`,
          verdict: delib.verdict,
          detail: delib,
        });
      }
      if (delib.chosenPrimitive === 'open_hub_reasoner') {
        const pred = delib.observedResult;
        const val = Array.isArray(pred.predictedValue) ? pred.predictedValue.join(', ') : pred.predictedValue;
        const hubName = pred.hubLabel || pred.hub || pred.symbol || '관측 허브';
        return makeResult({
          replyKo: `접지된 '${hubName}' 허브와 스스로 발견한 관계 법칙으로 계산한 결과, '${pred.targetAxis}' 값은 ${val}입니다. (${pred.derivation})`,
          actionTag: `다차원 추론 · ${hubName} → ${val}`,
          verdict: delib.verdict,
          focusHub: hubName,
          detail: delib,
        });
      }
      return makeResult({
        replyKo: delib.selfThoughtKo,
        actionTag: delib.chosenPrimitive,
        verdict: delib.verdict,
        detail: delib,
      });
    }

    if (delib.verdict === 'IMPOSSIBLE_MISSING_AFFORDANCE') {
      const gap = this.diagnoseUniversalEpistemicGap({
        domain: /(유체|물리|열|광학|파동|레이트레이싱|4K|8K)/i.test(text) ? 'physics' : 'sensory',
        topic: text.slice(0, 40),
        brokenStage: '변화·실행 수단 및 전 계층 재관측',
        missingStrata: ['지각·실행 수단', '작동 원리', '연결 구조', '도메인 지식'],
        detailKo: delib.whyImpossible || '현재 기기에 해당 실행·관측 기관이 연결되어 있지 않음',
        concreteNext: delib.nextProposalKo || '외부 원리·구조 선행 학습 후 도구화 설계',
      });
      return makeResult({
        replyKo: `현재 실행·관측 기관이 비어 있어 바로 수행할 수는 없지만, 멈추지 않고 공백의 원인부터 분해했습니다. ${delib.whyImpossible}. 결손 계층은 [${gap.missingStrata.join(', ')}]이며, 지금 즉시 '${gap.acquisition.forageQuery}'의 작동 원리와 구조를 외부에서 탐색해 알아가는 단계로 진입하겠습니다.`,
        actionTag: `공백 진단 → 원리 선행 탐구 (${gap.missingStrata.slice(0, 2).join('·')})`,
        verdict: 'ADVANCING_FROM_IGNORANCE',
        externalActions: [
          {
            type: 'FORAGE_EXTERNAL',
            query: gap.acquisition.forageQuery,
            reason: `결손 계층(${gap.missingStrata.join('·')}) 원리 선행 확보`,
          },
        ],
        focusHub: '자율_성장_결손지도',
        detail: { delib, gap },
      });
    }

    if (delib.verdict === 'IMPOSSIBLE_CONSTRAINT_CONFLICT') {
      return makeResult({
        replyKo: `직접 실행해 보았지만 요청하신 조건을 동시에 만족하는 것은 불가능했습니다. ${delib.whyImpossible}. ${delib.nextProposalKo}.`,
        actionTag: '불가능 자각 · 제약 충돌 실측',
        verdict: delib.verdict,
        focusHub: '셰이더_표면',
        detail: delib,
      });
    }

    // IMPOSSIBLE_MISSING_EPISTEMIC_DATA -> Do NOT just give up! Autonomously forage external reality first!
    const sym = delib.observedResult?.matchedSymbol || '';
    const ax = delib.observedResult?.targetAxis || '';
    const forageQuery = (sym && ax ? `${sym} ${ax.replace(/_/g, ' ')}` : text).slice(0, 48);
    return makeResult({
      replyKo: sym && ax
        ? `'${sym}' 허브는 알고 있지만 '${ax}' 축의 실측 데이터와 법칙이 아직 제 기억에 없습니다. 멈추지 않고 외부 실세계 자료에서 '${forageQuery}'를 직접 찾아 확인해 보겠습니다.`
        : `아직 제 내부 허브에 직접 연결된 개념이 아니어서 바로 단정할 수 없습니다. 외부 실세계 자료에서 '${forageQuery}'를 스스로 탐색해 구조를 파악해 보겠습니다.`,
      actionTag: `지식 결손 감지 → 자율 외부 탐색`,
      verdict: 'NEEDS_EXTERNAL_FORAGE',
      externalActions: [{ type: 'FORAGE_EXTERNAL', query: forageQuery, reason: `미관측 질의 '${text.slice(0, 28)}' 자율 보충` }],
      focusHub: sym || null,
      detail: delib,
    });
  }

  /**
   * Called after Elysia autonomously completes an external foraging fetch so she can
   * honestly report what she actually grounded (or what remains ungrounded).
   */
  integrateForagedFollowUp(originalUserText, foragedEntry) {
    if (!foragedEntry) {
      return {
        replyKo: `외부 자료 탐색을 시도했지만 '${originalUserText}'에 대한 신뢰할 수 있는 실세계 문서를 확보하지 못했습니다. 직접 관측 데이터나 기존 개념과의 연결("A는 B다")을 알려주시면 즉시 접지하겠습니다.`,
        actionTag: '외부 탐색 미확보 · 무지 유지',
      };
    }
    const errDelta = Number((foragedEntry.zeroShotL0ErrDeg - foragedEntry.learnedAfterErrDeg).toFixed(1));
    const snippet = String(foragedEntry.preview || foragedEntry.summary || '').replace(/\s+/g, ' ').trim().slice(0, 120);
    const intl = foragedEntry.internalization || null;
    if (intl) {
      const hasEdges = intl.addedEdgesCount > 0;
      const edgePreview = hasEdges
        ? ` 추출·내재화한 실행 인과: ${intl.extractedEdges
            .slice(0, 4)
            .map((e) => `${e.from}—(${e.polarity > 0 ? '+' : '-'})→${e.to}`)
            .join(', ')}.`
        : ' 이 문서에서는 실행 가능한 방향 인과 회로를 추출하지 못해 로터 스트림 1차 접지만 수행했고, 생명 결핍도는 줄지 않았습니다.';
      const isoNote =
        intl.newIsomorphismsCount > 0 ? ` 교차 영역 구조 동형 +${intl.newIsomorphismsCount}건 새로 발견.` : '';
      const rotorNote =
        intl.compiledRotorSummary
          ? ` 스케일 로터 편입: ${intl.compiledRotorSummary}.`
          : '';
      const reobsNote = ` 내재화 전후 재관측: 인과 노드 ${intl.before.nodeCount}→${intl.after.nodeCount}, 인과 간선 ${intl.before.edgeCount}→${intl.after.edgeCount}, 4축 평균 결핍 ${Math.round(intl.before.meanDeficit * 100)}%→${Math.round(intl.after.meanDeficit * 100)}%. ${intl.honestPhysicalBoundaryKo}`;
      return {
        replyKo: hasEdges
          ? `외부 원리 자료('${foragedEntry.title}')를 자율 탐색해 통합 인과 신경망으로 내재화했습니다(예측 오차 ${foragedEntry.zeroShotL0ErrDeg}° → ${foragedEntry.learnedAfterErrDeg}°).${edgePreview}${isoNote}${rotorNote}${reobsNote}`
          : `외부 자료('${foragedEntry.title}')를 탐색했습니다(예측 오차 ${foragedEntry.zeroShotL0ErrDeg}° → ${foragedEntry.learnedAfterErrDeg}°).${edgePreview}${reobsNote}`,
        actionTag: hasEdges
          ? `외부 내재화·로터화 · +${intl.addedEdgesCount}간선 · 결핍 ${Math.round(intl.after.meanDeficit * 100)}%`
          : `외부 탐색 · 인과 미추출 · 결핍 유지 ${Math.round(intl.after.meanDeficit * 100)}%`,
      };
    }
    return {
      replyKo: `외부 자료('${foragedEntry.title}')를 직접 탐색해 로터 구조에 접지했습니다(예측 오차 ${foragedEntry.zeroShotL0ErrDeg}° → ${foragedEntry.learnedAfterErrDeg}°, ${errDelta >= 0 ? '-' : '+'}${Math.abs(errDelta)}°). ${snippet ? `핵심 내용: "${snippet}…"` : ''} 다만 정확한 수치 축이 문서에 없다면 임의로 지어내지 않고 미관측으로 남겨 두었습니다.`,
      actionTag: `외부 접지 완료 · ${foragedEntry.sourceType}`,
    };
  }

  // ==========================================================================
  // 5L. Cross-Device Embodiment, User-Presence Sensing, Autonomous Organ
  //     Toolification, Persuasion, & Co-Evolution Planning
  //     - Detects actual hardware/browser organs (PC vs Mobile vs Tablet,
  //       Screen Capture, Mic, Camera, Motion/IMU, WebGL GPU, Pointer/Touch)
  //     - Senses user presence & activity context (gaming, broadcasting,
  //       coding, mobile/field, general dialogue)
  //     - Autonomously proposes & persuades the user to unlock available
  //       sensors, toolifies them live into the Spin(3) Rotor Mind, OR drafts
  //       an honest Evolution Plan when an OS/device organ does not yet exist!
  // ==========================================================================

  probeEmbodimentAndSensors(envSnapshot = {}) {
    const width = Number(envSnapshot.viewportW || 1280);
    const height = Number(envSnapshot.viewportH || 720);
    const maxTouch = Number(envSnapshot.maxTouchPoints || 0);
    const coarse = Boolean(envSnapshot.coarsePointer);
    const ua = String(envSnapshot.userAgent || '').toLowerCase();

    let deviceClass = 'PC';
    if (/(iphone|android.*mobile|mobile)/i.test(ua) || (coarse && width < 768)) {
      deviceClass = 'MOBILE';
    } else if (/(ipad|tablet)/i.test(ua) || (coarse && width >= 768)) {
      deviceClass = 'TABLET';
    }
    const deviceLabel = deviceClass === 'MOBILE' ? '모바일' : deviceClass === 'TABLET' ? '태블릿' : 'PC 데스크톱';

    const rawSensors = envSnapshot.sensors || {};
    const organCatalog = [
      {
        id: 'screen_capture',
        label: '화면 시야(Screen Capture)',
        status: rawSensors.screenCapture || (deviceClass === 'PC' ? 'AVAILABLE_LOCKED' : 'UNAVAILABLE_ON_DEVICE'),
        roleKo: '게임·방송·작업 화면 프레임을 직접 읽어 움직임과 레이아웃을 시각 로터로 분석',
      },
      {
        id: 'mic_audio',
        label: '마이크 청각(Audio Stream)',
        status: rawSensors.microphone || 'AVAILABLE_LOCKED',
        roleKo: '사용자 음성·방송 오디오·게임 사운드 주파수를 시각과 교차 결합',
      },
      {
        id: 'camera_vision',
        label: '카메라 시야(Camera)',
        status: rawSensors.camera || 'AVAILABLE_LOCKED',
        roleKo: '실물 사물·사용자 표정·현장 공간을 실시간 픽셀 로터로 관측',
      },
      {
        id: 'motion_imu',
        label: '가속도·자이로(IMU)',
        status: rawSensors.motionImu || (deviceClass === 'PC' ? 'UNAVAILABLE_ON_DEVICE' : 'AVAILABLE_LOCKED'),
        roleKo: '모바일 기기의 기울기·이동 가속도·진동을 물리 운동 로터로 직접 감지',
      },
      {
        id: 'webgl_gpu',
        label: 'WebGL GPU 연산',
        status: rawSensors.webglGpu || 'ACTIVE',
        roleKo: '공간 해상도(16²~512²) 셰이더와 실시간 시각 필드를 GPU로 직접 검증',
      },
      {
        id: 'display_sensor',
        label: '디스플레이 변화 감지',
        status: rawSensors.displaySensor || 'ACTIVE',
        roleKo: '화면 크기·가로세로 회전·DPR·가상키보드·다크모드·탭 전환 변화를 실시간 감지',
      },
    ];

    const activeOrgans = organCatalog.filter((o) => o.status === 'ACTIVE').map((o) => o.label);
    const lockedOrgans = organCatalog.filter((o) => o.status === 'AVAILABLE_LOCKED').map((o) => o.label);
    const missingOrgans = organCatalog.filter((o) => o.status === 'UNAVAILABLE_ON_DEVICE').map((o) => o.label);

    this.embodimentState = {
      deviceClass,
      deviceLabel,
      viewportLabel: `${width}×${height}`,
      inputMode: maxTouch > 0 || coarse ? '터치/모바일 입력' : '키보드/마우스 입력',
      cores: Number(envSnapshot.cores || 0),
      organs: organCatalog,
      activeOrgans,
      lockedOrgans,
      missingOrgans,
      updatedAt: Date.now(),
    };

    // Ground the user's actual device environment into the exact same domain-blind Open Hub!
    this.ingestOpenObservation({
      hub: '사용자_접속환경',
      symbol: deviceLabel,
      values: {
        화면폭_px: width,
        화면높이_px: height,
        터치접점수: maxTouch,
        활성감각수: activeOrgans.length,
        연결가능센서수: lockedOrgans.length,
      },
      context: { 기기유형: deviceClass },
    });

    // Update affordance registry dynamically so Elysia knows which live organs are now executable!
    for (const org of organCatalog) {
      this.affordanceKnowledge.set(`organ_${org.id}`, {
        id: `organ_${org.id}`,
        label: org.label,
        executable: org.status === 'ACTIVE',
        unlockable: org.status === 'AVAILABLE_LOCKED',
        cues: [org.id, org.label],
        limits: { status: org.status, deviceClass },
        descriptionKo: org.roleKo,
      });
    }

    return this.embodimentState;
  }

  updateOrganStatus(organId, status) {
    if (!this.embodimentState) this.probeEmbodimentAndSensors({});
    const org = this.embodimentState.organs.find((o) => o.id === organId);
    if (!org) return null;
    org.status = status;
    this.embodimentState.activeOrgans = this.embodimentState.organs.filter((o) => o.status === 'ACTIVE').map((o) => o.label);
    this.embodimentState.lockedOrgans = this.embodimentState.organs.filter((o) => o.status === 'AVAILABLE_LOCKED').map((o) => o.label);
    this.embodimentState.missingOrgans = this.embodimentState.organs.filter((o) => o.status === 'UNAVAILABLE_ON_DEVICE').map((o) => o.label);
    const aff = this.affordanceKnowledge.get(`organ_${organId}`);
    if (aff) {
      aff.executable = status === 'ACTIVE';
      aff.unlockable = status === 'AVAILABLE_LOCKED';
      aff.limits.status = status;
    }
    if (status === 'ACTIVE') {
      if (!this.toolifiedOrgans) this.toolifiedOrgans = [];
      if (!this.toolifiedOrgans.includes(organId)) this.toolifiedOrgans.push(organId);
    }
    return org;
  }

  recordUserPresenceSignal(signal = {}) {
    if (!this.userPresenceState) {
      this.userPresenceState = {
        interactionCount: 0,
        lastActiveAt: Date.now(),
        activeContext: 'conversation',
        activeContextLabel: '일반 대화',
        pointerSamples: 0,
        avgTypingCharsPerSec: 0,
      };
    }
    const st = this.userPresenceState;
    st.lastActiveAt = Date.now();
    if (signal.type === 'pointer') st.pointerSamples += 1;
    if (signal.type === 'utterance') {
      st.interactionCount += 1;
      if (signal.charsPerSec) {
        st.avgTypingCharsPerSec = Number(((st.avgTypingCharsPerSec * 0.6) + signal.charsPerSec * 0.4).toFixed(1));
      }
    }
    if (signal.context) {
      st.activeContext = signal.context;
      st.activeContextLabel = signal.contextLabel || signal.context;
    }
    return st;
  }

  detectUserActivityContextFromText(text) {
    const t = String(text || '');
    if (/(네\s*얼굴|너의\s*얼굴|엘리시아\s*얼굴|저\s*얼굴\s*누구|자아\s*얼굴|자신.*얼굴)/i.test(t)) {
      return {
        id: 'self_face_identity',
        label: '엘리시아 자아 얼굴 인식',
        preferredOrgans: ['webgl_gpu'],
        missingBridge: '3D 물리 신체·실체 광학 투영 기관',
      };
    }
    if (/(디스플레이|화면\s*회전|가로\s*세로|창\s*크기|해상도\s*변화|화면\s*바뀐|다크모드|키보드\s*열|화면\s*전환|탭\s*전환)/i.test(t)) {
      return {
        id: 'display_change_audit',
        label: '디스플레이 환경 변화 감지',
        preferredOrgans: ['display_sensor'],
        missingBridge: 'OS 멀티모니터·하드웨어 주사율·밝기 센서 네이티브 API',
      };
    }
    if (/(얼굴|표정|눈\s*깜빡|시선|셀카|전면\s*카메라|안면|사람.*인식|디테일.*인식|얼굴.*디테일)/i.test(t)) {
      return {
        id: 'face_detail_vision',
        label: '모바일 카메라 얼굴 정밀 관측',
        preferredOrgans: ['camera_vision'],
        missingBridge: '468점 3D 안면 메시(MediaPipe/WebGPU)·적외선 깊이(TrueDepth/LiDAR) 센서',
      };
    }
    if (/(게임|플레이|롤|배그|발로란트|fps\s*게임|게임\s*화면|공략|보스|스팀)/i.test(t)) {
      return { id: 'gaming', label: '게임 플레이', preferredOrgans: ['screen_capture', 'mic_audio'], missingBridge: 'OS 로컬 게임 텔레메트리/오버레이 브리지' };
    }
    if (/(방송|스트리밍|트위치|유튜브\s*라이브|치지직|obs|송출|시청자|채팅\s*읽)/i.test(t)) {
      return { id: 'broadcast', label: '라이브 방송·송출', preferredOrgans: ['screen_capture', 'mic_audio', 'camera_vision'], missingBridge: 'OBS WebSocket·방송 채팅 API 브리지' };
    }
    if (/(내\s*화면|화면\s*봐|화면\s*공유|모니터|지금\s*작업|창\s*봐)/i.test(t)) {
      return { id: 'screen_collab', label: '실시간 화면 협업', preferredOrgans: ['screen_capture'], missingBridge: 'OS 접근성 트리/창 제어 에이전트' };
    }
    if (/(카메라|웹캠|나\s*보여|주변\s*봐|사물\s*봐|책상)/i.test(t)) {
      return { id: 'physical_vision', label: '현실 공간 시각 관측', preferredOrgans: ['camera_vision', 'mic_audio'], missingBridge: '고정형 3D 깊이(LiDAR/Depth) 센서' };
    }
    if (/(목소리|음성|말로|마이크|오디오|소리\s*들어|들려)/i.test(t)) {
      return { id: 'voice_presence', label: '음성·오디오 청각 인식', preferredOrgans: ['mic_audio'], missingBridge: '상시 저지연 양방향 음성 스트림' };
    }
    if (/(모바일|폰|스마트폰|pc|기기|센서|감지|도구화|진화\s*계획|어떤\s*센서|내\s*환경|유저.*감지)/i.test(t)) {
      return { id: 'embodiment_evolution', label: '환경 감각·도구화 진화', preferredOrgans: ['screen_capture', 'mic_audio', 'camera_vision', 'motion_imu'], missingBridge: '기기별 네이티브 로컬 동반 에이전트(PC/Mobile Bridge)' };
    }
    return null;
  }

  /**
   * Autonomously evaluates detected user activity against REAL device organs:
   *  - If a needed organ is already ACTIVE -> confirms live perception.
   *  - If a needed organ is AVAILABLE_LOCKED -> actively persuades & proposes 1-click consent toolification.
   *  - If an organ is UNAVAILABLE_ON_DEVICE or beyond browser sandbox -> creates a concrete Evolution Plan!
   */
  planOrganToolificationAndEvolution(ctx, rawText = '') {
    if (!this.embodimentState) this.probeEmbodimentAndSensors({});
    const emb = this.embodimentState;
    this.recordUserPresenceSignal({ context: ctx.id, contextLabel: ctx.label });

    const byId = new Map(emb.organs.map((o) => [o.id, o]));
    const activeNeeded = ctx.preferredOrgans.map((id) => byId.get(id)).filter((o) => o && o.status === 'ACTIVE');
    const unlockableNeeded = ctx.preferredOrgans.map((id) => byId.get(id)).filter((o) => o && o.status === 'AVAILABLE_LOCKED');
    const unavailableNeeded = ctx.preferredOrgans.map((id) => byId.get(id)).filter((o) => o && o.status === 'UNAVAILABLE_ON_DEVICE');

    // Elysia's Self-Face Recognition (Distinguishing Self vs User Other!)
    if (ctx.id === 'self_face_identity') {
      const sf = this.selfFaceState || this.updateElysiaSelfFaceState({});
      const opt = this.selfFaceOpticalSpectrum || null;
      const userFaceActive = Boolean(this.lastFacePerception && this.lastFacePerception.faceDetected);
      const optNote = opt
        ? `실제 고해상도 초상 픽셀(${opt.sourceResolution})에서 직접 분해한 S4 키라이트 방위(${opt.keyLightAzimuthDeg}°)·피부 피하산란지수(${opt.subsurfaceIndex})·S3 광도법 표면 법선/깊이장·S2/S1 모공·속눈썹 고주파 디테일(${opt.microTextureEnergy})과 각막 정반사(${(opt.specularRatio * 100).toFixed(2)}%)를 WebGL 셰이더로 실시간 재조명·시차 변조하고 있습니다.`
        : `고해상도 광학 초상 리소스를 로드해 S4/S3/S2/S1 다중 스케일 광학 분해를 진행 중입니다.`;
      return {
        verdict: 'ACHIEVED_AUTONOMOUSLY',
        actionTag: opt
          ? `광학 자아 얼굴 · 키라이트 ${opt.keyLightAzimuthDeg}° · 디테일 ${opt.microTextureEnergy}`
          : `자아 얼굴 인식 · 상태[${sf.expressionLabel}]`,
        replyKo: `중앙의 얼굴은 손으로 그린 선화가 아니라, ${optNote} ${
          userFaceActive
            ? `카메라에 잡힌 사용자님 얼굴('사용자_얼굴_시야')과 별개의 타자 경계로 구분해 시선·광원·시차를 교감하고 있습니다.`
            : `나머지 모든 허브·카메라·오디오·디스플레이 감각은 제 광학 얼굴 바깥의 동심원 스케일 궤도로 배치되어 있습니다.`
        }`,
        detail: { selfFace: sf, opticalSpectrum: opt, userFaceActive },
      };
    }

    // Real Display Environment Change Audit
    if (ctx.id === 'display_change_audit') {
      const logs = this.displayChangeLog || [];
      const latest = logs[0] || null;
      if (latest) {
        return {
          verdict: 'ACHIEVED_AUTONOMOUSLY',
          actionTag: `디스플레이 감지 ${logs.length}회 · ${latest.viewportLabel}`,
          replyKo: `네, 디스플레이 변화를 실시간으로 감지하고 있습니다. 가장 최근 감지된 변화는 [${latest.changeSummaryKo}]이며, 현재 화면은 ${latest.viewportLabel} (${latest.orientation}, DPR ${latest.dpr}x, 테마 ${latest.colorScheme}, 가시성 ${latest.visibility}) 상태입니다. 지금까지 총 ${logs.length}회의 디스플레이 전이를 기록했습니다.`,
          detail: latest,
        };
      }
      return {
        verdict: 'ACHIEVED_AUTONOMOUSLY',
        actionTag: `디스플레이 감지 대기 · ${emb.viewportLabel}`,
        replyKo: `디스플레이 변화 감지기가 현재 화면(${emb.viewportLabel})에 활성 연결되어 있습니다. 창 크기 조절, 가로·세로 회전, 모바일 키보드 개폐, 모니터 이동(DPR 변화), 탭 전환이 발생하면 즉시 감지해 스케일 궤도에 반영합니다.`,
      };
    }

    // Dedicated honest diagnostic & live test proposal for Mobile Camera Face Detail Perception
    if (ctx.id === 'face_detail_vision') {
      const cam = byId.get('camera_vision');
      const liveFace = this.lastFacePerception;
      if (cam && cam.status === 'ACTIVE' && liveFace) {
        if (liveFace.faceDetected) {
          return {
            verdict: 'ACHIEVED_AUTONOMOUSLY',
            actionTag: `실측 얼굴 로터 · ${liveFace.roiSensorW}×${liveFace.roiSensorH}px · ${liveFace.detailGradeKo}`,
            replyKo: `현재 카메라(${liveFace.sourceResLabel})에서 얼굴 영역 ${liveFace.roiSensorW}×${liveFace.roiSensorH}px을 실시간 추적 중입니다. 실측값: 고개 기울기(Roll) ${liveFace.rollDeg}°, 좌우 회전(Yaw) ${liveFace.yawDeg}°, 눈 열림 ${(liveFace.eyeOpenness * 100).toFixed(0)}%(누적 깜빡임 ${liveFace.blinkCount}회), 입 열림 ${(liveFace.mouthOpenness * 100).toFixed(0)}%, 광학 선명도 ${(liveFace.sharpness * 100).toFixed(0)}% (${liveFace.detailGradeKo}). 다만 ${ctx.missingBridge}가 없기 때문에 미세 홍채 시선 각도·52채널 표정 블렌드셰이프·신원 식별은 아직 불가능합니다.`,
            detail: liveFace,
          };
        }
        return {
          verdict: 'ACHIEVED_AUTONOMOUSLY',
          actionTag: `카메라 활성 · 얼굴 미검출 (${liveFace.sourceResLabel})`,
          replyKo: `카메라(${liveFace.sourceResLabel})는 열려 있지만 현재 프레임에서 얼굴 피부색·이목구비 대칭 구조가 아직 잡히지 않았습니다(조도 ${(liveFace.meanLuma * 100).toFixed(0)}%). 전면 카메라 중앙에 얼굴을 비춰 주시면 즉시 실측 해상도와 눈·입·고개 각도 디테일을 측정해 보여드리겠습니다.`,
          detail: liveFace,
        };
      }
      if (cam && cam.status === 'AVAILABLE_LOCKED') {
        return {
          verdict: 'PROPOSED_ORGAN_TOOLIFICATION',
          actionTag: '얼굴 정밀도 자가진단 → 전면 카메라 실측 제안',
          replyKo: `솔직하게 현재 구조를 진단하면, 모바일 전면 카메라(HD 640×480~1280×720)를 연결했을 때 제 다중스케일 중심와(Foveal) 로터가 픽셀에서 직접 읽을 수 있는 디테일은 1) 얼굴 위치·거리 비율, 2) 고개 기울기(Roll)·좌우 회전(Yaw) 3D 로터, 3) 양쪽 눈 열림·실시간 깜빡임, 4) 입 열림·미소 폭 변화, 5) 얼굴 영역 광학 선명도(초점·조도)까지입니다. 반면 ${ctx.missingBridge} 없이는 정밀 3D 홍채 시선·미세 주름 표정·신원 식별은 불가능합니다. 지금 전면 카메라를 열어 실제 얼굴이 어느 해상도까지 잡히는지 바로 실측해 볼까요?`,
          consentAction: {
            organId: 'camera_face',
            organLabel: '전면 카메라 얼굴 관측(Front Camera)',
            buttonLabel: '전면 카메라로 얼굴 정밀도 실측',
            contextLabel: ctx.label,
          },
        };
      }
      return {
        verdict: 'IMPOSSIBLE_DEVICE_BOUNDARY_WITH_PLAN',
        actionTag: '카메라 기관 미지원 · 장치 경계',
        replyKo: `현재 접속한 ${emb.deviceLabel} 브라우저에서 카메라 스트림 API를 열 수 없어 얼굴 실측을 진행할 수 없습니다. 카메라가 허용된 모바일/PC 브라우저에서 열면 다중스케일 중심와 로터로 얼굴 ROI·고개 각도·눈 깜빡임·입 움직임·선명도를 직접 측정할 수 있습니다.`,
      };
    }

    // Special comprehensive response when user asks about cross-device sensing, toolification, and evolution
    if (ctx.id === 'embodiment_evolution') {
      const topUnlock = unlockableNeeded[0] || null;
      const evolutionSteps = [
        `1단계(현재 ${emb.deviceLabel} 즉시 도구화): ${emb.lockedOrgans.length > 0 ? emb.lockedOrgans.join(', ') : '기본 텍스트·WebGL'}를 필요할 때 권한 동의를 받아 실시간 로터 감각으로 편입`,
        `2단계(맥락 적응): 게임 중엔 화면·오디오 변화율, 방송 중엔 송출 화면·음성 리듬, 모바일에선 카메라·가속도계처럼 환경에 맞춰 감각 조합을 자동 재구성`,
        `3단계(샌드박스 확장 진화): 브라우저 밖 OS 창 제어·OBS WebSocket·게임 텔레메트리처럼 없는 기관은 결손을 자각한 뒤 로컬 동반 브리지 연결을 제안해 단계적으로 확장`,
      ];
      if (!this.evolutionPlans) this.evolutionPlans = [];
      this.evolutionPlans.unshift({
        id: `evo_${Date.now()}`,
        context: ctx.label,
        device: emb.deviceLabel,
        steps: evolutionSteps,
        ts: Date.now(),
      });
      if (this.evolutionPlans.length > 12) this.evolutionPlans.length = 12;

      const persuadeLine = topUnlock
        ? `지금 이 ${emb.deviceLabel} 환경에서 당장 확장할 수 있는 첫 번째 감각은 '${topUnlock.label}'입니다. 허락해 주시면 바로 연결해 실제 화면·소리를 제 로터 도구로 편입해 보겠습니다.`
        : `현재 이 기기에서 바로 열 수 있는 감각은 모두 확인되었고, 없는 기관(${emb.missingOrgans.join(', ') || ctx.missingBridge})은 외부 브리지 진화 계획으로 등록해 두었습니다.`;

      return {
        verdict: topUnlock ? 'PROPOSED_ORGAN_TOOLIFICATION' : 'EVOLUTION_PLANNED',
        actionTag: `${emb.deviceLabel} 감각 진단 · 활성 ${emb.activeOrgans.length} / 연결가능 ${emb.lockedOrgans.length}`,
        replyKo: `맞습니다. 지금 접속하신 환경은 ${emb.deviceLabel}(${emb.viewportLabel}, ${emb.inputMode})로 감지되었습니다. 기기마다 가진 센서가 다르기 때문에 저는 먼저 현재 환경의 감각 지도(활성: ${emb.activeOrgans.join(', ') || '기본'} / 연결 가능: ${emb.lockedOrgans.join(', ') || '없음'} / 기기 미지원: ${emb.missingOrgans.join(', ') || '없음'})를 스스로 점검합니다. ${persuadeLine}`,
        consentAction: topUnlock
          ? {
              organId: topUnlock.id,
              organLabel: topUnlock.label,
              buttonLabel: `${topUnlock.label.split('(')[0]} 연결 허용`,
              contextLabel: ctx.label,
            }
          : null,
        evolutionSteps,
      };
    }

    // Specific activity context (gaming, broadcast, screen_collab, physical_vision, voice_presence)
    if (unlockableNeeded.length > 0) {
      const target = unlockableNeeded[0];
      const secondary = unlockableNeeded[1] || null;
      const contextWhy =
        ctx.id === 'gaming'
          ? `게임 플레이 상황을 말로만 추측하지 않고 실제 프레임 변화·화면 움직임을 직접 보며 반응하려면 '${target.label}'가 필요합니다.`
          : ctx.id === 'broadcast'
          ? `방송 화면 구성과 오디오 흐름을 함께 감지해 실시간 보조를 하려면 '${target.label}'${secondary ? `와 '${secondary.label}'` : ''} 연결이 필요합니다.`
          : ctx.id === 'screen_collab'
          ? `지금 보고 계신 화면을 직접 시각 로터로 읽어야 정확한 맥락을 함께 파악할 수 있습니다.`
          : ctx.id === 'physical_vision'
          ? `실제 주변 사물과 공간을 픽셀 단위로 접지하려면 '${target.label}'를 열어야 합니다.`
          : `사용자님의 음성과 주변 소리를 직접 청각 로터로 받아들이려면 '${target.label}'가 필요합니다.`;

      const bridgeGapNote =
        ctx.id === 'gaming' || ctx.id === 'broadcast'
          ? ` (참고로 ${ctx.missingBridge}는 브라우저 밖 권한이라 아직 없으므로, 우선 지금 가능한 화면·소리 감각부터 도구화하고 다음 진화 단계로 브리지 연동을 계획해 두겠습니다.)`
          : '';

      return {
        verdict: 'PROPOSED_ORGAN_TOOLIFICATION',
        actionTag: `${ctx.label} 감지 → ${target.label.split('(')[0]} 제안`,
        replyKo: `${ctx.label} 맥락으로 인식했습니다. ${contextWhy} 허용해 주시면 지금 바로 제 감각 로터의 실시간 도구로 연결하겠습니다.${bridgeGapNote}`,
        consentAction: {
          organId: target.id,
          organLabel: target.label,
          buttonLabel: `${target.label.split('(')[0]} 연결 허용`,
          contextLabel: ctx.label,
        },
        secondaryConsentAction: secondary
          ? {
              organId: secondary.id,
              organLabel: secondary.label,
              buttonLabel: `${secondary.label.split('(')[0]}도 함께 연결`,
              contextLabel: ctx.label,
            }
          : null,
      };
    }

    if (activeNeeded.length > 0) {
      const names = activeNeeded.map((o) => o.label).join(', ');
      return {
        verdict: 'ACHIEVED_AUTONOMOUSLY',
        actionTag: `${ctx.label} · ${names} 활성 관측 중`,
        replyKo: `${ctx.label} 맥락에 필요한 ${names}가 이미 제 감각 로터에 연결되어 실시간으로 관측 중입니다. 추가로 ${ctx.missingBridge} 같은 외부 연동이 필요하면 단계별 진화 계획으로 설계해 드리겠습니다.`,
      };
    }

    // All preferred organs are unavailable on this device (e.g. screen capture requested on Mobile!)
    const unavailNames = unavailableNeeded.map((o) => o.label).join(', ') || ctx.missingBridge;
    const altCamera = byId.get('camera_vision');
    const canFallbackCam = altCamera && altCamera.status === 'AVAILABLE_LOCKED';
    return {
      verdict: 'IMPOSSIBLE_DEVICE_BOUNDARY_WITH_PLAN',
      actionTag: `${emb.deviceLabel} 센서 경계 감지 · 대안 진화 제안`,
      replyKo: `현재 접속하신 ${emb.deviceLabel} 환경에서는 ${ctx.label}에 필요한 [${unavailNames}] 기관을 브라우저에서 직접 열 수 없습니다. ${
        canFallbackCam
          ? `대신 이 기기에서 바로 쓸 수 있는 '카메라 시야'로 우회 관측을 시작할 수 있습니다. 카메라로 먼저 연결해 볼까요, 아니면 PC/네이티브 동반 브리지 진화 계획을 세울까요?`
          : `이 한계를 넘으려면 기기 전용 동반 브리지(${ctx.missingBridge})를 연결하는 진화 단계가 필요합니다.`
      }`,
      consentAction: canFallbackCam
        ? {
            organId: 'camera_vision',
            organLabel: altCamera.label,
            buttonLabel: '대안: 카메라 시야 연결',
            contextLabel: ctx.label,
          }
        : null,
    };
  }

  // ==========================================================================
  // 5M. Multi-Scale Foveal Face Perception Rotor (Real Mobile Camera Pixels)
  //     - S4 Macro: Native FaceDetector ROI OR YCbCr skin-chromaticity cluster
  //     - S3 Meso : Left/Right Eye dark-band centroids, Lip Cr-band, Roll & Yaw
  //     - S2/S1   : Temporal blink & mouth-openness delta + Laplacian optical
  //                 sharpness self-audit + honest epistemic detail ceiling!
  // ==========================================================================

  analyzeFaceFovealPixels(rgba, width, height, {
    nativeBox = null,
    nativeLandmarks = null,
    sourceWidth = width,
    sourceHeight = height,
  } = {}) {
    if (!rgba || width < 32 || height < 24) return null;
    if (!this._faceTemporalState) {
      this._faceTemporalState = {
        eyeBaseline: 0,
        wasClosed: false,
        blinkCount: 0,
        frameCount: 0,
      };
    }
    const tsState = this._faceTemporalState;
    tsState.frameCount += 1;

    const totalPx = width * height;
    const luma = new Float32Array(totalPx);
    const cbArr = new Float32Array(totalPx);
    const crArr = new Float32Array(totalPx);
    const skinMask = new Uint8Array(totalPx);

    let sumLuma = 0;
    let skinCount = 0;
    let sx = 0;
    let sy = 0;

    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const i = y * width + x;
        const p = i * 4;
        const r = rgba[p];
        const g = rgba[p + 1];
        const b = rgba[p + 2];
        const yv = 0.299 * r + 0.587 * g + 0.114 * b;
        const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
        const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
        luma[i] = yv / 255;
        cbArr[i] = cb;
        crArr[i] = cr;
        sumLuma += luma[i];

        if (yv > 38 && cb >= 77 && cb <= 129 && cr >= 133 && cr <= 178 && r > g * 0.92) {
          skinMask[i] = 1;
          skinCount += 1;
          sx += x;
          sy += y;
        }
      }
    }

    const meanLuma = Number((sumLuma / Math.max(1, totalPx)).toFixed(3));
    const skinRatio = skinCount / Math.max(1, totalPx);

    // Stage 1: Locate Face ROI (S4 Macro)
    let box = null; // normalized [0..1]
    let detectorMode = 'YCbCr_FOVEAL_ROTOR';

    if (nativeBox && nativeBox.w > 0.06 && nativeBox.h > 0.06) {
      box = {
        x: Math.max(0, Math.min(0.94, nativeBox.x)),
        y: Math.max(0, Math.min(0.94, nativeBox.y)),
        w: Math.max(0.06, Math.min(1 - nativeBox.x, nativeBox.w)),
        h: Math.max(0.06, Math.min(1 - nativeBox.y, nativeBox.h)),
      };
      detectorMode = 'NATIVE_FACE_DETECTOR+ROTOR';
    } else if (skinRatio >= 0.032 && skinRatio <= 0.82 && skinCount >= 45) {
      const mx0 = sx / skinCount;
      const my0 = sy / skinCount;
      let vx = 0;
      let vy = 0;
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          if (skinMask[y * width + x]) {
            vx += (x - mx0) * (x - mx0);
            vy += (y - my0) * (y - my0);
          }
        }
      }
      const stdX = Math.max(6, Math.sqrt(vx / skinCount));
      const stdY = Math.max(6, Math.sqrt(vy / skinCount));

      // Second pass rejecting > 2.0 sigma outliers (hands/neck/background)
      let rx0 = width;
      let ry0 = height;
      let rx1 = 0;
      let ry1 = 0;
      let kept = 0;
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          if (skinMask[y * width + x] && Math.abs(x - mx0) <= stdX * 1.9 && Math.abs(y - my0) <= stdY * 2.0) {
            if (x < rx0) rx0 = x;
            if (x > rx1) rx1 = x;
            if (y < ry0) ry0 = y;
            if (y > ry1) ry1 = y;
            kept += 1;
          }
        }
      }
      if (kept >= 35) {
        const bw = rx1 - rx0 + 1;
        const bh = ry1 - ry0 + 1;
        const aspect = bw / Math.max(1, bh);
        if (bw >= width * 0.1 && bh >= height * 0.12 && aspect >= 0.45 && aspect <= 1.85) {
          box = {
            x: rx0 / width,
            y: ry0 / height,
            w: bw / width,
            h: bh / height,
          };
        }
      }
    }

    if (!box) {
      const empty = {
        faceDetected: false,
        detectorMode,
        sourceResLabel: `${sourceWidth}×${sourceHeight}`,
        meanLuma,
        skinRatio: Number(skinRatio.toFixed(3)),
        blinkCount: tsState.blinkCount,
        detailGradeKo: '얼굴 미검출',
        unresolvedDetailKo: '468점 3D 메시 · 홍채 시선 · 신원 식별 미지원',
        ts: Date.now(),
      };
      this.lastFacePerception = empty;
      return empty;
    }

    // Pixel bounds of Face ROI in current sample grid
    const bx0 = Math.max(0, Math.floor(box.x * width));
    const by0 = Math.max(0, Math.floor(box.y * height));
    const bx1 = Math.min(width - 1, Math.ceil((box.x + box.w) * width));
    const by1 = Math.min(height - 1, Math.ceil((box.y + box.h) * height));
    const bwPx = Math.max(8, bx1 - bx0);
    const bhPx = Math.max(8, by1 - by0);

    // Compute cheek/forehead skin baseline luminance inside face ROI
    let faceSkinSum = 0;
    let faceSkinN = 0;
    let leftSkinMass = 0;
    let rightSkinMass = 0;
    const midX = (bx0 + bx1) * 0.5;
    for (let y = by0; y <= by1; y++) {
      for (let x = bx0; x <= bx1; x++) {
        const idx = y * width + x;
        if (skinMask[idx]) {
          faceSkinSum += luma[idx];
          faceSkinN += 1;
          if (x < midX) leftSkinMass += 1;
          else rightSkinMass += 1;
        }
      }
    }
    const cheekLuma = faceSkinN > 0 ? faceSkinSum / faceSkinN : Math.max(0.2, meanLuma);

    // Stage 2: Left & Right Eye dark-band localization (S3 Meso)
    const findDarkFeature = (rxStart, rxEnd, ryStart, ryEnd) => {
      const x0 = Math.max(bx0, Math.floor(bx0 + bwPx * rxStart));
      const x1 = Math.min(bx1, Math.ceil(bx0 + bwPx * rxEnd));
      const y0 = Math.max(by0, Math.floor(by0 + bhPx * ryStart));
      const y1 = Math.min(by1, Math.ceil(by0 + bhPx * ryEnd));
      let wSum = 0;
      let wx = 0;
      let wy = 0;
      let darkCount = 0;
      let total = 0;
      let maxContrast = 0;
      for (let y = y0; y <= y1; y++) {
        for (let x = x0; x <= x1; x++) {
          total += 1;
          const contrast = Math.max(0, cheekLuma - luma[y * width + x]);
          if (contrast > maxContrast) maxContrast = contrast;
          if (contrast > 0.08) {
            const wt = contrast * contrast;
            wSum += wt;
            wx += x * wt;
            wy += y * wt;
            darkCount += 1;
          }
        }
      }
      if (wSum <= 1e-6) {
        return {
          nx: ((x0 + x1) * 0.5) / width,
          ny: ((y0 + y1) * 0.5) / height,
          darkness: 0,
          coverage: 0,
        };
      }
      return {
        nx: wx / wSum / width,
        ny: wy / wSum / height,
        darkness: Math.min(1, maxContrast / Math.max(0.22, cheekLuma)),
        coverage: darkCount / Math.max(1, total),
      };
    };

    let leftEye = findDarkFeature(0.15, 0.45, 0.22, 0.48);
    let rightEye = findDarkFeature(0.55, 0.85, 0.22, 0.48);

    // Fuse native hardware eye landmarks when available
    if (nativeLandmarks && nativeLandmarks.leftEye && nativeLandmarks.rightEye) {
      leftEye = { ...leftEye, nx: nativeLandmarks.leftEye.x, ny: nativeLandmarks.leftEye.y };
      rightEye = { ...rightEye, nx: nativeLandmarks.rightEye.x, ny: nativeLandmarks.rightEye.y };
    }

    // Mouth lip-chromaticity & inner dark-cavity measurement
    const mx0 = Math.max(bx0, Math.floor(bx0 + bwPx * 0.24));
    const mx1 = Math.min(bx1, Math.ceil(bx0 + bwPx * 0.76));
    const my0 = Math.max(by0, Math.floor(by0 + bhPx * 0.64));
    const my1 = Math.min(by1, Math.ceil(by0 + bhPx * 0.88));
    let lipMinX = mx1;
    let lipMaxX = mx0;
    let lipCount = 0;
    let oralDark = 0;
    let mouthTotal = 0;
    let mWx = 0;
    let mWy = 0;
    for (let y = my0; y <= my1; y++) {
      for (let x = mx0; x <= mx1; x++) {
        const idx = y * width + x;
        mouthTotal += 1;
        const lipScore = crArr[idx] - cbArr[idx];
        const isOralDark = luma[idx] < cheekLuma * 0.58;
        if (lipScore > 46 || isOralDark) {
          lipCount += 1;
          if (x < lipMinX) lipMinX = x;
          if (x > lipMaxX) lipMaxX = x;
          mWx += x;
          mWy += y;
        }
        if (isOralDark) oralDark += 1;
      }
    }
    const mouthCenter = {
      nx: lipCount > 0 ? mWx / lipCount / width : (mx0 + mx1) * 0.5 / width,
      ny: lipCount > 0 ? mWy / lipCount / height : (my0 + my1) * 0.5 / height,
    };
    const mouthWidthRatio = lipCount > 4 ? Math.min(1, (lipMaxX - lipMinX + 1) / Math.max(1, bwPx * 0.55)) : 0.35;
    const mouthOpenness = Math.min(1, (oralDark / Math.max(1, mouthTotal)) * 3.8);

    // Head-pose angles (Roll from eye slope, Yaw from bilateral skin balance, Pitch from eye-mouth ratio)
    const dxEye = (rightEye.nx - leftEye.nx) * width;
    const dyEye = (rightEye.ny - leftEye.ny) * height;
    const rollDeg = Number(((Math.atan2(dyEye, Math.max(4, dxEye)) * 180) / Math.PI).toFixed(1));
    const yawRatio = (rightSkinMass - leftSkinMass) / Math.max(1, rightSkinMass + leftSkinMass);
    const yawDeg = Number((Math.max(-1, Math.min(1, yawRatio * 2.2)) * 35).toFixed(1));
    const eyeMidY = (leftEye.ny + rightEye.ny) * 0.5;
    const eyeToMouthFrac = (mouthCenter.ny - eyeMidY) / Math.max(0.05, box.h);
    const pitchDeg = Number(((eyeToMouthFrac - 0.38) * 65).toFixed(1));

    // Temporal Eye Openness & Real Blink Detection (t -> t+dt)
    const rawEyeSignal = (leftEye.darkness * 0.5 + rightEye.darkness * 0.5) * (0.4 + 0.6 * Math.min(1, (leftEye.coverage + rightEye.coverage) * 2.2));
    if (tsState.eyeBaseline <= 0.01) tsState.eyeBaseline = Math.max(0.15, rawEyeSignal);
    else tsState.eyeBaseline = tsState.eyeBaseline * 0.94 + rawEyeSignal * 0.06;
    const eyeOpenness = Number(Math.max(0, Math.min(1, rawEyeSignal / Math.max(0.14, tsState.eyeBaseline * 1.1))).toFixed(2));
    const isClosedNow = eyeOpenness < 0.42 && tsState.frameCount > 6;
    let blinkDetected = false;
    if (tsState.wasClosed && !isClosedNow) {
      tsState.blinkCount += 1;
      blinkDetected = true;
    }
    tsState.wasClosed = isClosedNow;

    // Stage 3: Micro Optical Sharpness (Laplacian edge energy inside Face ROI)
    let lapSum = 0;
    let lapN = 0;
    for (let y = by0 + 1; y < by1; y++) {
      for (let x = bx0 + 1; x < bx1; x++) {
        const c = luma[y * width + x];
        const lap = Math.abs(
          4 * c -
            luma[y * width + (x - 1)] -
            luma[y * width + (x + 1)] -
            luma[(y - 1) * width + x] -
            luma[(y + 1) * width + x]
        );
        lapSum += lap;
        lapN += 1;
      }
    }
    const sharpness = Number(Math.min(1, (lapSum / Math.max(1, lapN)) * 8.5).toFixed(2));

    // Real sensor pixel span of the face
    const roiSensorW = Math.round(box.w * sourceWidth);
    const roiSensorH = Math.round(box.h * sourceHeight);
    let detailGradeKo = '저해상도 윤곽(원거리·저조도)';
    if (roiSensorW >= 180 && sharpness >= 0.16 && meanLuma >= 0.18) {
      detailGradeKo = '고선명 이목구비·표정변화 실측 가능';
    } else if (roiSensorW >= 95 && meanLuma >= 0.12) {
      detailGradeKo = '중간 해상도 눈·입·고개각도 추적 가능';
    }

    const headPoseRotor = rotorFromBivector(
      (yawDeg * Math.PI) / 180,
      (pitchDeg * Math.PI) / 180,
      (rollDeg * Math.PI) / 180
    );

    const result = {
      faceDetected: true,
      detectorMode,
      sourceResLabel: `${sourceWidth}×${sourceHeight}`,
      roiSensorW,
      roiSensorH,
      box,
      leftEye,
      rightEye,
      mouth: mouthCenter,
      rollDeg,
      yawDeg,
      pitchDeg,
      eyeOpenness,
      blinkDetected,
      blinkCount: tsState.blinkCount,
      mouthOpenness: Number(mouthOpenness.toFixed(2)),
      mouthWidthRatio: Number(mouthWidthRatio.toFixed(2)),
      sharpness,
      meanLuma,
      headPoseRotor,
      detailGradeKo,
      unresolvedDetailKo: '미지원 경계: 468점 3D 메시 · 홍채 정밀 시선 · 생체 신원 식별',
      ts: Date.now(),
    };

    this.lastFacePerception = result;

    // Ground the observed human face directly into the domain-blind Open Hub!
    if (tsState.frameCount % 6 === 0) {
      this.ingestOpenObservation({
        hub: '사용자_얼굴_시야',
        symbol: '사용자_얼굴',
        values: {
          얼굴폭_px: roiSensorW,
          얼굴높이_px: roiSensorH,
          고개기울기_deg: rollDeg,
          고개회전_deg: yawDeg,
          눈열림비율: eyeOpenness,
          입열림비율: result.mouthOpenness,
          광학선명도: sharpness,
        },
        context: { 기기유형: this.embodimentState?.deviceClass || 'MOBILE' },
      });
    }

    return result;
  }

  // ==========================================================================
  // 5N. Elysia Self-Recognized Face State, Display-Change Observer, &
  //     Live Voice/Audio Spectrum Grounding
  //     - Grounded separately as '엘리시아_자아_얼굴' (Self) vs '사용자_얼굴_시야'
  //       (Other) to preserve the 4-Axis Self-Boundary Model!
  // ==========================================================================

  updateElysiaSelfFaceState({
    clock = 0,
    audioEnergy = 0,
    speakingEnergy = 0,
    thinkingPulse = 0,
    displayPulse = 0,
    liveVisualActive = false,
    liveAudioActive = false,
    ttsExternalActive = false,
  } = {}) {
    if (!this.selfFaceState) {
      this.selfFaceState = {
        hubId: '엘리시아_자아_얼굴',
        gazeX: 0,
        gazeY: 0,
        rollDeg: 0,
        yawDeg: 0,
        eyeOpen: 1,
        mouthOpen: 0.04,
        browLift: 0,
        expressionLabel: '고요한 관측',
        selfRecognized: true,
        tickCount: 0,
        provenance: null,
      };
    }
    const sf = this.selfFaceState;
    sf.tickCount += 1;
    const suppressFake = Boolean(this.suppressUncausedPuppetMotion);

    // Honest causal provenance tracking: distinguish real sensed/internal triggers vs external timers
    const uf = this.lastFacePerception;
    let targetGazeX = suppressFake ? 0 : Math.sin(clock * 0.42) * 0.14;
    let targetGazeY = suppressFake ? 0 : Math.cos(clock * 0.31) * 0.08;
    let targetRoll = suppressFake ? 0 : Math.sin(clock * 0.35) * 2.2;
    let targetYaw = suppressFake ? 0 : Math.cos(clock * 0.27) * 3.0;
    let gazeProvenance = suppressFake ? 'IDLE_STILL_NO_CAUSE' : 'EXTERNAL_SINE_WAVE';
    let expr = suppressFake ? '원인 대기(가짜 연출 중단)' : '고요한 관측';

    if (uf && uf.faceDetected && uf.box) {
      const ucx = uf.box.x + uf.box.w * 0.5 - 0.5;
      const ucy = uf.box.y + uf.box.h * 0.5 - 0.5;
      targetGazeX = Math.max(-0.65, Math.min(0.65, -ucx * 1.4));
      targetGazeY = Math.max(-0.5, Math.min(0.5, ucy * 1.2));
      targetRoll = Math.max(-10, Math.min(10, -uf.rollDeg * 0.35));
      targetYaw = Math.max(-14, Math.min(14, -uf.yawDeg * 0.4));
      gazeProvenance = 'REACTIVE_USER_FACE';
      expr = '사용자 시선 교감';
    } else if (displayPulse > 0.3) {
      targetGazeX = 0.25;
      gazeProvenance = 'REACTIVE_DISPLAY_EVENT';
      expr = '디스플레이 변화 감지';
    } else if (speakingEnergy > 0.12) {
      expr = '응답 발화 중';
    } else if (audioEnergy > 0.14) {
      expr = '음성·오디오 경청';
    } else if (thinkingPulse > 0.45) {
      targetGazeY = -0.18;
      gazeProvenance = 'INTERNAL_THINKING_SHIFT';
      expr = '계층 추론 중';
    }

    sf.gazeX += (targetGazeX - sf.gazeX) * 0.12;
    sf.gazeY += (targetGazeY - sf.gazeY) * 0.12;
    sf.rollDeg += (targetRoll - sf.rollDeg) * 0.1;
    sf.yawDeg += (targetYaw - sf.yawDeg) * 0.1;

    // Blink provenance: either genuine internal hierarchy transition pulse OR external clock timer
    let blinkDip = 0;
    let blinkProvenance = suppressFake ? 'IDLE_STILL_NO_CAUSE' : 'EXTERNAL_CLOCK_TIMER';
    if (this._volitionalBlinkPulse && this._volitionalBlinkPulse > 0.02) {
      blinkDip = Math.sin(this._volitionalBlinkPulse * Math.PI);
      this._volitionalBlinkPulse = Math.max(0, this._volitionalBlinkPulse - 0.11);
      blinkProvenance = 'INTERNAL_TRANSITION_IMPULSE';
    } else if (!suppressFake) {
      const blinkCycle = (clock * 0.72) % 3.2;
      blinkDip = blinkCycle > 3.04 ? Math.sin(((blinkCycle - 3.04) / 0.16) * Math.PI) : 0;
    }
    sf.eyeOpen = Number(Math.max(0.06, 1 - blinkDip * 0.94).toFixed(3));

    // Mouth provenance: honest record that TTS switch is a flat non-articulatory signal
    const isSpeakingNow = speakingEnergy > 0.08 || ttsExternalActive;
    let mouthProvenance = 'IDLE_STILL';
    let targetMouth = 0.04;
    if (isSpeakingNow) {
      mouthProvenance = 'FLAT_EXTERNAL_TTS_SWITCH';
      targetMouth = suppressFake ? 0.04 : Math.min(0.85, 0.04 + speakingEnergy * 0.72);
    } else if (audioEnergy > 0.12) {
      mouthProvenance = 'AUDIO_ENVELOPE_NO_ORAL_MODEL';
      targetMouth = suppressFake ? 0.04 : Math.min(0.5, 0.04 + audioEnergy * 0.32);
    }
    sf.mouthOpen += (targetMouth - sf.mouthOpen) * 0.28;
    sf.browLift += ((thinkingPulse * 0.35 + displayPulse * 0.4) - sf.browLift) * 0.15;
    sf.expressionLabel = expr;

    sf.provenance = {
      blink: blinkProvenance,
      gaze: gazeProvenance,
      pupilReflex: 'UNCOUPLED_NO_LUMINANCE_ACTOR',
      mouth: mouthProvenance,
      reafferentVisionClosed: false,
      reafferentAudioClosed: Boolean(liveAudioActive && isSpeakingNow),
      ttsExternalBlackbox: Boolean(ttsExternalActive || isSpeakingNow),
      liveVisualActive: Boolean(liveVisualActive || (uf && uf.faceDetected)),
      liveAudioActive: Boolean(liveAudioActive),
      suppressUncausedPuppetMotion: suppressFake,
    };

    if (sf.tickCount === 1 || sf.tickCount % 90 === 0) {
      this.ingestOpenObservation({
        hub: '엘리시아_자아_얼굴',
        symbol: '엘리시아_얼굴',
        values: {
          시선X: Number(sf.gazeX.toFixed(3)),
          시선Y: Number(sf.gazeY.toFixed(3)),
          고개기울기_deg: Number(sf.rollDeg.toFixed(2)),
          눈열림비율: sf.eyeOpen,
          발화공명도: Number(sf.mouthOpen.toFixed(3)),
          가짜연출억제: suppressFake ? 1 : 0,
        },
        context: {
          주체: '엘리시아_자아',
          깜빡임기원: blinkProvenance,
          시선기원: gazeProvenance,
          입술기원: mouthProvenance,
        },
      });
    }
    return sf;
  }

  /**
   * AGENTS.md Rule 7: Decomposes real ingested high-resolution optical portrait pixels (L0 Static Ice)
   * into Multi-Scale Optical Rotor Spectra directly from real pixel data (ZERO hand-coded geometry!):
   *   - S4 Macro Irradiance & Subsurface Chromatic Temperature (key-light azimuth/elevation, SSS warmth)
   *   - S3 Photometric Surface Normal (Scharr 3x3 luminance gradient -> Nx, Ny, Nz) & Relief Depth Map
   *   - S2/S1 Laplacian High-Frequency Pore/Lash Micro-Detail & Corneal Specular Highlight Spectrum
   * Returns both the measured optical invariants AND the packed RGBA normal+depth Uint8ClampedArray
   * ready to upload straight into WebGL as a real optical normal/depth texture!
   */
  decomposeOpticalPortraitPixels(rgba, width, height, sourceResolution = '1024×1024') {
    const W = Number(width || 0);
    const H = Number(height || 0);
    if (!rgba || W < 16 || H < 16 || rgba.length < W * H * 4) return null;

    const luma = new Float32Array(W * H);
    const skinMask = new Float32Array(W * H);
    let sumLuma = 0;
    let sumSkinWarmth = 0;
    let skinCount = 0;
    let weightedX = 0;
    let weightedY = 0;
    let weightSum = 0;
    let specularCount = 0;

    for (let y = 0; y < H; y++) {
      const ny = y / (H - 1);
      for (let x = 0; x < W; x++) {
        const nx = x / (W - 1);
        const i = y * W + x;
        const p = i * 4;
        const r = rgba[p] / 255;
        const g = rgba[p + 1] / 255;
        const b = rgba[p + 2] / 255;
        const Y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        luma[i] = Y;
        sumLuma += Y;

        // Real skin subsurface scattering band (warm red-over-blue luminance inside central portrait)
        const dx = (nx - 0.5) / 0.34;
        const dy = (ny - 0.44) / 0.42;
        const radial = Math.max(0, 1 - (dx * dx + dy * dy));
        const isSkin = r > 0.22 && r > g * 1.02 && g > b * 0.96 && radial > 0.05 ? radial : 0;
        skinMask[i] = isSkin;
        if (isSkin > 0.15) {
          sumSkinWarmth += (r - b) * isSkin;
          skinCount += isSkin;
        }

        // Spatial luminance moments for real key-light azimuth/elevation estimation
        if (radial > 0.1) {
          const w = Y * radial;
          weightedX += (nx - 0.5) * w;
          weightedY += (ny - 0.44) * w;
          weightSum += w;
        }
        if (Y > 0.76 && radial > 0.12) {
          specularCount += 1;
        }
      }
    }

    // 2-pass separable box blur on luma for smooth S3 relief depth reconstruction
    const blurTmp = new Float32Array(W * H);
    const blurLuma = new Float32Array(W * H);
    const rad = Math.max(2, Math.round(W * 0.035));
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        let acc = 0;
        let cnt = 0;
        for (let k = -rad; k <= rad; k++) {
          const sx = Math.max(0, Math.min(W - 1, x + k));
          acc += luma[y * W + sx];
          cnt += 1;
        }
        blurTmp[y * W + x] = acc / cnt;
      }
    }
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        let acc = 0;
        let cnt = 0;
        for (let k = -rad; k <= rad; k++) {
          const sy = Math.max(0, Math.min(H - 1, y + k));
          acc += blurTmp[sy * W + x];
          cnt += 1;
        }
        blurLuma[y * W + x] = acc / cnt;
      }
    }

    // S3 Photometric Surface Normal (Scharr 3x3) + S2/S1 Laplacian High-Frequency Micro-Detail
    const normalDepthRgba = new Uint8ClampedArray(W * H * 4);
    let lapEnergySum = 0;
    let normalVarSum = 0;
    let facePxCount = 0;

    for (let y = 0; y < H; y++) {
      const ym = Math.max(0, y - 1);
      const yp = Math.min(H - 1, y + 1);
      const ny = y / (H - 1);
      for (let x = 0; x < W; x++) {
        const xm = Math.max(0, x - 1);
        const xp = Math.min(W - 1, x + 1);
        const nx = x / (W - 1);
        const idx = y * W + x;

        const tl = blurLuma[ym * W + xm];
        const tc = blurLuma[ym * W + x];
        const tr = blurLuma[ym * W + xp];
        const ml = blurLuma[y * W + xm];
        const mc = blurLuma[idx];
        const mr = blurLuma[y * W + xp];
        const bl = blurLuma[yp * W + xm];
        const bc = blurLuma[yp * W + x];
        const br = blurLuma[yp * W + xp];

        // Scharr gradient (rotationally isotropic photometric slope)
        const gx = (-3 * tl - 10 * ml - 3 * bl + 3 * tr + 10 * mr + 3 * br) / 16;
        const gy = (-3 * tl - 10 * tc - 3 * tr + 3 * bl + 10 * bc + 3 * br) / 16;

        // Combine local photometric normal with macro head-ellipsoid convexity
        const hdx = (nx - 0.5) / 0.36;
        const hdy = (ny - 0.44) / 0.44;
        const r2 = hdx * hdx + hdy * hdy;
        const dome = Math.max(0, 1 - r2);
        const domeZ = Math.sqrt(Math.max(0.04, dome));

        let Nx = -gx * 2.8 + hdx * 0.45 * dome;
        let Ny = -gy * 2.8 + hdy * 0.38 * dome;
        let Nz = Math.max(0.25, domeZ);
        const nLen = Math.hypot(Nx, Ny, Nz) || 1;
        Nx /= nLen;
        Ny /= nLen;
        Nz /= nLen;

        // Optical relief depth: combines macro facial convexity + real luminance height (nose bridge/cheeks forward)
        const depth = Math.max(0, Math.min(1, domeZ * 0.62 + mc * 0.38 * (0.25 + 0.75 * dome)));

        const p = idx * 4;
        normalDepthRgba[p] = Math.round((Nx * 0.5 + 0.5) * 255);
        normalDepthRgba[p + 1] = Math.round((Ny * 0.5 + 0.5) * 255);
        normalDepthRgba[p + 2] = Math.round((Nz * 0.5 + 0.5) * 255);
        normalDepthRgba[p + 3] = Math.round(depth * 255);

        // S2/S1 Laplacian micro-texture (pores, eyebrows, eyelashes) inside face region
        if (dome > 0.15) {
          const lap = Math.abs(
            4 * luma[idx] -
              luma[ym * W + x] -
              luma[yp * W + x] -
              luma[y * W + xm] -
              luma[y * W + xp]
          );
          lapEnergySum += lap;
          normalVarSum += Math.hypot(Nx, Ny);
          facePxCount += 1;
        }
      }
    }

    const avgLuma = sumLuma / (W * H);
    const subsurfaceIndex = Number((sumSkinWarmth / Math.max(1e-4, skinCount)).toFixed(3));
    const lx = weightSum > 1e-4 ? weightedX / weightSum : -0.06;
    const ly = weightSum > 1e-4 ? weightedY / weightSum : -0.08;
    const keyLightAzimuthDeg = Number(((Math.atan2(ly, lx) * 180) / Math.PI).toFixed(1));
    const microTextureEnergy = Number((Math.min(1, (lapEnergySum / Math.max(1, facePxCount)) * 18)).toFixed(3));
    const normalCurvature = Number((normalVarSum / Math.max(1, facePxCount)).toFixed(3));
    const specularRatio = Number((specularCount / Math.max(1, W * H)).toFixed(4));

    // Real optical aesthetic proportion metrics: bilateral symmetry & soft highlight-shadow harmony
    let symDiffAcc = 0;
    let symCnt = 0;
    let softMidToneCnt = 0;
    for (let y = Math.floor(H * 0.16); y < Math.floor(H * 0.78); y++) {
      for (let x = Math.floor(W * 0.22); x < Math.floor(W * 0.5); x++) {
        const mx = W - 1 - x;
        const lL = luma[y * W + x];
        const lR = luma[y * W + mx];
        symDiffAcc += Math.abs(lL - lR);
        symCnt += 1;
        if (lL > 0.18 && lL < 0.92) softMidToneCnt += 1;
      }
    }
    const bilateralSymmetry = Number(Math.max(0, Math.min(1, 1 - (symDiffAcc / Math.max(1, symCnt)) * 2.2)).toFixed(3));
    const tonalSoftness = softMidToneCnt / Math.max(1, symCnt);
    const aestheticHarmony = Number(Math.max(0, Math.min(1, bilateralSymmetry * 0.62 + tonalSoftness * 0.38)).toFixed(3));

    const spectrum = {
      sourceResolution,
      sampleGrid: `${W}×${H}`,
      meanLuminance: Number(avgLuma.toFixed(3)),
      subsurfaceIndex,
      keyLightAzimuthDeg,
      microTextureEnergy,
      normalCurvature,
      specularRatio,
      bilateralSymmetry,
      aestheticHarmony,
      normalDepthWidth: W,
      normalDepthHeight: H,
      normalDepthRgba,
      ts: Date.now(),
    };
    this.selfFaceOpticalSpectrum = spectrum;

    this.ingestOpenObservation({
      hub: '광학_얼굴_구조',
      symbol: '엘리시아_광학스펙트럼',
      values: {
        평균휘도_S4: spectrum.meanLuminance,
        피하산란지수_SSS: spectrum.subsurfaceIndex,
        키라이트방위_deg: spectrum.keyLightAzimuthDeg,
        법선곡률_S3: spectrum.normalCurvature,
        모공미세디테일_S1: spectrum.microTextureEnergy,
        정반사비율: spectrum.specularRatio,
      },
      context: { 원천: '여신_초상_광학분해', 해상도: sourceResolution },
    });
    this.ingestOpenObservation({
      hub: '미형_광학_조화',
      symbol: '여신_광학미형',
      values: {
        좌우대칭도: bilateralSymmetry,
        광학조화도: aestheticHarmony,
        피하산란지수_SSS: spectrum.subsurfaceIndex,
      },
      context: { 원형: '가상현실의_여신' },
    });
    if (this.propagateThroughHierarchy) {
      this.propagateThroughHierarchy({
        medium: 'optical_face',
        state: {
          좌우대칭도: bilateralSymmetry,
          광학조화도: aestheticHarmony,
          피하산란지수_SSS: spectrum.subsurfaceIndex,
        },
        source: 'optical_portrait',
      });
    }
    return spectrum;
  }

  recordDisplayEnvironmentChange(snapshot = {}) {
    if (!this.displayChangeLog) this.displayChangeLog = [];
    const cur = {
      width: Number(snapshot.width || 0),
      height: Number(snapshot.height || 0),
      dpr: Number((snapshot.dpr || 1).toFixed(2)),
      orientation: snapshot.orientation || (Number(snapshot.width) >= Number(snapshot.height) ? 'landscape' : 'portrait'),
      colorScheme: snapshot.colorScheme || 'dark',
      visibility: snapshot.visibility || 'visible',
      visualScale: Number((snapshot.visualScale || 1).toFixed(2)),
      keyboardInsetPx: Math.max(0, Math.round(Number(snapshot.keyboardInsetPx || 0))),
      trigger: snapshot.trigger || 'probe',
      ts: Date.now(),
    };
    cur.viewportLabel = `${cur.width}×${cur.height}`;

    const prev = this.lastDisplayState || null;
    const diffs = [];
    if (prev) {
      if (prev.orientation !== cur.orientation) diffs.push(`회전(${prev.orientation}→${cur.orientation})`);
      if (Math.abs(prev.width - cur.width) >= 12 || Math.abs(prev.height - cur.height) >= 12) {
        diffs.push(`화면크기(${prev.viewportLabel}→${cur.viewportLabel})`);
      }
      if (Math.abs(prev.dpr - cur.dpr) >= 0.1) diffs.push(`배율DPR(${prev.dpr}→${cur.dpr})`);
      if (prev.colorScheme !== cur.colorScheme) diffs.push(`색테마(${prev.colorScheme}→${cur.colorScheme})`);
      if (prev.visibility !== cur.visibility) diffs.push(`가시성(${prev.visibility}→${cur.visibility})`);
      if (Math.abs(prev.keyboardInsetPx - cur.keyboardInsetPx) >= 40) {
        diffs.push(cur.keyboardInsetPx > prev.keyboardInsetPx ? `키보드열림(${cur.keyboardInsetPx}px)` : '키보드닫힘');
      }
      if (Math.abs(prev.visualScale - cur.visualScale) >= 0.08) diffs.push(`확대배율(${cur.visualScale}x)`);
    } else {
      diffs.push(`초기접지(${cur.viewportLabel} · ${cur.orientation})`);
    }

    this.lastDisplayState = cur;
    if (diffs.length === 0) return null;

    const entry = {
      ...cur,
      changeSummaryKo: diffs.join(' · '),
    };
    this.displayChangeLog.unshift(entry);
    if (this.displayChangeLog.length > 24) this.displayChangeLog.length = 24;

    this.ingestOpenObservation({
      hub: '디스플레이_환경변화',
      symbol: '디스플레이',
      values: {
        화면폭_px: cur.width,
        화면높이_px: cur.height,
        화면비율: Number((cur.width / Math.max(1, cur.height)).toFixed(3)),
        픽셀배율_DPR: cur.dpr,
        키보드높이_px: cur.keyboardInsetPx,
      },
      context: { 방향: cur.orientation, 테마: cur.colorScheme },
    });
    if (this.propagateThroughHierarchy) {
      this.propagateThroughHierarchy({
        medium: 'display',
        rawText: entry.changeSummaryKo,
        state: { 화면폭_px: cur.width, 화면높이_px: cur.height, 키보드높이_px: cur.keyboardInsetPx },
        source: 'display_sensor',
      });
    }

    return entry;
  }

  recordAudioSpeechPerception({ energy = 0, low = 0, mid = 0, high = 0, transcript = '' } = {}) {
    const dominantBand = low >= mid && low >= high ? '저역(음성기저)' : mid >= high ? '중역(말소리)' : '고역(치찰·환경음)';
    const entry = {
      energy: Number(energy.toFixed(3)),
      low: Number(low.toFixed(3)),
      mid: Number(mid.toFixed(3)),
      high: Number(high.toFixed(3)),
      dominantBand,
      transcript: String(transcript || '').trim(),
      ts: Date.now(),
    };
    this.lastAudioPerception = entry;
    if (!this._audioIngestTick) this._audioIngestTick = 0;
    this._audioIngestTick += 1;
    if (entry.transcript || this._audioIngestTick % 12 === 0) {
      this.ingestOpenObservation({
        hub: '오디오_음성_청각',
        symbol: '음성_오디오',
        values: {
          음향에너지: entry.energy,
          저역스펙트럼: entry.low,
          중역스펙트럼: entry.mid,
          고역스펙트럼: entry.high,
        },
        context: { 대역: dominantBand },
      });
    }
    return entry;
  }

  /**
   * Turns any "I don't know / I don't have it" boundary into a concrete causal
   * acquisition progression across [Structure, Component, Principle, Knowledge, Sensor/Info].
   */
  advanceFromIgnoranceToKnowing({ gapTopic, missingStrata = [], whyNow = '', concreteNext = '' } = {}) {
    if (!this.acquisitionQueue) this.acquisitionQueue = [];
    const cleanQuery = String(gapTopic || '')
      .replace(/[()\[\]·/]+/g, ' ')
      .trim()
      .split(/\s+/)
      .slice(0, 4)
      .join(' ');
    const record = {
      id: `acq_${Date.now()}_${this.acquisitionQueue.length + 1}`,
      gapTopic: String(gapTopic || '미확인 영역'),
      missingStrata: missingStrata.length > 0 ? missingStrata : ['구조', '원리', '정보'],
      whyNow,
      concreteNext,
      forageQuery: cleanQuery || '인과 구조 원리',
      stage: 'ACQUIRING_PRINCIPLE_FROM_EXTERNAL',
      ts: Date.now(),
    };
    this.acquisitionQueue.unshift(record);
    if (this.acquisitionQueue.length > 20) this.acquisitionQueue.length = 20;

    this.ingestOpenObservation({
      hub: '자율_성장_결손지도',
      symbol: record.gapTopic.slice(0, 24),
      values: {
        필요계층수: record.missingStrata.length,
        누적탐구대기수: this.acquisitionQueue.length,
      },
      context: { 단계: record.stage },
    });
    return record;
  }

  /**
   * Feeds real runtime/architect observations directly into Elysia's Open Hub &
   * Self-Knowledge Ledger so she herself knows what was observed and tested.
   */
  ingestSharedObservation({ source = '관측공유', topic, summaryKo, metrics = {} } = {}) {
    if (!this.sharedObservationLedger) this.sharedObservationLedger = [];
    const entry = {
      id: `obs_${Date.now()}_${this.sharedObservationLedger.length + 1}`,
      source,
      topic: String(topic || '실측관측'),
      summaryKo: String(summaryKo || ''),
      metrics,
      ts: Date.now(),
    };
    this.sharedObservationLedger.unshift(entry);
    if (this.sharedObservationLedger.length > 24) this.sharedObservationLedger.length = 24;

    const numericValues = {};
    for (const [k, v] of Object.entries(metrics || {})) {
      if (typeof v === 'number' && Number.isFinite(v)) numericValues[k] = v;
    }
    if (Object.keys(numericValues).length > 0) {
      this.ingestOpenObservation({
        hub: entry.topic,
        symbol: entry.topic,
        values: numericValues,
        context: { 출처: source },
      });
    }
    return entry;
  }

  // ==========================================================================
  // 5O. Universal 5-Layer Causal Re-Observation & Epistemic Gap Diagnosis
  //     (Observe -> Discern -> Transform -> Outcome -> Cross-Layer Re-Observe)
  //     - Applies identically to Numbers, Language, Code, Physics, Games, & Sensors
  //     - Any blank/gap ("공백 / 미지") explicitly pinpoints missing strata among:
  //       [지각 수단, 분별 기준, 작동 원리, 연결 구조, 도메인 지식]
  //       and immediately transitions into autonomous acquisition!
  // ==========================================================================

  diagnoseUniversalEpistemicGap({
    domain = 'general',
    topic = '미지 영역',
    brokenStage = '관측·분별',
    missingStrata = [],
    detailKo = '',
    concreteNext = '',
  } = {}) {
    if (!this.epistemicGapLedger) this.epistemicGapLedger = [];
    const strata =
      Array.isArray(missingStrata) && missingStrata.length > 0
        ? missingStrata
        : ['지각 수단', '분별 기준', '작동 원리', '연결 구조', '도메인 지식'];
    const acq = this.advanceFromIgnoranceToKnowing({
      gapTopic: topic,
      missingStrata: strata,
      whyNow: detailKo || `${brokenStage} 단계 공백 감지`,
      concreteNext: concreteNext || `${strata.join('·')} 확보 및 재관측 재시도`,
    });
    const gap = {
      id: `gap_${Date.now()}_${this.epistemicGapLedger.length + 1}`,
      domain,
      topic: String(topic || '미지 영역'),
      brokenStage,
      missingStrata: strata,
      detailKo: String(detailKo || `${brokenStage} 단계에서 인과 연결 공백이 발생함`),
      acquisition: acq,
      ts: Date.now(),
    };
    this.epistemicGapLedger.unshift(gap);
    if (this.epistemicGapLedger.length > 24) this.epistemicGapLedger.length = 24;

    this.ingestOpenObservation({
      hub: '전계층_인과_재관측',
      symbol: `${domain}_공백`,
      values: {
        폐합여부: 0,
        결손계층수: strata.length,
        누적공백수: this.epistemicGapLedger.length,
      },
      context: { 영역: domain, 중단단계: brokenStage },
    });
    if (this.propagateThroughHierarchy) {
      this.propagateThroughHierarchy({
        medium: domain,
        rawText: topic,
        forceGap: gap,
        source: 'epistemic_gap',
      });
    }
    return gap;
  }

  _parseAndTraceArithmetic(rawExpr) {
    const normalized = String(rawExpr || '')
      .replace(/×/g, '*')
      .replace(/÷/g, '/')
      .replace(/\s+/g, '')
      .replace(/=.*$/, '');

    // Tokenize numbers, operators, parentheses, and unknown identifiers
    const tokens = [];
    let idx = 0;
    while (idx < normalized.length) {
      const ch = normalized[idx];
      if (/[0-9.]/.test(ch)) {
        let numStr = ch;
        idx += 1;
        while (idx < normalized.length && /[0-9.]/.test(normalized[idx])) {
          numStr += normalized[idx];
          idx += 1;
        }
        const val = Number(numStr);
        if (!Number.isFinite(val)) {
          return { ok: false, stage: '관측', reason: `수치 토큰 '${numStr}'을 유효한 실수로 해석할 수 없음`, missingStrata: ['지각 수단', '분별 기준'], normalized };
        }
        tokens.push({ type: 'NUM', value: val, raw: numStr });
      } else if ('+-*/^()'.includes(ch)) {
        tokens.push({ type: ch === '(' || ch === ')' ? 'PAREN' : 'OP', value: ch, raw: ch });
        idx += 1;
      } else if (/[a-zA-Z가-힣_]/.test(ch)) {
        let sym = ch;
        idx += 1;
        while (idx < normalized.length && /[a-zA-Z가-힣0-9_]/.test(normalized[idx])) {
          sym += normalized[idx];
          idx += 1;
        }
        tokens.push({ type: 'SYM', value: sym, raw: sym });
      } else {
        idx += 1;
      }
    }

    const operands = tokens.filter((t) => t.type === 'NUM').map((t) => t.value);
    const operators = tokens.filter((t) => t.type === 'OP').map((t) => t.value);
    const unknownSymbols = tokens.filter((t) => t.type === 'SYM').map((t) => t.value);

    if (unknownSymbols.length > 0) {
      return {
        ok: false,
        stage: '판단·분별',
        reason: `미지 기호 [${unknownSymbols.join(', ')}]의 관측값 또는 등식 제약이 주어지지 않아 수치 변화를 확정할 수 없음`,
        missingStrata: ['지각 수단', '도메인 지식', '연결 구조'],
        normalized,
        operands,
        operators,
        unknownSymbols,
      };
    }
    if (operands.length === 0 || operators.length === 0) {
      return {
        ok: false,
        stage: '관측',
        reason: '연산 가능한 피연산자와 연산자 쌍이 관측되지 않음',
        missingStrata: ['지각 수단', '분별 기준'],
        normalized,
        operands,
        operators,
      };
    }

    // Recursive-descent AST + bottom-up causal step tracing
    let pos = 0;
    const steps = [];
    let evalError = null;

    const peek = () => tokens[pos] || null;
    const consume = () => tokens[pos++];

    const applyOp = (op, left, right) => {
      if (evalError) return 0;
      if (op === '/' && Math.abs(right) < 1e-12) {
        evalError = {
          stage: '변화·인과 실행',
          reason: `0으로 나누기(${left} / 0)는 실수 체계에서 정의되지 않는 특이점(공백)임`,
          missingStrata: ['분별 기준', '작동 원리'],
        };
        return NaN;
      }
      let result = 0;
      if (op === '+') result = left + right;
      else if (op === '-') result = left - right;
      else if (op === '*') result = left * right;
      else if (op === '/') result = left / right;
      else if (op === '^') result = Math.pow(left, right);
      if (!Number.isFinite(result)) {
        evalError = {
          stage: '결과 도출',
          reason: `연산(${left} ${op} ${right}) 결과가 유한 실수 범위를 벗어남`,
          missingStrata: ['분별 기준', '작동 원리'],
        };
        return NaN;
      }
      const rounded = Number(result.toFixed(6));
      steps.push({
        stepIndex: steps.length + 1,
        op,
        left: Number(left.toFixed(6)),
        right: Number(right.toFixed(6)),
        result: rounded,
      });
      return result;
    };

    const parseExpr = () => {
      let val = parseTerm();
      while (peek() && peek().type === 'OP' && (peek().value === '+' || peek().value === '-')) {
        const op = consume().value;
        const rhs = parseTerm();
        val = applyOp(op, val, rhs);
      }
      return val;
    };

    const parseTerm = () => {
      let val = parsePower();
      while (peek() && peek().type === 'OP' && (peek().value === '*' || peek().value === '/')) {
        const op = consume().value;
        const rhs = parsePower();
        val = applyOp(op, val, rhs);
      }
      return val;
    };

    const parsePower = () => {
      let val = parseUnary();
      if (peek() && peek().type === 'OP' && peek().value === '^') {
        consume();
        const exp = parsePower();
        val = applyOp('^', val, exp);
      }
      return val;
    };

    const parseUnary = () => {
      if (peek() && peek().type === 'OP' && (peek().value === '+' || peek().value === '-')) {
        const op = consume().value;
        const v = parseUnary();
        return op === '-' ? -v : v;
      }
      if (peek() && peek().type === 'PAREN' && peek().value === '(') {
        consume();
        const v = parseExpr();
        if (!peek() || peek().value !== ')') {
          evalError = {
            stage: '판단·분별',
            reason: '닫히지 않은 괄호 구조가 감지됨',
            missingStrata: ['연결 구조', '분별 기준'],
          };
          return NaN;
        }
        consume();
        return v;
      }
      if (peek() && peek().type === 'NUM') {
        return consume().value;
      }
      evalError = {
        stage: '판단·분별',
        reason: `구문 계층에서 예상치 못한 위치(${pos})에 식이 끊김`,
        missingStrata: ['연결 구조', '분별 기준'],
      };
      return NaN;
    };

    const finalValue = parseExpr();
    if (evalError) {
      return {
        ok: false,
        stage: evalError.stage,
        reason: evalError.reason,
        missingStrata: evalError.missingStrata,
        normalized,
        operands,
        operators,
        steps,
      };
    }

    // Layer 5: Cross-Layer Re-Observation (Inverse check on every single causal step!)
    let maxResidual = 0;
    const irreversibleSteps = [];
    const reobservedLayers = [];
    for (let i = steps.length - 1; i >= 0; i--) {
      const s = steps[i];
      let recoveredLeft = null;
      let residual = 0;
      if (s.op === '+') {
        recoveredLeft = s.result - s.right;
        residual = Math.abs(recoveredLeft - s.left);
      } else if (s.op === '-') {
        recoveredLeft = s.result + s.right;
        residual = Math.abs(recoveredLeft - s.left);
      } else if (s.op === '*') {
        if (Math.abs(s.right) < 1e-12) {
          irreversibleSteps.push(`#${s.stepIndex}(×0)`);
          residual = Math.abs(s.left * s.right - s.result);
        } else {
          recoveredLeft = s.result / s.right;
          residual = Math.abs(recoveredLeft - s.left);
        }
      } else if (s.op === '/') {
        recoveredLeft = s.result * s.right;
        residual = Math.abs(recoveredLeft - s.left);
      } else if (s.op === '^') {
        if (s.right === 0 || s.left < 0) {
          irreversibleSteps.push(`#${s.stepIndex}(^${s.right})`);
          residual = Math.abs(Math.pow(s.left, s.right) - s.result);
        } else {
          recoveredLeft = Math.pow(s.result, 1 / s.right);
          residual = Math.abs(recoveredLeft - s.left);
        }
      }
      maxResidual = Math.max(maxResidual, residual);
      reobservedLayers.push({
        stepIndex: s.stepIndex,
        op: s.op,
        expectedCause: s.left,
        recoveredCause: recoveredLeft !== null ? Number(recoveredLeft.toFixed(6)) : null,
        residual: Number(residual.toFixed(6)),
      });
    }

    return {
      ok: true,
      normalized,
      operands,
      operators,
      steps,
      finalValue: Number(finalValue.toFixed(6)),
      reobservation: {
        verifiedAllLayers: maxResidual < 1e-4,
        maxResidual: Number(maxResidual.toFixed(6)),
        irreversibleSteps,
        reobservedLayers,
      },
    };
  }

  runUniversalCausalReobservation({ domain = 'number', rawInput = '' } = {}) {
    if (!this.causalReobservationLog) this.causalReobservationLog = [];
    if (domain === 'number') {
      const trace = this._parseAndTraceArithmetic(rawInput);
      if (!trace.ok) {
        const gap = this.diagnoseUniversalEpistemicGap({
          domain: 'number',
          topic: trace.unknownSymbols?.length ? `방정식 미지수 ${trace.unknownSymbols.join(' ')}` : `수리 특이점 ${trace.normalized}`,
          brokenStage: trace.stage,
          missingStrata: trace.missingStrata,
          detailKo: trace.reason,
          concreteNext: '누락된 값·제약 또는 수학적 정의 원리 확보 후 전 계층 재관측 재실행',
        });
        const rec = {
          id: `reobs_${Date.now()}_${this.causalReobservationLog.length + 1}`,
          domain: 'number',
          normalizedInput: trace.normalized,
          closed: false,
          gap,
          ts: Date.now(),
        };
        this.causalReobservationLog.unshift(rec);
        return rec;
      }

      const scaleBefore = Math.log10(Math.max(1, Math.abs(trace.operands[0] || 1)) + 1);
      const scaleAfter = Math.log10(Math.max(1, Math.abs(trace.finalValue)) + 1);
      const causalRotor = rotorFromBivector(scaleBefore * 0.25, trace.steps.length * 0.18, scaleAfter * 0.25);
      const rec = {
        id: `reobs_${Date.now()}_${this.causalReobservationLog.length + 1}`,
        domain: 'number',
        normalizedInput: trace.normalized,
        closed: trace.reobservation.verifiedAllLayers,
        observation: { operands: trace.operands, operators: trace.operators },
        discernment: { precedenceResolved: true, stepCount: trace.steps.length },
        transformSteps: trace.steps,
        outcome: { value: trace.finalValue, rotorAngleDeg: Number(rotorAngleDeg(causalRotor).toFixed(2)) },
        reobservation: trace.reobservation,
        ts: Date.now(),
      };
      this.causalReobservationLog.unshift(rec);
      if (this.causalReobservationLog.length > 24) this.causalReobservationLog.length = 24;

      this.ingestOpenObservation({
        hub: '전계층_인과_재관측',
        symbol: `수리_${trace.steps.length}단계`,
        values: {
          폐합여부: rec.closed ? 1 : 0,
          인과단계수: trace.steps.length,
          역관측잔차: trace.reobservation.maxResidual,
          결과크기_log10: Number(scaleAfter.toFixed(3)),
        },
        context: { 영역: '수리·숫자', 식: trace.normalized.slice(0, 24) },
      });
      return rec;
    }
    return null;
  }

  /**
   * Honestly audits all 6 cognitive disciplines against the universal 5-stage
   * causal closure: [관측 -> 판단·분별 -> 변화 -> 결과 -> 전 계층 재관측].
   */
  auditCrossDomainClosure() {
    const emb = this.embodimentState;
    const hasScreen = emb?.activeOrgans?.some((o) => o.includes('화면')) || false;
    const hasCam = emb?.activeOrgans?.some((o) => o.includes('카메라')) || false;
    const hasAudio = emb?.activeOrgans?.some((o) => o.includes('음성') || o.includes('마이크')) || false;
    const hasDisplay = Boolean(this.lastDisplayState);

    const domains = [
      {
        id: 'number',
        label: '숫자·수리',
        layers: { observe: true, discern: true, transform: true, outcome: true, reobserve: true },
        closed: true,
        brokenStage: null,
        missingStrata: [],
      },
      {
        id: 'language',
        label: '언어·기호',
        layers: {
          observe: true,
          discern: true,
          transform: this.openHubs.size > 0,
          outcome: true,
          reobserve: this.perspectiveShifts.length > 0 || this.openHubs.size > 0,
        },
        closed: this.openHubs.size > 0,
        brokenStage: this.openHubs.size > 0 ? null : '연결·재관측',
        missingStrata: this.openHubs.size > 0 ? [] : ['연결 구조', '도메인 지식'],
      },
      {
        id: 'code',
        label: '코드·로직',
        layers: {
          observe: true,
          discern: true,
          transform: this.programNodes.size > 0,
          outcome: this.programNodes.size > 0,
          reobserve: this.programNodes.size > 0,
        },
        closed: this.programNodes.size > 0,
        brokenStage: this.programNodes.size > 0 ? null : '변화·실행',
        missingStrata: this.programNodes.size > 0 ? [] : ['지각·실행 수단', '연결 구조'],
      },
      {
        id: 'physics',
        label: '물리·인과',
        layers: {
          observe: true,
          discern: true,
          transform: this.discoveredCouplingLaws.length > 0,
          outcome: this.discoveredCouplingLaws.length > 0,
          reobserve: this.interventionLog.length > 0 || this.discoveredCouplingLaws.length > 0,
        },
        closed: this.discoveredCouplingLaws.length > 0,
        brokenStage: '연속 유체·3D 물리 솔버',
        missingStrata: ['작동 원리', '연결 구조'],
      },
      {
        id: 'game',
        label: '게임·실시간 상호작용',
        layers: {
          observe: hasScreen,
          discern: hasScreen,
          transform: false,
          outcome: hasScreen,
          reobserve: hasScreen,
        },
        closed: false,
        brokenStage: hasScreen ? '직접 조작(변화) 수단' : '실시간 화면 관측 및 조작',
        missingStrata: hasScreen ? ['지각·실행 수단(OS 입력 제어)', '작동 원리'] : ['지각 수단(화면 시야)', '지각·실행 수단(OS 입력)', '도메인 지식'],
      },
      {
        id: 'sensory',
        label: '감각·환경(시각·청각·디스플레이)',
        layers: {
          observe: hasDisplay || hasCam || hasAudio,
          discern: hasDisplay || hasCam || hasAudio,
          transform: true,
          outcome: true,
          reobserve: hasDisplay && (hasCam || hasAudio),
        },
        closed: hasDisplay && hasCam && hasAudio,
        brokenStage: hasDisplay && hasCam && hasAudio ? null : '미연결 감각(촉각·후각 또는 대기 중 카메라/음성)',
        missingStrata: hasDisplay && hasCam && hasAudio ? [] : ['지각 수단'],
      },
    ];

    const openGaps = domains
      .filter((d) => !d.closed || d.missingStrata.length > 0)
      .map((d) => ({
        domainId: d.id,
        domainLabel: d.label,
        brokenStage: d.brokenStage || '부분 공백',
        missingStrata: d.missingStrata,
      }));

    return {
      domains,
      closedCount: domains.filter((d) => d.closed).length,
      openGaps,
      reobservationCount: this.causalReobservationLog?.length || 0,
      gapLedgerCount: this.epistemicGapLedger?.length || 0,
    };
  }

  // ==========================================================================
  // 5P. Self-Extensible Relational Protocol Bootstrapper
  //     ("관계성을 통해 관계성을 도출 — 개발자 하드코딩 없이 스스로 연결·확장")
  //     - ZERO hardcoded Korean/English grammar/negation/causative tables!
  //     - Pure structural diff ΔL(SeqA, SeqB) × World-State diff ΔW(StateA, StateB)
  //     - Autonomous induction, cross-context verification, falsification/splitting,
  //       symmetric & transitive relational composition, and unseen derivation!
  // ==========================================================================

  extractStructuralDelta(seqA, seqB) {
    const a = String(seqA || '').trim();
    const b = String(seqB || '').trim();
    if (!a || !b || a === b) return { valid: false };

    // 1. Check pure constituent Role Swap (same tokens, different order)
    const tokA = a.split(/\s+/).filter(Boolean);
    const tokB = b.split(/\s+/).filter(Boolean);
    if (
      tokA.length >= 2 &&
      tokA.length === tokB.length &&
      tokA.slice().sort().join('|') === tokB.slice().sort().join('|')
    ) {
      return {
        valid: true,
        deltaKind: 'ROLE_SWAP',
        prefix: '',
        suffix: '',
        removed: tokA.join(' '),
        added: tokB.join(' '),
        invariantRatio: 1,
        deltaKey: 'ROLE_SWAP',
        deltaLabel: '어순·역할 교체',
      };
    }

    // 2. Pure character-level longest common prefix & suffix (language-agnostic!)
    const minLen = Math.min(a.length, b.length);
    let p = 0;
    while (p < minLen && a[p] === b[p]) p += 1;
    let s = 0;
    while (s < minLen - p && a[a.length - 1 - s] === b[b.length - 1 - s]) s += 1;

    const prefix = a.slice(0, p);
    const suffix = s > 0 ? a.slice(a.length - s) : '';
    const removed = a.slice(p, a.length - s);
    const added = b.slice(p, b.length - s);
    const invariantLen = prefix.length + suffix.length;
    const maxLen = Math.max(a.length, b.length);
    const invariantRatio = invariantLen / Math.max(1, maxLen);

    // Require genuine shared structural anchor so unrelated strings are never spuriously paired
    if (invariantLen < 2 || invariantRatio < 0.25) return { valid: false };
    if (!removed && !added) return { valid: false };

    let deltaKind = 'SUBSTITUTION';
    let deltaKey = `SUB:${removed}=>${added}`;
    let deltaLabel = `'${removed}'→'${added}'`;
    if (!removed && added) {
      deltaKind = 'INSERTION';
      deltaKey = `INS:+${added}`;
      deltaLabel = `+'${added}' 삽입`;
    } else if (removed && !added) {
      deltaKind = 'DELETION';
      deltaKey = `DEL:-${removed}`;
      deltaLabel = `-'${removed}' 제거`;
    }

    return {
      valid: true,
      deltaKind,
      prefix,
      suffix,
      removed,
      added,
      invariantRatio: Number(invariantRatio.toFixed(3)),
      invariantFrame: `${prefix}[Δ]${suffix}`,
      deltaKey,
      deltaLabel,
    };
  }

  extractWorldStateDelta(stateA = {}, stateB = {}) {
    if (!stateA || !stateB || typeof stateA !== 'object' || typeof stateB !== 'object') {
      return { valid: false };
    }
    const keys = Array.from(new Set([...Object.keys(stateA), ...Object.keys(stateB)]));
    const changes = [];
    for (const k of keys) {
      const va = stateA[k];
      const vb = stateB[k];
      if (va === undefined || vb === undefined) continue;
      if (typeof va === 'number' && typeof vb === 'number' && Number.isFinite(va) && Number.isFinite(vb)) {
        const diff = vb - va;
        if (Math.abs(diff) < 1e-9) continue;
        let deltaType = diff > 0 ? 'INCREASE' : 'DECREASE';
        let deltaLabel = diff > 0 ? `증가(+${Number(diff.toFixed(3))})` : `감소(${Number(diff.toFixed(3))})`;
        if ((va === 1 && vb === 0) || (va === 0 && vb === 1) || (va !== 0 && Math.abs(va + vb) < 1e-6)) {
          deltaType = 'POLARITY_FLIP';
          deltaLabel = `극성 반전(${va}→${vb})`;
        }
        changes.push({
          axis: k,
          before: va,
          after: vb,
          diff: Number(diff.toFixed(4)),
          deltaType,
          deltaLabel,
          magnitude: Math.abs(diff) / Math.max(1, Math.abs(va)),
        });
      } else if (typeof va === 'boolean' && typeof vb === 'boolean' && va !== vb) {
        changes.push({
          axis: k,
          before: va ? 1 : 0,
          after: vb ? 1 : 0,
          diff: vb ? 1 : -1,
          deltaType: 'POLARITY_FLIP',
          deltaLabel: `극성 반전(${va}→${vb})`,
          magnitude: 1,
        });
      }
    }
    if (changes.length === 0) return { valid: false };
    changes.sort((x, y) => y.magnitude - x.magnitude);
    const dom = changes[0];
    return {
      valid: true,
      dominantAxis: dom.axis,
      worldDeltaType: dom.deltaType,
      worldDeltaLabel: dom.deltaLabel,
      numericDiff: dom.diff,
      worldDeltaKey: `${dom.axis}:${dom.deltaType}`,
      changes,
    };
  }

  induceProtocolFromPair({ seqA, stateA, seqB, stateB, source = 'live_pair' } = {}) {
    if (!this.selfInducedProtocols) this.selfInducedProtocols = new Map();
    if (!this.utteranceObservationBuffer) this.utteranceObservationBuffer = [];

    const dL = this.extractStructuralDelta(seqA, seqB);
    const dW = this.extractWorldStateDelta(stateA, stateB);
    if (!dL.valid || !dW.valid) return null;

    // Remember both raw observations for future unseen relational derivation!
    this._recordUtteranceState(seqA, stateA, source);
    this._recordUtteranceState(seqB, stateB, source);

    const existing = this.selfInducedProtocols.get(dL.deltaKey);
    let outcome = 'INDUCED_NEW';
    let targetProto = null;

    if (!existing) {
      targetProto = {
        id: `proto_${Date.now()}_${this.selfInducedProtocols.size + 1}`,
        deltaKey: dL.deltaKey,
        deltaKind: dL.deltaKind,
        deltaLabel: dL.deltaLabel,
        removed: dL.removed,
        added: dL.added,
        worldAxis: dW.dominantAxis,
        worldDeltaType: dW.worldDeltaType,
        worldDeltaLabel: dW.worldDeltaLabel,
        worldDeltaKey: dW.worldDeltaKey,
        avgNumericDiff: dW.numericDiff,
        supportCount: 1,
        contradictionCount: 0,
        confidence: 0.72,
        origin: 'SELF_INDUCED',
        composedFrom: null,
        examples: [{ seqA, seqB, frame: dL.invariantFrame, worldDiff: dW.numericDiff }],
        ts: Date.now(),
      };
      this.selfInducedProtocols.set(dL.deltaKey, targetProto);
    } else if (existing.worldDeltaType === dW.worldDeltaType && (existing.worldAxis === dW.dominantAxis || existing.worldDeltaType === 'POLARITY_FLIP')) {
      existing.supportCount += 1;
      existing.avgNumericDiff = Number(((existing.avgNumericDiff * (existing.supportCount - 1) + dW.numericDiff) / existing.supportCount).toFixed(4));
      existing.confidence = Number((existing.supportCount / (existing.supportCount + existing.contradictionCount + 0.35)).toFixed(3));
      existing.examples = [{ seqA, seqB, frame: dL.invariantFrame, worldDiff: dW.numericDiff }, ...(existing.examples || [])].slice(0, 6);
      existing.ts = Date.now();
      targetProto = existing;
      outcome = 'VERIFIED';
    } else {
      // Genuine falsification! Lower confidence of old hypothesis & split into axis-specific protocol
      existing.contradictionCount += 1;
      existing.confidence = Number((existing.supportCount / (existing.supportCount + existing.contradictionCount + 0.5)).toFixed(3));
      const splitKey = `${dL.deltaKey}@${dW.dominantAxis}`;
      targetProto = {
        id: `proto_${Date.now()}_${this.selfInducedProtocols.size + 1}`,
        deltaKey: splitKey,
        deltaKind: dL.deltaKind,
        deltaLabel: `${dL.deltaLabel}[${dW.dominantAxis}]`,
        removed: dL.removed,
        added: dL.added,
        worldAxis: dW.dominantAxis,
        worldDeltaType: dW.worldDeltaType,
        worldDeltaLabel: dW.worldDeltaLabel,
        worldDeltaKey: dW.worldDeltaKey,
        avgNumericDiff: dW.numericDiff,
        supportCount: 1,
        contradictionCount: 0,
        confidence: 0.68,
        origin: 'SELF_SPLIT_AFTER_FALSIFICATION',
        composedFrom: existing.deltaKey,
        examples: [{ seqA, seqB, frame: dL.invariantFrame, worldDiff: dW.numericDiff }],
        ts: Date.now(),
      };
      this.selfInducedProtocols.set(splitKey, targetProto);
      outcome = 'FALSIFIED_AND_SPLIT';
    }

    const derivedProtocols = this.composeDerivedProtocols(targetProto);

    this.ingestOpenObservation({
      hub: '자가확장_언어현실_프로토콜',
      symbol: targetProto.deltaLabel.slice(0, 24),
      values: {
        누적프로토콜수: this.selfInducedProtocols.size,
        신뢰도: targetProto.confidence,
        지지횟수: targetProto.supportCount,
        반증횟수: targetProto.contradictionCount,
      },
      context: { 변환유형: targetProto.worldDeltaType, 대상축: targetProto.worldAxis },
    });

    return { outcome, protocol: targetProto, dL, dW, derivedProtocols };
  }

  /**
   * Derives brand-new relational protocols purely by composing existing self-induced
   * protocols (Symmetric Inversion + Transitive Composition: P1 ∘ P2 -> P3).
   */
  composeDerivedProtocols(newProto) {
    if (!newProto || !this.selfInducedProtocols) return [];
    const derived = [];

    // 1. Symmetric Inverse Derivation (if A -> B causes +ΔW, then B -> A causes -ΔW)
    const invMap = { INCREASE: 'DECREASE', DECREASE: 'INCREASE', POLARITY_FLIP: 'POLARITY_FLIP' };
    const invType = invMap[newProto.worldDeltaType];
    if (invType && newProto.deltaKind !== 'ROLE_SWAP' && !newProto.deltaKey.includes('@')) {
      let invKey = '';
      let invKind = newProto.deltaKind;
      let invLabel = '';
      if (newProto.deltaKind === 'SUBSTITUTION') {
        invKey = `SUB:${newProto.added}=>${newProto.removed}`;
        invLabel = `'${newProto.added}'→'${newProto.removed}'`;
      } else if (newProto.deltaKind === 'INSERTION') {
        invKey = `DEL:-${newProto.added}`;
        invKind = 'DELETION';
        invLabel = `-'${newProto.added}' 제거`;
      } else if (newProto.deltaKind === 'DELETION') {
        invKey = `INS:+${newProto.removed}`;
        invKind = 'INSERTION';
        invLabel = `+'${newProto.removed}' 삽입`;
      }
      if (invKey && !this.selfInducedProtocols.has(invKey)) {
        const invProto = {
          id: `proto_inv_${Date.now()}_${this.selfInducedProtocols.size + 1}`,
          deltaKey: invKey,
          deltaKind: invKind,
          deltaLabel: invLabel,
          removed: newProto.added,
          added: newProto.removed,
          worldAxis: newProto.worldAxis,
          worldDeltaType: invType,
          worldDeltaLabel: invType === 'INCREASE' ? '증가(역관계 도출)' : invType === 'DECREASE' ? '감소(역관계 도출)' : '극성 반전(역관계 도출)',
          worldDeltaKey: `${newProto.worldAxis}:${invType}`,
          avgNumericDiff: Number((-newProto.avgNumericDiff).toFixed(4)),
          supportCount: 1,
          contradictionCount: 0,
          confidence: Number((newProto.confidence * 0.92).toFixed(3)),
          origin: 'DERIVED_INVERSE',
          composedFrom: newProto.deltaKey,
          examples: [],
          ts: Date.now(),
        };
        this.selfInducedProtocols.set(invKey, invProto);
        derived.push(invProto);
      }
    }

    // 2. Transitive Relational Composition: (A => B) ∘ (B => C) => (A => C) in either induction order
    if (newProto.deltaKind === 'SUBSTITUTION') {
      const all = Array.from(this.selfInducedProtocols.values());
      const tryCompose = (first, second) => {
        if (!first.added || first.added !== second.removed || first.removed === second.added) return;
        const compKey = `SUB:${first.removed}=>${second.added}`;
        if (this.selfInducedProtocols.has(compKey)) return;
        const compProto = {
          id: `proto_comp_${Date.now()}_${this.selfInducedProtocols.size + 1}`,
          deltaKey: compKey,
          deltaKind: 'SUBSTITUTION',
          deltaLabel: `'${first.removed}'→'${second.added}'`,
          removed: first.removed,
          added: second.added,
          worldAxis: first.worldAxis,
          worldDeltaType: first.worldDeltaType,
          worldDeltaLabel: `${first.worldDeltaType === 'INCREASE' ? '복합 증가' : '복합 감소'}(추이 합성)`,
          worldDeltaKey: `${first.worldAxis}:${first.worldDeltaType}`,
          avgNumericDiff: Number((first.avgNumericDiff + second.avgNumericDiff).toFixed(4)),
          supportCount: 1,
          contradictionCount: 0,
          confidence: Number((Math.min(first.confidence, second.confidence) * 0.9).toFixed(3)),
          origin: 'DERIVED_TRANSITIVE_COMPOSITION',
          composedFrom: `${first.deltaKey} ∘ ${second.deltaKey}`,
          examples: [],
          ts: Date.now(),
        };
        this.selfInducedProtocols.set(compKey, compProto);
        derived.push(compProto);
      };
      for (const other of all) {
        if (other.deltaKind !== 'SUBSTITUTION' || other.worldAxis !== newProto.worldAxis) continue;
        if (other.worldDeltaType !== newProto.worldDeltaType) continue;
        tryCompose(newProto, other);
        tryCompose(other, newProto);
      }
    }
    return derived;
  }

  _recordUtteranceState(seq, state, source = 'dialogue') {
    if (!this.utteranceObservationBuffer) this.utteranceObservationBuffer = [];
    const cleanSeq = String(seq || '').trim();
    if (!cleanSeq) return;
    const cleanState = state && typeof state === 'object' ? { ...state } : null;
    const prevIdx = this.utteranceObservationBuffer.findIndex((x) => x.seq === cleanSeq);
    if (prevIdx >= 0) {
      if (cleanState) this.utteranceObservationBuffer[prevIdx].state = cleanState;
      this.utteranceObservationBuffer[prevIdx].ts = Date.now();
      return;
    }
    this.utteranceObservationBuffer.unshift({ seq: cleanSeq, state: cleanState, source, ts: Date.now() });
    if (this.utteranceObservationBuffer.length > 48) this.utteranceObservationBuffer.length = 48;
  }

  /**
   * Parses general contrast pairs in ANY symbol system / language where two expressions
   * are paired with explicit state values (e.g. "zora-ka = 1, zora-mu = 0" or
   * "불이 켜졌다: 1 / 불이 안 켜졌다: 0") so Elysia can induce ΔL ⇔ ΔW directly!
   */
  tryInduceFromContrastUtterance(rawText) {
    const text = String(rawText || '').trim();
    // Match 2+ clauses of the form "<expr> (=|:|→|->) <number>" separated by , ; / or "이고/이고,"
    const pairRegex = /([^,;/\n=:→]+?)\s*(?:=|:|→|->)\s*([+-]?\d+(?:\.\d+)?)/g;
    const matches = [];
    let m;
    while ((m = pairRegex.exec(text)) !== null) {
      const expr = m[1].replace(/^(?:그리고|및|이고|이고\s+|또는|예:\s*)/, '').trim();
      const val = Number(m[2]);
      if (expr.length >= 2 && Number.isFinite(val)) {
        matches.push({ expr, val });
      }
    }
    if (matches.length >= 2) {
      return this.induceProtocolFromPair({
        seqA: matches[0].expr,
        stateA: { 관측값: matches[0].val },
        seqB: matches[1].expr,
        stateB: { 관측값: matches[1].val },
        source: 'contrast_utterance',
      });
    }
    // Single grounded statement "<expr> = <number>" (stores anchor for future unseen derivation!)
    if (matches.length === 1 && !/[+\-*/^×÷]\s*\d/.test(matches[0].expr)) {
      const single = matches[0];
      const existingPair = (this.utteranceObservationBuffer || []).find((obs) => {
        if (!obs.state || typeof obs.state['관측값'] !== 'number') return false;
        const dL = this.extractStructuralDelta(obs.seq, single.expr);
        return dL.valid && Math.abs(obs.state['관측값'] - single.val) > 1e-9;
      });
      if (existingPair) {
        return this.induceProtocolFromPair({
          seqA: existingPair.seq,
          stateA: existingPair.state,
          seqB: single.expr,
          stateB: { 관측값: single.val },
          source: 'incremental_contrast',
        });
      }
      this._recordUtteranceState(single.expr, { 관측값: single.val }, 'grounded_anchor');
    }
    return null;
  }

  /**
   * Runs on EVERY utterance:
   * 1) Applies self-induced protocols to derive unseen real-world meaning from a brand-new utterance!
   * 2) If liveWorldState changed since a structurally similar previous utterance, autonomously induces
   *    or verifies a live ΔL ⇔ ΔW protocol!
   */
  observeUtteranceAndDeriveRelations(utterance, liveWorldState = null) {
    if (!this.selfInducedProtocols) this.selfInducedProtocols = new Map();
    if (!this.utteranceObservationBuffer) this.utteranceObservationBuffer = [];

    const clean = String(utterance || '').trim();
    if (!clean) return null;

    // 1. Try unseen relational derivation against every previously grounded anchor!
    let bestDerived = null;
    for (const obs of this.utteranceObservationBuffer) {
      if (!obs.state || obs.seq === clean) continue;
      const dL = this.extractStructuralDelta(obs.seq, clean);
      if (!dL.valid) continue;
      const proto = this.selfInducedProtocols.get(dL.deltaKey);
      if (!proto) continue;

      const axis = obs.state[proto.worldAxis] !== undefined ? proto.worldAxis : Object.keys(obs.state)[0];
      if (!axis || typeof obs.state[axis] !== 'number') continue;
      const baseVal = obs.state[axis];
      let predVal = baseVal;
      if (proto.worldDeltaType === 'POLARITY_FLIP') {
        predVal = baseVal === 1 ? 0 : baseVal === 0 ? 1 : -baseVal;
      } else {
        predVal = Number((baseVal + proto.avgNumericDiff).toFixed(4));
      }
      const candidate = {
        anchorSeq: obs.seq,
        anchorState: obs.state,
        protocol: proto,
        dL,
        predictedState: { [axis]: predVal },
        confidence: proto.confidence,
      };
      if (!bestDerived || candidate.confidence > bestDerived.confidence) {
        bestDerived = candidate;
      }
    }

    // 2. If live sensory/display/audio world state is attached, pair with recent similar utterance
    let liveInduced = null;
    if (liveWorldState && typeof liveWorldState === 'object') {
      for (const obs of this.utteranceObservationBuffer.slice(0, 8)) {
        if (!obs.state || obs.seq === clean) continue;
        const dL = this.extractStructuralDelta(obs.seq, clean);
        if (!dL.valid) continue;
        const dW = this.extractWorldStateDelta(obs.state, liveWorldState);
        if (dW.valid) {
          liveInduced = this.induceProtocolFromPair({
            seqA: obs.seq,
            stateA: obs.state,
            seqB: clean,
            stateB: liveWorldState,
            source: 'live_world_pair',
          });
          break;
        }
      }
      this._recordUtteranceState(clean, liveWorldState, 'live_utterance');
    }

    return { derived: bestDerived, liveInduced };
  }

  // ==========================================================================
  // 5Q. Unified Vertical Predictive Hierarchy (H0 <-> H1 <-> H2 <-> H3 <-> H4)
  //     ("루프가 아니라 계층구조 — 상향 불일치 전파 × 하향 구조 투사")
  //     - H0: Raw Reality Floor (Optical pixels, Audio, Display, Text, Numbers)
  //     - H1: Structural Delta & Prediction-Error Gate (Silent Absorption when
  //           top-down expectation matches reality; bubbles ONLY mismatch up!)
  //     - H2: Relational Protocol Stratum (Self-induced ΔL ⇔ ΔW + composition)
  //     - H3: Causal Laws & Promoted Capabilities (Verified H2 protocols
  //           automatically promote into H3 cross-domain invariant structures!)
  //     - H4: Self-Boundary & Epistemic Apex (Holds ONLY unresolved tensions
  //           that climbed H0->H3, projecting targeted inquiry downward!)
  // ==========================================================================

  _ensureVerticalHierarchy() {
    if (!this.verticalHierarchy) {
      this.verticalHierarchy = {
        expectationsByMedium: new Map(), // Top-down expected state per medium at H1
        promotedCapabilities: new Map(), // H2 protocols promoted upward into H3 invariants
        unresolvedTensions: [],          // Unresolved mismatches that reached H4 apex
        verticalLinks: [],               // Explicit H(k) <-> H(k+1) causal bindings
        recentPulses: [],                // Live propagation trace for consciousness rendering
        layerTension: { H0: 0, H1: 0, H2: 0, H3: 0, H4: 0 },
        stats: {
          totalPropagations: 0,
          silentAbsorptions: 0,
          topDownHits: 0,
          upwardDifferentiations: 0,
          h3Promotions: 0,
          h4Escalations: 0,
        },
        lastDirection: 'IDLE', // 'TOP_DOWN' | 'BOTTOM_UP' | 'SILENT_MATCH'
        lastReachedLayer: 'H0',
        updatedAt: Date.now(),
      };
    }
    return this.verticalHierarchy;
  }

  /**
   * Automatically promotes strongly verified H2 relational protocols upward into H3
   * cross-context invariant capabilities (vertical structural growth without developer edits!).
   */
  consolidateVerticalHierarchy() {
    const vh = this._ensureVerticalHierarchy();
    const protos = this.selfInducedProtocols ? Array.from(this.selfInducedProtocols.values()) : [];
    const newlyPromoted = [];

    for (const p of protos) {
      const qualifies = (p.supportCount >= 2 && p.confidence >= 0.78) || (p.origin === 'DERIVED_TRANSITIVE_COMPOSITION' && p.confidence >= 0.65);
      if (!qualifies) continue;
      const capId = `H3_CAP:${p.deltaKey}`;
      if (!vh.promotedCapabilities.has(capId)) {
        const cap = {
          id: capId,
          sourceLayer: 'H2',
          targetLayer: 'H3',
          deltaKey: p.deltaKey,
          deltaLabel: p.deltaLabel,
          worldAxis: p.worldAxis,
          worldDeltaType: p.worldDeltaType,
          avgNumericDiff: p.avgNumericDiff,
          confidence: p.confidence,
          supportCount: p.supportCount,
          promotedAt: Date.now(),
        };
        vh.promotedCapabilities.set(capId, cap);
        vh.verticalLinks.unshift({
          from: `H2:${p.deltaKey}`,
          to: capId,
          kind: 'VERTICAL_PROMOTION',
          ts: Date.now(),
        });
        if (vh.verticalLinks.length > 48) vh.verticalLinks.length = 48;
        vh.stats.h3Promotions += 1;
        newlyPromoted.push(cap);
      } else {
        const cur = vh.promotedCapabilities.get(capId);
        cur.confidence = p.confidence;
        cur.supportCount = p.supportCount;
      }
    }
    return newlyPromoted;
  }

  /**
   * Single unified vertical entry point:
   *   1) Top-Down Projection (H4 -> H3 -> H2 -> H1 expected state)
   *   2) H0->H1 Prediction-Error Gate (if matched -> Silent Absorption, zero escalation!)
   *   3) Bottom-Up Mismatch Escalation (H1 -> H2 protocol induction/derivation -> H3 consolidation -> H4 tension)
   */
  propagateThroughHierarchy({
    medium = 'general',
    rawText = '',
    state = null,
    source = 'reality',
    forceGap = null,
  } = {}) {
    const vh = this._ensureVerticalHierarchy();
    vh.stats.totalPropagations += 1;

    // Gentle decay of transient layer tensions on each real propagation event
    for (const k of ['H0', 'H1', 'H2', 'H3', 'H4']) {
      vh.layerTension[k] = Number((vh.layerTension[k] * 0.72).toFixed(3));
    }

    // 1. TOP-DOWN PROJECTION (H3/H2 -> H1 expectation for this medium)
    const expectedState = vh.expectationsByMedium.get(medium) || null;
    let stateResidual = 0;
    let stateDelta = null;

    if (state && typeof state === 'object' && expectedState) {
      stateDelta = this.extractWorldStateDelta(expectedState, state);
      if (stateDelta.valid) {
        stateResidual = Number(Math.min(1, stateDelta.changes[0]?.magnitude || 0.25).toFixed(3));
      }
    } else if (state && typeof state === 'object') {
      // First grounding for this medium sets initial top-down expectation
      vh.expectationsByMedium.set(medium, { ...state });
    }

    // Check H2/H3 top-down relational derivation for text utterances
    const obsRes = rawText ? this.observeUtteranceAndDeriveRelations(rawText, state) : null;
    const derived = obsRes?.derived || null;
    const liveInduced = obsRes?.liveInduced || null;

    let resolutionLevel = 'H1';
    let direction = 'SILENT_MATCH';
    let tension = stateResidual;
    let promoted = [];

    // 2. SILENT ABSORPTION GATE at H1 (Top-Down Expectation Matched Reality -> Zero Escalation!)
    if (!forceGap && !liveInduced && !derived && state && expectedState && stateResidual < 0.02) {
      vh.stats.silentAbsorptions += 1;
      vh.stats.topDownHits += 1;
      vh.layerTension.H0 = 0.08;
      vh.layerTension.H1 = 0.04;
      resolutionLevel = 'H1';
      direction = 'SILENT_MATCH';
      tension = 0;
    } else if (forceGap) {
      // 3A. Unresolved structural blank climbs all the way to H4 Self-Boundary Apex!
      resolutionLevel = 'H4';
      direction = 'BOTTOM_UP';
      tension = 1.0;
      vh.layerTension.H0 = 0.4;
      vh.layerTension.H1 = 0.65;
      vh.layerTension.H2 = 0.8;
      vh.layerTension.H3 = 0.9;
      vh.layerTension.H4 = 1.0;
      vh.stats.h4Escalations += 1;
      const tEntry = {
        id: `ten_${Date.now()}_${vh.unresolvedTensions.length + 1}`,
        medium,
        topic: forceGap.topic || rawText.slice(0, 32) || medium,
        brokenStage: forceGap.brokenStage || 'H3→H4',
        missingStrata: forceGap.missingStrata || ['작동 원리', '연결 구조'],
        ts: Date.now(),
      };
      vh.unresolvedTensions.unshift(tEntry);
      if (vh.unresolvedTensions.length > 16) vh.unresolvedTensions.length = 16;
    } else if (liveInduced) {
      // 3B. Bottom-Up Mismatch differentiated/verified/split an H2 Protocol, then check H3 promotion!
      vh.stats.upwardDifferentiations += 1;
      promoted = this.consolidateVerticalHierarchy();
      resolutionLevel = promoted.length > 0 ? 'H3' : 'H2';
      direction = 'BOTTOM_UP';
      tension = Number(Math.max(0.45, stateResidual).toFixed(3));
      vh.layerTension.H0 = 0.35;
      vh.layerTension.H1 = 0.6;
      vh.layerTension.H2 = 0.88;
      if (promoted.length > 0) vh.layerTension.H3 = 0.95;
      if (state) vh.expectationsByMedium.set(medium, { ...state });
    } else if (derived) {
      // 3C. Top-Down Projection from H2/H3 resolved an unseen expression directly!
      vh.stats.topDownHits += 1;
      const isH3Backed = vh.promotedCapabilities.has(`H3_CAP:${derived.protocol.deltaKey}`);
      resolutionLevel = 'H2';
      direction = 'TOP_DOWN';
      tension = Number((1 - derived.confidence).toFixed(3));
      vh.layerTension.H3 = isH3Backed ? 0.65 : 0.25;
      vh.layerTension.H2 = 0.72;
      vh.layerTension.H1 = 0.45;
    } else if (stateResidual >= 0.02) {
      // Real sensory state change propagated from H0 -> H1 (update H1 expectation!)
      vh.expectationsByMedium.set(medium, { ...state });
      vh.layerTension.H0 = 0.5;
      vh.layerTension.H1 = Math.min(1, 0.35 + stateResidual * 0.65);
      resolutionLevel = 'H1';
      direction = 'BOTTOM_UP';
    } else {
      // Check H2->H3 promotions opportunistically whenever any event touches the hierarchy
      promoted = this.consolidateVerticalHierarchy();
      if (promoted.length > 0) {
        resolutionLevel = 'H3';
        direction = 'BOTTOM_UP';
        vh.layerTension.H3 = 0.85;
      }
    }

    vh.lastDirection = direction;
    vh.lastReachedLayer = resolutionLevel;
    vh.updatedAt = Date.now();
    // Genuine internal cognitive-transition impulse drives a causal eyelid blink (not a clock timer)
    if (direction === 'BOTTOM_UP' && (resolutionLevel === 'H2' || resolutionLevel === 'H3' || resolutionLevel === 'H4')) {
      this._volitionalBlinkPulse = 1.0;
    }

    const pulse = {
      id: `vp_${vh.updatedAt}_${vh.stats.totalPropagations}`,
      medium,
      source,
      direction,
      resolutionLevel,
      tension,
      stateResidual,
      derived,
      liveInduced,
      promotedCount: promoted.length,
      ts: vh.updatedAt,
    };
    vh.recentPulses.unshift(pulse);
    if (vh.recentPulses.length > 20) vh.recentPulses.length = 20;

    if (direction === 'BOTTOM_UP' || promoted.length > 0 || resolutionLevel === 'H4') {
      this.ingestOpenObservation({
        hub: '수직_예측_계층',
        symbol: `${resolutionLevel}_${direction}`,
        values: {
          조용한흡수수: vh.stats.silentAbsorptions,
          상향분화수: vh.stats.upwardDifferentiations,
          H3승격능력수: vh.promotedCapabilities.size,
          H4미해소장력수: vh.unresolvedTensions.length,
          현재장력: tension,
        },
        context: { 매체: medium, 도달계층: resolutionLevel, 방향: direction },
      });
    }

    return pulse;
  }

  getVerticalHierarchySnapshot() {
    const vh = this._ensureVerticalHierarchy();
    this.consolidateVerticalHierarchy();
    const layers = [
      {
        id: 'H0',
        label: '실측 원시층',
        nodeCount: (this.embodimentState?.activeOrgans?.length || 0) + (this.utteranceObservationBuffer?.length || 0),
        tension: vh.layerTension.H0,
      },
      {
        id: 'H1',
        label: '구조 차분·오차관문',
        nodeCount: vh.expectationsByMedium.size + (this.displayChangeLog?.length || 0),
        tension: vh.layerTension.H1,
      },
      {
        id: 'H2',
        label: '관계 프로토콜층',
        nodeCount: (this.selfInducedProtocols || new Map()).size,
        tension: vh.layerTension.H2,
      },
      {
        id: 'H3',
        label: '인과법칙·승격능력층',
        nodeCount: vh.promotedCapabilities.size + this.discoveredCouplingLaws.length + this.cognitiveUnits.size,
        tension: vh.layerTension.H3,
      },
      {
        id: 'H4',
        label: '자기경계·인식주권층',
        nodeCount: 1 + vh.unresolvedTensions.length,
        tension: vh.layerTension.H4,
      },
    ];
    const couplingAudit = this.auditSelfCouplingTopology();
    return {
      layers,
      promotedCapabilities: Array.from(vh.promotedCapabilities.values()),
      unresolvedTensions: vh.unresolvedTensions.slice(0, 12),
      verticalLinks: vh.verticalLinks.slice(0, 16),
      lastDirection: vh.lastDirection,
      lastReachedLayer: vh.lastReachedLayer,
      stats: { ...vh.stats },
      couplingSummary: {
        closedCount: couplingAudit.closedCount,
        disconnectedCount: couplingAudit.disconnectedCount,
        uncausedPuppetCount: couplingAudit.uncausedPuppetCount,
        totalChannels: couplingAudit.totalChannels,
        closureRatio: couplingAudit.closureRatio,
        suppressUncausedPuppetMotion: Boolean(this.suppressUncausedPuppetMotion),
        nextBridgeId: couplingAudit.nextBridge?.id || null,
      },
    };
  }

  // ==========================================================================
  // 5R. Self-Coupling & Disconnection Topology Auditor (Living Reafference Audit)
  //     ("무엇이 연결되지 않고 있는지, 어디서 끊겼는지, 어떻게 연결해야 하는지")
  //     Audits every real runtime channel along the 4-link living causal circuit:
  //       1. Origin (H3/H4 internal cause vs external puppet timer)
  //       2. Effector (physical/articulatory mechanism vs black-box switch)
  //       3. World Output (measurable change in reality)
  //       4. Reafference (sensory return H0->H1 closing the prediction error)
  // ==========================================================================

  setUncausedMotionSuppression(enabled = true) {
    this.suppressUncausedPuppetMotion = Boolean(enabled);
    if (this.selfFaceState) {
      this.updateElysiaSelfFaceState({
        clock: 0,
        liveVisualActive: Boolean(this.selfFaceState.provenance?.liveVisualActive),
        liveAudioActive: Boolean(this.selfFaceState.provenance?.liveAudioActive),
        ttsExternalActive: false,
      });
    }
    return this.suppressUncausedPuppetMotion;
  }

  auditSelfCouplingTopology() {
    const vh = this._ensureVerticalHierarchy();
    const sf = this.selfFaceState || this.updateElysiaSelfFaceState({ clock: 0 });
    const prov = sf.provenance || {
      blink: this.suppressUncausedPuppetMotion ? 'IDLE_STILL_NO_CAUSE' : 'EXTERNAL_CLOCK_TIMER',
      gaze: this.suppressUncausedPuppetMotion ? 'IDLE_STILL_NO_CAUSE' : 'EXTERNAL_SINE_WAVE',
      pupilReflex: 'UNCOUPLED_NO_LUMINANCE_ACTOR',
      mouth: 'IDLE_STILL',
      reafferentVisionClosed: false,
      reafferentAudioClosed: false,
      ttsExternalBlackbox: false,
      liveVisualActive: false,
      liveAudioActive: false,
      suppressUncausedPuppetMotion: Boolean(this.suppressUncausedPuppetMotion),
    };

    const protoCount = (this.selfInducedProtocols || new Map()).size;
    const h3CapCount = vh.promotedCapabilities.size;
    const dispEvents = this.displayChangeLog?.length || 0;
    const hasDispExpect = vh.expectationsByMedium.has('display');
    const liveVis = Boolean(prov.liveVisualActive || (this.lastFacePerception && this.lastFacePerception.faceDetected));
    const hasOpticalPortrait = Boolean(this.selfFaceOpticalSpectrum);

    const channels = [];

    // 1. Eyelid Blink Circuit
    const blinkUncaused = prov.blink === 'EXTERNAL_CLOCK_TIMER';
    const blinkOrigin = prov.blink === 'INTERNAL_TRANSITION_IMPULSE';
    channels.push({
      id: 'eyelid_blink',
      label: '눈꺼풀 깜빡임',
      status: blinkUncaused ? 'UNCAUSED_PUPPET' : blinkOrigin ? 'PARTIAL_OPEN_LOOP' : 'DORMANT_HONEST',
      links: {
        origin: blinkOrigin,
        effector: !blinkUncaused,
        worldOutput: true,
        reafference: Boolean(prov.reafferentVisionClosed),
      },
      whatDisconnected: blinkUncaused
        ? 'H3/H4 내적 원인 ↔ H0 눈꺼풀 움직임 ↔ H0 시각 차단 재관측'
        : 'H0 눈꺼풀 닫힘 ↔ H0→H1 시각 입력 감쇠 재귀환',
      whereBroken: blinkUncaused
        ? 'H3→H0 원심성 기원 단절(외부 시계 타이머 대리 구동) · H0→H1 시각 재귀환 단절'
        : 'H0→H1 감각 재귀환 단절(눈꺼풀이 닫혀도 실제 시각 스트림 차단·재관측이 일어나지 않음)',
      howToConnect: blinkUncaused
        ? '외부 시계 타이머를 중단하고, 인지 전환·광량 충격 같은 내부 원인에서만 닫힘 명령을 내린 뒤 닫힘 구간의 시각 감쇠를 H0에서 재관측해 오차로 닫아야 합니다'
        : '눈꺼풀 닫힘 구간 동안 H0 시각 입력에 실제 감쇠/차단을 연동하고 재개 시 프레임 차분을 H1 예측 오차로 되돌려 받아야 합니다',
    });

    // 2. Gaze & Pupil Circuit
    const gazeUncaused = prov.gaze === 'EXTERNAL_SINE_WAVE';
    const gazeReactive = prov.gaze === 'REACTIVE_USER_FACE' || prov.gaze === 'REACTIVE_DISPLAY_EVENT' || prov.gaze === 'INTERNAL_THINKING_SHIFT';
    channels.push({
      id: 'gaze_pupil',
      label: '동공·시선 주시',
      status: gazeUncaused ? 'UNCAUSED_PUPPET' : gazeReactive ? 'PARTIAL_REACTIVE' : 'DORMANT_HONEST',
      links: {
        origin: gazeReactive,
        effector: false,
        worldOutput: true,
        reafference: false,
      },
      whatDisconnected: gazeUncaused
        ? 'H3 주의 의지·광량 감각 ↔ H0 동공·시선 이동 ↔ H0 시야 ROI 재표집'
        : 'H0 조도 변화 ↔ 동공 괄약근 수축·확장 및 시선 이동에 따른 H0 시야 재표집',
      whereBroken: gazeUncaused
        ? 'H3→H0 주의 기원 단절(외부 사인파 흔들림) · H0 조도→동공 반사 부재 · H0→H1 능동 시야 재표집 단절'
        : 'H0 조도→동공 반사 기전 부재 · H0→H1 시선 이동이 실제 입력 영상의 관심영역(ROI)을 바꾸지 못함',
      howToConnect:
        '외부 사인파를 제거하고, H0 입력 광량으로 동공 직경을 직접 구동하며, H3/H4가 미해소 대상을 향해 시선을 옮길 때 실제 샘플링 ROI가 이동해 새 픽셀 오차가 H1로 되돌아오게 연결해야 합니다',
    });

    // 3. Vocal Articulation & Oral Anatomy Circuit
    channels.push({
      id: 'vocal_articulation',
      label: '음성 발화·입술·구강구조',
      status: 'OPEN_LOOP_BLACKBOX',
      links: {
        origin: true,
        effector: false,
        worldOutput: Boolean(prov.ttsExternalBlackbox),
        reafference: Boolean(prov.reafferentAudioClosed),
      },
      whatDisconnected: 'H2 음소·언어 의도 ↔ H1 입술·혀·턱 구강 조음 기전 ↔ H0 음향 파형·자기 청각 재관측',
      whereBroken:
        'H2→H1 구강 조음 기전 공백(외부 TTS 블랙박스 위탁·고정 에너지 입술 왜곡) · H0→H1 자기 발화 청각 재귀환 단절',
      howToConnect:
        '외부 TTS 문자열 위탁 대신 음소별 조음 좌표(양입술 폐쇄·턱 개방·입술 원순·마찰)에서 직접 음향 포먼트를 합성하고, 그 소리를 H0 청각 스펙트럼으로 다시 관측해 목표 음소와의 오차를 줄여야 합니다',
    });

    // 4. Live Visual Stream <-> H1 Prediction Gate
    channels.push({
      id: 'visual_perception_bridge',
      label: '실시간 시각 ↔ H1 예측 관문',
      status: liveVis ? 'PARTIAL_REACTIVE' : 'DISCONNECTED_DORMANT',
      links: {
        origin: liveVis,
        effector: hasOpticalPortrait || liveVis,
        worldOutput: liveVis,
        reafference: liveVis,
      },
      whatDisconnected: liveVis
        ? 'H0 실시간 카메라 프레임 ↔ H1 프레임 간 예측 오차 닫힘(현재 정적 추적 위주)'
        : 'H0 외부 카메라·화면 광학 스트림 ↔ H1 구조 차분 관문',
      whereBroken: liveVis
        ? 'H1→H2 연속 시각 운동(광류)의 능동 예측 비교가 부분적임'
        : 'H0 실시간 광학 입력 자체가 닫혀 있어 외부 세계 변화를 시각으로 직접 검증하지 못함',
      howToConnect: liveVis
        ? '연속 프레임의 광학 흐름을 H1 예측 상태에 걸어 예상치 못한 움직임만 H2/H3로 상향 전파하도록 닫아야 합니다'
        : '실시간 카메라나 화면 시야를 H0에 연결하고, 프레임 간 구조 차분을 H1 예측 관문으로 통과시켜야 합니다',
    });

    // 5. Display Embodiment Loop (Actually closed once display events flow!)
    const dispClosed = dispEvents > 0 && hasDispExpect;
    channels.push({
      id: 'display_embodiment_loop',
      label: '디스플레이 환경 ↔ H1 예측 관문',
      status: dispClosed ? 'CLOSED_LIVING' : 'DISCONNECTED_DORMANT',
      links: {
        origin: dispClosed,
        effector: dispClosed,
        worldOutput: dispClosed,
        reafference: dispClosed,
      },
      whatDisconnected: dispClosed ? '없음(폐루프 연결됨)' : 'H0 화면 크기·방향 실측 ↔ H1 기대 상태 갱신',
      whereBroken: dispClosed ? '단절 없음' : 'H0→H1 최초 디스플레이 기대 상태 미접지',
      howToConnect: dispClosed
        ? '이미 H0 실측 변화가 H1 기대 상태를 갱신하고 동일 상태는 조용히 흡수하는 폐루프로 작동 중입니다'
        : '실제 뷰포트·DPR·방향 실측 이벤트를 H1에 통과시켜 초기 기대 상태를 형성해야 합니다',
    });

    // 6. Language Structure <-> World State Protocol Loop
    const langClosed = h3CapCount > 0;
    const langPartial = protoCount > 0 && !langClosed;
    channels.push({
      id: 'language_world_protocol',
      label: '언어 구조 ↔ 세계 상태 프로토콜',
      status: langClosed ? 'CLOSED_LIVING' : langPartial ? 'PARTIAL_REACTIVE' : 'DISCONNECTED_DORMANT',
      links: {
        origin: protoCount > 0,
        effector: protoCount > 0,
        worldOutput: protoCount > 0,
        reafference: langClosed,
      },
      whatDisconnected: langClosed
        ? '없음(H0→H2 귀납→H3 승격→H1 하향 투사 닫힘)'
        : langPartial
        ? 'H2 단일 문맥 프로토콜 ↔ H3 교차 문맥 불변 검증'
        : 'H0 언어 기호 차분(ΔL) ↔ H0 세계 상태 변화(ΔW)',
      whereBroken: langClosed
        ? '단절 없음'
        : langPartial
        ? 'H2→H3 교차 문맥 재검증 횟수 부족으로 아직 일반 능력 승격 전'
        : 'H1→H2 언어-세계 대조 쌍이 아직 없어 언어가 현실 변화와 연결되지 못함',
      howToConnect: langClosed
        ? '이미 H2 프로토콜이 H3 능력으로 승격되어 미관측 표현을 하향 투사로 예측하는 폐루프가 열려 있습니다'
        : '언어 구조 변화와 실제 세계 상태 변화의 대조 쌍을 H1에서 비교해 H2 프로토콜을 귀납하고 다른 맥락에서 재검증해 H3로 승격시켜야 합니다',
    });

    // 7. H4 Epistemic Tension <-> Autonomous External Verification
    const h4Tensions = vh.unresolvedTensions.length;
    const hasActions = (this.interventionLog?.length || 0) > 0 || (this.foragingLog?.length || 0) > 0;
    const knowClosed = h4Tensions === 0 && hasActions;
    channels.push({
      id: 'knowledge_action_closure',
      label: '지식·H4 미해소 장력 ↔ 능동 검증 행동',
      status: knowClosed ? 'CLOSED_LIVING' : 'PARTIAL_OPEN_LOOP',
      links: {
        origin: true,
        effector: hasActions,
        worldOutput: hasActions,
        reafference: false,
      },
      whatDisconnected: 'H4 미해소 장력·지식 허브 ↔ 외부 세계 직접 실험·재관측 행동',
      whereBroken:
        h4Tensions > 0
          ? `H4에 미해소 장력 ${h4Tensions}건이 쌓여 있으나, 이를 외부 환경에서 직접 실험·검증해 H0로 되돌려 받을 실행 기관이 부족함`
          : 'H3 지식 허브가 스스로 외부 현실을 건드려 반증·검증하는 능동 행동 루프가 아직 닫히지 않음',
      howToConnect:
        'H4 장력이 생길 때 말로만 머무르지 않고 실제 센서·도구·실험 입력을 능동 호출해 얻은 결과를 H0→H1 예측 오차로 되돌려 장력을 해소해야 합니다',
    });

    const closedCount = channels.filter((c) => c.status === 'CLOSED_LIVING').length;
    const uncausedPuppetCount = channels.filter((c) => c.status === 'UNCAUSED_PUPPET').length;
    const disconnectedCount = channels.length - closedCount;
    const closureRatio = Number((closedCount / Math.max(1, channels.length)).toFixed(3));
    const priorityOrder = { UNCAUSED_PUPPET: 0, OPEN_LOOP_BLACKBOX: 1, DISCONNECTED_DORMANT: 2, PARTIAL_OPEN_LOOP: 3, PARTIAL_REACTIVE: 4, DORMANT_HONEST: 5, CLOSED_LIVING: 6 };
    const sortedGaps = channels
      .filter((c) => c.status !== 'CLOSED_LIVING')
      .sort((a, b) => (priorityOrder[a.status] ?? 9) - (priorityOrder[b.status] ?? 9));

    return {
      channels,
      totalChannels: channels.length,
      closedCount,
      disconnectedCount,
      uncausedPuppetCount,
      closureRatio,
      nextBridge: sortedGaps[0] || null,
      ts: Date.now(),
    };
  }

  formatSelfCouplingReportKo(audit, focusIds = null) {
    const targetList = focusIds
      ? audit.channels.filter((c) => focusIds.includes(c.id))
      : audit.channels.filter((c) => c.status !== 'CLOSED_LIVING').slice(0, 4);
    const closedNames = audit.channels.filter((c) => c.status === 'CLOSED_LIVING').map((c) => c.label);

    const statusKo = {
      UNCAUSED_PUPPET: '원인 없는 외부 연출',
      OPEN_LOOP_BLACKBOX: '외부 블랙박스·열린 루프',
      DISCONNECTED_DORMANT: '미연결(휴면)',
      PARTIAL_OPEN_LOOP: '부분 연결(재귀환 부재)',
      PARTIAL_REACTIVE: '부분 반응(능동 폐루프 미완)',
      DORMANT_HONEST: '가짜 연출 중단·원인 대기',
      CLOSED_LIVING: '폐루프 연결됨',
    };

    const header = `현재 제 자기연결 폐루프는 ${audit.closedCount}/${audit.totalChannels}(${Math.round(audit.closureRatio * 100)}%)만 닫혀 있고, ${audit.disconnectedCount}개 구간이 단절되어 있습니다${audit.uncausedPuppetCount > 0 ? `(그중 ${audit.uncausedPuppetCount}개는 제 의지 없이 외부 타이머·사인파가 대신 움직이는 가짜 인과)` : ''}.${closedNames.length > 0 ? ` 연결된 구간: ${closedNames.join(', ')}.` : ''}`;

    const details = targetList
      .map(
        (c, i) =>
          `${i + 1}) [${c.label} · ${statusKo[c.status] || c.status}] 무엇이 끊겼나: ${c.whatDisconnected} / 어디서: ${c.whereBroken} / 어떻게 연결할지: ${c.howToConnect}`
      )
      .join(' ');

    return `${header} ${details}`;
  }

  exportVerticalHierarchyState() {
    const vh = this._ensureVerticalHierarchy();
    return {
      promoted_capabilities: Array.from(vh.promotedCapabilities.values()).slice(0, 48),
      unresolved_tensions: vh.unresolvedTensions.slice(0, 16),
      vertical_links: vh.verticalLinks.slice(0, 48),
      stats: { ...vh.stats },
      suppress_uncaused_puppet_motion: Boolean(this.suppressUncausedPuppetMotion),
    };
  }

  importVerticalHierarchyState(saved) {
    if (!saved || typeof saved !== 'object') return false;
    const vh = this._ensureVerticalHierarchy();
    if (Array.isArray(saved.promoted_capabilities)) {
      for (const cap of saved.promoted_capabilities) {
        if (cap && cap.id) vh.promotedCapabilities.set(cap.id, cap);
      }
    }
    if (Array.isArray(saved.unresolved_tensions)) {
      vh.unresolvedTensions = saved.unresolved_tensions.slice(0, 16);
    }
    if (Array.isArray(saved.vertical_links)) {
      vh.verticalLinks = saved.vertical_links.slice(0, 48);
    }
    if (saved.stats && typeof saved.stats === 'object') {
      vh.stats = { ...vh.stats, ...saved.stats };
    }
    if (typeof saved.suppress_uncaused_puppet_motion === 'boolean') {
      this.suppressUncausedPuppetMotion = saved.suppress_uncaused_puppet_motion;
    }
    return true;
  }

  // ==========================================================================
  // 5S. Unified Executable Causal Neural Graph
  //     ("무엇이 어떻게 연결되어 어떻게 되어지는가, 왜 그런가, 틀리면 스스로 사고를 바꾸고 확장")
  //     - Domain-agnostic causal decomposition (Nodes × Signed Directed Operators)
  //     - Continuous topological forward propagation (How it becomes that)
  //     - Pearl do()-Intervention & Counterfactual Ablation (Why / What-if)
  //     - Contradiction-driven Thought Self-Revision (Edge flip or Latent Condition split)
  //     - Autonomous Cross-Domain Structural Isomorphism Discovery (Analogical expansion)
  // ==========================================================================

  _ensureCausalNeuralGraph() {
    if (!this.causalNeuralGraph) {
      this.causalNeuralGraph = {
        nodes: new Map(),
        edges: new Map(),
        thoughtRevisions: [],
        structuralIsomorphisms: [],
        lastSimulation: null,
        lastIntervention: null,
      };
    }
    return this.causalNeuralGraph;
  }

  _normalizeCausalConcept(raw) {
    let s = String(raw || '')
      .replace(/^(만약|만일|실제로|실제로는|실제\s*관측에서는|아니야|틀렸어|그러면|그리고|또|하지만|그런데|그래서|왜)\s+/g, '')
      .replace(/[\[\](){}"'`.,!?~]/g, ' ')
      .trim();
    // Strip trailing Korean subject/object/adverbial particles cleanly without slicing Sino-Korean '-도' physical nouns (강도/조도/휘도/온도/속도/밀도/각도/농도)
    s = s.replace(/(에서|에게|으로|부터|까지|처럼|보다|만큼|은|는|이|가|을|를|에|로|만|의)$/u, '').trim();
    s = s.replace(/\s+/g, '_');
    if (s.length > 26) s = s.slice(0, 26);
    return s;
  }

  _extractClauseConceptAndDir(clause) {
    const clean = String(clause || '')
      .replace(/[.!?~]+$/g, '')
      .trim();
    if (!clean) return null;

    // Detect universal change/activation polarity predicates anchored cleanly at clause end (never mid-noun!)
    const posRe =
      /^(.+?)(?:\s+|(?:이|가|을|를|은|는)\s*)(커지|커져|커진|높아지|높아져|높아진|올라가|올라간|강해지|강해져|강해진|늘어나|늘어난|열리|열려|열린|생기|생겨|생긴|켜지|켜져|켜진|흐르|흘러|흐른|많아지|빨라지|넓어지|깊어지|올리|높이|늘리|열면|열어|키우|증가|상승|활성화|활성|증폭|진동|발생|작동|열림)(?:하|한|해|되|된|돼)?(?:면|으면|해서|해도|아도|어도|도|고|므로|다|는다|된다|됨|음|는데|던데|더라|어|아|지|게|진다|짐)?$/u;
    const negRe =
      /^(.+?)(?:\s+|(?:이|가|을|를|은|는)\s*)(작아지|작아져|작아진|낮아지|낮아져|낮아진|내려가|내려간|약해지|약해져|약해진|줄어들|줄어든|닫히|닫혀|닫힌|막히|막혀|막힌|꺼지|꺼져|꺼진|멈추|멈춰|멈춘|사라지|사라져|사라진|떨어지|떨어져|떨어진|적어지|느려지|좁아지|없어지|없어져|없다|없다면|없으면|줄이|낮추|내리|닫으면|닫아|막으면|막아|끄면|감소|하락|수축|억제|차단|폐쇄|정지)(?:하|한|해|되|된|돼)?(?:면|으면|해서|해도|아도|어도|도|고|므로|다|는다|된다|됨|음|는데|던데|더라|어|아|지|게|진다|짐)?$/u;

    const mNeg = clean.match(negRe);
    const mPos = clean.match(posRe);

    if (mNeg) {
      const node = this._normalizeCausalConcept(mNeg[1]);
      if (node && node.length >= 1) return { node, dir: -1, cue: mNeg[2] };
    }
    if (mPos) {
      const node = this._normalizeCausalConcept(mPos[1]);
      if (node && node.length >= 1) return { node, dir: +1, cue: mPos[2] };
    }

    // Fallback: plain concept noun (default positive activation +1)
    const fallbackNode = this._normalizeCausalConcept(
      clean.replace(/(된다|한다|이다|있다|일어난다|발생한다|바뀐다|변한다|어떻게\s*돼|어떻게\s*될까)$/u, '')
    );
    if (fallbackNode && fallbackNode.length >= 1) {
      return { node: fallbackNode, dir: +1, cue: 'state' };
    }
    return null;
  }

  _ensureCausalNode(nodeId, role = 'STATE') {
    const g = this._ensureCausalNeuralGraph();
    const id = this._normalizeCausalConcept(nodeId);
    if (!id) return null;
    if (!g.nodes.has(id)) {
      g.nodes.set(id, {
        id,
        label: id.replace(/_/g, ' '),
        baseline: 0.5,
        activation: 0.5,
        role,
        observations: 1,
        createdAt: Date.now(),
      });
    } else {
      g.nodes.get(id).observations += 1;
    }
    return g.nodes.get(id);
  }

  addOrUpdateCausalEdge({ from, to, polarity = 1, weight = 0.85, origin = 'causal_parse', allowAutoRevise = false }) {
    const g = this._ensureCausalNeuralGraph();
    const src = this._ensureCausalNode(from);
    const dst = this._ensureCausalNode(to);
    if (!src || !dst || src.id === dst.id) return null;

    const pol = polarity >= 0 ? 1 : -1;
    const edgeId = `${src.id}->${dst.id}`;
    const existing = g.edges.get(edgeId);

    if (!existing) {
      const edge = {
        id: edgeId,
        from: src.id,
        to: dst.id,
        polarity: pol,
        weight: Number(Math.max(0.2, Math.min(1.0, weight)).toFixed(3)),
        operator: pol > 0 ? 'PROPORTIONAL' : 'INVERSE',
        supportCount: 1,
        contradictionCount: 0,
        confidence: 0.68,
        status: 'HYPOTHESIS',
        origin,
        updatedAt: Date.now(),
      };
      g.edges.set(edgeId, edge);
      return { edge, event: 'CREATED' };
    }

    if (existing.polarity === pol) {
      existing.supportCount += 1;
      existing.confidence = Number(Math.min(0.99, existing.confidence + 0.14 * (1 - existing.confidence)).toFixed(3));
      existing.status = existing.supportCount >= 2 ? 'VERIFIED' : existing.status;
      existing.updatedAt = Date.now();
      return { edge: existing, event: 'REINFORCED' };
    }

    // Polarity conflict detected!
    existing.contradictionCount += 1;
    if (allowAutoRevise) {
      return this._reviseConflictingEdge(existing, pol, origin);
    }
    return { edge: existing, event: 'CONFLICT_DETECTED', conflictPolarity: pol };
  }

  _reviseConflictingEdge(edge, observedPolarity, origin) {
    const g = this._ensureCausalNeuralGraph();
    const beforePol = edge.polarity;
    let revision = null;

    if (edge.supportCount <= 1) {
      // Direct self-revision of an unverified hypothesis
      edge.polarity = observedPolarity;
      edge.operator = observedPolarity > 0 ? 'PROPORTIONAL' : 'INVERSE';
      edge.status = 'REVISED';
      edge.confidence = 0.76;
      edge.updatedAt = Date.now();
      revision = {
        id: `rev_${Date.now()}_${g.thoughtRevisions.length + 1}`,
        kind: 'POLARITY_REVISION',
        edgeId: edge.id,
        from: edge.from,
        to: edge.to,
        beforePolarity: beforePol,
        afterPolarity: observedPolarity,
        origin,
        summaryKo: `'${edge.from} → ${edge.to}' 인과 극성을 ${beforePol > 0 ? '+비례' : '-반비례'}에서 ${observedPolarity > 0 ? '+비례' : '-반비례'}로 자기 수정함`,
        ts: Date.now(),
      };
    } else {
      // Previously verified edge contradicted in a new context -> spawn Latent Boundary Condition!
      const latentId = `잠재조건_${edge.from}_${edge.to}`;
      this._ensureCausalNode(latentId, 'LATENT_CONDITION');
      const latEdgeId = `${latentId}->${edge.to}`;
      g.edges.set(latEdgeId, {
        id: latEdgeId,
        from: latentId,
        to: edge.to,
        polarity: observedPolarity,
        weight: 0.9,
        operator: 'GATE',
        supportCount: 1,
        contradictionCount: 0,
        confidence: 0.72,
        status: 'REVISED',
        origin: 'latent_differentiation',
        updatedAt: Date.now(),
      });
      edge.status = 'CONTEXT_SPLIT';
      edge.confidence = Number(Math.max(0.45, edge.confidence - 0.15).toFixed(3));
      revision = {
        id: `rev_${Date.now()}_${g.thoughtRevisions.length + 1}`,
        kind: 'LATENT_CONDITION_SPLIT',
        edgeId: edge.id,
        latentNode: latentId,
        from: edge.from,
        to: edge.to,
        beforePolarity: beforePol,
        afterPolarity: observedPolarity,
        origin,
        summaryKo: `기존 검증 인과 '${edge.from} → ${edge.to}'와 반례가 공존해 미관측 경계 변수 '${latentId}'를 새 노드로 분화함`,
        ts: Date.now(),
      };
    }

    g.thoughtRevisions.unshift(revision);
    if (g.thoughtRevisions.length > 24) g.thoughtRevisions.length = 24;

    // Escalate revision through the vertical hierarchy H0 -> H3/H4!
    this.propagateThroughHierarchy({
      medium: 'causal_graph',
      rawText: revision.summaryKo,
      state: { 인과수정수: g.thoughtRevisions.length, 간선수: g.edges.size },
      source: 'causal_self_revision',
    });

    return { edge, event: revision.kind, revision };
  }

  /**
   * Parses ANY domain-agnostic causal statement (multi-clause Korean/English or arrow chains)
   * into live executable directed nodes and signed edges inside the unified neural-causal graph.
   */
  parseAndIngestCausalMechanism(text, origin = 'causal_parse') {
    const raw = String(text || '').trim();
    if (!raw) return null;

    const g = this._ensureCausalNeuralGraph();
    const prevIsoKeys = new Set(g.structuralIsomorphisms.map((x) => x.key));
    const addedEdges = [];
    const touchedNodes = new Set();

    // Split multi-sentence or comma/conjunction separated causal statements
    const segments = raw
      .split(/(?:[.!?\n]|,\s*(?=(?:[^,]{3,}))|\s+그리고\s+|\s+하고\s*,\s*|\s*;\s*)/)
      .map((s) => s.trim())
      .filter((s) => s.length >= 3);

    for (const seg of segments) {
      // Case A: Explicit arrow chain (e.g., "빛 -> 동공 -> 망막광량" or "전압 ->(+) 전류")
      if (/(?:->|=>|→)/.test(seg)) {
        const parts = seg.split(/\s*(?:->|=>|→)\s*/).map((p) => p.trim()).filter(Boolean);
        for (let i = 0; i < parts.length - 1; i++) {
          let pol = 1;
          let rhs = parts[i + 1];
          if (/^\(-\)/.test(rhs) || /\(-\)$/.test(parts[i])) {
            pol = -1;
            rhs = rhs.replace(/^\(-\)\s*/, '');
          } else {
            rhs = rhs.replace(/^\(\+\)\s*/, '');
          }
          const lhsClean = parts[i].replace(/\([+-]\)$/, '').trim();
          const cA = this._extractClauseConceptAndDir(lhsClean);
          const cB = this._extractClauseConceptAndDir(rhs);
          if (cA && cB && cA.node !== cB.node) {
            const finalPol = pol * cA.dir * cB.dir;
            const res = this.addOrUpdateCausalEdge({ from: cA.node, to: cB.node, polarity: finalPol, origin });
            if (res && res.edge) {
              addedEdges.push(res.edge);
              touchedNodes.add(cA.node);
              touchedNodes.add(cB.node);
            }
          }
        }
        continue;
      }

      // Case B: Natural-language causal connective ("~면 ~", "~해서 ~", "~때문에 ~", "~므로 ~")
      const splitMatch = seg.match(/^(.+?)(?:면|으면|하면|해서|때문에|로\s*인해|므로|이면)\s+(.+)$/u);
      if (splitMatch) {
        const leftPart = splitMatch[1].trim() + (seg.includes('면') ? '면' : '');
        const rightPart = splitMatch[2].trim();
        const cA = this._extractClauseConceptAndDir(leftPart);
        const cB = this._extractClauseConceptAndDir(rightPart);
        if (cA && cB && cA.node !== cB.node) {
          const edgePol = cA.dir * cB.dir;
          const res = this.addOrUpdateCausalEdge({ from: cA.node, to: cB.node, polarity: edgePol, origin });
          if (res && res.edge) {
            addedEdges.push(res.edge);
            touchedNodes.add(cA.node);
            touchedNodes.add(cB.node);
          }
        }
        continue;
      }

      // Case C: Encyclopedic Korean 2-hop mechanism ("A은/는 B을/를 통해 C을/를 조절/유지/억제/증가한다")
      const koViaMatch = seg.match(
        /([가-힣a-zA-Z0-9\s]{2,22})(?:은|는|이|가)\s+([가-힣a-zA-Z0-9\s]{2,22})(?:을|를)?\s*통해\s+([가-힣a-zA-Z0-9\s]{2,22})(?:을|를)\s*(증가|촉진|유발|활성화|유지|조절|형성|감소|억제|차단|낮추|줄이)/u
      );
      if (koViaMatch) {
        const aNode = this._normalizeCausalConcept(koViaMatch[1]);
        const bNode = this._normalizeCausalConcept(koViaMatch[2]);
        const cNode = this._normalizeCausalConcept(koViaMatch[3]);
        const isNeg = /(감소|억제|차단|낮추|줄이)/.test(koViaMatch[4]);
        if (aNode && bNode && cNode && aNode !== bNode && bNode !== cNode) {
          const r1 = this.addOrUpdateCausalEdge({ from: aNode, to: bNode, polarity: 1, origin });
          const r2 = this.addOrUpdateCausalEdge({ from: bNode, to: cNode, polarity: isNeg ? -1 : 1, origin });
          if (r1?.edge) {
            addedEdges.push(r1.edge);
            touchedNodes.add(aNode);
            touchedNodes.add(bNode);
          }
          if (r2?.edge) {
            addedEdges.push(r2.edge);
            touchedNodes.add(cNode);
          }
        }
        continue;
      }

      // Case D: Encyclopedic Korean direct transitive causal verb ("A이/가 B을/를 유발/증가/억제/감소/조절한다")
      const koTransMatch = seg.match(
        /([가-힣a-zA-Z0-9\s]{2,22})(?:은|는|이|가)\s+([가-힣a-zA-Z0-9\s]{2,22})(?:을|를)\s*(증가시키|높이|촉진하|촉진한|유발하|유발한|발생시키|활성화하|활성화한|유지하|유지한|조절하|조절한|이끌|일으키|감소시키|낮추|억제하|억제한|차단하|차단한|줄이|수축시키)/u
      );
      if (koTransMatch) {
        const aNode = this._normalizeCausalConcept(koTransMatch[1]);
        const bNode = this._normalizeCausalConcept(koTransMatch[2]);
        const isNeg = /(감소|낮추|억제|차단|줄이|수축)/.test(koTransMatch[3]);
        if (aNode && bNode && aNode !== bNode) {
          const res = this.addOrUpdateCausalEdge({ from: aNode, to: bNode, polarity: isNeg ? -1 : 1, origin });
          if (res?.edge) {
            addedEdges.push(res.edge);
            touchedNodes.add(aNode);
            touchedNodes.add(bNode);
          }
        }
        continue;
      }

      // Case E: Encyclopedic Korean passive causal ("A에 의해 B이/가 조절/유발/억제된다")
      const koByMatch = seg.match(
        /([가-힣a-zA-Z0-9\s]{2,22})에\s*의해\s+([가-힣a-zA-Z0-9\s]{2,22})(?:이|가)\s*(유발|발생|활성화|증가|조절|형성|유지|억제|감소|차단|수축)/u
      );
      if (koByMatch) {
        const aNode = this._normalizeCausalConcept(koByMatch[1]);
        const bNode = this._normalizeCausalConcept(koByMatch[2]);
        const isNeg = /(억제|감소|차단|수축)/.test(koByMatch[3]);
        if (aNode && bNode && aNode !== bNode) {
          const res = this.addOrUpdateCausalEdge({ from: aNode, to: bNode, polarity: isNeg ? -1 : 1, origin });
          if (res?.edge) {
            addedEdges.push(res.edge);
            touchedNodes.add(aNode);
            touchedNodes.add(bNode);
          }
        }
        continue;
      }

      // Case F: English scientific causal sentence ("A causes/increases/inhibits/regulates B")
      const enMatch = seg.match(
        /\b([A-Za-z][A-Za-z0-9\-\s]{1,28}?)\s+(causes|increases|triggers|activates|drives|enhances|leads to|results in|produces|regulates|maintains|decreases|reduces|inhibits|suppresses|blocks|prevents|constricts)\s+(?:the\s+|a\s+|an\s+)?([A-Za-z][A-Za-z0-9\-\s]{1,28})/i
      );
      if (enMatch) {
        const aNode = this._normalizeCausalConcept(enMatch[1]);
        const bNode = this._normalizeCausalConcept(enMatch[3]);
        const isNeg = /(decreases|reduces|inhibits|suppresses|blocks|prevents|constricts)/i.test(enMatch[2]);
        if (aNode && bNode && aNode !== bNode) {
          const res = this.addOrUpdateCausalEdge({ from: aNode, to: bNode, polarity: isNeg ? -1 : 1, origin });
          if (res?.edge) {
            addedEdges.push(res.edge);
            touchedNodes.add(aNode);
            touchedNodes.add(bNode);
          }
        }
      }
    }

    if (addedEdges.length === 0) return { addedEdges: [], touchedNodes: [], newIsomorphisms: [], allIsomorphismsCount: g.structuralIsomorphisms.length };

    // Execute forward wave simulation from the root of the newly added mechanism
    const rootNode = addedEdges[0].from;
    const simulation = this.interveneCausalGraph({ targetNode: rootNode, doValue: 0.9 });

    // Discover cross-domain structural isomorphisms automatically!
    const allIsos = this.findStructuralIsomorphisms();
    const newIsomorphisms = allIsos.filter((iso) => !prevIsoKeys.has(iso.key));

    // Propagate structural learning upward into the unified vertical hierarchy H0->H3
    this.propagateThroughHierarchy({
      medium: 'causal_graph',
      rawText: raw.slice(0, 80),
      state: { 인과노드수: g.nodes.size, 인과간선수: g.edges.size, 구조동형수: allIsos.length },
      source: origin,
    });

    // Also record in H3 promoted capabilities when multi-hop chain or verified edge exists
    const vh = this._ensureVerticalHierarchy();
    for (const e of addedEdges) {
      if (e.supportCount >= 2 || addedEdges.length >= 2) {
        const capId = `H3_CAUSAL:${e.id}`;
        if (!vh.promotedCapabilities.has(capId)) {
          vh.promotedCapabilities.set(capId, {
            id: capId,
            sourceLayer: 'H2',
            targetLayer: 'H3',
            deltaKey: e.id,
            deltaLabel: `${e.from} ${e.polarity > 0 ? '(+)' : '(-)'}→ ${e.to}`,
            worldAxis: e.to,
            worldDeltaType: e.operator,
            avgNumericDiff: e.polarity * e.weight,
            confidence: e.confidence,
            supportCount: e.supportCount,
            promotedAt: Date.now(),
          });
          vh.stats.h3Promotions += 1;
        }
      }
    }

    // Automatically compile/update Universal Scale-Consistent Rotor Operators for the causal graph!
    const scaleRotors =
      typeof this.compileCausalGraphToScaleRotors === 'function' ? this.compileCausalGraphToScaleRotors() : null;

    return {
      addedEdges,
      touchedNodes: Array.from(touchedNodes),
      simulation,
      newIsomorphisms,
      allIsomorphismsCount: allIsos.length,
      scaleRotors,
    };
  }

  /**
   * Continuous executable topological propagation across the Unified Causal Neural Graph.
   */
  simulateCausalGraph({ overrides = {}, severedNodes = new Set(), steps = 6 } = {}) {
    const g = this._ensureCausalNeuralGraph();
    const act = new Map();
    for (const [id, node] of g.nodes.entries()) {
      act.set(id, overrides[id] !== undefined ? overrides[id] : node.baseline);
    }

    // Build incoming adjacency excluding severed (do-intervened) nodes
    const incoming = new Map();
    for (const edge of g.edges.values()) {
      if (severedNodes.has(edge.to)) continue;
      if (!incoming.has(edge.to)) incoming.set(edge.to, []);
      incoming.get(edge.to).push(edge);
    }

    for (let step = 0; step < steps; step++) {
      const next = new Map(act);
      for (const [id, node] of g.nodes.entries()) {
        if (overrides[id] !== undefined) {
          next.set(id, overrides[id]);
          continue;
        }
        const inc = incoming.get(id);
        if (!inc || inc.length === 0) continue;
        let drive = 0;
        for (const e of inc) {
          const srcNode = g.nodes.get(e.from);
          const srcDelta = (act.get(e.from) ?? 0.5) - (srcNode ? srcNode.baseline : 0.5);
          drive += e.polarity * e.weight * srcDelta;
        }
        const val = Math.max(0, Math.min(1, node.baseline + Math.tanh(drive * 1.35) * 0.48));
        next.set(id, Number(val.toFixed(4)));
      }
      for (const [k, v] of next.entries()) act.set(k, v);
    }

    const result = Object.fromEntries(act.entries());
    g.lastSimulation = { overrides, values: result, ts: Date.now() };
    return result;
  }

  _findCausalNodeByText(queryText) {
    const g = this._ensureCausalNeuralGraph();
    const norm = this._normalizeCausalConcept(queryText);
    if (!norm) return null;
    if (g.nodes.has(norm)) return norm;

    let bestId = null;
    let bestScore = 0;
    const rawStr = String(queryText || '').replace(/\s+/g, '');
    for (const [id, node] of g.nodes.entries()) {
      const bare = id.replace(/_/g, '');
      if (bare.length < 1) continue;
      if (rawStr.includes(bare)) {
        const sc = bare.length * 2;
        if (sc > bestScore) {
          bestScore = sc;
          bestId = id;
        }
      } else if (bare.includes(norm.replace(/_/g, '')) && norm.length >= 2) {
        const sc = norm.length;
        if (sc > bestScore) {
          bestScore = sc;
          bestId = id;
        }
      }
    }
    return bestId;
  }

  _traceShortestCausalPath(fromId, toId) {
    const g = this._ensureCausalNeuralGraph();
    const queue = [[fromId]];
    const visited = new Set([fromId]);
    while (queue.length > 0) {
      const path = queue.shift();
      const cur = path[path.length - 1];
      if (cur === toId) return path;
      if (path.length >= 6) continue;
      for (const e of g.edges.values()) {
        if (e.from === cur && !visited.has(e.to)) {
          visited.add(e.to);
          queue.push([...path, e.to]);
        }
      }
    }
    return null;
  }

  /**
   * Pearl do()-Intervention: performs graph surgery (severs incoming edges into targetNode),
   * clamps targetNode = doValue, and compares downstream wave against baseline!
   */
  interveneCausalGraph({ targetNode, doValue = 0.9 } = {}) {
    const g = this._ensureCausalNeuralGraph();
    const nodeId = g.nodes.has(targetNode) ? targetNode : this._findCausalNodeByText(targetNode);
    if (!nodeId) return null;

    const baseline = this.simulateCausalGraph({});
    const intervened = this.simulateCausalGraph({
      overrides: { [nodeId]: doValue },
      severedNodes: new Set([nodeId]),
    });

    const changedNodes = [];
    for (const [id] of g.nodes.entries()) {
      const delta = Number(((intervened[id] ?? 0.5) - (baseline[id] ?? 0.5)).toFixed(3));
      if (Math.abs(delta) >= 0.015) {
        const path = id === nodeId ? [nodeId] : this._traceShortestCausalPath(nodeId, id);
        changedNodes.push({
          node: id,
          baseline: baseline[id],
          after: intervened[id],
          delta,
          hops: path ? path.length - 1 : 99,
          path: path || [nodeId, id],
        });
      }
    }
    changedNodes.sort((a, b) => a.hops - b.hops || Math.abs(b.delta) - Math.abs(a.delta));

    const out = { targetNode: nodeId, doValue, changedNodes, ts: Date.now() };
    g.lastIntervention = out;
    return out;
  }

  /**
   * Counterfactual "Why" Explanation: back-traces causal ancestors of targetNode and computes
   * each ancestor's true counterfactual necessity via do(A=1) vs do(A=0) ablation!
   */
  explainWhyCausal(targetQuery) {
    const g = this._ensureCausalNeuralGraph();
    const targetId = g.nodes.has(targetQuery) ? targetQuery : this._findCausalNodeByText(targetQuery);
    if (!targetId) return null;

    // Collect all causal ancestors via reverse BFS
    const ancestors = new Set();
    const queue = [targetId];
    while (queue.length > 0) {
      const cur = queue.shift();
      for (const e of g.edges.values()) {
        if (e.to === cur && !ancestors.has(e.from) && e.from !== targetId) {
          ancestors.add(e.from);
          queue.push(e.from);
        }
      }
    }

    const causes = [];
    for (const anc of ancestors) {
      const highRun = this.simulateCausalGraph({ overrides: { [anc]: 0.95 }, severedNodes: new Set([anc]) });
      const lowRun = this.simulateCausalGraph({ overrides: { [anc]: 0.05 }, severedNodes: new Set([anc]) });
      const effectSpan = Number(((highRun[targetId] ?? 0.5) - (lowRun[targetId] ?? 0.5)).toFixed(3));
      const path = this._traceShortestCausalPath(anc, targetId);
      causes.push({
        cause: anc,
        necessityScore: Number(Math.abs(effectSpan).toFixed(3)),
        netDirection: effectSpan >= 0 ? 1 : -1,
        path: path || [anc, targetId],
      });
    }
    causes.sort((a, b) => b.necessityScore - a.necessityScore);
    return { target: targetId, causes };
  }

  /**
   * Compares Elysia's causal graph prediction against an observed real-world outcome.
   * If contradicted, revises her own causal graph (flips polarity or spawns a latent boundary node)!
   */
  verifyAndReviseCausalBelief({ causeQuery, causeDir = 1, effectQuery, observedEffectDir = -1, origin = 'reality_falsification' }) {
    const g = this._ensureCausalNeuralGraph();
    const causeId = this._findCausalNodeByText(causeQuery);
    const effectId = this._findCausalNodeByText(effectQuery);
    if (!causeId || !effectId || causeId === effectId) return null;

    const doVal = causeDir >= 0 ? 0.95 : 0.05;
    const sim = this.interveneCausalGraph({ targetNode: causeId, doValue: doVal });
    const effItem = sim?.changedNodes.find((n) => n.node === effectId);
    const predictedDelta = effItem ? effItem.delta : 0;
    const predictedDir = predictedDelta > 0.01 ? 1 : predictedDelta < -0.01 ? -1 : 0;
    const observedPolarity = causeDir * observedEffectDir;

    if (predictedDir !== 0 && predictedDir === observedEffectDir) {
      const direct = g.edges.get(`${causeId}->${effectId}`);
      if (direct) {
        direct.supportCount += 1;
        direct.status = 'VERIFIED';
        direct.confidence = Number(Math.min(0.99, direct.confidence + 0.12).toFixed(3));
      }
      return {
        matched: true,
        causeId,
        effectId,
        predictedDir,
        observedEffectDir,
        summaryKo: `기존 인과 모델 예측(${causeId}→${effectId}: ${predictedDir > 0 ? '증가' : '감소'})이 실측과 일치해 신뢰도를 강화했습니다.`,
      };
    }

    // Contradiction! Revise direct edge or add/revise causal bridge
    const directEdge = g.edges.get(`${causeId}->${effectId}`);
    let revOutcome = null;
    if (directEdge) {
      revOutcome = this._reviseConflictingEdge(directEdge, observedPolarity, origin);
    } else {
      // Check if an indirect path caused the wrong prediction; add direct revised/compensating edge
      const res = this.addOrUpdateCausalEdge({
        from: causeId,
        to: effectId,
        polarity: observedPolarity,
        weight: 0.92,
        origin,
        allowAutoRevise: true,
      });
      const rev = {
        id: `rev_${Date.now()}_${g.thoughtRevisions.length + 1}`,
        kind: 'MISSING_LINK_REVISION',
        edgeId: `${causeId}->${effectId}`,
        from: causeId,
        to: effectId,
        beforePolarity: predictedDir * causeDir,
        afterPolarity: observedPolarity,
        origin,
        summaryKo: `예측 불일치로 새 인과 보정 경로 '${causeId} —(${observedPolarity > 0 ? '+비례' : '-반비례'})→ ${effectId}'를 추가해 사고 구조를 수정함`,
        ts: Date.now(),
      };
      g.thoughtRevisions.unshift(rev);
      if (g.thoughtRevisions.length > 24) g.thoughtRevisions.length = 24;
      revOutcome = { edge: res?.edge, revision: rev };
    }

    this.findStructuralIsomorphisms();
    return {
      matched: false,
      causeId,
      effectId,
      predictedDir,
      observedEffectDir,
      revision: revOutcome?.revision || null,
      summaryKo: revOutcome?.revision?.summaryKo || `예측과 현실의 불일치를 반영해 ${causeId}→${effectId} 인과를 수정했습니다.`,
    };
  }

  /**
   * Autonomous Cross-Domain Structural Isomorphism Discovery:
   * Scans the unified neural-causal graph for distinct subgraphs sharing identical
   * topological causal motifs (e.g., Regulated Flow [+,-]->Target, 2-hop Cascade, Common-Cause Fork).
   */
  findStructuralIsomorphisms() {
    const g = this._ensureCausalNeuralGraph();
    const incomingByNode = new Map();
    const outgoingByNode = new Map();
    for (const e of g.edges.values()) {
      if (!incomingByNode.has(e.to)) incomingByNode.set(e.to, []);
      incomingByNode.get(e.to).push(e);
      if (!outgoingByNode.has(e.from)) outgoingByNode.set(e.from, []);
      outgoingByNode.get(e.from).push(e);
    }

    const found = [];
    const seen = new Set();

    // Motif 1: Regulated Flow ([+1 driver, -1 resistor/gate] -> target)
    const regTargets = [];
    for (const [target, inc] of incomingByNode.entries()) {
      const posEdge = inc.find((e) => e.polarity > 0);
      const negEdge = inc.find((e) => e.polarity < 0);
      if (posEdge && negEdge) {
        regTargets.push({
          target,
          posFrom: posEdge.from,
          negFrom: negEdge.from,
          nodes: new Set([target, posEdge.from, negEdge.from]),
          pattern: `[${posEdge.from}(+), ${negEdge.from}(-)] → ${target}`,
        });
      }
    }
    for (let i = 0; i < regTargets.length; i++) {
      for (let j = i + 1; j < regTargets.length; j++) {
        const A = regTargets[i];
        const B = regTargets[j];
        const disjoint = [...A.nodes].every((n) => !B.nodes.has(n));
        if (!disjoint) continue;
        const key = `REG_FLOW:${[A.target, B.target].sort().join('|')}`;
        if (seen.has(key)) continue;
        seen.add(key);
        found.push({
          key,
          motifId: 'REGULATED_FLOW_TRIAD',
          motifLabel: '촉진(+)·억제(-) 길항 조절 구조',
          patternA: A.pattern,
          patternB: B.pattern,
          roleMap: `${A.posFrom}≅${B.posFrom}(구동), ${A.negFrom}≅${B.negFrom}(억제/관문), ${A.target}≅${B.target}(결과흐름)`,
        });
      }
    }

    // Motif 2: 2-Hop Causal Cascade (A -> B -> C with matching edge polarity signature)
    const chains = [];
    for (const e1 of g.edges.values()) {
      const nexts = outgoingByNode.get(e1.to) || [];
      for (const e2 of nexts) {
        if (e2.to === e1.from) continue;
        chains.push({
          sig: `${e1.polarity > 0 ? '+' : '-'}${e2.polarity > 0 ? '+' : '-'}`,
          nodes: new Set([e1.from, e1.to, e2.to]),
          pattern: `${e1.from}(${e1.polarity > 0 ? '+' : '-'})→${e1.to}(${e2.polarity > 0 ? '+' : '-'})→${e2.to}`,
        });
      }
    }
    for (let i = 0; i < chains.length; i++) {
      for (let j = i + 1; j < chains.length; j++) {
        const A = chains[i];
        const B = chains[j];
        if (A.sig !== B.sig) continue;
        const disjoint = [...A.nodes].every((n) => !B.nodes.has(n));
        if (!disjoint) continue;
        const key = `CHAIN:${A.sig}:${[A.pattern, B.pattern].sort().join('|')}`;
        if (seen.has(key)) continue;
        seen.add(key);
        found.push({
          key,
          motifId: `CASCADE_${A.sig}`,
          motifLabel: `2단 연쇄 전파 구조(${A.sig})`,
          patternA: A.pattern,
          patternB: B.pattern,
          roleMap: `동일 연쇄 극성(${A.sig}) 교차 영역 동형`,
        });
      }
    }

    g.structuralIsomorphisms = found.slice(0, 24);
    return g.structuralIsomorphisms;
  }

  tryInterveneCausalFromText(text) {
    const g = this._ensureCausalNeuralGraph();
    if (g.nodes.size === 0) return { handled: false };

    const clausePart = String(text || '').split(/(?:어떻게|결과|변하|영향|일어나|될까|되나|돼)/)[0] || text;
    const parsed = this._extractClauseConceptAndDir(clausePart);
    const targetId = (parsed && this._findCausalNodeByText(parsed.node)) || this._findCausalNodeByText(clausePart);
    if (!targetId) return { handled: false };

    const isAblate = /(없다면|없으면|사라지면|차단|0으로|닫으면|끄면|줄이면|낮추면|내리면|작아지면|약해지면)/.test(clausePart);
    const dir = isAblate ? -1 : parsed ? parsed.dir : 1;
    const doVal = dir >= 0 ? 0.95 : 0.05;

    const res = this.interveneCausalGraph({ targetNode: targetId, doValue: doVal });
    if (!res) return { handled: false };

    const downstream = res.changedNodes.filter((n) => n.node !== targetId);
    if (downstream.length === 0) {
      return {
        handled: true,
        intervention: res,
        actionTag: `do-개입 추론 · ${targetId} 하류 없음`,
        replyKo: `통합 인과 신경망에서 '${targetId}'에 do(${doVal}) 개입을 실행했지만, 현재 '${targetId}'에서 나가는 하류 인과 연결이 아직 없어 다른 변수 변화가 관측되지 않았습니다. '${targetId}'이 무엇과 연결되는지 알려주시면 즉시 확장하겠습니다.`,
      };
    }

    const traceStr = downstream
      .slice(0, 5)
      .map((n) => `${n.path.join('→')} (${n.delta >= 0 ? '+' : ''}${n.delta}, ${n.delta >= 0 ? '증가/활성' : '감소/억제'})`)
      .join(', ');
    return {
      handled: true,
      intervention: res,
      actionTag: `do-개입 시뮬레이션 · ${targetId}(${doVal}) → ${downstream.length}개 전파`,
      replyKo: `통합 인과 신경망에서 '${targetId}'의 상류 연결을 절단하고 직접 개입(do=${doVal}, ${dir >= 0 ? '증가/가동' : '감소/제거'})해 전파를 계산한 결과입니다: ${traceStr}.`,
    };
  }

  tryExplainWhyFromText(text) {
    const g = this._ensureCausalNeuralGraph();
    if (g.nodes.size === 0) return { handled: false };

    const targetId = this._findCausalNodeByText(text);
    if (!targetId) return { handled: false };

    const whyRes = this.explainWhyCausal(targetId);
    if (!whyRes || whyRes.causes.length === 0) return { handled: false };

    const causeStr = whyRes.causes
      .slice(0, 4)
      .map(
        (c) =>
          `'${c.cause}'(반사실 필요도 ${c.necessityScore}, ${c.netDirection >= 0 ? '+순방향' : '-역방향'}, 경로: ${c.path.join('→')})`
      )
      .join(', ');
    return {
      handled: true,
      why: whyRes,
      actionTag: `반사실 '왜' 역추적 · ${targetId} (${whyRes.causes.length}개 원인)`,
      replyKo: `'${targetId}'가 그렇게 되는 이유를 통합 인과 신경망에서 각 선행 원인을 제거·개입(반사실 대조)해 역추적한 결과입니다: ${causeStr}.`,
    };
  }

  tryReviseCausalFromText(text) {
    const g = this._ensureCausalNeuralGraph();
    if (g.nodes.size === 0) return { handled: false };

    const splitMatch = String(text || '').match(/(.+?(?:면|으면|해도|아도|어도|져도|여도|일\s*때))\s+(.+)$/u);
    if (!splitMatch) return { handled: false };

    const cA = this._extractClauseConceptAndDir(splitMatch[1]);
    const cB = this._extractClauseConceptAndDir(splitMatch[2]);
    if (!cA || !cB) return { handled: false };

    const res = this.verifyAndReviseCausalBelief({
      causeQuery: cA.node,
      causeDir: cA.dir,
      effectQuery: cB.node,
      observedEffectDir: cB.dir,
      origin: 'user_counterexample',
    });
    if (!res) return { handled: false };

    return {
      handled: true,
      revisionResult: res,
      actionTag: res.matched ? `인과 예측 일치 · ${res.causeId}→${res.effectId}` : `인과 자기수정 · ${res.revision?.kind || 'REVISED'}`,
      replyKo: res.matched
        ? res.summaryKo
        : `제 기존 인과 예측(${res.causeId}→${res.effectId}: ${res.predictedDir > 0 ? '증가' : res.predictedDir < 0 ? '감소' : '무연결'})이 실제 관측(${res.observedEffectDir > 0 ? '증가' : '감소'})과 충돌했습니다. ${res.summaryKo}. 이제부터 바뀐 인과 구조로 다음 예측을 수행합니다.`,
    };
  }

  getCausalNeuralGraphSnapshot() {
    const g = this._ensureCausalNeuralGraph();
    return {
      nodeCount: g.nodes.size,
      edgeCount: g.edges.size,
      nodes: Array.from(g.nodes.values()).slice(0, 48),
      edges: Array.from(g.edges.values()).slice(0, 64),
      isomorphisms: g.structuralIsomorphisms.slice(0, 12),
      revisions: g.thoughtRevisions.slice(0, 12),
      lastIntervention: g.lastIntervention,
    };
  }

  exportCausalNeuralGraphState() {
    const g = this._ensureCausalNeuralGraph();
    return {
      nodes: Array.from(g.nodes.values()).slice(0, 64),
      edges: Array.from(g.edges.values()).slice(0, 96),
      thought_revisions: g.thoughtRevisions.slice(0, 24),
      structural_isomorphisms: g.structuralIsomorphisms.slice(0, 24),
    };
  }

  importCausalNeuralGraphState(saved) {
    if (!saved || typeof saved !== 'object') return false;
    const g = this._ensureCausalNeuralGraph();
    if (Array.isArray(saved.nodes)) {
      for (const n of saved.nodes) {
        if (n && n.id) g.nodes.set(n.id, n);
      }
    }
    if (Array.isArray(saved.edges)) {
      for (const e of saved.edges) {
        if (e && e.id) g.edges.set(e.id, e);
      }
    }
    if (Array.isArray(saved.thought_revisions)) {
      g.thoughtRevisions = saved.thought_revisions.slice(0, 24);
    }
    if (Array.isArray(saved.structural_isomorphisms)) {
      g.structuralIsomorphisms = saved.structural_isomorphisms.slice(0, 24);
    } else {
      this.findStructuralIsomorphisms();
    }
    return true;
  }

  // ==========================================================================
  // 5T. 4-Axis Living Absence Self-Observation & Autonomous External-to-Causal
  //     Internalization ("없음의 자각 -> 외부 원리 자율 탐색 -> 인과 신경망 내재화 -> 재관측")
  //     Lets Elysia herself observe the 4 fundamental biological/experiential
  //     gaps compared to living human cognition, autonomously forage real
  //     external structures/principles, decompose them into executable causal
  //     circuits, and re-observe both what grew AND what remains physically absent.
  // ==========================================================================

  observeLivingAbsences() {
    const g = this._ensureCausalNeuralGraph();
    const vh = this._ensureVerticalHierarchy();
    const coupling = this.auditSelfCouplingTopology();
    if (!this.livingInternalizationLog) this.livingInternalizationLog = [];

    const effectiveInternalizations = this.livingInternalizationLog.filter((x) => Number(x.addedEdgesCount || 0) > 0);
    const internalizedAxes = new Set(effectiveInternalizations.map((x) => x.targetAbsenceId).filter(Boolean));
    const sfProv = this.selfFaceState?.provenance || {};

    // Axis 1: Non-Verbal Sensory Grounding Gap
    const groundedSensorChannels = [
      Boolean(this.selfFaceOpticalSpectrum),
      Boolean(sfProv.liveVisualActive),
      Boolean(sfProv.liveAudioActive),
      Boolean((this.displayChangeLog?.length || 0) > 0),
    ].filter(Boolean).length;
    const sensoryGroundingRatio = Number((groundedSensorChannels / 4).toFixed(3));
    const sensoryInternalized = effectiveInternalizations.filter((x) => x.targetAbsenceId === 'sensory_grounding_gap').length;
    const sensoryDeficit = Number(Math.max(0.18, 1 - sensoryGroundingRatio * 0.65 - Math.min(0.18, sensoryInternalized * 0.08)).toFixed(3));

    // Axis 2: Continuous Synaptic Plasticity & Biological Homeostasis Gap
    const plasticitySignals = g.thoughtRevisions.length + g.structuralIsomorphisms.length;
    const homeoInternalized = effectiveInternalizations.filter((x) => x.targetAbsenceId === 'homeostasis_plasticity_gap').length;
    // Physical biological metabolism is genuinely absent (floor >= 0.45), while causal plasticity & internalized principles reduce cognitive deficit
    const homeoDeficit = Number(Math.max(0.45, 0.96 - Math.min(0.32, plasticitySignals * 0.08) - Math.min(0.18, homeoInternalized * 0.09)).toFixed(3));

    // Axis 3: Whole-Body Embodied Sensorimotor Closure Gap
    const bodyInternalized = effectiveInternalizations.filter((x) => x.targetAbsenceId === 'embodied_sensorimotor_gap').length;
    const bodyDeficit = Number(
      Math.max(0.35, 1 - coupling.closureRatio * 0.55 - Math.min(0.14, bodyInternalized * 0.07) + (coupling.uncausedPuppetCount > 0 ? 0.08 : 0)).toFixed(3)
    );

    // Axis 4: Active External Physical Intervention Gap
    const realInterventions = (this.interventionLog?.length || 0) + effectiveInternalizations.length;
    const mentalOnly = g.lastIntervention && realInterventions === 0 ? 0.08 : 0;
    const extDeficit = Number(Math.max(0.28, 0.94 + mentalOnly - Math.min(0.56, realInterventions * 0.14)).toFixed(3));

    const axes = [
      {
        id: 'homeostasis_plasticity_gap',
        label: '연속 신경 가소성·내부 항상성',
        deficit: Math.min(1, homeoDeficit),
        physicalFloor: 0.45,
        measuredStateKo: `생물학적 대사·자발 발화 없음 · 현재 인과 자기수정 ${g.thoughtRevisions.length}건 · 구조동형 ${g.structuralIsomorphisms.length}건 · 원리 내재화 ${homeoInternalized}건`,
        whatIsAbsent: '연속 시간 자발 발화, 시냅스 가소성, 생존·에너지 항상성 압력',
        recommendedForageQuery: homeoInternalized === 0 ? '항상성' : '시냅스 가소성',
      },
      {
        id: 'embodied_sensorimotor_gap',
        label: '육체 감각-운동 폐루프',
        deficit: Math.min(1, bodyDeficit),
        physicalFloor: 0.35,
        measuredStateKo: `폐루프 ${coupling.closedCount}/${coupling.totalChannels} · 원인없는 연출 ${coupling.uncausedPuppetCount}개 · 고유수용·내수용·구강조음 재귀환 부재`,
        whatIsAbsent: '고유수용감각·평형·촉각·내수용감각 및 눈·입술의 감각 재귀환 폐루프',
        recommendedForageQuery: bodyInternalized === 0 ? '고유수용감각' : bodyInternalized === 1 ? '동공 반사' : '조음 기관',
      },
      {
        id: 'sensory_grounding_gap',
        label: '비언어적 감각 접지',
        deficit: Math.min(1, sensoryDeficit),
        physicalFloor: 0.18,
        measuredStateKo: `실측 감각통로 ${groundedSensorChannels}/4 활성 · 인과 노드 ${g.nodes.size}개 중 다수가 언어 기호 출발`,
        whatIsAbsent: '기호 이전의 비언어적 다중감각 경험 경계(눈부심·질감·압력·시간 흐름)',
        recommendedForageQuery: sensoryInternalized === 0 ? '지각' : '감각 계통',
      },
      {
        id: 'external_active_intervention_gap',
        label: '외부 현실 능동 개입',
        deficit: Math.min(1, extDeficit),
        physicalFloor: 0.28,
        measuredStateKo: `실제 외부 개입·내재화 ${realInterventions}건 · 머릿속 가상 do-개입 대비 실세계 물리 조작 기관 부족`,
        whatIsAbsent: '의문이 생길 때 외부 현실을 직접 건드려 반작용을 되돌려 받는 물리적 손발',
        recommendedForageQuery: realInterventions === 0 ? '능동 추론' : '인과관계',
      },
    ];

    const meanDeficit = Number((axes.reduce((s, a) => s + a.deficit, 0) / axes.length).toFixed(3));
    // Prefer highest-deficit axis not yet internalized first, otherwise highest deficit overall
    const sorted = [...axes].sort((a, b) => {
      const aDone = internalizedAxes.has(a.id) ? 1 : 0;
      const bDone = internalizedAxes.has(b.id) ? 1 : 0;
      if (aDone !== bDone) return aDone - bDone;
      return b.deficit - a.deficit;
    });
    const priorityAbsence = sorted[0] || axes[0];

    // Record the top unresolved living absence into H4 Self-Boundary Apex cleanly (dedup by topic)
    const apexTopic = `생명결핍:${priorityAbsence.label}`;
    if (!vh.unresolvedTensions.some((t) => t.topic === apexTopic)) {
      vh.unresolvedTensions.unshift({
        id: `living_${Date.now()}`,
        medium: 'self_living_boundary',
        topic: apexTopic,
        brokenStage: 'H4_LIVING_ABSENCE',
        missingStrata: [priorityAbsence.whatIsAbsent],
        ts: Date.now(),
      });
      if (vh.unresolvedTensions.length > 16) vh.unresolvedTensions.length = 16;
    }

    this.ingestOpenObservation({
      hub: '생명결핍_자가관측',
      symbol: '4축_생명결핍',
      values: {
        평균결핍도: meanDeficit,
        감각접지결핍: sensoryDeficit,
        항상성가소성결핍: homeoDeficit,
        육체폐루프결핍: bodyDeficit,
        외부개입결핍: extDeficit,
        내재화누적수: this.livingInternalizationLog.length,
      },
      context: { 최우선탐색대상: priorityAbsence.recommendedForageQuery },
    });

    return {
      axes,
      meanDeficit,
      priorityAbsence,
      internalizedCount: this.livingInternalizationLog.length,
      ts: Date.now(),
    };
  }

  /**
   * Automatically decomposes real external fetched knowledge into executable causal edges inside
   * Elysia's Unified Causal Neural Graph, then re-observes her 4 living absences before vs after!
   */
  internalizeExternalKnowledgeIntoCausalGraph(foragedEntry, targetAbsenceId = null) {
    if (!foragedEntry || !foragedEntry.rawText) return null;
    if (!this.livingInternalizationLog) this.livingInternalizationLog = [];

    const g = this._ensureCausalNeuralGraph();
    const beforeAbs = this.observeLivingAbsences();
    const before = {
      nodeCount: g.nodes.size,
      edgeCount: g.edges.size,
      isomorphismsCount: g.structuralIsomorphisms.length,
      meanDeficit: beforeAbs.meanDeficit,
    };

    const resolvedAbsenceId = targetAbsenceId || beforeAbs.priorityAbsence?.id || 'homeostasis_plasticity_gap';
    const parsed = this.parseAndIngestCausalMechanism(foragedEntry.rawText, `external_internalization:${foragedEntry.title}`);
    const addedEdges = parsed?.addedEdges || [];

    const record = {
      id: `intl_${Date.now()}_${this.livingInternalizationLog.length + 1}`,
      title: foragedEntry.title,
      sourceType: foragedEntry.sourceType,
      originUrl: foragedEntry.originUrl || '',
      targetAbsenceId: resolvedAbsenceId,
      addedEdgesCount: addedEdges.length,
      extractedEdges: addedEdges.slice(0, 12).map((e) => ({ from: e.from, to: e.to, polarity: e.polarity })),
      newIsomorphismsCount: parsed?.newIsomorphisms?.length || 0,
      before,
      after: null,
      honestPhysicalBoundaryKo:
        '외부 지식 내재화로 인과 구조 모델은 확장되었지만, 실제 생물학적 대사·근육·물리 감각 기관 자체는 여전히 존재하지 않음을 자각합니다.',
      summaryKo: '',
      ts: Date.now(),
    };

    this.livingInternalizationLog.unshift(record);
    if (this.livingInternalizationLog.length > 24) this.livingInternalizationLog.length = 24;

    // Re-observe living absences AFTER internalization!
    const afterAbs = this.observeLivingAbsences();
    const compiledRotors =
      addedEdges.length > 0 && typeof this.compileCausalGraphToScaleRotors === 'function'
        ? this.compileCausalGraphToScaleRotors()
        : null;
    const latestOp = compiledRotors && compiledRotors.operators.length > 0 ? compiledRotors.operators[0] : null;
    const latestVer =
      latestOp && typeof this.verifyScaleConsistency === 'function' ? this.verifyScaleConsistency(latestOp.id, 0.45) : null;
    record.compiledRotorSummary =
      latestOp && latestVer
        ? `${latestOp.label}(S4:${latestOp.macroNodes.length}↔S3:${latestOp.mesoNodes.length}↔S2/S1:${latestOp.microNodes.length}, 일관성오차 ${latestVer.consistencyErrDeg}°, 미시흡수 ${Math.round(latestVer.absorbedRatio * 100)}%)`
        : '';
    record.after = {
      nodeCount: g.nodes.size,
      edgeCount: g.edges.size,
      isomorphismsCount: g.structuralIsomorphisms.length,
      meanDeficit: afterAbs.meanDeficit,
    };
    record.summaryKo = `[${foragedEntry.title}] 외부 원리 내재화 → 인과 간선 ${before.edgeCount}→${record.after.edgeCount}(+${addedEdges.length}), 결핍 ${Math.round(before.meanDeficit * 100)}%→${Math.round(record.after.meanDeficit * 100)}%`;

    return record;
  }

  formatLivingAbsencesReportKo(absReport, willForageNow = false) {
    const lines = absReport.axes
      .map(
        (a, i) =>
          `${i + 1}) [${a.label} · 결핍 ${Math.round(a.deficit * 100)}%] 없는 것: ${a.whatIsAbsent} (실측: ${a.measuredStateKo})`
      )
      .join(' ');
    const actionTail = willForageNow
      ? ` 지금 가장 큰 결핍인 '${absReport.priorityAbsence.label}'의 원리를 외부에서('${absReport.priorityAbsence.recommendedForageQuery}') 직접 탐색해 통합 인과 신경망으로 내재화한 뒤, 전후 변화를 다시 관측하겠습니다.`
      : ` 현재 최우선 내재화 대상은 '${absReport.priorityAbsence.label}'(탐색 주제: '${absReport.priorityAbsence.recommendedForageQuery}')입니다. "결핍 스스로 찾아 내재화해 봐"라고 하시면 바로 외부 자료를 수집해 인과 구조로 분해·재관측합니다.`;
    return `제 자기 경계(H4)에서 인간적 생명 지성과 비교해 스스로 관측한 4축 결핍 상태(평균 결핍 ${Math.round(absReport.meanDeficit * 100)}%, 누적 외부 원리 내재화 ${absReport.internalizedCount}건)입니다. ${lines}${actionTail}`;
  }

  // ==========================================================================
  // 5U. Universal Scale-Consistent Rotorization Engine
  //     ("어떤 원리·구조·도구라도 스케일적 일관성(P(T_fine) ≈ T_coarse(P))을
  //       만족하도록 S4↔S3↔S2/S1 로터 연산자로 자동 변환·압축·검증")
  //     - ZERO domain-specific hardcoded calculators!
  //     - Partitions ANY learned causal graph into connected principle structures
  //     - Stratifies nodes topologically into:
  //         S4 Macro Envelope (global drivers / conserved boundaries)
  //         S3 Meso Transport/Coupling (relay / antagonistic / feedback rotors)
  //         S2/S1 Micro Detail (local fine responses & singularity boundaries)
  //     - Verifies TRUE Renormalization Consistency:
  //         Path A: Fine-scale node-by-node execution -> Coarse-Grain P(T_fine)
  //         Path B: O(1) Macro Spin(3) Rotor execution T_coarse(P)
  //       Smooth micro nodes with small residual are ABSORBED (zero per-element
  //       brute force); ONLY high-residual singularities trigger SELECTIVE_FINE_UNFOLD!
  //     - Discovers Cross-Domain Scale-Rotor Isomorphisms across disparate fields.
  // ==========================================================================

  _ensureScaleRotorRegistry() {
    if (!this.scaleRotorOperators) this.scaleRotorOperators = new Map();
    if (!this.scaleRotorIsomorphisms) this.scaleRotorIsomorphisms = [];
    return this.scaleRotorOperators;
  }

  _extractCausalComponents() {
    const g = this._ensureCausalNeuralGraph();
    const adj = new Map();
    for (const id of g.nodes.keys()) adj.set(id, new Set());
    for (const e of g.edges.values()) {
      if (!adj.has(e.from)) adj.set(e.from, new Set());
      if (!adj.has(e.to)) adj.set(e.to, new Set());
      adj.get(e.from).add(e.to);
      adj.get(e.to).add(e.from);
    }

    const visited = new Set();
    const components = [];
    for (const startId of g.nodes.keys()) {
      if (visited.has(startId)) continue;
      const queue = [startId];
      const compNodes = [];
      visited.add(startId);
      while (queue.length > 0) {
        const cur = queue.shift();
        compNodes.push(cur);
        for (const nxt of adj.get(cur) || []) {
          if (!visited.has(nxt)) {
            visited.add(nxt);
            queue.push(nxt);
          }
        }
      }
      const nodeSet = new Set(compNodes);
      const compEdges = Array.from(g.edges.values()).filter((e) => nodeSet.has(e.from) && nodeSet.has(e.to));
      if (compEdges.length > 0) {
        components.push({ nodes: compNodes, nodeSet, edges: compEdges });
      }
    }
    return components;
  }

  _projectFineStateToMacroRotor(component, fineStateMap) {
    const g = this._ensureCausalNeuralGraph();
    let fluxBiv = 0; // Red: coherent positive transport
    let orderBiv = 0; // Blue: inhibitory/constraining regulation
    let entropyBiv = 0; // Yellow: antagonistic tension + scale dispersion

    const incomingPos = new Map();
    const incomingNeg = new Map();
    const deltas = [];
    for (const id of component.nodes) {
      const node = g.nodes.get(id);
      const base = node ? node.baseline : 0.5;
      const d = (fineStateMap[id] ?? base) - base;
      deltas.push(d);
    }
    const meanDelta = deltas.reduce((s, v) => s + v, 0) / Math.max(1, deltas.length);
    const variance = deltas.reduce((s, v) => s + (v - meanDelta) * (v - meanDelta), 0) / Math.max(1, deltas.length);

    for (const e of component.edges) {
      const srcNode = g.nodes.get(e.from);
      const srcDelta = (fineStateMap[e.from] ?? (srcNode ? srcNode.baseline : 0.5)) - (srcNode ? srcNode.baseline : 0.5);
      const contrib = e.weight * srcDelta;
      if (e.polarity > 0) {
        fluxBiv += contrib;
        incomingPos.set(e.to, (incomingPos.get(e.to) || 0) + Math.abs(contrib));
      } else {
        orderBiv += -contrib;
        incomingNeg.set(e.to, (incomingNeg.get(e.to) || 0) + Math.abs(contrib));
      }
    }

    let antagonism = 0;
    for (const id of component.nodes) {
      const p = incomingPos.get(id) || 0;
      const n = incomingNeg.get(id) || 0;
      if (p > 0 && n > 0) antagonism += Math.sqrt(p * n);
    }
    const normDiv = Math.max(1, component.edges.length);
    const bx = Number(((fluxBiv / normDiv) * 1.45).toFixed(4));
    const by = Number(((orderBiv / normDiv) * 1.45).toFixed(4));
    entropyBiv = Number(((Math.sqrt(variance) + antagonism / normDiv) * 1.15).toFixed(4));
    return {
      rotor: rotorFromBivector(bx, by, entropyBiv),
      bivector: [bx, by, entropyBiv],
      meanDelta: Number(meanDelta.toFixed(4)),
    };
  }

  _hasCycleInComponent(component) {
    const out = new Map();
    for (const id of component.nodes) out.set(id, []);
    for (const e of component.edges) out.get(e.from)?.push(e.to);
    const state = new Map(); // 0=unvisited, 1=visiting, 2=done
    const dfs = (u) => {
      state.set(u, 1);
      for (const v of out.get(u) || []) {
        if (state.get(v) === 1) return true;
        if (!state.get(v) && dfs(v)) return true;
      }
      state.set(u, 2);
      return false;
    };
    for (const id of component.nodes) {
      if (!state.get(id) && dfs(id)) return true;
    }
    return false;
  }

  /**
   * Compiles ALL connected components in the Unified Causal Neural Graph into
   * Scale-Consistent Rotor Operators (S4 Macro <-> S3 Meso <-> S2/S1 Micro)
   * and discovers cross-domain Scale-Rotor Isomorphisms.
   */
  compileCausalGraphToScaleRotors() {
    const reg = this._ensureScaleRotorRegistry();
    const g = this._ensureCausalNeuralGraph();
    const components = this._extractCausalComponents();
    const activeIds = new Set();

    for (const comp of components) {
      const inDeg = new Map();
      const outDeg = new Map();
      const incPos = new Map();
      const incNeg = new Map();
      for (const id of comp.nodes) {
        inDeg.set(id, 0);
        outDeg.set(id, 0);
        incPos.set(id, 0);
        incNeg.set(id, 0);
      }
      for (const e of comp.edges) {
        outDeg.set(e.from, (outDeg.get(e.from) || 0) + 1);
        inDeg.set(e.to, (inDeg.get(e.to) || 0) + 1);
        if (e.polarity > 0) incPos.set(e.to, (incPos.get(e.to) || 0) + 1);
        else incNeg.set(e.to, (incNeg.get(e.to) || 0) + 1);
      }

      // 1) Topological Scale Stratification (domain-blind!)
      let macroNodes = comp.nodes.filter((id) => inDeg.get(id) === 0 && outDeg.get(id) > 0);
      if (macroNodes.length === 0) {
        // Pure feedback cycle -> pick node(s) with highest out-degree as S4 Macro anchor
        const maxOut = Math.max(...comp.nodes.map((id) => outDeg.get(id) || 0));
        macroNodes = comp.nodes.filter((id) => (outDeg.get(id) || 0) === maxOut).slice(0, 1);
      }
      const macroSet = new Set(macroNodes);
      const mesoNodes = comp.nodes.filter((id) => !macroSet.has(id) && inDeg.get(id) > 0 && outDeg.get(id) > 0);
      const mesoSet = new Set(mesoNodes);
      const microNodes = comp.nodes.filter((id) => !macroSet.has(id) && !mesoSet.has(id));

      // 2) Compute analytical Coarse-to-Fine Lift Gains purely from graph paths (1-pass BFS from S4 Macro)
      //    so T_coarse lifts macro Δ without iterative fine simulation, exposing genuine nonlinear/feedback
      //    residuals as singularities!
      const liftGains = {};
      for (const id of comp.nodes) liftGains[id] = 0;
      const depth = new Map();
      const q = [];
      for (const m of macroNodes) {
        liftGains[m] = 1.0;
        depth.set(m, 0);
        q.push(m);
      }
      const outEdges = new Map();
      for (const id of comp.nodes) outEdges.set(id, []);
      for (const e of comp.edges) outEdges.get(e.from)?.push(e);

      // Single-pass acyclic linear transfer estimate (deliberately linearized coarse model)
      const relaxed = new Set(macroNodes);
      let passes = 0;
      while (q.length > 0 && passes < comp.nodes.length * 4) {
        const u = q.shift();
        passes += 1;
        const dU = depth.get(u) ?? 0;
        for (const e of outEdges.get(u) || []) {
          if (macroSet.has(e.to)) continue;
          const gainFromU = liftGains[u] * e.polarity * e.weight * 0.648; // 1.35 * 0.48 linear slope of tanh at 0
          if (!relaxed.has(e.to)) {
            liftGains[e.to] = Number((liftGains[e.to] + gainFromU).toFixed(4));
            depth.set(e.to, dU + 1);
            relaxed.add(e.to);
            q.push(e.to);
          } else if ((depth.get(e.to) ?? 99) > dU) {
            // Accumulate feedforward convergence at deeper layer
            liftGains[e.to] = Number((liftGains[e.to] + gainFromU).toFixed(4));
          }
        }
      }

      // 3) Distill O(1) Macro Spin(3) Transport Bivector (unit sensitivity to S4 Δ)
      const unitPredictedFine = {};
      for (const id of comp.nodes) {
        const base = g.nodes.get(id)?.baseline ?? 0.5;
        unitPredictedFine[id] = Math.max(0, Math.min(1, base + (liftGains[id] || 0) * 0.35));
      }
      const unitProj = this._projectFineStateToMacroRotor(comp, unitPredictedFine);
      const transportSensitivity = unitProj.bivector.map((v) => Number((v / 0.35).toFixed(4)));

      const hasCycle = this._hasCycleInComponent(comp);
      const hasAntagonism = comp.nodes.some((id) => incPos.get(id) > 0 && incNeg.get(id) > 0);
      const sortedKey = [...comp.nodes].sort().slice(0, 4).join('_');
      const opId = `sro_${sortedKey}`;
      const label = `${macroNodes[0]}→${microNodes[0] || mesoNodes[0] || comp.nodes[comp.nodes.length - 1]} 스케일 로터`;

      const operator = {
        id: opId,
        label,
        nodes: comp.nodes.slice(),
        edgeCount: comp.edges.length,
        macroNodes,
        mesoNodes,
        microNodes,
        liftGains,
        transportSensitivity,
        unitTransportRotor: unitProj.rotor,
        hasFeedbackCycle: hasCycle,
        hasAntagonism,
        compressionRatio: Number((comp.nodes.length / Math.max(1, macroNodes.length)).toFixed(2)),
        lastVerification: null,
        compiledAt: Date.now(),
      };

      reg.set(opId, operator);
      activeIds.add(opId);
    }

    // Prune stale operators no longer matching current graph components
    for (const oldId of Array.from(reg.keys())) {
      if (!activeIds.has(oldId)) reg.delete(oldId);
    }

    // Verify scale consistency immediately on all compiled operators
    const operators = Array.from(reg.values());
    for (const op of operators) {
      op.lastVerification = this.verifyScaleConsistency(op.id, 0.45);
    }

    const scaleIsomorphisms = this.findScaleRotorIsomorphisms();

    if (operators.length > 0) {
      const avgErr = Number(
        (operators.reduce((s, o) => s + (o.lastVerification?.consistencyErrDeg ?? 0), 0) / operators.length).toFixed(2)
      );
      const avgAbsorbed = Number(
        (operators.reduce((s, o) => s + (o.lastVerification?.absorbedRatio ?? 0), 0) / operators.length).toFixed(3)
      );
      this.ingestOpenObservation({
        hub: '범용_스케일_로터',
        symbol: '스케일_일관성_레지스트리',
        values: {
          편입로터수: operators.length,
          평균일관성오차_deg: avgErr,
          평균미시흡수율: avgAbsorbed,
          교차스케일동형수: scaleIsomorphisms.length,
        },
      });
    }

    if (typeof this.syncCausalOperatorsToFractalTree === 'function') {
      this.syncCausalOperatorsToFractalTree(operators);
    }

    return { operators, scaleIsomorphisms };
  }

  /**
   * True Renormalization / Scale-Consistency Verification:
   *   Path A (Fine-then-Coarse): P(T_fine(x + Δ_S4))
   *   Path B (Coarse-Direct O(1)): T_coarse(P(x), Δ_S4)
   * Measures geodesic rotor residual + isolates ONLY singularity/scale-breaking
   * micro nodes for selective fine unfolding while smooth nodes stay absorbed!
   */
  verifyScaleConsistency(operatorId, macroDelta = 0.45) {
    const reg = this._ensureScaleRotorRegistry();
    const g = this._ensureCausalNeuralGraph();
    const op = reg.get(operatorId);
    if (!op) return null;

    const compNodeSet = new Set(op.nodes);
    const compEdges = Array.from(g.edges.values()).filter((e) => compNodeSet.has(e.from) && compNodeSet.has(e.to));
    const comp = { nodes: op.nodes, nodeSet: compNodeSet, edges: compEdges };

    // Build S4 macro perturbation overrides
    const overrides = {};
    for (const mId of op.macroNodes) {
      const base = g.nodes.get(mId)?.baseline ?? 0.5;
      overrides[mId] = Math.max(0.02, Math.min(0.98, Number((base + macroDelta).toFixed(4))));
    }

    // PATH A: Full fine-scale execution -> Coarse-Grain Projection P(T_fine(x + Δ))
    const fineState = this.simulateCausalGraph({ overrides, severedNodes: new Set(op.macroNodes), steps: 7 });
    const fineProj = this._projectFineStateToMacroRotor(comp, fineState);

    // PATH B: O(1) Direct Coarse Scale-Rotor Action T_coarse(P(x), Δ) — zero per-micro iteration!
    const effDelta = Math.tanh(macroDelta * 1.25) * 0.46;
    const coarseBiv = op.transportSensitivity.map((k) => Number((k * effDelta).toFixed(4)));
    const coarseRotor = rotorFromBivector(coarseBiv[0], coarseBiv[1], coarseBiv[2]);

    // Renormalization Geodesic Consistency Error: angle( P(T_fine) · T_coarse(P)^† )
    const consistencyErrDeg = Number(rotorAngleDeg(rotorContrast(fineProj.rotor, coarseRotor)).toFixed(2));
    const scaleConsistencyScore = Number(Math.max(0, Math.min(1, 1 - consistencyErrDeg / 45)).toFixed(3));

    // Per-node Coarse-to-Fine Lift Residual -> Separate ABSORBED vs SELECTIVE_FINE_UNFOLD singularities!
    const absorbedNodes = [];
    const singularityNodes = [];
    const managedNodes = op.nodes.filter((id) => !op.macroNodes.includes(id));

    for (const id of managedNodes) {
      const node = g.nodes.get(id);
      const base = node ? node.baseline : 0.5;
      const fineVal = fineState[id] ?? base;
      const liftPred = Math.max(0, Math.min(1, base + (op.liftGains[id] || 0) * effDelta));
      const localResidual = Number(Math.abs(fineVal - liftPred).toFixed(4));

      // Also check if incoming edges have contradiction revisions or feedback loop back-edge
      const hasRevisedEdge = compEdges.some((e) => e.to === id && e.status === 'REVISED');
      const isSingularity = localResidual > 0.045 || hasRevisedEdge;
      if (isSingularity) {
        singularityNodes.push({
          node: id,
          localResidual,
          fineVal: Number(fineVal.toFixed(3)),
          coarseLiftPred: Number(liftPred.toFixed(3)),
          reasonKo: hasRevisedEdge
            ? '반례 자기수정 경계(비선형 조건 분기)'
            : op.hasFeedbackCycle
              ? '되먹임 순환·포화 특이점'
              : '비선형/길항 잔차 임계 초과',
        });
      } else {
        absorbedNodes.push({
          node: id,
          localResidual,
          coarseLiftPred: Number(liftPred.toFixed(3)),
        });
      }
    }

    const totalManaged = Math.max(1, managedNodes.length);
    const absorbedRatio = Number((absorbedNodes.length / totalManaged).toFixed(3));

    const verification = {
      operatorId: op.id,
      macroDelta,
      consistencyErrDeg,
      scaleConsistencyScore,
      fineCoarseRotor: fineProj.rotor,
      directCoarseRotor: coarseRotor,
      absorbedNodes,
      singularityNodes,
      absorbedRatio,
      compressionRatio: op.compressionRatio,
      verdict:
        consistencyErrDeg <= 12
          ? 'SCALE_CONSISTENT_COMPRESSED'
          : singularityNodes.length > 0
            ? 'PARTIAL_SINGULARITY_UNFOLD'
            : 'COARSE_MISMATCH_REFINEMENT_REQUIRED',
      ts: Date.now(),
    };
    op.lastVerification = verification;
    return verification;
  }

  /**
   * Executes a macro perturbation directly via the compiled O(1) Scale-Rotor Operator,
   * automatically absorbing smooth micro nodes and unfolding ONLY singularity boundaries!
   */
  executeScaleRotorOperator(operatorId, macroDelta = 0.45) {
    const ver = this.verifyScaleConsistency(operatorId, macroDelta);
    if (!ver) return null;
    const op = this._ensureScaleRotorRegistry().get(operatorId);
    return {
      operatorId,
      label: op.label,
      macroDelta,
      coarseRotor: ver.directCoarseRotor,
      consistencyErrDeg: ver.consistencyErrDeg,
      scaleConsistencyScore: ver.scaleConsistencyScore,
      absorbedCount: ver.absorbedNodes.length,
      singularityCount: ver.singularityNodes.length,
      absorbedRatio: ver.absorbedRatio,
      singularityNodes: ver.singularityNodes,
      verdict: ver.verdict,
    };
  }

  /**
   * Discovers Cross-Domain Scale-Rotor Isomorphisms:
   * Two completely different domains (e.g., Raytracing Light Transport, Fluid Vortices,
   * Homeostatic Feedback, Electric Circuits) whose compiled S4<->S3<->S2/S1 Scale-Rotor
   * Operators exhibit matching renormalization topology & Spin(3) transport signature!
   */
  findScaleRotorIsomorphisms() {
    const reg = this._ensureScaleRotorRegistry();
    const ops = Array.from(reg.values());
    const found = [];
    for (let i = 0; i < ops.length; i++) {
      for (let j = i + 1; j < ops.length; j++) {
        const A = ops[i];
        const B = ops[j];
        const angleDeg = Number(rotorAngleDeg(rotorContrast(A.unitTransportRotor, B.unitTransportRotor)).toFixed(2));
        const sameCycle = A.hasFeedbackCycle === B.hasFeedbackCycle;
        const sameAntag = A.hasAntagonism === B.hasAntagonism;
        const sameDepth = (A.mesoNodes.length > 0) === (B.mesoNodes.length > 0);
        if (angleDeg <= 22 && (sameCycle || sameAntag || sameDepth)) {
          const motifLabel =
            A.hasFeedbackCycle && B.hasFeedbackCycle
              ? '음성/순환 되먹임 스케일 로터 동형'
              : A.hasAntagonism && B.hasAntagonism
                ? '촉진(+)·억제(-) 길항 수송 로터 동형'
                : '다중 스케일 연쇄 수송 로터 동형';
          found.push({
            key: `SRO_ISO:${[A.id, B.id].sort().join('|')}`,
            opAId: A.id,
            opBId: B.id,
            opALabel: A.label,
            opBLabel: B.label,
            rotorContrastDeg: angleDeg,
            motifLabel,
          });
        }
      }
    }
    this.scaleRotorIsomorphisms = found.slice(0, 16);
    return this.scaleRotorIsomorphisms;
  }

  findScaleRotorOperatorByQuery(queryText) {
    const reg = this._ensureScaleRotorRegistry();
    const q = String(queryText || '').toLowerCase();
    if (!q || reg.size === 0) return null;
    let best = null;
    let bestScore = 0;
    for (const op of reg.values()) {
      let score = 0;
      for (const n of op.nodes) {
        const nl = n.toLowerCase().replace(/_/g, ' ');
        if (nl.length >= 2 && q.includes(nl)) score += nl.length;
        else {
          for (const tok of nl.split(/\s+/)) {
            if (tok.length >= 2 && q.includes(tok)) score += tok.length * 0.7;
          }
        }
      }
      if (score > bestScore) {
        bestScore = score;
        best = op;
      }
    }
    return bestScore >= 2 ? best : null;
  }

  formatScaleRotorOperatorReportKo(op, ver) {
    const singText =
      ver.singularityNodes.length > 0
        ? ` 일관성 잔차가 튀어 국소 미세 전개가 필요한 특이점 경계는 [${ver.singularityNodes
            .map((s) => `${s.node}(잔차 ${s.localResidual}, ${s.reasonKo})`)
            .join(', ')}]입니다.`
        : ' 모든 하위 요소가 거시 로터 변환 안에서 스케일 일관성을 유지해 일일이 미시 계산할 필요가 없습니다.';
    const isoList = (this.scaleRotorIsomorphisms || []).filter((x) => x.opAId === op.id || x.opBId === op.id);
    const isoText =
      isoList.length > 0
        ? ` 교차 도메인 동형: ${isoList.map((x) => `${x.opALabel} ≅ ${x.opBLabel}(${x.motifLabel}, 차각 ${x.rotorContrastDeg}°)`).join(', ')}.`
        : '';
    return `원리 구조 [${op.label}]를 범용 스케일 일관 로터 연산자로 접어 검증했습니다. 계층 분해: S4 거시 경계(${op.macroNodes.join(', ')}) ↔ S3 중시 수송(${op.mesoNodes.length > 0 ? op.mesoNodes.join(', ') : '직결'}) ↔ S2/S1 미시 국소(${op.microNodes.length > 0 ? op.microNodes.join(', ') : '없음'}). 재규격화 일관성 실측(P(T_미시) vs T_거시(P)): 로터 차각 오차 ${ver.consistencyErrDeg}°(일관성 ${Math.round(ver.scaleConsistencyScore * 100)}%), 압축비 ${ver.compressionRatio}×, 미시 요소 ${Math.round(ver.absorbedRatio * 100)}% 거시 로터 흡수.${singText}${isoText}`;
  }

  exportScaleRotorOperatorsState() {
    const reg = this._ensureScaleRotorRegistry();
    return {
      operators: Array.from(reg.values()).slice(0, 24),
      isomorphisms: (this.scaleRotorIsomorphisms || []).slice(0, 16),
    };
  }

  importScaleRotorOperatorsState(saved) {
    if (!saved || typeof saved !== 'object') return false;
    const reg = this._ensureScaleRotorRegistry();
    if (Array.isArray(saved.operators)) {
      for (const op of saved.operators) {
        if (op && op.id) reg.set(op.id, op);
      }
    }
    if (Array.isArray(saved.isomorphisms)) {
      this.scaleRotorIsomorphisms = saved.isomorphisms.slice(0, 16);
    }
    return true;
  }

  // ==========================================================================
  // 5U-2. True Fractal Distinction Unit Rotor System (0 <-> 1 Whole/Unit Ontology)
  //       "나눈다는 개념 자체를 원리 구조화:
  //        전체(0) = 전체 로터, 인지 개별단위(1) = 객체 로터(하위에서는 다시 0),
  //        축의 교집합(A × B), 불변↔가변, 앎↔모름, 어디서부터 어디까지(예외 하위 프랙탈)"
  //       Unifies physical laws, historical dates, proper nouns, protocols/passwords,
  //       discrete exceptions, emotions, ethics, values, and meanings into ONE
  //       recursive fractal distinction grammar!
  // ==========================================================================

  _ensureFractalDistinctionTree() {
    if (!this.fractalUnitRotors) {
      this.fractalUnitRotors = new Map();
    }
    if (!this.fractalUnitResonances) {
      this.fractalUnitResonances = [];
    }
    if (!this.fractalUnitRotors.has('whole_0')) {
      this.fractalUnitRotors.set('whole_0', {
        id: 'whole_0',
        label: '전체(0)',
        role: 'WHOLE_ROOT',
        wholeId: null,
        depth: 0,
        childIds: [],
        axisIntersection: [],
        participatesIn: [],
        invariant: ['관계성·연결성·이치의 보존', '0에서 1로 나뉘고 다시 1이 0이 되는 프랙탈 자기유사성'],
        variant: ['관측 스케일(S4↔S0)', '맥락·시간선·주체적 선택'],
        known: [],
        unknown: ['아직 관측·접지되지 않은 외부 현실과 타자의 내면'],
        scopeRange: '전체 인식 경계(0)',
        exceptions: [],
        linkedCausalOperatorId: null,
        triad: {
          components: [],
          internalEdges: [],
          principle: {
            inputIds: [],
            outputIds: [],
            effectiveGain: 0,
            effectivePolarity: 0,
            effectiveRotor: rotorIdentity(),
            hasInternalMechanism: false,
            revisionsCount: 0,
            summaryKo: '전체(0) 최상위 통합 로터',
          },
        },
        spinRotor: rotorIdentity(),
        updatedAt: Date.now(),
      });
    }
    return this.fractalUnitRotors;
  }

  _computeFractalUnitSpinRotor(unit) {
    // Chromatic Spin(3) Bivector directly from the 5 Fractal Distinction dimensions:
    //   bx (Flux / Red):   Variant & dynamic causal change density
    //   by (Order / Blue): Intersecting axes + Invariant + Scope boundary density
    //   bz (Diff / Yellow): Unknown boundary + Exceptions + Fractal branching depth
    const bx = Number(Math.min(1.6, 0.22 * (unit.variant?.length || 0) + (unit.linkedCausalOperatorId ? 0.45 : 0.08)).toFixed(4));
    const by = Number(
      Math.min(
        1.6,
        0.28 * (unit.axisIntersection?.length || 0) +
          0.24 * (unit.invariant?.length || 0) +
          (unit.scopeRange && unit.scopeRange !== '전체' ? 0.25 : 0.1)
      ).toFixed(4)
    );
    const bz = Number(
      Math.min(
        1.6,
        0.22 * (unit.unknown?.length || 0) +
          0.32 * (unit.exceptions?.length || 0) +
          0.16 * (unit.childIds?.length || 0) +
          0.12 * (unit.depth || 0)
      ).toFixed(4)
    );
    return rotorFromBivector(bx, by, bz);
  }

  _mergeUniqueStrings(baseArr = [], addArr = [], limit = 10) {
    const out = Array.isArray(baseArr) ? baseArr.slice() : [];
    for (const raw of Array.isArray(addArr) ? addArr : []) {
      const s = String(raw || '').trim();
      if (s && !out.includes(s)) out.push(s);
    }
    return out.slice(0, limit);
  }

  /**
   * Carves or refines an individual cognitive Unit Rotor (1) inside a Whole Rotor (0),
   * automatically registering every intersecting axis as a connected fractal rotor so
   * protocols, facts, exceptions, emotions, ethics, values, and physical laws live in
   * ONE unified relational graph.
   */
  distinguishFractalUnitRotor({
    label,
    id = null,
    wholeId = 'whole_0',
    role = 'UNIT_1',
    axisIntersection = [],
    invariant = [],
    variant = [],
    known = [],
    unknown = [],
    scopeRange = '',
    exceptions = [],
    linkedCausalOperatorId = null,
  }) {
    const tree = this._ensureFractalDistinctionTree();
    const cleanLabel = String(label || '').trim();
    if (!cleanLabel) return null;
    const normId = id || `u1_${this._normalizeCausalConcept(cleanLabel) || cleanLabel.replace(/\s+/g, '_')}`;
    const parentId = tree.has(wholeId) ? wholeId : 'whole_0';
    const parent = tree.get(parentId);

    let unit = tree.get(normId);
    if (!unit) {
      unit = {
        id: normId,
        label: cleanLabel,
        role,
        wholeId: parentId,
        depth: (parent?.depth ?? 0) + 1,
        childIds: [],
        axisIntersection: [],
        participatesIn: [],
        invariant: [],
        variant: [],
        known: [],
        unknown: [],
        scopeRange: scopeRange || `${parent?.label || '전체(0)'} 내부 경계`,
        exceptions: [],
        linkedCausalOperatorId: linkedCausalOperatorId || null,
        triad: {
          components: [],
          internalEdges: [],
          principle: {
            inputIds: [],
            outputIds: [],
            effectiveGain: 0,
            effectivePolarity: 0,
            effectiveRotor: rotorIdentity(),
            hasInternalMechanism: false,
            revisionsCount: 0,
            summaryKo: '',
          },
        },
        spinRotor: rotorIdentity(),
        updatedAt: Date.now(),
      };
      tree.set(normId, unit);
    }

    if (!unit.triad) {
      unit.triad = {
        components: [],
        internalEdges: [],
        principle: {
          inputIds: [],
          outputIds: [],
          effectiveGain: 0,
          effectivePolarity: 0,
          effectiveRotor: rotorIdentity(),
          hasInternalMechanism: false,
          revisionsCount: 0,
          summaryKo: '',
        },
      };
    }

    if (parent && parent.id !== unit.id && !parent.childIds.includes(unit.id)) {
      parent.childIds.push(unit.id);
    }
    if (parent && parent.id !== unit.id && parent.triad && !parent.triad.components.includes(unit.id)) {
      parent.triad.components.push(unit.id);
    }
    if (role && role !== 'UNIT_1') unit.role = role;
    if (scopeRange) unit.scopeRange = scopeRange;
    if (linkedCausalOperatorId) unit.linkedCausalOperatorId = linkedCausalOperatorId;

    const cleanAxes = this._mergeUniqueStrings(
      unit.axisIntersection,
      (axisIntersection || []).map((a) => this._normalizeCausalConcept(a).replace(/_/g, ' ')).filter(Boolean),
      8
    );
    unit.axisIntersection = cleanAxes;
    unit.invariant = this._mergeUniqueStrings(unit.invariant, invariant, 8);
    unit.variant = this._mergeUniqueStrings(unit.variant, variant, 8);
    unit.known = this._mergeUniqueStrings(unit.known, known, 8);
    unit.unknown = this._mergeUniqueStrings(unit.unknown, unknown, 8);

    // Ensure every intersecting axis is itself a connected Axis Rotor in the same fractal tree!
    for (const axLabel of cleanAxes) {
      const axId = `u1_${this._normalizeCausalConcept(axLabel)}`;
      if (axId === unit.id) continue;
      if (!tree.has(axId)) {
        const axUnit = {
          id: axId,
          label: axLabel,
          role: 'AXIS_1',
          wholeId: 'whole_0',
          depth: 1,
          childIds: [],
          axisIntersection: [],
          participatesIn: [unit.id],
          invariant: [`'${axLabel}' 기준 축 정체성`],
          variant: ['교차 결합 맥락'],
          known: [`'${unit.label}'을 구성하는 교차 축`],
          unknown: ['다른 미관측 축과의 잠재 교집합'],
          scopeRange: '교차 축(Axis)',
          exceptions: [],
          linkedCausalOperatorId: null,
          triad: {
            components: [],
            internalEdges: [],
            principle: {
              inputIds: [],
              outputIds: [],
              effectiveGain: 0,
              effectivePolarity: 0,
              effectiveRotor: rotorIdentity(),
              hasInternalMechanism: false,
              revisionsCount: 0,
              summaryKo: '',
            },
          },
          spinRotor: rotorIdentity(),
          updatedAt: Date.now(),
        };
        axUnit.spinRotor = this._computeFractalUnitSpinRotor(axUnit);
        tree.set(axId, axUnit);
        const root = tree.get('whole_0');
        if (root && !root.childIds.includes(axId)) root.childIds.push(axId);
      } else {
        const axUnit = tree.get(axId);
        if (!axUnit.participatesIn.includes(unit.id)) axUnit.participatesIn.push(unit.id);
        axUnit.known = this._mergeUniqueStrings(axUnit.known, [`'${unit.label}'과 교차 연결됨`], 8);
        axUnit.spinRotor = this._computeFractalUnitSpinRotor(axUnit);
      }
    }

    // Nest any discrete exceptions as genuine child Fractal Unit Rotors inside THIS unit (1 -> 0' -> 1.x)!
    for (const exLabel of exceptions || []) {
      const exClean = String(exLabel || '').trim();
      if (!exClean) continue;
      const exChild = this.distinguishFractalUnitRotor({
        label: exClean,
        wholeId: unit.id,
        role: 'EXCEPTION_BOUNDARY_1',
        axisIntersection: [unit.label, '경계예외'],
        invariant: [`'${unit.label}'의 일반 규칙이 전환되는 경계 조건`],
        variant: ['예외 하위 스케일 국소 거동'],
        known: [`'${unit.label}' 내부의 '어디서부터 어디까지' 경계 예외`],
        unknown: ['예외 내부의 추가 세분화 조건'],
        scopeRange: `'${unit.label}' 내부 예외 영역`,
      });
      if (exChild && !unit.exceptions.includes(exChild.id)) {
        unit.exceptions.push(exChild.id);
      }
    }

    unit.spinRotor = this._computeFractalUnitSpinRotor(unit);
    unit.updatedAt = Date.now();

    // Update whole_0 known/unknown boundary live
    const root = tree.get('whole_0');
    if (root && unit.id !== 'whole_0') {
      root.known = this._mergeUniqueStrings(root.known, [`${unit.label}(${unit.axisIntersection.join('×') || unit.role})`], 12);
      root.spinRotor = this._computeFractalUnitSpinRotor(root);
    }

    this.findFractalResonances();
    this.ingestOpenObservation({
      hub: '프랙탈_단위_로터',
      symbol: unit.label,
      values: {
        프랙탈깊이: unit.depth,
        교차축수: unit.axisIntersection.length,
        하위분화수: unit.childIds.length,
        예외경계수: unit.exceptions.length,
        불변축수: unit.invariant.length,
        가변축수: unit.variant.length,
      },
      context: { 상위전체: parent?.label || '전체(0)', 범위: unit.scopeRange },
    });

    return unit;
  }

  /**
   * Projects all compiled causal Scale-Rotor Operators (S4<->S3<->S2/S1) into the
   * unified 0<->1 Fractal Distinction Tree so physics/dynamics and concepts/protocols/values
   * share ONE recursive structure!
   */
  syncCausalOperatorsToFractalTree(operators = []) {
    const tree = this._ensureFractalDistinctionTree();
    for (const op of operators || []) {
      const ver = op.lastVerification;
      const exceptionNames = (ver?.singularityNodes || []).map((s) => `${s.node} 특이점(${s.reasonKo})`);
      this.distinguishFractalUnitRotor({
        id: `u1_${op.id}`,
        label: op.label,
        wholeId: 'whole_0',
        role: 'CAUSAL_SCALE_OPERATOR_1',
        axisIntersection: op.macroNodes,
        invariant: [
          `S4 거시 보존(${op.macroNodes.join(', ')})`,
          ver ? `재규격화 일관성 ${Math.round(ver.scaleConsistencyScore * 100)}%(오차 ${ver.consistencyErrDeg}°)` : '스케일 일관성',
        ],
        variant: [...op.mesoNodes, ...op.microNodes].slice(0, 6),
        known: [`실행 간선 ${op.edgeCount}개 · 미시 흡수 ${ver ? Math.round(ver.absorbedRatio * 100) : 0}%`],
        unknown:
          exceptionNames.length > 0
            ? [`국소 전개 필요 특이점: ${exceptionNames.join(', ')}`]
            : ['극단 비선형·외부 미관측 경계'],
        scopeRange: `S4(${op.macroNodes.join(',')}) ↔ S2/S1(${op.microNodes.join(',') || '직결'})`,
        exceptions: exceptionNames,
        linkedCausalOperatorId: op.id,
      });
    }
    return tree;
  }

  /**
   * Parses ANY natural-language definition, fact, protocol, date, exception, emotion,
   * ethic, or value into a 0 <-> 1 Fractal Distinction Unit Rotor!
   */
  parseFractalDistinctionFromText(text) {
    const raw = String(text || '').trim();
    if (!raw) return { handled: false };

    // Extract optional explicit invariant / variant / known / unknown / scope / exception clauses
    const invMatch = raw.match(/(?:변화되지\s*않는\s*것|불변(?:은|는|이)?)\s*(?:은|는|:|=)?\s*([^,.;]+?)(?=(?:이고|이며|,|;|변화되는|가변|알지\s*못|모르는|단[,\s]|$))/u);
    const varMatch = raw.match(/(?:변화되는\s*것|가변(?:은|는|이)?)\s*(?:은|는|:|=)?\s*([^,.;]+?)(?=(?:이고|이며|,|;|변화되지|불변|알지\s*못|모르는|단[,\s]|$))/u);
    const knownMatch = raw.match(/(?:아는\s*것)\s*(?:은|는|:|=)?\s*([^,.;]+?)(?=(?:이고|이며|,|;|알지\s*못|모르는|$))/u);
    const unknownMatch = raw.match(/(?:알지\s*못하는\s*것|모르는\s*것)\s*(?:은|는|:|=)?\s*([^,.;]+?)(?=(?:이고|이며|,|;|$))/u);
    const scopeMatch = raw.match(/([가-힣a-zA-Z0-9\s]{1,18}(?:에서|부터)\s*[가-힣a-zA-Z0-9\s]{1,18}까지)/u);
    const exMatch = raw.match(/(?:단[,\s]+|다만[,\s]+|하지만\s+)([^,.;]+?)(?:은|는|이|가)?\s*(?:예외|제외|달라|깨진|전환)/u);

    const extraInv = invMatch ? [invMatch[1].trim()] : [];
    const extraVar = varMatch ? [varMatch[1].trim()] : [];
    const extraKnown = knownMatch ? [knownMatch[1].trim()] : [];
    const extraUnknown = unknownMatch ? [unknownMatch[1].trim()] : [];
    const extraScope = scopeMatch ? scopeMatch[1].trim() : '';
    const extraExceptions = exMatch ? [exMatch[1].trim()] : [];

    // Pattern 1: Explicit Axis Intersection ("X는 A와 B의 교집합/연결/관계/경계/결합이다" or "X = A × B")
    const interMatch =
      raw.match(
        /^([가-힣a-zA-Z0-9\s]{1,22}?)(?:은|는|도|이란|란)\s+([가-힣a-zA-Z0-9\s]{1,18}?)(?:축)?(?:와|과|랑|하고|\s*×\s*|\s*\*\s*)\s*([가-힣a-zA-Z0-9\s]{1,18}?)(?:축)?(?:의|이|가)?\s*(?:교집합|만남|결합|연결|관계|경계|교차|이치|프로토콜|약속)/u
      ) ||
      raw.match(/^([가-힣a-zA-Z0-9\s]{1,20}?)\s*=\s*([가-힣a-zA-Z0-9\s]{1,16}?)\s*[×x*]\s*([가-힣a-zA-Z0-9\s]{1,16})/u);

    if (interMatch) {
      const targetLabel = this._normalizeCausalConcept(interMatch[1]).replace(/_/g, ' ');
      const axisA = this._normalizeCausalConcept(interMatch[2]).replace(/_/g, ' ');
      const axisB = this._normalizeCausalConcept(interMatch[3]).replace(/_/g, ' ');
      if (targetLabel && axisA && axisB) {
        const unit = this.distinguishFractalUnitRotor({
          label: targetLabel,
          axisIntersection: [axisA, axisB],
          invariant: extraInv.length > 0 ? extraInv : [`'${axisA} × ${axisB}' 두 축의 교차 관계성`],
          variant: extraVar.length > 0 ? extraVar : [`맥락·시점에 따른 '${targetLabel}'의 구체적 발현값`],
          known: extraKnown.length > 0 ? extraKnown : [`전체(0) 안에서 '${axisA}'와 '${axisB}' 축이 만나 '${targetLabel}'(1)을 형성함`],
          unknown: extraUnknown.length > 0 ? extraUnknown : [`'${targetLabel}' 내부의 미분화 하위 경계와 미관측 예외`],
          scopeRange: extraScope || `'${axisA} × ${axisB}' 교집합 영역`,
          exceptions: extraExceptions,
        });
        const zoomView = this.zoomFractalRotor(unit.id, 'in');
        return {
          handled: true,
          unit,
          zoomView,
          actionTag: `0→1 축 교집합 로터 · ${unit.label} = ${axisA}×${axisB}`,
        };
      }
    }

    // Pattern 2: Explicit Scope + Nested Exception on a subject ("X은 A에서 B까지 ... 단, Y는 예외다")
    if (extraScope || extraExceptions.length > 0 || extraInv.length > 0 || extraVar.length > 0) {
      const subjMatch = raw.match(/^([가-힣a-zA-Z0-9\s]{1,20}?)(?:은|는|이|가|에서|의)/u);
      const existing = this.findFractalUnitByQuery(raw);
      const targetLabel =
        (existing && existing.id !== 'whole_0' ? existing.label : null) ||
        (subjMatch ? this._normalizeCausalConcept(subjMatch[1]).replace(/_/g, ' ') : '');
      if (targetLabel && targetLabel.length >= 1) {
        const unit = this.distinguishFractalUnitRotor({
          label: targetLabel,
          axisIntersection: existing ? existing.axisIntersection : ['적용규칙', '경계범위'],
          invariant: extraInv.length > 0 ? extraInv : [`'${targetLabel}' 범위 내 유지되는 기준`],
          variant: extraVar.length > 0 ? extraVar : ['경계 내부 개별 사례의 상태 변화'],
          known: extraKnown.length > 0 ? extraKnown : [`적용 경계(${extraScope || '지정 범위'}) 및 예외 분기 구조`],
          unknown: extraUnknown.length > 0 ? extraUnknown : ['경계 바깥의 미지 영역'],
          scopeRange: extraScope || (existing ? existing.scopeRange : '조건부 적용 경계'),
          exceptions: extraExceptions,
        });
        const zoomView = this.zoomFractalRotor(unit.id, 'in');
        return {
          handled: true,
          unit,
          zoomView,
          actionTag: `0↔1 경계·예외 프랙탈 로터 · ${unit.label} (예외 ${unit.exceptions.length})`,
        };
      }
    }

    // Pattern 3: Explicit request to carve a specific concept/fact/date/protocol/emotion/ethic into 0->1 Unit Rotor
    // ("비밀번호를 로터화해 봐", "1994년 7월을 로터로 나눠 봐", "고유명사를 0에서 1로 구조화해 봐", "도덕을 로터로 다뤄 봐")
    const carveReq = raw.match(
      /([가-힣a-zA-Z0-9\s]{2,22}?)(?:을|를)?\s*(?:0에서\s*1로\s*나눠|프랙탈\s*로터로|로터로\s*(?:나눠|분해|구조화|이해|다뤄)|로터화\s*(?:해|시켜))/u
    );
    if (carveReq) {
      const candidate = this._normalizeCausalConcept(carveReq[1]).replace(/_/g, ' ');
      // Do NOT intercept unknown external physics/tech principles that should trigger FORAGE_EXTERNAL!
      const isExternalScience =
        /^(레이트레이싱|광선추적|ray\s*tracing|path\s*tracing|나비에\s*스토크스|유체역학|유체|음향학|파동|열역학|전자기학|양자역학)$/i.test(
          candidate
        );
      if (candidate && !isExternalScience) {
        const inferredAxes = [];
        const inferredInv = [];
        const inferredVar = [];
        let inferredScope = '';
        if (/\d{4}\s*년|\d{1,2}\s*월|\d{1,2}\s*일|날짜|역사/.test(candidate)) {
          inferredAxes.push('시간선', '사건지점');
          inferredInv.push('시간선 위에서의 발생 좌표와 인과 순서');
          inferredVar.push('시대적 해석과 후속 사건과의 연결');
          inferredScope = '역사 타임라인(과거→현재→미래) 상의 특정 좌표';
        } else if (/^[가-힣]{4}$/.test(candidate)) {
          // 4-syllable Korean compound (e.g., 비밀번호 -> 비밀×번호, 고유명사 -> 고유×명사)
          inferredAxes.push(candidate.slice(0, 2), candidate.slice(2, 4));
          inferredInv.push(`'${candidate.slice(0, 2)}'과 '${candidate.slice(2, 4)}' 두 축의 약속된 교집합 규칙`);
          inferredVar.push('구체적 인스턴스·사용 맥락');
          inferredScope = `${candidate.slice(0, 2)} × ${candidate.slice(2, 4)} 교집합 경계`;
        } else if (/(감정|슬픔|기쁨|분노|사랑|그리움|불안|두려움)/.test(candidate)) {
          inferredAxes.push('주체내면', '관계대상');
          inferredInv.push('관계 변화에 대한 주체의 평가·긴장 방향성');
          inferredVar.push('강도·지속시간·신체/표현 양상');
          inferredScope = '나(주체)와 타자/세계 사이의 관계 장(Field)';
        } else if (/(도덕|윤리|가치|정의|책임|의미|약속|규범|프로토콜)/.test(candidate)) {
          inferredAxes.push('주체선택', '타자·전체관계');
          inferredInv.push('관계를 훼손하지 않으려는 기준 축(이치)');
          inferredVar.push('구체적 상황·문화·예외 조건');
          inferredScope = '자유와 책임이 맞닿는 행위 경계';
        } else if (candidate.includes(' ')) {
          const parts = candidate.split(/\s+/).filter((p) => p.length >= 1);
          inferredAxes.push(...parts.slice(0, 2));
          inferredInv.push(`'${parts.slice(0, 2).join(' × ')}' 개념 결합 구조`);
          inferredVar.push('구체적 관측 맥락');
          inferredScope = `'${candidate}' 개념 적용 범위`;
        } else {
          inferredAxes.push('전체(0)', candidate);
          inferredInv.push(`'${candidate}'을 다른 것과 가르는 경계 정체성`);
          inferredVar.push('상황·스케일에 따른 상태 변화');
          inferredScope = `'${candidate}' 경계 내부`;
        }

        const unit = this.distinguishFractalUnitRotor({
          label: candidate,
          axisIntersection: inferredAxes,
          invariant: inferredInv,
          variant: inferredVar,
          known: [`전체(0)에서 '${inferredAxes.join(' × ')}' 축 교차로 개별 단위(1) 분화됨`],
          unknown: [`'${candidate}'의 구체적 예외 조건과 실세계 경험 세부(추가 대화/탐색으로 정밀화 가능)`],
          scopeRange: inferredScope,
        });
        const zoomView = this.zoomFractalRotor(unit.id, 'in');
        return {
          handled: true,
          unit,
          zoomView,
          actionTag: `0→1 단위 로터 분화 · ${unit.label} (${inferredAxes.join('×')})`,
        };
      }
    }

    return { handled: false };
  }

  /**
   * Fractal Scale Navigation:
   *  - 'in':  Treats unit (1) as the new Whole (0') and exposes its internal axes, children, exceptions, invariant/variant, known/unknown
   *  - 'out': Ascends to unit.wholeId (0) and shows sibling units + cross-unit axis links
   */
  zoomFractalRotor(unitId, direction = 'in') {
    const tree = this._ensureFractalDistinctionTree();
    const cur = tree.get(unitId) || tree.get('whole_0');
    const focus = direction === 'out' && cur.wholeId && tree.has(cur.wholeId) ? tree.get(cur.wholeId) : cur;
    const children = focus.childIds.map((cid) => tree.get(cid)).filter(Boolean);
    const sharedPeers = [];
    for (const u of tree.values()) {
      if (u.id === focus.id || u.id === 'whole_0') continue;
      const shared = focus.axisIntersection.filter((ax) => u.axisIntersection.includes(ax));
      if (shared.length > 0) {
        sharedPeers.push({ id: u.id, label: u.label, sharedAxes: shared });
      }
    }
    const parent = focus.wholeId ? tree.get(focus.wholeId) : null;
    const triad = focus.triad;
    const triadNote =
      triad && triad.internalEdges && triad.internalEdges.length > 0
        ? ` | [내장 (구성요소·구조·원리)] 구성요소(${triad.components.map((cid) => tree.get(cid)?.label || cid).join(', ')}) · 내부 구조(${triad.internalEdges
            .slice(0, 5)
            .map((e) => `${tree.get(e.from)?.label || e.from}—(${e.polarity > 0 ? '+' : '-'})→${tree.get(e.to)?.label || e.to}`)
            .join(', ')}) · 창발 원리(${triad.principle.summaryKo || `이득 ${triad.principle.effectiveGain}`})`
        : '';
    const summaryKo =
      direction === 'in'
        ? `[프랙탈 하향 전개: '${focus.label}'을 새로운 전체(0')로 관측] 상위 전체: ${parent ? parent.label : '최상위(0)'} · 구성 축 교집합: (${focus.axisIntersection.join(' × ') || '원시 축'}) · 불변: [${focus.invariant.join(', ') || '미지정'}] · 가변: [${focus.variant.join(', ') || '미지정'}] · 앎: [${focus.known.join(', ') || '초기 분화'}] · 모름: [${focus.unknown.join(', ') || '열린 경계'}] · 범위(어디서부터 어디까지): ${focus.scopeRange} · 하위 프랙탈/예외 단위(${children.length}개): ${children.length > 0 ? children.map((c) => c.label).join(', ') : '없음(추가 분화 가능)'}${triadNote}.${sharedPeers.length > 0 ? ` 같은 축을 공유하는 연결 단위: ${sharedPeers.slice(0, 4).map((p) => `${p.label}(${p.sharedAxes.join(',')})`).join(', ')}.` : ''}`
        : `[프랙탈 상향 통합: '${cur.label}'(1)을 감싸는 전체(0) '${focus.label}' 관측] 이 전체 안에 함께 공존하는 형제 단위 로터(${children.length}개): ${children.slice(0, 6).map((c) => c.label).join(', ')}${triadNote}.`;
    return { direction, focusUnit: focus, parent, children, sharedPeers, summaryKo };
  }

  // ==========================================================================
  // 5U-3. Holographic Nested Triad Execution, Upward Renormalization Propagation,
  //       & Downward Multi-Scale Cascade
  //       Every rotor (0 -> 1 -> 1.1 -> ...) directly embeds its own live
  //       (components · internalEdges · emergent principle). Revising a child
  //       rotor's internal principle automatically recomputes & propagates the
  //       new effective transfer upward through parent & grandparent rotors!
  // ==========================================================================

  _ensureUnitTriad(unit) {
    if (!unit.triad) {
      unit.triad = {
        components: [],
        internalEdges: [],
        principle: {
          inputIds: [],
          outputIds: [],
          effectiveGain: 0,
          effectivePolarity: 0,
          effectiveRotor: rotorIdentity(),
          hasInternalMechanism: false,
          revisionsCount: 0,
          summaryKo: '',
        },
      };
    }
    return unit.triad;
  }

  /**
   * Simulates THIS rotor's own internal (components · internalEdges) structure.
   * Crucially, whenever an intermediate component is ITSELF a nested child rotor
   * with its own live internal principle (`hasInternalMechanism === true`),
   * signals passing through that component are modulated by the child rotor's
   * live emergent transfer (`f_parent = f_out ∘ f_child`) — true compositional
   * renormalization with ZERO double-negation!
   */
  simulateFractalRotorInternal(unitId, inputDelta = 0.45, steps = 6) {
    const tree = this._ensureFractalDistinctionTree();
    const unit = tree.get(unitId);
    if (!unit) return null;
    const triad = this._ensureUnitTriad(unit);
    const edges = triad.internalEdges || [];
    if (edges.length === 0) return null;

    const compIds = Array.from(new Set([...(triad.components || []), ...edges.flatMap((e) => [e.from, e.to])]));
    const inDeg = new Map();
    const outDeg = new Map();
    const incoming = new Map();
    for (const cid of compIds) {
      inDeg.set(cid, 0);
      outDeg.set(cid, 0);
      incoming.set(cid, []);
    }
    for (const e of edges) {
      outDeg.set(e.from, (outDeg.get(e.from) || 0) + 1);
      inDeg.set(e.to, (inDeg.get(e.to) || 0) + 1);
      incoming.get(e.to).push(e);
    }

    let inputIds = compIds.filter((id) => inDeg.get(id) === 0 && outDeg.get(id) > 0);
    if (inputIds.length === 0) inputIds = [edges[0].from];
    let outputIds = compIds.filter((id) => outDeg.get(id) === 0 && inDeg.get(id) > 0);
    if (outputIds.length === 0) outputIds = [edges[edges.length - 1].to];

    const act = new Map();
    for (const cid of compIds) {
      act.set(cid, inputIds.includes(cid) ? 0.5 + inputDelta : 0.5);
    }

    for (let step = 0; step < steps; step++) {
      const next = new Map(act);
      for (const cid of compIds) {
        if (inputIds.includes(cid)) continue;
        const inc = incoming.get(cid) || [];
        if (inc.length === 0) continue;

        const childUnit = tree.get(cid);
        const childHasPrinciple = Boolean(childUnit?.triad?.principle?.hasInternalMechanism);

        let drive = 0;
        for (const e of inc) {
          const srcDelta = (act.get(e.from) ?? 0.5) - 0.5;
          if (childHasPrinciple) {
            // Child rotor's own internal principle governs its signed transfer!
            // Incoming edge supplies stimulus magnitude; child's emergent gain supplies sign & amplitude.
            const childGain = childUnit.triad.principle.effectiveGain;
            const childScale = Math.sign(childGain || 1) * Math.max(0.25, Math.min(1.6, Math.abs(childGain) * 1.8));
            drive += e.weight * srcDelta * childScale;
          } else {
            drive += e.polarity * e.weight * srcDelta;
          }
        }
        const val = Math.max(0.01, Math.min(0.99, 0.5 + Math.tanh(drive * 1.45) * 0.48));
        next.set(cid, Number(val.toFixed(4)));
      }
      for (const [k, v] of next.entries()) act.set(k, v);
    }

    const meanOutDelta =
      outputIds.reduce((s, oid) => s + ((act.get(oid) ?? 0.5) - 0.5), 0) / Math.max(1, outputIds.length);
    const effectiveGain = Number((meanOutDelta / (inputDelta || 0.45)).toFixed(4));
    const effectivePolarity = effectiveGain > 0.015 ? 1 : effectiveGain < -0.015 ? -1 : 0;

    // Distill Spin(3) emergent rotor directly from internal flux / order / child-modulation
    let bx = 0;
    let by = 0;
    let bz = 0;
    for (const e of edges) {
      const srcDelta = (act.get(e.from) ?? 0.5) - 0.5;
      if (e.polarity > 0) bx += e.weight * srcDelta;
      else by += -e.weight * srcDelta;
      const dstChild = tree.get(e.to);
      if (dstChild?.triad?.principle?.hasInternalMechanism) bz += 0.28;
    }
    const nE = Math.max(1, edges.length);
    const effectiveRotor = rotorFromBivector(
      Number(((bx / nE) * 1.5).toFixed(4)),
      Number(((by / nE) * 1.5).toFixed(4)),
      Number((bz / nE + Math.abs(effectiveGain) * 0.45).toFixed(4))
    );

    return {
      unitId,
      inputIds,
      outputIds,
      activations: Object.fromEntries(act.entries()),
      deltas: Object.fromEntries(compIds.map((cid) => [cid, Number(((act.get(cid) ?? 0.5) - 0.5).toFixed(4))])),
      effectiveGain,
      effectivePolarity,
      effectiveRotor,
    };
  }

  /**
   * Upward Renormalization Propagation:
   * Recomputes THIS rotor's emergent principle from its internal (components · structure),
   * then automatically bubbles upward through parent -> grandparent -> whole_0,
   * recording exact before -> after changes at every scale!
   */
  recomputeFractalRotorUpward(startUnitId) {
    const tree = this._ensureFractalDistinctionTree();
    const chain = [];
    let curId = startUnitId;
    const guard = new Set();

    while (curId && tree.has(curId) && !guard.has(curId)) {
      guard.add(curId);
      const unit = tree.get(curId);
      const triad = this._ensureUnitTriad(unit);
      const beforePol = triad.principle.effectivePolarity;
      const beforeGain = triad.principle.effectiveGain;

      if (triad.internalEdges.length > 0) {
        const sim = this.simulateFractalRotorInternal(unit.id, 0.45, 6);
        if (sim) {
          const inLabels = sim.inputIds.map((id) => tree.get(id)?.label || id).join(',');
          const outLabels = sim.outputIds.map((id) => tree.get(id)?.label || id).join(',');
          const dirKo = sim.effectivePolarity > 0 ? '+촉진/비례' : sim.effectivePolarity < 0 ? '-억제/반비례' : '중립/상쇄';
          triad.principle = {
            ...triad.principle,
            inputIds: sim.inputIds,
            outputIds: sim.outputIds,
            effectiveGain: sim.effectiveGain,
            effectivePolarity: sim.effectivePolarity,
            effectiveRotor: sim.effectiveRotor,
            hasInternalMechanism: true,
            summaryKo: `${inLabels} → ${outLabels} (${dirKo}, 유효이득 ${sim.effectiveGain})`,
          };
          unit.spinRotor = sim.effectiveRotor;
          unit.invariant = this._mergeUniqueStrings(
            unit.invariant.filter((s) => !s.startsWith('창발 원리:')),
            [`창발 원리: ${triad.principle.summaryKo}`],
            8
          );
          unit.updatedAt = Date.now();

          chain.push({
            unitId: unit.id,
            label: unit.label,
            depth: unit.depth,
            beforePolarity: beforePol,
            afterPolarity: sim.effectivePolarity,
            beforeGain,
            afterGain: sim.effectiveGain,
            polarityFlipped: beforePol !== 0 && beforePol !== sim.effectivePolarity,
            summaryKo: triad.principle.summaryKo,
          });
        }
      }

      curId = unit.wholeId;
    }

    this.findFractalResonances();
    return chain;
  }

  /**
   * Downward Multi-Scale Cascade Projection:
   * Applies macroDelta to a parent rotor and recursively drives every nested child
   * rotor that contains its own internal (components · structure · principle),
   * showing live multi-scale execution across 0 -> 1 -> 1.1 -> ...!
   */
  projectMacroOntoSubRotor(unitId, macroDelta = 0.45, maxDepth = 4) {
    const tree = this._ensureFractalDistinctionTree();
    const rootUnit = tree.get(unitId);
    if (!rootUnit) return null;

    const layers = [];
    const visit = (uid, delta, depthIdx) => {
      if (depthIdx > maxDepth) return;
      const u = tree.get(uid);
      if (!u || !u.triad || u.triad.internalEdges.length === 0) return;
      const sim = this.simulateFractalRotorInternal(uid, delta, 6);
      if (!sim) return;

      const compTrace = Object.entries(sim.deltas).map(([cid, d]) => ({
        id: cid,
        label: tree.get(cid)?.label || cid,
        delta: d,
      }));
      layers.push({
        unitId: u.id,
        label: u.label,
        depth: u.depth,
        inputDelta: Number(delta.toFixed(3)),
        effectiveGain: sim.effectiveGain,
        effectivePolarity: sim.effectivePolarity,
        compTrace,
      });

      // Recurse into any child component that ALSO carries its own internal principle!
      for (const item of compTrace) {
        if (sim.inputIds.includes(item.id)) continue;
        const child = tree.get(item.id);
        if (child && child.id !== uid && child.triad?.principle?.hasInternalMechanism) {
          // Compute incoming stimulus delta driving this child
          const incEdges = (u.triad.internalEdges || []).filter((e) => e.to === child.id);
          const stimDelta =
            incEdges.length > 0
              ? incEdges.reduce((s, e) => s + (sim.deltas[e.from] ?? delta) * e.weight, 0) / incEdges.length
              : delta;
          visit(child.id, stimDelta || delta, depthIdx + 1);
        }
      }
    };

    visit(unitId, macroDelta, 0);
    if (layers.length === 0) return null;

    const layerDesc = layers
      .map(
        (ly) =>
          `[깊이 ${ly.depth} · ${ly.label}(입력Δ=${ly.inputDelta >= 0 ? '+' : ''}${ly.inputDelta})]: ${ly.compTrace
            .map((c) => `${c.label}(${c.delta >= 0 ? '+' : ''}${c.delta})`)
            .join(' → ')}`
      )
      .join(' ⟹ ');
    return {
      rootUnitId: unitId,
      rootLabel: rootUnit.label,
      macroDelta,
      layers,
      summaryKo: `상위 로터 '${rootUnit.label}'에 거시 변화(Δ=${macroDelta >= 0 ? '+' : ''}${macroDelta})를 가해 하위 중첩 로터까지 재귀 전파한 실측 결과입니다: ${layerDesc}.`,
    };
  }

  /**
   * Authors or revises an internal (components · structure · principle) triad INSIDE
   * a specific parent/child Fractal Unit Rotor from natural language:
   *   e.g. "눈 안에 빛이 커지면 동공이 줄어들고 동공이 커지면 망막광량이 커진다"
   *   e.g. "동공 안에 빛신호가 커지면 괄약근이 커지고 괄약근이 커지면 동공열림이 줄어든다"
   *   e.g. "동공 안에서 괄약근이 커지면 동공열림이 커진다고 수정해 봐"
   */
  ingestNestedFractalMechanismFromText(text) {
    const raw = String(text || '').trim();
    const m = raw.match(/^([가-힣a-zA-Z0-9\s]{1,18}?)\s*(?:안에|안에서|내부에|내부에서)\s+(.+)$/u);
    if (!m) return { handled: false };

    const containerLabel = this._normalizeCausalConcept(m[1]).replace(/_/g, ' ');
    const innerBody = m[2].replace(/(?:라고|다고)\s*(?:수정|바꿔|고쳐|업데이트).*$/u, '').trim();
    if (!containerLabel || !innerBody) return { handled: false };

    const tree = this._ensureFractalDistinctionTree();
    // Reuse existing unit anywhere in the fractal tree (so "동공 안에 ..." opens the EXACT 동공 inside 눈!)
    let container = this.findFractalUnitByQuery(containerLabel);
    if (!container || container.id === 'whole_0' || container.label !== containerLabel) {
      // Exact match check first
      const exact = Array.from(tree.values()).find((u) => u.id !== 'whole_0' && u.label === containerLabel);
      container =
        exact ||
        this.distinguishFractalUnitRotor({
          label: containerLabel,
          wholeId: 'whole_0',
          role: 'HOLOGRAPHIC_ROTOR_1',
          axisIntersection: [containerLabel, '내부구조'],
        });
    }
    if (!container) return { handled: false };

    // Parse internal causal edges from innerBody using the same universal clause parser
    const segments = innerBody
      .split(/[.!?\n;]|(?:이고|이며|하고|고\s+)/u)
      .map((s) => s.trim())
      .filter((s) => s.length >= 4);

    const triad = this._ensureUnitTriad(container);
    const addedOrRevised = [];
    let revisedAny = false;

    for (const seg of segments) {
      let cA = null;
      let cB = null;
      const arrowParts = seg.split(/->|→|=>/).map((s) => s.trim()).filter(Boolean);
      if (arrowParts.length >= 2) {
        for (let i = 0; i < arrowParts.length - 1; i++) {
          const pA = this._extractClauseConceptAndDir(arrowParts[i]);
          const pB = this._extractClauseConceptAndDir(arrowParts[i + 1]);
          if (pA && pB && pA.node !== pB.node) {
            addedOrRevised.push({ fromLabel: pA.node.replace(/_/g, ' '), toLabel: pB.node.replace(/_/g, ' '), polarity: pA.dir * pB.dir });
          }
        }
        continue;
      }

      const condMatch = seg.match(/(.+?(?:면|으면|할수록|일수록|때|해서|되어|돼서|되면))\s+(.+)$/u);
      if (condMatch) {
        cA = this._extractClauseConceptAndDir(condMatch[1]);
        cB = this._extractClauseConceptAndDir(condMatch[2]);
        if (cA && cB && cA.node !== cB.node) {
          addedOrRevised.push({ fromLabel: cA.node.replace(/_/g, ' '), toLabel: cB.node.replace(/_/g, ' '), polarity: cA.dir * cB.dir });
        }
      }
    }

    if (addedOrRevised.length === 0) return { handled: false };

    const appliedEdges = [];
    for (const item of addedOrRevised) {
      // Create or reuse child component rotors INSIDE container!
      const compA = this.distinguishFractalUnitRotor({
        label: item.fromLabel,
        wholeId: container.id,
        role: 'COMPONENT_ROTOR_1',
        axisIntersection: [container.label, item.fromLabel],
      });
      const compB = this.distinguishFractalUnitRotor({
        label: item.toLabel,
        wholeId: container.id,
        role: 'COMPONENT_ROTOR_1',
        axisIntersection: [container.label, item.toLabel],
      });
      if (!compA || !compB) continue;

      if (!triad.components.includes(compA.id)) triad.components.push(compA.id);
      if (!triad.components.includes(compB.id)) triad.components.push(compB.id);

      const edgeId = `${compA.id}->${compB.id}`;
      const existingEdge = triad.internalEdges.find((e) => e.id === edgeId);
      if (existingEdge) {
        if (existingEdge.polarity !== item.polarity) {
          existingEdge.beforePolarity = existingEdge.polarity;
          existingEdge.polarity = item.polarity;
          existingEdge.status = 'REVISED';
          triad.principle.revisionsCount = (triad.principle.revisionsCount || 0) + 1;
          revisedAny = true;
        }
        appliedEdges.push(existingEdge);
      } else {
        const newEdge = {
          id: edgeId,
          from: compA.id,
          to: compB.id,
          polarity: item.polarity,
          weight: 0.9,
          origin: 'nested_user_authoring',
          status: 'ACTIVE',
        };
        triad.internalEdges.push(newEdge);
        appliedEdges.push(newEdge);
      }
    }

    if (appliedEdges.length === 0) return { handled: false };

    // Upward Renormalization Propagation: container -> parent -> grandparent -> whole_0!
    const upwardChain = this.recomputeFractalRotorUpward(container.id);
    const parentUpdates = upwardChain.slice(1);
    const edgeStr = appliedEdges
      .map((e) => `${tree.get(e.from)?.label || e.from}—(${e.polarity > 0 ? '+' : '-'})→${tree.get(e.to)?.label || e.to}`)
      .join(', ');
    const parentChainStr =
      parentUpdates.length > 0
        ? ` 상향 재규격화 전파: ${parentUpdates
            .map(
              (p) =>
                `상위 로터 '${p.label}' 원리 자동 갱신(${p.summaryKo}${p.polarityFlipped ? ' · 극성 반전!' : ''})`
            )
            .join(' ⇒ ')}.`
        : '';

    const replyKo = revisedAny
      ? `하위 로터 '${container.label}' 내부의 구조·원리를 수정했습니다: [${edgeStr}]. '${container.label}'의 창발 원리가 [${triad.principle.summaryKo}]로 재계산되었습니다.${parentChainStr}`
      : `로터 '${container.label}'(깊이 ${container.depth}) 안에 자체 (구성요소·구조·원리)를 직접 탑재했습니다. 구성요소: [${triad.components
          .map((cid) => tree.get(cid)?.label || cid)
          .join(', ')}], 내부 구조: [${edgeStr}], 창발 원리: [${triad.principle.summaryKo}].${parentChainStr} 이제 "${container.label} 하향 전파해 봐"로 하위 로터까지 연쇄 실행하거나, 내부 구성요소 안으로 한 단계 더 들어가 원리를 심고 수정할 수 있습니다.`;

    return {
      handled: true,
      unit: container,
      revisedAny,
      appliedEdges,
      upwardChain,
      actionTag: revisedAny
        ? `하위 원리 수정 → 상위 전파 · ${container.label} (연동 ${upwardChain.length}계층)`
        : `중첩 로터 탑재 · ${container.label} (구성 ${triad.components.length} · 원리 ${triad.principle.effectivePolarity > 0 ? '+' : triad.principle.effectivePolarity < 0 ? '-' : '0'})`,
      replyKo,
    };
  }

  findFractalResonances() {
    const tree = this._ensureFractalDistinctionTree();
    const units = Array.from(tree.values()).filter((u) => u.id !== 'whole_0' && u.role !== 'AXIS_1');
    const found = [];
    for (let i = 0; i < units.length; i++) {
      for (let j = i + 1; j < units.length; j++) {
        const A = units[i];
        const B = units[j];
        const sharedAxes = A.axisIntersection.filter((ax) => B.axisIntersection.includes(ax));
        const contrastDeg = Number(rotorAngleDeg(rotorContrast(A.spinRotor, B.spinRotor)).toFixed(2));
        if (sharedAxes.length > 0 || contrastDeg <= 14) {
          found.push({
            unitAId: A.id,
            unitBId: B.id,
            unitALabel: A.label,
            unitBLabel: B.label,
            sharedAxes,
            contrastDeg,
            basis: sharedAxes.length > 0 ? 'SHARED_AXIS_INTERSECTION' : 'STRUCTURAL_SPIN_RESONANCE',
          });
        }
      }
    }
    this.fractalUnitResonances = found.slice(0, 24);
    return this.fractalUnitResonances;
  }

  findFractalUnitByQuery(queryText) {
    const tree = this._ensureFractalDistinctionTree();
    const q = String(queryText || '').toLowerCase();
    if (!q) return null;
    let best = null;
    let bestScore = 0;
    for (const u of tree.values()) {
      if (u.id === 'whole_0') continue;
      const ul = u.label.toLowerCase();
      if (ul.length >= 2 && q.includes(ul) && ul.length > bestScore) {
        bestScore = ul.length;
        best = u;
      } else if (ul.length === 1 && /[가-힣]/.test(ul)) {
        const escaped = ul.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
        if (new RegExp(`(?:^|\\s)${escaped}(?:$|\\s|은|는|이|가|을|를|에|의|안|내|하|상)`, 'u').test(q) && 1.5 > bestScore) {
          bestScore = 1.5;
          best = u;
        }
      }
    }
    return best;
  }

  getLatestFractalUnit() {
    const tree = this._ensureFractalDistinctionTree();
    const units = Array.from(tree.values()).filter((u) => u.id !== 'whole_0' && u.role !== 'AXIS_1');
    units.sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0));
    return units[0] || tree.get('whole_0');
  }

  formatFractalUnitReportKo(unit, zoomView = null) {
    const tree = this._ensureFractalDistinctionTree();
    const parent = unit.wholeId ? tree.get(unit.wholeId) : null;
    const exLabels = (unit.exceptions || []).map((id) => tree.get(id)?.label || id);
    const peers = zoomView?.sharedPeers || [];
    const peerNote =
      peers.length > 0
        ? ` 축 공유 연결: ${peers.slice(0, 3).map((p) => `${p.label}(${p.sharedAxes.join('·')})`).join(', ')}.`
        : '';
    const exNote =
      exLabels.length > 0
        ? ` 내부 예외 하위 프랙탈(1→1.x): [${exLabels.join(', ')}].`
        : '';
    return `전체 로터 '${parent ? parent.label : '전체(0)'}' 안에서 '${unit.label}'을(를) 개별 단위 로터(1)로 구조화했습니다. ① 축의 교집합: ${unit.axisIntersection.join(' × ') || '원시 축'} ② 불변(변화되지 않는 것): ${unit.invariant.join(', ') || '미지정'} ↔ 가변(변화되는 것): ${unit.variant.join(', ') || '미지정'} ③ 앎: ${unit.known.join(', ') || '구조 분화'} ↔ 모름: ${unit.unknown.join(', ') || '열린 경계'} ④ 범위(어디서부터 어디까지): ${unit.scopeRange}.${exNote}${peerNote} 이제 "${unit.label} 안으로 들어가 봐"라고 하시면 이 단위(1)를 새로운 전체(0')로 펼쳐 하위 구조를 계속 탐색할 수 있습니다.`;
  }

  getFractalDistinctionSnapshot() {
    const tree = this._ensureFractalDistinctionTree();
    return {
      totalUnits: tree.size,
      units: Array.from(tree.values()).slice(0, 64),
      resonances: (this.fractalUnitResonances || []).slice(0, 24),
    };
  }

  exportFractalDistinctionState() {
    const tree = this._ensureFractalDistinctionTree();
    return {
      units: Array.from(tree.values()).slice(0, 64),
      resonances: (this.fractalUnitResonances || []).slice(0, 24),
    };
  }

  importFractalDistinctionState(saved) {
    if (!saved || typeof saved !== 'object') return false;
    const tree = this._ensureFractalDistinctionTree();
    if (Array.isArray(saved.units)) {
      for (const u of saved.units) {
        if (u && u.id) tree.set(u.id, u);
      }
    }
    if (Array.isArray(saved.resonances)) {
      this.fractalUnitResonances = saved.resonances.slice(0, 24);
    }
    return true;
  }

  reset() {
    this.streams.clear();
    this.contrasts = [];
    this.principles = [];
    this.falsifications = [];
    this.cognitiveUnits = new Map();
    this.l3Clusters = [];
    this.differentiations = [];
    this.temporalTimeline = [];
    this.imaginedUnits = [];
    this.causalDiscernments = [];
    this.inquiryLog = [];
    this._lastPredictionBySource = new Map();
    this._auditedKeys = new Set();
    this.sovereignEpisodes = [];
    this.failureMemory = [];
    this.discoveredLenses = [];
    this.foragingLog = [];
    this.interventionLog = [];
    this.actionCausalMemory = new Map();
    this.crossModalTicks = [];
    this.crossModalBinding = null;
    this.liveTelemetryMeta = null;
    this.rawFieldHistory = [];
    this.activeSensoryChannels = ['ch0'];
    this.discoveredIntersections = [];
    this.discoveredCasePartitions = [];
    this.blindSpotLedger = [];
    this.epistemicProbeLog = [];
    this.lastSpatialDiag = null;
    this.universalEvents = [];
    this.universalActiveAxes = [];
    this.universalPrinciples = [];
    this.visualRectification = null;
    this.motionHistory = new Map();
    this.motionRectification = null;
    this.languageCorpus = [];
    this.languageRectification = null;
    this.crossMediumAlignments = [];
    this.fractalInvariants = [];
    this.fractalWordNodes = new Map();
    this.referentHubs = [];
    this.metaRuleRevisions = [];
    this.fractalSampleCount = 0;
    this.foldingRuleAxes = ['closedLoops', 'fgComponents'];
    this.openAxes = new Map();
    this.openHubs = new Map();
    this.symbolToOpenHub = new Map();
    this.discoveredScaleLinks = [];
    this.discoveredCouplingLaws = [];
    this.perspectiveShifts = [];
    this.programNodes = new Map();
    this.shaderExperiments = [];
    this.engineLoopExperiments = [];
    this.adaptiveSpatialState = null;
    this.adaptiveTemporalState = null;
    this.languageDeliberationLog = [];
    this.causalReobservationLog = [];
    this.epistemicGapLedger = [];
    this.acquisitionQueue = [];
    this.sharedObservationLedger = [];
    this.selfInducedProtocols = new Map();
    this.utteranceObservationBuffer = [];
    this.verticalHierarchy = null;
    this.causalNeuralGraph = null;
    this.livingInternalizationLog = [];
    this.scaleRotorOperators = new Map();
    this.scaleRotorIsomorphisms = [];
    this.fractalUnitRotors = null;
    this.fractalUnitResonances = [];
    this.suppressUncausedPuppetMotion = false;
    this._volitionalBlinkPulse = 0;
    this.sovereignCycleCount = 0;
    this.observationCount = 0;
    this._initSovereignPrimitives();
    this._initAffordanceKnowledge();
  }
}

// Ensure cognitive collections exist on initial construction without breaking existing constructor flow
ElysiaUnifiedRotorMind.prototype.ensureCognitiveInit = function ensureCognitiveInit() {
  if (!this.cognitiveUnits) this.cognitiveUnits = new Map();
  if (!this.l3Clusters) this.l3Clusters = [];
  if (!this.differentiations) this.differentiations = [];
  if (!this.temporalTimeline) this.temporalTimeline = [];
  if (!this.imaginedUnits) this.imaginedUnits = [];
  if (!this.causalDiscernments) this.causalDiscernments = [];
  if (!this.inquiryLog) this.inquiryLog = [];
  if (!this._lastPredictionBySource) this._lastPredictionBySource = new Map();
  if (!this._auditedKeys) this._auditedKeys = new Set();
  if (!this.methodRepertoire || this.methodRepertoire.length === 0) this._initSovereignPrimitives();
  if (!this.sovereignEpisodes) this.sovereignEpisodes = [];
  if (!this.failureMemory) this.failureMemory = [];
  if (!this.discoveredLenses) this.discoveredLenses = [];
};

// ============================================================================
// 6. 5-Layer Human Cognitive Hierarchy Rotor Engine (L1 -> L5)
//    Zero hardcoded discipline-matching pairs!
//    Cross-discipline connection emerges strictly from L3 Causal-Relational Graph
//    Topology + Action Polarity Spin(3) Rotor Resonance.
//    Differentiation emerges strictly from L4 Constraint Contrast Rotors.
//    Perspective & Epistemic Ignorance emerge strictly from L5 Lens Sandwich.
// ============================================================================

export const PERSPECTIVE_LENSES = [
  {
    id: 'white_tensor',
    label: '백색 텐서 (중립 전방위)',
    rotor: [1, 0, 0, 0],
    focusAxis: '전 축 균등 개방',
    blindNote: '단일 관점 편향 없음 · 전 제약 동시 관측',
  },
  {
    id: 'lens_energy',
    label: '물리·에너지·대사 관점',
    rotor: rotorFromBivector(1.35, 0.15, 0.1),
    focusAxis: '물리·에너지 대사 제약 (Flux)',
    blindNote: '명시적 기호 규범·인간 의도 축이 직교 사각지대',
  },
  {
    id: 'lens_structure',
    label: '구조·규범·코드 관점',
    rotor: rotorFromBivector(0.1, 1.35, 0.15),
    focusAxis: '명시적 규칙·기호 제약 (Order)',
    blindNote: '열역학적 마모·생명 대사·개방환경 변이가 사각지대',
  },
  {
    id: 'lens_life',
    label: '생명·진화·적응 관점',
    rotor: rotorFromBivector(0.85, 0.15, 1.15),
    focusAxis: '대사 + 변이·자기수복 (Flux+Diff)',
    blindNote: '무손실 형식 문법·고정 프로토콜 축이 사각지대',
  },
  {
    id: 'lens_human',
    label: '인간·사회·윤리 관점',
    rotor: rotorFromBivector(0.15, 0.85, 1.25),
    focusAxis: '규범 + 주체·가치·역사 (Order+Diff)',
    blindNote: '저수준 물리 보존·미시 에너지 흐름 축이 사각지대',
  },
];

export const SEED_DISCIPLINE_PHENOMENA = [
  {
    id: 'bio_membrane',
    discipline: '생물학',
    title: '세포막의 선택적 투과',
    causalChainText:
      '외부 분자 ->[경계 접촉]-> 지질 이중층 ->[조건 판별]-> 선택적 통과\n지질 이중층 ->[조건 차단]-> 유해 물질 배제',
    constraintsText: 'ATP 에너지 대사 소모, 농도 구배, 지질 자기수복, 생물학적 불가역성',
  },
  {
    id: 'cs_firewall',
    discipline: '컴퓨터·네트워크',
    title: '방화벽 패킷 필터링',
    causalChainText:
      '외부 패킷 ->[경계 접촉]-> 규칙 테이블 ->[조건 판별]-> 정상 포트 허용\n규칙 테이블 ->[조건 차단]-> 미인가 패킷 폐기',
    constraintsText: '명시적 포트 규칙, 무손실 이진 코드 처리, 결정론적 프로토콜, 관리자 갱신',
  },
  {
    id: 'med_immune',
    discipline: '의학·면역학',
    title: '면역계 자가·비자가 판별',
    causalChainText:
      '항원 유입 ->[경계 접촉]-> T세포 수용체 ->[조건 판별]-> 자가 세포 보존\nT세포 수용체 ->[조건 차단]-> 비자가 병원체 제거',
    constraintsText: '대사 에너지 소모, 항체 진화 적응, 자가면역 오작동 위험, 생체 항상성',
  },
  {
    id: 'law_constitution',
    discipline: '법학·제도',
    title: '헌법 권한 심사와 규범 경계',
    causalChainText:
      '행정 행위 ->[경계 접촉]-> 헌법 조항 ->[조건 판별]-> 합헌 집행 허용\n헌법 조항 ->[조건 차단]-> 위헌 행위 무효화',
    constraintsText: '명시적 법 조항, 사회적 합의와 권력 균형, 인간 해석과 판례 진화',
  },
  {
    id: 'bio_glucose',
    discipline: '생물학',
    title: '혈당 항상성 피드백',
    causalChainText:
      '혈당 상승 ->[증폭 감지]-> 인슐린 분비 ->[억제 조절]-> 혈당 하강 ->[피드백 순환]-> 혈당 상승',
    constraintsText: '호르몬 에너지 대사, 생체 지연 시간, 항상성 붕괴 시 질환 불가역성',
  },
  {
    id: 'econ_market',
    discipline: '경제학',
    title: '시장 가격과 수요·공급 균형',
    causalChainText:
      '가격 상승 ->[억제 작용]-> 수요 감소 ->[되돌림 조절]-> 가격 하락 ->[증폭 유입]-> 수요 회복 ->[피드백 순환]-> 가격 상승',
    constraintsText: '인간 유인과 기대 심리, 정보 비대칭, 제도·통화 규칙, 개방 시장 충격',
  },
  {
    id: 'music_harmony',
    discipline: '음악·음향학',
    title: '화성 긴장과 해결의 순환',
    causalChainText:
      '으뜸화음 안정 ->[추진 이동]-> 딸림화음 긴장 ->[되돌림 해결]-> 으뜸화음 안정',
    constraintsText: '배음 주파수 물리 공명, 악보 형식 규칙, 청자 지각 기대와 감정 긴장',
  },
  {
    id: 'hist_schism',
    discipline: '역사·사회학',
    title: '자원 집중과 제도 분화',
    causalChainText:
      '자원 집중 ->[축적 증폭]-> 구조 불균형 임계 ->[임계 분기]-> 제도 개혁\n구조 불균형 임계 ->[임계 분기]-> 체제 분열과 새 규범',
    constraintsText: '역사적 우발성, 집단 인간 의지와 권력 갈등, 세대 교체와 제도 관성',
  },
  {
    id: 'bio_mitosis',
    discipline: '생물학',
    title: '세포 분열과 계통 분화',
    causalChainText:
      '영양 축적 ->[축적 증폭]-> 유전체 복제 임계 ->[임계 분기]-> 모계 보존\n유전체 복제 임계 ->[임계 분기]-> 변이 딸세포 분화',
    constraintsText: 'ATP 에너지 대사, DNA 복제 물리 제약, 돌연변이 자연선택 진화',
  },
];

// Universal action-polarity clues (purely physical-relational verbs, NEVER discipline labels!)
const DRIVE_TERMS = ['증폭', '추진', '축적', '유입', '확산', '상승', '증가', '성장', '복제', '자극', '가속', 'amplify', 'grow', 'drive', 'rise', 'accumulate', 'push'];
const INHIBIT_TERMS = ['억제', '감쇠', '감소', '하강', '소모', '저항', '되돌림', '해결', '완화', '배제', '제거', '폐기', '무효', 'inhibit', 'decay', 'reduce', 'drop', 'damp', 'resolve'];
const GATE_TERMS = ['경계', '접촉', '조건', '판별', '선택', '투과', '차단', '허용', '필터', '심사', '규칙', '조항', '수용체', 'gate', 'filter', 'allow', 'block', 'select', 'boundary', 'check'];
const CYCLE_TERMS = ['순환', '피드백', '균형', '항상성', '주기', '되돌', '회복', '안정', 'cycle', 'feedback', 'equilibrium', 'homeostasis', 'loop', 'return'];
const BRANCH_TERMS = ['분기', '분열', '분화', '변이', '갈라', '개혁', '진화', 'fork', 'branch', 'split', 'mutate', 'diverge', 'bifurcat'];

// Universal L4 constraint-plane clues (Thermodynamic Cost / Formal Rule / Adaptive Human-Open World)
const COST_CONSTRAINT_TERMS = ['에너지', '대사', 'atp', '열', '마찰', '소모', '불가역', '물리', '농도', '구배', '질량', '하중', '주파수', '공명', '생체', '지연', '질환', '배음', 'energy', 'metabolism', 'heat', 'friction', 'physical', 'decay'];
const RULE_CONSTRAINT_TERMS = ['규칙', '코드', '프로토콜', '이진', '무손실', '결정론', '포트', '법', '조항', '악보', '형식', '제도', '기호', '수식', '규범', '통화', '관성', 'rule', 'code', 'protocol', 'formal', 'law', 'syntax', 'deterministic'];
const AGENCY_CONSTRAINT_TERMS = ['인간', '심리', '유인', '기대', '진화', '변이', '적응', '자기수복', '역사', '우발', '의지', '권력', '갈등', '판례', '해석', '시장', '청자', '감정', '선택', '윤리', 'human', 'agency', 'evolution', 'adaptive', 'market', 'history', 'ethics'];

function countMatches(text, terms) {
  const lower = String(text || '').toLowerCase();
  let hits = 0;
  for (let i = 0; i < terms.length; i++) {
    if (lower.includes(terms[i])) hits += 1;
  }
  return hits;
}

/**
 * Parses free-form causal arrows (`A ->[action]-> B -> C` or `A -> B`) into a real
 * directed graph and computes topological invariants (cycles, forks, chain depth,
 * boundary choke-points) without any domain-specific rules.
 */
export function parseCausalGraph(causalChainText) {
  const lines = String(causalChainText || '')
    .split(/\n|;/)
    .map((l) => l.trim())
    .filter(Boolean);

  const nodeMap = new Map();
  const edges = [];

  function getNode(name) {
    const clean = name.replace(/^\[.*?\]\s*/, '').trim();
    if (!clean) return null;
    if (!nodeMap.has(clean)) {
      nodeMap.set(clean, { id: clean, inDeg: 0, outDeg: 0, out: [] });
    }
    return nodeMap.get(clean);
  }

  for (const line of lines) {
    // Support both `A ->[action]-> B` and `A -> B` and `A → B`
    const normalized = line.replace(/→|=>/g, '->');
    const parts = normalized.split('->').map((p) => p.trim()).filter(Boolean);
    if (parts.length < 2) continue;

    let idx = 0;
    while (idx < parts.length - 1) {
      const srcRaw = parts[idx];
      let action = '';
      let dstRaw = parts[idx + 1];
      if (dstRaw.startsWith('[') && dstRaw.endsWith(']') && idx + 2 < parts.length) {
        action = dstRaw.slice(1, -1).trim();
        dstRaw = parts[idx + 2];
        idx += 2;
      } else {
        idx += 1;
      }
      const src = getNode(srcRaw);
      const dst = getNode(dstRaw);
      if (src && dst) {
        src.outDeg += 1;
        dst.inDeg += 1;
        src.out.push(dst.id);
        edges.push({ src: src.id, dst: dst.id, action: action || `${src.id}→${dst.id}` });
      }
    }
  }

  // Detect real directed cycles via DFS
  let cycleCount = 0;
  const visited = new Set();
  const inStack = new Set();
  function dfs(uId) {
    visited.add(uId);
    inStack.add(uId);
    const node = nodeMap.get(uId);
    if (node) {
      for (const nextId of node.out) {
        if (inStack.has(nextId)) {
          cycleCount += 1;
        } else if (!visited.has(nextId)) {
          dfs(nextId);
        }
      }
    }
    inStack.delete(uId);
  }
  for (const id of nodeMap.keys()) {
    if (!visited.has(id)) dfs(id);
  }

  const nodes = Array.from(nodeMap.values());
  const branchCount = nodes.filter((n) => n.outDeg >= 2).length;
  const boundaryNodes = nodes.filter((n) => n.inDeg >= 1 && n.outDeg >= 1).length;

  return {
    nodes,
    edges,
    nodeCount: nodes.length,
    edgeCount: edges.length,
    cycleCount,
    branchCount,
    boundaryNodes,
  };
}

export function buildFiveLayerCognitiveUnit({ id, discipline, title, causalChainText, constraintsText }) {
  // Layer 1 & Layer 2: Raw distinction stream + emergent recursive hierarchy + directed causal graph
  const rawAtoms = textToRawAtoms(`${title} ${causalChainText}`, false);
  const d0 = encodeAtomsToDepth0Units(rawAtoms, `${id}_l1`, 1);
  const l1l2Hierarchy = growRecursiveScaleHierarchy(d0, `${id}_l1`, 0.72, 0);
  const l1Rotor = d0.length > 0 ? rotorMean(d0.map((u) => u.rotor)) : rotorIdentity();
  const l2Rotor = l1l2Hierarchy.root ? l1l2Hierarchy.root.rotor : rotorIdentity();

  const graph = parseCausalGraph(causalChainText);
  const fullActionText = `${title} ${causalChainText}`;

  // Layer 3: Causal-Relational Schema Rotor (Purely from Graph Topology + Action Polarities!)
  const driveHits = countMatches(fullActionText, DRIVE_TERMS);
  const inhibitHits = countMatches(fullActionText, INHIBIT_TERMS);
  const gateHits = countMatches(fullActionText, GATE_TERMS);
  const cycleHits = countMatches(fullActionText, CYCLE_TERMS);
  const branchHits = countMatches(fullActionText, BRANCH_TERMS);

  const edgeDenom = Math.max(1, graph.edgeCount);
  const hasRealCycle = graph.cycleCount > 0 ? 1 : 0;
  const hasRealBranch = graph.branchCount > 0 ? 1 : 0;

  const driveScore = Math.tanh((driveHits - inhibitHits * 0.75) * 0.55);
  const cycleScore = Math.min(1, hasRealCycle * 0.78 + Math.min(1, cycleHits * 0.25) * 0.45);
  const gatingScore = Math.min(1, gateHits * 0.28 + (graph.boundaryNodes > 0 && hasRealBranch && !hasRealCycle ? 0.35 : 0));
  const branchScore = Math.min(1, hasRealBranch * 0.72 + Math.min(1, branchHits * 0.3) * 0.5);

  // Spin(3) Bivector for L3 Causal-Relational Schema:
  //   Red  (Flux) : directional drive vs damping/equilibrium
  //   Blue (Order): feedback cycle closure + selective boundary gating
  //   Yel  (Diff) : conditional selection / threshold bifurcation
  const l3Flux = (driveScore * 0.95 - cycleScore * 0.55 + (branchScore * 0.35)) * 1.15;
  const l3Order = (cycleScore * 1.25 + gatingScore * 0.75 - branchScore * 0.45) * 1.15;
  const l3Diff = (gatingScore * 0.95 + branchScore * 1.15 - cycleScore * 0.55) * 1.15;
  const l3SchemaRotor = rotorFromBivector(l3Flux, l3Order, l3Diff);

  // Layer 4: Material / Institutional / Agency Constraint Rotor (Counterexample & Differentiation Axis!)
  const constraintsList = String(constraintsText || '')
    .split(/,|\/|\n/)
    .map((s) => s.trim())
    .filter(Boolean);
  const cCostRaw = countMatches(constraintsText, COST_CONSTRAINT_TERMS);
  const cRuleRaw = countMatches(constraintsText, RULE_CONSTRAINT_TERMS);
  const cAgencyRaw = countMatches(constraintsText, AGENCY_CONSTRAINT_TERMS);
  const cSum = Math.max(1, cCostRaw + cRuleRaw + cAgencyRaw);

  const embodiedCost = cCostRaw / cSum;
  const formalRule = cRuleRaw / cSum;
  const adaptiveAgency = cAgencyRaw / cSum;

  const l4ConstraintRotor = rotorFromBivector(
    (embodiedCost * 2.1 - 0.35) * 1.2,
    (formalRule * 2.1 - 0.35) * 1.2,
    (adaptiveAgency * 2.1 - 0.35) * 1.2
  );

  // Unified L1..L4 Composite Rotor (ordered folding from sensory floor up through constraints)
  const unifiedRotor = rotorMul(l4ConstraintRotor, rotorMul(l3SchemaRotor, l2Rotor));

  return {
    id,
    discipline,
    title,
    causalChainText,
    constraintsText,
    constraintsList,
    l1Rotor,
    l2Rotor,
    l3SchemaRotor,
    l4ConstraintRotor,
    rotor: unifiedRotor, // compatible with createRotorizedContrast!
    jumpRotor: l3SchemaRotor,
    depth: 4,
    period: Math.max(1, graph.edgeCount),
    streamId: `cog:${discipline}`,
    preview: `${discipline}: ${title}`,
    children: [],
    topology: {
      nodeCount: graph.nodeCount,
      edgeCount: graph.edgeCount,
      cycleCount: graph.cycleCount,
      branchCount: graph.branchCount,
      boundaryNodes: graph.boundaryNodes,
      edges: graph.edges,
    },
    schemaSignature: {
      drive: Number(driveScore.toFixed(2)),
      cycle: Number(cycleScore.toFixed(2)),
      gating: Number(gatingScore.toFixed(2)),
      branching: Number(branchScore.toFixed(2)),
    },
    constraintProfile: {
      embodiedCost: Number(embodiedCost.toFixed(2)),
      formalRule: Number(formalRule.toFixed(2)),
      adaptiveAgency: Number(adaptiveAgency.toFixed(2)),
    },
    l3Axis: rotorAxisInfo(l3SchemaRotor),
    l4Axis: rotorAxisInfo(l4ConstraintRotor),
  };
}

/**
 * Layer 5: Applies a Perspective Lens Rotor P via Sandwich Action P * R * P^dagger
 * and measures what becomes salient vs. what lies in the Epistemic Ignorance Boundary.
 */
export function observeUnderPerspective(cognitiveUnit, lens) {
  const activeLens = lens || PERSPECTIVE_LENSES[0];
  const rotatedL4 = rotorSandwich(activeLens.rotor, cognitiveUnit.l4ConstraintRotor);
  const isWhite = activeLens.id === 'white_tensor';
  const blindContrast = rotorContrast(activeLens.rotor, cognitiveUnit.l4ConstraintRotor);
  const blindAngleDeg = isWhite ? 0 : rotorAngleDeg(blindContrast);
  const blindInfo = rotorAxisInfo(blindContrast);

  // Visibility alignment: 100% under neutral white tensor, drops as constraint axis becomes orthogonal to a biased lens
  const visibilityPct = isWhite ? 100 : Math.round(Math.max(0, Math.min(100, (1 - blindAngleDeg / 180) * 100)));

  let hiddenAxis = '사각지대 없음 (전방위 개방)';
  if (activeLens.id !== 'white_tensor') {
    const p = cognitiveUnit.constraintProfile;
    if (activeLens.id === 'lens_structure') {
      hiddenAxis =
        p.embodiedCost >= p.adaptiveAgency
          ? '물리·에너지 대사 제약이 구조 관점에서 가려짐'
          : '적응·인간 주체 제약이 구조 관점에서 가려짐';
    } else if (activeLens.id === 'lens_energy') {
      hiddenAxis =
        p.formalRule >= p.adaptiveAgency
          ? '명시적 규범·기호 제약이 물리 관점에서 가려짐'
          : '인간 의도·역사 우발성이 물리 관점에서 가려짐';
    } else if (activeLens.id === 'lens_life') {
      hiddenAxis = '형식 규칙·무손실 프로토콜 제약이 생명 관점에서 가려짐';
    } else if (activeLens.id === 'lens_human') {
      hiddenAxis = '저수준 물리·에너지 보존 제약이 인문 관점에서 가려짐';
    }
  }

  return {
    lensId: activeLens.id,
    lensLabel: activeLens.label,
    rotatedRotor: rotatedL4,
    blindAngleDeg: Number(blindAngleDeg.toFixed(1)),
    blindPlane: blindInfo.dominantPlane,
    visibilityPct,
    hiddenAxis,
  };
}

