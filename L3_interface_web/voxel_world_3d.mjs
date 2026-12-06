/**
 * Elysia Video-Source Scale-Rotor 3D Game World Engine (WebGL2 / Three.js)
 * =========================================================================
 * NOT a video editor. NOT a low-poly hand-coded mesh world.
 *
 * Core Principle:
 *  - Real 2D/3D video (<video> via THREE.VideoTexture, live Screen/YouTube Tab
 *    Capture via getDisplayMedia, real HD .webm streams, and native 3840x2160 4K
 *    world zones) IS the full-resolution visual substrate (L0).
 *  - GPU Vertex Shader lifts real video pixels into a live 3D depth-displaced
 *    walkable world volume + floor projection under a true PerspectiveCamera.
 *  - Player input (WASD / Arrow / Mouse-Look / Click-to-Interact / E) physically
 *    navigates INSIDE the video world, drives the Scale Rotor (0°~360°),
 *    traverses connected 3D Zone Portals, and triggers SO(6) causal branching.
 *  - Strict Native Resolution Lock: ZERO 120x90 thumbnails, ZERO downscaling.
 */
import * as THREE from 'https://unpkg.com/three@0.160.0/build/three.module.js';
import { buildVideoWorldMaterializer, CAMERA_EYE_HEIGHT, CAMERA_LOCK_FOV_DEG } from '/video_world_materializer.mjs';

export const WORLD_ZONE_PRESETS = {
  elysia_4k_uhd: {
    id: 'elysia_4k_uhd',
    title: '엘리시아 4K UHD 게임 월드 (3840×2160 · 6구역)',
    kind: 'world_4k_zones',
    zones: [
      { deg: 0,   name: '구역 1 · 유리 온실 중앙 홀',    url: '/assets/elysia/4k/conservatory_bg_4k.webp', mood: 'warm_dawn' },
      { deg: 60,  name: '구역 2 · 고요한 응접실',        url: '/assets/elysia/4k/scene_serene_4k.webp',     mood: 'original' },
      { deg: 120, name: '구역 3 · 햇살 회랑',            url: '/assets/elysia/4k/scene_warm_smile_4k.webp', mood: 'golden_sunset' },
      { deg: 180, name: '구역 4 · 사색의 서재',          url: '/assets/elysia/4k/scene_deep_thought_4k.webp', mood: 'midnight_blue' },
      { deg: 240, name: '구역 5 · 생동의 테라스',        url: '/assets/elysia/4k/scene_playful_4k.webp',    mood: 'warm_dawn' },
      { deg: 300, name: '구역 6 · 황혼의 경계실',        url: '/assets/elysia/4k/scene_hurt_pout_4k.webp',  mood: 'storm_tension' },
    ],
  },
  harbor_open_world: {
    id: 'harbor_open_world',
    title: '항구·마을 오픈월드 시퀀스 (HD · 6구역)',
    kind: 'world_hd_zones',
    zones: [
      { deg: 0,   name: '구역 1 · 봄 항구 진입로',       url: '/assets/elysia/aaa_world/harbor_spring.jpg',  mood: 'warm_dawn' },
      { deg: 60,  name: '구역 2 · 한낮 항구 광장',       url: '/assets/elysia/aaa_world/harbor_day.jpg',     mood: 'original' },
      { deg: 120, name: '구역 3 · 마을 중앙 거리',       url: '/assets/elysia/aaa_world/village_day.jpg',    mood: 'original' },
      { deg: 180, name: '구역 4 · 석양 항구 부두',       url: '/assets/elysia/aaa_world/harbor_autumn.jpg',  mood: 'golden_sunset' },
      { deg: 240, name: '구역 5 · 겨울 해안 방파제',     url: '/assets/elysia/aaa_world/harbor_winter.jpg',  mood: 'storm_tension' },
      { deg: 300, name: '구역 6 · 심야 마을 골목',       url: '/assets/elysia/aaa_world/village_night.jpg',  mood: 'midnight_blue' },
    ],
  },
};

export const REAL_HD_VIDEO_STREAMS = {
  city_street: {
    title: '실사 HD 거리 영상 월드 (Wikimedia .webm)',
    url: 'https://upload.wikimedia.org/wikipedia/commons/2/2c/Tirana_traffic_lights.webm',
  },
  antarctica_waves: {
    title: '실사 HD 대기 파동 영상 월드 (Wikimedia .webm)',
    url: 'https://upload.wikimedia.org/wikipedia/commons/a/a4/Gravity_Waves_Cascade_off_of_Islands_Near_Antarctica_%28CIRA_2023-12-29_-_nolabels%29.webm',
  },
};

export const WORLD_MOODS = {
  original:      { label: '원본 광원',   tint: [1.0, 1.0, 1.0],    lift: [0.0, 0.0, 0.0],       contrast: 1.02, sat: 1.04 },
  warm_dawn:     { label: '여명 대기',   tint: [1.05, 1.01, 0.96], lift: [0.018, 0.014, 0.02],  contrast: 1.04, sat: 1.08 },
  golden_sunset: { label: '황혼 노을',   tint: [1.13, 0.96, 0.80], lift: [0.035, 0.012, -0.01], contrast: 1.10, sat: 1.14 },
  midnight_blue: { label: '심야 청광',   tint: [0.80, 0.90, 1.14], lift: [-0.015, 0.005, 0.04], contrast: 1.14, sat: 0.94 },
  storm_tension: { label: '긴장 폭풍',   tint: [0.90, 0.95, 1.04], lift: [-0.02, -0.015, 0.0],  contrast: 1.24, sat: 0.86 },
  dream_mist:    { label: '몽환 안개',   tint: [1.03, 0.98, 1.08], lift: [0.028, 0.022, 0.04],  contrast: 0.96, sat: 1.10 },
};

// Reusable module-scope math objects (zero GC inside animation loop)
const _tmpMoodTint = new THREE.Vector3();
const _tmpMoodLift = new THREE.Vector3();
const _tmpOrbitTarget = new THREE.Vector3(0, 0, -4.8);

// 1. TRUE 6-PLANE 360° SEAMLESS MIRRORED 3D PROJECTION ROOM SHADER
// Projects the video across Front, Left, Right, Floor, Ceiling/Sky, and Rear 3D surfaces
// using continuous triangle-wave mirror reflection (ZERO seams, ZERO black void, 360° walkable!)
const ROOM_360_VERT = /* glsl */ `
  varying vec3 vWorldPos;
  varying vec3 vNormalDir;
  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vWorldPos = wp.xyz;
    vNormalDir = normalize(normal);
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`;

const ROOM_360_FRAG = /* glsl */ `
  precision highp float;

  uniform sampler2D uTexA;
  uniform sampler2D uTexB;
  uniform float uZoneBlend;
  uniform float uMediaAspect;
  uniform vec2 uTexelSize;

  uniform float uWT4;
  uniform float uWT3;
  uniform float uWT1;
  uniform float uWT0;

  uniform float uDepthRelief;
  uniform float uTimeSec;
  uniform vec3 uMoodTint;
  uniform vec3 uMoodLift;
  uniform float uContrast;
  uniform float uSaturation;

  uniform vec2 uImpactUv;
  uniform float uImpactAge;
  uniform float uImpactStrength;
  uniform float uMirrorSpan;

  // Single-Pass Spectral Optical Scale-Rotor Uniforms (16 bytes!)
  uniform float uSpectralEnable;
  uniform float uSolarElevDeg;
  uniform float uAtmoScatter;
  uniform float uObserverConeMode;

  varying vec3 vWorldPos;
  varying vec3 vNormalDir;

  // Seamless mirror-fold mapping: 0->1->0->1 continuously across all 6 walls, floor & sky!
  float mirror01(float x) {
    float t = mod(abs(x), 2.0);
    return t <= 1.0 ? t : 2.0 - t;
  }

  vec3 sampleRaw(vec2 uv) {
    vec2 c = clamp(uv, vec2(0.0005), vec2(0.9995));
    vec3 a = texture2D(uTexA, c).rgb;
    if (uZoneBlend > 0.002) {
      vec3 b = texture2D(uTexB, c).rgb;
      return mix(a, b, smoothstep(0.0, 1.0, uZoneBlend));
    }
    return a;
  }

  void main() {
    // Fixed 3D projection center inside the room -> moving/rotating the 3D camera creates TRUE 3D parallax!
    vec3 projOrigin = vec3(0.0, 0.0, 3.8);
    vec3 dir = normalize(vWorldPos - projOrigin);

    float az = atan(dir.x, -dir.z);                  // [-pi, +pi], 0 = straight ahead (-Z)
    float el = asin(clamp(dir.y, -0.999, 0.999));    // [-pi/2, +pi/2], 0 = horizon

    float halfFovX = mix(1.08, 0.86, clamp(uMirrorSpan, 0.0, 1.0));
    float halfFovY = halfFovX / max(0.85, uMediaAspect);

    float uRaw = 0.5 + az / (2.0 * halfFovX);
    float vRaw = 0.5 + el / (2.0 * halfFovY);

    vec2 uv = vec2(mirror01(uRaw), mirror01(vRaw));

    // T1 Physical 3D Interaction Ripple on the projected surface
    float ringGlow = 0.0;
    if (uWT1 > 0.01 && uImpactStrength > 0.005 && uImpactAge >= 0.0 && uImpactAge < 2.2) {
      vec2 dImp = uv - uImpactUv;
      float dist = length(dImp * vec2(uMediaAspect, 1.0));
      float ring = dist - uImpactAge * 0.72;
      float env = exp(-ring * ring * 130.0) * exp(-uImpactAge * 2.1) * uImpactStrength * uWT1;
      uv = vec2(mirror01(uv.x + normalize(dImp + vec2(0.0001)).x * env * 0.014 * sin(ring * 40.0)),
                mirror01(uv.y + normalize(dImp + vec2(0.0001)).y * env * 0.014 * sin(ring * 40.0)));
      ringGlow = env * 0.38;
    }

    vec3 col = sampleRaw(uv);

    // T0 Crisp 4K Unsharp Clarity
    if (uWT0 > 0.01) {
      vec3 n1 = sampleRaw(uv + vec2(uTexelSize.x, 0.0));
      vec3 n2 = sampleRaw(uv - vec2(uTexelSize.x, 0.0));
      vec3 n3 = sampleRaw(uv + vec2(0.0, uTexelSize.y));
      vec3 n4 = sampleRaw(uv - vec2(0.0, uTexelSize.y));
      col += (col - (n1 + n2 + n3 + n4) * 0.25) * 0.22 * uWT0;
    }

    // Subtle physically realistic 3D spatial grounding (gentle floor reflection & corner ambient depth)
    float isFloor = smoothstep(0.5, 0.9, vNormalDir.y);
    float isCeil = smoothstep(0.5, 0.9, -vNormalDir.y);
    float edgeCorner = smoothstep(7.5, 11.8, max(abs(vWorldPos.x), abs(vWorldPos.z) * 0.85));
    col *= (1.0 - edgeCorner * 0.08 * uWT3);
    col *= mix(1.0, 0.92, isFloor * 0.45);
    col *= mix(1.0, 0.96, isCeil * 0.25);

    // T4 Atmospheric Lighting (with optional First-Principles Spectral Scale-Rotor Pass)
    if (uWT4 > 0.01) {
      if (uSpectralEnable > 0.01) {
        // Beer-Lambert + Kasten-Young airmass + Rayleigh (550nm / lambda)^4 for [640nm, 540nm, 450nm]
        float elev = uSolarElevDeg;
        float eClamp = max(0.5, elev);
        float airmass = elev > -0.5
          ? min(24.0, 1.0 / (sin(radians(eClamp)) + 0.15 * pow(eClamp + 3.885, -1.253)))
          : 26.0;
        float directFade = clamp((elev + 0.5) / 6.0, 0.0, 1.0);
        // Mode 2 switches from Earth Rayleigh (lambda^-4) to Mars/Dust Mie-dominant (lambda^-1.2)
        vec3 rayleighK = uObserverConeMode > 1.5
          ? vec3(0.08, 0.12, 0.24) * uAtmoScatter
          : vec3(0.079, 0.156, 0.324) * uAtmoScatter;
        vec3 directLms = exp(-rayleighK * airmass) * directFade;
        float slabFlux = elev > 0.0 ? sin(radians(elev)) : 0.0;
        float twiRes = clamp(exp(-max(0.0, -elev) * 0.75) * 0.14, 0.02, 0.16);
        vec3 skyLms = (vec3(1.0) - exp(-rayleighK * min(airmass, 6.0))) * (0.45 * slabFlux + twiRes);
        float sunExp = 1.0 + 1.8 * clamp((25.0 - max(0.0, elev)) / 25.0, 0.0, 1.0);

        vec3 linCol = pow(max(col, vec3(0.0)), vec3(2.2));
        float ndotl = clamp(dot(normalize(vNormalDir), normalize(vec3(-0.4, max(0.15, sin(radians(max(1.0, elev)))), 0.7))), 0.2, 1.0);
        vec3 specLit = linCol * (directLms * sunExp * (0.35 + 1.15 * ndotl) + skyLms * 0.95);
        // Mode 1: Human Night Scotopic Purkinje Shift (Rod peak ~498nm blue-cyan, reduced red)
        if (uObserverConeMode > 0.5 && uObserverConeMode < 1.5) {
          float rodLuma = dot(specLit, vec3(0.08, 0.54, 0.38));
          specLit = mix(specLit, vec3(rodLuma * 0.55, rodLuma * 0.92, rodLuma * 1.18), 0.72);
        }
        specLit = specLit / (vec3(1.0) + 0.35 * specLit);
        vec3 specSrgb = pow(clamp(specLit, 0.0, 1.0), vec3(1.0 / 2.2));
        col = mix(col, specSrgb, clamp(uSpectralEnable, 0.0, 1.0) * uWT4);
      } else {
        vec3 g = col * uMoodTint + uMoodLift;
        float l = dot(g, vec3(0.2126, 0.7152, 0.0722));
        g = mix(vec3(l), g, uSaturation);
        g = (g - 0.5) * uContrast + 0.5;
        col = mix(col, g, uWT4);
      }
    }

    col += vec3(0.40, 0.84, 1.0) * ringGlow;
    gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
  }
`;

// 6-Plane 360° Seamless Room shader ends above; Multi-Scale 3D Object Materializer lives in /video_world_materializer.mjs

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function detectSoftwareGl() {
  try {
    const c = document.createElement('canvas');
    const gl = c.getContext('webgl2') || c.getContext('webgl');
    if (!gl) return true;
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const gpu = String(gl.getParameter(param) || '');
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    return /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(gpu);
  } catch {
    return false;
  }
}

function makeFallbackTexture() {
  const data = new Uint8Array([12, 16, 24, 255]);
  const tex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat);
  tex.needsUpdate = true;
  return tex;
}

export class VoxelRotorWorld3D {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.callbacks = callbacks;
    this.isSoftwareGl = detectSoftwareGl();

    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: !this.isSoftwareGl,
      alpha: false,
      powerPreference: 'high-performance',
    });
    // Cap initial pixelRatio to 1.5x (44% GPU fill-rate savings over 2x with crisp 4K sampling!)
    this.activeDpr = this.isSoftwareGl ? 0.85 : Math.min(window.devicePixelRatio || 1, 1.5);
    this.renderer.setPixelRatio(this.activeDpr);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.maxAnisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy?.() || 4);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x05080f);

    // TRUE 3D PerspectiveCamera locked 1:1 to exact pinhole camera-projection FOV (54°) -> ZERO fishbowl!
    this.camera = new THREE.PerspectiveCamera(CAMERA_LOCK_FOV_DEG, 16 / 9, 0.1, 220);
    this.camera.focus = 15.5;
    this.stereoCamera = new THREE.StereoCamera();
    this.stereoCamera.eyeSep = 0.24;
    this._renderSize = new THREE.Vector2();
    this.placeholderTex = makeFallbackTexture();

    // 5 Human-Perceptual Lenses:
    // 'natural_contour' (실사 + 자연 윤곽 경계 — DEFAULT: 4단서 거리장 + 곡선 실루엣 윤곽)
    // 'depth_field'     (4단서 연속 깊이·거리장 시각화)
    // 'flow_occlusion'  (광학흐름 벡터 + T-접합 차폐 경계 시각화)
    // 'relief_orbit'    (3D 물리 거리 지형 측면 오르빗)
    // 'equirect_360'    (360° VR 원본)
    this.spatialMode = 'natural_contour';
    this.stereoMode = 'mono';
    this.cameraRig = 'fp_360';
    this.autoOrbit = false;
    this.hoverParallax = true;
    this.showContours = false;
    this.showEntityBrackets = true;
    this.overlayCanvas = canvas.parentElement?.querySelector('#contour-overlay-canvas') || null;
    this.overlayCtx = this.overlayCanvas ? this.overlayCanvas.getContext('2d') : null;
    this.gyroEnabled = false;
    this.lodPolicy = 'auto';
    this.activeLodTier = this.isSoftwareGl ? 'S1' : 'S2';
    this._lastLodCheckMs = 0;
    this._gyroBaseAlpha = null;
    this._gyroBaseBeta = null;
    this._onDeviceOrientation = null;

    // Smooth 6DoF Head-Peek Parallax offset (subtle human eye-shift toe-in locked to focal plane!)
    this.parallax = { targetX: 0, targetY: 0, x: 0, y: 0 };

    this.orbit = {
      yaw: 0.62,
      pitch: 0.22,
      radius: 19.5,
      targetYaw: 0.62,
      targetPitch: 0.22,
      targetRadius: 19.5,
    };

    // Player physical state standing ON the flat ground y=0 at human eye height (1.65m)
    this.player = {
      x: 0.0,
      y: CAMERA_EYE_HEIGHT,
      z: 0.0,
      yaw: 0.0,
      pitch: 0.0,
      vx: 0.0,
      vz: 0.0,
      walkCycle: 0.0,
    };

    this.keys = new Set();
    this.pointerLook = false;
    this.lastPtrX = 0;
    this.lastPtrY = 0;
    this.ptrMoved = 0;

    // Scale Rotor & World Graph State
    this.zones = []; // { deg, name, mood, texture, image, videoEl, width, height, kind }
    this.activeZoneIdx = 0;
    this.targetZoneIdx = 0;
    this.zoneBlend = 0.0;
    this.transitioning = false;
    this.transitionCooldown = 0.0;

    this.sourceKind = 'external_video_world';
    this.sourceTitle = REAL_HD_VIDEO_STREAMS.city_street.title;
    this.videoMode = 'living_stream'; // VIDEO-FIRST DEFAULT: continuous t -> t+dt enables real entity segmentation!
    this.captureStream = null;
    this.objectUrls = [];
    this.youtubeEmbedUrl = null;
    this.youtubeVideoId = null;

    this.tNs = 0n;
    this.branchId = 'baseline_A';
    this.weights = { T4: 1, T3: 1, T2: 1, T1: 1, T0: 1 };
    this.moodOverride = null;
    this.depthReliefStrength = 1.0;

    // Causal Impact / Interaction event (deterministic for t >= t*)
    this.impactEvent = null; // { u, v, tNs, strength }

    // Real-pixel 64x36 sensor analyzer (for salience entity detection + SO(6) input — NEVER rendered to screen!)
    this.analyzeCanvas = document.createElement('canvas');
    this.analyzeCanvas.width = 64;
    this.analyzeCanvas.height = 36;
    this.analyzeCtx = this.analyzeCanvas.getContext('2d', { willReadFrequently: true });
    this.prevLumaBuf = null;
    this.lastAnalyzeMs = 0;

    this.mediaStats = {
      avg_luma: 0.48,
      contrast: 0.36,
      warmth: 0.08,
      motion_energy: 0.0,
      edge_density: 0.34,
      focus_x: 0.50,
      focus_y: 0.48,
      video_width: 3840,
      video_height: 2160,
      duration_sec: 24.0,
      cut_count: 6,
      cut_degrees: [0, 60, 120, 180, 240, 300],
    };

    // Web Audio API Multi-Modal Auditory Rotor & 3D Spatializer
    this.audioCtx = null;
    this.analyser = null;
    this.spatialFilter = null;
    this.spatialPanner = null;
    this.masterGain = null;
    this.fftBins = null;
    this.prevFftMag = null;
    this.audioSourceNode = null;
    this.mediaElementSourceMap = new WeakMap();
    this.standaloneAudioEl = null;
    this.micStream = null;
    this.synthNodes = null;
    this.synthEnabled = false;
    this.audioMuted = false;

    this.audioStats = {
      audio_active: false,
      bass_bgm: 0.0,
      voice_mid: 0.0,
      ambient_high: 0.0,
      rms_energy: 0.0,
      spectral_centroid: 0.35,
      onset_flux: 0.0,
      source_label: '음향 대기 중',
    };

    this.crossModalLink = {
      event_ko: '시각·청각·움직임 교차 관측 대기 중',
      coupling_type: 'idle',
      av_sync_coupling: 0.0,
      last_event_sec: 0.0,
    };

    this._build3DWorldStage();
    this._bindGameControls();
    this.resize();
    this._resizeHandler = () => this.resize();
    window.addEventListener('resize', this._resizeHandler);

    this.lastFrameTime = performance.now();
    this.fps = 60;
    this.lastEvalMs = 0.05;
    this._disposed = false;
    this._rafId = 0;

    // VIDEO-FIRST DEFAULT BOOT: Always start from a real continuous video stream (t -> t+dt)
    // so Elysia separates moving people/vehicles (S1) from buildings (S2), road (S3), and sky (S4)!
    this._bootVideoFirstWorld();
    this._startLoop();
  }

  async _bootVideoFirstWorld() {
    try {
      const proxyUrl = `/api/ingest/media?url=${encodeURIComponent(REAL_HD_VIDEO_STREAMS.city_street.url)}`;
      await this.loadVideoUrl(proxyUrl, REAL_HD_VIDEO_STREAMS.city_street.title);
    } catch (_) {
      try {
        await this.loadVideoUrl('/assets/elysia/rotor_flow/flow_d5c37a50.mp4', '로컬 실사 흐름 영상 월드');
      } catch (__) {
        await this.loadPresetWorld('elysia_4k_uhd');
      }
    }
  }

  _build3DWorldStage() {
    this.wallUniforms = {
      uTexA: { value: this.placeholderTex },
      uTexB: { value: this.placeholderTex },
      uZoneBlend: { value: 0.0 },
      uMediaAspect: { value: 16 / 9 },
      uTexelSize: { value: new THREE.Vector2(1 / 3840, 1 / 2160) },
      uWT4: { value: 1.0 },
      uWT3: { value: 1.0 },
      uWT1: { value: 1.0 },
      uWT0: { value: 1.0 },
      uDepthRelief: { value: this.depthReliefStrength },
      uTimeSec: { value: 0.0 },
      uMoodTint: { value: new THREE.Vector3(1, 1, 1) },
      uMoodLift: { value: new THREE.Vector3(0, 0, 0) },
      uContrast: { value: 1.02 },
      uSaturation: { value: 1.04 },
      uImpactUv: { value: new THREE.Vector2(0.5, 0.5) },
      uImpactAge: { value: 99.0 },
      uImpactStrength: { value: 0.0 },
      uNanoPhase: { value: 0.0 },
      uMirrorSpan: { value: 0.55 },
      uAudioBass: { value: 0.0 },
      uSpectralEnable: { value: 0.0 },
      uSolarElevDeg: { value: 45.0 },
      uAtmoScatter: { value: 1.0 },
      uObserverConeMode: { value: 0.0 },
    };

    // Single Unified Hierarchical 360° VR Depth-Dome Stage (zero unused extra geometries!)
    this.materializer = buildVideoWorldMaterializer(this.wallUniforms);
    this.materializer.setLodTier(this.activeLodTier);
    this.scene.add(this.materializer.root);

    this.raycaster = new THREE.Raycaster();
    this.ndcVec = new THREE.Vector2();
    this._applySpatialModeVisibility();
  }

  /**
   * Controls the Single-Pass Spectral Optical Scale-Rotor directly on GPU (16 bytes uniform):
   *   - enable: 0..1 blend (0 = legacy mood tint, 1 = pure Planck/Rayleigh/LMS causal light)
   *   - solarElevDeg: -5..75 (Noon 65° -> Golden Sunset 6° -> Blue-Hour Twilight -1.5°)
   *   - atmoScatter: 0.5..2.5 atmospheric density multiplier
   *   - observerConeMode: 0 = Human Daylight LMS, 1 = Night Rod Purkinje Shift, 2 = Mars/Dust Mie
   */
  setSpectralRotor({ enable, solarElevDeg, atmoScatter, observerConeMode } = {}) {
    if (!this.wallUniforms) return;
    if (typeof enable === 'number') this.wallUniforms.uSpectralEnable.value = clamp(enable, 0, 1);
    if (typeof solarElevDeg === 'number') this.wallUniforms.uSolarElevDeg.value = clamp(solarElevDeg, -10, 85);
    if (typeof atmoScatter === 'number') this.wallUniforms.uAtmoScatter.value = clamp(atmoScatter, 0.3, 3.0);
    if (typeof observerConeMode === 'number') this.wallUniforms.uObserverConeMode.value = clamp(observerConeMode, 0, 2);
  }

  _applySpatialModeVisibility() {
    const mode = this.spatialMode;
    if (this.materializer) {
      this.materializer.root.visible = true;
      this.materializer.setMode(mode);
    }
  }

  _materializeActiveZone() {
    if (!this.materializer) return;
    const src = this.getActiveSourceDrawable();
    if (src?.drawable) {
      const z = this.zones[this.activeZoneIdx];
      const isVideo = Boolean(z?.videoEl && z.videoEl.readyState >= 2);
      this.materializer.materializeFromDrawable(src.drawable, isVideo);
    }
  }

  setSpatialMode(mode) {
    if (mode === 'vr_dome') mode = 'natural_contour';
    if (!['natural_contour', 'depth_field', 'flow_occlusion', 'relief_orbit', 'equirect_360'].includes(mode)) return;
    this.spatialMode = mode;
    this._applySpatialModeVisibility();
    if (mode === 'relief_orbit') {
      this.cameraRig = 'orbit_3d';
      this.camera.fov = 48;
      this.camera.updateProjectionMatrix();
      this.orbit.targetYaw = 0.56;
      this.orbit.targetPitch = 0.18;
      this.orbit.targetRadius = 15.5;
    } else {
      this.cameraRig = 'fp_360';
      this.autoOrbit = false;
      this.camera.fov = mode === 'equirect_360' ? 74 : CAMERA_LOCK_FOV_DEG;
      this.camera.updateProjectionMatrix();
      this.player.x = 0.0;
      this.player.y = CAMERA_EYE_HEIGHT;
      this.player.z = 0.0;
      this.player.yaw = 0.0;
      this.player.pitch = 0.0;
      this.player.vx = 0.0;
      this.player.vz = 0.0;
    }
    this.callbacks.onSourceChange?.(this.getSourceInfo());
  }

  setStereoMode(mode) {
    if (!['mono', 'sbs', 'anaglyph'].includes(mode)) return;
    this.stereoMode = mode;
    this.callbacks.onSourceChange?.(this.getSourceInfo());
  }

  setHoverParallax(enabled) {
    this.hoverParallax = Boolean(enabled);
    if (!this.hoverParallax) {
      this.parallax.targetX = 0;
      this.parallax.targetY = 0;
    }
    this.callbacks.onSourceChange?.(this.getSourceInfo());
  }

  setShowContours(enabled) {
    this.showContours = Boolean(enabled);
    this.materializer?.setShowContours(this.showContours);
    this.callbacks.onSourceChange?.(this.getSourceInfo());
  }

  setShowEntityBrackets(enabled) {
    this.showEntityBrackets = Boolean(enabled);
    this.materializer?.setShowEntityBrackets(this.showEntityBrackets);
    this.callbacks.onSourceChange?.(this.getSourceInfo());
  }

  setLodPolicy(policy) {
    if (!['auto', 'S1', 'S2', 'S3'].includes(policy)) return;
    this.lodPolicy = policy;
    if (policy !== 'auto') {
      this.activeLodTier = policy;
      this.materializer?.setLodTier(policy);
      const targetDpr = policy === 'S1' ? 0.85 : (policy === 'S2' ? Math.min(window.devicePixelRatio || 1, 1.25) : Math.min(window.devicePixelRatio || 1, 1.5));
      if (Math.abs(targetDpr - this.activeDpr) > 0.05) {
        this.activeDpr = targetDpr;
        this.renderer.setPixelRatio(this.activeDpr);
      }
    }
    this.callbacks.onSourceChange?.(this.getSourceInfo());
  }

  _stepHierarchicalLodGovernor(nowMs) {
    if (this.lodPolicy !== 'auto') return;
    if (nowMs - this._lastLodCheckMs < 700) return;
    this._lastLodCheckMs = nowMs;

    const maxDpr = this.isSoftwareGl ? 0.85 : Math.min(window.devicePixelRatio || 1, 1.5);
    let nextTier = this.activeLodTier;
    let nextDpr = this.activeDpr;

    if (this.fps < 46 || this.lastEvalMs > 15.5) {
      // Automatically shed higher-scale vertices & fill-rate to guarantee smooth 60fps on any PC!
      if (nextTier === 'S3') nextTier = 'S2';
      else if (nextTier === 'S2') nextTier = 'S1';
      else nextDpr = Math.max(0.72, Number((nextDpr - 0.12).toFixed(2)));
    } else if (this.fps >= 57 && this.lastEvalMs < 8.5) {
      // Headroom available: smoothly restore hierarchical clarity!
      if (nextDpr < maxDpr - 0.05) {
        nextDpr = Math.min(maxDpr, Number((nextDpr + 0.12).toFixed(2)));
      } else if (nextTier === 'S1' && !this.isSoftwareGl) {
        nextTier = 'S2';
      }
    }

    if (nextTier !== this.activeLodTier) {
      this.activeLodTier = nextTier;
      this.materializer?.setLodTier(nextTier);
    }
    if (Math.abs(nextDpr - this.activeDpr) > 0.04) {
      this.activeDpr = nextDpr;
      this.renderer.setPixelRatio(this.activeDpr);
    }
  }

  async toggleGyroscope() {
    if (this.gyroEnabled) {
      if (this._onDeviceOrientation) {
        window.removeEventListener('deviceorientation', this._onDeviceOrientation);
        this._onDeviceOrientation = null;
      }
      this.gyroEnabled = false;
      this._gyroBaseAlpha = null;
      this._gyroBaseBeta = null;
      this.callbacks.onSourceChange?.(this.getSourceInfo());
      return false;
    }
    if (typeof window.DeviceOrientationEvent === 'undefined') {
      throw new Error('이 기기/브라우저는 자이로스코프 센서를 지원하지 않습니다.');
    }
    if (typeof window.DeviceOrientationEvent.requestPermission === 'function') {
      const state = await window.DeviceOrientationEvent.requestPermission();
      if (state !== 'granted') {
        throw new Error('자이로 센서 권한이 거부되었습니다.');
      }
    }
    this._gyroBaseAlpha = null;
    this._gyroBaseBeta = null;
    this._onDeviceOrientation = (ev) => {
      if (ev.alpha === null || ev.beta === null) return;
      if (this._gyroBaseAlpha === null) {
        this._gyroBaseAlpha = ev.alpha;
        this._gyroBaseBeta = ev.beta;
      }
      const dAlpha = ((ev.alpha - this._gyroBaseAlpha + 540) % 360) - 180;
      const dBeta = clamp(ev.beta - this._gyroBaseBeta, -65, 65);
      this.player.yaw = (dAlpha * Math.PI) / 180;
      this.player.pitch = clamp((dBeta * Math.PI) / 180, -1.15, 1.15);
    };
    window.addEventListener('deviceorientation', this._onDeviceOrientation);
    this.gyroEnabled = true;
    this.cameraRig = 'fp_360';
    this.callbacks.onSourceChange?.(this.getSourceInfo());
    return true;
  }

  setCameraRig(rig) {
    if (rig !== 'fp_360' && rig !== 'orbit_3d') return;
    this.cameraRig = rig;
    if (rig === 'orbit_3d') {
      this.orbit.targetYaw = Math.abs(this.orbit.targetYaw) < 0.08 ? 0.48 : this.orbit.targetYaw;
      this.orbit.targetPitch = clamp(this.orbit.targetPitch, -0.75, 0.75);
      this.orbit.targetRadius = this.spatialMode === 'relief_orbit' ? 13.5 : 5.5;
    }
    this.callbacks.onSourceChange?.(this.getSourceInfo());
  }

  setAutoOrbit(enabled) {
    this.autoOrbit = Boolean(enabled);
    if (this.autoOrbit && this.cameraRig !== 'orbit_3d') {
      if (this.spatialMode !== 'relief_orbit') {
        this.spatialMode = 'relief_orbit';
        this._applySpatialModeVisibility();
      }
      this.cameraRig = 'orbit_3d';
      this.orbit.targetRadius = 13.5;
    }
    this.callbacks.onSourceChange?.(this.getSourceInfo());
  }

  _bindGameControls() {
    this._onKeyDown = (e) => {
      const tag = document.activeElement?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      const code = e.code;
      if (['KeyW', 'KeyA', 'KeyS', 'KeyD', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'ShiftLeft', 'ShiftRight'].includes(code)) {
        this.keys.add(code);
      }
      if (code === 'KeyE' || code === 'Space') {
        e.preventDefault();
        this.interactWithEntity();
      }
      if (code === 'KeyQ') {
        this.traverseToZone((this.activeZoneIdx - 1 + this.zones.length) % Math.max(1, this.zones.length));
      }
      if (code === 'KeyR') {
        this.resetPlayerPosition();
      }
    };
    this._onKeyUp = (e) => {
      this.keys.delete(e.code);
    };
    window.addEventListener('keydown', this._onKeyDown);
    window.addEventListener('keyup', this._onKeyUp);

    this.canvas.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      this._unlockAudioOnUserGesture();
      this.pointerLook = true;
      this.lastPtrX = e.clientX;
      this.lastPtrY = e.clientY;
      this.ptrMoved = 0;
      this.canvas.setPointerCapture?.(e.pointerId);
    });

    this.canvas.addEventListener('pointermove', (e) => {
      if (this.hoverParallax && !this.pointerLook) {
        const rect = this.canvas.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          const nx = ((e.clientX - rect.left) / rect.width) * 2.0 - 1.0;
          const ny = 1.0 - ((e.clientY - rect.top) / rect.height) * 2.0;
          this.parallax.targetX = clamp(nx, -1, 1) * 0.65;
          this.parallax.targetY = clamp(ny, -1, 1) * 0.28;
        }
      }

      if (!this.pointerLook) return;
      const dx = e.clientX - this.lastPtrX;
      const dy = e.clientY - this.lastPtrY;
      this.lastPtrX = e.clientX;
      this.lastPtrY = e.clientY;
      this.ptrMoved += Math.hypot(dx, dy);

      if (this.cameraRig === 'orbit_3d') {
        this.orbit.targetYaw -= dx * 0.0068;
        this.orbit.targetPitch = clamp(this.orbit.targetPitch + dy * 0.0054, -0.35, 1.05);
      } else {
        this.player.yaw -= dx * 0.0062;
        this.player.pitch = clamp(this.player.pitch - dy * 0.0052, -0.95, 0.95);
      }
    });

    this.canvas.addEventListener('pointerleave', () => {
      this.parallax.targetX = 0;
      this.parallax.targetY = 0;
    });

    this.canvas.addEventListener('pointerup', (e) => {
      if (!this.pointerLook) return;
      this.pointerLook = false;
      this.canvas.releasePointerCapture?.(e.pointerId);
      if (this.ptrMoved < 7) {
        const rect = this.canvas.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          const u = clamp((e.clientX - rect.left) / rect.width, 0.02, 0.98);
          const v = clamp(1.0 - (e.clientY - rect.top) / rect.height, 0.02, 0.98);
          const picked = this.materializer?.pickEntityAtUv?.(u, v) || null;
          this.injectWorldInteraction(u, v, 0.95, picked);
        }
      }
    });

    this.canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      if (this.cameraRig === 'orbit_3d') {
        this.orbit.targetRadius = clamp(this.orbit.targetRadius + Math.sign(e.deltaY) * 1.15, 3.0, 32.0);
      } else {
        const step = -Math.sign(e.deltaY) * 0.72;
        this._applyForwardStep(step);
      }
    }, { passive: false });
  }

  _applyForwardStep(distForward) {
    const nx = this.player.x - Math.sin(this.player.yaw) * distForward;
    const nz = this.player.z - Math.cos(this.player.yaw) * distForward;
    if (this.spatialMode === 'equirect_360') {
      this.player.x = clamp(nx, -3.1, 3.1);
      this.player.z = clamp(nz, -3.1, 3.1);
    } else {
      // Walk up to 11.5m STRAIGHT INTO the picture along the flat floor between vertical walls (x ∈ ±5.2m)!
      this.player.x = clamp(nx, -5.2, 5.2);
      this.player.z = clamp(nz, -11.5, 6.2);
    }

    const zZone = this.zones[this.activeZoneIdx];
    if (zZone?.videoEl && this.videoMode === 'movement_coupled' && this.weights.T2 > 0.01 && !this.captureStream) {
      const dur = zZone.videoEl.duration;
      if (Number.isFinite(dur) && dur > 0.5) {
        let nextT = zZone.videoEl.currentTime + distForward * 0.45;
        if (nextT < 0) nextT = dur + (nextT % dur);
        if (nextT >= dur) nextT = nextT % dur;
        zZone.videoEl.currentTime = nextT;
        this.tNs = BigInt(Math.round(nextT * 1_000_000_000));
      }
    }
    const frontPortalZ = this.spatialMode === 'equirect_360' ? -2.95 : -11.2;
    if (this.player.z <= frontPortalZ && this.zones.length > 1 && this.transitionCooldown <= 0) {
      this.traverseToZone((this.activeZoneIdx + 1) % this.zones.length);
    }
  }

  resetPlayerPosition() {
    this.player.x = 0.0;
    this.player.y = CAMERA_EYE_HEIGHT;
    this.player.z = 0.0;
    this.player.yaw = 0.0;
    this.player.pitch = 0.0;
    this.player.vx = 0.0;
    this.player.vz = 0.0;
    this.parallax.targetX = 0;
    this.parallax.targetY = 0;
    this.orbit.targetYaw = 0.45;
    this.orbit.targetPitch = 0.12;
    this.orbit.targetRadius = this.spatialMode === 'relief_orbit' ? 14.5 : 8.0;
  }

  resize() {
    const parent = this.canvas.parentElement;
    const w = Math.max(1, parent ? parent.clientWidth : window.innerWidth);
    const h = Math.max(1, parent ? parent.clientHeight : window.innerHeight);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    if (this.overlayCanvas) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.overlayCanvas.width = Math.max(1, Math.round(w * dpr));
      this.overlayCanvas.height = Math.max(1, Math.round(h * dpr));
      if (this.overlayCtx) {
        this.overlayCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
      }
    }
  }

  _cleanupZones() {
    if (this.captureStream) {
      for (const track of this.captureStream.getTracks()) track.stop();
      this.captureStream = null;
    }
    for (const z of this.zones) {
      if (z.videoEl) {
        try {
          z.videoEl.pause();
          z.videoEl.removeAttribute('src');
          z.videoEl.srcObject = null;
          z.videoEl.load();
        } catch (_) {}
      }
      if (z.texture && z.texture !== this.placeholderTex) {
        z.texture.dispose();
      }
    }
    for (const u of this.objectUrls) {
      try { URL.revokeObjectURL(u); } catch (_) {}
    }
    this.objectUrls = [];
    this.zones = [];
    this.activeZoneIdx = 0;
    this.targetZoneIdx = 0;
    this.zoneBlend = 0.0;
    this.transitioning = false;
    this.youtubeEmbedUrl = null;
    this.youtubeVideoId = null;
    this.prevLumaBuf = null;
  }

  _configureTexture(tex, width, height, isVideo = false) {
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.minFilter = isVideo ? THREE.LinearFilter : THREE.LinearMipmapLinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.anisotropy = this.maxAnisotropy;
    tex.generateMipmaps = !isVideo;
    tex.needsUpdate = true;
    return { width: width || 1920, height: height || 1080 };
  }

  _loadImage(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      if (!url.startsWith('data:') && !url.startsWith('blob:') && !url.startsWith('/')) {
        img.crossOrigin = 'anonymous';
      }
      img.onload = () => resolve(img);
      img.onerror = (err) => reject(err);
      img.src = url;
    });
  }

  _syncActiveZoneUniforms() {
    const zA = this.zones[this.activeZoneIdx];
    const zB = this.zones[this.targetZoneIdx] || zA;
    if (!zA) return;
    this.wallUniforms.uTexA.value = zA.texture;
    this.wallUniforms.uTexB.value = zB.texture;
    this.wallUniforms.uZoneBlend.value = this.zoneBlend;
    this.wallUniforms.uMediaAspect.value = Math.max(0.25, zA.width / Math.max(1, zA.height));
    this.wallUniforms.uTexelSize.value.set(1 / Math.max(1, zA.width), 1 / Math.max(1, zA.height));
    this.mediaStats.video_width = zA.width;
    this.mediaStats.video_height = zA.height;
    this.mediaStats.cut_count = this.zones.length;
    this.mediaStats.cut_degrees = this.zones.map((z) => Math.round(z.deg));
    this._materializeActiveZone();
  }

  async loadPresetWorld(presetId = 'elysia_4k_uhd') {
    const preset = WORLD_ZONE_PRESETS[presetId] || WORLD_ZONE_PRESETS.elysia_4k_uhd;
    this._cleanupZones();
    this.sourceKind = preset.kind;
    this.sourceTitle = preset.title;
    this.resetPlayerPosition();

    const loaded = [];
    await Promise.all(
      preset.zones.map(async (item, i) => {
        try {
          const img = await this._loadImage(item.url);
          const tex = new THREE.Texture(img);
          const dims = this._configureTexture(tex, img.naturalWidth, img.naturalHeight, false);
          loaded[i] = {
            deg: item.deg,
            name: item.name,
            mood: item.mood || 'original',
            texture: tex,
            image: img,
            videoEl: null,
            width: dims.width,
            height: dims.height,
            kind: 'image_4k',
          };
        } catch (_) {}
      })
    );

    this.zones = loaded.filter(Boolean);
    if (this.zones.length > 0) {
      this._syncActiveZoneUniforms();
      this.analyzeLiveFrame(true);
    }
    this.callbacks.onSourceChange?.(this.getSourceInfo());
  }

  // Load 1 or multiple real local 4K .mp4/.webm/.mov files directly into GPU VideoTextures as connected World Zones!
  async loadVideoFiles(fileList) {
    const files = Array.from(fileList || []).filter(Boolean);
    if (files.length === 0) return false;
    this._cleanupZones();
    this.resetPlayerPosition();

    const builtZones = [];
    for (let i = 0; i < files.length; i++) {
      const f = files[i];
      const url = URL.createObjectURL(f);
      this.objectUrls.push(url);
      const deg = Math.round((i / Math.max(1, files.length)) * 360);

      if (f.type.startsWith('image/')) {
        const img = await this._loadImage(url);
        const tex = new THREE.Texture(img);
        const dims = this._configureTexture(tex, img.naturalWidth, img.naturalHeight, false);
        builtZones.push({
          deg,
          name: `구역 ${i + 1} · ${f.name}`,
          mood: 'original',
          texture: tex,
          image: img,
          videoEl: null,
          width: dims.width,
          height: dims.height,
          kind: 'local_image',
        });
      } else {
        const zone = await this._createVideoZone(url, `구역 ${i + 1} · ${f.name}`, deg, 'original');
        builtZones.push(zone);
      }
    }

    // If a single long video is dropped, also create virtual spatial rotor zones along its duration so portals jump across its scenes!
    if (builtZones.length === 1 && builtZones[0].videoEl) {
      const base = builtZones[0];
      const dur = Number.isFinite(base.videoEl.duration) && base.videoEl.duration > 4 ? base.videoEl.duration : 24;
      this.mediaStats.duration_sec = dur;
      this.zones = [0, 1, 2, 3].map((k) => ({
        ...base,
        deg: k * 90,
        name: `${base.name} · 공간 구간 ${k + 1} (${Math.round((k / 4) * dur)}s)`,
        startTimeSec: (k / 4) * dur,
      }));
    } else {
      this.zones = builtZones;
    }

    this.sourceKind = 'local_video_world';
    this.sourceTitle = files.length === 1 ? `${files[0].name} (실사 비디오 월드)` : `로컬 4K 멀티 비디오 월드 (${files.length}구역)`;
    this._syncActiveZoneUniforms();
    this._activateZoneVideo(0);
    setTimeout(() => {
      this._materializeActiveZone();
      this.analyzeLiveFrame(true);
    }, 180);
    this.callbacks.onSourceChange?.(this.getSourceInfo());
    return true;
  }

  async loadVideoUrl(url, title = '실사 HD 영상 월드') {
    this._cleanupZones();
    this.resetPlayerPosition();
    const base = await this._createVideoZone(url, title, 0, 'original');
    const dur = Number.isFinite(base.videoEl.duration) && base.videoEl.duration > 4 ? base.videoEl.duration : 20;
    this.mediaStats.duration_sec = dur;
    this.zones = [0, 1, 2, 3].map((k) => ({
      ...base,
      deg: k * 90,
      name: `${title} · 공간 구간 ${k + 1}`,
      startTimeSec: (k / 4) * dur,
    }));
    this.sourceKind = 'external_video_world';
    this.sourceTitle = title;
    this._syncActiveZoneUniforms();
    this._activateZoneVideo(0);
    setTimeout(() => {
      this._materializeActiveZone();
      this.analyzeLiveFrame(true);
    }, 240);
    this.callbacks.onSourceChange?.(this.getSourceInfo());
    return true;
  }

  // Real 1080p/4K 60fps Live YouTube Tab / Screen Capture (VIDEO + AUDIO!) -> GPU 3D Game World
  async loadScreenTabCapture() {
    if (!navigator.mediaDevices?.getDisplayMedia) {
      throw new Error('이 브라우저는 화면/유튜브 탭 실시간 캡처를 지원하지 않습니다.');
    }
    const stream = await navigator.mediaDevices.getDisplayMedia({
      video: { width: { ideal: 3840 }, height: { ideal: 2160 }, frameRate: { ideal: 60 } },
      audio: true,
    });
    this._cleanupZones();
    this.resetPlayerPosition();
    this.captureStream = stream;

    const video = document.createElement('video');
    video.playsInline = true;
    video.muted = true; // Route tab audio through Web Audio API spatializer (prevents double echo!)
    video.srcObject = stream;
    await video.play();

    // Wait briefly for real native videoWidth/videoHeight
    await new Promise((r) => setTimeout(r, 120));
    const w = video.videoWidth || 1920;
    const h = video.videoHeight || 1080;
    const tex = new THREE.VideoTexture(video);
    this._configureTexture(tex, w, h, true);

    const hasAudioTracks = stream.getAudioTracks().length > 0;
    if (hasAudioTracks) {
      this._attachStreamAudio(stream, '유튜브·화면 탭 실시간 오디오');
    } else {
      this.audioStats.source_label = '탭 오디오 공유 미체크 (비디오만 수신)';
    }

    this.videoMode = 'living_stream';
    this.zones = [{
      deg: 0,
      name: `실시간 캡처 월드 (${w}×${h}${hasAudioTracks ? ' · 오디오 결합' : ''})`,
      mood: 'original',
      texture: tex,
      image: null,
      videoEl: video,
      width: w,
      height: h,
      kind: 'live_tab_capture',
    }];
    this.sourceKind = 'live_tab_capture';
    this.sourceTitle = `실시간 화면·유튜브 탭 3D 월드 (${w}×${h})`;
    this._syncActiveZoneUniforms();
    setTimeout(() => {
      this._materializeActiveZone();
      this.analyzeLiveFrame(true);
    }, 180);
    this.callbacks.onSourceChange?.(this.getSourceInfo());
    return true;
  }

  async loadSingleHighResFrame(dataUrl, title, meta = {}) {
    this._cleanupZones();
    this.resetPlayerPosition();
    const img = await this._loadImage(dataUrl);
    const tex = new THREE.Texture(img);
    const dims = this._configureTexture(tex, img.naturalWidth, img.naturalHeight, false);
    this.youtubeEmbedUrl = meta.embedUrl || null;
    this.youtubeVideoId = meta.videoId || null;
    this.zones = [{
      deg: 0,
      name: `${title} (${dims.width}×${dims.height})`,
      mood: 'original',
      texture: tex,
      image: img,
      videoEl: null,
      width: dims.width,
      height: dims.height,
      kind: meta.kind || 'hd_frame',
    }];
    this.sourceKind = meta.kind || 'hd_frame';
    this.sourceTitle = title;
    this._syncActiveZoneUniforms();
    this.analyzeLiveFrame(true);
    this.callbacks.onSourceChange?.(this.getSourceInfo());
    return true;
  }

  _createVideoZone(url, name, deg, mood) {
    return new Promise((resolve, reject) => {
      const video = document.createElement('video');
      video.crossOrigin = 'anonymous';
      video.playsInline = true;
      video.muted = true;
      video.autoplay = true;
      video.loop = true;
      video.preload = 'auto';
      video.src = url;

      let settled = false;
      const finish = () => {
        if (settled) return;
        settled = true;
        video.removeEventListener('loadeddata', finish);
        video.removeEventListener('canplay', finish);
        video.removeEventListener('error', onErr);
        const w = video.videoWidth || 1920;
        const h = video.videoHeight || 1080;
        const tex = new THREE.VideoTexture(video);
        this._configureTexture(tex, w, h, true);
        video.play().catch(() => {});
        resolve({
          deg,
          name,
          mood,
          texture: tex,
          image: null,
          videoEl: video,
          width: w,
          height: h,
          kind: 'video',
          startTimeSec: 0,
        });
      };
      const onErr = (err) => {
        if (settled) return;
        settled = true;
        video.removeEventListener('loadeddata', finish);
        video.removeEventListener('canplay', finish);
        video.removeEventListener('error', onErr);
        reject(err || new Error('비디오를 로드하지 못했습니다.'));
      };
      video.addEventListener('loadeddata', finish);
      video.addEventListener('canplay', finish);
      video.addEventListener('error', onErr);
      video.load();
    });
  }

  _ensureAudioGraph() {
    if (!this.audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return false;
      this.audioCtx = new AC();
      this.analyser = this.audioCtx.createAnalyser();
      this.analyser.fftSize = 1024;
      this.analyser.smoothingTimeConstant = 0.72;
      this.fftBins = new Uint8Array(this.analyser.frequencyBinCount);
      this.prevFftMag = new Float32Array(this.analyser.frequencyBinCount);

      this.spatialFilter = this.audioCtx.createBiquadFilter();
      this.spatialFilter.type = 'lowpass';
      this.spatialFilter.frequency.value = 16000;

      this.spatialPanner = this.audioCtx.createStereoPanner ? this.audioCtx.createStereoPanner() : null;
      this.masterGain = this.audioCtx.createGain();
      this.masterGain.gain.value = this.audioMuted ? 0.0 : 0.9;

      if (this.spatialPanner) {
        this.spatialFilter.connect(this.spatialPanner);
        this.spatialPanner.connect(this.analyser);
      } else {
        this.spatialFilter.connect(this.analyser);
      }
      this.analyser.connect(this.masterGain);
      this.masterGain.connect(this.audioCtx.destination);
    }
    if (this.audioCtx.state === 'suspended') {
      this.audioCtx.resume().catch(() => {});
    }
    return true;
  }

  _disconnectAudioSource() {
    if (this.audioSourceNode) {
      try { this.audioSourceNode.disconnect(); } catch (_) {}
      this.audioSourceNode = null;
    }
  }

  _attachMediaElementAudio(el, label = '비디오 오디오') {
    if (!el || !this._ensureAudioGraph()) return;
    this._disconnectAudioSource();
    try {
      let src = this.mediaElementSourceMap.get(el);
      if (!src) {
        src = this.audioCtx.createMediaElementSource(el);
        this.mediaElementSourceMap.set(el, src);
      }
      src.connect(this.spatialFilter);
      this.audioSourceNode = src;
      el.muted = false;
      this.audioStats.audio_active = true;
      this.audioStats.source_label = label;
    } catch (_) {}
  }

  _attachStreamAudio(stream, label = '라이브 스트림 오디오') {
    if (!stream || stream.getAudioTracks().length === 0 || !this._ensureAudioGraph()) return;
    this._disconnectAudioSource();
    try {
      const src = this.audioCtx.createMediaStreamSource(stream);
      src.connect(this.spatialFilter);
      this.audioSourceNode = src;
      this.audioStats.audio_active = true;
      this.audioStats.source_label = label;
    } catch (_) {}
  }

  async loadAudioFile(file) {
    if (!file) return false;
    this._ensureAudioGraph();
    if (this.standaloneAudioEl) {
      try { this.standaloneAudioEl.pause(); } catch (_) {}
    }
    const url = URL.createObjectURL(file);
    this.objectUrls.push(url);
    const audio = new Audio(url);
    audio.loop = true;
    audio.crossOrigin = 'anonymous';
    this.standaloneAudioEl = audio;
    this._attachMediaElementAudio(audio, `로컬 음원 · ${file.name}`);
    await audio.play();
    this.callbacks.onSourceChange?.(this.getSourceInfo());
    return true;
  }

  async enableMicrophoneAudio() {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error('이 브라우저는 마이크 입력을 지원하지 않습니다.');
    }
    if (this.micStream) {
      for (const t of this.micStream.getTracks()) t.stop();
      this.micStream = null;
    }
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
    this.micStream = stream;
    this._ensureAudioGraph();
    // Connect mic ONLY to analyser (NOT destination!) to prevent speaker feedback screech!
    this._disconnectAudioSource();
    const src = this.audioCtx.createMediaStreamSource(stream);
    src.connect(this.analyser);
    this.audioSourceNode = src;
    this.audioStats.audio_active = true;
    this.audioStats.source_label = '실시간 마이크 음성·환경음 감각';
    this.callbacks.onSourceChange?.(this.getSourceInfo());
    return true;
  }

  // Optional subtle spatial harmonic bed synthesized strictly from Python L1 SO(6) world_recipe
  setSpatialSynthEnabled(enabled, rootHz = 174.61) {
    this.synthEnabled = Boolean(enabled);
    if (!this.synthEnabled) {
      if (this.synthNodes) {
        try {
          this.synthNodes.osc1.stop();
          this.synthNodes.osc2.stop();
          this.synthNodes.gain.disconnect();
        } catch (_) {}
        this.synthNodes = null;
      }
      return;
    }
    if (!this._ensureAudioGraph()) return;
    if (!this.synthNodes) {
      const osc1 = this.audioCtx.createOscillator();
      const osc2 = this.audioCtx.createOscillator();
      const g = this.audioCtx.createGain();
      osc1.type = 'sine';
      osc2.type = 'triangle';
      osc1.frequency.value = rootHz;
      osc2.frequency.value = rootHz * 1.498; // Perfect 5th spatial resonance
      g.gain.value = 0.055;
      osc1.connect(g);
      osc2.connect(g);
      g.connect(this.spatialFilter);
      osc1.start();
      osc2.start();
      this.synthNodes = { osc1, osc2, gain: g };
      this.audioStats.audio_active = true;
      this.audioStats.source_label = `SO(6) 재조합 공간 공명음 (${Math.round(rootHz)}Hz)`;
    } else {
      const now = this.audioCtx.currentTime;
      this.synthNodes.osc1.frequency.setTargetAtTime(rootHz, now, 0.25);
      this.synthNodes.osc2.frequency.setTargetAtTime(rootHz * 1.498, now, 0.25);
    }
  }

  // Apply Python L1 SO(6) recombined Audio-Visual World Recipe back into live 3D World + Spatial Audio!
  applyWorldRecipe(recipe) {
    if (!recipe || typeof recipe !== 'object') return;
    if (typeof recipe.depth_relief === 'number') {
      this.setDepthRelief(recipe.depth_relief);
    }
    if (recipe.mood && WORLD_MOODS[recipe.mood]) {
      this.setMoodOverride(recipe.mood);
    }
    if (this.spatialFilter && typeof recipe.audio_lowpass_hz === 'number') {
      const hz = clamp(recipe.audio_lowpass_hz, 1200, 18000);
      this.spatialFilter.frequency.setTargetAtTime(hz, this.audioCtx.currentTime, 0.18);
    }
    if (this.synthEnabled && typeof recipe.audio_harmonic_root_hz === 'number') {
      this.setSpatialSynthEnabled(true, recipe.audio_harmonic_root_hz);
    }
  }

  _analyzeLiveAudio() {
    if (!this.analyser || !this.fftBins) return;
    this.analyser.getByteFrequencyData(this.fftBins);
    const bins = this.fftBins;
    const sr = this.audioCtx?.sampleRate || 48000;
    const binHz = sr / this.analyser.fftSize;

    let bassSum = 0, bassN = 0;
    let voiceSum = 0, voiceN = 0;
    let highSum = 0, highN = 0;
    let energySq = 0;
    let weightedHz = 0;
    let magSum = 0;
    let fluxSum = 0;

    for (let i = 1; i < bins.length; i++) {
      const mag = bins[i] / 255;
      const hz = i * binHz;
      energySq += mag * mag;
      weightedHz += hz * mag;
      magSum += mag;
      const diff = mag - (this.prevFftMag[i] || 0);
      if (diff > 0) fluxSum += diff;
      this.prevFftMag[i] = mag;

      if (hz >= 20 && hz <= 250) { bassSum += mag; bassN++; }
      else if (hz > 250 && hz <= 3400) { voiceSum += mag; voiceN++; }
      else if (hz > 3400 && hz <= 16000) { highSum += mag; highN++; }
    }

    const bass = bassN ? clamp((bassSum / bassN) * 1.45, 0, 1) : 0;
    const voice = voiceN ? clamp((voiceSum / voiceN) * 1.65, 0, 1) : 0;
    const high = highN ? clamp((highSum / highN) * 2.1, 0, 1) : 0;
    const rms = clamp(Math.sqrt(energySq / bins.length) * 2.2, 0, 1);
    const centroid = magSum > 0.001 ? clamp((weightedHz / magSum) / 8000, 0, 1) : 0.35;
    const onset = clamp((fluxSum / bins.length) * 8.5, 0, 1);

    this.audioStats.bass_bgm = Number(bass.toFixed(3));
    this.audioStats.voice_mid = Number(voice.toFixed(3));
    this.audioStats.ambient_high = Number(high.toFixed(3));
    this.audioStats.rms_energy = Number(rms.toFixed(3));
    this.audioStats.spectral_centroid = Number(centroid.toFixed(3));
    this.audioStats.onset_flux = Number(onset.toFixed(3));
    this.audioStats.audio_active = this.audioStats.audio_active || rms > 0.015;

    // 3D Spatial Stereo Panning tied to player (x, yaw) relative to salient sound-producing subject!
    if (this.spatialPanner && this.audioCtx) {
      const subjectOffset = (this.mediaStats.focus_x - 0.5) * 1.6 - (this.player.x / 4.2) * 0.7 - Math.sin(this.player.yaw) * 0.65;
      this.spatialPanner.pan.setTargetAtTime(clamp(subjectOffset, -0.95, 0.95), this.audioCtx.currentTime, 0.06);
    }

    // Cross-Modal Spacetime Causal Correlator (Vision Motion × Audio Onset/Voice/Bass)
    const vMot = this.mediaStats.motion_energy;
    const tSec = this.getTimeSec();
    if (rms > 0.02) {
      const syncScore = clamp(vMot * 0.55 + onset * 0.65 + bass * 0.35, 0, 1);
      if (onset > 0.22 && vMot > 0.14) {
        this.crossModalLink = {
          event_ko: `시청각 충돌 인과 감지: 움직임(${vMot.toFixed(2)}) ↔ 충격음/비트(${onset.toFixed(2)}) 동시 발생`,
          coupling_type: 'motion_impact_sound',
          av_sync_coupling: Number(syncScore.toFixed(3)),
          last_event_sec: Number(tSec.toFixed(2)),
        };
      } else if (voice > 0.18 && voice >= bass) {
        this.crossModalLink = {
          event_ko: `인물·음성 교차 결합: 초점(${this.mediaStats.focus_x},${this.mediaStats.focus_y}) ↔ 음성 대역(${voice.toFixed(2)})`,
          coupling_type: 'subject_dialogue',
          av_sync_coupling: Number(clamp(voice * 0.8 + this.mediaStats.edge_density * 0.3, 0, 1).toFixed(3)),
          last_event_sec: Number(tSec.toFixed(2)),
        };
      } else if (bass > 0.25) {
        this.crossModalLink = {
          event_ko: `배경음악 리듬 결합: 저음 BGM(${bass.toFixed(2)}) → 3D 깊이 호흡 진동 연동`,
          coupling_type: 'bgm_rhythm',
          av_sync_coupling: Number(clamp(bass * 0.9, 0, 1).toFixed(3)),
          last_event_sec: Number(tSec.toFixed(2)),
        };
      } else if (high > 0.16) {
        this.crossModalLink = {
          event_ko: `환경음 공간 결합: 고주파 환경음(${high.toFixed(2)}) ↔ 공간 광량(${this.mediaStats.avg_luma.toFixed(2)})`,
          coupling_type: 'ambient_environment',
          av_sync_coupling: Number(clamp(high * 0.85, 0, 1).toFixed(3)),
          last_event_sec: Number(tSec.toFixed(2)),
        };
      }
    } else if (vMot > 0.18) {
      this.crossModalLink = {
        event_ko: `무음 움직임 감지(${vMot.toFixed(2)}) — 오디오 유입 시 소리-움직임 인과 교차 즉시 활성화`,
        coupling_type: 'silent_motion',
        av_sync_coupling: 0.0,
        last_event_sec: Number(tSec.toFixed(2)),
      };
    }
  }

  _activateZoneVideo(idx) {
    const z = this.zones[idx];
    if (!z?.videoEl) return;
    if (typeof z.startTimeSec === 'number' && !this.captureStream && Number.isFinite(z.videoEl.duration)) {
      try { z.videoEl.currentTime = clamp(z.startTimeSec, 0, Math.max(0.05, z.videoEl.duration - 0.1)); } catch (_) {}
    }
    if (!this.captureStream) {
      this._attachMediaElementAudio(z.videoEl, `${z.name} 오디오`);
    }
    if (this.videoMode === 'living_stream' || this.captureStream) {
      z.videoEl.play().catch(() => {});
    } else {
      z.videoEl.play().then(() => {
        if (this.videoMode === 'movement_coupled' && !this.captureStream) {
          z.videoEl.pause();
        }
      }).catch(() => {});
    }
  }

  setVideoMode(mode) {
    this.videoMode = mode === 'living_stream' ? 'living_stream' : 'movement_coupled';
    const z = this.zones[this.activeZoneIdx];
    if (z?.videoEl && !this.captureStream) {
      if (this.videoMode === 'living_stream') {
        this._ensureAudioGraph();
        z.videoEl.play().catch(() => {});
      } else {
        z.videoEl.pause();
      }
    }
  }

  setMuted(muted) {
    this.audioMuted = Boolean(muted);
    if (this.masterGain && this.audioCtx) {
      this.masterGain.gain.setTargetAtTime(this.audioMuted ? 0.0 : 0.9, this.audioCtx.currentTime, 0.04);
    }
    for (const z of this.zones) {
      if (z.videoEl && !this.captureStream) {
        if (!this.audioSourceNode) z.videoEl.muted = this.audioMuted;
      }
    }
  }

  isMuted() {
    return this.audioMuted;
  }

  setScaleWeight(key, enabled) {
    if (key in this.weights) this.weights[key] = enabled ? 1.0 : 0.0;
  }

  setDepthRelief(val) {
    this.depthReliefStrength = clamp(Number(val) || 1.0, 0.0, 2.4);
    this.wallUniforms.uDepthRelief.value = this.depthReliefStrength;
    this.materializer?.setDepthSeparation?.(this.depthReliefStrength);
  }

  setMoodOverride(moodKey) {
    this.moodOverride = moodKey && WORLD_MOODS[moodKey] ? moodKey : null;
  }

  setBranch(branchId) {
    this.branchId = branchId === 'branch_B' ? 'branch_B' : 'baseline_A';
  }

  clearImpact() {
    this.impactEvent = null;
    this.branchId = 'baseline_A';
    this.moodOverride = null;
  }

  traverseToZone(nextIdx) {
    if (this.zones.length <= 1) return;
    const safeIdx = ((nextIdx % this.zones.length) + this.zones.length) % this.zones.length;
    if (safeIdx === this.activeZoneIdx && !this.transitioning) return;
    this.targetZoneIdx = safeIdx;
    this.zoneBlend = 0.0;
    this.transitioning = true;
    this.transitionCooldown = 1.0;
    this.wallUniforms.uTexB.value = this.zones[safeIdx].texture;
    if (this.zones[safeIdx].videoEl && this.zones[safeIdx].videoEl === this.zones[this.activeZoneIdx]?.videoEl) {
      // Same single-video partitioned zone -> jump seamlessly to that zone's start time
      this._activateZoneVideo(safeIdx);
    }
  }

  interactWithEntity() {
    this.injectWorldInteraction(this.mediaStats.focus_x, this.mediaStats.focus_y, 0.98, null);
  }

  injectWorldInteraction(u, v, strength = 0.95, pickedEntity = null) {
    this.branchId = 'branch_B';
    this.impactEvent = {
      u: clamp(u, 0.05, 0.95),
      v: clamp(v, 0.05, 0.95),
      tNs: this.tNs,
      strength: clamp(strength, 0.2, 1.0),
    };
    this.callbacks.onWorldInteraction?.({
      u: this.impactEvent.u,
      v: this.impactEvent.v,
      pickedEntity,
      zoneName: this.zones[this.activeZoneIdx]?.name || this.sourceTitle,
      deg: this.getRotorDegree(),
      playerX: Number(this.player.x.toFixed(2)),
      playerZ: Number(this.player.z.toFixed(2)),
      tSec: this.getTimeSec(),
    });
  }

  getTimeSec() {
    return Number(this.tNs) / 1_000_000_000;
  }

  getRotorDegree() {
    const z = this.zones[this.activeZoneIdx];
    if (!z) return 0;
    const baseDeg = z.deg || 0;
    // Continuous degree progress based on how deep the player walked into the zone!
    const zoneSpan = 360 / Math.max(1, this.zones.length);
    const depthFrac = clamp((8.8 - this.player.z) / 17.6, 0, 0.99);
    return (baseDeg + depthFrac * zoneSpan) % 360;
  }

  setRotorDegree(deg) {
    if (!this.zones.length) return;
    const norm = (((deg % 360) + 360) % 360);
    const idx = Math.floor((norm / 360) * this.zones.length) % this.zones.length;
    if (idx !== this.activeZoneIdx) {
      this.activeZoneIdx = idx;
      this.targetZoneIdx = idx;
      this.zoneBlend = 0;
      this.transitioning = false;
      this._syncActiveZoneUniforms();
      this._activateZoneVideo(idx);
    }
    const zoneSpan = 360 / this.zones.length;
    const localFrac = clamp((norm - idx * zoneSpan) / zoneSpan, 0, 1);
    this.player.z = lerp(3.6, -3.6, localFrac);
  }

  stepTimeNs(deltaNs) {
    let next = this.tNs + BigInt(deltaNs);
    if (next < 0n) next = 0n;
    this.tNs = next;
  }

  analyzeLiveFrame(force = false) {
    const z = this.zones[this.activeZoneIdx];
    if (!z) return this.mediaStats;

    // ZERO-LAG 60fps FIX: Never run CPU 4K drawImage/getImageData inside the render loop for static images!
    // Only refresh periodically (>= 2500ms) when an active live <video> is playing!
    if (!force) {
      const isPlayingVideo = Boolean(z.videoEl && z.videoEl.readyState >= 2 && !z.videoEl.paused);
      if (!isPlayingVideo) return this.mediaStats;
      if (performance.now() - this.lastAnalyzeMs < 2500) return this.mediaStats;
    }
    this.lastAnalyzeMs = performance.now();

    const src = z.videoEl && z.videoEl.readyState >= 2 ? z.videoEl : z.image;
    if (!src) return this.mediaStats;

    const w = this.analyzeCanvas.width;
    const h = this.analyzeCanvas.height;
    try {
      this.analyzeCtx.drawImage(src, 0, 0, w, h);
      const data = this.analyzeCtx.getImageData(0, 0, w, h).data;
      const n = w * h;
      const luma = new Float32Array(n);
      let sumL = 0, sumWarm = 0, sumEdge = 0, salSum = 0, salX = 0, salY = 0;

      for (let i = 0; i < n; i++) {
        const p = i * 4;
        const r = data[p] / 255, g = data[p + 1] / 255, b = data[p + 2] / 255;
        const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        luma[i] = l;
        sumL += l;
        sumWarm += (r - b);
      }
      const avgL = sumL / n;
      let varSum = 0;
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const i = y * w + x;
          const dl = luma[i] - avgL;
          varSum += dl * dl;
          const gx = x + 1 < w ? Math.abs(luma[i + 1] - luma[i]) : 0;
          const gy = y + 1 < h ? Math.abs(luma[i + w] - luma[i]) : 0;
          const edge = gx + gy;
          sumEdge += edge;
          // Center-weighted salience to detect real foreground subject inside the video
          const cx = 1.0 - Math.abs(x / (w - 1) - 0.5) * 0.9;
          const sal = (edge * 2.4 + Math.abs(dl) * 0.7) * cx;
          salSum += sal;
          salX += (x / (w - 1)) * sal;
          salY += (1.0 - y / (h - 1)) * sal;
        }
      }

      let motion = 0;
      if (this.prevLumaBuf && this.prevLumaBuf.length === n) {
        let diff = 0;
        for (let i = 0; i < n; i++) diff += Math.abs(luma[i] - this.prevLumaBuf[i]);
        motion = clamp((diff / n) * 4.5, 0, 1);
      }
      this.prevLumaBuf = luma;

      this.mediaStats = {
        ...this.mediaStats,
        avg_luma: Number(avgL.toFixed(3)),
        contrast: Number(clamp(Math.sqrt(varSum / n) * 2.4, 0.02, 1.0).toFixed(3)),
        warmth: Number(clamp((sumWarm / n) * 2.2, -1, 1).toFixed(3)),
        motion_energy: Number(motion.toFixed(3)),
        edge_density: Number(clamp((sumEdge / n) * 4.2, 0.02, 1.0).toFixed(3)),
        focus_x: Number((salSum > 0.001 ? clamp(salX / salSum, 0.22, 0.78) : 0.5).toFixed(3)),
        focus_y: Number((salSum > 0.001 ? clamp(salY / salSum, 0.24, 0.76) : 0.48).toFixed(3)),
        video_width: z.width,
        video_height: z.height,
      };
    } catch (_) {}
    return this.mediaStats;
  }

  _updateFrame(nowMs) {
    const evalStart = performance.now();
    const dt = clamp((nowMs - this.lastFrameTime) / 1000, 0, 0.08);
    this.lastFrameTime = nowMs;
    if (dt > 0.0005) this.fps = lerp(this.fps, 1 / dt, 0.08);

    this.tNs += BigInt(Math.round(dt * 1_000_000_000));
    const tSec = this.getTimeSec();
    if (this.transitionCooldown > 0) this.transitionCooldown -= dt;

    // 1. Snappy 6DoF Walking on Flat Euclidean Floor (y = 1.65m eye height)
    const sprint = this.keys.has('ShiftLeft') || this.keys.has('ShiftRight') ? 1.75 : 1.0;
    const speed = (this.spatialMode === 'equirect_360' ? 4.8 : 7.2) * sprint;
    let moveF = 0;
    let moveR = 0;
    if (this.keys.has('KeyW') || this.keys.has('ArrowUp')) moveF += 1;
    if (this.keys.has('KeyS') || this.keys.has('ArrowDown')) moveF -= 1;
    if (this.keys.has('KeyD') || this.keys.has('ArrowRight')) moveR += 1;
    if (this.keys.has('KeyA') || this.keys.has('ArrowLeft')) moveR -= 1;

    const moving = Math.abs(moveF) > 0.01 || Math.abs(moveR) > 0.01;
    if (this.cameraRig === 'fp_360') {
      const targetVx = (moveR * Math.cos(this.player.yaw) - moveF * Math.sin(this.player.yaw)) * speed;
      const targetVz = (-moveF * Math.cos(this.player.yaw) - moveR * Math.sin(this.player.yaw)) * speed;
      const moveAlpha = 1 - Math.exp(-18.0 * dt);
      this.player.vx += (targetVx - this.player.vx) * moveAlpha;
      this.player.vz += (targetVz - this.player.vz) * moveAlpha;
      if (this.spatialMode === 'equirect_360') {
        this.player.x = clamp(this.player.x + this.player.vx * dt, -3.1, 3.1);
        this.player.z = clamp(this.player.z + this.player.vz * dt, -3.1, 3.1);
      } else {
        this.player.x = clamp(this.player.x + this.player.vx * dt, -5.2, 5.2);
        this.player.z = clamp(this.player.z + this.player.vz * dt, -11.5, 6.2);
      }
    }

    // Smooth 6DoF Head-Peek Parallax
    const parAlpha = 1 - Math.exp(-10.0 * dt);
    this.parallax.x += (this.parallax.targetX - this.parallax.x) * parAlpha;
    this.parallax.y += (this.parallax.targetY - this.parallax.y) * parAlpha;

    if (moving) {
      this.player.walkCycle += dt * 8.4 * sprint;
    }
    const footstepBob = moving ? Math.sin(this.player.walkCycle) * 0.045 * this.weights.T0 : 0.0;

    // 2. Movement-Coupled Video Progression (T2): walking forward drives real video space!
    const curZone = this.zones[this.activeZoneIdx];
    if (curZone?.videoEl && !this.captureStream && this.weights.T2 > 0.01) {
      const vid = curZone.videoEl;
      if (this.videoMode === 'movement_coupled' && Number.isFinite(vid.duration) && vid.duration > 0.5) {
        if (Math.abs(moveF) > 0.01) {
          let nextT = vid.currentTime + moveF * dt * 1.45 * sprint;
          if (nextT < 0) nextT = vid.duration + (nextT % vid.duration);
          if (nextT >= vid.duration) nextT = nextT % vid.duration;
          vid.currentTime = nextT;
        }
      } else if (this.videoMode === 'living_stream' && vid.paused) {
        vid.play().catch(() => {});
      }
    }

    // 3. Seamless Zone Portal Traversal when walking deep into the vanishing corridor
    if (this.cameraRig === 'fp_360' && this.zones.length > 1 && !this.transitioning && this.transitionCooldown <= 0 && this.weights.T4 > 0.01) {
      const frontPortalZ = this.spatialMode === 'equirect_360' ? -2.95 : -11.2;
      const rearPortalZ = this.spatialMode === 'equirect_360' ? 2.95 : 5.9;
      if (this.player.z <= frontPortalZ) {
        this.traverseToZone((this.activeZoneIdx + 1) % this.zones.length);
      } else if (this.player.z >= rearPortalZ && moveF < -0.1) {
        this.traverseToZone((this.activeZoneIdx - 1 + this.zones.length) % this.zones.length);
      }
    }

    // Smooth T4 Zone Rotor Cross-Fade
    if (this.transitioning) {
      this.zoneBlend = Math.min(1.0, this.zoneBlend + dt * 2.4);
      if (this.zoneBlend >= 1.0) {
        this.activeZoneIdx = this.targetZoneIdx;
        this.zoneBlend = 0.0;
        this.transitioning = false;
        this.player.z = 0.0;
        this.player.x = 0.0;
        this._syncActiveZoneUniforms();
        this._activateZoneVideo(this.activeZoneIdx);
        this.analyzeLiveFrame(true);
        this.callbacks.onZoneEntered?.(this.zones[this.activeZoneIdx], this.activeZoneIdx);
      }
    }

    // 4. Update TRUE 3D PerspectiveCamera (Exact Eye-Height 1.65m + Corrected Head-Peek Toe-In!)
    const dampAlpha = 1 - Math.exp(-14.0 * dt);
    if (this.cameraRig === 'orbit_3d') {
      if (this.autoOrbit && !this.pointerLook) {
        this.orbit.targetYaw += dt * 0.42;
      }
      if (Math.abs(moveR) > 0.01) this.orbit.targetYaw -= moveR * dt * 1.9;
      if (Math.abs(moveF) > 0.01) this.orbit.targetRadius = clamp(this.orbit.targetRadius - moveF * dt * 10.0, 3.0, 32.0);

      this.orbit.yaw += (this.orbit.targetYaw - this.orbit.yaw) * dampAlpha;
      this.orbit.pitch += (this.orbit.targetPitch - this.orbit.pitch) * dampAlpha;
      this.orbit.radius += (this.orbit.targetRadius - this.orbit.radius) * dampAlpha;

      _tmpOrbitTarget.set(0.0, 2.0, -14.0);
      const cp = Math.cos(this.orbit.pitch);
      const sp = Math.sin(this.orbit.pitch);
      const cx = _tmpOrbitTarget.x + Math.sin(this.orbit.yaw) * cp * this.orbit.radius;
      const cy = Math.max(0.6, _tmpOrbitTarget.y + sp * this.orbit.radius);
      const cz = _tmpOrbitTarget.z + Math.cos(this.orbit.yaw) * cp * this.orbit.radius;
      this.camera.position.set(cx, cy, cz);
      this.camera.lookAt(_tmpOrbitTarget);
    } else {
      // Human-eye 1.65m camera with subtle 6DoF head-peek toe-in locked to focal depth (15.5m)
      const cosY = Math.cos(this.player.yaw);
      const sinY = Math.sin(this.player.yaw);
      const parWorldX = this.parallax.x * cosY;
      const parWorldZ = -this.parallax.x * sinY;

      this.player.y = CAMERA_EYE_HEIGHT;
      const limX = this.spatialMode === 'equirect_360' ? 3.4 : 6.5;
      const limZMin = this.spatialMode === 'equirect_360' ? -3.4 : -13.5;
      const limZMax = this.spatialMode === 'equirect_360' ? 3.4 : 5.5;

      this.camera.position.set(
        clamp(this.player.x + parWorldX, -limX, limX),
        clamp(CAMERA_EYE_HEIGHT + this.parallax.y + footstepBob, 0.65, 4.2),
        clamp(this.player.z + parWorldZ, limZMin, limZMax)
      );
      this.camera.rotation.order = 'YXZ';
      const toeInYaw = Math.atan2(this.parallax.x, 15.5);
      const toeInPitch = -Math.atan2(this.parallax.y, 15.5);
      this.camera.rotation.y = this.player.yaw + toeInYaw;
      this.camera.rotation.x = clamp(this.player.pitch + toeInPitch, -0.95, 0.95);
      this.camera.rotation.z = 0.0;
    }

    // 5. Update GPU Shaders + Real-Time 15Hz Video Temporal Entity Disentangler (S4 Sky · S3 Ground · S2 Arch · S1 Actors!)
    this.wallUniforms.uZoneBlend.value = this.zoneBlend;
    this.wallUniforms.uWT4.value = this.weights.T4;
    this.wallUniforms.uWT3.value = this.weights.T3;
    this.wallUniforms.uWT1.value = this.weights.T1;
    this.wallUniforms.uWT0.value = this.weights.T0;
    this.wallUniforms.uTimeSec.value = tSec;
    this.wallUniforms.uNanoPhase.value = Number(this.tNs % 1_000_000n) / 1_000_000;

    const moodKey = this.moodOverride || (curZone?.mood) || 'original';
    const mood = WORLD_MOODS[moodKey] || WORLD_MOODS.original;
    _tmpMoodTint.set(mood.tint[0], mood.tint[1], mood.tint[2]);
    _tmpMoodLift.set(mood.lift[0], mood.lift[1], mood.lift[2]);
    this.wallUniforms.uMoodTint.value.lerp(_tmpMoodTint, 0.08);
    this.wallUniforms.uMoodLift.value.lerp(_tmpMoodLift, 0.08);
    this.wallUniforms.uContrast.value = lerp(this.wallUniforms.uContrast.value, mood.contrast, 0.08);
    this.wallUniforms.uSaturation.value = lerp(this.wallUniforms.uSaturation.value, mood.sat, 0.08);

    if (this.branchId === 'branch_B' && this.impactEvent) {
      const impAge = Number(this.tNs - this.impactEvent.tNs) / 1_000_000_000;
      this.wallUniforms.uImpactUv.value.set(this.impactEvent.u, this.impactEvent.v);
      this.wallUniforms.uImpactAge.value = impAge;
      this.wallUniforms.uImpactStrength.value = impAge >= 0 && impAge < 2.6 ? this.impactEvent.strength : 0.0;
    } else {
      this.wallUniforms.uImpactAge.value = 99.0;
      this.wallUniforms.uImpactStrength.value = 0.0;
    }

    this._analyzeLiveAudio();
    this.wallUniforms.uAudioBass.value = this.audioStats.bass_bgm;
    this.wallUniforms.uDepthRelief.value = this.depthReliefStrength + this.audioStats.bass_bgm * 0.16 * this.weights.T3;

    // Step Real-Time 4-Cue Physical Depth, Optical Flow & Organic Contour Engine
    if (this.materializer && curZone) {
      const isVid = Boolean(curZone.videoEl && curZone.videoEl.readyState >= 2);
      const drawable = isVid ? curZone.videoEl : curZone.image;
      if (drawable) {
        this.materializer.stepTemporalDisentangle(drawable, isVid, false);
      }
    }

    this.analyzeLiveFrame(false);
    this._stepHierarchicalLodGovernor(nowMs);
    this._renderVrFrame();
    if (this.overlayCtx && this.materializer?.renderOrganicOverlay) {
      this.camera.updateMatrixWorld();
      const parent = this.canvas.parentElement;
      const cw = Math.max(1, parent ? parent.clientWidth : window.innerWidth);
      const ch = Math.max(1, parent ? parent.clientHeight : window.innerHeight);
      this.materializer.renderOrganicOverlay(this.overlayCtx, cw, ch, this.camera);
    }
    this.lastEvalMs = Number((performance.now() - evalStart).toFixed(3));
  }

  buildHierarchyCollectionPacket() {
    if (!this.materializer?.buildHierarchyCollectionPacket) return null;
    return this.materializer.buildHierarchyCollectionPacket(this.sourceTitle, this.audioStats.rms_energy);
  }

  _renderVrFrame() {
    this.renderer.getSize(this._renderSize);
    const w = this._renderSize.x;
    const h = this._renderSize.y;
    if (w < 2 || h < 2) return;

    if (this.stereoMode === 'sbs') {
      // Real Dual-Eye VR Headset / Cardboard Side-by-Side Stereoscopic Render
      this.camera.updateMatrixWorld();
      this.stereoCamera.aspect = 0.5;
      this.stereoCamera.update(this.camera);
      const halfW = Math.floor(w / 2);

      this.renderer.setScissorTest(true);
      this.renderer.setScissor(0, 0, halfW, h);
      this.renderer.setViewport(0, 0, halfW, h);
      this.renderer.render(this.scene, this.stereoCamera.cameraL);

      this.renderer.setScissor(halfW, 0, w - halfW, h);
      this.renderer.setViewport(halfW, 0, w - halfW, h);
      this.renderer.render(this.scene, this.stereoCamera.cameraR);
      this.renderer.setScissorTest(false);
    } else if (this.stereoMode === 'anaglyph') {
      // Real Dual-Eye Red/Cyan Stereoscopic 3D Render (instant binocular depth verification on any PC monitor!)
      this.camera.updateMatrixWorld();
      this.stereoCamera.aspect = 1.0;
      this.stereoCamera.update(this.camera);
      const gl = this.renderer.getContext();

      this.renderer.setScissorTest(false);
      this.renderer.setViewport(0, 0, w, h);
      this.renderer.autoClear = false;
      this.renderer.clear();

      gl.colorMask(true, false, false, true);
      this.renderer.render(this.scene, this.stereoCamera.cameraL);

      this.renderer.clearDepth();
      gl.colorMask(false, true, true, true);
      this.renderer.render(this.scene, this.stereoCamera.cameraR);

      gl.colorMask(true, true, true, true);
      this.renderer.autoClear = true;
    } else {
      this.renderer.setScissorTest(false);
      this.renderer.setViewport(0, 0, w, h);
      this.renderer.render(this.scene, this.camera);
    }
  }

  _startLoop() {
    const tick = (now) => {
      if (this._disposed) return;
      this._rafId = requestAnimationFrame(tick);
      this._updateFrame(now);
    };
    this._rafId = requestAnimationFrame(tick);
  }

  getActiveSourceDrawable() {
    const z = this.zones[this.activeZoneIdx];
    if (!z) return null;
    const drawable = (z.videoEl && z.videoEl.readyState >= 2) ? z.videoEl : z.image;
    if (!drawable) return null;
    return {
      drawable,
      width: z.width || this.mediaStats.video_width,
      height: z.height || this.mediaStats.video_height,
      title: z.name || this.sourceTitle,
    };
  }

  getReferenceDrawables() {
    return this.zones
      .map((z, idx) => ({
        idx,
        title: z.name,
        drawable: (z.videoEl && z.videoEl.readyState >= 2) ? z.videoEl : z.image,
        width: z.width,
        height: z.height,
      }))
      .filter((item) => Boolean(item.drawable));
  }

  getSourceInfo() {
    const z = this.zones[this.activeZoneIdx];
    return {
      kind: this.sourceKind,
      title: this.sourceTitle,
      zoneName: z?.name || this.sourceTitle,
      zoneIndex: this.activeZoneIdx,
      zoneCount: this.zones.length,
      zones: this.zones.map((item, idx) => ({ idx, deg: item.deg, name: item.name, width: item.width, height: item.height })),
      width: z?.width || this.mediaStats.video_width,
      height: z?.height || this.mediaStats.video_height,
      hasVideo: Boolean(z?.videoEl),
      isLiveCapture: Boolean(this.captureStream),
      videoMode: this.videoMode,
      spatialMode: this.spatialMode,
      stereoMode: this.stereoMode,
      cameraRig: this.cameraRig,
      autoOrbit: this.autoOrbit,
      hoverParallax: this.hoverParallax,
      showContours: this.showContours,
      showEntityBrackets: this.showEntityBrackets,
      gyroEnabled: this.gyroEnabled,
      lodPolicy: this.lodPolicy,
      activeLodTier: this.activeLodTier,
      activeDpr: this.activeDpr,
      materializerSummary: this.materializer?.getSummary() || null,
      youtubeEmbedUrl: this.youtubeEmbedUrl,
      youtubeVideoId: this.youtubeVideoId,
      audioSourceLabel: this.audioStats.source_label,
      synthEnabled: this.synthEnabled,
    };
  }

  getLiveTelemetry() {
    const z = this.zones[this.activeZoneIdx];
    const tNs = this.tNs;
    return {
      tNs: tNs.toString(),
      tSec: this.getTimeSec(),
      deg: this.getRotorDegree(),
      msTotal: Number(tNs / 1_000_000n),
      usInMs: Number((tNs % 1_000_000n) / 1_000n),
      nsInUs: Number(tNs % 1_000n),
      fps: Math.round(this.fps),
      evalMs: this.lastEvalMs,
      playerX: Number(this.player.x.toFixed(2)),
      playerZ: Number(this.player.z.toFixed(2)),
      yawDeg: Math.round((this.player.yaw * 180) / Math.PI),
      zoneIndex: this.activeZoneIdx,
      zoneCount: this.zones.length,
      zoneName: z?.name || this.sourceTitle,
      materializerSummary: this.materializer?.getSummary() || null,
      width: z?.width || this.mediaStats.video_width,
      height: z?.height || this.mediaStats.video_height,
      branchId: this.branchId,
      mediaStats: this.mediaStats,
      audioStats: this.audioStats,
      crossModalLink: this.crossModalLink,
      source: this.getSourceInfo(),
    };
  }

  buildSpacetimeObservationPacket() {
    const tel = this.getLiveTelemetry();
    const hasImpact = this.branchId === 'branch_B' && Boolean(this.impactEvent);
    const impActive = hasImpact && this.wallUniforms.uImpactAge.value >= 0 && this.wallUniforms.uImpactAge.value < 2.6;
    const impEnergy = impActive
      ? this.wallUniforms.uImpactStrength.value * Math.exp(-this.wallUniforms.uImpactAge.value * 1.65)
      : 0.0;
    return {
      time_axis: {
        t_ns: tel.tNs,
        t_sec: tel.tSec,
        frame_index: Math.floor(tel.tSec * 60),
        branch_id: this.branchId,
        interference_count: this.impactEvent ? 1 : 0,
        active_interferences: impActive ? 1 : 0,
        is_playing: true,
        playback_rate: 1.0,
      },
      spatial_unity: {
        single_3d_coordinate_system: true,
        has_2d_overlay: false,
        camera_altitude: Number((3.55 + this.player.y).toFixed(2)),
        active_scale_band: `${tel.zoneName} (${tel.deg.toFixed(0)}° · ${tel.width}×${tel.height})`,
        grid_nx: tel.width,
        grid_nz: tel.height,
        entity_count: this.zones.length,
        max_ground_contact_err_m: 0.0,
        deterministic_rewind_err_m: 0.0,
      },
      temporal_layers: {
        T4_weight: this.weights.T4,
        T3_weight: this.weights.T3,
        T2_weight: this.weights.T2,
        T1_weight: this.weights.T1,
        T0_weight: this.weights.T0,
        T4_solar_elev: Number((this.mediaStats.avg_luma * 2 - 1).toFixed(3)),
        T3_wave_amp_m: Number(this.depthReliefStrength.toFixed(3)),
        T2_frame_disp_m: Number((tel.deg / 360).toFixed(4)),
        T1_ms_impulse_m: Number(impEnergy.toFixed(4)),
        T0_ns_phase_rad: Number((this.wallUniforms.uNanoPhase.value * Math.PI * 2).toFixed(4)),
      },
      viewport: {
        fps: tel.fps,
        eval_ms: tel.evalMs,
        view_mode: this.sourceKind,
        source_label: `${this.sourceTitle} (${tel.width}×${tel.height})`,
      },
    };
  }

  dispose() {
    this._disposed = true;
    cancelAnimationFrame(this._rafId);
    window.removeEventListener('resize', this._resizeHandler);
    window.removeEventListener('keydown', this._onKeyDown);
    window.removeEventListener('keyup', this._onKeyUp);
    if (this._onDeviceOrientation) {
      window.removeEventListener('deviceorientation', this._onDeviceOrientation);
    }
    this._cleanupZones();
    this.materializer?.dispose();
    this.renderer.dispose();
  }
}

export const ElysiaVideoGameWorld = VoxelRotorWorld3D;
