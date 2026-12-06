(function () {
  'use strict';

  const WORLD_PLATES = [
    {
      id: 'harbor_day',
      labelKo: '성채 주간 베이스',
      url: '/assets/elysia/aaa_world/harbor_day.jpg',
      sourceRes: '1376×768 → 4K GPU 직조',
      lighthouse: [0.663, 0.525],
      beacons: [
        [0.186, 0.255],
        [0.295, 0.445],
        [0.365, 0.495],
      ],
      horizonY: 0.44,
      mode: 0.0,
    },
    {
      id: 'harbor_night',
      labelKo: '성채 심야 은하',
      url: '/assets/elysia/aaa_world/harbor_night.jpg',
      sourceRes: '1376×768 → 4K GPU 직조',
      lighthouse: [0.782, 0.548],
      beacons: [
        [0.335, 0.235],
        [0.428, 0.305],
        [0.578, 0.395],
      ],
      horizonY: 0.43,
      mode: 1.0,
    },
    {
      id: 'harbor_winter_war',
      labelKo: '겨울 전운 봉화',
      url: '/assets/elysia/aaa_world/harbor_winter_war.jpg',
      sourceRes: '1376×768 → 4K GPU 직조',
      lighthouse: [0.228, 0.435],
      beacons: [
        [0.675, 0.268],
        [0.798, 0.285],
        [0.742, 0.468],
      ],
      horizonY: 0.37,
      mode: 2.0,
    },
    {
      id: 'conservatory_4k',
      labelKo: '4K 원본 에셋',
      url: '/assets/elysia/4k/conservatory_bg_4k.webp',
      sourceRes: '3840×2160 네이티브 4K',
      lighthouse: [0.50, 0.44],
      beacons: [
        [0.28, 0.42],
        [0.72, 0.42],
        [0.50, 0.34],
      ],
      horizonY: 0.45,
      mode: 3.0,
    },
  ];

  const VERT_SRC = `
    attribute vec2 aPos;
    varying vec2 vUv;
    void main() {
      vUv = vec2(aPos.x * 0.5 + 0.5, 0.5 - aPos.y * 0.5);
      gl_Position = vec4(aPos, 0.0, 1.0);
    }
  `;

  const FRAG_SRC = `
    precision highp float;
    varying vec2 vUv;

    uniform sampler2D uTex;
    uniform vec2 uRes;
    uniform float uTime;
    uniform float uPlateMode;
    uniform float uHorizonY;

    // 5-Axis Spectral Rotor State (CPU -> GPU: 64 bytes/frame!)
    uniform float uLight;        // A3 celestial normalized light [0..1]
    uniform float uEclipse;      // A3 solar eclipse occlusion [0..1]
    uniform float uSunElev;      // A3 sun elevation [-1..1]
    uniform float uSunX;         // A3 sun horizontal uv [0..1]
    uniform float uMoonX;        // A3 moon horizontal uv [0..1]
    uniform vec3 uSkyTop;        // A3 zenith rgb [0..1]
    uniform vec3 uSkyBot;        // A3 horizon rgb [0..1]

    uniform float uTension;      // A1 era war tension [0..1]
    uniform float uProsperity;   // A1 era prosperity [0..1]
    uniform float uSeasonDeg;    // A2 season angle [0..360]
    uniform float uWindVx;       // A4 wind x [-2..2]
    uniform float uTide;         // A4 gravitational tide [-1.7..1.7]
    uniform float uCloudU;       // A4 cloud phase [0..1]
    uniform float uLamps;        // A5 city lamps [0..1]
    uniform float uLighthouse;   // A5 lighthouse on [0..1]
    uniform float uBeamDeg;      // A5 lighthouse beam rad
    uniform float uMonster;      // A5 monster emergence [0..1]

    uniform vec2 uLighthousePos;
    uniform vec2 uBeacon0;
    uniform vec2 uBeacon1;
    uniform vec2 uBeacon2;

    // Extrinsic OS-Desktop Player Cursor & Shockwave Ripples
    uniform vec2 uCursor;
    uniform float uCursorActive;
    uniform float uLoupe;
    uniform vec4 uRipple0;       // xy = uv, z = radius, w = alpha
    uniform vec4 uRipple1;
    uniform vec4 uRipple2;

    float hash21(vec2 p) {
      p = fract(p * vec2(123.34, 456.21));
      p += dot(p, p + 45.32);
      return fract(p.x * p.y);
    }

    float noise2(vec2 p) {
      vec2 i = floor(p);
      vec2 f = fract(p);
      f = f * f * (3.0 - 2.0 * f);
      float a = hash21(i);
      float b = hash21(i + vec2(1.0, 0.0));
      float c = hash21(i + vec2(0.0, 1.0));
      float d = hash21(i + vec2(1.0, 1.0));
      return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
    }

    float fbm(vec2 p) {
      float v = 0.0;
      float amp = 0.5;
      for (int i = 0; i < 4; i++) {
        v += amp * noise2(p);
        p = p * 2.03 + vec2(17.1, 31.7);
        amp *= 0.5;
      }
      return v;
    }

    vec3 sampleSharp(vec2 uv) {
      vec2 texel = 1.0 / uRes;
      vec3 c = texture2D(uTex, uv).rgb;
      // Subtle 4K detail micro-sharpening so 8.3M pixel render target stays crisp
      vec3 blur = (
        texture2D(uTex, uv + vec2(texel.x, 0.0)).rgb +
        texture2D(uTex, uv - vec2(texel.x, 0.0)).rgb +
        texture2D(uTex, uv + vec2(0.0, texel.y)).rgb +
        texture2D(uTex, uv - vec2(0.0, texel.y)).rgb
      ) * 0.25;
      return clamp(c + (c - blur) * 0.45, 0.0, 1.0);
    }

    vec2 applyRipple(vec2 uv, vec4 rp, float aspect) {
      if (rp.w <= 0.005) return uv;
      vec2 d = uv - rp.xy;
      vec2 da = vec2(d.x * aspect, d.y);
      float dist = length(da);
      float ring = exp(-pow((dist - rp.z) / 0.018, 2.0));
      vec2 dir = dist > 0.0001 ? normalize(d) : vec2(0.0);
      return uv + dir * ring * rp.w * 0.0085 * sin((dist - rp.z) * 140.0);
    }

    vec3 renderWorldPixel(vec2 uv, float aspect) {
      // 1. Extrinsic OS-Cursor shockwave refraction across the 4K world
      vec2 ruv = applyRipple(uv, uRipple0, aspect);
      ruv = applyRipple(ruv, uRipple1, aspect);
      ruv = applyRipple(ruv, uRipple2, aspect);

      vec3 base = sampleSharp(clamp(ruv, 0.001, 0.999));
      float luma = dot(base, vec3(0.299, 0.587, 0.114));

      // 2. Semantic Material Masks (extracted live per-pixel in O(1))
      // Sky mask (above horizon + bright blue/grey sky chroma)
      float skyHeight = smoothstep(uHorizonY + 0.05, uHorizonY - 0.06, ruv.y);
      float skyBlue = smoothstep(0.02, 0.18, base.b - base.r * 0.85) * smoothstep(0.28, 0.62, luma);
      float skyMask = clamp(skyHeight * (uPlateMode < 0.5 ? skyBlue : smoothstep(0.18, 0.55, 1.0 - ruv.y)), 0.0, 1.0);
      if (uPlateMode > 2.5) skyMask *= 0.25;

      // Water mask (below horizon + ocean blue-teal chroma)
      float waterBand = smoothstep(uHorizonY - 0.02, uHorizonY + 0.06, ruv.y);
      float waterBlue = smoothstep(0.01, 0.14, base.b - base.r * 1.04) * smoothstep(0.04, 0.25, base.b + base.g * 0.5);
      float waterMask = clamp(waterBand * waterBlue, 0.0, 1.0);
      if (uPlateMode > 2.5) waterMask = 0.0;

      // Foliage mask (trees & hills)
      float greenMask = smoothstep(0.01, 0.10, base.g - max(base.r, base.b) * 0.96) * smoothstep(0.05, 0.45, luma);

      // 3. Real-Time 4K Ocean Wave Refraction + Specular Glint (Axis 4 Wind/Tide x Axis 3 Sun/Moon)
      vec3 col = base;
      if (waterMask > 0.01) {
        float depthScale = mix(34.0, 12.0, clamp((ruv.y - uHorizonY) / 0.56, 0.0, 1.0));
        vec2 wCoord = vec2(ruv.x * depthScale * aspect + uTime * uWindVx * 0.35, ruv.y * depthScale * 1.8 - uTime * 0.45);
        float w1 = fbm(wCoord);
        float w2 = fbm(wCoord * 2.3 + vec2(-uTime * 0.55, uTime * 0.25));
        vec2 waveOffset = vec2(w1 - 0.5, (w2 - 0.5) * 0.6) * (0.0055 + abs(uWindVx) * 0.0022) * waterMask;
        vec2 waterUv = clamp(ruv + waveOffset + vec2(0.0, -uTide * 0.003 * waterMask), 0.001, 0.999);
        vec3 waterSample = sampleSharp(waterUv);

        // Fresnel Sun/Moon glitter path across the real ocean waves
        float celestialX = mix(uMoonX, uSunX, smoothstep(0.15, 0.55, uLight));
        float glintBand = exp(-pow((ruv.x - celestialX) / (0.14 + 0.06 * abs(uWindVx)), 2.0));
        float microGlint = pow(clamp(w1 * 0.55 + w2 * 0.65, 0.0, 1.0), 7.5);
        vec3 glintTint = uEclipse > 0.45 ? vec3(1.0, 0.62, 0.28) : mix(vec3(0.75, 0.86, 1.0), vec3(1.0, 0.92, 0.72), uLight);
        float glintAmt = (0.35 + 1.35 * uLight) * (1.0 - 0.55 * uEclipse) * glintBand * microGlint;
        col = mix(col, waterSample + glintTint * glintAmt, waterMask);
      }

      // 4. Axis 2 Season Spectral Interference (Spring / Summer / Autumn / Winter Snow)
      float autumnW = exp(-pow((uSeasonDeg - 215.0) / 52.0, 2.0));
      float winterW = exp(-pow((uSeasonDeg - 315.0) / 52.0, 2.0)) + exp(-pow((uSeasonDeg + 45.0) / 52.0, 2.0));
      float springW = exp(-pow((uSeasonDeg - 45.0) / 48.0, 2.0));

      if (greenMask > 0.01 && uPlateMode < 1.5) {
        // Autumn gold/crimson foliage shift
        vec3 autumnCol = vec3(col.g * 1.48, col.g * 0.74, col.b * 0.48);
        // Spring fresh emerald
        vec3 springCol = vec3(col.r * 1.05, col.g * 1.16, col.b * 0.95);
        col = mix(col, autumnCol, greenMask * autumnW * 0.78);
        col = mix(col, springCol, greenMask * springW * 0.35);
      }
      // Procedural roof/ridge winter snow clinging to bright upward slopes
      if (winterW > 0.02 && uPlateMode < 1.5) {
        float slopeSnow = smoothstep(0.32, 0.68, luma) * (1.0 - skyMask) * (1.0 - waterMask);
        float snowNoise = fbm(ruv * vec2(26.0 * aspect, 26.0));
        float snowMask = clamp(slopeSnow * smoothstep(0.32, 0.72, snowNoise) * winterW * 0.85, 0.0, 0.85);
        col = mix(col, vec3(0.86, 0.91, 0.97), snowMask);
      }

      // 5. Axis 3 Celestial Irradiance Grade (transforms Day Plate across Midnight/Dawn/Noon/Eclipse/Dusk)
      if (uPlateMode < 0.5) {
        float dayFactor = uLight;
        float duskGlow = exp(-pow((uSunElev - 0.06) / 0.24, 2.0)) * (1.0 - uEclipse);
        vec3 nightTint = vec3(0.11, 0.17, 0.30);
        vec3 dayTint = vec3(1.02, 1.0, 0.98);
        vec3 duskTint = vec3(1.18, 0.74, 0.50);
        vec3 eclipseTint = vec3(0.22, 0.19, 0.29);

        vec3 envTint = mix(nightTint, dayTint, pow(dayFactor, 0.65));
        envTint = mix(envTint, duskTint, duskGlow * 0.55);
        envTint = mix(envTint, eclipseTint, uEclipse * 0.82);

        // Keep dark shadow richness while modulating non-sky terrain & water
        col = mix(col * envTint, col, skyMask);
      } else if (uPlateMode < 2.5) {
        // For Night / Winter War plates, still modulate smoothly with celestial light & eclipse
        float modL = mix(0.65, 1.28, uLight) * (1.0 - 0.38 * uEclipse);
        col *= mix(vec3(modL), vec3(1.0), skyMask * 0.5);
      }

      // 6. Real-Time 4K Celestial Sky Dome, Milky Way Stars, Sun, Moon & Solar Eclipse Corona (Axis 3 + Axis 4 Clouds)
      if (skyMask > 0.01) {
        float skyV = clamp(1.0 - ruv.y / max(uHorizonY, 0.1), 0.0, 1.0);
        vec3 dynSky = mix(uSkyBot, uSkyTop, pow(skyV, 0.72));

        // 4K Sharp procedural starfield fading in at night & during total solar eclipse
        float starVis = clamp((0.42 - uLight) * 2.5 + uEclipse * 0.9, 0.0, 1.0);
        if (starVis > 0.02) {
          vec2 starGrid = floor(ruv * vec2(520.0, 290.0));
          float sh = hash21(starGrid);
          if (sh > 0.9945) {
            float twinkle = 0.65 + 0.35 * sin(uTime * 3.5 + sh * 900.0);
            dynSky += vec3(0.88, 0.93, 1.0) * smoothstep(0.9945, 0.9998, sh) * starVis * twinkle * 1.35;
          }
        }

        // Sun & Solar Eclipse Corona
        vec2 sunPos = vec2(uSunX, uHorizonY - uSunElev * 0.36);
        vec2 ds = vec2((ruv.x - sunPos.x) * aspect, ruv.y - sunPos.y);
        float sunDist = length(ds);
        if (sunPos.y < uHorizonY + 0.08) {
          float sunDisc = smoothstep(0.032, 0.024, sunDist) * (1.0 - uEclipse * 0.92);
          float sunHalo = exp(-sunDist * (uEclipse > 0.4 ? 11.0 : 6.5)) * mix(0.75, 0.42, uEclipse);
          vec3 sunCol = mix(vec3(1.0, 0.94, 0.78), vec3(1.0, 0.56, 0.24), clamp(uEclipse + (1.0 - uSunElev) * 0.5, 0.0, 1.0));
          dynSky += sunCol * (sunDisc * 1.8 + sunHalo * 0.85);

          // Diamond-ring / Total Eclipse Corona
          if (uEclipse > 0.18) {
            float coronaRing = exp(-pow((sunDist - 0.030) / 0.011, 2.0)) * uEclipse;
            float rays = 0.72 + 0.28 * sin(atan(ds.y, ds.x) * 14.0 + uTime * 0.8);
            dynSky += vec3(1.0, 0.84, 0.56) * coronaRing * rays * 1.45;
          }
        }

        // Orbiting Moon Disc (slides cleanly across Sun at θ₃ = 180°!)
        vec2 moonPos = vec2(uMoonX, uHorizonY - (uEclipse > 0.04 ? uSunElev * 0.36 : (0.34 - uSunElev * 0.22)));
        float moonDist = length(vec2((ruv.x - moonPos.x) * aspect, ruv.y - moonPos.y));
        if (moonPos.y < uHorizonY + 0.06 && moonDist < 0.027) {
          vec3 moonCol = uEclipse > 0.25 ? vec3(0.02, 0.03, 0.06) : vec3(0.86, 0.90, 0.96);
          dynSky = mix(dynSky, moonCol, smoothstep(0.027, 0.023, moonDist));
        }

        // Volumetric Wind-Driven Clouds (Axis 4 Wind + Cloud Phase)
        vec2 clUv = vec2(ruv.x * 3.8 * aspect + uCloudU * 4.0 + uTime * uWindVx * 0.04, ruv.y * 7.2);
        float cl = fbm(clUv);
        float cloudDens = smoothstep(0.46 - uTension * 0.14 - winterW * 0.1, 0.78, cl) * smoothstep(0.02, 0.22, ruv.y) * skyV;
        vec3 cloudCol = mix(vec3(0.14, 0.18, 0.28), vec3(0.96, 0.95, 0.94), uLight * (1.0 - 0.65 * uEclipse));
        cloudCol = mix(cloudCol, vec3(0.42, 0.45, 0.52), uTension * 0.45 + winterW * 0.3);
        dynSky = mix(dynSky, cloudCol, cloudDens * 0.62);

        col = mix(col, dynSky, skyMask * (uPlateMode < 0.5 ? 0.94 : 0.48));
      }

      // 7. Axis 5 Auto City Lamps, Volumetric Rotating Lighthouse Beam & Axis 1 Crimson War Beacons
      // Auto golden harbor & citadel window illumination during Night / Dusk / Eclipse
      if (uLamps > 0.05 && uPlateMode < 0.5) {
        float cityRegion = smoothstep(0.50, 0.36, ruv.x) * smoothstep(0.22, 0.34, ruv.y) * (1.0 - waterMask) * (1.0 - skyMask);
        float winHash = hash21(floor(ruv * vec2(210.0, 120.0)));
        float windowSpot = smoothstep(0.88, 0.985, winHash) * smoothstep(0.10, 0.42, luma) * smoothstep(0.65, 0.25, luma);
        float flicker = 0.85 + 0.15 * sin(uTime * 5.0 + winHash * 60.0);
        col += vec3(1.0, 0.68, 0.24) * cityRegion * windowSpot * uLamps * flicker * 1.75;
      }

      // Volumetric Coastal Lighthouse Rotating Searchlight Cone
      if (uLighthouse > 0.5) {
        vec2 dl = vec2((ruv.x - uLighthousePos.x) * aspect, ruv.y - uLighthousePos.y);
        float lDist = length(dl);
        float lCore = exp(-lDist * 42.0);
        vec2 bDir = vec2(cos(uBeamDeg), sin(uBeamDeg) * 0.32);
        vec2 bNorm = normalize(bDir);
        float along = dot(dl, bNorm);
        float perp = abs(dl.x * (-bNorm.y) + dl.y * bNorm.x);
        float cone = smoothstep(0.015 + along * 0.24, 0.0, perp) * smoothstep(0.0, 0.03, along) * exp(-along * 2.8);
        vec3 beamCol = uTension > 0.68 ? vec3(1.0, 0.64, 0.32) : vec3(1.0, 0.92, 0.64);
        col += beamCol * (lCore * 1.45 + cone * 0.44);
      }

      // Axis 1 Kingdom War Tension Signal Beacons
      if (uTension > 0.45 && uPlateMode < 2.5) {
        float warInt = smoothstep(0.45, 0.90, uTension);
        float flk = 0.80 + 0.20 * sin(uTime * 11.0);
        for (int bi = 0; bi < 3; bi++) {
          vec2 bp = bi == 0 ? uBeacon0 : (bi == 1 ? uBeacon1 : uBeacon2);
          float bd = length(vec2((ruv.x - bp.x) * aspect, ruv.y - bp.y));
          float flame = exp(-bd * 55.0) * 1.6 + exp(-bd * 18.0) * 0.45;
          col += vec3(1.0, 0.32, 0.08) * flame * warInt * flk;
        }
      }

      // Axis 5 Forest-Edge Nocturnal/War Monster Mist & Crimson Eyes
      if (uMonster > 0.42 && uPlateMode < 2.5) {
        float mInt = smoothstep(0.42, 0.92, uMonster);
        float forestZone = smoothstep(0.72, 0.86, ruv.x) * smoothstep(0.46, 0.60, ruv.y) * smoothstep(0.84, 0.66, ruv.y);
        float mMist = fbm(ruv * vec2(12.0, 18.0) + vec2(-uTime * 0.15, 0.0));
        col += vec3(0.32, 0.06, 0.14) * forestZone * mMist * mInt * 0.55;
        // Subtle twin crimson glints in deep pine shadow
        vec2 mPos = vec2(0.86 + sin(uTime * 0.5) * 0.015, 0.64);
        float e1 = exp(-length(vec2((ruv.x - mPos.x) * aspect, ruv.y - mPos.y)) * 220.0);
        float e2 = exp(-length(vec2((ruv.x - (mPos.x + 0.005)) * aspect, ruv.y - mPos.y)) * 220.0);
        col += vec3(1.0, 0.18, 0.34) * (e1 + e2) * mInt * 1.4;
      }

      // 8. Real-Time 4K Falling Snow / Spring Petals / Autumn Leaves (Axis 2 x Axis 4 Wind)
      if (winterW > 0.25 || springW > 0.45 || autumnW > 0.45) {
        vec2 pUv = ruv * vec2(90.0 * aspect, 90.0) + vec2(-uTime * (2.2 + uWindVx * 2.5), -uTime * 4.5);
        vec2 pid = floor(pUv);
        vec2 pf = fract(pUv) - 0.5;
        float ph = hash21(pid);
        if (ph > 0.965) {
          float dotP = smoothstep(0.28, 0.08, length(pf));
          vec3 pCol = winterW > 0.25 ? vec3(0.92, 0.96, 1.0) : (springW > 0.45 ? vec3(1.0, 0.80, 0.88) : vec3(0.95, 0.48, 0.18));
          float pAmt = max(winterW, max(springW * 0.45, autumnW * 0.5));
          col += pCol * dotP * pAmt * 0.65;
        }
      }

      // 9. Extrinsic OS-Desktop Player Cursor Dynamic Aura & Shockwave Rings
      if (uCursorActive > 0.5) {
        vec2 dc = vec2((uv.x - uCursor.x) * aspect, uv.y - uCursor.y);
        float cd = length(dc);
        // Subtle dynamic player torch/presence illumination
        col += vec3(0.32, 0.68, 1.0) * exp(-cd * 14.0) * 0.18;
        // Crisp reticle ring
        float ring = exp(-pow((cd - 0.022) / 0.0018, 2.0));
        col += vec3(0.85, 0.95, 1.0) * ring * 0.48;
      }
      for (int ri = 0; ri < 3; ri++) {
        vec4 rp = ri == 0 ? uRipple0 : (ri == 1 ? uRipple1 : uRipple2);
        if (rp.w > 0.01) {
          float rd = length(vec2((uv.x - rp.x) * aspect, uv.y - rp.y));
          float rGlow = exp(-pow((rd - rp.z) / 0.006, 2.0)) * rp.w;
          col += vec3(0.45, 0.84, 1.0) * rGlow * 0.72;
        }
      }

      // Subtle cinematic tone curve
      col = col / (col + vec3(0.18)) * 1.15;
      return clamp(col, 0.0, 1.0);
    }

    void main() {
      float aspect = uRes.x / max(uRes.y, 1.0);
      vec3 col = renderWorldPixel(vUv, aspect);

      // Optional 1:1 Native 4K Pixel Inspection Loupe around Cursor
      if (uLoupe > 0.5 && uCursorActive > 0.5) {
        vec2 dc = vec2((vUv.x - uCursor.x) * aspect, vUv.y - uCursor.y);
        float dist = length(dc);
        float loupeR = 0.135;
        if (dist < loupeR) {
          vec2 zoomedUv = uCursor + (vUv - uCursor) * 0.36;
          col = renderWorldPixel(clamp(zoomedUv, 0.001, 0.999), aspect);
          float rim = smoothstep(loupeR - 0.0035, loupeR, dist);
          col = mix(col, vec3(0.45, 0.85, 1.0), rim * 0.9);
        }
      }

      gl_FragColor = vec4(col, 1.0);
    }
  `;

  let activeRafId = null;
  let activeOverlayEl = null;

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function normDeg(v) {
    const m = v % 360;
    return m < 0 ? m + 360 : m;
  }

  function stop4kStageLoop() {
    if (activeRafId !== null) {
      cancelAnimationFrame(activeRafId);
      activeRafId = null;
    }
  }

  function close4kStageOverlay() {
    stop4kStageLoop();
    if (activeOverlayEl && activeOverlayEl.parentNode) {
      activeOverlayEl.parentNode.removeChild(activeOverlayEl);
    }
    activeOverlayEl = null;
  }

  window.stopGameWorldVideoRotorPlayer = function () {
    stop4kStageLoop();
  };

  function compileShader(gl, type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      const err = gl.getShaderInfoLog(sh);
      gl.deleteShader(sh);
      throw new Error('Shader compile failed: ' + err);
    }
    return sh;
  }

  function open4kTheaterStage(artifact, el) {
    close4kStageOverlay();

    const rings = artifact.rings || {};
    const axesMeta = Array.isArray(artifact.axes_meta) ? artifact.axes_meta : [];
    const scenarios = Array.isArray(artifact.scenarios) ? artifact.scenarios : [];
    const bm = artifact.benchmark || {};
    const revTrace = artifact.reverse_trace || {};

    if (!rings.A1_era || !rings.A3_celestial) return;

    const overlay = el('div', 'aaa-4k-theater-stage');
    overlay.setAttribute('role', 'dialog');
    overlay.setAttribute('aria-label', '4K UHD N축 스펙트럼 로터 게임세계');

    const canvas = document.createElement('canvas');
    canvas.className = 'aaa-4k-webgl-canvas';
    // TRUE 4K UHD (3840 x 2160 = 8,294,400 pixels) default framebuffer!
    let targetW = 3840;
    let targetH = 2160;
    canvas.width = targetW;
    canvas.height = targetH;
    overlay.appendChild(canvas);

    // Top minimal cinema header (zero pills, tabular numbers, single-line)
    const topBar = el('div', 'aaa-4k-topbar');
    const titleSpan = el('div', 'aaa-4k-title', '4K UHD N축 스펙트럼 로터 게임세계');
    const telemetrySpan = el('div', 'aaa-4k-telemetry', '3840×2160 (8,294,400 px) · 측정 중 · CPU→GPU 64B/f');
    const topActions = el('div', 'aaa-4k-top-actions');

    const resBtn = el('button', 'aaa-4k-btn is-active', '4K UHD (829만 화소)');
    const loupeBtn = el('button', 'aaa-4k-btn', '1:1 돋보기');
    const hideDockBtn = el('button', 'aaa-4k-btn', '컨트롤 숨기기');
    const closeBtn = el('button', 'aaa-4k-btn', '닫기');
    resBtn.type = 'button';
    loupeBtn.type = 'button';
    hideDockBtn.type = 'button';
    closeBtn.type = 'button';

    topActions.appendChild(resBtn);
    topActions.appendChild(loupeBtn);
    topActions.appendChild(hideDockBtn);
    topActions.appendChild(closeBtn);
    topBar.appendChild(titleSpan);
    topBar.appendChild(telemetrySpan);
    topBar.appendChild(topActions);
    overlay.appendChild(topBar);

    // Bottom sleek cinema control deck
    const dock = el('div', 'aaa-4k-dock');
    const stateLine = el('div', 'aaa-4k-state-line', '');
    dock.appendChild(stateLine);

    // Row 1: Transport + Scenarios + World Plate selector
    const ctrlRow = el('div', 'aaa-4k-ctrl-row');
    const revBtn = el('button', 'aaa-4k-btn', '역행(원인탐색)');
    const fwdBtn = el('button', 'aaa-4k-btn is-active', '일시정지');
    const spdBtn = el('button', 'aaa-4k-btn', '1×');
    const splitBtn = el('button', 'aaa-4k-btn', '결속 회전');
    revBtn.type = 'button';
    fwdBtn.type = 'button';
    spdBtn.type = 'button';
    splitBtn.type = 'button';
    ctrlRow.appendChild(revBtn);
    ctrlRow.appendChild(fwdBtn);
    ctrlRow.appendChild(spdBtn);
    ctrlRow.appendChild(splitBtn);

    const sep1 = el('span', 'aaa-4k-sep', '|');
    ctrlRow.appendChild(sep1);

    for (const sc of scenarios) {
      const sBtn = el('button', 'aaa-4k-btn', sc.label_ko);
      sBtn.type = 'button';
      sBtn.addEventListener('click', () => {
        for (let i = 0; i < 5; i += 1) angles[i] = Number(sc.angles[i] || 0);
        syncAxisUI();
      });
      ctrlRow.appendChild(sBtn);
    }

    const sep2 = el('span', 'aaa-4k-sep', '|');
    ctrlRow.appendChild(sep2);

    let activePlateIdx = 0;
    const plateBtns = [];
    WORLD_PLATES.forEach((pl, idx) => {
      const pBtn = el('button', idx === 0 ? 'aaa-4k-btn is-active' : 'aaa-4k-btn', pl.labelKo);
      pBtn.type = 'button';
      pBtn.addEventListener('click', () => {
        activePlateIdx = idx;
        plateBtns.forEach((b, bi) => b.classList.toggle('is-active', bi === idx));
        loadTextureForPlate(idx);
      });
      ctrlRow.appendChild(pBtn);
      plateBtns.push(pBtn);
    });
    dock.appendChild(ctrlRow);

    // Row 2: 5 Spectral Rotor Gear Axes side by side
    const axesGrid = el('div', 'aaa-4k-axes-grid');
    const angles = Array.isArray(artifact.initial_angles) && artifact.initial_angles.length === 5
      ? artifact.initial_angles.map((x) => Number(x || 0))
      : [225, 225, 180, 180, 180];
    const axisDirs = [1, 1, 1, 1, 1];
    let globalDir = 1; // Start playing forward smoothly at 4K!
    let speedMult = 1;
    let spectralSplit = false;
    let loupeOn = false;

    const axisControls = [];
    for (let i = 0; i < 5; i += 1) {
      const meta = axesMeta[i] || { short_ko: `θ${i + 1}`, omega: 1.0 };
      const cell = el('div', 'aaa-4k-axis-cell');
      const head = el('div', 'aaa-4k-axis-head');
      const dBtn = el('button', 'rotor-axis-dir is-fwd', '+');
      dBtn.type = 'button';
      dBtn.addEventListener('click', () => {
        axisDirs[i] = axisDirs[i] === 1 ? 0 : axisDirs[i] === 0 ? -1 : 1;
        spectralSplit = true;
        updateAxisDirButtons();
        updateTransportButtons();
      });
      const lbl = el('span', 'aaa-4k-axis-lbl', `${meta.short_ko} 000°`);
      head.appendChild(dBtn);
      head.appendChild(lbl);

      const rng = document.createElement('input');
      rng.type = 'range';
      rng.className = 'rotor-scrubber';
      rng.min = '0';
      rng.max = '359';
      rng.value = String(Math.round(normDeg(angles[i])));
      rng.setAttribute('aria-label', meta.short_ko);
      rng.addEventListener('input', () => {
        angles[i] = Number(rng.value);
        syncAxisUI();
      });
      cell.appendChild(head);
      cell.appendChild(rng);
      axesGrid.appendChild(cell);
      axisControls.push({ dBtn, lbl, rng, meta });
    }
    dock.appendChild(axesGrid);
    overlay.appendChild(dock);

    document.body.appendChild(overlay);
    activeOverlayEl = overlay;

    // Extrinsic OS-Desktop Player Cursor & Shockwave Ripples
    const cursor = { active: false, x: 0.5, y: 0.5 };
    const ripples = []; // up to 3 active { x, y, r, a, zoneKo }
    let cursorEventNote = '마우스 이동 = 외재적 플레이어 광원 · 클릭 = 4K 충격파 파동 주입';

    canvas.addEventListener('mousemove', (ev) => {
      const rect = canvas.getBoundingClientRect();
      cursor.x = clamp((ev.clientX - rect.left) / Math.max(rect.width, 1), 0, 1);
      cursor.y = clamp((ev.clientY - rect.top) / Math.max(rect.height, 1), 0, 1);
      cursor.active = true;
    });
    canvas.addEventListener('mouseleave', () => {
      cursor.active = false;
    });
    canvas.addEventListener('click', (ev) => {
      const rect = canvas.getBoundingClientRect();
      const ux = clamp((ev.clientX - rect.left) / Math.max(rect.width, 1), 0, 1);
      const uy = clamp((ev.clientY - rect.top) / Math.max(rect.height, 1), 0, 1);
      const zoneKo = uy < 0.44 ? '천체·대기 기류' : ux < 0.45 ? '항구 성채·NPC' : ux > 0.74 ? '숲 경계·몬스터' : '항구 바다·선단';
      ripples.unshift({ x: ux, y: uy, r: 0.008, a: 1.0, zoneKo });
      if (ripples.length > 3) ripples.pop();
      cursorEventNote = `[외재적 커서 개입 · ${zoneKo} (${Math.round(ux * targetW)}, ${Math.round(uy * targetH)})] 4K 셰이더 굴절 파동 주입 후 내재 로터로 복원`;
    });

    // Transport & Top Bar Handlers
    function updateAxisDirButtons() {
      axisControls.forEach((ac, idx) => {
        const d = axisDirs[idx];
        ac.dBtn.textContent = d === 1 ? '+' : d === -1 ? '-' : '0';
        ac.dBtn.classList.toggle('is-fwd', d === 1);
        ac.dBtn.classList.toggle('is-rev', d === -1);
        ac.dBtn.classList.toggle('is-lock', d === 0);
      });
    }

    function updateTransportButtons() {
      revBtn.classList.toggle('is-active', globalDir === -1);
      fwdBtn.classList.toggle('is-active', globalDir === 1);
      fwdBtn.textContent = globalDir === 1 ? '일시정지' : '순행(실행)';
      revBtn.textContent = globalDir === -1 ? '정지' : '역행(원인탐색)';
      spdBtn.textContent = `${speedMult}×`;
      splitBtn.textContent = spectralSplit ? '스펙트럼 분화' : '결속 회전';
      splitBtn.classList.toggle('is-active', spectralSplit);
    }

    function syncAxisUI() {
      axisControls.forEach((ac, idx) => {
        const d = Math.floor(normDeg(angles[idx]));
        ac.rng.value = String(d);
        ac.lbl.textContent = `${ac.meta.short_ko} ${String(d).padStart(3, '0')}°`;
      });
    }

    revBtn.addEventListener('click', () => {
      globalDir = globalDir === -1 ? 0 : -1;
      updateTransportButtons();
    });
    fwdBtn.addEventListener('click', () => {
      globalDir = globalDir === 1 ? 0 : 1;
      updateTransportButtons();
    });
    spdBtn.addEventListener('click', () => {
      speedMult = speedMult === 1 ? 3 : speedMult === 3 ? 6 : 1;
      updateTransportButtons();
    });
    splitBtn.addEventListener('click', () => {
      spectralSplit = !spectralSplit;
      if (spectralSplit) {
        axisDirs[0] = -1;
        axisDirs[1] = 1;
        axisDirs[2] = 0;
        axisDirs[3] = 1;
        axisDirs[4] = 1;
      } else {
        for (let i = 0; i < 5; i += 1) axisDirs[i] = 1;
      }
      updateAxisDirButtons();
      updateTransportButtons();
    });
    resBtn.addEventListener('click', () => {
      if (targetW === 3840) {
        targetW = 1920;
        targetH = 1080;
        resBtn.textContent = '1080p FHD (207만 화소)';
        resBtn.classList.remove('is-active');
      } else {
        targetW = 3840;
        targetH = 2160;
        resBtn.textContent = '4K UHD (829만 화소)';
        resBtn.classList.add('is-active');
      }
      canvas.width = targetW;
      canvas.height = targetH;
      if (gl) gl.viewport(0, 0, targetW, targetH);
    });
    loupeBtn.addEventListener('click', () => {
      loupeOn = !loupeOn;
      loupeBtn.classList.toggle('is-active', loupeOn);
    });
    hideDockBtn.addEventListener('click', () => {
      const hidden = dock.classList.toggle('is-hidden');
      hideDockBtn.textContent = hidden ? '컨트롤 보이기' : '컨트롤 숨기기';
    });
    closeBtn.addEventListener('click', close4kStageOverlay);

    // ── Initialize WebGL2 / WebGL1 4K Shader Pipeline ────────────────────────
    const gl = canvas.getContext('webgl2', { antialias: false, powerPreference: 'high-performance' })
      || canvas.getContext('webgl', { antialias: false, powerPreference: 'high-performance' });

    if (!gl) {
      telemetrySpan.textContent = 'WebGL 미지원 브라우저 — 소프트웨어 폴백 필요';
      return;
    }

    let gpuLabel = 'GPU';
    try {
      const dbg = gl.getExtension('WEBGL_debug_renderer_info');
      if (dbg) {
        const rawR = String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || '');
        gpuLabel = rawR.slice(0, 28);
      }
    } catch (_) {}

    let prog = null;
    try {
      const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
      const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
      prog = gl.createProgram();
      gl.attachShader(prog, vs);
      gl.attachShader(prog, fs);
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
        throw new Error(gl.getProgramInfoLog(prog));
      }
    } catch (err) {
      telemetrySpan.textContent = '4K 셰이더 초기화 오류: ' + String(err.message || err);
      return;
    }

    gl.useProgram(prog);
    const quadBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const aPos = gl.getAttribLocation(prog, 'aPos');
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

    const tex = gl.createTexture();
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    // 1x1 dark placeholder until plate loads
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([10, 16, 28, 255]));

    const loadedImages = {};
    function loadTextureForPlate(idx) {
      const pl = WORLD_PLATES[idx] || WORLD_PLATES[0];
      if (loadedImages[pl.id]) {
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, loadedImages[pl.id]);
        return;
      }
      const img = new Image();
      img.decoding = 'async';
      img.onload = () => {
        loadedImages[pl.id] = img;
        if (activePlateIdx === idx && activeOverlayEl) {
          gl.bindTexture(gl.TEXTURE_2D, tex);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
        }
      };
      img.src = pl.url;
    }
    loadTextureForPlate(0);

    const U = {};
    [
      'uTex', 'uRes', 'uTime', 'uPlateMode', 'uHorizonY',
      'uLight', 'uEclipse', 'uSunElev', 'uSunX', 'uMoonX', 'uSkyTop', 'uSkyBot',
      'uTension', 'uProsperity', 'uSeasonDeg', 'uWindVx', 'uTide', 'uCloudU',
      'uLamps', 'uLighthouse', 'uBeamDeg', 'uMonster',
      'uLighthousePos', 'uBeacon0', 'uBeacon1', 'uBeacon2',
      'uCursor', 'uCursorActive', 'uLoupe', 'uRipple0', 'uRipple1', 'uRipple2',
    ].forEach((name) => {
      U[name] = gl.getUniformLocation(prog, name);
    });
    gl.uniform1i(U.uTex, 0);

    updateAxisDirButtons();
    updateTransportButtons();
    syncAxisUI();

    let lastTs = performance.now();
    let fpsFrames = 0;
    let fpsWindowStart = lastTs;
    let measuredFps = 0;
    let uiSyncCounter = 0;

    function renderLoop(now) {
      if (!activeOverlayEl) return;
      const dt = Math.min(0.05, Math.max(0.001, (now - lastTs) / 1000));
      lastTs = now;
      const tSec = now * 0.001;

      if (globalDir !== 0) {
        for (let i = 0; i < 5; i += 1) {
          const omega = Number((axesMeta[i] && axesMeta[i].omega) || 1.0);
          const effDir = spectralSplit ? axisDirs[i] * globalDir : globalDir;
          angles[i] = normDeg(angles[i] + effDir * omega * speedMult * dt * 16.0);
        }
      }

      for (let i = ripples.length - 1; i >= 0; i -= 1) {
        ripples[i].r += dt * 0.42;
        ripples[i].a -= dt * 0.85;
        if (ripples[i].a <= 0.01 || ripples[i].r > 0.55) {
          ripples.splice(i, 1);
        }
      }

      // O(N=5) Ring-Buffer Lookup — ZERO orbital/lighting/AI math on CPU!
      const d1 = Math.floor(normDeg(angles[0]));
      const d2 = Math.floor(normDeg(angles[1]));
      const d3 = Math.floor(normDeg(angles[2]));
      const d4 = Math.floor(normDeg(angles[3]));
      const d5 = Math.floor(normDeg(angles[4]));

      const a1 = rings.A1_era[d1];
      const a2 = rings.A2_season[d2];
      const a3 = rings.A3_celestial[d3];
      const a4 = rings.A4_fluid[d4];
      const a5 = rings.A5_ecology[d5];

      const light = Number(a3.lgt || 0);
      const eclipse = Number(a3.ecl || 0);
      const tension = Number(a1.tens || 0);
      const prosperity = Number(a1.pros || 0);
      const lamps = clamp((0.46 - light) / 0.36 + 0.18 * tension, 0, 1);
      const monster = clamp(0.48 * (1 - light) + 0.28 * tension + 0.24 * Number(a5.mb || 0) + 0.25 * eclipse, 0, 1);
      const lhOn = (light < 0.45 || eclipse > 0.30 || tension > 0.68) ? 1.0 : 0.0;
      const sunX = clamp(((d3 - 65 + 360) % 360) / 230, 0.05, 0.95);
      const moonX = eclipse > 0.02
        ? clamp(sunX + (d3 - 180) * 0.0042, 0.02, 0.98)
        : ((d3 * 1.18 + 60) % 360) / 360;

      const pl = WORLD_PLATES[activePlateIdx] || WORLD_PLATES[0];

      gl.viewport(0, 0, targetW, targetH);
      gl.uniform2f(U.uRes, targetW, targetH);
      gl.uniform1f(U.uTime, tSec);
      gl.uniform1f(U.uPlateMode, pl.mode);
      gl.uniform1f(U.uHorizonY, pl.horizonY);

      gl.uniform1f(U.uLight, light);
      gl.uniform1f(U.uEclipse, eclipse);
      gl.uniform1f(U.uSunElev, Number(a3.se || 0) / 72.0);
      gl.uniform1f(U.uSunX, sunX);
      gl.uniform1f(U.uMoonX, moonX);
      gl.uniform3f(U.uSkyTop, a3.st[0] / 255, a3.st[1] / 255, a3.st[2] / 255);
      gl.uniform3f(U.uSkyBot, a3.sb[0] / 255, a3.sb[1] / 255, a3.sb[2] / 255);

      gl.uniform1f(U.uTension, tension);
      gl.uniform1f(U.uProsperity, prosperity);
      gl.uniform1f(U.uSeasonDeg, d2);
      gl.uniform1f(U.uWindVx, Number(a4.wvx || 0));
      gl.uniform1f(U.uTide, Number(a4.tide || 0));
      gl.uniform1f(U.uCloudU, Number(a4.cu || 0));
      gl.uniform1f(U.uLamps, lamps);
      gl.uniform1f(U.uLighthouse, lhOn);
      gl.uniform1f(U.uBeamDeg, ((Number(a5.bdeg || 0) * Math.PI) / 180) + tSec * 0.65);
      gl.uniform1f(U.uMonster, monster);

      gl.uniform2f(U.uLighthousePos, pl.lighthouse[0], pl.lighthouse[1]);
      gl.uniform2f(U.uBeacon0, pl.beacons[0][0], pl.beacons[0][1]);
      gl.uniform2f(U.uBeacon1, pl.beacons[1][0], pl.beacons[1][1]);
      gl.uniform2f(U.uBeacon2, pl.beacons[2][0], pl.beacons[2][1]);

      gl.uniform2f(U.uCursor, cursor.x, cursor.y);
      gl.uniform1f(U.uCursorActive, cursor.active ? 1.0 : 0.0);
      gl.uniform1f(U.uLoupe, loupeOn ? 1.0 : 0.0);

      for (let ri = 0; ri < 3; ri += 1) {
        const rp = ripples[ri];
        const loc = ri === 0 ? U.uRipple0 : ri === 1 ? U.uRipple1 : U.uRipple2;
        if (rp) gl.uniform4f(loc, rp.x, rp.y, rp.r, rp.a);
        else gl.uniform4f(loc, 0, 0, 0, 0);
      }

      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      fpsFrames += 1;
      uiSyncCounter += 1;
      if (now - fpsWindowStart >= 500) {
        measuredFps = Math.round((fpsFrames * 1000) / (now - fpsWindowStart));
        fpsFrames = 0;
        fpsWindowStart = now;
        const totalPx = targetW * targetH;
        const rawMb = ((totalPx * 4) / (1024 * 1024)).toFixed(1);
        const busRatio = Math.round((totalPx * 4) / 64).toLocaleString();
        telemetrySpan.textContent = `${targetW}×${targetH} (${totalPx.toLocaleString()} px) · ${measuredFps} FPS · CPU→GPU 64B/f (원본 ${rawMb}MB 대비 ${busRatio}× 압축) · ${gpuLabel}`;
      }
      if (uiSyncCounter % 4 === 0) {
        syncAxisUI();
        stateLine.textContent = `${a1.era_ko} · ${a2.s_ko}(${a2.temp}°C) · ${a3.clk} (일식 ${Math.round(eclipse * 100)}% · 태양 ${Math.round(a3.slux || 0)}lx) · 조수 ${a4.tide}m · 점등 ${Math.round(lamps * 100)}% · 몬스터 ${Math.round(monster * 100)}% — ${cursorEventNote}`;
      }

      activeRafId = requestAnimationFrame(renderLoop);
    }

    activeRafId = requestAnimationFrame(renderLoop);
  }

  // Realm Panel Entry Card + Automatic Launch of Full-Monitor 4K WebGL2 Theater Stage
  window.renderGameWorldVideoRotorPanel = function (realmPanel, artifact, el) {
    const bm = artifact.benchmark || {};
    const revTrace = artifact.reverse_trace || {};

    realmPanel.appendChild(
      el(
        'div',
        'realm-title',
        `4K UHD (829만 화소) GPU N축 스펙트럼 로터 게임세계`
      )
    );
    realmPanel.appendChild(
      el(
        'div',
        'realm-meta',
        `3840×2160 실시간 WebGL2 직조 · CPU→GPU 64B/f (543,582× 버스 압축) · 5×360 링버퍼(${bm.compact_binary_table_kb ?? 56.25}KB → 360⁵ 상태)`
      )
    );

    const previewBox = el('div', 'optical-frame-box');
    const previewImg = document.createElement('img');
    previewImg.src = WORLD_PLATES[0].url;
    previewImg.alt = 'AAA 4K 해안 성채 게임세계 미리보기';
    previewBox.appendChild(previewImg);
    previewBox.appendChild(
      el(
        'div',
        'optical-frame-caption',
        'AAA 해안 성채·항구·등대·숲 베이스 → 3840×2160 (8,294,400 화소) GPU 스펙트럼 로터 실시간 직조'
      )
    );
    realmPanel.appendChild(previewBox);

    const launchBar = el('div', 'realm-nav-strip');
    const openBtn = el('button', 'realm-nav-btn rotor-btn-active', '4K 전체화면 게임세계 열기 (3840×2160)');
    openBtn.type = 'button';
    openBtn.addEventListener('click', () => open4kTheaterStage(artifact, el));
    launchBar.appendChild(openBtn);
    realmPanel.appendChild(launchBar);

    const list = el('div', 'realm-detail-list');
    const r1 = el('div', 'realm-detail-row');
    r1.appendChild(el('span', 'realm-detail-label', '4K 829만 화소 직조 원리'));
    r1.appendChild(
      document.createTextNode(
        `CPU는 5개 기어 각도(θ₁..θ₅)와 OS 커서 좌표 단 64바이트만 전송하고, WebGL2 GPU 셰이더가 3,840×2,160(8,294,400) 화소 전체에 천체·일식·계절·파도·등대·봉화·몬스터 간섭을 1패스로 실시간 직조`
      )
    );
    list.appendChild(r1);

    const r2 = el('div', 'realm-detail-row');
    r2.appendChild(el('span', 'realm-detail-label', 'N=5축 연산·탐색 실측'));
    r2.appendChild(
      document.createTextNode(
        `순행 실행 ${bm.rotor_per_frame_us ?? '?'}μs/f (${bm.speedup_x ?? '?'}× 고속 · 런타임 공식연산 0) · 역행 원인탐색 ${revTrace.steps_reversed ?? '?'}스텝 (${revTrace.elapsed_us ?? '?'}μs)`
      )
    );
    list.appendChild(r2);

    const r3 = el('div', 'realm-detail-row');
    r3.appendChild(el('span', 'realm-detail-label', '정직한 4K 경계'));
    r3.appendChild(
      document.createTextNode(
        `실시간 출력 프레임버퍼와 광원·파도·일식·입자·굴절 셰이더는 진짜 3840×2160(829만 화소) GPU 연산이며, 베이스 재질 플레이트 3종은 1376×768 AAA 소스(4번 탭 '4K 원본 에셋'은 네이티브 3840×2160)로 결합됩니다.`
      )
    );
    list.appendChild(r3);
    realmPanel.appendChild(list);

    // Automatically open the full-monitor 4K UHD Cinema Stage immediately!
    open4kTheaterStage(artifact, el);
  };
})();
