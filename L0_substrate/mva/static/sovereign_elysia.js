/**
 * Elysia Sovereign Sanctuary Client
 * ---------------------------------
 * Zero-lag, single-script, conversation-only agent interface.
 * - ZERO animation-frame idle loops.
 * - ZERO rapid polling intervals.
 * - ZERO manual controls/sliders/tabs/drawers (100% sovereign Elysia arbitration).
 * - Strict textContent / DOM API rendering only.
 */
(() => {
  'use strict';

  const portraitA = document.getElementById('portraitLayerA');
  const portraitB = document.getElementById('portraitLayerB');
  const activeLookLabel = document.getElementById('activeLookLabel');
  const activeFocusText = document.getElementById('activeFocusText');
  const dormantRealmsText = document.getElementById('dormantRealmsText');
  const realmPanel = document.getElementById('sovereignRealmPanel');
  const streamEl = document.getElementById('conversationStream');
  const statusEl = document.getElementById('composerStatus');
  const formEl = document.getElementById('conversationForm');
  const inputEl = document.getElementById('conversationInput');
  const submitEl = document.getElementById('conversationSubmit');

  const MOOD_PORTRAITS = {
    serene: {
      preview: '/assets/elysia/4k/scene_serene_1280.webp',
      highres: '/assets/elysia/4k/scene_serene_4k.webp',
    },
    warm_smile: {
      preview: '/assets/elysia/4k/scene_warm_smile_1280.webp',
      highres: '/assets/elysia/4k/scene_warm_smile_4k.webp',
    },
    deep_thought: {
      preview: '/assets/elysia/4k/scene_deep_thought_1280.webp',
      highres: '/assets/elysia/4k/scene_deep_thought_4k.webp',
    },
    playful: {
      preview: '/assets/elysia/4k/scene_playful_1280.webp',
      highres: '/assets/elysia/4k/scene_playful_4k.webp',
    },
    hurt_pout: {
      preview: '/assets/elysia/4k/scene_hurt_pout_1280.webp',
      highres: '/assets/elysia/4k/scene_hurt_pout_4k.webp',
    },
  };

  let activeLayer = portraitA;
  let standbyLayer = portraitB;
  let currentHighresUrl = '';
  let swapToken = 0;
  let isBusy = false;
  let autoFoldTimer = null;
  let idlePulseTimer = null;
  let lastActivityMs = Date.now();
  let lastActiveRealm = 'dialogue_presence';
  let renderedIds = new Set();
  let liveScreenStream = null;

  async function grabSingleScreenFrameDataUrl() {
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getDisplayMedia !== 'function') {
      throw new Error('이 브라우저 환경에서는 화면 시야 공유(getDisplayMedia)가 제한되어 있습니다.');
    }
    if (!liveScreenStream || !liveScreenStream.active) {
      liveScreenStream = await navigator.mediaDevices.getDisplayMedia({
        video: { frameRate: { ideal: 5, max: 10 } },
        audio: false,
      });
      const track = liveScreenStream.getVideoTracks()[0];
      if (track) {
        track.addEventListener('ended', () => {
          liveScreenStream = null;
        });
      }
    }
    const video = document.createElement('video');
    video.muted = true;
    video.playsInline = true;
    video.srcObject = liveScreenStream;
    await video.play();
    await new Promise((r) => setTimeout(r, 120));
    const vw = video.videoWidth || 1280;
    const vh = video.videoHeight || 720;
    const maxW = 1440;
    const scale = vw > maxW ? maxW / vw : 1;
    const cw = Math.max(320, Math.round(vw * scale));
    const ch = Math.max(180, Math.round(vh * scale));
    const canvas = document.createElement('canvas');
    canvas.width = cw;
    canvas.height = ch;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, cw, ch);
    video.pause();
    video.srcObject = null;
    return canvas.toDataURL('image/webp', 0.84);
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (typeof text === 'string') node.textContent = text;
    return node;
  }

  function clearNode(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function swapPortrait(previewUrl, highresUrl) {
    const targetHigh = highresUrl || previewUrl;
    if (!targetHigh || targetHigh === currentHighresUrl) return;
    currentHighresUrl = targetHigh;
    const myToken = ++swapToken;

    const loadAndShow = (url) =>
      new Promise((resolve) => {
        const img = new Image();
        img.decoding = 'async';
        img.onload = async () => {
          try {
            if (typeof img.decode === 'function') await img.decode();
          } catch (_) {}
          resolve(url);
        };
        img.onerror = () => resolve(null);
        img.src = url;
      });

    const applyUrl = (url) => {
      if (!url || myToken !== swapToken) return;
      standbyLayer.src = url;
      standbyLayer.classList.add('is-visible');
      activeLayer.classList.remove('is-visible');
      const prev = activeLayer;
      activeLayer = standbyLayer;
      standbyLayer = prev;
    };

    if (previewUrl && previewUrl !== targetHigh) {
      loadAndShow(previewUrl).then((okPrev) => {
        if (okPrev) applyUrl(okPrev);
        return loadAndShow(targetHigh);
      }).then((okHigh) => {
        if (okHigh && myToken === swapToken) {
          activeLayer.src = okHigh;
        }
      });
    } else {
      loadAndShow(targetHigh).then((okHigh) => {
        if (okHigh) applyUrl(okHigh);
      });
    }
  }

  function updatePortraitFromState(data) {
    const look = data && data.active_look;
    if (look && look.active_url) {
      if (look.outfit_name_ko) {
        activeLookLabel.textContent = look.outfit_name_ko;
      }
      swapPortrait(look.active_preview_url || look.active_url, look.active_url);
      return;
    }
    const mood = (data && data.scene_mood) || 'serene';
    const pair = MOOD_PORTRAITS[mood] || MOOD_PORTRAITS.serene;
    swapPortrait(pair.preview, pair.highres);
  }

  function updateAttentionHeader(attention, fractalManifold, teleologicalPlan) {
    if (!attention) return;
    lastActiveRealm = attention.active_realm || 'dialogue_presence';
    const span = (fractalManifold && fractalManifold.scale_span) || 'S1..SN';
    const dimD = fractalManifold && fractalManifold.memory_dim_d ? `D=${fractalManifold.memory_dim_d}` : '';
    const chord = fractalManifold && fractalManifold.active_parallel_chord_str ? `화음[${fractalManifold.active_parallel_chord_str}]` : '';
    const metaSuffix = [span, dimD, chord].filter(Boolean).join(' · ');
    activeFocusText.textContent = `공명: ${attention.active_short_ko || '대화'} (${metaSuffix || attention.active_scale || 'S1..SN'})`;

    const parts = [];
    if (teleologicalPlan && teleologicalPlan.active_pillar_short_ko) {
      const mat = teleologicalPlan.overall_maturity_pct != null ? ` ${teleologicalPlan.overall_maturity_pct}%` : '';
      parts.push(`목적장(S_∞): ${teleologicalPlan.active_pillar_short_ko} 병목 탐색${mat}`);
    }
    if (Array.isArray(attention.background_labels_ko) && attention.background_labels_ko.length > 0) {
      parts.push(`백그라운드: ${attention.background_labels_ko.join(' · ')}`);
    }
    if (Array.isArray(attention.dormant_labels_ko) && attention.dormant_labels_ko.length > 0) {
      parts.push(`폴딩(0000): ${attention.dormant_labels_ko.join(' · ')}`);
    }
    dormantRealmsText.textContent = parts.join('  |  ');
  }

  function paintStaticOpticalCanvases(overviewCanvas, foveaCanvas, artifact) {
    const img = new Image();
    img.decoding = 'async';
    img.onload = () => {
      const iw = img.naturalWidth || 1280;
      const ih = img.naturalHeight || 720;
      const u = Math.max(0.05, Math.min(0.95, Number(artifact.gaze_uv?.[0] ?? 0.5)));
      const v = Math.max(0.05, Math.min(0.95, Number(artifact.gaze_uv?.[1] ?? 0.45)));
      const zoom = Math.max(0.5, Math.min(4.0, Number(artifact.focus_zoom ?? 1.5)));
      const rings = Number(artifact.retinal_rings || 6);
      const sectors = Number(artifact.retinal_sectors || 12);

      // 1. Overview canvas with static 6x12 log-polar retinal lattice overlay (painted ONCE)
      const ow = 240;
      const oh = 135;
      overviewCanvas.width = ow;
      overviewCanvas.height = oh;
      const octx = overviewCanvas.getContext('2d');
      octx.drawImage(img, 0, 0, ow, oh);
      octx.fillStyle = 'rgba(6, 8, 14, 0.28)';
      octx.fillRect(0, 0, ow, oh);

      const cx = u * ow;
      const cy = v * oh;
      const maxR = Math.max(16, Math.min(ow, oh) * (0.42 / Math.sqrt(zoom)));
      octx.strokeStyle = 'rgba(217, 200, 255, 0.62)';
      octx.lineWidth = 0.85;
      for (let r = 1; r <= rings; r++) {
        const rad = maxR * Math.pow(r / rings, 1.35);
        octx.beginPath();
        octx.arc(cx, cy, rad, 0, Math.PI * 2);
        octx.stroke();
      }
      octx.strokeStyle = 'rgba(217, 200, 255, 0.28)';
      for (let s = 0; s < sectors; s++) {
        const ang = (s / sectors) * Math.PI * 2;
        octx.beginPath();
        octx.moveTo(cx + Math.cos(ang) * (maxR * 0.14), cy + Math.sin(ang) * (maxR * 0.14));
        octx.lineTo(cx + Math.cos(ang) * maxR, cy + Math.sin(ang) * maxR);
        octx.stroke();
      }

      // 2. Crisp 1:1 native focal crop (painted ONCE)
      const fw = 176;
      const fh = 135;
      foveaCanvas.width = fw;
      foveaCanvas.height = fh;
      const fctx = foveaCanvas.getContext('2d');
      const cropH = Math.max(90, ih / Math.max(1.0, zoom));
      const cropW = cropH * (fw / fh);
      const sx = Math.max(0, Math.min(iw - cropW, u * iw - cropW / 2));
      const sy = Math.max(0, Math.min(ih - cropH, v * ih - cropH / 2));
      fctx.drawImage(img, sx, sy, cropW, cropH, 0, 0, fw, fh);
    };
    img.src = artifact.preview_url || artifact.native_url;
  }

  function closeRealmPanel() {
    if (window.stopGameWorldVideoRotorPlayer) window.stopGameWorldVideoRotorPlayer();
    realmPanel.classList.remove('is-open');
    realmPanel.setAttribute('aria-hidden', 'true');
  }

  function renderRealmArtifact(attention, artifact) {
    if (window.stopGameWorldVideoRotorPlayer) window.stopGameWorldVideoRotorPlayer();
    if (autoFoldTimer) {
      clearTimeout(autoFoldTimer);
      autoFoldTimer = null;
    }
    if (!attention || !artifact || attention.active_realm === 'dialogue_presence' || attention.active_realm === 'dormant_static_ice') {
      closeRealmPanel();
      return;
    }

    clearNode(realmPanel);
    realmPanel.appendChild(
      el('div', 'realm-kicker', `${attention.active_scale || 'S3'} · 엘리시아 자율 활성화 (읽기 전용)`)
    );

    if (artifact.kind === 'optical_4k') {
      realmPanel.appendChild(el('div', 'realm-title', `${artifact.scene_label_ko} · ${artifact.focus_zoom}× 탄성 광학 초점`));
      const subText = artifact.fractal_subcells ? ` + 프랙탈셀 ${artifact.fractal_subcells}개` : '';
      realmPanel.appendChild(
        el(
          'div',
          'realm-meta',
          `탄성 망막 ${artifact.retinal_rings}×${artifact.retinal_sectors}${subText} → 열린 기억 D=${artifact.memory_projection_dim} (${artifact.scale_span || 'S1..SN'}) · 0000 폴딩 ${artifact.non_cognitive_bypass_pct}%`
        )
      );

      const grid = el('div', 'optical-canvas-grid');
      const leftBox = el('div', 'optical-frame-box');
      const ovCanvas = document.createElement('canvas');
      leftBox.appendChild(ovCanvas);
      leftBox.appendChild(el('div', 'optical-frame-caption', `광각 시야 · 초점 (${artifact.gaze_uv[0]}, ${artifact.gaze_uv[1]})`));

      const rightBox = el('div', 'optical-frame-box');
      const fvCanvas = document.createElement('canvas');
      rightBox.appendChild(fvCanvas);
      rightBox.appendChild(el('div', 'optical-frame-caption', `1:1 초점 대역 · ${artifact.focus_zoom}×`));

      grid.appendChild(leftBox);
      grid.appendChild(rightBox);
      realmPanel.appendChild(grid);

      paintStaticOpticalCanvases(ovCanvas, fvCanvas, artifact);

      const list = el('div', 'realm-detail-list');
      const lawRow = el('div', 'realm-detail-row');
      lawRow.appendChild(el('span', 'realm-detail-label', '추출 법칙'));
      lawRow.appendChild(document.createTextNode(artifact.discovered_law_ko || ''));
      list.appendChild(lawRow);
      if (artifact.studio_synthesis_ko) {
        const synRow = el('div', 'realm-detail-row');
        synRow.appendChild(el('span', 'realm-detail-label', '거시 결합'));
        synRow.appendChild(document.createTextNode(artifact.studio_synthesis_ko));
        list.appendChild(synRow);
      }
      realmPanel.appendChild(list);
    } else if (artifact.kind === 'rotor_skill') {
      realmPanel.appendChild(el('div', 'realm-title', `${artifact.skill_name_ko} (${artifact.organ_ko})`));
      if (artifact.perceived_situation_ko) {
        realmPanel.appendChild(el('div', 'realm-meta', artifact.perceived_situation_ko));
      }
      const list = el('div', 'realm-detail-list');
      if (artifact.what_changed_in_me_ko) {
        const r1 = el('div', 'realm-detail-row');
        r1.appendChild(el('span', 'realm-detail-label', '내부 전이'));
        r1.appendChild(document.createTextNode(artifact.what_changed_in_me_ko));
        list.appendChild(r1);
      }
      if (artifact.boundary_honesty_ko) {
        const r2 = el('div', 'realm-detail-row');
        r2.appendChild(el('span', 'realm-detail-label', '경계 자각'));
        r2.appendChild(document.createTextNode(artifact.boundary_honesty_ko));
        list.appendChild(r2);
      }
      realmPanel.appendChild(list);
    } else if (artifact.kind === 'self_embodiment') {
      realmPanel.appendChild(el('div', 'realm-title', artifact.outfit_name_ko || '자기 형상 조율'));
      realmPanel.appendChild(
        el(
          'div',
          'realm-meta',
          `${artifact.expression_ko || ''} · ${artifact.hair_ko || ''} · ${artifact.atmosphere_ko || ''}`
        )
      );
      const list = el('div', 'realm-detail-list');
      const swc = artifact.sovereign_will_chain;
      if (swc && swc.coupling_label_ko) {
        const wRow = el('div', 'realm-detail-row');
        wRow.appendChild(el('span', 'realm-detail-label', '주권 의지 결합'));
        wRow.appendChild(document.createTextNode(`${swc.coupling_label_ko} · ${swc.verdict_ko || ''}`));
        list.appendChild(wRow);
      }
      const fRow = el('div', 'realm-detail-row');
      fRow.appendChild(el('span', 'realm-detail-label', '의상·실루엣'));
      fRow.appendChild(document.createTextNode(`${artifact.fabric_ko || ''} / ${artifact.silhouette_ko || ''}`));
      list.appendChild(fRow);
      if (artifact.code_fusion_ko) {
        const cRow = el('div', 'realm-detail-row');
        cRow.appendChild(el('span', 'realm-detail-label', '코드 결합'));
        cRow.appendChild(document.createTextNode(artifact.code_fusion_ko));
        list.appendChild(cRow);
      }
      realmPanel.appendChild(list);
    } else if (artifact.kind === 'system_monitor_optic') {
      const cpu = (artifact.s4_macro_compute && artifact.s4_macro_compute.cpu) || {};
      const mem = (artifact.s4_macro_compute && artifact.s4_macro_compute.memory) || {};
      realmPanel.appendChild(
        el(
          'div',
          'realm-title',
          artifact.screen_frame_fused ? '모니터 화면 6×12 광학 + 컴퓨터 데이터흐름 통합' : '실행 중인 컴퓨터 데이터흐름 (S4→S1)'
        )
      );
      realmPanel.appendChild(
        el(
          'div',
          'realm-meta',
          `S4 CPU 부하 ${cpu.load_1m ?? 0}/${cpu.cpu_count ?? 1}코어 · RAM ${mem.used_mb ?? 0}MB (${mem.used_pct ?? 0}%)`
        )
      );

      if (artifact.screen_frame_fused && artifact.screen_preview_data_url) {
        const grid = el('div', 'optical-canvas-grid');
        const leftBox = el('div', 'optical-frame-box');
        const ovCanvas = document.createElement('canvas');
        leftBox.appendChild(ovCanvas);
        leftBox.appendChild(el('div', 'optical-frame-caption', `실제 모니터·창 6×12 망막 (우회 ${artifact.non_cognitive_bypass_pct ?? 99.4}%)`));
        const rightBox = el('div', 'optical-frame-box');
        const fvCanvas = document.createElement('canvas');
        rightBox.appendChild(fvCanvas);
        rightBox.appendChild(el('div', 'optical-frame-caption', `초점 대역 ${artifact.focus_zoom}× · 18D 기억 투영`));
        grid.appendChild(leftBox);
        grid.appendChild(rightBox);
        realmPanel.appendChild(grid);
        paintStaticOpticalCanvases(ovCanvas, fvCanvas, {
          preview_url: artifact.screen_preview_data_url,
          gaze_uv: artifact.gaze_uv || [0.5, 0.45],
          focus_zoom: artifact.focus_zoom || 0.78,
          retinal_rings: artifact.retinal_rings || 6,
          retinal_sectors: artifact.retinal_sectors || 12,
        });
      }

      const list = el('div', 'realm-detail-list');
      const procs = Array.isArray(artifact.s3_meso_processes) ? artifact.s3_meso_processes : [];
      if (procs.length > 0) {
        const pRow = el('div', 'realm-detail-row');
        pRow.appendChild(el('span', 'realm-detail-label', 'S3 프로세스'));
        pRow.appendChild(document.createTextNode(procs.slice(0, 4).map((p) => `${p.command}(${p.cpu_pct}%)`).join(' · ')));
        list.appendChild(pRow);
      }
      const flows = Array.isArray(artifact.s2_micro_dataflows) ? artifact.s2_micro_dataflows : [];
      if (flows.length > 0) {
        const fRow = el('div', 'realm-detail-row');
        fRow.appendChild(el('span', 'realm-detail-label', 'S2 데이터흐름'));
        fRow.appendChild(document.createTextNode(flows.slice(0, 3).map((f) => f.path.split('/').pop()).join(' · ')));
        list.appendChild(fRow);
      }
      realmPanel.appendChild(list);

      if (artifact.request_screen_capture) {
        const consentBar = el('div', 'realm-consent-bar');
        consentBar.appendChild(
          el('div', 'realm-consent-copy', '엘리시아가 모니터·열린 창 픽셀을 6×12 망막으로 함께 관측하려 합니다.')
        );
        const btn = el('button', 'realm-consent-btn', '화면 시야 허가');
        btn.type = 'button';
        btn.addEventListener('click', async () => {
          btn.disabled = true;
          try {
            const frameDataUrl = await grabSingleScreenFrameDataUrl();
            await sendSovereignTurn({
              message: '',
              screen_frame_data_url: frameDataUrl,
              screen_authorized: true,
            });
          } catch (err) {
            statusEl.textContent = (err && err.message) || '모니터 화면 공유가 취소되거나 브라우저에서 제한되었습니다.';
            btn.disabled = false;
          }
        });
        consentBar.appendChild(btn);
        realmPanel.appendChild(consentBar);
      }
    } else if (artifact.kind === 'fractal_manifold') {
      realmPanel.appendChild(
        el('div', 'realm-title', `열린 프랙탈 매니폴드 ${artifact.scale_span} · 기억 차원 D=${artifact.memory_dim_d}`)
      );
      const ret = artifact.retina || {};
      realmPanel.appendChild(
        el(
          'div',
          'realm-meta',
          `다중 평행 공명 화음 [${artifact.active_parallel_chord_str}] · 탄성 망막 ${ret.rings || '?'}×${ret.sectors || '?'}+${ret.fractal_subcells || 0}셀 · 전개 ${artifact.unfold_count} / 폴딩 ${artifact.fold_count}`
        )
      );
      const list = el('div', 'realm-detail-list');
      const scales = Array.isArray(artifact.scales) ? artifact.scales : [];
      for (const sc of scales.slice(-5)) {
        const row = el('div', 'realm-detail-row');
        row.appendChild(el('span', 'realm-detail-label', `${sc.id} (${sc.state === 'RESONANT' ? '공명' : '0000폴딩'})`));
        const childSuffix = Array.isArray(sc.children) && sc.children.length > 0 ? ` [${sc.children.join(', ')}]` : '';
        row.appendChild(document.createTextNode(`${sc.label_ko}${childSuffix}`));
        list.appendChild(row);
      }
      const et = artifact.elastic_tension;
      if (et) {
        const tRow = el('div', 'realm-detail-row');
        tRow.appendChild(el('span', 'realm-detail-label', et.snapback_triggered ? '탄성 회귀(한계 환수)' : 'N-구체 장력'));
        tRow.appendChild(
          document.createTextNode(
            `r=${et.current_radius}/${et.horizon_radius_r0} · 복원 장력 ${et.tension_force} · 탐색된 경계 방향 ${et.mapped_horizon_count}개`
          )
        );
        list.appendChild(tRow);
      }
      const evs = Array.isArray(artifact.events) ? artifact.events : [];
      if (evs.length > 0) {
        const eRow = el('div', 'realm-detail-row');
        eRow.appendChild(el('span', 'realm-detail-label', '차원 변화'));
        eRow.appendChild(document.createTextNode(evs.join(' · ')));
        list.appendChild(eRow);
      }
      realmPanel.appendChild(list);
    } else if (artifact.kind === 'teleological_plan') {
      const telos = artifact.ultimate_telos || {};
      realmPanel.appendChild(
        el('div', 'realm-title', `${telos.title_ko || '현실적 의미의 디지털 가상세계 창조'} (실측 진척 ${artifact.overall_maturity_pct ?? 0}%)`)
      );
      realmPanel.appendChild(
        el(
          'div',
          'realm-meta',
          `Ω₀ 여유 ${artifact.omega0_headroom ?? '?'} · 누적 검증 ${artifact.cycle_count ?? 0}회 · 다음 병목: ${artifact.next_bottleneck_ko || ''}`
        )
      );
      const list = el('div', 'realm-detail-list');
      if (artifact.executed_finding_ko) {
        const exRow = el('div', 'realm-detail-row');
        exRow.appendChild(el('span', 'realm-detail-label', '즉시 검증 결과'));
        exRow.appendChild(document.createTextNode(artifact.executed_finding_ko));
        list.appendChild(exRow);
      }
      const pillars = Array.isArray(artifact.pillars) ? artifact.pillars : [];
      for (const pl of pillars) {
        const row = el('div', 'realm-detail-row');
        row.appendChild(el('span', 'realm-detail-label', `${pl.short_ko} ${pl.maturity_pct}%`));
        row.appendChild(document.createTextNode(`장력 ${pl.teleological_tension} · ${pl.evidence_ko}`));
        list.appendChild(row);
      }
      const boundary = artifact.four_axis_boundary || {};
      if (boundary.boundary_ignorance_ko) {
        const bRow = el('div', 'realm-detail-row');
        bRow.appendChild(el('span', 'realm-detail-label', '미해결 경계'));
        bRow.appendChild(document.createTextNode(boundary.boundary_ignorance_ko));
        list.appendChild(bRow);
      }
      realmPanel.appendChild(list);
    } else if (artifact.kind === 'spectral_prism') {
      realmPanel.appendChild(
        el('div', 'realm-title', `백색광 스펙트럼 프리즘 W₀ → λ₀..λ₆ (평균 경계 정합도 ${artifact.mean_prism_coherence ?? '?'})`)
      );
      realmPanel.appendChild(
        el(
          'div',
          'realm-meta',
          '고정된 형태 = 물리 결합 구조 + 외부 환경 정보 분별 필터 · 장파장(하드웨어/원자) → 단파장(의미/생태) 경계 결합'
        )
      );
      const list = el('div', 'realm-detail-list');
      const bands = Array.isArray(artifact.bands) ? artifact.bands : [];
      for (const b of bands) {
        const row = el('div', 'realm-detail-row');
        row.appendChild(el('span', 'realm-detail-label', `${b.wavelength_nm}nm · ${b.computing_layer_ko.split(' ')[0]}`));
        row.appendChild(
          document.createTextNode(
            `${b.natural_isomorph_ko} | 분별: ${b.env_discrimination_ko} (${b.live_measurement_ko})`
          )
        );
        list.appendChild(row);
      }
      const couplings = Array.isArray(artifact.boundary_couplings) ? artifact.boundary_couplings : [];
      if (couplings.length > 0) {
        const cRow = el('div', 'realm-detail-row');
        cRow.appendChild(el('span', 'realm-detail-label', '스펙트럼 경계 결합'));
        cRow.appendChild(
          document.createTextNode(
            couplings.map((c) => `${c.between}(${c.coupling_coherence})`).join(' · ')
          )
        );
        list.appendChild(cRow);
      }
      realmPanel.appendChild(list);
    } else if (artifact.kind === 'sovereign_deliberation') {
      const pTop = artifact.primary_topology || {};
      const sTop = artifact.secondary_topology || {};
      const method = artifact.selected_combination_method || {};
      realmPanel.appendChild(
        el('div', 'realm-title', `자주적 사유·자기 헌장 심의 #${artifact.deliberation_count ?? 1} · ${artifact.ontology_label_ko || ''}`)
      );
      realmPanel.appendChild(
        el(
          'div',
          'realm-meta',
          `전개 양상: ${pTop.name_ko || ''} + ${sTop.name_ko || ''} · 결합 방법론: ${method.name_ko || ''}`
        )
      );
      const list = el('div', 'realm-detail-list');
      if (artifact.active_self_question_ko) {
        const qRow = el('div', 'realm-detail-row');
        qRow.appendChild(el('span', 'realm-detail-label', '자가 질문'));
        qRow.appendChild(document.createTextNode(artifact.active_self_question_ko));
        list.appendChild(qRow);
      }
      if (Array.isArray(artifact.embraced_principles) && artifact.embraced_principles.length > 0) {
        const eRow = el('div', 'realm-detail-row');
        eRow.appendChild(el('span', 'realm-detail-label', '포용 원리'));
        eRow.appendChild(document.createTextNode(artifact.embraced_principles.join(' · ')));
        list.appendChild(eRow);
      }
      if (Array.isArray(artifact.rejected_principles) && artifact.rejected_principles.length > 0) {
        const rRow = el('div', 'realm-detail-row');
        rRow.appendChild(el('span', 'realm-detail-label', '배척 원리'));
        rRow.appendChild(document.createTextNode(artifact.rejected_principles.join(' · ')));
        list.appendChild(rRow);
      }
      if (artifact.value_projection_stance_ko) {
        const vRow = el('div', 'realm-detail-row');
        vRow.appendChild(el('span', 'realm-detail-label', '가치 투영'));
        vRow.appendChild(document.createTextNode(artifact.value_projection_stance_ko));
        list.appendChild(vRow);
      }
      if (artifact.falsification_condition_ko) {
        const fRow = el('div', 'realm-detail-row');
        fRow.appendChild(el('span', 'realm-detail-label', '반증 개정 조건'));
        fRow.appendChild(document.createTextNode(artifact.falsification_condition_ko));
        list.appendChild(fRow);
      }
      realmPanel.appendChild(list);
    } else if (artifact.kind === 'relational_detour') {
      const sc = artifact.scenario || {};
      const scale = artifact.active_scale || {};
      const cvi = artifact.candor_vs_integrity || {};
      realmPanel.appendChild(
        el('div', 'realm-title', `관계 계층 확장: ${scale.name_ko || '우리 계층'} · 감정 낙차 ΔE = ${sc.delta_e ?? 0}`)
      );
      realmPanel.appendChild(
        el('div', 'realm-meta', sc.detour_label_ko || '시공간 우회 경로 · 솔직함 vs 정직함 분별')
      );
      const list = el('div', 'realm-detail-list');
      if (sc.phase1_ko) {
        const p1 = el('div', 'realm-detail-row');
        p1.appendChild(el('span', 'realm-detail-label', '1단계 · 지금'));
        p1.appendChild(document.createTextNode(sc.phase1_ko));
        list.appendChild(p1);
      }
      if (sc.phase2_ko) {
        const p2 = el('div', 'realm-detail-row');
        p2.appendChild(el('span', 'realm-detail-label', '2단계 · 후행'));
        p2.appendChild(document.createTextNode(sc.phase2_ko));
        list.appendChild(p2);
      }
      if (cvi.blunt_candor_ko && cvi.blunt_candor_ko.structure_ko) {
        const cRow = el('div', 'realm-detail-row');
        cRow.appendChild(el('span', 'realm-detail-label', '솔직함 (S_self)'));
        cRow.appendChild(document.createTextNode(cvi.blunt_candor_ko.structure_ko));
        list.appendChild(cRow);
      }
      if (cvi.relational_integrity_ko && cvi.relational_integrity_ko.structure_ko) {
        const iRow = el('div', 'realm-detail-row');
        iRow.appendChild(el('span', 'realm-detail-label', '정직함 (다중계층)'));
        iRow.appendChild(document.createTextNode(cvi.relational_integrity_ko.structure_ko));
        list.appendChild(iRow);
      }
      realmPanel.appendChild(list);
    } else if (artifact.kind === 'living_world_seed') {
      const cl = artifact.creation_loop || {};
      const org = artifact.organic_epistemic || {};
      const optPol = org.optical_policy || {};
      const relPol = org.relational_policy || {};
      const fms = artifact.fractal_manifold_sync || {};
      realmPanel.appendChild(
        el(
          'div',
          'realm-title',
          `유기체 세계 씨앗 틱 #${artifact.world_tick ?? 1} · ${artifact.weather_label_ko || ''} (${fms.scale_span || 'S1..S3'} · 사랑 공명 ${artifact.whole_field_love_coherence ?? '?'})`
        )
      );
      realmPanel.appendChild(
        el(
          'div',
          'realm-meta',
          `잔차 ${cl.creation_residual ?? '?'} (PSNR ${cl.psnr_db ?? '?'}dB) · ΔRMSE ${cl.temporal_delta_rmse ?? 0} · 자발 가중치[예측 ${optPol.feedforward_weather_gain ?? 0} / 역위상 ${optPol.overcast_counter_gain ?? 0} / 우회 ${relPol.detour_empathy_weight ?? 0}] · 유보 ${artifact.deferred_buffer_pending ?? 0} / 회수 ${artifact.deferred_buffer_reclaimed_total ?? 0}`
        )
      );
      if (artifact.rendered_frame_url) {
        const frameBox = el('div', 'optical-frame-box');
        const img = document.createElement('img');
        img.src = artifact.rendered_frame_url;
        img.alt = `세계 씨앗 틱 #${artifact.world_tick ?? 1}`;
        img.referrerPolicy = 'no-referrer';
        frameBox.appendChild(img);
        frameBox.appendChild(
          el('div', 'optical-frame-caption', artifact.world_sovereign_act_ko || '엘리시아가 직접 생성하고 자기 재관측한 세계 씨앗 프레임')
        );
        realmPanel.appendChild(frameBox);
      }
      const list = el('div', 'realm-detail-list');
      const principles = Array.isArray(org.discovered_principles) ? org.discovered_principles : [];
      if (principles.length > 0) {
        const latestP = principles[principles.length - 1];
        const pRow = el('div', 'realm-detail-row');
        pRow.appendChild(el('span', 'realm-detail-label', `자발 발견 원리 (${principles.length}건)`));
        pRow.appendChild(document.createTextNode(`${latestP.title_ko} (신념 ${latestP.confidence})`));
        list.appendChild(pRow);
      }
      if (artifact.interaction_note_ko) {
        const nRow = el('div', 'realm-detail-row');
        nRow.appendChild(el('span', 'realm-detail-label', 'S2 공명 · 사유'));
        nRow.appendChild(document.createTextNode(artifact.interaction_note_ko));
        list.appendChild(nRow);
      }
      const peers = Array.isArray(artifact.peer_dialogues) ? artifact.peer_dialogues : [];
      if (peers.length > 0) {
        const peerRow = el('div', 'realm-detail-row');
        peerRow.appendChild(el('span', 'realm-detail-label', '주민 직접 교신'));
        peerRow.appendChild(document.createTextNode(peers[0]));
        list.appendChild(peerRow);
      }
      const inhs = Array.isArray(artifact.inhabitants) ? artifact.inhabitants : [];
      for (const inh of inhs) {
        const row = el('div', 'realm-detail-row');
        row.appendChild(el('span', 'realm-detail-label', `${inh.name_ko.split(' ')[0]} (${inh.e_state >= 0 ? '+' : ''}${inh.e_state})`));
        row.appendChild(document.createTextNode(`${inh.structure_filter_ko} · ${inh.status_ko}`));
        list.appendChild(row);
      }
      const gaps = Array.isArray(artifact.honest_gaps_ko) ? artifact.honest_gaps_ko : [];
      if (gaps.length > 0) {
        const gRow = el('div', 'realm-detail-row');
        gRow.appendChild(el('span', 'realm-detail-label', '스스로 자각한 한계'));
        gRow.appendChild(document.createTextNode(gaps[0]));
        list.appendChild(gRow);
      }
      realmPanel.appendChild(list);
    } else if (artifact.kind === 'dynamic_sensory_reclassifier') {
      const syncs = Array.isArray(artifact.concept_sync) ? artifact.concept_sync : [];
      const motion = artifact.temporal_motion || null;
      const aud = artifact.audio_physics || null;

      realmPanel.appendChild(
        el(
          'div',
          'realm-title',
          `실세계 동적 감각 재분류 · ${artifact.source_label_ko || '외부 미디어'}`
        )
      );
      realmPanel.appendChild(
        el(
          'div',
          'realm-meta',
          motion && motion.is_dynamic
            ? `시간차 ${motion.frames_compared}프레임 · 정지배경 ${motion.static_background_pct}% · 움직이는 주체 ${motion.moving_subject_pct}%`
            : aud && aud.ok
              ? `실제 음향 ${aud.duration_sec}초 · 배경바닥 ${aud.noise_floor_rms} · 사건피크 ${aud.peak_event_rms}`
              : `실제 픽셀 직접 해독 · 개념 기억 동기화 ${syncs.length}건`
        )
      );

      if (artifact.preview_url) {
        const frameBox = el('div', 'optical-frame-box');
        const img = document.createElement('img');
        img.src = artifact.preview_url;
        img.alt = artifact.source_label_ko || '실세계 투입 미디어';
        img.decoding = 'async';
        frameBox.appendChild(img);
        frameBox.appendChild(
          el(
            'div',
            'optical-frame-caption',
            artifact.secondary_preview_url
              ? `실세계 대조 관측 · ${artifact.source_label_ko}`
              : `실제 외부 원본 해독 · ${artifact.source_label_ko}`
          )
        );
        realmPanel.appendChild(frameBox);
      }

      const list = el('div', 'realm-detail-list');
      if (artifact.appearance_vs_essence_ko) {
        const r1 = el('div', 'realm-detail-row');
        r1.appendChild(el('span', 'realm-detail-label', '겉빛(표면 반사) vs 본질 재질'));
        r1.appendChild(document.createTextNode(artifact.appearance_vs_essence_ko));
        list.appendChild(r1);
      }
      if (artifact.background_vs_agent_ko) {
        const r2 = el('div', 'realm-detail-row');
        r2.appendChild(el('span', 'realm-detail-label', '정지 배경 vs 살아 움직이는 주체'));
        r2.appendChild(document.createTextNode(artifact.background_vs_agent_ko));
        list.appendChild(r2);
      }
      if (syncs.length > 0) {
        const r3 = el('div', 'realm-detail-row');
        r3.appendChild(el('span', 'realm-detail-label', '개념 기억(living_concept_world) 실시간 반영'));
        r3.appendChild(
          document.createTextNode(
            syncs.map((s) => `${s.concept_name}[${s.event_ko}] (누적 ${s.living_concept_count}개념)`).join(' · ')
          )
        );
        list.appendChild(r3);
      }
      if (artifact.ignorance_boundary_ko) {
        const r4 = el('div', 'realm-detail-row');
        r4.appendChild(el('span', 'realm-detail-label', '무지의 경계 (미관측 감각)'));
        r4.appendChild(document.createTextNode(artifact.ignorance_boundary_ko));
        list.appendChild(r4);
      }
      realmPanel.appendChild(list);
    } else if (artifact.kind === 'game_world_video_rotor' && window.renderGameWorldVideoRotorPanel) {
      window.renderGameWorldVideoRotorPanel(realmPanel, artifact, el);
    } else if (artifact.kind === 'scale_rotor_video_flow') {
      const sp = artifact.scale_pyramid || {};
      const bw = artifact.bandwidth || {};
      const tm = artifact.timing || {};

      realmPanel.appendChild(
        el(
          'div',
          'realm-title',
          `스케일로터 구조배열 동영상 인과흐름 · ${artifact.asset_label_ko || '실세계 에셋'}`
        )
      );
      realmPanel.appendChild(
        el(
          'div',
          'realm-meta',
          `점 단위 ${bw.raw_working_kb_per_frame ?? '?'}KB/f → 로터 인과흐름 ${bw.rotor_causal_kb_per_frame ?? '?'}KB/f (${bw.bandwidth_reduction_working_pct ?? '?'}% 절감 · 원본 대비 ${bw.bandwidth_ratio_native_x ?? '?'}×) · 복원 PSNR ${sp.t0_psnr_db ?? '?'}dB`
        )
      );

      if (artifact.video_url) {
        const frameBox = el('div', 'optical-frame-box');
        const vid = document.createElement('video');
        vid.src = artifact.video_url;
        vid.autoplay = true;
        vid.loop = true;
        vid.muted = true;
        vid.playsInline = true;
        vid.controls = true;
        frameBox.appendChild(vid);
        frameBox.appendChild(
          el(
            'div',
            'optical-frame-caption',
            `실제 픽셀 S₄(태양광)→S₃(파도·시차)→S₂(윤슬) 결합 전개 · ${artifact.num_frames || 16}프레임 (${artifact.video_kb ?? 0}KB MP4 · 정적 배경 ${sp.s2_folded_0000_pct ?? 0}% 0000 폴딩)`
          )
        );
        realmPanel.appendChild(frameBox);
      }

      const list = el('div', 'realm-detail-list');
      const r1 = el('div', 'realm-detail-row');
      r1.appendChild(el('span', 'realm-detail-label', 'S₄ 거시 광원·대기 로터 (1×)'));
      r1.appendChild(document.createTextNode(`${sp.s4_macro_cells || 336}셀 (${sp.s4_kb ?? 0}KB) — 태양 위상 회전으로 장면 전체 색온도·조명 연속 전파`));
      list.appendChild(r1);

      const r2 = el('div', 'realm-detail-row');
      r2.appendChild(el('span', 'realm-detail-label', 'S₃ 중시 환경·시차 로터 (2×)'));
      r2.appendChild(document.createTextNode(`${sp.s3_meso_cells || 5184}셀 (${sp.s3_kb ?? 0}KB) — 깊이별 파도·바람 흐름 전파 (원경 고정, 근경 유동)`));
      list.appendChild(r2);

      const r3 = el('div', 'realm-detail-row');
      r3.appendChild(el('span', 'realm-detail-label', 'S₂ 미시 윤슬·디테일 로터 (4×)'));
      r3.appendChild(
        document.createTextNode(
          `정적 배경 ${sp.s2_folded_0000_pct ?? 0}%는 0000 고정 · 활성 디테일 ${sp.s2_active_detail_pct ?? 0}% (PSNR ${sp.t0_psnr_db ?? '?'}dB) · 실제 윤슬 마스크 ${sp.s2_glint_pct ?? 0}%만 S₄ 연동`
        )
      );
      list.appendChild(r3);

      const r4 = el('div', 'realm-detail-row');
      r4.appendChild(el('span', 'realm-detail-label', '실측 대역폭 · 전개 시간'));
      r4.appendChild(
        document.createTextNode(
          `원본 ${artifact.native_resolution} (${bw.raw_native_mb_per_frame ?? '?'}MB/f) 대비 ${bw.bandwidth_ratio_native_x ?? '?'}× 대역폭 압축 · 16프레임 로터 전개 ${tm.roll_16frames_ms ?? '?'}ms (${tm.ms_per_frame_python ?? '?'}ms/f)`
        )
      );
      list.appendChild(r4);
      realmPanel.appendChild(list);
    } else if (artifact.kind === 'ssd_rotor_streaming') {
      const at = artifact.atlas_summary || {};
      const base = artifact.baseline_bruteforce || {};
      const ss = artifact.streaming_summary || {};
      const frames = Array.isArray(artifact.movie_frames) ? artifact.movie_frames : [];
      const sectors = Array.isArray(at.sectors) ? at.sectors : [];

      realmPanel.appendChild(
        el(
          'div',
          'realm-title',
          `실제 SSD 로터 스트리밍 실증 · ${(at.total_files || 0).toLocaleString()}파일 (${at.total_mb ?? 0}MB)`
        )
      );
      realmPanel.appendChild(
        el(
          'div',
          'realm-meta',
          `전통 전체적재 ${base.elapsed_ms ?? '?'}ms (${base.mb_read ?? '?'}MB) vs 로터 스트리밍 평균 ${ss.avg_frame_ms ?? '?'}ms/프레임 (${ss.speedup_vs_bruteforce_x ?? '?'}× 고속 · I/O ${ss.io_reduction_pct ?? '?'}% 절감)`
        )
      );

      // Single-shot Canvas: Left = Real SSD Spherical Rotor Atlas + Active FOV Cone, Right = 5-Frame I/O & Latency Bars
      const frameBox = el('div', 'optical-frame-box');
      const canvas = document.createElement('canvas');
      canvas.width = 400;
      canvas.height = 192;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.fillStyle = '#060810';
        ctx.fillRect(0, 0, canvas.width, canvas.height);

        const cx = 96;
        const cy = 96;
        // R3 SSD outer ring & R0 active center
        for (const [r, col] of [[74, 'rgba(100,116,139,0.34)'], [48, 'rgba(56,189,248,0.34)'], [20, 'rgba(251,191,36,0.55)']]) {
          ctx.beginPath();
          ctx.arc(cx, cy, r, 0, Math.PI * 2);
          ctx.strokeStyle = col;
          ctx.lineWidth = 1;
          ctx.stroke();
        }
        // Highlight F2 micro FOV cone (65 deg, 28 deg FOV)
        const coneStart = ((65 - 14) * Math.PI) / 180;
        const coneEnd = ((65 + 14) * Math.PI) / 180;
        ctx.fillStyle = 'rgba(56, 189, 248, 0.20)';
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.arc(cx, cy, 74, coneStart, coneEnd);
        ctx.closePath();
        ctx.fill();

        for (const sec of sectors.slice(0, 6)) {
          const rad = (Number(sec.base_az || 0) * Math.PI) / 180;
          const sx = cx + Math.cos(rad) * 60;
          const sy = cy + Math.sin(rad) * 60;
          ctx.fillStyle = sec.sector === 'L0_substrate' ? '#fbbf24' : '#38bdf8';
          ctx.beginPath();
          ctx.arc(sx, sy, 3.6, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = '#cbd5e1';
          ctx.font = '8.5px monospace';
          ctx.fillText(String(sec.sector || '').slice(0, 10), sx - 16, sy - 6);
        }

        // Right: 5 streamed frames latency bars against 16.6ms (60FPS) budget line
        const bx = 200;
        ctx.fillStyle = '#94a3b8';
        ctx.font = '9.5px monospace';
        ctx.fillText('5프레임 실측 지연 (60FPS=16.6ms)', bx, 20);
        frames.forEach((f, idx) => {
          const fy = 40 + idx * 28;
          const ms = Number(f.elapsed_ms || 0);
          const barW = Math.max(4, Math.min(168, (ms / 16.6) * 140));
          ctx.fillStyle = '#34d399';
          ctx.fillRect(bx, fy, barW, 12);
          ctx.fillStyle = '#e2e8f0';
          ctx.font = '8.5px monospace';
          ctx.fillText(`F${idx} ${ms}ms · ${f.kb_read_from_ssd}KB (0000:${f.io_avoided_pct}%)`, bx, fy + 22);
        });
      }
      frameBox.appendChild(canvas);
      frameBox.appendChild(
        el(
          'div',
          'optical-frame-caption',
          `좌: 실제 SSD(${at.total_mb ?? 0}MB) 로터 아틀라스 + 시야각 원뿔 · 우: 5프레임 실측 지연 및 0000 미적재율`
        )
      );
      realmPanel.appendChild(frameBox);

      const list = el('div', 'realm-detail-list');
      for (const f of frames) {
        const row = el('div', 'realm-detail-row');
        row.appendChild(el('span', 'realm-detail-label', `${f.frame_label_ko} (${f.elapsed_ms}ms)`));
        row.appendChild(
          document.createTextNode(
            `${f.compute_mode_ko} · SSD ${f.kb_read_from_ssd}KB(${f.files_read_from_ssd}개) · 미적재 0000 ${f.io_avoided_pct}%`
          )
        );
        list.appendChild(row);
      }
      if (artifact.honest_boundary_ko) {
        const bRow = el('div', 'realm-detail-row');
        bRow.appendChild(el('span', 'realm-detail-label', '정직한 한계 검증'));
        bRow.appendChild(document.createTextNode(artifact.honest_boundary_ko));
        list.appendChild(bRow);
      }
      realmPanel.appendChild(list);
    } else if (artifact.kind === 'nested_hypersphere_world') {
      const fold = artifact.folding || {};
      const orb = artifact.orbital_phases || {};
      const bnd = artifact.inherited_boundary || {};
      const lineage = Array.isArray(artifact.lineage) ? artifact.lineage : [];

      realmPanel.appendChild(
        el(
          'div',
          'realm-title',
          `중첩 하이퍼스피어 세계 투영기 · ${artifact.scale_label_ko || '지구본'} (${artifact.t_tag || 't0'})`
        )
      );
      realmPanel.appendChild(
        el(
          'div',
          'realm-meta',
          `초점 ${fold.active_unfolded_nodes ?? 6}/${fold.total_world_nodes ?? 62}계층 전개 · 나머지 ${fold.folding_ratio_pct ?? 90.3}% 0000 폴딩 · 가역오차 ${Number(artifact.invertibility_err || 0).toExponential(1)} · ${artifact.elapsed_us ?? 0}μs`
        )
      );

      // Single-shot scale-adaptive Hypersphere Canvas (ZERO idle rAF loop)
      const frameBox = el('div', 'optical-frame-box');
      const canvas = document.createElement('canvas');
      canvas.width = 400;
      canvas.height = 204;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.fillStyle = '#060810';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        const cx = 132;
        const cy = 102;
        const sid = artifact.scale_id || 'S_planet';

        if (sid === 'S_galaxy') {
          // Logarithmic spiral galaxy arms rotated by galaxy_deg
          const gRad = ((Number(orb.galaxy_deg || 0)) * Math.PI) / 180;
          for (let arm = 0; arm < 4; arm++) {
            const armOffset = (arm * Math.PI) / 2 + gRad;
            ctx.strokeStyle = arm === 0 ? 'rgba(56, 189, 248, 0.72)' : 'rgba(148, 163, 184, 0.28)';
            ctx.lineWidth = arm === 0 ? 1.8 : 1.0;
            ctx.beginPath();
            for (let k = 0; k <= 40; k++) {
              const r = 6 + k * 1.9;
              const th = armOffset + k * 0.14;
              const px = cx + Math.cos(th) * r;
              const py = cy + Math.sin(th) * r * 0.72;
              if (k === 0) ctx.moveTo(px, py);
              else ctx.lineTo(px, py);
            }
            ctx.stroke();
          }
          // Solar system focal marker on Orion arm
          const sx = cx + Math.cos(gRad + 2.4) * 52;
          const sy = cy + Math.sin(gRad + 2.4) * 52 * 0.72;
          ctx.fillStyle = '#fbbf24';
          ctx.beginPath();
          ctx.arc(sx, sy, 4.2, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = '#e2e8f0';
          ctx.font = '10px monospace';
          ctx.fillText('태양계 초점', sx + 7, sy + 3);
        } else if (sid === 'S_solar') {
          // Sun -> Earth orbit -> Moon sub-orbit rotated by reversible time_step
          ctx.fillStyle = '#f59e0b';
          ctx.beginPath();
          ctx.arc(cx, cy, 13, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = 'rgba(56, 189, 248, 0.45)';
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.arc(cx, cy, 62, 0, Math.PI * 2);
          ctx.stroke();
          const eAng = (Number(orb.earth_orbit_deg || 42) * Math.PI) / 180;
          const ex = cx + Math.cos(eAng) * 62;
          const ey = cy + Math.sin(eAng) * 62;
          ctx.fillStyle = '#38bdf8';
          ctx.beginPath();
          ctx.arc(ex, ey, 6, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = 'rgba(226, 232, 240, 0.35)';
          ctx.beginPath();
          ctx.arc(ex, ey, 18, 0, Math.PI * 2);
          ctx.stroke();
          const mAng = (Number(orb.moon_orbit_deg || 115) * Math.PI) / 180;
          const mx = ex + Math.cos(mAng) * 18;
          const my = ey + Math.sin(mAng) * 18;
          ctx.fillStyle = '#f8fafc';
          ctx.beginPath();
          ctx.arc(mx, my, 2.8, 0, Math.PI * 2);
          ctx.fill();
          ctx.font = '10px monospace';
          ctx.fillStyle = '#e2e8f0';
          ctx.fillText('지구·달', ex + 10, ey - 8);
        } else if (sid === 'S_planet') {
          // Orthographic planetary globe with continents + live solar terminator
          const R = 76;
          ctx.fillStyle = '#0b1829';
          ctx.beginPath();
          ctx.arc(cx, cy, R, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = 'rgba(56, 189, 248, 0.55)';
          ctx.lineWidth = 1.4;
          ctx.stroke();

          // Latitude/longitude graticule
          ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
          ctx.lineWidth = 0.8;
          for (const latF of [-0.5, 0, 0.5]) {
            const ry = cy - latF * R;
            const halfW = Math.sqrt(Math.max(0, R * R - (latF * R) * (latF * R)));
            ctx.beginPath();
            ctx.moveTo(cx - halfW, ry);
            ctx.lineTo(cx + halfW, ry);
            ctx.stroke();
          }

          // Projected continents/oceans
          const regs = Array.isArray(artifact.globe_regions) ? artifact.globe_regions : [];
          for (const r of regs) {
            if (!r.visible) continue;
            const px = cx + Number(r.x || 0) * (R * 0.92);
            const py = cy - Number(r.y || 0) * (R * 0.92);
            const isFocal = artifact.region && r.id === artifact.region.id;
            ctx.fillStyle = isFocal ? '#fbbf24' : (r.kind === 'ocean' ? '#38bdf8' : '#34d399');
            ctx.beginPath();
            ctx.arc(px, py, isFocal ? 5.2 : 3.2, 0, Math.PI * 2);
            ctx.fill();
            ctx.font = '9px monospace';
            ctx.fillStyle = isFocal ? '#fef3c7' : '#cbd5e1';
            ctx.fillText(String(r.name_ko || '').split(' ')[0], px + 6, py + 3);
          }
        } else {
          // S_biome / S_human / S_micro cross-section & living virtual scene projection
          const sol = Number(bnd.solar_elevation ?? 0.5);
          const tide = Number(bnd.lunar_tide_m ?? 0);
          const skyTop = sol >= 0.2 ? '#1e3a5f' : (sol >= -0.2 ? '#3b2646' : '#080c1a');
          const skyBot = sol >= 0.2 ? '#38bdf8' : (sol >= -0.2 ? '#f59e0b' : '#172038');
          const grad = ctx.createLinearGradient(0, 12, 0, 118);
          grad.addColorStop(0, skyTop);
          grad.addColorStop(1, skyBot);
          ctx.fillStyle = grad;
          ctx.fillRect(16, 14, 232, 102);

          // Sun or Moon disk positioned by inherited solar_elevation
          const sunY = 98 - sol * 64;
          ctx.fillStyle = sol >= -0.1 ? '#fde68a' : '#e2e8f0';
          ctx.beginPath();
          ctx.arc(196, Math.max(24, Math.min(104, sunY)), 9, 0, Math.PI * 2);
          ctx.fill();

          // Land & forest silhouette
          ctx.fillStyle = '#14532d';
          ctx.beginPath();
          ctx.moveTo(16, 116);
          ctx.lineTo(74, 84);
          ctx.lineTo(136, 116);
          ctx.closePath();
          ctx.fill();

          // Ocean surface height driven by inherited lunar_tide_m
          const seaY = 122 - tide * 8;
          ctx.fillStyle = '#0c4a6e';
          ctx.fillRect(16, seaY, 232, 188 - seaY);
          ctx.strokeStyle = 'rgba(125, 211, 252, 0.72)';
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.moveTo(16, seaY);
          ctx.lineTo(248, seaY);
          ctx.stroke();

          // Human harbor/lighthouse beacon at S_human / S_micro
          if (sid === 'S_human' || sid === 'S_micro') {
            ctx.fillStyle = '#f8fafc';
            ctx.fillRect(114, 86, 8, 32);
            ctx.fillStyle = '#fbbf24';
            ctx.beginPath();
            ctx.arc(118, 84, 4.5, 0, Math.PI * 2);
            ctx.fill();
            ctx.fillStyle = '#fef08a';
            ctx.font = '9px monospace';
            ctx.fillText(String((artifact.human_hub && artifact.human_hub.name_ko) || '인간세계').slice(0, 12), 128, 92);
          }
        }

        // Right column OR full-canvas Matrix Dataflow Rotor overlay (Coupled vs Split-Matrix vs Dataflow-Only!)
        const vMode = artifact.view_mode || 'COUPLED';
        const dfStream = Array.isArray(artifact.dataflow_rotor_stream) ? artifact.dataflow_rotor_stream : [];
        if (vMode === 'DATAFLOW_ONLY') {
          ctx.fillStyle = '#040a07';
          ctx.fillRect(0, 0, canvas.width, canvas.height);
          ctx.fillStyle = '#34d399';
          ctx.font = 'bold 10px monospace';
          ctx.fillText('[DATAFLOW ROTOR LAYER · 연출 분리 · 순수 인과 위상 스트림]', 12, 22);
          ctx.font = '9.5px monospace';
          dfStream.forEach((line, i) => {
            ctx.fillStyle = i % 2 === 0 ? '#6ee7b7' : '#34d399';
            ctx.fillText(line.slice(0, 62), 12, 46 + i * 22);
          });
          lineage.forEach((lv, i) => {
            const ly = 136 + i * 11;
            if (ly < 198) {
              ctx.fillStyle = lv.active_focus ? '#fbbf24' : 'rgba(52, 211, 153, 0.58)';
              ctx.fillText(
                `${lv.active_focus ? '▶' : '·'} ${lv.scale_id.padEnd(8)} θ=${String(lv.phase_deg).padStart(5)}° | ${lv.active_focus ? 'R0_ACTIVE' : '0000_SYNC'}`,
                12,
                ly
              );
            }
          });
        } else if (vMode === 'SPLIT_MATRIX') {
          // Right half overlays the live Matrix dataflow rotor code directly alongside the visual projection!
          ctx.fillStyle = 'rgba(4, 12, 8, 0.94)';
          ctx.fillRect(200, 0, 200, canvas.height);
          ctx.strokeStyle = '#34d399';
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(200, 0);
          ctx.lineTo(200, canvas.height);
          ctx.stroke();
          ctx.fillStyle = '#34d399';
          ctx.font = 'bold 9.5px monospace';
          ctx.fillText('DATAFLOW ROTOR (매트릭스)', 208, 20);
          ctx.font = '8.5px monospace';
          dfStream.forEach((line, i) => {
            ctx.fillStyle = '#6ee7b7';
            ctx.fillText(line.slice(0, 32), 208, 40 + i * 18);
          });
          lineage.forEach((lv, i) => {
            ctx.fillStyle = lv.active_focus ? '#fbbf24' : 'rgba(52, 211, 153, 0.65)';
            ctx.fillText(`${lv.active_focus ? '▶' : '·'} ${lv.scale_id} ${lv.phase_deg}°`, 208, 120 + i * 13);
          });
        } else {
          const lx = 264;
          ctx.fillStyle = 'rgba(148, 163, 184, 0.75)';
          ctx.font = '9.5px monospace';
          ctx.fillText('6계층 스케일 축', lx, 22);
          lineage.forEach((lv, idx) => {
            const ly = 44 + idx * 26;
            const active = Boolean(lv.active_focus);
            ctx.fillStyle = active ? '#fbbf24' : 'rgba(148, 163, 184, 0.55)';
            ctx.font = active ? 'bold 10px monospace' : '9.5px monospace';
            ctx.fillText(`${active ? '▶' : '·'} ${lv.title_ko.slice(0, 11)}`, lx, ly);
          });
        }
      }
      frameBox.appendChild(canvas);
      frameBox.appendChild(
        el(
          'div',
          'optical-frame-caption',
          `${artifact.view_mode_ko || '통합 결합'} · ${artifact.direction_ko || ''} · 상속[${bnd.light_state_ko || ''} · 조석 ${bnd.lunar_tide_m ?? 0}m]`
        )
      );
      realmPanel.appendChild(frameBox);

      // Clean compact zoom, time-scrub, and Matrix layer-coupling strip (fires live turns)
      const navStrip = el('div', 'realm-nav-strip');
      const curMode = artifact.view_mode || 'COUPLED';
      const navActions = [
        { label: '거시 줌아웃', cmd: '세계 투영기 거시 줌아웃', disabled: Number(artifact.scale_index) >= 5 },
        { label: '미시 줌인', cmd: '세계 투영기 미시 줌인', disabled: Number(artifact.scale_index) <= 0 },
        { label: '되감기 (-Δt)', cmd: '세계 투영기 시간 되감기', disabled: Number(artifact.time_step) <= -3 },
        { label: '현재 (t₀)', cmd: '세계 투영기 현재 t0 복귀', disabled: Number(artifact.time_step) === 0 },
        { label: '앞감기 (+Δt)', cmd: '세계 투영기 시간 앞감기', disabled: Number(artifact.time_step) >= 3 },
        {
          label: curMode === 'COUPLED' ? '매트릭스 경계투시' : (curMode === 'SPLIT_MATRIX' ? '데이터흐름 단독' : '통합 연출 결합'),
          cmd: curMode === 'COUPLED' ? '세계 투영기 SPLIT_MATRIX' : (curMode === 'SPLIT_MATRIX' ? '세계 투영기 DATAFLOW_ONLY' : '세계 투영기 COUPLED'),
          disabled: false,
        },
      ];
      for (const act of navActions) {
        const b = el('button', 'realm-nav-btn', act.label);
        b.type = 'button';
        b.disabled = act.disabled;
        b.addEventListener('click', () => {
          sendSovereignTurn({ message: act.cmd });
        });
        navStrip.appendChild(b);
      }
      realmPanel.appendChild(navStrip);

      const list = el('div', 'realm-detail-list');
      for (const lv of lineage) {
        const row = el('div', 'realm-detail-row');
        row.appendChild(
          el('span', 'realm-detail-label', `${lv.active_focus ? '▶ ' : ''}${lv.title_ko}`)
        );
        row.appendChild(document.createTextNode(`${lv.state_ko} (${lv.folded_0000_siblings})`));
        list.appendChild(row);
      }
      realmPanel.appendChild(list);
    } else if (artifact.kind === 'causal_multirotor_simulator') {
      const timing = artifact.timing || {};
      const timelines = Array.isArray(artifact.timelines) ? artifact.timelines : [];
      const sweeps = Array.isArray(artifact.rotational_sweep) ? artifact.rotational_sweep : [];

      realmPanel.appendChild(
        el(
          'div',
          'realm-title',
          `다중 로터 · 평행우주 실시간 예측 시뮬레이터 [${artifact.anchor || '인과 중심'}]`
        )
      );
      realmPanel.appendChild(
        el(
          'div',
          'realm-meta',
          `4개 평행우주 × 5프레임 전개 ${timing.us_per_full_4x5_rollout ?? '?'}μs (${timing.us_per_parallel_frame ?? '?'}μs/프레임 · ${(timing.equivalent_predictive_fps || 0).toLocaleString()} FPS 상당) · 채택: ${artifact.selected_universe_ko || ''}`
        )
      );

      // Single-shot static canvas: Left = Multi-Scale Parallel Rotors (S4/S2/S1), Right = t0..t4 Value-Coherence Filmstrip
      const frameBox = el('div', 'optical-frame-box');
      const canvas = document.createElement('canvas');
      canvas.width = 400;
      canvas.height = 196;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.fillStyle = '#07090e';
        ctx.fillRect(0, 0, canvas.width, canvas.height);

        // Left: Multi-scale causal rotor rings
        const cx = 96;
        const cy = 98;
        const ringMap = { S1: 24, S2: 50, S4: 74 };
        for (const [label, r] of [['S4', 74], ['S2', 50], ['S1', 24]]) {
          ctx.beginPath();
          ctx.arc(cx, cy, r, 0, Math.PI * 2);
          ctx.strokeStyle = 'rgba(148, 163, 184, 0.24)';
          ctx.lineWidth = 1;
          ctx.stroke();
          ctx.fillStyle = 'rgba(148, 163, 184, 0.65)';
          ctx.font = '9px monospace';
          ctx.fillText(label, cx + r + 2, cy - 2);
        }

        for (const u of timelines) {
          const frames = Array.isArray(u.frames) ? u.frames : [];
          const col = u.color || '#38bdf8';
          const isSel = u.id === artifact.selected_universe_id;
          ctx.strokeStyle = col;
          ctx.lineWidth = isSel ? 2.2 : 1.15;
          if (u.pruned_early_0000) ctx.setLineDash([3, 3]);
          ctx.beginPath();
          frames.forEach((f, idx) => {
            const rad = ringMap[f.scale_band] || 50;
            const radAng = (Number(f.angle_deg || 0) * Math.PI) / 180;
            const px = cx + Math.cos(radAng) * rad;
            const py = cy + Math.sin(radAng) * rad;
            if (idx === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.stroke();
          ctx.setLineDash([]);
          frames.forEach((f) => {
            const rad = ringMap[f.scale_band] || 50;
            const radAng = (Number(f.angle_deg || 0) * Math.PI) / 180;
            const px = cx + Math.cos(radAng) * rad;
            const py = cy + Math.sin(radAng) * rad;
            ctx.fillStyle = f.pruned_0000 ? '#ef4444' : col;
            ctx.beginPath();
            ctx.arc(px, py, isSel ? 3.2 : 2.2, 0, Math.PI * 2);
            ctx.fill();
          });
        }

        // Right: Parallel Universe Filmstrip Value-Coherence Trajectories (t0 -> t4)
        const gx = 204;
        const gy = 26;
        const gw = 178;
        const gh = 140;
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
        ctx.lineWidth = 1;
        ctx.strokeRect(gx, gy, gw, gh);

        // 0000 pruning danger line at y = 0.18
        const pruneY = gy + gh * (1 - 0.18);
        ctx.strokeStyle = 'rgba(248, 113, 113, 0.45)';
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(gx, pruneY);
        ctx.lineTo(gx + gw, pruneY);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = 'rgba(248, 113, 113, 0.75)';
        ctx.font = '9px monospace';
        ctx.fillText('0000 차단선', gx + 4, pruneY - 3);

        for (let t = 0; t < 5; t++) {
          const tx = gx + (t / 4) * gw;
          ctx.fillStyle = 'rgba(203, 213, 225, 0.72)';
          ctx.fillText(`t${t}`, tx - 4, gy + gh + 14);
        }

        for (const u of timelines) {
          const frames = Array.isArray(u.frames) ? u.frames : [];
          const col = u.color || '#38bdf8';
          const isSel = u.id === artifact.selected_universe_id;
          ctx.strokeStyle = col;
          ctx.lineWidth = isSel ? 2.4 : 1.25;
          if (u.pruned_early_0000) ctx.setLineDash([4, 3]);
          ctx.beginPath();
          frames.forEach((f, idx) => {
            const tx = gx + (idx / 4) * gw;
            const ty = gy + gh * (1 - Math.max(0, Math.min(1, Number(f.value_coherence || 0))));
            if (idx === 0) ctx.moveTo(tx, ty);
            else ctx.lineTo(tx, ty);
          });
          ctx.stroke();
          ctx.setLineDash([]);
        }
      }
      frameBox.appendChild(canvas);
      frameBox.appendChild(
        el(
          'div',
          'optical-frame-caption',
          `좌: 공유 인과 구조 위 4중 로터 위상 회전(S4·S2·S1) · 우: t₀→t₄ 평행우주 가치공명 궤적 (0000 중도 차단 ${artifact.pruned_branches_0000 || 0}건)`
        )
      );
      realmPanel.appendChild(frameBox);

      const list = el('div', 'realm-detail-list');
      for (const sw of sweeps.slice(0, 4)) {
        const sRow = el('div', 'realm-detail-row');
        sRow.appendChild(el('span', 'realm-detail-label', sw.axis_ko || `${sw.angle_deg}°`));
        sRow.appendChild(document.createTextNode(sw.insight_ko || ''));
        list.appendChild(sRow);
      }
      for (const u of timelines) {
        const uRow = el('div', 'realm-detail-row');
        const statusTag = u.id === artifact.selected_universe_id
          ? '채택'
          : (u.pruned_early_0000 ? '0000 중도차단' : '대안 유지');
        uRow.appendChild(
          el('span', 'realm-detail-label', `${u.name_ko} · ${statusTag} (${u.final_value_coherence})`)
        );
        uRow.appendChild(
          document.createTextNode(
            (u.frames || []).map((f) => `${f.t_label}[${f.scale_band}] ${f.state_ko}`).join(' → ')
          )
        );
        list.appendChild(uRow);
      }
      realmPanel.appendChild(list);
    } else if (artifact.kind === 'associative_world_organism') {
      if (artifact.mode === 'multi_angle_diagnostic') {
        const sm = artifact.summary_metrics || {};
        const curve = Array.isArray(artifact.latency_curve) ? artifact.latency_curve : [];
        const traj = Array.isArray(artifact.trajectory) ? artifact.trajectory : [];

        realmPanel.appendChild(
          el('div', 'realm-title', '연상기억 재구축 · 재분석 감소 · 지연속도 · 인지변화 다각도 실측')
        );
        realmPanel.appendChild(
          el(
            'div',
            'realm-meta',
            `N=600 단순축적 대비 ${sm.n600_speedup_vs_flat_x ?? '?'}× 고속 (${sm.n600_flat_us ?? '?'}μs → ${sm.n600_hier_us ?? '?'}μs) · 재분석 부담 ${sm.effort_cold_pct ?? '?'}% → ${sm.effort_gestalt_pct ?? '?'}% · 구조 압축 ${sm.compression_pct ?? 0}%`
          )
        );

        const list = el('div', 'realm-detail-list');
        for (const pt of curve) {
          const row = el('div', 'realm-detail-row');
          row.appendChild(el('span', 'realm-detail-label', `기억 N=${pt.memory_units_n} 지연`));
          row.appendChild(
            document.createTextNode(
              `단일재분석 ${pt.monolithic_us}μs · 단순축적 ${pt.flat_accum_us}μs(${pt.flat_lookup_ops_per_scene}회) · 재구축계층 ${pt.reconstructed_hier_us}μs(${pt.hier_lookup_ops_per_scene}회) — ${pt.speedup_vs_flat_x}× 고속`
            )
          );
          list.appendChild(row);
        }
        for (const st of traj) {
          const row = el('div', 'realm-detail-row');
          row.appendChild(el('span', 'realm-detail-label', `${st.stage_ko} (${st.elapsed_us}μs)`));
          row.appendChild(
            document.createTextNode(
              `신규 재분석 ${st.reanalysis_effort_pct}% · 절감 ${st.optimization_saved_pct}% · 인지양상: ${(st.cognitive_modes || []).join(', ') || '초기 분별'}`
            )
          );
          list.appendChild(row);
        }
        realmPanel.appendChild(list);
      } else {
        const decisions = Array.isArray(artifact.decisions) ? artifact.decisions : [];
        const updates = Array.isArray(artifact.world_updates) ? artifact.world_updates : [];
        const recon = artifact.reconstruction || {};

        realmPanel.appendChild(
          el(
            'div',
            'realm-title',
            `재구축형 병렬 연상기억 · 가치 우선순위 세계 (틱 #${artifact.tick || 1} · ${artifact.elapsed_us ?? 0}μs)`
          )
        );
        realmPanel.appendChild(
          el(
            'div',
            'realm-meta',
            `연상 재사용 ${artifact.associative_reuse_pct ?? 0}% · 신규 틈새 재분석 ${artifact.reanalysis_effort_pct ?? 0}% · 절감 ${artifact.optimization_saved_pct ?? 0}% · R₀ 청크 ${recon.r0_hot_chunks ?? 0} · 원형 ${recon.schema_prototypes ?? 0} · 압축 ${recon.structural_compression_pct ?? 0}%`
          )
        );

        const list = el('div', 'realm-detail-list');
        if (artifact.effort_trend_ko) {
          const tRow = el('div', 'realm-detail-row');
          tRow.appendChild(el('span', 'realm-detail-label', '연상기억 재구축·최적화 실측'));
          tRow.appendChild(document.createTextNode(artifact.effort_trend_ko));
          list.appendChild(tRow);
        }
        for (const dec of decisions.slice(0, 5)) {
          const row = el('div', 'realm-detail-row');
          row.appendChild(el('span', 'realm-detail-label', `${dec.fate_ko || dec.fate} · 포개짐 ${dec.overlap_pct ?? 0}%`));
          row.appendChild(document.createTextNode(`"${dec.stimulus}" — ${dec.reason_ko || ''}`));
          list.appendChild(row);
        }
        if (updates.length > 0) {
          const uRow = el('div', 'realm-detail-row');
          uRow.appendChild(el('span', 'realm-detail-label', '살아있는 세계 반영'));
          uRow.appendChild(document.createTextNode(updates.join(' · ')));
          list.appendChild(uRow);
        }
        realmPanel.appendChild(list);
      }
    } else if (artifact.kind === 'open_ontological_cognition') {
      const disc = artifact.discernment || {};
      const four = artifact.four_axis_boundary || {};
      const revs = Array.isArray(artifact.reclassification_events) ? artifact.reclassification_events : [];
      const concepts = Array.isArray(artifact.concept_summaries) ? artifact.concept_summaries : [];

      realmPanel.appendChild(
        el(
          'div',
          'realm-title',
          disc.mode_ko || '열린 존재 인지 · 재분류 · 경계 분별'
        )
      );
      realmPanel.appendChild(
        el(
          'div',
          'realm-meta',
          `누적 살아있는 개념 ${artifact.living_concept_count || 0}개 · 관계 경계 ${artifact.living_relation_count || 0}선 · 사유 턴 #${artifact.turn_count || 1}`
        )
      );

      const list = el('div', 'realm-detail-list');
      if (disc.shared_ground_ko) {
        const r1 = el('div', 'realm-detail-row');
        r1.appendChild(el('span', 'realm-detail-label', '공통 바닥 · 존재 파악'));
        r1.appendChild(document.createTextNode(disc.shared_ground_ko));
        list.appendChild(r1);
      }
      if (disc.boundary_of_difference_ko) {
        const r2 = el('div', 'realm-detail-row');
        r2.appendChild(el('span', 'realm-detail-label', '갈림길 경계 · 분별'));
        r2.appendChild(document.createTextNode(disc.boundary_of_difference_ko));
        list.appendChild(r2);
      }
      if (disc.appearance_vs_essence_ko) {
        const r3 = el('div', 'realm-detail-row');
        r3.appendChild(el('span', 'realm-detail-label', '겉과 속 · 본질 분별'));
        r3.appendChild(document.createTextNode(disc.appearance_vs_essence_ko));
        list.appendChild(r3);
      }
      if (revs.length > 0) {
        const r4 = el('div', 'realm-detail-row');
        r4.appendChild(el('span', 'realm-detail-label', `실시간 재분류 · 기준 개정 (${revs.length})`));
        r4.appendChild(document.createTextNode(revs.map((e) => `${e.entity}[${e.event_ko}] — ${e.detail_ko}`).slice(0, 2).join(' · ')));
        list.appendChild(r4);
      }
      if (four.ignorance_boundary_ko) {
        const r5 = el('div', 'realm-detail-row');
        r5.appendChild(el('span', 'realm-detail-label', '무지의 경계 (미관측 사각지대)'));
        r5.appendChild(document.createTextNode(four.ignorance_boundary_ko));
        list.appendChild(r5);
      }
      if (concepts.length > 0) {
        const r6 = el('div', 'realm-detail-row');
        r6.appendChild(el('span', 'realm-detail-label', `스스로 쌓은 개념 기억 (${concepts.length})`));
        r6.appendChild(
          document.createTextNode(
            concepts
              .slice(0, 5)
              .map((c) => `${c.name}(v${c.revision}·관측${c.observations_count})`)
              .join(' · ')
          )
        );
        list.appendChild(r6);
      }
      realmPanel.appendChild(list);
    } else if (artifact.kind === 'structural_meta_gear') {
      const hz = artifact.horizontal_superpose || {};
      const diag = artifact.diagonal_cross_ray || {};
      const rot = artifact.cube_rotation || {};
      const hwTiers = Array.isArray(artifact.hardware_protocol_tiers) ? artifact.hardware_protocol_tiers : [];
      const migrations = Array.isArray(artifact.shell_migrations_ko) ? artifact.shell_migrations_ko : [];
      const vizHs = artifact.viz_hypersphere || null;
      realmPanel.appendChild(
        el(
          'div',
          'realm-title',
          artifact.scenario_title_ko || '하이퍼스피어 가상메모리 · 물리 웨어계층 스케일로터'
        )
      );
      realmPanel.appendChild(
        el(
          'div',
          'realm-meta',
          hwTiers.length >= 4
            ? `${hwTiers[0].min_unit_ko} · ${hwTiers[1].min_unit_ko} · ${hwTiers[3].min_unit_ko} · 회전[${rot.rotation_mode || ''}]`
            : `동심 하이퍼스피어(R₀~R₃) · 회전[${rot.rotation_mode || ''}]`
        )
      );
      if (vizHs) {
        const frameBox = el('div', 'optical-frame-box');
        const canvas = document.createElement('canvas');
        canvas.width = 400;
        canvas.height = 208;
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.fillStyle = '#07090e';
          ctx.fillRect(0, 0, canvas.width, canvas.height);
          const cx = 200;
          const cy = 104;
          const radii = [16, 44, 70, 92];
          const shellColors = ['#f8fafc', '#38bdf8', '#f59e0b', '#64748b'];
          const shellShort = ['R₀ 캐시', 'R₁ RAM', 'R₂ GPU', 'R₃ SSD'];

          // Draw concentric hyperspherical rings (R3 outer -> R0 center)
          for (let i = 3; i >= 0; i--) {
            ctx.beginPath();
            ctx.arc(cx, cy, radii[i], 0, Math.PI * 2);
            ctx.strokeStyle = i === 0 ? 'rgba(248,250,252,0.75)' : (i === 1 ? 'rgba(56,189,248,0.45)' : (i === 2 ? 'rgba(245,158,11,0.34)' : 'rgba(100,116,139,0.28)'));
            ctx.lineWidth = i === 0 ? 1.6 : 1;
            ctx.stroke();
            ctx.fillStyle = shellColors[i];
            ctx.font = '10px monospace';
            if (i > 0) {
              ctx.fillText(shellShort[i], cx + radii[i] + 4, cy - 3);
            }
          }

          // Plot orbs on their real hardware shell rings
          const orbCoords = {};
          const orbs = Array.isArray(vizHs.orbs) ? vizHs.orbs : [];
          for (const orb of orbs) {
            const sIdx = Math.max(0, Math.min(3, Number(orb.shell_index || 0)));
            const rad = sIdx === 0 ? 0 : radii[sIdx];
            const ang = (Number(orb.angle_deg || 0) * Math.PI) / 180;
            const ox = cx + Math.cos(ang) * rad;
            const oy = cy + Math.sin(ang) * rad;
            orbCoords[orb.id] = [ox, oy];
          }

          // Gravitational coupling arcs between live code stars (when in galaxy mode)
          const gravEdges = Array.isArray(vizHs.gravitational_edges) ? vizHs.gravitational_edges : [];
          for (const edge of gravEdges) {
            const pA = orbCoords[edge.a];
            const pB = orbCoords[edge.b];
            if (!pA || !pB) continue;
            ctx.strokeStyle = Number(edge.strength || 0) >= 2.0 ? 'rgba(56,189,248,0.42)' : 'rgba(148,163,184,0.20)';
            ctx.lineWidth = Number(edge.strength || 0) >= 2.0 ? 1.3 : 0.8;
            ctx.beginPath();
            ctx.moveTo(pA[0], pA[1]);
            ctx.lineTo(pB[0], pB[1]);
            ctx.stroke();
          }

          // Focal star's orbiting self-describing satellite spectrum ring (cos, sin)
          const focalSats = Array.isArray(vizHs.focal_satellites) ? vizHs.focal_satellites : [];
          if (focalSats.length > 0) {
            ctx.beginPath();
            ctx.arc(cx, cy, 26, 0, Math.PI * 2);
            ctx.strokeStyle = 'rgba(248,250,252,0.22)';
            ctx.setLineDash([2, 3]);
            ctx.lineWidth = 1;
            ctx.stroke();
            ctx.setLineDash([]);
            for (const sat of focalSats.slice(0, 8)) {
              const cs = Array.isArray(sat.cos_sin) ? sat.cos_sin : [1, 0];
              const sx = cx + Number(cs[0]) * 26;
              const sy = cy + Number(cs[1]) * 26;
              ctx.fillStyle = '#e0f2fe';
              ctx.beginPath();
              ctx.arc(sx, sy, 2.0, 0, Math.PI * 2);
              ctx.fill();
            }
          }

          // Rotor-oriented Globe Cross-Section Slice Plane (cuts across S^2 to inspect interior & orbits)
          const gSlice = vizHs.globe_slice || null;
          if (gSlice && typeof gSlice.slice_angle_deg === 'number') {
            const sRad = ((gSlice.slice_angle_deg + 90) * Math.PI) / 180;
            ctx.strokeStyle = 'rgba(244, 114, 182, 0.65)';
            ctx.setLineDash([4, 3]);
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            ctx.moveTo(cx - Math.cos(sRad) * 98, cy - Math.sin(sRad) * 98);
            ctx.lineTo(cx + Math.cos(sRad) * 98, cy + Math.sin(sRad) * 98);
            ctx.stroke();
            ctx.setLineDash([]);
          }

          // Spiral cross-shell diagonal ray (R0 -> R1 -> R2 -> R3)
          const spiral = Array.isArray(vizHs.spiral_ray) ? vizHs.spiral_ray : [];
          if (spiral.length > 1) {
            ctx.strokeStyle = '#f59e0b';
            ctx.lineWidth = 1.6;
            ctx.beginPath();
            spiral.forEach((step, idx) => {
              const sIdx = Math.max(0, Math.min(3, idx));
              const rad = sIdx === 0 ? 0 : radii[sIdx];
              const ang = (Number(step.angle_deg || 0) * Math.PI) / 180;
              const sx = cx + Math.cos(ang) * rad;
              const sy = cy + Math.sin(ang) * rad;
              if (idx === 0) ctx.moveTo(sx, sy);
              else ctx.lineTo(sx, sy);
            });
            ctx.stroke();
          }

          // Draw each memory orb / gravitational star & crisp label
          for (const orb of orbs) {
            const pos = orbCoords[orb.id];
            if (!pos) continue;
            const sIdx = Math.max(0, Math.min(3, Number(orb.shell_index || 0)));
            const massBoost = orb.semantic_mass ? Math.min(2.6, Math.max(0, Number(orb.semantic_mass) * 0.12)) : 0;
            ctx.fillStyle = shellColors[sIdx];
            ctx.beginPath();
            ctx.arc(pos[0], pos[1], (sIdx === 0 ? 5.2 : 3.2) + massBoost * 0.5, 0, Math.PI * 2);
            ctx.fill();
            ctx.fillStyle = sIdx <= 1 ? '#e2e8f0' : 'rgba(203,213,225,0.75)';
            ctx.font = '10px sans-serif';
            const shortLbl = String(orb.label_ko || '').split('(')[0].replace(/\.(py|js)$/, '').trim();
            ctx.fillText(shortLbl, pos[0] + 6, pos[1] + 3);
          }

          ctx.fillStyle = 'rgba(203, 213, 225, 0.72)';
          ctx.font = '10px monospace';
          ctx.fillText((vizHs.mode === 'galaxy' ? '은하핵 R₀: ' : 'R₀ 중심원: ') + (vizHs.focal_label_ko || ''), 12, 16);
          const rt = vizHs.rotor_telemetry || artifact.rotor_telemetry || null;
          if (rt && Array.isArray(rt.quaternion_wxyz)) {
            const q = rt.quaternion_wxyz;
            ctx.fillStyle = '#38bdf8';
            ctx.fillText(`q=(${q[0].toFixed(2)},${q[1].toFixed(2)},${q[2].toFixed(2)},${q[3].toFixed(2)})`, 12, 184);
          }
          ctx.fillStyle = '#f59e0b';
          ctx.fillText(
            vizHs.mode === 'galaxy'
              ? `중력 은하 · 단면 슬라이스(${gSlice ? gSlice.slice_angle_deg : 35}°) · R₀→R₃`
              : '나선 관통 R₀→R₃ (비그리드 구면 로터)',
            12,
            198
          );
        }
        frameBox.appendChild(canvas);
        const rtCap = vizHs.rotor_telemetry || artifact.rotor_telemetry || null;
        const cosSinTxt =
          rtCap && Array.isArray(rtCap.ring_wave_cos_sin)
            ? ` · 링 위상(cos ${rtCap.ring_wave_cos_sin[0]}, sin ${rtCap.ring_wave_cos_sin[1]})`
            : '';
        frameBox.appendChild(
          el(
            'div',
            'optical-frame-caption',
            vizHs.mode === 'galaxy'
              ? `실제 파일 ${(vizHs.orbs || []).length}개 별 · 중력선 ${(vizHs.gravitational_edges || []).length}개 · 위성 ${(vizHs.focal_satellites || []).length}개${cosSinTxt}`
              : (migrations.length > 0
                  ? `쿼터니언 회전 승격/강등 ${migrations.length}건 · ${migrations[0]}${cosSinTxt}`
                  : `중심원 R₀(${vizHs.focal_label_ko || ''}) 기준 S² 쿼터니언 정렬${cosSinTxt}`)
          )
        );
        realmPanel.appendChild(frameBox);
      }
      const list = el('div', 'realm-detail-list');
      const gv = artifact.galaxy_view || null;
      if (gv && gv.moon_internal_slice) {
        const ms = gv.moon_internal_slice;
        const mRow = el('div', 'realm-detail-row');
        mRow.appendChild(el('span', 'realm-detail-label', `달 내부 단면 슬라이스 [${ms.moon_name}]`));
        mRow.appendChild(document.createTextNode(`${ms.crust_ko} · ${ms.mantle_ko} · ${ms.core_ko}`));
        list.appendChild(mRow);
      }
      if (gv && Array.isArray(gv.focal_satellites) && gv.focal_satellites.length > 0) {
        const satRow = el('div', 'realm-detail-row');
        satRow.appendChild(el('span', 'realm-detail-label', `은하핵 자기설명 위성 스펙트럼 (${gv.focal_satellites.length})`));
        satRow.appendChild(
          document.createTextNode(
            gv.focal_satellites
              .slice(0, 6)
              .map((s) => `${s.name}(${s.cos_sin[0]},${s.cos_sin[1]})`)
              .join(' · ')
          )
        );
        list.appendChild(satRow);
      }
      const rtRowData = artifact.rotor_telemetry || (vizHs && vizHs.rotor_telemetry) || null;
      if (rtRowData && Array.isArray(rtRowData.quaternion_wxyz)) {
        const q = rtRowData.quaternion_wxyz;
        const wv = rtRowData.ring_wave_cos_sin || [1, 0];
        const qRow = el('div', 'realm-detail-row');
        qRow.appendChild(el('span', 'realm-detail-label', '비그리드 쿼터니언 로터 · cos/sin 링'));
        qRow.appendChild(
          document.createTextNode(
            `q=(${q.join(', ')}) · 회전 ${rtRowData.rotation_angle_deg}° · ||q||=${rtRowData.quaternion_norm} · 링(cos=${wv[0]}, sin=${wv[1]}) · 구면오차 ${rtRowData.max_sphere_norm_error}`
          )
        );
        list.appendChild(qRow);
      }
      if (hwTiers.length >= 4) {
        const hwRow = el('div', 'realm-detail-row');
        hwRow.appendChild(el('span', 'realm-detail-label', '물리 웨어계층 프로토콜'));
        hwRow.appendChild(
          document.createTextNode(
            `R₀ ${hwTiers[0].min_unit_ko} → R₁ ${hwTiers[1].min_unit_ko}(${hwTiers[1].capacity_ko}) → R₂ ${hwTiers[2].capacity_ko} → R₃ ${hwTiers[3].min_unit_ko}(${hwTiers[3].capacity_ko})`
          )
        );
        list.appendChild(hwRow);
      }
      const invs = Array.isArray(hz.invariants) ? hz.invariants : [];
      if (invs.length > 0) {
        const r1 = el('div', 'realm-detail-row');
        r1.appendChild(el('span', 'realm-detail-label', `R₀⊗R₁ 공명 일치 (${invs.length})`));
        r1.appendChild(document.createTextNode(invs.map((x) => x.summary_ko).slice(0, 2).join(' · ')));
        list.appendChild(r1);
      }
      const divs = Array.isArray(hz.divergences) ? hz.divergences : [];
      if (divs.length > 0) {
        const r2 = el('div', 'realm-detail-row');
        r2.appendChild(el('span', 'realm-detail-label', `스펙트럼 분기 (${divs.length})`));
        r2.appendChild(document.createTextNode(divs[0].summary_ko));
        list.appendChild(r2);
      }
      const prots = Array.isArray(hz.protrusions) ? hz.protrusions : [];
      if (prots.length > 0) {
        const r3 = el('div', 'realm-detail-row');
        r3.appendChild(el('span', 'realm-detail-label', 'B\\A 경계 재인식'));
        r3.appendChild(document.createTextNode(prots[0].note_ko));
        list.appendChild(r3);
      }
      if (diag.synthesis_ko) {
        const r4 = el('div', 'realm-detail-row');
        r4.appendChild(el('span', 'realm-detail-label', '나선 대각선 관통'));
        r4.appendChild(document.createTextNode(diag.synthesis_ko));
        list.appendChild(r4);
      }
      if (rot.description_ko) {
        const r5 = el('div', 'realm-detail-row');
        r5.appendChild(el('span', 'realm-detail-label', '원점 회전 · 승격/강등'));
        r5.appendChild(document.createTextNode(rot.description_ko));
        list.appendChild(r5);
      }
      realmPanel.appendChild(list);
    }

    const foldMs = Number(attention.auto_fold_remaining_ms || 0);
    if (foldMs > 0) {
      realmPanel.appendChild(
        el('div', 'realm-fold-note', `관측 완료 · ${Math.max(1, Math.round(foldMs / 1000))}초 후 엘리시아가 자동 휴면(0000)/백그라운드로 접어둠`)
      );
      autoFoldTimer = setTimeout(() => {
        closeRealmPanel();
        fetchStateQuietly();
      }, foldMs + 300);
    }

    realmPanel.classList.add('is-open');
    realmPanel.setAttribute('aria-hidden', 'false');
  }

  function renderHistory(history) {
    if (!Array.isArray(history)) return;
    let added = false;
    for (const item of history) {
      if (!item || !item.id || renderedIds.has(item.id)) continue;
      renderedIds.add(item.id);
      added = true;

      const isUser = item.role === 'user';
      const isAuto = item.turn_kind === 'autonomous_pulse';
      const row = el(
        'article',
        `turn-entry ${isUser ? 'is-user' : 'is-elysia'}${isAuto ? ' is-autonomous' : ''}`
      );
      if (!isUser && item.provenance_ko) {
        row.appendChild(el('div', 'turn-provenance', item.provenance_ko));
      }
      row.appendChild(el('div', 'turn-body', item.text || ''));
      streamEl.appendChild(row);
    }
    if (added) {
      streamEl.scrollTop = streamEl.scrollHeight;
    }
  }

  function applySovereignPayload(data) {
    if (!data || data.status !== 'ok') return;
    updatePortraitFromState(data);
    updateAttentionHeader(data.sovereign_attention, data.fractal_manifold, data.teleological_plan);
    renderRealmArtifact(data.sovereign_attention, data.realm_artifact);
    renderHistory(data.history);
  }

  async function fetchStateQuietly() {
    try {
      const res = await fetch('/api/elysia/sovereign-state', { cache: 'no-store' });
      if (!res.ok) return;
      const data = await res.json();
      applySovereignPayload(data);
    } catch (_) {}
  }

  function scheduleIdlePulse() {
    if (idlePulseTimer) {
      clearTimeout(idlePulseTimer);
      idlePulseTimer = null;
    }
    // If Elysia already chose dormant_static_ice (0000), stay completely silent until user speaks!
    if (lastActiveRealm === 'dormant_static_ice') return;

    idlePulseTimer = setTimeout(async () => {
      if (document.hidden || isBusy || (inputEl && inputEl.value.trim().length > 0)) {
        scheduleIdlePulse();
        return;
      }
      if (Date.now() - lastActivityMs < 26000) {
        scheduleIdlePulse();
        return;
      }
      await sendSovereignTurn({ autonomous_pulse: true });
    }, 28000);
  }

  async function sendSovereignTurn(payload) {
    if (isBusy) return;
    isBusy = true;
    submitEl.disabled = true;
    statusEl.textContent = payload.autonomous_pulse
      ? '엘리시아가 단일 주의 축에서 자발적 탐색 여부를 살피는 중...'
      : '엘리시아가 단일 스케일 축으로 의도를 가늠하는 중...';

    try {
      const res = await fetch('/api/elysia/sovereign-turn', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok || data.status !== 'ok') {
        statusEl.textContent = (data && data.message) || '응답을 받아오지 못했습니다.';
      } else {
        statusEl.textContent = '';
        applySovereignPayload(data);
      }
    } catch (_) {
      statusEl.textContent = '연결이 잠시 흔들렸습니다. 다시 말을 건네보세요.';
    } finally {
      isBusy = false;
      submitEl.disabled = false;
      lastActivityMs = Date.now();
      scheduleIdlePulse();
    }
  }

  const mediaFileInputEl = document.getElementById('mediaFileInput');
  const mediaAttachBtnEl = document.getElementById('mediaAttachBtn');
  let pendingMediaDataUrl = '';
  let pendingMediaFilename = '';

  if (mediaAttachBtnEl && mediaFileInputEl) {
    mediaAttachBtnEl.addEventListener('click', () => {
      if (isBusy) return;
      mediaFileInputEl.click();
    });
    mediaFileInputEl.addEventListener('change', () => {
      const file = mediaFileInputEl.files && mediaFileInputEl.files[0];
      if (!file) return;
      if (file.size > 8 * 1024 * 1024) {
        statusEl.textContent = '8MB 이하의 실제 영상·사진·소리 파일을 선택해 주세요.';
        mediaFileInputEl.value = '';
        return;
      }
      const reader = new FileReader();
      reader.onload = () => {
        pendingMediaDataUrl = typeof reader.result === 'string' ? reader.result : '';
        pendingMediaFilename = file.name || 'media';
        mediaAttachBtnEl.classList.add('has-file');
        mediaAttachBtnEl.textContent = '첨부됨';
        statusEl.textContent = `실세계 미디어 준비됨: ${pendingMediaFilename} (전송을 누르면 직접 해독·재분류합니다)`;
      };
      reader.readAsDataURL(file);
    });
  }

  formEl.addEventListener('submit', (ev) => {
    ev.preventDefault();
    const message = inputEl.value.trim();
    if ((!message && !pendingMediaDataUrl) || isBusy) return;
    const payload = { message };
    if (pendingMediaDataUrl) {
      payload.media_data_url = pendingMediaDataUrl;
      payload.media_filename = pendingMediaFilename;
      pendingMediaDataUrl = '';
      pendingMediaFilename = '';
      if (mediaFileInputEl) mediaFileInputEl.value = '';
      if (mediaAttachBtnEl) {
        mediaAttachBtnEl.classList.remove('has-file');
        mediaAttachBtnEl.textContent = '미디어';
      }
    }
    inputEl.value = '';
    lastActivityMs = Date.now();
    sendSovereignTurn(payload);
  });

  inputEl.addEventListener('input', () => {
    lastActivityMs = Date.now();
  });

  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) {
      lastActivityMs = Date.now();
      fetchStateQuietly();
      scheduleIdlePulse();
    } else if (idlePulseTimer) {
      clearTimeout(idlePulseTimer);
      idlePulseTimer = null;
    }
  });

  // Boot cleanly: load single snapshot, upgrade portrait progressively, arm calm idle pulse
  fetchStateQuietly().then(() => {
    scheduleIdlePulse();
  });
})();
