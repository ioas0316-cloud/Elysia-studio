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

  function updateAttentionHeader(attention) {
    if (!attention) return;
    lastActiveRealm = attention.active_realm || 'dialogue_presence';
    activeFocusText.textContent = `집중: ${attention.active_short_ko || '대화'} (${attention.active_scale || 'S2'})`;

    const parts = [];
    if (Array.isArray(attention.background_labels_ko) && attention.background_labels_ko.length > 0) {
      parts.push(`백그라운드: ${attention.background_labels_ko.join(' · ')}`);
    }
    if (Array.isArray(attention.dormant_labels_ko) && attention.dormant_labels_ko.length > 0) {
      parts.push(`휴면(0000): ${attention.dormant_labels_ko.join(' · ')}`);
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
    realmPanel.classList.remove('is-open');
    realmPanel.setAttribute('aria-hidden', 'true');
  }

  function renderRealmArtifact(attention, artifact) {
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
      realmPanel.appendChild(el('div', 'realm-title', `${artifact.scene_label_ko} · ${artifact.focus_zoom}× 광학 초점`));
      realmPanel.appendChild(
        el(
          'div',
          'realm-meta',
          `${artifact.retinal_rings}×${artifact.retinal_sectors} 로그-극좌표 위상격자 → ${artifact.memory_projection_dim}D 정적 기억 투영 · 비인지 우회 ${artifact.non_cognitive_bypass_pct}%`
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
    updateAttentionHeader(data.sovereign_attention);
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

  formEl.addEventListener('submit', (ev) => {
    ev.preventDefault();
    const message = inputEl.value.trim();
    if (!message || isBusy) return;
    inputEl.value = '';
    lastActivityMs = Date.now();
    sendSovereignTurn({ message });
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
