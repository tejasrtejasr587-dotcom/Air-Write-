/* airwrite/studio_ui.js - Modular Finger-Only Overlay, Filmstrip & Studio Customization UI */
(function (globalScope) {
  'use strict';

  const FINGER_LIST = ['thumb', 'index', 'middle', 'ring', 'little'];

  function drawFingerOverlayCanvas(canvas, fingerOverlay, opts = {}) {
    if (!canvas || typeof canvas.getContext !== 'function' || !fingerOverlay) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const dpr = Math.max(1, Number(canvas._airwriteDpr || 1));
    const rawW = canvas.width || 480;
    const rawH = canvas.height || 360;
    const w = rawW / dpr;
    const h = rawH / dpr;
    if (typeof ctx.setTransform === 'function') {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
    }
    if (opts.clear !== false) {
      ctx.clearRect(0, 0, rawW, rawH);
    }
    if (dpr !== 1 && typeof ctx.setTransform === 'function') {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    if (Array.isArray(opts.reachBox) && opts.reachBox.length === 4) {
      ctx.save();
      ctx.strokeStyle = '#5ab450';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(
        opts.reachBox[0] * w,
        opts.reachBox[1] * h,
        (opts.reachBox[2] - opts.reachBox[0]) * w,
        (opts.reachBox[3] - opts.reachBox[1]) * h
      );
      ctx.restore();
    }

    const trail = Array.isArray(fingerOverlay.trail) ? fingerOverlay.trail : [];
    if (trail.length >= 2 && typeof ctx.moveTo === 'function') {
      ctx.save();
      ctx.strokeStyle = fingerOverlay.active_color || '#38bdf8';
      ctx.lineWidth = 2;
      ctx.globalAlpha = 0.55;
      ctx.beginPath();
      ctx.moveTo(trail[0][0] * w, trail[0][1] * h);
      for (let i = 1; i < trail.length; i += 1) {
        ctx.lineTo(trail[i][0] * w, trail[i][1] * h);
      }
      ctx.stroke();
      ctx.restore();
    }

    const segments = Array.isArray(fingerOverlay.bone_segments) ? fingerOverlay.bone_segments : [];
    if (typeof ctx.moveTo === 'function') {
      for (const seg of segments) {
        if (!seg || !Array.isArray(seg.p0) || !Array.isArray(seg.p1)) continue;
        ctx.save();
        ctx.strokeStyle = seg.color || '#38bdf8';
        ctx.globalAlpha = typeof seg.opacity === 'number' ? seg.opacity : 1.0;
        ctx.lineWidth = seg.width || 3;
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(seg.p0[0] * w, seg.p0[1] * h);
        ctx.lineTo(seg.p1[0] * w, seg.p1[1] * h);
        ctx.stroke();
        ctx.restore();
      }
    }

    const joints = Array.isArray(fingerOverlay.joints) ? fingerOverlay.joints : [];
    for (const j of joints) {
      if (!j || !Array.isArray(j.xy)) continue;
      ctx.save();
      ctx.fillStyle = j.color || '#38bdf8';
      ctx.globalAlpha = typeof j.opacity === 'number' ? j.opacity : 1.0;
      ctx.beginPath();
      ctx.arc(j.xy[0] * w, j.xy[1] * h, j.is_tip ? 4 : 3, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    const palmAnchor = fingerOverlay.palm_anchor_xy;
    const tip = fingerOverlay.tip_xy;
    if (Array.isArray(palmAnchor) && palmAnchor.length === 2 && typeof ctx.moveTo === 'function') {
      const px = palmAnchor[0] * w;
      const py = palmAnchor[1] * h;
      ctx.save();
      if (fingerOverlay.tracking_anchor === 'whole_hand' && Array.isArray(tip) && tip.length === 2) {
        ctx.strokeStyle = fingerOverlay.active_color || '#38bdf8';
        ctx.globalAlpha = 0.7;
        ctx.lineWidth = 1.6;
        if (typeof ctx.setLineDash === 'function') ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(px, py);
        ctx.lineTo(tip[0] * w, tip[1] * h);
        ctx.stroke();
        if (typeof ctx.setLineDash === 'function') ctx.setLineDash([]);
      }
      ctx.strokeStyle = fingerOverlay.active_color || '#38bdf8';
      ctx.fillStyle = fingerOverlay.active_color || '#38bdf8';
      ctx.globalAlpha = 0.85;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(px, py, 4, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    const cap = fingerOverlay.cap;
    if (cap && cap.enabled && Array.isArray(cap.roi_box) && cap.roi_box.length === 4) {
      ctx.save();
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = cap.source === 'cap' ? '#22c55e' : '#94a3b8';
      ctx.lineWidth = 1.2;
      ctx.strokeRect(
        cap.roi_box[0] * w,
        cap.roi_box[1] * h,
        (cap.roi_box[2] - cap.roi_box[0]) * w,
        (cap.roi_box[3] - cap.roi_box[1]) * h
      );
      ctx.restore();
    }

    const ring = fingerOverlay.ring_style || {};
    if (Array.isArray(tip) && tip.length === 2) {
      const tx = tip[0] * w;
      const ty = tip[1] * h;
      const radius = Number(fingerOverlay.tip_radius || 10);
      ctx.save();
      if (ring.halo) {
        ctx.strokeStyle = ring.color || fingerOverlay.active_color || '#38bdf8';
        ctx.globalAlpha = 0.35;
        ctx.lineWidth = 7;
        ctx.beginPath();
        ctx.arc(tx, ty, radius + 5, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.globalAlpha = 1.0;
      ctx.strokeStyle = ring.color || '#38bdf8';
      ctx.lineWidth = Number(ring.line_width || 2.5);
      if (Array.isArray(ring.dash) && typeof ctx.setLineDash === 'function') {
        ctx.setLineDash(ring.dash);
      }
      ctx.beginPath();
      ctx.arc(tx, ty, radius, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = ring.color || '#38bdf8';
      ctx.beginPath();
      ctx.arc(tx, ty, Math.max(3, Math.round(radius * 0.4)), 0, Math.PI * 2);
      ctx.fill();
      if (cap && cap.enabled && typeof ctx.fillText === 'function') {
        const confPct = Math.round(Number(cap.conf || 0) * 100);
        const label = cap.source === 'cap'
          ? `CAP ${confPct}%`
          : (cap.source === 'cap_uncalibrated' ? 'CAP UNCAL' : 'CAP FALLBACK');
        ctx.font = 'bold 10px system-ui, sans-serif';
        const padX = Math.max(4, Math.min(w - 68, tx + radius + 6));
        const padY = Math.max(14, Math.min(h - 6, ty - 4));
        ctx.fillStyle = cap.source === 'cap' ? '#15803d' : '#b45309';
        ctx.fillRect(padX - 3, padY - 10, Math.min(82, label.length * 6.5 + 8), 14);
        ctx.fillStyle = '#ffffff';
        ctx.fillText(label, padX, padY);
      }
      ctx.restore();
    } else if (ring.show_x && typeof ctx.moveTo === 'function') {
      const cx = w - 24;
      const cy = 24;
      ctx.save();
      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(cx - 7, cy - 7);
      ctx.lineTo(cx + 7, cy + 7);
      ctx.moveTo(cx + 7, cy - 7);
      ctx.lineTo(cx - 7, cy + 7);
      ctx.stroke();
      ctx.restore();
    }
    if (dpr !== 1 && typeof ctx.setTransform === 'function') {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
    }
  }

  function renderFilmstripCards(containerEl, items, handlers = {}) {
    if (!containerEl) return;
    if (typeof containerEl.replaceChildren === 'function') {
      containerEl.replaceChildren();
    } else {
      containerEl.innerHTML = '';
    }
    const list = Array.isArray(items) ? items : [];
    for (const item of list) {
      const card = document.createElement('div');
      card.className = 'studio-film-card';
      card.style.cssText = 'min-width:132px;border:1px solid #cbd5e1;border-radius:8px;padding:6px;background:#fff;display:flex;flex-direction:column;gap:4px;font-size:11px;';
      if (item.discarded) card.style.opacity = '0.5';

      const header = document.createElement('div');
      header.style.cssText = 'display:flex;justify-content:space-between;align-items:center;font-weight:600;';
      header.textContent = `#${item.seq_num || '?'} ${item.target_text || ''}`;
      card.appendChild(header);

      const svgNS = 'http://www.w3.org/2000/svg';
      const svg = document.createElementNS(svgNS, 'svg');
      svg.setAttribute('viewBox', '0 0 100 70');
      svg.setAttribute('width', '120');
      svg.setAttribute('height', '70');
      svg.style.cssText = 'background:#f8fafc;border:1px solid #e2e8f0;border-radius:4px;display:block;';
      for (const stroke of (item.strokes || [])) {
        if (!Array.isArray(stroke) || stroke.length < 2) continue;
        const poly = document.createElementNS(svgNS, 'polyline');
        poly.setAttribute('fill', 'none');
        poly.setAttribute('stroke', item.discarded ? '#94a3b8' : '#0284c7');
        poly.setAttribute('stroke-width', '2');
        poly.setAttribute('points', stroke.map((p) => `${(p[0] * 92 + 4).toFixed(1)},${(p[1] * 62 + 4).toFixed(1)}`).join(' '));
        svg.appendChild(poly);
      }
      card.appendChild(svg);

      const flags = [];
      if (item.fps_flag) flags.push('LOW_FPS');
      if (item.visibility_flag) flags.push('LOW_VIS');
      if (item.discarded) flags.push('DISCARDED');
      const meta = document.createElement('div');
      meta.style.cssText = 'font-size:10px;color:#475569;';
      const visStr = item.visible_hand_pct != null ? `${Math.round(item.visible_hand_pct)}%` : '—';
      const fpsStr = item.measured_fps != null ? `${item.measured_fps}` : '—';
      meta.textContent = `${visStr} vis · ${fpsStr} fps${flags.length ? ` · ${flags.join(',')}` : ''}`;
      card.appendChild(meta);

      const cond = item.condition_tags || {};
      if (cond.speed_tag || cond.size_tag || item.guide_mode) {
        const tagLine = document.createElement('div');
        tagLine.style.cssText = 'font-size:10px;color:#64748b;';
        tagLine.textContent = [cond.speed_tag, cond.size_tag, item.guide_mode ? `guide:${item.guide_mode}` : ''].filter(Boolean).join(' · ');
        card.appendChild(tagLine);
      }

      const actions = document.createElement('div');
      actions.style.cssText = 'display:flex;gap:4px;';
      for (const [label, cbName] of [['Replay', 'onReplay'], ['Redo', 'onRedo'], ['Discard', 'onDiscard']]) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.textContent = label;
        btn.style.cssText = 'font-size:10px;padding:2px 5px;flex:1;';
        btn.onclick = () => { if (typeof handlers[cbName] === 'function') handlers[cbName](item); };
        actions.appendChild(btn);
      }
      card.appendChild(actions);
      containerEl.appendChild(card);
    }
  }

  function computePinchMeterState(ratio, pinchOn, pinchOff) {
    const val = typeof ratio === 'number' && Number.isFinite(ratio) ? ratio : null;
    const maxScale = Math.max(0.8, Number(pinchOff || 0.38) * 1.8);
    const pct = val === null ? 0 : Math.max(0, Math.min(100, Math.round((val / maxScale) * 100)));
    const active = val !== null && val < Number(pinchOn || 0.28);
    return {
      ratioText: val === null ? '—' : val.toFixed(2),
      pct,
      active,
    };
  }

  const exportsObj = {
    FINGER_LIST,
    drawFingerOverlayCanvas,
    renderFilmstripCards,
    computePinchMeterState,
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exportsObj;
  }
  if (typeof window !== 'undefined') {
    window.AirwriteStudioUI = exportsObj;
  }
})(typeof window !== 'undefined' ? window : globalThis);
