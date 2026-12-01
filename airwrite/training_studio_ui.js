/* airwrite/training_studio_ui.js - Modular 'Train My Model' Studio Helpers & Canvas Renderer */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.AirwriteTrainingUI = factory();
  }
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  function formatPredictionSummary(pred) {
    const p = pred || {};
    if (p.status !== 'OK' || !Array.isArray(p.predictions) || !p.predictions.length) {
      return {
        status: p.status || 'IDLE',
        hasPrediction: false,
        topText: p.reason || 'Write an attempt cleanly to inspect live dual-stream prediction.',
        branchText: 'Finger Match: — | Board Shape: —',
        pills: [],
      };
    }
    const pills = p.predictions.slice(0, 3).map((item) => ({
      label: String(item.label || '?'),
      pct: Math.round(Number(item.confidence || 0) * 100),
      fingerPct: Math.round(Number(item.finger_match_pct || 0)),
      boardPct: Math.round(Number(item.board_shape_pct || 0)),
    }));
    const top = pills[0];
    return {
      status: 'OK',
      hasPrediction: true,
      topText: `Top-1 "${top.label}" (${top.pct}%) · v${p.model_version || '?'}`,
      branchText: `Finger Match: ${top.fingerPct}% | Board Shape: ${top.boardPct}%`,
      pills,
    };
  }

  function formatBeforeAfterMetrics(trainingState) {
    const st = trainingState || {};
    const job = st.training_job || {};
    const res = (job.result && job.result.status) ? job.result : null;
    const model = st.active_model || null;
    const m = (res && res.status === 'OK') ? res : (model?.metrics || null);

    if (job.status === 'TRAINING') {
      return {
        statusText: 'Training dual-stream model on background thread…',
        accuracyLine: 'Evaluating before/after validation split…',
        confusionLine: '',
        isTraining: true,
        canRollback: (st.registry?.history?.filter((h) => h.promoted).length || 0) > 1,
      };
    }
    if (res && res.status === 'NOT_ENOUGH_DATA') {
      return {
        statusText: 'NOT_ENOUGH_DATA',
        accuracyLine: res.reason || 'Record at least 2 characters (>= 2 attempts each).',
        confusionLine: '',
        isTraining: false,
        canRollback: false,
      };
    }
    if (!m || m.after_top1 === undefined || m.after_top1 === null) {
      return {
        statusText: 'No trained model yet',
        accuracyLine: 'Click "Train / Improve Model" once you have 2+ characters recorded.',
        confusionLine: '',
        isTraining: false,
        canRollback: false,
      };
    }

    const beforeStr = m.before_top1 != null ? `${Math.round(m.before_top1 * 100)}%` : 'None';
    const after1 = `${Math.round(m.after_top1 * 100)}%`;
    const after3 = m.after_top3 != null ? `${Math.round(m.after_top3 * 100)}%` : '—';
    const pairs = Array.isArray(m.confusion_pairs) ? m.confusion_pairs : [];
    const confStr = pairs.length
      ? 'Top confusions: ' + pairs.slice(0, 3).map((x) => `${x.pair[0]}↔${x.pair[1]} (${x.errors})`).join(', ')
      : 'No validation confusions on held-out split.';
    const histPromoted = st.registry?.history?.filter((h) => h.promoted) || [];
    return {
      statusText: `Model v${model?.version || m.version || 1} · ${m.evaluation_mode || 'CROSS_SESSION'} (${m.promotion_status || 'PROMOTED'})`,
      accuracyLine: `Top-1: Before ${beforeStr} → After ${after1} · Top-3: ${after3} (n=${m.val_count || 0})`,
      confusionLine: confStr,
      isTraining: false,
      canRollback: histPromoted.length > 1,
    };
  }

  function drawCleanPreviewCanvas(canvas, cleanData, opts = {}) {
    if (!canvas || typeof canvas.getContext !== 'function') return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const w = canvas.width || 480;
    const h = canvas.height || 320;
    ctx.clearRect(0, 0, w, h);

    const data = cleanData || {};
    const primary = opts.showRaw ? (data.raw_strokes || []) : (data.cleaned_strokes || data.raw_strokes || []);
    const removed = opts.showRaw ? [] : (data.removed_segments || []);

    const allPts = [];
    for (const s of [...primary, ...removed.map((r) => r.points || [])]) {
      for (const p of (s || [])) {
        if (Array.isArray(p) && p.length >= 2) allPts.push(p);
      }
    }
    let scaleX = (x) => (x <= 1.2 && x >= -0.2 ? x * w : (x / 960.0) * w);
    let scaleY = (y) => (y <= 1.2 && y >= -0.2 ? y * h : (y / 640.0) * h);
    if (allPts.length) {
      const maxX = Math.max(...allPts.map((p) => Math.abs(p[0])));
      const maxY = Math.max(...allPts.map((p) => Math.abs(p[1])));
      if (maxX <= 1.5 && maxY <= 1.5) {
        scaleX = (x) => x * (w - 24) + 12;
        scaleY = (y) => y * (h - 24) + 12;
      }
    }

    // Draw auto-removed segments in faint dashed red first
    for (const seg of removed) {
      const pts = seg.points || [];
      if (!pts.length) continue;
      ctx.save();
      ctx.strokeStyle = 'rgba(220, 38, 38, 0.55)';
      ctx.fillStyle = 'rgba(220, 38, 38, 0.55)';
      ctx.lineWidth = 2;
      if (typeof ctx.setLineDash === 'function') ctx.setLineDash([4, 4]);
      if (pts.length === 1) {
        ctx.beginPath();
        ctx.arc(scaleX(pts[0][0]), scaleY(pts[0][1]), 4, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.beginPath();
        ctx.moveTo(scaleX(pts[0][0]), scaleY(pts[0][1]));
        for (let i = 1; i < pts.length; i += 1) ctx.lineTo(scaleX(pts[i][0]), scaleY(pts[i][1]));
        ctx.stroke();
      }
      ctx.restore();
    }

    // Draw kept / cleaned ink in crisp dark green
    for (const st of primary) {
      if (!st || !st.length) continue;
      ctx.save();
      ctx.strokeStyle = opts.showRaw ? '#0369a1' : '#1f4c3e';
      ctx.fillStyle = opts.showRaw ? '#0369a1' : '#1f4c3e';
      ctx.lineWidth = 3;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      if (st.length === 1) {
        ctx.beginPath();
        ctx.arc(scaleX(st[0][0]), scaleY(st[0][1]), 3, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.beginPath();
        ctx.moveTo(scaleX(st[0][0]), scaleY(st[0][1]));
        for (let i = 1; i < st.length; i += 1) ctx.lineTo(scaleX(st[i][0]), scaleY(st[i][1]));
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  function renderCoachQuestionCards(containerEl, questions, onSelectChoice) {
    if (!containerEl) return;
    const list = Array.isArray(questions) ? questions : [];
    if (!list.length) {
      const p = document.createElement('p');
      p.className = 'supporting';
      p.textContent = 'No coach suggestions right now. Record samples or run Train / Improve Model to evaluate weak targets.';
      containerEl.replaceChildren(p);
      return;
    }
    const frag = document.createDocumentFragment();
    for (const q of list) {
      const card = document.createElement('div');
      card.style.cssText = 'border:1px solid var(--line);border-radius:8px;padding:10px;background:white;margin-bottom:8px;';
      const title = document.createElement('strong');
      title.style.cssText = 'font-size:12px;display:block;margin-bottom:3px;';
      title.textContent = q.title || 'Coach Question';
      const prompt = document.createElement('p');
      prompt.style.cssText = 'font-size:11px;color:var(--muted);margin:0 0 8px 0;';
      prompt.textContent = q.question || '';
      const row = document.createElement('div');
      row.style.cssText = 'display:flex;flex-wrap:wrap;gap:5px;';
      for (const opt of (q.options || [])) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.style.cssText = 'font-size:11px;padding:4px 8px;';
        btn.textContent = opt.label || opt.id;
        btn.onclick = () => { if (typeof onSelectChoice === 'function') onSelectChoice(q, opt); };
        row.appendChild(btn);
      }
      card.append(title, prompt, row);
      frag.appendChild(card);
    }
    containerEl.replaceChildren(frag);
  }

  function isTrainBlockingBoardHotkey(key, ctx = {}) {
    if (!(ctx.inCollectStage || ctx.inTrainStage) || ctx.isEditable || ctx.hasModifiers) return false;
    const lower = String(key || '').toLowerCase();
    return lower === 'enter' || lower === 'r' || lower === 'd' || lower === 'n' || lower === 's' || lower === 'f' || lower === 't';
  }

  return {
    formatPredictionSummary,
    formatBeforeAfterMetrics,
    drawCleanPreviewCanvas,
    renderCoachQuestionCards,
    isTrainBlockingBoardHotkey,
  };
}));
