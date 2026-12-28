(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.AirwriteCollectStudio = factory();
  }
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const CHAR_SETS = Object.freeze({
    LOWERCASE_AZ: Object.freeze('abcdefghijklmnopqrstuvwxyz'.split('')),
    UPPERCASE_AZ: Object.freeze('ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('')),
    DIGITS_09: Object.freeze('0123456789'.split('')),
    SYMBOLS_COMMON: Object.freeze(['.', ',', '?', '!', '-', '+', '=', '*', '/', '(', ')', '@', '#', '&']),
  });

  const STUDIO_PRESETS = Object.freeze([
    Object.freeze({
      id: 'repeat_infinity',
      title: 'Repeat One Target (∞)',
      subtitle: 'Write one letter or word continuously until you click Next or Stop.',
      protocol_id: 'PILOT',
      stay_on_target: true,
      target_reps: null,
      requiresTarget: true,
    }),
    Object.freeze({
      id: 'quick_pilot',
      title: 'Quick Pilot',
      subtitle: 'Balanced guided alphabet & words benchmark session.',
      protocol_id: 'PILOT',
      stay_on_target: false,
      target_reps: null,
      requiresTarget: false,
    }),
    Object.freeze({
      id: 'full_core',
      title: 'Full Core Session',
      subtitle: 'Complete multi-block CORE capture protocol with timed rest breaks.',
      protocol_id: 'CORE',
      stay_on_target: false,
      target_reps: null,
      requiresTarget: false,
    }),
    Object.freeze({
      id: 'custom_list',
      title: 'Custom List',
      subtitle: 'Enter comma-separated letters, words, or digits in your own order.',
      protocol_id: 'PILOT',
      stay_on_target: false,
      target_reps: null,
      requiresList: true,
    }),
  ]);

  const CHARACTER_PRESETS = Object.freeze([
    Object.freeze({
      id: 'lowercase_az',
      title: 'All a–z Letters (26)',
      subtitle: 'Step through all 26 lowercase letters in sequence.',
      protocol_id: 'LOWERCASE_AZ',
      stay_on_target: false,
      target_reps: null,
    }),
    Object.freeze({
      id: 'uppercase_az',
      title: 'All A–Z Letters (26)',
      subtitle: 'Step through all 26 uppercase letters in sequence.',
      protocol_id: 'UPPERCASE_AZ',
      stay_on_target: false,
      target_reps: null,
    }),
    Object.freeze({
      id: 'digits_09',
      title: 'All Digits 0–9 (10)',
      subtitle: 'Step through digits 0 through 9 cleanly.',
      protocol_id: 'DIGITS_09',
      stay_on_target: false,
      target_reps: null,
    }),
    Object.freeze({
      id: 'symbols_common',
      title: 'Common Symbols (14)',
      subtitle: 'Step through punctuation and common symbols.',
      protocol_id: 'SYMBOLS_COMMON',
      stay_on_target: false,
      target_reps: null,
    }),
  ]);

  function parseCustomTargetList(raw) {
    if (Array.isArray(raw)) {
      return raw.map((x) => String(x || '').trim()).filter(Boolean).slice(0, 100);
    }
    const text = String(raw || '');
    return text
      .split(/[\r\n,]+/)
      .map((s) => s.trim())
      .filter(Boolean)
      .slice(0, 100);
  }

  function resolveCollectStartPayload(presetId, formState = {}) {
    const preset = STUDIO_PRESETS.find((p) => p.id === presetId)
      || CHARACTER_PRESETS.find((p) => p.id === presetId)
      || STUDIO_PRESETS[1];
    const repsRaw = formState.target_reps !== undefined && formState.target_reps !== null
      ? String(formState.target_reps).trim()
      : '';
    const repsVal = repsRaw ? Math.max(1, Math.min(100, Number(repsRaw) || 1)) : preset.target_reps;
    const singleTarget = String(formState.custom_target || '').trim();
    const listItems = parseCustomTargetList(formState.custom_list || formState.custom_target || '');
    const isCharSetPreset = ['lowercase_az', 'uppercase_az', 'digits_09', 'symbols_common'].includes(preset.id);

    const payload = {
      protocol_id: isCharSetPreset
        ? preset.protocol_id
        : String(formState.protocol_id || preset.protocol_id || 'PILOT').toUpperCase(),
      trigger: String(formState.trigger || 'HOLD_SPACE').toUpperCase(),
      guide_mode: String(formState.guide_mode || 'ghost').toLowerCase(),
      distance_tag: String(formState.distance_tag || 'normal'),
      lighting_tag: String(formState.lighting_tag || 'normal'),
      seed: Number(formState.seed) || 0,
      stay_on_target: preset.id === 'repeat_infinity'
        ? true
        : (isCharSetPreset
          ? false
          : (formState.stay_on_target !== undefined ? !!formState.stay_on_target : preset.stay_on_target)),
      variation_nudge: !!formState.variation_nudge,
      target_reps: preset.id === 'repeat_infinity' && !repsRaw ? null : repsVal,
      skip_anchor: formState.skip_anchor !== undefined ? !!formState.skip_anchor : true,
      custom_target: null,
      custom_targets: null,
    };

    if (preset.id === 'custom_list') {
      payload.custom_targets = listItems.length ? listItems : (singleTarget ? [singleTarget] : ['a']);
    } else if (preset.id === 'repeat_infinity') {
      payload.custom_target = singleTarget || 'a';
    } else if (!isCharSetPreset && singleTarget) {
      payload.custom_target = singleTarget;
    }
    return payload;
  }

  function formatCameraLifecycleBadge(camObj, fps, enabled, cameraReady) {
    const cam = camObj || {};
    const lcState = cam.lifecycle_state || (enabled ? (cameraReady ? 'LIVE' : 'STARTING') : 'OFF');
    const fpsNum = Number(fps);
    const fpsStr = Number.isFinite(fpsNum) && fpsNum > 0 ? `${fpsNum.toFixed(1)} fps` : '';
    const backendStr = cam.backend ? String(cam.backend) : '';
    const labelByState = {
      OFF: 'Camera OFF',
      STARTING: 'Camera STARTING…',
      LIVE: ['Camera LIVE', fpsStr, backendStr].filter(Boolean).join(' · '),
      STOPPING: 'Camera STOPPING…',
      ERROR: 'Camera ERROR',
    };
    return {
      state: lcState,
      text: labelByState[lcState] || `Camera ${lcState}`,
      isLive: lcState === 'LIVE',
      isBusy: lcState === 'STARTING' || lcState === 'STOPPING',
      isError: lcState === 'ERROR',
    };
  }

  function isPreviewVisible(opts = {}) {
    const stage = String(opts.stage || 'board');
    if (stage === 'calibration') return true;
    if (stage === 'board') return opts.boardPreviewVisible !== false;
    if (stage === 'collect') return !!opts.collectPreviewExpanded;
    if (stage === 'train') return !!opts.trainPreviewExpanded;
    return false;
  }

  function collectKeyboardAction(key, ctx = {}) {
    if (!ctx.inCollectStage || ctx.isEditable || ctx.hasModifiers) return null;
    if (!ctx.collectActive) return null;
    const lower = String(key || '').toLowerCase();
    if (lower === 'enter') return ctx.canConfirm ? 'collect_confirm' : null;
    if (lower === 'r') return ctx.canRedo ? 'collect_redo' : null;
    if (lower === 'd') return ctx.canDiscard ? 'collect_discard' : null;
    if (lower === 'n') return ctx.canNextTarget ? 'collect_next_target' : null;
    if (lower === 'p') return 'pause_toggle';
    return null;
  }

  function isCollectBlockingBoardHotkey(key, ctx = {}) {
    if (!ctx.inCollectStage || ctx.isEditable || ctx.hasModifiers) return false;
    const lower = String(key || '').toLowerCase();
    return lower === 'enter' || lower === 'r' || lower === 'd' || lower === 'n' || lower === 's' || lower === 'f' || lower === 't';
  }

  function normalizeSelfReportedHandedness(hand) {
    const val = String(hand || '').trim();
    if (val === 'Left' || val === 'Right' || val === 'Ambidextrous') return val;
    return '';
  }

  function summarizeCollectStats(collectState, sessions = []) {
    const col = collectState || {};
    const sessList = Array.isArray(sessions) ? sessions : [];
    const totalSavedAll = sessList.reduce((acc, s) => acc + (Number(s.num_samples) || 0), 0);
    const idleDropped = Number(col.idle_frames_dropped || 0);
    const qDepth = Number(col.writer_queue_depth || 0);
    const ver = col.schema_version || 2;
    return {
      savedInSession: Number(col.saved_samples || 0),
      confirmedInSession: Number(col.confirmed_samples || 0),
      discardedInSession: Number(col.discarded_samples || 0),
      flaggedInSession: Number(col.flagged_samples || 0),
      totalSessions: sessList.length,
      totalSamplesStored: totalSavedAll,
      idleFramesDropped: idleDropped,
      writerQueueDepth: qDepth,
      schemaVersion: ver,
      summaryLine: col.active || col.session_id
        ? `Session ${col.saved_samples || 0} saved (${col.completed_samples || 0} OK) · Schema v${ver} · ${idleDropped} idle frames skipped · Writer queue ${qDepth}`
        : `${sessList.length} saved session(s) · ${totalSavedAll} total samples on local disk`,
    };
  }

  function getCoverageTier(count) {
    const n = Number(count) || 0;
    if (n <= 0) return 'empty';
    if (n < 5) return 'low';
    return 'ready';
  }

  function formatCharacterCoverageSummary(countsByTarget = {}) {
    const counts = countsByTarget || {};
    const countCovered = (list) => list.reduce((acc, ch) => acc + ((Number(counts[ch]) || 0) > 0 ? 1 : 0), 0);
    const lc = countCovered(CHAR_SETS.LOWERCASE_AZ);
    const uc = countCovered(CHAR_SETS.UPPERCASE_AZ);
    const dg = countCovered(CHAR_SETS.DIGITS_09);
    const sy = countCovered(CHAR_SETS.SYMBOLS_COMMON);
    return {
      lowercaseCovered: lc,
      lowercaseTotal: CHAR_SETS.LOWERCASE_AZ.length,
      uppercaseCovered: uc,
      uppercaseTotal: CHAR_SETS.UPPERCASE_AZ.length,
      digitsCovered: dg,
      digitsTotal: CHAR_SETS.DIGITS_09.length,
      symbolsCovered: sy,
      symbolsTotal: CHAR_SETS.SYMBOLS_COMMON.length,
      summaryText: `a–z ${lc}/26 · A–Z ${uc}/26 · 0–9 ${dg}/10 · Symbols ${sy}/${CHAR_SETS.SYMBOLS_COMMON.length}`,
    };
  }

  function formatHistorySummary(payload = {}) {
    const p = payload || {};
    const total = Number(p.total_count) || 0;
    const sess = Number(p.session_count) || 0;
    const ok = Number(p.valid_count) || 0;
    const flagged = Number(p.flagged_count) || 0;
    return `${total} sample${total === 1 ? '' : 's'} · ${sess} session${sess === 1 ? '' : 's'} · ${ok} OK / ${flagged} Flagged`;
  }

  function isHistoryLabelEditing(activeEl) {
    if (!activeEl) return false;
    const tag = activeEl.tagName ? activeEl.tagName.toUpperCase() : '';
    const cls = String(activeEl.className || '');
    return (tag === 'INPUT' || tag === 'TEXTAREA') && cls.includes('history-label-input');
  }

  function drawMiniPreviewStrokes(canvas, strokes) {
    if (!canvas || typeof canvas.getContext !== 'function') return;
    const ctx = canvas.getContext('2d');
    const w = canvas.width || 110;
    const h = canvas.height || 80;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, w, h);
    // Subtle baseline guide
    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(6, h * 0.78);
    ctx.lineTo(w - 6, h * 0.78);
    ctx.stroke();

    const list = Array.isArray(strokes) ? strokes : [];
    let startDrawn = false;
    ctx.strokeStyle = '#1e293b';
    ctx.lineWidth = 2.2;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    for (const st of list) {
      if (!Array.isArray(st) || !st.length) continue;
      if (!startDrawn) {
        const [sx, sy] = st[0];
        ctx.fillStyle = '#059669';
        ctx.beginPath();
        ctx.arc(sx * w, sy * h, 3, 0, Math.PI * 2);
        ctx.fill();
        startDrawn = true;
      }
      ctx.beginPath();
      if (st.length === 1) {
        ctx.fillStyle = '#1e293b';
        ctx.arc(st[0][0] * w, st[0][1] * h, 1.8, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.moveTo(st[0][0] * w, st[0][1] * h);
        for (let i = 1; i < st.length; i++) ctx.lineTo(st[i][0] * w, st[i][1] * h);
        ctx.stroke();
      }
    }
  }

  function sampleKey(smp) {
    if (!smp) return '';
    return `${String(smp.session_id || '')}|${String(smp.sample_id || '')}`;
  }

  function toggleTrainTarget(queue, target) {
    const t = String(target || '').trim();
    const cur = Array.isArray(queue) ? queue.map((x) => String(x || '').trim()).filter(Boolean) : [];
    if (!t) return cur;
    if (cur.includes(t)) return cur.filter((x) => x !== t);
    return [...cur, t];
  }

  function addTrainTargets(queue, items) {
    const out = [];
    const seen = new Set();
    for (const src of [queue, items]) {
      for (const raw of Array.isArray(src) ? src : []) {
        const s = String(raw || '').trim();
        if (s && !seen.has(s)) {
          seen.add(s);
          out.push(s);
        }
      }
    }
    return out;
  }

  function selectFlaggedSampleKeys(samples) {
    const keys = [];
    for (const smp of Array.isArray(samples) ? samples : []) {
      if (!smp) continue;
      const st = String(smp.status || '').toUpperCase();
      if (st === 'DISCARDED') continue;
      const hasFlag = st === 'FLAGGED' || (Array.isArray(smp.flags) && smp.flags.some((f) => f && String(f).toUpperCase() !== 'DISCARDED'));
      if (hasFlag) keys.push(sampleKey(smp));
    }
    return keys;
  }

  function formatTargetedTrainResult(res = {}) {
    const r = res || {};
    const status = String(r.status || 'IDLE').toUpperCase();
    if (status === 'IDLE') {
      return { tone: 'info', headline: 'Pick letters above or click Train on the active letter to run a targeted model update.', detail: '', confusions: [] };
    }
    if (status === 'RUNNING') {
      const list = Array.isArray(r.targets) && r.targets.length ? r.targets.join(', ') : (r.focus_target || 'all clean letters');
      return { tone: 'info', headline: `Training in background on "${list}"…`, detail: 'Live camera and UI stay responsive.', confusions: [] };
    }
    if (status === 'NOT_ENOUGH_DATA') {
      return { tone: 'warn', headline: 'Not enough clean data yet', detail: String(r.reason || 'Record more clean samples and try again.'), confusions: [] };
    }
    if (status === 'ERROR') {
      return { tone: 'error', headline: 'Training error', detail: String(r.reason || 'Unknown training error.'), confusions: [] };
    }
    const fmtPct = (v) => (typeof v === 'number' && Number.isFinite(v) ? `${(v * 100).toFixed(1)}%` : '—');
    const mode = r.split_mode || 'SINGLE_SESSION_ESTIMATE';
    const used = Number(r.samples_used) || 0;
    const disc = Number(r.samples_discarded_excluded) || 0;
    const promo = r.promoted ? 'Promoted' : 'Kept Previous';
    const headline = `Mode: ${mode} · Samples used: ${used} (${disc} discarded skipped) · Before: ${fmtPct(r.before_acc)} → After: ${fmtPct(r.after_acc)} · ${promo}`;
    const details = [];
    const confusions = [];
    if (r.focus_metrics && r.focus_metrics.target) {
      const fm = r.focus_metrics;
      details.push(`Focus "${fm.target}": ${fmtPct(fm.acc)} (${fm.sample_count || 0} samples)`);
      for (const c of Array.isArray(fm.confused_with) ? fm.confused_with : []) {
        if (c && c.label) confusions.push({ label: String(c.label), count: Number(c.count) || 0 });
      }
    } else if (Array.isArray(r.targets_trained) && r.targets_trained.length) {
      details.push(`Targets: ${r.targets_trained.join(', ')}`);
      const ptm = r.per_target_metrics || {};
      const seenConf = new Set();
      for (const t of r.targets_trained) {
        const tm = ptm[t];
        if (!tm) continue;
        for (const c of Array.isArray(tm.confused_with) ? tm.confused_with : []) {
          if (c && c.label && !seenConf.has(c.label)) {
            seenConf.add(c.label);
            confusions.push({ label: String(c.label), count: Number(c.count) || 0 });
          }
        }
      }
    }
    return {
      tone: r.promoted ? 'ok' : 'warn',
      headline,
      detail: details.join(' · '),
      confusions: confusions.slice(0, 4),
    };
  }

  function renderLetterHistoryCards(container, payload, handlers = {}) {
    if (!container) return;
    const p = payload || {};
    const target = p.target || '';
    const samples = Array.isArray(p.samples) ? p.samples : [];
    const selected = handlers.selectedKeys instanceof Set ? handlers.selectedKeys : new Set();
    if (!samples.length) {
      const empty = document.createElement('div');
      empty.className = 'history-empty';
      empty.textContent = `No previous recordings for '${target}' yet — turn the camera ON and record to save your first sample.`;
      container.replaceChildren(empty);
      return;
    }
    const nodes = [];
    for (const smp of samples) {
      const key = sampleKey(smp);
      const stKey = String(smp.status || 'OK').toUpperCase();
      const card = document.createElement('article');
      card.className = `history-card${selected.has(key) ? ' history-card-selected' : ''}`;

      const topRow = document.createElement('div');
      topRow.className = 'history-card-top';
      const selLbl = document.createElement('label');
      selLbl.className = 'history-select-label';
      const cb = document.createElement('input');
      cb.type = 'checkbox';
      cb.className = 'history-select-cb';
      cb.checked = selected.has(key);
      cb.disabled = stKey === 'DISCARDED' && !handlers.allowSelectDiscarded;
      cb.setAttribute('aria-label', `Select sample ${smp.sample_id || ''}`);
      cb.onchange = () => handlers.onToggleSelect && handlers.onToggleSelect(smp, cb.checked);
      selLbl.appendChild(cb);
      const selTxt = document.createElement('span');
      selTxt.textContent = 'Select';
      selLbl.appendChild(selTxt);
      const badge = document.createElement('span');
      badge.className = `history-status-pill history-status-${stKey.toLowerCase()}`;
      badge.textContent = stKey;
      badge.title = Array.isArray(smp.flags) && smp.flags.length ? smp.flags.join(', ') : stKey;
      topRow.appendChild(selLbl);
      topRow.appendChild(badge);
      card.appendChild(topRow);

      const cv = document.createElement('canvas');
      cv.className = 'history-mini-canvas';
      cv.width = 110;
      cv.height = 80;
      drawMiniPreviewStrokes(cv, smp.preview_strokes);
      card.appendChild(cv);

      const meta = document.createElement('div');
      meta.className = 'history-card-meta';
      const shortSid = String(smp.session_id || '').slice(-4);
      const title = document.createElement('span');
      title.className = 'history-card-title';
      title.textContent = `Session …${shortSid} · #${smp.attempt_index || 1}`;
      meta.appendChild(title);
      card.appendChild(meta);

      const stats = document.createElement('div');
      stats.className = 'history-card-stats';
      stats.textContent = `${smp.effective_fps ?? 0} fps · ${smp.tracking_valid_pct ?? 0}% vis`;
      card.appendChild(stats);

      const actions = document.createElement('div');
      actions.className = 'history-card-actions';
      const makeBtn = (label, cls, fn) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = cls;
        b.textContent = label;
        b.onclick = fn;
        return b;
      };
      actions.appendChild(makeBtn('Replay', 'history-btn', () => handlers.onReplay && handlers.onReplay(smp)));
      actions.appendChild(makeBtn('OK', 'history-btn', () => handlers.onConfirm && handlers.onConfirm(smp)));
      const fixWrap = document.createElement('div');
      fixWrap.className = 'history-fix-wrap';
      fixWrap.hidden = true;
      const fixInput = document.createElement('input');
      fixInput.type = 'text';
      fixInput.className = 'history-label-input';
      fixInput.value = smp.effective_label || smp.target_text || '';
      fixInput.maxLength = 32;
      const fixSave = makeBtn('Save', 'history-btn primary', () => {
        const nv = String(fixInput.value || '').trim();
        if (nv && handlers.onRevise) handlers.onRevise(smp, nv);
      });
      fixWrap.appendChild(fixInput);
      fixWrap.appendChild(fixSave);

      actions.appendChild(makeBtn('Fix', 'history-btn', () => {
        fixWrap.hidden = !fixWrap.hidden;
        if (!fixWrap.hidden && typeof fixInput.focus === 'function') fixInput.focus();
      }));
      if (stKey === 'DISCARDED') {
        actions.appendChild(makeBtn('Restore', 'history-btn primary', () => handlers.onRestore && handlers.onRestore(smp)));
      } else {
        actions.appendChild(makeBtn('Discard', 'history-btn danger', () => handlers.onDiscard && handlers.onDiscard(smp)));
      }
      card.appendChild(actions);
      card.appendChild(fixWrap);
      nodes.push(card);
    }
    container.replaceChildren(...nodes);
  }

  function shouldShowRestoreTargetBtn(payload = {}) {
    return (Number(payload?.discarded_count) || 0) > 0;
  }

  function formatTrashSummary(payload = {}) {
    const p = payload || {};
    const tc = Number(p.trashed_count) || 0;
    const dc = Number(p.discarded_count) || 0;
    const total = Number(p.total_recoverable_samples) || dc;
    return `${tc} trashed archive${tc === 1 ? '' : 's'} · ${dc} discarded sample${dc === 1 ? '' : 's'} · ${total} recoverable`;
  }

  const TIER_CSS_MAP = Object.freeze({
    empty: 'tile-tier-empty',
    untrained: 'tile-tier-untrained',
    stale: 'tile-tier-stale',
    weak: 'tile-tier-weak',
    fair: 'tile-tier-fair',
    strong: 'tile-tier-strong',
    in_model_unscored: 'tile-tier-in-model',
  });

  const TIER_ICON_MAP = Object.freeze({
    empty: '○',
    untrained: '●',
    stale: '↻',
    weak: '!',
    fair: '◐',
    strong: '✓',
    in_model_unscored: '◆',
  });

  function letterTierCssClass(tier) {
    return TIER_CSS_MAP[String(tier || 'empty')] || 'tile-tier-empty';
  }

  function letterStatusIcon(tier) {
    return TIER_ICON_MAP[String(tier || 'empty')] || '○';
  }

  function formatLetterTilePct(info = {}) {
    const st = info || {};
    const tier = String(st.tier || 'empty');
    if (tier === 'in_model_unscored') return 'Model';
    if (tier === 'stale') return 'Retrain';
    if (st.accuracy_pct !== null && st.accuracy_pct !== undefined && Number.isFinite(Number(st.accuracy_pct))) {
      return `${Math.round(Number(st.accuracy_pct))}%`;
    }
    if (tier === 'untrained') {
      const rp = Number(st.readiness_pct) || 0;
      return `${rp}% raw`;
    }
    return '0%';
  }

  function formatLetterTileTooltip(info = {}) {
    const st = info || {};
    const ch = String(st.target || '');
    const tier = String(st.tier || 'empty');
    const clean = Number(st.clean_samples) || 0;
    const sess = Number(st.session_count) || 0;
    const goal = Number(st.target_goal) || 10;
    const rp = Number(st.readiness_pct) || 0;
    const conf = Array.isArray(st.confused_with) && st.confused_with.length
      ? ` · Confused with: ${st.confused_with.join(', ')}`
      : '';
    if (tier === 'strong' || tier === 'fair' || tier === 'weak') {
      const label = tier === 'strong' ? 'Strong' : (tier === 'fair' ? 'Fair' : 'Weak');
      return `"${ch}" — ${label} (${st.accuracy_pct}% acc, ${st.eval_correct || 0}/${st.eval_total || 0} eval) · ${clean} OK sample${clean === 1 ? '' : 's'} across ${sess} session${sess === 1 ? '' : 's'}${conf}`;
    }
    if (tier === 'stale') {
      const lastAcc = st.accuracy_pct !== null && st.accuracy_pct !== undefined ? `; last ${st.accuracy_pct}% acc` : '';
      return `"${ch}" — Retrain Needed (data changed since training${lastAcc}) · ${clean} OK sample${clean === 1 ? '' : 's'}${conf}`;
    }
    if (tier === 'in_model_unscored') {
      return `"${ch}" — In Model (Unscored) · ${clean} OK sample${clean === 1 ? '' : 's'}`;
    }
    if (tier === 'untrained') {
      return `"${ch}" — Collected, Not Trained Yet (${rp}% of ${goal}-sample goal) · ${clean} OK sample${clean === 1 ? '' : 's'}`;
    }
    return `"${ch}" — Empty (0% of ${goal}-sample goal) · 0 OK samples`;
  }

  function matchesFocusFilter(info = {}, filterKey = 'all') {
    const f = String(filterKey || 'all').toLowerCase();
    if (f === 'all') return true;
    const tier = String(info?.tier || 'empty');
    if (f === 'needs_focus') {
      return info?.needs_focus !== undefined
        ? Boolean(info.needs_focus)
        : ['empty', 'untrained', 'stale', 'weak', 'fair'].includes(tier);
    }
    if (f === 'not_trained') return tier === 'empty' || tier === 'untrained';
    if (f === 'weak') {
      return tier === 'weak' || (info?.accuracy_pct !== null && info?.accuracy_pct !== undefined && Number(info.accuracy_pct) < 60);
    }
    if (f === 'strong') {
      return tier === 'strong' || (info?.accuracy_pct !== null && info?.accuracy_pct !== undefined && Number(info.accuracy_pct) >= 85);
    }
    return true;
  }

  function pickWeakAndUntrainedOrder(items = [], statusLetters = {}) {
    const rank = (info) => {
      const tier = String(info?.tier || 'empty');
      if (tier === 'weak') return 0;
      if (tier === 'stale') return 1;
      if (tier === 'untrained') return 2;
      if (tier === 'fair') return 3;
      if (tier === 'empty') return 4;
      return 9;
    };
    const candidates = [];
    for (const ch of Array.isArray(items) ? items : []) {
      const info = statusLetters?.[ch] || { target: ch, tier: 'empty', clean_samples: 0, accuracy_pct: null };
      const r = rank(info);
      if (r < 9) candidates.push({ ch, info, r });
    }
    candidates.sort((a, b) => {
      if (a.r !== b.r) return a.r - b.r;
      const accA = a.info.accuracy_pct ?? 999;
      const accB = b.info.accuracy_pct ?? 999;
      if (accA !== accB) return accA - accB;
      return (Number(a.info.clean_samples) || 0) - (Number(b.info.clean_samples) || 0);
    });
    return candidates.map((x) => x.ch);
  }

  function pickPendingTrainQueue(items = [], statusLetters = {}) {
    const out = [];
    for (const ch of Array.isArray(items) ? items : []) {
      const info = statusLetters?.[ch];
      if (!info) continue;
      if ((Number(info.clean_samples) || 0) <= 0) continue;
      const tier = String(info.tier || '');
      const lowAcc = info.accuracy_pct !== null && info.accuracy_pct !== undefined && Number(info.accuracy_pct) < 85;
      if (tier === 'untrained' || tier === 'stale' || tier === 'weak' || tier === 'fair' || lowAcc) {
        out.push(ch);
      }
    }
    return out;
  }

  function formatGroupProgressSummary(groupLabel, summary = {}) {
    const s = summary || {};
    const tot = Number(s.total_letters) || 0;
    const tr = Number(s.trained_count) || 0;
    const pct = Number(s.trained_pct) || 0;
    const avg = s.avg_accuracy_pct !== null && s.avg_accuracy_pct !== undefined ? `${s.avg_accuracy_pct}%` : '—';
    return `${groupLabel} Trained: ${tr} / ${tot} (${pct}%) · Avg Acc: ${avg} · Strong: ${s.strong_count || 0} · Weak: ${s.weak_count || 0} · Untrained: ${(s.untrained_count || 0) + (s.empty_count || 0)}`;
  }

  const ALLOGRAPH_GUIDES = Object.freeze({
    a: Object.freeze({ display: 'ɑ', accepted: 'ɑ | a', hint: 'Loop CCW, then straight down on the right edge.', svgPath: 'M66,34 C30,22 22,74 58,72 C68,70 68,42 66,32 L72,78' }),
    g: Object.freeze({ display: 'ɡ', accepted: 'ɡ | g', hint: 'Closed loop on line, drop below, curl tail left.', svgPath: 'M66,30 C32,20 26,64 60,60 C70,58 70,38 68,28 L68,78 C66,92 42,92 32,82' }),
    d: Object.freeze({ display: 'd', accepted: 'd', hint: 'Loop on baseline with tall right stem rising above x-height.', svgPath: 'M64,46 C30,36 24,80 58,78 C68,76 68,54 68,14 L68,80' }),
    b: Object.freeze({ display: 'b', accepted: 'b', hint: 'Tall left stem down first, then loop rightward.', svgPath: 'M30,14 L30,80 C50,42 78,52 68,74 C60,84 40,84 30,72' }),
    q: Object.freeze({ display: 'q', accepted: 'q', hint: 'Loop on line, drop straight down, optional kick right.', svgPath: 'M64,34 C30,24 24,66 58,62 C68,60 68,40 66,30 L68,88 L80,82' }),
    p: Object.freeze({ display: 'p', accepted: 'p', hint: 'Drop stem below baseline, loop rightward on x-height.', svgPath: 'M30,90 L30,26 C52,20 76,34 68,54 C60,66 40,66 30,56' }),
    o: Object.freeze({ display: 'o', accepted: 'o', hint: 'Round closed oval between baseline and x-height.', svgPath: 'M50,28 C24,28 24,78 50,78 C76,78 76,28 50,28' }),
    '0': Object.freeze({ display: '0', accepted: '0 | Ø', hint: 'Tall oval; optional slash prevents confusion with O.', svgPath: 'M50,16 C28,16 28,84 50,84 C72,84 72,16 50,16 M30,76 L70,24' }),
    '7': Object.freeze({ display: '7', accepted: '7 | 7̶', hint: 'Flat top bar, sharp diagonal down; optional crossbar.', svgPath: 'M24,20 L76,20 L38,84 M36,52 L68,52' }),
    z: Object.freeze({ display: 'z', accepted: 'z | z̶', hint: 'Sharp top/bottom zig-zag; optional crossbar.', svgPath: 'M24,28 L76,28 L24,78 L76,78 M34,53 L66,53' }),
    I: Object.freeze({ display: 'I', accepted: 'I | |', hint: 'Vertical bar with optional top & bottom serifs.', svgPath: 'M50,16 L50,84 M30,16 L70,16 M30,84 L70,84' }),
    l: Object.freeze({ display: 'l', accepted: 'l', hint: 'Simple tall single vertical stroke down.', svgPath: 'M50,14 L50,86' }),
    '1': Object.freeze({ display: '1', accepted: '1', hint: 'Short upward-right entry tick, then straight down.', svgPath: 'M36,28 L52,16 L52,84' }),
    t: Object.freeze({ display: 't', accepted: 't', hint: 'Tall down stroke, then horizontal crossbar.', svgPath: 'M50,14 L50,84 M28,36 L72,36' }),
    u: Object.freeze({ display: 'u', accepted: 'u', hint: 'Rounded smooth valley opening upward.', svgPath: 'M26,28 L26,62 C26,84 74,84 74,62 L74,28' }),
    v: Object.freeze({ display: 'v', accepted: 'v', hint: 'Sharp bottom vertex pointing down.', svgPath: 'M22,26 L50,82 L78,26' }),
    c: Object.freeze({ display: 'c', accepted: 'c', hint: 'Open curved arc facing right.', svgPath: 'M72,32 C32,16 20,82 72,72' }),
    e: Object.freeze({ display: 'e', accepted: 'e', hint: 'Short right bar, then loop back left.', svgPath: 'M24,52 L78,48 C74,18 22,24 24,58 C26,82 62,84 76,72' }),
  });

  function getAllographGuide(target) {
    const ch = String(target || '').trim();
    if (ALLOGRAPH_GUIDES[ch]) return ALLOGRAPH_GUIDES[ch];
    return { display: ch, accepted: ch, hint: 'Write naturally in your own handwriting.', svgPath: '' };
  }

  function buildFightTwinSequence(a, b, pairs = 4) {
    const ta = String(a || '').trim();
    const tb = String(b || '').trim();
    if (!ta || !tb || ta === tb) return [];
    const n = Math.max(2, Math.min(8, Number(pairs) || 4));
    const seq = [];
    for (let i = 0; i < n * 2; i++) seq.push(i % 2 === 0 ? ta : tb);
    return seq;
  }

  function formatTwinSwapChips(items = []) {
    if (!Array.isArray(items)) return [];
    return items
      .filter((x) => x && String(x.text || x.label || '').trim())
      .slice(0, 4)
      .map((x) => ({
        text: String(x.text || x.label).trim(),
        pct: Math.round(Number(x.confidence ?? x.prob ?? 0) * 100),
        bucket: x.bucket || null,
      }));
  }

  return {
    CHAR_SETS,
    CHARACTER_PRESETS,
    STUDIO_PRESETS,
    ALLOGRAPH_GUIDES,
    parseCustomTargetList,
    resolveCollectStartPayload,
    formatCameraLifecycleBadge,
    isPreviewVisible,
    collectKeyboardAction,
    isCollectBlockingBoardHotkey,
    normalizeSelfReportedHandedness,
    summarizeCollectStats,
    getCoverageTier,
    formatCharacterCoverageSummary,
    formatHistorySummary,
    isHistoryLabelEditing,
    sampleKey,
    toggleTrainTarget,
    addTrainTargets,
    selectFlaggedSampleKeys,
    formatTargetedTrainResult,
    shouldShowRestoreTargetBtn,
    formatTrashSummary,
    letterTierCssClass,
    letterStatusIcon,
    formatLetterTilePct,
    formatLetterTileTooltip,
    matchesFocusFilter,
    pickWeakAndUntrainedOrder,
    pickPendingTrainQueue,
    formatGroupProgressSummary,
    getAllographGuide,
    buildFightTwinSequence,
    formatTwinSwapChips,
    drawMiniPreviewStrokes,
    renderLetterHistoryCards,
  };
}));
