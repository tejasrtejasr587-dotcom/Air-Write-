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

  return {
    CHAR_SETS,
    CHARACTER_PRESETS,
    STUDIO_PRESETS,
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
  };
}));
