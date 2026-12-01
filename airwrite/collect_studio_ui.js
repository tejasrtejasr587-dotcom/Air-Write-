(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.AirwriteCollectStudio = factory();
  }
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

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
    const preset = STUDIO_PRESETS.find((p) => p.id === presetId) || STUDIO_PRESETS[1];
    const repsRaw = formState.target_reps !== undefined && formState.target_reps !== null
      ? String(formState.target_reps).trim()
      : '';
    const repsVal = repsRaw ? Math.max(1, Math.min(100, Number(repsRaw) || 1)) : preset.target_reps;
    const singleTarget = String(formState.custom_target || '').trim();
    const listItems = parseCustomTargetList(formState.custom_list || formState.custom_target || '');

    const payload = {
      protocol_id: String(formState.protocol_id || preset.protocol_id || 'PILOT').toUpperCase(),
      trigger: String(formState.trigger || 'HOLD_SPACE').toUpperCase(),
      guide_mode: String(formState.guide_mode || 'ghost').toLowerCase(),
      distance_tag: String(formState.distance_tag || 'normal'),
      lighting_tag: String(formState.lighting_tag || 'normal'),
      seed: Number(formState.seed) || 0,
      stay_on_target: preset.id === 'repeat_infinity'
        ? true
        : (formState.stay_on_target !== undefined ? !!formState.stay_on_target : preset.stay_on_target),
      variation_nudge: !!formState.variation_nudge,
      target_reps: preset.id === 'repeat_infinity' && !repsRaw ? null : repsVal,
      custom_target: null,
      custom_targets: null,
    };

    if (preset.id === 'custom_list') {
      payload.custom_targets = listItems.length ? listItems : (singleTarget ? [singleTarget] : ['a']);
    } else if (preset.id === 'repeat_infinity') {
      payload.custom_target = singleTarget || 'a';
    } else if (singleTarget) {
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

  return {
    STUDIO_PRESETS,
    parseCustomTargetList,
    resolveCollectStartPayload,
    formatCameraLifecycleBadge,
    isPreviewVisible,
    collectKeyboardAction,
    summarizeCollectStats,
  };
}));
