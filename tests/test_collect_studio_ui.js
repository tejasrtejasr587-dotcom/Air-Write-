const test = require('node:test');
const assert = require('node:assert/strict');
const {
  STUDIO_PRESETS,
  parseCustomTargetList,
  resolveCollectStartPayload,
  formatCameraLifecycleBadge,
  isPreviewVisible,
  collectKeyboardAction,
  summarizeCollectStats,
} = require('../airwrite/collect_studio_ui.js');

test('STUDIO_PRESETS includes all four presets with Repeat One Target (infinity)', () => {
  const ids = STUDIO_PRESETS.map((p) => p.id);
  assert.deepEqual(ids, ['repeat_infinity', 'quick_pilot', 'full_core', 'custom_list']);

  const rep = resolveCollectStartPayload('repeat_infinity', {
    custom_target: 'a',
    trigger: 'HOLD_SPACE',
  });
  assert.equal(rep.protocol_id, 'PILOT');
  assert.equal(rep.stay_on_target, true);
  assert.equal(rep.target_reps, null);
  assert.equal(rep.custom_target, 'a');

  const custom = resolveCollectStartPayload('custom_list', {
    custom_list: 'a, hello, 7\nworld',
    trigger: 'PINCH',
  });
  assert.equal(custom.trigger, 'PINCH');
  assert.deepEqual(custom.custom_targets, ['a', 'hello', '7', 'world']);
});

test('parseCustomTargetList splits comma and newline lists cleanly', () => {
  assert.deepEqual(parseCustomTargetList(' a, b , \n c\r\nhello '), ['a', 'b', 'c', 'hello']);
  assert.deepEqual(parseCustomTargetList([]), []);
});

test('formatCameraLifecycleBadge shows explicit lifecycle state, FPS, and backend', () => {
  assert.equal(formatCameraLifecycleBadge({ lifecycle_state: 'OFF' }, 0, false, false).text, 'Camera OFF');
  assert.equal(formatCameraLifecycleBadge({ lifecycle_state: 'STARTING' }, 0, true, false).isBusy, true);
  const live = formatCameraLifecycleBadge({ lifecycle_state: 'LIVE', backend: 'CAP_MSMF' }, 29.5, true, true);
  assert.equal(live.isLive, true);
  assert.match(live.text, /29\.5 fps/);
  assert.match(live.text, /CAP_MSMF/);
  assert.equal(formatCameraLifecycleBadge({ lifecycle_state: 'STOPPING' }, 0, false, false).isBusy, true);
  assert.equal(formatCameraLifecycleBadge({ lifecycle_state: 'ERROR' }, 0, false, false).isError, true);
});

test('isPreviewVisible disables preview encoding in collect mode unless expanded', () => {
  assert.equal(isPreviewVisible({ stage: 'collect', collectPreviewExpanded: false }), false);
  assert.equal(isPreviewVisible({ stage: 'collect', collectPreviewExpanded: true }), true);
  assert.equal(isPreviewVisible({ stage: 'board', boardPreviewVisible: true }), true);
  assert.equal(isPreviewVisible({ stage: 'calibration' }), true);
});

test('collectKeyboardAction routes Enter/R/D/N/P only in collect stage outside editable inputs', () => {
  const base = {
    inCollectStage: true,
    isEditable: false,
    hasModifiers: false,
    collectActive: true,
    canConfirm: true,
    canRedo: true,
    canDiscard: true,
    canNextTarget: true,
  };
  assert.equal(collectKeyboardAction('Enter', base), 'collect_confirm');
  assert.equal(collectKeyboardAction('r', base), 'collect_redo');
  assert.equal(collectKeyboardAction('d', base), 'collect_discard');
  assert.equal(collectKeyboardAction('n', base), 'collect_next_target');
  assert.equal(collectKeyboardAction('p', base), 'pause_toggle');
  assert.equal(collectKeyboardAction('r', { ...base, isEditable: true }), null);
  assert.equal(collectKeyboardAction('r', { ...base, hasModifiers: true }), null);
  assert.equal(collectKeyboardAction('r', { ...base, inCollectStage: false }), null);
});

test('summarizeCollectStats reflects schema version, idle dropped frames, and writer queue', () => {
  const st = summarizeCollectStats(
    { active: true, saved_samples: 5, completed_samples: 4, idle_frames_dropped: 120, writer_queue_depth: 1, schema_version: 2 },
    [{ num_samples: 5 }]
  );
  assert.equal(st.schemaVersion, 2);
  assert.equal(st.idleFramesDropped, 120);
  assert.match(st.summaryLine, /Schema v2/);
  assert.match(st.summaryLine, /120 idle frames skipped/);
});
