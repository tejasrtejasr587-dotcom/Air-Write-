const test = require('node:test');
const assert = require('node:assert/strict');
const {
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

test('isPreviewVisible disables preview encoding in collect and train modes unless expanded', () => {
  assert.equal(isPreviewVisible({ stage: 'collect', collectPreviewExpanded: false }), false);
  assert.equal(isPreviewVisible({ stage: 'collect', collectPreviewExpanded: true }), true);
  assert.equal(isPreviewVisible({ stage: 'train', trainPreviewExpanded: false }), false);
  assert.equal(isPreviewVisible({ stage: 'train', trainPreviewExpanded: true }), true);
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

test('normalizeSelfReportedHandedness maps Auto to empty string while keeping Left/Right (H1)', () => {
  assert.equal(normalizeSelfReportedHandedness('Auto'), '');
  assert.equal(normalizeSelfReportedHandedness('Left'), 'Left');
  assert.equal(normalizeSelfReportedHandedness('Right'), 'Right');
  assert.equal(normalizeSelfReportedHandedness('Ambidextrous'), 'Ambidextrous');
  assert.equal(normalizeSelfReportedHandedness('unknown'), '');
});

test('isCollectBlockingBoardHotkey blocks Enter/s/f/t/r/d/n leaks in collect stage (M6)', () => {
  const inCollect = { inCollectStage: true, isEditable: false, hasModifiers: false };
  for (const k of ['Enter', 'r', 'd', 'n', 's', 'f', 't', 'S', 'F', 'T']) {
    assert.equal(isCollectBlockingBoardHotkey(k, inCollect), true);
  }
  assert.equal(isCollectBlockingBoardHotkey('s', { inCollectStage: false, isEditable: false, hasModifiers: false }), false);
  assert.equal(isCollectBlockingBoardHotkey('s', { inCollectStage: true, isEditable: true, hasModifiers: false }), false);
  assert.equal(isCollectBlockingBoardHotkey('s', { inCollectStage: true, isEditable: false, hasModifiers: true }), false);
});

test('CHARACTER_PRESETS and coverage helpers cover full a-z, A-Z, 0-9, and symbols sets', () => {
  assert.equal(CHAR_SETS.LOWERCASE_AZ.length, 26);
  assert.equal(CHAR_SETS.UPPERCASE_AZ.length, 26);
  assert.equal(CHAR_SETS.DIGITS_09.length, 10);
  assert.equal(CHAR_SETS.SYMBOLS_COMMON.length, 14);
  assert.deepEqual(CHARACTER_PRESETS.map((p) => p.id), ['lowercase_az', 'uppercase_az', 'digits_09', 'symbols_common']);

  const lcPayload = resolveCollectStartPayload('lowercase_az', { trigger: 'HOLD_SPACE' });
  assert.equal(lcPayload.protocol_id, 'LOWERCASE_AZ');
  assert.equal(lcPayload.stay_on_target, false);

  assert.equal(getCoverageTier(0), 'empty');
  assert.equal(getCoverageTier(1), 'low');
  assert.equal(getCoverageTier(4), 'low');
  assert.equal(getCoverageTier(5), 'ready');

  const summary = formatCharacterCoverageSummary({ a: 5, b: 2, A: 1, '7': 3, '?': 6 });
  assert.equal(summary.lowercaseCovered, 2);
  assert.equal(summary.lowercaseTotal, 26);
  assert.equal(summary.uppercaseCovered, 1);
  assert.equal(summary.digitsCovered, 1);
  assert.equal(summary.symbolsCovered, 1);
  assert.match(summary.summaryText, /a–z 2\/26/);
});

test('Canvas Studio CSS/HTML keeps PiP collapse, light/dark tokens, and zero missing DOM refs', () => {
  const fs = require('fs');
  const path = require('path');
  const root = path.resolve(__dirname, '..');
  const css = fs.readFileSync(path.join(root, 'airwrite', 'studio_theme.css'), 'utf8');
  const html = fs.readFileSync(path.join(root, 'airwrite', 'web.html'), 'utf8');

  assert.match(css, /:root\s*\{/);
  assert.match(css, /\[data-theme="dark"\]\s*\{/);
  assert.equal(/backdrop-filter\s*:/i.test(css), false);
  assert.equal(isPreviewVisible({ stage: 'board', boardPreviewVisible: false }), false);
  assert.equal(isPreviewVisible({ stage: 'board', boardPreviewVisible: true }), true);

  const ids = new Set([...html.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]));
  const scripts = [...html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/g)];
  const jsAll = scripts.map((m) => m[1]).join('\n');
  const refs = new Set([...jsAll.matchAll(/\$\('([^']+)'\)/g)].map((m) => m[1]));
  const missing = [...refs].filter((id) => !ids.has(id));
  assert.deepEqual(missing, []);

  const topbarMatch = html.match(/<header class="studio-topbar"[\s\S]*?<\/header>/);
  assert.ok(topbarMatch);
  assert.equal(/topFpsPill/.test(topbarMatch[0]), false);
  assert.ok(ids.has('trackingAnchorSelect'));
  assert.match(css, /flex-wrap:\s*nowrap/);
  assert.match(css, /#topTrackingStatusPill\s*\{[\s\S]*?min-width:\s*224px/);
  assert.match(css, /\.pip-camera-card\s*\{[\s\S]*?position:\s*fixed[\s\S]*?right:\s*16px[\s\S]*?bottom:\s*16px[\s\S]*?width:\s*252px[\s\S]*?contain:\s*layout style/);
  assert.match(css, /\.preview-overlay\s*\{[\s\S]*?position:\s*absolute[\s\S]*?inset:\s*0[\s\S]*?z-index:\s*5[\s\S]*?pointer-events:\s*none/);
  assert.match(css, /\.pip-meta\s*\{[\s\S]*?display:\s*none\s*!important/);
  assert.match(html, /class="pip-meta[^"]*"\s+hidden/);
  assert.match(html, /id="collectHealthFps"[^>]*hidden/);
  assert.match(html, /id="trainFpsPill"[^>]*hidden/);
  assert.ok(ids.has('collectQuickTriggerHint'));
  assert.match(html, /Finish &amp; Exit session to change trigger/);
  assert.match(jsAll, /function isToggleTriggerMode\(\)/);
});
