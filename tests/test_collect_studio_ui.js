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
  renderLetterHistoryCards,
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

test('renderLetterHistoryCards renders empty state, vector cards, callbacks, and guards hotkeys during label edit', () => {
  const origDoc = global.document;
  global.document = {
    createElement: (tag) => {
      const el = {
        tag,
        tagName: tag.toUpperCase(),
        className: '',
        textContent: '',
        title: '',
        hidden: false,
        width: 110,
        height: 80,
        children: [],
        appendChild(c) { this.children.push(c); return c; },
        setAttribute() {},
        getContext() {
          return {
            clearRect() {}, fillRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
            stroke() {}, arc() {}, fill() {}, fillStyle: '', strokeStyle: '',
            lineWidth: 1, lineCap: '', lineJoin: '',
          };
        },
        focus() {},
      };
      return el;
    },
  };
  try {
    let nodes = [];
    const container = { replaceChildren: (...n) => { nodes = n; } };

    // Empty state
    renderLetterHistoryCards(container, { target: 'Z', samples: [] });
    assert.equal(nodes.length, 1);
    assert.match(nodes[0].textContent, /No previous recordings for 'Z' yet/);

    // Populated card + summary + callbacks
    assert.equal(
      formatHistorySummary({ total_count: 3, session_count: 2, valid_count: 2, flagged_count: 1 }),
      '3 samples · 2 sessions · 2 OK / 1 Flagged'
    );
    let replayed = null;
    let revised = null;
    renderLetterHistoryCards(
      container,
      {
        target: 'a',
        samples: [{
          sample_id: 's1',
          session_id: 'sess_a1b2',
          target_text: 'a',
          effective_label: 'a',
          status: 'OK',
          flags: [],
          effective_fps: 24,
          tracking_valid_pct: 98,
          attempt_index: 4,
          preview_strokes: [[[0.2, 0.2], [0.5, 0.7], [0.8, 0.2]]],
        }],
      },
      {
        onReplay: (s) => { replayed = s.sample_id; },
        onRevise: (s, lbl) => { revised = [s.sample_id, lbl]; },
      }
    );
    assert.equal(nodes.length, 1);
    const card = nodes[0];
    const actions = card.children[4];
    actions.children[0].onclick();
    assert.equal(replayed, 's1');
    // Toggle Fix input and click Save
    actions.children[2].onclick();
    const fixWrap = card.children[5];
    assert.equal(fixWrap.hidden, false);
    fixWrap.children[0].value = 'o';
    fixWrap.children[1].onclick();
    assert.deepEqual(revised, ['s1', 'o']);

    // Discarded card shows Restore button
    let restored = null;
    renderLetterHistoryCards(
      container,
      {
        target: 'a',
        samples: [{
          sample_id: 's_disc',
          session_id: 'sess_1',
          target_text: 'a',
          effective_label: 'a',
          status: 'DISCARDED',
          flags: ['DISCARDED'],
          effective_fps: 10,
          tracking_valid_pct: 55,
          attempt_index: 2,
          preview_strokes: [],
        }],
      },
      { onRestore: (s) => { restored = s.sample_id; } }
    );
    const dActions = nodes[0].children[4];
    assert.equal(dActions.children[3].textContent, 'Restore');
    dActions.children[3].onclick();
    assert.equal(restored, 's_disc');

    // Hotkey editing guard
    assert.equal(isHistoryLabelEditing({ tagName: 'INPUT', className: 'history-label-input' }), true);
    assert.equal(isHistoryLabelEditing({ tagName: 'BUTTON', className: 'history-btn' }), false);
  } finally {
    global.document = origDoc;
  }
});

test('targeted train queue helpers and bulk-discard flagged selector behave cleanly', () => {
  assert.deepEqual(toggleTrainTarget([], 'a'), ['a']);
  assert.deepEqual(toggleTrainTarget(['a', 'b'], 'a'), ['b']);
  assert.deepEqual(addTrainTargets(['a'], ['a', 'b', 'c']), ['a', 'b', 'c']);
  assert.deepEqual(
    selectFlaggedSampleKeys([
      { session_id: 's1', sample_id: 'ok1', status: 'OK', flags: [] },
      { session_id: 's1', sample_id: 'fl1', status: 'FLAGGED', flags: ['LOW_FPS'] },
      { session_id: 's2', sample_id: 'dc1', status: 'DISCARDED', flags: ['LOW_FPS', 'DISCARDED'] },
    ]),
    ['s1|fl1']
  );
  assert.equal(sampleKey({ session_id: 's1', sample_id: 'x' }), 's1|x');
  const fmt = formatTargetedTrainResult({
    status: 'DONE',
    split_mode: 'MULTI_SESSION',
    samples_used: 8,
    samples_discarded_excluded: 3,
    before_acc: 0.5,
    after_acc: 0.875,
    promoted: true,
    focus_metrics: { target: 'a', acc: 0.9, sample_count: 5, confused_with: [{ label: 'o', count: 1 }] },
  });
  assert.equal(fmt.tone, 'ok');
  assert.match(fmt.headline, /MULTI_SESSION/);
  assert.match(fmt.headline, /3 discarded skipped/);
  assert.match(fmt.headline, /50\.0% → 87\.5%|Before: 50\.0% → After: 87\.5%/);
  assert.deepEqual(fmt.confusions, [{ label: 'o', count: 1 }]);
});

test('trash summary formatting and restore-target visibility helpers behave cleanly', () => {
  assert.equal(shouldShowRestoreTargetBtn({ discarded_count: 0 }), false);
  assert.equal(shouldShowRestoreTargetBtn({ discarded_count: 3 }), true);
  assert.equal(
    formatTrashSummary({ trashed_count: 1, discarded_count: 2, total_recoverable_samples: 14 }),
    '1 trashed archive · 2 discarded samples · 14 recoverable'
  );
  assert.equal(
    formatTrashSummary({ trashed_count: 2, discarded_count: 1, total_recoverable_samples: 9 }),
    '2 trashed archives · 1 discarded sample · 9 recoverable'
  );
});

test('letter training status helpers map tiers, percentages, focus filters, and priority ordering', () => {
  assert.equal(letterTierCssClass('strong'), 'tile-tier-strong');
  assert.equal(letterTierCssClass('in_model_unscored'), 'tile-tier-in-model');
  assert.equal(letterStatusIcon('strong'), '✓');
  assert.equal(letterStatusIcon('weak'), '!');

  assert.equal(formatLetterTilePct({ tier: 'strong', accuracy_pct: 92 }), '92%');
  assert.equal(formatLetterTilePct({ tier: 'untrained', accuracy_pct: null, readiness_pct: 30 }), '30% raw');
  assert.equal(formatLetterTilePct({ tier: 'in_model_unscored', accuracy_pct: null }), 'Model');
  assert.equal(formatLetterTilePct({ tier: 'stale', accuracy_pct: 80 }), 'Retrain');
  assert.equal(formatLetterTilePct({ tier: 'empty', accuracy_pct: null, readiness_pct: 0 }), '0%');

  const tip = formatLetterTileTooltip({
    target: 'a', tier: 'strong', accuracy_pct: 92, eval_correct: 11, eval_total: 12,
    clean_samples: 9, session_count: 4, confused_with: ['o'],
  });
  assert.match(tip, /92% acc, 11\/12 eval/);
  assert.match(tip, /Confused with: o/);

  const strongInfo = { tier: 'strong', accuracy_pct: 90, needs_focus: false, clean_samples: 8 };
  const weakInfo = { tier: 'weak', accuracy_pct: 42, needs_focus: true, clean_samples: 4 };
  const untrInfo = { tier: 'untrained', accuracy_pct: null, needs_focus: true, clean_samples: 3 };
  const emptyInfo = { tier: 'empty', accuracy_pct: null, needs_focus: true, clean_samples: 0 };

  assert.equal(matchesFocusFilter(weakInfo, 'weak'), true);
  assert.equal(matchesFocusFilter(strongInfo, 'weak'), false);
  assert.equal(matchesFocusFilter(strongInfo, 'strong'), true);
  assert.equal(matchesFocusFilter(untrInfo, 'not_trained'), true);
  assert.equal(matchesFocusFilter(emptyInfo, 'needs_focus'), true);
  assert.equal(matchesFocusFilter(strongInfo, 'needs_focus'), false);

  const statusMap = { a: strongInfo, b: emptyInfo, c: untrInfo, d: weakInfo };
  assert.deepEqual(pickWeakAndUntrainedOrder(['a', 'b', 'c', 'd'], statusMap), ['d', 'c', 'b']);
  assert.deepEqual(pickPendingTrainQueue(['a', 'b', 'c', 'd'], statusMap), ['c', 'd']);

  assert.equal(
    formatGroupProgressSummary('a–z', {
      total_letters: 26, trained_count: 14, trained_pct: 54, avg_accuracy_pct: 78,
      strong_count: 8, weak_count: 3, untrained_count: 5, empty_count: 7,
    }),
    'a–z Trained: 14 / 26 (54%) · Avg Acc: 78% · Strong: 8 · Weak: 3 · Untrained: 12'
  );
});

test('allograph guides, Fight-Twin sequence, and twin-swap chip formatting work cleanly', () => {
  assert.equal(getAllographGuide('a').accepted, 'ɑ | a');
  assert.equal(getAllographGuide('g').accepted, 'ɡ | g');
  assert.equal(getAllographGuide('0').accepted, '0 | Ø');
  assert.ok(getAllographGuide('a').svgPath.length > 0);
  assert.deepEqual(buildFightTwinSequence('a', 'o', 3), ['a', 'o', 'a', 'o', 'a', 'o']);
  assert.deepEqual(
    formatTwinSwapChips([{ text: 'a', confidence: 0.55, bucket: 'loop_stem' }, { text: 'o', confidence: 0.45, bucket: 'loop_stem' }]),
    [{ text: 'a', pct: 55, bucket: 'loop_stem' }, { text: 'o', pct: 45, bucket: 'loop_stem' }]
  );
});
