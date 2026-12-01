const test = require('node:test');
const assert = require('node:assert/strict');
const {
  formatPredictionSummary,
  formatBeforeAfterMetrics,
  drawCleanPreviewCanvas,
  renderCoachQuestionCards,
  isTrainBlockingBoardHotkey,
} = require('../airwrite/training_studio_ui.js');

test('formatPredictionSummary formats idle and dual-stream live breakdown cleanly', () => {
  const idle = formatPredictionSummary(null);
  assert.equal(idle.hasPrediction, false);
  assert.match(idle.branchText, /Finger Match/);

  const ok = formatPredictionSummary({
    status: 'OK',
    model_version: 2,
    predictions: [
      { label: 'a', confidence: 0.87, finger_match_pct: 92, board_shape_pct: 81 },
      { label: 'd', confidence: 0.10, finger_match_pct: 40, board_shape_pct: 55 },
    ],
  });
  assert.equal(ok.hasPrediction, true);
  assert.equal(ok.pills.length, 2);
  assert.match(ok.topText, /"a" \(87%\)/);
  assert.match(ok.branchText, /Finger Match: 92% \| Board Shape: 81%/);
});

test('formatBeforeAfterMetrics reports NOT_ENOUGH_DATA, TRAINING, and before/after PROMOTED state', () => {
  const ned = formatBeforeAfterMetrics({ training_job: { result: { status: 'NOT_ENOUGH_DATA', reason: 'Need 2 classes' } } });
  assert.equal(ned.statusText, 'NOT_ENOUGH_DATA');

  const training = formatBeforeAfterMetrics({ training_job: { status: 'TRAINING' } });
  assert.equal(training.isTraining, true);

  const done = formatBeforeAfterMetrics({
    active_model: { version: 2, metrics: { before_top1: 0.5, after_top1: 0.9, after_top3: 1.0, val_count: 10, confusion_pairs: [{ pair: ['a', 'd'], errors: 1 }] } },
    registry: { history: [{ version: 1, promoted: true }, { version: 2, promoted: true }] },
  });
  assert.match(done.accuracyLine, /Before 50% → After 90%/);
  assert.match(done.confusionLine, /a↔d \(1\)/);
  assert.equal(done.canRollback, true);
});

test('isTrainBlockingBoardHotkey prevents board s/f/t/Enter hotkeys from leaking in train stage', () => {
  const inTrain = { inTrainStage: true, isEditable: false, hasModifiers: false };
  for (const k of ['Enter', 'r', 'd', 'n', 's', 'f', 't']) {
    assert.equal(isTrainBlockingBoardHotkey(k, inTrain), true);
  }
  assert.equal(isTrainBlockingBoardHotkey('s', { inTrainStage: false, isEditable: false, hasModifiers: false }), false);
  assert.equal(isTrainBlockingBoardHotkey('s', { inTrainStage: true, isEditable: true, hasModifiers: false }), false);
  assert.equal(isTrainBlockingBoardHotkey('s', { inTrainStage: true, isEditable: false, hasModifiers: true }), false);
});

test('drawCleanPreviewCanvas and renderCoachQuestionCards work cleanly with lightweight mocks', () => {
  const ops = [];
  const ctx = {
    clearRect: () => ops.push('clear'),
    save: () => ops.push('save'),
    restore: () => ops.push('restore'),
    setLineDash: () => ops.push('dash'),
    beginPath: () => ops.push('begin'),
    moveTo: () => ops.push('move'),
    lineTo: () => ops.push('line'),
    arc: () => ops.push('arc'),
    stroke: () => ops.push('stroke'),
    fill: () => ops.push('fill'),
  };
  drawCleanPreviewCanvas(
    { width: 480, height: 320, getContext: () => ctx },
    {
      raw_strokes: [[[10, 10], [50, 50]], [[200, 200]]],
      cleaned_strokes: [[[10, 10], [50, 50]]],
      removed_segments: [{ kind: 'stray_blip', points: [[200, 200]] }],
    },
    { showRaw: false }
  );
  assert.ok(ops.includes('dash'));
  assert.ok(ops.includes('stroke'));

  let children = [];
  const makeEl = (tag) => {
    const node = { tagName: tag, style: {}, className: '', textContent: '', children: [], append: (...c) => node.children.push(...c), appendChild: (c) => { node.children.push(c); return c; }, onclick: null };
    return node;
  };
  global.document = {
    createElement: (tag) => makeEl(tag),
    createDocumentFragment: () => {
      const f = { children: [], appendChild: (c) => f.children.push(c) };
      return f;
    },
  };
  const container = { replaceChildren: (frag) => { children = frag.children || [frag]; } };
  let clicked = null;
  renderCoachQuestionCards(container, [
    { id: 'q1', title: 'Disambiguate', question: 'Practice a vs d?', options: [{ id: 'drill', label: 'Drill' }] },
  ], (q, opt) => { clicked = [q.id, opt.id]; });
  assert.equal(children.length, 1);
  children[0].children[2].children[0].onclick();
  assert.deepEqual(clicked, ['q1', 'drill']);
  delete global.document;
});
