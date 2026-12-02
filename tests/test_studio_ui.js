const test = require('node:test');
const assert = require('node:assert/strict');
const { CalibrationWizardController } = require('../airwrite/wizard.js');
const {
  FINGER_LIST,
  drawFingerOverlayCanvas,
  renderFilmstripCards,
  computePinchMeterState,
} = require('../airwrite/studio_ui.js');

function makeMockEl(id = 'el') {
  return {
    id,
    innerHTML: '',
    textContent: '',
    hidden: false,
    disabled: false,
    dataset: {},
    style: {},
    childrenList: [],
    appendChild(child) {
      this.childrenList.push(child);
      return child;
    },
    replaceChildren(...nodes) {
      this.childrenList = [...nodes];
    },
    querySelector() { return null; },
    addEventListener() {},
  };
}

test('wizard controller renders Pause Calibration in RUNNING and Resume Calibration in PAUSED', async () => {
  const sent = [];
  const mount = makeMockEl('calibrationMount');
  const ctrl = new CalibrationWizardController({
    mountEl: mount,
    client: 'c-pause',
    fetchImpl: async (_url, opts) => {
      const body = JSON.parse(opts.body);
      sent.push(body);
      return { ok: true, status: 200, json: async () => ({ ok: true }) };
    },
  });

  ctrl.updateFromState({
    state: 'RUNNING',
    step: 'HOLD',
    steps: [
      { id: 'ACQUIRE', label: '1. Hand in guide', status: 'done' },
      { id: 'HOLD', label: '2. Hold steady', status: 'active' },
      { id: 'REACH', label: '3. Trace area', status: 'pending' },
    ],
    primary_action: { action: 'next', label: 'Hold steady (1.5s)', enabled: false },
    available_actions: ['pause', 'back', 'cancel'],
    live: { visible_pct: 100 },
  });
  assert.match(mount.innerHTML, /id="wizardPauseBtn"/);
  assert.match(mount.innerHTML, /Pause Calibration/);

  await ctrl.sendAction('pause');
  assert.equal(sent[0].action, 'pause');

  ctrl.updateFromState({
    state: 'PAUSED',
    step: 'HOLD',
    steps: [
      { id: 'ACQUIRE', label: '1. Hand in guide', status: 'done' },
      { id: 'HOLD', label: '2. Hold steady', status: 'paused' },
      { id: 'REACH', label: '3. Trace area', status: 'pending' },
    ],
    primary_action: { action: 'resume', label: 'Resume Calibration', enabled: true },
    available_actions: ['resume', 'retry', 'cancel'],
    live: { visible_pct: 100 },
  });
  assert.match(mount.innerHTML, /Resume Calibration/);
  assert.match(mount.innerHTML, /data-action="resume"/);
  assert.match(mount.innerHTML, /id="wizardRestartBtn"/);

  await ctrl.sendAction('resume');
  assert.equal(sent[1].action, 'resume');
});

test('drawFingerOverlayCanvas draws active bone segments, custom color, and state rings', () => {
  const ops = [];
  const ctx = {
    clearRect: (...a) => ops.push(['clear', ...a]),
    save: () => ops.push(['save']),
    restore: () => ops.push(['restore']),
    beginPath: () => ops.push(['begin']),
    moveTo: (x, y) => ops.push(['moveTo', x, y]),
    lineTo: (x, y) => ops.push(['lineTo', x, y]),
    stroke: () => ops.push(['stroke', ctx.strokeStyle, ctx.globalAlpha]),
    arc: (x, y, r) => ops.push(['arc', x, y, r]),
    fill: () => ops.push(['fill', ctx.fillStyle]),
    strokeRect: (...a) => ops.push(['strokeRect', ...a]),
    setLineDash: (d) => ops.push(['dash', ...d]),
    strokeStyle: '',
    fillStyle: '',
    globalAlpha: 1,
    lineWidth: 1,
    lineCap: 'butt',
  };
  const canvas = { width: 400, height: 300, getContext: () => ctx };

  drawFingerOverlayCanvas(canvas, {
    mode: 'FINGER_ONLY',
    active_finger: 'ring',
    active_color: '#ff00aa',
    tip_radius: 12,
    tip_xy: [0.5, 0.4],
    ring_style: { state: 'WRITING', color: '#ff00aa', halo: true, dash: [], line_width: 4 },
    bone_segments: [
      { p0: [0.4, 0.6], p1: [0.45, 0.5], color: '#ff00aa', opacity: 1.0, width: 3 },
      { p0: [0.45, 0.5], p1: [0.5, 0.4], color: '#ff00aa', opacity: 1.0, width: 3 },
    ],
    joints: [{ xy: [0.5, 0.4], color: '#ff00aa', opacity: 1.0, is_tip: true }],
    trail: [[0.45, 0.42], [0.5, 0.4]],
    cap: { enabled: true, source: 'cap', roi_box: [0.4, 0.3, 0.6, 0.5] },
  });

  const strokes = ops.filter((o) => o[0] === 'stroke');
  assert.ok(strokes.some((o) => o[1] === '#ff00aa'));
  assert.ok(ops.some((o) => o[0] === 'strokeRect'));
  assert.equal(FINGER_LIST.length, 5);
});

test('renderFilmstripCards and computePinchMeterState build vector previews and pinch readout', () => {
  const created = [];
  const origDoc = global.document;
  global.document = {
    createElement: (tag) => ({ tag, style: {}, children: [], appendChild(c) { this.children.push(c); } }),
    createElementNS: (_ns, tag) => ({
      tag,
      attrs: {},
      style: {},
      children: [],
      setAttribute(k, v) { this.attrs[k] = v; },
      appendChild(c) { this.children.push(c); },
    }),
  };
  try {
    const container = makeMockEl('collectFilmstrip');
    let lastRedoId = null;
    renderFilmstripCards(
      container,
      [
        {
          sample_id: 'smp_0001',
          seq_num: 1,
          target_text: 'a',
          visible_hand_pct: 98.5,
          measured_fps: 29.8,
          fps_flag: false,
          visibility_flag: false,
          discarded: false,
          guide_mode: 'ghost',
          condition_tags: { speed_tag: 'fast', size_tag: 'normal' },
          strokes: [[[0.2, 0.2], [0.5, 0.6], [0.8, 0.2]]],
        },
      ],
      { onRedo: (item) => { lastRedoId = item.sample_id; } }
    );
    assert.equal(container.childrenList.length, 1);
    const card = container.childrenList[0];
    const actionsDiv = card.children[card.children.length - 1];
    assert.equal(actionsDiv.children.length, 3);
    actionsDiv.children[1].onclick();
    assert.equal(lastRedoId, 'smp_0001');
  } finally {
    global.document = origDoc;
  }

  const mOn = computePinchMeterState(0.18, 0.28, 0.38);
  assert.equal(mOn.active, true);
  assert.equal(mOn.ratioText, '0.18');
  const mOff = computePinchMeterState(0.50, 0.28, 0.38);
  assert.equal(mOff.active, false);
});

test('Apply Calibration sends /api/command, preserves DOM stability & errors, and unlocks board', async () => {
  const calls = [];
  let failNextApply = true;
  let stage = 'calibration';

  // Stateful mock mount with querySelector/innerHTML tracking to verify 50ms polls do NOT rebuild DOM
  let innerWriteCount = 0;
  let clickHandler = null;
  const liveNodes = {
    '#wizardPrimaryBtn': { id: 'wizardPrimaryBtn', disabled: false, dataset: { action: 'apply_calibration' }, innerHTML: '' },
    '[data-live="vis"]': { textContent: '' },
    '[data-live="bright"]': { textContent: '' },
    '[data-live="jitter"]': { textContent: '' },
    '[data-live="palm"]': { textContent: '' },
    '[data-live="quality-bar"]': { style: { width: '0%' } },
  };
  let htmlBacking = '';
  const mount = {
    id: 'calibrationMount',
    addEventListener(evt, fn) { if (evt === 'click') clickHandler = fn; },
    querySelector(sel) { return htmlBacking ? (liveNodes[sel] || null) : null; },
    get innerHTML() { return htmlBacking; },
    set innerHTML(v) { innerWriteCount += 1; htmlBacking = v; },
  };

  const ctrl = new CalibrationWizardController({
    mountEl: mount,
    client: 'c-apply',
    profileId: 'prof-123',
    fetchImpl: async (url, opts) => {
      const body = JSON.parse(opts.body);
      calls.push({ url, body });
      if (failNextApply) {
        failNextApply = false;
        return {
          ok: false,
          status: 400,
          json: async () => ({ ok: false, code: 'APPLY_NOT_READY', error: 'Finish reach corners first' }),
        };
      }
      return {
        ok: true,
        status: 200,
        json: async () => ({
          ok: true,
          gate: { state: 'READY', calibration_level: 'BASIC', full_cal_locked: true },
          calibration: {
            state: 'IDLE',
            last_outcome: 'APPLIED',
            applied: true,
            steps: [
              { id: 'ACQUIRE', label: '1. Hand in guide', status: 'done' },
              { id: 'HOLD', label: '2. Hold steady', status: 'done' },
              { id: 'REACH', label: '3. Trace area', status: 'done' },
            ],
            primary_action: { action: 'begin', label: 'Start Calibration', enabled: true },
            available_actions: ['begin', 'cancel'],
            live: { visible_pct: 100, brightness: 120, jitter: 0.005, palm_scale: 0.2 },
            gate: { state: 'READY', calibration_level: 'BASIC', full_cal_locked: true },
          },
        }),
      };
    },
    onStateUpdated: async (data) => {
      if (data?.gate && (data.gate.state === 'READY' || data.gate.state === 'FULL_CAL_DONE')) {
        stage = 'board';
      }
    },
  });

  const completeCal = (brightness, palm) => ({
    state: 'COMPLETE',
    step: 'COMPLETE',
    instruction: 'Basic calibration ready: RMS jitter 0.00552, cutoff 1.12 Hz. Click Apply Calibration to unlock the board.',
    steps: [
      { id: 'ACQUIRE', label: '1. Hand in guide', status: 'done' },
      { id: 'HOLD', label: '2. Hold steady', status: 'done' },
      { id: 'REACH', label: '3. Trace area', status: 'done' },
    ],
    primary_action: { action: 'apply', label: 'Apply Calibration', enabled: true },
    available_actions: ['apply', 'back', 'retry', 'cancel'],
    result: { rms_jitter: 0.00552, reach_box: [0.21, 0.11, 0.84, 0.79], min_cutoff: 1.12, palm_scale: 0.2 },
    live: { visible_pct: 100, brightness, jitter: 0.00552, palm_scale: palm },
    gate: { state: 'NEEDS_SHORT_CAL', calibration_level: 'NONE' },
  });

  ctrl.updateFromState(completeCal(118.2, 0.198));
  const writesAfterComplete = innerWriteCount;
  assert.match(mount.innerHTML, /data-action="apply_calibration"/);
  assert.match(mount.innerHTML, /Apply Calibration/);

  // Simulate 50ms polls with live brightness & palm flicker -> DOM MUST patch in place without innerHTML rebuild
  ctrl.updateFromState(completeCal(119.4, 0.201));
  ctrl.updateFromState(completeCal(120.7, 0.199));
  assert.equal(innerWriteCount, writesAfterComplete);
  assert.equal(liveNodes['[data-live="bright"]'].textContent, '120.7');
  assert.equal(liveNodes['[data-live="palm"]'].textContent, '0.199');

  // 1. Click Apply while backend returns error -> displays exact error inline next to Apply & survives 50ms poll!
  assert.equal(typeof clickHandler, 'function');
  clickHandler({ target: liveNodes['#wizardPrimaryBtn'] });
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(calls[0].url, '/api/command');
  assert.equal(calls[0].body.action, 'apply_calibration');
  assert.equal(calls[0].body.profile_id, 'prof-123');
  assert.match(mount.innerHTML, /id="wizardApplyError"/);
  assert.match(mount.innerHTML, /Finish reach corners first/);

  ctrl.updateFromState(completeCal(121.0, 0.202));
  assert.ok(ctrl.localError, 'Error must stay visible across COMPLETE state polls until dismissed/resolved');
  assert.match(mount.innerHTML, /Finish reach corners first/);

  // 2. Click Apply again -> succeeds via /api/command, unlocks & transitions UI stage to 'board'
  clickHandler({ target: liveNodes['#wizardPrimaryBtn'] });
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(calls[1].url, '/api/command');
  assert.equal(calls[1].body.action, 'apply_calibration');
  assert.equal(stage, 'board');
  assert.equal(ctrl.localError, null);
  assert.equal(ctrl.lastCalState.state, 'IDLE');
  assert.equal(ctrl.lastCalState.applied, true);

  // 3. save_calibration alias also routes to /api/command cleanly
  await ctrl.sendAction('save_calibration');
  assert.equal(calls[2].url, '/api/command');
  assert.equal(calls[2].body.action, 'save_calibration');
});

test('Back to Board exits optional calibration without locking and polls never bounce stage', async () => {
  const sent = [];
  let stage = 'board';
  const mount = makeMockEl('calibrationMount');
  const ctrl = new CalibrationWizardController({
    mountEl: mount,
    client: 'c-opt',
    onBackToBoard: () => { stage = 'board'; },
    fetchImpl: async (_url, opts) => {
      sent.push(JSON.parse(opts.body));
      return { ok: true, status: 200, json: async () => ({ ok: true, state: 'IDLE' }) };
    },
  });

  // Simulate polls with uncalibrated profile -> stays cleanly on 'board'
  for (let i = 0; i < 3; i += 1) {
    ctrl.updateFromState({
      state: 'IDLE',
      steps: [],
      primary_action: { action: 'begin', label: 'Start Calibration', enabled: true },
      gate: { state: 'READY', status: 'UNLOCKED', board_unlocked: true, calibration_level: 'NONE' },
    });
    assert.equal(stage, 'board');
  }
  assert.match(mount.innerHTML, /wizardBackToBoardBtn/);
  assert.match(mount.innerHTML, /Calibration is optional/);
  assert.match(mount.innerHTML, /Full short calibration \(S0 to S6\) is not available yet/);

  // Enter calibration mid-way and click Back to Board -> cancels cleanly and returns to board
  stage = 'calibration';
  ctrl.updateFromState({
    state: 'RUNNING',
    step: 'HOLD',
    steps: [],
    primary_action: { action: 'next', label: 'Hold steady', enabled: false },
    available_actions: ['pause', 'cancel'],
    gate: { state: 'READY', board_unlocked: true },
  });
  await ctrl.exitToBoard();
  assert.equal(sent[0].action, 'cancel');
  assert.equal(stage, 'board');
});

test('drawFingerOverlayCanvas honors DPR scaling and resets transform cleanly', () => {
  const transforms = [];
  const clears = [];
  const arcs = [];
  const ctx = {
    setTransform: (...a) => transforms.push(a),
    clearRect: (...a) => clears.push(a),
    save() {},
    restore() {},
    beginPath() {},
    moveTo() {},
    lineTo() {},
    stroke() {},
    fill() {},
    arc: (...a) => arcs.push(a),
  };
  const canvas = { width: 504, height: 378, _airwriteDpr: 2, getContext: () => ctx };
  drawFingerOverlayCanvas(canvas, {
    valid: true,
    active_finger: 'index',
    active_color: '#38bdf8',
    tip_xy: [0.5, 0.5],
    tip_radius: 10,
    ring_style: { color: '#38bdf8', halo: false, line_width: 2 },
    bone_segments: [],
    joints: [],
    trail: [],
  });
  assert.deepEqual(clears[0], [0, 0, 504, 378]);
  assert.deepEqual(transforms[0], [1, 0, 0, 1, 0, 0]);
  assert.deepEqual(transforms[1], [2, 0, 0, 2, 0, 0]);
  assert.deepEqual(transforms[transforms.length - 1], [1, 0, 0, 1, 0, 0]);
  assert.equal(arcs[0][0], 126);
  assert.equal(arcs[0][1], 94.5);
});
