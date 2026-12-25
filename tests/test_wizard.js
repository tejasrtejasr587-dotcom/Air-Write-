const test = require('node:test');
const assert = require('node:assert/strict');
const { CalibrationWizardController } = require('../airwrite/wizard.js');

function makeFakeElement(id) {
  return {
    id,
    innerHTML: '',
    textContent: '',
    hidden: false,
    disabled: false,
    src: '',
    dataset: {},
    style: {},
    classList: {
      _set: new Set(),
      toggle(cls, force) {
        if (force === undefined) {
          if (this._set.has(cls)) this._set.delete(cls);
          else this._set.add(cls);
        } else if (force) {
          this._set.add(cls);
        } else {
          this._set.delete(cls);
        }
      },
      contains(cls) { return this._set.has(cls); },
    },
    children: new Map(),
    listeners: {},
    addEventListener(evt, fn) { this.listeners[evt] = fn; },
  };
}

function makeFakeTimers() {
  let nextId = 1;
  const timers = new Map();
  let now = 1000;
  return {
    now: () => now,
    setTimeout(fn, ms) {
      const id = nextId++;
      timers.set(id, { fn, at: now + ms });
      return id;
    },
    clearTimeout(id) { timers.delete(id); },
    advance(ms) {
      now += ms;
      for (const [id, t] of Array.from(timers.entries())) {
        if (t.at <= now) {
          timers.delete(id);
          t.fn();
        }
      }
    },
  };
}

test('wizard controller renders only implemented steps and unavail banner, never S0..S6 pills', () => {
  const mount = makeFakeElement('calibrationMount');
  const ctrl = new CalibrationWizardController({
    mountEl: mount,
    client: 'c1',
    fetchImpl: async () => ({ ok: true, json: async () => ({ ok: true }) }),
  });

  ctrl.updateFromState({
    state: 'IDLE',
    step: null,
    steps: [
      { id: 'ACQUIRE', label: '1. Hand in guide', status: 'pending' },
      { id: 'HOLD', label: '2. Hold steady', status: 'pending' },
      { id: 'REACH', label: '3. Trace area', status: 'pending' },
    ],
    primary_action: { action: 'begin', label: 'Start Calibration', enabled: true },
    available_actions: ['begin'],
    gate: { state: 'NEEDS_SHORT_CAL', reason: 'Short calibration required' },
    code_hints: { PREVIEW_NO_FRAME: 'Waiting for first frame' },
  });

  assert.match(mount.innerHTML, /1\. Hand in guide/);
  assert.match(mount.innerHTML, /2\. Hold steady/);
  assert.match(mount.innerHTML, /3\. Trace area/);
  assert.match(mount.innerHTML, /Full short calibration \(S0 to S6\) is not available yet/);
  assert.doesNotMatch(mount.innerHTML, /S0 Pose/);
  assert.match(mount.innerHTML, /wizardPrimaryBtn/);
  assert.match(mount.innerHTML, /wizardCancelBtn/);
});

test('begin transitions IDLE -> STARTING_CAMERA cleanly and hung request times out via fake timers', async () => {
  const timers = makeFakeTimers();
  const mount = makeFakeElement('calibrationMount');
  let fetchCalls = 0;

  // Fetch that never resolves (hung server)
  const hungFetch = (_url, _opts) => {
    fetchCalls += 1;
    return new Promise(() => {});
  };

  const ctrl = new CalibrationWizardController({
    mountEl: mount,
    client: 'c1',
    fetchImpl: hungFetch,
    setTimeoutFn: timers.setTimeout,
    clearTimeoutFn: timers.clearTimeout,
    nowFn: timers.now,
    requestTimeoutMs: 500,
  });

  ctrl.updateFromState({
    state: 'IDLE',
    steps: [],
    primary_action: { action: 'begin', label: 'Start Calibration', enabled: true },
    code_hints: { STATE_UNAVAILABLE: 'Local server timed out or unavailable.' },
  });

  const pending = ctrl.sendAction('begin');
  assert.equal(ctrl.busy, true);
  assert.equal(fetchCalls, 1);

  // Trigger fake timeout -> rejects cleanly, clears busy, shows error code and hint
  timers.advance(600);
  await pending;

  assert.equal(ctrl.busy, false);
  assert.equal(ctrl.localError.code, 'STATE_UNAVAILABLE');
  assert.match(mount.innerHTML, /STATE_UNAVAILABLE/);
  assert.match(mount.innerHTML, /Local server timed out or unavailable/);
});

test('FAILED renders code, hint, Retry and Cancel; Cancel POSTs cancel; COMPLETE requires Apply click', async () => {
  const calls = [];
  const mount = makeFakeElement('calibrationMount');
  const fakeFetch = async (url, opts) => {
    calls.push({ url, body: JSON.parse(opts.body) });
    return {
      ok: true,
      status: 200,
      json: async () => ({ ok: true, state: 'IDLE' }),
    };
  };

  const ctrl = new CalibrationWizardController({
    mountEl: mount,
    client: 'c1',
    fetchImpl: fakeFetch,
  });

  ctrl.updateFromState({
    state: 'FAILED',
    error: { code: 'CAMERA_NO_FRAMES', hint: 'Camera delivered no frames.' },
    primary_action: { action: 'retry', label: 'Retry', enabled: true },
    available_actions: ['retry', 'cancel'],
    steps: [],
  });

  assert.match(mount.innerHTML, /CAMERA_NO_FRAMES/);
  assert.match(mount.innerHTML, /Camera delivered no frames/);
  assert.match(mount.innerHTML, /Retry/);

  await ctrl.sendAction('retry');
  await ctrl.sendAction('cancel');
  assert.equal(calls[0].body.action, 'retry');
  assert.equal(calls[1].body.action, 'cancel');

  // COMPLETE must NOT auto-apply
  const beforeComplete = calls.length;
  ctrl.updateFromState({
    state: 'COMPLETE',
    step: 'COMPLETE',
    primary_action: { action: 'apply', label: 'Apply Calibration', enabled: true },
    available_actions: ['apply', 'back', 'retry', 'cancel'],
    result: { rms_jitter: 0.004, reach_box: [0.2, 0.2, 0.8, 0.8], min_cutoff: 1.2 },
    steps: [],
  });
  assert.equal(calls.length, beforeComplete);
  assert.match(mount.innerHTML, /Apply Calibration/);
  await ctrl.sendAction('apply');
  assert.equal(calls[calls.length - 1].body.action, 'apply');
});

test('preview panel shows code and hint when image stalls and draws overlay canvas', () => {
  const timers = makeFakeTimers();
  const mount = makeFakeElement('calibrationMount');
  const previewImg = makeFakeElement('calPreview');
  const codeNode = makeFakeElement('codeNode');
  const hintNode = makeFakeElement('hintNode');
  const placeholder = makeFakeElement('calPreviewPlaceholder');
  placeholder.querySelector = (sel) => (sel.includes('preview-code') ? codeNode : hintNode);

  const canvasOps = [];
  const overlayCanvas = {
    width: 480,
    height: 360,
    getContext: () => ({
      clearRect: (...a) => canvasOps.push(['clearRect', ...a]),
      save: () => {},
      restore: () => {},
      strokeRect: (...a) => canvasOps.push(['strokeRect', ...a]),
      setLineDash: () => {},
      beginPath: () => {},
      arc: (...a) => canvasOps.push(['arc', ...a]),
      fill: () => canvasOps.push(['fill']),
    }),
  };

  const ctrl = new CalibrationWizardController({
    mountEl: mount,
    previewImgEl: previewImg,
    overlayCanvasEl: overlayCanvas,
    placeholderEl: placeholder,
    nowFn: timers.now,
    noImageTimeoutMs: 2000,
    fetchImpl: async () => ({ ok: true, json: async () => ({ ok: true }) }),
  });

  // Waiting before first frame shows PREVIEW_NO_FRAME and draws guide overlay
  ctrl.updateFromState({
    state: 'WAITING_FIRST_FRAME',
    steps: [],
    overlay: { targets: [{ x0: 0.25, y0: 0.15, x1: 0.75, y1: 0.85 }], reach_box: [0.2, 0.2, 0.8, 0.8], tip_xy: [0.5, 0.5] },
    code_hints: { PREVIEW_NO_FRAME: 'Waiting for first frame' },
  }, { enabled: true, fps: 0, preview: { status: 'WAITING_FIRST_FRAME', frame_age_ms: null, revision: 0 } });

  assert.equal(previewImg.hidden, true);
  assert.equal(placeholder.hidden, false);
  assert.match(codeNode.textContent, /PREVIEW_NO_FRAME/);
  assert.equal(hintNode.textContent, 'Waiting for first frame');
  assert.ok(canvasOps.some((op) => op[0] === 'strokeRect'));
  assert.ok(canvasOps.some((op) => op[0] === 'arc'));
});

test('calibOpenDataBtn toggles calibDataDrawer and populates calibRawJsonPre from /api/calibration/data', async () => {
  const fs = require('node:fs');
  const path = require('node:path');
  const vm = require('node:vm');
  const html = fs.readFileSync(path.resolve(__dirname, '..', 'airwrite', 'web.html'), 'utf8');
  const jsAll = [...html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)].map((m) => m[1]).join('\n');

  const extractFn = (name) => {
    const isAsync = jsAll.includes(`async function ${name}(`);
    const needle = isAsync ? `async function ${name}(` : `function ${name}(`;
    const start = jsAll.indexOf(needle);
    assert.ok(start >= 0, `Missing ${name} in web.html`);
    let depth = 0, seen = false;
    for (let i = start; i < jsAll.length; i++) {
      if (jsAll[i] === '{') { depth++; seen = true; }
      else if (jsAll[i] === '}') { depth--; if (seen && depth === 0) return jsAll.slice(start, i + 1); }
    }
    throw new Error(`Unclosed ${name}`);
  };

  const els = {
    calibDataDrawer: { hidden: true },
    calibOpenDataBtn: { textContent: 'View My Data' },
    calibSumProfile: { textContent: '' },
    calibSumReach: { textContent: '' },
    calibSumJitter: { textContent: '' },
    calibSumSmooth: { textContent: '' },
    calibSumDatasetVal: { textContent: '' },
    calibSumStatus: { textContent: '', style: {} },
    calibProfilePath: { textContent: '' },
    calibDatasetRootPath: { textContent: '' },
    calibRawJsonPre: { textContent: '{}' },
  };
  const payload = {
    ok: true,
    profile: { name: 'TEJU', hand_preference: 'Right', selected_fingertip: 'Index (8)', file_path: 'profiles/p/personal-profile.json' },
    calibration: { using_defaults: false, reach_box: [0.21, 0.11, 0.84, 0.79], rms_jitter: 0.0055, min_cutoff: 1.12, beta: 0.02 },
    dataset_summary: { session_count: 2, total_samples: 14, data_root: 'data/dataset' },
    raw_profile_json: { profile: { name: 'TEJU' }, calibration: { reach_box: [0.21, 0.11, 0.84, 0.79] } },
  };
  const sandbox = {
    lastCalibDataPayload: null,
    $: (id) => els[id] || null,
    setText: (id, txt) => { if (els[id]) els[id].textContent = txt; },
    fetch: async (url) => {
      assert.equal(url, '/api/calibration/data');
      return { ok: true, json: async () => payload };
    },
    JSON, Array, Number, Promise,
  };
  vm.runInNewContext(
    `${extractFn('renderCalibrationData')}\n${extractFn('refreshCalibrationData')}\n${extractFn('toggleCalibDataDrawer')}`,
    sandbox
  );

  sandbox.toggleCalibDataDrawer();
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(els.calibDataDrawer.hidden, false);
  assert.equal(els.calibOpenDataBtn.textContent, 'Hide My Data');
  assert.equal(els.calibSumProfile.textContent, 'TEJU · Right · Index (8)');
  assert.equal(els.calibSumDatasetVal.textContent, '2 sessions · 14 samples');
  assert.equal(els.calibSumStatus.textContent, 'Saved Calibration');
  assert.match(els.calibRawJsonPre.textContent, /"TEJU"/);

  sandbox.toggleCalibDataDrawer();
  assert.equal(els.calibDataDrawer.hidden, true);
  assert.equal(els.calibOpenDataBtn.textContent, 'View My Data');
});

test('calibTabDatabaseBtn reveals calibDatabasePanel and calibTabWizardBtn switches back cleanly', async () => {
  const fs = require('node:fs');
  const path = require('node:path');
  const vm = require('node:vm');
  const html = fs.readFileSync(path.resolve(__dirname, '..', 'airwrite', 'web.html'), 'utf8');
  const jsAll = [...html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/gi)].map((m) => m[1]).join('\n');

  const extractFn = (name) => {
    const isAsync = jsAll.includes(`async function ${name}(`);
    const needle = isAsync ? `async function ${name}(` : `function ${name}(`;
    const start = jsAll.indexOf(needle);
    assert.ok(start >= 0, `Missing ${name}`);
    let depth = 0, seen = false;
    for (let i = start; i < jsAll.length; i++) {
      if (jsAll[i] === '{') { depth++; seen = true; }
      else if (jsAll[i] === '}') { depth--; if (seen && depth === 0) return jsAll.slice(start, i + 1); }
    }
    throw new Error(`Unclosed ${name}`);
  };

  const makeEl = (hidden = false) => ({
    hidden,
    textContent: '',
    attrs: {},
    style: {},
    classes: new Set(),
    classList: {
      toggle(cls, on) { if (on) this.parent.classes.add(cls); else this.parent.classes.delete(cls); },
    },
    setAttribute(k, v) { this.attrs[k] = v; },
    replaceChildren() {},
  });
  const els = {};
  for (const id of [
    'calibWizardPane', 'calibDatabasePanel', 'calibTabWizardBtn', 'calibTabDatabaseBtn',
    'calibDbStatus', 'calibDbRoot', 'calibDbProfileSummary', 'calibDbCountBadge',
    'calibDbKpiSessions', 'calibDbKpiTotal', 'calibDbKpiValid', 'calibDbKpiFlagged',
    'calibDbKpiCovered', 'calibDbKpiSize', 'calibDbEmptyState', 'calibDbContent',
  ]) {
    const el = makeEl(id === 'calibDatabasePanel' || id === 'calibDbEmptyState');
    el.classList.parent = el;
    els[id] = el;
  }

  let fetchedOverview = false;
  const sandbox = {
    calibDbData: null,
    $: (id) => els[id] || null,
    setText: (id, t) => { if (els[id]) els[id].textContent = t; },
    fetch: async (url) => {
      assert.equal(url, '/api/database/overview');
      fetchedOverview = true;
      return {
        ok: true,
        json: async () => ({
          data_root: 'data/dataset',
          active_profile: { name: 'TEJU', reach_box: [0.15, 0.15, 0.85, 0.85] },
          summary: { session_count: 0, total_samples: 0, valid_samples: 0, flagged_samples: 0, unique_targets: 0, disk_bytes: 0 },
          sessions: [],
        }),
      };
    },
    renderDbCoverageGrid: () => {},
    populateCalibDbSamples: () => {},
    JSON, Number, String, Promise,
  };
  vm.runInNewContext(
    `${extractFn('formatBytesShort')}\n${extractFn('setCalibDbStatus')}\n${extractFn('renderDatabaseOverview')}\n${extractFn('refreshDatabaseOverview')}\n${extractFn('switchCalibTab')}`,
    sandbox
  );

  sandbox.switchCalibTab('database');
  await new Promise((r) => setTimeout(r, 15));
  assert.equal(fetchedOverview, true);
  assert.equal(els.calibWizardPane.hidden, true);
  assert.equal(els.calibDatabasePanel.hidden, false);
  assert.equal(els.calibTabDatabaseBtn.attrs['aria-selected'], 'true');

  sandbox.switchCalibTab('wizard');
  assert.equal(els.calibWizardPane.hidden, false);
  assert.equal(els.calibDatabasePanel.hidden, true);
  assert.equal(els.calibTabWizardBtn.attrs['aria-selected'], 'true');
});
