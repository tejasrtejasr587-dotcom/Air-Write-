const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function loadWebHtmlHelpers() {
  const html = fs.readFileSync(path.resolve(__dirname, '..', 'airwrite', 'web.html'), 'utf8');
  const scriptMatch = [...html.matchAll(/<script\b[^>]*>([\s\S]*?)<\/script>/g)]
    .map((m) => m[1])
    .join('\n');

  const extractFn = (name) => {
    const start = scriptMatch.indexOf(`function ${name}(`);
    assert.ok(start >= 0, `Missing function ${name} in web.html`);
    let depth = 0;
    let openSeen = false;
    for (let i = start; i < scriptMatch.length; i++) {
      const ch = scriptMatch[i];
      if (ch === '{') {
        depth++;
        openSeen = true;
      } else if (ch === '}') {
        depth--;
        if (openSeen && depth === 0) return scriptMatch.slice(start, i + 1);
      }
    }
    throw new Error(`Unclosed function ${name}`);
  };

  const sandbox = {
    Math,
    Array,
    lastPointSeq: 0,
    deltaActivePts: [],
    deltaActiveStrokeId: null,
  };
  vm.runInNewContext(
    `${extractFn('turnAngleDeg')}\n${extractFn('sampleCatmullRomCorners')}\n${extractFn('mergeActiveDelta')}`,
    sandbox
  );
  return { html, sandbox };
}

test('sampleCatmullRomCorners smooths circular arcs while preserving sharp >=60 deg corners', () => {
  const { sandbox } = loadWebHtmlHelpers();

  const vPts = [[100, 100], [160, 220], [220, 100]];
  const vOut = sandbox.sampleCatmullRomCorners(vPts, 60, 6);
  const vCornerDist = Math.min(...vOut.map(([x, y]) => Math.hypot(x - 160, y - 220)));
  assert.ok(vCornerDist <= 0.01, `Expected exact V corner, got ${vCornerDist}`);

  const arcPts = [];
  for (let i = 0; i < 12; i++) {
    const a = (i / 11) * Math.PI * 1.5;
    arcPts.push([200 + 60 * Math.cos(a), 200 + 60 * Math.sin(a)]);
  }
  const arcOut = sandbox.sampleCatmullRomCorners(arcPts, 60, 6);
  assert.ok(arcOut.length > arcPts.length * 3, 'Expected smooth spline subdivision along curved arc');
});

test('mergeActiveDelta accumulates 100% of stroke vertices across 10 Hz polls and resets cleanly', () => {
  const { sandbox } = loadWebHtmlHelpers();

  const batch1 = sandbox.mergeActiveDelta({
    point_seq: 3,
    point_reset: false,
    stroke_points_delta: [
      { seq: 1, stroke_id: 7, x: 10, y: 10 },
      { seq: 2, stroke_id: 7, x: 12, y: 14 },
      { seq: 3, stroke_id: 7, x: 15, y: 18 },
    ],
    active: { id: 7, display_points: [[15, 18]] },
  });
  assert.equal(batch1.display_points.length, 3);
  assert.equal(sandbox.lastPointSeq, 3);

  const batch2 = sandbox.mergeActiveDelta({
    point_seq: 5,
    point_reset: false,
    stroke_points_delta: [
      { seq: 4, stroke_id: 7, x: 18, y: 21 },
      { seq: 5, stroke_id: 7, x: 22, y: 24 },
    ],
    active: { id: 7, display_points: [[22, 24]] },
  });
  assert.equal(batch2.display_points.length, 5);
  assert.deepEqual([batch2.display_points[0][0], batch2.display_points[0][1]], [10, 10]);
  assert.deepEqual([batch2.display_points[4][0], batch2.display_points[4][1]], [22, 24]);

  const cleared = sandbox.mergeActiveDelta({
    point_seq: 5,
    point_reset: true,
    stroke_points_delta: [],
    active: null,
  });
  assert.equal(cleared, null);
  assert.equal(sandbox.deltaActivePts.length, 0);
});

test('web.html includes collect target sync, non-shaking health badge, browser GPU toggle, and Correct & Learn', () => {
  const { html } = loadWebHtmlHelpers();
  assert.match(html, /id="collectHealthStatus"/);
  assert.match(html, /id="browserGpuTrackingToggle"/);
  assert.match(html, /id="trainCorrectLabelInput"/);
  assert.match(html, /id="trainCorrectBtn"/);
  assert.match(html, /lastSyncedCollectTarget/);
  assert.match(html, /since_seq=/);
});
