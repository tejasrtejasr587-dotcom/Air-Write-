const test = require('node:test');
const assert = require('node:assert/strict');
const {
  getFontScaleRatio,
  computeWordLayout,
  renderWordText,
  TypographyMetricsManager,
  shouldHandleHotkeyT,
} = require('../airwrite/typography.js');

test('getFontScaleRatio returns ratio for valid ascent', () => {
  const fakeMeasure = (text, fontStr) => {
    assert.equal(text, 'x');
    return { actualBoundingBoxAscent: 104.0, width: 90.0 };
  };
  const res = getFontScaleRatio('Caveat', fakeMeasure, 200);
  assert.equal(res.usable, true);
  assert.equal(res.ratio, 104.0 / 200.0);
  assert.equal(res.error, null);
});

test('getFontScaleRatio rejects font when actualBoundingBoxAscent is missing or 0', () => {
  const fakeMeasureZero = (text, fontStr) => ({ actualBoundingBoxAscent: 0, width: 50.0 });
  const resZero = getFontScaleRatio('BadFont', fakeMeasureZero, 200);
  assert.equal(resZero.usable, false);
  assert.match(resZero.error, /missing or 0/);

  const fakeMeasureMissing = (text, fontStr) => ({ width: 50.0 });
  const resMissing = getFontScaleRatio('BadFont', fakeMeasureMissing, 200);
  assert.equal(resMissing.usable, false);
});

test('computeWordLayout sizes strictly to x-height without horizontal scaling', () => {
  const ratio = 0.52; // ascent = 104 at 200px
  const fakeMeasure = (text, fontStr) => {
    if (text === 'x') return { actualBoundingBoxAscent: 104.0, width: 50.0 };
    return { width: text.length * 15.0 };
  };

  const layout = computeWordLayout({
    wordId: 1,
    text: 'hello',
    fontFamily: 'Caveat',
    xHeightPx: 56.0,
    inkWidthPx: 120.0,
    baselineY: 320.0,
    leftX: 48.0,
    measure: fakeMeasure,
  });

  assert.equal(layout.usable, true);
  // fontPx must be xHeight / ratio
  const expectedFontPx = 56.0 / ratio;
  assert.ok(Math.abs(layout.fontPx - expectedFontPx) < 1e-4);
  assert.equal(layout.baselineY, 320.0);
  // Tracking must be clamped between -0.04em and 0.25em
  const minTracking = -0.04 * layout.fontPx;
  const maxTracking = 0.25 * layout.fontPx;
  assert.ok(layout.trackingPx >= minTracking);
  assert.ok(layout.trackingPx <= maxTracking);
});

test('computeWordLayout centers single character without tracking', () => {
  const fakeMeasure = (text, fontStr) => {
    if (text === 'x') return { actualBoundingBoxAscent: 100.0, width: 50.0 };
    return { width: 30.0 };
  };

  const layout = computeWordLayout({
    wordId: 2,
    text: 'A',
    fontFamily: 'Lato',
    xHeightPx: 50.0,
    inkWidthPx: 100.0,
    baselineY: 300.0,
    leftX: 20.0,
    measure: fakeMeasure,
  });

  assert.equal(layout.usable, true);
  assert.equal(layout.trackingPx, 0);
  // offset = leftX + (inkWidth - naturalAdv)/2 = 20 + (100 - 30)/2 = 55
  assert.equal(layout.offsetX, 55.0);
  assert.equal(layout.clipped, false);
});

test('renderWordText uses native letterSpacing when supported', () => {
  const calls = [];
  const fakeCtx = {
    letterSpacing: '',
    fillText(text, x, y) {
      calls.push({ op: 'fillText', text, x, y, letterSpacing: this.letterSpacing });
    },
    save() { calls.push({ op: 'save' }); },
    restore() { calls.push({ op: 'restore' }); },
  };

  const layout = {
    usable: true,
    text: 'word',
    fontStr: '40px "Lato", sans-serif',
    trackingPx: 2.5,
    offsetX: 100,
    baselineY: 200,
  };

  renderWordText(fakeCtx, layout, '#000000', false);

  assert.equal(fakeCtx.letterSpacing, '2.5px');
  const fillCalls = calls.filter(c => c.op === 'fillText');
  assert.equal(fillCalls.length, 1);
  assert.equal(fillCalls[0].text, 'word');
  assert.equal(fillCalls[0].letterSpacing, '2.5px');
});

test('renderWordText falls back to glyph-by-glyph placement when letterSpacing unsupported', () => {
  const calls = [];
  const fakeCtx = {
    // No letterSpacing property
    fillText(text, x, y) {
      calls.push({ op: 'fillText', text, x, y });
    },
    measureText(ch) {
      return { width: 12.0 };
    },
    save() { calls.push({ op: 'save' }); },
    restore() { calls.push({ op: 'restore' }); },
  };

  const layout = {
    usable: true,
    text: 'abc',
    fontStr: '30px "Open Sans", sans-serif',
    trackingPx: 4.0,
    offsetX: 50,
    baselineY: 150,
  };

  renderWordText(fakeCtx, layout, '#000000', true);

  const fillCalls = calls.filter(c => c.op === 'fillText');
  assert.equal(fillCalls.length, 3);
  assert.equal(fillCalls[0].text, 'a');
  assert.equal(fillCalls[0].x, 50);
  assert.equal(fillCalls[1].text, 'b');
  assert.equal(fillCalls[1].x, 50 + 12 + 4);
  assert.equal(fillCalls[2].text, 'c');
  assert.equal(fillCalls[2].x, 50 + (12 + 4) * 2);
});

test('TypographyMetricsManager caches by family and loaded flag, clears on reload', () => {
  let callCount = 0;
  const fakeMeasure = (text, fontStr) => {
    callCount++;
    return { actualBoundingBoxAscent: 100.0, width: 50.0 };
  };

  const mgr = new TypographyMetricsManager(fakeMeasure);
  const r1 = mgr.getRatio('Lato', false, 200);
  const r2 = mgr.getRatio('Lato', false, 200);
  assert.equal(callCount, 1);
  assert.equal(r1.ratio, r2.ratio);

  // Different loaded flag creates separate entry
  const r3 = mgr.getRatio('Lato', true, 200);
  assert.equal(callCount, 2);

  // clear invalidates all cached entries
  mgr.clear();
  mgr.getRatio('Lato', false, 200);
  assert.equal(callCount, 3);
});

test('shouldHandleHotkeyT ignores editable elements, modifiers, and IME', () => {
  // Normal T
  assert.equal(shouldHandleHotkeyT({ key: 't' }), true);
  assert.equal(shouldHandleHotkeyT({ key: 'T' }), true);

  // Modifiers
  assert.equal(shouldHandleHotkeyT({ key: 't', ctrlKey: true }), false);
  assert.equal(shouldHandleHotkeyT({ key: 't', metaKey: true }), false);
  assert.equal(shouldHandleHotkeyT({ key: 't', altKey: true }), false);

  // Repeat
  assert.equal(shouldHandleHotkeyT({ key: 't', repeat: true }), false);

  // IME composition
  assert.equal(shouldHandleHotkeyT({ key: 't', isComposing: true }), false);
  assert.equal(shouldHandleHotkeyT({ key: 't', keyCode: 229 }), false);

  // Editable target
  assert.equal(shouldHandleHotkeyT({ key: 't', target: { tagName: 'INPUT' } }), false);
  assert.equal(shouldHandleHotkeyT({ key: 't', target: { tagName: 'TEXTAREA' } }), false);
  assert.equal(shouldHandleHotkeyT({ key: 't', target: { tagName: 'SELECT' } }), false);
  assert.equal(shouldHandleHotkeyT({ key: 't', target: { isContentEditable: true } }), false);
  assert.equal(shouldHandleHotkeyT({ key: 't', target: { getAttribute: (k) => k === 'role' ? 'textbox' : null } }), false);

  // Editable activeElement
  assert.equal(shouldHandleHotkeyT({ key: 't', target: { tagName: 'DIV' } }, { tagName: 'INPUT' }), false);
  assert.equal(shouldHandleHotkeyT({ key: 't', target: { tagName: 'DIV' } }, { isContentEditable: true }), false);

  // Non-editable target and activeElement
  assert.equal(shouldHandleHotkeyT({ key: 't', target: { tagName: 'BUTTON' } }, { tagName: 'BODY' }), true);
});
