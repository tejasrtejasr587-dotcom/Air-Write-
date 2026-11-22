/**
 * Pure typography layout engine, metric caching, and canvas text placement.
 * Dual-View: Ink | Font | Compare | Overlay
 */

/**
 * Computes font scale ratio = xHeight / refPx using an injected measure function.
 * measure(text, fontStr) -> { width, actualBoundingBoxAscent, ... }
 * Returns { ratio, usable, error }
 */
function getFontScaleRatio(fontFamily, measure, refPx = 200) {
  if (typeof measure !== 'function') {
    throw new Error('measure(text, fontStr) function must be provided');
  }
  const fontStr = `${refPx}px "${fontFamily}", sans-serif`;
  const m = measure('x', fontStr);
  const ascent = m && typeof m.actualBoundingBoxAscent === 'number' ? m.actualBoundingBoxAscent : 0;
  if (!ascent || ascent <= 0) {
    return { ratio: 0, usable: false, error: 'actualBoundingBoxAscent is missing or 0' };
  }
  return { ratio: ascent / refPx, usable: true, error: null };
}

/**
 * Computes layout for a single word inside its fixed word box.
 * Sizing strictly matches x-height; width is handled by clamped tracking.
 * Never uses horizontal scaling.
 */
function computeWordLayout({
  wordId,
  text,
  fontFamily,
  xHeightPx,
  inkWidthPx,
  baselineY,
  leftX = 0,
  measure,
  config = {},
}) {
  if (typeof measure !== 'function') {
    throw new Error('measure(text, fontStr) function must be provided');
  }
  const minEm = config.tracking_min_em ?? -0.04;
  const maxEm = config.tracking_max_em ?? 0.25;
  const alignment = config.alignment ?? 'center';
  const boxMarginPx = config.box_margin_px ?? 4.0;
  const refPx = config.reference_font_px ?? 200.0;

  const ratioResult = getFontScaleRatio(fontFamily, measure, refPx);
  if (!ratioResult.usable) {
    return {
      usable: false,
      status: 'UNUSABLE_FONT',
      error: ratioResult.error,
      wordId,
      text,
      fontFamily,
    };
  }

  const fontPx = xHeightPx / ratioResult.ratio;
  const fontStr = `${fontPx}px "${fontFamily}", sans-serif`;

  const mText = measure(text, fontStr);
  const naturalAdv = mText && typeof mText.width === 'number' ? mText.width : 0.0;
  const nChars = text.length;

  let trackingPx = 0.0;
  let offsetX = leftX;
  let totalWidth = naturalAdv;
  let clipped = false;

  if (nChars <= 1) {
    trackingPx = 0.0;
    offsetX = leftX + (inkWidthPx - naturalAdv) / 2.0;
    totalWidth = naturalAdv;
    clipped = totalWidth > (inkWidthPx + boxMarginPx);
  } else {
    const gap = inkWidthPx - naturalAdv;
    const rawTracking = gap / (nChars - 1);
    const minTracking = minEm * fontPx;
    const maxTracking = maxEm * fontPx;

    trackingPx = Math.max(minTracking, Math.min(rawTracking, maxTracking));
    totalWidth = naturalAdv + trackingPx * (nChars - 1);

    if (totalWidth < inkWidthPx) {
      if (alignment === 'center') {
        offsetX = leftX + (inkWidthPx - totalWidth) / 2.0;
      } else {
        offsetX = leftX;
      }
      clipped = false;
    } else {
      offsetX = leftX;
      clipped = totalWidth > (inkWidthPx + boxMarginPx);
    }
  }

  return {
    usable: true,
    status: 'OK',
    wordId,
    text,
    fontFamily,
    fontPx,
    fontStr,
    trackingPx,
    offsetX,
    baselineY,
    totalWidth,
    inkWidthPx,
    clipped,
  };
}

/**
 * Renders word text on a Canvas 2D context.
 * Supports both native ctx.letterSpacing and glyph-by-glyph placement fallback.
 */
function renderWordText(ctx, layout, color = '#232323', forceFallback = false) {
  if (!layout || !layout.usable) return;
  ctx.save();
  ctx.font = layout.fontStr;
  ctx.textBaseline = 'alphabetic';
  ctx.fillStyle = color;

  const supportsNative = !forceFallback && ('letterSpacing' in ctx && typeof ctx.letterSpacing === 'string');
  if (supportsNative) {
    ctx.letterSpacing = `${layout.trackingPx}px`;
    ctx.fillText(layout.text, layout.offsetX, layout.baselineY);
  } else {
    let curX = layout.offsetX;
    for (let i = 0; i < layout.text.length; i++) {
      const ch = layout.text[i];
      ctx.fillText(ch, curX, layout.baselineY);
      const chAdv = ctx.measureText ? ctx.measureText(ch).width : 0;
      curX += chAdv + layout.trackingPx;
    }
  }
  ctx.restore();
}

/**
 * Typography metrics manager keyed by (family, loaded flag).
 * Invalidates on loadingdone event.
 */
class TypographyMetricsManager {
  constructor(measure) {
    this.measure = measure;
    // Map key: `${family}:${isLoaded}` -> ratio
    this.metricsCache = new Map();
    this.layoutCache = new Map();
  }

  clear() {
    this.metricsCache.clear();
    this.layoutCache.clear();
  }

  getRatio(fontFamily, isLoaded = false, refPx = 200) {
    const key = `${fontFamily}:${isLoaded ? 1 : 0}:${refPx}`;
    if (this.metricsCache.has(key)) {
      return this.metricsCache.get(key);
    }
    const result = getFontScaleRatio(fontFamily, this.measure, refPx);
    this.metricsCache.set(key, result);
    return result;
  }

  async loadFontAndGetRatio(fontFamily, fontFaceSet = null, refPx = 200) {
    let isLoaded = false;
    if (fontFaceSet && typeof fontFaceSet.load === 'function') {
      try {
        const loaded = await fontFaceSet.load(`${refPx}px "${fontFamily}"`);
        isLoaded = loaded && loaded.length > 0;
      } catch (e) {
        isLoaded = false;
      }
    }
    return this.getRatio(fontFamily, isLoaded, refPx);
  }
}

/**
 * Hotkey T validator.
 * T must be ignored when active element or event target is editable,
 * when modifier keys are pressed, or when IME is composing.
 */
function shouldHandleHotkeyT(event, activeElement = null) {
  if (!event) return false;
  if (event.isComposing || event.keyCode === 229) return false;
  if (event.ctrlKey || event.metaKey || event.altKey) return false;
  if (event.repeat) return false;

  const isEditable = (el) => {
    if (!el) return false;
    const tag = el.tagName ? el.tagName.toUpperCase() : '';
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return true;
    if (el.isContentEditable === true) return true;
    if (el.getAttribute && (el.getAttribute('role') === 'textbox' || el.getAttribute('contenteditable') === 'true')) {
      return true;
    }
    return false;
  };

  if (isEditable(event.target)) return false;
  if (isEditable(activeElement)) return false;

  return event.key === 't' || event.key === 'T';
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = {
    getFontScaleRatio,
    computeWordLayout,
    renderWordText,
    TypographyMetricsManager,
    shouldHandleHotkeyT,
  };
}
if (typeof window !== 'undefined') {
  window.AirwriteTypography = {
    getFontScaleRatio,
    computeWordLayout,
    renderWordText,
    TypographyMetricsManager,
    shouldHandleHotkeyT,
  };
}
