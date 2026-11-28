/* airwrite/wizard.js - Server-driven Calibration Wizard Controller */
(function(globalScope) {
  'use strict';

  const FALLBACK_HINTS = {
    STATE_UNAVAILABLE: 'Local server or calibration state is unavailable or timed out. Ensure run_localhost_web.bat is running and reconnect.',
    PREVIEW_NO_FRAME: 'Waiting for the first camera frame before live preview can appear.',
  };

  function escapeHtml(text) {
    return String(text ?? '')
      .replaceAll('&', '&amp;')
      .replaceAll('<', '&lt;')
      .replaceAll('>', '&gt;')
      .replaceAll('"', '&quot;')
      .replaceAll("'", '&#39;');
  }

  class CalibrationWizardController {
    constructor(opts = {}) {
      this.mountEl = opts.mountEl || (typeof document !== 'undefined' ? document.getElementById(opts.containerId || 'calibrationMount') : null);
      this.previewImgEl = opts.previewImgEl || null;
      this.overlayCanvasEl = opts.overlayCanvasEl || null;
      this.placeholderEl = opts.placeholderEl || null;
      this.fpsEl = opts.fpsEl || null;
      this.frameAgeEl = opts.frameAgeEl || null;
      this.statusEl = opts.statusEl || null;
      this.client = opts.client || 'browser';
      this.profileId = opts.profileId ?? null;
      this.fetchImpl = opts.fetchImpl || (typeof fetch === 'function' ? fetch.bind(globalScope) : null);
      this.setTimeoutFn = opts.setTimeoutFn || setTimeout;
      this.clearTimeoutFn = opts.clearTimeoutFn || clearTimeout;
      this.nowFn = opts.nowFn || (() => Date.now());
      this.requestTimeoutMs = opts.requestTimeoutMs ?? 5000;
      this.noImageTimeoutMs = opts.noImageTimeoutMs ?? 5000;
      this.onStateUpdated = opts.onStateUpdated || null;
      this.onBackToBoard = opts.onBackToBoard || null;

      this.busy = false;
      this.localError = null;
      this._errorForCalState = null;
      this.lastCalState = null;
      this._lastStructureSig = null;
      this.codeHints = Object.assign({}, FALLBACK_HINTS);
      this._previewBusy = false;
      this._lastPreviewAt = 0;
      this._lastImageAt = 0;
      this._waitingPreviewSince = 0;
      this._boundClick = false;
      this._attachHandlers();
    }

    async exitToBoard() {
      const st = this.lastCalState?.state;
      if (st === 'RUNNING' || st === 'PAUSED' || st === 'STARTING_CAMERA' || st === 'WAITING_FIRST_FRAME') {
        await this.sendAction('cancel');
      }
      if (typeof this.onBackToBoard === 'function') {
        this.onBackToBoard();
      }
    }

    _attachHandlers() {
      if (!this.mountEl || this._boundClick) return;
      if (typeof this.mountEl.addEventListener === 'function') {
        this.mountEl.addEventListener('click', (event) => {
          const btn = event.target?.closest ? event.target.closest('button') : event.target;
          if (!btn || btn.disabled) return;
          if (btn.id === 'wizardPrimaryBtn') {
            const action = btn.dataset?.action || (this.lastCalState?.primary_action?.action === 'apply' ? 'apply_calibration' : this.lastCalState?.primary_action?.action) || 'begin';
            this.sendAction(action);
          } else if (btn.id === 'wizardPauseBtn') {
            this.sendAction('pause');
          } else if (btn.id === 'wizardRestartBtn') {
            this.sendAction('retry');
          } else if (btn.id === 'wizardBackBtn') {
            this.sendAction('back');
          } else if (btn.id === 'wizardCancelBtn') {
            this.sendAction('cancel');
          } else if (btn.id === 'wizardBackToBoardBtn') {
            this.exitToBoard();
          }
        });
        this._boundClick = true;
      }
    }

    resolveHint(code, fallbackHint = null) {
      if (fallbackHint) return fallbackHint;
      return this.codeHints[code] || FALLBACK_HINTS[code] || FALLBACK_HINTS.STATE_UNAVAILABLE;
    }

    async sendAction(action) {
      if (!this.fetchImpl) return null;
      if (this.busy && action !== 'cancel') return null;
      this.busy = true;
      this.localError = null;
      this._errorForCalState = null;
      this._renderMount();

      const controller = typeof AbortController === 'function' ? new AbortController() : null;
      let timerId = null;
      let timedOut = false;

      const timeoutPromise = new Promise((_, reject) => {
        timerId = this.setTimeoutFn(() => {
          timedOut = true;
          if (controller) {
            try { controller.abort(); } catch (_) {}
          }
          reject(new Error('STATE_UNAVAILABLE: Request timed out waiting for local server.'));
        }, this.requestTimeoutMs);
      });

      const isCommandRoute = action === 'apply_calibration' || action === 'save_calibration';
      const endpoint = isCommandRoute ? '/api/command' : '/api/calibration/command';
      const bodyPayload = { action, client: this.client };
      if (isCommandRoute && this.profileId) {
        bodyPayload.profile_id = this.profileId;
      }

      try {
        const reqPromise = this.fetchImpl(endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-Airwrite': '1' },
          body: JSON.stringify(bodyPayload),
          signal: controller ? controller.signal : undefined,
        });
        const response = await Promise.race([reqPromise, timeoutPromise]);
        const data = await response.json();
        if (!response.ok || data.ok === false) {
          const code = data.code || (response.status === 423 ? 'GATE_LOCKED' : 'STATE_UNAVAILABLE');
          this.localError = { code, hint: this.resolveHint(code, data.error || data.hint) };
          this._errorForCalState = this.lastCalState?.state || 'COMPLETE';
          return null;
        }
        this.localError = null;
        this._errorForCalState = null;
        if (data.calibration) {
          this.updateFromState(data.calibration, null);
        }
        if (typeof this.onStateUpdated === 'function') {
          await this.onStateUpdated(data);
        }
        return data;
      } catch (err) {
        const code = 'STATE_UNAVAILABLE';
        const hint = timedOut
          ? this.resolveHint(code)
          : this.resolveHint(code, err?.message || null);
        this.localError = { code, hint };
        this._errorForCalState = this.lastCalState?.state || 'COMPLETE';
        return null;
      } finally {
        if (timerId !== null) this.clearTimeoutFn(timerId);
        this.busy = false;
        this._renderMount();
      }
    }

    updateFromState(calState, appState = null) {
      if (!calState) return;
      if (appState?.profile?.id) {
        this.profileId = appState.profile.id;
      }
      if (calState.code_hints && typeof calState.code_hints === 'object') {
        Object.assign(this.codeHints, calState.code_hints);
      }
      if (this.localError && calState.state && this._errorForCalState && calState.state !== this._errorForCalState) {
        this.localError = null;
        this._errorForCalState = null;
      }
      this.lastCalState = calState;
      this._renderMount();
      if (appState) {
        this.renderPreview(appState, calState);
      }
    }

    renderPreview(appState, calState) {
      const preview = appState?.preview || {};
      const status = preview.status || 'OFF';
      const now = this.nowFn();
      const fps = appState?.fps;
      const age = preview.frame_age_ms;

      if (this.fpsEl) this.fpsEl.textContent = appState?.enabled && typeof fps === 'number' ? fps.toFixed(1) : '—';
      if (this.frameAgeEl) this.frameAgeEl.textContent = appState?.enabled && typeof age === 'number' ? String(age) : '—';
      if (this.statusEl) this.statusEl.textContent = status;

      const err = calState?.error || this.localError;
      if (this.previewImgEl && this.placeholderEl) {
        if (status === 'READY' && appState?.enabled) {
          this._waitingPreviewSince = 0;
          if (!this._previewBusy && (now - this._lastPreviewAt >= 125)) {
            this._previewBusy = true;
            this._lastPreviewAt = now;
            this.previewImgEl.onload = () => {
              this._previewBusy = false;
              this._lastImageAt = this.nowFn();
              this.previewImgEl.hidden = false;
              this.placeholderEl.hidden = true;
            };
            this.previewImgEl.onerror = () => {
              this._previewBusy = false;
              this.previewImgEl.hidden = true;
              this.placeholderEl.hidden = false;
              this._setPlaceholderMessage('PREVIEW_NO_FRAME', this.resolveHint('PREVIEW_NO_FRAME'));
            };
            this.previewImgEl.src = `/api/preview.jpg?r=${preview.revision || 0}&t=${now}`;
          }
          if (this._lastImageAt > 0 && (now - this._lastImageAt > this.noImageTimeoutMs)) {
            this.previewImgEl.hidden = true;
            this.placeholderEl.hidden = false;
            this._setPlaceholderMessage('PREVIEW_NO_FRAME', this.resolveHint('PREVIEW_NO_FRAME'));
          }
        } else {
          this.previewImgEl.hidden = true;
          this.placeholderEl.hidden = false;
          if (status === 'WAITING_FIRST_FRAME' || status === 'STARTING_CAMERA') {
            if (!this._waitingPreviewSince) this._waitingPreviewSince = now;
            const code = err?.code || 'PREVIEW_NO_FRAME';
            const hint = err?.hint || this.resolveHint('PREVIEW_NO_FRAME');
            this._setPlaceholderMessage(`${status} (${code})`, hint);
          } else if (err) {
            this._setPlaceholderMessage(err.code, err.hint);
          } else {
            this._setPlaceholderMessage('Camera off', 'Press Start Calibration to open the camera preview.');
          }
        }
      }

      this._drawOverlay(calState?.overlay);
    }

    _setPlaceholderMessage(codeOrTitle, hint) {
      if (!this.placeholderEl) return;
      const titleEl = this.placeholderEl.querySelector ? this.placeholderEl.querySelector('[data-role="preview-code"]') : null;
      const hintEl = this.placeholderEl.querySelector ? this.placeholderEl.querySelector('[data-role="preview-hint"]') : null;
      if (titleEl) titleEl.textContent = codeOrTitle || '';
      if (hintEl) hintEl.textContent = hint || '';
      if (!titleEl && !hintEl) {
        this.placeholderEl.textContent = `${codeOrTitle}: ${hint}`;
      }
    }

    _drawOverlay(overlay) {
      const canvas = this.overlayCanvasEl;
      if (!canvas || typeof canvas.getContext !== 'function' || !overlay) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      const w = canvas.width || 480;
      const h = canvas.height || 360;
      ctx.clearRect(0, 0, w, h);

      const targets = Array.isArray(overlay.targets) ? overlay.targets : [];
      for (const box of targets) {
        ctx.save();
        ctx.strokeStyle = '#3e9463';
        ctx.lineWidth = 2;
        ctx.strokeRect(box.x0 * w, box.y0 * h, (box.x1 - box.x0) * w, (box.y1 - box.y0) * h);
        ctx.restore();
      }
      const reach = overlay.trace_box || overlay.reach_box;
      if (Array.isArray(reach) && reach.length === 4) {
        ctx.save();
        ctx.setLineDash([5, 5]);
        ctx.strokeStyle = '#285f4e';
        ctx.lineWidth = 1.5;
        ctx.strokeRect(reach[0] * w, reach[1] * h, (reach[2] - reach[0]) * w, (reach[3] - reach[1]) * h);
        ctx.restore();
      }
      if (Array.isArray(overlay.tip_xy) && overlay.tip_xy.length === 2) {
        ctx.save();
        ctx.fillStyle = overlay.finger_overlay?.active_color || '#4bb65f';
        ctx.beginPath();
        ctx.arc(overlay.tip_xy[0] * w, overlay.tip_xy[1] * h, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
      if (overlay.finger_overlay && globalScope.AirwriteStudioUI && typeof globalScope.AirwriteStudioUI.drawFingerOverlayCanvas === 'function' && typeof ctx.moveTo === 'function') {
        globalScope.AirwriteStudioUI.drawFingerOverlayCanvas(canvas, overlay.finger_overlay, { clear: false });
      }
    }

    _renderMount() {
      if (!this.mountEl) return;
      const cal = this.lastCalState || {
        state: 'IDLE',
        steps: [
          { id: 'ACQUIRE', label: '1. Hand in guide', status: 'pending' },
          { id: 'HOLD', label: '2. Hold steady (jitter)', status: 'pending' },
          { id: 'REACH', label: '3. Trace writing area', status: 'pending' },
        ],
        primary_action: { action: 'begin', label: 'Start Calibration', enabled: true },
        available_actions: ['begin', 'cancel'],
        live: {},
      };
      const st = cal.state || 'IDLE';
      const gate = cal.gate || {};
      const live = cal.live || {};
      const err = this.localError || (st === 'FAILED' ? cal.error : null);
      const primary = cal.primary_action || { action: 'begin', label: 'Start Calibration', enabled: true };
      const actions = Array.isArray(cal.available_actions) ? cal.available_actions : ['cancel'];

      let primaryLabel = primary.label || 'Start Calibration';
      let primaryDisabled = this.busy || !primary.enabled;
      let primaryAction = primary.action === 'apply' ? 'apply_calibration' : (primary.action || 'begin');
      const isPendingCamera = st === 'STARTING_CAMERA' || st === 'WAITING_FIRST_FRAME';
      if (st === 'PAUSED') {
        primaryLabel = primary.label || 'Resume Calibration';
        primaryAction = primary.action || 'resume';
        primaryDisabled = this.busy;
      } else if (isPendingCamera) {
        const sec = typeof cal.remaining_timeout_s === 'number' ? cal.remaining_timeout_s.toFixed(1) : (typeof cal.countdown_s === 'number' ? cal.countdown_s.toFixed(1) : '5.0');
        primaryLabel = `${st === 'STARTING_CAMERA' ? 'Starting camera...' : 'Waiting for frame...'} (${sec}s)`;
        primaryDisabled = true;
      } else if (err && st !== 'COMPLETE') {
        primaryLabel = 'Retry';
        primaryAction = 'retry';
        primaryDisabled = this.busy;
      }

      const visPct = typeof live.visible_pct === 'number' ? live.visible_pct : 0;
      const jitterText = typeof live.jitter === 'number' ? live.jitter.toFixed(5) : 'NOT MEASURED';
      const palmText = typeof live.palm_scale === 'number' && live.palm_scale > 0 ? live.palm_scale.toFixed(3) : '—';
      const brightText = typeof live.brightness === 'number' ? live.brightness.toFixed(1) : '—';

      const showPause = actions.includes('pause') && st === 'RUNNING';
      const showRestart = actions.includes('retry') && st === 'PAUSED';
      const showBack = actions.includes('back');
      const instrText = cal.instruction || gate.reason || 'Press Start Calibration to begin.';

      const structureSig = JSON.stringify({
        st,
        step: cal.step || null,
        steps: cal.steps || [],
        primaryLabel: isPendingCamera ? 'PENDING_CAM' : primaryLabel,
        primaryDisabled,
        primaryAction,
        showPause,
        showRestart,
        showBack,
        stale: !!gate.stale,
        instrText,
        result: cal.result || null,
        err: err ? [err.code, err.hint] : null,
      });

      // Avoid tearing down DOM buttons every 50ms when only live telemetry or countdown ticks change
      if (structureSig === this._lastStructureSig && typeof this.mountEl.querySelector === 'function') {
        const primaryEl = this.mountEl.querySelector('#wizardPrimaryBtn');
        if (primaryEl) {
          if (isPendingCamera) {
            primaryEl.innerHTML = `<span class="wizard-spinner" aria-hidden="true"></span> ${escapeHtml(primaryLabel)}`;
          }
          const visEl = this.mountEl.querySelector('[data-live="vis"]');
          if (visEl) visEl.textContent = `${visPct.toFixed(0)}%`;
          const brightEl = this.mountEl.querySelector('[data-live="bright"]');
          if (brightEl) brightEl.textContent = brightText;
          const jitterEl = this.mountEl.querySelector('[data-live="jitter"]');
          if (jitterEl) jitterEl.textContent = jitterText;
          const palmEl = this.mountEl.querySelector('[data-live="palm"]');
          if (palmEl) palmEl.textContent = palmText;
          const barEl = this.mountEl.querySelector('[data-live="quality-bar"]');
          if (barEl) barEl.style.width = `${Math.max(0, Math.min(100, visPct))}%`;
          const cdHoldEl = this.mountEl.querySelector('[data-live="hold-countdown"]');
          if (cdHoldEl) cdHoldEl.textContent = `${Number(cal.countdown_s || 0).toFixed(1)}s`;
          const cdSamplesEl = this.mountEl.querySelector('[data-live="hold-samples"]');
          if (cdSamplesEl) cdSamplesEl.textContent = `(${live.sample_count || 0}/${live.target_samples || 60} samples)`;
          const cdWaitEl = this.mountEl.querySelector('[data-live="wait-timeout"]');
          if (cdWaitEl) cdWaitEl.textContent = `${Number(cal.remaining_timeout_s ?? cal.countdown_s ?? 5.0).toFixed(1)}s`;
          return;
        }
      }

      const stepsHtml = (Array.isArray(cal.steps) ? cal.steps : []).map((step) => {
        const cls = step.status === 'active' ? 'active' : step.status === 'paused' ? 'paused' : step.status === 'done' ? 'done' : '';
        return `<span class="wizard-step ${cls}" data-step="${escapeHtml(step.id)}">${escapeHtml(step.label)}</span>`;
      }).join('');

      const countdownHtml = (st === 'RUNNING' && cal.step === 'HOLD')
        ? `<div class="wizard-countdown">Hold countdown: <strong data-live="hold-countdown">${Number(cal.countdown_s || 0).toFixed(1)}s</strong> <span data-live="hold-samples">(${live.sample_count || 0}/${live.target_samples || 60} samples)</span></div>`
        : st === 'PAUSED'
        ? `<div class="wizard-countdown">Calibration paused at step <strong>${escapeHtml(cal.step || 'ACQUIRE')}</strong> — preview remains live.</div>`
        : isPendingCamera
        ? `<div class="wizard-countdown"><span class="wizard-spinner" aria-hidden="true"></span> Timeout counter: <strong data-live="wait-timeout">${Number(cal.remaining_timeout_s ?? cal.countdown_s ?? 5.0).toFixed(1)}s</strong></div>`
        : '';

      const errorHtml = err
        ? `<div class="wizard-error-box" role="alert"><strong>${escapeHtml(err.code)}</strong>: <span>${escapeHtml(err.hint)}</span></div>`
        : '';

      const inlineApplyErrorHtml = (err && (primaryAction === 'apply_calibration' || primaryAction === 'apply' || st === 'COMPLETE'))
        ? `<span id="wizardApplyError" class="wizard-apply-error" role="alert">${escapeHtml(err.code)}: ${escapeHtml(err.hint)}</span>`
        : '';

      const resultHtml = (st === 'COMPLETE' && cal.result)
        ? `<div class="wizard-result-box">
             <div><strong>RMS jitter:</strong> ${Number(cal.result.rms_jitter).toFixed(5)}</div>
             <div><strong>Reach box:</strong> [${cal.result.reach_box.map((v) => Number(v).toFixed(2)).join(', ')}]</div>
             <div><strong>Min cutoff:</strong> ${Number(cal.result.min_cutoff).toFixed(2)} Hz</div>
           </div>`
        : '';

      this.mountEl.innerHTML = `
        <div class="wizard-shell" data-cal-state="${escapeHtml(st)}">
          <div class="wizard-header">
            <div class="wizard-steps">${stepsHtml}</div>
            <div class="wizard-status-badge tag">${st === 'PAUSED' ? 'Paused' : gate.stale ? 'Calibration Stale' : 'Basic Calibration'}</div>
          </div>
          <div class="wizard-scope-note">Calibration is optional — writing board is unlocked with safe defaults. (Full short calibration (S0 to S6) is not available yet.)</div>
          <div class="wizard-instruction">
            <strong>${escapeHtml(instrText)}</strong>
          </div>
          ${countdownHtml}
          ${errorHtml}
          ${resultHtml}
          <div class="wizard-quality-wrap">
            <div class="wizard-quality-head">
              <span>Tracking visibility: <strong data-live="vis">${visPct.toFixed(0)}%</strong></span>
              <span>Brightness: <strong data-live="bright">${brightText}</strong></span>
              <span>Jitter: <strong data-live="jitter">${jitterText}</strong></span>
              <span>Palm scale: <strong data-live="palm">${palmText}</strong></span>
            </div>
            <div class="wizard-quality-track"><div class="wizard-quality-fill" data-live="quality-bar" style="width:${Math.max(0, Math.min(100, visPct))}%"></div></div>
          </div>
          <div class="wizard-controls">
            <button id="wizardPrimaryBtn" type="button" class="primary" data-action="${escapeHtml(primaryAction)}" ${primaryDisabled ? 'disabled' : ''}>${isPendingCamera ? '<span class="wizard-spinner" aria-hidden="true"></span> ' : ''}${escapeHtml(primaryLabel)}</button>
            ${inlineApplyErrorHtml}
            ${showPause ? `<button id="wizardPauseBtn" type="button" ${this.busy ? 'disabled' : ''}>Pause Calibration</button>` : ''}
            ${showRestart ? `<button id="wizardRestartBtn" type="button" class="quiet" ${this.busy ? 'disabled' : ''}>Restart Step 1</button>` : ''}
            ${showBack ? `<button id="wizardBackBtn" type="button" ${this.busy ? 'disabled' : ''}>Back</button>` : ''}
            <button id="wizardCancelBtn" type="button" class="quiet">Cancel</button>
            <button id="wizardBackToBoardBtn" type="button" class="quiet">Back to Board</button>
          </div>
        </div>
      `;
      this._lastStructureSig = structureSig;

      // Fallback direct onclick handlers ONLY when container lacks DOM addEventListener
      if (!this._boundClick && typeof this.mountEl.querySelector === 'function') {
        const pBtn = this.mountEl.querySelector('#wizardPrimaryBtn');
        if (pBtn) pBtn.onclick = () => { if (!pBtn.disabled) this.sendAction(primaryAction); };
        const pauseBtn = this.mountEl.querySelector('#wizardPauseBtn');
        if (pauseBtn) pauseBtn.onclick = () => { if (!pauseBtn.disabled) this.sendAction('pause'); };
        const restartBtn = this.mountEl.querySelector('#wizardRestartBtn');
        if (restartBtn) restartBtn.onclick = () => { if (!restartBtn.disabled) this.sendAction('retry'); };
        const bBtn = this.mountEl.querySelector('#wizardBackBtn');
        if (bBtn) bBtn.onclick = () => { if (!bBtn.disabled) this.sendAction('back'); };
        const cBtn = this.mountEl.querySelector('#wizardCancelBtn');
        if (cBtn) cBtn.onclick = () => this.sendAction('cancel');
        const btBtn = this.mountEl.querySelector('#wizardBackToBoardBtn');
        if (btBtn) btBtn.onclick = () => this.exitToBoard();
      }
    }
  }

  class CalibrationWizardUI {
    constructor(containerId, opts = {}) {
      this.controller = new CalibrationWizardController({ containerId, ...opts });
    }
    render(state) {
      this.controller.updateFromState(state?.calibration, state);
    }
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = { CalibrationWizardController, CalibrationWizardUI, FALLBACK_HINTS };
  }
  if (typeof window !== 'undefined') {
    window.CalibrationWizardController = CalibrationWizardController;
    window.CalibrationWizardUI = CalibrationWizardUI;
  }
})(typeof window !== 'undefined' ? window : globalThis);
