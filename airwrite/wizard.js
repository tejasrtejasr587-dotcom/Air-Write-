/* airwrite/wizard.js - Calibration Wizard Module */
(function(window) {
  'use strict';

  class CalibrationWizardUI {
    constructor(containerId) {
      this.container = document.getElementById(containerId);
      this.active = false;
      this.step = null;
    }

    render(state) {
      if (!this.container) return;
      const gate = state?.gate || {};
      const calStep = state?.calibration_step || 'S0';
      this.container.innerHTML = `
        <div class="wizard-shell">
          <div class="wizard-header">
            <div class="wizard-steps">
              <span class="wizard-step ${calStep === 'S0' ? 'active' : ''}">S0 Pose</span>
              <span class="wizard-step ${calStep === 'S1' ? 'active' : ''}">S1 Jitter</span>
              <span class="wizard-step ${calStep === 'S2' ? 'active' : ''}">S2 Reach</span>
              <span class="wizard-step ${calStep === 'S3' ? 'active' : ''}">S3 Speed</span>
              <span class="wizard-step ${calStep === 'S4' ? 'active' : ''}">S4 Trigger</span>
              <span class="wizard-step ${calStep === 'S5' ? 'active' : ''}">S5 Eraser</span>
              <span class="wizard-step ${calStep === 'S6' ? 'active' : ''}">S6 Test</span>
            </div>
            <div class="wizard-status-badge tag">${gate.stale ? 'Calibration Stale' : 'Short Calibration'}</div>
          </div>
          <div class="wizard-instruction">
            <strong>${gate.reason || 'Bring your hand into camera view to calibrate.'}</strong>
          </div>
          <div class="wizard-controls">
            <button id="wizardActionBtn" class="primary">${gate.next_action?.label || 'Start Calibration'}</button>
            <button id="wizardCancelBtn" class="quiet">Cancel</button>
          </div>
        </div>
      `;
    }
  }

  window.CalibrationWizardUI = CalibrationWizardUI;
})(window);
