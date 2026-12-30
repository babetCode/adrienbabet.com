// The demo's HTML. app.mjs fills it in and responds to its controls.
export default `
<div class="app">
  <header class="topbar">
    <h1>Phone pose</h1>
    <div class="connect">
      <button type="button" class="btn primary" id="btn-connect">Connect phone</button>
      <button type="button" class="btn" id="btn-pause" hidden>Pause</button>
      <button type="button" class="btn" id="btn-demo" aria-pressed="false">Demo</button>
    </div>
    <div class="status" id="status" role="status" aria-live="polite">
      <span class="status-icon" id="status-icon" aria-hidden="true">○</span>
      <span id="status-text">Starting…</span>
    </div>
    <div class="top-right">
      <button type="button" class="btn" id="btn-plots" aria-pressed="false" aria-controls="plots">Show plots</button>
      <button type="button" class="btn quiet" id="btn-help">Setup help</button>
    </div>
  </header>

  <div class="stage">
    <div class="viewport" id="viewport">
      <canvas id="scene" tabindex="0" aria-label="3D view of the phone. Drag to orbit, right-drag to pan, scroll to zoom, double-click to reset the view."></canvas>
      <div class="scene-fallback" id="scene-fallback" hidden>
        <p>The 3D view needs the three.js library from the internet, and it couldn't be loaded. Everything else on this page still works. Check the connection and reload.</p>
      </div>
      <div class="hud" aria-label="Current estimate">
        <div class="readouts">
          <div class="read"><span class="read-label"><i style="--c:var(--axis-x)"></i>Pitch</span><span class="read-val" id="r-pitch">—</span></div>
          <div class="read"><span class="read-label"><i style="--c:var(--axis-y)"></i>Roll</span><span class="read-val" id="r-roll">—</span></div>
          <div class="read"><span class="read-label"><i style="--c:var(--axis-z)"></i>Yaw</span><span class="read-val" id="r-yaw">—</span></div>
        </div>
        <div class="readouts pos">
          <div class="read"><span class="read-label">x, cm</span><span class="read-val" id="r-px">—</span></div>
          <div class="read"><span class="read-label">y, cm</span><span class="read-val" id="r-py">—</span></div>
          <div class="read"><span class="read-label">z, cm</span><span class="read-val" id="r-pz">—</span></div>
        </div>
        <div class="chips">
          <span class="chip" id="chip-motion">Waiting</span>
          <span class="chip" id="chip-filter"></span>
          <span class="chip" id="chip-heading" hidden></span>
          <span class="chip" id="chip-err" hidden></span>
        </div>
      </div>
      <div class="view-actions">
        <button type="button" class="btn small" id="btn-zero" title="Turn the view so the phone faces into the screen">Zero heading</button>
        <button type="button" class="btn small" id="btn-recenter">Re-center</button>
        <button type="button" class="btn small" id="btn-view">Reset view</button>
      </div>
      <section class="card" id="card-start" hidden>
        <h2>Hold a phone, see it here</h2>
        <p>This demo follows your phone in 3D from its motion sensors alone. The free app <a href="https://www.tszheichoi.com/sensorlogger" target="_blank" rel="noopener">Sensor Logger</a>, for iPhone and Android, streams them straight to this page.</p>
        <p class="small-screen">Open this page on a computer or tablet. The phone only streams while Sensor Logger is on its screen.</p>
        <div class="btn-row">
          <button type="button" class="btn primary" id="card-connect">Connect phone</button>
          <button type="button" class="btn" id="card-demo">Try a simulated phone</button>
        </div>
      </section>
      <section class="card" id="card-pair" hidden>
        <h2>Scan with your phone</h2>
        <div class="pair">
          <div class="qr" id="qr-box"><canvas id="qr" width="0" height="0" role="img" aria-label="QR code that connects Sensor Logger to this page"></canvas></div>
          <ol>
            <li>Install <a href="https://www.tszheichoi.com/sensorlogger" target="_blank" rel="noopener">Sensor Logger</a> on the phone.</li>
            <li>Point the phone's camera at the code. Or, in the app, open <b>About &gt; Sandbox &gt; Scan QR Code</b>.</li>
            <li>Keep the Sandbox screen open while you play.</li>
          </ol>
        </div>
        <p class="pair-status" id="pair-status" role="status"></p>
        <div class="btn-row">
          <button type="button" class="btn" id="pair-cancel">Cancel</button>
        </div>
      </section>
      <div class="notices" id="notices" aria-live="polite"></div>
    </div>

    <section class="plots" id="plots" hidden aria-label="Live sensor plots">
      <div class="plots-bar">
        <h2>Sensor streams</h2>
        <fieldset class="field inline">
          <legend class="visually-hidden">Time window</legend>
          <div class="seg four" id="seg-win"></div>
        </fieldset>
        <label class="switch"><input type="checkbox" id="opt-calibrated">Calibrated values</label>
        <label class="switch"><input type="checkbox" id="opt-deg">Gyro in °/s</label>
        <button type="button" class="btn small" id="btn-plot-pause" aria-pressed="false">Pause</button>
      </div>
      <div class="plots-grid" id="plots-grid"></div>
    </section>
  </div>

  <aside class="rail" aria-label="Settings">
    <section class="panel">
      <h2>Sensor fusion</h2>
      <fieldset class="field">
        <legend class="field-label">Sensors</legend>
        <div class="seg">
          <label><input type="radio" name="mode" value="6axis"><span class="opt"><b>6-axis</b><small>Accelerometer and gyro</small></span></label>
          <label><input type="radio" name="mode" value="9axis"><span class="opt"><b>9-axis</b><small>Adds the magnetometer</small></span></label>
        </div>
      </fieldset>
      <fieldset class="field">
        <legend class="field-label">Filter</legend>
        <div class="seg" id="seg-filter"></div>
      </fieldset>
      <p class="filter-desc" id="filter-desc"></p>
      <div class="btn-row"><button type="button" class="btn small" id="btn-restart" title="Re-initialize the orientation from the current accelerometer and magnetometer readings">Restart filter</button></div>
    </section>

    <details class="panel" open>
      <summary><h2>Tuning</h2><span class="summary-meta" id="tuning-name"></span></summary>
      <div class="params" id="params-filter"></div>
      <div class="btn-row"><button type="button" class="btn small" id="btn-reset-filter">Reset to defaults</button></div>
    </details>

    <details class="panel" open>
      <summary><h2>Calibration</h2></summary>
      <div class="calib-rows" id="calib-rows"></div>
      <div class="btn-row">
        <button type="button" class="btn primary" id="btn-calibrate">Auto-calibrate</button>
        <button type="button" class="btn small" id="btn-calib-clear">Clear calibration</button>
      </div>
      <p class="sub-h">While you use it</p>
      <div class="params" id="params-calibration"></div>
    </details>

    <details class="panel">
      <summary><h2>Position</h2></summary>
      <div class="params" id="params-position"></div>
      <div class="btn-row"><button type="button" class="btn small" id="btn-reset-position">Reset to defaults</button></div>
    </details>

    <details class="panel">
      <summary><h2>View</h2></summary>
      <div class="view-opts">
        <label class="switch"><input type="checkbox" data-view="axes">Phone axes</label>
        <label class="switch"><input type="checkbox" data-view="trail">Motion trail</label>
        <label class="switch"><input type="checkbox" data-view="ghost">Reference phone (demo truth, or the phone's own estimate)</label>
        <label class="switch"><input type="checkbox" data-view="compass">Compass floor</label>
        <label class="switch"><input type="checkbox" data-view="follow">Camera follows the phone</label>
        <div class="param">
          <div class="param-head"><label for="opt-smooth">Display smoothing</label><input class="num" id="opt-smooth-num" type="number" min="0" max="300" step="5" aria-label="Display smoothing in milliseconds"><span class="unit">ms</span></div>
          <input type="range" id="opt-smooth" min="0" max="300" step="5">
          <p class="help">Eases the model between updates. 0 shows each estimate as it arrives.</p>
        </div>
      </div>
    </details>

    <section class="panel">
      <h2>Filter health</h2>
      <dl class="stats">
        <dt>Sample rates</dt><dd id="s-rates">—</dd>
        <dt>Round trip</dt><dd id="s-rtt">—</dd>
        <dt>Late samples</dt><dd id="s-late">—</dd>
        <dt>Filter time</dt><dd id="s-us">—</dd>
        <dt>Gyro bias</dt><dd id="s-bias">—</dd>
      </dl>
    </section>
  </aside>
</div>

<dialog id="dlg-calib" aria-labelledby="calib-title">
  <div class="dlg-head"><h2 id="calib-title">Calibrate the sensors</h2><button type="button" class="icon-btn" id="calib-x" aria-label="Close">✕</button></div>
  <div class="dlg-body">
    <p>A real phone buzzes when each step is done.</p>
    <ol class="steps">
      <li class="step" id="step-imu" data-state="active">
        <div class="step-num" aria-hidden="true">1</div>
        <div>
          <h3>Keep it still</h3>
          <p>Lay the phone flat on a table and don't touch it for 3 seconds. This measures the gyro offset and the size of gravity.</p>
          <div class="meter" role="progressbar" aria-label="Still measurement" aria-valuemin="0" aria-valuemax="100" id="m-imu"><div class="meter-fill"></div></div>
          <p class="step-msg" id="msg-imu"></p>
          <dl class="results" id="res-imu"></dl>
        </div>
      </li>
      <li class="step" id="step-mag" data-state="idle">
        <div class="step-num" aria-hidden="true">2</div>
        <div>
          <h3>Turn it every way</h3>
          <p>Pick the phone up and slowly turn it through every orientation for about 15 seconds: flip it over, roll it, spin it. Stay away from laptops, magnets and metal. This measures the magnetometer's offset, for 9-axis.</p>
          <div class="meter" role="progressbar" aria-label="Magnetometer coverage" aria-valuemin="0" aria-valuemax="100" id="m-mag"><div class="meter-fill"></div></div>
          <p class="step-msg" id="msg-mag"></p>
          <dl class="results" id="res-mag"></dl>
        </div>
      </li>
    </ol>
  </div>
  <div class="dlg-foot">
    <button type="button" class="btn" id="calib-cancel">Cancel</button>
    <button type="button" class="btn" id="calib-skip">Magnetometer only</button>
    <button type="button" class="btn primary" id="calib-next">Start</button>
  </div>
</dialog>

<dialog id="dlg-help" aria-labelledby="help-title">
  <div class="dlg-head"><h2 id="help-title">Connect Sensor Logger</h2><button type="button" class="icon-btn" id="help-x" aria-label="Close">✕</button></div>
  <div class="dlg-body">
    <ol>
      <li>Install <a href="https://www.tszheichoi.com/sensorlogger" target="_blank" rel="noopener">Sensor Logger</a> on an iPhone or Android phone. The free version is enough.</li>
      <li>Open this page on another device, such as a computer, and choose <b>Connect phone</b>. A QR code appears.</li>
      <li>Scan it with the phone's camera. Or, in Sensor Logger, open <b>About &gt; Sandbox &gt; Scan QR Code</b>.</li>
      <li>Keep the Sandbox screen open. The stream stops if you leave it or the phone locks.</li>
    </ol>
    <h3>If it doesn't connect</h3>
    <ul>
      <li>If the app has no Sandbox, update it.</li>
      <li>Put both devices on the same Wi-Fi, and turn off any VPN. Guest and office Wi-Fi often block devices from reaching each other.</li>
      <li>If the phone asks whether Sensor Logger may use the local network, allow it.</li>
    </ul>
    <h3>Where the data goes</h3>
    <p>From the phone to this page, encrypted, and nowhere else: nothing is recorded or uploaded. The public <a href="https://peerjs.com" target="_blank" rel="noopener">PeerJS</a> server introduces the two devices to each other. If the network won't let them connect directly, a PeerJS relay passes the encrypted stream along.</p>
    <h3>About the position</h3>
    <p>An IMU has no absolute position reference: integrating acceleration twice turns tiny errors into drift within seconds. The model follows quick movements, then velocity damping and the return to center pull it back. Tune both under Position.</p>
    <h3>Moving the view</h3>
    <p>Drag to orbit, right-drag or Shift-drag to pan, scroll to zoom, double-click to reset. Zero heading turns the scene so the phone faces into the screen.</p>
  </div>
  <div class="dlg-foot"><button type="button" class="btn primary" id="help-close">Close</button></div>
</dialog>

<div class="toasts" id="toasts" aria-live="polite"></div>
`;
