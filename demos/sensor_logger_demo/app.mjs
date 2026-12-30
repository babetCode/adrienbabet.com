// The demo itself: shows what the engine reports, and passes on what the reader asks for.
import { Engine } from './engine.mjs';
import { clamp, degrees } from './math.mjs';
import markup from './markup.mjs';
import { FILTER_INFO, PARAMS } from './params.mjs';
import { plots } from './plots.mjs';
import { SandboxPhone } from './sandbox-phone.mjs';
import { initScene } from './scene.mjs';
import { SimulatedPhone } from './simulated-phone.mjs';
import {
  $, $$, app, decimalsOf, el, fmtNum, fmtSigned, focused, RAD, readTheme, root, saveView, storage, toast, view,
} from './ui.mjs';

const QRCODE = 'https://cdn.jsdelivr.net/npm/qrcode@1.5.4/+esm';
let engine = null;
let scene = null; // null until three.js has loaded
let stop = null; // stops the demo, while it runs
let leaving = 0; // the timer that will

/**
 * Show the demo in an element. Returns what to call when the element goes away.
 * The theme makes the widget again when the reader switches between light and dark mode, or
 * the window gets much wider or narrower, and that mustn't disconnect the phone. So the demo
 * runs on for a second, and if it is wanted in a new element by then, moves there.
 */
export function start(element) {
  clearTimeout(leaving);
  if (!stop) root.innerHTML = markup;
  element.append(root);
  readTheme();
  if (stop) {
    scene?.recolor();
    // The browser hides a dialog that moves, but leaves it marked open.
    for (const dialog of $$('dialog[open]')) { dialog.open = false; dialog.showModal(); }
  } else {
    stop = run();
  }
  return () => {
    if (root.parentNode === element) leaving = setTimeout(() => { stop(); stop = null; }, 1000);
  };
}

function run() {
  Object.assign(app, { config: null, status: null, state: null, calib: null });
  scene = null;
  engine = new Engine({
    settings: storage.get('settings'),
    emit: (type, data) => ({ state: onState, status: onStatus, config: onConfig, calib: onCalib, reset: onReset })[type](data),
  });
  plots.init();
  initControls();
  engine.publishConfig();
  engine.publishStatus();

  let running = true;
  // A timer rather than animation frames, so the filter keeps up while the tab is hidden.
  const stepping = setInterval(() => engine.step(), 15);
  let lastFrame = performance.now(), plotClock = 0;
  const frame = (now) => {
    if (!running) return;
    const dt = Math.min(0.1, (now - lastFrame) / 1000);
    lastFrame = now;
    scene?.frame(dt);
    plotClock += dt;
    if (plotClock >= 1 / 30) { plotClock = 0; plots.draw(); }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);

  const fallback = $('#scene-fallback');
  initScene().then((loaded) => {
    if (!running) { loaded?.dispose(); return; }
    scene = loaded;
    scene?.setMode(app.config.mode);
    if (app.state) scene?.setTarget(app.state);
  }).catch((error) => {
    console.error(error);
    fallback.firstElementChild.textContent = `The 3D view couldn't start (${error?.message ?? 'WebGL error'}). Plots and controls still work; try another browser if this persists.`;
    fallback.hidden = false;
  });

  return () => {
    running = false;
    clearInterval(stepping);
    engine.setSource(null);
    scene?.dispose();
  };
}

/** Run something that can refuse, and say why if it does. */
function attempt(action) {
  try { action(); } catch (error) { toast(error.message, 'bad'); }
}

// ---------------------------------------------------------------- parameter editors
function fmtParam(v, p) { return p.log ? String(Number(v.toPrecision(3))) : v.toFixed(decimalsOf(p.step)); }
function paramRow(group, p) {
  const id = `p-${group}-${p.name}`;
  const set = (value) => attempt(() => engine.setParam(group, p.name, value));
  if (p.kind === 'bool') {
    const input = el('input', { type: 'checkbox', id });
    const row = el('div', { class: 'param', 'data-name': p.name },
      el('label', { class: 'switch', for: id }, input, p.label),
      el('p', { class: 'help' }, p.help));
    input.addEventListener('change', () => set(input.checked));
    row.setValue = (v) => { input.checked = v; };
    return row;
  }
  const { min, max, step, log } = p;
  const toSlider = (v) => clamp(1000 * (log ? Math.log(v / min) / Math.log(max / min) : (v - min) / (max - min)), 0, 1000);
  const fromSlider = (s) => (log ? Number((min * (max / min) ** (s / 1000)).toPrecision(3))
    : Number((Math.round((min + (max - min) * s / 1000) / step) * step).toFixed(decimalsOf(step))));
  const num = el('input', { type: 'number', class: 'num', id, min, max, step: log ? 'any' : step, inputmode: 'decimal' });
  const range = el('input', { type: 'range', min: 0, max: 1000, step: 1, 'aria-label': `${p.label} slider` });
  const row = el('div', { class: 'param', 'data-name': p.name },
    el('div', { class: 'param-head' }, el('label', { for: id }, p.label), num, el('span', { class: 'unit' }, p.unit || '')),
    range, el('p', { class: 'help' }, p.help));
  range.addEventListener('input', () => { const v = fromSlider(+range.value); num.value = fmtParam(v, p); set(v); });
  num.addEventListener('change', () => {
    const v = parseFloat(num.value);
    if (!Number.isFinite(v)) return;
    num.value = fmtParam(clamp(v, min, max), p);
    range.value = toSlider(clamp(v, min, max));
    set(v);
  });
  row.setValue = (v) => {
    if (focused() === num || focused() === range) return;
    num.value = fmtParam(v, p);
    range.value = toSlider(v);
  };
  return row;
}
function renderParams(host, group, values) {
  if (host.dataset.group !== group) {
    host.replaceChildren(...PARAMS[group].map((p) => paramRow(group, p)));
    host.dataset.group = group;
  }
  for (const row of host.children) row.setValue(values[row.dataset.name]);
}
/** Put a group's defaults back, in the field being edited too. */
function resetParams(group) {
  focused()?.blur();
  engine.resetParams(group);
}

// ---------------------------------------------------------------- the engine's reports
function onConfig(config) {
  app.config = config;
  storage.set('settings', engine.savedSettings());
  for (const r of $$('input[name=mode]')) r.checked = r.value === config.mode;
  for (const r of $$('input[name=filter]')) r.checked = r.value === config.filter;
  const info = FILTER_INFO.find((f) => f.key === config.filter);
  $('#filter-desc').textContent = info.description;
  $('#tuning-name').textContent = info.title;
  $('#chip-filter').textContent = `${info.title}, ${config.mode === '9axis' ? '9-axis' : '6-axis'}`;
  renderParams($('#params-filter'), config.filter, config.params[config.filter]);
  for (const group of ['position', 'calibration']) renderParams($(`#params-${group}`), group, config.params[group]);
  renderCalibration(config);
  scene?.setMode(config.mode);
}
function renderCalibration({ calibration: c, magCalibratedByPhone }) {
  const rows = [c.imuDone
    ? ['good', '✓', 'Gyro and gravity measured', `Offset ${c.gyroBias.map((v) => fmtNum(v * RAD, 2)).join(', ')} °/s, g ${c.g.toFixed(3)} m/s²`]
    : ['idle', '○', 'Gyro and gravity not measured', `Using g ${c.g.toFixed(3)} m/s²; the filters learn the gyro offset as they go`]];
  if (c.magSource) {
    rows.push(['good', '✓', c.magSource === 'manual' ? 'Magnetometer calibrated' : 'Magnetometer calibrated automatically',
      `Field ${c.magField.toFixed(1)} µT, fit scatter ${c.magResidual.toFixed(1)}%${c.magDip === null ? '' : `, dip ${c.magDip.toFixed(0)}°`}`]);
  } else if (magCalibratedByPhone) rows.push(['idle', '○', 'Magnetometer calibrated by the phone', 'Calibrate here too if the heading looks off']);
  else rows.push(['warn', '▲', 'Magnetometer not calibrated', '9-axis heading will be off until it is']);
  $('#calib-rows').replaceChildren(...rows.map(([tone, icon, title, detail]) => el('div', { class: 'calib-row', 'data-tone': tone },
    el('span', { class: 'ic', 'aria-hidden': 'true' }, icon), el('b', null, title), el('span', null, detail))));
}

const PAIRING = ['connecting', 'scan', 'linking'];
const STATUS_LOOK = {
  streaming: ['good', '●', 'Streaming'], waiting: ['warn', '▲', 'Waiting for data'], paused: ['warn', '▲', 'Paused'],
  connecting: ['warn', '…', 'Getting a code'], scan: ['warn', '…', 'Waiting for a phone'], linking: ['warn', '…', 'Connecting'],
  error: ['bad', '✕', 'Not connected'], idle: ['idle', '○', 'Not connected'],
};
function onStatus(status) {
  app.status = status;
  const { state, source, rates } = status, [tone, icon, label] = STATUS_LOOK[state];
  $('#status').dataset.tone = tone;
  $('#status-icon').textContent = icon;
  const rate = Math.round(Math.max(rates.gyr, rates.acc));
  // Set it only when it changes, so a screen reader doesn't repeat it.
  const text = `${label}${state === 'streaming' && rate ? ` at ${rate} Hz` : ''}${source === 'demo' ? ', demo' : ''}`;
  if ($('#status-text').textContent !== text) $('#status-text').textContent = text;
  const pairing = PAIRING.includes(state), phone = source === 'phone' && state !== 'error';
  $('#btn-connect').textContent = pairing ? 'Cancel' : phone ? 'Disconnect' : 'Connect phone';
  $('#btn-pause').hidden = !phone || pairing;
  $('#btn-pause').textContent = state === 'paused' ? 'Resume' : 'Pause';
  $('#btn-demo').setAttribute('aria-pressed', String(source === 'demo'));
  $('#card-start').hidden = !(state === 'idle' || state === 'error');
  $('#card-pair').hidden = !pairing;
  if (pairing) renderPairing(status);
  $('#s-rates').textContent = source ? `acc ${Math.round(rates.acc)}, gyro ${Math.round(rates.gyr)}, mag ${Math.round(rates.mag)} Hz` : '—';
  $('#s-rtt').textContent = status.roundTrip === null ? '—' : `${status.roundTrip.toFixed(0)} ms`;
  $('#s-late').textContent = source === 'phone' ? String(status.late) : '—';
  $('#s-us').textContent = status.sampleUs === null ? '—' : `${status.sampleUs.toFixed(0)} µs per sample`;
  renderNotices(status);
}
function renderNotices({ state, message, warnings, notice }) {
  const items = [];
  if (message && !PAIRING.includes(state)) items.push(state === 'error' ? ['bad', '✕', message] : ['warn', '▲', message]);
  for (const text of warnings) items.push(['warn', '▲', text]);
  if (notice) items.push(['good', '✓', notice]);
  const key = JSON.stringify(items), host = $('#notices');
  if (host.dataset.key === key) return;
  host.dataset.key = key;
  host.replaceChildren(...items.map(([tone, icon, text]) => el('div', { class: 'notice', 'data-tone': tone },
    el('span', { class: 'ic', 'aria-hidden': 'true' }, icon), el('span', null, text))));
}
function renderPairing({ state, message, uri }) {
  if ($('#pair-status').textContent !== message) $('#pair-status').textContent = message;
  const canvas = $('#qr'), ready = state !== 'connecting' && Boolean(uri);
  $('#qr-box').dataset.ready = String(ready);
  if (!ready || canvas.dataset.uri === uri) return;
  canvas.dataset.uri = uri;
  import(QRCODE)
    .then(({ default: qr }) => qr.toCanvas(canvas, uri, { width: 400, margin: 4 }))
    // toCanvas sizes the canvas for the page too, but style.css does that.
    .then(() => canvas.removeAttribute('style'))
    .catch((error) => { console.warn(error); toast('The QR code couldn’t be drawn. Check your internet connection and reload.', 'bad'); });
}

let readoutsAt = 0;
function onState(state) {
  app.state = state;
  scene?.setTarget(state);
  plots.ingest(state);
  const now = performance.now();
  if (now - readoutsAt < 70) return; // faster than anyone reads
  readoutsAt = now;
  const { ok, euler, p, heading, reference } = state;
  ['pitch', 'roll', 'yaw'].forEach((name, i) => { $(`#r-${name}`).textContent = ok ? `${fmtSigned(euler[i], 1)}°` : '—'; });
  ['px', 'py', 'pz'].forEach((name, i) => { $(`#r-${name}`).textContent = ok ? fmtSigned(p[i] * 100, 1) : '—'; });
  const motion = $('#chip-motion');
  motion.textContent = !ok ? 'Waiting' : state.resting ? 'Resting' : state.still ? 'Still' : 'Moving';
  motion.dataset.on = String(state.still);
  $('#chip-heading').hidden = heading === null;
  if (heading !== null) $('#chip-heading').textContent = `Heading ${heading.toFixed(0)}°`;
  $('#chip-err').hidden = !reference;
  if (reference) $('#chip-err').textContent = `${reference.error.toFixed(1)}° from ${reference.kind === 'truth' ? 'truth' : 'the phone’s own estimate'}`;
  $('#s-bias').textContent = ok ? `${state.gyroBias.map((v) => fmtNum(v * RAD, 2)).join(', ')} °/s` : '—';
}
function onReset() {
  plots.clear();
  scene?.reset();
}

// ---------------------------------------------------------------- calibration wizard
const wiz = { stage: 'intro', did: {} };
function wizOpen() {
  wiz.stage = 'intro';
  wiz.did = {};
  for (const step of ['imu', 'mag']) {
    $(`#res-${step}`).replaceChildren();
    $(`#msg-${step}`).textContent = '';
    setMeter(`m-${step}`, 0);
  }
  wizRender();
  $('#dlg-calib').showModal();
}
function wizClose() {
  if (app.calib?.phase === 'running') engine.cancelCalibration();
  $('#dlg-calib').close();
}
function wizStart(step) {
  attempt(() => { engine.startCalibration(step); wiz.stage = step; });
  wizRender();
}
function setMeter(id, fraction) {
  const percent = String(Math.round(clamp(fraction, 0, 1) * 100));
  $(`#${id}`).firstElementChild.style.width = `${percent}%`;
  $(`#${id}`).setAttribute('aria-valuenow', percent);
}
function onCalib(calib) {
  app.calib = calib;
  const { step, phase, progress, message, result: r } = calib;
  if (!$('#dlg-calib').open || !step) return;
  wiz.stage = { running: step, done: `${step}-done`, failed: `${step}-failed` }[phase];
  $(`#msg-${step}`).textContent = message;
  setMeter(`m-${step}`, progress);
  if (phase === 'done' && !wiz.did[step]) {
    wiz.did[step] = true;
    const rows = step === 'imu' ? [
      ['Gyro offset', `${r.gyroBias.map((v) => fmtNum(v * RAD, 2)).join(', ')} °/s`],
      ['Gravity', `${r.g.toFixed(3)} m/s²`],
      ['Gyro noise', `${(r.gyroNoise * RAD).toFixed(3)} °/s`],
      ['Accel noise', `${r.accNoise.toFixed(3)} m/s²`],
    ] : [
      ['Offset', `${r.offset.map((v) => fmtNum(v, 1)).join(', ')} µT`],
      ['Scale', r.scale.map((v) => v.toFixed(3)).join(', ')],
      ['Field strength', `${r.field.toFixed(1)} µT`],
      ['Fit scatter', `${(100 * r.residual).toFixed(2)}%`],
      ['Directions covered', `${(100 * r.coverage).toFixed(0)}%`],
      ...(r.dip === undefined ? [] : [['Dip angle', `${degrees(r.dip).toFixed(1)}°`]]),
    ];
    $(`#res-${step}`).replaceChildren(...rows.flatMap(([name, value]) => [el('dt', null, name), el('dd', null, value)]));
  }
  wizRender();
}
function wizRender() {
  const { stage, did } = wiz;
  const stepState = (step, active) => (stage === `${step}-failed` ? 'failed' : did[step] ? 'done' : active.includes(stage) ? 'active' : 'idle');
  $('#step-imu').dataset.state = stepState('imu', ['intro', 'imu']);
  $('#step-mag').dataset.state = stepState('mag', ['mag', 'imu-done']);
  // The buttons at each stage: what the main one says, and what the others say, if shown.
  const [next, skip, cancel] = {
    intro: ['Start', 'Magnetometer only', 'Cancel'],
    imu: ['Measuring…', null, 'Cancel'],
    'imu-done': ['Next: magnetometer', 'Skip magnetometer', null],
    'imu-failed': ['Try again', null, 'Close'],
    mag: ['Finish now', null, 'Cancel'],
    'mag-done': ['Done', null, null],
    'mag-failed': ['Try again', null, 'Close'],
  }[stage];
  $('#calib-next').textContent = next;
  $('#calib-next').disabled = stage === 'imu' || (stage === 'mag' && !(app.calib?.coverage >= 0.4));
  for (const [id, text] of [['#calib-skip', skip], ['#calib-cancel', cancel]]) {
    $(id).hidden = !text;
    if (text) $(id).textContent = text;
  }
}
function wizNext() {
  const { stage } = wiz;
  if (stage === 'intro' || stage === 'imu-failed') wizStart('imu');
  else if (stage === 'imu-done' || stage === 'mag-failed') wizStart('mag');
  else if (stage === 'mag') engine.finishCalibration();
  else if (stage === 'mag-done') wizClose();
}

// ---------------------------------------------------------------- controls
const on = (selector, event, handler) => $(selector).addEventListener(event, handler);
function connect() { engine.setSource(new SandboxPhone(() => engine.publishStatus())); }
function toggleDemo() { engine.setSource(app.status.source === 'demo' ? null : new SimulatedPhone()); }

function initControls() {
  on('#btn-connect', 'click', () => {
    if (app.status.source === 'phone' && app.status.state !== 'error') engine.setSource(null);
    else connect();
  });
  on('#card-connect', 'click', connect);
  on('#pair-cancel', 'click', () => engine.setSource(null));
  on('#btn-pause', 'click', () => engine.source.setPaused(app.status.state !== 'paused'));
  on('#btn-demo', 'click', toggleDemo);
  on('#card-demo', 'click', toggleDemo);
  on('#btn-help', 'click', () => $('#dlg-help').showModal());
  for (const id of ['#help-close', '#help-x']) on(id, 'click', () => $('#dlg-help').close());

  on('#btn-zero', 'click', () => engine.zeroHeading());
  on('#btn-recenter', 'click', () => engine.resetPosition());
  on('#btn-view', 'click', () => scene?.resetView());
  on('#btn-restart', 'click', () => engine.resetOrientation());
  for (const r of $$('input[name=mode]')) r.addEventListener('change', () => engine.setMode(r.value));
  $('#seg-filter').replaceChildren(...FILTER_INFO.map((f) => {
    const radio = el('input', { type: 'radio', name: 'filter', value: f.key });
    radio.addEventListener('change', () => engine.setFilter(f.key));
    return el('label', null, radio, el('span', { class: 'opt' }, el('b', null, f.title), el('small', null, f.short)));
  }));
  on('#btn-reset-filter', 'click', () => resetParams(app.config.filter));
  on('#btn-reset-position', 'click', () => resetParams('position'));

  on('#btn-calibrate', 'click', wizOpen);
  const clear = $('#btn-calib-clear');
  const disarm = () => { clear.dataset.armed = ''; clear.textContent = 'Clear calibration'; };
  clear.addEventListener('click', () => {
    if (clear.dataset.armed) { disarm(); engine.clearCalibration(); return; }
    clear.dataset.armed = '1';
    clear.textContent = 'Click again to clear';
    setTimeout(disarm, 3000);
  });
  on('#calib-next', 'click', wizNext);
  on('#calib-skip', 'click', () => (wiz.stage === 'intro' ? wizStart('mag') : wizClose()));
  for (const id of ['#calib-cancel', '#calib-x']) on(id, 'click', wizClose);
  on('#dlg-calib', 'cancel', (e) => { e.preventDefault(); wizClose(); });

  // View options and plots
  for (const box of $$('input[data-view]')) {
    box.checked = view[box.dataset.view];
    box.addEventListener('change', () => { view[box.dataset.view] = box.checked; saveView(); });
  }
  const slider = $('#opt-smooth'), number = $('#opt-smooth-num');
  const smooth = (value) => { slider.value = number.value = view.smoothing = clamp(value || 0, 0, 300); saveView(); };
  smooth(view.smoothing);
  slider.addEventListener('input', () => smooth(+slider.value));
  number.addEventListener('change', () => smooth(+number.value));
  const showPlots = (shown) => {
    view.plots = shown;
    saveView();
    $('#plots').hidden = !shown;
    $('#btn-plots').setAttribute('aria-pressed', String(shown));
    $('#btn-plots').textContent = shown ? 'Hide plots' : 'Show plots';
  };
  on('#btn-plots', 'click', () => showPlots(!view.plots));
  $('#seg-win').replaceChildren(...[5, 10, 20, 30].map((seconds) => {
    const radio = el('input', { type: 'radio', name: 'win', value: seconds, checked: view.win === seconds });
    radio.addEventListener('change', () => { view.win = seconds; saveView(); });
    return el('label', null, radio, el('span', { class: 'opt' }, `${seconds} s`));
  }));
  $('#opt-calibrated').checked = view.calibrated;
  on('#opt-calibrated', 'change', (e) => { view.calibrated = e.target.checked; saveView(); plots.rescale(); });
  $('#opt-deg').checked = view.gyroDeg;
  on('#opt-deg', 'change', (e) => { view.gyroDeg = e.target.checked; saveView(); plots.units(); });
  on('#btn-plot-pause', 'click', () => plots.togglePause());
  showPlots(view.plots);
}
