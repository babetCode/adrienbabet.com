// Runs everything between the phone and the page: feeds samples to the chosen filter, the
// position estimate and the calibration, and reports the results.
//
// It knows nothing about the page. `emit(type, data)` gets:
//   state   the current estimate and the new raw samples, up to 60 times a second
//   status  the connection, sample rates and warnings
//   config  the settings and calibration, whenever they change
//   calib   the calibration wizard's progress
//   reset   a new stream has started; forget what was drawn
import { AutoMagCalibrator, Calibration, CalibrationWizard } from './calibration.mjs';
import { FILTERS, newContext, PositionEstimator, StillDetector } from './filters.mjs';
import {
  add, cross, degrees, dot, eulerZxy, forwardHeading, G0, matVec, norm, qAngle, qConj, qFromRotvec, qMul, qNormalize,
  qToR, qYaw, radians, rotZ, scale, sub, triad, upInBody, wrapPi,
} from './math.mjs';
import { ParamStore } from './params.mjs';

const STREAMS = ['gyr', 'acc', 'mag']; // for samples with the same time, in this order

export class Engine {
  static PUBLISH_SECONDS = 1 / 60;
  static STATUS_SECONDS = 0.5;
  static NOTICE_SECONDS = 6;

  /**
   * `emit`: see above. `settings`: what `savedSettings()` once returned, to start from.
   * `clock`: returns seconds; tests pass their own.
   */
  constructor({ emit = () => {}, settings = null, clock = () => performance.now() / 1000 } = {}) {
    this.emit = emit;
    this.clock = clock;
    this.params = new ParamStore();
    this.params.load(settings?.params);
    this.filterKey = settings?.filter in FILTERS ? settings.filter : 'ekf';
    this.mode = settings?.mode === '6axis' ? '6axis' : '9axis';
    this.calib = new Calibration();
    this.ctx = newContext();
    this.filter = this.newFilter();
    this.pos = new PositionEstimator();
    this.still = new StillDetector();
    this.wizard = new CalibrationWizard();
    this.autoMag = new AutoMagCalibrator();
    this.source = null;
    this.notice = null;
    this.publishedAt = this.statusAt = -Infinity;
    this.resetStream();
  }
  newFilter() { return new FILTERS[this.filterKey](this.params.values[this.filterKey]); }
  savedSettings() { return { filter: this.filterKey, mode: this.mode, params: this.params.values }; }

  /** Forget the stream so far, but not the settings or the calibration. */
  resetStream() {
    this.lastT = {}; // each stream's last sample time
    this.latestT = null;
    this.lastAcc = null;
    this.lastMag = null;
    this.hasGyr = false;
    this.needInit = true;
    this.headingPending = false; // turn to the magnetometer's heading at its next sample
    this.displayYaw = 0; // how far the view is turned from the world
    this.headingBad = 0; // s that the heading or the tilt has been far off
    this.tiltBad = 0;
    this.sampleTimes = { acc: [], gyr: [], mag: [] };
    this.rawOut = { acc: [], gyr: [], mag: [] }; // samples to publish
    this.reference = null; // another estimate to compare with: { kind, q, p }
    this.referenceYaw = null; // how far to turn it to line up with ours
    this.referenceT = null;
    this.attitude = { q: 0, conj: 0, n: 0 }; // see phoneAttitude()
    this.dataAt = null; // clock time of the last data
    this.busy = { ms: 0, samples: 0 };
    this.sampleUs = null;
    this.filter.initialized = false;
    this.pos.reset();
    this.still.reset();
    this.autoMag.restart();
  }

  // ---------------------------------------------------------------- controls
  /** Listen to a phone (see SimulatedPhone and SandboxPhone), or to nothing. */
  setSource(source) {
    this.source?.close();
    this.source = source;
    // A calibration belongs to one phone's sensors.
    this.calib = new Calibration();
    this.ctx = newContext();
    this.wizard.reset();
    this.autoMag.reset();
    this.notice = null;
    this.restart();
    this.publishConfig();
    this.publishStatus();
  }
  restart() {
    this.resetStream();
    this.emit('reset');
  }
  setFilter(key) {
    if (!(key in FILTERS)) throw new Error('Unknown filter');
    if (key === this.filterKey) return;
    const old = this.filter;
    this.filterKey = key;
    this.filter = this.newFilter();
    if (old.initialized) this.filter.init(old.q, old.b); // hand over, so the model doesn't jump
    this.publishConfig();
  }
  setMode(mode) {
    if (mode !== '6axis' && mode !== '9axis') throw new Error('Unknown sensor mode');
    if (mode === this.mode) return;
    this.mode = mode;
    if (mode === '9axis' && this.filter.initialized) this.alignHeadingToMag();
    this.referenceYaw = null;
    this.publishConfig();
    this.publishStatus();
  }
  setParam(group, name, value) {
    this.params.set(group, name, value);
    this.publishConfig();
  }
  resetParams(group) {
    this.params.reset(group);
    this.publishConfig();
  }
  zeroHeading() { if (this.filter.initialized) this.displayYaw = forwardHeading(this.filter.q); }
  resetPosition() { this.pos.reset(); }
  resetOrientation() { if (this.lastAcc) this.initialize(); }
  startCalibration(step) {
    if (!this.source) throw new Error('Connect a phone (or start the demo) first.');
    this.wizard.start(step);
    this.source.setMotion?.(step === 'imu' ? 'still' : 'tumble');
    this.emit('calib', this.wizard.status());
  }
  finishCalibration() { this.wizard.finishNow(); }
  cancelCalibration() {
    this.wizard.reset();
    this.source?.setMotion?.('normal');
    this.emit('calib', this.wizard.status());
  }
  clearCalibration() {
    this.filter.shiftBias(this.calib.gyroBias);
    this.calib = new Calibration();
    this.ctx = newContext();
    this.autoMag.reset();
    this.publishConfig();
  }

  // ---------------------------------------------------------------- running
  /** Process whatever has arrived. Call this often. */
  step() {
    const now = this.clock();
    if (this.source?.restarted) {
      this.source.restarted = false;
      this.restart();
    }
    const batch = this.source?.poll();
    if (batch) this.process(batch);
    // Without data, the page still wants to know now and then.
    const idle = this.dataAt === null || now - this.dataAt > 0.25;
    if (now - this.publishedAt >= (idle ? 0.2 : Engine.PUBLISH_SECONDS)) this.publishState();
    if (now - this.statusAt >= Engine.STATUS_SECONDS) this.publishStatus();
  }

  /** `batch`: { acc, gyr, mag: rows [t, x, y, z] }, and `att` or `truth` to compare with. */
  process(batch) {
    const samples = STREAMS.flatMap((stream) => (batch[stream] ?? []).map((row) => ({ stream, row })));
    samples.sort((a, b) => a.row[0] - b.row[0]); // stable, so ties stay in STREAMS order
    const start = performance.now();
    for (const { stream, row } of samples) {
      const [t, ...v] = row;
      if (stream === 'gyr') this.onGyr(t, v);
      else if (stream === 'acc') this.onAcc(t, v);
      else this.onMag(t, v);
      this.rawOut[stream].push(row);
      const times = this.sampleTimes[stream];
      times.push(t);
      if (times.length > 300) times.shift();
      this.latestT = Math.max(this.latestT ?? t, t);
    }
    this.busy.ms += performance.now() - start;
    this.busy.samples += samples.length;
    if (samples.length) this.dataAt = this.clock();
    this.updateReference(batch);
    this.updateCalibration();
  }
  /** Seconds since the stream's last sample; 0 after a pause, or for a repeat. */
  elapsed(stream, t) {
    const dt = t - (this.lastT[stream] ?? t);
    this.lastT[stream] = t;
    return dt > 0 && dt <= 0.25 ? dt : 0;
  }
  onGyr(t, raw) {
    this.wizard.feedGyr(t, raw);
    const dt = this.elapsed('gyr', t), w = sub(raw, this.calib.gyroBias);
    this.hasGyr = true;
    this.still.updateGyro(sub(w, this.filter.b), raw, dt);
    if (this.filter.initialized && dt > 0) this.filter.predict(w, dt);
  }
  onAcc(t, a) {
    this.wizard.feedAcc(t, a);
    const dt = this.elapsed('acc', t), n = norm(a), dev = Math.abs(n - this.ctx.g);
    this.lastAcc = a;
    let lin = dev;
    if (this.filter.initialized) {
      const aw = matVec(qToR(this.filter.q), a);
      lin = Math.hypot(aw[0], aw[1], aw[2] - this.ctx.g);
    }
    const P = this.params.values.position;
    this.still.updateAcc(dev, lin, dt, P);
    if (this.needInit) {
      if (n > 0.4 * G0 && n < 1.6 * G0) this.initialize();
      return;
    }
    if (dt <= 0) return;
    if (!this.hasGyr) this.filter.predict([0, 0, 0], dt); // no gyroscope: let the filter's uncertainty grow
    this.filter.updateAcc(a, this.ctx, dt);
    this.watchTilt(a, n, dt);
    if (this.still.resting) this.learnAtRest(dt, n);
    this.pos.update(a, this.filter.q, this.ctx.g, dt, this.still.still, this.still.resting, P);
  }
  onMag(t, raw) {
    this.wizard.feedMag(t, raw);
    this.autoMag.feed(t, raw);
    const dt = this.elapsed('mag', t), m = this.calib.applyMag(raw);
    this.lastMag = m;
    if (this.mode !== '9axis' || !this.filter.initialized) return;
    if (this.headingPending) {
      this.headingPending = false;
      this.alignHeadingToMag();
      return;
    }
    this.filter.updateMag(m, this.ctx, dt > 0 ? dt : 0.02);
    this.watchHeading(m, dt);
  }

  /** Whether the magnetometer's readings can be trusted: calibrated here, or by the phone. */
  get magReady() { return Boolean(this.calib.magSource || this.source?.magCalibrated); }

  /** If the heading stays far from the magnetometer's for two seconds (slow convergence
   *  after a disturbance, or a filter that lost track), snap to it. */
  watchHeading(m, dt) {
    if (!this.magReady || dt <= 0) return;
    const n = norm(m);
    if (this.ctx.B0 > 0 && Math.abs(n - this.ctx.B0) > 0.2 * this.ctx.B0) return;
    const h = matVec(qToR(this.filter.q), m);
    if (Math.hypot(h[0], h[1]) < 0.05 * n) return;
    if (Math.abs(Math.atan2(h[0], h[1])) <= radians(30)) {
      this.headingBad = Math.max(0, this.headingBad - 2 * dt);
      return;
    }
    this.headingBad += dt;
    if (this.headingBad <= 2) return;
    this.headingBad = 0;
    this.alignHeadingToMag();
    this.setNotice('Heading re-synced to the magnetometer.');
  }
  /** The same for tilt: while the phone is quiet, gravity can be trusted. */
  watchTilt(a, n, dt) {
    if (!this.still.quiet || Math.abs(n - this.ctx.g) > 0.3) { this.tiltBad = 0; return; }
    const u = scale(a, 1 / n), up = upInBody(this.filter.q), e = cross(u, up), s = norm(e);
    const angle = Math.atan2(s, dot(u, up));
    if (angle <= radians(10) || s <= 1e-9) { this.tiltBad = 0; return; }
    this.tiltBad += dt;
    if (this.tiltBad <= 0.8) return;
    this.tiltBad = 0;
    this.filter.setQ(qMul(this.filter.q, qFromRotvec(scale(e, angle / s))));
  }
  initialize() {
    const mag = this.mode === '9axis' ? this.lastMag : null;
    const q = triad(this.lastAcc, mag);
    this.filter.init(q);
    this.needInit = false;
    this.headingPending = this.mode === '9axis' && !mag;
    this.displayYaw = forwardHeading(q); // start with the phone facing into the screen
    this.pos.reset();
    this.referenceYaw = null;
  }
  alignHeadingToMag() {
    if (!this.lastMag) { this.headingPending = true; return; }
    const h = matVec(qToR(this.filter.q), this.lastMag);
    if (Math.hypot(h[0], h[1]) >= 1e-6) this.rotateWorld(Math.atan2(h[0], h[1]));
  }
  /** Turn the estimate about the vertical, but keep the pose on screen (for when the
   *  heading snaps to north). */
  rotateWorld(angle) {
    this.filter.setQ(qMul(qYaw(angle), this.filter.q));
    this.pos.rotate(rotZ(angle));
    this.displayYaw = wrapPi(this.displayYaw - angle);
    this.referenceYaw = null;
  }
  learnAtRest(dt, n) {
    if (this.wizard.running) return;
    const options = this.params.values.calibration;
    if (options.learn_g && Math.abs(n - this.calib.g) < 0.35) {
      this.calib.g += (n - this.calib.g) * Math.min(1, dt / 6);
      this.ctx.g = this.calib.g;
    }
    const target = this.still.gyroMean;
    if (options.learn_gyro && target && norm(sub(target, this.calib.gyroBias)) < 0.05) {
      const step = scale(sub(target, this.calib.gyroBias), Math.min(1, dt / 4));
      this.calib.gyroBias = add(this.calib.gyroBias, step);
      this.filter.shiftBias(scale(step, -1));
    }
  }

  /** Follow the simulated phone's true pose, or the real phone's own estimate. */
  updateReference({ truth, att }) {
    if (truth) this.reference = { kind: 'truth', q: truth[0], p: truth[1] };
    if (att?.length) {
      const q = this.phoneAttitude(att.at(-1).slice(1));
      this.reference = q && { kind: 'phone', q, p: null };
    }
    if (!this.reference || !this.filter.initialized) return;
    const [w, , , z] = qMul(this.filter.q, qConj(this.reference.q)), yaw = 2 * Math.atan2(z, w);
    const since = this.latestT - this.referenceT;
    this.referenceT = this.latestT;
    // The simulation's world is magnetic ENU, like ours; a phone's own may start anywhere.
    if (this.reference.kind === 'truth' && this.mode === '9axis') this.referenceYaw = 0;
    else if (this.referenceYaw === null) this.referenceYaw = wrapPi(yaw);
    // The 9-axis heading takes a while to settle on north, so keep lining the two up, slowly.
    else if (this.mode === '9axis') this.referenceYaw = wrapPi(this.referenceYaw + wrapPi(yaw - this.referenceYaw) * Math.min(1, since / 3));
  }
  /**
   * The phone's own orientation, body -> world. Phones disagree on which way round they
   * report it, so take the way whose "up" has agreed better with the accelerometer; null
   * while neither does.
   */
  phoneAttitude(q) {
    q = qNormalize(q);
    const conj = qConj(q), seen = this.attitude;
    if (this.lastAcc && Math.abs(norm(this.lastAcc) - this.ctx.g) < 1) {
      const up = scale(this.lastAcc, 1 / norm(this.lastAcc));
      const off = (candidate) => Math.acos(Math.min(1, Math.max(-1, dot(upInBody(candidate), up))));
      const before = seen.conj < seen.q;
      seen.n = Math.min(seen.n + 1, 100);
      seen.q += (off(q) - seen.q) / seen.n;
      seen.conj += (off(conj) - seen.conj) / seen.n;
      if (before !== seen.conj < seen.q) this.referenceYaw = null;
    }
    if (!seen.n || Math.min(seen.q, seen.conj) > radians(20)) return null;
    return seen.conj < seen.q ? conj : q;
  }

  /** Take what the wizard or the background fit has found. */
  updateCalibration() {
    const result = this.wizard.takeResult();
    if (result) {
      if (this.wizard.step === 'imu') {
        this.calib.gyroBias = result.gyroBias;
        this.calib.g = this.ctx.g = result.g;
        this.calib.imuDone = true;
        this.filter.resetBias();
      } else {
        this.useMagFit(result, 'manual');
        this.autoMag.center = result.offset;
      }
      this.source.setMotion?.('normal');
      this.source.vibrate?.(); // whoever is turning the phone isn't looking at the page
      this.publishConfig();
      this.publishStatus();
    }
    if (this.params.values.calibration.auto_mag && this.calib.magSource !== 'manual' && !this.wizard.running && this.latestT !== null) {
      const fit = this.autoMag.maybeFit(this.latestT, this.calib);
      if (fit) {
        this.setNotice(this.calib.magSource ? 'Magnetometer calibration refreshed.' : 'Magnetometer calibrated automatically from your movements.');
        this.useMagFit(fit, 'auto');
        this.publishConfig();
        this.publishStatus();
      }
    }
    if (this.wizard.step) this.emit('calib', this.wizard.status());
  }
  useMagFit(fit, source) {
    const first = source === 'manual' || !this.calib.magSource;
    this.calib.setMag(fit, source);
    this.ctx.B0 = this.calib.magField;
    if (this.mode !== '9axis' || !this.filter.initialized) return;
    this.headingPending = true;
    if (first) this.filter.resetBias(); // it was learned against a wrong heading
  }

  // ---------------------------------------------------------------- reporting
  setNotice(text) { this.notice = { text, until: this.clock() + Engine.NOTICE_SECONDS }; }
  rate(stream) {
    const times = this.sampleTimes[stream], span = times.length < 5 ? 0 : times.at(-1) - times[0];
    return span > 0 ? (times.length - 1) / span : 0;
  }
  publishState() {
    this.publishedAt = this.clock();
    this.emit('state', this.state());
    this.rawOut = { acc: [], gyr: [], mag: [] };
  }
  /** The estimate, turned to face the way the page shows it. Angles are in degrees. */
  state() {
    const ok = this.filter.initialized, q = ok ? this.filter.q : [1, 0, 0, 0];
    const view = qYaw(this.displayYaw), shown = qNormalize(qMul(view, q));
    const { gain } = this.params.values.position;
    const place = (p) => scale(matVec(rotZ(this.displayYaw), p), gain);
    const state = {
      t: this.latestT, ok, q: shown, p: place(this.pos.p), euler: eulerZxy(shown).map(degrees), viewYaw: this.displayYaw,
      still: this.still.still, resting: this.still.resting, gyroBias: add(this.calib.gyroBias, this.filter.b),
      heading: ok && this.mode === '9axis' ? (degrees(forwardHeading(q)) + 360) % 360 : null,
      raw: this.rawOut, reference: null,
    };
    if (ok && this.reference && this.referenceYaw !== null) {
      const { kind, p } = this.reference, turned = qMul(qYaw(this.referenceYaw), this.reference.q);
      state.reference = {
        kind, q: qNormalize(qMul(view, turned)), p: p && place(matVec(rotZ(this.referenceYaw), p)), error: degrees(qAngle(turned, q)),
      };
    }
    return state;
  }
  publishStatus() {
    this.statusAt = this.clock();
    if (this.busy.samples) {
      // Browsers coarsen their clocks, so average over all the samples since last time.
      this.sampleUs = 1000 * this.busy.ms / this.busy.samples;
      this.busy = { ms: 0, samples: 0 };
    }
    if (this.notice && this.statusAt > this.notice.until) this.notice = null;
    const { source, mode, sampleUs } = this;
    this.emit('status', {
      source: source?.kind ?? null, ...this.linkStatus(), mode, sampleUs, roundTrip: source?.roundTrip ?? null, late: source?.late ?? 0,
      rates: { acc: this.rate('acc'), gyr: this.rate('gyr'), mag: this.rate('mag') },
      warnings: this.warnings(), notice: this.notice?.text ?? null,
    });
  }
  /** The source's link, which only says it is waiting for data, checked against the data. */
  linkStatus() {
    if (!this.source) return { state: 'idle', message: '' };
    const { link } = this.source;
    if (link.state !== 'waiting' || this.dataAt === null) return link;
    if (this.clock() - this.dataAt < 1.5) return { ...link, state: 'streaming', message: '' };
    return { ...link, message: 'No new samples for a moment. Is Sensor Logger’s Sandbox screen still open, and the phone unlocked?' };
  }
  warnings() {
    const { source, mode } = this, warnings = [];
    if (!source?.settled) return warnings;
    if (!source.sensors.acc) warnings.push('The phone isn’t sending its accelerometer and gravity, so there is nothing to level the model with.');
    if (!source.sensors.gyr) warnings.push('The phone isn’t sending a gyroscope, so the model can only follow the accelerometer, slowly.');
    if (mode === '9axis') {
      if (!source.sensors.mag) warnings.push('9-axis needs the magnetometer, which the phone isn’t sending. Switch to 6-axis.');
      else if (!this.magReady) warnings.push('The magnetometer isn’t calibrated yet, so the 9-axis heading will be off. Turn the phone through many directions or run Auto-calibrate.');
    }
    return warnings;
  }
  publishConfig() {
    this.emit('config', {
      filter: this.filterKey, mode: this.mode, params: this.params.values, calibration: this.calib.summary(),
      magCalibratedByPhone: Boolean(this.source?.magCalibrated),
    });
  }
}
