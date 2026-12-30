// Sensor calibration: gyro offset and gravity from a still phone, and the magnetometer's
// hard and soft iron from a phone turned through many directions.
import {
  add, centroid, degrees, dot, G0, leastSquares, mean, median, mul, norm, scale, std, sub,
} from './math.mjs';

export class Calibration {
  constructor() {
    this.clearImu();
    this.clearMag();
  }
  clearImu() {
    this.gyroBias = [0, 0, 0]; // rad/s
    this.g = G0; // m/s²
    this.imuDone = false;
  }
  clearMag() {
    this.magOffset = [0, 0, 0]; // µT
    this.magScale = [1, 1, 1];
    this.magField = 0; // µT; 0 = unknown
    this.magDip = null; // radians
    this.magResidual = null; // the fit's scatter, relative to the field
    this.magSource = null; // null | 'auto' | 'manual'
  }
  applyMag(raw) { return mul(sub(raw, this.magOffset), this.magScale); }
  setMag(fit, source) {
    this.magOffset = fit.offset;
    this.magScale = fit.scale;
    this.magField = fit.field;
    this.magDip = fit.dip ?? null;
    this.magResidual = fit.residual;
    this.magSource = source;
  }
  /** A copy for the page. */
  summary() {
    return {
      imuDone: this.imuDone, gyroBias: [...this.gyroBias], g: this.g,
      magSource: this.magSource, magOffset: [...this.magOffset], magScale: [...this.magScale], magField: this.magField,
      magDip: this.magDip === null ? null : degrees(this.magDip),
      magResidual: this.magResidual === null ? null : 100 * this.magResidual,
    };
  }
}

// 26 directions (a cube's faces, edges and corners), to measure how well a set of
// magnetometer samples covers the sphere.
const DIRECTIONS = [];
for (const x of [-1, 0, 1]) {
  for (const y of [-1, 0, 1]) {
    for (const z of [-1, 0, 1]) if (x || y || z) DIRECTIONS.push(scale([x, y, z], 1 / Math.hypot(x, y, z)));
  }
}
/** For each point, the index of the direction nearest to it as seen from `center`. */
function nearestDirections(points, center) {
  return points.map((p) => {
    const d = sub(p, center);
    let best = 0, most = -Infinity;
    DIRECTIONS.forEach((u, i) => { const s = dot(d, u); if (s > most) { most = s; best = i; } });
    return best;
  });
}
/** The fraction of the directions that at least two points lie in. */
function coverageOf(points, center) {
  const counts = new Array(DIRECTIONS.length).fill(0);
  for (const i of nearestDirections(points, center)) counts[i]++;
  return counts.filter((n) => n >= 2).length / DIRECTIONS.length;
}
/** The last `perDirection` points in each direction, so no direction dominates a fit. */
function balancedSubset(points, center, perDirection) {
  const nearest = nearestDirections(points, center), left = new Array(DIRECTIONS.length).fill(perDirection);
  const keep = [];
  for (let i = points.length - 1; i >= 0; i--) if (left[nearest[i]]-- > 0) keep.push(points[i]);
  return keep.reverse();
}

/** Least-squares sphere { center, radius, residual }, or null. */
export function fitSphere(points) {
  const middle = centroid(points), local = points.map((p) => sub(p, middle));
  const x = leastSquares(local.map((p) => [...scale(p, 2), 1]), local.map((p) => dot(p, p)));
  if (!x) return null;
  const c = x.slice(0, 3), r2 = x[3] + dot(c, c);
  if (!(r2 > 0)) return null;
  const radius = Math.sqrt(r2);
  return { center: add(c, middle), radius, residual: std(local.map((p) => norm(sub(p, c)))) / radius };
}
/** Least-squares ellipsoid with its axes along x, y and z: { center, scale, radius, residual }, or null. */
function fitEllipsoid(points) {
  // Solve around a rough center, so the origin lies inside the ellipsoid: a phone's
  // hard-iron offset is often larger than Earth's field itself.
  const rough = fitSphere(points)?.center ?? centroid(points);
  const s = leastSquares(points.map((p) => { const [x, y, z] = sub(p, rough); return [x * x, y * y, z * z, x, y, z]; }),
    new Array(points.length).fill(1));
  if (!s || !(s[0] > 0 && s[1] > 0 && s[2] > 0)) return null;
  const axes = [0, 1, 2];
  const center = axes.map((i) => rough[i] - s[3 + i] / (2 * s[i]));
  const G = 1 + axes.reduce((sum, i) => sum + s[3 + i] ** 2 / (4 * s[i]), 0);
  const radii = axes.map((i) => Math.sqrt(G / s[i])), radius = mean(radii);
  const scales = radii.map((r) => radius / r);
  return { center, scale: scales, radius, residual: std(points.map((p) => norm(mul(sub(p, center), scales)))) / radius };
}

/**
 * Fit hard and soft iron. `acc`, if given, has the accelerometer sample taken with each
 * point, for the field's dip angle. Returns { ok, message } and, if there is a fit at all,
 * { offset, scale, field, residual, coverage, dip? }.
 */
export function fitMagnetometer(points, acc = null, preferEllipsoid = true) {
  if (points.length < 30) return { ok: false, message: 'Not enough magnetometer samples.' };
  const center = fitSphere(points)?.center ?? centroid(points);
  const coverage = coverageOf(points, center);
  let subset = balancedSubset(points, center, 25);
  if (subset.length < 30) subset = points;
  const sphere = fitSphere(subset);
  if (!sphere) return { ok: false, message: 'The samples don’t form a sphere; turn the phone more widely.' };
  const fit = { offset: sphere.center, scale: [1, 1, 1], field: sphere.radius, residual: sphere.residual, coverage };
  if (preferEllipsoid && coverage >= 0.65) {
    const e = fitEllipsoid(subset);
    if (e && e.scale.every((s) => s > 0.7 && s < 1.4) && e.residual < sphere.residual * 0.9) {
      Object.assign(fit, { offset: e.center, scale: e.scale, field: e.radius, residual: e.residual });
    }
  }
  if (acc) {
    const dips = points.flatMap((p, i) => {
      const n = norm(acc[i]), m = mul(sub(p, fit.offset), fit.scale);
      return n > 0.8 * G0 && n < 1.2 * G0 ? [Math.asin(Math.min(1, Math.max(-1, -dot(m, acc[i]) / (n * norm(m)))))] : [];
    });
    if (dips.length > 10) fit.dip = median(dips);
  }
  if (fit.residual >= 0.08) {
    return { ...fit, ok: false, message: `The fit is poor (${(100 * fit.residual).toFixed(1)}% scatter). Move away from metal, magnets and laptops, then try again.` };
  }
  if (!(fit.field > 10 && fit.field < 150)) {
    return { ...fit, ok: false, message: `The field strength came out as ${fit.field.toFixed(0)} µT, which is implausible.` };
  }
  const unusual = fit.field > 20 && fit.field < 75 ? ''
    : ` The field (${fit.field.toFixed(0)} µT) is unusual for Earth’s field; something nearby may be magnetic.`;
  return { ...fit, ok: true, message: `Magnetometer calibrated.${unusual}` };
}

/** Guided calibration, one step at a time: 'imu' (keep still) and 'mag' (turn the phone around). */
export class CalibrationWizard {
  static STILL_SECONDS = 3;
  static MAG_MIN_SECONDS = 8;
  static MAG_TIMEOUT = 45;

  constructor() { this.reset(); }
  reset() {
    this.step = null;
    this.phase = 'idle'; // idle | running | done | failed
    this.progress = 0;
    this.message = '';
    this.result = null;
    this.untaken = false; // whether the engine has yet to take the result
    this.coverage = 0;
    this.started = null; // sample time
    this.gyr = []; // [t, sample] while still
    this.acc = [];
    this.mag = []; // samples while turning, and the accelerometer sample at each
    this.magAcc = [];
    this.lastAcc = null;
    this.lastMagT = -Infinity;
    this.lastCoverageT = -Infinity;
    this.finishRequested = false;
  }
  get running() { return this.phase === 'running'; }
  start(step) {
    this.reset();
    this.step = step;
    this.phase = 'running';
    this.message = step === 'imu' ? 'Put the phone down on a table and don’t touch it.'
      : 'Slowly turn the phone through every direction: flip it, roll it, spin it.';
  }
  finishNow() { if (this.running && this.step === 'mag') this.finishRequested = true; }

  feedGyr(t, raw) { if (this.running && this.step === 'imu') this.gyr.push([t, raw]); }
  feedAcc(t, raw) {
    this.lastAcc = raw;
    if (!this.running) return;
    this.started ??= t;
    if (this.step === 'imu') {
      this.acc.push([t, raw]);
      this.checkStill(t);
    } else this.checkTurned(t);
  }
  feedMag(t, raw) {
    if (!this.running || this.step !== 'mag' || !this.lastAcc || t - this.lastMagT < 0.035) return; // ~25 Hz is plenty
    this.lastMagT = t;
    this.mag.push(raw);
    this.magAcc.push(this.lastAcc);
  }

  checkStill(t) {
    const since = (list, from) => list.filter(([time]) => time >= from);
    const spread = (list) => [0, 1, 2].map((i) => std(list.map(([, v]) => v[i])));
    const gyr = since(this.gyr, t - 0.5), acc = since(this.acc, t - 0.5);
    if (gyr.length >= 10 && acc.length >= 10 && (Math.max(...spread(gyr)) > 0.035 || Math.max(...spread(acc)) > 0.12)) {
      this.message = 'Movement detected. Set the phone down and keep your hands off it.';
      this.started = t;
      this.gyr = since(this.gyr, t - 0.1);
      this.acc = since(this.acc, t - 0.1);
      this.progress = 0;
      return;
    }
    this.gyr = since(this.gyr, this.started);
    this.acc = since(this.acc, this.started);
    this.progress = Math.min(1, (t - this.started) / CalibrationWizard.STILL_SECONDS);
    if (this.progress < 1 || this.gyr.length < 20 || this.acc.length < 20) {
      this.message = 'Hold still…';
      return;
    }
    const g = norm(centroid(this.acc.map(([, v]) => v)));
    if (!(g > 9 && g < 10.6)) {
      this.fail(`Gravity measured as ${g.toFixed(2)} m/s², which looks wrong for an accelerometer.`);
      return;
    }
    this.finish({
      gyroBias: centroid(this.gyr.map(([, v]) => v)), g,
      gyroNoise: mean(spread(this.gyr)), accNoise: mean(spread(this.acc)),
    }, 'Gyro offset and gravity measured.');
  }
  checkTurned(t) {
    const elapsed = t - this.started;
    if (this.mag.length >= 30 && t - this.lastCoverageT > 0.25) {
      this.lastCoverageT = t;
      const center = (elapsed > 3 && this.mag.length > 40 && fitSphere(this.mag)?.center) || centroid(this.mag);
      this.coverage = coverageOf(this.mag, center);
    }
    this.progress = Math.min(1, this.coverage / 0.8);
    this.message = `Keep turning the phone. ${Math.round(this.coverage * DIRECTIONS.length)} of ${DIRECTIONS.length} directions covered.`;
    const stop = this.finishRequested || elapsed > CalibrationWizard.MAG_TIMEOUT;
    if (!stop && !(this.coverage >= 0.8 && elapsed >= CalibrationWizard.MAG_MIN_SECONDS)) return;
    if (this.coverage < 0.4) {
      this.fail('Not enough directions covered. Turn the phone through more orientations.');
      return;
    }
    const fit = fitMagnetometer(this.mag, this.magAcc);
    if (fit.ok) this.finish(fit, fit.message);
    else this.fail(fit.message);
  }
  finish(result, message) {
    this.phase = 'done';
    this.progress = 1;
    this.message = message;
    this.result = result;
    this.untaken = true;
  }
  fail(message) {
    this.phase = 'failed';
    this.message = message;
  }
  /** The result of a step that has just finished, once. */
  takeResult() {
    if (!this.untaken) return null;
    this.untaken = false;
    return this.result;
  }
  status() {
    const { step, phase, progress, message, coverage, result } = this;
    return { step, phase, progress, message, coverage, result };
  }
}

/** Fits the magnetometer in the background, from samples gathered in normal use. */
export class AutoMagCalibrator {
  constructor() { this.reset(); }
  reset() {
    this.samples = [];
    this.center = null;
    this.restart();
  }
  /** The sample clock starts again: keep the samples, forget their times. */
  restart() {
    this.lastT = -Infinity;
    this.lastFitT = -Infinity;
  }
  feed(t, raw) {
    if (t - this.lastT < 0.08) return;
    this.lastT = t;
    this.samples.push(raw);
    if (this.samples.length > 1500) this.samples.shift();
  }
  /** A fit that is worth switching to from `calibration`, or null. */
  maybeFit(t, calibration) {
    if (t - this.lastFitT < 2 || this.samples.length < 80) return null;
    this.lastFitT = t;
    const center = this.center ?? fitSphere(this.samples)?.center ?? centroid(this.samples);
    const subset = balancedSubset(this.samples, center, 10), coverage = coverageOf(this.samples, center);
    if (coverage < 0.58 || subset.length < 40) return null;
    const fit = fitMagnetometer(subset, null, coverage >= 0.7);
    if (!fit.offset) return null;
    this.center = fit.offset;
    if (fit.residual > 0.05 || !(fit.field > 15 && fit.field < 150)) return null;
    if (calibration.magSource) {
      const sizes = subset.map((p) => norm(calibration.applyMag(p)));
      const better = fit.residual < 0.8 * std(sizes) / Math.max(1e-9, mean(sizes));
      const moved = norm(sub(fit.offset, calibration.magOffset)) > 0.15 * fit.field;
      if (!better && !moved) return null;
    }
    return { ...fit, coverage };
  }
}
