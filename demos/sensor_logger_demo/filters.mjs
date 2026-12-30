// The four orientation filters, plus stillness detection and the position estimate.
//
// Each filter takes bias-corrected gyro (rad/s), accelerometer (m/s², gravity included,
// pointing up at rest) and magnetometer samples (µT), one at a time as they arrive.
import {
  add, cholesky, cross, diag, dot, G0, identity, matAdd, matMul, matScale, matSub, matVec, norm, qConj, qFromRotvec,
  qMul, qNormalize, qRotate, qToR, qToRotvec, qYaw, radians, scale, skew, solve, sub, symmetrize, transpose,
  upInBody, wrapPi, zeros,
} from './math.mjs';

/** What the filters need to know about the world: `g`, gravity (m/s²), and `B0`, the field strength (µT, 0 = unknown). */
export const newContext = () => ({ g: G0, B0: 0 });

/** Trust in an accelerometer sample: 1 when |a| is g, fading to 0 at `gate` m/s² away. */
function accelWeight(aNorm, g, gate) {
  const dev = Math.abs(aNorm - g);
  return gate <= 0 || dev >= gate ? 0 : 1 - (dev / gate) ** 2;
}
const magTrusted = (mNorm, B0, gate) => B0 <= 0 || Math.abs(mNorm - B0) <= gate * B0;

class Filter {
  /** `params` is a live object: edits on the page apply to the next sample. */
  constructor(params) {
    this.p = params;
    this.q = [1, 0, 0, 0];
    this.b = [0, 0, 0]; // residual gyro bias estimate (rad/s)
    this.initialized = false;
  }
  init(q, b = [0, 0, 0]) {
    this.setQ(q);
    this.b = [...b];
    this.initialized = true;
  }
  setQ(q) { this.q = qNormalize(q); }
  shiftBias(delta) { this.b = add(this.b, delta); }
  /** Forget the learned residual bias (after a calibration measured it directly). */
  resetBias() { this.b = [0, 0, 0]; }
  // The calibrated offset is removed before the filter, so the residual it estimates is
  // small; a large value means bad measurements, not a real bias.
  clampBias() {
    const n = norm(this.b);
    if (n > 0.1) this.b = scale(this.b, 0.1 / n);
  }
  predict(_w, _dt) {}
  updateAcc(_a, _ctx, _dt) {}
  updateMag(_m, _ctx, _dt) {}
}

/** Gyro integration with first-order corrections toward gravity and north (an explicit
 *  complementary filter on SO(3), Mahony-style). */
class ComplementaryFilter extends Filter {
  predict(w, dt) {
    this.q = qNormalize(qMul(this.q, qFromRotvec(scale(sub(w, this.b), dt))));
  }
  updateAcc(a, ctx, dt) {
    const n = norm(a);
    if (n < 1e-6) return;
    const weight = accelWeight(n, ctx.g, this.p.acc_gate);
    if (weight <= 0) return;
    const e = cross(scale(a, 1 / n), upInBody(this.q)); // body-frame rotation error
    const k = Math.min(1, dt / Math.max(1e-3, this.p.tau_acc)) * weight;
    this.q = qNormalize(qMul(this.q, qFromRotvec(scale(e, k))));
    this.b = sub(this.b, scale(e, this.p.bias_gain * weight * dt));
    this.clampBias();
  }
  updateMag(m, ctx, dt) {
    const n = norm(m);
    if (n < 1e-6 || !magTrusted(n, ctx.B0, this.p.mag_gate)) return;
    const R = qToR(this.q), h = matVec(R, m);
    if (Math.hypot(h[0], h[1]) < 0.05 * n) return;
    const psi = Math.atan2(h[0], h[1]); // heading error about world z
    const k = Math.min(1, dt / Math.max(1e-3, this.p.tau_mag));
    this.q = qNormalize(qMul(qYaw(k * psi), this.q));
    this.b = sub(this.b, scale(R[2], this.p.bias_gain * psi * dt));
    this.clampBias();
  }
}

function madgwickGradAcc([q0, q1, q2, q3], a) {
  const f = [2 * (q1 * q3 - q0 * q2) - a[0], 2 * (q0 * q1 + q2 * q3) - a[1], 2 * (0.5 - q1 * q1 - q2 * q2) - a[2]];
  const J = [
    [-2 * q2, 2 * q3, -2 * q0, 2 * q1],
    [2 * q1, 2 * q0, 2 * q3, 2 * q2],
    [0, -4 * q1, -4 * q2, 0]];
  return matVec(transpose(J), f);
}
function madgwickGradMag([q0, q1, q2, q3], m, bx, bz) {
  const f = [
    2 * bx * (0.5 - q2 * q2 - q3 * q3) + 2 * bz * (q1 * q3 - q0 * q2) - m[0],
    2 * bx * (q1 * q2 - q0 * q3) + 2 * bz * (q0 * q1 + q2 * q3) - m[1],
    2 * bx * (q0 * q2 + q1 * q3) + 2 * bz * (0.5 - q1 * q1 - q2 * q2) - m[2]];
  const J = [
    [-2 * bz * q2, 2 * bz * q3, -4 * bx * q2 - 2 * bz * q0, -4 * bx * q3 + 2 * bz * q1],
    [-2 * bx * q3 + 2 * bz * q1, 2 * bx * q2 + 2 * bz * q0, 2 * bx * q1 + 2 * bz * q3, -2 * bx * q0 + 2 * bz * q2],
    [2 * bx * q2, 2 * bx * q3 - 4 * bz * q1, 2 * bx * q0 - 4 * bz * q2, 2 * bx * q1]];
  return matVec(transpose(J), f);
}

/** Madgwick's gradient-descent AHRS (IMU and MARG forms). Internally it works in Madgwick's
 *  north-west-up earth frame (`qn`); `q` is in ENU like every other filter's. */
class MadgwickFilter extends Filter {
  static NWU_TO_ENU = [Math.SQRT1_2, 0, 0, Math.SQRT1_2]; // +90° about z
  constructor(params) {
    super(params);
    this.qn = [1, 0, 0, 0];
    this.acc = null;
    this.accWeight = 0;
    this.accAge = 1e9;
    this.mag = null;
    this.magAge = 1e9;
  }
  setQ(q) {
    super.setQ(q);
    this.qn = qNormalize(qMul(qConj(MadgwickFilter.NWU_TO_ENU), this.q));
  }
  updateAcc(a, ctx) {
    const n = norm(a);
    if (n < 1e-6) return;
    this.acc = scale(a, 1 / n);
    this.accWeight = accelWeight(n, ctx.g, this.p.acc_gate);
    this.accAge = 0;
  }
  updateMag(m, ctx) {
    const n = norm(m);
    if (n < 1e-6 || !magTrusted(n, ctx.B0, this.p.mag_gate)) { this.mag = null; return; }
    this.mag = scale(m, 1 / n);
    this.magAge = 0;
  }
  predict(w, dt) {
    const q = this.qn;
    let qdot = scale(qMul(q, [0, ...sub(w, this.b)]), 0.5);
    if (this.acc && this.accAge < 0.1 && this.accWeight > 0) {
      let grad = madgwickGradAcc(q, this.acc);
      if (this.mag && this.magAge < 0.15) {
        const h = qRotate(q, this.mag);
        grad = add(grad, madgwickGradMag(q, this.mag, Math.hypot(h[0], h[1]), h[2]));
      }
      const n = norm(grad);
      if (n > 1e-12) {
        const s = scale(grad, 1 / n);
        qdot = sub(qdot, scale(s, this.p.beta * this.accWeight));
        if (this.p.zeta > 0) {
          this.b = add(this.b, scale(qMul(qConj(q), s).slice(1), 2 * this.p.zeta * dt));
          this.clampBias();
        }
      }
    }
    this.qn = qNormalize(add(q, scale(qdot, dt)));
    this.q = qNormalize(qMul(MadgwickFilter.NWU_TO_ENU, this.qn));
    this.accAge += dt;
    this.magAge += dt;
  }
}

/** Of the Kalman filters' error state: 3° of tilt and heading, 0.01 rad/s of gyro bias. */
const initialCovariance = () => diag([...new Array(3).fill(radians(3) ** 2), ...new Array(3).fill(0.01 ** 2)]);

/**
 * Multiplicative (error-state) EKF. Nominal state: orientation q and gyro bias b. Error
 * state: small body-frame rotation and bias error (6 values), with covariance P. The
 * accelerometer measures the direction of gravity; the magnetometer is used only as a
 * heading measurement, so magnetic disturbances can't tilt the model.
 */
class EKFFilter extends Filter {
  static ACC_GATE = 16; // chi-square, 3 dof, ~99.9 %
  static MAG_GATE = 9; // chi-square, 1 dof, 3 sigma
  init(q, b) {
    super.init(q, b);
    this.P = initialCovariance();
  }
  processNoise(dt) {
    return diag([...new Array(3).fill(this.p.gyro_noise ** 2 * dt), ...new Array(3).fill(this.p.bias_walk ** 2 * dt)]);
  }
  inject(dx) {
    this.q = qNormalize(qMul(this.q, qFromRotvec(dx.slice(0, 3))));
    this.b = add(this.b, dx.slice(3));
    this.clampBias();
  }
  predict(w, dt) {
    const dq = qFromRotvec(scale(sub(w, this.b), dt));
    this.q = qNormalize(qMul(this.q, dq));
    const F = identity(6), Rt = transpose(qToR(dq));
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) F[i][j] = Rt[i][j];
      F[i][3 + i] = -dt;
    }
    this.P = matAdd(matMul(matMul(F, this.P), transpose(F)), this.processNoise(dt));
  }
  /** Kalman update with measurement matrix H, residual y and noise R. */
  correct(H, y, R, gate) {
    const PHt = matMul(this.P, transpose(H)), HPHt = matMul(H, PHt), column = y.map((v) => [v]);
    let S = matAdd(HPHt, R);
    const Sy = solve(S, column);
    if (!Sy) return;
    const nis = dot(y, Sy.map(([v]) => v));
    if (nis > gate) {
      // Implausible measurement (hand acceleration, a magnet nearby...): inflate its noise
      // instead of letting it yank the state around.
      R = matScale(R, nis / gate);
      S = matAdd(HPHt, R);
    }
    const Kt = solve(S, transpose(PHt)); // K = P Hᵀ S⁻¹, and S is symmetric
    if (!Kt) return;
    const K = transpose(Kt);
    this.inject(matVec(K, y));
    const IKH = matSub(identity(6), matMul(K, H));
    this.P = symmetrize(matAdd(matMul(matMul(IKH, this.P), transpose(IKH)), matMul(matMul(K, R), Kt)));
  }
  /** The measured direction of "up" and its noise, or null if |a| is too far from g. */
  accMeasurement(a, ctx) {
    const n = norm(a), dev = Math.abs(n - ctx.g);
    if (n < 1e-6 || dev > this.p.acc_gate) return null;
    const sigma = (this.p.acc_noise + this.p.acc_adapt * dev) / ctx.g;
    return { z: scale(a, 1 / n), R: diag(new Array(3).fill(sigma * sigma)) };
  }
  updateAcc(a, ctx) {
    const measured = this.accMeasurement(a, ctx);
    if (!measured) return;
    const h = upInBody(this.q), H = skew(h).map((row) => [...row, 0, 0, 0]);
    this.correct(H, sub(measured.z, h), measured.R, EKFFilter.ACC_GATE);
  }
  /** Heading of the measured field in the estimated world frame (0 when the estimate is
   *  right), the yaw axis in the body frame, and the noise; null for an unusable sample. */
  magMeasurement(m, ctx) {
    const n = norm(m);
    if (n <= 1e-6 || !magTrusted(n, ctx.B0, this.p.mag_gate)) return null;
    const R = qToR(this.q), h = matVec(R, m);
    if (h[0] ** 2 + h[1] ** 2 < (0.05 * n) ** 2) return null;
    return { heading: Math.atan2(h[0], h[1]), yawAxis: R[2], R: [[radians(this.p.mag_noise) ** 2]] };
  }
  updateMag(m, ctx) {
    const measured = this.magMeasurement(m, ctx);
    if (!measured) return;
    // Yaw-only measurement: a disturbed magnetometer can turn the heading, but can never
    // tilt the model or push the tilt part of the gyro bias.
    this.correct([[...scale(measured.yawAxis, -1), 0, 0, 0]], [-measured.heading], measured.R, EKFFilter.MAG_GATE);
  }
  resetBias() {
    super.resetBias();
    if (!this.P) return;
    this.P = this.P.map((row, i) => row.map((v, j) => (i < 3 && j < 3 ? v : i === j ? 0.005 ** 2 : 0)));
  }
}

/** Unscented Kalman filter on the same 6-element error state (USQUE-style): the sigma points
 *  are small rotations applied to the nominal quaternion. */
class UKFFilter extends EKFFilter {
  /** The sigma points, as rows of X, and their mean and covariance weights. */
  sigmaPoints() {
    const n = 6, { alpha, beta_ut: beta, kappa } = this.p;
    const c = alpha * alpha * (n + kappa), lambda = c - n;
    const Wm = new Array(2 * n + 1).fill(0.5 / c), Wc = [...Wm];
    Wm[0] = lambda / c;
    Wc[0] = lambda / c + (1 - alpha * alpha + beta);
    let P = symmetrize(this.P), L = cholesky(matScale(P, c));
    // Rounding can leave P slightly indefinite: nudge its diagonal up until it isn't, and
    // start P again if that doesn't help.
    for (let nudge = 1e-12; !L; nudge *= 10) {
      P = nudge < 1e-3 ? matAdd(P, diag(new Array(n).fill(nudge))) : initialCovariance();
      this.P = P;
      L = cholesky(matScale(P, c));
    }
    const columns = transpose(L);
    return { X: [new Array(n).fill(0), ...columns, ...columns.map((v) => scale(v, -1))], Wm, Wc };
  }
  predict(w, dt) {
    const { X, Wm, Wc } = this.sigmaPoints();
    const Q = X.map((x) => qMul(qMul(this.q, qFromRotvec(x.slice(0, 3))),
      qFromRotvec(scale(sub(w, add(this.b, x.slice(3))), dt))));
    const q0 = qNormalize(Q[0]);
    const Y = Q.map((q, i) => [...qToRotvec(qMul(qConj(q0), q)), ...X[i].slice(3)]);
    const mean = matVec(transpose(Y), Wm);
    this.q = qNormalize(qMul(q0, qFromRotvec(mean.slice(0, 3))));
    this.b = add(this.b, mean.slice(3));
    this.clampBias();
    this.P = symmetrize(matAdd(weightedOuter(Y.map((y) => sub(y, mean)), Wc), this.processNoise(dt)));
  }
  /** Update from sigma points X whose predicted measurements are the rows of Z. */
  unscentedUpdate({ X, Wm, Wc }, Z, z, R, gate, angular = false) {
    const mean = matVec(transpose(Z), Wm), D = Z.map((row) => sub(row, mean));
    let y = sub(z, mean);
    if (angular) y = y.map(wrapPi);
    const Pzz0 = weightedOuter(D, Wc);
    let Pzz = matAdd(Pzz0, R);
    const Pxz = weightedOuter(X, Wc, D);
    const Sy = solve(Pzz, y.map((v) => [v]));
    if (!Sy) return;
    const nis = dot(y, Sy.map(([v]) => v));
    if (nis > gate) Pzz = matAdd(Pzz0, matScale(R, nis / gate));
    const Kt = solve(Pzz, transpose(Pxz));
    if (!Kt) return;
    const K = transpose(Kt);
    this.inject(matVec(K, y));
    this.P = symmetrize(matSub(this.P, matMul(matMul(K, Pzz), Kt)));
  }
  updateAcc(a, ctx) {
    const measured = this.accMeasurement(a, ctx);
    if (!measured) return;
    const points = this.sigmaPoints();
    const Z = points.X.map((x) => upInBody(qMul(this.q, qFromRotvec(x.slice(0, 3)))));
    this.unscentedUpdate(points, Z, measured.z, measured.R, EKFFilter.ACC_GATE);
  }
  updateMag(m, ctx) {
    const measured = this.magMeasurement(m, ctx);
    if (!measured) return;
    const points = this.sigmaPoints();
    // Each sigma point's heading residual, counting only its yaw deviation (the EKF's
    // robustness rule: the magnetometer only steers heading).
    const Z = points.X.map((x) => [measured.heading - dot(x.slice(0, 3), measured.yawAxis)]);
    this.unscentedUpdate(points, Z, [0], measured.R, EKFFilter.MAG_GATE, true);
  }
}
/** Σ w[i] a[i] b[i]ᵀ over the rows a[i] of A and b[i] of B. */
function weightedOuter(A, w, B = A) {
  const out = zeros(A[0].length, B[0].length);
  A.forEach((a, i) => {
    for (let r = 0; r < a.length; r++) for (let c = 0; c < B[i].length; c++) out[r][c] += w[i] * a[r] * B[i][c];
  });
  return out;
}

export const FILTERS = { complementary: ComplementaryFilter, madgwick: MadgwickFilter, ekf: EKFFilter, ukf: UKFFilter };

/**
 * Three levels of calm, from loosest to strictest:
 *   still   - low rotation and low linear acceleration (drives zero-velocity updates)
 *   quiet   - low rotation and |a| close to g, whatever the orientation estimate says
 *   resting - lying motionless (no hand tremor), used to refine biases
 */
export class StillDetector {
  constructor() { this.reset(); }
  reset() {
    this.gyroEma = 0; // |ω| (bias-corrected), smoothed
    this.devEma = 0; // ||a| - g|, smoothed
    this.linEma = 0; // |world linear acceleration|, smoothed
    this.gyroMean = null; // raw gyro mean (for detecting rest)
    this.jitter = 1; // the gyro's deviation from its own mean
    this.stillTime = 0;
    this.quietTime = 0;
    this.restTime = 0;
    this.still = false;
  }
  updateGyro(corrected, raw, dt) {
    this.gyroEma += ease(dt, 0.08) * (norm(corrected) - this.gyroEma);
    this.gyroMean ??= [...raw];
    this.gyroMean = add(this.gyroMean, scale(sub(raw, this.gyroMean), ease(dt, 0.3)));
    this.jitter += ease(dt, 0.3) * (norm(sub(raw, this.gyroMean)) - this.jitter);
  }
  updateAcc(dev, lin, dt, P) {
    this.devEma += ease(dt, 0.08) * (dev - this.devEma);
    this.linEma += ease(dt, 0.08) * (lin - this.linEma);
    const calm = this.gyroEma < P.still_gyro;
    this.stillTime = calm && this.linEma < P.still_acc ? this.stillTime + dt : 0;
    this.still = this.stillTime >= P.still_time;
    this.quietTime = calm && this.devEma < 0.15 ? this.quietTime + dt : 0;
    const rest = this.jitter < 0.012 && this.devEma < 0.1 && this.linEma < 0.25;
    this.restTime = rest ? this.restTime + dt : 0;
  }
  get quiet() { return this.quietTime > 0.3; }
  get resting() { return this.restTime > 0.6; }
}
/** How far an exponential average with time constant `tau` moves in `dt`. */
const ease = (dt, tau) => (dt > 0 ? 1 - Math.exp(-dt / tau) : 0);

/** Double-integrated linear acceleration, held in check by velocity damping, zero-velocity
 *  updates and a slow return to the centre. */
export class PositionEstimator {
  constructor() { this.reset(); }
  reset() {
    this.p = [0, 0, 0];
    this.v = [0, 0, 0];
    this.residual = [0, 0, 0]; // leftover world acceleration at rest, from small tilt errors
  }
  update(a, q, g, dt, still, resting, P) {
    if (dt <= 0) return;
    if (!P.enabled) {
      const k = Math.exp(-dt / 0.3);
      this.p = scale(this.p, k);
      this.v = scale(this.v, k);
      return;
    }
    let aw = matVec(qToR(q), a);
    aw[2] -= g;
    if (P.bias_learn) {
      if (resting) this.residual = add(this.residual, scale(sub(aw, this.residual), Math.min(1, dt / 1.5)));
      aw = sub(aw, this.residual);
    }
    const n = norm(aw);
    aw = scale(aw, n > 1e-9 ? Math.max(0, n - P.deadband) / n : 0);
    this.v = add(this.v, scale(aw, dt));
    if (still && P.zupt) this.v = scale(this.v, Math.exp(-dt / 0.04));
    if (P.vel_tau > 0) this.v = scale(this.v, Math.exp(-dt / P.vel_tau));
    this.p = add(this.p, scale(this.v, dt));
    if (P.pos_tau > 0) this.p = scale(this.p, Math.exp(-dt / P.pos_tau));
    const r = norm(this.p);
    if (r > P.max_range) {
      const radial = scale(this.p, 1 / r), out = dot(this.v, radial);
      this.p = scale(radial, P.max_range);
      if (out > 0) this.v = sub(this.v, scale(radial, out));
    }
  }
  rotate(Rz) {
    this.p = matVec(Rz, this.p);
    this.v = matVec(Rz, this.v);
    this.residual = matVec(Rz, this.residual);
  }
}
