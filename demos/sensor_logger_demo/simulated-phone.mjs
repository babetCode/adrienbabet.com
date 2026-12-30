// A simulated phone in someone's hand, with realistic noise, gyro bias, accelerometer bias
// and magnetometer hard and soft iron. It plays along with the calibration wizard: it lies
// still for the first step and tumbles for the second.
import {
  add, G0, matVec, mul, qAxis, qConj, qFromZxy, qMul, qSlerp, qToR, qToRotvec, qYaw, radians, rotZ, scale, sub, transpose,
} from './math.mjs';

const RATES = { acc: 100, gyr: 100, mag: 50 }; // Hz
const NOISE = { acc: 0.02, gyr: 0.004, mag: 0.35 };
const ACC_BIAS = [0.04, -0.03, 0.05];
const GYR_BIAS = [0.011, -0.007, 0.004];
const HARD_IRON = [28, -17, -46];
const SOFT_IRON = [1.04, 0.97, 1];
const DIP = radians(61);
const FIELD = scale([0, Math.cos(DIP), -Math.sin(DIP)], 47); // µT, in the world frame
const HEADING = radians(-35); // the simulated person faces 35° east of north

const smoothstep = (x) => { x = Math.min(1, Math.max(0, x)); return x * x * (3 - 2 * x); };

/** Standard normal numbers, the same ones every time. */
function gaussian(seed) {
  const uniform = () => { // mulberry32
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return () => Math.sqrt(-2 * Math.log(1 - uniform())) * Math.cos(2 * Math.PI * uniform());
}

// Where the phone is at time t, as [orientation, position in metres].
const MOTIONS = {
  /** 7 s of waving, then 2 s held still. */
  normal(t) {
    const phase = t % 9, env = smoothstep(phase / 0.8) * (1 - smoothstep((phase - 6.2) / 0.8));
    const yaw = HEADING + env * (0.55 * Math.sin(0.37 * t) + 0.22 * Math.sin(0.95 * t + 1));
    const pitch = radians(52) + env * (0.32 * Math.sin(0.58 * t + 0.5) + 0.12 * Math.sin(1.7 * t));
    const roll = env * (0.45 * Math.sin(0.47 * t + 2) + 0.15 * Math.sin(1.35 * t + 0.3));
    const p = [0.16 * Math.sin(1.9 * t) + 0.05 * Math.sin(4.3 * t + 1), 0.07 * Math.sin(1.25 * t + 1), 0.09 * Math.sin(2.7 * t + 0.4)];
    return [qFromZxy(yaw, pitch, roll), matVec(rotZ(HEADING), scale(p, env))];
  },
  still: () => [qYaw(HEADING), [0, 0, -0.12]],
  tumble: (t) => [qMul(qMul(qYaw(HEADING + 0.9 * t), qAxis(0, 0.63 * t)), qAxis(1, 0.41 * t)), [0, 0, 0]],
};

export class SimulatedPhone {
  kind = 'demo';
  link = { state: 'waiting', message: 'Demo: a simulated phone with realistic noise, gyro bias and magnetometer offsets.' };
  sensors = { acc: true, gyr: true, mag: true };
  settled = true; // `sensors` won't change
  magCalibrated = false;

  /** `clock` returns seconds; tests pass their own. */
  constructor(clock = () => performance.now() / 1000) {
    const start = clock();
    this.now = () => clock() - start;
    this.normal = gaussian(7);
    this.next = { acc: 0.0031, gyr: 0.0057, mag: 0.0113 }; // each sensor's next sample time
    this.motion = MOTIONS.normal;
    this.motionName = 'normal';
  }
  close() {}
  setMotion(name) {
    if (name === this.motionName) return;
    const from = this.motion, to = MOTIONS[name], start = this.now();
    this.motionName = name;
    this.motion = (t) => {
      const w = smoothstep((t - start) / 1.2);
      if (w >= 1) return to(t);
      const [qa, pa] = from(t), [qb, pb] = to(t);
      return [qSlerp(qa, qb, w), add(pa, scale(sub(pb, pa), w))];
    };
    // Drop the finished blend, so changes of motion don't pile up.
    this.blend = { until: start + 1.3, to };
  }
  measure(sensor, t) {
    const [q, p] = this.motion(t), Rt = transpose(qToR(q));
    if (sensor === 'gyr') {
      const h = 0.002;
      return add(scale(qToRotvec(qMul(qConj(this.motion(t - h)[0]), this.motion(t + h)[0])), 1 / (2 * h)), GYR_BIAS);
    }
    if (sensor === 'acc') {
      const h = 0.004, before = this.motion(t - h)[1], after = this.motion(t + h)[1];
      const a = p.map((v, i) => (after[i] - 2 * v + before[i]) / (h * h));
      return add(matVec(Rt, add(a, [0, 0, G0])), ACC_BIAS);
    }
    return add(mul(SOFT_IRON, matVec(Rt, FIELD)), HARD_IRON);
  }
  /** The samples since the last poll: { acc, gyr, mag: [[t, x, y, z], …], truth }, or null. */
  poll() {
    const now = this.now(), batch = {};
    let latest = null;
    for (const [sensor, rate] of Object.entries(RATES)) {
      if (now - this.next[sensor] > 2) this.next[sensor] = now - 0.05; // the computer slept; skip ahead
      const rows = batch[sensor] = [];
      while (this.next[sensor] <= now) {
        const t = this.next[sensor];
        rows.push([t, ...this.measure(sensor, t).map((v) => v + NOISE[sensor] * this.normal())]);
        this.next[sensor] = t + (1 + 0.02 * this.normal()) / rate;
        latest = Math.max(latest ?? t, t);
      }
    }
    if (this.blend && now > this.blend.until + 0.1) {
      this.motion = this.blend.to;
      this.blend = null;
    }
    if (latest === null) return null;
    batch.truth = this.motion(latest);
    return batch;
  }
}
