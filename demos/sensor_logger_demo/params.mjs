// Every tunable parameter, as the page shows and edits it, and the filters it describes.

const ACC_GATE_HELP = 'Accelerometer corrections fade out as |a| moves away from g by this much and stop beyond it.';
const MAG_GATE_HELP = 'Skip magnetometer samples whose strength differs from the calibrated field by more than this fraction (nearby metal or magnets).';

// `log` sliders move in equal ratios instead of equal steps.
const KALMAN = [
  { name: 'gyro_noise', label: 'Gyro noise', default: 0.01, min: 0.0005, max: 0.5, step: 0.0005, unit: 'rad/√s', log: true,
    help: 'Angle random walk assumed for the gyro. Raise it to lean on the accelerometer and magnetometer; lower it to trust the gyro.' },
  { name: 'bias_walk', label: 'Gyro bias drift', default: 0.0003, min: 0.00001, max: 0.01, step: 0.00001, unit: 'rad/s/√s', log: true,
    help: 'How fast the filter lets its gyro-bias estimate wander.' },
  { name: 'acc_noise', label: 'Accel noise', default: 1, min: 0.01, max: 10, step: 0.01, unit: 'm/s²', log: true,
    help: 'Accelerometer measurement noise. Larger means slower, smoother tilt correction.' },
  { name: 'acc_adapt', label: 'Accel motion inflation', default: 6, min: 0, max: 50, step: 0.5, unit: '×',
    help: "Adds this many times the |a| - g mismatch to the accelerometer noise, so shaking the phone doesn't tilt the model." },
  { name: 'mag_noise', label: 'Heading noise', default: 5, min: 0.2, max: 90, step: 0.1, unit: '°', log: true,
    help: 'Uncertainty of each magnetometer heading measurement (9-axis only).' },
  { name: 'acc_gate', label: 'Accel rejection', default: 3, min: 0.2, max: 20, step: 0.1, unit: 'm/s²',
    help: 'Ignore accelerometer samples whose |a| differs from g by more than this.' },
  { name: 'mag_gate', label: 'Mag trust window', default: 0.25, min: 0.05, max: 2, step: 0.05, unit: '× field',
    help: MAG_GATE_HELP },
];
export const PARAMS = {
  complementary: [
    { name: 'tau_acc', label: 'Tilt correction time', default: 1, min: 0.05, max: 10, step: 0.05, unit: 's', log: true,
      help: 'How fast the accelerometer pulls roll and pitch back to gravity. Shorter fixes drift sooner but lets hand acceleration tilt the model.' },
    { name: 'tau_mag', label: 'Heading correction time', default: 2, min: 0.1, max: 30, step: 0.1, unit: 's', log: true,
      help: 'How fast the magnetometer pulls the heading to magnetic north (9-axis only).' },
    { name: 'bias_gain', label: 'Gyro bias learning', default: 0.02, min: 0, max: 0.5, step: 0.005,
      help: 'Integral gain that slowly learns the gyro offset from the correction error. 0 turns it off.' },
    { name: 'acc_gate', label: 'Accel trust window', default: 1.5, min: 0.1, max: 10, step: 0.1, unit: 'm/s²',
      help: ACC_GATE_HELP },
    { name: 'mag_gate', label: 'Mag trust window', default: 0.25, min: 0.05, max: 2, step: 0.05, unit: '× field',
      help: MAG_GATE_HELP },
  ],
  madgwick: [
    { name: 'beta', label: 'Beta', default: 0.05, min: 0.001, max: 1, step: 0.001, unit: 'rad/s', log: true,
      help: 'Gradient-descent step. Larger converges faster and fights drift; smaller is smoother and less disturbed by hand acceleration.' },
    { name: 'zeta', label: 'Zeta (gyro drift)', default: 0, min: 0, max: 0.1, step: 0.001, unit: 'rad/s',
      help: "Gyro bias drift compensation from Madgwick's MARG paper. 0 turns it off." },
    { name: 'acc_gate', label: 'Accel trust window', default: 2, min: 0.1, max: 10, step: 0.1, unit: 'm/s²',
      help: ACC_GATE_HELP },
    { name: 'mag_gate', label: 'Mag trust window', default: 0.25, min: 0.05, max: 2, step: 0.05, unit: '× field',
      help: MAG_GATE_HELP },
  ],
  ekf: KALMAN,
  ukf: [
    ...KALMAN,
    { name: 'alpha', label: 'Sigma spread (α)', default: 1, min: 0.05, max: 2, step: 0.05,
      help: 'Spread of the sigma points around the mean.' },
    { name: 'beta_ut', label: 'Prior shape (β)', default: 2, min: 0, max: 4, step: 0.1,
      help: 'Distribution parameter for the covariance weights; 2 is optimal for Gaussian errors.' },
    { name: 'kappa', label: 'Secondary scale (κ)', default: 0, min: -3, max: 6, step: 0.5,
      help: 'Extra sigma-point scaling; keep it at 0 unless you know you need it.' },
  ],
  position: [
    { name: 'enabled', label: 'Estimate position', default: true, kind: 'bool',
      help: 'Double-integrate linear acceleration so the model moves with the phone.' },
    { name: 'gain', label: 'Motion scale', default: 1, min: 0.1, max: 5, step: 0.1, unit: '×',
      help: 'Multiplies the displayed translation (1 = true size).' },
    { name: 'vel_tau', label: 'Velocity damping', default: 0.6, min: 0.05, max: 10, step: 0.05, unit: 's', log: true,
      help: 'Velocity decays to zero with this time constant; the main defence against drift.' },
    { name: 'pos_tau', label: 'Return to centre', default: 1.5, min: 0, max: 30, step: 0.1, unit: 's',
      help: 'Position eases back to the origin with this time constant. 0 turns it off.' },
    { name: 'deadband', label: 'Accel deadband', default: 0.12, min: 0, max: 1, step: 0.01, unit: 'm/s²',
      help: 'Linear accelerations smaller than this are ignored.' },
    { name: 'zupt', label: 'Zero velocity when still', default: true, kind: 'bool',
      help: 'Snap velocity to zero whenever the phone is detected as still.' },
    { name: 'bias_learn', label: 'Learn residual at rest', default: true, kind: 'bool',
      help: 'While the phone lies motionless, learn the leftover acceleration caused by small tilt errors and subtract it.' },
    { name: 'still_gyro', label: 'Still threshold, gyro', default: 0.12, min: 0.01, max: 1, step: 0.01, unit: 'rad/s',
      help: 'Rotation rate below which the phone counts as still.' },
    { name: 'still_acc', label: 'Still threshold, accel', default: 0.3, min: 0.02, max: 3, step: 0.01, unit: 'm/s²',
      help: 'Linear acceleration below which the phone counts as still.' },
    { name: 'still_time', label: 'Still time', default: 0.2, min: 0.02, max: 2, step: 0.01, unit: 's',
      help: 'How long both thresholds must hold before the phone counts as still.' },
    { name: 'max_range', label: 'Range limit', default: 0.8, min: 0.1, max: 5, step: 0.1, unit: 'm',
      help: 'The model never wanders further than this from the centre.' },
  ],
  calibration: [
    { name: 'learn_gyro', label: 'Refine gyro bias when resting', default: true, kind: 'bool',
      help: 'Whenever the phone lies motionless, slowly re-measure the gyro offset.' },
    { name: 'learn_g', label: 'Refine gravity when resting', default: true, kind: 'bool',
      help: 'Whenever the phone lies motionless, re-measure the size of g.' },
    { name: 'auto_mag', label: 'Auto-calibrate magnetometer', default: true, kind: 'bool',
      help: "Fit the magnetometer offset in the background once you've turned the phone through enough directions. A manual calibration takes precedence." },
  ],
};

export const FILTER_INFO = [
  { key: 'complementary', title: 'Complementary', short: 'Fixed time constants',
    description: 'Integrates the gyro and nudges the result toward gravity and north with fixed time constants.' },
  { key: 'madgwick', title: 'Madgwick', short: 'Gradient descent',
    description: 'Gradient-descent fusion (Madgwick 2010): one gain, cheap, popular on microcontrollers.' },
  { key: 'ekf', title: 'EKF', short: 'Extended Kalman',
    description: 'Error-state extended Kalman filter: orientation plus gyro bias, linearised corrections.' },
  { key: 'ukf', title: 'UKF', short: 'Unscented Kalman',
    description: 'Unscented Kalman filter on the same error state; sigma points instead of Jacobians.' },
];

/** The parameters' current values, `values[group][name]`. */
export class ParamStore {
  constructor() {
    this.values = Object.fromEntries(Object.keys(PARAMS).map((group) => [group, {}]));
    for (const group of Object.keys(PARAMS)) this.reset(group);
  }
  /** Set one value, clamped to its range. Returns the value it took. */
  set(group, name, value) {
    const spec = PARAMS[group]?.find((p) => p.name === name);
    if (!spec) throw new Error(`Unknown parameter ${group}.${name}`);
    if (spec.kind === 'bool') value = Boolean(value);
    else if (Number.isFinite(value)) value = Math.min(spec.max, Math.max(spec.min, value));
    else throw new Error('Value must be a number');
    this.values[group][name] = value;
    return value;
  }
  /** Back to the defaults, in place: the filters keep a reference to their group. */
  reset(group) {
    for (const p of PARAMS[group]) this.values[group][p.name] = p.default;
  }
  /** Take saved values, skipping any that no longer fit. */
  load(saved) {
    for (const [group, values] of Object.entries(saved || {})) {
      for (const [name, value] of Object.entries(values || {})) {
        try { this.set(group, name, value); } catch { /* a parameter that has since changed */ }
      }
    }
  }
}
