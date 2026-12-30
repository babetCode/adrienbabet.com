// Vectors, quaternions and small dense matrices, as plain arrays.
//
// Hamilton quaternions [w, x, y, z]; q rotates body -> world, so v_world = R(q) v_body. The
// world frame is ENU: x east, y north, z up. The phone (body) frame is Sensor Logger's
// standardised one: x right, y towards the top edge, z out of the screen.

export const G0 = 9.80665;
const SQ12 = Math.SQRT1_2;
// "Forward" for a hand-held phone in its own frame: halfway between the top edge (+y, forward
// when the phone lies flat) and the back (-z, forward when you hold it upright facing you).
// Used to zero the displayed heading.
const FWD_BODY = [0, SQ12, -SQ12];

export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
export const radians = (deg) => deg * Math.PI / 180;
export const degrees = (rad) => rad * 180 / Math.PI;
export const wrapPi = (a) => ((a + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;

// ---------------------------------------------------------------- vectors
export const add = (a, b) => a.map((v, i) => v + b[i]);
export const sub = (a, b) => a.map((v, i) => v - b[i]);
export const mul = (a, b) => a.map((v, i) => v * b[i]);
export const scale = (a, s) => a.map((v) => v * s);
export const dot = (a, b) => a.reduce((sum, v, i) => sum + v * b[i], 0);
export const norm = (a) => Math.sqrt(dot(a, a));
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const mean = (list) => list.reduce((sum, v) => sum + v, 0) / list.length;
/** Population standard deviation. */
export function std(list) {
  const m = mean(list);
  return Math.sqrt(mean(list.map((v) => (v - m) ** 2)));
}
export function median(list) {
  const s = [...list].sort((a, b) => a - b), n = s.length;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}
/** Mean of a list of points, per axis. */
export const centroid = (points) => [0, 1, 2].map((i) => mean(points.map((p) => p[i])));

// ---------------------------------------------------------------- quaternions
export const qMul = ([aw, ax, ay, az], [bw, bx, by, bz]) => [
  aw * bw - ax * bx - ay * by - az * bz,
  aw * bx + ax * bw + ay * bz - az * by,
  aw * by - ax * bz + ay * bw + az * bx,
  aw * bz + ax * by - ay * bx + az * bw,
];
export const qConj = ([w, x, y, z]) => [w, -x, -y, -z];
export function qNormalize(q) {
  const n = norm(q);
  if (!(n >= 1e-12) || !Number.isFinite(n)) return [1, 0, 0, 0];
  return scale(q, q[0] >= 0 ? 1 / n : -1 / n);
}
export function qFromRotvec(v) {
  const th = norm(v);
  if (th < 1e-9) return qNormalize([1, 0.5 * v[0], 0.5 * v[1], 0.5 * v[2]]);
  const s = Math.sin(0.5 * th) / th;
  return [Math.cos(0.5 * th), v[0] * s, v[1] * s, v[2] * s];
}
export function qToRotvec(q) {
  const [w, ...v] = q[0] < 0 ? scale(q, -1) : q;
  const s = norm(v);
  return scale(v, s < 1e-9 ? 2 : 2 * Math.atan2(s, w) / s);
}
export function qToR([w, x, y, z]) {
  const xx = x * x, yy = y * y, zz = z * z, xy = x * y, xz = x * z, yz = y * z, wx = w * x, wy = w * y, wz = w * z;
  return [
    [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
    [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
    [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
  ];
}
export function qFromR(R) {
  const tr = R[0][0] + R[1][1] + R[2][2];
  let s;
  if (tr > 0) {
    s = Math.sqrt(tr + 1) * 2;
    return qNormalize([0.25 * s, (R[2][1] - R[1][2]) / s, (R[0][2] - R[2][0]) / s, (R[1][0] - R[0][1]) / s]);
  }
  if (R[0][0] > R[1][1] && R[0][0] > R[2][2]) {
    s = Math.sqrt(1 + R[0][0] - R[1][1] - R[2][2]) * 2;
    return qNormalize([(R[2][1] - R[1][2]) / s, 0.25 * s, (R[0][1] + R[1][0]) / s, (R[0][2] + R[2][0]) / s]);
  }
  if (R[1][1] > R[2][2]) {
    s = Math.sqrt(1 + R[1][1] - R[0][0] - R[2][2]) * 2;
    return qNormalize([(R[0][2] - R[2][0]) / s, (R[0][1] + R[1][0]) / s, 0.25 * s, (R[1][2] + R[2][1]) / s]);
  }
  s = Math.sqrt(1 + R[2][2] - R[0][0] - R[1][1]) * 2;
  return qNormalize([(R[1][0] - R[0][1]) / s, (R[0][2] + R[2][0]) / s, (R[1][2] + R[2][1]) / s, 0.25 * s]);
}
/** R(q) v without building the matrix. */
export function qRotate(q, v) {
  const u = q.slice(1), t = scale(cross(u, v), 2), c = cross(u, t);
  return [0, 1, 2].map((i) => v[i] + q[0] * t[i] + c[i]);
}
/** Rotation about world z, counter-clockwise seen from above. */
export const qYaw = (angle) => [Math.cos(0.5 * angle), 0, 0, Math.sin(0.5 * angle)];
export function qAxis(axis, angle) {
  const q = [Math.cos(0.5 * angle), 0, 0, 0];
  q[1 + axis] = Math.sin(0.5 * angle);
  return q;
}
export function qSlerp(a, b, t) {
  a = qNormalize(a);
  b = qNormalize(b);
  let d = dot(a, b);
  if (d < 0) { b = scale(b, -1); d = -d; }
  if (d > 0.9995) return qNormalize(add(a, scale(sub(b, a), t)));
  const th = Math.acos(Math.min(1, d)), s = Math.sin(th);
  return qNormalize(add(scale(a, Math.sin((1 - t) * th) / s), scale(b, Math.sin(t * th) / s)));
}
/** Angle in radians between two orientations. */
export function qAngle(a, b) {
  const [w, ...v] = qMul(qConj(a), b);
  return 2 * Math.atan2(norm(v), Math.abs(w));
}
/** World "up" in the body frame: the third row of R. */
export const upInBody = ([w, x, y, z]) => [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)];
/** Compass heading (radians, clockwise from north) of the phone's forward direction. */
export function forwardHeading(q) {
  const f = qRotate(q, FWD_BODY);
  return Math.atan2(f[0], f[1]);
}
/**
 * [pitch, roll, yaw] in radians for R = Rz(-yaw) Rx(pitch) Ry(roll). Pitch: top edge up is
 * positive. Roll: right side down is positive. Yaw: clockwise seen from above is positive,
 * like a compass heading. Singular when the phone stands exactly upright.
 */
export function eulerZxy(q) {
  const R = qToR(q);
  return [Math.asin(clamp(R[2][1], -1, 1)), Math.atan2(-R[2][0], R[2][2]), -Math.atan2(-R[0][1], R[1][1])];
}
export const qFromZxy = (yawCcw, pitch, roll) => qMul(qMul(qYaw(yawCcw), qAxis(0, pitch)), qAxis(1, roll));

/**
 * Orientation from one accelerometer (and optionally magnetometer) sample. Without a
 * magnetometer, the heading makes the phone's forward direction point along world +y.
 */
export function triad(acc, mag = null) {
  const up = scale(acc, 1 / norm(acc));
  let east = null, north;
  if (mag) {
    const e = cross(mag, up), n = norm(e);
    if (n > 1e-6) east = scale(e, 1 / n);
  }
  if (east) north = cross(up, east);
  else {
    let f = sub(FWD_BODY, scale(up, dot(FWD_BODY, up)));
    if (norm(f) < 1e-6) f = sub([0, 1, 0], scale(up, up[1]));
    north = scale(f, 1 / norm(f));
    east = cross(north, up);
  }
  return qFromR([east, north, up]);
}

// ---------------------------------------------------------------- matrices (arrays of rows)
export const zeros = (rows, cols) => Array.from({ length: rows }, () => new Array(cols).fill(0));
export const diag = (values) => values.map((v, i) => values.map((_, j) => (i === j ? v : 0)));
export const identity = (n) => diag(new Array(n).fill(1));
export const transpose = (A) => A[0].map((_, j) => A.map((row) => row[j]));
export const matAdd = (A, B) => A.map((row, i) => add(row, B[i]));
export const matSub = (A, B) => A.map((row, i) => sub(row, B[i]));
export const matScale = (A, s) => A.map((row) => scale(row, s));
export const matVec = (A, v) => A.map((row) => dot(row, v));
export function matMul(A, B) {
  const out = zeros(A.length, B[0].length);
  for (let i = 0; i < A.length; i++) {
    for (let k = 0; k < B.length; k++) {
      const a = A[i][k];
      if (a !== 0) for (let j = 0; j < B[0].length; j++) out[i][j] += a * B[k][j];
    }
  }
  return out;
}
export const symmetrize = (A) => A.map((row, i) => row.map((v, j) => 0.5 * (v + A[j][i])));
export const skew = ([x, y, z]) => [[0, -z, y], [z, 0, -x], [-y, x, 0]];
export const rotZ = (angle) => {
  const c = Math.cos(angle), s = Math.sin(angle);
  return [[c, -s, 0], [s, c, 0], [0, 0, 1]];
};
/** Solve A X = B (B a matrix) by Gaussian elimination with pivoting; null if A is singular. */
export function solve(A, B) {
  const n = A.length, M = A.map((row, i) => [...row, ...B[i]]);
  const size = Math.max(...A.flat().map(Math.abs));
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (!(Math.abs(M[p][c]) > 1e-13 * size)) return null;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r][c] / M[c][c];
      if (f !== 0) for (let j = c; j < M[r].length; j++) M[r][j] -= f * M[c][j];
    }
  }
  return M.map((row, i) => row.slice(n).map((v) => v / row[i]));
}
/** Lower-triangular L with L Lᵀ = A; null if A is not positive definite. */
export function cholesky(A) {
  const n = A.length, L = zeros(n, n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = A[i][j];
      for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      if (i !== j) L[i][j] = s / L[j][j];
      else if (s > 0) L[i][i] = Math.sqrt(s);
      else return null;
    }
  }
  return L;
}
/** Least-squares solution x of rows·x = b, by the normal equations; null if they are singular. */
export function leastSquares(rows, b) {
  const n = rows[0].length, AtA = zeros(n, n), Atb = zeros(n, 1);
  rows.forEach((row, r) => {
    for (let i = 0; i < n; i++) {
      Atb[i][0] += row[i] * b[r];
      for (let j = 0; j < n; j++) AtA[i][j] += row[i] * row[j];
    }
  });
  const x = solve(AtA, Atb);
  return x && x.map(([v]) => v);
}
