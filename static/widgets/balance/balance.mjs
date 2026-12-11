/* balance.mjs: the interactive figures of sites/math/balance.md, as MyST anywidgets.
 *
 * Every {anywidget} on that page loads this one file with a different "view" in its
 * model. MyST copies the file to a content-hashed URL, so all of them import the
 * same module instance and share the state below: picking a person in the controls
 * updates every figure.
 *
 * The numbers come from the Human Balance Evaluation Database (HBEDB), measured in
 * advance by scripts/balance_data.mjs with this same code (Core, P3 and Data are
 * exported for it) and served from /data/balance/. Readers can also load their own
 * HBEDB files, which are measured here in the browser.
 *
 * Nothing touches the DOM at load time, so the script can import this in Node.
 */

/* ======================= Core: signal processing, statistics, parsers, canvas plots ======================= */
const Core = (() => {
  'use strict';
  const TAU = Math.PI * 2;
  const isFiniteNum = (v) => typeof v === 'number' && Number.isFinite(v);

  /* ---------------- descriptive statistics ---------------- */
  function nanmean(a, i0 = 0, i1 = a.length) {
    let s = 0, n = 0;
    for (let i = i0; i < i1; i++) { const v = a[i]; if (v === v && v !== Infinity && v !== -Infinity) { s += v; n++; } }
    return n ? s / n : NaN;
  }
  function nanstd(a, i0 = 0, i1 = a.length) {
    const m = nanmean(a, i0, i1); let s = 0, n = 0;
    for (let i = i0; i < i1; i++) { const v = a[i]; if (v === v && Number.isFinite(v)) { s += (v - m) * (v - m); n++; } }
    return n > 1 ? Math.sqrt(s / (n - 1)) : NaN;
  }
  function finite(a) { const out = []; for (let i = 0; i < a.length; i++) { const v = a[i]; if (Number.isFinite(v)) out.push(v); } return out; }
  function quantile(a, q) {
    const v = finite(a).sort((x, y) => x - y);
    if (!v.length) return NaN;
    const pos = (v.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos);
    return v[lo] + (v[hi] - v[lo]) * (pos - lo);
  }
  const median = (a) => quantile(a, 0.5);
  function mad(a) { const m = median(a); return median(Array.from(a, (v) => Math.abs(v - m))); }
  function sum(a) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s; }

  /* Small dense linear solve (Gaussian elimination with partial pivoting). */
  function solve(A, b) {
    const n = b.length, M = A.map((r) => Float64Array.from(r)), x = Float64Array.from(b);
    for (let c = 0; c < n; c++) {
      let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      if (Math.abs(M[p][c]) < 1e-14) return null;
      [M[c], M[p]] = [M[p], M[c]]; [x[c], x[p]] = [x[p], x[c]];
      for (let r = c + 1; r < n; r++) { const f = M[r][c] / M[c][c]; if (!f) continue; for (let k = c; k < n; k++) M[r][k] -= f * M[c][k]; x[r] -= f * x[c]; }
    }
    for (let r = n - 1; r >= 0; r--) { let s = x[r]; for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k]; x[r] = s / M[r][r]; }
    return x;
  }
  /* Ordinary least squares on column vectors; rows with any NaN (or mask false) are skipped. */
  function lstsq(cols, y, mask) {
    const k = cols.length, n = y.length, A = Array.from({ length: k }, () => new Float64Array(k)), b = new Float64Array(k);
    let used = 0;
    for (let i = 0; i < n; i++) {
      if (mask && !mask[i]) continue;
      const yi = y[i]; if (!Number.isFinite(yi)) continue;
      let ok = true; for (let c = 0; c < k; c++) if (!Number.isFinite(cols[c][i])) { ok = false; break; }
      if (!ok) continue;
      used++;
      for (let r = 0; r < k; r++) { const xr = cols[r][i]; b[r] += xr * yi; for (let c = r; c < k; c++) A[r][c] += xr * cols[c][i]; }
    }
    for (let r = 0; r < k; r++) for (let c = 0; c < r; c++) A[r][c] = A[c][r];
    const beta = used >= k ? solve(A, b) : null;
    if (!beta) return { beta: null, rss: NaN, r2: NaN, n: used };
    let rss = 0, ym = 0, m = 0;
    const fit = new Float64Array(n).fill(NaN);
    for (let i = 0; i < n; i++) {
      let f = 0; let ok = true;
      for (let c = 0; c < k; c++) { const v = cols[c][i]; if (!Number.isFinite(v)) { ok = false; break; } f += beta[c] * v; }
      if (ok) fit[i] = f;
      if ((mask && !mask[i]) || !ok || !Number.isFinite(y[i])) continue;
      rss += (y[i] - f) ** 2; ym += y[i]; m++;
    }
    ym /= m; let tss = 0;
    for (let i = 0; i < n; i++) { if ((mask && !mask[i]) || !Number.isFinite(y[i]) || !Number.isFinite(fit[i])) continue; tss += (y[i] - ym) ** 2; }
    return { beta, rss, r2: tss > 0 ? 1 - rss / tss : NaN, n: m, fit };
  }
  function linreg(x, y) {
    const r = lstsq([Array.from(x, () => 1), x], y);
    return r.beta ? { intercept: r.beta[0], slope: r.beta[1], r2: r.r2, n: r.n } : { intercept: NaN, slope: NaN, r2: NaN, n: r.n };
  }
  function pearson(x, y) {
    let n = 0, mx = 0, my = 0;
    for (let i = 0; i < x.length; i++) if (Number.isFinite(x[i]) && Number.isFinite(y[i])) { mx += x[i]; my += y[i]; n++; }
    if (n < 3) return NaN; mx /= n; my /= n;
    let sxy = 0, sxx = 0, syy = 0;
    for (let i = 0; i < x.length; i++) if (Number.isFinite(x[i]) && Number.isFinite(y[i])) { const a = x[i] - mx, b = y[i] - my; sxy += a * b; sxx += a * a; syy += b * b; }
    return sxx > 0 && syy > 0 ? sxy / Math.sqrt(sxx * syy) : NaN;
  }

  /* ---------------- deterministic randomness ---------------- */
  function rng(seed) {
    let s = (seed >>> 0) || 1;
    const u = () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    let spare = null;
    const n = () => { if (spare !== null) { const v = spare; spare = null; return v; } let a = 0; while (a === 0) a = u(); const b = u(); const r = Math.sqrt(-2 * Math.log(a)); spare = r * Math.sin(TAU * b); return r * Math.cos(TAU * b); };
    return { u, n };
  }
  /* A fixed table of Gaussian draws for cheap per-sample noise in synthetic streams. */
  const GTAB_BITS = 16, GTAB = (() => { const g = rng(20240611), t = new Float32Array(1 << GTAB_BITS); for (let i = 0; i < t.length; i++) t[i] = g.n(); return t; })();
  function hashIndex(i, salt) { let h = Math.imul((i | 0) ^ Math.imul(salt | 0, 0x9E3779B1), 0x85EBCA6B); h ^= h >>> 13; h = Math.imul(h, 0xC2B2AE35); h ^= h >>> 16; return h >>> 0; }
  const gaussAt = (i, salt) => GTAB[hashIndex(i, salt) & ((1 << GTAB_BITS) - 1)];

  /* ---------------- FFT and spectra ---------------- */
  const nextPow2 = (n) => { let p = 1; while (p < n) p <<= 1; return p; };
  const fftCache = new Map();
  function fftTables(n) {
    let t = fftCache.get(n); if (t) return t;
    const lv = Math.round(Math.log2(n)); if ((1 << lv) !== n) throw new Error('FFT length must be a power of two');
    const cos = new Float64Array(n >> 1), sin = new Float64Array(n >> 1), rev = new Uint32Array(n);
    for (let i = 0; i < n >> 1; i++) { cos[i] = Math.cos(TAU * i / n); sin[i] = Math.sin(TAU * i / n); }
    for (let i = 0; i < n; i++) { let r = 0, x = i; for (let j = 0; j < lv; j++) { r = (r << 1) | (x & 1); x >>>= 1; } rev[i] = r; }
    t = { cos, sin, rev }; fftCache.set(n, t); return t;
  }
  function fft(re, im, inverse = false) {
    const n = re.length, { cos, sin, rev } = fftTables(n);
    for (let i = 0; i < n; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
    for (let size = 2; size <= n; size <<= 1) {
      const half = size >> 1, step = n / size;
      for (let i = 0; i < n; i += size) {
        for (let j = i, k = 0; j < i + half; j++, k += step) {
          const c = cos[k], s = inverse ? sin[k] : -sin[k], a = j + half;
          const tr = re[a] * c - im[a] * s, ti = re[a] * s + im[a] * c;
          re[a] = re[j] - tr; im[a] = im[j] - ti; re[j] += tr; im[j] += ti;
        }
      }
    }
    if (inverse) for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
  }
  const winCache = new Map();
  function hann(n) { let w = winCache.get(n); if (w) return w; w = new Float64Array(n); for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos(TAU * i / n); winCache.set(n, w); return w; }
  /* Welch PSD (one-sided density, Hann window, mean-removed segments) matching scipy.signal.welch defaults. */
  function welch(x, fs, opt = {}) {
    const n = x.length, nper = Math.min(opt.nperseg || 256, n), nover = opt.noverlap ?? (nper >> 1), nfft = opt.nfft || nextPow2(nper);
    const w = hann(nper); let wss = 0; for (let i = 0; i < nper; i++) wss += w[i] * w[i];
    const step = nper - nover, nseg = n >= nper ? Math.floor((n - nper) / step) + 1 : 0, nf = (nfft >> 1) + 1;
    const p = new Float64Array(nf), f = new Float64Array(nf), re = new Float64Array(nfft), im = new Float64Array(nfft);
    for (let k = 0; k < nf; k++) f[k] = k * fs / nfft;
    let used = 0;
    for (let s = 0; s < nseg; s++) {
      const off = s * step; let m = 0, bad = false;
      for (let i = 0; i < nper; i++) { const v = x[off + i]; if (!Number.isFinite(v)) { bad = true; break; } m += v; }
      if (bad) continue; m /= nper;
      re.fill(0); im.fill(0);
      for (let i = 0; i < nper; i++) re[i] = (x[off + i] - m) * w[i];
      fft(re, im);
      for (let k = 0; k < nf; k++) p[k] += re[k] * re[k] + im[k] * im[k];
      used++;
    }
    if (!used) { p.fill(NaN); return { f, p, nseg: 0 }; }
    const sc = 1 / (fs * wss * used);
    for (let k = 0; k < nf; k++) p[k] *= sc * (k === 0 || k === nf - 1 ? 1 : 2);
    return { f, p, nseg: used };
  }
  function bandPower(f, p, lo, hi) { let s = 0; const df = f[1] - f[0]; for (let k = 0; k < f.length; k++) if (f[k] >= lo && f[k] < hi) s += p[k]; return s * df; }
  /* Hann-windowed, zero-padded periodogram (power spectrum, arbitrary units) for peak-shape measures. */
  function periodogram(x, fs, nfft) {
    const n = x.length; nfft = nfft || nextPow2(n * 4);
    const re = new Float64Array(nfft), im = new Float64Array(nfft), m = nanmean(x);
    for (let i = 0; i < n; i++) { const v = x[i]; re[i] = Number.isFinite(v) ? (v - m) * (0.5 - 0.5 * Math.cos(TAU * i / n)) : 0; }
    fft(re, im);
    const nf = (nfft >> 1) + 1, f = new Float64Array(nf), p = new Float64Array(nf);
    for (let k = 0; k < nf; k++) { f[k] = k * fs / nfft; p[k] = re[k] * re[k] + im[k] * im[k]; }
    return { f, p };
  }

  /* ---------------- IIR filters (Butterworth as cascaded biquads, bilinear with prewarp) ---------------- */
  function butter(order, fc, fs, type = 'low') {
    if (type === 'band') return [...butter(order, fc[0], fs, 'high'), ...butter(order, fc[1], fs, 'low')];
    const K = Math.tan(Math.PI * fc / fs), K2 = K * K, secs = [];
    for (let k = 1; k <= order >> 1; k++) {
      const Q = 1 / (2 * Math.sin(Math.PI * (2 * k - 1) / (2 * order))), nrm = 1 / (1 + K / Q + K2);
      const a1 = 2 * (K2 - 1) * nrm, a2 = (1 - K / Q + K2) * nrm;
      if (type === 'low') { const b0 = K2 * nrm; secs.push([b0, 2 * b0, b0, a1, a2]); } else { secs.push([nrm, -2 * nrm, nrm, a1, a2]); }
    }
    if (order & 1) {
      const nrm = 1 / (1 + K), a1 = (K - 1) * nrm;
      if (type === 'low') secs.push([K * nrm, K * nrm, 0, a1, 0]); else secs.push([nrm, -nrm, 0, a1, 0]);
    }
    return secs;
  }
  function sosGainDC(s) { return (s[0] + s[1] + s[2]) / (1 + s[3] + s[4]); }
  function sosfilt(sos, x, x0) {
    let y = Float64Array.from(x);
    let g = 1;
    for (const s of sos) {
      const [b0, b1, b2, a1, a2] = s; let z1 = 0, z2 = 0;
      if (x0 !== undefined) { const xin = x0 * g, gs = sosGainDC(s), yout = xin * gs; z1 = yout - b0 * xin; z2 = b2 * xin - a2 * yout; g *= gs; }
      for (let i = 0; i < y.length; i++) { const xi = y[i], yi = b0 * xi + z1; z1 = b1 * xi - a1 * yi + z2; z2 = b2 * xi - a2 * yi; y[i] = yi; }
    }
    return y;
  }
  /* Zero-phase filtering with odd extension and steady-state initial conditions (like scipy sosfiltfilt). */
  function sosfiltfilt(sos, x, padlen) {
    const n = x.length; if (n < 3) return Float64Array.from(x);
    const pl = Math.min(n - 1, padlen ?? 3 * (2 * sos.length + 1));
    const ext = new Float64Array(n + 2 * pl);
    for (let i = 0; i < pl; i++) ext[i] = 2 * x[0] - x[pl - i];
    for (let i = 0; i < n; i++) ext[pl + i] = x[i];
    for (let i = 0; i < pl; i++) ext[pl + n + i] = 2 * x[n - 1] - x[n - 2 - i];
    let y = sosfilt(sos, ext, ext[0]);
    y.reverse(); y = sosfilt(sos, y, y[0]); y.reverse();
    return y.slice(pl, pl + n);
  }
  /* Linear interpolation across NaN gaps up to maxGap samples; returns filled copy and mask of filled points. */
  function fillGaps(x, maxGap = Infinity) {
    const n = x.length, y = Float64Array.from(x), filled = new Uint8Array(n);
    let i = 0;
    while (i < n) {
      if (Number.isFinite(y[i])) { i++; continue; }
      let j = i; while (j < n && !Number.isFinite(y[j])) j++;
      const len = j - i, left = i - 1, right = j;
      if (len <= maxGap) {
        if (left >= 0 && right < n) { for (let k = i; k < j; k++) { y[k] = y[left] + (y[right] - y[left]) * (k - left) / (right - left); filled[k] = 1; } }
        else if (left >= 0) { for (let k = i; k < j; k++) { y[k] = y[left]; filled[k] = 1; } }
        else if (right < n) { for (let k = i; k < j; k++) { y[k] = y[right]; filled[k] = 1; } }
      }
      i = j;
    }
    return { y, filled };
  }
  function movingMedian(x, w) {
    const n = x.length, h = w >> 1, out = new Float64Array(n), buf = [];
    for (let i = 0; i < n; i++) {
      buf.length = 0;
      for (let k = Math.max(0, i - h); k <= Math.min(n - 1, i + h); k++) if (Number.isFinite(x[k])) buf.push(x[k]);
      if (!buf.length) { out[i] = NaN; continue; }
      buf.sort((a, b) => a - b); const m = buf.length; out[i] = m & 1 ? buf[m >> 1] : 0.5 * (buf[m / 2 - 1] + buf[m / 2]);
    }
    return out;
  }
  function movingMean(x, w) {
    const n = x.length, h = w >> 1, out = new Float64Array(n);
    for (let i = 0; i < n; i++) { let s = 0, c = 0; for (let k = Math.max(0, i - h); k <= Math.min(n - 1, i + h); k++) if (Number.isFinite(x[k])) { s += x[k]; c++; } out[i] = c ? s / c : NaN; }
    return out;
  }
  function detrendLinear(x) {
    const n = x.length; let sx = 0, sy = 0, sxx = 0, sxy = 0, m = 0;
    for (let i = 0; i < n; i++) if (Number.isFinite(x[i])) { sx += i; sy += x[i]; sxx += i * i; sxy += i * x[i]; m++; }
    const d = m * sxx - sx * sx, b = d ? (m * sxy - sx * sy) / d : 0, a = (sy - b * sx) / m;
    return Float64Array.from(x, (v, i) => v - (a + b * i));
  }

  /* ---------------- continuous wavelet transform (Morlet; Torrence & Compo 1998) ---------------- */
  function cwtMorlet(x, dt, opt = {}) {
    const n = x.length, w0 = opt.w0 ?? 6, dj = opt.dj ?? 1 / 8, s0 = opt.s0 ?? 2 * dt;
    const ff = 4 * Math.PI / (w0 + Math.sqrt(2 + w0 * w0));
    const maxPeriod = opt.maxPeriod ?? n * dt / 2;
    const J = Math.max(1, Math.floor(Math.log2(maxPeriod / (s0 * ff)) / dj));
    const npad = nextPow2(n) * 2, re = new Float64Array(npad), im = new Float64Array(npad);
    const m = nanmean(x); let v = 0; for (let i = 0; i < n; i++) v += (x[i] - m) ** 2; v /= n; if (!(v > 0)) v = 1;
    for (let i = 0; i < n; i++) re[i] = x[i] - m;
    fft(re, im);
    const k = new Float64Array(npad); for (let i = 0; i < npad; i++) k[i] = TAU * (i <= npad / 2 ? i : i - npad) / (npad * dt);
    const ns = J + 1, power = new Float32Array(ns * n), scales = new Float64Array(ns), periods = new Float64Array(ns);
    const wr = new Float64Array(npad), wi = new Float64Array(npad);
    for (let j = 0; j < ns; j++) {
      const s = s0 * Math.pow(2, j * dj); scales[j] = s; periods[j] = s * ff;
      const nrm = Math.sqrt(TAU * s / dt) * Math.pow(Math.PI, -0.25);
      for (let i = 0; i < npad; i++) { const ki = k[i]; if (ki > 0) { const e = s * ki - w0, d = nrm * Math.exp(-0.5 * e * e); wr[i] = re[i] * d; wi[i] = im[i] * d; } else { wr[i] = 0; wi[i] = 0; } }
      fft(wr, wi, true);
      for (let i = 0; i < n; i++) power[j * n + i] = (wr[i] * wr[i] + wi[i] * wi[i]) / v;
    }
    const coi = new Float64Array(n), cf = ff / Math.SQRT2;
    for (let i = 0; i < n; i++) coi[i] = cf * dt * Math.min(i + 0.5, n - i - 0.5);
    return { power, scales, periods, coi, n, ns, dt };
  }

  /* ---------------- correlation, peaks ---------------- */
  function autocorr(x, maxLag, minLag = 0) {
    const n = x.length; let clean = true; for (let i = 0; i < n; i++) if (!Number.isFinite(x[i])) { clean = false; break; }
    if (clean) {
      let m = 0; for (let i = 0; i < n; i++) m += x[i]; m /= n;
      const d = new Float64Array(n); let v = 0; for (let i = 0; i < n; i++) { d[i] = x[i] - m; v += d[i] * d[i]; } v /= n;
      const r = new Float64Array(maxLag + 1).fill(NaN);
      for (let k = minLag; k <= maxLag && k < n - 1; k++) { let s = 0; for (let i = 0, L = n - k; i < L; i++) s += d[i] * d[i + k]; r[k] = v > 0 ? s / (n - k) / v : NaN; }
      return r;
    }
    const m = nanmean(x); let v = 0, c = 0;
    for (let i = 0; i < n; i++) if (Number.isFinite(x[i])) { v += (x[i] - m) ** 2; c++; }
    v /= c; const r = new Float64Array(maxLag + 1).fill(NaN);
    for (let k = minLag; k <= maxLag && k < n - 1; k++) {
      let s = 0, cnt = 0;
      for (let i = 0; i + k < n; i++) { const a = x[i], b = x[i + k]; if (Number.isFinite(a) && Number.isFinite(b)) { s += (a - m) * (b - m); cnt++; } }
      r[k] = cnt && v > 0 ? s / cnt / v : NaN;
    }
    return r;
  }
  function xcorr(x, y, maxLag) {
    const lags = [], r = [];
    for (let L = -maxLag; L <= maxLag; L++) {
      const a = [], b = [];
      for (let i = 0; i < x.length; i++) { const j = i + L; if (j < 0 || j >= y.length) continue; if (Number.isFinite(x[i]) && Number.isFinite(y[j])) { a.push(x[i]); b.push(y[j]); } }
      lags.push(L); r.push(a.length > 10 ? pearson(a, b) : NaN);
    }
    return { lags, r };
  }
  /* Local maxima with minimum height, prominence (bounded search) and greedy minimum spacing. */
  function findPeaks(x, opt = {}) {
    const n = x.length, minDist = Math.max(1, opt.minDist || 1), minH = opt.minHeight ?? -Infinity, minProm = opt.minProm ?? 0, wlen = opt.wlen || 4 * minDist;
    const cand = [];
    for (let i = 1; i < n - 1; i++) {
      const v = x[i]; if (!(v > x[i - 1] && v >= x[i + 1]) || v < minH) continue;
      if (minProm > 0) {
        let lmin = v, rmin = v;
        for (let k = i - 1; k >= Math.max(0, i - wlen); k--) { if (x[k] > v) break; if (x[k] < lmin) lmin = x[k]; }
        for (let k = i + 1; k <= Math.min(n - 1, i + wlen); k++) { if (x[k] > v) break; if (x[k] < rmin) rmin = x[k]; }
        if (v - Math.max(lmin, rmin) < minProm) continue;
      }
      cand.push(i);
    }
    const order = cand.slice().sort((a, b) => x[b] - x[a]), keep = new Uint8Array(n), taken = new Uint8Array(n);
    for (const i of order) {
      let ok = true; for (let k = Math.max(0, i - minDist + 1); k <= Math.min(n - 1, i + minDist - 1); k++) if (taken[k]) { ok = false; break; }
      if (ok) { keep[i] = 1; taken[i] = 1; }
    }
    return cand.filter((i) => keep[i]);
  }
  function parabolicPeak(x, i) {
    if (i <= 0 || i >= x.length - 1) return i;
    const a = x[i - 1], b = x[i], c = x[i + 1], d = a - 2 * b + c;
    return d < 0 ? i + 0.5 * (a - c) / d : i;
  }

  /* ---------------- inference ---------------- */
  function normCdf(z) {
    const t = 1 / (1 + 0.3275911 * Math.abs(z) / Math.SQRT2);
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-(z * z) / 2);
    return z >= 0 ? 0.5 * (1 + y) : 0.5 * (1 - y);
  }
  function rankAvg(vals) {
    const idx = vals.map((v, i) => i).sort((a, b) => vals[a] - vals[b]), r = new Array(vals.length); let ties = 0, i = 0;
    while (i < idx.length) { let j = i; while (j + 1 < idx.length && vals[idx[j + 1]] === vals[idx[i]]) j++; const avg = (i + j) / 2 + 1; for (let k = i; k <= j; k++) r[idx[k]] = avg; const t = j - i + 1; if (t > 1) ties += t * t * t - t; i = j + 1; }
    return { r, ties };
  }
  /* Mann-Whitney U (normal approximation, tie and continuity corrected). effect = rank-biserial r (positive: a tends to exceed b). */
  function mannWhitney(a, b) {
    a = finite(a); b = finite(b); const n1 = a.length, n2 = b.length;
    if (n1 < 2 || n2 < 2) return { U: NaN, p: NaN, effect: NaN, n1, n2 };
    const { r, ties } = rankAvg([...a, ...b]), N = n1 + n2;
    let R1 = 0; for (let i = 0; i < n1; i++) R1 += r[i];
    const U = R1 - n1 * (n1 + 1) / 2, mu = n1 * n2 / 2, sd = Math.sqrt(n1 * n2 / 12 * ((N + 1) - ties / (N * (N - 1))));
    const z = sd > 0 ? (Math.abs(U - mu) - 0.5) / sd : 0;
    return { U, z, p: Math.min(1, 2 * (1 - normCdf(Math.max(0, z)))), effect: 2 * U / (n1 * n2) - 1, n1, n2 };
  }
  /* Wilcoxon signed-rank on paired samples; effect = matched-pairs rank-biserial (positive: b > a). */
  function wilcoxon(a, b) {
    const d = []; for (let i = 0; i < a.length; i++) { const v = b[i] - a[i]; if (Number.isFinite(v) && v !== 0) d.push(v); }
    const n = d.length; if (n < 5) return { p: NaN, effect: NaN, n };
    const { r, ties } = rankAvg(d.map(Math.abs)); let Wp = 0, Wm = 0;
    d.forEach((v, i) => { if (v > 0) Wp += r[i]; else Wm += r[i]; });
    const mu = n * (n + 1) / 4, sd = Math.sqrt(n * (n + 1) * (2 * n + 1) / 24 - ties / 48), z = sd > 0 ? (Math.abs(Wp - mu) - 0.5) / sd : 0;
    return { Wp, Wm, z, p: Math.min(1, 2 * (1 - normCdf(Math.max(0, z)))), effect: (Wp - Wm) / (Wp + Wm), n };
  }
  function cohenKappa(a, b, labels) {
    let n = 0; const cnt = new Map(), ca = new Map(), cb = new Map(); let agree = 0;
    for (let i = 0; i < a.length; i++) {
      const x = a[i], y = b[i]; if (x == null || y == null || (labels && (!labels.includes(x) || !labels.includes(y)))) continue;
      n++; if (x === y) agree++; ca.set(x, (ca.get(x) || 0) + 1); cb.set(y, (cb.get(y) || 0) + 1); cnt.set(x + '|' + y, (cnt.get(x + '|' + y) || 0) + 1);
    }
    if (!n) return { kappa: NaN, agreement: NaN, n };
    let pe = 0; for (const [k, v] of ca) pe += (v / n) * ((cb.get(k) || 0) / n);
    const po = agree / n; return { kappa: pe < 1 ? (po - pe) / (1 - pe) : NaN, agreement: po, n };
  }

  /* ---------------- EDF / EDF+ ---------------- */
  function latin1(u8, o, l) { let s = ''; for (let i = o; i < o + l && i < u8.length; i++) s += String.fromCharCode(u8[i]); return s; }
  function parseEDF(buf, name = '') {
    const u8 = new Uint8Array(buf), dv = new DataView(buf);
    if (buf.byteLength < 256) throw new Error(`${name || 'File'} is too small to be an EDF file.`);
    if (u8[0] === 255) throw new Error(`${name || 'File'} looks like BDF (24-bit); only 16-bit EDF/EDF+ is supported.`);
    const h = (o, l) => latin1(u8, o, l).trim();
    const version = h(0, 8), headerBytes = parseInt(h(184, 8), 10), reserved = h(192, 44), recDur = parseFloat(h(244, 8)), ns = parseInt(h(252, 4), 10);
    if (version !== '0' || !(ns > 0) || headerBytes !== 256 * (ns + 1)) throw new Error(`${name || 'File'} is not a valid EDF file (header check failed).`);
    let o = 256;
    const field = (len) => { const a = []; for (let i = 0; i < ns; i++) { a.push(h(o, len)); o += len; } return a; };
    const labels = field(16), transducer = field(80), dims = field(8), pmin = field(8).map(Number), pmax = field(8).map(Number), dmin = field(8).map(Number), dmax = field(8).map(Number), prefilter = field(80), nsamp = field(8).map((v) => parseInt(v, 10));
    field(32);
    const recSamples = nsamp.reduce((a, b) => a + b, 0), recBytes = recSamples * 2;
    let nRec = parseInt(h(236, 8), 10); const avail = recBytes ? Math.floor((buf.byteLength - headerBytes) / recBytes) : 0;
    if (!(nRec > 0) || nRec > avail) nRec = avail;
    const offs = []; let acc = 0; for (let i = 0; i < ns; i++) { offs.push(acc); acc += nsamp[i] * 2; }
    const sd = h(168, 8).split('.').map(Number), st = h(176, 8).split('.').map(Number);
    const year = sd[2] >= 85 ? 1900 + sd[2] : 2000 + sd[2];
    const start = { year, month: sd[1], day: sd[0], clock: (st[0] || 0) * 3600 + (st[1] || 0) * 60 + (st[2] || 0) };
    const signals = labels.map((label, i) => {
      const spr = nsamp[i], fs = recDur > 0 ? spr / recDur : NaN, gain = (pmax[i] - pmin[i]) / (dmax[i] - dmin[i] || 1), off = pmin[i] - gain * dmin[i], so = offs[i], n = spr * nRec;
      return {
        label, unit: dims[i], fs, n, transducer: transducer[i], prefilter: prefilter[i], index: i, isAnnotation: label === 'EDF Annotations',
        read(i0, len) {
          const out = new Float32Array(len); let k = 0, idx = i0;
          while (k < len) {
            if (idx < 0 || idx >= n) { out[k++] = NaN; idx++; continue; }
            const r = Math.floor(idx / spr), w = idx - r * spr, take = Math.min(spr - w, len - k);
            let pos = headerBytes + r * recBytes + so + 2 * w;
            for (let j = 0; j < take; j++, pos += 2) out[k++] = dv.getInt16(pos, true) * gain + off;
            idx += take;
          }
          return out;
        },
      };
    });
    const edf = { name, edfPlus: reserved.startsWith('EDF+'), patient: h(8, 80), recording: h(88, 80), start, recDur, nRec, duration: nRec * recDur, signals };
    edf.annotations = () => {
      const out = [];
      signals.forEach((s, i) => {
        if (!s.isAnnotation) return;
        for (let r = 0; r < nRec; r++) {
          const b0 = headerBytes + r * recBytes + offs[i], b1 = b0 + nsamp[i] * 2; let p = b0;
          while (p < b1) {
            if (u8[p] === 0) { p++; continue; }
            let q = p; while (q < b1 && u8[q] !== 0) q++;
            const tal = latin1(u8, p, q - p); p = q + 1;
            const parts = tal.split('\x14'), [on, du] = parts[0].split('\x15'), onset = parseFloat(on), duration = du !== undefined ? parseFloat(du) : 0;
            for (let k = 1; k < parts.length; k++) if (parts[k]) out.push({ onset, duration, text: parts[k] });
          }
        }
      });
      return out;
    };
    return edf;
  }

  /* ---------------- WFDB (PhysioNet) ---------------- */
  function parseWFDBHeader(text, name = '') {
    const comments = [], lines = [];
    for (const ln of text.split(/\r?\n/)) { const t = ln.trim(); if (!t) continue; if (t[0] === '#') comments.push(t.slice(1).trim()); else lines.push(t); }
    if (!lines.length) throw new Error(`${name || 'Header'} is empty.`);
    const rec = lines[0].split(/\s+/);
    if (rec[0].includes('/')) throw new Error(`${name || 'Header'} is a multi-segment record, which this page does not read.`);
    const nsig = parseInt(rec[1], 10), fsm = rec[2] ? rec[2].match(/^([\d.eE+-]+)/) : null, fs = fsm ? parseFloat(fsm[1]) : 250, nsamp = rec[3] ? parseInt(rec[3], 10) : NaN;
    if (!(nsig >= 0) || lines.length < 1 + nsig) throw new Error(`${name || 'Header'} does not list ${nsig} signals.`);
    const signals = [];
    for (let i = 0; i < nsig; i++) {
      const f = lines[1 + i].split(/\s+/), fm = (f[1] || '').match(/^(\d+)(?:x(\d+))?(?::(\d+))?(?:\+(\d+))?$/);
      if (!fm) throw new Error(`Signal ${i + 1} in ${name || 'header'} has an unreadable format field.`);
      let gain = 200, baseline = null, units = 'mV';
      if (f[2]) { const gm = f[2].match(/^([-\d.eE+]+)(?:\(([-+\d]+)\))?(?:\/(.+))?$/); if (gm) { gain = parseFloat(gm[1]); if (gm[2] !== undefined) baseline = parseInt(gm[2], 10); if (gm[3]) units = gm[3]; } }
      const adczero = f[4] !== undefined ? parseInt(f[4], 10) : 0;
      signals.push({ file: f[0], fmt: +fm[1], spf: fm[2] ? +fm[2] : 1, byteOffset: fm[4] ? +fm[4] : 0, gain: gain || 200, baseline: baseline ?? adczero, units, desc: f.length > 8 ? f.slice(8).join(' ') : `signal ${i + 1}` });
    }
    const meta = {};
    for (const c of comments) { const re = /([A-Za-z][\w ]*?):\s*([^:]+?)(?=\s+[A-Za-z][\w ]*?:|$)/g; let m; while ((m = re.exec(c))) meta[m[1].trim()] = m[2].trim(); }
    return { name: rec[0], nsig, fs, nsamp, baseTime: rec[4] || null, baseDate: rec[5] || null, signals, comments, meta };
  }
  function wfdbChannels(hdr, files) {
    const lookup = (fn) => { if (files.has(fn)) return files.get(fn); for (const [k, v] of files) if (k.toLowerCase() === fn.toLowerCase()) return v; return null; };
    const byFile = new Map(); hdr.signals.forEach((s, i) => { if (!byFile.has(s.file)) byFile.set(s.file, []); byFile.get(s.file).push(i); });
    const chans = new Array(hdr.nsig);
    for (const [file, idxs] of byFile) {
      const buf = lookup(file); if (!buf) throw new Error(`The data file ${file} for record ${hdr.name} was not among the files you chose.`);
      const fmt = hdr.signals[idxs[0]].fmt, off = hdr.signals[idxs[0]].byteOffset, m = idxs.length;
      if (idxs.some((i) => hdr.signals[i].fmt !== fmt)) throw new Error(`${file} mixes storage formats, which this page does not read.`);
      if (idxs.some((i) => hdr.signals[i].spf !== 1)) throw new Error(`${file} uses several samples per frame, which this page does not read.`);
      const bytes = { 80: 1, 16: 2, 61: 2, 24: 3, 32: 4, 212: 1.5 }[fmt];
      if (!bytes) throw new Error(`WFDB format ${fmt} is not supported here (supported: 16, 32, 212, 24, 61, 80).`);
      const total = Math.floor((buf.byteLength - off) / bytes), frames = Math.floor(total / m), n = Number.isFinite(hdr.nsamp) && hdr.nsamp > 0 ? Math.min(hdr.nsamp, frames) : frames;
      const u8 = new Uint8Array(buf), dv = new DataView(buf);
      const v16 = fmt === 16 && off % 2 === 0 ? new Int16Array(buf, off, Math.floor((buf.byteLength - off) / 2)) : null;
      const v32 = fmt === 32 && off % 4 === 0 ? new Int32Array(buf, off, Math.floor((buf.byteLength - off) / 4)) : null;
      idxs.forEach((si, pos) => {
        const s = hdr.signals[si], g = s.gain, b = s.baseline;
        let raw, bad;
        if (fmt === 16) { raw = v16 ? (k) => v16[k] : (k) => dv.getInt16(off + 2 * k, true); bad = -32768; }
        else if (fmt === 61) { raw = (k) => dv.getInt16(off + 2 * k, false); bad = -32768; }
        else if (fmt === 32) { raw = v32 ? (k) => v32[k] : (k) => dv.getInt32(off + 4 * k, true); bad = -2147483648; }
        else if (fmt === 24) { raw = (k) => { const p = off + 3 * k; let v = u8[p] | (u8[p + 1] << 8) | (u8[p + 2] << 16); if (v & 0x800000) v -= 0x1000000; return v; }; bad = -8388608; }
        else if (fmt === 80) { raw = (k) => u8[off + k] - 128; bad = -128; }
        else { raw = (k) => { const p = off + Math.floor(k / 2) * 3; let v = k % 2 === 0 ? u8[p] | ((u8[p + 1] & 0x0F) << 8) : u8[p + 2] | ((u8[p + 1] & 0xF0) << 4); if (v & 0x800) v -= 0x1000; return v; }; bad = -2048; }
        chans[si] = {
          label: s.desc, unit: s.units, fs: hdr.fs, n, gain: g, baseline: b, index: si,
          read(i0, len) {
            const out = new Float32Array(len);
            for (let k = 0; k < len; k++) { const fr = i0 + k; if (fr < 0 || fr >= n) { out[k] = NaN; continue; } const d = raw(fr * m + pos); out[k] = d === bad ? NaN : (d - b) / g; }
            return out;
          },
        };
      });
    }
    return chans;
  }

  /* ---------------- delimited text ---------------- */
  function parseTable(text) {
    const lines = text.split(/\r?\n/).filter((l) => l.trim().length);
    if (!lines.length) return { header: [], rows: [] };
    const first = lines[0], counts = { '\t': first.split('\t').length, ',': first.split(',').length, ';': first.split(';').length };
    let delim = '\t'; if (counts[','] > counts[delim]) delim = ','; if (counts[';'] > counts[delim]) delim = ';';
    const split = counts[delim] > 1 ? (l) => l.split(delim).map((s) => s.trim().replace(/^"(.*)"$/, '$1')) : (l) => l.trim().split(/\s+/);
    return { header: split(first), rows: lines.slice(1).map(split) };
  }

  /* ---------------- formatting ---------------- */
  function fmt(v, d = 2) { if (!Number.isFinite(v)) return '–'; const a = Math.abs(v); if (a >= 1e4) return Math.round(v).toLocaleString('en-US'); return v.toFixed(d); }
  function fmtSig(v, s = 3) { if (!Number.isFinite(v)) return '–'; if (v === 0) return '0'; const d = Math.max(0, s - 1 - Math.floor(Math.log10(Math.abs(v)))); return v.toFixed(Math.min(d, 6)); }
  function fmtP(p) { if (!Number.isFinite(p)) return '–'; return p < 0.001 ? '<0.001' : p.toFixed(3); }
  function fmtClock(sec) { if (!Number.isFinite(sec)) return '–'; let s = Math.round(sec) % 86400; if (s < 0) s += 86400; const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60); return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}`; }
  function fmtDur(sec) { if (!Number.isFinite(sec)) return '–'; const m = Math.round(sec / 60), h = Math.floor(m / 60); return h ? `${h} h ${String(m % 60).padStart(2, '0')} min` : `${m} min`; }
  function esc(s) { return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])); }

  /* ---------------- cooperative scheduling for long jobs ---------------- */
  function makeYielder(budgetMs = 30) {
    if (typeof window === 'undefined') return async () => false;
    let last = performance.now();
    const ch = new MessageChannel(), q = [];
    ch.port1.onmessage = () => { const r = q.shift(); if (r) r(); };
    return async (force) => {
      if (!force && performance.now() - last < budgetMs) return false;
      await new Promise((r) => { q.push(r); ch.port2.postMessage(0); });
      last = performance.now(); return true;
    };
  }

  /* ======================= plotting (canvas) ======================= */
  const Theme = {
    tokens: ['bg', 'ink', 'muted', 'rule', 'grid', 'axis', 'accent', 'wash', 's1', 's2', 's3', 's4', 'heat0', 'heat1', 'heat2', 'heat3', 'heat4', 'heat5'],
    col: null, plots: new Set(), font: '13px "Times New Roman", Times, serif',
    resolve() {
      const p = document.createElement('span'); p.style.position = 'absolute'; p.style.visibility = 'hidden'; document.body.appendChild(p);
      const c = {}; for (const t of this.tokens) { p.style.color = `var(--bal-${t})`; c[t] = getComputedStyle(p).color; }
      p.remove(); this.col = c; this.heat = [0, 1, 2, 3, 4, 5].map((i) => parseRGB(c['heat' + i])); return c;
    },
    get() { return this.col || this.resolve(); },
    redrawAll() { this.resolve(); for (const p of this.plots) p.render(); },
    init() {
      if (this._init) return; this._init = true;
      new MutationObserver(() => this.redrawAll()).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme', 'class', 'style'] });
      const mq = window.matchMedia('(prefers-color-scheme: dark)'); if (mq.addEventListener) mq.addEventListener('change', () => this.redrawAll());
    },
  };
  function parseRGB(s) { const m = String(s).match(/[\d.]+/g) || [0, 0, 0]; return [+m[0], +m[1], +m[2]]; }
  function heatColor(t) {
    const H = Theme.heat; if (!Number.isFinite(t)) return [0, 0, 0, 0];
    t = Math.max(0, Math.min(1, t)) * (H.length - 1); const i = Math.min(H.length - 2, Math.floor(t)), f = t - i;
    return [H[i][0] + (H[i + 1][0] - H[i][0]) * f, H[i][1] + (H[i + 1][1] - H[i][1]) * f, H[i][2] + (H[i + 1][2] - H[i][2]) * f, 255];
  }
  const colorOf = (c, key) => (c[key] || key);
  function niceStep(span, target) { const raw = span / Math.max(1, target), mag = Math.pow(10, Math.floor(Math.log10(raw))), r = raw / mag; return (r < 1.5 ? 1 : r < 3 ? 2 : r < 7 ? 5 : 10) * mag; }
  function niceTicks(min, max, target = 4) {
    if (!(max > min)) return [min];
    const st = niceStep(max - min, target), out = [];
    for (let v = Math.ceil(min / st - 1e-9) * st; v <= max + st * 1e-9; v += st) out.push(Math.abs(v) < st * 1e-9 ? 0 : v);
    return out;
  }
  function logTicks(min, max) {
    const out = []; const a = Math.floor(Math.log10(min)), b = Math.ceil(Math.log10(max));
    const subs = b - a <= 2 ? [1, 2, 5] : [1];
    for (let e = a; e <= b; e++) for (const m of subs) { const v = m * Math.pow(10, e); if (v >= min * 0.999 && v <= max * 1.001) out.push(v); }
    return out;
  }
  function tickLabel(v) { const a = Math.abs(v); if (a >= 1e4) return Math.round(v).toLocaleString('en-US'); if (a >= 100 || v === 0) return String(Math.round(v * 100) / 100); if (a >= 1) return String(+v.toFixed(2)); return String(+v.toPrecision(2)); }

  class Plot {
    constructor(host, opts) {
      Theme.init(); this.host = host; this.opts = opts || {};
      host.classList.add('plot');
      this.c = document.createElement('canvas'); this.o = document.createElement('canvas'); this.tip = document.createElement('div');
      this.tip.className = 'tip'; this.tip.hidden = true; this.o.className = 'overlay';
      host.replaceChildren(this.c, this.o, this.tip);
      if (this.opts.ariaLabel) { host.setAttribute('role', 'img'); host.setAttribute('aria-label', this.opts.ariaLabel); }
      host.tabIndex = 0; this.hover = null;
      this.ro = new ResizeObserver(() => this.render()); this.ro.observe(host);
      Theme.plots.add(this);
      host.addEventListener('pointermove', (e) => this.onMove(e));
      host.addEventListener('pointerdown', (e) => this.onMove(e));
      host.addEventListener('pointerleave', () => { this.hover = null; this.drawOverlay(); });
      host.addEventListener('click', (e) => this.onClick && this.onClick(e));
      host.addEventListener('keydown', (e) => this.onKey && this.onKey(e));
      host.addEventListener('blur', () => { this.hover = null; this.drawOverlay(); });
    }
    setOptions(o) { this.opts = { ...this.opts, ...o }; if (o.ariaLabel) this.host.setAttribute('aria-label', o.ariaLabel); this.render(); }
    /* Stop observing and drop out of theme redraws; for when the widget leaves the page. */
    destroy() { this.ro.disconnect(); Theme.plots.delete(this); }
    prepare() {
      const r = this.host.getBoundingClientRect(), W = Math.max(40, Math.round(r.width)), H = Math.max(40, Math.round(r.height)), dpr = Math.min(3, window.devicePixelRatio || 1);
      for (const cv of [this.c, this.o]) { if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); } }
      const ctx = this.c.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
      this.W = W; this.H = H; this.dpr = dpr; this.col = Theme.get(); return ctx;
    }
    render() { if (!this.host.isConnected || !this.host.offsetParent && this.host.getClientRects().length === 0) return; const ctx = this.prepare(); ctx.font = Theme.font; this.draw(ctx); this.drawOverlay(); }
    octx() { const ctx = this.o.getContext('2d'); ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0); ctx.clearRect(0, 0, this.W, this.H); return ctx; }
    localXY(e) { const r = this.host.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }
    showTip(rows, px, py) {
      if (!rows || !rows.length) { this.tip.hidden = true; return; }
      this.tip.replaceChildren();
      for (const row of rows) {
        const d = document.createElement('div'); d.className = row.head ? 'tip-head' : 'tip-row';
        if (row.color) { const k = document.createElement('i'); k.style.background = colorOf(this.col, row.color); d.appendChild(k); }
        const v = document.createElement('b'); v.textContent = row.value ?? ''; d.appendChild(v);
        if (row.label) { const l = document.createElement('span'); l.textContent = row.label; d.appendChild(l); }
        this.tip.appendChild(d);
      }
      this.tip.hidden = false;
      const tw = this.tip.offsetWidth, th = this.tip.offsetHeight;
      let x = px + 14; if (x + tw > this.W - 4) x = px - tw - 14; if (x < 4) x = 4;
      let y = py - th / 2; if (y < 4) y = 4; if (y + th > this.H - 4) y = this.H - th - 4;
      this.tip.style.transform = `translate(${Math.round(x)}px,${Math.round(y)}px)`;
    }
  }

  function strokePath(ctx, xs, ys, xOf, yOf, x0, x1) {
    /* Draws a polyline with NaN breaks; min/max decimation when points per pixel > 2. */
    const n = ys.length; if (!n) return;
    const dense = n > 2 * (x1 - x0);
    ctx.beginPath(); let pen = false;
    if (!dense) {
      for (let i = 0; i < n; i++) { const y = ys[i]; if (!Number.isFinite(y)) { pen = false; continue; } const X = xOf(xs(i)), Y = yOf(y); if (pen) ctx.lineTo(X, Y); else { ctx.moveTo(X, Y); pen = true; } }
    } else {
      let col = null, mn = 0, mx = 0, first = 0, last = 0, has = false;
      const flush = () => { if (!has) return; const a = yOf(first), b = yOf(mn), c = yOf(mx), d = yOf(last); if (pen) ctx.lineTo(col, a); else { ctx.moveTo(col, a); pen = true; } ctx.lineTo(col, b); ctx.lineTo(col, c); ctx.lineTo(col, d); has = false; };
      for (let i = 0; i < n; i++) {
        const y = ys[i]; const X = Math.round(xOf(xs(i)));
        if (!Number.isFinite(y)) { flush(); pen = false; col = null; continue; }
        if (X !== col) { flush(); col = X; mn = mx = first = last = y; has = true; } else { if (y < mn) mn = y; if (y > mx) mx = y; last = y; }
      }
      flush();
    }
    ctx.stroke();
  }

  /* Multi-track timeline sharing one time axis, with a synchronized crosshair. */
  class TrackPlot extends Plot {
    constructor(host, opts) { super(host, opts); this.layoutHeight(); }
    layoutHeight() { const h = (this.opts.tracks || []).reduce((a, t) => a + t.h + 22, 0) + 30; this.host.style.height = h + 'px'; }
    setOptions(o) { this.opts = { ...this.opts, ...o }; this.layoutHeight(); this.render(); }
    xTicks(t0, t1, w) {
      const span = t1 - t0, steps = this.opts.xUnit === 's' ? [0.5, 1, 2, 5, 10, 20, 30, 60, 120] : [300, 600, 900, 1800, 3600, 7200, 10800, 14400, 21600, 43200, 86400];
      const minPx = w < 520 ? 70 : 64; let st = steps[steps.length - 1];
      for (const s of steps) if (w * s / span >= minPx) { st = s; break; }
      const c0 = this.opts.clock0; const base = c0 == null ? 0 : c0; const out = [];
      for (let v = Math.ceil((t0 + base) / st) * st - base; v <= t1; v += st) out.push(v);
      return { ticks: out, step: st };
    }
    tLabel(t) { if (this.opts.xUnit === 's') return `${+t.toFixed(1)} s`; const c0 = this.opts.clock0; if (c0 == null) { const h = t / 3600; return Math.abs(h - Math.round(h)) < 1e-6 ? `${Math.round(h)} h` : `${h.toFixed(1)} h`; } return fmtClock(c0 + t); }
    draw(ctx) {
      const o = this.opts, c = this.col, W = this.W; const L = W < 520 ? 44 : 56, R = 14, x0 = L, x1 = W - R;
      const t0 = o.t0, t1 = o.t1; this.geom = { x0, x1, t0, t1, tracks: [] };
      const xOf = (t) => x0 + (t - t0) / (t1 - t0) * (x1 - x0);
      let y = 4;
      ctx.textBaseline = 'middle'; ctx.lineWidth = 1;
      for (const tr of o.tracks) {
        const top = y + 20, bot = top + tr.h; this.geom.tracks.push({ tr, top, bot });
        ctx.fillStyle = c.ink; ctx.font = '600 13px "Times New Roman", Times, serif'; ctx.textAlign = 'left';
        const ttl = tr.title + (tr.unit ? ` (${tr.unit})` : ''); ctx.fillText(ttl, x0, y + 9); const tw0 = ctx.measureText(ttl).width;
        if (tr.note) { ctx.font = Theme.font; if (tw0 + ctx.measureText(tr.note).width + 18 < x1 - x0) { ctx.fillStyle = c.muted; ctx.textAlign = 'right'; ctx.fillText(tr.note, x1, y + 9); } }
        ctx.font = Theme.font;
        for (const b of tr.bands || []) { ctx.fillStyle = colorOf(c, b.color || 'wash'); const a = Math.max(x0, xOf(b.x0)), z = Math.min(x1, xOf(b.x1)); if (z > a) ctx.fillRect(a, top, z - a, tr.h); }
        if (tr.heat) this.drawHeat(ctx, tr, top, xOf);
        let yOf;
        if (tr.cats) {
          const nC = tr.cats.length; yOf = (v) => top + (v + 0.5) * tr.h / nC;
          ctx.textAlign = 'right'; ctx.fillStyle = c.muted;
          tr.cats.forEach((lab, i) => { ctx.fillText(lab, x0 - 8, yOf(i)); ctx.strokeStyle = c.grid; ctx.beginPath(); ctx.moveTo(x0, Math.round(yOf(i)) + 0.5); ctx.lineTo(x1, Math.round(yOf(i)) + 0.5); ctx.stroke(); });
        } else if (tr.y) {
          const { min, max } = tr.y, log = tr.y.log; const lo = log ? Math.log10(min) : min, hi = log ? Math.log10(max) : max;
          yOf = (v) => { const u = log ? Math.log10(Math.max(v, 1e-12)) : v; return bot - (u - lo) / (hi - lo) * tr.h; };
          const ticks = tr.y.ticks || (log ? logTicks(min, max) : niceTicks(min, max, tr.h < 90 ? 2 : 3));
          ctx.textAlign = 'right';
          const tf = (W < 520 && tr.y.fmtNarrow) || tr.y.fmt || tickLabel;
          for (const v of ticks) { const Y = Math.round(yOf(v)) + 0.5; if (Y < top - 1 || Y > bot + 1) continue; if (!tr.heat) { ctx.strokeStyle = c.grid; ctx.beginPath(); ctx.moveTo(x0, Y); ctx.lineTo(x1, Y); ctx.stroke(); } ctx.fillStyle = c.muted; ctx.fillText(tf(v), x0 - 8, Y); }
        }
        this.geom.tracks[this.geom.tracks.length - 1].yOf = yOf;
        if (yOf) {
          ctx.save(); ctx.beginPath(); ctx.rect(x0, top - 2, x1 - x0, tr.h + 4); ctx.clip();
          for (const s of tr.series || []) this.drawSeries(ctx, s, xOf, yOf, x0, x1, tr);
          ctx.restore();
          for (const mk of tr.marks || []) this.drawMark(ctx, mk, xOf, yOf, top, bot, x0, x1);
        }
        ctx.strokeStyle = c.axis; ctx.beginPath(); ctx.moveTo(x0, Math.round(bot) + 0.5); ctx.lineTo(x1, Math.round(bot) + 0.5); ctx.stroke();
        y = bot + 2;
      }
      const { ticks } = this.xTicks(t0, t1, x1 - x0); ctx.fillStyle = c.muted; ctx.textAlign = 'center'; ctx.font = Theme.font;
      const yb = y + 12; let lastX = -1e9;
      for (const t of ticks) { const X = xOf(t); if (X - lastX < 48) continue; ctx.fillText(this.tLabel(t), Math.min(x1 - 18, Math.max(x0 + 18, X)), yb); ctx.strokeStyle = c.axis; ctx.beginPath(); ctx.moveTo(Math.round(X) + 0.5, y - 2); ctx.lineTo(Math.round(X) + 0.5, y + 3); ctx.stroke(); lastX = X; }
      if (o.empty) { ctx.fillStyle = c.muted; ctx.textAlign = 'center'; ctx.fillText(o.empty, (x0 + x1) / 2, this.H / 2); }
    }
    drawSeries(ctx, s, xOf, yOf, x0, x1) {
      const c = this.col; const xs = s.x ? (i) => s.x[i] : (i) => s.t0 + i * s.dt; ctx.strokeStyle = colorOf(c, s.color || 'ink'); ctx.fillStyle = ctx.strokeStyle;
      ctx.globalAlpha = s.alpha ?? 1; ctx.lineWidth = s.width || 2; ctx.lineJoin = 'round'; ctx.lineCap = 'round'; if (s.dash) ctx.setLineDash(s.dash);
      if (s.kind === 'step') {
        ctx.beginPath(); let prev = null;
        for (let i = 0; i < s.y.length; i++) { const v = s.y[i]; const X0 = xOf(xs(i)), X1 = xOf(xs(i) + s.dt); if (v == null || v < 0) { prev = null; continue; } const Y = yOf(v); if (prev === null) ctx.moveTo(X0, Y); else ctx.lineTo(X0, Y); ctx.lineTo(X1, Y); prev = v; }
        ctx.stroke();
        if (s.emph) { ctx.lineWidth = (s.width || 2) + 3; ctx.strokeStyle = colorOf(c, s.emph.color); ctx.beginPath(); for (let i = 0; i < s.y.length; i++) if (s.y[i] === s.emph.value) { const Y = yOf(s.y[i]); ctx.moveTo(xOf(xs(i)), Y); ctx.lineTo(xOf(xs(i) + s.dt), Y); } ctx.stroke(); }
      } else if (s.kind === 'dots') {
        const r = s.r || 3;
        for (let i = 0; i < s.y.length; i++) { const v = s.y[i]; if (!Number.isFinite(v)) continue; ctx.beginPath(); ctx.arc(xOf(xs(i)), yOf(v), r, 0, TAU); ctx.fill(); }
      } else if (s.kind === 'ticks') {
        ctx.lineWidth = s.width || 1; ctx.beginPath(); for (let i = 0; i < s.y.length; i++) { if (!s.y[i]) continue; const X = Math.round(xOf(xs(i))) + 0.5; ctx.moveTo(X, yOf(s.yTop ?? 1)); ctx.lineTo(X, yOf(s.yBot ?? 0)); } ctx.stroke();
      } else {
        strokePath(ctx, xs, s.y, xOf, yOf, x0, x1);
      }
      ctx.setLineDash([]); ctx.globalAlpha = 1;
    }
    drawMark(ctx, mk, xOf, yOf, top, bot, x0, x1) {
      const c = this.col, X = xOf(mk.x), Y = yOf(mk.y); if (!Number.isFinite(X) || !Number.isFinite(Y)) return;
      ctx.fillStyle = colorOf(c, mk.color || 'ink'); ctx.strokeStyle = c.bg; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.arc(X, Y, 4.5, 0, TAU); ctx.fill(); ctx.stroke();
      if (mk.text) {
        ctx.font = '500 13px "Times New Roman", Times, serif'; const tw = ctx.measureText(mk.text).width; let tx = X + 10, align = 'left';
        if (tx + tw > x1) { tx = X - 10; align = 'right'; }
        const ty = Math.min(bot - 8, Math.max(top + 8, Y + (mk.dy ?? 16)));
        ctx.strokeStyle = c.muted; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X, Y + (ty > Y ? 5 : -5)); ctx.lineTo(align === 'left' ? tx - 3 : tx + 3, ty); ctx.stroke();
        ctx.textAlign = align; ctx.fillStyle = c.ink; ctx.lineWidth = 4; ctx.strokeStyle = c.bg; ctx.strokeText(mk.text, tx, ty); ctx.fillText(mk.text, tx, ty); ctx.font = Theme.font;
      }
    }
    drawHeat(ctx, tr, top, xOf) {
      const hm = tr.heat, nx = hm.nx, ny = hm.ny; if (!nx || !ny) return;
      const off = document.createElement('canvas'); off.width = nx; off.height = ny; const octx = off.getContext('2d'), img = octx.createImageData(nx, ny);
      const lo = hm.vmin, hi = hm.vmax;
      for (let r = 0; r < ny; r++) for (let i = 0; i < nx; i++) { const v = hm.values[r * nx + i], t = (v - lo) / (hi - lo), col = heatColor(t), p = ((ny - 1 - r) * nx + i) * 4; img.data[p] = col[0]; img.data[p + 1] = col[1]; img.data[p + 2] = col[2]; img.data[p + 3] = col[3]; }
      octx.putImageData(img, 0, 0);
      const X0 = xOf(hm.x0), X1 = xOf(hm.x1); ctx.imageSmoothingEnabled = true; ctx.drawImage(off, X0, top, X1 - X0, tr.h);
      if (hm.coi) {
        const yOfP = (p) => { const u = (Math.log2(p) - Math.log2(hm.pmin)) / (Math.log2(hm.pmax) - Math.log2(hm.pmin)); return top + tr.h - u * tr.h; };
        ctx.save(); ctx.beginPath(); ctx.rect(X0, top, X1 - X0, tr.h); ctx.clip(); ctx.beginPath(); ctx.moveTo(X0, top);
        const step = Math.max(1, Math.floor(hm.coi.length / 400));
        for (let i = 0; i < hm.coi.length; i += step) ctx.lineTo(xOf(hm.x0 + (i + 0.5) * hm.dx), Math.max(top, yOfP(Math.max(hm.coi[i], hm.pmin * 0.5))));
        ctx.lineTo(X1, top); ctx.closePath(); ctx.fillStyle = this.col.bg; ctx.globalAlpha = 0.55; ctx.fill(); ctx.globalAlpha = 1; ctx.restore();
      }
    }
    timeAt(px) { const g = this.geom; if (!g) return null; return g.t0 + (Math.min(g.x1, Math.max(g.x0, px)) - g.x0) / (g.x1 - g.x0) * (g.t1 - g.t0); }
    onMove(e) { const [px, py] = this.localXY(e); const g = this.geom; if (!g || px < g.x0 - 6 || px > g.x1 + 6) { this.hover = null; this.drawOverlay(); return; } this.hover = { t: this.timeAt(px), py }; this.drawOverlay(); }
    onKey(e) {
      const g = this.geom; if (!g) return; const span = g.t1 - g.t0;
      if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { e.preventDefault(); const t = this.hover ? this.hover.t : g.t0 + span / 2; this.hover = { t: Math.min(g.t1, Math.max(g.t0, t + (e.key === 'ArrowRight' ? 1 : -1) * span * (e.shiftKey ? 0.1 : 0.01))), py: 40 }; this.drawOverlay(); }
      else if (e.key === 'Escape') { this.hover = null; this.drawOverlay(); }
      else if (e.key === 'Enter' && this.hover && this.opts.onPick) this.opts.onPick(this.hover.t);
    }
    onClick(e) { if (this.opts.onPick && this.hover) this.opts.onPick(this.hover.t); }
    drawOverlay() {
      if (!this.W) return; const ctx = this.octx(), g = this.geom; if (!this.hover || !g) { this.tip.hidden = true; return; }
      const X = Math.round(g.x0 + (this.hover.t - g.t0) / (g.t1 - g.t0) * (g.x1 - g.x0)) + 0.5, c = this.col;
      ctx.strokeStyle = c.ink; ctx.globalAlpha = 0.55; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X, g.tracks[0].top - 2); ctx.lineTo(X, g.tracks[g.tracks.length - 1].bot); ctx.stroke(); ctx.globalAlpha = 1;
      for (const gt of g.tracks) for (const s of gt.tr.series || []) {
        if (!s.hoverDot || !gt.yOf) continue; const v = valueAt(s, this.hover.t); if (!Number.isFinite(v)) continue;
        ctx.fillStyle = colorOf(c, s.color); ctx.strokeStyle = c.bg; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(X, gt.yOf(v), 4.5, 0, TAU); ctx.fill(); ctx.stroke();
      }
      const rows = this.opts.tooltip ? this.opts.tooltip(this.hover.t) : [{ head: true, value: this.tLabel(this.hover.t) }];
      this.showTip(rows, X, this.hover.py);
    }
  }
  function valueAt(s, t) {
    if (s.x) { let lo = 0, hi = s.x.length - 1; if (hi < 0) return NaN; while (hi - lo > 1) { const m = (lo + hi) >> 1; if (s.x[m] <= t) lo = m; else hi = m; } return Math.abs(s.x[lo] - t) <= Math.abs(s.x[hi] - t) ? s.y[lo] : s.y[hi]; }
    const i = Math.round((t - s.t0) / s.dt - (s.kind === 'step' ? 0.5 : 0)); return i >= 0 && i < s.y.length ? s.y[i] : NaN;
  }

  /* General x/y plot: linear or log axes, lines, points, paths, ellipses, categorical strips. */
  class XYPlot extends Plot {
    constructor(host, opts) { super(host, opts); if (opts.height) host.style.height = opts.height + 'px'; }
    setOptions(o) { this.opts = { ...this.opts, ...o }; if (o.height) this.host.style.height = o.height + 'px'; this.render(); }
    axisMap(ax, a, b) {
      if (ax.type === 'log') { const lo = Math.log10(ax.min), hi = Math.log10(ax.max); return (v) => a + (Math.log10(Math.max(v, 1e-300)) - lo) / (hi - lo) * (b - a); }
      return (v) => a + (v - ax.min) / (ax.max - ax.min) * (b - a);
    }
    draw(ctx) {
      const o = this.opts, c = this.col, W = this.W, H = this.H, narrow = W < 420;
      const L = o.yLabelWidth ?? (narrow ? 46 : 56), R = o.right ?? (narrow ? 12 : 18), T = o.top ?? 10, B = o.x.hideAxis ? 8 : 40;
      let x0 = L, x1 = W - R, y0 = H - B, y1 = T; const xa = { ...o.x }, ya = { ...o.y };
      if (o.equal) {
        const pxw = x1 - x0, pxh = y0 - y1, ux = (xa.max - xa.min) / pxw, uy = (ya.max - ya.min) / pxh, u = Math.max(ux, uy);
        const cx = (xa.max + xa.min) / 2, cy = (ya.max + ya.min) / 2; xa.min = cx - u * pxw / 2; xa.max = cx + u * pxw / 2; ya.min = cy - u * pxh / 2; ya.max = cy + u * pxh / 2;
      }
      const xOf = xa.type === 'cat' ? (v) => x0 + (v + 0.5) / xa.cats.length * (x1 - x0) : this.axisMap(xa, x0, x1), yOf = this.axisMap(ya, y0, y1);
      this.geom = { x0, x1, y0, y1, xOf, yOf, xa, ya };
      ctx.lineWidth = 1; ctx.textBaseline = 'middle';
      const yt = ya.ticks || (ya.type === 'log' ? logTicks(ya.min, ya.max) : niceTicks(ya.min, ya.max, Math.max(2, Math.floor((y0 - y1) / 56))));
      ctx.textAlign = 'right';
      for (const v of yt) { const Y = Math.round(yOf(v)) + 0.5; if (Y < y1 - 1 || Y > y0 + 1) continue; ctx.strokeStyle = c.grid; ctx.beginPath(); ctx.moveTo(x0, Y); ctx.lineTo(x1, Y); ctx.stroke(); ctx.fillStyle = c.muted; ctx.fillText((ya.fmt || tickLabel)(v), x0 - 8, Y); }
      if (!xa.hideAxis) {
        ctx.textAlign = 'center';
        if (xa.type === 'cat') xa.cats.forEach((lab, i) => { ctx.fillStyle = c.ink; ctx.fillText(narrow && xa.short ? xa.short[i] : lab, xOf(i), y0 + 14); });
        else {
          const xt = xa.ticks || (xa.type === 'log' ? logTicks(xa.min, xa.max) : niceTicks(xa.min, xa.max, Math.max(2, Math.floor((x1 - x0) / (narrow ? 80 : 90)))));
          let last = -1e9;
          for (const v of xt) { const X = xOf(v); if (X < x0 - 1 || X > x1 + 1 || X - last < (narrow ? 34 : 40)) continue; last = X; ctx.strokeStyle = c.grid; if (o.xGrid) { ctx.beginPath(); ctx.moveTo(Math.round(X) + 0.5, y1); ctx.lineTo(Math.round(X) + 0.5, y0); ctx.stroke(); } ctx.strokeStyle = c.axis; ctx.beginPath(); ctx.moveTo(Math.round(X) + 0.5, y0); ctx.lineTo(Math.round(X) + 0.5, y0 + 4); ctx.stroke(); ctx.fillStyle = c.muted; ctx.fillText((xa.fmt || tickLabel)(v), X, y0 + 14); }
        }
        if (xa.label) { ctx.fillStyle = c.muted; ctx.fillText(xa.label, (x0 + x1) / 2, y0 + 31); }
        ctx.strokeStyle = c.axis; ctx.beginPath(); ctx.moveTo(x0, Math.round(y0) + 0.5); ctx.lineTo(x1, Math.round(y0) + 0.5); ctx.stroke();
      }
      if (ya.label) { ctx.save(); ctx.fillStyle = c.muted; ctx.textAlign = 'left'; ctx.fillText(ya.label, x0 + 4, y1 + 2); ctx.restore(); }
      ctx.save(); ctx.beginPath(); ctx.rect(x0, y1 - 2, x1 - x0, y0 - y1 + 4); ctx.clip();
      for (const s of o.series) this.drawSeries(ctx, s, xOf, yOf, x0, x1);
      ctx.restore();
      const labels = [];
      for (const s of o.series) {
        if (!s.label) continue; let lx, ly;
        if (s.labelAt) { lx = xOf(s.labelAt[0]); ly = yOf(s.labelAt[1]); } else { let i = s.y.length - 1; while (i >= 0 && !Number.isFinite(s.y[i])) i--; if (i < 0) continue; lx = xOf(s.x[i]); ly = yOf(s.y[i]); }
        labels.push({ s, lx, ly });
      }
      ctx.font = '500 13px "Times New Roman", Times, serif';
      labels.sort((a, b) => a.ly - b.ly); let lastY = -1e9;
      for (const lb of labels) {
        const tw = ctx.measureText(lb.s.label).width; let tx = lb.lx + 8, al = 'left'; if (tx + tw > W - 2) { tx = lb.lx - 8; al = 'right'; }
        let ty = Math.max(lb.ly + (lb.s.labelDy || 0), lastY + 16); ty = Math.min(ty, y0 - 4); lastY = ty;
        ctx.textAlign = al; ctx.lineWidth = 4; ctx.strokeStyle = c.bg; ctx.strokeText(lb.s.label, tx, ty); ctx.fillStyle = c.ink; ctx.fillText(lb.s.label, tx, ty);
      }
      ctx.font = Theme.font;
      for (const a of o.notes || []) { ctx.textAlign = a.align || 'left'; ctx.fillStyle = c[a.color || 'muted']; ctx.fillText(a.text, a.px ?? xOf(a.x), a.py ?? yOf(a.y)); }
      if (o.empty) { ctx.fillStyle = c.muted; ctx.textAlign = 'center'; ctx.fillText(o.empty, (x0 + x1) / 2, (y0 + y1) / 2); }
    }
    drawSeries(ctx, s, xOf, yOf, x0, x1) {
      const c = this.col, col = colorOf(c, s.color || 'ink'); ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = s.width || 2; ctx.globalAlpha = s.alpha ?? 1; ctx.lineJoin = 'round'; ctx.lineCap = 'round';
      if (s.dash) ctx.setLineDash(s.dash);
      if (s.kind === 'points') {
        const r = s.r || 4;
        for (let i = 0; i < s.y.length; i++) { const X = xOf(s.x[i]) + (s.jitter ? s.jitter[i] : 0), Y = yOf(s.y[i]); if (!Number.isFinite(X) || !Number.isFinite(Y)) continue; ctx.beginPath(); ctx.arc(X, Y, r, 0, TAU); ctx.fill(); if (s.ring !== false) { ctx.globalAlpha = 1; ctx.strokeStyle = c.bg; ctx.lineWidth = 1.5; ctx.stroke(); ctx.globalAlpha = s.alpha ?? 1; } }
      } else if (s.kind === 'ellipse') {
        ctx.beginPath(); for (let k = 0; k <= 96; k++) { const a = TAU * k / 96, ex = s.cx + s.a * Math.cos(a) * Math.cos(s.th) - s.b * Math.sin(a) * Math.sin(s.th), ey = s.cy + s.a * Math.cos(a) * Math.sin(s.th) + s.b * Math.sin(a) * Math.cos(s.th); if (k) ctx.lineTo(xOf(ex), yOf(ey)); else ctx.moveTo(xOf(ex), yOf(ey)); } ctx.stroke();
      } else if (s.kind === 'segments') {
        ctx.beginPath(); for (const sg of s.segs) { ctx.moveTo(xOf(sg[0]) + (sg[4] || 0), yOf(sg[1])); ctx.lineTo(xOf(sg[2]) + (sg[5] || 0), yOf(sg[3])); } ctx.stroke();
      } else if (s.kind === 'band') {
        ctx.beginPath(); let started = false; for (let i = 0; i < s.x.length; i++) { const X = xOf(s.x[i]), Y = yOf(s.hi[i]); if (!Number.isFinite(Y)) continue; if (started) ctx.lineTo(X, Y); else { ctx.moveTo(X, Y); started = true; } }
        for (let i = s.x.length - 1; i >= 0; i--) { const X = xOf(s.x[i]), Y = yOf(s.lo[i]); if (Number.isFinite(Y)) ctx.lineTo(X, Y); } ctx.closePath(); ctx.fill();
      } else {
        strokePath(ctx, (i) => s.x[i], s.y, xOf, yOf, x0, x1);
        if (s.endDot) { let i = s.y.length - 1; while (i >= 0 && !Number.isFinite(s.y[i])) i--; if (i >= 0) { ctx.beginPath(); ctx.arc(xOf(s.x[i]), yOf(s.y[i]), 4, 0, TAU); ctx.fill(); ctx.strokeStyle = c.bg; ctx.lineWidth = 2; ctx.stroke(); } }
      }
      ctx.setLineDash([]); ctx.globalAlpha = 1;
    }
    onMove(e) {
      const [px, py] = this.localXY(e), g = this.geom, o = this.opts; if (!g || !o.hover) return;
      if (px < g.x0 - 8 || px > g.x1 + 8 || py < g.y1 - 8 || py > g.y0 + 8) { this.hover = null; this.drawOverlay(); return; }
      if (o.hover === 'x') {
        let best = null;
        for (const s of o.series) { if (!s.hover || !s.x) continue; for (let i = 0; i < s.x.length; i++) { if (!Number.isFinite(s.y[i])) continue; const d = Math.abs(g.xOf(s.x[i]) - px); if (!best || d < best.d) best = { d, xv: s.x[i] }; } }
        this.hover = best ? { xv: best.xv, px, py } : null;
      } else {
        let best = null;
        for (const s of o.series) { if (!s.hover) continue; for (let i = 0; i < s.y.length; i++) { const X = g.xOf(s.x[i]) + (s.jitter ? s.jitter[i] : 0), Y = g.yOf(s.y[i]); if (!Number.isFinite(X) || !Number.isFinite(Y)) continue; const d = Math.hypot(X - px, Y - py); if (d < 24 && (!best || d < best.d)) best = { d, s, i, X, Y }; } }
        this.hover = best;
      }
      this.drawOverlay();
    }
    onClick() { if (this.opts.onPick && this.hover && this.hover.s) this.opts.onPick(this.hover.s, this.hover.i); }
    onKey(e) {
      const o = this.opts; if (!o.hover || !this.geom) return;
      if (e.key === 'Enter' && o.onPick && this.hover && this.hover.s) { o.onPick(this.hover.s, this.hover.i); return; }
      const pts = []; for (const s of o.series) if (s.hover) for (let i = 0; i < s.y.length; i++) if (Number.isFinite(s.y[i])) pts.push({ s, i });
      if (!pts.length) return;
      if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
        e.preventDefault(); const g = this.geom;
        if (o.hover === 'x') { const xs = [...new Set(pts.map((p) => p.s.x[p.i]))].sort((a, b) => a - b); let k = this.hover ? xs.indexOf(this.hover.xv) : -1; k = Math.max(0, Math.min(xs.length - 1, k + (e.key === 'ArrowRight' ? 1 : -1))); this.hover = { xv: xs[k], px: g.xOf(xs[k]), py: (g.y0 + g.y1) / 2 }; }
        else { let k = this.hover && this.hover.s ? pts.findIndex((p) => p.s === this.hover.s && p.i === this.hover.i) : -1; k = Math.max(0, Math.min(pts.length - 1, k + (e.key === 'ArrowRight' ? 1 : -1))); const p = pts[k]; this.hover = { s: p.s, i: p.i, X: g.xOf(p.s.x[p.i]) + (p.s.jitter ? p.s.jitter[p.i] : 0), Y: g.yOf(p.s.y[p.i]) }; }
        this.drawOverlay();
      } else if (e.key === 'Escape') { this.hover = null; this.drawOverlay(); }
    }
    drawOverlay() {
      if (!this.W) return; const ctx = this.octx(), g = this.geom, o = this.opts, c = this.col; if (!this.hover || !g) { this.tip.hidden = true; return; }
      if (o.hover === 'x') {
        const X = Math.round(g.xOf(this.hover.xv)) + 0.5; ctx.strokeStyle = c.ink; ctx.globalAlpha = 0.5; ctx.beginPath(); ctx.moveTo(X, g.y1); ctx.lineTo(X, g.y0); ctx.stroke(); ctx.globalAlpha = 1;
        const rows = [{ head: true, value: (o.xTipFmt || tickLabel)(this.hover.xv) }];
        for (const s of o.series) { if (!s.hover) continue; const i = s.x.indexOf(this.hover.xv); if (i < 0 || !Number.isFinite(s.y[i])) continue; ctx.fillStyle = colorOf(c, s.color); ctx.strokeStyle = c.bg; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(X, g.yOf(s.y[i]), 4.5, 0, TAU); ctx.fill(); ctx.stroke(); rows.push({ color: s.color, value: (o.yTipFmt || tickLabel)(s.y[i]), label: s.name || '' }); }
        this.showTip(rows, X, this.hover.py);
      } else {
        const h = this.hover; ctx.strokeStyle = c.ink; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(h.X, h.Y, (h.s.r || 4) + 3, 0, TAU); ctx.stroke();
        const rows = o.tooltip ? o.tooltip(h.s, h.i) : [{ head: true, value: h.s.name || '' }, { value: tickLabel(h.s.y[h.i]), label: 'value' }];
        this.showTip(rows, h.X, h.Y);
      }
    }
  }

  return {
    TAU, isFiniteNum, nanmean, nanstd, finite, quantile, median, mad, sum, solve, lstsq, linreg, pearson,
    rng, gaussAt, hashIndex, nextPow2, fft, hann, welch, bandPower, periodogram,
    butter, sosfilt, sosfiltfilt, fillGaps, movingMedian, movingMean, detrendLinear, cwtMorlet,
    autocorr, xcorr, findPeaks, parabolicPeak, normCdf, mannWhitney, wilcoxon, cohenKappa,
    parseEDF, parseWFDBHeader, wfdbChannels, parseTable,
    fmt, fmtSig, fmtP, fmtClock, fmtDur, esc, makeYielder,
    Theme, heatColor, niceTicks, logTicks, tickLabel, Plot, TrackPlot, XYPlot, valueAt,
  };
})();

/* ======================= P3: posturography measures (centre of pressure under visual and surface manipulations) ======================= */
const P3 = (() => {
  'use strict';
  const C = Core;
  const CONDS = [
    { key: 'EO-Firm', vision: 'Open', surface: 'Firm', label: 'Eyes open, firm', short: 'EO firm', color: 's1' },
    { key: 'EC-Firm', vision: 'Closed', surface: 'Firm', label: 'Eyes closed, firm', short: 'EC firm', color: 's2' },
    { key: 'EO-Foam', vision: 'Open', surface: 'Foam', label: 'Eyes open, foam', short: 'EO foam', color: 's3' },
    { key: 'EC-Foam', vision: 'Closed', surface: 'Foam', label: 'Eyes closed, foam', short: 'EC foam', color: 's4' },
  ];
  const condKey = (vision, surface) => { const v = /clos/i.test(vision) ? 'EC' : /open/i.test(vision) ? 'EO' : null, s = /foam|unstab/i.test(surface) ? 'Foam' : /firm|rigid/i.test(surface) ? 'Firm' : null; return v && s ? `${v}-${s}` : 'Unknown'; };

  /* ---------------- real files ---------------- */
  function parseInfo(text) {
    const t = C.parseTable(text), h = t.header.map((x) => x.trim()), idx = (name) => h.findIndex((x) => x.toLowerCase() === name.toLowerCase());
    const iT = idx('Trial'), iS = idx('Subject'), iV = idx('Vision'), iF = idx('Surface');
    if (iT < 0 || iV < 0 || iF < 0) throw new Error('BDSinfo.txt must have Trial, Vision and Surface columns.');
    const map = new Map();
    for (const r of t.rows) { const num = parseInt(String(r[iT]).replace(/\D/g, ''), 10); if (!Number.isFinite(num)) continue; const row = {}; h.forEach((k, j) => { row[k] = r[j]; }); map.set(num, { subject: iS >= 0 ? parseInt(r[iS], 10) : NaN, vision: r[iV], surface: r[iF], row }); }
    return map;
  }
  function trialFromWFDB(hdr, chans, info) {
    const by = (re) => chans.find((c) => re.test(c.label));
    const cx = by(/^copx$/i) || by(/cop.?x/i), cy = by(/^copy$/i) || by(/cop.?y/i);
    if (!cx || !cy) throw new Error(`${hdr.name} has no COPx/COPy channels.`);
    const scale = /mm/i.test(cx.unit) ? 0.1 : /^m$/i.test(cx.unit) ? 100 : 1;
    const num = parseInt(hdr.name.replace(/\D/g, ''), 10), inf = info ? info.get(num) : null, meta = { ...hdr.meta, ...(inf ? inf.row : {}) };
    const subject = inf && Number.isFinite(inf.subject) ? inf.subject : parseInt(hdr.meta.Subject || '0', 10) || 0;
    const ap = Float64Array.from(cx.read(0, cx.n), (v) => v * scale), ml = Float64Array.from(cy.read(0, cy.n), (v) => v * scale);
    const cond = inf ? condKey(inf.vision, inf.surface) : 'Unknown';
    return { id: hdr.name, subject, vision: inf ? inf.vision : '?', surface: inf ? inf.surface : '?', cond, rep: 0, fs: hdr.fs, ap, ml, meta };
  }
  /* Number the repetitions of each person's condition 1, 2, 3 in trial order. */
  function numberReps(trials) {
    const seen = new Map();
    for (const t of trials.slice().sort((a, b) => a.id.localeCompare(b.id))) { const k = `${t.subject}|${t.cond}`; seen.set(k, (seen.get(k) || 0) + 1); t.rep = seen.get(k); }
    return trials;
  }

  /* ---------------- sway measures ---------------- */
  function trialMetrics(tr, trimS = 0) {
    const fs = tr.fs, i0 = Math.min(Math.round(trimS * fs), Math.floor(tr.ap.length / 2)), n = tr.ap.length - i0;
    const dm = (x) => { let m = 0, c = 0; for (let i = i0; i < x.length; i++) if (Number.isFinite(x[i])) { m += x[i]; c++; } m /= c; return Float64Array.from(x.subarray(i0), (v) => (Number.isFinite(v) ? v - m : 0)); };
    const ap = dm(tr.ap), ml = dm(tr.ml), T = n / fs, M = {};
    let sap = 0, sml = 0, cov = 0, path = 0, pap = 0, pml = 0;
    for (let i = 0; i < n; i++) { sap += ap[i] * ap[i]; sml += ml[i] * ml[i]; cov += ap[i] * ml[i]; if (i) { const da = ap[i] - ap[i - 1], dl = ml[i] - ml[i - 1]; path += Math.hypot(da, dl); pap += Math.abs(da); pml += Math.abs(dl); } }
    M.rmsAP = Math.sqrt(sap / n); M.rmsML = Math.sqrt(sml / n); M.vel = path / T; M.velAP = pap / T; M.velML = pml / T; M.path = path;
    let lo = Infinity, hi = -Infinity, lo2 = Infinity, hi2 = -Infinity;
    for (let i = 0; i < n; i++) { if (ap[i] < lo) lo = ap[i]; if (ap[i] > hi) hi = ap[i]; if (ml[i] < lo2) lo2 = ml[i]; if (ml[i] > hi2) hi2 = ml[i]; }
    M.rangeAP = hi - lo; M.rangeML = hi2 - lo2;
    const vap = sap / (n - 1), vml = sml / (n - 1), c = cov / (n - 1), tr2 = vap + vml, det = vap * vml - c * c, disc = Math.sqrt(Math.max(0, tr2 * tr2 / 4 - det));
    const l1 = tr2 / 2 + disc, l2 = Math.max(0, tr2 / 2 - disc), chi = 5.991;
    M.area = Math.PI * chi * Math.sqrt(l1 * l2); M.ellA = Math.sqrt(chi * l1); M.ellB = Math.sqrt(chi * l2);
    M.ellTh = 0.5 * Math.atan2(2 * c, vml - vap); /* angle of major axis in (ML=x, AP=y) plane */
    const spec = (x) => { const w = C.welch(x, fs, { nperseg: Math.min(2048, n), noverlap: Math.min(1024, n >> 1), nfft: 4096 }); let tot = 0; const cum = []; for (let k = 0; k < w.f.length; k++) { if (w.f[k] >= 0.05 && w.f[k] <= 5) tot += w.p[k]; cum.push(tot); } const q = (p) => { for (let k = 0; k < w.f.length; k++) if (cum[k] >= p * tot) return w.f[k]; return NaN; }; return { f: w.f, p: w.p, f50: q(0.5), f95: q(0.95) }; };
    const sa = spec(ap), sm = spec(ml); M.f50AP = sa.f50; M.f95AP = sa.f95; M.f50ML = sm.f50; M.f95ML = sm.f95; M.psd = { f: sa.f, ap: sa.p, ml: sm.p };
    /* stabilogram diffusion (Collins & De Luca 1993): mean square planar displacement against time lag */
    const lags = []; for (let k = 1; k <= Math.min(10 * fs, n / 3); k = Math.max(k + 1, Math.round(k * 1.12))) lags.push(k);
    const dt = [], msd = [];
    for (const k of lags) { let s = 0; for (let i = 0; i + k < n; i++) { const a = ap[i + k] - ap[i], b = ml[i + k] - ml[i]; s += a * a + b * b; } dt.push(k / fs); msd.push(s / (n - k)); }
    const sel = (lo, hi) => dt.map((t, i) => (t >= lo && t <= hi ? i : -1)).filter((i) => i >= 0);
    const fitLin = (ix) => C.linreg(ix.map((i) => dt[i]), ix.map((i) => msd[i])), fitLog = (ix) => C.linreg(ix.map((i) => Math.log10(dt[i])), ix.map((i) => Math.log10(msd[i])));
    const S = sel(0.02, 0.5), L = sel(2, 10), fs1 = fitLin(S), fl1 = fitLin(L);
    M.Ds = fs1.slope / 2; M.Dl = fl1.slope / 2; M.Hs = fitLog(S).slope / 2; M.Hl = fitLog(L).slope / 2;
    M.tc = (fl1.intercept - fs1.intercept) / (fs1.slope - fl1.slope); M.msdc = fs1.slope * M.tc + fs1.intercept;
    M.sda = { dt, msd, fs: fs1, fl: fl1 };
    return M;
  }

  const METRICS = [
    { k: 'area', label: '95% ellipse area', unit: 'cm²', d: 2 },
    { k: 'vel', label: 'Mean velocity', unit: 'cm/s', d: 2 },
    { k: 'rmsAP', label: 'RMS distance, AP', unit: 'cm', d: 2 },
    { k: 'rmsML', label: 'RMS distance, ML', unit: 'cm', d: 2 },
    { k: 'velAP', label: 'Mean velocity, AP', unit: 'cm/s', d: 2 },
    { k: 'f50AP', label: 'Median frequency, AP', unit: 'Hz', d: 2 },
    { k: 'f95AP', label: '95% power frequency, AP', unit: 'Hz', d: 2 },
    { k: 'Ds', label: 'Short-term diffusion Dₛ', unit: 'cm²/s', d: 3 },
    { k: 'Dl', label: 'Long-term diffusion Dₗ', unit: 'cm²/s', d: 3 },
    { k: 'Hs', label: 'Short-term scaling Hₛ', unit: '', d: 2 },
    { k: 'Hl', label: 'Long-term scaling Hₗ', unit: '', d: 2 },
    { k: 'tc', label: 'Critical time Δtc', unit: 's', d: 2 },
  ];
  /* Per-trial numbers the precomputed files keep: the table's measures plus the ellipse's shape and the diffusion critical point. */
  const KEYS = [...METRICS.map((m) => m.k), 'ellA', 'ellB', 'ellTh', 'msdc'];

  /* Measure every trial (slow: spectra and diffusion), yielding to the page now and then. */
  async function measure(trials, trim = 0, progress = () => {}) {
    const yieldNow = C.makeYielder(), out = [];
    for (let i = 0; i < trials.length; i++) { const t = trials[i]; out.push({ ...t, m: trialMetrics(t, trim) }); if (i % 12 === 0) { progress(i / trials.length, 'Measuring sway'); await yieldNow(); } }
    progress(1, 'Done');
    return out;
  }

  /* Group measured trials by person and condition, and compute the per-person contrasts and cohort statistics (fast). */
  function summarize(trials) {
    const subjects = new Map();
    for (const t of trials) { if (!subjects.has(t.subject)) subjects.set(t.subject, { id: t.subject, meta: t.meta, trials: [] }); subjects.get(t.subject).trials.push(t); }
    for (const s of subjects.values()) {
      s.cond = {};
      for (const c of CONDS) {
        const ts = s.trials.filter((t) => t.cond === c.key); if (!ts.length) continue;
        const mean = {}; for (const M of METRICS) mean[M.k] = C.nanmean(ts.map((t) => t.m[M.k]));
        mean.msdc = C.nanmean(ts.map((t) => t.m.msdc));
        const areas = ts.map((t) => t.m.area); mean.cvArea = ts.length > 1 ? 100 * C.nanstd(areas) / C.nanmean(areas) : NaN;
        s.cond[c.key] = { n: ts.length, mean, trials: ts };
      }
      const q = (a, b, k) => (s.cond[a] && s.cond[b] ? s.cond[a].mean[k] / s.cond[b].mean[k] : NaN);
      s.rqFirm = q('EC-Firm', 'EO-Firm', 'area'); s.rqFoam = q('EC-Foam', 'EO-Foam', 'area'); s.frEO = q('EO-Foam', 'EO-Firm', 'area'); s.frEC = q('EC-Foam', 'EC-Firm', 'area');
      s.rqvFirm = q('EC-Firm', 'EO-Firm', 'vel'); s.rqvFoam = q('EC-Foam', 'EO-Foam', 'vel');
      s.sex = String(s.meta.Gender || s.meta.Sex || '').trim().toUpperCase().slice(0, 1); s.ageGroup = s.meta.AgeGroup || (parseFloat(s.meta.Age) >= 60 ? 'Old' : parseFloat(s.meta.Age) < 60 ? 'Young' : '');
    }
    const subs = [...subjects.values()].sort((a, b) => a.id - b.id);
    return { trials, subjects: subs, cohort: cohortStats(subs) };
  }

  async function analyze(trials, opt = {}, progress = () => {}) { return summarize(await measure(trials, opt.trim || 0, progress)); }

  function cohortStats(subs) {
    const full = subs.filter((s) => CONDS.every((c) => s.cond[c.key]));
    const res = { n: subs.length, nFull: full.length };
    if (full.length < 5) return res;
    const col = (k, key = 'area') => full.map((s) => s.cond[k].mean[key]);
    res.ecVsEoFirm = C.wilcoxon(col('EO-Firm'), col('EC-Firm')); res.ecVsEoFoam = C.wilcoxon(col('EO-Foam'), col('EC-Foam'));
    res.foamVsFirm = C.wilcoxon(col('EO-Firm'), col('EO-Foam'));
    res.interaction = C.wilcoxon(full.map((s) => s.rqFirm), full.map((s) => s.rqFoam));
    res.medRqFirm = C.median(full.map((s) => s.rqFirm)); res.medRqFoam = C.median(full.map((s) => s.rqFoam)); res.medFrEO = C.median(full.map((s) => s.frEO)); res.medFrEC = C.median(full.map((s) => s.frEC));
    res.fracRqRises = full.filter((s) => s.rqFoam > s.rqFirm).length / full.length;
    res.byCond = CONDS.map((c) => ({ key: c.key, medArea: C.median(col(c.key)), medVel: C.median(col(c.key, 'vel')) }));
    const yo = full.filter((s) => s.ageGroup === 'Young'), ol = full.filter((s) => s.ageGroup === 'Old');
    res.age = CONDS.map((c) => { const a = yo.map((s) => Math.log(s.cond[c.key].mean.area)), b = ol.map((s) => Math.log(s.cond[c.key].mean.area)); return { key: c.key, nY: a.length, nO: b.length, medY: Math.exp(C.median(a)), medO: Math.exp(C.median(b)), ...C.mannWhitney(b, a) }; });
    /* variability by sex (Smarr): spread of log area across people, and trial-to-trial CV within people */
    const F = full.filter((s) => s.sex === 'F'), Mm = full.filter((s) => s.sex === 'M');
    res.sex = CONDS.map((c) => {
      const lf = F.map((s) => Math.log(s.cond[c.key].mean.area)), lm = Mm.map((s) => Math.log(s.cond[c.key].mean.area));
      const absdev = (a) => { const m = C.median(a); return a.map((v) => Math.abs(v - m)); };
      const bf = C.mannWhitney(absdev(lf), absdev(lm));
      return { key: c.key, nF: lf.length, nM: lm.length, sdF: C.nanstd(lf), sdM: C.nanstd(lm), cvF: C.median(F.map((s) => s.cond[c.key].mean.cvArea)), cvM: C.median(Mm.map((s) => s.cond[c.key].mean.cvArea)), p: bf.p };
    });
    return res;
  }

  function trialCSV(res) {
    const rows = ['trial,subject,condition,vision,surface,age,sex,' + METRICS.map((m) => m.k).join(',')];
    for (const t of res.trials) rows.push([t.id, t.subject, t.cond, t.vision, t.surface, t.meta.Age || '', t.meta.Gender || t.meta.Sex || '', ...METRICS.map((m) => C.fmtSig(t.m[m.k], 4))].join(','));
    return rows.join('\n');
  }

  /* The repetition with the median sway area in one condition: the trial each statokinesigram panel shows. */
  function pickRep(sub, key) { const c = sub.cond[key]; if (!c) return null; const ts = c.trials.slice().sort((a, b) => a.m.area - b.m.area); return ts[Math.floor((ts.length - 1) / 2)]; }

  /* One person's mean diffusion (MSD) and AP spectrum curves per condition, from trials measured by trialMetrics. */
  function conditionCurves(sub) {
    const out = {};
    for (const c of CONDS) {
      const ts = sub.cond[c.key] && sub.cond[c.key].trials; if (!ts || !ts[0].m.sda) continue;
      const dt = ts[0].m.sda.dt, msd = dt.map((_, i) => C.nanmean(ts.map((t) => t.m.sda.msd[i])));
      const f = ts[0].m.psd.f, idx = []; for (let k = 0; k < f.length; k++) if (f[k] >= 0.05 && f[k] <= 5) idx.push(k);
      out[c.key] = { sda: { dt, msd }, psd: { f: idx.map((k) => f[k]), p: idx.map((k) => C.nanmean(ts.map((t) => t.m.psd.ap[k]))) } };
    }
    return out;
  }

  /* One trial's COP as plotted: the first trim seconds dropped and the mean removed, as trialMetrics does. */
  function displayTrace(tr, trim) {
    const i0 = Math.min(Math.round(trim * tr.fs), Math.floor(tr.ap.length / 2));
    const dm = (x) => { const s = x.subarray(i0); let m = 0, c = 0; for (const v of s) if (Number.isFinite(v)) { m += v; c++; } m /= c; return Float64Array.from(s, (v) => (Number.isFinite(v) ? v - m : 0)); };
    return { fs: tr.fs, ap: dm(tr.ap), ml: dm(tr.ml) };
  }

  return { CONDS, METRICS, KEYS, condKey, parseInfo, trialFromWFDB, numberReps, trialMetrics, measure, summarize, analyze, cohortStats, trialCSV, pickRep, conditionCurves, displayTrace };
})();

/* ======================= Data: the precomputed files in /data/balance/ =======================
 *   cohort-<trim>.json   every trial's measures (P3.KEYS) with each person's age, sex and age group,
 *                        for trim = 0, 5 and 10 s discarded
 *   people/<id>.json     one person's COP traces (25 Hz, 20 µm steps, delta-coded) and mean
 *                        diffusion and spectrum curves per condition, for each trim
 */
const Data = (() => {
  'use strict';
  const C = Core, TRIMS = [0, 5, 10], TRACE_FS = 25, TRACE_UNIT = 0.002; /* cm per stored step (20 µm, under a pixel at any of the plots' scales) */
  const sig = (v, s = 4) => (Number.isFinite(v) ? +v.toPrecision(s) : null);
  const num = (v) => { const x = parseFloat(v); return Number.isFinite(x) ? x : null; };

  function encodeTrace(x, fs) {
    const step = Math.max(1, Math.round(fs / TRACE_FS)), out = []; let prev = 0, last = 0;
    for (let i = 0; i < x.length; i += step) { const v = Number.isFinite(x[i]) ? x[i] : last; last = v; const q = Math.round(v / TRACE_UNIT); out.push(q - prev); prev = q; }
    return out;
  }
  function decodeTrace(d, unit) { const out = new Float64Array(d.length); let q = 0; for (let i = 0; i < d.length; i++) { q += d[i]; out[i] = q * unit; } return out; }

  function cohortFile(res, trim) {
    return {
      trim, keys: P3.KEYS,
      subjects: res.subjects.map((s) => ({ id: s.id, age: num(s.meta.Age), sex: s.sex, ageGroup: s.ageGroup })),
      trials: res.trials.map((t) => [t.id, t.subject, t.cond, t.rep, P3.KEYS.map((k) => sig(t.m[k]))]),
    };
  }
  function fromCohortFile(j) {
    const meta = new Map(j.subjects.map((s) => [s.id, { Age: s.age == null ? '' : String(s.age), AgeGroup: s.ageGroup, Gender: s.sex }]));
    const trials = j.trials.map(([id, subject, cond, rep, vals]) => {
      const c = P3.CONDS.find((k) => k.key === cond), m = {};
      j.keys.forEach((k, i) => { m[k] = vals[i] == null ? NaN : vals[i]; });
      return { id, subject, cond, rep, vision: c ? c.vision : '?', surface: c ? c.surface : '?', meta: meta.get(subject), m };
    });
    return P3.summarize(trials);
  }

  /* rawTrials: the person's trials with full-rate ap/ml; curvesByTrim: { trim: P3.conditionCurves(...) }. */
  function personFile(id, rawTrials, curvesByTrim) {
    const first = Object.values(Object.values(curvesByTrim)[0])[0];
    const same = (a, b) => a.length === b.length && a.every((v, i) => Math.abs(v - b[i]) < 1e-9);
    for (const cur of Object.values(curvesByTrim)) for (const v of Object.values(cur)) {
      if (!same(v.sda.dt, first.sda.dt) || !same(v.psd.f, first.psd.f)) throw new Error(`Person ${id}: curves sampled at different lags or frequencies.`);
    }
    return {
      id, fs: TRACE_FS, unit: TRACE_UNIT,
      traces: Object.fromEntries(rawTrials.map((t) => [t.id, { ap: encodeTrace(t.ap, t.fs), ml: encodeTrace(t.ml, t.fs) }])),
      sdaDt: first.sda.dt.map((v) => sig(v)), psdF: first.psd.f.map((v) => sig(v)),
      curves: Object.fromEntries(Object.entries(curvesByTrim).map(([trim, cur]) => [trim, Object.fromEntries(Object.entries(cur).map(([k, v]) => [k, { sda: v.sda.msd.map((x) => sig(x, 3)), psd: v.psd.p.map((x) => sig(x, 3)) }]))])),
    };
  }
  function fromPersonFile(j) {
    return {
      traces: Object.fromEntries(Object.entries(j.traces).map(([id, t]) => [id, { fs: j.fs, ap: decodeTrace(t.ap, j.unit), ml: decodeTrace(t.ml, j.unit) }])),
      curves: Object.fromEntries(Object.entries(j.curves).map(([trim, cur]) => [trim, Object.fromEntries(Object.entries(cur).map(([k, v]) => [k, { sda: { dt: j.sdaDt, msd: v.sda }, psd: { f: j.psdF, p: v.psd } }]))])),
    };
  }
  /* The same shape as fromPersonFile, for trials measured here in the browser at one trim. */
  function detailFromMeasured(sub, trim) {
    return { traces: Object.fromEntries(sub.trials.map((t) => [t.id, { fs: t.fs, ap: t.ap, ml: t.ml }])), curves: { [trim]: P3.conditionCurves(sub) } };
  }

  return { TRIMS, cohortFile, fromCohortFile, personFile, fromPersonFile, detailFromMeasured, encodeTrace, decodeTrace, sig };
})();

/* ======================= state shared by every widget on the page ======================= */
const C = Core, CONDS = P3.CONDS;
const DATA_URL = '/data/balance/';
const S = {
  source: 'hbedb', /* 'hbedb' (precomputed) or 'files' (loaded by the reader) */
  trim: 0, res: null, subject: null, trial: null, busy: false, started: false,
  hbedbDetails: new Map(), fileDetails: new Map(), files: null,
  status: '', err: false, progress: null,
  listeners: new Set(), hosts: new Map(),
};
const emit = (...topics) => { for (const l of [...S.listeners]) if (topics.some((t) => l.topics.includes(t))) l.update(); };
const subjectOf = (id = S.subject) => (S.res ? S.res.subjects.find((s) => s.id === id) || null : null);
const detailOf = () => (S.source === 'hbedb' ? S.hbedbDetails : S.fileDetails).get(S.subject) || null;
const subjLabel = (s) => `Person ${s.id}${s.sex ? `, ${s.sex}` : ''}${s.meta.Age ? `, ${Math.round(parseFloat(s.meta.Age))} y` : ''}`;
const setStatus = (html, err = false) => { S.status = html; S.err = err; emit('status'); };
const setProgress = (f, label) => { S.progress = f; if (label) { S.status = `${C.esc(label)}…`; S.err = false; } emit('status'); };
const plural = (n, one, many) => `${n.toLocaleString('en-US')} ${n === 1 ? one : many}`;

async function fetchJSON(path) {
  const r = await fetch(DATA_URL + path);
  if (!r.ok) throw new Error(`Could not load ${DATA_URL}${path} (${r.status}).`);
  return r.json();
}

function defaultTrial() {
  const sub = subjectOf(); if (!sub) return null;
  const t = P3.pickRep(sub, CONDS[0].key) || sub.trials[0]; return t ? t.id : null;
}
function applyResult(res) {
  S.res = res;
  if (!subjectOf()) S.subject = res.subjects.length ? res.subjects[0].id : null;
  if (!subjectOf() || !subjectOf().trials.some((t) => t.id === S.trial)) S.trial = defaultTrial();
  emit('data', 'subject', 'trial', 'detail');
  loadDetail();
}
function selectSubject(id) {
  if (id === S.subject) return;
  S.subject = id; S.trial = defaultTrial();
  emit('subject', 'trial', 'detail');
  loadDetail();
}
function selectTrial(id) { S.trial = id; emit('trial'); }

async function loadDetail() {
  const id = S.subject;
  if (id == null || S.source !== 'hbedb' || S.hbedbDetails.has(id)) return;
  S.hbedbDetails.set(id, null); /* loading */
  try {
    S.hbedbDetails.set(id, Data.fromPersonFile(await fetchJSON(`people/${id}.json`)));
  } catch (e) {
    S.hbedbDetails.delete(id); setStatus(C.esc(e.message), true); return;
  }
  if (S.subject === id && S.source === 'hbedb') emit('detail', 'trial');
}

async function loadHbedb() {
  if (S.busy) return; S.busy = true; setStatus('Loading the Human Balance Evaluation Database…');
  try {
    const res = Data.fromCohortFile(await fetchJSON(`cohort-${S.trim}.json`));
    if (S.source !== 'hbedb') { S.subject = null; S.source = 'hbedb'; }
    S.files = null; S.fileDetails = new Map();
    applyResult(res);
    setStatus(`<b>Human Balance Evaluation Database</b>: ${plural(res.subjects.length, 'person', 'people')}, ${plural(res.trials.length, 'trial', 'trials')}, measured in advance with this page's code.`);
  } catch (e) { setStatus(C.esc(e.message || String(e)), true); console.warn(e); }
  finally { S.busy = false; S.progress = null; emit('status', 'data'); }
}

async function analyzeFiles(problems = []) {
  if (S.busy) return; S.busy = true;
  try {
    const res = await P3.analyze(S.files, { trim: S.trim }, setProgress);
    S.source = 'files';
    S.fileDetails = new Map(res.subjects.map((s) => [s.id, Data.detailFromMeasured(s, S.trim)]));
    applyResult(res);
    const unknown = S.files.filter((t) => t.cond === 'Unknown').length;
    setStatus(`<b>Your files</b>: ${plural(res.trials.length, 'trial', 'trials')} from ${plural(res.subjects.length, 'person', 'people')}, measured in this browser.${unknown ? ` ${unknown} without a condition (add BDSinfo.txt).` : ''}${problems.length ? ` ${C.esc(problems.join(' '))}` : ''}`);
  } catch (e) { setStatus(C.esc(e.message || String(e)), true); console.warn(e); }
  finally { S.busy = false; S.progress = null; emit('status', 'data'); }
}

async function loadFiles(files) {
  if (!files.length || S.busy) return;
  try {
    setProgress(0.01, 'Reading files');
    const infoFile = files.find((f) => /\.txt$/i.test(f.name)), heads = files.filter((f) => /\.hea$/i.test(f.name)), problems = [];
    const info = infoFile ? P3.parseInfo(await infoFile.text()) : null;
    if (!heads.length) throw new Error('Choose the trials\' .hea and .dat files (and BDSinfo.txt for conditions).');
    const trials = [];
    for (const h of heads) {
      try {
        const hdr = C.parseWFDBHeader(await h.text(), h.name), bufs = new Map();
        for (const fn of new Set(hdr.signals.map((s) => s.file))) { const f = files.find((x) => x.name.toLowerCase() === fn.toLowerCase()); if (!f) throw new Error(`${fn} is missing`); bufs.set(fn, await f.arrayBuffer()); }
        trials.push(P3.trialFromWFDB(hdr, C.wfdbChannels(hdr, bufs), info));
      } catch (e) { problems.push(`${h.name}: ${e.message}`); }
    }
    if (!trials.length) throw new Error(problems.join(' '));
    if (!info) problems.unshift('No BDSinfo.txt was chosen, so conditions are unknown and only per-trial measures are meaningful.');
    S.files = P3.numberReps(trials); S.subject = null;
    await analyzeFiles(problems);
  } catch (e) { S.progress = null; setStatus(C.esc(e.message || String(e)), true); }
}

function setTrim(trim) {
  if (trim === S.trim || S.busy) return;
  S.trim = trim;
  if (S.source === 'files' && S.files) analyzeFiles(); else loadHbedb();
}

function start() { if (S.started) return; S.started = true; loadHbedb(); }

/* ======================= views: one per {anywidget} on the page ======================= */
const swatch = (color, cls = '') => `<i class="${cls}" style="background:var(--bal-${color})"></i>`;
const legendHTML = (conds) => conds.map((c) => `<span>${swatch(c.color)}${C.esc(c.short)}</span>`).join('');
const waiting = () => (S.err ? 'No data' : 'Loading…');

const VIEWS = {
  controls(root) {
    root.innerHTML = `
      <div class="controls">
        <span class="btn">Load HBEDB files…<input type="file" accept=".hea,.dat,.txt" multiple aria-label="Choose BDSinfo.txt and BDS trial .hea and .dat files"></span>
        <button class="btn" type="button" data-back hidden>Back to the full dataset</button>
        <label class="field">Person <select data-subj></select></label>
        <label class="field">Discard first <select data-trim>${Data.TRIMS.map((t) => `<option value="${t}">${t} s</option>`).join('')}</select></label>
      </div>
      <p class="status" role="status" aria-live="polite"></p>
      <div class="progress"><i></i></div>`;
    const $ = (s) => root.querySelector(s), file = $('input[type=file]'), back = $('[data-back]'), subj = $('[data-subj]'), trim = $('[data-trim]'), status = $('.status'), prog = $('.progress');
    file.addEventListener('change', () => { const files = [...file.files]; file.value = ''; loadFiles(files); });
    back.addEventListener('click', () => loadHbedb());
    subj.addEventListener('change', () => selectSubject(+subj.value));
    trim.addEventListener('change', () => setTrim(+trim.value));
    let shownFor = null;
    return {
      topics: ['status', 'data', 'subject'],
      update() {
        status.innerHTML = S.status; status.classList.toggle('err', S.err);
        prog.classList.toggle('on', S.progress != null); prog.firstChild.style.width = `${Math.round((S.progress || 0) * 100)}%`;
        back.hidden = S.source !== 'files';
        trim.value = String(S.trim); trim.disabled = subj.disabled = S.busy;
        if (S.res && shownFor !== S.res) { shownFor = S.res; subj.innerHTML = S.res.subjects.map((s) => `<option value="${s.id}">${C.esc(subjLabel(s))}</option>`).join(''); }
        if (S.subject != null) subj.value = String(S.subject);
      },
    };
  },

  statokinesigrams(root) {
    root.innerHTML = '<p class="figsub" data-sub></p><div class="stabs"></div>';
    const sub = root.querySelector('[data-sub]'), grid = root.querySelector('.stabs'), plots = [], subs = [];
    for (const c of CONDS) {
      const fig = document.createElement('div'); fig.className = 'stab';
      fig.innerHTML = `<p class="fighead">${swatch(c.color, 'dot')}${C.esc(c.label)}</p><p class="figsub"></p><div></div>`;
      grid.appendChild(fig); subs.push(fig.children[1]);
      plots.push(new C.XYPlot(fig.lastChild, { height: 250, x: { min: -1, max: 1 }, y: { min: -1, max: 1 }, series: [], empty: waiting(), ariaLabel: `Centre of pressure path, ${c.label}` }));
    }
    return {
      plots, topics: ['data', 'subject', 'detail'],
      update() {
        const s = subjectOf();
        if (!s) { sub.textContent = ''; plots.forEach((p) => p.setOptions({ series: [], empty: waiting() })); return; }
        sub.textContent = `${subjLabel(s)}${s.ageGroup ? `, ${s.ageGroup === 'Old' ? '60 or older' : 'younger than 60'}` : ''}. Each panel shows the repetition with the median sway area.`;
        const d = detailOf(), reps = CONDS.map((c) => P3.pickRep(s, c.key));
        const traces = reps.map((t) => (t && d && d.traces[t.id] ? P3.displayTrace(d.traces[t.id], S.trim) : null));
        let L = 0.5; for (const tr of traces) if (tr) for (const a of [tr.ap, tr.ml]) for (let i = 0; i < a.length; i++) L = Math.max(L, Math.abs(a[i]));
        L = Math.ceil(L * 1.08 * 2) / 2;
        const ticks = C.niceTicks(-L, L, 2), fmt = (v) => String(+v.toFixed(1));
        reps.forEach((t, j) => {
          const c = CONDS[j], tr = traces[j];
          if (!t) { subs[j].textContent = 'no trial'; plots[j].setOptions({ series: [], empty: 'No trial in this condition' }); return; }
          subs[j].textContent = `${C.fmt(t.m.area, 2)} cm² area, ${C.fmt(t.m.vel, 2)} cm/s`;
          const series = [{ kind: 'ellipse', color: 'ink', width: 1.8, cx: 0, cy: 0, a: t.m.ellA, b: t.m.ellB, th: t.m.ellTh }];
          if (tr) { const step = Math.max(1, Math.round(tr.fs / 50)), x = [], y = []; for (let i = 0; i < tr.ml.length; i += step) { x.push(tr.ml[i]); y.push(tr.ap[i]); } series.unshift({ kind: 'line', color: c.color, width: 1.1, alpha: 0.9, x, y }); }
          plots[j].setOptions({ empty: tr ? null : waiting(), equal: true, height: plots[j].host.clientWidth < 200 ? 200 : 250, x: { min: -L, max: L, ticks, fmt }, y: { min: -L, max: L, ticks, fmt }, yLabelWidth: 34, right: 8, series });
        });
      },
    };
  },

  timeseries(root) {
    root.innerHTML = `
      <div class="tshead"><label class="field">Trial <select data-trial></select></label>
      <span class="legend"><span>${swatch('s1')}<span data-name></span></span></span></div>
      <div data-plot></div>`;
    const sel = root.querySelector('[data-trial]'), key = root.querySelector('.legend i'), name = root.querySelector('[data-name]'), host = root.querySelector('[data-plot]'), plots = [];
    sel.addEventListener('change', () => selectTrial(sel.value));
    let shownFor = null;
    return {
      plots, topics: ['data', 'subject', 'trial', 'detail'],
      update() {
        const s = subjectOf();
        if (!s) { sel.innerHTML = ''; name.textContent = waiting(); return; }
        if (shownFor !== s) {
          shownFor = s;
          const opts = s.trials.slice().sort((a, b) => CONDS.findIndex((c) => c.key === a.cond) - CONDS.findIndex((c) => c.key === b.cond) || a.id.localeCompare(b.id));
          sel.innerHTML = opts.map((t) => `<option value="${C.esc(t.id)}">${C.esc(t.id)}: ${C.esc((CONDS.find((c) => c.key === t.cond) || { short: t.cond }).short)}</option>`).join('');
        }
        sel.value = S.trial;
        const t = s.trials.find((x) => x.id === S.trial), d = detailOf(), raw = t && d && d.traces[t.id];
        const c = (t && CONDS.find((k) => k.key === t.cond)) || { color: 's1', label: t ? t.cond : '' };
        key.style.background = `var(--bal-${c.color})`;
        name.textContent = `${c.label}: anteroposterior (top) and mediolateral (bottom), cm`;
        if (!raw) { if (!plots.length) host.textContent = waiting(); return; }
        const tr = P3.displayTrace(raw, S.trim), fs = tr.fs;
        let lim = 0.3; for (const a of [tr.ap, tr.ml]) for (let i = 0; i < a.length; i++) lim = Math.max(lim, Math.abs(a[i])); lim *= 1.1;
        const track = (title, y) => ({ title, unit: 'cm', h: 96, y: { min: -lim, max: lim, ticks: C.niceTicks(-lim, lim, 3), fmt: (v) => String(+v.toFixed(1)) }, series: [{ kind: 'line', color: c.color, width: 1.5, t0: S.trim, dt: 1 / fs, y, hoverDot: true }] });
        const o = {
          xUnit: 's', t0: S.trim, t1: S.trim + tr.ap.length / fs, clock0: null, tracks: [track('Anteroposterior', tr.ap), track('Mediolateral', tr.ml)],
          tooltip: (tt) => { const k = Math.max(0, Math.min(tr.ap.length - 1, Math.round((tt - S.trim) * fs))); return [{ head: true, value: `${tt.toFixed(2)} s` }, { color: c.color, value: `${tr.ap[k].toFixed(2)} cm`, label: 'AP' }, { color: c.color, value: `${tr.ml[k].toFixed(2)} cm`, label: 'ML' }]; },
          ariaLabel: 'Centre of pressure over time',
        };
        if (!plots.length) { host.textContent = ''; plots.push(new C.TrackPlot(host, o)); } else plots[0].setOptions(o);
      },
    };
  },

  'person-table'(root) {
    root.innerHTML = `
      <div class="key"></div>
      <div class="tbl"><table class="ctable"><thead></thead><tbody></tbody></table></div>
      <p class="figsub">Means of the repetitions in each condition. Romberg quotient = eyes-closed ÷ eyes-open sway area; foam ratio = foam ÷ firm.</p>
      <p><button class="btn" type="button" data-copy>Copy trial table (CSV)</button></p>
      <div data-copybox></div>`;
    const $ = (s) => root.querySelector(s), copy = $('[data-copy]');
    copy.addEventListener('click', async () => {
      if (!S.res) return; const csv = P3.trialCSV(S.res);
      try { await navigator.clipboard.writeText(csv); copy.textContent = 'Copied'; setTimeout(() => { copy.textContent = 'Copy trial table (CSV)'; }, 1600); }
      catch (e) { const ta = document.createElement('textarea'); ta.className = 'copybox'; ta.readOnly = true; ta.value = csv; ta.setAttribute('aria-label', 'Trial table as CSV'); $('[data-copybox]').replaceChildren(ta); ta.select(); }
    });
    return {
      topics: ['data', 'subject'],
      update() {
        $('[data-copybox]').replaceChildren();
        const sub = subjectOf();
        if (!sub) { $('.key').innerHTML = ''; $('thead').innerHTML = ''; $('tbody').innerHTML = `<tr><td>${waiting()}</td></tr>`; return; }
        const has = CONDS.filter((c) => sub.cond[c.key]), v = (k, key) => (sub.cond[k] ? sub.cond[k].mean[key] : NaN);
        const key = [[C.fmt(sub.rqFirm, 2), 'Romberg quotient, firm'], [C.fmt(sub.rqFoam, 2), 'Romberg quotient, foam'], [C.fmt(sub.frEO, 2), 'foam ratio, eyes open'], [`${C.fmt(v('EC-Foam', 'area') / v('EO-Firm', 'area'), 1)}×`, 'area, hardest vs easiest condition']];
        $('.key').innerHTML = key.map(([a, b]) => `<div><b>${C.esc(a)}</b><span>${C.esc(b)}</span></div>`).join('');
        $('thead').innerHTML = `<tr><th>${C.esc(subjLabel(sub))}</th>${has.map((c) => `<th class="num">${swatch(c.color, 'sw')}${C.esc(c.short)}</th>`).join('')}</tr>`;
        const rows = P3.METRICS.map((M) => `<tr><td>${C.esc(M.label)}${M.unit ? ` (${C.esc(M.unit)})` : ''}</td>${has.map((c) => `<td class="num">${C.fmt(v(c.key, M.k), M.d)}</td>`).join('')}</tr>`);
        rows.push(`<tr><td>Trial-to-trial CV of area (%)</td>${has.map((c) => `<td class="num">${C.fmt(v(c.key, 'cvArea'), 0)}</td>`).join('')}</tr>`);
        $('tbody').innerHTML = rows.join('');
      },
    };
  },

  diffusion(root) {
    root.innerHTML = '<div class="legend"></div><div data-plot></div>';
    const legend = root.querySelector('.legend'), host = root.querySelector('[data-plot]');
    const plot = new C.XYPlot(host, { height: 250, x: { type: 'log', min: 0.01, max: 10 }, y: { type: 'log', min: 1e-4, max: 10 }, series: [], empty: waiting(), ariaLabel: 'Stabilogram diffusion plot' });
    return {
      plots: [plot], topics: ['data', 'subject', 'detail'],
      update() {
        const sub = subjectOf(), d = detailOf(), cur = d && d.curves[S.trim];
        if (!sub || !cur) { legend.innerHTML = ''; plot.setOptions({ series: [], empty: waiting() }); return; }
        const has = CONDS.filter((c) => sub.cond[c.key] && cur[c.key]), narrow = host.clientWidth < 420, series = [];
        legend.innerHTML = legendHTML(has);
        let ymin = Infinity, ymax = 0;
        for (const c of has) {
          const { dt, msd } = cur[c.key].sda;
          msd.forEach((y) => { if (y > 0) { ymin = Math.min(ymin, y); ymax = Math.max(ymax, y); } });
          series.push({ name: c.short, color: c.color, x: dt, y: msd, hover: true, label: narrow ? '' : c.short });
          const tc = sub.cond[c.key].mean.tc, msdc = sub.cond[c.key].mean.msdc;
          if (tc > 0.01 && tc < 10 && msdc > 0) series.push({ kind: 'points', color: c.color, r: 4.5, x: [tc], y: [msdc] });
        }
        if (!Number.isFinite(ymin)) { ymin = 1e-3; ymax = 1; }
        plot.setOptions({
          empty: null, height: 250, hover: 'x', right: narrow ? 12 : 70,
          xTipFmt: (x) => `Δt ${x < 1 ? x.toFixed(2) : x.toFixed(1)} s`, yTipFmt: (y) => `${C.fmtSig(y, 3)} cm²`,
          x: { type: 'log', min: 0.01, max: 10, label: 'time lag (s)', fmt: (v) => String(v) },
          y: { type: 'log', min: Math.pow(10, Math.floor(Math.log10(ymin))), max: Math.pow(10, Math.ceil(Math.log10(ymax))) }, series,
        });
      },
    };
  },

  spectrum(root) {
    root.innerHTML = '<div class="legend"></div><div data-plot></div>';
    const legend = root.querySelector('.legend'), host = root.querySelector('[data-plot]');
    const plot = new C.XYPlot(host, { height: 230, x: { type: 'log', min: 0.05, max: 5 }, y: { type: 'log', min: 1e-4, max: 1 }, series: [], empty: waiting(), ariaLabel: 'Sway spectrum' });
    return {
      plots: [plot], topics: ['data', 'subject', 'detail'],
      update() {
        const sub = subjectOf(), d = detailOf(), cur = d && d.curves[S.trim];
        if (!sub || !cur) { legend.innerHTML = ''; plot.setOptions({ series: [], empty: waiting() }); return; }
        const has = CONDS.filter((c) => sub.cond[c.key] && cur[c.key]), series = [];
        legend.innerHTML = legendHTML(has);
        let pmin = Infinity, pmax = 0;
        for (const c of has) {
          const { f, p } = cur[c.key].psd;
          p.forEach((y) => { if (y > 0) { pmin = Math.min(pmin, y); pmax = Math.max(pmax, y); } });
          series.push({ name: c.short, color: c.color, x: f, y: p, hover: true });
        }
        if (!(pmax > 0)) { pmin = 1e-4; pmax = 1; }
        const lo = Math.max(pmin, pmax * 2e-4);
        plot.setOptions({
          empty: null, height: 230, hover: 'x', xTipFmt: (x) => `${x.toFixed(2)} Hz`, yTipFmt: (y) => `${C.fmtSig(y, 3)} cm²/Hz`,
          x: { type: 'log', min: 0.05, max: 5, label: 'frequency (Hz)', ticks: [0.05, 0.1, 0.2, 0.5, 1, 2, 5], fmt: (v) => String(v) },
          y: { type: 'log', min: Math.pow(10, Math.floor(Math.log10(lo))), max: Math.pow(10, Math.ceil(Math.log10(pmax))) }, series,
        });
      },
    };
  },

  'cohort-summary'(root) {
    root.innerHTML = '<p class="figsub" data-sub></p><div class="qbig"></div>';
    const sub = root.querySelector('[data-sub]'), qbig = root.querySelector('.qbig');
    return {
      topics: ['data'],
      update() {
        if (!S.res) { sub.textContent = waiting(); qbig.innerHTML = ''; return; }
        const K = S.res.cohort, subs = S.res.subjects;
        const nY = subs.filter((s) => s.ageGroup === 'Young').length, nO = subs.filter((s) => s.ageGroup === 'Old').length;
        sub.textContent = `${plural(subs.length, 'person', 'people')}${nY + nO ? ` (${nY} younger than 60, ${nO} aged 60 or older)` : ''}, ${K.nFull} with all four conditions.${K.nFull < 5 ? ' Cohort statistics need at least five people with all four conditions.' : ''}`;
        if (K.nFull < 5) { qbig.innerHTML = ''; return; }
        const w = (x) => `p ${C.fmtP(x.p)}, r = ${C.fmt(x.effect, 2)}`;
        qbig.innerHTML = [
          [`${C.fmt(K.medRqFirm, 2)} → ${C.fmt(K.medRqFoam, 2)}`, `median Romberg quotient, firm → foam (${w(K.interaction)})`],
          [`${C.fmt(K.medFrEO, 2)}×`, `median foam ratio with eyes open (${w(K.foamVsFirm)})`],
          [`${C.fmt(K.byCond[3].medArea / K.byCond[0].medArea, 1)}×`, 'median area, eyes closed on foam vs eyes open on firm'],
        ].map(([a, b]) => `<div><b>${C.esc(a)}</b><span>${C.esc(b)}</span></div>`).join('');
      },
    };
  },

  'cohort-areas'(root) {
    root.innerHTML = `<div class="legend"><span>${swatch('s1', 'dot')}Younger than 60</span><span>${swatch('s2', 'dot')}60 and older</span><span>${swatch('ink')}Group median</span></div><div data-plot></div>`;
    const plot = new C.XYPlot(root.querySelector('[data-plot]'), { height: 280, x: { type: 'cat', cats: CONDS.map((c) => c.short) }, y: { type: 'log', min: 0.1, max: 10 }, series: [], empty: waiting(), ariaLabel: 'Sway area by condition and age group' });
    return {
      plots: [plot], topics: ['data'],
      update() {
        if (!S.res) { plot.setOptions({ series: [], empty: waiting() }); return; }
        const subs = S.res.subjects, groups = [['Young', 's1', -14], ['Old', 's2', 14]], series = [], segs = []; let lo = Infinity, hi = 0;
        for (const [g, col, dx] of groups) {
          const idx = [], xs = [], ys = [], jit = [];
          subs.forEach((s, si) => CONDS.forEach((c, ci) => { if (s.ageGroup !== g || !s.cond[c.key]) return; const a = s.cond[c.key].mean.area; if (!(a > 0)) return; idx.push([si, ci]); xs.push(ci); ys.push(a); jit.push(dx + ((C.hashIndex(si * 7 + ci, 3) % 1000) / 1000 - 0.5) * 16); lo = Math.min(lo, a); hi = Math.max(hi, a); }));
          series.push({ kind: 'points', color: col, r: 3.2, alpha: 0.7, x: xs, y: ys, jitter: jit, hover: true, idx, name: g });
          CONDS.forEach((c, ci) => { const v = ys.filter((_, i) => xs[i] === ci); if (v.length) { const m = C.median(v); segs.push([ci, m, ci, m, dx - 11, dx + 11]); } });
        }
        series.push({ kind: 'segments', color: 'ink', width: 2.5, segs });
        if (!Number.isFinite(lo)) { lo = 0.1; hi = 10; }
        plot.setOptions({
          empty: null, height: 280, hover: 'nearest', x: { type: 'cat', cats: CONDS.map((c) => c.short) },
          y: { type: 'log', min: Math.pow(10, Math.floor(Math.log10(lo))), max: Math.pow(10, Math.ceil(Math.log10(hi))), label: 'ellipse area (cm²)' }, series,
          tooltip: (s, i) => { const [si, ci] = s.idx[i], sub = subs[si]; return [{ head: true, value: subjLabel(sub) }, { color: s.color, value: `${C.fmt(sub.cond[CONDS[ci].key].mean.area, 2)} cm²`, label: CONDS[ci].label.toLowerCase() }]; },
          onPick: (s, i) => { selectSubject(subs[s.idx[i][0]].id); const to = S.hosts.get('statokinesigrams'); if (to) to.scrollIntoView({ behavior: 'smooth', block: 'center' }); },
        });
      },
    };
  },

  romberg(root) {
    root.innerHTML = '<div data-plot></div>';
    const plot = new C.XYPlot(root.firstChild, { height: 280, x: { type: 'cat', cats: ['Firm surface', 'Foam'] }, y: { type: 'log', min: 0.5, max: 4 }, series: [], empty: waiting(), ariaLabel: 'Romberg quotient firm versus foam' });
    return {
      plots: [plot], topics: ['data'],
      update() {
        if (!S.res) { plot.setOptions({ series: [], empty: waiting() }); return; }
        const full = S.res.subjects.filter((s) => CONDS.every((c) => s.cond[c.key]));
        const rq = full.map((s) => [s.rqFirm, s.rqFoam]).filter((p) => p.every((v) => v > 0 && Number.isFinite(v)));
        const all = rq.flat(), rlo = all.length ? Math.min(...all, 1) : 0.5, rhi = all.length ? Math.max(...all) : 4;
        const med = [C.median(rq.map((p) => p[0])), C.median(rq.map((p) => p[1]))];
        plot.setOptions({
          empty: null, height: 280, hover: 'nearest', x: { type: 'cat', cats: ['Firm surface', 'Foam'], short: ['Firm', 'Foam'] },
          y: { type: 'log', min: Math.max(0.2, rlo * 0.85), max: rhi * 1.15, label: 'Romberg quotient (EC ÷ EO area)', fmt: (v) => String(+v.toFixed(1)) },
          series: [{ kind: 'segments', color: 'muted', width: 1, alpha: 0.35, segs: rq.map((p) => [0, p[0], 1, p[1]]) }, { kind: 'line', color: 'ink', width: 3, x: [0, 1], y: med }, { kind: 'points', color: 'ink', r: 5, x: [0, 1], y: med, hover: true, name: 'median', label: rq.length ? `median ${C.fmt(med[1], 2)}` : '', labelAt: [1, med[1]] }],
          tooltip: (s, i) => [{ head: true, value: i ? 'Foam' : 'Firm surface' }, { value: C.fmt(s.y[i], 2), label: 'median Romberg quotient' }],
        });
      },
    };
  },

  'sex-table'(root) {
    root.innerHTML = `<div class="tbl"><table class="ctable"><thead><tr><th>Condition</th><th class="num">SD of log area, women</th><th class="num">SD of log area, men</th><th class="num">p</th><th class="num">Trial CV, women</th><th class="num">Trial CV, men</th></tr></thead><tbody></tbody></table></div>`;
    const body = root.querySelector('tbody');
    return {
      topics: ['data'],
      update() {
        const K = S.res && S.res.cohort;
        body.innerHTML = !S.res ? `<tr><td colspan="6">${waiting()}</td></tr>`
          : K.sex ? K.sex.map((r) => `<tr><td>${C.esc(CONDS.find((c) => c.key === r.key).label)}</td><td class="num">${C.fmt(r.sdF, 2)} (n ${r.nF})</td><td class="num">${C.fmt(r.sdM, 2)} (n ${r.nM})</td><td class="num">${C.fmtP(r.p)}</td><td class="num">${C.fmt(r.cvF, 0)}%</td><td class="num">${C.fmt(r.cvM, 0)}%</td></tr>`).join('')
          : '<tr><td colspan="6">Needs at least five people with all four conditions and recorded sex.</td></tr>';
      },
    };
  },
};

function render({ model, el }) {
  const name = model.get('view'), make = VIEWS[name];
  if (!make) { el.textContent = `Unknown balance view "${name}".`; return undefined; }
  const root = document.createElement('div'); root.className = `bal bal-${name}`;
  el.appendChild(root);
  const view = make(root);
  S.listeners.add(view); S.hosts.set(name, root);
  view.update();
  start();
  return () => {
    S.listeners.delete(view);
    if (S.hosts.get(name) === root) S.hosts.delete(name);
    for (const p of view.plots || []) p.destroy();
  };
}

export { Core, P3, Data };
export default { render };
