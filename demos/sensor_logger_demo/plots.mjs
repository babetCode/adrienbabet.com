// Live strip charts of the raw sensor streams and the estimated attitude.
import { clamp } from './math.mjs';
import { $, app, C, decimalsOf, el, fmtNum, FONT, MONO, niceStep, O3, RAD, view, Z3 } from './ui.mjs';

class StripChart {
  constructor(host, o) {
    this.o = o;
    this.cap = 8192;
    this.t = new Float64Array(this.cap);
    this.v = [0, 1, 2].map(() => new Float32Array(this.cap));
    this.n = 0; this.head = 0; this.range = null; this.hover = null; this.focus = false;
    this.unitEl = el('span', {class: 'chart-unit'}, o.unit);
    this.legend = el('ul', {class: 'legend'});
    this.vals = o.names.map((nm, i) => {
      const val = el('span', {class: 'lg-val'}, '—');
      this.legend.append(el('li', null, el('span', {class: 'key', style: `--c:${o.colors[i]}`}), nm, val));
      return val;
    });
    this.box = el('div', {class: 'chart-canvas'});
    this.canvas = el('canvas', {tabindex: '0', role: 'img', 'aria-label': `${o.title} plot. Current values are listed above it.`});
    this.tip = el('div', {class: 'tip', hidden: true});
    this.box.append(this.canvas, this.tip);
    this.root = el('figure', {class: 'chart'},
      el('figcaption', {class: 'chart-head'}, el('span', {class: 'chart-title'}, o.title), this.unitEl), this.legend, this.box);
    host.append(this.root);
    this.ctx = this.canvas.getContext('2d');
    this.canvas.addEventListener('pointermove', e => { const r = this.canvas.getBoundingClientRect(); this.hover = {x: e.clientX - r.left, y: e.clientY - r.top}; });
    this.canvas.addEventListener('pointerleave', () => { this.hover = null; this.tip.hidden = true; });
    this.canvas.addEventListener('focus', () => { this.focus = true; });
    this.canvas.addEventListener('blur', () => { this.focus = false; this.tip.hidden = true; });
    new ResizeObserver(() => this.resize()).observe(this.box);
    this.resize();
  }
  setUnit(u) { this.unitEl.textContent = u; this.range = null; }
  resize() {
    const r = this.box.getBoundingClientRect();
    this.dpr = Math.min(2, window.devicePixelRatio || 1);
    this.w = r.width; this.h = r.height;
    this.canvas.width = Math.max(1, Math.round(r.width * this.dpr));
    this.canvas.height = Math.max(1, Math.round(r.height * this.dpr));
  }
  push(t, a, b, c) {
    const i = this.head;
    this.t[i] = t; this.v[0][i] = a; this.v[1][i] = b; this.v[2][i] = c;
    this.head = (i + 1) % this.cap;
    if (this.n < this.cap) this.n++;
  }
  clear() { this.n = 0; this.head = 0; this.range = null; this.setVals(null); }
  at(k) { return (this.head - this.n + k + 2 * this.cap) % this.cap; }
  latest() { return this.n ? this.t[this.at(this.n - 1)] : null; }
  search(t) {   // first logical index with time >= t
    let lo = 0, hi = this.n - 1, ans = this.n;
    while (lo <= hi) { const m = (lo + hi) >> 1; if (this.t[this.at(m)] >= t) { ans = m; hi = m - 1; } else lo = m + 1; }
    return ans;
  }
  setVals(vals) { for (let s = 0; s < 3; s++) this.vals[s].textContent = vals ? fmtNum(vals[s], this.o.dec) : '—'; }
  draw(win, tEnd, tf) {
    const ctx = this.ctx, W = this.w, H = this.h;
    if (!W || !H) return;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const L = 48, R = 24, T = 6, B = 20, pw = W - L - R, ph = H - T - B;
    if (pw < 40 || ph < 30) return;
    const off = tf ? tf.off : Z3, sc = tf ? tf.sc : O3;
    const dec = tf && tf.dec != null ? tf.dec : this.o.dec;
    const t1 = tEnd != null ? tEnd : this.latest();
    if (t1 == null || this.n === 0) {
      ctx.fillStyle = C.ink3; ctx.font = `12px ${FONT}`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText('Waiting for data', L + pw / 2, T + ph / 2);
      return;
    }
    const t0 = t1 - win;
    const k0 = Math.max(0, this.search(t0) - 1);
    const k1 = Math.min(this.n - 1, this.search(t1 + 1e-9) - 1);
    const val = (s, i) => (this.v[s][i] - off[s]) * sc[s];
    let lo, hi;
    if (this.o.fixed) [lo, hi] = this.o.fixed;
    else {
      lo = Infinity; hi = -Infinity;
      for (let k = k0; k <= k1; k++) { const i = this.at(k); for (let s = 0; s < 3; s++) { const y = val(s, i); if (y < lo) lo = y; if (y > hi) hi = y; } }
      if (!isFinite(lo)) { lo = -1; hi = 1; }
      const span = Math.max(hi - lo, this.o.minSpan * (tf && tf.unitScale || 1));
      const mid = (hi + lo) / 2;
      lo = mid - span * 0.56; hi = mid + span * 0.56;
      if (!this.range) this.range = [lo, hi];
      else {
        const r = this.range;
        r[0] = lo < r[0] ? lo : r[0] + (lo - r[0]) * 0.05;
        r[1] = hi > r[1] ? hi : r[1] + (hi - r[1]) * 0.05;
      }
      [lo, hi] = this.range;
    }
    const X = t => L + (t - t0) / win * pw;
    const Y = v => T + (hi - v) / (hi - lo) * ph;
    ctx.lineWidth = 1;
    ctx.font = `10.5px ${MONO}`; ctx.textAlign = 'right'; ctx.textBaseline = 'middle'; ctx.fillStyle = C.ink2;
    const step = this.o.fixedStep || niceStep((hi - lo) / 4);
    const td = decimalsOf(step);
    for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) {
      const y = Math.round(Y(v)) + 0.5;
      ctx.strokeStyle = Math.abs(v) < step * 1e-6 ? C.axis : C.grid;
      ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(L + pw, y); ctx.stroke();
      ctx.fillText(fmtNum(v, td), L - 6, y);
    }
    const xs = win <= 6 ? 1 : win <= 12 ? 2 : 5;
    ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ctx.font = `10.5px ${FONT}`;
    for (let s = 0; s <= win + 1e-9; s += xs) {
      const x = Math.round(X(t1 - s)) + 0.5;
      ctx.strokeStyle = C.grid; ctx.beginPath(); ctx.moveTo(x, T); ctx.lineTo(x, T + ph); ctx.stroke();
      ctx.fillText(s === 0 ? 'now' : `−${s} s`, x, T + ph + 5);
    }
    ctx.save();
    ctx.beginPath(); ctx.rect(L, T - 3, pw, ph + 6); ctx.clip();
    ctx.lineWidth = 2; ctx.lineJoin = 'round'; ctx.lineCap = 'round';
    const dense = (k1 - k0) > pw * 2.5;
    for (let s = 0; s < 3 && k1 >= k0; s++) {
      ctx.strokeStyle = this.o.colors[s];
      ctx.beginPath();
      let started = false, prev = null, colX = null, fV = 0, mn = 0, mx = 0, lV = 0;
      const flush = () => {
        if (colX == null) return;
        if (!started) { ctx.moveTo(colX, Y(fV)); started = true; } else ctx.lineTo(colX, Y(fV));
        ctx.lineTo(colX, Y(mn)); ctx.lineTo(colX, Y(mx)); ctx.lineTo(colX, Y(lV));
        colX = null;
      };
      for (let k = k0; k <= k1; k++) {
        const i = this.at(k), v = val(s, i);
        if (this.o.wrap && prev != null && Math.abs(v - prev) > 180) { flush(); ctx.stroke(); ctx.beginPath(); started = false; }
        prev = v;
        const x = X(this.t[i]);
        if (!dense) { if (!started) { ctx.moveTo(x, Y(v)); started = true; } else ctx.lineTo(x, Y(v)); continue; }
        const px = Math.round(x);
        if (px !== colX) { flush(); colX = px; fV = mn = mx = lV = v; }
        else { if (v < mn) mn = v; if (v > mx) mx = v; lV = v; }
      }
      flush();
      ctx.stroke();
    }
    ctx.restore();
    const dot = (x, y, color) => {
      ctx.beginPath(); ctx.arc(x, y, 4, 0, 2 * Math.PI); ctx.fillStyle = color; ctx.fill();
      ctx.lineWidth = 2; ctx.strokeStyle = C.surface; ctx.stroke();
    };
    const last = this.at(Math.max(k0, k1));
    const ends = [0, 1, 2].map(s => ({s, x: X(this.t[last]), y: Y(val(s, last))})).filter(e => e.y >= T - 1 && e.y <= T + ph + 1);
    for (const e of ends) dot(e.x, e.y, this.o.colors[e.s]);
    ends.sort((a, b) => a.y - b.y);
    ctx.font = `11px ${FONT}`; ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.fillStyle = C.ink2;
    ends.forEach((e, j) => {
      const crowded = (j > 0 && e.y - ends[j - 1].y < 11) || (j < ends.length - 1 && ends[j + 1].y - e.y < 11);
      if (!crowded) ctx.fillText(this.o.short[e.s], e.x + 8, e.y);
    });
    let hk = null;
    if (this.hover && this.hover.x >= L && this.hover.x <= L + pw && k1 >= k0) {
      const th = t0 + (this.hover.x - L) / pw * win;
      let k = clamp(this.search(th), k0, k1);
      if (k > k0 && Math.abs(this.t[this.at(k - 1)] - th) < Math.abs(this.t[this.at(k)] - th)) k--;
      hk = k;
    } else if (this.focus && k1 >= k0) hk = k1;
    if (hk != null) {
      const i = this.at(hk), x = Math.round(X(this.t[i])) + 0.5;
      ctx.strokeStyle = C.ink3; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x, T); ctx.lineTo(x, T + ph); ctx.stroke();
      const vals = [0, 1, 2].map(s => val(s, i));
      vals.forEach((v, s) => dot(x, Y(v), this.o.colors[s]));
      this.showTip(x, vals, t1 - this.t[i], dec);
      this.setValsDec(vals, dec);
    } else {
      this.tip.hidden = true;
      this.setValsDec([0, 1, 2].map(s => val(s, last)), dec);
    }
  }
  setValsDec(vals, dec) { for (let s = 0; s < 3; s++) this.vals[s].textContent = fmtNum(vals[s], dec); }
  showTip(x, vals, ago, dec) {
    if (!this.tipRows) {
      this.tipTime = el('div', {class: 'tip-time'});
      this.tip.append(this.tipTime);
      this.tipRows = this.o.names.map((nm, s) => {
        const b = el('b');
        this.tip.append(el('div', {class: 'tip-row'}, el('span', {class: 'key', style: `--c:${this.o.colors[s]}`}), b, el('span', null, nm)));
        return b;
      });
    }
    this.tipTime.textContent = ago < 0.005 ? 'Latest sample' : `${ago.toFixed(2)} s ago`;
    vals.forEach((v, s) => { this.tipRows[s].textContent = fmtNum(v, dec); });
    this.tip.hidden = false;
    const tw = this.tip.offsetWidth;
    let left = x + 12;
    if (left + tw > this.w) left = x - 12 - tw;
    this.tip.style.left = `${Math.max(0, left)}px`;
  }
}

export const plots = {
  charts: null, paused: false, pauseT: null,
  init() {
    const host = $('#plots-grid'), xyz = [C.x, C.y, C.z];
    this.charts = {
      acc: new StripChart(host, {title: 'Accelerometer', unit: 'm/s²', names: ['x', 'y', 'z'], short: ['x', 'y', 'z'], colors: xyz, dec: 2, minSpan: 0.5}),
      gyr: new StripChart(host, {title: 'Gyroscope', unit: 'rad/s', names: ['x', 'y', 'z'], short: ['x', 'y', 'z'], colors: xyz, dec: 3, minSpan: 0.06}),
      mag: new StripChart(host, {title: 'Magnetometer', unit: 'µT', names: ['x', 'y', 'z'], short: ['x', 'y', 'z'], colors: xyz, dec: 1, minSpan: 6}),
      att: new StripChart(host, {title: 'Estimated attitude', unit: 'degrees', names: ['Pitch', 'Roll', 'Yaw'], short: ['P', 'R', 'Y'], colors: xyz, dec: 1, fixed: [-180, 180], fixedStep: 90, wrap: true}),
    };
    this.units();
  },
  units() { if (this.charts) this.charts.gyr.setUnit(view.gyroDeg ? '°/s' : 'rad/s'); },
  ingest(msg) {
    if (!this.charts) return;
    for (const k of ['acc', 'gyr', 'mag']) {
      for (const r of msg.raw[k]) this.charts[k].push(...r);
    }
    if (msg.ok && msg.t !== null) this.charts.att.push(msg.t, ...msg.euler);
  },
  clear() { if (this.charts) for (const c of Object.values(this.charts)) c.clear(); },
  /** Fit the vertical ranges afresh, after what is plotted changes. */
  rescale() { for (const c of Object.values(this.charts)) c.range = null; },
  tf(key) {
    const cal = view.calibrated && app.config ? app.config.calibration : null;
    if (key === 'gyr') {
      const d = view.gyroDeg ? RAD : 1;
      return {off: cal ? cal.gyroBias : Z3, sc: [d, d, d], unitScale: d, dec: view.gyroDeg ? 1 : 3};
    }
    if (key === 'mag' && cal && cal.magSource) return {off: cal.magOffset, sc: cal.magScale};
    return null;
  },
  togglePause() {
    this.paused = !this.paused;
    this.pauseT = this.paused ? Object.fromEntries(Object.entries(this.charts).map(([k, c]) => [k, c.latest()])) : null;
    const b = $('#btn-plot-pause');
    b.setAttribute('aria-pressed', String(this.paused));
    b.textContent = this.paused ? 'Resume' : 'Pause';
  },
  draw() {
    if (!view.plots || !this.charts) return;
    for (const [k, c] of Object.entries(this.charts)) c.draw(view.win, this.paused ? this.pauseT[k] : null, this.tf(k));
  },
};
