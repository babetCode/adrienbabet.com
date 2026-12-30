// Small helpers for building the page, and the state its parts share.
export const $ = (s, r = document) => r.querySelector(s);
export const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
export function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  if (attrs) for (const [k, v] of Object.entries(attrs)) {
    if (v === false || v == null) continue;
    if (k === 'class') e.className = v;
    else if (k.startsWith('on') && typeof v === 'function') e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? '' : String(v));
  }
  for (const k of kids) if (k != null) e.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return e;
}
const cssVar = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
export const C = {x: cssVar('--x'), y: cssVar('--y'), z: cssVar('--z'), grid: cssVar('--grid'), axis: cssVar('--axis'),
           ink2: cssVar('--ink-2'), ink3: cssVar('--ink-3'), ivory: cssVar('--ivory'), surface: cssVar('--enamel-1'),
           brass: cssVar('--brass')};
export const FONT = cssVar('--font'), MONO = cssVar('--mono');
export const Z3 = [0, 0, 0], O3 = [1, 1, 1];
export const RAD = 180 / Math.PI;
export function fmtNum(v, d) { if (v == null || !isFinite(v)) return '—'; const s = Math.abs(v).toFixed(d); return (v < 0 && Number(s) !== 0 ? '−' : '') + s; }
export function fmtSigned(v, d) { if (v == null || !isFinite(v)) return '—'; const s = Math.abs(v).toFixed(d); return (Number(s) === 0 ? ' ' : v < 0 ? '−' : '+') + s; }
export function decimalsOf(step) { let d = 0; while (d < 5 && Math.abs(Math.round(step * 10 ** d) - step * 10 ** d) > 1e-6) d++; return d; }
export function niceStep(raw) {
  if (!(raw > 0)) return 1;
  const p = 10 ** Math.floor(Math.log10(raw)), m = raw / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p;
}
export function toast(text, tone = 'info') {
  const t = el('div', {class: 'toast', 'data-tone': tone}, text);
  $('#toasts').append(t);
  setTimeout(() => t.remove(), tone === 'bad' ? 7000 : 4000);
}

/** localStorage, for a page that still has to work without it (private windows, blocked cookies). */
export const storage = {
  get(key) { try { return JSON.parse(localStorage.getItem(`sensor-logger-demo.${key}`)); } catch { return null; } },
  set(key, value) { try { localStorage.setItem(`sensor-logger-demo.${key}`, JSON.stringify(value)); } catch { /* not saved */ } },
};
/** View preferences. Call saveView() after changing one. */
export const view = {
  axes: true, trail: true, ghost: true, compass: true, follow: false, smoothing: 35,
  plots: false, win: 10, calibrated: false, gyroDeg: false, ...storage.get('view'),
};
export const saveView = () => storage.set('view', view);
/** The engine's latest reports, by type. */
export const app = { config: null, status: null, state: null, calib: null };
