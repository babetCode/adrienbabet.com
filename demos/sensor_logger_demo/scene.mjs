// The 3D view: the phone, its trail, a compass on the floor, and a ghost of the reference
// phone. Drawn with three.js, which is loaded from a CDN.
import { clamp, wrapPi } from './math.mjs';
import { $, C, FONT, view } from './ui.mjs';

const THREE_URLS = ['https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js',
                    'https://unpkg.com/three@0.160.0/build/three.module.js'];
async function loadThree() {
  let err;
  for (const u of THREE_URLS) {
    try { return await import(u); } catch (e) { err = e; console.warn('three.js did not load from', u, e); }
  }
  throw err;
}
const PH = {W: 0.0715, H: 0.1467, D: 0.0078, R: 0.0105};
const FLOOR_Z = -0.22;

function roundedRect(THREE, w, h, r) {
  const s = new THREE.Shape(), x = w / 2, y = h / 2;
  s.moveTo(-x + r, -y);
  s.lineTo(x - r, -y); s.absarc(x - r, -y + r, r, -Math.PI / 2, 0, false);
  s.lineTo(x, y - r); s.absarc(x - r, y - r, r, 0, Math.PI / 2, false);
  s.lineTo(-x + r, y); s.absarc(-x + r, y - r, r, Math.PI / 2, Math.PI, false);
  s.lineTo(-x, -y + r); s.absarc(-x + r, -y + r, r, Math.PI, Math.PI * 1.5, false);
  return s;
}
function canvasRoundRect(g, x, y, w, h, r) {
  g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath();
}
function smoothNormals(THREE, geo) {
  // ExtrudeGeometry is non-indexed, so its normals are per face. Average the
  // area-weighted face normals of coincident vertices for smooth bevels.
  const pos = geo.attributes.position, n = pos.count, acc = new Map(), keys = new Array(n);
  for (let i = 0; i < n; i++) keys[i] = `${Math.round(pos.getX(i) * 1e6)},${Math.round(pos.getY(i) * 1e6)},${Math.round(pos.getZ(i) * 1e6)}`;
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
  for (let i = 0; i + 2 < n; i += 3) {
    a.fromBufferAttribute(pos, i); b.fromBufferAttribute(pos, i + 1); c.fromBufferAttribute(pos, i + 2);
    b.sub(a); c.sub(a); b.cross(c);
    for (let k = 0; k < 3; k++) { const v = acc.get(keys[i + k]); if (v) v.add(b); else acc.set(keys[i + k], b.clone()); }
  }
  const out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const v = acc.get(keys[i]);
    if (!v) continue;
    const l = v.length() || 1;
    out[i * 3] = v.x / l; out[i * 3 + 1] = v.y / l; out[i * 3 + 2] = v.z / l;
  }
  geo.setAttribute('normal', new THREE.BufferAttribute(out, 3));
}
function remapUV(geo, w, h) {
  const pos = geo.attributes.position, uv = geo.attributes.uv;
  for (let i = 0; i < pos.count; i++) uv.setXY(i, pos.getX(i) / w + 0.5, pos.getY(i) / h + 0.5);
  uv.needsUpdate = true;
}
function makeScreenTexture(THREE, sw, sh) {
  const w = 512, h = Math.round(512 * sh / sw);
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  const g = c.getContext('2d');
  const bg = g.createLinearGradient(0, 0, w, h);
  bg.addColorStop(0, '#0d2027'); bg.addColorStop(1, '#173540');
  g.fillStyle = bg; g.fillRect(0, 0, w, h);
  const cx = w / 2, cy = h * 0.56;
  g.strokeStyle = 'rgba(208,166,80,0.30)'; g.lineWidth = 2;
  for (const r of [78, 160, 240]) { g.beginPath(); g.arc(cx, cy, r, 0, Math.PI * 2); g.stroke(); }
  const arrow = (x1, y1, color) => {
    g.strokeStyle = color; g.fillStyle = color; g.lineWidth = 10; g.lineCap = 'round';
    g.beginPath(); g.moveTo(cx, cy); g.lineTo(x1, y1); g.stroke();
    const a = Math.atan2(y1 - cy, x1 - cx);
    g.beginPath(); g.moveTo(x1 + Math.cos(a) * 28, y1 + Math.sin(a) * 28);
    g.lineTo(x1 + Math.cos(a + 2.5) * 24, y1 + Math.sin(a + 2.5) * 24);
    g.lineTo(x1 + Math.cos(a - 2.5) * 24, y1 + Math.sin(a - 2.5) * 24); g.closePath(); g.fill();
  };
  arrow(cx + 150, cy, C.x);
  arrow(cx, cy - 200, C.y);
  g.strokeStyle = C.z; g.lineWidth = 8; g.beginPath(); g.arc(cx, cy, 24, 0, Math.PI * 2); g.stroke();
  g.fillStyle = C.z; g.beginPath(); g.arc(cx, cy, 8, 0, Math.PI * 2); g.fill();
  g.font = `700 46px ${FONT}`; g.fillStyle = 'rgba(236,230,214,0.92)'; g.textAlign = 'center'; g.textBaseline = 'middle';
  g.fillText('x', cx + 210, cy); g.fillText('y', cx, cy - 262); g.fillText('z', cx - 50, cy + 52);
  g.fillStyle = '#040809'; canvasRoundRect(g, cx - 96, -20, 192, 62, 24); g.fill();
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = 8;
  return tex;
}
function makePhone(THREE) {
  const {W, H, D, R} = PH, bev = 0.0016;
  const g = new THREE.Group();
  const frameMat = new THREE.MeshStandardMaterial({color: 0xd3d7da, metalness: 0.85, roughness: 0.3});
  const bodyGeo = new THREE.ExtrudeGeometry(roundedRect(THREE, W - 2 * bev, H - 2 * bev, R - bev),
    {depth: D - 2 * bev, bevelEnabled: true, bevelThickness: bev, bevelSize: bev, bevelSegments: 6, curveSegments: 24});
  bodyGeo.translate(0, 0, -(D - 2 * bev) / 2);
  smoothNormals(THREE, bodyGeo);
  g.add(new THREE.Mesh(bodyGeo, frameMat));
  const back = new THREE.Mesh(new THREE.ShapeGeometry(roundedRect(THREE, W - 2 * bev - 0.0006, H - 2 * bev - 0.0006, R - bev - 0.0003), 24),
    new THREE.MeshStandardMaterial({color: 0xe8e4da, metalness: 0.0, roughness: 0.4}));
  back.position.z = -D / 2 - 0.00006; back.rotation.y = Math.PI; g.add(back);
  const sw = W - 0.0062, sh = H - 0.0062;
  const screenGeo = new THREE.ShapeGeometry(roundedRect(THREE, sw, sh, R - 0.0031), 24);
  remapUV(screenGeo, sw, sh);
  const tex = makeScreenTexture(THREE, sw, sh);
  const screen = new THREE.Mesh(screenGeo, new THREE.MeshStandardMaterial({map: tex, emissive: 0xffffff, emissiveMap: tex,
    emissiveIntensity: 0.6, roughness: 0.12, metalness: 0.0}));
  screen.position.z = D / 2 + 0.00006; g.add(screen);
  // single rear camera: top-left seen from the back, so +x, +y in the phone frame
  const cx = W / 2 - 0.0165, cy = H / 2 - 0.0165;
  const bumpGeo = new THREE.ExtrudeGeometry(roundedRect(THREE, 0.0185, 0.0185, 0.0055),
    {depth: 0.0007, bevelEnabled: true, bevelThickness: 0.0003, bevelSize: 0.0003, bevelSegments: 3, curveSegments: 16});
  smoothNormals(THREE, bumpGeo);
  const bump = new THREE.Mesh(bumpGeo, new THREE.MeshStandardMaterial({color: 0xe2ded4, metalness: 0.1, roughness: 0.3}));
  bump.rotation.y = Math.PI; bump.position.set(cx, cy, -D / 2); g.add(bump);
  const glass = new THREE.MeshStandardMaterial({color: 0x0b1215, metalness: 0.3, roughness: 0.08});
  const lens = new THREE.Mesh(new THREE.CylinderGeometry(0.0052, 0.0052, 0.0014, 40), glass);
  lens.rotation.x = Math.PI / 2; lens.position.set(cx, cy, -D / 2 - 0.0012); g.add(lens);
  const ring = new THREE.Mesh(new THREE.TorusGeometry(0.0054, 0.0005, 12, 48), frameMat);
  ring.position.set(cx, cy, -D / 2 - 0.0019); g.add(ring);
  const flash = new THREE.Mesh(new THREE.CircleGeometry(0.0011, 20), new THREE.MeshStandardMaterial({color: 0xf4e6c0, emissive: 0x3a3020}));
  flash.rotation.y = Math.PI; flash.position.set(cx - 0.0064, cy + 0.0064, -D / 2 - 0.00106); g.add(flash);
  const btn = (x, y, len) => { const m = new THREE.Mesh(new THREE.BoxGeometry(0.0009, len, 0.0024), frameMat); m.position.set(x, y, 0); g.add(m); };
  btn(-W / 2 - 0.0003, 0.040, 0.0065);
  btn(-W / 2 - 0.0003, 0.0265, 0.0105);
  btn(-W / 2 - 0.0003, 0.0135, 0.0105);
  btn(W / 2 + 0.0003, 0.028, 0.017);
  return g;
}
function makeAxes(THREE) {
  const g = new THREE.Group();
  const add = (axis, len, color) => {
    const mat = new THREE.MeshBasicMaterial({color, toneMapped: false});
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.0011, 0.0011, len, 10), mat);
    shaft.position.y = len / 2;
    const head = new THREE.Mesh(new THREE.ConeGeometry(0.0042, 0.012, 16), mat);
    head.position.y = len + 0.006;
    const a = new THREE.Group(); a.add(shaft, head);
    if (axis === 'x') a.rotation.z = -Math.PI / 2;
    if (axis === 'z') a.rotation.x = Math.PI / 2;
    g.add(a);
  };
  add('x', 0.072, C.x); add('y', 0.105, C.y); add('z', 0.055, C.z);
  return g;
}
function makeGhost(THREE) {
  const {W, H, D} = PH, g = new THREE.Group();
  const geo = new THREE.BoxGeometry(W, H, D);
  const ivory = 0xece6d6;
  g.add(new THREE.Mesh(geo, new THREE.MeshBasicMaterial({color: ivory, transparent: true, opacity: 0.08, depthWrite: false, toneMapped: false})));
  g.add(new THREE.LineSegments(new THREE.EdgesGeometry(geo), new THREE.LineBasicMaterial({color: ivory, transparent: true, opacity: 0.55, toneMapped: false})));
  // a bar near the top edge of the screen side tells front from back
  const top = new THREE.Mesh(new THREE.PlaneGeometry(W * 0.45, 0.004), new THREE.MeshBasicMaterial({color: ivory, transparent: true, opacity: 0.6, side: THREE.DoubleSide, depthWrite: false, toneMapped: false}));
  top.position.set(0, H / 2 - 0.008, D / 2 + 0.0004); g.add(top);
  return g;
}
function makeCompassTexture(THREE, magnetic) {
  const S = 1024, c = document.createElement('canvas'); c.width = c.height = S;
  const g = c.getContext('2d'), m = S / 2;
  const fade = g.createRadialGradient(m, m, 0, m, m, m);
  fade.addColorStop(0, 'rgba(36,74,88,0.50)'); fade.addColorStop(0.86, 'rgba(36,74,88,0.30)'); fade.addColorStop(1, 'rgba(36,74,88,0)');
  g.fillStyle = fade; g.beginPath(); g.arc(m, m, m, 0, Math.PI * 2); g.fill();
  const brass = a => `rgba(208,166,80,${a})`;
  const ring = (r, w, a) => { g.strokeStyle = brass(a); g.lineWidth = w; g.beginPath(); g.arc(m, m, r, 0, Math.PI * 2); g.stroke(); };
  ring(S * 0.46, 3, 0.7); ring(S * 0.405, 1.5, 0.45); ring(S * 0.2, 1.2, 0.25);
  g.strokeStyle = brass(0.18); g.lineWidth = 1.2;
  g.beginPath(); g.moveTo(m, m - S * 0.4); g.lineTo(m, m + S * 0.4); g.moveTo(m - S * 0.4, m); g.lineTo(m + S * 0.4, m); g.stroke();
  for (let d = 0; d < 360; d += 5) {
    const a = d * Math.PI / 180, len = d % 90 === 0 ? 36 : d % 30 === 0 ? 24 : 11;
    const r1 = S * 0.46, r0 = r1 - len;
    g.strokeStyle = brass(d % 30 === 0 ? 0.8 : 0.5); g.lineWidth = d % 30 === 0 ? 3 : 1.6;
    g.beginPath(); g.moveTo(m + Math.sin(a) * r0, m - Math.cos(a) * r0); g.lineTo(m + Math.sin(a) * r1, m - Math.cos(a) * r1); g.stroke();
  }
  g.textAlign = 'center'; g.textBaseline = 'middle';
  if (magnetic) {
    const lab = [['N', 0, brass(0.95)], ['E', 90, 'rgba(236,230,214,0.75)'], ['S', 180, 'rgba(236,230,214,0.75)'], ['W', 270, 'rgba(236,230,214,0.75)']];
    g.font = `700 54px ${FONT}`;
    for (const [t, d, col] of lab) { const a = d * Math.PI / 180, r = S * 0.35; g.fillStyle = col; g.fillText(t, m + Math.sin(a) * r, m - Math.cos(a) * r); }
  } else {
    g.fillStyle = brass(0.9);
    g.beginPath(); g.moveTo(m, m - S * 0.385); g.lineTo(m - 20, m - S * 0.335); g.lineTo(m + 20, m - S * 0.335); g.closePath(); g.fill();
  }
  const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = 8;
  return tex;
}
function makeShadow(THREE) {
  const c = document.createElement('canvas'); c.width = c.height = 128;
  const g = c.getContext('2d'), grad = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  grad.addColorStop(0, 'rgba(4,12,15,0.55)'); grad.addColorStop(1, 'rgba(4,12,15,0)');
  g.fillStyle = grad; g.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  return new THREE.Mesh(new THREE.PlaneGeometry(0.2, 0.2), new THREE.MeshBasicMaterial({map: tex, transparent: true, depthWrite: false, toneMapped: false}));
}
function makeTrail(THREE, n) {
  const pos = new Float32Array(n * 3), col = new Float32Array(n * 3);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
  geo.setDrawRange(0, 0);
  const line = new THREE.Line(geo, new THREE.LineBasicMaterial({vertexColors: true, toneMapped: false}));
  line.frustumCulled = false;
  const bg = new THREE.Color(0x183440), br = new THREE.Color(C.brass), tmp = new THREE.Color();
  for (let i = 0; i < n; i++) { tmp.copy(bg).lerp(br, i / (n - 1)); col.set([tmp.r, tmp.g, tmp.b], i * 3); }
  let count = 0;
  return {
    line,
    push(p) {
      if (count < n) count++;
      pos.copyWithin(0, 3, n * 3);
      pos[n * 3 - 3] = p.x; pos[n * 3 - 2] = p.y; pos[n * 3 - 1] = p.z;
      geo.setDrawRange(n - count, count);
      geo.attributes.position.needsUpdate = true;
    },
    clear() { count = 0; geo.setDrawRange(0, 0); },
  };
}
function makeEnvironment(THREE, renderer) {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const env = new THREE.Scene();
  env.add(new THREE.Mesh(new THREE.BoxGeometry(10, 10, 10), new THREE.MeshBasicMaterial({color: 0x1d3e4a, side: THREE.BackSide})));
  const panel = (w, h, color, k, x, y, z) => {
    const p = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({color: new THREE.Color(color).multiplyScalar(k), side: THREE.DoubleSide}));
    p.position.set(x, y, z); p.lookAt(0, 0, 0); env.add(p);
  };
  panel(4, 2.2, 0xfff0d8, 3.2, -2.2, 3.0, 2.4);
  panel(3, 3, 0x9fd4e6, 1.4, 3.2, 1.0, -2.2);
  panel(7, 0.7, 0xffffff, 1.3, 0, 4.6, 0);
  const tex = pmrem.fromScene(env, 0.04).texture;
  pmrem.dispose();
  return tex;
}
class Orbit {
  constructor(dom, camera, THREE) {
    this.dom = dom; this.cam = camera; this.T = THREE;
    this.target = new THREE.Vector3(0, -0.02, 0);
    this.home = {az: 0, el: 0.4, dist: 0.62};
    this.reset();
    dom.addEventListener('pointerdown', e => {
      if (e.button !== 0 && e.button !== 2) return;
      dom.setPointerCapture(e.pointerId);
      this.drag = {x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey};
    });
    dom.addEventListener('pointermove', e => {
      if (!this.drag) return;
      const dx = e.clientX - this.drag.x, dy = e.clientY - this.drag.y;
      this.drag.x = e.clientX; this.drag.y = e.clientY;
      if (this.drag.pan) this.pan(dx, dy);
      else { this.az -= dx * 0.0065; this.el = clamp(this.el + dy * 0.0065, -1.45, 1.45); }
    });
    const end = () => { this.drag = null; };
    dom.addEventListener('pointerup', end); dom.addEventListener('pointercancel', end);
    dom.addEventListener('contextmenu', e => e.preventDefault());
    dom.addEventListener('wheel', e => {
      e.preventDefault();
      this.dist = clamp(this.dist * Math.exp(e.deltaY * (e.ctrlKey ? 0.01 : 0.0015)), 0.18, 5);
    }, {passive: false});
    dom.addEventListener('dblclick', () => this.reset());
    dom.addEventListener('keydown', e => {
      const k = e.key;
      if (k === 'ArrowLeft') this.az += 0.08; else if (k === 'ArrowRight') this.az -= 0.08;
      else if (k === 'ArrowUp') this.el = clamp(this.el + 0.06, -1.45, 1.45);
      else if (k === 'ArrowDown') this.el = clamp(this.el - 0.06, -1.45, 1.45);
      else if (k === '+' || k === '=') this.dist = clamp(this.dist * 0.9, 0.18, 5);
      else if (k === '-') this.dist = clamp(this.dist / 0.9, 0.18, 5);
      else if (k === '0') this.reset();
      else return;
      e.preventDefault();
    });
  }
  reset() { Object.assign(this, this.home); this.target.set(0, -0.02, 0); }
  pan(dx, dy) {
    const s = this.dist * 0.0011, T = this.T;
    const right = new T.Vector3().setFromMatrixColumn(this.cam.matrix, 0);
    const up = new T.Vector3().setFromMatrixColumn(this.cam.matrix, 1);
    this.target.addScaledVector(right, -dx * s).addScaledVector(up, dy * s);
  }
  update() {
    const ce = Math.cos(this.el), t = this.target;
    this.cam.position.set(t.x + this.dist * Math.sin(this.az) * ce, t.y + this.dist * Math.sin(this.el), t.z + this.dist * Math.cos(this.az) * ce);
    this.cam.lookAt(t);
  }
}

export async function initScene() {
  let THREE;
  try { THREE = await loadThree(); } catch (e) { $('#scene-fallback').hidden = false; $('#scene').hidden = true; return null; }
  try { await Promise.race([document.fonts.ready, new Promise(r => setTimeout(r, 1500))]); } catch (e) { /* fonts optional */ }
  const canvas = $('#scene'), vp = $('#viewport');
  const renderer = new THREE.WebGLRenderer({canvas, antialias: true, alpha: true, powerPreference: 'high-performance'});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.0;
  const scene3 = new THREE.Scene();
  scene3.environment = makeEnvironment(THREE, renderer);
  const camera = new THREE.PerspectiveCamera(36, 1, 0.01, 60);
  scene3.add(new THREE.HemisphereLight(0xf2ead8, 0x16303a, 0.9));
  const key = new THREE.DirectionalLight(0xfff0d8, 2.4); key.position.set(-0.8, 1.6, 1.2); scene3.add(key);
  const rim = new THREE.DirectionalLight(0x8fd3e8, 1.1); rim.position.set(1.0, 0.6, -1.4); scene3.add(rim);
  const world = new THREE.Group();          // children use the engine's ENU coordinates: x east, y north, z up
  world.rotation.x = -Math.PI / 2;
  scene3.add(world);
  const texMag = makeCompassTexture(THREE, true), texFwd = makeCompassTexture(THREE, false);
  const compass = new THREE.Mesh(new THREE.CircleGeometry(0.55, 96), new THREE.MeshBasicMaterial({map: texMag, transparent: true, depthWrite: false, toneMapped: false}));
  compass.position.z = FLOOR_Z; world.add(compass);
  const shadow = makeShadow(THREE); shadow.position.z = FLOOR_Z + 0.0005; world.add(shadow);
  const trail = makeTrail(THREE, 200); world.add(trail.line);
  const phone = makePhone(THREE); world.add(phone);
  const axes = makeAxes(THREE); phone.add(axes);
  const ghost = makeGhost(THREE); ghost.visible = false; world.add(ghost);
  const orbit = new Orbit(canvas, camera, THREE);
  const resize = () => {
    const r = vp.getBoundingClientRect();
    renderer.setSize(Math.max(1, r.width), Math.max(1, r.height), false);
    camera.aspect = r.width / Math.max(1, r.height);
    camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(vp);
  resize();
  const tq = new THREE.Quaternion(), dq = new THREE.Quaternion(), tp = new THREE.Vector3(), dp = new THREE.Vector3();
  const gq = new THREE.Quaternion(), gdq = new THREE.Quaternion(), gp = new THREE.Vector3(), gdp = new THREE.Vector3();
  const follow = new THREE.Vector3();
  let snap = true, ghostSeen = false, ghostHasPos = false, yawT = 0, yaw = 0;
  return {
    setTarget(msg) {
      const [w, x, y, z] = msg.q, ref = msg.reference;
      tq.set(x, y, z, w);
      tp.set(...msg.p);
      yawT = msg.viewYaw;
      if (ref) {
        gq.set(ref.q[1], ref.q[2], ref.q[3], ref.q[0]);
        ghostHasPos = !!ref.p;
        if (ref.p) gp.set(...ref.p);
        if (!ghostSeen) { gdq.copy(gq); gdp.copy(ghostHasPos ? gp : tp); }
        ghostSeen = true;
      } else ghostSeen = false;
    },
    setMode(mode) { compass.material.map = mode === '9axis' ? texMag : texFwd; compass.material.needsUpdate = true; },
    reset() { snap = true; trail.clear(); },
    frame(dt) {
      const k = view.smoothing > 0 ? 1 - Math.exp(-dt * 1000 / view.smoothing) : 1;
      if (snap) { dq.copy(tq); dp.copy(tp); yaw = yawT; snap = false; }
      else { dq.slerp(tq, k); dp.lerp(tp, k); }
      phone.quaternion.copy(dq); phone.position.copy(dp);
      axes.visible = view.axes;
      ghost.visible = view.ghost && ghostSeen;
      if (ghost.visible) {
        gdq.slerp(gq, k); gdp.lerp(ghostHasPos ? gp : dp, k);
        ghost.quaternion.copy(gdq); ghost.position.copy(gdp);
      }
      yaw += wrapPi(yawT - yaw) * k;
      compass.rotation.z = yaw;
      compass.visible = view.compass;
      const hgt = Math.max(0, dp.z - FLOOR_Z);
      shadow.position.x = dp.x; shadow.position.y = dp.y;
      shadow.material.opacity = 1 / (1 + hgt * 5);
      shadow.scale.setScalar(1 + hgt * 1.4);
      trail.line.visible = view.trail;
      if (view.trail) trail.push(dp);
      if (view.follow) {
        follow.set(dp.x, dp.z, -dp.y);
        orbit.target.lerp(follow, 1 - Math.exp(-dt / 0.35));
      }
      orbit.update();
      renderer.render(scene3, camera);
    },
    resetView() { orbit.reset(); },
  };
}
