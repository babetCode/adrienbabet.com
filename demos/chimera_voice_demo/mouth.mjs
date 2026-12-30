/* mouth.mjs: draws the head cut down the middle, with the mouth in any position.
 *
 * The engine works out the outlines of the tongue, lips, jaw and so on from the mouth's position,
 * in centimeters from the vocal folds: x forward, y up. The rest of the head is drawn here, after
 * the profile in Chimera's own interface (src/ui/render/profile.ts). Colors are in style.css.
 */
import { ARTICULATORS } from './engine.mjs';

const SCALE = 40; // drawing units per centimeter
const VIEW = { left: -4, right: 12.6, top: 14.9, bottom: -2.4 };

/* What the engine doesn't give, in centimeters. The neck goes on far below the view, in case
 * there's room for more. */
const FAR = -40;
const FACE = [[7.05, 10.6], [7.75, 10.78], [8.75, 11.05], [9.25, 11.65], [8.95, 12.6], [8.35, 13.9], [7.7, 15], [7.95, 16.1], [7.9, 18.1], [6.9, 20.5]];
const BACK = [[3, 22.9], [-2.2, 22.7], [-6.9, 19.6], [-8.7, 15.4], [-8.3, 11.9], [-7.4, 8.9], [-6.8, 4.8], [-6.6, 0], [-6.6, -4.6]];
const NECK = [[2.3, -4.6], [2.4, -1.5], [2.7, 0.4]];
const CHIN = [[5.3, 3], [7.25, 3.35], [7.95, 4.6]];
/* The nose: from the nostril up and back, then down to the throat; and its floor, to the velum */
const NOSE = [[8.45, 10.9], [8.6, 11.35], [8.2, 12], [7.3, 12.6], [6, 13], [4.3, 13.2], [2.2, 13.1], [0.4, 12.6], [-0.9, 11.8], [-1.4, 10.6], [-1.42, 9], [-1.38, 7.4]];
const NOSE_FLOOR = [[7.6, 10.74], [7.2, 10.97], [6.4, 10.95], [5.4, 11.1], [4.2, 11.2], [2.8, 11.05], [1.6, 10.6], [0.8, 10.2]];
const NOSTRIL = [8.1, 10.5];
/* The windpipe, below the vocal folds and up to the throat */
const WINDPIPE_BACK = [[-0.75, FAR], [-0.75, 0.7], [-1.05, 1.7], [-1.16, 2.6]];
const WINDPIPE_FRONT = [[0.72, FAR], [0.72, 0.7], [0.55, 1.5]];
const UPPER_TOOTH = [[6.2, 8], [5.95, 8.6], [5.75, 9.05], [5.9, 10.2], [6.25, 10.15], [6.45, 9.3], [6.42, 8.6]];
const FOLDS = [[[-0.75, -0.3], [-0.12, 0.1], [-0.75, 0.42]], [[0.72, -0.3], [0.12, 0.1], [0.72, 0.42]]];

/* The labels for each place of articulation: a name, the point it names, and on which side of
 * the head it goes. A point can depend on the outlines. */
const lips = (f) => midpoint(...closest(f.upperLip.slice(1, 7), f.lowerLip.slice(1, 7)));
const upperTeeth = () => [6.1, 8.5];
const velum = (f) => [f.velum.at(-3).x, f.velum.at(-3).y + 0.3];
const PLACES = {
  bilabial: [['lips', lips, 'front']],
  labiodental: [['upper teeth', upperTeeth], ['lower lip', (f) => midpoint(f.lowerLip[6], f.lowerLip[7]), 'front']],
  dental: [['upper teeth', upperTeeth]],
  alveolar: [['alveolar ridge', () => [5.5, 9.5]]],
  'post-alveolar': [['behind the alveolar ridge', () => [4.95, 9.95]]],
  palatal: [['hard palate', () => [3.5, 10.45]]],
  velar: [['velum', velum]],
  glottal: [], // the vocal folds, which always have a label
  'labial-velar': [['lips', lips, 'front'], ['velum', velum]],
  /* A vowel's place, so to speak */
  vowel: [['highest point of the tongue', (f) => pair(f.tongue.reduce((a, b) => (b.y > a.y ? b : a)))]],
};

const pair = ({ x, y }) => [x, y];
const along = (a, b, part) => [a[0] + (b[0] - a[0]) * part, a[1] + (b[1] - a[1]) * part];
const midpoint = (a, b) => [(a.x + b.x) / 2, (a.y + b.y) / 2];
function closest(some, others) {
  let best = [], least = Infinity;
  for (const a of some) for (const b of others) {
    const distance = Math.hypot(a.x - b.x, a.y - b.y);
    if (distance < least) { least = distance; best = [a, b]; }
  }
  return best;
}

/* The chin and lower teeth move with the jaw, which turns about its joint, as in the engine
 * (crates/chimera/src/anatomy/human.rs). It also makes the front of the mouth a little shorter. */
const JOINT = [-2.5, 10.5];
const front = (x) => (x > 0.5 ? 0.5 + (x - 0.5) * 0.86 : x);
const REACH = Math.hypot(front(6.95) - JOINT[0], 7.75 - JOINT[1]);
function withJaw([x, y], opening) {
  const angle = -Math.max(-0.2, Math.min(3, opening)) / REACH;
  const dx = front(x) - JOINT[0], dy = y - JOINT[1];
  return [JOINT[0] + dx * Math.cos(angle) - dy * Math.sin(angle), JOINT[1] + dx * Math.sin(angle) + dy * Math.cos(angle)];
}

/* ---- SVG paths, y down ---- */
const at = ([x, y]) => `${(x * SCALE).toFixed(1)} ${(-y * SCALE).toFixed(1)}`;
const line = (points) => `M${points.map(at).join('L')}`;
const shape = (points) => `${line(points)}Z`;

/* Points on a smooth curve through the given ones (Catmull–Rom) */
function curve(points, steps = 5) {
  const smooth = [];
  for (let i = 0; i < points.length - 1; i++) {
    const [a, b, c, d] = [points[Math.max(0, i - 1)], points[i], points[i + 1], points[Math.min(points.length - 1, i + 2)]];
    for (let k = 0; k < steps; k++) {
      const t = k / steps;
      smooth.push([0, 1].map((j) => 0.5 * (2 * b[j] + (c[j] - a[j]) * t
        + (2 * a[j] - 5 * b[j] + 4 * c[j] - d[j]) * t ** 2 + (3 * b[j] - a[j] - 3 * c[j] + d[j]) * t ** 3)));
    }
  }
  return [...smooth, points.at(-1)];
}

/* A closed shape with its corners cut twice (Chaikin), for soft tissue */
function rounded(points) {
  for (let pass = 0; pass < 2; pass++) {
    points = points.flatMap((a, i) => {
      const b = points[(i + 1) % points.length];
      return [[0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]], [0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]]];
    });
  }
  return points;
}

/* The outlines of the parts as SVG paths */
function paths(f, opening) {
  const [outer, inner, tongue, upperLip, lowerLip] = [f.outer, f.inner, f.tongue, f.upperLip, f.lowerLip].map((points) => points.map(pair));
  const jaw = (point) => withJaw(point, opening);
  const throat = [...WINDPIPE_BACK, ...outer.filter(([x, y]) => x < -1 && y > 2.7 && y < 7.3)];
  const palate = outer.slice(outer.findIndex(([x, y]) => x > 0.8 && y > 9.5));
  // The engine's tongue ends at the lower teeth. Give it a base, under the floor of the mouth.
  const underTongue = tongue.length - 3;
  const floor = inner.slice(inner.findIndex((point) => String(point) === String(tongue[underTongue])));
  const muscle = [...tongue.slice(1, underTongue + 1), jaw([5.4, 4.8]), [3.2, 3.7], [1.6, 3]];
  // It draws the epiglottis as a triangle that fills the gap to the tongue. Draw a leaf.
  const [base, tip] = f.epiglottis.map(pair);
  const [x, y] = [(base[0] + tip[0]) / 2, (base[1] + tip[1]) / 2];
  const leaf = [base, [x - 0.14, y], tip, [tip[0] + 0.12, tip[1]], [x + 0.16, y], [base[0] + 0.3, base[1] + 0.2]];
  const root = [...WINDPIPE_FRONT, base, [base[0] + 0.3, base[1] + 0.35], tongue[1]];
  const outside = [palate.at(-1), floor.at(-1)].map((edge) => [edge[0] + 0.4, edge[1]]);
  const chin = curve([...NECK, along(NECK.at(-1), jaw(CHIN[0]), 0.35), ...CHIN.map(jaw), lowerLip.at(-1)]);
  return {
    head: shape([[NECK[0][0], FAR], ...chin, ...lowerLip.slice(6).reverse(), ...upperLip.slice(6), ...curve([...FACE, ...BACK]), [BACK.at(-1)[0], FAR]]),
    air: shape([...throat, ...curve(NOSE).reverse(), NOSTRIL, ...curve(NOSE_FLOOR), ...palate, ...outside, ...floor.toReversed(), ...tongue.slice(1, underTongue).reverse(), ...root.toReversed()]),
    walls: [[...throat, ...curve(NOSE).reverse()], curve(NOSE_FLOOR), palate, floor, root].map(line).join(''),
    folds: FOLDS.map(shape).join(''),
    epiglottis: shape(rounded(leaf)),
    velum: shape(rounded(f.velum.map((point) => [Math.max(point.x, -1.4), point.y]))),
    tongue: shape(rounded(muscle)),
    'lower-teeth': shape([...f.lowerTeeth.map(pair), jaw([6.9, 5.4]), jaw([6.3, 5.4])]),
    'upper-teeth': shape(rounded(UPPER_TOOTH)),
    'lower-lip': shape(rounded(lowerLip.slice(2, 10))),
    'upper-lip': shape(rounded(upperLip.slice(2, 10))),
  };
}

const svg = (tag, attributes = {}, ...children) => {
  const element = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  element.append(...children);
  return element;
};

/* From back to front */
const PARTS = ['head', 'air', 'walls', 'folds', 'epiglottis', 'velum', 'tongue', 'lower-teeth', 'upper-teeth', 'lower-lip', 'upper-lip'];
/* What the end of a sound that moves is drawn with, over its start */
const MOVING = ['tongue', 'lower-lip', 'upper-lip'];

/* The vocal folds from above, in a circle of its own */
const INSET = { x: 9.4, y: 0.7, radius: 1.75 };
const foldsFromAbove = {
  apart: [[-0.12, 1.15], [-0.95, -1], [-0.5, -1.15], [0, 1.1]],
  vibrating: [[-0.3, 1.15], [-0.42, -1.1], [-0.08, -1.1], [-0.1, 0], [0, 1.1]],
  closed: [[-0.36, 1.15], [-0.42, -1.1], [0, -1.1], [0, 1.1]],
};

export class Mouth {
  constructor(element, engine) {
    this.engine = engine;
    this.model = engine.call('model', { body: { female: 0, child: 0 }, sampleRate: 48000 }).model;
    element.setAttribute('viewBox', [VIEW.left, -VIEW.top, VIEW.right - VIEW.left, VIEW.top - VIEW.bottom].map((n) => n * SCALE).join(' '));
    element.setAttribute('preserveAspectRatio', 'xMidYMin');
    this.parts = Object.fromEntries(PARTS.map((name) => [name, svg('path', { class: name })]));
    this.end = svg('path', { class: 'end' });
    this.labels = svg('g', { class: 'labels' });
    this.folds = svg('path', { class: 'fold' });
    this.foldsLabel = svg('text', { class: 'folds-label', 'text-anchor': 'middle', x: INSET.x * SCALE, y: -(INSET.y - INSET.radius - 0.65) * SCALE });
    this.inset = svg('g', { class: 'inset' },
      svg('path', { class: 'leader', d: line([[0.5, 0.1], [INSET.x - INSET.radius, INSET.y]]) }),
      svg('circle', { cx: INSET.x * SCALE, cy: -INSET.y * SCALE, r: INSET.radius * SCALE }),
      this.folds, this.foldsLabel);
    element.replaceChildren(...Object.values(this.parts), this.end, this.inset, this.labels);
    // Keep the text readable, however small the drawing is.
    new ResizeObserver(([{ contentRect: { width, height } }]) => {
      const pixelsPerUnit = Math.min(width / (VIEW.right - VIEW.left), height / (VIEW.top - VIEW.bottom)) / SCALE;
      element.style.fontSize = `${15 / pixelsPerUnit}px`;
    }).observe(element);
  }

  /** Show the mouth in a position: a number for each of the engine's articulators. `folds` is
   * "apart", "vibrating" or "closed". Of a sound that moves, `end` is its last position, drawn
   * dashed. `place`, a place of articulation or "vowel", labels where the sound is made. */
  show(position, { folds, end, place } = {}) {
    const frame = this.frame(position), drawn = paths(frame, position[0]);
    for (const name of PARTS) this.parts[name].setAttribute('d', drawn[name]);
    const last = end && paths(this.frame(end), end[0]);
    this.end.setAttribute('d', last ? MOVING.map((name) => last[name]).join('') : '');
    this.showFolds(folds);
    this.labels.replaceChildren(...(place ? PLACES[place] : []).flatMap(([name, point, side]) => label(name, point(frame), side)));
    this.inset.classList.toggle('chosen', place === 'glottal'); // that is where it's made
  }

  frame(position) {
    const artic = Object.fromEntries(ARTICULATORS.map((name, i) => [name, position[i]]));
    // For a nasal the velum opens the way to the nose by only a few millimeters. Show it wider.
    if (artic.velum > 0) artic.velum *= 2;
    return this.engine.call('frame', { model: this.model, artic });
  }

  showFolds(state = 'apart') {
    if (this.state === state) return;
    this.state = state;
    const right = foldsFromAbove[state], left = right.map(([x, y]) => [-x, y]);
    this.folds.setAttribute('d', [right, left].map((points) => shape(points.map(([x, y]) => [INSET.x + x, INSET.y + y]))).join('')
      + (state === 'vibrating' ? [-1, 1].flatMap((side) => [0.7, 0.95].map((x) => line(curve([[side * x * 0.9, 0.5], [side * x, 0], [side * x * 0.9, -0.5]].map(([dx, dy]) => [INSET.x + dx, INSET.y + dy]))))).join('') : ''));
    this.foldsLabel.textContent = `Vocal folds ${state}`;
  }
}

/* A label with a line to the point it names: in front of the head, or else at its top */
function label(name, [x, y], side = 'top') {
  const end = side === 'front' ? [9.5, y] : [x, 13.75];
  const text = side === 'front'
    ? { x: (end[0] + 0.15) * SCALE, y: -end[1] * SCALE, 'dominant-baseline': 'middle' }
    : { x: x * SCALE, y: -(end[1] + 0.2) * SCALE, 'text-anchor': 'middle' };
  return [
    svg('path', { class: 'leader', d: line([[x, y], end]) }),
    svg('circle', { class: 'point', cx: x * SCALE, cy: -y * SCALE, r: 5 }),
    svg('text', text, name),
  ];
}
