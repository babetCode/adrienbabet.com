/* mermaid.mjs: a Mermaid diagram readers can zoom and pan, as a MyST anywidget.
 *
 * For diagrams too big to read at page width. The directive names the diagram's
 * source, a .mmd file under static/data/ (served at /data/), so it stays readable
 * and editable instead of living in a JSON string:
 *
 *   ```{anywidget} ../../static/widgets/mermaid/mermaid.mjs
 *   :css: ../../static/widgets/mermaid/mermaid.css
 *   { "src": "/data/reals/reals.mmd", "label": "What the diagram shows", "height": "75vh" }
 *   ```
 *
 * Mermaid draws it and panzoom (github.com/anvaka/panzoom) zooms and pans it; both
 * load from jsDelivr on first use, because MyST copies only this one file. A plain
 * mouse wheel still scrolls the page; Ctrl/⌘+wheel or a trackpad pinch zooms, as
 * does the wheel in full screen. Dark mode re-renders in Mermaid's dark theme and
 * keeps the reader's view.
 */

const MERMAID = 'https://cdn.jsdelivr.net/npm/mermaid@12.4.1/dist/mermaid.esm.min.mjs';
const PANZOOM = 'https://cdn.jsdelivr.net/npm/panzoom@9.4.4/+esm';
const FONT = '"Times New Roman", Times, serif'; // the site's retro font, as in styles.css
const STEP = 1.5;      // zoom factor of the + and − buttons
const MAX_ZOOM = 4;    // at most 4× the diagram's natural size
const MARGIN = 0.96;   // Fit leaves a little space around the diagram

let libs; // both libraries, loaded once for every widget on the page
const loadLibs = () => (libs ??= Promise.all([import(MERMAID), import(PANZOOM)])
  .then(([m, p]) => ({ mermaid: m.default, panzoom: p.default })));

let renders = 0; // Mermaid needs a page-unique id for each render
const isDark = () => document.documentElement.classList.contains('dark');

/** Mermaid's SVG markup for `source`, in the theme matching the page. */
async function toSvg(mermaid, source) {
  mermaid.initialize({
    startOnLoad: false,
    theme: isDark() ? 'dark' : 'default',
    fontFamily: FONT,
    themeVariables: { fontFamily: FONT },
    flowchart: { useMaxWidth: false },
    maxEdges: 5000,
    maxTextSize: 500000,
  });
  return (await mermaid.render(`mmd-${++renders}`, source)).svg;
}

function render({ model, el }) {
  const src = model.get('src');
  const root = document.createElement('div');
  root.className = 'mmd';
  root.style.setProperty('--mmd-height', model.get('height') || '75vh');
  root.innerHTML = `
    <div class="bar" role="toolbar" aria-label="Diagram view">
      <button type="button" data-act="in" aria-label="Zoom in" title="Zoom in">+</button>
      <button type="button" data-act="out" aria-label="Zoom out" title="Zoom out">−</button>
      <button type="button" data-act="fit" title="Show the whole diagram">Fit</button>
      <button type="button" data-act="full">Full screen</button>
      <span class="hint">Drag to pan. Pinch, or hold Ctrl/⌘ and scroll, to zoom.</span>
    </div>
    <div class="view"><p class="status">Loading diagram…</p></div>`;
  el.appendChild(root);
  const view = root.querySelector('.view');
  const fullButton = root.querySelector('[data-act="full"]');
  const label = model.get('label') || 'Diagram';

  let lib, source, pz, g;
  let auto = true;   // still showing the fitted view, so refit when the viewport resizes
  let quiet = false; // true while the widget moves the view itself, not the reader
  let dark = isDark();
  let disposed = false;

  const isFull = () => root.getRootNode().fullscreenElement === root;
  const size = () => [view.clientWidth, view.clientHeight];
  const byWidget = (f) => { quiet = true; try { f(); } finally { quiet = false; } };

  /** Fit the whole diagram in the viewport, centred. */
  function fit() {
    const [w, h] = size();
    if (!pz || !w || !h) return;
    const b = g.getBBox();
    const s = Math.min(w / b.width, h / b.height) * MARGIN;
    pz.setMinZoom(Math.min(s / 2, 1));
    byWidget(() => {
      pz.zoomAbs(0, 0, s);
      pz.moveTo((w - b.width * s) / 2 - b.x * s, (h - b.height * s) / 2 - b.y * s);
    });
    auto = true;
  }

  /** Put Mermaid's SVG in the viewport and attach panzoom; `keep` restores a previous view. */
  function show(markup, keep) {
    if (pz) pz.dispose();
    view.innerHTML = markup;
    const svg = view.querySelector('svg');
    svg.removeAttribute('style'); // Mermaid sets a max-width; the viewport sizes it instead
    svg.setAttribute('width', '100%');
    svg.setAttribute('height', '100%');
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', label);
    // panzoom moves a <g> inside the <svg>, so gather everything but the styles into one.
    g = document.createElementNS('http://www.w3.org/2000/svg', 'g');
    for (const child of [...svg.childNodes]) if (child.nodeName !== 'style') g.appendChild(child);
    svg.appendChild(g);
    pz = lib.panzoom(g, {
      smoothScroll: false,  // retro look: no easing, as in styles.css
      maxZoom: MAX_ZOOM,
      zoomDoubleClickSpeed: STEP,
      // true means "ignore": leave plain wheels to scroll the page.
      beforeWheel: (e) => {
        const ignore = !(e.ctrlKey || e.metaKey || isFull());
        if (!ignore) auto = false;
        return ignore;
      },
    });
    const byReader = () => { if (!quiet) auto = false; };
    pz.on('panstart', byReader);
    pz.on('zoom', byReader);
    if (keep) {
      byWidget(() => { pz.zoomAbs(0, 0, keep.scale); pz.moveTo(keep.x, keep.y); });
    } else fit();
  }

  async function draw(keep) {
    const markup = await toSvg(lib.mermaid, source);
    if (!disposed) show(markup, keep);
  }

  (async () => {
    try {
      const [loaded, response] = await Promise.all([loadLibs(), fetch(src)]);
      if (!response.ok) throw new Error(`${src}: ${response.status} ${response.statusText}`);
      lib = loaded;
      source = await response.text();
      if (!disposed) await draw();
    } catch (error) {
      if (disposed) return;
      view.innerHTML = '<p class="status err"></p>';
      view.firstChild.textContent = `Couldn't draw the diagram: ${error.message}`;
      console.error('mermaid widget:', error);
    }
  })();

  root.querySelector('.bar').addEventListener('click', (e) => {
    const act = e.target.closest('button')?.dataset.act;
    if (!act) return;
    const [w, h] = size();
    if (act === 'in' && pz) { auto = false; byWidget(() => pz.zoomTo(w / 2, h / 2, STEP)); }
    if (act === 'out' && pz) { auto = false; byWidget(() => pz.zoomTo(w / 2, h / 2, 1 / STEP)); }
    if (act === 'fit') fit();
    if (act === 'full') isFull() ? document.exitFullscreen() : root.requestFullscreen?.();
  });

  // Entering or leaving full screen: relabel the button and fit the new viewport.
  const onFullscreen = () => {
    fullButton.textContent = isFull() ? 'Exit full screen' : 'Full screen';
    fit();
  };
  document.addEventListener('fullscreenchange', onFullscreen);

  // A viewport that changes size (page width, rotation) keeps the fitted view fitted.
  const resizes = new ResizeObserver(() => { if (auto) fit(); });
  resizes.observe(view);

  // The theme's dark-mode switch toggles html.dark: redraw in the matching theme.
  const themes = new MutationObserver(() => {
    if (isDark() === dark || !source) return;
    dark = isDark();
    const keep = pz && pz.getTransform();
    draw(auto ? undefined : { ...keep }).catch((error) => console.error('mermaid widget:', error));
  });
  themes.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });

  return () => {
    disposed = true;
    if (pz) pz.dispose();
    resizes.disconnect();
    themes.disconnect();
    document.removeEventListener('fullscreenchange', onFullscreen);
  };
}

export default { render };
