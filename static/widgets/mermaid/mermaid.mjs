/* mermaid.mjs: a Mermaid diagram readers can zoom and pan, as a MyST anywidget.
 *
 * For diagrams too big to read at page width. The directive names the diagram's
 * source, a .mmd file under static/data/ (served at /data/), so it stays readable
 * and editable instead of living in a JSON string:
 *
 *   ```{anywidget} ../../static/widgets/mermaid/mermaid.mjs
 *   :css: ../../static/widgets/mermaid/mermaid.css
 *   { "src": "/data/math/reals-zfc.mmd", "label": "What the diagram shows", "height": "75vh" }
 *   ```
 *
 * Mermaid draws it and panzoom (github.com/anvaka/panzoom) zooms and pans it; both
 * load from jsDelivr on first use, because MyST copies only this one file. A plain
 * mouse wheel still scrolls the page; Ctrl/⌘+wheel or a trackpad pinch zooms, as
 * does the wheel in full screen. Dark mode recolours it in Mermaid's dark theme and
 * keeps the reader's view.
 *
 * Laying out a big diagram takes Mermaid many seconds on the main thread, freezing the
 * page. So `make diagrams` (scripts/render_diagrams.mjs) renders each .mmd ahead of time
 * with renderSvg() below, into a .svg next to it stamped with stamp(). The widget shows
 * that SVG if its stamp matches the .mmd it fetched, and only then skips loading
 * Mermaid; otherwise it warns and renders the diagram live.
 */

export const MERMAID = 'https://cdn.jsdelivr.net/npm/mermaid@12.4.1/dist/mermaid.esm.min.mjs';
const PANZOOM = 'https://cdn.jsdelivr.net/npm/panzoom@9.4.4/+esm';
const FONT = '"Times New Roman", Times, serif'; // the site's retro font, as in styles.css
const STEP = 1.5;      // zoom factor of the + and − buttons
const MAX_ZOOM = 4;    // at most 4× the diagram's natural size
const MARGIN = 0.96;   // Fit leaves a little space around the diagram
const TITLE_WIDTH = 20; // a subgraph's title is 1/20 of its width high, so it reads when the subgraph fills the view
const TITLE_MIN = 32;   // but at least twice the node labels' 16px
const TITLE_SCREEN = 16; // and never under 16px on screen, so titles read from the whole-diagram view

// Bump when renderSvg()'s settings change, so every prerendered .svg reads as stale.
export const RENDER_VERSION = '1';
export const MERMAID_VERSION = MERMAID.match(/mermaid@([^/]+)/)[1];
// The id prerendered SVGs are stored with; the widget renames it to a page-unique one.
export const PRERENDER_ID = 'mmd-prerendered-svg';

// Each library loads once for every widget on the page, and only when it's needed.
let mermaidLib, panzoomLib;
const loadMermaid = () => (mermaidLib ??= import(MERMAID).then((m) => m.default));
const loadPanzoom = () => (panzoomLib ??= import(PANZOOM).then((m) => m.default));

let renders = 0; // Mermaid needs a page-unique id for each render
const isDark = () => document.documentElement.classList.contains('dark');

/**
 * What a prerendered SVG of `source` must be stamped with to be shown: the SHA-256 of the
 * source, the Mermaid version and RENDER_VERSION. Runs in the browser and in Node.
 */
export async function stamp(source) {
  const hash = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(source));
  const hex = [...new Uint8Array(hash)].map((b) => b.toString(16).padStart(2, '0')).join('');
  return `sha256=${hex};mermaid=${MERMAID_VERSION};render=${RENDER_VERSION}`;
}

/** The stamp on a prerendered SVG's root element, or null. */
export const stampOf = (markup) => (markup.match(/^\s*<svg\b[^>]*?\sdata-stamp="([^"]*)"/) || [])[1] ?? null;

/**
 * Give each subgraph a title that scales with it: TITLE_WIDTH times smaller than the
 * subgraph's width (at least TITLE_MIN, and never wider than the box), in a band added
 * above the box. Mermaid's own title is node-label sized, which is unreadable once a big
 * subgraph fits the view, and Mermaid lays out no room for a bigger one, so it's replaced.
 * The band stops short of any node or box above it, shrinking the title if it must.
 *
 * The titles go in `layer`, drawn over everything else in `g` (panzoom's group), so that
 * placeTitles() can grow them past their bands when the reader zooms out. Returns each
 * title with its natural size and where it sits, in g's units: `cx` is the subgraph's
 * centre and `top` the top of its band.
 */
function enlargeTitles(svg, g, layer) {
  const titles = [];
  const scale = svg.getScreenCTM().a; // screen px per diagram unit, to measure in diagram units
  const clusters = [...svg.querySelectorAll('g.cluster')];
  // Each node by its shape, not the whole node: once the diagram is fitted, its text is set
  // far below 1px, and the browser measures such text up to a pixel off, past its shape.
  const shapes = [...svg.querySelectorAll('g.node')].map((n) => n.querySelector('.label-container') || n);
  const obstacles = [...shapes, ...clusters.map((c) => c.querySelector(':scope > rect'))]
    .filter(Boolean).map((el) => el.getBoundingClientRect());
  // Free height above a box on screen: up to the nearest obstacle overlapping it sideways.
  // An obstacle must start above the box: once fitted, 1px is many diagram units, and a
  // short node at the top of the box itself can end within that pixel of its top.
  const room = (r) => {
    const above = obstacles.filter((o) => o.top < r.top && o.bottom <= r.top + 1 && o.left < r.right && r.left < o.right
      && !(o.left <= r.left && o.right >= r.right && o.top <= r.top)); // not a box around this one
    return above.length ? (r.top - Math.max(...above.map((o) => o.bottom))) / scale : Infinity;
  };
  for (const cluster of clusters) {
    const rect = cluster.querySelector(':scope > rect');
    const label = cluster.querySelector(':scope > .cluster-label');
    const old = label && label.querySelector('text');
    if (!rect || !old || !label.textContent.trim()) continue;
    const x = +rect.getAttribute('x'), y = +rect.getAttribute('y');
    const w = +rect.getAttribute('width'), h = +rect.getAttribute('height');
    const free = room(rect.getBoundingClientRect());
    const title = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    title.classList.add('mmd-title');
    title.textContent = label.textContent.trim();
    title.setAttribute('text-anchor', 'middle');
    title.dataset.cluster = cluster.id;
    title.style.fill = getComputedStyle(old).fill;
    layer.appendChild(title);
    let size = Math.min(Math.max(TITLE_MIN, w / TITLE_WIDTH), (free * 0.9) / 1.5);
    title.style.fontSize = `${size}px`;
    const fits = (w * 0.9) / title.getComputedTextLength();
    if (fits < 1) title.style.fontSize = `${(size *= fits)}px`;
    const band = size * 1.5;
    rect.setAttribute('y', y - band);
    rect.setAttribute('height', h + band);
    label.style.display = 'none';
    // The band's top centre, from the rect's units into g's.
    const at = new DOMPoint(x + w / 2, y - band).matrixTransform(g.getCTM().inverse().multiply(rect.getCTM()));
    title.dataset.base = size;
    titles.push({ el: title, label: old, base: size, cx: at.x, top: at.y });
  }
  return titles;
}

/**
 * Size and place the titles for the current zoom, `scale` screen px per diagram unit:
 * their natural size, or TITLE_SCREEN px on screen if that's bigger. A grown title hangs
 * down from the top of its band into its subgraph, and is kept inside `bounds`, the
 * diagram's extent, so it never changes what Fit shows.
 */
function placeTitles(titles, scale, bounds) {
  const placed = []; // boxes of the titles placed so far, top to bottom
  for (const t of [...titles].sort((a, b) => a.top - b.top)) {
    const size = Math.max(t.base, TITLE_SCREEN / scale);
    t.el.style.fontSize = `${size}px`;
    t.el.style.strokeWidth = `${size * 0.2}px`;
    const half = t.el.getComputedTextLength() / 2;
    const cx = 2 * half >= bounds.width ? bounds.x + bounds.width / 2
      : Math.min(Math.max(t.cx, bounds.x + half), bounds.x + bounds.width - half);
    // Grown titles of neighbouring subgraphs can collide: drop this one below any it hits.
    let y = t.top + size * 1.1;
    const box = () => ({ left: cx - half, right: cx + half, top: y - size, bottom: y + size * 0.3 });
    for (let moved = true; moved;) {
      moved = false;
      for (const o of placed) {
        const b = box();
        if (b.left < o.right && o.left < b.right && b.top < o.bottom && o.top < b.bottom) {
          y = o.bottom + size * 1.1;
          moved = true;
        }
      }
    }
    // With no room left below, raise it above any it hits instead.
    const lowest = bounds.y + bounds.height - size * 0.3;
    if (y > lowest) {
      y = Math.min(t.top + size * 1.1, lowest);
      for (let moved = true; moved;) {
        moved = false;
        for (const o of placed) {
          const b = box();
          if (b.left < o.right && o.left < b.right && b.top < o.bottom && o.top < b.bottom) {
            y = o.top - size * 0.31;
            moved = true;
          }
        }
      }
      y = Math.max(y, bounds.y + size);
    }
    t.el.setAttribute('x', cx);
    t.el.setAttribute('y', y);
    placed.push(box());
  }
}

/**
 * A flowchart of one subgraph and node, with `source`'s classDef lines; null if `source`
 * isn't a flowchart. Mermaid gives it the same <style> and <defs> as the whole diagram in
 * the same theme, since a theme changes only those, not the layout. Rendering it takes a
 * moment where a big diagram's layout takes many seconds, so a theme switch restyles the
 * diagram instead of laying it out again.
 */
function swatch(source) {
  const lines = source.split('\n').filter((line) => line.trim() && !line.trim().startsWith('%%'));
  if (!/^\s*(flowchart|graph)\b/.test(lines[0] || '')) return null;
  return ['flowchart TB', '  subgraph S["S"]', '    N["N"]', '  end', ...lines.filter((line) => /^\s*classDef\s/.test(line))].join('\n');
}

/** The <svg> element of Mermaid's markup, parsed. */
function parseSvg(markup) {
  const template = document.createElement('template');
  template.innerHTML = markup;
  return template.content.querySelector('svg');
}

/**
 * Mermaid's SVG markup for `source` in `theme` ('default' or 'dark'), as the SVG element
 * `id`. The one place the widget's Mermaid settings live: scripts/render_diagrams.mjs
 * prerenders with it too. Changing a setting here means bumping RENDER_VERSION.
 */
export async function renderSvg(mermaid, source, theme, id = `mmd-${++renders}`) {
  mermaid.initialize({
    startOnLoad: false,
    theme,
    fontFamily: FONT,
    themeVariables: { fontFamily: FONT },
    // Labels are SVG text, never wrapped, so each node is as wide as its longest line.
    // HTML labels wrap at a fixed width and clip any line that renders wider than
    // Mermaid measured it (a different font, say), hiding the end of the line.
    htmlLabels: false,
    markdownAutoWrap: false,
    flowchart: { useMaxWidth: false, htmlLabels: false, wrappingWidth: 100000 },
    maxEdges: 5000,
    maxTextSize: 500000,
    // Some shapes are drawn with random control points; a fixed seed draws them the same
    // way every time, so re-rendering an unchanged diagram gives the same SVG.
    handDrawnSeed: 1,
  });
  return (await mermaid.render(id, source)).svg;
}

/** Mermaid's SVG markup for `source`, in the theme matching the page. */
const toSvg = async (source) => renderSvg(await loadMermaid(), source, isDark() ? 'dark' : 'default');

function render({ model, el }) {
  const src = model.get('src');
  const root = document.createElement('div');
  root.className = 'mmd';
  root.dataset.src = src; // which diagram this is, for tests/check.mjs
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

  let panzoom, source, pz, g;
  let titles = [], bounds; // subgraph titles, and the diagram's extent with them at natural size
  let auto = true;   // still showing the fitted view, so refit when the viewport resizes
  let quiet = false; // true while the widget moves the view itself, not the reader
  let dark = isDark();
  let recoloured = false; // whether restyle has recoloured the shown SVG yet
  let disposed = false;

  const isFull = () => root.getRootNode().fullscreenElement === root;
  const size = () => [view.clientWidth, view.clientHeight];
  const byWidget = (f) => { quiet = true; try { f(); } finally { quiet = false; } };

  /** Fit the whole diagram in the viewport, centred. */
  function fit() {
    const [w, h] = size();
    if (!pz || !w || !h) return;
    const b = bounds;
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
    const layer = document.createElementNS('http://www.w3.org/2000/svg', 'g');
    g.appendChild(layer);
    titles = enlargeTitles(svg, g, layer);
    layer.style.display = 'none'; // the diagram's extent without titles, to place them in
    const diagram = g.getBBox();
    layer.style.display = '';
    placeTitles(titles, Infinity, diagram); // natural size
    bounds = g.getBBox();
    pz = panzoom(g, {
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
    pz.on('transform', () => placeTitles(titles, g.getScreenCTM().a, bounds));
    if (keep) {
      byWidget(() => { pz.zoomAbs(0, 0, keep.scale); pz.moveTo(keep.x, keep.y); });
    } else fit();
  }

  async function draw(keep) {
    const markup = await toSvg(source);
    if (!disposed) show(markup, keep);
  }

  /**
   * The prerendered SVG markup of `text`, renamed to a page-unique id, if `svgResponse`
   * (fetched from `svgSrc`) holds one stamped for `text`; otherwise null, with a warning.
   * Mermaid keys its CSS rules and marker ids by the SVG's id, so two widgets on a page
   * must not share one.
   */
  async function prerendered(text, svgSrc, svgResponse) {
    const markup = svgResponse?.ok ? await svgResponse.text() : null;
    if (markup && stampOf(markup) === await stamp(text)) return markup.split(PRERENDER_ID).join(`mmd-${++renders}`);
    console.warn(`mermaid widget: ${markup ? `${svgSrc} is out of date` : `no prerendered ${svgSrc || 'SVG'}`},`
      + ` so ${src} is laid out in the browser, which freezes the page for a big diagram. Run \`make diagrams\`.`);
    return null;
  }

  /**
   * Recolour the drawn diagram for the page's theme: take the <style> and the filter and
   * gradient <defs> from a swatch() rendered in that theme, renamed to this SVG's id, and
   * recolour the titles to match. The layout and the reader's view stay as they are.
   * Diagrams other than flowcharts are drawn again instead.
   */
  async function restyle() {
    const mini = swatch(source);
    if (!mini || !g) return draw(auto || !pz ? undefined : { ...pz.getTransform() });
    const theme = isDark();
    const fresh = parseSvg(await toSvg(mini));
    const svg = view.querySelector('svg');
    // The theme changed meanwhile, as when the page sets it while loading: the newer
    // restyle applies it, and this older one, which may finish last, must not undo it.
    if (disposed || !svg || !fresh || theme !== isDark()) return;
    const rename = (text) => text.split(fresh.id).join(svg.id);
    svg.querySelector('style').textContent = rename(fresh.querySelector('style').textContent);
    const themed = (defs) => defs.querySelector('filter, linearGradient, radialGradient');
    for (const defs of [...svg.querySelectorAll('defs')].filter(themed)) defs.remove();
    for (const defs of [...fresh.querySelectorAll('defs')].filter(themed)) {
      g.prepend(parseSvg(`<svg xmlns="http://www.w3.org/2000/svg">${rename(defs.outerHTML)}</svg>`).firstElementChild);
    }
    for (const t of titles) t.el.style.fill = getComputedStyle(t.label).fill;
    recoloured = true;
  }

  (async () => {
    try {
      const svgSrc = /\.mmd$/.test(src) ? src.replace(/\.mmd$/, '.svg') : null;
      const [response, svgResponse, loaded] = await Promise.all([
        fetch(src), svgSrc && fetch(svgSrc).catch(() => null), loadPanzoom()]);
      if (!response.ok) throw new Error(`${src}: ${response.status} ${response.statusText}`);
      panzoom = loaded;
      const text = await response.text();
      const markup = await prerendered(text, svgSrc, svgResponse);
      if (disposed) return;
      source = text; // from here on, a theme switch recolours the diagram
      dark = isDark();
      if (!markup) return await draw();
      // The prerendered SVG is in the light theme: on a dark page, hide it until it's recoloured.
      const svgStyle = () => view.querySelector('svg').style;
      show(markup);
      root.dataset.prerendered = 'true'; // for tests/check.mjs
      if (dark) {
        svgStyle().visibility = 'hidden';
        await restyle();
        if (!disposed) svgStyle().visibility = '';
      }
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

  // The theme's dark-mode switch toggles html.dark: recolour in the matching theme.
  // While the prerendered SVG is still in its light theme, as when the page turns dark only
  // after the diagram shows, hide it until it's recoloured, as on a page that opens dark.
  const themes = new MutationObserver(() => {
    if (isDark() === dark || !source) return;
    dark = isDark();
    const svg = view.querySelector('svg');
    const hide = dark && !recoloured && root.dataset.prerendered === 'true' && svg;
    if (hide) svg.style.visibility = 'hidden';
    restyle()
      .catch((error) => console.error('mermaid widget:', error))
      .finally(() => { if (hide && (recoloured || !isDark())) svg.style.visibility = ''; });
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
