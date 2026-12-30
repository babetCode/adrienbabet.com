/*
 * widget.mjs: puts the phonetics lesson in its page, sites/demos/chimera-voice-demo.md, as an
 * anywidget (https://anywidget.dev). MyST publishes this one file and style.css with the page.
 * The rest is served from this folder at /demos/chimera-voice/ (`DEMOS` in scripts/build.py),
 * and loaded from there.
 */
const APP = '/demos/chimera-voice/app.mjs';

function render({ el }) {
  let left = false, stop = () => {};
  // Without its styles, the lesson would flash up unstyled.
  const css = el.querySelector('link[rel=stylesheet]');
  const styled = !css || css.sheet ? null : new Promise((resolve) => { css.onload = css.onerror = resolve; });
  Promise.all([import(new URL(APP, location.href).href), styled]).then(([{ start }]) => {
    if (!left) stop = start(el);
  }).catch((error) => {
    console.error('phonetics demo:', error);
    el.append('The demo couldn’t be loaded. Check your internet connection, then reload the page.');
  });
  return () => { left = true; stop(); };
}

export default { render };
