/* widget.mjs: the sensor demo as a MyST anywidget (sites/demos/sensor-logger-demo.md).
 *
 * MyST copies only this file and the directive's `:css:` file, so the rest of the demo is
 * published as it is at /demos/sensor-logger/ (DEMOS in scripts/build.py) and imported from
 * there. That address is the page's, not this file's: `make dev` serves this file from
 * another port.
 */
const APP = '/demos/sensor-logger/app.mjs';

function render({ el }) {
  let left = false, stop = () => {};
  // The demo reads its colors from the stylesheet, which the theme has only just added.
  const css = el.querySelector('link[rel=stylesheet]');
  const styled = !css || css.sheet ? null : new Promise((resolve) => { css.onload = css.onerror = resolve; });
  Promise.all([import(new URL(APP, location.href).href), styled]).then(([{ start }]) => {
    if (!left) stop = start(el);
  }).catch((error) => {
    console.error('sensor demo:', error);
    el.append('The demo couldn’t be loaded. Check your internet connection, then reload the page.');
  });
  return () => { left = true; stop(); };
}

export default { render };
