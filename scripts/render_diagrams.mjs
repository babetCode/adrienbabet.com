#!/usr/bin/env node
// Render every Mermaid diagram ahead of time, so the zoomable Mermaid widget
// (static/widgets/mermaid/mermaid.mjs) doesn't freeze the page laying it out.
//
//   make diagrams                                  # every static/data/**/*.mmd
//   node scripts/render_diagrams.mjs static/data/math/reals.mmd   # only some
//
// For each .mmd it writes a .svg of the same name next to it, to be committed. It renders
// in headless Chrome with the widget's own renderSvg(), so with exactly its settings, in
// the light theme (dark mode recolours the SVG in the browser). The root <svg> is stamped
// with the .mmd's SHA-256, the Mermaid version and the widget's RENDER_VERSION; the widget
// shows the SVG only if the stamp matches, and otherwise lays the diagram out itself.
// Numbers are rounded (see shrink()), and rendering an unchanged .mmd again gives the
// same bytes.
//
// Mermaid sizes each box to its label as measured in the rendering browser, so the font
// must have the widths readers see: "Times New Roman" must resolve to itself or to the
// metric-compatible Liberation Serif. Needs internet (Mermaid loads from jsDelivr) and a
// Chromium-based browser: Chrome, Chromium, Brave or Edge, or set CHROME_PATH.

import { execFileSync, spawn } from 'node:child_process';
import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { mkdtemp, rm } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gzipSync } from 'node:zlib';
import { PRERENDER_ID } from '../static/widgets/mermaid/mermaid.mjs';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const WIDGET = join(ROOT, 'static', 'widgets', 'mermaid', 'mermaid.mjs');
const DATA = join(ROOT, 'static', 'data');
const BROWSERS = [
  process.env.CHROME_PATH,
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/Applications/Chromium.app/Contents/MacOS/Chromium',
  '/Applications/Brave Browser.app/Contents/MacOS/Brave Browser',
  '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
  '/usr/bin/google-chrome',
  '/usr/bin/chromium',
  '/usr/bin/chromium-browser',
];
const RENDER_TIMEOUT_MS = 300000; // reals.mmd takes Mermaid about 16 s
// Attributes holding coordinates and lengths, whose numbers are rounded.
const GEOMETRY = ['d', 'transform', 'points', 'viewBox', 'x', 'y', 'x1', 'y1', 'x2', 'y2', 'cx', 'cy', 'r', 'rx', 'ry', 'width', 'height', 'dx', 'dy'];

const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
const fail = (message) => {
  console.error(`render_diagrams: ${message}`);
  process.exit(1);
};

/** Stop unless "Times New Roman" resolves to a font with its widths. */
function checkFont() {
  if (process.platform !== 'linux') return; // macOS and Windows have Times New Roman itself
  let match;
  try {
    match = execFileSync('fc-match', ['--format=%{family}', 'Times New Roman'], { encoding: 'utf8' });
  } catch {
    fail('fc-match not found, so the font Chrome uses for "Times New Roman" is unknown. Install fontconfig.');
  }
  if (!/Times New Roman|Liberation Serif/.test(match)) {
    fail(`"Times New Roman" resolves to ${match}, whose letters have other widths, so the boxes would not fit `
      + 'their labels in readers\' browsers. Install Liberation Serif (fonts-liberation) or Times New Roman.');
  }
}

/** Every .mmd under static/data/, or the ones named on the command line. */
function diagrams() {
  const named = process.argv.slice(2).map((file) => resolve(file));
  if (named.length) return named;
  const found = [];
  const walk = (dir) => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const path = join(dir, entry.name);
      if (entry.isDirectory()) walk(path);
      else if (entry.name.endsWith('.mmd')) found.push(path);
    }
  };
  walk(DATA);
  return found.sort();
}

/** A local server for a blank page and the widget's module, which the page imports. */
async function serve() {
  const server = createServer((req, res) => {
    if (req.url === '/mermaid.mjs') {
      res.writeHead(200, { 'Content-Type': 'text/javascript; charset=utf-8' });
      return res.end(readFileSync(WIDGET));
    }
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end('<!DOCTYPE html><html><head><meta charset="utf-8"><title>render</title></head><body></body></html>');
  });
  await new Promise((done) => server.listen(0, '127.0.0.1', done));
  return server;
}

/** Headless Chrome with a throwaway profile, as tests/check.mjs starts it. */
async function launchBrowser() {
  const executable = BROWSERS.find((path) => path && existsSync(path));
  if (!executable) fail('No Chromium-based browser found; install Chrome or set CHROME_PATH.');
  const profile = await mkdtemp(join(tmpdir(), 'render-diagrams-'));
  const proc = spawn(executable, ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`,
    '--no-first-run', '--no-default-browser-check', '--disable-extensions', '--window-size=1280,900', 'about:blank'],
  { stdio: 'ignore' });
  const portFile = join(profile, 'DevToolsActivePort');
  for (let i = 0; !(existsSync(portFile) && readFileSync(portFile, 'utf8').includes('\n')); i++) {
    if (i > 200) fail(`${executable} did not start.`);
    await sleep(100);
  }
  const port = Number(readFileSync(portFile, 'utf8').split('\n')[0]);
  const close = async () => {
    const exited = proc.exitCode !== null ? Promise.resolve() : new Promise((done) => proc.once('exit', done));
    proc.kill();
    await Promise.race([exited, sleep(5000)]);
    await rm(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
  };
  return { port, close };
}

/** A DevTools connection to the browser's first page. */
async function openPage(port) {
  const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  const ws = new WebSocket(targets.find((t) => t.type === 'page').webSocketDebuggerUrl);
  await new Promise((done, error) => { ws.onopen = done; ws.onerror = error; });
  let nextId = 0;
  const pending = new Map();
  const waiters = [];
  ws.onmessage = (message) => {
    const msg = JSON.parse(message.data);
    if (pending.has(msg.id)) return pending.get(msg.id)(msg);
    if (msg.method === 'Runtime.exceptionThrown') console.error('  page:', msg.params.exceptionDetails.exception?.description || msg.params.exceptionDetails.text);
    for (const w of waiters.filter((w) => w.method === msg.method)) waiters.splice(waiters.indexOf(w), 1), w.done();
  };
  const send = (method, params = {}, timeoutMs = 30000) => new Promise((done, error) => {
    const id = ++nextId;
    const timer = setTimeout(() => (pending.delete(id), error(new Error(`browser did not answer ${method}`))), timeoutMs);
    pending.set(id, (reply) => (clearTimeout(timer), pending.delete(id), done(reply)));
    ws.send(JSON.stringify({ id, method, params }));
  });
  const event = (method) => new Promise((done) => waiters.push({ method, done }));
  await send('Page.enable');
  await send('Runtime.enable');
  return { send, event, close: () => ws.close() };
}

/**
 * Shrink Mermaid's markup without changing what it draws. Path data, most of the file, is
 * rounded to 0.1 units (0.4px on screen at the widget's 4× maximum zoom) and other
 * coordinates and lengths to 0.01. Each edge's data-points attribute, a base64 copy of its
 * points that nothing on the page reads, is dropped.
 */
function shrink(markup) {
  const attrs = new RegExp(`(\\s(${GEOMETRY.join('|')})=")([^"]*)"`, 'g');
  const rounder = (places) => (n) => {
    const r = Math.round(Number(n) * 10 ** places) / 10 ** places;
    return String(Object.is(r, -0) ? 0 : r);
  };
  return markup
    .replace(/\sdata-points="[^"]*"/g, '')
    .replace(attrs, (_, start, name, value) =>
      `${start}${value.replace(/-?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?/gi, rounder(name === 'd' || name === 'points' ? 1 : 2))}"`);
}

/** Render one .mmd in a fresh page, so Mermaid's counters start the same every time. */
async function render(page, origin, source) {
  const loaded = page.event('Page.loadEventFired');
  await page.send('Page.navigate', { url: `${origin}/` });
  await loaded;
  const reply = await page.send('Runtime.evaluate', {
    expression: `(async () => {
      const widget = await import('/mermaid.mjs');
      const mermaid = (await import(widget.MERMAID)).default;
      const source = ${JSON.stringify(source)};
      return { svg: await widget.renderSvg(mermaid, source, 'default', widget.PRERENDER_ID), stamp: await widget.stamp(source) };
    })()`,
    awaitPromise: true,
    returnByValue: true,
  }, RENDER_TIMEOUT_MS);
  const { result, exceptionDetails } = reply.result || {};
  if (exceptionDetails) throw new Error(exceptionDetails.exception?.description || exceptionDetails.text);
  return result.value;
}

async function main() {
  checkFont();
  const files = diagrams();
  if (!files.length) fail('no .mmd files found under static/data/.');
  const server = await serve();
  const origin = `http://127.0.0.1:${server.address().port}`;
  const browser = await launchBrowser();
  let failed = false;
  try {
    const page = await openPage(browser.port);
    for (const file of files) {
      const name = relative(ROOT, file);
      const started = Date.now();
      try {
        const { svg, stamp } = await render(page, origin, readFileSync(file, 'utf8'));
        if (!svg.startsWith(`<svg id="${PRERENDER_ID}"`)) throw new Error(`unexpected markup: ${svg.slice(0, 80)}`);
        const markup = `${shrink(svg).replace(/^<svg /, `<svg data-stamp="${stamp}" `)}\n`;
        const out = file.replace(/\.mmd$/, '.svg');
        const before = existsSync(out) ? readFileSync(out, 'utf8') : null;
        writeFileSync(out, markup);
        const kb = (bytes) => `${(bytes / 1024).toFixed(0)} KiB`;
        console.log(`${relative(ROOT, out)}: ${kb(Buffer.byteLength(markup))} (${kb(gzipSync(markup, { level: 9 }).length)} gzipped), `
          + `${before === markup ? 'unchanged' : before ? 'updated' : 'new'}, ${((Date.now() - started) / 1000).toFixed(1)} s`);
      } catch (error) {
        failed = true;
        console.error(`${name}: ${error.message.split('\n')[0]}`);
      }
    }
    page.close();
  } finally {
    await browser.close();
    server.close();
  }
  if (failed) process.exit(1);
}

await main();
