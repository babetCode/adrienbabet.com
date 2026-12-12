#!/usr/bin/env node
// End-to-end checks for `make dev` and `make serve`, run in a real (headless) browser.
//
//   node tests/check.mjs          # check both (this is what `make check` runs)
//   node tests/check.mjs dev      # only `make dev`
//   node tests/check.mjs serve    # only `make serve`
//
// For each mode it starts the real make target, then:
//   - loads home and every book listed in the navbar, directly
//   - from every book, clicks every navbar link and the logo
//   - in every book, clicks every link to its own pages (sidebar, content)
//   - checks pages tell browsers to re-check them (Cache-Control: no-cache)
//   - on /math/: the Mermaid diagram widget draws, opens fitted, zooms with its
//     buttons and Ctrl+scroll (not plain scroll), pans by dragging, refits, and
//     re-renders for dark mode without losing the view
//   - dev only: edits a page and styles.css and times the open tab's live
//     reload, checks only the edited book rebuilds, runs `make dev BOOKS=<one>`,
//     and checks Ctrl+C-style shutdown leaves nothing running
// A page fails if it shows an error, has no content, or any page, script,
// stylesheet, image or font fails to load, or the console logs an error.
// The link clicks run in several tabs at once (CHECK_TABS, default 6), alongside
// the diagram checks in a tab of their own.
//
// Needs ports 8000, 3000-3004 and 3100-3104 free (stop `make dev`/`make serve`
// first) and a Chromium-based browser: Chrome, Chromium, Brave or Edge, or set
// CHROME_PATH. Any edited files are restored, even if a check fails.
// Exits with status 1 if any check fails.

import { spawn } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { mkdtemp, rm } from 'node:fs/promises';
import { connect } from 'node:net';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const ORIGIN = 'http://localhost:8000';
const PORTS = [8000, 3000, 3001, 3002, 3003, 3004, 3100, 3101, 3102, 3103, 3104];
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
// Live reload should feel instant; anything slower than this fails.
const RELOAD_LIMIT_MS = 3000;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const cleanups = []; // run on exit, newest first: restore files, stop servers, close browser
const results = [];

function record(name, ok, detail = '') {
  results.push({ name, ok, detail });
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? `  (${detail})` : ''}`);
}

async function runCleanups() {
  while (cleanups.length) {
    try {
      await cleanups.pop()();
    } catch (error) {
      console.error('cleanup failed:', error.message);
    }
  }
}

// ---------------------------------------------------------------- processes

function portOpen(port) {
  return new Promise((resolve) => {
    const socket = connect({ port, host: 'localhost' });
    socket.once('connect', () => (socket.destroy(), resolve(true)));
    socket.once('error', () => resolve(false));
  });
}

async function busyPorts() {
  const open = await Promise.all(PORTS.map(portOpen));
  return PORTS.filter((_, i) => open[i]);
}

/** Start a make target in its own process group, collecting its output lines. */
function startMake(args) {
  const child = spawn('make', args, { cwd: ROOT, detached: true, stdio: ['ignore', 'pipe', 'pipe'] });
  const lines = [];
  const exited = new Promise((resolve) => child.once('exit', (code) => resolve(code)));
  for (const stream of [child.stdout, child.stderr]) {
    let buffer = '';
    stream.setEncoding('utf8');
    stream.on('data', (chunk) => {
      buffer += chunk;
      const parts = buffer.split('\n');
      buffer = parts.pop();
      lines.push(...parts);
    });
  }
  // Like pressing Ctrl+C in the terminal: SIGINT to the whole process group.
  // Escalates if that doesn't work, and reports which signal it took.
  const stop = async () => {
    if (child.exitCode !== null) return 'already stopped';
    for (const [signal, waitMs] of [['SIGINT', 15000], ['SIGTERM', 5000], ['SIGKILL', 5000]]) {
      try {
        process.kill(-child.pid, signal);
      } catch {}
      if ((await Promise.race([exited, sleep(waitMs).then(() => 'timeout')])) !== 'timeout') return signal;
    }
    return 'nothing worked';
  };
  return { child, lines, exited, stop };
}

async function waitUntil(predicate, timeoutMs, intervalMs = 100) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (await predicate()) return true;
    await sleep(intervalMs);
  }
  return false;
}

async function startDev(books = '') {
  const server = startMake(books ? ['dev', `BOOKS=${books}`] : ['dev']);
  cleanups.push(server.stop);
  const ready = await Promise.race([
    waitUntil(() => server.lines.some((line) => line.startsWith('[dev] live at')), 240000),
    server.exited.then(() => false),
  ]);
  if (!ready) throw new Error(`make dev did not start:\n${server.lines.slice(-20).join('\n')}`);
  return server;
}

async function startServe() {
  const server = startMake(['serve']);
  cleanups.push(server.stop);
  const ready = await Promise.race([
    waitUntil(async () => (await fetch(ORIGIN + '/').catch(() => null))?.ok, 240000, 250),
    server.exited.then(() => false),
  ]);
  if (!ready) throw new Error(`make serve did not start:\n${server.lines.slice(-20).join('\n')}`);
  return server;
}

async function stopAndCheckPorts(server, name) {
  const signal = await server.stop();
  cleanups.splice(cleanups.indexOf(server.stop), 1);
  const free = await waitUntil(async () => (await busyPorts()).length === 0, 10000, 250);
  const problems = [];
  if (signal !== 'SIGINT') problems.push(`Ctrl+C (SIGINT) did not stop it; took ${signal}`);
  if (!free) problems.push(`still in use: ${(await busyPorts()).join(', ')}`);
  record(`${name}: Ctrl+C stops it and leaves nothing running`, problems.length === 0, problems.join('; '));
  if (!free) throw new Error(`${name} left servers running on ports ${(await busyPorts()).join(', ')}; stop them before re-running.`);
}

// ------------------------------------------------------------------ browser

async function launchBrowser() {
  const executable = BROWSERS.find((path) => path && existsSync(path));
  if (!executable) throw new Error('No Chromium-based browser found; install Chrome or set CHROME_PATH.');
  const profile = await mkdtemp(join(tmpdir(), 'site-check-'));
  const proc = spawn(
    executable,
    [
      '--headless=new',
      '--remote-debugging-port=0',
      `--user-data-dir=${profile}`,
      '--no-first-run',
      '--no-default-browser-check',
      '--disable-extensions',
      '--window-size=1280,900',
      // Pages are checked in several tabs at once; don't slow the ones in the background.
      '--disable-background-timer-throttling',
      '--disable-renderer-backgrounding',
      '--disable-backgrounding-occluded-windows',
      'about:blank',
    ],
    { stdio: 'ignore' },
  );
  const portFile = join(profile, 'DevToolsActivePort');
  if (!(await waitUntil(() => existsSync(portFile) && readFileSync(portFile, 'utf8').includes('\n'), 20000))) {
    throw new Error(`${executable} did not start.`);
  }
  const port = Number(readFileSync(portFile, 'utf8').split('\n')[0]);
  cleanups.push(async () => {
    // Ask Chrome to close, so it has finished writing to the profile before it's deleted;
    // a killed Chrome can still be writing to it after it exits.
    const exited = proc.exitCode !== null ? Promise.resolve() : new Promise((resolve) => proc.once('exit', resolve));
    try {
      const { webSocketDebuggerUrl } = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
      const browser = new WebSocket(webSocketDebuggerUrl);
      browser.onopen = () => browser.send(JSON.stringify({ id: 1, method: 'Browser.close' }));
      browser.onerror = () => {};
    } catch {}
    if ((await Promise.race([exited, sleep(5000).then(() => 'timeout')])) === 'timeout') {
      proc.kill('SIGKILL');
      await Promise.race([exited, sleep(5000)]);
    }
    await rm(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
  });
  return { port, name: executable.split('/').pop() };
}

// Describes the current page; runs inside the browser.
const PAGE_STATE = `(() => {
  const text = document.body ? document.body.innerText : '';
  const error = (text.match(/Unexpected Error Occurred[^\\n]*(\\n+[^\\n]+)?|No result found[^\\n]*|Page Not Found/) || [null])[0];
  return {
    path: location.pathname,
    ready: document.readyState,
    hasContent: !!document.querySelector('article') && text.trim().length > 0,
    error: error && error.replace(/\\s+/g, ' '),
    basename: window.__reactRouterContext ? window.__reactRouterContext.basename : null,
    navigating: !!(window.__reactRouterDataRouter && window.__reactRouterDataRouter.state.navigation.state !== 'idle'),
  };
})()`;

class Tab {
  /** A tab in a window of its own: a background tab in a shared window is hidden and never paints. */
  static async open(port) {
    const { webSocketDebuggerUrl } = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
    const browser = new WebSocket(webSocketDebuggerUrl);
    await new Promise((resolve, reject) => {
      browser.onopen = resolve;
      browser.onerror = reject;
    });
    const created = await new Promise((resolve) => {
      browser.onmessage = (message) => resolve(JSON.parse(message.data));
      browser.send(JSON.stringify({ id: 1, method: 'Target.createTarget', params: { url: 'about:blank', newWindow: true } }));
    });
    browser.close();
    const tab = new Tab(`ws://127.0.0.1:${port}/devtools/page/${created.result.targetId}`);
    await new Promise((resolve, reject) => {
      tab.ws.onopen = resolve;
      tab.ws.onerror = reject;
    });
    await tab.send('Runtime.enable');
    await tab.send('Network.enable');
    await tab.send('Page.enable');
    return tab;
  }

  constructor(url) {
    this.ws = new WebSocket(url);
    this.nextId = 0;
    this.pending = new Map();
    this.waiters = [];
    this.requestTypes = new Map();
    this.resetProblems();
    this.ws.onmessage = (message) => this.onMessage(JSON.parse(message.data));
  }

  resetProblems() {
    this.problems = [];
  }

  onMessage(msg) {
    if (msg.id !== undefined && this.pending.has(msg.id)) {
      this.pending.get(msg.id)(msg);
      this.pending.delete(msg.id);
      return;
    }
    const p = msg.params;
    const important = ['Document', 'Script', 'Stylesheet', 'Image', 'Font'];
    if (msg.method === 'Network.requestWillBeSent') this.requestTypes.set(p.requestId, { type: p.type, url: p.request.url });
    if (msg.method === 'Network.responseReceived' && p.response.status >= 400 && important.includes(p.type)) {
      this.problems.push(`${p.response.status} ${p.response.url.replace(ORIGIN, '')}`);
    }
    if (msg.method === 'Network.loadingFailed' && !p.canceled && important.includes(p.type)) {
      this.problems.push(`failed ${this.requestTypes.get(p.requestId)?.url?.replace(ORIGIN, '')}: ${p.errorText}`);
    }
    if (msg.method === 'Runtime.exceptionThrown') {
      this.problems.push(`exception: ${(p.exceptionDetails.exception?.description || p.exceptionDetails.text).split('\n')[0]}`);
    }
    if (msg.method === 'Runtime.consoleAPICalled' && p.type === 'error') {
      this.problems.push(`console error: ${p.args.map((a) => a.value ?? a.description).join(' ').slice(0, 200)}`);
    }
    this.waiters = this.waiters.filter((waiter) => !(waiter.method === msg.method && (waiter.resolve(), true)));
  }

  send(method, params = {}) {
    const id = ++this.nextId;
    return new Promise((resolve, reject) => {
      // Fail rather than hang if the browser never answers.
      const timer = setTimeout(() => (this.pending.delete(id), reject(new Error(`browser did not answer ${method} within 30 s`))), 30000);
      this.pending.set(id, (reply) => (clearTimeout(timer), resolve(reply)));
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  waitForEvent(method, timeoutMs) {
    return Promise.race([new Promise((resolve) => this.waiters.push({ method, resolve })), sleep(timeoutMs)]);
  }

  /** Evaluate an expression in the page; undefined if the page is mid-navigation. */
  async eval(expression) {
    const reply = await this.send('Runtime.evaluate', { expression, returnByValue: true });
    return reply.result?.result?.value;
  }

  state() {
    return this.eval(PAGE_STATE);
  }

  async waitFor(expression, timeoutMs) {
    return waitUntil(async () => Boolean(await this.eval(expression).catch(() => false)), timeoutMs, 50);
  }

  async goto(url) {
    this.resetProblems();
    const loaded = this.waitForEvent('Page.loadEventFired', 20000);
    await this.send('Page.navigate', { url });
    await loaded;
    await sleep(400); // let the page hydrate
    return this.state();
  }

  /** Click the first link with this exact href and wait for wherever it leads to settle. */
  async click(href) {
    this.resetProblems();
    await this.eval('window.__checkSameDocument = true');
    const found = await this.eval(`(() => {
      const link = [...document.querySelectorAll('a')].find((a) => a.getAttribute('href') === ${JSON.stringify(href)});
      if (!link) return false;
      link.click();
      return true;
    })()`);
    if (!found) return { found };
    const from = await this.eval('location.href');
    const want = new URL(href, from).pathname.replace(/\/$/, '') || '/';
    const settled = await this.waitFor(
      `(() => { const s = ${PAGE_STATE}; return (s.path.replace(/\\/$/, '') || '/') === ${JSON.stringify(want)}
        && s.ready === 'complete' && !s.navigating && (s.error || s.hasContent); })()`,
      10000,
    );
    await sleep(300); // an error boundary can render just after the content
    const sameDocument = (await this.eval('window.__checkSameDocument')) === true;
    return { found, settled, want, sameDocument, state: await this.state() };
  }
}

// ------------------------------------------------------------------- checks

const normalizeBase = (base) => (base === '/' ? '/' : (base || '').replace(/\/$/, ''));
const bookOf = (path, books) => books.find((book) => book !== '/' && (path === book.replace(/\/$/, '') || path.startsWith(book))) || '/';

function pageProblems(state, tab, expectedBase) {
  const problems = [...tab.problems];
  if (!state) problems.push('page did not respond');
  else {
    if (state.error) problems.push(`shows "${state.error}"`);
    if (!state.hasContent) problems.push('no page content');
    if (expectedBase && normalizeBase(state.basename) !== normalizeBase(expectedBase)) {
      problems.push(`router basename is ${state.basename}, expected ${expectedBase}`);
    }
  }
  return problems;
}

// Links in a page: to other books and the logo (full URLs), and root-relative ones (sidebar, content).
const PAGE_LINKS = `({
  navbar: [...new Set([...document.querySelectorAll('a[href^="${ORIGIN}/"]')].map((a) => a.getAttribute('href')))],
  local: [...new Set([...document.querySelectorAll('a[href^="/"]:not([href^="//"])')]
    .map((a) => a.getAttribute('href'))
    .filter((href) => !/[#?]|\\.[a-z0-9]+$/i.test(href) && !href.startsWith('/_')))],
})`;

/** Run `work(tab, item)` for every item, each tab taking the next item as it frees up; results in item order. */
async function onTabs(tabs, items, work) {
  const results = new Array(items.length);
  let next = 0;
  await Promise.all(tabs.map(async (tab) => {
    while (next < items.length) {
      const i = next++;
      results[i] = await work(tab, items[i]);
    }
  }));
  return results;
}

/** Collects results to record later, so checks running side by side print as groups. */
function recordLater() {
  const held = [];
  return { record: (...args) => held.push(args), flush: () => held.forEach((args) => record(...args)) };
}

/**
 * Loads every book, then clicks every navbar link (from every book) and every link to a
 * book's own pages, spread over `tabs`. `alongside(tab, record)` runs meanwhile in a tab of
 * its own; its results are printed after the clicks'.
 */
async function checkPages(mode, tabs, alongside) {
  const [tab, ...clickTabs] = tabs;
  const linksIn = new Map();
  const load = async (t, book) => {
    const state = await t.goto(ORIGIN + book);
    linksIn.set(book, (await t.eval(PAGE_LINKS)) || { navbar: [], local: [] });
    return pageProblems(state, t, book);
  };
  const recordLoad = (book, problems) => record(`${mode}: ${book} loads`, problems.length === 0, problems.join('; '));

  // Home first: its navbar says which books there are. Then the books, side by side.
  recordLoad('/', await load(tab, '/'));
  const books = ['/', ...linksIn.get('/').navbar.map((href) => new URL(href).pathname).filter((p) => p !== '/')];
  record(`${mode}: navbar lists the books`, books.length > 1, books.slice(1).join(' '));
  const loaded = await onTabs(tabs, books.slice(1), load);
  books.slice(1).forEach((book, i) => recordLoad(book, loaded[i]));

  const responses = await Promise.all(books.map((book) => fetch(ORIGIN + book)));
  books.forEach((book, i) => {
    const cacheControl = responses[i].headers.get('cache-control') || '';
    record(`${mode}: ${book} tells browsers to re-check it`, /no-cache|no-store/.test(cacheControl), `Cache-Control: ${cacheControl || 'not set'}`);
  });

  // Every navbar link and the logo, from every book; and every link to a book's own pages.
  const clicks = [];
  for (const from of books) {
    for (const href of linksIn.get(from).navbar) {
      const target = new URL(href).pathname;
      clicks.push({ from, href, base: bookOf(target, books), name: `${mode}: from ${from} click navbar/logo link to ${target}` });
    }
  }
  for (const book of books) {
    const own = linksIn.get(book).local.filter((href) => bookOf(href, books) === book && (href.replace(/\/$/, '') || '/') !== (book.replace(/\/$/, '') || '/'));
    for (const href of own) clicks.push({ from: book, href, base: book, name: `${mode}: in ${book} click ${href}`, how: true });
    if (own.length === 0) console.log(`      (${book} has no links to its own pages)`);
  }

  const beside = recordLater();
  const [outcomes] = await Promise.all([
    onTabs(clickTabs, clicks, async (t, click) => {
      await t.goto(ORIGIN + click.from);
      const result = await t.click(click.href);
      const problems = result.found ? pageProblems(result.state, t, click.base) : ['link not found'];
      if (result.found && !result.settled) problems.push(`did not arrive at ${result.want} (at ${result.state?.path})`);
      return { problems, how: result.sameDocument ? 'in-page' : 'full load' };
    }),
    alongside ? alongside(tab, beside.record) : null,
  ]);
  clicks.forEach((click, i) => {
    const { problems, how } = outcomes[i];
    record(click.name, problems.length === 0, problems.length ? problems.join('; ') : click.how ? how : '');
  });
  beside.flush();
  return books;
}

/** Append text to a file, wait for the open tab to show it, and always restore the file. */
async function timeLiveEdit(tab, file, addition, shownExpression) {
  const original = readFileSync(file, 'utf8');
  const restore = () => writeFileSync(file, original);
  cleanups.push(restore);
  const start = Date.now();
  writeFileSync(file, original + addition);
  const shown = await tab.waitFor(shownExpression, 10000);
  const elapsed = Date.now() - start;
  restore();
  cleanups.splice(cleanups.indexOf(restore), 1);
  // Wait for the restored version to show, so later checks start clean.
  await tab.waitFor(`!(${shownExpression})`, 10000);
  return { shown, elapsed };
}

async function checkLiveReload(tab, server, books) {
  const book = books.find((b) => b !== '/');
  const name = book.replaceAll('/', '');
  await tab.goto(ORIGIN + book);
  const pages = await tab.eval(`[...document.querySelectorAll('a.myst-toc-item')].map((a) => a.getAttribute('href'))`);
  const page = (pages || []).find((href) => href.replace(/\/$/, '') !== book.replace(/\/$/, '')) || book;
  const slug = page.replace(/\/$/, '').split('/').pop();
  const source = join(ROOT, 'sites', name, `${page.replace(/\/$/, '') === book.replace(/\/$/, '') ? 'index' : slug}.md`);
  if (!existsSync(source)) {
    record('dev: page edit live-reloads', false, `could not find the source file for ${page}`);
    return;
  }

  await tab.goto(ORIGIN + page);
  const marker = `site-check-marker-${Date.now()}`;
  const linesBefore = server.lines.length;
  const edit = await timeLiveEdit(tab, source, `\n\n${marker}\n`, `document.body.innerText.includes(${JSON.stringify(marker)})`);
  record(
    `dev: editing ${source.replace(ROOT + '/', '')} updates the open tab`,
    edit.shown && edit.elapsed < RELOAD_LIMIT_MS,
    edit.shown ? `${edit.elapsed} ms` : 'change never appeared',
  );
  await sleep(500);
  const rebuilt = [...new Set(server.lines.slice(linesBefore).map((line) => line.match(/^\[([a-z-]+)\]/)?.[1]).filter((b) => b && b !== 'dev'))];
  record(`dev: only ${name} rebuilt for that edit`, rebuilt.length === 1 && rebuilt[0] === name, `rebuilt: ${rebuilt.join(', ') || 'none'}`);

  const other = books.find((b) => b !== book) || '/';
  await tab.goto(ORIGIN + other);
  const css = await timeLiveEdit(
    tab,
    join(ROOT, 'static', 'css', 'styles.css'),
    '\nbody { --site-check: 1; }\n',
    `getComputedStyle(document.body).getPropertyValue('--site-check').trim() === '1'`,
  );
  record(
    `dev: editing styles.css updates an open ${other} tab`,
    css.shown && css.elapsed < RELOAD_LIMIT_MS,
    css.shown ? `${css.elapsed} ms` : 'change never appeared',
  );
}

async function checkSubset(tab, books) {
  const book = books.find((b) => b !== '/').replaceAll('/', '');
  const other = books.find((b) => b !== '/' && b.replaceAll('/', '') !== book);
  const server = await startDev(book);

  const root = await fetch(`${ORIGIN}/`, { redirect: 'manual' });
  record(`dev BOOKS=${book}: / redirects to /${book}/`, root.status === 302 && root.headers.get('location') === `/${book}/`, `${root.status} → ${root.headers.get('location')}`);

  if (other) {
    const response = await fetch(ORIGIN + other);
    const text = await response.text();
    record(`dev BOOKS=${book}: ${other} explains how to start it`, response.status === 503 && text.includes('make dev BOOKS='), `${response.status}: ${text.slice(0, 80)}`);
  }

  const state = await tab.goto(`${ORIGIN}/${book}/`);
  const problems = pageProblems(state, tab, `/${book}`);
  record(`dev BOOKS=${book}: /${book}/ loads without home running`, problems.length === 0, problems.join('; '));
  await stopAndCheckPorts(server, `make dev BOOKS=${book}`);
}

// ------------------------------------------ the math book's zoomable Mermaid diagrams

// Each diagram: the page that shows it, its .mmd source under static/data/, and labels
// that must appear in the drawing (the goal and the primitives).
const DIAGRAMS = [
  { page: '/math/', source: 'reals/reals.mmd', labels: ['ℝ', '¬', '∧', '∃', '∈'] },
  { page: '/math/integers', source: 'integers/integers.mmd', labels: ['ℤ', 'Sort u', '(x : α) → β x', 'inductive', '≡'] },
];
// Describes the Mermaid widget (static/widgets/mermaid/); runs inside the browser.
// `scale`, `x`, `y`: how the diagram is drawn on screen (screen px per diagram unit,
// and where its origin sits). `view`, `box`: the widget's viewport and the diagram's
// on-screen bounds. `theme`: a fingerprint of the SVG's styles, to tell the themes apart
// (minus the SVG's id, which Mermaid puts in every rule and changes on each render).
const DIAGRAM_STATE = `(() => {
  const rect = (r) => ({ left: r.left, top: r.top, right: r.right, bottom: r.bottom, width: r.width, height: r.height });
  for (const host of document.querySelectorAll('.myst-anywidget')) {
    const root = host.shadowRoot && host.shadowRoot.querySelector('.mmd');
    if (!root) continue;
    const view = root.querySelector('.view'), svg = view.querySelector('svg'), g = svg && svg.querySelector(':scope > g');
    if (!g) return { text: root.innerText, nodes: 0 };
    const m = g.getScreenCTM(), style = svg.querySelector('style').textContent.split('#' + svg.id).join('');
    let theme = 0; for (let i = 0; i < style.length; i++) theme = (theme * 31 + style.charCodeAt(i)) | 0;
    return {
      nodes: svg.querySelectorAll('g.node').length, labels: svg.textContent,
      scale: m.a, x: m.e, y: m.f, view: rect(view.getBoundingClientRect()), box: rect(g.getBoundingClientRect()),
      theme, text: root.innerText,
    };
  }
  return null;
})()`;
/** Click a toolbar button of the diagram widget by its data-act. */
const diagramButton = (act) => `(() => {
  for (const host of document.querySelectorAll('.myst-anywidget')) {
    const button = host.shadowRoot && host.shadowRoot.querySelector('.mmd [data-act="${act}"]');
    if (button) return button.click(), true;
  }
  return false;
})()`;

/** Each node's label lines in a diagram's .mmd source, by node id, as Mermaid shows them. */
function sourceLines(text) {
  const lines = {};
  for (const [, id, label] of text.matchAll(/^\s+([A-Z_]+)\s*(?:\(\(|\(\[|\[\/|\{\{|\[|\()"(.*)"/gm)) {
    lines[id] = label.replace(/#lt;/g, '<').replace(/#gt;/g, '>').split('<br/>');
  }
  return lines;
}

// How the diagram's nodes and subgraph titles are sized; runs inside the browser with
// LINES, the source's label lines by node id. `narrow`: nodes whose box is narrower than
// their longest source line set in the label font, so the label wraps or is cut off.
// `titles`, for each subgraph: `ratio`, its title's natural size as a fraction of the
// subgraph's width, so how big it reads when the subgraph fills the view; `px`, its size
// on screen now; `out`, whether it pokes out of the viewport; `covers`, nodes outside the
// subgraph that its box (with the title's band) covers; `overlaps`, other titles it hits.
const DIAGRAM_LAYOUT = (lines) => `(() => {
  const LINES = ${JSON.stringify(lines)};
  for (const host of document.querySelectorAll('.myst-anywidget')) {
    const svg = host.shadowRoot && host.shadowRoot.querySelector('.mmd svg');
    if (!svg) continue;
    const scale = svg.querySelector(':scope > g').getScreenCTM().a;
    const box = (el) => el.getBoundingClientRect();
    const ctx = document.createElement('canvas').getContext('2d');
    const nodes = [...svg.querySelectorAll('g.node')].map((node) => ({ node, id: node.id.match(/flowchart-([A-Z_]+)-/)?.[1] }));
    const narrow = [];
    for (const { node, id } of nodes) {
      const text = node.querySelector('.label text, .label div, .label span') || node.querySelector('.label');
      if (!LINES[id] || !text) continue;
      const style = getComputedStyle(text);
      ctx.font = style.fontWeight + ' ' + style.fontSize + ' ' + style.fontFamily;
      const need = Math.max(...LINES[id].map((line) => ctx.measureText(line).width));
      const have = box(node).width / scale;
      if (have < need * 0.98) narrow.push(id + ' (' + Math.round(have) + ' < ' + Math.round(need) + ')');
    }
    const hit = (a, b) => a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;
    const view = box(host.shadowRoot.querySelector('.mmd .view'));
    const titleEls = [...svg.querySelectorAll('.mmd-title')];
    const titles = [...svg.querySelectorAll('g.cluster')].map((cluster) => {
      const r = box(cluster.querySelector('rect'));
      const title = titleEls.find((t) => t.dataset.cluster === cluster.id);
      const covers = nodes.filter(({ node }) => {
        const b = box(node);
        return hit(b, r) && !(b.left >= r.left && b.right <= r.right && b.top >= r.top && b.bottom <= r.bottom);
      }).map(({ id }) => id);
      if (!title) return { name: cluster.id, ratio: 0, px: 0, out: false, covers, overlaps: [] };
      const t = box(title);
      return {
        name: title.textContent.trim(), ratio: Number(title.dataset.base) / (r.width / scale),
        px: parseFloat(title.style.fontSize) * scale,
        out: t.left < view.left || t.right > view.right || t.top < view.top || t.bottom > view.bottom,
        covers, overlaps: titleEls.filter((o) => o !== title && hit(box(o), t)).map((o) => o.textContent.trim()),
      };
    });
    return { narrow, titles };
  }
  return null;
})()`;

async function checkDiagram(mode, tab, report = record, { page, source, labels }) {
  const name = `${mode}: ${page} diagram`;
  // Every node the source defines (lines like `  ID["label"]`) must be drawn.
  const text = readFileSync(join(ROOT, 'static', 'data', ...source.split('/')), 'utf8');
  const expected = text.match(/^\s+[A-Z_]+[[({]/gm).length;
  const state = await tab.goto(ORIGIN + page);
  const drawn = await tab.waitFor(`(${DIAGRAM_STATE})?.nodes === ${expected}`, 30000);
  const s0 = (await tab.eval(DIAGRAM_STATE)) || {};
  const problems = pageProblems(state, tab, '/math');
  if (!drawn) problems.push(s0.text ? `${s0.nodes} of ${expected} nodes; widget shows: ${s0.text.replace(/\s+/g, ' ').slice(0, 120)}` : 'no diagram widget');
  else if (!labels.every((c) => s0.labels.includes(c))) problems.push(`labels missing ${labels.filter((c) => !s0.labels.includes(c)).join(', ')}`);
  report(`${name} draws in a zoomable widget`, drawn && problems.length === 0, problems.length ? problems.join('; ') : `all ${s0.nodes} nodes`);
  if (!drawn) return;

  // Labels aren't wrapped or cut off: every node is as wide as its longest source line.
  const layout = (await tab.eval(DIAGRAM_LAYOUT(sourceLines(text)))) || { narrow: ['no layout'], titles: [] };
  report(`${name} nodes are wide enough for their label lines`, layout.narrow.length === 0,
    layout.narrow.length ? `too narrow: ${layout.narrow.slice(0, 8).join(', ')}${layout.narrow.length > 8 ? ', …' : ''}` : `all ${s0.nodes} nodes`);
  // Subgraph titles read when their subgraph fills the view: about 1/20 of its width high
  // (a 14px title once a subgraph fills a 600px-wide view needs 1/43), covering no other node.
  const small = layout.titles.filter((t) => t.ratio < 1 / 40).map((t) => `${t.name} (1/${Math.round(1 / t.ratio)} of its width)`);
  const covering = layout.titles.filter((t) => t.covers.length).map((t) => `${t.name} covers ${t.covers.join(', ')}`);
  report(`${name} subgraph titles are readable at subgraph scale`, layout.titles.length > 0 && small.length + covering.length === 0,
    [...small, ...covering].join('; ') || `${layout.titles.length} titles`);
  // They also read from the whole-diagram view it opens with: at least 14px on screen,
  // inside the viewport and clear of each other.
  const tiny = layout.titles.filter((t) => t.px < 14).map((t) => `${t.name} is ${t.px.toFixed(1)}px`);
  const out = layout.titles.filter((t) => t.out).map((t) => `${t.name} pokes out of the view`);
  const clash = layout.titles.filter((t) => t.overlaps.length).map((t) => `${t.name} hits ${t.overlaps.join(', ')}`);
  report(`${name} subgraph titles are readable from the whole-diagram view`, layout.titles.length > 0 && tiny.length + out.length + clash.length === 0,
    [...tiny, ...out, ...clash].join('; ') || `smallest ${Math.min(...layout.titles.map((t) => t.px)).toFixed(1)}px`);

  // It opens showing the whole diagram: inside the viewport and filling its width or height.
  const inside = s0.box.left >= s0.view.left - 2 && s0.box.right <= s0.view.right + 2 && s0.box.top >= s0.view.top - 2 && s0.box.bottom <= s0.view.bottom + 2;
  const fills = s0.box.width / s0.view.width > 0.9 || s0.box.height / s0.view.height > 0.9;
  report(`${name} opens fitted to its viewport`, inside && fills,
    `diagram ${Math.round(s0.box.width)}×${Math.round(s0.box.height)} in ${Math.round(s0.view.width)}×${Math.round(s0.view.height)}`);

  const now = async () => (await sleep(150), (await tab.eval(DIAGRAM_STATE)) || {});
  const cx = (s0.view.left + s0.view.right) / 2, cy = (s0.view.top + s0.view.bottom) / 2;
  const mouse = (params) => tab.send('Input.dispatchMouseEvent', { x: cx, y: cy, ...params });

  await tab.eval(diagramButton('in'));
  const zoomed = await now();
  report(`${name} + zooms in`, zoomed.scale > s0.scale * 1.2, `scale ${s0.scale.toFixed(3)} → ${zoomed.scale?.toFixed(3)}`);

  // A plain wheel scrolls the page past the diagram; Ctrl+wheel (and trackpad pinch, which browsers send as Ctrl+wheel) zooms.
  await mouse({ type: 'mouseWheel', deltaX: 0, deltaY: -200 });
  const wheeled = await now();
  report(`${name} plain scrolling doesn't zoom`, Math.abs(wheeled.scale - zoomed.scale) < 1e-6, `scale ${zoomed.scale.toFixed(3)} → ${wheeled.scale?.toFixed(3)}`);
  await mouse({ type: 'mouseWheel', deltaX: 0, deltaY: -200, modifiers: 2 });
  const pinched = await now();
  report(`${name} Ctrl+scroll / pinch zooms`, pinched.scale > wheeled.scale * 1.05, `scale ${wheeled.scale.toFixed(3)} → ${pinched.scale?.toFixed(3)}`);

  await mouse({ type: 'mouseMoved' });
  await mouse({ type: 'mousePressed', button: 'left', buttons: 1, clickCount: 1 });
  for (let i = 1; i <= 4; i++) await mouse({ type: 'mouseMoved', button: 'left', buttons: 1, x: cx + 30 * i, y: cy + 20 * i });
  await mouse({ type: 'mouseReleased', button: 'left', buttons: 0, clickCount: 1, x: cx + 120, y: cy + 80 });
  const dragged = await now();
  const moved = [dragged.x - pinched.x, dragged.y - pinched.y];
  report(`${name} dragging pans`, Math.abs(moved[0] - 120) < 5 && Math.abs(moved[1] - 80) < 5, `moved ${moved.map(Math.round).join(', ')} for a 120, 80 drag`);

  // Labels must get readable: zooming in all the way reaches at least the diagram's natural size.
  for (let i = 0; i < 20; i++) await tab.eval(diagramButton('in'));
  const max = await now();
  report(`${name} zooms in to full-size labels`, max.scale >= 1, `max scale ${max.scale?.toFixed(2)}, fitted ${s0.scale.toFixed(3)}`);

  await tab.eval(diagramButton('fit'));
  const refit = await now();
  report(`${name} Fit shows the whole diagram again`, Math.abs(refit.scale / s0.scale - 1) < 0.01 && Math.abs(refit.x - s0.x) < 2 && Math.abs(refit.y - s0.y) < 2,
    `scale ${refit.scale?.toFixed(3)} vs ${s0.scale.toFixed(3)}`);

  // Dark mode re-renders the diagram in Mermaid's dark theme, keeping the reader's zoom and position.
  await tab.eval(diagramButton('in'));
  const before = await now();
  await tab.eval(`document.documentElement.classList.toggle('dark')`);
  const rethemed = await tab.waitFor(`(() => { const s = ${DIAGRAM_STATE}; return s && s.nodes === ${expected} && s.theme !== ${before.theme}; })()`, 10000);
  const dark = await now();
  await tab.eval(`document.documentElement.classList.toggle('dark')`);
  const restored = await tab.waitFor(`(${DIAGRAM_STATE})?.theme === ${before.theme}`, 10000);
  report(`${name} follows dark mode and keeps the view`, rethemed && restored && Math.abs(dark.scale / before.scale - 1) < 0.01 && Math.abs(dark.x - before.x) < 2,
    !rethemed ? 'never re-rendered' : !restored ? 'never went back to the light theme' : `scale ${before.scale.toFixed(3)} → ${dark.scale?.toFixed(3)}`);
  const leftover = [...tab.problems];
  report(`${name} logs no errors`, leftover.length === 0, leftover.join('; '));
}

// --------------- admonitions with `:class: dictionary` show a dictionary icon by their term

const DICTIONARY = '/math/';
// The icon before the embedded glossary term in the first `:class: dictionary` admonition;
// runs inside the browser. styles.css draws it as a CSS mask on the bold term's ::before,
// so it takes the term's colour.
const DICTIONARY_ICON = `(() => {
  const term = document.querySelector('.myst-admonition.dictionary dt > strong');
  if (!term) return null;
  const icon = getComputedStyle(term, '::before');
  return { mask: icon.maskImage || icon.webkitMaskImage, width: parseFloat(icon.width) || 0 };
})()`;

async function checkDictionaryIcon(mode, tab, report = record) {
  const state = await tab.goto(ORIGIN + DICTIONARY);
  const icon = await tab.eval(DICTIONARY_ICON);
  const problems = pageProblems(state, tab, '/math');
  if (!icon) problems.push('no admonition with :class: dictionary embedding a glossary term');
  else {
    if (!/^url\("data:image\/svg\+xml/.test(icon.mask || '')) problems.push(`icon mask is ${icon.mask}`);
    if (!(icon.width > 0)) problems.push('icon has no width');
  }
  report(`${mode}: ${DICTIONARY} dictionary admonition shows the dictionary icon by its term`, problems.length === 0, problems.join('; '));
}

// --------------------------------------------------------------------- main

async function main() {
  const modes = process.argv.slice(2).length ? process.argv.slice(2) : ['dev', 'serve'];
  const unknown = modes.filter((mode) => !['dev', 'serve'].includes(mode));
  if (unknown.length) throw new Error(`Unknown mode(s): ${unknown.join(' ')}. Use dev and/or serve.`);

  const busy = await busyPorts();
  if (busy.length) throw new Error(`Port(s) ${busy.join(', ')} in use. Stop make dev / make serve first.`);

  const browser = await launchBrowser();
  // One tab for the main checks, plus CHECK_TABS (default 6) more to click links in parallel.
  const extra = Math.max(1, Number(process.env.CHECK_TABS) || 6);
  const tabs = await Promise.all(Array.from({ length: 1 + extra }, () => Tab.open(browser.port)));
  const [tab] = tabs;
  console.log(`Using ${browser.name} (headless, throwaway profile, ${tabs.length} tabs)\n`);

  if (modes.includes('dev')) {
    console.log('--- make dev');
    const server = await startDev();
    const books = await checkPages('dev', tabs, async (t, report) => {
      for (const diagram of DIAGRAMS) await checkDiagram('dev', t, report, diagram);
      await checkDictionaryIcon('dev', t, report);
    });
    await checkLiveReload(tab, server, books);
    await stopAndCheckPorts(server, 'make dev');
    await checkSubset(tab, books);
  }
  if (modes.includes('serve')) {
    console.log('\n--- make serve');
    const server = await startServe();
    await checkPages('serve', tabs, async (t, report) => {
      for (const diagram of DIAGRAMS) await checkDiagram('serve', t, report, diagram);
      await checkDictionaryIcon('serve', t, report);
    });
    await stopAndCheckPorts(server, 'make serve');
  }
}

for (const signal of ['SIGINT', 'SIGTERM']) {
  process.on(signal, async () => {
    console.log('\nInterrupted; restoring files and stopping servers.');
    await runCleanups();
    process.exit(130);
  });
}

try {
  await main();
} catch (error) {
  record('check run', false, error.message);
} finally {
  await runCleanups();
}
const failed = results.filter((r) => !r.ok);
console.log(`\n${results.length - failed.length} passed, ${failed.length} failed`);
for (const r of failed) console.log(`  FAIL  ${r.name}${r.detail ? `  (${r.detail})` : ''}`);
process.exit(failed.length ? 1 : 0);
