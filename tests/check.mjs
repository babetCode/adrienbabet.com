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
//   - on /math/balance/: every widget draws from the real data in /data/balance/,
//     picking a person or a trim updates the other widgets, plots follow dark
//     mode, glossary links resolve, and in-page navigation remounts the widgets
//   - on /math/: the Mermaid diagram widget draws, opens fitted, zooms with its
//     buttons and Ctrl+scroll (not plain scroll), pans by dragging, refits, and
//     re-renders for dark mode without losing the view
//   - dev only: edits a page and styles.css and times the open tab's live
//     reload, checks only the edited book rebuilds, runs `make dev BOOKS=<one>`,
//     and checks Ctrl+C-style shutdown leaves nothing running
// A page fails if it shows an error, has no content, or any page, script,
// stylesheet, image or font fails to load, or the console logs an error.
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
    proc.kill();
    await Promise.race([new Promise((resolve) => proc.once('exit', resolve)), sleep(5000)]);
    await rm(profile, { recursive: true, force: true });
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
  static async open(port) {
    const target = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' })).json();
    const tab = new Tab(target.webSocketDebuggerUrl);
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
    return new Promise((resolve) => {
      this.pending.set(id, resolve);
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

async function checkPages(mode, tab) {
  const home = await tab.goto(`${ORIGIN}/`);
  record(`${mode}: / loads`, pageProblems(home, tab, '/').length === 0, pageProblems(home, tab, '/').join('; '));

  const navbar = await tab.eval(
    `[...new Set([...document.querySelectorAll('a[href^="${ORIGIN}/"]')].map((a) => new URL(a.href).pathname))].filter((p) => p !== '/')`,
  );
  const books = ['/', ...(navbar || [])];
  record(`${mode}: navbar lists the books`, books.length > 1, books.slice(1).join(' '));

  for (const book of books.slice(1)) {
    const state = await tab.goto(ORIGIN + book);
    const problems = pageProblems(state, tab, book);
    record(`${mode}: ${book} loads`, problems.length === 0, problems.join('; '));
  }

  for (const book of books) {
    const response = await fetch(ORIGIN + book);
    const cacheControl = response.headers.get('cache-control') || '';
    record(
      `${mode}: ${book} tells browsers to re-check it`,
      /no-cache|no-store/.test(cacheControl),
      `Cache-Control: ${cacheControl || 'not set'}`,
    );
  }

  // Every navbar link and the logo, from every book.
  for (const from of books) {
    await tab.goto(ORIGIN + from);
    const links = await tab.eval(`[...new Set([...document.querySelectorAll('a[href^="${ORIGIN}/"]')].map((a) => a.getAttribute('href')))]`);
    for (const href of links || []) {
      await tab.goto(ORIGIN + from);
      const result = await tab.click(href);
      const target = new URL(href).pathname;
      const problems = result.found ? pageProblems(result.state, tab, bookOf(target, books)) : ['link not found'];
      if (result.found && !result.settled) problems.push(`did not arrive at ${result.want} (at ${result.state?.path})`);
      record(`${mode}: from ${from} click navbar/logo link to ${target}`, problems.length === 0, problems.join('; '));
    }
  }

  // Every link to the book's own pages (sidebar and content), in every book.
  for (const book of books) {
    await tab.goto(ORIGIN + book);
    const links = await tab.eval(`[...new Set([...document.querySelectorAll('a[href^="/"]:not([href^="//"])')]
      .map((a) => a.getAttribute('href'))
      .filter((href) => !/[#?]|\\.[a-z0-9]+$/i.test(href) && !href.startsWith('/_')))]`);
    const own = (links || []).filter((href) => bookOf(href, books) === book && (href.replace(/\/$/, '') || '/') !== (book.replace(/\/$/, '') || '/'));
    for (const href of own) {
      await tab.goto(ORIGIN + book);
      const result = await tab.click(href);
      const problems = result.found ? pageProblems(result.state, tab, book) : ['link not found'];
      if (result.found && !result.settled) problems.push(`did not arrive at ${result.want} (at ${result.state?.path})`);
      const how = result.sameDocument ? 'in-page' : 'full load';
      record(`${mode}: in ${book} click ${href}`, problems.length === 0, problems.length ? problems.join('; ') : how);
    }
    if (own.length === 0) console.log(`      (${book} has no links to its own pages)`);
  }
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

// ------------------------------------------------ the balance page's widgets

const BALANCE = '/math/balance/';
const BALANCE_VIEWS = ['controls', 'statokinesigrams', 'timeseries', 'person-table', 'diffusion', 'spectrum', 'cohort-summary', 'cohort-areas', 'romberg', 'sex-table'];
const BALANCE_PLOTS = ['statokinesigrams', 'timeseries', 'diffusion', 'spectrum', 'cohort-areas', 'romberg'];

// Describes each balance widget (keyed by view name); runs inside the browser.
// `sig` is a cheap fingerprint of its canvases' pixels, to tell when a plot redraws.
const BALANCE_STATE = `(() => {
  const views = {};
  for (const host of document.querySelectorAll('.myst-anywidget')) {
    const root = host.shadowRoot && host.shadowRoot.querySelector('.bal');
    if (!root) continue;
    const name = [...root.classList].find((c) => c.startsWith('bal-')).slice(4);
    const canvases = [...root.querySelectorAll('canvas:not(.overlay)')].filter((c) => c.width && c.height);
    const pixels = canvases.map((c) => c.getContext('2d').getImageData(0, 0, c.width, c.height).data);
    views[name] = {
      canvases: canvases.length,
      drawn: pixels.filter((d) => d.some((v, i) => i % 4 === 3 && v)).length,
      sig: pixels.map((d) => { let h = 0; for (let i = 0; i < d.length; i += 97) h = (h * 31 + d[i]) | 0; return h; }).join(','),
      text: root.innerText,
    };
  }
  return views;
})()`;
const balanceReady = `(() => { const v = ${BALANCE_STATE};
  return ${JSON.stringify(BALANCE_VIEWS)}.every((n) => v[n])
    && ${JSON.stringify(BALANCE_PLOTS)}.every((n) => v[n].canvases && v[n].drawn === v[n].canvases)
    && /people/.test(v.controls.text) && !/Loading/.test(v.statokinesigrams.text + v.timeseries.text); })()`;
/** Run an action in the page's controls widget, e.g. pick a person: sets a <select> and fires change. */
const pickInControls = (selector, choose) => `(() => {
  for (const host of document.querySelectorAll('.myst-anywidget')) {
    const select = host.shadowRoot && host.shadowRoot.querySelector('.bal-controls ${selector}');
    if (!select) continue;
    const before = select.value;
    select.value = (${choose})(select);
    select.dispatchEvent(new Event('change'));
    return before !== select.value;
  }
  return false;
})()`;

async function checkBalance(mode, tab) {
  const name = `${mode}: ${BALANCE}`;
  const cohort = await fetch(`${ORIGIN}/data/balance/cohort-0.json`).catch(() => null);
  const cohortJson = cohort && cohort.ok ? await cohort.json().catch(() => null) : null;
  record(`${mode}: /data/balance/cohort-0.json serves the real dataset`, cohortJson?.trials?.length === 1930 && cohortJson?.subjects?.length === 163,
    cohortJson ? `${cohortJson.trials?.length} trials, ${cohortJson.subjects?.length} people` : `status ${cohort?.status ?? 'no response'}`);
  const person = await fetch(`${ORIGIN}/data/balance/people/1.json`).catch(() => null);
  record(`${mode}: /data/balance/people/1.json loads`, !!person?.ok && /json/.test(person.headers.get('content-type') || ''),
    `${person?.status ?? 'no response'} ${person?.headers.get('content-type') ?? ''}`);

  const state = await tab.goto(ORIGIN + BALANCE);
  const ready = await tab.waitFor(balanceReady, 30000);
  const views = (await tab.eval(BALANCE_STATE)) || {};
  const problems = pageProblems(state, tab, '/math');
  const missing = BALANCE_VIEWS.filter((v) => !views[v]);
  if (missing.length) problems.push(`missing widgets: ${missing.join(', ')}`);
  const blank = BALANCE_PLOTS.filter((v) => views[v] && !(views[v].canvases && views[v].drawn === views[v].canvases));
  if (blank.length) problems.push(`blank plots: ${blank.join(', ')}`);
  if (!ready && !problems.length) problems.push(`not ready: ${views.controls?.text.replace(/\s+/g, ' ').slice(0, 120)}`);
  record(`${name} draws all ${BALANCE_VIEWS.length} widgets`, ready && problems.length === 0, problems.join('; '));

  const controls = views.controls?.text || '';
  const text = `${await tab.eval('document.body.innerText')}\n${Object.values(views).map((v) => v.text).join('\n')}`;
  record(`${name} shows the real dataset, nothing simulated`, /163 people/.test(controls) && /1,930 trials/.test(controls) && !/simulat/i.test(text),
    controls.replace(/\s+/g, ' ').slice(0, 120));

  // One shared state: picking a person in the controls redraws the figures in other widgets.
  const before = views.statokinesigrams?.sig;
  const picked = await tab.eval(pickInControls('[data-subj]', '(s) => s.options[Math.min(5, s.options.length - 1)].value'));
  const followed = picked && (await tab.waitFor(`(() => { const v = ${BALANCE_STATE}; return v.statokinesigrams.sig !== ${JSON.stringify(before)} && ${balanceReady}; })()`, 15000));
  record(`${name} picking a person redraws the other widgets`, !!followed, picked ? '' : 'could not change the Person select');

  const summary = (await tab.eval(BALANCE_STATE))?.['cohort-summary']?.text;
  const trimmed = await tab.eval(pickInControls('[data-trim]', '() => "5"'));
  const retrimmed = trimmed && (await tab.waitFor(`(() => { const v = ${BALANCE_STATE}; return v['cohort-summary'].text !== ${JSON.stringify(summary)} && ${balanceReady}; })()`, 15000));
  record(`${name} discarding the first 5 s re-measures`, !!retrimmed, trimmed ? '' : 'could not change the Discard select');

  // Plots read their colours from styles.css, so toggling dark mode must redraw them.
  const light = (await tab.eval(BALANCE_STATE))?.['cohort-areas']?.sig;
  await tab.eval(`document.documentElement.classList.toggle('dark')`);
  const redrawn = await tab.waitFor(`(${BALANCE_STATE})['cohort-areas'].sig !== ${JSON.stringify(light)}`, 5000);
  await tab.eval(`document.documentElement.classList.toggle('dark')`);
  record(`${name} plots follow dark mode`, redrawn);

  // Every glossary term link on the page goes to a term defined on the glossary page.
  const terms = (await tab.eval(`[...new Set([...document.querySelectorAll('article a[href*="glossary"]')].map((a) => a.getAttribute('href')))]`)) || [];
  const anchors = [...new Set(terms.map((href) => href.split('#')[1]).filter(Boolean))];
  await tab.goto(`${ORIGIN}/math/glossary/`);
  const undefinedTerms = [];
  for (const id of anchors) if (!(await tab.eval(`!!document.getElementById(${JSON.stringify(id)})`))) undefinedTerms.push(id);
  record(`${name} glossary links all resolve`, anchors.length >= 10 && undefinedTerms.length === 0,
    undefinedTerms.length ? `undefined: ${undefinedTerms.join(', ')}` : `${anchors.length} terms linked`);

  // Leaving and coming back in-page (client-side navigation) remounts the widgets cleanly.
  await tab.goto(ORIGIN + BALANCE);
  await tab.waitFor(balanceReady, 30000);
  const away = await tab.click('/math/glossary');
  const back = await tab.click('/math/balance');
  const again = back.found && (await tab.waitFor(balanceReady, 30000));
  const navProblems = [...(away.found ? [] : ['no link to /math/glossary']), ...(back.found ? pageProblems(back.state, tab, '/math') : ['no link back to /math/balance'])];
  record(`${name} survives navigating away and back`, !!again && navProblems.length === 0, navProblems.join('; '));
}

// ------------------------------------- the math index's zoomable Mermaid diagram

const DIAGRAM = '/math/';
// Describes the Mermaid widget (static/widgets/mermaid/); runs inside the browser.
// `scale`, `x`, `y`: how the diagram is drawn on screen (screen px per diagram unit,
// and where its origin sits). `view`, `box`: the widget's viewport and the diagram's
// on-screen bounds. `theme`: a fingerprint of the SVG's styles, to tell a re-render.
const DIAGRAM_STATE = `(() => {
  const rect = (r) => ({ left: r.left, top: r.top, right: r.right, bottom: r.bottom, width: r.width, height: r.height });
  for (const host of document.querySelectorAll('.myst-anywidget')) {
    const root = host.shadowRoot && host.shadowRoot.querySelector('.mmd');
    if (!root) continue;
    const view = root.querySelector('.view'), svg = view.querySelector('svg'), g = svg && svg.querySelector(':scope > g');
    if (!g) return { text: root.innerText, nodes: 0 };
    const m = g.getScreenCTM(), style = svg.querySelector('style').textContent;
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

async function checkDiagram(mode, tab) {
  const name = `${mode}: ${DIAGRAM} diagram`;
  // Every node the source defines (lines like `  ID["label"]`) must be drawn.
  const expected = readFileSync(join(ROOT, 'static', 'data', 'reals', 'reals.mmd'), 'utf8').match(/^\s+[A-Z_]+[[({]/gm).length;
  const state = await tab.goto(ORIGIN + DIAGRAM);
  const drawn = await tab.waitFor(`(${DIAGRAM_STATE})?.nodes === ${expected}`, 30000);
  const s0 = (await tab.eval(DIAGRAM_STATE)) || {};
  const problems = pageProblems(state, tab, '/math');
  if (!drawn) problems.push(s0.text ? `${s0.nodes} of ${expected} nodes; widget shows: ${s0.text.replace(/\s+/g, ' ').slice(0, 120)}` : 'no diagram widget');
  else if (!['ℝ', '¬', '∧', '∃', '∈'].every((c) => s0.labels.includes(c))) problems.push('labels missing ℝ, ¬, ∧, ∃ or ∈');
  record(`${name} draws in a zoomable widget`, drawn && problems.length === 0, problems.length ? problems.join('; ') : `all ${s0.nodes} nodes`);
  if (!drawn) return;

  // It opens showing the whole diagram: inside the viewport and filling its width or height.
  const inside = s0.box.left >= s0.view.left - 2 && s0.box.right <= s0.view.right + 2 && s0.box.top >= s0.view.top - 2 && s0.box.bottom <= s0.view.bottom + 2;
  const fills = s0.box.width / s0.view.width > 0.9 || s0.box.height / s0.view.height > 0.9;
  record(`${name} opens fitted to its viewport`, inside && fills,
    `diagram ${Math.round(s0.box.width)}×${Math.round(s0.box.height)} in ${Math.round(s0.view.width)}×${Math.round(s0.view.height)}`);

  const now = async () => (await sleep(150), (await tab.eval(DIAGRAM_STATE)) || {});
  const cx = (s0.view.left + s0.view.right) / 2, cy = (s0.view.top + s0.view.bottom) / 2;
  const mouse = (params) => tab.send('Input.dispatchMouseEvent', { x: cx, y: cy, ...params });

  await tab.eval(diagramButton('in'));
  const zoomed = await now();
  record(`${name} + zooms in`, zoomed.scale > s0.scale * 1.2, `scale ${s0.scale.toFixed(3)} → ${zoomed.scale?.toFixed(3)}`);

  // A plain wheel scrolls the page past the diagram; Ctrl+wheel (and trackpad pinch, which browsers send as Ctrl+wheel) zooms.
  await mouse({ type: 'mouseWheel', deltaX: 0, deltaY: -200 });
  const wheeled = await now();
  record(`${name} plain scrolling doesn't zoom`, Math.abs(wheeled.scale - zoomed.scale) < 1e-6, `scale ${zoomed.scale.toFixed(3)} → ${wheeled.scale?.toFixed(3)}`);
  await mouse({ type: 'mouseWheel', deltaX: 0, deltaY: -200, modifiers: 2 });
  const pinched = await now();
  record(`${name} Ctrl+scroll / pinch zooms`, pinched.scale > wheeled.scale * 1.05, `scale ${wheeled.scale.toFixed(3)} → ${pinched.scale?.toFixed(3)}`);

  await mouse({ type: 'mouseMoved' });
  await mouse({ type: 'mousePressed', button: 'left', buttons: 1, clickCount: 1 });
  for (let i = 1; i <= 4; i++) await mouse({ type: 'mouseMoved', button: 'left', buttons: 1, x: cx + 30 * i, y: cy + 20 * i });
  await mouse({ type: 'mouseReleased', button: 'left', buttons: 0, clickCount: 1, x: cx + 120, y: cy + 80 });
  const dragged = await now();
  const moved = [dragged.x - pinched.x, dragged.y - pinched.y];
  record(`${name} dragging pans`, Math.abs(moved[0] - 120) < 5 && Math.abs(moved[1] - 80) < 5, `moved ${moved.map(Math.round).join(', ')} for a 120, 80 drag`);

  // Labels must get readable: zooming in all the way reaches at least the diagram's natural size.
  for (let i = 0; i < 20; i++) await tab.eval(diagramButton('in'));
  const max = await now();
  record(`${name} zooms in to full-size labels`, max.scale >= 1, `max scale ${max.scale?.toFixed(2)}, fitted ${s0.scale.toFixed(3)}`);

  await tab.eval(diagramButton('fit'));
  const refit = await now();
  record(`${name} Fit shows the whole diagram again`, Math.abs(refit.scale / s0.scale - 1) < 0.01 && Math.abs(refit.x - s0.x) < 2 && Math.abs(refit.y - s0.y) < 2,
    `scale ${refit.scale?.toFixed(3)} vs ${s0.scale.toFixed(3)}`);

  // Dark mode re-renders the diagram in Mermaid's dark theme, keeping the reader's zoom and position.
  await tab.eval(diagramButton('in'));
  const before = await now();
  await tab.eval(`document.documentElement.classList.toggle('dark')`);
  const rethemed = await tab.waitFor(`(() => { const s = ${DIAGRAM_STATE}; return s && s.nodes === ${expected} && s.theme !== ${before.theme}; })()`, 10000);
  const dark = await now();
  await tab.eval(`document.documentElement.classList.toggle('dark')`);
  await tab.waitFor(`(${DIAGRAM_STATE})?.theme === ${before.theme}`, 10000);
  record(`${name} follows dark mode and keeps the view`, rethemed && Math.abs(dark.scale / before.scale - 1) < 0.01 && Math.abs(dark.x - before.x) < 2,
    rethemed ? `scale ${before.scale.toFixed(3)} → ${dark.scale?.toFixed(3)}` : 'never re-rendered');
  const leftover = [...tab.problems];
  record(`${name} logs no errors`, leftover.length === 0, leftover.join('; '));
}

// --------------------------------------------------------------------- main

async function main() {
  const modes = process.argv.slice(2).length ? process.argv.slice(2) : ['dev', 'serve'];
  const unknown = modes.filter((mode) => !['dev', 'serve'].includes(mode));
  if (unknown.length) throw new Error(`Unknown mode(s): ${unknown.join(' ')}. Use dev and/or serve.`);

  const busy = await busyPorts();
  if (busy.length) throw new Error(`Port(s) ${busy.join(', ')} in use. Stop make dev / make serve first.`);

  const browser = await launchBrowser();
  console.log(`Using ${browser.name} (headless, throwaway profile)\n`);
  const tab = await Tab.open(browser.port);

  if (modes.includes('dev')) {
    console.log('--- make dev');
    const server = await startDev();
    const books = await checkPages('dev', tab);
    await checkBalance('dev', tab);
    await checkDiagram('dev', tab);
    await checkLiveReload(tab, server, books);
    await stopAndCheckPorts(server, 'make dev');
    await checkSubset(tab, books);
  }
  if (modes.includes('serve')) {
    console.log('\n--- make serve');
    const server = await startServe();
    await checkPages('serve', tab);
    await checkBalance('serve', tab);
    await checkDiagram('serve', tab);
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
