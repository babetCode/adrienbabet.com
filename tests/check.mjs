#!/usr/bin/env node
// End-to-end checks for `make dev` and `make serve`, run in a real (headless) browser.
//
//   node tests/check.mjs          # check both (this is what `make check` runs)
//   node tests/check.mjs dev      # only `make dev`
//   node tests/check.mjs serve    # only `make serve`
//   node tests/check.mjs files    # only the checks of files below, in seconds: no servers
//
// First it checks the source files: the rules in STYLEGUIDE.md that a script can see, and the
// two MyST plugins, each on a throwaway project. Then, for each mode, it starts the real make
// target and
//   - loads every book, and clicks every navbar link and every link to a book's own pages
//   - surveys every page it finds for content with checks of its own (diagrams, dictionary
//     admonitions, links), and checks it wherever it is, so moving, renaming or adding pages
//     needs no change here
//   - dev only: times live reload, and runs `make dev BOOKS=<one>`
//   - serve only: checks that URLs published before a move still lead to a page
//   - tries the Sensor Logger demo, with its simulated phone and with a stand-in for a real one
//   - tries the phonetics demo: types, plays, picks a sound and changes it
//   - checks Ctrl+C-style shutdown leaves nothing running
// The comment above each check says what it requires and why.
//
// A page fails if it shows an error, has no content, or any page, script,
// stylesheet, image or font fails to load, or the console logs an error.
// The link clicks run in several tabs at once (CHECK_TABS, default 6), alongside
// the content checks in a tab of their own.
//
// Needs ports 8000, 3000-3004 and 3100-3104 free (stop `make dev`/`make serve`
// first) and a Chromium-based browser: Chrome, Chromium, Brave or Edge, or set
// CHROME_PATH. Any edited files are restored, even if a check fails.
// Exits with status 1 if any check fails.

import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, readFileSync, symlinkSync, writeFileSync } from 'node:fs';
import { mkdtemp, rm } from 'node:fs/promises';
import { get } from 'node:http';
import { connect } from 'node:net';
import { tmpdir } from 'node:os';
import { basename, dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gunzipSync } from 'node:zlib';
import { stamp, stampOf } from '../static/widgets/mermaid/mermaid.mjs';
import { Engine } from '../demos/sensor_logger_demo/engine.mjs';
import { FILTERS } from '../demos/sensor_logger_demo/filters.mjs';
import { SampleStream } from '../demos/sensor_logger_demo/sandbox-phone.mjs';
import { SimulatedPhone } from '../demos/sensor_logger_demo/simulated-phone.mjs';
import { ARTICULATORS, Engine as Chimera, Voice } from '../demos/chimera_voice_demo/engine.mjs';
import * as phonetics from '../demos/chimera_voice_demo/phonetics.mjs';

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
// A page that runs a script longer than this is frozen: it can't scroll or follow a link.
const LONG_TASK_LIMIT_MS = 500;
// Records the main thread's long tasks (over 50 ms) in window.__longTasks, from the very
// start of every page the tabs load.
const WATCH_LONG_TASKS = `window.__longTasks = [];
new PerformanceObserver((list) => { for (const e of list.getEntries()) window.__longTasks.push({ start: e.startTime, duration: e.duration }); })
  .observe({ type: 'longtask', buffered: true });`;

// CHECK_ALL=1 prints every problem a check finds, not only the first few.
const cap = (list, n, sep = '; ') => (process.env.CHECK_ALL || list.length <= n ? list.join(sep) : `${list.slice(0, n).join(sep)}${sep}and ${list.length - n} more`);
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

/** fetch() for one of the site's pages or files. Node 24's own can crash (`assert(!this.paused)`)
 *  on a big compressed page that ends when the server closes the connection, as in `make dev`. */
async function fetchPage(path) {
  const reply = await new Promise((resolve, reject) => { get(ORIGIN + path, resolve).on('error', reject); });
  const body = Buffer.concat(await reply.toArray());
  const { location } = reply.headers;
  if (location) return fetchPage(location.replace(ORIGIN, ''));
  return new Response(body, { status: reply.statusCode, headers: reply.headers });
}

async function startServe() {
  const server = startMake(['serve']);
  cleanups.push(server.stop);
  const ready = await Promise.race([
    waitUntil(async () => (await fetchPage('/').catch(() => null))?.ok, 240000, 250),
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
      '--enable-unsafe-swiftshader', // WebGL in software, for the sensor demo on a computer without a GPU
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
    await tab.send('Page.addScriptToEvaluateOnNewDocument', { source: WATCH_LONG_TASKS });
    await tab.prefer('light'); // whatever this computer is set to, so every run starts the same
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

  /** Make pages see this system colour scheme, 'light' or 'dark'. */
  prefer(scheme) {
    return this.send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: scheme }] });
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
 * book's own pages, spread over `tabs`. `alongside(tab, record, { pages, books })` runs
 * meanwhile in a tab of its own, given every page found (each book and the pages its
 * links lead to); its results are printed after the clicks'.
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
  const demos = await openDemos(tab, '/');
  const books = [...new Set(['/', ...linksIn.get('/').navbar.map((href) => new URL(href).pathname), ...demos.map((page) => `/${page.split('/')[1]}/`)])];
  record(`${mode}: navbar lists the books`, books.length > 1, books.slice(1).join(' '));
  const loaded = await onTabs(tabs, books.slice(1), load);
  books.slice(1).forEach((book, i) => recordLoad(book, loaded[i]));

  const responses = await Promise.all(books.map(fetchPage));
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

  const pages = [...new Set([...books, ...clicks.filter((c) => c.how).map((c) => c.href)])];
  const beside = recordLater(), outcomes = new Map();
  const follow = (some) => onTabs(clickTabs, some, async (t, click) => {
    await t.goto(ORIGIN + click.from);
    const result = await t.click(click.href);
    const problems = result.found ? pageProblems(result.state, t, click.base) : ['link not found'];
    if (result.found && !result.settled) problems.push(`did not arrive at ${result.want} (at ${result.state?.path})`);
    outcomes.set(click, { problems, how: result.sameDocument ? 'in-page' : 'full load' });
  });
  // A demo that draws in 3D keeps most of the CPU busy, because a headless browser has no graphics
  // card. So the demos wait until nothing else is timed, and aren't left open.
  const toDemo = ({ href }) => /^\/demos\/./.test(new URL(href, ORIGIN).pathname);
  await Promise.all([
    follow(clicks.filter((click) => !toDemo(click))),
    alongside ? alongside(tab, beside.record, { pages, books }) : null,
  ]);
  await follow(clicks.filter(toDemo));
  await Promise.all(clickTabs.map((t) => t.goto('about:blank')));
  for (const click of clicks) {
    const { problems, how } = outcomes.get(click);
    record(click.name, problems.length === 0, problems.length ? problems.join('; ') : click.how ? how : '');
  }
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
  // The page's source: the .md file in the book's folder whose name MyST turns into the
  // page's slug. If none matches, edit the book's own index.md and watch the book's page.
  const slug = page.replace(/\/$/, '').split('/').pop();
  const slugOf = (file) => file.replace(/\.md$/, '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
  const files = readdirSync(join(ROOT, 'sites', name), { recursive: true }).filter((f) => f.endsWith('.md') && !f.startsWith('_build'));
  const match = page.replace(/\/$/, '') !== book.replace(/\/$/, '') && files.find((f) => slugOf(basename(f)) === slug);
  const source = join(ROOT, 'sites', name, match || 'index.md');
  const open = match ? page : book;
  if (!existsSync(source)) {
    record('dev: page edit live-reloads', false, `could not find the source file for ${open}`);
    return;
  }

  await tab.goto(ORIGIN + open);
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

  // MyST itself skips changes to this included file, so dev.py reloads every book for it.
  // That rebuilds in full, so this only requires the change to show, not to be instant.
  await tab.goto(`${ORIGIN}${book}glossary`);
  const term = `site-check-glossary-${Date.now()}`;
  const glossary = await timeLiveEdit(
    tab,
    join(ROOT, 'shared', 'glossary.md'),
    `\n\n${term}\n`,
    `document.body.innerText.includes(${JSON.stringify(term)})`,
  );
  record(
    `dev: editing shared/glossary.md updates the open ${book}glossary tab`,
    glossary.shown,
    glossary.shown ? `${glossary.elapsed} ms` : 'change never appeared',
  );
}

// MyST 1.15 re-runs its widget-asset transform when every page rebuilds (a styles.css edit
// touches shared/site-url.yml) and then can't find the already-hashed "/mermaid-<hash>.mjs".
// dev.py hides that warning, but not real ones. Runs after checkLiveReload's styles.css edit.
function checkWidgetWarnings(server) {
  const lines = server.lines.filter((line) => line.includes('Cannot find asset for'));
  record('dev: rebuilding every page prints no "Cannot find asset" warning for a widget', lines.length === 0, lines[0] || '');
}

async function checkSubset(tab, books) {
  const book = books.find((b) => b !== '/').replaceAll('/', '');
  const other = books.find((b) => b !== '/' && b.replaceAll('/', '') !== book);
  const server = await startDev(book);

  const root = await fetch(`${ORIGIN}/`, { redirect: 'manual' });
  record(`dev BOOKS=${book}: / redirects to /${book}/`, root.status === 302 && root.headers.get('location') === `/${book}/`, `${root.status} → ${root.headers.get('location')}`);

  if (other) {
    const response = await fetchPage(other);
    const text = await response.text();
    record(`dev BOOKS=${book}: ${other} explains how to start it`, response.status === 503 && text.includes('make dev BOOKS='), `${response.status}: ${text.slice(0, 80)}`);
  }

  const state = await tab.goto(`${ORIGIN}/${book}/`);
  const problems = pageProblems(state, tab, `/${book}`);
  record(`dev BOOKS=${book}: /${book}/ loads without home running`, problems.length === 0, problems.join('; '));
  await stopAndCheckPorts(server, `make dev BOOKS=${book}`);
}

// ---------------------------------------------- content found on any page, and its checks

// What a page holds that has checks of its own; runs inside the browser. `widgets` and
// `rendered`: anywidgets on the page, and how many have drawn something. `diagrams`: the
// .mmd source of each Mermaid widget (static/widgets/mermaid/), in page order.
// `dictionary`: admonitions with `:class: dictionary` or `:class: primitive`.
const SURVEY = `(() => {
  const hosts = [...document.querySelectorAll('.myst-anywidget')];
  return {
    widgets: hosts.length,
    rendered: hosts.filter((h) => h.shadowRoot && h.shadowRoot.childElementCount).length,
    diagrams: hosts.map((h) => h.shadowRoot && h.shadowRoot.querySelector('.mmd')).filter(Boolean).map((r) => r.dataset.src),
    dictionary: document.querySelectorAll('.myst-admonition:is(.dictionary, .primitive)').length,
  };
})()`;

// The books the navbar marks as current, by path; runs inside the browser. `top`: links in
// the navbar across the top (wide screens), underlined. `drawer`: the same links in the
// sidebar drawer (narrow screens), bold.
const NAV_MARKED = `(() => {
  const marked = (selector, test) => [...document.querySelectorAll(selector)]
    .filter((a) => a.href.startsWith(${JSON.stringify(ORIGIN + '/')}) && test(getComputedStyle(a)))
    .map((a) => new URL(a.href).pathname);
  // The demos book is a dropdown: its name isn't a link to the book.
  const demos = (selector, test) => [...document.querySelectorAll(selector)].filter((e) => test(getComputedStyle(e))).map(() => '/demos/');
  const underlined = (s) => s.borderBottomStyle !== 'none' && parseFloat(s.borderBottomWidth) > 0, bold = (s) => Number(s.fontWeight) >= 700;
  return {
    top: [...marked('.myst-top-nav-item a', underlined), ...demos('.myst-top-nav-dropdown button', underlined)],
    drawer: [...marked('a.myst-primary-sidebar-item-short', bold), ...demos('.myst-primary-sidebar-item-title', bold)],
  };
})()`;

// ------------------------------------------------------------ the "Demos" dropdown

const DEMO_ITEMS = `[...document.querySelectorAll('.myst-top-nav-dropdown-item')]`;
async function press(tab, key, code) {
  for (const type of ['keyDown', 'keyUp']) await tab.send('Input.dispatchKeyEvent', { type, key, code: key, windowsVirtualKeyCode: code });
}

/** Open the navbar's "Demos" dropdown, on `page` if given; returns the paths it lists. */
async function openDemos(tab, page) {
  if (page) await tab.goto(ORIGIN + page);
  await tab.eval(`document.querySelector('.myst-top-nav-dropdown button')?.focus()`);
  await press(tab, 'ArrowDown', 40);
  await tab.waitFor(`${DEMO_ITEMS}.length > 0`, 3000);
  return (await tab.eval(`${DEMO_ITEMS}.map((a) => new URL(a.href).pathname)`)) || [];
}

/** The navbar's "Demos" dropdown must list every page of the demos book and lead to it from
 *  any book, and show which item the arrow keys are on. On a phone, where the navbar is a list
 *  in the sidebar drawer, a tap on the word "Demos" must open its list, not reload the page.
 *  The demos must be in their own book's sidebar and on its landing page, and not in home's
 *  sidebar. */
async function checkDemosMenu(mode, tab, report, { books }) {
  const demos = bookPages().filter((page) => bookOf_(page) === 'demos').map(urlOf).filter((url) => url !== '/demos').map((url) => `${url}/`);
  const problems = [];
  const from = books.find((book) => book !== '/');
  const listed = await openDemos(tab, from);
  for (const demo of demos) if (!listed.includes(demo)) problems.push(`${demo} is not listed`);
  for (const page of listed) {
    await openDemos(tab, from);
    const result = await tab.click(ORIGIN + page);
    if (!result.found || !result.settled) problems.push(`${page} ${result.found ? `led to ${result.state?.path}` : 'has no link'}`);
    else problems.push(...pageProblems(result.state, tab, '/demos/').map((problem) => `${page}: ${problem}`));
  }
  await openDemos(tab, '/');
  await press(tab, 'ArrowDown', 40);
  await sleep(100);
  const shades = (await tab.eval(`${DEMO_ITEMS}.map((a) => getComputedStyle(a).backgroundColor)`)) || [];
  if (new Set(shades).size !== 2) problems.push('the item the arrow keys are on looks like the others');
  report(`${mode}: the navbar's Demos dropdown leads to every demo`, listed.length > 0 && !problems.length, cap(problems, 4) || listed.join(' '));

  const linksOn = async (page, part) => {
    await tab.goto(ORIGIN + page);
    return (await tab.eval(`[...document.querySelectorAll('${part} a')].map((a) => new URL(a.href).pathname.replace(/\\/$/, '') || '/')`)) || [];
  };
  const post = bookPages().filter((page) => bookOf_(page) === 'home').map(urlOf).find((url) => url !== '/');
  const home = await linksOn(post, '.myst-toc'), own = await linksOn('/demos/', '.myst-toc'), landing = await linksOn('/demos/', 'article li');
  const strays = home.filter((path) => /demo/.test(path));
  const absent = demos.filter((demo) => ![own, landing].every((links) => links.includes(demo.replace(/\/$/, ''))));
  report(`${mode}: the demos are in their own sidebar and landing page, not in home's sidebar`, home.length > 0 && !strays.length && !absent.length,
    !home.length ? `${post} has no sidebar` : [...strays.map((path) => `home lists ${path}`), ...absent.map((path) => `/demos/ does not list ${path}`)].join('; '));

  await tab.send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
  try {
    await tab.goto(ORIGIN + '/');
    await tab.eval(`window.samePage = true; document.querySelector('.myst-top-nav-menu-button')?.click()`);
    const word = `[...document.querySelectorAll('.myst-primary-sidebar-item-title')].find((a) => a.textContent === 'Demos')`;
    await tab.waitFor(`${word}?.getBoundingClientRect().left >= 0`, 3000);
    const at = await tab.eval(`(() => { const r = ${word}?.getBoundingClientRect(); return r && { x: r.left + 20, y: r.top + r.height / 2 }; })()`);
    for (const type of at ? ['mousePressed', 'mouseReleased'] : []) await tab.send('Input.dispatchMouseEvent', { type, ...at, button: 'left', clickCount: 1 });
    await sleep(1000); // long enough for a reload to begin
    const shown = await tab.eval(`window.samePage === true && [...document.querySelectorAll('.myst-primary-sidebar-item-link')].filter((a) => a.getBoundingClientRect().height > 0).length`);
    report(`${mode}: tapping Demos in the menu on a phone lists the demos`, shown === listed.length && shown > 0,
      at ? shown === false ? 'it reloaded the page' : `${shown} of ${listed.length} shown` : 'no Demos in the menu');
  } finally {
    await tab.send('Emulation.clearDeviceMetricsOverride');
  }
}

// ------------------------------------------------------------ search box

// The navbar's search button is the page's colour at rest, and it and the open search field
// take the theme's darker colour when focused, light and dark. Chrome's own focus outline (`auto`) has round corners
// whatever border-radius says, so the field's has to be another style.
async function checkSearchBox(mode, tab, report, { page }) {
  await tab.goto(ORIGIN + page);
  const problems = [];
  const opened = await tab.waitFor(`(() => {
    if (document.querySelector('.myst-search-input')) return true;
    document.querySelector('.myst-search-bar')?.click();
    return false;
  })()`, 15000);
  if (!opened) problems.push('the search box did not open');
  for (const theme of opened ? ['light', 'dark'] : []) {
    const got = await tab.eval(`(() => {
      document.documentElement.classList.toggle('dark', ${theme === 'dark'});
      const style = (selector) => getComputedStyle(document.querySelector(selector));
      document.activeElement.blur();
      const got = { page: style('body').backgroundColor, resting: style('.myst-search-bar').backgroundColor };
      document.querySelector('.myst-search-bar').focus();
      // The open dialog can keep focus to itself, which leaves the button unfocused.
      got.bar = document.activeElement.matches('.myst-search-bar') ? style('.myst-search-bar').backgroundColor : null;
      document.querySelector('.myst-search-input').focus();
      return { ...got, field: style('.myst-search-input').backgroundColor, outline: style('.myst-search-input').outlineStyle };
    })()`);
    if (got.resting !== got.page) problems.push(`${theme}: the bar is ${got.resting}, page is ${got.page}`);
    for (const part of ['bar', 'field']) if (got[part] === got.page) problems.push(`${theme}: the focused ${part} is not darker than the page`);
    if (got.outline === 'auto') problems.push(`${theme}: the field has the browser's rounded focus outline`);
  }
  await tab.eval(`document.documentElement.classList.remove('dark')`);
  report(`${mode}: the search box is the page's colour, darker when focused, with square corners`, !problems.length, problems.join('; '));
}

/** Visit every page, find what's on it, and check each thing wherever it turns up. */
async function checkContent(mode, tab, report, { pages, books }) {
  const found = { diagrams: 0, dictionary: 0 };
  const navProblems = [];
  // Links to a page's label (`[](#page-…)`) must lead to that page.
  const labelLinks = pageLabelLinks();
  const labelProblems = [];
  let labelLinksSeen = 0;
  for (const page of pages) {
    const state = await tab.goto(ORIGIN + page);
    const linked = labelLinks.get(page.replace(/\/$/, '') || '/') || [];
    if (linked.length) {
      const hrefs = ((await tab.eval(`[...document.querySelectorAll('article a[href]')].map((a) => a.getAttribute('href'))`)) || [])
        .map((h) => h.replace(/[?#].*$/, '').replace(/\/$/, '') || '/');
      for (const url of linked) if (!hrefs.includes(url)) labelProblems.push(`${page} has no link to ${url}`);
      labelLinksSeen += linked.length;
    }
    const base = bookOf(page.replace(/\/$/, ''), books);
    // The navbar marks the book the page is in, and nothing on home, which isn't in it.
    const nav = (await tab.eval(NAV_MARKED)) || { top: ['?'], drawer: ['?'] };
    const want = JSON.stringify(base === '/' ? [] : [base]);
    for (const [where, got] of Object.entries(nav)) {
      if (JSON.stringify(got) !== want) navProblems.push(`${page} ${where} marks ${got.join(', ') || 'nothing'}`);
    }
    // Widgets draw after the page hydrates: give them a moment before surveying.
    const ready = await tab.waitFor(`(() => { const s = ${SURVEY}; return s.rendered === s.widgets; })()`, 10000);
    const survey = (await tab.eval(SURVEY)) || { widgets: 0, rendered: 0, diagrams: [], dictionary: 0 };
    if (!ready) report(`${mode}: ${page} widgets draw`, false, `${survey.rendered} of ${survey.widgets} drew anything`);
    if (!state) continue;
    for (const [index, src] of survey.diagrams.entries()) {
      // Every diagram uses the same widget, so its controls are checked on the first one only.
      await checkDiagram(mode, tab, report, { page, base, index, src, withControls: !found.diagrams });
      found.diagrams++;
    }
    if (survey.dictionary) {
      await checkDictionaryIcons(mode, tab, report, { page, base });
      found.dictionary += survey.dictionary;
    }
  }
  await checkSearchBox(mode, tab, report, { page: pages[0] });
  await checkDemosMenu(mode, tab, report, { books });
  await checkTermLinks(mode, tab, report);
  await checkPreviewDropdown(mode, tab, report);
  report(`${mode}: links to page labels lead to those pages`, labelLinksSeen > 0 && labelProblems.length === 0,
    cap(labelProblems, 8) || `${labelLinksSeen} links`);
  report(`${mode}: the navbar marks the book each page is in`, navProblems.length === 0,
    cap(navProblems, 8) || `${pages.length} pages`);
  if (!found.diagrams) console.log(`      (${mode}: no page has a Mermaid diagram; its checks didn't run)`);
  if (!found.dictionary) console.log(`      (${mode}: no page has a dictionary admonition; its check didn't run)`);
}

// ------------------------------------------------------------ zoomable Mermaid diagrams

// The `index`th Mermaid widget's host on the page; an expression for the browser.
const MMD_HOST = (index) => `[...document.querySelectorAll('.myst-anywidget')].filter((h) => h.shadowRoot && h.shadowRoot.querySelector('.mmd'))[${index}]`;
// Describes a Mermaid widget (static/widgets/mermaid/); runs inside the browser.
// `ids`: the source ids of the nodes drawn. `scale`, `x`, `y`: how the diagram is drawn on
// screen (screen px per diagram unit, and where its origin sits in the widget's viewport,
// so scrolling the page doesn't move it). `view`, `box`: the
// widget's viewport and the diagram's on-screen bounds. `theme`: a fingerprint of the SVG's
// styles, to tell the themes apart (minus the SVG's id, which Mermaid puts in every rule
// and changes on each render). `prerendered`: whether it shows the .svg `make diagrams`
// wrote rather than laying the diagram out itself. `visible`: false while the widget
// hides it to recolour it.
const diagramState = (index) => `(() => {
  const rect = (r) => ({ left: r.left, top: r.top, right: r.right, bottom: r.bottom, width: r.width, height: r.height });
  const host = ${MMD_HOST(index)};
  if (!host) return null;
  const root = host.shadowRoot.querySelector('.mmd');
  const view = root.querySelector('.view'), svg = view.querySelector('svg'), g = svg && svg.querySelector(':scope > g');
  if (!g) return { text: root.innerText, nodes: 0, ids: [] };
  const m = g.getScreenCTM(), v = view.getBoundingClientRect(), style = svg.querySelector('style').textContent.split('#' + svg.id).join('');
  let theme = 0; for (let i = 0; i < style.length; i++) theme = (theme * 31 + style.charCodeAt(i)) | 0;
  const ids = [...svg.querySelectorAll('g.node')].map((n) => (n.id.match(/flowchart-(.+)-\\d+$/) || [])[1]);
  return {
    nodes: ids.length, ids,
    scale: m.a, x: m.e - v.left, y: m.f - v.top, view: rect(v), box: rect(g.getBoundingClientRect()),
    theme, text: root.innerText,
    prerendered: root.dataset.prerendered === 'true', visible: getComputedStyle(svg).visibility !== 'hidden',
  };
})()`;
/** Click a toolbar button of the `index`th diagram widget by its data-act. */
const diagramButton = (act, index) => `(() => {
  const host = ${MMD_HOST(index)};
  const button = host && host.shadowRoot.querySelector('.mmd [data-act="${act}"]');
  return button ? (button.click(), true) : false;
})()`;

/** Each node's label lines in a diagram's .mmd source, by node id, as Mermaid shows them. */
function sourceLines(text) {
  const lines = {};
  for (const [, id, label] of text.matchAll(/^\s+([A-Za-z_]\w*)\s*(?:\(\(|\(\[|\[\/|\{\{|\[|\()"(.*)"/gm)) {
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
const diagramLayout = (lines, index) => `(() => {
  const LINES = ${JSON.stringify(lines)};
  const host = ${MMD_HOST(index)};
  {
    const svg = host && host.shadowRoot.querySelector('.mmd svg');
    if (!svg) return null;
    const scale = svg.querySelector(':scope > g').getScreenCTM().a;
    const box = (el) => el.getBoundingClientRect();
    const ctx = document.createElement('canvas').getContext('2d');
    const nodes = [...svg.querySelectorAll('g.node')].map((node) => ({ node, id: node.id.match(/flowchart-(.+)-\\d+$/)?.[1] }));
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
      // A node's shape, not the whole node: once the diagram is fitted, its text is set far
      // below 1px, and the browser measures such text up to a pixel off, past its shape.
      const covers = nodes.filter(({ node }) => {
        const b = box(node.querySelector('.label-container') || node);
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
})()`;

/**
 * Check the `index`th Mermaid widget on `page` against `src`, the .mmd file it loads
 * (fetched from the server, so it's whatever the page really shows). `withControls`: also
 * check the widget's controls and dark mode, which don't depend on the diagram.
 */
async function checkDiagram(mode, tab, report, { page, base, index, src, withControls }) {
  const name = `${mode}: ${page} diagram ${src.split('/').pop()}`;
  const response = await fetchPage(src).catch(() => null);
  if (!response?.ok) return report(`${name} draws in a zoomable widget`, false, `${src}: ${response ? response.status : 'no response'}`);
  // Every node the source defines (lines like `  ID["label"]`) must be drawn.
  const text = await response.text();
  const lines = sourceLines(text);
  const expected = Object.keys(lines);
  const state = await tab.goto(ORIGIN + page);
  const drawn = await tab.waitFor(`(${diagramState(index)})?.nodes === ${expected.length}`, 30000);
  // Every task the main thread ran from navigation until the nodes appeared, including the
  // one that drew them (the check above can only run once that one has finished).
  const tasks = (await tab.eval('window.__longTasks')) || [];
  // Centre it in the window, so the mouse checks below reach it wherever it is on the page.
  const centre = async () => (await tab.eval(`${MMD_HOST(index)}?.scrollIntoView({ block: 'center' })`), await sleep(150));
  await centre();
  const s0 = (await tab.eval(diagramState(index))) || { ids: [] };
  const problems = pageProblems(state, tab, base);
  const missing = expected.filter((id) => !s0.ids.includes(id));
  if (!drawn) problems.push(s0.text ? `${s0.nodes} of ${expected.length} nodes; widget shows: ${s0.text.replace(/\s+/g, ' ').slice(0, 120)}` : 'no diagram widget');
  else if (missing.length) problems.push(`nodes missing: ${cap(missing, 8, ', ')}`);
  report(`${name} draws in a zoomable widget`, drawn && problems.length === 0, problems.length ? problems.join('; ') : `all ${s0.nodes} nodes`);

  // The page can still scroll and follow links while the diagram loads: no script runs long.
  const longest = tasks.reduce((most, t) => (t.duration > most.duration ? t : most), { start: 0, duration: 0 });
  report(`${name} page stays responsive while it loads`, drawn && longest.duration <= LONG_TASK_LIMIT_MS,
    `longest main-thread task ${Math.round(longest.duration)} ms${longest.duration ? ` at ${(longest.start / 1000).toFixed(1)} s` : ''}`
    + `${longest.duration > LONG_TASK_LIMIT_MS ? ` (limit ${LONG_TASK_LIMIT_MS} ms)` : ''}`);
  // That's because `make diagrams` laid it out ahead of time, into a .svg stamped for this .mmd.
  const svgSrc = src.replace(/\.mmd$/, '.svg');
  const svgResponse = await fetchPage(svgSrc).catch(() => null);
  const svgStamp = svgResponse?.ok ? stampOf(await svgResponse.text()) : undefined;
  const wantStamp = await stamp(text);
  report(`${name} prerendered SVG is up to date`, svgStamp === wantStamp,
    svgStamp === wantStamp ? svgSrc
      : `${svgSrc} ${svgStamp === undefined ? `is missing (${svgResponse ? svgResponse.status : 'no response'})`
        : `is stamped ${svgStamp}, not ${wantStamp}`}: run \`make diagrams\` and commit the .svg`);
  report(`${name} shows the prerendered SVG`, drawn && s0.prerendered === true, s0.prerendered ? '' : 'it laid the diagram out in the browser instead');
  if (!drawn) return;

  // Labels aren't wrapped or cut off: every node is as wide as its longest source line.
  const layout = (await tab.eval(diagramLayout(lines, index))) || { narrow: ['no layout'], titles: [] };
  report(`${name} nodes are wide enough for their label lines`, layout.narrow.length === 0,
    layout.narrow.length ? `too narrow: ${cap(layout.narrow, 8, ', ')}` : `all ${s0.nodes} nodes`);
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

  const controls = { name, page, base, index, count: expected.length };
  const darkTheme = withControls && await checkDiagramControls(tab, report, { ...controls, s0, centre });

  // Labels must get readable: zooming in all the way reaches at least the diagram's natural size.
  for (let i = 0; i < 20; i++) await tab.eval(diagramButton('in', index));
  await sleep(150);
  const max = (await tab.eval(diagramState(index))) || {};
  report(`${name} zooms in to full-size labels`, max.scale >= 1, `max scale ${max.scale?.toFixed(2)}, fitted ${s0.scale.toFixed(3)}`);

  const leftover = [...tab.problems];
  report(`${name} logs no errors`, leftover.length === 0, leftover.join('; '));
  if (withControls) await checkDiagramOpensDark(tab, report, { ...controls, darkTheme });
}

/** The widget's own behaviour, the same for every diagram: its buttons, the mouse and switching
 *  to dark mode, from `s0`, the state it opened in. Returns the dark theme's fingerprint. */
async function checkDiagramControls(tab, report, { name, index, count, s0, centre }) {
  const now = async () => (await sleep(150), (await tab.eval(diagramState(index))) || {});
  const cx = (s0.view.left + s0.view.right) / 2, cy = (s0.view.top + s0.view.bottom) / 2;
  const mouse = (params) => tab.send('Input.dispatchMouseEvent', { x: cx, y: cy, ...params });

  await tab.eval(diagramButton('in', index));
  const zoomed = await now();
  report(`${name} + zooms in`, zoomed.scale > s0.scale * 1.2, `scale ${s0.scale.toFixed(3)} → ${zoomed.scale?.toFixed(3)}`);

  // A plain wheel scrolls the page past the diagram; Ctrl+wheel (and trackpad pinch, which browsers send as Ctrl+wheel) zooms.
  await mouse({ type: 'mouseWheel', deltaX: 0, deltaY: -200 });
  const wheeled = await now();
  report(`${name} plain scrolling doesn't zoom`, Math.abs(wheeled.scale - zoomed.scale) < 1e-6, `scale ${zoomed.scale.toFixed(3)} → ${wheeled.scale?.toFixed(3)}`);
  await centre(); // that scrolled the page: bring the diagram back under the mouse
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

  await tab.eval(diagramButton('fit', index));
  const refit = await now();
  report(`${name} Fit shows the whole diagram again`, Math.abs(refit.scale / s0.scale - 1) < 0.01 && Math.abs(refit.x - s0.x) < 2 && Math.abs(refit.y - s0.y) < 2,
    `scale ${refit.scale?.toFixed(3)} vs ${s0.scale.toFixed(3)}`);

  // Dark mode recolours the diagram in Mermaid's dark theme, keeping the reader's zoom and position.
  await tab.eval(diagramButton('in', index));
  const before = await now();
  await tab.eval(`document.documentElement.classList.toggle('dark')`);
  const rethemed = await tab.waitFor(`(() => { const s = ${diagramState(index)}; return s && s.nodes === ${count} && s.theme !== ${before.theme}; })()`, 10000);
  const dark = await now();
  await tab.eval(`document.documentElement.classList.toggle('dark')`);
  const restored = await tab.waitFor(`(${diagramState(index)})?.theme === ${before.theme}`, 10000);
  report(`${name} follows dark mode and keeps the view`, rethemed && restored && Math.abs(dark.scale / before.scale - 1) < 0.01 && Math.abs(dark.x - before.x) < 2,
    !rethemed ? 'never recoloured' : !restored ? 'never went back to the light theme' : `scale ${before.scale.toFixed(3)} → ${dark.scale?.toFixed(3)}`);
  return dark.theme;
}

/** On a page that is dark when it opens, the light prerendered SVG shows only once it's
 *  recoloured, in `darkTheme`, the same theme as switching to dark mode gives. */
async function checkDiagramOpensDark(tab, report, { name, page, base, index, count, darkTheme }) {
  await tab.prefer('dark');
  try {
    // The theme script prefers a saved `myst:theme` to the colour scheme, and the earlier
    // checks leave "light" saved. Clear it, as for a reader who never picked a theme; the open
    // page can't be relied on to save "dark" before the reload (a long page often doesn't).
    await tab.eval(`localStorage.removeItem('myst:theme')`);
    const darkPage = await tab.goto(ORIGIN + page);
    const shown = await tab.waitFor(`(() => { const s = ${diagramState(index)}; return s && s.nodes === ${count} && s.visible; })()`, 30000);
    const opened = (await tab.eval(diagramState(index))) || {};
    const isDark = await tab.eval(`document.documentElement.classList.contains('dark')`);
    const darkProblems = pageProblems(darkPage, tab, base);
    if (!isDark) darkProblems.push('the page did not open dark');
    if (!shown) darkProblems.push(opened.nodes === count ? 'the diagram stayed hidden' : `${opened.nodes ?? 0} of ${count} nodes`);
    else if (opened.theme !== darkTheme) darkProblems.push('it is not in the dark theme');
    report(`${name} opens in the dark theme on a dark page`, darkProblems.length === 0, darkProblems.join('; '));
  } finally {
    await tab.prefer('light');
    // The dark page may have saved "dark" meanwhile: put back the "light" the earlier checks
    // left, or the next diagram page opens dark, and its dark-mode check switches it to light.
    await tab.eval(`localStorage.setItem('myst:theme', 'light')`);
  }
}

// --------------- admonitions with `:class: dictionary` show a dictionary icon by their term
// (`:class: primitive` too, with a hammer and brick to its left)

// Each `:class: dictionary` or `:class: primitive` admonition on the page: whether it embeds a glossary term, and
// the icon before the term; runs inside the browser. styles.css draws the icon as a CSS
// mask on the bold term's ::before, so it takes the term's colour.
const DICTIONARY_ICONS = `[...document.querySelectorAll('.myst-admonition:is(.dictionary, .primitive)')].map((admonition) => {
  const term = admonition.querySelector('dt > strong');
  if (!term) return null;
  const icon = getComputedStyle(term, '::before');
  return { term: term.textContent.trim(), mask: icon.maskImage || icon.webkitMaskImage, width: parseFloat(icon.width) || 0,
    primitive: admonition.classList.contains('primitive'), fontSize: parseFloat(icon.fontSize),
    color: getComputedStyle(term).color, textColor: getComputedStyle(admonition.querySelector('dd')).color };
})`;

async function checkDictionaryIcons(mode, tab, report, { page, base }) {
  const state = await tab.goto(ORIGIN + page);
  const icons = (await tab.eval(DICTIONARY_ICONS)) || [];
  const problems = pageProblems(state, tab, base);
  icons.forEach((icon, i) => {
    if (!icon) return problems.push(`admonition ${i + 1} embeds no glossary term`);
    if (!/^url\("data:image\/svg\+xml/.test(icon.mask || '')) problems.push(`${icon.term}: icon mask is ${icon.mask}`);
    if (!(icon.width > 0)) problems.push(`${icon.term}: icon has no width`);
    if (icon.color !== icon.textColor) problems.push(`${icon.term}: term and icon are ${icon.color}, text is ${icon.textColor}`);
    // Two icons side by side: the hammer and brick (stroked paths) first, then the dictionary.
    if (!icon.primitive) return;
    const images = (icon.mask || '').split(/,\s*(?=url\()/);
    if (images.length !== 2 || !images[0].includes('stroke')) problems.push(`${icon.term}: no hammer and brick before the dictionary icon`);
    if (!(icon.width >= 3 * icon.fontSize)) problems.push(`${icon.term}: no room for two icons`);
  });
  report(`${mode}: ${page} dictionary admonitions show the dictionary icon by their term`, icons.length > 0 && problems.length === 0,
    problems.join('; ') || icons.map((icon) => icon.term).join(', '));
}

// ------------------------------------------------------------ nested diagrams

/** Every diagram under static/data/, as a path from the repo root. */
const mmdFiles = () => readdirSync(join(ROOT, 'static', 'data'), { recursive: true })
  .filter((f) => f.endsWith('.mmd')).map((f) => join('static', 'data', f));

/** A diagram's nodes (id → shape and label), classes (id → class) and arrows (id → set of 'type>to'). */
function parseMmd(text) {
  const nodes = new Map();
  const classes = new Map();
  const out = new Map();
  for (const raw of text.split('\n')) {
    const line = raw.replace(/%%.*$/, '');
    const node = line.match(/^\s+([A-Z][A-Z0-9_]*)\s*(\(\(|\(\[|\[\/|\{\{|\[|\()"(.*)"/);
    if (node) { nodes.set(node[1], `${node[2]}${node[3]}`); continue; }
    const edge = line.match(/^\s*([A-Z][A-Z0-9_]*)\s*(-->|-\.->)\s*(.+)$/);
    if (edge) {
      if (!out.has(edge[1])) out.set(edge[1], new Set());
      for (const to of edge[3].split('&')) out.get(edge[1]).add(`${edge[2]}${to.trim()}`);
      continue;
    }
    const cls = line.match(/^\s*class\s+([A-Z0-9_,]+)\s+(\w+)\s*$/);
    if (cls) for (const id of cls[1].split(',')) classes.set(id, cls[2]);
  }
  return { nodes, classes, out };
}

// Mathlib builds each layer once, on top of the one below, so each diagram that is drawn as
// Mathlib builds it contains the diagram of what it is built on. A diagram declares this with
// a comment line `%% contains: other.mmd` (a file in the same folder). Every node of the
// contained diagram, except its goal, must then appear in the containing one with the same
// shape, label and class, and with exactly the same arrows out of it, of the same kinds.
// `%% contains: other.mmd except ID ID …` leaves out nodes the containing construction does
// not use (the diagram says why); those must then be absent from it.
function checkNestedDiagrams() {
  for (const file of mmdFiles()) {
    const text = readFileSync(join(ROOT, file), 'utf8');
    for (const [, inner, except = ''] of text.matchAll(/^%%\s*contains:\s*(\S+\.mmd)(?:\s+except\s+([A-Z0-9_ ]+?))?\s*$/gm)) {
      const left = new Set(except.split(/\s+/).filter(Boolean));
      const name = `${file} contains ${inner}`;
      const innerPath = join(ROOT, dirname(file), inner);
      if (!existsSync(innerPath)) { record(name, false, `${inner} not found`); continue; }
      const big = parseMmd(text);
      const small = parseMmd(readFileSync(innerPath, 'utf8'));
      const problems = [];
      for (const [id, label] of small.nodes) {
        if (small.classes.get(id) === 'goal') continue;
        if (left.has(id)) { if (big.nodes.has(id)) problems.push(`${id} is left out but present`); continue; }
        if (!big.nodes.has(id)) { problems.push(`${id} missing`); continue; }
        if (big.nodes.get(id) !== label) problems.push(`${id} label differs`);
        if (big.classes.get(id) !== small.classes.get(id)) problems.push(`${id} class differs`);
        const a = small.out.get(id) || new Set();
        const b = big.out.get(id) || new Set();
        const only = (x, y) => [...x].filter((e) => !y.has(e)).map((e) => e.replace(/^(-->|-\.->)/, '$1 '));
        const lost = only(a, b);
        const added = only(b, a);
        if (lost.length) problems.push(`${id} lacks ${lost.join(', ')}`);
        if (added.length) problems.push(`${id} adds ${added.join(', ')}`);
      }
      record(name, !problems.length, cap(problems, 12));
    }
  }
}

// A page that a Lean file proves links to a copy of that file under static/data/, which the
// site serves. Each copy must be the file that `make lean-check` checks, byte for byte
// (`make lean-check` copies it).
const LEAN_COPIES = [
  { copy: 'static/data/math/OptimalGain.lean', source: 'lean_proofs/LeanProofs/OptimalGain.lean', page: 'sites/math/kalman/optimal-gain.md' },
];
// Lists that `make lean-deps` writes, of every Lean constant a goal rests on in Mathlib, and
// the page that links to each.
const DEPENDENCY_LISTS = [
  { list: 'static/data/math/probabilities-dependencies.tsv', page: 'sites/math/foundations/type-theory.md' },
];
// The paths into static/ that a page names, as `../`-relative paths in links and directives,
// each with the file it resolves to from the page's folder (as MyST resolves them).
const staticPaths = (page) => [...readFileSync(join(ROOT, page), 'utf8').matchAll(/((?:\.\.\/)+static\/[^\s)"'\]`>]+)/g)]
  .map(([, path]) => ({ path, file: relative(ROOT, resolve(ROOT, dirname(page), path)) }));
// Whether a page links to a file under static/, by a path that reaches it from the page.
const linksTo = (page, file) => staticPaths(page).some((p) => p.file === file);

function checkLeanCopies() {
  for (const { copy, source, page } of LEAN_COPIES) {
    const same = existsSync(join(ROOT, copy)) && readFileSync(join(ROOT, copy)).equals(readFileSync(join(ROOT, source)));
    record(`${copy} is ${source}`, same, same ? '' : 'missing or different: run make lean-check');
    record(`${page} links to ${copy}`, linksTo(page, copy));
  }
}

function checkDependencyLists() {
  for (const { list, page } of DEPENDENCY_LISTS) {
    record(`${page} links to ${list}`, linksTo(page, list));
    const lines = existsSync(join(ROOT, list)) ? readFileSync(join(ROOT, list), 'utf8').split('\n').filter((l) => l && !l.startsWith('#')) : [];
    record(`${list} lists Lean constants`, lines.length > 0 && lines.every((l) => l.split('\t').length >= 3),
      existsSync(join(ROOT, list)) ? `${lines.length} lines` : 'missing: run make lean-deps');
  }
}

// Every page of every book, as a path from the repo root.
const bookPages = () => readdirSync(join(ROOT, 'sites'), { recursive: true })
  .filter((f) => f.endsWith('.md') && !f.split('/').includes('_build'))
  .map((f) => join('sites', f));

/** Every `../`-relative path into static/ resolves, from its page's folder, to a file. */
function checkStaticPaths() {
  const broken = bookPages().flatMap((page) => staticPaths(page)
    .filter((p) => !existsSync(join(ROOT, p.file))).map((p) => `${page}: ${p.path}`));
  record('every path into static/ resolves from its page', !broken.length, broken.join('; '));
}

/** The navbar logo is an image, so it can't inherit the text colour: its fills repeat it. */
function checkLogoColor() {
  const css = readFileSync(join(ROOT, 'static/css/styles.css'), 'utf8');
  const problems = [['html:root', 'favicon-ab.svg'], ['html.dark', 'favicon-ab-dark.svg']].flatMap(([theme, file]) => {
    const text = css.match(new RegExp(`${theme.replace('.', '\\.')} \\{[^}]*--myst-color-text: (#\\w+);`))?.[1];
    const fills = [...readFileSync(join(ROOT, 'static', file), 'utf8').matchAll(/fill="([^"]*)"/g)].map((m) => m[1]);
    return text && fills.length && fills.every((fill) => fill === text) ? [] : [`${file} fills ${fills.join(', ')}, text is ${text}`];
  });
  record('the logo is the colour of the text, light and dark', !problems.length, problems.join('; '));
}

// ------------------------------------------- foundations and the interface (sites/math)

// The math book is an hourglass. The interface, sites/math/foundations.md and the diagram
// static/data/math/interface.mmd, lists what every later chapter may assume. Each foundation,
// a section under sites/math/foundations/, proves it. Every other page, an upper page, rests
// on the interface alone:
//   - an upper page links to no label defined on a foundation's pages;
//   - it shows no glossary term of a foundation (tagged `type theory` or `set theory`), and a
//     term without those tags links to none that has one;
//   - every diagram an upper page draws says `%% assumes: interface.mmd`. Its nodes that the
//     interface has match it, and it shares no other node with a diagram that says
//     `%% implements: interface.mmd`;
//   - a diagram that implements the interface has all of its nodes, and every interface item
//     (class `iface`) there points to something outside the interface that proves it: with
//     -.-> to the results its proof uses, or only with --> when a construction alone proves it;
//   - each foundation's landing page draws a diagram that implements the interface.
const MATH = 'sites/math';
const INTERFACE_MMD = 'static/data/math/interface.mmd';
const FOUNDATIONS = ['foundations/set-theory', 'foundations/type-theory'];
const FOUNDATION_TAGS = ['type theory', 'set theory'];

/** Glossary terms: lowercase name → { tags, text of the definition }. */
function glossaryTerms() {
  const terms = new Map();
  let current = null;
  for (const line of readFileSync(join(ROOT, 'shared', 'glossary.md'), 'utf8').split('\n')) {
    const head = line.match(/^([^:\n%`][^\n]*?)\s*\{tags\}`([^`]*)`\s*$/);
    if (head) {
      current = { tags: head[2].split(',').map((t) => t.trim()), text: '' };
      terms.set(head[1].trim().toLowerCase(), current);
    } else if (current) current.text += `${line}\n`;
  }
  return terms;
}

/** Whether a foundation defines a term of `terms` (from glossaryTerms), going by its tags. */
const isFoundationTerm = (terms, name) => (terms.get(name)?.tags || []).some((t) => FOUNDATION_TAGS.includes(t));

/** The math book's pages but its glossary, as paths in sites/math. */
const mathPages = () => bookPages().filter((p) => p.startsWith(`${MATH}/`))
  .map((p) => relative(MATH, p)).filter((p) => p !== 'glossary.md');
const inFoundation = (page) => page.startsWith('foundations/');

/** The glossary terms a text shows or links to, in lowercase. */
const termsUsed = (text) => new Set([
  ...[...text.matchAll(/\{term\}`([^`]*)`/g)].map(([, t]) => (t.match(/<([^>]*)>\s*$/)?.[1] ?? t).trim().toLowerCase()),
  ...[...text.matchAll(/#term-([^)\s\n][^)\n]*?)\s*(?:\)|\n)/g)].map(([, t]) => t.trim().toLowerCase()),
]);

/** The diagrams a page draws, as paths from the repo root. */
const diagramsOf = (page) => [...readFileSync(join(ROOT, page), 'utf8').matchAll(/"src":\s*"\/data\/([^"]+\.mmd)"/g)]
  .map(([, file]) => join('static', 'data', file));

function checkInterfaceCut() {
  const pages = mathPages();
  const upper = pages.filter((p) => p !== 'foundations.md' && !inFoundation(p));
  const read = (page) => readFileSync(join(ROOT, MATH, page), 'utf8');

  // Labels on the foundations' pages.
  const labels = new Map();
  for (const page of pages.filter(inFoundation)) {
    for (const [, label] of read(page).matchAll(/^\(([^)\s]+)\)=\s*$/gm)) labels.set(label, page);
  }
  const terms = glossaryTerms();

  const pageProblems = [];
  for (const page of upper) {
    const text = read(page);
    const reached = [...new Set([...text.matchAll(/\]\(#([^)\s]+)\)/g)].map(([, l]) => l))].filter((l) => labels.has(l));
    if (reached.length) pageProblems.push(`${page} links to ${reached.map((l) => `${l} (${labels.get(l)})`).join(', ')}`);
    const shown = [...termsUsed(text)].filter((n) => isFoundationTerm(terms, n));
    if (shown.length) pageProblems.push(`${page} shows foundation terms ${shown.join(', ')}`);
  }
  record('upper math pages rest on the interface, not on a foundation', !pageProblems.length,
    cap(pageProblems, 8));

  const termProblems = [];
  for (const [name, { text }] of terms) {
    if (isFoundationTerm(terms, name)) continue;
    const reached = [...termsUsed(text)].filter((n) => isFoundationTerm(terms, n));
    if (reached.length) termProblems.push(`${name} → ${reached.join(', ')}`);
  }
  record('glossary terms outside the foundations link to no foundation term', !termProblems.length,
    cap(termProblems, 8));

  // Diagrams.
  const mmd = (file) => readFileSync(join(ROOT, file), 'utf8');
  const says = (file, verb) => new RegExp(`^%%\\s*${verb}:\\s*interface\\.mmd\\s*$`, 'm').test(mmd(file));
  const iface = existsSync(join(ROOT, INTERFACE_MMD)) ? parseMmd(mmd(INTERFACE_MMD)) : null;
  record(`${INTERFACE_MMD} exists`, !!iface);
  const implementers = mmdFiles().filter((f) => says(f, 'implements'));
  const goalOf = (d) => new Set([...d.classes].filter(([, c]) => c === 'goal').map(([id]) => id));

  for (const page of upper) {
    for (const file of diagramsOf(join(MATH, page))) {
      const name = `${file} (on ${page}) assumes the interface and reaches no foundation`;
      if (!says(file, 'assumes')) { record(name, false, 'no `%% assumes: interface.mmd` line'); continue; }
      if (!iface) { record(name, false, `${INTERFACE_MMD} missing`); continue; }
      const own = parseMmd(mmd(file));
      const problems = [];
      for (const [id, label] of own.nodes) {
        if (iface.nodes.has(id)) {
          if (iface.nodes.get(id) !== label) problems.push(`${id} label differs from the interface`);
          if (iface.classes.get(id) !== own.classes.get(id)) problems.push(`${id} class differs from the interface`);
          continue;
        }
        if (goalOf(own).has(id)) continue;
        const shared = implementers.filter((f) => parseMmd(mmd(f)).nodes.has(id));
        if (shared.length) problems.push(`${id} is also in ${shared.join(', ')}`);
      }
      record(name, !problems.length, cap(problems, 12));
    }
  }

  for (const file of implementers) {
    const name = `${file} implements every item of the interface`;
    if (!iface) { record(name, false, `${INTERFACE_MMD} missing`); continue; }
    const own = parseMmd(mmd(file));
    const problems = [];
    for (const [id, label] of iface.nodes) {
      if (!own.nodes.has(id)) { problems.push(`${id} missing`); continue; }
      if (own.nodes.get(id) !== label) problems.push(`${id} label differs`);
      if (own.classes.get(id) !== iface.classes.get(id)) problems.push(`${id} class differs`);
      if (iface.classes.get(id) !== 'iface') continue;
      const proofs = [...(own.out.get(id) || [])].filter((e) => !iface.nodes.has(e.replace(/^(-->|-\.->)/, '')));
      if (!proofs.length) problems.push(`${id} points to nothing outside the interface that proves it`);
    }
    record(name, !problems.length, cap(problems, 12));
  }

  for (const section of FOUNDATIONS) {
    const page = `${section}.md`;
    const drawn = existsSync(join(ROOT, MATH, page)) ? diagramsOf(join(MATH, page)) : [];
    record(`${MATH}/${page} draws a diagram that implements the interface`, drawn.some((f) => implementers.includes(f)),
      existsSync(join(ROOT, MATH, page)) ? drawn.join(', ') || 'no diagram' : 'page missing');
  }
}

// -------------------------------- the chapters read the same over either foundation (rule 1)

// Above the foundations, the text is ordinary mathematics in set language: it never names a
// foundation's tools. That covers the upper pages and foundations.md, the glossary terms they
// use that no foundation tag marks (and the terms those use, in turn), and the labels of
// interface.mmd and of every diagram that assumes it. Two passages may name the foundations:
//   - the intro of a page in INTRO_COMPARES (the text before its first `##` heading), which
//     compares the two foundations, and on foundations.md the line of each item that names
//     the results proving it in each one (`*Set theory:* … *Type theory:* …`);
//   - on a chapter's landing page, the one sentence that links to the Lean file checking it.
// `% lean:` lines are comments that record, for the future blueprint, which Lean declarations
// formalize a definition or result; readers never see them, so they are skipped too.
const INTRO_COMPARES = ['index.md', 'foundations.md'];
const FOUNDATION_WORDS = [
  [/\bMathlib\b/, 'Mathlib'], [/\bLean\b/, 'Lean'], [/\btypes?\b/i, 'type'], [/\binstances?\b/i, 'instance'],
  [/\btactics?\b/i, 'tactic'], [/\bdecidab/i, 'decidable'], [/given as data/i, 'given as data'],
];
const LEAN_NOTATION = [
  [/ᵥ\*|\*ᵥ|⬝ᵥ|⊕ᵥ|\\dotv|\\vecmul|\\invof|⅟/, 'Mathlib vector notation'], [/‖[^‖]*‖ₑ|ₑ/, '‖·‖ₑ'],
  [/⟂ᵢ|=ᵐ|∀ᵐ|\bVar\[|\bcov\[|\beVar\[/, 'Mathlib probability notation'], [/\.toReal|\bofReal\b|ℝ≥0/, 'Mathlib reals'],
  [/\bSum\.elim\b|\binl\b|\binr\b|\bfromBlocks\b|\bsubmatrix\b/, 'Mathlib names'],
  [/\bthen\b[^.;:\n]*\belse\b/, 'if … then … else'], [/\\equiv|≡/, 'definitional equality'], [/⟦|⟧/, '⟦·⟧'],
  [/\b[A-Z][A-Za-z0-9]*\.[A-Za-z][\w'₀-₉]*/, 'a dotted Lean name'], [/\b[a-z][a-z0-9]*(?:_[a-z0-9'₀-₉]+)+\b/i, 'a snake_case name'],
];

/** What a text says, minus the parts readers don't see or that aren't prose: comments, link
 *  targets, math (whose subscripts look like snake_case), and MyST roles' names. */
function readerText(text) {
  // In math, \text{…} is prose, and _ ^ { } are layout, not parts of names.
  const math = (m) => ` ${m.replace(/\\(?:text|mathrm|operatorname|mathtt)\{([^}]*)\}/g, ' $1 ').replace(/[$_^{}]/g, ' ')} `;
  return text
    .replace(/^%.*$/gm, '')
    .replace(/\]\([^)]*\)/g, ']')
    .replace(/\$\$[\s\S]*?\$\$/g, math)
    .replace(/\$[^$\n]*\$/g, math);
}

/** What in a passage of reader-facing text belongs to a foundation. */
function foundationTalk(text) {
  const found = [];
  // Inline code is Lean or Mathlib; a MyST role's argument ({term}`…`) is not code.
  const unroled = text.replace(/^```[\s\S]*?^```/gm, '').replace(/\{[a-z:-]+\}`[^`]*`/g, 'ROLE');
  for (const [, code] of unroled.matchAll(/`([^`\n]+)`/g)) found.push(`code \`${code}\``);
  const prose = readerText(text);
  for (const [pattern, name] of [...FOUNDATION_WORDS, ...LEAN_NOTATION]) {
    const match = prose.match(pattern);
    if (match) found.push(`${name} (“${match[0]}”)`);
  }
  return found;
}

/** The reader-facing text of an upper page or foundations.md, minus the passages that may
 *  name the foundations, and minus fenced blocks other than a widget's JSON (whose label is read aloud). */
function agnosticPart(page, text) {
  let body = text.replace(/^---\n[\s\S]*?\n---\n/, '');
  if (INTRO_COMPARES.includes(page)) body = body.slice(Math.max(0, body.search(/^## /m)));
  if (INTRO_COMPARES.includes(page) && body.search(/^## /m) < 0) body = '';
  if (page === 'foundations.md') body = body.replace(/^\*Set theory:\*.*$/gm, '');
  body = body.replace(/^```\{anywidget\}[^\n]*\n(?::[^\n]*\n)*([\s\S]*?)^```/gm, '$1');
  body = body.replace(/^```\{embed\}[^\n]*\n```/gm, '').replace(/^```mermaid\n([\s\S]*?)^```/gm, '$1');
  // The one sentence that links to the Lean file that checks the chapter.
  const leanLink = /[^.\n]*\]\((?:\.\.\/)+static\/data\/[^)]*\.lean\)[^.\n]*\.?/g;
  const sentences = body.match(leanLink) || [];
  if (sentences.length === 1) body = body.replace(sentences[0], '');
  return body;
}

function checkAgnosticText() {
  const pages = mathPages().filter((p) => !inFoundation(p));
  const terms = glossaryTerms();
  const problems = [];
  const report = (where, found) => found.length && problems.push(`${where}: ${cap(found, 4, ', ')}`);

  // Pages, and the neutral terms they use, in turn.
  const used = new Set();
  const pending = [];
  for (const page of pages) {
    const text = readFileSync(join(ROOT, MATH, page), 'utf8');
    for (const name of termsUsed(text)) if (!isFoundationTerm(terms, name)) pending.push(name);
    // foundations.md's `*Set theory:* … *Type theory:* …` lines may cite foundation terms.
    const cited = [...termsUsed(agnosticPart(page, text))].filter((n) => isFoundationTerm(terms, n));
    report(page, [...foundationTalk(agnosticPart(page, text)), ...cited.map((n) => `foundation term "${n}"`)]);
  }
  while (pending.length) {
    const name = pending.pop();
    if (used.has(name) || !terms.has(name)) continue;
    used.add(name);
    for (const next of termsUsed(terms.get(name).text)) if (!isFoundationTerm(terms, next)) pending.push(next);
  }
  for (const name of [...used].sort()) {
    const cited = [...termsUsed(terms.get(name).text)].filter((n) => isFoundationTerm(terms, n));
    report(`term "${name}"`, [...foundationTalk(terms.get(name).text.replace(/\{term\}`[^`]*`/g, 'TERM')), ...cited.map((n) => `foundation term "${n}"`)]);
  }

  // The diagrams that readers of those pages see.
  const shown = mmdFiles().filter((f) => f === INTERFACE_MMD || /^%%\s*assumes:\s*interface\.mmd\s*$/m.test(readFileSync(join(ROOT, f), 'utf8')));
  for (const file of shown) {
    const labels = [...readFileSync(join(ROOT, file), 'utf8').matchAll(/^\s+(?:subgraph\s+)?[A-Za-z_]\w*\s*(?:\(\(|\(\[|\[\/|\{\{|\[|\()"(.*)"/gm)].map(([, l]) => l.replace(/<br\/>/g, ' '));
    report(file, foundationTalk(labels.join('\n')));
  }
  record('the math book above the foundations names no foundation (no Lean, Mathlib or type theory)', !problems.length,
    cap(problems, 10) || `${pages.length} pages, ${used.size} terms, ${shown.length} diagrams`);
}

// --------------------------------------------- glossary names and definitions (rules 2 and 3)

// A term that one foundation defines says which in its name: "X in Lean" for a term tagged
// `type theory`, "X in ZFC" for one tagged `set theory`. A term without those tags is the
// interface's or a chapter's, so some page above the foundations uses it.
function checkFoundationNames() {
  const terms = glossaryTerms();
  const problems = [];
  for (const [name, { tags }] of terms) {
    if (tags.includes('type theory') && !name.endsWith(' in lean')) problems.push(`"${name}" is tagged type theory`);
    if (tags.includes('set theory') && !name.endsWith(' in zfc')) problems.push(`"${name}" is tagged set theory`);
  }
  record('every foundation term is named "… in Lean" or "… in ZFC"', !problems.length,
    cap(problems, 10) || `${terms.size} terms`);

  // Terms used above the foundations (by a math page outside foundations/, or by such a term),
  // and terms used by a foundation's pages or terms.
  const pages = mathPages();
  const closure = (start) => {
    const seen = new Set();
    const pending = [...start];
    while (pending.length) {
      const name = pending.pop();
      if (seen.has(name) || !terms.has(name)) continue;
      seen.add(name);
      pending.push(...termsUsed(terms.get(name).text));
    }
    return seen;
  };
  const read = (page) => readFileSync(join(ROOT, MATH, page), 'utf8');
  const above = closure(pages.filter((p) => !inFoundation(p)).flatMap((p) => [...termsUsed(read(p))]).filter((n) => !isFoundationTerm(terms, n)));
  const below = closure(pages.filter(inFoundation).flatMap((p) => [...termsUsed(read(p))]));
  const onlyBelow = [...below].filter((n) => !isFoundationTerm(terms, n) && !above.has(n)).sort();
  record('every glossary term without a foundation tag is used above the foundations', !onlyBelow.length,
    cap(onlyBelow, 12, ', '));
}

// What a script can see of "one definition per term": a glossary entry defines one notion,
// so it has one defining `:=` or `:⇔` (unless it is a definition by recursion or by cases,
// whose clauses each have one), and it has no examples. Reading catches the rest.
function checkOneDefinitionPerTerm() {
  const problems = [];
  for (const [name, { tags, text }] of glossaryTerms()) {
    if (!tags.includes('math')) continue;
    const defining = (text.match(/:=|:⇔|:\\Leftrightarrow|:\\leftrightarrow|:\\iff/g) || []).length;
    if (defining >= 2 && !/by (?:recursion|cases|structural recursion)|recursion on|cases on/i.test(text)) problems.push(`"${name}" has ${defining} defining signs`);
    if (/\bexamples?\b|\bfor instance\b|\bsuch as\b/i.test(text)) problems.push(`"${name}" gives an example`);
  }
  record('each math glossary entry defines one notion and gives no example', !problems.length,
    cap(problems, 10));
}

// ------------------------------- pages, labels and links in every book but home (rules 4–6)

// Every label starts with one of these, and the rest spells out what it labels.
const LABEL_PREFIXES = ['page-', 'def-', 'theorem-', 'lemma-', 'axiom-', 'figure-', 'interface-', 'set-theory-', 'type-theory-', 'section-', 'intro-'];
// Every page's frontmatter has these, with MyST's length limits.
const FRONTMATTER_FIELDS = { title: 500, subtitle: 500, label: 500, description: 500 };
const bookOf_ = (page) => page.split('/')[1];
/** Every page of every book but home, as a path from the repo root. */
const labeledPages = () => bookPages().filter((p) => bookOf_(p) !== 'home');

/** A page's frontmatter, flat: `key` for top-level fields, `parent.key` for nested ones. */
function frontmatter(text) {
  const block = text.match(/^---\n([\s\S]*?)\n---\s*\n/);
  const fields = {};
  if (!block) return fields;
  let parent = null;
  for (const line of block[1].split('\n')) {
    const m = line.match(/^(\s*)([A-Za-z_]+):\s*(.*?)\s*$/);
    if (!m) continue;
    const value = m[3].replace(/^(["'])(.*)\1$/, '$2');
    if (!m[1]) { fields[m[2]] = value; parent = m[2]; } else if (parent) fields[`${parent}.${m[2]}`] = value;
  }
  return fields;
}

/** The labels a page defines: `(label)=` lines, `:label:` options and its frontmatter label. */
function labelsOf(text) {
  const own = frontmatter(text).label;
  return [
    ...[...text.matchAll(/^\(([^)\s]+)\)=\s*$/gm)].map(([, l]) => l),
    ...[...text.matchAll(/^:label:\s*(\S+)\s*$/gm)].map(([, l]) => l),
    ...(own ? [own] : []),
  ];
}

/** A page's name in the labels of its headings and introduction: its label without `page-`. */
const pageNameOf = (page) => (frontmatter(readFileSync(join(ROOT, page), 'utf8')).label || '').replace(/^page-/, '');

/** The URL path MyST serves a page at, from its path in the repo. */
const urlOf = (page) => {
  const [, book, ...rest] = page.split('/');
  const path = rest.join('/').replace(/\.md$/, '');
  return book === 'home' ? `/${path === 'index' ? '' : path}` : `/${book}/${path === 'index' ? '' : path}`.replace(/\/$/, '') || '/';
};

/** For each page URL in a book but home: the URLs its links to page labels must lead to. */
function pageLabelLinks() {
  const pages = labeledPages();
  const byLabel = new Map(pages.map((p) => [`${bookOf_(p)}:${frontmatter(readFileSync(join(ROOT, p), 'utf8')).label}`, urlOf(p)]));
  const links = new Map();
  for (const page of pages) {
    const want = [...readFileSync(join(ROOT, page), 'utf8').matchAll(/\]\(#(page-[^)\s]+)\)/g)]
      .map(([, l]) => byLabel.get(`${bookOf_(page)}:${l}`)).filter(Boolean);
    if (want.length) links.set(urlOf(page), [...new Set(want)]);
  }
  return links;
}

/** Rule 4: a figure set beside the text (`col-page-right`) only on a page without an outline. */
function checkPageRightFigures() {
  const problems = [];
  for (const page of bookPages()) {
    const text = readFileSync(join(ROOT, page), 'utf8');
    if (!/^:class:.*\bcol-page-right\b/m.test(text)) continue;
    const outline = /^#{2,3} /m.test(text.replace(/^```[\s\S]*?^```/gm, '')) && frontmatter(text)['site.hide_outline'] !== 'true';
    if (outline) problems.push(page);
  }
  record('no col-page-right figure covers a page outline', !problems.length, problems.join(', '));
}

/** The SEP articles (scripts/ref-sources/get_sep_md.py) are the dated archive URLs refs.bib cites; each has a
 *  cached page and a clean Markdown file. */
function checkSepArticles() {
  const dir = join(ROOT, 'static/data/ref-sources/sep');
  const read = (file) => (existsSync(join(dir, file)) ? readFileSync(join(dir, file), 'utf8') : '');
  const cited = [...new Set([...readFileSync(join(ROOT, 'refs.bib'), 'utf8').matchAll(/\burl\s*=\s*\{(https:\/\/plato\.stanford\.edu\/archives\/[^}\s]+)\}/g)].map((m) => m[1]))];
  const problems = [];
  if (!cited.length) problems.push('refs.bib cites no SEP archive URL');
  for (const url of cited) {
    if (!/^https:\/\/plato\.stanford\.edu\/archives\/[a-z]+\d{4}\/entries\/[^/]+\/$/.test(url)) problems.push(`${url} is not a dated archive URL`);
    const slug = url.split('/').filter(Boolean).pop();
    if (!existsSync(join(dir, 'html-source-cache', `${slug}.html`))) problems.push(`no cached page for ${slug}`);
    const md = read(`md-files/${slug}.md`);
    if (!md) problems.push(`no Markdown for ${slug}`);
    else if (/<div id="aueditable"/.test(md)) problems.push(`${slug}.md still has SEP's wrapper div`);
  }
  record('SEP articles come from refs.bib, each with a cached page and clean Markdown', !problems.length,
    cap(problems, 10) || `${cited.length} articles`);
}

/** The Wikipedia articles (scripts/ref-sources/get_wikipedia_md.py) are the ones the books link to; each has a
 *  cached page and a Markdown file without leftover markup such as MathML. Keep WIKI_LINK and the file naming in
 *  step with the script. */
function checkWikipediaArticles() {
  const WIKI_LINK = /https?:\/\/([a-z-]+)\.(?:m\.)?wikipedia\.org\/wiki\/((?:[^\s()<>[\]"'#]|\([^\s()<>[\]"']*\))+)/g;
  const dir = join(ROOT, 'static/data/ref-sources/wikipedia');
  const names = new Set();
  for (const page of bookPages()) {
    for (const [, lang, raw] of readFileSync(join(ROOT, page), 'utf8').matchAll(WIKI_LINK)) {
      const title = decodeURIComponent(raw).replaceAll(' ', '_').replaceAll('/', '%2F');
      names.add(lang === 'en' ? title : `${lang}.${title}`);
    }
  }
  const problems = [];
  if (!names.size) problems.push('no book links to Wikipedia');
  for (const name of names) {
    if (!existsSync(join(dir, 'html-source-cache', `${name}.html`))) problems.push(`no cached page for ${name}`);
    const file = join(dir, 'md-files', `${name}.md`);
    const md = existsSync(file) ? readFileSync(file, 'utf8') : '';
    if (!md) problems.push(`no Markdown for ${name}`);
    else if (/<math|<section|mw:Extension/.test(md)) problems.push(`${name}.md still has Parsoid markup`);
  }
  record('Wikipedia articles come from the books\' links, each with a cached page and clean Markdown', !problems.length,
    cap(problems, 10) || `${names.size} articles`);
}

/** Rule 5: every page but home's has full frontmatter, and its label is page-… and unique. */
function checkFrontmatter() {
  const problems = [];
  const seen = new Map();
  for (const page of labeledPages()) {
    const fields = frontmatter(readFileSync(join(ROOT, page), 'utf8'));
    for (const [field, max] of Object.entries(FRONTMATTER_FIELDS)) {
      if (!fields[field]) problems.push(`${page} has no ${field}`);
      else if ([...fields[field]].length > max) problems.push(`${page}: ${field} has ${[...fields[field]].length} characters, more than ${max}`);
    }
    if (!fields.label) continue;
    if (!fields.label.startsWith('page-')) problems.push(`${page}: label ${fields.label} doesn't start with page-`);
    const key = `${bookOf_(page)}:${fields.label}`;
    if (seen.has(key)) problems.push(`${page} and ${seen.get(key)} share the label ${fields.label}`);
    seen.set(key, page);
  }
  record('every page but home has a title, subtitle, page- label and description', !problems.length,
    cap(problems, 10) || `${labeledPages().length} pages`);
}

/** Rules 5 and 6: links between pages go to labels, every label follows the scheme, and every
 *  link to a label (or to a glossary term's anchor) finds it in its book. */
function checkLabelsAndLinks() {
  const pages = labeledPages();
  const terms = glossaryTerms();
  const labels = new Map();
  const scheme = [];
  const unnamed = [];
  for (const page of pages) {
    const book = bookOf_(page);
    if (!labels.has(book)) labels.set(book, new Set());
    for (const label of labelsOf(readFileSync(join(ROOT, page), 'utf8'))) {
      labels.get(book).add(label);
      if (!LABEL_PREFIXES.some((p) => label.startsWith(p))) scheme.push(`${label} (${page})`);
      const [, kind] = label.match(/^(section|intro)-/) || [];
      if (kind && !label.startsWith(`${kind}-${pageNameOf(page)}-`)) unnamed.push(`${label} (${page})`);
    }
  }
  record('every label starts with page-, def-, theorem-, lemma-, axiom-, figure-, interface-, set-theory-, type-theory-, section- or intro-',
    !scheme.length, cap(scheme, 12, ', '));
  record('every section- and intro- label goes on with the name of its page', !unnamed.length, cap(unnamed, 8, ', '));

  const paths = [];
  const broken = [];
  for (const page of pages) {
    const text = readFileSync(join(ROOT, page), 'utf8').replace(/^```[\s\S]*?^```/gm, '');
    for (const [, href] of text.matchAll(/\]\(([^)\s]*)\)/g)) {
      if (/^[a-z]+:/.test(href)) continue;
      if (/\.md(?:#|$)/.test(href)) paths.push(`${page} → ${href}`);
      if (!href.startsWith('#')) continue;
      const target = href.slice(1);
      const found = target.startsWith('term-') ? terms.has(target.slice(5)) : labels.get(bookOf_(page)).has(target);
      if (!found) broken.push(`${page} → ${href}`);
    }
  }
  record('pages link to each other by label, never by file path', !paths.length,
    cap(paths, 8));
  record('every link to a label finds it in its book', !broken.length,
    cap(broken, 8));
}

// ------------------------------------------------- blueprint markers (`% lean:` comments)

// A definition or result that Mathlib or LeanProofs formalizes records the Lean declarations
// that do, for a future plugin that ports leanblueprint to MyST: a MyST comment
// `% lean: Name, Name` as the first line inside its labeled block (after the directive's
// options). Readers don't see it. `make lean-check` checks that each name exists in Lean
// (scripts/lean-markers.mjs writes the list it checks).
const LEAN_MARKER = /^%\s*lean:\s*(.*)$/;
/** Every `% lean:` line in the books: { page, line, names, label } with the block's label, if any. */
function leanMarkers() {
  const markers = [];
  for (const page of bookPages()) {
    const lines = readFileSync(join(ROOT, page), 'utf8').split('\n');
    lines.forEach((text, i) => {
      const marker = text.match(LEAN_MARKER);
      if (!marker) return;
      // Back over the directive's options to its opening line, and the label above that.
      let j = i - 1;
      while (j >= 0 && /^:[a-z-]+:/.test(lines[j])) j--;
      const opens = j >= 0 && /^:{3,}\{(?:div|prf:[a-z]+)\}/.test(lines[j]);
      const label = opens && j > 0 ? lines[j - 1].match(/^\(([^)\s]+)\)=\s*$/)?.[1] : undefined;
      markers.push({ page, line: i + 1, names: marker[1].split(',').map((s) => s.trim()).filter(Boolean), label });
    });
  }
  return markers;
}

function checkLeanMarkers() {
  const markers = leanMarkers();
  const problems = [];
  for (const { page, line, names, label } of markers) {
    if (!label || /^(page|figure|section)-/.test(label)) problems.push(`${page}:${line} is not the first line inside a labeled definition or result`);
    if (!names.length || names.some((n) => !/^[A-Za-z_][\w'.₀-₉ᵢ!?]*$/u.test(n))) problems.push(`${page}:${line} names no Lean declarations, or a malformed one`);
  }
  record('every `% lean:` marker opens a labeled definition or result', !problems.length, cap(problems, 8) || `${markers.length} markers`);
}

// ------------------------------------------------- definition boxes (`{embed}`, not `![]()`)

// Every definition box in the math book shows its glossary term with the `{embed}` directive,
// as index.md does. The image form `![](#term-…)` shows an empty box, silently, when the term's
// name has a space, so the book uses one form for every term.
function checkDefinitionEmbeds() {
  const problems = [];
  for (const page of bookPages().filter((p) => bookOf_(p) === 'math')) {
    readFileSync(join(ROOT, page), 'utf8').split('\n').forEach((text, i) => {
      if (/!\[[^\]]*\]\(#term-/.test(text)) problems.push(`${page}:${i + 1}`);
    });
  }
  record('math definition boxes embed their term with the {embed} directive', !problems.length, cap(problems, 8));
}

// URLs the math book published before a move. Each must still lead to a page of the built
// site, directly or by a redirect in netlify.toml, which Netlify applies in production only.
const PUBLISHED_URLS = [
  '/math/numbers', '/math/numbers/foundations', '/math/numbers/naturals', '/math/numbers/integers',
  '/math/numbers/rationals', '/math/numbers/classes', '/math/numbers/cauchy', '/math/numbers/reals',
  '/math/linalg', '/math/linalg/lists', '/math/linalg/finsets', '/math/linalg/matrices',
  '/math/linalg/blocks', '/math/linalg/schur',
  '/math/calculus', '/math/calculus/numbers', '/math/calculus/sequences', '/math/calculus/countable',
  '/math/calculus/continuity', '/math/calculus/derivatives', '/math/calculus/exponential',
  '/math/real-analysis/numbers',
];

/** Netlify's [[redirects]] from netlify.toml, in order: { from, to }. */
function netlifyRedirects() {
  const text = readFileSync(join(ROOT, 'netlify.toml'), 'utf8');
  return text.split(/^\[\[redirects\]\]\s*$/m).slice(1).map((block) => ({
    from: block.match(/^\s*from\s*=\s*"([^"]+)"/m)?.[1],
    to: block.match(/^\s*to\s*=\s*"([^"]+)"/m)?.[1],
  })).filter((r) => r.from && r.to);
}

/** Every published URL leads to a page in _site/, as `make serve` built it. */
function checkPublishedUrls() {
  const page = (url) => existsSync(join(ROOT, '_site', url, 'index.html')) || existsSync(join(ROOT, '_site', `${url}.html`));
  const redirects = netlifyRedirects();
  const lost = [];
  for (const url of PUBLISHED_URLS) {
    if (page(url)) continue;
    // Netlify uses the first rule that matches; `/*` at the end of `from` is a splat.
    const rule = redirects.find((r) => r.from === url || (r.from.endsWith('/*') && url.startsWith(r.from.slice(0, -1))));
    const to = rule && (rule.from.endsWith('/*') ? rule.to.replace(':splat', url.slice(rule.from.length - 1)) : rule.to);
    if (!to) lost.push(`${url}: no page and no redirect`);
    else if (!page(to)) lost.push(`${url} → ${to}: no page there`);
  }
  record('serve: every URL the math book published leads to a page', !lost.length, lost.join('; '));
}

// ------------------------------------------------- tagged glossary (scripts/tagged-glossary.mjs)

// The tags a glossary term may carry, as STYLEGUIDE.md lists them.
const GLOSSARY_TAGS = [
  'math', 'kinesiology', 'snowboarding', 'lean-lang', 'logic', 'set theory',
  'number systems', 'real analysis', 'measure theory', 'probability theory', 'kalman filtering', 'linear algebra',
  'type theory',
];

/** Every term in shared/glossary.md has at least one tag, and only tags from GLOSSARY_TAGS. */
function checkGlossaryTags() {
  const text = readFileSync(join(ROOT, 'shared', 'glossary.md'), 'utf8');
  // A term is a line followed by its definition, a line starting ": ".
  const terms = [...text.matchAll(/^([^:\n%].*)\n(?=: )/gm)].map(([, line]) => line);
  const problems = [];
  for (const line of terms) {
    const tags = line.match(/\{tags\}`([^`]*)`\s*$/);
    const term = line.replace(/\s*\{tags\}`[^`]*`\s*$/, '').trim();
    if (!tags) { problems.push(`${term} has no tags`); continue; }
    const unknown = tags[1].split(',').map((t) => t.trim()).filter((t) => !GLOSSARY_TAGS.includes(t));
    if (unknown.length) problems.push(`${term}: unknown tag ${unknown.join(', ')}`);
  }
  record('every glossary term has tags from the list in STYLEGUIDE.md', terms.length > 0 && !problems.length,
    cap(problems, 12) || `${terms.length} terms`);
}

// A throwaway MyST project that uses the plugin the way the books do: a glossary whose terms
// carry {tags}, and a page listing them by tag. Terms are out of order, one definition links
// to another term, one tag is in capitals, and one list asks for a tag no term has.
const TAGGED_FIXTURE = {
  'myst.yml': `version: 1
project:
  plugins:
    - ${join(ROOT, 'scripts', 'tagged-glossary.mjs')}
  toc:
    - file: glossary.md
    - file: lists.md
site:
  title: Fixture
`,
  'glossary.md': `---
title: Glossary
---
:::{glossary}
Gamma {tags}\`b\`
: Third, after {term}\`Alpha\`.

Alpha {tags}\`a, B\`
: First.

Beta two {tags}\`c\`
: Second.
:::
`,
  'lists.md': `---
title: Lists
---
:::{tagged-glossary} b
:::

:::{tagged-glossary} c, a
:::

:::{tagged-glossary} nosuch
:::
`,
};

/** Every node of a MyST tree, in document order. */
const walk = (node, out = []) => (out.push(node), (node.children || []).forEach((c) => walk(c, out)), out);
const textOf = (node) => node.value ?? (node.children || []).map(textOf).join('');

/** Build a throwaway MyST project from `files` ({ name: text }), then call
 *  `check({ tree, output })`: `tree(slug)` is a built page's tree, `output` what MyST printed.
 *  Records a failure of `name` instead if the page `last` wasn't built. */
async function withFixture(name, files, last, check) {
  const dir = await mkdtemp(join(tmpdir(), 'myst-fixture-'));
  try {
    for (const [file, text] of Object.entries(files)) writeFileSync(join(dir, file), text);
    // Share the books' theme cache, as scripts/build.py does, so MyST doesn't download it again.
    mkdirSync(join(ROOT, '_build', 'templates'), { recursive: true });
    mkdirSync(join(dir, '_build'));
    symlinkSync(join(ROOT, '_build', 'templates'), join(dir, '_build', 'templates'));
    const build = spawnSync('myst', ['build', '--site'], { cwd: dir, encoding: 'utf8', timeout: 240000 });
    const output = `${build.stdout}${build.stderr}`;
    const content = join(dir, '_build', 'site', 'content');
    if (!existsSync(join(content, `${last}.json`))) {
      record(`${name}: MyST builds a page that uses it`, false, output.trim().split('\n').slice(-5).join(' | '));
      return;
    }
    check({ output, tree: (slug) => JSON.parse(readFileSync(join(content, `${slug}.json`), 'utf8')).mdast });
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

/** Build TAGGED_FIXTURE with MyST and check what the plugin made of it. */
async function checkTaggedGlossary() {
  await withFixture('tagged-glossary', TAGGED_FIXTURE, 'lists', ({ tree, output }) => {
    const page = (name) => walk(tree(name));
    const glossary = page('index');
    const lists = page('lists');

    // The glossary itself: the tags are gone, and each term keeps its name and anchor.
    const terms = glossary.filter((n) => n.type === 'definitionTerm').map((n) => `${textOf(n)} #${n.html_id}`);
    const wantTerms = ['Gamma #term-gamma', 'Alpha #term-alpha', 'Beta two #term-beta-two'];
    record('tagged-glossary: {tags} leaves glossary terms and their anchors as they were',
      JSON.stringify(terms) === JSON.stringify(wantTerms), terms.join(', '));

    // Each list: the terms with at least one of its tags (in any case), alphabetically, each
    // followed by its definition.
    const shown = (list) => list.children.map((n) => (n.type === 'definitionTerm' ? textOf(n) : `: ${textOf(n)}`));
    const definitionLists = lists.filter((n) => n.type === 'definitionList');
    const got = definitionLists.map(shown);
    const want = [
      ['Alpha', ': First.', 'Gamma', ': Third, after Alpha.'],
      ['Alpha', ': First.', 'Beta two', ': Second.'],
    ];
    record('tagged-glossary: a list shows each term with one of its tags, alphabetically, with its definition',
      JSON.stringify(got) === JSON.stringify(want), got.map((list) => list.join(' ')).join(' | ') || 'no lists');

    // The copies have no anchors of their own, so {term} links still go to the glossary; a
    // link inside a copied definition still resolves.
    const anchored = lists.filter((n) => n.type === 'definitionTerm' && (n.html_id || n.identifier));
    const links = lists.filter((n) => n.type === 'crossReference');
    record('tagged-glossary: listed terms reuse no anchors, and links in them still resolve',
      anchored.length === 0 && links.length > 0 && links.every((l) => l.resolved && l.identifier === 'term-alpha'),
      `${anchored.length} anchored copies; links: ${links.map((l) => `${l.identifier} ${l.resolved ? 'resolved' : 'unresolved'}`).join(', ')}`);

    // A tag no term has: the list says so on the page, and the build warns.
    const empty = lists.find((n) => n.type === 'paragraph' && textOf(n).startsWith('No terms tagged'));
    record('tagged-glossary: a list for a tag no term has says so, and MyST warns',
      textOf(empty || {}) === 'No terms tagged nosuch.' && output.includes('No glossary terms tagged: nosuch'),
      empty ? textOf(empty) : 'no message on the page');
  });
}

// ------------------------------------------- topic index and term links (scripts/book-index.mjs)

// Topics the index lists that are not glossary terms, spelled as readers see them.
const INDEX_TOPICS = [
  'Addition formulas', 'Alternating series test', 'Archimedean property', 'Axiom of choice',
  'Axiom of extensionality', 'Axiom of infinity', 'Axiom of pairing', 'Axiom of power set',
  'Axiom of separation', 'Axiom of union', "Bayes' rule", 'Block LDU factorization',
  'Bolzano–Weierstrass theorem', 'Borel–Cantelli lemmas', "Carathéodory's theorem",
  'Cauchy–Schwarz inequality', 'Central limit theorem', 'Chain rule',
  'Chapman–Kolmogorov equation', 'Characteristic polynomial', "Chebyshev's inequality",
  'Cholesky factorization', 'Classical logic', 'Comparison test', 'Completing the square',
  'Congruence', 'Countable choice', 'Cramér–Rao bound', 'Dependent function type',
  'Division with remainder', 'Dominated convergence theorem', 'Equality', 'Euclidean algorithm',
  'Excluded middle', 'Extreme value theorem', "Fatou's lemma", "Fermat's theorem", 'Filtering',
  "Fubini's theorem", 'Function extensionality', 'Fundamental theorem of calculus',
  'Gaussian elimination', 'Gaussian integral', 'Gauss–Markov theorem', 'Geometric series',
  'Gram–Schmidt process', 'Harmonic series', 'Heine–Borel theorem', 'Heine–Cantor theorem',
  'Householder reflection', 'Inclusion–exclusion', 'Inductive type', 'Integration by parts',
  'Integration by substitution', 'Intermediate value theorem', "Jensen's inequality",
  'Joseph form', 'Kalman filter', 'Kalman gain', "L'Hôpital's rule", 'Law of large numbers',
  'Law of total probability', 'Lean kernel', 'Least element principle', 'Linear system',
  'Marginal density', "Markov's inequality", 'Mathematical induction', 'Matrix determinant lemma',
  'Mean squared error', 'Mean value theorem', 'Minimum-norm solution',
  'Minimum-variance estimate', 'Monotone convergence theorem', 'Normal equations', 'Ordered pair',
  'Orthogonality principle', 'Pi-lambda theorem', 'Pigeonhole principle', 'Prediction',
  'Product rule', 'Propositional extensionality', 'Push-through identity', 'QR factorization',
  'Quadratic function', 'Quotient rule', 'Rank–nullity theorem', 'Ratio test',
  'Rauch–Tung–Striebel smoother', 'Recursion', 'Riemann sum', "Rolle's theorem", 'Root test',
  'Schur complement theorem', 'Singular value decomposition', 'Smoothing', 'Spectral theorem',
  'Squeeze theorem', 'Steinitz exchange lemma', "Taylor's theorem", "Tonelli's theorem",
  'Triangle inequality', 'Weierstrass M-test', 'Whitening', 'Woodbury matrix identity',
];

const kebab = (text) => text.normalize('NFD').replace(/\p{Diacritic}/gu, '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');

/** The math book's definition boxes, from its source: { page, line, term, label }. */
function definitionBoxes() {
  const boxes = [];
  for (const page of bookPages().filter((p) => bookOf_(p) === 'math')) {
    const lines = readFileSync(join(ROOT, page), 'utf8').split('\n');
    lines.forEach((text, i) => {
      const term = text.match(/^```\{embed\}\s+#term-(.*?)\s*$/)?.[1].toLowerCase();
      if (!term) return;
      // Back over the box's own lines to the label above it.
      let j = i - 1;
      while (j >= 0 && /^(?::{3,}\{(?:div|admonition)\}|:class:|%)/.test(lines[j])) j--;
      boxes.push({ page, line: i + 1, term, label: lines[j]?.match(/^\(([^)\s]+)\)=\s*$/)?.[1] });
    });
  }
  return boxes;
}

/** Every term has one box in the book, with a label, so a {term} link has one place to go. */
function checkDefinitionBoxes() {
  const seen = new Map();
  const problems = [];
  const boxes = definitionBoxes();
  for (const { page, line, term, label } of boxes) {
    if (!label) problems.push(`${page}:${line} the box for ${term} has no label`);
    if (seen.has(term)) problems.push(`${page}:${line} ${term} already has a box at ${seen.get(term)}`);
    seen.set(term, `${page}:${line}`);
  }
  record('every math definition box has a label, and no term has two boxes', boxes.length > 0 && !problems.length,
    cap(problems, 6) || `${boxes.length} boxes`);
}

/** {topics} name glossary terms or INDEX_TOPICS and sit where the index can link to, and the
 *  labels the plugin gives headings and introductions are labels nothing else in the book has. */
function checkTopics() {
  const terms = glossaryTerms();
  const pages = labeledPages().filter((p) => bookOf_(p) === 'math');
  const labels = new Map(pages.flatMap((p) => labelsOf(readFileSync(join(ROOT, p), 'utf8')).map((l) => [l, p])));
  const unknown = [];
  const places = [];
  const used = new Set();
  let count = 0;
  for (const page of pages) {
    const text = readFileSync(join(ROOT, page), 'utf8');
    const pageName = pageNameOf(page);
    // Blank out code, whose comments can look like headings, but keep the line numbers.
    const lines = text.replace(/^(`{3,})[\s\S]*?^\1/gm, (code) => code.replace(/[^\n]/g, '')).split('\n');
    const make = (label, where) => {
      if (labels.has(label)) places.push(`${where} would get the label ${label}, which ${labels.get(label)} has`);
      labels.set(label, page);
    };
    let headingSeen = false;
    lines.forEach((line, i) => {
      const where = `${page}:${i + 1}`;
      const heading = line.match(/^#{2,6}\s+(.*?)\s*(?:\{topics\}`[^`]*`\s*)?$/);
      const labeled = /^\([^)\s]+\)=\s*$/.test(lines[i - 1] || '');
      if (heading) headingSeen = true;
      if (heading && !labeled) make(`section-${pageName}-${kebab(heading[1])}`, where);
      const marks = [...line.matchAll(/\{topics\}`([^`]*)`/g)];
      if (!marks.length) return;
      count++;
      for (const topic of marks.flatMap(([, body]) => body.split(',')).map((t) => t.split(';')[0].trim())) {
        used.add(topic);
        if (!terms.has(topic.toLowerCase()) && !INDEX_TOPICS.includes(topic)) unknown.push(`${where} ${topic}`);
      }
      if (marks.length > 1 || !/`\s*$/.test(line)) places.push(`${where}: {topics} goes once, at the end of the line`);
      if (labeled || heading) return;
      if (/^:{3,}\{prf:/.test(line)) places.push(`${where}: the result has no label`);
      else if (headingSeen) places.push(`${where}: a paragraph under a heading needs a label, or tag the heading`);
      else make(`intro-${pageName}`, where);
    });
  }
  for (const topic of INDEX_TOPICS) {
    if (terms.has(topic.toLowerCase())) unknown.push(`INDEX_TOPICS has ${topic}, which is a glossary term`);
    else if (!used.has(topic)) unknown.push(`INDEX_TOPICS has ${topic}, which no page uses`);
  }
  record('every index topic is a glossary term or in INDEX_TOPICS', !unknown.length, cap(unknown, 8) || `${used.size} topics`);
  record('every {topics} is on a heading, a labeled result or a paragraph with a label of its own, and no two headings share a label', !places.length,
    cap(places, 6) || `${count} places`);
}

const box = (label, term) => `(${label})=
::::{div}
:::{admonition}
:class: dictionary
\`\`\`{embed} #term-${term}
\`\`\`
:::
::::
`;
// A small book that uses the plugin the way the math book does. Alpha's box is on a later
// page than links to it, Gamma has no box, two pages have a heading "The goal", and Beta has
// a foundation's version too.
const INDEX_FIXTURE = {
  'myst.yml': `version: 1
project:
  plugins:
    - ${join(ROOT, 'scripts', 'tagged-glossary.mjs')}
    - ${join(ROOT, 'scripts', 'book-index.mjs')}
  toc:
    - file: home.md
    - file: second.md
    - file: first.md
    - file: term-index.md
    - file: glossary.md
site:
  title: Fixture
`,
  'home.md': `---
title: Home
label: page-home
---
Nothing here.
`,
  'glossary.md': `---
title: Glossary
label: page-glossary
---
:::{glossary}
Alpha two {tags}\`a\`
: First.

Beta {tags}\`a\`
: After {term}\`Alpha two\`.

Beta in Lean {tags}\`a\`
: A foundation's own.

Gamma {tags}\`a\`
: In no box.
:::
`,
  'second.md': `---
title: Second, a page
label: page-second
---
An introduction. {topics}\`Beta\`

A use of {term}\`alphas <Alpha two>\` and {term}\`Gamma\`.

${box('def-beta', 'beta')}
## The goal {topics}\`Alpha two; use of, Beta\`

(theorem-named)=
::::{prf:theorem} A result on $\\mathbb N$ {topics}\`alpha two, Named result\`
:enumerated: false
Text.
::::

## Not tagged

Text.
`,
  'first.md': `---
title: First
label: page-first
---
## The goal {topics}\`Beta\`

${box('def-alpha-two', 'alpha two')}
(section-by-hand)=
## Another heading {topics}\`Alpha two\`

Text.

${box('def-beta-in-lean', 'beta in lean')}`,
  'term-index.md': `---
title: Index
label: page-index
---
\`\`\`{show-index}
\`\`\`
`,
};

/** Build INDEX_FIXTURE with MyST and check its links, labels and index. */
async function checkBookIndex() {
  await withFixture('book-index', INDEX_FIXTURE, 'term-index', ({ tree, output }) => {
    const second = walk(tree('second'));
    const first = walk(tree('first'));
    const goes = (n) => `${textOf(n)} → ${n.url || ''}#${n.html_id}`;
    const same = (name, got, want) => record(`book-index: ${name}`, JSON.stringify(got) === JSON.stringify(want),
      JSON.stringify(got) === JSON.stringify(want) ? '' : `got ${got.join(' | ') || 'nothing'}`);

    // The second link is in the definition the box copies from the glossary.
    same('{term} links lead to the term\'s box, or to the glossary if it has none',
      second.filter((n) => n.type === 'crossReference').map(goes),
      ['alphas → /first#def-alpha-two', 'Gamma → /glossary#term-gamma', 'Alpha two → /first#def-alpha-two']);
    same('a box\'s label is on the bare definition, so previews leave out the box',
      [...second, ...first].filter((n) => n.html_id?.startsWith('def-') && n.type !== 'crossReference').map((n) => `${n.type} ${n.html_id}`),
      ['definitionList def-beta', 'definitionList def-alpha-two', 'definitionList def-beta-in-lean']);

    const labels = [...second, ...first].filter((n) => ['heading', 'proof'].includes(n.type) || n.identifier?.startsWith('intro-'))
      .map((n) => `${n.identifier}${n.html_id === n.identifier ? '' : ` at #${n.html_id}`}: ${textOf(n.type === 'proof' ? n.children[0] : n)}`);
    same('headings and tagged introductions get labels, which are their anchors, and topics never show', labels, [
      'intro-second: An introduction.', 'section-second-the-goal: The goal', 'theorem-named: A result on \\mathbb N', 'section-second-not-tagged: Not tagged',
      'section-first-the-goal: The goal', 'section-by-hand: Another heading']);

    // Each letter, then each topic: its places by page, in the order of the TOC, but the page
    // with the definition first, and the definition first on it.
    const index = walk(tree('term-index'));
    const list = index.find((n) => n.type === 'definitionList') || { children: [] };
    const lines = list.children.flatMap((n) => (n.type === 'definitionTerm' ? [textOf(n)]
      : walk(n).filter((i) => i.type === 'listItem').map((i) => i.children.filter((c) => c.type !== 'list').map(textOf).join('').trim())));
    same('the index lists each topic with its places by page, the definition first', lines, [
      'A', 'Alpha two: First (definition, Another heading); Second, a page (A result on \\mathbb N)', 'use of: Second, a page (The goal)',
      'B', 'Beta: Second, a page (definition, introduction, The goal); First (The goal)', 'in Lean: First (definition)',
      'Beta in Lean: First (definition)',
      'N', 'Named result: Second, a page (A result on \\mathbb N)']);
    const links = index.filter((n) => n.type === 'crossReference').map((n) => `${n.url}#${n.html_id}`);
    same('each place in the index links to its label', links, [
      '/first#def-alpha-two', '/first#section-by-hand', '/second#theorem-named', '/second#section-second-the-goal',
      '/second#def-beta', '/second#intro-second', '/second#section-second-the-goal', '/first#section-first-the-goal',
      '/first#def-beta-in-lean', '/first#def-beta-in-lean',
      '/second#theorem-named']);
    const math = index.filter((n) => n.type === 'crossReference').flatMap((n) => walk(n)).filter((n) => n.type === 'inlineMath');
    same('math in a title is math in the index', math.map((n) => (n.html ? 'rendered' : 'not rendered')), ['rendered', 'rendered']);
    const warnings = output.split('\n').filter((l) => /⚠|⛔/.test(l));
    same('MyST builds it without warnings', warnings, []);
  });
}

/** The links to anchors in a served page's content, and all its anchors, from its HTML. */
async function anchorsOf(url) {
  const html = await (await fetchPage(url)).text();
  const article = html.slice(html.indexOf('<article'), html.lastIndexOf('</article>'));
  const all = (text, pattern) => [...new Set([...text.matchAll(pattern)].map(([, value]) => value))];
  return { links: all(article, /<a\b[^>]*?\shref="([/#][^"]*#[^"]+|#[^"]+)"/g), ids: all(html, /\sid="([^"]+)"/g) };
}

/** As served: every link on a math page to an anchor finds it, term links reach boxes, a link's
 *  preview leaves out the box, and the index lists every boxed term. */
async function checkTermLinks(mode, tab, report) {
  const seen = new Map();
  for (const page of labeledPages().filter((p) => bookOf_(p) === 'math')) seen.set(urlOf(page), await anchorsOf(urlOf(page)));
  const boxes = definitionBoxes();
  const byTerm = new Map(boxes.map((b) => [`term-${b.term.replace(/[^a-z0-9]+/g, '-')}`, b]));
  const lost = new Set();
  const toGlossary = new Set();
  let count = 0;
  for (const [page, { links }] of seen) {
    for (const href of links) {
      const [path, id] = href.split('#');
      const target = path.replace(/\/$/, '') || page;
      if (!seen.has(target)) continue;
      count++;
      if (!seen.get(target).ids.includes(decodeURIComponent(id))) lost.add(`${page} → ${href}`);
      if (byTerm.has(id)) toGlossary.add(`${page} → ${href}`);
    }
  }
  report(`${mode}: every math link to a label finds it on the page it leads to`, count > 0 && !lost.size,
    cap([...lost], 6) || `${count} links`);
  report(`${mode}: a {term} link leads to the term's box, not the glossary`, count > 0 && !toGlossary.size,
    cap([...toGlossary], 6));

  // Hover over a link to a box: the preview is the term and its definition, without the box.
  const from = boxes.find((b) => b.page === 'sites/math/linalg/definite.md') || boxes[0];
  await tab.goto(ORIGIN + urlOf(from.page));
  const at = await tab.eval(`(() => {
    const link = [...document.querySelectorAll('article p a[href*="#def-"]')].find((a) => !a.getAttribute('href').startsWith('#') && a.checkVisibility());
    if (!link) return null;
    link.scrollIntoView({ block: 'center', behavior: 'instant' });
    const r = link.getClientRects()[0];
    return { x: r.x + r.width / 2, y: r.y + r.height / 2 };
  })()`);
  let card = null;
  if (at) {
    await tab.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: at.x - 1, y: at.y });
    await tab.send('Input.dispatchMouseEvent', { type: 'mouseMoved', ...at });
    await tab.waitFor(`document.querySelector('.hover-card-content dt')`, 10000);
    card = await tab.eval(`(() => {
      const card = document.querySelector('.hover-card-content');
      return card && { term: card.querySelector('dt')?.textContent, definition: !!card.querySelector('dd')?.textContent, box: !!card.querySelector('.myst-admonition') };
    })()`);
  }
  report(`${mode}: a term link's preview is the bare term and definition`, !!card?.term && card.definition && !card.box, JSON.stringify(card));

  const index = [...seen.keys()].find((page) => page.endsWith('/term-index'));
  const listed = new Set(index ? seen.get(index).links.map((href) => href.split('#')[1]) : []);
  const missing = boxes.filter((b) => !listed.has(b.label)).map((b) => b.term);
  report(`${mode}: the index links to every definition box`, !!index && !missing.length, index ? cap(missing, 8, ', ') || `${boxes.length} boxes` : 'no index page');
}

// Describes the open hover preview and the dropdown in it; runs inside the browser.
const PREVIEW = `(() => {
  const card = document.querySelector('.hover-card-content'), summary = card?.querySelector('details > summary');
  if (!summary) return null;
  const c = card.getBoundingClientRect(), s = summary.getBoundingClientRect();
  const cut = [card, ...card.querySelectorAll('.hover-document')].some((e) => e.scrollHeight > e.clientHeight + 1);
  return { side: card.dataset.side, cut, top: c.top, bottom: c.bottom, height: c.height, view: innerHeight,
    open: summary.parentElement.open, x: s.x + Math.min(60, s.width / 2), y: s.y + s.height / 2 };
})()`;

/** Opening a proof in a theorem's preview leaves the preview under the cursor. The theme moves a
 *  preview that outgrows its side of the link to the other side, off the cursor, which closes it;
 *  styles.css stops that. So open one that only just fits below its link. The preview must also
 *  show the whole proof, at its full height: no scrolling inside it. */
async function checkPreviewDropdown(mode, tab, report) {
  const name = `${mode}: opening a proof in a preview keeps the preview under the cursor`;
  const move = (at) => tab.send('Input.dispatchMouseEvent', { type: 'mouseMoved', ...at });
  // Hover over the page's `index`th link to a theorem, `y` px down the window; the preview once it settles.
  const preview = async (index, y) => {
    await move({ x: 2, y: 2 });
    await tab.waitFor(`!document.querySelector('.hover-card-content')`, 3000);
    const at = await tab.eval(`(() => {
      const link = [...document.querySelectorAll('article a:is([href*="#theorem-"], [href*="#lemma-"])')].filter((a) => a.checkVisibility())[${index}];
      if (!link) return null;
      window.scrollBy({ top: link.getClientRects()[0].y - ${y}, behavior: 'instant' });
      const r = link.getClientRects()[0];
      return { x: r.x + r.width / 2, y: r.y + r.height / 2 };
    })()`);
    if (!at) return null;
    await sleep(150);
    await move({ x: at.x - 1, y: at.y });
    await move(at);
    await tab.waitFor(PREVIEW, 3000);
    await sleep(300);
    const card = await tab.eval(PREVIEW);
    return { at, card };
  };

  const pages = labeledPages().filter((p) => /\]\(#(theorem|lemma)-/.test(readFileSync(join(ROOT, p), 'utf8')) && bookOf_(p) === 'math');
  for (const page of pages.slice(0, 10)) {
    await tab.goto(ORIGIN + urlOf(page));
    for (let index = 0; index < 5; index++) {
      const first = await preview(index, 100);
      if (!first) break;
      // It must fit below a link that has more room above it, or it would open above.
      if (!first.card || first.card.height > first.card.view * 0.4) continue;
      const { at, card } = (await preview(index, Math.round(first.card.view - first.card.height - 70))) || {};
      if (card?.side !== 'bottom' || card.open || card.bottom > card.view) continue;
      const cursor = { x: card.x, y: card.y };
      await move({ x: cursor.x, y: (at.y + cursor.y) / 2 });
      await move(cursor);
      for (const type of ['mousePressed', 'mouseReleased']) {
        await tab.send('Input.dispatchMouseEvent', { type, ...cursor, button: 'left', clickCount: 1 });
      }
      await sleep(200);
      await move({ x: cursor.x + 1, y: cursor.y });
      await sleep(700); // a preview closes 300 ms after the cursor leaves it
      const after = await tab.eval(PREVIEW);
      const problem = !after ? 'the preview closed'
        : !after.open ? 'the proof did not open'
        : after.side !== 'bottom' || Math.abs(after.y - cursor.y) > 2 ? `the dropdown moved ${Math.round(after.y - cursor.y)} px`
        : after.cut || after.height <= card.height ? 'the preview does not show the whole proof' : '';
      await move({ x: 2, y: 2 });
      return report(name, !problem, `${problem ? `${problem}; ` : ''}link ${index + 1} to a theorem on ${urlOf(page)}`);
    }
  }
  report(name, false, 'found no preview with a proof to try it on');
}

// --------------------------------------------------------------------- main

// ------------------------------------------- the Sensor Logger demo (demos/sensor_logger_demo)

/** Every filter must find a simulated phone's orientation from its flawed sensors: to a few
 *  degrees, once it has been turned enough to calibrate the magnetometer. */
function checkDemoFilters() {
  const typical = {};
  for (const filter of Object.keys(FILTERS)) {
    for (const mode of ['6axis', '9axis']) {
      const errors = [];
      let time = 0;
      const clock = () => time;
      const emit = (type, state) => { if (type === 'state' && time > 25 && state.reference) errors.push(state.reference.error); };
      const engine = new Engine({ emit, clock, settings: { filter, mode } });
      engine.setSource(new SimulatedPhone(clock));
      engine.source.setMotion('tumble');
      for (; time < 45; time += 0.02) {
        if (time > 18) engine.source.setMotion('normal');
        engine.step();
      }
      typical[`${filter} ${mode}`] = errors.sort((a, b) => a - b)[errors.length >> 1] ?? NaN;
    }
  }
  const off = Object.entries(typical).map(([name, error]) => `${name} ${error.toFixed(1)}°`);
  record('sensor demo: every filter follows the simulated phone', Object.values(typical).every((error) => error < 4), off.join(', '));
}

/** Sandbox sends one message per sample, in any order, and gravity apart from acceleration.
 *  The filters need them in time order, and added up. */
function checkDemoStream() {
  const stream = new SampleStream(), epoch = 1.8e12, messages = [];
  const gravityAt = (ms) => 9 + ms / 1000; // changing, so using the wrong sample shows
  for (let ms = 0; ms < 2000; ms += 10) {
    const send = (sensor, at, z) => messages.push({ timestamp: epoch + at, sensor, values: { x: 0, y: 0, z } });
    send('gravity', ms, gravityAt(ms));
    send('accelerometer', ms + 4, 0.5);
    send('gyroscope', ms + 7, 1);
  }
  // Of every two rounds of the three sensors, the second arrives first.
  for (let i = 0; i + 5 < messages.length; i += 6) messages.splice(i, 6, ...messages.slice(i + 3, i + 6), ...messages.slice(i, i + 3));
  const got = { acc: [], gyr: [] };
  for (const message of messages) {
    stream.push(message);
    const batch = stream.drain();
    for (const key of ['acc', 'gyr']) got[key].push(...(batch?.[key] ?? []));
  }
  const problems = [];
  for (const [key, rows] of Object.entries(got)) {
    if (rows.length < 195) problems.push(`only ${rows.length} of 200 ${key} samples`);
    if (rows.some((row, i) => i && row[0] <= rows[i - 1][0])) problems.push(`${key} samples out of order`);
  }
  const wrong = got.acc.filter(([t, , , z]) => !(Math.abs(z - gravityAt((stream.origin + t) * 1000 - epoch) - 0.5) < 0.001));
  if (wrong.length) problems.push(`gravity is off in ${wrong.length} samples`);
  record('sensor demo: puts the phone\'s samples in order and adds gravity back', !problems.length, problems.join('; '));
}

// Stands in for the PeerJS library, whose server would introduce the page to a phone. The
// page's own script still loads, so a wrong URL or checksum shows, but doesn't replace this.
// The phone lies tilted 30° up, facing north: standPhone() dials in and streams that.
const STAND_IN_PEER = `(() => {
  const events = () => { const on = {}; return { on(e, f) { (on[e] ??= []).push(f); }, emit(e, v) { for (const f of on[e] ?? []) f(v); } }; };
  let host;
  class Peer {
    constructor() { Object.assign(this, events()); this.open = true; host = this; setTimeout(() => this.emit('open', 'stand-in')); }
    destroy() { this.open = false; window.phoneLine?.close(); }
  }
  Object.defineProperty(window, 'peerjs', { get: () => ({ Peer }), set() {} });
  window.phoneHeard = [];
  window.standPhone = () => {
    const sin = Math.sin(Math.PI / 6), cos = Math.cos(Math.PI / 6);
    const pose = {
      accelerometer: { x: 0, y: 0, z: 0 }, gravity: { x: 0, y: 9.81 * sin, z: 9.81 * cos }, gyroscope: { x: 0, y: 0, z: 0 },
      magnetometer: { x: 0, y: 22 * cos - 42 * sin, z: -22 * sin - 42 * cos }, orientation: { qw: Math.cos(Math.PI / 12), qx: Math.sin(Math.PI / 12), qy: 0, qz: 0 },
    };
    let timer;
    const line = { ...events(), open: true, close() { clearInterval(timer); this.open = false; this.emit('close'); }, send(message) {
      window.phoneHeard.push(message);
      if (message.type !== 'start') return;
      clearInterval(timer);
      timer = setInterval(() => { for (const sensor of message.sensors) line.emit('data', { timestamp: Date.now(), sensor, values: pose[sensor] }); }, 10);
    } };
    host.emit('connection', line);
    line.emit('open');
    window.phoneLine = line;
  };
})()`;

/** The demo's page. Its widget gets the rest of the demo from /demos/sensor-logger/, fills the
 *  window below the site's header, follows the simulated phone, and shows a QR code that a
 *  phone can connect through. The theme makes the widget again when the reader switches to dark
 *  mode: the demo must take the new colors, and not drop the phone or lose an open dialog.
 *  Leaving the page must disconnect the phone, and coming back must start afresh. */
async function checkDemoPage(mode, tab) {
  const demo = `[...document.querySelectorAll('.myst-anywidget')].map((e) => e.shadowRoot).find((root) => root?.querySelector('#card-start'))`;
  const find = (id) => `${demo}?.querySelector('${id}')`;
  const text = (id) => tab.eval(`${find(id)}?.textContent.trim()`);
  const click = (id) => tab.eval(`${find(id)}?.click()`);
  const { result } = await tab.send('Page.addScriptToEvaluateOnNewDocument', { source: STAND_IN_PEER });
  await tab.goto(`${ORIGIN}/demos/sensor-logger-demo`);
  const ready = await tab.waitFor(`${find('#card-start')}?.hidden === false`, 10000);
  await click('#card-demo');
  const streams = ready && await tab.waitFor(`/^Streaming at \\d+ Hz, demo$/.test(${find('#status-text')}.textContent) && /\\d/.test(${find('#r-pitch')}.textContent)`, 10000);
  // three.js sizes the canvas (300 pixels wide by default) once the 3D view is running.
  const drawn = streams && await tab.waitFor(`${find('#scene')}.width > 300 && ${find('#scene-fallback')}.hidden`, 10000);
  record(`${mode}: the sensor demo loads and follows its simulated phone`, drawn && !tab.problems.length,
    cap([...(streams ? [] : [`status: ${await text('#status-text')}`]), ...(drawn || !streams ? [] : ['no 3D view']), ...new Set(tab.problems)], 3));

  const box = await tab.eval(`(() => {
    const app = ${find('.app')}?.getBoundingClientRect(), header = document.querySelector('.myst-top-nav')?.getBoundingClientRect();
    return app && header && { app: [app.left, app.top, app.right, app.bottom].map(Math.round).join(' '), room: [0, header.bottom, innerWidth, innerHeight].map(Math.round).join(' '),
      page: document.documentElement.scrollHeight - innerHeight };
  })()`);
  record(`${mode}: the sensor demo fills the window below the site's header`, !!box && box.app === box.room && box.page <= 0,
    box ? `it is at ${box.app}, the room at ${box.room}, and the page scrolls ${box.page}px` : 'no demo or no header');

  await click('#btn-connect');
  const code = await tab.waitFor(`${find('#qr')}?.dataset.uri === 'sensorlogger://sandbox/stand-in' && ${find('#qr')}.width > 100`, 15000);
  await tab.eval('window.standPhone?.()');
  const follows = code && await tab.waitFor(`${find('#r-pitch')}.textContent === '+30.0°' && /^Heading (0|360)°$/.test(${find('#chip-heading')}.textContent)`, 10000);
  const asked = await tab.eval(`window.phoneHeard?.find((m) => m.type === 'start')?.sensors.join(' ')`);

  await click('#btn-help');
  const place = `${find('.app')}?.parentNode.parentNode`; // the element the theme made for the widget
  await tab.eval(`window.demoPlace = ${place}; import('/demos/sensor-logger/ui.mjs').then((ui) => { window.demoColors = ui.C; }); 0`);
  const switched = [];
  for (const theme of ['dark', 'light']) {
    await tab.eval(`document.querySelector('.myst-theme-button')?.click()`);
    const ok = await tab.waitFor(`document.documentElement.classList.contains('dark') === ${theme === 'dark'} && ${place} !== window.demoPlace
      && window.demoColors?.bg === getComputedStyle(document.documentElement).getPropertyValue('--myst-color-bg').trim()`, 5000);
    await sleep(1500); // longer than the demo runs on without a page
    const now = await tab.eval(`({ phone: window.phoneLine?.open, status: ${find('#status-text')}?.textContent, dialog: ${find('#dlg-help')}?.matches(':modal') })`);
    if (!ok) switched.push(`${theme}: the widget or its colors stayed as they were`);
    if (!now?.phone || !/^Streaming/.test(now.status)) switched.push(`${theme}: the phone was dropped (${now?.status})`);
    if (!now?.dialog) switched.push(`${theme}: the open dialog was lost`);
    await tab.eval(`window.demoPlace = ${place}; 0`);
  }
  await click('#help-close');
  record(`${mode}: the sensor demo changes theme without dropping the phone`, !!follows && !switched.length, follows ? switched.join('; ') : 'no phone connected');

  await tab.eval('window.phoneLine?.close()');
  const again = follows && await tab.waitFor(`!${find('#card-pair')}.hidden`, 5000);
  const problems = [
    ...(code ? [] : ['no QR code']), ...(follows || !code ? [] : [`asked for: ${asked}; pitch ${await text('#r-pitch')}, ${await text('#chip-heading')}, status ${await text('#status-text')}`]),
    ...(again || !follows ? [] : ['no QR code after the phone left']), ...new Set(tab.problems),
  ];
  record(`${mode}: a phone can connect to the sensor demo by QR code, and stream`, problems.length === 0, cap(problems, 3));

  // Only `make dev` changes pages without a full load, which ends everything anyway.
  if (mode === 'dev') {
    await tab.eval('window.standPhone?.()');
    const back = follows && await tab.waitFor(`/^Streaming/.test(${find('#status-text')}.textContent)`, 5000);
    const other = (await openDemos(tab)).find((page) => !page.includes('sensor-logger'));
    const left = await tab.click(ORIGIN + other);
    const stopped = back && await tab.waitFor('window.phoneLine?.open === false', 5000);
    await tab.eval('history.back()');
    const fresh = await tab.waitFor(`${find('#card-start')}?.hidden === false && ${find('#status-text')}.textContent === 'Not connected'
      && ${demo}.querySelectorAll('input[name=filter]').length === 4 && ${find('#scene')}.width > 300`, 10000);
    record('dev: leaving the sensor demo disconnects the phone, and coming back starts afresh', !!(left.sameDocument && stopped && fresh) && !tab.problems.length,
      cap([...(left.sameDocument ? [] : ['the link did not change pages in place']), ...(stopped ? [] : ['the phone stayed connected']), ...(fresh ? [] : ['no working demo on return']), ...new Set(tab.problems)], 3));
  }
  await tab.send('Page.removeScriptToEvaluateOnNewDocument', { identifier: result.identifier });
}

// ------------------------------------------- the phonetics demo (demos/chimera_voice_demo)

/** What the demo teaches, without a browser: how texts are transcribed, how each sound is
 *  classified, and which sound and word a change of one feature leads to. The voice must also
 *  make the sounds the way they're classified, or the picture of the mouth would contradict it. */
async function checkPhonetics() {
  const file = (name) => readFileSync(join(ROOT, 'demos', 'chimera_voice_demo', 'chimera', name));
  const engine = await Chimera.load(await WebAssembly.compile(file('chimera.wasm')));
  const dictionary = gunzipSync(file('dictionary.txt.gz')).toString();
  engine.call('g2pLoad', { text: dictionary });
  const read = (text) => phonetics.transcribe(engine.call('g2pPhrases', { text, lang: 'en' }), (word) => engine.call('g2pWord', { word, reduce: true }));
  const ipa = (text) => read(text).flatMap(({ words }) => words.map(({ sounds }) => phonetics.ipaOf(sounds))).join(' ');

  const texts = {
    'We sip hot tea.': 'wi ˈsɪp ˈhɑt ˈti',
    'The button is better for her.': 'ðə ˈbʌtən ɪz ˈbɛɾɚ fɚ hɚ', // a tap, but none before [ən]; reduced words
    'A bird sang, “Uh-oh!”': 'ə ˈbɝd ˈsæŋ ˈʌˌʔoʊ',
    'extra judgment': 'ˈɛkstɹə ˈdʒʌdʒmənt', // the stress mark is at the start of the syllable
  };
  const misread = Object.entries(texts).filter(([text, expected]) => ipa(text) !== expected).map(([text]) => `"${text}" is ${ipa(text)}`);
  const unknown = dictionary.split('\n').filter((line, i) => line && i % 40 === 0).map((line) => line.split('\t')[0])
    .filter((word) => engine.call('g2pWord', { word, reduce: true }).some((segment) => !phonetics.SYMBOLS.includes(segment.ipa.replace('g', 'ɡ'))));
  record('phonetics demo: English is transcribed in IPA', !misread.length && !unknown.length, cap([...misread, ...unknown.map((word) => `"${word}" has a sound that the demo doesn't know`)], 4));

  const problems = [], known = new Map();
  for (const symbol of phonetics.SYMBOLS) {
    const description = phonetics.describe(symbol);
    if (known.has(description)) problems.push(`${symbol} and ${known.get(description)} are both a ${description}`);
    known.set(description, symbol);
    for (const { name, part, options } of phonetics.features(symbol)) {
      for (const { value, symbol: other } of options) {
        const there = other && phonetics.features(other).find((row) => row.name === name && row.part === part);
        if (there && there.value !== value) problems.push(`${symbol} with ${name} ${value} becomes ${other}, which is ${there.value}`);
      }
    }
  }
  record('phonetics demo: no two sounds have the same features, and a changed feature leads to a sound that has it', !problems.length, cap(problems, 4));

  const makes = (text, sound, name, value, part = '') => {
    const [{ words: [word] }] = read(text), chosen = word.sounds[sound];
    const { symbol } = phonetics.features(chosen.symbol).find((row) => row.name === name && row.part === part).options.find((option) => option.value === value);
    if (!symbol) return 'no English sound';
    phonetics.change(chosen, symbol);
    return phonetics.wordSaid(word.sounds.map((each) => each.symbol), word.text, dictionary) ?? `[${phonetics.ipaOf(word.sounds)}]`;
  };
  const changes = [
    [['sip', 0, 'Voicing', 'voiced'], 'zip'], [['bat', 0, 'Manner', 'nasal'], 'mat'], [['thin', 2, 'Place', 'velar'], 'thing'], [['hot', 1, 'Backness', 'front'], 'hat'],
    [['sit', 1, 'Tense or lax', 'tense'], 'seat'], [['bait', 1, 'Height', 'low', 'starts'], 'bite'], [['sip', 0, 'Place', 'labiodental'], '[ˈfɪp]'], [['sip', 0, 'Place', 'velar'], 'no English sound'],
  ];
  const wrong = changes.map(([change, expected]) => [change.join(' '), makes(...change), expected]).filter(([, got, expected]) => got !== expected);
  record('phonetics demo: changing one feature of a sound gives the right word', !wrong.length, wrong.map(([change, got, expected]) => `${change}: ${got}, not ${expected}`).join('; '));

  const rate = 16000, step = 128, contrary = [], mouths = {};
  for (const symbol of ['m', 'n', 'ŋ', 'f', 'v', 'θ', 'ð', 's', 'z', 'ʃ', 'ʒ', 'h', 'l', 'ɹ', 'i', 'u', 'ɑ']) {
    const { segments, at } = phonetics.soundAlone(symbol);
    const plan = engine.call('planPhrases', { phrases: [{ segments, intonation: 'flat', pause: 0 }], options: { body: { female: 0, child: 0 }, t0: 0, f0: 110, englishSpeech: true } });
    const voice = new Voice(engine, plan.gestures, rate), middle = (plan.segments[at].t0 + plan.segments[at].t1) / 2;
    let now;
    for (let time = 0; time < middle; time += step / rate) now = voice.next(step);
    voice.free();
    const mouth = mouths[symbol] = Object.fromEntries(ARTICULATORS.map((name, i) => [name, now.mouth[i]]));
    const [voiced, place, manner] = phonetics.isVowel(symbol) ? ['voiced'] : phonetics.features(symbol).map(({ value }) => value);
    if ((now.voicing > 0.5) !== (voiced === 'voiced')) contrary.push(`${symbol} is ${voiced}, but the vocal folds ${now.voicing > 0.5 ? '' : 'don’t '}vibrate`);
    if ((mouth.velum > 0.1) !== (manner === 'nasal')) contrary.push(`${symbol}: the velum is ${mouth.velum > 0.1 ? 'down' : 'up'}`);
    if ((mouth.lipAp < 0) !== (place === 'bilabial')) contrary.push(`${symbol}: the lips are ${mouth.lipAp < 0 ? 'closed' : 'open'}`);
    if ((mouth.labiodental > 0.5) !== (place === 'labiodental')) contrary.push(`${symbol}: the lower lip is ${mouth.labiodental > 0.5 ? '' : 'not '}at the teeth`);
  }
  const { i, u, ɑ } = mouths;
  if (!(i.tbY > ɑ.tbY && u.tbY > ɑ.tbY)) contrary.push('the tongue is not lower for ɑ than for i and u');
  if (!(i.tbX > u.tbX)) contrary.push('the tongue is not further forward for i than for u');
  if (!(u.lipProt > i.lipProt)) contrary.push('the lips are not rounder for u than for i');
  record('phonetics demo: the voice makes sounds the way they are classified', !contrary.length, cap(contrary, 4));
}

// Notes what a page plays: how loud each piece of sound is in `heard`, and its players.
const LISTEN = `(() => {
  window.heard = [];
  window.players = [];
  const { start } = AudioBufferSourceNode.prototype;
  window.AudioContext = class extends AudioContext { constructor(...given) { super(...given); players.push(this); } };
  AudioBufferSourceNode.prototype.start = function (...given) {
    const sound = this.buffer.getChannelData(0);
    heard.push(Math.sqrt(sound.reduce((sum, x) => sum + x * x, 0) / sound.length));
    return start.apply(this, given);
  };
})()`;

/** The demo's page. It shows what the reader types in IPA. Playing it moves the mouth and marks
 *  each sound in turn; a sound on its own holds the mouth still. Changing a feature changes the
 *  sound and says the word again. The theme makes the widget again when the reader switches to
 *  dark mode, which must neither stop the voice nor undo the reader's changes. On a phone, the
 *  mouth stays in view while the reader scrolls through the options. Leaving stops the voice. */
async function checkPhoneticsPage(mode, tab) {
  const demo = `[...document.querySelectorAll('.myst-anywidget')].map((e) => e.shadowRoot).find((root) => root?.querySelector('#words'))`;
  const all = (selector) => `[...(${demo}?.querySelectorAll('${selector}') ?? [])]`;
  const texts = (selector) => tab.eval(`${all(selector)}.map((e) => e.textContent.trim())`);
  const shows = (selector, text, timeout = 5000) => tab.waitFor(`${all(selector)}.map((e) => e.textContent.trim()).join(' ') === ${JSON.stringify(text)}`, timeout);
  // Pages can't make sound before a real click.
  const click = (selector, text = '') => tab.send('Runtime.evaluate', { userGesture: true, expression: `${all(selector)}.find((e) => e.textContent.startsWith('${text}'))?.click()` });
  const silent = () => tab.waitFor(`${all('#play')}[0].textContent === 'Play'`, 15000);
  const { result } = await tab.send('Page.addScriptToEvaluateOnNewDocument', { source: LISTEN });
  await tab.goto(`${ORIGIN}/demos/chimera-voice-demo`);

  const problems = [];
  const loaded = await shows('.sounds', 'wi ˈsɪp ˈhɑt ˈti', 15000);
  await tab.eval(`${all('#text')}[0]?.select()`);
  await tab.send('Input.insertText', { text: 'Zoë sips tea, uh-oh' });
  if (loaded && !(await shows('.sounds', 'ˈzoʊi ˈsɪps ˈti ˈʌˌʔoʊ'))) problems.push(`typed "Zoë sips tea, uh-oh", got ${(await texts('.sounds'))?.join(' ')}`);
  record(`${mode}: the phonetics demo shows what the reader types in IPA`, loaded && !problems.length && !tab.problems.length,
    cap([...(loaded ? [] : [`it shows ${JSON.stringify(await texts('.sounds'))}, ${JSON.stringify(await texts('#message'))}`]), ...problems, ...new Set(tab.problems)], 3));

  const box = await tab.eval(`(() => {
    const app = ${all('.app')}[0]?.getBoundingClientRect(), header = document.querySelector('.myst-top-nav')?.getBoundingClientRect();
    return app && header && { app: [app.left, app.top, app.right, app.bottom].map(Math.round).join(' '), room: [0, header.bottom, innerWidth, innerHeight].map(Math.round).join(' '),
      page: document.documentElement.scrollHeight - innerHeight };
  })()`);
  record(`${mode}: the phonetics demo fills the window below the site's header`, !!box && box.app === box.room && box.page <= 0,
    box ? `it is at ${box.app}, the room at ${box.room}, and the page scrolls ${box.page}px` : 'no demo or no header');

  await tab.eval(`${all('#text')}[0]?.select()`);
  await tab.send('Input.insertText', { text: 'We sip hot tea.' });
  await shows('.sounds', 'wi ˈsɪp ˈhɑt ˈti');
  await tab.eval('window.heard = []');
  await click('.phone', 's');
  const alone = await tab.waitFor('window.heard?.length === 1 && heard[0] > 0.05', 5000);
  const tongue = `${all('.tongue')}[0]?.getAttribute('d')`;
  await sleep(100);
  const held = await tab.eval(tongue);
  await sleep(200);
  const still = !!held && !/NaN|undefined/.test(held) && held === await tab.eval(tongue);
  const title = (await texts('#sound h2'))?.[0];
  const labels = await texts('#mouth text');
  record(`${mode}: a sound can be heard on its own, with the mouth held still and its classification`,
    alone && still && title === '[s] Consonant: voiceless alveolar fricative' && labels?.join() === 'Vocal folds apart,alveolar ridge',
    `${alone ? 'heard' : 'silent'}, ${still ? 'still' : 'moving or not drawn'}, ${title}, ${labels?.join(', ')}`);

  const unavailable = await tab.eval(`${all('.option')}.filter((e) => e.disabled).map((e) => e.firstChild.textContent)`);
  await tab.eval('window.heard = []');
  await click('.option', 'voiced');
  const zip = await shows('.sounds', 'wi ˈzɪp ˈhɑt ˈti') && await shows('.spelling', 'we sip zip hot tea');
  const said = zip && await tab.waitFor('heard.length > 0 && heard.some((loudness) => loudness > 0.01)', 5000);
  record(`${mode}: changing one feature of a sound says the new word, and sounds that English doesn't have are unavailable`,
    said && unavailable?.join() === 'bilabial,palatal,velar,labial-velar,nasal,affricate,approximant,lateral approximant,tap/flap',
    `${(await texts('.spelling'))?.join(' ')}, ${said ? 'heard' : 'silent'}; unavailable: ${unavailable?.join(', ')}`);

  // Play the changed text slowly. A watcher in the page notes the sounds as they're marked, and
  // the shapes of the tongue. Halfway through, change the theme.
  await tab.eval(`${all('#slow')}[0]?.click()`);
  await tab.eval(`(() => {
    window.saying = []; window.shapes = new Set();
    const place = ${all('.app')}[0]?.parentNode.parentNode;
    const watch = () => {
      const now = ${all('.saying')}[0]?.textContent;
      if (now && now !== saying.at(-1)) saying.push(now);
      shapes.add(${tongue});
      if (saying.length === 4) window.moved ??= (document.querySelector('.myst-theme-button')?.click(), { from: place });
      requestAnimationFrame(watch);
    };
    watch();
  })()`);
  await click('#play');
  const started = await tab.waitFor(`${all('#play')}[0].textContent === 'Stop'`, 2000);
  const ended = started && await silent();
  const spoken = await tab.eval(`saying.join(' ')`), shapes = await tab.eval('shapes.size');
  record(`${mode}: the phonetics demo says the text while the mouth moves and each sound is marked`, ended && spoken === 'w i z ɪ p h ɑ t i' && shapes > 50, `${spoken}; ${shapes} shapes of the tongue`);
  await sleep(1500); // longer than the demo runs on without a page
  const moved = await tab.eval(`!!window.moved && ${all('.app')}[0]?.parentNode.parentNode !== moved.from && document.documentElement.classList.contains('dark')`);
  await tab.eval('window.heard = []');
  await click('.btn', 'Hear it in');
  const goesOn = await tab.waitFor('heard.length > 0', 5000) && await shows('.sounds', 'wi ˈzɪp ˈhɑt ˈti');
  await tab.eval(`document.querySelector('.myst-theme-button')?.click()`);
  record(`${mode}: the phonetics demo changes theme without losing the reader's changes`, !!moved && goesOn, moved ? `${(await texts('.sounds'))?.join(' ')}` : 'the widget stayed where it was');

  await tab.send('Emulation.setDeviceMetricsOverride', { width: 390, height: 844, deviceScaleFactor: 1, mobile: false });
  await sleep(1000);
  await tab.eval(`${all('.option')}.at(-1)?.scrollIntoView({ block: 'end' })`);
  await sleep(200);
  const phone = await tab.eval(`({ mouth: Math.round(${all('.mouth')}[0]?.getBoundingClientRect().top), header: Math.round(document.querySelector('.myst-top-nav').getBoundingClientRect().bottom),
    scrolled: scrollY, extra: document.documentElement.scrollWidth - innerWidth })`);
  await tab.send('Emulation.clearDeviceMetricsOverride');
  record(`${mode}: on a phone, the mouth stays in view while the reader scrolls through the options`, phone?.scrolled > 100 && phone.mouth === phone.header && phone.extra <= 0, JSON.stringify(phone));

  // Only `make dev` changes pages without a full load, which ends everything anyway.
  if (mode === 'dev') {
    await sleep(1000);
    await click('#play');
    const playing = await tab.waitFor(`players.at(-1)?.state === 'running' && ${all('#play')}[0].textContent === 'Stop'`, 5000);
    const other = (await openDemos(tab)).find((page) => !page.includes('chimera-voice'));
    const left = await tab.click(ORIGIN + other);
    const stopped = playing && await tab.waitFor(`players.every((player) => player.state === 'closed')`, 5000);
    record('dev: leaving the phonetics demo stops the voice', !!(left.sameDocument && stopped) && !tab.problems.length,
      cap([...(left.sameDocument ? [] : ['the link did not change pages in place']), ...(stopped ? [] : [playing ? 'it still runs' : 'it never spoke']), ...new Set(tab.problems)], 3));
  }
  await tab.send('Page.removeScriptToEvaluateOnNewDocument', { identifier: result.identifier });
}

async function main() {
  const modes = process.argv.slice(2).length ? process.argv.slice(2) : ['dev', 'serve'];
  const unknown = modes.filter((mode) => !['dev', 'serve', 'files'].includes(mode));
  if (unknown.length) throw new Error(`Unknown mode(s): ${unknown.join(' ')}. Use dev, serve and/or files.`);

  checkNestedDiagrams();
  checkLeanCopies();
  checkDependencyLists();
  checkStaticPaths();
  checkLogoColor();
  checkInterfaceCut();
  checkAgnosticText();
  checkFoundationNames();
  checkOneDefinitionPerTerm();
  checkPageRightFigures();
  checkFrontmatter();
  checkLabelsAndLinks();
  checkLeanMarkers();
  checkDefinitionEmbeds();
  checkGlossaryTags();
  checkDefinitionBoxes();
  checkTopics();
  checkSepArticles();
  checkWikipediaArticles();
  checkDemoFilters();
  checkDemoStream();
  await checkPhonetics();
  if (modes.length === 1 && modes[0] === 'files') return;
  await checkTaggedGlossary();
  await checkBookIndex();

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
    const books = await checkPages('dev', tabs, (t, report, found) => checkContent('dev', t, report, found));
    await checkLiveReload(tab, server, books);
    checkWidgetWarnings(server);
    await checkDemoPage('dev', tab);
    await checkPhoneticsPage('dev', tab);
    await stopAndCheckPorts(server, 'make dev');
    await checkSubset(tab, books);
  }
  if (modes.includes('serve')) {
    console.log('\n--- make serve');
    const server = await startServe();
    await checkPages('serve', tabs, (t, report, found) => checkContent('serve', t, report, found));
    checkPublishedUrls();
    await checkDemoPage('serve', tab);
    await checkPhoneticsPage('serve', tab);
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

// An error that main() can't catch, such as one inside Node itself
process.on('uncaughtException', async (error) => {
  console.error(error);
  await runCleanups();
  process.exit(1);
});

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
