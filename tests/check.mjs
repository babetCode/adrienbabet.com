#!/usr/bin/env node
// End-to-end checks for `make dev` and `make serve`, run in a real (headless) browser.
//
//   node tests/check.mjs          # check both (this is what `make check` runs)
//   node tests/check.mjs dev      # only `make dev`
//   node tests/check.mjs serve    # only `make serve`
//   node tests/check.mjs files    # only the checks of files below, in seconds: no servers
//
// For each mode it starts the real make target, then:
//   - loads home and every book listed in the navbar, directly
//   - from every book, clicks every navbar link and the logo
//   - in every book, clicks every link to its own pages (sidebar, content)
//   - checks pages tell browsers to re-check them (Cache-Control: no-cache)
//   - surveys every page it finds for content with checks of its own, and checks it
//     wherever it is, so moving, renaming or adding pages needs no change here:
//       - every Mermaid diagram widget draws every node of the .mmd file it loads,
//         from an up-to-date prerendered .svg (`make diagrams`) without freezing the
//         page, sizes nodes and subgraph titles to be read, opens fitted, zooms with its
//         buttons and Ctrl+scroll (not plain scroll), pans by dragging, refits, and
//         recolours for dark mode without losing the view, and opens dark on a dark page
//       - every `:class: dictionary` admonition shows the dictionary icon by its term
//       - the navbar marks the book the page is in (and none on home), across the top and
//         in the sidebar drawer
//   - every diagram under static/data/ that says `%% contains: other.mmd` contains that
//     diagram: its nodes (but its goal and any listed after `except`), with the same
//     labels, classes and arrows
//   - every Lean file a page links to is served as an exact copy of the file Lean checks,
//     and a page whose diagram is cut links to the list of what its goal rests on, which
//     has every Lean name the diagram cites
//   - every `../`-relative path into static/, in every book, resolves from its page
//   - the math book's upper chapters rest on the interface (sites/math/foundations.md,
//     static/data/math/interface.mmd), not on a foundation: no links to a foundation's
//     labels or glossary terms, diagrams that `%% assumes: interface.mmd` and share no node
//     with one that `%% implements: interface.mmd`, and each foundation implements it all
//   - serve only: every URL the math book published still leads to a page, directly or by a
//     redirect in netlify.toml
//   - every glossary term has tags, all from GLOSSARY_TAGS
//   - the tagged-glossary plugin (scripts/tagged-glossary.mjs), on a throwaway MyST project:
//     tags leave terms and anchors as they were, and a list shows the terms with its tags
//   - dev only: edits a page and styles.css and times the open tab's live
//     reload, checks only the edited book rebuilds, runs `make dev BOOKS=<one>`,
//     and checks Ctrl+C-style shutdown leaves nothing running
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
import { connect } from 'node:net';
import { tmpdir } from 'node:os';
import { basename, dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { stamp, stampOf } from '../static/widgets/mermaid/mermaid.mjs';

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
    await tab.send('Page.addScriptToEvaluateOnNewDocument', { source: WATCH_LONG_TASKS });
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

  const pages = [...new Set([...books, ...clicks.filter((c) => c.how).map((c) => c.href)])];
  const beside = recordLater();
  const [outcomes] = await Promise.all([
    onTabs(clickTabs, clicks, async (t, click) => {
      await t.goto(ORIGIN + click.from);
      const result = await t.click(click.href);
      const problems = result.found ? pageProblems(result.state, t, click.base) : ['link not found'];
      if (result.found && !result.settled) problems.push(`did not arrive at ${result.want} (at ${result.state?.path})`);
      return { problems, how: result.sameDocument ? 'in-page' : 'full load' };
    }),
    alongside ? alongside(tab, beside.record, { pages, books }) : null,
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

// ---------------------------------------------- content found on any page, and its checks

// What a page holds that has checks of its own; runs inside the browser. `widgets` and
// `rendered`: anywidgets on the page, and how many have drawn something. `diagrams`: the
// .mmd source of each Mermaid widget (static/widgets/mermaid/), in page order.
// `dictionary`: admonitions with `:class: dictionary`.
const SURVEY = `(() => {
  const hosts = [...document.querySelectorAll('.myst-anywidget')];
  return {
    widgets: hosts.length,
    rendered: hosts.filter((h) => h.shadowRoot && h.shadowRoot.childElementCount).length,
    diagrams: hosts.map((h) => h.shadowRoot && h.shadowRoot.querySelector('.mmd')).filter(Boolean).map((r) => r.dataset.src),
    dictionary: document.querySelectorAll('.myst-admonition.dictionary').length,
  };
})()`;

// The books the navbar marks as current, by path; runs inside the browser. `top`: links in
// the navbar across the top (wide screens), underlined. `drawer`: the same links in the
// sidebar drawer (narrow screens), bold.
const NAV_MARKED = `(() => {
  const marked = (selector, test) => [...document.querySelectorAll(selector)]
    .filter((a) => a.href.startsWith(${JSON.stringify(ORIGIN + '/')}) && test(getComputedStyle(a)))
    .map((a) => new URL(a.href).pathname);
  return {
    top: marked('.myst-top-nav-item a', (s) => s.borderBottomStyle !== 'none' && parseFloat(s.borderBottomWidth) > 0),
    drawer: marked('a.myst-primary-sidebar-item-short', (s) => Number(s.fontWeight) >= 700),
  };
})()`;

/** Visit every page, find what's on it, and check each thing wherever it turns up. */
async function checkContent(mode, tab, report, { pages, books }) {
  const found = { diagrams: 0, dictionary: 0 };
  const navProblems = [];
  for (const page of pages) {
    const state = await tab.goto(ORIGIN + page);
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
      await checkDiagram(mode, tab, report, { page, base, index, src });
      found.diagrams++;
    }
    if (survey.dictionary) {
      await checkDictionaryIcons(mode, tab, report, { page, base });
      found.dictionary += survey.dictionary;
    }
  }
  report(`${mode}: the navbar marks the book each page is in`, navProblems.length === 0,
    navProblems.slice(0, 8).join('; ') + (navProblems.length > 8 ? `; and ${navProblems.length - 8} more` : '') || `${pages.length} pages`);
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
 * (fetched from the server, so it's whatever the page really shows).
 */
async function checkDiagram(mode, tab, report, { page, base, index, src }) {
  const name = `${mode}: ${page} diagram ${src.split('/').pop()}`;
  const response = await fetch(ORIGIN + src).catch(() => null);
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
  else if (missing.length) problems.push(`nodes missing: ${missing.slice(0, 8).join(', ')}`);
  report(`${name} draws in a zoomable widget`, drawn && problems.length === 0, problems.length ? problems.join('; ') : `all ${s0.nodes} nodes`);

  // The page can still scroll and follow links while the diagram loads: no script runs long.
  const longest = tasks.reduce((most, t) => (t.duration > most.duration ? t : most), { start: 0, duration: 0 });
  report(`${name} page stays responsive while it loads`, drawn && longest.duration <= LONG_TASK_LIMIT_MS,
    `longest main-thread task ${Math.round(longest.duration)} ms${longest.duration ? ` at ${(longest.start / 1000).toFixed(1)} s` : ''}`
    + `${longest.duration > LONG_TASK_LIMIT_MS ? ` (limit ${LONG_TASK_LIMIT_MS} ms)` : ''}`);
  // That's because `make diagrams` laid it out ahead of time, into a .svg stamped for this .mmd.
  const svgSrc = src.replace(/\.mmd$/, '.svg');
  const svgResponse = await fetch(ORIGIN + svgSrc).catch(() => null);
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

  // Labels must get readable: zooming in all the way reaches at least the diagram's natural size.
  for (let i = 0; i < 20; i++) await tab.eval(diagramButton('in', index));
  const max = await now();
  report(`${name} zooms in to full-size labels`, max.scale >= 1, `max scale ${max.scale?.toFixed(2)}, fitted ${s0.scale.toFixed(3)}`);

  await tab.eval(diagramButton('fit', index));
  const refit = await now();
  report(`${name} Fit shows the whole diagram again`, Math.abs(refit.scale / s0.scale - 1) < 0.01 && Math.abs(refit.x - s0.x) < 2 && Math.abs(refit.y - s0.y) < 2,
    `scale ${refit.scale?.toFixed(3)} vs ${s0.scale.toFixed(3)}`);

  // Dark mode recolours the diagram in Mermaid's dark theme, keeping the reader's zoom and position.
  await tab.eval(diagramButton('in', index));
  const before = await now();
  await tab.eval(`document.documentElement.classList.toggle('dark')`);
  const rethemed = await tab.waitFor(`(() => { const s = ${diagramState(index)}; return s && s.nodes === ${expected.length} && s.theme !== ${before.theme}; })()`, 10000);
  const dark = await now();
  await tab.eval(`document.documentElement.classList.toggle('dark')`);
  const restored = await tab.waitFor(`(${diagramState(index)})?.theme === ${before.theme}`, 10000);
  report(`${name} follows dark mode and keeps the view`, rethemed && restored && Math.abs(dark.scale / before.scale - 1) < 0.01 && Math.abs(dark.x - before.x) < 2,
    !rethemed ? 'never recoloured' : !restored ? 'never went back to the light theme' : `scale ${before.scale.toFixed(3)} → ${dark.scale?.toFixed(3)}`);
  const leftover = [...tab.problems];
  report(`${name} logs no errors`, leftover.length === 0, leftover.join('; '));

  // On a page that is dark when it opens, the light prerendered SVG shows only once it's
  // recoloured, in the same dark theme as switching to dark mode gives.
  await tab.send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: 'dark' }] });
  try {
    // The theme script prefers a saved `myst:theme` to the colour scheme, and the earlier
    // checks leave "light" saved. Clear it, as for a reader who never picked a theme; the open
    // page can't be relied on to save "dark" before the reload (a long page often doesn't).
    await tab.eval(`localStorage.removeItem('myst:theme')`);
    const darkPage = await tab.goto(ORIGIN + page);
    const shown = await tab.waitFor(`(() => { const s = ${diagramState(index)}; return s && s.nodes === ${expected.length} && s.visible; })()`, 30000);
    const opened = (await tab.eval(diagramState(index))) || {};
    const isDark = await tab.eval(`document.documentElement.classList.contains('dark')`);
    const darkProblems = pageProblems(darkPage, tab, base);
    if (!isDark) darkProblems.push('the page did not open dark');
    if (!shown) darkProblems.push(opened.nodes === expected.length ? 'the diagram stayed hidden' : `${opened.nodes ?? 0} of ${expected.length} nodes`);
    else if (opened.theme !== dark.theme) darkProblems.push('it is not in the dark theme');
    report(`${name} opens in the dark theme on a dark page`, darkProblems.length === 0, darkProblems.join('; '));
  } finally {
    await tab.send('Emulation.setEmulatedMedia', { features: [] });
    // The dark page may have saved "dark" meanwhile: put back the "light" the earlier checks
    // left, or the next diagram page opens dark, and its dark-mode check switches it to light.
    await tab.eval(`localStorage.setItem('myst:theme', 'light')`);
  }
}

// --------------- admonitions with `:class: dictionary` show a dictionary icon by their term

// Each `:class: dictionary` admonition on the page: whether it embeds a glossary term, and
// the icon before the term; runs inside the browser. styles.css draws the icon as a CSS
// mask on the bold term's ::before, so it takes the term's colour.
const DICTIONARY_ICONS = `[...document.querySelectorAll('.myst-admonition.dictionary')].map((admonition) => {
  const term = admonition.querySelector('dt > strong');
  if (!term) return null;
  const icon = getComputedStyle(term, '::before');
  return { term: term.textContent.trim(), mask: icon.maskImage || icon.webkitMaskImage, width: parseFloat(icon.width) || 0 };
})`;

async function checkDictionaryIcons(mode, tab, report, { page, base }) {
  const state = await tab.goto(ORIGIN + page);
  const icons = (await tab.eval(DICTIONARY_ICONS)) || [];
  const problems = pageProblems(state, tab, base);
  icons.forEach((icon, i) => {
    if (!icon) return problems.push(`admonition ${i + 1} embeds no glossary term`);
    if (!/^url\("data:image\/svg\+xml/.test(icon.mask || '')) problems.push(`${icon.term}: icon mask is ${icon.mask}`);
    if (!(icon.width > 0)) problems.push(`${icon.term}: icon has no width`);
  });
  report(`${mode}: ${page} dictionary admonitions show the dictionary icon by their term`, icons.length > 0 && problems.length === 0,
    problems.join('; ') || icons.map((icon) => icon.term).join(', '));
}

// ------------------------------------------------------------ nested diagrams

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
  const data = join(ROOT, 'static', 'data');
  const files = readdirSync(data, { recursive: true }).filter((f) => f.endsWith('.mmd'));
  for (const file of files) {
    const text = readFileSync(join(data, file), 'utf8');
    for (const [, inner, except = ''] of text.matchAll(/^%%\s*contains:\s*(\S+\.mmd)(?:\s+except\s+([A-Z0-9_ ]+?))?\s*$/gm)) {
      const left = new Set(except.split(/\s+/).filter(Boolean));
      const name = `diagram ${file} contains ${inner}`;
      const innerPath = join(data, dirname(file), inner);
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
      record(name, !problems.length, problems.slice(0, 12).join('; ') + (problems.length > 12 ? `; and ${problems.length - 12} more` : ''));
    }
  }
}

// A page that a Lean file proves links to a copy of that file under static/data/, which the
// site serves. Each copy must be the file that `make lean-check` checks, byte for byte
// (`make lean-check` copies it).
const LEAN_COPIES = [
  { copy: 'static/data/math/OptimalGain.lean', source: 'lean_proofs/LeanProofs/OptimalGain.lean', page: 'sites/math/kalman/optimal-gain.md' },
  { copy: 'static/data/math/SchurComplement.lean', source: 'lean_proofs/LeanProofs/SchurComplement.lean', page: 'sites/math/linalg.md' },
];
// A diagram that is cut at boundaries comes with the complete list of the Lean constants its
// goal rests on, which `make lean-deps` generates. The page must link to the list, and every
// Lean name that the diagram's own lemma and theorem nodes cite, as in `Lemma (name, name):`,
// must be in it: the diagram must not cite what the goal doesn't use.
const DEPENDENCY_LISTS = [
  { list: 'static/data/math/probabilities-dependencies.tsv', mmd: 'static/data/math/probabilities.mmd', page: 'sites/math/probabilities.md' },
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
  for (const { list, mmd, page } of DEPENDENCY_LISTS) {
    const name = `${list} has every Lean name that ${mmd} cites`;
    record(`${page} links to ${list}`, linksTo(page, list));
    if (!existsSync(join(ROOT, list))) { record(name, false, 'missing: run make lean-deps'); continue; }
    // Each constant, and each of its dotted suffixes, since the diagram may leave out
    // namespaces: ProbabilityTheory.IndepFun.comp is cited as IndepFun.comp.
    const known = new Set();
    for (const line of readFileSync(join(ROOT, list), 'utf8').split('\n')) {
      if (!line || line.startsWith('#')) continue;
      const parts = line.split('\t')[0].split('.');
      for (let i = 0; i < parts.length; i++) known.add(parts.slice(i).join('.'));
    }
    // Only the nodes this diagram adds: those of a diagram it contains are cited from Lean
    // core and Mathlib's construction of ℝ, which the list includes but whose names those
    // diagrams don't spell out.
    const text = readFileSync(join(ROOT, mmd), 'utf8');
    const inner = [...text.matchAll(/^%%\s*contains:\s*(\S+\.mmd)/gm)]
      .flatMap(([, file]) => [...parseMmd(readFileSync(join(ROOT, dirname(mmd), file), 'utf8')).nodes.keys()]);
    const missing = [];
    for (const [id, label] of parseMmd(text).nodes) {
      if (inner.includes(id)) continue;
      const cited = label.replace(/<br\/>/g, ' ').match(/^\(\[(?:Lemma|Theorem) \(([^)]*)\)/);
      if (!cited) continue;
      for (const lean of cited[1].split(',').map((s) => s.trim())) if (!known.has(lean)) missing.push(`${id}: ${lean}`);
    }
    record(name, !missing.length, missing.slice(0, 12).join('; '));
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
// Upper pages (paths in sites/math) and glossary terms (in lowercase) not yet rewritten
// against the interface. Each is a gap to close: the list empties as they are.
const NOT_YET_INDEPENDENT = new Set([]);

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

/** The glossary terms a text shows or links to, in lowercase. */
const termsUsed = (text) => new Set([
  ...[...text.matchAll(/\{term\}`([^`]*)`/g)].map(([, t]) => (t.match(/<([^>]*)>\s*$/)?.[1] ?? t).trim().toLowerCase()),
  ...[...text.matchAll(/#term-([^)\s\n][^)\n]*?)\s*(?:\)|\n)/g)].map(([, t]) => t.trim().toLowerCase()),
]);

/** The diagrams a page draws, as paths from the repo root. */
const diagramsOf = (page) => [...readFileSync(join(ROOT, page), 'utf8').matchAll(/"src":\s*"\/data\/([^"]+\.mmd)"/g)]
  .map(([, file]) => join('static', 'data', file));

function checkInterfaceCut() {
  const pages = readdirSync(join(ROOT, MATH), { recursive: true })
    .filter((f) => f.endsWith('.md') && !f.split('/').includes('_build') && f !== 'glossary.md');
  const inFoundation = (page) => page.startsWith('foundations/');
  const upper = pages.filter((p) => p !== 'foundations.md' && !inFoundation(p));
  const exempt = (name) => NOT_YET_INDEPENDENT.has(name);
  const read = (page) => readFileSync(join(ROOT, MATH, page), 'utf8');

  // Labels on the foundations' pages.
  const labels = new Map();
  for (const page of pages.filter(inFoundation)) {
    for (const [, label] of read(page).matchAll(/^\(([^)\s]+)\)=\s*$/gm)) labels.set(label, page);
  }
  const terms = glossaryTerms();
  const isFoundationTerm = (name) => (terms.get(name)?.tags || []).some((t) => FOUNDATION_TAGS.includes(t));

  const pageProblems = [];
  for (const page of upper.filter((p) => !exempt(p))) {
    const text = read(page);
    const reached = [...new Set([...text.matchAll(/\]\(#([^)\s]+)\)/g)].map(([, l]) => l))].filter((l) => labels.has(l));
    if (reached.length) pageProblems.push(`${page} links to ${reached.map((l) => `${l} (${labels.get(l)})`).join(', ')}`);
    const shown = [...termsUsed(text)].filter(isFoundationTerm);
    if (shown.length) pageProblems.push(`${page} shows foundation terms ${shown.join(', ')}`);
  }
  record('upper math pages rest on the interface, not on a foundation', !pageProblems.length,
    pageProblems.slice(0, 8).join('; ') + (pageProblems.length > 8 ? `; and ${pageProblems.length - 8} more` : ''));

  const termProblems = [];
  for (const [name, { text }] of terms) {
    if (isFoundationTerm(name) || exempt(name)) continue;
    const reached = [...termsUsed(text)].filter(isFoundationTerm);
    if (reached.length) termProblems.push(`${name} → ${reached.join(', ')}`);
  }
  record('glossary terms outside the foundations link to no foundation term', !termProblems.length,
    termProblems.slice(0, 8).join('; ') + (termProblems.length > 8 ? `; and ${termProblems.length - 8} more` : ''));

  // Diagrams.
  const mmd = (file) => readFileSync(join(ROOT, file), 'utf8');
  const says = (file, verb) => new RegExp(`^%%\\s*${verb}:\\s*interface\\.mmd\\s*$`, 'm').test(mmd(file));
  const all = readdirSync(join(ROOT, 'static', 'data'), { recursive: true })
    .filter((f) => f.endsWith('.mmd')).map((f) => join('static', 'data', f));
  const iface = existsSync(join(ROOT, INTERFACE_MMD)) ? parseMmd(mmd(INTERFACE_MMD)) : null;
  record(`${INTERFACE_MMD} exists`, !!iface);
  const implementers = all.filter((f) => says(f, 'implements'));
  const goalOf = (d) => new Set([...d.classes].filter(([, c]) => c === 'goal').map(([id]) => id));

  for (const page of upper.filter((p) => !exempt(p))) {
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
      record(name, !problems.length, problems.slice(0, 12).join('; ') + (problems.length > 12 ? `; and ${problems.length - 12} more` : ''));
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
    record(name, !problems.length, problems.slice(0, 12).join('; ') + (problems.length > 12 ? `; and ${problems.length - 12} more` : ''));
  }

  for (const section of FOUNDATIONS) {
    const page = `${section}.md`;
    const drawn = existsSync(join(ROOT, MATH, page)) ? diagramsOf(join(MATH, page)) : [];
    record(`${MATH}/${page} draws a diagram that implements the interface`, drawn.some((f) => implementers.includes(f)),
      existsSync(join(ROOT, MATH, page)) ? drawn.join(', ') || 'no diagram' : 'page missing');
  }
}

// URLs the math book published before a move. Each must still lead to a page of the built
// site, directly or by a redirect in netlify.toml, which Netlify applies in production only.
const PUBLISHED_URLS = [
  '/math/numbers', '/math/numbers/foundations', '/math/numbers/naturals', '/math/numbers/integers',
  '/math/numbers/rationals', '/math/numbers/classes', '/math/numbers/cauchy', '/math/numbers/reals',
  '/math/linalg', '/math/linalg/lists', '/math/linalg/finsets', '/math/linalg/matrices',
  '/math/linalg/blocks', '/math/linalg/schur',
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
  'number systems', 'measure theory', 'probability theory', 'kalman filtering', 'linear algebra',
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
    problems.slice(0, 12).join('; ') + (problems.length > 12 ? `; and ${problems.length - 12} more` : '') || `${terms.length} terms`);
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

/** Build TAGGED_FIXTURE with MyST and check what the plugin made of it. */
async function checkTaggedGlossary() {
  const dir = await mkdtemp(join(tmpdir(), 'tagged-glossary-'));
  try {
    for (const [file, text] of Object.entries(TAGGED_FIXTURE)) writeFileSync(join(dir, file), text);
    // Share the books' theme cache, as scripts/build.py does, so MyST doesn't download it again.
    mkdirSync(join(ROOT, '_build', 'templates'), { recursive: true });
    mkdirSync(join(dir, '_build'));
    symlinkSync(join(ROOT, '_build', 'templates'), join(dir, '_build', 'templates'));
    const build = spawnSync('myst', ['build', '--site'], { cwd: dir, encoding: 'utf8', timeout: 240000 });
    const output = `${build.stdout}${build.stderr}`;
    const content = join(dir, '_build', 'site', 'content');
    if (!existsSync(join(content, 'lists.json'))) {
      record('tagged-glossary: MyST builds a page that uses it', false, output.trim().split('\n').slice(-5).join(' | '));
      return;
    }
    const walk = (node, out = []) => (out.push(node), (node.children || []).forEach((c) => walk(c, out)), out);
    const textOf = (node) => node.value ?? (node.children || []).map(textOf).join('');
    const page = (name) => walk(JSON.parse(readFileSync(join(content, `${name}.json`), 'utf8')).mdast);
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
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
}

// --------------------------------------------------------------------- main

async function main() {
  const modes = process.argv.slice(2).length ? process.argv.slice(2) : ['dev', 'serve'];
  const unknown = modes.filter((mode) => !['dev', 'serve', 'files'].includes(mode));
  if (unknown.length) throw new Error(`Unknown mode(s): ${unknown.join(' ')}. Use dev, serve and/or files.`);

  checkNestedDiagrams();
  checkLeanCopies();
  checkDependencyLists();
  checkStaticPaths();
  checkInterfaceCut();
  checkGlossaryTags();
  if (modes.length === 1 && modes[0] === 'files') return;
  await checkTaggedGlossary();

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
    await stopAndCheckPorts(server, 'make dev');
    await checkSubset(tab, books);
  }
  if (modes.includes('serve')) {
    console.log('\n--- make serve');
    const server = await startServe();
    await checkPages('serve', tabs, (t, report, found) => checkContent('serve', t, report, found));
    checkPublishedUrls();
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
