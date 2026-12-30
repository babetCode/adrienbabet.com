"""Live-reload every book at once, at the same URLs as production.

`myst start` only serves one project, so each book runs its own `myst start`
on hidden ports (3000+ for pages, 3100+ for content), and a small proxy on
http://localhost:8000 sends /<book>/... to that book's server. Links and the
navbar therefore match `make serve` and production.

`myst start` always serves a book at "/", so a small Node preload
(_build/dev-baseurl.cjs, loaded through NODE_OPTIONS) moves each book under
its /<book> prefix: it restores BASE_URL (which `myst start` drops) and sets
the router's basename, which the theme compiled in as "/". The basename is
patched in memory as the theme loads; no theme files are changed.

MyST doesn't watch static/ (including static/css/styles.css), and ignores changes to files
it includes from outside a book, such as shared/glossary.md. So this script watches both,
and touches shared/site-url.yml (which every book extends) to make every book reload.

Usage (from the repo root; `make dev` runs this):
    uv run scripts/dev.py             # every book
    uv run scripts/dev.py math home   # only some books
"""

import http.client
import http.server
import mimetypes
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit

from build import BOOKS, DEMOS, HOME, ROOT, ensure_shared_theme, write_nav

PORT = int(os.environ.get("PORT") or 8000)
ALL = [HOME] + [folder for folder, _ in BOOKS]
PREFIXED = {folder for folder, _ in BOOKS}  # home lives at /, the others at /<book>/
APP_PORT = {book: 3000 + i for i, book in enumerate(ALL)}
CONTENT_PORT = {book: 3100 + i for i, book in enumerate(ALL)}

NAV_FILE = ROOT / "shared" / "site-url.yml"
PRELOAD = ROOT / "_build" / "dev-baseurl.cjs"
MSU_MENU = ROOT / "static" / "msu-menu" / "msu-menu.html"
# Data files fetched by pages (e.g. the Mermaid widget's diagrams), served at /data/ as
# build.py copies them into _site/data/.
DATA = ROOT / "static" / "data"
# Each book's glossary.md includes this. MyST 1.15 sees it change but skips it, because
# its path relative to the book ("../../shared/glossary.md") starts with a dot.
GLOSSARY = ROOT / "shared" / "glossary.md"
# Hidden: MyST's startup banner (it advertises the hidden ports), per-request
# logs from the theme servers, and Node's deprecation warnings.
NOISE = ("Warning", "trace-warnings", "Server started on port", "http://localhost:3", "💌")
# MyST 1.15 re-runs its widget-asset step on a rebuilt page, which by then points at the
# hashed copy ("/mermaid-<hash>.mjs"), and warns it can't find it. The copy is there and the
# widget works, so hide only that warning: a real one names a relative path.
HASHED_ASSET = re.compile(r"Cannot find asset for '\w+' \"/[^/\"]+-[0-9a-f]{32}\.\w+\"")
PRELOAD_JS = """\
// Written by dev.py. `myst start` serves every book at "/", so move this book
// under its /<book> prefix: restore BASE_URL (which `myst start` drops) and
// set the router's basename, which the theme compiled in as "/". The basename
// is patched in memory as the theme loads; the theme's files are not changed.
const base = process.env.MYST_DEV_BASE_URL;
const { registerHooks } = require("node:module");
if (base && !registerHooks) {
  console.error(`[dev] Node ${process.version} is too old to set the ${base} prefix; use Node 22.15+.`);
} else if (base) {
  process.env.BASE_URL = base;
  registerHooks({
    load(url, context, nextLoad) {
      const result = nextLoad(url, context);
      if (/\\/server-build-[^/]*\\.js$/.test(url) && result.source != null) {
        const source = String(result.source);
        result.source = source.replace(/\\bbasename=`\\/`/, `basename=${JSON.stringify(base)}`);
        if (result.source === source) {
          console.error(`[dev] Could not set the router basename; links may be missing the ${base} prefix.`);
        }
      }
      return result;
    },
  });
}
"""
HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "trailers", "transfer-encoding", "upgrade",
}

running: list[str] = []


def owner(path: str) -> str:
    """Which app serves a path: a prefixed book, the msu-menu page, a demo, or home."""
    first = path.split("/")[1].removesuffix(".data") if path.startswith("/") else ""
    if first in PREFIXED or first in ("msu-menu", "demos"):
        return first
    return HOME


def data_to_page(path: str, query: str) -> str:
    """The page a router data request is for: /_root.data -> /, /math/_.data ->
    /math/, /math/glossary.data -> /math/glossary (dropping the router's _routes)."""
    if path == "/_root.data":
        page = "/"
    elif path.endswith("/_.data"):
        page = path.removesuffix("_.data")
    else:
        page = path.removesuffix(".data")
    params = [(k, v) for k, v in parse_qsl(query, keep_blank_values=True) if k != "_routes"]
    return page + (f"?{urlencode(params)}" if params else "")


def log(message: str) -> None:
    print(f"[dev] {message}", flush=True)


def port_in_use(port: int) -> bool:
    try:
        socket.create_connection(("localhost", port), timeout=0.3).close()
        return True
    except OSError:
        return False


def start_book(book: str) -> subprocess.Popen:
    env = {**os.environ}
    env["NODE_OPTIONS"] = f'{env.get("NODE_OPTIONS", "")} --require "{PRELOAD}"'.strip()
    if book in PREFIXED:
        env["MYST_DEV_BASE_URL"] = f"/{book}"
    else:
        env.pop("MYST_DEV_BASE_URL", None)
    proc = subprocess.Popen(
        ["myst", "start", "--port", str(APP_PORT[book]), "--server-port", str(CONTENT_PORT[book])],
        cwd=ROOT / "sites" / book,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=True,  # own process group, so stop_books() can stop its whole tree
    )
    threading.Thread(target=relay_output, args=(book, proc), daemon=True).start()
    return proc


def relay_output(book: str, proc: subprocess.Popen) -> None:
    for line in proc.stdout:
        line = line.rstrip()
        if line.strip() and not any(noise in line for noise in NOISE) and not HASHED_ASSET.search(line):
            print(f"[{book}] {line}", flush=True)


def wait_until_ready(book: str, proc: subprocess.Popen, timeout: float = 180) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"{book} stopped while starting (exit code {proc.returncode}); see its output above.")
        try:
            conn = http.client.HTTPConnection("localhost", APP_PORT[book], timeout=5)
            conn.request("GET", f"/{book}/" if book in PREFIXED else "/")
            conn.getresponse().read()
            conn.close()
            return
        except OSError:
            time.sleep(0.3)
    raise SystemExit(f"{book} did not start within {timeout:.0f}s.")


def stop_books(procs: dict[str, subprocess.Popen]) -> None:
    def signal_all(sig: int) -> None:
        for proc in procs.values():
            try:
                os.killpg(proc.pid, sig)
            except (ProcessLookupError, PermissionError):
                pass

    signal_all(signal.SIGTERM)
    deadline = time.monotonic() + 5
    for proc in procs.values():
        try:
            proc.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pass
    # Theme servers can outlive their parent, so always sweep the groups.
    signal_all(signal.SIGKILL)


def watch_static_and_glossary() -> None:
    def snapshot() -> dict:
        files = [*(ROOT / "static").rglob("*"), GLOSSARY]  # static/ includes css/styles.css
        return {f: f.stat().st_mtime_ns for f in files if f.is_file()}

    seen = snapshot()
    while True:
        time.sleep(0.25)
        now = snapshot()
        if now != seen:
            seen = now
            log("static/ or the shared glossary changed; reloading every book")
            os.utime(NAV_FILE)


class Proxy(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.handle_request()

    do_HEAD = do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = do_GET

    def handle_request(self) -> None:
        path, sep, query = self.path.partition("?")
        if path.endswith(".data") and self.leaves_book(path):
            return self.reload_document(data_to_page(path, query))
        # The router fetches a book's index page data as /<book>.data.
        book = path.split("/")[1].removesuffix(".data")
        if book in PREFIXED:
            if path == f"/{book}":
                return self.redirect(f"/{book}/{sep}{query}")
            if book not in running:
                return self.not_running(book)
            return self.forward(book, self.path)
        if path == "/msu-menu":
            return self.redirect("/msu-menu/")
        if path in ("/msu-menu/", "/msu-menu/index.html"):
            return self.send_file(MSU_MENU)
        if path.startswith("/data/"):
            return self.send_static(DATA, path.removeprefix("/data/"))
        if path.startswith("/demos/"):
            demo, slash, relative = path.removeprefix("/demos/").partition("/")
            if demo in DEMOS and not slash:
                return self.redirect(f"{path}/")
            if demo in DEMOS:
                return self.send_static(DEMOS[demo], relative or "index.html")
        if HOME in running:
            return self.forward(HOME, self.path)
        if path == "/":
            return self.redirect(f"/{running[0]}/")
        # Theme files (/_assets/...) are the same for every book; without home,
        # fetch them from another book, which serves them under its prefix.
        return self.forward(running[0], f"/{running[0]}{self.path}")

    def forward(self, book: str, upstream_path: str) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP_BY_HOP}
        try:
            conn = http.client.HTTPConnection("localhost", APP_PORT[book], timeout=120)
            conn.request(self.command, upstream_path, body=body, headers=headers)
            resp = conn.getresponse()
        except OSError as error:
            return self.send_text(502, f"Could not reach the {book} server: {error}")
        try:
            self.send_response_only(resp.status, resp.reason)
            for key, value in resp.getheaders():
                if key.lower() in HOP_BY_HOP:
                    continue
                if key.lower() == "location" and book in PREFIXED:
                    value = self.prefix_location(book, value)
                self.send_header(key, value)
            self.send_header("Connection", "close")
            self.end_headers()
            if self.command != "HEAD":
                while chunk := resp.read(65536):
                    self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the browser navigated away mid-response
        finally:
            conn.close()

    @staticmethod
    def prefix_location(book: str, location: str) -> str:
        upstream = f"http://localhost:{APP_PORT[book]}"
        if location.startswith(upstream):
            location = location[len(upstream):] or "/"
        if location.startswith("/") and not location.startswith("//"):
            if location != f"/{book}" and not location.startswith(f"/{book}/"):
                location = f"/{book}{location}"
        return location

    def leaves_book(self, data_path: str) -> bool:
        """Whether a router data request asks for a page in a different book
        (or app) than the page that sent it, e.g. clicking Math on home."""
        referer = urlsplit(self.headers.get("Referer") or "")
        if referer.netloc != self.headers.get("Host"):
            return False
        return owner(referer.path) != owner(data_path)

    def reload_document(self, location: str) -> None:
        # A book's router only knows its own pages, so a link to another book
        # must load it as a new page (as the static site does). This is the
        # router's own "redirect, reloading the document" reply to a data request.
        self.send_response(204)
        self.send_header("X-Remix-Redirect", location)
        self.send_header("X-Remix-Status", "302")
        self.send_header("X-Remix-Reload-Document", "true")
        self.end_headers()

    def send_header(self, keyword: str, value: str) -> None:
        if keyword.lower() == "cache-control":
            self.has_cache_control = True
        super().send_header(keyword, value)

    def end_headers(self) -> None:
        # Unless a response says otherwise (the theme's hashed files do), make the
        # browser re-check it, so it never shows a stale copy of a page, e.g. one
        # cached from `make serve` on the same address.
        if not getattr(self, "has_cache_control", False):
            super().send_header("Cache-Control", "no-cache")
        self.has_cache_control = False
        super().end_headers()

    def redirect(self, location: str) -> None:
        self.send_response(302)
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def not_running(self, book: str) -> None:
        books = " ".join(running + [book])
        self.send_text(503, f'{book} isn\'t running. Start it with: make dev BOOKS="{books}"')

    def send_static(self, folder: Path, relative: str) -> None:
        file = (folder / relative).resolve()
        if not file.is_relative_to(folder.resolve()) or not file.is_file():
            return self.send_text(404, f"No such file: {self.path}")
        self.send_file(file, mimetypes.guess_type(file.name)[0] or "application/octet-stream")

    def send_file(self, file, content_type: str = "text/html; charset=utf-8") -> None:
        data = file.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def send_text(self, status: int, text: str) -> None:
        data = text.encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def log_message(self, format: str, *args) -> None:
        pass  # MyST already logs rebuilds; per-request lines are just noise


def main() -> None:
    wanted = sys.argv[1:] or ALL
    unknown = [book for book in wanted if book not in ALL]
    if unknown:
        raise SystemExit(f"Unknown book(s): {' '.join(unknown)}. Choose from: {' '.join(ALL)}")
    running.extend(book for book in ALL if book in wanted)

    busy = [port for port in [PORT] + [p for b in running for p in (APP_PORT[b], CONTENT_PORT[b])] if port_in_use(port)]
    if busy:
        raise SystemExit(
            f"Port(s) {', '.join(map(str, busy))} already in use. "
            "Is another `make dev`, `make serve` or `myst start` running?"
        )

    write_nav(f"http://localhost:{PORT}")
    ensure_shared_theme(running)
    PRELOAD.parent.mkdir(parents=True, exist_ok=True)
    PRELOAD.write_text(PRELOAD_JS)
    http.server.ThreadingHTTPServer.daemon_threads = True
    server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Proxy)

    # Stop cleanly on Ctrl+C, `kill`, or a closed terminal.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    signal.signal(signal.SIGHUP, lambda *_: sys.exit(0))

    procs: dict[str, subprocess.Popen] = {}
    try:
        # One book first: on a cold cache it downloads the shared theme,
        # which the rest then reuse instead of all downloading it at once.
        first, *rest = running
        log(f"starting {first}")
        procs[first] = start_book(first)
        wait_until_ready(first, procs[first])
        if rest:
            log(f"starting {', '.join(rest)}")
        for book in rest:
            procs[book] = start_book(book)
        for book in rest:
            wait_until_ready(book, procs[book])

        threading.Thread(target=server.serve_forever, daemon=True).start()
        threading.Thread(target=watch_static_and_glossary, daemon=True).start()
        log(f"live at http://localhost:{PORT}  ({', '.join(running)}). Ctrl+C to stop.")
        while True:
            for book, proc in procs.items():
                if proc.poll() is not None:
                    raise SystemExit(f"{book} server stopped (exit code {proc.returncode}).")
            time.sleep(0.5)
    except KeyboardInterrupt:
        print()
    finally:
        # make and uv can pass the same Ctrl+C or kill on to this process again;
        # ignore repeats so they can't cut the cleanup short and orphan servers.
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        log("stopping")
        server.server_close()
        stop_books(procs)


if __name__ == "__main__":
    main()
