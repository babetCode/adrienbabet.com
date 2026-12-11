"""Serve the built site in _site/ at http://localhost:8000 (what `make serve` runs).

Like `python -m http.server`, but every response tells the browser to re-check
it (Cache-Control: no-cache, answered with a quick 304 if unchanged). Without
that, a browser can keep showing pages cached from `make serve` after you
switch to `make dev` on the same address, or the other way around.

Usage (from the repo root):
    uv run scripts/serve.py       # after `uv run scripts/build.py`
    PORT=9000 uv run scripts/serve.py
"""

import functools
import http.server
import os

from build import OUT

PORT = int(os.environ.get("PORT") or 8000)


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def main() -> None:
    handler = functools.partial(Handler, directory=OUT)
    with http.server.ThreadingHTTPServer(("", PORT), handler) as server:
        print(f"Serving _site/ at http://localhost:{PORT} (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print()


if __name__ == "__main__":
    main()
