# Shortcuts for building and previewing the multi-book site.
#
#   make build                   build every book into _site/   (like `myst build --html`)
#   make serve                   build, then serve _site/ at http://localhost:8000
#   make start BOOK=philosophy   live-reload one book           (like `myst start`)
#   make clean                   remove all build output        (like `myst clean`)
#
# Books live in sites/<book>/. BOOK defaults to home.

BOOK ?= home
PORT ?= 8000

.PHONY: help build serve start clean

help:
	@sed -n '3,9p' Makefile | sed 's/^# \{0,1\}//'

build:
	uv run scripts/build.py

serve: build
	@echo "Serving _site/ at http://localhost:$(PORT) (Ctrl+C to stop)"
	uv run python -m http.server -d _site $(PORT)

start:
	@test -d sites/$(BOOK) || { echo "No book named '$(BOOK)'. Choose from: $$(ls sites | tr '\n' ' ')"; exit 1; }
	uv run scripts/build.py --nav-only
	cd sites/$(BOOK) && uv run myst start

clean:
	rm -rf _site _build sites/*/_build shared/site-url.yml
