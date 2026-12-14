# Shortcuts for building and previewing the multi-book site.
#
#   make setup                   install everything: Python, MyST and Node (uv), Mathlib (lake)
#   make dev                     live-reload every book at http://localhost:8000
#   make dev BOOKS="math home"   live-reload only some books
#   make build                   build every book into _site/   (like `myst build --html`)
#   make serve                   build, then serve _site/ at http://localhost:8000
#   make clean                   remove all build output        (like `myst clean`)
#   make check                   test dev + serve end to end in a headless browser
#   make diagrams                lay out each static/data/**/*.mmd into a .svg to commit
#   make lean-check              check the Lean proofs and the names in the pages' `% lean:`
#                                markers, and copy OptimalGain.lean and SchurComplement.lean
#                                for the site
#   make lean-deps               list what the probabilities goal rests on, into a .tsv to commit
#
# Needs uv and elan installed; `make setup` gets the rest, at the versions pinned in
# uv.lock and lean_proofs/.
#
# Books live in sites/<book>/. `make dev` serves them at the same URLs as production.

BOOKS ?=
PORT ?= 8000

.PHONY: help setup dev build serve clean check diagrams lean-check lean-deps

help:
	@sed -n '3,17p' Makefile | sed 's/^# \{0,1\}//'

# uv installs Python, MyST and Node (the nodejs-wheel dev dependency) into .venv; lake
# downloads Mathlib's prebuilt files, so the first `make lean-check` doesn't compile it.
setup:
	uv sync
	cd lean_proofs && lake exe cache get

dev:
	PORT=$(PORT) uv run scripts/dev.py $(BOOKS)

build:
	uv run scripts/build.py

serve: build
	PORT=$(PORT) uv run scripts/serve.py

clean:
	rm -rf _site _build sites/*/_build shared/site-url.yml

check:
	uv run node tests/check.mjs

diagrams:
	uv run node scripts/render_diagrams.mjs

# The `% lean:` markers name Lean declarations; scripts/lean-markers.mjs writes a file that
# fails on any name Mathlib and LeanProofs don't declare.
lean-check:
	cd lean_proofs && lake build --wfail
	mkdir -p lean_proofs/.lake/markers
	uv run node scripts/lean-markers.mjs lean_proofs/.lake/markers/Markers.lean
	cd lean_proofs && lake env lean .lake/markers/Markers.lean
	cp lean_proofs/LeanProofs/OptimalGain.lean static/data/math/OptimalGain.lean
	cp lean_proofs/LeanProofs/SchurComplement.lean static/data/math/SchurComplement.lean

# Writes static/data/math/probabilities-dependencies.tsv.
lean-deps:
	cd lean_proofs && lake env lean scripts/DependencyList.lean
