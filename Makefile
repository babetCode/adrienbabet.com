# Shortcuts for building and previewing the multi-book site.
#
#   make dev                     live-reload every book at http://localhost:8000
#   make dev BOOKS="math home"   live-reload only some books
#   make build                   build every book into _site/   (like `myst build --html`)
#   make serve                   build, then serve _site/ at http://localhost:8000
#   make clean                   remove all build output        (like `myst clean`)
#   make check                   test dev + serve end to end in a headless browser
#   make diagrams                lay out each static/data/**/*.mmd into a .svg to commit
#   make lean-check              check the Lean proofs, and copy OptimalGain.lean for the site
#   make lean-deps               list what the probabilities goal rests on, into a .tsv to commit
#
# Books live in sites/<book>/. `make dev` serves them at the same URLs as production.

BOOKS ?=
PORT ?= 8000

.PHONY: help dev build serve clean check diagrams lean-check lean-deps

help:
	@sed -n '3,13p' Makefile | sed 's/^# \{0,1\}//'

dev:
	PORT=$(PORT) uv run scripts/dev.py $(BOOKS)

build:
	uv run scripts/build.py

serve: build
	PORT=$(PORT) uv run scripts/serve.py

clean:
	rm -rf _site _build sites/*/_build shared/site-url.yml

check:
	node tests/check.mjs

diagrams:
	node scripts/render_diagrams.mjs

lean-check:
	cd lean_proofs && lake build --wfail
	cp lean_proofs/LeanProofs/OptimalGain.lean static/data/math/OptimalGain.lean

# Writes static/data/math/probabilities-dependencies.tsv.
lean-deps:
	cd lean_proofs && lake env lean scripts/DependencyList.lean
