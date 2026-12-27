# Handoff: tag the remaining math chapters for the topic index

## Goal

The math book has a topic index (`sites/math/term-index.md`). Each entry should link to every
place in the book that discusses the topic. Linear algebra is tagged and Adrien likes the
result. **Tag the other chapters the same way, one chapter at a time, and stop after each one
for Adrien's review.**

The rules are in `STYLEGUIDE.md`, under "Topic index" and "Labels". Read them first. This file
covers only what they don't.

## Where things stand

Everything works, and nothing is committed. Don't commit unless Adrien asks.

- `scripts/book-index.mjs` is the plugin: the `{topics}` role, automatic heading labels, `{term}`
  links to definition boxes, and the index page. The remaining chapters shouldn't need changes
  to it.
- All 508 definition boxes are in the index already. Your work is the headings, results and
  introductions.
- Linear algebra has 51 tagged places. Use it as the model:
  `grep -rn '{topics}' sites/math/linalg`.

## What's left

In this suggested order, which leaves the foundations until last:

- [x] **Real analysis** (`real-analysis/`, called Calculus until its rewrite): 27 headings, 36 results
- [ ] **Measure and integration** (`measure/`): 15 headings, 25 results
- [ ] **Probabilities** (`probabilities/`): 14 headings, 24 results
- [ ] **Kalman filter** (`kalman.md`, `kalman/`): 27 headings, 33 results
- [ ] **Landing page and interface** (`index.md`, `foundations.md`): 22 headings, 21 results
- [ ] **Set theory** (`foundations/set-theory/`): 25 headings, 54 results
- [ ] **Type theory** (`foundations/type-theory.md`, `foundations/type-theory/`): 16 headings, 107 results

The counts show the size of each chapter, not how many tags it needs. Linear algebra has 41
headings and 52 results.

## How to do a chapter

1. **Read the pages, not just their titles.** Introductions and the first paragraph of a section
   often say what it is really about. For example, "Gram matrices" is also about covariance
   matrices, which its title doesn't show.
2. **List the topics and subtopics already in use**, and reuse their wording:
   `grep -rhoE '\{topics\}`[^`]*`' sites/math --include='*.md' --exclude-dir=_build | sort -u`
3. **Add the tags.** Where a place is about one side of a big topic, use a subtopic, such as
   `Determinant; of a product`.
4. **Add new topics that aren't glossary terms to `INDEX_TOPICS`** in `tests/check.mjs`. These are
   mostly results known by name, such as the Bolzano–Weierstrass theorem, the Extreme value
   theorem and the Cramér–Rao bound. Check the glossary first: a glossary term can't be in the
   list, and neither can a topic no page uses.
5. **Look again at the chapters already tagged.** A new topic may also have a place there.
6. **Check it** (see below), then look up a few of the chapter's topics on the index page as a
   reader would.
7. **Tell Adrien** which topics you added to `INDEX_TOPICS` and any choices you weren't sure of,
   then stop.

## Watch out for

- **Pages without headings.** `kalman/sequential.md`, `probabilities/square-integrable.md` and
  four long type theory pages (`naturals`, `integers`, `rationals`, `cauchy`) have none. Tag their
  results; don't add headings for the index's sake.
- **Chapter overviews** (`real-analysis.md`, `measure.md`, `probabilities.md`, `linalg.md`) mostly say what
  is coming. The overview of linear algebra has no tags.
- **Don't change a written label** without asking Adrien.

## Terms the foundations define for themselves

Adrien decided that a foundation's version of a term is also listed under the plain term, so
"Natural number" has the subtopics "in ZFC" and "in Lean". The plugin does this for every
definition box whose plain term is in the glossary, so don't tag for it.

When you tag a heading or result about such a construction, use the same subtopics, as in
`Natural number; in ZFC`. If the plain term isn't in the glossary, use the foundation's term.

## Checking

- `node tests/check.mjs files` takes seconds and needs no servers. Run it with
  `uv run node tests/check.mjs files` after each page. It catches unknown topics, misplaced tags
  and clashing labels.
- `make check` is the full check. It needs `make dev` stopped. Adrien often has it running, so
  ask rather than stopping it.
- **Three checks failed before this work and still do.** They're about diagrams, not the index:
  - `kalman.mmd` subgraph titles are readable (in dev and in serve)
  - `interface.mmd` opens in the dark theme (in dev, or in serve when only serve is checked)

Delete this file's contents when every chapter is done.
