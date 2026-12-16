# Handoff: move finite sums above the interface (batch 2)

## Why

`sites/math/foundations.md` and `sites/math/index.md` now say that an item belongs in the
interface only if the two foundations prove it in different ways. A fact that follows from
other items the same way in both belongs above the interface, proved once, in a chapter.

The six finite-sum items break that rule:

- `interface-finite-sums-well-defined`
- `interface-finite-disjoint-unions`
- `interface-finite-sum-laws`
- `interface-sums-over-disjoint-unions`
- `interface-picking-one-term`
- and the vocabulary `interface-def-finite-set` and `interface-def-finite-sum`, which only these
  items use.

Each follows from the definition of a finite sum (add the values along a listing, by recursion
on ℕ) and induction, which are interface notions. They are in the interface only because
Mathlib's `Finset.sum` is a different definition (a fold over a multiset), so the Lean
foundation had to prove the two agree. Above the interface the glossary's definition is
foundation-neutral, and neither foundation needs to say anything about finite sums.

Until this is done, the two pages state a rule that the interface itself breaks.

## State of the repo when this was written

- Batch 1 is done but **not committed**. It changed `shared/glossary.md`, `sites/math/index.md`,
  `sites/math/foundations.md`, `foundations/set-theory.md`, `foundations/set-theory/sets.md`,
  `foundations/type-theory/classes.md` and `foundations/type-theory/kernel.md`, plus the six
  diagrams below and their `.svg` files. Review it first. Batch 1 added the vocabulary
  function, family, relation, power set, function set and one-element set; added the items
  Functions from rules, Power sets, Function sets and A one-element set; and removed the items
  Quotients and Choice.
- `uv run node tests/check.mjs files`: 38 passed, 0 failed.
- The full `make check` (browser part) has **not** run: a `make dev` server was running. Stop
  it, then run `make check`.
- `make lean-check` has **not** run. Batch 1 added the `% lean:` names `Unit`, `PUnit.unit`,
  `Classical.choose`, `Classical.choose_spec` and `Set`.

## What to do

### 1. A new chapter page for finite sums

Create an upper page, e.g. `sites/math/finite-sums.md`, and put it in `sites/math/myst.yml`
before Linear algebra. Read `STYLEGUIDE.md` first.

Its content, in interface language (no "type", "Lean", "Mathlib", "instance", no inline code;
`tests/check.mjs` enforces this on every page above the foundations):

- the definitions **finite set** and **finite sum** (the glossary terms `Finite set` and
  `Finite sum` already exist and are neutral);
- the pigeonhole principle (two listings of a finite set have the same length);
- sums below a natural number and their laws;
- generalized commutativity (reordering doesn't change a sum);
- the five former items as theorems: finite sums are well defined, finite disjoint unions are
  finite, the laws of finite sums, sums over a disjoint union, picking one term.

Source for the proofs: `sites/math/foundations/set-theory/finite-sums.md`. They are nearly
neutral already, but they lean on ZFC specifics that must be rewritten:

- the natural number n as the set {0, …, n − 1} (use {k ∈ ℕ : k < n} instead);
- "bijection in ZFC" and other `… in ZFC` glossary terms (use neutral terms; add a neutral
  `Bijection` term if needed);
- [Functions by cases](#set-theory-lemma-functions-by-cases) (use the interface items
  Definition by cases and Functions from rules);
- [Induction](#set-theory-theorem-induction) and the ZFC arithmetic and order theorems (use
  the interface item The natural numbers).

Give the page a dependency diagram, e.g. `static/data/math/finite-sums.mmd`, with
`%% assumes: interface.mmd`. Its node IDs must not appear in `set-theory.mmd` or
`type-theory.mmd` (the check forbids sharing nodes with a diagram that implements the
interface), so don't reuse `FSUMZ`, `LEM_PIGEON`, `THM_FSUMZ` and the like. Run
`make diagrams` for the new `.svg`.

### 2. Remove the items from the interface

- In `sites/math/foundations.md`: delete the five items, the vocabulary entries
  `interface-def-finite-set` and `interface-def-finite-sum` and the paragraph under them, and the
  section headings that become empty. Update the frontmatter description and the figure label
  on the page, both of which mention finite sums.
- In all six copies of the interface diagram, delete the nodes `IF_FSUMWD`, `IF_FINSET`,
  `IF_FSUM`, `IF_SUMDISJ`, `IF_SUMPICK`, `IF_FSUMDEF`, `IF_FINITE`, their edges, and their
  `class` entries. The copies, kept identical by hand: `interface.mmd`, `set-theory.mmd`,
  `type-theory.mmd`, `linalg.mmd`, `probabilities.mmd`, `optimal-gain.mmd`, all in
  `static/data/math/`. A short script that edits all six the same way is safer than hand
  edits.

### 3. Repoint what used them

- `sites/math/linalg/matrices.md` and `sites/math/linalg/blocks.md` link to the five items
  (`#interface-finite-sum-laws`, `#interface-picking-one-term`,
  `#interface-sums-over-disjoint-unions`, `#interface-finite-disjoint-unions`). Repoint them to
  the new page's labels.
- In `linalg.mmd`, edges from `PSD`, `PD`, `LEM_BLOCKVEC`, `DOT`, `MATVEC`, `MATMUL`,
  `INVERTIBLE`, `THM_DOT`, `THM_MATMUL`, `THM_MATONE` and `THM_TRANSPOSE` point to `IF_FINITE`,
  `IF_FSUMDEF`, `IF_FSUM`, `IF_FINSET`, `IF_SUMDISJ` or `IF_SUMPICK`. In `probabilities.mmd` and
  `optimal-gain.mmd`, `PR_SINT` and `PR_SIMPLE` point to `IF_FSUMDEF` or `IF_FINITE`. Repoint
  them to the new diagram's nodes. Each diagram that uses them then needs copies of those nodes
  with the same labels, or a reference to them, the same way it handles the interface's nodes.
  Check how `tests/check.mjs` treats a node shared between two diagrams that both assume the
  interface before you choose.

### 4. Strip finite sums from both foundations

**Watch out:** `foundations/type-theory/finsets.md` also defines the Lean sum type
(`type-theory-def-sum-type`, `type-theory-def-sum-elimination`,
`type-theory-lemma-sum-type-injections`). That is the Lean proof of the item **Disjoint
unions**, which stays. Move those three blocks (and their diagram nodes `SUMTYPE`, `SUMELIM`,
`LEM_SUMINJ`) to another Lean page, e.g. `kernel.md` beside `Option` and `Unit`, before
deleting anything. `foundations.md` links to them.

Then, **asking the user before each deletion**:

- `sites/math/foundations/set-theory/finite-sums.md`: everything on it becomes unused.
- `sites/math/foundations/type-theory/finsets.md` and `lists.md`: lists, permutations,
  multisets and finite sets exist there only to build `Finset.sum`. Confirm nothing else in the
  Lean foundation still uses them (reals.mmd has no list nodes).
- Remove their entries in `sites/math/myst.yml`, the nodes in `set-theory.mmd` (`FINITEZ`,
  `LEM_PIGEON`, `NSUMZ`, `LEM_GENCOMM`, `FSUMZ`, `THM_FINSETZ`, `THM_FSUMZ`, …) and in
  `type-theory.mmd` (the "Mathlib: multisets, finite sets and sums" subgraph and the list
  nodes), and their mentions on `foundations/set-theory.md` and `foundations/type-theory.md`
  (page lists, descriptions, figure labels).
- `netlify.toml` redirects `/math/linalg/lists` and `/math/linalg/finsets` to the two Lean
  pages, and `tests/check.mjs` (`PUBLISHED_URLS`) requires every published URL to keep leading
  to a page. Redirect both to the new finite-sums page.
- Glossary terms tagged `set theory` or `type theory` that no page uses any more can be deleted.
  Remove them only after checking with `grep`.

### 5. Verify

- `uv run node tests/check.mjs files` while editing, then the full `make check` with
  `make dev` and `make serve` stopped.
- `make diagrams` for every changed `.mmd`.
- `make lean-check` if any `% lean:` marker moved or changed (the five items carry markers;
  move them to the matching results on the new page).
- `CLAUDE.md`: add a check to `tests/check.mjs` for any new feature, and see it fail before the
  fix. A good one here: no interface item may be proved, in both foundations, only from other
  interface items.

## Decisions for the user

- Should the arithmetic and order on ℕ (in the item The natural numbers) move up too? By the
  same rule they belong above the interface, which would leave the item as zero, the successor,
  induction and recursion. That needs a chapter section proving associativity, commutativity,
  distributivity and the order laws from recursion and induction.
- The new page's name, title and place in the table of contents.
- Whether the foundation pages are deleted outright or kept as reading on how each foundation
  does sums.

## Rules from the user that apply

- Don't rename, move or delete files without asking first.
- Glossary entries are bare definitions, in the same form as their neighbours, with no remarks
  appended. Everything added to the book must read as part of the book for a first-time reader.
- Characterize objects by their properties, not by how they are built.
