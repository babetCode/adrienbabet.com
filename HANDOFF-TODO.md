# Handoff: make the math book foundation-agnostic above the foundations, and fix frontmatter, links and labels

State as of commit `9132e80` ("shared interface for foundations").

## Read this first

The task is the one the earlier restructure was supposed to finish: **everything above the
foundations reads the same whichever foundation is underneath it.** Above the foundations means the
interface page (`sites/math/foundations.md`), every chapter after it, the glossary terms they use,
and their diagrams. Set theory and type theory are optional sections that a reader can skip.

Three more changes come with it, in every book but the home site:
- full page frontmatter;
- links between pages by label, never by file path;
- labels spelled out without abbreviations.

Rules 5 and 6 below describe them.

The previous agent reported this done, and it was not. It moved links and diagram arrows to the
interface, so `make check` passes. But every page above the foundations is still written in Lean
and Mathlib. `foundations.md` even states that as policy ("The later chapters follow Mathlib's names
and notation… A *type*, in those chapters, is a collection of elements"). The foundation pages and
the glossary also break the naming and definition rules below. Don't trust the earlier
claims of completion, or the plan at
`~/.claude/plans/i-just-talked-with-curried-crab-of-6985ae33-7edd-4f92-9653-aa7d28a1168f.md`,
which uses the same type-theory wording.

**Don't stop until every item in "Definition of done" holds.** Passing `make check` is necessary
and not sufficient: the current checks pass on pages that fail this task. Don't stop to show
partial work for review. Don't end a turn with a summary that calls the work done while any item
below is open. If the context runs low, tick the boxes in "Progress" in this file, so the next agent
resumes where you stopped. If you truly can't finish something, say exactly what is unfinished and
why, in this file and in your reply.

## The rules

1. **Foundation-agnostic above the foundations.** Outside `sites/math/foundations/`, in terms
   without the tags `set theory` or `type theory`, and in diagrams that don't
   `%% implements: interface.mmd`, none of these may appear:
   - Lean code: no inline code spans, Lean syntax (`Matrix m n α`, `fromBlocks`, `Sum.elim`,
     `inl`, `inr`, `if p then a else b`, `.toReal`, `Var[X; μ]`, `X ⟂ᵢ[μ] Y`, `=ᵐ[μ]`), Lean-only
     notation (`ᵥ*`, `*ᵥ`, `⬝ᵥ`, `⊕ᵥ`, `⅟`, `‖·‖ₑ`) or tactics (`rfl`, `ring`, `abel`,
     `field_simp`, `nlinarith`, `positivity`, `filter_upwards`, `congr with`).
   - Mathlib names, as theorem titles, inside statements, or in proofs ("Mathlib proves…",
     `sq_nonneg`, `Finset.sum_congr`).
   - Type-theory vocabulary: types, "taken as a type", instances, classes, decidability, "given as
     data".

   Write ordinary mathematics in set language, the way a textbook would: finite index sets,
   functions, $\mathbb R^{m \times n}$ or $M_{ij}$, $Mx$, $x^\top M$, $u \cdot v$, $A^{-1}$, block
   matrices, $\iota_1, \iota_2$ for the inclusions into a disjoint union, piecewise definitions,
   $[0, \infty]$, $\operatorname{Var}_\mu(X)$. Every sentence must be true and make sense to a
   reader who has read only the Set theory section. The only exceptions are the two below.
   - **On `foundations.md`,** each item's "*Set theory:* … *Type theory:* …" line may name, as
     link text, the results that prove it in each foundation. The page's intro may compare the two
     foundations, saying which is which. Everything else on the page is agnostic, including the
     item statements and the vocabulary boxes.
   - **On the landing page of a chapter that a Lean file checks,** one sentence may say so and
     link to the file (see decision 2).
2. **Foundation-specific definitions say so in their name.** Every glossary term defined by one
   foundation is named "X in Lean" (tag `type theory`) or "X in ZFC" (tag `set theory`). Today
   about 130 type-theory terms lack "in Lean", among them "Integer", "Rational number",
   "Equality", "Conjunction", "Subtype", "Sum type", "List" and "Real field". Six set-theory terms
   lack "in ZFC": "Cartesian product", "Dedekind cut", "Ordered pair", "Pair set", "Power set" and
   "Union set". List them with:

   ```sh
   grep -E '\{tags\}`[^`]*type theory' shared/glossary.md | grep -v ' in Lean {tags'
   grep -E '\{tags\}`[^`]*set theory' shared/glossary.md | grep -v ' in ZFC {tags'
   ```

   Rename each, and update every `{term}`, `![](#term-…)` and `{embed} #term-…` that uses it, in
   **every** book (`sites/*/`, `shared/`), since the glossary is shared. Keep a neutral plain-name
   term only where a page above the foundations uses the concept, and then define it agnostically.
3. **One definition per term.** A definition is "a rule or set of requirements which are necessary
   and sufficient for membership in the category which that term labels". A glossary entry states
   exactly that for its one term, and nothing else:
   - no second defined notion;
   - no facts, theorems or axioms ("which the Axiom of Infinity provides" is a fact);
   - no examples ("They start $0 := \emptyset$, $1 := \{0\}$…");
   - no commentary or comparison with Mathlib.

   Facts go in `prf:` directives, and examples and remarks go in the page prose next to the box.
   Split bundled entries into one term each, each in its own labeled `::::{div}` dictionary box on
   its page. When you split a definition, split its diagram node too, so that every proof still
   cites exactly the definitions and results its node points to. Bundled entries today include:
   - **"Natural number in ZFC":** successor, inductive set, ℕ, Infinity and examples.
   - **"Integer in ZFC":** the relation, ℤ, $+$, $-$, $\cdot$, $0$, $1$, $<$ and the embedding of ℕ.
   - **"Rational number in ZFC"** and **"Real number in ZFC":** the carrier, the order, the
     constants and every operation.
   - **"Set operations in ZFC":** ∩, range, image, preimage, restriction and indexed union.
   - **"Logical connectives in ZFC"**.
   - On the Lean side: "Real arithmetic", "Cauchy sequence operations", "Rational field", "Integer
     commutative ring", "Multiset operations", "List operations", "Quotient lifts and maps" and
     others.
   - Neutral entries with facts in them, such as "Real number", which states the uniqueness of
     complete ordered fields.

   Audit **every** term the math book uses against this rule, not only these.
4. **`col-page-right` only on pages without a table of contents.** A page with `##` or `###`
   headings has the right-hand "On this page" outline, and a figure with `:class: col-page-right`
   covers it. Today `foundations.md`, `probabilities.md` and `kalman/optimal-gain.md` do this.
   Remove the class there. It may stay on `linalg.md`, `foundations/set-theory.md` and
   `foundations/type-theory.md`, which have no headings. Add the rule to STYLEGUIDE.md.
5. **Every page has full frontmatter, and pages link to each other by label.** This holds in every
   book except the home site (`sites/home/`): math, kinesiology and snowboarding. Every page,
   glossary pages included, has these five frontmatter fields:
   - `title`;
   - `subtitle`, shown under the title;
   - `label`, the page's cross-reference target;
   - `subject`, at most 40 characters;
   - `description`, at most 500 characters.

   Today every page has only `title`: 29 in math, 5 in kinesiology and 2 in snowboarding.

   Every link from one page of a book to another goes to that page's label: `[text](#label)`, or
   `[](#label)`, which shows the page's title. It never goes to a file path such as
   `[Probabilities](../probabilities.md)`. There are 66 of those in math and 1 in kinesiology
   (`grep -rnE '\]\([^)#: ]*\.md' sites --include='*.md'`). Links into `static/` (Lean files, data
   files, widgets) stay paths, and so do links to another book, which use full URLs. Replace
   STYLEGUIDE.md's "Links" rule, which says to link to the file. Field definitions:
   <https://mystmd.org/guide/frontmatter>.
6. **Labels spell out what they label, with no non-obvious abbreviations.** Adrien's scheme
   applies to every book but home:
   - `page-…` for pages (the frontmatter `label`);
   - `def-…` for definitions;
   - `theorem-…`, `lemma-…` and `axiom-…` for results;
   - `figure-…` for figures;
   - `interface-…` for the interface, as in `interface-def-…` for its definitions, in place of
     `if-`;
   - `set-theory-…` for set theory, in place of `st-`, as in `set-theory-theorem-induction`.

   Two parts of the scheme extend what Adrien named; mention both to Adrien in your reply:
   - Type-theory labels, which have no prefix today, get `type-theory-…`, to match rule 2.
   - The rest of each label is written in words too: `set-theory-theorem-induction`, not
     `set-theory-theorem-ind`, and `interface-real-ordered-field`, not `interface-rfield`.

   Today the math book has 199 `def-`, 100 `lem-`, 73 `st-`, 46 `thm-`, 33 `if-` and 3 `ax-`
   labels, plus six `fig-` figure labels, about 1,070 links to them, and STYLEGUIDE.md's examples.
   No script or diagram refers to a label. Rename them all with one script that maps old to new,
   and check that every old label is gone and every link resolves.
7. **Labels are the future Lean blueprint's keys** (decision 2):
   - every definition and every result has its own label;
   - a split definition gets a new label for each part;
   - after the renaming in rule 6, labels don't change without asking.
8. **The usual rules still hold:**
   - CLAUDE.md:
     - check mystmd.org for MyST questions;
     - run `make check` after changing `scripts/`, the Makefile, `shared/`, `styles.css` or a
       `myst.yml`, with `make dev` and `make serve` stopped;
     - add a check for each new feature, and see it fail first.
   - STYLEGUIDE.md:
     - definitions are glossary terms embedded in `dictionary` admonitions;
     - results are `prf:` directives with `:enumerated: false` and a dropdown proof;
     - each proof cites exactly its node's dashed arrows;
     - the Precise Language rules apply.
   - Ask before renaming or moving files. The glossary term renames of rule 2 and the label
     renames of rule 6 are part of this task. Any other rename is not, so ask first.
   - Don't commit unless Adrien asks.

## Decisions

Adrien answered both. Don't ask again; work to the end without stopping.

1. **The probability chapter's route.** *Decided: textbook definitions (option b).* Mathlib reaches
   the variance by a route that is valid mathematics but shaped by Lean's library design:
   - the variance is the real part of an extended variance in $[0, \infty]$, with ∞ sent to 0;
   - the mean and the covariance are Bochner integrals, defined on $L^1$ by extending the
     integral of simple functions by continuity, which needs the metric completeness of
     $\mathbb R$;
   - independence is kernel independence, for a constant kernel and a Dirac measure on a
     one-point set, and that Dirac measure comes from Carathéodory's construction.

   The options:
   - (a) **Keep Mathlib's route, written as mathematics.** The diagram stays the dependency graph of
     an actual Lean proof, and the 24,106-constant list keeps describing it.
   - (b) **Switch to textbook definitions (recommended for the reader).** Independence is
     $\mu(X^{-1}A \cap Y^{-1}B) = \mu(X^{-1}A)\,\mu(Y^{-1}B)$ for measurable $A$ and $B$. The mean
     is $\int X^+ - \int X^-$, which needs only the Lebesgue integral of nonnegative functions. The
     variance is $\int (X - EX)^2$ for $X \in L^2$. Kernels, the Dirac measure, Carathéodory, the
     Bochner integral, $L^1$ and the metric-completeness boundary all leave the chapter.
     - The diagram is redrawn, and `optimal-gain.mmd` with it.
     - In the long run, the Lean check follows the chapter through the blueprint (decision 2), as
       `SchurComplement.lean` follows linear algebra. Lemmas show that the chapter's definitions
       agree with Mathlib's. Two of them, the product formula for independence and the variance
       as an integral, are already results on the page.

   What follows for this round:
   - **The textbook route.** Rewrite `probabilities.md` and redraw `probabilities.mmd` on the
     textbook route, and update `optimal-gain.mmd` to contain the new diagram.
   - **Boundaries.** Keep only the "(not expanded)" boundaries the new route needs, each pointing
     to the Calculus chapter: probably limits and infinite sums, for countable additivity and
     monotone convergence. With $L^2$ defined by $\int X^2 < \infty$, real powers should drop out.
   - **No new Lean file.** Writing a Lean file that follows the new chapter is not required this
     round. The blueprint markers of decision 2 record what Mathlib already formalizes.
   - **The 24,106-constant paragraph and its dependency list** describe Mathlib's own proof of the
     goal, which is now a Lean fact, not part of the chapter. Move them to the type-theory landing
     page, `foundations/type-theory.md`. Then rework the `DEPENDENCY_LISTS` check for that page,
     or drop it if nothing it checks still holds.
2. **How Lean attaches to the chapters.** *Decided: leanblueprint style.* Adrien will later write a
   MyST plugin that ports [leanblueprint](https://github.com/PatrickMassot/leanblueprint) from
   LaTeX to MyST. In leanblueprint, each definition and result carries, in its source, its label,
   `\lean{…}` (the Lean declarations that formalize it), `\leanok` (formalized) and `\uses{…}` (the
   labels it depends on). The dependency graph and `checkdecls`, which verifies the names, come from
   those.

   This round:
   - **No Lean in the rendered prose of the chapters.** At most, a chapter's landing page has one
     sentence that links to the Lean file that checks it.
   - **Record each item's Lean declarations in the page source, invisibly.** Do this for every
     definition and result on a page above the foundations whose content Mathlib or `LeanProofs`
     formalizes. Use one consistent syntax the plugin can later read; the recommended one is a
     MyST comment as the first line inside the labeled block: `% lean: Matrix.mul_assoc,
     Matrix.vecMul_vecMul`. Confirm in `make dev` that it renders nothing and that the label
     still works.
   - **When Mathlib's definition differs from the chapter's,** as with independence and the
     variance, name Mathlib's declaration and the lemma that shows the two agree.
   - **Don't record status or uses yet, and don't build the plugin.** `\leanok` and `\uses` come
     with the plugin. Until then, the hand-written `.mmd` diagrams remain the dependency graph.
   - **Checks.** Add a file check that every `% lean:` line sits inside a labeled definition or
     result. Add a Lean-side check, like `checkdecls`, that every name in a `% lean:` line exists
     in Mathlib or `LeanProofs`. Run it from `make lean-check`, or from a new make target that
     STYLEGUIDE.md documents.

   This replaces the Mathlib names that the theorem titles carry today. It also gives any
   remaining check of Lean names its source, in place of the probability diagram's labels
   (`Lemma (name, …):`).

## What is wrong where

- **`sites/math/foundations.md`:**
  - The paragraph about following Mathlib's names, quoted above, goes.
  - The item statements use types, `inl`, `inr`, `if p then a else b` and "Subsets as types". In
    set language "Subsets as types" is trivial. Keep the item, retitle it, and state it
    agnostically; its label is renamed under rule 6.
  - The vocabulary boxes embed neutral terms that are written in Lean: "(Mathlib's `CommRing`)",
    `Sum.elim f g`, `Quotient.lift f _` and types throughout.
  - It has `col-page-right` (rule 4).
- **The neutral glossary terms the upper pages use** (about 80; `termsUsed()` in `tests/check.mjs`
  lists them):
  - Many are pure Lean. "Matrix" is `Matrix m n α := m → n → α`; "Block matrix" is `fromBlocks`;
    "Invertible element" is "Mathlib's class `Invertible a`… given as data". "Independent
    functions" uses `Kernel.const Unit μ` and `dirac ()`. "Variance" is
    `(evariance X μ).toReal`, and "Adjoining a top element" is `WithTop α`.
  - The rest mention Mathlib names and speak of types: "Set", "Finite set", "Finite sum",
    "Disjoint union", "Commutative ring", "Partial order", "Quotient", "Definition by cases",
    "Natural number" and "Real number".
- **`linalg.md`, `linalg/matrices.md`, `linalg/blocks.md` and `linalg/schur.md`:**
  - Theorem titles are Mathlib names (`Matrix.mul_assoc, Matrix.vecMul_vecMul, …`).
  - Section headings end in "(Mathlib)".
  - Statements use `Matrix m m ℝ`, finite types, `⊕ᵥ`, `swap`, `submatrix` and `⅟A` from "an
    instance of `Invertible A`".
  - Proofs narrate Mathlib ("Mathlib's proof rewrites both sides … then calls `abel`") and cite
    lemmas in code.
  - `linalg.md`'s shortcut list is entirely about Mathlib (star, finite index types, `⅟D` versus
    `D⁻¹`, `Equiv.sum_comp`, decidable equality). It leaves the chapter: it describes how the Lean
    file relates to Mathlib, so it belongs with the Lean file or in the type-theory section.
  - The macros `\dotv`, `\vecmul` and `\invof` in `shared/base.yml` exist to draw Mathlib's
    notation. Once no page uses them, remove them, and run `make check`, since this is under
    `shared/`.
- **`probabilities.md`:**
  - It follows Mathlib's route. Rewrite it on the textbook route (decision 1).
  - About 270 code spans, 38 mentions of Mathlib and 14 of tactics.
  - Titles are Mathlib names (`ENNReal.toReal_mul, …`, `IndepFun.variance_add`), and headings end
    in "(Mathlib)".
  - "$\mathbb R_{\ge 0}$ … taken as a type". Proofs use `.toReal`, `ofReal`, `rfl`,
    `filter_upwards` and `congr with ω`.
  - It has `col-page-right` (rule 4).
- **`kalman/optimal-gain.md`:**
  - `blendVar P R a` in code, and theorem titles that are Lean names (`variance_blend`,
    `optimal_gain`).
  - Proofs narrate `positivity`, `field_simp`, `ring` and `nlinarith`; replace them with the
    computation by hand, part of which is already there.
  - It has `col-page-right` (rule 4).
- **The upper diagrams `static/data/math/linalg.mmd`, `probabilities.mmd`, `optimal-gain.mmd` and
  `interface.mmd`:** every label is Lean, for example
  `Lemma (Matrix.PosDef.posSemidef): M.PosDef → M.PosSemidef` and
  `Matrix m n α := m → n → α … over a CommRing`. Rewrite them in the same agnostic language as the
  pages; the widget shows them to readers.
- **The foundation pages under `sites/math/foundations/`:** rules 2 and 3, throughout both sections
  and their glossary terms and diagrams (`set-theory.mmd`, `reals-zfc.mmd`, `type-theory.mmd`,
  `reals.mmd` and the others). Re-read every page against STYLEGUIDE.md.
- **Every page of math, kinesiology and snowboarding:** frontmatter has only `title`, and 67 links
  go to file paths (rule 5).
- **Every label in the math book:** abbreviated prefixes and abbreviated words (rule 6).
- **`STYLEGUIDE.md`:**
  - In "Foundations and the interface", add rules 1–3 and 7 as rules, replace the "Labels" bullet
    with rule 6, and describe the `% lean:` markers of decision 2.
  - Put rule 4 under widgets or figures, and rule 5 under "Links" and "Page options".
  - Update every example label (`def-setoid`, `if-…`, `st-thm-ind`) to the new scheme.

## Mechanics that will bite

- **Interface nodes are copied verbatim** into `linalg.mmd`, `probabilities.mmd`,
  `optimal-gain.mmd`, `set-theory.mmd` and `type-theory.mmd`. `checkInterfaceCut()` requires
  identical labels and classes. Change an interface label in all six files with one scripted
  substitution.
- **`optimal-gain.mmd` contains `probabilities.mmd`:** every node, label, class and arrow but the
  goal, checked by `checkNestedDiagrams()`. `type-theory.mmd` contains `reals.mmd`, and
  `set-theory.mmd` contains `reals-zfc.mmd`. Apply the same edits to both files of each pair. The
  generator scripts lived in a session scratchpad and aren't in the repo, so edit the `.mmd` files
  directly.
- **Mermaid merges a node and a subgraph that share an id.** Every id must be unique. A ZFC node
  `IN` once swallowed the interface's subgraph `IN`, now `INUM`.
- **The diagram check needs each subgraph title at least 1/40 of the subgraph's width.** A node
  drawn just above a subgraph leaves its title no room. Wrapping that node in its own subgraph moves
  it aside, which is how the probability goal sits in `GOAL`.
- **After any `.mmd` change, run `make diagrams`** and keep the `.svg` files with the `.mmd` files.
  `make check` fails on a stale SVG.
- **Diagram edges must match proofs.** Each proof cites exactly the nodes its node points to with
  dashed arrows. Keep that true through every rewrite and split.
- **The Lean side stays green.** `lean_proofs/LeanProofs/SchurComplement.lean` and `OptimalGain.lean`
  don't need to change. `make lean-check` must still pass, and `checkLeanCopies()` must still find
  the links to the copies in `static/data/math/`.

## Checks to add first, and see fail

Add these to `tests/check.mjs` and its header comment. Run `node tests/check.mjs files` (or
`uv run node tests/check.mjs files`) and see each one fail before you fix anything.

1. **Agnostic text above the foundations.** Scan the upper pages (as `checkInterfaceCut()` finds
   them), `foundations.md` without its "*Set theory:* … *Type theory:* …" lines, the terms they use
   without a foundation tag, and the labels of `interface.mmd` and every diagram that
   `assumes: interface.mmd`. Skip the intro paragraphs of `foundations.md` that compare the
   foundations, and the one sentence per chapter landing page that links to its Lean file.

   Fail on:
   - inline code spans that aren't MyST roles or directives;
   - the words Mathlib, Lean, type(s), instance, tactic and decidable;
   - the Lean notations listed in rule 1.

   Track progress with a `NOT_YET_AGNOSTIC` set that must be empty at the end.
2. **Foundation names.** Every term tagged `type theory` ends in " in Lean", every term tagged
   `set theory` ends in " in ZFC", and no term without those tags is used only by foundation pages.
3. **No `col-page-right` on a page with an outline.** A page whose figure has
   `:class: col-page-right` has no `##` or `###` heading, unless its frontmatter sets
   `site: hide_outline: true`.
4. **Full frontmatter.** Every page of every book but home has a nonempty `title`, `subtitle`,
   `label`, `subject` and `description`, within MyST's length limits. Its `label` starts with
   `page-` and is unique in its book.
5. **Links by label.** No link in a book other than home goes to a `.md` path. Every
   `[…](#label)` resolves to a label in its book. The browser check already clicks every content
   link, so also confirm that a link to a page label lands on that page.
6. **Label scheme.** Every label in every book but home starts with one of rule 6's prefixes:
   `page-`, `def-`, `theorem-`, `lemma-`, `axiom-`, `figure-`, `interface-`, `set-theory-` or
   `type-theory-`. No label starts with `thm-`, `lem-`, `ax-`, `fig-`, `if-` or `st-`. A script
   can't tell whether the words after the prefix are readable, so read the list of labels once.
7. **Blueprint markers.** Every `% lean:` line sits inside a labeled definition or result. Its
   names exist in Mathlib or `LeanProofs`, checked on the Lean side (decision 2).

A script can't fully check rule 3. Add what it can catch, such as a glossary entry that contains
two or more `:=`, or the word "example". Then read every entry yourself.

## Progress

Tick these as you go.

- [x] Decisions 1 and 2 answered (see "Decisions")
- [x] The checks added, and each seen to fail
- [x] Glossary: foundation terms renamed "in Lean" or "in ZFC", with references updated in every book
- [ ] Glossary: bundled entries split into one definition each, with pages and diagram nodes updated
- [ ] Glossary: neutral terms rewritten agnostically
- [x] `foundations.md` and `interface.mmd` agnostic, everywhere `interface.mmd` is copied
- [ ] `linalg.md` and `linalg/*.md` rewritten, with `linalg.mmd`
- [ ] `probabilities.md` rewritten on the textbook route, with `probabilities.mmd`, and
  `optimal-gain.mmd` kept in sync
- [ ] The dependency-list paragraph moved to `foundations/type-theory.md`, and the
  `DEPENDENCY_LISTS` check reworked or dropped
- [ ] `kalman/optimal-gain.md` rewritten, with `optimal-gain.mmd`
- [ ] Foundation pages audited against rules 2 and 3 and STYLEGUIDE.md
- [ ] `col-page-right` removed from the three pages with an outline
- [ ] Every page of math, kinesiology and snowboarding has title, subtitle, label, subject and
  description
- [x] Every link between pages goes to a label, and none to a `.md` path
- [ ] Every label renamed to the scheme of rule 6, with all links updated
- [ ] `% lean:` markers recorded per decision 2, with their file check and Lean-side check
- [ ] STYLEGUIDE.md updated with rules 1–7 and the markers
- [ ] Unused macros removed from `shared/base.yml`
- [ ] `make diagrams` run, and `NOT_YET_AGNOSTIC` empty
- [ ] `make check` passes, and its pass/fail summary is reported
- [ ] `make lean-check` passes
- [ ] The final audit below is done

## Definition of done

All of these must hold:

1. The new checks exist and pass. `NOT_YET_AGNOSTIC` is empty.
2. `make check` passes with `make dev` and `make serve` stopped, and `make lean-check` passes.
   Report both summaries.
3. **Final audit, done by reading, not by script.** Open each page above the foundations in
   `make dev`: `foundations.md`, `linalg.md`, the three `linalg/` pages, `calculus.md`,
   `probabilities.md`, `kalman.md` and `kalman/optimal-gain.md`. Read every sentence, every
   embedded definition and every diagram label. For each, ask whether a reader who knows only ZFC
   would find anything that assumes type theory. Fix whatever you find, and read again.
4. In `make dev`, also check:
   - that the diagram figures no longer cover the outline on `foundations.md`, `probabilities.md`
     and `kalman/optimal-gain.md`;
   - that each page shows its subtitle;
   - that a few links to page labels go to the right pages.
5. Open the glossary page and read every term the math book uses:
   - each states one definition and nothing else;
   - each foundation-specific term says "in Lean" or "in ZFC" in its name;
   - no neutral term contains Lean.
6. Every box in "Progress" is ticked. If one can't be ticked, this file says why, and so does your
   reply to Adrien.
