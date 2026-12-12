# TODO: make the Reals page match Mathlib, then write "Probabilities" and "Optimal Gain", and prove the optimal gain in Lean

Read these before you start:

- `CLAUDE.md` and `STYLEGUIDE.md`, all of it. "Definitions, theorems and proofs" and "Precise Language" matter most.
- `sites/math/reals.md` and `static/data/math/reals.mmd`: the page and diagram you fix in part 1, and the model for the new pages.
- `shared/glossary.md`: the 113 terms that exist already.

## The principle behind every diagram on this site

The Reals caption begins "Building $\mathbb R$ as Mathlib does", and it means exactly that. **Every node is a definition, lemma, theorem or axiom as Mathlib (or Lean core) states it, and every arrow is a dependency in Mathlib's own definition or proof.** The chapter's text follows the same definitions and proofs. So the arrows and the text never need to be fitted to each other: both are read off Mathlib, and they agree because Mathlib is the one source of truth.

Two consequences:

- **The diagrams nest.** Mathlib builds $\mathbb Q$ once, and $\mathbb R$ on top of it. So the $\mathbb Q$ diagram (`rationals.mmd`) is a subgraph of the $\mathbb R$ diagram (`reals.mmd`), with the same node ids, labels and arrows. In the same way, the $\mathbb R$ diagram is a subgraph of the probability diagram, and the probability diagram is a subgraph of the optimal-gain diagram. You don't arrange this: it follows from drawing each one as Mathlib builds it. If two diagrams disagree about a shared node, one of them doesn't match Mathlib.
- **The text doesn't repeat itself.** Each page's chapter picks up where the previous page left off. It writes up only the nodes that the earlier pages don't have, and links to the earlier page's label for everything else. Labels are project-wide, so `[Quotient.eq](#lem-qeq)` works from every page in the math book.

Mathlib's sources are in mathlib4 master. Fetch a file with `curl` from `https://raw.githubusercontent.com/leanprover-community/mathlib4/master/<path>`. Check core Lean facts with `#print` in a scratch `.lean` file. Lean v4.36.0 is at `~/.elan/bin/lean`. A proof in the chapter is written as a careful textbook proof, not as Lean code, but it uses the lemmas that Mathlib's proof uses, in the same way.

## Part 1, first: make the Reals page match Mathlib

The last agent didn't follow the principle above. It wrote its own proofs for the Reals chapter, then edited `reals.mmd` to match them. Those edits are in commit `fad886d`; see them with `git diff ec68842 fad886d -- static/data/math/reals.mmd`. They are:

- **23 dashed arrows removed,** because its proofs didn't use them. These were probably Mathlib's dependencies, and probably belong back:
  - LEM_ITE→LEM_EQ, LEM_GCDFACTS→THM_SIND, LEM_ZDIV→LEM_INTINJ, LEM_POWCOP→LEM_ITE
  - LEM_RDEF→LEM_GCDFACTS, THM_QRING→LEM_NEGOFNAT, THM_QRING→LEM_RATEXT, THM_QFIELD→LEM_ZDIV
  - THM_ABSABV→THM_QSOR, LEM_RATCONT→LEM_MAXMIN, LEM_LIMZERO→LEM_RATCONT
  - LEM_POS→LEM_CSCLOSED, LEM_POS→LEM_LIMZERO, THM_CSLAT→LEM_LIMZERO, THM_CSLAT→LEM_POS
  - LEM_EQUIVOPS→LEM_MAXMIN, LEM_CSINV→LEM_LIMZERO, THM_RSOR→THM_CSORD, THM_RFIELD→LEM_REXT
  - LEM_MKLE→LEM_POS, LEM_MKLE→THM_RRING, LEM_MKLE→THM_RSOR, THM_LUB→LEM_REXT
- **56 dashed arrows and 14 solid arrows added** for its own proofs, not counting the new `TRUE` node's own two. Keep only those that Mathlib's proofs use.
- **Labels extended** on THM_NORD, LEM_ZDIV, THM_ABSABV, THM_RRING, LEM_ITE, LEM_CSCLOSED, THM_RORD and THM_RFIELD, to state facts its proofs needed. Keep a fact only if it is part of the Mathlib result the node names, or its own Mathlib lemma (then give it its own node).
- **A new node, `TRUE`,** for its proof of `Classical.em`. Keep it if Mathlib's proof (Diaconescu's argument in `Init/Classical.lean`) uses `True`.
- **LEM_ZDIV's label was corrected,** because `natAbs (a / ofNat n) = natAbs a / n` is false for $a = -1$, $n = 2$. State whatever hypothesis Mathlib's lemma has.

Then rewrite every proof in `reals.md` that doesn't follow Mathlib's. The proofs most likely to need it are those in the sections on Cauchy sequences and on ℝ, where the last agent used its own ε-arguments. Examples are `le_mk_of_forall_le`, `Real.instArchimedean` and `Real.exists_isLUB`. Its notes at the start of the Cauchy sequences section, about "manipulations of inequalities", should become citations of the Mathlib lemmas involved.

For each node, read Mathlib's definition or proof and make the node's label, its arrows and the chapter's text all match it. A scratch script that compares each directive's links with its node's dashed arrows will keep the text and the diagram in step (see "Checking your work").

Also:

- **Check that `rationals.mmd` is a subgraph of `reals.mmd`, and `integers.mmd` of `rationals.mmd`**: same ids, same labels, same arrows. Where they disagree, decide by Mathlib, and fix both. Add a check for this to `tests/check.mjs`, as `CLAUDE.md` asks for every new feature. Then run it once against the current files, before fixing them, to see it fail.
- **Remove the link to `rationals.md` from the Reals caption.** The Integers and Rationals pages are no longer in the TOC, and their diagrams are parts of the Reals diagram, so the Reals page covers everything they did. Say instead that the construction of $\mathbb Q$ is part of this diagram. The Rationals caption links to `integers.md` in the same way, but that page isn't built either, so leave it.
- **Run `make diagrams`** after changing `reals.mmd`, and keep the `.svg` it writes.

## Part 2: the Probabilities page

Create `sites/math/probabilities.md`, titled "Probabilities", with a diagram in `static/data/math/probabilities.mmd`. Add the page to the TOC in `sites/math/myst.yml`, after `reals.md`.

**The diagram** is Mathlib's construction of probability, down to the kernel, in `Mathlib/MeasureTheory/` and `Mathlib/Probability/`. It contains the whole Reals diagram as a subgraph, unchanged, because Mathlib builds probability on its `Real`. It adds the layers Mathlib puts on top, such as:

- σ-algebras (`MeasurableSpace`) and measurable functions;
- the extended nonnegative reals (`ENNReal`), where measures take their values;
- measures (`MeasureTheory.Measure`, built on `OuterMeasure`) and probability measures (`IsProbabilityMeasure`);
- random variables, which are measurable functions on a probability space;
- expectation, which is the Bochner integral;
- variance (`ProbabilityTheory.variance`) and independence (`ProbabilityTheory.IndepFun`).

Follow Mathlib's sources for the actual layers, not this list. The goal is the fact the Optimal Gain page needs: for independent random variables $X$ and $Y$ with finite variance and reals $a$ and $b$, $\mathrm{Var}(aX + bY) = a^2\,\mathrm{Var}\,X + b^2\,\mathrm{Var}\,Y$. In Mathlib this is `IndepFun.variance_add` together with the scaling lemma for variance; find their current names. Include a node only if the goal depends on it.

**The chapter** picks up where the Reals chapter left off. It has a `##` section for each new subgraph, and none for the subgraphs it shares with the Reals diagram. It links to the Reals page's labels for $\mathbb R$ and everything beneath it.

## Part 3: the Optimal Gain page

Create `sites/math/optimal-gain.md`, titled "Optimal Gain", with a diagram in `static/data/math/optimal-gain.mmd`. Add the page to the TOC after `probabilities.md`.

Before the optimal gain can be found, it has to be defined. Two estimates $X$ and $Y$ of the same unknown have independent errors with variances $P > 0$ and $R > 0$. The blended estimate $(1 - a)X + aY$ has error variance

$$\mathrm{blendVar}\,P\,R\,a = (1 - a)^2 P + a^2 R,$$

by the goal of the Probabilities page. The optimal gain is the $a$ that makes this variance smallest. The theorem says it is $\alpha = P/(P + R)$:

- $\mathrm{blendVar}\,P\,R\,\alpha \le \mathrm{blendVar}\,P\,R\,a$ for every $a$, because the difference is $(P + R)(a - \alpha)^2$;
- equality holds only for $a = \alpha$, so the optimal gain is unique;
- the smallest variance is $\mathrm{blendVar}\,P\,R\,\alpha = PR/(P + R)$, which is below both $P$ and $R$.

**The diagram** contains the Probabilities diagram as a subgraph and adds the nodes above, with the optimal-gain theorem as its goal. Its proof's arrows go to the Mathlib lemmas that the Lean proof in part 4 uses, such as those behind `field_simp`, `ring`, `positivity` and `nlinarith`, at the level the Reals diagram uses for ring and order facts.

**The chapter** picks up where the Probabilities chapter left off, as in part 2.

## Part 4: the Lean proof

`lean_proofs/` builds with core Lean only: its `lakefile.toml` has no Mathlib dependency, and `LeanProofs/Nat.lean` says so in its header. The optimal-gain proof needs Mathlib, so:

1. Add Mathlib to `lean_proofs/lakefile.toml`, pinned to the release that matches `lean-toolchain` (Lean v4.36.0):
   ```toml
   [[require]]
   name = "mathlib"
   scope = "leanprover-community"
   rev = "v4.36.0"
   ```
   Then run `lake update` and `lake exe cache get` in `lean_proofs/`. The cache download is several GB. If no Mathlib tag matches the toolchain, stop and ask the user rather than changing `lean-toolchain`.
2. Write `LeanProofs/OptimalGain.lean`, and import it from `LeanProofs.lean`. Start from this proof, which the user supplied; check that it builds, and fix it if it doesn't:
   ```lean
   import Mathlib

   /-- Variance of the blended estimate with gain `a`. -/
   def blendVar (P R a : ℝ) : ℝ := (1 - a)^2 * P + a^2 * R

   theorem optimal_gain (P R : ℝ) (hP : 0 < P) (hR : 0 < R) (a : ℝ) :
       blendVar P R (P / (P + R)) ≤ blendVar P R a := by
     have hPR : P + R ≠ 0 := by positivity
     have key : blendVar P R a - blendVar P R (P / (P + R))
         = (P + R) * (a - P / (P + R))^2 := by
       unfold blendVar
       field_simp
       ring
     nlinarith [sq_nonneg (a - P / (P + R)), key]
   ```
3. Also prove the uniqueness (`blendVar P R a = blendVar P R (P / (P + R)) ↔ a = P / (P + R)`) and the minimum value (`blendVar P R (P / (P + R)) = P * R / (P + R)`). Put everything in `namespace LeanProofs`, as `Nat.lean` does, with a module docstring.
4. If you can, also prove the link to probability: the variance of $(1 - a)X + aY$ for independent $X$ and $Y$ is `blendVar (variance X) (variance Y) a`, using the Mathlib lemmas in the Probabilities goal.
5. `make lean-check` builds with warnings as errors, and it must pass.

On the Optimal Gain page, say that the theorem is checked in Lean. Before linking to the file, ask the user for the repository's public URL.

## How to write each page

Follow the conventions that `STYLEGUIDE.md` records:

- **One `##` section per new subgraph,** ordered bottom-up, so that each item comes after everything it points to.
- **Each `defn` node** gets a glossary term embedded in a dictionary box, inside a `{div}` with a `(def-…)=` label above it. Embed a term whose name has a space with the `embed` directive; `![](#term-…)` silently fails for those.
- **Each `thm` node** gets a `{prf:lemma}` or `{prf:theorem}` with a folded proof. **Each `axiom` node** gets a `{prf:axiom}` with no proof and a sentence on what it's used for. Every `prf` directive, the proof included, needs `:enumerated: false`.
- **Labels follow the node ids:** `LEM_X` becomes `lem-x`, `THM_X` becomes `thm-x`, `AX_X` becomes `ax-x`, and a definition `FOO_BAR` becomes `def-foo-bar`.
- **Link the first mention** of each term and result in every paragraph and directive. A paragraph right next to the box or directive it refers to may name it without a link, as in "the propext axiom above".
- **Glossary terms** have unique names made of letters, digits, spaces and hyphens, qualified where needed. They link only to other terms, and stay in alphabetical order in `shared/glossary.md`. "Set", "Field" and "Absolute value" are taken already, for example.
- **Keep the page light.** The Reals page is 11.5 MB of HTML, mostly from 3,500 inline formulas, each carrying about 1.3 KB of rendered math. Write Lean names in backticks, not as `\mathtt{…}` inside math, and use math only for mathematics.

## Checking your work

1. **The DAG validator** must print `OK` for every `.mmd` you change or create. It is in git history: `git show 42ec14c:HANDOFF-TODO.md`, under "Validator". Copy it to a scratch directory outside the repo.
2. **A scratch coverage script,** outside the repo, should check every node a page writes up against that page:
   - each node has a block with the right label;
   - each definition box embeds a term;
   - every `{term}` and `#` link resolves;
   - each directive's links match its node's dashed arrows exactly.
3. **Check the nesting:** each diagram must be a subgraph of the next, by the check you add to `tests/check.mjs` in part 1.
4. **Run `make diagrams`** after each change to a `.mmd`, and keep the `.svg` it writes. `make check` fails on a stale one.
5. **Preview** with your own `make dev BOOKS=math` in the background, and stop only that process. Watch the output for warnings and fix every one. In the browser, check that no dictionary box is empty, that proofs fold and unfold, and that the pages look right in light and dark mode.
6. **Run `make check`** in the background with a log, with `make dev` and `make serve` stopped. If the user's `make dev` is running, ask them to stop it. Report the pass/fail summary.
7. **Commit only if the user asks.**

## Environment notes

- **Node is not on PATH.** Run `export PATH=/home/goper/.local/share/myst/24.0.0/bin:$PATH` before `make check`, `make dev` or a Node script.
- **The Bash tool runs zsh,** so `/dev/tcp` port tests don't work. Probe a port with Node's `net.connect`.
- **Don't stop a process with `pkill -f <pattern>`:** the pattern also matches the shell running the command, and kills it. Stop background tasks by their id.
- **Never put the user's name, email or other personal details in a request to an outside service.**
