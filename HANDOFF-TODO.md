# TODO: write the chapter under the ℝ diagram on `sites/math/reals.md`

Your task: write a chapter in `sites/math/reals.md`, below the figure that is already there. The chapter turns the dependency diagram `static/data/math/reals.mmd` into prose. Every definition, lemma, theorem and axiom in the diagram gets stated in the chapter, and every lemma and theorem gets a proof. The diagram is the specification: the chapter says in words what the diagram's nodes and arrows say.

Read these before you start:

- `CLAUDE.md`
- `STYLEGUIDE.md`, especially "Glossary terms", "Precise Language", "Voice" and "Spelling and Terminology"
- `sites/math/reals.md`: the page, and its caption, which you keep
- `static/data/math/reals.mmd`: all of it, including the header comment
- `sites/math/index.md` and `shared/glossary.md`: how definitions are shown

## The shape of the chapter

### One `##` section per subgraph

The diagram has 11 subgraphs. Each one becomes a `##` heading, with the subgraph's title as the heading text.

**Order the sections from the bottom of the diagram up**, from the primitives to the instances on ℝ. The `.mmd` file lists its layers top-down, goal first. A chapter has to define a thing before it uses it, so the sections run in reverse:

1. Primitives: the Lean kernel
2. Logic and core types (Lean core)
3. Quotients and classical logic (Lean core)
4. ℕ: Nat (Lean core)
5. ℤ: Int (Lean core)
6. ℚ: Rat (Lean core)
7. Mathlib: instances on ℚ
8. Mathlib: algebra, order and completeness classes
9. Cauchy sequences and their completion (Mathlib)
10. ℝ: Real (Mathlib)
11. Mathlib: instances on ℝ

Some nodes depend on nodes in a later section. For example, the instances on ℚ use classes from section 8, and `ABS` uses `LATTICE`. Where that happens, order the items so each one comes after everything it depends on. You may move a node to an earlier section, and the diagram's subgraph with it, so the chapter reads in order. Keep the diagram and the chapter in step.

Inside a section, order the items so each one comes after everything it points to in the diagram. A topological order of the subgraph's nodes works.

End with a short final section, or a closing paragraph in section 11, for the goal node `R`. It says what "ℝ in Mathlib" is: `Real` with the four instances.

### What each kind of node becomes

| diagram node | in the chapter |
|---|---|
| `prim` (circle) | prose only. A primitive is accepted without definition, so it gets neither a definition nor a proof. Say what each one gives you, including `Quot` and its computation rule. |
| `defn` (rectangle) | a definition admonition: a glossary term embedded in a `dictionary` admonition (see below) |
| `thm` (rounded), labelled "Lemma …" | a `{prf:lemma}` directive with a collapsed proof inside |
| `thm` (rounded), labelled "Theorem …" | a `{prf:theorem}` directive with a collapsed proof inside |
| a result that follows in a line or two from the one before | a `{prf:corollary}` directive with a collapsed proof inside, if you split it out of a bigger node. You may split a node that lists several facts into a lemma and corollaries. |
| `axiom` (slanted) | a `{prf:axiom}` directive, with no proof. Say what the axiom is used for. The caption already does this briefly. |
| `goal` (hexagon) | the closing paragraph |

Prose between items is welcome. Use it to say why something is needed, and where it is used. Keep it short.

## Definitions: glossary terms in a `dictionary` admonition

`sites/math/index.md` shows a definition like this:

```markdown
:::{admonition}
:class: dictionary
![](#term-definition)
:::
```

The term itself lives in `shared/glossary.md`, the one glossary every book includes:

```markdown
Quotient
: For a setoid $s$ on a type $\alpha$, the quotient type `Quotient s` is `Quot s.r`, ...
```

Do the same for every `defn` node:

1. **Add a term to `shared/glossary.md`**, inside its `{glossary}` block. The term's text is the definiens from the node's label, written as prose and math.
2. **Embed the term in a `dictionary` admonition** on `reals.md`, at the point where the definition belongs. Leave out the admonition's title, because the icon stands in for it (see the comment in `static/css/styles.css`).

Rules for the terms:

- **Names must be unique across the whole glossary,** including the existing `Definition` and `Well-Founded`.
  - Operations that exist on several types need a qualified name, such as "Natural number addition", "Integer addition", "Rational addition" and "Real addition".
- **Keep names to letters, digits, spaces and hyphens.** The term's anchor comes from its name, lowercased with spaces turned into hyphens: `Well-Founded` becomes `#term-well-founded`. Put symbols and Lean names such as `Nat.add` in the definition's text, not in its name.
  - Check each anchor in the built page before you rely on it.
- **A glossary entry may link only to other terms, with `{term}`.** The glossary is included in every book, and a link to a lemma's label on `reals.md` doesn't resolve in the kinesiology or snowboarding glossary.
  - When a definition needs a lemma, such as a quotient operation that needs well-definedness, put that sentence on `reals.md`. Add it as a paragraph inside the admonition, below the embed.
- **Some nodes hold several definitions,** such as `CSOPS`, the pointwise operations on Cauchy sequences. One term with all of them is fine, as long as its name covers them all, such as "Cauchy sequence operations".
  - Split a node into several terms when the parts are referred to separately.
- **Inductive types and structures include their recursor,** as the node labels do: "the kernel adds `Nat.rec`, with …". The recursor is part of the type's definition, not a separate term.

Adding about 110 terms makes every book's glossary page long. That is expected.

## Lemmas and theorems: `prf` directives with a collapsed proof inside

Use MyST's proof directives (https://mystmd.org/guide/proofs-and-theorems). Each lemma, theorem or corollary is one directive with a label. Its proof goes inside it, at the bottom, as a `{prf:proof}` with `:class: dropdown`, so it starts collapsed. The outer directive needs more colons than the inner one:

```markdown
::::{prf:lemma} Quotient.eq
:label: lem-qeq

For every setoid $s$ on $\alpha$ and all $a, b : \alpha$, $[a] = [b]$ if and only if $a \approx b$.

:::{prf:proof}
:class: dropdown

From right to left, this is [Quot.sound](#ax-sound). ...
:::
::::
```

- **The title** in the directive's argument is the node's name, as its label gives it, such as "Quotient.eq" or "CauSeq.trichotomy". Where a node has no Lean name, give it a short descriptive title.
- **Labels follow the diagram's node ids,** lowercased, with `_` turned into `-`:
  - lemmas and theorems: `LEM_QEQ` becomes `lem-qeq` and `THM_RRING` becomes `thm-rring`
  - axioms: `AX_SOUND` becomes `ax-sound`
  - corollaries split out of a node: the node's label plus a suffix, such as `thm-csord-total`

  This makes every directive traceable to its node.
- **Nesting a `prf:proof` inside another `prf` directive isn't documented.** Check in the dev preview that it renders, collapses and expands. If it doesn't, find a form that does on https://mystmd.org/guide before you write all 70 of them.

### What a proof may use

**A proof uses exactly what its node points to,** and nothing else:

- **Dashed arrows** lead to the lemmas, theorems and axioms the proof cites.
- **Solid arrows** lead to the definitions its statement uses.
- **Proof by induction** uses the type's recursor, which is part of the type's definition.

If a proof needs something its node doesn't point to, the diagram is wrong. Add the edge to `reals.mmd` and rerun the validator from the old handoff (see "Checking your work"). Don't let the chapter and the diagram disagree.

Write proofs at the level of a careful textbook, not as Lean code. Follow the route the diagram records, not Mathlib's tactic proofs:

- `Quotient.eq` lifts `x ↦ (a ≈ x)` to `Prop`, using `propext`.
- `Classical.em` is Diaconescu's argument.
- `CauSeq.trichotomy` splits into cases on `Classical.em (LimZero f)`.
- `Real.exists_isLUB` builds the sequence `n ↦ m / n`, from the greatest integer `m` with `m ≤ y · n` for some `y ∈ s`.

The Mathlib sources are in mathlib4 master. `Real` is in `Mathlib/Basic/Real/Basic.lean`, and completeness is in `Mathlib/Algebra/Order/Archimedean/Real/Basic.lean`. Cauchy sequences are in `Mathlib/Algebra/Order/CauSeq/Basic.lean` and `Completion.lean`. Fetch a file with `curl` from `https://raw.githubusercontent.com/leanprover-community/mathlib4/master/<path>` when you need a proof idea. Check core Lean facts with `#print` in a scratch `.lean` file. Lean v4.36.0 is at `~/.elan/bin/lean`.

## Cross-references

**Within each paragraph, and within each directive, the first mention of every defined term or proven result is a link.** Later mentions in the same paragraph or directive are plain text.

- **Defined terms:** `` {term}`Quotient` ``, or `` {term}`quotients <Quotient>` `` to fit the sentence. The text after `<` must match the glossary name exactly, in the same case and spacing.
- **Lemmas, theorems, corollaries and axioms:** `[](#lem-qeq)` shows "Lemma 3". `[Quotient.eq](#lem-qeq)` shows the given text. The MyST docs recommend this link syntax over `{prf:ref}`.
- **Glossary entries count too:** inside a term's text, link the first mention of every other term with `{term}`.
- **A proof is its own directive.** Its first mentions are linked again, even if the statement above it already linked them.
- **Primitives aren't defined terms.** Mention them in plain text, or add glossary terms for them and say in the term that they are primitive.

## Writing

Follow `STYLEGUIDE.md`:

- **Precise Language, every rule.** In particular:
  - "every" and "some", never "any"
  - name every result you use, and link it
  - no "clearly" or "obviously": give the one-line reason instead
  - "so", "hence" and "conversely" only in their logical sense
  - only a definition may look like a definition
- **Voice:** reasoning uses "we".
- **American spelling.**

Notation:

- **Math goes in `$…$`,** as in the caption: $\mathbb R$, $\le$, $\approx$.
- **Lean names go in backticks,** such as `Quot.sound`, `CauSeq.Completion.Cauchy` and `Real.mk`. Use Unicode Lean syntax inside backticks only where it quotes Lean.
- **Explain each piece of Lean notation the first time it appears,** such as `{x : α // p x}` and `⟦a⟧`. Explain where the chapter uses a convention a math reader might not expect: truncated subtraction, `0⁻¹ = 0`, and `x / 0 = 0` from `Int.ediv` and `Nat.div`. "Answer the obvious question" (Precise Language, rule 11) applies.
- **Keep the caption and figure as they are.** Write below the closing `:::` of the figure.

## Checking your work

1. **Check coverage with a script.** Write a scratch script, kept out of the repo, that checks every node in `reals.mmd` against the chapter:
   - each `defn` has a glossary term embedded on `reals.md`
   - each `thm` and `axiom` has a directive whose label follows the scheme above
   - every `{term}` and `[](#…)` in the page and the glossary resolves

   If you change the diagram, rerun the DAG validator. It is in the git history of this file: `git show HEAD:HANDOFF-TODO.md`, under "Validator". It must still print `OK`.
2. **Preview it.**
   - Start your own `make dev BOOKS=math` in the background, and stop only that process when you're done. If a `make dev` the user started is already running on port 8000, use it, and don't stop it.
   - The page is at http://localhost:8000/math/reals.
   - Expand some proofs, follow some links, and check the dictionary icons in light and dark mode.
   - Watch the `myst` output for warnings about unresolved references or duplicate labels, and fix every one.
3. **Run `make check`** with `make dev` and `make serve` stopped.
   - If the user's `make dev` is running, ask them to stop it. Don't stop it yourself.
   - It needs internet, because the widget loads Mermaid and panzoom from jsDelivr.
   - Run it in the background with output to a log, since it takes several minutes.
   - It already checks every dictionary admonition's icon and the diagram. Report its pass/fail summary.
4. **Commit only if the user asks.**

## Environment notes

- **Node is not on PATH.** Run `export PATH=/home/goper/.local/share/myst/24.0.0/bin:$PATH` before `make check`, `make dev` or a Node script.
- **The Bash tool runs zsh,** so `/dev/tcp` port tests don't work. Probe a port with Node's `net.connect`.
- **The diagram takes about 16 s to lay out** in the browser. That is Mermaid's ELK layout, and it's expected. Switching between light and dark mode recolours the diagram without laying it out again.
- **Never put the user's name, email or other personal details in a request to an outside service.**
