---
title: Numbers
---

:::{figure}
:label: fig-reals-dag
:class: col-page-right

```{anywidget} ../../static/widgets/mermaid/mermaid.mjs
:css: ../../static/widgets/mermaid/mermaid.css
{ "src": "/data/math/reals.mmd", "label": "Dependency graph building the real numbers as Mathlib does, as Cauchy sequences of rationals up to equivalence, from the Lean kernel's universes, dependent function types, inductive types, definitional equality and quotients, with three axioms" }
```

Building $\mathbb R$ as Mathlib does. Mathlib defines `Real` as a structure around the Cauchy completion of $\mathbb Q$: Cauchy sequences of rationals, where two sequences are identified when their difference tends to zero. It makes `Real` a field, a linear order, a strict ordered ring, an Archimedean floor ring and a conditionally complete linear order, in which every nonempty set with an upper bound has a least upper bound. That completeness is what $\mathbb Q$ lacks. The sequences need $\mathbb Q$ as an ordered field with an absolute value, so the construction of $\mathbb Q$, from the natural numbers and the integers up, is part of this diagram. All of it is built from what the Lean kernel provides: universes (`Sort u`), dependent function types, inductive types, definitional equality ($\equiv$) and quotient types (`Quot`). Each inductive type's node includes its recursor, which the kernel generates along with the type. The recursor is what makes definition by recursion and proof by induction possible. Unlike $\mathbb Z$ and $\mathbb Q$, $\mathbb R$ needs axioms, and it uses exactly three. `Quot.sound` makes related elements of a quotient equal, which every law on $\mathbb R$ needs. It also proves function extensionality. `propext` makes equivalent propositions equal, which lets the order on Cauchy sequences pass to $\mathbb R$. `Classical.choice` gives the law of excluded middle. It also decides whether a sequence tends to zero, for the inverse, decides the order, for `LinearOrder`, and picks floors, for $\lfloor x\rfloor$, and least upper bounds, for `sSup`. Each node is a definition, lemma, theorem or axiom as Mathlib or Lean's core library states it, and each arrow points from a node to something it depends on: solid arrows go to the {term}`definitions <definition>` that its statement, its definition or its proof uses, and dashed arrows go to the lemmas, theorems and axioms that its proof uses. A generic Mathlib lemma that a proof uses at $\mathbb Q$, $\mathbb Z$ or $\mathbb R$, such as `half_pos`, has no node of its own: the arrow goes to the theorems that prove that type's class laws, from which Mathlib derives it. Drag to pan, pinch or hold Ctrl/⌘ and scroll to zoom, and press Fit to see the whole graph again.
:::

The pages of this chapter turn the diagram into prose, from the bottom up. Each page covers one or more of the diagram's layers, starting with the kernel and ending with the instances that make `Real` a field, a linear order, a strict ordered ring and a conditionally complete linear order. Every definition is shown in a box with the dictionary icon, and every lemma and theorem is stated with its proof folded underneath: select **Proof** to open it. A proof uses exactly the results that its node in the diagram points to with dashed arrows. The pages follow the diagram's layers from the bottom:

1. [Foundations](numbers/foundations.md): the Lean kernel, logic and core types, quotients and classical logic.
2. [ℕ](numbers/naturals.md), [ℤ](numbers/integers.md) and [ℚ](numbers/rationals.md), as Lean's core library defines them.
3. [Mathlib classes](numbers/classes.md): Mathlib's algebra, order and completeness classes, and its instances on $\mathbb N$, $\mathbb Z$ and $\mathbb Q$.
4. [Cauchy sequences](numbers/cauchy.md) of rationals and their quotient.
5. [Reals](numbers/reals.md): $\mathbb R$, its instances and its completeness.

The proofs on the Mathlib pages follow Mathlib's own, and name the Mathlib lemmas they use in `code font`.
