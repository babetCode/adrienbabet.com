---
title: Type theory
---

:::{figure}
:label: fig-type-theory-dag
:class: col-page-right

```{anywidget} ../../../static/widgets/mermaid/mermaid.mjs
:css: ../../../static/widgets/mermaid/mermaid.css
{ "src": "/data/math/type-theory.mmd", "label": "Dependency graph of the type-theory foundation: the interface at the top, each of its items proved from Mathlib's real numbers, finite sums, sets and quotients, which are built from the Lean kernel's universes, dependent function types, inductive types, definitional equality and quotients, with three axioms" }
```

The type-theory foundation. The rounded purple boxes at the top are the [interface](../foundations.md): each item points with dashed arrows to the theorems that prove it in Lean, and with solid arrows to the definitions that build it, and each word of the interface's vocabulary points to the Mathlib definition that gives it meaning here. Below them, Mathlib defines `Real` as a structure around the Cauchy completion of $\mathbb Q$: Cauchy sequences of rationals, where two sequences are identified when their difference tends to zero. It makes `Real` a field, a linear order, a strict ordered ring, an Archimedean floor ring and a conditionally complete linear order, in which every nonempty set with an upper bound has a least upper bound. That completeness is what $\mathbb Q$ lacks. The sequences need $\mathbb Q$ as an ordered field with an absolute value, so the construction of $\mathbb Q$, from the natural numbers and the integers up, is part of this diagram. Beside $\mathbb R$, Lean's lists and Mathlib's multisets give finite sets and finite sums. All of it is built from what the Lean kernel provides: universes (`Sort u`), dependent function types, inductive types, definitional equality ($\equiv$) and quotient types (`Quot`). Each inductive type's node includes its recursor, which the kernel generates along with the type. The recursor is what makes definition by recursion and proof by induction possible. Unlike $\mathbb Z$ and $\mathbb Q$, $\mathbb R$ needs axioms, and it uses exactly three. `Quot.sound` makes related elements of a quotient equal, which every law on $\mathbb R$ needs. It also proves function extensionality. `propext` makes equivalent propositions equal, which lets the order on Cauchy sequences pass to $\mathbb R$. `Classical.choice` gives the law of excluded middle. It also decides whether a sequence tends to zero, for the inverse, decides the order, for `LinearOrder`, and picks floors, for $\lfloor x\rfloor$, and least upper bounds, for `sSup`. Each node is a definition, lemma, theorem or axiom as Mathlib or Lean's core library states it, and each arrow points from a node to something it depends on: solid arrows go to the {term}`definitions <definition>` that its statement, its definition or its proof uses, and dashed arrows go to the lemmas, theorems and axioms that its proof uses. A generic Mathlib lemma that a proof uses at $\mathbb Q$, $\mathbb Z$ or $\mathbb R$, such as `half_pos`, has no node of its own: the arrow goes to the theorems that prove that type's class laws, from which Mathlib derives it. Drag to pan, pinch or hold Ctrl/⌘ and scroll to zoom, and press Fit to see the whole graph again.
:::

This section builds the [interface](../foundations.md) in type theory, as the Lean proof assistant and its library Mathlib do. In type theory every object has a type, and the types themselves are built from a few rules of the Lean kernel: a natural number is an element of an inductive type, and a set of elements of $\alpha$ is a property of them. Every item of the interface is a theorem here, and the [interface](../foundations.md) page links each one to its proof in this section.

The pages of this section turn the diagram into prose, from the bottom up. Every definition is shown in a box with the dictionary icon, and every lemma and theorem is stated with its proof folded underneath: select **Proof** to open it. A proof uses exactly the results that its node in the diagram points to with dashed arrows. The pages follow the diagram's layers from the bottom:

1. [The Lean kernel](type-theory/kernel.md): the Lean kernel, logic and core types, quotients and classical logic.
2. [ℕ](type-theory/naturals.md), [ℤ](type-theory/integers.md) and [ℚ](type-theory/rationals.md), as Lean's core library defines them.
3. [Mathlib classes](type-theory/classes.md): Mathlib's sets, its algebra, order and completeness classes, and its instances on $\mathbb N$, $\mathbb Z$ and $\mathbb Q$.
4. [Cauchy sequences](type-theory/cauchy.md) of rationals and their quotient.
5. [Reals](type-theory/reals.md): $\mathbb R$, its instances and its completeness.
6. [Lists and permutations](type-theory/lists.md), from Lean's core library.
7. [Multisets, finite sets and sums](type-theory/finsets.md): Mathlib's finite sums and their laws, and sums over a sum type.

The proofs on the Mathlib pages follow Mathlib's own, and name the Mathlib lemmas they use in `code font`.
