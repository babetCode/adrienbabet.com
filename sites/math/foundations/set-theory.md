---
title: Set theory
subtitle: The interface built from the axioms of ZFC
label: page-set-theory
# subject: Set theory
description: "The set-theory foundation of the math book: every item of the interface proved in ZFC, from the rules of classical logic and seven axioms, by building functions, quotients, the natural numbers, the integers, the rationals, the real numbers as Dedekind cuts, and finite sums."
---

:::{figure}
:label: figure-set-theory-dependency-graph
:class: col-page-right

```{anywidget} ../../../static/widgets/mermaid/mermaid.mjs
:css: ../../../static/widgets/mermaid/mermaid.css
{ "src": "/data/math/set-theory.mmd", "label": "Dependency graph of the set-theory foundation: the interface at the top, each of its items proved in ZFC from sets, functions, quotients, the natural numbers, the integers, the rationals, the Dedekind cuts and finite sums, which are built from the primitives not, and, there exists and membership with seven axioms" }
```

The set-theory foundation. The purple rounded boxes at the top are the [interface](#page-foundations): each item points with dashed arrows to the theorems that prove it in ZFC, and with solid arrows to the definitions that build it, and each word of the interface's vocabulary that ZFC defines on its own points to that definition. Below them, the real numbers are Dedekind cuts of rational numbers, the rational numbers are classes of pairs of integers, the integers are classes of pairs of natural numbers, and the natural numbers are the sets $0 = \emptyset$, $1 = \{0\}$, $2 = \{0, 1\}$, …. Beside them are definition by cases, functions, disjoint unions, quotients and finite sums. Everything rests on four primitives, $\lnot$, $\land$, $\exists$ and $\in$, on the rules of classical logic, and on seven axioms. Each arrow points from a node to something it depends on: solid arrows go to the {term}`definitions <Intensional definition>` that its statement or its definition uses, and dashed arrows go to the axioms, lemmas and theorems that its proof uses. Drag to pan, pinch or hold Ctrl/⌘ and scroll to zoom, and press Fit to see the whole graph again.
:::

This section builds the [interface](#page-foundations) in ZFC, Zermelo–Fraenkel set theory with the axiom of choice. ZFC is a theory in first-order logic whose only objects are sets and whose only relation is membership, $x \in y$. Everything else is defined: a natural number, a function and a real number are each a set, and a statement about them is a statement about which sets are elements of which. Every item of the interface is a theorem here, and the [interface](#page-foundations) page links each one to its proof in this section.

The pages use seven axioms: [Extensionality](#set-theory-axiom-extensionality), [Separation](#set-theory-axiom-separation), [Pairing](#set-theory-axiom-pairing), [Union](#set-theory-axiom-union), [Power Set](#set-theory-axiom-power-set), [Infinity](#set-theory-axiom-infinity) and [Choice](#set-theory-axiom-choice). They are the axioms of Zermelo set theory with choice. Choice proves only the item [Countable choice](#interface-countable-choice), and the other six prove every other item. ZFC has two more axioms, and neither is needed here:

- **Replacement** says that the image of a set under a function given by a formula is a set. It is needed for sets that are not subsets of a set built before, such as $\{\mathbb N, \mathcal P(\mathbb N), \mathcal P(\mathcal P(\mathbb N)), \ldots\}$. Every set on these pages is cut out by Separation from a set that is already there: a product $A \times B$ from $\mathcal P(\mathcal P(A \cup B))$, a quotient from $\mathcal P(A)$, the function of the [Recursion Theorem](#set-theory-theorem-recursion) from $\mathcal P(\mathbb N \times A)$.
- **Foundation** says that every nonempty set has an element disjoint from it, which rules out sets with $x \in x$. The only such fact these pages use is that no natural number is an element of itself, and the [Successors](#set-theory-lemma-successors) lemma proves that by induction.

The pages turn the diagram into prose, from the bottom up. Every definition is shown in a box with the dictionary icon, and every lemma and theorem is stated with its proof folded underneath: select **Proof** to open it. A proof uses exactly the axioms, lemmas and theorems that its node in the diagram points to with dashed arrows, and the rules of logic, which every proof uses. The proofs follow the standard ones: those of Enderton's *Elements of Set Theory* for the sets and numbers up to $\mathbb Q$, and those of the appendix to the first chapter of Rudin's *Principles of Mathematical Analysis* for the cuts.

1. [Logic and equality](#page-set-theory-logic-and-equality): formulas, the rules of classical logic, equality, Extensionality and excluded middle.
2. [Sets and functions](#page-set-theory-sets-and-functions): Separation, Pairing, Union, Power Set and Choice, ordered pairs, relations, functions, function sets, definition by cases, disjoint unions and quotients.
3. [ℕ](#page-set-theory-natural-numbers): the Axiom of Infinity, the natural numbers, induction, recursion, and their arithmetic and order.
4. [ℤ](#page-set-theory-integers) and [ℚ](#page-set-theory-rational-numbers), as quotients of pairs.
5. [ℝ](#page-set-theory-real-numbers): Dedekind cuts, the ordered field and least upper bounds.
6. [Finite sums](#page-set-theory-finite-sums): finite sets, sums over them, the proof that every listing gives the same sum, and their laws.
