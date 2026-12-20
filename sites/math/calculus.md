---
title: Calculus
subtitle: Limits, continuity, derivatives and the exponential function, from the completeness of ℝ
label: page-calculus
# subject: Calculus
description: "Builds the analysis that the later chapters use from the interface: the natural numbers, integers and rationals inside ℝ, the Archimedean property, square roots, sequences and series, countable sets, the Euclidean space ℝⁿ, continuity and the extreme value theorem, derivatives and the mean value theorem, and the exponential function."
---

:::{figure}
:label: figure-calculus-dependency-graph
:class: col-page-right

```{anywidget} ../../static/widgets/mermaid/mermaid.mjs
:css: ../../static/widgets/mermaid/mermaid.css
{ "src": "/data/math/calculus.mmd", "label": "Dependency graph of the Calculus chapter: the exponential function and its laws, the extreme value theorem, the mean value theorem, the limit laws and monotone convergence for sequences, countable sets, and the numbers inside ℝ, down to the interface items they use: the natural numbers, ℝ as a complete ordered field, finite sums, countable choice and the laws of sets and functions" }
```

The Calculus chapter, from the [interface](#page-foundations) up. Rectangles are definitions and rounded boxes are lemmas and theorems; the purple rounded boxes are the interface's items. A solid arrow goes from a node to a definition that it uses, and a dashed arrow to a result that its proof uses. Drag to pan, pinch or hold Ctrl/⌘ and scroll to zoom, and press Fit to see the whole graph again.
:::

Calculus is the mathematics of limits. Every later chapter leans on it: the [Measure and integration](#page-measure-and-integration) chapter takes limits of sums of areas, the [Linear algebra](#page-linear-algebra) chapter finds an eigenvalue as the largest value of a continuous function, and the [Kalman filter](#page-kalman-filter) chapter writes the Gaussian density with the exponential function. This chapter builds what they use, and nothing more, from the [interface](#page-foundations): its natural numbers, its real numbers as a {term}`complete ordered field`, its finite sums, and [Countable choice](#interface-countable-choice). Completeness does the work throughout. It is the one property that separates $\mathbb R$ from the rational numbers, and each main theorem of the chapter fails for the rationals.

The pages follow the diagram from the bottom up. Every definition is shown in a box with the dictionary icon, followed by an example, and every lemma and theorem is stated with its proof folded underneath: select **Proof** to open it. A proof cites, by link, each result that its node in the diagram points to with a dashed arrow. Every proof also uses the [laws of logic](#interface-classical-logic) and [of equality](#interface-equality), and the diagram leaves out those arrows.

1. [Numbers inside ℝ](#page-numbers-inside-the-reals): the natural numbers, integers and rationals as real numbers, the Archimedean property, floors and square roots.
2. [Sequences and series](#page-sequences-and-series): suprema, limits and the limit laws, monotone sequences, tails, and series.
3. [Countable sets](#page-countable-sets): sets that can be listed, among them the pairs of natural numbers and the rational numbers.
4. [Continuity](#page-continuity): the Euclidean space $\mathbb R^n$, convergence of points, the Bolzano–Weierstrass theorem, continuous functions and the extreme value theorem.
5. [Derivatives](#page-derivatives): the rules of differentiation, the mean value theorem, partial derivatives and gradients.
6. [The exponential function](#page-exponential-function): its power series, its derivative and its laws.

The chapter follows the standard route of an analysis textbook [@rudin-principles; @abbott-understanding-analysis], with two shortcuts. Continuity is defined only for real-valued functions on subsets of $\mathbb R$ and $\mathbb R^n$, the only ones that the later chapters need, and the exponential function is built from its power series without the trigonometric functions, since the number $\pi$ enters the book as the [area of the unit disk](#def-pi) instead.
