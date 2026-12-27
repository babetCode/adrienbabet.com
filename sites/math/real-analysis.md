---
title: Real analysis
subtitle: Limits, continuity, derivatives and the exponential function, from the completeness of ℝ
label: page-real-analysis
# subject: Real analysis
description: "Real analysis from the completeness of ℝ: the natural numbers, integers and rationals inside ℝ, suprema, the Archimedean property, square roots, countable sets, sequences and series, the Euclidean space ℝⁿ, continuity and the extreme value theorem, derivatives and the mean value theorem, and the exponential function."
---

:::{figure}
:label: figure-real-analysis-dependency-graph
:class: col-page-right

```{anywidget} ../../static/widgets/mermaid/mermaid.mjs
:css: ../../static/widgets/mermaid/mermaid.css
{ "src": "/data/math/real-analysis.mmd", "label": "Dependency graph of the Real analysis chapter: the exponential function and its laws, the extreme value theorem, the mean value theorem, the limit laws and monotone convergence for sequences, countable sets, and the numbers inside ℝ, down to the interface items they use: the natural numbers, ℝ as a complete ordered field, finite sums, countable choice and the laws of sets and functions" }
```

The Real analysis chapter, from the [interface](#page-foundations) up. Rectangles are definitions and rounded boxes are lemmas and theorems; the purple rounded boxes are the interface's items. A solid arrow goes from a node to a definition that it uses, and a dashed arrow to a result that its proof uses. Drag to pan, pinch or hold Ctrl/⌘ and scroll to zoom, and press Fit to see the whole graph again.
:::

Calculus teaches rules for computing: the derivative of a product, the sum of a series, the largest value of a function. Real analysis asks what these words mean, and proves that the rules hold. What does it mean for infinitely many numbers to have a sum? Why should a function have a largest value at all? The answers are statements about limits, and this chapter develops them from the beginning. It relies only on the [interface](#page-foundations): the natural numbers, the real numbers as a {term}`complete ordered field`, finite sums, and [Countable choice](#interface-countable-choice). Having computed with derivatives and series before helps to see where the chapter is going, but no proof depends on it.

Completeness does the work throughout. It is the one property that separates $\mathbb R$ from the rational numbers: every {term}`nonempty <Nonempty set>` set of real numbers that is {term}`bounded above` has a {term}`least upper bound`. The rational numbers $1,\ 1.4,\ 1.41,\ 1.414, \ldots$, the decimal approximations of $\sqrt 2$, increase and stay below $2$, yet no rational number is their limit. In $\mathbb R$ such a gap cannot occur, by the [monotone convergence theorem](#theorem-monotone-convergence-for-sequences). The [Bolzano–Weierstrass theorem](#theorem-bolzano-weierstrass), the [extreme value theorem](#theorem-extreme-value) and the [mean value theorem](#theorem-mean-value) rest on completeness too, and each of them fails when the rational numbers take the place of $\mathbb R$.

1. [The real numbers](#page-numbers-inside-the-reals): the natural numbers, integers and rationals as real numbers, suprema, the Archimedean property, floors and square roots.
2. [Countable sets](#page-countable-sets): sets that can be listed, among them the pairs of natural numbers and the rational numbers.
3. [Sequences and series](#page-sequences-and-series): limits and the limit laws, monotone sequences, tails, and series.
4. [Points and sets in ℝⁿ](#page-points-and-sets-in-euclidean-space): distance, convergence of points, the Bolzano–Weierstrass theorem, and open, closed and bounded sets.
5. [Continuity](#page-continuity): continuous functions, their laws and the extreme value theorem.
6. [Derivatives](#page-derivatives): the rules of differentiation, the mean value theorem, partial derivatives and gradients.
7. [The exponential function](#page-exponential-function): its power series, its derivative and its laws.

The later chapters build on these pages. The [Measure and integration](#page-measure-and-integration) chapter takes limits of sums of areas, the [Linear algebra](#page-linear-algebra) chapter finds an eigenvalue as the largest value of a continuous function, and the [Kalman filter](#page-kalman-filter) chapter writes the Gaussian density with the exponential function.

The chapter follows the standard route of an analysis textbook [@rudin-principles; @abbott-understanding-analysis], with two differences. Continuity is defined for real-valued functions on subsets of $\mathbb R$ and $\mathbb R^n$, rather than for functions between metric spaces. The number $\pi$ does not appear, because the book defines it in the Measure and integration chapter, as the [area of the unit disk](#def-pi).

The pages follow the diagram from the bottom up. Every definition is shown in a box with the dictionary icon, followed by an example, and every lemma and theorem is stated with its proof folded underneath: select **Proof** to open it. A proof cites, by link, each result that its node in the diagram points to with a dashed arrow. Every proof also uses the [laws of logic](#interface-classical-logic) and [of equality](#interface-equality), and the diagram leaves out those arrows.
