---
title: Measure and integration
subtitle: Measures, measurable functions, the integral and Lebesgue measure, from the interface and the Real analysis chapter
label: page-measure-and-integration
# subject: Measure theory
description: "Builds measures and the integral from the interface and the Real analysis chapter: [0, ∞], σ-algebras and measures, Carathéodory's theorem and the uniqueness of measures, measurable functions, the integral with the monotone and dominated convergence theorems, product measures with the theorems of Tonelli and Fubini, and Lebesgue measure with substitutions, the fundamental theorem of calculus and the Gaussian integral."
---

:::{figure}
:label: figure-measure-dependency-graph
:class: col-page-right

```{anywidget} ../../static/widgets/mermaid/mermaid.mjs
:css: ../../static/widgets/mermaid/mermaid.css
{ "src": "/data/math/measure.mmd", "label": "Dependency graph of the Measure and integration chapter: the Gaussian integral, the area of a disk, the agreement with the Riemann integral, the fundamental theorem of calculus, substitutions, Lebesgue measure, product measures and the theorems of Tonelli and Fubini, the dominated and monotone convergence theorems, the integral, measurable functions and Borel sets, Carathéodory's theorem and the uniqueness of measures, measures and σ-algebras, and the extended nonnegative real numbers, down to the Real analysis and Linear algebra results and the interface items they use" }
```

The Measure and integration chapter. Rectangles are definitions and rounded boxes are lemmas and theorems; the nodes taken from earlier chapters are drawn in their own boxes, and the purple rounded boxes are the [interface](#page-foundations)'s items. A solid arrow goes from a node to a definition that it uses, and a dashed arrow to a result that its proof uses. Drag to pan, pinch or hold Ctrl/⌘ and scroll to zoom, and press Fit to see the whole graph again.
:::

An integral adds up infinitely many small contributions: the area under a curve, the probability of an event, the average of a random quantity. This chapter builds the integral the way measure-theoretic textbooks do [@axler-mira; @billingsley-probability-and-measure]: first measures, which give sets their sizes, then the integral of nonnegative functions, as the least upper bound of the integrals of simple functions below them, and finally Lebesgue measure, the length, area and volume of sets of real numbers and vectors. The [Probabilities](#page-probabilities) chapter uses it for means, variances and covariances, and the [Bayesian derivation](#page-bayesian-filter) of the Kalman filter for probability densities.

Two questions run through the chapter. Which sets can be measured at all? No measure can give every set of real numbers a sensible length, so each measure comes with a σ-algebra, the collection of sets that it measures. And how can a size be given to every set of such a collection, when there is no formula for them all? The answers are [Carathéodory's theorem](#theorem-caratheodory), which turns coverings into a measure, and the [π–λ theorem](#theorem-pi-lambda), by which a few simple sets determine it. With the integral in hand, the chapter then proves the theorems that make integration practical: limits move through integrals, by the [monotone](#theorem-monotone-convergence) and the [dominated convergence theorem](#theorem-dominated-convergence), and double integrals can be computed in either order, by the theorems of [Tonelli](#theorem-tonelli-for-product-measures) and [Fubini](#theorem-fubini).

The pages follow the diagram from the bottom up. Every definition is shown in a box with the dictionary icon, followed by an example, and every lemma and theorem is stated with its proof folded underneath: select **Proof** to open it. A proof cites, by link, each result that its node in the diagram points to with a dashed arrow. Every proof also uses the [laws of logic](#interface-classical-logic) and [of equality](#interface-equality), and the diagram leaves out those arrows.

1. [Measures](#page-measures): the extended nonnegative real numbers $[0, \infty]$, σ-algebras, measures and their properties, and null sets.
2. [Constructing measures](#page-constructing-measures): outer measures, Carathéodory's theorem, the π–λ theorem, and the uniqueness of measures.
3. [Measurable functions](#page-measurable-functions): Borel sets of $\mathbb R$ and $\mathbb R^n$, measurable functions and random vectors, and the operations that preserve measurability.
4. [The integral](#page-the-integral): simple functions, the integral of nonnegative functions, the monotone convergence theorem, linearity, Fatou's lemma, image measures, integrable functions and the dominated convergence theorem.
5. [Product measures](#page-product-measures): the product of two measures, and the theorems of Tonelli and Fubini.
6. [Lebesgue measure](#page-lebesgue-measure): length, area and volume, integrals over $\mathbb R^n$, substitutions, the agreement with the Riemann integral, the fundamental theorem of calculus, the area of a disk and the Gaussian integral.
