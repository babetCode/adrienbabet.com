---
title: Measure and integration
subtitle: Measures, measurable functions, the integral and Lebesgue measure, from the interface and the Real analysis chapter
label: page-measure-and-integration
# subject: Measure theory
description: "Builds measures and the integral from the interface and the Real analysis chapter: [0, ∞], σ-algebras, measures, Borel sets of ℝ and ℝⁿ, measurable functions, simple functions, the integral, the monotone and dominated convergence theorems, Lebesgue measure with Tonelli's theorem and substitutions, the fundamental theorem of calculus, the area of a disk and the Gaussian integral."
---

:::{figure}
:label: figure-measure-dependency-graph
:class: col-page-right

```{anywidget} ../../static/widgets/mermaid/mermaid.mjs
:css: ../../static/widgets/mermaid/mermaid.css
{ "src": "/data/math/measure.mmd", "label": "Dependency graph of the Measure and integration chapter: the Gaussian integral, the area of a disk, the agreement with the Riemann integral, the fundamental theorem of calculus, substitutions, Tonelli's theorem and Lebesgue measure, the dominated and monotone convergence theorems, the integral, measurable functions and Borel sets, measures and σ-algebras, and the extended nonnegative real numbers, down to the Real analysis and Linear algebra results and the interface items they use" }
```

The Measure and integration chapter. Rectangles are definitions and rounded boxes are lemmas and theorems; the dashed orange boxes are results proved in Axler's *Measure, Integration & Real Analysis* and cited here; the nodes taken from earlier chapters are drawn in their own boxes, and the purple rounded boxes are the [interface](#page-foundations)'s items. A solid arrow goes from a node to a definition that it uses, and a dashed arrow to a result that its proof uses. Drag to pan, pinch or hold Ctrl/⌘ and scroll to zoom, and press Fit to see the whole graph again.
:::

An integral adds up infinitely many small contributions: the area under a curve, the probability of an event, the average of a random quantity. This chapter builds the integral the way measure-theoretic textbooks do [@axler-mira; @billingsley-probability-and-measure]: first measures, which give sets their sizes, then the integral of nonnegative functions, as the least upper bound of the integrals of simple functions below them, and finally Lebesgue measure, the length, area and volume of sets of real numbers and vectors. The [Probabilities](#page-probabilities) chapter uses it for means, variances and covariances, and the [Bayesian derivation](#page-bayesian-filter) of the Kalman filter for probability densities.

This chapter used to be the first half of the Probabilities chapter, restricted to probability measures, and three of its facts were stated without proof: the measurability of sums, products and maxima, the linearity of the integral, and the mean of a product of independent random variables. All three are now proved, the first two here and the third in the [Probabilities](#page-probabilities) chapter, from the limits of the [Real analysis](#page-real-analysis) chapter. Two long constructions, the existence of Lebesgue measure and Tonelli's theorem, are cited from Axler's textbook instead of being rebuilt, as the page [Lebesgue measure](#page-lebesgue-measure) explains.

The pages follow the diagram from the bottom up. Every definition is shown in a box with the dictionary icon, followed by an example, and every lemma and theorem is stated with its proof folded underneath: select **Proof** to open it. A proof cites, by link, each result that its node in the diagram points to with a dashed arrow. Every proof also uses the [laws of logic](#interface-classical-logic) and [of equality](#interface-equality), and the diagram leaves out those arrows.

1. [Measures](#page-measures): the extended nonnegative real numbers $[0, \infty]$, σ-algebras, measures and their properties.
2. [Measurable functions](#page-measurable-functions): Borel sets of $\mathbb R$ and $\mathbb R^n$, measurable functions and random vectors, and the operations that preserve measurability.
3. [The integral](#page-the-integral): simple functions, the integral of nonnegative functions, the monotone convergence theorem, linearity, integrable functions and the dominated convergence theorem.
4. [Lebesgue measure](#page-lebesgue-measure): length, area and volume, Tonelli's theorem, substitutions, the agreement with the Riemann integral, the fundamental theorem of calculus, the area of a disk and the Gaussian integral.
