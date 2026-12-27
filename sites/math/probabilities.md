---
title: Probabilities
subtitle: Random variables and random vectors, their means and covariances, densities and Gaussian distributions
label: page-probabilities
# subject: Probability theory
description: "Probability on top of the Measure and integration chapter: events, conditional probability and independence; means, variances and covariances; random vectors with their distributions, mean vectors and covariance matrices; square-integrable random variables as a vector space; densities with Bayes' rule and the conditional mean; Gaussian random vectors; and the laws of large numbers and the central limit theorem."
---

:::{figure}
:label: figure-probabilities-dependency-graph
:class: col-page-right

```{anywidget} ../../static/widgets/mermaid/mermaid.mjs
:css: ../../static/widgets/mermaid/mermaid.css
{ "src": "/data/math/probabilities.mmd", "label": "Dependency graph of the Probabilities chapter: the laws of large numbers and the central limit theorem, Gaussian random vectors and the product of Gaussian densities, densities, Bayes' rule and the conditional mean, square-integrable random variables as vectors, random vectors with mean vectors and covariance matrices, means, variances and independence, and events with conditional probability and the Borel–Cantelli lemmas, down to the results of the earlier chapters and the interface items they use" }
```

The Probabilities chapter. Rectangles are definitions and rounded boxes are lemmas and theorems; the nodes taken from earlier chapters are drawn in their own boxes, and the purple rounded boxes are the [interface](#page-foundations)'s items. A solid arrow goes from a node to a definition that it uses, and a dashed arrow to a result that its proof uses. Drag to pan, pinch or hold Ctrl/⌘ and scroll to zoom, and press Fit to see the whole graph again.
:::

Probability theory is the mathematics of uncertain quantities: the result of a die, the noise of a sensor, the state of a robot that nobody observes exactly. It makes "uncertain" precise with one idea. A *probability space* is a measure space whose total measure is $1$; its points are the outcomes, its measurable sets the events, and its measurable functions the random variables. So this chapter builds on the [Measure and integration](#page-measure-and-integration) chapter, which provides the integral, and on the [Linear algebra](#page-linear-algebra) chapter, which provides the matrices that random vectors are multiplied by. It follows the route of a measure-theoretic textbook [@billingsley-probability-and-measure], up to the laws of large numbers and the central limit theorem.

The chapter also supplies what the derivations of the Kalman filter need. Chiani, Petris and Win use only means and covariances [@chiani-simple-derivation]; Masnadi-Shirazi, Masnadi-Shirazi and Dastgheib also use projections of random variables, and then densities and Gaussian distributions [@masnadi-shirazi-step-by-step].

Conditional means are treated for random vectors with densities, which is what the Kalman filter uses. The general conditional expectation, given a σ-algebra, needs the Radon–Nikodym theorem and is not part of this book [@billingsley-probability-and-measure].

The pages follow the diagram from the bottom up. Every definition is shown in a box with the dictionary icon, followed by an example, and every lemma and theorem is stated with its proof folded underneath: select **Proof** to open it. A proof cites, by link, each result that its node in the diagram points to with a dashed arrow. Every proof also uses the [laws of logic](#interface-classical-logic) and [of equality](#interface-equality), and the diagram leaves out those arrows.

1. [Events and conditional probability](#page-events): probability spaces, Bayes' rule for events, independent events, and the Borel–Cantelli lemmas.
2. [Means and variances](#page-means-and-variances): the mean and its linearity, the inequalities of Markov, Chebyshev and Jensen, independence, variance and covariance, and the variance of a sum.
3. [Random vectors](#page-random-vectors): distributions and distribution functions, mean vectors and covariance matrices, their laws, independence and white noise.
4. [Random variables as vectors](#page-random-variables-as-vectors): the semi-inner product $E[XY]$ and its Gram matrices.
5. [Densities](#page-densities): joint, marginal and conditional densities, Bayes' rule, and the conditional mean as the best estimate.
6. [Gaussian random vectors](#page-gaussian-random-vectors): the Gaussian density, its mean and covariance, linear images, independence, and the product of two Gaussian densities.
7. [Limit theorems](#page-limit-theorems): modes of convergence, the weak and strong laws of large numbers, and the central limit theorem.
