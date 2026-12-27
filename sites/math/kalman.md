---
title: Kalman filter
label: page-kalman-filter
subtitle: "Estimating a changing state from noisy measurements, derived three ways"
description: "The Kalman filter predicts the next state of a system and corrects the prediction with a measurement, weighting each by its uncertainty. This chapter derives it as the best linear unbiased estimate by least squares, as the minimum-variance estimate by orthogonal projection, and as the conditional mean of a Bayesian filter under Gaussian noise, with correlated noise, sequential updates, smoothing and the steady state."
site:
  hide_outline: true
---

:::{figure}
:label: figure-kalman-dependency-graph
:class: col-page-right

```{anywidget} ../../static/widgets/mermaid/mermaid.mjs
:css: ../../static/widgets/mermaid/mermaid.css
{ "src": "/data/math/kalman.mmd", "label": "Dependency graph of the Kalman filter chapter: the Bayesian filter, the steady state, the batch model with the filter and the smoother, the projection derivation, minimum-variance estimates, sequential updates, correlated noise, the Kalman update and its stacked model, the state-space model, and least squares with the Gauss–Markov theorem, maximum likelihood and the Cramér–Rao bound, down to the results of the earlier chapters they use" }
```

The Kalman filter chapter. Rectangles are definitions and rounded boxes are lemmas and theorems; the nodes taken from earlier chapters are drawn in their own boxes. A solid arrow goes from a node to a definition that it uses, and a dashed arrow to a result that its proof uses. The [Optimal gain](#page-optimal-gain) page has a diagram of its own. Drag to pan, pinch or hold Ctrl/⌘ and scroll to zoom, and press Fit to see the whole graph again.
:::

A Kalman filter estimates the state of a system that changes over time from a series of noisy measurements. At each step it predicts the next state, then corrects the prediction with a measurement, weighting the two by how uncertain each one is [@kalman-new-approach]. This chapter derives it three ways, following two papers: as a least-squares problem, after Chiani, Petris and Win [@chiani-simple-derivation], and by orthogonal projection and by Bayes' rule, after Masnadi-Shirazi, Masnadi-Shirazi and Dastgheib [@masnadi-shirazi-step-by-step]. It rests on the [Linear algebra](#page-linear-algebra), [Probabilities](#page-probabilities) and [Measure and integration](#page-measure-and-integration) chapters.

1. [Optimal gain](#page-optimal-gain): the weight that blends two estimates with independent errors into the estimate with the smallest variance, in one dimension.
2. [Least squares and the Gauss–Markov theorem](#page-linear-model): the best linear unbiased estimate in a linear model, maximum likelihood, and the Cramér–Rao bound.
3. [The state-space model](#page-state-space-model): the model, the estimation problems, the no-data prediction and the innovation.
4. [The Kalman update by least squares](#page-kalman-update): one step of the filter, in its four forms, with other gains, and in its variational form.
5. [Correlated noise](#page-correlated-noise): the update when the process and measurement noises are correlated.
6. [Sequential updates](#page-sequential-updates): uncorrelated measurements one at a time, without matrix inverses.
7. [Minimum-variance estimates](#page-minimum-variance): best linear estimates of random vectors by projection, and their update.
8. [The filter by orthogonal projection](#page-projection-derivation): the Kalman recursion as the minimum-variance estimate from all measurements so far, and its innovations as white noise.
9. [Batch least squares, filtering and smoothing](#page-batch-and-smoothing): the whole trajectory at once, the filter as forward elimination, and the smoother as back substitution.
10. [The steady state](#page-steady-state): the Riccati equation, observability, and the constant gain that the filter settles on.
11. [The Bayesian filter](#page-bayesian-filter): prediction and update of densities, and the Kalman filter as their Gaussian closed form.
12. [Worked example](#page-worked-example): two steps of filtering and smoothing for a robot.

The model of this chapter is linear. When the state moves or is measured by a function that is not linear, the *extended Kalman filter* replaces the function at each step by its derivative at the current estimate and then applies the same formulas. It is an approximation, and none of the optimality theorems of this chapter apply to it.

As in the other chapters, every definition is shown in a box with the dictionary icon, and every lemma and theorem is stated with its proof folded underneath: select **Proof** to open it.

## Where each result of the two papers is proved

Every numbered equation, tool and theorem of the two papers is proved in this book, at the places listed below. Statements that the papers make about practice, such as how to tune $Q$ and $R$, are not mathematical claims and are left to them.

**Chiani, Petris and Win, *A simple derivation of the Kalman filter*** [@chiani-simple-derivation]:

- Prerequisites, the covariance $A R_x A^\top$ of $Ax$: [Laws of the covariance matrix](#theorem-covariance-laws).
- Tool 1, equations (S1)–(S3), the Gauss–Markov theorem and whitening: [The Gauss–Markov theorem](#theorem-gauss-markov) and [Whitening a linear model](#lemma-whitening-the-model); maximum likelihood and the Cramér–Rao bound under Gaussian noise: [Least squares is maximum likelihood under Gaussian noise](#theorem-least-squares-maximum-likelihood) and [The Cramér–Rao bound](#theorem-cramer-rao-bound).
- Tool 2, equation (S4): [Woodbury matrix identity](#theorem-woodbury-identity). Tool 3, equation (S5): [Push-through identity](#theorem-push-through-identity).
- Equations (6)–(7) and the assumptions: [Linear state-space model](#def-linear-state-space-model).
- Equations (8)–(14): [The error of the no-data prediction](#lemma-no-data-prediction-error) and [Prediction and measurement as one linear model](#theorem-stacked-model).
- Equations (15)–(19), the first, second and standard forms and the gain: [The Kalman update](#theorem-kalman-forms).
- Equations (S20)–(S24), correlated noise: [The stacked model with correlated noise](#theorem-correlated-stacked-model) and [The Kalman update with correlated noise](#theorem-kalman-correlated).
- Interpretation: the conditional mean and its optimality under Gaussian noise, [The Kalman filter as a Bayesian filter](#theorem-gaussian-kalman-filter); equation (25), part 4 of [The Kalman update](#theorem-kalman-forms); $\tilde Q$ as the no-data covariance, [The error of the no-data prediction](#lemma-no-data-prediction-error); equation (26) and its gradient, [The variational form of the update](#theorem-kalman-variational-form); the sizes of the inverses, the remark after [The Kalman update](#theorem-kalman-forms); the recursion over time, [Forward elimination is the Kalman filter](#theorem-forward-elimination-filter).
- Algorithm 1, sequential filtering: [Sequential updates](#theorem-sequential-updates).
- Equations (27)–(29): [The batch model](#theorem-batch-model). Equations (30)–(32) and (36)–(38): [Block-tridiagonal systems](#theorem-block-tridiagonal-systems). Equation (33): [Forward elimination is the Kalman filter](#theorem-forward-elimination-filter). Equations (34)–(35) and $P_{k|n} \preceq P_k$: [The Rauch–Tung–Striebel smoother](#theorem-rts-smoother).
- Both worked examples: [Worked example](#page-worked-example).

**Masnadi-Shirazi, Masnadi-Shirazi and Dastgheib, *A Step by Step Mathematical Derivation and Tutorial on Kalman Filters*** [@masnadi-shirazi-step-by-step]:

- Sections 2 and 6.1, the model: [Linear state-space model](#def-linear-state-space-model) and [White noise](#def-white-noise).
- Section 3.1, distribution functions, means as integrals and covariance matrices: [Distribution function](#def-distribution-function), [Transfer to the distribution](#theorem-transfer), [Laws of the covariance matrix](#theorem-covariance-laws) and [Independent random vectors are uncorrelated](#theorem-independent-vectors-uncorrelated).
- Section 3.2, the space of random vectors, its inner product and norm: [Square-integrable random variables](#theorem-l2-semi-inner-product).
- Section 4, the Gauss–Markov estimate by minimum norm: [Bias and variance of a linear estimate](#theorem-mean-squared-error-split), [Minimum-norm solutions](#theorem-minimum-norm-solution) and [The Gauss–Markov theorem](#theorem-gauss-markov).
- Theorem 5.1: [The minimum-variance estimate](#theorem-minimum-variance-estimate). Corollaries 5.1 and 5.2: [Minimum-variance estimates in a linear model](#theorem-minimum-variance-linear-model). Theorems 5.2 and 5.3: [Linear maps and weighted errors](#theorem-minimum-variance-transforms), with [Square roots of positive semidefinite matrices](#theorem-psd-square-root). Theorem 5.4: [Updating a projection](#theorem-projection-update). Example 5.3.1: [Updating the estimate](#theorem-minimum-variance-update).
- Theorem 6.1: [The Kalman filter by projection](#theorem-projection-kalman-filter) and [The Kalman filter with known means](#theorem-projection-kalman-filter-means).
- Section 7, the general Bayesian filter, MMSE and MAP: [The Bayesian filtering recursion](#theorem-bayesian-filter), [Bayes' rule for densities](#theorem-bayes-rule), [The conditional mean minimizes the mean squared error](#theorem-conditional-mean-is-best) and [MAP estimate](#def-map-estimate).
- Section 8, the Gaussian closed form, the product of Gaussian densities and its determinant identity: [Products of Gaussian densities](#theorem-gaussian-product), [Matrix determinant lemma](#theorem-matrix-determinant-lemma) and [The Kalman filter as a Bayesian filter](#theorem-gaussian-kalman-filter).
