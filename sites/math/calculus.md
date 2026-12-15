---
title: Calculus
subtitle: Limits, and the facts about measurable functions and integrals that the Probabilities chapter assumes
label: page-calculus
# subject: Calculus
description: "This chapter is not written yet. It will build limits of sequences and the monotone convergence theorem from the interface, and prove the three facts that the Probabilities chapter states without proof."
---

This chapter is not written yet. It will build, from the [interface](#page-foundations), the analysis that the [Probabilities](#page-probabilities) chapter uses but doesn't prove. That chapter states three facts and marks them "(not expanded)". In each, $\mu$ is a {term}`probability measure` on a {term}`measurable space` $(\Omega, \mathcal F)$:

- **[Sums, products and maxima of measurable functions](#lemma-measurable-function-arithmetic).** If $X, Y : \Omega \to \mathbb R$ are {term}`measurable functions <Measurable function>` and $c$ is a real number, then $X + Y$, $X \cdot Y$, $\max(X, Y)$ and the constant function with value $c$ are measurable.
- **[Linearity of the integral](#lemma-linearity-of-integral).** If $f, g : \Omega \to \mathbb R$ are measurable and nonnegative, with finite integrals ({term}`Lebesgue integral`), and $a, b \ge 0$ are real numbers, then $\int (a f + b g) \, d\mu = a \int f \, d\mu + b \int g \, d\mu$; and $\int c \, d\mu = c$ for every real number $c \ge 0$.
- **[Mean of a product of independent functions](#lemma-mean-of-independent-product).** If $X$ and $Y$ are {term}`integrable <Integrable function>` and {term}`independent <Independent functions>`, then $X \cdot Y$ is integrable and $E_\mu(X Y) = E_\mu X \cdot E_\mu Y$ ({term}`mean`).

Their proofs need limits of sequences of real numbers, which [ℝ is complete](#interface-real-completeness) provides, and the monotone convergence theorem: if nonnegative measurable functions $f_0 \le f_1 \le \dots$ have $f(\omega)$ as the least upper bound of the values $f_n(\omega)$ at each $\omega$, then $\int f \, d\mu$ is the least upper bound of the integrals $\int f_n \, d\mu$. Like the other chapters after the [Foundations](#page-foundations), this chapter will rest on the interface alone, so it reads the same over either foundation.
