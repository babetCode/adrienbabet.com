---
title: Random variables as vectors
subtitle: Square-integrable random variables form a vector space with the semi-inner product E[XY]
label: page-random-variables-as-vectors
# subject: Probability theory
description: "Square-integrable random variables form a real vector space, E[XY] is a semi-inner product on it, its Gram matrices are second-moment matrices E[yyᵀ], and the random vectors with square-integrable coordinates form a vector space with the semi-inner product E[xᵀy] = tr E[xyᵀ]; with the Cauchy–Schwarz inequality for random variables."
---

Masnadi-Shirazi, Masnadi-Shirazi and Dastgheib derive the Kalman filter by treating random variables as vectors: the length of a random variable is the square root of its mean square, two random variables are perpendicular when the mean of their product is $0$, and the best estimate of one random variable from others is the orthogonal projection onto their span [@masnadi-shirazi-step-by-step, sec. 3.2]. This page checks that random variables fit the definitions of the [Orthogonal projections](#page-orthogonal-projections) page, so that its theorems apply to them.

Throughout, $\mu$ is a {term}`probability measure` on a {term}`measurable space` $(\Omega, \mathcal F)$, and $E$ means $E_\mu$.

(theorem-l2-semi-inner-product)=
::::{prf:theorem} Square-integrable random variables {topics}`Square-integrable function; as a vector, Semi-inner product; of random variables, Cauchy–Schwarz inequality; for random variables, Gram matrix; of random variables, Real vector space; of random variables`
:enumerated: false

1. The {term}`square-integrable functions <Square-integrable function>` on $\Omega$, with the sum $X + Y : \omega \mapsto X(\omega) + Y(\omega)$, the multiples $c X : \omega \mapsto c X(\omega)$ and the constant $0$, form a {term}`real vector space` $L^2(\mu)$.
2. $\langle X, Y \rangle := E[XY]$ is a {term}`semi-inner product` on $L^2(\mu)$, with {term}`seminorm` $\|X\| = \sqrt{E[X^2]}$. It is not an inner product in general: a random variable that is $0$ except on an event of probability $0$ has $E[X^2] = 0$.
3. For $y_1, \ldots, y_m \in L^2(\mu)$, their {term}`Gram matrix` is $E[y y^\top]$, the {term}`mean <Mean matrix>` of the {term}`outer product` of the {term}`random vector` $y = (y_1, \ldots, y_m)$ with itself.
4. *(Cauchy–Schwarz)* $E[XY]^2 \le E[X^2] \, E[Y^2]$ for all $X, Y \in L^2(\mu)$.
5. The random vectors in $\mathbb R^n$ with square-integrable coordinates form a real vector space, with the semi-inner product $\langle x, y \rangle := E[x^\top y] = \operatorname{tr} E[x y^\top]$ ({term}`dot product`, {term}`trace`).

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* Sums and multiples of square-integrable functions are square-integrable by [Linear combinations of square-integrable functions](#lemma-square-integrable-linear-combinations), and the laws of a {term}`real vector space` hold value by value, by [ℝ is an ordered field](#interface-real-ordered-field) and [Function extensionality](#interface-function-extensionality).

*Part 2.* $XY$ is integrable by [Square-integrable functions are integrable](#lemma-square-integrable-functions-integrable). Symmetry is commutativity at each $\omega$, linearity in the first argument is [Linearity of the mean](#lemma-linearity-of-mean), and $E[X^2] \ge 0$ by part 2 of [Laws of the integral](#theorem-integral-laws).

*Part 3.* The entry $(i, j)$ of $E[y y^\top]$ is $E[y_i y_j] = \langle y_i, y_j \rangle$ ({term}`mean matrix`).

*Part 4* is the [Cauchy–Schwarz inequality](#theorem-cauchy-schwarz-semi-inner-product) for this semi-inner product.

*Part 5.* The vector space laws hold coordinate by coordinate. $E[x^\top y] = \sum_i E[x_i y_i]$ by Linearity of the mean, which is the sum of the semi-inner products of the coordinates, so it is a semi-inner product, and it equals $\operatorname{tr} E[x y^\top]$ by part 1 of [Laws of the trace and the Loewner order](#theorem-loewner-and-trace) and part 2 of [Laws of the mean vector](#theorem-mean-laws).
:::
::::

For example, for random variables with mean $0$, $\langle X, Y \rangle$ is their {term}`covariance` and $\|X\|^2$ their {term}`variance`, so uncorrelated random variables with mean $0$ are {term}`orthogonal <Orthogonal vectors>`, and the length of the error of an estimate is the square root of its mean squared error. For a random vector $x$ with mean $0$, $\|x\|^2 = E[x^\top x] = \operatorname{tr} \operatorname{Cov}(x)$, by part 6 of [Laws of the covariance matrix](#theorem-covariance-laws): the sum of the variances of its coordinates.
