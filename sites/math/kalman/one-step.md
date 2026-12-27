---
title: The Kalman update by least squares
subtitle: One step of the Kalman filter as the best linear unbiased estimate of a stacked linear model, in its four forms
label: page-kalman-update
# subject: Kalman filter
description: "Chiani, Petris and Win's derivation: the prediction and the measurement stack into one linear model, whose best linear unbiased estimate is the Kalman update; its first form with an (s + m) × (s + m) inverse, its second form in information matrices, its standard form with the Kalman gain K = Q̃Hᵀ(R + HQ̃Hᵀ)⁻¹, the innovation form, and the variational form as the minimizer of a weighted sum of squares."
---

This page derives one step of the Kalman filter. The idea of Chiani, Petris and Win is to treat the prediction from the previous estimate as one more measurement of the new state [@chiani-simple-derivation]. Stacked on top of the sensor's measurement, it gives a [linear model](#def-linear-model) in which the new state is the unknown, and [the Gauss–Markov theorem](#theorem-gauss-markov) gives its best linear unbiased estimate at once. The rest is matrix algebra: three identities of the [Linear algebra](#page-linear-algebra) chapter turn that estimate into the familiar formulas of the filter.

## The stacked model

Fix one step of a [linear state-space model](#def-linear-state-space-model): the previous state $x$ moves to $x' = F x + c + w$, and the sensor reads $z = H x' + v$, with $x' \in \mathbb R^s$ and $z \in \mathbb R^m$. We have an estimate $\hat x$ of $x$ whose error $e := \hat x - x$ has mean $0$ and covariance $P$. The noises $w$ and $v$ have mean $0$ and covariances $Q$ and $R$, with $R$ {term}`positive definite <Positive definite matrix>`, and $e$, $w$ and $v$ are pairwise {term}`uncorrelated <Uncorrelated random vectors>` [@chiani-simple-derivation, p. 4]. The [correlated noise](#page-correlated-noise) page drops the last assumption for $w$ and $v$.

(theorem-stacked-model)=
::::{prf:theorem} Prediction and measurement as one linear model {topics}`Linear model; of a Kalman step`
:enumerated: false

With the notation above, let $\hat x'_- := F \hat x + c$ be the {term}`no-data prediction` and $\tilde Q := F P F^\top + Q$, and suppose $\tilde Q$ is positive definite. Then

$$\underbrace{\begin{bmatrix} \hat x'_- \\ z \end{bmatrix}}_{y} = \underbrace{\begin{bmatrix} I \\ H \end{bmatrix}}_{A} x' + \underbrace{\begin{bmatrix} F e - w \\ v \end{bmatrix}}_{n}$$

is a {term}`linear model` with noise covariance $R_n = \begin{bmatrix} \tilde Q & 0 \\ 0 & R \end{bmatrix}$, and $A$ has {term}`full column rank` ({term}`stacked vector`, {term}`block matrix`).

:::{prf:proof}
:enumerated: false
:class: dropdown

The first block row is [The error of the no-data prediction](#lemma-no-data-prediction-error), rearranged, and the second is the measurement equation; part 1 of [Products with block matrices](#lemma-block-vector-products) assembles them. The noise has mean $0$ by [Laws of the mean vector](#theorem-mean-laws). Its covariance is given by part 5 of [Laws of the covariance matrix](#theorem-covariance-laws): $\operatorname{Cov}(Fe - w) = \tilde Q$ by The error of the no-data prediction, $\operatorname{Cov}(v) = R$, and $\operatorname{Cov}(Fe - w, v) = F \operatorname{Cov}(e, v) - \operatorname{Cov}(w, v) = 0$ by parts 3 and 4 of that theorem. $R_n$ is positive definite by part 4 of [Congruence](#theorem-congruence). $A x' = 0$ forces $x' = 0$ from its first block, so $A$ has full column rank by part 2 of [Rank](#theorem-rank).
:::
::::

## Four forms of the update

(theorem-kalman-forms)=
::::{prf:theorem} The Kalman update {topics}`Kalman filter; update, Kalman gain; formula, Innovation; in the update`
:enumerated: false

With the notation of [Prediction and measurement as one linear model](#theorem-stacked-model), the {term}`best linear unbiased estimator` of $x'$ is $\hat x'$, with error covariance $P'$, where:

1. *(first form)* $\hat x' = (A^\top R_n^{-1} A)^{-1} A^\top R_n^{-1} y$ and $P' = (A^\top R_n^{-1} A)^{-1}$;
2. *(second form)* $\hat x' = \big(\tilde Q^{-1} + H^\top R^{-1} H\big)^{-1} \big( \tilde Q^{-1} \hat x'_- + H^\top R^{-1} z \big)$ and $P' = \big(\tilde Q^{-1} + H^\top R^{-1} H\big)^{-1}$;
3. *(standard form)* with the *Kalman gain* $K := \tilde Q H^\top (R + H \tilde Q H^\top)^{-1}$, $\hat x' = (I - KH) \hat x'_- + K z$ and $P' = (I - KH) \tilde Q$;
4. *(innovation form)* $\hat x' = \hat x'_- + K (z - H \hat x'_-)$, the prediction corrected by the gain times the {term}`innovation`.

The matrices inverted in the three forms have sizes $(s + m) \times (s + m)$, then $s \times s$ and $m \times m$, then only $m \times m$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1* is [The Gauss–Markov theorem](#theorem-gauss-markov), applied to the linear model of [Prediction and measurement as one linear model](#theorem-stacked-model).

*Part 2.* $R_n^{-1} = \begin{bmatrix} \tilde Q^{-1} & 0 \\ 0 & R^{-1} \end{bmatrix}$ by [Inverses of block-triangular matrices](#theorem-block-triangular-inverses), so by part 2 of [Products with block matrices](#lemma-block-vector-products) and part 1 of [Transposes and equality of block matrices](#lemma-block-transpose),

$$A^\top R_n^{-1} A = \begin{bmatrix} I & H^\top \end{bmatrix} \begin{bmatrix} \tilde Q^{-1} & 0 \\ 0 & R^{-1} \end{bmatrix} \begin{bmatrix} I \\ H \end{bmatrix} = \tilde Q^{-1} + H^\top R^{-1} H, \qquad A^\top R_n^{-1} y = \tilde Q^{-1} \hat x'_- + H^\top R^{-1} z.$$

*Part 3.* The [Woodbury matrix identity](#theorem-woodbury-identity), with $A := \tilde Q^{-1}$, $U := H^\top$, $C := R^{-1}$ and $V := H$, gives $(\tilde Q^{-1} + H^\top R^{-1} H)^{-1} = \tilde Q - \tilde Q H^\top (R + H \tilde Q H^\top)^{-1} H \tilde Q = (I - KH) \tilde Q$; the matrix $R + H \tilde Q H^\top$ is positive definite by part 3 of [Congruence](#theorem-congruence), hence invertible by [Positive definite matrices are invertible](#theorem-positive-definite-invertible). The [Push-through identity](#theorem-push-through-identity), with $C := \tilde Q$, $U := H$ and $A := R$, gives $(\tilde Q^{-1} + H^\top R^{-1} H)^{-1} H^\top R^{-1} = K$. Substituting both into part 2, $\hat x' = (I - KH) \tilde Q \tilde Q^{-1} \hat x'_- + K z = (I - KH) \hat x'_- + K z$.

*Part 4* rearranges part 3 with the [Laws of products](#theorem-matrix-multiplication-laws).
:::
::::

So the update needs only one inverse, of the $m \times m$ matrix $R + H \tilde Q H^\top$, which is the covariance of the innovation; with a single sensor reading, $m = 1$, it is a division [@chiani-simple-derivation, p. 8]. The [Sequential updates](#page-sequential-updates) page extends this to every diagonal $R$.

For example, the robot's first step has $\tilde Q_1 = \begin{bmatrix} 1.26 & 0.5 \\ 0.5 & 1.01 \end{bmatrix}$ and $R + H \tilde Q_1 H^\top = 1.3$, so $K_1 = (1.26, 0.5)/1.3 \approx (0.969, 0.385)$, and the [Worked example](#page-worked-example) continues from there.

## Other gains

The filter can also be run with a gain other than $K$, for example a constant one that is cheap to compute. The next theorem gives the error covariance for every gain. For $L = K$, its formula is called the *Joseph form* of the covariance update. Programs often prefer it to $(I - KH)\tilde Q$, because it is a sum of two positive semidefinite matrices and stays one when $K$ is rounded.

(theorem-joseph-form)=
::::{prf:theorem} The Joseph form {topics}`Joseph form, Kalman gain; other gains, Covariance matrix; of a filter with any gain`
:enumerated: false

Let $\Pi \in \mathbb R^{s \times s}$ be a {term}`positive semidefinite matrix`, $R \in \mathbb R^{m \times m}$ a {term}`positive definite matrix` and $H \in \mathbb R^{m \times s}$, and let $S := H \Pi H^\top + R$ and $K := \Pi H^\top S^{-1}$ ({term}`inverse matrix`). For $L \in \mathbb R^{s \times m}$, let $J(L, \Pi) := (I - LH) \Pi (I - LH)^\top + L R L^\top$ ({term}`matrix transpose`).

1. $J(L, \Pi) = (I - KH) \Pi + (L - K) S (L - K)^\top$. So $J(K, \Pi) = (I - KH) \Pi$, and $J(K, \Pi) \preceq J(L, \Pi)$ for every $L$ ({term}`Loewner order`).
2. With the notation of [Prediction and measurement as one linear model](#theorem-stacked-model), the estimate $\hat x'_- + L(z - H \hat x'_-)$ of $x'$ has an error with mean $0$ and covariance $J(L, \tilde Q)$ ({term}`innovation`, {term}`covariance matrix`).

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* $S$ is positive definite, by parts 1 and 3 of [Congruence](#theorem-congruence), so it is invertible, by [Positive definite matrices are invertible](#theorem-positive-definite-invertible). Since $\Pi H^\top = K S$ and $H \Pi = S K^\top$, expanding with the [Laws of products](#theorem-matrix-multiplication-laws) gives

$$J(L, \Pi) = \Pi - L S K^\top - K S L^\top + L S L^\top = \Pi - K S K^\top + (L - K) S (L - K)^\top,$$

and $K S K^\top = K H \Pi$. The last term is positive semidefinite by part 1 of Congruence, and it is $0$ for $L = K$.

*Part 2.* The error is $\hat x'_- + L(H x' + v - H \hat x'_-) - x' = (I - LH)(\hat x'_- - x') + L v$. The error $\hat x'_- - x' = F e - w$ has mean $0$ and covariance $\tilde Q$, by [The error of the no-data prediction](#lemma-no-data-prediction-error), and is uncorrelated with $v$. Parts 3 and 4 of [Laws of the covariance matrix](#theorem-covariance-laws) give the claim.
:::
::::

## The variational form

The update balances two pulls: toward the prediction, with weight $\tilde Q^{-1}$, and toward agreement with the measurement, with weight $R^{-1}$. The estimate minimizes the total, and a less certain source pulls less.

(theorem-kalman-variational-form)=
::::{prf:theorem} The variational form of the update {topics}`Kalman filter; as a minimizer, Minimizer; of the Kalman update`
:enumerated: false

With the notation of [The Kalman update](#theorem-kalman-forms),

$$\hat x' = \operatorname*{argmin}_{\xi \in \mathbb R^s} \Big\{ (\xi - \hat x'_-)^\top \tilde Q^{-1} (\xi - \hat x'_-) + (z - H\xi)^\top R^{-1} (z - H\xi) \Big\},$$

and $\hat x'$ is the only point where the {term}`gradient` of the bracket is $0$ ({term}`minimizer`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Expanding with the [Laws of the dot product](#theorem-dot-product-laws), the bracket is $\xi^\top M \xi - 2 b^\top \xi + \text{const}$ with $M := \tilde Q^{-1} + H^\top R^{-1} H$, which is positive definite by part 3 of [Congruence](#theorem-congruence) and [Positive definite matrices are invertible](#theorem-positive-definite-invertible), and $b := \tilde Q^{-1} \hat x'_- + H^\top R^{-1} z$. [Minimizing a quadratic function](#theorem-quadratic-minimum) gives the only minimizer $M^{-1} b$, the only zero of the gradient, which is the second form of [The Kalman update](#theorem-kalman-forms). This is also the weighted least-squares estimate of part 3 of [The Gauss–Markov theorem](#theorem-gauss-markov), with the bracket equal to $(y - A\xi)^\top R_n^{-1} (y - A\xi)$.
:::
::::
