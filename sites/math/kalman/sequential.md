---
title: Sequential updates
subtitle: Processing uncorrelated measurements one at a time, with divisions instead of a matrix inverse
label: page-sequential-updates
# subject: Kalman filter
description: "When the m measurements of a step have uncorrelated noises, so that R is diagonal, the Kalman update can be done one scalar measurement at a time, each with gain Q̃h/(σ² + hᵀQ̃h); the result equals the joint update, by the second form of the update in information matrices."
---

The standard form of the [Kalman update](#theorem-kalman-forms) inverts the $m \times m$ matrix $R + H \tilde Q H^\top$. When the $m$ sensors have uncorrelated noises, so that $R$ is diagonal, the inverse can be avoided altogether: update with the first reading, then use the result as the prediction for the second, and so on. Each step divides by a number [@chiani-simple-derivation, box "Sequential Kalman filtering"].

(theorem-sequential-updates)=
::::{prf:theorem} Sequential updates {topics}`Kalman filter; one measurement at a time`
:enumerated: false

With the notation of [Prediction and measurement as one linear model](#theorem-stacked-model), suppose $R$ is the {term}`diagonal matrix` with diagonal entries $\sigma_1^2, \ldots, \sigma_m^2 > 0$, and let $h_i^\top$ be the $i$-th row of $H$, so that $z_i = h_i^\top x' + v_i$. Starting from $x_0 := \hat x'_-$ and $P_0 := \tilde Q$, define for $i = 1, \ldots, m$

$$K_i := \frac{P_{i - 1} h_i}{\sigma_i^2 + h_i^\top P_{i - 1} h_i}, \qquad x_i := (I - K_i h_i^\top) x_{i - 1} + K_i z_i, \qquad P_i := (I - K_i h_i^\top) P_{i - 1}$$

({term}`outer product`, {term}`bilinear form`). Then each $P_i$ is {term}`positive definite <Positive definite matrix>`, and $x_m$ and $P_m$ are the estimate $\hat x'$ and the error covariance $P'$ of [The Kalman update](#theorem-kalman-forms).

:::{prf:proof}
:enumerated: false
:class: dropdown

Each step is the standard form of [The Kalman update](#theorem-kalman-forms) for a single scalar measurement, with $F := I$, $c := 0$ and $Q := 0$, so that the prediction is $x_{i - 1}$ with covariance $P_{i - 1}$, the measurement matrix is $h_i^\top$ and the noise variance is $\sigma_i^2$; the $1 \times 1$ inverse is a division by part 7 of [Laws of the inverse](#lemma-inverse-laws). By the second form of that theorem, which is an identity between matrices once $P_{i - 1}$ is positive definite,

$$P_i^{-1} = P_{i - 1}^{-1} + \frac{h_i h_i^\top}{\sigma_i^2}, \qquad P_i^{-1} x_i = P_{i - 1}^{-1} x_{i - 1} + \frac{h_i z_i}{\sigma_i^2},$$

and $P_i$ is positive definite by part 3 of [Congruence](#theorem-congruence) and [Positive definite matrices are invertible](#theorem-positive-definite-invertible), by induction on $i$. Adding these equations for $i = 1, \ldots, m$ gives

$$P_m^{-1} = \tilde Q^{-1} + \sum_{i = 1}^m \frac{h_i h_i^\top}{\sigma_i^2} = \tilde Q^{-1} + H^\top R^{-1} H, \qquad P_m^{-1} x_m = \tilde Q^{-1} \hat x'_- + H^\top R^{-1} z,$$

since $R^{-1}$ is diagonal with entries $1/\sigma_i^2$ by [Inverses of block-triangular matrices](#theorem-block-triangular-inverses), and $(H^\top R^{-1} H)_{jk} = \sum_i H_{ij} H_{ik} / \sigma_i^2$ and $(H^\top R^{-1} z)_j = \sum_i H_{ij} z_i / \sigma_i^2$. These are the second form of [The Kalman update](#theorem-kalman-forms), so $P_m = P'$ and $x_m = P_m (\tilde Q^{-1} \hat x'_- + H^\top R^{-1} z) = \hat x'$.
:::
::::

The same argument applies when $R$ is block diagonal: the update can then be done one block of correlated sensors at a time [@chiani-simple-derivation, box "Sequential Kalman filtering"].
