---
title: Correlated noise
subtitle: The Kalman update when the process noise and the measurement noise are correlated
label: page-correlated-noise
# subject: Kalman filter
description: "When the process noise w and the measurement noise v have cross-covariance C, the stacked noise is no longer block diagonal; a block-triangular change of variables decorrelates it, the best linear unbiased estimate does not change, and the update keeps its form with the gain K = (Q̃Hᵀ + C)(R + HC + CᵀHᵀ + HQ̃Hᵀ)⁻¹ and covariance P′ = Q̃ − K(HQ̃ + Cᵀ)."
---

In some systems the disturbance that moves the state also disturbs the sensor: a gust of wind pushes a drone and shakes its camera. Then the process noise $w$ and the measurement noise $v$ of the [Kalman update](#page-kalman-update) are correlated, with cross-covariance $C := \operatorname{Cov}(w, v)$ ({term}`cross-covariance matrix`). The stacked noise of [Prediction and measurement as one linear model](#theorem-stacked-model) is then no longer block diagonal, and Chiani, Petris and Win remove the correlation by a change of variables before applying the standard form [@chiani-simple-derivation, box "Generalization"].

## Decorrelating the noise

(theorem-correlated-stacked-model)=
::::{prf:theorem} The stacked model with correlated noise {topics}`Schur complement; decorrelating noise`
:enumerated: false

With the notation of [Prediction and measurement as one linear model](#theorem-stacked-model), but with $\operatorname{Cov}(w, v) = C$ instead of $0$, the noise $n$ has covariance $R_n = \begin{bmatrix} \tilde Q & -C \\ -C^\top & R \end{bmatrix}$. Suppose $R_n$ is {term}`positive definite <Positive definite matrix>`, and let $G := \begin{bmatrix} I & 0 \\ C^\top \tilde Q^{-1} & I \end{bmatrix}$. Then ({term}`block matrix`, {term}`inverse matrix`):

1. $G$ is {term}`invertible <Invertible matrix>`, and $G R_n G^\top = \begin{bmatrix} \tilde Q & 0 \\ 0 & \tilde R \end{bmatrix}$ with $\tilde R := R - C^\top \tilde Q^{-1} C$ positive definite;
2. $G y = G A x' + G n$ is a {term}`linear model` with $G y = \begin{bmatrix} \hat x'_- \\ \tilde z \end{bmatrix}$ and $G A = \begin{bmatrix} I \\ \tilde H \end{bmatrix}$, where $\tilde z := z + C^\top \tilde Q^{-1} \hat x'_-$ and $\tilde H := H + C^\top \tilde Q^{-1}$;
3. both linear models have the same {term}`best linear unbiased estimator` and the same error covariance.

:::{prf:proof}
:enumerated: false
:class: dropdown

*The covariance.* By parts 3 and 4 of [Laws of the covariance matrix](#theorem-covariance-laws), $\operatorname{Cov}(F e - w, v) = F \operatorname{Cov}(e, v) - \operatorname{Cov}(w, v) = -C$, and part 5 assembles $R_n$; part 2 gives the lower left block $-C^\top$. $\tilde Q$ is positive definite by part 4 of [Congruence](#theorem-congruence), hence invertible.

*Part 1.* $G$ is invertible by [Inverses of block-triangular matrices](#theorem-block-triangular-inverses). Multiplying out with part 2 of [Products with block matrices](#lemma-block-vector-products) and part 1 of [Transposes and equality of block matrices](#lemma-block-transpose),

$$G R_n G^\top = \begin{bmatrix} \tilde Q & -C \\ C^\top - C^\top & -C^\top \tilde Q^{-1} C + R \end{bmatrix} G^\top = \begin{bmatrix} \tilde Q & -C + \tilde Q \tilde Q^{-1} C \\ 0 & \tilde R \end{bmatrix} = \begin{bmatrix} \tilde Q & 0 \\ 0 & \tilde R \end{bmatrix},$$

using that $\tilde Q^{-1}$ is symmetric. This is positive definite by part 2 of [Congruence](#theorem-congruence), since $G^\top$ is invertible and so has full column rank, and $\tilde R$ is positive definite by part 4 of that theorem. $\tilde R$ is the {term}`Schur complement` of $\tilde Q$ in $R_n$.

*Part 2.* $G n$ has mean $0$ and covariance $G R_n G^\top$ by [Laws of the mean vector](#theorem-mean-laws) and part 3 of [Laws of the covariance matrix](#theorem-covariance-laws), and part 1 of Products with block matrices computes $G y$ and $G A$.

*Part 3.* For a matrix $K$, $K G^{-1}$ is unbiased for the new model exactly when $K$ is for the old one, since $K G^{-1} (G A) = K A$, and the errors $K G^{-1} G n = K n$ agree, by part 1 of the [Laws of products](#theorem-matrix-multiplication-laws). So the two models have the same unbiased linear estimators $K y = (K G^{-1})(G y)$ with the same error covariances, hence the same best one, by part 2 of [The Gauss–Markov theorem](#theorem-gauss-markov).
:::
::::

## The update with correlated noise

The decorrelated model has the block-diagonal noise of the uncorrelated case, with $\tilde H$, $\tilde R$ and $\tilde z$ in place of $H$, $R$ and $z$. Substituting them into the standard form gives the update.

(theorem-kalman-correlated)=
::::{prf:theorem} The Kalman update with correlated noise {topics}`Kalman filter; correlated noise, Cross-covariance matrix; of the noises, Kalman gain; with correlated noise`
:enumerated: false

With the notation of [The stacked model with correlated noise](#theorem-correlated-stacked-model), let

$$K := (\tilde Q H^\top + C)(R + HC + C^\top H^\top + H \tilde Q H^\top)^{-1}.$$

The {term}`best linear unbiased estimator` of $x'$ is $\hat x' = (I - KH) \hat x'_- + K z = \hat x'_- + K(z - H \hat x'_-)$, with error covariance $P' = \tilde Q - K (H \tilde Q + C^\top)$ ({term}`innovation`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By part 3 of [The stacked model with correlated noise](#theorem-correlated-stacked-model), it suffices to find the best linear unbiased estimator of the decorrelated model. It is that of [Prediction and measurement as one linear model](#theorem-stacked-model) with $\tilde H$, $\tilde R$ and $\tilde z$ in place of $H$, $R$ and $z$, since those are the only places where they enter the proof of [The Kalman update](#theorem-kalman-forms). So part 3 of that theorem gives $\hat x' = (I - \tilde K \tilde H) \hat x'_- + \tilde K \tilde z$ and $P' = (I - \tilde K \tilde H) \tilde Q$, with $\tilde K := \tilde Q \tilde H^\top (\tilde R + \tilde H \tilde Q \tilde H^\top)^{-1}$. By the [Laws of products](#theorem-matrix-multiplication-laws) and the [Laws of the transpose](#theorem-transpose-laws), with $\tilde Q^{-1}$ symmetric,

$$\tilde Q \tilde H^\top = \tilde Q H^\top + C, \qquad \tilde H \tilde Q \tilde H^\top = H \tilde Q H^\top + HC + C^\top H^\top + C^\top \tilde Q^{-1} C,$$

so $\tilde R + \tilde H \tilde Q \tilde H^\top = R + HC + C^\top H^\top + H \tilde Q H^\top$ and $\tilde K = K$. Then $\tilde z - \tilde H \hat x'_- = z - H \hat x'_-$, so $\hat x' = \hat x'_- + K(\tilde z - \tilde H \hat x'_-) = \hat x'_- + K(z - H \hat x'_-)$, and $\tilde H \tilde Q = H \tilde Q + C^\top$ gives $P' = \tilde Q - K(H \tilde Q + C^\top)$.
:::
::::

With $C = 0$ this is [The Kalman update](#theorem-kalman-forms) again. Apart from the gain, the estimate has exactly the form of the uncorrelated case [@chiani-simple-derivation, eqs. S23–S24].
