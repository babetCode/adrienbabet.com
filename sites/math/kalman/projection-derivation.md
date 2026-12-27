---
title: The filter by orthogonal projection
subtitle: Masnadi-Shirazi's derivation of the Kalman filter as the recursive minimum-variance estimate
label: page-projection-derivation
# subject: Kalman filter
description: "The minimum-variance estimate of each state from all measurements so far, defined by orthogonal projection, satisfies the Kalman recursion: the measurement update through the innovation and the time update through the state matrix, with the covariance recursion P_(k+1) = F P_(k|k) Fᵀ + Q; with known means, by centering."
---

Masnadi-Shirazi, Masnadi-Shirazi and Dastgheib define the estimate of a state from the measurements so far as its orthogonal projection onto their span: the linear estimate with the least mean squared error [@masnadi-shirazi-step-by-step, sec. 6]. Their Theorem 6.1 says that these projections can be computed recursively, one measurement at a time, by the Kalman filter. This page proves it with [Updating the estimate](#theorem-minimum-variance-update), which does the measurement update, and a short argument for the time update.

## The estimates

Consider a [linear state-space model](#def-linear-state-space-model) whose known inputs $c_k$ are $0$ and whose initial state has mean $E x_0 = 0$. Then every state and measurement has mean $0$, by induction with [Laws of the mean vector](#theorem-mean-laws). For $k \ge 1$ and $j \ge 0$, let $\hat x_{k|j}$ be the minimum-variance estimate of $x_k$ from the {term}`stacked vector` of $z_1, \ldots, z_j$, given by [The minimum-variance estimate](#theorem-minimum-variance-estimate), with $\hat x_{k|0} := 0$; each coordinate of $\hat x_{k|j}$ is the {term}`orthogonal projection` of the coordinate of $x_k$ onto the span of the coordinates of $z_1, \ldots, z_j$. Let

$$P_k := E\big[(x_k - \hat x_{k|k - 1})(x_k - \hat x_{k|k - 1})^\top\big], \qquad P_{k|k} := E\big[(x_k - \hat x_{k|k})(x_k - \hat x_{k|k})^\top\big]$$

be the error matrices of the prediction and of the filtered estimate, which are their error covariances, since the errors have mean $0$.

(theorem-projection-kalman-filter)=
::::{prf:theorem} The Kalman filter by projection {topics}`Kalman filter; by projection, Orthogonal projection; and the Kalman filter`
:enumerated: false

In this setting, for every $k \ge 1$ the matrices $E[\zeta_k \zeta_k^\top]$ of the stacked $\zeta_k := (z_1, \ldots, z_k)$ are {term}`invertible <Invertible matrix>`, so the estimates are defined, and with $K_k := P_k H_k^\top (H_k P_k H_k^\top + R_k)^{-1}$:

1. $\hat x_{1|0} = 0$ and $P_1 = F_1 \operatorname{Cov}(x_0) F_1^\top + Q_1$;
2. *(measurement update)* $\hat x_{k|k} = \hat x_{k|k - 1} + K_k (z_k - H_k \hat x_{k|k - 1})$ and $P_{k|k} = P_k - K_k H_k P_k$;
3. *(time update)* $\hat x_{k + 1|k} = F_{k + 1} \hat x_{k|k}$ and $P_{k + 1} = F_{k + 1} P_{k|k} F_{k + 1}^\top + Q_{k + 1}$.

Together, $\hat x_{k + 1|k} = F_{k + 1} \hat x_{k|k - 1} + F_{k + 1} K_k (z_k - H_k \hat x_{k|k - 1})$ and $P_{k + 1} = F_{k + 1} \big(P_k - P_k H_k^\top (H_k P_k H_k^\top + R_k)^{-1} H_k P_k\big) F_{k + 1}^\top + Q_{k + 1}$, which are Masnadi-Shirazi's equations (6) and (7) with $\Phi_k = F_{k + 1}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By induction on $k$. The uncorrelatedness facts used below are those of [What the noise is uncorrelated with](#lemma-state-space-uncorrelated); for random vectors with mean $0$, being uncorrelated means $E[a b^\top] = 0$, by part 1 of [Laws of the covariance matrix](#theorem-covariance-laws).

*Part 1.* With no measurements, $\hat x_{1|0} = 0$, so $P_1 = E[x_1 x_1^\top] = \operatorname{Cov}(F_1 x_0 + w_1) = F_1 \operatorname{Cov}(x_0) F_1^\top + Q_1$, by parts 3 and 4 of Laws of the covariance matrix.

*Part 2.* The new measurement is $z_k = H_k x_k + v_k$, where $v_k$ is uncorrelated with $x_k$ and with $z_1, \ldots, z_{k - 1}$, and $P_k$ is the error matrix of $\hat x_{k|k - 1}$. For $k = 1$, part 1 of [Minimum-variance estimates in a linear model](#theorem-minimum-variance-linear-model), with $W := H_1$, $R := P_1$ and $Q := R_1$, gives the claim, since $H_1 P_1 H_1^\top + R_1$ is positive definite by part 3 of [Congruence](#theorem-congruence) and so invertible. For $k \ge 2$, [Updating the estimate](#theorem-minimum-variance-update), with $y_p := \zeta_{k - 1}$, $\beta := x_k$, $W := H_k$, $\varepsilon := v_k$, $Q := R_k$ and $\Re := P_k$, gives the claim, and its proof shows that $E[\zeta_k \zeta_k^\top]$ is invertible, its Schur complement $H_k P_k H_k^\top + R_k$ being positive definite.

*Part 3.* $x_{k + 1} = F_{k + 1} x_k + w_{k + 1}$, and $w_{k + 1}$ is uncorrelated with $z_1, \ldots, z_k$, so its minimum-variance estimate from $\zeta_k$ is $E[w_{k + 1} \zeta_k^\top] E[\zeta_k \zeta_k^\top]^{-1} \zeta_k = 0$. The minimum-variance estimate is linear in the estimated vector, by its formula and part 1 of [Linear maps and weighted errors](#theorem-minimum-variance-transforms), so $\hat x_{k + 1|k} = F_{k + 1} \hat x_{k|k}$. The error is $x_{k + 1} - \hat x_{k + 1|k} = F_{k + 1} (x_k - \hat x_{k|k}) + w_{k + 1}$, where $x_k - \hat x_{k|k}$ is a combination of $x_0$, the $w_j$ with $j \le k$ and the $v_j$ with $j \le k$, hence uncorrelated with $w_{k + 1}$; so its covariance is $F_{k + 1} P_{k|k} F_{k + 1}^\top + Q_{k + 1}$, by parts 3 and 4 of Laws of the covariance matrix.
:::
::::

## The innovations

The innovation is the part of a measurement that the earlier measurements could not predict. If the filter uses all the information in them, the innovations should have nothing in common. They do not: they are uncorrelated over time. In practice, this is how a filter is tested. If the innovations of a running filter are correlated, or if their covariance is not $S_k$, the model does not fit the system.

(theorem-innovations-are-uncorrelated)=
::::{prf:theorem} The innovations are white noise {topics}`Innovation; is white noise, White noise; innovations`
:enumerated: false

In the setting of [The Kalman filter by projection](#theorem-projection-kalman-filter), the {term}`innovations <Innovation>` $\nu_k := z_k - H_k \hat x_{k|k - 1}$ have mean $0$ and {term}`covariance <Covariance matrix>` $S_k := H_k P_k H_k^\top + R_k$, and $\nu_j$ and $\nu_k$ are {term}`uncorrelated <Uncorrelated random vectors>` for $j \neq k$.

:::{prf:proof}
:enumerated: false
:class: dropdown

All the random vectors here have mean $0$, by [Laws of the mean vector](#theorem-mean-laws), so covariances are means of outer products, by part 1 of [Laws of the covariance matrix](#theorem-covariance-laws). We have $\nu_k = H_k (x_k - \hat x_{k|k - 1}) + v_k$, and $v_k$ is uncorrelated with $x_k$ and with $z_1, \ldots, z_{k - 1}$, by [What the noise is uncorrelated with](#lemma-state-space-uncorrelated), so $\operatorname{Cov}(\nu_k) = H_k P_k H_k^\top + R_k$, by parts 3 and 4 of Laws of the covariance matrix.

Let $j < k$. By part 2 of [The minimum-variance estimate](#theorem-minimum-variance-estimate), $x_k - \hat x_{k|k - 1}$ is uncorrelated with $z_1, \ldots, z_{k - 1}$, and so is $v_k$, hence $\nu_k$ as well. Since $\nu_j$ is a fixed linear combination of the coordinates of $z_1, \ldots, z_j$, $\operatorname{Cov}(\nu_k, \nu_j) = 0$, by part 3 of Laws of the covariance matrix.
:::
::::

## Known means

When the initial state has a known mean $m_0 := E x_0$ and the inputs $c_k$ are known, the same recursion holds for the best affine estimates, those of the form $\text{constant} + K \zeta_k$: subtract the means, estimate, and add them back.

(theorem-projection-kalman-filter-means)=
::::{prf:theorem} The Kalman filter with known means {topics}`Kalman filter; with known means`
:enumerated: false

In a {term}`linear state-space model`, let $\bar x_k := E x_k$, so that $\bar x_0 = m_0$ and $\bar x_k = F_k \bar x_{k - 1} + c_k$, and $E z_k = H_k \bar x_k$. Define $\hat x_{k|j} := \bar x_k + \hat e_{k|j}$, where $\hat e_{k|j}$ is the minimum-variance estimate of $x_k - \bar x_k$ from the stacked $z_1 - E z_1, \ldots, z_j - E z_j$. Then $\hat x_{1|0} = F_1 m_0 + c_1$, the measurement update of part 2 of [The Kalman filter by projection](#theorem-projection-kalman-filter) holds unchanged, and the time update is $\hat x_{k + 1|k} = F_{k + 1} \hat x_{k|k} + c_{k + 1}$, with the same covariances.

:::{prf:proof}
:enumerated: false
:class: dropdown

The centered vectors $x_k - \bar x_k$, $w_k$ and $v_k$ form a linear state-space model with inputs $0$ and initial mean $0$, with the same matrices, by [Laws of the mean vector](#theorem-mean-laws): $x_k - \bar x_k = F_k (x_{k - 1} - \bar x_{k - 1}) + w_k$ and $z_k - E z_k = H_k (x_k - \bar x_k) + v_k$. [The Kalman filter by projection](#theorem-projection-kalman-filter) applies to it, and adding the means back gives the claims: for example, $z_k - E z_k - H_k \hat e_{k|k - 1} = z_k - H_k \hat x_{k|k - 1}$, since $E z_k = H_k \bar x_k$.
:::
::::

With an initial estimate $\hat x_0 := m_0$ of error covariance $P_0 := \operatorname{Cov}(x_0)$, this is the recursion that Masnadi-Shirazi, Masnadi-Shirazi and Dastgheib start from $\hat x_{0|-1}$ and $P_0$ [@masnadi-shirazi-step-by-step, Theorem 6.1].
