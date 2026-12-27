---
title: The Bayesian filter
subtitle: Prediction by integrating out the previous state, update by Bayes' rule, and the Kalman filter as their closed form under Gaussian noise
label: page-bayesian-filter
# subject: Kalman filter
description: "When the initial state and the noises have densities, the densities of the state given the measurements obey a recursion: prediction by the Chapman–Kolmogorov integral and update by Bayes' rule. With Gaussian densities the recursion stays Gaussian, its means and covariances are the Kalman filter, and the filtered estimate is both the conditional mean, which has the least mean squared error, and the MAP estimate."
---

The second part of Masnadi-Shirazi, Masnadi-Shirazi and Dastgheib's tutorial derives the Kalman filter from Bayes' rule [@masnadi-shirazi-step-by-step, Part II]. Instead of estimates and covariances, it propagates whole probability densities: the density of the current state given the measurements so far. Predicting integrates the previous state out; a new measurement multiplies by its likelihood and renormalizes. For Gaussian noise every density in sight is Gaussian, so it suffices to track a mean and a covariance, and they follow exactly the Kalman recursion.

## The model with densities

Fix a horizon $K \ge 1$, and consider a [linear state-space model](#def-linear-state-space-model) up to time $K$, with $x_k = F_k x_{k - 1} + c_k + w_k$ and $z_k = H_k x_k + v_k$, in which the random vector of all the noise, stacked as $(x_0, w_1, v_1, w_2, v_2, \ldots, w_K, v_K)$, has the density

$$p_0(x_0) \prod_{k = 1}^K q_k(w_k) \, r_k(v_k)$$

for {term}`probability densities <Probability density>` $p_0$, $q_k$ and $r_k$ that are positive everywhere, with finite second moments ({term}`finite product`). Such a product density is what it means for the initial state and the noises to be independent with densities. Write $Z_k$ for the stacked vector of $z_1, \ldots, z_k$, and $f(x_k \mid x_{k - 1}) := q_k(x_k - F_k x_{k - 1} - c_k)$ for the density of the next state given the current one.

(lemma-state-space-density)=
::::{prf:lemma} The density of states and measurements {topics}`Linear state-space model; density`
:enumerated: false

The stacked vector $(x_0, x_1, z_1, \ldots, x_K, z_K)$ has the density

$$p_0(x_0) \prod_{k = 1}^K q_k(x_k - F_k x_{k - 1} - c_k) \, r_k(z_k - H_k x_k).$$

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $N$ be the stacked noise and $Y$ the stacked states and measurements. Each block of $Y$ is its own noise block plus a fixed linear function of the earlier blocks of $Y$, plus a constant: $x_k = w_k + F_k x_{k - 1} + c_k$ and $z_k = v_k + H_k x_k$. By induction, $Y = L N + b$ for a {term}`lower triangular matrix` $L$ with diagonal entries $1$, and a constant vector $b$, and $N$ is recovered from $Y$ by $w_k = x_k - F_k x_{k - 1} - c_k$ and $v_k = z_k - H_k x_k$. For a Borel set $B$, $\mu(Y \in B) = \int 1_B(Lu + b) f_N(u) \, du$, with $f_N$ the noise density, by [Means as integrals against a density](#theorem-density-integrals); [Triangular substitution](#theorem-triangular-substitution), with $\prod_i L_{ii} = 1$, turns this into $\int 1_B(y) f_N(L^{-1}(y - b)) \, dy$, and $f_N(L^{-1}(y - b))$ is the displayed product.
:::
::::

## The recursion

(theorem-bayesian-filter)=
::::{prf:theorem} The Bayesian filtering recursion {topics}`Chapman–Kolmogorov equation, Bayes' rule; in filtering, Filtering; by densities, Conditional density; of a state`
:enumerated: false

For $k = 0, \ldots, K$, the stacked $(x_k, Z_k)$ has a {term}`density <Density of a random vector>` $g_k$, with $g_0 := p_0$, given by

$$\pi_k(x_k, Z_{k - 1}) := \int f(x_k \mid x_{k - 1}) \, g_{k - 1}(x_{k - 1}, Z_{k - 1}) \, dx_{k - 1}, \qquad g_k(x_k, Z_k) := r_k(z_k - H_k x_k) \, \pi_k(x_k, Z_{k - 1}),$$

where $\pi_k$ is the density of $(x_k, Z_{k - 1})$. Consequently, wherever the densities of $Z_{k - 1}$ and $Z_k$ are positive and finite, the {term}`conditional densities <Conditional density>` satisfy

$$p(x_k \mid Z_{k - 1}) = \int f(x_k \mid x_{k - 1}) \, p(x_{k - 1} \mid Z_{k - 1}) \, dx_{k - 1}, \qquad p(x_k \mid Z_k) = \frac{r_k(z_k - H_k x_k) \, p(x_k \mid Z_{k - 1})}{\int r_k(z_k - H_k x) \, p(x \mid Z_{k - 1}) \, dx}.$$

:::{prf:proof}
:enumerated: false
:class: dropdown

Start from [The density of states and measurements](#lemma-state-space-density) and integrate variables out with [Marginal densities](#theorem-marginal-density) and [Tonelli's theorem](#theorem-tonelli). Integrating out $z_K$, then $x_K$, then $z_{K - 1}$, and so on down to the variables after $z_k$, removes the factors $r_j$ and $q_j$ for $j > k$, each of which integrates to $1$, so $(x_0, x_1, z_1, \ldots, x_k, z_k)$ has density $p_0(x_0) \prod_{j \le k} q_j(\cdot) r_j(\cdot)$. Integrating out $x_0$, then $x_1$, and so on up to $x_{k - 1}$, by induction, the remaining variables have density $g_j(x_j, Z_j) \prod_{j < i \le k} q_i(\cdot) r_i(\cdot)$ after $x_0, \ldots, x_{j - 1}$ are integrated out: integrating out $x_j$ turns $g_j(x_j, Z_j) \, q_{j + 1}(x_{j + 1} - F_{j + 1} x_j - c_{j + 1})$ into $\pi_{j + 1}(x_{j + 1}, Z_j)$, by [Linearity of the integral](#lemma-linearity-of-integral), and $r_{j + 1}$ then makes $g_{j + 1}$. Leaving out the last factor $r_k$ gives $\pi_k$ as the density of $(x_k, Z_{k - 1})$.

For the conditional densities, divide by the densities $c_{k - 1}(Z_{k - 1}) = \int g_{k - 1}(x, Z_{k - 1}) \, dx$ and $c_k(Z_k)$ of $Z_{k - 1}$ and $Z_k$, by Marginal densities and the definition of a {term}`conditional density`; the prediction formula is the formula for $\pi_k$ divided by $c_{k - 1}$, and the update is [Bayes' rule for densities](#theorem-bayes-rule), with the likelihood $z_k \mapsto r_k(z_k - H_k x_k)$, a probability density for each $x_k$, and the prior $p(x_k \mid Z_{k - 1})$.
:::
::::

The first formula is the *Chapman–Kolmogorov equation* of the prediction step, and the second is the *update*, or correction, step. Masnadi-Shirazi, Masnadi-Shirazi and Dastgheib assume that the next state depends on the past only through the current state, and the new measurement only through the current state [@masnadi-shirazi-step-by-step, sec. 7]; with the product density above, both are consequences, built into the form of $g_k$.

## Gaussian noise: the Kalman filter

(theorem-gaussian-kalman-filter)=
::::{prf:theorem} The Kalman filter as a Bayesian filter {topics}`Kalman filter; as a Bayesian filter, Conditional mean; of a state, MAP estimate; of a state`
:enumerated: false

Suppose $p_0 = G(\cdot \, ; \hat x_0, P_0)$, $q_k = G(\cdot \, ; 0, Q_k)$ and $r_k = G(\cdot \, ; 0, R_k)$, with $P_0$, $Q_k$ and $R_k$ {term}`positive definite <Positive definite matrix>` ({term}`Gaussian density`). Let $\hat x_{0|0} := \hat x_0$ and $P_{0|0} := P_0$, and for $k \ge 1$

$$\hat x_{k|k - 1} := F_k \hat x_{k - 1|k - 1} + c_k, \qquad P_{k|k - 1} := F_k P_{k - 1|k - 1} F_k^\top + Q_k,$$

$$K_k := P_{k|k - 1} H_k^\top \big(H_k P_{k|k - 1} H_k^\top + R_k\big)^{-1}, \quad \hat x_{k|k} := \hat x_{k|k - 1} + K_k (z_k - H_k \hat x_{k|k - 1}), \quad P_{k|k} := (I - K_k H_k) P_{k|k - 1}.$$

Then, for every value of $Z_k$, $p(x_k \mid Z_{k - 1}) = G(x_k; \hat x_{k|k - 1}, P_{k|k - 1})$ and $p(x_k \mid Z_k) = G(x_k; \hat x_{k|k}, P_{k|k})$. So, given the measurements $z_1, \ldots, z_k$, the {term}`conditional mean` of $x_k$ is $\hat x_{k|k}$, its conditional covariance is $P_{k|k}$, $\hat x_{k|k}$ is also the {term}`MAP estimate`, and no estimate of $x_k$ from $z_1, \ldots, z_k$ has a smaller mean squared error.

:::{prf:proof}
:enumerated: false
:class: dropdown

By induction on $k$, we show $g_k(x, Z_k) = c_k(Z_k) \, G(x; \hat x_{k|k}, P_{k|k})$ with $c_k > 0$, where $c_0 := 1$ and $P_{k|k}$ is positive definite. Suppose it holds for $k - 1$. Since $G(x_k - F_k x - c_k; 0, Q_k) = G(x_k - c_k; F_k x, Q_k)$, the integral of [Products of Gaussian densities](#theorem-gaussian-product), with $H := F_k$, $R := Q_k$, $P := P_{k - 1|k - 1}$ and $z := x_k - c_k$, gives

$$\pi_k(x_k, Z_{k - 1}) = c_{k - 1} \, G\big(x_k - c_k; F_k \hat x_{k - 1|k - 1}, P_{k|k - 1}\big) = c_{k - 1} \, G\big(x_k; \hat x_{k|k - 1}, P_{k|k - 1}\big),$$

where $P_{k|k - 1}$ is positive definite by part 3 of [Congruence](#theorem-congruence). Then $g_k = G(z_k; H_k x_k, R_k) \, \pi_k$, and the identity of Products of Gaussian densities, with $H := H_k$, $R := R_k$, $m := \hat x_{k|k - 1}$ and $P := P_{k|k - 1}$, splits it into $c_{k - 1} \, G(z_k; H_k \hat x_{k|k - 1}, S_k) \, G(x_k; \hat x_{k|k}, P_{k|k})$, with $S_k := H_k P_{k|k - 1} H_k^\top + R_k$ and $P_{k|k} = P_{k|k - 1} - K_k H_k P_{k|k - 1}$ positive definite. So $c_k := c_{k - 1} G(z_k; H_k \hat x_{k|k - 1}, S_k) > 0$, by [Gaussian densities are probability densities](#lemma-gaussian-density).

The conditional densities are the ratios $\pi_k / c_{k - 1}$ and $g_k / c_k$, by [The Bayesian filtering recursion](#theorem-bayesian-filter). Their means and covariances are the parameters, by [Mean and covariance of a Gaussian random vector](#theorem-gaussian-mean-covariance), and the Gaussian density is largest at its mean, by the last claim of Products of Gaussian densities. Finally, $(x_k, Z_k)$ has the density $g_k$, and $E\|x_k\|^2 < \infty$ because $x_k$ is a fixed linear combination of $x_0, w_1, \ldots, w_k$ plus a constant, whose coordinates are square-integrable by Mean and covariance of a Gaussian random vector and [Linear combinations of square-integrable functions](#lemma-square-integrable-linear-combinations); so [The conditional mean minimizes the mean squared error](#theorem-conditional-mean-is-best) applies.
:::
::::

The recursion is the standard form of [The Kalman update](#theorem-kalman-forms) at every step, with $\tilde Q = P_{k|k - 1}$, so the least-squares derivation, the projection derivation and the Bayesian derivation produce the same filter. They differ in what they assume and what they conclude: least squares needs only means and covariances and gives the best linear unbiased estimate; the Bayesian derivation needs Gaussian densities and gives the best estimate of all, linear or not[^masnadi-errata].

[^masnadi-errata]: Three formulas of Masnadi-Shirazi, Masnadi-Shirazi and Dastgheib's Part II need correcting [@masnadi-shirazi-step-by-step, sec. 8]. The predicted mean is $\hat x_{k|k - 1} = \Phi_{k - 1} \hat x_{k - 1|k - 1}$, not $\Phi_{k - 1} \hat x_{k|k - 1}$. The measurement covariance is $R_k + H_k P_{k|k - 1} H_k^\top$, with a transpose on the second $H_k$. And the determinant identity behind the normalizing constants is the [Matrix determinant lemma](#theorem-matrix-determinant-lemma), $\det(R_k) \det(P_{k|k - 1}) = \det(R_k + H_k P_{k|k - 1} H_k^\top) \det\big((P_{k|k - 1}^{-1} + H_k^\top R_k^{-1} H_k)^{-1}\big)$, rather than $\det(R_k) \det(P_{k|k - 1}) = \det(R_k + H_k P_{k|k - 1} H_k)$ as printed; with it, the constants $1/\sqrt{\det(2\pi \cdot)}$ in each dimension match, as in [Products of Gaussian densities](#theorem-gaussian-product).
