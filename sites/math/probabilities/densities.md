---
title: Densities
subtitle: Probability densities, joint, marginal and conditional densities, Bayes' rule, and the conditional mean as the best estimate
label: page-densities
# subject: Probability theory
description: "Probability densities on ℝⁿ and random vectors that have them, means as integrals against a density, joint and marginal densities, independence with densities, conditional densities and Bayes' rule, the conditional mean, and the theorem that it has the least mean squared error among all estimates, with the maximum a posteriori estimate."
---

A random vector with a density spreads its probability over $\mathbb R^n$ like mass with a varying density: the probability of a set is the integral of the density over it. The Bayesian derivation of the Kalman filter works entirely with densities [@masnadi-shirazi-step-by-step, Part II]. It predicts the density of the next state by integrating out the current one, and updates it with a measurement by Bayes' rule, which multiplies by the likelihood of the measurement and divides by its total. This page gives these operations their definitions and proves the facts they rely on, ending with the reason the filter reports the mean of the updated density: no other estimate has a smaller mean squared error.

Throughout, $\mu$ is a {term}`probability measure` on a {term}`measurable space` $(\Omega, \mathcal F)$, $E$ means $E_\mu$, and integrals over $\mathbb R^n$ are for {term}`Lebesgue measure`.

## Densities

(def-probability-density)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-probability density
```
:::
::::

(def-density-of-a-random-vector)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-density of a random vector
```
:::
::::

For example, $f(t) := e^{-t} 1_{\{t \ge 0\}}$ is a probability density on $\mathbb R$, by [Integrals of the exponential](#lemma-exponential-integrals), and $1_{[0, 1]}$ is the density of a random variable spread evenly over $[0, 1]$. The [Gaussian density](#def-gaussian-density) is the one that matters for the Kalman filter.

(theorem-density-integrals)=
::::{prf:theorem} Means as integrals against a density {topics}`Density of a random vector; integrals, Mean; by a density`
:enumerated: false

Let $X$ be a {term}`random vector` in $\mathbb R^n$ with {term}`density <Density of a random vector>` $f$. For every Borel measurable $g : \mathbb R^n \to [0, \infty]$, $\int g \circ X \, d\mu = \int g(x) f(x) \, dx$. For every Borel measurable $g : \mathbb R^n \to \mathbb R$, $g \circ X$ is {term}`integrable <Integrable function>` exactly when $g f$ is, and then $E[g(X)] = \int g(x) f(x) \, dx$ ({term}`mean`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By [Transfer to the distribution](#theorem-transfer), $\int g \circ X \, d\mu = \int g \, d\mu_X$ ({term}`distribution of a random vector`). For $g = 1_A$, $\int 1_A \, d\mu_X = \mu_X(A) = \int 1_A f \, dx$, by the definition of a density. Simple functions follow by part 2 of [Integrals of simple functions](#lemma-simple-integrals) and [Linearity of the integral](#lemma-linearity-of-integral), and measurable $g \ge 0$ by [Approximation by simple functions](#lemma-simple-approximation) and the [Monotone convergence theorem](#theorem-monotone-convergence), since $s_k f$ increases to $g f$. For a real-valued $g$, apply this to $|g|$, $g^+$ and $g^-$.
:::
::::

## Joint, marginal and conditional densities

Two random vectors $X \in \mathbb R^n$ and $Z \in \mathbb R^m$ on the same probability space have a joint density when their {term}`stacked vector` $\begin{bmatrix} X \\ Z \end{bmatrix}$ has a density $f$; we write $f(x, z)$ for its value at $\begin{bmatrix} x \\ z \end{bmatrix}$. Integrating out one of them gives the density of the other.

(theorem-marginal-density)=
::::{prf:theorem} Marginal densities {topics}`Marginal density, Density of a random vector; marginal`
:enumerated: false

If $\begin{bmatrix} X \\ Z \end{bmatrix}$ has {term}`density <Density of a random vector>` $f$, then $Z$ has density $f_Z(z) := \int f(x, z) \, dx$, and $X$ has density $f_X(x) := \int f(x, z) \, dz$.

:::{prf:proof}
:enumerated: false
:class: dropdown

For a Borel set $B$ of $\mathbb R^m$, the set of the $\begin{bmatrix} x \\ z \end{bmatrix}$ with $z \in B$ is the preimage of $B$ under the continuous map $\begin{bmatrix} x \\ z \end{bmatrix} \mapsto z$, hence Borel by part 4 of [Tests for measurability](#lemma-measurability-tests) applied to each coordinate. So $\mu(Z^{-1}[B])$ is $\int 1_B(z) f(x, z) \, d(x, z)$, which [Tonelli's theorem](#theorem-tonelli) computes as $\int 1_B(z) \big( \int f(x, z) \, dx \big) dz$, and $f_Z$ is measurable by the same theorem. With $B = \mathbb R^m$, $\int f_Z = 1$, so $f_Z$ is a {term}`probability density`. The claim for $X$ is the same.
:::
::::

(theorem-independence-and-densities)=
::::{prf:theorem} Independence and densities {topics}`Independent random vectors; with densities, Density of a random vector; of independent random vectors`
:enumerated: false

Let $X$ in $\mathbb R^n$ and $Z$ in $\mathbb R^m$ be {term}`random vectors <Random vector>` on one probability space, with {term}`densities <Density of a random vector>` $f_X$ and $f_Z$. They are {term}`independent <Independent random vectors>` exactly when $\begin{bmatrix} X \\ Z \end{bmatrix}$ has the density $(x, z) \mapsto f_X(x) f_Z(z)$ ({term}`stacked vector`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $E$ be a {term}`Borel set <Borel set of Euclidean space>` of $\mathbb R^{n + m}$, and let $E_x := \{z : \begin{bmatrix} x \\ z \end{bmatrix} \in E\}$. By [Tonelli's theorem](#theorem-tonelli), and by [Means as integrals against a density](#theorem-density-integrals) for $Z$ and for $X$,

$$\int 1_E(x, z) \, f_X(x) f_Z(z) \, d(x, z) = \int f_X(x) \Big( \int 1_{E_x}(z) f_Z(z) \, dz \Big) dx = \int \mu_Z(E_x) f_X(x) \, dx = \int \mu_Z(E_x) \, d\mu_X(x),$$

where $\mu_X$ and $\mu_Z$ are the {term}`distributions <Distribution of a random vector>` of $X$ and $Z$. This is $(\mu_X \times \mu_Z)(\{(x, z) : \begin{bmatrix} x \\ z \end{bmatrix} \in E\})$ ({term}`product measure`). So the stacked vector has the density $f_X(x) f_Z(z)$ exactly when its distribution is given by $\mu_X \times \mu_Z$, which is independence, by [Independence and product measures](#theorem-independence-and-product-measures) and [Borel sets of stacked vectors](#lemma-borel-sets-of-stacked-vectors).
:::
::::

(def-conditional-density)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-conditional density
```
:::
::::

For example, if $X$ and $Z$ are independent with densities $f_X$ and $f_Z$, then $f_{X|Z}(x \mid z) = f_X(x)$: learning $Z$ changes nothing about $X$.

When the joint density is given as the density of $X$ times the density of $Z$ given $X$, the marginal and the conditional density of $X$ follow by one integral. In the Kalman filter, $X$ is the state and $Z$ the measurement: $f_X$ is the prediction, the *prior*, and $g(z \mid x)$, the density of the measurement when the state is $x$, is the *likelihood*.

(theorem-bayes-rule)=
::::{prf:theorem} Bayes' rule for densities {topics}`Bayes' rule; for densities, Conditional density; by Bayes' rule`
:enumerated: false

Suppose $\begin{bmatrix} X \\ Z \end{bmatrix}$ has the {term}`density <Density of a random vector>` $f(x, z) = g(z \mid x) \, f_X(x)$, for a {term}`probability density` $f_X$ on $\mathbb R^n$ and a Borel measurable $g \ge 0$ such that $z \mapsto g(z \mid x)$ is a probability density on $\mathbb R^m$ for every $x$. Then $X$ has density $f_X$, $Z$ has density

$$f_Z(z) = \int g(z \mid x) \, f_X(x) \, dx,$$

for every $x$ with $0 < f_X(x) < \infty$ the {term}`conditional density` of $Z$ given $X = x$ is $g(\cdot \mid x)$, and for every $z$ with $0 < f_Z(z) < \infty$ the conditional density of $X$ given $Z = z$ is

$$f_{X|Z}(x \mid z) = \frac{g(z \mid x) \, f_X(x)}{\int g(z \mid x') \, f_X(x') \, dx'}.$$

:::{prf:proof}
:enumerated: false
:class: dropdown

By [Marginal densities](#theorem-marginal-density), $Z$ has the density $\int f(x, z) \, dx$, which is the formula for $f_Z$, and $X$ has the density $\int f(x, z) \, dz = f_X(x) \int g(z \mid x) \, dz = f_X(x)$, by [Linearity of the integral](#lemma-linearity-of-integral) and the hypothesis on $g$. The two conditional densities are then their definitions: $f(x, z)/f_X(x) = g(z \mid x)$, and $f(x, z)/f_Z(z)$ is the displayed fraction.
:::
::::

In the Kalman filter, the likelihood $g(\cdot \mid x)$ is the Gaussian density of the measurement noise, shifted to $Hx$, which is a probability density for each state $x$, as the theorem requires.

## The conditional mean

(def-conditional-mean)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-conditional mean
```
:::
::::

(def-map-estimate)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-map estimate
```
:::
::::

The two estimates differ in general: for a posterior density with two humps of different heights, the MAP estimate sits at the top of the higher hump, and the conditional mean between the humps [@masnadi-shirazi-step-by-step, sec. 7]. For the Gaussian densities of the Kalman filter they coincide, by [Products of Gaussian densities](#theorem-gaussian-product).

An estimate of $X$ from $Z$ is a function of $Z$: a Borel measurable $\hat g : \mathbb R^m \to \mathbb R^n$, used as $\hat g(Z)$. Its mean squared error is $E\|X - \hat g(Z)\|^2$. The conditional mean minimizes it.

(theorem-conditional-mean-is-best)=
::::{prf:theorem} The conditional mean minimizes the mean squared error {topics}`Conditional mean; as the best estimate, Mean squared error`
:enumerated: false

Suppose $\begin{bmatrix} X \\ Z \end{bmatrix}$ has {term}`density <Density of a random vector>` $f$ and $E\|X\|^2 < \infty$ ({term}`Euclidean norm`). Let $\hat m(z) := E[X \mid Z = z]$ at the $z$ with $0 < f_Z(z) < \infty$ where it is defined, and $\hat m(z) := 0$ elsewhere ({term}`conditional mean`). Then $\hat m$ is Borel measurable, and for every Borel measurable $\hat g : \mathbb R^m \to \mathbb R^n$,

$$E\|X - \hat g(Z)\|^2 \ge E\|X - \hat m(Z)\|^2.$$

:::{prf:proof}
:enumerated: false
:class: dropdown

By [Means as integrals against a density](#theorem-density-integrals) and [Tonelli's theorem](#theorem-tonelli), for every Borel $\hat g$,

$$E\|X - \hat g(Z)\|^2 = \int \Phi_{\hat g}(z) \, dz, \qquad \Phi_{\hat g}(z) := \int \|x - \hat g(z)\|^2 f(x, z) \, dx.$$

It suffices that $\Phi_{\hat g}(z) \ge \Phi_{\hat m}(z)$ for every $z$, by [Monotonicity of the integral](#lemma-integral-monotone). Three cases arise, by [Marginal densities](#theorem-marginal-density).

*$f_Z(z) = 0$.* Then $\int h(x) f(x, z) \, dx = 0$ for every measurable $h \ge 0$ with real values, since $\min(h, k) f(\cdot, z)$ has integral at most $k \cdot 0$ and increases to $h f(\cdot, z)$, by the [Monotone convergence theorem](#theorem-monotone-convergence). So both sides are $0$.

*$f_Z(z) = \infty$.* The set $B$ of these $z$ has $\lambda_m(B) = 0$, since otherwise $\int f_Z \ge \int \infty \cdot 1_B = \infty$. The same truncation argument shows that changing $\Phi_{\hat g}$ on $B$ does not change its integral, so we may replace both functions by $0$ there.

*$0 < f_Z(z) < \infty$.* Write $p(x) := f_{X|Z}(x \mid z)$, a {term}`probability density` with $\Phi_{\hat g}(z) = f_Z(z) \int \|x - c\|^2 p(x) \, dx$ for $c := \hat g(z)$. If this integral is $\infty$, there is nothing to show. Otherwise $\int \|x\|^2 p(x) \, dx \le \int (2 \|x - c\|^2 + 2 \|c\|^2) p(x) \, dx < \infty$, since $\|a + b\|^2 \le 2\|a\|^2 + 2\|b\|^2$ by the [Cauchy–Schwarz and triangle inequalities](#theorem-cauchy-schwarz), so each $x_i p(x)$ is integrable and $\hat m(z) = \int x \, p(x) \, dx$ is defined. Expanding $\|x - c\|^2 = \|x - \hat m(z)\|^2 + 2 (x - \hat m(z))^\top (\hat m(z) - c) + \|\hat m(z) - c\|^2$ with [Laws of the dot product](#theorem-dot-product-laws), and integrating with [Laws of the integral](#theorem-integral-laws), the middle term gives $0$, so

$$\int \|x - c\|^2 p(x) \, dx = \int \|x - \hat m(z)\|^2 p(x) \, dx + \|\hat m(z) - c\|^2 \ge \int \|x - \hat m(z)\|^2 p(x) \, dx.$$

*Measurability of $\hat m$.* Its $i$-th coordinate is $\big(\int x_i^+ f(x, z) \, dx - \int x_i^- f(x, z) \, dx\big)/f_Z(z)$ on the set where $0 < f_Z < \infty$, and $0$ elsewhere, and each piece is measurable by Tonelli's theorem and [Sums, products and maxima of measurable functions](#lemma-measurable-function-arithmetic).
:::
::::
