---
title: Means and variances
subtitle: The mean, the inequalities of Markov, Chebyshev and Jensen, independence, variance and covariance, and the variance of a sum
label: page-means-and-variances
# subject: Probability theory
description: "The mean of an integrable random variable and its linearity; Markov's, Chebyshev's and Jensen's inequalities; independence and the mean of a product of independent random variables; variance, standard deviation, covariance and correlation; and the variance of a sum, with Var(aX + bY) = a² Var X + b² Var Y for independent X and Y."
---

A random variable is a measurable function on the outcomes of a probability space. Its mean is its integral, the average of its values weighted by their probabilities, and its variance is the mean of its squared distance from its mean. This page defines both, with the covariance of two random variables. It proves the inequalities by which the mean and the variance bound probabilities, and that the variance of a combination $aX + bY$ of independent random variables is $a^2 \operatorname{Var} X + b^2 \operatorname{Var} Y$. The [Optimal gain](#page-optimal-gain) page of the Kalman filter chapter builds on that theorem.

Throughout, $\mu$ is a {term}`probability measure` on a {term}`measurable space` $(\Omega, \mathcal F)$, and the integrals are those of the [Measure and integration](#page-measure-and-integration) chapter. A law of the ordered field $\mathbb R$ is cited as [ℝ is an ordered field](#interface-real-ordered-field).

## The mean {topics}`Mean; laws`

(def-mean)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-mean
```

The mean is also called the expected value, and $E_\mu X$ is often written $E[X]$ when the measure is clear.
:::
::::

For example, for a fair die, $\Omega = \{1, \ldots, 6\}$ with $\mu(\{\omega\}) = 1/6$, the outcome $X(\omega) := \omega$ is a simple function with $E_\mu X = (1 + 2 + \cdots + 6)/6 = 3.5$, by part 1 of [Integrals of simple functions](#lemma-simple-integrals).

(lemma-linearity-of-mean)=
::::{prf:lemma} Linearity of the mean
:enumerated: false

Let $X$ and $Y$ be {term}`integrable functions <Integrable function>`, and let $c$ be a real number. Then $X + Y$, $c X$ and the constant function with value $c$ are integrable, and

$$E_\mu(X + Y) = E_\mu X + E_\mu Y, \qquad E_\mu(c X) = c \, E_\mu X, \qquad E_\mu c = c$$

({term}`mean`).

:::{prf:proof}
:enumerated: false
:class: dropdown

The mean is the {term}`integral <Integral of an integrable function>` for the probability measure $\mu$, so this is parts 1 and 3 of [Laws of the integral](#theorem-integral-laws).
:::
::::

The variance below is defined for the random variables whose square has a finite integral: the square-integrable ones.

(def-square-integrable-function)=
::::{div}
% lean: MeasureTheory.MemLp, MeasureTheory.memLp_two_iff_integrable_sq
:::{admonition}
:class: dictionary
```{embed} #term-square-integrable function
```
:::
::::

(lemma-square-integrable-functions-integrable)=
::::{prf:lemma} Square-integrable functions are integrable {topics}`Square-integrable function; laws, Integrable function; square-integrable functions`
:enumerated: false
% lean: MeasureTheory.MemLp.integrable, MeasureTheory.MemLp.integrable_mul

Let $\mu$ be a {term}`probability measure` on a {term}`measurable space` $(\Omega, \mathcal F)$, and let $X, Y \in L^2(\mu)$ ({term}`square-integrable functions <Square-integrable function>`). Then $X$ and $X \cdot Y$ are {term}`integrable functions <Integrable function>`.

:::{prf:proof}
:enumerated: false
:class: dropdown

$|X|$ and $X \cdot Y$ are measurable by [Sums, products and maxima of measurable functions](#lemma-measurable-function-arithmetic). Let $\omega \in \Omega$, $r := X(\omega)$ and $s := Y(\omega)$. Squares are nonnegative in an ordered field, and $|r|^2 = r^2$, so, by the laws of [ℝ is an ordered field](#interface-real-ordered-field),

$$0 \le (|r| - 1)^2 = r^2 - 2 |r| + 1, \qquad 0 \le (|r| - |s|)^2 = r^2 - 2 |r s| + s^2.$$

So $|r| \le \tfrac12 \cdot 1 + \tfrac12 r^2$ and $|r s| \le \tfrac12 r^2 + \tfrac12 s^2$. By [Monotonicity of the integral](#lemma-integral-monotone) and [Linearity of the integral](#lemma-linearity-of-integral), which gives $\int 1 \, d\mu = 1$,

$$\int |X| \, d\mu \le \tfrac12 + \tfrac12 \int X^2 \, d\mu < \infty, \qquad \int |X Y| \, d\mu \le \tfrac12 \int X^2 \, d\mu + \tfrac12 \int Y^2 \, d\mu < \infty.$$
:::
::::

(lemma-square-integrable-linear-combinations)=
::::{prf:lemma} Linear combinations of square-integrable functions
:enumerated: false
% lean: MeasureTheory.MemLp.add, MeasureTheory.MemLp.const_mul, MeasureTheory.memLp_const

Let $\mu$ be a {term}`probability measure` on a {term}`measurable space` $(\Omega, \mathcal F)$, let $X, Y \in L^2(\mu)$ ({term}`square-integrable functions <Square-integrable function>`), and let $a$, $b$ and $c$ be real numbers. Then the function $a X + b Y + c : \omega \mapsto a X(\omega) + b Y(\omega) + c$ is in $L^2(\mu)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $Z := a X + b Y + c$, which is measurable by [Sums, products and maxima of measurable functions](#lemma-measurable-function-arithmetic). For real numbers $u$, $v$ and $w$, by the laws of [ℝ is an ordered field](#interface-real-ordered-field),

$$3 (u^2 + v^2 + w^2) - (u + v + w)^2 = (u - v)^2 + (v - w)^2 + (w - u)^2 \ge 0.$$

With $u := a X(\omega)$, $v := b Y(\omega)$ and $w := c$, this gives $Z(\omega)^2 \le 3 a^2 X(\omega)^2 + 3 b^2 Y(\omega)^2 + 3 c^2$ for every $\omega$. So, by [Monotonicity of the integral](#lemma-integral-monotone) and [Linearity of the integral](#lemma-linearity-of-integral), used twice,

$$\int Z^2 \, d\mu \le 3 a^2 \int X^2 \, d\mu + 3 b^2 \int Y^2 \, d\mu + 3 c^2 < \infty.$$
:::
::::

The mean can also bound probabilities. A nonnegative random variable with a small mean is rarely large, and a random variable with a small variance is rarely far from its mean.

(theorem-markov-and-chebyshev)=
::::{prf:theorem} Markov's and Chebyshev's inequalities {topics}`Markov's inequality, Chebyshev's inequality, Variance; and probabilities`
:enumerated: false

1. *Markov.* For a {term}`measurable <Measurable function to the extended nonnegative reals>` $X : \Omega \to [0, \infty]$ and every real $a > 0$, $\mu(\{X \ge a\}) \le \frac1a \int X \, d\mu$ ({term}`Lebesgue integral`).
2. *Chebyshev.* For $X \in L^2(\mu)$ and every real $\varepsilon > 0$, $\mu(\{|X - E_\mu X| \ge \varepsilon\}) \le \operatorname{Var}_\mu(X)/\varepsilon^2$ ({term}`square-integrable function`, {term}`variance`, {term}`mean`).

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* $a \, 1_{\{X \ge a\}} \le X$ at every outcome ({term}`indicator function`), so $a \, \mu(\{X \ge a\}) \le \int X \, d\mu$, by [Monotonicity of the integral](#lemma-integral-monotone) and [Linearity of the integral](#lemma-linearity-of-integral).

*Part 2.* $|X - E_\mu X| \ge \varepsilon$ exactly when $(X - E_\mu X)^2 \ge \varepsilon^2$. Part 1 for the function $(X - E_\mu X)^2$ gives the claim.
:::
::::

For example, a random variable is at least two standard deviations away from its mean with probability at most $\frac14$, whatever its distribution (the {term}`standard deviation` is the square root of the variance, defined below).

The mean of a square is at least the square of the mean, since their difference is the variance. The same holds for every convex function in place of the square.

(theorem-jensen)=
::::{prf:theorem} Jensen's inequality {topics}`Jensen's inequality, Convex function; Jensen's inequality, Mean; of a convex function`
:enumerated: false

Let $I$ be an {term}`interval` that is an {term}`open set`, let $\varphi : I \to \mathbb R$ be a {term}`convex function`, and let $X$ be an {term}`integrable <Integrable function>` random variable with values in $I$ such that $\varphi \circ X$ is integrable. Then $E_\mu X \in I$ and $\varphi(E_\mu X) \le E_\mu(\varphi \circ X)$ ({term}`mean`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $m := E_\mu X$. Suppose that $m \notin I$. Since $I$ is an interval, either all its elements are greater than $m$ or all are less. In the first case $X - m > 0$ at every outcome, but its mean is $0$, which contradicts part 1 of [Null sets and integrals](#theorem-null-sets-and-integrals), since $\Omega$ is not a null set. The second case is the same for $m - X$. So $m \in I$. By part 2 of [Convex functions](#theorem-convex-functions), some $c$ has $\varphi(y) \ge \varphi(m) + c(y - m)$ for every $y \in I$. So $\varphi \circ X \ge \varphi(m) + c(X - m)$, and taking means with [Linearity of the mean](#lemma-linearity-of-mean) gives $E_\mu(\varphi \circ X) \ge \varphi(m) + c(m - m)$.
:::
::::

For example, $e^{E X} \le E[e^X]$ and $|E X| \le E|X|$.

## Independence

Independence of two random variables says that every event about one of them is independent of every event about the other: the probability that both events happen is the product of their probabilities.

(def-independent-functions)=
::::{div}
% lean: ProbabilityTheory.IndepFun, ProbabilityTheory.indepFun_iff_measure_inter_preimage_eq_mul
:::{admonition}
:class: dictionary
```{embed} #term-independent functions
```

The set $X^{-1}[A] \cap Y^{-1}[B]$ is in $\mathcal F$ by [Intersections in a σ-algebra](#lemma-sigma-algebra-intersection), and the three probabilities are real numbers by [Probabilities are at most one](#lemma-probability-at-most-one), so the product is taken in $\mathbb R$.
:::
::::

Random variables built from independent ones by separate functions are again independent.

(lemma-functions-of-independent)=
::::{prf:lemma} Functions of independent random variables {topics}`Independent functions; laws`
:enumerated: false

If $X$ and $Y$ are {term}`independent functions <Independent functions>` and $g, h : \mathbb R \to \mathbb R$ are Borel measurable, then $g \circ X$ and $h \circ Y$ are independent.

:::{prf:proof}
:enumerated: false
:class: dropdown

They are measurable by part 3 of [Tests for measurability](#lemma-measurability-tests). For Borel sets $A$ and $B$, $(g \circ X)^{-1}[A] = X^{-1}[g^{-1}[A]]$ and $(h \circ Y)^{-1}[B] = Y^{-1}[h^{-1}[B]]$, with $g^{-1}[A]$ and $h^{-1}[B]$ Borel, so the defining equation of {term}`independent functions` for $X$ and $Y$ gives the one for $g \circ X$ and $h \circ Y$.
:::
::::

(lemma-mean-of-independent-product)=
::::{prf:lemma} Mean of a product of independent functions {topics}`Mean; of a product, Independent functions; mean of the product`
:enumerated: false

If $X$ and $Y$ are {term}`integrable <Integrable function>` and {term}`independent <Independent functions>`, then $X \cdot Y$ is integrable and $E_\mu(X Y) = E_\mu X \cdot E_\mu Y$ ({term}`mean`).

:::{prf:proof}
:enumerated: false
:class: dropdown

*Simple functions.* Suppose first that $X$ and $Y$ are nonnegative {term}`simple functions <Simple function>`, with values $a_1, \ldots, a_p$ on $A_i := X^{-1}[\{a_i\}]$ and $b_1, \ldots, b_q$ on $B_j := Y^{-1}[\{b_j\}]$. Then $XY = a_i b_j$ on $A_i \cap B_j$, and $\mu(A_i \cap B_j) = \mu(A_i) \mu(B_j)$ by independence, for the Borel sets $\{a_i\}$ and $\{b_j\}$. By part 1 of [Integrals of simple functions](#lemma-simple-integrals), with real measures since $\mu(\Omega) = 1$, and the [laws of finite sums](#interface-finite-sum-laws),

$$\int XY \, d\mu = \sum_{i, j} a_i b_j \, \mu(A_i) \mu(B_j) = \Big( \sum_i a_i \mu(A_i) \Big) \Big( \sum_j b_j \mu(B_j) \Big) = \int X \, d\mu \int Y \, d\mu.$$

*Nonnegative functions.* Suppose next that $X, Y \ge 0$ are integrable and independent. Let $\varphi_n(t) := \min(n, \lfloor 2^n t \rfloor / 2^n)$ for $t \ge 0$ and $\varphi_n(t) := 0$ for $t < 0$ ({term}`floor`, {term}`minimum`), which is Borel measurable because it is increasing, by part 4 of [Tests for measurability](#lemma-measurability-tests). By [Approximation by simple functions](#lemma-simple-approximation), $s_n := \varphi_n \circ X$ and $t_n := \varphi_n \circ Y$ are simple and increase to $X$ and $Y$, and they are independent by [Functions of independent random variables](#lemma-functions-of-independent). So $s_n t_n$ increases to $XY$, and the [Monotone convergence theorem](#theorem-monotone-convergence) gives $\int XY = \sup_n \int s_n \int t_n$. The integrals $\int s_n$ and $\int t_n$ increase to the real numbers $\int X$ and $\int Y$, so they converge to them by [Monotone convergence for sequences](#theorem-monotone-convergence-for-sequences), and their products converge to $\int X \int Y$ by part 4 of [the limit laws](#theorem-limit-laws); by part 3 of [Arithmetic of [0, ∞]](#lemma-extended-arithmetic), the supremum of these increasing products is that limit.

*Integrable functions.* $X^+$, $X^-$, $Y^+$ and $Y^-$ are Borel functions of $X$ and $Y$ ({term}`positive part`, {term}`negative part`), so each of $X^\pm$ is independent of each of $Y^\pm$, and $|X|$ of $|Y|$, by Functions of independent random variables. The previous step gives $\int |XY| = \int |X| \int |Y| < \infty$, so $XY$ is integrable, and

$$E_\mu(XY) = E_\mu(X^+ Y^+) - E_\mu(X^+ Y^-) - E_\mu(X^- Y^+) + E_\mu(X^- Y^-) = (E_\mu X^+ - E_\mu X^-)(E_\mu Y^+ - E_\mu Y^-),$$

by [Positive and negative parts](#lemma-positive-and-negative-parts) and [Linearity of the mean](#lemma-linearity-of-mean), which is $E_\mu X \cdot E_\mu Y$.
:::
::::

## Variance and covariance

The variance measures how far a random variable spreads around its mean, by the integral of its squared distance to the mean. The covariance measures how two random variables vary together, by the mean of the product of their distances to their means.

(def-variance)=
::::{div}
% lean: ProbabilityTheory.variance, ProbabilityTheory.evariance, ProbabilityTheory.ofReal_variance
:::{admonition}
:class: dictionary
```{embed} #term-variance
```

$X$ is integrable by [Square-integrable functions are integrable](#lemma-square-integrable-functions-integrable), so its mean $E_\mu X$ exists. [Variance as a mean](#lemma-variance-as-mean) below shows that $\operatorname{Var}_\mu(X)$ is a real number.
:::
::::

(def-covariance)=
::::{div}
% lean: ProbabilityTheory.covariance
:::{admonition}
:class: dictionary
```{embed} #term-covariance
```

The means exist because $X$, $Y$ and the product are integrable: $X - E_\mu X$ and $Y - E_\mu Y$ are in $L^2(\mu)$ by [Linear combinations of square-integrable functions](#lemma-square-integrable-linear-combinations), so their product is integrable by [Square-integrable functions are integrable](#lemma-square-integrable-functions-integrable).
:::
::::

(def-standard-deviation)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-standard deviation
```
:::
::::

(def-correlation-coefficient)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-correlation coefficient
```
:::
::::

For example, for the fair die, $\operatorname{Var}(X) = 35/12$, and the standard deviation is about $1.7$. The standard deviation has the unit of $X$, while the variance has its square: a position measured in meters has a variance in square meters. The correlation coefficient has no unit. It lies between $-1$ and $1$, by the [Cauchy–Schwarz inequality for random variables](#theorem-l2-semi-inner-product), applied to $X - EX$ and $Y - EY$.

(lemma-variance-as-mean)=
::::{prf:lemma} Variance as a mean
:enumerated: false
% lean: ProbabilityTheory.variance_eq_integral

Let $\mu$ be a {term}`probability measure` and $X \in L^2(\mu)$ ({term}`square-integrable function`). Then the function $(X - E_\mu X)^2$ is {term}`integrable <Integrable function>`, $\operatorname{Var}_\mu(X)$ ({term}`variance`) is a real number, and

$$\operatorname{Var}_\mu(X) = E_\mu\big[(X - E_\mu X)^2\big].$$

:::{prf:proof}
:enumerated: false
:class: dropdown

$X$ is integrable by [Square-integrable functions are integrable](#lemma-square-integrable-functions-integrable); let $m := E_\mu X$ ({term}`mean`). The function $X - m$ is in $L^2(\mu)$ by [Linear combinations of square-integrable functions](#lemma-square-integrable-linear-combinations), so $f := (X - m)^2$, which is measurable by [Sums, products and maxima of measurable functions](#lemma-measurable-function-arithmetic), has $\int |f| \, d\mu = \int f \, d\mu < \infty$. So $f$ is integrable, and $\operatorname{Var}_\mu(X) = \int f \, d\mu$ is a real number. Since $0 \le f(\omega)$ for every $\omega$, $f^+ = f$ and $f^- = 0$, and the integral of the constant function $0$ is $0$ by [Linearity of the integral](#lemma-linearity-of-integral). So $E_\mu f = \int f \, d\mu - 0 = \operatorname{Var}_\mu(X)$.
:::
::::

(lemma-covariance-as-difference-of-means)=
::::{prf:lemma} Covariance as a difference of means {topics}`Covariance; as a difference of means`
:enumerated: false
% lean: ProbabilityTheory.covariance_eq_sub

Let $\mu$ be a {term}`probability measure` and $X, Y \in L^2(\mu)$ ({term}`square-integrable functions <Square-integrable function>`). Then

$$\operatorname{Cov}_\mu(X, Y) = E_\mu(X Y) - E_\mu X \cdot E_\mu Y$$

({term}`covariance`, {term}`mean`).

:::{prf:proof}
:enumerated: false
:class: dropdown

$X$, $Y$ and $X Y$ are integrable by [Square-integrable functions are integrable](#lemma-square-integrable-functions-integrable). Let $m := E_\mu X$ and $n := E_\mu Y$. At each $\omega$, by the laws of [ℝ is an ordered field](#interface-real-ordered-field),

$$(X(\omega) - m)(Y(\omega) - n) = X(\omega) Y(\omega) + (-n) X(\omega) + (-m) Y(\omega) + m n,$$

so the two functions are equal by [Function extensionality](#interface-function-extensionality). [Linearity of the mean](#lemma-linearity-of-mean) gives

$$\operatorname{Cov}_\mu(X, Y) = E_\mu(X Y) - n m - m n + m n = E_\mu(X Y) - m n.$$
:::
::::

(lemma-independent-functions-uncorrelated)=
::::{prf:lemma} Independent functions are uncorrelated {topics}`Covariance; of independent functions`
:enumerated: false
% lean: ProbabilityTheory.IndepFun.covariance_eq_zero

Let $\mu$ be a {term}`probability measure`. If $X, Y \in L^2(\mu)$ ({term}`square-integrable functions <Square-integrable function>`) are {term}`independent <Independent functions>`, then $\operatorname{Cov}_\mu(X, Y) = 0$ ({term}`covariance`).

:::{prf:proof}
:enumerated: false
:class: dropdown

$X$ and $Y$ are integrable by [Square-integrable functions are integrable](#lemma-square-integrable-functions-integrable), so [Mean of a product of independent functions](#lemma-mean-of-independent-product) gives $E_\mu(X Y) = E_\mu X \cdot E_\mu Y$. By [Covariance as a difference of means](#lemma-covariance-as-difference-of-means), $\operatorname{Cov}_\mu(X, Y) = E_\mu(X Y) - E_\mu X \cdot E_\mu Y = 0$, by the laws of [ℝ is an ordered field](#interface-real-ordered-field).
:::
::::

(lemma-variance-of-linear-combination)=
::::{prf:lemma} Variance of a linear combination
:enumerated: false
% lean: ProbabilityTheory.variance_add, ProbabilityTheory.variance_const_mul, ProbabilityTheory.covariance_const_mul_left, ProbabilityTheory.covariance_const_mul_right

Let $\mu$ be a {term}`probability measure`, let $X, Y \in L^2(\mu)$ ({term}`square-integrable functions <Square-integrable function>`), and let $a$ and $b$ be real numbers. Then

$$\operatorname{Var}_\mu(a X + b Y) = a^2 \operatorname{Var}_\mu(X) + 2 a b \operatorname{Cov}_\mu(X, Y) + b^2 \operatorname{Var}_\mu(Y)$$

({term}`variance`, {term}`covariance`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $Z := a X + b Y$, which is in $L^2(\mu)$ by [Linear combinations of square-integrable functions](#lemma-square-integrable-linear-combinations). Let $m := E_\mu X$ and $n := E_\mu Y$ ({term}`mean`), which exist by [Square-integrable functions are integrable](#lemma-square-integrable-functions-integrable). [Linearity of the mean](#lemma-linearity-of-mean) gives $E_\mu Z = a m + b n$. With $X' := X - m$ and $Y' := Y - n$, the laws of [ℝ is an ordered field](#interface-real-ordered-field) give, at each $\omega$,

$$\big(Z(\omega) - E_\mu Z\big)^2 = \big(a X'(\omega) + b Y'(\omega)\big)^2 = a^2 X'(\omega)^2 + 2 a b \, X'(\omega) Y'(\omega) + b^2 Y'(\omega)^2,$$

so the functions on both sides are equal by [Function extensionality](#interface-function-extensionality). By [Variance as a mean](#lemma-variance-as-mean), applied to $Z$, to $X$ and to $Y$, the functions $X'^2$ and $Y'^2$ are integrable and

$$\operatorname{Var}_\mu(Z) = E_\mu\big[a^2 X'^2 + 2 a b \, X' Y' + b^2 Y'^2\big].$$

$X' Y'$ is integrable by Square-integrable functions are integrable, since $X'$ and $Y'$ are in $L^2(\mu)$ by Linear combinations of square-integrable functions. So Linearity of the mean splits the mean into $a^2 E_\mu[X'^2] + 2 a b \, E_\mu[X' Y'] + b^2 E_\mu[Y'^2]$. Variance as a mean turns the first and last means into $\operatorname{Var}_\mu(X)$ and $\operatorname{Var}_\mu(Y)$, and the middle one is $\operatorname{Cov}_\mu(X, Y)$ by definition.
:::
::::

## Variances of sums {topics}`Variance; of a sum`

(theorem-variance-of-combination)=
::::{prf:theorem} Variance of a combination of independent random variables
:enumerated: false
% lean: ProbabilityTheory.IndepFun.variance_add, ProbabilityTheory.variance_const_mul, ProbabilityTheory.IndepFun.comp

Let $\mu$ be a {term}`probability measure` on a {term}`measurable space` $(\Omega, \mathcal F)$, and let $X, Y \in L^2(\mu)$ ({term}`square-integrable functions <Square-integrable function>`) be {term}`independent <Independent functions>`. For all real numbers $a$ and $b$:

$$\operatorname{Var}_\mu(a X + b Y) = a^2 \operatorname{Var}_\mu(X) + b^2 \operatorname{Var}_\mu(Y)$$

({term}`variance`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By [Variance of a linear combination](#lemma-variance-of-linear-combination),

$$\operatorname{Var}_\mu(a X + b Y) = a^2 \operatorname{Var}_\mu(X) + 2 a b \operatorname{Cov}_\mu(X, Y) + b^2 \operatorname{Var}_\mu(Y),$$

and $\operatorname{Cov}_\mu(X, Y) = 0$ by [Independent functions are uncorrelated](#lemma-independent-functions-uncorrelated). So the middle term is $2 a b \cdot 0 = 0$, by the laws of [ℝ is an ordered field](#interface-real-ordered-field).
:::
::::

For example, the average $\frac12 X + \frac12 Y$ of two independent measurements with the same variance $R$ has the variance $\frac14 R + \frac14 R = \frac12 R$. For more than two random variables, it is enough that each two of them have covariance $0$.

(theorem-variance-of-a-sum)=
::::{prf:theorem} Variance of a sum {topics}`Variance; of many random variables, Covariance; in the variance of a sum`
:enumerated: false

For $X_1, \ldots, X_n \in L^2(\mu)$ ({term}`square-integrable functions <Square-integrable function>`),

$$\operatorname{Var}_\mu\Big( \sum_{i = 1}^n X_i \Big) = \sum_{i = 1}^n \sum_{j = 1}^n \operatorname{Cov}_\mu(X_i, X_j)$$

({term}`variance`, {term}`covariance`, {term}`finite sum`). If $\operatorname{Cov}_\mu(X_i, X_j) = 0$ for all $i \neq j$, and in particular if each two of them are {term}`independent <Independent functions>`, this is $\sum_{i = 1}^n \operatorname{Var}_\mu(X_i)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $X_i' := X_i - E_\mu X_i$. The sum is in $L^2(\mu)$, by [Linear combinations of square-integrable functions](#lemma-square-integrable-linear-combinations) and induction, and its difference from its mean is $\sum_i X_i'$, by [Linearity of the mean](#lemma-linearity-of-mean). By [Variance as a mean](#lemma-variance-as-mean), its variance is the mean of $\big(\sum_i X_i'\big)^2 = \sum_i \sum_j X_i' X_j'$, which is the double sum of the covariances, by Linearity of the mean again. The terms with $i = j$ are the variances. For independent random variables, the other terms are $0$ by [Independent functions are uncorrelated](#lemma-independent-functions-uncorrelated).
:::
::::
