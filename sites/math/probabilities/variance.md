---
title: Means and variances
subtitle: The mean, square-integrable random variables, independence, variance and covariance, and the variance of a combination of independent random variables
label: page-means-and-variances
# subject: Probability theory
description: "The mean of an integrable random variable and its linearity, square-integrable random variables, independence and the mean of a product of independent random variables, variance and covariance, and the theorem Var(aX + bY) = a² Var X + b² Var Y for independent square-integrable X and Y."
---

A random variable is a measurable function on the outcomes of a probability space. Its mean is its integral, the average of its values weighted by their probabilities, and its variance is the mean of its squared distance from its mean. This page defines both, with the covariance of two random variables, and proves that the variance of a combination $aX + bY$ of independent random variables is $a^2 \operatorname{Var} X + b^2 \operatorname{Var} Y$. The [Optimal gain](#page-optimal-gain) page of the Kalman filter chapter builds on that theorem.

Throughout, $\mu$ is a {term}`probability measure` on a {term}`measurable space` $(\Omega, \mathcal F)$, and the integrals are those of the [Measure and integration](#page-measure-and-integration) chapter. A law of the ordered field $\mathbb R$ is cited as [ℝ is an ordered field](#interface-real-ordered-field).

## Probabilities

(lemma-probability-at-most-one)=
::::{prf:lemma} Probabilities are at most one
:enumerated: false
% lean: MeasureTheory.prob_le_one

For a {term}`probability measure` $\mu$ on a {term}`measurable space` $(\Omega, \mathcal F)$ and every $A \in \mathcal F$: $\mu(A) \le 1$. So $\mu(A)$ is a real number with $0 \le \mu(A) \le 1$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $A_0 := A$, $A_1 := \Omega \setminus A$, and $A_n := \emptyset$ for $n \ge 2$, a family defined by [Definition by cases](#interface-definition-by-cases). Each $A_n$ is in $\mathcal F$ ({term}`σ-algebra <Sigma-algebra>`). The family is a {term}`pairwise disjoint family`, since no element of $A$ is in $\Omega \setminus A$ and $\emptyset$ has no element. Its union is $\Omega$: every $\omega \in \Omega$ is in $A$ or in $\Omega \setminus A$, by [Excluded middle](#interface-excluded-middle), and subsets of $\Omega$ with the same elements are equal, by [Sets](#interface-sets). So the additivity of the {term}`measure` gives

$$1 = \mu(\Omega) = \sum_{n \in \mathbb N} \mu(A_n).$$

This {term}`infinite sum <Infinite sum of extended nonnegative reals>` is an upper bound of the partial sums, among them $s_2 = (0 + \mu(A)) + \mu(\Omega \setminus A)$. In $[0, \infty]$, $0 + x = x$ and $x \le x + y$ for all $x$ and $y$: if $x$ and $y$ are real, because $0 \le y$, and otherwise because $x + y = \infty$ ({term}`extended nonnegative real addition`). So $\mu(A) \le s_2 \le 1$, by the transitivity in [Order and least upper bounds of [0, ∞]](#lemma-extended-nonnegative-real-least-upper-bounds). Since $\infty \le 1$ is false, $\mu(A)$ is not $\infty$, so it is a real number $r$ with $0 \le r \le 1$.
:::
::::

## The mean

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
::::{prf:lemma} Square-integrable functions are integrable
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
::::{prf:lemma} Functions of independent random variables
:enumerated: false

If $X$ and $Y$ are {term}`independent functions <Independent functions>` and $g, h : \mathbb R \to \mathbb R$ are Borel measurable, then $g \circ X$ and $h \circ Y$ are independent.

:::{prf:proof}
:enumerated: false
:class: dropdown

They are measurable by part 3 of [Tests for measurability](#lemma-measurability-tests). For Borel sets $A$ and $B$, $(g \circ X)^{-1}[A] = X^{-1}[g^{-1}[A]]$ and $(h \circ Y)^{-1}[B] = Y^{-1}[h^{-1}[B]]$, with $g^{-1}[A]$ and $h^{-1}[B]$ Borel, so the defining equation of {term}`independent functions` for $X$ and $Y$ gives the one for $g \circ X$ and $h \circ Y$.
:::
::::

(lemma-mean-of-independent-product)=
::::{prf:lemma} Mean of a product of independent functions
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
::::{prf:lemma} Covariance as a difference of means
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
::::{prf:lemma} Independent functions are uncorrelated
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

## The goal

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
