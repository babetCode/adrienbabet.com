---
title: The exponential function
subtitle: exp as a power series, its own derivative, and the laws of exponents
label: page-exponential-function
# subject: Real analysis
description: "Defines the exponential function by its power series, proves that the series converges and that exp is its own derivative, derives exp(x + y) = exp(x) exp(y), positivity and monotonicity from the mean value theorem, and proves the limits that later chapters use."
---

The exponential function is the function that is its own derivative and takes the value $1$ at $0$. It enters this book through the Gaussian density, $\exp(-\tfrac12 x^2)$ up to a constant, which describes the noise in the [Bayesian derivation](#page-bayesian-filter) of the Kalman filter. This page defines $\exp$ by its power series, the definition of most analysis textbooks [@rudin-principles, ch. 8], and derives its laws from the [Mean value theorem](#theorem-mean-value) rather than from products of series, which keeps the proofs short.

## Factorials and the exponential series

(def-factorial)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-factorial
```
:::
::::

For example, $3! = ((1 \cdot 1) \cdot 2) \cdot 3 = 6$, and $n! \ge 1$ for every $n$, by induction.

(lemma-exponential-series-converges)=
::::{prf:lemma} The exponential series converges {topics}`Absolutely convergent series; for the exponential function`
:enumerated: false

For every {term}`real number` $x$, the {term}`sequence` $(x^n / n!)_{n \in \mathbb N}$ has an {term}`absolutely convergent series` ({term}`factorial`, {term}`power`). If $0 \le x \le y$, then $\sum_{n = 0}^\infty x^n/n! \le \sum_{n = 0}^\infty y^n / n!$ ({term}`sum of a series`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By [the Archimedean property](#theorem-archimedean-property), some natural number $N$ has $2|x| \le N$. For $n \ge N$, $|x|^{n + 1}/(n + 1)! = \frac{|x|}{n + 1} \cdot |x|^n/n! \le \frac12 |x|^n / n!$, so by induction $|x|^{N + m}/(N + m)! \le C (1/2)^m$ for every $m$, with $C := |x|^N/N!$. By part 4 and part 1 of [Laws of series](#theorem-series-laws), the series of $(C (1/2)^m)_m$ converges, so the series of $(|x|^{N + m}/(N + m)!)_m$ converges by part 3, and the series of $(|x|^n/n!)_n$ converges by part 5 applied $N$ times. For $0 \le x \le y$, $x^n / n! \le y^n/n!$ for every $n$, and part 3 compares the sums. The inequalities use the laws of [ℝ as an ordered field](#interface-real-ordered-field).
:::
::::

(def-exponential-function)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-exponential function
```
:::
::::

[The exponential series converges](#lemma-exponential-series-converges) is what makes $\exp(x)$ a real number for every $x$. For example, $\exp(0) = 1 + 0 + 0 + \cdots = 1$, and $\exp(1) = 1 + 1 + \tfrac12 + \tfrac16 + \cdots \approx 2.718$, the number $e$. For $x \ge 0$ the terms are nonnegative, so $\exp(x)$ is at least each partial sum: $\exp(x) \ge 1 + x + x^2/2$, by part 2 of [Laws of series](#theorem-series-laws).

## The derivative of exp {topics}`Exponential function; derivative, Derivative; of the exponential function`

(theorem-derivative-of-exponential)=
::::{prf:theorem} exp is its own derivative
:enumerated: false

The {term}`exponential function` is a {term}`differentiable function`, with $\exp'(x) = \exp(x)$ for every real number $x$ ({term}`derivative`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Fix $x$ and a real number $h$ with $0 < |h| \le 1$, and let $r := |x| + 1$. For $n \ge 2$, apply part 3 of [Consequences of the mean value theorem](#lemma-consequences-of-mean-value) to $p_n(t) := t^n$, whose derivative is $n t^{n - 1}$ and whose second derivative is $n(n - 1)t^{n - 2}$, by part 5 of [Rules of differentiation](#theorem-differentiation-rules). Between $x$ and $x + h$, $|n(n - 1) \eta^{n - 2}| \le n (n - 1) r^{n - 2}$, so

$$\left| (x + h)^n - x^n - n h x^{n - 1} \right| \le n (n - 1) r^{n - 2} h^2.$$

The first term of $\exp(x + h) - \exp(x)$, at $n = 0$, is $1 - 1 = 0$, so by parts 1 and 5 of [Laws of series](#theorem-series-laws), and since $(m + 1)! = m!\,(m + 1)$,

$$\exp(x + h) - \exp(x) - h \exp(x) = \sum_{m = 0}^{\infty} t_m, \qquad t_m := \frac{(x + h)^{m + 1} - x^{m + 1} - (m + 1) h x^{m}}{(m + 1)!}.$$

Here $t_0 = (x + h - x - h)/1 = 0$, and for $m \ge 1$ the estimate above with $n := m + 1$ gives $|t_m| \le h^2 r^{m - 1}/(m - 1)!$. By [Absolutely convergent series converge](#theorem-absolute-convergence) and part 5 of the Laws of series, the absolute value of the sum is at most $h^2 \sum_{m = 0}^\infty r^m/m! = h^2 \exp(r)$. Dividing by $|h|$,

$$\left| \frac{\exp(x + h) - \exp(x)}{h} - \exp(x) \right| \le |h| \exp(r),$$

which is less than $\varepsilon$ when $|h| < \min(1, \varepsilon/\exp(r))$ ({term}`minimum`). The algebra uses the laws of [ℝ as an ordered field](#interface-real-ordered-field).
:::
::::

## The laws of exponents {topics}`Exponential function; laws`

(theorem-exponential-laws)=
::::{prf:theorem} Laws of the exponential function
:enumerated: false

For all real numbers $x$ and $y$ ({term}`exponential function`):

1. $\exp(0) = 1$ and $\exp(x + y) = \exp(x) \exp(y)$;
2. $\exp(x) > 0$ and $\exp(-x) = 1/\exp(x)$;
3. if $x < y$, then $\exp(x) < \exp(y)$;
4. if $x \ge 0$, then $\exp(x) \ge 1 + x + x^2/2$.

:::{prf:proof}
:enumerated: false
:class: dropdown

The algebra uses the laws of [ℝ as an ordered field](#interface-real-ordered-field).

*Part 1.* $\exp(0) = 1$, since every term after the first is $0$. Fix $y$, and let $g(x) := \exp(x + y) \exp(-x)$. By [exp is its own derivative](#theorem-derivative-of-exponential) and parts 1, 2 and 3 of [Rules of differentiation](#theorem-differentiation-rules), $g$ is differentiable with $g'(x) = \exp(x + y)\exp(-x) - \exp(x + y)\exp(-x) = 0$. By part 1 of [Consequences of the mean value theorem](#lemma-consequences-of-mean-value), $g$ is constant, equal to $g(0) = \exp(y)$. With $y := 0$ this gives $\exp(x)\exp(-x) = 1$, so $\exp(-x) \neq 0$ and $\exp(-x) = 1/\exp(x)$, which is part of part 2. Then $\exp(x + y) = \exp(y)/\exp(-x) = \exp(x) \exp(y)$.

*Part 4* is the inequality after the definition of the {term}`exponential function`, from part 2 of [Laws of series](#theorem-series-laws) for nonnegative terms.

*Part 2.* For $x \ge 0$, $\exp(x) \ge 1 > 0$ by part 4. For $x < 0$, $\exp(x) = 1/\exp(-x) > 0$, since $-x > 0$.

*Part 3.* The derivative $\exp' = \exp$ is positive by part 2, so part 2 of Consequences of the mean value theorem applies.
:::
::::

For example, $\exp(2) = \exp(1)^2 = e^2$, and in general $\exp(n) = e^n$ for every natural number $n$, by induction with part 1. This is why $\exp(x)$ is also written $e^x$.

## Limits of the exponential {topics}`Exponential function; limits`

The integrals of the [Measure and integration](#page-measure-and-integration) chapter need two limits: $e^{-N}$ and $(N + 1)e^{-N}$ vanish as $N$ grows, because the exponential grows faster than every polynomial. The [Cramér–Rao bound](#theorem-cramer-rao-bound) needs the slope of $\exp$ at $0$.

(lemma-exponential-limits)=
::::{prf:lemma} Limits of the exponential
:enumerated: false

1. $\exp(-N) \to 0$ and $(N + 1)\exp(-N) \to 0$ as $N \in \mathbb N$ grows ({term}`exponential function`, {term}`convergent sequence`).
2. If $(s_k)_{k \in \mathbb N}$ is a {term}`sequence` with $s_k \neq 0$ for every $k$ and $s_k \to 0$, then $(\exp(s_k) - 1)/s_k \to 1$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* By parts 2 and 4 of [Laws of the exponential function](#theorem-exponential-laws), $0 < (N + 1)\exp(-N) = (N + 1)/\exp(N) \le (N + 1)/(1 + N + N^2/2) \le 2/(N + 1)$ for $N \ge 1$, since $(N + 1)^2 \le 2(1 + N + N^2/2)$. And $0 < \exp(-N) \le (N + 1)\exp(-N)$. Both go to $0$ by [Standard limits](#lemma-standard-limits) and part 7 of [the limit laws](#theorem-limit-laws), with part 3 for the factor $2$.

*Part 2.* By [exp is its own derivative](#theorem-derivative-of-exponential), $\exp'(0) = \exp(0) = 1$, and part 6 of [Rules of differentiation](#theorem-differentiation-rules) gives $(\exp(0 + s_k) - \exp(0))/s_k \to 1$.
:::
::::
