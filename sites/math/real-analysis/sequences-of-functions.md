---
title: Sequences of functions
subtitle: Uniform convergence, what survives in the limit, and power series
label: page-sequences-of-functions
# subject: Real analysis
description: "Pointwise and uniform convergence of sequences of functions, the continuity, integral and derivative of a uniform limit, the Weierstrass M-test, and power series: their radius of convergence and their derivatives, term by term."
---

Polynomials are easy to compute with, but there are not enough of them: no polynomial is its own derivative, other than $0$. New functions arise as limits of polynomials, and the most useful ones are power series, the polynomials with infinitely many terms. The exponential function, the sine and the cosine, on the [next page](#page-exponential-function), are defined in this way.

A limit of functions raises a question. If every function of a sequence is continuous, is the limit continuous? Can the limit be integrated or differentiated by doing so to each function first? In general the answer is no. This page finds a kind of convergence for which it is yes, and shows that power series converge in this way. As before, a law of the ordered field $\mathbb R$ is cited as [ℝ is an ordered field](#interface-real-ordered-field).

## Uniform convergence

(def-pointwise-convergence)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-pointwise convergence
```
:::
::::

For example, the functions $f_n(x) := x^n$ on $[0, 1]$ converge pointwise, by [Standard limits](#lemma-standard-limits), to the function that is $0$ for $x < 1$ and $1$ at $x = 1$. Each $f_n$ is continuous, and the limit is not. The trouble is that near $x = 1$ the convergence becomes ever slower: however large $n$ is, some $x < 1$ has $x^n > \tfrac12$. Uniform convergence asks that one index $N$ serve for all $x$ at once.

(def-uniform-convergence)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-uniform convergence
```
:::
::::

For example, $f_n(x) := x/(n + 1)$ converges uniformly to $0$ on $[0, 1]$, since $|f_n(x)| \le 1/(n + 1)$ for every $x$ there. On $\mathbb R$ the same functions converge pointwise to $0$ but not uniformly, since $f_n(n + 1) = 1$ for every $n$.

(theorem-uniform-limits)=
::::{prf:theorem} Uniform limits {topics}`Uniform convergence; and continuity, Uniform convergence; and integrals, Uniform convergence; and derivatives, Continuous function; uniform limit`
:enumerated: false

1. Let $S$ be a {term}`subset` of $\mathbb R$ or $\mathbb R^n$, and let functions $f_n : S \to \mathbb R$ converge uniformly to $f$ ({term}`uniform convergence`). If every $f_n$ is continuous at $x \in S$, then so is $f$ ({term}`continuous function`).
2. Let {term}`Riemann integrable functions <Riemann integrable function>` $f_n : [a, b] \to \mathbb R$ converge uniformly to $f$. Then $f$ is Riemann integrable, and $\int_a^b f_n(t) \, dt \to \int_a^b f(t) \, dt$ ({term}`Riemann integral`, {term}`convergent sequence`).
3. Let $I$ be an {term}`interval` with more than one element, and let $f_n : I \to \mathbb R$ be {term}`differentiable functions <Differentiable function>` whose {term}`derivatives <Derivative>` $f_n'$ are continuous and converge uniformly to a function $g$. If $(f_n(c))$ converges for some $c \in I$, then the $f_n$ converge pointwise to a differentiable function $f$, with $f' = g$ ({term}`pointwise convergence`).

:::{prf:proof}
:enumerated: false
:class: dropdown

The estimates use the laws of [ℝ as an ordered field](#interface-real-ordered-field).

*Part 1.* For $\varepsilon > 0$, some $n$ has $|f_n(y) - f(y)| < \varepsilon/3$ for every $y \in S$, and some $\delta > 0$ has $|f_n(y) - f_n(x)| < \varepsilon/3$ for every $y \in S$ with $d(y, x) < \delta$ ({term}`Euclidean distance`). For such $y$, $|f(y) - f(x)| \le |f(y) - f_n(y)| + |f_n(y) - f_n(x)| + |f_n(x) - f(x)| < \varepsilon$.

*Part 2.* For $\varepsilon > 0$, take $N$ with $|f_n(t) - f(t)| < \varepsilon$ for every $n \ge N$ and $t \in [a, b]$. Then $f$ has a bounded image, since $f_N$ does. On each part of a {term}`partition <Partition of an interval>` $P$, the {term}`supremum` of $f$ is at most that of $f_N$ plus $\varepsilon$, and the {term}`infimum` at least that of $f_N$ minus $\varepsilon$, so $U(f, P) - L(f, P) \le U(f_N, P) - L(f_N, P) + 2 \varepsilon (b - a)$ ({term}`upper sum`, {term}`lower sum`). For a suitable $P$ this is less than $\varepsilon + 2 \varepsilon (b - a)$, by part 3 of [Comparing lower and upper sums](#lemma-lower-and-upper-sums), and the same part shows that $f$ is integrable. By [Laws of the Riemann integral](#theorem-riemann-integral-laws), $\big| \int_a^b f_n - \int_a^b f \big| \le \int_a^b |f_n - f| \le \varepsilon (b - a)$ for $n \ge N$.

*Part 3.* By part 1, $g$ is continuous. For $x \in I$, $f_n(x) = f_n(c) + \int_c^x f_n'(t) \, dt$ by part 2 of the [Fundamental theorem of calculus for the Riemann integral](#theorem-fundamental-theorem-of-calculus-for-the-riemann-integral). By part 2 on the interval between $c$ and $x$ and [the limit laws](#theorem-limit-laws), this converges to $f(x) := \lim_n f_n(c) + \int_c^x g(t) \, dt$ ({term}`limit of a sequence`). By part 3 of the Fundamental theorem, $f' = g$.
:::
::::

Part 3 asks for the derivatives to converge uniformly. It is not enough that the functions do: $f_n(x) := x^{n + 1}/(n + 1)$ converges uniformly to $0$ on $[0, 1]$, but its derivative $x^n$ at $x = 1$ is $1$ for every $n$.

For a series of functions, uniform convergence can be read off from the sizes of the terms.

(theorem-weierstrass-test)=
::::{prf:theorem} Weierstrass M-test {topics}`Weierstrass M-test, Uniform convergence; of a series`
:enumerated: false

Let $f_n : S \to \mathbb R$ be functions on a set $S$, and let $(M_n)$ be a {term}`sequence` of real numbers with a {term}`convergent series`. If $|f_n(x)| \le M_n$ for every $x \in S$ and every $n$, then for every $x \in S$ the series of $(f_n(x))$ is absolutely convergent, and the functions $x \mapsto \sum_{n < N} f_n(x)$ converge uniformly to $x \mapsto \sum_{n = 0}^\infty f_n(x)$ as $N$ grows ({term}`absolutely convergent series`, {term}`sum of a series`, {term}`uniform convergence`).

:::{prf:proof}
:enumerated: false
:class: dropdown

The series of $(|f_n(x)|)$ converges by part 3 of [Laws of series](#theorem-series-laws). By part 5 of the same laws, applied $N$ times, and [Absolutely convergent series converge](#theorem-absolute-convergence),

$$\Big| \sum_{n = 0}^\infty f_n(x) - \sum_{n < N} f_n(x) \Big| = \Big| \sum_{m = 0}^\infty f_{N + m}(x) \Big| \le \sum_{m = 0}^\infty M_{N + m} = \sum_{n = 0}^\infty M_n - \sum_{n < N} M_n.$$

The right side does not depend on $x$, and it converges to $0$ as $N$ grows ({term}`partial sum`).
:::
::::

## Power series {topics}`Taylor's theorem; and power series`

(def-power-series)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-power series
```
:::
::::

For example, for $c_n := 1$ and $a := 0$ the power series is $\sum_{n = 0}^\infty x^n$. Its partial sums are $(1 - x^N)/(1 - x)$ for $x \neq 1$, as in the proof of part 4 of [Laws of series](#theorem-series-laws), so it converges to $1/(1 - x)$ for $|x| < 1$, and it does not converge for $|x| \ge 1$, since its terms do not go to $0$. Every power series behaves in this way: it converges near its center and fails to converge far from it, with one number as the border.

(def-radius-of-convergence)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-radius of convergence
```
:::
::::

For $c_n := 1$, the sequence $(r^n)$ is bounded exactly for $r \le 1$, so the radius of convergence is $1$. For $c_n := 1/n!$ it is $\infty$, as the next page shows.

(theorem-power-series)=
::::{prf:theorem} Power series {topics}`Power series; convergence, Power series; derivative, Radius of convergence; and convergence`
:enumerated: false

Let $f$ be the {term}`power series` with coefficients $c_n$ and center $a$, and let $R$ be its {term}`radius of convergence`. We write $|x - a| < R$ for every real number $x$ if $R = \infty$.

1. If $|x - a| < R$, the series of $(c_n (x - a)^n)$ is absolutely convergent, and if $|x - a| > R$, it does not converge ({term}`absolutely convergent series`).
2. For every real number $r$ with $0 \le r < R$, the functions $x \mapsto \sum_{n < N} c_n (x - a)^n$ converge uniformly to $f$ on $[a - r, a + r]$ as $N$ grows ({term}`uniform convergence`, {term}`closed interval`). So $f$ is continuous at every $x$ with $|x - a| < R$ ({term}`continuous function`).
3. The power series with coefficients $(n + 1) c_{n + 1}$ and center $a$ has the same radius of convergence $R$. At every $x$ with $|x - a| < R$, $f$ is differentiable, and $f'(x) = \sum_{n = 0}^\infty (n + 1) c_{n + 1} (x - a)^n$ ({term}`differentiable function`, {term}`derivative`).
4. If $R > 0$, then on the set of the $x$ with $|x - a| < R$, $f$ is $n$ times differentiable for every $n$, and $c_n = f^{(n)}(a)/n!$ ({term}`higher derivative`, {term}`factorial`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $S$ be the set of the $r \ge 0$ for which $(|c_n| r^n)$ is bounded, as in the definition of $R$. If $0 \le r < R$, some $s \in S$ has $r < s$. The inequalities use the laws of [ℝ as an ordered field](#interface-real-ordered-field).

*Part 1.* Let $|x - a| < R$, and take $s \in S$ with $|x - a| < s$, and $B$ with $|c_n| s^n \le B$ for every $n$. Then $|c_n (x - a)^n| \le B q^n$ with $q := |x - a|/s < 1$, so the series is absolutely convergent by parts 1, 3 and 4 of [Laws of series](#theorem-series-laws). If $|x - a| > R$, then $|x - a| \notin S$, so the terms are not bounded. So they do not converge to $0$, by part 2 of [the limit laws](#theorem-limit-laws), and the series does not converge, by part 1 of [Convergence tests](#theorem-convergence-tests).

*Part 2.* For $x \in [a - r, a + r]$, $|c_n (x - a)^n| \le |c_n| r^n$, and the series of $(|c_n| r^n)$ converges by part 1 at $a + r$. So the [Weierstrass M-test](#theorem-weierstrass-test) applies. Let $|x - a| < R$, and take $r$ with $|x - a| < r < R$. By part 1 of [Uniform limits](#theorem-uniform-limits), the restriction of $f$ to $[a - r, a + r]$ is continuous at $x$. Since every $y$ with $|y - x| < r - |x - a|$ is in $[a - r, a + r]$, $f$ itself is continuous at $x$.

*Part 3.* If $(n + 1) |c_{n + 1}| \, r^n \le B$ for every $n$, then $|c_{n + 1}| \, r^{n + 1} \le B r$ for every $n$, so $r \in S$. So the radius $R'$ of the new series is at most $R$. Now let $0 < r < R$, and take $s \in S$ with $r < s$, and $B$ with $|c_n| s^n \le B$ for every $n$. With $q := r/s < 1$, $(n + 1) |c_{n + 1}| \, r^n \le \frac{B}{s} (n + 1) q^n$. The series of $((n + 1) q^n)$ converges by the ratio test, part 3 of Convergence tests, since $q \, \frac{n + 2}{n + 1} \le \frac{1 + q}{2}$ from some $n$ on, so its terms are bounded. So $r \le R'$. As this holds for every $r < R$, $R' = R$.

Let $|x - a| < R$, and take $r > 0$ with $|x - a| < r < R$. On $[a - r, a + r]$, the polynomials $p_N(x) := \sum_{n < N + 1} c_n (x - a)^n$ have the derivatives $p_N'(x) = \sum_{n < N} (n + 1) c_{n + 1} (x - a)^n$, by [Rules of differentiation](#theorem-differentiation-rules). By part 2 for the new series, these converge uniformly to its sum $g$. By part 3 of Uniform limits with $c := a$, the limit $f$ of the $p_N$ has the derivative $g$ on $[a - r, a + r]$, and by part 7 of Rules of differentiation, $f'(x) = g(x)$.

*Part 4.* By part 3 and induction on $k$, $f$ has a $k$-th derivative, and it is the power series with coefficients $\frac{(n + k)!}{n!} c_{n + k}$. At $x = a$ every term but the first is $0$, so $f^{(k)}(a) = k! \, c_k$.
:::
::::

For example, differentiating $1/(1 - x) = \sum_{n = 0}^\infty x^n$ gives $1/(1 - x)^2 = \sum_{n = 0}^\infty (n + 1) x^n$ for $|x| < 1$.

By part 4, a function is the sum of at most one power series with a given center, the one whose partial sums are the polynomials of [Taylor's theorem](#theorem-taylor). So two power series with the same center that agree near it have the same coefficients.
