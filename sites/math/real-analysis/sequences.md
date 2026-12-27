---
title: Sequences and series
subtitle: Limits of sequences of real numbers, monotone and Cauchy sequences, and sums of infinitely many terms
label: page-sequences-and-series
# subject: Real analysis
description: "Sequences of real numbers and their limits: uniqueness, the limit laws, the monotone convergence theorem for sequences, the limits of tails, standard limits such as rⁿ → 0, Cauchy sequences, and series: partial sums, comparison, geometric series, absolute convergence, the ratio, root and alternating series tests, and rearrangements."
---

A sequence lists infinitely many real numbers in order, and its limit is the number that the list settles down to. Limits are how analysis talks about the infinite: an integral is a limit of sums, a derivative is a limit of slopes, and the exponential function is a sum of infinitely many terms. This page defines limits, proves the rules for computing them, and shows that every increasing sequence that stays below some bound has a limit, which is where [ℝ is complete](#interface-real-completeness) does its work. It then shows how to recognize a convergent sequence without knowing its limit, and ends with series, the sums of infinitely many terms.

As on the page [The real numbers](#page-real-numbers), a law of the ordered field $\mathbb R$, such as $|a + b| \le |a| + |b|$ or $|a b| = |a| \, |b|$ ({term}`absolute value`), is cited as [ℝ is an ordered field](#interface-real-ordered-field).

## Sequences and their limits

(def-sequence)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-sequence
```
:::
::::

On this page every sequence is a sequence of real numbers; the [next page](#page-points-and-sets-in-euclidean-space) turns to sequences of points. For example, $a_n := 1/(n + 1)$ gives the sequence $1, \tfrac12, \tfrac13, \ldots$, and $b_n := (-1)^n$ gives $1, -1, 1, -1, \ldots$ ({term}`power`).

A sequence converges to $L$ when its terms eventually stay as close to $L$ as we like: however small a tolerance $\varepsilon$ we name, from some index on, every term is within $\varepsilon$ of $L$.

(def-convergent-sequence)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-convergent sequence
```
:::
::::

For example, $1/(n + 1) \to 0$: for $\varepsilon > 0$, [the Archimedean property](#theorem-archimedean-property) gives $N$ with $1/N < \varepsilon$, and then $|1/(n + 1) - 0| < 1/N < \varepsilon$ for every $n \ge N$. The sequence $(-1)^n$ converges to no number $L$: its terms $1$ and $-1$ are $2$ apart, so they cannot both be within $\varepsilon = 1$ of $L$.

(lemma-limits-unique)=
::::{prf:lemma} Limits are unique
:enumerated: false

If a {term}`sequence` $(a_n)_{n \in \mathbb N}$ of real numbers converges to $L$ and to $L'$ ({term}`convergent sequence`), then $L = L'$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Suppose $L \neq L'$, and let $\varepsilon := |L - L'|/2 > 0$. Some $N$ has $|a_n - L| < \varepsilon$ for $n \ge N$, and some $N'$ has $|a_n - L'| < \varepsilon$ for $n \ge N'$. For $n := \max(N, N')$ ({term}`maximum`), $|L - L'| \le |L - a_n| + |a_n - L'| < 2 \varepsilon = |L - L'|$, by the triangle inequality of [ℝ as an ordered field](#interface-real-ordered-field), which is impossible.
:::
::::

(def-limit-of-a-sequence)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-limit of a sequence
```
:::
::::

[Limits are unique](#lemma-limits-unique) is what makes this definition name one number. For example, $\lim_{n \to \infty} 1/(n + 1) = 0$, while $\lim_{n \to \infty} (-1)^n$ is not defined.

## The limit laws {topics}`Limit of a sequence; laws, Convergent sequence; laws`

Limits can be computed term by term: the limit of a sum is the sum of the limits, and so on. Each law below has the same kind of proof, which splits the tolerance $\varepsilon$ among the sequences involved.

(theorem-limit-laws)=
::::{prf:theorem} The limit laws {topics}`Squeeze theorem`
:enumerated: false

Let $(a_n)$ and $(b_n)$ be {term}`sequences <Sequence>` of real numbers with $a_n \to a$ and $b_n \to b$ ({term}`convergent sequence`), and let $c$ be a real number. Then:

1. the constant sequence $(c)_{n \in \mathbb N}$ converges to $c$, and $(a_{n + 1})_{n \in \mathbb N}$ converges to $a$;
2. some real number $B$ has $|a_n| \le B$ for every $n$;
3. $a_n + b_n \to a + b$, $c \, a_n \to c \, a$ and $a_n - b_n \to a - b$;
4. $a_n b_n \to a b$;
5. $|a_n| \to |a|$;
6. if $a_n \le b_n$ for every $n$, then $a \le b$;
7. if $a = b$ and a sequence $(x_n)$ of real numbers has $a_n \le x_n \le b_n$ for every $n$, then $x_n \to a$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step uses the laws of [ℝ as an ordered field](#interface-real-ordered-field), including the triangle inequality $|u + v| \le |u| + |v|$ and $|u v| = |u| \, |v|$ ({term}`absolute value`). For $\varepsilon > 0$, let $N_a(\varepsilon)$ denote some $N$ with $|a_n - a| < \varepsilon$ for $n \ge N$, and likewise $N_b(\varepsilon)$.

*Part 1.* $|c - c| = 0 < \varepsilon$ for every $n$. For $n \ge N_a(\varepsilon)$, also $n + 1 \ge N_a(\varepsilon)$, so $|a_{n + 1} - a| < \varepsilon$.

*Part 2.* For $n \ge N := N_a(1)$, $|a_n| \le |a_n - a| + |a| < 1 + |a|$. So $B := 1 + |a| + |a_0| + \cdots + |a_{N}|$ works ({term}`finite sum`).

*Part 3.* For $n \ge \max(N_a(\varepsilon/2), N_b(\varepsilon/2))$ ({term}`maximum`), $|(a_n + b_n) - (a + b)| \le |a_n - a| + |b_n - b| < \varepsilon$. For $c \, a_n$: if $c = 0$, use part 1; otherwise, for $n \ge N_a(\varepsilon / |c|)$, $|c a_n - c a| = |c| \, |a_n - a| < \varepsilon$. The law for $a_n - b_n$ combines the two, with $c = -1$.

*Part 4.* By part 2, $|a_n| \le B$ for every $n$, with $B > 0$. Then $|a_n b_n - a b| \le |a_n| \, |b_n - b| + |b| \, |a_n - a| \le B |b_n - b| + |b| \, |a_n - a|$, which is less than $\varepsilon$ for $n \ge \max\big(N_b(\varepsilon/(2B)), N_a(\varepsilon/(2|b| + 2))\big)$.

*Part 5.* $\big||a_n| - |a|\big| \le |a_n - a|$, by the triangle inequality, so $N_a(\varepsilon)$ works.

*Part 6.* Suppose $a > b$, and let $\varepsilon := (a - b)/2$. For $n \ge \max(N_a(\varepsilon), N_b(\varepsilon))$, $a_n > a - \varepsilon = b + \varepsilon > b_n$, which contradicts $a_n \le b_n$.

*Part 7.* For $n \ge \max(N_a(\varepsilon), N_b(\varepsilon))$, $a - \varepsilon < a_n \le x_n \le b_n < a + \varepsilon$, so $|x_n - a| < \varepsilon$.
:::
::::

## Monotone sequences

A sequence that only goes up, and never passes some bound, must settle down. The number it settles down to is the supremum of its terms. This is the form of completeness that the rest of the book uses most.

(def-increasing-sequence)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-increasing sequence
```
:::
::::

(def-decreasing-sequence)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-decreasing sequence
```
:::
::::

For example, $1 - 1/(n + 1)$ is increasing, $1/(n + 1)$ is decreasing, and a constant sequence is both.

(theorem-monotone-convergence-for-sequences)=
::::{prf:theorem} Monotone convergence for sequences {topics}`Monotone convergence theorem; for sequences, Supremum; as a limit, Infimum; as a limit`
:enumerated: false

If an {term}`increasing sequence` $(a_n)$ has a {term}`range` that is {term}`bounded above`, then $a_n \to \sup_{n} a_n$, the {term}`supremum` of its range. If a {term}`decreasing sequence` $(a_n)$ has a range that is {term}`bounded below`, then $a_n \to \inf_n a_n$, the {term}`infimum` of its range ({term}`convergent sequence`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $s := \sup_n a_n$, which exists by [ℝ is complete](#interface-real-completeness), since the range is {term}`nonempty <Nonempty set>`. For $\varepsilon > 0$, $s - \varepsilon$ is not an {term}`upper bound` of the range, so some $N$ has $s - \varepsilon < a_N$. For $n \ge N$, $a_N \le a_n$, since the sequence is increasing (by induction on $n$, from $a_n \le a_{n + 1}$ and transitivity of $\le$), and $a_n \le s$. So $s - \varepsilon < a_n \le s$ and $|a_n - s| < \varepsilon$.

For a decreasing sequence $(a_n)$, the sequence $(-a_n)$ is increasing with range bounded above, so $-a_n \to \sup_n(-a_n) = -\inf_n a_n$ by the first part and [Suprema and infima exist](#lemma-suprema-and-infima), and $a_n \to \inf_n a_n$ by part 3 of [the limit laws](#theorem-limit-laws), with $c = -1$.
:::
::::

Two standard limits follow.

(lemma-standard-limits)=
::::{prf:lemma} Standard limits {topics}`Limit of a sequence; standard examples, Power; limit as the exponent grows`
:enumerated: false

1. $1/(n + 1) \to 0$ ({term}`convergent sequence`).
2. For every real number $r$ with $0 \le r < 1$, $r^n \to 0$ ({term}`power`).

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1* is the example after the definition of a {term}`convergent sequence`, from [the Archimedean property](#theorem-archimedean-property).

*Part 2.* If $r = 0$, then $r^n = 0$ for $n \ge 1$, and the sequence converges to $0$ by part 1 of [the limit laws](#theorem-limit-laws). Otherwise $0 < r < 1$, so $h := 1/r - 1 > 0$. By induction on $n$, $(1 + h)^n \ge 1 + n h$: this holds for $n = 0$, and $(1 + h)^{n + 1} \ge (1 + nh)(1 + h) = 1 + (n + 1) h + n h^2 \ge 1 + (n + 1)h$. So $0 < r^n = 1/(1 + h)^n \le 1/(1 + nh) \le 1/(nh)$ for $n \ge 1$. Given $\varepsilon > 0$, the Archimedean property gives $N \ge 1$ with $1/N < \varepsilon h$, and then $r^n \le 1/(nh) \le 1/(Nh) < \varepsilon$ for $n \ge N$. The inequalities use the laws of [ℝ as an ordered field](#interface-real-ordered-field).
:::
::::

The tails of a convergent sequence, $a_n, a_{n + 1}, a_{n + 2}, \ldots$, crowd ever more tightly around its limit. The [dominated convergence theorem](#theorem-dominated-convergence) will need this in the following form.

(lemma-tails-of-convergent-sequences)=
::::{prf:lemma} Tails of a convergent sequence {topics}`Convergent sequence; tails, Supremum; of the tails of a sequence, Infimum; of the tails of a sequence`
:enumerated: false

If $a_n \to a$ ({term}`convergent sequence`), then for each $n$ the tail $\{a_k : k \ge n\}$ has a {term}`supremum` $S_n$ and an {term}`infimum` $I_n$, and $S_n \to a$ and $I_n \to a$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By part 2 of [the limit laws](#theorem-limit-laws), some $B$ has $|a_k| \le B$ for every $k$, so each tail is {term}`nonempty <Nonempty set>` and {term}`bounded above` and {term}`bounded below`. Its supremum exists by [ℝ is complete](#interface-real-completeness) and its infimum by [Suprema and infima exist](#lemma-suprema-and-infima). For $\varepsilon > 0$, some $N$ has $|a_k - a| < \varepsilon/2$ for every $k \ge N$. For $n \ge N$, every element of the tail from $n$ lies between $a - \varepsilon/2$ and $a + \varepsilon/2$, so $a - \varepsilon/2 \le I_n \le a_n \le S_n \le a + \varepsilon/2$, and $|S_n - a| < \varepsilon$ and $|I_n - a| < \varepsilon$.
:::
::::

## Cauchy sequences

To show that a sequence converges, the definition asks us to know its limit first. A Cauchy sequence is one whose terms eventually stay close to each other, which can be checked from the terms alone.

(def-cauchy-sequence)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy sequence
```
:::
::::

For real numbers, $d(a_m, a_n)$ is $|a_m - a_n|$. It is not enough that consecutive terms get close: the partial sums $s_n$ of $1 + \tfrac12 + \tfrac13 + \cdots$ have $s_{n + 1} - s_n = 1/(n + 1) \to 0$, but [Convergence tests](#theorem-convergence-tests), below, shows that they grow without bound.

(theorem-cauchy-criterion)=
::::{prf:theorem} The Cauchy criterion {topics}`Cauchy sequence; convergence, Complete ordered field; convergence of Cauchy sequences`
:enumerated: false

A {term}`sequence` $(a_n)$ of real numbers is a {term}`convergent sequence` exactly when it is a {term}`Cauchy sequence`.

:::{prf:proof}
:enumerated: false
:class: dropdown

The estimates use the laws of [ℝ as an ordered field](#interface-real-ordered-field).

*Convergent sequences are Cauchy.* If $a_n \to L$ and $\varepsilon > 0$, some $N$ has $|a_n - L| < \varepsilon/2$ for every $n \ge N$. For $m, n \ge N$, $|a_m - a_n| \le |a_m - L| + |L - a_n| < \varepsilon$ ({term}`Euclidean distance`).

*Cauchy sequences converge.* Let $S$ be the set of the real numbers $s$ that are at most $a_n$ from some index on: some $N$ has $s \le a_n$ for every $n \ge N$. For $\varepsilon > 0$, take $N$ with $|a_m - a_n| < \varepsilon/2$ for all $m, n \ge N$. Then $a_N - \varepsilon/2 < a_n < a_N + \varepsilon/2$ for every $n \ge N$. So $a_N - \varepsilon/2 \in S$, and $a_N + \varepsilon/2$ is an {term}`upper bound` of $S$, since each $s \in S$ has $s \le a_n < a_N + \varepsilon/2$ for some $n \ge N$. So $S$ is {term}`nonempty <Nonempty set>` and {term}`bounded above`, and by [ℝ is complete](#interface-real-completeness) it has a {term}`supremum` $L$, a number that does not depend on $\varepsilon$, with $|L - a_N| \le \varepsilon/2$. For $n \ge N$, $|a_n - L| \le |a_n - a_N| + |a_N - L| < \varepsilon$. So $a_n \to L$.
:::
::::

This is another face of completeness: the decimal approximations $1,\ 1.4,\ 1.41,\ \ldots$ of $\sqrt 2$ form a Cauchy sequence of rational numbers without a rational limit.

## Series

A series adds the terms of a sequence one at a time. Its sum, when it has one, is the limit of these running totals.

(def-partial-sum)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-partial sum
```
:::
::::

(def-convergent-series)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-convergent series
```
:::
::::

(def-sum-of-a-series)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-sum of a series
```
:::
::::

The partial sum $s_N$ is the {term}`finite sum` $\sum_{n < N} a_n$, since the definition of a finite sum adds the terms in the same order along the listing $k \mapsto k$ of $\{k \in \mathbb N : k < N\}$. So the [laws of finite sums](#interface-finite-sum-laws) apply to partial sums. For example, for $a_n := 1/2^{n + 1}$, the partial sums are $s_N = 1 - 1/2^N$, by induction on $N$, so the series converges and $\sum_{n = 0}^\infty 1/2^{n+1} = 1$ by [Standard limits](#lemma-standard-limits) and [the limit laws](#theorem-limit-laws).

(theorem-series-laws)=
::::{prf:theorem} Laws of series {topics}`Comparison test, Geometric series`
:enumerated: false

Let $(a_n)$ and $(b_n)$ be {term}`sequences <Sequence>` of real numbers and $c$ a real number ({term}`convergent series`, {term}`sum of a series`).

1. If both series converge, so do those of $(a_n + b_n)$ and $(c \, a_n)$, with sums $\sum a_n + \sum b_n$ and $c \sum a_n$.
2. If $0 \le a_n$ for every $n$, then the series of $(a_n)$ converges exactly when its partial sums are {term}`bounded above`, and then its sum is the {term}`supremum` of its partial sums.
3. *Comparison.* If $0 \le a_n \le b_n$ for every $n$ and the series of $(b_n)$ converges, then so does the series of $(a_n)$, and $\sum a_n \le \sum b_n$.
4. *Geometric series.* For $0 \le r < 1$, the series of $(r^n)$ converges, with sum $1/(1 - r)$ ({term}`power`).
5. *Shifting.* The series of $(a_n)$ converges exactly when the series of $(a_{n + 1})$ does, and then $\sum_{n = 0}^\infty a_n = a_0 + \sum_{n = 0}^\infty a_{n + 1}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Write $s_N$ and $t_N$ for the {term}`partial sums <Partial sum>` of $(a_n)$ and $(b_n)$.

*Part 1.* The partial sums of $(a_n + b_n)$ and $(c a_n)$ are $s_N + t_N$ and $c \, s_N$, by part 1 and part 2 of the [laws of finite sums](#interface-finite-sum-laws), and part 3 of [the limit laws](#theorem-limit-laws) gives their limits.

*Part 2.* $s_{N + 1} = s_N + a_N \ge s_N$, so the partial sums form an {term}`increasing sequence`. If they are bounded above, they converge to their supremum by [Monotone convergence for sequences](#theorem-monotone-convergence-for-sequences). If they converge, they are bounded, by part 2 of the limit laws.

*Part 3.* By induction on $N$, $s_N \le t_N$, and $t_N \le \sum b_n$ because $(t_N)$ is increasing and converges to its supremum, by part 2. So the partial sums of $(a_n)$ are bounded above by $\sum b_n$, and part 2 gives convergence and $\sum a_n = \sup_N s_N \le \sum b_n$.

*Part 4.* By induction on $N$, $(1 - r) \sum_{n < N} r^n = 1 - r^N$, since $(1 - r)(s_N + r^N) = 1 - r^N + r^N - r^{N + 1}$. So $s_N = (1 - r^N)/(1 - r) \to 1/(1 - r)$, by [Standard limits](#lemma-standard-limits) and the limit laws.

*Part 5.* The partial sums $u_N$ of $(a_{n + 1})$ satisfy $s_{N + 1} = a_0 + u_N$, by induction on $N$. If $u_N \to u$, then $s_{N + 1} \to a_0 + u$, and so $s_N \to a_0 + u$, since a sequence converges exactly when its shift does: for $n \ge N + 1$, $s_n = s_{(n - 1) + 1}$. The converse is the same computation, $u_N = s_{N + 1} - a_0$, with part 1 of the limit laws.
:::
::::

The terms of a series may have both signs, and then the series may converge only because its terms cancel. When the series of the absolute values converges, no cancellation is needed.

(def-absolutely-convergent-series)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-absolutely convergent series
```
:::
::::

For example, the series of $(-1)^n/2^n$ is absolutely convergent, since $|(-1)^n / 2^n| = (1/2)^n$ and the geometric series converges by part 4 of [Laws of series](#theorem-series-laws).

(theorem-absolute-convergence)=
::::{prf:theorem} Absolutely convergent series converge {topics}`Triangle inequality; for series`
:enumerated: false

If a {term}`sequence` $(a_n)$ of real numbers has an {term}`absolutely convergent series`, then its series converges ({term}`convergent series`), and $\left| \sum a_n \right| \le \sum |a_n|$ ({term}`sum of a series`). If moreover $|a_n| \le b_n$ for every $n$, for a sequence $(b_n)$ of real numbers whose series converges, then $\left|\sum a_n\right| \le \sum b_n$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $a_n^+ := \max(a_n, 0)$ and $a_n^- := \max(-a_n, 0)$ ({term}`maximum`), so that $a_n = a_n^+ - a_n^-$ and $0 \le a_n^\pm \le |a_n|$ ({term}`absolute value`). By part 3 of [Laws of series](#theorem-series-laws), the series of $(a_n^+)$ and $(a_n^-)$ converge, with sums at most $\sum |a_n|$, and by part 1 the series of $(a_n) = (a_n^+ - a_n^-)$ converges to $\sum a_n^+ - \sum a_n^-$. Its absolute value is at most $\sum a_n^+ + \sum a_n^- = \sum |a_n|$, since $a_n^+ + a_n^- = |a_n|$. By part 3 of the Laws of series, $\sum |a_n| \le \sum b_n$ in the last claim.
:::
::::

## Tests for convergence

Few series have partial sums with a simple formula, so whether a series converges is usually decided by a test on its terms.

(theorem-convergence-tests)=
::::{prf:theorem} Convergence tests {topics}`Ratio test, Root test, Alternating series test, Harmonic series, Convergent series; tests`
:enumerated: false

Let $(a_n)$ be a {term}`sequence` of real numbers ({term}`convergent series`, {term}`absolutely convergent series`).

1. If the series of $(a_n)$ converges, then $a_n \to 0$ ({term}`convergent sequence`).
2. *Root test.* If some real number $r$ and some $N \in \mathbb N$ have $0 \le r < 1$ and $|a_n| \le r^n$ for every $n \ge N$, then the series of $(a_n)$ is absolutely convergent ({term}`power`).
3. *Ratio test.* If some real number $r$ and some $N \in \mathbb N$ have $0 \le r < 1$ and $|a_{n + 1}| \le r \, |a_n|$ for every $n \ge N$, then the series of $(a_n)$ is absolutely convergent. If instead $a_N \neq 0$ and $|a_{n + 1}| \ge |a_n|$ for every $n \ge N$, then it does not converge.
4. *Alternating series.* If $(a_n)$ is a {term}`decreasing sequence` with $a_n \to 0$, then the series of $((-1)^n a_n)$ converges, and its sum $s$ has $s_{2N} \le s \le s_{2N + 1}$ for every $N \in \mathbb N$, where $s_N$ are its {term}`partial sums <Partial sum>` ({term}`sum of a series`).
5. The *harmonic series* $\sum_{n = 0}^\infty \frac{1}{n + 1}$ does not converge, and for every natural number $p \ge 2$ the series $\sum_{n = 0}^\infty \frac{1}{(n + 1)^p}$ converges.

:::{prf:proof}
:enumerated: false
:class: dropdown

The inequalities use the laws of [ℝ as an ordered field](#interface-real-ordered-field). By part 5 of [Laws of series](#theorem-series-laws), applied $N$ times, the series of $(a_n)$ converges exactly when that of $(a_{N + m})_m$ does, and the same holds for $(|a_n|)$.

*Part 1.* If $s_N \to s$, then $a_N = s_{N + 1} - s_N \to s - s = 0$, by parts 1 and 3 of [the limit laws](#theorem-limit-laws).

*Part 2.* $|a_{N + m}| \le r^{N + m} \le r^m$, and the series of $(r^m)$ converges by part 4 of Laws of series, so that of $(|a_{N + m}|)_m$ converges by part 3.

*Part 3.* In the first case $|a_{N + m}| \le |a_N| \, r^m$ by induction on $m$, and the series of $(|a_N| \, r^m)$ converges by parts 1 and 4 of Laws of series, so part 3 applies again. In the second case $|a_n| \ge |a_N| > 0$ for every $n \ge N$, so $a_n \to 0$ fails, and part 1 above shows that the series does not converge.

*Part 4.* Since $(a_n)$ is decreasing with limit $0$, each $a_n \ge 0$, by [Monotone convergence for sequences](#theorem-monotone-convergence-for-sequences) and [Limits are unique](#lemma-limits-unique). Now $s_{2N + 2} = s_{2N} + (a_{2N} - a_{2N + 1}) \ge s_{2N}$ and $s_{2N + 3} = s_{2N + 1} - (a_{2N + 1} - a_{2N + 2}) \le s_{2N + 1}$, and $s_{2N + 1} = s_{2N} + a_{2N} \ge s_{2N}$. So $(s_{2N})_N$ is an {term}`increasing sequence` bounded above by $s_1$, and $(s_{2N + 1})_N$ is decreasing and bounded below by $s_0$, and by Monotone convergence for sequences they converge to a supremum $s$ and an infimum $s'$. Given $\varepsilon > 0$, some $K$ has $a_n < \varepsilon$ for $n \ge K$, so $s_{2N + 1} - s_{2N} = a_{2N} < \varepsilon$ for $2N \ge K$. So $s = s'$, by the limit laws, and $s_{2N} \le s \le s_{2N + 1}$. Every $s_n$ with $n \ge 2N$ lies between $s_{2N}$ and $s_{2N + 1}$, hence within $a_{2N}$ of $s$, so $s_n \to s$.

*Part 5.* The terms $\frac{1}{n + 1}$ with $2^k \le n + 1 < 2^{k + 1}$ are $2^k$ in number, and each is greater than $1/2^{k + 1}$, so together they exceed $\tfrac12$. So the partial sum over $n + 1 < 2^k$ is at least $k/2$, by induction on $k$, and by [the Archimedean property](#theorem-archimedean-property) no real number bounds the partial sums; the series does not converge, by part 2 of Laws of series. For $p \ge 2$ and $n \ge 1$, $\frac{1}{(n + 1)^p} \le \frac{1}{n (n + 1)} = \frac1n - \frac{1}{n + 1}$, so by induction every partial sum is at most $2$, and the series converges by the same part.
:::
::::

For example, the series of $x^n/n!$ passes the ratio test for every real number $x$, since the ratio $|x|/(n + 1)$ of consecutive terms is eventually below $\tfrac12$. The series $1 - \tfrac12 + \tfrac13 - \tfrac14 + \cdots$ converges by part 4, but by part 5 it is not absolutely convergent.

A finite sum doesn't depend on the order of its terms. The sum of a series can, but not when the series is absolutely convergent.

(theorem-rearrangement)=
::::{prf:theorem} Rearrangements {topics}`Absolutely convergent series; rearrangement`
:enumerated: false

Let $(a_n)$ be a {term}`sequence` of real numbers with an {term}`absolutely convergent series`, and let $\sigma : \mathbb N \to \mathbb N$ take every natural number as its value at exactly one natural number. Then the series of $(a_{\sigma(n)})_{n \in \mathbb N}$ is absolutely convergent, with the same {term}`sum <Sum of a series>`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Every partial sum of $(|a_{\sigma(n)}|)$ adds finitely many different terms of $(|a_n|)$, so it is at most $\sum |a_n|$, by part 2 of [Laws of series](#theorem-series-laws), and the same part shows that the series of $(|a_{\sigma(n)}|)$ converges. By [Absolutely convergent series converge](#theorem-absolute-convergence), both series converge. Let $s$ and $t$ be the sums, and let $\varepsilon > 0$. Some $N$ has $\sum |a_n| - \sum_{n < N} |a_n| < \varepsilon$ ({term}`convergent sequence`), so every {term}`finite sum` of terms $|a_n|$ with different indices $n \ge N$ is less than $\varepsilon$. In particular $|s - s_N| \le \varepsilon$ for the {term}`partial sum` $s_N$ of $(a_n)$, by part 6 of [the limit laws](#theorem-limit-laws).

Let $M$ be larger than each of the finitely many indices at which $\sigma$ takes the values $0, \ldots, N - 1$. For $m \ge M$, the partial sum $t_m$ of $(a_{\sigma(n)})$ contains every $a_n$ with $n < N$, and its other terms have indices at least $N$, so $|t_m - s_N| < \varepsilon$, by the triangle inequality of [ℝ as an ordered field](#interface-real-ordered-field). By part 6 of the limit laws again, $|t - s_N| \le \varepsilon$, so $|t - s| \le 2\varepsilon$. This holds for every $\varepsilon > 0$, so $t = s$.
:::
::::

Absolute convergence cannot be left out: the terms of $1 - \tfrac12 + \tfrac13 - \tfrac14 + \cdots$ can be reordered so that the series has any sum we like [@rudin-principles, thm. 3.54].
