---
title: Points and sets in ℝⁿ
subtitle: Distance, convergence of points, the Bolzano–Weierstrass theorem, and open, closed and bounded sets
label: page-points-and-sets-in-euclidean-space
# subject: Real analysis
description: "The Euclidean space ℝⁿ and its distance, convergence of sequences of points coordinate by coordinate, subsequences and the Bolzano–Weierstrass theorem, and open, closed and bounded sets."
---

Two real numbers locate a point in the plane, and four describe a robot moving in it: two for its position and two for its velocity. This page carries limits over from single real numbers to such lists, the points of $\mathbb R^n$. Points have a distance, and a sequence of points converges when its distance to the limit goes to $0$. This happens exactly when each coordinate converges, so what the page [Sequences and series](#page-sequences-and-series) proves about limits of real numbers applies to points, one coordinate at a time.

The main result is the [Bolzano–Weierstrass theorem](#theorem-bolzano-weierstrass): a sequence that stays in a bounded region has a subsequence that converges. The page ends with the open, closed and bounded sets. They matter as the domains of functions: the [extreme value theorem](#theorem-extreme-value), on the next page, needs a domain that is both closed and bounded.

As before, a law of the ordered field $\mathbb R$ is cited as [ℝ is an ordered field](#interface-real-ordered-field).

## Points of ℝⁿ and their distance

(def-euclidean-space)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-euclidean space
```
:::
::::

For example, $(3, -1) \in \mathbb R^2$ is the function with value $3$ at $1$ and $-1$ at $2$, a point of the plane. By [Order of the natural numbers](#lemma-order-of-natural-numbers), the elements of $\{1, \ldots, n\}$ are exactly $1, 2, \ldots, n$, so by [Function extensionality](#interface-function-extensionality) two points of $\mathbb R^n$ are equal when their coordinates are. We write $0$ for the point $(0, \ldots, 0)$ whose coordinates are all $0$.

Sums over the coordinates are {term}`finite sums <Finite sum>`, and the next lemma says that they add from $1$ up to $n$ in order.

(lemma-sums-from-one)=
::::{prf:lemma} Sums from 1 to n {topics}`Finite sum; from 1 to n`
:enumerated: false

For every {term}`natural number` $n$, the set $\{1, \ldots, n\}$ is a {term}`finite set`, and for every function $f$ from $\{1, \ldots, n + 1\}$ to a {term}`commutative ring`, $\sum_{i = 1}^{n + 1} f(i) = \sum_{i = 1}^{n} f(i) + f(n + 1)$, where $\sum_{i = 1}^{n} f(i)$ denotes the {term}`finite sum` of $f$ over $\{1, \ldots, n\}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By [Order of the natural numbers](#lemma-order-of-natural-numbers), $e(k) := k + 1$ takes each element of $\{1, \ldots, n\}$ as its value at exactly one $k$ with $k < n$, so $\{1, \ldots, n\}$ is finite ({term}`finite set`). By [Finite sums are well defined](#interface-finite-sums-well-defined), we may compute the sum over $\{1, \ldots, n + 1\}$ along $e$, and then the recursion in the definition of a {term}`finite sum` gives $s_{n + 1} = s_n + f(e(n)) = s_n + f(n + 1)$, where $s_n$ is the sum over $\{1, \ldots, n\}$ along the same $e$.
:::
::::

The distance between two points is given by Pythagoras' theorem: the square root of the sum of the squares of the differences of their coordinates.

(def-euclidean-distance)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-euclidean distance
```
:::
::::

For example, the distance from $(0, 0)$ to $(3, 4)$ is $\sqrt{3^2 + 4^2} = \sqrt{25} = 5$. In $\mathbb R^1$, the distance from $(s)$ to $(t)$ is $\sqrt{(s - t)^2} = |s - t|$.

(lemma-euclidean-distance)=
::::{prf:lemma} Distance and coordinates
:enumerated: false

For all $x, y \in \mathbb R^n$ ({term}`Euclidean space`, {term}`Euclidean distance`):

1. $d(x, y) = d(y, x) \ge 0$, and $d(x, y) = 0$ exactly when $x = y$;
2. $|x_i - y_i| \le d(x, y)$ for every $i \in \{1, \ldots, n\}$;
3. $d(x, y) \le \sum_{i = 1}^n |x_i - y_i|$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $a_i := x_i - y_i$. The facts used below about squares and square roots follow from [Square roots exist](#theorem-square-roots) and the laws of [ℝ as an ordered field](#interface-real-ordered-field): $a_i^2 \ge 0$, $(-a_i)^2 = a_i^2$, and for $u, v \ge 0$, $u \le v$ exactly when $\sqrt u \le \sqrt v$.

*Part 1.* $(y_i - x_i)^2 = a_i^2$, so $d(y, x) = d(x, y)$, and $d(x, y) \ge 0$ by definition of the {term}`square root`. If $d(x, y) = 0$, then $\sum_i a_i^2 = 0$, a sum of nonnegative terms, so each $a_i^2 \le \sum_i a_i^2 = 0$, and each $a_i = 0$. Conversely, if $x = y$, every $a_i = 0$.

*Part 2.* $a_i^2 \le \sum_j a_j^2$, since the other terms are nonnegative, so $|a_i| = \sqrt{a_i^2} \le d(x, y)$.

*Part 3.* By induction on $n$ with [Sums from 1 to n](#lemma-sums-from-one), $\sum_{i = 1}^n a_i^2 \le \big(\sum_{i = 1}^n |a_i|\big)^2$: for $S := \sum_{i \le n} |a_i| \ge 0$, $(S + |a_{n + 1}|)^2 = S^2 + 2 S |a_{n + 1}| + a_{n + 1}^2 \ge S^2 + a_{n + 1}^2$. Taking square roots gives part 3.
:::
::::

## Sequences of points

A sequence of points converges when its distance to the limit goes to $0$, which happens exactly when every coordinate converges.

(def-convergent-sequence-in-euclidean-space)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-convergent sequence in euclidean space
```
:::
::::

For example, the points $x_k := (1/(k + 1), 2)$ of $\mathbb R^2$ converge to $(0, 2)$.

(lemma-coordinatewise-convergence)=
::::{prf:lemma} Convergence coordinate by coordinate
:enumerated: false

A family $(x_k)_{k \in \mathbb N}$ of points of $\mathbb R^n$ converges to $x$ ({term}`convergent sequence in Euclidean space`) exactly when $(x_k)_i \to x_i$ for every $i \in \{1, \ldots, n\}$ ({term}`convergent sequence`). Its limit is unique.

:::{prf:proof}
:enumerated: false
:class: dropdown

If $d(x_k, x) \to 0$, then $|(x_k)_i - x_i| \le d(x_k, x)$ by part 2 of [Distance and coordinates](#lemma-euclidean-distance), so $(x_k)_i \to x_i$ by part 7 of [the limit laws](#theorem-limit-laws). Conversely, if every coordinate converges, then $0 \le d(x_k, x) \le \sum_i |(x_k)_i - x_i|$ by part 3, and the right side goes to $0$ by parts 3 and 5 of the limit laws applied to each of its finitely many terms, by induction on $n$ with [Sums from 1 to n](#lemma-sums-from-one); so $d(x_k, x) \to 0$ by part 7. Uniqueness follows from [Limits are unique](#lemma-limits-unique), coordinate by coordinate, with [Function extensionality](#interface-function-extensionality).
:::
::::

A subsequence keeps infinitely many terms of a sequence, in order.

(def-subsequence)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-subsequence
```
:::
::::

For example, $a_0, a_2, a_4, \ldots$ is the subsequence with $k(j) := 2j$.

(lemma-subsequences)=
::::{prf:lemma} Subsequences
:enumerated: false

Let $k : \mathbb N \to \mathbb N$ have $k(j) < k(j + 1)$ for every $j$ ({term}`subsequence`).

1. $j \le k(j)$ for every $j$.
2. If a {term}`sequence` of real numbers, or of points of $\mathbb R^n$, converges, then every subsequence of it converges to the same limit.
3. A subsequence of a subsequence of $(a_n)$ is a subsequence of $(a_n)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1* is by induction on $j$: $0 \le k(0)$, and $j \le k(j) < k(j + 1)$ gives $j + 1 \le k(j + 1)$, by [Order of the natural numbers](#lemma-order-of-natural-numbers).

*Part 2.* If $|a_n - a| < \varepsilon$ for every $n \ge N$, then $|a_{k(j)} - a| < \varepsilon$ for every $j \ge N$, since $k(j) \ge j \ge N$ by part 1 ({term}`convergent sequence`). For points, the same argument applies to the distance ({term}`convergent sequence in Euclidean space`).

*Part 3.* If $k$ and $l$ are strictly increasing, so is $j \mapsto k(l(j))$, by induction along $l(j) < l(j + 1)$, and $(a_{k(l(j))})_j$ is the subsequence $(b_{l(j)})_j$ of $(b_m) := (a_{k(m)})_m$.
:::
::::

A bounded sequence need not converge, but it always has a convergent subsequence.

(theorem-bolzano-weierstrass)=
::::{prf:theorem} Bolzano–Weierstrass theorem {topics}`Bolzano–Weierstrass theorem, Subsequence; of a bounded sequence`
:enumerated: false

Every {term}`sequence` $(a_n)$ of real numbers with $|a_n| \le R$ for every $n$, for some real number $R$, has a convergent {term}`subsequence`. Every family $(x_k)_{k \in \mathbb N}$ of points of $\mathbb R^n$ with $d(x_k, 0) \le R$ for every $k$ has a subsequence that converges in $\mathbb R^n$ ({term}`convergent sequence in Euclidean space`, {term}`Euclidean distance`).

:::{prf:proof}
:enumerated: false
:class: dropdown

*Real numbers.* Call an index $m$ a *peak* when $a_m \ge a_p$ for every $p > m$. We pick indices with the [Least element principle](#lemma-least-element-principle) and define $k$ by recursion on $j$ ([The natural numbers](#interface-natural-numbers)).

If for every $N$ some peak is at least $N$, let $k(0)$ be the least peak and $k(j + 1)$ the least peak greater than $k(j)$. Then $k(j) < k(j + 1)$, and $a_{k(j)} \ge a_{k(j + 1)}$ because $k(j)$ is a peak, so $(a_{k(j)})$ is a {term}`decreasing sequence`.

Otherwise some $N$ has no peak $m \ge N$. Let $k(0) := N$, and let $k(j + 1)$ be the least $p > k(j)$ with $a_p > a_{k(j)}$, which exists because $k(j) \ge N$ is not a peak. Then $(a_{k(j)})$ is an {term}`increasing sequence`.

In both cases the subsequence lies between $-R$ and $R$, so it converges by [Monotone convergence for sequences](#theorem-monotone-convergence-for-sequences).

*Points.* Each coordinate has $|(x_k)_i| \le d(x_k, 0) \le R$, by part 2 of [Distance and coordinates](#lemma-euclidean-distance). By the first part, $(x_k)$ has a subsequence whose first coordinates converge. That subsequence has a subsequence whose second coordinates converge, and by part 2 of [Subsequences](#lemma-subsequences) its first coordinates still converge. Repeating this $n$ times, by induction on the number of coordinates treated, and using part 3 of Subsequences, gives a subsequence of $(x_k)$ all of whose coordinates converge. It converges in $\mathbb R^n$ by [Convergence coordinate by coordinate](#lemma-coordinatewise-convergence).
:::
::::

## Open, closed and bounded sets

(def-open-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-open set
```
:::
::::

(def-closed-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-closed set
```
:::
::::

(def-bounded-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-bounded set
```
:::
::::

For example, in $\mathbb R^2$ the open disk $\{x : d(x, 0) < 1\}$ is open, since a point at distance $r < 1$ from $0$ has all points within $\delta := 1 - r$ of it inside the disk (by the triangle inequality for $d$, which the [Linear algebra](#page-linear-algebra) chapter proves). The unit circle $\{x : x_1^2 + x_2^2 = 1\}$ is closed, by [Sets given by inequalities](#lemma-open-and-closed-sets) on the next page, and it is bounded, since each of its points is at distance $1$ from $0$. The set $\mathbb R^2$ is both open and closed, and it is not bounded.
