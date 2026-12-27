---
title: Points and sets in ℝⁿ
subtitle: Distance, convergence of points, the Bolzano–Weierstrass theorem, and open, closed and compact sets
label: page-points-and-sets-in-euclidean-space
# subject: Real analysis
description: "The Euclidean space ℝⁿ, its distance and the triangle inequality, convergence of sequences of points coordinate by coordinate, subsequences and the Bolzano–Weierstrass theorem, open, closed and bounded sets, limit points, and compact sets with the Heine–Borel theorem."
---

Two real numbers locate a point in the plane, and four describe a robot moving in it: two for its position and two for its velocity. This page carries limits over from single real numbers to such lists, the points of $\mathbb R^n$. Points have a distance, and a sequence of points converges when its distance to the limit goes to $0$. This happens exactly when each coordinate converges, so what the page [Sequences and series](#page-sequences-and-series) proves about limits of real numbers applies to points, one coordinate at a time.

The main result is the [Bolzano–Weierstrass theorem](#theorem-bolzano-weierstrass): a sequence that stays in a bounded region has a subsequence that converges. The page then turns to sets of numbers or points: open sets, closed sets, and the compact sets, in which every sequence has a subsequence that converges to a point of the set. They matter as the domains of functions: the [extreme value theorem](#theorem-extreme-value), on the next page, needs a compact domain.

Much of what follows holds for $\mathbb R$ and for $\mathbb R^n$ alike. We then write $X$ for either of them, and $d$ for its distance. As before, a law of the ordered field $\mathbb R$ is cited as [ℝ is an ordered field](#interface-real-ordered-field).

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

For example, the distance from $(0, 0)$ to $(3, 4)$ is $\sqrt{3^2 + 4^2} = \sqrt{25} = 5$. The distance between two numbers and the distance between the points of $\mathbb R^1$ that have them as coordinates agree: the distance from $(s)$ to $(t)$ is $\sqrt{(s - t)^2} = |s - t|$.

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

A detour through a third point is never shorter than the direct way. This is the property of the distance that arguments about limits use most, just as those about real numbers use $|u + v| \le |u| + |v|$.

(theorem-triangle-inequality-for-distance)=
::::{prf:theorem} The triangle inequality for the distance {topics}`Triangle inequality; for the Euclidean distance, Cauchy–Schwarz inequality; for finite sums, Euclidean distance; triangle inequality`
:enumerated: false

1. For real numbers $a_1, \ldots, a_n$ and $b_1, \ldots, b_n$, $\big(\sum_{i = 1}^n a_i b_i\big)^2 \le \big(\sum_{i = 1}^n a_i^2\big) \big(\sum_{i = 1}^n b_i^2\big)$ ({term}`finite sum`).
2. For all $x$, $y$ and $z$ in $\mathbb R^n$, and for all $x$, $y$ and $z$ in $\mathbb R$, $d(x, z) \le d(x, y) + d(y, z)$ ({term}`Euclidean distance`).

:::{prf:proof}
:enumerated: false
:class: dropdown

The algebra uses the laws of [ℝ as an ordered field](#interface-real-ordered-field) and the [laws of finite sums](#interface-finite-sum-laws). Write $A := \sum_i a_i^2$, $B := \sum_i b_i^2$ and $C := \sum_i a_i b_i$.

*Part 1.* If $B = 0$, then every $b_i = 0$, and both sides are $0$. Otherwise $B > 0$, and $0 \le \sum_i (B a_i - C b_i)^2 = B^2 A - 2 B C^2 + C^2 B = B (A B - C^2)$, so $C^2 \le A B$.

*Part 2.* For real numbers this is the triangle inequality $|u + v| \le |u| + |v|$ with $u := x - y$ and $v := y - z$. For points, let $a_i := x_i - y_i$ and $b_i := y_i - z_i$. By part 1, $C \le \sqrt A \sqrt B$ ({term}`square root`), so $d(x, z)^2 = \sum_i (a_i + b_i)^2 = A + 2 C + B \le (\sqrt A + \sqrt B)^2 = (d(x, y) + d(y, z))^2$. Taking square roots, which keeps the order of nonnegative numbers by [Square roots exist](#theorem-square-roots), gives the claim.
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

A {term}`sequence` $(x_k)_{k \in \mathbb N}$ of points of $\mathbb R^n$ converges to $x$ ({term}`convergent sequence in Euclidean space`) exactly when $(x_k)_i \to x_i$ for every $i \in \{1, \ldots, n\}$ ({term}`convergent sequence`). Its limit is unique.

:::{prf:proof}
:enumerated: false
:class: dropdown

If $d(x_k, x) \to 0$, then $|(x_k)_i - x_i| \le d(x_k, x)$ by part 2 of [Distance and coordinates](#lemma-euclidean-distance), so $(x_k)_i \to x_i$ by part 7 of [the limit laws](#theorem-limit-laws). Conversely, if every coordinate converges, then $0 \le d(x_k, x) \le \sum_i |(x_k)_i - x_i|$ by part 3, and the right side goes to $0$ by parts 3 and 5 of the limit laws applied to each of its finitely many terms, by induction on $n$ with [Sums from 1 to n](#lemma-sums-from-one); so $d(x_k, x) \to 0$ by part 7. Uniqueness follows from [Limits are unique](#lemma-limits-unique), coordinate by coordinate, with [Function extensionality](#interface-function-extensionality).
:::
::::

So sequences of points can be recognized as convergent without knowing the limit, just like sequences of numbers.

(theorem-completeness-of-euclidean-space)=
::::{prf:theorem} Completeness of ℝⁿ {topics}`Cauchy sequence; of points, Euclidean space; completeness`
:enumerated: false

A {term}`sequence` $(x_k)$ of points of $\mathbb R^n$ converges ({term}`convergent sequence in Euclidean space`) exactly when it is a {term}`Cauchy sequence`.

:::{prf:proof}
:enumerated: false
:class: dropdown

If $x_k \to x$ and $\varepsilon > 0$, some $N$ has $d(x_k, x) < \varepsilon/2$ for $k \ge N$, so $d(x_j, x_k) \le d(x_j, x) + d(x, x_k) < \varepsilon$ for $j, k \ge N$, by [the triangle inequality for the distance](#theorem-triangle-inequality-for-distance). Conversely, if $(x_k)$ is a Cauchy sequence, then so is each of its sequences of coordinates, since $|(x_j)_i - (x_k)_i| \le d(x_j, x_k)$ by part 2 of [Distance and coordinates](#lemma-euclidean-distance). By [the Cauchy criterion](#theorem-cauchy-criterion) every coordinate converges, and so $(x_k)$ converges by [Convergence coordinate by coordinate](#lemma-coordinatewise-convergence).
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

Every {term}`sequence` $(a_n)$ of real numbers with $|a_n| \le R$ for every $n$, for some real number $R$, has a convergent {term}`subsequence`. Every sequence $(x_k)_{k \in \mathbb N}$ of points of $\mathbb R^n$ with $d(x_k, 0) \le R$ for every $k$ has a subsequence that converges in $\mathbb R^n$ ({term}`convergent sequence in Euclidean space`, {term}`Euclidean distance`).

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

A bounded sequence can have many convergent subsequences, with different limits. Two of these limits have names: the largest and the least.

(def-limit-superior)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-limit superior
```
:::
::::

(def-limit-inferior)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-limit inferior
```
:::
::::

For example, $a_n := (-1)^n (1 + 1/(n + 1))$ does not converge. The suprema of its tails decrease to $1$ and the infima increase to $-1$, so $\limsup_n a_n = 1$ and $\liminf_n a_n = -1$. The word "bounded" in these definitions is that of a [bounded set](#def-bounded-set) in $\mathbb R$: some $R$ has $|a_n| \le R$ for every $n$.

(theorem-limit-superior)=
::::{prf:theorem} Limit superior and limit inferior {topics}`Subsequence; largest and least limit, Convergent sequence; by limit superior and limit inferior`
:enumerated: false

Let $(a_n)$ be a {term}`sequence` of real numbers whose range is bounded ({term}`limit superior`, {term}`limit inferior`).

1. $\limsup_n a_n$ is the largest real number that is the limit of a {term}`subsequence` of $(a_n)$, and $\liminf_n a_n$ is the least.
2. $(a_n)$ converges exactly when $\limsup_n a_n = \liminf_n a_n$, and then this number is its limit ({term}`convergent sequence`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $S_n := \sup_{k \ge n} a_k$ and $L := \limsup_n a_n$. The numbers $S_n$ exist by [ℝ is complete](#interface-real-completeness). They are a {term}`decreasing sequence`, since the tails shrink, and they are {term}`bounded below`, so they converge to $L$ by [Monotone convergence for sequences](#theorem-monotone-convergence-for-sequences). The claims about $\liminf$ follow from those about $\limsup$ for $(-a_n)$, since $\liminf_n a_n = -\limsup_n (-a_n)$.

*Part 1.* If $a_{k(j)} \to a$, then $a_{k(j)} \le S_{k(j)}$, and $S_{k(j)} \to L$ by part 1 of [Subsequences](#lemma-subsequences), so $a \le L$ by part 6 of [the limit laws](#theorem-limit-laws). It remains to find a subsequence with the limit $L$. For all $m$ and $j$, some $k > m$ has $|a_k - L| < 1/(j + 1)$: take $n > m$ with $S_n < L + 1/(j + 1)$, and $k \ge n$ with $a_k > S_n - 1/(j + 1) \ge L - 1/(j + 1)$ ({term}`supremum`). Let $k(j)$ be the least such $k$ for $m := k(j - 1)$, or for $m := 0$ if $j = 0$, by recursion on $j$ and the [Least element principle](#lemma-least-element-principle). Then $a_{k(j)} \to L$ by [Standard limits](#lemma-standard-limits).

*Part 2.* If $a_n \to a$, then both limits are $a$, by [Tails of a convergent sequence](#lemma-tails-of-convergent-sequences). Conversely, let $I_n := \inf_{k \ge n} a_k$, and suppose that $S_n$ and $I_n$ converge to the same number $L$. Since $I_n \le a_n \le S_n$, $a_n \to L$ by part 7 of the limit laws.
:::
::::

## Open and closed sets

An open set is one that leaves room around each of its points: a small enough step in every direction stays inside.

(def-open-ball)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-open ball
```
:::
::::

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

In these terms, $U$ is open when each $x \in U$ has some $\delta > 0$ with $B(x, \delta) \subseteq U$. In $\mathbb R$, the open ball $B(x, r)$ is the open interval $(x - r, x + r)$, and in $\mathbb R^2$ it is a disk without its edge. For example, the {term}`open interval` $(0, 1)$ is an open set of $\mathbb R$, the {term}`closed interval` $[0, 1]$ is a closed one, and $[0, 1)$ is neither. The set $\mathbb R^n$ is both open and closed, and so is its subset without elements.

(theorem-open-and-closed-set-laws)=
::::{prf:theorem} Laws of open and closed sets {topics}`Open set; laws, Closed set; laws`
:enumerated: false

Let $X$ be $\mathbb R$ or $\mathbb R^n$.

1. Every {term}`open ball` in $X$ is an {term}`open set`.
2. The {term}`union <Indexed union>` of every {term}`family` of open sets of $X$ is open, and the {term}`intersection` of two open sets is open.
3. The intersection of every family of {term}`closed sets <Closed set>` of $X$, that is, the set of the elements that belong to all of them, is closed, and the {term}`union` of two closed sets is closed.
4. Open intervals are open sets of $\mathbb R$, and closed intervals are closed sets of $\mathbb R$ ({term}`open interval`, {term}`closed interval`).

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* If $y \in B(x, r)$, let $\delta := r - d(y, x) > 0$. If $d(z, y) < \delta$, then $d(z, x) \le d(z, y) + d(y, x) < r$ by [the triangle inequality for the distance](#theorem-triangle-inequality-for-distance), so $z \in B(x, r)$.

*Part 2.* If $x$ is in the union, it is in one of the sets, and a $\delta$ that works for that set works for the union. If $x$ is in $U \cap V$, and $\delta$ and $\delta'$ work for $U$ and $V$, then $\min(\delta, \delta')$ works for $U \cap V$ ({term}`minimum`).

*Part 3.* An element is outside the intersection exactly when it is outside one of the sets, so the complement of the intersection is the union of the complements, which is open by part 2. In the same way, the complement of a union of two sets is the intersection of their complements.

*Part 4.* Let $x \in (a, b)$, and let $\delta := \min(x - a, b - x) > 0$. If $|y - x| < \delta$, then $a < y < b$. For $(a, \infty)$ take $\delta := x - a$, and for $(-\infty, b)$ take $\delta := b - x$. The complement of $[a, b]$ with $a \le b$ is $(-\infty, a) \cup (b, \infty)$, which is open by part 2, and the complements of $[a, \infty)$ and $(-\infty, b]$ are the open intervals $(-\infty, a)$ and $(b, \infty)$. For $a > b$, $[a, b]$ has no elements, and its complement $\mathbb R$ is open. The inequalities use the laws of [ℝ as an ordered field](#interface-real-ordered-field).
:::
::::

Part 2 needs the restriction to two sets, and so to finitely many: the intersection of all the open intervals $(-1/(n + 1), 1/(n + 1))$ is $\{0\}$, which is not open.

Closed sets are the sets that sequences cannot leave by converging. A limit point of a set is one that the set's other elements come arbitrarily close to.

(def-limit-point)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-limit point
```
:::
::::

For example, $0$ is a limit point of $(0, 1)$ and of $\{1/(n + 1) : n \in \mathbb N\}$, and it belongs to neither. The set $\mathbb N$ has no limit points in $\mathbb R$, since no two of its elements are closer than $1$. In an {term}`interval` with more than one element, every element is a limit point, since the interval contains all the numbers between that element and another one.

(theorem-closed-sets-by-sequences)=
::::{prf:theorem} Closed sets and limit points by sequences {topics}`Closed set; by sequences, Limit point; by sequences`
:enumerated: false

Let $S$ be a {term}`subset` of $X$, where $X$ is $\mathbb R$ or $\mathbb R^n$ ({term}`convergent sequence`, {term}`convergent sequence in Euclidean space`).

1. An $x \in X$ is a {term}`limit point` of $S$ exactly when some {term}`sequence` $(x_k)$ of elements of $S$ with $x_k \neq x$ for every $k$ converges to $x$.
2. $S$ is a {term}`closed set` exactly when it contains all of its limit points, and exactly when the limit of every convergent sequence of elements of $S$ is in $S$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* If $x$ is a limit point, then for every $k$ some $y \in S$ has $0 < d(y, x) < 1/(k + 1)$, and [Countable choice](#interface-countable-choice) gives a sequence $(x_k)$ of such elements. It converges to $x$ by [Standard limits](#lemma-standard-limits) and part 7 of [the limit laws](#theorem-limit-laws). Conversely, if $x_k \to x$ with $x_k \in S$ and $x_k \neq x$, then for every $\delta > 0$ some $k$ has $0 < d(x_k, x) < \delta$, by part 1 of [Distance and coordinates](#lemma-euclidean-distance).

*Part 2.* We show that each of three properties implies the next, and the last implies the first.

*Closed sets contain limits.* Let $S$ be closed, and let $x_k \to x$ with $x_k \in S$. If $x \notin S$, then $x$ is in the {term}`open set` $X \setminus S$ ({term}`difference`), so some $\delta > 0$ has every $y$ with $d(y, x) < \delta$ outside $S$. But $d(x_k, x) < \delta$ for some $k$, and $x_k \in S$, a contradiction.

*If $S$ contains the limits of its sequences, it contains its limit points,* by part 1.

*If $S$ contains its limit points, it is closed.* Let $x \in X \setminus S$. Then $x$ is not a limit point of $S$, so some $\delta > 0$ has no $y \in S$ with $0 < d(y, x) < \delta$. Since $x \notin S$ too, every $y$ with $d(y, x) < \delta$ is outside $S$. So $X \setminus S$ is open.
:::
::::

## Compact sets

(def-bounded-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-bounded set
```
:::
::::

For example, the unit circle $\{x \in \mathbb R^2 : x_1^2 + x_2^2 = 1\}$ is bounded, since each of its points is at distance $1$ from $0$, and it is closed, by [Sets given by inequalities](#lemma-open-and-closed-sets) on the next page. The set $\mathbb N$ is not bounded, by [the Archimedean property](#theorem-archimedean-property).

Sets that are closed and bounded share a property with finite sets. If each element of a finite set is given some open set around it, then finitely many of these open sets cover the whole set, because there are only finitely many elements. A set with this property is called compact, however many elements it has.

(def-compact-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-compact set
```
:::
::::

For example, $(0, 1)$ is not compact: the open intervals $(1/(n + 2), 1)$, for $n \in \mathbb N$, cover it, but every finite number of them leaves out the numbers near $0$. The next theorem shows that $[0, 1]$ is compact. The definition is hard to check directly, so in practice we use one of the theorem's other two descriptions.

(theorem-heine-borel)=
::::{prf:theorem} Heine–Borel theorem {topics}`Heine–Borel theorem, Compact set; in Euclidean space, Subsequence; in a compact set`
:enumerated: false

Let $K$ be a {term}`subset` of $X$, where $X$ is $\mathbb R$ or $\mathbb R^n$ with $n \ge 1$. The following three statements are equivalent.

1. $K$ is a {term}`compact set`.
2. $K$ is a {term}`closed set` and a {term}`bounded set`.
3. Every {term}`sequence` of elements of $K$ has a {term}`subsequence` that converges to an element of $K$ ({term}`convergent sequence`, {term}`convergent sequence in Euclidean space`).

:::{prf:proof}
:enumerated: false
:class: dropdown

*1 implies 2.* If $K$ has no elements, 2 holds. Otherwise, the {term}`open balls <Open ball>` $B(0, m + 1)$, for $m \in \mathbb N$, are open by part 1 of [Laws of open and closed sets](#theorem-open-and-closed-set-laws) and cover $X$, by [the Archimedean property](#theorem-archimedean-property). Finitely many of them cover $K$, and the largest radius among these bounds $K$. To see that $K$ is closed, let $x \in X \setminus K$. The sets $\{y \in X : d(y, x) > 1/(m + 1)\}$, for $m \in \mathbb N$, are open: if $d(y, x) > r$ and $d(z, y) < d(y, x) - r$, then $d(z, x) \ge d(y, x) - d(z, y) > r$, by [the triangle inequality for the distance](#theorem-triangle-inequality-for-distance). They cover $K$, since $d(y, x) > 0$ for each $y \in K$. So finitely many of them cover $K$, and for the largest $m$ among these, no $y$ with $d(y, x) < 1/(m + 1)$ is in $K$. So $X \setminus K$ is open.

*2 implies 3.* A sequence of elements of a bounded set has a convergent subsequence, by the [Bolzano–Weierstrass theorem](#theorem-bolzano-weierstrass), and its limit is in $K$ by part 2 of [Closed sets and limit points by sequences](#theorem-closed-sets-by-sequences).

*3 implies 1.* Let $(U_i)_{i \in I}$ be a {term}`family` of open sets that cover $K$. We may suppose that $K$ has an element, so that $I$ has one too. We first replace the $U_i$ by countably many balls. By [The integers and the rationals are countable](#theorem-rationals-countable) and [The pairs of natural numbers are countable](#theorem-pairs-countable), the balls $B(q, 1/(m + 1))$ whose center $q$ has rational coordinates, or is a rational number if $X = \mathbb R$, can be listed as $B_0, B_1, \ldots$ Call $j \in \mathbb N$ *good* when $B_j \subseteq U_i$ for some $i \in I$.

Every $x \in K$ is in $B_j$ for some good $j$. Indeed, $x \in U_i$ for some $i$, so $B(x, \delta) \subseteq U_i$ for some $\delta > 0$. Take $m$ with $2/(m + 1) < \delta$, by the Archimedean property, and a $q$ with rational coordinates and $d(q, x) < 1/(m + 1)$, which exists by [The rationals are dense](#theorem-rationals-dense), applied to each coordinate, and part 3 of [Distance and coordinates](#lemma-euclidean-distance). Then $x \in B(q, 1/(m + 1)) \subseteq B(x, \delta) \subseteq U_i$ by the triangle inequality.

Some $m \in \mathbb N$ is such that the $B_j$ with $j < m$ and $j$ good cover $K$. Otherwise, by [Countable choice](#interface-countable-choice), there is a sequence $(x_m)$ of elements of $K$ such that $x_m$ is in no $B_j$ with $j < m$ and $j$ good. By 3, a subsequence $(x_{k(l)})_l$ converges to some $x \in K$. This $x$ is in $B_j$ for some good $j$, and $B_j$ is open, so $x_{k(l)} \in B_j$ for every $l$ from some index on. But for $l > j$ we have $k(l) \ge l > j$, by part 1 of [Subsequences](#lemma-subsequences), so $x_{k(l)} \notin B_j$, a contradiction.

For each of the finitely many good $j < m$, choose an $i \in I$ with $B_j \subseteq U_i$. These finitely many $U_i$ cover $K$.
:::
::::

So every closed interval $[a, b]$ is compact. That 2 implies 1 is special to $\mathbb R$ and $\mathbb R^n$: in other spaces that analysis studies, a closed and bounded set need not be compact [@rudin-principles, ch. 2].
