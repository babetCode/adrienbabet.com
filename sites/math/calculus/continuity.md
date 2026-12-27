---
title: Continuity
subtitle: Points of ℝⁿ, distance, convergence, continuous functions and the extreme value theorem
label: page-continuity
# subject: Calculus
description: "The Euclidean space ℝⁿ and its distance, convergence of sequences of points, the Bolzano–Weierstrass theorem, open and closed sets, continuous functions and their laws, and the extreme value theorem: a continuous function on a closed bounded set attains a largest value."
---

A function is continuous when small changes in its input make small changes in its output. The main result of this page, the extreme value theorem, says that a continuous function on a closed and bounded set attains a largest value. The [spectral theorem](#theorem-spectral) of the Linear algebra chapter rests on it: the largest value of $x^\top M x$ over the unit vectors $x$ is an eigenvalue of the symmetric matrix $M$, and the theorem guarantees that this largest value exists.

The functions of later chapters take vectors as inputs, so this page works in $\mathbb R^n$, the set of lists of $n$ real numbers, from the start. As before, a law of the ordered field $\mathbb R$ is cited as [ℝ is an ordered field](#interface-real-ordered-field).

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

For example, in $\mathbb R^2$ the open disk $\{x : d(x, 0) < 1\}$ is open, since a point at distance $r < 1$ from $0$ has all points within $\delta := 1 - r$ of it inside the disk (by the triangle inequality for $d$, which the [Linear algebra](#page-linear-algebra) chapter proves). The unit circle $\{x : x_1^2 + x_2^2 = 1\}$ is closed and bounded, as the next lemma shows. The set $\mathbb R^2$ is both open and closed, and it is not bounded.

## Continuous functions

(def-continuous-function)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-continuous function
```
:::
::::

For example, $f(t) := 2t$ on $\mathbb R$ is continuous: given $\varepsilon > 0$, take $\delta := \varepsilon/2$, so that $|y - x| < \delta$ gives $|f(y) - f(x)| = 2|y - x| < \varepsilon$. The function on $\mathbb R$ with value $0$ for $t < 0$ and $1$ for $t \ge 0$ is not continuous at $0$: points just left of $0$ have values $1$ apart from the value at $0$.

(theorem-continuity-laws)=
::::{prf:theorem} Laws of continuity {topics}`Convergent sequence; under a continuous function`
:enumerated: false

Let $S$ be a {term}`subset` of $\mathbb R^n$ or of $\mathbb R$, and let $f, g : S \to \mathbb R$ be {term}`continuous functions <Continuous function>`. Then:

1. every constant function on $S$ is continuous, and for $S \subseteq \mathbb R^n$ so is each coordinate function $x \mapsto x_i$, and for $S \subseteq \mathbb R$ so is $t \mapsto t$;
2. $f + g$, $f \cdot g$ and $c f$, for a real number $c$, are continuous, and so is every {term}`finite sum` of continuous functions;
3. if $f(x) \neq 0$ for every $x \in S$, then $1/f$ is continuous;
4. if $x_k \to x$ for points $x_k$ and $x$ of $S$ ({term}`convergent sequence in Euclidean space`, or {term}`convergent sequence` for $S \subseteq \mathbb R$), then $f(x_k) \to f(x)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

We write $|y - x|$ for the distance in both cases: for $S \subseteq \mathbb R^n$ it stands for $d(y, x)$ ({term}`Euclidean distance`). The estimates use the laws of [ℝ as an ordered field](#interface-real-ordered-field). Fix $x \in S$ and $\varepsilon > 0$.

*Part 1.* A constant function changes by $0 < \varepsilon$. For a coordinate, $|y_i - x_i| \le d(y, x)$ by part 2 of [Distance and coordinates](#lemma-euclidean-distance), so $\delta := \varepsilon$ works; the same $\delta$ works for $t \mapsto t$.

*Part 2.* Take $\delta_f$ and $\delta_g$ for $\varepsilon/2$, and $\delta := \min(\delta_f, \delta_g)$ ({term}`minimum`): then $|(f + g)(y) - (f + g)(x)| \le |f(y) - f(x)| + |g(y) - g(x)| < \varepsilon$. For the product, take $\delta_1$ with $|f(y) - f(x)| < 1$ for $|y - x| < \delta_1$, so that $|f(y)| < |f(x)| + 1 =: B$. Then

$$|f(y) g(y) - f(x) g(x)| \le |f(y)| \, |g(y) - g(x)| + |g(x)| \, |f(y) - f(x)| < B \, |g(y) - g(x)| + (|g(x)| + 1) \, |f(y) - f(x)|,$$

which is less than $\varepsilon$ when $|g(y) - g(x)| < \varepsilon/(2B)$ and $|f(y) - f(x)| < \varepsilon/(2|g(x)| + 2)$; take $\delta$ the minimum of $\delta_1$ and the two $\delta$s that these give. The constant $c$ is continuous by part 1, so $c f$ is a product. A finite sum is continuous by induction on the number of terms, with the recursion in the definition of a {term}`finite sum`.

*Part 3.* Take $\delta_1$ with $|f(y) - f(x)| < |f(x)|/2$ for $|y - x| < \delta_1$; then $|f(y)| > |f(x)|/2$. So $|1/f(y) - 1/f(x)| = |f(x) - f(y)|/(|f(y)| \, |f(x)|) < 2|f(x) - f(y)|/|f(x)|^2$, which is less than $\varepsilon$ when $|f(y) - f(x)| < \varepsilon |f(x)|^2/2$.

*Part 4.* Take $\delta$ for $\varepsilon$, and $N$ with $|x_k - x| < \delta$ for $k \ge N$. Then $|f(x_k) - f(x)| < \varepsilon$ for $k \ge N$.
:::
::::

For example, every polynomial in the coordinates, such as $x \mapsto x_1^2 + x_2^2$ or $x \mapsto \sum_{i, j} M_{ij} x_i x_j$ for fixed real numbers $M_{ij}$, is continuous on $\mathbb R^n$, by parts 1 and 2.

(lemma-open-and-closed-sets)=
::::{prf:lemma} Sets given by inequalities {topics}`Open set; given by an inequality, Closed set; given by an inequality`
:enumerated: false

Let $f : \mathbb R^n \to \mathbb R$ be a {term}`continuous function` and $c$ a real number.

1. $\{x \in \mathbb R^n : f(x) < c\}$ and $\{x \in \mathbb R^n : f(x) > c\}$ are {term}`open sets <Open set>`.
2. $\{x \in \mathbb R^n : f(x) \le c\}$, $\{x \in \mathbb R^n : f(x) \ge c\}$ and $\{x \in \mathbb R^n : f(x) = c\}$ are {term}`closed sets <Closed set>`.
3. If a family $(x_k)_{k \in \mathbb N}$ of points of a closed set $C$ converges to $x$ ({term}`convergent sequence in Euclidean space`), then $x \in C$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* If $f(x) < c$, take $\delta$ for $\varepsilon := c - f(x)$ in the definition of continuity; then every $y$ with $d(y, x) < \delta$ has $f(y) < f(x) + \varepsilon = c$. The set where $f > c$ is the same with $-f$ and $-c$, by part 2 of [Laws of continuity](#theorem-continuity-laws).

*Part 2.* The {term}`difference` $\mathbb R^n \setminus \{f \le c\}$ is $\{f > c\}$, open by part 1, and likewise for $\{f \ge c\}$. The complement of $\{f = c\}$ is $\{f < c\} \cup \{f > c\}$ ({term}`union`), and a union of two open sets is open, since a $\delta$ that works for one of them works for the union.

*Part 3.* If $x \notin C$, then $x$ is in the open set $\mathbb R^n \setminus C$, so some $\delta > 0$ has every $y$ with $d(y, x) < \delta$ outside $C$. But $d(x_k, x) < \delta$ for large $k$, and $x_k \in C$, a contradiction.
:::
::::

## The extreme value theorem {topics}`Extreme value theorem, Continuous function; on a closed and bounded set, Minimizer; of a continuous function`

A continuous function on an open interval need not have a largest value: $t \mapsto t$ on $\{t : 0 < t < 1\}$ comes as close to $1$ as we like and never reaches it. On a closed and bounded set this cannot happen.

(theorem-extreme-value)=
::::{prf:theorem} Extreme value theorem
:enumerated: false

Let $S$ be a {term}`nonempty <Nonempty set>` {term}`subset` of $\mathbb R^n$ that is a {term}`closed set` and a {term}`bounded set`, or a set $\{t \in \mathbb R : a \le t \le b\}$ with real numbers $a \le b$. For every {term}`continuous function` $f : S \to \mathbb R$, some $x^* \in S$ has $f(x) \le f(x^*)$ for every $x \in S$, and some $x_* \in S$ has $f(x_*) \le f(x)$ for every $x \in S$.

:::{prf:proof}
:enumerated: false
:class: dropdown

The proof picks one point for each natural number, which [Countable choice](#interface-countable-choice) allows. It uses two properties of $S$: some $R$ bounds the distance of its points from $0$, and if points $x_k \in S$ converge to $x$, then $x \in S$. For a closed bounded subset of $\mathbb R^n$ these hold by definition ({term}`bounded set`) and by part 3 of [Sets given by inequalities](#lemma-open-and-closed-sets). For $S = \{t : a \le t \le b\}$, take $R := |a| + |b|$; and if $a \le t_k \le b$ and $t_k \to t$, then $a \le t \le b$ by part 6 of [the limit laws](#theorem-limit-laws).

*$f$ is bounded above on $S$.* Otherwise, for every natural number $k$ the set of $x \in S$ with $f(x) > k$ is {term}`nonempty <Nonempty set>`, and Countable choice gives $x_k$ in it for every $k$. By the [Bolzano–Weierstrass theorem](#theorem-bolzano-weierstrass), some subsequence $(x_{k(j)})$ converges to a point $x$, which is in $S$. By part 4 of [Laws of continuity](#theorem-continuity-laws), $f(x_{k(j)}) \to f(x)$, so these values are bounded, by part 2 of the limit laws. But $f(x_{k(j)}) > k(j) \ge j$ by part 1 of [Subsequences](#lemma-subsequences), and $j$ exceeds every bound by [the Archimedean property](#theorem-archimedean-property).

*$f$ attains its supremum.* Let $M := \sup f[S]$ ({term}`supremum`, {term}`image`), which exists by [ℝ is complete](#interface-real-completeness). For every $k$, $M - 1/(k + 1)$ is not an {term}`upper bound` of $f[S]$, so Countable choice gives $x_k \in S$ with $M - 1/(k + 1) < f(x_k) \le M$. A subsequence converges to some $x^* \in S$, and $f(x_{k(j)}) \to f(x^*)$. By part 7 of the limit laws, with [Standard limits](#lemma-standard-limits) and part 2 of Subsequences, $f(x_{k(j)}) \to M$, so $f(x^*) = M$ by [Limits are unique](#lemma-limits-unique). So $f(x) \le M = f(x^*)$ for every $x \in S$.

*The least value* is the largest value of $-f$, which is continuous by part 2 of Laws of continuity.
:::
::::

For example, on the unit circle $C := \{x \in \mathbb R^2 : x_1^2 + x_2^2 = 1\}$, which is closed by part 2 of [Sets given by inequalities](#lemma-open-and-closed-sets) and bounded because each of its points is at distance $1$ from $0$, the continuous function $x \mapsto x_1 x_2$ attains a largest value. That value is $\tfrac12$, at $x = (1/\sqrt 2, 1/\sqrt 2)$.
