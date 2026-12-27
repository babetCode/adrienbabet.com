---
title: Continuity
subtitle: Continuous functions of a number or of a point, their laws, and the extreme value theorem
label: page-continuity
# subject: Real analysis
description: "Continuous real-valued functions on subsets of ℝ and ℝⁿ, their laws, the open and closed sets that they define by inequalities, and the extreme value theorem: a continuous function on a closed bounded set attains a largest value."
---

A function is continuous when small changes in its input make small changes in its output. The main result of this page, the extreme value theorem, says that a continuous function on a closed and bounded set attains a largest value. The [spectral theorem](#theorem-spectral) of the Linear algebra chapter rests on it: the largest value of $x^\top M x$ over the unit vectors $x$ is an eigenvalue of the symmetric matrix $M$, and the theorem guarantees that this largest value exists.

The functions of later chapters take vectors as inputs, so this page treats functions on subsets of [$\mathbb R^n$](#def-euclidean-space) from the start, along with functions on subsets of $\mathbb R$. As before, a law of the ordered field $\mathbb R$ is cited as [ℝ is an ordered field](#interface-real-ordered-field).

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
