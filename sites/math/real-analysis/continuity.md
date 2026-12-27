---
title: Limits and continuity
subtitle: Limits of functions, continuous functions and their laws, and the theorems on extreme values, intermediate values and uniform continuity
label: page-continuity
# subject: Real analysis
description: "Limits of functions of a real number or of a point, continuous functions and their laws, the open and closed sets that they define by inequalities, the extreme value theorem, the intermediate value theorem with roots and inverse functions, and uniform continuity on compact sets."
---

A function is continuous when small changes in its input make small changes in its output. This page makes the idea precise and proves what it buys. A continuous function on a closed and bounded set attains a largest value. A continuous function on an interval passes through every value between two of its values, so an equation such as $b^5 = 2$ has a solution. And on a closed and bounded set, one tolerance for the input serves at every point at once, which the integral of a continuous function will need.

The functions of later chapters take vectors as inputs, so this page treats functions on subsets of [$\mathbb R^n$](#def-euclidean-space) from the start, along with functions on subsets of $\mathbb R$. As on the [previous page](#page-points-and-sets-in-euclidean-space), $X$ and $Y$ stand for $\mathbb R$ or some $\mathbb R^n$, with the distance $d$, and a law of the ordered field $\mathbb R$ is cited as [ℝ is an ordered field](#interface-real-ordered-field).

## Limits of functions

The slope of a curve at a point is the limit of the slopes of lines through nearby points, but there is no such line at the point itself. So we need the limit of a function at a point where the function has no value, or where its value should not count.

(def-limit-of-a-function)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-limit of a function
```
:::
::::

The condition $0 < d(x, a)$ leaves out $x = a$. For example, $f(x) := (x^2 - 1)/(x - 1)$ on $\{x \in \mathbb R : x \neq 1\}$ has the limit $2$ at $1$, since $f(x) = x + 1$ there. The *limit from the right* of $f$ at $a \in \mathbb R$, written with $x \to a^+$, is the limit at $a$ of $f$ on the elements of $S$ that are larger than $a$, and the *limit from the left*, with $x \to a^-$, is the one on the smaller elements. The function with value $0$ for $x < 0$ and $1$ for $x \ge 0$ has the limits $0$ from the left and $1$ from the right at $0$, so it has no limit there.

A function of a real number can also settle down as its input grows.

(def-limit-at-infinity)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-limit at infinity
```
:::
::::

For example, $1/x \to 0$ as $x \to \infty$, for the function on $(0, \infty)$: take $M := 1/\varepsilon$. For $x \to -\infty$ the definition is the same, for a set that is not bounded below and with $x < M$.

Everything that the page [Sequences and series](#page-sequences-and-series) proves about limits carries over, by the next theorem.

(theorem-limits-by-sequences)=
::::{prf:theorem} Limits of functions by sequences {topics}`Limit of a function; by sequences, Limit of a function; laws`
:enumerated: false

Let $S$ be a {term}`subset` of $X$, let $a$ be a {term}`limit point` of $S$, and let $f : S \to Y$ be a function ({term}`limit of a function`, {term}`convergent sequence`, {term}`convergent sequence in Euclidean space`).

1. $f(x) \to L$ as $x \to a$ exactly when $f(x_k) \to L$ for every {term}`sequence` $(x_k)$ of elements of $S$ with $x_k \neq a$ for every $k$ and $x_k \to a$.
2. $f$ has at most one limit at $a$.
3. If $Y = \mathbb R$, $f(x) \to L$ and $g(x) \to M$ as $x \to a$, for a function $g : S \to \mathbb R$, then $f(x) + g(x) \to L + M$ and $f(x) g(x) \to L M$. If moreover $M \neq 0$ and $g$ never takes the value $0$, then $f(x)/g(x) \to L/M$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* Suppose $f(x) \to L$, and let $x_k \to a$ with $x_k \in S$ and $x_k \neq a$. For $\varepsilon > 0$, take $\delta$ from the definition. From some index on, $0 < d(x_k, a) < \delta$, so $d(f(x_k), L) < \varepsilon$. For the converse, suppose that $f(x) \to L$ fails. Then some $\varepsilon > 0$ is such that for every $k \in \mathbb N$ some $x \in S$ has $0 < d(x, a) < 1/(k + 1)$ and $d(f(x), L) \ge \varepsilon$. [Countable choice](#interface-countable-choice) gives a sequence of such $x_k$. By [Standard limits](#lemma-standard-limits) and part 7 of [the limit laws](#theorem-limit-laws), $x_k \to a$, but $f(x_k) \to L$ fails.

*Part 2.* By part 1 of [Closed sets and limit points by sequences](#theorem-closed-sets-by-sequences), some sequence $(x_k)$ as in part 1 exists, and the sequence $(f(x_k))$ has at most one limit, by [Limits are unique](#lemma-limits-unique) and [Convergence coordinate by coordinate](#lemma-coordinatewise-convergence).

*Part 3.* For a sequence as in part 1, the sums and products converge by the limit laws. For the quotient it is enough that $1/g(x_k) \to 1/M$: from some index on, $|g(x_k)| > |M|/2$, and then $|1/g(x_k) - 1/M| = |M - g(x_k)|/(|g(x_k)| \, |M|) \le 2|g(x_k) - M|/|M|^2$, which goes to $0$. The estimate uses the laws of [ℝ as an ordered field](#interface-real-ordered-field).
:::
::::

By part 2 we may write $\lim_{x \to a} f(x)$ for the limit, when there is one.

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
::::{prf:theorem} Laws of continuity {topics}`Convergent sequence; under a continuous function, Continuous function; laws, Continuous function; composition`
:enumerated: false

Let $S$ be a {term}`subset` of $X$, let $x \in S$, and let $f, g : S \to \mathbb R$ be continuous at $x$ ({term}`continuous function`). Then:

1. every constant function on $S$ is continuous, and for $X = \mathbb R^n$ so is each coordinate function $y \mapsto y_i$, and for $X = \mathbb R$ so is $t \mapsto t$;
2. $f + g$, $f \cdot g$ and $c f$, for a real number $c$, are continuous at $x$, and so is every {term}`finite sum` of functions that are continuous at $x$;
3. if $f(y) \neq 0$ for every $y \in S$, then $1/f$ is continuous at $x$;
4. a function $h : S \to Y$ is continuous at $x$ exactly when $h(x_k) \to h(x)$ for every {term}`sequence` $(x_k)$ of elements of $S$ with $x_k \to x$ ({term}`convergent sequence`, {term}`convergent sequence in Euclidean space`); and if $x$ is a {term}`limit point` of $S$, exactly when $h(y) \to h(x)$ as $y \to x$ ({term}`limit of a function`);
5. if $h : S \to Y$ is continuous at $x$ and has its values in a set $T$, and $k$ is a function on $T$ that is continuous at $h(x)$, then the composition $y \mapsto k(h(y))$ is continuous at $x$;
6. a function $h : S \to \mathbb R^m$ is continuous at $x$ exactly when each of its coordinates $y \mapsto h(y)_i$ is;
7. a function that is continuous at $x$ is still continuous at $x$ when it is restricted to a smaller set that contains $x$.

So the same laws hold for functions that are continuous on all of $S$.

:::{prf:proof}
:enumerated: false
:class: dropdown

We write $|y - x|$ for the distance $d(y, x)$ in both cases, $X = \mathbb R$ and $X = \mathbb R^n$ ({term}`Euclidean distance`). The estimates use the laws of [ℝ as an ordered field](#interface-real-ordered-field). Fix $\varepsilon > 0$.

*Part 1.* A constant function changes by $0 < \varepsilon$. For a coordinate, $|y_i - x_i| \le d(y, x)$ by part 2 of [Distance and coordinates](#lemma-euclidean-distance), so $\delta := \varepsilon$ works; the same $\delta$ works for $t \mapsto t$.

*Part 2.* Take $\delta_f$ and $\delta_g$ for $\varepsilon/2$, and $\delta := \min(\delta_f, \delta_g)$ ({term}`minimum`): then $|(f + g)(y) - (f + g)(x)| \le |f(y) - f(x)| + |g(y) - g(x)| < \varepsilon$. For the product, take $\delta_1$ with $|f(y) - f(x)| < 1$ for $|y - x| < \delta_1$, so that $|f(y)| < |f(x)| + 1 =: B$. Then

$$|f(y) g(y) - f(x) g(x)| \le |f(y)| \, |g(y) - g(x)| + |g(x)| \, |f(y) - f(x)| < B \, |g(y) - g(x)| + (|g(x)| + 1) \, |f(y) - f(x)|,$$

which is less than $\varepsilon$ when $|g(y) - g(x)| < \varepsilon/(2B)$ and $|f(y) - f(x)| < \varepsilon/(2|g(x)| + 2)$; take $\delta$ the minimum of $\delta_1$ and the two $\delta$s that these give. The constant $c$ is continuous by part 1, so $c f$ is a product. A finite sum is continuous by induction on the number of terms, with the recursion in the definition of a {term}`finite sum`.

*Part 3.* Take $\delta_1$ with $|f(y) - f(x)| < |f(x)|/2$ for $|y - x| < \delta_1$; then $|f(y)| > |f(x)|/2$. So $|1/f(y) - 1/f(x)| = |f(x) - f(y)|/(|f(y)| \, |f(x)|) < 2|f(x) - f(y)|/|f(x)|^2$, which is less than $\varepsilon$ when $|f(y) - f(x)| < \varepsilon |f(x)|^2/2$.

*Part 4.* Suppose $h$ is continuous at $x$. Take $\delta$ for $\varepsilon$, and $N$ with $|x_k - x| < \delta$ for $k \ge N$. Then $d(h(x_k), h(x)) < \varepsilon$ for $k \ge N$. Conversely, if $h$ is not continuous at $x$, then some $\varepsilon > 0$ is such that for every $k$ some $y \in S$ has $|y - x| < 1/(k + 1)$ and $d(h(y), h(x)) \ge \varepsilon$. [Countable choice](#interface-countable-choice) gives a sequence of such elements, which converges to $x$ by [Standard limits](#lemma-standard-limits) and part 7 of [the limit laws](#theorem-limit-laws), while its values do not converge to $h(x)$. The second claim holds because the condition $d(h(y), h(x)) < \varepsilon$ is true for $y = x$, so that it does not matter whether the definition leaves $x$ out.

*Part 5.* Take $\eta > 0$ with $d(k(z), k(h(x))) < \varepsilon$ for every $z \in T$ with $d(z, h(x)) < \eta$, and then $\delta > 0$ with $d(h(y), h(x)) < \eta$ for every $y \in S$ with $|y - x| < \delta$.

*Part 6.* This is part 4 together with [Convergence coordinate by coordinate](#lemma-coordinatewise-convergence).

*Part 7.* The same $\delta$ works, since the condition is asked of fewer points.
:::
::::

For example, every polynomial in the coordinates, such as $x \mapsto x_1^2 + x_2^2$ or $x \mapsto \sum_{i, j} M_{ij} x_i x_j$ for fixed real numbers $M_{ij}$, is continuous on $\mathbb R^n$, by parts 1 and 2.

(lemma-open-and-closed-sets)=
::::{prf:lemma} Sets given by inequalities {topics}`Open set; given by an inequality, Closed set; given by an inequality`
:enumerated: false

Let $f : X \to \mathbb R$ be a {term}`continuous function`, where $X$ is $\mathbb R$ or $\mathbb R^n$, and let $c$ be a real number.

1. $\{x \in X : f(x) < c\}$ and $\{x \in X : f(x) > c\}$ are {term}`open sets <Open set>`.
2. $\{x \in X : f(x) \le c\}$, $\{x \in X : f(x) \ge c\}$ and $\{x \in X : f(x) = c\}$ are {term}`closed sets <Closed set>`.
3. For real numbers $a \le b$, the {term}`closed interval` $[a, b]$ is a closed and {term}`bounded set`.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* If $f(x) < c$, take $\delta$ for $\varepsilon := c - f(x)$ in the definition of continuity; then every $y$ with $d(y, x) < \delta$ has $f(y) < f(x) + \varepsilon = c$. The set where $f > c$ is the same with $-f$ and $-c$, by part 2 of [Laws of continuity](#theorem-continuity-laws).

*Part 2.* The {term}`difference` $X \setminus \{f \le c\}$ is $\{f > c\}$, open by part 1, and likewise for $\{f \ge c\}$. The complement of $\{f = c\}$ is $\{f < c\} \cup \{f > c\}$ ({term}`union`), and a union of open sets is open, by part 2 of [Laws of open and closed sets](#theorem-open-and-closed-set-laws).

*Part 3.* $[a, b]$ is closed by part 4 of Laws of open and closed sets, and each $t \in [a, b]$ has $|t| \le |a| + |b|$ ({term}`absolute value`).
:::
::::

## The extreme value theorem {topics}`Extreme value theorem, Continuous function; on a compact set, Minimizer; of a continuous function`

A continuous function on an open interval need not have a largest value: $t \mapsto t$ on $(0, 1)$ comes as close to $1$ as we like and never reaches it. On a closed and bounded set this cannot happen. The reason is that such a set is compact, by the [Heine–Borel theorem](#theorem-heine-borel), and that continuous functions preserve compactness.

(theorem-continuous-images-of-compact-sets)=
::::{prf:theorem} Continuous images of compact sets {topics}`Compact set; continuous image`
:enumerated: false

Let $K$ be a {term}`compact set` in $\mathbb R$ or in $\mathbb R^n$ with $n \ge 1$, and let $f : K \to Y$ be a {term}`continuous function`, where $Y$ is $\mathbb R$ or $\mathbb R^m$ with $m \ge 1$. Then the {term}`image` $f[K]$ is compact.

:::{prf:proof}
:enumerated: false
:class: dropdown

By the [Heine–Borel theorem](#theorem-heine-borel) it is enough that every {term}`sequence` $(y_k)$ of elements of $f[K]$ has a {term}`subsequence` that converges to an element of $f[K]$. By [Countable choice](#interface-countable-choice) there are $x_k \in K$ with $f(x_k) = y_k$. By the Heine–Borel theorem, a subsequence $(x_{k(j)})_j$ converges to some $x \in K$, and then $y_{k(j)} = f(x_{k(j)}) \to f(x)$ by part 4 of [Laws of continuity](#theorem-continuity-laws).
:::
::::

(theorem-extreme-value)=
::::{prf:theorem} Extreme value theorem
:enumerated: false

Let $S$ be a {term}`nonempty <Nonempty set>` {term}`subset` of $\mathbb R$, or of $\mathbb R^n$ with $n \ge 1$, that is a {term}`closed set` and a {term}`bounded set`. For every {term}`continuous function` $f : S \to \mathbb R$, some $x^* \in S$ has $f(x) \le f(x^*)$ for every $x \in S$, and some $x_* \in S$ has $f(x_*) \le f(x)$ for every $x \in S$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By the [Heine–Borel theorem](#theorem-heine-borel), $S$ is compact, so its {term}`image` $f[S]$ is compact by [Continuous images of compact sets](#theorem-continuous-images-of-compact-sets), and so $f[S]$ is a closed and bounded set of real numbers. Let $M := \sup f[S]$ ({term}`supremum`), which exists by [ℝ is complete](#interface-real-completeness). For every $k \in \mathbb N$, $M - 1/(k + 1)$ is not an {term}`upper bound` of $f[S]$, so [Countable choice](#interface-countable-choice) gives $y_k \in f[S]$ with $M - 1/(k + 1) < y_k \le M$. Then $y_k \to M$, by [Standard limits](#lemma-standard-limits) and parts 3 and 7 of [the limit laws](#theorem-limit-laws), so $M \in f[S]$ by part 2 of [Closed sets and limit points by sequences](#theorem-closed-sets-by-sequences). So $M = f(x^*)$ for some $x^* \in S$, and $f(x) \le M = f(x^*)$ for every $x \in S$.

The least value is the largest value of $-f$, which is continuous by part 2 of [Laws of continuity](#theorem-continuity-laws).
:::
::::

For example, on the unit circle $C := \{x \in \mathbb R^2 : x_1^2 + x_2^2 = 1\}$, which is closed by part 2 of [Sets given by inequalities](#lemma-open-and-closed-sets) and bounded because each of its points is at distance $1$ from $0$, the continuous function $x \mapsto x_1 x_2$ attains a largest value. That value is $\tfrac12$, at $x = (1/\sqrt 2, 1/\sqrt 2)$.

## The intermediate value theorem {topics}`Intermediate value theorem, Continuous function; on an interval`

The graph of a continuous function on an interval has no jumps. To get from one value to another, the function must pass through every value in between.

(theorem-intermediate-value)=
::::{prf:theorem} Intermediate value theorem
:enumerated: false

Let $f : I \to \mathbb R$ be a {term}`continuous function` on an {term}`interval` $I$. If $r < s$ are elements of $I$ and $c$ is a real number with $f(r) \le c \le f(s)$ or $f(s) \le c \le f(r)$, then some $t \in [r, s]$ has $f(t) = c$ ({term}`closed interval`). So the {term}`image` $f[I]$ is an interval.

:::{prf:proof}
:enumerated: false
:class: dropdown

Suppose $f(r) \le c \le f(s)$; the other case is this one for $-f$ and $-c$, by part 2 of [Laws of continuity](#theorem-continuity-laws). The set $T := \{t \in [r, s] : f(t) \le c\}$ contains $r$, so it is {term}`nonempty <Nonempty set>`, and it is {term}`bounded above` by $s$. Let $u$ be its {term}`supremum`, which exists by [ℝ is complete](#interface-real-completeness). Then $u \in [r, s]$, so $u \in I$. We show that $f(u) = c$.

*$f(u) \le c$.* For every $k \in \mathbb N$, $u - 1/(k + 1)$ is not an {term}`upper bound` of $T$, so [Countable choice](#interface-countable-choice) gives $t_k \in T$ with $u - 1/(k + 1) < t_k \le u$. By [Standard limits](#lemma-standard-limits) and [the limit laws](#theorem-limit-laws), $t_k \to u$. So $f(t_k) \to f(u)$ by part 4 of Laws of continuity, and $f(u) \le c$ by part 6 of the limit laws.

*$f(u) \ge c$.* If $u = s$, this is the assumption. Otherwise $u < s$, and the numbers $t_k := u + (s - u)/(k + 1)$ lie in $(u, s]$ and converge to $u$. They are not in $T$, so $f(t_k) > c$, and $f(u) \ge c$ in the same way.

For the last claim, a number between two elements $f(r)$ and $f(s)$ of $f[I]$ is a value of $f$, by the first claim.
:::
::::

For example, $f(t) := t^3 + t - 1$ has $f(0) = -1$ and $f(1) = 1$, so $t^3 + t = 1$ for some $t$ between $0$ and $1$. The theorem also gives roots of every order. The page [The real numbers](#page-real-numbers) built $\sqrt a$ by hand, and the same work need not be repeated for each exponent.

(theorem-roots)=
::::{prf:theorem} Roots exist {topics}`Power; roots`
:enumerated: false

For every {term}`natural number` $n \ge 1$ and every real number $a \ge 0$, exactly one real number $b \ge 0$ has $b^n = a$ ({term}`power`).

:::{prf:proof}
:enumerated: false
:class: dropdown

The function $f(t) := t^n$ on $[0, \infty)$ is a {term}`continuous function`, by parts 1 and 2 of [Laws of continuity](#theorem-continuity-laws) and induction on $n$. By the laws of [ℝ as an ordered field](#interface-real-ordered-field), $f(0) = 0 \le a \le 1 + a \le (1 + a)^n = f(1 + a)$. So $f(b) = a$ for some $b \in [0, 1 + a]$, by the [Intermediate value theorem](#theorem-intermediate-value). If $0 \le b < b'$, then $b^n < b'^n$, by induction on $n$, so no second $b$ has the property.
:::
::::

(def-nth-root)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-nth root
```
:::
::::

For example, $\sqrt[3]{8} = 2$, and $\sqrt[2]{a}$ is the {term}`square root` $\sqrt a$.

Finding the $b$ with $b^n = a$ undoes the function $t \mapsto t^n$. In general, a function that takes no value twice can be undone.

(def-inverse-function)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-inverse function
```
:::
::::

(def-strictly-increasing-function)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-strictly increasing function
```
:::
::::

A strictly increasing function takes no value twice. For example, $t \mapsto t^2$ on $[0, \infty)$ is strictly increasing with image $[0, \infty)$, and its inverse function is $\sqrt{\ }$. On all of $\mathbb R$ it is not strictly increasing, and it takes the value $1$ twice.

(theorem-continuous-inverse)=
::::{prf:theorem} Inverses of strictly increasing functions {topics}`Inverse function; of a strictly increasing function, Continuous function; inverse`
:enumerated: false

Let $I$ be an {term}`interval` and $f : I \to \mathbb R$ a {term}`continuous function` that is a {term}`strictly increasing function`. Then $J := f[I]$ is an interval, $f$ takes each element of $J$ as its value at exactly one element of $I$, and the {term}`inverse function` $f^{-1} : J \to I$ is strictly increasing and continuous ({term}`image`).

:::{prf:proof}
:enumerated: false
:class: dropdown

$J$ is an interval by the [Intermediate value theorem](#theorem-intermediate-value). If $s \neq t$, then $s < t$ or $t < s$, by the laws of [ℝ as an ordered field](#interface-real-ordered-field), and so $f(s) \neq f(t)$. Write $g := f^{-1}$. If $y < z$ in $J$, then $g(z) \le g(y)$ would give $z = f(g(z)) \le f(g(y)) = y$; so $g(y) < g(z)$.

*Continuity.* Let $y \in J$, $x := g(y)$ and $\varepsilon > 0$. If $x$ is not the largest element of $I$, some $s \in I$ has $x < s < x + \varepsilon$, since $I$ is an interval; let $\delta_1 := f(s) - y > 0$. For $z \in J$ with $z < y + \delta_1 = f(s)$, we have $g(z) < s < x + \varepsilon$. If $x$ is the largest element of $I$, then $g(z) \le x$ for every $z \in J$, and we let $\delta_1 := 1$. In the same way some $\delta_2 > 0$ has $g(z) > x - \varepsilon$ for every $z \in J$ with $z > y - \delta_2$. So $|g(z) - g(y)| < \varepsilon$ for every $z \in J$ with $|z - y| < \min(\delta_1, \delta_2)$ ({term}`minimum`).
:::
::::

So $a \mapsto \sqrt[n]{a}$ is a continuous function on $[0, \infty)$.

## Uniform continuity

In the definition of a continuous function, $\delta$ may depend on the point $x$ as well as on $\varepsilon$. For $t \mapsto t^2$ on $\mathbb R$ it has to: the larger $x$ is, the steeper the graph and the smaller $\delta$ must be. When one $\delta$ serves for every point, the function is uniformly continuous.

(def-uniformly-continuous-function)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-uniformly continuous function
```
:::
::::

For example, $t \mapsto 2t$ is uniformly continuous on $\mathbb R$, with $\delta := \varepsilon/2$. The function $t \mapsto t^2$ on $\mathbb R$ is not: for every $\delta > 0$, the numbers $x := 1/\delta$ and $y := x + \delta/2$ are within $\delta$ of each other, and $y^2 - x^2 = (y - x)(y + x) > \tfrac{\delta}{2} \cdot \tfrac{2}{\delta} = 1$.

(theorem-heine-cantor)=
::::{prf:theorem} Heine–Cantor theorem {topics}`Heine–Cantor theorem, Uniformly continuous function; on a compact set`
:enumerated: false

Let $K$ be a {term}`compact set` in $\mathbb R$ or in $\mathbb R^n$ with $n \ge 1$. Every {term}`continuous function` $f : K \to Y$ is a {term}`uniformly continuous function`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Suppose that $f$ is not uniformly continuous. Then some $\varepsilon > 0$ is such that for every $k \in \mathbb N$ some $x, y \in K$ have $d(x, y) < 1/(k + 1)$ and $d(f(x), f(y)) \ge \varepsilon$. [Countable choice](#interface-countable-choice) gives {term}`sequences <Sequence>` $(x_k)$ and $(y_k)$ of such elements. By the [Heine–Borel theorem](#theorem-heine-borel), a {term}`subsequence` $(x_{k(j)})_j$ converges to some $x \in K$. By [the triangle inequality for the distance](#theorem-triangle-inequality-for-distance) and part 1 of [Subsequences](#lemma-subsequences), $d(y_{k(j)}, x) \le d(y_{k(j)}, x_{k(j)}) + d(x_{k(j)}, x) < 1/(j + 1) + d(x_{k(j)}, x)$, so $y_{k(j)} \to x$ too, by [Standard limits](#lemma-standard-limits) and [the limit laws](#theorem-limit-laws). By part 4 of [Laws of continuity](#theorem-continuity-laws), $f(x_{k(j)}) \to f(x)$ and $f(y_{k(j)}) \to f(x)$. So $d(f(x_{k(j)}), f(y_{k(j)})) \le d(f(x_{k(j)}), f(x)) + d(f(x), f(y_{k(j)}))$ is less than $\varepsilon$ from some $j$ on, a contradiction.
:::
::::

So a continuous function on a closed interval $[a, b]$ is uniformly continuous. The page [The Riemann integral](#page-riemann-integral) uses this to show that every such function has an integral.
