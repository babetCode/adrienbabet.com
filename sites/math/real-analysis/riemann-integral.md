---
title: The Riemann integral
subtitle: The area under a graph, the functions that have one, and the fundamental theorem of calculus
label: page-riemann-integral
# subject: Real analysis
description: "The Riemann integral by lower and upper sums: continuous and monotone functions are integrable, the laws of the integral, Riemann sums, the fundamental theorem of calculus, substitution and integration by parts."
---

How far does a car travel if we know its velocity at every moment? At a constant velocity, the distance is velocity times time, the area of a rectangle. When the velocity changes, we can cut the time into short pieces, treat the velocity as nearly constant on each, and add up the rectangles. The integral is the number that these sums approach, and it is the area under the graph of the velocity.

This page defines the integral by trapping it between sums that are too small and sums that are too large. The [fundamental theorem of calculus](#theorem-fundamental-theorem-of-calculus-for-the-riemann-integral) then connects integrals to derivatives: the total change of a quantity is the integral of its rate of change. As before, a law of the ordered field $\mathbb R$ is cited as [ℝ is an ordered field](#interface-real-ordered-field).

## Lower and upper sums

(def-partition-of-an-interval)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-partition of an interval
```
:::
::::

For example, for every $n \ge 1$ the points $t_i := a + i(b - a)/n$ cut $[a, b]$ into $n$ parts of equal length.

On each part we replace the function by a constant that is too small, for a lower estimate of the area, or by one that is too large, for an upper estimate.

(def-lower-sum)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-lower sum
```
:::
::::

(def-upper-sum)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-upper sum
```
:::
::::

For example, for $f(t) := t$ on $[0, 1]$ and the partition into two equal parts, the lower sum is $0 \cdot \tfrac12 + \tfrac12 \cdot \tfrac12 = \tfrac14$ and the upper sum is $\tfrac12 \cdot \tfrac12 + 1 \cdot \tfrac12 = \tfrac34$. The triangle under the graph has area $\tfrac12$.

(lemma-lower-and-upper-sums)=
::::{prf:lemma} Comparing lower and upper sums
:enumerated: false

Let $f : [a, b] \to \mathbb R$ be a function whose {term}`image` is a {term}`bounded set`, with $a < b$, and let $P$ and $Q$ be {term}`partitions <Partition of an interval>` of $[a, b]$ ({term}`lower sum`, {term}`upper sum`).

1. $L(f, P) \le U(f, P)$. If every point of $P$ is a point of $Q$, then $L(f, P) \le L(f, Q)$ and $U(f, Q) \le U(f, P)$.
2. $L(f, P) \le U(f, Q)$. So the {term}`supremum` of the lower sums and the {term}`infimum` of the upper sums exist, and the first is at most the second.
3. The two are equal exactly when for every $\varepsilon > 0$ some partition $P$ has $U(f, P) - L(f, P) < \varepsilon$. Then their common value is the only real number that lies between $L(f, P)$ and $U(f, P)$ for every $P$.

:::{prf:proof}
:enumerated: false
:class: dropdown

The inequalities use the laws of [ℝ as an ordered field](#interface-real-ordered-field).

*Part 1.* On each part, the infimum of the values is at most their supremum. For the second claim, it is enough to add one point $s$ to $P$, with $t_{i - 1} < s < t_i$, since $Q$ arises from $P$ by adding finitely many points one at a time. The infima over $[t_{i - 1}, s]$ and $[s, t_i]$ are at least $m_i$, because these are smaller sets, so the lower sum does not decrease: $m_i (t_i - t_{i - 1}) = m_i (s - t_{i - 1}) + m_i (t_i - s)$. Upper sums are treated in the same way.

*Part 2.* Let $R$ be the partition whose points are those of $P$ and those of $Q$. By part 1, $L(f, P) \le L(f, R) \le U(f, R) \le U(f, Q)$. So the lower sums are {term}`bounded above` by each upper sum, and by [ℝ is complete](#interface-real-completeness) and [Suprema and infima exist](#lemma-suprema-and-infima) the supremum $s$ of the lower sums and the infimum $u$ of the upper sums exist. Each upper sum is an {term}`upper bound` of the lower sums, so $s$ is at most each upper sum, and $s \le u$.

*Part 3.* If $U(f, P) - L(f, P) < \varepsilon$, then $0 \le u - s \le U(f, P) - L(f, P) < \varepsilon$, and if this holds for every $\varepsilon > 0$, then $u = s$. Conversely, if $u = s$, some $P$ has $L(f, P) > s - \varepsilon/2$ and some $Q$ has $U(f, Q) < s + \varepsilon/2$, and the partition $R$ of part 2 has $U(f, R) - L(f, R) < \varepsilon$. In that case a number that lies between $L(f, P)$ and $U(f, P)$ for every $P$ is at least $s$ and at most $u$, so it is $s$.
:::
::::

(def-riemann-integrable-function)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-riemann integrable function
```
:::
::::

(def-riemann-integral)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-riemann integral
```
:::
::::

For example, a constant function $c$ has every lower and every upper sum equal to $c(b - a)$, so $\int_a^b c \, dt = c(b - a)$. Not every bounded function has an integral. Let $f$ be $1$ at the rational numbers of $[0, 1]$ and $0$ at the others. Every part of every partition contains numbers of both kinds, by [The rationals are dense](#theorem-rationals-dense) and [ℝ is uncountable](#theorem-reals-uncountable), so every lower sum is $0$ and every upper sum is $1$. The integral of the [Measure and integration](#page-measure-and-integration) chapter covers functions like this one too.

## Functions with an integral

(theorem-riemann-integrable-functions)=
::::{prf:theorem} Continuous and monotone functions are integrable {topics}`Riemann integrable function; continuous functions, Riemann integrable function; monotone functions, Riemann sum`
:enumerated: false

Let $a < b$ be real numbers and $f : [a, b] \to \mathbb R$ a function.

1. If $f$ is a {term}`continuous function`, then it is a {term}`Riemann integrable function`.
2. If $f(s) \le f(t)$ whenever $s \le t$, or $f(s) \ge f(t)$ whenever $s \le t$, then $f$ is Riemann integrable.
3. *Riemann sums.* If $f$ is continuous, then for every $\varepsilon > 0$ some $\delta > 0$ is such that every {term}`partition <Partition of an interval>` $(t_0, \ldots, t_n)$ of $[a, b]$ whose parts are shorter than $\delta$, and all $s_i \in [t_{i - 1}, t_i]$, have $\big| \sum_{i = 1}^n f(s_i) (t_i - t_{i - 1}) - \int_a^b f(t) \, dt \big| < \varepsilon$ ({term}`Riemann integral`, {term}`finite sum`).

:::{prf:proof}
:enumerated: false
:class: dropdown

We use part 3 of [Comparing lower and upper sums](#lemma-lower-and-upper-sums) and the laws of [ℝ as an ordered field](#interface-real-ordered-field). Let $\varepsilon > 0$.

*Part 1.* The interval $[a, b]$ is closed and bounded, by part 3 of [Sets given by inequalities](#lemma-open-and-closed-sets), so it is compact by the [Heine–Borel theorem](#theorem-heine-borel), and $f$ has a bounded image, by the [Extreme value theorem](#theorem-extreme-value). By the [Heine–Cantor theorem](#theorem-heine-cantor), some $\delta > 0$ has $|f(s) - f(t)| < \varepsilon/(2(b - a))$ for all $s, t \in [a, b]$ with $|s - t| < \delta$ ({term}`uniformly continuous function`). For a partition $P$ whose parts are shorter than $\delta$, the {term}`supremum` and the {term}`infimum` of the values on one part differ by at most $\varepsilon/(2(b - a))$. So $U(f, P) - L(f, P) \le \varepsilon/2 < \varepsilon$ ({term}`upper sum`, {term}`lower sum`). Such partitions exist, by [the Archimedean property](#theorem-archimedean-property): take parts of equal length $(b - a)/n$ with $n$ large.

*Part 2.* All values lie between $f(a)$ and $f(b)$. For the partition $P$ into $n$ equal parts, the supremum and the infimum on a part are the values at its ends, so $U(f, P) - L(f, P) = \frac{b - a}{n} \sum_{i = 1}^n |f(t_i) - f(t_{i - 1})| = \frac{b - a}{n} |f(b) - f(a)|$, which is less than $\varepsilon$ for large $n$.

*Part 3.* For the $\delta$ and $P$ of part 1, the sum and the integral both lie between $L(f, P)$ and $U(f, P)$, whose difference is less than $\varepsilon$.
:::
::::

(theorem-riemann-integral-laws)=
::::{prf:theorem} Laws of the Riemann integral {topics}`Riemann integral; laws, Triangle inequality; for integrals`
:enumerated: false

Let $f, g : [a, b] \to \mathbb R$ be {term}`Riemann integrable functions <Riemann integrable function>` with $a < b$, and let $c$ be a real number ({term}`Riemann integral`).

1. $f + g$ and $c f$ are Riemann integrable, with $\int_a^b (f + g) = \int_a^b f + \int_a^b g$ and $\int_a^b c f = c \int_a^b f$.
2. If $f(t) \le g(t)$ for every $t \in [a, b]$, then $\int_a^b f \le \int_a^b g$.
3. $|f|$ and $f g$ are Riemann integrable, and $\big| \int_a^b f \big| \le \int_a^b |f|$ ({term}`absolute value`).
4. Let $a < m < b$. A function on $[a, b]$ is Riemann integrable exactly when its restrictions to $[a, m]$ and $[m, b]$ are, and then $\int_a^b f = \int_a^m f + \int_m^b f$. So $\int_p^r f = \int_p^q f + \int_q^r f$ for all $p, q, r \in [a, b]$, in whichever order they lie.

:::{prf:proof}
:enumerated: false
:class: dropdown

For $\varepsilon > 0$ we use part 3 of [Comparing lower and upper sums](#lemma-lower-and-upper-sums), and by part 1 of it we may use one {term}`partition <Partition of an interval>` $P$ for several functions at once ({term}`lower sum`, {term}`upper sum`). The estimates use the laws of [ℝ as an ordered field](#interface-real-ordered-field) and the [laws of finite sums](#interface-finite-sum-laws).

*Part 1.* On each part of $P$, the {term}`supremum` of $f + g$ is at most the sum of the suprema, and the {term}`infimum` is at least the sum of the infima. So $L(f, P) + L(g, P) \le L(f + g, P) \le U(f + g, P) \le U(f, P) + U(g, P)$. If $P$ is such that the differences for $f$ and $g$ are below $\varepsilon/2$, the outer two numbers differ by less than $\varepsilon$, so $f + g$ is integrable, and its integral and $\int_a^b f + \int_a^b g$ both lie between them, for every such $\varepsilon$. For $c \ge 0$, lower and upper sums are multiplied by $c$. For $c = -1$, $L(-f, P) = -U(f, P)$ and $U(-f, P) = -L(f, P)$. Every other $c$ combines the two.

*Part 2.* $L(f, P) \le L(g, P)$ for every $P$, so the suprema compare in the same way.

*Part 3.* The difference between the supremum and the infimum of a function on a set is the supremum of the differences $|f(s) - f(t)|$ for $s$ and $t$ in the set. Since $\big||f(s)| - |f(t)|\big| \le |f(s) - f(t)|$, we get $U(|f|, P) - L(|f|, P) \le U(f, P) - L(f, P)$. If $B$ bounds $|f|$ and $|g|$, then $|f(s) g(s) - f(t) g(t)| \le B |f(s) - f(t)| + B |g(s) - g(t)|$, so the difference for $f g$ is at most $B$ times the sum of those for $f$ and $g$. The inequality follows from $-|f| \le f \le |f|$ by parts 1 and 2.

*Part 4.* A partition of $[a, b]$ that has $m$ among its points is made of a partition of $[a, m]$ and one of $[m, b]$, and its lower and upper sums are the sums of theirs. Adding $m$ to a partition brings its lower and upper sums closer together, by part 1 of Comparing lower and upper sums. So the differences can be made small on $[a, b]$ exactly when they can on both pieces, and the integrals add up. For other orders of $p$, $q$ and $r$, the last claim follows from the case $p < q < r$, since exchanging the ends of an integral changes its sign.
:::
::::

## The fundamental theorem {topics}`Fundamental theorem of calculus, Riemann integral; and derivatives, Derivative; of an integral`

If $F(x)$ is the area under the graph of $f$ from $a$ to $x$, then moving $x$ a little to the right adds a thin strip of height about $f(x)$. So the area grows at the rate $f(x)$. This is the first part of the theorem below. The second part turns it into a method for computing integrals.

(theorem-fundamental-theorem-of-calculus-for-the-riemann-integral)=
::::{prf:theorem} Fundamental theorem of calculus for the Riemann integral
:enumerated: false

1. Let $f : [a, b] \to \mathbb R$ be a {term}`Riemann integrable function`, and let $F(x) := \int_a^x f(t) \, dt$ for $x \in [a, b]$ ({term}`Riemann integral`). Then $F$ is a {term}`continuous function`, and at every $x$ at which $f$ is continuous, $F$ is differentiable with $F'(x) = f(x)$ ({term}`differentiable function`, {term}`derivative`).
2. Let $F : [a, b] \to \mathbb R$ be a differentiable function whose derivative $F'$ is Riemann integrable. Then $\int_a^b F'(t) \, dt = F(b) - F(a)$.
3. Let $f : I \to \mathbb R$ be a continuous function on an {term}`interval` $I$ with more than one element, and let $c \in I$. Then $F(x) := \int_c^x f(t) \, dt$ is differentiable on $I$, with $F' = f$.

:::{prf:proof}
:enumerated: false
:class: dropdown

The estimates use the laws of [ℝ as an ordered field](#interface-real-ordered-field).

*Part 1.* By part 4 of [Laws of the Riemann integral](#theorem-riemann-integral-laws), $F(y) - F(x) = \int_x^y f$ for $x, y \in [a, b]$. If $B$ bounds $|f|$, then $|F(y) - F(x)| \le B |y - x|$ by parts 2 and 3 of the same laws, so $F$ is continuous. Let $f$ be continuous at $x$, let $\varepsilon > 0$, and take $\delta > 0$ with $|f(t) - f(x)| < \varepsilon/2$ for $t \in [a, b]$ with $|t - x| < \delta$. For $0 < |h| < \delta$ with $x + h \in [a, b]$,

$$\Big| \frac{F(x + h) - F(x)}{h} - f(x) \Big| = \frac{1}{|h|} \, \Big| \int_x^{x + h} (f(t) - f(x)) \, dt \Big| \le \frac{1}{|h|} \cdot \frac{\varepsilon}{2} \, |h| < \varepsilon.$$

*Part 2.* Let $(t_0, \ldots, t_n)$ be a {term}`partition <Partition of an interval>` $P$ of $[a, b]$. By the [Mean value theorem](#theorem-mean-value), each $i$ has some $\xi_i \in (t_{i - 1}, t_i)$ with $F(t_i) - F(t_{i - 1}) = F'(\xi_i)(t_i - t_{i - 1})$. The sum of the left sides over $i$ is $F(b) - F(a)$, and the sum of the right sides lies between $L(F', P)$ and $U(F', P)$ ({term}`lower sum`, {term}`upper sum`). So $F(b) - F(a)$ lies between them for every $P$, and by part 3 of [Comparing lower and upper sums](#lemma-lower-and-upper-sums) it is the integral of $F'$.

*Part 3.* Let $x \in I$. Take $a < b$ in $I$ with $c, x \in [a, b]$, with $a < x$ unless $x$ is the least element of $I$, and $x < b$ unless $x$ is the largest. For $y \in [a, b]$, $F(y) = \int_a^y f - \int_a^c f$ by part 4 of the laws, where $f$ is integrable on $[a, b]$ by part 1 of [Continuous and monotone functions are integrable](#theorem-riemann-integrable-functions). So by part 1, the restriction of $F$ to $[a, b]$ has derivative $f(x)$ at $x$. All elements of $I$ near $x$ are in $[a, b]$, so $F$ has the same derivative, by part 7 of [Rules of differentiation](#theorem-differentiation-rules).
:::
::::

For example, $t^3/3$ has derivative $t^2$, so $\int_0^1 t^2 \, dt = \tfrac13$ by part 2. A function whose derivative is $f$ is called an *antiderivative* of $f$. By part 3 every continuous function on an interval has one, and by part 1 of [Consequences of the mean value theorem](#lemma-consequences-of-mean-value) every two of them differ by a constant.

Read backwards, the chain rule and the product rule become rules for integrals.

(theorem-substitution-and-parts)=
::::{prf:theorem} Substitution and integration by parts {topics}`Integration by substitution, Integration by parts`
:enumerated: false

1. *Substitution.* Let $f : J \to \mathbb R$ be a {term}`continuous function` on an {term}`interval` $J$, let $p < q$, and let $\varphi : [p, q] \to J$ be a {term}`differentiable function` whose {term}`derivative` is continuous. Then $\int_p^q f(\varphi(t)) \, \varphi'(t) \, dt = \int_{\varphi(p)}^{\varphi(q)} f(u) \, du$ ({term}`Riemann integral`).
2. *Integration by parts.* Let $f, g : [a, b] \to \mathbb R$ be differentiable functions with continuous derivatives, $a < b$. Then $\int_a^b f(t) g'(t) \, dt = f(b) g(b) - f(a) g(a) - \int_a^b f'(t) g(t) \, dt$.

:::{prf:proof}
:enumerated: false
:class: dropdown

All the integrands are continuous, by [Laws of continuity](#theorem-continuity-laws) and part 4 of [Rules of differentiation](#theorem-differentiation-rules), so they are Riemann integrable by part 1 of [Continuous and monotone functions are integrable](#theorem-riemann-integrable-functions).

*Part 1.* If $J$ has only one element, then $\varphi$ is constant and both sides are $0$. Otherwise let $F(u) := \int_{\varphi(p)}^u f$ for $u \in J$, so that $F' = f$ by part 3 of the [Fundamental theorem of calculus for the Riemann integral](#theorem-fundamental-theorem-of-calculus-for-the-riemann-integral). By the chain rule, part 3 of Rules of differentiation, $t \mapsto F(\varphi(t))$ has the derivative $f(\varphi(t)) \, \varphi'(t)$. So by part 2 of the Fundamental theorem, the left side is $F(\varphi(q)) - F(\varphi(p))$, which is the right side.

*Part 2.* By part 2 of Rules of differentiation, $(f g)' = f' g + f g'$. So by part 2 of the Fundamental theorem, $f(b) g(b) - f(a) g(a) = \int_a^b (f' g + f g')$, and part 1 of [Laws of the Riemann integral](#theorem-riemann-integral-laws) splits the integral.
:::
::::

For example, with $\varphi(t) := t^2$ and $f(u) := \sqrt{1 + u}$, $\int_0^1 2t \sqrt{1 + t^2} \, dt = \int_0^1 \sqrt{1 + u} \, du$.
