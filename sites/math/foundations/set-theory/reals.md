---
title: "ℝ"
subtitle: The real numbers as Dedekind cuts of rational numbers
label: page-set-theory-real-numbers
# subject: Set theory
description: "The real numbers in ZFC, as Dedekind cuts: sets of rational numbers that record which rationals lie below a real number. This page builds the operations on cuts, proves that they make an ordered field, and proves that every nonempty set of cuts that is bounded above has a least upper bound, its union."
---

The rational numbers have gaps: the rational numbers $p$ with $p < 0$ or $p^2 < 2$ have no least upper bound in $\mathbb Q$. A Dedekind cut fills each gap by recording which rational numbers lie below it, and ZFC makes the real numbers these cuts. This page builds the operations on cuts, proves that they make an ordered field, and proves that every nonempty set of cuts that is bounded above has a least upper bound: its union. The construction follows Rudin's *Principles of Mathematical Analysis*, chapter 1. It proves the items [ℝ is an ordered field](#interface-real-ordered-field) and [ℝ is complete](#interface-real-completeness) of the [interface](#page-foundations).

## Cuts

(set-theory-def-dedekind-cut)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-dedekind cut in zfc
```
:::
::::

A cut can be pictured as the set of the rational numbers below a real number. The real numbers are the cuts, ordered by inclusion.

(set-theory-def-real-number)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real number in zfc
```
:::
::::

(set-theory-def-real-number-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real number order in zfc
```
:::
::::

We write $\le$ for the non-strict order of this order. Then $\alpha \le \beta$ if and only if $\alpha \subseteq \beta$, by the definitions of $<$ and of {term}`equality <Equality in ZFC>`. Every element of a cut lies below every rational number outside it.

(set-theory-lemma-cuts-below-complements)=
::::{prf:lemma} Cuts lie below their complements {topics}`Dedekind cut in ZFC; laws`
:enumerated: false

For every cut $\alpha$, every $p \in \alpha$ and every $r \in \mathbb Q$ with $r \notin \alpha$: $p < r$ ({term}`Dedekind cut <Dedekind cut in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By totality in [ℚ is an ordered field](#set-theory-theorem-rationals-ordered-field), $r < p$, $r = p$ or $p < r$. If $r < p$, then $r \in \alpha$, since $\alpha$ contains every rational number below one of its elements. If $r = p$, then $r \in \alpha$ by the [Equality laws in ZFC](#set-theory-theorem-equality-laws). Both contradict $r \notin \alpha$, so $p < r$.
:::
::::

The zero and the one of $\mathbb R$ are the cuts of $0$ and $1$.

(set-theory-def-real-number-zero)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real number zero in zfc
```
:::
::::

(set-theory-def-real-number-one)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real number one in zfc
```
:::
::::

(set-theory-lemma-zero-and-one-are-cuts)=
::::{prf:lemma} Zero and one are cuts {topics}`Dedekind cut in ZFC; zero and one`
:enumerated: false

$0^* \in \mathbb R$ and $1^* \in \mathbb R$ ({term}`zero <Real number zero in ZFC>`, {term}`one <Real number one in ZFC>`, {term}`real number <Real number in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step uses [ℚ is an ordered field](#set-theory-theorem-rationals-ordered-field). $-1 \in 0^*$ and $0 \notin 0^*$; if $q < p < 0$, then $q < 0$; and if $p < 0$, then $p < p/2 < 0$. So $0^*$ is a cut. In the same way, $0 \in 1^*$, $1 \notin 1^*$, every rational number below an element of $1^*$ is below $1$, and if $p < 1$, then $p < (p + 1)/2 < 1$. So $1^*$ is a cut.
:::
::::

The sum, the negative and the product of cuts are cuts, by the next three lemmas. Their proofs use the field laws of $\mathbb Q$.

(set-theory-lemma-sums-of-cuts)=
::::{prf:lemma} Sums of cuts {topics}`Dedekind cut in ZFC; sums`
:enumerated: false

For all cuts $\alpha$ and $\beta$, the set $\{r \in \mathbb Q : r = p + q \text{ for some } p \in \alpha \text{ and some } q \in \beta\}$ is a cut ({term}`Dedekind cut <Dedekind cut in ZFC>`, {term}`addition on ℚ <Rational number addition in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step uses [ℚ is an ordered field](#set-theory-theorem-rationals-ordered-field) and the [Equality laws in ZFC](#set-theory-theorem-equality-laws). Call the set $\gamma$. It is nonempty, since $\alpha$ and $\beta$ are. Take $r \notin \alpha$ and $s \notin \beta$. Every $p \in \alpha$ and $q \in \beta$ have $p < r$ and $q < s$ by [Cuts lie below their complements](#set-theory-lemma-cuts-below-complements), so $p + q < r + s$, and $r + s \notin \gamma$. If $t < p + q$ with $p \in \alpha$ and $q \in \beta$, then $t - q < p$, so $t - q \in \alpha$, and $t = (t - q) + q \in \gamma$. Finally, for $p + q$ with $p \in \alpha$ and $q \in \beta$, some $p' \in \alpha$ has $p < p'$, and $p + q < p' + q \in \gamma$.
:::
::::

(set-theory-def-real-number-addition)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real number addition in zfc
```
:::
::::

(set-theory-lemma-negatives-of-cuts)=
::::{prf:lemma} Negatives of cuts {topics}`Dedekind cut in ZFC; negatives`
:enumerated: false

For every cut $\alpha$, the set $\{p \in \mathbb Q : -p - r \notin \alpha \text{ for some } r \in \mathbb Q \text{ with } 0 < r\}$ is a cut, and if $\alpha \le 0^*$, then it contains $0^*$ ({term}`Dedekind cut <Dedekind cut in ZFC>`, {term}`zero <Real number zero in ZFC>`, {term}`negation on ℚ <Rational number negation in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step uses [ℚ is an ordered field](#set-theory-theorem-rationals-ordered-field) and the [Equality laws in ZFC](#set-theory-theorem-equality-laws). Call the set $\delta$. Take $s \notin \alpha$. Then $-(-s - 1) - 1 = s \notin \alpha$, so $-s - 1 \in \delta$. Take $q \in \alpha$. For every $r > 0$, $-(-q) - r = q - r < q$, so $q - r \in \alpha$, and $-q \notin \delta$. If $p \in \delta$, with $-p - r \notin \alpha$, and $t < p$, then $-p - r < -t - r$, so $-t - r \notin \alpha$, and $t \in \delta$. For $p \in \delta$ with $-p - r \notin \alpha$, let $t := p + r/2$. Then $-t - r/2 = -p - r \notin \alpha$, so $t \in \delta$, and $p < t$. So $\delta$ is a cut.

If $\alpha \le 0^*$, then $\alpha \subseteq 0^*$, so no rational number $\ge 0$ is in $\alpha$. For $p < 0$, take $r := -p/2 > 0$: then $-p - r = -p/2 > 0$, which is not in $\alpha$, so $p \in \delta$. So $0^* \subseteq \delta$.
:::
::::

(set-theory-def-real-number-negation)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real number negation in zfc
```
:::
::::

So, by [Negatives of cuts](#set-theory-lemma-negatives-of-cuts), $0^* \le -\alpha$ for every cut $\alpha \le 0^*$.

(set-theory-lemma-products-of-cuts)=
::::{prf:lemma} Products of cuts {topics}`Dedekind cut in ZFC; products`
:enumerated: false

For all cuts $\alpha$ and $\beta$ with $0^* \le \alpha$ and $0^* \le \beta$, the set $0^* \cup \{pq : p \in \alpha, q \in \beta, 0 \le p, 0 \le q\}$ is a cut ({term}`Dedekind cut <Dedekind cut in ZFC>`, {term}`zero <Real number zero in ZFC>`, {term}`order <Real number order in ZFC>`, {term}`multiplication on ℚ <Rational number multiplication in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step uses [ℚ is an ordered field](#set-theory-theorem-rationals-ordered-field) and the [Equality laws in ZFC](#set-theory-theorem-equality-laws). Call the set $\gamma$. It contains $0^*$, so it is nonempty. Take $r \notin \alpha$ and $s \notin \beta$. Then $0 \le r$, since every element of $0^* \subseteq \alpha$ is below $r$ by [Cuts lie below their complements](#set-theory-lemma-cuts-below-complements), and likewise $0 \le s$. For $p \in \alpha$ and $q \in \beta$ with $0 \le p$ and $0 \le q$: $p < r$, so $0 < r$, and $q < s$, so $pq \le rq < rs$. So $rs \notin \gamma$, since $rs \ge 0$ also keeps it out of $0^*$.

Let $t < x \in \gamma$. If $t < 0$, then $t \in 0^*$. Otherwise $0 \le t < x$, so $x \notin 0^*$, and $x = pq$ with $p \in \alpha$, $q \in \beta$, $0 \le p$ and $0 \le q$. Since $0 \le t < pq$, $q > 0$, and $t = (t/q) \cdot q$ with $0 \le t/q < p$, so $t/q \in \alpha$ and $t \in \gamma$.

Let $x \in \gamma$. If $x < 0$, then $x < x/2 \in 0^*$. Otherwise $x = pq$ as above, and some $p' > p$ in $\alpha$ and $q' > q$ in $\beta$ exist. Then $p' > 0$, so $pq \le p'q < p'q'$, and $p'q' \in \gamma$.
:::
::::

(set-theory-def-real-number-multiplication)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real number multiplication in zfc
```
:::
::::

So $\alpha + \beta$ is a cut by [Sums of cuts](#set-theory-lemma-sums-of-cuts), $-\alpha$ by [Negatives of cuts](#set-theory-lemma-negatives-of-cuts), and $\alpha \cdot \beta$ by [Products of cuts](#set-theory-lemma-products-of-cuts): for $\alpha < 0^*$, the cut $-\alpha$ is $\ge 0^*$ by Negatives of cuts, so the products for the other signs are products of cuts $\ge 0^*$ and their negatives.

## ℝ is an ordered field

(set-theory-theorem-reals-ordered-field)=
::::{prf:theorem} ℝ is an ordered field {topics}`Real number; ordered field, Ordered field; the real numbers`
:enumerated: false

$\mathbb R$, with zero $0^*$, one $1^*$ and the operations and order above, is an ordered integral domain in which every $\alpha \neq 0^*$ has an inverse ({term}`real number <Real number in ZFC>`, {term}`addition <Real number addition in ZFC>`, {term}`negation <Real number negation in ZFC>`, {term}`multiplication <Real number multiplication in ZFC>`, {term}`order <Real number order in ZFC>`, {term}`ordered integral domain <Ordered integral domain in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

The operations give cuts by [Sums of cuts](#set-theory-lemma-sums-of-cuts), [Negatives of cuts](#set-theory-lemma-negatives-of-cuts) and [Products of cuts](#set-theory-lemma-products-of-cuts), and $0^*$ and $1^*$ are cuts by [Zero and one are cuts](#set-theory-lemma-zero-and-one-are-cuts). Every step uses [ℚ is an ordered field](#set-theory-theorem-rationals-ordered-field) and the [Equality laws in ZFC](#set-theory-theorem-equality-laws). Two cuts are equal when each is a subset of the other, and if $p \in \alpha$ and $r \notin \alpha$, then $p < r$ by [Cuts lie below their complements](#set-theory-lemma-cuts-below-complements).

*Step 1: $<$ is a strict total order.* $\alpha \subseteq \alpha$ but $\alpha = \alpha$, so $\alpha < \alpha$ is false. If $\alpha \subsetneq \beta \subsetneq \gamma$, then $\alpha \subseteq \gamma$, and $\alpha \neq \gamma$, since $\alpha = \gamma$ would give $\beta \subseteq \alpha$, so $\alpha = \beta$. For totality, if $\alpha \not\subseteq \beta$, take $p \in \alpha \setminus \beta$. Every $q \in \beta$ has $q < p$, so $q \in \alpha$. So $\beta \subseteq \alpha$ and $\beta \neq \alpha$, which is $\beta < \alpha$. Otherwise $\alpha \subseteq \beta$, which is $\alpha < \beta$ or $\alpha = \beta$.

*Step 2: no cut is closed under adding a positive number.* For every cut $\alpha$, every $a \in \alpha$ and every rational $w > 0$, some $p \in \alpha$ with $p \ge a$ has $p + w \notin \alpha$. Otherwise the set of the $n \in \mathbb N$ with $a + n \cdot w \in \alpha$ would contain $0$ and contain $n + 1$ whenever it contains $n$, since $a + (n + 1) \cdot w = (a + n \cdot w) + w$ by part 2 of [ℤ is an ordered integral domain](#set-theory-theorem-integers-ordered-integral-domain). By [Induction](#set-theory-theorem-induction), it would be $\mathbb N$. But for some $s \notin \alpha$, the [Archimedean property of ℚ](#set-theory-lemma-rationals-archimedean) gives an $n$ with $s - a < n \cdot w$, so $a + n \cdot w > s$ is not in $\alpha$.

*Step 3: addition.* $\alpha + \beta = \beta + \alpha$ and $(\alpha + \beta) + \gamma = \alpha + (\beta + \gamma)$, because $+$ on $\mathbb Q$ is commutative and associative.

- *$\alpha + 0^* = \alpha$.* If $p \in \alpha$ and $q < 0$, then $p + q < p$, so $p + q \in \alpha$. If $p \in \alpha$, take $p' \in \alpha$ with $p < p'$; then $p = p' + (p - p')$ with $p - p' \in 0^*$.
- *$\alpha + (-\alpha) = 0^*$.* Let $p \in \alpha$ and $q \in -\alpha$, with $-q - r \notin \alpha$ for some $r > 0$. Then $p < -q - r$, so $p + q < -r < 0$. Conversely, let $v < 0$ and $w := -v/2$. Step 2 gives $p \in \alpha$ with $p + w \notin \alpha$. Let $q := -p - 2w$. Then $-q - w = p + w \notin \alpha$, so $q \in -\alpha$, and $p + q = -2w = v$.
- *$\alpha < \beta$ implies $\alpha + \gamma < \beta + \gamma$.* $\alpha \subseteq \beta$ gives $\alpha + \gamma \subseteq \beta + \gamma$. If they were equal, adding $-\gamma$ to both would give $\alpha = \beta$, by the laws above.

So $\mathbb R$ with $0^*$, $+$ and $-$ satisfies the laws of addition of a commutative ring. As in every such structure, $-\alpha$ is the only $\beta$ with $\alpha + \beta = 0^*$, so $-(-\alpha) = \alpha$, and $\alpha < 0^*$ if and only if $0^* < -\alpha$, by adding $-\alpha$.

*Step 4: multiplication of cuts $\ge 0^*$.* Let $\alpha, \beta, \gamma \ge 0^*$. A nonnegative element of $\alpha \cdot \beta$ is $pq$ with $p \in \alpha$, $q \in \beta$, $0 \le p$ and $0 \le q$, since $0^*$ has only negative elements. So commutativity and associativity of $\cdot$ on $\mathbb Q$ give $\alpha \cdot \beta = \beta \cdot \alpha$ and $(\alpha \cdot \beta) \cdot \gamma = \alpha \cdot (\beta \cdot \gamma)$, the nonnegative elements of both sides of the latter being the $pqr$. Also $0^* \cdot \alpha = 0^*$, since $0^*$ has no element $\ge 0$.

- *$1^* \cdot \alpha = \alpha$.* For $0 \le q < 1$ and $0 \le p \in \alpha$, $qp \le p$, so $qp \in \alpha$. Conversely, let $p \in \alpha$ with $p \ge 0$, take $p' \in \alpha$ with $p < p'$, and let $q := p/p'$. Then $0 \le q < 1$ and $p = q p'$.
- *$\alpha \cdot (\beta + \gamma) = \alpha \cdot \beta + \alpha \cdot \gamma$.* Multiplying by $\alpha$ preserves $\subseteq$, by the definition, and $\gamma \subseteq \beta + \gamma$, since $\beta \ge 0^*$ and $\gamma = 0^* + \gamma$. Let $x = ps$ with $0 \le p \in \alpha$ and $0 \le s = q + r$, $q \in \beta$, $r \in \gamma$. If $q, r \ge 0$, then $x = pq + pr$. If $q < 0$, then $x \le pr$; take $y \in \alpha \cdot \gamma$ with $pr < y$; then $x = (x - y) + y$ with $x - y < 0$, so $x - y \in \alpha \cdot \beta$. The case $r < 0$ is the same. The negative elements of $\alpha \cdot (\beta + \gamma)$ are in $0^* = 0^* + 0^* \subseteq \alpha \cdot \beta + \alpha \cdot \gamma$. Conversely, let $u \in \alpha \cdot \beta$ and $v \in \alpha \cdot \gamma$. If $u = pq$ and $v = p'r$ with $p, p', q, r \ge 0$, let $P$ be the larger of $p$ and $p'$, which is in $\alpha$; then $u + v \le P(q + r) \in \alpha \cdot (\beta + \gamma)$. If $u < 0$, then $u + v < v \in \alpha \cdot \gamma \subseteq \alpha \cdot (\beta + \gamma)$, and the case $v < 0$ is the same.
- *Inverses.* Let $0^* < \alpha$, so $0 \in \alpha$, and some $a \in \alpha$ has $a > 0$. Let $\beta$ be the set of the rational numbers $q \le 0$ together with the $q > 0$ such that $1/(qr) \notin \alpha$ for some rational $r > 1$. Then $\beta$ is a cut, in the same way as for $-\alpha$ in [Negatives of cuts](#set-theory-lemma-negatives-of-cuts): $1/a \notin \beta$, since $a/r < a$ for every $r > 1$; for $s \notin \alpha$, $1/(2s) \in \beta$; if $0 < q' < q \in \beta$, then $1/(q'r) > 1/(qr)$, so $q' \in \beta$; and if $q \in \beta$ with $q > 0$ and $r$ as above, then $q' := 2qr/(1 + r)$ is larger and $1/(q' \cdot (1 + r)/2) = 1/(qr)$. Now $\alpha \cdot \beta \subseteq 1^*$: $p \cdot 0 = 0 \in 1^*$, and for $0 \le p \in \alpha$ and $0 < q \in \beta$, $p < 1/(qr)$, so $pq < 1/r < 1$. Conversely, let $0 < v < 1$, and pick a rational $c$ with $1 < c < 1/v$. Step 2, with $w := a(c - 1)$, gives $p \in \alpha$ with $p \ge a$ and $p + w \notin \alpha$. Then $pc = p + p(c - 1) \ge p + w$, so $pc \notin \alpha$. Let $q := v/p$ and $r := 1/(vc) > 1$. Then $1/(qr) = pc \notin \alpha$, so $q \in \beta$, and $v = pq \in \alpha \cdot \beta$. And $0 = 0 \cdot 0$ with $0 \in \alpha$ and $0 \in \beta$.
- *$0^* < \alpha$ and $0^* < \beta$ imply $0^* < \alpha \cdot \beta$.* Take $p \in \alpha$ and $q \in \beta$ with $p, q > 0$. Then $pq > 0$ is in $\alpha \cdot \beta$ but not in $0^*$.

*Step 5: all signs.* By Step 1, every cut is $< 0^*$, $= 0^*$ or $> 0^*$, and by Step 3 each cut $< 0^*$ is $-\gamma$ for the cut $\gamma := -\alpha > 0^*$. The definition of $\alpha \cdot \beta$ for the other signs is chosen so that $(-\alpha) \cdot \beta = -(\alpha \cdot \beta) = \alpha \cdot (-\beta)$ and $(-\alpha) \cdot (-\beta) = \alpha \cdot \beta$ for all $\alpha, \beta \ge 0^*$, with $-(-\alpha) = \alpha$. Each law of multiplication for cuts of all signs follows from the same law for cuts $\ge 0^*$ by writing every negative cut as $-\gamma$ with $\gamma > 0^*$ and moving the signs out with these identities and the laws of addition. For the distributive law, the cases with $\beta + \gamma$ of a different sign than $\beta$ use $\alpha \cdot \beta = \alpha \cdot (\beta + \gamma) + \alpha \cdot (-\gamma)$, from the case where all three are $\ge 0^*$. A cut $\alpha < 0^*$ has the inverse $-((-\alpha)^{-1})$.

*Step 6: $0^* \neq 1^*$*, since $0 \in 1^* \setminus 0^*$. With Steps 1 to 5, $\mathbb R$ is an ordered integral domain in which every $\alpha \neq 0^*$ has an inverse; no zero divisors follows from the inverses, as for $\mathbb Q$.
:::
::::

With [Ordered fields from ordered integral domains](#set-theory-lemma-ordered-fields), [ℝ is an ordered field](#set-theory-theorem-reals-ordered-field) proves the item [ℝ is an ordered field](#interface-real-ordered-field) of the interface: $\mathbb R$, with the non-strict order $\le$, is an ordered field.

## Least upper bounds

The interface's [least upper bound](#interface-def-least-upper-bound) of a set $S$ of real numbers is an upper bound $\sigma$ of $S$ with $\sigma \le \tau$ for every upper bound $\tau$ of $S$. For cuts, $\alpha \le \beta$ if and only if $\alpha \subseteq \beta$, so the least upper bound of a set of cuts is the smallest set that contains them all, their union.

(set-theory-theorem-least-upper-bounds)=
::::{prf:theorem} Least upper bounds in ZFC {topics}`Real number; completeness, Least upper bound; of a set of cuts`
:enumerated: false

Let $S \subseteq \mathbb R$ be nonempty, and let some $\beta \in \mathbb R$ have $\alpha \le \beta$ for every $\alpha \in S$. Then $\bigcup S$ is a cut; $\alpha \le \bigcup S$ for every $\alpha \in S$; and $\bigcup S \le \gamma$ for every $\gamma \in \mathbb R$ with $\alpha \le \gamma$ for every $\alpha \in S$ ({term}`real number <Real number in ZFC>`, {term}`order <Real number order in ZFC>`, {term}`non-strict order <Non-strict order in ZFC>`, {term}`union set <Union set in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

For cuts, $\alpha \le \beta$ if and only if $\alpha \subseteq \beta$, by the definitions of $<$, of $\le$ and of {term}`equality <Equality in ZFC>`. So $\alpha \subseteq \beta$ for every $\alpha \in S$, and $\bigcup S \subseteq \beta \subseteq \mathbb Q$.

*$\bigcup S$ is a cut.* It is nonempty, since $S$ has an element, which is a nonempty cut. It isn't $\mathbb Q$, since some $q \notin \beta$, and so $q \notin \bigcup S$. If $q < p \in \bigcup S$, then $p \in \alpha$ for some $\alpha \in S$, so $q \in \alpha$, and $q \in \bigcup S$. If $p \in \bigcup S$, then $p \in \alpha$ for some $\alpha \in S$, which has an element $p' > p$, and $p' \in \bigcup S$.

*$\bigcup S$ is the least upper bound.* Every $\alpha \in S$ has $\alpha \subseteq \bigcup S$, so $\alpha \le \bigcup S$. If $\alpha \le \gamma$ for every $\alpha \in S$, then every $\alpha \in S$ has $\alpha \subseteq \gamma$, so $\bigcup S \subseteq \gamma$, and $\bigcup S \le \gamma$.
:::
::::

So $\bigcup S$ is a least upper bound of $S$, and [Least upper bounds in ZFC](#set-theory-theorem-least-upper-bounds) proves the item [ℝ is complete](#interface-real-completeness) of the interface. With [ℝ is an ordered field](#set-theory-theorem-reals-ordered-field), it makes $\mathbb R$ a [complete ordered field](#interface-def-complete-ordered-field). Unlike the type-theory section's proof of the [least upper bound property](#type-theory-theorem-real-least-upper-bound), which picks a greatest integer for each denominator by the axiom of choice, this construction uses no choice: the least upper bound is a set given by a formula, $\bigcup S$.
