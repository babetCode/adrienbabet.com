---
title: "ℝ"
---

The rational numbers have gaps: the rational numbers $p$ with $p < 0$ or $p^2 < 2$ have no least upper bound in $\mathbb Q$. A Dedekind cut fills each gap by recording which rational numbers lie below it, and ZFC makes the real numbers these cuts. This page builds the operations on cuts, proves that they make an ordered field, and proves that every nonempty set of cuts that is bounded above has a least upper bound: its union. The construction follows Rudin's *Principles of Mathematical Analysis*, chapter 1. It proves the items [ℝ is an ordered field](#if-rfield) and [ℝ is complete](#if-rcomplete) of the [interface](../../foundations.md).

## Cuts

(st-def-cut)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-dedekind cut
```
:::
::::

(st-def-real)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real number in zfc
```
:::
::::

The sets in this definition must be cuts for $\mathbb R$ to be closed under its operations. For $0^*$ and $1^*$ this follows from [ℚ is an ordered field](#st-thm-q): $-1 \in 0^*$ and $0 \notin 0^*$; if $q < p < 0$, then $q < 0$; and if $p < 0$, then $p < p/2 < 0$. In the same way, $0 \in 1^*$, $1 \notin 1^*$, and if $p < 1$, then $p < (p + 1)/2 < 1$. The next three lemmas show it for $\alpha + \beta$, $-\alpha$ and $\alpha \cdot \beta$. Their proofs use the field laws of $\mathbb Q$ and one consequence of the definition of a cut: if $p \in \alpha$ and $r \notin \alpha$, then $p < r$, since $r < p$ and $r = p$ would both put $r$ in $\alpha$.

(st-lem-addcut)=
::::{prf:lemma} Sums of cuts
:enumerated: false

For all cuts $\alpha$ and $\beta$, $\alpha + \beta = \{p + q : p \in \alpha, q \in \beta\}$ is a cut ({term}`Dedekind cut`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step uses [ℚ is an ordered field](#st-thm-q) and the [Equality laws in ZFC](#st-thm-eq). $\alpha + \beta$ is nonempty, since $\alpha$ and $\beta$ are. Take $r \notin \alpha$ and $s \notin \beta$. Every $p \in \alpha$ and $q \in \beta$ have $p < r$ and $q < s$, so $p + q < r + s$, and $r + s \notin \alpha + \beta$. If $t < p + q$ with $p \in \alpha$ and $q \in \beta$, then $t - q < p$, so $t - q \in \alpha$, and $t = (t - q) + q \in \alpha + \beta$. Finally, for $p + q$ with $p \in \alpha$ and $q \in \beta$, some $p' \in \alpha$ has $p < p'$, and $p + q < p' + q \in \alpha + \beta$.
:::
::::

(st-lem-negcut)=
::::{prf:lemma} Negatives of cuts
:enumerated: false

For every cut $\alpha$, $-\alpha = \{p \in \mathbb Q : -p - r \notin \alpha \text{ for some rational } r > 0\}$ is a cut, and if $\alpha \le 0^*$, then $0^* \le -\alpha$ ({term}`Dedekind cut`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step uses [ℚ is an ordered field](#st-thm-q) and the [Equality laws in ZFC](#st-thm-eq). Take $s \notin \alpha$. Then $-(-s - 1) - 1 = s \notin \alpha$, so $-s - 1 \in -\alpha$. Take $q \in \alpha$. For every $r > 0$, $-(-q) - r = q - r < q$, so $q - r \in \alpha$, and $-q \notin -\alpha$. If $p \in -\alpha$, with $-p - r \notin \alpha$, and $t < p$, then $-p - r < -t - r$, so $-t - r \notin \alpha$, and $t \in -\alpha$. For $p \in -\alpha$ with $-p - r \notin \alpha$, let $t := p + r/2$. Then $-t - r/2 = -p - r \notin \alpha$, so $t \in -\alpha$, and $p < t$. So $-\alpha$ is a cut.

If $\alpha \le 0^*$, then $\alpha \subseteq 0^*$, so no rational number $\ge 0$ is in $\alpha$. For $p < 0$, take $r := -p/2 > 0$: then $-p - r = -p/2 > 0$, which is not in $\alpha$, so $p \in -\alpha$. So $0^* \subseteq -\alpha$.
:::
::::

(st-lem-mulcut)=
::::{prf:lemma} Products of cuts
:enumerated: false

For all cuts $\alpha$ and $\beta$ with $0^* \le \alpha$ and $0^* \le \beta$, $\alpha \cdot \beta = 0^* \cup \{pq : p \in \alpha, q \in \beta, p \ge 0, q \ge 0\}$ is a cut ({term}`Dedekind cut`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step uses [ℚ is an ordered field](#st-thm-q) and the [Equality laws in ZFC](#st-thm-eq). $\alpha \cdot \beta \supseteq 0^*$ is nonempty. Take $r \notin \alpha$ and $s \notin \beta$. Then $0 \le r$, since every element of $0^* \subseteq \alpha$ is below $r$, and likewise $0 \le s$. For $p \in \alpha$ and $q \in \beta$ with $p, q \ge 0$: $p < r$, so $0 < r$, and $q < s$, so $pq \le rq < rs$. So $rs \notin \alpha \cdot \beta$, since $rs \ge 0$ also keeps it out of $0^*$.

Let $t < x \in \alpha \cdot \beta$. If $t < 0$, then $t \in 0^*$. Otherwise $0 \le t < x$, so $x \notin 0^*$, and $x = pq$ with $p \in \alpha$, $q \in \beta$ and $p, q \ge 0$. Since $0 \le t < pq$, $q > 0$, and $t = (t/q) \cdot q$ with $0 \le t/q < p$, so $t/q \in \alpha$ and $t \in \alpha \cdot \beta$.

Let $x \in \alpha \cdot \beta$. If $x < 0$, then $x < x/2 \in 0^*$. Otherwise $x = pq$ as above, and some $p' > p$ in $\alpha$ and $q' > q$ in $\beta$ exist. Then $p' > 0$, so $pq \le p'q < p'q'$, and $p'q' \in \alpha \cdot \beta$.
:::
::::

So $\alpha + \beta$ is a cut by [Sums of cuts](#st-lem-addcut), $-\alpha$ by [Negatives of cuts](#st-lem-negcut), and $\alpha \cdot \beta$ by [Products of cuts](#st-lem-mulcut): for $\alpha < 0^*$, the cut $-\alpha$ is $\ge 0^*$ by Negatives of cuts, so the products for the other signs are products of cuts $\ge 0^*$ and their negatives.

## ℝ is an ordered field

(st-thm-rfield)=
::::{prf:theorem} ℝ is an ordered field
:enumerated: false

$\mathbb R$, with $0^*$, $1^*$ and the operations and order above, is an ordered integral domain in which every $\alpha \neq 0^*$ has an inverse. So it is an [ordered field](#if-def-ofield) ({term}`real number <Real number in ZFC>`, {term}`ordered integral domain`).

:::{prf:proof}
:enumerated: false
:class: dropdown

The operations give cuts by [Sums of cuts](#st-lem-addcut), [Negatives of cuts](#st-lem-negcut) and [Products of cuts](#st-lem-mulcut). Every step uses [ℚ is an ordered field](#st-thm-q) and the [Equality laws in ZFC](#st-thm-eq). Two cuts are equal when each is a subset of the other. We use the fact shown above: if $p \in \alpha$ and $r \notin \alpha$, then $p < r$.

*Step 1: $<$ is a strict total order.* $\alpha \subseteq \alpha$ but $\alpha = \alpha$, so $\alpha \not< \alpha$. If $\alpha \subsetneq \beta \subsetneq \gamma$, then $\alpha \subseteq \gamma$, and $\alpha \neq \gamma$, since $\alpha = \gamma$ would give $\beta \subseteq \alpha$, so $\alpha = \beta$. For totality, if $\alpha \not\subseteq \beta$, take $p \in \alpha \setminus \beta$. Every $q \in \beta$ has $q < p$, so $q \in \alpha$. So $\beta \subseteq \alpha$ and $\beta \neq \alpha$, which is $\beta < \alpha$. Otherwise $\alpha \subseteq \beta$, which is $\alpha < \beta$ or $\alpha = \beta$.

*Step 2: no cut is closed under adding a positive number.* For every cut $\alpha$, every $a \in \alpha$ and every rational $w > 0$, some $p \in \alpha$ with $p \ge a$ has $p + w \notin \alpha$. Otherwise the set of the $n \in \mathbb N$ with $a + n \cdot w \in \alpha$ would contain $0$ and contain $n + 1$ whenever it contains $n$, since $a + (n + 1) \cdot w = (a + n \cdot w) + w$ by part 2 of [ℤ is an ordered integral domain](#st-thm-z). By [Induction](#st-thm-ind), it would be $\mathbb N$. But for some $s \notin \alpha$, the [Archimedean property of ℚ](#st-lem-arch) gives an $n$ with $s - a < n \cdot w$, so $a + n \cdot w > s$ is not in $\alpha$.

*Step 3: addition.* $\alpha + \beta = \beta + \alpha$ and $(\alpha + \beta) + \gamma = \alpha + (\beta + \gamma)$, because $+$ on $\mathbb Q$ is commutative and associative.

- *$\alpha + 0^* = \alpha$.* If $p \in \alpha$ and $q < 0$, then $p + q < p$, so $p + q \in \alpha$. If $p \in \alpha$, take $p' \in \alpha$ with $p < p'$; then $p = p' + (p - p')$ with $p - p' \in 0^*$.
- *$\alpha + (-\alpha) = 0^*$.* Let $p \in \alpha$ and $q \in -\alpha$, with $-q - r \notin \alpha$ for some $r > 0$. Then $p < -q - r$, so $p + q < -r < 0$. Conversely, let $v < 0$ and $w := -v/2$. Step 2 gives $p \in \alpha$ with $p + w \notin \alpha$. Let $q := -p - 2w$. Then $-q - w = p + w \notin \alpha$, so $q \in -\alpha$, and $p + q = -2w = v$.
- *$\alpha < \beta$ implies $\alpha + \gamma < \beta + \gamma$.* $\alpha \subseteq \beta$ gives $\alpha + \gamma \subseteq \beta + \gamma$. If they were equal, adding $-\gamma$ to both would give $\alpha = \beta$, by the laws above.

So $(\mathbb R, +, 0^*, -)$ satisfies the laws of addition of a commutative ring. As in every such structure, $-\alpha$ is the only $\beta$ with $\alpha + \beta = 0^*$, so $-(-\alpha) = \alpha$, and $\alpha < 0^*$ if and only if $0^* < -\alpha$, by adding $-\alpha$.

*Step 4: multiplication of cuts $\ge 0^*$.* Let $\alpha, \beta, \gamma \ge 0^*$. A nonnegative element of $\alpha \cdot \beta$ is $pq$ with $p \in \alpha$, $q \in \beta$ and $p, q \ge 0$, since $0^*$ has only negative elements. So commutativity and associativity of $\cdot$ on $\mathbb Q$ give $\alpha \cdot \beta = \beta \cdot \alpha$ and $(\alpha \cdot \beta) \cdot \gamma = \alpha \cdot (\beta \cdot \gamma)$, the nonnegative elements of both sides of the latter being the $pqr$. Also $0^* \cdot \alpha = 0^*$, since $0^*$ has no element $\ge 0$.

- *$1^* \cdot \alpha = \alpha$.* For $0 \le q < 1$ and $0 \le p \in \alpha$, $qp \le p$, so $qp \in \alpha$. Conversely, let $p \in \alpha$ with $p \ge 0$, take $p' \in \alpha$ with $p < p'$, and let $q := p/p'$. Then $0 \le q < 1$ and $p = q p'$.
- *$\alpha \cdot (\beta + \gamma) = \alpha \cdot \beta + \alpha \cdot \gamma$.* Multiplying by $\alpha$ preserves $\subseteq$, by the definition, and $\gamma \subseteq \beta + \gamma$, since $\beta \ge 0^*$ and $\gamma = 0^* + \gamma$. Let $x = ps$ with $0 \le p \in \alpha$ and $0 \le s = q + r$, $q \in \beta$, $r \in \gamma$. If $q, r \ge 0$, then $x = pq + pr$. If $q < 0$, then $x \le pr$; take $y \in \alpha \cdot \gamma$ with $pr < y$; then $x = (x - y) + y$ with $x - y < 0$, so $x - y \in \alpha \cdot \beta$. The case $r < 0$ is the same. The negative elements of $\alpha \cdot (\beta + \gamma)$ are in $0^* = 0^* + 0^* \subseteq \alpha \cdot \beta + \alpha \cdot \gamma$. Conversely, let $u \in \alpha \cdot \beta$ and $v \in \alpha \cdot \gamma$. If $u = pq$ and $v = p'r$ with $p, p', q, r \ge 0$, let $P := \max(p, p') \in \alpha$; then $u + v \le P(q + r) \in \alpha \cdot (\beta + \gamma)$. If $u < 0$, then $u + v < v \in \alpha \cdot \gamma \subseteq \alpha \cdot (\beta + \gamma)$, and the case $v < 0$ is the same.
- *Inverses.* Let $0^* < \alpha$, so $0 \in \alpha$, and some $a \in \alpha$ has $a > 0$. Let $\beta$ be the set of the rational numbers $q \le 0$ together with the $q > 0$ such that $1/(qr) \notin \alpha$ for some rational $r > 1$. Then $\beta$ is a cut, in the same way as for $-\alpha$ in [Negatives of cuts](#st-lem-negcut): $1/a \notin \beta$, since $a/r < a$ for every $r > 1$; for $s \notin \alpha$, $1/(2s) \in \beta$; if $0 < q' < q \in \beta$, then $1/(q'r) > 1/(qr)$, so $q' \in \beta$; and if $q \in \beta$ with $q > 0$ and $r$ as above, then $q' := 2qr/(1 + r)$ is larger and $1/(q' \cdot (1 + r)/2) = 1/(qr)$. Now $\alpha \cdot \beta \subseteq 1^*$: $p \cdot 0 = 0 \in 1^*$, and for $0 \le p \in \alpha$ and $0 < q \in \beta$, $p < 1/(qr)$, so $pq < 1/r < 1$. Conversely, let $0 < v < 1$, and pick a rational $c$ with $1 < c < 1/v$. Step 2, with $w := a(c - 1)$, gives $p \in \alpha$ with $p \ge a$ and $p + w \notin \alpha$. Then $pc = p + p(c - 1) \ge p + w$, so $pc \notin \alpha$. Let $q := v/p$ and $r := 1/(vc) > 1$. Then $1/(qr) = pc \notin \alpha$, so $q \in \beta$, and $v = pq \in \alpha \cdot \beta$. And $0 = 0 \cdot 0$ with $0 \in \alpha$ and $0 \in \beta$.
- *$0^* < \alpha$ and $0^* < \beta$ imply $0^* < \alpha \cdot \beta$.* Take $p \in \alpha$ and $q \in \beta$ with $p, q > 0$. Then $pq > 0$ is in $\alpha \cdot \beta$ but not in $0^*$.

*Step 5: all signs.* By Step 1, every cut is $< 0^*$, $= 0^*$ or $> 0^*$, and by Step 3 each cut $< 0^*$ is $-\gamma$ for the cut $\gamma := -\alpha > 0^*$. The definition of $\alpha \cdot \beta$ for the other signs is chosen so that $(-\alpha) \cdot \beta = -(\alpha \cdot \beta) = \alpha \cdot (-\beta)$ and $(-\alpha) \cdot (-\beta) = \alpha \cdot \beta$ for all $\alpha, \beta \ge 0^*$, with $-(-\alpha) = \alpha$. Each law of multiplication for cuts of any signs follows from the same law for cuts $\ge 0^*$ by writing every negative cut as $-\gamma$ with $\gamma > 0^*$ and moving the signs out with these identities and the laws of addition. For the distributive law, the cases with $\beta + \gamma$ of a different sign than $\beta$ use $\alpha \cdot \beta = \alpha \cdot (\beta + \gamma) + \alpha \cdot (-\gamma)$, from the case where all three are $\ge 0^*$. A cut $\alpha < 0^*$ has the inverse $-((-\alpha)^{-1})$.

*Step 6: $0^* \neq 1^*$*, since $0 \in 1^* \setminus 0^*$. With Steps 1 to 5, $\mathbb R$ is an ordered integral domain in which every $\alpha \neq 0^*$ has an inverse; no zero divisors follows from the inverses, as for $\mathbb Q$.
:::
::::

This proves the item [ℝ is an ordered field](#if-rfield) of the interface.

## Least upper bounds

The interface's [least upper bound](#if-def-bounds) reads in ZFC with $\le$ for $<$ or $=$: $s = \sup S$ when $s$ is an upper bound of $S$ and $s \le t$ for every upper bound $t$ of $S$. For cuts, $\alpha \le \beta$ if and only if $\alpha \subseteq \beta$, by the definition of $<$. So the least upper bound of a set of cuts is the smallest set that contains them all, their union.

(st-thm-lub)=
::::{prf:theorem} Least upper bounds in ZFC
:enumerated: false

For every nonempty set $S \subseteq \mathbb R$ that is bounded above, $\bigcup S$ is a cut and $\bigcup S = \sup S$ ({term}`real number <Real number in ZFC>`, {term}`union set`, {term}`upper and lower bounds`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $\beta$ be an upper bound of $S$, so $\alpha \subseteq \beta$ for every $\alpha \in S$. Then $\bigcup S \subseteq \beta \subseteq \mathbb Q$.

*$\bigcup S$ is a cut.* It is nonempty, since $S$ has an element, which is a nonempty cut. It isn't $\mathbb Q$, since some $q \notin \beta$, and so $q \notin \bigcup S$. If $q < p \in \bigcup S$, then $p \in \alpha$ for some $\alpha \in S$, so $q \in \alpha$, and $q \in \bigcup S$. If $p \in \bigcup S$, then $p \in \alpha$ for some $\alpha \in S$, which has an element $p' > p$, and $p' \in \bigcup S$.

*$\bigcup S = \sup S$.* Every $\alpha \in S$ has $\alpha \subseteq \bigcup S$, so $\alpha \le \bigcup S$. If $\gamma$ is an upper bound of $S$, then every $\alpha \in S$ has $\alpha \subseteq \gamma$, so $\bigcup S \subseteq \gamma$, and $\bigcup S \le \gamma$.
:::
::::

This is the item [ℝ is complete](#if-rcomplete) of the interface. Unlike the type-theory section's proof of [Real.exists_isLUB](#thm-lub), which picks a greatest integer for each denominator with `Classical.choose`, this construction uses no choice: the least upper bound is a set given by a formula, $\bigcup S$. With [ℝ is an ordered field](#st-thm-rfield), it makes $\mathbb R$ a complete ordered field.

(st-def-cplfield)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-complete ordered field
```
:::
::::
