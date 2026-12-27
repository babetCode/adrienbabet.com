---
title: "ℚ"
subtitle: The rational numbers as classes of pairs of integers
label: page-set-theory-rational-numbers
# subject: Set theory
description: "The rational numbers in ZFC, as equivalence classes of pairs of integers with a nonzero second entry, each class standing for a quotient. This page defines their operations and order, shows that these are well defined, and proves that ℚ is an ordered field in which the natural numbers are unbounded."
---

A rational number is a quotient $a / b$ of integers with $b \neq 0$, and, as for the integers, many pairs $(a, b)$ give the same quotient. So ZFC makes a rational number an equivalence class of pairs of integers. This page defines the operations on these classes, shows that they are well defined, and proves that $\mathbb Q$ is an ordered field in which the natural numbers are unbounded, from the laws of $\mathbb Z$.

## Rational numbers as classes of pairs

Two pairs $(a, b)$ and $(c, d)$ give the same quotient when $a / b = c / d$, which can be written without division as $a \cdot d = c \cdot b$.

(set-theory-def-rational-pair-relation)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational pair relation in zfc
```
:::
::::

(set-theory-lemma-rational-pairs)=
::::{prf:lemma} Rational pairs {topics}`Equivalence relation in ZFC; of rational pairs`
:enumerated: false

The rational pair relation is an equivalence relation on $\mathbb Z \times (\mathbb Z \setminus \{0\})$ ({term}`rational pair relation <Rational pair relation in ZFC>`, {term}`equivalence relation <Equivalence relation in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step uses the laws of [ℤ is an ordered integral domain](#set-theory-theorem-integers-ordered-integral-domain) and the [Equality laws in ZFC](#set-theory-theorem-equality-laws). $ab = ab$, and if $ad = cb$, then $cb = ad$. If $ad = cb$ and $cf = ed$, then $d \cdot (af) = (ad)f = (cb)f = b(cf) = b(ed) = d \cdot (eb)$, so $d \cdot (af - eb) = 0$. Since $d \neq 0$ and $\mathbb Z$ has no zero divisors, $af - eb = 0$, so $af = eb$.
:::
::::

(set-theory-def-rational-number)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational number in zfc
```
:::
::::

So $\mathbb Q$ is a quotient by [Rational pairs](#set-theory-lemma-rational-pairs). As for $\mathbb Z$, the operations and the order are defined on representatives, and the next lemma shows that they don't depend on the pairs chosen.

(set-theory-lemma-rational-operations-well-defined)=
::::{prf:lemma} Rational operations are well defined {topics}`Rational number; arithmetic in ZFC`
:enumerated: false

Let $(a, b) \sim (a', b')$ and $(c, d) \sim (c', d')$ for the rational pair relation ({term}`rational pair relation <Rational pair relation in ZFC>`, {term}`ordered integral domain <Ordered integral domain in ZFC>`). Then $bd \neq 0$, and:

1. $(ad + cb, bd) \sim (a'd' + c'b', b'd')$;
2. $(-a, b) \sim (-a', b')$;
3. $(ac, bd) \sim (a'c', b'd')$;
4. if $b$, $b'$, $d$ and $d'$ are positive, then $ad < cb$ if and only if $a'd' < c'b'$;
5. $(a, b) \sim (-a, -b)$, so every rational number is $a/b$ for some $a$ and some positive $b$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step uses the laws of [ℤ is an ordered integral domain](#set-theory-theorem-integers-ordered-integral-domain) and the [Equality laws in ZFC](#set-theory-theorem-equality-laws). The hypotheses are $ab' = a'b$ and $cd' = c'd$. Since $\mathbb Z$ has no zero divisors, $bd \neq 0$.

*Part 1.* $(ad + cb)(b'd') = (ab')(dd') + (cd')(bb') = (a'b)(dd') + (c'd)(bb') = (a'd' + c'b')(bd)$.

*Part 2.* $(-a)b' = -(ab') = -(a'b) = (-a')b$.

*Part 3.* $(ac)(b'd') = (ab')(cd') = (a'b)(c'd) = (a'c')(bd)$.

*Part 4.* In an ordered integral domain, if $0 < k$, then $x < y$ if and only if $xk < yk$: if $x < y$, then $0 < y - x$, so $0 < (y - x)k = yk - xk$, and $xk < yk$; the converse follows by totality, since $x = y$ and $y < x$ give $xk = yk$ and $yk < xk$. Multiplying by $b'd' > 0$, $ad < cb$ if and only if $(ad)(b'd') < (cb)(b'd')$, that is, $(a'd')(bd) < (c'b')(bd)$, by the hypotheses. Since $bd > 0$, that holds if and only if $a'd' < c'b'$.

*Part 5.* $a(-b) = (-a)b$. If $b < 0$, then $0 < -b$, by adding $-b$ to both sides, so the class of $(a, b)$ is also the class of $(-a, -b)$, whose second entry is positive.
:::
::::

By parts 1 to 3 of [Rational operations are well defined](#set-theory-lemma-rational-operations-well-defined) and [Well-defined operations](#set-theory-lemma-well-defined-operations), exactly one binary operation or function on $\mathbb Q$ has each of the values below. By parts 4 and 5, whether $a/b < c/d$ holds doesn't depend on the representatives with positive second entries chosen.

(set-theory-def-rational-number-addition)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational number addition in zfc
```
:::
::::

(set-theory-def-rational-number-negation)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational number negation in zfc
```
:::
::::

(set-theory-def-rational-number-multiplication)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational number multiplication in zfc
```
:::
::::

(set-theory-def-rational-number-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational number order in zfc
```
:::
::::

## ℚ is an ordered field

The interface's [ordered field](#interface-def-ordered-field) asks for a field with a linear order $\le$. An ordered integral domain in which every element other than $0$ has an inverse gives one, with its non-strict order.

(set-theory-lemma-ordered-fields)=
::::{prf:lemma} Ordered fields from ordered integral domains {topics}`Ordered field; from an ordered integral domain`
:enumerated: false

Let $R$ be an ordered integral domain in which every $a \neq 0$ has an element $a^{-1}$ with $a \cdot a^{-1} = 1$, and let $\le$ be the non-strict order of its order $<$ ({term}`ordered integral domain <Ordered integral domain in ZFC>`, {term}`non-strict order <Non-strict order in ZFC>`). Then $\le$ is reflexive, transitive, antisymmetric and total; $a < b$ if and only if $a \le b$ and $a \neq b$; and, for all $a, b, c \in R$, $a \le b$ implies $a + c \le b + c$, and $0 < a$ and $0 < b$ imply $0 < a \cdot b$. So $R$, with $\le$, is an [ordered field](#interface-def-ordered-field).

:::{prf:proof}
:enumerated: false
:class: dropdown

$R$ is a commutative ring with $0 \neq 1$ and inverses, which makes it a field. The order $<$ is a strict total order, so [Linear orders from strict total orders](#set-theory-lemma-linear-orders) gives the properties of $\le$ and the description of $<$ by $\le$. If $a \le b$, then $a = b$, which gives $a + c = b + c$ by the [Equality laws in ZFC](#set-theory-theorem-equality-laws), or $a < b$, which gives $a + c < b + c$; so $a + c \le b + c$. The last property is part of the definition of an ordered integral domain.
:::
::::

(set-theory-theorem-rationals-ordered-field)=
::::{prf:theorem} ℚ is an ordered field {topics}`Rational number; ordered field, Ordered field; the rational numbers`
:enumerated: false

$\mathbb Q$, with zero $0/1$, one $1/1$ and the operations and order above, is an ordered integral domain in which every $x \neq 0/1$ has an inverse ({term}`rational number <Rational number in ZFC>`, {term}`addition <Rational number addition in ZFC>`, {term}`negation <Rational number negation in ZFC>`, {term}`multiplication <Rational number multiplication in ZFC>`, {term}`order <Rational number order in ZFC>`, {term}`ordered integral domain <Ordered integral domain in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every element of $\mathbb Q$ is $a/b$ for some $a$ and some $b > 0$, by [Rational operations are well defined](#set-theory-lemma-rational-operations-well-defined), and the operations act on these by their definitions. Two classes are equal when their pairs are related, by [Equivalence classes](#set-theory-lemma-equivalence-classes). So each law reduces to a law of $\mathbb Z$, by [ℤ is an ordered integral domain](#set-theory-theorem-integers-ordered-integral-domain) and the [Equality laws in ZFC](#set-theory-theorem-equality-laws). In particular $(xk)/(yk) = x/y$ for every $k \neq 0$, since $(xk)y = x(yk)$.

*Commutative ring.* $0/1 + a/b = (0 \cdot b + a \cdot 1)/(1 \cdot b) = a/b$, $-(a/b) + a/b = ((-a)b + ab)/(bb) = 0/(bb) = 0/1$, and $(1/1) \cdot (a/b) = a/b$. Commutativity of $+$ and $\cdot$ follows from that in $\mathbb Z$. Both $(a/b + c/d) + e/f$ and $a/b + (c/d + e/f)$ are $(adf + cbf + ebd)/(bdf)$, and both $((a/b) \cdot (c/d)) \cdot (e/f)$ and $(a/b) \cdot ((c/d) \cdot (e/f))$ are $(ace)/(bdf)$. For distributivity, $(a/b) \cdot (c/d + e/f) = (acf + aed)/(bdf)$, and $(a/b) \cdot (c/d) + (a/b) \cdot (e/f) = (acbf + aebd)/(bdbf) = (b(acf + aed))/(b(bdf))$, which is the same.

*$0 \neq 1$.* $0/1 = 1/1$ would need $0 \cdot 1 = 1 \cdot 1$, so $0 = 1$ in $\mathbb Z$.

*Inverses.* $a/b = 0/1$ if and only if $a = 0$. So if $a/b \neq 0/1$, then $a \neq 0$, $b/a \in \mathbb Q$, and $(a/b) \cdot (b/a) = (ab)/(ba) = 1/1$.

*No zero divisors.* If $x \cdot y = 0/1$ and $x \neq 0/1$, then $y = (x^{-1} \cdot x) \cdot y = x^{-1} \cdot (x \cdot y) = x^{-1} \cdot 0/1 = 0/1$.

*Strict total order.* Take $b$, $d$ and $f$ positive. $a/b < a/b$ would need $ab < ab$. If $a/b < c/d$ and $c/d < e/f$, then $ad < cb$ and $cf < ed$, so $adf < cbf$ and $cbf < edb$, multiplying by $f > 0$ and $b > 0$, so $(af)d < (eb)d$, and $af < eb$ since $d > 0$. For totality, $ad < cb$, $ad = cb$ or $cb < ad$ in $\mathbb Z$, and the middle case is $a/b = c/d$.

*$x < y$ implies $x + z < y + z$.* Let $a/b < c/d$ and $z = e/f$. Then $x + z = (af + eb)/(bf)$ and $y + z = (cf + ed)/(df)$, and $(af + eb)(df) < (cf + ed)(bf)$ if and only if $adff < cbff$, after subtracting $ebdf$ from both sides, which holds because $ad < cb$ and $ff > 0$.

*$0 < x$ and $0 < y$ imply $0 < x \cdot y$.* $0/1 < a/b$ means $0 < a$, and $0/1 < c/d$ means $0 < c$. Then $0 < ac$ and $0 < bd$, so $0/1 < (ac)/(bd)$.
:::
::::

So, by [Ordered fields from ordered integral domains](#set-theory-lemma-ordered-fields), $\mathbb Q$ with its non-strict order is an ordered field. Each integer $n$ stands for the rational number $n/1$, so $0$ and $1$ stand for $0/1$ and $1/1$, and each natural number $n$ stands for $[n, 0]/1$. The natural numbers are unbounded in $\mathbb Q$, even when counted in steps of a small $r$.

(set-theory-lemma-rationals-archimedean)=
::::{prf:lemma} Archimedean property of ℚ {topics}`Archimedean property; of the rational numbers`
:enumerated: false

For all $q, r \in \mathbb Q$ with $0 < r$, some $n \in \mathbb N$ has $q < n \cdot r$ ({term}`rational number <Rational number in ZFC>`, {term}`order <Rational number order in ZFC>`, {term}`multiplication <Rational number multiplication in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step uses [ℚ is an ordered field](#set-theory-theorem-rationals-ordered-field) and the [Equality laws in ZFC](#set-theory-theorem-equality-laws). Write $r = a/b$ and $q = c/d$ with $b, d > 0$. Then $0 < a$. If $c \le 0$, then $q \le 0 < r = 1 \cdot r$. Otherwise $a$, $b$, $c$ and $d$ are positive integers, so by [ℤ is an ordered integral domain](#set-theory-theorem-integers-ordered-integral-domain) they are $[m, 0]$, $[l, 0]$, $[k, 0]$ and $[p, 0]$ for natural numbers $m$, $l$, $k$ and $p$, none of them $0$. Let $n := kl + 1$. Then $q < n \cdot r$ if and only if $cb < n \cdot a \cdot d$, that is, by part 2 of ℤ is an ordered integral domain, $kl < (kl + 1)mp$ in $\mathbb N$. Since $m \ne 0$ and $p \ne 0$, $mp \neq 0$ by [Arithmetic on ℕ in ZFC](#set-theory-theorem-natural-number-arithmetic), so $mp = j + 1$ for some $j \in \mathbb N$ by [Successors](#set-theory-lemma-successors). Then $(kl + 1)mp = (kl + 1)j + kl + 1 = kl + ((kl + 1)j + 1)$ by Arithmetic on ℕ in ZFC, and $(kl + 1)j + 1 = S((kl + 1)j) \neq 0$ by Successors. So $kl < (kl + 1)mp$ by part 3 of [Order on ℕ in ZFC](#set-theory-theorem-natural-number-order).
:::
::::
