---
title: "ℤ"
subtitle: The integers as classes of pairs of natural numbers
label: page-set-theory-integers
# subject: Set theory
description: "The integers in ZFC, as equivalence classes of pairs of natural numbers, each class standing for a difference. This page defines their addition, negation, multiplication and order, shows that these don't depend on the pairs chosen, and proves that ℤ is an ordered integral domain that contains the natural numbers."
---

An integer is a difference $a - b$ of natural numbers. Many pairs $(a, b)$ give the same difference, so ZFC makes an integer the set of the pairs that give it: an equivalence class of pairs of natural numbers. This page defines the operations on these classes, shows that they don't depend on the pairs chosen, and proves that $\mathbb Z$ is an ordered integral domain, from the laws of $\mathbb N$.

## Integers as classes of pairs

Two pairs $(a, b)$ and $(c, d)$ give the same difference when $a - b = c - d$, which can be written without subtraction as $a + d = c + b$.

(set-theory-def-integer-pair-relation)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer pair relation in zfc
```
:::
::::

(set-theory-lemma-integer-pairs)=
::::{prf:lemma} Integer pairs {topics}`Equivalence relation in ZFC; of integer pairs`
:enumerated: false

The integer pair relation is an equivalence relation on $\mathbb N \times \mathbb N$ ({term}`integer pair relation <Integer pair relation in ZFC>`, {term}`equivalence relation <Equivalence relation in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step rewrites with [Arithmetic on ℕ in ZFC](#set-theory-theorem-natural-number-arithmetic) and the [Equality laws in ZFC](#set-theory-theorem-equality-laws). $(a, b) \sim (a, b)$, since $a + b = a + b$. If $a + d = c + b$, then $c + b = a + d$, which is $(c, d) \sim (a, b)$. If $a + d = c + b$ and $c + f = e + d$, then $(a + f) + (c + d) = (a + d) + (c + f) = (c + b) + (e + d) = (e + b) + (c + d)$, so $a + f = e + b$ by cancellation, which is $(a, b) \sim (e, f)$.
:::
::::

(set-theory-def-integer)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer in zfc
```
:::
::::

So $\mathbb Z$ is a quotient by [Integer pairs](#set-theory-lemma-integer-pairs), and the class $[a, b]$ can be pictured as the difference $a - b$. The operations on $\mathbb Z$ are defined on representatives, so they must not depend on the pairs chosen.

(set-theory-lemma-integer-operations-well-defined)=
::::{prf:lemma} Integer operations are well defined {topics}`Integer; arithmetic in ZFC`
:enumerated: false

If $(a, b) \sim (a', b')$ and $(c, d) \sim (c', d')$ for the integer pair relation, then ({term}`integer pair relation <Integer pair relation in ZFC>`, {term}`addition <Natural number addition in ZFC>`, {term}`multiplication <Natural number multiplication in ZFC>` and {term}`order <Natural number order in ZFC>` on ℕ):

1. $(a + c, b + d) \sim (a' + c', b' + d')$;
2. $(b, a) \sim (b', a')$;
3. $(ac + bd, ad + bc) \sim (a'c' + b'd', a'd' + b'c')$;
4. $a + d < c + b$ if and only if $a' + d' < c' + b'$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step rewrites with [Arithmetic on ℕ in ZFC](#set-theory-theorem-natural-number-arithmetic) and the [Equality laws in ZFC](#set-theory-theorem-equality-laws). The hypotheses are $a + b' = a' + b$ and $c + d' = c' + d$.

*Part 1.* $(a + c) + (b' + d') = (a + b') + (c + d') = (a' + b) + (c' + d) = (a' + c') + (b + d)$.

*Part 2.* $b + a' = a + b'$ is the hypothesis $a + b' = a' + b$, rewritten.

*Part 3.* We change one pair at a time. First, $(ac + bd, ad + bc) \sim (a'c + b'd, a'd + b'c)$, since $(ac + bd) + (a'd + b'c) = (a + b')c + (b + a')d$ and $(a'c + b'd) + (ad + bc) = (a' + b)c + (b' + a)d$, which are equal because $a + b' = a' + b$. In the same way, $(a'c + b'd, a'd + b'c) \sim (a'c' + b'd', a'd' + b'c')$, using $c + d' = c' + d$. So part 3 holds by transitivity, from [Integer pairs](#set-theory-lemma-integer-pairs).

*Part 4.* By [Order on ℕ in ZFC](#set-theory-theorem-natural-number-order), $x < y$ if and only if $x + k < y + k$: one direction is its part 4, and if $x + k < y + k$, then $x = y$ and $y < x$ are excluded, since they give $x + k = y + k$ and $y + k < x + k$, so $x < y$ by totality. Adding $b' + d'$ to both sides of $a + d < c + b$ gives $(a + b') + (d + d') = (a' + b) + (d + d')$ on the left and $(c + d') + (b + b') = (c' + d) + (b + b')$ on the right. So $a + d < c + b$ if and only if $(a' + d') + (b + d) < (c' + b') + (b + d)$, which holds if and only if $a' + d' < c' + b'$.
:::
::::

By [Integer operations are well defined](#set-theory-lemma-integer-operations-well-defined) and [Well-defined operations](#set-theory-lemma-well-defined-operations), exactly one binary operation, function or relation on $\mathbb Z$ has each of the values below.

(set-theory-def-integer-addition)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer addition in zfc
```
:::
::::

(set-theory-def-integer-negation)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer negation in zfc
```
:::
::::

(set-theory-def-integer-multiplication)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer multiplication in zfc
```
:::
::::

(set-theory-def-integer-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer order in zfc
```
:::
::::

## ℤ is an ordered integral domain

A set with operations that satisfy the laws of the interface's [commutative ring](#interface-def-commutative-ring) is, in ZFC, a set with binary operations and a function.

(set-theory-def-commutative-ring)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-commutative ring in zfc
```
:::
::::

The integers have more structure than a commutative ring: no product of nonzero integers is $0$, and their order is compatible with the operations.

(set-theory-def-ordered-integral-domain)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-ordered integral domain in zfc
```
:::
::::

(set-theory-theorem-integers-ordered-integral-domain)=
::::{prf:theorem} ℤ is an ordered integral domain {topics}`Integer; ordered integral domain, Commutative ring; the integers`
:enumerated: false

With zero $[0, 0]$, one $[1, 0]$ and the operations and order above ({term}`integer <Integer in ZFC>`, {term}`addition <Integer addition in ZFC>`, {term}`negation <Integer negation in ZFC>`, {term}`multiplication <Integer multiplication in ZFC>`, {term}`order <Integer order in ZFC>`, {term}`ordered integral domain <Ordered integral domain in ZFC>`):

1. $\mathbb Z$ is an ordered integral domain;
2. for all $m, n \in \mathbb N$, $[m, 0] + [n, 0] = [m + n, 0]$ and $[m, 0] \cdot [n, 0] = [mn, 0]$, and $[m, 0] < [n, 0]$ if and only if $m < n$;
3. every integer is $[n, 0]$ or $-[n, 0] = [0, n]$ for some $n \in \mathbb N$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Every element of $\mathbb Z$ is $[a, b]$ for some $a, b \in \mathbb N$, and the operations act on these by their definitions. Two classes are equal when their pairs are related, by [Equivalence classes](#set-theory-lemma-equivalence-classes). So each law reduces to a law of $\mathbb N$, by [Arithmetic on ℕ in ZFC](#set-theory-theorem-natural-number-arithmetic), [Order on ℕ in ZFC](#set-theory-theorem-natural-number-order) and the [Equality laws in ZFC](#set-theory-theorem-equality-laws).

*Part 2.* $[m, 0] + [n, 0] = [m + n, 0 + 0]$, $[m, 0] \cdot [n, 0] = [mn + 0 \cdot 0, m \cdot 0 + 0 \cdot n] = [mn, 0]$, and $[m, 0] < [n, 0]$ if and only if $m + 0 < n + 0$.

*Part 3.* By totality on $\mathbb N$, $b < a$, $a = b$ or $a < b$. If $b \le a$, then $a = b + n$ for some $n$, by part 3 of Order on ℕ in ZFC or with $n = 0$, and $[a, b] = [n, 0]$, since $a + 0 = n + b$. If $a < b$, then $[a, b] = [0, n]$ in the same way.

*Part 1, commutative ring.* $+$ is associative and commutative because $+$ on $\mathbb N$ is, entry by entry. $[0, 0] + [a, b] = [a, b]$. $-[a, b] + [a, b] = [b + a, a + b] = [0, 0]$, since $(b + a) + 0 = 0 + (a + b)$. $[1, 0] \cdot [a, b] = [1a + 0b, 1b + 0a] = [a, b]$. $[a, b] \cdot [c, d] = [ac + bd, ad + bc]$ and $[c, d] \cdot [a, b] = [ca + db, cb + da]$ are equal by commutativity on $\mathbb N$. For associativity and distributivity, expanding both sides with the laws of $\mathbb N$ gives the same pair: $([a, b] \cdot [c, d]) \cdot [e, f]$ and $[a, b] \cdot ([c, d] \cdot [e, f])$ both have first entry $ace + adf + bcf + bde$ and second entry $acf + ade + bce + bdf$, and $[a, b] \cdot ([c, d] + [e, f])$ and $[a, b] \cdot [c, d] + [a, b] \cdot [e, f]$ both have first entry $ac + ae + bd + bf$ and second entry $ad + af + bc + be$.

*Part 1, $0 \neq 1$.* $[0, 0] = [1, 0]$ would need $0 + 0 = 1 + 0$, so $0 = 1$, but $0 < 1$.

*Part 1, no zero divisors.* By part 3, a product of two integers is a product of $[m, 0]$ or $[0, m]$ with $[n, 0]$ or $[0, n]$, which is $[mn, 0]$ or $[0, mn]$ by the definition of $\cdot$. If it is $[0, 0]$, then $mn = 0$, so $m = 0$ or $n = 0$, and one of the two factors is $[0, 0]$.

*Part 1, strict total order.* $[a, b] < [a, b]$ would need $a + b < a + b$. If $a + d < c + b$ and $c + f < e + d$, then $(a + d) + (c + f) < (c + b) + (e + d)$, by part 4 of Order on ℕ in ZFC twice and transitivity, so $(a + f) + (c + d) < (e + b) + (c + d)$, and $a + f < e + b$ by cancellation, as in the proof of part 4 of [Integer operations are well defined](#set-theory-lemma-integer-operations-well-defined). For totality, $a + d < c + b$, $a + d = c + b$ or $c + b < a + d$ by totality on $\mathbb N$, and the middle case is $[a, b] = [c, d]$.

*Part 1, $x < y$ implies $x + z < y + z$.* If $a + d < c + b$, then $(a + e) + (d + f) < (c + e) + (b + f)$, by part 4 of Order on ℕ in ZFC.

*Part 1, $0 < x$ and $0 < y$ imply $0 < x \cdot y$.* $0 < [a, b]$ means $b < a$, so $[a, b] = [m, 0]$ with $m \neq 0$, and in the same way $y = [n, 0]$ with $n \neq 0$. Then $x \cdot y = [mn, 0]$ with $mn \neq 0$ by part 6 of Arithmetic on ℕ in ZFC, and $0 < mn$, so $0 < x \cdot y$.
:::
::::

Each natural number $n$ stands for the integer $[n, 0]$, and in particular $0$ and $1$ stand for the zero $[0, 0]$ and the one $[1, 0]$ of $\mathbb Z$. By part 2 of [ℤ is an ordered integral domain](#set-theory-theorem-integers-ordered-integral-domain), the natural numbers sit inside $\mathbb Z$ with their arithmetic and order.
