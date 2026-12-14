---
title: "ℤ"
---

An integer is a difference $a - b$ of natural numbers. Many pairs $(a, b)$ give the same difference, so ZFC makes an integer the set of the pairs that give it: an equivalence class of pairs of natural numbers. This page defines the operations on these classes, shows that they don't depend on the pairs chosen, and proves that $\mathbb Z$ is an ordered integral domain, from the laws of $\mathbb N$.

## Integers as classes of pairs

(st-def-int)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer in zfc
```
:::
::::

For $\mathbb Z$ to be a quotient, $\sim$ must be an equivalence relation, and for the operations to be defined on classes, they must not depend on the pairs that represent the classes. The next two lemmas show both.

(st-lem-zrel)=
::::{prf:lemma} Integer pairs
:enumerated: false

The relation $(a, b) \sim (c, d) :\Leftrightarrow a + d = c + b$ is an equivalence relation on $\mathbb N \times \mathbb N$ ({term}`integer <Integer in ZFC>`, {term}`relation <Relation in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step rewrites with [Arithmetic on ℕ in ZFC](#st-thm-narith) and the [Equality laws in ZFC](#st-thm-eq). $(a, b) \sim (a, b)$, since $a + b = a + b$. If $a + d = c + b$, then $c + b = a + d$, which is $(c, d) \sim (a, b)$. If $a + d = c + b$ and $c + f = e + d$, then $(a + f) + (c + d) = (a + d) + (c + f) = (c + b) + (e + d) = (e + b) + (c + d)$, so $a + f = e + b$ by cancellation, which is $(a, b) \sim (e, f)$.
:::
::::

(st-lem-zwd)=
::::{prf:lemma} Integer operations are well defined
:enumerated: false

If $(a, b) \sim (a', b')$ and $(c, d) \sim (c', d')$, then ({term}`integer <Integer in ZFC>`):

1. $(a + c, b + d) \sim (a' + c', b' + d')$;
2. $(b, a) \sim (b', a')$;
3. $(ac + bd, ad + bc) \sim (a'c' + b'd', a'd' + b'c')$;
4. $a + d < c + b$ if and only if $a' + d' < c' + b'$.

So $+$, $-$, $\cdot$ and $<$ on $\mathbb Z$ are well defined, with $[a, b] + [c, d] = [a + c, b + d]$, $-[a, b] = [b, a]$, $[a, b] \cdot [c, d] = [ac + bd, ad + bc]$, and $[a, b] < [c, d]$ if and only if $a + d < c + b$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step rewrites with [Arithmetic on ℕ in ZFC](#st-thm-narith) and the [Equality laws in ZFC](#st-thm-eq). The hypotheses are $a + b' = a' + b$ and $c + d' = c' + d$.

*Part 1.* $(a + c) + (b' + d') = (a + b') + (c + d') = (a' + b) + (c' + d) = (a' + c') + (b + d)$.

*Part 2.* $b + a' = a + b'$ is the hypothesis $a + b' = a' + b$, rewritten.

*Part 3.* We change one pair at a time. First, $(ac + bd, ad + bc) \sim (a'c + b'd, a'd + b'c)$, since $(ac + bd) + (a'd + b'c) = (a + b')c + (b + a')d$ and $(a'c + b'd) + (ad + bc) = (a' + b)c + (b' + a)d$, which are equal because $a + b' = a' + b$. In the same way, $(a'c + b'd, a'd + b'c) \sim (a'c' + b'd', a'd' + b'c')$, using $c + d' = c' + d$. So part 3 holds by transitivity, from [Integer pairs](#st-lem-zrel).

*Part 4.* By [Order on ℕ in ZFC](#st-thm-nord), $x < y$ if and only if $x + k < y + k$: one direction is its part 3, and if $x + k < y + k$, then $x = y$ and $y < x$ are excluded, since they give $x + k = y + k$ and $y + k < x + k$, so $x < y$ by totality. Adding $b' + d'$ to both sides of $a + d < c + b$ gives $(a + b') + (d + d') = (a' + b) + (d + d')$ on the left and $(c + d') + (b + b') = (c' + d) + (b + b')$ on the right. So $a + d < c + b$ if and only if $(a' + d') + (b + d) < (c' + b') + (b + d)$, which holds if and only if $a' + d' < c' + b'$.

The last sentence follows from parts 1 to 4 by [Well-defined operations](#st-lem-wd), since $\sim$ is an equivalence relation by Integer pairs.
:::
::::

So $\mathbb Z$ is a quotient by [Integer pairs](#st-lem-zrel), and its operations and order are well defined by [Integer operations are well defined](#st-lem-zwd).

## ℤ is an ordered integral domain

In ZFC, the interface's [commutative ring](#if-def-cring) is a set $R$ with elements $0, 1 \in R$, binary operations $+$ and $\cdot$ on $R$ and a function $- : R \to R$ that satisfy its laws ({term}`function <Function in ZFC>`). The integers have one more property than a commutative ring: their order.

(st-def-ordring)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-ordered integral domain
```
:::
::::

(st-thm-z)=
::::{prf:theorem} ℤ is an ordered integral domain
:enumerated: false

With $0 := [0, 0]$, $1 := [1, 0]$ and the operations and order above ({term}`integer <Integer in ZFC>`, {term}`ordered integral domain`):

1. $\mathbb Z$ is an ordered integral domain;
2. for all $m, n \in \mathbb N$, $[m, 0] + [n, 0] = [m + n, 0]$ and $[m, 0] \cdot [n, 0] = [mn, 0]$, and $[m, 0] < [n, 0]$ if and only if $m < n$;
3. every integer is $[n, 0]$ or $-[n, 0] = [0, n]$ for some $n \in \mathbb N$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Every element of $\mathbb Z$ is $[a, b]$ for some $a, b \in \mathbb N$, and the operations act on these by [Integer operations are well defined](#st-lem-zwd). Two classes are equal when their pairs are related, by [Equivalence classes](#st-lem-class). So each law reduces to a law of $\mathbb N$, by [Arithmetic on ℕ in ZFC](#st-thm-narith), [Order on ℕ in ZFC](#st-thm-nord) and the [Equality laws in ZFC](#st-thm-eq).

*Part 2.* $[m, 0] + [n, 0] = [m + n, 0 + 0]$, $[m, 0] \cdot [n, 0] = [mn + 0 \cdot 0, m \cdot 0 + 0 \cdot n] = [mn, 0]$, and $[m, 0] < [n, 0]$ if and only if $m + 0 < n + 0$.

*Part 3.* By totality on $\mathbb N$, $b < a$, $a = b$ or $a < b$. If $b \le a$, then $a = b + n$ for some $n$, by part 2 of Order on ℕ in ZFC or with $n = 0$, and $[a, b] = [n, 0]$, since $a + 0 = n + b$. If $a < b$, then $[a, b] = [0, n]$ in the same way.

*Part 1, commutative ring.* $+$ is associative and commutative because $+$ on $\mathbb N$ is, entry by entry. $[0, 0] + [a, b] = [a, b]$. $-[a, b] + [a, b] = [b + a, a + b] = [0, 0]$, since $(b + a) + 0 = 0 + (a + b)$. $[1, 0] \cdot [a, b] = [1a + 0b, 1b + 0a] = [a, b]$. $[a, b] \cdot [c, d] = [ac + bd, ad + bc]$ and $[c, d] \cdot [a, b] = [ca + db, cb + da]$ are equal by commutativity on $\mathbb N$. For associativity and distributivity, expanding both sides with the laws of $\mathbb N$ gives the same pair. For example, $([a, b] \cdot [c, d]) \cdot [e, f]$ and $[a, b] \cdot ([c, d] \cdot [e, f])$ both have first entry $ace + adf + bcf + bde$ and second entry $acf + ade + bce + bdf$.

*Part 1, $0 \neq 1$.* $[0, 0] = [1, 0]$ would need $0 + 0 = 1 + 0$, so $0 = 1$, but $0 < 1$.

*Part 1, no zero divisors.* By part 3, a product of two integers is a product of $[m, 0]$ or $[0, m]$ with $[n, 0]$ or $[0, n]$, which is $[mn, 0]$ or $[0, mn]$ by the definition of $\cdot$. If it is $[0, 0]$, then $mn = 0$, so $m = 0$ or $n = 0$, and one of the two factors is $[0, 0]$.

*Part 1, strict total order.* $[a, b] < [a, b]$ would need $a + b < a + b$. If $a + d < c + b$ and $c + f < e + d$, then $(a + d) + (c + f) < (c + b) + (e + d)$, by part 3 of Order on ℕ in ZFC twice and transitivity, so $(a + f) + (c + d) < (e + b) + (c + d)$, and $a + f < e + b$ by cancellation, as in the proof of part 4 of Integer operations are well defined. For totality, $a + d < c + b$, $a + d = c + b$ or $c + b < a + d$ by totality on $\mathbb N$, and the middle case is $[a, b] = [c, d]$.

*Part 1, $x < y$ implies $x + z < y + z$.* If $a + d < c + b$, then $(a + e) + (d + f) < (c + e) + (b + f)$, by part 3 of Order on ℕ in ZFC.

*Part 1, $0 < x$ and $0 < y$ imply $0 < x \cdot y$.* $0 < [a, b]$ means $b < a$, so $[a, b] = [m, 0]$ with $m \neq 0$, and in the same way $y = [n, 0]$ with $n \neq 0$. Then $x \cdot y = [mn, 0]$ with $mn \neq 0$ by part 5 of Arithmetic on ℕ in ZFC, and $0 < mn$, so $0 < x \cdot y$.
:::
::::

Each natural number $n$ stands for the integer $[n, 0]$. By part 2 of [ℤ is an ordered integral domain](#st-thm-z), the natural numbers sit inside $\mathbb Z$ with their arithmetic and order.
