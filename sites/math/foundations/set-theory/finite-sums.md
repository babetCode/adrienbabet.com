---
title: "Finite sums"
subtitle: Finite sets, sums over them, and the laws of finite sums
label: page-set-theory-finite-sums
# subject: Set theory
description: "Finite sets in ZFC, whose elements can be listed by a natural number, and sums over them along such a list. This page proves that every list gives the same sum, by generalized commutativity, and proves the interface's items about finite disjoint unions, the laws of finite sums, sums over a disjoint union and picking one term."
---

A finite set is one whose elements can be listed as $e(0), \ldots, e(n - 1)$, and a sum over it adds up the values along such a list. The list is not unique, so the sum needs a proof that every list gives the same total: generalized commutativity. This page defines finite sets and their sums, proves that every list gives the same sum and the laws of finite sums, and proves the items [Finite sums are well defined](#interface-finite-sums-well-defined), [Finite disjoint unions](#interface-finite-disjoint-unions), [Laws of finite sums](#interface-finite-sum-laws), [Sums over a disjoint union](#interface-sums-over-disjoint-unions) and [Picking one term](#interface-picking-one-term) of the [interface](#page-foundations).

## Finite sets

A list of the elements of a set takes each element as its value exactly once.

(set-theory-def-bijection)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-bijection in zfc
```
:::
::::

(set-theory-def-finite-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-finite set in zfc
```
:::
::::

Since $n \subseteq \mathbb N$ by [Successors](#set-theory-lemma-successors), and $i < n$ means $i \in n$, the natural number $n$ is the set $\{i \in \mathbb N : i < n\} = \{0, 1, \ldots, n - 1\}$. So a bijection $e : n \to s$ lists the elements of $s$ as $e(0), \ldots, e(n - 1)$, which is what the interface's [finite set](#interface-def-finite-set) asks for. A finite set has only one number of elements: two lists of it have the same length. That follows from the pigeonhole principle.

(set-theory-lemma-pigeonhole)=
::::{prf:lemma} Pigeonhole principle {topics}`Pigeonhole principle, Finite set; number of elements`
:enumerated: false

For all $m, n \in \mathbb N$, if some bijection $f : n \to m$ exists, then $n = m$ ({term}`bijection <Bijection in ZFC>`, {term}`natural number <Natural number in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By [Induction](#set-theory-theorem-induction) on $n$, for every $m$. Every rewriting step uses the [Equality laws in ZFC](#set-theory-theorem-equality-laws). Recall that $i < n + 1$ if and only if $i < n$ or $i = n$.

If $f : 0 \to m$ is a bijection, then every $b \in m$ is $f(a)$ for some $a \in 0 = \emptyset$, so $m$ has no elements, and $m = 0$.

Let $f : n + 1 \to m$ be a bijection. Then $f(n) \in m$, so $m \neq 0$, and $m = m' + 1$ for some $m'$ by [Successors](#set-theory-lemma-successors). Let $k := f(n)$. We build a bijection $g : n \to m'$ by moving the value $m'$ of $f$, if $f$ takes it below $n$, to $k$. By [Functions by cases](#set-theory-lemma-functions-by-cases), let $g(i) := f(i)$ for the $i \in n$ with $f(i) \neq m'$, and $g(i) := k$ for the $i \in n$ with $f(i) = m'$.

- *$g$ maps into $m'$.* For $i \in n$, $f(i) \in m' + 1$, so $f(i) \in m'$ or $f(i) = m'$. In the second case $i \neq n$ and $f$ is injective, so $k = f(n) \neq m'$, and $k \in m'$.
- *$g$ is injective.* Let $g(i) = g(j)$ with $i \neq j$. If $f(i) \neq m'$ and $f(j) \neq m'$, then $f(i) = f(j)$, which contradicts injectivity. If $f(i) = m'$ and $f(j) = m'$, the same. If $f(i) \neq m'$ and $f(j) = m'$, then $f(i) = k = f(n)$ with $i \neq n$, again a contradiction.
- *$g$ is onto $m'$.* Let $b \in m'$. Then $b = f(a)$ for some $a \in n + 1$, and $b \neq m'$, since $m' \notin m'$ by Successors. If $a \neq n$, then $a \in n$ and $g(a) = b$. If $a = n$, then $b = k$. Since $m' \in m$, $m' = f(a')$ for some $a'$, and $a' \neq n$, since $f(n) = k \neq m'$. So $a' \in n$, and $g(a') = k = b$.

By the induction hypothesis, $n = m'$, so $n + 1 = m$.
:::
::::

## Sums below a natural number

A sum over $\{0, \ldots, n - 1\}$ adds the values one at a time, from $g(0)$ to $g(n - 1)$.

(set-theory-def-sum-below-natural-number)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-sum below a natural number in zfc
```
:::
::::

This definition is an instance of the [Recursion Theorem](#set-theory-theorem-recursion): $\sum_{i < n} g(i) := F(n)$ for the function $F : \mathbb N \to R$ with $F(0) = 0$ and $F(k + 1) = F(k) + g(k)$, taking $h_k(x) := x + g(k)$. So $\sum_{i < 3} g(i) = ((0 + g(0)) + g(1)) + g(2)$, and the values of $g$ at $i \ge n$ don't enter $\sum_{i < n} g(i)$. The sums below $n$ follow the laws of addition in $R$, and they let a sum be split at every point.

(set-theory-lemma-sums-below-natural-number)=
::::{prf:lemma} Sums below n {topics}`Finite sum; from 0 to n − 1`
:enumerated: false

For a commutative ring $R$, all $n, m \in \mathbb N$, all functions $g, h : \mathbb N \to R$, every function $f : \mathbb N \times \mathbb N \to R$ and every $a \in R$, all sums below $n$ or $m$ ({term}`sum below a natural number <Sum below a natural number in ZFC>`, {term}`commutative ring <Commutative ring in ZFC>`):

1. $\sum_{i < n + m} g(i) = \sum_{i < n} g(i) + \sum_{j < m} g(n + j)$;
2. $\sum (g + h) = \sum g + \sum h$ and $\sum -g = -\sum g$;
3. $a \cdot \sum g = \sum a \cdot g$ and $(\sum g) \cdot a = \sum g \cdot a$;
4. $\sum 0 = 0$;
5. $\sum_{i < n} \sum_{j < m} f(i, j) = \sum_{j < m} \sum_{i < n} f(i, j)$;
6. if $g(i) = h(i)$ for every $i < n$, then $\sum_{i < n} g(i) = \sum_{i < n} h(i)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Each part is by [Induction](#set-theory-theorem-induction), on $m$ for part 1 and on $n$ for the others, using the two equations of the definition, the laws of a commutative ring, [Arithmetic on ℕ in ZFC](#set-theory-theorem-natural-number-arithmetic) and the [Equality laws in ZFC](#set-theory-theorem-equality-laws). In each, the case $0$ reads $0 = 0 + 0$, $0 = a \cdot 0$ or $0 = 0$.

*Part 1.* $\sum_{i < n + (m + 1)} g(i) = \sum_{i < (n + m) + 1} g(i) = \sum_{i < n + m} g(i) + g(n + m) = \sum_{i < n} g(i) + \sum_{j < m} g(n + j) + g(n + m) = \sum_{i < n} g(i) + \sum_{j < m + 1} g(n + j)$.

*Part 2.* $\sum_{i < n + 1} (g + h)(i) = \sum_{i < n} g(i) + \sum_{i < n} h(i) + g(n) + h(n) = \sum_{i < n + 1} g(i) + \sum_{i < n + 1} h(i)$, rearranging by associativity and commutativity of $+$. And $-\sum_{i < n + 1} g(i) = -\sum_{i < n} g(i) + -g(n)$, since $-(x + y) = -x + -y$ in a commutative ring.

*Part 3.* $a \cdot \sum_{i < n + 1} g(i) = a \cdot \sum_{i < n} g(i) + a \cdot g(n)$ by distributivity, and the same on the right.

*Part 4.* $\sum_{i < n + 1} 0 = 0 + 0 = 0$.

*Part 5.* The function $i \mapsto \sum_{j < m} f(i, j)$ on $\mathbb N$ is the set of the pairs $(i, x) \in \mathbb N \times R$ with $x = \sum_{j < m} f(i, j)$. By part 2, $\sum_{i < n + 1} \sum_{j < m} f(i, j) = \sum_{j < m} \sum_{i < n} f(i, j) + \sum_{j < m} f(n, j) = \sum_{j < m} \sum_{i < n + 1} f(i, j)$.

*Part 6.* If $g(i) = h(i)$ for every $i < n + 1$, then also for every $i < n$, so $\sum_{i < n + 1} g(i) = \sum_{i < n} h(i) + g(n) = \sum_{i < n + 1} h(i)$.
:::
::::

The order in which the values are added doesn't change the sum. A bijection $\sigma : n \to n$ reorders $\{0, \ldots, n - 1\}$, and $g'$ lists the values of $g$ in the new order.

(set-theory-lemma-generalized-commutativity)=
::::{prf:lemma} Generalized commutativity {topics}`Finite sum; in every order`
:enumerated: false

For every $n \in \mathbb N$, every bijection $\sigma : n \to n$ and all functions $g, g' : \mathbb N \to R$ to a commutative ring with $g'(i) = g(\sigma(i))$ for every $i < n$: $\sum_{i < n} g'(i) = \sum_{i < n} g(i)$ ({term}`sum below a natural number <Sum below a natural number in ZFC>`, {term}`bijection <Bijection in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By [Induction](#set-theory-theorem-induction) on $n$, for every $\sigma$, $g$ and $g'$. Every rewriting step uses the [Equality laws in ZFC](#set-theory-theorem-equality-laws), and the facts about $<$ and $+$ on $\mathbb N$ come from [Order on ℕ in ZFC](#set-theory-theorem-natural-number-order) and [Arithmetic on ℕ in ZFC](#set-theory-theorem-natural-number-arithmetic). For $n = 0$, both sums are $0$.

Let $\sigma : n + 1 \to n + 1$ be a bijection, and let $k$ be the one element of $n + 1$ with $\sigma(k) = n$. Then $k \le n$, so $n = k + d$ for some $d \in \mathbb N$. By [Sums below n](#set-theory-lemma-sums-below-natural-number), part 1, applied twice,

$$\textstyle\sum_{i < n + 1} g'(i) = \sum_{i < k} g'(i) + g'(k) + \sum_{j < d} g'(k + 1 + j).$$

We remove the term at $k$ and close the gap. By [Functions by cases](#set-theory-lemma-functions-by-cases), let $\tau : n \to n$ have $\tau(i) := \sigma(i)$ for $i < k$ and $\tau(i) := \sigma(i + 1)$ for $k \le i < n$, and let $g'' : \mathbb N \to R$ have $g''(i) := g'(i)$ for $i < k$ and $g''(i) := g'(i + 1)$ for $i \ge k$.

- *$\tau$ maps into $n$.* The arguments $i$ and $i + 1$ used are in $n + 1$ and differ from $k$, so their values under $\sigma$ differ from $\sigma(k) = n$.
- *$\tau$ is injective*, since $\sigma$ is, and since the function that sends $i$ to $i$ for $i < k$ and to $i + 1$ for $i \ge k$ is injective: $i < k \le j$ gives $i < j + 1$.
- *$\tau$ is onto $n$.* Let $b \in n$. Then $b = \sigma(a)$ for some $a \in n + 1$ with $a \neq k$. If $a < k$, then $\tau(a) = b$. If $k < a$, then $a \neq 0$, so $a = i + 1$ for some $i$ by [Successors](#set-theory-lemma-successors), with $k \le i < n$, and $\tau(i) = b$.

So $\tau$ is a bijection, and $g''(i) = g(\tau(i))$ for every $i < n$. By the induction hypothesis, $\sum_{i < n} g''(i) = \sum_{i < n} g(i)$. By Sums below n, parts 1 and 6, $\sum_{i < n} g''(i) = \sum_{i < k} g'(i) + \sum_{j < d} g'(k + 1 + j)$. Since $g'(k) = g(\sigma(k)) = g(n)$,

$$\textstyle\sum_{i < n + 1} g'(i) = \sum_{i < n} g''(i) + g(n) = \sum_{i < n} g(i) + g(n) = \sum_{i < n + 1} g(i).$$
:::
::::

## Sums over finite sets

A sum over a finite set $s$ lists $s$ by a bijection $e : n \to s$ and sums along the list. A sum below $n$ is defined for functions on all of $\mathbb N$, so the values $f(e(i))$ for $i < n$ are extended to $\mathbb N$ by $0$.

(set-theory-def-finite-sum)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-finite sum in zfc
```
:::
::::

The function $g$ in this definition exists by [Functions by cases](#set-theory-lemma-functions-by-cases), since $n = \{i \in \mathbb N : i < n\}$. Its sum below $n$ is the interface's $s_n$, with $s_0 = 0$ and $s_{k + 1} = s_k + f(e(k))$, so the sum along $e$ is the interface's [finite sum](#interface-def-finite-sum) along $e$. The sum doesn't depend on the list $e$.

(set-theory-theorem-finite-sums-well-defined)=
::::{prf:theorem} Finite sums are well defined in ZFC {topics}`Finite sum; is well defined`
:enumerated: false

For a finite set $s$, bijections $e : n \to s$ and $e' : n' \to s$, and every function $f : s \to R$ to a commutative ring: $n = n'$, and the sum of $f$ over $s$ along $e$ equals the sum of $f$ over $s$ along $e'$ ({term}`finite sum <Finite sum in ZFC>`, {term}`bijection <Bijection in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step uses the [Equality laws in ZFC](#set-theory-theorem-equality-laws). Let $\sigma$ be the set of the pairs $(i, j) \in n \times n'$ with $e(i) = e'(j)$. Each $i \in n$ has exactly one such $j$, since $e'$ is a bijection, so $\sigma$ is a function $n \to n'$ with $e(i) = e'(\sigma(i))$. It is a bijection: $\sigma(i) = \sigma(i')$ gives $e(i) = e(i')$, so $i = i'$; and each $j \in n'$ is $\sigma(i)$ for the $i$ with $e(i) = e'(j)$, which exists since $e$ is a bijection. So $n = n'$ by the [Pigeonhole principle](#set-theory-lemma-pigeonhole).

Let $g$ and $g'$ be the functions of the definition for $e$ and for $e'$. For $i < n$, $g(i) = f(e(i)) = f(e'(\sigma(i))) = g'(\sigma(i))$, with $\sigma$ a bijection $n \to n$. So $\sum_{i < n} g(i) = \sum_{i < n} g'(i)$ by [Generalized commutativity](#set-theory-lemma-generalized-commutativity), with the roles of its $g$ and $g'$ taken by $g'$ and $g$.
:::
::::

So we write $\sum_{x \in s} f(x)$ without naming the list, and [Finite sums are well defined in ZFC](#set-theory-theorem-finite-sums-well-defined) proves the item [Finite sums are well defined](#interface-finite-sums-well-defined) of the interface.

(set-theory-theorem-finite-disjoint-unions)=
::::{prf:theorem} Finite disjoint unions in ZFC {topics}`Finite set; disjoint union`
:enumerated: false

For all finite sets $A$ and $B$, $A \sqcup B$ is finite: if $e : n \to A$ and $e' : m \to B$ are bijections, then the function $h : n + m \to A \sqcup B$ with $h(i) = \iota_1(e(i))$ for $i < n$ and $h(n + j) = \iota_2(e'(j))$ for $j < m$ is a bijection ({term}`finite set <Finite set in ZFC>`, {term}`disjoint union <Disjoint union in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step uses the [Equality laws in ZFC](#set-theory-theorem-equality-laws), and the facts about $<$ and $+$ on $\mathbb N$ come from [Order on ℕ in ZFC](#set-theory-theorem-natural-number-order) and [Arithmetic on ℕ in ZFC](#set-theory-theorem-natural-number-arithmetic). Each $i \in n + m$ with $n \le i$ is $n + j$ for exactly one $j$, and then $j < m$, since $n + j < n + m$. So by [Functions by cases](#set-theory-lemma-functions-by-cases), $h$ is a function on $n + m$, and $h(i) \in A \sqcup B$. The rest uses [Disjoint unions in ZFC](#set-theory-theorem-disjoint-unions).

*$h$ is injective.* $h(i)$ is a value of $\iota_1$ for $i < n$ and a value of $\iota_2$ for $i \ge n$, and no $\iota_1(a)$ equals an $\iota_2(b)$. If $\iota_1(e(i)) = \iota_1(e(i'))$, then $e(i) = e(i')$, so $i = i'$. If $\iota_2(e'(j)) = \iota_2(e'(j'))$, then $j = j'$, so $n + j = n + j'$.

*$h$ is onto $A \sqcup B$.* Every element of $A \sqcup B$ is $\iota_1(a)$ or $\iota_2(b)$. Then $a = e(i)$ for some $i < n$, and $h(i) = \iota_1(a)$; or $b = e'(j)$ for some $j < m$, and $h(n + j) = \iota_2(b)$.
:::
::::

This proves the item [Finite disjoint unions](#interface-finite-disjoint-unions) of the interface.

(set-theory-theorem-finite-sum-laws)=
::::{prf:theorem} Laws of finite sums in ZFC {topics}`Finite sum; laws`
:enumerated: false

For a commutative ring $R$, all finite sets $s$ and $t$, all functions $f, g : s \to R$, every family $(h_x)_{x \in s}$ of functions $h_x : t \to R$ and every $a \in R$ ({term}`finite sum <Finite sum in ZFC>`, {term}`commutative ring <Commutative ring in ZFC>`):

1. $\sum_{x \in s} (f(x) + g(x)) = \sum_{x \in s} f(x) + \sum_{x \in s} g(x)$, $\sum_{x \in s} (-f(x)) = -\sum_{x \in s} f(x)$ and $\sum_{x \in s} (f(x) + (-g(x))) = \sum_{x \in s} f(x) + (-\sum_{x \in s} g(x))$;
2. $a \cdot \sum_{x \in s} f(x) = \sum_{x \in s} a \cdot f(x)$ and $(\sum_{x \in s} f(x)) \cdot a = \sum_{x \in s} f(x) \cdot a$;
3. $\sum_{x \in s} 0 = 0$;
4. $\sum_{x \in s} \sum_{y \in t} h_x(y) = \sum_{y \in t} \sum_{x \in s} h_x(y)$;
5. if $f(x) = g(x)$ for every $x \in s$, then $\sum_{x \in s} f(x) = \sum_{x \in s} g(x)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step uses the [Equality laws in ZFC](#set-theory-theorem-equality-laws). Fix bijections $e : n \to s$ and $e' : m \to t$; by [Finite sums are well defined in ZFC](#set-theory-theorem-finite-sums-well-defined), every sum over $s$ or over $t$ is its sum along $e$ or along $e'$. Let $G, H : \mathbb N \to R$ be the functions of the definition for $f$ and $g$ along $e$, with $G(i) = f(e(i))$ and $H(i) = g(e(i))$ for $i < n$.

*Parts 1 to 3.* The sum of $x \mapsto f(x) + g(x)$ along $e$ is the sum below $n$ of a function with the value $f(e(i)) + g(e(i)) = G(i) + H(i)$ at each $i < n$. So it is $\sum_{i < n} (G + H)(i)$ by part 6 of [Sums below n](#set-theory-lemma-sums-below-natural-number), which is $\sum_{i < n} G(i) + \sum_{i < n} H(i)$ by part 2. In the same way, $-G$, $a \cdot G$, $G \cdot a$ and the function $0$ give $\sum -f$, $\sum a \cdot f$, $\sum f \cdot a$ and $\sum 0$, by parts 2 to 4 of Sums below n. The third equation of part 1 is the first applied to $f$ and $x \mapsto -g(x)$, followed by the second.

*Part 4.* Each element of $\mathbb N \times \mathbb N$ is $(i, j)$ for exactly one $i$ and one $j$, by [Ordered pairs](#set-theory-theorem-ordered-pairs). So by [Functions by cases](#set-theory-lemma-functions-by-cases), some $K : \mathbb N \times \mathbb N \to R$ has $K(i, j) = h_{e(i)}(e'(j))$ for $i < n$ and $j < m$, and $K(i, j) = 0$ otherwise. For $i < n$, $\sum_{y \in t} h_{e(i)}(y) = \sum_{j < m} K(i, j)$, by the definition along $e'$ and part 6 of Sums below n. So $\sum_{x \in s} \sum_{y \in t} h_x(y) = \sum_{i < n} \sum_{j < m} K(i, j)$, by the definition along $e$, applied to the function $x \mapsto \sum_{y \in t} h_x(y)$, and part 6 of Sums below n. In the same way, $\sum_{y \in t} \sum_{x \in s} h_x(y) = \sum_{j < m} \sum_{i < n} K(i, j)$, and the two are equal by Sums below n, part 5.

*Part 5.* If $f(x) = g(x)$ for every $x \in s$, then $G(i) = H(i)$ for every $i < n$, so both sums are $\sum_{i < n} G(i)$, by part 6 of Sums below n.
:::
::::

The interface's [subtraction](#interface-def-subtraction) writes $a + (-b)$ as $a - b$, so [Laws of finite sums in ZFC](#set-theory-theorem-finite-sum-laws) proves the item [Laws of finite sums](#interface-finite-sum-laws) of the interface.

(set-theory-theorem-sums-over-disjoint-unions)=
::::{prf:theorem} Sums over a disjoint union in ZFC {topics}`Finite sum; over a disjoint union`
:enumerated: false

For all finite sets $A$ and $B$ and every function $f : A \sqcup B \to R$ to a commutative ring, $\sum_{x \in A \sqcup B} f(x) = \sum_{a \in A} f(\iota_1(a)) + \sum_{b \in B} f(\iota_2(b))$ ({term}`finite sum <Finite sum in ZFC>`, {term}`disjoint union <Disjoint union in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step uses the [Equality laws in ZFC](#set-theory-theorem-equality-laws). Take bijections $e : n \to A$ and $e' : m \to B$, and the bijection $h : n + m \to A \sqcup B$ of [Finite disjoint unions in ZFC](#set-theory-theorem-finite-disjoint-unions). By [Finite sums are well defined in ZFC](#set-theory-theorem-finite-sums-well-defined), the three sums can be computed along $h$, $e$ and $e'$. Let $G : \mathbb N \to R$ be the function of the definition for $f$ along $h$. Then $\sum_{x \in A \sqcup B} f(x) = \sum_{i < n + m} G(i) = \sum_{i < n} G(i) + \sum_{j < m} G(n + j)$, by part 1 of [Sums below n](#set-theory-lemma-sums-below-natural-number). For $i < n$, $G(i) = f(\iota_1(e(i)))$, so the first sum is $\sum_{a \in A} f(\iota_1(a))$, by the definition along $e$ and part 6 of Sums below n. For $j < m$, $G(n + j) = f(\iota_2(e'(j)))$, so the second sum is $\sum_{b \in B} f(\iota_2(b))$, by the definition along $e'$, applied with the function $j \mapsto G(n + j)$, and part 6 of Sums below n.
:::
::::

This proves the item [Sums over a disjoint union](#interface-sums-over-disjoint-unions) of the interface.

(set-theory-theorem-picking-one-term)=
::::{prf:theorem} Picking one term in ZFC {topics}`Finite sum; picking one term`
:enumerated: false

For a finite set $I$, every $i \in I$ and every function $f : I \to R$ to a commutative ring, $\sum_{j \in I} \begin{cases} f(j) & \text{if } j = i, \\ 0 & \text{otherwise} \end{cases} = f(i)$ ({term}`finite sum <Finite sum in ZFC>`, {term}`definition by cases <Definition by cases in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step uses the [Equality laws in ZFC](#set-theory-theorem-equality-laws). Take a bijection $e : n \to I$, along which the sum can be computed by [Finite sums are well defined in ZFC](#set-theory-theorem-finite-sums-well-defined); let $k < n$ be the index with $e(k) = i$, and let $G : \mathbb N \to R$ be the function of the definition along $e$, so that $G(l)$ is the value by cases at $j = e(l)$ for $l < n$. By [Definition by cases in ZFC](#set-theory-theorem-definition-by-cases), $G(k) = f(i)$, and $G(l) = 0$ for every $l < n$ with $l \neq k$, since then $e(l) \neq e(k) = i$.

We show by [Induction](#set-theory-theorem-induction) on $N$ that for every $N \le n$, $\sum_{l < N} G(l)$ is $G(k)$ if $k < N$ and $0$ otherwise. For $N = 0$ the sum is $0$, and no $k$ is below $0$. If $N + 1 \le n$, then $N < n$ by [Order on ℕ in ZFC](#set-theory-theorem-natural-number-order), and $\sum_{l < N + 1} G(l) = \sum_{l < N} G(l) + G(N)$. If $N = k$, then $k < N$ is false, so this is $0 + G(k)$, and $k < N + 1$. If $N \neq k$, then $G(N) = 0$, and $k < N + 1$ if and only if $k < N$. With $N = n$, the sum is $G(k) = f(i)$, since $k < n$.
:::
::::

This proves the item [Picking one term](#interface-picking-one-term) of the interface, and completes the set-theory foundation: every item of the interface has a proof in ZFC.
