---
title: "Finite sums"
---

A finite set is one whose elements can be listed as $e(0), \ldots, e(n - 1)$, and a sum over it adds up the values along such a list. The list is not unique, so the definition of the sum needs a proof that every list gives the same total: generalized commutativity. This page defines finite sets and their sums, proves that proof and the laws of finite sums, and proves the items [Finite disjoint unions](#if-finset), [Laws of finite sums](#if-fsum), [Sums over a disjoint union](#if-sumdisj) and [Picking one term](#if-sumpick) of the [interface](../../foundations.md).

## Finite sets

(st-def-finite)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-finite set in zfc
```
:::
::::

A finite set has only one number of elements: two lists of it have the same length. That follows from the pigeonhole principle.

(st-lem-pigeon)=
::::{prf:lemma} Pigeonhole principle
:enumerated: false

For all $m, n \in \mathbb N$, if some bijection $f : n \to m$ exists, then $n = m$ ({term}`finite set <Finite set in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By [Induction](#st-thm-ind) on $n$, for every $m$. Every rewriting step uses the [Equality laws in ZFC](#st-thm-eq). Recall that $i < n + 1$ if and only if $i < n$ or $i = n$.

If $f : 0 \to m$ is a bijection, then every $b \in m$ is $f(a)$ for some $a \in 0 = \emptyset$, so $m$ has no elements, and $m = 0$.

Let $f : n + 1 \to m$ be a bijection. Then $f(n) \in m$, so $m \neq 0$, and $m = m' + 1$ for some $m'$ by [Successors](#st-lem-succ). Let $k := f(n)$. We build a bijection $g : n \to m'$ by moving the value $m'$ of $f$, if $f$ takes it below $n$, to $k$. By [Functions by cases](#st-lem-fcases), let $g(i) := f(i)$ for the $i \in n$ with $f(i) \neq m'$, and $g(i) := k$ for the $i \in n$ with $f(i) = m'$.

- *$g$ maps into $m'$.* For $i \in n$, $f(i) \in m' + 1$, so $f(i) \in m'$ or $f(i) = m'$. In the second case $i \neq n$ and $f$ is injective, so $k = f(n) \neq m'$, and $k \in m'$.
- *$g$ is injective.* Let $g(i) = g(j)$ with $i \neq j$. If $f(i) \neq m'$ and $f(j) \neq m'$, then $f(i) = f(j)$, which contradicts injectivity. If $f(i) = m'$ and $f(j) = m'$, the same. If $f(i) \neq m'$ and $f(j) = m'$, then $f(i) = k = f(n)$ with $i \neq n$, again a contradiction.
- *$g$ is onto $m'$.* Let $b \in m'$. Then $b = f(a)$ for some $a \in n + 1$, and $b \neq m'$, since $m' \notin m'$ by Successors. If $a \neq n$, then $a \in n$ and $g(a) = b$. If $a = n$, then $b = k$. Since $m' \in m$, $m' = f(a')$ for some $a'$, and $a' \neq n$, since $f(n) = k \neq m'$. So $a' \in n$, and $g(a') = k = b$.

By the induction hypothesis, $n = m'$, so $n + 1 = m$.
:::
::::

## Sums below a natural number

A sum over $\{0, \ldots, n - 1\}$ adds the values one at a time, from $g(0)$ to $g(n - 1)$.

(st-def-nsum)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-sum below a natural number in zfc
```
:::
::::

This definition is an instance of the [Recursion Theorem](#st-thm-rec): $\sum_{i < n} g(i) := F(n)$ for the function $F : \mathbb N \to R$ with $F(0) = 0$ and $F(k + 1) = F(k) + g(k)$, taking $h(k, x) := x + g(k)$. The sums below $n$ follow the laws of addition in $R$, and they let a sum be split at any point.

(st-lem-nsum)=
::::{prf:lemma} Sums below n
:enumerated: false

For a commutative ring $R$, all $n, m \in \mathbb N$, all functions $g, h : \mathbb N \to R$, every function $f : \mathbb N \times \mathbb N \to R$ and every $a \in R$, all sums below $n$ or $m$ ({term}`sum below a natural number <Sum below a natural number in ZFC>`):

1. $\sum_{i < n + m} g(i) = \sum_{i < n} g(i) + \sum_{j < m} g(n + j)$;
2. $\sum (g + h) = \sum g + \sum h$ and $\sum -g = -\sum g$;
3. $a \cdot \sum g = \sum a \cdot g$ and $(\sum g) \cdot a = \sum g \cdot a$;
4. $\sum 0 = 0$;
5. $\sum_{i < n} \sum_{j < m} f(i, j) = \sum_{j < m} \sum_{i < n} f(i, j)$;
6. if $g(i) = h(i)$ for every $i < n$, then $\sum_{i < n} g(i) = \sum_{i < n} h(i)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Each part is by [Induction](#st-thm-ind), on $m$ for part 1 and on $n$ for the others, using the two equations of the definition, the laws of a commutative ring, [Arithmetic on ℕ in ZFC](#st-thm-narith) and the [Equality laws in ZFC](#st-thm-eq). In each, the case $0$ reads $0 = 0 + 0$, $0 = a \cdot 0$ or $0 = 0$.

*Part 1.* $\sum_{i < n + (m + 1)} g(i) = \sum_{i < (n + m) + 1} g(i) = \sum_{i < n + m} g(i) + g(n + m) = \sum_{i < n} g(i) + \sum_{j < m} g(n + j) + g(n + m) = \sum_{i < n} g(i) + \sum_{j < m + 1} g(n + j)$.

*Part 2.* $\sum_{i < n + 1} (g + h)(i) = \sum_{i < n} g(i) + \sum_{i < n} h(i) + g(n) + h(n) = \sum_{i < n + 1} g(i) + \sum_{i < n + 1} h(i)$, rearranging by associativity and commutativity of $+$. And $-\sum_{i < n + 1} g(i) = -\sum_{i < n} g(i) + -g(n)$, since $-(x + y) = -x + -y$ in a commutative ring.

*Part 3.* $a \cdot \sum_{i < n + 1} g(i) = a \cdot \sum_{i < n} g(i) + a \cdot g(n)$ by distributivity, and the same on the right.

*Part 4.* $\sum_{i < n + 1} 0 = 0 + 0 = 0$.

*Part 5.* The function $i \mapsto \sum_{j < m} f(i, j)$ on $\mathbb N$ is the set of the pairs $(i, x) \in \mathbb N \times R$ with $x = \sum_{j < m} f(i, j)$. By part 2, $\sum_{i < n + 1} \sum_{j < m} f(i, j) = \sum_{j < m} \sum_{i < n} f(i, j) + \sum_{j < m} f(n, j) = \sum_{j < m} \sum_{i < n + 1} f(i, j)$.

*Part 6.* If $g(i) = h(i)$ for every $i < n + 1$, then also for every $i < n$, so $\sum_{i < n + 1} g(i) = \sum_{i < n} h(i) + g(n) = \sum_{i < n + 1} h(i)$.
:::
::::

The order in which the values are added doesn't change the sum. A bijection $\sigma : n \to n$ reorders $\{0, \ldots, n - 1\}$, and $g'$ lists the values of $g$ in the new order.

(st-lem-gencomm)=
::::{prf:lemma} Generalized commutativity
:enumerated: false

For every $n \in \mathbb N$, every bijection $\sigma : n \to n$ and all functions $g, g' : \mathbb N \to R$ to a commutative ring with $g'(i) = g(\sigma(i))$ for every $i < n$: $\sum_{i < n} g'(i) = \sum_{i < n} g(i)$ ({term}`sum below a natural number <Sum below a natural number in ZFC>`, {term}`finite set <Finite set in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By [Induction](#st-thm-ind) on $n$, for every $\sigma$, $g$ and $g'$. Every rewriting step uses the [Equality laws in ZFC](#st-thm-eq), and the facts about $<$ and $+$ on $\mathbb N$ come from [Order on ℕ in ZFC](#st-thm-nord) and [Arithmetic on ℕ in ZFC](#st-thm-narith). For $n = 0$, both sums are $0$.

Let $\sigma : n + 1 \to n + 1$ be a bijection, and let $k$ be the one element of $n + 1$ with $\sigma(k) = n$. Then $k \le n$, so $n = k + d$ for some $d \in \mathbb N$. By [Sums below n](#st-lem-nsum), part 1, applied twice,

$$\textstyle\sum_{i < n + 1} g'(i) = \sum_{i < k} g'(i) + g'(k) + \sum_{j < d} g'(k + 1 + j).$$

We remove the term at $k$ and close the gap. By [Functions by cases](#st-lem-fcases), let $\tau : n \to n$ have $\tau(i) := \sigma(i)$ for $i < k$ and $\tau(i) := \sigma(i + 1)$ for $k \le i < n$, and let $g'' : \mathbb N \to R$ have $g''(i) := g'(i)$ for $i < k$ and $g''(i) := g'(i + 1)$ for $i \ge k$.

- *$\tau$ maps into $n$.* The arguments $i$ and $i + 1$ used are in $n + 1$ and differ from $k$, so their values under $\sigma$ differ from $\sigma(k) = n$.
- *$\tau$ is injective*, since $\sigma$ is and $i \mapsto i$ for $i < k$, $i \mapsto i + 1$ for $i \ge k$ is injective: $i < k \le j$ gives $i < j + 1$.
- *$\tau$ is onto $n$.* Let $b \in n$. Then $b = \sigma(a)$ for some $a \in n + 1$ with $a \neq k$. If $a < k$, then $\tau(a) = b$. If $k < a$, then $a \neq 0$, so $a = i + 1$ for some $i$ by [Successors](#st-lem-succ), with $k \le i < n$, and $\tau(i) = b$.

So $\tau$ is a bijection, and $g''(i) = g(\tau(i))$ for every $i < n$. By the induction hypothesis, $\sum_{i < n} g''(i) = \sum_{i < n} g(i)$. By Sums below n, parts 1 and 6, $\sum_{i < n} g''(i) = \sum_{i < k} g'(i) + \sum_{j < d} g'(k + 1 + j)$. Since $g'(k) = g(\sigma(k)) = g(n)$,

$$\textstyle\sum_{i < n + 1} g'(i) = \sum_{i < n} g''(i) + g(n) = \sum_{i < n} g(i) + g(n) = \sum_{i < n + 1} g(i).$$
:::
::::

## Sums over finite sets

A sum over a finite set $s$ lists $s$ by a bijection $e : n \to s$ and sums along the list. A sum below $n$ is defined for functions on all of $\mathbb N$, so the values of $f \circ e$ are extended to $\mathbb N$ by any function $g$, whose values from $n$ on don't enter the sum.

(st-def-fsum)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-finite sum in zfc
```
:::
::::

*Such a $g$ exists.* Since $n \subseteq \mathbb N$ by [Successors](#st-lem-succ), $n = \{i \in \mathbb N : i < n\}$. So by [Functions by cases](#st-lem-fcases), the function $g$ with $g(i) := f(e(i))$ for $i < n$ and $g(i) := 0$ otherwise is a function $\mathbb N \to R$.

*The sum doesn't depend on $n$, $e$ and $g$.* Let $e : n \to s$ and $e' : n' \to s$ be bijections, and $g, g' : \mathbb N \to R$ have $g(i) = f(e(i))$ for $i < n$ and $g'(i) = f(e'(i))$ for $i < n'$. The inverse $e'^{-1} := \{(x, j) \in s \times n' : (j, x) \in e'\}$ is a bijection $s \to n'$, by [Ordered pairs](#st-thm-opair), so $\sigma := e'^{-1} \circ e$ is a bijection $n \to n'$, and $n = n'$ by the [Pigeonhole principle](#st-lem-pigeon). For $i < n$, $g(i) = f(e(i)) = f(e'(\sigma(i))) = g'(\sigma(i))$, so $\sum_{i < n} g(i) = \sum_{i < n} g'(i)$ by [Generalized commutativity](#st-lem-gencomm), with the [Equality laws in ZFC](#st-thm-eq).

(st-thm-finset)=
::::{prf:theorem} Finite disjoint unions in ZFC
:enumerated: false

For all finite sets $\alpha$ and $\beta$, $\alpha \oplus \beta$ is finite: if $e : n \to \alpha$ and $e' : m \to \beta$ are bijections, then the function $h : n + m \to \alpha \oplus \beta$ with $h(i) = \mathtt{inl}\,e(i)$ for $i < n$ and $h(n + j) = \mathtt{inr}\,e'(j)$ for $j < m$ is a bijection ({term}`finite set <Finite set in ZFC>`, {term}`disjoint union <Disjoint union in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step uses the [Equality laws in ZFC](#st-thm-eq), and the facts about $<$ and $+$ on $\mathbb N$ come from [Order on ℕ in ZFC](#st-thm-nord) and [Arithmetic on ℕ in ZFC](#st-thm-narith). Each $i \in n + m$ with $n \le i$ is $n + j$ for exactly one $j$, and then $j < m$, since $n + j < n + m$. So by [Functions by cases](#st-lem-fcases), $h$ is a function on $n + m$, and $h(i) \in \alpha \oplus \beta$. The rest uses [Disjoint unions in ZFC](#st-thm-disj).

*$h$ is injective.* $h(i)$ is an `inl` for $i < n$ and an `inr` for $i \ge n$, and no `inl a` equals an `inr b`. If $\mathtt{inl}\,e(i) = \mathtt{inl}\,e(i')$, then $e(i) = e(i')$, so $i = i'$. If $\mathtt{inr}\,e'(j) = \mathtt{inr}\,e'(j')$, then $j = j'$, so $n + j = n + j'$.

*$h$ is onto $\alpha \oplus \beta$.* Every element of $\alpha \oplus \beta$ is `inl a` or `inr b`. Then $a = e(i)$ for some $i < n$, and $h(i) = \mathtt{inl}\,a$; or $b = e'(j)$ for some $j < m$, and $h(n + j) = \mathtt{inr}\,b$.
:::
::::

This proves the item [Finite disjoint unions](#if-finset) of the interface.

(st-thm-fsum)=
::::{prf:theorem} Laws of finite sums in ZFC
:enumerated: false

For a commutative ring $R$, all finite sets $s$ and $t$, all functions $f, g : s \to R$, every function $F : s \times t \to R$ and every $a \in R$ ({term}`finite sum <Finite sum in ZFC>`):

1. $\sum_{x \in s} (f(x) + g(x)) = \sum_{x \in s} f(x) + \sum_{x \in s} g(x)$, $\sum_{x \in s} -f(x) = -\sum_{x \in s} f(x)$ and $\sum_{x \in s} (f(x) - g(x)) = \sum_{x \in s} f(x) - \sum_{x \in s} g(x)$;
2. $a \cdot \sum_{x \in s} f(x) = \sum_{x \in s} a \cdot f(x)$ and $(\sum_{x \in s} f(x)) \cdot a = \sum_{x \in s} f(x) \cdot a$;
3. $\sum_{x \in s} 0 = 0$;
4. $\sum_{x \in s} \sum_{y \in t} F(x, y) = \sum_{y \in t} \sum_{x \in s} F(x, y)$;
5. if $f(x) = g(x)$ for every $x \in s$, then $\sum_{x \in s} f(x) = \sum_{x \in s} g(x)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step uses the [Equality laws in ZFC](#st-thm-eq). Fix bijections $e : n \to s$ and $e' : m \to t$, and functions $G, H : \mathbb N \to R$ with $G(i) = f(e(i))$ and $H(i) = g(e(i))$ for $i < n$, as in the definition.

*Parts 1 to 3.* $G + H$ has the value $(f + g)(e(i))$ at each $i < n$, so $\sum_{x \in s} (f(x) + g(x)) = \sum_{i < n} (G + H)(i)$, which is $\sum_{i < n} G(i) + \sum_{i < n} H(i)$ by [Sums below n](#st-lem-nsum). In the same way, $-G$, $a \cdot G$, $G \cdot a$ and the function $0$ give $\sum -f$, $\sum a \cdot f$, $\sum f \cdot a$ and $\sum 0$. And $f - g = f + (-g)$.

*Part 4.* Each element of $\mathbb N \times \mathbb N$ is $(i, j)$ for exactly one $i$ and one $j$, by [Ordered pairs](#st-thm-opair). So by [Functions by cases](#st-lem-fcases), some $K : \mathbb N \times \mathbb N \to R$ has $K(i, j) = F(e(i), e'(j))$ for $i < n$ and $j < m$, and $K(i, j) = 0$ otherwise. For $i < n$, $\sum_{y \in t} F(e(i), y) = \sum_{j < m} K(i, j)$, by the definition with $e'$. So $\sum_{x \in s} \sum_{y \in t} F(x, y) = \sum_{i < n} \sum_{j < m} K(i, j)$, by the definition with $e$ and the function $i \mapsto \sum_{j < m} K(i, j)$. In the same way, $\sum_{y \in t} \sum_{x \in s} F(x, y) = \sum_{j < m} \sum_{i < n} K(i, j)$, and the two are equal by Sums below n, part 5.

*Part 5.* If $f(x) = g(x)$ for every $x \in s$, then $G(i) = g(e(i))$ for $i < n$ as well, so both sums are $\sum_{i < n} G(i)$.
:::
::::

This proves the item [Laws of finite sums](#if-fsum) of the interface.

(st-thm-sumdisj)=
::::{prf:theorem} Sums over a disjoint union in ZFC
:enumerated: false

For all finite sets $\alpha$ and $\beta$ and every function $f : \alpha \oplus \beta \to R$ to a commutative ring, $\sum_{x \in \alpha \oplus \beta} f(x) = \sum_{a \in \alpha} f(\mathtt{inl}\,a) + \sum_{b \in \beta} f(\mathtt{inr}\,b)$ ({term}`finite sum <Finite sum in ZFC>`, {term}`disjoint union <Disjoint union in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step uses the [Equality laws in ZFC](#st-thm-eq). Take bijections $e : n \to \alpha$ and $e' : m \to \beta$, and the bijection $h : n + m \to \alpha \oplus \beta$ of [Finite disjoint unions in ZFC](#st-thm-finset). Take $G : \mathbb N \to R$ with $G(i) = f(h(i))$ for $i < n + m$, as in the definition. Then $\sum_{x \in \alpha \oplus \beta} f(x) = \sum_{i < n + m} G(i) = \sum_{i < n} G(i) + \sum_{j < m} G(n + j)$, by [Sums below n](#st-lem-nsum), part 1. For $i < n$, $G(i) = f(\mathtt{inl}\,e(i))$, so the first sum is $\sum_{a \in \alpha} f(\mathtt{inl}\,a)$, by the definition with $e$. For $j < m$, $G(n + j) = f(\mathtt{inr}\,e'(j))$, so the second sum is $\sum_{b \in \beta} f(\mathtt{inr}\,b)$, by the definition with $e'$ and the function $j \mapsto G(n + j)$.
:::
::::

This proves the item [Sums over a disjoint union](#if-sumdisj) of the interface.

(st-thm-sumpick)=
::::{prf:theorem} Picking one term in ZFC
:enumerated: false

For a finite set $\iota$, every $i \in \iota$ and every function $f : \iota \to R$ to a commutative ring, $\sum_{j \in \iota} (\text{if } i = j \text{ then } f(j) \text{ else } 0) = f(i)$, and $\sum_{j \in \iota} (\text{if } j = i \text{ then } f(j) \text{ else } 0) = f(i)$ ({term}`finite sum <Finite sum in ZFC>`, {term}`definition by cases <Definition by cases in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step uses the [Equality laws in ZFC](#st-thm-eq). Take a bijection $e : n \to \iota$, let $k < n$ be the index with $e(k) = i$, and take $G : \mathbb N \to R$ with $G(l) = (\text{if } i = e(l) \text{ then } f(e(l)) \text{ else } 0)$ for $l < n$, as in the definition. By [Definition by cases in ZFC](#st-thm-cases), $G(k) = f(i)$, and $G(l) = 0$ for every $l < n$ with $l \neq k$, since then $e(l) \neq e(k) = i$.

We show by [Induction](#st-thm-ind) on $N$ that for every $N \le n$, $\sum_{l < N} G(l)$ is $G(k)$ if $k < N$ and $0$ otherwise. For $N = 0$ the sum is $0$, and no $k$ is below $0$. If $N + 1 \le n$, then $N < n$ by [Order on ℕ in ZFC](#st-thm-nord), and $\sum_{l < N + 1} G(l) = \sum_{l < N} G(l) + G(N)$. If $N = k$, then $k \not< N$, so this is $0 + G(k)$, and $k < N + 1$. If $N \neq k$, then $G(N) = 0$, and $k < N + 1$ if and only if $k < N$. With $N = n$, the sum is $G(k) = f(i)$, since $k < n$. The second form is the same, since $j = i$ if and only if $i = j$.
:::
::::

This proves the item [Picking one term](#if-sumpick) of the interface, and completes the set-theory foundation: every item of the interface has a proof in ZFC.
