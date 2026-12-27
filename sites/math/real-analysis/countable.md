---
title: Countable sets
subtitle: Sets whose elements can be listed in a sequence, among them the pairs of natural numbers and the rational numbers
label: page-countable-sets
# subject: Real analysis
description: "Countable sets, those whose elements can be listed as the terms of a sequence: subsets and images of countable sets are countable, and so are the pairs of natural numbers, the integers and the rational numbers."
---

A set is countable when its elements can be listed as $a_0, a_1, a_2, \ldots$, repetitions allowed. Measure theory needs this notion because a σ-algebra is closed under unions of sequences of sets, so a union of sets indexed by a countable set can be rewritten as a union indexed by $\mathbb N$. The main example in this book is $\mathbb Q$: the [measurability of a sum](#lemma-measurable-function-arithmetic) of two measurable functions rests on the fact that the rational numbers can be listed.

## Countable sets

(def-countable-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-countable set
```
:::
::::

For example, $\mathbb N$ is countable, listed by $s(n) := n$, and the set $\{0, 1\}$ is countable, listed by $s(n) := 0$ for $n = 0$ and $s(n) := 1$ otherwise ({term}`definition by cases`). Every finite set is countable in the same way, by repeating its last element[^countable-definitions].

[^countable-definitions]: Textbooks word this definition in several ways. Rudin calls a set countable when it is in one-to-one correspondence with $\mathbb N$, and *at most countable* when it is finite or countable [@rudin-principles, def. 2.4]; Axler calls a set countable when it is finite or can be listed as a sequence [@axler-mira, sec. 2A]. Our definition agrees with Axler's and with Rudin's "at most countable". It is the form that the proofs below use, since listing an element twice does no harm in a union.

(lemma-countable-sets)=
::::{prf:lemma} Subsets and images of countable sets
:enumerated: false

Let $A$ be a {term}`countable set`.

1. Every {term}`subset` of $A$ is countable.
2. For every function $f$ from $A$ to a set $B$, the {term}`image` $f[A]$ is countable.

:::{prf:proof}
:enumerated: false
:class: dropdown

If $A$ has no elements, then neither has a subset of $A$ nor $f[A]$. Otherwise some $s : \mathbb N \to A$ has {term}`range` $A$.

*Part 1.* Let $S \subseteq A$. If $S$ has no elements, it is countable. Otherwise pick $a \in S$, and let $t(n) := s(n)$ if $s(n) \in S$ and $t(n) := a$ otherwise ({term}`definition by cases`), using [Definition by cases](#interface-definition-by-cases) and [Functions from rules](#interface-functions-from-rules). Each $x \in S$ is $s(n)$ for some $n$, and then $t(n) = x$; and every value of $t$ is in $S$. So $S$ is the range of $t$.

*Part 2.* The function $n \mapsto f(s(n))$, from [Functions from rules](#interface-functions-from-rules), has range $f[A]$: each $f(x)$ with $x \in A$ is $f(s(n))$ for an $n$ with $s(n) = x$.
:::
::::

## Pairs of natural numbers {topics}`Countable set; pairs of natural numbers`

The pairs $(a, b)$ of natural numbers can be listed by walking along the diagonals $a + b = 0, 1, 2, \ldots$ in turn: $(0, 0)$, then $(1, 0), (0, 1)$, then $(2, 0), (1, 1), (0, 2)$, and so on. This is Cantor's listing.

(def-pair-of-natural-numbers)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-pair of natural numbers
```
:::
::::

By [Order of the natural numbers](#lemma-order-of-natural-numbers), the elements of $\{1, 2\}$ are exactly $1$ and $2$, so a pair is determined by its two values: $(a, b) = (a', b')$ exactly when $a = a'$ and $b = b'$, by [Function extensionality](#interface-function-extensionality). For each $a$ and $b$ the pair $(a, b)$ exists, by [Definition by cases](#interface-definition-by-cases).

(theorem-pairs-countable)=
::::{prf:theorem} The pairs of natural numbers are countable
:enumerated: false

The set $\mathbb N^2$ of {term}`pairs of natural numbers <Pair of natural numbers>` is a {term}`countable set`.

:::{prf:proof}
:enumerated: false
:class: dropdown

For a pair $(a, b)$, let its successor be $\sigma(a, b) := (b + 1, 0)$ if $a = 0$, and $\sigma(a, b) := (a', b + 1)$ if $a = a' + 1$; every $a \neq 0$ is $a' + 1$ for exactly one $a'$, as in the proof of [Natural numbers in ℝ](#lemma-natural-numbers-in-the-reals). By recursion on $n$, from [The natural numbers](#interface-natural-numbers), let $p(0) := (0, 0)$ and $p(n + 1) := \sigma(p(n))$. Say that a pair is *reached* when it is $p(n)$ for some $n$. If a pair $q$ is reached, so is $\sigma(q)$. We show that every pair is reached, in three steps, each by induction, which the definition of a {term}`natural number` provides.

1. *If $(a, b)$ is reached, then so is $(0, a + b)$.* By induction on $a$, for all $b$ at once. For $a = 0$ there is nothing to show. If the claim holds for $a$ and $(a + 1, b)$ is reached, then so is $\sigma(a + 1, b) = (a, b + 1)$, and by the claim for $a$ so is $(0, a + b + 1)$.
2. *Every $(s, 0)$ is reached.* By induction on $s$: $(0, 0) = p(0)$, and if $(s, 0)$ is reached, then so is $(0, s)$ by step 1, and so is $\sigma(0, s) = (s + 1, 0)$.
3. *Every $(a, b)$ is reached.* By induction on $b$, for all $a$ at once. For $b = 0$ this is step 2. If every $(a, b)$ is reached, then for each $a$ so is $(a + 1, b)$, and so is $\sigma(a + 1, b) = (a, b + 1)$.

So $p : \mathbb N \to \mathbb N^2$ has {term}`range` $\mathbb N^2$.
:::
::::

## Integers and rationals {topics}`Countable set; integers and rational numbers, Integer; countability, Rational number; countability`

The theorem also covers the points of $\mathbb R^n$, the lists of $n$ real numbers, whose coordinates are all rational. The page [Points and sets in ℝⁿ](#page-points-and-sets-in-euclidean-space) defines $\mathbb R^n$; the proof here needs only that such a point is given by its $n$ coordinates.

(theorem-rationals-countable)=
::::{prf:theorem} The integers and the rationals are countable
:enumerated: false

The set $\mathbb Z$ of {term}`integers <Integer>` and the set $\mathbb Q$ of {term}`rational numbers <Rational number>` are {term}`countable sets <Countable set>`, and for every $n \ge 1$ so is the set $\mathbb Q^n$ of the points of $\mathbb R^n$ whose coordinates are all rational ({term}`Euclidean space`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By definition, $\mathbb Z$ is the {term}`image` of $\mathbb N^2$ under $(a, b) \mapsto a - b$ ({term}`pair of natural numbers`), so it is countable by [The pairs of natural numbers are countable](#theorem-pairs-countable) and part 2 of [Subsets and images of countable sets](#lemma-countable-sets). So some $z : \mathbb N \to \mathbb Z$ has range $\mathbb Z$. By definition, every rational number is $k / n$ with $k \in \mathbb Z$ and $n \ge 1$, and so it is $z(a)/(b + 1)$ for some pair $(a, b)$. So $\mathbb Q$ is the image of $\mathbb N^2$ under $(a, b) \mapsto z(a)/(b + 1)$, and it is countable by the same two results.

For $\mathbb Q^n$ we argue by induction on $n$. Let $p : \mathbb N \to \mathbb N^2$ and $q : \mathbb N \to \mathbb Q$ have ranges $\mathbb N^2$ and $\mathbb Q$. For $n = 1$, $k \mapsto (q(k))$ has range $\mathbb Q^1$. If $s_n : \mathbb N \to \mathbb Q^n$ has range $\mathbb Q^n$, let $s_{n + 1}(k)$ be the point whose first $n$ coordinates are those of $s_n(a)$ and whose last coordinate is $q(b)$, where $(a, b) = p(k)$. Every point of $\mathbb Q^{n + 1}$ arises: its first $n$ coordinates form some $s_n(a)$, its last coordinate is some $q(b)$, and $(a, b) = p(k)$ for some $k$.
:::
::::

So we may list the rational numbers as $q_0, q_1, q_2, \ldots$, and we fix such a listing where a proof needs one.
