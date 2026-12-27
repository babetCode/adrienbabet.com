---
title: Countable sets
subtitle: Sets whose elements can be listed in a sequence, among them the rational numbers, and why the real numbers are not one of them
label: page-countable-sets
# subject: Real analysis
description: "Countable sets, those whose elements can be listed as the terms of a sequence: subsets and images of countable sets are countable, and so are the pairs of natural numbers, the integers, the rational numbers and countable unions of countable sets; but the real numbers are not countable."
---

A set is countable when its elements can be listed as $a_0, a_1, a_2, \ldots$, repetitions allowed. Measure theory needs this notion because a σ-algebra is closed under unions of sequences of sets, so a union of sets indexed by a countable set can be rewritten as a union indexed by $\mathbb N$. The main example in this book is $\mathbb Q$: the [measurability of a sum](#lemma-measurable-function-arithmetic) of two measurable functions rests on the fact that the rational numbers can be listed. Not every set can: the page ends with the proof that no sequence lists all the real numbers.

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

The set $\mathbb N^2$ of {term}`pairs of natural numbers <Pair of natural numbers>` is a {term}`countable set`. Moreover, some function $p : \mathbb N \to \mathbb N^2$ takes each pair as its value at exactly one natural number.

:::{prf:proof}
:enumerated: false
:class: dropdown

For a pair $(a, b)$, let its successor be $\sigma(a, b) := (b + 1, 0)$ if $a = 0$, and $\sigma(a, b) := (a', b + 1)$ if $a = a' + 1$; every $a \neq 0$ is $a' + 1$ for exactly one $a'$, as in the proof of [Natural numbers in ℝ](#lemma-natural-numbers-in-the-reals). By recursion on $n$, from [The natural numbers](#interface-natural-numbers), let $p(0) := (0, 0)$ and $p(n + 1) := \sigma(p(n))$. Say that a pair is *reached* when it is $p(n)$ for some $n$. If a pair $q$ is reached, so is $\sigma(q)$. We show that every pair is reached, in three steps, each by induction, which the definition of a {term}`natural number` provides.

1. *If $(a, b)$ is reached, then so is $(0, a + b)$.* By induction on $a$, for all $b$ at once. For $a = 0$ there is nothing to show. If the claim holds for $a$ and $(a + 1, b)$ is reached, then so is $\sigma(a + 1, b) = (a, b + 1)$, and by the claim for $a$ so is $(0, a + b + 1)$.
2. *Every $(s, 0)$ is reached.* By induction on $s$: $(0, 0) = p(0)$, and if $(s, 0)$ is reached, then so is $(0, s)$ by step 1, and so is $\sigma(0, s) = (s + 1, 0)$.
3. *Every $(a, b)$ is reached.* By induction on $b$, for all $a$ at once. For $b = 0$ this is step 2. If every $(a, b)$ is reached, then for each $a$ so is $(a + 1, b)$, and so is $\sigma(a + 1, b) = (a, b + 1)$.

So $p : \mathbb N \to \mathbb N^2$ has {term}`range` $\mathbb N^2$.

*No pair is reached twice.* The two cases of $\sigma$ give pairs whose second coordinate is $0$ and pairs whose second coordinate is not $0$, and in each case $\sigma(a, b)$ determines $a$ and $b$. So $\sigma$ takes no value twice, and it never takes the value $(0, 0)$. If $p(m) = p(m + j + 1)$ for some $m$ and $j$, then removing $\sigma$ from both sides $m$ times, by induction on $m$, gives $(0, 0) = p(0) = p(j + 1) = \sigma(p(j))$, which is impossible.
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

## Countable unions {topics}`Countable set; union of countably many, Indexed union; of countable sets`

(theorem-countable-unions)=
::::{prf:theorem} Countable unions of countable sets
:enumerated: false

If $(A_n)_{n \in \mathbb N}$ is a {term}`family` of {term}`subsets <Subset>` of a set $X$ and each $A_n$ is a {term}`countable set`, then the {term}`union <Indexed union>` $\bigcup_{n \in \mathbb N} A_n$ is countable.

:::{prf:proof}
:enumerated: false
:class: dropdown

If the union has no elements, it is countable. Otherwise fix an element $a$ of it. For each $n$, some function $s : \mathbb N \to X$ has {term}`range` $A_n \cup \{a\}$ ({term}`union`, {term}`singleton`): the constant function with value $a$ if $A_n$ has no elements, and otherwise the function with $s(0) := a$ and $s(k + 1) := s'(k)$, where $s'$ has range $A_n$. So by [Countable choice](#interface-countable-choice), applied to subsets of the {term}`function set` $X^{\mathbb N}$, there are functions $s_n$, one for each $n \in \mathbb N$, such that $s_n$ has range $A_n \cup \{a\}$. The union is the {term}`image` of $\mathbb N^2$ under $(n, k) \mapsto s_n(k)$ ({term}`pair of natural numbers`), so it is countable by [The pairs of natural numbers are countable](#theorem-pairs-countable) and part 2 of [Subsets and images of countable sets](#lemma-countable-sets).
:::
::::

For example, the set of the real numbers of the form $q \sqrt n$, with $q$ rational and $n$ a natural number, is countable: for each $n$, the numbers $q \sqrt n$ form an image of $\mathbb Q$.

## The real numbers are not countable

(def-uncountable-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-uncountable set
```
:::
::::

An uncountable set has too many elements for any sequence to list them all.

(theorem-reals-uncountable)=
::::{prf:theorem} ℝ is uncountable {topics}`Real number; uncountability, Uncountable set; the real numbers, Interval; uncountability`
:enumerated: false

For all real numbers $a < b$, the {term}`closed interval` $[a, b]$ is an {term}`uncountable set`. So $\mathbb R$ is uncountable, and $[a, b]$ contains a real number that is not a {term}`rational number`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $s : \mathbb N \to [a, b]$ be a function. We find an element of $[a, b]$ that is not in the {term}`range` of $s$, by shrinking the interval so that it avoids $s(0)$, then $s(1)$, and so on. By recursion ([The natural numbers](#interface-natural-numbers)), let $a_0 := a$ and $b_0 := b$, and cut $[a_n, b_n]$ into three equal parts of length $w_n := (b_n - a_n)/3$: if $s(n) \le (a_n + b_n)/2$, keep the right part, $a_{n + 1} := b_n - w_n$ and $b_{n + 1} := b_n$; otherwise keep the left part, $a_{n + 1} := a_n$ and $b_{n + 1} := a_n + w_n$ ({term}`definition by cases`). In both cases $a_n \le a_{n + 1} < b_{n + 1} \le b_n$, and $s(n)$ is not in $[a_{n + 1}, b_{n + 1}]$, by the laws of [ℝ as an ordered field](#interface-real-ordered-field).

For all $m$ and $n$, $a_m \le a_k < b_k \le b_n$ with $k := \max(m, n)$ ({term}`maximum`). So the set of the numbers $a_m$ is {term}`nonempty <Nonempty set>` and {term}`bounded above` by every $b_n$. Let $x$ be its {term}`supremum`, which exists by [ℝ is complete](#interface-real-completeness). Then $a_n \le x \le b_n$ for every $n$. So $x \in [a, b]$, and $x \neq s(n)$ for every $n$, since $x \in [a_{n + 1}, b_{n + 1}]$. So $s$ does not have range $[a, b]$, and since $[a, b]$ has an element, it is not countable.

If $\mathbb R$ were countable, so would be its {term}`subset` $[a, b]$, by part 1 of [Subsets and images of countable sets](#lemma-countable-sets). If every element of $[a, b]$ were rational, $[a, b]$ would be a subset of the set of the rational numbers, and countable by [The integers and the rationals are countable](#theorem-rationals-countable) and the same lemma.
:::
::::

So there are irrational numbers between every two real numbers, although the proof names none of them. The theorem also shows that a sequence, however cleverly chosen, always leaves out most real numbers: by [Countable unions of countable sets](#theorem-countable-unions), the numbers that it leaves out form an uncountable set, since $\mathbb R$ is the union of them and the range of the sequence.
