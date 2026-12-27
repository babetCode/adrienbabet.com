---
title: Measures
subtitle: Sizes of sets, from the extended nonnegative real numbers to σ-algebras and countable additivity
label: page-measures
# subject: Measure theory
description: "The extended nonnegative real numbers [0, ∞] with their order, sums and products, least upper bounds and infinite sums; σ-algebras; measurable spaces; measures and probability measures; the basic properties of measures: finite additivity, monotonicity, countable subadditivity and continuity along monotone sequences of sets; and null sets."
---

A measure gives each set in a certain collection a size: a length for sets of real numbers, an area for sets in the plane, a probability for sets of outcomes. Sizes add when sets are disjoint, even for a sequence of infinitely many disjoint sets, and some sizes, such as the length of the whole line, are infinite. This page builds the numbers that sizes are measured in, $[0, \infty]$, defines the collections of sets that can be measured, the σ-algebras, and proves the properties of measures that the [integral](#page-the-integral) rests on.

As in the [Real analysis](#page-real-analysis) chapter, a law of the ordered field $\mathbb R$ is cited as [ℝ is an ordered field](#interface-real-ordered-field).

## The extended nonnegative real numbers

Sizes can be infinite, so they take values in $[0, \infty]$: the nonnegative real numbers, with one more element $\infty$ above all of them. We build $[0, \infty]$ from $\mathbb R$ with a [disjoint union](#interface-disjoint-unions), whose item also provides a set with exactly one element.

(def-nonnegative-real-number)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-nonnegative real number
```
:::
::::

(def-extended-nonnegative-real-number)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-extended nonnegative real number
```
:::
::::

(def-extended-nonnegative-real-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-extended nonnegative real order
```
:::
::::

(def-extended-nonnegative-real-addition)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-extended nonnegative real addition
```
:::
::::

(def-extended-nonnegative-real-multiplication)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-extended nonnegative real multiplication
```
:::
::::

For example, $2 + \infty = \infty$, $2 \cdot \infty = \infty$ and $0 \cdot \infty = 0$. The last rule is the convention of measure theory [@axler-mira, sec. 3A]: a function that is $0$ on a set of infinite length has integral $0$ there, since the area of a segment of the axis is $0$.

(lemma-extended-nonnegative-real-least-upper-bounds)=
::::{prf:lemma} Order and least upper bounds of [0, ∞] {topics}`Extended nonnegative real order; is linear, Least upper bound; of extended nonnegative reals`
:enumerated: false

The relation $\le$ of the {term}`extended nonnegative real order` is a {term}`linear order` on $[0, \infty]$. Every {term}`subset` $S$ of $[0, \infty]$ has a {term}`least upper bound` for this order, written $\sup S$, and a {term}`greatest lower bound`, written $\inf S$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Every element of $[0, \infty]$ is a nonnegative real number or $\infty$, by the definition of a {term}`disjoint union`. So we argue by cases on which elements are $\infty$, with [Excluded middle](#interface-excluded-middle).

*Linear order.* Let $x, y, z \in [0, \infty]$. When all three are real numbers, reflexivity, transitivity, antisymmetry and "$x \le y$ or $y \le x$" are those of the linear order of [ℝ is an ordered field](#interface-real-ordered-field). The other cases follow from two facts of the definition: $x \le \infty$ for every $x$, and $\infty \le y$ only for $y = \infty$. The first gives $\infty \le \infty$, gives $x \le z$ whenever $z = \infty$, and gives "$x \le y$ or $y \le x$" whenever $x$ or $y$ is $\infty$. If $x \le y$ and $y \le z$ with $z$ real, the second fact makes $y$ real, and then $x$ real, so transitivity holds in $\mathbb R$. If $x \le y$ and $y \le x$ with $x = \infty$ or $y = \infty$, the second fact makes both $\infty$, so antisymmetry holds.

*Least upper bounds.* Let $T$ be the set of the real numbers $r \ge 0$ with $r \in S$. One of three cases holds:
- $\infty \in S$, or $T$ is not {term}`bounded above` in $\mathbb R$. Then $\infty$ is the least upper bound of $S$. It is an {term}`upper bound`, since $x \le \infty$ for every $x$. And every upper bound $u$ of $S$ is $\infty$: if $\infty \in S$, then $\infty \le u$; and if $T$ is not bounded above, no real number is an upper bound of $T$, so none is one of $S$.
- $S$ has no element. Then $0$ is its least upper bound: every element of $[0, \infty]$ is an upper bound of $S$, and $0 \le u$ for every $u \in [0, \infty]$.
- Otherwise $\infty \notin S$, and $T$ is nonempty and bounded above in $\mathbb R$. By [ℝ is complete](#interface-real-completeness), $T$ has a least upper bound $t$ in $\mathbb R$, and $0 \le t$, because $T$ has an element $r$ with $0 \le r \le t$. Then $t$ is an upper bound of $S$. Every upper bound $u$ of $S$ is either $\infty$, so $t \le u$, or a real upper bound of $T$, so $t \le u$ again.

Two least upper bounds of $S$ are each $\le$ the other, so they are equal by antisymmetry, and $\sup S$ is well defined.

*Greatest lower bounds.* Let $L$ be the set of the {term}`lower bounds <Lower bound>` of $S$, and $u := \sup L$. Every element of $S$ is an upper bound of $L$, so $u$ is at most each of them. So $u$ is a lower bound of $S$, and it is at least every other one. It is the only greatest lower bound, by antisymmetry.
:::
::::

Sums and products in $[0, \infty]$ obey the usual laws, and they pass through least upper bounds of increasing sequences. The [monotone convergence theorem](#theorem-monotone-convergence) rests on the last part of the next lemma.

(lemma-extended-arithmetic)=
::::{prf:lemma} Arithmetic of [0, ∞] {topics}`Extended nonnegative real addition; laws, Extended nonnegative real multiplication; laws`
:enumerated: false

For all $x, y, z \in [0, \infty]$ and real numbers $a, b \ge 0$ ({term}`extended nonnegative real addition`, {term}`extended nonnegative real multiplication`, {term}`extended nonnegative real order`):

1. $x + y = y + x$, $(x + y) + z = x + (y + z)$, $x + 0 = x$, $a(x + y) = a x + a y$, $(a + b) x = a x + b x$, $a(bx) = (ab) x$ and $1 x = x$;
2. if $x \le y$, then $x + z \le y + z$ and $a x \le a y$;
3. for {term}`increasing sequences <Increasing sequence>` $(x_n)$ and $(y_n)$ in $[0, \infty]$, that is, with $x_n \le x_{n + 1}$ and $y_n \le y_{n + 1}$, $\sup_n (x_n + y_n) = \sup_n x_n + \sup_n y_n$ and $\sup_n (a x_n) = a \sup_n x_n$; and if $x_n \to x$ for real numbers $x_n$ and $x$ ({term}`convergent sequence`) with $(x_n)$ increasing, then $\sup_n x_n = x$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Each claim is checked by cases on which of the numbers are $\infty$, with [Excluded middle](#interface-excluded-middle); when all of them are real, it is a law of [ℝ as an ordered field](#interface-real-ordered-field), and otherwise both sides are $\infty$, or $0$ when a factor $a = 0$ multiplies $\infty$.

*Part 3.* Let $s := \sup_n x_n$ and $t := \sup_n y_n$, which exist by [Order and least upper bounds of [0, ∞]](#lemma-extended-nonnegative-real-least-upper-bounds). By part 2, $x_n + y_n \le s + t$, so $\sup_n(x_n + y_n) \le s + t$. For the other inequality, suppose $u$ is an upper bound of all $x_n + y_n$. If $u = \infty$, there is nothing to show. Otherwise every $x_n$ and $y_n$ is real and at most $u$, so $s$ and $t$ are real. For $\varepsilon > 0$, some $x_N > s - \varepsilon/2$ and some $y_M > t - \varepsilon/2$, and for $n := \max(N, M)$ ({term}`maximum`), $x_n + y_n > s + t - \varepsilon$, since the sequences are increasing. So $u > s + t - \varepsilon$ for every $\varepsilon > 0$, and $u \ge s + t$. The claim for $a x_n$ is the same argument, with $a = 0$ treated separately. The last claim is [Monotone convergence for sequences](#theorem-monotone-convergence-for-sequences) with [Limits are unique](#lemma-limits-unique), when $(x_n)$ is bounded above in $\mathbb R$; and $(x_n)$ is bounded, by part 2 of [the limit laws](#theorem-limit-laws).
:::
::::

A family of nonnegative numbers can now be summed, even an infinite one: its sum is the least upper bound of its partial sums.

(def-infinite-sum-of-extended-nonnegative-reals)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-infinite sum of extended nonnegative reals
```
:::
::::

For example, $\sum_{n \in \mathbb N} 1/2^{n + 1} = 1$, the {term}`supremum` of the partial sums $1 - 1/2^N$, and $\sum_{n \in \mathbb N} 1 = \infty$. If $x_n = 0$ for every $n \ge N$, the partial sums stop growing after $N$ terms, so the infinite sum is the partial sum $s_N$.

Infinite sums in $[0, \infty]$ behave like finite ones: they can be split, and the order of the terms does not matter. For sums over pairs of indices, this says that summing by rows, by columns, or along a listing of all pairs gives the same result. No condition is needed, unlike for the [rearrangement of a series](#theorem-rearrangement) of real numbers, because there are no negative terms to cancel others.

(lemma-extended-sums)=
::::{prf:lemma} Infinite sums in [0, ∞] {topics}`Infinite sum of extended nonnegative reals; laws, Infinite sum of extended nonnegative reals; double sums`
:enumerated: false

Let $(x_n)$ and $(y_n)$ be families of elements of $[0, \infty]$ indexed by $\mathbb N$, and let $a \ge 0$ be a real number ({term}`infinite sum <Infinite sum of extended nonnegative reals>`, {term}`extended nonnegative real addition`, {term}`extended nonnegative real multiplication`).

1. $\sum_n (x_n + y_n) = \sum_n x_n + \sum_n y_n$ and $\sum_n a x_n = a \sum_n x_n$; and if $x_n \le y_n$ for every $n$, then $\sum_n x_n \le \sum_n y_n$ ({term}`extended nonnegative real order`).
2. Let $z_{(m, n)} \in [0, \infty]$ for every {term}`pair of natural numbers` $(m, n)$, and let $p : \mathbb N \to \mathbb N^2$ take each pair as its value at exactly one natural number. Then $\sum_k z_{p(k)} = \sum_m \sum_n z_{(m, n)} = \sum_n \sum_m z_{(m, n)}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* By induction on $N$, the partial sums have these properties, by parts 1 and 2 of [Arithmetic of [0, ∞]](#lemma-extended-arithmetic). They increase with $N$, so part 3 of the same lemma passes to their least upper bounds.

*Part 2.* For natural numbers $M$ and $N$, let $s_{M, N}$ be the sum of the $z_{(m, n)}$ with $m < M$ and $n < N$. A finite sum in $[0, \infty]$ does not depend on the order of its terms, by part 1 of Arithmetic of $[0, \infty]$, and it does not decrease when terms are added, by part 2.

Let $K \in \mathbb N$. The pairs $p(0), \ldots, p(K - 1)$ are different from each other, and all their coordinates are less than some $N$. So $\sum_{k < K} z_{p(k)} \le s_{N, N} \le \sum_m \sum_n z_{(m, n)}$. As this holds for every $K$, $\sum_k z_{p(k)} \le \sum_m \sum_n z_{(m, n)}$.

Conversely, let $M \in \mathbb N$. Each of the finitely many pairs in $s_{M, N}$ is $p(k)$ for some $k$, so $s_{M, N}$ is at most a partial sum of $\sum_k z_{p(k)}$. By part 1, $\sum_{m < M} \sum_n z_{(m, n)} = \sup_N s_{M, N} \le \sum_k z_{p(k)}$. As this holds for every $M$, $\sum_m \sum_n z_{(m, n)} \le \sum_k z_{p(k)}$, and the two are equal, since $\le$ is a {term}`linear order`, by [Order and least upper bounds of [0, ∞]](#lemma-extended-nonnegative-real-least-upper-bounds). Exchanging the roles of $m$ and $n$ gives the last equation.
:::
::::

By [The pairs of natural numbers are countable](#theorem-pairs-countable), there is such a function $p$.

## σ-algebras

A measure adds the sizes of countably many disjoint sets, so the sets it measures must be closed under complements and countable unions. A collection with these properties is a σ-algebra.

(def-sigma-algebra)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-sigma-algebra
```
:::
::::

For example, the {term}`power set` of $\Omega$ is a σ-algebra on $\Omega$, and so is $\{\emptyset, \Omega\}$. A σ-algebra $\mathcal F$ on $\Omega$ also contains $\emptyset = \Omega \setminus \Omega$.

(lemma-sigma-algebra-intersection)=
::::{prf:lemma} Operations in a σ-algebra {topics}`Sigma-algebra; closed under, Intersection; in a sigma-algebra`
:enumerated: false

Let $\mathcal F$ be a {term}`σ-algebra <Sigma-algebra>` on a set $\Omega$, and let $A, B \in \mathcal F$.

1. $A \cap B$, $A \cup B$ and $A \setminus B$ are in $\mathcal F$ ({term}`intersection`, {term}`union`, {term}`difference`).
2. For every family $(A_n)_{n \in \mathbb N}$ of elements of $\mathcal F$, $\bigcap_{n} A_n := \{\omega \in \Omega : \omega \in A_n \text{ for every } n\}$ is in $\mathcal F$.
3. For every {term}`countable set` $I$ and every family $(A_i)_{i \in I}$ of elements of $\mathcal F$, $\bigcup_{i \in I} A_i \in \mathcal F$ ({term}`indexed union`).
4. Every intersection of σ-algebras on $\Omega$ is a σ-algebra: if $\mathcal C$ is a set of σ-algebras on $\Omega$, the subsets of $\Omega$ that are in every member of $\mathcal C$ form a σ-algebra.

:::{prf:proof}
:enumerated: false
:class: dropdown

Two subsets of $\Omega$ with the same elements are equal, by [Sets](#interface-sets), and the cases below use [Excluded middle](#interface-excluded-middle) and [Definition by cases](#interface-definition-by-cases).

*Part 2.* $\Omega \setminus \bigcap_n A_n = \bigcup_n (\Omega \setminus A_n)$, which is in $\mathcal F$, so its complement is too.

*Part 1.* $A \cup B = \bigcup_n C_n$ with $C_0 := A$ and $C_n := B$ for $n \ge 1$; $A \cap B$ is the same with part 2; and $A \setminus B = A \cap (\Omega \setminus B)$.

*Part 3.* If $I$ has no elements, the union is $\emptyset \in \mathcal F$. Otherwise some $s : \mathbb N \to I$ has {term}`range` $I$ ({term}`countable set`), and $\bigcup_{i \in I} A_i = \bigcup_{n \in \mathbb N} A_{s(n)}$.

*Part 4.* $\Omega$ is in every member of $\mathcal C$, and complements and countable unions of sets in every member are in every member.
:::
::::

(def-measurable-space)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-measurable space
```
:::
::::

## Measures

(def-measure)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-measure
```
:::
::::

(def-probability-measure)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-probability measure
```
:::
::::

For example, on $\Omega = \{1, 2, \ldots, 6\}$ with its power set, $\mu(A) := (\text{number of elements of } A)/6$ is the probability measure of a fair die, and *counting measure* $\mu(A) :=$ the number of elements of $A$, or $\infty$ for an infinite $A$, is a measure on $\mathbb N$ that is not a probability measure. The most important example in this book is [Lebesgue measure](#def-lebesgue-measure), the length on $\mathbb R$ and the volume on $\mathbb R^n$. In probability, $\Omega$ is the set of outcomes, the elements of $\mathcal F$ are the events, and $\mu(A)$ is the probability of the event $A$.

(lemma-measure-properties)=
::::{prf:lemma} Properties of measures {topics}`Measure; laws, Measure; continuity along monotone families`
:enumerated: false

Let $\mu$ be a {term}`measure` on a {term}`measurable space` $(\Omega, \mathcal F)$.

1. *(finite additivity)* For pairwise disjoint $A_1, \ldots, A_k \in \mathcal F$, $\mu(A_1 \cup \cdots \cup A_k) = \mu(A_1) + \cdots + \mu(A_k)$ ({term}`extended nonnegative real addition`).
2. *(monotonicity)* If $A \subseteq B$ are in $\mathcal F$, then $\mu(A) \le \mu(B)$, and $\mu(B \setminus A) = \mu(B) - \mu(A)$ when $\mu(B)$ is real.
3. *(continuity from below)* If $A_0 \subseteq A_1 \subseteq \cdots$ are in $\mathcal F$, then $\mu\big(\bigcup_n A_n\big) = \sup_n \mu(A_n)$.
4. *(countable subadditivity)* For every family $(A_n)_{n \in \mathbb N}$ of elements of $\mathcal F$, $\mu\big(\bigcup_n A_n\big) \le \sum_n \mu(A_n)$ ({term}`infinite sum <Infinite sum of extended nonnegative reals>`).
5. *(continuity from above)* If $A_0 \supseteq A_1 \supseteq \cdots$ are in $\mathcal F$ and $\mu(A_0)$ is real, then $\mu\big(\bigcap_n A_n\big) = \inf_n \mu(A_n)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* Extend the sets by $A_n := \emptyset$ for $n > k$, using [Definition by cases](#interface-definition-by-cases), to a {term}`pairwise disjoint family` with the same union. The additivity of the measure, and $\mu(\emptyset) = 0$, give the infinite sum, whose partial sums stop growing after $k$ terms ({term}`infinite sum <Infinite sum of extended nonnegative reals>`).

*Part 2.* $B$ is the disjoint union of $A$ and $B \setminus A$, which is in $\mathcal F$ by [Operations in a σ-algebra](#lemma-sigma-algebra-intersection), so $\mu(B) = \mu(A) + \mu(B \setminus A) \ge \mu(A)$ by part 1 and part 2 of [Arithmetic of [0, ∞]](#lemma-extended-arithmetic). If $\mu(B)$ is real, so are both terms, and the equation is one in $\mathbb R$.

*Part 3.* Let $B_0 := A_0$ and $B_n := A_n \setminus A_{n - 1}$ for $n \ge 1$. They are pairwise disjoint, in $\mathcal F$, and $A_N = B_0 \cup \cdots \cup B_N$, so $\bigcup_n A_n = \bigcup_n B_n$. By additivity and part 1, $\mu\big(\bigcup_n A_n\big) = \sum_n \mu(B_n)$, the supremum of the partial sums $\mu(B_0) + \cdots + \mu(B_N) = \mu(A_N)$.

*Part 4.* Let $B_n := A_n \setminus (A_0 \cup \cdots \cup A_{n - 1})$, which is in $\mathcal F$ by Operations in a σ-algebra. The $B_n$ are pairwise disjoint, and their union is that of the $A_n$, since each of its elements is in $B_n$ for the least $n$ with $\omega \in A_n$, which exists by the [Least element principle](#lemma-least-element-principle). So $\mu\big(\bigcup_n A_n\big) = \sum_n \mu(B_n) \le \sum_n \mu(A_n)$, by part 2 and part 1 of [Infinite sums in [0, ∞]](#lemma-extended-sums).

*Part 5.* The sets $A_0 \setminus A_n$ increase, with union $A_0 \setminus \bigcap_n A_n$. By parts 2 and 3, $\mu(A_0) - \mu\big(\bigcap_n A_n\big) = \sup_n (\mu(A_0) - \mu(A_n)) = \mu(A_0) - \inf_n \mu(A_n)$.
:::
::::

Part 5 needs a set of finite measure to start from: for counting measure on $\mathbb N$, the sets $A_n := \{k : k \ge n\}$ all have measure $\infty$, but their intersection is empty.

## Null sets

A set of measure $0$ is negligible for everything that a measure can express, such as integrals and probabilities. Statements in measure theory therefore often allow exceptions on such a set.

(def-null-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-null set
```
:::
::::

(def-almost-everywhere)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-almost everywhere
```
:::
::::

For example, for Lebesgue measure on $\mathbb R$, a set with one element is a null set. So is $\mathbb Q$, the union of countably many such sets, by part 4 of [Properties of measures](#lemma-measure-properties). So the function that is $1$ on $\mathbb Q$ and $0$ elsewhere is $0$ almost everywhere. For a probability measure, one says *almost surely* instead: a property holds almost surely when it holds except on a set of outcomes of probability $0$.
