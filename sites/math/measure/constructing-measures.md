---
title: Constructing measures
subtitle: Outer measures and Carathéodory's theorem, and why a measure is determined by its values on a few sets
label: page-constructing-measures
# subject: Measure theory
description: "Outer measures and the sets that split every set additively, Carathéodory's theorem that these sets form a σ-algebra on which the outer measure is a measure, generated σ-algebras, the π–λ theorem, and the theorem that two measures that agree on a generating π-system are equal."
---

What is the length of a set of real numbers? For an interval it is the distance between its ends, and for a few disjoint intervals the sum of their lengths. But a measure must give a size to every set of a σ-algebra, and no formula describes all the sets of a σ-algebra that contains the intervals. So how do we know that such a measure exists, and that there is only one?

This page answers both questions for measures in general. For existence, we measure every set from outside, by covering it, and then keep only the sets for which sizes add up. For uniqueness, we show that a measure is determined by its values on a small collection of simple sets. The page [Lebesgue measure](#page-lebesgue-measure) applies the first answer to length, and [Product measures](#page-product-measures) applies the second to areas and volumes.

## Outer measures {topics}`Measure; construction`

(def-outer-measure)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-outer measure
```
:::
::::

An outer measure gives a size to every subset of $\Omega$, but it only promises that the size of a union is *at most* the sum of the sizes. The length of a set $A$ of real numbers arises in this way: cover $A$ by countably many open intervals, add up their lengths, and take the greatest lower bound over all such covers. For another example, on every set $\Omega$ the function with $\mu^*(\emptyset) := 0$ and $\mu^*(A) := 1$ for every nonempty $A$ is an outer measure. If $\Omega$ has two elements or more, it is not a measure on the power set: the two parts of $\Omega = A \cup (\Omega \setminus A)$ have sizes that add up to $2$, not $1$.

Which sets should be kept? Carathéodory's idea is to test a set $E$ by using it to cut every other set in two. If the sizes of the two pieces always add up to the size of the whole, $E$ is a good set.

(def-measurable-set-for-an-outer-measure)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-measurable set for an outer measure
```
:::
::::

For example, $\emptyset$ and $\Omega$ are measurable for every outer measure. For the outer measure above that takes only the values $0$ and $1$, they are the only measurable sets: if $E$ and $\Omega \setminus E$ are both nonempty, then $A := \Omega$ is cut into pieces of size $1$ and $1$.

(theorem-caratheodory)=
::::{prf:theorem} Carathéodory's theorem {topics}`Carathéodory's theorem, Measure; existence, Outer measure; and measures`
:enumerated: false

Let $\mu^*$ be an {term}`outer measure` on a set $\Omega$, and let $\mathcal M$ be the set of the subsets of $\Omega$ that are {term}`measurable for <Measurable set for an outer measure>` $\mu^*$.

1. $\mathcal M$ is a {term}`σ-algebra <Sigma-algebra>` on $\Omega$, and $\mu^*$, restricted to $\mathcal M$, is a {term}`measure`.
2. Every $E \subseteq \Omega$ with $\mu^*(E) = 0$ is in $\mathcal M$.

:::{prf:proof}
:enumerated: false
:class: dropdown

For all $A, E \subseteq \Omega$, $\mu^*(A) \le \mu^*(A \cap E) + \mu^*(A \setminus E)$. This is the third property of an outer measure for the family $A \cap E, A \setminus E, \emptyset, \emptyset, \ldots$, whose sum stops growing after two terms ({term}`infinite sum <Infinite sum of extended nonnegative reals>`). So $E \in \mathcal M$ as soon as "$\ge$" holds for every $A$. We use the laws of [Arithmetic of [0, ∞]](#lemma-extended-arithmetic).

*Part 2.* If $\mu^*(E) = 0$, then $\mu^*(A \cap E) + \mu^*(A \setminus E) \le 0 + \mu^*(A)$, since $\mu^*$ does not decrease from a set to a larger one.

*Complements and finite unions.* $\Omega \in \mathcal M$, and if $E \in \mathcal M$, then $\Omega \setminus E \in \mathcal M$, since the two pieces of $A$ only change places. Let $E, F \in \mathcal M$ and $A \subseteq \Omega$. Cutting $A$ by $E$, and then $A \setminus E$ by $F$, gives

$$\mu^*(A) = \mu^*(A \cap E) + \mu^*((A \setminus E) \cap F) + \mu^*(A \setminus (E \cup F)) \ge \mu^*(A \cap (E \cup F)) + \mu^*(A \setminus (E \cup F)),$$

because $A \cap (E \cup F)$ is the union of $A \cap E$ and $(A \setminus E) \cap F$. So $E \cup F \in \mathcal M$. With complements, $\mathcal M$ also contains $E \cap F$ and $E \setminus F$, and by induction it contains all finite unions of its elements.

*Countable disjoint unions.* Let $(E_n)$ be a {term}`pairwise disjoint family` in $\mathcal M$, with union $U$, and let $U_N := \bigcup_{n < N} E_n \in \mathcal M$. For every $A \subseteq \Omega$, cutting $A \cap U_{N + 1}$ by $E_N$ gives $\mu^*(A \cap U_{N + 1}) = \mu^*(A \cap E_N) + \mu^*(A \cap U_N)$, so by induction $\mu^*(A \cap U_N) = \sum_{n < N} \mu^*(A \cap E_n)$. Hence

$$\mu^*(A) = \mu^*(A \cap U_N) + \mu^*(A \setminus U_N) \ge \sum_{n < N} \mu^*(A \cap E_n) + \mu^*(A \setminus U).$$

This holds for every $N$, so with part 3 of Arithmetic of $[0, \infty]$ and the third property of an outer measure,

$$\mu^*(A) \ge \sum_n \mu^*(A \cap E_n) + \mu^*(A \setminus U) \ge \mu^*(A \cap U) + \mu^*(A \setminus U) \ge \mu^*(A).$$

So all of these are equal. This shows that $U \in \mathcal M$, and for $A := U$ it shows that $\mu^*(U) = \sum_n \mu^*(E_n)$.

*Countable unions.* Let $(E_n)$ be a family in $\mathcal M$. The sets $E_n \setminus \bigcup_{k < n} E_k$ are in $\mathcal M$ and pairwise disjoint, and their union is $\bigcup_n E_n$, since each of its elements has a least $n$ with $\omega \in E_n$, by the [Least element principle](#lemma-least-element-principle). So $\bigcup_n E_n \in \mathcal M$.
:::
::::

So to construct a measure, it is enough to find an outer measure and to show that the simple sets are measurable for it. All the others in the σ-algebra that they generate follow at once.

## Generated σ-algebras {topics}`Sigma-algebra; generated by a collection of sets`

(def-generated-sigma-algebra)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-generated sigma-algebra
```
:::
::::

By part 4 of [Operations in a σ-algebra](#lemma-sigma-algebra-intersection), $\sigma(\mathcal C)$ is a σ-algebra, and by definition it is contained in every other one that contains $\mathcal C$. For example, the {term}`Borel sets <Borel set>` of $\mathbb R$ are the σ-algebra generated by the half-lines $\{x \le t\}$. For a single set $A \subseteq \Omega$, $\sigma(\{A\}) = \{\emptyset, A, \Omega \setminus A, \Omega\}$.

How can we show that every set in $\sigma(\mathcal C)$ has some property? The sets with the property need only form a σ-algebra that contains $\mathcal C$. Often, though, the property passes to unions only when the sets are disjoint or increasing, as with "the measures $\mu$ and $\nu$ agree on this set". Then the sets with the property form a weaker kind of collection, and we need more from $\mathcal C$ in return: that it contains the intersection of every two of its sets.

(def-pi-system)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-pi-system
```
:::
::::

(def-lambda-system)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-lambda-system
```
:::
::::

For example, the half-lines $\{x \le t\}$ form a π-system on $\mathbb R$, since the intersection of two of them is the smaller one. Every σ-algebra is both a π-system and a λ-system.

(theorem-pi-lambda)=
::::{prf:theorem} The π–λ theorem {topics}`Pi-lambda theorem, Sigma-algebra; proving a property of every set`
:enumerated: false

If a {term}`λ-system <Lambda-system>` $\mathcal L$ on a set $\Omega$ contains every element of a {term}`π-system <Pi-system>` $\mathcal P$, then it contains every element of $\sigma(\mathcal P)$ ({term}`generated σ-algebra <Generated sigma-algebra>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $\mathcal L_0$ be the set of the subsets of $\Omega$ that are in every λ-system that contains $\mathcal P$. The three properties of a λ-system pass to $\mathcal L_0$, so it is a λ-system, and $\mathcal L_0 \subseteq \mathcal L$. We show that $\mathcal L_0$ is a σ-algebra. Then $\sigma(\mathcal P) \subseteq \mathcal L_0 \subseteq \mathcal L$, by definition.

*Intersections.* For $A \subseteq \Omega$, let $\mathcal L_A := \{B \subseteq \Omega : A \cap B \in \mathcal L_0\}$. If $A \in \mathcal L_0$, then $\mathcal L_A$ is a λ-system: $A \cap \Omega = A$; $A \cap (B' \setminus B) = (A \cap B') \setminus (A \cap B)$ for $B \subseteq B'$; and $A \cap \bigcup_n B_n = \bigcup_n (A \cap B_n)$, a union of an increasing family if the $B_n$ increase.

Let $A \in \mathcal P$. Then $\mathcal L_A$ contains $\mathcal P$, since $\mathcal P$ is a π-system, so it contains $\mathcal L_0$. In other words, $A \cap B \in \mathcal L_0$ for all $A \in \mathcal P$ and $B \in \mathcal L_0$. So for every $B \in \mathcal L_0$, the λ-system $\mathcal L_B$ contains $\mathcal P$, and hence $\mathcal L_0$. So $A \cap B \in \mathcal L_0$ for all $A, B \in \mathcal L_0$.

*σ-algebra.* $\mathcal L_0$ contains $\Omega$, and $\Omega \setminus A$ for each of its elements $A$, as the difference of $A \subseteq \Omega$. So it contains $A \cup B = \Omega \setminus ((\Omega \setminus A) \cap (\Omega \setminus B))$ for all $A, B \in \mathcal L_0$, and by induction all finite unions. For a family $(A_n)$ in $\mathcal L_0$, the unions $A_0 \cup \cdots \cup A_n$ increase with $n$, so $\bigcup_n A_n \in \mathcal L_0$.
:::
::::

## Uniqueness

(theorem-uniqueness-of-measures)=
::::{prf:theorem} Uniqueness of measures {topics}`Measure; uniqueness, Probability measure; uniqueness`
:enumerated: false

Let $\mathcal P$ be a {term}`π-system <Pi-system>` on $\Omega$, and let $\mu$ and $\nu$ be {term}`measures <Measure>` on the {term}`σ-algebra <Generated sigma-algebra>` $\sigma(\mathcal P)$ with $\mu(A) = \nu(A)$ for every $A \in \mathcal P$. Suppose that $\mathcal P$ contains sets $E_0 \subseteq E_1 \subseteq \cdots$ with union $\Omega$ for which every $\mu(E_k)$ is real. Then $\mu = \nu$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Fix $k$, and let $\mathcal L$ be the set of the $A \in \sigma(\mathcal P)$ with $\mu(A \cap E_k) = \nu(A \cap E_k)$. It contains every $A \in \mathcal P$, since $A \cap E_k \in \mathcal P$. It is a {term}`λ-system <Lambda-system>`:
- $\Omega \in \mathcal L$, since $E_k \in \mathcal P$.
- If $A \subseteq B$ are in $\mathcal L$, then $\mu((B \setminus A) \cap E_k) = \mu(B \cap E_k) - \mu(A \cap E_k)$, by part 2 of [Properties of measures](#lemma-measure-properties), since $\mu(B \cap E_k) \le \mu(E_k)$ is real. The same holds for $\nu$, so $B \setminus A \in \mathcal L$.
- If $(A_n)$ is an increasing family in $\mathcal L$ with union $A$, then $\mu(A \cap E_k) = \sup_n \mu(A_n \cap E_k)$ by part 3 of Properties of measures. The same holds for $\nu$, so $A \in \mathcal L$.

By [The π–λ theorem](#theorem-pi-lambda), $\mathcal L = \sigma(\mathcal P)$. So $\mu(A \cap E_k) = \nu(A \cap E_k)$ for every $A \in \sigma(\mathcal P)$ and every $k$. The sets $A \cap E_k$ increase to $A$, and part 3 of Properties of measures gives $\mu(A) = \nu(A)$.
:::
::::

For example, a {term}`probability measure` $\mu$ on the Borel sets of $\mathbb R$ is determined by the numbers $\mu(\{x \le t\})$, with the half-lines $\{x \le k\}$ as the sets $E_k$. The condition on the $E_k$ matters. Counting measure and twice counting measure on the Borel sets of $\mathbb R$ agree on every half-line, where both are $\infty$, but not on a set with one element.
