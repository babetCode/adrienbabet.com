---
title: "ℕ"
subtitle: The natural numbers as sets, with induction, recursion, arithmetic and order
label: page-set-theory-natural-numbers
# subject: Set theory
description: "The natural numbers in ZFC: 0 is the empty set and each number is the set of the numbers below it. The Axiom of Infinity gives the set ℕ, and this page proves induction and recursion, defines addition, multiplication and the order, and proves their laws, which together make the interface's item The natural numbers."
---

ZFC builds the natural numbers from the empty set: $0$ is $\emptyset$, $1$ is $\{0\}$, the next number is $\{0, 1\}$, and so on, each number the set of the numbers below it. The Axiom of Infinity gives a set that contains them all, and Separation cuts $\mathbb N$ out of it. This page proves induction and recursion, defines addition, multiplication and the order by recursion, and proves their laws. Together they make the item [The natural numbers](#interface-natural-numbers) of the [interface](#page-foundations).

## The natural numbers

Each natural number is built from the one before it by adding that number as a new element. The natural numbers are what this step reaches from $\emptyset$: the sets that belong to every set that contains $\emptyset$ and is closed under the step.

(set-theory-def-successor)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-successor in zfc
```
:::
::::

(set-theory-def-inductive-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-inductive set in zfc
```
:::
::::

None of the axioms so far gives an infinite set: from finite sets they build only finite sets. The Axiom of Infinity gives one.

(set-theory-axiom-infinity)=
:::{prf:axiom} Infinity {topics}`Axiom of infinity`
:enumerated: false

Some set is inductive ({term}`inductive set <Inductive set in ZFC>`).
:::

The set of the natural numbers is cut out of an inductive set, and it doesn't depend on which one.

(set-theory-lemma-natural-numbers-well-defined)=
::::{prf:lemma} ℕ is well defined {topics}`Natural number; in ZFC`
:enumerated: false

For all inductive sets $I$ and $I'$, $\{n \in I : n \in J \text{ for every inductive set } J\} = \{n \in I' : n \in J \text{ for every inductive set } J\}$ ({term}`inductive set <Inductive set in ZFC>`, {term}`set-builder notation <Set-builder notation in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

If $n$ is in the first set, then $n \in J$ for every inductive set $J$, so $n \in I'$, since $I'$ is inductive, and $n$ is in the second set. In the same way, every element of the second set is in the first. So the two sets are equal by the definition of {term}`equality <Equality in ZFC>`.
:::
::::

(set-theory-def-natural-number)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number in zfc
```
:::
::::

So $\mathbb N$ exists by [Infinity](#set-theory-axiom-infinity), and by [ℕ is well defined](#set-theory-lemma-natural-numbers-well-defined) it is the same set whichever inductive set $I$ we cut it out of. The first two natural numbers have names of their own.

(set-theory-def-natural-number-zero)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number zero in zfc
```
:::
::::

(set-theory-def-natural-number-one)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number one in zfc
```
:::
::::

So $1 = \emptyset \cup \{\emptyset\} = \{0\}$, and the next natural number, $S(1)$, is $\{0, 1\}$. The sets $\emptyset$ and $\{\emptyset\}$ that tag the two sides of a [disjoint union](#set-theory-def-disjoint-union) are $0$ and $1$.

## Induction and recursion

Induction says that $\mathbb N$ is the smallest inductive set. It is the definition of $\mathbb N$, read in two directions.

(set-theory-theorem-induction)=
::::{prf:theorem} Induction {topics}`Mathematical induction; in ZFC`
:enumerated: false

$\mathbb N$ is inductive, and every inductive set $S \subseteq \mathbb N$ is $\mathbb N$ ({term}`natural number <Natural number in ZFC>`, {term}`inductive set <Inductive set in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $I$ be the inductive set that $\mathbb N$ is cut out of. $\emptyset \in I$, and $\emptyset \in J$ for every inductive set $J$, so $\emptyset \in \mathbb N$. If $n \in \mathbb N$, then $S(n) \in I$, since $n \in I$ and $I$ is inductive; and $S(n) \in J$ for every inductive set $J$, since $n \in J$. So $S(n) \in \mathbb N$, and $\mathbb N$ is inductive.

If $S \subseteq \mathbb N$ is inductive, then every $n \in \mathbb N$ is in $S$, by the definition of $\mathbb N$. So $\mathbb N \subseteq S \subseteq \mathbb N$, and $S = \mathbb N$ by the definition of {term}`equality <Equality in ZFC>`.
:::
::::

A proof by induction shows that a property holds of every natural number by showing that the set of the natural numbers with the property is inductive: it holds of $0$, and of $S(n)$ whenever it holds of $n$. The first proofs by induction show how the natural numbers sit inside each other.

(set-theory-lemma-successors)=
::::{prf:lemma} Successors {topics}`Successor in ZFC; laws`
:enumerated: false

For all $m, n \in \mathbb N$ ({term}`natural number <Natural number in ZFC>`, {term}`zero <Natural number zero in ZFC>`, {term}`successor <Successor in ZFC>`):

1. $n = 0$, or $n = S(k)$ for some $k \in \mathbb N$;
2. $n \subseteq \mathbb N$;
3. if $k \in n$, then $k \subseteq n$;
4. $n \notin n$;
5. $S(n) \neq 0$;
6. if $S(m) = S(n)$, then $m = n$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Parts 1 to 4 are by [Induction](#set-theory-theorem-induction), which also gives $S(n) \in \mathbb N$ for every $n \in \mathbb N$. Every rewriting step uses the [Equality laws in ZFC](#set-theory-theorem-equality-laws). Recall that $x \in S(n)$ if and only if $x \in n$ or $x = n$.

*Part 1.* $0 = 0$. If $n$ has the property, then $S(n) = S(k)$ for $k := n \in \mathbb N$.

*Part 2.* $\emptyset \subseteq \mathbb N$. If $n \subseteq \mathbb N$, then every element of $S(n)$ is in $n$, and so in $\mathbb N$, or equals $n$, which is in $\mathbb N$.

*Part 3.* $0$ has no elements. Suppose every element of $n$ is a subset of $n$, and let $k \in S(n)$. If $k \in n$, then $k \subseteq n \subseteq S(n)$. If $k = n$, then $k \subseteq S(n)$, since $n \subseteq S(n)$.

*Part 4.* $0 \notin \emptyset$. Suppose $n \notin n$ and $S(n) \in S(n)$. Then $S(n) \in n$ or $S(n) = n$. If $S(n) \in n$, then $S(n) \subseteq n$ by part 3, so $n \in n$, since $n \in S(n)$. If $S(n) = n$, then $n \in S(n) = n$. Both contradict $n \notin n$.

*Part 5.* $n \in S(n)$, and $0 = \emptyset$ has no elements.

*Part 6.* Since $m \in S(m) = S(n)$, $m \in n$ or $m = n$, and in the same way $n \in m$ or $n = m$. If $m \neq n$, then $m \in n$ and $n \in m$, so $m \subseteq n$ by part 3 and $n \in n$, which contradicts part 4. So $m = n$.
:::
::::

A sequence is often defined by its first term and a rule that gives each later term from the one before it. The Recursion Theorem says that such a definition defines exactly one function on $\mathbb N$. The rule may change from step to step: it is a family $(h_n)_{n \in \mathbb N}$ of functions $h_n : A \to A$, that is, a function $h$ on $\mathbb N$ whose value $h_n$ at each $n$ is a function $A \to A$.

(set-theory-theorem-recursion)=
::::{prf:theorem} Recursion Theorem {topics}`Recursion; in ZFC`
:enumerated: false

For every set $A$, every $a \in A$ and every family $(h_n)_{n \in \mathbb N}$ of functions $h_n : A \to A$, exactly one function $f : \mathbb N \to A$ has $f(0) = a$ and $f(S(n)) = h_n(f(n))$ for every $n \in \mathbb N$ ({term}`function <Function in ZFC>`, {term}`natural number <Natural number in ZFC>`, {term}`successor <Successor in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every rewriting step uses the [Equality laws in ZFC](#set-theory-theorem-equality-laws). Call a set $R$ acceptable when $R \subseteq \mathbb N \times A$, $(0, a) \in R$, and $(S(n), h_n(x)) \in R$ for every $(n, x) \in R$. The set $\mathbb N \times A$ is acceptable: $0 \in \mathbb N$ and $S(n) \in \mathbb N$ for every $n \in \mathbb N$ by [Induction](#set-theory-theorem-induction), so the pairs $(0, a)$ and $(S(n), h_n(x))$ are in $\mathbb N \times A$ by [Pairs lie in a power set](#set-theory-lemma-pairs-in-power-set). Let $f$ be the set of the $p \in \mathbb N \times A$ that are in every acceptable set. Then $f$ is acceptable, since $(0, a)$ and each $(S(n), h_n(x))$ for $(n, x) \in f$ are in every acceptable set. And $f$ is a subset of every acceptable set.

*$f$ is a function.* Let $T$ be the set of the $n \in \mathbb N$ such that exactly one $x$ has $(n, x) \in f$. We show that $T$ is inductive, so $T = \mathbb N$ by Induction.

- *$0 \in T$.* $(0, a) \in f$. Suppose $(0, y) \in f$ with $y \neq a$, and let $f' := f \setminus \{(0, y)\}$. Then $f'$ is acceptable: $(0, a) \neq (0, y)$ by [Ordered pairs](#set-theory-theorem-ordered-pairs), so $(0, a) \in f'$; and for $(n, x) \in f'$, the pair $(S(n), h_n(x))$ is in $f$ and differs from $(0, y)$, since $S(n) \neq 0$ by [Successors](#set-theory-lemma-successors). So $f \subseteq f'$, which contradicts $(0, y) \in f \setminus f'$.
- *If $n \in T$, then $S(n) \in T$.* Let $x$ be the one set with $(n, x) \in f$. Then $(S(n), h_n(x)) \in f$. Suppose $(S(n), y) \in f$ with $y \neq h_n(x)$, and let $f' := f \setminus \{(S(n), y)\}$. Then $(0, a) \in f'$, since $0 \neq S(n)$. Let $(m, z) \in f'$. If $(S(m), h_m(z)) = (S(n), y)$, then $S(m) = S(n)$ and $h_m(z) = y$ by Ordered pairs, so $m = n$ by Successors, so $z = x$, since $(n, z) \in f$, and $y = h_n(x)$, which we excluded. So $(S(m), h_m(z)) \in f'$, and $f'$ is acceptable, which again contradicts $(S(n), y) \in f \setminus f'$.

So $f$ is a function $\mathbb N \to A$. Since $f$ is acceptable, $f(0) = a$, and $(S(n), h_n(f(n))) \in f$, so $f(S(n)) = h_n(f(n))$.

*Only one function has these values.* Let $g : \mathbb N \to A$ also have $g(0) = a$ and $g(S(n)) = h_n(g(n))$. The set of the $n \in \mathbb N$ with $f(n) = g(n)$ contains $0$, and if it contains $n$, it contains $S(n)$, since $f(S(n)) = h_n(f(n)) = h_n(g(n)) = g(S(n))$. So it is $\mathbb N$ by Induction, and $f = g$ by [Function extensionality in ZFC](#set-theory-theorem-function-extensionality).
:::
::::

## Arithmetic and order

Addition adds $1$ a given number of times, and multiplication adds a given number a given number of times. Both are defined by recursion on the second argument.

(set-theory-def-natural-number-addition)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number addition in zfc
```
:::
::::

(set-theory-def-natural-number-multiplication)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number multiplication in zfc
```
:::
::::

These definitions are instances of the [Recursion Theorem](#set-theory-theorem-recursion). For each $m \in \mathbb N$, it gives the function $a_m : \mathbb N \to \mathbb N$ with $a_m(0) = m$ and $a_m(S(n)) = S(a_m(n))$, taking every $h_n$ to be the function $x \mapsto S(x)$ on $\mathbb N$, and addition is the binary operation $\{((m, n), k) \in (\mathbb N \times \mathbb N) \times \mathbb N : k = a_m(n)\}$. Multiplication is built in the same way after addition, with the value $0$ at $0$ and $h_n(x) := x + m$.

(set-theory-theorem-natural-number-arithmetic)=
::::{prf:theorem} Arithmetic on ℕ in ZFC {topics}`Natural number; arithmetic in ZFC`
:enumerated: false

For all $k, m, n \in \mathbb N$ ({term}`addition <Natural number addition in ZFC>`, {term}`multiplication <Natural number multiplication in ZFC>`, {term}`one <Natural number one in ZFC>`):

1. $n + 1 = S(n)$, and $m + 0 = m$, $m + (n + 1) = (m + n) + 1$, $m \cdot 0 = 0$ and $m \cdot (n + 1) = m \cdot n + m$;
2. $(k + m) + n = k + (m + n)$ and $m + n = n + m$;
3. $m \cdot 1 = m$, $(k \cdot m) \cdot n = k \cdot (m \cdot n)$ and $m \cdot n = n \cdot m$;
4. $k \cdot (m + n) = k \cdot m + k \cdot n$;
5. if $m + k = n + k$, then $m = n$;
6. if $m \cdot n = 0$, then $m = 0$ or $n = 0$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Each step rewrites with the definitions or with an earlier step, by the [Equality laws in ZFC](#set-theory-theorem-equality-laws). Each induction is on $n$, by [Induction](#set-theory-theorem-induction), for all values of the other letters. The laws are proved in this order:

1. *Part 1*: the equations $m + 0 = m$, $m + S(n) = S(m + n)$, $m \cdot 0 = 0$ and $m \cdot S(n) = m \cdot n + m$ hold, because the [Recursion Theorem](#set-theory-theorem-recursion) gives functions with these values. Since $1 = S(0)$, $n + 1 = S(n + 0) = S(n)$, and then $m + (n + 1) = m + S(n) = S(m + n) = (m + n) + 1$ and $m \cdot (n + 1) = m \cdot S(n) = m \cdot n + m$.
2. *$0 + n = n$*: $0 + 0 = 0$, and $0 + S(n) = S(0 + n) = S(n)$.
3. *$S(m) + n = S(m + n)$*: $S(m) + 0 = S(m) = S(m + 0)$, and $S(m) + S(n) = S(S(m) + n) = S(S(m + n)) = S(m + S(n))$.
4. *$m + n = n + m$*: $m + 0 = m = 0 + m$ by step 2, and $m + S(n) = S(m + n) = S(n + m) = S(n) + m$ by step 3.
5. *$(k + m) + n = k + (m + n)$*: both sides are $k + m$ when $n = 0$, and $(k + m) + S(n) = S((k + m) + n) = S(k + (m + n)) = k + S(m + n) = k + (m + S(n))$.
6. *Part 5*: by induction on $k$. If $m + 0 = n + 0$, then $m = n$. If $m + S(k) = n + S(k)$, then $S(m + k) = S(n + k)$, so $m + k = n + k$ by [Successors](#set-theory-lemma-successors), and $m = n$ by the induction hypothesis.
7. *$m \cdot 1 = m$*: $m \cdot S(0) = m \cdot 0 + m = 0 + m = m$ by step 2.
8. *$k \cdot (m + n) = k \cdot m + k \cdot n$*: $k \cdot (m + 0) = k \cdot m = k \cdot m + k \cdot 0$, and $k \cdot (m + S(n)) = k \cdot S(m + n) = k \cdot (m + n) + k = (k \cdot m + k \cdot n) + k = k \cdot m + (k \cdot n + k) = k \cdot m + k \cdot S(n)$ by step 5.
9. *$0 \cdot n = 0$*: $0 \cdot 0 = 0$, and $0 \cdot S(n) = 0 \cdot n + 0 = 0$.
10. *$S(m) \cdot n = m \cdot n + n$*: $S(m) \cdot 0 = 0 = m \cdot 0 + 0$, and $S(m) \cdot S(n) = S(m) \cdot n + S(m) = (m \cdot n + n) + S(m) = m \cdot n + S(n + m) = m \cdot n + (m + S(n)) = (m \cdot n + m) + S(n) = m \cdot S(n) + S(n)$, by steps 3, 4 and 5.
11. *$m \cdot n = n \cdot m$*: $m \cdot 0 = 0 = 0 \cdot m$ by step 9, and $m \cdot S(n) = m \cdot n + m = n \cdot m + m = S(n) \cdot m$ by step 10.
12. *$(k \cdot m) \cdot n = k \cdot (m \cdot n)$*: both sides are $0$ when $n = 0$, and $(k \cdot m) \cdot S(n) = (k \cdot m) \cdot n + k \cdot m = k \cdot (m \cdot n) + k \cdot m = k \cdot (m \cdot n + m) = k \cdot (m \cdot S(n))$ by step 8.
13. *Part 6*: suppose $m \neq 0$ and $n \neq 0$. By Successors, $m = S(m')$ and $n = S(n')$ for some $m', n' \in \mathbb N$, so $m \cdot n = m \cdot n' + S(m') = S(m \cdot n' + m')$, which is not $0$ by Successors.
:::
::::

By part 1 of [Arithmetic on ℕ in ZFC](#set-theory-theorem-natural-number-arithmetic), we write $n + 1$ for $S(n)$ from now on. The order on $\mathbb N$ is membership: $m < n$ when $m \in n$.

(set-theory-def-natural-number-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number order in zfc
```
:::
::::

The order on $\mathbb N$ is a strict total order, and each strict order comes with a non-strict one.

(set-theory-def-strict-total-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-strict total order in zfc
```
:::
::::

(set-theory-def-non-strict-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-non-strict order in zfc
```
:::
::::

The interface orders its sets by a non-strict order $\le$, and defines $<$ from it. A strict total order gives such a $\le$, and gives $<$ back.

(set-theory-lemma-linear-orders)=
::::{prf:lemma} Linear orders from strict total orders {topics}`Linear order; in ZFC`
:enumerated: false

For a strict total order $<$ on a set $A$, its non-strict order $\le$ has, for all $a, b, c \in A$ ({term}`strict total order <Strict total order in ZFC>`, {term}`non-strict order <Non-strict order in ZFC>`):

1. $a \le a$;
2. if $a \le b$ and $b \le c$, then $a \le c$;
3. if $a \le b$ and $b \le a$, then $a = b$;
4. $a \le b$ or $b \le a$;
5. $a < b$ if and only if $a \le b$ and $a \neq b$.

So $\le$ is a [linear order](#interface-def-linear-order), and $<$ is its [strict order](#interface-def-strict-order).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every rewriting step uses the [Equality laws in ZFC](#set-theory-theorem-equality-laws). Part 1 holds because $a = a$. For part 2, if $a = b$ or $b = c$, rewriting gives $a \le c$; otherwise $a < b$ and $b < c$, so $a < c$ by transitivity. For part 3, if $a \neq b$, then $a < b$ and $b < a$, so $a < a$ by transitivity, which irreflexivity excludes. Part 4 is totality: $a < b$ or $a = b$ gives $a \le b$, and $b < a$ gives $b \le a$. For part 5, if $a < b$, then $a \le b$, and $a \neq b$, since $a = b$ would give $a < a$; conversely, $a \le b$ and $a \neq b$ leave $a < b$.
:::
::::

(set-theory-theorem-natural-number-order)=
::::{prf:theorem} Order on ℕ in ZFC {topics}`Natural number; order in ZFC`
:enumerated: false

For all $k, m, n \in \mathbb N$ ({term}`order <Natural number order in ZFC>`, {term}`strict total order <Strict total order in ZFC>`, {term}`non-strict order <Non-strict order in ZFC>`, {term}`addition <Natural number addition in ZFC>`, {term}`multiplication <Natural number multiplication in ZFC>`):

1. $<$ is a strict total order on $\mathbb N$;
2. $0 \le n$;
3. $m < n$ if and only if $n = m + j$ for some $j \in \mathbb N$ with $j \neq 0$;
4. if $m < n$, then $m + k < n + k$;
5. if $m < n$ and $k \neq 0$, then $m \cdot k < n \cdot k$;
6. if $m \le n$, then $m + k \le n + k$ and $m \cdot k \le n \cdot k$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Every rewriting step uses the [Equality laws in ZFC](#set-theory-theorem-equality-laws), and every induction uses [Induction](#set-theory-theorem-induction). Recall that $m < n + 1$ if and only if $m < n$ or $m = n$, since $n + 1 = S(n)$ by [Arithmetic on ℕ in ZFC](#set-theory-theorem-natural-number-arithmetic).

*Part 2*, by induction: $0 = 0$, and if $0 < n$ or $0 = n$, then $0 \in n + 1$.

*Part 1.* $<$ is irreflexive, since $n \notin n$ by [Successors](#set-theory-lemma-successors). It is transitive: if $k \in m$ and $m \in n$, then $m \subseteq n$ by Successors, so $k \in n$. For totality we first show that $m < n$ implies $m + 1 \le n$, by induction on $n$. For $n = 0$ there is no $m < 0$. If $m < n + 1$, then $m < n$ or $m = n$. If $m = n$, then $m + 1 = n + 1$. If $m < n$, then $m + 1 \le n$ by the induction hypothesis, and so $m + 1 \in n + 1$.

Now fix $m$, and let $T$ be the set of the $n \in \mathbb N$ with $n < m$, $n = m$ or $m < n$. Then $0 \in T$ by part 2. Let $n \in T$. If $n < m$, then $n + 1 \le m$. If $n = m$, then $m < n + 1$. If $m < n$, then $m \in n \subseteq n + 1$. So $n + 1 \in T$, and $T = \mathbb N$ by Induction.

*Part 3.* First, $m < m + (j + 1)$ for every $j$, by induction on $j$: $m < m + 1 = m + (0 + 1)$, and if $m < m + (j + 1)$, then $m < (m + (j + 1)) + 1 = m + ((j + 1) + 1)$. If $j \neq 0$, then $j = j' + 1$ for some $j'$ by Successors, so $m < m + j$. Conversely, we show by induction on $n$ that every $m < n$ has $n = m + j$ for some $j \neq 0$. No $m$ is below $0$. If $m < n + 1$, then $m = n$, and $n + 1 = m + 1$ with $1 \neq 0$; or $m < n$, and $n = m + j$ with $j \neq 0$ by the induction hypothesis, so $n + 1 = (m + j) + 1 = m + (j + 1)$ with $j + 1 \neq 0$ by Successors.

*Part 4.* By part 3, $n = m + j$ with $j \neq 0$, so $n + k = (m + k) + j$ by Arithmetic on ℕ in ZFC, and $m + k < n + k$ by part 3.

*Part 5.* By part 3, $n = m + j$ with $j \neq 0$, so $n \cdot k = m \cdot k + j \cdot k$ by Arithmetic on ℕ in ZFC, and $j \cdot k \neq 0$ by its part 6. So $m \cdot k < n \cdot k$ by part 3.

*Part 6.* If $m = n$, both claims hold by rewriting. If $m < n$, part 4 gives $m + k < n + k$. If $k = 0$, then $m \cdot k = 0 = n \cdot k$ by Arithmetic on ℕ in ZFC, and otherwise part 5 gives $m \cdot k < n \cdot k$.
:::
::::

These results give the item [The natural numbers](#interface-natural-numbers) of the interface. [Induction](#set-theory-theorem-induction) and parts 5 and 6 of [Successors](#set-theory-lemma-successors) make $\mathbb N$, with $0$ and $n + 1 = S(n)$, a set of natural numbers in the interface's sense. The [Recursion Theorem](#set-theory-theorem-recursion) is its recursion, with $S(n)$ written $n + 1$. [Arithmetic on ℕ in ZFC](#set-theory-theorem-natural-number-arithmetic) gives the laws of addition and multiplication, and [Order on ℕ in ZFC](#set-theory-theorem-natural-number-order), with [Linear orders from strict total orders](#set-theory-lemma-linear-orders), the laws of the order $\le$.
