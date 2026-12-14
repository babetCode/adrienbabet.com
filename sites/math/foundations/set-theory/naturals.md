---
title: "ℕ"
---

ZFC builds the natural numbers from the empty set: $0 := \emptyset$, $1 := \{0\}$, $2 := \{0, 1\}$, and so on, each number the set of the numbers below it. The Axiom of Infinity gives a set that contains them all, and Separation cuts $\mathbb N$ out of it. This page proves induction and recursion, defines addition, multiplication and the order by recursion, and proves their laws. Together they make the item [The natural numbers](#if-nat) of the [interface](../../foundations.md).

## The natural numbers

Each natural number is built from the one before it by adding that number as a new element. The natural numbers are what this step reaches from $\emptyset$: the sets that belong to every set that contains $\emptyset$ and is closed under the step.

(st-def-nat)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number in zfc
```
:::
::::

None of the axioms so far gives an infinite set: from finite sets they build only finite sets. The Axiom of Infinity gives one.

(st-ax-inf)=
:::{prf:axiom} Infinity
:enumerated: false

Some set is inductive ({term}`natural number <Natural number in ZFC>`).
:::

The definition of $\mathbb N$ starts from one inductive set $I_0$, but $\mathbb N$ doesn't depend on which one.

(st-lem-natwd)=
::::{prf:lemma} ℕ is well defined
:enumerated: false

For all inductive sets $I$ and $I'$, $\{n \in I : n \in J \text{ for every inductive set } J\} = \{n \in I' : n \in J \text{ for every inductive set } J\}$ ({term}`natural number <Natural number in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

If $n$ is in the first set, then $n \in J$ for every inductive set $J$, so $n \in I'$, since $I'$ is inductive, and $n$ is in the second set. In the same way, every element of the second set is in the first. So the two sets are equal by the definition of equality.
:::
::::

So $\mathbb N$ exists by [Infinity](#st-ax-inf), and by [ℕ is well defined](#st-lem-natwd) it is the same set whichever inductive set $I_0$ we cut it out of.

## Induction and recursion

Induction says that $\mathbb N$ is the smallest inductive set. It is the definition of $\mathbb N$, read in two directions.

(st-thm-ind)=
::::{prf:theorem} Induction
:enumerated: false

$\mathbb N$ is inductive, and every inductive set $S \subseteq \mathbb N$ is $\mathbb N$ ({term}`natural number <Natural number in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

$\emptyset \in I_0$, and $\emptyset \in J$ for every inductive set $J$, so $\emptyset \in \mathbb N$. If $n \in \mathbb N$, then $S(n) \in I_0$, since $n \in I_0$ and $I_0$ is inductive; and $S(n) \in J$ for every inductive set $J$, since $n \in J$. So $S(n) \in \mathbb N$, and $\mathbb N$ is inductive.

If $S \subseteq \mathbb N$ is inductive, then every $n \in \mathbb N$ is in $S$, by the definition of $\mathbb N$. So $\mathbb N \subseteq S \subseteq \mathbb N$, and $S = \mathbb N$ by the definition of equality.
:::
::::

A proof by induction shows that a property holds of every natural number by showing that the set of the natural numbers with the property is inductive: it holds of $0$, and of $S(n)$ whenever it holds of $n$. The first proofs by induction show how the natural numbers sit inside each other.

(st-lem-succ)=
::::{prf:lemma} Successors
:enumerated: false

For all $m, n \in \mathbb N$ ({term}`natural number <Natural number in ZFC>`):

1. $n = 0$, or $n = S(k)$ for some $k \in \mathbb N$;
2. $n \subseteq \mathbb N$;
3. if $k \in n$, then $k \subseteq n$;
4. $n \notin n$;
5. $S(n) \neq 0$;
6. if $S(m) = S(n)$, then $m = n$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Parts 1 to 4 are by [Induction](#st-thm-ind), which also gives $S(n) \in \mathbb N$ for every $n \in \mathbb N$. Every rewriting step uses the [Equality laws in ZFC](#st-thm-eq). Recall that $x \in S(n)$ if and only if $x \in n$ or $x = n$.

*Part 1.* $0 = 0$. If $n$ has the property, then $S(n) = S(k)$ for $k := n \in \mathbb N$.

*Part 2.* $\emptyset \subseteq \mathbb N$. If $n \subseteq \mathbb N$, then every element of $S(n)$ is in $n$, and so in $\mathbb N$, or equals $n$, which is in $\mathbb N$.

*Part 3.* $0$ has no elements. Suppose every element of $n$ is a subset of $n$, and let $k \in S(n)$. If $k \in n$, then $k \subseteq n \subseteq S(n)$. If $k = n$, then $k \subseteq S(n)$, since $n \subseteq S(n)$.

*Part 4.* $0 \notin \emptyset$. Suppose $n \notin n$ and $S(n) \in S(n)$. Then $S(n) \in n$ or $S(n) = n$. If $S(n) \in n$, then $S(n) \subseteq n$ by part 3, so $n \in n$, since $n \in S(n)$. If $S(n) = n$, then $n \in S(n) = n$. Both contradict $n \notin n$.

*Part 5.* $n \in S(n)$, and $0 = \emptyset$ has no elements.

*Part 6.* Since $m \in S(m) = S(n)$, $m \in n$ or $m = n$, and in the same way $n \in m$ or $n = m$. If $m \neq n$, then $m \in n$ and $n \in m$, so $m \subseteq n$ by part 3 and $n \in n$, which contradicts part 4. So $m = n$.
:::
::::

A sequence is often defined by its first term and a rule that gives each later term from the one before it. The Recursion Theorem says that such a definition defines exactly one function on $\mathbb N$. The rule $h$ may also depend on the position $n$.

(st-thm-rec)=
::::{prf:theorem} Recursion Theorem
:enumerated: false

For every set $A$, every $a \in A$ and every function $h : \mathbb N \times A \to A$, exactly one function $f : \mathbb N \to A$ has $f(0) = a$ and $f(S(n)) = h(n, f(n))$ for every $n \in \mathbb N$ ({term}`function <Function in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every rewriting step uses the [Equality laws in ZFC](#st-thm-eq). Call a set $R$ acceptable when $R \subseteq \mathbb N \times A$, $(0, a) \in R$, and $(S(n), h(n, x)) \in R$ for every $(n, x) \in R$. The set $\mathbb N \times A$ is acceptable: $0 \in \mathbb N$ and $S(n) \in \mathbb N$ for every $n \in \mathbb N$ by [Induction](#st-thm-ind), so the pairs $(0, a)$ and $(S(n), h(n, x))$ are in $\mathbb N \times A$ by [Pairs lie in a power set](#st-lem-prod). Let $f$ be the set of the $p \in \mathbb N \times A$ that are in every acceptable set. Then $f$ is acceptable, since $(0, a)$ and each $(S(n), h(n, x))$ for $(n, x) \in f$ are in every acceptable set. And $f$ is a subset of every acceptable set.

*$f$ is a function.* Let $T$ be the set of the $n \in \mathbb N$ such that exactly one $x$ has $(n, x) \in f$. We show that $T$ is inductive, so $T = \mathbb N$ by Induction.

- *$0 \in T$.* $(0, a) \in f$. Suppose $(0, y) \in f$ with $y \neq a$, and let $f' := f \setminus \{(0, y)\}$. Then $f'$ is acceptable: $(0, a) \neq (0, y)$ by [Ordered pairs](#st-thm-opair), so $(0, a) \in f'$; and for $(n, x) \in f'$, the pair $(S(n), h(n, x))$ is in $f$ and differs from $(0, y)$, since $S(n) \neq 0$ by [Successors](#st-lem-succ). So $f \subseteq f'$, which contradicts $(0, y) \in f \setminus f'$.
- *If $n \in T$, then $S(n) \in T$.* Let $x$ be the one set with $(n, x) \in f$. Then $(S(n), h(n, x)) \in f$. Suppose $(S(n), y) \in f$ with $y \neq h(n, x)$, and let $f' := f \setminus \{(S(n), y)\}$. Then $(0, a) \in f'$, since $0 \neq S(n)$. Let $(m, z) \in f'$. If $(S(m), h(m, z)) = (S(n), y)$, then $S(m) = S(n)$ and $h(m, z) = y$ by Ordered pairs, so $m = n$ by Successors, so $z = x$, since $(n, z) \in f$, and $y = h(n, x)$, which we excluded. So $(S(m), h(m, z)) \in f'$, and $f'$ is acceptable, which again contradicts $(S(n), y) \in f \setminus f'$.

So $f$ is a function $\mathbb N \to A$. Since $f$ is acceptable, $f(0) = a$, and $(S(n), h(n, f(n))) \in f$, so $f(S(n)) = h(n, f(n))$.

*Only one function has these values.* Let $g : \mathbb N \to A$ also have $g(0) = a$ and $g(S(n)) = h(n, g(n))$. The set of the $n \in \mathbb N$ with $f(n) = g(n)$ contains $0$, and if it contains $n$, it contains $S(n)$, since $f(S(n)) = h(n, f(n)) = h(n, g(n)) = g(S(n))$. So it is $\mathbb N$ by Induction. Every element of $f$ is $(n, f(n)) = (n, g(n))$ for some $n \in \mathbb N$, so it is in $g$, and in the same way every element of $g$ is in $f$. So $f = g$ by the definition of equality.
:::
::::

## Arithmetic and order

Addition adds $1$ a given number of times, and multiplication adds a given number a given number of times. Both are defined by recursion on the second argument.

(st-def-narith)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number arithmetic in zfc
```
:::
::::

These definitions are instances of the [Recursion Theorem](#st-thm-rec). For each $m \in \mathbb N$, it gives the function $a_m : \mathbb N \to \mathbb N$ with $a_m(0) = m$ and $a_m(S(n)) = S(a_m(n))$, taking $h(n, x) := S(x)$, and addition is the binary operation $\{((m, n), k) \in (\mathbb N \times \mathbb N) \times \mathbb N : k = a_m(n)\}$. Multiplication is built in the same way after addition, with the value $0$ at $0$ and $h(n, x) := x + m$. Since $1 = S(0)$, $n + 1 = S(n + 0) = S(n)$, so we write $n + 1$ for $S(n)$ from now on.

(st-thm-narith)=
::::{prf:theorem} Arithmetic on ℕ in ZFC
:enumerated: false

For all $k, m, n \in \mathbb N$ ({term}`natural number arithmetic <Natural number arithmetic in ZFC>`):

1. $m + 0 = m$, $(k + m) + n = k + (m + n)$ and $m + n = n + m$;
2. $m \cdot 1 = m$, $(k \cdot m) \cdot n = k \cdot (m \cdot n)$ and $m \cdot n = n \cdot m$;
3. $k \cdot (m + n) = k \cdot m + k \cdot n$;
4. if $m + k = n + k$, then $m = n$;
5. if $m \cdot n = 0$, then $m = 0$ or $n = 0$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Each step rewrites with the definitions or with an earlier step, by the [Equality laws in ZFC](#st-thm-eq). Each induction is on $n$, by [Induction](#st-thm-ind), for all values of the other letters. The laws are proved in this order:

1. *$m + 0 = m$* is the definition.
2. *$0 + n = n$*: $0 + 0 = 0$, and $0 + S(n) = S(0 + n) = S(n)$.
3. *$S(m) + n = S(m + n)$*: $S(m) + 0 = S(m) = S(m + 0)$, and $S(m) + S(n) = S(S(m) + n) = S(S(m + n)) = S(m + S(n))$.
4. *$m + n = n + m$*: $m + 0 = m = 0 + m$ by step 2, and $m + S(n) = S(m + n) = S(n + m) = S(n) + m$ by step 3.
5. *$(k + m) + n = k + (m + n)$*: both sides are $k + m$ when $n = 0$, and $(k + m) + S(n) = S((k + m) + n) = S(k + (m + n)) = k + S(m + n) = k + (m + S(n))$.
6. *Part 4*: by induction on $k$. If $m + 0 = n + 0$, then $m = n$. If $m + S(k) = n + S(k)$, then $S(m + k) = S(n + k)$, so $m + k = n + k$ by [Successors](#st-lem-succ), and $m = n$ by the induction hypothesis.
7. *$m \cdot 1 = m$*: $m \cdot S(0) = m \cdot 0 + m = 0 + m = m$ by step 2.
8. *$k \cdot (m + n) = k \cdot m + k \cdot n$*: $k \cdot (m + 0) = k \cdot m = k \cdot m + k \cdot 0$, and $k \cdot (m + S(n)) = k \cdot S(m + n) = k \cdot (m + n) + k = (k \cdot m + k \cdot n) + k = k \cdot m + (k \cdot n + k) = k \cdot m + k \cdot S(n)$ by step 5.
9. *$0 \cdot n = 0$*: $0 \cdot 0 = 0$, and $0 \cdot S(n) = 0 \cdot n + 0 = 0$.
10. *$S(m) \cdot n = m \cdot n + n$*: $S(m) \cdot 0 = 0 = m \cdot 0 + 0$, and $S(m) \cdot S(n) = S(m) \cdot n + S(m) = (m \cdot n + n) + S(m) = m \cdot n + S(n + m) = m \cdot n + (m + S(n)) = (m \cdot n + m) + S(n) = m \cdot S(n) + S(n)$, by steps 3, 4 and 5.
11. *$m \cdot n = n \cdot m$*: $m \cdot 0 = 0 = 0 \cdot m$ by step 9, and $m \cdot S(n) = m \cdot n + m = n \cdot m + m = S(n) \cdot m$ by step 10.
12. *$(k \cdot m) \cdot n = k \cdot (m \cdot n)$*: both sides are $0$ when $n = 0$, and $(k \cdot m) \cdot S(n) = (k \cdot m) \cdot n + k \cdot m = k \cdot (m \cdot n) + k \cdot m = k \cdot (m \cdot n + m) = k \cdot (m \cdot S(n))$ by step 8.
13. *Part 5*: suppose $m \neq 0$ and $n \neq 0$. By Successors, $m = S(m')$ and $n = S(n')$ for some $m', n' \in \mathbb N$, so $m \cdot n = m \cdot n' + S(m') = S(m \cdot n' + m')$, which is not $0$ by Successors.
:::
::::

The order on $\mathbb N$ is membership: $m < n$ when $m \in n$. It is a strict total order.

(st-def-totord)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-strict total order
```
:::
::::

(st-thm-nord)=
::::{prf:theorem} Order on ℕ in ZFC
:enumerated: false

For all $k, m, n \in \mathbb N$ ({term}`natural number arithmetic <Natural number arithmetic in ZFC>`, {term}`strict total order`):

1. $<$ is a strict total order on $\mathbb N$;
2. $m < n$ if and only if $n = m + j$ for some $j \in \mathbb N$ with $j \neq 0$;
3. if $m < n$, then $m + k < n + k$;
4. if $m < n$ and $k \neq 0$, then $m \cdot k < n \cdot k$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Every rewriting step uses the [Equality laws in ZFC](#st-thm-eq), and every induction uses [Induction](#st-thm-ind). Recall that $m < S(n)$ if and only if $m < n$ or $m = n$.

*Part 1.* $<$ is irreflexive, since $n \notin n$ by [Successors](#st-lem-succ). It is transitive: if $k \in m$ and $m \in n$, then $m \subseteq n$ by Successors, so $k \in n$. For totality we need two facts.

- *$0 \le n$ for every $n$*, by induction: $0 = 0$, and if $0 < n$ or $0 = n$, then $0 \in S(n)$.
- *If $m < n$, then $S(m) \le n$*, by induction on $n$. For $n = 0$ there is no $m < 0$. If $m < S(n)$, then $m < n$ or $m = n$. If $m = n$, then $S(m) = S(n)$. If $m < n$, then $S(m) \le n$ by the induction hypothesis, and so $S(m) \in S(n)$.

Now fix $m$, and let $T$ be the set of the $n \in \mathbb N$ with $n < m$, $n = m$ or $m < n$. Then $0 \in T$ by the first fact. Let $n \in T$. If $n < m$, then $S(n) \le m$ by the second fact. If $n = m$, then $m < S(n)$. If $m < n$, then $m \in n \subseteq S(n)$. So $S(n) \in T$, and $T = \mathbb N$ by Induction.

*Part 2.* First, $m < m + S(j)$ for every $j$, by induction on $j$: $m < S(m) = m + S(0)$, and if $m < m + S(j)$, then $m < S(m + S(j)) = m + S(S(j))$. If $j \neq 0$, then $j = S(j')$ for some $j'$ by Successors, so $m < m + j$. Conversely, we show by induction on $n$ that every $m < n$ has $n = m + j$ for some $j \neq 0$. No $m$ is below $0$. If $m < S(n)$, then $m = n$, and $S(n) = m + S(0)$ with $S(0) \neq 0$; or $m < n$, and $n = m + j$ with $j \neq 0$ by the induction hypothesis, so $S(n) = S(m + j) = m + S(j)$ with $S(j) \neq 0$ by Successors.

*Part 3.* By part 2, $n = m + j$ with $j \neq 0$, so $n + k = (m + k) + j$ by [Arithmetic on ℕ in ZFC](#st-thm-narith), and $m + k < n + k$ by part 2.

*Part 4.* By part 2, $n = m + j$ with $j \neq 0$, so $n \cdot k = m \cdot k + j \cdot k$ by Arithmetic on ℕ in ZFC, and $j \cdot k \neq 0$ by its part 5. So $m \cdot k < n \cdot k$ by part 2.
:::
::::

With $m \le n :\Leftrightarrow m < n \lor m = n$, these theorems give the item [The natural numbers](#if-nat). Since $m \cdot 0 = 0$, part 4 gives $m \cdot k \le n \cdot k$ for every $k$ when $m \le n$.
