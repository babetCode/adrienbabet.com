---
title: "Sets and functions"
---

Every object of ZFC is a set, so pairs, functions and equivalence classes are sets too, each built by an axiom from sets already there. This page states five axioms, Separation, Pairing, Union, Power Set and Choice, and builds the sets that the later pages and the [interface](../../foundations.md) use: subsets, pairs, unions, ordered pairs, products, functions, definition by cases, disjoint unions and quotients. It proves the items [Sets](#if-sets), [Subsets as types](#if-subset), [Function extensionality](#if-funext), [Definition by cases](#if-cases), [Disjoint unions](#if-disj), [Quotients](#if-quot) and [Choice](#if-choice).

## Separation and the empty set

The Axiom of Separation cuts a set out of a given one by a property. It never makes a set out of nothing: every set it gives is a subset of a set that is already there.

(st-ax-sep)=
:::{prf:axiom} Separation
:enumerated: false

For every set $A$ and every property $\varphi(x)$, which may mention other sets ({term}`formula <Formula in ZFC>`), some set $B$ has $x \in B \leftrightarrow x \in A \land \varphi(x)$ for every $x$.
:::

A set that Separation gives is unique, because sets with the same elements are equal. So we can name it.

(st-lem-uniq)=
::::{prf:lemma} Uniqueness of sets
:enumerated: false

For every property $\varphi(x)$: if some set $B$ has $x \in B \leftrightarrow \varphi(x)$ for every $x$, then exactly one set does ({term}`equality <Equality in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $B$ and $B'$ both have the property. For every $x$, $x \in B \leftrightarrow \varphi(x)$ and $\varphi(x) \leftrightarrow x \in B'$, so $x \in B \leftrightarrow x \in B'$, which is $B = B'$ by the definition of equality.
:::
::::

(st-def-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-set in zfc
```
:::
::::

[Separation](#st-ax-sep) gives the set $\{x \in A : \varphi(x)\}$, and [Uniqueness of sets](#st-lem-uniq) makes it the only set with those elements. The empty set is $\emptyset := \{x \in A : x \neq x\}$ for a set $A$, which exists by [Some set exists](#st-lem-some). It has no elements, since $x = x$ for every $x$, and Uniqueness of sets makes it the same set whichever $A$ we start from.

With the definition of equality, Separation proves the item [Sets](#if-sets) of the interface: for a set $\alpha$ and a property $p$, $\{x \in \alpha : p(x)\}$ has $a \in \{x \in \alpha : p(x)\} \leftrightarrow p(a)$ for every $a \in \alpha$, and two sets with the same elements are equal by the definition of $=$. It also proves [Subsets as types](#if-subset): in ZFC, a set $s$ of elements of $\alpha$ is already a set, whose elements are the $x \in \alpha$ with $x \in s$.

## Pairs, unions and power sets

Separation only makes sets smaller. Three axioms make larger ones: a set with two given elements, the union of the elements of a set, and the set of all subsets of a set.

(st-ax-pair)=
:::{prf:axiom} Pairing
:enumerated: false

For all sets $a$ and $b$, some set $p$ has $x \in p \leftrightarrow x = a \lor x = b$ for every $x$.
:::

(st-ax-union)=
:::{prf:axiom} Union
:enumerated: false

For every set $A$, some set $U$ has $x \in U \leftrightarrow \exists y\,(x \in y \land y \in A)$ for every $x$.
:::

(st-ax-pow)=
:::{prf:axiom} Power Set
:enumerated: false

For every set $A$, some set $P$ has $x \in P \leftrightarrow x \subseteq A$ for every $x$.
:::

By [Uniqueness of sets](#st-lem-uniq), each set that [Pairing](#st-ax-pair), [Union](#st-ax-union) and [Power Set](#st-ax-pow) gives is unique, which justifies the names below.

(st-def-pair)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-pair set
```
:::
::::

(st-def-union)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-union set
```
:::
::::

(st-def-pow)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-power set
```
:::
::::

## Definition by cases

A value that depends on whether a statement holds is a set like any other: it is cut out of $\{a, b\}$ by the statement, and $\bigcup$ unwraps it.

(st-def-cases)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-definition by cases in zfc
```
:::
::::

(st-thm-cases)=
::::{prf:theorem} Definition by cases in ZFC
:enumerated: false

For every formula $p$ and all sets $a$ and $b$: if $p$, then `if p then a else b` $= a$; and if $\lnot p$, then `if p then a else b` $= b$ ({term}`definition by cases <Definition by cases in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $C := \{x \in \{a, b\} : (x = a \land p) \lor (x = b \land \lnot p)\}$. Suppose $p$. Then for every $x$, $x \in C \leftrightarrow x = a$: if $x \in C$, then $x = b \land \lnot p$ is false, so $x = a$; and if $x = a$, then $x \in \{a, b\}$ and $x = a \land p$. So $C = \{a\}$, by the definition of equality, since $x \in \{a\} \leftrightarrow x = a$. Then for every $z$, $z \in \bigcup\{a\} \leftrightarrow \exists y\,(z \in y \land y = a) \leftrightarrow z \in a$, the last step by the [Equality laws in ZFC](#st-thm-eq). So $\bigcup C = \bigcup\{a\} = a$. If $\lnot p$, the same argument with $b$ in place of $a$ gives $\bigcup C = b$.
:::
::::

This proves the item [Definition by cases](#if-cases) of the interface. It needs no excluded middle: each of the two cases gives its value. [Excluded middle in ZFC](#st-thm-em) adds that one of the two cases holds for each $p$.

## Ordered pairs and products

A pair $\{a, b\}$ forgets the order of $a$ and $b$. The ordered pair $(a, b)$ remembers it by marking the first entry.

(st-def-opair)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-ordered pair
```
:::
::::

(st-thm-opair)=
::::{prf:theorem} Ordered pairs
:enumerated: false

For all sets $a$, $b$, $c$ and $d$: $(a, b) = (c, d)$ if and only if $a = c$ and $b = d$ ({term}`ordered pair`).

:::{prf:proof}
:enumerated: false
:class: dropdown

All rewriting uses the [Equality laws in ZFC](#st-thm-eq). If $a = c$ and $b = d$, then $\{a\} = \{c\}$ and $\{a, b\} = \{c, d\}$, since $x = a \leftrightarrow x = c$ and $x = b \leftrightarrow x = d$ for every $x$. So $(a, b) = (c, d)$ by the same argument one level up.

Conversely, suppose $(a, b) = (c, d)$. Since $\{a\} \in (a, b)$, also $\{a\} \in (c, d)$, so $\{a\} = \{c\}$ or $\{a\} = \{c, d\}$. In both cases $c \in \{a\}$, so $c = a$. It remains to show $b = d$.

- *If $a = b$,* then $(a, b) = \{\{a\}\}$, so $\{c, d\} \in \{\{a\}\}$ gives $\{c, d\} = \{a\}$, so $d = a = b$.
- *If $a \neq b$,* then $\{a, b\} \in (c, d)$ gives $\{a, b\} = \{c\}$ or $\{a, b\} = \{c, d\}$. The first would give $a = c$ and $b = c$, so $a = b$. So $\{a, b\} = \{c, d\}$, and $b = c$ or $b = d$. If $b = c$, then $b = a$, which we excluded. So $b = d$.
:::
::::

An ordered pair of elements of $A$ and $B$ is a subset of a subset of $A \cup B$, so the pairs can be cut out of $\mathcal P(\mathcal P(A \cup B))$.

(st-lem-prod)=
::::{prf:lemma} Pairs lie in a power set
:enumerated: false

For all sets $A$ and $B$, if $a \in A$ and $b \in B$, then $(a, b) \in \mathcal P(\mathcal P(A \cup B))$ ({term}`power set`, {term}`union set`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every element of $\{a\}$ or of $\{a, b\}$ equals $a$ or $b$, so by the [Equality laws in ZFC](#st-thm-eq) it is in $A$ or in $B$, and so in $A \cup B$. So $\{a\} \subseteq A \cup B$ and $\{a, b\} \subseteq A \cup B$, which makes both elements of $\mathcal P(A \cup B)$. So $(a, b) = \{\{a\}, \{a, b\}\} \subseteq \mathcal P(A \cup B)$, which makes it an element of $\mathcal P(\mathcal P(A \cup B))$.
:::
::::

(st-def-prod)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cartesian product
```
:::
::::

By [Pairs lie in a power set](#st-lem-prod), $A \times B$ has every ordered pair $(a, b)$ with $a \in A$ and $b \in B$ as an element.

## Relations and functions

A relation is a set of ordered pairs, and a function is a relation that pairs each element of its domain with exactly one value.

(st-def-rel)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-relation in zfc
```
:::
::::

(st-def-func)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-function in zfc
```
:::
::::

The value $f(a)$ is well defined: exactly one $b$ has $(a, b) \in f$, and the pair $(a, b)$ determines $b$ by [Ordered pairs](#st-thm-opair). A function is its set of pairs, so two functions with the same values are equal.

(st-thm-funext)=
::::{prf:theorem} Function extensionality in ZFC
:enumerated: false

For all functions $f$ and $g$ on a set $A$: if $f(a) = g(a)$ for every $a \in A$, then $f = g$ ({term}`function <Function in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $p \in f$. Then $p = (a, b)$ for some $a \in A$ and some $b$, and $b = f(a)$ by the definition of the value. So $b = g(a)$, and $(a, g(a)) \in g$, so $p \in g$, rewriting with [Ordered pairs](#st-thm-opair) and the [Equality laws in ZFC](#st-thm-eq). The same argument with $f$ and $g$ exchanged shows that every element of $g$ is in $f$. So $f$ and $g$ have the same elements, and $f = g$ by the definition of equality.
:::
::::

This proves the item [Function extensionality](#if-funext) of the interface. A function can also be given by two rules, one where a property holds and one where it fails.

(st-lem-fcases)=
::::{prf:lemma} Functions by cases
:enumerated: false

For every set $A$, every property $p(x)$, every function $f : \{x \in A : p(x)\} \to B$ and every function $g : \{x \in A : \lnot p(x)\} \to C$, the set $f \cup g$ is a function $A \to B \cup C$ whose value is $f(x)$ where $p(x)$ and $g(x)$ where $\lnot p(x)$ ({term}`function <Function in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every element of $f \cup g$ is a pair $(x, y)$ with $x \in A$ and $y \in B \cup C$, so it is in $A \times (B \cup C)$ by [Pairs lie in a power set](#st-lem-prod). Let $x \in A$, and suppose $p(x)$. Then $(x, f(x)) \in f \cup g$. If $(x, y) \in f$, then $y = f(x)$. If $(x, y) \in g$, then $(x, y) = (x', y')$ for some $x'$ with $\lnot p(x')$, so $x = x'$ by [Ordered pairs](#st-thm-opair), and $\lnot p(x)$ by the [Equality laws in ZFC](#st-thm-eq), which contradicts $p(x)$. So $f(x)$ is the only $y$ with $(x, y) \in f \cup g$. The case $\lnot p(x)$ is the same with $g$, and every $x$ has $p(x)$ or $\lnot p(x)$.
:::
::::

The operations on sets that the later chapters use are all cut out by Separation.

(st-def-setops)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-set operations in zfc
```
:::
::::

The range of $f$ is cut out of $\bigcup\bigcup f$ because the value $b$ of a pair $(a, b) = \{\{a\}, \{a, b\}\}$ in $f$ is an element of $\{a, b\}$, which is an element of $(a, b)$, which is an element of $f$. The restriction $f|_S$ of a function on $\alpha$ to a set $S$ of elements of $\alpha$ is a function on $S$, which is what [Subsets as types](#if-subset) asks for.

## Disjoint unions

The union $\alpha \cup \beta$ merges the elements that $\alpha$ and $\beta$ share. The disjoint union keeps them apart by tagging each element with $0 := \emptyset$ or $1 := 0 \cup \{0\}$. The [ℕ](naturals.md) page makes these the first two natural numbers.

(st-def-disj)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-disjoint union in zfc
```
:::
::::

(st-thm-disj)=
::::{prf:theorem} Disjoint unions in ZFC
:enumerated: false

For all sets $\alpha$ and $\beta$ ({term}`disjoint union <Disjoint union in ZFC>`):

1. `inl a = inl a'` implies $a = a'$, and `inr b = inr b'` implies $b = b'$;
2. `inl a` $\neq$ `inr b` for all $a \in \alpha$ and $b \in \beta$;
3. every element of $\alpha \oplus \beta$ is `inl a` for some $a \in \alpha$ or `inr b` for some $b \in \beta$;
4. for all functions $f$ on $\alpha$ and $g$ on $\beta$, `Sum.elim f g` is a function on $\alpha \oplus \beta$ with value $f(a)$ at `inl a` and $g(b)$ at `inr b`;
5. $1 = \{0\}$, so $1$ has exactly one element.

:::{prf:proof}
:enumerated: false
:class: dropdown

Parts 1 to 3 rewrite with [Ordered pairs](#st-thm-opair) and the [Equality laws in ZFC](#st-thm-eq).

*Part 1.* If $(0, a) = (0, a')$, then $a = a'$ by Ordered pairs, and likewise for $(1, b) = (1, b')$.

*Part 2.* $0 \neq 1$, because $0 \in 0 \cup \{0\} = 1$ but $0 \notin \emptyset = 0$. So $(0, a) \neq (1, b)$, by Ordered pairs.

*Part 3.* An element of $(\{0\} \times \alpha) \cup (\{1\} \times \beta)$ is in $\{0\} \times \alpha$ or in $\{1\} \times \beta$. In the first case it is $(t, a)$ with $t \in \{0\}$ and $a \in \alpha$, so $t = 0$ and it is `inl a`. The second case is the same with $1$, `inr` and $\beta$.

*Part 4.* By part 3, every $x \in \alpha \oplus \beta$ is `inl a` or `inr b`. If $x$ is `inl a`, then by parts 1 and 2 the only pair in `Sum.elim f g` whose first entry is $x$ is $(x, f(a))$: a pair $(\mathtt{inl}\,a', f(a'))$ with `inl a' = inl a` has $a' = a$, and no pair $(\mathtt{inr}\,b, g(b))$ has `inr b = inl a`. So exactly one value belongs to $x$, and it is $f(a)$. The case `inr b` is the same with $g$.

*Part 5.* For every $x$, $x \in 1$ if and only if $x \in \emptyset$ or $x = 0$, which holds if and only if $x = 0$. So $1 = \{0\}$ by the definition of equality, and $0$ is an element of $1$ that every element of $1$ equals.
:::
::::

This proves the item [Disjoint unions](#if-disj) of the interface, with the one-element set $1$.

## Equivalence classes and quotients

A quotient merges the elements that an equivalence relation relates, by replacing each element with the set of the elements related to it.

(st-def-quot)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-quotient in zfc
```
:::
::::

(st-lem-class)=
::::{prf:lemma} Equivalence classes
:enumerated: false

For an equivalence relation $\sim$ on a set $A$ and all $a, b \in A$: $[a] = [b]$ if and only if $a \sim b$ ({term}`quotient <Quotient in ZFC>`, {term}`relation <Relation in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

If $[a] = [b]$: since $a \sim a$ by reflexivity, $a \in [a]$, so $a \in [b]$ by the [Equality laws in ZFC](#st-thm-eq), which says $a \sim b$. Conversely, if $a \sim b$, then for every $x \in A$, $x \sim a$ implies $x \sim b$ by transitivity, and $x \sim b$ implies $x \sim a$, since $b \sim a$ by symmetry. So $[a]$ and $[b]$ have the same elements, and $[a] = [b]$ by the definition of equality.
:::
::::

An operation on $A$ that doesn't distinguish related elements passes to the quotient. The integers and the rational numbers get their operations this way.

(st-lem-wd)=
::::{prf:lemma} Well-defined operations
:enumerated: false

Let $\sim$ be an equivalence relation on a set $A$ ({term}`quotient <Quotient in ZFC>`, {term}`function <Function in ZFC>`).

1. For every binary operation $\ast$ on $A$ such that $a \sim a'$ and $b \sim b'$ imply $a \ast b \sim a' \ast b'$, exactly one binary operation $\bar\ast$ on $A/{\sim}$ has $[a] \mathbin{\bar\ast} [b] = [a \ast b]$ for all $a, b \in A$.
2. For every function $h : A \to A$ such that $a \sim a'$ implies $h(a) \sim h(a')$, exactly one function $\bar h$ on $A/{\sim}$ has $\bar h([a]) = [h(a)]$ for every $a \in A$.
3. For every relation $R$ on $A$ such that $a \sim a'$ and $b \sim b'$ imply $a\,R\,b \leftrightarrow a'\,R\,b'$, exactly one relation $\bar R$ on $A/{\sim}$ has $[a]\,\bar R\,[b] \leftrightarrow a\,R\,b$ for all $a, b \in A$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* Let $\bar\ast$ be the set of the pairs $((c, d), e) \in (A/{\sim} \times A/{\sim}) \times A/{\sim}$ such that $e = [a \ast b]$ for some $a \in c$ and $b \in d$. Every $c \in A/{\sim}$ is $[a]$ for some $a$, and $a \in [a]$, so each $(c, d)$ has at least one such $e$. If $a, a' \in c$ and $b, b' \in d$, then $a \sim a'$ and $b \sim b'$, because $c = [a_0]$ for some $a_0$ and both are related to $a_0$. So $a \ast b \sim a' \ast b'$ by the hypothesis, and $[a \ast b] = [a' \ast b']$ by [Equivalence classes](#st-lem-class). So each $(c, d)$ has exactly one $e$, and $\bar\ast$ is a binary operation with $[a] \mathbin{\bar\ast} [b] = [a \ast b]$. Another operation with this property has the same value at every $([a], [b])$, so it has the same pairs and equals $\bar\ast$, rewriting with the [Equality laws in ZFC](#st-thm-eq).

*Parts 2 and 3* are the same argument: $\bar h$ is the set of the pairs $(c, e)$ with $e = [h(a)]$ for some $a \in c$, and $\bar R$ is the set of the pairs $(c, d)$ with $a\,R\,b$ for some $a \in c$ and $b \in d$, which by the hypothesis is the same as $a\,R\,b$ for all $a \in c$ and $b \in d$.
:::
::::

(st-thm-quot)=
::::{prf:theorem} Quotients in ZFC
:enumerated: false

Let $\sim$ be an equivalence relation on a set $A$ ({term}`quotient <Quotient in ZFC>`):

1. every element of $A/{\sim}$ is $[a]$ for some $a \in A$;
2. $[a] = [b]$ if and only if $a \sim b$;
3. for every function $f$ on $A$ such that $a \sim b$ implies $f(a) = f(b)$, some function $\bar f$ on $A/{\sim}$ has $\bar f([a]) = f(a)$ for every $a \in A$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Part 1 is the definition of $A/{\sim}$, and part 2 is [Equivalence classes](#st-lem-class). For part 3, let $\bar f$ be the set of the pairs $(c, y) \in A/{\sim} \times \operatorname{ran} f$ such that $y = f(a)$ for some $a \in c$ ({term}`set operations <Set operations in ZFC>`). Each $c$ is some $[a]$ and contains $a$, so it has at least one such $y$. If $a, a' \in c$, then $c = [a_0]$ for some $a_0$, and $a \sim a_0$ and $a' \sim a_0$, so $a \sim a'$ by symmetry and transitivity. So $f(a) = f(a')$. So each $c$ has exactly one $y$, which makes $\bar f$ a function, and $\bar f([a]) = f(a)$, rewriting with [Ordered pairs](#st-thm-opair) and the [Equality laws in ZFC](#st-thm-eq).
:::
::::

This proves the item [Quotients](#if-quot) of the interface.

## Choice

The last axiom of this page is the only one that asserts a set that no formula describes: a function that picks an element from each set of a family.

(st-ax-choice)=
:::{prf:axiom} Choice
:enumerated: false

For every function $A$ on a set $I$ with $A(i) \neq \emptyset$ for every $i \in I$, some function $c$ on $I$ has $c(i) \in A(i)$ for every $i \in I$ ({term}`function <Function in ZFC>`).
:::

The Axiom of Choice is often stated for a set $F$ of nonempty sets: some function on $F$ picks an element of each. That form is the one above for the identity function on $F$, and the one above follows from it applied to the range of $A$, by composing the choice function with $A$. The Axiom of Choice is the item [Choice](#if-choice) of the interface, and no other page of this section uses it: the real numbers below are built without it.
