---
title: "Sets and functions"
subtitle: Separation, pairs, unions, power sets and choice, and the sets built from them
label: page-set-theory-sets-and-functions
# subject: Set theory
description: "Five axioms of ZFC, Separation, Pairing, Union, Power Set and Choice, and the sets built from them: subsets, pairs, unions, ordered pairs, products, functions, definition by cases, disjoint unions and quotients. It proves the interface's items about sets, subsets, functions, power sets, function sets, disjoint unions and a one-element set."
---

Every object of ZFC is a set, so pairs, functions and equivalence classes are sets too, each built by an axiom from sets already there. This page states five axioms, Separation, Pairing, Union, Power Set and Choice, and builds the sets that the later pages and the [interface](#page-foundations) use: subsets, pairs, unions, ordered pairs, products, functions, function sets, definition by cases, disjoint unions and quotients. It proves the items [Sets](#interface-sets), [Power sets](#interface-power-sets), [Definition by cases](#interface-definition-by-cases), [Function extensionality](#interface-function-extensionality), [Functions from rules](#interface-functions-from-rules), [Subsets are sets](#interface-subsets), [Function sets](#interface-function-sets), [Disjoint unions](#interface-disjoint-unions) and [A one-element set](#interface-one-element-set).

## Separation and the empty set

The Axiom of Separation cuts a set out of a given one by a property. It never makes a set out of nothing: every set it gives is a subset of a set that is already there.

(set-theory-axiom-separation)=
:::{prf:axiom} Separation {topics}`Axiom of separation`
:enumerated: false

For every {term}`set <Set in ZFC>` $A$ and every {term}`formula <Formula in ZFC>` $\varphi(x)$, which may mention other sets, some set $B$ has $x \in B \leftrightarrow (x \in A \land \varphi(x))$ for every $x$.
:::

A set that Separation gives is unique, because sets with the same elements are equal. So we can name it.

(set-theory-lemma-uniqueness-of-sets)=
::::{prf:lemma} Uniqueness of sets {topics}`Axiom of extensionality; uniqueness of sets`
:enumerated: false

For every {term}`formula <Formula in ZFC>` $\varphi(x)$: if some set $B$ has $x \in B \leftrightarrow \varphi(x)$ for every $x$, then exactly one set does ({term}`unique existence <Unique existence in ZFC>`, {term}`equality <Equality in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $B$ and $B'$ both have the property. For every $x$, $x \in B \leftrightarrow \varphi(x)$ and $\varphi(x) \leftrightarrow x \in B'$, so $x \in B \leftrightarrow x \in B'$, which is $B = B'$ by the definition of {term}`equality <Equality in ZFC>`.
:::
::::

(set-theory-def-set-builder-notation)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-set-builder notation in zfc
```
:::
::::

[Separation](#set-theory-axiom-separation) gives a set $\{x \in A : \varphi(x)\}$, and [Uniqueness of sets](#set-theory-lemma-uniqueness-of-sets) makes it the only set with those elements.

(set-theory-def-empty-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-empty set in zfc
```
:::
::::

The empty set exists: for a set $A$, which exists by [Some set exists](#set-theory-lemma-some-set-exists), the set $\{x \in A : x \neq x\}$ has no elements, since $x = x$ for every $x$ by the [Equality laws in ZFC](#set-theory-theorem-equality-laws). By Uniqueness of sets, it is the only set with no elements, whichever $A$ we start from. Separation also gives the difference and the intersection of two sets.

(set-theory-def-difference)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-difference in zfc
```
:::
::::

(set-theory-def-intersection)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-intersection in zfc
```
:::
::::

With the definition of equality, Separation proves the item [Sets](#interface-sets) of the interface: for a set $A$ and a property $p$, the set $\{x \in A : p(x)\}$ has $a \in \{x \in A : p(x)\} \leftrightarrow p(a)$ for every $a \in A$, and two sets with the same elements are equal by the definition of $=$. It also proves the first half of [Subsets are sets](#interface-subsets): in ZFC, a subset of a set is itself a set, since every object is.

## Pairs, unions and power sets

Separation only makes sets smaller. Three axioms make larger ones: a set with two given elements, the union of the elements of a set, and the set of all subsets of a set.

(set-theory-axiom-pairing)=
:::{prf:axiom} Pairing {topics}`Axiom of pairing`
:enumerated: false

For all {term}`sets <Set in ZFC>` $a$ and $b$, some set $p$ has $x \in p \leftrightarrow (x = a \lor x = b)$ for every $x$.
:::

(set-theory-axiom-union)=
:::{prf:axiom} Union {topics}`Axiom of union`
:enumerated: false

For every {term}`set <Set in ZFC>` $A$, some set $U$ has $x \in U \leftrightarrow \exists y\,(x \in y \land y \in A)$ for every $x$.
:::

(set-theory-axiom-power-set)=
:::{prf:axiom} Power Set {topics}`Axiom of power set`
:enumerated: false

For every {term}`set <Set in ZFC>` $A$, some set $P$ has $x \in P \leftrightarrow x \subseteq A$ for every $x$ ({term}`subset <Subset in ZFC>`).
:::

By [Uniqueness of sets](#set-theory-lemma-uniqueness-of-sets), each set that [Pairing](#set-theory-axiom-pairing), [Union](#set-theory-axiom-union) and [Power Set](#set-theory-axiom-power-set) gives is unique, which justifies the names below.

(set-theory-def-pair-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-pair set in zfc
```
:::
::::

(set-theory-def-singleton)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-singleton in zfc
```
:::
::::

(set-theory-def-union-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-union set in zfc
```
:::
::::

(set-theory-def-union-of-two-sets)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-union of two sets in zfc
```
:::
::::

(set-theory-def-power-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-power set in zfc
```
:::
::::

By [Power Set](#set-theory-axiom-power-set), every set has a power set, whose elements are exactly its subsets. This proves the item [Power sets](#interface-power-sets) of the interface.

## Definition by cases

A value that depends on whether a statement holds is a set like every other: it is cut out of $\{a, b\}$ by the statement, and $\bigcup$ unwraps it.

(set-theory-def-definition-by-cases)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-definition by cases in zfc
```
:::
::::

(set-theory-theorem-definition-by-cases)=
::::{prf:theorem} Definition by cases in ZFC {topics}`Definition by cases; in ZFC`
:enumerated: false

For every {term}`formula <Formula in ZFC>` $p$ and all sets $a$ and $b$: if $p$, then $\begin{cases} a & \text{if } p, \\ b & \text{otherwise} \end{cases} = a$; and if $\lnot p$, then $\begin{cases} a & \text{if } p, \\ b & \text{otherwise} \end{cases} = b$ ({term}`definition by cases <Definition by cases in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $C := \{x \in \{a, b\} : (x = a \land p) \lor (x = b \land \lnot p)\}$, so that the value by cases is $\bigcup C$. Suppose $p$. Then for every $x$, $x \in C \leftrightarrow x = a$: if $x \in C$, then $x = b \land \lnot p$ is false, so $x = a$; and if $x = a$, then $x \in \{a, b\}$ and $x = a \land p$. So $C = \{a\}$, by the definition of {term}`equality <Equality in ZFC>`, since $x \in \{a\} \leftrightarrow x = a$ by the definitions of the {term}`singleton <Singleton in ZFC>` and the {term}`pair set <Pair set in ZFC>`. Then for every $z$, $z \in \bigcup\{a\} \leftrightarrow \exists y\,(z \in y \land y = a) \leftrightarrow z \in a$, the last step by the [Equality laws in ZFC](#set-theory-theorem-equality-laws). So $\bigcup C = \bigcup\{a\} = a$. If $\lnot p$, the same argument with $b$ in place of $a$ gives $\bigcup C = b$.
:::
::::

This proves the item [Definition by cases](#interface-definition-by-cases) of the interface. It needs no excluded middle: each of the two cases gives its value. [Excluded middle in ZFC](#set-theory-theorem-excluded-middle) adds that one of the two cases holds for each $p$.

## Ordered pairs and products

A pair $\{a, b\}$ forgets the order of $a$ and $b$. The ordered pair $(a, b)$ remembers it by marking the first entry.

(set-theory-def-ordered-pair)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-ordered pair in zfc
```
:::
::::

(set-theory-theorem-ordered-pairs)=
::::{prf:theorem} Ordered pairs {topics}`Ordered pair; in ZFC`
:enumerated: false

For all sets $a$, $b$, $c$ and $d$: $(a, b) = (c, d)$ if and only if $a = c$ and $b = d$ ({term}`ordered pair <Ordered pair in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

All rewriting uses the [Equality laws in ZFC](#set-theory-theorem-equality-laws). If $a = c$ and $b = d$, then $\{a\} = \{c\}$ and $\{a, b\} = \{c, d\}$, since $x = a \leftrightarrow x = c$ and $x = b \leftrightarrow x = d$ for every $x$. So $(a, b) = (c, d)$ by the same argument one level up.

Conversely, suppose $(a, b) = (c, d)$. Since $\{a\} \in (a, b)$, also $\{a\} \in (c, d)$, so $\{a\} = \{c\}$ or $\{a\} = \{c, d\}$. In both cases $c \in \{a\}$, so $c = a$. It remains to show $b = d$.

- *If $a = b$,* then $(a, b) = \{\{a\}\}$, so $\{c, d\} \in \{\{a\}\}$ gives $\{c, d\} = \{a\}$, so $d = a = b$.
- *If $a \neq b$,* then $\{a, b\} \in (c, d)$ gives $\{a, b\} = \{c\}$ or $\{a, b\} = \{c, d\}$. The first would give $a = c$ and $b = c$, so $a = b$. So $\{a, b\} = \{c, d\}$, and $b = c$ or $b = d$. If $b = c$, then $b = a$, which we excluded. So $b = d$.
:::
::::

An ordered pair of elements of $A$ and $B$ is a subset of a subset of $A \cup B$, so the pairs can be cut out of $\mathcal P(\mathcal P(A \cup B))$.

(set-theory-lemma-pairs-in-power-set)=
::::{prf:lemma} Pairs lie in a power set {topics}`Cartesian product; in ZFC, Power set; contains the pairs`
:enumerated: false

For all sets $A$ and $B$, if $a \in A$ and $b \in B$, then $(a, b) \in \mathcal P(\mathcal P(A \cup B))$ ({term}`ordered pair <Ordered pair in ZFC>`, {term}`power set <Power set in ZFC>`, {term}`union <Union of two sets in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every element of $\{a\}$ or of $\{a, b\}$ equals $a$ or $b$, so by the [Equality laws in ZFC](#set-theory-theorem-equality-laws) it is in $A$ or in $B$, and so in $A \cup B$. So $\{a\} \subseteq A \cup B$ and $\{a, b\} \subseteq A \cup B$, which makes both elements of $\mathcal P(A \cup B)$. So $(a, b) = \{\{a\}, \{a, b\}\} \subseteq \mathcal P(A \cup B)$, which makes it an element of $\mathcal P(\mathcal P(A \cup B))$.
:::
::::

(set-theory-def-cartesian-product)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cartesian product in zfc
```
:::
::::

By [Pairs lie in a power set](#set-theory-lemma-pairs-in-power-set), $A \times B$ has every ordered pair $(a, b)$ with $a \in A$ and $b \in B$ as an element.

## Relations and functions

A relation is a set of ordered pairs, and a function is a relation that pairs each element of its domain with exactly one value.

(set-theory-def-relation)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-relation in zfc
```
:::
::::

(set-theory-def-function)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-function in zfc
```
:::
::::

A pair $(a, b)$ in $f$ determines its second entry $b$ by [Ordered pairs](#set-theory-theorem-ordered-pairs), so $f(a)$ names the one $b$ that $f$ pairs with $a$. A function of two arguments is a function on a product.

(set-theory-def-binary-operation)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-binary operation in zfc
```
:::
::::

A function is its set of pairs, so two functions with the same values are equal.

(set-theory-theorem-function-extensionality)=
::::{prf:theorem} Function extensionality in ZFC {topics}`Function extensionality; in ZFC`
:enumerated: false

For all functions $f$ and $g$ on a set $A$: if $f(a) = g(a)$ for every $a \in A$, then $f = g$ ({term}`function <Function in ZFC>`, {term}`equality <Equality in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $p \in f$. Then $p = (a, b)$ for some $a \in A$ and some $b$, and $b = f(a)$ by the definition of the value. So $b = g(a)$, and $(a, g(a)) \in g$, so $p \in g$, rewriting with [Ordered pairs](#set-theory-theorem-ordered-pairs) and the [Equality laws in ZFC](#set-theory-theorem-equality-laws). The same argument with $f$ and $g$ exchanged shows that every element of $g$ is in $f$. So $f$ and $g$ have the same elements, and $f = g$ by the definition of {term}`equality <Equality in ZFC>`.
:::
::::

This proves the item [Function extensionality](#interface-function-extensionality) of the interface. A function can also be given by two rules, one where a property holds and one where it fails.

(set-theory-lemma-functions-by-cases)=
::::{prf:lemma} Functions by cases {topics}`Function; by cases`
:enumerated: false

For every set $A$, every property $p(x)$, every function $f : \{x \in A : p(x)\} \to B$ and every function $g : \{x \in A : \lnot p(x)\} \to C$, the set $f \cup g$ is a function $A \to B \cup C$ whose value is $f(x)$ where $p(x)$ and $g(x)$ where $\lnot p(x)$ ({term}`function <Function in ZFC>`, {term}`set-builder notation <Set-builder notation in ZFC>`, {term}`union <Union of two sets in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every element of $f \cup g$ is a pair $(x, y)$ with $x \in A$ and $y \in B \cup C$, so it is in $A \times (B \cup C)$ by [Pairs lie in a power set](#set-theory-lemma-pairs-in-power-set). Let $x \in A$, and suppose $p(x)$. Then $(x, f(x)) \in f \cup g$. If $(x, y) \in f$, then $y = f(x)$. If $(x, y) \in g$, then $(x, y) = (x', y')$ for some $x'$ with $\lnot p(x')$, so $x = x'$ by [Ordered pairs](#set-theory-theorem-ordered-pairs), and $\lnot p(x)$ by the [Equality laws in ZFC](#set-theory-theorem-equality-laws), which contradicts $p(x)$. So $f(x)$ is the only $y$ with $(x, y) \in f \cup g$. The case $\lnot p(x)$ is the same with $g$, and every $x$ has $p(x)$ or $\lnot p(x)$ by [Excluded middle in ZFC](#set-theory-theorem-excluded-middle).
:::
::::

Separation also cuts out of a function's sets its range, the image of a subset, the preimage of a subset, and its restriction to a subset, and out of a union set the union of a family of sets.

(set-theory-def-range)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-range in zfc
```
:::
::::

(set-theory-def-image)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-image in zfc
```
:::
::::

(set-theory-def-preimage)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-preimage in zfc
```
:::
::::

(set-theory-def-restriction)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-restriction in zfc
```
:::
::::

(set-theory-lemma-restrictions)=
::::{prf:lemma} Restrictions {topics}`Function; restriction`
:enumerated: false

For every function $f : A \to B$ and every subset $S$ of $A$, $f|_S$ is a function $S \to B$ with $f|_S(x) = f(x)$ for every $x \in S$ ({term}`restriction <Restriction in ZFC>`, {term}`function <Function in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every element of $f|_S$ is a pair $(a, f(a))$ with $a \in S$ and $f(a) \in B$, so it is in $S \times B$ by [Pairs lie in a power set](#set-theory-lemma-pairs-in-power-set). Let $x \in S$. Then $(x, f(x)) \in f|_S$. If $(x, y) \in f|_S$, then $(x, y) \in f$, so $y = f(x)$, rewriting with [Ordered pairs](#set-theory-theorem-ordered-pairs) and the [Equality laws in ZFC](#set-theory-theorem-equality-laws). So $f(x)$ is the only $y$ with $(x, y) \in f|_S$.
:::
::::

With [Restrictions](#set-theory-lemma-restrictions), the item [Subsets are sets](#interface-subsets) holds: a subset $S$ of $A$ is a set, and $f|_S$ is a function on $S$ with the values of $f$.

A rule that gives each element of $A$ exactly one value in $B$ is a function: Separation cuts its set of pairs out of $A \times B$.

(set-theory-lemma-functions-from-rules)=
::::{prf:lemma} Functions from rules in ZFC {topics}`Function; from a rule`
:enumerated: false

For all sets $A$ and $B$ and every formula $\varphi(a, b)$: if every $a \in A$ has exactly one $b \in B$ with $\varphi(a, b)$, then the set $f := \{p \in A \times B : p = (a, b) \text{ for some } a \text{ and } b \text{ with } \varphi(a, b)\}$ is a function $f : A \to B$ with $\varphi(a, f(a))$ for every $a \in A$ ({term}`function <Function in ZFC>`, {term}`Cartesian product <Cartesian product in ZFC>`, {term}`set-builder notation <Set-builder notation in ZFC>`, {term}`unique existence <Unique existence in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every element of $f$ is in $A \times B$, so $f$ is a {term}`relation <Relation in ZFC>` from $A$ to $B$. Let $a \in A$, and let $b$ be the element of $B$ with $\varphi(a, b)$. Then $(a, b) \in A \times B$ by [Pairs lie in a power set](#set-theory-lemma-pairs-in-power-set), so $(a, b) \in f$. If $(a, b') \in f$, then $(a, b') = (a'', b'')$ for some $a''$ and $b''$ with $\varphi(a'', b'')$, so $a'' = a$ and $b'' = b'$ by [Ordered pairs](#set-theory-theorem-ordered-pairs), and $\varphi(a, b')$ by the [Equality laws in ZFC](#set-theory-theorem-equality-laws). Since $(a, b') \in A \times B$, also $b' \in B$, again by Ordered pairs, so $b' = b$, because $b$ is the only element of $B$ with $\varphi(a, b)$. So $b$ is the only element paired with $a$ in $f$: $f$ is a function on $A$, and $f(a) = b$, so $\varphi(a, f(a))$.
:::
::::

This proves the item [Functions from rules](#interface-functions-from-rules) of the interface. A function $A \to B$ is a subset of $A \times B$, so the functions from $A$ to $B$ are all elements of one power set, and Separation collects them.

(set-theory-def-function-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-function set in zfc
```
:::
::::

(set-theory-lemma-function-sets)=
::::{prf:lemma} Function sets in ZFC {topics}`Function set; in ZFC`
:enumerated: false

For all sets $A$ and $B$ and every set $f$: $f \in B^A$ if and only if $f$ is a function $A \to B$ ({term}`function set <Function set in ZFC>`, {term}`function <Function in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

If $f \in B^A$, then $f$ is a function $A \to B$ by the definition of $B^A$. Conversely, a function $f : A \to B$ is a {term}`relation <Relation in ZFC>` from $A$ to $B$, so $f \subseteq A \times B$, and $f \in \mathcal P(A \times B)$ by the definition of the {term}`power set <Power set in ZFC>`. So $f$ is an element of $\mathcal P(A \times B)$ that is a function $A \to B$, and $f \in B^A$.
:::
::::

This proves the item [Function sets](#interface-function-sets) of the interface.

(set-theory-def-indexed-union)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-indexed union in zfc
```
:::
::::

## Disjoint unions

The union $A \cup B$ merges the elements that $A$ and $B$ share. The disjoint union keeps them apart by tagging each element of $A$ with $\emptyset$ and each element of $B$ with $\{\emptyset\}$. The [ℕ](#page-set-theory-natural-numbers) page names these two sets $0$ and $1$, the first two natural numbers.

(set-theory-def-disjoint-union)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-disjoint union in zfc
```
:::
::::

The functions $\iota_1$ and $\iota_2$ exist: $\iota_1$ is the set of the $p \in A \times (A \sqcup B)$ with $p = (a, (\emptyset, a))$ for some $a \in A$, and by [Ordered pairs](#set-theory-theorem-ordered-pairs) it pairs each $a \in A$ with exactly one element of $A \sqcup B$. The same holds for $\iota_2$. Two functions on $A$ and on $B$ combine into one function on $A \sqcup B$.

(set-theory-def-copairing)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-copairing in zfc
```
:::
::::

(set-theory-theorem-disjoint-unions)=
::::{prf:theorem} Disjoint unions in ZFC {topics}`Disjoint union; in ZFC`
:enumerated: false

For all sets $A$ and $B$ ({term}`disjoint union <Disjoint union in ZFC>`, {term}`copairing <Copairing in ZFC>`, {term}`singleton <Singleton in ZFC>`):

1. $\iota_1(a) = \iota_1(a')$ implies $a = a'$ for all $a, a' \in A$, and $\iota_2(b) = \iota_2(b')$ implies $b = b'$ for all $b, b' \in B$;
2. $\iota_1(a) \neq \iota_2(b)$ for all $a \in A$ and $b \in B$;
3. every element of $A \sqcup B$ is $\iota_1(a)$ for some $a \in A$ or $\iota_2(b)$ for some $b \in B$;
4. for all functions $f : A \to C$ and $g : B \to C$, $[f, g]$ is a function $A \sqcup B \to C$ with $[f, g](\iota_1(a)) = f(a)$ for every $a \in A$ and $[f, g](\iota_2(b)) = g(b)$ for every $b \in B$;
5. $\{\emptyset\}$ has exactly one element.

:::{prf:proof}
:enumerated: false
:class: dropdown

Parts 1 to 4 rewrite with [Ordered pairs](#set-theory-theorem-ordered-pairs) and the [Equality laws in ZFC](#set-theory-theorem-equality-laws).

*Part 1.* If $(\emptyset, a) = (\emptyset, a')$, then $a = a'$ by Ordered pairs, and likewise for $(\{\emptyset\}, b) = (\{\emptyset\}, b')$.

*Part 2.* $\emptyset \neq \{\emptyset\}$, because $\emptyset \in \{\emptyset\}$ but $\emptyset \notin \emptyset$. So $(\emptyset, a) \neq (\{\emptyset\}, b)$, by Ordered pairs.

*Part 3.* An element of $(\{\emptyset\} \times A) \cup (\{\{\emptyset\}\} \times B)$ is in $\{\emptyset\} \times A$ or in $\{\{\emptyset\}\} \times B$. In the first case it is $(t, a)$ with $t \in \{\emptyset\}$ and $a \in A$, so $t = \emptyset$ and it is $\iota_1(a)$. The second case is the same with $\{\emptyset\}$, $\iota_2$ and $B$.

*Part 4.* By part 3, every $x \in A \sqcup B$ is $\iota_1(a)$ or $\iota_2(b)$. If $x$ is $\iota_1(a)$, then by parts 1 and 2 the only pair in $[f, g]$ whose first entry is $x$ is $(x, f(a))$: a pair $(\iota_1(a'), f(a'))$ with $\iota_1(a') = \iota_1(a)$ has $a' = a$, and no pair $(\iota_2(b), g(b))$ has $\iota_2(b) = \iota_1(a)$. So exactly one value belongs to $x$, and it is $f(a)$. The case $\iota_2(b)$ is the same with $g$.

*Part 5.* For every $x$, $x \in \{\emptyset\}$ if and only if $x = \emptyset$, by the definitions of the {term}`singleton <Singleton in ZFC>` and the {term}`pair set <Pair set in ZFC>`. So $\emptyset$ is an element of $\{\emptyset\}$ that every element of $\{\emptyset\}$ equals.
:::
::::

Parts 1 to 4 prove the item [Disjoint unions](#interface-disjoint-unions) of the interface, and part 5 proves the item [A one-element set](#interface-one-element-set), with the one-element set $\{\emptyset\}$.

## Equivalence classes and quotients

A quotient merges the elements that an equivalence relation relates, by replacing each element with the set of the elements related to it.

(set-theory-def-equivalence-relation)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-equivalence relation in zfc
```
:::
::::

(set-theory-def-equivalence-class)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-equivalence class in zfc
```
:::
::::

(set-theory-def-quotient)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-quotient in zfc
```
:::
::::

(set-theory-lemma-equivalence-classes)=
::::{prf:lemma} Equivalence classes {topics}`Equivalence class in ZFC; laws`
:enumerated: false

For an equivalence relation $\sim$ on a set $A$ and all $a, b \in A$: $[a] = [b]$ if and only if $a \sim b$ ({term}`equivalence class <Equivalence class in ZFC>`, {term}`equivalence relation <Equivalence relation in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

If $[a] = [b]$: since $a \sim a$ by reflexivity, $a \in [a]$, so $a \in [b]$ by the [Equality laws in ZFC](#set-theory-theorem-equality-laws), which says $a \sim b$. Conversely, if $a \sim b$, then for every $x \in A$, $x \sim a$ implies $x \sim b$ by transitivity, and $x \sim b$ implies $x \sim a$, since $b \sim a$ by symmetry. So $[a]$ and $[b]$ have the same elements, and $[a] = [b]$ by the definition of {term}`equality <Equality in ZFC>`.
:::
::::

An operation on $A$ that doesn't distinguish related elements passes to the quotient. The integers and the rational numbers get their operations this way.

(set-theory-lemma-well-defined-operations)=
::::{prf:lemma} Well-defined operations {topics}`Quotient in ZFC; operations on it`
:enumerated: false

Let $\sim$ be an equivalence relation on a set $A$ ({term}`quotient <Quotient in ZFC>`, {term}`binary operation <Binary operation in ZFC>`, {term}`function <Function in ZFC>`, {term}`relation <Relation in ZFC>`).

1. For every binary operation $\ast$ on $A$ such that $a \sim a'$ and $b \sim b'$ imply $a \ast b \sim a' \ast b'$, exactly one binary operation $\bar\ast$ on $A/{\sim}$ has $[a] \mathbin{\bar\ast} [b] = [a \ast b]$ for all $a, b \in A$.
2. For every function $h : A \to A$ such that $a \sim a'$ implies $h(a) \sim h(a')$, exactly one function $\bar h : A/{\sim} \to A/{\sim}$ has $\bar h([a]) = [h(a)]$ for every $a \in A$.
3. For every relation $R$ on $A$ such that $a \sim a'$ and $b \sim b'$ imply $a\,R\,b \leftrightarrow a'\,R\,b'$, exactly one relation $\bar R$ on $A/{\sim}$ has $[a]\,\bar R\,[b] \leftrightarrow a\,R\,b$ for all $a, b \in A$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* Let $\bar\ast$ be the set of the pairs $((c, d), e) \in (A/{\sim} \times A/{\sim}) \times A/{\sim}$ such that $e = [a \ast b]$ for some $a \in c$ and $b \in d$. Every $c \in A/{\sim}$ is $[a]$ for some $a$, and $a \in [a]$, so each $(c, d)$ has at least one such $e$. If $a, a' \in c$ and $b, b' \in d$, then $a \sim a'$ and $b \sim b'$, because $c = [a_0]$ for some $a_0$ and both are related to $a_0$. So $a \ast b \sim a' \ast b'$ by the hypothesis, and $[a \ast b] = [a' \ast b']$ by [Equivalence classes](#set-theory-lemma-equivalence-classes). So each $(c, d)$ has exactly one $e$, and $\bar\ast$ is a binary operation with $[a] \mathbin{\bar\ast} [b] = [a \ast b]$. Another operation with this property has the same value at every $([a], [b])$, so it has the same pairs and equals $\bar\ast$, rewriting with the [Equality laws in ZFC](#set-theory-theorem-equality-laws).

*Parts 2 and 3* are the same argument: $\bar h$ is the set of the pairs $(c, e)$ with $e = [h(a)]$ for some $a \in c$, and $\bar R$ is the set of the pairs $(c, d)$ with $a\,R\,b$ for some $a \in c$ and $b \in d$, which by the hypothesis is the same as $a\,R\,b$ for all $a \in c$ and $b \in d$.
:::
::::

(set-theory-theorem-quotients)=
::::{prf:theorem} Quotients in ZFC {topics}`Quotient in ZFC; functions on it`
:enumerated: false

Let $\sim$ be an equivalence relation on a set $A$ ({term}`quotient <Quotient in ZFC>`, {term}`equivalence class <Equivalence class in ZFC>`, {term}`function <Function in ZFC>`):

1. every element of $A/{\sim}$ is $[a]$ for some $a \in A$;
2. $[a] = [b]$ if and only if $a \sim b$;
3. for every function $f : A \to B$ such that $a \sim b$ implies $f(a) = f(b)$, some function $\bar f : A/{\sim} \to B$ has $\bar f([a]) = f(a)$ for every $a \in A$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Part 1 is the definition of $A/{\sim}$, and part 2 is [Equivalence classes](#set-theory-lemma-equivalence-classes). For part 3, let $\bar f$ be the set of the pairs $(c, y) \in A/{\sim} \times B$ such that $y = f(a)$ for some $a \in c$. Each $c$ is some $[a]$ and contains $a$, so it has at least one such $y$. If $a, a' \in c$, then $c = [a_0]$ for some $a_0$, and $a \sim a_0$ and $a' \sim a_0$, so $a \sim a'$ by symmetry and transitivity. So $f(a) = f(a')$. So each $c$ has exactly one $y$, which makes $\bar f$ a function, and $\bar f([a]) = f(a)$, rewriting with [Ordered pairs](#set-theory-theorem-ordered-pairs) and the [Equality laws in ZFC](#set-theory-theorem-equality-laws).
:::
::::

The [integers](#page-set-theory-integers) and the [rational numbers](#page-set-theory-rational-numbers) are quotients of this kind. No item of the interface is about quotients: they are how this foundation builds its numbers, below the interface.

## Choice

The last axiom of this page is the only one that asserts a set that no formula describes: a function that picks an element from each set of a family.

(set-theory-axiom-choice)=
:::{prf:axiom} Choice {topics}`Axiom of choice; in ZFC`
:enumerated: false

For every {term}`function <Function in ZFC>` $A$ on a set $I$ with $A(i) \neq \emptyset$ for every $i \in I$, some function $c$ on $I$ has $c(i) \in A(i)$ for every $i \in I$ ({term}`empty set <Empty set in ZFC>`).
:::

The Axiom of Choice is often stated for a set $F$ of nonempty sets: some function on $F$ picks an element of each. That form is the one above for the function on $F$ whose value at each $x \in F$ is $x$. Conversely, the form above follows from that form applied to the range of $A$: if $d$ picks an element $d(y)$ of each $y$ in the range, then $c(i) := d(A(i))$ picks an element of each $A(i)$. The interface item [Countable choice](#interface-countable-choice) is this axiom for the function $n \mapsto A_n$ on $\mathbb N$: some function $c$ on $\mathbb N$ has $c(n) \in A_n$ for every $n$, and $c$ is a function from $\mathbb N$ to $X$ because each $A_n$ is a subset of $X$. No other page of this section uses the axiom: the real numbers below are built without it.
