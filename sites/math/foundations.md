---
title: Foundations
subtitle: The definitions and facts that every later chapter rests on
label: page-foundations
# subject: Foundations of mathematics
description: "The interface of the math book: its primitive notions, set and function, its characterizations of the natural and real numbers and of constructions on sets, and the facts about logic, sets, functions, numbers and finite sums that every later chapter assumes. Set theory and type theory each prove all of these facts, so the later chapters read the same over either foundation."
---

Every chapter after this part rests on the definitions and facts on this page, the *interface*, and on nothing else. Below the interface are two foundations, two ways of building mathematics from nothing, and each one proves every item of the interface. [Set theory](#page-set-theory) builds it from the axioms of ZFC. [Type theory](#page-type-theory) builds it from the kernel of the Lean proof assistant and the definitions of its library, Mathlib. You can take the interface on trust and skip both foundations, or read either one to see how the numbers, sets and sums of the later chapters are built from the ground up.

```mermaid
flowchart TB
  K[Kalman filter] --> P[Probabilities] & LA[Linear algebra]
  P --> M[Measure and integration] & LA
  M --> LA & C[Real analysis]
  LA --> C
  K & P & M & LA & C --> I([The interface])
  I -.-> ST[Set theory] & TT[Type theory]
```

The two foundations build the same objects in different ways. In set theory the natural number $2$ is the set $\{\emptyset, \{\emptyset\}\}$, and in type theory it is `succ (succ zero)`, an element of an inductive type. A theorem about matrices never needs to know which, because its proof uses only facts that hold in both foundations, and the interface lists those facts. Seen from a later chapter, each item of the interface is an assumption: the chapter's dependency diagram ends at the interface's nodes, as it would at axioms. Seen from a foundation, each item is a theorem: the foundation's diagram has the interface's nodes at the top, each pointing to what proves it. So the interface is a cut through the dependency graph of the whole book. Above the cut, the graph is the same whichever foundation is below it.

The interface characterizes each object by what can be done with it, not by how it is built. It does not say what the natural numbers are made of. It says that they start at $0$, that each has a successor, and that a function on them can be defined by recursion, and both foundations' natural numbers do all of that. A {term}`disjoint union` is anything with two one-to-one maps into it that cover it without overlapping, and the real numbers are any {term}`complete ordered field`. So the interface leaves out every fact that only one construction has: in set theory $1 \in 2$, and in type theory $2$ is a term `succ (succ zero)`, but the interface never says what a number is made of, so neither fact follows from it, and no later chapter can depend on it.

Two words of the interface, set and function, are primitive notions: the interface does not define them in terms of anything simpler. Their boxes below say how to read them, and the items say everything the later chapters assume about them. Each foundation gives them a meaning of its own. In set theory a function is a set of ordered pairs, and in type theory it is a primitive of the Lean kernel. The interface uses neither meaning, only the items that both prove.

An item belongs in the interface only if the foundations prove it in different ways. A fact that follows from other items in the same way over either foundation belongs above the interface, in the chapter that needs it, where it is proved once. Limits of sequences, for example, follow from [ℝ is complete](#interface-real-completeness) by the same proof in both, so they belong to the Real analysis chapter and not here.

Both foundations are classical: ZFC is a theory in classical logic, and Lean proves [excluded middle](#type-theory-theorem-excluded-middle) from its axiom of choice, [Classical.choice](#type-theory-axiom-choice). That is why the interface can include [Excluded middle](#interface-excluded-middle). Both foundations also have the axiom of choice. The later chapters need only a weak form of it, [Countable choice](#interface-countable-choice), which picks one element from each set of a sequence of nonempty sets: the [Real analysis](#page-real-analysis) chapter uses it to pick points that approach a supremum, and the [Measure and integration](#page-measure-and-integration) chapter uses it to pick covers in the construction of Lebesgue measure. So it is an item, and only foundations with countable choice prove those chapters.

The interface is written in the ordinary language of sets, functions and numbers, as the later chapters are, and each foundation proves its items as they are stated here. Set theory reads that language as it stands. Type theory reads a set as a type, and a subset of a set as one of Mathlib's sets of elements of a type, which it turns into a type of its own when a subset is used as a set ([Subsets are sets](#interface-subsets)).

## Vocabulary

These are the interface's definitions. Each foundation builds objects that fit them.

### Sets, functions and relations

(interface-def-set)=
::::{div}
% lean: Set
:::{admonition}
:class: dictionary
```{embed} #term-set
```
:::
::::

(interface-def-function)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-function
```
:::
::::

(interface-def-family)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-family
```
:::
::::

(interface-def-relation)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-relation
```
:::
::::

(interface-def-subset)=
::::{div}
% lean: Set.Subset
:::{admonition}
:class: dictionary
```{embed} #term-subset
```
:::
::::

(interface-def-one-element-set)=
::::{div}
% lean: Unique
:::{admonition}
:class: dictionary
```{embed} #term-one-element set
```
:::
::::

(interface-def-power-set)=
::::{div}
% lean: Set
:::{admonition}
:class: dictionary
```{embed} #term-power set
```
:::
::::

(interface-def-function-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-function set
```
:::
::::

(interface-def-nonempty-set)=
::::{div}
% lean: Set.Nonempty
:::{admonition}
:class: dictionary
```{embed} #term-nonempty set
```
:::
::::

(interface-def-union)=
::::{div}
% lean: Set.union
:::{admonition}
:class: dictionary
```{embed} #term-union
```
:::
::::

(interface-def-intersection)=
::::{div}
% lean: Set.inter
:::{admonition}
:class: dictionary
```{embed} #term-intersection
```
:::
::::

(interface-def-difference)=
::::{div}
% lean: Set.diff
:::{admonition}
:class: dictionary
```{embed} #term-difference
```
:::
::::

(interface-def-singleton)=
::::{div}
% lean: Set.instSingletonSet, Set.mem_singleton_iff
:::{admonition}
:class: dictionary
```{embed} #term-singleton
```
:::
::::

(interface-def-image)=
::::{div}
% lean: Set.image
:::{admonition}
:class: dictionary
```{embed} #term-image
```
:::
::::

(interface-def-preimage)=
::::{div}
% lean: Set.preimage
:::{admonition}
:class: dictionary
```{embed} #term-preimage
```
:::
::::

(interface-def-range)=
::::{div}
% lean: Set.range
:::{admonition}
:class: dictionary
```{embed} #term-range
```
:::
::::

(interface-def-indexed-union)=
::::{div}
% lean: Set.iUnion, Set.mem_iUnion
:::{admonition}
:class: dictionary
```{embed} #term-indexed union
```
:::
::::

(interface-def-disjoint-sets)=
::::{div}
% lean: Disjoint, Set.disjoint_left
:::{admonition}
:class: dictionary
```{embed} #term-disjoint sets
```
:::
::::

(interface-def-pairwise-disjoint-family)=
::::{div}
% lean: Pairwise, Disjoint, Set.disjoint_left
:::{admonition}
:class: dictionary
```{embed} #term-pairwise disjoint family
```
:::
::::

(interface-def-definition-by-cases)=
::::{div}
% lean: ite, ite_eq_left, ite_eq_right
:::{admonition}
:class: dictionary
```{embed} #term-definition by cases
```
:::
::::

(interface-def-disjoint-union)=
::::{div}
% lean: Sum, Sum.inl, Sum.inr
:::{admonition}
:class: dictionary
```{embed} #term-disjoint union
```
:::
::::

### Order

(interface-def-partial-order)=
::::{div}
% lean: PartialOrder
:::{admonition}
:class: dictionary
```{embed} #term-partial order
```
:::
::::

(interface-def-strict-order)=
::::{div}
% lean: LT.lt, lt_iff_le_and_ne
:::{admonition}
:class: dictionary
```{embed} #term-strict order
```
:::
::::

(interface-def-linear-order)=
::::{div}
% lean: LinearOrder, le_total
:::{admonition}
:class: dictionary
```{embed} #term-linear order
```
:::
::::

(interface-def-maximum)=
::::{div}
% lean: Max.max, max_def
:::{admonition}
:class: dictionary
```{embed} #term-maximum
```
:::
::::

(interface-def-minimum)=
::::{div}
% lean: Min.min, min_def
:::{admonition}
:class: dictionary
```{embed} #term-minimum
```
:::
::::

(interface-def-upper-bound)=
::::{div}
% lean: upperBounds, mem_upperBounds
:::{admonition}
:class: dictionary
```{embed} #term-upper bound
```
:::
::::

(interface-def-lower-bound)=
::::{div}
% lean: lowerBounds, mem_lowerBounds
:::{admonition}
:class: dictionary
```{embed} #term-lower bound
```
:::
::::

(interface-def-bounded-above)=
::::{div}
% lean: BddAbove, bddAbove_def
:::{admonition}
:class: dictionary
```{embed} #term-bounded above
```
:::
::::

(interface-def-bounded-below)=
::::{div}
% lean: BddBelow, bddBelow_def
:::{admonition}
:class: dictionary
```{embed} #term-bounded below
```
:::
::::

(interface-def-least-upper-bound)=
::::{div}
% lean: IsLUB, IsLeast
:::{admonition}
:class: dictionary
```{embed} #term-least upper bound
```
:::
::::

(interface-def-greatest-lower-bound)=
::::{div}
% lean: IsGLB, IsGreatest
:::{admonition}
:class: dictionary
```{embed} #term-greatest lower bound
```
:::
::::

### Algebra

(interface-def-commutative-ring)=
::::{div}
% lean: CommRing
:::{admonition}
:class: dictionary
```{embed} #term-commutative ring
```
:::
::::

(interface-def-subtraction)=
::::{div}
% lean: HSub.hSub, sub_eq_add_neg
:::{admonition}
:class: dictionary
```{embed} #term-subtraction
```
:::
::::

(interface-def-power)=
::::{div}
% lean: NPow.npow, pow_zero, pow_succ
:::{admonition}
:class: dictionary
```{embed} #term-power
```
:::
::::

(interface-def-field)=
::::{div}
% lean: Field, mul_inv_cancel₀, zero_ne_one
:::{admonition}
:class: dictionary
```{embed} #term-field
```
:::
::::

(interface-def-division)=
::::{div}
% lean: HDiv.hDiv, div_eq_mul_inv
:::{admonition}
:class: dictionary
```{embed} #term-division
```
:::
::::

(interface-def-ordered-field)=
::::{div}
% lean: IsStrictOrderedRing, add_le_add_right, mul_pos
:::{admonition}
:class: dictionary
```{embed} #term-ordered field
```
:::
::::

(interface-def-absolute-value)=
::::{div}
% lean: abs, abs_eq_max_neg
:::{admonition}
:class: dictionary
```{embed} #term-absolute value
```
:::
::::

(interface-def-complete-ordered-field)=
::::{div}
% lean: ConditionallyCompleteLinearOrder, IsStrictOrderedRing, isLUB_csSup
:::{admonition}
:class: dictionary
```{embed} #term-complete ordered field
```
:::
::::

### Natural and real numbers

(interface-def-natural-number)=
::::{div}
% lean: Nat
:::{admonition}
:class: dictionary
```{embed} #term-natural number
```
:::
::::

(interface-def-real-number)=
::::{div}
% lean: Real
:::{admonition}
:class: dictionary
```{embed} #term-real number
```
:::
::::

### Finite sets and sums

(interface-def-finite-set)=
::::{div}
% lean: Set.Finite, finite_iff_exists_equiv_fin
:::{admonition}
:class: dictionary
```{embed} #term-finite set
```
:::
::::

(interface-def-finite-sum)=
::::{div}
% lean: Finset.sum, Equiv.sum_comp, Fin.sum_univ_castSucc
:::{admonition}
:class: dictionary
```{embed} #term-finite sum
```
:::
::::

Here $e$ lists the elements of $S$ as $e(0), \ldots, e(n - 1)$, and $s_n$ adds up their values from the left. The item [Finite sums are well defined](#interface-finite-sums-well-defined) below states that $n$ and $s_n$ are the same for every such $e$, so the sum depends only on $S$ and $f$.

## The items

:::{figure}
:label: figure-interface-dependency-graph

```{anywidget} ../../static/widgets/mermaid/mermaid.mjs
:css: ../../static/widgets/mermaid/mermaid.css
{ "src": "/data/math/interface.mmd", "label": "The interface of the math book: its vocabulary of sets, functions, relations, order, algebra, numbers and finite sums, and its items about logic, sets, functions, power sets, function sets, the natural numbers, the real numbers and finite sums, which the later chapters assume and each foundation proves" }
```

The interface. The rectangles are its vocabulary, defined above, and the rounded boxes are its items, stated below. Each arrow points from a node to a {term}`definition <Intensional definition>` that its statement uses, or to an item that provides an object it uses. Neither foundation appears here: each one's diagram contains this one and adds, for every item, solid arrows to the definitions that build it and dashed arrows to the results that prove it. Drag to pan, pinch or hold Ctrl/⌘ and scroll to zoom, and press Fit to see the whole graph again.
:::

Each item below is stated once and proved twice, and each says where each foundation proves it. The later chapters link to these items, never to a foundation.

### Logic

(interface-classical-logic)=
:::{prf:assumption} Classical logic {topics}`Classical logic; in the interface`
:enumerated: false
% lean: True, False, Not, And, Or, Iff, Exists, Classical.em

Statements are built from $\lnot$, $\land$, $\lor$, $\to$, $\leftrightarrow$, $\forall$, $\exists$ and $=$, and proofs follow the rules of classical first-order logic.

*Set theory:* ZFC is a theory in [first-order logic with one relation, $\in$](#set-theory-def-formula). *Type theory:* [True](#type-theory-def-true), [False](#type-theory-def-false), [negation](#type-theory-def-negation), [conjunction](#type-theory-def-conjunction), [disjunction](#type-theory-def-disjunction), [logical equivalence](#type-theory-def-logical-equivalence) and [the existential quantifier](#type-theory-def-existential-quantifier) are inductive types, $\forall$ and $\to$ are dependent function types, and [Classical.em](#type-theory-theorem-excluded-middle) makes the logic classical.
:::

(interface-equality)=
:::{prf:assumption} Equality {topics}`Equality; in the interface`
:enumerated: false
% lean: Eq.symm, Eq.trans, congrArg, Eq.subst

For all elements $a$, $b$ and $c$ of a {term}`set <Set>` $A$: $a = a$; $a = b$ implies $b = a$; $a = b$ and $b = c$ imply $a = c$; and for every property $P$ of elements of $A$, $a = b$ and $P(a)$ imply $P(b)$.

*Set theory:* the [Equality laws in ZFC](#set-theory-theorem-equality-laws), from Extensionality. *Type theory:* the [equality laws](#type-theory-lemma-equality-laws), from the recursor of {term}`equality <Equality in Lean>`.
:::

(interface-excluded-middle)=
:::{prf:assumption} Excluded middle {topics}`Excluded middle; in the interface`
:enumerated: false
% lean: Classical.em

For every statement $p$, $p \lor \lnot p$.

*Set theory:* [Excluded middle in ZFC](#set-theory-theorem-excluded-middle), a law of classical logic. *Type theory:* [Classical.em](#type-theory-theorem-excluded-middle), from the axiom of choice.
:::

(interface-definition-by-cases)=
:::{prf:assumption} Definition by cases {topics}`Definition by cases; in the interface`
:enumerated: false
% lean: ite, Classical.propDecidable, dite_eq_left, dite_eq_right, ite_eq_left, ite_eq_right

For every statement $p$ and all elements $a$ and $b$ of a {term}`set <Set>` $A$, some element of $A$ equals $a$ if $p$ holds and $b$ if $p$ does not hold. It is written $\begin{cases} a & \text{if } p, \\ b & \text{otherwise} \end{cases}$ ({term}`definition by cases`).

*Set theory:* [Definition by cases in ZFC](#set-theory-theorem-definition-by-cases), from Separation, Pairing and Union. *Type theory:* [if-then-else](#type-theory-def-if-then-else), `if p then a else b`, with [classical decidability](#type-theory-def-classical-decidability), and [dite_eq_left, dite_eq_right, ite_eq_left, ite_eq_right](#type-theory-lemma-if-then-else).
:::

### Sets and functions

(interface-sets)=
:::{prf:assumption} Sets {topics}`Set; in the interface, Subset; given by a property`
:enumerated: false
% lean: Set.ext, Set.mem_ofPred

For every {term}`set <Set>` $A$ and every property $p$ of elements of $A$, there is a {term}`subset` $\{x \in A : p(x)\}$ of $A$ whose elements are the $x \in A$ with $p(x)$: for every $a \in A$, $a \in \{x \in A : p(x)\}$ exactly when $p(a)$. Two subsets of $A$ with the same elements are equal.

*Set theory:* [Separation](#set-theory-axiom-separation) and the [definition of equality](#set-theory-def-equality). *Type theory:* [Set.ext and Set.mem_ofPred](#type-theory-lemma-set-extensionality), for Mathlib's [sets](#type-theory-def-set) `{x | p x}`.
:::

(interface-functions-from-rules)=
:::{prf:assumption} Functions from rules {topics}`Function; from a rule`
:enumerated: false
% lean: Classical.choose, Classical.choose_spec

For all {term}`sets <Set>` $A$ and $B$ and every property $R$ of an element of $A$ and an element of $B$: if every $a \in A$ has exactly one $b \in B$ with $R(a, b)$, then some {term}`function` $f : A \to B$ has $R(a, f(a))$ for every $a \in A$.

*Set theory:* [Functions from rules in ZFC](#set-theory-lemma-functions-from-rules), with $f$ the set of the pairs $(a, b) \in A \times B$ with $R(a, b)$, cut out by Separation. *Type theory:* $f := a \mapsto$ `Classical.choose` $h_a$, where $h_a$ is the proof that some $b$ has $R(a, b)$, with [Classical.choose](#type-theory-def-classical-choose) and [Classical.choose_spec](#type-theory-lemma-choose-specification).
:::

(interface-function-extensionality)=
:::{prf:assumption} Function extensionality {topics}`Function extensionality; in the interface`
:enumerated: false
% lean: funext

For all functions $f$ and $g$ from a {term}`set <Set>` $A$ to a set $B$: if $f(x) = g(x)$ for every $x \in A$, then $f = g$.

*Set theory:* [Function extensionality in ZFC](#set-theory-theorem-function-extensionality), since a function is the set of its pairs. *Type theory:* [funext](#type-theory-theorem-function-extensionality), from the quotient axiom.
:::

(interface-subsets)=
:::{prf:assumption} Subsets are sets {topics}`Subset; as a set, Function; restriction`
:enumerated: false
% lean: Set.Elem, Subtype, Set.restrict

Every {term}`subset` $S$ of a {term}`set <Set>` $A$ is itself a set, whose elements are the elements of $A$ that are in $S$. Every function $f : A \to B$ restricts to $S$: some function $f|_S : S \to B$ has $f|_S(x) = f(x)$ for every $x \in S$.

*Set theory:* $S$ is already a set ([Separation](#set-theory-axiom-separation)), and $f|_S$ is the [restriction](#set-theory-def-restriction) $\{p \in f : p = (a, f(a)) \text{ for some } a \in S\}$, a function by [Restrictions](#set-theory-lemma-restrictions). *Type theory:* the [subtype](#type-theory-def-subtype) `{x // x ∈ S}`, whose elements pair an $x$ with a proof of $x \in S$, and $f|_S$ applies $f$ to the first component.
:::

(interface-power-sets)=
:::{prf:assumption} Power sets {topics}`Power set; in the interface`
:enumerated: false
% lean: Set

For every {term}`set <Set>` $A$, there is a {term}`power set` $\mathcal P(A)$ of $A$: a set whose elements are exactly the {term}`subsets <Subset>` of $A$.

*Set theory:* the [power set](#set-theory-def-power-set), by the [Power Set](#set-theory-axiom-power-set) axiom. *Type theory:* the type of Mathlib's [sets](#type-theory-def-set) of elements of $A$, whose elements are exactly the subsets of $A$.
:::

(interface-function-sets)=
:::{prf:assumption} Function sets {topics}`Function set; in the interface`
:enumerated: false

For all {term}`sets <Set>` $A$ and $B$, there is a {term}`function set` $B^A$: a set whose elements are exactly the {term}`functions <Function>` $A \to B$.

*Set theory:* the [function set](#set-theory-def-function-set), cut out of $\mathcal P(A \times B)$ by Separation, with [Function sets in ZFC](#set-theory-lemma-function-sets). *Type theory:* the function type $A \to B$, a primitive of the [Lean kernel](#page-type-theory-kernel).
:::

(interface-one-element-set)=
:::{prf:assumption} A one-element set {topics}`One-element set; in the interface`
:enumerated: false
% lean: Unit, PUnit.unit

Some {term}`set <Set>` has {term}`exactly one element <One-element set>`.

*Set theory:* the set $1 = \{\emptyset\}$, by part 5 of [Disjoint unions in ZFC](#set-theory-theorem-disjoint-unions). *Type theory:* the type [Unit](#type-theory-def-unit-type).
:::

(interface-disjoint-unions)=
:::{prf:assumption} Disjoint unions {topics}`Disjoint union; in the interface`
:enumerated: false
% lean: Sum, Sum.elim, Sum.inl.inj, Sum.inr.inj, Sum.inl_ne_inr

For all {term}`sets <Set>` $A$ and $B$, there is a {term}`disjoint union` $A \sqcup B$ of $A$ and $B$, with functions $\iota_1 : A \to A \sqcup B$ and $\iota_2 : B \to A \sqcup B$. For all functions $f : A \to C$ and $g : B \to C$, some function $[f, g] : A \sqcup B \to C$ has $[f, g](\iota_1(a)) = f(a)$ for every $a \in A$ and $[f, g](\iota_2(b)) = g(b)$ for every $b \in B$.

*Set theory:* [Disjoint unions in ZFC](#set-theory-theorem-disjoint-unions), with $A \sqcup B := (\{0\} \times A) \cup (\{1\} \times B)$, $\iota_1(a) := (0, a)$ and $\iota_2(b) := (1, b)$, and the [copairing](#set-theory-def-copairing) $[f, g]$. *Type theory:* the [sum type](#type-theory-def-sum-type) `A ⊕ B`, with `inl` and `inr` for $\iota_1$ and $\iota_2$ and [Sum.elim](#type-theory-def-sum-elimination) `f g` for $[f, g]$, and [Sum.inl.inj, Sum.inr.inj, Sum.inl_ne_inr](#type-theory-lemma-sum-type-injections).
:::

(interface-countable-choice)=
:::{prf:assumption} Countable choice {topics}`Countable choice; in the interface, Axiom of choice; countable choice`
:enumerated: false
% lean: Classical.choice, Classical.choose, Classical.choose_spec

For every {term}`set <Set>` $X$ and every {term}`family` $(A_n)_{n \in \mathbb N}$ of {term}`nonempty <Nonempty set>` {term}`subsets <Subset>` of $X$, some {term}`function` $f : \mathbb N \to X$ has $f(n) \in A_n$ for every $n \in \mathbb N$ ({term}`natural number`).

*Set theory:* the Axiom of [Choice](#set-theory-axiom-choice), applied to the function $n \mapsto A_n$ on $\mathbb N$. *Type theory:* [Classical.choice](#type-theory-axiom-choice), through [Classical.choose](#type-theory-def-classical-choose): $f(n)$ is `Classical.choose` applied to a proof that $A_n$ has an element.
:::

### Numbers

(interface-natural-numbers)=
:::{prf:assumption} The natural numbers {topics}`Natural number; in the interface, Recursion; in the interface, Mathematical induction; in the interface`
:enumerated: false
% lean: Nat, Nat.rec, Nat.add_succ, Nat.mul_succ, Nat.add_assoc, Nat.add_comm, Nat.mul_assoc, Nat.mul_comm, Nat.left_distrib, Nat.le_total, Nat.zero_le, Nat.add_le_add_right, Nat.mul_le_mul_right

There is a {term}`set <Set>` $\mathbb N$ of {term}`natural numbers <Natural number>`, with its element $0$ and the successor $n + 1$ of each $n \in \mathbb N$. A function on $\mathbb N$ can be defined by recursion: for every set $A$, every $a \in A$ and every family $(h_n)_{n \in \mathbb N}$ of functions $h_n : A \to A$, exactly one function $f : \mathbb N \to A$ has $f(0) = a$ and $f(n + 1) = h_n(f(n))$ for every $n \in \mathbb N$. Addition and multiplication on $\mathbb N$ satisfy $m + 0 = m$, $m + (n + 1) = (m + n) + 1$, $m \cdot 0 = 0$ and $m \cdot (n + 1) = m \cdot n + m$ for all $m, n \in \mathbb N$; both are associative and commutative, and multiplication distributes over addition. The order $\le$ on $\mathbb N$ is a {term}`linear order` with $0 \le n$, in which $m \le n$ implies $m + k \le n + k$ and $m \cdot k \le n \cdot k$, for all $k, m, n \in \mathbb N$.

*Set theory:* the [natural numbers in ZFC](#set-theory-def-natural-number), with [Induction](#set-theory-theorem-induction), [Successors](#set-theory-lemma-successors), the [Recursion Theorem](#set-theory-theorem-recursion), [Arithmetic on ℕ in ZFC](#set-theory-theorem-natural-number-arithmetic), [Order on ℕ in ZFC](#set-theory-theorem-natural-number-order) and [linear orders](#set-theory-lemma-linear-orders). *Type theory:* the inductive type [Nat](#type-theory-def-natural-number) and its recursor, with [Induction](#type-theory-theorem-induction), [succ is injective](#type-theory-lemma-successor-injective), [Recursion](#type-theory-theorem-recursion), [the recursion equations](#type-theory-lemma-recursion-equations), [Arithmetic on ℕ](#type-theory-theorem-natural-number-arithmetic), [Order on ℕ](#type-theory-theorem-natural-number-order) and [monotonicity](#type-theory-lemma-natural-number-monotonicity).
:::

(interface-real-ordered-field)=
:::{prf:assumption} ℝ is an ordered field {topics}`Real number; ordered field, Ordered field; the real numbers`
:enumerated: false
% lean: Real.commRing, Real.partialOrder, Real.linearOrder, Real.instField, Real.instIsStrictOrderedRing

There is an {term}`ordered field` $\mathbb R$.

*Set theory:* [ℝ is an ordered field](#set-theory-theorem-reals-ordered-field), for the Dedekind cuts, with [ordered fields](#set-theory-lemma-ordered-fields). *Type theory:* [the laws in Real.commRing](#type-theory-theorem-real-commutative-ring), [the order](#type-theory-theorem-real-order), [Real.zero_lt_one, Real.instIsOrderedAddMonoid, Real.mk_pos](#type-theory-theorem-real-order-and-arithmetic), [the laws in Real.instField](#type-theory-theorem-real-field) and [Real.instIsStrictOrderedRing](#type-theory-theorem-real-strict-ordered-ring), for the Cauchy completion of $\mathbb Q$.
:::

(interface-real-completeness)=
:::{prf:assumption} ℝ is complete {topics}`Real number; completeness, Complete ordered field; the real numbers, Least upper bound; existence`
:enumerated: false
% lean: Real.exists_isLUB

Every {term}`nonempty <Nonempty set>` {term}`subset` of $\mathbb R$ that is {term}`bounded above` has a {term}`least upper bound`. So $\mathbb R$ is a {term}`complete ordered field`.

*Set theory:* [Least upper bounds in ZFC](#set-theory-theorem-least-upper-bounds): the least upper bound of a set of cuts is their union. *Type theory:* [Real.exists_isLUB](#type-theory-theorem-real-least-upper-bound).
:::

### Finite sums

(interface-finite-sums-well-defined)=
:::{prf:assumption} Finite sums are well defined {topics}`Finite sum; is well defined`
:enumerated: false
% lean: Finset.sum, Multiset.sum, List.Perm.foldr_eq, Equiv.sum_comp, Fintype.card_congr, Fintype.card_fin

Let $S$ be a {term}`finite set`, and let $e$ from $\{k \in \mathbb N : k < n\}$ to $S$ and $e'$ from $\{k \in \mathbb N : k < n'\}$ to $S$ be functions that each take every element of $S$ as their value at exactly one $k$. Then $n = n'$, and for every function $f$ from $S$ to a {term}`commutative ring`, $e$ and $e'$ give the same {term}`finite sum` $\sum_{i \in S} f(i)$.

*Set theory:* [Finite sums are well defined in ZFC](#set-theory-theorem-finite-sums-well-defined), from the [pigeonhole lemma](#set-theory-lemma-pigeonhole) and [generalized commutativity](#set-theory-lemma-generalized-commutativity), for the [finite sum in ZFC](#set-theory-def-finite-sum). *Type theory:* the [sum over a finite set](#type-theory-def-sum-over-finite-set) is a [multiset sum](#type-theory-def-multiset-sum), the same for every order of the list of elements by [List.Perm.foldr_eq](#type-theory-lemma-permutation-fold), and [the sum along every listing](#type-theory-theorem-sums-along-listings) is that sum.
:::

(interface-finite-disjoint-unions)=
:::{prf:assumption} Finite disjoint unions {topics}`Finite set; disjoint union`
:enumerated: false
% lean: instFintypeSum

For all {term}`finite sets <Finite set>` $A$ and $B$, the {term}`disjoint union` $A \sqcup B$ is finite.

*Set theory:* [Finite disjoint unions in ZFC](#set-theory-theorem-finite-disjoint-unions). *Type theory:* the [sum of finite types](#type-theory-def-sum-of-finite-types).
:::

(interface-finite-sum-laws)=
:::{prf:assumption} Laws of finite sums {topics}`Finite sum; laws`
:enumerated: false
% lean: Finset.sum_add_distrib, Finset.sum_neg_distrib, Finset.sum_sub_distrib, Finset.mul_sum, Finset.sum_mul, Finset.sum_const_zero, Finset.sum_comm, Finset.sum_congr

For a {term}`commutative ring` $R$, all {term}`finite sets <Finite set>` $S$ and $T$, all functions $f, g : S \to R$, every family $(h_i)_{i \in S}$ of functions $h_i : T \to R$ and every $a \in R$ ({term}`finite sum`, {term}`subtraction`):

1. $\sum_{i \in S} (f(i) + g(i)) = \sum_{i \in S} f(i) + \sum_{i \in S} g(i)$, $\sum_{i \in S} (-f(i)) = -\sum_{i \in S} f(i)$ and $\sum_{i \in S} (f(i) - g(i)) = \sum_{i \in S} f(i) - \sum_{i \in S} g(i)$;
2. $a \cdot \sum_{i \in S} f(i) = \sum_{i \in S} a \cdot f(i)$ and $\left(\sum_{i \in S} f(i)\right) \cdot a = \sum_{i \in S} f(i) \cdot a$;
3. $\sum_{i \in S} 0 = 0$;
4. $\sum_{i \in S} \sum_{j \in T} h_i(j) = \sum_{j \in T} \sum_{i \in S} h_i(j)$;
5. if $f(i) = g(i)$ for every $i \in S$, then $\sum_{i \in S} f(i) = \sum_{i \in S} g(i)$.

*Set theory:* [Laws of finite sums in ZFC](#set-theory-theorem-finite-sum-laws). *Type theory:* [Finset.sum_add_distrib, …, Finset.sum_congr](#type-theory-theorem-finite-sum-laws).
:::

(interface-sums-over-disjoint-unions)=
:::{prf:assumption} Sums over a disjoint union {topics}`Finite sum; over a disjoint union`
:enumerated: false
% lean: Fintype.sum_sum_type

For {term}`finite sets <Finite set>` $A$ and $B$, a {term}`commutative ring` $R$ and every function $f : A \sqcup B \to R$, $\sum_{x \in A \sqcup B} f(x) = \sum_{a \in A} f(\iota_1(a)) + \sum_{b \in B} f(\iota_2(b))$ ({term}`disjoint union`, {term}`finite sum`).

*Set theory:* [Sums over a disjoint union in ZFC](#set-theory-theorem-sums-over-disjoint-unions). *Type theory:* [Fintype.sum_sum_type](#type-theory-lemma-sums-over-sum-type).
:::

(interface-picking-one-term)=
:::{prf:assumption} Picking one term {topics}`Finite sum; picking one term`
:enumerated: false
% lean: Fintype.sum_ite_eq, Fintype.sum_ite_eq'

For a {term}`finite set` $I$, a {term}`commutative ring` $R$, every $i \in I$ and every function $f : I \to R$: $\sum_{j \in I} \begin{cases} f(j) & \text{if } j = i, \\ 0 & \text{otherwise} \end{cases} = f(i)$ ({term}`definition by cases`, {term}`finite sum`).

*Set theory:* [Picking one term in ZFC](#set-theory-theorem-picking-one-term). *Type theory:* [Fintype.sum_ite_eq, Fintype.sum_ite_eq'](#type-theory-lemma-picking-one-term).
:::

A later chapter adds an item only when it needs a fact that the foundations prove in different ways. Both foundations prove that every equivalence relation has a quotient, but no chapter uses quotients yet. They would become an item as soon as a chapter did, as countable choice did when the Real analysis chapter needed it.
