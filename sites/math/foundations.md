---
title: Foundations
---

Every chapter after this part rests on the definitions and facts on this page, the *interface*, and on nothing else. Below the interface are two foundations, two ways of building mathematics from nothing, and each one proves every item of the interface. [Set theory](foundations/set-theory.md) builds it from the axioms of ZFC. [Type theory](foundations/type-theory.md) builds it from the kernel of the Lean proof assistant and the definitions of its library, Mathlib. You can take the interface on trust and skip both foundations, or read either one to see how the numbers, sets and sums of the later chapters are built from the ground up.

```mermaid
flowchart TB
  K[Kalman filter] --> LA[Linear algebra] & P[Probability]
  P --> C[Calculus]
  LA & C & P --> I([The interface])
  I -.-> ST[Set theory] & TT[Type theory]
```

The two foundations build the same objects in different ways. In set theory the natural number $2$ is the set $\{\emptyset, \{\emptyset\}\}$, and in type theory it is `succ (succ zero)`, an element of an inductive type. A theorem about matrices never needs to know which, because its proof uses only facts that hold in both foundations, and the interface lists those facts. Seen from a later chapter, each item of the interface is an assumption: the chapter's dependency diagram ends at the interface's nodes, as it would at axioms. Seen from a foundation, each item is a theorem: the foundation's diagram has the interface's nodes at the top, each pointing to what proves it. So the interface is a cut through the dependency graph of the whole book. Above the cut, the graph is the same whichever foundation is below it.

Both foundations are classical, and both have the axiom of choice: ZFC has the [Axiom of Choice](#st-ax-choice), and Lean has [Classical.choice](#ax-choice), from which it proves [excluded middle](#thm-em). That is why the interface can include [Excluded middle](#if-em) and [Choice](#if-choice). Over a foundation without the axiom of choice, such as ZF, the item Choice would have no proof, and neither would the results of the later chapters that use it.

The later chapters follow Mathlib's names and notation, so that each page can be compared with the Lean proofs on this site. A *type*, in those chapters, is a collection of elements: a set in set theory, and a type in type theory. The interface says what can be done with types and their elements, in terms that fit both.

## Vocabulary

These are the interface's definitions. Each foundation builds objects that fit them.

(if-def-set)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-set)
:::
::::

(if-def-setops)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-set operations
```
:::
::::

(if-def-cases)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-definition by cases
```
:::
::::

(if-def-disj)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-disjoint union
```
:::
::::

(if-def-quot)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-quotient)
:::
::::

(if-def-nat)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number
```
:::
::::

(if-def-cring)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-commutative ring
```
:::
::::

(if-def-field)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-field)
:::
::::

(if-def-pord)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-partial order
```
:::
::::

(if-def-linord)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-linear order
```
:::
::::

(if-def-lattice)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-lattice)
:::
::::

(if-def-bounds)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-upper and lower bounds
```
:::
::::

(if-def-ofield)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-ordered field
```
:::
::::

(if-def-real)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real number
```
:::
::::

(if-def-finite)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-finite set
```
:::
::::

(if-def-fsum)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-finite sum
```
:::
::::

## The items

:::{figure}
:label: fig-interface
:class: col-page-right

```{anywidget} ../../static/widgets/mermaid/mermaid.mjs
:css: ../../static/widgets/mermaid/mermaid.css
{ "src": "/data/math/interface.mmd", "label": "The interface of the math book: its vocabulary of algebra and order, finite sets and finite sums, and its items about logic, sets, functions, quotients, the natural numbers, the real numbers and finite sums, which the later chapters assume and each foundation proves" }
```

The interface. The rectangles are its vocabulary, defined above, and the rounded boxes are its items, stated below. Each arrow points from a node to a {term}`definition` its statement uses. Neither foundation appears here: each one's diagram contains this one and adds, for every item, dashed arrows to what proves it. Drag to pan, pinch or hold Ctrl/⌘ and scroll to zoom, and press Fit to see the whole graph again.
:::

Each item below is stated once and proved twice, and each says where each foundation proves it. The later chapters link to these items, never to a foundation.

### Logic

(if-logic)=
:::{prf:assumption} Classical logic
:enumerated: false

Statements are built from $\lnot$, $\land$, $\lor$, $\to$, $\leftrightarrow$, $\forall$, $\exists$ and $=$, and proofs follow the rules of classical first-order logic.

*Set theory:* ZFC is a theory in [first-order logic with one relation, $\in$](#st-def-logic). *Type theory:* [True](#def-true), [False](#def-false), [negation](#def-not), [conjunction](#def-and), [disjunction](#def-or), [logical equivalence](#def-iff) and [the existential quantifier](#def-exists) are inductive types, $\forall$ and $\to$ are dependent function types, and [Classical.em](#thm-em) makes the logic classical.
:::

(if-eq)=
:::{prf:assumption} Equality
:enumerated: false

For all $a$, $b$ and $c$: $a = a$; $a = b$ implies $b = a$; $a = b$ and $b = c$ imply $a = c$; and for every property $P$, $a = b$ and $P\,a$ imply $P\,b$.

*Set theory:* the [Equality laws in ZFC](#st-thm-eq), from Extensionality. *Type theory:* the [equality laws](#lem-eq), from the recursor of {term}`equality <Equality>`.
:::

(if-em)=
:::{prf:assumption} Excluded middle
:enumerated: false

For every statement $p$, $p \lor \lnot p$.

*Set theory:* [Excluded middle in ZFC](#st-thm-em), a law of classical logic. *Type theory:* [Classical.em](#thm-em), from the axiom of choice.
:::

(if-cases)=
:::{prf:assumption} Definition by cases
:enumerated: false

For every statement $p$ and all $a$ and $b$ of the same type, there is a value `if p then a else b` that equals $a$ when $p$ holds and $b$ when $\lnot p$ holds ({term}`definition by cases`).

*Set theory:* [Definition by cases in ZFC](#st-thm-cases), from Separation, Pairing and Union. *Type theory:* [if-then-else](#def-ite) with [classical decidability](#def-propdec), and [dite_eq_left, dite_eq_right, ite_eq_left, ite_eq_right](#lem-ite).
:::

(if-choice)=
:::{prf:assumption} Choice
:enumerated: false

For every family $(A_i)_{i \in I}$ of nonempty sets, some function $c$ on $I$ has $c\,i \in A_i$ for every $i \in I$.

*Set theory:* the [Axiom of Choice](#st-ax-choice). *Type theory:* $c := i \mapsto$ `Classical.choice` $h_i$, where $h_i$ is the proof that $A_i$ is nonempty, by [Classical.choice](#ax-choice).
:::

### Sets and functions

(if-sets)=
:::{prf:assumption} Sets
:enumerated: false

For every type $\alpha$ and every property $p$ of its elements, there is a {term}`set <Set>` $\{x \mid p\,x\}$ of elements of $\alpha$ with $a \in \{x \mid p\,x\} \leftrightarrow p\,a$ for every $a$, and two sets of elements of $\alpha$ with the same elements are equal.

*Set theory:* [Separation](#st-ax-sep) and the [definition of equality](#st-def-eq). *Type theory:* [Set.ext and Set.mem_ofPred](#lem-setext), for Mathlib's [sets](#def-setdefs).
:::

(if-funext)=
:::{prf:assumption} Function extensionality
:enumerated: false

For all functions $f$ and $g$ on a type $\alpha$: if $f\,x = g\,x$ for every $x \in \alpha$, then $f = g$.

*Set theory:* [Function extensionality in ZFC](#st-thm-funext), since a function is the set of its pairs. *Type theory:* [funext](#thm-funext), from the quotient axiom.
:::

(if-subset)=
:::{prf:assumption} Subsets as types
:enumerated: false

For every {term}`set <Set>` $s$ of elements of a type $\alpha$, there is a type whose elements are the $x \in \alpha$ with $x \in s$, and functions and properties on $\alpha$ restrict to it.

*Set theory:* $s$ is already a set, whose elements are those of $\alpha$ in $s$ ([Separation](#st-ax-sep)). *Type theory:* the [subtype](#def-subtype) `{x // x ∈ s}`, whose elements pair an $x$ with a proof of $x \in s$.
:::

(if-disj)=
:::{prf:assumption} Disjoint unions
:enumerated: false

For all types $\alpha$ and $\beta$, there is a type $\alpha \oplus \beta$ with functions `inl` on $\alpha$ and `inr` on $\beta$ that are injective, with `inl a` $\ne$ `inr b` for all $a$ and $b$, and with every element equal to some `inl a` or some `inr b`. For all functions $f$ on $\alpha$ and $g$ on $\beta$ with values in one type, a function `Sum.elim f g` on $\alpha \oplus \beta$ sends `inl a` to $f\,a$ and `inr b` to $g\,b$ ({term}`disjoint union`). There is a type with exactly one element.

*Set theory:* [Disjoint unions in ZFC](#st-thm-disj), with $\alpha \oplus \beta := (\{0\} \times \alpha) \cup (\{1\} \times \beta)$ and the one-element set $1 = \{\emptyset\}$. *Type theory:* the [sum type](#def-sumtype) with [Sum.inl.inj, Sum.inr.inj, Sum.inl_ne_inr](#lem-suminj), and the type [Unit](#def-unit).
:::

(if-quot)=
:::{prf:assumption} Quotients
:enumerated: false

For every equivalence relation $\approx$ on a type $\alpha$, there is a type with an element $⟦a⟧$ for each $a \in \alpha$ such that every element is some $⟦a⟧$, and $⟦a⟧ = ⟦b⟧ \leftrightarrow a \approx b$. Every function $f$ on $\alpha$ with $f\,a = f\,b$ whenever $a \approx b$ gives a function on the quotient that sends $⟦a⟧$ to $f\,a$ ({term}`quotient`).

*Set theory:* [Quotients in ZFC](#st-thm-quot), whose elements are the equivalence classes. *Type theory:* the [quotient](#def-quotient), with [Quotient.eq](#lem-qeq) and the [quotient lifts](#def-qmap). Every element is some $⟦a⟧$ by the kernel's `Quot.ind`.
:::

### Numbers

(if-nat)=
:::{prf:assumption} The natural numbers
:enumerated: false

There is a type $\mathbb N$ of {term}`natural numbers <Natural number>`, with $0$ and a successor $n + 1$ of each $n$ such that $0$ is not a successor and different numbers have different successors. Every property that holds of $0$, and of $n + 1$ whenever it holds of $n$, holds of every natural number. A function on $\mathbb N$ can be defined by its value at $0$ and a rule for its value at $n + 1$. Addition and multiplication on $\mathbb N$ are associative and commutative, multiplication distributes over addition, and $\le$ is a {term}`linear order` with $m \le n \to m + k \le n + k$ and $m \le n \to m \cdot k \le n \cdot k$.

*Set theory:* the [natural numbers in ZFC](#st-def-nat), with [Induction](#st-thm-ind), [Successors](#st-lem-succ), the [Recursion Theorem](#st-thm-rec), [Arithmetic on ℕ in ZFC](#st-thm-narith) and [Order on ℕ in ZFC](#st-thm-nord). *Type theory:* the inductive type [Nat](#def-nat) and its recursor, with [Induction](#thm-nind), [succ is injective](#lem-natinj), [Arithmetic on ℕ](#thm-narith) and [Order on ℕ](#thm-nord).
:::

(if-rfield)=
:::{prf:assumption} ℝ is an ordered field
:enumerated: false

There is a type $\mathbb R$ of {term}`real numbers <Real number>` that is an {term}`ordered field`.

*Set theory:* [ℝ is an ordered field](#st-thm-rfield), for the Dedekind cuts. *Type theory:* [the laws in Real.commRing](#thm-rring), [the order](#thm-rord), [Real.zero_lt_one, Real.instIsOrderedAddMonoid, Real.mk_pos](#thm-rsor), [the laws in Real.instField](#thm-rfield) and [Real.instIsStrictOrderedRing](#thm-rsori), for the Cauchy completion of $\mathbb Q$.
:::

(if-rcomplete)=
:::{prf:assumption} ℝ is complete
:enumerated: false

Every nonempty set of real numbers that is bounded above has a least upper bound ({term}`upper and lower bounds`).

*Set theory:* [Least upper bounds in ZFC](#st-thm-lub): the least upper bound of a set of cuts is their union. *Type theory:* [Real.exists_isLUB](#thm-lub).
:::

### Finite sums

(if-finset)=
:::{prf:assumption} Finite disjoint unions
:enumerated: false

For all {term}`finite <Finite set>` types $\alpha$ and $\beta$, the {term}`disjoint union` $\alpha \oplus \beta$ is finite.

*Set theory:* [Finite disjoint unions in ZFC](#st-thm-finset). *Type theory:* the [sum of finite types](#def-fintypesum).
:::

(if-fsum)=
:::{prf:assumption} Laws of finite sums
:enumerated: false

For a {term}`commutative ring` $R$, all {term}`finite sets <Finite set>` $s$ and $t$, all functions $f$ and $g$ to $R$ and every $a \in R$ ({term}`finite sum`):

1. $\sum_{i \in s} (f\,i + g\,i) = \sum_{i \in s} f\,i + \sum_{i \in s} g\,i$, $\sum_{i \in s} -f\,i = -\sum_{i \in s} f\,i$ and $\sum_{i \in s} (f\,i - g\,i) = \sum_{i \in s} f\,i - \sum_{i \in s} g\,i$;
2. $a \cdot \sum_{i \in s} f\,i = \sum_{i \in s} a \cdot f\,i$ and $(\sum_{i \in s} f\,i) \cdot a = \sum_{i \in s} f\,i \cdot a$;
3. $\sum_{i \in s} 0 = 0$;
4. $\sum_{i \in s} \sum_{j \in t} f\,i\,j = \sum_{j \in t} \sum_{i \in s} f\,i\,j$;
5. if $f\,i = g\,i$ for every $i \in s$, then $\sum_{i \in s} f\,i = \sum_{i \in s} g\,i$.

*Set theory:* [Laws of finite sums in ZFC](#st-thm-fsum). *Type theory:* [Finset.sum_add_distrib, …, Finset.sum_congr](#thm-fsum).
:::

(if-sumdisj)=
:::{prf:assumption} Sums over a disjoint union
:enumerated: false

For finite types $\alpha$ and $\beta$, a commutative ring $R$ and every function $f$ from $\alpha \oplus \beta$ to $R$, $\sum_{x} f\,x = \sum_{a} f\,(\mathtt{inl}\,a) + \sum_{b} f\,(\mathtt{inr}\,b)$.

*Set theory:* [Sums over a disjoint union in ZFC](#st-thm-sumdisj). *Type theory:* [Fintype.sum_sum_type](#lem-sumsumtype).
:::

(if-sumpick)=
:::{prf:assumption} Picking one term
:enumerated: false

For a finite type $\iota$, a commutative ring $R$, every $i \in \iota$ and every function $f$ from $\iota$ to $R$: $\sum_j (\text{if } i = j \text{ then } f\,j \text{ else } 0) = f\,i$, and $\sum_j (\text{if } j = i \text{ then } f\,j \text{ else } 0) = f\,i$ ({term}`definition by cases`).

*Set theory:* [Picking one term in ZFC](#st-thm-sumpick). *Type theory:* [Fintype.sum_ite_eq, Fintype.sum_ite_eq'](#lem-sumite).
:::

Later chapters will add items as they need them: the Calculus chapter, for instance, will need limits of sequences, which follow from [ℝ is complete](#if-rcomplete) but are not stated here yet.
