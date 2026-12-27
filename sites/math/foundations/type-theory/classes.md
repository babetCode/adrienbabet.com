---
title: "Mathlib classes"
subtitle: Mathlib's algebra, order and completeness classes, its sets, and their instances on ℕ, ℤ and ℚ
label: page-type-theory-classes
# subject: Type theory
description: "Mathlib's classes of commutative rings, fields, partial, linear and lattice orders, strict ordered rings, absolute values, Archimedean and floor rings and conditionally complete linear orders, with Mathlib's sets and their bounds, and the instances that make ℕ, ℤ and ℚ members of these classes."
---

## Algebra, order and completeness classes (Mathlib)

Mathlib states "$\alpha$ is a commutative ring" or "$\alpha$ is a linear order" as a class: a structure whose fields are the operations and the proofs of their laws. In Mathlib each class is assembled from many small classes, such as `AddCommGroup` and `CommMonoid` for a ring, and the definitions below list only the fields that the assembled class ends up with. A type becomes a ring or an order by an instance of the class, and the next sections give the instances for $\mathbb N$, $\mathbb Z$ and $\mathbb Q$. The lemmas of this section hold in every type with the stated classes, and their proofs use only the laws that the classes provide.

(type-theory-def-commutative-ring)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-commutative ring in lean
```
:::
::::

(type-theory-def-nonnegative-rational)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-nonnegative rational in lean
```
:::
::::

(type-theory-def-field)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-field in lean
```
:::
::::

(type-theory-def-partial-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-partial order in lean
```

This is Mathlib's form of a [partial order](#interface-def-partial-order) of the interface, with the strict order $<$ given as a relation of its own.
:::
::::

(type-theory-def-linear-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-linear order in lean
```

Mathlib gives $\min$, $\max$ and `compare` these right sides as default values, so an instance that keeps the defaults satisfies the three laws about them by definition.
:::
::::

(type-theory-def-strict-ordered-ring)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-strict ordered ring in lean
```
:::
::::

The second law of each additive pair has a default proof from the first, by commutativity of $+$. The class has no operations of its own, so it is a proposition: it says that the ring and the order fit together. Most of the laws of a strict ordered ring follow from the ring laws and the order laws. The lemma below reduces them to four facts, which is how both $\mathbb Q$ and $\mathbb R$ are shown to be strict ordered rings.

(type-theory-lemma-strict-ordered-ring-from-positive-products)=
::::{prf:lemma} IsStrictOrderedRing.of_mul_pos {topics}`Strict ordered ring in Lean; test`
:enumerated: false

Let $\alpha$ be a {term}`commutative ring <Commutative ring in Lean>` with a {term}`partial order <Partial order in Lean>`. If $a \le b \to a + c \le b + c$, $0 \le 1$, $\exists\,a\,b, a \ne b$, and $0 < a \to 0 < b \to 0 < a \cdot b$ for all $a, b, c : \alpha$, then $\alpha$ is a {term}`strict ordered ring <Strict ordered ring in Lean>`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Three of the eight laws of a strict ordered ring are among the hypotheses. Algebra uses the laws of a commutative ring, and rewriting uses the [equality laws](#type-theory-lemma-equality-laws).

*$a \le b \to c + a \le c + b$* is Mathlib's default proof of that field: it rewrites $c + a$ and $c + b$ to $a + c$ and $b + c$ by commutativity of $+$.

*$a + b \le a + c \to b \le c$ and $b + a \le c + a \to b \le c$.* Mathlib gets these from its instance for ordered additive groups, `IsOrderedAddMonoid.toIsOrderedCancelAddMonoid`. Adding $-a$ on the left gives $-a + (a + b) \le -a + (a + c)$, and $-a + (a + b) = (-a + a) + b = 0 + b = b$, and likewise for $c$. The second is the first after commuting $+$.

*Differences* (`sub_pos`). For all $x, y$: $x \le y$ holds exactly when $0 \le y - x$, adding $-x$ in one direction and $x$ in the other, using the previous step. So $x < y$, which is $x \le y \land \lnot(y \le x)$, holds exactly when $0 \le y - x$ and $\lnot(y - x \le 0)$, that is, when $0 < y - x$.

*$0 < a \to b < c \to a \cdot b < a \cdot c$.* From $b < c$ we get $0 < c - b$ by `sub_pos`, so the last hypothesis gives $0 < a \cdot (c - b) = a \cdot c - a \cdot b$ (`mul_sub`), and so $a \cdot b < a \cdot c$ by `sub_pos`. *$0 < a \to b < c \to b \cdot a < c \cdot a$* is the same with the hypothesis applied to $c - b$ and $a$, since $(c - b) \cdot a = c \cdot a - b \cdot a$ (`sub_mul`).
:::
::::

(type-theory-def-lattice)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-lattice in lean
```

In set language, a lattice is a partial order in which every two elements have a [least upper bound](#interface-def-least-upper-bound), their join, and a [greatest lower bound](#interface-def-greatest-lower-bound), their meet.
:::
::::

(type-theory-def-distributive-lattice)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-distributive lattice in lean
```
:::
::::

A linear order is a lattice, with the maximum as join and the minimum as meet, by the lemma below.

(type-theory-lemma-max-min)=
::::{prf:lemma} le_max_left, le_max_right, max_le, max_lt, min_le_left, min_le_right, le_min, max_min_distrib_left {topics}`Maximum; laws in Lean, Minimum; laws in Lean`
:enumerated: false

In a {term}`linear order <Linear order in Lean>`, for all $a, b, c$: $a \le \max a\,b$, $b \le \max a\,b$, $a \le c \to b \le c \to \max a\,b \le c$, $a < c \to b < c \to \max a\,b < c$, $\min a\,b \le a$, $\min a\,b \le b$, $a \le b \to a \le c \to a \le \min b\,c$, and $\max a\,(\min b\,c) = \min\,(\max a\,b)\,(\max a\,c)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By the laws `max_def` and `min_def` of a linear order, $\max a\,b$ is `if a ≤ b then b else a`, and $\min a\,b$ is `if a ≤ b then a else b`. We argue by cases on whether $a \le b$, and use [evaluating if-then-else](#type-theory-lemma-if-then-else) to replace $\max$ and $\min$ by one of their arguments, rewriting with the [equality laws](#type-theory-lemma-equality-laws).

If $a \le b$, then $\max a\,b = b$ and $\min a\,b = a$. So $a \le \max a\,b$ is $a \le b$, $b \le \max a\,b$ is reflexivity, and $\max a\,b \le c$ and $\max a\,b < c$ are the hypotheses on $b$. Also $\min a\,b \le a$ is reflexivity, and $\min a\,b \le b$ is $a \le b$.

If $\lnot(a \le b)$, then $b \le a$ by totality, $\max a\,b = a$ and $\min a\,b = b$. So $a \le \max a\,b$ is reflexivity, $b \le \max a\,b$ is $b \le a$, and $\max a\,b \le c$ and $\max a\,b < c$ are the hypotheses on $a$. Also $\min a\,b \le a$ is $b \le a$, and $\min a\,b \le b$ is reflexivity.

For `le_min`, $\min b\,c$ is $b$ or $c$, by the same two cases applied to $b$ and $c$, and $a$ is below both.

Mathlib proves `max_min_distrib_left` as `sup_inf_left` for the distributive lattice whose join is $\max$ and whose meet is $\min$, by antisymmetry. Written with $\max$ and $\min$, the two inequalities are these. First, $\max a\,(\min b\,c) \le \max a\,b$, by `max_le`, since $a \le \max a\,b$ and $\min b\,c \le b \le \max a\,b$; in the same way $\max a\,(\min b\,c) \le \max a\,c$, and `le_min` gives $\max a\,(\min b\,c) \le \min\,(\max a\,b)\,(\max a\,c)$ (`sup_inf_le`, which holds in every lattice). Second, for $\min\,(\max a\,b)\,(\max a\,c) \le \max a\,(\min b\,c)$ (the law `le_sup_inf` of the distributive lattice), take the cases $b \le c$ and $c \le b$ given by totality. If $b \le c$, then $b \le \min b\,c$ by `le_min`, so $\max a\,b \le \max a\,(\min b\,c)$ by `max_le`, and $\min\,(\max a\,b)\,(\max a\,c) \le \max a\,b$. The case $c \le b$ is the same with $b$ and $c$ exchanged, using $\min\,(\max a\,b)\,(\max a\,c) \le \max a\,c$.
:::
::::

(type-theory-lemma-density)=
::::{prf:lemma} le_of_forall_gt_imp_ge_of_dense, le_of_forall_lt_imp_le_of_dense, eq_of_le_of_forall_lt_imp_le_of_dense {topics}`Linear order; proving an inequality`
:enumerated: false

Let $\alpha$ be a {term}`field <Field in Lean>` with a {term}`linear order <Linear order in Lean>` that is a {term}`strict ordered ring <Strict ordered ring in Lean>`. For all $a, b : \alpha$: if $a \le c$ for every $c$ with $b < c$, then $a \le b$; if $c \le b$ for every $c$ with $c < a$, then $a \le b$; and if $b \le a$ and $a \le c$ for every $c$ with $b < c$, then $a = b$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Rewriting uses the {term}`equality <Equality in Lean>` laws of the kernel. Mathlib proves the three in every densely ordered linear order. A field with these classes is densely ordered: if $b < a$, then $c := (a + b) / 2$, with $2 := 1 + 1 > 0$, has $b < c < a$, since translation gives $b + b < a + b < a + a$, that is, $2 \cdot b < a + b < 2 \cdot a$, and multiplying by $2^{-1} > 0$ keeps $<$.

*The first.* Suppose that $\lnot(a \le b)$. Then $b < a$ by totality, and $c$ as above has $b < c < a$. The hypothesis gives $a \le c$, which contradicts $c < a$. *The second* is the same with the order reversed: if $b < a$, then $c$ has $c < a$, so $c \le b$, which contradicts $b < c$. *The third:* $a \le b$ by the first, and $b \le a$, so $a = b$ by antisymmetry.
:::
::::

(type-theory-def-lattice-of-linear-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-lattice of a linear order in lean
```

The laws of a lattice are [max and min in a linear order](#type-theory-lemma-max-min), and the laws of a partial order are among those of a linear order.
:::
::::

Conversely, a lattice in which every two elements are comparable is a linear order. The lemma below computes $\sqcup$ and $\sqcap$ in such a lattice.

(type-theory-lemma-join-meet-comparable)=
::::{prf:lemma} Join and meet of comparable elements {topics}`Lattice in Lean; of a linear order`
:enumerated: false

In a {term}`lattice <Lattice in Lean>` with $a \le b \lor b \le a$ for all $a$ and $b$, and with $a \le b$ decided by a {term}`decidable proposition <Decidable proposition in Lean>`: $a \sqcup b$ is `if a ≤ b then b else a`, and $a \sqcap b$ is `if a ≤ b then a else b`.

:::{prf:proof}
:enumerated: false
:class: dropdown

We argue by cases on whether $a \le b$, using [evaluating if-then-else](#type-theory-lemma-if-then-else) on the right sides and the [equality laws](#type-theory-lemma-equality-laws) to rewrite.

If $a \le b$: from $a \le b$ and $b \le b$ the lattice laws give $a \sqcup b \le b$, and $b \le a \sqcup b$ is a lattice law, so $a \sqcup b = b$ by antisymmetry. In the same way $a \le a$ and $a \le b$ give $a \le a \sqcap b$, and $a \sqcap b \le a$, so $a \sqcap b = a$.

If $\lnot(a \le b)$, then $b \le a$ by the hypothesis, and the same argument with $a$ and $b$ exchanged gives $a \sqcup b = a$ and $a \sqcap b = b$.
:::
::::

(type-theory-def-linear-order-of-lattice)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-linear order of a lattice in lean
```

The definition of a linear order asks that $\max$ and $\min$ be the if-then-else expressions, and [join and meet of comparable elements](#type-theory-lemma-join-meet-comparable) is the proof that $\sqcup$ and $\sqcap$ are.
:::
::::

(type-theory-def-absolute-value)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-absolute value in lean
```
:::
::::

(type-theory-lemma-absolute-value-laws)=
::::{prf:lemma} abv_zero, abv_neg, abv_sub, abv_sub_le, abv_pos, abv_inv {topics}`Absolute value; laws in Lean`
:enumerated: false

Let $f$ be an {term}`absolute value <Absolute value in Lean>` on a {term}`commutative ring <Commutative ring in Lean>` $R$, with values in a {term}`field <Field in Lean>` with a {term}`linear order <Linear order in Lean>` that is a {term}`strict ordered ring <Strict ordered ring in Lean>`. For all $a, b, c : R$: $f\,0 = 0$, $f\,(-a) = f\,a$, $f\,(a - b) = f\,(b - a)$, $f\,(a - c) \le f\,(a - b) + f\,(b - c)$, and $0 < f\,a \leftrightarrow a \ne 0$. If $R$ is a field, then also $f\,(a^{-1}) = (f\,a)^{-1}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Each part uses the four laws of an absolute value, the laws of the commutative rings and the order, and rewriting with {term}`equality <Equality in Lean>`.

*$f\,0 = 0$* is the law $f\,x = 0 \leftrightarrow x = 0$ at $x = 0$.

*$0 < f\,a \leftrightarrow a \ne 0$.* $0 \le f\,a$, and $0 < f\,a$ holds exactly when $f\,a \ne 0$, that is, by the second law, when $a \ne 0$.

*$f\,(-a) = f\,a$* (Mathlib's `AbsoluteValue.map_neg`). If $a = 0$, then $-a = 0$. Otherwise $f\,(-a) \cdot f\,(-a) = f\,((-a) \cdot (-a)) = f\,(a \cdot a) = f\,a \cdot f\,a$, by multiplicativity and $(-a)(-a) = a a$. In a field, $x \cdot x = y \cdot y$ gives $x = y$ or $x = -y$ (`mul_self_eq_mul_self_iff`), because $(x - y) \cdot (x + y) = x x - y y = 0$ and a product is $0$ only when a factor is. So $f\,(-a) = f\,a$ or $f\,(-a) = -f\,a$. The second fails: $a \ne 0$ and $-a \ne 0$, so $0 < f\,a$ and $0 < f\,(-a)$ by the previous step, and then $-f\,a < 0 < f\,(-a)$.

*$f\,(a - b) = f\,(b - a)$*, since $a - b = -(b - a)$.

*$f\,(a - c) \le f\,(a - b) + f\,(b - c)$*, since $a - c = (a - b) + (b - c)$ and $f$ satisfies the triangle inequality.

*$f\,(a^{-1}) = (f\,a)^{-1}$.* First $f\,1 = 1$: $f\,1 \cdot f\,1 = f\,1$, and $f\,1 \ne 0$ because $1 \ne 0$, so dividing by $f\,1$ gives $f\,1 = 1$. If $a = 0$, both sides are $0$, since $0^{-1} = 0$ in both fields. Otherwise $f\,(a^{-1}) \cdot f\,a = f\,(a^{-1} \cdot a) = f\,1 = 1$, and $f\,a \ne 0$, so $f\,(a^{-1}) = (f\,a)^{-1}$.
:::
::::

(type-theory-def-archimedean)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-archimedean in lean
```
:::
::::

(type-theory-lemma-archimedean-bounds)=
::::{prf:lemma} exists_nat_ge, exists_nat_gt, exists_int_gt, exists_int_lt {topics}`Archimedean property; in Lean`
:enumerated: false

Let $\alpha$ be a {term}`commutative ring <Commutative ring in Lean>` with a {term}`partial order <Partial order in Lean>` that is {term}`Archimedean <Archimedean in Lean>` and a {term}`strict ordered ring <Strict ordered ring in Lean>`. For every $x : \alpha$ there are natural numbers $n$ and $m$ with $x \le \mathtt{natCast}\,n$ and $x < \mathtt{natCast}\,m$, and integers $z$ and $w$ with $x < \mathtt{intCast}\,z$ and $\mathtt{intCast}\,w < x$.

:::{prf:proof}
:enumerated: false
:class: dropdown

The proof uses the laws of the commutative ring and the order, and rewriting with {term}`equality <Equality in Lean>`. Since $0 < 1$, the Archimedean property with $y := 1$ gives $n$ with $x \le n \bullet 1$, and $n \bullet 1 = \mathtt{natCast}\,n$ by induction on $n$ (`nsmul_one`). For $m := n + 1$, $\mathtt{natCast}\,(n + 1) = \mathtt{natCast}\,n + 1 > \mathtt{natCast}\,n \ge x$. For $z := \mathtt{ofNat}\,m$, $\mathtt{intCast}\,z = \mathtt{natCast}\,m > x$. Finally, take an integer $z'$ with $-x < \mathtt{intCast}\,z'$, and let $w := -z'$. Then $\mathtt{intCast}\,w = -\mathtt{intCast}\,z' < x$.
:::
::::

(type-theory-def-floor-ring)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-floor ring in lean
```
:::
::::

(type-theory-def-natural-ceiling)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural ceiling in lean
```
:::
::::

The completeness of $\mathbb R$ is a statement about sets, so the last class needs sets and their bounds. A set of elements of a type is a property of those elements.

(type-theory-def-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-set in lean
```
:::
::::

For every type $\alpha$, `Set α` is itself a type, whose elements are exactly the sets of elements of $\alpha$. Read as the interface reads them, those are the subsets of $\alpha$, so `Set α` is a power set of $\alpha$. This proves the item [Power sets](#interface-power-sets) of the interface.

(type-theory-def-empty-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-empty set in lean
```
:::
::::

(type-theory-def-nonempty-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-nonempty set in lean
```
:::
::::

(type-theory-def-negation-of-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-negation of a set in lean
```
:::
::::

Two sets with the same elements are equal, and the set `{x | p x}` has exactly the elements with the property $p$. These are the facts about sets that the [Sets](#interface-sets) item of the interface asks for.


(type-theory-lemma-set-extensionality)=
::::{prf:lemma} Set.ext, Set.mem_ofPred {topics}`Set; equality in Lean`
:enumerated: false

For every type $\alpha$: for all {term}`sets <Set in Lean>` $s$ and $t$ of elements of $\alpha$, if $x \in s \leftrightarrow x \in t$ for every $x : \alpha$, then $s = t$ (`Set.ext`). For every property $p$ of elements of $\alpha$ and every $a : \alpha$, $a \in$ `{x | p x}` $\leftrightarrow p\,a$ (`Set.mem_ofPred`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib proves Set.ext as `congrArg ofPred (funext fun x ↦ propext (h x))`, where $h$ is the hypothesis. For each $x$, $h\,x$ is a proof of $x \in s \leftrightarrow x \in t$, which is $s.\mathrm{Mem}\,x \leftrightarrow t.\mathrm{Mem}\,x$, and [propext](#type-theory-axiom-propositional-extensionality) turns it into the equality $s.\mathrm{Mem}\,x = t.\mathrm{Mem}\,x$. [funext](#type-theory-theorem-function-extensionality) then gives $s.\mathrm{Mem} = t.\mathrm{Mem}$, and part 3 of the [equality laws](#type-theory-lemma-equality-laws), applied to `ofPred`, gives `ofPred s.Mem = ofPred t.Mem`. By the $\eta$ rule for structures, `ofPred s.Mem` $\equiv s$ and `ofPred t.Mem` $\equiv t$, so this is $s = t$.

For Set.mem_ofPred, `{x | p x}` is `ofPred p`, so $a \in$ `{x | p x}` is `(ofPred p).Mem a`, which is definitionally equal to $p\,a$. Mathlib proves the equivalence by `Iff.rfl`, the proof of $q \leftrightarrow q$ for a proposition $q$, which applies because the two sides are definitionally equal.
:::
::::

Mathlib defines the interface's [subsets](#interface-def-subset), [unions](#interface-def-union), [images](#interface-def-image) and the other words of its vocabulary of sets from [sets](#type-theory-def-set) and the logical connectives of the kernel: [conjunction](#type-theory-def-conjunction), [disjunction](#type-theory-def-disjunction), [negation](#type-theory-def-negation), [the existential quantifier](#type-theory-def-existential-quantifier) and [equality](#type-theory-def-equality).

(type-theory-def-subset)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-subset in lean
```
:::
::::

(type-theory-def-union)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-union in lean
```
:::
::::

(type-theory-def-intersection)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-intersection in lean
```
:::
::::

(type-theory-def-difference)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-difference in lean
```
:::
::::

(type-theory-def-singleton)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-singleton in lean
```
:::
::::

(type-theory-def-image)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-image in lean
```
:::
::::

(type-theory-def-preimage)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-preimage in lean
```
:::
::::

(type-theory-def-range)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-range in lean
```
:::
::::

(type-theory-def-indexed-union)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-indexed union in lean
```
:::
::::

(type-theory-def-disjoint-sets)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-disjoint sets in lean
```
:::
::::

(type-theory-def-pairwise-disjoint-family)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-pairwise disjoint family in lean
```
:::
::::

Bounds are sets too, and the completeness of an order is stated with them.

(type-theory-def-upper-bounds)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-upper bounds in lean
```
:::
::::

(type-theory-def-lower-bounds)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-lower bounds in lean
```
:::
::::

(type-theory-def-bounded-above)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-bounded above in lean
```
:::
::::

(type-theory-def-bounded-below)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-bounded below in lean
```
:::
::::

(type-theory-def-least-upper-bound)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-least upper bound in lean
```
:::
::::

(type-theory-def-greatest-lower-bound)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-greatest lower bound in lean
```
:::
::::

(type-theory-def-conditionally-complete-linear-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-conditionally complete linear order in lean
```

In such an order, every nonempty set that is bounded above has a least upper bound, and `sSup s` is one.
:::
::::

## Instances on ℕ and ℤ (Mathlib) {topics}`Natural number; instances in Lean, Integer; instances in Lean`

Mathlib makes $\mathbb N$ a linear order and $\mathbb Z$ a commutative ring, a linear order and a strict ordered ring, from the operations and theorems of Lean core. The rest of this section uses these instances. Mathlib finds the least natural number and the greatest integer with a property, and from them builds the floor $\lfloor x\rfloor$, the greatest integer below $x$, in every ordered ring that has one. Its proof that $\mathbb R$ is complete computes with floors.

(type-theory-def-natural-number-linear-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number linear order in lean
```

Its laws are those of the [order on ℕ](#type-theory-theorem-natural-number-order) from Lean's core library.
:::
::::

(type-theory-lemma-eventually-both)=
::::{prf:lemma} exists_forall_ge_and
:enumerated: false

For predicates $p$ and $q$ on $\mathbb N$, ordered by the {term}`natural number linear order <Natural number linear order in Lean>`: if $\exists i, \forall j \ge i, p\,j$ and $\exists i, \forall j \ge i, q\,j$, then $\exists i, \forall j \ge i, p\,j \land q\,j$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $i_1$ and $i_2$ be the two indices. Mathlib takes an $i$ with $i_1 \le i$ and $i_2 \le i$ from `exists_ge_of_linear`: by the field `le_total` of the linear order, $i_1 \le i_2$ or $i_2 \le i_1$; let $i$ be $i_2$ in the first case and $i_1$ in the second. Then $i_1 \le i$ and $i_2 \le i$, by the hypothesis of the case and the field `le_refl`. Every $j \ge i$ has $j \ge i_1$ and $j \ge i_2$, by the field `le_trans`, so $p\,j$ and $q\,j$ hold ({term}`conjunction <Conjunction in Lean>`). Mathlib states the lemma in every linear order, and this chapter uses it on $\mathbb N$, where it combines two "eventually" statements about a sequence.
:::
::::

(type-theory-def-integer-commutative-ring)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer commutative ring in lean
```
:::
::::

(type-theory-def-integer-linear-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer linear order in lean
```
:::
::::

(type-theory-theorem-integer-strict-ordered-ring)=
::::{prf:theorem} Int.instIsStrictOrderedRing {topics}`Integer; ordered ring in Lean`
:enumerated: false

$\mathbb Z$, with the {term}`integer commutative ring <Integer commutative ring in Lean>` and the {term}`integer linear order <Integer linear order in Lean>`, is a {term}`strict ordered ring <Strict ordered ring in Lean>`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib applies [IsStrictOrderedRing.of_mul_pos](#type-theory-lemma-strict-ordered-ring-from-positive-products) to `Int.mul_pos`. The laws of a commutative ring hold by [ℤ as a commutative ring](#type-theory-theorem-integer-commutative-ring). The laws of a linear order, translation $a \le b \to c + a \le c + b$, $0 \le 1$, $0 \ne 1$ and $0 < a \to 0 < b \to 0 < a \cdot b$ are all part of the [order on ℤ](#type-theory-theorem-integer-order). The hypothesis $a \le b \to a + c \le b + c$ is `Int.add_le_add_right`, which is translation with $+$ commuted.
:::
::::

(type-theory-def-least-natural-number-with-property)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-least natural number with a property in lean
```

The relation is well founded because $p$ holds at some number $m$: an $n$ is related to $n + 1$ only when $n < m$, by the [order on ℕ](#type-theory-theorem-natural-number-order) and [arithmetic on ℕ](#type-theory-theorem-natural-number-arithmetic), so the search stops by $m$.
:::
::::

(type-theory-lemma-least-natural-number-with-property)=
::::{prf:lemma} Nat.find_spec, Nat.find_min′ {topics}`Least element principle; in Lean`
:enumerated: false

For a decidable predicate $p$ on $\mathbb N$ and a proof $h$ of $\exists n, p\,n$: $p\,(\mathtt{Nat.find}\,h)$ holds, and $\mathtt{Nat.find}\,h \le m$ for every $m$ with $p\,m$.

:::{prf:proof}
:enumerated: false
:class: dropdown

`Nat.find h` is the value of `Nat.findX h`, whose property says that $p\,(\mathtt{Nat.find}\,h)$ holds and that $\lnot p\,m$ for every $m < \mathtt{Nat.find}\,h$. The first is `Nat.find_spec`. For the second, let $p\,m$. Then $\lnot(m < \mathtt{Nat.find}\,h)$, so $\mathtt{Nat.find}\,h \le m$ by totality in the [order on ℕ](#type-theory-theorem-natural-number-order).
:::
::::

(type-theory-def-least-integer-with-property)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-least integer with a property in lean
```

The proofs inside use the [order on ℤ](#type-theory-theorem-integer-order), [ℤ as a commutative ring](#type-theory-theorem-integer-commutative-ring) and [Nat.find_spec and Nat.find_min′](#type-theory-lemma-least-natural-number-with-property).
:::
::::

(type-theory-def-greatest-integer-with-property)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-greatest integer with a property in lean
```

The proofs inside use the [order on ℤ](#type-theory-theorem-integer-order), [ℤ as a commutative ring](#type-theory-theorem-integer-commutative-ring) and [ℤ is a strict ordered ring](#type-theory-theorem-integer-strict-ordered-ring): negation reverses $\le$, so the least integer at which $z \mapsto P\,(-z)$ holds is the negative of the greatest integer at which $P$ holds.
:::
::::

(type-theory-lemma-greatest-integer-with-property)=
::::{prf:lemma} Int.exists_greatest_of_bdd {topics}`Greatest integer with a property in Lean; existence`
:enumerated: false

For every predicate $P : \mathbb Z \to \mathrm{Prop}$: if there is $b$ with $z \le b$ for every $z$ with $P\,z$, and there is $z$ with $P\,z$, then there is $m$ with $P\,m$ and $z \le m$ for every $z$ with $P\,z$.

:::{prf:proof}
:enumerated: false
:class: dropdown

$P$ is decidable at each integer by {term}`classical decidability <Classical decidability in Lean>`. Let $b$ be the bound. Then the {term}`greatest integer with a property <Greatest integer with a property in Lean>` `Int.greatestOfBdd b _ _` is an integer $m$ with $P\,m$ and $z \le m$ for every $z$ with $P\,z$, by its property.
:::
::::

(type-theory-lemma-floor-and-ceiling)=
::::{prf:lemma} Int.floor_le, Int.sub_one_lt_floor, Nat.le_ceil {topics}`Floor ring in Lean; laws`
:enumerated: false

In a {term}`floor ring <Floor ring in Lean>` $\alpha$, for every $a : \alpha$: $\mathtt{intCast}\,\lfloor a\rfloor \le a$, $a - 1 < \mathtt{intCast}\,\lfloor a\rfloor$, and $a \le \mathtt{natCast}\,\lceil a\rceil_+$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Order facts on integers are from [ℤ is a strict ordered ring](#type-theory-theorem-integer-strict-ordered-ring).

*`Int.floor_le`.* The law $z \le \lfloor a\rfloor \leftrightarrow \mathtt{intCast}\,z \le a$ at $z := \lfloor a\rfloor$, with $\lfloor a\rfloor \le \lfloor a\rfloor$.

*`Int.sub_one_lt_floor`.* $\lfloor a\rfloor + 1 \le \lfloor a\rfloor$ fails, since $\lfloor a\rfloor < \lfloor a\rfloor + 1$. So by the same law $\mathtt{intCast}\,(\lfloor a\rfloor + 1) \le a$ fails, and $a < \mathtt{intCast}\,\lfloor a\rfloor + 1$ by totality, since `intCast` maps $+$ and $1$ to $+$ and $1$. Subtracting $1$ gives the claim.

*`Nat.le_ceil`.* Let $n := \lceil a\rceil_+ = \mathtt{toNat}\,\lceil a\rceil$. Since $\mathtt{toNat}\,\lceil a\rceil \le n$, [Int.toNat_le](#type-theory-lemma-integer-to-natural-number) gives $\lceil a\rceil \le \mathtt{ofNat}\,n$, and the law of the ceiling gives $a \le \mathtt{intCast}\,(\mathtt{ofNat}\,n) = \mathtt{natCast}\,n$.
:::
::::

(type-theory-lemma-floor-exists)=
::::{prf:lemma} exists_floor′ {topics}`Floor; existence`
:enumerated: false

Let $\alpha$ be a nontrivial {term}`commutative ring <Commutative ring in Lean>` with a {term}`partial order <Partial order in Lean>`, with the order laws of an ordered ring, and let $x : \alpha$. If there are integers $n$ and $m$ with $\mathtt{intCast}\,n \le x$ and $x \le \mathtt{intCast}\,m$, then there is an integer $f$ with $z \le f \leftrightarrow \mathtt{intCast}\,z \le x$ for every integer $z$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Order facts and algebra on integers are from the [order on ℤ](#type-theory-theorem-integer-order) and [ℤ is a strict ordered ring](#type-theory-theorem-integer-strict-ordered-ring). Mathlib picks the upper bound $m$ with `Classical.indefiniteDescription` ({term}`indefinite description <Indefinite description in Lean>`), and decides $\mathtt{intCast}\,z \le x$ by {term}`classical decidability <Classical decidability in Lean>`.

Let $P\,z :\Leftrightarrow \mathtt{intCast}\,z \le x$. Then $P\,n$ holds, and $P\,z \to z \le m$, which Mathlib gets from $\mathtt{intCast}\,z \le x \le \mathtt{intCast}\,m$ by `Int.cast_le`, the fact that $\mathtt{intCast}\,z \le \mathtt{intCast}\,m$ implies $z \le m$. That fact holds because otherwise $m < z$, so $m + 1 \le z$, and `intCast` keeps $\le$ (it maps $z - (m + 1) = \mathtt{ofNat}\,k$ to $\mathtt{natCast}\,k$, which is nonnegative because $0 \le 1$), so $\mathtt{intCast}\,m + 1 \le \mathtt{intCast}\,z \le x \le \mathtt{intCast}\,m$, which gives $1 \le 0$; with $0 \le 1$ that makes $0 = 1$, but $\alpha$ is nontrivial. Let $f$ be the {term}`greatest integer with a property <Greatest integer with a property in Lean>` `Int.greatestOfBdd m _ _` for $P$.

If $P\,z$, then $z \le f$ by the property of $f$. Conversely, if $z \le f$, then $\mathtt{intCast}\,z \le \mathtt{intCast}\,f$, because `intCast` keeps $\le$, and $\mathtt{intCast}\,f \le x$ since $P\,f$.
:::
::::

## Instances on ℚ (Mathlib) {topics}`Rational number; instances in Lean`

Here the classes of the previous section meet the rational numbers of Lean core. Each instance fills in the fields of a class with the operations on $\mathbb Q$ and with the theorems proved about them, so the work of this section is mostly to match the laws of the class with those theorems.

(type-theory-def-rational-commutative-ring)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational commutative ring in lean
```

The laws of a commutative ring are those of [ℚ as a commutative ring](#type-theory-theorem-rational-commutative-ring). The laws of the scalar multiples and casts follow from them. `ofNat (succ n) = ofNat n + 1` is the definition of {term}`integer addition <Integer addition in Lean>`, so `natCast (succ n) = ofInt (ofNat n + 1) = natCast n + 1`. `zsmul z q` is `ofInt z · q`, so `zsmul 0 q = 0 · q = 0`. Since `ofInt` maps $+$ to $+$ and $-$ to $-$ (`Rat.intCast_add`, `Rat.intCast_neg`), `zsmul (ofNat (succ n)) q` is `(ofInt (ofNat n) + 1) · q`, which is `zsmul (ofNat n) q + q`, and `zsmul (negSucc n) q` is `ofInt (−ofNat (succ n)) · q`, which is `−(ofInt (ofNat (succ n)) · q) = −zsmul (ofNat (succ n)) q` (`Rat.neg_mul`). The powers satisfy $q^{\mathrm{zero}} = 1$ and $q^{\mathrm{succ}\,n} = q^n \cdot q$.
:::
::::

(type-theory-def-rational-field)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational field in lean
```

The laws are those of [ℚ as a field](#type-theory-theorem-rational-field), with $0 \ne 1$ for $\exists\,a\,b, a \ne b$, and the power laws of [ℚ as a commutative ring](#type-theory-theorem-rational-commutative-ring) for `zpow`. For `nnratCast`, a rational $q \ge 0$ has $0 \le q.\mathrm{num}$, by [Rat.blt compares cross products](#type-theory-lemma-rational-boolean-order-cross-products), since $q - 0 = q$. So $q.\mathrm{num}$ is `ofNat` of a natural number, by the definition of the {term}`integer order <Integer order in Lean>`, and that number is `natAbs q.num`. So `natCast (natAbs q.num)` is `ofInt q.num`, and the law for `nnratCast` becomes the law for `ratCast`.
:::
::::

(type-theory-def-rational-linear-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational linear order in lean
```

The laws are the [order on ℚ](#type-theory-theorem-rational-order).
:::
::::

(type-theory-theorem-rational-strict-ordered-ring)=
::::{prf:theorem} $\mathbb Q$ is a strict ordered ring {topics}`Rational number; ordered field, Ordered field; the rational numbers`
:enumerated: false

$\mathbb Q$, with the instances `CommRing ℚ` and `LinearOrder ℚ`, is a {term}`strict ordered ring <Strict ordered ring in Lean>`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib checks the four hypotheses of [IsStrictOrderedRing.of_mul_pos](#type-theory-lemma-strict-ordered-ring-from-positive-products). The hypothesis $a \le b \to a + c \le b + c$ is the field of `Rat.instIsOrderedAddMonoid`, which Mathlib fills with `Rat.add_le_add_right`: translation $c + a \le c + b \leftrightarrow a \le b$ from the [order on ℚ](#type-theory-theorem-rational-order), with $+$ commuted by [ℚ as a commutative ring](#type-theory-theorem-rational-commutative-ring). $0 \le 1$ is part of the order on ℚ, and $0 \ne 1$ is part of [ℚ as a field](#type-theory-theorem-rational-field).

Let $0 < a$ and $0 < b$. Then $0 \le a$ and $0 \le b$, so $0 \le a \cdot b$ by the order on ℚ (`Rat.mul_nonneg`). Also $a \ne 0$ and $b \ne 0$, since $0 < a$ and $0 < b$ (if $b = 0$, then $b \le 0$ by reflexivity), and so $a \cdot b \ne 0$ (`mul_ne_zero`): if $a \cdot b = 0$, then ℚ as a field gives $b \cdot b^{-1} = 1$, and $a = a \cdot (b \cdot b^{-1}) = (a \cdot b) \cdot b^{-1} = 0 \cdot b^{-1} = 0$, by ℚ as a commutative ring. A nonnegative element other than $0$ is positive: $\lnot(a \cdot b \le 0)$, since $a \cdot b \le 0$ and $0 \le a \cdot b$ give $a \cdot b = 0$ by antisymmetry. So $0 < a \cdot b$.
:::
::::

(type-theory-def-lattice-absolute-value)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-lattice absolute value in lean
```

In the lattice of a linear order, $a \sqcup b = \max a\,b$, which is `if a ≤ b then b else a`, so $\mathrm{abs}\,a = \max a\,(-a)$.
:::
::::

(type-theory-lemma-lattice-absolute-value-laws)=
::::{prf:lemma} abs_lt, abs_of_nonneg, abs_of_nonpos, abs_max_sub_max_le_max, abs_min_sub_min_le_max {topics}`Absolute value; of a rational number`
:enumerated: false

For all $a, b, c, d : \mathbb Q$: $\mathrm{abs}\,a < b \leftrightarrow -b < a \land a < b$; $0 \le a \to \mathrm{abs}\,a = a$; $a \le 0 \to \mathrm{abs}\,a = -a$; $\mathrm{abs}\,(\max a\,b - \max c\,d) \le \max\,(\mathrm{abs}\,(a - c))\,(\mathrm{abs}\,(b - d))$, and the same with $\min$ in place of $\max$ on the left.

:::{prf:proof}
:enumerated: false
:class: dropdown

On $\mathbb Q$, $\mathrm{abs}\,a = \max a\,(-a)$ ({term}`lattice absolute value <Lattice absolute value in Lean>`). Order facts are from the [order on ℚ](#type-theory-theorem-rational-order), algebra from [ℚ as a commutative ring](#type-theory-theorem-rational-commutative-ring), and adding inequalities ($x \le y$ and $u \le v$ give $x + u \le y + v$, and the same with one $<$) from [ℚ is a strict ordered ring](#type-theory-theorem-rational-strict-ordered-ring). The facts about $\max$ and $\min$ are [le_max_left, max_le and the others](#type-theory-lemma-max-min). In particular $x \le y$ holds exactly when $-y \le -x$, and $x < y$ exactly when $-y < -x$, by adding $-x + -y$ to both sides.

*`abs_of_nonneg`.* If $0 \le a$, then $-a \le 0 \le a$, so $\max a\,(-a) \le a$ by `max_le`, and $a \le \max a\,(-a)$ by `le_max_left`. Antisymmetry gives $\mathrm{abs}\,a = a$. *`abs_of_nonpos`* is the same with $-a$ in place of $a$, since $a \le 0 \le -a$.

*`abs_lt`.* If $\mathrm{abs}\,a < b$, then $a \le \mathrm{abs}\,a < b$ and $-a \le \mathrm{abs}\,a < b$, by `le_max_left` and `le_max_right`, and $-a < b$ gives $-b < a$. Conversely, $a < b$ and $-a < b$ give $\max a\,(-a) < b$ by `max_lt`.

*`abs_max_sub_max_le_max`.* By `abs_sub_le_iff`, $\mathrm{abs}\,(u - v) \le M$ holds exactly when $u - v \le M$ and $v - u \le M$, by `max_le` and `le_max_left` and `le_max_right`, since $-(u - v) = v - u$. Let $M := \max\,(\mathrm{abs}\,(a - c))\,(\mathrm{abs}\,(b - d))$. First, $\max a\,b - \max c\,d \le \max\,(a - c)\,(b - d)$ (`max_sub_max_le_max`): with $N := \max\,(a - c)\,(b - d)$, $a = (a - c) + c \le N + \max c\,d$ and $b = (b - d) + d \le N + \max c\,d$, and `max_le` gives $\max a\,b \le N + \max c\,d$. Next, $N \le M$, since $a - c \le \mathrm{abs}\,(a - c)$ and $b - d \le \mathrm{abs}\,(b - d)$ (`le_abs_self`, which is `le_max_left`), so $\max a\,b - \max c\,d \le M$. For $\max c\,d - \max a\,b \le M$, Mathlib rewrites $M$ with $\mathrm{abs}\,(a - c) = \mathrm{abs}\,(c - a)$ and $\mathrm{abs}\,(b - d) = \mathrm{abs}\,(d - b)$ (`abs_sub_comm`: the absolute value of a number and of its negative are the same $\max$), and repeats the argument with the pairs $a, b$ and $c, d$ exchanged.

*`abs_min_sub_min_le_max`.* Mathlib applies `abs_max_sub_max_le_max` to $-a, -b, -c, -d$. Negation exchanges $\max$ and $\min$: $\max\,(-a)\,(-b) = -\min a\,b$ (`max_neg_neg`), by antisymmetry, since $-a$ and $-b$ are at most $-\min a\,b$ (from `min_le_left`, `min_le_right` and reversing $\le$), so `max_le` gives one inequality, and $-\max\,(-a)\,(-b)$ is at most $a$ and $b$, so `le_min` gives the other. So the left side becomes $\mathrm{abs}\,(-\min a\,b - -\min c\,d) = \mathrm{abs}\,(\min c\,d - \min a\,b) = \mathrm{abs}\,(\min a\,b - \min c\,d)$, and the right side becomes $\max\,(\mathrm{abs}\,(c - a))\,(\mathrm{abs}\,(d - b)) = M$, by `neg_sub_neg` ($-x - -y = y - x$) and `abs_sub_comm`.
:::
::::

(type-theory-theorem-lattice-absolute-value-is-absolute-value)=
::::{prf:theorem} abs_isAbsoluteValue
:enumerated: false

The function $\mathrm{abs} : \mathbb Q \to \mathbb Q$ is an {term}`absolute value <Absolute value in Lean>`: for all $x, y : \mathbb Q$, $0 \le \mathrm{abs}\,x$, $\mathrm{abs}\,x = 0 \leftrightarrow x = 0$, $\mathrm{abs}\,(x + y) \le \mathrm{abs}\,x + \mathrm{abs}\,y$, and $\mathrm{abs}\,(x \cdot y) = \mathrm{abs}\,x \cdot \mathrm{abs}\,y$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib states the theorem for every ring with a linear order that is a strict ordered ring, and proves it from `abs_nonneg`, `abs_eq_zero`, `abs_add_le` and `abs_mul`. The first three hold in every additive group with a lattice order, and `abs_mul` needs a linear order and a ring. Here they are at $\mathbb Q$. Order facts are from the [order on ℚ](#type-theory-theorem-rational-order), algebra from [ℚ as a commutative ring](#type-theory-theorem-rational-commutative-ring), and adding and multiplying inequalities from [ℚ is a strict ordered ring](#type-theory-theorem-rational-strict-ordered-ring). The facts about $\max$ and $\min$ are [le_max_left, max_le and the others](#type-theory-lemma-max-min). Adding $c$ distributes over $\max$ and $\min$: $c + \max a\,b = \max\,(c + a)\,(c + b)$ (`add_sup`), by antisymmetry, since $c + a$ and $c + b$ are at most $c + \max a\,b$, which gives one inequality by `max_le`, and $a$ and $b$ are at most $-c + \max\,(c + a)\,(c + b)$, which gives the other. The same holds for $\max a\,b + c$ and for $\min$ (`sup_add`, `add_inf`, `inf_add`).

*`abs_nonneg`.* Mathlib proves it without a case split. First, $\mathrm{abs}\,x + \mathrm{abs}\,x = \max x\,(-x) + \max x\,(-x)$ is, by distributing twice, the $\max$ of $x + x$, $-x + x$, $x + -x$ and $-x + -x$, so it is at least $-x + x = 0$. Then `pow_two_semiclosed` gives $0 \le y$ from $0 \le y + y$, for $y := \mathrm{abs}\,x$. Let $m := \min y\,0$. Distributing gives $m + m = \min\,(\min\,(y + y)\,y)\,(\min\,y\,0)$, which equals $\min y\,(\min\,0\,(y + y))$ by associativity, commutativity and idempotence of $\min$ (each by antisymmetry from `min_le_left`, `min_le_right` and `le_min`), and $\min\,0\,(y + y) = 0$ since $0 \le y + y$. So $m + m = m$, and adding $-m$ gives $m = 0$, so $0 = \min y\,0 \le y$.

*`abs_eq_zero`.* Mathlib derives it from `abs_pos`, $0 < \mathrm{abs}\,x \leftrightarrow x \ne 0$: since $0 \le \mathrm{abs}\,x$, $\mathrm{abs}\,x \ne 0$ holds exactly when $0 < \mathrm{abs}\,x$, so $\mathrm{abs}\,x \ne 0 \leftrightarrow x \ne 0$, and taking negations gives $\mathrm{abs}\,x = 0 \leftrightarrow x = 0$. For `abs_pos`, take the cases $x < 0$, $x = 0$ and $0 < x$ of trichotomy. If $x < 0$, then $\mathrm{abs}\,x = -x > 0$ by [abs_of_nonpos](#type-theory-lemma-lattice-absolute-value-laws), and $x \ne 0$. If $x = 0$, then $\mathrm{abs}\,0 = 0$ by [abs_of_nonneg](#type-theory-lemma-lattice-absolute-value-laws), and both sides fail. If $0 < x$, then $\mathrm{abs}\,x = x > 0$ by abs_of_nonneg, and $x \ne 0$.

*`abs_add_le`.* $x \le \mathrm{abs}\,x$ and $-x \le \mathrm{abs}\,x$ by `le_max_left` and `le_max_right`, and likewise for $y$. Adding gives $x + y \le \mathrm{abs}\,x + \mathrm{abs}\,y$ and $-(x + y) = -x + -y \le \mathrm{abs}\,x + \mathrm{abs}\,y$, so $\max\,(x + y)\,(-(x + y)) \le \mathrm{abs}\,x + \mathrm{abs}\,y$ by `max_le`.

*`abs_mul`.* Since $0 \le \mathrm{abs}\,x \cdot \mathrm{abs}\,y$, a product of two nonnegative elements, Mathlib uses `abs_eq`: for $0 \le b$, $\mathrm{abs}\,a = b$ holds if $a = b$ or $a = -b$, because $\mathrm{abs}\,b = b$ by abs_of_nonneg and $\mathrm{abs}\,(-b) = \mathrm{abs}\,b$ (the absolute value of a number and of its negative are the same $\max$). So it suffices that $x y = \mathrm{abs}\,x \cdot \mathrm{abs}\,y$ or $x y = -(\mathrm{abs}\,x \cdot \mathrm{abs}\,y)$. By totality, $0 \le x$ or $x \le 0$, and $0 \le y$ or $y \le 0$. In each of the four cases, [abs_of_nonneg and abs_of_nonpos](#type-theory-lemma-lattice-absolute-value-laws) replace $\mathrm{abs}\,x$ and $\mathrm{abs}\,y$ by $\pm x$ and $\pm y$, and $(-x) y = -(x y)$, $x (-y) = -(x y)$ and $-(-z) = z$ (`neg_mul`, `mul_neg`, `neg_neg`) give one of the two. For example, if $x \le 0 \le y$, then $\mathrm{abs}\,x \cdot \mathrm{abs}\,y = (-x) \cdot y = -(x y)$, so $x y = -(\mathrm{abs}\,x \cdot \mathrm{abs}\,y)$.
:::
::::

(type-theory-def-rational-floor-ring)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational floor ring in lean
```

The omitted argument is a proof that $z \le$ `Rat.floor q` $\leftrightarrow$ `ofInt z` $\le q$ for every integer $z$, which Lean's core library calls [Rat.le_floor_iff](#type-theory-lemma-rational-floor-characterization).
:::
::::

(type-theory-lemma-archimedean-characterizations)=
::::{prf:lemma} archimedean_iff_nat_lt, archimedean_iff_rat_lt, archimedean_iff_rat_le {topics}`Archimedean property; tests`
:enumerated: false

Let $K$ be a {term}`field <Field in Lean>` with a {term}`linear order <Linear order in Lean>` that is a {term}`strict ordered ring <Strict ordered ring in Lean>`. These are equivalent: $K$ is {term}`Archimedean <Archimedean in Lean>`; for every $x : K$ there is $n : \mathbb N$ with $x < \mathtt{natCast}\,n$; for every $x : K$ there is $q : \mathbb Q$ with $x < \mathtt{ratCast}\,q$; for every $x : K$ there is $q : \mathbb Q$ with $x \le \mathtt{ratCast}\,q$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Manipulations in $K$ use the laws of its classes. The cast $\mathbb Q \to K$ keeps and reflects $\le$ and $<$ (`Rat.cast_le`, `Rat.cast_lt`), because Mathlib shows that it is strictly increasing (`Rat.cast_strictMono`), and a strictly increasing map between linear orders keeps and reflects both. To see that $p < q$ gives $\mathtt{ratCast}\,p < \mathtt{ratCast}\,q$, Mathlib applies `Rat.cast_pos_of_pos` to $q - p > 0$: a positive rational $r$ has $0 < r.\mathrm{num}$ (`Rat.num_pos`, from the [order on ℚ](#type-theory-theorem-rational-order)), so $\mathtt{ratCast}\,r = \mathtt{intCast}\,r.\mathrm{num} / \mathtt{natCast}\,r.\mathrm{den}$ is a quotient of two positive elements of $K$, and is positive (`div_pos`). Then $0 < \mathtt{ratCast}\,(q - p) = \mathtt{ratCast}\,q - \mathtt{ratCast}\,p$ (`Rat.cast_sub`), which gives $\mathtt{ratCast}\,p < \mathtt{ratCast}\,q$ (`sub_pos`). The algebra of inequalities in $\mathbb Q$ is from [ℚ is a strict ordered ring](#type-theory-theorem-rational-strict-ordered-ring).

*Archimedean gives natural numbers* by [exists_nat_gt](#type-theory-lemma-archimedean-bounds). *Natural numbers give Archimedean.* Let $0 < y$, and take $n$ with $x / y < \mathtt{natCast}\,n$. Multiplying by $y > 0$ gives $x < \mathtt{natCast}\,n \cdot y = n \bullet y$, so $x \le n \bullet y$.

*Natural numbers give rationals*, since $\mathtt{natCast}\,n = \mathtt{ratCast}\,(\mathtt{natCast}\,n)$. *Rationals give natural numbers.* Take $q$ with $x < \mathtt{ratCast}\,q$, and let $n := \lceil q\rceil_+$, the natural ceiling for the {term}`rational floor ring <Rational floor ring in Lean>`. By [Nat.le_ceil](#type-theory-lemma-floor-and-ceiling), $q \le \mathtt{natCast}\,n$ in $\mathbb Q$, so $\mathtt{ratCast}\,q \le \mathtt{natCast}\,n$ by `Rat.cast_le`, and $x < \mathtt{natCast}\,n$.

*Rationals with $<$ give rationals with $\le$*, since $<$ implies $\le$. *Conversely*, take $q$ with $x \le \mathtt{ratCast}\,q$. Then $q < q + 1$ (`lt_add_one`), so $\mathtt{ratCast}\,q < \mathtt{ratCast}\,(q + 1)$ by `Rat.cast_lt`, and $x < \mathtt{ratCast}\,(q + 1)$.
:::
::::
