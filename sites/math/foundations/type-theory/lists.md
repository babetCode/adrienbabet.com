---
title: "Lists and permutations"
subtitle: Lean's lists, their operations and permutations, and folds that ignore the order
label: page-type-theory-lists-and-permutations
# subject: Type theory
description: "Lean's lists with append, map, right fold and length, membership and lists without duplicates, the permutations between lists and the facts about them that finite sums need, and Mathlib's lemma that folding a left-commutative function over a list does not depend on the order of its entries."
---

A finite sum adds up the entries of a list, and Mathlib makes the sum independent of the order of the entries by passing to lists up to permutation. This page gives the lists themselves and the permutations between them, from Lean's core library, and ends with Mathlib's lemma that folding a left-commutative function over a list does not depend on the order. The [next page](#page-type-theory-finite-sets-and-sums) builds multisets, finite sets and sums on top of these.

## Lists (Lean core)

A list is an inductive type, like the [natural numbers](#type-theory-def-natural-number), with one more piece of data in each step: `cons` puts an entry in front of a list.

(type-theory-def-list)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-list in lean
```
:::
::::

(type-theory-def-list-append)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-list append in lean
```
:::
::::

(type-theory-def-list-map)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-list map in lean
```
:::
::::

(type-theory-def-list-right-fold)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-list right fold in lean
```

So `foldr f b [a₁, a₂, a₃]` is $f\,a_1\,(f\,a_2\,(f\,a_3\,b))$.
:::
::::

(type-theory-def-list-length)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-list length in lean
```
:::
::::

(type-theory-def-list-membership)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-list membership in lean
```
:::
::::

(type-theory-def-list-pairwise-relation)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-list pairwise relation in lean
```

`Pairwise R l` says that $R\,x\,y$ holds for every entry $x$ of $l$ and every later entry $y$.
:::
::::

(type-theory-def-list-without-duplicates)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-list without duplicates in lean
```

So every two entries of $l$ at different positions differ.
:::
::::

The facts below say how these operations interact. Each is proved by induction on a list, that is, by its recursor `List.rec`: a claim about every list holds if it holds for `[]` and if it holds for `a :: l` whenever it holds for `l`.

(type-theory-lemma-list-laws)=
::::{prf:lemma} List.map_append, List.map_map, List.foldr_append, List.mem_cons, List.mem_append, List.mem_map, List.pairwise_cons, List.pairwise_append, List.pairwise_map {topics}`List in Lean; laws`
:enumerated: false

For all lists $l, l_1, l_2$, all functions $f$ and $g$, all $a$ and $b$, and every relation $R$:

1. `map f (l₁ ++ l₂) = map f l₁ ++ map f l₂`, `map g (map f l) = map (g ∘ f) l`, and `foldr h c (l₁ ++ l₂) = foldr h (foldr h c l₂) l₁`;
2. $a \in b :: l \leftrightarrow a = b \lor a \in l$, $a \in l_1 ++ l_2 \leftrightarrow a \in l_1 \lor a \in l_2$, and $b \in \mathtt{map}\,f\,l \leftrightarrow \exists\,a, a \in l \land f\,a = b$;
3. `Pairwise R (a :: l)` $\leftrightarrow (\forall a' \in l, R\,a\,a') \land$ `Pairwise R l`, `Pairwise R (l₁ ++ l₂)` $\leftrightarrow$ `Pairwise R l₁` $\land$ `Pairwise R l₂` $\land\ \forall a \in l_1, \forall b \in l_2, R\,a\,b$, and `Pairwise R (map f l)` $\leftrightarrow$ `Pairwise (fun a b ↦ R (f a) (f b)) l`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Rewriting uses the [equality laws](#type-theory-lemma-equality-laws), and the steps with $\lor$, $\land$ and $\exists$ use only the constructors and recursors of {term}`disjunction <Disjunction in Lean>`, {term}`conjunction <Conjunction in Lean>` and the {term}`existential quantifier <Existential quantifier in Lean>`.

*Part 1*, by induction on $l_1$, or on $l$ for `map_map`, with {term}`append <List append in Lean>`, {term}`map <List map in Lean>` and the {term}`right fold <List right fold in Lean>`. For `[]`, both sides of each equation compute to the same list: `map f ([] ++ l₂) ≡ map f l₂ ≡ [] ++ map f l₂`, `map g (map f []) ≡ [] ≡ map (g ∘ f) []`, and `foldr h c ([] ++ l₂) ≡ foldr h c l₂ ≡ foldr h (foldr h c l₂) []`. For `a :: l₁`, each side computes one step to a term with `f a`, `g (f a)` or `h a` in front of the same expression for $l_1$, and the induction hypothesis finishes it. For example, `foldr h c ((a :: l₁) ++ l₂) ≡ h a (foldr h c (l₁ ++ l₂))`, which equals `h a (foldr h (foldr h c l₂) l₁) ≡ foldr h (foldr h c l₂) (a :: l₁)` by the hypothesis.

*Part 2.* A proof of $a \in b :: l$ is built by one of the two constructors of {term}`list membership <List membership in Lean>`, so by its recursor it is `head`, which happens exactly when $a$ is $b$, or `tail` applied to a proof of $a \in l$. That gives `mem_cons`, and the constructors give the converse. No constructor builds a proof of $a \in$ `[]`, so $a \in$ `[]` is {term}`False <False in Lean>`. Then `mem_append` and `mem_map` follow by induction on $l_1$ and $l$, rewriting $a \in (b :: l_1) ++ l_2 \equiv a \in b :: (l_1 ++ l_2)$ with `mem_cons` and the induction hypothesis, and likewise for `map`.

*Part 3.* `pairwise_cons` is the recursor of `Pairwise` ({term}`pairwise relation <List pairwise relation in Lean>`), since `cons` is the only constructor for a nonempty list, and the constructor gives the converse. `pairwise_append` and `pairwise_map` follow by induction on $l_1$ and $l$, rewriting with `pairwise_cons`, the induction hypothesis, and `mem_append` or `mem_map` from part 2 for the conditions on the head.
:::
::::

## Permutations (Lean core)

Two lists that differ only in the order of their entries are permutations of each other. The relation is an inductive family, so a proof that $l_1 \sim l_2$ records the swaps that turn $l_1$ into $l_2$.

(type-theory-def-list-permutation)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-list permutation in lean
```
:::
::::

The proposition $l_1 \sim l_2$ says that $l_2$ has the entries of $l_1$, each as often, in some order. The constructor `trans` makes permutation transitive. It is also reflexive and symmetric, so it is an equivalence relation, and the lists up to permutation form a {term}`quotient <Quotient in Lean>`, the multisets of the [next page](#page-type-theory-finite-sets-and-sums).

(type-theory-theorem-permutation-equivalence)=
::::{prf:theorem} Perm.refl, Perm.symm, Perm.eqv {topics}`List permutation in Lean; is an equivalence relation`
:enumerated: false

For all lists $l, l_1, l_2$: $l \sim l$, and $l_1 \sim l_2$ implies $l_2 \sim l_1$. So {term}`permutation <List permutation in Lean>` is an equivalence relation (`Perm.eqv`).

:::{prf:proof}
:enumerated: false
:class: dropdown

*Reflexivity*, by induction on $l$ ({term}`list <List in Lean>`): `[] ~ []` is the constructor `nil`, and if $l \sim l$, then `a :: l ~ a :: l` by `cons a`.

*Symmetry*, by the recursor of {term}`permutation <List permutation in Lean>` on the proof of $l_1 \sim l_2$, with the claim $l_2 \sim l_1$. For `nil`, `[] ~ []` is `nil`. For `cons x`, the hypothesis $l_2 \sim l_1$ gives `x :: l₂ ~ x :: l₁` by `cons x`. For `swap x y l`, which proves `y :: x :: l ~ x :: y :: l`, the reverse `x :: y :: l ~ y :: x :: l` is `swap y x l`. For `trans`, the hypotheses $l_2 \sim l_1$ and $l_3 \sim l_2$ give $l_3 \sim l_1$ by `trans`.

Transitivity is the constructor `trans`, so the three laws of an equivalence relation hold.
:::
::::

(type-theory-def-list-permutation-setoid)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-list permutation setoid in lean
```

The proof `Perm.eqv` is [Perm.eqv](#type-theory-theorem-permutation-equivalence).
:::
::::

Permutations keep membership, length, mapping, appending and the absence of duplicates. These facts are what lets Mathlib lift the list operations to multisets.

(type-theory-lemma-permutation-laws)=
::::{prf:lemma} Perm.mem_iff, Perm.length_eq, Perm.map, Perm.append {topics}`List permutation in Lean; laws`
:enumerated: false

For all lists with $l_1 \sim l_2$ and $t_1 \sim t_2$, every $a$ and every function $f$: $a \in l_1 \leftrightarrow a \in l_2$; `length l₁ = length l₂` ({term}`length <List length in Lean>`); `map f l₁ ~ map f l₂`; and `l₁ ++ t₁ ~ l₂ ++ t₂`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Each part is proved by induction on the proof of $l_1 \sim l_2$, with the recursor of {term}`permutation <List permutation in Lean>`, except where noted. In each induction the `trans` case joins the two induction hypotheses, with the transitivity of $\leftrightarrow$ or with `trans`.

*`mem_iff`.* For `nil` the two lists are equal. For `cons x`, `mem_cons` from [the list lemmas](#type-theory-lemma-list-laws) turns $a \in x :: l_1$ into $a = x \lor a \in l_1$, and the hypothesis turns that into $a = x \lor a \in l_2$. For `swap x y l`, both sides become $a = y \lor a = x \lor a \in l$ and $a = x \lor a = y \lor a \in l$, which are equivalent by reordering the {term}`disjunction <Disjunction in Lean>` (`or_left_comm`).

*`length_eq`.* For `nil`, both lengths are $0$. For `cons x`, both sides add $1$ to the lengths of $l_1$ and $l_2$, which are equal by the hypothesis. For `swap x y l`, both lists have length `length l + 1 + 1`. Rewriting uses the [equality laws](#type-theory-lemma-equality-laws).

*`map`.* Lean core proves the same fact for `filterMap`, of which `map` is a case, and the steps are these. For `nil`, `map f []` is `[]`. For `cons x`, `map f (x :: l₁) ≡ f x :: map f l₁`, a permutation of `f x :: map f l₂` by `cons (f x)` and the hypothesis. For `swap x y l`, `map f (y :: x :: l) ≡ f y :: f x :: map f l`, a permutation of `f x :: f y :: map f l` by `swap`.

*`append`.* First, $l_1 \sim l_2$ implies `l₁ ++ t ~ l₂ ++ t` (`Perm.append_right`), by induction on the permutation: each constructor gives the same constructor on the longer lists, since `(x :: l) ++ t ≡ x :: (l ++ t)`. Second, $t_1 \sim t_2$ implies `l ++ t₁ ~ l ++ t₂` (`Perm.append_left`), by induction on $l$ with `cons`. Then `l₁ ++ t₁ ~ l₂ ++ t₁ ~ l₂ ++ t₂`, joined by `trans`.
:::
::::

(type-theory-lemma-permutation-inversion)=
::::{prf:lemma} List.perm_middle, List.Perm.cons_inv
:enumerated: false

For all lists $s, t, l_1, l_2$ and every $a$ ({term}`list permutation <List permutation in Lean>`): `s ++ a :: t ~ a :: (s ++ t)`, and `a :: l₁ ~ a :: l₂` implies $l_1 \sim l_2$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*`perm_middle`*, by induction on $s$, with {term}`append <List append in Lean>` and the constructors of {term}`permutation <List permutation in Lean>`. For `[]`, both sides are `a :: t`, and [Perm.refl](#type-theory-theorem-permutation-equivalence) applies. For `b :: s`, the left side is `b :: (s ++ a :: t)`, which is a permutation of `b :: a :: (s ++ t)` by `cons b` and the induction hypothesis, and that is a permutation of `a :: b :: (s ++ t)` by `swap`. `trans` joins the two steps.

*`cons_inv`*, which cancels a common head. Lean core proves the more general `perm_inv_core`: `l₁ ++ a :: r₁ ~ l₂ ++ a :: r₂` implies `l₁ ++ r₁ ~ l₂ ++ r₂`, by induction on the proof of the permutation, for every way of finding $a$ in the two lists. In the `cons x` case, if the $a$ being removed is the common head $x$ in both lists, the tails are the two lists without it. If it is the head in one list only, the claim is the permutation of the tails followed or preceded by `perm_middle`, which moves an entry to the front. Otherwise the head stays, and `cons` applied to the induction hypothesis gives the claim. The `swap` case is the same with two heads, and uses `swap` and `perm_middle` in the same way. In the `trans` case, the $a$ in the first list is also in the middle list, by [Perm.mem_iff](#type-theory-lemma-permutation-laws), so the middle list is `s ++ a :: t` for some lists $s$ and $t$ (`append_of_mem`, by induction on the proof of membership), and `trans` joins the two induction hypotheses. `cons_inv` is the case with $l_1$ and $l_2$ both `[]`.
:::
::::

(type-theory-lemma-permutation-preserves-no-duplicates)=
::::{prf:lemma} Perm.nodup_iff
:enumerated: false

For all lists with $l_1 \sim l_2$, `Nodup l₁` $\leftrightarrow$ `Nodup l₂` ({term}`list without duplicates <List without duplicates in Lean>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Lean core proves it for `Pairwise R` with every symmetric relation $R$ (`Perm.pairwise_iff`), here $R := (\cdot \ne \cdot)$, which is symmetric by part 1 of the [equality laws](#type-theory-lemma-equality-laws). By [Perm.symm](#type-theory-theorem-permutation-equivalence) one direction suffices: `Pairwise R l₁` and $l_1 \sim l_2$ imply `Pairwise R l₂`. This goes by induction on the proof of `Pairwise R l₁` ({term}`list without duplicates <List without duplicates in Lean>`), for every $l_2$. If $l_1$ is `[]`, then $l_2$ is `[]` (`Perm.nil_eq`, by [Perm.mem_iff](#type-theory-lemma-permutation-laws): an entry of $l_2$ would be an entry of `[]`), and `nil` applies. If $l_1$ is `a :: l`, then $a \in l_2$ by Perm.mem_iff, so $l_2$ is `s ++ a :: t` for some lists $s$ and $t$ (`append_of_mem`, by induction on the proof of membership). Since `s ++ a :: t ~ a :: (s ++ t)` by [perm_middle](#type-theory-lemma-permutation-inversion), `trans` gives `a :: l ~ a :: (s ++ t)`, so `l ~ s ++ t` by [cons_inv](#type-theory-lemma-permutation-inversion), and the induction hypothesis gives `Pairwise R (s ++ t)`. Every $b \in s ++ t$ is in $l$, by Perm.mem_iff, so $R\,a\,b$. Then `pairwise_cons` and `pairwise_append` from [the list lemmas](#type-theory-lemma-list-laws), with the symmetry of $R$, give `Pairwise R (s ++ a :: t)` (`pairwise_middle`).
:::
::::

Two lists without duplicates that have the same entries differ only in their order. This is what makes a sum along a listing of a finite set independent of the listing, on the [next page](#page-type-theory-finite-sets-and-sums).

(type-theory-lemma-permutation-of-same-members)=
::::{prf:lemma} List.perm_ext_iff_of_nodup {topics}`List without duplicates in Lean; with the same elements`
:enumerated: false

For all {term}`lists without duplicates <List without duplicates in Lean>` $l_1$ and $l_2$: if $a \in l_1 \leftrightarrow a \in l_2$ for every $a$ ({term}`list membership <List membership in Lean>`), then $l_1 \sim l_2$ ({term}`permutation <List permutation in Lean>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Lean core proves the equivalence of the two; we need this direction. The proof is by induction on $l_1$, for every $l_2$, with [the list lemmas](#type-theory-lemma-list-laws) for membership and duplicates, and rewriting with the [equality laws](#type-theory-lemma-equality-laws).

If $l_1$ is `[]`, then $l_2$ has no entries, so it is `[]`, since `b :: t` has the entry $b$ (`mem_cons`), and `nil` proves `[] ~ []`.

If $l_1$ is `a :: l`, then $a \in l_2$, so $l_2$ is `s ++ a :: t` for some lists $s$ and $t$ (`append_of_mem`, by induction on the proof of membership). By `pairwise_cons` and `pairwise_append`, $l$ has no duplicates and $a \notin l$, and `s ++ t` has no duplicates and $a$ is not an entry of $s$ or of $t$. So $l$ and `s ++ t` have the same entries: an entry of either is an entry of `a :: l`, equivalently of `s ++ a :: t`, other than $a$ (`mem_cons`, `mem_append`). The induction hypothesis gives `l ~ s ++ t`, so `a :: l ~ a :: (s ++ t)` by `cons a`. By [perm_middle](#type-theory-lemma-permutation-inversion) and [Perm.symm](#type-theory-theorem-permutation-equivalence), `a :: (s ++ t) ~ s ++ a :: t`, and `trans` joins the two.
:::
::::

## Folding in any order (Mathlib)

Folding $f$ over a list applies $f$ to the entries one at a time, from the right. If the order of two consecutive applications never matters, the order of the entries does not matter either.

(type-theory-def-left-commutative-function)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-left-commutative function in lean
```
:::
::::

(type-theory-lemma-permutation-fold)=
::::{prf:lemma} List.Perm.foldr_eq {topics}`List right fold in Lean; in every order`
:enumerated: false

For every {term}`left-commutative function <Left-commutative function in Lean>` $f : \alpha \to \beta \to \beta$, all lists $l_1 \sim l_2$ and every $b : \beta$, `foldr f b l₁ = foldr f b l₂`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib argues by induction on the proof of $l_1 \sim l_2$ ({term}`permutation <List permutation in Lean>`), for every $b$, with `Perm.recOnSwap'`, a form of the recursor whose `swap` case allows different tails. With the recursor itself the cases are these, computing with `foldr` ({term}`right fold <List right fold in Lean>`) and rewriting with the [equality laws](#type-theory-lemma-equality-laws).

- `nil`: both sides are `foldr f b []`.
- `cons x`: `foldr f b (x :: l₁) ≡ f x (foldr f b l₁)`, which equals `f x (foldr f b l₂) ≡ foldr f b (x :: l₂)` by the induction hypothesis.
- `swap x y l`: with $c :=$ `foldr f b l`, the two sides are $f\,y\,(f\,x\,c)$ and $f\,x\,(f\,y\,c)$, which are equal because $f$ is left-commutative.
- `trans`: the two induction hypotheses, joined by part 2 of the equality laws.
:::
::::
