---
title: "Lists and permutations"
---

A finite sum adds up the entries of a list, and Mathlib makes the sum independent of the order of the entries by passing to lists up to permutation. This page gives the lists themselves and the permutations between them, from Lean's core library, and ends with Mathlib's lemma that folding a left-commutative function over a list does not depend on the order. The [next page](finsets.md) builds multisets, finite sets and sums on top of these.

## Lists (Lean core)

A list is an inductive type, like the [natural numbers](#def-nat), with one more piece of data in each step: `cons` puts an entry in front of a list.

(def-list)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-list)
:::
::::

(def-listops)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-list operations
```
:::
::::

(def-listmem)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-list membership
```
:::
::::

(def-nodup)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-list without duplicates
```
:::
::::

The facts below say how these operations interact. Each is proved by induction on a list, that is, by its recursor `List.rec`: a claim about every list holds if it holds for `[]` and if it holds for `a :: l` whenever it holds for `l`.

(lem-listlaws)=
::::{prf:lemma} List.map_append, List.map_map, List.foldr_append, List.mem_cons, List.mem_append, List.mem_map, List.pairwise_cons, List.pairwise_append, List.pairwise_map
:enumerated: false

For all lists $l, l_1, l_2$, all functions $f$ and $g$, all $a$ and $b$, and every relation $R$:

1. `map f (l₁ ++ l₂) = map f l₁ ++ map f l₂`, `map g (map f l) = map (g ∘ f) l`, and `foldr h c (l₁ ++ l₂) = foldr h (foldr h c l₂) l₁`;
2. $a \in b :: l \leftrightarrow a = b \lor a \in l$, $a \in l_1 ++ l_2 \leftrightarrow a \in l_1 \lor a \in l_2$, and $b \in \mathtt{map}\,f\,l \leftrightarrow \exists\,a, a \in l \land f\,a = b$;
3. `Pairwise R (a :: l)` $\leftrightarrow (\forall a' \in l, R\,a\,a') \land$ `Pairwise R l`, `Pairwise R (l₁ ++ l₂)` $\leftrightarrow$ `Pairwise R l₁` $\land$ `Pairwise R l₂` $\land\ \forall a \in l_1, \forall b \in l_2, R\,a\,b$, and `Pairwise R (map f l)` $\leftrightarrow$ `Pairwise (fun a b ↦ R (f a) (f b)) l`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Rewriting uses the [equality laws](#lem-eq), and the steps with $\lor$, $\land$ and $\exists$ use only the constructors and recursors of {term}`disjunction`, {term}`conjunction` and the {term}`existential quantifier <Existential quantifier>`.

*Part 1*, by induction on $l_1$, or on $l$ for `map_map`, with the {term}`list operations`. For `[]`, both sides of each equation compute to the same list: `map f ([] ++ l₂) ≡ map f l₂ ≡ [] ++ map f l₂`, `map g (map f []) ≡ [] ≡ map (g ∘ f) []`, and `foldr h c ([] ++ l₂) ≡ foldr h c l₂ ≡ foldr h (foldr h c l₂) []`. For `a :: l₁`, each side computes one step to a term with `f a`, `g (f a)` or `h a` in front of the same expression for $l_1$, and the induction hypothesis finishes it. For example, `foldr h c ((a :: l₁) ++ l₂) ≡ h a (foldr h c (l₁ ++ l₂))`, which equals `h a (foldr h (foldr h c l₂) l₁) ≡ foldr h (foldr h c l₂) (a :: l₁)` by the hypothesis.

*Part 2.* A proof of $a \in b :: l$ is built by one of the two constructors of {term}`list membership`, so by its recursor it is `head`, which happens exactly when $a$ is $b$, or `tail` applied to a proof of $a \in l$. That gives `mem_cons`, and the constructors give the converse. No constructor builds a proof of $a \in$ `[]`, so $a \in$ `[]` is {term}`False`. Then `mem_append` and `mem_map` follow by induction on $l_1$ and $l$, rewriting $a \in (b :: l_1) ++ l_2 \equiv a \in b :: (l_1 ++ l_2)$ with `mem_cons` and the induction hypothesis, and likewise for `map`.

*Part 3.* `pairwise_cons` is the recursor of `Pairwise` ({term}`list without duplicates`), since `cons` is the only constructor for a nonempty list, and the constructor gives the converse. `pairwise_append` and `pairwise_map` follow by induction on $l_1$ and $l$, rewriting with `pairwise_cons`, the induction hypothesis, and `mem_append` or `mem_map` from part 2 for the conditions on the head.
:::
::::

## Permutations (Lean core)

Two lists that differ only in the order of their entries are permutations of each other. The relation is an inductive family, so a proof that $l_1 \sim l_2$ records the swaps that turn $l_1$ into $l_2$.

(def-perm)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-list permutation
```
:::
::::

The constructor `trans` makes permutation transitive. It is also reflexive and symmetric, so it is an equivalence relation, and the lists up to permutation form a {term}`quotient <Quotient in Lean>`, the multisets of the [next page](finsets.md).

(thm-permeqv)=
::::{prf:theorem} Perm.refl, Perm.symm, Perm.eqv
:enumerated: false

For all lists $l, l_1, l_2$: $l \sim l$, and $l_1 \sim l_2$ implies $l_2 \sim l_1$. So {term}`permutation <List permutation>` is an equivalence relation (`Perm.eqv`), and Lean core's instance `List.isSetoid α := ⟨Perm, Perm.eqv α⟩` is a {term}`setoid <Setoid>`.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Reflexivity*, by induction on $l$ ({term}`list <List>`): `[] ~ []` is the constructor `nil`, and if $l \sim l$, then `a :: l ~ a :: l` by `cons a`.

*Symmetry*, by the recursor of {term}`permutation <List permutation>` on the proof of $l_1 \sim l_2$, with the claim $l_2 \sim l_1$. For `nil`, `[] ~ []` is `nil`. For `cons x`, the hypothesis $l_2 \sim l_1$ gives `x :: l₂ ~ x :: l₁` by `cons x`. For `swap x y l`, which proves `y :: x :: l ~ x :: y :: l`, the reverse `x :: y :: l ~ y :: x :: l` is `swap y x l`. For `trans`, the hypotheses $l_2 \sim l_1$ and $l_3 \sim l_2$ give $l_3 \sim l_1$ by `trans`.

Transitivity is the constructor `trans`, so the three laws of an equivalence relation hold.
:::
::::

Permutations keep membership, mapping, appending and the absence of duplicates. These facts are what lets Mathlib lift the list operations to multisets.

(lem-perm)=
::::{prf:lemma} Perm.mem_iff, Perm.map, Perm.append
:enumerated: false

For all lists with $l_1 \sim l_2$ and $t_1 \sim t_2$, every $a$ and every function $f$: $a \in l_1 \leftrightarrow a \in l_2$; `map f l₁ ~ map f l₂`; and `l₁ ++ t₁ ~ l₂ ++ t₂`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Each part is proved by induction on the proof of $l_1 \sim l_2$, with the recursor of {term}`permutation <List permutation>`, except where noted. In each induction the `trans` case joins the two induction hypotheses, with the transitivity of $\leftrightarrow$ or with `trans`.

*`mem_iff`.* For `nil` the two lists are equal. For `cons x`, `mem_cons` from [the list lemmas](#lem-listlaws) turns $a \in x :: l_1$ into $a = x \lor a \in l_1$, and the hypothesis turns that into $a = x \lor a \in l_2$. For `swap x y l`, both sides become $a = y \lor a = x \lor a \in l$ and $a = x \lor a = y \lor a \in l$, which are equivalent by reordering the {term}`disjunction` (`or_left_comm`).

*`map`.* Lean core proves the same fact for `filterMap`, of which `map` is a case, and the steps are these. For `nil`, `map f []` is `[]`. For `cons x`, `map f (x :: l₁) ≡ f x :: map f l₁`, a permutation of `f x :: map f l₂` by `cons (f x)` and the hypothesis. For `swap x y l`, `map f (y :: x :: l) ≡ f y :: f x :: map f l`, a permutation of `f x :: f y :: map f l` by `swap`.

*`append`.* First, $l_1 \sim l_2$ implies `l₁ ++ t ~ l₂ ++ t` (`Perm.append_right`), by induction on the permutation: each constructor gives the same constructor on the longer lists, since `(x :: l) ++ t ≡ x :: (l ++ t)`. Second, $t_1 \sim t_2$ implies `l ++ t₁ ~ l ++ t₂` (`Perm.append_left`), by induction on $l$ with `cons`. Then `l₁ ++ t₁ ~ l₂ ++ t₁ ~ l₂ ++ t₂`, joined by `trans`.
:::
::::

(lem-perminv)=
::::{prf:lemma} List.perm_middle, List.Perm.cons_inv
:enumerated: false

For all lists $s, t, l_1, l_2$ and every $a$ ({term}`list permutation`): `s ++ a :: t ~ a :: (s ++ t)`, and `a :: l₁ ~ a :: l₂` implies $l_1 \sim l_2$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*`perm_middle`*, by induction on $s$, with the {term}`list operations` and the constructors of {term}`permutation <List permutation>`. For `[]`, both sides are `a :: t`, and [Perm.refl](#thm-permeqv) applies. For `b :: s`, the left side is `b :: (s ++ a :: t)`, which is a permutation of `b :: a :: (s ++ t)` by `cons b` and the induction hypothesis, and that is a permutation of `a :: b :: (s ++ t)` by `swap`. `trans` joins the two steps.

*`cons_inv`*, which cancels a common head. Lean core proves the more general `perm_inv_core`: `l₁ ++ a :: r₁ ~ l₂ ++ a :: r₂` implies `l₁ ++ r₁ ~ l₂ ++ r₂`, by induction on the proof of the permutation, for every way of finding $a$ in the two lists. In the `cons x` case, if the $a$ being removed is the common head $x$ in both lists, the tails are the two lists without it. If it is the head in one list only, the claim is the permutation of the tails followed or preceded by `perm_middle`, which moves an entry to the front. Otherwise the head stays, and `cons` applied to the induction hypothesis gives the claim. The `swap` case is the same with two heads, and uses `swap` and `perm_middle` in the same way. In the `trans` case, the $a$ in the first list is also in the middle list, by [Perm.mem_iff](#lem-perm), so the middle list is `s ++ a :: t` for some lists $s$ and $t$ (`append_of_mem`, by induction on the proof of membership), and `trans` joins the two induction hypotheses. `cons_inv` is the case with $l_1$ and $l_2$ both `[]`.
:::
::::

(lem-permnodup)=
::::{prf:lemma} Perm.nodup_iff
:enumerated: false

For all lists with $l_1 \sim l_2$, `Nodup l₁` $\leftrightarrow$ `Nodup l₂` ({term}`list without duplicates`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Lean core proves it for `Pairwise R` with every symmetric relation $R$ (`Perm.pairwise_iff`), here $R := (\cdot \ne \cdot)$, which is symmetric by part 1 of the [equality laws](#lem-eq). By [Perm.symm](#thm-permeqv) one direction suffices: `Pairwise R l₁` and $l_1 \sim l_2$ imply `Pairwise R l₂`. This goes by induction on the proof of `Pairwise R l₁` ({term}`list without duplicates`), for every $l_2$. If $l_1$ is `[]`, then $l_2$ is `[]` (`Perm.nil_eq`, by [Perm.mem_iff](#lem-perm): an entry of $l_2$ would be an entry of `[]`), and `nil` applies. If $l_1$ is `a :: l`, then $a \in l_2$ by Perm.mem_iff, so $l_2$ is `s ++ a :: t` for some lists $s$ and $t$ (`append_of_mem`, by induction on the proof of membership). Since `s ++ a :: t ~ a :: (s ++ t)` by [perm_middle](#lem-perminv), `trans` gives `a :: l ~ a :: (s ++ t)`, so `l ~ s ++ t` by [cons_inv](#lem-perminv), and the induction hypothesis gives `Pairwise R (s ++ t)`. Every $b \in s ++ t$ is in $l$, by Perm.mem_iff, so $R\,a\,b$. Then `pairwise_cons` and `pairwise_append` from [the list lemmas](#lem-listlaws), with the symmetry of $R$, give `Pairwise R (s ++ a :: t)` (`pairwise_middle`).
:::
::::

## Folding in any order (Mathlib)

Folding $f$ over a list applies $f$ to the entries one at a time, from the right. If the order of two consecutive applications never matters, the order of the entries does not matter either.

(def-leftcomm)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-left-commutative function
```
:::
::::

(lem-permfoldr)=
::::{prf:lemma} List.Perm.foldr_eq
:enumerated: false

For every {term}`left-commutative function` $f : \alpha \to \beta \to \beta$, all lists $l_1 \sim l_2$ and every $b : \beta$, `foldr f b l₁ = foldr f b l₂`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib argues by induction on the proof of $l_1 \sim l_2$ ({term}`permutation <List permutation>`), for every $b$, with `Perm.recOnSwap'`, a form of the recursor whose `swap` case allows different tails. With the recursor itself the cases are these, computing with `foldr` ({term}`list operations`) and rewriting with the [equality laws](#lem-eq).

- `nil`: both sides are `foldr f b []`.
- `cons x`: `foldr f b (x :: l₁) ≡ f x (foldr f b l₁)`, which equals `f x (foldr f b l₂) ≡ foldr f b (x :: l₂)` by the induction hypothesis.
- `swap x y l`: with $c :=$ `foldr f b l`, the two sides are $f\,y\,(f\,x\,c)$ and $f\,x\,(f\,y\,c)$, which are equal because $f$ is left-commutative.
- `trans`: the two induction hypotheses, joined by part 2 of the equality laws.
:::
::::
