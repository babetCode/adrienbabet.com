---
title: "Multisets, finite sets and sums"
subtitle: Mathlib's multisets, finite sets, finite types and finite sums, and their laws
label: page-type-theory-finite-sets-and-sums
# subject: Type theory
description: "Mathlib's multisets, lists up to the order of their entries, and the finite sets, finite types and sums built on them: a sum along any listing of a finite type is Mathlib's sum, sums obey the laws of finite sums, a sum over a sum type splits in two, and a sum with one nonzero term is that term."
---

Mathlib's finite sums are sums over finite sets, and a finite set is a list without duplicates, up to the order of its entries. This page builds them in three steps from the [lists and permutations](#page-type-theory-lists-and-permutations) of the previous page: multisets, the {term}`quotient <Quotient in Lean>` of lists by permutation; finite sets and finite types; and the sum of a function over a finite set, with the laws that matrix algebra uses. It ends with the finite type `α ⊕ β`, whose sums split into a sum over $\alpha$ and a sum over $\beta$. Block matrices are indexed by such types.

This page proves the items of the [interface](#page-foundations) about finite sums: [Finite sums are well defined](#interface-finite-sums-well-defined), [Finite disjoint unions](#interface-finite-disjoint-unions), [Laws of finite sums](#interface-finite-sum-laws), [Sums over a disjoint union](#interface-sums-over-disjoint-unions) and [Picking one term](#interface-picking-one-term). To keep the diagram to what those items need, two proofs take shorter routes than Mathlib's, and each says so where it happens. The theorem [Finset.sum_comm](#type-theory-theorem-finite-sum-laws), which swaps the order of a double sum, comes from `Multiset.sum_map_sum_map` instead of from sums over the product of two finite sets. The lemma [Fintype.sum_ite_eq](#type-theory-lemma-picking-one-term) is proved by induction on the list underneath a finite set instead of by `Finset.sum_eq_single`.

## Multisets (Mathlib)

A multiset is a list whose order is forgotten: two lists give the same multiset exactly when one is a permutation of the other. Mathlib makes this precise with a {term}`quotient <Quotient in Lean>`, as it does for the [Cauchy completion](#type-theory-def-cauchy-completion) that gives $\mathbb R$.

(type-theory-def-multiset)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-multiset in lean
```

The setoid is the [permutation setoid](#type-theory-def-list-permutation-setoid) of lists.
:::
::::

(type-theory-def-empty-multiset)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-empty multiset in lean
```
:::
::::

(type-theory-def-multiset-cons)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-multiset cons in lean
```

The proof `_` is [Quot.sound](#type-theory-axiom-quotient-soundness), applied to `cons a`, a constructor of {term}`permutation <List permutation in Lean>`.
:::
::::

Each operation on multisets is an operation on lists, together with a proof that permuting the entries does not change the result.

(type-theory-def-multiset-addition)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-multiset addition in lean
```

The proof `_` is [Quot.sound](#type-theory-axiom-quotient-soundness) applied to `Perm.append` in the [permutation lemmas](#type-theory-lemma-permutation-laws). By the kernel's computation rule for quotients, `↑l₁ + ↑l₂ ≡ ↑(l₁ ++ l₂)`.
:::
::::

(type-theory-def-multiset-map)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-multiset map in lean
```

The proof `_` is [Quot.sound](#type-theory-axiom-quotient-soundness) applied to `Perm.map` in the [permutation lemmas](#type-theory-lemma-permutation-laws), and `map f ↑l ≡ ↑(map f l)`.
:::
::::

(type-theory-def-multiset-membership)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-multiset membership in lean
```

The proof `_` is [propext](#type-theory-axiom-propositional-extensionality) applied to `Perm.mem_iff` in the [permutation lemmas](#type-theory-lemma-permutation-laws), and `a ∈ ↑l ≡ a ∈ l`.
:::
::::

(type-theory-def-multiset-without-duplicates)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-multiset without duplicates in lean
```

The proof `_` is [propext](#type-theory-axiom-propositional-extensionality) applied to [Perm.nodup_iff](#type-theory-lemma-permutation-preserves-no-duplicates), and `Nodup ↑l ≡ List.Nodup l`.
:::
::::

(type-theory-def-multiset-right-fold)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-multiset right fold in lean
```

The proof `_` is [List.Perm.foldr_eq](#type-theory-lemma-permutation-fold), and `foldr f b ↑l ≡ foldr f b l`.
:::
::::

The sum of a multiset folds addition over it, so it needs addition to be left-commutative.

(type-theory-lemma-addition-left-commutative)=
::::{prf:lemma} Addition is left-commutative {topics}`Left-commutative function in Lean; addition`
:enumerated: false

In a {term}`commutative ring <Commutative ring in Lean>` $\alpha$, addition $(a, b) \mapsto a + b$ is a {term}`left-commutative function <Left-commutative function in Lean>`: $a_1 + (a_2 + b) = a_2 + (a_1 + b)$ for all $a_1, a_2, b : \alpha$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By associativity and commutativity of $+$, laws of the commutative ring, $a_1 + (a_2 + b) = (a_1 + a_2) + b = (a_2 + a_1) + b = a_2 + (a_1 + b)$, rewriting with the [equality laws](#type-theory-lemma-equality-laws). Mathlib's instance of `LeftCommutative` for $+$ is this proof, `add_left_comm`.
:::
::::

(type-theory-def-multiset-sum)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-multiset sum in lean
```

The fold applies because addition is left-commutative, by [addition is left-commutative](#type-theory-lemma-addition-left-commutative). So the sum of `↑[a₁, a₂, a₃]` is $a_1 + (a_2 + (a_3 + 0))$. Mathlib defines the sum for every additive commutative monoid; a commutative ring is the case this chapter needs.
:::
::::

Every multiset is `↑l` for some list $l$, by `Quot.ind`, so a fact about all multisets can be proved by induction on the list underneath. Mathlib packages this as `Multiset.induction_on`, below.

(type-theory-lemma-multiset-induction)=
::::{prf:lemma} Multiset.induction_on, Multiset.map_cons, Multiset.sum_cons, Multiset.map_add, Multiset.map_map, Multiset.sum_add {topics}`Multiset in Lean; laws`
:enumerated: false

For every property $p$ of {term}`multisets <Multiset in Lean>`: if $p\,0$ holds, and $p\,s$ implies $p\,(a ::_m s)$ for all $a$ and $s$, then $p\,s$ holds for every $s$. For all multisets $s$ and $t$, every $a$, and all functions $f$ and $g$: `map f (a ::ₘ s) = f a ::ₘ map f s`, `(map f (s + t)) = map f s + map f t`, `map g (map f s) = map (g ∘ f) s`, and, for a {term}`commutative ring <Commutative ring in Lean>`, `(a ::ₘ s).sum = a + s.sum` and `(s + t).sum = s.sum + t.sum`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Each part starts with `Quot.ind`, or `Quotient.inductionOn₂` for two multisets, which is `Quot.ind` twice: a property that holds of `↑l` for every list $l$ holds of every multiset. It then computes with the {term}`empty multiset <Empty multiset in Lean>`, {term}`cons <Multiset cons in Lean>`, {term}`addition <Multiset addition in Lean>`, {term}`map <Multiset map in Lean>` and {term}`sum <Multiset sum in Lean>` of multisets and the {term}`append <List append in Lean>`, {term}`map <List map in Lean>` and {term}`right fold <List right fold in Lean>` of lists, using the kernel's computation rule `Quot.liftOn ↑l f _ ≡ f l`, and rewrites with the [equality laws](#type-theory-lemma-equality-laws).

*`induction_on`.* It suffices that $p\,{\uparrow}l$ holds for every list $l$, which we prove by induction on $l$. For `[]`, ${\uparrow}[\,] \equiv 0$. For `a :: l`, ${\uparrow}(a :: l) \equiv a ::_m {\uparrow}l$, so $p\,{\uparrow}l$ gives $p\,{\uparrow}(a :: l)$.

*`map_cons` and `sum_cons`* hold by computation: `map f (a ::ₘ ↑l) ≡ ↑(f a :: map f l) ≡ f a ::ₘ map f ↑l`, and `(a ::ₘ ↑l).sum ≡ foldr (· + ·) 0 (a :: l) ≡ a + foldr (· + ·) 0 l ≡ a + (↑l).sum`.

*`map_add` and `map_map`.* `map f (↑l₁ + ↑l₂) ≡ ↑(map f (l₁ ++ l₂))` and `map g (map f ↑l) ≡ ↑(map g (map f l))`, and [List.map_append and List.map_map](#type-theory-lemma-list-laws) rewrite these to the right sides.

*`sum_add`.* `(↑l₁ + ↑l₂).sum ≡ foldr (· + ·) 0 (l₁ ++ l₂)`, which is `foldr (· + ·) (foldr (· + ·) 0 l₂) l₁` by [List.foldr_append](#type-theory-lemma-list-laws). By induction on $l_1$, `foldr (· + ·) c l₁ = foldr (· + ·) 0 l₁ + c` for every $c$: for `[]` this is $c = 0 + c$, and for `a :: l₁` it is $a + (x + c) = (a + x) + c$, by associativity of $+$, a law of the {term}`commutative ring <Commutative ring in Lean>`. With $c :=$ `(↑l₂).sum` this is the claim.
:::
::::

The sum of a multiset behaves as a sum should: it splits over $+$, it commutes with negation and with multiplication by a constant, and a double sum can be taken in either order.

(type-theory-theorem-multiset-sum-laws)=
::::{prf:theorem} Multiset.sum_map_add, Multiset.sum_map_neg, Multiset.sum_map_mul_left, Multiset.sum_map_mul_right, Multiset.sum_map_zero, Multiset.sum_map_sum_map {topics}`Multiset sum in Lean; laws`
:enumerated: false

For a {term}`commutative ring <Commutative ring in Lean>` $\alpha$, all {term}`multisets <Multiset in Lean>` $s$ and $t$, all functions $f$ and $g$ to $\alpha$ and every $a : \alpha$, with $\Sigma\,u$ for the {term}`multiset sum <Multiset sum in Lean>` `u.sum`:

1. $\Sigma\,\mathtt{map}\,(i \mapsto f\,i + g\,i)\,s = \Sigma\,\mathtt{map}\,f\,s + \Sigma\,\mathtt{map}\,g\,s$ and $\Sigma\,\mathtt{map}\,(i \mapsto -f\,i)\,s = -\Sigma\,\mathtt{map}\,f\,s$;
2. $\Sigma\,\mathtt{map}\,(i \mapsto a \cdot f\,i)\,s = a \cdot \Sigma\,\mathtt{map}\,f\,s$ and $\Sigma\,\mathtt{map}\,(i \mapsto f\,i \cdot a)\,s = (\Sigma\,\mathtt{map}\,f\,s) \cdot a$;
3. $\Sigma\,\mathtt{map}\,(i \mapsto 0)\,s = 0$;
4. for $f$ of two arguments, $\Sigma\,\mathtt{map}\,(i \mapsto \Sigma\,\mathtt{map}\,(j \mapsto f\,i\,j)\,t)\,s = \Sigma\,\mathtt{map}\,(j \mapsto \Sigma\,\mathtt{map}\,(i \mapsto f\,i\,j)\,s)\,t$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib proves parts 2 and 4 by `Multiset.induction_on`, and parts 1 and 3 from more general lemmas about multiset sums. The same induction proves all four, by [Multiset.induction_on](#type-theory-lemma-multiset-induction), with `map_cons` and `sum_cons` to take one step and the laws of the {term}`commutative ring <Commutative ring in Lean>` for the algebra. Rewriting uses the [equality laws](#type-theory-lemma-equality-laws).

*Parts 1 to 3.* For $s = 0$ every sum is $0$, and $0 + 0 = 0$, $-0 = 0$, $a \cdot 0 = 0$ and $0 \cdot a = 0$. For $s = b ::_m s'$, `map_cons` and `sum_cons` take the term at $b$ out of each sum, and the induction hypothesis handles the rest. It remains to check $(f\,b + g\,b) + (x + y) = (f\,b + x) + (g\,b + y)$, by associativity and commutativity of $+$; $-f\,b + -x = -(f\,b + x)$, which holds because $(f\,b + x) + (-f\,b + -x) = 0$ and additive inverses are unique; $a \cdot f\,b + a \cdot x = a \cdot (f\,b + x)$ and $f\,b \cdot a + x \cdot a = (f\,b + x) \cdot a$, by distributivity; and $0 + 0 = 0$.

*Part 4*, by induction on $s$. For $s = 0$, the left side is $0$, and the right side is $\Sigma\,\mathtt{map}\,(j \mapsto 0)\,t = 0$ by part 3. For $s = b ::_m s'$, the left side is $\Sigma\,\mathtt{map}\,(j \mapsto f\,b\,j)\,t$ plus the left side for $s'$. On the right side, each inner sum is $f\,b\,j + \Sigma\,\mathtt{map}\,(i \mapsto f\,i\,j)\,s'$ by `map_cons` and `sum_cons`, so part 1 splits the right side into $\Sigma\,\mathtt{map}\,(j \mapsto f\,b\,j)\,t$ plus the right side for $s'$. The induction hypothesis makes the two remaining terms equal.
:::
::::

## Finite sets, finite types and sums (Mathlib)

A finite set is a multiset without duplicates, and a type is finite when some finite set holds all of its elements. A sum over a finite set is the multiset sum of the values.

(type-theory-def-finite-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-finite set in lean
```
:::
::::

(type-theory-def-finite-type)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-finite type in lean
```
:::
::::

(type-theory-def-sum-over-finite-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-sum over a finite set in lean
```
:::
::::

The laws of sums over finite sets are the laws of multiset sums, applied to the multiset `s.val`.

(type-theory-theorem-finite-sum-laws)=
::::{prf:theorem} Finset.sum_add_distrib, Finset.sum_neg_distrib, Finset.sum_sub_distrib, Finset.mul_sum, Finset.sum_mul, Finset.sum_const_zero, Finset.sum_comm, Finset.sum_congr {topics}`Finite sum; laws`
:enumerated: false

For a {term}`commutative ring <Commutative ring in Lean>` $\alpha$, all {term}`finite sets <Finite set in Lean>` $s$ and $t$, all functions $f$ and $g$ to $\alpha$ and every $a : \alpha$ ({term}`sum over a finite set <Sum over a finite set in Lean>`):

1. $\sum_{i \in s} (f\,i + g\,i) = \sum_{i \in s} f\,i + \sum_{i \in s} g\,i$, $\sum_{i \in s} -f\,i = -\sum_{i \in s} f\,i$ and $\sum_{i \in s} (f\,i - g\,i) = \sum_{i \in s} f\,i - \sum_{i \in s} g\,i$;
2. $a \cdot \sum_{i \in s} f\,i = \sum_{i \in s} a \cdot f\,i$ and $(\sum_{i \in s} f\,i) \cdot a = \sum_{i \in s} f\,i \cdot a$;
3. $\sum_{i \in s} 0 = 0$;
4. $\sum_{i \in s} \sum_{j \in t} f\,i\,j = \sum_{j \in t} \sum_{i \in s} f\,i\,j$;
5. if $f\,i = g\,i$ for every $i \in s$, then $\sum_{i \in s} f\,i = \sum_{i \in s} g\,i$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By definition, $\sum_{i \in s} f\,i$ is `(map f s.val).sum`. So parts 1 to 4 are the [multiset sum laws](#type-theory-theorem-multiset-sum-laws) for the multisets `s.val` and `t.val`, except the law for $f\,i - g\,i$, which is the laws for $+$ and $-$ after rewriting $x - y = x + -y$, a law of the {term}`commutative ring <Commutative ring in Lean>`. Mathlib proves the laws of part 2 as cases of `map_sum`, for the additive maps $x \mapsto a \cdot x$ and $x \mapsto x \cdot a$, and part 4 through sums over the product of two finite sets (`Finset.sum_comm'`). For multisets, part 4 is `Multiset.sum_map_sum_map`, which gives the same statement directly.

*Part 5* (`Finset.sum_congr`). It suffices that `map f s.val = map g s.val` (`Multiset.map_congr`). By `Quot.ind`, `s.val` is `↑l` for a list $l$ whose entries are the elements of $s$, and `map f l = map g l` follows by induction on $l$: for `[]` both sides are `[]`, and for `b :: l` the heads agree because $b \in s$ by `mem_cons` in [the list lemmas](#type-theory-lemma-list-laws), and the tails agree by the induction hypothesis, since every entry of $l$ is an entry of `b :: l`.
:::
::::

The interface defines a finite sum by adding the values along a listing of the finite set. Mathlib's sum uses no listing, so the sum along every listing is Mathlib's sum, and two listings have the same length. This proves [Finite sums are well defined](#interface-finite-sums-well-defined).

(type-theory-theorem-sums-along-listings)=
::::{prf:theorem} Sums along a listing {topics}`Finite sum; is well defined`
:enumerated: false

Let $\alpha$ be a {term}`finite type <Finite type in Lean>`, $R$ a {term}`commutative ring <Commutative ring in Lean>` and $f : \alpha \to R$. Let $e$ be a function from the {term}`subtype <Subtype in Lean>` $\{k : \mathbb N \mathbin{/\!/} k < n\}$ to $\alpha$ that takes every element of $\alpha$ as its value at exactly one $k$, and let $s_0 := 0$ and $s_{k+1} := s_k + f\,(e\,k)$ for $k < n$, by recursion on $k$. Then $s_n = \sum_i f\,i$ ({term}`sum over a finite set <Sum over a finite set in Lean>`). If $e'$ from $\{k : \mathbb N \mathbin{/\!/} k < n'\}$ to $\alpha$ is another such function, then $n = n'$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Rewriting uses the [equality laws](#type-theory-lemma-equality-laws). Let $l_0 :=$ `[]` and $l_{k+1} := e\,k :: l_k$ for $k < n$, a {term}`list <List in Lean>` defined by recursion on $k$. By [induction](#type-theory-theorem-induction) on $k \le n$:

1. `length lₖ = k`, by the definition of the {term}`length <List length in Lean>`;
2. the entries of $l_k$ are the $e\,j$ with $j < k$, by `mem_cons` in [the list lemmas](#type-theory-lemma-list-laws);
3. $l_k$ has no duplicates ({term}`list without duplicates <List without duplicates in Lean>`): $e\,k$ differs from every $e\,j$ with $j < k$, since $e$ takes each value at only one index, so `pairwise_cons` applies;
4. $s_k$ is the {term}`multiset sum <Multiset sum in Lean>` `(map f ↑lₖ).sum` ({term}`multiset map <Multiset map in Lean>`). For $k = 0$ both are $0$. For $k + 1$, `map_cons` and `sum_cons` in [the multiset lemmas](#type-theory-lemma-multiset-induction) give `(map f ↑(e k :: lₖ)).sum` $= f\,(e\,k) + s_k$, which is $s_k + f\,(e\,k)$ by commutativity of $+$ in the commutative ring.

By `Quot.ind`, `univ.val` is `↑u` for a list $u$. The list $u$ has no duplicates, by the field `nodup` of the {term}`finite set <Finite set in Lean>` `univ`, and every element of $\alpha$ is an entry of $u$, by the field `complete` of the finite type. By step 2 at $k = n$, every element of $\alpha$ is an entry of $l_n$ too, since $e$ takes every element as a value. So [List.perm_ext_iff_of_nodup](#type-theory-lemma-permutation-of-same-members) gives $l_n \sim u$, and [Quot.sound](#type-theory-axiom-quotient-soundness) gives `↑lₙ = ↑u`, which is `univ.val`. By step 4, $s_n$ is `(map f univ.val).sum`, which is $\sum_i f\,i$ by definition.

For $e'$, the same construction gives a list $l'_{n'}$ with $l'_{n'} \sim u$. By [Perm.symm](#type-theory-theorem-permutation-equivalence) and `trans`, $l_n \sim l'_{n'}$, so by `Perm.length_eq` in the [permutation lemmas](#type-theory-lemma-permutation-laws) and step 1, $n$ = `length lₙ` = `length l′ₙ′` $= n'$.
:::
::::

## Sums over a sum type (Lean core and Mathlib)

A block matrix has its rows indexed by `n ⊕ o`: the rows of the upper blocks, then those of the lower blocks. The sum type is Lean core's, and Mathlib makes it a finite type when both sides are.

(type-theory-def-sum-type)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-sum type in lean
```
:::
::::

(type-theory-def-sum-elimination)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-sum elimination in lean
```

Mathlib writes `Sum.elim f g` as `f ⊕ᵥ g` when $f$ and $g$ are vectors.
:::
::::

As for the constructors of $\mathbb Z$, [ofNat and negSucc](#type-theory-lemma-integer-constructors-injective), the recursor shows that `inl` and `inr` never give the same element twice.

(type-theory-lemma-sum-type-injections)=
::::{prf:lemma} Sum.inl.inj, Sum.inr.inj, Sum.inl_ne_inr {topics}`Sum type in Lean; laws`
:enumerated: false

For all $a, a' : \alpha$ and $b, b' : \beta$: `inl a = inl a'` implies $a = a'$, `inr b = inr b'` implies $b = b'$, and `inl a ≠ inr b` ({term}`sum type <Sum type in Lean>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Lean derives these from the recursor of the {term}`sum type <Sum type in Lean>`. The function `Sum.elim (fun x ↦ x) (fun _ ↦ a)` ({term}`sum elimination <Sum elimination in Lean>`) sends `inl x` to $x$, so applying it to both sides of `inl a = inl a'` gives $a = a'$, by part 3 of the [equality laws](#type-theory-lemma-equality-laws). With `Sum.elim (fun _ ↦ b) (fun y ↦ y)` the same argument works for `inr`. For the last claim, let $P :=$ `Sum.elim (fun _ ↦ True) (fun _ ↦ False)`, a proposition for each element. `True.intro` proves `P (inl a)`, so if `inl a = inr b`, part 4 of the equality laws gives a proof of `P (inr b)`, which is {term}`False <False in Lean>`.
:::
::::

(type-theory-def-disjoint-sum-of-finite-sets)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-disjoint sum of finite sets in lean
```

The proof `_` is Mathlib's `Multiset.Nodup.disjSum`. By `Quot.ind`, `s.val` and `t.val` are `↑l₁` and `↑l₂`, and the multiset is `↑(map inl l₁ ++ map inr l₂)`. By [List.pairwise_append and List.pairwise_map](#type-theory-lemma-list-laws), that list has no duplicates when $l_1$ and $l_2$ have none, which `s.nodup` and `t.nodup` say, when `inl` and `inr` are injective, and when `inl a ≠ inr b` for all $a$ and $b$. These are the [injectivity lemmas](#type-theory-lemma-sum-type-injections).
:::
::::

(type-theory-def-sum-of-finite-types)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-sum of finite types in lean
```

The proof of `complete` uses `mem_append` and `mem_map` from [the list lemmas](#type-theory-lemma-list-laws): `inl a` is in the list because $a \in$ `univ` for $\alpha$, and likewise for `inr b`.
:::
::::

(type-theory-lemma-sums-over-sum-type)=
::::{prf:lemma} Fintype.sum_sum_type {topics}`Finite sum; over a disjoint union`
:enumerated: false

For {term}`finite types <Finite type in Lean>` $\alpha$ and $\beta$, a {term}`commutative ring <Commutative ring in Lean>` $M$ and every $f : \alpha \oplus \beta \to M$, $\sum_{x} f\,x = \sum_{a} f\,(\mathtt{inl}\,a) + \sum_{b} f\,(\mathtt{inr}\,b)$, with the {term}`sum of finite types <Sum of finite types in Lean>`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib proves it as `Finset.sum_disjSum` for `univ.disjSum univ`. By the definitions of the {term}`sum of finite types <Sum of finite types in Lean>` and the {term}`disjoint sum <Disjoint sum of finite sets in Lean>`, `univ.val` for `α ⊕ β` is `map inl u + map inr v`, where $u$ and $v$ are `univ.val` for $\alpha$ and $\beta$. So the left side is `(map f (map inl u + map inr v)).sum`. By `map_add` and `sum_add` in the [multiset lemmas](#type-theory-lemma-multiset-induction), it is `(map f (map inl u)).sum + (map f (map inr v)).sum`, and by `map_map` it is `(map (f ∘ inl) u).sum + (map (f ∘ inr) v).sum`, which is the right side by the definition of the {term}`sum over a finite set <Sum over a finite set in Lean>`. Rewriting uses the [equality laws](#type-theory-lemma-equality-laws).
:::
::::

A sum in which only one term can be nonzero has that term as its value. Matrix algebra needs this for the identity matrix, whose entries are $1$ on the diagonal and $0$ elsewhere.

(type-theory-lemma-picking-one-term)=
::::{prf:lemma} Fintype.sum_ite_eq, Fintype.sum_ite_eq' {topics}`Finite sum; picking one term`
:enumerated: false

For a {term}`finite type <Finite type in Lean>` $\iota$ with {term}`decidable equality <Decidable proposition in Lean>`, a {term}`commutative ring <Commutative ring in Lean>` $M$, every $i : \iota$ and every $f : \iota \to M$: $\sum_j (\text{if } i = j \text{ then } f\,j \text{ else } 0) = f\,i$, and $\sum_j (\text{if } j = i \text{ then } f\,j \text{ else } 0) = f\,i$ ({term}`if-then-else <If-then-else in Lean>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib proves these from `Finset.sum_ite_eq`, through `Finset.sum_eq_single_of_mem`, which compares the sum over a finite set with the sum over a subset of it. The argument below inducts on the list underneath the finite set instead. We prove the first form, and the second is the same with the two sides of each equation $i = j$ exchanged. Rewriting uses the [equality laws](#type-theory-lemma-equality-laws).

Let $g\,j :=$ `if i = j then f j else 0`. By `Quot.ind`, `univ.val` is `↑l` for a list $l$ without duplicates (`univ.nodup`, {term}`list without duplicates <List without duplicates in Lean>`). We show, by induction on $l$, that for every list $l$ without duplicates, `(map g ↑l).sum` is $f\,i$ if $i \in l$ and $0$ if $i \notin l$. Since $i \in$ `univ` by `complete` ({term}`finite type <Finite type in Lean>`), the sum over `univ` is then $f\,i$.

For `[]`, the sum is $0$, and $i \notin$ `[]` by part 2 of [the list lemmas](#type-theory-lemma-list-laws). For `b :: l`, `pairwise_cons` says that $b \ne c$ for every $c \in l$ and that $l$ has no duplicates, so the induction hypothesis applies to $l$. By `sum_cons` and `map_cons` in the [multiset lemmas](#type-theory-lemma-multiset-induction), the sum is $g\,b$ plus the sum over $l$. If $i = b$, then $g\,b = f\,b = f\,i$ by [evaluating if-then-else](#type-theory-lemma-if-then-else), and $i \notin l$, because $b \ne c$ for every $c \in l$. So the sum over $l$ is $0$, and the total is $f\,i$, as claimed, since $i \in b :: l$. If $i \ne b$, then $g\,b = 0$, and $i \in b :: l$ exactly when $i \in l$, by `mem_cons`. So the total is the sum over $l$, which is $f\,i$ or $0$ as claimed, by the induction hypothesis.
:::
::::
