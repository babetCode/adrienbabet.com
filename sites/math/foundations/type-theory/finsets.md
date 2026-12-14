---
title: "Multisets, finite sets and sums"
---

Mathlib's finite sums are sums over finite sets, and a finite set is a list without duplicates, up to the order of its entries. This page builds them in three steps from the [lists and permutations](lists.md) of the previous page: multisets, the {term}`quotient <Quotient in Lean>` of lists by permutation; finite sets and finite types; and the sum of a function over a finite set, with the laws that matrix algebra uses. It ends with the finite type `α ⊕ β`, whose sums split into a sum over $\alpha$ and a sum over $\beta$. Block matrices are indexed by such types.

This page proves the items of the [interface](../../foundations.md) about finite sums: [Finite disjoint unions](#if-finset), [Laws of finite sums](#if-fsum), [Sums over a disjoint union](#if-sumdisj) and [Picking one term](#if-sumpick). To keep the diagram to what those items need, two proofs take shorter routes than Mathlib's, and each says so where it happens. The theorem [Finset.sum_comm](#thm-fsum), which swaps the order of a double sum, comes from `Multiset.sum_map_sum_map` instead of from sums over the product of two finite sets. The lemma [Fintype.sum_ite_eq](#lem-sumite) is proved by induction on the list underneath a finite set instead of by `Finset.sum_eq_single`.

## Multisets (Mathlib)

A multiset is a list whose order is forgotten: two lists give the same multiset exactly when one is a permutation of the other. Mathlib makes this precise with a {term}`quotient <Quotient in Lean>`, as it does for the [Cauchy completion](#def-cauchy) that gives $\mathbb R$.

(def-multiset)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-multiset)

The proof that permutation is an equivalence relation, which the setoid needs, is [Perm.eqv](#thm-permeqv). The proof `_` in `a ::ₘ s` is [Quot.sound](#ax-sound), applied to `cons a`, a constructor of {term}`permutation <List permutation>`.
:::
::::

Each operation on multisets is an operation on lists, together with a proof that permuting the entries does not change the result.

(def-msops)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-multiset operations
```

The proofs `_` come from the [permutation lemmas](#lem-perm). For `s + t` and `map f s`, they are [Quot.sound](#ax-sound) applied to Perm.append and Perm.map. For $a \in s$ and `Nodup s`, which are propositions, they are [propext](#ax-propext) applied to Perm.mem_iff and to [Perm.nodup_iff](#lem-permnodup). For `foldr f b s`, it is [List.Perm.foldr_eq](#lem-permfoldr).
:::
::::

(def-mssum)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-multiset sum
```
:::
::::

Every multiset is `↑l` for some list $l$, by `Quot.ind`, so a fact about all multisets can be proved by induction on the list underneath. Mathlib packages this as `Multiset.induction_on`, below.

(lem-msind)=
::::{prf:lemma} Multiset.induction_on, Multiset.map_cons, Multiset.sum_cons, Multiset.map_add, Multiset.map_map, Multiset.sum_add
:enumerated: false

For every property $p$ of {term}`multisets <Multiset>`: if $p\,0$ holds, and $p\,s$ implies $p\,(a ::_m s)$ for all $a$ and $s$, then $p\,s$ holds for every $s$. For all multisets $s$ and $t$, every $a$, and all functions $f$ and $g$: `map f (a ::ₘ s) = f a ::ₘ map f s`, `(map f (s + t)) = map f s + map f t`, `map g (map f s) = map (g ∘ f) s`, and, for a {term}`commutative ring <Commutative ring in Lean>`, `(a ::ₘ s).sum = a + s.sum` and `(s + t).sum = s.sum + t.sum`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Each part starts with `Quot.ind`, or `Quotient.inductionOn₂` for two multisets, which is `Quot.ind` twice: a property that holds of `↑l` for every list $l$ holds of every multiset. It then computes with the {term}`multiset operations` and the {term}`list operations`, using the kernel's computation rule `Quot.liftOn ↑l f _ ≡ f l`, and rewrites with the [equality laws](#lem-eq).

*`induction_on`.* It suffices that $p\,{\uparrow}l$ holds for every list $l$, which we prove by induction on $l$. For `[]`, ${\uparrow}[\,] \equiv 0$. For `a :: l`, ${\uparrow}(a :: l) \equiv a ::_m {\uparrow}l$, so $p\,{\uparrow}l$ gives $p\,{\uparrow}(a :: l)$.

*`map_cons` and `sum_cons`* hold by computation: `map f (a ::ₘ ↑l) ≡ ↑(f a :: map f l) ≡ f a ::ₘ map f ↑l`, and `(a ::ₘ ↑l).sum ≡ foldr (· + ·) 0 (a :: l) ≡ a + foldr (· + ·) 0 l ≡ a + (↑l).sum`.

*`map_add` and `map_map`.* `map f (↑l₁ + ↑l₂) ≡ ↑(map f (l₁ ++ l₂))` and `map g (map f ↑l) ≡ ↑(map g (map f l))`, and [List.map_append and List.map_map](#lem-listlaws) rewrite these to the right sides.

*`sum_add`.* `(↑l₁ + ↑l₂).sum ≡ foldr (· + ·) 0 (l₁ ++ l₂)`, which is `foldr (· + ·) (foldr (· + ·) 0 l₂) l₁` by [List.foldr_append](#lem-listlaws). By induction on $l_1$, `foldr (· + ·) c l₁ = foldr (· + ·) 0 l₁ + c` for every $c$: for `[]` this is $c = 0 + c$, and for `a :: l₁` it is $a + (x + c) = (a + x) + c$, by associativity of $+$, a law of the {term}`commutative ring <Commutative ring in Lean>`. With $c :=$ `(↑l₂).sum` this is the claim.
:::
::::

The sum of a multiset behaves as a sum should: it splits over $+$, it commutes with negation and with multiplication by a constant, and a double sum can be taken in either order.

(thm-mssum)=
::::{prf:theorem} Multiset.sum_map_add, Multiset.sum_map_neg, Multiset.sum_map_mul_left, Multiset.sum_map_mul_right, Multiset.sum_map_zero, Multiset.sum_map_sum_map
:enumerated: false

For a {term}`commutative ring <Commutative ring in Lean>` $\alpha$, all {term}`multisets <Multiset>` $s$ and $t$, all functions $f$ and $g$ to $\alpha$ and every $a : \alpha$, with $\Sigma\,u$ for the {term}`multiset sum` `u.sum`:

1. $\Sigma\,\mathtt{map}\,(i \mapsto f\,i + g\,i)\,s = \Sigma\,\mathtt{map}\,f\,s + \Sigma\,\mathtt{map}\,g\,s$ and $\Sigma\,\mathtt{map}\,(i \mapsto -f\,i)\,s = -\Sigma\,\mathtt{map}\,f\,s$;
2. $\Sigma\,\mathtt{map}\,(i \mapsto a \cdot f\,i)\,s = a \cdot \Sigma\,\mathtt{map}\,f\,s$ and $\Sigma\,\mathtt{map}\,(i \mapsto f\,i \cdot a)\,s = (\Sigma\,\mathtt{map}\,f\,s) \cdot a$;
3. $\Sigma\,\mathtt{map}\,(i \mapsto 0)\,s = 0$;
4. for $f$ of two arguments, $\Sigma\,\mathtt{map}\,(i \mapsto \Sigma\,\mathtt{map}\,(j \mapsto f\,i\,j)\,t)\,s = \Sigma\,\mathtt{map}\,(j \mapsto \Sigma\,\mathtt{map}\,(i \mapsto f\,i\,j)\,s)\,t$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib proves parts 2 and 4 by `Multiset.induction_on`, and parts 1 and 3 from more general lemmas about multiset sums. The same induction proves all four, by [Multiset.induction_on](#lem-msind), with `map_cons` and `sum_cons` to take one step and the laws of the {term}`commutative ring <Commutative ring in Lean>` for the algebra. Rewriting uses the [equality laws](#lem-eq).

*Parts 1 to 3.* For $s = 0$ every sum is $0$, and $0 + 0 = 0$, $-0 = 0$, $a \cdot 0 = 0$ and $0 \cdot a = 0$. For $s = b ::_m s'$, `map_cons` and `sum_cons` take the term at $b$ out of each sum, and the induction hypothesis handles the rest. It remains to check $(f\,b + g\,b) + (x + y) = (f\,b + x) + (g\,b + y)$, by associativity and commutativity of $+$; $-f\,b + -x = -(f\,b + x)$, which holds because $(f\,b + x) + (-f\,b + -x) = 0$ and additive inverses are unique; $a \cdot f\,b + a \cdot x = a \cdot (f\,b + x)$ and $f\,b \cdot a + x \cdot a = (f\,b + x) \cdot a$, by distributivity; and $0 + 0 = 0$.

*Part 4*, by induction on $s$. For $s = 0$, the left side is $0$, and the right side is $\Sigma\,\mathtt{map}\,(j \mapsto 0)\,t = 0$ by part 3. For $s = b ::_m s'$, the left side is $\Sigma\,\mathtt{map}\,(j \mapsto f\,b\,j)\,t$ plus the left side for $s'$. On the right side, each inner sum is $f\,b\,j + \Sigma\,\mathtt{map}\,(i \mapsto f\,i\,j)\,s'$ by `map_cons` and `sum_cons`, so part 1 splits the right side into $\Sigma\,\mathtt{map}\,(j \mapsto f\,b\,j)\,t$ plus the right side for $s'$. The induction hypothesis makes the two remaining terms equal.
:::
::::

## Finite sets, finite types and sums (Mathlib)

A finite set is a multiset without duplicates, and a type is finite when some finite set holds all of its elements. A sum over a finite set is the multiset sum of the values.

(def-finset)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-finite set in lean
```
:::
::::

(def-fintype)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-finite type
```
:::
::::

(def-fsum)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-sum over a finite set
```
:::
::::

The laws of sums over finite sets are the laws of multiset sums, applied to the multiset `s.val`.

(thm-fsum)=
::::{prf:theorem} Finset.sum_add_distrib, Finset.sum_neg_distrib, Finset.sum_sub_distrib, Finset.mul_sum, Finset.sum_mul, Finset.sum_const_zero, Finset.sum_comm, Finset.sum_congr
:enumerated: false

For a {term}`commutative ring <Commutative ring in Lean>` $\alpha$, all {term}`finite sets <Finite set in Lean>` $s$ and $t$, all functions $f$ and $g$ to $\alpha$ and every $a : \alpha$ ({term}`sum over a finite set`):

1. $\sum_{i \in s} (f\,i + g\,i) = \sum_{i \in s} f\,i + \sum_{i \in s} g\,i$, $\sum_{i \in s} -f\,i = -\sum_{i \in s} f\,i$ and $\sum_{i \in s} (f\,i - g\,i) = \sum_{i \in s} f\,i - \sum_{i \in s} g\,i$;
2. $a \cdot \sum_{i \in s} f\,i = \sum_{i \in s} a \cdot f\,i$ and $(\sum_{i \in s} f\,i) \cdot a = \sum_{i \in s} f\,i \cdot a$;
3. $\sum_{i \in s} 0 = 0$;
4. $\sum_{i \in s} \sum_{j \in t} f\,i\,j = \sum_{j \in t} \sum_{i \in s} f\,i\,j$;
5. if $f\,i = g\,i$ for every $i \in s$, then $\sum_{i \in s} f\,i = \sum_{i \in s} g\,i$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By definition, $\sum_{i \in s} f\,i$ is `(map f s.val).sum`. So parts 1 to 4 are the [multiset sum laws](#thm-mssum) for the multisets `s.val` and `t.val`, except the law for $f\,i - g\,i$, which is the laws for $+$ and $-$ after rewriting $x - y = x + -y$, a law of the {term}`commutative ring <Commutative ring in Lean>`. Mathlib proves the laws of part 2 as cases of `map_sum`, for the additive maps $x \mapsto a \cdot x$ and $x \mapsto x \cdot a$, and part 4 through sums over the product of two finite sets (`Finset.sum_comm'`). For multisets, part 4 is `Multiset.sum_map_sum_map`, which gives the same statement directly.

*Part 5* (`Finset.sum_congr`). It suffices that `map f s.val = map g s.val` (`Multiset.map_congr`). By `Quot.ind`, `s.val` is `↑l` for a list $l$ whose entries are the elements of $s$, and `map f l = map g l` follows by induction on $l$: for `[]` both sides are `[]`, and for `b :: l` the heads agree because $b \in s$ by `mem_cons` in [the list lemmas](#lem-listlaws), and the tails agree by the induction hypothesis, since every entry of $l$ is an entry of `b :: l`.
:::
::::

## Sums over a sum type (Lean core and Mathlib)

A block matrix has its rows indexed by `n ⊕ o`: the rows of the upper blocks, then those of the lower blocks. The sum type is Lean core's, and Mathlib makes it a finite type when both sides are.

(def-sumtype)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-sum type)
:::
::::

As for the constructors of $\mathbb Z$, [ofNat and negSucc](#lem-intinj), the recursor shows that `inl` and `inr` never give the same element twice.

(lem-suminj)=
::::{prf:lemma} Sum.inl.inj, Sum.inr.inj, Sum.inl_ne_inr
:enumerated: false

For all $a, a' : \alpha$ and $b, b' : \beta$: `inl a = inl a'` implies $a = a'$, `inr b = inr b'` implies $b = b'$, and `inl a ≠ inr b` ({term}`sum type`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Lean derives these from the recursor of the {term}`sum type`, in the same way as for the [constructors of ℤ](#lem-intinj). The function `Sum.elim (fun x ↦ x) (fun _ ↦ a)` sends `inl x` to $x$, so applying it to both sides of `inl a = inl a'` gives $a = a'$, by part 3 of the [equality laws](#lem-eq). With `Sum.elim (fun _ ↦ b) (fun y ↦ y)` the same argument works for `inr`. For the last claim, let $P :=$ `Sum.elim (fun _ ↦ True) (fun _ ↦ False)`, a proposition for each element. `True.intro` proves `P (inl a)`, so if `inl a = inr b`, part 4 of the equality laws gives a proof of `P (inr b)`, which is {term}`False`.
:::
::::

(def-fintypesum)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-sum of finite types
```

The proof `_` that `map inl s.val + map inr t.val` has no duplicates is Mathlib's `Multiset.Nodup.disjSum`. By `Quot.ind`, `s.val` and `t.val` are `↑l₁` and `↑l₂`, and the multiset is `↑(map inl l₁ ++ map inr l₂)`. By [List.pairwise_append and List.pairwise_map](#lem-listlaws), that list has no duplicates when $l_1$ and $l_2$ have none, which `s.nodup` and `t.nodup` say, when `inl` and `inr` are injective, and when `inl a ≠ inr b` for all $a$ and $b$. These are the [injectivity lemmas](#lem-suminj). The proof of `complete` uses `mem_append` and `mem_map` from the same lemma: `inl a` is in the list because $a \in$ `univ` for $\alpha$, and likewise for `inr b`.
:::
::::

(lem-sumsumtype)=
::::{prf:lemma} Fintype.sum_sum_type
:enumerated: false

For {term}`finite types <Finite type>` $\alpha$ and $\beta$, a {term}`commutative ring <Commutative ring in Lean>` $M$ and every $f : \alpha \oplus \beta \to M$, $\sum_{x} f\,x = \sum_{a} f\,(\mathtt{inl}\,a) + \sum_{b} f\,(\mathtt{inr}\,b)$, with the {term}`sum of finite types`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib proves it as `Finset.sum_disjSum` for `univ.disjSum univ`. By the definition of the {term}`sum of finite types`, `univ.val` for `α ⊕ β` is `map inl u + map inr v`, where $u$ and $v$ are `univ.val` for $\alpha$ and $\beta$. So the left side is `(map f (map inl u + map inr v)).sum`. By `map_add` and `sum_add` in the [multiset lemmas](#lem-msind), it is `(map f (map inl u)).sum + (map f (map inr v)).sum`, and by `map_map` it is `(map (f ∘ inl) u).sum + (map (f ∘ inr) v).sum`, which is the right side by the definition of the {term}`sum over a finite set`. Rewriting uses the [equality laws](#lem-eq).
:::
::::

A sum in which only one term can be nonzero has that term as its value. Matrix algebra needs this for the identity matrix, whose entries are $1$ on the diagonal and $0$ elsewhere.

(lem-sumite)=
::::{prf:lemma} Fintype.sum_ite_eq, Fintype.sum_ite_eq'
:enumerated: false

For a {term}`finite type` $\iota$ with {term}`decidable equality <Decidable proposition>`, a {term}`commutative ring <Commutative ring in Lean>` $M$, every $i : \iota$ and every $f : \iota \to M$: $\sum_j (\text{if } i = j \text{ then } f\,j \text{ else } 0) = f\,i$, and $\sum_j (\text{if } j = i \text{ then } f\,j \text{ else } 0) = f\,i$ ({term}`if-then-else <If-then-else>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib proves these from `Finset.sum_ite_eq`, through `Finset.sum_eq_single_of_mem`, which compares the sum over a finite set with the sum over a subset of it. The argument below inducts on the list underneath the finite set instead. We prove the first form, and the second is the same with the two sides of each equation $i = j$ exchanged. Rewriting uses the [equality laws](#lem-eq).

Let $g\,j :=$ `if i = j then f j else 0`. By `Quot.ind`, `univ.val` is `↑l` for a list $l$ without duplicates (`univ.nodup`, {term}`list without duplicates`). We show, by induction on $l$, that for every list $l$ without duplicates, `(map g ↑l).sum` is $f\,i$ if $i \in l$ and $0$ if $i \notin l$. Since $i \in$ `univ` by `complete` ({term}`finite type`), the sum over `univ` is then $f\,i$.

For `[]`, the sum is $0$, and $i \notin$ `[]` by part 2 of [the list lemmas](#lem-listlaws). For `b :: l`, `pairwise_cons` says that $b \ne c$ for every $c \in l$ and that $l$ has no duplicates, so the induction hypothesis applies to $l$. By `sum_cons` and `map_cons` in the [multiset lemmas](#lem-msind), the sum is $g\,b$ plus the sum over $l$. If $i = b$, then $g\,b = f\,b = f\,i$ by [evaluating if-then-else](#lem-ite), and $i \notin l$, because $b \ne c$ for every $c \in l$. So the sum over $l$ is $0$, and the total is $f\,i$, as claimed, since $i \in b :: l$. If $i \ne b$, then $g\,b = 0$, and $i \in b :: l$ exactly when $i \in l$, by `mem_cons`. So the total is the sum over $l$, which is $f\,i$ or $0$ as claimed, by the induction hypothesis.
:::
::::
