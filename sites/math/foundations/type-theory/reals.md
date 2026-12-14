---
title: Reals
---

## ℝ: Real (Mathlib)

Mathlib wraps the Cauchy completion in a structure, so that $\mathbb R$ is a type of its own, and defines the operations on it through the completion. This section proves the facts about $\mathbb R$ that its instances need: its ring laws, its order and its field laws.

(def-real)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real number in lean
```
:::
::::

(def-rops)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real arithmetic
```

Unfolding the definitions, the casts are all casts of rationals: `ratCast q ≡ ⟨mk (const q)⟩`, `natCast n ≡ ratCast (natCast n)` and `intCast z ≡ ratCast (ofInt z)`, where the casts on the right are those of $\mathbb Q$.
:::
::::

(def-rinv-r)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real inverse
```
:::
::::

(def-rmk)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real from a cauchy sequence
```
:::
::::

So `ratCast q ≡ Real.mk (const q)`. The lemma below says that every real number comes from a Cauchy sequence, and when two sequences give the same real.

(lem-rext)=
::::{prf:lemma} Real.ext_cauchy, Real.ind_mk, Real.mk_eq
:enumerated: false

For all $x, y : \mathbb R$ and $f, g$ in `CauSeq ℚ abs`: if $x.\mathrm{cauchy} = y.\mathrm{cauchy}$, then $x = y$; there is $f$ with $x = \mathtt{Real.mk}\,f$; and $\mathtt{Real.mk}\,f = \mathtt{Real.mk}\,g \leftrightarrow f \approx g$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Rewriting uses the [equality laws](#lem-eq).

*`Real.ext_cauchy`.* Mathlib first proves `Real.ext_cauchy_iff`, $x = y \leftrightarrow x.\mathrm{cauchy} = y.\mathrm{cauchy}$, and `Real.ext_cauchy` is its direction from right to left. To prove `ext_cauchy_iff`, Mathlib writes $x$ as $\langle a\rangle$ and $y$ as $\langle b\rangle$, by `Real.rec`, so that the claim is $\langle a\rangle = \langle b\rangle \leftrightarrow a = b$, and rewrites the left side with `ofCauchy.injEq : (⟨a⟩ = ⟨b⟩) = (a = b)`. Lean generates `ofCauchy.injEq` with the structure `Real`, from `ofCauchy.inj` ($\langle a\rangle = \langle b\rangle \to a = b$, which it also generates) and its converse (part 3 of the equality laws), joined into an equality by [propext](#ax-propext).

*`Real.ind_mk`.* Write $x$ as $\langle c\rangle$, by `Real.rec`. By `Quot.ind` (as `Quot.induction_on`), it suffices to prove the claim for $c = \mathtt{mk}\,f$, and $\langle \mathtt{mk}\,f\rangle \equiv \mathtt{Real.mk}\,f$.

*`Real.mk_eq`.* By `ext_cauchy_iff`, $\mathtt{Real.mk}\,f = \mathtt{Real.mk}\,g$ holds exactly when $\mathtt{mk}\,f = \mathtt{mk}\,g$. By `CauSeq.Completion.mk_eq`, which is [Quotient.eq](#lem-qeq), that holds exactly when `LimZero (f − g)`, which is $f \approx g$.
:::
::::

The order on $\mathbb R$ is defined from the order on sequences, and the lemma below lets it pass to the quotient.

(lem-ltwd)=
::::{prf:lemma} The order respects equivalence
:enumerated: false

For all $f, f', g, g'$ in `CauSeq ℚ abs` with $f \approx f'$ and $g \approx g'$: $(f < g) = (f' < g')$, an equality of propositions.

:::{prf:proof}
:enumerated: false
:class: dropdown

If $f < g$, then $f' \approx f$ (by symmetry of the {term}`equivalence <Cauchy sequence equivalence>`), $f < g$ and $g \approx g'$ give $f' < g'$, by the two transport laws of the [order on Cauchy sequences](#thm-csord). The converse is the same with the primed and unprimed sequences exchanged. So $(f < g) \leftrightarrow (f' < g')$, and [propext](#ax-propext) turns this into an equality.
:::
::::

(def-rlt)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real order
```

`Quotient.liftOn₂` needs a proof that $f < g$ depends only on the classes of $f$ and $g$, and this is [the order respects equivalence](#lem-ltwd).
:::
::::

(def-rlat)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real lattice operations
```

`Quotient.map₂` needs a proof that $\sqcup$ and $\sqcap$ respect $\approx$, and this is part of [the operations respect equivalence](#lem-equivops).
:::
::::

(thm-rring)=
::::{prf:theorem} The laws in Real.commRing
:enumerated: false

For all $a, b, c : \mathbb R$, $n : \mathbb N$: $+$ and $\cdot$ are associative and commutative, $a + 0 = 0 + a = a$, $-a + a = 0$, $a \cdot 1 = 1 \cdot a = a$, $a \cdot 0 = 0 \cdot a = 0$, and $\cdot$ distributes over $+$ on both sides. Also `natCast 0 = 0`, `natCast (succ n) = natCast n + 1` and `intCast (negSucc n) = −natCast (succ n)`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib proves each law the same way: `apply ext_cauchy; simp [cauchy_add, …]`. By [Real.ext_cauchy](#lem-rext), it suffices that both sides have equal `cauchy` fields. The {term}`operations <Real arithmetic>` compute on those fields: $(a + b).\mathrm{cauchy} \equiv a.\mathrm{cauchy} + b.\mathrm{cauchy}$ (`cauchy_add`), and likewise for $0$, $1$, $\cdot$, $-$ and the casts, where $(\mathtt{natCast}\,n).\mathrm{cauchy} \equiv \mathtt{natCast}\,n$ in the completion. So each law becomes the same law in the Cauchy completion, which holds by [Cauchy.commRing](#thm-cauring). Rewriting uses the [equality laws](#lem-eq).
:::
::::

(thm-rord)=
::::{prf:theorem} Real.mk_lt, Real.mk_le, Real.partialOrder, Real.leTotal_R, Real.ratCast_lt
:enumerated: false

For all $a, b : \mathbb R$, $f, g$ in `CauSeq ℚ abs` and $x, y : \mathbb Q$: $\mathtt{Real.mk}\,f < \mathtt{Real.mk}\,g \leftrightarrow f < g$ and $\mathtt{Real.mk}\,f \le \mathtt{Real.mk}\,g \leftrightarrow f \le g$; $\le$ is reflexive, transitive, antisymmetric and total; $a < b \leftrightarrow a \le b \land \lnot(b \le a)$; and $\mathtt{ratCast}\,x < \mathtt{ratCast}\,y \leftrightarrow x < y$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Facts about the order on sequences are the [order on Cauchy sequences](#thm-csord). Rewriting uses the [equality laws](#lem-eq).

*`Real.mk_lt`.* $\mathtt{Real.mk}\,f < \mathtt{Real.mk}\,g$ is `Quotient.liftOn₂ ⟦f⟧ ⟦g⟧ (· < ·) _`, which is definitionally $f < g$. *`Real.mk_le`.* $\mathtt{Real.mk}\,f \le \mathtt{Real.mk}\,g$ is $\mathtt{Real.mk}\,f < \mathtt{Real.mk}\,g \lor \mathtt{Real.mk}\,f = \mathtt{Real.mk}\,g$, which holds exactly when $f < g \lor f \approx g$ by `Real.mk_eq` in [Real.ext_cauchy and the others](#lem-rext), and that is $f \le g$.

*`Real.partialOrder` and `Real.leTotal_R`.* By `Real.ind_mk`, every real number is $\mathtt{Real.mk}$ of a sequence, so each law becomes, by `mk_lt` and `mk_le`, the same law for sequences: `lt_iff_le_not_ge`, `le_refl` and `le_trans` of the Preorder on sequences, and `CauSeq.le_total` for totality, which Mathlib states as the instance `Real.leTotal_R : Std.Total (· ≤ ·)`. Antisymmetry is `CauSeq.le_antisymm`, which gives $f \approx g$, and so $\mathtt{Real.mk}\,f = \mathtt{Real.mk}\,g$ by `Real.mk_eq`.

*`Real.ratCast_lt`.* $\mathtt{ratCast}\,x \equiv \mathtt{Real.mk}\,(\mathrm{const}\,x)$ (`mk_const`), so by `mk_lt` it is `const_lt`.
:::
::::

(thm-rlat)=
::::{prf:theorem} $\mathbb R$ is a distributive lattice
:enumerated: false

For all $a, b, c : \mathbb R$: $a \le a \sqcup b$, $b \le a \sqcup b$, and $a \le c \to b \le c \to a \sqcup b \le c$; $a \sqcap b \le a$, $a \sqcap b \le b$, and $a \le b \to a \le c \to a \le b \sqcap c$; and $(a \sqcup b) \sqcap (a \sqcup c) \le a \sqcup (b \sqcap c)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By [Real.ind_mk](#lem-rext), write $a$, $b$ and $c$ as $\mathtt{Real.mk}$ of sequences $f$, $g$ and $h$. The {term}`lattice operations <Real lattice operations>` compute: $\mathtt{Real.mk}\,f \sqcup \mathtt{Real.mk}\,g \equiv \mathtt{Real.mk}\,(f \sqcup g)$, and likewise for $\sqcap$. By the [order on ℝ](#thm-rord), $\mathtt{Real.mk}\,f \le \mathtt{Real.mk}\,g$ holds exactly when $f \le g$, so the first six laws are the [lattice laws for Cauchy sequences](#thm-cslat). For the last, the lattice laws for Cauchy sequences give $f \sqcup (g \sqcap h) = (f \sqcup g) \sqcap (f \sqcup h)$, so the two sides are equal reals, and $\le$ follows by reflexivity.
:::
::::

(thm-rsor)=
::::{prf:theorem} Real.zero_lt_one, Real.instIsOrderedAddMonoid, Real.mk_pos
:enumerated: false

For all $a, b, c : \mathbb R$ and $f$ in `CauSeq ℚ abs`: $0 < 1$; $a \le b \to a + c \le b + c$; and $0 < \mathtt{Real.mk}\,f \leftrightarrow \mathrm{Pos}\,f$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Facts about the order on $\mathbb R$ are the [order on ℝ](#thm-rord), and algebra on sequences uses [Cauchy sequences form a commutative ring](#thm-csring). Rewriting uses the [equality laws](#lem-eq).

*`Real.zero_lt_one`.* $0 \equiv \mathtt{ratCast}\,0$ and $1 \equiv \mathtt{ratCast}\,1$, so by `Real.ratCast_lt` it suffices that $0 < 1$ in $\mathbb Q$, which is part of [ℚ is a strict ordered ring](#thm-qsor). From it Mathlib gets the instances `Nontrivial ℝ` ($0 \ne 1$) and `ZeroLEOneClass ℝ` ($0 \le 1$).

*`Real.instIsOrderedAddMonoid`.* Mathlib's field is `add_le_add_left : a ≤ b → ∀ c, a + c ≤ b + c`. Let $a \le b$, so $a = b$ or $a < b$ (`le_iff_eq_or_lt`). If $a = b$, then $a + c = b + c$. If $a < b$, we show $a + c < b + c$. Write $a$, $b$ and $c$ as $\mathtt{Real.mk}$ of $f$, $g$ and $h$, by `Real.ind_mk` in [Real.ext_cauchy and the others](#lem-rext). Then $\mathtt{Real.mk}\,f + \mathtt{Real.mk}\,h \equiv \mathtt{Real.mk}\,(f + h)$ (`mk_add`), and likewise for $g$, so by `Real.mk_lt` the hypothesis is `Pos (g − f)` and the goal is `Pos ((g + h) − (f + h))`. These are the same, since $(g + h) - (f + h) = g - f$ (`add_sub_add_right_eq_sub`).

*`Real.mk_pos`.* $0 \equiv \mathtt{Real.mk}\,0$, so $0 < \mathtt{Real.mk}\,f$ is `Pos (f − 0)` by `Real.mk_lt`, and $f - 0 = f$.
:::
::::

(thm-rfield)=
::::{prf:theorem} The laws in Real.instField
:enumerated: false

For all $a : \mathbb R$, every rational $q$ and every nonnegative rational $p$: $a \ne 0 \to a \cdot a^{-1} = 1$; $0^{-1} = 0$; $\mathtt{ratCast}\,q = \mathtt{intCast}\,q.\mathrm{num} / \mathtt{natCast}\,q.\mathrm{den}$; and $\mathtt{nnratCast}\,p = \mathtt{natCast}\,p.\mathrm{num} / \mathtt{natCast}\,p.\mathrm{den}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Rewriting uses the [equality laws](#lem-eq). Every real number is $\langle u\rangle$ for $u := a.\mathrm{cauchy}$, by the $\eta$ rule, and $\langle u\rangle^{-1} \equiv \langle u^{-1}\rangle$, $\langle u\rangle \cdot \langle v\rangle \equiv \langle u \cdot v\rangle$, by the definitions of the {term}`real inverse` and the {term}`real arithmetic`.

*`mul_inv_cancel`.* Let $\langle u\rangle \ne 0$. By commutativity ([the laws in Real.commRing](#thm-rring)), it suffices that $\langle u\rangle^{-1} \cdot \langle u\rangle = \langle u^{-1} \cdot u\rangle$ is $1 \equiv \langle 1\rangle$. Since $\langle\cdot\rangle$ is injective ([Real.ext_cauchy](#lem-rext)), $u \ne 0$, and $u^{-1} \cdot u = 1$ by `inv_mul_cancel` in [the Cauchy completion is a field](#thm-caufield).

*`inv_zero`.* $0^{-1} \equiv \langle 0^{-1}\rangle = \langle 0\rangle \equiv 0$, by `CauSeq.Completion.inv_zero` in [the Cauchy completion is a field](#thm-caufield).

*`ratCast_def`.* $\mathtt{ratCast}\,q \equiv \langle \mathtt{ratCast}\,q\rangle$ (`ofCauchy_ratCast`). In the completion, $\mathtt{ratCast}\,q = \mathtt{intCast}\,q.\mathrm{num} / \mathtt{natCast}\,q.\mathrm{den}$ (`Rat.cast_def`), since the completion is a field by [the Cauchy completion is a field](#thm-caufield). Division is $x / y := x \cdot y^{-1}$ on both sides, so $\langle u / v\rangle = \langle u\rangle / \langle v\rangle$ (`ofCauchy_div`), and $\langle \mathtt{intCast}\,z\rangle \equiv \mathtt{intCast}\,z$, $\langle \mathtt{natCast}\,n\rangle \equiv \mathtt{natCast}\,n$ (`ofCauchy_intCast`, `ofCauchy_natCast`). *`nnratCast_def`* is the same, with `ofCauchy_nnratCast` and `NNRat.cast_def`, and `ofCauchy_natCast` for both numerator and denominator.
:::
::::

## Instances on ℝ (Mathlib)

The last step fills in the classes for $\mathbb R$. As for $\mathbb Q$, each instance takes the operations defined on `Real` and the theorems proved about them. Once $\mathbb R$ is a strict ordered ring, Mathlib proves that it is Archimedean, by comparing real numbers with the rationals in their sequences, and so gives it a floor function.

(def-rinst-ring)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real commutative ring
```

The laws of a commutative ring, and of the casts, are [the laws in Real.commRing](#thm-rring). The laws of `npow`, `nsmul` and `zsmul` hold by their recursive definitions.
:::
::::

(def-rinst-pord)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real partial order
```

The laws are part of the [order on ℝ](#thm-rord).
:::
::::

(def-rinst-lat)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real lattice
```

The laws are [ℝ is a distributive lattice](#thm-rlat).
:::
::::

(def-rinst-ord)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real linear order
```

The hypothesis $a \le b \lor b \le a$ of the {term}`linear order of a lattice` is the totality in the [order on ℝ](#thm-rord).
:::
::::

(def-rinst-field)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real field
```

The laws, including `ratCast_def` and `nnratCast_def`, are [the laws in Real.instField](#thm-rfield) and the algebra of [the laws in Real.commRing](#thm-rring). $a / b = a \cdot b^{-1}$ holds by definition, and so do the laws of `zpow`, `qsmul` and `nnqsmul`. The law $\exists\,a\,b, a \ne b$ is the instance `Nontrivial ℝ`, with $0$ and $1$: $0 < 1$ by [Real.zero_lt_one](#thm-rsor), and $0 = 1$ would give $0 < 0$, which the [order on ℝ](#thm-rord) excludes.
:::
::::

(thm-rsori)=
::::{prf:theorem} Real.instIsStrictOrderedRing
:enumerated: false

$\mathbb R$, with the instances `CommRing ℝ` and `PartialOrder ℝ`, is a {term}`strict ordered ring`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib applies [IsStrictOrderedRing.of_mul_pos](#lem-ofmulpos). The ring laws are [the laws in Real.commRing](#thm-rring), and the laws of the order are the [order on ℝ](#thm-rord). Translation, $0 \le 1$ and $0 \ne 1$ are the instances of [Real.zero_lt_one and the others](#thm-rsor). For $0 < a \to 0 < b \to 0 < a \cdot b$, write $a$ and $b$ as $\mathtt{Real.mk}$ of $f$ and $g$, by `Real.ind_mk` in [Real.ext_cauchy and the others](#lem-rext). By `Real.mk_pos`, the hypotheses say `Pos f` and `Pos g`, so `Pos (f · g)` by `CauSeq.mul_pos` in [not_limZero_of_pos and the others](#lem-pos), and that is $0 < \mathtt{Real.mk}\,(f \cdot g) \equiv a \cdot b$.
:::
::::

The proofs that $\mathbb R$ is [Archimedean](#thm-arch) and has [least upper bounds](#thm-lub) compare real numbers with the terms of a sequence. [le_mk_of_forall_le and mk_le_of_forall_le](#lem-mkle) say that a real number that is eventually below the terms of a sequence $f$ of rationals is below $\mathtt{Real.mk}\,f$, and likewise for above.

(lem-mkle)=
::::{prf:lemma} le_mk_of_forall_le, mk_le_of_forall_le
:enumerated: false

For every $x : \mathbb R$ and every $f$ in `CauSeq ℚ abs`: if $x \le \mathtt{ratCast}\,(f\,j)$ for all $j$ from some index on, then $x \le \mathtt{Real.mk}\,f$; and if $\mathtt{ratCast}\,(f\,j) \le x$ for all $j$ from some index on, then $\mathtt{Real.mk}\,f \le x$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Facts about the order on $\mathbb R$ are the [order on ℝ](#thm-rord), and inequalities on $\mathbb Q$ are the [order on ℚ](#thm-qord), [ℚ is a strict ordered ring](#thm-qsor), [ℚ is a field](#thm-qfield) and [ℚ is a commutative ring](#thm-qring).

*`le_mk_of_forall_le`.* Write $x = \mathtt{Real.mk}\,h$, by `Real.ind_mk` in [Real.ext_cauchy and the others](#lem-rext). By totality (`le_of_not_gt`), it suffices to refute $\mathtt{Real.mk}\,f < \mathtt{Real.mk}\,h$, that is, $f < h$ by `Real.mk_lt`. So suppose that `Pos (h − f)` holds with $K > 0$. By [exists_forall_ge_and](#lem-forallge), applied twice, there is $i$ such that for every $j \ge i$: $x \le \mathtt{ratCast}\,(f\,j)$; $K \le h\,j - f\,j$; and $|f\,k - f\,j| < K/2$ for all $k \ge j$, by `cauchy₃` in the [closure lemma](#lem-csclosed). We show $\mathtt{ratCast}\,(f\,i) < x$, which contradicts $x \le \mathtt{ratCast}\,(f\,i)$. Since $\mathtt{ratCast}\,(f\,i) \equiv \mathtt{Real.mk}\,(\mathrm{const}\,(f\,i))$, by `Real.mk_lt` it is `Pos (h − const (f i))`. For $j \ge i$, `abs_lt` in the [lemmas on abs](#lem-abs) gives $-K/2 < f\,j - f\,i$, and adding $K \le h\,j - f\,j$ gives $K - K/2 \le h\,j - f\,i$ (`add_le_add`, `sub_add_sub_cancel`). Since $K - K/2 = K/2 > 0$ (`sub_self_div_two`, `half_pos`), `Pos (h − const (f i))` holds with $K/2$.

*`mk_le_of_forall_le`.* $\mathtt{Real.mk}\,f \le x$ holds exactly when $-x \le -\mathtt{Real.mk}\,f$ (`neg_le_neg_iff`, by [Real.instIsStrictOrderedRing](#thm-rsori) and [the laws in Real.commRing](#thm-rring)), and $-\mathtt{Real.mk}\,f \equiv \mathtt{Real.mk}\,(-f)$. From some index on, $-x \le -\mathtt{ratCast}\,(f\,j) = \mathtt{ratCast}\,((-f)\,j)$, since the cast keeps negation ([the laws in Real.instField](#thm-rfield)). So `le_mk_of_forall_le` applies to $-f$.
:::
::::

(thm-arch)=
::::{prf:theorem} Real.instArchimedean
:enumerated: false

$\mathbb R$ is {term}`Archimedean`.

:::{prf:proof}
:enumerated: false
:class: dropdown

$\mathbb R$ is a field with a linear order that is a strict ordered ring, by [the laws in Real.instField](#thm-rfield) and [Real.instIsStrictOrderedRing](#thm-rsori). So by `archimedean_iff_rat_le` in the [Archimedean criteria](#lem-archiff), it suffices that every $x : \mathbb R$ is below some $\mathtt{ratCast}\,M$. Write $x = \mathtt{Real.mk}\,f$, by `Real.ind_mk` in [Real.ext_cauchy and the others](#lem-rext). By `bounded′` in the [closure lemma](#lem-csclosed), there is $M$ with $|f\,i| < M$ for all $i$, so $f\,i < M$ by `abs_lt` in the [lemmas on abs](#lem-abs), and $\mathtt{ratCast}\,(f\,i) \le \mathtt{ratCast}\,M$, because the cast keeps $\le$ (`Rat.cast_le`, from the [order on ℚ](#thm-qord) and the order laws of $\mathbb R$). Then $\mathtt{Real.mk}\,f \le \mathtt{ratCast}\,M$ by [mk_le_of_forall_le](#lem-mkle), with index $0$.
:::
::::

(def-rfloor)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real floor
```
:::
::::

## Completeness of ℝ (Mathlib)

Every nonempty set of real numbers with an upper bound has a least upper bound. Mathlib proves it, [Real.exists_isLUB](#thm-lub), by computing with floors, defines `sSup` and `sInf` from it, and so makes $\mathbb R$ a {term}`conditionally complete linear order`.

(thm-lub)=
::::{prf:theorem} Real.exists_isLUB
:enumerated: false

Every nonempty set $s$ of real numbers that is bounded above has a least upper bound: there is $x$ with `IsLUB s x`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $L \in s$, and let $U$ be an upper bound of $s$. Order and algebra in $\mathbb R$ use [Real.instIsStrictOrderedRing](#thm-rsori), [the laws in Real.instField](#thm-rfield), [the laws in Real.commRing](#thm-rring) and the [order on ℝ](#thm-rord), and in $\mathbb Q$ they use [ℚ is a field](#thm-qfield), [ℚ is a strict ordered ring](#thm-qsor) and the [order on ℚ](#thm-qord). The casts $\mathbb Z \to \mathbb R$ and $\mathbb Q \to \mathbb R$ keep and reflect $\le$ and $<$ (`Int.cast_le`, `Rat.cast_lt`), using also [ℤ is a strict ordered ring](#thm-zsor), and they keep the operations.

*Greatest integers.* For $d : \mathbb N$, let $S_d$ be the set of integers $m$ with $\mathtt{intCast}\,m \le y \cdot d$ for some $y \in s$. Since $\mathbb R$ is [Archimedean](#thm-arch), `exists_int_gt` in the [Archimedean lemmas](#lem-exnat) gives an integer $k > U$. Every $m \in S_d$ has $m \le k \cdot d$, since $\mathtt{intCast}\,m \le y \cdot d \le k \cdot d$ for $y \le U < k$ and $0 \le d$. Also $\lfloor L \cdot d\rfloor \in S_d$, with $y := L$, by `Int.floor_le` in the [floor lemmas](#lem-floor), for the {term}`real floor`. So [Int.exists_greatest_of_bdd](#lem-intgreatest) gives a greatest element of $S_d$, and Mathlib's `choose` tactic picks one for each $d$ ({term}`Classical choose`). This defines $f : \mathbb N \to \mathbb Z$.

*Two bounds.* Let $n > 0$, and write $f\,n / n$ for the rational $\mathtt{intCast}\,(f\,n) / \mathtt{natCast}\,n$ and its cast to $\mathbb R$.

1. Some $y \in s$ has $f\,n / n \le y$: $f\,n \in S_n$ gives $y$ with $\mathtt{intCast}\,(f\,n) \le y \cdot n$, and dividing by $n > 0$ keeps $\le$ (`div_le_iff₀`).
2. Every $y \in s$ has $y - n^{-1} < f\,n / n$: $y \cdot n - 1 < \lfloor y \cdot n\rfloor$ by `Int.sub_one_lt_floor`, and $\lfloor y \cdot n\rfloor \le f\,n$ because $\lfloor y \cdot n\rfloor \in S_n$ by `Int.floor_le`. Dividing by $n$ gives the claim (`lt_div_iff₀`, `sub_mul`, `inv_mul_cancel₀`).

*A Cauchy sequence.* Let $g\,n := f\,n / n$ in $\mathbb Q$, and let $\varepsilon > 0$ in $\mathbb Q$. Let $N := \lceil \varepsilon^{-1}\rceil_+$, the natural ceiling for the {term}`rational floor ring`. For $j, k \ge N$, `Nat.le_ceil` gives $\varepsilon^{-1} \le N \le j$, so $0 < j$ because $0 < \varepsilon^{-1}$, and likewise $\varepsilon^{-1} \le k$ and $0 < k$. Take $y \in s$ with $g\,j \le y$ by bound 1. By bound 2 for $k$, $y - k^{-1} < g\,k$, so $g\,j - g\,k < k^{-1}$ in $\mathbb R$, hence in $\mathbb Q$ by `Rat.cast_lt`, and $k^{-1} \le \varepsilon$ because $\varepsilon^{-1} \le k$ (`inv_le_comm₀`). So $g\,j - g\,k < \varepsilon$ for all $j, k \ge N$. Exchanging $j$ and $k$, $-\varepsilon < g\,j - g\,N$, and `abs_lt` in the [lemmas on abs](#lem-abs) gives $|g\,j - g\,N| < \varepsilon$ for $j \ge N$.

*The least upper bound* is $x := \mathtt{Real.mk}\,g$. It is an upper bound: let $a \in s$. By `le_of_forall_lt_imp_le_of_dense` in the [density lemmas](#lem-dense), it suffices that $z \le x$ for every $z < a$. `exists_nat_gt` gives $K : \mathbb N$ with $(a - z)^{-1} < K$. For $n \ge K$, $0 < n$ and $n^{-1} \le a - z$, so $z \le a - n^{-1} < g\,n$ by bound 2, and [le_mk_of_forall_le](#lem-mkle) gives $z \le x$. It is below every upper bound $y$: for $n \ge 1$, bound 1 gives an element of $s$ above $g\,n$, which is at most $y$, so $x \le y$ by `mk_le_of_forall_le`.
:::
::::

(def-rssup)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real supremum and infimum
```

The definition uses the proof that a least upper bound exists, [Real.exists_isLUB](#thm-lub).
:::
::::

(thm-csup)=
::::{prf:theorem} Real.isLUB_sSup, Real.isGLB_sInf, and the two unbounded cases
:enumerated: false

For every set $s$ of real numbers: if $s$ is nonempty and bounded above, then `IsLUB s (sSup s)`; if $s$ is nonempty and bounded below, then `IsGLB s (sInf s)`; if $s$ is not bounded above, then `sSup s = sSup ∅`; and if $s$ is not bounded below, then `sInf s = sInf ∅`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Rewriting uses the [equality laws](#lem-eq).

*`Real.isLUB_sSup`.* The condition of the {term}`supremum <Real supremum and infimum>` holds, so `sSup s` is `Classical.choose (Real.exists_isLUB _ _)` by [evaluating if-then-else](#lem-ite) (`dite_eq_left`), and `Classical.choose_spec` says that it is a least upper bound, by [Real.exists_isLUB](#thm-lub).

*`Real.isGLB_sInf`.* `sInf s` is $-$`sSup (−s)`. If $s$ is nonempty and bounded below, then $-s$ is nonempty and bounded above, so `sSup (−s)` is a least upper bound of $-s$. Negation reverses $\le$ (by [Real.instIsStrictOrderedRing](#thm-rsori) and [the laws in Real.commRing](#thm-rring)), so its negative is a greatest lower bound of $s$ (`isLUB_neg'`).

*The unbounded cases.* If $s$ is not bounded above, the condition fails, so `sSup s` $= 0$ by evaluating if-then-else; and $\emptyset$ is not nonempty, so `sSup ∅` $= 0$ as well. If $s$ is not bounded below, then $-s$ is not bounded above, so `sInf s` $= -0$, and `sInf ∅` $= -$`sSup ∅` $= -0$ in the same way.
:::
::::

(def-rinst-cclo)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real conditionally complete linear order
```

The laws for `sSup` and `sInf` are [Real.isLUB_sSup, Real.isGLB_sInf, and the two unbounded cases](#thm-csup): `isLUB_csSup` is `Real.isLUB_sSup`, `isGLB_csInf` is `Real.isGLB_sInf`, and `csSup_of_not_bddAbove` and `csInf_of_not_bddBelow` are the two unbounded cases. Totality, the decisions of $a \le b$, $a = b$ and $a < b$, and `compare` come with the {term}`real linear order`.
:::
::::

Every part of the goal is now in place. A {term}`real number <Real number in Lean>` is a Cauchy sequence of rationals, up to sequences that tend to zero, wrapped in the structure `Real`. The instances above make it a {term}`field <Field in Lean>` ([real field](#def-rinst-field)), a {term}`linear order <Linear order in Lean>` ([real linear order](#def-rinst-ord)), a {term}`strict ordered ring` ([ℝ is a strict ordered ring](#thm-rsori)), and a {term}`conditionally complete linear order` ([real conditionally complete linear order](#def-rinst-cclo)). Together these four facts are what Mathlib means by $\mathbb R$: a complete ordered field.
