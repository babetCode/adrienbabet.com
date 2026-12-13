---
title: "Mathlib classes"
---

## Algebra, order and completeness classes (Mathlib)

Mathlib states "$\alpha$ is a commutative ring" or "$\alpha$ is a linear order" as a class: a structure whose fields are the operations and the proofs of their laws. In Mathlib each class is assembled from many small classes, such as `AddCommGroup` and `CommMonoid` for a ring, and the definitions below list only the fields that the assembled class ends up with. A type becomes a ring or an order by an instance of the class, and the next sections give the instances for $\mathbb N$, $\mathbb Z$ and $\mathbb Q$. The lemmas of this section hold in every type with the stated classes, and their proofs use only the laws that the classes provide.

(def-commring)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-commutative ring
```
:::
::::

(def-nnrat)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-nonnegative rational
```
:::
::::

(def-field)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-field)
:::
::::

(def-linord)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-linear order
```
:::
::::

(def-isor)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-strict ordered ring
```
:::
::::

Most of the laws of a strict ordered ring follow from the ring laws and the order laws. The lemma below reduces them to four facts, which is how both $\mathbb Q$ and $\mathbb R$ are shown to be strict ordered rings.

(lem-ofmulpos)=
::::{prf:lemma} IsStrictOrderedRing.of_mul_pos
:enumerated: false

Let $\alpha$ be a {term}`commutative ring` with an order satisfying the laws of a {term}`linear order`. If $a \le b \to c + a \le c + b$, $0 \le 1$, $\exists\,a\,b, a \ne b$, and $0 < a \to 0 < b \to 0 < a \cdot b$ for all $a, b, c : \alpha$, then $\alpha$ is a {term}`strict ordered ring`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Three of the six laws of a strict ordered ring are among the hypotheses. Algebra uses the laws of a commutative ring, and rewriting uses the [equality laws](#lem-eq).

*$c + a \le c + b \to a \le b$.* Adding $-c$ on the left gives $-c + (c + a) \le -c + (c + b)$, and $-c + (c + a) = (-c + c) + a = 0 + a = a$, and likewise for $b$.

*Differences.* For all $x, y$: $x \le y$ holds exactly when $0 \le y - x$, adding $-x$ in one direction and $x$ in the other, using the previous step. So $x < y$, which is $x \le y \land \lnot(y \le x)$, holds exactly when $0 \le y - x$ and $\lnot(y - x \le 0)$, that is, when $0 < y - x$.

*$0 < a \to b < c \to a \cdot b < a \cdot c$.* From $b < c$ we get $0 < c - b$, so the last hypothesis gives $0 < a \cdot (c - b) = a \cdot c - a \cdot b$, and so $a \cdot b < a \cdot c$ by the previous step. The law $b \cdot a < c \cdot a$ follows by commutativity of $\cdot$.
:::
::::

(def-pord)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-partial order
```
:::
::::

(def-lattice)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-lattice)
:::
::::

A linear order is a lattice, with the maximum as join and the minimum as meet, by the lemma below.

(lem-maxmin)=
::::{prf:lemma} le_max_left, le_max_right, max_le, max_lt, min_le_left, min_le_right, le_min, max_min_distrib_left
:enumerated: false

In a {term}`linear order`, for all $a, b, c$: $a \le \max a\,b$, $b \le \max a\,b$, $a \le c \to b \le c \to \max a\,b \le c$, $a < c \to b < c \to \max a\,b < c$, $\min a\,b \le a$, $\min a\,b \le b$, $a \le b \to a \le c \to a \le \min b\,c$, and $\max a\,(\min b\,c) = \min\,(\max a\,b)\,(\max a\,c)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By the definition of a linear order, $\max a\,b$ is `if a ≤ b then b else a`, and $\min a\,b$ is `if a ≤ b then a else b`. We argue by cases on whether $a \le b$, and use [evaluating if-then-else](#lem-ite) to replace $\max$ and $\min$ by one of their arguments, rewriting with the [equality laws](#lem-eq).

If $a \le b$, then $\max a\,b = b$ and $\min a\,b = a$. So $a \le \max a\,b$ is $a \le b$, $b \le \max a\,b$ is reflexivity, and $\max a\,b \le c$ and $\max a\,b < c$ are the hypotheses on $b$. Also $\min a\,b \le a$ is reflexivity, and $\min a\,b \le b$ is $a \le b$.

If $\lnot(a \le b)$, then $b \le a$ by totality, $\max a\,b = a$ and $\min a\,b = b$. So $a \le \max a\,b$ is reflexivity, $b \le \max a\,b$ is $b \le a$, and $\max a\,b \le c$ and $\max a\,b < c$ are the hypotheses on $a$. Also $\min a\,b \le a$ is $b \le a$, and $\min a\,b \le b$ is reflexivity.

For `le_min`, $\min b\,c$ is $b$ or $c$, by the same two cases applied to $b$ and $c$, and $a$ is below both.

For `max_min_distrib_left`, take the cases $b \le c$ and $c \le b$ given by totality. If $b \le c$, then $\min b\,c = b$, and $\max a\,b \le \max a\,c$, since $a \le \max a\,c$ and $b \le c \le \max a\,c$; so both sides are $\max a\,b$. The case $c \le b$ is the same with $b$ and $c$ exchanged.
:::
::::

(lem-dense)=
::::{prf:lemma} le_of_forall_gt_imp_ge_of_dense, le_of_forall_lt_imp_le_of_dense, eq_of_le_of_forall_lt_imp_le_of_dense
:enumerated: false

Let $\alpha$ be a {term}`field` with a {term}`linear order` that is a {term}`strict ordered ring`. For all $a, b : \alpha$: if $a \le c$ for every $c$ with $b < c$, then $a \le b$; if $c \le b$ for every $c$ with $c < a$, then $a \le b$; and if $b \le a$ and $a \le c$ for every $c$ with $b < c$, then $a = b$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Rewriting uses the {term}`equality <Equality>` laws of the kernel. Mathlib proves the three in every densely ordered linear order. A field with these classes is densely ordered: if $b < a$, then $c := (a + b) / 2$, with $2 := 1 + 1 > 0$, has $b < c < a$, since translation gives $b + b < a + b < a + a$, that is, $2 \cdot b < a + b < 2 \cdot a$, and multiplying by $2^{-1} > 0$ keeps $<$.

*The first.* Suppose that $\lnot(a \le b)$. Then $b < a$ by totality, and $c$ as above has $b < c < a$. The hypothesis gives $a \le c$, which contradicts $c < a$. *The second* is the same with the order reversed: if $b < a$, then $c$ has $c < a$, so $c \le b$, which contradicts $b < c$. *The third:* $a \le b$ by the first, and $b \le a$, so $a = b$ by antisymmetry.
:::
::::

(def-linlat)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-lattice of a linear order
```

The laws of a lattice are [max and min in a linear order](#lem-maxmin), and the laws of a partial order are among those of a linear order.
:::
::::

Conversely, a lattice in which every two elements are comparable is a linear order. The lemma below computes $\sqcup$ and $\sqcap$ in such a lattice.

(lem-supmax)=
::::{prf:lemma} Join and meet of comparable elements
:enumerated: false

In a {term}`lattice` with $a \le b \lor b \le a$ for all $a$ and $b$, and with $a \le b$ decided by a {term}`decidable proposition <Decidable proposition>`: $a \sqcup b$ is `if a ≤ b then b else a`, and $a \sqcap b$ is `if a ≤ b then a else b`.

:::{prf:proof}
:enumerated: false
:class: dropdown

We argue by cases on whether $a \le b$, using [evaluating if-then-else](#lem-ite) on the right sides and the [equality laws](#lem-eq) to rewrite.

If $a \le b$: from $a \le b$ and $b \le b$ the lattice laws give $a \sqcup b \le b$, and $b \le a \sqcup b$ is a lattice law, so $a \sqcup b = b$ by antisymmetry. In the same way $a \le a$ and $a \le b$ give $a \le a \sqcap b$, and $a \sqcap b \le a$, so $a \sqcap b = a$.

If $\lnot(a \le b)$, then $b \le a$ by the hypothesis, and the same argument with $a$ and $b$ exchanged gives $a \sqcup b = a$ and $a \sqcap b = b$.
:::
::::

(def-tolinord)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-linear order of a lattice
```

The definition of a linear order asks that $\max$ and $\min$ be the if-then-else expressions, and [join and meet of comparable elements](#lem-supmax) is the proof that $\sqcup$ and $\sqcap$ are.
:::
::::

(def-isabv)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-absolute value
```
:::
::::

(lem-abv)=
::::{prf:lemma} abv_zero, abv_neg, abv_sub, abv_sub_le, abv_pos, abv_inv
:enumerated: false

Let $f$ be an {term}`absolute value` on a {term}`commutative ring` $R$, with values in a {term}`field` with a {term}`linear order` that is a {term}`strict ordered ring`. For all $a, b, c : R$: $f\,0 = 0$, $f\,(-a) = f\,a$, $f\,(a - b) = f\,(b - a)$, $f\,(a - c) \le f\,(a - b) + f\,(b - c)$, and $0 < f\,a \leftrightarrow a \ne 0$. If $R$ is a field, then also $f\,(a^{-1}) = (f\,a)^{-1}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Each part uses the four laws of an absolute value, the laws of the commutative rings and the order, and rewriting with {term}`equality <Equality>`.

*$f\,0 = 0$* is the law $f\,x = 0 \leftrightarrow x = 0$ at $x = 0$.

*$f\,(-a) = f\,a$.* $f\,(-a) \cdot f\,(-a) = f\,((-a) \cdot (-a)) = f\,(a \cdot a) = f\,a \cdot f\,a$, by multiplicativity and $(-a)(-a) = a a$. Two nonnegative elements with equal squares are equal: if $x < y$ with $0 \le x$, then $x x \le x y < y y$. So $f\,(-a) = f\,a$, since both are nonnegative.

*$f\,(a - b) = f\,(b - a)$*, since $a - b = -(b - a)$.

*$f\,(a - c) \le f\,(a - b) + f\,(b - c)$*, since $a - c = (a - b) + (b - c)$ and $f$ satisfies the triangle inequality.

*$0 < f\,a \leftrightarrow a \ne 0$.* $0 \le f\,a$, and $0 < f\,a$ holds exactly when $f\,a \ne 0$, that is, by the second law, when $a \ne 0$.

*$f\,(a^{-1}) = (f\,a)^{-1}$.* First $f\,1 = 1$: $f\,1 \cdot f\,1 = f\,1$, and $f\,1 \ne 0$ because $1 \ne 0$, so dividing by $f\,1$ gives $f\,1 = 1$. If $a = 0$, both sides are $0$, since $0^{-1} = 0$ in both fields. Otherwise $f\,(a^{-1}) \cdot f\,a = f\,(a^{-1} \cdot a) = f\,1 = 1$, and $f\,a \ne 0$, so $f\,(a^{-1}) = (f\,a)^{-1}$.
:::
::::

(def-arch)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-archimedean)
:::
::::

(lem-exnat)=
::::{prf:lemma} exists_nat_ge, exists_nat_gt, exists_int_gt, exists_int_lt
:enumerated: false

Let $\alpha$ be a {term}`commutative ring` with a {term}`partial order` that is {term}`Archimedean` and a {term}`strict ordered ring`. For every $x : \alpha$ there are natural numbers $n$ and $m$ with $x \le \mathtt{natCast}\,n$ and $x < \mathtt{natCast}\,m$, and integers $z$ and $w$ with $x < \mathtt{intCast}\,z$ and $\mathtt{intCast}\,w < x$.

:::{prf:proof}
:enumerated: false
:class: dropdown

The proof uses the laws of the commutative ring and the order, and rewriting with {term}`equality <Equality>`. Since $0 < 1$, the Archimedean property with $y := 1$ gives $n$ with $x \le n \bullet 1$, and $n \bullet 1 = \mathtt{natCast}\,n$ by induction on $n$ (`nsmul_one`). For $m := n + 1$, $\mathtt{natCast}\,(n + 1) = \mathtt{natCast}\,n + 1 > \mathtt{natCast}\,n \ge x$. For $z := \mathtt{ofNat}\,m$, $\mathtt{intCast}\,z = \mathtt{natCast}\,m > x$. Finally, take an integer $z'$ with $-x < \mathtt{intCast}\,z'$, and let $w := -z'$. Then $\mathtt{intCast}\,w = -\mathtt{intCast}\,z' < x$.
:::
::::

(def-floorring)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-floor ring
```
:::
::::

The completeness of $\mathbb R$ is a statement about sets, so the last class needs sets and their bounds.

(def-setdefs)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-set)
:::
::::

(def-bounds)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-upper and lower bounds
```
:::
::::

(def-cclo)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-conditionally complete linear order
```
:::
::::

## Instances on ℕ and ℤ (Mathlib)

Mathlib makes $\mathbb N$ a linear order and $\mathbb Z$ a commutative ring, a linear order and a strict ordered ring, from the operations and theorems of Lean core. The rest of this section uses these instances. Mathlib finds the least natural number and the greatest integer with a property, and from them builds the floor $\lfloor x\rfloor$, the greatest integer below $x$, in every ordered ring that has one. Its proof that $\mathbb R$ is complete computes with floors.

(def-ninst-ord)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number linear order
```
:::
::::

(lem-forallge)=
::::{prf:lemma} exists_forall_ge_and
:enumerated: false

For predicates $p$ and $q$ on $\mathbb N$, ordered by the {term}`natural number linear order`: if $\exists i, \forall j \ge i, p\,j$ and $\exists i, \forall j \ge i, q\,j$, then $\exists i, \forall j \ge i, p\,j \land q\,j$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $i_1$ and $i_2$ be the two indices. By the field `le_total` of the linear order, $i_1 \le i_2$ or $i_2 \le i_1$; let $i$ be $i_2$ in the first case and $i_1$ in the second. Then $i_1 \le i$ and $i_2 \le i$, by the hypothesis of the case and the field `le_refl`. Every $j \ge i$ has $j \ge i_1$ and $j \ge i_2$, by the field `le_trans`, so $p\,j$ and $q\,j$ hold ({term}`conjunction`). Mathlib states the lemma in every directed order, and this chapter uses it on $\mathbb N$, where it combines two "eventually" statements about a sequence.
:::
::::

(def-zinst-ring)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer commutative ring
```
:::
::::

(def-zinst-ord)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer linear order
```
:::
::::

(thm-zsor)=
::::{prf:theorem} Int.instIsStrictOrderedRing
:enumerated: false

$\mathbb Z$, with the {term}`integer commutative ring` and the {term}`integer linear order`, is a {term}`strict ordered ring`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib applies [IsStrictOrderedRing.of_mul_pos](#lem-ofmulpos) to `Int.mul_pos`. The laws of a commutative ring hold by [ℤ as a commutative ring](#thm-zring). The laws of a linear order, translation, $0 \le 1$, $0 \ne 1$ and $0 < a \to 0 < b \to 0 < a \cdot b$ are all part of the [order on ℤ](#thm-zord).
:::
::::

(def-nfind)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-least natural number with a property
```
:::
::::

(lem-nfind)=
::::{prf:lemma} Nat.find_spec, Nat.find_min′
:enumerated: false

For a decidable predicate $p$ on $\mathbb N$ and a proof $h$ of $\exists n, p\,n$: $p\,(\mathtt{Nat.find}\,h)$ holds, and $\mathtt{Nat.find}\,h \le m$ for every $m$ with $p\,m$.

:::{prf:proof}
:enumerated: false
:class: dropdown

`Nat.find h` is the value of `Nat.findX h`, whose property says that $p\,(\mathtt{Nat.find}\,h)$ holds and that $\lnot p\,m$ for every $m < \mathtt{Nat.find}\,h$. The first is `Nat.find_spec`. For the second, let $p\,m$. Then $\lnot(m < \mathtt{Nat.find}\,h)$, so $\mathtt{Nat.find}\,h \le m$ by totality in the [order on ℕ](#thm-nord).
:::
::::

(def-zgreatest)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-greatest integer with a property
```
:::
::::

(lem-intgreatest)=
::::{prf:lemma} Int.exists_greatest_of_bdd
:enumerated: false

For every predicate $P : \mathbb Z \to \mathrm{Prop}$: if there is $b$ with $z \le b$ for every $z$ with $P\,z$, and there is $z$ with $P\,z$, then there is $m$ with $P\,m$ and $z \le m$ for every $z$ with $P\,z$.

:::{prf:proof}
:enumerated: false
:class: dropdown

$P$ is decidable at each integer by {term}`classical decidability <Classical decidability>`. Let $b$ be the bound. Then the {term}`greatest integer with a property` `Int.greatestOfBdd b _ _` is an integer $m$ with $P\,m$ and $z \le m$ for every $z$ with $P\,z$, by its property.
:::
::::

(lem-floor)=
::::{prf:lemma} Int.floor_le, Int.sub_one_lt_floor, Nat.le_ceil
:enumerated: false

In a {term}`floor ring` $\alpha$, for every $a : \alpha$: $\mathtt{intCast}\,\lfloor a\rfloor \le a$, $a - 1 < \mathtt{intCast}\,\lfloor a\rfloor$, and $a \le \mathtt{natCast}\,\lceil a\rceil_+$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Order facts on integers are from [ℤ is a strict ordered ring](#thm-zsor).

*`Int.floor_le`.* The law $z \le \lfloor a\rfloor \leftrightarrow \mathtt{intCast}\,z \le a$ at $z := \lfloor a\rfloor$, with $\lfloor a\rfloor \le \lfloor a\rfloor$.

*`Int.sub_one_lt_floor`.* $\lfloor a\rfloor + 1 \le \lfloor a\rfloor$ fails, since $\lfloor a\rfloor < \lfloor a\rfloor + 1$. So by the same law $\mathtt{intCast}\,(\lfloor a\rfloor + 1) \le a$ fails, and $a < \mathtt{intCast}\,\lfloor a\rfloor + 1$ by totality, since `intCast` maps $+$ and $1$ to $+$ and $1$. Subtracting $1$ gives the claim.

*`Nat.le_ceil`.* Let $n := \lceil a\rceil_+ = \mathtt{toNat}\,\lceil a\rceil$. Since $\mathtt{toNat}\,\lceil a\rceil \le n$, [Int.toNat_le](#lem-tonat) gives $\lceil a\rceil \le \mathtt{ofNat}\,n$, and the law of the ceiling gives $a \le \mathtt{intCast}\,(\mathtt{ofNat}\,n) = \mathtt{natCast}\,n$.
:::
::::

(lem-exfloor)=
::::{prf:lemma} exists_floor′
:enumerated: false

Let $\alpha$ be a nontrivial {term}`commutative ring` with a {term}`partial order`, with the order laws of an ordered ring, and let $x : \alpha$. If there are integers $n$ and $m$ with $\mathtt{intCast}\,n \le x$ and $x \le \mathtt{intCast}\,m$, then there is an integer $f$ with $z \le f \leftrightarrow \mathtt{intCast}\,z \le x$ for every integer $z$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Order facts and algebra on integers are from the [order on ℤ](#thm-zord) and [ℤ is a strict ordered ring](#thm-zsor). Mathlib picks the upper bound $m$ with `Classical.indefiniteDescription` ({term}`Classical choose`), and decides $\mathtt{intCast}\,z \le x$ by {term}`classical decidability <Classical decidability>`.

Let $P\,z :\Leftrightarrow \mathtt{intCast}\,z \le x$. Then $P\,n$ holds, and $P\,z \to z \le m$: otherwise $m < z$, so $m + 1 \le z$, and `intCast` keeps $\le$ (it maps $z - (m + 1) = \mathtt{ofNat}\,k$ to $\mathtt{natCast}\,k$, which is nonnegative because $0 \le 1$), so $\mathtt{intCast}\,m + 1 \le \mathtt{intCast}\,z \le x \le \mathtt{intCast}\,m$, which gives $1 \le 0$; with $0 \le 1$ that makes $0 = 1$, but $\alpha$ is nontrivial. Let $f$ be the {term}`greatest integer with a property` `Int.greatestOfBdd m _ _` for $P$.

If $P\,z$, then $z \le f$ by the property of $f$. Conversely, if $z \le f$, then $\mathtt{intCast}\,z \le \mathtt{intCast}\,f$, because `intCast` keeps $\le$, and $\mathtt{intCast}\,f \le x$ since $P\,f$.
:::
::::

## Instances on ℚ (Mathlib)

Here the classes of the previous section meet the rational numbers of Lean core. Each instance fills in the fields of a class with the operations on $\mathbb Q$ and with the theorems proved about them, so the work of this section is mostly to match the laws of the class with those theorems.

(def-inst-ring)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational commutative ring
```

The laws of a commutative ring are those of [ℚ as a commutative ring](#thm-qring). The laws of the scalar multiples and casts follow from them. `ofNat (succ n) = ofNat n + 1` is the definition of {term}`integer addition`, so `natCast (succ n) = ofInt (ofNat n + 1) = natCast n + 1`. `zsmul (ofNat n) q` is `natCast n · q = nsmul n q`. `zsmul (negSucc n) q` is $\mathtt{ofInt}\,(-\mathtt{ofNat}\,(\mathrm{succ}\,n)) \cdot q = -(\mathtt{natCast}\,(\mathrm{succ}\,n) \cdot q)$. The powers satisfy $q^{\mathrm{zero}} = 1$ and $q^{\mathrm{succ}\,n} = q^n \cdot q$.
:::
::::

(def-inst-field)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational field
```

The laws are those of [ℚ as a field](#thm-qfield), with $0 \ne 1$ for $\exists\,a\,b, a \ne b$, and the power laws of [ℚ as a commutative ring](#thm-qring) for `zpow`. For `nnratCast`, a rational $q \ge 0$ has $0 \le q.\mathrm{num}$, by [Rat.blt compares cross products](#lem-rblt), since $q - 0 = q$. So $q.\mathrm{num}$ is `ofNat` of a natural number, by the definition of the {term}`integer order`, and that number is `natAbs q.num`. So `natCast (natAbs q.num)` is `ofInt q.num`, and the law for `nnratCast` becomes the law for `ratCast`.
:::
::::

(def-inst-ord)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational linear order
```

The laws are the [order on ℚ](#thm-qord).
:::
::::

(thm-qsor)=
::::{prf:theorem} $\mathbb Q$ is a strict ordered ring
:enumerated: false

$\mathbb Q$, with the instances `CommRing ℚ` and `LinearOrder ℚ`, is a {term}`strict ordered ring`.

:::{prf:proof}
:enumerated: false
:class: dropdown

We check the four hypotheses of [IsStrictOrderedRing.of_mul_pos](#lem-ofmulpos). Translation ($a \le b \to c + a \le c + b$) and $0 \le 1$ are part of the [order on ℚ](#thm-qord), and $0 \ne 1$ is part of [ℚ as a field](#thm-qfield).

Let $0 < a$ and $0 < b$. Then $0 \le a$ and $0 \le b$, so $0 \le a \cdot b$ by the order on ℚ. If $a \cdot b \le 0$, then $a \cdot b = 0$ by antisymmetry. Since $b \ne 0$ (otherwise $b \le 0$, by reflexivity), ℚ as a field gives $b \cdot b^{-1} = 1$, and then $a = a \cdot (b \cdot b^{-1}) = (a \cdot b) \cdot b^{-1} = 0 \cdot b^{-1} = 0$, by [ℚ as a commutative ring](#thm-qring). That contradicts $0 < a$, because $0 \le 0$. So $\lnot(a \cdot b \le 0)$, and $0 < a \cdot b$.
:::
::::

(def-abs)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-lattice absolute value
```
:::
::::

(lem-abs)=
::::{prf:lemma} abs_lt, abs_of_nonneg, abs_of_nonpos, abs_max_sub_max_le_max, abs_min_sub_min_le_max
:enumerated: false

For all $a, b, c, d : \mathbb Q$: $\mathrm{abs}\,a < b \leftrightarrow -b < a \land a < b$; $0 \le a \to \mathrm{abs}\,a = a$; $a \le 0 \to \mathrm{abs}\,a = -a$; $\mathrm{abs}\,(\max a\,b - \max c\,d) \le \max\,(\mathrm{abs}\,(a - c))\,(\mathrm{abs}\,(b - d))$, and the same with $\min$ in place of $\max$ on the left.

:::{prf:proof}
:enumerated: false
:class: dropdown

On $\mathbb Q$, $\mathrm{abs}\,a = \max a\,(-a)$ ({term}`lattice absolute value`). Order facts are from the [order on ℚ](#thm-qord), algebra from [ℚ as a commutative ring](#thm-qring), and adding inequalities ($x \le y$ and $u \le v$ give $x + u \le y + v$, and the same with one $<$) from [ℚ is a strict ordered ring](#thm-qsor). The facts about $\max$ and $\min$ are [le_max_left, max_le and the others](#lem-maxmin). In particular $x \le y$ holds exactly when $-y \le -x$, and $x < y$ exactly when $-y < -x$, by adding $-x + -y$ to both sides.

*`abs_of_nonneg`.* If $0 \le a$, then $-a \le 0 \le a$, so $\max a\,(-a) \le a$ by `max_le`, and $a \le \max a\,(-a)$ by `le_max_left`. Antisymmetry gives $\mathrm{abs}\,a = a$. *`abs_of_nonpos`* is the same with $-a$ in place of $a$, since $a \le 0 \le -a$.

*`abs_lt`.* If $\mathrm{abs}\,a < b$, then $a \le \mathrm{abs}\,a < b$ and $-a \le \mathrm{abs}\,a < b$, by `le_max_left` and `le_max_right`, and $-a < b$ gives $-b < a$. Conversely, $a < b$ and $-a < b$ give $\max a\,(-a) < b$ by `max_lt`.

*`abs_max_sub_max_le_max`.* Let $M := \max\,(\mathrm{abs}\,(a - c))\,(\mathrm{abs}\,(b - d))$. Then $a - c \le M$ and $b - d \le M$, by `le_max_left` and `le_max_right`, so $a = (a - c) + c \le M + \max c\,d$ and $b \le M + \max c\,d$, and `max_le` gives $\max a\,b \le M + \max c\,d$, that is, $\max a\,b - \max c\,d \le M$. Since $\mathrm{abs}\,(c - a) = \mathrm{abs}\,(a - c)$ and $\mathrm{abs}\,(d - b) = \mathrm{abs}\,(b - d)$ (the absolute value of a number and of its negative are the same $\max$), the same argument with $a, b$ and $c, d$ exchanged gives $-(\max a\,b - \max c\,d) \le M$. So $\mathrm{abs}\,(\max a\,b - \max c\,d) \le M$, by `max_le`. *`abs_min_sub_min_le_max`* is the same with $\min$. Since $c - a \le M$ and $d - b \le M$, we get $\min c\,d - M \le c - M \le a$ and $\min c\,d - M \le d - M \le b$, by `min_le_left` and `min_le_right`, so `le_min` gives $\min c\,d - M \le \min a\,b$, that is, $\min c\,d - \min a\,b \le M$. Exchanging the pairs gives $\min a\,b - \min c\,d \le M$.
:::
::::

(thm-absabv)=
::::{prf:theorem} abs_isAbsoluteValue
:enumerated: false

The function $\mathrm{abs} : \mathbb Q \to \mathbb Q$ is an {term}`absolute value`: for all $x, y : \mathbb Q$, $0 \le \mathrm{abs}\,x$, $\mathrm{abs}\,x = 0 \leftrightarrow x = 0$, $\mathrm{abs}\,(x + y) \le \mathrm{abs}\,x + \mathrm{abs}\,y$, and $\mathrm{abs}\,(x \cdot y) = \mathrm{abs}\,x \cdot \mathrm{abs}\,y$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib proves the four laws in every linearly ordered field, as `abs_nonneg`, `abs_eq_zero`, `abs_add_le` and `abs_mul`; here they are at $\mathbb Q$. Order facts are from the [order on ℚ](#thm-qord), algebra from [ℚ as a commutative ring](#thm-qring), and adding and multiplying inequalities from [ℚ is a strict ordered ring](#thm-qsor). By totality, $0 \le x$ or $x \le 0$, and then $\mathrm{abs}\,x = x$ or $\mathrm{abs}\,x = -x$ by [abs_of_nonneg and abs_of_nonpos](#lem-abs).

*`abs_nonneg`.* If $0 \le x$, then $\mathrm{abs}\,x = x \ge 0$. If $x \le 0$, then $\mathrm{abs}\,x = -x \ge 0$.

*`abs_eq_zero`.* $\mathrm{abs}\,0 = \max 0\,(-0) = \max 0\,0 = 0$, by [evaluating if-then-else](#lem-ite). Conversely, if $\mathrm{abs}\,x = 0$, then $x = 0$ or $-x = 0$ in the two cases, so $x = 0$.

*`abs_add_le`.* $x \le \mathrm{abs}\,x$ and $-x \le \mathrm{abs}\,x$ by [le_max_left and le_max_right](#lem-maxmin), and likewise for $y$. Adding gives $x + y \le \mathrm{abs}\,x + \mathrm{abs}\,y$ and $-(x + y) = -x + -y \le \mathrm{abs}\,x + \mathrm{abs}\,y$, so $\max\,(x + y)\,(-(x + y)) \le \mathrm{abs}\,x + \mathrm{abs}\,y$ by `max_le`.

*`abs_mul`.* In each of the four cases for the signs of $x$ and $y$, the product $x y$ has the sign that the cases give it, since a product of two nonnegative elements is nonnegative and $(-x) y = -(x y)$. For example, if $x \le 0 \le y$, then $0 \le (-x) y = -(x y)$, so $x y \le 0$, and $\mathrm{abs}\,(x y) = -(x y) = (-x) \cdot y = \mathrm{abs}\,x \cdot \mathrm{abs}\,y$. The other cases are the same.
:::
::::

(def-qfloor)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational floor ring
```
:::
::::

(lem-archiff)=
::::{prf:lemma} archimedean_iff_nat_lt, archimedean_iff_rat_lt, archimedean_iff_rat_le
:enumerated: false

Let $K$ be a {term}`field` with a {term}`linear order` that is a {term}`strict ordered ring`. These are equivalent: $K$ is {term}`Archimedean`; for every $x : K$ there is $n : \mathbb N$ with $x < \mathtt{natCast}\,n$; for every $x : K$ there is $q : \mathbb Q$ with $x < \mathtt{ratCast}\,q$; for every $x : K$ there is $q : \mathbb Q$ with $x \le \mathtt{ratCast}\,q$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Manipulations in $K$ use the laws of its classes. The cast $\mathbb Q \to K$ keeps $\le$ (`Rat.cast_le`): $\mathtt{ratCast}\,q = \mathtt{intCast}\,q.\mathrm{num} / \mathtt{natCast}\,q.\mathrm{den}$, and comparing two such quotients in $K$ comes down to comparing cross products of integers, as the [order on ℚ](#thm-qord) does in $\mathbb Q$, with [ℚ is a strict ordered ring](#thm-qsor) for the algebra of inequalities.

*Archimedean gives natural numbers* by [exists_nat_gt](#lem-exnat). *Natural numbers give Archimedean.* Let $0 < y$, and take $n$ with $x / y < \mathtt{natCast}\,n$. Multiplying by $y > 0$ gives $x < \mathtt{natCast}\,n \cdot y = n \bullet y$, so $x \le n \bullet y$.

*Natural numbers give rationals*, since $\mathtt{natCast}\,n = \mathtt{ratCast}\,(\mathtt{natCast}\,n)$. *Rationals give natural numbers.* Take $q$ with $x < \mathtt{ratCast}\,q$, and let $n := \lceil q\rceil_+$, the natural ceiling for the {term}`rational floor ring`. By [Nat.le_ceil](#lem-floor), $q \le \mathtt{natCast}\,n$ in $\mathbb Q$, so $\mathtt{ratCast}\,q \le \mathtt{natCast}\,n$ by `Rat.cast_le`, and $x < \mathtt{natCast}\,n$.

*Rationals with $<$ give rationals with $\le$*, since $<$ implies $\le$. *Conversely*, take $q$ with $x + 1 \le \mathtt{ratCast}\,q$. Then $x < x + 1 \le \mathtt{ratCast}\,q$.
:::
::::
