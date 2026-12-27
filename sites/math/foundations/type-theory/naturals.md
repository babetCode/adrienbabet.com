---
title: "ℕ: Nat (Lean core)"
subtitle: "The natural numbers as an inductive type"
label: page-type-theory-natural-numbers
# subject: "Type theory"
description: "Lean's natural numbers, built as an inductive type, with induction, recursion, arithmetic, the order, decidable equality and order, division with remainder, the greatest common divisor and coprimality, all proved from the recursor."
---

The natural numbers are an inductive type, and everything about them comes from its recursor: functions are defined by recursion and facts are proved by induction. Lean writes the numerals $0, 1, 2, \ldots$ for `zero`, `succ zero`, `succ (succ zero)`, …, and this chapter uses both forms.

(type-theory-def-natural-number)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number in lean
```
:::
::::

(type-theory-theorem-induction)=
::::{prf:theorem} Induction {topics}`Mathematical induction; in Lean`
:enumerated: false

For every predicate $P : \mathbb N \to \mathrm{Prop}$: if $P\,\mathrm{zero}$, and $P\,n$ implies $P\,(\mathrm{succ}\,n)$ for every $n : \mathbb N$, then $P\,n$ for every $n : \mathbb N$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $z$ be the proof of $P\,\mathrm{zero}$ and $s$ the function that turns $n$ and a proof of $P\,n$ into a proof of $P\,(\mathrm{succ}\,n)$. The recursor of the {term}`natural numbers <Natural number in Lean>`, applied to the family $C := P$, gives `Nat.rec z s : (n : ℕ) → P n`, which is the claim.
:::
::::

The same recursor, with a family of values in place of a family of proofs, defines functions on $\mathbb N$.

(type-theory-theorem-recursion)=
::::{prf:theorem} Recursion {topics}`Recursion; in Lean`
:enumerated: false

For every type $\alpha$, every $a : \alpha$ and every $h : \mathbb N \to \alpha \to \alpha$, exactly one function $f : \mathbb N \to \alpha$ has $f\,\mathrm{zero} = a$ and $f\,(\mathrm{succ}\,n) = h\,n\,(f\,n)$ for every $n : \mathbb N$, namely `Nat.rec a h`.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Existence.* Let $f :=$ `Nat.rec a h`, the recursor of the {term}`natural numbers <Natural number in Lean>` for the family $C\,n := \alpha$. Its computation rules give $f\,\mathrm{zero} \equiv a$ and $f\,(\mathrm{succ}\,n) \equiv h\,n\,(f\,n)$, so both equations hold by `Eq.refl`, the constructor of {term}`equality <Equality in Lean>`.

*Uniqueness.* Let $g : \mathbb N \to \alpha$ satisfy the same two equations. Then $g\,n = f\,n$ for every $n$, by [induction](#type-theory-theorem-induction) on $n$: $g\,\mathrm{zero} = a \equiv f\,\mathrm{zero}$, and if $g\,n = f\,n$, then $g\,(\mathrm{succ}\,n) = h\,n\,(g\,n) = h\,n\,(f\,n) \equiv f\,(\mathrm{succ}\,n)$, by parts 2 and 3 of the [equality laws](#type-theory-lemma-equality-laws). So $g = f$ by [funext](#type-theory-theorem-function-extensionality).
:::
::::

(type-theory-def-natural-number-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number order in lean
```
:::
::::

(type-theory-def-natural-number-strict-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number strict order in lean
```
:::
::::

(type-theory-def-natural-number-addition)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number addition in lean
```
:::
::::

(type-theory-def-predecessor)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-predecessor in lean
```
:::
::::

(type-theory-def-natural-number-subtraction)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number subtraction in lean
```
:::
::::

The subtraction is truncated: $m - n = \mathrm{zero}$ whenever $m \le n$, by part 3 of the [order on ℕ](#type-theory-theorem-natural-number-order) below, so that $3 - 5 = 0$.

(type-theory-def-natural-number-multiplication)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number multiplication in lean
```
:::
::::

(type-theory-lemma-recursion-equations)=
::::{prf:lemma} Recursion equations for $+$ and $\cdot$ {topics}`Natural number; arithmetic in Lean`
:enumerated: false

For all $m, n : \mathbb N$: $m + 0 = m$, $m + (n + 1) = (m + n) + 1$, $m \cdot 0 = 0$ and $m \cdot (n + 1) = m \cdot n + m$.

:::{prf:proof}
:enumerated: false
:class: dropdown

The numeral $0$ is $\mathrm{zero}$, and $n + 1 \equiv \mathrm{succ}\,n$ for every $n$, because $n + \mathrm{succ}\,\mathrm{zero} \equiv \mathrm{succ}\,(n + \mathrm{zero}) \equiv \mathrm{succ}\,n$ by the definition of {term}`addition <Natural number addition in Lean>`. So, by that definition and the definition of {term}`multiplication <Natural number multiplication in Lean>`, $m + 0 \equiv m$, $m + (n + 1) \equiv \mathrm{succ}\,(m + n) \equiv (m + n) + 1$, $m \cdot 0 \equiv \mathrm{zero}$ and $m \cdot (n + 1) \equiv m \cdot n + m$. Each equation then holds by `Eq.refl`, the constructor of {term}`equality <Equality in Lean>`.
:::
::::

(type-theory-lemma-successor-injective)=
::::{prf:lemma} succ is injective {topics}`Natural number; successor in Lean`
:enumerated: false

For all $m, n : \mathbb N$, $\mathrm{succ}\,m = \mathrm{succ}\,n$ implies $m = n$, and $\mathrm{succ}\,n \ne \mathrm{zero}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $g :=$ `Nat.rec zero (fun n _ ↦ n)`, so that $g\,(\mathrm{succ}\,n) \equiv n$ by the computation rule of the {term}`natural numbers <Natural number in Lean>`. If $\mathrm{succ}\,m = \mathrm{succ}\,n$, then $g\,(\mathrm{succ}\,m) = g\,(\mathrm{succ}\,n)$ by part 3 of the [equality laws](#type-theory-lemma-equality-laws), and that is $m = n$.

For the second claim, let $P :=$ `Nat.rec False (fun _ _ ↦ zero = zero)`, a proposition for each natural number, with $P\,\mathrm{zero} \equiv$ `False` and $P\,(\mathrm{succ}\,n) \equiv (\mathrm{zero} = \mathrm{zero})$. Suppose $\mathrm{succ}\,n = \mathrm{zero}$. `Eq.refl zero` is a proof of $P\,(\mathrm{succ}\,n)$, and part 4 of the equality laws turns it into a proof of $P\,\mathrm{zero}$, which is `False`. So $\mathrm{succ}\,n \ne \mathrm{zero}$, by the definition of {term}`negation <Negation in Lean>`.
:::
::::

(type-theory-theorem-natural-number-arithmetic)=
::::{prf:theorem} Arithmetic on $\mathbb N$ {topics}`Natural number; arithmetic in Lean`
:enumerated: false

For all $k, m, n : \mathbb N$:

1. $+$ and $\cdot$ are associative and commutative, and $k \cdot (m + n) = k \cdot m + k \cdot n$ and $(m + n) \cdot k = m \cdot k + n \cdot k$;
2. $m + k = n + k$ implies $m = n$, and $m + n = \mathrm{zero}$ implies $m = \mathrm{zero}$;
3. $n - n = \mathrm{zero}$ and $(m + k) - (n + k) = m - n$;
4. $n - m = \mathrm{zero}$ implies $m = n + (m - n)$, and $n - m = \mathrm{succ}\,k$ implies $n = m + \mathrm{succ}\,k$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step is by [induction](#type-theory-theorem-induction) on the variable named, and uses the defining equations of {term}`addition <Natural number addition in Lean>`, {term}`multiplication <Natural number multiplication in Lean>`, {term}`subtraction <Natural number subtraction in Lean>` and the {term}`predecessor <Predecessor in Lean>`, which hold by $\equiv$. Rewriting with an equation already proved uses the [equality laws](#type-theory-lemma-equality-laws).

*Addition.* (a) $\mathrm{zero} + n = n$, by induction on $n$: $\mathrm{zero} + \mathrm{zero} \equiv \mathrm{zero}$, and $\mathrm{zero} + \mathrm{succ}\,n \equiv \mathrm{succ}\,(\mathrm{zero} + n) = \mathrm{succ}\,n$. (b) $\mathrm{succ}\,m + n = \mathrm{succ}\,(m + n)$, by induction on $n$: both sides of the step are $\mathrm{succ}$ applied to the two sides of the previous case. (c) $m + n = n + m$, by induction on $n$: the base case is (a), and $m + \mathrm{succ}\,n \equiv \mathrm{succ}\,(m + n) = \mathrm{succ}\,(n + m) = \mathrm{succ}\,n + m$ by (b). (d) $(k + m) + n = k + (m + n)$, by induction on $n$, where the step is $\mathrm{succ}$ of the previous case. (e) $m + k = n + k$ implies $m = n$ (Lean's `Nat.add_right_cancel`): by (c) the hypothesis is $k + m = k + n$, and we cancel $k$ on the left (`Nat.add_left_cancel`) by induction on $k$. For zero, (a) turns $\mathrm{zero} + m = \mathrm{zero} + n$ into $m = n$. For $\mathrm{succ}\,k$, (b) turns $\mathrm{succ}\,k + m = \mathrm{succ}\,k + n$ into $\mathrm{succ}\,(k + m) = \mathrm{succ}\,(k + n)$, so $k + m = k + n$ because [succ is injective](#type-theory-lemma-successor-injective), and $m = n$ by the induction hypothesis. (f) If $m + n = \mathrm{zero}$, then $n$ is zero or a successor. If $n = \mathrm{zero}$, then $m \equiv m + \mathrm{zero} = \mathrm{zero}$. If $n = \mathrm{succ}\,n'$, then $\mathrm{succ}\,(m + n') = \mathrm{zero}$, which is impossible because $\mathrm{succ}\,(m + n') \ne \mathrm{zero}$, so `False.rec` gives $m = \mathrm{zero}$.

*Multiplication.* (g) $\mathrm{zero} \cdot n = \mathrm{zero}$, by induction on $n$: $\mathrm{zero} \cdot \mathrm{succ}\,n \equiv \mathrm{zero} \cdot n + \mathrm{zero} \equiv \mathrm{zero} \cdot n = \mathrm{zero}$. (h) $\mathrm{succ}\,m \cdot n = m \cdot n + n$, by induction on $n$: $\mathrm{succ}\,m \cdot \mathrm{succ}\,n \equiv \mathrm{succ}\,m \cdot n + \mathrm{succ}\,m = (m \cdot n + n) + \mathrm{succ}\,m \equiv \mathrm{succ}\,((m \cdot n + n) + m)$, and $m \cdot \mathrm{succ}\,n + \mathrm{succ}\,n \equiv \mathrm{succ}\,((m \cdot n + m) + n)$, and $(m \cdot n + n) + m = (m \cdot n + m) + n$ by (c) and (d). (i) $m \cdot n = n \cdot m$, by induction on $n$: $m \cdot \mathrm{zero} \equiv \mathrm{zero} = \mathrm{zero} \cdot m$ by (g), and $m \cdot \mathrm{succ}\,n \equiv m \cdot n + m = n \cdot m + m = \mathrm{succ}\,n \cdot m$ by (h). (j) $k \cdot (m + n) = k \cdot m + k \cdot n$, by induction on $k$: for zero, all three products are zero by (g); for $\mathrm{succ}\,k$, (h) gives $\mathrm{succ}\,k \cdot (m + n) = k \cdot (m + n) + (m + n) = (k \cdot m + k \cdot n) + (m + n)$, which is $(k \cdot m + m) + (k \cdot n + n) = \mathrm{succ}\,k \cdot m + \mathrm{succ}\,k \cdot n$ by (c), (d) and (h). The distributive law on the right follows from (i) and (j). (k) $(k \cdot m) \cdot n = k \cdot (m \cdot n)$, by induction on $n$: $(k \cdot m) \cdot \mathrm{succ}\,n \equiv (k \cdot m) \cdot n + k \cdot m = k \cdot (m \cdot n) + k \cdot m = k \cdot (m \cdot n + m) \equiv k \cdot (m \cdot \mathrm{succ}\,n)$, using (j). These are Lean's `Nat.zero_mul`, `Nat.succ_mul`, `Nat.mul_comm`, `Nat.left_distrib`, `Nat.right_distrib` and `Nat.mul_assoc`, proved in that order.

*Subtraction.* (l) $\mathrm{zero} - n = \mathrm{zero}$, by induction on $n$: $\mathrm{zero} - \mathrm{succ}\,n \equiv \mathrm{pred}\,(\mathrm{zero} - n) = \mathrm{pred}\,\mathrm{zero} \equiv \mathrm{zero}$. (m) $\mathrm{succ}\,m - \mathrm{succ}\,n = m - n$, by induction on $n$: $\mathrm{succ}\,m - \mathrm{succ}\,\mathrm{zero} \equiv \mathrm{pred}\,(\mathrm{succ}\,m) \equiv m \equiv m - \mathrm{zero}$, and $\mathrm{succ}\,m - \mathrm{succ}\,(\mathrm{succ}\,n) \equiv \mathrm{pred}\,(\mathrm{succ}\,m - \mathrm{succ}\,n) = \mathrm{pred}\,(m - n) \equiv m - \mathrm{succ}\,n$. (n) $n - n = \mathrm{zero}$, by induction on $n$, using (m). (o) $(m + k) - (n + k) = m - n$, by induction on $k$: $(m + \mathrm{succ}\,k) - (n + \mathrm{succ}\,k) \equiv \mathrm{succ}\,(m + k) - \mathrm{succ}\,(n + k)$, which is $(m + k) - (n + k)$ by (m).

*Part 4.* (p) We prove "$n - m = \mathrm{zero}$ implies $m = n + (m - n)$" for every $m$, by induction on $n$. For $n = \mathrm{zero}$: $\mathrm{zero} + (m - \mathrm{zero}) \equiv \mathrm{zero} + m = m$ by (a). For $\mathrm{succ}\,n$: if $m = \mathrm{zero}$, then the hypothesis says $\mathrm{succ}\,n = \mathrm{zero}$, which is impossible. If $m = \mathrm{succ}\,m'$, then the hypothesis and (m) give $n - m' = \mathrm{zero}$, so $m' = n + (m' - n)$ by the induction hypothesis, and $\mathrm{succ}\,m' = \mathrm{succ}\,(n + (m' - n)) = \mathrm{succ}\,n + (m' - n) = \mathrm{succ}\,n + (\mathrm{succ}\,m' - \mathrm{succ}\,n)$ by (b) and (m). (q) We prove "$n - m = \mathrm{succ}\,k$ implies $n = m + \mathrm{succ}\,k$" for every $n$, by induction on $m$. For $m = \mathrm{zero}$: $n \equiv n - \mathrm{zero} = \mathrm{succ}\,k = \mathrm{zero} + \mathrm{succ}\,k$ by (a). For $\mathrm{succ}\,m$: if $n = \mathrm{zero}$, then $\mathrm{zero} - \mathrm{succ}\,m = \mathrm{zero}$ by (l), which cannot equal $\mathrm{succ}\,k$. If $n = \mathrm{succ}\,n'$, then $n' - m = \mathrm{succ}\,k$ by (m), so $n' = m + \mathrm{succ}\,k$ by the induction hypothesis, and $\mathrm{succ}\,n' = \mathrm{succ}\,m + \mathrm{succ}\,k$ by (b).
:::
::::

(type-theory-theorem-natural-number-order)=
::::{prf:theorem} Order on $\mathbb N$ {topics}`Natural number; order in Lean`
:enumerated: false

For all $m, n : \mathbb N$:

1. $\le$ is reflexive, transitive and antisymmetric, $\mathrm{zero} \le n$, $m \le n$ implies $m = n \lor m < n$, and $m < n \lor n \le m$, so $\le$ is total;
2. $\mathrm{succ}\,m \le \mathrm{succ}\,n$ if and only if $m \le n$, $\lnot(\mathrm{succ}\,n \le \mathrm{zero})$ and $\lnot(\mathrm{succ}\,n \le n)$;
3. $m \le n$ implies $n = m + (n - m)$ and $m - n = \mathrm{zero}$, and $\mathrm{zero} < m$ and $m \le n$ imply $n - m < n$.

:::{prf:proof}
:enumerated: false
:class: dropdown

The recursor of the {term}`order <Natural number order in Lean>`, `Nat.le.rec`, proves a property of every $m$ with $n \le m$ from the property of $n$ (the case `refl`) and a step from $m$ to $\mathrm{succ}\,m$ (the case `step`). We call that induction on the proof of $n \le m$.

*Part 1.* Reflexivity is `Nat.le.refl`. For transitivity, let $a \le b$; we show $b \le c \to a \le c$ by induction on the proof of $b \le c$: the case `refl` is $a \le b$ itself, and `step` turns $a \le c$ into $a \le \mathrm{succ}\,c$. $\mathrm{zero} \le n$ holds by [induction](#type-theory-theorem-induction) on $n$, using `refl` and `step`. The rest of part 1 comes after part 2.

*Part 2.* If $m \le n$, then $\mathrm{succ}\,m \le \mathrm{succ}\,n$, by induction on the proof of $m \le n$. For the converse, first $\mathrm{pred}\,k \le k$ for every $k$: $\mathrm{pred}\,\mathrm{zero} \equiv \mathrm{zero}$, and $\mathrm{pred}\,(\mathrm{succ}\,j) \equiv j \le \mathrm{succ}\,j$ by `step` ({term}`predecessor <Predecessor in Lean>`). Then $\mathrm{succ}\,m \le k$ implies $m \le \mathrm{pred}\,k$, by induction on the proof: for `refl`, $\mathrm{pred}\,(\mathrm{succ}\,m) \equiv m$; for `step`, $m \le \mathrm{pred}\,k \le k \equiv \mathrm{pred}\,(\mathrm{succ}\,k)$. Taking $k := \mathrm{succ}\,n$ gives $m \le n$. Finally, $\mathrm{succ}\,n \le k$ implies $k \ne \mathrm{zero}$, by induction on the proof, because both $\mathrm{succ}\,n$ and $\mathrm{succ}\,k$ differ from zero ([succ is injective](#type-theory-lemma-successor-injective)). So $\lnot(\mathrm{succ}\,n \le \mathrm{zero})$.

*The rest of part 1.* Recall that $m < n$ is $\mathrm{succ}\,m \le n$, by the definition of the {term}`strict order <Natural number strict order in Lean>`. First, $m \le n$ implies $m = n \lor m < n$ (Lean's `Nat.eq_or_lt_of_le`), by induction on $m$ for every $n$, with cases on $n$. If both are zero, $m = n$. If $m = \mathrm{zero}$ and $n = \mathrm{succ}\,n'$, then $\mathrm{succ}\,\mathrm{zero} \le \mathrm{succ}\,n'$ by part 2, since $\mathrm{zero} \le n'$, so $m < n$. If $m = \mathrm{succ}\,m'$ and $n = \mathrm{zero}$, the hypothesis $\mathrm{succ}\,m' \le \mathrm{zero}$ is impossible by part 2. If $m = \mathrm{succ}\,m'$ and $n = \mathrm{succ}\,n'$, then $m' \le n'$ by part 2, so $m' = n'$ or $\mathrm{succ}\,m' \le n'$ by the induction hypothesis. In the first case $m = n$ by the [equality laws](#type-theory-lemma-equality-laws), and in the second $\mathrm{succ}\,m \le \mathrm{succ}\,n'$ by part 2, which is $m < n$.

Next, $m < n \lor n \le m$ (Lean's `Nat.lt_or_ge`), by induction on $n$. For zero, $\mathrm{zero} \le m$. For $\mathrm{succ}\,n$: if $m < n$, that is $\mathrm{succ}\,m \le n$, then $\mathrm{succ}\,m \le \mathrm{succ}\,n$ by `step`, so $m < \mathrm{succ}\,n$. If $n \le m$, then $n = m$ or $n < m$ by the previous claim. If $n = m$, then $m < \mathrm{succ}\,n$, which is `refl` rewritten with the equality laws. If $n < m$, then $\mathrm{succ}\,n \le m$. Totality (`Nat.le_total`) follows: if $m < n$, then $m \le \mathrm{succ}\,m \le n$ by `step`, `refl` and transitivity.

Antisymmetry (`Nat.le_antisymm`) uses the last claim of part 2, $\lnot(\mathrm{succ}\,n \le n)$ (`Nat.not_succ_le_self`), which holds by induction on $n$: for zero it is $\lnot(\mathrm{succ}\,\mathrm{zero} \le \mathrm{zero})$, and $\mathrm{succ}\,(\mathrm{succ}\,n) \le \mathrm{succ}\,n$ would give $\mathrm{succ}\,n \le n$. Let $m \le n$ and $n \le m$. We take cases on the proof of $m \le n$. For `refl`, $m = m$. For `step`, $n = \mathrm{succ}\,n'$ with $m \le n'$, so $\mathrm{succ}\,m \le \mathrm{succ}\,n' = n \le m$ by part 2 and transitivity, which is impossible.

*Part 3.* We show $m + (n - m) = n$ whenever $m \le n$ (Lean's `Nat.add_sub_of_le`), by induction on $m$ for every $n$. Here we use from [arithmetic on ℕ](#type-theory-theorem-natural-number-arithmetic) that $\mathrm{zero} + k = k$ and $\mathrm{succ}\,j + k = \mathrm{succ}\,(j + k) = j + \mathrm{succ}\,k$ (by commutativity and the definition of {term}`addition <Natural number addition in Lean>`), and $\mathrm{succ}\,a - \mathrm{succ}\,b = a - b$ (the case $k := \mathrm{succ}\,\mathrm{zero}$ of $(m + k) - (n + k) = m - n$). For zero, $\mathrm{zero} + (n - \mathrm{zero}) \equiv \mathrm{zero} + n = n$. For $\mathrm{succ}\,m$, let $\mathrm{succ}\,m \le n$. Then $m \le n$, by `step`, `refl` and transitivity. Also $n - m \ne \mathrm{zero}$ (`Nat.sub_ne_zero_of_lt`), because $j < k$ implies $k - j \ne \mathrm{zero}$, by induction on $j$ for every $k$: if $j = \mathrm{zero}$, then $k \ne \mathrm{zero}$ by part 2, and $k - \mathrm{zero} \equiv k$; if $j = \mathrm{succ}\,j'$, then $k = \mathrm{succ}\,k'$ with $j' < k'$, by part 2, and $k - j = k' - j'$. So $n - m = \mathrm{succ}\,d$ for some $d$, and $n - \mathrm{succ}\,m \equiv \mathrm{pred}\,(n - m) = d$. Hence $\mathrm{succ}\,m + (n - \mathrm{succ}\,m) = \mathrm{succ}\,m + d = m + \mathrm{succ}\,d = m + (n - m) = n$, by the induction hypothesis. By commutativity, $n = m + (n - m)$.

Next, $m \le n$ implies $m - n = \mathrm{zero}$ (Lean's `Nat.sub_eq_zero_of_le`). Lean first writes $n = m + k$ for some $k$ (`Nat.le.dest`), by induction on $m$ for every $n$, with cases on $n$. If both are zero, $k := \mathrm{zero}$. If $m = \mathrm{zero}$ and $n = \mathrm{succ}\,n'$, then $k := \mathrm{succ}\,n'$, since $\mathrm{zero} + \mathrm{succ}\,n' = \mathrm{succ}\,n'$. If $m = \mathrm{succ}\,m'$ and $n = \mathrm{zero}$, the hypothesis is impossible by part 2. If $m = \mathrm{succ}\,m'$ and $n = \mathrm{succ}\,n'$, then $m' \le n'$ by part 2, so $m' + k = n'$ for some $k$ by the induction hypothesis, and $\mathrm{succ}\,m' + k = \mathrm{succ}\,(m' + k) = \mathrm{succ}\,n'$. Then $m - n = m - (m + k) = \mathrm{zero}$ (`Nat.sub_self_add`): $m - (m + k) = (\mathrm{zero} + m) - (k + m) = \mathrm{zero} - k$ by arithmetic on ℕ, and $\mathrm{zero} - k = \mathrm{zero}$ by induction on $k$, since $\mathrm{zero} - \mathrm{succ}\,k \equiv \mathrm{pred}\,(\mathrm{zero} - k) = \mathrm{pred}\,\mathrm{zero} \equiv \mathrm{zero}$.

For the last claim, $\mathrm{zero} < m$ is $\mathrm{succ}\,\mathrm{zero} \le m$, so $m \ne \mathrm{zero}$ by part 2, and $m = \mathrm{succ}\,m'$. In the same way $n = \mathrm{succ}\,n'$, and $m' \le n'$ by part 2. Now $n - m = (n' + 1) - (m' + 1) = n' - m'$ by arithmetic on ℕ, since $k + 1 \equiv \mathrm{succ}\,k$. Next, $k - j \le k$ for all $j, k$, by induction on $j$: $k - \mathrm{succ}\,j \equiv \mathrm{pred}\,(k - j) \le k - j \le k$. So $n' - m' \le n'$, and part 2 gives $\mathrm{succ}\,(n' - m') \le \mathrm{succ}\,n' = n$, which says $n - m < n$.
:::
::::

(type-theory-lemma-natural-number-monotonicity)=
::::{prf:lemma} $+$ and $\cdot$ preserve $\le$ on $\mathbb N$ {topics}`Natural number order in Lean; and arithmetic`
:enumerated: false

For all $k, m, n : \mathbb N$, $m \le n$ implies $m + k \le n + k$ and $m \cdot k \le n \cdot k$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Both claims are by induction on the proof of $m \le n$, with the recursor of the {term}`order <Natural number order in Lean>`, as in the proof of the [order on ℕ](#type-theory-theorem-natural-number-order). We use $\mathrm{succ}\,j + k = \mathrm{succ}\,(j + k)$ and $\mathrm{succ}\,j \cdot k = j \cdot k + k$, which hold because $k + \mathrm{succ}\,j \equiv \mathrm{succ}\,(k + j)$ and $k \cdot \mathrm{succ}\,j \equiv k \cdot j + k$, by the definitions of {term}`addition <Natural number addition in Lean>` and {term}`multiplication <Natural number multiplication in Lean>`, and $+$ and $\cdot$ are commutative by [arithmetic on ℕ](#type-theory-theorem-natural-number-arithmetic). Rewriting uses the [equality laws](#type-theory-lemma-equality-laws).

*The sum.* In the case `refl`, $m + k \le m + k$ by `refl`. In the case `step`, $n$ is $\mathrm{succ}\,n'$ with $m + k \le n' + k$, and `step` gives $m + k \le \mathrm{succ}\,(n' + k) = \mathrm{succ}\,n' + k$.

*The product.* First, $j \le j + i$ for all $i, j$, by [induction](#type-theory-theorem-induction) on $i$: $j \le j + \mathrm{zero} \equiv j$ by `refl`, and $j \le j + i$ gives $j \le \mathrm{succ}\,(j + i) \equiv j + \mathrm{succ}\,i$ by `step`. In the case `refl`, $m \cdot k \le m \cdot k$ by `refl`. In the case `step`, $n$ is $\mathrm{succ}\,n'$ with $m \cdot k \le n' \cdot k$, and $n' \cdot k \le n' \cdot k + k = \mathrm{succ}\,n' \cdot k$, so $m \cdot k \le \mathrm{succ}\,n' \cdot k$ because $\le$ is transitive (order on ℕ).
:::
::::

Ordinary induction proves $P\,(\mathrm{succ}\,n)$ from $P\,n$ alone. Strong induction may use $P\,m$ for every $m < n$, which is what recursion on remainders such as $n \bmod m$ needs.

(type-theory-theorem-strong-induction)=
::::{prf:theorem} Strong induction {topics}`Mathematical induction; strong`
:enumerated: false

For every predicate $P : \mathbb N \to \mathrm{Prop}$: if, for every $n$, $P\,m$ for all $m < n$ implies $P\,n$, then $P\,n$ for every $n : \mathbb N$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Lean defines this as `Nat.strongRecOn`, which is `WellFounded.fix` for the relation $<$ on $\mathbb N$ (`Nat.lt_wfRel`), applied to the hypothesis. So it suffices that $<$ is {term}`well founded <Well-founded relation in Lean>`: every $n$ is {term}`accessible <Accessibility in Lean>` for $<$, that is, `Acc (· < ·) n`. Then the {term}`well-founded recursion <Well-founded recursion in Lean>` `WellFounded.fix`, by `Acc.rec` on that proof, gives $P\,n$ from the hypothesis.

We prove `Acc (· < ·) n` by [induction](#type-theory-theorem-induction) on $n$, with `Acc.intro`. For zero, there is no $m < \mathrm{zero}$, because $m < \mathrm{zero}$ is $\mathrm{succ}\,m \le \mathrm{zero}$, which is impossible by the [order on ℕ](#type-theory-theorem-natural-number-order). For $\mathrm{succ}\,n$, let $m < \mathrm{succ}\,n$, that is, $\mathrm{succ}\,m \le \mathrm{succ}\,n$. Then $m \le n$, so $m = n$ or $m < n$, both by the order on ℕ. If $m = n$, then `Acc (· < ·) m` is the induction hypothesis, rewritten with the [equality laws](#type-theory-lemma-equality-laws). If $m < n$, it follows from the induction hypothesis `Acc (· < ·) n`, because a proof of `Acc.intro n h` contains, in `h`, a proof of `Acc (· < ·) m` for every $m < n$ (Lean's `Acc.inv`).
:::
::::

(type-theory-def-natural-number-power)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number power in lean
```
:::
::::

A program decides equality and order on $\mathbb N$ by computing Booleans, and two lemmas say that those Booleans are right.

(type-theory-def-natural-number-boolean-equality)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number boolean equality in lean
```
:::
::::

(type-theory-def-natural-number-boolean-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number boolean order in lean
```
:::
::::

(type-theory-lemma-boolean-equality-correct)=
::::{prf:lemma} Nat.beq is correct {topics}`Natural number boolean equality in Lean; is correct`
:enumerated: false

For all $m, n : \mathbb N$, `Nat.beq m n = true` implies $m = n$, and `Nat.beq m n = false` implies $m \ne n$.

:::{prf:proof}
:enumerated: false
:class: dropdown

First, `true ≠ false`: the proposition $P\,b :=$ `Bool.rec False (true = true) b` holds at `true` by `Eq.refl` and is `False` at `false`, so part 4 of the [equality laws](#type-theory-lemma-equality-laws) turns `true = false` into a proof of `False`. By part 1 of the equality laws, `false ≠ true` as well.

We prove both claims for every $n$ by [induction](#type-theory-theorem-induction) on $m$, with cases on $n$, using the definition of {term}`Nat.beq <Natural number Boolean equality in Lean>`. If both are zero, `Nat.beq` is `true`, and $m = n$; the second claim holds because its hypothesis `true = false` is impossible. If exactly one is zero, `Nat.beq` is `false`; the first claim's hypothesis is impossible, and $m \ne n$ because zero is not a successor ([succ is injective](#type-theory-lemma-successor-injective)). If $m = \mathrm{succ}\,m'$ and $n = \mathrm{succ}\,n'$, then `Nat.beq m n ≡ Nat.beq m' n'`. If it is `true`, then $m' = n'$ by the induction hypothesis, and $\mathrm{succ}\,m' = \mathrm{succ}\,n'$ by part 3 of the equality laws. If it is `false`, then $m' \ne n'$, and $\mathrm{succ}\,m' \ne \mathrm{succ}\,n'$ because succ is injective.
:::
::::

(type-theory-def-natural-number-decidable-equality)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number decidable equality in lean
```
:::
::::

The proof `_` is [Nat.beq is correct](#type-theory-lemma-boolean-equality-correct), by cases on the Boolean `Nat.beq m n`.

(type-theory-lemma-boolean-order-correct)=
::::{prf:lemma} Nat.ble is correct {topics}`Natural number boolean order in Lean; is correct`
:enumerated: false

For all $m, n : \mathbb N$, `Nat.ble m n = true` implies $m \le n$, and `Nat.ble m n = false` implies $\lnot(m \le n)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

`true ≠ false` by part 4 of the [equality laws](#type-theory-lemma-equality-laws). We use the definition of {term}`Nat.ble <Natural number Boolean order in Lean>` throughout.

*The first claim* (Lean's `Nat.le_of_ble_eq_true`), for every $n$ by [induction](#type-theory-theorem-induction) on $m$, with cases on $n$. For $m = \mathrm{zero}$, $\mathrm{zero} \le n$ by the [order on ℕ](#type-theory-theorem-natural-number-order). For $m = \mathrm{succ}\,m'$ and $n = \mathrm{zero}$, `Nat.ble m n ≡ false`, so the hypothesis `false = true` is impossible. For $m = \mathrm{succ}\,m'$ and $n = \mathrm{succ}\,n'$, `Nat.ble m n ≡ Nat.ble m' n'`, so $m' \le n'$ by the induction hypothesis, and $\mathrm{succ}\,m' \le \mathrm{succ}\,n'$ by the order on ℕ.

*The second claim* is the contrapositive of "$m \le n$ implies `Nat.ble m n = true`" (`Nat.ble_eq_true_of_le`): if `Nat.ble m n = false` and $m \le n$, then `false = true`, which is impossible. We prove that implication by induction on the proof of $m \le n$, using two facts. First, `Nat.ble n n = true` (`Nat.ble_self_eq_true`), by induction on $n$: `Nat.ble zero zero ≡ true`, and `Nat.ble (succ n) (succ n) ≡ Nat.ble n n`. Second, `Nat.ble m n = true` implies `Nat.ble m (succ n) = true` (`Nat.ble_succ_eq_true`), by induction on $m$ for every $n$, with cases on $n$: `Nat.ble zero (succ n) ≡ true`; for $\mathrm{succ}\,m'$ and zero the hypothesis is `false = true`, which is impossible; and for $\mathrm{succ}\,m'$ and $\mathrm{succ}\,n'$, the hypothesis reduces to `Nat.ble m' n' = true` and the claim to `Nat.ble m' (succ n') = true`, which is the induction hypothesis. Now the case `refl` is the first fact, and the case `step` is the second.
:::
::::

(type-theory-def-natural-number-decidable-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number decidable order in lean
```
:::
::::

The proof `_` is [Nat.ble is correct](#type-theory-lemma-boolean-order-correct), by cases on the Boolean `Nat.ble m n`.

(type-theory-def-natural-number-decidable-strict-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number decidable strict order in lean
```
:::
::::

Division with remainder repeats a subtraction, so its recursion needs a measure that decreases.

(type-theory-def-natural-number-remainder)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number remainder in lean
```
:::
::::

The bound is enough because every step makes $x$ smaller: $x - y < x$ when $0 < y \le x$, by the [order on ℕ](#type-theory-theorem-natural-number-order). For $m = 0$ nothing is subtracted, so $n \% 0 = n$.

(type-theory-def-natural-number-division)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number division in lean
```
:::
::::

As for the remainder, the bound is enough because $x - y < x$ when $0 < y \le x$, by the [order on ℕ](#type-theory-theorem-natural-number-order). Since $0 < 0$ fails, $x / 0 = 0$: division by zero is defined, and gives zero.

(type-theory-def-natural-number-divisibility)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number divisibility in lean
```
:::
::::

(type-theory-lemma-remainder-and-division-unfolded)=
::::{prf:lemma} Nat.mod_eq_ite, Nat.div_eq_ite {topics}`Division with remainder; equations`
:enumerated: false

For all $m, n : \mathbb N$, $n \% m =$ `if 0 < m ∧ m ≤ n then (n - m) % m else n` and $n / m =$ `if 0 < m ∧ m ≤ n then (n - m) / m + 1 else 0`. In particular, if $\mathrm{zero} < m$ and $m \le n$, then $n \% m = (n - m) \% m$ and $n / m = \mathrm{succ}\,((n - m) / m)$, and if $n < m$, then $n \% m = n$ and $n / m = \mathrm{zero}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*The recursion in one step.* `Nat.modCore x y` is computed by a function $\mathrm{go}\,b\,x$ that recurses on a bound $b > x$, with $\mathrm{go}\,(\mathrm{succ}\,b)\,x = \mathrm{go}\,b\,(x - y)$ if $0 < y \le x$, and $= x$ otherwise. Its value does not depend on the bound, as long as $b > x$: by [induction](#type-theory-theorem-induction) on $b$, using that $x - y < x$ when $0 < y \le x$ ([order on ℕ](#type-theory-theorem-natural-number-order)), so that $b - 1$ is still a bound for $x - y$. Hence `Nat.modCore x y = Nat.modCore (x - y) y` when $0 < y \le x$, and `Nat.modCore x y = x` otherwise. In the same way, `Nat.div.go y x = succ (Nat.div.go y (x - y))` when $0 < y \le x$, and `Nat.div.go y x = zero` otherwise. The conditions in these definitions are evaluated with the lemma on [evaluating if-then-else](#type-theory-lemma-if-then-else), and `Nat.decLe` decides them correctly because [Nat.ble is correct](#type-theory-lemma-boolean-order-correct).

*Remainder.* We first show $x \% m =$ `Nat.modCore x m` for every $x$. For $x = \mathrm{zero}$, $\mathrm{zero} \% m \equiv \mathrm{zero}$, and `Nat.modCore zero m = zero` because $m \le \mathrm{zero}$ fails when $\mathrm{zero} < m$, and nothing is subtracted when $m = \mathrm{zero}$. For $x = \mathrm{succ}\,k$, the definition of the {term}`remainder <Natural number remainder in Lean>` gives `Nat.modCore (succ k) m` if $m \le \mathrm{succ}\,k$, and $\mathrm{succ}\,k$ otherwise, and in the second case `Nat.modCore (succ k) m` is also $\mathrm{succ}\,k$ (Lean's `Nat.modCore_eq_mod`). So if $\mathrm{zero} < m \le n$, then $n \% m =$ `Nat.modCore n m` $=$ `Nat.modCore (n - m) m` $= (n - m) \% m$, and otherwise $n \% m =$ `Nat.modCore n m` $= n$.

*Quotient.* If $\mathrm{zero} < m$, then $n / m =$ `Nat.div.go m n` by the definition of {term}`division <Natural number division in Lean>` and the lemma on evaluating if-then-else, and the two equations for `Nat.div.go` give the claim. If not, $n / m = \mathrm{zero}$ by the same definition. Rewriting along these equations uses the [equality laws](#type-theory-lemma-equality-laws).

*The particular cases* follow by evaluating if-then-else. If $n < m$, then $\lnot(m \le n)$, because $m \le n$ would give $\mathrm{succ}\,n \le m \le n$, which contradicts $\lnot(\mathrm{succ}\,n \le n)$ from the order on ℕ (`Nat.not_le_of_gt`). Lean states these cases as `Nat.mod_eq_of_lt`, `Nat.div_eq_of_lt` and `Nat.div_eq_sub_div`.
:::
::::

(type-theory-lemma-division-with-remainder)=
::::{prf:lemma} Division with remainder on $\mathbb N$ {topics}`Division with remainder; of natural numbers`
:enumerated: false

For all $k, m, n : \mathbb N$:

1. $n \% m + m \cdot (n / m) = n$;
2. if $\mathrm{zero} < m$, then $n \% m < m$;
3. if $m \mid n$, then $(n / m) \cdot m = n$;
4. if $m \ne \mathrm{zero}$, then $(m \cdot k) / m = k$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1* (Lean's `Nat.mod_add_div`), by [strong induction](#type-theory-theorem-strong-induction) on $n$, as in Lean's `Nat.mod.inductionOn`. If $\mathrm{zero} < m$ and $m \le n$, then $n - m < n$ by the [order on ℕ](#type-theory-theorem-natural-number-order), so the induction hypothesis applies to $n - m$, and by [Nat.mod_eq_ite and Nat.div_eq_ite](#type-theory-lemma-remainder-and-division-unfolded),

$$n \% m + m \cdot (n / m) = (n - m) \% m + m \cdot \bigl((n - m)/m\bigr) + m = (n - m) + m = n,$$

using the defining equation $m \cdot \mathrm{succ}\,q \equiv m \cdot q + m$, [arithmetic on ℕ](#type-theory-theorem-natural-number-arithmetic), and $n = m + (n - m)$ from the order on ℕ. Otherwise the same two lemmas give $n \% m = n$ and $n / m = \mathrm{zero}$, and $n + m \cdot \mathrm{zero} \equiv n$.

*Part 2* (Lean's `Nat.mod_lt`) comes from the definition of the {term}`remainder <Natural number remainder in Lean>`, not from Nat.mod_eq_ite. Let $\mathrm{zero} < m$. For $n = \mathrm{zero}$, $\mathrm{zero} \% m \equiv \mathrm{zero} < m$. For $n = \mathrm{succ}\,k$, $\mathrm{succ}\,k \% m$ is `if m ≤ succ k then Nat.modCore (succ k) m else succ k`. If $\lnot(m \le \mathrm{succ}\,k)$, the value is $\mathrm{succ}\,k$, and $\mathrm{succ}\,k < m$ because $\mathrm{succ}\,k < m$ or $m \le \mathrm{succ}\,k$, by the order on ℕ. Otherwise the value is `Nat.modCore (succ k) m`, and `Nat.modCore x m < m` for every $x$ (`Nat.modCore_lt`). Since $\mathrm{zero} < m$, `Nat.modCore x m` is $\mathrm{go}\,(\mathrm{succ}\,x)\,x$, with $\mathrm{go}$ as in the proof of Nat.mod_eq_ite, and $\mathrm{go}\,b\,x < m$ for every bound $b > x$, by [induction](#type-theory-theorem-induction) on $b$ for every $x$ (`Nat.modCoreGo_lt`). No $x$ is below zero. For $\mathrm{succ}\,b$: if $m \le x$, then $\mathrm{go}\,(\mathrm{succ}\,b)\,x = \mathrm{go}\,b\,(x - m)$, which is below $m$ by the induction hypothesis, since $b$ bounds $x - m$; otherwise $\mathrm{go}\,(\mathrm{succ}\,b)\,x = x$, and $x < m$ as before. The conditions are evaluated with the lemma on [evaluating if-then-else](#type-theory-lemma-if-then-else), and `Nat.decLe` decides them correctly because [Nat.ble is correct](#type-theory-lemma-boolean-order-correct).

*Part 3* (Lean's `Nat.div_mul_cancel`). Let $n = m \cdot c$, as {term}`divisibility <Natural number divisibility in Lean>` says. First, $(m \cdot c) \% m = \mathrm{zero}$ (`Nat.mul_mod_right`), by induction on $c$. For zero, $m \cdot \mathrm{zero} \equiv \mathrm{zero}$ and $\mathrm{zero} \% m \equiv \mathrm{zero}$. For $\mathrm{succ}\,c$, $m \cdot \mathrm{succ}\,c \equiv m \cdot c + m$, and $(j + m) \% m = j \% m$ for every $j$ (`Nat.add_mod_right`): if $m = \mathrm{zero}$, then $j + \mathrm{zero} \equiv j$; if $\mathrm{zero} < m$, this is Nat.mod_eq_ite, since $m \le j + m$ (from $m \le i + m$ for every $i$, by induction on $i$ with `step`) and $(j + m) - m = j$ by arithmetic on ℕ. Then part 1 gives $\mathrm{zero} + m \cdot (n / m) = n$, so $(n / m) \cdot m = n$ by arithmetic on ℕ.

*Part 4* (Lean's `Nat.mul_div_cancel_left`). Since $m \ne \mathrm{zero}$, $m = \mathrm{succ}\,m'$, so $\mathrm{zero} < m$ by the order on ℕ. Lean derives the claim from $(x + m \cdot k) / m = x / m + k$ (`Nat.add_mul_div_left`), proved by induction on $k$ for every $x$. For zero, $x + m \cdot \mathrm{zero} \equiv x$ and $x / m + \mathrm{zero} \equiv x / m$. For $\mathrm{succ}\,k$, $x + m \cdot \mathrm{succ}\,k \equiv x + (m \cdot k + m) = (x + m \cdot k) + m$ by arithmetic on ℕ, which is at least $m$, as in part 3. So Nat.div_eq_ite and arithmetic on ℕ give $((x + m \cdot k) + m)/m = \mathrm{succ}\,((x + m \cdot k)/m) = \mathrm{succ}\,(x/m + k) \equiv x/m + \mathrm{succ}\,k$, by the induction hypothesis (`Nat.add_div_right`). Taking $x := \mathrm{zero}$, $\mathrm{zero} / m = \mathrm{zero}$ by Nat.div_eq_ite, since $\mathrm{zero} < m$, so $(m \cdot k)/m = (\mathrm{zero} + m \cdot k)/m = \mathrm{zero} + k = k$. The rewriting steps use the [equality laws](#type-theory-lemma-equality-laws).
:::
::::

(type-theory-def-greatest-common-divisor)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-greatest common divisor in lean
```
:::
::::

The bound is enough because the first argument shrinks: $n \% m < m$ when $m \ne \mathrm{zero}$, by [division with remainder](#type-theory-lemma-division-with-remainder), since then $\mathrm{zero} < m$ by the [order on ℕ](#type-theory-theorem-natural-number-order).

(type-theory-def-coprime)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-coprime in lean
```
:::
::::

(type-theory-lemma-parity-of-successors)=
::::{prf:lemma} Parity of successors {topics}`Natural number; even and odd`
:enumerated: false

For every $n : \mathbb N$: if $n \% 2 = \mathrm{zero}$, then $\mathrm{succ}\,n \% 2 \ne \mathrm{zero}$, and if $n \% 2 \ne \mathrm{zero}$, then $\mathrm{succ}\,n \% 2 = \mathrm{zero}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

First, $\mathrm{succ}\,(\mathrm{succ}\,n) \% 2 = n \% 2$ for every $n$: since $\mathrm{zero} < 2$ and $2 \le \mathrm{succ}\,(\mathrm{succ}\,n)$ by the [order on ℕ](#type-theory-theorem-natural-number-order), [Nat.mod_eq_ite](#type-theory-lemma-remainder-and-division-unfolded) gives $\mathrm{succ}\,(\mathrm{succ}\,n) \% 2 = (\mathrm{succ}\,(\mathrm{succ}\,n) - 2) \% 2$, and $\mathrm{succ}\,(\mathrm{succ}\,n) - 2 \equiv \mathrm{pred}\,(\mathrm{pred}\,(\mathrm{succ}\,(\mathrm{succ}\,n))) \equiv n$.

Next, by [induction](#type-theory-theorem-induction) on $n$, either $n \% 2 = 0$ and $\mathrm{succ}\,n \% 2 = 1$, or $n \% 2 = 1$ and $\mathrm{succ}\,n \% 2 = 0$. For $n = \mathrm{zero}$: $\mathrm{zero} \% 2 \equiv \mathrm{zero}$, and $1 \% 2 = 1$ by Nat.mod_eq_ite, since $1 < 2$ holds by `refl`. For the step, $\mathrm{succ}\,(\mathrm{succ}\,n) \% 2 = n \% 2$ turns each alternative for $n$ into the other one for $\mathrm{succ}\,n$, rewriting with the [equality laws](#type-theory-lemma-equality-laws).

Now suppose $n \% 2 = \mathrm{zero}$. In the first alternative, $\mathrm{succ}\,n \% 2 = 1 \ne \mathrm{zero}$, because [succ is injective](#type-theory-lemma-successor-injective). The second alternative would give $1 = n \% 2 = \mathrm{zero}$, which is impossible, so `False.rec` gives the claim. If instead $n \% 2 \ne \mathrm{zero}$, the first alternative is impossible, and the second gives $\mathrm{succ}\,n \% 2 = \mathrm{zero}$.
:::
::::

(type-theory-lemma-greatest-common-divisor-laws)=
::::{prf:lemma} GCD laws {topics}`Greatest common divisor in Lean; laws, Euclidean algorithm`
:enumerated: false

For all $k, m, n : \mathbb N$:

1. $\gcd\,\mathrm{zero}\,n = n$ and $\gcd\,(\mathrm{succ}\,m)\,n = \gcd\,(n \% \mathrm{succ}\,m)\,(\mathrm{succ}\,m)$;
2. $\gcd\,m\,n \mid m$ and $\gcd\,m\,n \mid n$;
3. if $k \mid m$ and $k \mid n$, then $k \mid \gcd\,m\,n$;
4. if $m \mid n$ and $n \mid m$, then $m = n$; $\gcd\,m\,n = \gcd\,n\,m$ and $\gcd\,n\,1 = 1$;
5. if $\gcd\,m\,n = \mathrm{zero}$, then $m = \mathrm{zero}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* The recursion on a bound gives the same value for every bound that is large enough, by [induction](#type-theory-theorem-induction) on the bound, because $n \% m < m$ when $m \ne \mathrm{zero}$ ([division with remainder](#type-theory-lemma-division-with-remainder) and the [order on ℕ](#type-theory-theorem-natural-number-order)). So $\gcd\,m\,n =$ `if m = zero then n else gcd (n % m) m` for all $m, n$. For $m = \mathrm{zero}$ the condition holds by `Eq.refl`, and for $\mathrm{succ}\,m$ it fails because [succ is injective](#type-theory-lemma-successor-injective), so [evaluating if-then-else](#type-theory-lemma-if-then-else) gives part 1.

*Part 2,* by [strong induction](#type-theory-theorem-strong-induction) on $m$. For $m = \mathrm{zero}$, $\gcd = n$, and $n \mid \mathrm{zero}$ and $n \mid n$, since $\mathrm{zero} = n \cdot \mathrm{zero}$ and $n = n \cdot 1$. For $m = \mathrm{succ}\,m'$, let $g := \gcd\,(n \% m)\,m$, which is $\gcd\,m\,n$ by part 1. Since $n \% m < m$, the induction hypothesis gives $n \% m = g \cdot a$ and $m = g \cdot b$. By division with remainder, $n = n \% m + m \cdot (n / m) = g \cdot (a + b \cdot (n / m))$, using [arithmetic on ℕ](#type-theory-theorem-natural-number-arithmetic). So $g$ divides $m$ and $n$.

*Part 3.* We first show that $k \mid a + b$ and $k \mid b$ imply $k \mid a$. Let $a + b = k \cdot c$ and $b = k \cdot d$. By totality of $\le$, $d \le c$ or $c \le d$. If $d \le c$, then $c = d + (c - d)$ (order on ℕ), so $a + k \cdot d = k \cdot (c - d) + k \cdot d$, and cancelling $k \cdot d$ (arithmetic on ℕ) gives $a = k \cdot (c - d)$. If $c \le d$, then $d = c + e$ with $e := d - c$, so $(a + k \cdot e) + k \cdot c = \mathrm{zero} + k \cdot c$, cancelling gives $a + k \cdot e = \mathrm{zero}$, and so $a = \mathrm{zero} = k \cdot \mathrm{zero}$. (Lean's `Nat.dvd_add_iff_right` needs no cases: it writes $a = k \cdot (c - d)$ directly, using $k \cdot (c - d) = k \cdot c - k \cdot d$, `Nat.mul_sub_left_distrib`, which this chapter doesn't prove.)

Now we prove part 3 by strong induction on $m$. For $m = \mathrm{zero}$, $\gcd = n$, and $k \mid n$. For $m = \mathrm{succ}\,m'$, let $m = k \cdot e$. Then $k$ divides $m \cdot (n / m) = k \cdot (e \cdot (n / m))$ and $n = n \% m + m \cdot (n / m)$, so $k \mid n \% m$ by the claim above. The induction hypothesis for $n \% m < m$ gives $k \mid \gcd\,(n \% m)\,m$, which is $\gcd\,m\,n$ by part 1.

*Part 4.* First, two natural numbers $a$ and $b$ that divide each other are equal (Lean's `Nat.dvd_antisymm`). If $b = \mathrm{zero}$, then $b \mid a$ says $a = \mathrm{zero} \cdot c$, which is zero by arithmetic on ℕ (`Nat.eq_zero_of_zero_dvd`), and likewise if $a = \mathrm{zero}$. Otherwise both are successors, and $a \le b$ (`Nat.le_of_dvd`): $b = a \cdot c$ with $c \ne \mathrm{zero}$, since $a \cdot \mathrm{zero} \equiv \mathrm{zero} \ne b$, so $c = \mathrm{succ}\,c'$ and $b \equiv a \cdot c' + a$, and $a \le j + a$ for every $j$, by induction on $j$ using `step`. In the same way $b \le a$, so $a = b$ because $\le$ is antisymmetric (order on ℕ). Now $\gcd\,m\,n = \gcd\,n\,m$ (`Nat.gcd_comm`), because each divides the other, by parts 2 and 3. Finally, $\gcd\,n\,1 = \gcd\,1\,n = \gcd\,(n \% 1)\,1$ by commutativity and part 1 (`Nat.gcd_one_right`, from `Nat.gcd_one_left`). Since $n \% 1 < 1$ by division with remainder, $n \% 1 = \mathrm{zero}$: a successor $\mathrm{succ}\,j < 1$ would give $\mathrm{succ}\,j \le \mathrm{zero}$ by the order on ℕ. So $\gcd\,n\,1 = \gcd\,\mathrm{zero}\,1 = 1$ by part 1.

*Part 5.* Lean argues by contradiction: if $\mathrm{zero} < m$, then $\mathrm{zero} < \gcd\,m\,n$ (`Nat.gcd_pos_of_pos_left`), because a divisor of a positive number is positive (`Nat.pos_of_dvd_of_pos`). Both rest on the same step: by part 2, $\gcd\,m\,n \mid m$, so if $\gcd\,m\,n = \mathrm{zero}$, then $m = \mathrm{zero} \cdot c$, which is zero by arithmetic on ℕ. Rewriting steps throughout use the [equality laws](#type-theory-lemma-equality-laws).
:::
::::

(type-theory-lemma-coprimality)=
::::{prf:lemma} Coprimality {topics}`Coprime in Lean; laws`
:enumerated: false

For all $a, b, c, m, n : \mathbb N$:

1. if $\gcd\,m\,n \ne \mathrm{zero}$, then $m / \gcd\,m\,n$ and $n / \gcd\,m\,n$ are {term}`coprime <Coprime in Lean>`;
2. if $a$ and $b$ are coprime and $a \mid b \cdot c$, then $a \mid c$;
3. if $a$ is coprime to $b$ and to $c$, then $a$ is coprime to $b \cdot c$.

:::{prf:proof}
:enumerated: false
:class: dropdown

We use two facts. Rewriting uses the [equality laws](#type-theory-lemma-equality-laws), and the algebra uses [arithmetic on ℕ](#type-theory-theorem-natural-number-arithmetic).

(i) $\gcd\,(c \cdot a)\,(c \cdot b) = c \cdot \gcd\,a\,b$ for all $a, b, c$ (Lean's `Nat.gcd_mul_left`).

We first show $(c \cdot x) \% (c \cdot y) = c \cdot (x \% y)$ (`Nat.mul_mod_mul_left`). If $y = \mathrm{zero}$, both sides are $c \cdot x$, since a remainder by zero leaves the number unchanged ([Nat.mod_eq_ite](#type-theory-lemma-remainder-and-division-unfolded)). If $c = \mathrm{zero}$, both sides are zero. Otherwise $\mathrm{zero} < y$ and $c = \mathrm{succ}\,c'$, and we use [strong induction](#type-theory-theorem-strong-induction) on $x$, with $x < y$ or $y \le x$ ([order on ℕ](#type-theory-theorem-natural-number-order)). If $x < y$, then $x \% y = x$ by Nat.mod_eq_ite. Also $c \cdot x < c \cdot y$ (`Nat.mul_lt_mul_of_pos_left`): $y = \mathrm{succ}\,x + e$ for some $e$, by the order on ℕ, so $c \cdot y = (c \cdot x + c) + c \cdot e$, and $c \cdot x + c = \mathrm{succ}\,(c \cdot x + c')$, while $j \le j + i$ for all $i, j$, by induction on $i$ with `step`. So $(c \cdot x) \% (c \cdot y) = c \cdot x$, by Nat.mod_eq_ite. If $y \le x$, then $x = y + (x - y)$, so $c \cdot x = c \cdot y + c \cdot (x - y)$, which gives $c \cdot y \le c \cdot x$ and $c \cdot x - c \cdot y = c \cdot (x - y)$ (`Nat.mul_sub_left_distrib` in this case). Since $c \cdot y = c \cdot y' + c \ne \mathrm{zero}$ for $y = \mathrm{succ}\,y'$ ([succ is injective](#type-theory-lemma-successor-injective)), Nat.mod_eq_ite gives $(c \cdot x) \% (c \cdot y) = (c \cdot (x - y)) \% (c \cdot y)$ and $x \% y = (x - y) \% y$ (`Nat.mod_eq_sub_mod`), and the induction hypothesis for $x - y < x$ (order on ℕ) finishes.

Now Lean proves (i) by `Nat.gcd.induction`, which is strong induction on $a$ for every $b$. For $a = \mathrm{zero}$, both sides are $c \cdot b$ by part 1 of the [GCD laws](#type-theory-lemma-greatest-common-divisor-laws), since $c \cdot \mathrm{zero} \equiv \mathrm{zero}$. For $a = \mathrm{succ}\,a'$, we have $b \% a < a$ ([division with remainder](#type-theory-lemma-division-with-remainder)), and the induction hypothesis gives $\gcd\,(c \cdot (b \% a))\,(c \cdot a) = c \cdot \gcd\,(b \% a)\,a$. The right side is $c \cdot \gcd\,a\,b$ by part 1 of the GCD laws. On the left, $c \cdot (b \% a) = (c \cdot b) \% (c \cdot a)$ by the claim above, and $\gcd\,((c \cdot b) \% (c \cdot a))\,(c \cdot a) = \gcd\,(c \cdot a)\,(c \cdot b)$, Lean's `Nat.gcd_rec`. Lean proves `Nat.gcd_rec` for every first argument; here part 1 of the GCD laws gives it when $c \cdot a \ne \mathrm{zero}$, which holds for $c \ne \mathrm{zero}$ as above, and for $c = \mathrm{zero}$ both sides of (i) are zero, since $\gcd\,\mathrm{zero}\,\mathrm{zero} = \mathrm{zero}$.

(ii) If $g \ne \mathrm{zero}$ and $x \cdot g = y \cdot g$, then $x = y$, because $x = (g \cdot x)/g = (g \cdot y)/g = y$ by part 4 of division with remainder. (Lean's `Nat.eq_of_mul_eq_mul_right` gets this from antisymmetry of $\le$ and `Nat.le_of_mul_le_mul_left` instead.)

*Part 1* (Lean's `Nat.coprime_div_gcd_div_gcd`). Let $g := \gcd\,m\,n \ne \mathrm{zero}$. Since $g$ divides $m$ and $n$ (GCD laws), $(m / g) \cdot g = m$ and $(n / g) \cdot g = n$ by division with remainder. So, by (i) and commutativity (Lean's `Nat.gcd_mul_right`), $\gcd\,(m / g)\,(n / g) \cdot g = \gcd\,m\,n = g = 1 \cdot g$, and $\gcd\,(m / g)\,(n / g) = 1$ by (ii). Lean splits this into $\gcd\,(m / g)\,(n / g) = \gcd\,m\,n / g$ (`Nat.gcd_div`, proved by multiplying by $g$ and cancelling, as here) and $g / g = 1$ (`Nat.div_self`).

*Part 2* (Lean's `Nat.Coprime.dvd_of_dvd_mul_left`). $a$ divides $c \cdot a$, and $a$ divides $b \cdot c = c \cdot b$, so by the GCD laws and (i), $a \mid \gcd\,(c \cdot a)\,(c \cdot b) = c \cdot \gcd\,a\,b = c \cdot 1 = c$.

*Part 3* (Lean's `Nat.Coprime.mul_right`, which is `Nat.Coprime.mul_left` with both sides swapped). Since $\gcd\,a\,(b \cdot c) = \gcd\,(b \cdot c)\,a$ and $\gcd\,c\,a = \gcd\,a\,c = 1$ by the GCD laws, it suffices that $\gcd\,(b \cdot c)\,a = \gcd\,c\,a$ (`Nat.Coprime.gcd_mul_left_cancel`, as $b$ and $a$ are coprime). Let $d := \gcd\,(b \cdot c)\,a$. First, $d$ and $b$ are coprime: $\gcd\,d\,b = \gcd\,(b \cdot c)\,(\gcd\,a\,b) = \gcd\,(b \cdot c)\,1 = 1$. The first step is `Nat.gcd_assoc`, $\gcd\,(\gcd\,x\,y)\,z = \gcd\,x\,(\gcd\,y\,z)$, which holds because each side divides the other, by parts 2, 3 and 4 of the GCD laws, using that $u \mid v$ and $v \mid w$ imply $u \mid w$ (if $v = u \cdot s$ and $w = v \cdot t$, then $w = u \cdot (s \cdot t)$). Now $d \mid b \cdot c$, so $d \mid c$ by part 2, and $d \mid a$, so $d \mid \gcd\,c\,a$ by the GCD laws. Conversely $\gcd\,c\,a$ divides $c$, hence $b \cdot c$, and $a$, so it divides $d$ (`Nat.gcd_dvd_gcd_mul_left_left`). So $d = \gcd\,c\,a$, by part 4 of the GCD laws (`Nat.dvd_antisymm`).
:::
::::
