---
title: "ℕ: Nat (Lean core)"
---

The natural numbers are an inductive type, and everything about them comes from its recursor: functions are defined by recursion and facts are proved by induction. Lean writes the numerals $0, 1, 2, \ldots$ for `zero`, `succ zero`, `succ (succ zero)`, …, and this chapter uses both forms.

(def-nat)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number
```
:::
::::

(thm-nind)=
::::{prf:theorem} Induction
:enumerated: false

For every predicate $P : \mathbb N \to \mathrm{Prop}$: if $P\,\mathrm{zero}$, and $P\,n$ implies $P\,(\mathrm{succ}\,n)$ for every $n : \mathbb N$, then $P\,n$ for every $n : \mathbb N$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $z$ be the proof of $P\,\mathrm{zero}$ and $s$ the function that turns $n$ and a proof of $P\,n$ into a proof of $P\,(\mathrm{succ}\,n)$. The recursor of the {term}`natural numbers <Natural number>`, applied to the family $C := P$, gives `Nat.rec z s : (n : ℕ) → P n`, which is the claim.
:::
::::

(def-nle)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number order
```
:::
::::

(def-nlt)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number strict order
```
:::
::::

(def-nadd)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number addition
```
:::
::::

(def-npred)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-predecessor)
:::
::::

(def-nsub)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number subtraction
```
:::
::::

(def-nmul)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number multiplication
```
:::
::::

(lem-natinj)=
::::{prf:lemma} succ is injective
:enumerated: false

For all $m, n : \mathbb N$, $\mathrm{succ}\,m = \mathrm{succ}\,n$ implies $m = n$, and $\mathrm{succ}\,n \ne \mathrm{zero}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $g :=$ `Nat.rec zero (fun n _ ↦ n)`, so that $g\,(\mathrm{succ}\,n) \equiv n$ by the computation rule of the {term}`natural numbers <Natural number>`. If $\mathrm{succ}\,m = \mathrm{succ}\,n$, then $g\,(\mathrm{succ}\,m) = g\,(\mathrm{succ}\,n)$ by part 3 of the [equality laws](#lem-eq), and that is $m = n$.

For the second claim, let $P :=$ `Nat.rec False (fun _ _ ↦ zero = zero)`, a proposition for each natural number, with $P\,\mathrm{zero} \equiv$ `False` and $P\,(\mathrm{succ}\,n) \equiv (\mathrm{zero} = \mathrm{zero})$. Suppose $\mathrm{succ}\,n = \mathrm{zero}$. `Eq.refl zero` is a proof of $P\,(\mathrm{succ}\,n)$, and part 4 of the equality laws turns it into a proof of $P\,\mathrm{zero}$, which is `False`. So $\mathrm{succ}\,n \ne \mathrm{zero}$, by the definition of {term}`negation <Negation>`.
:::
::::

(thm-narith)=
::::{prf:theorem} Arithmetic on $\mathbb N$
:enumerated: false

For all $k, m, n : \mathbb N$:

1. $+$ and $\cdot$ are associative and commutative, and $k \cdot (m + n) = k \cdot m + k \cdot n$ and $(m + n) \cdot k = m \cdot k + n \cdot k$;
2. $m + k = n + k$ implies $m = n$, and $m + n = \mathrm{zero}$ implies $m = \mathrm{zero}$;
3. $n - n = \mathrm{zero}$ and $(m + k) - (n + k) = m - n$;
4. $n - m = \mathrm{zero}$ implies $m = n + (m - n)$, and $n - m = \mathrm{succ}\,k$ implies $n = m + \mathrm{succ}\,k$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step is by [induction](#thm-nind) on the variable named, and uses the defining equations of {term}`addition <Natural number addition>`, {term}`multiplication <Natural number multiplication>`, {term}`subtraction <Natural number subtraction>` and the {term}`predecessor <Predecessor>`, which hold by $\equiv$. Rewriting with an equation already proved uses the [equality laws](#lem-eq).

*Addition.* (a) $\mathrm{zero} + n = n$, by induction on $n$: $\mathrm{zero} + \mathrm{zero} \equiv \mathrm{zero}$, and $\mathrm{zero} + \mathrm{succ}\,n \equiv \mathrm{succ}\,(\mathrm{zero} + n) = \mathrm{succ}\,n$. (b) $\mathrm{succ}\,m + n = \mathrm{succ}\,(m + n)$, by induction on $n$: both sides of the step are $\mathrm{succ}$ applied to the two sides of the previous case. (c) $m + n = n + m$, by induction on $n$: the base case is (a), and $m + \mathrm{succ}\,n \equiv \mathrm{succ}\,(m + n) = \mathrm{succ}\,(n + m) = \mathrm{succ}\,n + m$ by (b). (d) $(k + m) + n = k + (m + n)$, by induction on $n$, where the step is $\mathrm{succ}$ of the previous case. (e) $m + k = n + k$ implies $m = n$, by induction on $k$: $m + \mathrm{succ}\,k = n + \mathrm{succ}\,k$ is $\mathrm{succ}\,(m + k) = \mathrm{succ}\,(n + k)$, so $m + k = n + k$ because [succ is injective](#lem-natinj). (f) If $m + n = \mathrm{zero}$, then $n$ is zero or a successor. If $n = \mathrm{zero}$, then $m \equiv m + \mathrm{zero} = \mathrm{zero}$. If $n = \mathrm{succ}\,n'$, then $\mathrm{succ}\,(m + n') = \mathrm{zero}$, which is impossible because $\mathrm{succ}\,(m + n') \ne \mathrm{zero}$, so `False.rec` gives $m = \mathrm{zero}$.

*Multiplication.* (g) $k \cdot (m + n) = k \cdot m + k \cdot n$, by induction on $n$: $k \cdot (m + \mathrm{succ}\,n) \equiv k \cdot (m + n) + k = (k \cdot m + k \cdot n) + k = k \cdot m + (k \cdot n + k) \equiv k \cdot m + k \cdot \mathrm{succ}\,n$, using (d). (h) $\mathrm{zero} \cdot n = \mathrm{zero}$, by induction on $n$. (i) $\mathrm{succ}\,m \cdot n = m \cdot n + n$, by induction on $n$: $\mathrm{succ}\,m \cdot \mathrm{succ}\,n \equiv (\mathrm{succ}\,m \cdot n) + \mathrm{succ}\,m = (m \cdot n + n) + \mathrm{succ}\,m$, and $m \cdot \mathrm{succ}\,n + \mathrm{succ}\,n \equiv (m \cdot n + m) + \mathrm{succ}\,n$, and the two agree by (b), (c) and (d). (j) $m \cdot n = n \cdot m$, by induction on $n$, using (h) and (i). (k) $(k \cdot m) \cdot n = k \cdot (m \cdot n)$, by induction on $n$, using (g). The distributive law on the right follows from (g) and (j).

*Subtraction.* (l) $\mathrm{zero} - n = \mathrm{zero}$, by induction on $n$: $\mathrm{zero} - \mathrm{succ}\,n \equiv \mathrm{pred}\,(\mathrm{zero} - n) = \mathrm{pred}\,\mathrm{zero} \equiv \mathrm{zero}$. (m) $\mathrm{succ}\,m - \mathrm{succ}\,n = m - n$, by induction on $n$: $\mathrm{succ}\,m - \mathrm{succ}\,\mathrm{zero} \equiv \mathrm{pred}\,(\mathrm{succ}\,m) \equiv m \equiv m - \mathrm{zero}$, and $\mathrm{succ}\,m - \mathrm{succ}\,(\mathrm{succ}\,n) \equiv \mathrm{pred}\,(\mathrm{succ}\,m - \mathrm{succ}\,n) = \mathrm{pred}\,(m - n) \equiv m - \mathrm{succ}\,n$. (n) $n - n = \mathrm{zero}$, by induction on $n$, using (m). (o) $(m + k) - (n + k) = m - n$, by induction on $k$: $(m + \mathrm{succ}\,k) - (n + \mathrm{succ}\,k) \equiv \mathrm{succ}\,(m + k) - \mathrm{succ}\,(n + k)$, which is $(m + k) - (n + k)$ by (m).

*Part 4.* (p) We prove "$n - m = \mathrm{zero}$ implies $m = n + (m - n)$" for every $m$, by induction on $n$. For $n = \mathrm{zero}$: $\mathrm{zero} + (m - \mathrm{zero}) \equiv \mathrm{zero} + m = m$ by (a). For $\mathrm{succ}\,n$: if $m = \mathrm{zero}$, then the hypothesis says $\mathrm{succ}\,n = \mathrm{zero}$, which is impossible. If $m = \mathrm{succ}\,m'$, then the hypothesis and (m) give $n - m' = \mathrm{zero}$, so $m' = n + (m' - n)$ by the induction hypothesis, and $\mathrm{succ}\,m' = \mathrm{succ}\,(n + (m' - n)) = \mathrm{succ}\,n + (m' - n) = \mathrm{succ}\,n + (\mathrm{succ}\,m' - \mathrm{succ}\,n)$ by (b) and (m). (q) We prove "$n - m = \mathrm{succ}\,k$ implies $n = m + \mathrm{succ}\,k$" for every $n$, by induction on $m$. For $m = \mathrm{zero}$: $n \equiv n - \mathrm{zero} = \mathrm{succ}\,k = \mathrm{zero} + \mathrm{succ}\,k$ by (a). For $\mathrm{succ}\,m$: if $n = \mathrm{zero}$, then $\mathrm{zero} - \mathrm{succ}\,m = \mathrm{zero}$ by (l), which cannot equal $\mathrm{succ}\,k$. If $n = \mathrm{succ}\,n'$, then $n' - m = \mathrm{succ}\,k$ by (m), so $n' = m + \mathrm{succ}\,k$ by the induction hypothesis, and $\mathrm{succ}\,n' = \mathrm{succ}\,m + \mathrm{succ}\,k$ by (b).
:::
::::

(thm-nord)=
::::{prf:theorem} Order on $\mathbb N$
:enumerated: false

For all $m, n : \mathbb N$:

1. $\le$ is reflexive, transitive and total, and $\mathrm{zero} \le n$;
2. $\mathrm{succ}\,m \le \mathrm{succ}\,n$ if and only if $m \le n$, and $\lnot(\mathrm{succ}\,n \le \mathrm{zero})$;
3. $m \le n$ implies $n = m + (n - m)$, and $\mathrm{zero} < m$ and $m \le n$ imply $n - m < n$.

:::{prf:proof}
:enumerated: false
:class: dropdown

The recursor of the {term}`order <Natural number order>`, `Nat.le.rec`, proves a property of every $m$ with $n \le m$ from the property of $n$ (the case `refl`) and a step from $m$ to $\mathrm{succ}\,m$ (the case `step`). We call that induction on the proof of $n \le m$.

*Part 1.* Reflexivity is `Nat.le.refl`. For transitivity, let $a \le b$; we show $b \le c \to a \le c$ by induction on the proof of $b \le c$: the case `refl` is $a \le b$ itself, and `step` turns $a \le c$ into $a \le \mathrm{succ}\,c$. $\mathrm{zero} \le n$ holds by [induction](#thm-nind) on $n$, using `refl` and `step`. Totality comes after part 2.

*Part 2.* If $m \le n$, then $\mathrm{succ}\,m \le \mathrm{succ}\,n$, by induction on the proof of $m \le n$. For the converse, first $\mathrm{pred}\,k \le k$ for every $k$: $\mathrm{pred}\,\mathrm{zero} \equiv \mathrm{zero}$, and $\mathrm{pred}\,(\mathrm{succ}\,j) \equiv j \le \mathrm{succ}\,j$ by `step` ({term}`predecessor <Predecessor>`). Then $\mathrm{succ}\,m \le k$ implies $m \le \mathrm{pred}\,k$, by induction on the proof: for `refl`, $\mathrm{pred}\,(\mathrm{succ}\,m) \equiv m$; for `step`, $m \le \mathrm{pred}\,k \le k \equiv \mathrm{pred}\,(\mathrm{succ}\,k)$. Taking $k := \mathrm{succ}\,n$ gives $m \le n$. Finally, $\mathrm{succ}\,n \le k$ implies $k \ne \mathrm{zero}$, by induction on the proof, because both $\mathrm{succ}\,n$ and $\mathrm{succ}\,k$ differ from zero ([succ is injective](#lem-natinj)). So $\lnot(\mathrm{succ}\,n \le \mathrm{zero})$.

*Totality.* We first show that $m \le n$ implies $m = n \lor m < n$, by induction on the proof of $m \le n$. For `refl`, $m = m$. For `step`, we have $m \le n$ with $m = n$ or $\mathrm{succ}\,m \le n$, and we show $\mathrm{succ}\,m \le \mathrm{succ}\,n$, which is $m < \mathrm{succ}\,n$ by the definition of the {term}`strict order <Natural number strict order>`. If $m = n$, it is `refl` rewritten with the [equality laws](#lem-eq). If $\mathrm{succ}\,m \le n$, it is `step`.

Now we show $m \le n \lor n \le m$ for every $n$, by induction on $m$. For zero, $\mathrm{zero} \le n$. For $\mathrm{succ}\,m$: if $n \le m$, then $n \le \mathrm{succ}\,m$ by `step`. If $m \le n$, then by the first step either $m = n$, and $n \le \mathrm{succ}\,m$ by `step` and `refl`, or $\mathrm{succ}\,m \le n$.

*Part 3.* First, $m \le n$ implies $m - n = \mathrm{zero}$, by induction on the proof: $m - m = \mathrm{zero}$ by [arithmetic on ℕ](#thm-narith), and $m - \mathrm{succ}\,n \equiv \mathrm{pred}\,(m - n) = \mathrm{pred}\,\mathrm{zero} \equiv \mathrm{zero}$. Then part 4 of arithmetic on ℕ, with $m$ and $n$ exchanged, gives $n = m + (n - m)$.

For the last claim, $\mathrm{zero} < m$ is $\mathrm{succ}\,\mathrm{zero} \le m$, so $m \ne \mathrm{zero}$ by part 2, and $m = \mathrm{succ}\,m'$. In the same way $n = \mathrm{succ}\,n'$, and $m' \le n'$ by part 2. Now $n - m = (n' + 1) - (m' + 1) = n' - m'$ by arithmetic on ℕ, since $k + 1 \equiv \mathrm{succ}\,k$. Next, $k - j \le k$ for all $j, k$, by induction on $j$: $k - \mathrm{succ}\,j \equiv \mathrm{pred}\,(k - j) \le k - j \le k$. So $n' - m' \le n'$, and part 2 gives $\mathrm{succ}\,(n' - m') \le \mathrm{succ}\,n' = n$, which says $n - m < n$.
:::
::::

Ordinary induction proves $P\,(\mathrm{succ}\,n)$ from $P\,n$ alone. Strong induction may use $P\,m$ for every $m < n$, which is what recursion on remainders such as $n \bmod m$ needs.

(thm-sind)=
::::{prf:theorem} Strong induction
:enumerated: false

For every predicate $P : \mathbb N \to \mathrm{Prop}$: if, for every $n$, $P\,m$ for all $m < n$ implies $P\,n$, then $P\,n$ for every $n : \mathbb N$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $H$ be the hypothesis, and let $Q\,n$ say that $P\,m$ holds for every $m \le n$. We prove $Q\,n$ for every $n$ by [induction](#thm-nind). Then $P\,n$ follows from $Q\,n$ with $m := n$, since $\le$ is reflexive ([order on ℕ](#thm-nord)).

First, $P\,\mathrm{zero}$ holds: by $H$ it suffices that $P\,m$ for all $m < \mathrm{zero}$, and there are none, because $m < \mathrm{zero}$ is $\mathrm{succ}\,m \le \mathrm{zero}$, which is impossible by the order on ℕ. For $Q\,\mathrm{zero}$, let $m \le \mathrm{zero}$. If $m = \mathrm{succ}\,m'$, then $\mathrm{succ}\,m' \le \mathrm{zero}$ is impossible again, so $m = \mathrm{zero}$, and $P\,m$ holds.

Now assume $Q\,n$, and let $m \le \mathrm{succ}\,n$. If $m = \mathrm{zero}$, then $m \le n$ (the order on ℕ), so $P\,m$ by $Q\,n$. If $m = \mathrm{succ}\,m'$, then $m' \le n$, by the order on ℕ. We show $P\,(\mathrm{succ}\,m')$ with $H$: let $k < \mathrm{succ}\,m'$, that is, $\mathrm{succ}\,k \le \mathrm{succ}\,m'$. Then $k \le m'$, and $k \le n$ by transitivity, so $P\,k$ by $Q\,n$.
:::
::::

(def-npow)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number power
```
:::
::::

A program decides equality and order on $\mathbb N$ by computing Booleans, and two lemmas say that those Booleans are right.

(def-nbeq)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number boolean equality
```
:::
::::

(def-nble)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number boolean order
```
:::
::::

(lem-beq)=
::::{prf:lemma} Nat.beq is correct
:enumerated: false

For all $m, n : \mathbb N$, `Nat.beq m n = true` implies $m = n$, and `Nat.beq m n = false` implies $m \ne n$.

:::{prf:proof}
:enumerated: false
:class: dropdown

First, `true ≠ false`: the proposition $P\,b :=$ `Bool.rec False (true = true) b` holds at `true` by `Eq.refl` and is `False` at `false`, so part 4 of the [equality laws](#lem-eq) turns `true = false` into a proof of `False`. By part 1 of the equality laws, `false ≠ true` as well.

We prove both claims for every $n$ by [induction](#thm-nind) on $m$, with cases on $n$, using the definition of {term}`Nat.beq <Natural number Boolean equality>`. If both are zero, `Nat.beq` is `true`, and $m = n$; the second claim holds because its hypothesis `true = false` is impossible. If exactly one is zero, `Nat.beq` is `false`; the first claim's hypothesis is impossible, and $m \ne n$ because zero is not a successor ([succ is injective](#lem-natinj)). If $m = \mathrm{succ}\,m'$ and $n = \mathrm{succ}\,n'$, then `Nat.beq m n ≡ Nat.beq m' n'`. If it is `true`, then $m' = n'$ by the induction hypothesis, and $\mathrm{succ}\,m' = \mathrm{succ}\,n'$ by part 3 of the equality laws. If it is `false`, then $m' \ne n'$, and $\mathrm{succ}\,m' \ne \mathrm{succ}\,n'$ because succ is injective.
:::
::::

(def-deceqn)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number decidable equality
```

The proof `_` is [Nat.beq is correct](#lem-beq), by cases on the Boolean `Nat.beq m n`.
:::
::::

(lem-ble)=
::::{prf:lemma} Nat.ble is correct
:enumerated: false

For all $m, n : \mathbb N$, `Nat.ble m n = true` implies $m \le n$, and `Nat.ble m n = false` implies $\lnot(m \le n)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

`true ≠ false` by part 4 of the [equality laws](#lem-eq). We prove both claims for every $n$ by [induction](#thm-nind) on $m$, using the definition of {term}`Nat.ble <Natural number Boolean order>`. For $m = \mathrm{zero}$, `Nat.ble` is `true`, and $\mathrm{zero} \le n$ by the [order on ℕ](#thm-nord); the second claim's hypothesis is impossible. For $m = \mathrm{succ}\,m'$ and $n = \mathrm{zero}$, `Nat.ble` is `false`, and $\lnot(\mathrm{succ}\,m' \le \mathrm{zero})$ by the order on ℕ; the first claim's hypothesis is impossible. For $m = \mathrm{succ}\,m'$ and $n = \mathrm{succ}\,n'$, `Nat.ble m n ≡ Nat.ble m' n'`, and the induction hypothesis together with "$\mathrm{succ}\,m' \le \mathrm{succ}\,n'$ if and only if $m' \le n'$" from the order on ℕ gives both claims.
:::
::::

(def-declen)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number decidable order
```

The proof `_` is [Nat.ble is correct](#lem-ble), by cases on the Boolean `Nat.ble m n`.
:::
::::

Division with remainder repeats a subtraction, so its recursion needs a measure that decreases.

(def-nmod)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number remainder
```

The bound is enough because every step makes $x$ smaller: $x - y < x$ when $0 < y \le x$, by the [order on ℕ](#thm-nord).
:::
::::

(def-ndiv)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number division
```

As for the remainder, the bound is enough because $x - y < x$ when $0 < y \le x$, by the [order on ℕ](#thm-nord).
:::
::::

(def-ndvd)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number divisibility
```
:::
::::

(lem-modeq)=
::::{prf:lemma} Nat.mod_eq, Nat.div_eq
:enumerated: false

For all $m, n : \mathbb N$: if $\mathrm{zero} < m$ and $m \le n$, then $n \% m = (n - m) \% m$ and $n / m = \mathrm{succ}\,((n - m) / m)$. If $n < m$, then $n \% m = n$ and $n / m = \mathrm{zero}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*The recursion in one step.* `Nat.modCore x y` is computed by a function $\mathrm{go}\,b\,x$ that recurses on a bound $b > x$, with $\mathrm{go}\,(\mathrm{succ}\,b)\,x = \mathrm{go}\,b\,(x - y)$ if $0 < y \le x$, and $= x$ otherwise. Its value does not depend on the bound, as long as $b > x$: by [induction](#thm-nind) on $b$, using that $x - y < x$ when $0 < y \le x$ ([order on ℕ](#thm-nord)), so that $b - 1$ is still a bound for $x - y$. Hence `Nat.modCore x y = Nat.modCore (x - y) y` when $0 < y \le x$, and `Nat.modCore x y = x` otherwise. In the same way, `Nat.div.go y x = succ (Nat.div.go y (x - y))` when $0 < y \le x$, and `Nat.div.go y x = zero` otherwise. The conditions in these definitions are evaluated with the lemma on [evaluating if-then-else](#lem-ite), and `Nat.decLe` decides them correctly because [Nat.ble is correct](#lem-ble).

*Remainder.* We first show $x \% m =$ `Nat.modCore x m` for every $x$. For $x = \mathrm{zero}$, $\mathrm{zero} \% m \equiv \mathrm{zero}$, and `Nat.modCore zero m = zero` because $m \le \mathrm{zero}$ fails when $\mathrm{zero} < m$, and nothing is subtracted when $m = \mathrm{zero}$. For $x = \mathrm{succ}\,k$, the definition of the {term}`remainder <Natural number remainder>` gives `Nat.modCore (succ k) m` if $m \le \mathrm{succ}\,k$, and $\mathrm{succ}\,k$ otherwise, and in the second case `Nat.modCore (succ k) m` is also $\mathrm{succ}\,k$. Now if $\mathrm{zero} < m \le n$, then $n \% m =$ `Nat.modCore n m` $=$ `Nat.modCore (n - m) m` $= (n - m) \% m$. If $n < m$, then $\lnot(m \le n)$: otherwise $\mathrm{succ}\,n \le m \le n$, and $\mathrm{succ}\,n \le n$ fails for every $n$, by induction on $n$ using the order on ℕ. So $n \% m =$ `Nat.modCore n m` $= n$.

*Quotient.* If $\mathrm{zero} < m$, then $n / m =$ `Nat.div.go m n` by the definition of {term}`division <Natural number division>` and the lemma on evaluating if-then-else, and the two equations for `Nat.div.go` give the two claims. If $n < m$ and $m = \mathrm{zero}$, there is nothing to prove, because $n < \mathrm{zero}$ is impossible. Rewriting along these equations uses the [equality laws](#lem-eq).
:::
::::

(lem-divmod)=
::::{prf:lemma} Division with remainder on $\mathbb N$
:enumerated: false

For all $k, m, n : \mathbb N$:

1. $n \% m + m \cdot (n / m) = n$;
2. if $\mathrm{zero} < m$, then $n \% m < m$;
3. if $m \mid n$, then $(n / m) \cdot m = n$;
4. if $m \ne \mathrm{zero}$, then $(m \cdot k) / m = k$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Parts 1 and 2,* by [strong induction](#thm-sind) on $n$. If $m = \mathrm{zero}$, then $n \% \mathrm{zero} = n$ (nothing is subtracted) and $n / \mathrm{zero} = \mathrm{zero}$ by the definition of {term}`division <Natural number division>`, so part 1 reads $n + \mathrm{zero} \cdot \mathrm{zero} = n$, and part 2 has nothing to prove. Let $\mathrm{zero} < m$. If $n < m$, then $n \% m = n$ and $n / m = \mathrm{zero}$ by [Nat.mod_eq](#lem-modeq), which gives both parts. Otherwise $m \le n$, by totality of $\le$ and part 3 of the [order on ℕ](#thm-nord). Then $n - m < n$ by the order on ℕ, so the induction hypothesis applies to $n - m$, and by Nat.mod_eq,

$$n \% m + m \cdot (n / m) = (n - m) \% m + m \cdot \bigl((n - m)/m\bigr) + m = (n - m) + m = n,$$

using the defining equation $m \cdot \mathrm{succ}\,q \equiv m \cdot q + m$, [arithmetic on ℕ](#thm-narith), and $n = m + (n - m)$ from the order on ℕ. Part 2 for $n$ is part 2 for $n - m$, since $n \% m = (n - m) \% m$.

*Part 4,* by strong induction on $k$. Since $m \ne \mathrm{zero}$, $m = \mathrm{succ}\,m'$, so $\mathrm{zero} < m$ by the order on ℕ. If $k = \mathrm{zero}$, then $m \cdot \mathrm{zero} \equiv \mathrm{zero}$, and $\mathrm{zero} / m = \mathrm{zero}$ by Nat.mod_eq, since $\mathrm{zero} < m$. If $k = \mathrm{succ}\,k'$, then $m \cdot k \equiv m \cdot k' + m$, and $m \le m \cdot k' + m$ (from $m \le j + m$ for every $j$, by induction on $j$ with `step`). By Nat.mod_eq and arithmetic on ℕ, $(m \cdot k' + m)/m = \mathrm{succ}\,((m \cdot k' + m - m)/m) = \mathrm{succ}\,((m \cdot k')/m)$, which is $\mathrm{succ}\,k'$ by the induction hypothesis.

*Part 3.* Let $n = m \cdot c$, as {term}`divisibility <Natural number divisibility>` says. If $m = \mathrm{zero}$, then $n = \mathrm{zero}$ by arithmetic on ℕ, and both sides are zero. Otherwise $(n / m) \cdot m = c \cdot m = m \cdot c = n$ by part 4 and commutativity. The rewriting steps use the [equality laws](#lem-eq).
:::
::::

(def-ngcd)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-greatest common divisor
```

The bound is enough because the first argument shrinks: $n \% m < m$ when $m \ne \mathrm{zero}$, by [division with remainder](#lem-divmod), since then $\mathrm{zero} < m$ by the [order on ℕ](#thm-nord).
:::
::::

(def-ncoprime)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-coprime)
:::
::::

(lem-parity)=
::::{prf:lemma} Parity of successors
:enumerated: false

For every $n : \mathbb N$: if $n \% 2 = \mathrm{zero}$, then $\mathrm{succ}\,n \% 2 \ne \mathrm{zero}$, and if $n \% 2 \ne \mathrm{zero}$, then $\mathrm{succ}\,n \% 2 = \mathrm{zero}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

First, $\mathrm{succ}\,(\mathrm{succ}\,n) \% 2 = n \% 2$ for every $n$: since $\mathrm{zero} < 2$ and $2 \le \mathrm{succ}\,(\mathrm{succ}\,n)$ by the [order on ℕ](#thm-nord), [Nat.mod_eq](#lem-modeq) gives $\mathrm{succ}\,(\mathrm{succ}\,n) \% 2 = (\mathrm{succ}\,(\mathrm{succ}\,n) - 2) \% 2$, and $\mathrm{succ}\,(\mathrm{succ}\,n) - 2 \equiv \mathrm{pred}\,(\mathrm{pred}\,(\mathrm{succ}\,(\mathrm{succ}\,n))) \equiv n$.

Next, by [induction](#thm-nind) on $n$, either $n \% 2 = 0$ and $\mathrm{succ}\,n \% 2 = 1$, or $n \% 2 = 1$ and $\mathrm{succ}\,n \% 2 = 0$. For $n = \mathrm{zero}$: $\mathrm{zero} \% 2 \equiv \mathrm{zero}$, and $1 \% 2 = 1$ by Nat.mod_eq, since $1 < 2$ holds by `refl`. For the step, $\mathrm{succ}\,(\mathrm{succ}\,n) \% 2 = n \% 2$ turns each alternative for $n$ into the other one for $\mathrm{succ}\,n$, rewriting with the [equality laws](#lem-eq).

Now suppose $n \% 2 = \mathrm{zero}$. In the first alternative, $\mathrm{succ}\,n \% 2 = 1 \ne \mathrm{zero}$, because [succ is injective](#lem-natinj). The second alternative would give $1 = n \% 2 = \mathrm{zero}$, which is impossible, so `False.rec` gives the claim. If instead $n \% 2 \ne \mathrm{zero}$, the first alternative is impossible, and the second gives $\mathrm{succ}\,n \% 2 = \mathrm{zero}$.
:::
::::

(lem-gcd)=
::::{prf:lemma} GCD laws
:enumerated: false

For all $k, m, n : \mathbb N$:

1. $\gcd\,\mathrm{zero}\,n = n$ and $\gcd\,(\mathrm{succ}\,m)\,n = \gcd\,(n \% \mathrm{succ}\,m)\,(\mathrm{succ}\,m)$;
2. $\gcd\,m\,n \mid m$ and $\gcd\,m\,n \mid n$;
3. if $k \mid m$ and $k \mid n$, then $k \mid \gcd\,m\,n$;
4. $\gcd\,m\,n = \gcd\,n\,m$ and $\gcd\,n\,1 = 1$;
5. if $\gcd\,m\,n = \mathrm{zero}$, then $m = \mathrm{zero}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* The recursion on a bound gives the same value for every bound that is large enough, by [induction](#thm-nind) on the bound, because $n \% m < m$ when $m \ne \mathrm{zero}$ ([division with remainder](#lem-divmod) and the [order on ℕ](#thm-nord)). So $\gcd\,m\,n =$ `if m = zero then n else gcd (n % m) m` for all $m, n$. For $m = \mathrm{zero}$ the condition holds by `Eq.refl`, and for $\mathrm{succ}\,m$ it fails because [succ is injective](#lem-natinj), so [evaluating if-then-else](#lem-ite) gives part 1.

*Part 2,* by [strong induction](#thm-sind) on $m$. For $m = \mathrm{zero}$, $\gcd = n$, and $n \mid \mathrm{zero}$ and $n \mid n$, since $\mathrm{zero} = n \cdot \mathrm{zero}$ and $n = n \cdot 1$. For $m = \mathrm{succ}\,m'$, let $g := \gcd\,(n \% m)\,m$, which is $\gcd\,m\,n$ by part 1. Since $n \% m < m$, the induction hypothesis gives $n \% m = g \cdot a$ and $m = g \cdot b$. By division with remainder, $n = n \% m + m \cdot (n / m) = g \cdot (a + b \cdot (n / m))$, using [arithmetic on ℕ](#thm-narith). So $g$ divides $m$ and $n$.

*Part 3.* We first show that $k \mid a + b$ and $k \mid b$ imply $k \mid a$. Let $a + b = k \cdot c$ and $b = k \cdot d$. By totality of $\le$, $d \le c$ or $c \le d$. If $d \le c$, then $c = d + (c - d)$ (order on ℕ), so $a + k \cdot d = k \cdot (c - d) + k \cdot d$, and cancelling $k \cdot d$ (arithmetic on ℕ) gives $a = k \cdot (c - d)$. If $c \le d$, then $d = c + e$ with $e := d - c$, so $(a + k \cdot e) + k \cdot c = \mathrm{zero} + k \cdot c$, cancelling gives $a + k \cdot e = \mathrm{zero}$, and so $a = \mathrm{zero} = k \cdot \mathrm{zero}$.

Now we prove part 3 by strong induction on $m$. For $m = \mathrm{zero}$, $\gcd = n$, and $k \mid n$. For $m = \mathrm{succ}\,m'$, let $m = k \cdot e$. Then $k$ divides $m \cdot (n / m) = k \cdot (e \cdot (n / m))$ and $n = n \% m + m \cdot (n / m)$, so $k \mid n \% m$ by the claim above. The induction hypothesis for $n \% m < m$ gives $k \mid \gcd\,(n \% m)\,m$, which is $\gcd\,m\,n$ by part 1.

*Part 4.* By parts 2 and 3, $\gcd\,m\,n$ divides $\gcd\,n\,m$, and $\gcd\,n\,m$ divides $\gcd\,m\,n$. Two natural numbers $a$ and $b$ that divide each other are equal, as Lean's `Nat.dvd_antisymm` shows. If $b = \mathrm{zero}$, then $a = b \cdot c = \mathrm{zero}$ by arithmetic on ℕ, and likewise if $a = \mathrm{zero}$. Otherwise $b = a \cdot c$ with $c \ne \mathrm{zero}$, since $a \cdot \mathrm{zero} \equiv \mathrm{zero}$ and $b \ne \mathrm{zero}$, so $c = \mathrm{succ}\,c'$ and $b \equiv a \cdot c' + a = a + a \cdot c'$. Then $a \le b$, since $a \le a + k$ for every $k$ by induction on $k$, using `step`. In the same way $b \le a$. So $b = a + (b - a)$ and $a = b + (a - b)$ by the order on ℕ, hence $a + \mathrm{zero} = a + ((b - a) + (a - b))$, and cancelling $a$ (arithmetic on ℕ) gives $(b - a) + (a - b) = \mathrm{zero}$, so $b - a = \mathrm{zero}$ and $b = a + \mathrm{zero} \equiv a$. For the second claim, $\gcd\,n\,1 = \gcd\,1\,n = \gcd\,(n \% 1)\,1$ by the first claim and part 1. Since $n \% 1 < 1$ by division with remainder, $n \% 1 = \mathrm{zero}$: a successor $\mathrm{succ}\,j < 1$ would give $\mathrm{succ}\,j \le \mathrm{zero}$ by the order on ℕ. So $\gcd\,n\,1 = \gcd\,\mathrm{zero}\,1 = 1$ by part 1.

*Part 5.* By part 2, $m = \gcd\,m\,n \cdot c = \mathrm{zero} \cdot c$, which is zero by arithmetic on ℕ. Rewriting steps throughout use the [equality laws](#lem-eq).
:::
::::

(lem-gcdfacts)=
::::{prf:lemma} Coprimality
:enumerated: false

For all $a, b, c, m, n : \mathbb N$:

1. if $\gcd\,m\,n \ne \mathrm{zero}$, then $m / \gcd\,m\,n$ and $n / \gcd\,m\,n$ are {term}`coprime <Coprime>`;
2. if $a$ and $b$ are coprime and $a \mid b \cdot c$, then $a \mid c$;
3. if $a$ is coprime to $b$ and to $c$, then $a$ is coprime to $b \cdot c$.

:::{prf:proof}
:enumerated: false
:class: dropdown

We use five facts. Rewriting uses the [equality laws](#lem-eq), and the algebra uses [arithmetic on ℕ](#thm-narith).

(i) If $g \ne \mathrm{zero}$ and $g \cdot x = g \cdot y$, then $x = y$, because $x = (g \cdot x)/g = (g \cdot y)/g = y$ by part 4 of [division with remainder](#lem-divmod).

(ii) If $x \cdot y = 1$, then $x = 1$. If $y = \mathrm{zero}$, then $x \cdot y \equiv \mathrm{zero} \ne 1$ ([succ is injective](#lem-natinj)). If $y = \mathrm{succ}\,y'$ and $x = \mathrm{zero}$, then $x \cdot y = \mathrm{zero} \ne 1$. If $y = \mathrm{succ}\,y'$ and $x = \mathrm{succ}\,x'$, then $x \cdot y \equiv x \cdot y' + \mathrm{succ}\,x' \equiv \mathrm{succ}\,(x \cdot y' + x')$, so $x \cdot y' + x' = \mathrm{zero}$ because succ is injective, hence $x' = \mathrm{zero}$ and $x = 1$.

(iii) If $a \mid b$ and $b \mid a$, then $a = b$. Let $b = a \cdot u$ and $a = b \cdot v$. Then $a = a \cdot (u \cdot v)$. If $a = \mathrm{zero}$, then $b = \mathrm{zero} \cdot u = \mathrm{zero}$. Otherwise $a \cdot 1 = a \cdot (u \cdot v)$, so $u \cdot v = 1$ by (i), $u = 1$ by (ii), and $b = a \cdot 1 = a$.

(iv) If $c \ne \mathrm{zero}$ and $c \cdot h \mid c \cdot a$, then $h \mid a$: from $c \cdot a = (c \cdot h) \cdot e = c \cdot (h \cdot e)$, (i) gives $a = h \cdot e$.

(v) If $c \ne \mathrm{zero}$, then $\gcd\,(c \cdot a)\,(c \cdot b) = c \cdot \gcd\,a\,b$. Lean proves this as `Nat.gcd_mul_left`, by `Nat.gcd.induction`, which is [strong induction](#thm-sind) on $a$ for all $b$ at once. For $a = \mathrm{zero}$, both sides are $c \cdot b$ by part 1 of the [GCD laws](#lem-gcd), since $c \cdot \mathrm{zero} \equiv \mathrm{zero}$. For $a \ne \mathrm{zero}$, part 1 of the GCD laws gives $\gcd\,(c \cdot a)\,(c \cdot b) = \gcd\,((c \cdot b) \% (c \cdot a))\,(c \cdot a)$ and $\gcd\,a\,b = \gcd\,(b \% a)\,a$, with $b \% a < a$. The remainder $(c \cdot b) \% (c \cdot a)$ is $c \cdot (b \% a)$: by division with remainder, $c \cdot b = c \cdot (b \% a) + (c \cdot a) \cdot (b / a)$ with $c \cdot (b \% a) < c \cdot a$ because $b \% a < a$ and $c \ne \mathrm{zero}$ ([order on ℕ](#thm-nord)), and also $c \cdot b = (c \cdot b) \% (c \cdot a) + (c \cdot a) \cdot ((c \cdot b) / (c \cdot a))$ with the remainder below $c \cdot a$, and a remainder below $c \cdot a$ that leaves a multiple of $c \cdot a$ is determined by $c \cdot b$, since two multiples of $c \cdot a$ that differ by less than $c \cdot a$ are equal (the order on ℕ and arithmetic on ℕ). So the induction hypothesis for $b \% a < a$ gives $\gcd\,(c \cdot (b \% a))\,(c \cdot a) = c \cdot \gcd\,(b \% a)\,a$, which is the claim.

*Part 1.* Let $g := \gcd\,m\,n \ne \mathrm{zero}$, and write $m = g \cdot a$ and $n = g \cdot b$ (GCD laws). Then $m / g = a$ and $n / g = b$ by division with remainder, and $g \cdot 1 = g = \gcd\,(g \cdot a)\,(g \cdot b) = g \cdot \gcd\,a\,b$ by (v), so $\gcd\,a\,b = 1$ by (i).

*Part 2.* If $c = \mathrm{zero}$, then $a \mid c$ since $\mathrm{zero} = a \cdot \mathrm{zero}$. Otherwise $a$ divides $c \cdot a$ and $b \cdot c = c \cdot b$, so by the GCD laws and (v), $a \mid \gcd\,(c \cdot a)\,(c \cdot b) = c \cdot \gcd\,a\,b = c \cdot 1 = c$.

*Part 3.* Let $d := \gcd\,a\,(b \cdot c)$ and $e := \gcd\,d\,b$. Then $e$ divides $d$, which divides $a$, and $e$ divides $b$, so $e \mid \gcd\,a\,b = 1$, and $e = 1$ by (ii). So $d$ and $b$ are coprime, and $d \mid b \cdot c$, so $d \mid c$ by part 2. Then $d$ divides $a$ and $c$, so $d \mid \gcd\,a\,c = 1$, and $d = 1$ by (ii).
:::
::::
