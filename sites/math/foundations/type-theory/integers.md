---
title: "ℤ: Int (Lean core)"
subtitle: "The integers as an inductive type with two constructors"
label: page-type-theory-integers
# subject: "Type theory"
description: "Lean's integers, each a natural number or the negative of a successor, with their arithmetic, order, decidable equality and order, division with remainder and absolute value, and the proofs that they form a commutative ring with a linear order."
---

An integer is a natural number $n$, or the negative number $-(n + 1)$. Lean's `Int` has one constructor for each kind, so that every integer has exactly one form, and its operations are defined by cases on the forms. The proofs below then argue by cases too, and the main tool is `Int.subNatNat m n`, the integer $m - n$ for natural numbers $m$ and $n$.

(type-theory-def-integer)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer in lean
```
:::
::::

`ofNat n` is the natural number $n$ as an integer, and `negSucc n` stands for $-(n + 1)$.

(type-theory-def-integer-zero-and-one)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer zero and one in lean
```
:::
::::

(type-theory-def-negation-of-natural-number)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-negation of a natural number in lean
```
:::
::::

`Int.negOfNat n` stands for $-n$.

(type-theory-def-integer-negation)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer negation in lean
```
:::
::::

(type-theory-def-integer-difference-of-naturals)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer difference of naturals in lean
```
:::
::::

`Int.subNatNat m n` stands for $m - n$.

(type-theory-def-integer-addition)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer addition in lean
```
:::
::::

(type-theory-def-integer-multiplication)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer multiplication in lean
```
:::
::::

(type-theory-def-integer-subtraction)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer subtraction in lean
```
:::
::::

(type-theory-def-integer-absolute-value)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer absolute value in lean
```
:::
::::

(type-theory-def-integer-power)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer power in lean
```
:::
::::

(type-theory-def-integer-division)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer division in lean
```
:::
::::

By these cases, $a / 0 = 0$ for every $a$, and for $b > 0$ the quotient rounds down: $-1$ is `negSucc 0`, so $-1 / 2 =$ `negSucc (0 / 2)` $= -1$.

(type-theory-def-integer-remainder)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer remainder in lean
```
:::
::::

(type-theory-def-integer-to-natural-number)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer to natural number in lean
```
:::
::::

Every negative integer goes to zero.

(type-theory-def-integer-divisibility)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer divisibility in lean
```
:::
::::

The order on $\mathbb Z$ is defined through the integers that are natural numbers.

(type-theory-def-integer-nonnegativity)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer nonnegativity in lean
```
:::
::::

(type-theory-def-integer-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer order in lean
```
:::
::::

(type-theory-def-integer-strict-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer strict order in lean
```
:::
::::

(type-theory-lemma-integer-constructors-injective)=
::::{prf:lemma} The constructors of $\mathbb Z$ are injective {topics}`Integer; constructors in Lean`
:enumerated: false

For all $m, n : \mathbb N$: `ofNat m = ofNat n` implies $m = n$, `negSucc m = negSucc n` implies $m = n$, and `ofNat m ≠ negSucc n`.

:::{prf:proof}
:enumerated: false
:class: dropdown

We use the recursor of the {term}`integers <Integer in Lean>`, in the same way as the recursor of $\mathbb N$ is used to show that succ is injective. Let $g :=$ `Int.rec (fun n ↦ n) (fun _ ↦ zero)`, so that `g (ofNat n) ≡ n`. From `ofNat m = ofNat n`, part 3 of the [equality laws](#type-theory-lemma-equality-laws) gives $g\,(\mathtt{ofNat}\,m) = g\,(\mathtt{ofNat}\,n)$, which is $m = n$. With `Int.rec (fun _ ↦ zero) (fun n ↦ n)` the same argument works for `negSucc`. For the last claim, let $P :=$ `Int.rec (fun _ ↦ zero = zero) (fun _ ↦ False)`, a proposition for each integer. `Eq.refl zero` proves `P (ofNat m)`, so if `ofNat m = negSucc n`, part 4 of the equality laws gives a proof of `P (negSucc n)`, which is `False`.
:::
::::

(type-theory-lemma-negative-integers-not-nonnegative)=
::::{prf:lemma} Negative integers are not nonnegative
:enumerated: false

For every $n : \mathbb N$, $\lnot$`NonNeg (negSucc n)`.

:::{prf:proof}
:enumerated: false
:class: dropdown

By the recursor `NonNeg.rec` of {term}`nonnegativity <Integer nonnegativity in Lean>`, every $a$ with `NonNeg a` is `ofNat m` for some $m$, since `NonNeg.mk` is the only constructor. So it suffices that `ofNat m ≠ negSucc n`, which holds because [the constructors of ℤ are injective](#type-theory-lemma-integer-constructors-injective).
:::
::::

(type-theory-def-integer-decidable-nonnegativity)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer decidable nonnegativity in lean
```
:::
::::

The proof `_` is [negative integers are not nonnegative](#type-theory-lemma-negative-integers-not-nonnegative).

(type-theory-def-integer-decidable-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer decidable order in lean
```
:::
::::

(type-theory-def-integer-decidable-strict-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer decidable strict order in lean
```
:::
::::

(type-theory-def-integer-decidable-equality)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer decidable equality in lean
```
:::
::::

The proofs come from two lemmas. When $a = b$, part 3 of the [equality laws](#type-theory-lemma-equality-laws) gives `ofNat a = ofNat b` and `negSucc a = negSucc b`. When $a \ne b$, and when the two forms differ, [the constructors of ℤ are injective](#type-theory-lemma-integer-constructors-injective) gives the inequality.

(type-theory-lemma-integer-difference-of-naturals)=
::::{prf:lemma} subNatNat laws {topics}`Integer difference of naturals in Lean; laws`
:enumerated: false

For all $k, m, n : \mathbb N$:

1. `subNatNat (m + k) (n + k) = subNatNat m n` (`Int.subNatNat_add_add`), and `subNatNat n n = 0` (`Int.subNatNat_self`);
2. `subNatNat (m + n) k = ofNat m + subNatNat n k` (`Int.subNatNat_add`);
3. `subNatNat m n + negSucc k = subNatNat m (n + succ k)` (`Int.subNatNat_add_negSucc`).

:::{prf:proof}
:enumerated: false
:class: dropdown

All algebra on natural numbers here is [arithmetic on ℕ](#type-theory-theorem-natural-number-arithmetic), and rewriting uses the [equality laws](#type-theory-lemma-equality-laws). By the definition of the {term}`difference of naturals <Integer difference of naturals in Lean>`, `subNatNat m n` is `ofNat (m − n)` when $n - m = \mathrm{zero}$, and `negSucc j` when $n - m = \mathrm{succ}\,j$. Every natural number is zero or a successor, so one of the two cases applies. In the first case $m = n + i$ with $i := m - n$, and in the second $n = m + \mathrm{succ}\,j$. Lean packages this as `Int.subNatNat_elim`: every pair $m, n$ has $m = n + i$ and `subNatNat m n = ofNat i`, or $n = m + \mathrm{succ}\,j$ and `subNatNat m n = negSucc j`. We also use that $\mathrm{zero} - j = \mathrm{zero}$ for every $j$, by induction on $j$ with `Nat.rec`, since $\mathrm{zero} - \mathrm{succ}\,i \equiv \mathrm{pred}\,(\mathrm{zero} - i)$ and $\mathrm{pred}\,\mathrm{zero} \equiv \mathrm{zero}$.

*Part 1.* Lean first proves `subNatNat (m + n) m = ofNat n` (`Int.subNatNat_add_left`): $m - (m + n) = (\mathrm{zero} + m) - (n + m) = \mathrm{zero} - n = \mathrm{zero}$ and $(m + n) - m = n$. It also proves `subNatNat m (m + succ n) = negSucc n` (`Int.subNatNat_add_right`), since $(m + \mathrm{succ}\,n) - m = \mathrm{succ}\,n$. Then `subNatNat_add_add` follows by `subNatNat_elim` on $m$ and $n$. If $m = n + i$, then `subNatNat (n + i + k) (n + k)` is `subNatNat ((n + k) + i) (n + k) = ofNat i` by `subNatNat_add_left`. If $n = m + \mathrm{succ}\,j$, then `subNatNat (m + k) (m + succ j + k)` is `subNatNat (m + k) ((m + k) + succ j) = negSucc j` by `subNatNat_add_right`. For `subNatNat_self`, $n - n = \mathrm{zero}$, so `subNatNat n n` is `ofNat (n − n)`, which is `ofNat zero`, that is, $0$.

*Part 2.* Lean splits on $k \le n$ or $n < k$, that is, $n = k + i$ or $k = n + \mathrm{succ}\,j$. If $n = k + i$, then `subNatNat n k = ofNat i`, and the right side is `ofNat m + ofNat i = ofNat (m + i)` by the definition of {term}`addition <Integer addition in Lean>`. The left side is `subNatNat ((m + i) + k) (zero + k)`, which is `subNatNat (m + i) zero` by part 1, and that is `ofNat (m + i)` because $\mathrm{zero} - (m + i) = \mathrm{zero}$. If $k = n + \mathrm{succ}\,j$, then `subNatNat n k = negSucc j`, and the right side is `ofNat m + negSucc j = subNatNat m (succ j)`. The left side is `subNatNat (m + n) (succ j + n)`, which is `subNatNat m (succ j)` by part 1.

*Part 3.* Lean splits on $n \le m$ or $m < n$. If $n \le m$, then $m = n + j$ with $j := m - n$, the left side is `ofNat j + negSucc k = subNatNat j (succ k)`, and the right side is `subNatNat (j + n) (succ k + n)`, which is the same by part 1 (Lean's `Int.subNatNat_sub`). If $m < n$, then $n = m + \mathrm{succ}\,j$, and the left side is `negSucc j + negSucc k = negSucc (succ (j + k))`. On the right, $(n + \mathrm{succ}\,k) - m = (\mathrm{succ}\,j + \mathrm{succ}\,k + m) - (\mathrm{zero} + m) = \mathrm{succ}\,(\mathrm{succ}\,(j + k))$, so the right side is `negSucc (succ (j + k))` too.
:::
::::

(type-theory-theorem-integer-commutative-ring)=
::::{prf:theorem} $\mathbb Z$ is a commutative ring {topics}`Integer; arithmetic in Lean, Commutative ring; the integers`
:enumerated: false

For all $a, b, c : \mathbb Z$: $+$ and $\cdot$ are associative and commutative, $a + 0 = 0 + a = a$, $-a + a = 0$, $a - b = a + -b$, $a \cdot 1 = 1 \cdot a = a$, $a \cdot 0 = 0 \cdot a = 0$, and $a \cdot (b + c) = a \cdot b + a \cdot c$ and $(a + b) \cdot c = a \cdot c + b \cdot c$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Lean proves each law by cases on the forms of $a$, $b$ and $c$, computing both sides with the definitions of {term}`addition <Integer addition in Lean>`, {term}`multiplication <Integer multiplication in Lean>`, {term}`negation <Integer negation in Lean>` and {term}`negOfNat <Negation of a natural number in Lean>`. The [subNatNat laws](#type-theory-lemma-integer-difference-of-naturals) handle the cases with mixed signs. Algebra on natural numbers is [arithmetic on ℕ](#type-theory-theorem-natural-number-arithmetic), and rewriting uses the [equality laws](#type-theory-lemma-equality-laws).

*Addition.* `Int.add_comm`: for two `ofNat` or two `negSucc`, both sides are the same by commutativity of $+$ on ℕ, and for `ofNat m` and `negSucc n` in either order, both sides are `subNatNat m (succ n)` by definition. `Int.add_zero`: $\mathtt{ofNat}\,m + \mathtt{ofNat}\,\mathrm{zero} = \mathtt{ofNat}\,(m + \mathrm{zero}) \equiv \mathtt{ofNat}\,m$, and $\mathtt{negSucc}\,m + \mathtt{ofNat}\,\mathrm{zero} = \mathtt{subNatNat}\,\mathrm{zero}\,(\mathrm{succ}\,m) \equiv \mathtt{negSucc}\,m$, since $\mathrm{succ}\,m - \mathrm{zero} \equiv \mathrm{succ}\,m$. Then `Int.zero_add` follows by commutativity. `Int.add_assoc` comes down to two cases, and commutativity turns every other case with mixed signs into one of them:

- $(\mathtt{ofNat}\,m + \mathtt{ofNat}\,n) + c = \mathtt{ofNat}\,m + (\mathtt{ofNat}\,n + c)$. For $c = \mathtt{ofNat}\,k$, this is associativity on ℕ. For $c = \mathtt{negSucc}\,k$, it says `subNatNat (m + n) (succ k) = ofNat m + subNatNat n (succ k)`, which is part 2 of the subNatNat laws.
- $(\mathtt{negSucc}\,m + \mathtt{negSucc}\,n) + \mathtt{ofNat}\,k = \mathtt{negSucc}\,m + (\mathtt{negSucc}\,n + \mathtt{ofNat}\,k)$. The left side is `subNatNat k (succ (succ (m + n)))`. By commutativity, the right side is `subNatNat k (succ n) + negSucc m`, which is `subNatNat k (succ n + succ m)` by part 3 of the subNatNat laws. And $\mathrm{succ}\,n + \mathrm{succ}\,m = \mathrm{succ}\,(\mathrm{succ}\,(m + n))$.

When all three are `negSucc`, both sides are `negSucc` of the same natural number, by arithmetic on ℕ.

*Negation.* `Int.add_left_neg`, $-a + a = 0$, by cases: $-\mathtt{ofNat}\,\mathrm{zero} + \mathtt{ofNat}\,\mathrm{zero} \equiv 0$. Next, $-\mathtt{ofNat}\,(\mathrm{succ}\,m) + \mathtt{ofNat}\,(\mathrm{succ}\,m) = \mathtt{negSucc}\,m + \mathtt{ofNat}\,(\mathrm{succ}\,m) = \mathtt{subNatNat}\,(\mathrm{succ}\,m)\,(\mathrm{succ}\,m)$. Similarly, $-\mathtt{negSucc}\,m + \mathtt{negSucc}\,m = \mathtt{ofNat}\,(\mathrm{succ}\,m) + \mathtt{negSucc}\,m$ is the same subNatNat. That subNatNat is $0$ by part 1 of the subNatNat laws. $a - b = a + -b$ is the definition of {term}`subtraction <Integer subtraction in Lean>` (`Int.sub_eq_add_neg` is `rfl`).

*Multiplication.* `Int.mul_comm`: by cases, using commutativity of $\cdot$ on ℕ. `Int.mul_zero`: $\mathtt{ofNat}\,m \cdot \mathtt{ofNat}\,\mathrm{zero} = \mathtt{ofNat}\,(m \cdot \mathrm{zero}) \equiv 0$ and $\mathtt{negSucc}\,m \cdot \mathtt{ofNat}\,\mathrm{zero} = \mathtt{negOfNat}\,(\mathrm{succ}\,m \cdot \mathrm{zero}) \equiv \mathtt{negOfNat}\,\mathrm{zero} \equiv 0$. `Int.one_mul`: $1 \cdot \mathtt{ofNat}\,n = \mathtt{ofNat}\,(1 \cdot n)$ and $1 \cdot \mathtt{negSucc}\,n = \mathtt{negOfNat}\,(1 \cdot \mathrm{succ}\,n) \equiv \mathtt{negSucc}\,(1 \cdot n)$, since $1 \cdot \mathrm{succ}\,n \equiv \mathrm{succ}\,(1 \cdot n)$, and $1 \cdot n = n$. `Int.zero_mul` and `Int.mul_one` follow by commutativity.

For `Int.mul_assoc`, Lean first proves four facts. The first and third are by cases on $n$: for $n = \mathrm{zero}$ both sides are $0$, and for $n = \mathrm{succ}\,j$ they are equal by definition. The second and fourth follow from them by commutativity on ℤ and on ℕ.

- `ofNat m · negOfNat n = negOfNat (m · n)` (`Int.ofNat_mul_negOfNat`);
- `negOfNat m · ofNat n = negOfNat (m · n)` (`Int.negOfNat_mul_ofNat`);
- `negSucc m · negOfNat n = ofNat (succ m · n)` (`Int.negSucc_mul_negOfNat`);
- `negOfNat n · negSucc m = ofNat (n · succ m)` (`Int.negOfNat_mul_negSucc`).

In each of the eight cases for $a$, $b$ and $c$, these four facts and the definition of multiplication turn both sides into `ofNat` or `negOfNat` of a product of natural numbers. For example, $(\mathtt{negSucc}\,m \cdot \mathtt{negSucc}\,n) \cdot \mathtt{ofNat}\,k = \mathtt{ofNat}\,((\mathrm{succ}\,m \cdot \mathrm{succ}\,n) \cdot k)$, and $\mathtt{negSucc}\,m \cdot (\mathtt{negSucc}\,n \cdot \mathtt{ofNat}\,k) = \mathtt{negSucc}\,m \cdot \mathtt{negOfNat}\,(\mathrm{succ}\,n \cdot k) = \mathtt{ofNat}\,(\mathrm{succ}\,m \cdot (\mathrm{succ}\,n \cdot k))$. In every case the two products are equal by associativity on ℕ.

*Distributivity.* For `Int.mul_add`, Lean uses four more facts:

- `negOfNat n = subNatNat zero n` (`Int.negOfNat_eq_subNatNat_zero`), by cases on $n$. For $n = \mathrm{zero}$, both sides are $0$, since $\mathrm{zero} - \mathrm{zero} \equiv \mathrm{zero}$. For $n = \mathrm{succ}\,j$, both are `negSucc j`, since $\mathrm{succ}\,j - \mathrm{zero} \equiv \mathrm{succ}\,j$.
- `negOfNat m + negOfNat n = negOfNat (m + n)` (`Int.negOfNat_add`), by cases on $m$ and $n$: with a zero this is $a + 0 = a$ or $0 + a = a$, and $\mathtt{negSucc}\,i + \mathtt{negSucc}\,j = \mathtt{negSucc}\,(\mathrm{succ}\,(i + j))$, where $\mathrm{succ}\,i + \mathrm{succ}\,j = \mathrm{succ}\,(\mathrm{succ}\,(i + j))$.
- `ofNat m · subNatNat n k = subNatNat (m · n) (m · k)` (`Int.ofNat_mul_subNatNat`), by cases on $k \le n$ or $n < k$. Two instances of the subNatNat laws do the work here: `subNatNat (x + y) y = ofNat x + subNatNat y y = ofNat x` by parts 2 and 1 and $a + 0 = a$, and `subNatNat y (y + z) = subNatNat (zero + y) (z + y) = subNatNat zero z` by part 1. If $n = k + i$, then `subNatNat n k = ofNat i`, so the left side is $\mathtt{ofNat}\,m \cdot \mathtt{ofNat}\,i = \mathtt{ofNat}\,(m i)$, and the right side is `subNatNat (m i + m k) (m k) = ofNat (m i)`. If $k = n + \mathrm{succ}\,i$, then `subNatNat n k = subNatNat zero (succ i) = negSucc i`, so the left side is $\mathtt{ofNat}\,m \cdot \mathtt{negSucc}\,i = \mathtt{negOfNat}\,(m \cdot \mathrm{succ}\,i)$. The right side is `subNatNat (m n) (m n + m · succ i) = subNatNat zero (m · succ i)`, which is `negOfNat (m · succ i)` by the first fact.
- `negSucc m · subNatNat n k = subNatNat (succ m · k) (succ m · n)` (`Int.negSucc_mul_subNatNat`), in the same way. If $n = k + i$, both sides are `negOfNat (succ m · i)`. If $k = n + \mathrm{succ}\,i$, both sides are `ofNat (succ m · succ i)`.

Then each of the eight cases of $a \cdot (b + c) = a \cdot b + a \cdot c$ is a computation. When $b$ and $c$ have the same sign, both sides are `ofNat` or `negOfNat` of the same natural number, by `negOfNat_add` and distributivity on ℕ. When $b$ and $c$ have different signs, $b + c$ is a subNatNat. Then the left side is a subNatNat by the last two facts. On the right, one product is `ofNat` and the other `negOfNat`. Writing the `negOfNat` as `subNatNat zero _` and adding with part 2 of the subNatNat laws, after commutativity if needed, gives the same subNatNat. For example, $\mathtt{ofNat}\,m \cdot (\mathtt{ofNat}\,n + \mathtt{negSucc}\,k) = \mathtt{subNatNat}\,(m n)\,(m \cdot \mathrm{succ}\,k)$, and $\mathtt{ofNat}\,(m n) + \mathtt{subNatNat}\,\mathrm{zero}\,(m \cdot \mathrm{succ}\,k) = \mathtt{subNatNat}\,(m n + \mathrm{zero})\,(m \cdot \mathrm{succ}\,k)$. `Int.add_mul` follows from `Int.mul_add` by commutativity of $\cdot$.
:::
::::

(type-theory-lemma-integer-negation-laws)=
::::{prf:lemma} Negation laws on $\mathbb Z$ {topics}`Integer negation in Lean; laws`
:enumerated: false

For all $n : \mathbb N$ and $a, b : \mathbb Z$:

1. `negOfNat n = subNatNat zero n`;
2. $-(-a) = a$;
3. $-(a + b) = -a + -b$;
4. $-a \cdot b = -(a \cdot b) = a \cdot -b$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Lean proves parts 1 and 2 by cases, from the definitions of {term}`negation <Integer negation in Lean>` and {term}`negOfNat <Negation of a natural number in Lean>`. It derives parts 3 and 4 from [ℤ as a commutative ring](#type-theory-theorem-integer-commutative-ring). Rewriting uses the [equality laws](#type-theory-lemma-equality-laws).

*Part 1* (`Int.negOfNat_eq_subNatNat_zero`). For $n = \mathrm{zero}$, both sides are $0$, since $\mathrm{zero} - \mathrm{zero} \equiv \mathrm{zero}$. For $n = \mathrm{succ}\,k$, `negOfNat n ≡ negSucc k`, and `subNatNat zero (succ k)` is `negSucc k` because $\mathrm{succ}\,k - \mathrm{zero} \equiv \mathrm{succ}\,k$.

*Part 2* (`Int.neg_neg`). $-(-0) \equiv -0 \equiv 0$, $-(-\mathtt{ofNat}\,(\mathrm{succ}\,k)) = -\mathtt{negSucc}\,k \equiv \mathtt{ofNat}\,(\mathrm{succ}\,k)$, and $-(-\mathtt{negSucc}\,n) = -\mathtt{ofNat}\,(\mathrm{succ}\,n) = \mathtt{negOfNat}\,(\mathrm{succ}\,n) \equiv \mathtt{negSucc}\,n$.

Two consequences of the ring laws come first. *Cancellation* (`Int.add_left_cancel`): if $a + b = a + c$, then adding $-a$ on the left gives $(-a + a) + b = (-a + a) + c$, that is, $b = c$. *Uniqueness of negatives* (`Int.neg_eq_of_add_eq_zero`): if $a + b = 0$, then $-a = -a + (a + b) = (-a + a) + b = b$.

*Part 3* (`Int.neg_add`). By cancellation, it suffices that $(a + b) + -(a + b) = (a + b) + (-a + -b)$. The left side is $0$ by $-x + x = 0$ and commutativity. On the right, associativity and commutativity give $(a + -a) + (b + -b) = 0 + 0 = 0$.

*Part 4* (`Int.neg_mul_eq_neg_mul` and `Int.neg_mul_eq_mul_neg`). By uniqueness of negatives, $-(a \cdot b) = -a \cdot b$ follows from $a \cdot b + -a \cdot b = 0$. That holds because $a \cdot b + -a \cdot b = (a + -a) \cdot b = 0 \cdot b = 0$, by distributivity. In the same way, $-(a \cdot b) = a \cdot -b$ follows from $a \cdot b + a \cdot -b = a \cdot (b + -b) = a \cdot 0 = 0$.
:::
::::

(type-theory-lemma-integer-powers)=
::::{prf:lemma} Powers on $\mathbb Z$ {topics}`Integer power in Lean; laws`
:enumerated: false

For all $a : \mathbb Z$ and $n : \mathbb N$, $a^{\mathrm{zero}} = 1$ and $a^{\mathrm{succ}\,n} = a^n \cdot a$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By cases on $a$, using the definition of the {term}`power <Integer power in Lean>`, and rewriting with the [equality laws](#type-theory-lemma-equality-laws). For `ofNat m`: $\mathtt{ofNat}\,m^{\mathrm{zero}} = \mathtt{ofNat}\,(m^{\mathrm{zero}}) = \mathtt{ofNat}\,1 = 1$, and $\mathtt{ofNat}\,m^{\mathrm{succ}\,n} = \mathtt{ofNat}\,(m^n \cdot m) = \mathtt{ofNat}\,(m^n) \cdot \mathtt{ofNat}\,m$ by the definition of {term}`multiplication <Integer multiplication in Lean>`.

For `negSucc a'`, let $k := \mathtt{natAbs}\,(\mathtt{negSucc}\,a') = \mathrm{succ}\,a'$. Since $\mathrm{zero} \% 2 = \mathrm{zero}$, [evaluating if-then-else](#type-theory-lemma-if-then-else) gives $\mathtt{negSucc}\,a'^{\,\mathrm{zero}} = \mathtt{ofNat}\,(k^{\mathrm{zero}}) = 1$. For $\mathrm{succ}\,n$ there are two cases, by [parity of successors](#type-theory-lemma-parity-of-successors) applied to $n$:

- If $n \% 2 = \mathrm{zero}$, then $\mathrm{succ}\,n \% 2 \ne \mathrm{zero}$, so $\mathtt{negSucc}\,a'^{\,\mathrm{succ}\,n} = -\mathtt{ofNat}\,(k^n \cdot k) = \mathtt{negOfNat}\,(k^n \cdot \mathrm{succ}\,a')$. On the other side, $\mathtt{negSucc}\,a'^{\,n} \cdot \mathtt{negSucc}\,a' = \mathtt{ofNat}\,(k^n) \cdot \mathtt{negSucc}\,a'$, which is the same by the definition of multiplication.
- If $n \% 2 \ne \mathrm{zero}$, then $\mathrm{succ}\,n \% 2 = \mathrm{zero}$, so $\mathtt{negSucc}\,a'^{\,\mathrm{succ}\,n} = \mathtt{ofNat}\,(k^n \cdot k)$. On the other side, $(-\mathtt{ofNat}\,(k^n)) \cdot \mathtt{negSucc}\,a' = -(\mathtt{ofNat}\,(k^n) \cdot \mathtt{negSucc}\,a') = -(-\mathtt{ofNat}\,(k^n \cdot k)) = \mathtt{ofNat}\,(k^n \cdot k)$, by the [negation laws](#type-theory-lemma-integer-negation-laws).

The same computations, read with the commutativity and associativity of [ℤ as a commutative ring](#type-theory-theorem-integer-commutative-ring) and of [arithmetic on ℕ](#type-theory-theorem-natural-number-arithmetic), give each equation in the order stated.
:::
::::

(type-theory-theorem-integer-order)=
::::{prf:theorem} Order on $\mathbb Z$ {topics}`Integer; order in Lean`
:enumerated: false

For all $a, b, c : \mathbb Z$: $\le$ is reflexive, transitive, antisymmetric and total, $a < b \leftrightarrow a \le b \land \lnot(b \le a)$, $a \le b$ implies $c + a \le c + b$, $0 \le 1$, $0 \ne 1$, and $0 < a$ and $0 < b$ imply $0 < a \cdot b$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By the recursor of {term}`nonnegativity <Integer nonnegativity in Lean>`, `NonNeg x` holds exactly when $x = \mathtt{ofNat}\,n$ for some $n$ (`Int.nonneg_def`). So $a \le b$ means $b - a = \mathtt{ofNat}\,n$ for some $n$ ({term}`order <Integer order in Lean>`). Lean works with the equivalent form $a + \mathtt{ofNat}\,n = b$: from $a + \mathtt{ofNat}\,n = b$ we get $b - a = \mathtt{ofNat}\,n$ (`Int.le.intro`), and from $b - a = \mathtt{ofNat}\,n$ we get $a + \mathtt{ofNat}\,n = a + (b - a) = b$ (`Int.le.dest`). Algebra on integers uses [ℤ as a commutative ring](#type-theory-theorem-integer-commutative-ring) and the [negation laws](#type-theory-lemma-integer-negation-laws). In particular, it uses cancellation: $c + x = c + y$ implies $x = y$, by adding $-c$ on the left. Algebra on natural numbers is [arithmetic on ℕ](#type-theory-theorem-natural-number-arithmetic), and rewriting uses the [equality laws](#type-theory-lemma-equality-laws). Note that $\mathtt{ofNat}\,(m + n) = \mathtt{ofNat}\,m + \mathtt{ofNat}\,n$ by the definition of {term}`addition <Integer addition in Lean>`.

*Reflexive* (`Int.le_refl`): $a + \mathtt{ofNat}\,\mathrm{zero} = a$. *Transitive* (`Int.le_trans`): if $a + \mathtt{ofNat}\,n = b$ and $b + \mathtt{ofNat}\,m = c$, then $a + \mathtt{ofNat}\,(n + m) = (a + \mathtt{ofNat}\,n) + \mathtt{ofNat}\,m = c$. *Antisymmetric* (`Int.le_antisymm`): if $a + \mathtt{ofNat}\,n = b$ and $b + \mathtt{ofNat}\,m = a$, then $a + \mathtt{ofNat}\,(n + m) = a = a + \mathtt{ofNat}\,\mathrm{zero}$. So $\mathtt{ofNat}\,(n + m) = \mathtt{ofNat}\,\mathrm{zero}$ by cancellation, $n + m = \mathrm{zero}$ because [the constructors of ℤ are injective](#type-theory-lemma-integer-constructors-injective), and $n = \mathrm{zero}$ by arithmetic on ℕ. Then $b = a + 0 = a$. *Total* (`Int.le_total`): by cases, `NonNeg x` or `NonNeg (−x)` holds for every $x$, because $x$ is `ofNat n` or `negSucc n`, and $-\mathtt{negSucc}\,n = \mathtt{ofNat}\,(\mathrm{succ}\,n)$ (`Int.nonneg_or_nonneg_neg`). For $x := b - a$, the first gives $a \le b$. The second gives $b \le a$, since $-(b - a) = -b + -(-a) = a - b$ by the negation laws and commutativity.

*The strict order.* Lean proves $a < b \leftrightarrow a \le b \land \lnot(b \le a)$ (`Int.lt_iff_le_and_not_ge`) from $a < b \leftrightarrow a \le b \land a \ne b$ (`Int.lt_iff_le_and_ne`). Given $a \le b$, the conditions $a \ne b$ and $\lnot(b \le a)$ are equivalent: if $b \le a$, then $a = b$ by antisymmetry, and if $a = b$, then $b \le a$ by reflexivity.

For `Int.lt_iff_le_and_ne`: $a < b$ is $a + 1 \le b$ ({term}`strict order <Integer strict order in Lean>`), that is, $(a + 1) + \mathtt{ofNat}\,n = b$ for some $n$. By commutativity and associativity, and $\mathtt{ofNat}\,1 + \mathtt{ofNat}\,n = \mathtt{ofNat}\,(\mathrm{succ}\,n)$, this is $a + \mathtt{ofNat}\,(\mathrm{succ}\,n) = b$ (`Int.lt.dest`, and `Int.lt.intro` for the converse).

- If $a + \mathtt{ofNat}\,(\mathrm{succ}\,n) = b$, then $a \le b$. If moreover $a = b$, then $a + \mathtt{ofNat}\,(\mathrm{succ}\,n) = a + \mathtt{ofNat}\,\mathrm{zero}$, so $\mathrm{succ}\,n = \mathrm{zero}$ by cancellation and because the constructors of ℤ are injective, which is impossible because [succ is injective](#type-theory-lemma-successor-injective) (`Int.lt_irrefl`). So $a \ne b$.
- Conversely, let $a + \mathtt{ofNat}\,n = b$ and $a \ne b$. Then $n \ne \mathrm{zero}$, since $a + \mathtt{ofNat}\,\mathrm{zero} = a$. So $n = \mathrm{succ}\,j$ for some $j$, and $a < b$.

*The rest.* `Int.add_le_add_left`: if $a + \mathtt{ofNat}\,n = b$, then $(c + a) + \mathtt{ofNat}\,n = c + b$ by associativity, so $c + a \le c + b$. `Int.zero_lt_one`: $1 - (0 + 1)$ computes to `ofNat zero`, which is nonnegative by `NonNeg.mk`, so $0 < 1$, and $0 \le 1$ follows by the strict order. `Int.zero_ne_one`: if $0 = 1$, then `ofNat zero = ofNat (succ zero)`, so $\mathrm{zero} = \mathrm{succ}\,\mathrm{zero}$ because the constructors of ℤ are injective, which is impossible because succ is injective.

`Int.mul_pos`: $0 < a$ gives $(0 + 1) + \mathtt{ofNat}\,m = a$, so $a = \mathtt{ofNat}\,(\mathrm{succ}\,m)$ (`Int.eq_succ_of_zero_lt`). In the same way, $b = \mathtt{ofNat}\,(\mathrm{succ}\,n)$. Then $a \cdot b = \mathtt{ofNat}\,(\mathrm{succ}\,m \cdot \mathrm{succ}\,n)$, and $\mathrm{succ}\,m \cdot \mathrm{succ}\,n \equiv \mathrm{succ}\,(\mathrm{succ}\,m \cdot n + m)$. Finally, $0 < \mathtt{ofNat}\,(\mathrm{succ}\,j)$ for every $j$ (`Int.ofNat_succ_pos`), since $(0 + 1) + \mathtt{ofNat}\,j = \mathtt{ofNat}\,(\mathrm{succ}\,j)$.
:::
::::

(type-theory-lemma-integer-division-and-absolute-value)=
::::{prf:lemma} Division and natAbs on $\mathbb Z$ {topics}`Integer absolute value in Lean; laws, Integer divisibility in Lean; laws`
:enumerated: false

For all $a, b : \mathbb Z$ and $n : \mathbb N$:

1. if $b \mid a$, then $(a / b) \cdot b = a$;
2. $\mathtt{ofNat}\,n \mid a$ if and only if $n \mid \mathtt{natAbs}\,a$;
3. $\mathtt{natAbs}\,(a \cdot b) = \mathtt{natAbs}\,a \cdot \mathtt{natAbs}\,b$ and $\mathtt{natAbs}\,(-a) = \mathtt{natAbs}\,a$;
4. if $\mathtt{ofNat}\,n \mid a$, then $\mathtt{natAbs}\,(a / \mathtt{ofNat}\,n) = \mathtt{natAbs}\,a / n$;
5. if $\mathtt{natAbs}\,a = \mathrm{zero}$, then $a = 0$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Algebra on natural numbers is [arithmetic on ℕ](#type-theory-theorem-natural-number-arithmetic), and rewriting uses the [equality laws](#type-theory-lemma-equality-laws).

*Part 3* (`Int.natAbs_mul`, `Int.natAbs_neg`), by cases on $a$ and $b$, using the definitions of {term}`natAbs <Integer absolute value in Lean>`, {term}`multiplication <Integer multiplication in Lean>` and {term}`negation <Integer negation in Lean>`, and $\mathtt{natAbs}\,(\mathtt{negOfNat}\,k) = k$ (`Int.natAbs_negOfNat`, by cases on $k$). For example, $\mathtt{natAbs}\,(\mathtt{ofNat}\,m \cdot \mathtt{negSucc}\,n) = \mathtt{natAbs}\,(\mathtt{negOfNat}\,(m \cdot \mathrm{succ}\,n)) = m \cdot \mathrm{succ}\,n$, and $\mathtt{natAbs}\,(-\mathtt{negSucc}\,n) = \mathtt{natAbs}\,(\mathtt{ofNat}\,(\mathrm{succ}\,n)) = \mathrm{succ}\,n$.

*Part 5* (`Int.natAbs_eq_zero`). If $a = \mathtt{ofNat}\,m$, then $m = \mathrm{zero}$ and $a = 0$. If $a = \mathtt{negSucc}\,m$, then $\mathrm{succ}\,m = \mathrm{zero}$, which is impossible because [succ is injective](#type-theory-lemma-successor-injective).

*Part 1* (`Int.ediv_mul_cancel`). Lean goes through the remainder `a % b`. First, $b \mid a$ gives $a \% b = 0$ (`Int.emod_eq_zero_of_dvd`). Then $(a / b) \cdot b = a$ follows from $a \% b + b \cdot (a / b) = a$ (`Int.ediv_mul_cancel_of_emod_eq_zero`). Both steps rest on `Int.mul_ediv_cancel_left`: $(b \cdot c) / b = c$ for $b \ne 0$. Lean obtains it as the case $x = 0$ of `Int.add_mul_ediv_right`, $(x + c \cdot b) / b = x / b + c$ for $b \ne 0$. We use $(b \cdot c) / b = c$ directly: if $a = b \cdot c$ and $b \ne 0$, then $(a / b) \cdot b = c \cdot b = a$. If $b = 0$, then $a = 0 \cdot c = 0$ and $a / 0 = 0$, so both sides are $0$.

To prove $(b \cdot c) / b = c$, `Int.add_mul_ediv_right` first makes $b$ positive with `Int.ediv_neg`, $x / (-b) = -(x / b)$. That identity holds by cases on $x$ and $b$: in each case both sides compute, by the definitions of {term}`division <Integer division in Lean>` and negation, to the same integer, using $-(-y) = y$ from the [negation laws](#type-theory-lemma-integer-negation-laws) and $m / \mathrm{zero} = \mathrm{zero}$ ({term}`natural number division <Natural number division in Lean>`).

- *A division fact.* For $n = \mathrm{succ}\,k$ and every $i$, $(n \cdot i + k)/n = i$, by induction on $i$ with `Nat.rec`. For $i = \mathrm{zero}$, $n \cdot \mathrm{zero} + k = k < n$, so $k / n = \mathrm{zero}$ by [Nat.div_eq_ite](#type-theory-lemma-remainder-and-division-unfolded). For $\mathrm{succ}\,i$, $n \cdot \mathrm{succ}\,i + k = (n \cdot i + k) + n$. That is at least $n$, since $n \le j + n$ for every $j$, by induction on $j$ with `Nat.le.step`. So Nat.div_eq_ite gives $\mathrm{succ}\,(((n \cdot i + k) + n - n)/n) = \mathrm{succ}\,((n \cdot i + k)/n) = \mathrm{succ}\,i$.
- $b = \mathtt{ofNat}\,n$ with $n = \mathrm{succ}\,k$, and $c = \mathtt{ofNat}\,j$: $b \cdot c = \mathtt{ofNat}\,(n \cdot j)$, and $(b \cdot c) / b = \mathtt{ofNat}\,((n \cdot j)/n) = \mathtt{ofNat}\,j$ by part 4 of [division with remainder](#type-theory-lemma-division-with-remainder).
- $b = \mathtt{ofNat}\,n$ with $n = \mathrm{succ}\,k$, and $c = \mathtt{negSucc}\,j$: $b \cdot c = \mathtt{negOfNat}\,(n \cdot \mathrm{succ}\,j) = \mathtt{negSucc}\,(n \cdot j + k)$, since $n \cdot \mathrm{succ}\,j = n \cdot j + n = \mathrm{succ}\,(n \cdot j + k)$. So $(b \cdot c) / b = \mathtt{negSucc}\,((n \cdot j + k)/n) = \mathtt{negSucc}\,j$ by the division fact.
- $b = \mathtt{negSucc}\,k$: then $-b = \mathtt{ofNat}\,(\mathrm{succ}\,k)$ is positive, and $b \cdot c = (-b) \cdot (-c)$ by the negation laws. The two cases above give $(b \cdot c) / (-b) = -c$. So, by `Int.ediv_neg` and $-(-b) = b$, $(b \cdot c) / b = -((b \cdot c) / (-b)) = -(-c) = c$.

*Part 2* (`Int.ofNat_dvd_left`). Lean specializes `Int.natAbs_dvd_natAbs`, $\mathtt{natAbs}\,x \mid \mathtt{natAbs}\,y \leftrightarrow x \mid y$, to $x = \mathtt{ofNat}\,n$, whose natAbs is $n$. If $y = x \cdot c$, then $\mathtt{natAbs}\,y = \mathtt{natAbs}\,x \cdot \mathtt{natAbs}\,c$ by part 3. Conversely, let $\mathtt{natAbs}\,y = \mathtt{natAbs}\,x \cdot k$, which is $\mathtt{natAbs}\,(x \cdot \mathtt{ofNat}\,k)$ by part 3. Every integer $z$ is $\mathtt{ofNat}\,(\mathtt{natAbs}\,z)$ or $-\mathtt{ofNat}\,(\mathtt{natAbs}\,z)$, by cases on $z$ (`Int.natAbs_eq`). So two integers with the same natAbs are equal or negatives of each other, using $-(-z) = z$ (`Int.natAbs_eq_natAbs_iff`). Hence $y = x \cdot \mathtt{ofNat}\,k$, or $y = -(x \cdot \mathtt{ofNat}\,k) = x \cdot -\mathtt{ofNat}\,k$ by the negation laws. In both cases $x \mid y$.

*Part 4* (`Int.natAbs_ediv_of_dvd`, which Lean states for every divisor $b$). Lean derives it from the general formula `Int.natAbs_ediv`: $\mathtt{natAbs}\,(a / b) = \mathtt{natAbs}\,a / \mathtt{natAbs}\,b + {}$(`if 0 ≤ a ∨ b = 0 ∨ b ∣ a then 0 else 1`). When $b \mid a$, the correction term is $0$. Proving the general formula takes a longer case analysis, which we skip, because in the divisible case the equation already follows from parts 1 and 3. If $n = \mathrm{zero}$, then $a = 0$ (using [ℤ as a commutative ring](#type-theory-theorem-integer-commutative-ring)), and both sides are zero. Otherwise part 1 gives $(a / \mathtt{ofNat}\,n) \cdot \mathtt{ofNat}\,n = a$. Part 3 then gives $\mathtt{natAbs}\,(a / \mathtt{ofNat}\,n) \cdot n = \mathtt{natAbs}\,a$, and part 4 of division with remainder gives $\mathtt{natAbs}\,a / n = \mathtt{natAbs}\,(a / \mathtt{ofNat}\,n)$.
:::
::::

(type-theory-lemma-powers-and-coprimality)=
::::{prf:lemma} Powers and coprimality {topics}`Coprime in Lean; and powers`
:enumerated: false

For all $a : \mathbb Z$ and $d, m, n : \mathbb N$: $\mathtt{natAbs}\,(a^n) = (\mathtt{natAbs}\,a)^n$; if $d \ne \mathrm{zero}$, then $d^n \ne \mathrm{zero}$; and if $m$ and $d$ are {term}`coprime <Coprime in Lean>`, then so are $m^n$ and $d^n$.

:::{prf:proof}
:enumerated: false
:class: dropdown

All three are by [induction](#type-theory-theorem-induction) on $n$, rewriting with the [equality laws](#type-theory-lemma-equality-laws).

For the first, $a^{\mathrm{zero}} = 1$ by [powers on ℤ](#type-theory-lemma-integer-powers), and $\mathtt{natAbs}\,1 = 1 = (\mathtt{natAbs}\,a)^{\mathrm{zero}}$. For the step, $a^{\mathrm{succ}\,n} = a^n \cdot a$, so $\mathtt{natAbs}\,(a^{\mathrm{succ}\,n}) = \mathtt{natAbs}\,(a^n) \cdot \mathtt{natAbs}\,a$ by [division and natAbs on ℤ](#type-theory-lemma-integer-division-and-absolute-value), which is $(\mathtt{natAbs}\,a)^n \cdot \mathtt{natAbs}\,a \equiv (\mathtt{natAbs}\,a)^{\mathrm{succ}\,n}$.

For the second, $d^{\mathrm{zero}} \equiv 1 \ne \mathrm{zero}$ because [succ is injective](#type-theory-lemma-successor-injective). For the step, a product $x \cdot y$ with $y = \mathrm{succ}\,y'$ is $x \cdot y' + x$, which is zero only if $x$ is zero ([arithmetic on ℕ](#type-theory-theorem-natural-number-arithmetic)). So if $d^n \ne \mathrm{zero}$ and $d = \mathrm{succ}\,d'$, then $d^{\mathrm{succ}\,n} = d^n \cdot d \ne \mathrm{zero}$.

For the third, first $m$ and $d^n$ are coprime, by induction on $n$: $\gcd\,m\,1 = 1$ by the [GCD laws](#type-theory-lemma-greatest-common-divisor-laws), and if $m$ is coprime to $d^n$ and to $d$, it is coprime to $d^n \cdot d$ by [coprimality](#type-theory-lemma-coprimality). Since $\gcd$ is symmetric (the GCD laws), $d^n$ and $m$ are coprime, and the same induction with $d^n$ in place of $m$ shows that $d^n$ and $m^n$ are coprime. By symmetry again, $m^n$ and $d^n$ are coprime.
:::
::::

The floor function on $\mathbb Q$, below, divides a numerator by a denominator, so it needs to know how far the {term}`integer division <Integer division in Lean>` lands below the quotient. Lean's core library proves that through the {term}`integer remainder <Integer remainder in Lean>`.

(type-theory-lemma-integer-division-bounds)=
::::{prf:lemma} Int.emod_def, Int.emod_nonneg, Int.emod_lt_of_pos, Int.ediv_mul_le, Int.ediv_le_iff_le_mul {topics}`Division with remainder; of integers`
:enumerated: false

For all $a, b, k, x, y : \mathbb Z$:

1. $a \% b = a - b \cdot (a / b)$;
2. if $b \ne 0$, then $0 \le a \% b$, and if $0 < b$, then $a \% b < b$;
3. if $b \ne 0$, then $(a / b) \cdot b \le a$;
4. if $0 < k$, then $x / k \le y$ if and only if $x < y \cdot k + k$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Algebra on integers uses [ℤ as a commutative ring](#type-theory-theorem-integer-commutative-ring), algebra on natural numbers uses [arithmetic on ℕ](#type-theory-theorem-natural-number-arithmetic), rewriting uses the [equality laws](#type-theory-lemma-equality-laws), and order facts on integers come from the [order on ℤ](#type-theory-theorem-integer-order).

Throughout, $n := \mathtt{natAbs}\,b$ ({term}`integer absolute value <Integer absolute value in Lean>`), and for $a = \mathtt{ofNat}\,m$ or $a = \mathtt{negSucc}\,m$, $r := m \% n$ and $q := m / n$, so that $r + n \cdot q = m$ by [division with remainder](#type-theory-lemma-division-with-remainder). We also use $\mathtt{subNatNat}\,n\,x = \mathtt{ofNat}\,n - \mathtt{ofNat}\,x$ (`Int.subNatNat_eq_coe`). That holds because $\mathtt{ofNat}\,n - \mathtt{ofNat}\,x = \mathtt{ofNat}\,n + \mathtt{negOfNat}\,x = \mathtt{ofNat}\,n + \mathtt{subNatNat}\,\mathrm{zero}\,x$ by the [negation laws](#type-theory-lemma-integer-negation-laws), and this is $\mathtt{subNatNat}\,(n + \mathrm{zero})\,x$ by part 2 of the [subNatNat laws](#type-theory-lemma-integer-difference-of-naturals).

*Part 1* (`Int.emod_def`). Lean first proves $a \% b + b \cdot (a / b) = a$ (`Int.emod_add_mul_ediv`), by cases on $a$ and $b$, from the definitions of the {term}`integer remainder <Integer remainder in Lean>` and the {term}`integer division <Integer division in Lean>`.

- $a = \mathtt{ofNat}\,m$, $b = \mathtt{ofNat}\,n$: the sum is $\mathtt{ofNat}\,(r + n \cdot q) = \mathtt{ofNat}\,m$.
- $a = \mathtt{ofNat}\,m$, $b = \mathtt{negSucc}\,k$, so $n = \mathrm{succ}\,k$: here $b = -\mathtt{ofNat}\,n$ and $a / b = -\mathtt{ofNat}\,q$. Then $b \cdot (a / b) = \mathtt{ofNat}\,n \cdot \mathtt{ofNat}\,q$ by the negation laws ($(-x) \cdot (-y) = x \cdot y$, `Int.neg_mul_neg`), so the sum is again $\mathtt{ofNat}\,(r + n \cdot q) = \mathtt{ofNat}\,m$.
- $a = \mathtt{negSucc}\,m$, $b = 0$: then $m \% \mathrm{zero} = m$, by division with remainder, since $\mathrm{zero} \cdot (m / \mathrm{zero}) = \mathrm{zero}$. So $a \% 0 = \mathtt{subNatNat}\,\mathrm{zero}\,(\mathrm{succ}\,m) = \mathtt{negSucc}\,m$ (`Int.emod_zero`), and $0 \cdot (a / 0) = 0$.
- $a = \mathtt{negSucc}\,m$, $b \ne 0$ (Lean's auxiliary `emod_add_mul_ediv.aux`, for both signs of $b$): the remainder is $\mathtt{subNatNat}\,n\,(\mathrm{succ}\,r) = \mathtt{ofNat}\,n - \mathtt{ofNat}\,(r + 1)$. For $b = \mathtt{ofNat}\,n$, $a / b = \mathtt{negSucc}\,q$, so $b \cdot (a / b) = \mathtt{negOfNat}\,(n \cdot \mathrm{succ}\,q)$. For $b = \mathtt{negSucc}\,k$, $a / b = \mathtt{ofNat}\,(\mathrm{succ}\,q)$, so $b \cdot (a / b) = \mathtt{negOfNat}\,(\mathrm{succ}\,k \cdot \mathrm{succ}\,q)$, and $\mathrm{succ}\,k = n$. Either way, $b \cdot (a / b) = -\mathtt{ofNat}\,(n \cdot q + n)$. The sum is then $\mathtt{ofNat}\,n - \mathtt{ofNat}\,(r + 1) - \mathtt{ofNat}\,(n \cdot q + n) = -(\mathtt{ofNat}\,(r + n \cdot q) + 1)$ by the ring laws and the negation laws. That is $-\mathtt{ofNat}\,(\mathrm{succ}\,m) = \mathtt{negSucc}\,m$.

Then `Int.emod_def` follows by subtracting $b \cdot (a / b)$ from both sides.

*Part 2* (`Int.emod_nonneg`, `Int.emod_lt_of_pos`). If $b \ne 0$, then $n \ne \mathrm{zero}$ by part 5 of [division and natAbs on ℤ](#type-theory-lemma-integer-division-and-absolute-value), so $r < n$ by division with remainder (`Nat.mod_lt`). By the [order on ℕ](#type-theory-theorem-natural-number-order), $n = \mathrm{succ}\,r + j$ for some $j$. Then $\mathtt{ofNat}\,(\mathrm{succ}\,r) + \mathtt{ofNat}\,j = \mathtt{ofNat}\,n$, so $\mathtt{ofNat}\,r < \mathtt{ofNat}\,n$ and $\mathtt{ofNat}\,(\mathrm{succ}\,r) \le \mathtt{ofNat}\,n$ (`Int.ofNat_lt`, `Int.ofNat_le`), as in the proof of the order on ℤ.

- $a = \mathtt{ofNat}\,m$: the remainder $\mathtt{ofNat}\,r$ is nonnegative by `NonNeg.mk` (`Int.natCast_nonneg`). If $0 < b$, then $(0 + 1) + \mathtt{ofNat}\,i = b$ for some $i$, so $b = \mathtt{ofNat}\,n$, and $\mathtt{ofNat}\,r < b$.
- $a = \mathtt{negSucc}\,m$: the remainder is $\mathtt{ofNat}\,n - \mathtt{ofNat}\,(\mathrm{succ}\,r)$. It is nonnegative because $\mathtt{ofNat}\,(\mathrm{succ}\,r) \le \mathtt{ofNat}\,n$ (`Int.sub_nonneg_of_le`): by the definition of the {term}`integer order <Integer order in Lean>`, both say `NonNeg (ofNat n − ofNat (succ r))`, since $x - 0 = x$. It is below $\mathtt{ofNat}\,n$ because $x - \mathtt{ofNat}\,(\mathrm{succ}\,r) < x$ for every $x$ (`Int.sub_lt_self`). Indeed, $(x - \mathtt{ofNat}\,(\mathrm{succ}\,r) + 1) + \mathtt{ofNat}\,r = x$ by the ring laws, since $1 + \mathtt{ofNat}\,r = \mathtt{ofNat}\,(\mathrm{succ}\,r)$. When $0 < b$, $b = \mathtt{ofNat}\,n$ as in the first case.

*Part 3* (`Int.ediv_mul_le`). $a - (a / b) \cdot b = a \% b$ by part 1 and commutativity, and $0 \le a \% b$ by part 2. By the definition of the {term}`integer order <Integer order in Lean>`, $0 \le a - (a / b) \cdot b$ says $(a / b) \cdot b \le a$ (`Int.le_of_sub_nonneg`).

*Part 4* (`Int.ediv_le_iff_le_mul`). Lean rewrites $x / k \le y$ as $x / k < y + 1$ (`Int.le_iff_lt_add_one`). Both say `NonNeg (y − x / k)`, up to $(y + 1) - (x / k + 1) = y - x / k$. It then applies `Int.ediv_lt_iff_lt_mul`: $x / k < c$ if and only if $x < c \cdot k$, for $0 < k$. With $c := y + 1$, distributivity gives $(y + 1) \cdot k = y \cdot k + k$. For `Int.ediv_lt_iff_lt_mul` we use that multiplying by $k$ keeps $\le$: if $u \le v$, then $u \cdot k \le v \cdot k$ (`Int.mul_le_mul_of_nonneg_right`). That holds because $v \cdot k - u \cdot k = (v - u) \cdot k$ is a product of two integers of the form `ofNat`, so it has that form too, by the definition of {term}`multiplication <Integer multiplication in Lean>`. A strict inequality and the reverse $\le$ cannot both hold, by the strict-order part of the order on ℤ.

- If $x < c \cdot k$, then $x / k < c$ (`Int.ediv_lt_of_lt_mul`). Otherwise $c \le x / k$ by totality, and then $c \cdot k \le (x / k) \cdot k \le x$ by part 3 (`Int.mul_le_of_le_ediv`), which contradicts $x < c \cdot k$.
- If $x / k < c$, then $x < c \cdot k$ (`Int.lt_mul_of_ediv_lt`). Otherwise $c \cdot k \le x$. By parts 1 and 2, $x = k \cdot (x / k) + x \% k < k \cdot (x / k) + k = (x / k + 1) \cdot k$ (`Int.lt_ediv_add_one_mul_self`), so $c \cdot k < (x / k + 1) \cdot k$. Hence $c < x / k + 1$, because $x / k + 1 \le c$ would give $(x / k + 1) \cdot k \le c \cdot k$. That is, $c \le x / k$, which contradicts $x / k < c$ (`Int.le_ediv_of_mul_le`).
:::
::::

(type-theory-lemma-integer-to-natural-number)=
::::{prf:lemma} Int.toNat_le
:enumerated: false

For every integer $a$ and every $n : \mathbb N$, $\mathtt{toNat}\,a \le n$ if and only if $a \le \mathtt{ofNat}\,n$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Lean proves this with the `omega` tactic, a decision procedure for linear arithmetic over ℤ and ℕ. `omega` rewrites `toNat a` as the maximum of $a$ and $0$ (`Int.toNat_eq_max`), splits on which of the two is larger, and checks each case. The same split, done by hand, is a split by cases on the form of $a$. It uses the definitions of {term}`toNat <Integer to natural number in Lean>`, the {term}`integer order <Integer order in Lean>`, {term}`integer subtraction <Integer subtraction in Lean>` and the {term}`integer difference of naturals <Integer difference of naturals in Lean>`, and the [equality laws](#type-theory-lemma-equality-laws) for rewriting.

If $a = \mathtt{negSucc}\,m$, then $\mathtt{toNat}\,a = \mathrm{zero} \le n$ by the [order on ℕ](#type-theory-theorem-natural-number-order), and $a \le \mathtt{ofNat}\,n$ because $\mathtt{ofNat}\,n - \mathtt{negSucc}\,m = \mathtt{ofNat}\,(n + \mathrm{succ}\,m)$ is nonnegative by `NonNeg.mk`. So both sides hold.

If $a = \mathtt{ofNat}\,m$, then $\mathtt{toNat}\,a = m$, and $\mathtt{ofNat}\,n - \mathtt{ofNat}\,m = \mathtt{subNatNat}\,n\,m$. If $m \le n$, then $m - n = \mathrm{zero}$ (order on ℕ), so $\mathtt{subNatNat}\,n\,m = \mathtt{ofNat}\,(n - m)$, which is nonnegative, and both sides hold. Otherwise $n < m$ by totality, so $m - n = \mathrm{succ}\,k$ for some $k$ (it is not zero, since $m = n + (m - n)$ by the order on ℕ), and $\mathtt{subNatNat}\,n\,m = \mathtt{negSucc}\,k$, which is [not nonnegative](#type-theory-lemma-negative-integers-not-nonnegative). So both sides fail.
:::
::::
