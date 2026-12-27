---
title: "Cauchy sequences (Mathlib)"
subtitle: Cauchy sequences of rationals, their arithmetic and order, and the Cauchy completion
label: page-type-theory-cauchy-sequences
# subject: Type theory
description: "Mathlib's Cauchy sequences of rational numbers: their pointwise arithmetic, the sequences that tend to zero, the order, joins and meets, and inverses, and the quotient by sequences whose difference tends to zero, the Cauchy completion, which is a field."
---

A real number will be a Cauchy sequence of rationals, up to sequences whose difference tends to zero. This page builds the sequences, their arithmetic, their order and their inverses, and then the quotient, which Mathlib calls the Cauchy completion. We write $|x|$ for $\mathrm{abs}\,x$ on $\mathbb Q$.

Mathlib proves the facts of this page for sequences with values in a ring with an absolute value, which itself takes values in a field with a linear order that is a strict ordered ring. We state them for $\mathbb Q$ and $\mathrm{abs}$. Mathlib's proofs use generic lemmas about such fields, such as `half_pos` ($0 < \varepsilon \to 0 < \varepsilon/2$), `add_halves` ($\varepsilon/2 + \varepsilon/2 = \varepsilon$) and `add_lt_add` ($a < b \to c < d \to a + c < b + d$). At $\mathbb Q$ these follow from the laws of its instances, so each proof cites the theorems that prove those laws. It cites the [lemmas on absolute values](#type-theory-lemma-absolute-value-laws) and [abs_isAbsoluteValue](#type-theory-theorem-lattice-absolute-value-is-absolute-value) for $|\cdot|$. Indices are combined with [exists_forall_ge_and](#type-theory-lemma-eventually-both).

(type-theory-def-cauchy-sequence)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy sequence in lean
```

Mathlib defines `IsCauSeq abv f` for every function `abv : β → α` where $\alpha$ is a field with a linear order that is a strict ordered ring. [ℚ is a strict ordered ring](#type-theory-theorem-rational-strict-ordered-ring) is what lets us use it with $\alpha = \beta = \mathbb Q$ and `abv = abs`.
:::
::::

(type-theory-def-cauchy-sequence-type)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy sequence type in lean
```

We write $f\,n$ for the value at $n$ of the underlying function of an element $f$.
:::
::::

The next lemma is the arithmetic of approximation: if $a_1$ and $a_2$ are close to $b_1$ and $b_2$, then their sum, product and inverses are close too.

(type-theory-lemma-rational-continuity)=
::::{prf:lemma} rat_add_continuous_lemma, rat_mul_continuous_lemma, rat_inv_continuous_lemma
:enumerated: false

Let $\varepsilon > 0$ in $\mathbb Q$.

1. There is $\delta > 0$ such that $|a_1 - b_1| < \delta$ and $|a_2 - b_2| < \delta$ imply $|a_1 + a_2 - (b_1 + b_2)| < \varepsilon$.
2. For all $K_1, K_2$, there is $\delta > 0$ such that $|a_1| < K_1$, $|b_2| < K_2$, $|a_1 - b_1| < \delta$ and $|a_2 - b_2| < \delta$ imply $|a_1 \cdot a_2 - b_1 \cdot b_2| < \varepsilon$.
3. For $K > 0$, there is $\delta > 0$ such that $K \le |a|$, $K \le |b|$ and $|a - b| < \delta$ imply $|a^{-1} - b^{-1}| < \varepsilon$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Algebra is [ℚ is a commutative ring](#type-theory-theorem-rational-commutative-ring) and [ℚ is a field](#type-theory-theorem-rational-field), and inequalities are the [order on ℚ](#type-theory-theorem-rational-order) and [ℚ is a strict ordered ring](#type-theory-theorem-rational-strict-ordered-ring). The triangle inequality and $|x \cdot y| = |x| \cdot |y|$ are [abs_isAbsoluteValue](#type-theory-theorem-lattice-absolute-value-is-absolute-value).

*Part 1.* Let $\delta := \varepsilon/2$, which is positive (`half_pos`). Since $a_1 + a_2 - (b_1 + b_2) = (a_1 - b_1) + (a_2 - b_2)$ (`add_sub_add_comm`), the triangle inequality gives $|a_1 + a_2 - (b_1 + b_2)| \le |a_1 - b_1| + |a_2 - b_2| < \varepsilon/2 + \varepsilon/2 = \varepsilon$.

*Part 2.* Let $M := \max 1\,(\max K_1\,K_2)$, which is positive since $0 < 1 \le M$, and $\delta := (\varepsilon/2)/M$. By [le_max_left and le_max_right](#type-theory-lemma-max-min), $K_1 \le M$ and $K_2 \le M$, so $|a_1| < M$ and $|b_2| < M$. Since $a_1 a_2 - b_1 b_2 = (a_1 - b_1) b_2 + a_1 (a_2 - b_2)$, the triangle inequality and multiplicativity give
$$|a_1 a_2 - b_1 b_2| \le |a_1 - b_1| \cdot |b_2| + |a_1| \cdot |a_2 - b_2| \le \delta M + M \delta,$$
and the second inequality is strict, since $|a_1| < M$ and $0 < \delta$. Then $\delta M = \varepsilon/2$ (`div_mul_cancel₀`), and the sum is $\varepsilon$.

*Part 3.* Let $\delta := K \cdot \varepsilon \cdot K$, which is positive. Since $0 < K \le |a|$, $a \ne 0$ by [abv_pos](#type-theory-lemma-absolute-value-laws), and in the same way $b \ne 0$. Then $a^{-1} - b^{-1} = a^{-1} \cdot (b - a) \cdot b^{-1}$ (`inv_sub_inv'`), so by multiplicativity, `abv_inv` and `abv_sub` (the lemmas on absolute values), $|a^{-1} - b^{-1}| = |a|^{-1} \cdot |a - b| \cdot |b|^{-1}$. This is at most $K^{-1} \cdot |a - b| \cdot K^{-1}$, since $K \le |a|$ and $K \le |b|$, and so below $K^{-1} \cdot K \varepsilon K \cdot K^{-1} = \varepsilon$.
:::
::::

(type-theory-lemma-cauchy-sequences-closed)=
::::{prf:lemma} IsCauSeq.cauchy₂, cauchy₃, bounded, bounded', const, add, mul, neg {topics}`Cauchy sequence; laws in Lean`
:enumerated: false

For all {term}`Cauchy sequences <Cauchy sequence in Lean>` $f, g : \mathbb N \to \mathbb Q$ and all $x : \mathbb Q$:

1. for every $\varepsilon > 0$ there is $i$ with $|f\,j - f\,k| < \varepsilon$ for all $j, k \ge i$ (`cauchy₂`), and there is $i$ with $|f\,k - f\,j| < \varepsilon$ for all $j \ge i$ and $k \ge j$ (`cauchy₃`);
2. there is $r$ with $|f\,i| < r$ for all $i$ (`bounded`), and there is such an $r$ with $r > x$ (`bounded'`);
3. the constant sequence $n \mapsto x$ is Cauchy;
4. $n \mapsto f\,n + g\,n$, $n \mapsto f\,n \cdot g\,n$ and $n \mapsto -f\,n$ are Cauchy.

:::{prf:proof}
:enumerated: false
:class: dropdown

Algebra is [ℚ is a commutative ring](#type-theory-theorem-rational-commutative-ring) and [ℚ is a field](#type-theory-theorem-rational-field), and inequalities are the [order on ℚ](#type-theory-theorem-rational-order) and [ℚ is a strict ordered ring](#type-theory-theorem-rational-strict-ordered-ring). For $|\cdot|$ we use [abs_isAbsoluteValue](#type-theory-theorem-lattice-absolute-value-is-absolute-value) and the [lemmas on absolute values](#type-theory-lemma-absolute-value-laws).

*`cauchy₂`.* Since $f$ is Cauchy, there is $i$ with $|f\,j - f\,i| < \varepsilon/2$ for all $j \ge i$. For $j, k \ge i$, `abv_sub_le` gives $|f\,j - f\,k| \le |f\,j - f\,i| + |f\,i - f\,k|$, and $|f\,i - f\,k| = |f\,k - f\,i|$ by `abv_sub`, so $|f\,j - f\,k| < \varepsilon/2 + \varepsilon/2 = \varepsilon$. *`cauchy₃`* takes the same $i$: if $j \ge i$ and $k \ge j$, then $k \ge i$.

*`bounded`.* Let $R\,n$ be defined by `Nat.rec`: $R\,0 := |f\,0|$ and $R\,(\mathrm{succ}\,n) := \max\,(R\,n)\,|f\,(\mathrm{succ}\,n)|$. By [induction](#type-theory-theorem-induction) on $n$, $|f\,j| \le R\,n$ for every $j \le n$: a $j \le \mathrm{succ}\,n$ is $\mathrm{succ}\,n$, and then [le_max_right](#type-theory-lemma-max-min) applies, or satisfies $j \le n$, by cases on the proof of $j \le \mathrm{succ}\,n$, and then the induction hypothesis and `le_max_left` apply. Now take $i$ with $|f\,j - f\,i| < 1$ for all $j \ge i$, and let $r := R\,i + 1$. By the field `le_total` of the {term}`natural number linear order <Natural number linear order in Lean>`, $j \le i$ or $i \le j$. If $j \le i$, then $|f\,j| \le R\,i < R\,i + 1$. If $i \le j$, then $|f\,j| \le |f\,i| + |f\,j - f\,i| < R\,i + 1$, by the triangle inequality, since $f\,j = f\,i + (f\,j - f\,i)$.

*`bounded'`.* Take $r$ from `bounded`, and let $r' := \max r\,(x + 1)$. Then $x < x + 1 \le r'$ and $|f\,i| < r \le r'$, by `le_max_left` and `le_max_right`.

*Part 3.* $|x - x| = |0| = 0 < \varepsilon$, by `abv_zero`, for every $\varepsilon > 0$, with $i := 0$.

*Part 4.* Let $\varepsilon > 0$. For the sum, take $\delta$ from part 1 of the [continuity lemma](#type-theory-lemma-rational-continuity). By `cauchy₃` for $f$ and for $g$ with $\delta$, and [exists_forall_ge_and](#type-theory-lemma-eventually-both), there is $i$ such that for all $j \ge i$ and $k \ge j$, $|f\,k - f\,j| < \delta$ and $|g\,k - g\,j| < \delta$. At $j := i$, this gives $|(f\,k + g\,k) - (f\,i + g\,i)| < \varepsilon$ for all $k \ge i$. For the product, take $F$ with $|f\,j| < F$ for all $j$ and $G$ with $|g\,j| < G$ for all $j$, from `bounded'`, take $\delta$ from part 2 of the continuity lemma with $K_1 := F$ and $K_2 := G$, and argue as for the sum, with $a_1 := f\,k$, $a_2 := g\,k$, $b_1 := f\,i$ and $b_2 := g\,i$. For the negation, $|-f\,j - (-f\,i)| = |-(f\,j - f\,i)| = |f\,j - f\,i|$ by `abv_neg`, so the index for $f$ works.
:::
::::

(type-theory-def-cauchy-sequence-operations)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy sequence operations in lean
```

The results are Cauchy sequences. The sum, the product and the negation are, by part 4 of the [closure properties of Cauchy sequences](#type-theory-lemma-cauchy-sequences-closed). Mathlib builds the others with `CauSeq.ofEq`, which turns a Cauchy sequence into the sequence that agrees with it at every $n$, equal to it by [function extensionality](#type-theory-theorem-function-extensionality). The difference agrees with $f + (-g)$, since $f\,n - g\,n = f\,n + (-g\,n)$, and $c \bullet f$ with the product of the constant sequence $c$ of part 3 and $f$, since $c \bullet f\,n = c \cdot f\,n$, both by [ℚ is a commutative ring](#type-theory-theorem-rational-commutative-ring). The power $f^m$ agrees with `npowRec m f`, the constant sequence $1$ for $m = 0$ and `npowRec m f * f` for $m + 1$, by [induction](#type-theory-theorem-induction) on $m$, since $x^0 = 1$ and $x^{m+1} = x^m \cdot x$ in ℚ.
:::
::::

(type-theory-def-constant-cauchy-sequence)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-constant cauchy sequence in lean
```

It is a Cauchy sequence by part 3 of the [closure properties of Cauchy sequences](#type-theory-lemma-cauchy-sequences-closed).
:::
::::

(type-theory-def-cauchy-sequence-constants)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy sequence constants in lean
```
:::
::::

(type-theory-theorem-cauchy-sequence-ring)=
::::{prf:theorem} Cauchy sequences form a commutative ring {topics}`Commutative ring; Cauchy sequences, Cauchy sequence; arithmetic in Lean`
:enumerated: false

For all $f, g, h$ in `CauSeq ℚ abs`, with the {term}`operations <Cauchy sequence operations in Lean>` and {term}`constants <Cauchy sequence constants in Lean>` of sequences: $+$ and $\cdot$ are associative and commutative, $f + 0 = 0 + f = f$, $-f + f = 0$, $f - g = f + -g$, $f \cdot 1 = 1 \cdot f = f$, $f \cdot 0 = 0 \cdot f = 0$, and $\cdot$ distributes over $+$ on both sides.

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib builds the instance with `FunLike.commRing`, which is `DFunLike.coe_injective.commRing`: it pulls each law back from the functions $\mathbb N \to \mathbb Q$ along the map $f \mapsto (n \mapsto f\,n)$, which is injective and carries each operation to the pointwise one.

The map is injective: two elements of the {term}`subtype <Subtype in Lean>` `CauSeq ℚ abs` with equal underlying functions are $\langle u, p\rangle$ and $\langle v, q\rangle$ with $u = v$, and once $u$ is rewritten to $v$ by part 4 of the [equality laws](#type-theory-lemma-equality-laws), the proofs $p$ and $q$ are definitionally equal (proof irrelevance). It carries each operation to the pointwise one by definition: $(f + g)\,n \equiv f\,n + g\,n$, and likewise for the others. So both sides of each law are sequences whose values at $n$ are the two sides of the same law on $\mathbb Q$, which hold by [ℚ is a commutative ring](#type-theory-theorem-rational-commutative-ring). For example, $((f + g) + h)\,n \equiv (f\,n + g\,n) + h\,n$, which equals $f\,n + (g\,n + h\,n) \equiv (f + (g + h))\,n$. So the underlying functions are equal by [funext](#type-theory-theorem-function-extensionality), and then the sequences are equal. The law $f - g = f + -g$ is proved in the same way: $(f - g)\,n \equiv f\,n - g\,n$, and $f\,n - g\,n = f\,n + -g\,n$ is a law of ℚ is a commutative ring. It doesn't hold by definition, because subtraction on $\mathbb Q$ is its own function, `Rat.sub`.
:::
::::

A sequence that tends to zero is one whose terms are eventually as small as we like.

(type-theory-def-limit-zero)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-limit zero in lean
```
:::
::::

(type-theory-lemma-limit-zero)=
::::{prf:lemma} zero_limZero, add_limZero, sub_limZero, mul_limZero_right, mul_limZero_left, neg_limZero, const_limZero {topics}`Limit zero in Lean; laws`
:enumerated: false

For all $f, g$ in `CauSeq ℚ abs` and $x : \mathbb Q$: `LimZero 0`; `LimZero f → LimZero g → LimZero (f + g)` and `LimZero (f − g)`; `LimZero g → LimZero (f · g)`; `LimZero f → LimZero (f · g)`; `LimZero f → LimZero (−f)`; and `LimZero (const x) ↔ x = 0`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Algebra is [ℚ is a commutative ring](#type-theory-theorem-rational-commutative-ring) and [ℚ is a field](#type-theory-theorem-rational-field), inequalities are the [order on ℚ](#type-theory-theorem-rational-order) and [ℚ is a strict ordered ring](#type-theory-theorem-rational-strict-ordered-ring), and $|\cdot|$ is [abs_isAbsoluteValue](#type-theory-theorem-lattice-absolute-value-is-absolute-value) and the [lemmas on absolute values](#type-theory-lemma-absolute-value-laws). Let $\varepsilon > 0$.

*`zero_limZero`:* $|0| = 0 < \varepsilon$ for every index, by `abv_zero`.

*`add_limZero`:* the indices for $f$ and $g$ with $\varepsilon/2$ combine, by [exists_forall_ge_and](#type-theory-lemma-eventually-both), into one $i$ with $|f\,j| < \varepsilon/2$ and $|g\,j| < \varepsilon/2$ for $j \ge i$. Then $|f\,j + g\,j| \le |f\,j| + |g\,j| < \varepsilon$.

*`mul_limZero_right`:* by `bounded'` in the [closure lemma](#type-theory-lemma-cauchy-sequences-closed), there is $F > 0$ with $|f\,j| < F$ for all $j$. Take $i$ for $g$ with $\varepsilon / F$. For $j \ge i$, $|f\,j \cdot g\,j| = |f\,j| \cdot |g\,j| < F \cdot (\varepsilon / F) = \varepsilon$ (`mul_lt_mul'`, `div_mul_cancel₀`). *`mul_limZero_left`* is the same with a bound $G > 0$ for $g$.

*`neg_limZero`:* $-f = (-1) \cdot f$, by [Cauchy sequences form a commutative ring](#type-theory-theorem-cauchy-sequence-ring), and `mul_limZero_right` applies. *`sub_limZero`:* $f - g = f + -g$, so `add_limZero` and `neg_limZero` apply.

*`const_limZero`:* if $x = 0$, `const x` is `0`, the first case. Conversely, suppose that `LimZero (const x)`. We have $0 \le |x|$, and $|x| \le \varepsilon$ for every $\varepsilon > 0$, since `LimZero (const x)` gives an index $i$ with $|x| < \varepsilon$. So $|x| = 0$ by `eq_of_le_of_forall_lt_imp_le_of_dense` in the [density lemmas](#type-theory-lemma-density), and $x = 0$ by abs_isAbsoluteValue.
:::
::::

(type-theory-def-cauchy-sequence-equivalence)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy sequence equivalence in lean
```

This is an equivalence relation, by [sequences that tend to zero](#type-theory-lemma-limit-zero) and the algebra of [Cauchy sequences forming a commutative ring](#type-theory-theorem-cauchy-sequence-ring). It is reflexive because $f - f = 0$. It is symmetric because $g - f = -(f - g)$. It is transitive because $f - h = (f - g) + (g - h)$.
:::
::::

(type-theory-def-positive-cauchy-sequence)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-positive cauchy sequence in lean
```

So the terms of a positive sequence are, from some index on, at least a fixed positive rational number.
:::
::::

(type-theory-lemma-positive-cauchy-sequences)=
::::{prf:lemma} not_limZero_of_pos, const_pos, add_pos, pos_add_limZero, CauSeq.mul_pos {topics}`Positive Cauchy sequence in Lean; laws`
:enumerated: false

For all $f, g$ in `CauSeq ℚ abs` and $x : \mathbb Q$: `Pos f → ¬LimZero f`; `Pos (const x) ↔ 0 < x`; `Pos f → Pos g → Pos (f + g)`; `Pos f → LimZero g → Pos (f + g)`; and `Pos f → Pos g → Pos (f · g)`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Inequalities are the [order on ℚ](#type-theory-theorem-rational-order) and [ℚ is a strict ordered ring](#type-theory-theorem-rational-strict-ordered-ring), and algebra is [ℚ is a commutative ring](#type-theory-theorem-rational-commutative-ring) and [ℚ is a field](#type-theory-theorem-rational-field). Two "from some index on" statements combine into one by [exists_forall_ge_and](#type-theory-lemma-eventually-both). Let `Pos f` hold with $K_1 > 0$, so that $K_1 \le f\,j$ from some index on.

*`not_limZero_of_pos`:* if `LimZero f`, then from some index on also $|f\,j| < K_1$. At such an index $j$, `abs_lt` in the [lemmas on abs](#type-theory-lemma-lattice-absolute-value-laws) gives $f\,j < K_1$, which contradicts $K_1 \le f\,j$.

*`const_pos`:* if `Pos (const x)` holds with $K$, then $0 < K \le x$. Conversely, if $0 < x$, then `Pos (const x)` holds with $K := x$ and index $0$.

*`add_pos` and `CauSeq.mul_pos`:* let `Pos g` hold with $K_2$. From some index on, $K_1 \le f\,j$ and $K_2 \le g\,j$, so $K_1 + K_2 \le f\,j + g\,j$ and $K_1 K_2 \le f\,j \cdot g\,j$ (`add_le_add`, `mul_le_mul`), and $K_1 + K_2$ and $K_1 K_2$ are positive.

*`pos_add_limZero`:* from some index on, $K_1 \le f\,j$ and $|g\,j| < K_1/2$, so $-K_1/2 < g\,j$ by `abs_lt`. Adding gives $K_1 - K_1/2 \le f\,j + g\,j$, and $K_1 - K_1/2 = K_1/2$ (`sub_self_div_two`). So `Pos (f + g)` holds with $K_1/2$.
:::
::::

The next lemma gives the converse of "positive sequences don't tend to zero", for the absolute values. It is the one place where the construction argues by contradiction.

(type-theory-lemma-absolute-value-positive)=
::::{prf:lemma} abv_pos_of_not_limZero
:enumerated: false

For every $f$ in `CauSeq ℚ abs`, if $\lnot$`LimZero f`, then there are $K > 0$ and $i$ with $K \le |f\,j|$ for all $j \ge i$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Inequalities are the [order on ℚ](#type-theory-theorem-rational-order), [ℚ is a strict ordered ring](#type-theory-theorem-rational-strict-ordered-ring) and [ℚ is a field](#type-theory-theorem-rational-field), and $|\cdot|$ is [abs_isAbsoluteValue](#type-theory-theorem-lattice-absolute-value-is-absolute-value) and the [lemmas on absolute values](#type-theory-lemma-absolute-value-laws).

The proof is by contradiction (`by_contra`), which rests on the [law of excluded middle](#type-theory-theorem-excluded-middle). Suppose that no such $K$ and $i$ exist. Pushing the negation inside (`not_exists`, `not_forall`, `not_le`, also by excluded middle) gives: for every $K > 0$ and every $i$ there is $j \ge i$ with $|f\,j| < K$. We show `LimZero f`, which contradicts the hypothesis.

Let $\varepsilon > 0$. By `cauchy₃` in the [closure lemma](#type-theory-lemma-cauchy-sequences-closed), there is $i$ with $|f\,k - f\,j| < \varepsilon/2$ for all $j \ge i$ and $k \ge j$. The supposition with $K := \varepsilon/2$ gives $j \ge i$ with $|f\,j| < \varepsilon/2$. For every $k \ge j$, $f\,k = (f\,k - f\,j) + f\,j$, so $|f\,k| \le |f\,k - f\,j| + |f\,j| < \varepsilon/2 + \varepsilon/2 = \varepsilon$. So $j$ is an index for $\varepsilon$.
:::
::::

(type-theory-theorem-trichotomy)=
::::{prf:theorem} CauSeq.trichotomy {topics}`Positive Cauchy sequence in Lean; trichotomy`
:enumerated: false

For every $f$ in `CauSeq ℚ abs`: `Pos f ∨ LimZero f ∨ Pos (−f)`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Inequalities are the [order on ℚ](#type-theory-theorem-rational-order) and [ℚ is a strict ordered ring](#type-theory-theorem-rational-strict-ordered-ring), and algebra is [ℚ is a commutative ring](#type-theory-theorem-rational-commutative-ring). By the [law of excluded middle](#type-theory-theorem-excluded-middle) (`Classical.em`), `LimZero f` holds or fails. If it holds, we are done. If it fails, [abv_pos_of_not_limZero](#type-theory-lemma-absolute-value-positive) gives $K > 0$ with $K \le |f\,j|$ from some index on, and `cauchy₃` in the [closure lemma](#type-theory-lemma-cauchy-sequences-closed) gives an index from which $|f\,k - f\,j| < K$ for $k \ge j$. By [exists_forall_ge_and](#type-theory-lemma-eventually-both), there is $i$ from which both hold. By totality, $0 \le f\,i$ or $f\,i \le 0$. Let $j \ge i$.

If $0 \le f\,i$, then $K \le |f\,i| = f\,i$ by `abs_of_nonneg` in the [lemmas on abs](#type-theory-lemma-lattice-absolute-value-laws), and $|f\,j - f\,i| < K$ gives $-K < f\,j - f\,i$ by `abs_lt`. Together, $K \le f\,i < f\,j + K$, so $0 \le f\,j$. Then $|f\,j| = f\,j$ by `abs_of_nonneg`, so $K \le f\,j$, and `Pos f` holds with $K$ and $i$.

If $f\,i \le 0$, then $K \le |f\,i| = -f\,i$ by `abs_of_nonpos`, and $f\,j - f\,i < K$ by `abs_lt`, so $f\,j < f\,i + K \le 0$. Then $|f\,j| = -f\,j$, so $K \le -f\,j \equiv (-f)\,j$, and `Pos (−f)` holds with $K$ and $i$.
:::
::::

(type-theory-def-cauchy-sequence-strict-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy sequence strict order in lean
```
:::
::::

(type-theory-def-cauchy-sequence-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy sequence order in lean
```
:::
::::

(type-theory-theorem-cauchy-sequence-order)=
::::{prf:theorem} lt_of_lt_of_eq, lt_of_eq_of_lt, lt_trans, lt_irrefl, the Preorder on CauSeq, le_antisymm, lt_total, le_total, const_lt, const_le, le_of_exists {topics}`Cauchy sequence; order in Lean`
:enumerated: false

For all $f, g, h$ in `CauSeq ℚ abs` and $x, y : \mathbb Q$: $<$ is transitive and irreflexive; $f < g \to g \approx h \to f < h$ and $f \approx g \to g < h \to f < h$; $\le$ is reflexive and transitive; $f \le g \to g \le f \to f \approx g$; $f < g \lor f \approx g \lor g < f$; $f \le g \lor g \le f$; $f < g \leftrightarrow f \le g \land \lnot(g \le f)$; `const x < const y ↔ x < y`; `const x ≤ const y ↔ x ≤ y`; and if $f\,j \le g\,j$ for all $j$ from some index on, then $f \le g$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By the definitions of the {term}`strict order <Cauchy sequence strict order in Lean>` and the {term}`order <Cauchy sequence order in Lean>`, $f < g$ is `Pos (g − f)` and $f \le g$ is $f < g \lor f \approx g$. Algebra on sequences uses [Cauchy sequences form a commutative ring](#type-theory-theorem-cauchy-sequence-ring), and the facts about `Pos` and `LimZero` are [not_limZero_of_pos and the others](#type-theory-lemma-positive-cauchy-sequences) and [add_limZero and the others](#type-theory-lemma-limit-zero).

*`lt_of_lt_of_eq`:* if `Pos (g − f)` and `LimZero (g − h)`, then $h - f = (g - f) + -(g - h)$ is positive by `pos_add_limZero` and `neg_limZero`. *`lt_of_eq_of_lt`:* if `LimZero (f − g)` and `Pos (h − g)`, then $h - f = (h - g) + -(f - g)$ is positive in the same way. *`lt_trans`:* $h - f = (g - f) + (h - g)$, so `add_pos` applies. *`lt_irrefl`:* `Pos (f − f)` is `Pos 0`, which would contradict `zero_limZero` by `not_limZero_of_pos`.

*The Preorder.* Reflexivity is $f \approx f$. For transitivity, combine the cases: two $<$ give $<$ by `lt_trans`, $<$ and $\approx$ in either order give $<$ by the two previous laws, and two $\approx$ give $\approx$ by transitivity of the {term}`equivalence <Cauchy sequence equivalence in Lean>`. For $f < g \leftrightarrow f \le g \land \lnot(g \le f)$: if $f < g$, then $g < f$ would give $f < f$ by `lt_trans`, and $g \approx f$, which is `LimZero (g − f)`, is excluded by `not_limZero_of_pos` applied to `Pos (g − f)`. Conversely, if $f \le g$ and $\lnot(g \le f)$, then $f \approx g$ is excluded, since it would give $g \approx f$ and so $g \le f$.

*`le_antisymm`:* if $f \le g$ and $g \le f$, then $f < g$ is excluded, by the previous law, so $f \approx g$.

*`lt_total`:* by [CauSeq.trichotomy](#type-theory-theorem-trichotomy) applied to $g - f$: `Pos (g − f)` is $f < g$; `LimZero (g − f)` is $g \approx f$, so $f \approx g$; and `Pos (−(g − f))` is `Pos (f − g)`, which is $g < f$. *`le_total`* follows.

*`const_lt`:* `const y − const x = const (y − x)`, so `Pos (const y − const x)` holds exactly when $0 < y - x$ by `const_pos`, that is, when $x < y$, by the [order on ℚ](#type-theory-theorem-rational-order) and [ℚ is a strict ordered ring](#type-theory-theorem-rational-strict-ordered-ring) (`sub_pos`). *`const_le`:* $x \le y$ holds exactly when $x < y$ or $x = y$ (`le_iff_lt_or_eq`, from the order on ℚ), and `const x ≈ const y` holds exactly when $x = y$: $x - y = 0$ by `const_limZero`, and so $x = y$ by [ℚ is a commutative ring](#type-theory-theorem-rational-commutative-ring).

*`le_of_exists`:* let $f\,j \le g\,j$ for $j \ge i$. By `lt_total`, $f < g$ or $f \approx g$, and then $f \le g$, or $g < f$. In the last case `Pos (f − g)` gives $K > 0$ and $j_0$ with $K \le f\,j - g\,j$ for $j \ge j_0$. At $j := \max i\,j_0$, which is above both by [le_max_left and le_max_right](#type-theory-lemma-max-min), $0 < K \le f\,j - g\,j$, so $g\,j < f\,j$, which contradicts $f\,j \le g\,j$.
:::
::::

Joins and meets of sequences are taken pointwise. The next lemma shows that this keeps them Cauchy.

(type-theory-lemma-max-min-continuity)=
::::{prf:lemma} rat_sup_continuous_lemma, rat_inf_continuous_lemma
:enumerated: false

For all $a_1, a_2, b_1, b_2, \varepsilon : \mathbb Q$, if $|a_1 - b_1| < \varepsilon$ and $|a_2 - b_2| < \varepsilon$, then $|a_1 \sqcup a_2 - b_1 \sqcup b_2| < \varepsilon$ and $|a_1 \sqcap a_2 - b_1 \sqcap b_2| < \varepsilon$.

:::{prf:proof}
:enumerated: false
:class: dropdown

On $\mathbb Q$, $\sqcup$ is $\max$ and $\sqcap$ is $\min$, by the {term}`lattice of a linear order <Lattice of a linear order in Lean>`. By `abs_max_sub_max_le_max` in the [lemmas on abs](#type-theory-lemma-lattice-absolute-value-laws), $|\max a_1\,a_2 - \max b_1\,b_2| \le \max\,|a_1 - b_1|\,|a_2 - b_2|$, and the right side is below $\varepsilon$ by [max_lt](#type-theory-lemma-max-min). The same argument with `abs_min_sub_min_le_max` gives the claim for $\min$.
:::
::::

(type-theory-def-cauchy-sequence-lattice-operations)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy sequence lattice operations in lean
```

The results are Cauchy sequences by the [sup and inf continuity lemma](#type-theory-lemma-max-min-continuity).
:::
::::

(type-theory-theorem-cauchy-sequence-lattice)=
::::{prf:theorem} le_sup_left, le_sup_right, sup_le, inf_le_left, inf_le_right, le_inf, sup_inf_distrib_left {topics}`Cauchy sequence lattice operations in Lean; laws`
:enumerated: false

For all $f, g, h$ in `CauSeq ℚ abs`: $f \le f \sqcup g$, $g \le f \sqcup g$, and $f \le h \to g \le h \to f \sqcup g \le h$; $f \sqcap g \le f$, $f \sqcap g \le g$, and $f \le g \to f \le h \to f \le g \sqcap h$; and $f \sqcup (g \sqcap h) = (f \sqcup g) \sqcap (f \sqcup h)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

On $\mathbb Q$, $\sqcup$ is $\max$ and $\sqcap$ is $\min$, and the facts about them are [le_max_left and the others](#type-theory-lemma-max-min). Facts about $<$, $\le$ and $\approx$ on sequences are the [order on Cauchy sequences](#type-theory-theorem-cauchy-sequence-order). Inequalities on $\mathbb Q$ are the [order on ℚ](#type-theory-theorem-rational-order) and [ℚ is a strict ordered ring](#type-theory-theorem-rational-strict-ordered-ring), and algebra is [ℚ is a commutative ring](#type-theory-theorem-rational-commutative-ring).

*Bounds.* $f\,j \le \max\,(f\,j)\,(g\,j)$ for every $j$, so $f \le f \sqcup g$ by `le_of_exists`, and the same for the other three bounds.

*`sup_lt`: $f < h \to g < h \to f \sqcup g < h$.* Let `Pos (h − f)` hold with $\varepsilon_f$ from $i_f$ on and `Pos (h − g)` with $\varepsilon_g$ from $i_g$ on. For $j \ge \max i_f\,i_g$, $\min \varepsilon_f\,\varepsilon_g \le \min\,(h\,j - f\,j)\,(h\,j - g\,j) = h\,j - \max\,(f\,j)\,(g\,j)$ (`min_le_min`, `min_sub_sub_left`). So `Pos (h − f ⊔ g)` holds with $\min \varepsilon_f\,\varepsilon_g > 0$. *`lt_inf`* is the same with $\min$.

*`sup_eq_right`: $f \le g \to f \sqcup g \approx g$.* If $f < g$, `Pos (g − f)` gives $\varepsilon > 0$ with $\varepsilon \le g\,j - f\,j$ from some $i$ on. For $j \ge i$, $f\,j - g\,j \le 0$, so $\max\,(f\,j)\,(g\,j) - g\,j = \max\,(f\,j - g\,j)\,(g\,j - g\,j) = \max\,(f\,j - g\,j)\,0 = 0$ (`max_sub_sub_right`, `sub_self`, `max_eq_right`), whose absolute value is $0$ (`abs_zero`). So `LimZero (f ⊔ g − g)`. If $f \approx g$, then $f \sqcup g \approx g \sqcup g$ by `sup_equiv_sup` in [add_equiv_add and the others](#type-theory-lemma-operations-respect-equivalence), and $g \sqcup g = g$ because $\max x\,x = x$ at every $n$, by [funext](#type-theory-theorem-function-extensionality). *`inf_eq_right`: $g \le f \to f \sqcap g \approx g$* is the same with $\min$.

*`sup_le`.* Let $f \le h$ and $g \le h$. If $f < h$ and $g < h$, then $f \sqcup g < h$ by `sup_lt`. If $f < h$ and $g \approx h$, then $f \le g$ (`le_of_le_of_eq`), so $f \sqcup g \approx g \approx h$ by `sup_eq_right`. If $f \approx h$, then $g \le f$ in the same way, and $f \sqcup g \approx f \approx h$ (`sup_eq_left`, which is `sup_eq_right` after $f \sqcup g = g \sqcup f$). In every case $f \sqcup g \le h$. *`le_inf`* is the same, with `lt_inf`, `inf_eq_right` and `inf_eq_left` (which is `inf_eq_right` after $f \sqcap g = g \sqcap f$).

*`sup_inf_distrib_left`.* At every $n$, $\max\,(f\,n)\,(\min\,(g\,n)\,(h\,n)) = \min\,(\max\,(f\,n)\,(g\,n))\,(\max\,(f\,n)\,(h\,n))$ by `max_min_distrib_left`. Two sequences with equal values are equal (`CauSeq.ext`), by funext and proof irrelevance.
:::
::::

The operations respect the equivalence of sequences, which is what lets them pass to the quotient.

(type-theory-lemma-operations-respect-equivalence)=
::::{prf:lemma} add_equiv_add, neg_equiv_neg, sub_equiv_sub, mul_equiv_mul, smul_equiv_smul, pow_equiv_pow, sup_equiv_sup, inf_equiv_inf, limZero_congr {topics}`Cauchy sequence equivalence in Lean; and the operations`
:enumerated: false

For all $f, f', g, g'$ in `CauSeq ℚ abs` with $f \approx f'$ and $g \approx g'$, every scalar $c$ and every $n : \mathbb N$: $f + g \approx f' + g'$, $-f \approx -f'$, $f - g \approx f' - g'$, $f \cdot g \approx f' \cdot g'$, $c \bullet f \approx c \bullet f'$, $f^n \approx f'^n$, $f \sqcup g \approx f' \sqcup g'$, $f \sqcap g \approx f' \sqcap g'$, and `LimZero f ↔ LimZero f'`.

:::{prf:proof}
:enumerated: false
:class: dropdown

$f \approx f'$ means `LimZero (f − f')`. Algebra on sequences uses [Cauchy sequences form a commutative ring](#type-theory-theorem-cauchy-sequence-ring), and the facts about `LimZero` are [add_limZero and the others](#type-theory-lemma-limit-zero).

*Ring operations.* $(f + g) - (f' + g') = (f - f') + (g - g')$, so `add_limZero` applies. $-f - (-f') = -(f - f')$, so `neg_limZero` applies. $f - g = f + -g$, so `sub_equiv_sub` combines the two. $f g - f' g' = (f - f') \cdot g + f' \cdot (g - g')$, so `mul_limZero_left`, `mul_limZero_right` and `add_limZero` apply. $c \bullet f = \mathrm{const}\,(c \bullet 1) \cdot f$, since $c \bullet x = (c \bullet 1) \cdot x$ in $\mathbb Q$ by [ℚ is a commutative ring](#type-theory-theorem-rational-commutative-ring), and `const (c • 1) ≈ const (c • 1)`, so `mul_equiv_mul` applies. For powers, by [induction](#type-theory-theorem-induction) on $n$: $f^0 = 1 = f'^0$, and $f^{n+1} = f \cdot f^n \approx f' \cdot f'^n = f'^{n+1}$ by `mul_equiv_mul`.

*`sup_equiv_sup`.* Let $\varepsilon > 0$, with $|f\,i - f'\,i| < \varepsilon$ for $i \ge a$ and $|g\,i - g'\,i| < \varepsilon$ for $i \ge b$. For $i \ge \max a\,b$, which means $i \ge a$ and $i \ge b$ by [max_le and le_max_left](#type-theory-lemma-max-min), `abs_max_sub_max_le_max` in the [lemmas on abs](#type-theory-lemma-lattice-absolute-value-laws) and `max_lt` give $|\max\,(f\,i)\,(g\,i) - \max\,(f'\,i)\,(g'\,i)| \le \max\,|f\,i - f'\,i|\,|g\,i - g'\,i| < \varepsilon$, using the [order on ℚ](#type-theory-theorem-rational-order). *`inf_equiv_inf`* is the same with `abs_min_sub_min_le_max`.

*`limZero_congr`.* $f' = (f' - f) + f$ and $f = (f - f') + f'$, and both differences tend to zero (the first by `neg_limZero`), so `add_limZero` passes `LimZero` from one to the other.
:::
::::

(type-theory-lemma-inverse-auxiliary)=
::::{prf:lemma} inv_aux {topics}`Cauchy sequence inverse in Lean; is a Cauchy sequence`
:enumerated: false

For every $f$ in `CauSeq ℚ abs`, if $\lnot$`LimZero f`, then $n \mapsto (f\,n)^{-1}$ is a {term}`Cauchy sequence <Cauchy sequence in Lean>`.

:::{prf:proof}
:enumerated: false
:class: dropdown

By [abv_pos_of_not_limZero](#type-theory-lemma-absolute-value-positive), there is $K > 0$ with $K \le |f\,j|$ from some index on. Let $\varepsilon > 0$, and take $\delta$ from part 3 of the [continuity lemma](#type-theory-lemma-rational-continuity) with this $K$. By `cauchy₃` in the [closure lemma](#type-theory-lemma-cauchy-sequences-closed) and [exists_forall_ge_and](#type-theory-lemma-eventually-both), there is $i$ such that for every $j \ge i$, $K \le |f\,j|$ and $|f\,k - f\,j| < \delta$ for all $k \ge j$. For $j \ge i$, then, $K \le |f\,j|$, $K \le |f\,i|$ and $|f\,j - f\,i| < \delta$, so $|(f\,j)^{-1} - (f\,i)^{-1}| < \varepsilon$.
:::
::::

(type-theory-def-cauchy-sequence-inverse)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy sequence inverse in lean
```

The result is a Cauchy sequence by [inv_aux](#type-theory-lemma-inverse-auxiliary).
:::
::::

(type-theory-lemma-cauchy-sequence-inverse)=
::::{prf:lemma} CauSeq.inv_mul_cancel, CauSeq.mul_inv_cancel {topics}`Cauchy sequence inverse in Lean; laws`
:enumerated: false

For every $f$ in `CauSeq ℚ abs` and every proof $h_f$ of $\lnot$`LimZero f`: `inv f h_f · f ≈ 1` and `f · inv f h_f ≈ 1`.

:::{prf:proof}
:enumerated: false
:class: dropdown

By [abv_pos_of_not_limZero](#type-theory-lemma-absolute-value-positive), there are $K > 0$ and $i$ with $K \le |f\,j|$ for $j \ge i$. For $j \ge i$, $0 < |f\,j|$ by the [order on ℚ](#type-theory-theorem-rational-order), so $f\,j \ne 0$ by `abv_pos` in the [lemmas on absolute values](#type-theory-lemma-absolute-value-laws), which apply because $\mathrm{abs}$ is an absolute value ([abs_isAbsoluteValue](#type-theory-theorem-lattice-absolute-value-is-absolute-value)). Then $(\mathtt{inv}\,f\,h_f \cdot f - 1)\,j = (f\,j)^{-1} \cdot f\,j - 1 = 0$ by [ℚ is a field](#type-theory-theorem-rational-field), and $|0| = 0 < \varepsilon$ by `abv_zero`, for every $\varepsilon > 0$. So `LimZero (inv f h_f · f − 1)`. The second claim is the same, with $f\,j \cdot (f\,j)^{-1} = 1$.
:::
::::

Now we pass to the quotient. A real number will be an element of it.

(type-theory-def-cauchy-completion)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy completion in lean
```

Mathlib defines the Cauchy completion for every absolute value `abv`, and [abs_isAbsoluteValue](#type-theory-theorem-lattice-absolute-value-is-absolute-value) is the instance that lets us use it with `abv = abs`.
:::
::::

(type-theory-def-cauchy-completion-embedding)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy completion embedding in lean
```
:::
::::

(type-theory-def-cauchy-completion-operations)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy completion operations in lean
```

`Quotient.map₂` and `Quotient.map` need proofs that the operations respect $\approx$, and these are [the operations respect equivalence](#type-theory-lemma-operations-respect-equivalence). By the computation rule of the lifts, `mk f + mk g ≡ mk (f + g)`, and likewise for the other operations.
:::
::::

(type-theory-def-cauchy-completion-constants)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy completion constants in lean
```
:::
::::

(type-theory-theorem-cauchy-completion-ring)=
::::{prf:theorem} Cauchy.commRing {topics}`Cauchy completion in Lean; commutative ring`
:enumerated: false

The Cauchy completion `Cauchy abs` satisfies the laws of [Cauchy sequences forming a commutative ring](#type-theory-theorem-cauchy-sequence-ring), with $+$, $\cdot$, $-x$ and $x - y$ from the {term}`Cauchy completion operations <Cauchy completion operations in Lean>` and $0$ and $1$ from the {term}`Cauchy completion constants <Cauchy completion constants in Lean>`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib builds the instance with `Function.Surjective.commRing mk Quotient.mk'_surjective`, which pulls each law forward along `mk`. Every element of the {term}`Cauchy completion <Cauchy completion in Lean>` is `mk f` for some sequence $f$ (`Quotient.mk'_surjective`, by `Quotient.ind`), so it suffices to check each law on such elements. On them, the operations compute: `mk f + mk g ≡ mk (f + g)`, and likewise for the others, by the computation rule of `Quotient.map₂` and `Quotient.map`. For example, `(mk f + mk g) + mk h ≡ mk ((f + g) + h)`, and `mk (f + (g + h)) ≡ mk f + (mk g + mk h)`. The two sequences are equal by [Cauchy sequences form a commutative ring](#type-theory-theorem-cauchy-sequence-ring), so their images under `mk` are equal by part 3 of the [equality laws](#type-theory-lemma-equality-laws). The other laws are the same.
:::
::::

The inverse needs a case split on whether a sequence tends to zero, which no program can decide. The lemma below shows that the result doesn't depend on the chosen sequence.

(type-theory-lemma-completion-inverse-well-defined)=
::::{prf:lemma} The inverse is well defined {topics}`Cauchy completion inverse in Lean; is well defined`
:enumerated: false

For all $f, g$ in `CauSeq ℚ abs` with $f \approx g$,

$$\mathtt{mk}\,(\text{if } h : \mathrm{LimZero}\,f \text{ then } 0 \text{ else } \mathtt{inv}\,f\,h) = \mathtt{mk}\,(\text{if } h : \mathrm{LimZero}\,g \text{ then } 0 \text{ else } \mathtt{inv}\,g\,h),$$

where the conditions are decided by {term}`classical decidability <Classical decidability in Lean>`.

:::{prf:proof}
:enumerated: false
:class: dropdown

This is the proof obligation of `Quotient.liftOn` in Mathlib's definition of the {term}`inverse <Cauchy completion inverse in Lean>`. By `limZero_congr` in [add_equiv_add and the others](#type-theory-lemma-operations-respect-equivalence), `LimZero f ↔ LimZero g`.

If `LimZero f`, then `LimZero g`, and both sides are `mk 0` by [evaluating if-then-else](#type-theory-lemma-if-then-else) (`dite_eq_left`).

Otherwise neither tends to zero, and evaluating if-then-else turns the equation into `mk (inv f h_f) = mk (inv g h_g)`. Write $F := \mathtt{mk}\,(\mathtt{inv}\,f\,h_f)$ and $G := \mathtt{mk}\,(\mathtt{inv}\,g\,h_g)$. By [CauSeq.inv_mul_cancel and CauSeq.mul_inv_cancel](#type-theory-lemma-cauchy-sequence-inverse) and [Quotient.eq](#type-theory-lemma-quotient-equality) (`mk_eq`), $F \cdot \mathtt{mk}\,f = 1$, $G \cdot \mathtt{mk}\,g = 1$ and $\mathtt{mk}\,g \cdot G = 1$, since `mk f · mk g ≡ mk (f · g)`. Also $\mathtt{mk}\,f = \mathtt{mk}\,g$ by Quotient.eq, so $F \cdot \mathtt{mk}\,g = G \cdot \mathtt{mk}\,g$. Then, by associativity and $F \cdot 1 = F$ from [Cauchy.commRing](#type-theory-theorem-cauchy-completion-ring) (Mathlib uses `Cauchy.ring`, the same laws without commutativity, since it defines the inverse for every division ring),

$$F = F \cdot (\mathtt{mk}\,g \cdot G) = (F \cdot \mathtt{mk}\,g) \cdot G = (G \cdot \mathtt{mk}\,g) \cdot G = G \cdot (\mathtt{mk}\,g \cdot G) = G.$$
:::
::::

(type-theory-def-cauchy-completion-inverse)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy completion inverse in lean
```

`Quotient.liftOn` needs a proof that the function respects $\approx$, and this is [the inverse is well defined](#type-theory-lemma-completion-inverse-well-defined).
:::
::::

(type-theory-theorem-cauchy-completion-field)=
::::{prf:theorem} CauSeq.Completion.inv_zero, inv_mul_cancel, mul_inv_cancel, zero_ne_one, ofRat_injective, ofRat_inv, Cauchy.field {topics}`Cauchy completion in Lean; field`
:enumerated: false

For all $x$ in `Cauchy abs` and $y, z : \mathbb Q$: $0^{-1} = 0$; $x \ne 0 \to x^{-1} \cdot x = 1$ and $x \cdot x^{-1} = 1$; $0 \ne 1$; $\mathtt{ofRat}\,y = \mathtt{ofRat}\,z \to y = z$; and $\mathtt{ofRat}\,(y^{-1}) = (\mathtt{ofRat}\,y)^{-1}$. So `Cauchy abs` is a {term}`field <Field in Lean>`, with `ratCast q := ofRat q` and $\mathtt{ratCast}\,q = \mathtt{intCast}\,q.\mathrm{num} / \mathtt{natCast}\,q.\mathrm{den}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

The facts about `LimZero` are [zero_limZero and the others](#type-theory-lemma-limit-zero). Mathlib states them for every absolute value, and at $\mathbb Q$ they apply because $\mathrm{abs}$ is one ([abs_isAbsoluteValue](#type-theory-theorem-lattice-absolute-value-is-absolute-value)). By the {term}`Cauchy completion constants <Cauchy completion constants in Lean>`, $0$ is `mk 0` and $1$ is `mk 1`, and by the {term}`Cauchy completion operations <Cauchy completion operations in Lean>`, `mk f · mk g ≡ mk (f · g)`.

*`inv_zero`.* `LimZero 0` by `zero_limZero`, so $0^{-1} = \mathtt{mk}\,0 = 0$ by [evaluating if-then-else](#type-theory-lemma-if-then-else) (`dite_eq_left`). In the same way, if $\lnot$`LimZero f`, then $(\mathtt{mk}\,f)^{-1} = \mathtt{mk}\,(\mathtt{inv}\,f\,h)$ (`inv_mk`, by `dite_eq_right`).

*`inv_mul_cancel` and `mul_inv_cancel`.* Let $x = \mathtt{mk}\,f$, by `Quotient.inductionOn`, with $x \ne 0$. By [Quotient.eq](#type-theory-lemma-quotient-equality), $\mathtt{mk}\,f = 0$ holds exactly when `LimZero (f − 0)`, that is, `LimZero f` (`mk_eq_zero`). So $\lnot$`LimZero f`, and $x^{-1} \cdot x = \mathtt{mk}\,(\mathtt{inv}\,f\,h \cdot f)$ by `inv_mk`. This is $\mathtt{mk}\,1$ by [CauSeq.inv_mul_cancel](#type-theory-lemma-cauchy-sequence-inverse) and Quotient.eq (`Quotient.sound`). The other order is the same, with CauSeq.mul_inv_cancel.

*`zero_ne_one`.* If $\mathtt{mk}\,0 = \mathtt{mk}\,1$, then $0 \approx 1$ by Quotient.eq, so $1 \approx 0$, and `LimZero (1 − 0)`, that is, `LimZero (const 1)`. By `const_limZero`, $1 = 0$ in $\mathbb Q$, which contradicts [ℚ is a field](#type-theory-theorem-rational-field).

*`ofRat_injective`.* If $\mathtt{ofRat}\,y = \mathtt{ofRat}\,z$, that is, `mk (const y) = mk (const z)`, then `LimZero (const y − const z)` by Quotient.eq (`mk_eq`). Since `const y − const z` is `const (y − z)` by definition (`const_sub`), $y - z = 0$ by `const_limZero`, and so $y = z$ by [ℚ is a commutative ring](#type-theory-theorem-rational-commutative-ring) (`sub_eq_zero`).

*`ofRat_inv`.* $(\mathtt{ofRat}\,y)^{-1} = \mathtt{mk}\,(\text{if } h : \mathrm{LimZero}\,(\mathrm{const}\,y) \text{ then } 0 \text{ else } \mathtt{inv}\,(\mathrm{const}\,y)\,h)$. If `LimZero (const y)`, then $y = 0$ by `const_limZero`, so $y^{-1} = 0$ in $\mathbb Q$ by ℚ is a field, and both sides are `mk 0`. Otherwise `inv (const y) h` is the sequence with every value $y^{-1}$, which is `const (y⁻¹)` by definition, and both sides are equal by evaluating if-then-else.

*`Cauchy.field`.* Mathlib defines division as $x / y := x \cdot y^{-1}$, the default of `DivInvMonoid`. Then $\mathtt{ofRat}\,(a / b) = \mathtt{ofRat}\,a / \mathtt{ofRat}\,b$ (`ofRat_div`), by `ofRat_inv` and $\mathtt{ofRat}\,(a \cdot b) = \mathtt{ofRat}\,a \cdot \mathtt{ofRat}\,b$ (`ofRat_mul`, which holds by definition). Since $q = q.\mathrm{num} / q.\mathrm{den}$ in $\mathbb Q$ by ℚ is a field, $\mathtt{ratCast}\,q = \mathtt{ofRat}\,q.\mathrm{num} / \mathtt{ofRat}\,q.\mathrm{den} = \mathtt{intCast}\,q.\mathrm{num} / \mathtt{natCast}\,q.\mathrm{den}$, because the casts of the completion are those of the constant sequences (`ratCast_def`). Mathlib's `Cauchy.divisionRing` takes `inv_zero`, `mul_inv_cancel` and `ratCast_def`, with fields for `nnratCast` and for scalar multiplication by $\mathbb Q$ and $\mathbb Q_{\ge 0}$ that it checks in the same way. Its last field, that `Cauchy abs` has two distinct elements, comes from the instance `Cauchy.instNonTrivial`, which is `ofRat_injective.nontrivial`: $0 \ne 1$ in $\mathbb Q$ by ℚ is a field, so $\mathtt{ofRat}\,0 \ne \mathtt{ofRat}\,1$ by `ofRat_injective`. (`zero_ne_one` proves $0 \ne 1$ in `Cauchy abs` directly, but the instance doesn't use it.) `Cauchy.field` combines `Cauchy.divisionRing` with the laws of [Cauchy.commRing](#type-theory-theorem-cauchy-completion-ring).
:::
::::
