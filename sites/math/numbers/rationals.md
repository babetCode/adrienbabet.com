---
title: "ℚ: Rat (Lean core)"
---

A rational number in Lean is a fraction in lowest terms: an integer numerator, a nonzero natural denominator, and a proof that the two share no factor. Every operation computes a numerator and a denominator and then reduces the fraction, so the proofs about $\mathbb Q$ rest on a few facts about reducing: [Rat.normalize_eq](#lem-normself) computes the reduced fraction, [Rat.normalize_mul_left and Rat.normalize_mul_right](#lem-normscale) say that multiplying the numerator and the denominator by the same number does not change it, and [Rat.normalize_eq_iff](#lem-normeq) says that two fractions reduce to the same rational exactly when their cross products agree.

(def-rat)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational number
```
:::
::::

(lem-ratext)=
::::{prf:lemma} Rat.ext
:enumerated: false

For all $p, q : \mathbb Q$, if $p.\mathrm{num} = q.\mathrm{num}$ and $p.\mathrm{den} = q.\mathrm{den}$, then $p = q$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Write $p = \langle n, d, h, c\rangle$ and $q = \langle n', d', h', c'\rangle$, using the recursor of the {term}`rational numbers <Rational number>`. By part 4 of the [equality laws](#lem-eq), applied along $n = n'$ and $d = d'$, it suffices to treat the case where $n'$ is $n$ and $d'$ is $d$. Then $h$ and $h'$ are proofs of the same proposition $d \ne \mathrm{zero}$, and $c$ and $c'$ are proofs of the same proposition `Nat.Coprime (natAbs n) d`, so they are definitionally equal (proof irrelevance). So $p \equiv q$, and $p = q$ by `Eq.refl`.
:::
::::

(def-normalize)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational normalization
```

`Rat.normalize` supplies the proofs that `maybeNormalize` needs. Let $g := \gcd\,(\mathtt{natAbs}\,n)\,d$. Since $d \ne \mathrm{zero}$, $g \ne \mathrm{zero}$, by the symmetry and part 5 of the [GCD laws](#lem-gcd). The GCD laws give $g \mid \mathtt{natAbs}\,n$ and $g \mid d$, so $\mathtt{ofNat}\,g \mid n$ by [division and natAbs on ℤ](#lem-zdiv). $d / g \ne \mathrm{zero}$ because $(d / g) \cdot g = d$, by [division with remainder](#lem-divmod). And $\mathtt{natAbs}\,(n / \mathtt{ofNat}\,g) = \mathtt{natAbs}\,n / g$, by division and natAbs on ℤ, which is coprime to $d / g$ by [coprimality](#lem-gcdfacts).
:::
::::

(def-rnum)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational numerals
```

`Rat.ofInt z` is a valid rational number because $1 \ne \mathrm{zero}$ and $\gcd\,(\mathtt{natAbs}\,z)\,1 = 1$, by the [GCD laws](#lem-gcd).
:::
::::

The operations compute in lowest terms directly where they can. Each result comes with a proof that it is a fraction in lowest terms, and those proofs are where the number theory of the [ℕ](naturals.md) and [ℤ](integers.md) pages is used.

(def-radd)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational addition
```

The proofs that the results are in lowest terms come from the [GCD laws](#lem-gcd), [coprimality](#lem-gcdfacts), [division and natAbs on ℤ](#lem-zdiv) and [division with remainder](#lem-divmod). For example, when $g = 1$, `a.num` and `b.den` are both coprime to `a.den`, so every common divisor of `a.den` and the numerator `a.num · ofNat b.den + b.num · ofNat a.den` divides a product of numbers coprime to `a.den`, and is $1$. The same holds for `b.den`, so the numerator is coprime to `a.den · b.den`, by coprimality.
:::
::::

(def-rsub)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational subtraction
```

The proofs that the results are in lowest terms are those for {term}`rational addition`, from the [GCD laws](#lem-gcd), [coprimality](#lem-gcdfacts), [division and natAbs on ℤ](#lem-zdiv) and [division with remainder](#lem-divmod).
:::
::::

(def-rneg)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational negation
```

The result is in lowest terms because $\mathtt{natAbs}\,(-n) = \mathtt{natAbs}\,n$, by [division and natAbs on ℤ](#lem-zdiv).
:::
::::

(def-rmul)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational multiplication
```

Dividing first keeps the numbers small. The result is in lowest terms by the [GCD laws](#lem-gcd), [coprimality](#lem-gcdfacts), [division and natAbs on ℤ](#lem-zdiv) and [division with remainder](#lem-divmod): after dividing by $g_1$ and $g_2$, each factor of the numerator is coprime to each factor of the denominator.
:::
::::

(def-rinv)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational inverse
```

The results are valid rationals: $\mathtt{natAbs}\,(a.\mathrm{num}) \ne \mathrm{zero}$ when $a.\mathrm{num} < 0$ or $0 < a.\mathrm{num}$, by the [order on ℤ](#thm-zord) and part 5 of [division and natAbs on ℤ](#lem-zdiv), and `a.den` and `natAbs a.num` are coprime by the symmetry in the [GCD laws](#lem-gcd), since $\mathtt{natAbs}\,(-\mathtt{ofNat}\,d) = d$.
:::
::::

(def-rdiv)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational division
```
:::
::::

(def-rpow)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational power
```

The result is a valid rational by [powers and coprimality](#lem-powcop): $d^k \ne \mathrm{zero}$, and $\mathtt{natAbs}\,(n^k) = (\mathtt{natAbs}\,n)^k$ is coprime to $d^k$.
:::
::::

(def-rblt)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational boolean order
```
:::
::::

(def-rle)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational order
```
:::
::::

(def-rdec)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational decidable order
```

For equality, Lean derives the instance (`deriving DecidableEq`), and the derived instance justifies its answers with the [equality laws](#lem-eq), not with `Rat.ext`, which Lean proves later. When the numerators agree and the denominators agree, it substitutes one rational's fields into the other's by part 4 of the equality laws. The proof fields then agree definitionally, since every two proofs of a proposition do (proof irrelevance), so the two rationals are equal by `Eq.refl`. When the numerators or the denominators differ, the rationals cannot be equal, because equal rationals have equal fields by part 3 of the equality laws.
:::
::::

(def-qfloorfn)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational floor
```
:::
::::

(lem-scale)=
::::{prf:lemma} Nat.le_div_iff_mul_le, Nat.div_div_eq_div_mul, Nat.mul_mod_mul_left, Nat.gcd_mul_left, Nat.mul_div_mul_left, Int.mul_ediv_mul_of_pos
:enumerated: false

For all natural numbers $a, k, x, y$ with $a \ne \mathrm{zero}$, and every integer $b$:

1. if $\mathrm{zero} < y$, then $k \le x / y$ if and only if $k \cdot y \le x$;
2. $x / y / k = x / (y \cdot k)$;
3. $(a \cdot x) \% (a \cdot y) = a \cdot (x \% y)$;
4. $\gcd\,(a \cdot x)\,(a \cdot y) = a \cdot \gcd\,x\,y$;
5. $(a \cdot x) / (a \cdot y) = x / y$;
6. $(\mathtt{ofNat}\,a \cdot b) / (\mathtt{ofNat}\,a \cdot \mathtt{ofNat}\,y) = b / \mathtt{ofNat}\,y$.

These are facts about $\mathbb N$ and $\mathbb Z$, stated on this page because only the rationals use them. Lean states parts 3 and 4 for every $a$, including zero, and part 6 for every positive integer in place of $\mathtt{ofNat}\,a$ and every integer in place of $\mathtt{ofNat}\,y$. The rationals need only the cases stated here.

:::{prf:proof}
:enumerated: false
:class: dropdown

Algebra on natural numbers uses [arithmetic on ℕ](#thm-narith), order facts on natural numbers use the [order on ℕ](#thm-nord), and rewriting uses the [equality laws](#lem-eq). Two consequences are used throughout. First, $m \le m + j$, by [induction](#thm-nind) on $j$ with the constructor `step` of the {term}`order <Natural number order>`, and so multiplying by $c$ keeps $\le$: if $m \le n$, then $n = m + (n - m)$, so $c \cdot n = c \cdot m + c \cdot (n - m) \ge c \cdot m$. Second, $a \cdot \mathrm{succ}\,j = a \cdot j + a$ is a successor, because $a = \mathrm{succ}\,a'$ and $a \cdot j + \mathrm{succ}\,a' = \mathrm{succ}\,(a \cdot j + a')$ (the definitions of {term}`multiplication <Natural number multiplication>` and {term}`addition <Natural number addition>`).

*Part 1.* Lean proves it by induction along the recursion of {term}`division <Natural number division>`. We use [strong induction](#thm-sind) on $x$, for every $k$. If $y \le x$, then $x / y = \mathrm{succ}\,((x - y) / y)$ by [Nat.div_eq_ite](#lem-modeq), and $x - y < x$. For $k = \mathrm{zero}$ both sides hold, since $\mathrm{zero} \le n$ for every $n$. For $k = \mathrm{succ}\,j$, $\mathrm{succ}\,j \le \mathrm{succ}\,((x - y)/y)$ holds exactly when $j \le (x - y) / y$, which by the induction hypothesis holds exactly when $j \cdot y \le x - y$. Adding $y$ to both sides keeps and reflects $\le$ (by induction on $y$, from $\mathrm{succ}\,m \le \mathrm{succ}\,n \leftrightarrow m \le n$), and $x = (x - y) + y$, so that holds exactly when $j \cdot y + y \le x$, that is, $\mathrm{succ}\,j \cdot y \le x$. If $x < y$, then $x / y = \mathrm{zero}$ by Nat.div_eq_ite. For $k = \mathrm{zero}$ both sides hold again. For $k = \mathrm{succ}\,j$ both fail: $\mathrm{succ}\,j \le \mathrm{zero}$ is impossible, and $\mathrm{succ}\,j \cdot y = j \cdot y + y \ge y > x$.

*Part 2.* If $k = \mathrm{zero}$, both sides are zero, because $n / \mathrm{zero} = \mathrm{zero}$ for every $n$, by the definition of division and [evaluating if-then-else](#lem-ite), and $y \cdot \mathrm{zero} = \mathrm{zero}$. If $y = \mathrm{zero}$, both sides are zero, because $x / \mathrm{zero} = \mathrm{zero}$, $\mathrm{zero} / k = \mathrm{zero}$ by Nat.div_eq_ite, and $\mathrm{zero} \cdot k = \mathrm{zero}$. Otherwise $y$, $k$ and $y \cdot k$ are positive, the last because $y \cdot k$ is a successor. By part 1, a number $t$ satisfies $t \le x / y / k$ exactly when $t \cdot k \le x / y$, which holds exactly when $t \cdot k \cdot y \le x$. Also by part 1, $t \le x / (y \cdot k)$ holds exactly when $t \cdot (y \cdot k) \le x$. Since $t \cdot k \cdot y = t \cdot (y \cdot k)$, the two conditions agree for every $t$. Taking $t$ to be each side in turn, with $t \le t$, shows that each side is at most the other, so they are equal by antisymmetry.

*Part 3.* If $y = \mathrm{zero}$, then $a \cdot y = \mathrm{zero}$, and $n \% \mathrm{zero} = n$ for every $n$, by part 1 of [division with remainder](#lem-divmod), so both sides are $a \cdot x$. Otherwise we use strong induction on $x$. If $x < y$, then $a \cdot x < a \cdot x + a = a \cdot \mathrm{succ}\,x \le a \cdot y$, so by Nat.mod_eq_ite both sides are $a \cdot x$. If $y \le x$, then $a \cdot y \le a \cdot x$, and Nat.mod_eq_ite gives $(a \cdot x) \% (a \cdot y) = (a \cdot x - a \cdot y) \% (a \cdot y)$ and $x \% y = (x - y) \% y$. From $x = (x - y) + y$ we get $a \cdot x - a \cdot y = (a \cdot (x - y) + a \cdot y) - (\mathrm{zero} + a \cdot y) = a \cdot (x - y)$. Since $x - y < x$, the induction hypothesis gives $(a \cdot (x - y)) \% (a \cdot y) = a \cdot ((x - y) \% y)$.

*Part 4.* Lean proves it by induction along the recursion of the {term}`greatest common divisor`. We use strong induction on $x$, for every $y$. If $x = \mathrm{zero}$, then $\gcd\,\mathrm{zero}\,(a \cdot y) = a \cdot y = a \cdot \gcd\,\mathrm{zero}\,y$, by part 1 of the [GCD laws](#lem-gcd). If $x = \mathrm{succ}\,x'$, then $a \cdot x$ is a successor, so part 1 of the GCD laws and part 3 give $\gcd\,(a \cdot x)\,(a \cdot y) = \gcd\,((a \cdot y) \% (a \cdot x))\,(a \cdot x) = \gcd\,(a \cdot (y \% x))\,(a \cdot x)$. Since $y \% x < x$ by part 2 of division with remainder, the induction hypothesis makes this $a \cdot \gcd\,(y \% x)\,x$, which is $a \cdot \gcd\,x\,y$ by part 1 of the GCD laws again.

*Part 5.* By part 2, $(a \cdot x) / (a \cdot y) = (a \cdot x) / a / y$, and $(a \cdot x) / a = x$ by part 4 of division with remainder.

*Part 6.* Lean splits on the form of $b$. By the definition of {term}`integer multiplication`, $\mathtt{ofNat}\,a \cdot \mathtt{ofNat}\,y = \mathtt{ofNat}\,(a \cdot y)$. If $b = \mathtt{ofNat}\,n$, then $\mathtt{ofNat}\,a \cdot b = \mathtt{ofNat}\,(a \cdot n)$, and the definition of {term}`integer division` divides $\mathtt{ofNat}\,m$ by $\mathtt{ofNat}\,j$ as $\mathtt{ofNat}\,(m / j)$, so the claim is part 5. If $b = \mathtt{negSucc}\,n$, then $a \cdot \mathrm{succ}\,n$ is a successor, say $\mathrm{succ}\,m$ with $m = a \cdot n + a'$, and $\mathtt{ofNat}\,a \cdot \mathtt{negSucc}\,n = \mathtt{negOfNat}\,(\mathrm{succ}\,m) = \mathtt{negSucc}\,m$, by the definitions of integer multiplication and {term}`negOfNat <Integer negation>`. If $y = \mathrm{zero}$, both sides are $0$, because integer division of $\mathtt{negSucc}$ by $\mathtt{ofNat}\,\mathrm{zero}$ gives $0$. Otherwise the two sides are $\mathtt{negSucc}\,(m / (a \cdot y))$ and $\mathtt{negSucc}\,(n / y)$, and it remains to show $m / (a \cdot y) = q$ with $q := n / y$. By part 1, $q \cdot y \le n$, so $q \cdot (a \cdot y) = a \cdot (q \cdot y) \le a \cdot n \le m$. Also by part 1, $\mathrm{succ}\,q \cdot y \le n$ fails, since $\mathrm{succ}\,q \le q$ fails. So $\mathrm{succ}\,n \le \mathrm{succ}\,q \cdot y$ by totality, and $\mathrm{succ}\,m = a \cdot \mathrm{succ}\,n \le \mathrm{succ}\,q \cdot (a \cdot y)$, so $\mathrm{succ}\,q \cdot (a \cdot y) \le m$ fails. By part 1, these two facts say that $q \le m / (a \cdot y)$ and that $\mathrm{succ}\,q \le m / (a \cdot y)$ fails, so $m / (a \cdot y) = q$, by totality and antisymmetry. Lean's `Nat.div_eq_of_lt_le` packages this last step.
:::
::::

(lem-normself)=
::::{prf:lemma} Rat.maybeNormalize_eq, Rat.normalize_eq, Rat.mk_eq_normalize, Rat.normalize_zero
:enumerated: false

For every integer $n$ and all natural numbers $d, g$ with $d \ne \mathrm{zero}$:

1. `maybeNormalize n d g` is $\langle n / \mathtt{ofNat}\,g,\ d / g\rangle$, for all proof arguments; so `normalize n d` is $\langle n / \mathtt{ofNat}\,g,\ d / g\rangle$ with $g := \gcd\,(\mathtt{natAbs}\,n)\,d$ (`Rat.normalize_eq`);
2. if $\mathtt{natAbs}\,n$ and $d$ are {term}`coprime <Coprime>`, then $\langle n, d\rangle =$ `normalize n d`, so every $q : \mathbb Q$ is `normalize q.num q.den` (`Rat.normalize_self`);
3. `normalize 0 d` $= 0$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Rewriting uses the [equality laws](#lem-eq). We use that $x / 1 = x$ on both $\mathbb N$ and $\mathbb Z$. On $\mathbb N$, $x / 1 = (1 \cdot x) / 1 = x$, by [arithmetic on ℕ](#thm-narith) and part 4 of [division with remainder](#lem-divmod). On $\mathbb Z$, the definition of {term}`integer division` divides $\mathtt{ofNat}\,m$ by $\mathtt{ofNat}\,1$ as $\mathtt{ofNat}\,(m / 1)$, and $\mathtt{negSucc}\,m$ as $\mathtt{negSucc}\,(m / 1)$.

*Part 1.* By [evaluating if-then-else](#lem-ite) in the definition of {term}`normalization <Rational normalization>`. If $g \ne 1$, `maybeNormalize n d g` is $\langle n / \mathtt{ofNat}\,g,\ d / g\rangle$. (Lean writes `Int.divExact` and `Nat.divExact` there, which are defined as $/$.) If $g = 1$, it is $\langle n, d\rangle$, which has the same numerator and denominator as $\langle n / \mathtt{ofNat}\,1,\ d / 1\rangle$, because $x / 1 = x$. So the two are equal by [Rat.ext](#lem-ratext). `normalize n d` is the case $g := \gcd\,(\mathtt{natAbs}\,n)\,d$.

*Part 2.* By the definition of {term}`coprimality <Coprime>`, $\gcd\,(\mathtt{natAbs}\,n)\,d = 1$, so by part 1 `normalize n d` is $\langle n / \mathtt{ofNat}\,1,\ d / 1\rangle$, which has numerator $n$ and denominator $d$. So it is $\langle n, d\rangle$, by Rat.ext. For $q : \mathbb Q$, $\mathtt{natAbs}\,(q.\mathrm{num})$ and $q.\mathrm{den}$ are coprime by the field `reduced` of the {term}`rational number`.

*Part 3.* $\mathtt{natAbs}\,0 = \mathrm{zero}$ by the definition of the {term}`absolute value <Integer absolute value>`, and $\gcd\,\mathrm{zero}\,d = d$ by part 1 of the [GCD laws](#lem-gcd). So by part 1, `normalize 0 d` is $\langle 0 / \mathtt{ofNat}\,d,\ d / d\rangle$. Here $0 / \mathtt{ofNat}\,d = \mathtt{ofNat}\,(\mathrm{zero} / d) = 0$, by the definition of integer division and $\mathrm{zero} / d = \mathrm{zero}$ ([Nat.div_eq_ite](#lem-modeq), since $\mathrm{zero} < d$), and $d / d = (d \cdot 1) / d = 1$ by division with remainder. So `normalize 0 d` has the numerator and denominator of $0 = \langle 0, 1\rangle$ ({term}`rational numerals`), and equals $0$ by Rat.ext.
:::
::::

(lem-normscale)=
::::{prf:lemma} Rat.normalize_mul_left, Rat.normalize_mul_right, Rat.maybeNormalize_eq_normalize
:enumerated: false

For every integer $n$ and all natural numbers $a, d, g$ with $a \ne \mathrm{zero}$ and $d \ne \mathrm{zero}$:

1. `normalize (ofNat a · n) (a · d)` $=$ `normalize n d`;
2. `normalize (n · ofNat a) (d · a)` $=$ `normalize n d`;
3. if $\mathtt{ofNat}\,g \mid n$ and $g \mid d$, then `maybeNormalize n d g` $=$ `normalize n d`, for all proof arguments.

:::{prf:proof}
:enumerated: false
:class: dropdown

Rewriting uses the [equality laws](#lem-eq), algebra on integers uses [ℤ as a commutative ring](#thm-zring), and algebra on natural numbers uses [arithmetic on ℕ](#thm-narith). We use `ofNat (x · y) = ofNat x · ofNat y`, which is the definition of {term}`integer multiplication`.

*Part 1.* Let $g := \gcd\,(\mathtt{natAbs}\,n)\,d$. Since $\mathtt{natAbs}\,(\mathtt{ofNat}\,a) = a$, part 3 of [division and natAbs on ℤ](#lem-zdiv) gives $\mathtt{natAbs}\,(\mathtt{ofNat}\,a \cdot n) = a \cdot \mathtt{natAbs}\,n$, so the GCD for the left side is $a \cdot g$, by `Nat.gcd_mul_left` (part 4 of the [scaling lemma](#lem-scale)). By [Rat.normalize_eq](#lem-normself), the left side is $\langle (\mathtt{ofNat}\,a \cdot n) / \mathtt{ofNat}\,(a \cdot g),\ (a \cdot d) / (a \cdot g)\rangle$ and the right side is $\langle n / \mathtt{ofNat}\,g,\ d / g\rangle$. The denominators agree by `Nat.mul_div_mul_left` (part 5 of the scaling lemma). The numerators agree by `Int.mul_ediv_mul_of_pos` (part 6), since $\mathtt{ofNat}\,(a \cdot g) = \mathtt{ofNat}\,a \cdot \mathtt{ofNat}\,g$. So the two sides are equal by [Rat.ext](#lem-ratext).

*Part 2.* $n \cdot \mathtt{ofNat}\,a = \mathtt{ofNat}\,a \cdot n$ and $d \cdot a = a \cdot d$, so part 2 is part 1.

*Part 3.* First, $g \ne \mathrm{zero}$: one of the proof arguments says $d / g \ne \mathrm{zero}$, and $d / \mathrm{zero} = \mathrm{zero}$ by the definition of {term}`division <Natural number division>` and [evaluating if-then-else](#lem-ite). By Rat.normalize_eq, `maybeNormalize n d g` is $\langle n / \mathtt{ofNat}\,g,\ d / g\rangle$, a rational number, so by [Rat.mk_eq_normalize](#lem-normself) it is `normalize (n / ofNat g) (d / g)`. By part 2 with $a := g$, that is `normalize ((n / ofNat g) · ofNat g) ((d / g) · g)`. Finally $(n / \mathtt{ofNat}\,g) \cdot \mathtt{ofNat}\,g = n$, by part 1 of division and natAbs on ℤ, and $(d / g) \cdot g = d$, by part 3 of [division with remainder](#lem-divmod).
:::
::::

(lem-normeq)=
::::{prf:lemma} Rat.normalize_eq_iff
:enumerated: false

For all integers $n_1, n_2$ and nonzero natural numbers $d_1, d_2$: `normalize n₁ d₁ = normalize n₂ d₂` if and only if $n_1 \cdot \mathtt{ofNat}\,d_2 = n_2 \cdot \mathtt{ofNat}\,d_1$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Rewriting uses the [equality laws](#lem-eq), algebra on integers uses [ℤ as a commutative ring](#thm-zring), and algebra on natural numbers uses [arithmetic on ℕ](#thm-narith). We use `ofNat (x · y) = ofNat x · ofNat y`, which is the definition of {term}`integer multiplication`.

*From left to right.* Let $g_i := \gcd\,(\mathtt{natAbs}\,n_i)\,d_i$. By [Rat.normalize_eq](#lem-normself), `normalize nᵢ dᵢ` has numerator $N_i := n_i / \mathtt{ofNat}\,g_i$ and denominator $D_i := d_i / g_i$. Equal rationals have equal numerators and denominators, by part 3 of the equality laws, so $N_1 = N_2$ and $D_1 = D_2$. By the [GCD laws](#lem-gcd), $g_i$ divides $\mathtt{natAbs}\,n_i$ and $d_i$, so $n_i = N_i \cdot \mathtt{ofNat}\,g_i$ and $d_i = D_i \cdot g_i$, by parts 2 and 1 of [division and natAbs on ℤ](#lem-zdiv) and part 3 of [division with remainder](#lem-divmod). Then $n_1 \cdot \mathtt{ofNat}\,d_2 = N_1 \cdot \mathtt{ofNat}\,(g_1 \cdot D_2 \cdot g_2) = N_2 \cdot \mathtt{ofNat}\,(g_2 \cdot D_1 \cdot g_1) = n_2 \cdot \mathtt{ofNat}\,d_1$. (Lean does the same computation with `Int.ediv_mul_cancel` and `Int.mul_ediv_assoc`.)

*From right to left.* Both fractions are rescaled to the denominator $d_1 \cdot d_2$, by [Rat.normalize_mul_right and Rat.normalize_mul_left](#lem-normscale):
`normalize n₁ d₁` $=$ `normalize (n₁ · ofNat d₂) (d₁ · d₂)` $=$ `normalize (n₂ · ofNat d₁) (d₁ · d₂)` $=$ `normalize (ofNat d₁ · n₂) (d₁ · d₂)` $=$ `normalize n₂ d₂`. The first step is part 2 of that lemma with $a := d_2$, the second is the hypothesis, and the last is part 1 with $a := d_1$.
:::
::::

(lem-rdef)=
::::{prf:lemma} The operations of $\mathbb Q$ by normalize
:enumerated: false

For all $a, b : \mathbb Q$, with $n$ written for `ofNat n`:

- $a + b =$ `normalize (a.num · b.den + b.num · a.den) (a.den · b.den)`;
- $a - b =$ `normalize (a.num · b.den − b.num · a.den) (a.den · b.den)`;
- $a \cdot b =$ `normalize (a.num · b.num) (a.den · b.den)`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $N$ and $D$ be the numerator and denominator on the right. Algebra on integers and natural numbers uses [ℤ as a commutative ring](#thm-zring) and [arithmetic on ℕ](#thm-narith), with $\mathtt{ofNat}\,(x \cdot y) = \mathtt{ofNat}\,x \cdot \mathtt{ofNat}\,y$. A product of nonzero natural numbers is nonzero, because $x \cdot \mathrm{succ}\,y = x \cdot y + x$ is zero only if $x$ is.

*Addition* (`Rat.add_def`). Let $g := \gcd\,a.\mathrm{den}\,b.\mathrm{den}$. If $g = 1$, then by [evaluating if-then-else](#lem-ite) $a + b = \langle N, D\rangle$, a rational number, so it is `normalize N D` by [Rat.normalize_self](#lem-normself). Otherwise $a + b$ is `maybeNormalize N' D' g₁` with $N' := a.\mathrm{num} \cdot \mathtt{ofNat}\,(b.\mathrm{den}/g) + b.\mathrm{num} \cdot \mathtt{ofNat}\,(a.\mathrm{den}/g)$, $D' := (a.\mathrm{den}/g) \cdot b.\mathrm{den}$ and $g_1 := \gcd\,(\mathtt{natAbs}\,N')\,g$. By the [GCD laws](#lem-gcd), $g_1$ divides $\mathtt{natAbs}\,N'$ and $g$, and $g$ divides $b.\mathrm{den}$, which divides $D'$. So $g_1 \mid D'$, and $\mathtt{ofNat}\,g_1 \mid N'$ by part 2 of [division and natAbs on ℤ](#lem-zdiv). Then `maybeNormalize N' D' g₁` $=$ `normalize N' D'` by [Rat.maybeNormalize_eq_normalize](#lem-normscale), and that is `normalize (N' · ofNat g) (D' · g)` by Rat.normalize_mul_right, since $g \ne \mathrm{zero}$ (the GCD laws, as $a.\mathrm{den} \ne \mathrm{zero}$). Finally $N' \cdot \mathtt{ofNat}\,g = N$ and $D' \cdot g = D$, because $(a.\mathrm{den}/g) \cdot g = a.\mathrm{den}$ and $(b.\mathrm{den}/g) \cdot g = b.\mathrm{den}$, by part 3 of [division with remainder](#lem-divmod).

*Subtraction* (`Rat.sub_def`) is the same, with $-$ in place of $+$ in the numerators.

*Multiplication* (`Rat.mul_def`). With $g_1 := \gcd\,(\mathtt{natAbs}\,a.\mathrm{num})\,b.\mathrm{den}$ and $g_2 := \gcd\,(\mathtt{natAbs}\,b.\mathrm{num})\,a.\mathrm{den}$, the product $a \cdot b$ is the rational number $\langle (a.\mathrm{num} / \mathtt{ofNat}\,g_1) \cdot (b.\mathrm{num} / \mathtt{ofNat}\,g_2),\ (a.\mathrm{den} / g_2) \cdot (b.\mathrm{den} / g_1)\rangle$, by the definition of {term}`rational multiplication`. So it is `normalize` of this numerator and denominator, by Rat.mk_eq_normalize. Both $g_1$ and $g_2$ are nonzero by the GCD laws, so Rat.normalize_mul_right with $a := g_1 \cdot g_2$ multiplies the numerator by $\mathtt{ofNat}\,(g_1 \cdot g_2)$ and the denominator by $g_1 \cdot g_2$. After rearranging, the numerator is $((a.\mathrm{num} / \mathtt{ofNat}\,g_1) \cdot \mathtt{ofNat}\,g_1) \cdot ((b.\mathrm{num} / \mathtt{ofNat}\,g_2) \cdot \mathtt{ofNat}\,g_2) = N$, by the GCD laws and parts 2 and 1 of division and natAbs on ℤ. The denominator is $((a.\mathrm{den} / g_2) \cdot g_2) \cdot ((b.\mathrm{den} / g_1) \cdot g_1) = D$, by part 3 of division with remainder.
:::
::::

(lem-rblt)=
::::{prf:lemma} Rat.blt compares cross products
:enumerated: false

For all $a, b, q : \mathbb Q$, integers $n$ and nonzero natural numbers $d$:

1. `Rat.blt a b = true` if and only if $a.\mathrm{num} \cdot b.\mathrm{den} < b.\mathrm{num} \cdot a.\mathrm{den}$ (`Rat.lt_iff`);
2. $a \le b$ if and only if $0 \le (b - a).\mathrm{num}$;
3. $0 \le (\mathtt{normalize}\ n\ d).\mathrm{num}$ if and only if $0 \le n$;
4. $0 \le q$ if and only if $0 \le q.\mathrm{num}$ (`Rat.num_nonneg`).

By parts 2 and 4, $a \le b$ if and only if $0 \le b - a$, which is `Rat.le_iff_sub_nonneg`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Order facts on integers are from the [order on ℤ](#thm-zord), algebra from [ℤ as a commutative ring](#thm-zring), and rewriting uses the [equality laws](#lem-eq). Denominators are written as integers. We use three sign rules, for an integer $x$ and a natural number $d \ne \mathrm{zero}$: $x < 0$ implies $x \cdot d < 0$, $0 \le x$ implies $0 \le x \cdot d$, and $0 < x$ implies $0 < x \cdot d$. They follow from $0 < d$ and "$0 < a$ and $0 < b$ imply $0 < a \cdot b$" in the order on ℤ, applied to $x$ or to $-x$, with $(-x) \cdot d = -(x \cdot d)$.

*Part 1.* By [evaluating if-then-else](#lem-ite) in each branch of the definition of {term}`Rat.blt <Rational Boolean order>`, using that `decide p = true` exactly when $p$ holds (the definition of a {term}`decidable proposition <Decidable proposition>`), and that `x && y = true` exactly when both are `true`:

- If $a.\mathrm{num} < 0 \le b.\mathrm{num}$, the result is `true`, and $a.\mathrm{num} \cdot b.\mathrm{den} < 0 \le b.\mathrm{num} \cdot a.\mathrm{den}$ by the sign rules.
- If $a.\mathrm{num} = 0$, the result decides $0 < b.\mathrm{num}$, and $0 = 0 \cdot b.\mathrm{den} < b.\mathrm{num} \cdot a.\mathrm{den}$ holds exactly when $0 < b.\mathrm{num}$, by the sign rules and totality.
- If $0 < a.\mathrm{num}$ and $b.\mathrm{num} \le 0$, the result is `false`, and $b.\mathrm{num} \cdot a.\mathrm{den} \le 0 < a.\mathrm{num} \cdot b.\mathrm{den}$, so the inequality fails.
- Otherwise the result decides $a.\mathrm{num} \cdot b.\mathrm{den} < b.\mathrm{num} \cdot a.\mathrm{den}$ directly.

*Part 3.* `normalize n d` has numerator $n / \mathtt{ofNat}\,g$ with $g := \gcd\,(\mathtt{natAbs}\,n)\,d \ne \mathrm{zero}$, in both cases of `maybeNormalize`, and $n = (n / \mathtt{ofNat}\,g) \cdot g$ by [division and natAbs on ℤ](#lem-zdiv). By totality, $0 \le n / g$ or $n / g < 0$, and the sign rules give $0 \le n$ in the first case and $n < 0$, so $\lnot(0 \le n)$, in the second.

*Part 2.* By the definition of the {term}`order <Rational order>`, $a \le b$ is `Rat.blt b a = false`, which holds exactly when `Rat.blt b a ≠ true`. By part 1, that is $\lnot(b.\mathrm{num} \cdot a.\mathrm{den} < a.\mathrm{num} \cdot b.\mathrm{den})$, which is $a.\mathrm{num} \cdot b.\mathrm{den} \le b.\mathrm{num} \cdot a.\mathrm{den}$ by totality and the description of $<$, and so $0 \le b.\mathrm{num} \cdot a.\mathrm{den} - a.\mathrm{num} \cdot b.\mathrm{den}$, adding $-(a.\mathrm{num} \cdot b.\mathrm{den})$ to both sides. By [the operations of ℚ by normalize](#lem-rdef), $b - a$ is `normalize` of that difference, so part 3 finishes the proof.

*Part 4.* By the definition of the order, $0 \le q$ is `Rat.blt q 0 = false`, and $0.\mathrm{num} = 0$ ({term}`rational numerals`). Evaluating the branches of Rat.blt with $b := 0$: if $q.\mathrm{num} < 0$, the first branch applies, since $0 \le 0$, and gives `true`; if $q.\mathrm{num} = 0$, the second gives `decide (0 < 0) = false`; and if $0 < q.\mathrm{num}$, the third applies, since $0 \le 0$, and gives `false`. So `Rat.blt q 0 = false` holds exactly when $\lnot(q.\mathrm{num} < 0)$, which is $0 \le q.\mathrm{num}$ by totality and the description of $<$.
:::
::::

(thm-qring)=
::::{prf:theorem} $\mathbb Q$ is a commutative ring
:enumerated: false

For all $a, b, c, q : \mathbb Q$, integers $x, y$ and $n : \mathbb N$: $+$ and $\cdot$ are associative and commutative, $a + 0 = 0 + a = a$, $-a + a = 0$, $a - b = a + -b$, $a \cdot 1 = 1 \cdot a = a$, $a \cdot 0 = 0 \cdot a = 0$, $\cdot$ distributes over $+$ on both sides, $\mathtt{ofInt}\,(x + y) = \mathtt{ofInt}\,x + \mathtt{ofInt}\,y$, $\mathtt{ofInt}\,(-x) = -\mathtt{ofInt}\,x$, $\mathtt{ofInt}\,1 = 1$, $q^{\mathrm{zero}} = 1$ and $q^{\mathrm{succ}\,n} = q^n \cdot q$.

:::{prf:proof}
:enumerated: false
:class: dropdown

We write $[n, d]$ for `normalize n d`. Rewriting uses the [equality laws](#lem-eq), and algebra on integers uses [ℤ as a commutative ring](#thm-zring).

*Every rational is $[q.\mathrm{num}, q.\mathrm{den}]$,* by [Rat.normalize_self](#lem-normself), since $q$ is in lowest terms. If also $q = [n, d]$, then $q.\mathrm{num} \cdot d = n \cdot q.\mathrm{den}$, by [Rat.normalize_eq_iff](#lem-normeq).

*The operations on representatives.* If $q = [n, d]$ and $r = [m, e]$, then $q + r = [n e + m d, d e]$. Indeed, $q + r = [q.\mathrm{num} \cdot r.\mathrm{den} + r.\mathrm{num} \cdot q.\mathrm{den},\ q.\mathrm{den} \cdot r.\mathrm{den}]$ by [the operations of ℚ by normalize](#lem-rdef), and the cross products of the two fractions agree once $q.\mathrm{num} \cdot d = n \cdot q.\mathrm{den}$ and $r.\mathrm{num} \cdot e = m \cdot r.\mathrm{den}$ are used, so Rat.normalize_eq_iff gives the claim. In the same way $q \cdot r = [n m, d e]$, $q - r = [n e - m d, d e]$, and $-q = [-n, d]$, since $-q = \langle -q.\mathrm{num}, q.\mathrm{den}\rangle$.

*The ring laws.* Write $a = [a.\mathrm{num}, a.\mathrm{den}]$ and so on. Each side of each law is then $[N, D]$ for integer expressions $N$ and $D$ computed by the rules above, and by Rat.normalize_eq_iff the law holds once the two cross products $N \cdot D' = N' \cdot D$ agree, which is an identity in ℤ. For example, $(a + b) + c$ and $a + (b + c)$ are both $[a_n b_d c_d + b_n a_d c_d + c_n a_d b_d,\ a_d b_d c_d]$, with $a_n := a.\mathrm{num}$ and $a_d := a.\mathrm{den}$. For $-a + a = 0$: $-a + a = [(-a_n) a_d + a_n a_d, a_d a_d] = [0, a_d a_d] = [0, 1] = 0$, since $(-a_n) a_d = -(a_n a_d)$ by the [negation laws](#lem-negofnat) and $0 \cdot 1 = 0 \cdot (a_d a_d)$. The laws with $0 = [0, 1]$ and $1 = [1, 1]$ are the same, and $a - b = a + -b$ holds because both are $[a_n b_d - b_n a_d, a_d b_d]$.

*ofInt.* $\mathtt{ofInt}\,x = \langle x, 1\rangle = [x, 1]$, by Rat.mk_eq_normalize, so $\mathtt{ofInt}\,x + \mathtt{ofInt}\,y = [x \cdot 1 + y \cdot 1, 1 \cdot 1] = [x + y, 1] = \mathtt{ofInt}\,(x + y)$. $-\mathtt{ofInt}\,x = \langle -x, 1\rangle = \mathtt{ofInt}\,(-x)$, and $\mathtt{ofInt}\,1 = 1$ by the definition of the {term}`numerals <Rational numerals>`.

*Powers.* $q^{\mathrm{zero}} = \langle q_n^{\mathrm{zero}}, q_d^{\mathrm{zero}}\rangle$ has numerator $1$ by [powers on ℤ](#lem-zpow) and denominator $1$ by the definition of {term}`powers on ℕ <Natural number power>`, so it is $1$ by [Rat.ext](#lem-ratext). $q^{\mathrm{succ}\,n} = \langle q_n^n \cdot q_n,\ q_d^n \cdot q_d\rangle$ by powers on ℤ, and $q^n \cdot q = [q_n^n \cdot q_n,\ q_d^n \cdot q_d]$ by the operations of ℚ by normalize, which is the same rational by Rat.mk_eq_normalize, because $q^{\mathrm{succ}\,n}$ is in lowest terms.
:::
::::

(thm-qfield)=
::::{prf:theorem} $\mathbb Q$ is a field
:enumerated: false

For all $a, b, q : \mathbb Q$: $0 \ne 1$, $a \ne 0$ implies $a \cdot a^{-1} = 1$, $0^{-1} = 0$, $a / b = a \cdot b^{-1}$, and $q = \mathtt{ofInt}\,(q.\mathrm{num}) / \mathtt{natCast}\,(q.\mathrm{den})$.

:::{prf:proof}
:enumerated: false
:class: dropdown

We write $[n, d]$ for `normalize n d`. Rewriting uses the [equality laws](#lem-eq), order facts on integers are from the [order on ℤ](#thm-zord), and algebra on integers uses [ℤ as a commutative ring](#thm-zring). Lean writes several of the fractions below as `n /. d` (`Rat.divInt`). For a positive denominator $\mathtt{ofNat}\,d$, `n /. ofNat d` is $[n, d]$, so we use `normalize` throughout.

*$0 \ne 1$.* Mathlib's `Rat.zero_ne_one` writes $1$ as `1 /. 1` and uses `Rat.divInt_ne_zero`: a fraction with nonzero denominator is $0$ only if its numerator is. Here $1 = \langle 1, 1\rangle = [1, 1]$ by [Rat.mk_eq_normalize](#lem-normself), since $\gcd\,(\mathtt{natAbs}\,1)\,1 = 1$ by the [GCD laws](#lem-gcd), and $0 = [0, 1]$ by [Rat.normalize_zero](#lem-normself). If $[1, 1] = [0, 1]$, then $1 \cdot 1 = 0 \cdot 1$ by [Rat.normalize_eq_iff](#lem-normeq), so $1 = 0$ in ℤ, which the order on ℤ rules out. So $0 \ne 1$.

*$0^{-1} = 0$* (`Rat.inv_zero`). The numerator of $0$ is $0$, and neither $0 < 0$ nor $0 < 0$ holds, so the definition of the {term}`inverse <Rational inverse>` returns $0$, by [evaluating if-then-else](#lem-ite).

*$a \cdot a^{-1} = 1$* (`Rat.mul_inv_cancel`). Lean writes $a$ as the fraction `a.num /. a.den` and uses three facts: $a.\mathrm{num} \ne 0$, the inverse of a fraction is the flipped fraction (`Rat.inv_divInt`, from `Rat.inv_def`, which splits on the sign of the numerator), and the product of the two fractions is a fraction $x / x$, which is $1$ (`Rat.divInt_mul_divInt` and `Rat.divInt_self'`). We prove the three facts in turn. First, $a.\mathrm{num} \ne 0$: otherwise $a = [0, a.\mathrm{den}] = 0$, by [Rat.normalize_self and Rat.normalize_zero](#lem-normself). So $a.\mathrm{num} < 0$ or $0 < a.\mathrm{num}$, by totality. Let $m := \mathtt{natAbs}\,(a.\mathrm{num})$. If $a.\mathrm{num} < 0$, then $a.\mathrm{num}$ is `negSucc k` (since $0 \le \mathtt{ofNat}\,k$), so $a.\mathrm{num} = -\mathtt{ofNat}\,m$, and $a^{-1} = \langle -\mathtt{ofNat}\,a.\mathrm{den}, m\rangle$, by evaluating if-then-else. By [the operations of ℚ by normalize](#lem-rdef), $a \cdot a^{-1} = [(-\mathtt{ofNat}\,m) \cdot (-\mathtt{ofNat}\,a.\mathrm{den}),\ a.\mathrm{den} \cdot m] = [\mathtt{ofNat}\,(a.\mathrm{den} \cdot m),\ a.\mathrm{den} \cdot m]$. That is $[1, 1]$ by Rat.normalize_eq_iff, since $\mathtt{ofNat}\,(a.\mathrm{den} \cdot m) \cdot 1 = 1 \cdot \mathtt{ofNat}\,(a.\mathrm{den} \cdot m)$, and $[1, 1] = 1$ as above. If $0 < a.\mathrm{num}$, the same computation works with $a.\mathrm{num} = \mathtt{ofNat}\,m$ and $a^{-1} = \langle \mathtt{ofNat}\,a.\mathrm{den}, m\rangle$.

*$a / b = a \cdot b^{-1}$* is the definition of {term}`division <Rational division>` (`Rat.div_def`).

*$q = \mathtt{ofInt}\,(q.\mathrm{num}) / \mathtt{natCast}\,(q.\mathrm{den})$.* Mathlib's `Rat.num_div_den` rewrites $\mathtt{natCast}\,(q.\mathrm{den})$ as $\mathtt{ofInt}\,(\mathtt{ofNat}\,q.\mathrm{den})$ (`Int.cast_natCast`). It then uses `Rat.divInt_eq_div`, which says that $\mathtt{ofInt}\,x / \mathtt{ofInt}\,y$ is the fraction `x /. y`, and `Rat.num_divInt_den`, which says that `q.num /. q.den` is $q$. Here $\mathtt{natCast}\,(q.\mathrm{den}) = \mathtt{ofInt}\,(\mathtt{ofNat}\,q.\mathrm{den}) = \langle \mathtt{ofNat}\,q.\mathrm{den}, 1\rangle$ by the definition of the {term}`numerals <Rational numerals>`, and $0 < \mathtt{ofNat}\,q.\mathrm{den}$ because $q.\mathrm{den} \ne \mathrm{zero}$. So its inverse is $\langle 1, q.\mathrm{den}\rangle$, by evaluating if-then-else. By the definition of division and the operations of ℚ by normalize, $\mathtt{ofInt}\,(q.\mathrm{num}) / \mathtt{natCast}\,(q.\mathrm{den}) = \langle q.\mathrm{num}, 1\rangle \cdot \langle 1, q.\mathrm{den}\rangle = [q.\mathrm{num} \cdot 1,\ 1 \cdot q.\mathrm{den}]$. That is $[q.\mathrm{num}, q.\mathrm{den}]$, by ℤ as a commutative ring and [arithmetic on ℕ](#thm-narith), and $[q.\mathrm{num}, q.\mathrm{den}] = q$ by Rat.normalize_self.
:::
::::

(thm-qord)=
::::{prf:theorem} Order on $\mathbb Q$
:enumerated: false

For all $a, b, c : \mathbb Q$: $\le$ is reflexive, transitive, antisymmetric and total, $a < b \leftrightarrow a \le b \land \lnot(b \le a)$, $c + a \le c + b \leftrightarrow a \le b$, $0 \le 1$, and $0 \le a$ and $0 \le b$ imply $0 \le a \cdot b$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Write $a_n := a.\mathrm{num}$ and $a_d := \mathtt{ofNat}\,(a.\mathrm{den})$. Order facts on integers are from the [order on ℤ](#thm-zord), algebra on integers from [ℤ as a commutative ring](#thm-zring), algebra on rationals from [ℚ as a commutative ring](#thm-qring), and rewriting uses the [equality laws](#lem-eq). Lean's core library proves the order laws by comparing with $0$: by [Rat.blt compares cross products](#lem-rblt), $a \le b$ holds exactly when $0 \le b - a$ (`Rat.le_iff_sub_nonneg`), and $0 \le q$ holds exactly when $0 \le q.\mathrm{num}$ (`Rat.num_nonneg`). Sums and products of nonnegative integers are nonnegative, by the order on ℤ: if $0 \le x$ and $0 \le y$, then $x \le x + y$ by translation, and $x \cdot y$ is $0$ when $x$ or $y$ is $0$, and positive otherwise.

Three facts about nonnegative rationals come first.

- `Rat.add_nonneg`: if $0 \le a$ and $0 \le b$, then $0 \le a + b$. By [the operations of ℚ by normalize](#lem-rdef), $a + b$ is `normalize (aₙ · b_d + bₙ · a_d) (a.den · b.den)`, whose numerator is nonnegative exactly when $0 \le a_n b_d + b_n a_d$, by part 3 of Rat.blt compares cross products. That holds, since $0 \le a_n$, $0 \le b_n$, and denominators are nonnegative.
- `Rat.nonneg_total`: $0 \le a$ or $0 \le -a$. By the definition of {term}`rational negation`, $(-a).\mathrm{num} = -a_n$, and $0 \le a_n$ or $a_n \le 0$ by totality. In the second case $0 \le -a_n$, adding $-a_n$ to both sides.
- `Rat.nonneg_antisymm`: if $0 \le a$ and $0 \le -a$, then $a = 0$. Then $0 \le a_n$ and $0 \le -a_n$, so $a_n \le 0$, and $a_n = 0$ by antisymmetry in ℤ. So $a = [0, a.\mathrm{den}] = 0$, where $[n, d]$ is `normalize n d`, by [Rat.normalize_self and Rat.normalize_zero](#lem-normself) (Lean's `Rat.num_eq_zero`).

*Reflexive* (`Rat.le_refl`): by the operations of ℚ by normalize, $a - a = [a_n a_d - a_n a_d,\ a.\mathrm{den} \cdot a.\mathrm{den}] = [0, a.\mathrm{den} \cdot a.\mathrm{den}]$, whose numerator is nonnegative by part 3 of Rat.blt compares cross products, so $a \le a$ by part 2. *Transitive* (`Rat.le_trans`): from $0 \le b - a$ and $0 \le c - b$, Rat.add_nonneg gives $0 \le (c - b) + (b - a)$, which is $c - a$. *Antisymmetric* (`Rat.le_antisymm`): from $0 \le b - a$ and $0 \le a - b = -(b - a)$, Rat.nonneg_antisymm gives $b - a = 0$, so $b = (b - a) + a = a$. *Total* (`Rat.le_total`): Rat.nonneg_total, applied to $b - a$, gives $0 \le b - a$, so $a \le b$, or $0 \le -(b - a) = a - b$, so $b \le a$.

*The strict order.* Mathlib's `Rat.lt_iff_le_not_ge` is the field `lt_iff` of Lean's `LawfulOrderLT` instance for `Rat`. That field uses `Rat.not_le`: $b \le a$ is `Rat.blt a b = false` and $a < b$ is `Rat.blt a b = true`, by the definition of the {term}`order <Rational order>`, and a {term}`Boolean` that is not `false` is `true`, by the recursor of `Bool`. So $\lnot(b \le a)$ holds exactly when $a < b$. And $\lnot(b \le a)$ implies $a \le b$, by totality. So $a < b$ holds exactly when $a \le b$ and $\lnot(b \le a)$.

*Translation* (`Rat.add_le_add_left`). By Rat.le_iff_sub_nonneg, $c + a \le c + b$ holds exactly when $0 \le (c + b) - (c + a)$, and $(c + b) - (c + a) = b - a$, so it holds exactly when $a \le b$.

*$0 \le 1$.* Mathlib proves it by `decide`, which evaluates `Rat.blt 1 0`. By [evaluating if-then-else](#lem-ite) in the definition of {term}`Rat.blt <Rational Boolean order>`, with $1.\mathrm{num} = 1$ and $0.\mathrm{num} = 0$ ({term}`rational numerals`): $1 < 0$ fails and $1 = 0$ fails, and $0 < 1$ and $0 \le 0$ hold, so the third branch gives `false`. So `Rat.blt 1 0 = false`, which is $0 \le 1$.

*Products* (`Rat.mul_nonneg`). Let $0 \le a$ and $0 \le b$, so $0 \le a_n$ and $0 \le b_n$. By the operations of ℚ by normalize, $a \cdot b$ is `normalize (aₙ · bₙ) (a.den · b.den)`, whose numerator is nonnegative exactly when $0 \le a_n b_n$, by part 3 of Rat.blt compares cross products. That holds, so $0 \le a \cdot b$ by `Rat.num_nonneg`. (Lean writes $a$ and $b$ as fractions with `Rat.numDenCasesOn'` and multiplies them with `Rat.divInt_mul_divInt`, which is the same computation.)
:::
::::

(lem-qfloorle)=
::::{prf:lemma} Rat.floor_def, Rat.floor_intCast, Rat.intCast_le_intCast, Rat.floor_le, Rat.floor_monotone
:enumerated: false

For all $q, r : \mathbb Q$ and integers $x, y$:

1. `Rat.floor q` $= q.\mathrm{num} / \mathtt{ofNat}\,q.\mathrm{den}$;
2. `Rat.floor (ofInt x)` $= x$;
3. $\mathtt{ofInt}\,x \le \mathtt{ofInt}\,y$ if and only if $x \le y$;
4. $\mathtt{ofInt}\,(\mathtt{Rat.floor}\ q) \le q$;
5. if $q \le r$, then `Rat.floor q` $\le$ `Rat.floor r`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Rewriting uses the [equality laws](#lem-eq), algebra uses [ℤ as a commutative ring](#thm-zring) and [arithmetic on ℕ](#thm-narith), and order facts on integers come from the [order on ℤ](#thm-zord). Write $q_n := q.\mathrm{num}$ and $q_d := \mathtt{ofNat}\,q.\mathrm{den}$, which is positive since $q.\mathrm{den} \ne \mathrm{zero}$, and likewise for $r$. By part 1 of [Rat.blt compares cross products](#lem-rblt), with totality and the description of $<$, $q \le r$ holds exactly when $q_n r_d \le r_n q_d$ (`Rat.le_iff`). In ℤ, multiplying by a positive integer keeps $<$ and $\le$, and cancelling a positive factor keeps them too, because $0 < c$ and $0 < y - x$ give $0 < (y - x) \cdot c$.

*Part 1.* If $q.\mathrm{den} = 1$, the {term}`rational floor` is $q_n$ by [evaluating if-then-else](#lem-ite), and $q_n / \mathtt{ofNat}\,1 = q_n$, by the definition of {term}`integer division` and $m / 1 = m$ ([division with remainder](#lem-divmod), with $1 \cdot m = m$). Otherwise the rational floor is $q_n / q_d$ by evaluating if-then-else.

*Part 2.* $\mathtt{ofInt}\,x = \langle x, 1\rangle$ ({term}`rational numerals`), so by part 1, `Rat.floor (ofInt x)` $= x / \mathtt{ofNat}\,1 = x$.

*Part 3.* By Rat.le_iff, $\mathtt{ofInt}\,x \le \mathtt{ofInt}\,y$ says $x \cdot 1 \le y \cdot 1$.

*Part 4.* By part 1 and Rat.le_iff, $\mathtt{ofInt}\,(q_n / q_d) \le q$ says $(q_n / q_d) \cdot q_d \le q_n \cdot 1$, which is part 3 of [Int.ediv_mul_le](#lem-zdivle), since $q_d \ne 0$.

*Part 5.* Let $q \le r$, so $q_n r_d \le r_n q_d$, and let $t := r_n / r_d$. By part 1 and part 4 of [Int.ediv_le_iff_le_mul](#lem-zdivle), $\mathtt{Rat.floor}\ q \le t$ holds exactly when $q_n < t\,q_d + q_d$. Multiplying by $r_d$, it suffices that $q_n r_d < (t\,q_d + q_d)\,r_d$. Since $q_n r_d \le r_n q_d$, it suffices that $r_n q_d < (t\,r_d + r_d)\,q_d$, and cancelling $q_d$, that $r_n < t\,r_d + r_d$. That is part 4 of Int.ediv_le_iff_le_mul again, applied to $t \le t$. (Lean quotes this last fact as `Int.lt_ediv_mul`.) By part 1, $t$ is `Rat.floor r`.
:::
::::

(lem-qfloor)=
::::{prf:lemma} Rat.le_floor_iff
:enumerated: false

For every integer $z$ and every $q : \mathbb Q$, $z \le$ `Rat.floor q` if and only if $\mathtt{ofInt}\,z \le q$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Rewriting uses the [equality laws](#lem-eq), and the facts about the floor are those of [Rat.floor_le and Rat.floor_monotone](#lem-qfloorle).

If $z \le$ `Rat.floor q`, then $\mathtt{ofInt}\,z \le \mathtt{ofInt}\,(\mathtt{Rat.floor}\ q)$ by `Rat.intCast_le_intCast`, and $\mathtt{ofInt}\,(\mathtt{Rat.floor}\ q) \le q$ by `Rat.floor_le`, so $\mathtt{ofInt}\,z \le q$, by transitivity in the [order on ℚ](#thm-qord).

Conversely, if $\mathtt{ofInt}\,z \le q$, then `Rat.floor (ofInt z)` $\le$ `Rat.floor q` by `Rat.floor_monotone`, and `Rat.floor (ofInt z)` $= z$ by `Rat.floor_intCast`.
:::
::::

