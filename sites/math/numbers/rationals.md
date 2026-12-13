---
title: "ℚ: Rat (Lean core)"
---

A rational number in Lean is a fraction in lowest terms: an integer numerator, a nonzero natural denominator, and a proof that the two share no factor. Every operation computes a numerator and a denominator and then reduces the fraction, so the proofs about $\mathbb Q$ rest on one fact, [Rat.normalize_eq_iff](#lem-normeq): two fractions reduce to the same rational exactly when their cross products agree.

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

The result is a valid rational by [powers and coprimality](#lem-powcop): $d^n \ne \mathrm{zero}$, and $\mathtt{natAbs}\,(n^k) = (\mathtt{natAbs}\,n)^k$ is coprime to $d^k$.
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

For equality, the decision is correct by [Rat.ext](#lem-ratext) when both fields agree, and by part 3 of the [equality laws](#lem-eq) when one of them differs, since equal rationals have equal fields.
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

(lem-normeq)=
::::{prf:lemma} Rat.normalize_eq_iff
:enumerated: false

For all integers $n_1, n_2, n$ and nonzero natural numbers $d_1, d_2, d$: `normalize n₁ d₁ = normalize n₂ d₂` if and only if $n_1 \cdot \mathtt{ofNat}\,d_2 = n_2 \cdot \mathtt{ofNat}\,d_1$. If $\mathtt{natAbs}\,n$ and $d$ are {term}`coprime <Coprime>`, then `normalize n d` is $\langle n, d\rangle$, the rational with numerator $n$ and denominator $d$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Rewriting uses the [equality laws](#lem-eq), algebra on integers uses [ℤ as a commutative ring](#thm-zring), and algebra on natural numbers uses [arithmetic on ℕ](#thm-narith). We use `ofNat (x · y) = ofNat x · ofNat y`, which is the definition of {term}`integer multiplication`.

*The second claim.* If $\gcd\,(\mathtt{natAbs}\,n)\,d = 1$, then `maybeNormalize` returns $\langle n, d\rangle$, by [evaluating if-then-else](#lem-ite).

*The fractions.* Let $g_i := \gcd\,(\mathtt{natAbs}\,n_i)\,d_i$, which is not zero since $d_i \ne \mathrm{zero}$ ([GCD laws](#lem-gcd)). In both cases of `maybeNormalize`, `normalize nᵢ dᵢ` has numerator $N_i := n_i / \mathtt{ofNat}\,g_i$ and denominator $D_i := d_i / g_i$: when $g_i = 1$, $n_i / 1 = n_i$ and $d_i / 1 = d_i$, by [division and natAbs on ℤ](#lem-zdiv) and [division with remainder](#lem-divmod). Since $g_i$ divides $\mathtt{natAbs}\,n_i$ and $d_i$, we get $n_i = N_i \cdot \mathtt{ofNat}\,g_i$ and $d_i = D_i \cdot g_i$, by the same two lemmas. And $\mathtt{natAbs}\,N_i$ and $D_i$ are coprime, because `normalize nᵢ dᵢ` is a rational number.

*From left to right.* Equal rationals have equal numerators and denominators, by part 3 of the equality laws, so $N_1 = N_2$ and $D_1 = D_2$. Then $n_1 \cdot \mathtt{ofNat}\,d_2 = N_1 \cdot \mathtt{ofNat}\,(g_1 \cdot D_2 \cdot g_2) = N_2 \cdot \mathtt{ofNat}\,(g_2 \cdot D_1 \cdot g_1) = n_2 \cdot \mathtt{ofNat}\,d_1$.

*From right to left.* From $n_1 \cdot \mathtt{ofNat}\,d_2 = n_2 \cdot \mathtt{ofNat}\,d_1$ we get $N_1 \cdot \mathtt{ofNat}\,(D_2 \cdot G) = N_2 \cdot \mathtt{ofNat}\,(D_1 \cdot G)$ with $G := g_1 \cdot g_2$, which is not zero: a product $x \cdot \mathrm{succ}\,y = x \cdot y + x$ is zero only if $x$ is. Taking `natAbs` (division and natAbs on ℤ) gives $\mathtt{natAbs}\,N_1 \cdot D_2 \cdot G = \mathtt{natAbs}\,N_2 \cdot D_1 \cdot G$, and cancelling $G$ by part 4 of division with remainder gives $\mathtt{natAbs}\,N_1 \cdot D_2 = \mathtt{natAbs}\,N_2 \cdot D_1$. So $D_1$ divides $\mathtt{natAbs}\,N_1 \cdot D_2$ and is coprime to $\mathtt{natAbs}\,N_1$ (the symmetry in the GCD laws), hence $D_1 \mid D_2$ by [coprimality](#lem-gcdfacts). In the same way $D_2 \mid D_1$. Writing $D_2 = D_1 \cdot u$ and $D_1 = D_2 \cdot v$, we get $D_1 \cdot 1 = D_1 \cdot (u \cdot v)$, so $u \cdot v = 1$ by part 4 of division with remainder, and then $u = 1$, since $u = \mathrm{zero}$ would give $\mathrm{zero} = 1$ and $u = \mathrm{succ}\,(\mathrm{succ}\,w)$ would make $u \cdot v$ a successor of a successor or zero ([succ is injective](#lem-natinj)). So $D_1 = D_2 =: D$.

Then $N_1 \cdot \mathtt{ofNat}\,k = N_2 \cdot \mathtt{ofNat}\,k$ with $k := D \cdot G \ne \mathrm{zero}$, so $(N_1 - N_2) \cdot \mathtt{ofNat}\,k = 0$, and $\mathtt{natAbs}\,(N_1 - N_2) \cdot k = \mathrm{zero}$. Since $k$ is a successor, $\mathtt{natAbs}\,(N_1 - N_2) = \mathrm{zero}$, so $N_1 - N_2 = 0$ by division and natAbs on ℤ, and $N_1 = N_2$. The two rationals have the same numerator and denominator, so they are equal by [Rat.ext](#lem-ratext).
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

Let $N$ and $D$ be the numerator and denominator on the right. Each operation returns a rational number, which is in lowest terms, so it is `normalize` of its own numerator and denominator by [Rat.normalize_eq_iff](#lem-normeq). By Rat.normalize_eq_iff again, it then suffices to check one equation between cross products of integers. Algebra on integers and natural numbers uses [ℤ as a commutative ring](#thm-zring) and [arithmetic on ℕ](#thm-narith), with $\mathtt{ofNat}\,(x \cdot y) = \mathtt{ofNat}\,x \cdot \mathtt{ofNat}\,y$.

*Addition.* Let $g := \gcd\,a.\mathrm{den}\,b.\mathrm{den}$, which divides both denominators by the [GCD laws](#lem-gcd). If $g = 1$, then by [evaluating if-then-else](#lem-ite) $a + b = \langle N, D\rangle$, and there is nothing to check. Otherwise $a + b$ is `maybeNormalize N' D' g₁` with $N' := a.\mathrm{num} \cdot (b.\mathrm{den}/g) + b.\mathrm{num} \cdot (a.\mathrm{den}/g)$ and $D' := (a.\mathrm{den}/g) \cdot b.\mathrm{den}$, and $g_1 := \gcd\,(\mathtt{natAbs}\,N')\,g$. Its numerator and denominator are $N'/g_1$ and $D'/g_1$, in both cases of `maybeNormalize`, by [division and natAbs on ℤ](#lem-zdiv). By part 1 of division and natAbs on ℤ, $(x/g) \cdot g = x$ when $g \mid x$, so $N' \cdot g = N$ and $D' \cdot g = D$. Also $g_1$ divides $N'$ and $g$, and $g$ divides $D'$ (it divides $b.\mathrm{den}$), so $N' = A \cdot g_1$ and $D' = B \cdot g_1$ for some $A$ and $B$. Then the cross products agree: $(N'/g_1) \cdot D = A \cdot B \cdot g_1 \cdot g = N \cdot (D'/g_1)$.

*Subtraction* is the same, with $-$ in place of $+$ in the numerators.

*Multiplication.* With $g_1 := \gcd\,(\mathtt{natAbs}\,a.\mathrm{num})\,b.\mathrm{den}$ and $g_2 := \gcd\,(\mathtt{natAbs}\,b.\mathrm{num})\,a.\mathrm{den}$, write $a.\mathrm{num} = A \cdot g_1$, $b.\mathrm{den} = B' \cdot g_1$, $b.\mathrm{num} = B \cdot g_2$ and $a.\mathrm{den} = A' \cdot g_2$ (the GCD laws and division and natAbs on ℤ). Then $a \cdot b$ has numerator $A \cdot B$ and denominator $A' \cdot B'$, and $(A \cdot B) \cdot D = A B A' B' g_1 g_2 = N \cdot (A' \cdot B')$.
:::
::::

(lem-rblt)=
::::{prf:lemma} Rat.blt compares cross products
:enumerated: false

For all $a, b : \mathbb Q$, integers $n$ and nonzero natural numbers $d$:

1. `Rat.blt a b = true` if and only if $a.\mathrm{num} \cdot b.\mathrm{den} < b.\mathrm{num} \cdot a.\mathrm{den}$;
2. $a \le b$ if and only if $0 \le (b - a).\mathrm{num}$;
3. $0 \le (\mathtt{normalize}\ n\ d).\mathrm{num}$ if and only if $0 \le n$.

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

*Every rational is $[q.\mathrm{num}, q.\mathrm{den}]$,* by the second part of [Rat.normalize_eq_iff](#lem-normeq), since $q$ is in lowest terms. If also $q = [n, d]$, then $q.\mathrm{num} \cdot d = n \cdot q.\mathrm{den}$, by the first part.

*The operations on representatives.* If $q = [n, d]$ and $r = [m, e]$, then $q + r = [n e + m d, d e]$. Indeed, $q + r = [q.\mathrm{num} \cdot r.\mathrm{den} + r.\mathrm{num} \cdot q.\mathrm{den},\ q.\mathrm{den} \cdot r.\mathrm{den}]$ by [the operations of ℚ by normalize](#lem-rdef), and the cross products of the two fractions agree once $q.\mathrm{num} \cdot d = n \cdot q.\mathrm{den}$ and $r.\mathrm{num} \cdot e = m \cdot r.\mathrm{den}$ are used, so Rat.normalize_eq_iff gives the claim. In the same way $q \cdot r = [n m, d e]$, $q - r = [n e - m d, d e]$, and $-q = [-n, d]$, since $-q = \langle -q.\mathrm{num}, q.\mathrm{den}\rangle$.

*The ring laws.* Write $a = [a.\mathrm{num}, a.\mathrm{den}]$ and so on. Each side of each law is then $[N, D]$ for integer expressions $N$ and $D$ computed by the rules above, and by Rat.normalize_eq_iff the law holds once the two cross products $N \cdot D' = N' \cdot D$ agree, which is an identity in ℤ. For example, $(a + b) + c$ and $a + (b + c)$ are both $[a_n b_d c_d + b_n a_d c_d + c_n a_d b_d,\ a_d b_d c_d]$, with $a_n := a.\mathrm{num}$ and $a_d := a.\mathrm{den}$. For $-a + a = 0$: $-a + a = [(-a_n) a_d + a_n a_d, a_d a_d] = [0, a_d a_d] = [0, 1] = 0$, since $(-a_n) a_d = -(a_n a_d)$ by the [negation laws](#lem-negofnat) and $0 \cdot 1 = 0 \cdot (a_d a_d)$. The laws with $0 = [0, 1]$ and $1 = [1, 1]$ are the same, and $a - b = a + -b$ holds because both are $[a_n b_d - b_n a_d, a_d b_d]$.

*ofInt.* $\mathtt{ofInt}\,x = \langle x, 1\rangle = [x, 1]$, so $\mathtt{ofInt}\,x + \mathtt{ofInt}\,y = [x \cdot 1 + y \cdot 1, 1 \cdot 1] = [x + y, 1] = \mathtt{ofInt}\,(x + y)$. $-\mathtt{ofInt}\,x = \langle -x, 1\rangle = \mathtt{ofInt}\,(-x)$, and $\mathtt{ofInt}\,1 = 1$ by the definition of the {term}`numerals <Rational numerals>`.

*Powers.* $q^{\mathrm{zero}} = \langle q_n^{\mathrm{zero}}, q_d^{\mathrm{zero}}\rangle$ has numerator $1$ by [powers on ℤ](#lem-zpow) and denominator $1$ by the definition of {term}`powers on ℕ <Natural number power>`, so it is $1$ by [Rat.ext](#lem-ratext). $q^{\mathrm{succ}\,n} = \langle q_n^n \cdot q_n,\ q_d^n \cdot q_d\rangle$ by powers on ℤ, and $q^n \cdot q = [q_n^n \cdot q_n,\ q_d^n \cdot q_d]$ by the operations of ℚ by normalize, which is the same rational by the second part of Rat.normalize_eq_iff, because $q^{\mathrm{succ}\,n}$ is in lowest terms.
:::
::::

(thm-qfield)=
::::{prf:theorem} $\mathbb Q$ is a field
:enumerated: false

For all $a, b, q : \mathbb Q$: $0 \ne 1$, $a \ne 0$ implies $a \cdot a^{-1} = 1$, $0^{-1} = 0$, $a / b = a \cdot b^{-1}$, and $q = \mathtt{ofInt}\,(q.\mathrm{num}) / \mathtt{natCast}\,(q.\mathrm{den})$.

:::{prf:proof}
:enumerated: false
:class: dropdown

We write $[n, d]$ for `normalize n d`. Rewriting uses the [equality laws](#lem-eq), and order facts on integers are from the [order on ℤ](#thm-zord).

*$0 \ne 1$.* $0 = \langle 0, 1\rangle$ and $1 = \langle 1, 1\rangle$ have different numerators, `ofNat zero` and `ofNat (succ zero)`. These differ because [the constructors of ℤ are injective](#lem-intinj) and $\mathrm{zero} \ne \mathrm{succ}\,\mathrm{zero}$, by [succ is injective](#lem-natinj). Equal rationals have equal numerators, by part 3 of the equality laws, so $0 \ne 1$.

*$0^{-1} = 0$.* The numerator of $0$ is $0$, and neither $0 < 0$ nor $0 < 0$ holds, so the definition of the {term}`inverse <Rational inverse>` returns $0$, by [evaluating if-then-else](#lem-ite).

*$a \cdot a^{-1} = 1$.* First, $a.\mathrm{num} \ne 0$: otherwise $a = [0, a.\mathrm{den}] = [0, 1] = 0$ by [Rat.normalize_eq_iff](#lem-normeq). So $a.\mathrm{num} < 0$ or $0 < a.\mathrm{num}$, by totality. Let $m := \mathtt{natAbs}\,(a.\mathrm{num})$. If $a.\mathrm{num} < 0$, then $a.\mathrm{num}$ is `negSucc k` (since $0 \le \mathtt{ofNat}\,k$), so $a.\mathrm{num} = -\mathtt{ofNat}\,m$, and $a^{-1} = \langle -\mathtt{ofNat}\,a.\mathrm{den}, m\rangle$. By [the operations of ℚ by normalize](#lem-rdef), $a \cdot a^{-1} = [(-\mathtt{ofNat}\,m) \cdot (-\mathtt{ofNat}\,a.\mathrm{den}),\ a.\mathrm{den} \cdot m] = [\mathtt{ofNat}\,(a.\mathrm{den} \cdot m),\ a.\mathrm{den} \cdot m]$, using [ℤ as a commutative ring](#thm-zring). That is $[1, 1] = 1$ by Rat.normalize_eq_iff, since $\mathtt{ofNat}\,(a.\mathrm{den} \cdot m) \cdot 1 = 1 \cdot \mathtt{ofNat}\,(a.\mathrm{den} \cdot m)$. If $0 < a.\mathrm{num}$, the same computation works with $a.\mathrm{num} = \mathtt{ofNat}\,m$ and $a^{-1} = \langle \mathtt{ofNat}\,a.\mathrm{den}, m\rangle$.

*$a / b = a \cdot b^{-1}$* is the definition of {term}`division <Rational division>`.

*$q = \mathtt{ofInt}\,(q.\mathrm{num}) / \mathtt{natCast}\,(q.\mathrm{den})$.* $\mathtt{natCast}\,(q.\mathrm{den}) = \langle \mathtt{ofNat}\,q.\mathrm{den}, 1\rangle$, and $0 < \mathtt{ofNat}\,q.\mathrm{den}$ because $q.\mathrm{den} \ne \mathrm{zero}$. So its inverse is $\langle 1, q.\mathrm{den}\rangle$, by evaluating if-then-else. Then $\mathtt{ofInt}\,(q.\mathrm{num}) \cdot \langle 1, q.\mathrm{den}\rangle = [q.\mathrm{num} \cdot 1,\ 1 \cdot q.\mathrm{den}] = [q.\mathrm{num}, q.\mathrm{den}] = q$, by the operations of ℚ by normalize, [ℚ as a commutative ring](#thm-qring) for the algebra, and Rat.normalize_eq_iff.
:::
::::

(thm-qord)=
::::{prf:theorem} Order on $\mathbb Q$
:enumerated: false

For all $a, b, c : \mathbb Q$: $\le$ is reflexive, transitive, antisymmetric and total, $a < b \leftrightarrow a \le b \land \lnot(b \le a)$, $c + a \le c + b \leftrightarrow a \le b$, $0 \le 1$, and $0 \le a$ and $0 \le b$ imply $0 \le a \cdot b$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Write $a_n := a.\mathrm{num}$ and $a_d := \mathtt{ofNat}\,(a.\mathrm{den})$, which is positive. Order facts on integers are from the [order on ℤ](#thm-zord), algebra from [ℤ as a commutative ring](#thm-zring), and rewriting uses the [equality laws](#lem-eq). By the definition of the {term}`order <Rational order>` and [Rat.blt compares cross products](#lem-rblt), with totality and the description of $<$ in ℤ,

$$a \le b \iff a_n b_d \le b_n a_d, \qquad a < b \iff a_n b_d < b_n a_d.$$

In ℤ, multiplying by a positive integer keeps $\le$, and cancelling a positive factor keeps it too: if $x c \le y c$ with $0 < c$ and $y < x$, then $0 < (x - y) \cdot c$, which contradicts $x c \le y c$.

*Reflexive and total* follow from reflexivity and totality in ℤ. *Transitive:* from $a_n b_d \le b_n a_d$ and $b_n c_d \le c_n b_d$, multiplying by $c_d$ and by $a_d$ gives $a_n c_d b_d \le b_n a_d c_d \le c_n a_d b_d$, and cancelling $b_d$ gives $a_n c_d \le c_n a_d$. *Antisymmetric:* $a_n b_d = b_n a_d$ gives $a = $ `normalize a.num a.den` $=$ `normalize b.num b.den` $= b$ by [Rat.normalize_eq_iff](#lem-normeq). *The strict order* follows from the description of $<$ in ℤ, applied to the cross products.

*Translation.* By Rat.blt compares cross products, $c + a \le c + b$ holds exactly when $0 \le ((c + b) - (c + a)).\mathrm{num}$, and $(c + b) - (c + a) = b - a$ by [ℚ as a commutative ring](#thm-qring), so it holds exactly when $a \le b$.

*$0 \le 1$:* $0 \cdot 1 \le 1 \cdot 1$. *Products:* $0 \le a$ holds exactly when $0 \le a_n$. By [the operations of ℚ by normalize](#lem-rdef), $a \cdot b$ is `normalize (aₙ · bₙ) (a.den · b.den)`, whose numerator is nonnegative exactly when $0 \le a_n b_n$, by Rat.blt compares cross products. If $a_n = \mathtt{ofNat}\,x$ and $b_n = \mathtt{ofNat}\,y$, then $a_n b_n = \mathtt{ofNat}\,(x y) \ge 0$. So $0 \le a \cdot b$.
:::
::::

(lem-qfloor)=
::::{prf:lemma} Rat.le_floor_iff
:enumerated: false

For every integer $z$ and every $q : \mathbb Q$, $z \le$ `Rat.floor q` if and only if $\mathtt{ofInt}\,z \le q$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Rewriting uses the [equality laws](#lem-eq), algebra uses [ℤ as a commutative ring](#thm-zring) and [arithmetic on ℕ](#thm-narith), and order facts on integers come from the [order on ℤ](#thm-zord). Let $d := \mathtt{ofNat}\,q.\mathrm{den}$, which is positive since $q.\mathrm{den} \ne \mathrm{zero}$.

First, `Rat.floor q` $= q.\mathrm{num} / d$ (`Rat.floor_def`). If $q.\mathrm{den} = 1$, the {term}`rational floor` is $q.\mathrm{num}$ by [evaluating if-then-else](#lem-ite), and $x / \mathtt{ofNat}\,1 = x$ for every integer $x$, by the definition of {term}`integer division` and $m / 1 = m$ ([division with remainder](#lem-divmod), with $1 \cdot m = m$). Otherwise the rational floor is $q.\mathrm{num} / d$ by evaluating if-then-else.

Next, $\mathtt{ofInt}\,z = \langle z, 1\rangle$, and by [Rat.blt](#lem-rblt) a comparison $r \le s$ of rationals holds exactly when $r.\mathrm{num} \cdot s.\mathrm{den} \le s.\mathrm{num} \cdot r.\mathrm{den}$ (`Rat.le_iff`). So $\mathtt{ofInt}\,z \le q$ says $z \cdot d \le q.\mathrm{num}$.

If $z \le q.\mathrm{num} / d$, then $z \cdot d \le (q.\mathrm{num} / d) \cdot d \le q.\mathrm{num}$, by multiplying by $d > 0$ and by part 3 of [Int.ediv_mul_le](#lem-zdivle). Conversely, if $z \cdot d \le q.\mathrm{num}$ but not $z \le q.\mathrm{num} / d$, then $q.\mathrm{num} / d \le z - 1$ by totality, so $q.\mathrm{num} < (z - 1) \cdot d + d = z \cdot d$ by part 4 of Int.ediv_le_iff_le_mul, which contradicts $z \cdot d \le q.\mathrm{num}$.
:::
::::
