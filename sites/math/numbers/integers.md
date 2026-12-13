---
title: "ℤ: Int (Lean core)"
---

An integer is a natural number $n$, or the negative number $-(n + 1)$. Lean's `Int` has one constructor for each kind, so that every integer has exactly one form, and its operations are defined by cases on the forms. The proofs below then argue by cases too, and the main tool is `Int.subNatNat m n`, the integer $m - n$ for natural numbers $m$ and $n$.

(def-int)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-integer)
:::
::::

(def-znum)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer zero and one
```
:::
::::

(def-negofnat)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-negation of a natural number
```
:::
::::

(def-zneg)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer negation
```
:::
::::

(def-subnatnat)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer difference of naturals
```
:::
::::

(def-zadd)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer addition
```
:::
::::

(def-zmul)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer multiplication
```
:::
::::

(def-zsub)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer subtraction
```
:::
::::

(def-natabs)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer absolute value
```
:::
::::

(def-zpow)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer power
```
:::
::::

(def-zediv)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer division
```
:::
::::

(def-zemod)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer remainder
```
:::
::::

(def-ztonat)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer to natural number
```
:::
::::

(def-zdvd)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer divisibility
```
:::
::::

The order on $\mathbb Z$ is defined through the integers that are natural numbers.

(def-nonneg)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer nonnegativity
```
:::
::::

(def-zle)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer order
```
:::
::::

(def-zlt)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer strict order
```
:::
::::

(lem-intinj)=
::::{prf:lemma} The constructors of $\mathbb Z$ are injective
:enumerated: false

For all $m, n : \mathbb N$: `ofNat m = ofNat n` implies $m = n$, `negSucc m = negSucc n` implies $m = n$, and `ofNat m ≠ negSucc n`.

:::{prf:proof}
:enumerated: false
:class: dropdown

We use the recursor of the {term}`integers <Integer>`, in the same way as the recursor of $\mathbb N$ is used to show that succ is injective. Let $g :=$ `Int.rec (fun n ↦ n) (fun _ ↦ zero)`, so that `g (ofNat n) ≡ n`. From `ofNat m = ofNat n`, part 3 of the [equality laws](#lem-eq) gives $g\,(\mathtt{ofNat}\,m) = g\,(\mathtt{ofNat}\,n)$, which is $m = n$. With `Int.rec (fun _ ↦ zero) (fun n ↦ n)` the same argument works for `negSucc`. For the last claim, let $P :=$ `Int.rec (fun _ ↦ zero = zero) (fun _ ↦ False)`, a proposition for each integer. `Eq.refl zero` proves `P (ofNat m)`, so if `ofNat m = negSucc n`, part 4 of the equality laws gives a proof of `P (negSucc n)`, which is `False`.
:::
::::

(lem-nonneg)=
::::{prf:lemma} Negative integers are not nonnegative
:enumerated: false

For every $n : \mathbb N$, $\lnot$`NonNeg (negSucc n)`.

:::{prf:proof}
:enumerated: false
:class: dropdown

By the recursor `NonNeg.rec` of {term}`nonnegativity <Integer nonnegativity>`, every $a$ with `NonNeg a` is `ofNat m` for some $m$, since `NonNeg.mk` is the only constructor. So it suffices that `ofNat m ≠ negSucc n`, which holds because [the constructors of ℤ are injective](#lem-intinj).
:::
::::

(def-decle)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer decidable order
```

The proof `_` is [negative integers are not nonnegative](#lem-nonneg).
:::
::::

(def-deceqz)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer decidable equality
```

The proofs come from two lemmas. When $a = b$, part 3 of the [equality laws](#lem-eq) gives `ofNat a = ofNat b` and `negSucc a = negSucc b`. When $a \ne b$, and when the two forms differ, [the constructors of ℤ are injective](#lem-intinj) gives the inequality.
:::
::::

(lem-subnatnat)=
::::{prf:lemma} subNatNat laws
:enumerated: false

For all $k, m, n : \mathbb N$:

1. `subNatNat (m + k) (n + k) = subNatNat m n`, and `subNatNat n n = 0`;
2. `subNatNat m n + ofNat k = subNatNat (m + k) n`;
3. `subNatNat m n + negSucc k = subNatNat m (n + succ k)`.

:::{prf:proof}
:enumerated: false
:class: dropdown

All algebra on natural numbers here is [arithmetic on ℕ](#thm-narith), and rewriting uses the [equality laws](#lem-eq). By the definition of the {term}`difference of naturals <Integer difference of naturals>`, `subNatNat m n` is `ofNat (m − n)` when $n - m = \mathrm{zero}$, and `negSucc j` when $n - m = \mathrm{succ}\,j$. Every natural number is zero or a successor, so one of the two cases applies.

*Part 1.* $(n + k) - (m + k) = n - m$ and $(m + k) - (n + k) = m - n$, so both sides of the first claim are computed from the same numbers in the same case. For the second, $n - n = \mathrm{zero}$, so `subNatNat n n` is `ofNat (n − n)`, which is `ofNat zero`, that is, $0$.

*Part 2.* If $n - m = \mathrm{zero}$, let $j := m - n$, so $m = n + j$. The left side is `ofNat j + ofNat k`, which is `ofNat (j + k)` by the definition of {term}`addition <Integer addition>`. On the right, $(m + k) - n = (j + k + n) - (\mathrm{zero} + n) = j + k$ and $n - (m + k) = (\mathrm{zero} + n) - (j + k + n) = \mathrm{zero} - (j + k)$, which is zero by induction on $j + k$ with `Nat.rec`, since $\mathrm{zero} - \mathrm{succ}\,i \equiv \mathrm{pred}\,(\mathrm{zero} - i)$ and $\mathrm{pred}\,\mathrm{zero} \equiv \mathrm{zero}$. So the right side is `ofNat (j + k)` too. If $n - m = \mathrm{succ}\,j$, then $n = m + \mathrm{succ}\,j$, the left side is `negSucc j + ofNat k = subNatNat k (succ j)`, and the right side is `subNatNat (k + m) (succ j + m) = subNatNat k (succ j)` by part 1.

*Part 3.* If $n - m = \mathrm{zero}$, then $m = n + j$ with $j := m - n$, the left side is `ofNat j + negSucc k = subNatNat j (succ k)`, and the right side is `subNatNat (j + n) (succ k + n)`, which is the same by part 1. If $n - m = \mathrm{succ}\,j$, then $n = m + \mathrm{succ}\,j$, and the left side is `negSucc j + negSucc k = negSucc (succ (j + k))`. On the right, $(n + \mathrm{succ}\,k) - m = (\mathrm{succ}\,j + \mathrm{succ}\,k + m) - (\mathrm{zero} + m) = \mathrm{succ}\,(\mathrm{succ}\,(j + k))$, so the right side is `negSucc (succ (j + k))` too.
:::
::::

(lem-negofnat)=
::::{prf:lemma} Negation laws on $\mathbb Z$
:enumerated: false

For all $n : \mathbb N$ and $a, b : \mathbb Z$:

1. `negOfNat n = subNatNat zero n`;
2. $-(-a) = a$;
3. $-(a + b) = -a + -b$;
4. $-a \cdot b = -(a \cdot b) = a \cdot -b$.

:::{prf:proof}
:enumerated: false
:class: dropdown

All four are by cases on the forms of the integers, using the definitions of {term}`negation <Integer negation>`, {term}`negOfNat <Negation of a natural number>`, {term}`addition <Integer addition>` and {term}`multiplication <Integer multiplication>`. Algebra on natural numbers is [arithmetic on ℕ](#thm-narith), and rewriting uses the [equality laws](#lem-eq).

*Part 1.* For $n = \mathrm{zero}$, both sides are $0$, since $\mathrm{zero} - \mathrm{zero} \equiv \mathrm{zero}$. For $n = \mathrm{succ}\,k$, `negOfNat n ≡ negSucc k`, and `subNatNat zero (succ k)` is `negSucc k` because $\mathrm{succ}\,k - \mathrm{zero} \equiv \mathrm{succ}\,k$.

*Part 2.* $-(-\mathtt{ofNat}\,n) = -\mathtt{negOfNat}\,n$, which is `ofNat n` both for $n = \mathrm{zero}$ and for $n = \mathrm{succ}\,k$. And $-(-\mathtt{negSucc}\,n) = -\mathtt{ofNat}\,(\mathrm{succ}\,n) = \mathtt{negOfNat}\,(\mathrm{succ}\,n) \equiv \mathtt{negSucc}\,n$.

*Part 3.* First, $-\mathtt{subNatNat}\,m\,n = \mathtt{subNatNat}\,n\,m$. If $n - m = \mathrm{zero}$, then $m = n + j$ and the left side is $-\mathtt{ofNat}\,j = \mathtt{negOfNat}\,j = \mathtt{subNatNat}\,\mathrm{zero}\,j$ by part 1, which is `subNatNat n (n + j)` by the [subNatNat laws](#lem-subnatnat). If $n - m = \mathrm{succ}\,j$, then $n = m + \mathrm{succ}\,j$, the left side is $-\mathtt{negSucc}\,j = \mathtt{ofNat}\,(\mathrm{succ}\,j)$, and the right side is `subNatNat (succ j + m) (zero + m) = subNatNat (succ j) zero = ofNat (succ j)`.

Now the four cases for $a$ and $b$. For `ofNat m` and `ofNat n`: $-\mathtt{ofNat}\,(m + n) = \mathtt{subNatNat}\,\mathrm{zero}\,(m + n)$, and $-\mathtt{ofNat}\,m + -\mathtt{ofNat}\,n = \mathtt{subNatNat}\,\mathrm{zero}\,m + \mathtt{negOfNat}\,n$, which is the same by part 2 of the subNatNat laws if $n = \mathrm{zero}$, and by part 3 if $n = \mathrm{succ}\,k$. For `ofNat m` and `negSucc n`: the sum is `subNatNat m (succ n)`, so its negation is `subNatNat (succ n) m`, and $\mathtt{subNatNat}\,\mathrm{zero}\,m + \mathtt{ofNat}\,(\mathrm{succ}\,n) = \mathtt{subNatNat}\,(\mathrm{succ}\,n)\,m$ by part 2 of the subNatNat laws. The case `negSucc m` and `ofNat n` is the same with the roles exchanged. For `negSucc m` and `negSucc n`: $-\mathtt{negSucc}\,(\mathrm{succ}\,(m + n)) = \mathtt{ofNat}\,(\mathrm{succ}\,(\mathrm{succ}\,(m + n)))$, and $\mathtt{ofNat}\,(\mathrm{succ}\,m) + \mathtt{ofNat}\,(\mathrm{succ}\,n) = \mathtt{ofNat}\,(\mathrm{succ}\,m + \mathrm{succ}\,n)$, which is the same.

*Part 4.* By cases on $k$ and the definitions: `negOfNat k · ofNat n = negOfNat (k · n)`, `negOfNat k · negSucc n = ofNat (k · succ n)`, `ofNat n · negOfNat k = negOfNat (n · k)`, `negSucc n · negOfNat k = ofNat (succ n · k)` and `−negOfNat k = ofNat k`; for $k = \mathrm{zero}$ each uses $\mathrm{zero} \cdot n = \mathrm{zero}$. Then in each of the four cases for $a$ and $b$, all three expressions are the same natural number with the same sign. For example, for `negSucc m` and `ofNat n`: $-a \cdot b = \mathtt{ofNat}\,(\mathrm{succ}\,m \cdot n)$, $-(a \cdot b) = -\mathtt{negOfNat}\,(\mathrm{succ}\,m \cdot n) = \mathtt{ofNat}\,(\mathrm{succ}\,m \cdot n)$, and $a \cdot -b = \mathtt{negSucc}\,m \cdot \mathtt{negOfNat}\,n = \mathtt{ofNat}\,(\mathrm{succ}\,m \cdot n)$. The other three cases are computed in the same way.
:::
::::

(thm-zring)=
::::{prf:theorem} $\mathbb Z$ is a commutative ring
:enumerated: false

For all $a, b, c : \mathbb Z$: $+$ and $\cdot$ are associative and commutative, $a + 0 = 0 + a = a$, $-a + a = 0$, $a - b = a + -b$, $a \cdot 1 = 1 \cdot a = a$, $a \cdot 0 = 0 \cdot a = 0$, and $a \cdot (b + c) = a \cdot b + a \cdot c$ and $(a + b) \cdot c = a \cdot c + b \cdot c$.

:::{prf:proof}
:enumerated: false
:class: dropdown

We write $[m, n]$ for `subNatNat m n`. Algebra on natural numbers is [arithmetic on ℕ](#thm-narith), and rewriting uses the [equality laws](#lem-eq). The idea is to show that every integer is some $[m, n]$, and that $+$, $-$ and $\cdot$ act on these as on formal differences $m - n$. Every law then becomes a law of arithmetic on ℕ.

*Every integer is some $[m, n]$.* `negSucc n` is `negOfNat (succ n)`, which is $[\mathrm{zero}, \mathrm{succ}\,n]$ by the [negation laws](#lem-negofnat). For `ofNat m`: $[\mathrm{zero}, \mathrm{zero}] + \mathtt{ofNat}\,m = [\mathrm{zero} + m, \mathrm{zero}]$ by the [subNatNat laws](#lem-subnatnat), the left side is $0 + \mathtt{ofNat}\,m = \mathtt{ofNat}\,(\mathrm{zero} + m)$, and $\mathrm{zero} + m = m$. So `ofNat m` $= [m, \mathrm{zero}]$.

*Addition.* We show $[m, n] + [p, q] = [m + p, n + q]$. If $q - p = \mathrm{zero}$, then $p = q + j$ and $[p, q] = \mathtt{ofNat}\,j$, so the left side is $[m + j, n]$ by the subNatNat laws, which is $[m + j + q, n + q] = [m + p, n + q]$. If $q - p = \mathrm{succ}\,j$, then $q = p + \mathrm{succ}\,j$ and $[p, q] = \mathtt{negSucc}\,j$, so the left side is $[m, n + \mathrm{succ}\,j]$, which is $[m + p, n + \mathrm{succ}\,j + p] = [m + p, n + q]$.

*Negation.* We show $-[m, n] = [n, m]$. If $m = n + j$, then $[m, n] = \mathtt{ofNat}\,j$, and $-\mathtt{ofNat}\,j = \mathtt{negOfNat}\,j = [\mathrm{zero}, j] = [n, n + j]$ by the negation laws and the subNatNat laws. If $n = m + \mathrm{succ}\,j$, then $[m, n] = \mathtt{negSucc}\,j$, and $-\mathtt{negSucc}\,j = \mathtt{ofNat}\,(\mathrm{succ}\,j) = [\mathrm{succ}\,j, \mathrm{zero}] = [\mathrm{succ}\,j + m, \mathrm{zero} + m] = [n, m]$.

*Multiplication.* We show $[m, n] \cdot [p, q] = [m p + n q, m q + n p]$. First, $\mathtt{ofNat}\,k \cdot [p, q] = [k p, k q]$: if $p = q + j$, the left side is $\mathtt{ofNat}\,k \cdot \mathtt{ofNat}\,j = \mathtt{ofNat}\,(k j) = [k j, \mathrm{zero}] = [k j + k q, k q] = [k p, k q]$. If $q = p + \mathrm{succ}\,j$, the left side is $\mathtt{ofNat}\,k \cdot \mathtt{negSucc}\,j = \mathtt{negOfNat}\,(k \cdot \mathrm{succ}\,j) = [\mathrm{zero}, k \cdot \mathrm{succ}\,j] = [k p, k p + k \cdot \mathrm{succ}\,j] = [k p, k q]$, by the negation laws and the subNatNat laws. In the same way, $\mathtt{negSucc}\,k \cdot [p, q] = [\mathrm{succ}\,k \cdot q, \mathrm{succ}\,k \cdot p]$. Now if $m = n + j$, then $[m, n] = \mathtt{ofNat}\,j$, and $[j p, j q] = [j p + (n p + n q), j q + (n q + n p)] = [m p + n q, m q + n p]$. If $n = m + \mathrm{succ}\,i$, then $[m, n] = \mathtt{negSucc}\,i$, and $[\mathrm{succ}\,i \cdot q, \mathrm{succ}\,i \cdot p] = [m p + n q, m q + n p]$ in the same way.

*The laws.* Write $a = [m, n]$, $b = [p, q]$ and $c = [r, s]$. Then $a + b = [m + p, n + q] = [p + m, q + n] = b + a$, and both $(a + b) + c$ and $a + (b + c)$ are $[m + p + r, n + q + s]$. $0 = [\mathrm{zero}, \mathrm{zero}]$, so $a + 0 = [m, n] = a$, and $0 + a = a$ by commutativity. $-a + a = [n + m, m + n]$, which is $0$ by the subNatNat laws, since $n + m = m + n$. $a - b = a + -b$ is the definition of {term}`subtraction <Integer subtraction>`. For multiplication, $1 = [1, \mathrm{zero}]$ and $0 = [\mathrm{zero}, \mathrm{zero}]$, and the formula turns $a \cdot b = b \cdot a$, $(a \cdot b) \cdot c = a \cdot (b \cdot c)$, $a \cdot 1 = a$, $a \cdot 0 = 0$ and the distributive laws into identities between sums of products of natural numbers, which hold by arithmetic on ℕ.
:::
::::

(lem-zpow)=
::::{prf:lemma} Powers on $\mathbb Z$
:enumerated: false

For all $a : \mathbb Z$ and $n : \mathbb N$, $a^{\mathrm{zero}} = 1$ and $a^{\mathrm{succ}\,n} = a^n \cdot a$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By cases on $a$, using the definition of the {term}`power <Integer power>`, and rewriting with the [equality laws](#lem-eq). For `ofNat m`: $\mathtt{ofNat}\,m^{\mathrm{zero}} = \mathtt{ofNat}\,(m^{\mathrm{zero}}) = \mathtt{ofNat}\,1 = 1$, and $\mathtt{ofNat}\,m^{\mathrm{succ}\,n} = \mathtt{ofNat}\,(m^n \cdot m) = \mathtt{ofNat}\,(m^n) \cdot \mathtt{ofNat}\,m$ by the definition of {term}`multiplication <Integer multiplication>`.

For `negSucc a'`, let $k := \mathtt{natAbs}\,(\mathtt{negSucc}\,a') = \mathrm{succ}\,a'$. Since $\mathrm{zero} \% 2 = \mathrm{zero}$, [evaluating if-then-else](#lem-ite) gives $\mathtt{negSucc}\,a'^{\,\mathrm{zero}} = \mathtt{ofNat}\,(k^{\mathrm{zero}}) = 1$. For $\mathrm{succ}\,n$ there are two cases, by [parity of successors](#lem-parity) applied to $n$:

- If $n \% 2 = \mathrm{zero}$, then $\mathrm{succ}\,n \% 2 \ne \mathrm{zero}$, so $\mathtt{negSucc}\,a'^{\,\mathrm{succ}\,n} = -\mathtt{ofNat}\,(k^n \cdot k) = \mathtt{negOfNat}\,(k^n \cdot \mathrm{succ}\,a')$. On the other side, $\mathtt{negSucc}\,a'^{\,n} \cdot \mathtt{negSucc}\,a' = \mathtt{ofNat}\,(k^n) \cdot \mathtt{negSucc}\,a'$, which is the same by the definition of multiplication.
- If $n \% 2 \ne \mathrm{zero}$, then $\mathrm{succ}\,n \% 2 = \mathrm{zero}$, so $\mathtt{negSucc}\,a'^{\,\mathrm{succ}\,n} = \mathtt{ofNat}\,(k^n \cdot k)$. On the other side, $(-\mathtt{ofNat}\,(k^n)) \cdot \mathtt{negSucc}\,a' = -(\mathtt{ofNat}\,(k^n) \cdot \mathtt{negSucc}\,a') = -(-\mathtt{ofNat}\,(k^n \cdot k)) = \mathtt{ofNat}\,(k^n \cdot k)$, by the [negation laws](#lem-negofnat).

The same computations, read with the commutativity and associativity of [ℤ as a commutative ring](#thm-zring) and of [arithmetic on ℕ](#thm-narith), give each equation in the order stated.
:::
::::

(thm-zord)=
::::{prf:theorem} Order on $\mathbb Z$
:enumerated: false

For all $a, b, c : \mathbb Z$: $\le$ is reflexive, transitive, antisymmetric and total, $a < b \leftrightarrow a \le b \land \lnot(b \le a)$, $a \le b$ implies $c + a \le c + b$, $0 \le 1$, $0 \ne 1$, and $0 < a$ and $0 < b$ imply $0 < a \cdot b$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By the recursor of {term}`nonnegativity <Integer nonnegativity>`, `NonNeg x` holds exactly when $x = \mathtt{ofNat}\,n$ for some $n$, so $a \le b$ means $b - a = \mathtt{ofNat}\,n$ for some $n$ ({term}`order <Integer order>`). Algebra on integers uses [ℤ as a commutative ring](#thm-zring) and the [negation laws](#lem-negofnat), in particular $a - b = -(b - a)$, and rewriting uses the [equality laws](#lem-eq).

*Reflexive:* $a - a = 0 = \mathtt{ofNat}\,\mathrm{zero}$. *Transitive:* if $b - a = \mathtt{ofNat}\,m$ and $c - b = \mathtt{ofNat}\,n$, then $c - a = (c - b) + (b - a) = \mathtt{ofNat}\,(n + m)$. *Antisymmetric:* if $b - a = \mathtt{ofNat}\,m$ and $a - b = \mathtt{ofNat}\,n$, then $\mathtt{ofNat}\,n = -\mathtt{ofNat}\,m = \mathtt{negOfNat}\,m$. If $m = \mathrm{succ}\,k$, that says `ofNat n = negSucc k`, which is impossible because [the constructors of ℤ are injective](#lem-intinj). So $m = \mathrm{zero}$, $b - a = 0$, and $b = (b - a) + a = a$. *Total:* $b - a$ is `ofNat n`, and then $a \le b$, or `negSucc n`, and then $a - b = -\mathtt{negSucc}\,n = \mathtt{ofNat}\,(\mathrm{succ}\,n)$, so $b \le a$.

*The strict order.* $a < b$ is $a + 1 \le b$ ({term}`strict order <Integer strict order>`), that is, $b - (a + 1) = \mathtt{ofNat}\,k$ for some $k$. If so, then $b - a = \mathtt{ofNat}\,k + \mathtt{ofNat}\,1 = \mathtt{ofNat}\,(\mathrm{succ}\,k)$, so $a \le b$, and $a - b = -\mathtt{ofNat}\,(\mathrm{succ}\,k) = \mathtt{negSucc}\,k$, which is not nonnegative ([negative integers are not nonnegative](#lem-nonneg)), so $\lnot(b \le a)$. Conversely, let $b - a = \mathtt{ofNat}\,m$ and $\lnot(b \le a)$. If $m = \mathrm{zero}$, then $a - b = 0$ and $b \le a$, which is excluded. So $m = \mathrm{succ}\,k$, and $b - (a + 1) = \mathtt{ofNat}\,(\mathrm{succ}\,k) - 1 = \mathtt{ofNat}\,k$, since $\mathtt{ofNat}\,(\mathrm{succ}\,k) = \mathtt{ofNat}\,k + 1$.

*The rest.* $(c + b) - (c + a) = b - a$, so $a \le b$ implies $c + a \le c + b$. $1 - 0 = \mathtt{ofNat}\,1$, so $0 \le 1$. If $0 = 1$, then `ofNat zero = ofNat (succ zero)`, so $\mathrm{zero} = \mathrm{succ}\,\mathrm{zero}$ because the constructors of ℤ are injective, which is impossible because [succ is injective](#lem-natinj). Finally, $0 < a$ gives $a - 1 = \mathtt{ofNat}\,m$, so $a = \mathtt{ofNat}\,(\mathrm{succ}\,m)$, and in the same way $b = \mathtt{ofNat}\,(\mathrm{succ}\,n)$. Then $a \cdot b = \mathtt{ofNat}\,(\mathrm{succ}\,m \cdot \mathrm{succ}\,n)$, and $\mathrm{succ}\,m \cdot \mathrm{succ}\,n \equiv \mathrm{succ}\,(\mathrm{succ}\,m \cdot n + m)$, so $a \cdot b - 1$ is `ofNat` of a natural number ([arithmetic on ℕ](#thm-narith)), and $0 < a \cdot b$.
:::
::::

(lem-zdiv)=
::::{prf:lemma} Division and natAbs on $\mathbb Z$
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

Algebra on natural numbers is [arithmetic on ℕ](#thm-narith), and rewriting uses the [equality laws](#lem-eq).

*Part 3,* by cases on $a$ and $b$, using the definitions of {term}`natAbs <Integer absolute value>`, {term}`multiplication <Integer multiplication>` and {term}`negation <Integer negation>`, and $\mathtt{natAbs}\,(\mathtt{negOfNat}\,k) = k$ (by cases on $k$). For example, $\mathtt{natAbs}\,(\mathtt{ofNat}\,m \cdot \mathtt{negSucc}\,n) = \mathtt{natAbs}\,(\mathtt{negOfNat}\,(m \cdot \mathrm{succ}\,n)) = m \cdot \mathrm{succ}\,n$, and $\mathtt{natAbs}\,(-\mathtt{negSucc}\,n) = \mathtt{natAbs}\,(\mathtt{ofNat}\,(\mathrm{succ}\,n)) = \mathrm{succ}\,n$.

*Part 5.* If $a = \mathtt{ofNat}\,m$, then $m = \mathrm{zero}$ and $a = 0$. If $a = \mathtt{negSucc}\,m$, then $\mathrm{succ}\,m = \mathrm{zero}$, which is impossible because [succ is injective](#lem-natinj).

*A division fact.* For $n = \mathrm{succ}\,k$ and every $i$, $(n \cdot i + k)/n = i$, by induction on $i$ with `Nat.rec`. For $i = \mathrm{zero}$, $n \cdot \mathrm{zero} + k = k < n$, so $k / n = \mathrm{zero}$ by [Nat.mod_eq](#lem-modeq). For $\mathrm{succ}\,i$, $n \cdot \mathrm{succ}\,i + k = (n \cdot i + k) + n$, which is at least $n$ (since $n \le j + n$ for every $j$, by induction on $j$ with `Nat.le.step`), so Nat.mod_eq gives $\mathrm{succ}\,(((n \cdot i + k) + n - n)/n) = \mathrm{succ}\,((n \cdot i + k)/n) = \mathrm{succ}\,i$. Since $n \cdot \mathrm{succ}\,i = \mathrm{succ}\,(n \cdot i + k)$, this says that $(\mathtt{pred}\,(n \cdot \mathrm{succ}\,i))/n = i$.

*Part 1.* Let $a = b \cdot c$, and argue by cases on $b$ and $c$, using the definition of {term}`division <Integer division>`. If $b = \mathtt{ofNat}\,\mathrm{zero}$, then $a = 0$, $a / b = \mathtt{ofNat}\,(\mathrm{zero}/\mathrm{zero}) = 0$, and both sides are $0$. Otherwise let $n := \mathrm{succ}\,k$ be $\mathtt{natAbs}\,b$.

- $b = \mathtt{ofNat}\,n$, $c = \mathtt{ofNat}\,j$: $a = \mathtt{ofNat}\,(n \cdot j)$, and $a / b = \mathtt{ofNat}\,((n \cdot j)/n) = \mathtt{ofNat}\,j$ by part 4 of [division with remainder](#lem-divmod), so $(a / b) \cdot b = \mathtt{ofNat}\,(j \cdot n) = a$.
- $b = \mathtt{ofNat}\,n$, $c = \mathtt{negSucc}\,j$: $a = \mathtt{negOfNat}\,(n \cdot \mathrm{succ}\,j) = \mathtt{negSucc}\,(n \cdot j + k)$, so $a / b = \mathtt{negSucc}\,((n \cdot j + k)/n) = \mathtt{negSucc}\,j$ by the division fact, and $\mathtt{negSucc}\,j \cdot \mathtt{ofNat}\,n = \mathtt{negOfNat}\,(\mathrm{succ}\,j \cdot n) = a$.
- $b = \mathtt{negSucc}\,k$, $c = \mathtt{ofNat}\,j$: $a = \mathtt{negOfNat}\,(n \cdot j)$. If $j = \mathrm{zero}$, then $a = 0$, $a / b = -\mathtt{ofNat}\,(\mathrm{zero}/n) = 0$, and both sides are $0$. If $j = \mathrm{succ}\,i$, then $a = \mathtt{negSucc}\,(n \cdot i + k)$, $a / b = \mathtt{ofNat}\,(\mathrm{succ}\,((n \cdot i + k)/n)) = \mathtt{ofNat}\,(\mathrm{succ}\,i)$, and $\mathtt{ofNat}\,(\mathrm{succ}\,i) \cdot \mathtt{negSucc}\,k = \mathtt{negOfNat}\,(\mathrm{succ}\,i \cdot n) = a$.
- $b = \mathtt{negSucc}\,k$, $c = \mathtt{negSucc}\,j$: $a = \mathtt{ofNat}\,(n \cdot \mathrm{succ}\,j)$, $a / b = -\mathtt{ofNat}\,((n \cdot \mathrm{succ}\,j)/n) = -\mathtt{ofNat}\,(\mathrm{succ}\,j) = \mathtt{negSucc}\,j$, and $\mathtt{negSucc}\,j \cdot \mathtt{negSucc}\,k = \mathtt{ofNat}\,(\mathrm{succ}\,j \cdot n) = a$.

*Part 2.* If $a = \mathtt{ofNat}\,n \cdot c$, then $\mathtt{natAbs}\,a = n \cdot \mathtt{natAbs}\,c$ by part 3. Conversely, let $\mathtt{natAbs}\,a = n \cdot c$. If $a = \mathtt{ofNat}\,m$, then $a = \mathtt{ofNat}\,(n \cdot c) = \mathtt{ofNat}\,n \cdot \mathtt{ofNat}\,c$. If $a = \mathtt{negSucc}\,m$, then $\mathrm{succ}\,m = n \cdot c$, and $a = -\mathtt{ofNat}\,(\mathrm{succ}\,m) = -(\mathtt{ofNat}\,n \cdot \mathtt{ofNat}\,c) = \mathtt{ofNat}\,n \cdot -\mathtt{ofNat}\,c$ by the [negation laws](#lem-negofnat).

*Part 4.* If $n = \mathrm{zero}$, then $a = 0$ (using [ℤ as a commutative ring](#thm-zring)), and both sides are zero. Otherwise part 1 gives $(a / \mathtt{ofNat}\,n) \cdot \mathtt{ofNat}\,n = a$, part 3 gives $\mathtt{natAbs}\,(a / \mathtt{ofNat}\,n) \cdot n = \mathtt{natAbs}\,a$, and part 4 of division with remainder gives $\mathtt{natAbs}\,a / n = \mathtt{natAbs}\,(a / \mathtt{ofNat}\,n)$.
:::
::::

(lem-powcop)=
::::{prf:lemma} Powers and coprimality
:enumerated: false

For all $a : \mathbb Z$ and $d, m, n : \mathbb N$: $\mathtt{natAbs}\,(a^n) = (\mathtt{natAbs}\,a)^n$; if $d \ne \mathrm{zero}$, then $d^n \ne \mathrm{zero}$; and if $m$ and $d$ are {term}`coprime <Coprime>`, then so are $m^n$ and $d^n$.

:::{prf:proof}
:enumerated: false
:class: dropdown

All three are by [induction](#thm-nind) on $n$, rewriting with the [equality laws](#lem-eq).

For the first, $a^{\mathrm{zero}} = 1$ by [powers on ℤ](#lem-zpow), and $\mathtt{natAbs}\,1 = 1 = (\mathtt{natAbs}\,a)^{\mathrm{zero}}$. For the step, $a^{\mathrm{succ}\,n} = a^n \cdot a$, so $\mathtt{natAbs}\,(a^{\mathrm{succ}\,n}) = \mathtt{natAbs}\,(a^n) \cdot \mathtt{natAbs}\,a$ by [division and natAbs on ℤ](#lem-zdiv), which is $(\mathtt{natAbs}\,a)^n \cdot \mathtt{natAbs}\,a \equiv (\mathtt{natAbs}\,a)^{\mathrm{succ}\,n}$.

For the second, $d^{\mathrm{zero}} \equiv 1 \ne \mathrm{zero}$ because [succ is injective](#lem-natinj). For the step, a product $x \cdot y$ with $y = \mathrm{succ}\,y'$ is $x \cdot y' + x$, which is zero only if $x$ is zero ([arithmetic on ℕ](#thm-narith)). So if $d^n \ne \mathrm{zero}$ and $d = \mathrm{succ}\,d'$, then $d^{\mathrm{succ}\,n} = d^n \cdot d \ne \mathrm{zero}$.

For the third, first $m$ and $d^n$ are coprime, by induction on $n$: $\gcd\,m\,1 = 1$ by the [GCD laws](#lem-gcd), and if $m$ is coprime to $d^n$ and to $d$, it is coprime to $d^n \cdot d$ by [coprimality](#lem-gcdfacts). Since $\gcd$ is symmetric (the GCD laws), $d^n$ and $m$ are coprime, and the same induction with $d^n$ in place of $m$ shows that $d^n$ and $m^n$ are coprime. By symmetry again, $m^n$ and $d^n$ are coprime.
:::
::::

The floor function on $\mathbb Q$, below, divides a numerator by a denominator, so it needs to know how far the {term}`integer division` lands below the quotient. Lean's core library proves that through the {term}`integer remainder`.

(lem-zdivle)=
::::{prf:lemma} Int.emod_def, Int.emod_nonneg, Int.emod_lt_of_pos, Int.ediv_mul_le, Int.ediv_le_iff_le_mul
:enumerated: false

For all $a, b, k, x, y : \mathbb Z$:

1. $a \% b = a - b \cdot (a / b)$;
2. if $b \ne 0$, then $0 \le a \% b$, and if $0 < b$, then $a \% b < b$;
3. if $b \ne 0$, then $(a / b) \cdot b \le a$;
4. if $0 < k$, then $x / k \le y$ if and only if $x < y \cdot k + k$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Algebra on integers uses [ℤ as a commutative ring](#thm-zring), algebra on natural numbers uses [arithmetic on ℕ](#thm-narith), rewriting uses the [equality laws](#lem-eq), and order facts on integers come from the [order on ℤ](#thm-zord).

*Part 1.* Lean first proves $a \% b + b \cdot (a / b) = a$, by cases on $a$ and $b$, from the definitions of the {term}`integer remainder` and the {term}`integer division`. With $n := \mathtt{natAbs}\,b$ ({term}`integer absolute value`), $r := m \% n$ and $q := m / n$, we have $r + n \cdot q = m$ by [division with remainder](#lem-divmod). For $a = \mathtt{ofNat}\,m$ and $b = \mathtt{ofNat}\,n$, the sum is $\mathtt{ofNat}\,(r + n \cdot q) = \mathtt{ofNat}\,m$. For $a = \mathtt{ofNat}\,m$ and $b = \mathtt{negSucc}\,k$, $a / b = -\mathtt{ofNat}\,q$, and $b \cdot (-\mathtt{ofNat}\,q) = \mathtt{ofNat}\,(n \cdot q)$ by the [negation laws](#lem-negofnat), so the sum is again $\mathtt{ofNat}\,m$. For $a = \mathtt{negSucc}\,m$ and $b = \mathtt{ofNat}\,n$ with $n \ne \mathrm{zero}$, the remainder is $\mathtt{subNatNat}\,n\,(\mathrm{succ}\,r)$ and $b \cdot (a / b) = \mathtt{ofNat}\,n \cdot \mathtt{negSucc}\,q = \mathtt{negOfNat}\,(n \cdot \mathrm{succ}\,q)$, and the [subNatNat laws](#lem-subnatnat) add these to $\mathtt{subNatNat}\,\mathrm{zero}\,(\mathrm{succ}\,(r + n \cdot q)) = \mathtt{negSucc}\,m$. The case $b = 0$ and the case of two negative integers are the same computations. Subtracting $b \cdot (a / b)$ from both sides gives part 1.

*Part 2.* For $a = \mathtt{ofNat}\,m$, the remainder $\mathtt{ofNat}\,r$ is nonnegative by `NonNeg.mk`, and for $0 < b$ it is below $b = \mathtt{ofNat}\,n$ because $r < n$ by division with remainder, since $n \ne \mathrm{zero}$. For $a = \mathtt{negSucc}\,m$, the remainder is $\mathtt{subNatNat}\,n\,(\mathrm{succ}\,r)$ with $\mathrm{succ}\,r \le n$, because $r < n$. By the definition of the {term}`integer difference of naturals`, it is $\mathtt{ofNat}\,(n - \mathrm{succ}\,r)$, since $\mathrm{succ}\,r - n = \mathrm{zero}$ by the [order on ℕ](#thm-nord). That integer is nonnegative, and below $\mathtt{ofNat}\,n$ because $n - \mathrm{succ}\,r < n$ by part 3 of the order on ℕ.

*Part 3.* $a - (a / b) \cdot b = a \% b$ by part 1, and $0 \le a \% b$ by part 2. By the definition of the {term}`integer order`, $0 \le a - (a / b) \cdot b$ says $(a / b) \cdot b \le a$.

*Part 4.* Write $x = k \cdot (x / k) + x \% k$ with $0 \le x \% k < k$, by parts 1 and 2. If $x / k \le y$, then $x < k \cdot (x / k) + k \le k \cdot y + k$, since multiplying by $0 < k$ keeps $\le$ (the order on ℤ: $k \cdot y - k \cdot (x / k) = k \cdot (y - x / k)$ is a product of a positive and a nonnegative integer). Conversely, if $x < y \cdot k + k$ and not $x / k \le y$, then $y + 1 \le x / k$ by totality, since $y < x / k$ means $y + 1 \le x / k$ by the definition of the {term}`integer strict order`. Then $x \ge k \cdot (x / k) \ge k \cdot (y + 1) = y \cdot k + k$, which contradicts $x < y \cdot k + k$.
:::
::::

(lem-tonat)=
::::{prf:lemma} Int.toNat_le
:enumerated: false

For every integer $a$ and every $n : \mathbb N$, $\mathtt{toNat}\,a \le n$ if and only if $a \le \mathtt{ofNat}\,n$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By cases on $a$, with the definitions of {term}`toNat <Integer to natural number>`, the {term}`integer order`, {term}`integer subtraction` and the {term}`integer difference of naturals`, and with the [equality laws](#lem-eq) for rewriting.

If $a = \mathtt{negSucc}\,m$, then $\mathtt{toNat}\,a = \mathrm{zero} \le n$ by the [order on ℕ](#thm-nord), and $a \le \mathtt{ofNat}\,n$ because $\mathtt{ofNat}\,n - \mathtt{negSucc}\,m = \mathtt{ofNat}\,(n + \mathrm{succ}\,m)$ is nonnegative by `NonNeg.mk`. So both sides hold.

If $a = \mathtt{ofNat}\,m$, then $\mathtt{toNat}\,a = m$, and $\mathtt{ofNat}\,n - \mathtt{ofNat}\,m = \mathtt{subNatNat}\,n\,m$. If $m \le n$, then $m - n = \mathrm{zero}$ (order on ℕ), so $\mathtt{subNatNat}\,n\,m = \mathtt{ofNat}\,(n - m)$, which is nonnegative, and both sides hold. Otherwise $n < m$ by totality, so $m - n = \mathrm{succ}\,k$ for some $k$ (it is not zero, since $m = n + (m - n)$ by the order on ℕ), and $\mathtt{subNatNat}\,n\,m = \mathtt{negSucc}\,k$, which is [not nonnegative](#lem-nonneg). So both sides fail.
:::
::::
