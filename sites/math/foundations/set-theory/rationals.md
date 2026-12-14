---
title: "ℚ"
---

A rational number is a quotient $a / b$ of integers with $b \neq 0$, and, as for the integers, many pairs $(a, b)$ give the same quotient. So ZFC makes a rational number an equivalence class of pairs of integers. This page defines the operations on these classes, shows that they are well defined, and proves that $\mathbb Q$ is an ordered field in which the natural numbers are unbounded, from the laws of $\mathbb Z$.

## Rational numbers as classes of pairs

(st-def-rat)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational number in zfc
```
:::
::::

As for $\mathbb Z$, the next two lemmas show that $\sim$ is an equivalence relation and that the operations and the order don't depend on the pairs chosen.

(st-lem-qrel)=
::::{prf:lemma} Rational pairs
:enumerated: false

The relation $(a, b) \sim (c, d) :\Leftrightarrow a \cdot d = c \cdot b$ is an equivalence relation on $\mathbb Z \times (\mathbb Z \setminus \{0\})$ ({term}`rational number <Rational number in ZFC>`, {term}`relation <Relation in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step uses the laws of [ℤ is an ordered integral domain](#st-thm-z) and the [Equality laws in ZFC](#st-thm-eq). $ab = ab$, and if $ad = cb$, then $cb = ad$. If $ad = cb$ and $cf = ed$, then $d \cdot (af) = (ad)f = (cb)f = b(cf) = b(ed) = d \cdot (eb)$, so $d \cdot (af - eb) = 0$. Since $d \neq 0$ and $\mathbb Z$ has no zero divisors, $af - eb = 0$, so $af = eb$.
:::
::::

(st-lem-qwd)=
::::{prf:lemma} Rational operations are well defined
:enumerated: false

Let $(a, b) \sim (a', b')$ and $(c, d) \sim (c', d')$ in $\mathbb Z \times (\mathbb Z \setminus \{0\})$ ({term}`rational number <Rational number in ZFC>`). Then $bd \neq 0$, and:

1. $(ad + cb, bd) \sim (a'd' + c'b', b'd')$;
2. $(-a, b) \sim (-a', b')$;
3. $(ac, bd) \sim (a'c', b'd')$;
4. if $b$, $b'$, $d$ and $d'$ are positive, then $ad < cb$ if and only if $a'd' < c'b'$.

So $+$, $-$ and $\cdot$ on $\mathbb Q$ are well defined, with $a/b + c/d = (ad + cb)/(bd)$, $-(a/b) = (-a)/b$ and $(a/b) \cdot (c/d) = (ac)/(bd)$. Every rational number is $a/b$ for some $b > 0$, and $<$ on $\mathbb Q$ is well defined: $x < y$ holds for one choice of such representatives $a/b$ of $x$ and $c/d$ of $y$ exactly when it holds for every choice.

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step uses the laws of [ℤ is an ordered integral domain](#st-thm-z) and the [Equality laws in ZFC](#st-thm-eq). The hypotheses are $ab' = a'b$ and $cd' = c'd$. Since $\mathbb Z$ has no zero divisors, $bd \neq 0$.

*Part 1.* $(ad + cb)(b'd') = (ab')(dd') + (cd')(bb') = (a'b)(dd') + (c'd)(bb') = (a'd' + c'b')(bd)$.

*Part 2.* $(-a)b' = -(ab') = -(a'b) = (-a')b$.

*Part 3.* $(ac)(b'd') = (ab')(cd') = (a'b)(c'd) = (a'c')(bd)$.

*Part 4.* In an ordered integral domain, if $0 < k$, then $x < y$ if and only if $xk < yk$: if $x < y$, then $0 < y - x$, so $0 < (y - x)k = yk - xk$, and $xk < yk$; the converse follows by totality, since $x = y$ and $y < x$ give $xk = yk$ and $yk < xk$. Multiplying by $b'd' > 0$, $ad < cb$ if and only if $(ad)(b'd') < (cb)(b'd')$, that is, $(a'd')(bd) < (c'b')(bd)$, by the hypotheses. Since $bd > 0$, that holds if and only if $a'd' < c'b'$.

The operations are well defined by parts 1 to 3 and [Well-defined operations](#st-lem-wd), since $\sim$ is an equivalence relation by [Rational pairs](#st-lem-qrel). If $b < 0$, then $0 < -b$ and $(a, b) \sim (-a, -b)$, since $a(-b) = (-a)b$, so every class has a representative with a positive second entry. The last claim is part 4.
:::
::::

So $\mathbb Q$ is a quotient by [Rational pairs](#st-lem-qrel), and its operations and order are well defined by [Rational operations are well defined](#st-lem-qwd).

## ℚ is an ordered field

The interface's [ordered field](#if-def-ofield) asks for a field with a linear order $\le$. An ordered integral domain in which every $x \neq 0$ has an inverse is one, with $a \le b :\Leftrightarrow a < b \lor a = b$ ({term}`ordered integral domain`, {term}`strict total order`).

(st-thm-q)=
::::{prf:theorem} ℚ is an ordered field
:enumerated: false

$\mathbb Q$, with $0 := 0/1$, $1 := 1/1$ and the operations and order above, is an ordered integral domain in which every $x \neq 0$ has an inverse ({term}`rational number <Rational number in ZFC>`, {term}`ordered field`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every element of $\mathbb Q$ is $a/b$ for some $a$ and some $b > 0$, and the operations act on these by [Rational operations are well defined](#st-lem-qwd). Two classes are equal when their pairs are related, by [Equivalence classes](#st-lem-class). So each law reduces to a law of $\mathbb Z$, by [ℤ is an ordered integral domain](#st-thm-z) and the [Equality laws in ZFC](#st-thm-eq). In particular $(xk)/(yk) = x/y$ for every $k \neq 0$, since $(xk)y = x(yk)$.

*Commutative ring.* $0/1 + a/b = (0 \cdot b + a \cdot 1)/(1 \cdot b) = a/b$, $-(a/b) + a/b = ((-a)b + ab)/(bb) = 0/(bb) = 0/1$, and $(1/1) \cdot (a/b) = a/b$. Commutativity of $+$ and $\cdot$ follows from that in $\mathbb Z$. Both $(a/b + c/d) + e/f$ and $a/b + (c/d + e/f)$ are $(adf + cbf + ebd)/(bdf)$, and both $((a/b) \cdot (c/d)) \cdot (e/f)$ and $(a/b) \cdot ((c/d) \cdot (e/f))$ are $(ace)/(bdf)$. For distributivity, $(a/b) \cdot (c/d + e/f) = (acf + aed)/(bdf)$, and $(a/b) \cdot (c/d) + (a/b) \cdot (e/f) = (acbf + aebd)/(bdbf) = (b(acf + aed))/(b(bdf))$, which is the same.

*$0 \neq 1$.* $0/1 = 1/1$ would need $0 \cdot 1 = 1 \cdot 1$, so $0 = 1$ in $\mathbb Z$.

*Inverses.* $a/b = 0/1$ if and only if $a = 0$. So if $a/b \neq 0$, then $a \neq 0$, $b/a \in \mathbb Q$, and $(a/b) \cdot (b/a) = (ab)/(ba) = 1/1$.

*No zero divisors.* If $x \cdot y = 0$ and $x \neq 0$, then $y = (x^{-1} \cdot x) \cdot y = x^{-1} \cdot (x \cdot y) = x^{-1} \cdot 0 = 0$.

*Strict total order.* Take $b$, $d$ and $f$ positive. $a/b < a/b$ would need $ab < ab$. If $a/b < c/d$ and $c/d < e/f$, then $ad < cb$ and $cf < ed$, so $adf < cbf$ and $cbf < edb$, multiplying by $f > 0$ and $b > 0$, so $(af)d < (eb)d$, and $af < eb$ since $d > 0$. For totality, $ad < cb$, $ad = cb$ or $cb < ad$ in $\mathbb Z$, and the middle case is $a/b = c/d$.

*$x < y$ implies $x + z < y + z$.* Let $a/b < c/d$ and $z = e/f$. Then $x + z = (af + eb)/(bf)$ and $y + z = (cf + ed)/(df)$, and $(af + eb)(df) < (cf + ed)(bf)$ if and only if $adff < cbff$, after subtracting $ebdf$ from both sides, which holds because $ad < cb$ and $ff > 0$.

*$0 < x$ and $0 < y$ imply $0 < x \cdot y$.* $0/1 < a/b$ means $0 < a$, and $0/1 < c/d$ means $0 < c$. Then $0 < ac$ and $0 < bd$, so $0 < (ac)/(bd)$.
:::
::::

Each integer $n$ stands for the rational number $n/1$, and so each natural number $n$ stands for $[n, 0]/1$. The natural numbers are unbounded in $\mathbb Q$, even when counted in steps of a small $r$:

(st-lem-arch)=
::::{prf:lemma} Archimedean property of ℚ
:enumerated: false

For all $q, r \in \mathbb Q$ with $0 < r$, some $n \in \mathbb N$ has $q < n \cdot r$ ({term}`rational number <Rational number in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step uses [ℚ is an ordered field](#st-thm-q) and the [Equality laws in ZFC](#st-thm-eq). Write $r = a/b$ and $q = c/d$ with $b, d > 0$. Then $0 < a$. If $c \le 0$, then $q \le 0 < r = 1 \cdot r$. Otherwise $a$, $b$, $c$ and $d$ are positive integers, so by [ℤ is an ordered integral domain](#st-thm-z) they are $[m, 0]$, $[l, 0]$, $[k, 0]$ and $[p, 0]$ for natural numbers $m$, $l$, $k$ and $p$, none of them $0$. Let $n := kl + 1$. Then $q < n \cdot r$ if and only if $cb < n \cdot a \cdot d$, that is, by part 2 of ℤ is an ordered integral domain, $kl < (kl + 1)mp$ in $\mathbb N$. Since $m \ne 0$ and $p \ne 0$, $mp \neq 0$ by [Arithmetic on ℕ in ZFC](#st-thm-narith), so $mp = j + 1$ for some $j \in \mathbb N$ by [Successors](#st-lem-succ). Then $(kl + 1)mp = (kl + 1)j + kl + 1 = kl + ((kl + 1)j + 1)$ by Arithmetic on ℕ in ZFC, and $(kl + 1)j + 1 = S((kl + 1)j) \neq 0$ by Successors. So $kl < (kl + 1)mp$ by part 2 of [Order on ℕ in ZFC](#st-thm-nord).
:::
::::
