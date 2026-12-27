---
title: The real numbers
subtitle: The natural numbers, integers and rationals as real numbers, suprema, intervals, the Archimedean property, floors and square roots
label: page-real-numbers
# subject: Real analysis
description: "Places the natural numbers, the integers and the rational numbers inside the real numbers, and proves the existence of suprema and infima, the forms of intervals, the Archimedean property, the existence of floors, the density of the rationals and the existence and uniqueness of square roots, all from the completeness of ℝ."
---

The [interface](#page-foundations) provides the natural numbers $\mathbb N$ and the real numbers $\mathbb R$ as two separate sets. In analysis we constantly use a natural number as a real number: we divide a real number by $2$, we let $n$ grow so that $1/n$ shrinks, and we cut the real line at whole numbers. This page connects the two sets. It then proves the facts about $\mathbb R$ that the rest of the chapter uses most often, each a consequence of [ℝ is complete](#interface-real-completeness): every set of real numbers with an element and a lower bound has a greatest lower bound, no real number lies beyond every natural number, every real number lies between two consecutive integers, a fraction lies between every two real numbers, and every nonnegative real number has exactly one nonnegative square root. {topics}`Complete ordered field; consequences of completeness`

Throughout, a law of the ordered field $\mathbb R$, such as $0 < 1$ or "$a < b$ and $0 < c$ imply $ac < bc$", is cited as [ℝ is an ordered field](#interface-real-ordered-field), from whose laws it follows.

## Natural numbers as real numbers {topics}`Natural number; inside the real numbers`

Counting in $\mathbb R$ means adding $1$ again and again. The function that does this is defined by recursion, the way the interface defines functions on $\mathbb N$.

(def-natural-number-as-real)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number as a real number
```
:::
::::

For example, the natural number $3$ is $((0 + 1) + 1) + 1$, and the real number $3$ is $c(3) = ((0 + 1) + 1) + 1$, computed with the $0$, $1$ and $+$ of $\mathbb R$. Writing $3$ for both is the usual practice[^naturals-inside-reals], and the next lemma shows that it does no harm: $c$ turns sums into sums, products into products and the order of $\mathbb N$ into the order of $\mathbb R$.

[^naturals-inside-reals]: Most textbooks take $\mathbb N$ to be a subset of $\mathbb R$ from the start, either by building $\mathbb R$ out of $\mathbb N$ or by defining $\mathbb N$ as the smallest subset of $\mathbb R$ that contains $0$ and is closed under adding $1$ [@rudin-principles, ch. 1]. The interface keeps the two apart, so that each foundation can build them in its own way, and $c$ is the bridge.

(lemma-natural-numbers-in-the-reals)=
::::{prf:lemma} Natural numbers in ℝ
:enumerated: false

For all {term}`natural numbers <Natural number>` $m$ and $n$, with $c$ as in the definition of a {term}`natural number as a real number`:

1. $c(m + n) = c(m) + c(n)$ and $c(m \cdot n) = c(m) \cdot c(n)$;
2. $0 \le c(n)$, and $1 \le c(n)$ if $n \neq 0$;
3. $n = m + k$ for some $k \in \mathbb N$, or $m = n + k$ for some $k \in \mathbb N$;
4. if $c(m) = c(n)$, then $m = n$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Each part is proved by induction on $n$, which the definition of the {term}`natural numbers <Natural number>` provides, using the arithmetic of $\mathbb N$ from [The natural numbers](#interface-natural-numbers) and the laws of [ℝ as an ordered field](#interface-real-ordered-field).

*Part 1.* For $n = 0$: $c(m + 0) = c(m) = c(m) + 0 = c(m) + c(0)$. If $c(m + n) = c(m) + c(n)$, then $c(m + (n + 1)) = c((m + n) + 1) = c(m + n) + 1 = c(m) + c(n) + 1 = c(m) + c(n + 1)$. For products, $c(m \cdot 0) = c(0) = 0 = c(m) \cdot 0$, and if $c(m \cdot n) = c(m) c(n)$, then $c(m \cdot (n + 1)) = c(m \cdot n + m) = c(m) c(n) + c(m) = c(m)(c(n) + 1) = c(m) c(n + 1)$, using the rule for sums just proved.

*Part 2.* $c(0) = 0$. If $0 \le c(n)$, then $c(n + 1) = c(n) + 1 \ge 0 + 1 = 1 > 0$, since $0 < 1$ in every ordered field. So $0 \le c(n)$ for every $n$, and $1 \le c(n + 1)$ for every $n$. Every $n \neq 0$ is $k + 1$ for some $k$, by induction on $n$ (the statement "$n = 0$ or $n = k + 1$ for some $k$" holds for $0$ and for every successor), so $1 \le c(n)$.

*Part 3.* For $n = 0$, $m = 0 + m$. Suppose that part 3 holds for $n$. If $n = m + k$, then $n + 1 = m + (k + 1)$. If $m = n + k$, then either $k = 0$, and $n + 1 = m + 1$, or $k = j + 1$ for some $j$, and $m = n + (j + 1) = (n + 1) + j$.

*Part 4.* By part 3, we may suppose that $n = m + k$; the other case is the same with $m$ and $n$ exchanged. Then $c(n) = c(m) + c(k)$ by part 1, so $c(k) = 0$. If $k \neq 0$, part 2 gives $1 \le c(k) = 0$, which contradicts $0 < 1$. So $k = 0$ and $n = m$.
:::
::::

By part 4, distinct natural numbers stay distinct as real numbers. From now on we write $n$ for the real number $c(n)$.

Part 3 also describes the order of $\mathbb N$, which the interface characterizes only by its laws. We use it to list the elements of sets such as $\{k \in \mathbb N : 1 \le k \le n\}$.

(lemma-order-of-natural-numbers)=
::::{prf:lemma} Order of the natural numbers {topics}`Natural number; order`
:enumerated: false

For all {term}`natural numbers <Natural number>` $k$, $m$ and $n$:

1. $m \le n$ exactly when $n = m + j$ for some $j \in \mathbb N$;
2. $k \le n + 1$ exactly when $k \le n$ or $k = n + 1$;
3. $m \le n$ exactly when $c(m) \le c(n)$ ({term}`natural number as a real number`).

:::{prf:proof}
:enumerated: false
:class: dropdown

The order and arithmetic of $\mathbb N$ are those of [The natural numbers](#interface-natural-numbers): a {term}`linear order` with $0 \le j$ for every $j$, in which $m \le n$ implies $m + j \le n + j$.

*Part 1.* If $n = m + j$, then $0 \le j$ gives $m = m + 0 \le m + j = n$. Conversely, suppose $m \le n$. By part 3 of [Natural numbers in ℝ](#lemma-natural-numbers-in-the-reals), $n = m + j$ or $m = n + j$ for some $j$. In the second case $n \le m$ as just shown, so $m = n = m + 0$, because $\le$ is a {term}`partial order`.

*Part 2.* If $k \le n$, then $k \le n \le n + 1$ by part 1. If $k = n + 1$, then $k \le n + 1$. Conversely, if $k \le n + 1$, then $n + 1 = k + j$ by part 1. If $j = 0$, then $k = n + 1$. Otherwise $j = i + 1$ for some $i$, so $n + 1 = (k + i) + 1$, hence $n = k + i$, since the successor takes distinct values at distinct natural numbers ({term}`natural number`), and $k \le n$ by part 1.

*Part 3.* If $m \le n$, then $n = m + j$ by part 1, and $c(n) = c(m) + c(j) \ge c(m)$ by parts 1 and 2 of Natural numbers in ℝ. If $c(m) \le c(n)$ but not $m \le n$, then $n \le m$, since the order is linear, and $c(n) \le c(m)$ as just shown, so $c(m) = c(n)$ and $m = n$ by part 4 of Natural numbers in ℝ, which contradicts the assumption that $m \le n$ fails.
:::
::::

By part 2 and induction on $n$, the elements of $\{k \in \mathbb N : 1 \le k \le n\}$ are exactly $1, 2, \ldots, n$: there are none for $n = 0$, and the set for $n + 1$ is the set for $n$ together with $n + 1$.

The order of $\mathbb N$ has one more property that the order of $\mathbb R$ lacks: every set of natural numbers with an element has a smallest one. Proofs use it to pick "the first index with some property".

(lemma-least-element-principle)=
::::{prf:lemma} Least element principle {topics}`Least element principle`
:enumerated: false

Every {term}`nonempty <Nonempty set>` {term}`subset` $S$ of $\mathbb N$ has a least element: some $m \in S$ has $m \le k$ for every $k \in S$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Suppose that $S$ has no least element. We show by induction on $n$, which the definition of a {term}`natural number` provides, that no $k \le n$ is in $S$. For $n = 0$: by part 1 of [Order of the natural numbers](#lemma-order-of-natural-numbers), $k \le 0$ means $0 = k + j$, so $k = 0$, since $0$ is no successor ({term}`natural number`); and $0 \notin S$, since $0 \le k$ for every $k$ ([The natural numbers](#interface-natural-numbers)) would make $0$ the least element. Suppose no $k \le n$ is in $S$. By part 2 of Order of the natural numbers, the only other $k \le n + 1$ is $n + 1$. If $n + 1 \in S$, then every $k \in S$ has $n < k$, since the order is linear and $k \le n$ is excluded, so $k = n + j$ with $j \neq 0$, that is, $j = i + 1$ for some $i$, and $n + 1 \le k$ by part 1. So $n + 1$ would be the least element of $S$. Hence no $k \le n + 1$ is in $S$. So $S$ has no elements, which contradicts $S$ being nonempty.
:::
::::

## Integers and rationals

The integers are the differences of natural numbers, and the rational numbers are the quotients of integers by positive natural numbers.

(def-integer)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer
```
:::
::::

For example, $-2 = 1 - 3$ and $5 = 5 - 0$ are integers, and so is every natural number $n = n - 0$.

(lemma-integers)=
::::{prf:lemma} Arithmetic of integers
:enumerated: false

For all {term}`integers <Integer>` $k$ and $l$:

1. $k + l$, $k - l$ and $k \cdot l$ are integers;
2. $k = n$ or $k = -n$ for some {term}`natural number` $n$;
3. if $0 < k$, then $1 \le k$; so if $k < l$, then $k + 1 \le l$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Write $k = a - b$ and $l = a' - b'$ with $a, b, a', b' \in \mathbb N$. The computations below use part 1 of [Natural numbers in ℝ](#lemma-natural-numbers-in-the-reals) to move between sums and products in $\mathbb N$ and in $\mathbb R$, and the laws of [ℝ as an ordered field](#interface-real-ordered-field).

*Part 1.* $k + l = (a + a') - (b + b')$, $k - l = (a + b') - (b + a')$ and $k \cdot l = (a a' + b b') - (a b' + b a')$, and each right side is an integer.

*Part 2.* By part 3 of Natural numbers in ℝ, $a = b + n$ or $b = a + n$ for some $n \in \mathbb N$. In the first case $k = n$, and in the second $k = -n$.

*Part 3.* By part 2, $k = n$ or $k = -n$ with $n \in \mathbb N$. If $k = -n$, then $0 < k$ gives $n < 0$, which contradicts part 2 of Natural numbers in ℝ. So $k = n$, and $n \neq 0$ because $0 < k$, so $1 \le n = k$ by the same part. If $k < l$, then $l - k$ is an integer by part 1, with $0 < l - k$, so $1 \le l - k$.
:::
::::

(def-rational-number)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational number
```
:::
::::

For example, $\tfrac{1}{2}$, $-\tfrac{7}{3}$ and $5 = \tfrac{5}{1}$ are rational numbers. The rational numbers are not all of $\mathbb R$: the [square root](#def-square-root) of $2$, below, is not one, as Euclid's proof shows, although nothing in this book depends on that.

## Suprema and infima {topics}`Least upper bound; uniqueness, Greatest lower bound; existence and uniqueness`

A {term}`least upper bound` of a set of real numbers is unique, so it deserves a name, and completeness also gives greatest lower bounds.

(lemma-suprema-and-infima)=
::::{prf:lemma} Suprema and infima exist
:enumerated: false

Every {term}`subset` $S$ of $\mathbb R$ has at most one {term}`least upper bound` and at most one {term}`greatest lower bound`. If $S$ is {term}`nonempty <Nonempty set>` and {term}`bounded below`, it has a greatest lower bound.

:::{prf:proof}
:enumerated: false
:class: dropdown

If $u$ and $u'$ are least upper bounds of $S$, then $u \le u'$ because $u'$ is an {term}`upper bound`, and $u' \le u$ in the same way, so $u = u'$ because the order of $\mathbb R$ is a {term}`partial order` ([ℝ is an ordered field](#interface-real-ordered-field)). The same argument applies to greatest lower bounds.

If $S$ is nonempty and bounded below by $v$, then $-S := \{x \in \mathbb R : -x \in S\}$ is nonempty and bounded above by $-v$, since $x \le y$ exactly when $-y \le -x$. By [ℝ is complete](#interface-real-completeness), $-S$ has a least upper bound $u$, and then $-u$ is a greatest lower bound of $S$: it is a {term}`lower bound` of $S$, and every lower bound $w$ of $S$ has $-w$ an upper bound of $-S$, so $u \le -w$ and $w \le -u$.
:::
::::

(def-supremum)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-supremum
```
:::
::::

(def-infimum)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-infimum
```
:::
::::

For example, the set $\{x \in \mathbb R : 0 < x < 1\}$ has supremum $1$ and infimum $0$, neither of which is in the set, while $\{x \in \mathbb R : 0 \le x \le 1\}$ contains both. The defining property is used in this form: if $s = \sup S$ and $\varepsilon > 0$, then $s - \varepsilon$ is not an upper bound of $S$, so some $x \in S$ has $s - \varepsilon < x \le s$.

## Intervals

A stretch of the real line without gaps is an interval. Most functions of one real variable in this book are defined on one.

(def-interval)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-interval
```
:::
::::

The intervals with given ends have names and notations of their own. A square bracket says that the end belongs to the interval, and a parenthesis says that it does not.

(def-closed-interval)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-closed interval
```
:::
::::

(def-open-interval)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-open interval
```
:::
::::

(def-half-open-interval)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-half-open interval
```
:::
::::

For example, $[0, 1]$ contains its largest element $1$, while $(0, 1)$ has no largest element: if $0 < t < 1$, then $t < (t + 1)/2 < 1$. The set $\{0, 1\}$ is not an interval, since it misses $\tfrac12$. The next lemma says that there are no intervals besides the ones with a name.

(lemma-forms-of-intervals)=
::::{prf:lemma} Forms of intervals {topics}`Interval; determined by its ends`
:enumerated: false

1. For all real numbers $a$ and $b$, each {term}`closed interval`, {term}`open interval` and {term}`half-open interval` with these ends is an {term}`interval`, and so is $\mathbb R$.
2. Every {term}`nonempty <Nonempty set>` interval $I$ is one of these. If $I$ is {term}`bounded below`, its left end is its {term}`infimum`, and otherwise it has none; if $I$ is {term}`bounded above`, its right end is its {term}`supremum`, and otherwise it has none.

:::{prf:proof}
:enumerated: false
:class: dropdown

Both parts use the laws of [ℝ as an ordered field](#interface-real-ordered-field).

*Part 1.* If $r$ and $s$ satisfy the conditions that define the set, and $r \le t \le s$, then $t$ satisfies them too: $a \le r$ gives $a \le t$, $a < r$ gives $a < t$, and in the same way on the right.

*Part 2.* Let $t$ be a real number that is larger than $\inf I$ if $I$ is bounded below, and smaller than $\sup I$ if $I$ is bounded above; these exist by [Suprema and infima exist](#lemma-suprema-and-infima) and [ℝ is complete](#interface-real-completeness). Then $t$ is neither a {term}`lower bound` nor an {term}`upper bound` of $I$, so some $r, s \in I$ have $r < t < s$, and $t \in I$. So $I$ contains every real number strictly between its ends, it contains none beyond them, and it is determined by which of its ends it contains.
:::
::::

## The Archimedean property {topics}`Archimedean property`

No real number is larger than every natural number. Completeness is what guarantees this: an ordered field can be built in which some elements are larger than every natural number, but none of them is complete.

(theorem-archimedean-property)=
::::{prf:theorem} The Archimedean property
:enumerated: false

For every {term}`real number` $x$, some {term}`natural number` $n$ has $x < n$. So for every real number $\varepsilon > 0$, some natural number $n \ge 1$ has $1/n < \varepsilon$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Suppose that some $x$ has $n \le x$ for every natural number $n$. Then the set $N$ of the real numbers $c(n)$, for $n \in \mathbb N$, is {term}`nonempty <Nonempty set>` and {term}`bounded above` by $x$ ({term}`natural number as a real number`), so it has a {term}`least upper bound` $s$, by [ℝ is complete](#interface-real-completeness). Since $s - 1 < s$, the number $s - 1$ is not an {term}`upper bound` of $N$, so $s - 1 < n$ for some natural number $n$. Then $s < n + 1$, and $n + 1$ is in $N$, which contradicts $s$ being an upper bound of $N$.

For $\varepsilon > 0$, apply the first part to $x := 1/\varepsilon$ to get $n$ with $1/\varepsilon < n$. Then $n > 0$, so $n \ge 1$ by part 2 of [Natural numbers in ℝ](#lemma-natural-numbers-in-the-reals), and multiplying $1/\varepsilon < n$ by the positive number $\varepsilon / n$ gives $1/n < \varepsilon$, by the laws of [ℝ as an ordered field](#interface-real-ordered-field).
:::
::::

## Floors

Every real number lies between two consecutive integers.

(theorem-floor)=
::::{prf:theorem} Floors exist
:enumerated: false

For every {term}`real number` $x$, exactly one {term}`integer` $k$ has $k \le x < k + 1$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Existence.* By [the Archimedean property](#theorem-archimedean-property), some natural number $m$ has $-x < m$, so the integer $-m$ has $-m \le x$, and the set $S$ of the integers $k$ with $k \le x$ is {term}`nonempty <Nonempty set>`. It is {term}`bounded above` by $x$, so it has a {term}`least upper bound` $s$, by [ℝ is complete](#interface-real-completeness). As $s - 1$ is not an {term}`upper bound` of $S$, some $k \in S$ has $s - 1 < k$. Then $k \le x$. If $x \ge k + 1$, then $k + 1 \in S$ by part 1 of [Arithmetic of integers](#lemma-integers), and $k + 1 > s$, which contradicts $s$ being an upper bound of $S$. So $x < k + 1$.

*Uniqueness.* Suppose that integers $k$ and $l$ both have the property, and that $k < l$. Then $k + 1 \le l$ by part 3 of Arithmetic of integers, and $l \le x < k + 1$, a contradiction. In the same way, $l < k$ is impossible, so $k = l$, since the order of [ℝ as an ordered field](#interface-real-ordered-field) is linear.
:::
::::

(def-floor)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-floor
```
:::
::::

[Floors exist](#theorem-floor) is what makes this definition name exactly one integer. For example, $\lfloor 2.5 \rfloor = 2$, $\lfloor 3 \rfloor = 3$ and $\lfloor -0.5 \rfloor = -1$.

## Rationals between every two reals {topics}`Rational number; density in the real numbers`

(theorem-rationals-dense)=
::::{prf:theorem} The rationals are dense
:enumerated: false

For all {term}`real numbers <Real number>` $x < y$, some {term}`rational number` $q$ has $x < q < y$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By [the Archimedean property](#theorem-archimedean-property), some natural number $n \ge 1$ has $1/n < y - x$. Let $k := \lfloor n x \rfloor + 1$, an integer by part 1 of [Arithmetic of integers](#lemma-integers) ({term}`floor`), so $k - 1 \le nx < k$ by [Floors exist](#theorem-floor). Dividing by $n > 0$, $x < k/n$ and $k/n \le x + 1/n < y$. So $q := k/n$ is a {term}`rational number` with $x < q < y$. The divisions and inequalities use the laws of [ℝ as an ordered field](#interface-real-ordered-field).
:::
::::

## Square roots

Every nonnegative real number has exactly one nonnegative square root. We build it as the least upper bound of the numbers whose square is not too big, as the introduction of this book did for $\sqrt 2$.

(theorem-square-roots)=
::::{prf:theorem} Square roots exist
:enumerated: false

For every {term}`real number` $a \ge 0$, exactly one real number $b \ge 0$ has $b^2 = a$ ({term}`power`).

:::{prf:proof}
:enumerated: false
:class: dropdown

The algebra and inequalities below use the laws of [ℝ as an ordered field](#interface-real-ordered-field), including: for $0 \le u$ and $0 \le v$, $u < v$ exactly when $u^2 < v^2$.

*Uniqueness.* If $b, b' \ge 0$ and $b^2 = b'^2 = a$, then $(b - b')(b + b') = b^2 - b'^2 = 0$, so $b = b'$ or $b + b' = 0$. In the second case $b = -b' \le 0 \le b$, so $b = 0 = b'$.

*Existence.* Let $S := \{t \in \mathbb R : 0 \le t \text{ and } t^2 \le a\}$. It contains $0$, and it is {term}`bounded above` by $a + 1$: if $t > a + 1$, then $t^2 > (a + 1)^2 = a^2 + 2a + 1 > a$. So $S$ has a {term}`least upper bound` $b \ge 0$, by [ℝ is complete](#interface-real-completeness). We show that $b^2 = a$ by ruling out the two other cases.

If $b^2 < a$, let $h := \min\big(1, (a - b^2)/(2b + 1)\big) > 0$ ({term}`minimum`). Then $(b + h)^2 = b^2 + h(2b + h) \le b^2 + h(2b + 1) \le b^2 + (a - b^2) = a$, so $b + h \in S$, which contradicts $b$ being an {term}`upper bound` of $S$.

If $b^2 > a$, then $b > 0$, since $b = 0$ would give $0 > a$. Let $h := (b^2 - a)/(2b) > 0$. Then $b - h = (b^2 + a)/(2b) > 0$. For every $t \in S$, $t^2 \le a = b^2 - 2bh < b^2 - 2bh + h^2 = (b - h)^2$, and since $t \ge 0$ and $b - h > 0$, this gives $t < b - h$. So $b - h$ is an upper bound of $S$ smaller than $b$, which contradicts $b$ being the least upper bound.
:::
::::

(def-square-root)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-square root
```
:::
::::

For example, $\sqrt 9 = 3$, since $3 \ge 0$ and $3^2 = 9$, and $\sqrt{0} = 0$. The number $-3$ also has square $9$, but it is not $\sqrt 9$, because the definition asks for the nonnegative one. For $a, b \ge 0$, $\sqrt{a b} = \sqrt a \sqrt b$, since $\sqrt a \sqrt b \ge 0$ and $(\sqrt a \sqrt b)^2 = a b$, and $\sqrt{a^2} = |a|$ for every real number $a$ ({term}`absolute value`), by the uniqueness in [Square roots exist](#theorem-square-roots).
