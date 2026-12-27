---
title: The integral
subtitle: Integrals of simple and nonnegative functions, the monotone and dominated convergence theorems, and integrable functions
label: page-the-integral
# subject: Measure theory
description: "The integral with respect to a measure: simple functions and their integrals, the integral of a nonnegative function as a least upper bound, monotonicity, approximation by simple functions, the monotone convergence theorem, linearity, integrals of infinite sums, Fatou's lemma, null sets, image measures, integrable functions and their integrals, and the dominated convergence theorem."
---

The integral of a function adds up its values, each weighted by the size of the set where it is taken. For a function with finitely many values, a *simple function*, this is a finite sum. For every other nonnegative function, we approximate it from below by simple functions and take the least upper bound of their integrals. This page builds that integral, proves the two theorems that make it usable, the monotone convergence theorem and the dominated convergence theorem, and the linearity of the integral.

Throughout, $\mu$ is a {term}`measure` on a {term}`measurable space` $(\Omega, \mathcal F)$, and a law of the ordered field $\mathbb R$ is cited as [ℝ is an ordered field](#interface-real-ordered-field).

## Simple functions

(def-simple-function)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-simple function
```
:::
::::

(def-integral-of-simple-function)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integral of a simple function
```
:::
::::

For example, for Lebesgue measure $\lambda$ on $\mathbb R$, the function $s := 2 \cdot 1_{\{0 \le t \le 3\}}$ ({term}`indicator function`) has range $\{0, 2\}$ and $\int s \, d\lambda = 2 \lambda(\{0 \le t \le 3\}) = 2 \cdot 3 = 6$, the area of a rectangle of height $2$ and width $3$. The value $0$ is left out of the sum, so the infinite length of the set where $s = 0$ does no harm.

(lemma-simple-integrals)=
::::{prf:lemma} Integrals of simple functions {topics}`Simple function; integral`
:enumerated: false

Let $s$ and $t$ be nonnegative {term}`simple functions <Simple function>` ({term}`integral of a simple function`).

1. *(any partition)* If $E_1, \ldots, E_k \in \mathcal F$ are pairwise disjoint with union $\Omega$, and $c_1, \ldots, c_k \ge 0$ are real numbers with $s = c_j$ on $E_j$ for every $j$, then $\int s \, d\mu$ is $\infty$ if some $j$ has $c_j > 0$ and $\mu(E_j) = \infty$, and otherwise $\int s \, d\mu = \sum_{j \le k, \, c_j > 0} c_j \mu(E_j)$.
2. $s + t$ and $a s$, for a real number $a \ge 0$, are nonnegative simple functions, with $\int (s + t) \, d\mu = \int s \, d\mu + \int t \, d\mu$ and $\int a s \, d\mu = a \int s \, d\mu$ ({term}`extended nonnegative real addition`, {term}`extended nonnegative real multiplication`).
3. If $s \le t$, then $\int s \, d\mu \le \int t \, d\mu$; and $\int 1_E \, d\mu = \mu(E)$ for every $E \in \mathcal F$ ({term}`indicator function`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Write $A_a := s^{-1}[\{a\}]$ for $a \in \operatorname{ran} s$ ({term}`preimage`, {term}`range`).

*Part 1.* For $a \in \operatorname{ran} s$ with $a > 0$, $A_a$ is the disjoint union of the $E_j$ with $c_j = a$, so $\mu(A_a) = \sum_{j : c_j = a} \mu(E_j)$, by part 1 of [Properties of measures](#lemma-measure-properties). If some $c_j > 0$ has $\mu(E_j) = \infty$, then either $E_j = \emptyset$, impossible since $\mu(\emptyset) = 0$, or $c_j \in \operatorname{ran} s$ and $\mu(A_{c_j}) = \infty$, so both sides are $\infty$. Otherwise all these measures are real, and

$$\sum_{a \in \operatorname{ran} s, \, a > 0} a \, \mu(A_a) = \sum_{a > 0} \sum_{j : c_j = a} c_j \mu(E_j) = \sum_{j : c_j > 0} c_j \mu(E_j),$$

by exchanging the two finite sums with part 4 of the [laws of finite sums](#interface-finite-sum-laws) and [Picking one term](#interface-picking-one-term), since each $j$ with $c_j > 0$ and $E_j \neq \emptyset$ has $c_j \in \operatorname{ran} s$, and each $E_j = \emptyset$ contributes $0$.

*Part 2.* List $\operatorname{ran} s$ as $a_1, \ldots, a_p$ and $\operatorname{ran} t$ as $b_1, \ldots, b_q$ ({term}`finite set`), and let $E_{ij} := A_{a_i} \cap t^{-1}[\{b_j\}]$, which are pairwise disjoint, in $\mathcal F$ by [Operations in a σ-algebra](#lemma-sigma-algebra-intersection), and cover $\Omega$; [Splitting a sum](#lemma-splitting-sums) lists them as $pq$ sets. The functions $s + t$ and $as$ take the values $a_i + b_j$ and $a a_i$ on $E_{ij}$, so they have finite ranges and measurable level sets, and part 1 applies to $s$, $t$, $s + t$ and $as$ with these sets. If all the sets with a positive coefficient have real measure, $\sum_{i, j} (a_i + b_j) \mu(E_{ij}) = \sum_{i, j} a_i \mu(E_{ij}) + \sum_{i, j} b_j \mu(E_{ij})$ by the laws of finite sums. Otherwise some $E_{ij}$ with $a_i + b_j > 0$ has measure $\infty$, so $a_i > 0$ or $b_j > 0$, and both sides are $\infty$. The claim for $as$ is the same argument.

*Part 3.* With the sets $E_{ij}$ of part 2, every nonempty $E_{ij}$ has $a_i \le b_j$, so the sum of part 1 for $s$ is at most that for $t$, term by term, and the infinite cases are as in part 2. For $1_E$, part 1 with the sets $E$ and $\Omega \setminus E$ and the values $1$ and $0$ gives $\mu(E)$.
:::
::::

## The integral of a nonnegative function

(def-lebesgue-integral)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-lebesgue integral
```
:::
::::

The least upper bound exists by [Order and least upper bounds of [0, ∞]](#lemma-extended-nonnegative-real-least-upper-bounds), and it can be $\infty$. For example, for Lebesgue measure on $\mathbb R$, $\int 1 \, d\lambda = \infty$, since the simple functions $1_{\{0 \le t \le N\}}$ lie below $1$ and have integrals $N$. We write $\int f(\omega) \, d\mu(\omega)$ for $\int f \, d\mu$ when the formula for $f$ is long.

(lemma-integral-monotone)=
::::{prf:lemma} Monotonicity of the integral {topics}`Lebesgue integral; laws`
:enumerated: false

Let $f, g : \Omega \to [0, \infty]$ with $f(\omega) \le g(\omega)$ for every $\omega \in \Omega$. Then $\int f \, d\mu \le \int g \, d\mu$ ({term}`Lebesgue integral`). For a nonnegative {term}`simple function` $s$, the two meanings of $\int s \, d\mu$ agree ({term}`integral of a simple function`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Every simple function below $f$ is below $g$, by the transitivity of the {term}`extended nonnegative real order` ([Order and least upper bounds of [0, ∞]](#lemma-extended-nonnegative-real-least-upper-bounds)), so the set whose least upper bound is $\int f \, d\mu$ is contained in the one for $\int g \, d\mu$. For a simple $s$, its simple integral is in the set for $s$, and is an upper bound of that set by part 3 of [Integrals of simple functions](#lemma-simple-integrals), so it is the least upper bound.
:::
::::

Every measurable nonnegative function is the limit of an increasing sequence of simple functions: round its values down to the nearest multiple of $1/2^n$, and cut them off at $n$.

(lemma-simple-approximation)=
::::{prf:lemma} Approximation by simple functions {topics}`Simple function; approximation by`
:enumerated: false

For every {term}`measurable function to the extended nonnegative reals` $f$ on $\Omega$, the functions

$$s_n(\omega) := \begin{cases} \lfloor 2^n f(\omega) \rfloor / 2^n & \text{if } f(\omega) < n, \\ n & \text{otherwise} \end{cases}$$

are nonnegative {term}`simple functions <Simple function>` with $s_n \le s_{n + 1} \le f$ for every $n$, and $\sup_n s_n(\omega) = f(\omega)$ for every $\omega$ ({term}`floor`, {term}`power`, {term}`extended nonnegative real order`).

:::{prf:proof}
:enumerated: false
:class: dropdown

The values of $s_n$ are $k/2^n$ for the integers $0 \le k < n 2^n$, and $n$. Its level sets are $\{k/2^n \le f < (k + 1)/2^n\} \cap \{f < n\}$ and $\{n \le f\}$, which are in $\mathcal F$ by part 3 of [Measurable functions with values in [0, ∞]](#lemma-extended-measurability) and [Operations in a σ-algebra](#lemma-sigma-algebra-intersection). So $s_n$ is simple, and $s_n \le f$ by [Floors exist](#theorem-floor). Since $\lfloor 2x \rfloor \ge 2 \lfloor x \rfloor$, rounding down to a multiple of $1/2^{n + 1}$ gives at least as much as rounding down to a multiple of $1/2^n$, so $s_n \le s_{n + 1}$, also when the cutoff applies, since $n \le n + 1$. If $f(\omega)$ is real, then for $n > f(\omega)$, $0 \le f(\omega) - s_n(\omega) < 1/2^n$, which goes to $0$ by [Standard limits](#lemma-standard-limits), so $\sup_n s_n(\omega) = f(\omega)$ by part 3 of [Arithmetic of [0, ∞]](#lemma-extended-arithmetic). If $f(\omega) = \infty$, then $s_n(\omega) = n$, whose supremum is $\infty$ by [the Archimedean property](#theorem-archimedean-property).
:::
::::

## The monotone convergence theorem

The integral of the limit of an increasing sequence of nonnegative functions is the limit of their integrals. This is the theorem that makes the integral useful: it lets us compute integrals by approximation.

(theorem-monotone-convergence)=
::::{prf:theorem} Monotone convergence theorem {topics}`Monotone convergence theorem, Lebesgue integral; limits`
:enumerated: false

Let $f_0, f_1, \ldots$ be {term}`measurable functions to the extended nonnegative reals <Measurable function to the extended nonnegative reals>` on $\Omega$ with $f_n(\omega) \le f_{n + 1}(\omega)$ for every $n$ and $\omega$, and let $f(\omega) := \sup_n f_n(\omega)$. Then $f$ is measurable, and $\int f \, d\mu = \sup_n \int f_n \, d\mu$ ({term}`Lebesgue integral`).

:::{prf:proof}
:enumerated: false
:class: dropdown

$f$ is measurable by part 2 of [Measurable functions with values in [0, ∞]](#lemma-extended-measurability). By [Monotonicity of the integral](#lemma-integral-monotone), $\int f_n \le \int f_{n + 1} \le \int f$, so $L := \sup_n \int f_n \le \int f$. For the other inequality it suffices that $\int s \le L$ for every simple $s$ with $0 \le s \le f$, by the definition of the {term}`Lebesgue integral`.

Fix such an $s$ and a real number $0 < c < 1$. Let $E_n := \{\omega : c \, s(\omega) \le f_n(\omega)\}$, which is in $\mathcal F$ because $c s$ takes finitely many values $c a$ on the sets $A_a := s^{-1}[\{a\}]$, and $E_n \cap A_a = A_a \cap \{ca \le f_n\}$. The sets $E_n$ increase with $n$, and their union is $\Omega$: if $s(\omega) = 0$, then $\omega \in E_0$; otherwise $c\, s(\omega) < s(\omega) \le f(\omega) = \sup_n f_n(\omega)$, so some $f_n(\omega) \ge c \, s(\omega)$. Now $c \, s \, 1_{E_n} \le f_n$, so by part 1 of [Integrals of simple functions](#lemma-simple-integrals) and Monotonicity of the integral,

$$\int f_n \ge \int c\, s \, 1_{E_n} = c \sum_{a \in \operatorname{ran} s, \, a > 0} a \, \mu(A_a \cap E_n)$$

(with the convention that the right side is $\infty$ if one of its terms is). By part 3 of [Properties of measures](#lemma-measure-properties), $\mu(A_a \cap E_n)$ increases to $\mu(A_a)$, and by part 3 of [Arithmetic of [0, ∞]](#lemma-extended-arithmetic), the right side increases to $c \int s$. So $L \ge c \int s$ for every $0 < c < 1$, and hence $L \ge \int s$: if $\int s$ is real, because $c \int s \to \int s$ as $c = 1 - 1/(k + 2) \to 1$, by part 6 of [the limit laws](#theorem-limit-laws); and if $\int s = \infty$, because then $c \int s = \infty$.
:::
::::

(lemma-linearity-of-integral)=
::::{prf:lemma} Linearity of the integral {topics}`Lebesgue integral; linearity`
:enumerated: false

Let $f, g : \Omega \to [0, \infty]$ be {term}`measurable <Measurable function to the extended nonnegative reals>`, and let $a, b \ge 0$ be real numbers. Then $af + bg$ is measurable and

$$\int (a f + b g) \, d\mu = a \int f \, d\mu + b \int g \, d\mu$$

({term}`Lebesgue integral`, {term}`extended nonnegative real addition`, {term}`extended nonnegative real multiplication`). For every real number $c \ge 0$, $\int c \, d\mu = c \, \mu(\Omega)$; for a {term}`probability measure` $\mu$, $\int c \, d\mu = c$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By [Approximation by simple functions](#lemma-simple-approximation), $f = \sup_n s_n$ and $g = \sup_n t_n$ for increasing sequences of nonnegative simple functions. Then $a s_n + b t_n$ is simple and increases to $a f + b g$, by part 3 of [Arithmetic of [0, ∞]](#lemma-extended-arithmetic), so $af + bg$ is measurable by part 2 of [Measurable functions with values in [0, ∞]](#lemma-extended-measurability), and the [Monotone convergence theorem](#theorem-monotone-convergence), applied three times, with part 2 of [Integrals of simple functions](#lemma-simple-integrals) and part 3 of Arithmetic of [0, ∞], gives

$$\int (af + bg) = \sup_n \Big( a \int s_n + b \int t_n \Big) = a \sup_n \int s_n + b \sup_n \int t_n = a \int f + b \int g.$$

The constant $c$ is the simple function $c \, 1_\Omega$, whose integral is $c \, \mu(\Omega)$ by part 1 of Integrals of simple functions.
:::
::::

(theorem-integral-of-a-sum-of-functions)=
::::{prf:theorem} Sums of nonnegative functions and Fatou's lemma {topics}`Fatou's lemma, Lebesgue integral; of an infinite sum, Monotone convergence theorem; for series`
:enumerated: false

Let $f_0, f_1, \ldots$ be {term}`measurable functions to the extended nonnegative reals <Measurable function to the extended nonnegative reals>` on $\Omega$ ({term}`Lebesgue integral`).

1. $\int \sum_n f_n \, d\mu = \sum_n \int f_n \, d\mu$ ({term}`infinite sum <Infinite sum of extended nonnegative reals>`).
2. *Fatou's lemma.* Let $g_n(\omega) := \inf_{k \ge n} f_k(\omega)$, the {term}`greatest lower bound` in $[0, \infty]$. Then $\int \sup_n g_n \, d\mu \le \sup_n \inf_{k \ge n} \int f_k \, d\mu$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* The partial sums $f_0 + \cdots + f_{N - 1}$ increase with $N$ to $\sum_n f_n$, and their integrals are the partial sums of $\sum_n \int f_n$, by [Linearity of the integral](#lemma-linearity-of-integral) and induction. The [Monotone convergence theorem](#theorem-monotone-convergence) gives the claim.

*Part 2.* The infima exist by [Order and least upper bounds of [0, ∞]](#lemma-extended-nonnegative-real-least-upper-bounds). For a real $t \ge 0$, $g_n(\omega) \le t$ exactly when for every $j \in \mathbb N$ some $k \ge n$ has $f_k(\omega) \le t + 1/(j + 1)$. So $\{g_n \le t\} = \bigcap_j \bigcup_{k \ge n} \{f_k \le t + 1/(j + 1)\}$, and $g_n$ is measurable by [Operations in a σ-algebra](#lemma-sigma-algebra-intersection). The $g_n$ increase with $n$, so $\int \sup_n g_n = \sup_n \int g_n$ by the Monotone convergence theorem. For every $k \ge n$, $g_n \le f_k$, so $\int g_n \le \int f_k$ by [Monotonicity of the integral](#lemma-integral-monotone), and hence $\int g_n \le \inf_{k \ge n} \int f_k$.
:::
::::

The number $\sup_n \inf_{k \ge n} x_k$ is called the *limit inferior* of a sequence in $[0, \infty]$, so Fatou's lemma says that the integral of the limit inferior is at most the limit inferior of the integrals. The inequality can be strict: for Lebesgue measure on $\mathbb R$ and $f_n := 1_{\{n \le t \le n + 1\}}$, every integral is $1$, but at each point $f_n$ is $0$ from some $n$ on, so the left side is $0$.

A null set does not affect integrals, whatever values a function takes there, even $\infty$.

(theorem-null-sets-and-integrals)=
::::{prf:theorem} Null sets and integrals {topics}`Null set; and integrals, Almost everywhere; and integrals`
:enumerated: false

Let $f$ and $g$ be {term}`measurable functions to the extended nonnegative reals <Measurable function to the extended nonnegative reals>` on $\Omega$ ({term}`Lebesgue integral`, {term}`almost everywhere`, {term}`null set`).

1. $\int f \, d\mu = 0$ exactly when $f = 0$ almost everywhere.
2. If $f = g$ almost everywhere, then $\int f \, d\mu = \int g \, d\mu$.
3. If $\int f \, d\mu < \infty$, then $f < \infty$ almost everywhere.

:::{prf:proof}
:enumerated: false
:class: dropdown

The sets below are in $\mathcal F$ by part 3 of [Measurable functions with values in [0, ∞]](#lemma-extended-measurability). We use [Monotonicity of the integral](#lemma-integral-monotone) and [Linearity of the integral](#lemma-linearity-of-integral), and $\int 1_A \, d\mu = \mu(A)$, which is part 3 of [Integrals of simple functions](#lemma-simple-integrals) ({term}`indicator function`).

*Part 1.* Let $A_n := \{f \ge 1/(n + 1)\}$. Then $1_{A_n} \le (n + 1) f$, so $\mu(A_n) \le (n + 1) \int f$. If $\int f = 0$, every $A_n$ is a null set, and so is their union $\{\omega : f(\omega) \neq 0\}$, by part 4 of [Properties of measures](#lemma-measure-properties). Conversely, let $f = 0$ outside a null set $N$, and let $s$ be a {term}`simple function` with $0 \le s \le f$. Then $s \le c \, 1_N$, where $c$ is the largest value of $s$, so $\int s \le c \, \mu(N) = 0$. The {term}`least upper bound` of these integrals is $\int f = 0$.

*Part 2.* Let $f = g$ outside a null set $N$. Then $f = f \, 1_{\Omega \setminus N} + f \, 1_N$, and $\int f \, 1_N = 0$ by part 1. So $\int f = \int f \, 1_{\Omega \setminus N} = \int g \, 1_{\Omega \setminus N} = \int g$, by the same argument for $g$.

*Part 3.* Let $A := \{f = \infty\}$. For every $n \in \mathbb N$, $n \, 1_A \le f$, so $n \, \mu(A) \le \int f$. If $\int f$ is real, then $\mu(A) = 0$, since otherwise $n \, \mu(A)$ exceeds $\int f$ for large $n$, by [the Archimedean property](#theorem-archimedean-property).
:::
::::

For example, the function that is $1$ on $\mathbb Q$ and $0$ elsewhere has integral $0$ for Lebesgue measure, although it has no Riemann integral on $[0, 1]$.

A function $T$ from one measurable space to another carries a measure along: the size of a set of values is the size of the set where $T$ takes them. Integrals follow.

(def-image-measure)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-image measure
```
:::
::::

For example, for the measure $\mu$ of a fair die and $T(\omega) := 0$ or $1$ according to whether $\omega$ is even or odd, $T_*\mu$ gives $\{0\}$ and $\{1\}$ the measure $\tfrac12$ each.

(theorem-image-measure)=
::::{prf:theorem} Integrals for an image measure {topics}`Image measure; integrals, Integration by substitution; for measures`
:enumerated: false

In the setting of the definition of the {term}`image measure`, $T_*\mu$ is a {term}`measure` on $\mathcal G$, and $\int g \circ T \, d\mu = \int g \, d(T_*\mu)$ for every measurable $g : \Lambda \to [0, \infty]$ ({term}`measurable function to the extended nonnegative reals`, {term}`Lebesgue integral`).

:::{prf:proof}
:enumerated: false
:class: dropdown

{term}`Preimages <Preimage>` of disjoint sets are disjoint, and the preimage of a union is the union of the preimages, so $T_*\mu$ is a measure. The function $g \circ T$ is measurable, since $\{g \circ T \le t\} = T^{-1}[\{g \le t\}]$. For $g = 1_B$ with $B \in \mathcal G$, $g \circ T = 1_{T^{-1}[B]}$ ({term}`indicator function`), so both sides are $\mu(T^{-1}[B])$, by part 3 of [Integrals of simple functions](#lemma-simple-integrals). For a nonnegative {term}`simple function` $g$, the claim follows by part 2 of that lemma. For every other $g$, take simple $s_k$ increasing to $g$, by [Approximation by simple functions](#lemma-simple-approximation). Then $s_k \circ T$ increases to $g \circ T$, and the [Monotone convergence theorem](#theorem-monotone-convergence) gives the claim.
:::
::::

Integrals over part of the space, such as an integral from $0$ to $\infty$, restrict the function first.

(def-integral-over-a-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integral over a set
```
:::
::::

For example, for Lebesgue measure on $\mathbb R$, $\int_0^3 2 \, dt = \int 2 \cdot 1_{\{0 \le t \le 3\}} \, d\lambda = 6$. By the [Monotone convergence theorem](#theorem-monotone-convergence), $\int_0^\infty f(t) \, dt = \sup_N \int_0^N f(t) \, dt$ for every measurable $f \ge 0$, since $f \, 1_{\{0 \le t \le N\}}$ increases to $f \, 1_{\{0 \le t\}}$.

## Integrable functions

A real function can take negative values, so its integral can't be the least upper bound of the integrals of simple functions below it. Instead we split the function into its positive and negative parts, which are nonnegative, and subtract their integrals, as long as both are finite.

(def-positive-part)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-positive part
```
:::
::::

(def-negative-part)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-negative part
```
:::
::::

(def-integrable-function)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integrable function
```
:::
::::

(lemma-positive-and-negative-parts)=
::::{prf:lemma} Positive and negative parts {topics}`Integrable function; positive and negative parts, Absolute value; by positive and negative parts`
:enumerated: false

Let $X : \Omega \to \mathbb R$ be a {term}`measurable function`. Then $X^+$ and $X^-$ ({term}`positive part`, {term}`negative part`) are measurable, and for every $\omega \in \Omega$,

$$X(\omega) = X^+(\omega) - X^-(\omega), \qquad |X(\omega)| = X^+(\omega) + X^-(\omega), \qquad 0 \le X^\pm(\omega) \le |X(\omega)|.$$

If $X$ is an {term}`integrable function`, then $\int X^+ \, d\mu$ and $\int X^- \, d\mu$ are real numbers.

:::{prf:proof}
:enumerated: false
:class: dropdown

$X^+ = \max(X, 0)$ and $X^- = \max(-X, 0)$ are measurable by [Sums, products and maxima of measurable functions](#lemma-measurable-function-arithmetic). For $r := X(\omega)$, either $0 \le r$, and then $\max(r, 0) = r$, $\max(-r, 0) = 0$ and $|r| = r$; or $r < 0$, and then $\max(r, 0) = 0$, $\max(-r, 0) = -r = |r|$ ([Excluded middle](#interface-excluded-middle), [ℝ is an ordered field](#interface-real-ordered-field)). If $X$ is integrable, then $\int X^\pm \le \int |X| < \infty$ by [Monotonicity of the integral](#lemma-integral-monotone), and an element of $[0, \infty]$ below $\infty$ is real.
:::
::::

(def-integral-of-an-integrable-function)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integral of an integrable function
```
:::
::::

For a nonnegative integrable $X$, $X^- = 0$, and this integral is the {term}`Lebesgue integral` of $X$. For example, $X(t) := t \, 1_{\{-1 \le t \le 1\}}$ is integrable for Lebesgue measure, and its positive and negative parts are mirror images with integral $\tfrac12$ each (computed by the [fundamental theorem of calculus](#theorem-fundamental-theorem-of-calculus)), so $\int X \, d\lambda = 0$.

(theorem-integral-laws)=
::::{prf:theorem} Laws of the integral {topics}`Integral of an integrable function; laws, Triangle inequality; for integrals`
:enumerated: false

Let $X$ and $Y$ be {term}`integrable functions <Integrable function>` and $c$ a real number ({term}`integral of an integrable function`).

1. $X + Y$ and $c X$ are integrable, with $\int (X + Y) \, d\mu = \int X \, d\mu + \int Y \, d\mu$ and $\int c X \, d\mu = c \int X \, d\mu$.
2. If $X \le Y$, then $\int X \, d\mu \le \int Y \, d\mu$; and $\left|\int X \, d\mu\right| \le \int |X| \, d\mu$.
3. A measurable $Z : \Omega \to \mathbb R$ with $|Z| \le g$ for an integrable $g$ is integrable. If $\mu(\Omega)$ is finite, every bounded measurable function is integrable; for a {term}`probability measure` $\mu$, the constant $c$ has $\int c \, d\mu = c$.

:::{prf:proof}
:enumerated: false
:class: dropdown

All the functions below are measurable by [Sums, products and maxima of measurable functions](#lemma-measurable-function-arithmetic), and two functions with the same values are equal by [Function extensionality](#interface-function-extensionality). The integrals of nonnegative functions are combined with [Linearity of the integral](#lemma-linearity-of-integral) and [Monotonicity of the integral](#lemma-integral-monotone).

*Part 3.* $\int |Z| \le \int g < \infty$. A bounded function, $|Z| \le B$, has $\int |Z| \le B \mu(\Omega)$. For a probability measure, $\int c = \int c^+ - \int c^- = c^+ - c^- = c$, by [Positive and negative parts](#lemma-positive-and-negative-parts).

*Part 1.* $|X + Y| \le |X| + |Y|$ and $|cX| = |c| |X|$, so part 3 gives integrability. With $Z := X + Y$, [Positive and negative parts](#lemma-positive-and-negative-parts) gives $Z^+ + X^- + Y^- = Z^- + X^+ + Y^+$, an equation between nonnegative functions with real integrals; Linearity of the integral turns it into an equation between real numbers, which rearranges to $\int Z = \int X + \int Y$. For $c \ge 0$, $(cX)^\pm = c X^\pm$; for $c < 0$, $(cX)^+ = (-c) X^-$ and $(cX)^- = (-c) X^+$; in both cases Linearity of the integral gives $\int cX = c \int X$.

*Part 2.* $Y - X \ge 0$ is integrable by part 1, so $\int Y - \int X = \int (Y - X) = \int (Y - X)^+ \ge 0$. And $-|X| \le X \le |X|$ gives $-\int |X| \le \int X \le \int |X|$.
:::
::::

## The dominated convergence theorem {topics}`Dominated convergence theorem, Integral of an integrable function; limits`

If a sequence of functions converges at every point, and all of them stay below one integrable function, then their integrals converge to the integral of the limit.

(theorem-dominated-convergence)=
::::{prf:theorem} Dominated convergence theorem
:enumerated: false

Let $X_0, X_1, \ldots$ and $X$ be measurable functions $\Omega \to \mathbb R$ with $X_n(\omega) \to X(\omega)$ for every $\omega$ ({term}`convergent sequence`), and let $g$ be an {term}`integrable function` with $|X_n| \le g$ for every $n$. Then $X$ is integrable and $\int X_n \, d\mu \to \int X \, d\mu$ ({term}`integral of an integrable function`).

:::{prf:proof}
:enumerated: false
:class: dropdown

$|X| \le g$ by part 6 of [the limit laws](#theorem-limit-laws), so $X$ is integrable by part 3 of [Laws of the integral](#theorem-integral-laws). For each $\omega$, let $I_n(\omega)$ and $S_n(\omega)$ be the infimum and supremum of $\{X_k(\omega) : k \ge n\}$, which lie between $-g(\omega)$ and $g(\omega)$ and converge to $X(\omega)$ by [Tails of a convergent sequence](#lemma-tails-of-convergent-sequences). They are measurable, since $\{S_n \le t\} = \bigcap_{k \ge n} \{X_k \le t\}$ and likewise for $I_n$ ([Operations in a σ-algebra](#lemma-sigma-algebra-intersection), [Tests for measurability](#lemma-measurability-tests)). The functions $g + I_n$ and $g - S_n$ are nonnegative and increase with $n$, to $g + X$ and $g - X$, so by the [Monotone convergence theorem](#theorem-monotone-convergence) and part 3 of [Arithmetic of [0, ∞]](#lemma-extended-arithmetic), $\int (g + I_n) \to \int (g + X)$ and $\int (g - S_n) \to \int (g - X)$, all real. By part 1 of Laws of the integral, $\int I_n \to \int X$ and $\int S_n \to \int X$. Since $I_n \le X_n \le S_n$, part 2 of Laws of the integral and part 7 of the limit laws give $\int X_n \to \int X$.
:::
::::

The bound by one integrable function $g$ cannot be left out: the functions $1_{\{n \le t \le n + 1\}}$ converge to $0$ at every point, but their integrals for Lebesgue measure are all $1$. It is enough that the hypotheses hold almost everywhere, since by part 2 of [Null sets and integrals](#theorem-null-sets-and-integrals) all the functions can be replaced by $0$ on a null set.
