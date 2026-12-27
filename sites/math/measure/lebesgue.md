---
title: Lebesgue measure
subtitle: Length, area and volume; iterated integrals; substitutions; the fundamental theorem of calculus; the area of a disk and the Gaussian integral
label: page-lebesgue-measure
# subject: Measure theory
description: "Lebesgue measure on ℝ and ℝⁿ, its translation and dilation rules, Tonelli's theorem for iterated integrals, linear substitutions with a triangular matrix, the fundamental theorem of calculus, the integrals of e⁻ᵘ and u e⁻ᵘ, the agreement with the Riemann integral, the area π of the unit disk, and the Gaussian integral ∫ exp(−½ (x − m)ᵀ P⁻¹ (x − m)) dx = √det(2πP)."
---

Lebesgue measure gives each Borel set of real numbers its length, each Borel set of the plane its area, and each Borel set of $\mathbb R^n$ its volume. Probability densities, the language of the [Bayesian derivation](#page-bayesian-filter) of the Kalman filter, are functions whose integrals with respect to Lebesgue measure are probabilities. This page defines Lebesgue measure, computes the integrals the derivation needs, and ends with the Gaussian integral, the normalizing constant of the Gaussian density.

## Length

The length of an [interval](#def-interval) is the distance between its ends. To extend length to other sets of real numbers, we cover a set by countably many open intervals and add up their lengths. The covers of the set give many such sums, and the greatest lower bound of the sums is the size of the set, seen from outside.

(def-lebesgue-outer-measure)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-lebesgue outer measure
```
:::
::::

For example, $\{0 \le t \le 1\}$ is covered by the interval $(-\varepsilon, 1 + \varepsilon)$ together with intervals of the lengths $\varepsilon/2, \varepsilon/4, \varepsilon/8, \ldots$, so $\lambda^*(\{0 \le t \le 1\}) \le 1 + 3\varepsilon$ for every $\varepsilon > 0$, and hence $\lambda^*(\{0 \le t \le 1\}) \le 1$. The next lemma shows that it is exactly $1$. This is less obvious than it looks: it says that no clever choice of infinitely many tiny intervals can cover $[0, 1]$ with a total length below $1$. For the rational numbers in $[0, 1]$ there is such a choice, since there are only countably many of them.

(lemma-lebesgue-outer-measure)=
::::{prf:lemma} Lebesgue outer measure {topics}`Outer measure; of Lebesgue, Interval; length`
:enumerated: false

Let $\lambda^*$ be the {term}`Lebesgue outer measure`.

1. $\lambda^*$ is an {term}`outer measure` on $\mathbb R$.
2. For real numbers $a \le b$, the intervals $[a, b]$, $(a, b)$, $[a, b)$ and $(a, b]$ ({term}`closed interval`, {term}`open interval`, {term}`half-open interval`) have outer measure $b - a$.
3. For every $s \in \mathbb R$, the half-line $\{t : t \le s\}$ is {term}`measurable for <Measurable set for an outer measure>` $\lambda^*$.

:::{prf:proof}
:enumerated: false
:class: dropdown

The estimates use the laws of [ℝ as an ordered field](#interface-real-ordered-field), and $\sum_{k \in \mathbb N} \varepsilon/2^{k + 1} = \varepsilon$, by part 4 of [Laws of series](#theorem-series-laws) ({term}`infinite sum <Infinite sum of extended nonnegative reals>`).

*Part 1.* The intervals $(0, \varepsilon/2^{k + 1})$ cover $\emptyset$ with total length $\varepsilon$, so $\lambda^*(\emptyset) = 0$. A cover of $B$ also covers each $A \subseteq B$, so $\lambda^*(A) \le \lambda^*(B)$. Let $(A_n)$ be a family of subsets of $\mathbb R$ and $\varepsilon > 0$. We show that $\lambda^*\big(\bigcup_n A_n\big) \le \sum_n \lambda^*(A_n) + \varepsilon$. If some $\lambda^*(A_n)$ is $\infty$, there is nothing to show. Otherwise, by [Countable choice](#interface-countable-choice), there are covers of the $A_n$ by intervals $I_{(n, k)}$, $k \in \mathbb N$, with total length at most $\lambda^*(A_n) + \varepsilon/2^{n + 1}$. Let $p : \mathbb N \to \mathbb N^2$ take each {term}`pair <Pair of natural numbers>` as its value exactly once, by [The pairs of natural numbers are countable](#theorem-pairs-countable). The intervals $I_{p(j)}$, $j \in \mathbb N$, cover $\bigcup_n A_n$, and by [Infinite sums in [0, ∞]](#lemma-extended-sums) their total length is at most $\sum_n (\lambda^*(A_n) + \varepsilon/2^{n + 1}) = \sum_n \lambda^*(A_n) + \varepsilon$.

*Part 2, $\lambda^*([a, b]) \le b - a$.* The interval $(a - \varepsilon, b + \varepsilon)$ and the intervals $(0, \varepsilon/2^{k + 1})$ cover $[a, b]$ with total length $b - a + 3 \varepsilon$.

*Part 2, $\lambda^*([a, b]) \ge b - a$.* Let open intervals $(a_k, b_k)$ cover $[a, b]$. Open intervals are {term}`open sets <Open set>`, and $[a, b]$ is closed and bounded by part 3 of [Sets given by inequalities](#lemma-open-and-closed-sets), so by the [Heine–Borel theorem](#theorem-heine-borel) finitely many of them cover it. So it is enough to show, for every $N \ge 1$: if $N$ open intervals cover $[a, b]$, then the sum of their lengths is greater than $b - a$. We argue by induction on $N$, for all $a \le b$ at once. One of the intervals, say $(a', b')$, contains $b$, so $a' < b < b'$. If $a' < a$, its length alone is greater than $b - a$; for $N = 1$ this must be the case, since the interval contains $a$. Otherwise $a \le a' < b$, and the other $N - 1$ intervals cover $[a, a']$, since $(a', b')$ contains no point of it. By the induction hypothesis their lengths add up to more than $a' - a$, and $b' - a' > b - a'$, so all the lengths together add up to more than $b - a$.

*Part 2, the other intervals.* They are contained in $[a, b]$, so their outer measure is at most $b - a$. Each of them, together with the sets $\{a\} = [a, a]$ and $\{b\} = [b, b]$, which have outer measure $0$, covers $[a, b]$. So by part 1 its outer measure is at least $b - a$.

*Part 3.* Let $H := \{t \le s\}$ and $A \subseteq \mathbb R$, and let open intervals $I_k = (a_k, b_k)$ cover $A$. For each $k$, the sets $I_k \cap H$ and $I_k \setminus H$ are intervals with the ends $a_k$, $s$ and $b_k$, if $a_k < s < b_k$, and otherwise one of them is $I_k$ and the other is empty. In every case $\lambda^*(I_k \cap H) + \lambda^*(I_k \setminus H) = b_k - a_k$ by part 2. So by part 1 and Infinite sums in $[0, \infty]$,

$$\lambda^*(A \cap H) + \lambda^*(A \setminus H) \le \sum_k \lambda^*(I_k \cap H) + \sum_k \lambda^*(I_k \setminus H) = \sum_k (b_k - a_k).$$

This holds for every cover, so the left side is at most $\lambda^*(A)$. It is at least $\lambda^*(A)$ by part 1.
:::
::::

On all subsets of $\mathbb R$, $\lambda^*$ is not a measure: with the axiom of choice, one can construct two disjoint sets whose outer measures add up to more than the outer measure of their union [@axler-mira, sec. 2A]. On the Borel sets this does not happen, as part 1 of [Lebesgue measure is a measure](#theorem-lebesgue-measure) shows.

## Lebesgue measure

On the Borel sets of $\mathbb R$, Lebesgue measure is the outer measure above. Area and volume are then built one coordinate at a time, as integrals of lengths of slices.

(def-lebesgue-measure)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-lebesgue measure
```
:::
::::

For example, a single point of $\mathbb R$ has measure $0$. In the plane, the square $[0, 1] \times [0, 1]$ has a slice of length $1$ at each $x \in [0, 1]$ and empty slices elsewhere, so its area is $\int 1_{[0, 1]}(x) \, dx = 1$.

This recursion is the {term}`product measure` of the measures $\lambda_{n - 1}$ and $\lambda_1$, once we match a pair $(x, y)$ with the {term}`stacked vector` $\begin{bmatrix} x \\ y \end{bmatrix}$. The Borel sets match too.

(lemma-borel-sets-of-stacked-vectors)=
::::{prf:lemma} Borel sets of stacked vectors {topics}`Borel set of Euclidean space; as a product, Product sigma-algebra; of Borel sets`
:enumerated: false

Let $m, n \ge 1$, and let $\sigma : \mathbb R^m \times \mathbb R^n \to \mathbb R^{m + n}$ take $(x, y)$ to $\begin{bmatrix} x \\ y \end{bmatrix}$ ({term}`Cartesian product`, {term}`stacked vector`). Then a set $E \subseteq \mathbb R^{m + n}$ is a {term}`Borel set <Borel set of Euclidean space>` exactly when $\sigma^{-1}[E]$ is in the {term}`product σ-algebra <Product sigma-algebra>` of the Borel sets of $\mathbb R^m$ and those of $\mathbb R^n$ ({term}`preimage`).

:::{prf:proof}
:enumerated: false
:class: dropdown

$\sigma$ takes each element of $\mathbb R^{m + n}$ as its value exactly once, by [Stacked vectors](#lemma-stacked-vectors).

The sets $E$ with $\sigma^{-1}[E]$ in the product σ-algebra form a {term}`σ-algebra <Sigma-algebra>`, since preimages respect complements and unions. It contains the half-spaces $\{z : z_i \le t\}$, whose preimages are the rectangles $\{x : x_i \le t\} \times \mathbb R^n$ for $i \le m$ and $\mathbb R^m \times \{y : y_{i - m} \le t\}$ for $i > m$. So it contains every Borel set.

Conversely, the sets $D \subseteq \mathbb R^m \times \mathbb R^n$ with $\sigma[D]$ Borel ({term}`image`) form a σ-algebra, since $\sigma$ takes each value exactly once. It contains the rectangles $A \times B$ of Borel sets: $\sigma[A \times B]$ is the intersection of the preimages of $A$ and $B$ under the maps that take $z \in \mathbb R^{m + n}$ to its first $m$ and to its last $n$ coordinates, which are Borel measurable by parts 2 and 4 of [Tests for measurability](#lemma-measurability-tests). So it contains the product σ-algebra. If $\sigma^{-1}[E]$ is in the product σ-algebra, then $E = \sigma[\sigma^{-1}[E]]$ is Borel.
:::
::::

(theorem-lebesgue-measure)=
::::{prf:theorem} Lebesgue measure is a measure {topics}`Measure; existence, Lebesgue measure; translation and dilation`
:enumerated: false

Let $n \ge 1$ ({term}`Lebesgue measure`, {term}`Borel set of Euclidean space`).

1. $\lambda_n$ is a {term}`σ-finite <Sigma-finite measure>` {term}`measure` on the Borel sets of $\mathbb R^n$; in its definition, the slices $\{t : (x, t) \in E\}$ are Borel sets and $x \mapsto \lambda_1(\{t : (x, t) \in E\})$ is a {term}`measurable function to the extended nonnegative reals`.
2. For real numbers $a \le b$, the intervals $[a, b]$, $(a, b)$, $[a, b)$ and $(a, b]$ ({term}`closed interval`, {term}`open interval`, {term}`half-open interval`) have $\lambda_1$-measure $b - a$.
3. For every Borel set $E$ of $\mathbb R^n$, every $c \in \mathbb R^n$ and every real $t > 0$, the sets $E + c := \{x + c : x \in E\}$ and $tE := \{tx : x \in E\}$ are Borel, with $\lambda_n(E + c) = \lambda_n(E)$ and $\lambda_n(tE) = t^n \lambda_n(E)$ ({term}`vector sum`, {term}`scalar multiple of a vector`).
4. $\lambda_1$ is the only measure on the Borel sets of $\mathbb R$ that gives each half-open interval $(a, b]$, with $a \le b$, the value $b - a$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1 for $n = 1$.* By [Lebesgue outer measure](#lemma-lebesgue-outer-measure) and [Carathéodory's theorem](#theorem-caratheodory), the sets that are measurable for $\lambda^*$ form a {term}`σ-algebra <Sigma-algebra>` on which $\lambda^*$ is a measure. It contains the half-lines, and so every {term}`Borel set`. The intervals $[-k, k]$ have finite measure, and their union is $\mathbb R$.

*Part 1 for $n + 1$.* Let $\lambda_n$ be a σ-finite measure, and let $\sigma$ be the function of [Borel sets of stacked vectors](#lemma-borel-sets-of-stacked-vectors) for $\mathbb R^n \times \mathbb R^1$. By definition, $\lambda_{n + 1}(E) = (\lambda_n \times \lambda_1)(\sigma^{-1}[E])$ for every Borel set $E$ of $\mathbb R^{n + 1}$ ({term}`product measure`). So the claim about slices is [Slices of measurable sets](#lemma-slices), and $\lambda_{n + 1}$ is a σ-finite measure by [The product of two measures](#theorem-product-measure): it is the image measure of $\lambda_n \times \lambda_1$ under $\sigma$, by [Integrals for an image measure](#theorem-image-measure).

*Part 2* is part 2 of Lebesgue outer measure.

*Part 3.* The sets $E$ for which $E + c$ and $tE$ are Borel form a σ-algebra, since $x \mapsto x + c$ and $x \mapsto tx$ take each value exactly once. It contains the half-spaces, since $\{x_i \le s\} + c = \{x_i \le s + c_i\}$ and $t \{x_i \le s\} = \{x_i \le ts\}$. For $n = 1$, intervals $(a_k, b_k)$ cover $E$ exactly when the intervals $(a_k + c, b_k + c)$, of the same lengths, cover $E + c$, and exactly when the intervals $(t a_k, t b_k)$, whose lengths are $t$ times as large, cover $tE$. So $\lambda_1(E + c) = \lambda_1(E)$ and $\lambda_1(tE) = t \lambda_1(E)$.

For $n + 1$ we use induction. Write $c = \begin{bmatrix} c' \\ s \end{bmatrix}$ with $c' \in \mathbb R^n$, and $E_x := \{r : (x, r) \in E\}$. Then $(E + c)_x = E_{x - c'} + s$ and $(tE)_x = t E_{x/t}$, so by the case $n = 1$,

$$\lambda_{n + 1}(E + c) = \int \lambda_1(E_{x - c'}) \, d\lambda_n(x), \qquad \lambda_{n + 1}(tE) = \int t \, \lambda_1(E_{x/t}) \, d\lambda_n(x).$$

By the induction hypothesis, the {term}`image measure` of $\lambda_n$ under $x \mapsto x - c'$ is $\lambda_n$, since the preimage of $A$ is $A + c'$, and its image measure under $x \mapsto x/t$ is $t^n \lambda_n$, since the preimage of $A$ is $tA$. By Integrals for an image measure, the two integrals are $\int \lambda_1(E_x) \, d\lambda_n(x) = \lambda_{n + 1}(E)$ and $t \cdot t^n \lambda_{n + 1}(E)$.

*Part 4.* The half-open intervals $(a, b]$ form a {term}`π-system <Pi-system>`, and every σ-algebra that contains them contains each half-line $\{x \le t\} = \bigcup_k (t - k, t]$. So they generate the Borel sets, and [Uniqueness of measures](#theorem-uniqueness-of-measures) applies with the intervals $(-k, k]$.
:::
::::

We write $\int f(x) \, dx$ for $\int f \, d\lambda_n$, and $\int_a^b f(t) \, dt$ for the {term}`integral over a set` $[a, b]$ with $\lambda_1$.

## Iterated integrals {topics}`Lebesgue integral; iterated`

An integral over $\mathbb R^{m + n}$ can be computed by integrating first over the last $n$ coordinates, then over the first $m$, or the other way around. We write $f(x, y)$ for the value of $f$ at the {term}`stacked vector` $\begin{bmatrix} x \\ y \end{bmatrix}$, with $x \in \mathbb R^m$ and $y \in \mathbb R^n$.

(theorem-tonelli)=
::::{prf:theorem} Tonelli's theorem {topics}`Tonelli's theorem; for Lebesgue measure`
:enumerated: false

Let $m, n \ge 1$ and let $f : \mathbb R^{m + n} \to [0, \infty]$ be {term}`measurable <Measurable function to the extended nonnegative reals>` for the Borel sets of $\mathbb R^{m + n}$ ({term}`Borel set of Euclidean space`). Then $x \mapsto \int f(x, y) \, dy$ and $y \mapsto \int f(x, y) \, dx$ are measurable, and

$$\int f \, d\lambda_{m + n} = \int \Big( \int f(x, y) \, dy \Big) dx = \int \Big( \int f(x, y) \, dx \Big) dy$$

({term}`Lebesgue measure`, {term}`Lebesgue integral`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $\sigma : \mathbb R^m \times \mathbb R^n \to \mathbb R^{m + n}$ be the function of [Borel sets of stacked vectors](#lemma-borel-sets-of-stacked-vectors). By [Lebesgue measure is a measure](#theorem-lebesgue-measure), $\lambda_m$ and $\lambda_n$ are {term}`σ-finite <Sigma-finite measure>`. We show that $\lambda_{m + n}$ is the {term}`image measure` of $\lambda_m \times \lambda_n$ under $\sigma$ ({term}`product measure`). Then [Integrals for an image measure](#theorem-image-measure) gives $\int f \, d\lambda_{m + n} = \int f \circ \sigma \, d(\lambda_m \times \lambda_n)$, and all the claims are [Tonelli's theorem for product measures](#theorem-tonelli-for-product-measures) for $f \circ \sigma$, which is measurable by Borel sets of stacked vectors.

We use induction on $n$, for a fixed $m$. For $n = 1$ the claim is the definition of $\lambda_{m + 1}$. Suppose it holds for $n$, and with it the theorem for $m$ and $n$. For a Borel set $E$ of $\mathbb R^{m + n + 1}$, write its elements as $(x, y, t)$ with $x \in \mathbb R^m$, $y \in \mathbb R^n$ and $t \in \mathbb R$. By the definition of $\lambda_{m + n + 1}$, by the theorem for $m$ and $n$, and by the definition of $\lambda_{n + 1}$,

$$\lambda_{m + n + 1}(E) = \int \lambda_1(\{t : (x, y, t) \in E\}) \, d\lambda_{m + n}(x, y) = \int \!\! \int \lambda_1(\{t : (x, y, t) \in E\}) \, dy \, dx = \int \lambda_{n + 1}(\{(y, t) : (x, y, t) \in E\}) \, dx,$$

which is $(\lambda_m \times \lambda_{n + 1})(\sigma^{-1}[E])$ for the function $\sigma$ on $\mathbb R^m \times \mathbb R^{n + 1}$.
:::
::::

For an integrable $f : \mathbb R^{m + n} \to \mathbb R$, both orders give $\int f \, d\lambda_{m + n}$ too, by [Fubini's theorem](#theorem-fubini) for $f \circ \sigma$.

For example, if $f(x, y) = g(x) h(y)$ with measurable $g, h \ge 0$ whose integrals are real, then by [Linearity of the integral](#lemma-linearity-of-integral) applied twice,

$$\int f \, d\lambda_{m + n} = \int g(x) \Big( \int h(y) \, dy \Big) dx = \int g(x) \, dx \cdot \int h(y) \, dy.$$

With $g := 1_{\{|x_1| \le 1\}}$ and $h := 1_{\{|y_1| \le 1\}}$ on $\mathbb R$, this gives the square $\{x \in \mathbb R^2 : |x_1| \le 1, |x_2| \le 1\}$ the area $2 \cdot 2 = 4$.

## Substitutions {topics}`Integration by substitution; for Lebesgue integrals`

A substitution $x = T(u)$ changes an integral over $x$ into one over $u$, with a factor that records how $T$ stretches volumes.

(lemma-measure-scaling-substitution)=
::::{prf:lemma} Substitutions that scale measure
:enumerated: false

Let $T : \mathbb R^n \to \mathbb R^n$ be Borel measurable, and suppose that some real number $c \ge 0$ has $\lambda_n(T^{-1}[E]) = c \, \lambda_n(E)$ for every Borel set $E$ of $\mathbb R^n$ ({term}`Lebesgue measure`, {term}`preimage`). Then $\int f(T(u)) \, du = c \int f(x) \, dx$ for every Borel measurable $f : \mathbb R^n \to [0, \infty]$, and for every Borel measurable $f : \mathbb R^n \to \mathbb R$ such that $f \circ T$ and $f$ are {term}`integrable <Integrable function>`.

:::{prf:proof}
:enumerated: false
:class: dropdown

For $f = 1_E$, $f \circ T = 1_{T^{-1}[E]}$, so the claim is the hypothesis, by part 3 of [Integrals of simple functions](#lemma-simple-integrals). For a nonnegative simple $f$, it follows by part 2 of that lemma. For a measurable $f \ge 0$, take simple $s_k$ increasing to $f$ by [Approximation by simple functions](#lemma-simple-approximation); then $s_k \circ T$ increases to $f \circ T$, and the [Monotone convergence theorem](#theorem-monotone-convergence) with part 3 of [Arithmetic of [0, ∞]](#lemma-extended-arithmetic) gives the claim. For an integrable $f$, apply this to $f^+$ and $f^-$, with $(f \circ T)^\pm = f^\pm \circ T$ ({term}`integral of an integrable function`).
:::
::::

(theorem-affine-substitution)=
::::{prf:theorem} Affine substitution on the line
:enumerated: false

For real numbers $a > 0$ and $b$, and every Borel measurable $f : \mathbb R \to [0, \infty]$, $\int f(a t + b) \, dt = \frac{1}{a} \int f(t) \, dt$; the same holds for every integrable $f$ ({term}`Lebesgue measure`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $T(t) := a t + b$, which is continuous, hence Borel measurable by [Tests for measurability](#lemma-measurability-tests). For a Borel set $E$, $T^{-1}[E] = \frac1a (E - b)$, so $\lambda_1(T^{-1}[E]) = \frac1a \lambda_1(E)$ by part 3 of [Lebesgue measure is a measure](#theorem-lebesgue-measure). [Substitutions that scale measure](#lemma-measure-scaling-substitution) gives the claim; $f \circ T$ is integrable when $f$ is, by the claim for $|f|$.
:::
::::

A lower triangular matrix moves the last coordinate by a shift and a stretch that depend only on the earlier coordinates, so a substitution with it can be done one coordinate at a time.

(theorem-triangular-substitution)=
::::{prf:theorem} Triangular substitution {topics}`Lower triangular matrix; as a substitution`
:enumerated: false

Let $L \in \mathbb R^{n \times n}$ be a {term}`lower triangular matrix` with $L_{ii} > 0$ for every $i$, and $b \in \mathbb R^n$. For every Borel measurable $f : \mathbb R^n \to [0, \infty]$ ({term}`finite product`, {term}`matrix-vector product`),

$$\int f(L u + b) \, du = \frac{1}{\prod_{i = 1}^n L_{ii}} \int f(x) \, dx.$$

:::{prf:proof}
:enumerated: false
:class: dropdown

By induction on $n$. For $n = 1$ this is [Affine substitution on the line](#theorem-affine-substitution). For $n + 1$, write $u = \begin{bmatrix} u' \\ t \end{bmatrix}$ with $u' \in \mathbb R^n$, and $L = \begin{bmatrix} L' & 0 \\ \ell^\top & a \end{bmatrix}$ with $L'$ lower triangular and $a = L_{n + 1, n + 1} > 0$, by part 3 of [Transposes and equality of block matrices](#lemma-block-transpose); write $b = \begin{bmatrix} b' \\ \beta \end{bmatrix}$. By part 1 of [Products with block matrices](#lemma-block-vector-products), $L u + b = \begin{bmatrix} L' u' + b' \\ a t + \ell^\top u' + \beta \end{bmatrix}$. The map $u \mapsto f(Lu + b)$ is Borel measurable, by part 3 of [Tests for measurability](#lemma-measurability-tests), since $u \mapsto Lu + b$ is continuous in each coordinate. By [Tonelli's theorem](#theorem-tonelli), integrating first over $t$, then [Affine substitution on the line](#theorem-affine-substitution) for each fixed $u'$, then Tonelli's theorem again to exchange the order, and the induction hypothesis for each fixed $s$:

$$\int f(Lu + b) \, du = \int \frac1a \int f(L'u' + b', s) \, ds \, du' = \frac1a \int \int f(L'u' + b', s) \, du' \, ds = \frac{1}{a \prod_{i \le n} L_{ii}} \int\int f(x', s) \, dx' \, ds,$$

which is $\frac{1}{\prod_{i \le n + 1} L_{ii}} \int f(x) \, dx$ by Tonelli's theorem, with [Linearity of the integral](#lemma-linearity-of-integral) for the constant factors.
:::
::::

Triangular matrices with positive diagonal entries are enough for the Gaussian density. For a general invertible matrix, the factor is the absolute value of the determinant. This is the precise form of the statement that a determinant measures how a matrix scales volumes.

(theorem-linear-substitution)=
::::{prf:theorem} Linear substitution {topics}`Integration by substitution; with a matrix, Determinant; and volume, Lebesgue measure; image under a matrix`
:enumerated: false

Let $n \ge 1$, let $A \in \mathbb R^{n \times n}$ be {term}`invertible <Invertible matrix>`, and let $b \in \mathbb R^n$.

1. If $B_1, \ldots, B_n$ are {term}`Borel sets <Borel set>` of $\mathbb R$, then $B := \{x \in \mathbb R^n : x_i \in B_i \text{ for every } i\}$ has $\lambda_n(B) = \lambda_1(B_1) \cdots \lambda_1(B_n)$, and $\lambda_n$ is the only {term}`measure` on the {term}`Borel sets of <Borel set of Euclidean space>` $\mathbb R^n$ with this property ({term}`Lebesgue measure`).
2. For every Borel measurable $f : \mathbb R^n \to [0, \infty]$, $\int f(Au + b) \, du = \frac{1}{|\det A|} \int f(x) \, dx$, and the same holds for every {term}`integrable <Integrable function>` $f$ ({term}`determinant`, {term}`matrix-vector product`).
3. For every Borel set $E$ of $\mathbb R^n$, the set $AE := \{Ax : x \in E\}$ is Borel, with $\lambda_n(AE) = |\det A| \, \lambda_n(E)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* The formula holds by induction on $n$: by the definition of $\lambda_n$, $\lambda_n(B)$ is the integral of the function that is $\lambda_1(B_n)$ at the $x$ with $x_i \in B_i$ for $i < n$, and $0$ elsewhere, which is computed by part 3 of [Integrals of simple functions](#lemma-simple-integrals), or by the [Monotone convergence theorem](#theorem-monotone-convergence) if $\lambda_1(B_n) = \infty$. The sets $B$ form a {term}`π-system <Pi-system>`, and they generate the Borel sets, since the half-spaces $\{x_i \le t\}$ are among them. The boxes with $B_i = [-k, k]$ for every $i$ have finite measure and increase to $\mathbb R^n$. So [Uniqueness of measures](#theorem-uniqueness-of-measures) applies.

*Part 2, elementary matrices.* Let $E$ be an {term}`elementary matrix`. Since $f \circ (x \mapsto Ex)$ is measurable by [Tests for measurability](#lemma-measurability-tests), the integrals make sense.

- If $E$ exchanges two rows, let $\mu$ be the {term}`image measure` of $\lambda_n$ under $x \mapsto Ex$. The preimage of a set $B$ as in part 1 is the set of the same kind with two of the $B_i$ exchanged, so $\mu(B) = \lambda_n(B)$, and $\mu = \lambda_n$ by part 1. The claim is [Integrals for an image measure](#theorem-image-measure), and $\det E = -1$ by part 3 of [Rules for rows](#theorem-determinant-rows).
- If $E$ multiplies row $i$ by $c \neq 0$, the preimage of $B$ is $B$ with $\frac1c B_i$ in place of $B_i$. If $c > 0$, then $\lambda_1(\frac1c B_i) = \frac{1}{c} \lambda_1(B_i)$, by part 3 of [Lebesgue measure is a measure](#theorem-lebesgue-measure). If $c < 0$, the factor is $\frac{1}{|c|}$, since $\lambda_1(-B_i) = \lambda_1(B_i)$: open intervals $(a_k, b_k)$ cover $B_i$ exactly when the intervals $(-b_k, -a_k)$ of the same lengths cover $-B_i$. So $|c| \, \mu$ has the property of part 1, and $\mu = \frac{1}{|c|} \lambda_n$. Here $\det E = c$, by [Determinants of triangular matrices](#lemma-triangular-determinants).
- If $E$ adds $c$ times row $k$ to row $i$, then $\det E = 1$. For $k < i$, $E$ is lower triangular with diagonal entries $1$, and the claim is [Triangular substitution](#theorem-triangular-substitution). For $k > i$, $E = S E' S$, where $S$ exchanges the rows $i$ and $k$, and $E'$ adds $c$ times row $i$ to row $k$. Apply the cases of $S$, $E'$ and $S$ one after the other.

*Part 2, invertible matrices.* If the claim holds for $A$ and $A'$ with $b = 0$, then it holds for $AA'$, since $\int f(AA'u) \, du = \frac{1}{|\det A'|} \int f(Av) \, dv = \frac{1}{|\det A'| \, |\det A|} \int f(x) \, dx$ and $\det(AA') = \det A \, \det A'$, by [Determinants of products](#theorem-determinant-product). By [Row reduction of invertible matrices](#theorem-row-reduction-of-invertible-matrices), $A$ is a product of elementary matrices, so the claim holds for $b = 0$. In general, $\int f(Au + b) \, du = \frac{1}{|\det A|} \int f(x + b) \, dx$, and the last integral is $\int f(x) \, dx$, because the image measure of $\lambda_n$ under $x \mapsto x + b$ is $\lambda_n$, by part 3 of Lebesgue measure is a measure. For an integrable $f$, apply this to $f^+$ and $f^-$ ({term}`integral of an integrable function`).

*Part 3.* $AE$ is the {term}`preimage` of $E$ under $x \mapsto A^{-1} x$, so it is Borel ({term}`inverse matrix`). By part 2 for $A^{-1}$ and $f = 1_E$, $\lambda_n(AE) = \int 1_E(A^{-1}x) \, dx = \frac{1}{|\det A^{-1}|} \lambda_n(E) = |\det A| \, \lambda_n(E)$, by part 3 of Determinants of products.
:::
::::

For example, a rotation of the plane has determinant $\cos(t)^2 + \sin(t)^2 = 1$, so it does not change areas, and the ellipse $\{\big(\tfrac{x_1}{a}\big)^2 + \big(\tfrac{x_2}{b}\big)^2 < 1\}$, the image of the unit disk under $\begin{bmatrix} a & 0 \\ 0 & b \end{bmatrix}$, has the area $\pi a b$. For substitutions that are not linear, the determinant of the matrix of partial derivatives takes the place of $\det A$; that theorem is proved in @billingsley-probability-and-measure and is not used in this book.

## Riemann integrals {topics}`Riemann integral; and the Lebesgue integral, Lebesgue integral; and the Riemann integral`

The [Riemann integral](#page-riemann-integral) of the Real analysis chapter and the integral of this chapter are both written $\int_a^b f(t) \, dt$. The next theorem says that they are the same number whenever both exist, so the notation is safe, and integrals can be computed with the rules of either chapter.

(theorem-riemann-integrals-are-lebesgue-integrals)=
::::{prf:theorem} Riemann integrals are Lebesgue integrals
:enumerated: false

Let $f : [a, b] \to \mathbb R$ be a {term}`Riemann integrable function`, and let $g : \mathbb R \to \mathbb R$ be the function that is $f$ on $[a, b]$ and $0$ elsewhere ({term}`closed interval`). If $g$ is Borel measurable, then it is {term}`integrable <Integrable function>` for {term}`Lebesgue measure`, and $\int g \, d\lambda_1$ is the {term}`Riemann integral` $\int_a^b f(t) \, dt$ ({term}`integral of an integrable function`). If $f$ is a {term}`continuous function`, then $g$ is Borel measurable.

:::{prf:proof}
:enumerated: false
:class: dropdown

Some $B$ has $|g| \le B \, 1_{[a, b]}$ ({term}`indicator function`), whose integral is $B (b - a)$ by part 2 of [Lebesgue measure is a measure](#theorem-lebesgue-measure). So $g$ is integrable, by part 3 of [Laws of the integral](#theorem-integral-laws).

Let $(t_0, \ldots, t_n)$ be a {term}`partition <Partition of an interval>` $P$ of $[a, b]$. Let $E_1 := [t_0, t_1]$ and $E_i := (t_{i - 1}, t_i]$ for $i \ge 2$, and let $m_i$ be the {term}`infimum` and $M_i$ the {term}`supremum` of $f$ on $[t_{i - 1}, t_i]$. Then $\sum_i m_i 1_{E_i} \le g \le \sum_i M_i 1_{E_i}$. By parts 1 and 2 of Laws of the integral, part 3 of [Integrals of simple functions](#lemma-simple-integrals) and part 2 of Lebesgue measure is a measure, $L(f, P) \le \int g \, d\lambda_1 \le U(f, P)$ ({term}`lower sum`, {term}`upper sum`). This holds for every $P$, so $\int g \, d\lambda_1$ is the Riemann integral of $f$, by part 3 of [Comparing lower and upper sums](#lemma-lower-and-upper-sums).

If $f$ is continuous, then for every real $s$ the set $\{t \in [a, b] : f(t) \le s\}$ is closed: if a sequence of its elements converges to $t$, then $t \in [a, b]$ and $f(t) \le s$, by part 4 of [Laws of continuity](#theorem-continuity-laws) and part 6 of [the limit laws](#theorem-limit-laws), so part 2 of [Closed sets and limit points by sequences](#theorem-closed-sets-by-sequences) applies. So $\{g \le s\}$, which is this set or its {term}`union` with the complement of $[a, b]$, is Borel, by [Borel sets](#lemma-borel-sets), and $g$ is Borel measurable by part 1 of [Tests for measurability](#lemma-measurability-tests).
:::
::::

## The fundamental theorem of calculus {topics}`Fundamental theorem of calculus; for the Lebesgue integral, Derivative; of an integral`

Integration undoes differentiation: the integral of a slope over an interval is the total change.

(theorem-fundamental-theorem-of-calculus)=
::::{prf:theorem} Fundamental theorem of calculus
:enumerated: false

Let $f : \mathbb R \to \mathbb R$ be a {term}`continuous function`, and let $F : \mathbb R \to \mathbb R$ be a {term}`differentiable function` with $F' = f$ ({term}`derivative`). For real numbers $a \le b$, $f \, 1_{[a, b]}$ is {term}`integrable <Integrable function>` for Lebesgue measure, and $\int_a^b f(t) \, dt = F(b) - F(a)$ ({term}`closed interval`, {term}`integral over a set`).

:::{prf:proof}
:enumerated: false
:class: dropdown

$f$ is Borel measurable by part 4 of [Tests for measurability](#lemma-measurability-tests), and on every $[c, d]$ it is bounded by the [Extreme value theorem](#theorem-extreme-value), so $f \, 1_{[c, d]}$ is integrable by part 3 of [Laws of the integral](#theorem-integral-laws), with $\lambda_1([c, d]) = d - c$ finite. Define $G(x) := \int f \, 1_{[a, x]} \, d\lambda_1$ for $x \ge a$ and $G(x) := -\int f \, 1_{[x, a]} \, d\lambda_1$ for $x < a$ ({term}`integral of an integrable function`).

*$G' = f$.* Let $x \in \mathbb R$ and $\varepsilon > 0$, and take $\delta > 0$ with $|f(t) - f(x)| < \varepsilon$ for $|t - x| < \delta$. For $0 < h < \delta$, part 1 of Laws of the integral, with $1_{[a, x + h]} = 1_{[a, x]} + 1_{(x, x + h]}$ when $x \ge a$ and similar identities otherwise, gives $G(x + h) - G(x) = \int f \, 1_{(x, x + h]}$, so, by part 2 of Laws of the integral and part 2 of [Lebesgue measure is a measure](#theorem-lebesgue-measure),

$$\Big| \frac{G(x + h) - G(x)}{h} - f(x) \Big| = \frac1h \Big| \int (f - f(x)) 1_{(x, x + h]} \Big| \le \frac1h \, \varepsilon \, h = \varepsilon.$$

Negative $h$ are handled in the same way. So $G$ is differentiable with $G' = f$ ({term}`differentiable function`).

*Conclusion.* $(G - F)' = 0$ by part 2 of [Rules of differentiation](#theorem-differentiation-rules), so $G - F$ is constant by part 1 of [Consequences of the mean value theorem](#lemma-consequences-of-mean-value), and $\int_a^b f = G(b) - G(a) = F(b) - F(a)$, since $G(a) = \int f 1_{[a, a]} = 0$, as $\lambda_1([a, a]) = 0$.
:::
::::

(lemma-exponential-integrals)=
::::{prf:lemma} Integrals of the exponential {topics}`Exponential function; integrals`
:enumerated: false

For every real number $c$, $\int_c^\infty e^{-u} \, du = e^{-c}$; also $\int_{-\infty}^0 e^{u} \, du = 1$ and $\int_0^\infty u \, e^{-u} \, du = 1$ ({term}`exponential function`, {term}`integral over a set`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By [exp is its own derivative](#theorem-derivative-of-exponential) and [Rules of differentiation](#theorem-differentiation-rules), $F(u) := -e^{-u}$ has $F'(u) = e^{-u}$, and $G(u) := -(u + 1) e^{-u}$ has $G'(u) = -e^{-u} + (u + 1) e^{-u} = u e^{-u}$. By the [Fundamental theorem of calculus](#theorem-fundamental-theorem-of-calculus), for natural numbers $N \ge c$, $\int_c^N e^{-u} \, du = e^{-c} - e^{-N}$, and for $N \ge 0$, $\int_0^N u e^{-u} \, du = 1 - (N + 1) e^{-N}$. The integrands are nonnegative and the sets $[c, N]$ increase to $[c, \infty)$, so by the [Monotone convergence theorem](#theorem-monotone-convergence) the integrals over $[c, \infty)$ and $[0, \infty)$ are the suprema of these increasing values, which are $e^{-c}$ and $1$, by [Limits of the exponential](#lemma-exponential-limits) and part 3 of [Arithmetic of [0, ∞]](#lemma-extended-arithmetic). The integral of $e^u$ over $[-N, 0]$ is $1 - e^{-N}$ in the same way, with the derivative $e^u$ of $e^u$.
:::
::::

## The area of a disk and the Gaussian integral

(lemma-pi)=
::::{prf:lemma} The area of a disk {topics}`Pi; area of a disk`
:enumerated: false

For every real $r > 0$, the disk $\{x \in \mathbb R^2 : x_1^2 + x_2^2 < r^2\}$ is a Borel set with $\lambda_2$-measure $r^2 \pi$ ({term}`pi`, {term}`Lebesgue measure`).

:::{prf:proof}
:enumerated: false
:class: dropdown

The disk $D_r := \{x : x_1^2 + x_2^2 < r^2\}$ is open by part 1 of [Sets given by inequalities](#lemma-open-and-closed-sets), hence Borel by [Borel sets](#lemma-borel-sets). It is $r D_1$, so $\lambda_2(D_r) = r^2 \lambda_2(D_1)$ by part 3 of [Lebesgue measure is a measure](#theorem-lebesgue-measure). It remains to show that $\lambda_2(D_1) = \pi$.

By the definition of $\lambda_2$, $\lambda_2(D_1)$ is the integral over $s \in \mathbb R$ of the length of the slice $\{t : s^2 + t^2 < 1\}$. For $|s| < 1$ the slice is the {term}`open interval` $(-\sqrt{1 - s^2}, \sqrt{1 - s^2})$, of length $2\sqrt{1 - s^2}$ by part 2 of Lebesgue measure is a measure, and for $|s| \ge 1$ it has no elements ({term}`square root`). So by [Riemann integrals are Lebesgue integrals](#theorem-riemann-integrals-are-lebesgue-integrals), $\lambda_2(D_1) = \int_{-1}^1 2 \sqrt{1 - s^2} \, ds$. Substitute $s = \sin(t)$, by part 1 of [Substitution and integration by parts](#theorem-substitution-and-parts), for $t \in [-\pi/2, \pi/2]$, where $\sin(\pm\pi/2) = \pm 1$ by [Values and periods of sine and cosine](#theorem-periods-of-sine-and-cosine), and $\sin' = \cos$ by [The derivatives of sine and cosine](#theorem-derivatives-of-sine-and-cosine). Since $\cos(t) \ge 0$ there, by [The first zero of sine](#lemma-first-zero-of-sine), $\sqrt{1 - \sin(t)^2} = \cos(t)$, by part 2 of [Laws of sine and cosine](#theorem-sine-and-cosine-laws). So by part 4 of the same laws and part 2 of the [Fundamental theorem of calculus for the Riemann integral](#theorem-fundamental-theorem-of-calculus-for-the-riemann-integral),

$$\lambda_2(D_1) = \int_{-\pi/2}^{\pi/2} 2 \cos(t)^2 \, dt = \int_{-\pi/2}^{\pi/2} (1 + \cos(2t)) \, dt = \Big( \frac{\pi}{2} + \frac{\sin(\pi)}{2} \Big) - \Big( -\frac{\pi}{2} + \frac{\sin(-\pi)}{2} \Big) = \pi,$$

since $t + \tfrac12 \sin(2t)$ has derivative $1 + \cos(2t)$, by [Rules of differentiation](#theorem-differentiation-rules).
:::
::::

The bell curve $e^{-t^2/2}$ encloses the area $\sqrt{2\pi}$. The classical proof squares the integral and computes it in polar coordinates; the proof below slices the plane by circles instead, which needs only the area of a disk.

(theorem-gaussian-integral)=
::::{prf:theorem} The Gaussian integral {topics}`Gaussian integral, Exponential function; Gaussian integral`
:enumerated: false

1. $\int e^{-t^2/2} \, dt = \sqrt{2\pi}$ ({term}`exponential function`, {term}`pi`, {term}`square root`).
2. For every $n \ge 1$, $\int e^{-u^\top u/2} \, du = \big(\sqrt{2\pi}\big)^n$ ({term}`dot product`).
3. For every {term}`positive definite matrix` $P \in \mathbb R^{n \times n}$ and every $m \in \mathbb R^n$,

   $$\int \exp\!\Big( -\tfrac12 (x - m)^\top P^{-1} (x - m) \Big) \, dx = \sqrt{\det(2 \pi P)}$$

   ({term}`bilinear form`, {term}`inverse matrix`, {term}`determinant`).

:::{prf:proof}
:enumerated: false
:class: dropdown

All the integrands are Borel measurable, by [Tests for measurability](#lemma-measurability-tests), since they are $\exp$, which is increasing, composed with continuous functions.

*Part 1.* Let $I := \int e^{-t^2/2} \, dt$. Since $(|t| - 1)^2 \ge 0$, $-t^2/2 \le \tfrac12 - |t|$, so $e^{-t^2/2} \le e^{1/2} e^{-|t|}$ by [Laws of the exponential function](#theorem-exponential-laws), and $\int e^{-|t|} \, dt = 1 + 1$ by [Integrals of the exponential](#lemma-exponential-integrals). So $I$ is a real number, and $I \ge 0$. By the example after [Tonelli's theorem](#theorem-tonelli) and part 1 of Laws of the exponential function, $I^2 = \int e^{-q(x)/2} \, dx$ over $\mathbb R^2$, with $q(x) := x_1^2 + x_2^2$. By Integrals of the exponential, $e^{-q(x)/2} = \int_{q(x)/2}^\infty e^{-u} \, du = \int 1_{\{q(x) < 2u\}} \, e^{-u} \, du$, since the point $u = q(x)/2$ has measure $0$. The function $(x, u) \mapsto 1_{\{q(x) < 2u\}} e^{-u}$ is Borel measurable on $\mathbb R^3$, the set being open, and Tonelli's theorem exchanges the two integrals:

$$I^2 = \int \Big( \int 1_{\{q(x) < 2u\}} \, dx \Big) e^{-u} \, du = \int_0^\infty 2u\pi \, e^{-u} \, du = 2\pi,$$

by [The area of a disk](#lemma-pi) with $r := \sqrt{2u}$ for $u > 0$, the empty set for $u \le 0$, [Linearity of the integral](#lemma-linearity-of-integral) and Integrals of the exponential. So $I = \sqrt{2\pi}$, by [Square roots exist](#theorem-square-roots).

*Part 2.* By induction on $n$ with the example after Tonelli's theorem, since $e^{-u^\top u/2} = e^{-u'^\top u'/2} e^{-t^2/2}$ for $u = \begin{bmatrix} u' \\ t \end{bmatrix}$, by part 3 of [Stacked vectors](#lemma-stacked-vectors).

*Part 3.* By the [Cholesky factorization](#theorem-cholesky), $P = L L^\top$ with $L$ lower triangular with positive diagonal. For $x = Lu + m$, $(x - m)^\top P^{-1} (x - m) = u^\top L^\top (L^\top)^{-1} L^{-1} L u = u^\top u$, by [Laws of the inverse](#lemma-inverse-laws) and part 4 of [Laws of the dot product](#theorem-dot-product-laws). By [Triangular substitution](#theorem-triangular-substitution) and part 2,

$$\int \exp\!\Big( -\tfrac12 (x - m)^\top P^{-1} (x - m) \Big) dx = \prod_i L_{ii} \int e^{-u^\top u/2} \, du = \prod_i L_{ii} \, \big(\sqrt{2\pi}\big)^n.$$

By [Determinants of products](#theorem-determinant-product) and [Determinants of triangular matrices](#lemma-triangular-determinants), $\det(2\pi P) = (2\pi)^n (\prod_i L_{ii})^2$, whose square root is the right side, since $\sqrt{ab} = \sqrt a \sqrt b$ for $a, b \ge 0$.
:::
::::
