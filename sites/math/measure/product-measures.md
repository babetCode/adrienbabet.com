---
title: Product measures
subtitle: Areas from lengths, and why the order of integration does not matter
label: page-product-measures
# subject: Measure theory
description: "Cartesian products, product σ-algebras and σ-finite measures, the product of two σ-finite measures as the integral of the measures of slices, its uniqueness, Tonelli's theorem for nonnegative functions and Fubini's theorem for integrable functions."
---

The volume of a loaf of bread is the sum of the volumes of its slices. If the slices are very thin, it is the integral of their areas. The same idea turns a measure on $\Omega$ and a measure on $\Lambda$ into a measure on the set of pairs $(\omega, \lambda)$: cut a set of pairs into slices, one for each $\omega$, measure each slice, and integrate over $\omega$. But we could also have cut the loaf in the other direction. Do both ways give the same volume?

This page shows that they do, for sets and then for functions. It proves *Tonelli's theorem*, for nonnegative functions, and *Fubini's theorem*, for integrable ones: a double integral can be computed in either order. The page [Lebesgue measure](#page-lebesgue-measure) builds area and volume from length in this way, and in probability, the product of two measures describes two independent experiments.

Throughout, $\mu$ is a {term}`measure` on a {term}`measurable space` $(\Omega, \mathcal F)$, and $\nu$ is a measure on a measurable space $(\Lambda, \mathcal G)$.

## Products of sets and σ-algebras

(def-cartesian-product)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cartesian product
```
:::
::::

Two pairs are equal exactly when both of their parts are: $(a, b) = (a', b')$ only if $a = a'$ and $b = b'$, since $\iota_1$ and $\iota_2$ take no value twice. For example, $\{1, 2\} \times \{5\}$ has the two elements $(1, 5)$ and $(2, 5)$. The interface has no pairs of its own, and this definition builds them from what it has.

(def-product-sigma-algebra)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-product sigma-algebra
```
:::
::::

For subsets $A$ of $\Omega$ and $B$ of $\Lambda$, we also write $A \times B$ for the subset $\{(\omega, \lambda) \in \Omega \times \Lambda : \omega \in A \text{ and } \lambda \in B\}$ of $\Omega \times \Lambda$. When $A \in \mathcal F$ and $B \in \mathcal G$, it is called a *measurable rectangle*. The measurable rectangles form a {term}`π-system <Pi-system>`, because $(A \times B) \cap (A' \times B') = (A \cap A') \times (B \cap B')$. Most sets in $\mathcal F \otimes \mathcal G$ are not rectangles. For the Borel sets of $\mathbb R$, for example, the product σ-algebra contains the disks in the plane, as [Lebesgue measure](#page-lebesgue-measure) shows.

One condition is needed for the slicing to work: neither measure may be too large.

(def-sigma-finite-measure)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-sigma-finite measure
```
:::
::::

For example, every probability measure is σ-finite, with $E_n := \Omega$. So is counting measure on $\mathbb N$, with $E_n := \{n\}$. Counting measure on $\mathbb R$ is not, because a countable union of finite sets is countable and [ℝ is not](#theorem-reals-uncountable).

## The product of two measures

For a set $E \subseteq \Omega \times \Lambda$, write $E_\omega := \{\lambda \in \Lambda : (\omega, \lambda) \in E\}$ for its slice at $\omega \in \Omega$, and $E^\lambda := \{\omega \in \Omega : (\omega, \lambda) \in E\}$ for its slice at $\lambda \in \Lambda$. Before we can integrate the measures of the slices, we must know that they are measurable functions.

(lemma-slices)=
::::{prf:lemma} Slices of measurable sets
:enumerated: false

Let $\nu$ be a {term}`σ-finite measure <Sigma-finite measure>` and $E \in \mathcal F \otimes \mathcal G$ ({term}`product σ-algebra <Product sigma-algebra>`). Then $E_\omega \in \mathcal G$ for every $\omega \in \Omega$, and $\omega \mapsto \nu(E_\omega)$ is a {term}`measurable function to the extended nonnegative reals`.

:::{prf:proof}
:enumerated: false
:class: dropdown

*The slices.* The sets $E \subseteq \Omega \times \Lambda$ all of whose slices $E_\omega$ are in $\mathcal G$ form a {term}`σ-algebra <Sigma-algebra>`, since slices of complements and unions are complements and unions of slices. It contains the rectangles $A \times B$, whose slices are $B$ and $\emptyset$, so it contains the σ-algebra that they {term}`generate <Generated sigma-algebra>`.

*Measurability, when $\nu(\Lambda)$ is real.* Let $\mathcal L$ be the set of the $E \in \mathcal F \otimes \mathcal G$ for which $\omega \mapsto \nu(E_\omega)$ is measurable. It contains the rectangles, for which the function is $\nu(B) \, 1_A$ ({term}`indicator function`), so it contains $\Omega \times \Lambda$. It is a {term}`λ-system <Lambda-system>`. For $D \subseteq E$ in $\mathcal L$, $\nu((E \setminus D)_\omega) = \nu(E_\omega) - \nu(D_\omega)$ by part 2 of [Properties of measures](#lemma-measure-properties), which is measurable by [Sums, products and maxima of measurable functions](#lemma-measurable-function-arithmetic). For an increasing family, $\nu\big((\bigcup_n E_n)_\omega\big) = \sup_n \nu((E_n)_\omega)$ by part 3 of Properties of measures, which is measurable by part 2 of [Measurable functions with values in [0, ∞]](#lemma-extended-measurability). The rectangles form a {term}`π-system <Pi-system>`, so $\mathcal L = \mathcal F \otimes \mathcal G$ by [The π–λ theorem](#theorem-pi-lambda).

*Measurability in general.* Let $\Lambda$ be the union of $F_0, F_1, \ldots \in \mathcal G$ with $\nu(F_n) < \infty$, and let $G_k := F_0 \cup \cdots \cup F_k$, which has finite measure by part 4 of Properties of measures. The function $\nu_k(B) := \nu(B \cap G_k)$ is a measure on $\mathcal G$ with $\nu_k(\Lambda) < \infty$, so $\omega \mapsto \nu_k(E_\omega)$ is measurable by the first case. By part 3 of Properties of measures, $\nu(E_\omega) = \sup_k \nu_k(E_\omega)$, which is measurable by part 2 of Measurable functions with values in $[0, \infty]$.
:::
::::

(def-product-measure)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-product measure
```
:::
::::

(theorem-product-measure)=
::::{prf:theorem} The product of two measures {topics}`Product measure; uniqueness, Product measure; by slices in either direction`
:enumerated: false

Let $\mu$ and $\nu$ be {term}`σ-finite <Sigma-finite measure>`. Then $\mu \times \nu$ is a σ-finite {term}`measure` on $\mathcal F \otimes \mathcal G$ ({term}`product measure`, {term}`product σ-algebra <Product sigma-algebra>`). It is the only measure on $\mathcal F \otimes \mathcal G$ with $(\mu \times \nu)(A \times B) = \mu(A) \, \nu(B)$ for all $A \in \mathcal F$ and $B \in \mathcal G$, where $0 \cdot \infty = 0$ ({term}`extended nonnegative real multiplication`). For every $E \in \mathcal F \otimes \mathcal G$,

$$(\mu \times \nu)(E) = \int \nu(E_\omega) \, d\mu(\omega) = \int \mu(E^\lambda) \, d\nu(\lambda).$$

:::{prf:proof}
:enumerated: false
:class: dropdown

*A measure.* The integral in the definition makes sense by [Slices of measurable sets](#lemma-slices). For a {term}`pairwise disjoint family` $(E_n)$ in $\mathcal F \otimes \mathcal G$ with union $E$, the slices $(E_n)_\omega$ are pairwise disjoint with union $E_\omega$, so $\nu(E_\omega) = \sum_n \nu((E_n)_\omega)$. By part 1 of [Sums of nonnegative functions and Fatou's lemma](#theorem-integral-of-a-sum-of-functions), $(\mu \times \nu)(E) = \sum_n (\mu \times \nu)(E_n)$. The slices of $\emptyset$ are empty, so $(\mu \times \nu)(\emptyset) = 0$.

*Rectangles.* For $E = A \times B$, $\nu(E_\omega) = \nu(B) \, 1_A(\omega)$ ({term}`indicator function`), whose integral is $\mu(A) \, \nu(B)$: by [Linearity of the integral](#lemma-linearity-of-integral) if $\nu(B)$ is real, and otherwise as the supremum of $n \, \mu(A)$ over $n \in \mathbb N$, by the [Monotone convergence theorem](#theorem-monotone-convergence).

*Uniqueness.* Let $\Omega = \bigcup_n A_n$ and $\Lambda = \bigcup_n B_n$ with sets of finite measure, which we may take to be increasing, as in the proof of Slices of measurable sets. The rectangles $A_k \times B_k$ increase to $\Omega \times \Lambda$, since each $(\omega, \lambda)$ is in $A_k \times B_k$ for large $k$, and they have the finite measures $\mu(A_k) \, \nu(B_k)$. So $\mu \times \nu$ is σ-finite. The rectangles form a {term}`π-system <Pi-system>` that {term}`generates <Generated sigma-algebra>` $\mathcal F \otimes \mathcal G$, so by [Uniqueness of measures](#theorem-uniqueness-of-measures) no other measure has the same values on them.

*The other order.* With the two factors exchanged, the same argument shows that $E \mapsto \int \mu(E^\lambda) \, d\nu(\lambda)$ is a measure on $\mathcal F \otimes \mathcal G$ with the value $\mu(A) \, \nu(B)$ at $A \times B$. So it is $\mu \times \nu$.
:::
::::

## Double integrals

(theorem-tonelli-for-product-measures)=
::::{prf:theorem} Tonelli's theorem for product measures {topics}`Tonelli's theorem, Lebesgue integral; iterated`
:enumerated: false

Let $\mu$ and $\nu$ be {term}`σ-finite <Sigma-finite measure>`, and let $f : \Omega \times \Lambda \to [0, \infty]$ be {term}`measurable <Measurable function to the extended nonnegative reals>` for $\mathcal F \otimes \mathcal G$ ({term}`product σ-algebra <Product sigma-algebra>`). Then $\lambda \mapsto f(\omega, \lambda)$ is measurable for every $\omega$, $\omega \mapsto \int f(\omega, \lambda) \, d\nu(\lambda)$ is measurable, the same holds with the two factors exchanged, and

$$\int f \, d(\mu \times \nu) = \int \Big( \int f(\omega, \lambda) \, d\nu(\lambda) \Big) d\mu(\omega) = \int \Big( \int f(\omega, \lambda) \, d\mu(\omega) \Big) d\nu(\lambda)$$

({term}`product measure`, {term}`Lebesgue integral`).

:::{prf:proof}
:enumerated: false
:class: dropdown

For fixed $\omega$, $\{\lambda : f(\omega, \lambda) \le t\}$ is the slice at $\omega$ of $\{f \le t\}$, so it is in $\mathcal G$ by [Slices of measurable sets](#lemma-slices). For $f = 1_E$ with $E \in \mathcal F \otimes \mathcal G$ ({term}`indicator function`), $\int 1_E(\omega, \lambda) \, d\nu(\lambda) = \nu(E_\omega)$, and the claims are Slices of measurable sets and [The product of two measures](#theorem-product-measure). For a nonnegative {term}`simple function` $f$, a finite sum of multiples of indicator functions, they follow by [Linearity of the integral](#lemma-linearity-of-integral). For every other $f$, let simple functions $s_k$ increase to $f$, by [Approximation by simple functions](#lemma-simple-approximation). By the [Monotone convergence theorem](#theorem-monotone-convergence), $\int s_k(\omega, \lambda) \, d\nu(\lambda)$ increases to $\int f(\omega, \lambda) \, d\nu(\lambda)$ for every $\omega$. So the latter is measurable in $\omega$, and by the same theorem the integrals over $\omega$, and those for $\mu \times \nu$, converge to the integrals of $f$. The other order is the same.
:::
::::

For example, for counting measure on $\mathbb N$, integrals are infinite sums, and the theorem says that a double sum of nonnegative terms can be computed by rows or by columns, as in part 2 of [Infinite sums in [0, ∞]](#lemma-extended-sums).

For functions with positive and negative values, the order can matter. On $\mathbb N \times \mathbb N$, let $f(m, m) := 1$, $f(m, m + 1) := -1$, and $f(m, n) := 0$ for every other pair. Each row, with $m$ fixed, has sum $0$. The column $n = 0$ has sum $1$, and every other column has sum $0$. So summing the rows first gives $0$, and summing the columns first gives $1$. The next theorem says that this cannot happen when $|f|$ has a finite integral.

(theorem-fubini)=
::::{prf:theorem} Fubini's theorem {topics}`Fubini's theorem, Integral of an integrable function; iterated`
:enumerated: false

Let $\mu$ and $\nu$ be {term}`σ-finite <Sigma-finite measure>`, and let $f : \Omega \times \Lambda \to \mathbb R$ be an {term}`integrable function` for $\mu \times \nu$ ({term}`product measure`). Then $\lambda \mapsto f(\omega, \lambda)$ is integrable for $\nu$ for {term}`almost every <Almost everywhere>` $\omega$. Let $g(\omega) := \int f(\omega, \lambda) \, d\nu(\lambda)$ for these $\omega$, and $g(\omega) := 0$ for the others. Then $g$ is integrable for $\mu$, and $\int g \, d\mu = \int f \, d(\mu \times \nu)$. The same holds with the two factors exchanged ({term}`integral of an integrable function`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $h^\pm(\omega) := \int f^\pm(\omega, \lambda) \, d\nu(\lambda)$ ({term}`positive part`, {term}`negative part`). By [Tonelli's theorem for product measures](#theorem-tonelli-for-product-measures), $h^+$ and $h^-$ are measurable, and $\int h^\pm \, d\mu = \int f^\pm \, d(\mu \times \nu)$, which are real by [Positive and negative parts](#lemma-positive-and-negative-parts). So by part 3 of [Null sets and integrals](#theorem-null-sets-and-integrals), both $h^+(\omega)$ and $h^-(\omega)$ are real outside a {term}`null set` $N$. We may take $N := \{h^+ = \infty\} \cup \{h^- = \infty\}$. For $\omega \notin N$, $f(\omega, \cdot)$ is integrable, with $g(\omega) = h^+(\omega) - h^-(\omega)$. For $\omega \in N$, $f(\omega, \cdot)$ is not integrable, and $g(\omega) = 0$. So $g$ is the difference of the real functions $h^+ 1_{\Omega \setminus N}$ and $h^- 1_{\Omega \setminus N}$ ({term}`indicator function`), whose integrals are those of $h^+$ and $h^-$ by part 2 of Null sets and integrals. By part 1 of [Laws of the integral](#theorem-integral-laws), $g$ is integrable, with $\int g \, d\mu = \int f^+ \, d(\mu \times \nu) - \int f^- \, d(\mu \times \nu) = \int f \, d(\mu \times \nu)$.
:::
::::

In practice the two theorems work together: Tonelli's theorem for $|f|$, in whichever order is easier, shows that $f$ is integrable, and then Fubini's theorem allows both orders for $f$.
