---
title: Random vectors
subtitle: Distributions, mean vectors, covariance matrices and their algebra, independence and white noise
label: page-random-vectors
# subject: Probability theory
description: "Random variables, random vectors and random matrices; the distribution of a random vector, the transfer of integrals to it, and distribution functions; mean vectors and covariance matrices, with E(AX + b) = A E X + b and Cov(AX + b) = A Cov(X) Aᵀ; independence and product measures, independent families, uncorrelated random vectors, and white noise."
---

The state of a Kalman filter, its measurements and its noises are random vectors: lists of random variables on the same probability space. What the filter tracks about them is their means and their covariance matrices. Both derivations open with the same computation: if $X$ has mean $0$ and covariance $R_X$, then $AX$ has mean $0$ and covariance $A R_X A^\top$ [@chiani-simple-derivation, Prerequisites]. This page defines these quantities and proves that computation and its relatives, which the [Kalman filter](#page-kalman-filter) chapter uses at every step.

Throughout, $\mu$ is a {term}`probability measure` on a {term}`measurable space` $(\Omega, \mathcal F)$, and $E$ means $E_\mu$.

## Random variables, vectors and matrices

(def-random-variable)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-random variable
```
:::
::::

(def-random-vector)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-random vector
```
:::
::::

(def-random-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-random matrix
```
:::
::::

For example, if $d$ and $v$ are random variables for a robot's position and velocity, then $X := (d, v)$ is a random vector in $\mathbb R^2$, by part 2 of [Tests for measurability](#lemma-measurability-tests), and $X X^\top$ is a random $2 \times 2$ matrix, by [Sums, products and maxima of measurable functions](#lemma-measurable-function-arithmetic). If $A$ is a fixed matrix, $AX$ is a random vector, by the same lemma.

The probabilities of the events about a random vector make up its distribution, a probability measure on $\mathbb R^n$. Masnadi-Shirazi, Masnadi-Shirazi and Dastgheib describe a random variable by its distribution function and write means as integrals against it [@masnadi-shirazi-step-by-step, sec. 3.1]; the transfer theorem below is what justifies that.

(def-distribution-of-a-random-vector)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-distribution of a random vector
```
:::
::::

(def-distribution-function)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-distribution function
```
:::
::::

For example, for the fair die of the [Means and variances](#page-means-and-variances) page, $F_X(t) = \lfloor t \rfloor / 6$ for $1 \le t \le 6$ ({term}`floor`), $F_X(t) = 0$ for $t < 1$, and $F_X(t) = 1$ for $t \ge 6$.

(theorem-transfer)=
::::{prf:theorem} Transfer to the distribution {topics}`Distribution of a random vector; integrals, Mean; by the distribution`
:enumerated: false

Let $X : \Omega \to \mathbb R^n$ be a {term}`random vector`. Then $\mu_X$ is a {term}`probability measure` on the Borel sets of $\mathbb R^n$ ({term}`distribution of a random vector`), and for every Borel measurable $g : \mathbb R^n \to [0, \infty]$,

$$\int g \circ X \, d\mu = \int g \, d\mu_X.$$

The same holds for Borel measurable $g : \mathbb R^n \to \mathbb R$ such that $g \circ X$ is {term}`integrable <Integrable function>` for $\mu$, and then $g$ is integrable for $\mu_X$.

:::{prf:proof}
:enumerated: false
:class: dropdown

$\mu_X$ is the {term}`image measure` of $\mu$ under $X$, so it is a measure, and the formula for $g \ge 0$ holds, by [Integrals for an image measure](#theorem-image-measure). Also $\mu_X(\mathbb R^n) = \mu(\Omega) = 1$. For a real-valued $g$, apply the formula to $|g|$, $g^+$ and $g^-$ ({term}`integral of an integrable function`).
:::
::::

(def-identically-distributed-random-vectors)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-identically distributed random vectors
```
:::
::::

For example, two dice that are rolled together show different numbers, but the numbers are identically distributed. Means, variances and all other integrals $\int g \circ X \, d\mu$ depend on the distribution only, by [Transfer to the distribution](#theorem-transfer), so they are equal for identically distributed random vectors.

For a random variable, the distribution function contains the same information as the distribution.

(theorem-distribution-functions)=
::::{prf:theorem} Distribution functions {topics}`Distribution function; characterization, Distribution of a random vector; determined by, Random variable; with a given distribution`
:enumerated: false

1. The {term}`distribution function` $F$ of a {term}`random variable` is increasing: $F(s) \le F(t)$ for $s \le t$. If $t_k \ge t$ and $t_k \to t$, then $F(t_k) \to F(t)$. Also $F(-k) \to 0$ and $F(k) \to 1$ as $k \in \mathbb N$ grows ({term}`convergent sequence`).
2. Two random variables with the same distribution function are {term}`identically distributed <Identically distributed random vectors>`.
3. Every $F : \mathbb R \to \mathbb R$ with the properties of part 1 is the distribution function of a random variable on some {term}`probability space`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Write $\mu_X$ for the {term}`distribution <Distribution of a random vector>` of the random variable $X$, so that $F(t) = \mu_X(\{x \le t\})$.

*Part 1.* $F$ is increasing by part 2 of [Properties of measures](#lemma-measure-properties). The sets $\{x \le t + 1/(k + 1)\}$ decrease to $\{x \le t\}$, the sets $\{x \le -k\}$ to $\emptyset$, and the sets $\{x \le k\}$ increase to $\mathbb R$. So the three limits follow from parts 5 and 3 of that lemma, where the first one for general $t_k$ follows because $F$ is increasing.

*Part 2.* The half-lines $\{x \le t\}$ form a {term}`π-system <Pi-system>` that generates the {term}`Borel sets <Borel set>`, and the half-lines $\{x \le k\}$ increase to $\mathbb R$. Two distributions that agree on them are equal, by [Uniqueness of measures](#theorem-uniqueness-of-measures).

*Part 3.* Let $\Omega := (0, 1)$, with the Borel sets contained in it and {term}`Lebesgue measure`, a probability space by part 2 of [Lebesgue measure is a measure](#theorem-lebesgue-measure). For $u \in \Omega$, let $X(u)$ be the {term}`infimum` of $S_u := \{t : F(t) \ge u\}$. This set is {term}`nonempty <Nonempty set>` since $F(k) \to 1$, and {term}`bounded below` since $F(-k) \to 0$. Some elements $t_k$ of $S_u$ converge to $X(u)$, so $F(X(u)) \ge u$ by the second property in part 1. Since $F$ is increasing, $X(u) \le t$ holds exactly when $u \le F(t)$. So $\{X \le t\} = \{u \in (0, 1) : u \le F(t)\}$, a Borel set of measure $F(t)$, since $0 \le F(t) \le 1$. So $X$ is measurable, by part 1 of [Tests for measurability](#lemma-measurability-tests), and has the distribution function $F$.
:::
::::

Part 3 is also how a computer draws random numbers with a given distribution: it draws $u$ evenly from $(0, 1)$ and returns $X(u)$.

## Mean vectors and covariance matrices

(def-mean-vector)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-mean vector
```
:::
::::

(def-mean-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-mean matrix
```
:::
::::

(def-covariance-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-covariance matrix
```
:::
::::

(def-cross-covariance-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cross-covariance matrix
```
:::
::::

For example, if the robot's position error $e_d$ and velocity error $e_v$ have mean $0$, variances $1$ and covariance $0$, then the error vector $e = (e_d, e_v)$ has mean $0$ and covariance matrix $I_2$, which is the initial covariance $P_0$ of Chiani, Petris and Win's example [@chiani-simple-derivation, p. 10]. The diagonal entries of a covariance matrix are the variances of the coordinates, and the off-diagonal entries are their covariances ({term}`variance`, {term}`covariance`).

(theorem-mean-laws)=
::::{prf:theorem} Laws of the mean vector {topics}`Mean vector; laws, Mean matrix; laws`
:enumerated: false

Let $X$ and $Y$ be random vectors in $\mathbb R^n$ whose coordinates are {term}`integrable <Integrable function>`, let $M$ be a random $m \times n$ matrix with integrable entries, and let $A \in \mathbb R^{k \times n}$, $A' \in \mathbb R^{k \times m}$, $B \in \mathbb R^{n \times p}$ and $b \in \mathbb R^k$ be fixed ({term}`mean vector`, {term}`mean matrix`, {term}`random matrix`):

1. $E(X + Y) = EX + EY$ and $E(AX + b) = A \, EX + b$;
2. $E(A' M B) = A' (EM) B$, $E(M^\top) = (EM)^\top$, and $E \operatorname{tr} M = \operatorname{tr} EM$ when $m = n$ ({term}`trace`);
3. if the coordinates of $X$ and of a random vector $Z \in \mathbb R^m$ are {term}`square-integrable <Square-integrable function>`, then $Z X^\top$ is a random matrix with integrable entries ({term}`outer product`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Each coordinate or entry of the left sides is a {term}`linear combination` of coordinates or entries of $X$, $Y$ or $M$ with fixed coefficients, plus a constant. So [Linearity of the mean](#lemma-linearity-of-mean), applied term by term in the finite sums, by induction on the number of terms, gives each claim: for example, $E (AX + b)_i = E\big(\sum_j A_{ij} X_j + b_i\big) = \sum_j A_{ij} E X_j + b_i = (A \, EX + b)_i$. Part 3 is [Square-integrable functions are integrable](#lemma-square-integrable-functions-integrable), entry by entry.
:::
::::

(theorem-covariance-laws)=
::::{prf:theorem} Laws of the covariance matrix {topics}`Covariance matrix; laws, Cross-covariance matrix; laws, Covariance matrix; carried through a matrix`
:enumerated: false

Let $X \in \mathbb R^n$, $X' \in \mathbb R^n$ and $Y \in \mathbb R^m$ be random vectors with {term}`square-integrable <Square-integrable function>` coordinates, and let $A \in \mathbb R^{k \times n}$, $B \in \mathbb R^{l \times m}$, $a \in \mathbb R^k$, $b \in \mathbb R^l$ and $c \in \mathbb R^n$ be fixed ({term}`covariance matrix`, {term}`cross-covariance matrix`, {term}`mean vector`, {term}`mean matrix`):

1. $\operatorname{Cov}(X, Y) = E[X Y^\top] - EX \, (EY)^\top$, and $\operatorname{Cov}(X) = E[X X^\top]$ when $EX = 0$;
2. $\operatorname{Cov}(Y, X) = \operatorname{Cov}(X, Y)^\top$, and $\operatorname{Cov}(X)$ is a {term}`positive semidefinite matrix`;
3. $\operatorname{Cov}(AX + a, BY + b) = A \operatorname{Cov}(X, Y) B^\top$ and $\operatorname{Cov}(AX + a) = A \operatorname{Cov}(X) A^\top$;
4. $\operatorname{Cov}(X + X', Y) = \operatorname{Cov}(X, Y) + \operatorname{Cov}(X', Y)$, and $\operatorname{Cov}(X + X') = \operatorname{Cov}(X) + \operatorname{Cov}(X, X') + \operatorname{Cov}(X', X) + \operatorname{Cov}(X')$;
5. the {term}`stacked vector` $\begin{bmatrix} X \\ Y \end{bmatrix}$ has covariance $\begin{bmatrix} \operatorname{Cov}(X) & \operatorname{Cov}(X, Y) \\ \operatorname{Cov}(Y, X) & \operatorname{Cov}(Y) \end{bmatrix}$ ({term}`block matrix`);
6. $E\big[(X - c)(X - c)^\top\big] = \operatorname{Cov}(X) + (EX - c)(EX - c)^\top$, and $E\|X - c\|^2 = \operatorname{tr} \operatorname{Cov}(X) + \|EX - c\|^2$ ({term}`Euclidean norm`, {term}`trace`).

:::{prf:proof}
:enumerated: false
:class: dropdown

All the random matrices below have integrable entries by part 3 of [Laws of the mean vector](#theorem-mean-laws), and two random matrices with equal entries at every outcome are equal by [Function extensionality](#interface-function-extensionality). Write $\bar X := X - EX$ and $\bar Y := Y - EY$, which have mean $0$ by part 1 of Laws of the mean vector.

*Part 1.* $\bar X \bar Y^\top = X Y^\top - X (EY)^\top - EX \, Y^\top + EX \, (EY)^\top$, by the [Laws of the dot product](#theorem-dot-product-laws) and the arithmetic of matrices, and taking means with Laws of the mean vector gives the claim.

*Part 2.* $(\bar X \bar Y^\top)^\top = \bar Y \bar X^\top$ by part 5 of the Laws of the dot product, and part 2 of Laws of the mean vector moves the transpose through $E$. So $\operatorname{Cov}(X)$ is symmetric. For $v \in \mathbb R^n$, $v^\top \operatorname{Cov}(X) v = E[(v^\top \bar X)^2] \ge 0$, by part 2 of Laws of the mean vector and part 2 of [Laws of the integral](#theorem-integral-laws), since $v^\top \bar X \bar X^\top v = (v^\top \bar X)^2$.

*Part 3.* $AX + a - E(AX + a) = A \bar X$ by part 1 of Laws of the mean vector, so the cross-covariance is $E[A \bar X \bar Y^\top B^\top] = A \operatorname{Cov}(X, Y) B^\top$ by part 5 of the Laws of the dot product and part 2 of Laws of the mean vector.

*Part 4* is part 1 of Laws of the mean vector applied to $(\bar X + \bar X') \bar Y^\top$ and to $(\bar X + \bar X')(\bar X + \bar X')^\top$.

*Part 5.* By part 2 of [Products with block matrices](#lemma-block-vector-products) and [Stacked vectors](#lemma-stacked-vectors), the outer product of $\begin{bmatrix} \bar X \\ \bar Y \end{bmatrix}$ with itself is $\begin{bmatrix} \bar X \bar X^\top & \bar X \bar Y^\top \\ \bar Y \bar X^\top & \bar Y \bar Y^\top \end{bmatrix}$, and means are taken entry by entry.

*Part 6.* $X - c = \bar X + (EX - c)$, and the cross terms $E[\bar X](EX - c)^\top$ vanish because $E \bar X = 0$. Taking traces, with $\operatorname{tr}(v v^\top) = \|v\|^2$ by [Laws of the trace and the Loewner order](#theorem-loewner-and-trace) and part 2 of Laws of the mean vector, gives the second claim.
:::
::::

For example, Chiani, Petris and Win's predicted state error is $n_1 = F e - w$, with $e$ and $w$ of mean $0$, covariances $P$ and $Q$, and $\operatorname{Cov}(e, w) = 0$. By parts 3 and 4, $\operatorname{Cov}(F e - w) = F P F^\top + Q$, their $\tilde Q$ [@chiani-simple-derivation, eq. 13].

## Independence and white noise

(def-independent-random-vectors)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-independent random vectors
```
:::
::::

(def-uncorrelated-random-vectors)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-uncorrelated random vectors
```
:::
::::

Independence says what the joint distribution of $X$ and $Y$ is: it is the product of their distributions. So means of functions of both can be computed one variable at a time.

(theorem-independence-and-product-measures)=
::::{prf:theorem} Independence and product measures {topics}`Independent random vectors; and product measures, Product measure; and independence, Distribution of a random vector; of independent random vectors`
:enumerated: false

Let $X$ in $\mathbb R^n$ and $Y$ in $\mathbb R^m$ be {term}`random vectors <Random vector>` on one probability space, with the {term}`distributions <Distribution of a random vector>` $\mu_X$ and $\mu_Y$.

1. $X$ and $Y$ are {term}`independent <Independent random vectors>` exactly when $\mu(\{\omega : (X(\omega), Y(\omega)) \in D\}) = (\mu_X \times \mu_Y)(D)$ for every $D$ in the {term}`product σ-algebra <Product sigma-algebra>` of the Borel sets of $\mathbb R^n$ and $\mathbb R^m$ ({term}`product measure`).
2. If they are independent, then for every Borel measurable $g : \mathbb R^{n + m} \to [0, \infty]$, and for every bounded Borel measurable $g : \mathbb R^{n + m} \to \mathbb R$,

   $$\int g\Big( \begin{bmatrix} X \\ Y \end{bmatrix} \Big) d\mu = \int \Big( \int g\Big( \begin{bmatrix} x \\ y \end{bmatrix} \Big) d\mu_Y(y) \Big) d\mu_X(x)$$

   ({term}`stacked vector`).

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* Let $T(\omega) := (X(\omega), Y(\omega))$. The sets $D$ whose {term}`preimage` $T^{-1}[D]$ is an event form a {term}`σ-algebra <Sigma-algebra>` that contains the sets $A \times B$ of Borel sets, since $T^{-1}[A \times B] = X^{-1}[A] \cap Y^{-1}[B]$. So it contains the product σ-algebra, and the {term}`image measure` $T_* \mu$ is defined on it. Independence says that $T_*\mu(A \times B) = \mu_X(A) \, \mu_Y(B)$ for all $A$ and $B$, and by [The product of two measures](#theorem-product-measure) only $\mu_X \times \mu_Y$ has this property.

*Part 2.* Let $h(x, y) := g\big(\begin{bmatrix} x \\ y \end{bmatrix}\big)$, which is measurable for the product σ-algebra by [Borel sets of stacked vectors](#lemma-borel-sets-of-stacked-vectors). The left side is $\int h \circ T \, d\mu = \int h \, d(\mu_X \times \mu_Y)$, by [Integrals for an image measure](#theorem-image-measure) and part 1. [Tonelli's theorem for product measures](#theorem-tonelli-for-product-measures) gives the claim for $g \ge 0$. A bounded $g$ is the difference of $g + C$ and the constant $C$, for some real $C$ with $g + C \ge 0$, and [Laws of the integral](#theorem-integral-laws) apply.
:::
::::

(theorem-independent-vectors-uncorrelated)=
::::{prf:theorem} Independent random vectors are uncorrelated {topics}`Independent random vectors; are uncorrelated, Uncorrelated random vectors; from independence`
:enumerated: false

If $X \in \mathbb R^n$ and $Y \in \mathbb R^m$ are {term}`independent random vectors` with {term}`square-integrable <Square-integrable function>` coordinates, then they are {term}`uncorrelated <Uncorrelated random vectors>`: $\operatorname{Cov}(X, Y) = 0$. For Borel measurable $g : \mathbb R^n \to \mathbb R$ and $h : \mathbb R^m \to \mathbb R$, $g \circ X$ and $h \circ Y$ are {term}`independent functions <Independent functions>`.

:::{prf:proof}
:enumerated: false
:class: dropdown

The second claim is the proof of [Functions of independent random variables](#lemma-functions-of-independent), with Borel sets of $\mathbb R^n$ and $\mathbb R^m$. The coordinate functions $x \mapsto x_i$ and $y \mapsto y_j$ are continuous, hence Borel measurable by part 4 of [Tests for measurability](#lemma-measurability-tests), so $X_i$ and $Y_j$ are independent, and the entry $(i, j)$ of $\operatorname{Cov}(X, Y)$ is $\operatorname{Cov}_\mu(X_i, Y_j) = 0$ by [Independent functions are uncorrelated](#lemma-independent-functions-uncorrelated) ({term}`cross-covariance matrix`, {term}`covariance`).
:::
::::

For more than two random vectors, independence asks for the product formula for all of them at once, as it does for events.

(def-independent-family-of-random-vectors)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-independent family of random vectors
```
:::
::::

For example, the results of many separate rolls of a die are modeled as an independent family of identically distributed random variables. When a family is independent, what is computed from some of its members is independent of the others.

(lemma-grouping-independent-random-vectors)=
::::{prf:lemma} Grouping independent random vectors {topics}`Independent family of random vectors; grouping`
:enumerated: false

Let $X_1, \ldots, X_{k + 1}$ be an {term}`independent family of random vectors`, with $k \ge 1$. Then the random vector $X$ that lists the coordinates of $X_1, \ldots, X_k$ one after the other is {term}`independent <Independent random vectors>` of $X_{k + 1}$. So $g \circ X$ and $X_{k + 1}$ are independent for every Borel measurable $g$, for example for the sum $g \circ X = X_1 + \cdots + X_k$ of random vectors in the same $\mathbb R^n$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $B$ be a {term}`Borel set <Borel set of Euclidean space>`, and let $\nu(A) := \mu(X^{-1}[A] \cap X_{k + 1}^{-1}[B])$ and $\nu'(A) := \mu(X^{-1}[A]) \, \mu(X_{k + 1}^{-1}[B])$ for the Borel sets $A$. Both are {term}`measures <Measure>`, since $\mu$ is one and {term}`preimages <Preimage>` respect disjoint unions. They agree on the sets $A$ of the vectors whose blocks lie in given Borel sets $B_1, \ldots, B_k$, by independence. These sets form a {term}`π-system <Pi-system>` that contains the whole space, whose measure is finite, and they generate the Borel sets, since the half-spaces are among them. So $\nu = \nu'$, by [Uniqueness of measures](#theorem-uniqueness-of-measures). For $g \circ X$, use that $(g \circ X)^{-1}[A] = X^{-1}[g^{-1}[A]]$.
:::
::::

The noise in a filter is usually modeled as a sequence of random vectors with mean $0$ that are uncorrelated across time, so that the noise at one step carries no information about the noise at another.

(def-white-noise)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-white noise
```
:::
::::

For example, if $w_0, w_1, \ldots$ are independent random vectors with mean $0$ and covariance $Q$, they are white noise by [Independent random vectors are uncorrelated](#theorem-independent-vectors-uncorrelated). Masnadi-Shirazi, Masnadi-Shirazi and Dastgheib write the condition as $E[u_k u_l^\top] = Q_k \delta_{kl}$ ({term}`Kronecker delta`) [@masnadi-shirazi-step-by-step, sec. 2], which is the same, by part 1 of [Laws of the covariance matrix](#theorem-covariance-laws), since the means are $0$.
