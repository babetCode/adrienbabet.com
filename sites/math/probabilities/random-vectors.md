---
title: Random vectors
subtitle: Distributions, mean vectors, covariance matrices and their algebra, independence and white noise
label: page-random-vectors
# subject: Probability theory
description: "Random variables, random vectors and random matrices; the distribution of a random vector and the transfer of integrals to it; mean vectors and covariance and cross-covariance matrices; E(AX + b) = A E X + b and Cov(AX + b) = A Cov(X) Aᵀ; covariances of stacked vectors; independent and uncorrelated random vectors; and white noise."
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
::::{prf:theorem} Transfer to the distribution
:enumerated: false

Let $X : \Omega \to \mathbb R^n$ be a {term}`random vector`. Then $\mu_X$ is a {term}`probability measure` on the Borel sets of $\mathbb R^n$ ({term}`distribution of a random vector`), and for every Borel measurable $g : \mathbb R^n \to [0, \infty]$,

$$\int g \circ X \, d\mu = \int g \, d\mu_X.$$

The same holds for Borel measurable $g : \mathbb R^n \to \mathbb R$ such that $g \circ X$ is {term}`integrable <Integrable function>` for $\mu$, and then $g$ is integrable for $\mu_X$.

:::{prf:proof}
:enumerated: false
:class: dropdown

$\mu_X(\mathbb R^n) = \mu(\Omega) = 1$, and preimages of disjoint sets are disjoint and preimages of unions are unions ({term}`preimage`), so $\mu_X$ is a measure. The rest is the proof of [Substitutions that scale measure](#lemma-measure-scaling-substitution), with $\mu$ and $\mu_X$ in place of the two Lebesgue measures and $c = 1$: for $g = 1_A$, both sides are $\mu(X^{-1}[A])$; then simple functions, by part 2 of [Integrals of simple functions](#lemma-simple-integrals); then measurable $g \ge 0$, by [Approximation by simple functions](#lemma-simple-approximation) and the [Monotone convergence theorem](#theorem-monotone-convergence); and integrable $g$, through $g^+$ and $g^-$.
:::
::::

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
::::{prf:theorem} Laws of the mean vector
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
::::{prf:theorem} Laws of the covariance matrix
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

(theorem-independent-vectors-uncorrelated)=
::::{prf:theorem} Independent random vectors are uncorrelated
:enumerated: false

If $X \in \mathbb R^n$ and $Y \in \mathbb R^m$ are {term}`independent random vectors` with {term}`square-integrable <Square-integrable function>` coordinates, then they are {term}`uncorrelated <Uncorrelated random vectors>`: $\operatorname{Cov}(X, Y) = 0$. For Borel measurable $g : \mathbb R^n \to \mathbb R$ and $h : \mathbb R^m \to \mathbb R$, $g \circ X$ and $h \circ Y$ are {term}`independent functions <Independent functions>`.

:::{prf:proof}
:enumerated: false
:class: dropdown

The second claim is the proof of [Functions of independent random variables](#lemma-functions-of-independent), with Borel sets of $\mathbb R^n$ and $\mathbb R^m$. The coordinate functions $x \mapsto x_i$ and $y \mapsto y_j$ are continuous, hence Borel measurable by part 4 of [Tests for measurability](#lemma-measurability-tests), so $X_i$ and $Y_j$ are independent, and the entry $(i, j)$ of $\operatorname{Cov}(X, Y)$ is $\operatorname{Cov}_\mu(X_i, Y_j) = 0$ by [Independent functions are uncorrelated](#lemma-independent-functions-uncorrelated) ({term}`cross-covariance matrix`, {term}`covariance`).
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
