---
title: Gaussian random vectors
subtitle: The Gaussian density, its mean and covariance, linear images, independence, and the product of two Gaussian densities
label: page-gaussian-random-vectors
# subject: Probability theory
description: "The Gaussian density with mean m and covariance P; Gaussian random vectors, their means and covariance matrices; linear images, sums and independence of Gaussian vectors; and the identity that splits the product of the Gaussian densities of a measurement and of a state into a density of the measurement and an updated density of the state, which is the Kalman update."
---

The Gaussian density is the bell curve in $\mathbb R^n$: its logarithm is a quadratic function, falling off from the mean $m$ at a rate set by the covariance $P$. Gaussian densities are the only densities that a Kalman filter ever needs to know, because of one identity, proved at the end of this page: the product of a Gaussian density of a measurement given the state and a Gaussian density of the state splits into a Gaussian density of the measurement and a Gaussian density of the state, whose mean and covariance are the Kalman filter's updated estimate and covariance [@masnadi-shirazi-step-by-step, sec. 8].

Throughout, integrals over $\mathbb R^n$ are for {term}`Lebesgue measure`, and $\mu$ is a {term}`probability measure`.

## The Gaussian density

(def-gaussian-density)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-gaussian density
```
:::
::::

(def-gaussian-random-vector)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-gaussian random vector
```
:::
::::

For example, in one dimension, $G(x; m, \sigma^2) = e^{-(x - m)^2/(2\sigma^2)}/\sqrt{2\pi\sigma^2}$, the familiar bell curve of mean $m$ and variance $\sigma^2$. The robot's position sensor has noise $v \sim N(0, 0.04)$, whose standard deviation is $\sqrt{0.04} = 0.2$.

(lemma-gaussian-density)=
::::{prf:lemma} Gaussian densities are probability densities {topics}`Probability density; Gaussian`
:enumerated: false

For every {term}`positive definite matrix` $P \in \mathbb R^{n \times n}$ and $m \in \mathbb R^n$, $G(\cdot \, ; m, P)$ is a {term}`probability density` on $\mathbb R^n$ with $G(x; m, P) > 0$ for every $x$ ({term}`Gaussian density`).

:::{prf:proof}
:enumerated: false
:class: dropdown

$\det(2\pi P) = (2\pi)^n \det P > 0$ by [Determinants of products](#theorem-determinant-product) and [Positive definite matrices are invertible](#theorem-positive-definite-invertible), so the constant is a positive real number, and the exponential is positive by [Laws of the exponential function](#theorem-exponential-laws). $G$ is Borel measurable by [Tests for measurability](#lemma-measurability-tests), as $\exp$, an increasing function, composed with a continuous one. Its integral is $1$ by part 3 of [The Gaussian integral](#theorem-gaussian-integral) and [Linearity of the integral](#lemma-linearity-of-integral).
:::
::::

## Mean and covariance

The parameters $m$ and $P$ of a Gaussian density are its mean and its covariance. The proof substitutes $x = Lu + m$ with a Cholesky factor $L$ of $P$, which reduces the claim to the one-dimensional moments of $e^{-t^2/2}$.

(lemma-gaussian-moments)=
::::{prf:lemma} Moments of the bell curve {topics}`Gaussian density; moments`
:enumerated: false

The functions $t \mapsto t \, e^{-t^2/2}$ and $t \mapsto t^2 e^{-t^2/2}$ are {term}`integrable <Integrable function>` for Lebesgue measure on $\mathbb R$, with $\int t \, e^{-t^2/2} \, dt = 0$, $\int |t| \, e^{-t^2/2} \, dt = 2$ and $\int t^2 e^{-t^2/2} \, dt = \sqrt{2\pi}$ ({term}`integral of an integrable function`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By [exp is its own derivative](#theorem-derivative-of-exponential) and [Rules of differentiation](#theorem-differentiation-rules), $F(t) := -e^{-t^2/2}$ has $F'(t) = t e^{-t^2/2}$, and $H(t) := -t e^{-t^2/2}$ has $H'(t) = t^2 e^{-t^2/2} - e^{-t^2/2}$. By the [Fundamental theorem of calculus](#theorem-fundamental-theorem-of-calculus), $\int_0^N t e^{-t^2/2} \, dt = 1 - e^{-N^2/2}$, and $\int_{-N}^0 (-t) e^{-t^2/2} \, dt = 1 - e^{-N^2/2}$ in the same way. By the [Monotone convergence theorem](#theorem-monotone-convergence) and [Limits of the exponential](#lemma-exponential-limits), the positive and negative parts of $t e^{-t^2/2}$ have integral $1$ each, which gives the first two claims ({term}`positive part`, {term}`negative part`). For the third, the fundamental theorem gives

$$\int_{-N}^N t^2 e^{-t^2/2} \, dt = \int_{-N}^N e^{-t^2/2} \, dt - 2 N e^{-N^2/2},$$

and as $N$ grows, the first term on the right increases to $\sqrt{2\pi}$ by the Monotone convergence theorem and [The Gaussian integral](#theorem-gaussian-integral), while $0 \le N e^{-N^2/2} \le N/(1 + N^2/2) \to 0$ by part 4 of [Laws of the exponential function](#theorem-exponential-laws) and [Standard limits](#lemma-standard-limits). So the left side, which increases with $N$, has supremum $\sqrt{2\pi}$, by part 3 of [Arithmetic of [0, ∞]](#lemma-extended-arithmetic), and the Monotone convergence theorem identifies that supremum with $\int t^2 e^{-t^2/2} \, dt$.
:::
::::

(theorem-gaussian-mean-covariance)=
::::{prf:theorem} Mean and covariance of a Gaussian random vector {topics}`Gaussian random vector; mean and covariance`
:enumerated: false

If $X \sim N(m, P)$ ({term}`Gaussian random vector`), then the coordinates of $X$ are {term}`square-integrable <Square-integrable function>`, $EX = m$ and $\operatorname{Cov}(X) = P$ ({term}`mean vector`, {term}`covariance matrix`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By [Means as integrals against a density](#theorem-density-integrals), each mean is an integral against $G(x; m, P)$. Write $P = L L^\top$ by the [Cholesky factorization](#theorem-cholesky), and let $\varphi(u) := e^{-u^\top u/2}/(\sqrt{2\pi})^n$, so that $G(Lu + m; m, P) \prod_i L_{ii} = \varphi(u)$, as in the proof of part 3 of [The Gaussian integral](#theorem-gaussian-integral). [Triangular substitution](#theorem-triangular-substitution), applied to the positive and negative parts, gives $\int h(x) G(x; m, P) \, dx = \int h(Lu + m) \varphi(u) \, du$ for every Borel $h$ for which either side is integrable.

*The standard case.* For $u \in \mathbb R^n$, $\varphi(u) = \prod_k e^{-u_k^2/2}/\sqrt{2\pi}$ by part 1 of [Laws of the exponential function](#theorem-exponential-laws), so by [Tonelli's theorem](#theorem-tonelli), applied one coordinate at a time to the positive and negative parts, and [Moments of the bell curve](#lemma-gaussian-moments): $\int |u_i| \varphi(u) \, du = 2/\sqrt{2\pi}$, $\int u_i \varphi(u) \, du = 0$, $\int u_i^2 \varphi(u) \, du = 1$, and for $i \neq j$, $\int u_i u_j \varphi(u) \, du = 0$, since $u_i u_j = (u_i^+ - u_i^-)(u_j^+ - u_j^-)$ splits into four nonnegative products, each with integral $(1/\sqrt{2\pi})^2$, which cancel. So $\int u \, \varphi = 0$ and $\int u u^\top \varphi = I$, entry by entry.

*The general case.* $x_i = (Lu + m)_i = \sum_j L_{ij} u_j + m_i$ and $(x - m)(x - m)^\top = L u u^\top L^\top$ by part 5 of [Laws of the dot product](#theorem-dot-product-laws), so by [Laws of the integral](#theorem-integral-laws), $EX = L \cdot 0 + m = m$ and $\operatorname{Cov}(X) = L I L^\top = P$, with part 2 of [Laws of the mean vector](#theorem-mean-laws). The squares $x_i^2$ are integrable because $x_i^2 \le 2 (\sum_j L_{ij} u_j)^2 + 2 m_i^2$, which is a combination of the integrable $u_j u_k \varphi$ and $\varphi$.
:::
::::

## Linear images and independence

A matrix takes a Gaussian vector to a Gaussian vector, as long as the matrix has no dependent rows. By the laws of the mean and the covariance, we already know the new mean and covariance. What is new is that the shape of the density stays Gaussian. We begin with the case of a covariance made of two blocks.

(lemma-gaussian-blocks)=
::::{prf:lemma} Gaussian densities in blocks {topics}`Gaussian density; in blocks, Block matrix; in a Gaussian density`
:enumerated: false

For {term}`positive definite matrices <Positive definite matrix>` $P \in \mathbb R^{n \times n}$ and $P' \in \mathbb R^{k \times k}$, and $x, m \in \mathbb R^n$ and $y, m' \in \mathbb R^k$ ({term}`Gaussian density`, {term}`stacked vector`, {term}`block matrix`),

$$G\Big( \begin{bmatrix} x \\ y \end{bmatrix} ; \begin{bmatrix} m \\ m' \end{bmatrix}, \begin{bmatrix} P & 0 \\ 0 & P' \end{bmatrix} \Big) = G(x; m, P) \, G(y; m', P').$$

:::{prf:proof}
:enumerated: false
:class: dropdown

The block matrix is positive definite, since its quadratic form at $\begin{bmatrix} a \\ b \end{bmatrix}$ is $a^\top P a + b^\top P' b$, by part 4 of [Products with block matrices](#lemma-block-vector-products). Its inverse has the blocks $P^{-1}$ and $P'^{-1}$, by [Inverses of block-triangular matrices](#theorem-block-triangular-inverses), so the exponents add. Its determinant is $\det P \det P'$, by [Determinants of block-triangular matrices](#theorem-block-determinants), so the constants multiply. The exponential of the sum is the product, by part 1 of [Laws of the exponential function](#theorem-exponential-laws).
:::
::::

(theorem-gaussian-linear-images)=
::::{prf:theorem} Linear images of Gaussian vectors {topics}`Gaussian random vector; under a linear map, Gaussian random vector; marginals`
:enumerated: false

If $X \sim N(m, P)$ is a {term}`Gaussian random vector` in $\mathbb R^n$, $A \in \mathbb R^{k \times n}$ has {term}`full row rank` with $k \ge 1$, and $b \in \mathbb R^k$, then $AX + b \sim N(Am + b, A P A^\top)$ ({term}`matrix transpose`).

:::{prf:proof}
:enumerated: false
:class: dropdown

*Invertible matrices.* Let $k = n$, so $A$ is {term}`invertible <Invertible matrix>` by [Tests for invertibility](#theorem-invertible-matrices). For a {term}`Borel set <Borel set of Euclidean space>` $E$, [Means as integrals against a density](#theorem-density-integrals) and [Linear substitution](#theorem-linear-substitution), with $x = A^{-1}(z - b)$, give

$$\mu(\{AX + b \in E\}) = \int 1_E(Ax + b) \, G(x; m, P) \, dx = \frac{1}{|\det A|} \int 1_E(z) \, G(A^{-1}(z - b); m, P) \, dz.$$

With $w := z - Am - b$, $A^{-1}(z - b) - m = A^{-1} w$, and $(A^{-1} w)^\top P^{-1} (A^{-1} w) = w^\top (A P A^\top)^{-1} w$, by [Laws of the inverse](#lemma-inverse-laws). Also $|\det A| \sqrt{\det(2\pi P)} = \sqrt{\det(2\pi A P A^\top)}$, by [Determinants of products](#theorem-determinant-product) and [Determinants of transposes](#theorem-determinant-transpose). So the density of $AX + b$ is $G(z; Am + b, A P A^\top)$ ({term}`Gaussian density`).

*Fewer rows than columns.* Let $k < n$. The matrix $AP$ has rank $k$, by [The rank of a product](#theorem-rank-of-products), so its {term}`null space` has a {term}`basis` of $n - k$ vectors, by the [rank–nullity theorem](#theorem-rank-nullity). Let $C \in \mathbb R^{(n - k) \times n}$ have these vectors as its rows, so $A P C^\top = 0$. The matrix $D := \begin{bmatrix} A \\ C \end{bmatrix}$ is invertible: let $A^\top u + C^\top v = 0$. Multiplying by $AP$ gives $A P A^\top u = 0$, so $u = 0$, because $A P A^\top$ is positive definite, by part 2 of [Congruence](#theorem-congruence) and part 3 of [Rank](#theorem-rank). Then $C^\top v = 0$, so $v = 0$. So $D^\top$ is invertible, by Tests for invertibility, and so is $D$.

By the first case, $DX + \begin{bmatrix} b \\ 0 \end{bmatrix} = \begin{bmatrix} AX + b \\ CX \end{bmatrix}$ is Gaussian, with the covariance $D P D^\top = \begin{bmatrix} A P A^\top & 0 \\ 0 & C P C^\top \end{bmatrix}$. By [Gaussian densities in blocks](#lemma-gaussian-blocks), its density at $\begin{bmatrix} y \\ v \end{bmatrix}$ is $G(y; Am + b, A P A^\top) \, G(v; Cm, C P C^\top)$. By [Marginal densities](#theorem-marginal-density) and [Gaussian densities are probability densities](#lemma-gaussian-density), $AX + b$ has the density $G(y; Am + b, A P A^\top)$.
:::
::::

For example, each coordinate of a Gaussian vector is Gaussian: $X_i \sim N(m_i, P_{ii})$. If the rows of $A$ are dependent, the values of $AX + b$ lie in a smaller subspace, and there is no density. Many texts call such a vector Gaussian too, with a covariance matrix that is only positive semidefinite. This book needs only the case with a density.

Independent random vectors are always uncorrelated. For the parts of a Gaussian vector, the converse is true as well.

(theorem-independent-gaussian-vectors)=
::::{prf:theorem} Independent Gaussian vectors {topics}`Gaussian random vector; independence, Independent random vectors; Gaussian, Uncorrelated random vectors; Gaussian, Gaussian random vector; sums`
:enumerated: false

Let $X$ in $\mathbb R^n$ and $Y$ in $\mathbb R^k$ be {term}`random vectors <Random vector>` on one probability space.

1. If $X \sim N(m, P)$ and $Y \sim N(m', P')$ are {term}`independent <Independent random vectors>`, then the {term}`stacked vector` $\begin{bmatrix} X \\ Y \end{bmatrix}$ is Gaussian, with the mean $\begin{bmatrix} m \\ m' \end{bmatrix}$ and the covariance $\begin{bmatrix} P & 0 \\ 0 & P' \end{bmatrix}$ ({term}`Gaussian random vector`, {term}`block matrix`).
2. If $\begin{bmatrix} X \\ Y \end{bmatrix}$ is Gaussian, then so are $X$ and $Y$, and they are independent exactly when they are {term}`uncorrelated <Uncorrelated random vectors>`.
3. If $n = k$, and $X \sim N(m, P)$ and $Y \sim N(m', P')$ are independent, then $X + Y \sim N(m + m', P + P')$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* By [Independence and densities](#theorem-independence-and-densities), the stacked vector has the density $G(x; m, P) \, G(y; m', P')$, which is the claimed one by [Gaussian densities in blocks](#lemma-gaussian-blocks).

*Part 2.* $X$ and $Y$ are the images of the stacked vector under $\begin{bmatrix} I & 0 \end{bmatrix}$ and $\begin{bmatrix} 0 & I \end{bmatrix}$, which have full row rank, so they are Gaussian by [Linear images of Gaussian vectors](#theorem-gaussian-linear-images). If they are independent, they are uncorrelated, by [Independent random vectors are uncorrelated](#theorem-independent-vectors-uncorrelated). If they are uncorrelated, then the covariance of the stacked vector is $\begin{bmatrix} \operatorname{Cov}(X) & 0 \\ 0 & \operatorname{Cov}(Y) \end{bmatrix}$, by part 5 of [Laws of the covariance matrix](#theorem-covariance-laws) and [Mean and covariance of a Gaussian random vector](#theorem-gaussian-mean-covariance). By Gaussian densities in blocks, its density is the product of the densities of $X$ and $Y$, so they are independent by Independence and densities.

*Part 3.* $X + Y$ is the image of the stacked vector of part 1 under $\begin{bmatrix} I & I \end{bmatrix}$, which has full row rank. Linear images of Gaussian vectors gives the mean $m + m'$ and the covariance $\begin{bmatrix} I & I \end{bmatrix} \begin{bmatrix} P & 0 \\ 0 & P' \end{bmatrix} \begin{bmatrix} I \\ I \end{bmatrix} = P + P'$, by [Products with block matrices](#lemma-block-vector-products).
:::
::::

In part 2, it is not enough that $X$ and $Y$ are each Gaussian and uncorrelated. For example, let $X \sim N(0, 1)$, and let $Y$ be $X$ or $-X$, decided by an independent toss of a fair coin. Then $Y \sim N(0, 1)$ and $\operatorname{Cov}(X, Y) = 0$, but $|X| = |Y|$.

## Products of Gaussian densities

Here is the identity behind the Kalman update. A state $x$ has a Gaussian prior with mean $m$ and covariance $P$, and a measurement $z = Hx + v$ has Gaussian noise $v$ with covariance $R$. The product of the two densities, as a function of $x$ and $z$, splits into the Gaussian density of the measurement, with mean $Hm$ and covariance $S := H P H^\top + R$, and a Gaussian density of the state, with the updated mean $\hat x$ and covariance $P^+$.

(theorem-gaussian-product)=
::::{prf:theorem} Products of Gaussian densities {topics}`Gaussian density; products, Conditional density; of a Gaussian random vector, MAP estimate; for Gaussian densities`
:enumerated: false

Let $P \in \mathbb R^{n \times n}$ and $R \in \mathbb R^{k \times k}$ be {term}`positive definite matrices <Positive definite matrix>`, $H \in \mathbb R^{k \times n}$, and $m \in \mathbb R^n$. Let $S := H P H^\top + R$, $K := P H^\top S^{-1}$ and $P^+ := (P^{-1} + H^\top R^{-1} H)^{-1}$, and for $z \in \mathbb R^k$ let $\hat x(z) := m + K(z - Hm)$. Then $S$ and $P^+$ are positive definite, $P^+ = P - K H P$, $K = P^+ H^\top R^{-1}$, and for all $x \in \mathbb R^n$ and $z \in \mathbb R^k$ ({term}`Gaussian density`, {term}`inverse matrix`):

$$G(z; Hx, R) \, G(x; m, P) = G(z; Hm, S) \, G(x; \hat x(z), P^+).$$

Consequently $\int G(z; Hx, R) \, G(x; m, P) \, dx = G(z; Hm, S)$ for every $z$, and the {term}`MAP estimate` of a state with this posterior density is $\hat x(z)$, its {term}`conditional mean`.

:::{prf:proof}
:enumerated: false
:class: dropdown

*The matrices.* $S$ is positive definite by part 3 of [Congruence](#theorem-congruence), and $P^{-1} + H^\top R^{-1} H$ by the same part and [Positive definite matrices are invertible](#theorem-positive-definite-invertible), which also makes $P^+$ positive definite. The [Woodbury matrix identity](#theorem-woodbury-identity), with $A := P^{-1}$, $U := H^\top$, $C := R^{-1}$, $V := H$, gives $P^+ = P - P H^\top (R + H P H^\top)^{-1} H P = P - KHP$, and the [Push-through identity](#theorem-push-through-identity), with $C := P$, $U := H$ and $A := R$, gives $P H^\top S^{-1} = P^+ H^\top R^{-1}$.

*The exponents.* Let $a := x - m$ and $w := z - Hm$, so $z - Hx = w - Ha$. By the [Laws of the dot product](#theorem-dot-product-laws), the sum of the two exponents (without the factor $-\tfrac12$) is

$$(w - Ha)^\top R^{-1} (w - Ha) + a^\top P^{-1} a = \begin{bmatrix} a \\ w \end{bmatrix}^\top N \begin{bmatrix} a \\ w \end{bmatrix}, \qquad N := \begin{bmatrix} P^{-1} + H^\top R^{-1} H & -H^\top R^{-1} \\ -R^{-1} H & R^{-1} \end{bmatrix},$$

by part 4 of [Products with block matrices](#lemma-block-vector-products). [Completing the square](#theorem-schur-complement-identity) with the invertible block $A := (P^+)^{-1}$ turns this into $(a - P^+ H^\top R^{-1} w)^\top (P^+)^{-1} (a - P^+ H^\top R^{-1} w) + w^\top (N/A) w$. Here $a - P^+ H^\top R^{-1} w = x - m - K(z - Hm) = x - \hat x(z)$, and $N/A = R^{-1} - R^{-1} H P^+ H^\top R^{-1} = S^{-1}$ by the Woodbury matrix identity with $A := R$, $U := H$, $C := P$, $V := H^\top$. So the exponents of the two sides agree, by part 1 of [Laws of the exponential function](#theorem-exponential-laws).

*The constants.* By the [Matrix determinant lemma](#theorem-matrix-determinant-lemma), $\det S = \det R \det P \det(P^{-1} + H^\top R^{-1} H) = \det R \det P / \det P^+$, using part 3 of [Determinants of products](#theorem-determinant-product). So $\det(2\pi R) \det(2\pi P) = \det(2\pi S) \det(2\pi P^+)$, by part 2 of that theorem, and the constants agree.

*Consequences.* Integrating the identity over $x$, with [Linearity of the integral](#lemma-linearity-of-integral) and [Gaussian densities are probability densities](#lemma-gaussian-density), gives the integral. The posterior density, by [Bayes' rule for densities](#theorem-bayes-rule), is then $G(x; \hat x(z), P^+)$, whose mean is $\hat x(z)$ by [Mean and covariance of a Gaussian random vector](#theorem-gaussian-mean-covariance), and which is largest where $(x - \hat x)^\top (P^+)^{-1} (x - \hat x)$ is least, at $x = \hat x(z)$, by part 1 of [Minimizing a quadratic function](#theorem-quadratic-minimum) and part 3 of Laws of the exponential function.
:::
::::

For example, for the robot's first step, with prior mean $F \hat x_0 = (2, 4)$, prior covariance $\tilde Q_1$, $H = \begin{bmatrix} 1 & 0 \end{bmatrix}$, $R = 0.04$ and the reading $z_1 = 1.8$: $S = 1.3$, $K = \tilde Q_1 H^\top / 1.3 = (0.969, 0.385)$, and $\hat x(z_1) = (2, 4) + K \cdot (-0.2) = (1.806, 3.923)$, the filtered state of Chiani, Petris and Win [@chiani-simple-derivation, p. 10].
