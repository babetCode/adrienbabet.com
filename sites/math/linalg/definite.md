---
title: "Positive definite matrices"
subtitle: Covariance-like matrices, the Loewner order, the Schur complement theorem, Cholesky factors and least squares
label: page-positive-definite-matrices
# subject: Linear algebra
description: "Positive semidefinite and positive definite matrices, the Loewner order and the trace, congruence, completing the square in a block matrix, the Schur complement theorem, the Cholesky factorization, the invertibility of positive definite matrices and of AᵀRA, and the minimum of a quadratic function and its gradient."
---

A covariance matrix $P$ measures uncertainty: for every direction $x$, the variance of the error in that direction is $x^\top P x$, which is never negative. Matrices with this property are *positive semidefinite*, and the Kalman filter is built from them. This page proves the facts about them that the filter needs: that the inverses in its formulas exist, that its updated covariance is again a covariance (the Schur complement theorem), how to compare two covariances (the Loewner order), and that its estimate minimizes a quadratic function, which is the variational form of Chiani, Petris and Win [@chiani-simple-derivation, eq. 26]. {topics}`Covariance matrix`

## Positive semidefinite and positive definite matrices

(def-positive-semidefinite-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-positive semidefinite matrix
```
:::
::::

(def-positive-definite-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-positive definite matrix
```
:::
::::

For example, $Q = 0.01 \, I_2$ is positive definite, since $x^\top Q x = 0.01 (x_1^2 + x_2^2) > 0$ for $x \neq 0$, and $\begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}$ is positive semidefinite but not positive definite, since $e_2$ gives $0$. The robot's predicted covariance $\tilde Q_1 = \begin{bmatrix} 1.26 & 0.5 \\ 0.5 & 1.01 \end{bmatrix}$ is positive definite: $x^\top \tilde Q_1 x = 1.26 x_1^2 + x_1 x_2 + 1.01 x_2^2 = 1.26 (x_1 + x_2/2.52)^2 + (1.01 - 1/5.04) x_2^2$, which is positive unless $x = 0$. Both definitions ask for symmetry[^definite-symmetry].

[^definite-symmetry]: Most matrix analysis textbooks build symmetry, or for complex matrices being Hermitian, into the definition of a positive definite matrix [@horn-johnson-matrix-analysis, sec. 7.1], as here. Some books call every square matrix $M$ with $x^\top M x > 0$ for $x \neq 0$ positive definite, symmetric or not. The quadratic form of $M$ equals that of the symmetric matrix $(M + M^\top)/2$, so the two usages agree on the quadratic forms they allow, and only the symmetric matrices are covariances.

(lemma-positive-definite-is-semidefinite)=
::::{prf:lemma} Positive definite matrices are positive semidefinite
:enumerated: false

Every {term}`positive definite matrix` is a {term}`positive semidefinite matrix`. If $M$ is positive semidefinite and $x^\top M x = 0$, then $M x = 0$. The diagonal entries of a positive semidefinite matrix are nonnegative, and those of a positive definite matrix are positive.

:::{prf:proof}
:enumerated: false
:class: dropdown

*The first claim.* $0 < x^\top M x$ for $x \neq 0$, and $0^\top M 0 = 0$ by part 4 of the [Laws of products](#theorem-matrix-multiplication-laws), so $0 \le x^\top M x$ for every $x$.

*The second claim.* For every vector $y$ and real number $t$, by the [Laws of the dot product](#theorem-dot-product-laws) and the symmetry of $M$,

$$0 \le (x + t y)^\top M (x + t y) = 2 t \, y^\top M x + t^2 \, y^\top M y.$$

If $y^\top M x \neq 0$, then $t := -y^\top M x / (1 + y^\top M y)$ makes the right side $t \, y^\top M x \, \big(2 - y^\top M y/(1 + y^\top M y)\big) < 0$, since $0 \le y^\top M y$. So $y^\top M x = 0$ for every $y$, and with $y := Mx$, $(Mx)^\top (Mx) = 0$, so $Mx = 0$ by part 2 of the Laws of the dot product. The algebra uses the laws of [ℝ as an ordered field](#interface-real-ordered-field).

*Diagonal entries.* $M_{ii} = e_i^\top M e_i$, by part 3 of the Laws of the dot product ({term}`standard basis vector`), and $e_i \neq 0$.
:::
::::

## The trace and the Loewner order {topics}`Covariance matrix; comparing two`

Two estimators of the same state can be compared by their error covariances. The Loewner order calls $A$ at most $B$ when $A$'s variance in every direction is at most $B$'s, and the trace adds up the variances of the coordinates.

(def-loewner-order)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-loewner order
```
:::
::::

(def-trace)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-trace
```
:::
::::

For example, Chiani, Petris and Win's robot ends its second step with covariance $P_2 = \begin{bmatrix} 0.0348 & 0.0550 \\ 0.0550 & 0.2445 \end{bmatrix}$ after starting from $P_0 = I_2$, and $P_2 \preceq P_0$, since $I_2 - P_2$ has positive diagonal entries and determinant $0.9652 \cdot 0.7555 - 0.0550^2 > 0$, which the [Positive definite matrices are invertible](#theorem-positive-definite-invertible) theorem below shows suffices for a $2 \times 2$ matrix. Their traces are $\operatorname{tr} P_0 = 2$ and $\operatorname{tr} P_2 = 0.2793$.

(theorem-loewner-and-trace)=
::::{prf:theorem} Laws of the trace and the Loewner order
:enumerated: false

For $A, B, C \in \mathbb R^{n \times n}$, $K \in \mathbb R^{m \times n}$, $G \in \mathbb R^{n \times m}$ and $x, y \in \mathbb R^n$ ({term}`trace`, {term}`Loewner order`):

1. $\operatorname{tr}(A + B) = \operatorname{tr} A + \operatorname{tr} B$, $\operatorname{tr}(cA) = c \operatorname{tr} A$, $\operatorname{tr}(K G) = \operatorname{tr}(G K)$ and $\operatorname{tr}(x y^\top) = x^\top y$ ({term}`outer product`, {term}`dot product`);
2. for symmetric $A, B, C$: $A \preceq A$; $A \preceq B$ and $B \preceq C$ imply $A \preceq C$; and $A \preceq B$ and $B \preceq A$ imply $A = B$;
3. if $A \preceq B$, then $K A K^\top \preceq K B K^\top$, $A_{ii} \le B_{ii}$ for every $i$, and $\operatorname{tr} A \le \operatorname{tr} B$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* Each claim is a computation with the [laws of finite sums](#interface-finite-sum-laws): $\operatorname{tr}(KG) = \sum_i \sum_j K_{ij} G_{ji} = \sum_j \sum_i G_{ji} K_{ij} = \operatorname{tr}(GK)$, by part 4 of those laws, and $\operatorname{tr}(x y^\top) = \sum_i x_i y_i$.

*Part 2.* $A - A = 0$ has $x^\top 0 x = 0$. If $B - A$ and $C - B$ are {term}`positive semidefinite <Positive semidefinite matrix>`, so is their sum $C - A$, by part 2 of [Laws of the dot product](#theorem-dot-product-laws) and part 2 of [Laws of products](#theorem-matrix-multiplication-laws). If $B - A$ and $A - B$ are both positive semidefinite, then $x^\top (B - A) x = 0$ for every $x$, so $(B - A) x = 0$ for every $x$ by [Positive definite matrices are positive semidefinite](#lemma-positive-definite-is-semidefinite), and $B - A = 0$ by part 3 of the [Laws of the identity matrix](#theorem-identity-matrix-laws).

*Part 3.* $K B K^\top - K A K^\top = K (B - A) K^\top$ is symmetric by part 3 of the [Laws of the transpose](#theorem-transpose-laws), and $y^\top K (B - A) K^\top y = (K^\top y)^\top (B - A) (K^\top y) \ge 0$ by part 4 of the Laws of the dot product. The diagonal entries of $B - A$ are nonnegative by Positive definite matrices are positive semidefinite, and the trace is their sum, so part 1 gives $\operatorname{tr} B - \operatorname{tr} A \ge 0$.
:::
::::

## Congruence {topics}`Congruence, Covariance matrix; carried through a matrix, Positive definite matrix; congruence`

Carrying a covariance $P$ through a matrix $K$ gives $K P K^\top$, the covariance of $K$ times the uncertain vector. This keeps it a covariance, and the next theorem says when it keeps it positive definite.

(theorem-congruence)=
::::{prf:theorem} Congruence
:enumerated: false

Let $M \in \mathbb R^{n \times n}$ ({term}`positive semidefinite matrix`, {term}`positive definite matrix`, {term}`matrix transpose`).

1. If $M$ is positive semidefinite, then so is $B^\top M B$ for every $B \in \mathbb R^{n \times k}$.
2. If $M$ is positive definite and $B \in \mathbb R^{n \times k}$ has {term}`full column rank`, then $B^\top M B$ is positive definite.
3. Sums of positive semidefinite matrices are positive semidefinite, and the sum of a positive definite and a positive semidefinite matrix is positive definite; $cM$ is positive semidefinite for $c \ge 0$, and positive definite if $M$ is and $c > 0$.
4. If $M = \begin{bmatrix} A & B \\ B^\top & D \end{bmatrix}$ is positive semidefinite or positive definite, then so are $A$ and $D$; and $\begin{bmatrix} A & 0 \\ 0 & D \end{bmatrix}$ is positive semidefinite, or positive definite, exactly when $A$ and $D$ both are ({term}`block matrix`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Symmetry follows from part 3 of the [Laws of the transpose](#theorem-transpose-laws) and part 1 of [Transposes and equality of block matrices](#lemma-block-transpose); the quadratic forms are computed with the [Laws of the dot product](#theorem-dot-product-laws).

*Parts 1 and 2.* $x^\top B^\top M B x = (Bx)^\top M (Bx) \ge 0$, by part 4 of the Laws of the dot product. If $M$ is positive definite and $x \neq 0$, then $Bx \neq 0$ by part 2 of [Rank](#theorem-rank), so the value is positive.

*Part 3.* $x^\top (M + N) x = x^\top M x + x^\top N x$ and $x^\top (cM) x = c \, x^\top M x$, by part 2 of the [Laws of products](#theorem-matrix-multiplication-laws).

*Part 4.* $A = E^\top M E$ with $E := \begin{bmatrix} I \\ 0 \end{bmatrix}$, which has full column rank, so parts 1 and 2 apply; likewise for $D$ with $\begin{bmatrix} 0 \\ I \end{bmatrix}$. For the block-diagonal matrix, part 4 of [Products with block matrices](#lemma-block-vector-products) gives the quadratic form $x^\top A x + y^\top D y$ at $\begin{bmatrix} x \\ y \end{bmatrix}$, which is nonnegative when both terms are, and positive when $A$ and $D$ are positive definite and $x \neq 0$ or $y \neq 0$, by part 1 of [Stacked vectors](#lemma-stacked-vectors).
:::
::::

## The Schur complement theorem {topics}`Schur complement theorem, Schur complement, Positive definite matrix; in blocks`

Completing the square in the quadratic form of a block matrix splits it into the quadratic form of one diagonal block and that of its Schur complement. For numbers, this is $a s^2 + 2 b s t + d t^2 = a (s + \tfrac{b}{a} t)^2 + (d - \tfrac{b^2}{a}) t^2$.

(theorem-schur-complement-identity)=
::::{prf:theorem} Completing the square {topics}`Completing the square`
:enumerated: false

Let $M = \begin{bmatrix} A & B \\ B^\top & D \end{bmatrix}$ be {term}`symmetric <Symmetric matrix>`, and let $x$ and $y$ be vectors of the sizes of $A$ and $D$ ({term}`block matrix`, {term}`Schur complement`, {term}`bilinear form`). If $A$ is {term}`invertible <Invertible matrix>`, then

$$\begin{bmatrix} x \\ y \end{bmatrix}^\top M \begin{bmatrix} x \\ y \end{bmatrix} = (x + A^{-1} B y)^\top A \, (x + A^{-1} B y) + y^\top (M/A) \, y,$$

and if $D$ is invertible, then the same quadratic form is $x^\top (M/D) \, x + (y + D^{-1} B^\top x)^\top D \, (y + D^{-1} B^\top x)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By part 4 of [Products with block matrices](#lemma-block-vector-products) and part 4 of the [Laws of the dot product](#theorem-dot-product-laws), the left side is $x^\top A x + 2 x^\top B y + y^\top D y$. With $v := A^{-1} B y$, $A v = B y$, and since $A$ is symmetric, expanding by the Laws of the dot product and the [Laws of products](#theorem-matrix-multiplication-laws),

$$(x + v)^\top A (x + v) = x^\top A x + 2 x^\top B y + v^\top B y, \qquad y^\top (M/A) y = y^\top D y - y^\top B^\top A^{-1} B y = y^\top D y - v^\top B y,$$

using $y^\top B^\top v = v^\top B y$. The sum is the left side. The second identity is the same computation with the roles of the blocks exchanged.
:::
::::

(theorem-positive-definite-blocks-lower-right)=
::::{prf:theorem} The Schur complement theorem
:enumerated: false

Let $M = \begin{bmatrix} A & B \\ B^\top & D \end{bmatrix}$ with $A$ and $D$ {term}`symmetric <Symmetric matrix>` ({term}`block matrix`, {term}`Schur complement`).

1. If $D$ is {term}`positive definite <Positive definite matrix>` and {term}`invertible <Invertible matrix>`, then $M$ is {term}`positive semidefinite <Positive semidefinite matrix>` exactly when $M/D = A - B D^{-1} B^\top$ is, and positive definite exactly when $M/D$ is.
2. The same holds with $A$ in place of $D$ and $M/A = D - B^\top A^{-1} B$ in place of $M/D$.

:::{prf:proof}
:enumerated: false
:class: dropdown

We prove part 1; part 2 is the same with the other identity. $M$ is symmetric by [Symmetric block matrices](#lemma-symmetric-block-matrices), and so is $M/D$. By [Completing the square](#theorem-schur-complement-identity), the quadratic form of $M$ at $\begin{bmatrix} x \\ y \end{bmatrix}$ is $x^\top (M/D) x + w^\top D w$ with $w := y + D^{-1} B^\top x$.

*If $M/D$ is positive semidefinite,* both terms are nonnegative, since $D$ is positive semidefinite by [Positive definite matrices are positive semidefinite](#lemma-positive-definite-is-semidefinite). If $M/D$ is positive definite and $\begin{bmatrix} x \\ y \end{bmatrix} \neq 0$, then either $x \neq 0$, and the first term is positive, or $x = 0$ and $y \neq 0$, so $w = y \neq 0$ and the second term is positive.

*If $M$ is positive semidefinite,* then for each $x$, the choice $y := -D^{-1} B^\top x$ makes $w = 0$, so $0 \le x^\top (M/D) x$; if $M$ is positive definite and $x \neq 0$, the vector $\begin{bmatrix} x \\ y \end{bmatrix}$ is not $0$, so $0 < x^\top (M/D) x$.
:::
::::

This is the algebra behind the update step of a Kalman filter. For a prior covariance $P$, a measurement matrix $H$ and a measurement covariance $R$ that is positive definite, the joint covariance $\begin{bmatrix} P & P H^\top \\ H P & S \end{bmatrix}$ of the state and the predicted measurement, with $S := H P H^\top + R$, is positive semidefinite, and its Schur complement $P - P H^\top S^{-1} H P$ is the updated covariance [@chiani-simple-derivation, eq. 17]. The theorem says that the updated covariance is positive semidefinite, so that it is again a legitimate covariance. The matrix $S$ is positive definite by part 3 of [Congruence](#theorem-congruence), and invertible by the next theorem.

## Cholesky factors and invertibility

Every positive definite matrix is the product of a lower triangular matrix and its transpose, as a positive number is the square of its square root.

(theorem-cholesky)=
::::{prf:theorem} Cholesky factorization {topics}`Cholesky factorization, Lower triangular matrix`
:enumerated: false

For every {term}`positive definite matrix` $P \in \mathbb R^{n \times n}$ with $n \ge 1$, some {term}`lower triangular matrix` $L \in \mathbb R^{n \times n}$ with $L_{ii} > 0$ for every $i$ has $P = L L^\top$ ({term}`matrix transpose`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By induction on $n$. Write $P = \begin{bmatrix} a & b^\top \\ b & D \end{bmatrix}$ with $a = P_{11}$, a $1 \times 1$ block, $b \in \mathbb R^{n - 1}$ and $D$ symmetric, by part 3 of [Transposes and equality of block matrices](#lemma-block-transpose) and [Symmetric block matrices](#lemma-symmetric-block-matrices). Then $a > 0$, by [Positive definite matrices are positive semidefinite](#lemma-positive-definite-is-semidefinite), so $a$ is invertible as a $1 \times 1$ matrix and positive definite. For $n = 1$, take $L := \begin{bmatrix} \sqrt a \end{bmatrix}$ ({term}`square root`). For $n \ge 2$, the {term}`Schur complement` $P/a = D - b b^\top / a$ is positive definite by part 2 of [The Schur complement theorem](#theorem-positive-definite-blocks-lower-right), so by the induction hypothesis $P/a = L' L'^\top$ with $L'$ lower triangular with positive diagonal. Let $L := \begin{bmatrix} \sqrt a & 0 \\ b/\sqrt a & L' \end{bmatrix}$. By part 2 of [Products with block matrices](#lemma-block-vector-products) and part 5 of [Laws of the dot product](#theorem-dot-product-laws),

$$L L^\top = \begin{bmatrix} a & b^\top \\ b & b b^\top/a + L' L'^\top \end{bmatrix} = \begin{bmatrix} a & b^\top \\ b & D \end{bmatrix} = P.$$
:::
::::

For example, the robot's $\tilde Q_1$ has $L = \begin{bmatrix} \sqrt{1.26} & 0 \\ 0.5/\sqrt{1.26} & \sqrt{1.01 - 0.25/1.26} \end{bmatrix} \approx \begin{bmatrix} 1.1225 & 0 \\ 0.4454 & 0.9009 \end{bmatrix}$.

(theorem-positive-definite-invertible)=
::::{prf:theorem} Positive definite matrices are invertible {topics}`Positive definite matrix; inverse, Invertible matrix, Determinant; of a positive definite matrix`
:enumerated: false

Let $P \in \mathbb R^{n \times n}$ be a {term}`positive definite matrix` with $n \ge 1$. Then $P$ is {term}`invertible <Invertible matrix>`, $P^{-1}$ is positive definite, and $\det P > 0$ ({term}`inverse matrix`, {term}`determinant`). Conversely, a symmetric $2 \times 2$ matrix with positive diagonal entries and positive determinant is positive definite.

:::{prf:proof}
:enumerated: false
:class: dropdown

By the [Cholesky factorization](#theorem-cholesky), $P = L L^\top$ with $L$ lower triangular with positive diagonal entries. $L$ is invertible by [Inverses of triangular matrices](#theorem-triangular-inverses), and so is $L^\top$, by part 4 of [Laws of the inverse](#lemma-inverse-laws), so $P$ is invertible by part 3 of that lemma. $P^{-1}$ is symmetric by part 4, and $P^{-1} = (P^{-1})^\top P P^{-1}$, so it is positive definite by part 2 of [Congruence](#theorem-congruence), since $P^{-1}$ has {term}`full column rank` by part 6 of Laws of the inverse and part 2 of [Rank](#theorem-rank). By [Determinants of products](#theorem-determinant-product) and [Determinants of triangular matrices](#lemma-triangular-determinants), $\det P = \det L \det L^\top = \big(\prod_i L_{ii}\big)^2 > 0$ ({term}`finite product`).

For the converse, $\begin{bmatrix} a & b \\ b & d \end{bmatrix}$ with $a > 0$ and $ad - b^2 > 0$ has the Schur complement $d - b^2/a = (ad - b^2)/a > 0$ of the positive definite $1 \times 1$ block $a$, so part 2 of [The Schur complement theorem](#theorem-positive-definite-blocks-lower-right) applies.
:::
::::

So the hypothesis "positive definite and invertible" in [The Schur complement theorem](#theorem-positive-definite-blocks-lower-right) can be shortened to "positive definite". The least-squares estimate needs one more case.

(theorem-full-column-rank-gram)=
::::{prf:theorem} Weighted Gram matrices {topics}`Weighted least-squares estimate, Full column rank, Gram matrix`
:enumerated: false

If $A \in \mathbb R^{m \times n}$ has {term}`full column rank` and $R \in \mathbb R^{m \times m}$ is a {term}`positive definite matrix`, then $A^\top R^{-1} A$ is positive definite, hence invertible ({term}`inverse matrix`, {term}`matrix transpose`).

:::{prf:proof}
:enumerated: false
:class: dropdown

$R^{-1}$ is positive definite by [Positive definite matrices are invertible](#theorem-positive-definite-invertible), so $A^\top R^{-1} A$ is positive definite by part 2 of [Congruence](#theorem-congruence), and invertible by Positive definite matrices are invertible again.
:::
::::

For example, in the stacked model of the Kalman filter, $A = \begin{bmatrix} I \\ H \end{bmatrix}$ has full column rank, so $A^\top R_n^{-1} A = \tilde Q^{-1} + H^\top R^{-1} H$ is invertible whenever $\tilde Q$ and $R$ are positive definite [@chiani-simple-derivation, eq. 16].

With $R = I$, the theorem and the Cholesky factorization turn independent columns into perpendicular unit vectors with the same span. The *Gram–Schmidt process* computes the same vectors one at a time.

(theorem-qr)=
::::{prf:theorem} QR factorization {topics}`QR factorization, Gram–Schmidt process, Upper triangular matrix`
:enumerated: false

If $A \in \mathbb R^{m \times n}$ has {term}`full column rank` and $n \ge 1$, then $A = QU$ for a matrix $Q \in \mathbb R^{m \times n}$ with $Q^\top Q = I_n$ and an {term}`upper triangular matrix` $U$ with $U_{ii} > 0$ for every $i$ ({term}`matrix transpose`, {term}`identity matrix`). For each $k \le n$, the first $k$ columns of $Q$ have the same {term}`span` as the first $k$ columns of $A$.

:::{prf:proof}
:enumerated: false
:class: dropdown

$A^\top A$ is positive definite, by [Weighted Gram matrices](#theorem-full-column-rank-gram) with $R = I$. By the [Cholesky factorization](#theorem-cholesky), $A^\top A = L L^\top$ with $L$ lower triangular with positive diagonal. Let $U := L^\top$, which is upper triangular and {term}`invertible <Invertible matrix>` by [Inverses of triangular matrices](#theorem-triangular-inverses), and $Q := A U^{-1}$. Then $A = QU$, and $Q^\top Q = L^{-1} A^\top A (L^\top)^{-1} = L^{-1} L L^\top (L^\top)^{-1} = I_n$, by [Laws of the inverse](#lemma-inverse-laws) and the [Laws of the transpose](#theorem-transpose-laws).

The $k$-th column of $QU$ is $\sum_{i \le k} U_{ik} q_i$, where $q_1, \ldots, q_n$ are the columns of $Q$, so the first $k$ columns of $A$ are in the span of $q_1, \ldots, q_k$. The matrix $U^{-1}$ is upper triangular too, so $Q = A U^{-1}$ gives the converse.
:::
::::

For example, $\begin{bmatrix} 3 & 1 \\ 4 & 3 \end{bmatrix} = \begin{bmatrix} 0.6 & -0.8 \\ 0.8 & 0.6 \end{bmatrix} \begin{bmatrix} 5 & 3 \\ 0 & 1 \end{bmatrix}$.

## Minimizing a quadratic function {topics}`Quadratic function, Completing the square`

A quadratic function with a positive definite matrix has exactly one lowest point, and completing the square finds it. This is how the Kalman estimate minimizes the weighted squared distance to the prediction and to the measurement.

(def-minimizer)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-minimizer
```
:::
::::

For example, $t \mapsto (t - 3)^2$ on $\mathbb R$ has exactly one minimizer, $\operatorname{argmin}_t (t - 3)^2 = 3$, and $t \mapsto 0$ has every $t$ as a minimizer, so $\operatorname{argmin}$ is not defined for it.

(theorem-quadratic-minimum)=
::::{prf:theorem} Minimizing a quadratic function {topics}`Gradient; of a quadratic function`
:enumerated: false

Let $M \in \mathbb R^{n \times n}$ be a {term}`positive definite matrix` with $n \ge 1$, let $b \in \mathbb R^n$ and $c \in \mathbb R$, and let $J(\xi) := \xi^\top M \xi - 2 b^\top \xi + c$ for $\xi \in \mathbb R^n$ ({term}`bilinear form`, {term}`dot product`). Let $\xi^* := M^{-1} b$ ({term}`inverse matrix`). Then:

1. $J(\xi) = J(\xi^*) + (\xi - \xi^*)^\top M (\xi - \xi^*)$ for every $\xi$, so $\xi^*$ is the only {term}`minimizer` of $J$: $\xi^* = \operatorname{argmin}_\xi J(\xi)$;
2. $J$ has the {term}`gradient` $\nabla J(\xi) = 2 (M \xi - b)$ at every $\xi$, which is $0$ exactly at $\xi = \xi^*$.

:::{prf:proof}
:enumerated: false
:class: dropdown

$M$ is invertible by [Positive definite matrices are invertible](#theorem-positive-definite-invertible), so $\xi^*$ is defined, and $M \xi^* = b$.

*Part 1.* Expanding with the [Laws of the dot product](#theorem-dot-product-laws), the symmetry of $M$ and $M \xi^* = b$, $(\xi - \xi^*)^\top M (\xi - \xi^*) = \xi^\top M \xi - 2 b^\top \xi + \xi^{*\top} M \xi^*$ and $J(\xi^*) = -\xi^{*\top} M \xi^* + c$, which add up to $J(\xi)$. The last term is positive for $\xi \neq \xi^*$, so $J(\xi) > J(\xi^*)$ for every $\xi \neq \xi^*$.

*Part 2.* For $i \le n$ and real $t$, $J(\xi + t e_i) = J(\xi) + 2t \, (M \xi - b)_i + t^2 M_{ii}$, by the same expansion, with $e_i^\top (M\xi - b) = (M \xi - b)_i$ ({term}`standard basis vector`). By [Rules of differentiation](#theorem-differentiation-rules), this function of $t$ has derivative $2 (M\xi - b)_i$ at $t = 0$, which is the $i$-th {term}`partial derivative` of $J$ at $\xi$. So $\nabla J(\xi) = 2(M\xi - b)$, which is $0$ exactly when $M \xi = b$, that is, when $\xi = \xi^*$, by part 6 of [Laws of the inverse](#lemma-inverse-laws).
:::
::::
