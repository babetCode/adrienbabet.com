---
title: "The spectral theorem"
subtitle: Eigenvalues, orthogonal diagonalization of symmetric matrices, matrix square roots, and the singular value decomposition
label: page-spectral-theorem
# subject: Linear algebra
description: "Eigenvalues, eigenvectors and the characteristic polynomial; orthogonal matrices and Householder reflections; an eigenvector of every symmetric matrix by the extreme value theorem; the spectral theorem M = QΛQᵀ; the unique positive semidefinite square root of a positive semidefinite matrix, with the inverse square root that whitens noise; and the singular value decomposition A = UΣVᵀ."
---

Every symmetric matrix acts on space by stretching it along perpendicular directions: in suitable coordinates it is a diagonal matrix. This is the spectral theorem. The Kalman derivations use it for one thing: to take the square root of a covariance matrix. Chiani, Petris and Win reduce noise with a general covariance $R_n$ to noise with covariance $I$ by multiplying by $R_n^{-1/2}$, which they call whitening [@chiani-simple-derivation, Tool 1], and Masnadi-Shirazi, Masnadi-Shirazi and Dastgheib use $P^{1/2}$ to weight an estimation error [@masnadi-shirazi-step-by-step, Theorem 5.3]. A number has a square root when it is nonnegative; a matrix has one when it is positive semidefinite, and the spectral theorem is how we find it. {topics}`Symmetric matrix, Covariance matrix; square root`

## Eigenvalues and orthogonal matrices

(def-eigenvector)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-eigenvector
```
:::
::::

(def-eigenvalue)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-eigenvalue
```
:::
::::

For example, $\begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix} \begin{bmatrix} 1 \\ 1 \end{bmatrix} = 3 \begin{bmatrix} 1 \\ 1 \end{bmatrix}$ and $\begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix} \begin{bmatrix} 1 \\ -1 \end{bmatrix} = 1 \begin{bmatrix} 1 \\ -1 \end{bmatrix}$, so this matrix has eigenvalues $3$ and $1$, with perpendicular eigenvectors. The robot's $F$ has only the eigenvalue $1$, and its eigenvectors are the nonzero multiples of $e_1$: a constant velocity is not changed by the motion only when it is $0$.

The equation $Mv = \lambda v$ says that $(M - \lambda I)v = 0$, so the eigenvalues can be found from a determinant.

(lemma-characteristic-polynomial)=
::::{prf:lemma} Eigenvalues are roots {topics}`Eigenvalue; as a root, Characteristic polynomial, Determinant; and eigenvalues`
:enumerated: false

For $n \ge 1$ and $M \in \mathbb R^{n \times n}$, a real number $\lambda$ is an {term}`eigenvalue` of $M$ exactly when $\det(M - \lambda I_n) = 0$ ({term}`determinant`, {term}`identity matrix`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By the [Laws of products](#theorem-matrix-multiplication-laws), $\lambda$ is an eigenvalue exactly when $(M - \lambda I)v = 0$ for some $v \neq 0$. By [Tests for invertibility](#theorem-invertible-matrices), this holds exactly when $M - \lambda I$ is not {term}`invertible <Invertible matrix>`, which holds exactly when its determinant is $0$, by part 3 of [Determinants of products](#theorem-determinant-product).
:::
::::

For $n = 2$, $\det \begin{bmatrix} a - \lambda & b \\ c & d - \lambda \end{bmatrix} = \lambda^2 - (a + d) \lambda + (ad - bc)$, which is $(\lambda - 3)(\lambda - 1)$ for the matrix above. In general, $\det(M - \lambda I)$ is a polynomial in $\lambda$ of degree $n$, the *characteristic polynomial* of $M$. It need not have real roots: for the rotation $\begin{bmatrix} 0 & -1 \\ 1 & 0 \end{bmatrix}$ it is $\lambda^2 + 1$, and a quarter turn has no real eigenvector. For symmetric matrices, the next sections show that this cannot happen.

(def-orthogonal-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-orthogonal matrix
```
:::
::::

(def-diagonal-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-diagonal matrix
```
:::
::::

For example, a rotation $\begin{bmatrix} c & -s \\ s & c \end{bmatrix}$ with $c^2 + s^2 = 1$ is orthogonal, and so is $I_n$. The columns of an orthogonal matrix are perpendicular unit vectors, since the entry $(i, j)$ of $Q^\top Q$ is the dot product of columns $i$ and $j$.

(lemma-orthogonal-matrices)=
::::{prf:lemma} Orthogonal matrices
:enumerated: false

For {term}`orthogonal matrices <Orthogonal matrix>` $Q, Q' \in \mathbb R^{n \times n}$ and $Q'' \in \mathbb R^{k \times k}$: $Q^\top$ and $QQ'$ are orthogonal, $\begin{bmatrix} Q'' & 0 \\ 0 & Q \end{bmatrix}$ is orthogonal, and $\|Qx\| = \|x\|$ for every $x \in \mathbb R^n$ ({term}`Euclidean norm`, {term}`block matrix`).

:::{prf:proof}
:enumerated: false
:class: dropdown

$Q^\top$ is orthogonal because $(Q^\top)^\top = Q$, by part 1 of the [Laws of the transpose](#theorem-transpose-laws). $(QQ')^\top (QQ') = Q'^\top Q^\top Q Q' = Q'^\top Q' = I$, by part 2 of that theorem and the [Laws of products](#theorem-matrix-multiplication-laws), and likewise in the other order. The block matrix is orthogonal by part 1 of [Transposes and equality of block matrices](#lemma-block-transpose) and part 2 of [Products with block matrices](#lemma-block-vector-products). And $\|Qx\|^2 = x^\top Q^\top Q x = x^\top x$, by part 4 of [Laws of the dot product](#theorem-dot-product-laws).
:::
::::

A *Householder reflection* is the mirror image across a plane. It can carry $e_1$ to every unit vector, which lets us put any chosen eigenvector first.

(lemma-householder)=
::::{prf:lemma} Householder reflections {topics}`Householder reflection`
:enumerated: false

For every vector $q \in \mathbb R^n$ with $\|q\| = 1$, some {term}`symmetric <Symmetric matrix>` {term}`orthogonal matrix` $Q$ has $Q e_1 = q$ ({term}`Euclidean norm`, {term}`standard basis vector`).

:::{prf:proof}
:enumerated: false
:class: dropdown

If $q = e_1$, take $Q := I$. Otherwise let $v := q - e_1 \neq 0$. Then $v^\top v = q^\top q - 2 q_1 + 1 = 2 (1 - q_1)$ and $v^\top e_1 = q_1 - 1$, by the [Laws of the dot product](#theorem-dot-product-laws); and $q_1 \neq 1$, since $q_1 = 1$ and $\|q\| = 1$ would make the other coordinates $0$ and $q = e_1$. Let $Q := I - \frac{2}{v^\top v} v v^\top$ ({term}`outer product`). It is symmetric by part 5 of the Laws of the dot product, and

$$Q^2 = I - \frac{4}{v^\top v} v v^\top + \frac{4}{(v^\top v)^2} v (v^\top v) v^\top = I,$$

so $Q^\top Q = Q Q^\top = I$. Finally $Q e_1 = e_1 - \frac{2 (q_1 - 1)}{2(1 - q_1)} v = e_1 + v = q$. The algebra uses the laws of [ℝ as an ordered field](#interface-real-ordered-field) and the [Laws of products](#theorem-matrix-multiplication-laws).
:::
::::

## Every symmetric matrix has an eigenvector {topics}`Symmetric matrix; eigenvectors, Eigenvector; of a symmetric matrix, Extreme value theorem; used to find an eigenvector`

The direction in which a symmetric matrix stretches the most is an eigenvector. That direction exists because the unit vectors form a closed and bounded set, on which the stretch $x^\top M x$ attains a largest value by the [Extreme value theorem](#theorem-extreme-value).

(theorem-symmetric-eigenvector)=
::::{prf:theorem} Symmetric matrices have eigenvectors
:enumerated: false

For every {term}`symmetric <Symmetric matrix>` $M \in \mathbb R^{n \times n}$ with $n \ge 1$, some $q \in \mathbb R^n$ with $\|q\| = 1$ is an {term}`eigenvector` of $M$, with {term}`eigenvalue` $\lambda = q^\top M q = \max\{x^\top M x : \|x\| = 1\}$ ({term}`Euclidean norm`, {term}`bilinear form`).

:::{prf:proof}
:enumerated: false
:class: dropdown

The set $S := \{x \in \mathbb R^n : x^\top x = 1\}$ contains $e_1$, is a {term}`closed set` by part 2 of [Sets given by inequalities](#lemma-open-and-closed-sets), and is a {term}`bounded set` since $d(x, 0) = \|x\| = 1$ on it ({term}`Euclidean distance`). The functions $x \mapsto x^\top x$ and $x \mapsto x^\top M x = \sum_{i, j} M_{ij} x_i x_j$ are {term}`continuous <Continuous function>` by [Laws of continuity](#theorem-continuity-laws). By the [Extreme value theorem](#theorem-extreme-value), some $q \in S$ has $x^\top M x \le \lambda := q^\top M q$ for every $x \in S$.

*$y^\top M q = 0$ whenever $y^\top q = 0$.* For such $y$ and real $t$, $\|q + ty\|^2 = 1 + t^2 y^\top y \ge 1$, so $(q + ty)/\|q + ty\| \in S$, and $(q + ty)^\top M (q + ty) \le \lambda \|q + t y\|^2$. Expanding with the [Laws of the dot product](#theorem-dot-product-laws) and the symmetry of $M$, $2 t a + t^2 c \le 0$ for every $t$, where $a := y^\top M q$ and $c := y^\top M y - \lambda y^\top y$. If $a \neq 0$, then $t := a/(|c| + 1)$ gives $2ta + t^2 c \ge t(2a - t|c|) = \frac{a^2}{|c| + 1}\big(2 - \frac{|c|}{|c| + 1}\big) > 0$, a contradiction. So $a = 0$.

*$Mq = \lambda q$.* Let $w := Mq - \lambda q$. Then $q^\top w = q^\top M q - \lambda q^\top q = 0$, so $w^\top M q = 0$ by the previous step, and $w^\top w = w^\top M q - \lambda w^\top q = 0$. So $w = 0$ by part 2 of the Laws of the dot product. The algebra uses the laws of [ℝ as an ordered field](#interface-real-ordered-field).
:::
::::

## The spectral theorem {topics}`Spectral theorem, Orthogonal matrix, Diagonal matrix`

(theorem-spectral)=
::::{prf:theorem} The spectral theorem
:enumerated: false

For every {term}`symmetric <Symmetric matrix>` $M \in \mathbb R^{n \times n}$ with $n \ge 1$, there are an {term}`orthogonal matrix` $Q$ and a {term}`diagonal matrix` $\Lambda$ with $M = Q \Lambda Q^\top$. Each diagonal entry $\Lambda_{jj}$ is an {term}`eigenvalue` of $M$, with the $j$-th column of $Q$ as an {term}`eigenvector`.

:::{prf:proof}
:enumerated: false
:class: dropdown

By induction on $n$. For $n = 1$, take $Q := I_1$ and $\Lambda := M$. For $n \ge 2$, [Symmetric matrices have eigenvectors](#theorem-symmetric-eigenvector) gives a unit vector $q$ with $Mq = \lambda q$, and [Householder reflections](#lemma-householder) a symmetric orthogonal $H$ with $H e_1 = q$, so $H q = H H e_1 = e_1$. The matrix $H M H$ is symmetric by part 3 of the [Laws of the transpose](#theorem-transpose-laws), and $H M H e_1 = H M q = \lambda H q = \lambda e_1$, so its first column is $\lambda e_1$ and, by symmetry, its first row is $\lambda$ followed by zeros. So $H M H = \begin{bmatrix} \lambda & 0 \\ 0 & M' \end{bmatrix}$, with $M'$ symmetric by [Symmetric block matrices](#lemma-symmetric-block-matrices). By the induction hypothesis $M' = Q' \Lambda' Q'^\top$. Let $Q := H \begin{bmatrix} 1 & 0 \\ 0 & Q' \end{bmatrix}$, orthogonal by [Orthogonal matrices](#lemma-orthogonal-matrices), and $\Lambda := \begin{bmatrix} \lambda & 0 \\ 0 & \Lambda' \end{bmatrix}$, which is diagonal. Since $H H = I$,

$$M = H \begin{bmatrix} \lambda & 0 \\ 0 & Q' \Lambda' Q'^\top \end{bmatrix} H = Q \Lambda Q^\top,$$

by part 2 of [Products with block matrices](#lemma-block-vector-products) and the [Laws of the transpose](#theorem-transpose-laws). Finally $MQ = Q \Lambda Q^\top Q = Q \Lambda$, whose $j$-th column is $\Lambda_{jj}$ times the $j$-th column $q_j$ of $Q$, by part 5 of the [Laws of products](#theorem-matrix-multiplication-laws); and $q_j \neq 0$ because $q_j^\top q_j = (Q^\top Q)_{jj} = 1$.
:::
::::

For example, $\begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix} = Q \begin{bmatrix} 3 & 0 \\ 0 & 1 \end{bmatrix} Q^\top$ with $Q = \frac{1}{\sqrt 2} \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}$.

(theorem-definite-eigenvalues)=
::::{prf:theorem} Eigenvalues of positive semidefinite matrices {topics}`Eigenvalue; of a positive semidefinite matrix, Positive semidefinite matrix; eigenvalues, Positive definite matrix; eigenvalues`
:enumerated: false

Let $M = Q \Lambda Q^\top$ as in [the spectral theorem](#theorem-spectral). Then $M$ is a {term}`positive semidefinite matrix` exactly when every $\Lambda_{jj} \ge 0$, and a {term}`positive definite matrix` exactly when every $\Lambda_{jj} > 0$.

:::{prf:proof}
:enumerated: false
:class: dropdown

For $x \in \mathbb R^n$, let $y := Q^\top x$; then $x = Q y$, and $x^\top M x = y^\top \Lambda y = \sum_j \Lambda_{jj} y_j^2$, by part 4 of the [Laws of the dot product](#theorem-dot-product-laws) and the [Laws of products](#theorem-matrix-multiplication-laws). If every $\Lambda_{jj} \ge 0$, this is nonnegative; if every $\Lambda_{jj} > 0$ and $x \neq 0$, then $y \neq 0$, since $x = Qy$, and it is positive. Conversely, $x := Q e_j$ gives $y = e_j$ and $x^\top M x = \Lambda_{jj}$, with $x \neq 0$.
:::
::::

## Square roots of positive semidefinite matrices {topics}`Positive semidefinite matrix; square root`

(theorem-psd-square-root)=
::::{prf:theorem} Square roots of positive semidefinite matrices
:enumerated: false

For every {term}`positive semidefinite matrix` $M \in \mathbb R^{n \times n}$ with $n \ge 1$, exactly one positive semidefinite $S \in \mathbb R^{n \times n}$ has $S^2 = M$. If $M$ is a {term}`positive definite matrix`, so is $S$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Existence.* Write $M = Q \Lambda Q^\top$ by [the spectral theorem](#theorem-spectral), with $\Lambda_{jj} \ge 0$ by [Eigenvalues of positive semidefinite matrices](#theorem-definite-eigenvalues). Let $\Sigma$ be the {term}`diagonal matrix` with $\Sigma_{jj} := \sqrt{\Lambda_{jj}}$ ({term}`square root`), and $S := Q \Sigma Q^\top$. Then $S$ is symmetric, positive semidefinite by the same theorem, positive definite when every $\Lambda_{jj} > 0$, and $S^2 = Q \Sigma Q^\top Q \Sigma Q^\top = Q \Sigma^2 Q^\top = M$.

*Uniqueness.* Let $S$ and $T$ be positive semidefinite with $S^2 = T^2 = M$. The difference $S - T$ is symmetric, so by the spectral theorem each of its eigenvalues $\mu$, with an eigenvector $v$, is one of its diagonal entries $\Lambda_{jj}$. Since $S^2 - T^2 = S(S - T) + (S - T) T$,

$$0 = v^\top (S^2 - T^2) v = \mu \, v^\top S v + \big((S - T)v\big)^\top T v = \mu \big(v^\top S v + v^\top T v\big),$$

by the [Laws of the dot product](#theorem-dot-product-laws). If $\mu \neq 0$, then $v^\top S v = v^\top T v = 0$, both being nonnegative, so $Sv = Tv = 0$ by [Positive definite matrices are positive semidefinite](#lemma-positive-definite-is-semidefinite), and $\mu v = (S - T) v = 0$, which contradicts $\mu \neq 0$ and $v \neq 0$. So every eigenvalue of $S - T$ is $0$, and $S - T = Q' \, 0 \, Q'^\top = 0$, by the spectral theorem for $S - T$.
:::
::::

(def-matrix-square-root)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-matrix square root
```
:::
::::

(def-inverse-square-root)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-inverse square root
```
:::
::::

For example, $\begin{bmatrix} 4 & 0 \\ 0 & 9 \end{bmatrix}^{1/2} = \begin{bmatrix} 2 & 0 \\ 0 & 3 \end{bmatrix}$ and $(0.04)^{-1/2} = 5$, the factor that turns the robot's position reading, with noise of variance $0.04$, into one with noise of variance $1$.

(lemma-whitening)=
::::{prf:lemma} Whitening {topics}`Whitening`
:enumerated: false

For a {term}`positive definite matrix` $R$, $R^{-1/2}$ is symmetric and positive definite, $R^{-1/2} R^{-1/2} = R^{-1}$, and $R^{-1/2} R R^{-1/2} = I$ ({term}`inverse square root`, {term}`matrix square root`, {term}`inverse matrix`).

:::{prf:proof}
:enumerated: false
:class: dropdown

$R^{1/2}$ is positive definite by [Square roots of positive semidefinite matrices](#theorem-psd-square-root), so it is invertible with a positive definite inverse, by [Positive definite matrices are invertible](#theorem-positive-definite-invertible). Then $R^{-1/2} R^{-1/2} = (R^{1/2} R^{1/2})^{-1} = R^{-1}$, by part 3 of [Laws of the inverse](#lemma-inverse-laws), and $R^{-1/2} R R^{-1/2} = R^{-1/2} R^{1/2} R^{1/2} R^{-1/2} = I$.
:::
::::

## The singular value decomposition

The spectral theorem is about symmetric matrices. For every other matrix, also one that is not square, there is a similar statement with two orthogonal matrices instead of one: the matrix takes some perpendicular directions to perpendicular directions, and stretches each of them by a factor.

(def-singular-value)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-singular value
```
:::
::::

(theorem-singular-value-decomposition)=
::::{prf:theorem} The singular value decomposition {topics}`Singular value decomposition, Orthogonal matrix; in the singular value decomposition, Rank; and singular values`
:enumerated: false

For every $A \in \mathbb R^{m \times n}$ with $m, n \ge 1$, there are {term}`orthogonal matrices <Orthogonal matrix>` $U \in \mathbb R^{m \times m}$ and $V \in \mathbb R^{n \times n}$ and a matrix $\Sigma \in \mathbb R^{m \times n}$ with $\Sigma_{ii} \ge 0$ and $\Sigma_{ij} = 0$ for $i \neq j$, such that $A = U \Sigma V^\top$ ({term}`matrix transpose`). Each $\Sigma_{ii}$ is a {term}`singular value` of $A$, every singular value that is not $0$ is one of them, and $\operatorname{rank} A$ is the number of $i$ with $\Sigma_{ii} \neq 0$ ({term}`rank`).

:::{prf:proof}
:enumerated: false
:class: dropdown

*Existence.* We use induction on the smaller of $m$ and $n$. If $A = 0$, take $\Sigma := 0$ and identity matrices. Otherwise $A^\top A$ is symmetric, and by [Symmetric matrices have eigenvectors](#theorem-symmetric-eigenvector) some $q$ with $\|q\| = 1$ has $A^\top A q = \lambda q$, where $\lambda = q^\top A^\top A q = \|Aq\|^2$ is the largest value of $\|Ax\|^2$ for $\|x\| = 1$ ({term}`Euclidean norm`). Since $A \neq 0$, some $e_j$ has $A e_j \neq 0$, so $\lambda > 0$. Let $\sigma := \sqrt{\lambda}$ and $u := \frac{1}{\sigma} A q$ ({term}`square root`). Then $\|u\| = 1$, $Aq = \sigma u$ and $A^\top u = \frac{1}{\sigma} \lambda q = \sigma q$.

By [Householder reflections](#lemma-householder), some symmetric orthogonal $G$ and $H$ have $G e_1 = u$ and $H e_1 = q$, so $G u = e_1$ and $H q = e_1$. Then $G A H e_1 = G A q = \sigma e_1$ and $(GAH)^\top e_1 = H A^\top u = \sigma e_1$. So the first column of $GAH$ is $\sigma e_1$ and its first row is $\sigma$ followed by zeros. If $m = 1$ or $n = 1$, then $\Sigma := GAH$, $U := G$ and $V := H$ work. Otherwise $GAH = \begin{bmatrix} \sigma & 0 \\ 0 & A' \end{bmatrix}$ ({term}`block matrix`), and the induction hypothesis gives $A' = U' \Sigma' V'^\top$. Let $U := G \begin{bmatrix} 1 & 0 \\ 0 & U' \end{bmatrix}$, $\Sigma := \begin{bmatrix} \sigma & 0 \\ 0 & \Sigma' \end{bmatrix}$ and $V := H \begin{bmatrix} 1 & 0 \\ 0 & V' \end{bmatrix}$. By [Orthogonal matrices](#lemma-orthogonal-matrices), $U$ and $V$ are orthogonal, and $U \Sigma V^\top = G (GAH) H = A$, by part 2 of [Products with block matrices](#lemma-block-vector-products).

*Singular values.* $A^\top A = V \Sigma^\top \Sigma V^\top$, and $\Sigma^\top \Sigma$ is {term}`diagonal <Diagonal matrix>` with entries $\Sigma_{ii}^2$ for $i \le m$ and $0$ for $i > m$. So $A^\top A - \lambda I = V (\Sigma^\top \Sigma - \lambda I) V^\top$, and by [Eigenvalues are roots](#lemma-characteristic-polynomial) and [Tests for invertibility](#theorem-invertible-matrices), the eigenvalues of $A^\top A$ are the diagonal entries of $\Sigma^\top \Sigma$: a diagonal matrix is invertible exactly when none of its diagonal entries is $0$. Taking square roots gives the claims.

*Rank.* $U$ and $V^\top$ are invertible, so $\operatorname{rank} A = \operatorname{rank} \Sigma$, by [The rank of a product](#theorem-rank-of-products). The column space of $\Sigma$ is the {term}`span` of the $e_i$ with $\Sigma_{ii} \neq 0$, which are {term}`linearly independent`.
:::
::::

For example, $\begin{bmatrix} 0 & 2 \\ 1 & 0 \end{bmatrix} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} \begin{bmatrix} 2 & 0 \\ 0 & 1 \end{bmatrix} \begin{bmatrix} 0 & 1 \\ 1 & 0 \end{bmatrix}$, so the singular values are $2$ and $1$: the unit circle becomes an ellipse with half-axes of these lengths.
