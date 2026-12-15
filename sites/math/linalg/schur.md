---
title: "The Schur complement"
subtitle: When a symmetric block matrix is positive semidefinite
label: page-schur-complement
# subject: Linear algebra
description: "Symmetric, positive semidefinite and positive definite matrices, completing the square in the quadratic form of a block matrix, and the Schur complement theorem: with a positive definite, invertible block D, a block matrix is positive semidefinite exactly when its Schur complement is."
---

The positive semidefinite matrices, defined below, are the real symmetric matrices $M$ whose quadratic form $x \mapsto x \cdot Mx$ never takes a negative value. This page proves the chapter's goal: if $D$ is positive definite and invertible, then the block matrix $\begin{pmatrix} A & B \\ B^\top & D \end{pmatrix}$ is positive semidefinite exactly when its Schur complement $A - B D^{-1} B^\top$ is. The proof completes the square in the quadratic form of the block matrix, first with the invertible block at the upper left, and then moves that block to the lower right by swapping the blocks.

## Positive semidefinite matrices

Over the complex numbers, the definitions below use the conjugate transpose in place of the transpose, and symmetric matrices become Hermitian ones. The entries here are real, and the conjugate transpose of a real matrix is its transpose.

(def-symmetric-matrix)=
::::{div}
% lean: Matrix.IsSymm, Matrix.IsHermitian, Matrix.isHermitian_iff_isSymm
:::{admonition}
:class: dictionary
```{embed} #term-symmetric matrix
```
:::
::::

(def-positive-semidefinite-matrix)=
::::{div}
% lean: Matrix.PosSemidef, Matrix.posSemidef_iff_dotProduct_mulVec, LeanProofs.SchurComplement.posSemidef, LeanProofs.SchurComplement.posSemidef_iff
:::{admonition}
:class: dictionary
```{embed} #term-positive semidefinite matrix
```
:::
::::

In the next definition, $x_i \neq 0$ for some $i \in I$ says that $x$ is not the vector whose entries are all $0$.

(def-positive-definite-matrix)=
::::{div}
% lean: Matrix.PosDef, Matrix.posDef_iff_dotProduct_mulVec, LeanProofs.SchurComplement.posDef, LeanProofs.SchurComplement.posDef_iff
:::{admonition}
:class: dictionary
```{embed} #term-positive definite matrix
```
:::
::::

(lemma-positive-definite-is-semidefinite)=
::::{prf:lemma} Positive definite matrices are positive semidefinite
:enumerated: false
% lean: Matrix.PosDef.posSemidef, LeanProofs.SchurComplement.posDef.posSemidef

Every {term}`positive definite matrix` is a {term}`positive semidefinite matrix`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $M$ be a positive definite $I \times I$ matrix. It is {term}`symmetric <Symmetric matrix>` by definition. Let $x$ be a vector on $I$. By [Excluded middle](#interface-excluded-middle), either $x_i \neq 0$ for some $i \in I$, or not.

In the first case, $0 < x \cdot Mx$, which gives $0 \le x \cdot Mx$, since $a < b$ means that $a \le b$ and $a \neq b$ ({term}`strict order`).

In the second case, $x_i = 0$ for every $i \in I$: by Excluded middle, $x_i = 0$ or $x_i \neq 0$, and the second would contradict the case. Then $x \cdot Mx = 0$ by part 3 of the [laws of the dot product](#theorem-dot-product-laws), and $0 \le 0$, since $\le$ is reflexive on the [ordered field](#interface-real-ordered-field) $\mathbb R$. Rewriting uses the [laws of equality](#interface-equality).
:::
::::

## Symmetric block matrices

A block matrix is symmetric when its diagonal blocks are and its two other blocks are transposes of each other. When the upper left block is symmetric and invertible, the block matrix is symmetric exactly when its Schur complement is.

(lemma-symmetric-block-matrices)=
::::{prf:lemma} Symmetric block matrices
:enumerated: false
% lean: Matrix.isHermitian_conjTranspose_mul_mul, Matrix.isHermitian_fromBlocks_iff, Matrix.isSymm_fromBlocks_iff, Matrix.IsHermitian.fromBlocks₁₁, LeanProofs.SchurComplement.transpose_mul_mul_symm, LeanProofs.SchurComplement.fromBlocks_symm_iff, LeanProofs.SchurComplement.fromBlocks₁₁_symm_iff

For {term}`finite sets <Finite set>` $I$ and $J$, an $I \times I$ {term}`matrix <Matrix>` $A$, an $I \times J$ matrix $B$, a $J \times I$ matrix $C$ and a $J \times J$ matrix $D$ ({term}`symmetric matrix`, {term}`block matrix`, {term}`matrix transpose`, {term}`matrix multiplication`, {term}`matrix difference`):

1. if an $I \times I$ matrix $P$ is symmetric, then so is $B^\top P B$;
2. $\begin{pmatrix} A & B \\ C & D \end{pmatrix}$ is symmetric if and only if $A^\top = A$, $B^\top = C$, $C^\top = B$ and $D^\top = D$;
3. if $A$ is symmetric and {term}`invertible <Invertible matrix>`, then $\begin{pmatrix} A & B \\ B^\top & D \end{pmatrix}$ is symmetric if and only if $D - B^\top A^{-1} B$ is ({term}`inverse matrix`).

:::{prf:proof}
:enumerated: false
:class: dropdown

The algebra of transposes is the [laws of the transpose](#theorem-transpose-laws), and rewriting uses the [laws of equality](#interface-equality).

*Part 1.* By part 2 of the laws of the transpose, twice, $((B^\top P) B)^\top = B^\top (B^\top P)^\top = B^\top (P^\top (B^\top)^\top)$, which is $B^\top (P B)$ by $P^\top = P$ and part 1 of the laws of the transpose. Part 1 of the [laws of products](#theorem-matrix-multiplication-laws) regroups it as $(B^\top P) B$.

*Part 2.* By part 1 of [Transposes of block matrices](#lemma-block-transpose), the transpose of the block matrix is $\begin{pmatrix} A^\top & C^\top \\ B^\top & D^\top \end{pmatrix}$, and by part 2 of that lemma it equals $\begin{pmatrix} A & B \\ C & D \end{pmatrix}$ exactly when $A^\top = A$, $C^\top = B$, $B^\top = C$ and $D^\top = D$.

*Part 3.* Let $S := B^\top A^{-1} B$. Since $A$ is symmetric, so is $A^{-1}$, by part 2 of the [laws of the inverse](#lemma-inverse-laws), and so $S$ is symmetric by part 1. By part 2, the block matrix is symmetric exactly when $A^\top = A$, $B^\top = B^\top$, $(B^\top)^\top = B$ and $D^\top = D$. The first three hold: the first by hypothesis, the second by the laws of equality, and the third by part 1 of the laws of the transpose. It remains to show that $D^\top = D$ exactly when $(D - S)^\top = D - S$. By part 1 of the laws of the transpose, $(D - S)^\top = D^\top - S^\top = D^\top - S$. If $D^\top = D$, this is $D - S$. Conversely, if $D^\top - S = D - S$, then $(D^\top)_{ij} - S_{ij} = D_{ij} - S_{ij}$ for all $i, j \in J$, so $(D^\top)_{ij} = D_{ij}$, by adding $S_{ij}$ to both sides in the {term}`commutative ring` $\mathbb R$ ([ℝ is an ordered field](#interface-real-ordered-field)), and $D^\top = D$ by [function extensionality](#interface-function-extensionality).
:::
::::

## Completing the square

The quadratic form of the block matrix $\begin{pmatrix} A & B \\ B^\top & D \end{pmatrix}$ at the vector $[x, y]$ is $x \cdot Ax + 2\, x \cdot By + y \cdot Dy$, as the proof below shows. When $A$ is invertible, the cross term $2\, x \cdot By$ can be absorbed into the first term, by replacing $x$ with $x + A^{-1}(By)$. What is left over is the quadratic form of the Schur complement $D - B^\top A^{-1} B$ at $y$. This is the matrix form of completing the square, $a s^2 + 2 b s t + d t^2 = a (s + \tfrac{b}{a} t)^2 + (d - \tfrac{b^2}{a}) t^2$ for real numbers $a, b, d, s, t$ with $a \neq 0$.

(theorem-schur-complement-identity)=
::::{prf:theorem} The Schur complement identity
:enumerated: false
% lean: Matrix.schur_complement_eq₁₁, LeanProofs.SchurComplement.schur_complement_eq₁₁

For {term}`finite sets <Finite set>` $I$ and $J$, a {term}`symmetric <Symmetric matrix>` and {term}`invertible <Invertible matrix>` $I \times I$ {term}`matrix <Matrix>` $A$, an $I \times J$ matrix $B$, a $J \times J$ matrix $D$, and {term}`vectors <Vector>` $x$ on $I$ and $y$ on $J$, let $v := A^{-1}(By)$ ({term}`block matrix`, {term}`inverse matrix`, {term}`matrix-vector product`, {term}`matrix multiplication`, {term}`matrix difference`, {term}`matrix transpose`, {term}`vector sum`, {term}`dot product`). Then

$$[x, y] \cdot \begin{pmatrix} A & B \\ B^\top & D \end{pmatrix} [x, y] = (x + v) \cdot A(x + v) + y \cdot (D - B^\top A^{-1} B)\, y.$$

:::{prf:proof}
:enumerated: false
:class: dropdown

Rewriting uses the [laws of equality](#interface-equality). The parts cited below are those of the [laws of the dot product](#theorem-dot-product-laws), of the [laws of products](#theorem-matrix-multiplication-laws) and of the [laws of the transpose](#theorem-transpose-laws).

*The vector $v$ completes the square.* By part 2 of the laws of products, the definition of $A^{-1}$ and the [laws of the identity matrix](#theorem-identity-matrix-laws),

$$Av = A(A^{-1}(By)) = (A A^{-1})(By) = \mathbf 1_I (By) = By.$$

So, for every vector $u$ on $I$, $u \cdot Av = u \cdot By$, and part 3 of the laws of the transpose, with $A^\top = A$, gives $v \cdot Au = v \cdot A^\top u = u \cdot Av = u \cdot By$.

*The left side.* By part 3 of [Products with block matrices](#lemma-block-vector-products), the left side is $x \cdot Ax + x \cdot By + y \cdot B^\top x + y \cdot Dy$, and $y \cdot B^\top x = x \cdot By$ by part 3 of the laws of the transpose. So the left side is

$$x \cdot Ax + x \cdot By + x \cdot By + y \cdot Dy.$$

*The first term on the right.* By part 3 of the laws of products, $A(x + v) = Ax + Av$, and part 2 of the laws of the dot product, applied to each argument in turn, expands $(x + v) \cdot (Ax + Av)$ into $x \cdot Ax + v \cdot Ax + x \cdot Av + v \cdot Av$. By the first step, with $u := x$ and then with $u := v$, this is

$$x \cdot Ax + x \cdot By + x \cdot By + v \cdot By.$$

*The second term on the right.* By part 4 of the laws of products, $y \cdot (D - B^\top A^{-1} B)\, y = y \cdot Dy - y \cdot (B^\top A^{-1} B)\, y$. By part 2 of the laws of products, twice, $(B^\top A^{-1} B)\, y = (B^\top A^{-1})(By) = B^\top (A^{-1}(By)) = B^\top v$, and $y \cdot B^\top v = v \cdot By$ by part 3 of the laws of the transpose. So the second term is $y \cdot Dy - v \cdot By$.

*Adding up.* The right side is $x \cdot Ax + x \cdot By + x \cdot By + v \cdot By + y \cdot Dy - v \cdot By$. This is the left side, since $(a + b) - b = a$ and $+$ is associative and commutative in the {term}`commutative ring` $\mathbb R$ ([ℝ is an ordered field](#interface-real-ordered-field)).
:::
::::

## The Schur complement theorem

With the square completed, positivity of the block matrix and positivity of the Schur complement are two views of the same quadratic form. Choosing $x$ so that every entry of $x + v$ is $0$ removes the first square, and every vector on $I \sqcup J$ splits into its two halves.

(theorem-positive-definite-blocks-upper-left)=
::::{prf:theorem} Schur complement of the upper left block
:enumerated: false
% lean: Matrix.PosDef.fromBlocks₁₁, LeanProofs.SchurComplement.fromBlocks₁₁

For {term}`finite sets <Finite set>` $I$ and $J$, an $I \times I$ {term}`matrix <Matrix>` $A$, an $I \times J$ matrix $B$ and a $J \times J$ matrix $D$: if $A$ is a {term}`positive definite matrix` and {term}`invertible <Invertible matrix>`, then the {term}`block matrix` $\begin{pmatrix} A & B \\ B^\top & D \end{pmatrix}$ is a {term}`positive semidefinite matrix` if and only if $D - B^\top A^{-1} B$ is ({term}`inverse matrix`, {term}`matrix transpose`, {term}`matrix multiplication`, {term}`matrix difference`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $M := \begin{pmatrix} A & B \\ B^\top & D \end{pmatrix}$ and $S := D - B^\top A^{-1} B$, and for each vector $y$ on $J$ let $v_y := A^{-1}(By)$. Both sides of the claim say that a matrix is {term}`symmetric <Symmetric matrix>` and that its quadratic form is nonnegative. Since $A$ is symmetric, by the definition of a positive definite matrix, $M$ is symmetric exactly when $S$ is, by part 3 of [Symmetric block matrices](#lemma-symmetric-block-matrices). Rewriting uses the [laws of equality](#interface-equality).

*If $M$ is positive semidefinite,* let $y$ be a vector on $J$, and let $x$ be the vector on $I$ with $x_i := -(v_y)_i$. Then $(x + v_y)_i = -(v_y)_i + (v_y)_i = 0$ for every $i \in I$, by the laws of the {term}`commutative ring` $\mathbb R$ ([ℝ is an ordered field](#interface-real-ordered-field)), so $(x + v_y) \cdot A(x + v_y) = 0$ by part 3 of the [laws of the dot product](#theorem-dot-product-laws). By [the Schur complement identity](#theorem-schur-complement-identity), $0 \le [x, y] \cdot M[x, y] = 0 + y \cdot Sy = y \cdot Sy$.

*If $S$ is positive semidefinite,* let $z$ be a vector on $I \sqcup J$. By [Functions on a disjoint union](#lemma-functions-on-disjoint-unions), $z = [x, y]$ for a vector $x$ on $I$ and a vector $y$ on $J$. By the Schur complement identity, $z \cdot Mz = (x + v_y) \cdot A(x + v_y) + y \cdot Sy$. The first term is nonnegative because $A$ is positive semidefinite, by [Positive definite matrices are positive semidefinite](#lemma-positive-definite-is-semidefinite), and the second by the hypothesis on $S$. A sum of two nonnegative real numbers is nonnegative: for $0 \le a$ and $0 \le b$, $0 = 0 + 0 \le a + 0 \le a + b$, by the laws of an {term}`ordered field`, which $\mathbb R$ is.
:::
::::

Swapping the two blocks of indices reindexes the quadratic form, so it keeps a block matrix positive semidefinite.

(lemma-semidefinite-under-swap)=
::::{prf:lemma} Swapping the blocks
:enumerated: false
% lean: Matrix.posSemidef_submatrix_equiv, Matrix.fromBlocks_submatrix_sum_swap_sum_swap, LeanProofs.SchurComplement.posSemidef_submatrix_swap

For {term}`finite sets <Finite set>` $I$ and $J$, an $I \times I$ {term}`matrix <Matrix>` $A$, an $I \times J$ matrix $B$, a $J \times I$ matrix $C$ and a $J \times J$ matrix $D$: the {term}`block matrix` $\begin{pmatrix} A & B \\ C & D \end{pmatrix}$, with rows and columns indexed by $I \sqcup J$, is a {term}`positive semidefinite matrix` if and only if $\begin{pmatrix} D & C \\ B & A \end{pmatrix}$, with rows and columns indexed by $J \sqcup I$, is.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $M := \begin{pmatrix} A & B \\ C & D \end{pmatrix}$ and $M' := \begin{pmatrix} D & C \\ B & A \end{pmatrix}$. Rewriting uses the [laws of equality](#interface-equality).

*Symmetry.* By part 2 of [Symmetric block matrices](#lemma-symmetric-block-matrices), $M$ is {term}`symmetric <Symmetric matrix>` exactly when $A^\top = A$, $B^\top = C$, $C^\top = B$ and $D^\top = D$, and $M'$ is symmetric exactly when $D^\top = D$, $C^\top = B$, $B^\top = C$ and $A^\top = A$: the same four conditions.

*Quadratic forms.* For vectors $x$ on $I$ and $y$ on $J$, part 3 of [Products with block matrices](#lemma-block-vector-products) gives

$$[x, y] \cdot M[x, y] = x \cdot Ax + x \cdot By + y \cdot Cx + y \cdot Dy \quad \text{and} \quad [y, x] \cdot M'[y, x] = y \cdot Dy + y \cdot Cx + x \cdot By + x \cdot Ax,$$

which are equal by associativity and commutativity of $+$ in $\mathbb R$ ([ℝ is an ordered field](#interface-real-ordered-field)). If $M$ is positive semidefinite, then every vector on $J \sqcup I$ is $[y, x]$ for a vector $y$ on $J$ and a vector $x$ on $I$, by [Functions on a disjoint union](#lemma-functions-on-disjoint-unions), so its value under the quadratic form of $M'$ is that of $[x, y]$ under $M$, which is nonnegative. The converse is the same argument with $M$ and $M'$ exchanged.
:::
::::

The goal is the Schur complement theorem with the invertible block at the lower right. Swapping the blocks moves it to the upper left, where the [Schur complement of the upper left block](#theorem-positive-definite-blocks-upper-left) applies.

(theorem-positive-definite-blocks-lower-right)=
::::{prf:theorem} The Schur complement theorem
:enumerated: false
% lean: Matrix.PosDef.fromBlocks₂₂, LeanProofs.SchurComplement.fromBlocks₂₂, LeanProofs.SchurComplement.fromBlocks₂₂_iff_mathlib

For {term}`finite sets <Finite set>` $I$ and $J$, an $I \times I$ {term}`matrix <Matrix>` $A$, an $I \times J$ matrix $B$ and a $J \times J$ matrix $D$: if $D$ is a {term}`positive definite matrix` and {term}`invertible <Invertible matrix>`, then the {term}`block matrix` $\begin{pmatrix} A & B \\ B^\top & D \end{pmatrix}$ is a {term}`positive semidefinite matrix` if and only if $A - B D^{-1} B^\top$ is ({term}`inverse matrix`, {term}`matrix transpose`, {term}`matrix multiplication`, {term}`matrix difference`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By [Swapping the blocks](#lemma-semidefinite-under-swap), the block matrix is positive semidefinite exactly when $\begin{pmatrix} D & B^\top \\ B & A \end{pmatrix}$ is. Since $B = (B^\top)^\top$, by part 1 of the [laws of the transpose](#theorem-transpose-laws), that matrix is $\begin{pmatrix} D & B^\top \\ (B^\top)^\top & A \end{pmatrix}$. The [Schur complement of the upper left block](#theorem-positive-definite-blocks-upper-left), with $J$, $I$, $D$, $B^\top$ and $A$ in place of $I$, $J$, $A$, $B$ and $D$, says that this matrix is positive semidefinite exactly when $A - (B^\top)^\top D^{-1} B^\top$ is, and $(B^\top)^\top = B$ again. Rewriting uses the [laws of equality](#interface-equality).
:::
::::

This is the algebra behind the update step of a Kalman filter. Take $A := P$, the covariance of the state before a measurement, $B := P H^\top$ for a measurement matrix $H$, and $D := S := H P H^\top + R$, the covariance of the innovation, which is positive definite when $P$ is positive semidefinite and the covariance $R$ of the measurement noise is positive definite. Then, since $P^\top = P$, the block matrix $\begin{pmatrix} P & P H^\top \\ H P & S \end{pmatrix}$ is the covariance of the state together with the predicted measurement, and its Schur complement $P - P H^\top S^{-1} H P$ is the covariance of the state after the update. [The Schur complement theorem](#theorem-positive-definite-blocks-lower-right) says that the updated covariance is positive semidefinite exactly when the joint covariance is.
