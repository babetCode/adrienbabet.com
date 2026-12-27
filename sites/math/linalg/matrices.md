---
title: "Vectors and matrices"
subtitle: Vectors in ℝⁿ and m × n matrices, their sums, products and transposes, dot products and lengths
label: page-vectors-and-matrices
# subject: Linear algebra
description: "Vectors in ℝⁿ and real m × n matrices: sums, scalar multiples, the matrix-vector and matrix products, the identity matrix and standard basis vectors, the transpose and symmetric matrices, the dot product, outer products, the Euclidean norm and the Cauchy–Schwarz inequality, with the laws of each."
---

A Kalman filter keeps its estimate of a system's state as a list of numbers, such as a position and a velocity, and describes how the state moves and how it is measured by tables of numbers. The lists are vectors and the tables are matrices. This page defines both, the operations on them, and the laws those operations obey. The later pages of the chapter, and the [Kalman filter](#page-kalman-filter) chapter, use these laws on nearly every line.

The running example is the robot of Chiani, Petris and Win [@chiani-simple-derivation]: a robot moves along a line, its state is its position $d$ and velocity $\dot d$, and every half second a sensor measures its position. Each section ends with what its definitions say about the robot.

As in the [Real analysis](#page-real-analysis) chapter, a law of the ordered field $\mathbb R$, such as $a(b + c) = ab + ac$, is cited as [ℝ is an ordered field](#interface-real-ordered-field).

## Vectors

A vector is a point of the {term}`Euclidean space` $\mathbb R^n$ of the Real analysis chapter, seen as a list of numbers to compute with.

(def-vector)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-vector
```
:::
::::

For example, the robot's state at time $0$ is estimated as $\hat x_0 = \begin{bmatrix} 0 \\ 4 \end{bmatrix} \in \mathbb R^2$: position $0$ and velocity $4$. Two vectors are equal when their coordinates are, by [Function extensionality](#interface-function-extensionality).

Vectors are added, subtracted and scaled coordinate by coordinate.

(def-vector-sum)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-vector sum
```
:::
::::

(def-vector-difference)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-vector difference
```
:::
::::

(def-scalar-multiple-of-a-vector)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-scalar multiple of a vector
```
:::
::::

For example, $\begin{bmatrix} 0 \\ 4 \end{bmatrix} + 0.5 \begin{bmatrix} 4 \\ 0 \end{bmatrix} = \begin{bmatrix} 2 \\ 4 \end{bmatrix}$: after half a second at velocity $4$, the robot has moved $2$. The zero vector $0 = (0, \ldots, 0)$ of the page [Points and sets in ℝⁿ](#page-points-and-sets-in-euclidean-space) has $x + 0 = x$ for every $x$.

## Matrices

A matrix is a rectangular table of real numbers. We record it as the list of its rows, each row a vector.

(def-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-matrix
```
:::
::::

(def-column-of-a-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-column of a matrix
```
:::
::::

We write a matrix as its table of entries, row by row. For example, the robot's state moves by

$$F = \begin{bmatrix} 1 & 0.5 \\ 0 & 1 \end{bmatrix} \in \mathbb R^{2 \times 2},$$

with $F_{11} = 1$, $F_{12} = 0.5$, $F_{21} = 0$ and $F_{22} = 1$. Its first row is $(1, 0.5)$ and its second column is $\begin{bmatrix} 0.5 \\ 1 \end{bmatrix}$. The sensor reads the position only, which the $1 \times 2$ matrix $H = \begin{bmatrix} 1 & 0 \end{bmatrix}$ records. By [Function extensionality](#interface-function-extensionality), applied to each row and then to the list of rows, two matrices of the same size are equal when their entries are.

(def-matrix-sum)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-matrix sum
```
:::
::::

(def-matrix-difference)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-matrix difference
```
:::
::::

(def-scalar-multiple-of-a-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-scalar multiple of a matrix
```
:::
::::

(def-zero-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-zero matrix
```
:::
::::

For example, the robot's process noise has covariance $Q = 0.01 \, I_2$, the scalar multiple of the identity matrix defined below, and $F - I_2 = \begin{bmatrix} 0 & 0.5 \\ 0 & 0 \end{bmatrix}$.

(theorem-vector-and-matrix-arithmetic)=
::::{prf:theorem} Arithmetic of vectors and matrices {topics}`Vector sum, Scalar multiple of a vector`
:enumerated: false

For all {term}`vectors <Vector>` $x, y, z \in \mathbb R^n$ and real numbers $a, b$ ({term}`vector sum`, {term}`vector difference`, {term}`scalar multiple of a vector`):

1. $(x + y) + z = x + (y + z)$, $x + y = y + x$, $x + 0 = x$ and $x - x = 0$;
2. $a (x + y) = a x + a y$, $(a + b) x = a x + b x$, $(ab) x = a (b x)$ and $1 x = x$;
3. $x - y = x + (-1) y$.

The same laws hold for $m \times n$ {term}`matrices <Matrix>` $A$, $B$ and $C$ in place of $x$, $y$ and $z$, with the {term}`zero matrix` in place of $0$ ({term}`matrix sum`, {term}`matrix difference`, {term}`scalar multiple of a matrix`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Each side is computed coordinate by coordinate, or entry by entry, and each law is the same law of [ℝ as an ordered field](#interface-real-ordered-field) for those numbers. Two vectors or matrices with the same coordinates or entries are equal, by [Function extensionality](#interface-function-extensionality).
:::
::::

## Products

A matrix acts on a vector: row by row, it multiplies the vector's coordinates by the row's entries and adds them up. This is how $F$ moves the robot's state.

(def-matrix-vector-product)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-matrix-vector product
```
:::
::::

For example,

$$F \hat x_0 = \begin{bmatrix} 1 & 0.5 \\ 0 & 1 \end{bmatrix} \begin{bmatrix} 0 \\ 4 \end{bmatrix} = \begin{bmatrix} 1 \cdot 0 + 0.5 \cdot 4 \\ 0 \cdot 0 + 1 \cdot 4 \end{bmatrix} = \begin{bmatrix} 2 \\ 4 \end{bmatrix}, \qquad H F \hat x_0 = \begin{bmatrix} 1 & 0 \end{bmatrix} \begin{bmatrix} 2 \\ 4 \end{bmatrix} = 2,$$

the robot's predicted state and predicted position reading after half a second. (Here $H F \hat x_0 \in \mathbb R^1$, which we write as the number $2$.)

The product of two matrices is the matrix whose columns are the first matrix times the columns of the second, so that applying $B$ and then $A$ is the same as applying $AB$.

(def-matrix-multiplication)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-matrix multiplication
```
:::
::::

For example, $F F = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$ moves the state by one second, and $H F = \begin{bmatrix} 1 & 0.5 \end{bmatrix}$ predicts the position reading half a second ahead. The product depends on the order: $\begin{bmatrix} 0 & 1 \\ 0 & 0 \end{bmatrix} \begin{bmatrix} 0 & 0 \\ 1 & 0 \end{bmatrix} = \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}$, while the product in the other order is $\begin{bmatrix} 0 & 0 \\ 0 & 1 \end{bmatrix}$.

(theorem-matrix-multiplication-laws)=
::::{prf:theorem} Laws of products
:enumerated: false

For matrices $A, A' \in \mathbb R^{m \times n}$, $B, B' \in \mathbb R^{n \times p}$ and $C \in \mathbb R^{p \times q}$, vectors $x, y \in \mathbb R^n$ and $z \in \mathbb R^p$, and a real number $c$ ({term}`matrix multiplication`, {term}`matrix-vector product`, {term}`matrix sum`, {term}`scalar multiple of a matrix`, {term}`vector sum`, {term}`scalar multiple of a vector`):

1. $(AB)C = A(BC)$ and $(AB)z = A(Bz)$;
2. $A(B + B') = AB + AB'$, $(A + A')B = AB + A'B$, $A(x + y) = Ax + Ay$ and $(A + A')x = Ax + A'x$, and the same with $-$ in place of $+$;
3. $(cA)B = c(AB) = A(cB)$ and $A(cx) = c(Ax) = (cA)x$;
4. $A 0 = 0$ and $0 x = 0$, for zero vectors and {term}`zero matrices <Zero matrix>` of the right sizes;
5. the $k$-th {term}`column <Column of a matrix>` of $AB$ is $A$ times the $k$-th column of $B$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Two matrices are equal when their entries are, and two vectors when their coordinates are, by [Function extensionality](#interface-function-extensionality). Each entry is a {term}`finite sum`, and the [laws of finite sums](#interface-finite-sum-laws), with the laws of [ℝ as an ordered field](#interface-real-ordered-field), give each part.

*Part 1.* For $i \le m$ and $l \le q$, part 2 of the laws of finite sums moves $C_{kl}$ into the inner sum, associativity of multiplication regroups each term, part 4 exchanges the two sums, and part 2 takes $A_{ij}$ out:

$$((AB)C)_{il} = \sum_{k = 1}^p \Big( \sum_{j = 1}^n A_{ij} B_{jk} \Big) C_{kl} = \sum_{j = 1}^n A_{ij} \sum_{k = 1}^p B_{jk} C_{kl} = (A(BC))_{il}.$$

The law for $z$ is the same computation with $z_k$ in place of $C_{kl}$.

*Parts 2 and 3* follow from distributivity and from part 1 and part 2 of the laws of finite sums: for example $(A(x + y))_i = \sum_j A_{ij}(x_j + y_j) = \sum_j A_{ij} x_j + \sum_j A_{ij} y_j$.

*Part 4.* Each term of each sum is a product with a factor $0$, and part 3 of the laws of finite sums gives $0$.

*Part 5.* Both vectors have $i$-th coordinate $\sum_j A_{ij} B_{jk}$.
:::
::::

By part 1, a product of three or more matrices doesn't depend on how it is grouped, so we write $ABC$ for $(AB)C$ and $ABx$ for $(AB)x$.

## The identity matrix and the standard basis

The identity matrix leaves every vector unchanged. Its entries, and those of the standard basis vectors, are given by the Kronecker delta.

(def-kronecker-delta)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-kronecker delta
```
:::
::::

(def-identity-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-identity matrix
```
:::
::::

(def-standard-basis-vector)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-standard basis vector
```
:::
::::

For example, $I_2 = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$, and $e_1 = \begin{bmatrix} 1 \\ 0 \end{bmatrix}$ and $e_2 = \begin{bmatrix} 0 \\ 1 \end{bmatrix}$ are the columns of $I_2$. When the size is clear from the product it appears in, we write $I$ for $I_n$.

(theorem-identity-matrix-laws)=
::::{prf:theorem} Laws of the identity matrix
:enumerated: false

For a matrix $A \in \mathbb R^{m \times n}$ and a vector $x \in \mathbb R^n$ ({term}`identity matrix`, {term}`standard basis vector`, {term}`matrix multiplication`, {term}`matrix-vector product`):

1. $I_m A = A$, $A I_n = A$ and $I_n x = x$;
2. $A e_j$ is the $j$-th {term}`column <Column of a matrix>` of $A$, and $x = x_1 e_1 + \cdots + x_n e_n$;
3. if $A e_j = B e_j$ for every $j \le n$, for a matrix $B \in \mathbb R^{m \times n}$, then $A = B$.

:::{prf:proof}
:enumerated: false
:class: dropdown

In each sum $\sum_k (I_m)_{ik} A_{kj}$, $\sum_k A_{ik}(I_n)_{kj}$ and $\sum_k (I_n)_{ik} x_k$, the term at $k$ is the factor beside the {term}`Kronecker delta` if $k$ is the other index and $0$ otherwise, by [Definition by cases](#interface-definition-by-cases) and [Excluded middle](#interface-excluded-middle). [Picking one term](#interface-picking-one-term) leaves that one factor, which gives part 1 and the first claim of part 2: $(A e_j)_i = \sum_k A_{ik} \delta_{kj} = A_{ij}$. For the second claim, the $i$-th coordinate of $\sum_j x_j e_j$ is $\sum_j x_j \delta_{ji} = x_i$, by the same item. Part 3 follows from part 2: $A$ and $B$ have the same columns, hence the same entries, so they are equal by [Function extensionality](#interface-function-extensionality).
:::
::::

## The transpose

Transposing a matrix turns its rows into columns. In the Kalman filter it appears every time an uncertainty is carried through a matrix, as in $F P F^\top$.

(def-transpose)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-matrix transpose
```
:::
::::

(def-symmetric-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-symmetric matrix
```
:::
::::

For example, $F^\top = \begin{bmatrix} 1 & 0 \\ 0.5 & 1 \end{bmatrix}$ and $H^\top = \begin{bmatrix} 1 \\ 0 \end{bmatrix}$. The matrix $F F^\top = \begin{bmatrix} 1.25 & 0.5 \\ 0.5 & 1 \end{bmatrix}$ is symmetric, and $F$ is not. So the robot's predicted covariance, with its initial covariance $P_0 = I_2$, is

$$\tilde Q_1 = F P_0 F^\top + Q = \begin{bmatrix} 1.26 & 0.5 \\ 0.5 & 1.01 \end{bmatrix},$$

as Chiani, Petris and Win compute [@chiani-simple-derivation, p. 10].

(theorem-transpose-laws)=
::::{prf:theorem} Laws of the transpose
:enumerated: false

For matrices $A, A' \in \mathbb R^{m \times n}$ and $B \in \mathbb R^{n \times p}$ and a real number $c$ ({term}`matrix transpose`, {term}`matrix sum`, {term}`matrix difference`, {term}`scalar multiple of a matrix`, {term}`matrix multiplication`, {term}`identity matrix`):

1. $(A^\top)^\top = A$, $(A + A')^\top = A^\top + A'^\top$, $(A - A')^\top = A^\top - A'^\top$ and $(cA)^\top = c A^\top$;
2. $(AB)^\top = B^\top A^\top$ and $I_n^\top = I_n$;
3. for symmetric matrices $S, S' \in \mathbb R^{n \times n}$ ({term}`symmetric matrix`), $S + S'$, $S - S'$, $cS$ and $B^\top S B$ are symmetric.

:::{prf:proof}
:enumerated: false
:class: dropdown

Entries are compared, which suffices by [Function extensionality](#interface-function-extensionality).

*Part 1* holds entry by entry: $((A^\top)^\top)_{ij} = (A^\top)_{ji} = A_{ij}$, and so on.

*Part 2.* $((AB)^\top)_{ki} = \sum_j A_{ij} B_{jk} = \sum_j (B^\top)_{kj} (A^\top)_{ji} = (B^\top A^\top)_{ki}$, by commutativity of multiplication in [ℝ as an ordered field](#interface-real-ordered-field) and part 5 of the [laws of finite sums](#interface-finite-sum-laws). And $(I_n^\top)_{ij} = \delta_{ji} = \delta_{ij}$ ({term}`Kronecker delta`).

*Part 3.* The first three follow from part 1. For the last, $(B^\top S B)^\top = B^\top S^\top (B^\top)^\top = B^\top S B$, by part 2 twice, part 1 and part 1 of [Laws of products](#theorem-matrix-multiplication-laws).
:::
::::

## Dot products and outer products

The dot product of two vectors multiplies them coordinate by coordinate and adds. Writing it $x^\top y$ treats $x^\top$ as a row and $y$ as a column; the outer product $x y^\top$ goes the other way, a column times a row, and gives a matrix.

(def-dot-product)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-dot product
```
:::
::::

(def-outer-product)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-outer product
```
:::
::::

(def-bilinear-form)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-bilinear form
```
:::
::::

For example, $\hat x_0^\top \hat x_0 = 0^2 + 4^2 = 16$, and

$$\hat x_0 \hat x_0^\top = \begin{bmatrix} 0 & 0 \\ 0 & 16 \end{bmatrix}, \qquad \hat x_0^\top F \hat x_0 = \hat x_0^\top \begin{bmatrix} 2 \\ 4 \end{bmatrix} = 16.$$

When $x = y$ and $A$ is square, $x^\top A x$ is the *quadratic form* of $A$ at $x$. Covariance matrices are built from outer products, $E\big[(X - EX)(X - EX)^\top\big]$, and quadratic forms measure how far an estimate is from a prediction, as in the variational form of the Kalman filter.

(theorem-dot-product-laws)=
::::{prf:theorem} Laws of the dot product
:enumerated: false

For vectors $x, x', y \in \mathbb R^n$, $u \in \mathbb R^m$ and $z \in \mathbb R^p$, matrices $A \in \mathbb R^{m \times n}$ and $B \in \mathbb R^{p \times n}$, and a real number $c$ ({term}`dot product`, {term}`outer product`, {term}`bilinear form`, {term}`matrix transpose`):

1. $x^\top y = y^\top x$, $(x + x')^\top y = x^\top y + x'^\top y$ and $(cx)^\top y = c \, x^\top y$;
2. $x^\top x \ge 0$, and $x^\top x = 0$ exactly when $x = 0$;
3. $e_i^\top x = x_i$ ({term}`standard basis vector`), and the $i$-th coordinate of $Ax$ is the dot product of the $i$-th row of $A$ with $x$;
4. $u^\top A x = (A^\top u)^\top x = x^\top A^\top u$;
5. $(u x^\top) y = u \, (x^\top y)$, $(u x^\top)^\top = x u^\top$, $A (x z^\top) = (Ax) z^\top$ and $(x z^\top) B^\top = x (B z)^\top$, so $A (x x^\top) A^\top = (Ax)(Ax)^\top$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Each side is a {term}`finite sum`, or a matrix of them, and the [laws of finite sums](#interface-finite-sum-laws) and of [ℝ as an ordered field](#interface-real-ordered-field) give each part, entry by entry, with [Function extensionality](#interface-function-extensionality).

*Part 1* is commutativity and distributivity term by term, with parts 1 and 2 of the laws of finite sums.

*Part 2.* Each $x_i^2 \ge 0$, so the sum is nonnegative, and it is $0$ only if each term is $0$, as in part 1 of [Distance and coordinates](#lemma-euclidean-distance).

*Part 3.* $e_i^\top x = \sum_j \delta_{ij} x_j = x_i$ by [Picking one term](#interface-picking-one-term) ({term}`Kronecker delta`), and $(Ax)_i = \sum_j A_{ij} x_j$ is the dot product of $(A_{i1}, \ldots, A_{in})$ with $x$.

*Part 4.* $u^\top (Ax) = \sum_i u_i \sum_j A_{ij} x_j = \sum_j \big(\sum_i A_{ij} u_i\big) x_j = (A^\top u)^\top x$, by parts 2 and 4 of the laws of finite sums, and part 1 gives the last form.

*Part 5.* Entry by entry: $((u x^\top) y)_i = \sum_j u_i x_j y_j = u_i \, (x^\top y)$; $((u x^\top)^\top)_{ji} = u_i x_j$; $(A (x z^\top))_{ik} = \sum_j A_{ij} x_j z_k = (Ax)_i z_k$; and $((x z^\top) B^\top)_{il} = \sum_k x_i z_k B_{lk} = x_i (Bz)_l$. The last claim combines the third and fourth with $z := x$, $B := A$.
:::
::::

## Length {topics}`Euclidean distance`

The length of a vector is its distance from $0$, in the sense of the [Euclidean distance](#def-euclidean-distance).

(def-euclidean-norm)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-euclidean norm
```
:::
::::

For example, $\|\hat x_0\| = \sqrt{16} = 4$, the robot's estimated speed, since its estimated position is $0$.

(theorem-cauchy-schwarz)=
::::{prf:theorem} Cauchy–Schwarz and triangle inequalities {topics}`Cauchy–Schwarz inequality; for the dot product, Triangle inequality`
:enumerated: false

For vectors $x, y \in \mathbb R^n$ and a real number $c$ ({term}`Euclidean norm`, {term}`dot product`, {term}`Euclidean distance`):

1. $\|x\| = d(x, 0)$, $\|x - y\| = d(x, y)$ and $\|c x\| = |c| \, \|x\|$;
2. $|x^\top y| \le \|x\| \, \|y\|$;
3. $\|x + y\| \le \|x\| + \|y\|$, and so $d(x, z) \le d(x, y) + d(y, z)$ for every $z \in \mathbb R^n$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1* holds by the definitions, with $(cx)^\top(cx) = c^2 x^\top x$ by part 1 of [Laws of the dot product](#theorem-dot-product-laws) and $\sqrt{c^2 a} = |c| \sqrt a$ (the example after the definition of a {term}`square root`).

*Part 2.* If $y = 0$, both sides are $0$. Otherwise $y^\top y > 0$ by part 2 of Laws of the dot product. For $t := x^\top y / y^\top y$, part 1 of those laws gives

$$0 \le (x - t y)^\top (x - t y) = x^\top x - 2 t \, x^\top y + t^2 \, y^\top y = x^\top x - \frac{(x^\top y)^2}{y^\top y},$$

so $(x^\top y)^2 \le (x^\top x)(y^\top y)$, and taking square roots gives part 2, by [Square roots exist](#theorem-square-roots).

*Part 3.* $\|x + y\|^2 = x^\top x + 2 x^\top y + y^\top y \le \|x\|^2 + 2\|x\|\|y\| + \|y\|^2 = (\|x\| + \|y\|)^2$ by part 2, and square roots preserve $\le$ between nonnegative numbers. With $x - y$ and $y - z$ in place of $x$ and $y$ it gives the inequality for $d$, by part 1. The algebra uses the laws of [ℝ as an ordered field](#interface-real-ordered-field).
:::
::::
