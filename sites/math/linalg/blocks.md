---
title: "Block matrices"
subtitle: Stacked vectors, matrices built from blocks, and computing with them block by block
label: page-block-matrices
# subject: Linear algebra
description: "Stacked vectors and block matrices: how sums over 1, …, m + n split in two, the 2 × 2 block matrix [A B; C D], its products with vectors and with other block matrices, its transpose, and matrices built from p × q blocks of equal size, among them block-diagonal and block-tridiagonal matrices."
---

A Kalman filter often has two kinds of information about the same state: a prediction from the past and a fresh measurement. The derivation of Chiani, Petris and Win stacks them into one vector and one matrix [@chiani-simple-derivation, eq. 11], {topics}`Linear model`

$$\begin{bmatrix} F \hat x + B u \\ z \end{bmatrix} = \begin{bmatrix} I \\ H \end{bmatrix} x' + \begin{bmatrix} F e - w \\ v \end{bmatrix},$$

and then computes with the pieces. A matrix assembled from smaller matrices is a *block matrix*, and its products can be computed block by block, as if the blocks were numbers, provided the order of the factors is kept. This page proves that, first for $2 \times 2$ blocks and then for many blocks of equal size, which the [batch least-squares](#page-batch-and-smoothing) derivation of the Kalman smoother needs.

## Splitting a sum {topics}`Finite sum; split in two`

The coordinates of a stacked vector are numbered $1, \ldots, m$ for its top part and $m + 1, \ldots, m + n$ for its bottom part, so every sum over the coordinates splits in two.

(lemma-splitting-sums)=
::::{prf:lemma} Splitting a sum
:enumerated: false

For all {term}`natural numbers <Natural number>` $m$, $n$, $q$ and $t$, and every function $f$ from $\{1, \ldots, m + n\}$, or from $\{1, \ldots, qt\}$, to a {term}`commutative ring`:

1. $\sum_{k = 1}^{m + n} f(k) = \sum_{i = 1}^m f(i) + \sum_{j = 1}^n f(m + j)$;
2. $\sum_{k = 1}^{qt} f(k) = \sum_{l = 1}^q \sum_{j = 1}^t f((l - 1) t + j)$.

Every $k \in \{1, \ldots, m + n\}$ is either some $i \le m$ or $m + j$ for exactly one $j \in \{1, \ldots, n\}$, and every $k \in \{1, \ldots, qt\}$ is $(l - 1)t + j$ for exactly one pair with $l \in \{1, \ldots, q\}$ and $j \in \{1, \ldots, t\}$ ({term}`finite sum`).

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1*, by induction on $n$, which the definition of a {term}`natural number` provides. For $n = 0$ the last sum is over no elements, so it is $0$. If part 1 holds for $n$, then by [Sums from 1 to n](#lemma-sums-from-one) twice,

$$\sum_{k = 1}^{m + n + 1} f(k) = \sum_{i = 1}^m f(i) + \sum_{j = 1}^n f(m + j) + f(m + n + 1) = \sum_{i = 1}^m f(i) + \sum_{j = 1}^{n + 1} f(m + j).$$

*Part 2*, by induction on $q$: for $q = 0$ both sides are $0$, and the step from $q$ to $q + 1$ is part 1 with $m := qt$ and $n := t$, followed by Sums from 1 to n.

The claims about the indices follow from [Order of the natural numbers](#lemma-order-of-natural-numbers): $k \le m + n$ and $k > m$ give $k = m + j$ with $1 \le j \le n$, and $j$ is unique because $m + j = m + j'$ implies $j = j'$. The second claim follows from the first by induction on $q$, in the same way as part 2.
:::
::::

## Stacked vectors

(def-stacked-vector)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-stacked vector
```
:::
::::

For example, $\begin{bmatrix} x \\ y \end{bmatrix}$ with $x = \begin{bmatrix} 2 \\ 4 \end{bmatrix}$ and $y = \begin{bmatrix} 1.8 \end{bmatrix}$ is $\begin{bmatrix} 2 \\ 4 \\ 1.8 \end{bmatrix}$: the robot's predicted state on top of its first position reading.

(lemma-stacked-vectors)=
::::{prf:lemma} Stacked vectors
:enumerated: false

For vectors $x, x' \in \mathbb R^m$ and $y, y' \in \mathbb R^n$ and a real number $c$ ({term}`stacked vector`, {term}`vector sum`, {term}`scalar multiple of a vector`, {term}`dot product`):

1. every $z \in \mathbb R^{m + n}$ is $\begin{bmatrix} x \\ y \end{bmatrix}$ for exactly one pair of $x \in \mathbb R^m$ and $y \in \mathbb R^n$;
2. $\begin{bmatrix} x \\ y \end{bmatrix} + \begin{bmatrix} x' \\ y' \end{bmatrix} = \begin{bmatrix} x + x' \\ y + y' \end{bmatrix}$ and $c \begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} c x \\ c y \end{bmatrix}$;
3. $\begin{bmatrix} x \\ y \end{bmatrix}^\top \begin{bmatrix} x' \\ y' \end{bmatrix} = x^\top x' + y^\top y'$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* Take $x_i := z_i$ and $y_j := z_{m + j}$. Then $z$ and $\begin{bmatrix} x \\ y \end{bmatrix}$ have the same coordinates, by [Splitting a sum](#lemma-splitting-sums), so they are equal by [Function extensionality](#interface-function-extensionality); and these $x$ and $y$ are the only ones, since the coordinates of the stacked vector determine them.

*Part 2* compares coordinates in the two cases $i \le m$ and $i = m + j$.

*Part 3* is part 1 of Splitting a sum applied to the sum that defines the {term}`dot product`.
:::
::::

## Block matrices

(def-block-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-block matrix
```
:::
::::

A block may have no rows or no columns: with $n_2 = 0$, the blocks $B$ and $D$ have no entries, and we write $\begin{bmatrix} A \\ C \end{bmatrix}$ for the block matrix, a matrix with $A$ on top of $C$. In the same way $\begin{bmatrix} A & B \end{bmatrix}$ has $A$ to the left of $B$. For example, with the robot's measurement matrix $H = \begin{bmatrix} 1 & 0 \end{bmatrix}$,

$$\begin{bmatrix} I_2 \\ H \end{bmatrix} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 0 \end{bmatrix}, \qquad \begin{bmatrix} I_2 & 0 \\ 0 & 0.04 \end{bmatrix} = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 0.04 \end{bmatrix}.$$

(lemma-block-vector-products)=
::::{prf:lemma} Products with block matrices {topics}`Matrix multiplication; in blocks`
:enumerated: false

Let $M := \begin{bmatrix} A & B \\ C & D \end{bmatrix}$ with $A \in \mathbb R^{m_1 \times n_1}$, $B \in \mathbb R^{m_1 \times n_2}$, $C \in \mathbb R^{m_2 \times n_1}$ and $D \in \mathbb R^{m_2 \times n_2}$ ({term}`block matrix`), and let $x \in \mathbb R^{n_1}$ and $y \in \mathbb R^{n_2}$. Then ({term}`matrix-vector product`, {term}`matrix multiplication`, {term}`stacked vector`):

1. $M \begin{bmatrix} x \\ y \end{bmatrix} = \begin{bmatrix} A x + B y \\ C x + D y \end{bmatrix}$;
2. for a block matrix $N := \begin{bmatrix} E & F \\ G & K \end{bmatrix}$ with $E \in \mathbb R^{n_1 \times p_1}$, $F \in \mathbb R^{n_1 \times p_2}$, $G \in \mathbb R^{n_2 \times p_1}$ and $K \in \mathbb R^{n_2 \times p_2}$,

   $$M N = \begin{bmatrix} AE + BG & AF + BK \\ CE + DG & CF + DK \end{bmatrix};$$

3. sums, differences and scalar multiples of block matrices with blocks of the same sizes are computed block by block;
4. if $m_1 = n_1$ and $m_2 = n_2$, then $\begin{bmatrix} x \\ y \end{bmatrix}^\top M \begin{bmatrix} x \\ y \end{bmatrix} = x^\top A x + x^\top B y + y^\top C x + y^\top D y$ ({term}`bilinear form`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Entries are compared, by [Function extensionality](#interface-function-extensionality), separately for row indices $i \le m_1$ and $m_1 + i$, and for column indices likewise, by [Splitting a sum](#lemma-splitting-sums).

*Part 1.* For $i \le m_1$, the $i$-th row of $M$ is $A$'s row followed by $B$'s, so part 1 of Splitting a sum gives $\sum_{j \le n_1} A_{ij} x_j + \sum_{j \le n_2} B_{ij} y_j = (Ax + By)_i$. Row $m_1 + i$ is the same with $C$ and $D$.

*Part 2.* The entry in row $i \le m_1$ and column $k \le p_1$ is $\sum_{j \le n_1} A_{ij} E_{jk} + \sum_{j \le n_2} B_{ij} G_{jk} = (AE + BG)_{ik}$, by part 1 of Splitting a sum, and the other three cases are the same.

*Part 3* holds entry by entry, in each of the four cases.

*Part 4* combines part 1 with part 3 of [Stacked vectors](#lemma-stacked-vectors) and part 1 of [Laws of the dot product](#theorem-dot-product-laws).
:::
::::

The transpose of a block matrix transposes each block and exchanges the two blocks off the diagonal. Two block matrices are equal exactly when their blocks are.

(lemma-block-transpose)=
::::{prf:lemma} Transposes and equality of block matrices {topics}`Matrix transpose; of a block matrix`
:enumerated: false

For blocks as in [Products with block matrices](#lemma-block-vector-products) and blocks $A', B', C', D'$ of the same sizes ({term}`block matrix`, {term}`matrix transpose`, {term}`identity matrix`, {term}`zero matrix`):

1. $\begin{bmatrix} A & B \\ C & D \end{bmatrix}^\top = \begin{bmatrix} A^\top & C^\top \\ B^\top & D^\top \end{bmatrix}$;
2. $\begin{bmatrix} A & B \\ C & D \end{bmatrix} = \begin{bmatrix} A' & B' \\ C' & D' \end{bmatrix}$ exactly when $A = A'$, $B = B'$, $C = C'$ and $D = D'$;
3. every $(m_1 + m_2) \times (n_1 + n_2)$ matrix is a block matrix, of exactly one quadruple of blocks;
4. $I_{m + n} = \begin{bmatrix} I_m & 0 \\ 0 & I_n \end{bmatrix}$, and a block matrix whose four blocks are zero matrices is the zero matrix.

:::{prf:proof}
:enumerated: false
:class: dropdown

Each part compares entries, by [Function extensionality](#interface-function-extensionality), in the four cases of row and column indices that [Splitting a sum](#lemma-splitting-sums) provides. For part 1, the entry of the left side in row $n_1 + j$ and column $i \le m_1$ is the entry of the block matrix in row $i$ and column $n_1 + j$, which is $B_{ij} = (B^\top)_{ji}$. For part 3, the four blocks are read off from the entries, as in part 1 of [Stacked vectors](#lemma-stacked-vectors). For part 4, $\delta_{ij}$ is $0$ when $i \le m$ and $j = m + j'$, since then $i < j$ ({term}`Kronecker delta`).
:::
::::

## Many blocks of equal size

The batch form of the Kalman filter stacks one block for each time step, so it needs matrices with more than two block rows. When all blocks have the same size, numbering them is simple: the block in block row $k$ and block column $l$ starts after $k - 1$ block rows and $l - 1$ block columns.

(def-block-of-a-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-block of a matrix
```
:::
::::

By the last claim of [Splitting a sum](#lemma-splitting-sums), every entry of $M$ lies in exactly one block, so a family of $pq$ matrices $(M_{[k, l]})$ of size $s \times t$ determines exactly one $ps \times qt$ matrix with those blocks. We write that matrix as the array of its blocks. The same numbering splits a vector $x \in \mathbb R^{qt}$ into $q$ pieces $x_{[l]} \in \mathbb R^t$, with $(x_{[l]})_j := x_{(l - 1)t + j}$, and we write $x = \begin{bmatrix} x_{[1]} \\ \vdots \\ x_{[q]} \end{bmatrix}$.

(def-block-diagonal-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-block diagonal matrix
```
:::
::::

(def-block-tridiagonal-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-block tridiagonal matrix
```
:::
::::

For example, with blocks of size $2 \times 2$, the matrix

$$\begin{bmatrix} D_1 & E_2^\top & 0 \\ E_2 & D_2 & E_3^\top \\ 0 & E_3 & D_3 \end{bmatrix}$$

is block tridiagonal, and it is block diagonal exactly when $E_2 = 0$ and $E_3 = 0$. This is the shape of the matrix of the normal equations for three time steps in the batch derivation [@chiani-simple-derivation, eq. 28].

(lemma-many-blocks)=
::::{prf:lemma} Computing with many blocks {topics}`Matrix multiplication; in blocks`
:enumerated: false

Let $M \in \mathbb R^{ps \times qt}$ and $N \in \mathbb R^{qt \times ru}$, and $x \in \mathbb R^{qt}$ ({term}`block of a matrix`). Then, for every $k \le p$ and $l \le r$ ({term}`matrix multiplication`, {term}`matrix-vector product`, {term}`matrix transpose`):

1. $(MN)_{[k, l]} = \sum_{j = 1}^q M_{[k, j]} N_{[j, l]}$ and $(Mx)_{[k]} = \sum_{j = 1}^q M_{[k, j]} x_{[j]}$;
2. $(M^\top)_{[l, k]} = (M_{[k, l]})^\top$, for blocks of $M^\top \in \mathbb R^{qt \times ps}$ of size $t \times s$;
3. if $p, q \ge 1$, then $M = \begin{bmatrix} A & B \\ C & D \end{bmatrix}$, where $A = M_{[1, 1]}$, $B \in \mathbb R^{s \times (q - 1)t}$ has blocks $B_{[1, l]} = M_{[1, l + 1]}$, $C \in \mathbb R^{(p - 1)s \times t}$ has blocks $C_{[k, 1]} = M_{[k + 1, 1]}$, and $D \in \mathbb R^{(p - 1)s \times (q - 1)t}$ has blocks $D_{[k, l]} = M_{[k + 1, l + 1]}$ ({term}`block matrix`).

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* The entry of $MN$ in row $(k - 1)s + i$ and column $(l - 1)u + v$ is a sum over $\{1, \ldots, qt\}$, which part 2 of [Splitting a sum](#lemma-splitting-sums) splits into $q$ sums over $\{1, \ldots, t\}$; the $j$-th of them is the entry of $M_{[k, j]} N_{[j, l]}$ in row $i$ and column $v$. The [laws of finite sums](#interface-finite-sum-laws) and [Function extensionality](#interface-function-extensionality) finish the proof. The product with $x$ is the same computation.

*Part 2* compares entries: both are $M_{(k - 1)s + i, (l - 1)t + j}$ in the appropriate places.

*Part 3.* Both sides have the same entries, by part 1 of Splitting a sum with $m := s$ and $n := (p - 1)s$ for the rows and likewise for the columns, since $(k + 1 - 1)s + i = s + ((k - 1)s + i)$.
:::
::::
