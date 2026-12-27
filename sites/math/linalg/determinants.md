---
title: "Determinants"
subtitle: The determinant by cofactor expansion, its rules for rows, and det(AB) = det(A) det(B)
label: page-determinants
# subject: Linear algebra
description: "Defines the determinant of a square matrix by cofactor expansion along the first row, proves that it is linear in each row and vanishes when two rows are equal, that these properties determine it, that det(AB) = det(A) det(B), that a matrix is invertible exactly when its determinant is not 0, and that det(Aᵀ) = det(A), with the determinants of triangular and block-triangular matrices."
---

The determinant of a square matrix is the factor by which the matrix scales volumes. It enters the Kalman filter through the Gaussian density, whose normalizing constant is $1/\sqrt{\det(2 \pi P)}$ for the covariance $P$, and through the identity $\det(R + H P H^\top) = \det(R) \det(P) \det(P^{-1} + H^\top R^{-1} H)$, which the [Bayesian derivation](#page-bayesian-filter) uses to split a product of two Gaussian densities [@masnadi-shirazi-step-by-step, sec. 8]. This page defines the determinant by expanding along the first row, a definition of many introductory textbooks[^determinant-definitions], and proves the rules that those two uses need. {topics}`Gaussian density`

[^determinant-definitions]: Textbooks define the determinant in three equivalent ways: by cofactor expansion, as here; by the Leibniz formula, a sum over all permutations of $\{1, \ldots, n\}$ [@horn-johnson-matrix-analysis, sec. 0.3]; or as the unique function that is linear in each row, vanishes when two rows are equal and takes the value $1$ at the identity [@axler-ladr, ch. 9]. [Determinants are determined by their rules](#theorem-determinant-uniqueness) below shows that the first and last agree. The Leibniz formula needs products over permutations, which this book does not build.

## Products of finitely many numbers

(def-finite-product)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-finite product
```
:::
::::

For example, $\prod_{i = 1}^3 i = 1 \cdot 2 \cdot 3 = 6$, and $\prod_{i = 1}^n c = c^n$ for every real number $c$, by induction ({term}`power`).

## The determinant

The determinant is defined one size at a time, each size from the one below: delete the first row and one column, take the determinant of what is left, and combine these with alternating signs.

(def-minor-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-minor matrix
```
:::
::::

(def-determinant)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-determinant
```
:::
::::

For example, $\det \begin{bmatrix} a & b \\ c & d \end{bmatrix} = a \det[d] - b \det[c] = ad - bc$, so $\det F = 1 \cdot 1 - 0.5 \cdot 0 = 1$: the robot's motion over half a second shears the plane of states without changing areas. And $\det \tilde Q_1 = 1.26 \cdot 1.01 - 0.5^2 = 1.0226$.

## Rules for rows {topics}`Determinant; rules for rows`

(theorem-determinant-rows)=
::::{prf:theorem} Rules for rows
:enumerated: false

For every $n \ge 1$ and every $A \in \mathbb R^{n \times n}$ ({term}`determinant`):

1. $\det A$ is linear in each row: if the rows of $A$, $A'$ and $A''$ agree except the $r$-th, and the $r$-th row of $A$ is $\alpha u + \beta v$ for real numbers $\alpha, \beta$ and the $r$-th rows $u$ of $A'$ and $v$ of $A''$, then $\det A = \alpha \det A' + \beta \det A''$;
2. if two rows of $A$ are equal, then $\det A = 0$;
3. exchanging two rows changes the sign of $\det A$, adding a multiple of one row to another leaves $\det A$ unchanged, and a row of zeros gives $\det A = 0$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By induction on $n$, which the definition of a {term}`natural number` provides, proving all three parts at each size. Write $A^{(i, j)}$ for the {term}`minor matrix` and $\sigma_j(q) := q$ for $q < j$ and $\sigma_j(q) := q + 1$ for $q \ge j$, the column of $A$ that becomes column $q$ of $A^{(1, j)}$. For $n = 1$, $\det[a] = a$ is linear, part 2 says nothing, and part 3 follows from part 1. Suppose all three parts hold for size $n - 1$.

*Part 1.* For $r = 1$: the minors $A^{(1, j)}$ don't involve row 1, and $\det A = \sum_j (-1)^{1 + j} A_{1j} \det A^{(1, j)}$ is linear in $(A_{11}, \ldots, A_{1n})$ by the [laws of finite sums](#interface-finite-sum-laws). For $r \ge 2$: row $r - 1$ of $A^{(1, j)}$ is row $r$ of $A$ without its $j$-th entry, which is linear in row $r$, so each $\det A^{(1, j)}$ is linear in row $r$ by part 1 for size $n - 1$, and so is the sum.

*Part 3 from parts 1 and 2* (at every size). If $B$ has $u + v$ in both rows $r$ and $s$, part 2 and part 1 give $0 = \det B = \det(u, u) + \det(u, v) + \det(v, u) + \det(v, v) = \det(u, v) + \det(v, u)$, where $\det(u, v)$ is the determinant with $u$ in row $r$ and $v$ in row $s$; so exchanging two rows changes the sign. Adding $c$ times row $s$ to row $r$ adds $c \det(\ldots)$ of a matrix with two equal rows, which is $0$. A zero row is $0 \cdot$ itself, so part 1 gives $\det A = 0 \cdot \det A = 0$.

*Part 2.* Suppose rows $p < q$ of $A$ are equal. If $p \ge 2$, each $A^{(1, j)}$ has two equal rows, so each $\det A^{(1, j)} = 0$ by part 2 for size $n - 1$, and $\det A = 0$. If $p = 1$ and $q \ge 3$, exchanging rows $2$ and $q$ of $A$ exchanges two rows of each $A^{(1, j)}$, so it changes the sign of each $\det A^{(1, j)}$ (part 3 for size $n - 1$) and of $\det A$, and gives a matrix whose first two rows are equal. So it suffices to treat $p = 1$, $q = 2$.

Let $a$ be the common first and second row. Expanding $\det A^{(1, j)}$ along its first row, which is $a$ without its $j$-th entry,

$$\det A = \sum_{j = 1}^n \sum_{k = 1}^n t(j, k), \qquad t(j, k) := \begin{cases} \varepsilon(j, k) \, a_j a_k \, m(j, k) & \text{if } j \neq k, \\ 0 & \text{otherwise,} \end{cases}$$

where $m(j, k)$ is the determinant of $A$ with rows $1$ and $2$ and columns $j$ and $k$ deleted, and $\varepsilon(j, k) := (-1)^{j + k}$ if $k < j$ and $\varepsilon(j, k) := -(-1)^{j + k}$ if $k > j$. Indeed, the term with $k = \sigma_j(k')$ of the expansion of $A^{(1, j)}$ has sign $(-1)^{1 + j}(-1)^{1 + k'}$, with $k' = k$ for $k < j$ and $k' = k - 1$ for $k > j$. Deleting columns $j$ and $k$ in either order leaves the same matrix: comparing the cases $q < \min(j, k)$, $\min(j, k) \le q < \max(j, k) - 1$ and $q \ge \max(j, k) - 1$ shows that $\sigma_j \circ \sigma_{k'} = \sigma_k \circ \sigma_{j'}$ for the corresponding $j'$. So $m(j, k) = m(k, j)$, and since $\varepsilon(k, j) = -\varepsilon(j, k)$, $t(k, j) = -t(j, k)$. Part 4 of the laws of finite sums exchanges the two sums:

$$\det A = \sum_k \sum_j t(j, k) = \sum_j \sum_k t(k, j) = -\det A,$$

so $\det A = 0$, by the laws of [ℝ as an ordered field](#interface-real-ordered-field). The case split of $t$ uses [Definition by cases](#interface-definition-by-cases).
:::
::::

For example, $\det \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} = -2$, and exchanging the rows gives $\det \begin{bmatrix} 3 & 4 \\ 1 & 2 \end{bmatrix} = 6 - 4 = 2$.

(lemma-triangular-determinants)=
::::{prf:lemma} Determinants of triangular matrices {topics}`Determinant; of a triangular matrix, Lower triangular matrix, Upper triangular matrix`
:enumerated: false

1. $\det I_n = 1$ ({term}`identity matrix`, {term}`determinant`).
2. If $L \in \mathbb R^{n \times n}$ is a {term}`lower triangular matrix` or an {term}`upper triangular matrix`, then $\det L = \prod_{i = 1}^n L_{ii}$ ({term}`finite product`).
3. If the first column of $A \in \mathbb R^{n \times n}$ is zero, then $\det A = 0$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Each part is by induction on $n$, from the definition of the {term}`determinant`, with the {term}`minor matrix` $A^{(1, j)}$.

*Part 3.* The term with $j = 1$ has $A_{11} = 0$, and for $j \ge 2$ the first column of $A^{(1, j)}$ is the first column of $A$ without its first entry, which is zero, so $\det A^{(1, j)} = 0$ by induction.

*Part 2, lower triangular.* The first row of $L$ is $(L_{11}, 0, \ldots, 0)$, so $\det L = L_{11} \det L^{(1, 1)}$, and $L^{(1, 1)}$ is lower triangular with diagonal entries $L_{22}, \ldots, L_{nn}$.

*Part 2, upper triangular.* For $j \ge 2$, the first column of $L^{(1, j)}$ is $(L_{21}, \ldots, L_{n1})$, which is zero, so $\det L^{(1, j)} = 0$ by part 3, and again $\det L = L_{11} \det L^{(1, 1)}$, with $L^{(1, 1)}$ upper triangular.

*Part 1* is part 2 for $I_n$.
:::
::::

## Determinants are determined by their rules {topics}`Determinant; characterized by its rules`

The rules for rows already determine the determinant. This is how the product rule below is proved: $A \mapsto \det(AB)$ obeys the same rules.

(theorem-determinant-uniqueness)=
::::{prf:theorem} Determinants are determined by their rules
:enumerated: false

Let $n \ge 1$, and let $\delta : \mathbb R^{n \times n} \to \mathbb R$ be linear in each row and have $\delta(A) = 0$ whenever two rows of $A$ are equal, in the sense of parts 1 and 2 of [Rules for rows](#theorem-determinant-rows). Then $\delta(A) = \det(A) \, \delta(I_n)$ for every $A \in \mathbb R^{n \times n}$ ({term}`determinant`, {term}`identity matrix`).

:::{prf:proof}
:enumerated: false
:class: dropdown

The argument of part 3 of Rules for rows applies to $\delta$: exchanging two rows changes its sign, and adding a multiple of one row to another leaves it unchanged. We argue by induction on $n$. For $n = 1$, $\delta([a]) = a \, \delta([1])$ by linearity.

For size $n \ge 2$: the first row of $A$ is $\sum_j A_{1j} e_j$ ({term}`standard basis vector`, {term}`linear combination`), so by linearity in row 1, $\delta(A) = \sum_j A_{1j} \delta(A_j)$, where $A_j$ is $A$ with first row $e_j$. Subtracting $A_{ij}$ times row 1 from each row $i \ge 2$ of $A_j$ leaves $\delta$ unchanged and gives the matrix $E_j(A^{(1, j)})$, where for $X \in \mathbb R^{(n - 1) \times (n - 1)}$, $E_j(X)$ has first row $e_j$, zeros below it in column $j$, and $X$ in the remaining rows and columns, in order ({term}`minor matrix`). The function $X \mapsto \delta(E_j(X))$ is linear in each row of $X$ and vanishes when two rows of $X$ are equal, so by the induction hypothesis $\delta(E_j(X)) = \det(X) \, \delta(E_j(I_{n - 1}))$.

The rows of $E_j(I_{n - 1})$ are $e_j, e_1, \ldots, e_{j - 1}, e_{j + 1}, \ldots, e_n$. Exchanging the first row with the second, then the second with the third, and so on, $j - 1$ times, gives $I_n$, so $\delta(E_j(I_{n - 1})) = (-1)^{j - 1} \delta(I_n)$, by induction on $j$. Altogether,

$$\delta(A) = \sum_{j = 1}^n A_{1j} (-1)^{j + 1} \det(A^{(1, j)}) \, \delta(I_n) = \det(A) \, \delta(I_n),$$

by part 2 of the [laws of finite sums](#interface-finite-sum-laws) and the definition of the determinant.
:::
::::

(theorem-determinant-product)=
::::{prf:theorem} Determinants of products {topics}`Determinant; of a product, Invertible matrix`
:enumerated: false

For $n \ge 1$, matrices $A, B \in \mathbb R^{n \times n}$ and a real number $c$ ({term}`determinant`, {term}`matrix multiplication`, {term}`scalar multiple of a matrix`, {term}`power`):

1. $\det(AB) = \det(A) \det(B)$;
2. $\det(cA) = c^n \det(A)$;
3. $A$ is {term}`invertible <Invertible matrix>` exactly when $\det A \neq 0$, and then $\det(A^{-1}) = 1/\det A$ ({term}`inverse matrix`).

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* The $i$-th row of $AB$ has $k$-th coordinate $\sum_j A_{ij} B_{jk}$, which is linear in the $i$-th row of $A$, and two equal rows of $A$ give two equal rows of $AB$. So $\delta(A) := \det(AB)$ satisfies parts 1 and 2 of [Rules for rows](#theorem-determinant-rows), and [Determinants are determined by their rules](#theorem-determinant-uniqueness) gives $\det(AB) = \det(A) \det(I_n B) = \det(A)\det(B)$, by the [Laws of the identity matrix](#theorem-identity-matrix-laws).

*Part 2.* $cA = (c I_n) A$ by part 3 of the [Laws of products](#theorem-matrix-multiplication-laws), and $c I_n$ is lower triangular with diagonal entries $c$, so $\det(c I_n) = c^n$ by [Determinants of triangular matrices](#lemma-triangular-determinants). Part 1 finishes the proof.

*Part 3.* If $A$ is invertible, then $\det(A)\det(A^{-1}) = \det(A A^{-1}) = \det I_n = 1$, by part 1 and Determinants of triangular matrices. If $A$ is not invertible, then neither is $A^\top$, by part 4 of [Laws of the inverse](#lemma-inverse-laws), so some $y \neq 0$ has $A^\top y = 0$, by [Tests for invertibility](#theorem-invertible-matrices) ({term}`matrix transpose`). This says that $\sum_i y_i \, (\text{row } i \text{ of } A) = 0$. Pick $r$ with $y_r \neq 0$. The matrix with this zero row in place of row $r$ of $A$ has determinant $0$, by part 3 of Rules for rows. By parts 1 and 2 of Rules for rows, its determinant is also $\sum_i y_i \det(A_i)$, where $A_i$ is $A$ with row $i$ in place of row $r$, and this is $y_r \det A$. So $\det A = 0$.
:::
::::

For example, $\det(2 \pi P) = (2\pi)^n \det P$ for an $n \times n$ covariance matrix $P$, which is the form in which the Gaussian density's constant appears.

The definition treats rows and columns differently, but the determinant does not.

(theorem-determinant-transpose)=
::::{prf:theorem} Determinants of transposes {topics}`Determinant; of a transpose, Determinant; rules for columns, Matrix transpose; determinant`
:enumerated: false

For $n \ge 1$ and $A \in \mathbb R^{n \times n}$, $\det A^\top = \det A$ ({term}`determinant`, {term}`matrix transpose`). So the three parts of [Rules for rows](#theorem-determinant-rows) also hold for columns ({term}`column <Column of a matrix>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

If $A$ is not invertible, then neither is $A^\top$, by part 4 of [Laws of the inverse](#lemma-inverse-laws), and both determinants are $0$, by part 3 of [Determinants of products](#theorem-determinant-product). If $A$ is {term}`invertible <Invertible matrix>`, it is a product $E_1 \cdots E_k$ of {term}`elementary matrices <Elementary matrix>`, by [Row reduction of invertible matrices](#theorem-row-reduction-of-invertible-matrices), and $A^\top = E_k^\top \cdots E_1^\top$, by part 2 of the [Laws of the transpose](#theorem-transpose-laws). By part 1 of Determinants of products, it is enough to show that $\det E^\top = \det E$ for an elementary matrix $E$. If $E$ exchanges two rows or multiplies a row, then $E^\top = E$. If $E$ adds a multiple of one row to another, then $E$ and $E^\top$ are triangular with diagonal entries $1$, and both determinants are $1$, by [Determinants of triangular matrices](#lemma-triangular-determinants).

The rows of $A^\top$ are the columns of $A$, so the rules for the rows of $A^\top$ are rules for the columns of $A$.
:::
::::

## Block-triangular matrices {topics}`Determinant; of a block matrix, Block matrix; block-triangular`

(theorem-block-determinants)=
::::{prf:theorem} Determinants of block-triangular matrices
:enumerated: false

For $A \in \mathbb R^{k \times k}$, $D \in \mathbb R^{m \times m}$ with $k, m \ge 1$, $B \in \mathbb R^{k \times m}$ and $C \in \mathbb R^{m \times k}$ ({term}`block matrix`, {term}`determinant`, {term}`zero matrix`):

$$\det \begin{bmatrix} A & 0 \\ C & D \end{bmatrix} = \det A \, \det D = \det \begin{bmatrix} A & B \\ 0 & D \end{bmatrix}.$$

:::{prf:proof}
:enumerated: false
:class: dropdown

By part 2 of [Products with block matrices](#lemma-block-vector-products), with the [Laws of the identity matrix](#theorem-identity-matrix-laws),

$$\begin{bmatrix} A & 0 \\ C & D \end{bmatrix} = \begin{bmatrix} A & 0 \\ C & I_m \end{bmatrix} \begin{bmatrix} I_k & 0 \\ 0 & D \end{bmatrix}, \qquad \begin{bmatrix} A & B \\ 0 & D \end{bmatrix} = \begin{bmatrix} I_k & B \\ 0 & D \end{bmatrix} \begin{bmatrix} A & 0 \\ 0 & I_m \end{bmatrix},$$

so by [Determinants of products](#theorem-determinant-product) it suffices to compute three kinds of determinant, each by induction on $k$ from the definition of the {term}`determinant`, with the {term}`minor matrix` along the first row.

*$\det \begin{bmatrix} I_k & 0 \\ 0 & D \end{bmatrix} = \det D$:* the first row is $e_1$, so the determinant is that of the minor $(1, 1)$, which is $\begin{bmatrix} I_{k - 1} & 0 \\ 0 & D \end{bmatrix}$, or $D$ when $k = 1$.

*$\det \begin{bmatrix} A & 0 \\ C & I_m \end{bmatrix} = \det A$:* the first row is that of $A$ followed by zeros, so only $j \le k$ contribute, and the minor $(1, j)$ is $\begin{bmatrix} A^{(1, j)} & 0 \\ C' & I_m \end{bmatrix}$, with $C'$ obtained from $C$ by deleting column $j$; by induction its determinant is $\det A^{(1, j)}$, and the sum is $\det A$. For $k = 1$, the minor $(1, 1)$ is $I_m$. With $C = 0$, this also gives $\det \begin{bmatrix} A & 0 \\ 0 & I_m \end{bmatrix} = \det A$.

*$\det \begin{bmatrix} I_k & B \\ 0 & D \end{bmatrix} = \det D$:* the first row is $(1, 0, \ldots, 0, b)$, with $b$ the first row of $B$. For a column $j > k$, the minor $(1, j)$ has first column zero, because the first column of the whole matrix is $e_1$, so its determinant is $0$ by part 3 of [Determinants of triangular matrices](#lemma-triangular-determinants). The term $j = 1$ is the determinant of $\begin{bmatrix} I_{k - 1} & B' \\ 0 & D \end{bmatrix}$, with $B'$ the rows of $B$ after the first, or of $D$ when $k = 1$.
:::
::::

For example, $\det \begin{bmatrix} 2 & 0 & 0 \\ 5 & 1 & 0.5 \\ 7 & 0 & 1 \end{bmatrix} = 2 \det F = 2$.
