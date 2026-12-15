---
title: "Vectors and matrices"
subtitle: Real vectors and matrices, their products, transposes and inverses
label: page-vectors-and-matrices
# subject: Linear algebra
description: "Real vectors and matrices indexed by finite sets, the dot product, products of matrices and vectors, the identity matrix, transposes and inverses, with the laws of each that the Schur complement theorem needs."
---

A vector assigns a real number to each element of an index set, and a matrix assigns one to each pair of a row index and a column index. The index sets are arbitrary {term}`sets <Set>`, {term}`finite <Finite set>` wherever a sum runs over them, rather than $\{1, \ldots, n\}$, so that a block matrix can index its rows by a {term}`disjoint union` $I \sqcup J$, as the [block matrices](#page-block-matrices) do. Each entry of a product below is a {term}`finite sum`, so the laws of products follow from the [laws of finite sums](#interface-finite-sum-laws) and the laws of $\mathbb R$, which is an [ordered field](#interface-real-ordered-field) and so a {term}`commutative ring`. This page defines vectors and matrices and proves the laws that the [Schur complement](#page-schur-complement) needs: those of the dot product, of products, of the identity matrix, of transposes and of inverses.

## Vectors and matrices

(def-vector)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-vector)
:::
::::

(def-matrix)=
::::{div}
% lean: Matrix, Matrix.of
:::{admonition}
:class: dictionary
![](#term-matrix)
:::
::::

Vectors are added, and matrices subtracted, entry by entry.

(def-vector-sum)=
::::{div}
% lean: Pi.instAdd, Pi.add_apply
:::{admonition}
:class: dictionary
```{embed} #term-vector sum
```
:::
::::

(def-matrix-difference)=
::::{div}
% lean: Matrix.sub, Matrix.sub_apply
:::{admonition}
:class: dictionary
```{embed} #term-matrix difference
```
:::
::::

Transposing exchanges rows and columns.

(def-transpose)=
::::{div}
% lean: Matrix.transpose, Matrix.transpose_apply
:::{admonition}
:class: dictionary
```{embed} #term-matrix transpose
```
:::
::::

## The dot product

(def-dot-product)=
::::{div}
% lean: dotProduct
:::{admonition}
:class: dictionary
```{embed} #term-dot product
```
:::
::::

(theorem-dot-product-laws)=
::::{prf:theorem} Laws of the dot product
:enumerated: false
% lean: dotProduct_comm, add_dotProduct, dotProduct_add, zero_dotProduct

For a {term}`finite set` $I$ and {term}`vectors <Vector>` $u$, $v$ and $w$ on $I$ ({term}`dot product`, {term}`vector sum`):

1. $u \cdot v = v \cdot u$;
2. $(u + v) \cdot w = u \cdot w + v \cdot w$ and $u \cdot (v + w) = u \cdot v + u \cdot w$;
3. if $u_i = 0$ for every $i \in I$, then $u \cdot v = 0$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Each side is a {term}`finite sum` over $I$. Each law follows from a law of $\mathbb R$, which is a {term}`commutative ring` because it is an [ordered field](#interface-real-ordered-field), applied to every term, with part 5 of the [laws of finite sums](#interface-finite-sum-laws) to rewrite the terms, and then another of those laws. Rewriting uses the [laws of equality](#interface-equality).

*Part 1.* $u_i v_i = v_i u_i$ for every $i \in I$, by commutativity of multiplication, so $\sum_{i \in I} u_i v_i = \sum_{i \in I} v_i u_i$.

*Part 2.* $(u + v)_i\, w_i = (u_i + v_i)\, w_i = u_i w_i + v_i w_i$ for every $i \in I$, by distributivity, so $(u + v) \cdot w = \sum_{i \in I} (u_i w_i + v_i w_i)$, which part 1 of the laws of finite sums splits into $u \cdot w + v \cdot w$. The second law follows from the first and from part 1 of this theorem: $u \cdot (v + w) = (v + w) \cdot u = v \cdot u + w \cdot u = u \cdot v + u \cdot w$.

*Part 3.* $u_i v_i = 0 \cdot v_i = 0$ for every $i \in I$, since $0 \cdot a = 0$ in every commutative ring, so $u \cdot v = \sum_{i \in I} 0$, which is $0$ by part 3 of the laws of finite sums.
:::
::::

## Products

A matrix times a vector, and a matrix times a matrix, sum over the column index of the left factor.

(def-matrix-vector-product)=
::::{div}
% lean: Matrix.mulVec
:::{admonition}
:class: dictionary
```{embed} #term-matrix-vector product
```
:::
::::

(def-matrix-multiplication)=
::::{div}
% lean: Matrix.instHMulOfFintypeOfMulOfAddCommMonoid, Matrix.mul_apply
:::{admonition}
:class: dictionary
```{embed} #term-matrix multiplication
```
:::
::::

(theorem-matrix-multiplication-laws)=
::::{prf:theorem} Laws of products
:enumerated: false
% lean: Matrix.mul_assoc, Matrix.mulVec_mulVec, Matrix.mulVec_add, Matrix.sub_mulVec, dotProduct_sub

For {term}`finite sets <Finite set>` $I$, $J$, $K$ and $L$, $I \times J$ {term}`matrices <Matrix>` $M$ and $M'$, a $J \times K$ matrix $N$, a $K \times L$ matrix $P$, a {term}`vector` $u$ on $I$, vectors $x$ and $y$ on $J$, and a vector $z$ on $K$ ({term}`matrix multiplication`, {term}`matrix-vector product`, {term}`vector sum`, {term}`matrix difference`, {term}`dot product`):

1. $(MN)P = M(NP)$;
2. $(MN)z = M(Nz)$;
3. $M(x + y) = Mx + My$;
4. $u \cdot (M - M')x = u \cdot Mx - u \cdot M'x$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Two vectors on a set are equal when their entries are, by [function extensionality](#interface-function-extensionality), and two matrices are equal when their entries are, by function extensionality applied to each row and then to the family of rows. Each entry is a {term}`finite sum`, and the [laws of finite sums](#interface-finite-sum-laws), with the laws of $\mathbb R$ as a {term}`commutative ring` ([ℝ is an ordered field](#interface-real-ordered-field)), give each part. Rewriting uses the [laws of equality](#interface-equality).

*Part 1.* For $i \in I$ and $l \in L$, part 2 of the laws of finite sums, applied to each $k \in K$ with part 5, moves $P_{kl}$ into the inner sum:

$$((MN)P)_{il} = \sum_{k \in K} \Big(\sum_{j \in J} M_{ij} N_{jk}\Big) P_{kl} = \sum_{k \in K} \sum_{j \in J} (M_{ij} N_{jk}) P_{kl}.$$

Each term is $M_{ij} (N_{jk} P_{kl})$, by associativity of multiplication. Part 4 of the laws of finite sums exchanges the two sums, and part 2 takes $M_{ij}$ out of the inner sum:

$$\sum_{j \in J} \sum_{k \in K} M_{ij} (N_{jk} P_{kl}) = \sum_{j \in J} M_{ij} \sum_{k \in K} N_{jk} P_{kl} = (M(NP))_{il}.$$

*Part 2* is the same computation, with $z_k$ in place of $P_{kl}$: $((MN)z)_i = \sum_{k \in K} \sum_{j \in J} M_{ij} (N_{jk} z_k) = \sum_{j \in J} M_{ij} \sum_{k \in K} N_{jk} z_k = (M(Nz))_i$.

*Part 3.* For $i \in I$, $(M(x + y))_i = \sum_{j \in J} M_{ij} (x_j + y_j) = \sum_{j \in J} (M_{ij} x_j + M_{ij} y_j)$ by distributivity, which part 1 of the laws of finite sums splits into $(Mx)_i + (My)_i = (Mx + My)_i$.

*Part 4.* For $i \in I$, $((M - M')x)_i = \sum_{j \in J} (M_{ij} - M'_{ij})\, x_j = \sum_{j \in J} (M_{ij} x_j - M'_{ij} x_j) = (Mx)_i - (M'x)_i$, by the law $(a - b)\,c = ac - bc$ of every commutative ring and part 1 of the laws of finite sums. In the same way,

$$u \cdot (M - M')x = \sum_{i \in I} u_i \big((Mx)_i - (M'x)_i\big) = \sum_{i \in I} u_i (Mx)_i - \sum_{i \in I} u_i (M'x)_i = u \cdot Mx - u \cdot M'x.$$
:::
::::

By part 1 of the [laws of products](#theorem-matrix-multiplication-laws), a product of three matrices doesn't depend on how it is grouped, so we write $MNP$ for $(MN)P$.

## The identity matrix

The identity matrix has $1$ on the diagonal and $0$ elsewhere. Its products leave every matrix and every vector unchanged, because in each sum only the term on the diagonal is left.

(def-identity-matrix)=
::::{div}
% lean: Matrix.one, Matrix.one_apply
:::{admonition}
:class: dictionary
```{embed} #term-identity matrix
```
:::
::::

(theorem-identity-matrix-laws)=
::::{prf:theorem} Laws of the identity matrix
:enumerated: false
% lean: Matrix.one_mul, Matrix.mul_one, Matrix.one_mulVec

For {term}`finite sets <Finite set>` $I$ and $J$, an $I \times J$ {term}`matrix <Matrix>` $M$ and a {term}`vector` $x$ on $I$: $\mathbf 1_I M = M$, $M \mathbf 1_J = M$ and $\mathbf 1_I x = x$ ({term}`identity matrix`, {term}`matrix multiplication`, {term}`matrix-vector product`).

:::{prf:proof}
:enumerated: false
:class: dropdown

We compare entries, which suffices by [function extensionality](#interface-function-extensionality). Rewriting uses the [laws of equality](#interface-equality).

For $i \in I$ and $j \in J$, $(\mathbf 1_I M)_{ij} = \sum_{k \in I} (\mathbf 1_I)_{ik} M_{kj}$. For each $k \in I$, the term $(\mathbf 1_I)_{ik} M_{kj}$ equals

$$\begin{cases} M_{kj} & \text{if } k = i, \\ 0 & \text{otherwise}. \end{cases}$$

By [Excluded middle](#interface-excluded-middle), either $i = k$ or $i \neq k$. If $i = k$, then $k = i$ by the laws of equality, and both sides are $M_{kj}$, the left one because $1 \cdot M_{kj} = M_{kj}$. If $i \neq k$, then $k \neq i$, and both sides are $0$, the left one because $0 \cdot M_{kj} = 0$. Both cases use [Definition by cases](#interface-definition-by-cases), and the laws of $\mathbb R$ as a {term}`commutative ring` ([ℝ is an ordered field](#interface-real-ordered-field)). Part 5 of the [laws of finite sums](#interface-finite-sum-laws) rewrites each term, and [Picking one term](#interface-picking-one-term) leaves $M_{ij}$.

The entry $(\mathbf 1_I x)_i = \sum_{k \in I} (\mathbf 1_I)_{ik}\, x_k$ is $x_i$ in the same way. In $(M \mathbf 1_J)_{ij} = \sum_{k \in J} M_{ik} (\mathbf 1_J)_{kj}$, the term at $k$ is $M_{ik}$ if $k = j$ and $0$ otherwise, by the same two cases, and Picking one term leaves $M_{ij}$.
:::
::::

## Transposes

Transposing reverses the order of a product, and it moves a matrix from one side of a dot product to the other.

(theorem-transpose-laws)=
::::{prf:theorem} Laws of the transpose
:enumerated: false
% lean: Matrix.transpose_transpose, Matrix.transpose_sub, Matrix.transpose_mul, Matrix.transpose_one, Matrix.dotProduct_transpose_mulVec

For {term}`finite sets <Finite set>` $I$, $J$ and $K$, $I \times J$ {term}`matrices <Matrix>` $M$ and $M'$, a $J \times K$ matrix $N$, a {term}`vector` $u$ on $J$ and a vector $w$ on $I$ ({term}`matrix transpose`, {term}`matrix difference`, {term}`matrix multiplication`, {term}`identity matrix`, {term}`matrix-vector product`, {term}`dot product`):

1. $(M^\top)^\top = M$ and $(M - M')^\top = M^\top - M'^\top$;
2. $(MN)^\top = N^\top M^\top$ and $\mathbf 1_I^\top = \mathbf 1_I$;
3. $u \cdot M^\top w = w \cdot Mu$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Each law compares entries, which suffices by [function extensionality](#interface-function-extensionality), and rewriting uses the [laws of equality](#interface-equality).

*Part 1* holds entry by entry by the definitions: $((M^\top)^\top)_{ij} = (M^\top)_{ji} = M_{ij}$, and $((M - M')^\top)_{ji} = M_{ij} - M'_{ij} = (M^\top)_{ji} - (M'^\top)_{ji}$.

*Part 2.* For $k \in K$ and $i \in I$,

$$((MN)^\top)_{ki} = (MN)_{ik} = \sum_{j \in J} M_{ij} N_{jk} = \sum_{j \in J} (N^\top)_{kj} (M^\top)_{ji} = (N^\top M^\top)_{ki},$$

by commutativity of multiplication in $\mathbb R$ ([ℝ is an ordered field](#interface-real-ordered-field)) and part 5 of the [laws of finite sums](#interface-finite-sum-laws). The entry of $\mathbf 1_I^\top$ at $(i, j)$ is $(\mathbf 1_I)_{ji}$, which is $1$ if $j = i$ and $0$ otherwise. By [Excluded middle](#interface-excluded-middle), either $i = j$, and then $j = i$ as well, and $(\mathbf 1_I)_{ji}$ and $(\mathbf 1_I)_{ij}$ are both $1$; or $i \neq j$, and then $j \neq i$, since $j = i$ would give $i = j$, and both are $0$. Both cases use [Definition by cases](#interface-definition-by-cases).

*Part 3.* $u \cdot M^\top w = \sum_{j \in J} u_j \sum_{i \in I} M_{ij} w_i$. Part 2 of the laws of finite sums moves $u_j$ into the inner sum, part 4 exchanges the two sums, and part 2 again takes $w_i$ out, with the laws of $\mathbb R$ as a {term}`commutative ring` to reorder each product:

$$\sum_{j \in J} \sum_{i \in I} u_j M_{ij} w_i = \sum_{i \in I} \sum_{j \in J} w_i M_{ij} u_j = \sum_{i \in I} w_i \sum_{j \in J} M_{ij} u_j = w \cdot Mu.$$
:::
::::

## Inverses

A square matrix may have an inverse, a matrix whose products with it on both sides are the identity matrix.

(def-invertible-matrix)=
::::{div}
% lean: IsUnit, isUnit_iff_exists, Invertible
:::{admonition}
:class: dictionary
```{embed} #term-invertible matrix
```
:::
::::

(lemma-inverse-uniqueness)=
::::{prf:lemma} Uniqueness of inverses
:enumerated: false
% lean: left_inv_eq_right_inv

For a {term}`finite set` $I$ and $I \times I$ {term}`matrices <Matrix>` $A$, $B$ and $C$: if $AB = \mathbf 1_I$ and $CA = \mathbf 1_I$, then $C = B$ ({term}`matrix multiplication`, {term}`identity matrix`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By the [laws of the identity matrix](#theorem-identity-matrix-laws) and part 1 of the [laws of products](#theorem-matrix-multiplication-laws), with the [laws of equality](#interface-equality),

$$C = C \mathbf 1_I = C(AB) = (CA)B = \mathbf 1_I B = B.$$
:::
::::

So an invertible $I \times I$ matrix $A$ has exactly one matrix $B$ with $AB = \mathbf 1_I$ and $BA = \mathbf 1_I$: if $B'$ is another, then $B'A = \mathbf 1_I$ and $AB = \mathbf 1_I$ give $B' = B$, by the [uniqueness of inverses](#lemma-inverse-uniqueness). The next definition names that matrix.

(def-inverse-matrix)=
::::{div}
% lean: Matrix.inv, Matrix.inv_eq_right_inv, Invertible.invOf, Matrix.invOf_eq_nonsing_inv
:::{admonition}
:class: dictionary
```{embed} #term-inverse matrix
```
:::
::::

The laws of the inverse below say that $A^{-1}$ is the only matrix whose product with $A$, on the left of $A$, is $\mathbf 1_I$, and that the inverse of a matrix equal to its transpose equals its own transpose.

(lemma-inverse-laws)=
::::{prf:lemma} Laws of the inverse
:enumerated: false
% lean: Matrix.inv_eq_left_inv, Matrix.transpose_nonsing_inv, LeanProofs.SchurComplement.invOf_eq_of_mul_eq_one, LeanProofs.SchurComplement.transpose_invOf

For a {term}`finite set` $I$ and an {term}`invertible <Invertible matrix>` $I \times I$ {term}`matrix <Matrix>` $A$ ({term}`inverse matrix`, {term}`matrix transpose`):

1. every $I \times I$ matrix $C$ with $CA = \mathbf 1_I$ is $A^{-1}$;
2. if $A^\top = A$, then $(A^{-1})^\top = A^{-1}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1* is the [uniqueness of inverses](#lemma-inverse-uniqueness) with $B := A^{-1}$, since $A A^{-1} = \mathbf 1_I$ by the definition of $A^{-1}$.

*Part 2.* By part 1, it suffices that $(A^{-1})^\top A = \mathbf 1_I$. Since $A = A^\top$, the left side is $(A^{-1})^\top A^\top = (A A^{-1})^\top = \mathbf 1_I^\top = \mathbf 1_I$, by part 2 of the [laws of the transpose](#theorem-transpose-laws). Rewriting uses the [laws of equality](#interface-equality).
:::
::::
