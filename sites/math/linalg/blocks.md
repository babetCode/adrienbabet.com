---
title: "Block matrices"
subtitle: Matrices assembled from four blocks
label: page-block-matrices
# subject: Linear algebra
description: "Block matrices, whose rows and columns are indexed by disjoint unions: their products with vectors, the quadratic form of a square block matrix, their transposes, and when two of them are equal."
---

A block matrix $\begin{pmatrix} A & B \\ C & D \end{pmatrix}$ is assembled from four smaller {term}`matrices <Matrix>`. Its rows are indexed by a {term}`disjoint union` $I_1 \sqcup I_2$: the rows of $A$ and $B$ through $\iota_1$, and those of $C$ and $D$ through $\iota_2$. Its columns are indexed likewise by $J_1 \sqcup J_2$. A {term}`vector` on $J_1 \sqcup J_2$ splits into two halves, a vector on $J_1$ and a vector on $J_2$. Conversely, for a vector $x$ on $J_1$ and a vector $y$ on $J_2$, the item [Disjoint unions](#interface-disjoint-unions) provides the vector $[x, y]$ on $J_1 \sqcup J_2$, with $[x, y]_{\iota_1(j)} = x_j$ and $[x, y]_{\iota_2(j)} = y_j$. This page computes products of block matrices with vectors and transposes of block matrices, which the [Schur complement](#page-schur-complement) needs. [Sums over a disjoint union](#interface-sums-over-disjoint-unions) do the work: a sum over $J_1 \sqcup J_2$ is a sum over $J_1$ plus a sum over $J_2$.

## Block matrices

(def-block-matrix)=
::::{div}
% lean: Matrix.fromBlocks
:::{admonition}
:class: dictionary
```{embed} #term-block matrix
```
:::
::::

A function on a disjoint union is determined by its two halves.

(lemma-functions-on-disjoint-unions)=
::::{prf:lemma} Functions on a disjoint union
:enumerated: false
% lean: Sum.elim_comp_inl_inr

For {term}`sets <Set>` $K$, $L$ and $Y$, every function $z : K \sqcup L \to Y$ is $[z \circ \iota_1, z \circ \iota_2]$ ({term}`disjoint union`). So every {term}`vector` on $K \sqcup L$ is $[x, y]$ for a vector $x$ on $K$ and a vector $y$ on $L$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By [function extensionality](#interface-function-extensionality), it suffices to compare values. Every element of $K \sqcup L$ is $\iota_1(a)$ for some $a \in K$ or $\iota_2(b)$ for some $b \in L$, by the definition of a {term}`disjoint union`. By [Disjoint unions](#interface-disjoint-unions), $[z \circ \iota_1, z \circ \iota_2](\iota_1(a)) = (z \circ \iota_1)(a) = z(\iota_1(a))$, and likewise $[z \circ \iota_1, z \circ \iota_2](\iota_2(b)) = z(\iota_2(b))$. The [laws of equality](#interface-equality) chain these equalities together. For a vector $z$, the halves $x := z \circ \iota_1$ and $y := z \circ \iota_2$ are vectors on $K$ and on $L$.
:::
::::

## Products and transposes

A block matrix times a vector, and the dot product of two vectors on a disjoint union, split into their two halves.

(lemma-block-vector-products)=
::::{prf:lemma} Products with block matrices
:enumerated: false
% lean: Matrix.fromBlocks_mulVec, sumElim_dotProduct_sumElim

For {term}`finite sets <Finite set>` $I_1$, $I_2$, $J_1$ and $J_2$, {term}`matrices <Matrix>` $A$, $B$, $C$ and $D$ as in the {term}`block matrix` $M := \begin{pmatrix} A & B \\ C & D \end{pmatrix}$, and {term}`vectors <Vector>` $x$ on $J_1$ and $y$ on $J_2$ ({term}`matrix-vector product`, {term}`vector sum`, {term}`dot product`):

1. $M[x, y] = [Ax + By, Cx + Dy]$;
2. for finite sets $K$ and $L$, vectors $u$ and $u'$ on $K$, and vectors $w$ and $w'$ on $L$: $[u, w] \cdot [u', w'] = u \cdot u' + w \cdot w'$;
3. if $J_1 = I_1$ and $J_2 = I_2$, then $[x, y] \cdot M[x, y] = x \cdot Ax + x \cdot By + y \cdot Cx + y \cdot Dy$.

:::{prf:proof}
:enumerated: false
:class: dropdown

The sets $J_1 \sqcup J_2$ and $K \sqcup L$ are finite by [Finite disjoint unions](#interface-finite-disjoint-unions), so the sums over them are defined, and [Sums over a disjoint union](#interface-sums-over-disjoint-unions) splits each of them into a sum over each side. Rewriting uses the [laws of equality](#interface-equality).

*Part 1.* By [function extensionality](#interface-function-extensionality), we compare entries: at $\iota_1(i)$ for $i \in I_1$ and at $\iota_2(i)$ for $i \in I_2$, which are all the elements of $I_1 \sqcup I_2$ by the definition of a {term}`disjoint union`. Row $\iota_1(i)$ of $M$ is $[A_i, B_i]$, so its entries at $\iota_1(j)$ and $\iota_2(j)$ are $A_{ij}$ and $B_{ij}$, by [Disjoint unions](#interface-disjoint-unions), and the entries of $[x, y]$ there are $x_j$ and $y_j$. So

$$(M[x, y])_{\iota_1(i)} = \sum_{j \in J_1} A_{ij}\, x_j + \sum_{j \in J_2} B_{ij}\, y_j = (Ax)_i + (By)_i = (Ax + By)_i,$$

which is the entry of $[Ax + By, Cx + Dy]$ at $\iota_1(i)$, by Disjoint unions again. The entry at $\iota_2(i)$ is the same with $C$ and $D$.

*Part 2.* $[u, w] \cdot [u', w'] = \sum_{i \in K} u_i u'_i + \sum_{j \in L} w_j w'_j$, since the values of $[u, w]$ and $[u', w']$ at $\iota_1(i)$ are $u_i$ and $u'_i$, and at $\iota_2(j)$ they are $w_j$ and $w'_j$, by Disjoint unions.

*Part 3.* By parts 1 and 2, the left side is $x \cdot (Ax + By) + y \cdot (Cx + Dy)$, and part 2 of the [laws of the dot product](#theorem-dot-product-laws) expands each of the two terms.
:::
::::

The transpose of a block matrix transposes each block and exchanges the two blocks off the diagonal. Two block matrices are equal exactly when their blocks are.

(lemma-block-transpose)=
::::{prf:lemma} Transposes of block matrices
:enumerated: false
% lean: Matrix.fromBlocks_transpose, Matrix.fromBlocks_inj

For {term}`sets <Set>` $I_1$, $I_2$, $J_1$ and $J_2$, $I_1 \times J_1$ {term}`matrices <Matrix>` $A$ and $A'$, $I_1 \times J_2$ matrices $B$ and $B'$, $I_2 \times J_1$ matrices $C$ and $C'$, and $I_2 \times J_2$ matrices $D$ and $D'$ ({term}`block matrix`, {term}`matrix transpose`):

1. $\begin{pmatrix} A & B \\ C & D \end{pmatrix}^\top = \begin{pmatrix} A^\top & C^\top \\ B^\top & D^\top \end{pmatrix}$;
2. $\begin{pmatrix} A & B \\ C & D \end{pmatrix} = \begin{pmatrix} A' & B' \\ C' & D' \end{pmatrix}$ if and only if $A = A'$, $B = B'$, $C = C'$ and $D = D'$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Two matrices are equal when their entries are, by [function extensionality](#interface-function-extensionality) applied to each row and then to the family of rows. Each index of a block matrix is $\iota_1$ or $\iota_2$ of an element, by the definition of a {term}`disjoint union`, and [Disjoint unions](#interface-disjoint-unions) gives the entries in each of the four cases: the entry of $\begin{pmatrix} A & B \\ C & D \end{pmatrix}$ at $(\iota_1(i), \iota_1(j))$ is $A_{ij}$, at $(\iota_1(i), \iota_2(j))$ it is $B_{ij}$, at $(\iota_2(i), \iota_1(j))$ it is $C_{ij}$, and at $(\iota_2(i), \iota_2(j))$ it is $D_{ij}$. Rewriting uses the [laws of equality](#interface-equality).

*Part 1.* In each of the four cases both sides have the same entry. At $(\iota_1(j), \iota_2(i))$, for $j \in J_1$ and $i \in I_2$, the left side has the entry of $\begin{pmatrix} A & B \\ C & D \end{pmatrix}$ at $(\iota_2(i), \iota_1(j))$, which is $C_{ij} = (C^\top)_{ji}$, the entry of the right side. The other three cases are the same, with $A$, $B$ and $D$ in place of $C$.

*Part 2.* If the blocks are equal, so are the block matrices, by the laws of equality. Conversely, if the block matrices are equal, so are their entries at $(\iota_1(i), \iota_1(j))$, which are $A_{ij}$ and $A'_{ij}$, so $A = A'$; likewise $B = B'$, $C = C'$ and $D = D'$.
:::
::::
