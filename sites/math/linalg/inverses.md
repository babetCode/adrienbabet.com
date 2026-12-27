---
title: "Inverses"
subtitle: Invertible matrices, their inverses, and inverses of triangular and block-triangular matrices
label: page-inverses
# subject: Linear algebra
description: "Invertible square matrices and their unique inverses; inverses of products, transposes, scalar multiples and 1 × 1 matrices; inverses of block-triangular and block-diagonal matrices; and the invertibility of triangular matrices with nonzero diagonal entries."
---

Dividing by a number undoes multiplying by it. For matrices the role of $1/a$ is played by the inverse matrix $A^{-1}$, which undoes $A$: $A^{-1} A x = x$ for every vector $x$. Every formula of the Kalman filter has an inverse in it, from the gain $K = \tilde Q H^\top (R + H \tilde Q H^\top)^{-1}$ to the least-squares estimate $(A^\top R^{-1} A)^{-1} A^\top R^{-1} y$. Not every square matrix has an inverse, just as $0$ has no reciprocal, so each use of an inverse needs a reason why it exists. This page gives the rules for computing with inverses. The [Positive definite matrices](#page-positive-definite-matrices) page gives the reason that every inverse in the Kalman filter exists.

## Inverses

(def-invertible-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-invertible matrix
```
:::
::::

For example, $F = \begin{bmatrix} 1 & 0.5 \\ 0 & 1 \end{bmatrix}$ is invertible, with $B = \begin{bmatrix} 1 & -0.5 \\ 0 & 1 \end{bmatrix}$: driving the robot's state back by half a second undoes driving it forward. The matrix $\begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}$ is not invertible: every product $\begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix} B$ has second row $0$, so it is never $I_2$.

(lemma-inverse-uniqueness)=
::::{prf:lemma} Uniqueness of inverses
:enumerated: false

For $n \times n$ {term}`matrices <Matrix>` $A$, $B$ and $C$: if $AB = I_n$ and $CA = I_n$, then $C = B$ ({term}`matrix multiplication`, {term}`identity matrix`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By the [Laws of the identity matrix](#theorem-identity-matrix-laws) and part 1 of the [Laws of products](#theorem-matrix-multiplication-laws), $C = C I_n = C(AB) = (CA)B = I_n B = B$.
:::
::::

So an invertible matrix $A$ has exactly one matrix $B$ with $AB = I$ and $BA = I$: if $B'$ is another, then $B'A = I$ and $AB = I$ give $B' = B$, by [Uniqueness of inverses](#lemma-inverse-uniqueness).

(def-inverse-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-inverse matrix
```
:::
::::

For example, $F^{-1} = \begin{bmatrix} 1 & -0.5 \\ 0 & 1 \end{bmatrix}$, and $(c I_n)^{-1} = c^{-1} I_n$ for every real number $c \neq 0$.

(lemma-inverse-laws)=
::::{prf:lemma} Laws of the inverse
:enumerated: false

For {term}`invertible <Invertible matrix>` $n \times n$ {term}`matrices <Matrix>` $A$ and $B$ ({term}`inverse matrix`, {term}`matrix transpose`, {term}`matrix multiplication`):

1. every $n \times n$ matrix $C$ with $CA = I_n$, and every $C$ with $AC = I_n$, is $A^{-1}$;
2. $A^{-1}$ is invertible, with $(A^{-1})^{-1} = A$;
3. $AB$ is invertible, with $(AB)^{-1} = B^{-1} A^{-1}$;
4. $A^\top$ is invertible, with $(A^\top)^{-1} = (A^{-1})^\top$, and if $A$ is {term}`symmetric <Symmetric matrix>`, then so is $A^{-1}$;
5. for every real number $c \neq 0$, $cA$ is invertible, with $(cA)^{-1} = c^{-1} A^{-1}$ ({term}`scalar multiple of a matrix`);
6. if $Ax = 0$ for a vector $x$, then $x = 0$; and if $Ax = y$, then $x = A^{-1} y$ ({term}`matrix-vector product`);
7. a $1 \times 1$ matrix $\begin{bmatrix} a \end{bmatrix}$ is invertible exactly when $a \neq 0$, and then $\begin{bmatrix} a \end{bmatrix}^{-1} = \begin{bmatrix} 1/a \end{bmatrix}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Each part checks the two products in the definition of an {term}`invertible matrix` and then applies part 1, using the [Laws of products](#theorem-matrix-multiplication-laws) and the [Laws of the identity matrix](#theorem-identity-matrix-laws).

*Part 1* is [Uniqueness of inverses](#lemma-inverse-uniqueness), with $A A^{-1} = I$ for the first claim and $A^{-1} A = I$ for the second.

*Part 2.* $A^{-1} A = I$ and $A A^{-1} = I$ say that $A$ is an inverse of $A^{-1}$.

*Part 3.* $(AB)(B^{-1}A^{-1}) = A (B B^{-1}) A^{-1} = A A^{-1} = I$, and $(B^{-1}A^{-1})(AB) = I$ in the same way.

*Part 4.* By part 2 of the [Laws of the transpose](#theorem-transpose-laws), $A^\top (A^{-1})^\top = (A^{-1} A)^\top = I^\top = I$, and likewise $(A^{-1})^\top A^\top = I$. If $A^\top = A$, this gives $(A^{-1})^\top = (A^\top)^{-1} = A^{-1}$.

*Part 5.* $(cA)(c^{-1}A^{-1}) = (c c^{-1}) A A^{-1} = I$ by part 3 of the Laws of products, and likewise in the other order.

*Part 6.* $x = I x = A^{-1} A x = A^{-1} y$, by part 1 of the Laws of products, and $A^{-1} 0 = 0$ by part 4.

*Part 7.* $\begin{bmatrix} a \end{bmatrix} \begin{bmatrix} b \end{bmatrix} = \begin{bmatrix} ab \end{bmatrix}$, which is $I_1 = \begin{bmatrix} 1 \end{bmatrix}$ exactly when $ab = 1$; such a $b$ exists exactly when $a \neq 0$, and then $b = 1/a$, by the laws of [ℝ as an ordered field](#interface-real-ordered-field).
:::
::::

By part 7, a $1 \times 1$ matrix behaves like the number it contains, so we write $a$ for $\begin{bmatrix} a \end{bmatrix}$ when nothing is lost. For example, in the robot's filter, $H \tilde Q_1 H^\top + R = 1.26 + 0.04 = 1.3$, and its inverse is $1/1.3$.

## Block-triangular matrices {topics}`Block matrix; block-triangular, Inverse matrix; of a block matrix`

A block matrix whose block above or below the diagonal is zero can be inverted block by block. The [Schur complement](#page-schur-complement) page reduces every invertible block matrix to this case.

(theorem-block-triangular-inverses)=
::::{prf:theorem} Inverses of block-triangular matrices
:enumerated: false

Let $A \in \mathbb R^{m \times m}$ and $D \in \mathbb R^{n \times n}$ be {term}`invertible <Invertible matrix>`, and let $B \in \mathbb R^{m \times n}$ and $C \in \mathbb R^{n \times m}$. Then the {term}`block matrices <Block matrix>` below are invertible, with these inverses ({term}`inverse matrix`, {term}`zero matrix`):

$$\begin{bmatrix} A & 0 \\ C & D \end{bmatrix}^{-1} = \begin{bmatrix} A^{-1} & 0 \\ -D^{-1} C A^{-1} & D^{-1} \end{bmatrix}, \qquad \begin{bmatrix} A & B \\ 0 & D \end{bmatrix}^{-1} = \begin{bmatrix} A^{-1} & -A^{-1} B D^{-1} \\ 0 & D^{-1} \end{bmatrix},$$

and in particular $\begin{bmatrix} A & 0 \\ 0 & D \end{bmatrix}^{-1} = \begin{bmatrix} A^{-1} & 0 \\ 0 & D^{-1} \end{bmatrix}$. A {term}`block diagonal matrix` whose diagonal blocks $M_{[k, k]}$ are all invertible is invertible, and its inverse is block diagonal with diagonal blocks $M_{[k, k]}^{-1}$ ({term}`block of a matrix`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By part 2 of [Products with block matrices](#lemma-block-vector-products), with the [Laws of products](#theorem-matrix-multiplication-laws),

$$\begin{bmatrix} A & 0 \\ C & D \end{bmatrix} \begin{bmatrix} A^{-1} & 0 \\ -D^{-1} C A^{-1} & D^{-1} \end{bmatrix} = \begin{bmatrix} A A^{-1} & 0 \\ C A^{-1} - D D^{-1} C A^{-1} & D D^{-1} \end{bmatrix} = \begin{bmatrix} I & 0 \\ 0 & I \end{bmatrix},$$

which is $I_{m + n}$ by part 4 of [Transposes and equality of block matrices](#lemma-block-transpose). The product in the other order is $\begin{bmatrix} A^{-1} A & 0 \\ -D^{-1}CA^{-1}A + D^{-1} C & D^{-1} D \end{bmatrix} = I$ in the same way, and the upper-triangular case is the same computation. For many blocks, part 1 of [Computing with many blocks](#lemma-many-blocks) gives the blocks of both products: $\sum_j M_{[k, j]} N_{[j, l]}$ has at most one nonzero term, $M_{[k, k]} M_{[k, k]}^{-1}$ when $l = k$, which is $I$.
:::
::::

## Triangular matrices

(def-lower-triangular-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-lower triangular matrix
```
:::
::::

(def-upper-triangular-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-upper triangular matrix
```
:::
::::

For example, $F$ is upper triangular, $F^\top$ is lower triangular, and $L$ is lower triangular exactly when $L^\top$ is upper triangular, by the definition of the {term}`transpose <Matrix transpose>`. A triangular system $Lx = b$ is solved one coordinate at a time, from the top: the first equation involves $x_1$ only, the second $x_1$ and $x_2$, and so on. The next theorem says that this always works when no diagonal entry is $0$.

(theorem-triangular-inverses)=
::::{prf:theorem} Inverses of triangular matrices {topics}`Inverse matrix; of a triangular matrix`
:enumerated: false

Every {term}`lower triangular matrix` $L \in \mathbb R^{n \times n}$ with $L_{ii} \neq 0$ for every $i$ is {term}`invertible <Invertible matrix>`, and $L^{-1}$ is lower triangular, with diagonal entries $1/L_{ii}$. The same holds for {term}`upper triangular matrices <Upper triangular matrix>`, with upper triangular inverses ({term}`inverse matrix`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By induction on $n$. For $n = 0$, $L = I_0$; for $n = 1$, part 7 of [Laws of the inverse](#lemma-inverse-laws) applies. For $n + 1$ with $n \ge 1$, write $L = \begin{bmatrix} a & 0 \\ c & L' \end{bmatrix}$ with $a = L_{11} \neq 0$, by part 3 of [Transposes and equality of block matrices](#lemma-block-transpose); the top right block is zero because $L$ is lower triangular, and $L'$ is lower triangular with diagonal entries $L_{22}, \ldots, L_{n + 1, n + 1}$. By the induction hypothesis $L'$ is invertible with a lower triangular inverse, and [Inverses of block-triangular matrices](#theorem-block-triangular-inverses) gives $L^{-1} = \begin{bmatrix} 1/a & 0 \\ -L'^{-1} c / a & L'^{-1} \end{bmatrix}$, which is lower triangular with the claimed diagonal. For an upper triangular $U$, apply this to the lower triangular $U^\top$ and use part 4 of Laws of the inverse.
:::
::::
