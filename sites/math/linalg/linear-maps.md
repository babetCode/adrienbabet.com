---
title: "Linear maps"
subtitle: Matrices as linear maps, the null space, the rank–nullity theorem and tests for invertibility
label: page-linear-maps
# subject: Linear algebra
description: "Linear maps between vector spaces; every linear map from ℝⁿ to ℝᵐ is multiplication by exactly one matrix, and composition is matrix multiplication; the null space and the rank–nullity theorem; the rank of a product; and the equivalent conditions for a square matrix to be invertible."
---

A matrix can be read in two ways: as a table of numbers, and as a function that takes a vector $x$ to the vector $Ax$. The second reading explains the first. The functions that matrices give are exactly those that respect sums and scalar multiples, and the product of two matrices is defined as it is so that it belongs to doing one function after the other. This page makes that precise, and then asks what the function $x \mapsto Ax$ loses, what it reaches, and when it can be undone. {topics}`Matrix; as a linear map`

## Linear maps

The definition makes sense for every [real vector space](#def-real-vector-space), a set whose elements can be added and multiplied by real numbers. The vector spaces of this page are $\mathbb R^n$ and $\mathbb R^m$, which are real vector spaces by [Arithmetic of vectors and matrices](#theorem-vector-and-matrix-arithmetic). The [Orthogonal projections](#page-orthogonal-projections) page needs others.

(def-linear-map)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-linear map
```
:::
::::

For example, a rotation of the plane about $0$ is linear, and so is the robot's motion over half a second, which takes a state with position $d$ and velocity $\dot d$ to the state with position $d + 0.5 \dot d$ and velocity $\dot d$. The map $x \mapsto x + b$ with $b \neq 0$ is not linear, since a linear map $f$ has $f(0) = f(0 \cdot 0) = 0 \cdot f(0) = 0$.

A linear map on $\mathbb R^n$ is known as soon as its values at the $n$ vectors $e_1, \ldots, e_n$ are known. Those values are the columns of its matrix.

(def-matrix-of-a-linear-map)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-matrix of a linear map
```
:::
::::

For example, the rotation by the angle $t$ takes $e_1$ to $\begin{bmatrix} \cos t \\ \sin t \end{bmatrix}$ and $e_2$ to $\begin{bmatrix} -\sin t \\ \cos t \end{bmatrix}$, so its matrix is $\begin{bmatrix} \cos t & -\sin t \\ \sin t & \cos t \end{bmatrix}$.

(theorem-linear-maps-are-matrices)=
::::{prf:theorem} Linear maps are matrices {topics}`Linear map; as a matrix, Matrix multiplication; as composition`
:enumerated: false

1. For every {term}`matrix` $A \in \mathbb R^{m \times n}$, the function $x \mapsto Ax$ is a {term}`linear map` $\mathbb R^n \to \mathbb R^m$, and its matrix is $A$ ({term}`matrix of a linear map`, {term}`matrix-vector product`).
2. For every linear map $f : \mathbb R^n \to \mathbb R^m$, the matrix $A$ of $f$ is the only matrix with $f(x) = Ax$ for every $x \in \mathbb R^n$.
3. If $f : \mathbb R^n \to \mathbb R^m$ and $g : \mathbb R^p \to \mathbb R^n$ are linear maps with the matrices $A$ and $B$, then $x \mapsto f(g(x))$ is a linear map with the matrix $AB$ ({term}`matrix multiplication`).
4. A linear map $f : \mathbb R^n \to \mathbb R^n$ has an {term}`inverse function` exactly when its matrix $A$ is {term}`invertible <Invertible matrix>`, and then $f^{-1}$ is linear with the matrix $A^{-1}$ ({term}`inverse matrix`).

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* $A(x + y) = Ax + Ay$ and $A(cx) = c(Ax)$ by parts 2 and 3 of the [Laws of products](#theorem-matrix-multiplication-laws). The $j$-th column of the matrix of $x \mapsto Ax$ is $A e_j$, the $j$-th column of $A$, by part 2 of the [Laws of the identity matrix](#theorem-identity-matrix-laws).

*Part 2.* By that part, $x = x_1 e_1 + \cdots + x_n e_n$. Since $f$ is linear, $f(x) = x_1 f(e_1) + \cdots + x_n f(e_n) = Ax$, by induction on the number of terms ({term}`linear combination`). If $f(x) = A'x$ for every $x$ too, then $A' e_j = A e_j$ for every $j$, so $A' = A$ by part 3 of the Laws of the identity matrix.

*Part 3.* $f(g(x)) = A(Bx) = (AB)x$ by part 1 of the Laws of products, and parts 1 and 2 apply.

*Part 4.* If $A$ is invertible, then $f(x) = y$ holds exactly for $x = A^{-1} y$, by part 6 of [Laws of the inverse](#lemma-inverse-laws) and since $A A^{-1} y = y$. So $f^{-1}(y) = A^{-1} y$, which is linear by part 1. Conversely, let $f$ have an inverse function. It is linear: $f(f^{-1}(u) + f^{-1}(v)) = u + v$, so $f^{-1}(u + v) = f^{-1}(u) + f^{-1}(v)$, and in the same way $f^{-1}(cu) = c f^{-1}(u)$. Let $B$ be its matrix. By part 3, $AB$ and $BA$ are both the matrix of $x \mapsto x$, which is $I_n$.
:::
::::

## The null space and the column space

Two subspaces describe a matrix $A$. The [column space](#def-column-space) contains the vectors that $x \mapsto Ax$ reaches. The null space, also called the *kernel*, contains the vectors that it sends to $0$, and so measures what it forgets: $Ax = Ay$ exactly when $x - y$ is in the null space.

(def-null-space)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-null space
```
:::
::::

For example, the null space of $H = \begin{bmatrix} 1 & 0 \end{bmatrix}$ contains the vectors $\begin{bmatrix} 0 \\ c \end{bmatrix}$: a position sensor cannot see the velocity. Every null space is a [subspace](#def-subspace), since $Ax = 0$ and $Ay = 0$ give $A(x + y) = 0$ and $A(cx) = 0$.

What a matrix forgets and what it reaches add up to what it is given.

(theorem-rank-nullity)=
::::{prf:theorem} The rank–nullity theorem {topics}`Rank–nullity theorem, Rank; and the null space, Dimension; of the null space`
:enumerated: false

For every {term}`matrix` $A \in \mathbb R^{m \times n}$, $\operatorname{rank} A + \dim \operatorname{null} A = n$ ({term}`rank`, {term}`dimension`, {term}`null space`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By [Dimension](#theorem-dimension), the null space has a {term}`basis` $v_1, \ldots, v_k$ and the {term}`column space` a basis $c_1, \ldots, c_r$. Write $c_i = A u_i$ with $u_i \in \mathbb R^n$. We show that $v_1, \ldots, v_k, u_1, \ldots, u_r$ is a basis of $\mathbb R^n$, so that $k + r = n$, using the [Laws of products](#theorem-matrix-multiplication-laws).

*{term}`Span`.* Let $x \in \mathbb R^n$. Then $Ax = \sum_i t_i c_i$ for some real $t_i$, so $A(x - \sum_i t_i u_i) = 0$, and $x - \sum_i t_i u_i$ is a {term}`linear combination` of $v_1, \ldots, v_k$.

*{term}`Linearly independent`.* Let $\sum_j s_j v_j + \sum_i t_i u_i = 0$. Multiplying by $A$ gives $\sum_i t_i c_i = 0$, so every $t_i = 0$, and then $\sum_j s_j v_j = 0$, so every $s_j = 0$.
:::
::::

For example, $H$ has rank $1$ and a null space of dimension $1$, and $1 + 1 = 2$. For the linear system $Ax = b$, the theorem says how many solutions there are: if there is a solution $x_0$ at all, the others are $x_0 + v$ for $v$ in the null space, a set with $n - \operatorname{rank} A$ free directions.

A product cannot reach more than its left factor reaches, or remember more than its right factor remembers.

(theorem-rank-of-products)=
::::{prf:theorem} The rank of a product {topics}`Rank; of a product, Matrix multiplication; rank`
:enumerated: false

For {term}`matrices <Matrix>` $A \in \mathbb R^{m \times n}$ and $B \in \mathbb R^{n \times p}$, $\operatorname{rank}(AB) \le \operatorname{rank} A$ and $\operatorname{rank}(AB) \le \operatorname{rank} B$ ({term}`rank`, {term}`matrix multiplication`). If $A$ is {term}`invertible <Invertible matrix>`, then $\operatorname{rank}(AB) = \operatorname{rank} B$, and if $B$ is invertible, then $\operatorname{rank}(AB) = \operatorname{rank} A$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Since $ABx = A(Bx)$, the {term}`column space` of $AB$ is contained in that of $A$, and part 2 of [Dimension](#theorem-dimension) gives $\operatorname{rank}(AB) \le \operatorname{rank} A$. By part 3 of [Rank](#theorem-rank) and part 2 of the [Laws of the transpose](#theorem-transpose-laws), $\operatorname{rank}(AB) = \operatorname{rank}(B^\top A^\top) \le \operatorname{rank} B^\top = \operatorname{rank} B$. If $A$ is invertible, then $\operatorname{rank} B = \operatorname{rank}(A^{-1}(AB)) \le \operatorname{rank}(AB)$, and if $B$ is invertible, then $\operatorname{rank} A = \operatorname{rank}((AB)B^{-1}) \le \operatorname{rank}(AB)$ ({term}`inverse matrix`).
:::
::::

## When a square matrix is invertible

An invertible matrix loses nothing and reaches everything. For a square matrix, the next theorem says that either half is enough.

(theorem-invertible-matrices)=
::::{prf:theorem} Tests for invertibility {topics}`Invertible matrix; tests, Linear system; with a unique solution`
:enumerated: false

For every $A \in \mathbb R^{n \times n}$, the following are equivalent:

1. $A$ is {term}`invertible <Invertible matrix>`;
2. $Ax = 0$ only for $x = 0$ ({term}`matrix-vector product`);
3. for every $b \in \mathbb R^n$, some $x \in \mathbb R^n$ has $Ax = b$;
4. $\operatorname{rank} A = n$ ({term}`rank`);
5. some $B \in \mathbb R^{n \times n}$ has $BA = I_n$ ({term}`matrix multiplication`, {term}`identity matrix`);
6. some $B \in \mathbb R^{n \times n}$ has $AB = I_n$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Conditions 2 and 4 are equivalent by part 2 of [Rank](#theorem-rank). Condition 3 says that the {term}`column space` of $A$ is $\mathbb R^n$, whose {term}`dimension` is $n$, so it is equivalent to 4, by part 2 of [Dimension](#theorem-dimension). So 2, 3 and 4 are equivalent.

Condition 1 implies 5 and 6. Condition 5 implies 2: if $Ax = 0$, then $x = BAx = 0$. Condition 6 implies 3, with $x := Bb$. It remains to show that 3 implies 1. For each $j$, let $b_j$ be a vector with $A b_j = e_j$, and let $B := \begin{bmatrix} b_1 & \cdots & b_n \end{bmatrix}$ ({term}`matrix of columns`, {term}`standard basis vector`). Then $AB = I_n$, by part 5 of the [Laws of products](#theorem-matrix-multiplication-laws) and part 3 of the [Laws of the identity matrix](#theorem-identity-matrix-laws). So $B$ satisfies condition 2: if $Bx = 0$, then $x = ABx = 0$. Hence it satisfies condition 3, and by the same construction some $C$ has $BC = I_n$. By [Uniqueness of inverses](#lemma-inverse-uniqueness), $C = A$, so $BA = I_n$ too.
:::
::::

So one of the two equations $AB = I$ and $BA = I$ is enough to conclude that $B = A^{-1}$, by part 1 of [Laws of the inverse](#lemma-inverse-laws). For matrices that are not square this fails: $\begin{bmatrix} 1 & 0 \end{bmatrix} \begin{bmatrix} 1 \\ 0 \end{bmatrix} = I_1$, but $\begin{bmatrix} 1 \\ 0 \end{bmatrix} \begin{bmatrix} 1 & 0 \end{bmatrix} \neq I_2$. The [Row reduction](#page-row-reduction) page gives a method that decides whether a matrix is invertible and computes the inverse, and the [Determinants](#page-determinants) page a single number that decides it.
