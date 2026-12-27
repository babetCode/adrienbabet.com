---
title: "Orthogonal projections"
subtitle: Vector spaces with a semi-inner product, Gram matrices, best approximations, and updating a projection with new vectors
label: page-orthogonal-projections
# subject: Linear algebra
description: "Real vector spaces and semi-inner products, the Cauchy–Schwarz inequality, Gram matrices, the orthogonal projection onto the span of finitely many vectors as the best approximation and the unique solution of the orthogonality principle, the update of a projection with new vectors orthogonalized against the old ones, and minimum-norm solutions of linear equations."
---

The second derivation of the Kalman filter, by Masnadi-Shirazi, Masnadi-Shirazi and Dastgheib, treats random variables as vectors and the best estimate as the vector of the span of the measurements that is closest to the unknown [@masnadi-shirazi-step-by-step, Part I]. Closeness is measured by $E[(X - Y)^2]$, which behaves like the square of a length, so the geometry of perpendicular projections applies to random variables just as it applies to arrows in the plane. This page develops that geometry for every real vector space with a *semi-inner product*, so that the [Probabilities](#page-probabilities) chapter can apply it to random variables, and proves the two results the derivation rests on: the best approximation is the unique combination whose error is orthogonal to every measurement, and new measurements update it through their components orthogonal to the old ones. {topics}`Random variable; as a vector`

## Vector spaces and semi-inner products

(def-real-vector-space)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real vector space
```
:::
::::

For example, $\mathbb R^n$ with its {term}`vector sum` and {term}`scalar multiple <Scalar multiple of a vector>` is a real vector space, by [Arithmetic of vectors and matrices](#theorem-vector-and-matrix-arithmetic), and so is $\mathbb R^{m \times n}$. The real-valued functions on a set, added and scaled value by value, form another one; the square-integrable random variables are such functions.

(def-semi-inner-product)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-semi-inner product
```
:::
::::

For example, the {term}`dot product` $\langle x, y \rangle := x^\top y$ is an inner product on $\mathbb R^n$, by [Laws of the dot product](#theorem-dot-product-laws), and for every {term}`positive definite matrix` $Q$, $\langle x, y \rangle_Q := x^\top Q y$ is one too. On $\mathbb R^2$, $\langle x, y \rangle := x_1 y_1$ is a semi-inner product but not an inner product, since $\langle e_2, e_2 \rangle = 0$ with $e_2 \neq 0$.

(def-seminorm)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-seminorm
```
:::
::::

(def-orthogonal-vectors)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-orthogonal vectors
```
:::
::::

For example, for the dot product on $\mathbb R^n$, $\|x\|$ is the {term}`Euclidean norm`, and the columns of $\frac{1}{\sqrt 2} \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}$ are orthogonal.

(theorem-cauchy-schwarz-semi-inner-product)=
::::{prf:theorem} Cauchy–Schwarz inequality {topics}`Cauchy–Schwarz inequality; for a semi-inner product`
:enumerated: false

For every {term}`semi-inner product` on a {term}`real vector space` $V$ and all $u, v \in V$: $\langle u, v \rangle^2 \le \langle u, u \rangle \langle v, v \rangle$, so $|\langle u, v \rangle| \le \|u\| \, \|v\|$ ({term}`seminorm`). If $\|v\| = 0$, then $\langle u, v \rangle = 0$.

:::{prf:proof}
:enumerated: false
:class: dropdown

For every real $t$, $0 \le \langle u + t v, u + t v \rangle = \langle u, u \rangle + 2 t \langle u, v \rangle + t^2 \langle v, v \rangle$, by symmetry and linearity. If $\langle v, v \rangle = 0$, this says $\langle u, u \rangle + 2 t \langle u, v \rangle \ge 0$ for every $t$, which forces $\langle u, v \rangle = 0$: otherwise $t := -(\langle u, u \rangle + 1)/(2\langle u, v \rangle)$ gives $-1$. If $\langle v, v \rangle > 0$, then $t := -\langle u, v \rangle / \langle v, v \rangle$ gives $0 \le \langle u, u \rangle - \langle u, v \rangle^2 / \langle v, v \rangle$. Square roots give the second form, by [Square roots exist](#theorem-square-roots). The algebra uses the laws of [ℝ as an ordered field](#interface-real-ordered-field).
:::
::::

## Gram matrices {topics}`Covariance matrix; as a Gram matrix`

(def-linear-combination-in-a-vector-space)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-linear combination in a vector space
```
:::
::::

(def-span-in-a-vector-space)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-span in a vector space
```
:::
::::

(def-gram-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-gram matrix
```
:::
::::

For example, for the dot product on $\mathbb R^n$, the Gram matrix of the columns of a matrix $W$ is $W^\top W$, and for $\langle x, y \rangle_Q = x^\top Q y$ it is $W^\top Q W$. For random variables $Y_1, \ldots, Y_k$ with mean $0$ and the semi-inner product $E[XY]$, it is their covariance matrix.

(lemma-gram-matrices)=
::::{prf:lemma} Gram matrices
:enumerated: false

Let $v_1, \ldots, v_k$ be elements of a {term}`real vector space` with a {term}`semi-inner product`, with {term}`Gram matrix` $G$. For all $a, b \in \mathbb R^k$ ({term}`linear combination in a vector space`):

1. $\big\langle \sum_i a_i v_i, \sum_j b_j v_j \big\rangle = a^\top G b$ ({term}`bilinear form`);
2. $G$ is a {term}`positive semidefinite matrix`;
3. if $G$ is {term}`invertible <Invertible matrix>`, then $G$ is positive definite, and for $b, b' \in \mathbb R^k$ with $\langle \sum_j b_j v_j, v_i \rangle = \langle \sum_j b'_j v_j, v_i \rangle$ for every $i$, $b = b'$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1* follows from linearity in each argument, by induction on the recursion that defines the linear combinations, and the [laws of finite sums](#interface-finite-sum-laws).

*Part 2.* $G$ is symmetric because the semi-inner product is, and $a^\top G a = \|\sum_i a_i v_i\|^2 \ge 0$ by part 1.

*Part 3.* If $a^\top G a = 0$, then $G a = 0$ by [Positive definite matrices are positive semidefinite](#lemma-positive-definite-is-semidefinite), so $a = 0$ by part 6 of [Laws of the inverse](#lemma-inverse-laws); so $G$ is positive definite. If $\langle \sum_j b_j v_j, v_i \rangle = \langle \sum_j b'_j v_j, v_i \rangle$ for every $i$, then $G(b - b') = 0$ by part 1 with $a := e_i$, so $b = b'$ by part 6 of Laws of the inverse.
:::
::::

## The orthogonal projection {topics}`Orthogonality principle, Normal equations`

Of all the vectors in the span of $v_1, \ldots, v_k$, the one closest to $u$ is the one that leaves an error orthogonal to every $v_j$. This *orthogonality principle* turns a minimization into a linear system, the normal equations $G c = b$.

(def-orthogonal-projection)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-orthogonal projection
```
:::
::::

For example, in $\mathbb R^2$ with the dot product, the projection of $u = (3, 4)$ onto the span of $v_1 = e_1$ has $G = [1]$, $b = (3)$ and $p = 3 e_1 = (3, 0)$: the foot of the perpendicular from $u$ to the horizontal axis.

(theorem-orthogonal-projection)=
::::{prf:theorem} The orthogonal projection
:enumerated: false

Let $v_1, \ldots, v_k$ have an {term}`invertible <Invertible matrix>` {term}`Gram matrix` $G$, let $u$ be in the same space, and let $p$ be the {term}`orthogonal projection` of $u$ onto their {term}`span <Span in a vector space>`, with $p = \sum_j c_j v_j$, $c = G^{-1} b$ and $b_j = \langle u, v_j \rangle$. Then:

1. *(orthogonality principle)* $\langle u - p, v_j \rangle = 0$ for every $j$, so $u - p$ is {term}`orthogonal <Orthogonal vectors>` to every element of the span;
2. *(best approximation)* for every $w$ in the span, $\|u - w\|^2 = \|u - p\|^2 + \|p - w\|^2$, so $\|u - p\| \le \|u - w\|$ ({term}`seminorm`);
3. *(uniqueness)* if $w = \sum_j d_j v_j$ and $\langle u - w, v_j \rangle = 0$ for every $j$, then $d = c$ and $w = p$;
4. $\|u - p\|^2 = \|u\|^2 - b^\top G^{-1} b$.

:::{prf:proof}
:enumerated: false
:class: dropdown

The computations use part 1 of [Gram matrices](#lemma-gram-matrices) and the linearity of the {term}`semi-inner product`.

*Part 1.* $\langle p, v_j \rangle = (G c)_j = b_j = \langle u, v_j \rangle$, since $G$ is symmetric. So $\langle u - p, v_j \rangle = 0$, and by linearity $\langle u - p, w \rangle = 0$ for every $w$ in the span.

*Part 2.* $u - w = (u - p) + (p - w)$ with $p - w$ in the span, so the cross term $2 \langle u - p, p - w \rangle$ is $0$ by part 1.

*Part 3.* $\langle w, v_j \rangle = \langle u, v_j \rangle = \langle p, v_j \rangle$ for every $j$, so $d = c$ by part 3 of Gram matrices.

*Part 4.* $\|u - p\|^2 = \langle u - p, u \rangle$ by part 1, and $\langle p, u \rangle = c^\top b = b^\top G^{-1} b$, by part 4 of [Laws of the inverse](#lemma-inverse-laws).
:::
::::

## Updating with new vectors {topics}`Innovation, Orthogonal projection; updating`

When new vectors $w_1, \ldots, w_l$ join $v_1, \ldots, v_k$, the projection does not have to be recomputed from scratch. Only the part of each $w_j$ that the old vectors cannot explain, $\tilde w_j := w_j - (\text{projection of } w_j)$, carries new information, and the new projection adds the projection onto these parts to the old one. In estimation, $\tilde w_j$ is the *innovation*.

(theorem-projection-update)=
::::{prf:theorem} Updating a projection
:enumerated: false

Let $v_1, \ldots, v_k, w_1, \ldots, w_l$ have an {term}`invertible <Invertible matrix>` {term}`Gram matrix`. For each $x$, let $P_V(x)$ be its {term}`orthogonal projection` onto the {term}`span <Span in a vector space>` of $v_1, \ldots, v_k$, and let $\tilde w_j := w_j - P_V(w_j)$. Then the Gram matrix of $v_1, \ldots, v_k$ and that of $\tilde w_1, \ldots, \tilde w_l$ are invertible, and for every $u$, the projection of $u$ onto the span of all $k + l$ vectors is $P_V(u) + P_{\tilde W}(u)$, where $P_{\tilde W}(u)$ is the projection of $u$ onto the span of $\tilde w_1, \ldots, \tilde w_l$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Write the Gram matrix of all $k + l$ vectors as $\begin{bmatrix} G_V & C \\ C^\top & G_W \end{bmatrix}$, positive definite by part 3 of [Gram matrices](#lemma-gram-matrices). Its block $G_V$ is positive definite by part 4 of [Congruence](#theorem-congruence), hence invertible by [Positive definite matrices are invertible](#theorem-positive-definite-invertible), so $P_V$ is defined. By part 1 of Gram matrices, the Gram matrix of $\tilde w_1, \ldots, \tilde w_l$ is the {term}`Schur complement` $G_W - C^\top G_V^{-1} C$, since $P_V(w_j) = \sum_i (G_V^{-1} C)_{ij} v_i$; it is positive definite by part 2 of [The Schur complement theorem](#theorem-positive-definite-blocks-lower-right), hence invertible.

Let $q := P_V(u) + P_{\tilde W}(u)$. Each $\tilde w_j$ is a combination of the $k + l$ vectors, so $q$ is in their span. By part 1 of [The orthogonal projection](#theorem-orthogonal-projection), $u - P_V(u)$ is orthogonal to every $v_i$, and each $\tilde w_j$ is orthogonal to every $v_i$, so $\langle u - q, v_i \rangle = 0$. Also $u - P_{\tilde W}(u)$ is orthogonal to every $\tilde w_j$, and $P_V(u)$ is in the span of the $v_i$, hence orthogonal to every $\tilde w_j$, so $\langle u - q, \tilde w_j \rangle = 0$, and $\langle u - q, w_j \rangle = \langle u - q, \tilde w_j \rangle + \langle u - q, P_V(w_j) \rangle = 0$. Part 3 of The orthogonal projection, for all $k + l$ vectors, gives the claim.
:::
::::

## Minimum-norm solutions {topics}`Minimum-norm solution, Linear system; with more unknowns than equations, Best linear unbiased estimator`

A linear system with more unknowns than equations has many solutions; the one with the smallest weighted length is given by a formula of the same shape as the least-squares estimate. Masnadi-Shirazi, Masnadi-Shirazi and Dastgheib derive the Gauss–Markov estimator this way, one row of the gain at a time [@masnadi-shirazi-step-by-step, sec. 4.3].

(theorem-minimum-norm-solution)=
::::{prf:theorem} Minimum-norm solutions
:enumerated: false

Let $Q \in \mathbb R^{m \times m}$ be a {term}`positive definite matrix`, let $W \in \mathbb R^{m \times n}$ have {term}`full column rank`, and let $e \in \mathbb R^n$. The vectors $k \in \mathbb R^m$ with $W^\top k = e$ include $k^* := Q^{-1} W (W^\top Q^{-1} W)^{-1} e$, and every other such $k$ has $k^\top Q k > k^{*\top} Q k^*$ ({term}`inverse matrix`, {term}`bilinear form`).

:::{prf:proof}
:enumerated: false
:class: dropdown

$W^\top Q^{-1} W$ is invertible by [Weighted Gram matrices](#theorem-full-column-rank-gram), so $k^*$ is defined, and $W^\top k^* = e$ by the [Laws of products](#theorem-matrix-multiplication-laws). Let $W^\top k = e$ and $d := k - k^*$, so $W^\top d = 0$. Then $d^\top Q k^* = (W^\top d)^\top (W^\top Q^{-1} W)^{-1} e = 0$, by part 4 of [Laws of the dot product](#theorem-dot-product-laws), and

$$k^\top Q k = k^{*\top} Q k^* + 2 d^\top Q k^* + d^\top Q d = k^{*\top} Q k^* + d^\top Q d,$$

which exceeds $k^{*\top} Q k^*$ when $d \neq 0$, since $Q$ is positive definite.
:::
::::
