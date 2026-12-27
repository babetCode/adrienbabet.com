---
title: "The Schur complement"
subtitle: Block elimination, the inverse of a block matrix, and the identities of the Kalman filter
label: page-schur-complement
# subject: Linear algebra
description: "The Schur complement of an invertible block of a block matrix, the block LDU factorization, the inverse and determinant of a block matrix, the Woodbury matrix identity, the push-through identity, the matrix determinant lemma, and the solution of block-tridiagonal systems by forward elimination and back substitution."
---

Solving two equations in two unknowns, we eliminate one unknown and are left with one equation in the other. Done with blocks instead of numbers, elimination leaves behind a smaller matrix, the *Schur complement*, and almost every identity of the Kalman filter is a statement about it. This page proves the four that the derivation of Chiani, Petris and Win calls its tools: the inverse of a block matrix, the Woodbury matrix identity (their Tool 2), the push-through identity (their Tool 3), and block elimination for block-tridiagonal systems, which turns batch least squares into the Kalman filter and smoother [@chiani-simple-derivation]. It also proves the matrix determinant lemma, which the [Bayesian derivation](#page-bayesian-filter) needs. {topics}`Linear system; block elimination`

Throughout, $M = \begin{bmatrix} A & B \\ C & D \end{bmatrix}$ is a {term}`block matrix` with $A \in \mathbb R^{m \times m}$, $B \in \mathbb R^{m \times n}$, $C \in \mathbb R^{n \times m}$ and $D \in \mathbb R^{n \times n}$, and products of block matrices are computed by part 2 of [Products with block matrices](#lemma-block-vector-products).

## The Schur complement

(def-schur-complement)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-schur complement
```
:::
::::

For example, for numbers, $\begin{bmatrix} a & b \\ c & d \end{bmatrix} / a = d - cb/a$, which is what remains of the second equation of $a x + b y = 0$, $c x + d y = 0$ after the first is used to eliminate $x$. For the robot, with the predicted covariance $\tilde Q_1$, the measurement matrix $H = \begin{bmatrix} 1 & 0 \end{bmatrix}$ and $S := H \tilde Q_1 H^\top + R = 1.3$, the joint covariance of the state and the predicted measurement is $\begin{bmatrix} \tilde Q_1 & \tilde Q_1 H^\top \\ H \tilde Q_1 & S \end{bmatrix}$, and its Schur complement of $S$ is $\tilde Q_1 - \tilde Q_1 H^\top S^{-1} H \tilde Q_1$, the covariance after the measurement update [@chiani-simple-derivation, eq. 17].

(theorem-block-factorization)=
::::{prf:theorem} Block LDU factorization {topics}`Block LDU factorization`
:enumerated: false

If $D$ is {term}`invertible <Invertible matrix>`, then ({term}`Schur complement`, {term}`block matrix`, {term}`identity matrix`, {term}`zero matrix`)

$$M = \begin{bmatrix} I & B D^{-1} \\ 0 & I \end{bmatrix} \begin{bmatrix} M/D & 0 \\ 0 & D \end{bmatrix} \begin{bmatrix} I & 0 \\ D^{-1} C & I \end{bmatrix},$$

and if $A$ is invertible, then

$$M = \begin{bmatrix} I & 0 \\ C A^{-1} & I \end{bmatrix} \begin{bmatrix} A & 0 \\ 0 & M/A \end{bmatrix} \begin{bmatrix} I & A^{-1} B \\ 0 & I \end{bmatrix}.$$

:::{prf:proof}
:enumerated: false
:class: dropdown

Multiply out with part 2 of [Products with block matrices](#lemma-block-vector-products) and the [Laws of products](#theorem-matrix-multiplication-laws). For the first, the product of the last two factors is $\begin{bmatrix} M/D & 0 \\ C & D \end{bmatrix}$, since $D D^{-1} C = C$, and the first factor times it is $\begin{bmatrix} M/D + B D^{-1} C & B \\ C & D \end{bmatrix} = M$, since $M/D = A - B D^{-1} C$. The second is the same computation with the roles of the blocks exchanged.
:::
::::

The outer factors are block-triangular with identity blocks on the diagonal, so they are invertible, by [Inverses of block-triangular matrices](#theorem-block-triangular-inverses), with determinant $1$, by [Determinants of block-triangular matrices](#theorem-block-determinants) and [Determinants of triangular matrices](#lemma-triangular-determinants). So everything about inverting $M$, or taking its determinant, is decided by the middle factor.

(theorem-block-inverse)=
::::{prf:theorem} Inverse and determinant of a block matrix {topics}`Inverse matrix; of a block matrix, Determinant; of a block matrix, Block matrix`
:enumerated: false

1. If $A$ is {term}`invertible <Invertible matrix>`, then $M$ is invertible exactly when $M/A$ is, and then, with $S := (M/A)^{-1}$,

   $$M^{-1} = \begin{bmatrix} A^{-1} + A^{-1} B S C A^{-1} & -A^{-1} B S \\ -S C A^{-1} & S \end{bmatrix}.$$

2. If $D$ is invertible, then $M$ is invertible exactly when $M/D$ is, and then, with $T := (M/D)^{-1}$,

   $$M^{-1} = \begin{bmatrix} T & -T B D^{-1} \\ -D^{-1} C T & D^{-1} + D^{-1} C T B D^{-1} \end{bmatrix}.$$

3. For $m, n \ge 1$: if $A$ is invertible, then $\det M = \det A \det(M/A)$, and if $D$ is invertible, then $\det M = \det D \det(M/D)$ ({term}`determinant`).

({term}`Schur complement`, {term}`inverse matrix`, {term}`block matrix`.)

:::{prf:proof}
:enumerated: false
:class: dropdown

We prove the parts for $A$; those for $D$ are the same with the other factorization. By [Block LDU factorization](#theorem-block-factorization), $M = L \, \Delta \, U$ with $L$ and $U$ invertible and $\Delta := \begin{bmatrix} A & 0 \\ 0 & M/A \end{bmatrix}$.

*Invertibility.* If $M/A$ is invertible, so is $\Delta$, by [Inverses of block-triangular matrices](#theorem-block-triangular-inverses), and so is $M$, by part 3 of [Laws of the inverse](#lemma-inverse-laws). Conversely, if $M$ is invertible, so is $\Delta = L^{-1} M U^{-1}$. Write $\Delta^{-1} = \begin{bmatrix} P & Q \\ R' & T' \end{bmatrix}$ by part 3 of [Transposes and equality of block matrices](#lemma-block-transpose); the bottom right blocks of $\Delta \Delta^{-1} = I$ and $\Delta^{-1} \Delta = I$ give $(M/A) T' = I$ and $T' (M/A) = I$, so $M/A$ is invertible.

*The inverse.* $M^{-1} = U^{-1} \Delta^{-1} L^{-1}$, with $U^{-1} = \begin{bmatrix} I & -A^{-1} B \\ 0 & I \end{bmatrix}$, $\Delta^{-1} = \begin{bmatrix} A^{-1} & 0 \\ 0 & S \end{bmatrix}$ and $L^{-1} = \begin{bmatrix} I & 0 \\ -C A^{-1} & I \end{bmatrix}$, by Inverses of block-triangular matrices. Multiplying out gives the formula.

*The determinant.* By [Determinants of products](#theorem-determinant-product), $\det M = \det L \, \det \Delta \, \det U = \det \Delta = \det A \det(M/A)$, by [Determinants of block-triangular matrices](#theorem-block-determinants) and [Determinants of triangular matrices](#lemma-triangular-determinants), since $L$ and $U$ are triangular with diagonal entries $1$.
:::
::::

A block matrix is symmetric when its diagonal blocks are and its two other blocks are transposes of each other. Its Schur complements are then symmetric too.

(lemma-symmetric-block-matrices)=
::::{prf:lemma} Symmetric block matrices {topics}`Symmetric matrix`
:enumerated: false

$M$ is {term}`symmetric <Symmetric matrix>` exactly when $A$ and $D$ are symmetric and $C = B^\top$. In that case, if $D$ is {term}`invertible <Invertible matrix>`, $M/D = A - B D^{-1} B^\top$ is symmetric, and if $A$ is invertible, $M/A = D - B^\top A^{-1} B$ is symmetric ({term}`Schur complement`, {term}`matrix transpose`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By part 1 of [Transposes and equality of block matrices](#lemma-block-transpose), $M^\top = \begin{bmatrix} A^\top & C^\top \\ B^\top & D^\top \end{bmatrix}$, and by part 2 of that lemma it equals $M$ exactly when $A^\top = A$, $C^\top = B$, $B^\top = C$ and $D^\top = D$; the second and third conditions say the same, by part 1 of the [Laws of the transpose](#theorem-transpose-laws). For the Schur complements, $D^{-1}$ is symmetric by part 4 of [Laws of the inverse](#lemma-inverse-laws), so $B D^{-1} B^\top$ is symmetric by part 3 of the Laws of the transpose, applied to $(B^\top)^\top D^{-1} B^\top$, and so is the difference. The same argument applies to $M/A$.
:::
::::

## Identities for inverses {topics}`Inverse matrix; identities`

Comparing the two formulas for the same block of $M^{-1}$ gives the identity that turns an inverse of a large matrix into an inverse of a small one.

(theorem-woodbury-identity)=
::::{prf:theorem} Woodbury matrix identity {topics}`Woodbury matrix identity`
:enumerated: false

Let $A \in \mathbb R^{n \times n}$ and $C \in \mathbb R^{k \times k}$ be {term}`invertible <Invertible matrix>`, let $U \in \mathbb R^{n \times k}$ and $V \in \mathbb R^{k \times n}$, and suppose that $C^{-1} + V A^{-1} U$ is invertible. Then $A + U C V$ is invertible, and ({term}`inverse matrix`)

$$(A + U C V)^{-1} = A^{-1} - A^{-1} U \big(C^{-1} + V A^{-1} U\big)^{-1} V A^{-1}.$$

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $N := \begin{bmatrix} A & U \\ V & -C^{-1} \end{bmatrix}$. Its {term}`Schur complements <Schur complement>` are $N/A = -C^{-1} - V A^{-1} U = -(C^{-1} + V A^{-1} U)$, which is invertible by hypothesis and part 5 of [Laws of the inverse](#lemma-inverse-laws), and $N/(-C^{-1}) = A - U (-C^{-1})^{-1} V = A + U C V$, since $(-C^{-1})^{-1} = -C$ by parts 2 and 5 of Laws of the inverse. By part 1 of [Inverse and determinant of a block matrix](#theorem-block-inverse), $N$ is invertible, and by part 2, since $-C^{-1}$ is invertible, so is $N/(-C^{-1}) = A + UCV$. The top left block of $N^{-1}$ is $(A + U C V)^{-1}$ by part 2, and $A^{-1} + A^{-1} U (N/A)^{-1} V A^{-1} = A^{-1} - A^{-1} U (C^{-1} + V A^{-1} U)^{-1} V A^{-1}$ by part 1. The two are equal by part 2 of [Transposes and equality of block matrices](#lemma-block-transpose).
:::
::::

For example, with $n = k = 1$ and numbers, $(a + u c v)^{-1} = a^{-1} - a^{-1} u (c^{-1} + v a^{-1} u)^{-1} v a^{-1}$: for $a = 2$, $u = v = 1$ and $c = 2$, both sides are $1/4$.

(theorem-push-through-identity)=
::::{prf:theorem} Push-through identity {topics}`Push-through identity`
:enumerated: false

Let $A \in \mathbb R^{n \times n}$ and $C \in \mathbb R^{k \times k}$ be {term}`invertible <Invertible matrix>`, let $U \in \mathbb R^{n \times k}$, and suppose that $A + U C U^\top$ and $C^{-1} + U^\top A^{-1} U$ are invertible. Then ({term}`inverse matrix`, {term}`matrix transpose`)

$$C U^\top \big(A + U C U^\top\big)^{-1} = \big(C^{-1} + U^\top A^{-1} U\big)^{-1} U^\top A^{-1}.$$

:::{prf:proof}
:enumerated: false
:class: dropdown

By the [Laws of products](#theorem-matrix-multiplication-laws) and the definition of the {term}`inverse matrix`,

$$\big(C^{-1} + U^\top A^{-1} U\big) C U^\top = U^\top + U^\top A^{-1} U C U^\top = U^\top A^{-1} \big(A + U C U^\top\big).$$

Multiplying on the left by $(C^{-1} + U^\top A^{-1} U)^{-1}$ and on the right by $(A + U C U^\top)^{-1}$ gives the identity [@chiani-simple-derivation, Tool 3].
:::
::::

(theorem-matrix-determinant-lemma)=
::::{prf:theorem} Matrix determinant lemma {topics}`Matrix determinant lemma, Determinant; of a sum`
:enumerated: false

For {term}`invertible <Invertible matrix>` matrices $R \in \mathbb R^{m \times m}$ and $P \in \mathbb R^{n \times n}$ with $m, n \ge 1$, and every $H \in \mathbb R^{m \times n}$ ({term}`determinant`, {term}`inverse matrix`, {term}`matrix transpose`),

$$\det\big(R + H P H^\top\big) = \det(R) \, \det(P) \, \det\big(P^{-1} + H^\top R^{-1} H\big).$$

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $N := \begin{bmatrix} P^{-1} & -H^\top \\ H & R \end{bmatrix}$. Its {term}`Schur complements <Schur complement>` are $N/P^{-1} = R - H P (-H^\top) = R + H P H^\top$, by part 2 of [Laws of the inverse](#lemma-inverse-laws), and $N/R = P^{-1} + H^\top R^{-1} H$. By part 3 of [Inverse and determinant of a block matrix](#theorem-block-inverse), $\det N = \det(P^{-1}) \det(R + H P H^\top) = \det(R) \det(P^{-1} + H^\top R^{-1} H)$. Multiplying by $\det P$ and using $\det(P) \det(P^{-1}) = 1$, from part 3 of [Determinants of products](#theorem-determinant-product), gives the lemma.
:::
::::

## Block-tridiagonal systems {topics}`Block tridiagonal matrix, Linear system; block elimination, Schur complement`

A block-tridiagonal system $Mx = b$, in which each block equation involves only its own unknown and its neighbors, can be solved by eliminating the unknowns one block at a time from the top, and then substituting back from the bottom. Each elimination step replaces the next diagonal block by a Schur complement. In the batch derivation of the Kalman filter, the forward sweep is the filter and the backward sweep is the smoother [@chiani-simple-derivation, eqs. 30–32 and 37–38].

(theorem-block-tridiagonal-systems)=
::::{prf:theorem} Block-tridiagonal systems
:enumerated: false

Let $p \ge 1$ and $s \ge 1$, and let $M \in \mathbb R^{ps \times ps}$ be {term}`block tridiagonal <Block tridiagonal matrix>`, with diagonal blocks $D_k := M_{[k, k]}$, blocks $E_k := M_{[k, k - 1]}$ below the diagonal and $M_{[k - 1, k]} = E_k^\top$ above it ({term}`block of a matrix`). Let $\bar D_1 := D_1$ and $\bar D_k := D_k - E_k \bar D_{k - 1}^{-1} E_k^\top$ for $k = 2, \ldots, p$, and suppose each $\bar D_k$ is {term}`invertible <Invertible matrix>`. Then:

1. $M$ is invertible;
2. for every $b \in \mathbb R^{ps}$, with $\bar b_1 := b_{[1]}$ and $\bar b_k := b_{[k]} - E_k \bar D_{k - 1}^{-1} \bar b_{k - 1}$, the solution $x := M^{-1} b$ has $x_{[p]} = \bar D_p^{-1} \bar b_p$ and $x_{[k]} = \bar D_k^{-1}\big(\bar b_k - E_{k + 1}^\top x_{[k + 1]}\big)$ for $k = p - 1, \ldots, 1$;
3. the diagonal blocks $S_k := (M^{-1})_{[k, k]}$ satisfy $S_p = \bar D_p^{-1}$ and $S_k = \bar D_k^{-1} + \bar D_k^{-1} E_{k + 1}^\top S_{k + 1} E_{k + 1} \bar D_k^{-1}$ for $k = p - 1, \ldots, 1$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By induction on $p$. For $p = 1$, $M = D_1 = \bar D_1$, and all three parts hold. Suppose they hold for $p - 1 \ge 1$. By part 3 of [Computing with many blocks](#lemma-many-blocks), $M = \begin{bmatrix} D_1 & F \\ F^\top & M' \end{bmatrix}$, where $F \in \mathbb R^{s \times (p - 1)s}$ has blocks $E_2^\top, 0, \ldots, 0$ and $M'$ is block tridiagonal with diagonal blocks $D_2, \ldots, D_p$ and off-diagonal blocks $E_3, \ldots, E_p$ and their transposes.

*The Schur complement of $D_1$.* $F^\top D_1^{-1} F$ has blocks $E_2 D_1^{-1} E_2^\top$ at $(1, 1)$ and $0$ elsewhere, by part 1 of Computing with many blocks and part 2 of [Laws of products](#theorem-matrix-multiplication-laws). So $M/D_1 = M' - F^\top D_1^{-1} F$ is $M'$ with its first diagonal block replaced by $D_2 - E_2 \bar D_1^{-1} E_2^\top = \bar D_2$ ({term}`Schur complement`). Its own sequence of eliminated blocks is $\bar D_2, \ldots, \bar D_p$, which are invertible, so by the induction hypothesis $M/D_1$ is invertible, and by part 1 of [Inverse and determinant of a block matrix](#theorem-block-inverse), so is $M$. This is part 1.

*Part 3.* Let $S' := (M/D_1)^{-1}$, whose diagonal blocks are $S_2, \ldots, S_p$ by the formula of part 1 of Inverse and determinant of a block matrix, and satisfy the recursion by the induction hypothesis. The same formula gives $S_1 = D_1^{-1} + D_1^{-1} F S' F^\top D_1^{-1}$, and $F S' F^\top = E_2^\top S_2 E_2$, since $F$ has only one nonzero block. This is the recursion for $k = 1$.

*Part 2.* Write $x = \begin{bmatrix} x_{[1]} \\ x' \end{bmatrix}$ and $b = \begin{bmatrix} b_{[1]} \\ b' \end{bmatrix}$. By part 1 of [Products with block matrices](#lemma-block-vector-products), $Mx = b$ says $D_1 x_{[1]} + F x' = b_{[1]}$ and $F^\top x_{[1]} + M' x' = b'$. The first gives $x_{[1]} = D_1^{-1}(b_{[1]} - F x') = \bar D_1^{-1}(\bar b_1 - E_2^\top x_{[2]})$, and substituting it in the second gives $(M/D_1) x' = b' - F^\top D_1^{-1} b_{[1]}$, whose right side has first block $b_{[2]} - E_2 \bar D_1^{-1} \bar b_1 = \bar b_2$ and the other blocks of $b'$. The induction hypothesis, applied to $M/D_1$ and this right side, gives the rest of the recursion.
:::
::::
