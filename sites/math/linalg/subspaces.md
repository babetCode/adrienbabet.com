---
title: "Subspaces and rank"
subtitle: Linear combinations, span, linear independence, bases, dimension and the rank of a matrix
label: page-subspaces-and-rank
# subject: Linear algebra
description: "Linear combinations, subspaces of ℝⁿ, span, linear independence, the Steinitz exchange lemma, bases and dimension, and the rank of a matrix: full column rank means that Ax = 0 only for x = 0, and a matrix and its transpose have the same rank."
---

Least-squares estimation asks for the parameters $x$ that best explain measurements $y \approx Ax$. Both derivations of the Kalman filter assume that the matrix $A$ has *full column rank*, which guarantees that different parameters predict different measurements, so that the measurements determine the parameters [@chiani-simple-derivation, Tool 1; @masnadi-shirazi-step-by-step, sec. 4.3]. This page defines rank, the standard way, as the dimension of the set of vectors that $A$ can produce, and proves the two facts about it that the derivations use: $A$ has full column rank exactly when $Ax = 0$ forces $x = 0$, and $A$ and $A^\top$ have the same rank. {topics}`Full column rank, Weighted least-squares estimate`

## Linear combinations and subspaces

(def-matrix-of-columns)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-matrix of columns
```
:::
::::

(def-linear-combination)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-linear combination
```
:::
::::

For example, the robot's state after half a second, $\begin{bmatrix} d + 0.5 \dot d \\ \dot d \end{bmatrix} = d \begin{bmatrix} 1 \\ 0 \end{bmatrix} + \dot d \begin{bmatrix} 0.5 \\ 1 \end{bmatrix}$, is a linear combination of the columns of $F$. In general, the $i$-th coordinate of $\sum_j c_j v_j$ is $\sum_j (v_j)_i c_j$, so

$$\sum_{j = 1}^k c_j v_j = \begin{bmatrix} v_1 & \cdots & v_k \end{bmatrix} c, \qquad\text{and}\qquad A x = \sum_{j = 1}^n x_j a_j$$

for a matrix $A$ with columns $a_1, \ldots, a_n$, by the definition of the {term}`matrix-vector product`.

(def-subspace)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-subspace
```
:::
::::

(def-span)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-span
```
:::
::::

(def-column-space)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-column space
```
:::
::::

For example, the span of $\begin{bmatrix} 1 \\ 0 \end{bmatrix}$ in $\mathbb R^2$ is the horizontal axis, a subspace; the span of $e_1, \ldots, e_n$ is all of $\mathbb R^n$, by part 2 of the [Laws of the identity matrix](#theorem-identity-matrix-laws); and the column space of $H = \begin{bmatrix} 1 & 0 \end{bmatrix}$ is $\mathbb R^1$. Every span is a subspace, since sums and scalar multiples of linear combinations of $v_1, \ldots, v_k$ are again such combinations, by part 2 of the [Laws of products](#theorem-matrix-multiplication-laws) applied to $\begin{bmatrix} v_1 & \cdots & v_k \end{bmatrix} c$.

## Linear independence

(def-linearly-independent)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-linearly independent
```
:::
::::

For example, the columns of $F$ are linearly independent: $c_1 \begin{bmatrix} 1 \\ 0 \end{bmatrix} + c_2 \begin{bmatrix} 0.5 \\ 1 \end{bmatrix} = 0$ gives $c_2 = 0$ from the second coordinate and then $c_1 = 0$. The vectors $\begin{bmatrix} 1 \\ 2 \end{bmatrix}$ and $\begin{bmatrix} 2 \\ 4 \end{bmatrix}$ are not, since $2 \begin{bmatrix} 1 \\ 2 \end{bmatrix} - \begin{bmatrix} 2 \\ 4 \end{bmatrix} = 0$.

A system of linear equations with more unknowns than equations always has a solution other than $0$. This is the engine of the theory of dimension.

(lemma-homogeneous-systems)=
::::{prf:lemma} More unknowns than equations {topics}`Linear system; with more unknowns than equations`
:enumerated: false

For {term}`natural numbers <Natural number>` $l < k$ and every {term}`matrix` $B \in \mathbb R^{l \times k}$, some vector $x \in \mathbb R^k$ with $x \neq 0$ has $Bx = 0$ ({term}`matrix-vector product`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By induction on $l$, for all $k > l$ at once. For $l = 0$, $B$ has no rows, so $x := e_1$ works ({term}`standard basis vector`). Suppose the lemma holds for $l$, and let $B \in \mathbb R^{(l + 1) \times k}$ with $k > l + 1$. If the first row of $B$ is zero, the other $l$ rows form a matrix with fewer rows than columns, and the induction hypothesis gives $x \neq 0$ that solves all $l + 1$ equations. Otherwise some $B_{1j} \neq 0$. For a vector $y \in \mathbb R^k$ with $y_j = 0$, let $\varphi(y) := y - \frac{B_1^\top y}{B_{1j}} e_j$, where $B_1^\top y := \sum_i B_{1i} y_i$ is the first row's dot product with $y$. Then the first coordinate of $B \varphi(y)$ is $0$. The vectors $y$ with $y_j = 0$ are described by their $k - 1$ other coordinates, and the other $l$ coordinates of $B\varphi(y)$ are linear in those, so they are given by a matrix $B' \in \mathbb R^{l \times (k - 1)}$, with $l < k - 1$. The induction hypothesis gives $y \neq 0$ with $y_j = 0$ and $B \varphi(y) = 0$, and $x := \varphi(y) \neq 0$ because its coordinates other than the $j$-th are those of $y$. The algebra uses the laws of [ℝ as an ordered field](#interface-real-ordered-field) and the [Laws of products](#theorem-matrix-multiplication-laws).
:::
::::

(theorem-steinitz-exchange)=
::::{prf:theorem} Steinitz exchange lemma {topics}`Steinitz exchange lemma, Span`
:enumerated: false

If vectors $v_1, \ldots, v_k \in \mathbb R^n$ are {term}`linearly independent` and each of them is in the {term}`span` of vectors $w_1, \ldots, w_l \in \mathbb R^n$, then $k \le l$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Write $v_i = \sum_{j = 1}^l C_{ji} w_j$, for a matrix $C \in \mathbb R^{l \times k}$ ({term}`linear combination`). If $l < k$, [More unknowns than equations](#lemma-homogeneous-systems) gives $x \neq 0$ with $Cx = 0$. Then

$$\sum_{i = 1}^k x_i v_i = \begin{bmatrix} w_1 & \cdots & w_l \end{bmatrix} C x = 0,$$

by part 1 of the [Laws of products](#theorem-matrix-multiplication-laws), since $\begin{bmatrix} v_1 & \cdots & v_k \end{bmatrix} = \begin{bmatrix} w_1 & \cdots & w_l \end{bmatrix} C$ column by column ({term}`matrix of columns`). This contradicts the independence of $v_1, \ldots, v_k$.
:::
::::

## Bases and dimension

(def-basis)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-basis
```
:::
::::

For example, $e_1, \ldots, e_n$ is a basis of $\mathbb R^n$, the columns of $F$ are another basis of $\mathbb R^2$, and the empty list is a basis of the subspace $\{0\}$.

(theorem-dimension)=
::::{prf:theorem} Dimension
:enumerated: false

Let $V$ be a {term}`subspace` of $\mathbb R^n$.

1. $V$ has a {term}`basis`, and every two bases of $V$ have the same number of vectors, which is at most $n$.
2. If $W$ is a subspace of $\mathbb R^n$ with $V \subseteq W$, then a basis of $V$ has at most as many vectors as a basis of $W$; if the two bases have the same number of vectors, then $V = W$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Every {term}`linearly independent` list in $V$ lies in $\mathbb R^n$, the {term}`span` of $e_1, \ldots, e_n$, so it has at most $n$ vectors, by the [Steinitz exchange lemma](#theorem-steinitz-exchange).

*Existence.* Let $S$ be the set of the natural numbers $k$ such that $V$ contains $k$ linearly independent vectors. It contains $0$ and no number above $n$. By the [Least element principle](#lemma-least-element-principle), the set of natural numbers not in $S$ has a least element, which is not $0$, so it is $k_0 + 1$ for some $k_0 \in S$. Take $k_0$ linearly independent vectors in $V$. They span $V$: if some $v \in V$ were not in their span, then $v$ together with them would be linearly independent (in a vanishing combination, the coefficient of $v$ is $0$, since otherwise $v$ would be in the span, and then the other coefficients are $0$), so $k_0 + 1 \in S$. So they form a basis.

*Equal sizes.* If $v_1, \ldots, v_k$ and $w_1, \ldots, w_l$ are bases of $V$, then the Steinitz exchange lemma gives $k \le l$ and $l \le k$.

*Part 2.* A basis of $V$ is linearly independent and lies in $W$, the span of a basis of $W$, so the Steinitz exchange lemma applies. Suppose that both bases have $k$ vectors, but that some $w \in W$ is not in $V$, the span of the basis of $V$. Then this basis and $w$ together are $k + 1$ linearly independent vectors in $W$, as in the proof of existence, which contradicts the Steinitz exchange lemma.
:::
::::

(def-dimension)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-dimension
```
:::
::::

[Dimension](#theorem-dimension) is what makes $\dim V$ a single number. For example, $\dim \mathbb R^n = n$, a line through $0$ has dimension $1$, and $\dim \{0\} = 0$.

## Rank

(def-rank)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rank
```
:::
::::

(def-full-column-rank)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-full column rank
```
:::
::::

(def-full-row-rank)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-full row rank
```
:::
::::

For example, $F$ has rank $2$, full column rank and full row rank; $H = \begin{bmatrix} 1 & 0 \end{bmatrix}$ has rank $1$ and full row rank, but not full column rank, since $H \begin{bmatrix} 0 \\ 1 \end{bmatrix} = 0$: a position sensor alone cannot tell velocities apart. The stacked matrix $\begin{bmatrix} I_2 \\ H \end{bmatrix}$ of the Kalman derivation has full column rank, since its first two rows already force $x = 0$ when it sends $x$ to $0$.

(theorem-rank)=
::::{prf:theorem} Rank {topics}`Linearly independent`
:enumerated: false

For every {term}`matrix` $A \in \mathbb R^{m \times n}$ ({term}`rank`, {term}`full column rank`, {term}`full row rank`, {term}`matrix transpose`):

1. $\operatorname{rank} A \le n$ and $\operatorname{rank} A \le m$;
2. $A$ has full column rank exactly when its columns are {term}`linearly independent`, which holds exactly when $Ax = 0$ only for $x = 0$;
3. $\operatorname{rank} A^\top = \operatorname{rank} A$, so $A$ has full column rank exactly when $A^\top$ has full row rank.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $a_1, \ldots, a_n$ be the columns of $A$, so that $Ax = \sum_j x_j a_j$ ({term}`linear combination`), and $C := \operatorname{col} A$ ({term}`column space`).

*Part 1.* $C$ is the {term}`span` of $n$ vectors and a {term}`subspace` of $\mathbb R^m$, so a {term}`basis` of $C$ has at most $n$ vectors by the [Steinitz exchange lemma](#theorem-steinitz-exchange), and at most $m$ by [Dimension](#theorem-dimension).

*Part 2.* The columns are independent exactly when $\sum_j x_j a_j = 0$ only for $x = 0$, which is the last condition. If they are independent, they form a basis of $C$, so $\dim C = n$. Conversely, suppose that $\dim C = n$ but some $x \neq 0$ has $\sum_j x_j a_j = 0$. Pick $j$ with $x_j \neq 0$; then $a_j = -\sum_{i \neq j} (x_i / x_j) a_i$, so $C$ is the span of the $n - 1$ columns other than $a_j$. A basis of $C$ has $n$ independent vectors in that span, which contradicts the Steinitz exchange lemma.

*Part 3.* Let $r := \operatorname{rank} A$ and let $c_1, \ldots, c_r$ be a basis of $C$, with $K := \begin{bmatrix} c_1 & \cdots & c_r \end{bmatrix} \in \mathbb R^{m \times r}$ ({term}`matrix of columns`). Each $a_j$ is $K b_j$ for some $b_j \in \mathbb R^r$; with $B := \begin{bmatrix} b_1 & \cdots & b_n \end{bmatrix}$, $A = KB$, by part 5 of the [Laws of products](#theorem-matrix-multiplication-laws) and part 3 of the [Laws of the identity matrix](#theorem-identity-matrix-laws). By part 2 of the [Laws of the transpose](#theorem-transpose-laws), $A^\top = B^\top K^\top$, so every column of $A^\top$ is $B^\top$ times a vector, hence in the span of the $r$ columns of $B^\top$. A basis of $\operatorname{col} A^\top$ lies in that span, so $\operatorname{rank} A^\top \le r$ by the Steinitz exchange lemma. Applied to $A^\top$, whose transpose is $A$ by part 1 of the Laws of the transpose, the same argument gives $r \le \operatorname{rank} A^\top$.
:::
::::
