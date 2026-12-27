---
title: "Row reduction"
subtitle: Elementary row operations, Gaussian elimination, and the solutions of a linear system
label: page-row-reduction
# subject: Linear algebra
description: "Elementary row operations and elementary matrices; Gaussian elimination, which brings every matrix to exactly one reduced row echelon form; reading the rank, a basis of the column space and all solutions of a linear system from it; and computing inverses, with every invertible matrix a product of elementary matrices."
---

To solve a system of linear equations by hand, we add multiples of one equation to another until each equation contains one unknown that no other equation contains. This page turns that habit into a method that always ends, called *Gaussian elimination*. The method finds every solution of $Ax = b$, or shows that there is none. It also computes the rank of a matrix, a basis of its column space, and the inverse of an invertible matrix. {topics}`Linear system; solving`

## Row operations

The equations of a system $Ax = b$ are the rows of the matrix $\begin{bmatrix} A & b \end{bmatrix}$. Three operations on its rows change the equations and keep their solutions.

(def-elementary-row-operation)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-elementary row operation
```
:::
::::

(def-elementary-matrix)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-elementary matrix
```
:::
::::

For example, adding $-3$ times the first row to the second takes $\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$ to $\begin{bmatrix} 1 & 2 \\ 0 & -2 \end{bmatrix}$. The same operation takes $I_2$ to the elementary matrix $E = \begin{bmatrix} 1 & 0 \\ -3 & 1 \end{bmatrix}$, and $E \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} = \begin{bmatrix} 1 & 2 \\ 0 & -2 \end{bmatrix}$. This holds in general: a row operation is multiplication by its elementary matrix from the left.

(lemma-row-operations)=
::::{prf:lemma} Row operations {topics}`Elementary matrix; laws, Linear system; keeping its solutions`
:enumerated: false

1. If an {term}`elementary row operation` takes $I_m$ to $E$, then it takes every $A \in \mathbb R^{m \times n}$ to $EA$ ({term}`identity matrix`, {term}`matrix multiplication`).
2. Every {term}`elementary matrix` is {term}`invertible <Invertible matrix>`, and its inverse is an elementary matrix ({term}`inverse matrix`).
3. If finitely many elementary row operations take $\begin{bmatrix} A & b \end{bmatrix}$ to $\begin{bmatrix} A' & b' \end{bmatrix}$, for $b, b' \in \mathbb R^m$, then $Ax = b$ and $A'x = b'$ have the same solutions $x$ ({term}`block matrix`, {term}`matrix-vector product`).

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* The $i$-th row of $EA$ is $\sum_k E_{ik} \, (\text{row } k \text{ of } A)$, by the definition of the product. If row $i$ of $E$ is $e_i^\top$, $e_k^\top$, $c e_i^\top$ or $e_i^\top + c e_k^\top$, then row $i$ of $EA$ is row $i$ of $A$, row $k$, $c$ times row $i$, or row $i$ plus $c$ times row $k$, by [Picking one term](#interface-picking-one-term) and the [laws of finite sums](#interface-finite-sum-laws). These are the rows that the three operations make.

*Part 2.* Each operation is undone by an operation of the same kind: exchanging the same rows, multiplying by $1/c$, or adding $-c$ times the same row. So if $E'$ is the elementary matrix of the operation that undoes $E$, then $E'E = I_m$ and $E E' = I_m$, by part 1.

*Part 3.* It suffices to treat one operation, with the elementary matrix $E$. By part 1, and column by column, $A' = EA$ and $b' = Eb$. If $Ax = b$, then $A'x = EAx = Eb = b'$. Conversely, multiply by $E^{-1}$. This uses the [Laws of products](#theorem-matrix-multiplication-laws).
:::
::::

## Gaussian elimination

The method aims at a matrix from which the solutions can be read off.

(def-reduced-row-echelon-form)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-reduced row echelon form
```
:::
::::

For example, $\begin{bmatrix} 1 & 2 & 0 & 3 \\ 0 & 0 & 1 & 4 \\ 0 & 0 & 0 & 0 \end{bmatrix}$ is in reduced row echelon form, with the pivot columns $1$ and $3$. The system $Rx = 0$ for this matrix says that $x_1 = -2 x_2 - 3 x_4$ and $x_3 = -4 x_4$. The coordinates $x_2$ and $x_4$ of the other columns can be chosen freely, and they determine the rest.

(theorem-gaussian-elimination)=
::::{prf:theorem} Gaussian elimination {topics}`Gaussian elimination`
:enumerated: false

For every {term}`matrix` $A \in \mathbb R^{m \times n}$, finitely many {term}`elementary row operations <Elementary row operation>` take $A$ to a matrix in {term}`reduced row echelon form`. This matrix and its pivot columns are the same for every choice of the operations.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Existence.* We use induction on $n$. For $n = 0$ there is nothing to do. For $n + 1$ columns, the induction hypothesis gives operations that bring the first $n$ columns to reduced row echelon form, with $r$ pivot columns. Apply them to the whole matrix, and let $c$ be its last column afterwards. If $c_i = 0$ for every $i > r$, the matrix is in reduced row echelon form, with the same pivot columns. Otherwise some $c_i \neq 0$ with $i > r$. Exchange the rows $i$ and $r + 1$, multiply row $r + 1$ by the inverse of its last entry, and add multiples of it to the other rows, so that the last column becomes $e_{r + 1}$. The rows after the $r$-th are zero in the first $n$ columns, so these operations don't change the first $n$ columns. The result is in reduced row echelon form, with the additional pivot column $n + 1$.

*Uniqueness.* Let $A$ be taken to $R$, with the pivot columns $j_1 < \cdots < j_r$. By part 3 of [Row operations](#lemma-row-operations), $Ax = 0$ exactly when $Rx = 0$. So a {term}`linear combination` of the columns of $A$ is $0$ exactly when the combination of the columns of $R$ with the same coefficients is $0$. The columns of $R$ before the $j_i$-th have $i$-th coordinate $0$, so $e_i$ is not in their {term}`span`. A column $j$ of $R$ that is not a pivot column is a combination of the pivot columns before it: its coordinate $i$ is $0$ when $j < j_i$ and when $i > r$, so it is $\sum_{i : j_i < j} R_{ij} e_i$. So the pivot columns are the numbers $j$ such that the $j$-th column of $A$ is not in the span of the columns of $A$ before it, and they depend on $A$ only. For the other $j$, the $j$-th column of $A$ is $\sum_{i : j_i < j} R_{ij} a_{j_i}$, where $a_1, \ldots, a_n$ are the columns of $A$. The columns $a_{j_1}, \ldots, a_{j_r}$ are {term}`linearly independent`, since $e_1, \ldots, e_r$ are, so these coefficients depend on $A$ only. Hence so does $R$.
:::
::::

So we can speak of *the* reduced row echelon form of $A$. For example, for $A = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$ the operations give, one after the other, $\begin{bmatrix} 1 & 2 \\ 0 & -2 \end{bmatrix}$, $\begin{bmatrix} 1 & 2 \\ 0 & 1 \end{bmatrix}$ and $\begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$.

(theorem-reading-off-solutions)=
::::{prf:theorem} Reading a reduced matrix {topics}`Linear system; all solutions, Rank; by row reduction, Null space; by row reduction, Column space; by row reduction`
:enumerated: false

Let $A \in \mathbb R^{m \times n}$ have the {term}`reduced row echelon form` $R$, with the pivot columns $j_1 < \cdots < j_r$.

1. $\operatorname{rank} A = r$, and the $j_1$-th, …, $j_r$-th columns of $A$ are a {term}`basis` of the {term}`column space` of $A$ ({term}`rank`).
2. For every choice of real numbers $x_j$ for the $n - r$ numbers $j$ that are not pivot columns, exactly one $x \in \mathbb R^n$ with these coordinates has $Ax = 0$ ({term}`matrix-vector product`).
3. For $b \in \mathbb R^m$, let the same operations take $b$ to $b'$. Some $x$ has $Ax = b$ exactly when $b'_i = 0$ for every $i > r$. Then one solution has $x_{j_i} = b'_i$ for $i \le r$ and all its other coordinates $0$, and the other solutions are its sums with the $x$ of part 2.

:::{prf:proof}
:enumerated: false
:class: dropdown

By part 3 of [Row operations](#lemma-row-operations), $Ax = b$ and $Rx = b'$ have the same solutions. For $i \le r$, the $i$-th equation of $Rx = b'$ is $x_{j_i} + \sum_j R_{ij} x_j = b'_i$, where $j$ runs over the numbers that are not pivot columns, and for $i > r$ it is $0 = b'_i$.

*Part 2.* For $b = 0$, also $b' = 0$, and the equations give each $x_{j_i}$ from the chosen coordinates.

*Part 3.* The equations for $i > r$ say when a solution exists, and then the given $x$ satisfies the others. If $Ax = b$, then $Ay = b$ exactly when $A(y - x) = 0$, by the [Laws of products](#theorem-matrix-multiplication-laws).

*Part 1.* The proof of uniqueness in [Gaussian elimination](#theorem-gaussian-elimination) shows that these $r$ columns of $A$ are {term}`linearly independent`, and that every other column of $A$ is in their {term}`span`. So they are a basis of the column space.
:::
::::

By part 2, the {term}`null space` has $n - r$ free coordinates, in agreement with the [rank–nullity theorem](#theorem-rank-nullity).

## Inverses by row reduction

(theorem-row-reduction-of-invertible-matrices)=
::::{prf:theorem} Row reduction of invertible matrices {topics}`Invertible matrix; by row reduction, Inverse matrix; computing, Elementary matrix; and invertible matrices`
:enumerated: false

For $A \in \mathbb R^{n \times n}$, the following are equivalent: $A$ is {term}`invertible <Invertible matrix>`; the {term}`reduced row echelon form` of $A$ is $I_n$; $A$ is a product of finitely many {term}`elementary matrices <Elementary matrix>`. If they hold, the {term}`elementary row operations <Elementary row operation>` that take $A$ to $I_n$ take $I_n$ to $A^{-1}$ ({term}`inverse matrix`, {term}`identity matrix`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $R$ be the reduced row echelon form of $A$, with $r$ pivot columns. By part 1 of [Row operations](#lemma-row-operations), $R = E_k \cdots E_1 A$, for the elementary matrices $E_1, \ldots, E_k$ of the operations.

If $A$ is invertible, then $r = \operatorname{rank} A = n$, by part 1 of [Reading a reduced matrix](#theorem-reading-off-solutions) and [Tests for invertibility](#theorem-invertible-matrices) ({term}`rank`). So every column is a pivot column, and $R = I_n$. If $R = I_n$, then $A = E_1^{-1} \cdots E_k^{-1}$, a product of elementary matrices, by part 2 of Row operations and part 3 of [Laws of the inverse](#lemma-inverse-laws). A product of elementary matrices is invertible, by the same two parts.

If they hold, then $E_k \cdots E_1 A = I_n$, so $A^{-1} = E_k \cdots E_1 = E_k \cdots E_1 I_n$, by part 1 of Laws of the inverse. This is the result of the operations on $I_n$.
:::
::::

In practice, we write $\begin{bmatrix} A & I_n \end{bmatrix}$ and reduce it until the left half is $I_n$. The right half is then $A^{-1}$. For example,

$$\begin{bmatrix} 1 & 2 & 1 & 0 \\ 3 & 4 & 0 & 1 \end{bmatrix}, \quad \begin{bmatrix} 1 & 2 & 1 & 0 \\ 0 & -2 & -3 & 1 \end{bmatrix}, \quad \begin{bmatrix} 1 & 0 & -2 & 1 \\ 0 & 1 & 1.5 & -0.5 \end{bmatrix},$$

so $\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}^{-1} = \begin{bmatrix} -2 & 1 \\ 1.5 & -0.5 \end{bmatrix}$. If the left half can't be brought to $I_n$, the matrix has no inverse.
