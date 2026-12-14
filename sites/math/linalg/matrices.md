---
title: "Vectors and matrices"
---

Mathlib's matrices are functions of two indices, and its vectors are functions of one. All their products are built from one operation, the dot product, which is a {term}`finite sum`. This page defines them and proves the laws that the [Schur complement](schur.md) needs: associativity, the identity matrix, transposes and inverses. The entries lie in a {term}`commutative ring` $\alpha$, and every law below holds in every commutative ring, so it holds for real matrices, since $\mathbb R$ is an [ordered field](#if-rfield) and so a commutative ring. Mathlib proves most of them under weaker assumptions, such as a semiring that need not be commutative. Where Mathlib's statements also ask for decidable equality on the indices, which its definition by cases needs, this chapter leaves the hypothesis out: by [Definition by cases](#if-cases), `if p then a else b` is defined for every statement $p$.

## Matrices and the dot product (Mathlib)

(def-matrix)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-matrix)
:::
::::

(def-transpose)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-matrix transpose
```
:::
::::

(def-dot)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-dot product
```
:::
::::

(thm-dot)=
::::{prf:theorem} dotProduct_comm, add_dotProduct, dotProduct_add, neg_dotProduct, dotProduct_neg, sub_dotProduct, dotProduct_sub, dotProduct_zero, dotProduct_assoc
:enumerated: false

For a {term}`finite <Finite set>` type $m$ and vectors $u, v, w : m \to \alpha$ over a {term}`commutative ring` ({term}`dot product`):

1. $v \dotv w = w \dotv v$;
2. $(u + v) \dotv w = u \dotv w + v \dotv w$ and $u \dotv (v + w) = u \dotv v + u \dotv w$;
3. $(-v) \dotv w = -(v \dotv w)$, $v \dotv (-w) = -(v \dotv w)$, $(u - v) \dotv w = u \dotv w - v \dotv w$ and $u \dotv (v - w) = u \dotv v - u \dotv w$;
4. $v \dotv 0 = 0$;
5. for a finite type $n$, $u : m \to \alpha$, $M : m \to n \to \alpha$ and $w : n \to \alpha$: $(j \mapsto u \dotv (i \mapsto M\,i\,j)) \dotv w = u \dotv (i \mapsto M\,i \dotv w)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Each side is a {term}`finite sum`, and each law follows from a law of the ring applied to every term, with part 5 of the [laws of finite sums](#if-fsum) (`Finset.sum_congr`), and then another of those laws. The vectors are added, negated and subtracted entry by entry ({term}`matrix <Matrix>`). Rewriting uses the [laws of equality](#if-eq).

*Part 1*: $v\,i \cdot w\,i = w\,i \cdot v\,i$ by commutativity of $\cdot$.

*Part 2*: $(u\,i + v\,i) \cdot w\,i = u\,i \cdot w\,i + v\,i \cdot w\,i$ by distributivity, and then `sum_add_distrib` splits the sum. The second law is the same with distributivity on the other side.

*Part 3*: $(-v\,i) \cdot w\,i = -(v\,i \cdot w\,i)$ and $v\,i \cdot (-w\,i) = -(v\,i \cdot w\,i)$, laws of every ring (`neg_mul`, `mul_neg`), and then `sum_neg_distrib`. For the differences, Mathlib rewrites $x - y = x + -y$ and applies parts 2 and 3.

*Part 4*: $v\,i \cdot 0 = 0$, and then `sum_const_zero`.

*Part 5* (`dotProduct_assoc`). The left side is $\sum_j (\sum_i u\,i \cdot M\,i\,j) \cdot w\,j$, which is $\sum_j \sum_i (u\,i \cdot M\,i\,j) \cdot w\,j$ by `sum_mul`. The right side is $\sum_i u\,i \cdot \sum_j M\,i\,j \cdot w\,j$, which is $\sum_i \sum_j u\,i \cdot (M\,i\,j \cdot w\,j)$ by `mul_sum`. The terms agree by associativity of $\cdot$, and `sum_comm` exchanges the order of the two sums.
:::
::::

## Products of matrices (Mathlib)

A matrix acts on a column vector on its right and on a row vector on its left, and two matrices multiply by taking dot products of rows with columns.

(def-matmul)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-matrix multiplication
```
:::
::::

(thm-matmul)=
::::{prf:theorem} Matrix.mul_assoc, Matrix.vecMul_vecMul, Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, Matrix.add_vecMul, Matrix.vecMul_add, Matrix.vecMul_sub
:enumerated: false

For {term}`matrices <Matrix>` and vectors over a {term}`commutative ring`, with {term}`finite <Finite set>` types of indices wherever a sum is taken ({term}`matrix multiplication`):

1. $(L * M) * N = L * (M * N)$, $(v \vecmul M) \vecmul N = v \vecmul (M * N)$ and $M *ᵥ (N *ᵥ v) = (M * N) *ᵥ v$;
2. $v \dotv (A *ᵥ w) = (v \vecmul A) \dotv w$;
3. $(x + y) \vecmul A = x \vecmul A + y \vecmul A$, $x \vecmul (A + B) = x \vecmul A + x \vecmul B$ and $x \vecmul (A - B) = x \vecmul A - x \vecmul B$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Two vectors are equal when their entries are, and so are two matrices, by [function extensionality](#if-funext) (`Matrix.ext`). Each entry is a {term}`dot product`, and the [dot product laws](#thm-dot) give each part. Rewriting uses the [laws of equality](#if-eq).

*Part 1.* The entry of $(L * M) * N$ at $(i, k)$ is $(j \mapsto (l \mapsto L\,i\,l) \dotv (l \mapsto M\,l\,j)) \dotv (j \mapsto N\,j\,k)$, and the entry of $L * (M * N)$ is $(l \mapsto L\,i\,l) \dotv (l \mapsto (j \mapsto M\,l\,j) \dotv (j \mapsto N\,j\,k))$. They are equal by `dotProduct_assoc`, part 5 of the dot product laws, and so are the entries in the two other laws.

*Part 2.* Mathlib writes out both sides as double sums and applies `mul_sum`, `sum_mul`, associativity of $\cdot$ and `sum_comm` ([laws of finite sums](#if-fsum)), which is the computation of `dotProduct_assoc` with $u := v$ and $M := A$.

*Part 3.* The entry at $j$ of $(x + y) \vecmul A$ is $(x + y) \dotv (i \mapsto A\,i\,j)$, which splits by `add_dotProduct`. The other two laws split the second argument of the dot product with `dotProduct_add` and `dotProduct_sub`, since $(A + B)$ and $(A - B)$ have the entries $A\,i\,j + B\,i\,j$ and $A\,i\,j - B\,i\,j$.
:::
::::

The identity matrix is the diagonal matrix with $1$ on the diagonal. Its products leave every matrix unchanged, because in each sum only the term on the diagonal survives.

(def-diag)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-identity matrix
```
:::
::::

(thm-matone)=
::::{prf:theorem} Matrix.diagonal_mul, Matrix.mul_diagonal, Matrix.one_mul, Matrix.mul_one
:enumerated: false

For {term}`matrices <Matrix>` over a {term}`commutative ring`, with {term}`finite <Finite set>` types of indices: $(\mathtt{diagonal}\,d * M)\,i\,j = d\,i \cdot M\,i\,j$ and $(M * \mathtt{diagonal}\,d)\,i\,j = M\,i\,j \cdot d\,j$, so $1 * M = M$ and $M * 1 = M$ ({term}`identity matrix`, {term}`matrix multiplication`).

:::{prf:proof}
:enumerated: false
:class: dropdown

The entry $(\mathtt{diagonal}\,d * M)\,i\,j$ is $\sum_k (\text{if } i = k \text{ then } d\,i \text{ else } 0) \cdot M\,k\,j$. Each term is $\text{if } i = k \text{ then } d\,k \cdot M\,k\,j \text{ else } 0$: either $i = k$ or $i \ne k$, by [Excluded middle](#if-em), and by [Definition by cases](#if-cases) both sides are $d\,i \cdot M\,k\,j$ in the first case and $0 \cdot M\,k\,j = 0$ in the second. Part 5 of the [laws of finite sums](#if-fsum) (`Finset.sum_congr`) rewrites each term, and [Picking one term](#if-sumpick) (`Fintype.sum_ite_eq`) leaves the term at $k = i$, which is $d\,i \cdot M\,i\,j$. Mathlib reaches the same term with `Finset.sum_eq_single`. The second law is the same, with `Fintype.sum_ite_eq'` and $M\,i\,k \cdot (\text{if } k = j \text{ then } d\,k \text{ else } 0)$.

The identity matrix is `diagonal (fun _ ↦ 1)` by definition, so the entries of $1 * M$ and $M * 1$ are $1 \cdot M\,i\,j$ and $M\,i\,j \cdot 1$, which are $M\,i\,j$ by the laws of the ring, and [function extensionality](#if-funext) gives $1 * M = M$ and $M * 1 = M$. Rewriting uses the [laws of equality](#if-eq).
:::
::::

## Transposes (Mathlib)

Transposing exchanges rows and columns. It reverses the order of a product, and it turns a row vector times a matrix into the transposed matrix times a column vector.

(thm-transpose)=
::::{prf:theorem} Matrix.transpose_transpose, Matrix.transpose_mul, Matrix.transpose_one, Matrix.transpose_add, Matrix.transpose_sub, Matrix.vecMul_transpose, Matrix.mulVec_transpose
:enumerated: false

For {term}`matrices <Matrix>` over a {term}`commutative ring`, with {term}`finite <Finite set>` types of indices wherever a sum is taken ({term}`matrix transpose`, {term}`matrix multiplication`):

1. $(M^\top)^\top = M$, $(M + N)^\top = M^\top + N^\top$ and $(M - N)^\top = M^\top - N^\top$;
2. $(M * N)^\top = N^\top * M^\top$, and $1^\top = 1$ ({term}`identity matrix`);
3. $x \vecmul A^\top = A *ᵥ x$ and $A^\top *ᵥ x = x \vecmul A$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Each law compares entries, by [function extensionality](#if-funext), and rewriting uses the [laws of equality](#if-eq).

*Part 1* holds entry by entry by the definitions: $(M^\top)^\top\,i\,j \equiv M^\top\,j\,i \equiv M\,i\,j$, and $(M + N)^\top\,i\,j \equiv M\,j\,i + N\,j\,i$, and likewise for $-$.

*Part 2.* The entry of $(M * N)^\top$ at $(i, k)$ is $(j \mapsto M\,k\,j) \dotv (j \mapsto N\,j\,i)$, and the entry of $N^\top * M^\top$ is the same dot product with its two vectors exchanged, so `dotProduct_comm`, part 1 of the [dot product laws](#thm-dot), proves it. The entry of $1^\top$ at $(i, j)$ is $\text{if } j = i \text{ then } 1 \text{ else } 0$, and the entry of $1$ is $\text{if } i = j \text{ then } 1 \text{ else } 0$. Mathlib proves $(\mathtt{diagonal}\,v)^\top = \mathtt{diagonal}\,v$ by cases on whether $i = j$, by [Excluded middle](#if-em), with [Definition by cases](#if-cases): if $i = j$, both are $v\,i$; if not, then $j \ne i$ as well, since $j = i$ would give $i = j$ by the [laws of equality](#if-eq), and both are $0$.

*Part 3.* The entry of $x \vecmul A^\top$ at $i$ is $x \dotv (j \mapsto A\,i\,j)$, and the entry of $A *ᵥ x$ is $(j \mapsto A\,i\,j) \dotv x$, which are equal by `dotProduct_comm`. The second law is the same.
:::
::::

## Inverses (Mathlib)

A square matrix may have an inverse. Mathlib's `A⁻¹` is defined for every square matrix, through the determinant and the adjugate matrix, and it is an inverse when the determinant is invertible. When an inverse is given as data, by the class below, Mathlib writes it `⅟A`, and `Matrix.invOf_eq_nonsing_inv` proves that `⅟A = A⁻¹`. This chapter uses `⅟A`, so that it needs neither determinants nor adjugates.

(def-invertible)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-invertible element
```
:::
::::

An inverse is unique: a matrix $C$ with $C * A = 1$ is `⅟A`. So the inverse of a symmetric matrix is symmetric, because its transpose is another inverse.

(lem-invof)=
::::{prf:lemma} invOf_eq_left_inv, Matrix.transpose_invOf
:enumerated: false

For a square {term}`matrix <Matrix>` $A$ over a {term}`commutative ring`, with a {term}`finite <Finite set>` type of indices, and an instance of `Invertible A` ({term}`invertible element`):

1. every matrix $C$ with $C * A = 1$ is `⅟A`;
2. if $A^\top = A$, then $(\invof A)^\top = \invof A$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* Mathlib proves `invOf_eq_left_inv` in every monoid, and the square matrices are one by [Matrix.mul_assoc](#thm-matmul) and [Matrix.one_mul and Matrix.mul_one](#thm-matone). The argument, rewriting with the [laws of equality](#if-eq), is

$$C = C * 1 = C * (A * \invof A) = (C * A) * \invof A = 1 * \invof A = \invof A,$$

using $A * \invof A = 1$ from the instance and $C * A = 1$.

*Part 2.* Mathlib proves $(\invof A)^\top = \invof (A^\top)$ (`Matrix.transpose_invOf`) for every instance of `Invertible Aᵀ`, and when $A^\top = A$ this is the claim. Directly: by part 1 it suffices that $(\invof A)^\top * A = 1$. Since $A = A^\top$, the left side is $(\invof A)^\top * A^\top = (A * \invof A)^\top = 1^\top = 1$, by `transpose_mul` and `transpose_one` in the [transpose laws](#thm-transpose).
:::
::::
