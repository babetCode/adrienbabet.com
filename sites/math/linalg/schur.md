---
title: "The Schur complement"
---

A real symmetric matrix $M$ is positive semidefinite when its quadratic form $x \mapsto x \dotv M *ᵥ x$ never takes a negative value. This page proves the chapter's goal, Mathlib's `Matrix.PosDef.fromBlocks₂₂`: if $D$ is positive definite and invertible, then the block matrix $\begin{pmatrix} A & B \\ B^\top & D \end{pmatrix}$ is positive semidefinite exactly when its Schur complement $A - B * \invof D * B^\top$ is. The proof completes the square in the quadratic form of the block matrix, first with the invertible block on top, and then moves that block to the bottom by swapping the blocks.

## Positive semidefinite matrices (Mathlib)

Mathlib states its definitions for matrices whose entries lie in an ordered ring with a `star` operation, for the complex numbers, where $M^{\mathsf H}$ conjugates each entry. On $\mathbb R$, `star` is the identity, so $M^{\mathsf H} = M^\top$, and this chapter writes $M^\top$.

(def-hermitian)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-hermitian matrix
```
:::
::::

The next two definitions are stated for a finite type of indices. Mathlib's own definitions also cover infinite index types, by quantifying over the vectors with finitely many nonzero entries. For a finite type of indices every vector is one of those, and `Matrix.posSemidef_iff_dotProduct_mulVec` and `Matrix.posDef_iff_dotProduct_mulVec` turn Mathlib's definitions into these. The Lean file [SchurComplement.lean](../../static/data/math/SchurComplement.lean) checks that the two forms agree on real matrices, as `posSemidef_iff` and `posDef_iff`.

(def-psd)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-positive semidefinite matrix
```
:::
::::

(def-pd)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-positive definite matrix
```
:::
::::

(lem-pdpsd)=
::::{prf:lemma} Matrix.PosDef.posSemidef
:enumerated: false

Every {term}`positive definite matrix` is a {term}`positive semidefinite matrix`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $M$ be positive definite. It is symmetric by definition. For a vector $x$, Mathlib takes the cases $x = 0$ and $x \ne 0$ (`eq_or_ne`, an instance of [Classical.em](#thm-em)). If $x = 0$, then $M *ᵥ 0 = 0$ and $0 \dotv 0 = 0$, by `dotProduct_zero` in the [dot product laws](#thm-dot) applied to each entry and then to the whole, and $0 \le 0$ by reflexivity, from the [order on ℝ](#thm-rord). If $x \ne 0$, then $0 < x \dotv M *ᵥ x$, which gives $0 \le x \dotv M *ᵥ x$ (`le_of_lt`), since $a < b$ is $a \le b \land \lnot(b \le a)$ in the order on ℝ. Rewriting uses the [equality laws](#lem-eq).
:::
::::

## Symmetric block matrices (Mathlib)

A block matrix is symmetric when its diagonal blocks are and its two other blocks are transposes of each other. When the upper left block is symmetric and invertible, the block matrix is symmetric exactly when its Schur complement is.

(lem-symmblock)=
::::{prf:lemma} Matrix.isHermitian_conjTranspose_mul_mul, Matrix.isHermitian_fromBlocks_iff, Matrix.IsHermitian.fromBlocks₁₁
:enumerated: false

For real {term}`matrices <Matrix>` with {term}`finite types <Finite type>` of indices ({term}`Hermitian matrix`, {term}`block matrix`):

1. if $M^\top = M$, then $(B^\top * M * B)^\top = B^\top * M * B$;
2. $\mathtt{fromBlocks}\,A\,B\,C\,D$ is symmetric if and only if $A^\top = A$, $B^\top = C$, $C^\top = B$ and $D^\top = D$;
3. if $A^\top = A$ and $A$ is {term}`invertible <Invertible element>`, with decidable equality on its indices, then $\mathtt{fromBlocks}\,A\,B\,B^\top\,D$ is symmetric if and only if $D - B^\top * \invof A * B$ is.

:::{prf:proof}
:enumerated: false
:class: dropdown

The algebra of transposes is the [transpose laws](#thm-transpose), and rewriting uses the [equality laws](#lem-eq).

*Part 1.* By `transpose_mul` twice, $(B^\top * M * B)^\top = B^\top * M^\top * (B^\top)^\top$, which is $B^\top * M * B$ by $M^\top = M$ and `transpose_transpose`. Mathlib also uses [Matrix.mul_assoc](#thm-matmul) to group the products.

*Part 2.* By `fromBlocks_transpose` in the [block lemmas](#lem-blockt), the transpose is $\mathtt{fromBlocks}\,A^\top\,C^\top\,B^\top\,D^\top$, and by `fromBlocks_inj` it equals $\mathtt{fromBlocks}\,A\,B\,C\,D$ exactly when the four blocks do: $A^\top = A$, $C^\top = B$, $B^\top = C$ and $D^\top = D$.

*Part 3.* Let $S := B^\top * \invof A * B$. Since $A$ is symmetric, so is $\invof A$, by [Matrix.transpose_invOf](#lem-invof), and so $S$ is symmetric by part 1. By part 2, the block matrix is symmetric exactly when $A^\top = A$, $B^\top = B^\top$, $(B^\top)^\top = B$ and $D^\top = D$, and the first three hold, the second by `Eq.refl` and the third by `transpose_transpose`. If $D^\top = D$, then $(D - S)^\top = D^\top - S^\top = D - S$ by `transpose_sub`. Conversely, if $(D - S)^\top = D - S$, then $D = (D - S) + S$ (`sub_add_cancel`, a law of every ring, entry by entry), so $D^\top = (D - S)^\top + S^\top = (D - S) + S = D$ by `transpose_add`.
:::
::::

## Completing the square (Mathlib)

The quadratic form of the block matrix $\begin{pmatrix} A & B \\ B^\top & D \end{pmatrix}$ at the vector $(x, y)$ is $x A x + 2\,x B y + y D y$, written with the products of the next identity. When $A$ is invertible, the cross term $2\,x B y$ can be absorbed into the first term, by replacing $x$ with $x + \invof A B y$. What is left over is the quadratic form of the Schur complement $D - B^\top \invof A B$ at $y$. This is the matrix form of completing the square, $a x^2 + 2 b x y + d y^2 = a (x + \tfrac{b}{a} y)^2 + (d - \tfrac{b^2}{a}) y^2$.

(thm-schureq)=
::::{prf:theorem} Matrix.schur_complement_eq₁₁
:enumerated: false

For real {term}`matrices <Matrix>` $A$ : `Matrix m m ℝ`, $B$ : `Matrix m n ℝ` and $D$ : `Matrix n n ℝ`, with {term}`finite types <Finite type>` $m$ and $n$ and decidable equality on $m$, with $A$ {term}`invertible <Invertible element>` and $A^\top = A$, and for all vectors $x : m \to \mathbb R$ and $y : n \to \mathbb R$ ({term}`block matrix`, {term}`matrix multiplication`, {term}`dot product`):

$$\begin{aligned}
&(x ⊕ᵥ y) \vecmul \mathtt{fromBlocks}\,A\,B\,B^\top\,D \dotv (x ⊕ᵥ y) \\
&\quad = (x + v) \vecmul A \dotv (x + v) + y \vecmul (D - B^\top * \invof A * B) \dotv y,
\end{aligned}$$

where $v := (\invof A * B) *ᵥ y$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib's proof rewrites both sides with the lemmas below and then calls `abel`, a tactic that proves equations in commutative additive groups from their laws, which here are the laws of $\mathbb R$ from [the laws in Real.commRing](#thm-rring). The steps are these. Rewriting uses the [equality laws](#lem-eq).

*The vector $v$ completes the square:* $A *ᵥ v = B *ᵥ y$ and $v \vecmul A = B *ᵥ y$. By `mulVec_mulVec` and `mul_assoc` in the [product laws](#thm-matmul), $A *ᵥ v = (A * \invof A * B) *ᵥ y$, and $A * \invof A = 1$ by the {term}`invertible element`, so this is $(1 * B) *ᵥ y = B *ᵥ y$ by [Matrix.one_mul](#thm-matone). By `mulVec_transpose` in the [transpose laws](#thm-transpose), $v \vecmul A = A^\top *ᵥ v = A *ᵥ v$.

*Expanding the left side.* By [Matrix.vecMul_fromBlocks](#lem-blockvec), with [Sum.elim_comp_inl and Sum.elim_comp_inr](#lem-sumelim) for the halves of $x ⊕ᵥ y$, the row vector $(x ⊕ᵥ y) \vecmul \mathtt{fromBlocks}\,A\,B\,B^\top\,D$ is $(x \vecmul A + y \vecmul B^\top) ⊕ᵥ (x \vecmul B + y \vecmul D)$. By `sumElim_dotProduct_sumElim` and `add_dotProduct` in the [dot product laws](#thm-dot), the left side is

$$x \vecmul A \dotv x + y \vecmul B^\top \dotv x + x \vecmul B \dotv y + y \vecmul D \dotv y.$$

*Expanding the right side.* By `add_vecMul`, `vecMul_sub`, `add_dotProduct`, `dotProduct_add` and `sub_dotProduct`, and with $v \vecmul A = B *ᵥ y$, the right side is

$$\begin{aligned}
&x \vecmul A \dotv x + x \vecmul A \dotv v + B *ᵥ y \dotv x + B *ᵥ y \dotv v \\
&\quad + y \vecmul D \dotv y - y \vecmul (B^\top * \invof A * B) \dotv y.
\end{aligned}$$

*Matching the terms.* Three equations remain, each from the laws of products and transposes:

1. $x \vecmul A \dotv v = x \vecmul B \dotv y$: by `dotProduct_mulVec`, the left side is $x \dotv A *ᵥ v = x \dotv B *ᵥ y$, which is $x \vecmul B \dotv y$ by `dotProduct_mulVec` again.
2. $B *ᵥ y \dotv x = y \vecmul B^\top \dotv x$, since $B *ᵥ y = y \vecmul B^\top$ by `vecMul_transpose`.
3. $B *ᵥ y \dotv v = y \vecmul (B^\top * \invof A * B) \dotv y$: with $B *ᵥ y = y \vecmul B^\top$, `dotProduct_mulVec` turns the left side into $(y \vecmul B^\top) \vecmul (\invof A * B) \dotv y$, and `vecMul_vecMul` and `mul_assoc` into the right side.

After these rewrites, the two sides consist of the same real numbers, added in a different order, with the term $B *ᵥ y \dotv v$ added and then subtracted on the right. They are equal by associativity and commutativity of $+$ and $a + (-a) = 0$, which is the step that `abel` takes.
:::
::::

## The Schur complement theorems (Mathlib)

With the square completed, positivity of the block matrix and positivity of the Schur complement are two views of the same quadratic form. Choosing $x := -v$ removes the first square, and every vector splits into its two halves.

(thm-fb11)=
::::{prf:theorem} Matrix.PosDef.fromBlocks₁₁
:enumerated: false

For real {term}`matrices <Matrix>` $A$ : `Matrix m m ℝ`, $B$ : `Matrix m n ℝ` and $D$ : `Matrix n n ℝ`, with {term}`finite types <Finite type>` $m$ and $n$ and decidable equality on $m$: if $A$ is a {term}`positive definite matrix` and {term}`invertible <Invertible element>`, then $\mathtt{fromBlocks}\,A\,B\,B^\top\,D$ is a {term}`positive semidefinite matrix` if and only if $D - B^\top * \invof A * B$ is.

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib proves the case of finite index types, which is the statement here, as the step `aux` of its proof, and reduces index types that are not finite to it. Both sides of the claim say that a matrix is symmetric and that its quadratic form is nonnegative. The two symmetry conditions are equivalent by [Matrix.IsHermitian.fromBlocks₁₁](#lem-symmblock), since $A$ is symmetric by definition. For the quadratic forms, [Matrix.dotProduct_mulVec](#thm-matmul) rewrites $z \dotv M *ᵥ z$ as $z \vecmul M \dotv z$, the form in [Matrix.schur_complement_eq₁₁](#thm-schureq). Rewriting uses the [equality laws](#lem-eq).

*If the block matrix is positive semidefinite,* let $y : n \to \mathbb R$, and apply the hypothesis to the vector $(-v) ⊕ᵥ y$, with $v := (\invof A * B) *ᵥ y$. By Matrix.schur_complement_eq₁₁ with $x := -v$, its quadratic form is $(-v + v) \vecmul A \dotv (-v + v) + y \vecmul (D - B^\top * \invof A * B) \dotv y$. Since $-v + v = 0$ (entry by entry, in the {term}`real commutative ring`), the first term is $0$ by `dotProduct_zero` in the [dot product laws](#thm-dot), and $0 + a = a$. So $0 \le y \vecmul (D - B^\top * \invof A * B) \dotv y$.

*If the Schur complement is positive semidefinite,* let $z : m \oplus n \to \mathbb R$. By [Sum.elim_comp_inl_inr](#lem-sumelim), $z = x ⊕ᵥ y$ with $x := z \circ \mathtt{inl}$ and $y := z \circ \mathtt{inr}$. By Matrix.schur_complement_eq₁₁, the quadratic form at $z$ is $(x + v) \vecmul A \dotv (x + v) + y \vecmul (D - B^\top * \invof A * B) \dotv y$. The first term is nonnegative because $A$ is positive semidefinite, by [Matrix.PosDef.posSemidef](#lem-pdpsd), and the second by the hypothesis. A sum of two nonnegative real numbers is nonnegative (`add_nonneg`, from [ℝ is a strict ordered ring](#thm-rsori)).
:::
::::

Swapping the rows and the columns of a matrix in the same way keeps its quadratic forms, only reindexed, so it keeps positive semidefiniteness.

(lem-psdswap)=
::::{prf:lemma} Matrix.posSemidef_submatrix_equiv, for Sum.swap
:enumerated: false

For finite types $m$ and $n$ and every real {term}`matrix <Matrix>` $M$ : `Matrix (m ⊕ n) (m ⊕ n) ℝ`, `M.submatrix swap swap` is a {term}`positive semidefinite matrix` if and only if $M$ is ({term}`submatrix`, {term}`sum type`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib proves it for every equivalence of types in place of `swap`, through `Equiv.sum_comp`. For `swap`, the same steps use the [sum over a swap](#lem-sumswap). Rewriting uses the [equality laws](#lem-eq).

*Symmetry.* By `transpose_submatrix` in the [block lemmas](#lem-blockt), `(M.submatrix swap swap)ᵀ = Mᵀ.submatrix swap swap`. So $M^\top = M$ makes the submatrix symmetric. Conversely, if the submatrix is symmetric, then `Mᵀ.submatrix swap swap = M.submatrix swap swap`, and taking `submatrix swap swap` of both sides gives $M^\top = M$, by `submatrix_submatrix` and `Sum.swap_swap` ([Sum.swap_swap](#lem-sumelim)), with [funext](#thm-funext) for `swap ∘ swap = id`.

*Quadratic forms.* For every $x : n \oplus m \to \mathbb R$, $x \dotv (M.\mathtt{submatrix}\,\mathtt{swap}\,\mathtt{swap}) *ᵥ x = (x \circ \mathtt{swap}) \dotv M *ᵥ (x \circ \mathtt{swap})$. The left side is $\sum_i x\,i \cdot \sum_j M\,(\mathtt{swap}\,i)\,(\mathtt{swap}\,j) \cdot x\,j$. On the right side, the [sum over a swap](#lem-sumswap), applied to the outer sum and then to each inner sum, reindexes $k$ as $\mathtt{swap}\,i$ and $l$ as $\mathtt{swap}\,j$, and `swap (swap i) = i` turns $x\,(\mathtt{swap}\,(\mathtt{swap}\,i))$ into $x\,i$. So if $M$ is positive semidefinite, the quadratic form of the submatrix at $x$ is that of $M$ at $x \circ \mathtt{swap}$, which is nonnegative. Conversely, the quadratic form of $M$ at $y$ is that of the submatrix at $y \circ \mathtt{swap}$, since $(y \circ \mathtt{swap}) \circ \mathtt{swap} = y$.
:::
::::

The goal is the Schur complement theorem with the invertible block at the bottom right. Swapping the blocks moves it to the top left, where Matrix.PosDef.fromBlocks₁₁ applies.

(thm-fb22)=
::::{prf:theorem} Matrix.PosDef.fromBlocks₂₂
:enumerated: false

For real {term}`matrices <Matrix>` $A$ : `Matrix m m ℝ`, $B$ : `Matrix m n ℝ` and $D$ : `Matrix n n ℝ`, with {term}`finite types <Finite type>` $m$ and $n$ and decidable equality on $n$: if $D$ is a {term}`positive definite matrix` and {term}`invertible <Invertible element>`, then $\mathtt{fromBlocks}\,A\,B\,B^\top\,D$ is a {term}`positive semidefinite matrix` if and only if $A - B * \invof D * B^\top$ is.

:::{prf:proof}
:enumerated: false
:class: dropdown

By [Matrix.posSemidef_submatrix_equiv](#lem-psdswap), the block matrix is positive semidefinite exactly when `(fromBlocks A B Bᵀ D).submatrix swap swap` is, and that matrix is $\mathtt{fromBlocks}\,D\,B^\top\,B\,A$ by `fromBlocks_submatrix_sum_swap_sum_swap` in the [block lemmas](#lem-blockt). Since $B = (B^\top)^\top$ by `transpose_transpose` ([transpose laws](#thm-transpose)), it is $\mathtt{fromBlocks}\,D\,B^\top\,(B^\top)^\top\,A$. [Matrix.PosDef.fromBlocks₁₁](#thm-fb11), with $D$ in place of $A$, $B^\top$ in place of $B$ and $A$ in place of $D$, says that this matrix is positive semidefinite exactly when $A - (B^\top)^\top * \invof D * B^\top$ is, and $(B^\top)^\top = B$ again. Rewriting uses the [equality laws](#lem-eq).
:::
::::

Mathlib states the goal with $B^{\mathsf H}$ and $D^{-1}$: `(fromBlocks A B Bᴴ D).PosSemidef ↔ (A - B * D⁻¹ * Bᴴ).PosSemidef`. Over $\mathbb R$, $B^{\mathsf H} = B^\top$, and $D^{-1} = \invof D$ by `Matrix.invOf_eq_nonsing_inv`. SchurComplement.lean proves the goal as this page does and checks that the two statements agree, as `fromBlocks₂₂_iff_mathlib`.

This is the algebra behind the update step of a Kalman filter. Take $A := P$, the covariance of the state before a measurement, $B := P H^\top$ for a measurement matrix $H$, and $D := S := H P H^\top + R$, the covariance of the innovation, which is positive definite when $P$ is positive semidefinite and the measurement noise covariance $R$ is positive definite. Then $\begin{pmatrix} P & P H^\top \\ H P & S \end{pmatrix}$ is the covariance of the state together with the predicted measurement, and its Schur complement $P - P H^\top \invof S H P$, using $P^\top = P$, is the covariance of the state after the update. Matrix.PosDef.fromBlocks₂₂ says that the updated covariance is positive semidefinite exactly when the joint covariance is.
