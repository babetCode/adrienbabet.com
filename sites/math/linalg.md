---
title: Linear algebra
---

:::{figure}
:label: fig-linalg-dag
:class: col-page-right

```{anywidget} ../../static/widgets/mermaid/mermaid.mjs
:css: ../../static/widgets/mermaid/mermaid.css
{ "src": "/data/math/linalg.mmd", "label": "Dependency graph of Mathlib's Schur complement theorem for positive semidefinite block matrices, through block matrices, matrix products, transposes and dot products, down to the interface: the real numbers as an ordered field, finite sums, disjoint unions, definition by cases and the laws of logic" }
```

Building Mathlib's Schur complement theorem for positive semidefinite matrices, `Matrix.PosDef.fromBlocks₂₂`. For a positive definite, invertible block $D$, the block matrix $\begin{pmatrix} A & B \\ B^\top & D \end{pmatrix}$ is positive semidefinite exactly when its Schur complement $A - B\,D^{-1} B^\top$ is. Mathlib's matrices are functions of two indices, with entries in $\mathbb R$ here, and their products are dot products, which are {term}`finite sums <Finite sum>` over the indices. The diagram ends at the [interface](foundations.md), drawn whole at its bottom with the items as purple rounded boxes: the chapter uses the real numbers as an ordered field, finite sums and their laws, disjoint unions for the blocks, definition by cases for the identity matrix, and the laws of logic and equality. Either [foundation](foundations.md) proves those items, so the chapter reads the same over both. Each node above the interface is a definition, lemma or theorem as Mathlib states it, and each arrow points from a node to something it depends on: solid arrows go to the {term}`definitions <definition>` that its statement, its definition or its proof uses, and to the items that provide the objects it uses, such as $\mathbb R$ and $\alpha \oplus \beta$; dashed arrows go to the lemmas, theorems and items that its proof uses. A generic Mathlib lemma used at $\mathbb R$, such as `add_nonneg`, points to the item [ℝ is an ordered field](#if-rfield), from whose laws it follows, and one used in every commutative ring, such as `mul_assoc`, points to the definition of a commutative ring. Drag to pan, pinch or hold Ctrl/⌘ and scroll to zoom, and press Fit to see the whole graph again.
:::

The goal is the algebra of a Kalman filter's update step. With $P$ the covariance of the state before a measurement, $H$ the measurement matrix and $S := H P H^\top + R$ the covariance of the innovation, the block matrix $\begin{pmatrix} P & P H^\top \\ H P & S \end{pmatrix}$ is the covariance of the state together with the predicted measurement. Its Schur complement $P - P H^\top S^{-1} H P$ is the covariance of the state after the update. The theorem says that the updated covariance is positive semidefinite exactly when the joint covariance is, which the [last page](linalg/schur.md) spells out.

The chapter takes shortcuts that Mathlib doesn't, to keep the diagram to what the goal needs. Each is noted where it happens:

- **Real entries.** Mathlib states its definitions of positive semidefinite and Hermitian matrices for any ordered ring with a `star` operation, such as the complex numbers, and uses the conjugate transpose $M^{\mathsf H}$. Over $\mathbb R$, `star` is the identity, so this chapter writes $M^\top$.
- **Finite index types.** Mathlib's positive semidefinite and positive definite matrices may have infinite index types, and quantify over the vectors with finitely many nonzero entries. This chapter states them for a finite type of indices, where every vector is one of those.
- **An inverse given as data.** Mathlib's goal uses `D⁻¹`, which is defined for every square matrix through the determinant and the adjugate. This chapter uses `⅟D`, the inverse that an instance of `Invertible D` provides, which needs neither, and `Matrix.invOf_eq_nonsing_inv` proves that they agree.
- **Commutative rings.** Mathlib states its laws of sums and products in weaker classes, such as additive commutative monoids and semirings. This chapter states them in a {term}`commutative ring`, which covers $\mathbb R$.
- **Specialized reindexing.** Swapping the blocks reindexes sums by `Sum.swap`. Mathlib does it for every equivalence of types (`Equiv.sum_comp`), while this chapter splits the sums with [Sums over a disjoint union](#if-sumdisj).
- **Decidable equality.** Mathlib's identity matrix, and the theorems that use it, ask for decidable equality on the indices. This chapter leaves that hypothesis out, because [Definition by cases](#if-cases) applies to every statement.

The Lean file [SchurComplement.lean](../../static/data/math/SchurComplement.lean) proves the goal along this chapter's route, with these shortcuts, against Mathlib's definitions: it checks the chapter over the [type-theory](foundations/type-theory.md) foundation. It also checks that its statement is equivalent to Mathlib's `Matrix.PosDef.fromBlocks₂₂` for real matrices, and derives Mathlib's statement from it.

The pages of this chapter turn the diagram into prose, from the bottom up. Every definition is shown in a box with the dictionary icon, and every lemma and theorem is stated with its proof folded underneath: select **Proof** to open it. A proof uses exactly the results that its node in the diagram points to with dashed arrows. The pages follow the diagram's layers from the bottom:

1. [Vectors and matrices](linalg/matrices.md): matrices, the dot product, products, the identity matrix, transposes and inverses.
2. [Block matrices](linalg/blocks.md): block matrices, their products with vectors and their transposes, and swapping the blocks.
3. [The Schur complement](linalg/schur.md): positive semidefinite matrices, completing the square, and the goal.

The proofs follow Mathlib's own, and name the Mathlib lemmas they use in `code font`.
