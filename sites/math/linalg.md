---
title: Linear algebra
subtitle: The Schur complement theorem, from the interface up
label: page-linear-algebra
# subject: Linear algebra
description: "The chapter proves the Schur complement theorem: with a positive definite, invertible block D, the block matrix with blocks A, B, Bᵀ and D is positive semidefinite exactly when A − B D⁻¹ Bᵀ is. It builds vectors, matrices, their products, transposes, inverses and block matrices from finite sums."
---

:::{figure}
:label: figure-linear-algebra-dependency-graph
:class: col-page-right

```{anywidget} ../../static/widgets/mermaid/mermaid.mjs
:css: ../../static/widgets/mermaid/mermaid.css
{ "src": "/data/math/linalg.mmd", "label": "Dependency graph of the Schur complement theorem for positive semidefinite block matrices, through block matrices, inverses, transposes, products of matrices and vectors, and dot products, down to the interface: the real numbers as an ordered field, finite sums, disjoint unions, definition by cases and the laws of logic" }
```

Building the Schur complement theorem for positive semidefinite matrices. For a positive definite, invertible block $D$, the block matrix $\begin{pmatrix} A & B \\ B^\top & D \end{pmatrix}$ is positive semidefinite exactly when its Schur complement $A - B D^{-1} B^\top$ is. Matrices here are families of real vectors indexed by finite sets, and the entries of their products are {term}`finite sums <Finite sum>` over the indices. The diagram ends at the [interface](#page-foundations), drawn whole at its bottom with the items as purple rounded boxes: the chapter uses the real numbers as an ordered field, finite sums and their laws, disjoint unions for the blocks, definition by cases for the identity matrix, and the laws of logic and equality. Either [foundation](#page-foundations) proves those items, so the chapter reads the same over both. Each node above the interface is a definition, lemma or theorem of the chapter, and each arrow points from a node to something it depends on: solid arrows go to the {term}`definitions <Intensional definition>` that its statement, its definition or its proof uses, and to the items that provide the objects it uses, such as $\mathbb R$ and $I \sqcup J$; dashed arrows go to the lemmas, theorems and items that its proof uses. A law of $\mathbb R$, such as associativity of addition, points to the item [ℝ is an ordered field](#interface-real-ordered-field), from whose laws it follows. Drag to pan, pinch or hold Ctrl/⌘ and scroll to zoom, and press Fit to see the whole graph again.
:::

The goal is the algebra of a Kalman filter's update step. With $P$ the covariance of the state before a measurement, $H$ the measurement matrix and $S := H P H^\top + R$ the covariance of the innovation, the block matrix $\begin{pmatrix} P & P H^\top \\ H P & S \end{pmatrix}$ is the covariance of the state together with the predicted measurement. Its Schur complement $P - P H^\top S^{-1} H P$ is the covariance of the state after the update. The theorem says that the updated covariance is positive semidefinite exactly when the joint covariance is, which the [last page](#page-schur-complement) spells out.

The Lean proof assistant checks the goal in [a Lean file](../../static/data/math/SchurComplement.lean), which proves it from the definitions of Lean's library Mathlib and checks that its statement agrees with Mathlib's own.

The pages of this chapter turn the diagram into prose, from the bottom up. Every definition is shown in a box with the dictionary icon, and every lemma and theorem is stated with its proof folded underneath: select **Proof** to open it. A proof uses exactly the results that its node in the diagram points to with dashed arrows. The pages follow the diagram's layers from the bottom:

1. [Vectors and matrices](#page-vectors-and-matrices): vectors and matrices, the dot product, products, the identity matrix, transposes and inverses.
2. [Block matrices](#page-block-matrices): block matrices, their products with vectors, and their transposes.
3. [The Schur complement](#page-schur-complement): symmetric, positive semidefinite and positive definite matrices, completing the square, and the goal.
