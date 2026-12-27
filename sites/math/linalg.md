---
title: Linear algebra
subtitle: Vectors, matrices and the identities of the Kalman filter, from the interface up
label: page-linear-algebra
# subject: Linear algebra
description: "Vectors and matrices with their sums, products and transposes; block matrices; inverses; rank; determinants; the Schur complement with the Woodbury and push-through identities; positive definite matrices, the Schur complement theorem and Cholesky factors; the spectral theorem and matrix square roots; and orthogonal projections in vector spaces with a semi-inner product."
---

:::{figure}
:label: figure-linear-algebra-dependency-graph
:class: col-page-right

```{anywidget} ../../static/widgets/mermaid/mermaid.mjs
:css: ../../static/widgets/mermaid/mermaid.css
{ "src": "/data/math/linalg.mmd", "label": "Dependency graph of the Linear algebra chapter: orthogonal projections, the spectral theorem and matrix square roots, positive definite matrices and the Schur complement theorem, the Schur complement with the Woodbury, push-through and determinant identities, determinants, rank, inverses, block matrices, and vectors and matrices, down to the Real analysis results and the interface items they use" }
```

The Linear algebra chapter. Rectangles are definitions and rounded boxes are lemmas and theorems; the nodes taken from the Real analysis chapter are drawn in their own box, and the purple rounded boxes are the [interface](#page-foundations)'s items. A solid arrow goes from a node to a definition that it uses, and a dashed arrow to a result that its proof uses. Drag to pan, pinch or hold Ctrl/⌘ and scroll to zoom, and press Fit to see the whole graph again.
:::

The Kalman filter is written in matrices. Its state is a vector, its dynamics and its sensors are matrices, its uncertainties are covariance matrices, and each of its steps is a short formula in sums, products, transposes and inverses of them. Both derivations that this book follows lean on a handful of matrix identities: Chiani, Petris and Win list theirs as "tools" [@chiani-simple-derivation], and Masnadi-Shirazi, Masnadi-Shirazi and Dastgheib argue with projections in a space of random variables [@masnadi-shirazi-step-by-step]. This chapter proves all of them from the [interface](#page-foundations) and the [Real analysis](#page-real-analysis) chapter, using the notation of the standard textbooks [@strang-introduction-to-linear-algebra; @horn-johnson-matrix-analysis].

The pages follow the diagram from the bottom up. Every definition is shown in a box with the dictionary icon, followed by an example, most of them about the robot that Chiani, Petris and Win track. Every lemma and theorem is stated with its proof folded underneath: select **Proof** to open it. A proof cites, by link, each result that its node in the diagram points to with a dashed arrow. Every proof also uses the [laws of logic](#interface-classical-logic) and [of equality](#interface-equality), and the diagram leaves out those arrows.

1. [Vectors and matrices](#page-vectors-and-matrices): $\mathbb R^n$ and $\mathbb R^{m \times n}$, sums, products, the identity matrix, transposes, dot and outer products, and length.
2. [Block matrices](#page-block-matrices): stacked vectors and matrices built from blocks, including block-diagonal and block-tridiagonal ones.
3. [Inverses](#page-inverses): invertible matrices and the rules for their inverses, including block-triangular and triangular ones.
4. [Subspaces and rank](#page-subspaces-and-rank): span, linear independence, dimension, and rank, with full column rank.
5. [Determinants](#page-determinants): cofactor expansion, the rules for rows, and $\det(AB) = \det A \det B$.
6. [The Schur complement](#page-schur-complement): block elimination, the inverse of a block matrix, the Woodbury and push-through identities, the matrix determinant lemma, and block-tridiagonal systems.
7. [Positive definite matrices](#page-positive-definite-matrices): the Loewner order, congruence, the Schur complement theorem, Cholesky factors, and minimizing quadratic functions.
8. [The spectral theorem](#page-spectral-theorem): eigenvalues of symmetric matrices, orthogonal diagonalization, and matrix square roots.
9. [Orthogonal projections](#page-orthogonal-projections): semi-inner products, Gram matrices, best approximations and their update, and minimum-norm solutions.
