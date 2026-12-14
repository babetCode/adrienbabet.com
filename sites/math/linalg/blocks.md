---
title: "Block matrices"
---

A block matrix $\begin{pmatrix} A & B \\ C & D \end{pmatrix}$ is assembled from four smaller matrices. Mathlib indexes its rows by a {term}`disjoint union` `n ⊕ o`, the rows of $A$ and $B$ followed by those of $C$ and $D$, and its columns likewise. A vector on `n ⊕ o` is a pair of vectors, one on $n$ and one on $o$. This page computes products of block matrices and vectors, transposes block matrices, and swaps the two blocks, which turns the [Schur complement theorem](schur.md) with the invertible block on top into the one with the invertible block below. [Sums over a disjoint union](#if-sumdisj) do the work: a sum over `n ⊕ o` is a sum over $n$ plus a sum over $o$.

## Block matrices (Mathlib)

(def-fromblocks)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-block matrix
```
:::
::::

(def-submatrix)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-submatrix)
:::
::::

A function on a disjoint union is determined by its two halves. The lemma below says this for vectors, and `Sum.elim` gives the halves of a pair.

(lem-sumelim)=
::::{prf:lemma} Sum.elim_comp_inl_inr, Sum.elim_comp_inl, Sum.elim_comp_inr, Sum.swap_swap
:enumerated: false

For every $z : \alpha \oplus \beta \to \gamma$, $z = (z \circ \mathtt{inl}) ⊕ᵥ (z \circ \mathtt{inr})$. For all $f : \alpha \to \gamma$ and $g : \beta \to \gamma$, $(f ⊕ᵥ g) \circ \mathtt{inl} = f$ and $(f ⊕ᵥ g) \circ \mathtt{inr} = g$. For every $x : \alpha \oplus \beta$, `swap (swap x) = x` ({term}`disjoint union`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By [Function extensionality](#if-funext), it suffices to compare values, and by [Disjoint unions](#if-disj), every element of `α ⊕ β` is `inl a` or `inr b`. For `inl a`, `Sum.elim` sends `inl a` to the value of its first function at $a$, so $((z \circ \mathtt{inl}) ⊕ᵥ (z \circ \mathtt{inr}))\,(\mathtt{inl}\,a) = (z \circ \mathtt{inl})\,a = z\,(\mathtt{inl}\,a)$, and `swap (swap (inl a)) = swap (inr a) = inl a`, since `swap` is `Sum.elim inr inl`; likewise for `inr b`. The values of $(f ⊕ᵥ g) \circ \mathtt{inl}$ are $f\,a$ for the same reason. The [laws of equality](#if-eq) chain these equalities together.
:::
::::

A row vector times a block matrix, and the dot product of two vectors on a disjoint union, split into their two halves.

(lem-blockvec)=
::::{prf:lemma} Matrix.vecMul_fromBlocks, sumElim_dotProduct_sumElim
:enumerated: false

For {term}`matrices <Matrix>` over a {term}`commutative ring` with {term}`finite <Finite set>` types of indices, and with $x \circ \mathtt{inl}$ and $x \circ \mathtt{inr}$ the two halves of $x : n \oplus o \to \alpha$ ({term}`block matrix`, {term}`matrix multiplication`, {term}`dot product`):

1. $x \vecmul \mathtt{fromBlocks}\,A\,B\,C\,D = ((x \circ \mathtt{inl}) \vecmul A + (x \circ \mathtt{inr}) \vecmul C) ⊕ᵥ ((x \circ \mathtt{inl}) \vecmul B + (x \circ \mathtt{inr}) \vecmul D)$;
2. $(u ⊕ᵥ x) \dotv (v ⊕ᵥ y) = u \dotv v + x \dotv y$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Both parts compute sums over a {term}`disjoint union`, which [Sums over a disjoint union](#if-sumdisj) (`Fintype.sum_sum_type`) splits into a sum over each side. Rewriting uses the [laws of equality](#if-eq).

*Part 1.* By [Function extensionality](#if-funext), compare the entries, in the two cases that [Disjoint unions](#if-disj) gives: `inl j` and `inr j`. The entry at `inl j` is $\sum_{i : n \oplus o} x\,i \cdot \mathtt{fromBlocks}\,A\,B\,C\,D\,i\,(\mathtt{inl}\,j)$, which Fintype.sum_sum_type splits into $\sum_{a} x\,(\mathtt{inl}\,a) \cdot A\,a\,j + \sum_{b} x\,(\mathtt{inr}\,b) \cdot C\,b\,j$, since the entries of the {term}`block matrix` at $(\mathtt{inl}\,a, \mathtt{inl}\,j)$ and $(\mathtt{inr}\,b, \mathtt{inl}\,j)$ are $A\,a\,j$ and $C\,b\,j$. That is the entry of the right side at `inl j`, since `Sum.elim` sends `inl j` to the value of its first function at $j$. The entry at `inr j` is the same with $B$ and $D$.

*Part 2.* By Fintype.sum_sum_type, $\sum_{i} (u ⊕ᵥ x)\,i \cdot (v ⊕ᵥ y)\,i = \sum_{a} u\,a \cdot v\,a + \sum_{b} x\,b \cdot y\,b$, since `Sum.elim` sends `inl a` and `inr b` to the values of its first and second functions.
:::
::::

The transpose of a block matrix transposes each block and exchanges the two blocks off the diagonal. Swapping both the rows and the columns of a block matrix exchanges its diagonal blocks.

(lem-blockt)=
::::{prf:lemma} Matrix.fromBlocks_transpose, Matrix.fromBlocks_inj, Matrix.fromBlocks_submatrix_sum_swap_sum_swap, Matrix.transpose_submatrix, Matrix.submatrix_submatrix
:enumerated: false

For {term}`matrices <Matrix>` of the right sizes ({term}`block matrix`, {term}`submatrix`, {term}`matrix transpose`):

1. $(\mathtt{fromBlocks}\,A\,B\,C\,D)^\top = \mathtt{fromBlocks}\,A^\top\,C^\top\,B^\top\,D^\top$;
2. $\mathtt{fromBlocks}\,A\,B\,C\,D = \mathtt{fromBlocks}\,A'\,B'\,C'\,D'$ if and only if $A = A'$, $B = B'$, $C = C'$ and $D = D'$;
3. `(fromBlocks A B C D).submatrix swap swap = fromBlocks D C B A`;
4. $(M.\mathtt{submatrix}\,r\,c)^\top = M^\top.\mathtt{submatrix}\,c\,r$, and `(M.submatrix r c).submatrix r' c' = M.submatrix (r ∘ r') (c ∘ c')`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Two matrices are equal when their entries are, by [Function extensionality](#if-funext), and the indices of a block matrix fall into four cases by [Disjoint unions](#if-disj). Rewriting uses the [laws of equality](#if-eq).

*Parts 1 and 3.* In each of the four cases both sides compute to the same entry. For part 1, the entry of the left side at $(\mathtt{inl}\,i, \mathtt{inr}\,j)$ is the entry of `fromBlocks A B C D` at $(\mathtt{inr}\,j, \mathtt{inl}\,i)$, which is $C\,j\,i = C^\top\,i\,j$, the entry of the right side. For part 3, `swap (inl i) = inr i`, so the entry of the left side at $(\mathtt{inl}\,i, \mathtt{inl}\,j)$ is the entry of `fromBlocks A B C D` at $(\mathtt{inr}\,i, \mathtt{inr}\,j)$, which is $D\,i\,j$; the other three cases are the same.

*Part 2.* If the blocks are equal, so are the block matrices, by the [laws of equality](#if-eq). Conversely, $A$ is recovered from `fromBlocks A B C D` as the matrix of its entries at $(\mathtt{inl}\,i, \mathtt{inl}\,j)$ (Mathlib's `toBlocks₁₁`), so equal block matrices have equal $A$ blocks, by the laws of equality, and likewise for $B$, $C$ and $D$.

*Part 4* holds entry by entry by the definitions: both sides of the first law have the entry $M\,(r\,j)\,(c\,i)$ at $(i, j)$, and both sides of the second have $M\,(r\,(r'\,i))\,(c\,(c'\,j))$.
:::
::::

## Summing in the other order (Mathlib)

Swapping the two blocks reindexes every sum over `m ⊕ n` by a sum over `n ⊕ m`. Mathlib proves that a sum does not change when its index is moved by any equivalence of types (`Equiv.sum_comp`), through bijections between finite sets. For the swap that this chapter needs, [Sums over a disjoint union](#if-sumdisj) proves it directly.

(lem-sumswap)=
::::{prf:lemma} Equiv.sum_comp, for Sum.swap
:enumerated: false

For {term}`finite <Finite set>` types $m$ and $n$, a {term}`commutative ring` $M$ and every $f : m \oplus n \to M$: $\sum_{i : n \oplus m} f\,(\mathtt{swap}\,i) = \sum_{k : m \oplus n} f\,k$ ({term}`disjoint union`, {term}`finite sum`). Both sums are over finite types, by [Finite disjoint unions](#if-finset).

:::{prf:proof}
:enumerated: false
:class: dropdown

By [Sums over a disjoint union](#if-sumdisj), the left side is $\sum_{a : n} f\,(\mathtt{swap}\,(\mathtt{inl}\,a)) + \sum_{b : m} f\,(\mathtt{swap}\,(\mathtt{inr}\,b))$, which is $\sum_{a} f\,(\mathtt{inr}\,a) + \sum_{b} f\,(\mathtt{inl}\,b)$, since `swap (inl a) = inr a` and `swap (inr b) = inl b`. The right side is $\sum_{b} f\,(\mathtt{inl}\,b) + \sum_{a} f\,(\mathtt{inr}\,a)$ by the same item, and commutativity of $+$, a law of the {term}`commutative ring`, makes them equal. Rewriting uses the [laws of equality](#if-eq).
:::
::::
