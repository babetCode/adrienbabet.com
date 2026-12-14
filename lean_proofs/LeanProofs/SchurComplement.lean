module

public import Mathlib

/-!
# The Schur complement, as the Linear Algebra chapter states it

The Linear Algebra chapter of the Math book proves the Schur complement theorem, which Mathlib
states as `Matrix.PosDef.fromBlocks₂₂`: for a positive definite, invertible real matrix `D`, the
block matrix `fromBlocks A B Bᵀ D` is positive semidefinite exactly when its Schur complement
`A - B * D⁻¹ * Bᵀ` is. The chapter is written in the language of sets, with no Lean in it; the
`% lean:` comments in its source name, for each definition and result, the declarations of
Mathlib and of this file that formalize it.

This file states the chapter's notions in Mathlib's terms. Where Mathlib is more general or
takes another route, the chapter takes a shortcut, to keep its diagram to what the goal needs,
and this file checks that each shortcut states what Mathlib states:

* **Real entries.** Mathlib states its definitions of positive semidefinite and Hermitian
  matrices for any ordered ring with a `star` operation, such as `ℂ`, and uses the conjugate
  transpose `Mᴴ`. Over `ℝ`, `star` is the identity, so the chapter writes `Mᵀ` and calls the
  matrices with `Mᵀ = M` symmetric (`Matrix.isHermitian_iff_isSymm`).
* **Finite index types.** Mathlib's `PosSemidef` and `PosDef` allow any index type, and
  quantify over the finitely supported vectors. The chapter states them for a finite set of
  indices, where every vector is one of those, with `dotProduct` and `mulVec`, as
  `posSemidef` and `posDef` below; `posSemidef_iff` and `posDef_iff` show that these agree with
  Mathlib's. The chapter's positive definite matrix asks `0 < x ⬝ᵥ M *ᵥ x` for every `x` with
  `x i ≠ 0` for some `i`, which is `x ≠ 0` by `funext`.
* **The inverse.** Mathlib's goal uses `D⁻¹`, which is defined for every square matrix through
  the determinant and the adjugate. The chapter defines `D⁻¹` as the unique matrix whose
  products with `D` on both sides are `1`. This file uses `⅟D`, the inverse that an instance of
  `Invertible D` provides as data, which needs neither determinants nor adjugates, and
  `Matrix.invOf_eq_nonsing_inv` proves that `⅟D = D⁻¹`.
* **Real numbers in place of weaker classes.** Mathlib states its laws of sums and products in
  weaker classes, such as additive commutative monoids and semirings. The chapter states them
  for real matrices, and proves them from the laws of `ℝ` as a commutative ring.
* **Decidable equality.** Mathlib's identity matrix, and the theorems that use it, ask for
  decidable equality on the indices (`[DecidableEq m]` below). The chapter leaves that
  hypothesis out, because its interface defines an element by cases for every statement.
* **Swapping the blocks.** Mathlib swaps the two blocks by reindexing the matrix along an
  equivalence of types (`Matrix.posSemidef_submatrix_equiv`, through `Equiv.sum_comp`). This
  file reindexes along `Sum.swap` and splits the sums with `Fintype.sum_sum_type`
  (`sum_swap`). The chapter compares the quadratic forms of the two block matrices directly,
  with the products of a block matrix and a vector.
* **Columns rather than rows.** Mathlib's `schur_complement_eq₁₁` multiplies vectors on the
  left of matrices (`vecMul`, `x ᵥ* M`), and so does `schur_complement_eq₁₁` below. The chapter
  multiplies them on the right only (`mulVec`, `M *ᵥ x`); `Matrix.dotProduct_mulVec` turns one
  form into the other.

The proofs follow the chapter's: `schur_complement_eq₁₁` completes the square, `fromBlocks₁₁`
proves the theorem with the invertible block on top, and `fromBlocks₂₂`, the goal, swaps the two
blocks. `fromBlocks₂₂_iff_mathlib` checks the goal against Mathlib's own statement.

Like `LeanProofs.OptimalGain`, this file uses Mathlib, so it is a module.
-/

@[expose] public section

namespace LeanProofs.SchurComplement

open Matrix

variable {m n : Type*}

/-- The chapter's positive semidefinite real matrix: symmetric, with `0 ≤ x ⬝ᵥ M *ᵥ x`. -/
def posSemidef [Fintype n] (M : Matrix n n ℝ) : Prop :=
  Mᵀ = M ∧ ∀ x : n → ℝ, 0 ≤ x ⬝ᵥ M *ᵥ x

/-- The chapter's positive definite real matrix: symmetric, with `0 < x ⬝ᵥ M *ᵥ x` for `x ≠ 0`. -/
def posDef [Fintype n] (M : Matrix n n ℝ) : Prop :=
  Mᵀ = M ∧ ∀ x : n → ℝ, x ≠ 0 → 0 < x ⬝ᵥ M *ᵥ x

/-- The chapter's `posSemidef` is Mathlib's `Matrix.PosSemidef`, for a finite index type. -/
theorem posSemidef_iff [Fintype n] (M : Matrix n n ℝ) : posSemidef M ↔ M.PosSemidef := by
  rw [posSemidef_iff_dotProduct_mulVec]
  simp [posSemidef, IsHermitian, conjTranspose_eq_transpose_of_trivial]

/-- The chapter's `posDef` is Mathlib's `Matrix.PosDef`, for a finite index type. -/
theorem posDef_iff [Fintype n] (M : Matrix n n ℝ) : posDef M ↔ M.PosDef := by
  rw [posDef_iff_dotProduct_mulVec]
  simp [posDef, IsHermitian, conjTranspose_eq_transpose_of_trivial]

/-- A positive definite matrix is positive semidefinite (Mathlib's `PosDef.posSemidef`). -/
theorem posDef.posSemidef [Fintype n] {M : Matrix n n ℝ} (hM : posDef M) : posSemidef M := by
  refine ⟨hM.1, fun x ↦ ?_⟩
  obtain rfl | hx := eq_or_ne x 0
  · simp
  · exact (hM.2 x hx).le

/-- `⅟A` is the only left inverse of `A` (`left_inv_eq_right_inv`, applied at matrices). -/
theorem invOf_eq_of_mul_eq_one [Fintype m] [DecidableEq m] {A C : Matrix m m ℝ} [Invertible A]
    (h : C * A = 1) : C = ⅟A := by
  calc C = C * (A * ⅟A) := by rw [mul_invOf_self, Matrix.mul_one]
    _ = C * A * ⅟A := (Matrix.mul_assoc _ _ _).symm
    _ = ⅟A := by rw [h, Matrix.one_mul]

/-- The inverse of a symmetric matrix is symmetric. -/
theorem transpose_invOf [Fintype m] [DecidableEq m] {A : Matrix m m ℝ} [Invertible A]
    (hA : Aᵀ = A) : (⅟A)ᵀ = ⅟A :=
  invOf_eq_of_mul_eq_one (calc
    (⅟A)ᵀ * A = (⅟A)ᵀ * Aᵀ := congrArg _ hA.symm
    _ = (A * ⅟A)ᵀ := (transpose_mul _ _).symm
    _ = 1 := by rw [mul_invOf_self, transpose_one])

/-- `Bᵀ * M * B` is symmetric when `M` is (`isHermitian_conjTranspose_mul_mul`, over `ℝ`). -/
theorem transpose_mul_mul_symm [Fintype m] {M : Matrix m m ℝ} (B : Matrix m n ℝ) (hM : Mᵀ = M) :
    (Bᵀ * M * B)ᵀ = Bᵀ * M * B := by
  rw [transpose_mul, transpose_mul, transpose_transpose, hM, Matrix.mul_assoc]

/-- A block matrix `fromBlocks A B C D` is symmetric exactly when `A` and `D` are and
`C = Bᵀ` (`isHermitian_fromBlocks_iff`, over `ℝ`). -/
theorem fromBlocks_symm_iff {A : Matrix m m ℝ} {B : Matrix m n ℝ} {C : Matrix n m ℝ}
    {D : Matrix n n ℝ} :
    (fromBlocks A B C D)ᵀ = fromBlocks A B C D ↔ Aᵀ = A ∧ Bᵀ = C ∧ Cᵀ = B ∧ Dᵀ = D := by
  rw [fromBlocks_transpose, fromBlocks_inj]
  constructor
  · rintro ⟨hA, hC, hB, hD⟩
    exact ⟨hA, hB, hC, hD⟩
  · rintro ⟨hA, hB, hC, hD⟩
    exact ⟨hA, hC, hB, hD⟩

/-- The block matrix is symmetric exactly when the Schur complement is
(`IsHermitian.fromBlocks₁₁`, over `ℝ`). -/
theorem fromBlocks₁₁_symm_iff [Fintype m] [DecidableEq m] {A : Matrix m m ℝ} [Invertible A]
    (B : Matrix m n ℝ) (D : Matrix n n ℝ) (hA : Aᵀ = A) :
    (fromBlocks A B Bᵀ D)ᵀ = fromBlocks A B Bᵀ D ↔ (D - Bᵀ * ⅟A * B)ᵀ = D - Bᵀ * ⅟A * B := by
  have hBAB := transpose_mul_mul_symm B (transpose_invOf hA)
  rw [fromBlocks_symm_iff]
  constructor
  · rintro ⟨-, -, -, hD⟩
    rw [transpose_sub, hD, hBAB]
  · intro h
    refine ⟨hA, rfl, transpose_transpose B, ?_⟩
    have := congrArg (· + Bᵀ * ⅟A * B) h
    simp only [transpose_sub, hBAB, sub_add_cancel] at this
    exact this

/-- Completing the square in the quadratic form of a block matrix
(`schur_complement_eq₁₁`, over `ℝ`). -/
theorem schur_complement_eq₁₁ [Fintype m] [Fintype n] [DecidableEq m] {A : Matrix m m ℝ} [Invertible A]
    (B : Matrix m n ℝ) (D : Matrix n n ℝ) (x : m → ℝ) (y : n → ℝ) (hA : Aᵀ = A) :
    (x ⊕ᵥ y) ᵥ* fromBlocks A B Bᵀ D ⬝ᵥ (x ⊕ᵥ y) =
      (x + (⅟A * B) *ᵥ y) ᵥ* A ⬝ᵥ (x + (⅟A * B) *ᵥ y) + y ᵥ* (D - Bᵀ * ⅟A * B) ⬝ᵥ y := by
  -- v := ⅟A * B *ᵥ y is the vector that completes the square: A *ᵥ v = B *ᵥ y.
  have hAv : A *ᵥ ((⅟A * B) *ᵥ y) = B *ᵥ y := by
    rw [mulVec_mulVec, ← Matrix.mul_assoc, mul_invOf_self, Matrix.one_mul]
  have hvA : ((⅟A * B) *ᵥ y) ᵥ* A = B *ᵥ y := by
    rw [← mulVec_transpose, hA, hAv]
  have hBy : B *ᵥ y = y ᵥ* Bᵀ := (vecMul_transpose B y).symm
  -- Expand both sides into dot products.
  rw [vecMul_fromBlocks, sumElim_dotProduct_sumElim, Sum.elim_comp_inl, Sum.elim_comp_inr,
    add_dotProduct, add_dotProduct, add_vecMul, add_dotProduct, dotProduct_add, dotProduct_add,
    hvA, vecMul_sub, sub_dotProduct]
  -- The cross terms and the correction term.
  have h1 : x ᵥ* A ⬝ᵥ (⅟A * B) *ᵥ y = x ᵥ* B ⬝ᵥ y := by
    rw [← dotProduct_mulVec, hAv, dotProduct_mulVec]
  have h2 : B *ᵥ y ⬝ᵥ x = y ᵥ* Bᵀ ⬝ᵥ x := by rw [hBy]
  have h3 : B *ᵥ y ⬝ᵥ (⅟A * B) *ᵥ y = y ᵥ* (Bᵀ * ⅟A * B) ⬝ᵥ y := by
    rw [hBy, dotProduct_mulVec, vecMul_vecMul, Matrix.mul_assoc]
  rw [h1, h2, h3]
  abel

/-- With the invertible block on top: the block matrix is positive semidefinite exactly when the
Schur complement `D - Bᵀ * ⅟A * B` is (Mathlib's `PosDef.fromBlocks₁₁`, over `ℝ`, with `⅟A`). -/
theorem fromBlocks₁₁ [Fintype m] [Fintype n] [DecidableEq m] {A : Matrix m m ℝ} [Invertible A]
    (B : Matrix m n ℝ) (D : Matrix n n ℝ) (hA : posDef A) :
    posSemidef (fromBlocks A B Bᵀ D) ↔ posSemidef (D - Bᵀ * ⅟A * B) := by
  rw [posSemidef, posSemidef, fromBlocks₁₁_symm_iff B D hA.1]
  refine ⟨fun h ↦ ⟨h.1, fun y ↦ ?_⟩, fun h ↦ ⟨h.1, fun z ↦ ?_⟩⟩
  · -- Choose x := -(⅟A * B) *ᵥ y, which makes the first square zero.
    have := h.2 (-((⅟A * B) *ᵥ y) ⊕ᵥ y)
    rwa [dotProduct_mulVec, schur_complement_eq₁₁ B D _ _ hA.1, neg_add_cancel, dotProduct_zero,
      zero_add, ← dotProduct_mulVec] at this
  · -- Split z into its two halves; each square is nonnegative.
    rw [dotProduct_mulVec, ← Sum.elim_comp_inl_inr z, schur_complement_eq₁₁ B D _ _ hA.1,
      ← dotProduct_mulVec, ← dotProduct_mulVec]
    exact add_nonneg (hA.posSemidef.2 _) (h.2 _)

/-- Summing over `n ⊕ m` through `Sum.swap` is summing over `m ⊕ n`
(Mathlib's `Equiv.sum_comp` for `Equiv.sumComm`; here by `Fintype.sum_sum_type`). -/
theorem sum_swap [Fintype m] [Fintype n] (f : m ⊕ n → ℝ) :
    ∑ i, f (Sum.swap i) = ∑ k, f k := by
  rw [Fintype.sum_sum_type, Fintype.sum_sum_type, add_comm]
  rfl

/-- Swapping the two blocks of indices keeps the quadratic form. -/
theorem dotProduct_submatrix_swap [Fintype m] [Fintype n] (M : Matrix (m ⊕ n) (m ⊕ n) ℝ)
    (x : n ⊕ m → ℝ) :
    x ⬝ᵥ (M.submatrix Sum.swap Sum.swap) *ᵥ x = (x ∘ Sum.swap) ⬝ᵥ M *ᵥ (x ∘ Sum.swap) := by
  simp only [dotProduct, mulVec, submatrix_apply, Function.comp_apply]
  rw [← sum_swap]
  simp only [Sum.swap_swap]
  congr 1
  ext i
  rw [← sum_swap]
  simp only [Sum.swap_swap]

/-- Swapping the two blocks of indices keeps a matrix positive semidefinite
(Mathlib's `posSemidef_submatrix_equiv`, for `Equiv.sumComm`). -/
theorem posSemidef_submatrix_swap [Fintype m] [Fintype n] (M : Matrix (m ⊕ n) (m ⊕ n) ℝ) :
    posSemidef (M.submatrix Sum.swap Sum.swap) ↔ posSemidef M := by
  have hsymm : (M.submatrix Sum.swap Sum.swap)ᵀ = M.submatrix Sum.swap Sum.swap ↔ Mᵀ = M := by
    rw [transpose_submatrix]
    constructor
    · intro h
      have := congrArg (fun N ↦ N.submatrix Sum.swap Sum.swap) h
      simp only [submatrix_submatrix, Sum.swap_swap_eq] at this
      exact this
    · intro h
      rw [h]
  rw [posSemidef, posSemidef, hsymm]
  refine and_congr_right fun _ ↦ ⟨fun h y ↦ ?_, fun h x ↦ ?_⟩
  · have := h (y ∘ Sum.swap)
    rwa [dotProduct_submatrix_swap, Function.comp_assoc, Sum.swap_swap_eq,
      Function.comp_id] at this
  · rw [dotProduct_submatrix_swap]
    exact h _

/-- **The goal.** With the invertible block below: the block matrix is positive semidefinite
exactly when the Schur complement `A - B * ⅟D * Bᵀ` is (Mathlib's `PosDef.fromBlocks₂₂`, over
`ℝ`, with `⅟D`). -/
theorem fromBlocks₂₂ [Fintype m] [Fintype n] [DecidableEq n] (A : Matrix m m ℝ)
    (B : Matrix m n ℝ) {D : Matrix n n ℝ} [Invertible D] (hD : posDef D) :
    posSemidef (fromBlocks A B Bᵀ D) ↔ posSemidef (A - B * ⅟D * Bᵀ) := by
  rw [← posSemidef_submatrix_swap, fromBlocks_submatrix_sum_swap_sum_swap]
  have := fromBlocks₁₁ Bᵀ A hD
  rwa [transpose_transpose] at this

/-- The goal states what Mathlib's `Matrix.PosDef.fromBlocks₂₂` states, for real matrices with
finite index types. -/
theorem fromBlocks₂₂_iff_mathlib [Fintype m] [Fintype n] [DecidableEq n] (A : Matrix m m ℝ)
    (B : Matrix m n ℝ) (D : Matrix n n ℝ) [Invertible D] :
    (posSemidef (fromBlocks A B Bᵀ D) ↔ posSemidef (A - B * ⅟D * Bᵀ)) ↔
      ((fromBlocks A B Bᴴ D).PosSemidef ↔ (A - B * D⁻¹ * Bᴴ).PosSemidef) := by
  rw [posSemidef_iff, posSemidef_iff, invOf_eq_nonsing_inv, conjTranspose_eq_transpose_of_trivial]

example [Fintype m] [Fintype n] [DecidableEq n] (A : Matrix m m ℝ) (B : Matrix m n ℝ)
    {D : Matrix n n ℝ} [Invertible D] (hD : D.PosDef) :
    (fromBlocks A B Bᴴ D).PosSemidef ↔ (A - B * D⁻¹ * Bᴴ).PosSemidef :=
  (fromBlocks₂₂_iff_mathlib A B D).mp (fromBlocks₂₂ A B ((posDef_iff D).mpr hD))

end LeanProofs.SchurComplement
