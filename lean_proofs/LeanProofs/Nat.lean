/-!
# Basic natural number proofs

Small proofs by induction, using only core Lean (no Mathlib).
-/

namespace LeanProofs

/-- `0` is a left identity for addition. (`n + 0 = n` holds by definition,
but `0 + n = n` needs induction.) -/
theorem zero_add' (n : Nat) : 0 + n = n := by
  induction n with
  | zero => rfl
  | succ k ih => rw [Nat.add_succ, ih]

/-- Addition is commutative. -/
theorem add_comm' (m n : Nat) : m + n = n + m := by
  induction n with
  | zero => rw [Nat.add_zero, zero_add']
  | succ k ih => rw [Nat.add_succ, ih, Nat.succ_add]

/-- Sum of the first `n` naturals: `0 + 1 + ⋯ + (n - 1)`. -/
def sumBelow : Nat → Nat
  | 0 => 0
  | n + 1 => sumBelow n + n

/-- Gauss: twice the sum of `0, …, n - 1` is `n * (n - 1)`. -/
theorem two_mul_sumBelow (n : Nat) : 2 * sumBelow n = n * (n - 1) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    rw [sumBelow, Nat.mul_add, ih, Nat.add_sub_cancel]
    cases k with
    | zero => rfl
    | succ j =>
      rw [Nat.add_sub_cancel]
      simp only [Nat.mul_succ, Nat.succ_mul]
      omega

end LeanProofs
