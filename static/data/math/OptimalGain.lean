module

public import Mathlib

/-!
# The optimal gain for blending two estimates

Two estimates `X` and `Y` of the same unknown have independent errors with variances
`P > 0` and `R > 0`. The blended estimate `(1 - a) X + a Y` has error variance
`blendVar P R a = (1 - a)^2 P + a^2 R` (`variance_blend` proves this from Mathlib's
`IndepFun.variance_add` and `variance_const_mul`). The optimal gain is the `a` that makes this
variance smallest. It is `P / (P + R)`:

* `optimal_gain`: `blendVar P R (P / (P + R)) ≤ blendVar P R a` for every `a`, because the
  difference is `(P + R) (a - P / (P + R))^2` (`blendVar_sub_blendVar_optimal`);
* `blendVar_eq_optimal_iff`: equality holds only for `a = P / (P + R)`, so the optimal gain
  is unique;
* `blendVar_optimal`: the smallest variance is `P R / (P + R)`, which is below both `P` and
  `R` (`blendVar_optimal_lt_left`, `blendVar_optimal_lt_right`).

Unlike `LeanProofs.Nat`, this file uses Mathlib, so it is a module, as Mathlib asks of files
that import it.
-/

@[expose] public section

namespace LeanProofs

open MeasureTheory ProbabilityTheory

/-- Variance of the blended estimate with gain `a`. -/
def blendVar (P R a : ℝ) : ℝ := (1 - a)^2 * P + a^2 * R

/-- The excess variance of gain `a` over the gain `P / (P + R)` is `(P + R) (a - P / (P + R))^2`. -/
theorem blendVar_sub_blendVar_optimal (P R : ℝ) (hP : 0 < P) (hR : 0 < R) (a : ℝ) :
    blendVar P R a - blendVar P R (P / (P + R)) = (P + R) * (a - P / (P + R))^2 := by
  have hPR : P + R ≠ 0 := by positivity
  unfold blendVar
  field_simp
  ring

/-- The gain `P / (P + R)` gives the smallest variance. -/
theorem optimal_gain (P R : ℝ) (hP : 0 < P) (hR : 0 < R) (a : ℝ) :
    blendVar P R (P / (P + R)) ≤ blendVar P R a := by
  have key := blendVar_sub_blendVar_optimal P R hP hR a
  nlinarith [sq_nonneg (a - P / (P + R)), key]

/-- The gain `P / (P + R)` is the only gain with the smallest variance. -/
theorem blendVar_eq_optimal_iff (P R : ℝ) (hP : 0 < P) (hR : 0 < R) (a : ℝ) :
    blendVar P R a = blendVar P R (P / (P + R)) ↔ a = P / (P + R) := by
  have key := blendVar_sub_blendVar_optimal P R hP hR a
  have hPR : P + R ≠ 0 := by positivity
  constructor
  · intro h
    rw [h, sub_self] at key
    have := (mul_eq_zero.mp key.symm).resolve_left hPR
    exact sub_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp this)
  · rintro rfl
    rfl

/-- The smallest variance is `P R / (P + R)`. -/
theorem blendVar_optimal (P R : ℝ) (hP : 0 < P) (hR : 0 < R) :
    blendVar P R (P / (P + R)) = P * R / (P + R) := by
  have hPR : P + R ≠ 0 := by positivity
  unfold blendVar
  field_simp
  ring

/-- The smallest variance is below `P`. -/
theorem blendVar_optimal_lt_left (P R : ℝ) (hP : 0 < P) (hR : 0 < R) :
    blendVar P R (P / (P + R)) < P := by
  rw [blendVar_optimal P R hP hR, div_lt_iff₀ (by positivity)]
  nlinarith

/-- The smallest variance is below `R`. -/
theorem blendVar_optimal_lt_right (P R : ℝ) (hP : 0 < P) (hR : 0 < R) :
    blendVar P R (P / (P + R)) < R := by
  rw [blendVar_optimal P R hP hR, div_lt_iff₀ (by positivity)]
  nlinarith

/-- For independent `X` and `Y` with finite variance, the variance of the blended estimate
`(1 - a) X + a Y` is `blendVar (variance X) (variance Y) a`. -/
theorem variance_blend {Ω : Type*} {mΩ : MeasurableSpace Ω} {μ : Measure Ω} {X Y : Ω → ℝ}
    (hX : MemLp X 2 μ) (hY : MemLp Y 2 μ) (h : X ⟂ᵢ[μ] Y) (a : ℝ) :
    variance (fun ω ↦ (1 - a) * X ω + a * Y ω) μ
      = blendVar (variance X μ) (variance Y μ) a := by
  have hXY : (fun ω ↦ (1 - a) * X ω) ⟂ᵢ[μ] (fun ω ↦ a * Y ω) :=
    h.comp (measurable_const_mul (1 - a)) (measurable_const_mul a)
  rw [hXY.variance_fun_add (hX.const_mul (1 - a)) (hY.const_mul a), variance_const_mul,
    variance_const_mul, blendVar]

end LeanProofs

end
