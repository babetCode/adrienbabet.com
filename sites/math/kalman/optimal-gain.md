---
title: Optimal Gain
---

:::{figure}
:label: fig-optimal-gain-dag
:class: col-page-right

```{anywidget} ../../../static/widgets/mermaid/mermaid.mjs
:css: ../../../static/widgets/mermaid/mermaid.css
{ "src": "/data/math/optimal-gain.mmd", "label": "Dependency graph of the optimal gain for blending two estimates with independent errors, on top of Mathlib's variance of a sum of independent random variables, down to the interface that either foundation proves" }
```

The optimal gain for blending two estimates with independent errors, on top of the whole [Probabilities](../probabilities.md) diagram and, beneath it, the [interface](../foundations.md). The variance of the blend $(1 - a) X + a Y$ is $(1 - a)^2 P + a^2 R$, where $P$ and $R$ are the variances of $X$ and $Y$. It is smallest exactly at the gain $a = P / (P + R)$, where it is $P R / (P + R)$, below both $P$ and $R$. Lean checks every theorem in this layer against Mathlib. As in the chapters below it, solid arrows go to the {term}`definitions <definition>` that a node uses, and dashed arrows go to the lemmas and theorems that its proof uses. Drag to pan, pinch or hold Ctrl/⌘ and scroll to zoom, and press Fit to see the whole graph again.
:::

Two measurements $X$ and $Y$ of the same unknown quantity have independent errors, with variances $P > 0$ and $R > 0$. Blending them as $(1 - a) X + a Y$ gives another estimate, and the *gain* $a$ says how far it moves from $X$ toward $Y$. This chapter finds the gain whose blend has the smallest variance. It is the step at the heart of the Kalman filter, where $P$ is the variance of the prediction and $R$ the variance of the measurement.

Every theorem below is checked by Lean: the file [OptimalGain.lean](../../../static/data/math/OptimalGain.lean) states and proves each one, against Mathlib v4.36.0, and `make lean-check` builds it with every warning treated as an error. The proofs here follow the Lean proofs. Those use four of Mathlib's tactics, which find a proof by themselves and check it with Mathlib's lemmas: `positivity` proves that an expression is positive, `field_simp` clears denominators, `ring` proves identities in a commutative ring, and `nlinarith` proves inequalities by adding up products of hypotheses. The lemmas they use are generic lemmas about ordered fields, so their arrows go to the item [ℝ is an ordered field](#if-rfield) of the interface, from whose laws they follow. In the [type-theory](../foundations/type-theory.md) foundation, which Lean checks here, those laws are Mathlib's instances on `Real`.

## The optimal gain (LeanProofs.OptimalGain)

The first theorem turns the probability into algebra: the variance of the blend is a quadratic in the gain. The others study that quadratic.

(def-blendvar)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-blended variance
```

The square is the power $a^2 = a \cdot a$ in the [ordered field ℝ](#if-rfield) (Mathlib's `npow`).
:::
::::

(thm-varblend)=
::::{prf:theorem} variance_blend
:enumerated: false

Let $\mu$ be a measure, and let $X$ and $Y$ be real random variables in $L^2$ for $\mu$ with `X ⟂ᵢ[μ] Y`. For every real $a$, `Var[ω ↦ (1 − a) · X ω + a · Y ω; μ] = blendVar Var[X; μ] Var[Y; μ] a`.

:::{prf:proof}
:enumerated: false
:class: dropdown

The functions $x \mapsto (1 - a) \cdot x$ and $x \mapsto a \cdot x$ are measurable ([measurable_const_mul](#lem-measmul)), so [IndepFun.comp](#lem-kcomp) makes $\omega \mapsto (1 - a) \cdot X\,\omega$ and $\omega \mapsto a \cdot Y\,\omega$ independent. They are in $L^2$ by `MemLp.const_mul` in the [lemmas on Lᵖ](#lem-memlp). So [IndepFun.variance_fun_add](#thm-varindep) splits the variance into `Var[ω ↦ (1 − a) · X ω; μ] + Var[ω ↦ a · Y ω; μ]`, and [variance_const_mul](#lem-varmul), used twice, gives $(1 - a)^2 \cdot \mathrm{Var}[X] + a^2 \cdot \mathrm{Var}[Y]$, which is the [blended variance](#def-blendvar) by definition. Lean does this rewriting with `rw`, using the [laws of equality](#if-eq).
:::
::::

(thm-excess)=
::::{prf:theorem} blendVar_sub_blendVar_optimal
:enumerated: false

For all reals $P > 0$, $R > 0$ and $a$, with $\alpha := P / (P + R)$:

`blendVar P R a − blendVar P R α = (P + R) · (a − α) ^ 2`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $s := P + R$. Then $s \neq 0$, because $0 < s$ (`positivity`, from `add_pos` in the [ordered field ℝ](#if-rfield)). Unfold the [blended variance](#def-blendvar). `field_simp` multiplies both sides by the powers of $s$ in the denominators, which it may do because $s \neq 0$, with the laws of the [field ℝ](#if-rfield). This leaves an identity between polynomials in $P$, $R$ and $a$, which `ring` proves with [the field laws of ℝ](#if-rfield). By hand: $1 - \alpha = R / s$, so

`blendVar P R α` $= \dfrac{R^2 P + P^2 R}{s^2} = \dfrac{P R}{s}$,

and both sides equal $s a^2 - 2 a P + P^2 / s$. The rewriting uses the [laws of equality](#if-eq).
:::
::::

(thm-optgain)=
::::{prf:theorem} optimal_gain
:enumerated: false

For all reals $P > 0$, $R > 0$ and $a$: `blendVar P R (P / (P + R)) ≤ blendVar P R a`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $\alpha := P / (P + R)$. By [blendVar_sub_blendVar_optimal](#thm-excess), the difference `blendVar P R a − blendVar P R α` is $(P + R) \cdot (a - \alpha)^2$. Lean's `nlinarith` proves the claim from this and from $0 \le (a - \alpha)^2$ (`sq_nonneg`, by [ℝ is an ordered field](#if-rfield)): the products $P \cdot (a - \alpha)^2 \ge 0$ and $R \cdot (a - \alpha)^2 \ge 0$ of hypotheses add up to $(P + R) \cdot (a - \alpha)^2 \ge 0$, by the laws of an {term}`ordered field`, and a linear combination with the difference gives the inequality, checked with the order and the field laws of [ℝ](#if-rfield).
:::
::::

(thm-unique)=
::::{prf:theorem} blendVar_eq_optimal_iff
:enumerated: false

For all reals $P > 0$, $R > 0$ and $a$: `blendVar P R a = blendVar P R (P / (P + R))` exactly when $a = P / (P + R)$. So the optimal gain is unique.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $\alpha := P / (P + R)$, and note $P + R \neq 0$ (`positivity`, by [ℝ is an ordered field](#if-rfield)).

*If the two variances are equal,* their difference is $0$ (`sub_self`, by [the field laws of ℝ](#if-rfield)), so [blendVar_sub_blendVar_optimal](#thm-excess) gives $0 = (P + R) \cdot (a - \alpha)^2$. A product in a field is $0$ only if a factor is (`mul_eq_zero`, by [ℝ is an ordered field](#if-rfield)), and $P + R \neq 0$, so $(a - \alpha)^2 = 0$. A power is $0$ only if its base is (`pow_eq_zero_iff`), so $a - \alpha = 0$, and $a = \alpha$ (`sub_eq_zero`).

*If $a = \alpha$,* both sides are the same (`rfl`, with the [laws of equality](#if-eq)).
:::
::::

(thm-minval)=
::::{prf:theorem} blendVar_optimal
:enumerated: false

For all reals $P > 0$ and $R > 0$: `blendVar P R (P / (P + R)) = P · R / (P + R)`.

:::{prf:proof}
:enumerated: false
:class: dropdown

As in the proof of blendVar_sub_blendVar_optimal: $P + R \neq 0$ by `positivity`, `field_simp` clears the denominators, and `ring` proves the remaining identity, $(R^2 P + P^2 R) = P R (P + R)$ up to the common denominator, all with the laws of the [ordered field ℝ](#if-rfield). The rewriting uses the [laws of equality](#if-eq).
:::
::::

(thm-below)=
::::{prf:theorem} blendVar_optimal_lt_left, blendVar_optimal_lt_right
:enumerated: false

For all reals $P > 0$ and $R > 0$: `blendVar P R (P / (P + R)) < P` and `blendVar P R (P / (P + R)) < R`. Blending does better than either estimate alone.

:::{prf:proof}
:enumerated: false
:class: dropdown

By [blendVar_optimal](#thm-minval), the left side is $P R / (P + R)$. Since $0 < P + R$ (`positivity`, by [ℝ is an ordered field](#if-rfield)), `div_lt_iff₀` turns $P R / (P + R) < P$ into $P R < P \cdot (P + R)$, by the laws of the [field ℝ](#if-rfield). That is $0 < P^2$, which `nlinarith` proves from the product $P \cdot P > 0$ of the hypothesis $0 < P$ with itself, by the laws of the [ordered field ℝ](#if-rfield). The bound by $R$ is the same with $R \cdot R > 0$. The rewriting uses the [laws of equality](#if-eq).
:::
::::

## The goal

::::{prf:theorem} The optimal gain
:enumerated: false

Let $X$ and $Y$ be independent real random variables in $L^2$ for a measure $\mu$, with $P := \mathrm{Var}[X; \mu] > 0$ and $R := \mathrm{Var}[Y; \mu] > 0$. Among all reals $a$, the variance of $(1 - a) \cdot X + a \cdot Y$ is smallest exactly at $a = P / (P + R)$, and there it is $P R / (P + R)$, which is below both $P$ and $R$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By [variance_blend](#thm-varblend), the variance of the blend is `blendVar P R a`. It is smallest at $P / (P + R)$ by [optimal_gain](#thm-optgain), and only there by [blendVar_eq_optimal_iff](#thm-unique). Its value there is $P R / (P + R)$ by [blendVar_optimal](#thm-minval), below $P$ and $R$ by [blendVar_optimal_lt_left and blendVar_optimal_lt_right](#thm-below).
:::
::::
