---
title: Optimal Gain
subtitle: The blend of two estimates with independent errors that has the smallest variance
label: page-optimal-gain
# subject: Kalman filter
description: "Two estimates of the same quantity, with independent errors of variances P and R, are blended as (1 − a) X + a Y. This chapter proves that the variance of the blend is smallest exactly at the gain a = P / (P + R), where it is P R / (P + R), below both P and R."
---

:::{figure}
:label: figure-optimal-gain-dependency-graph

```{anywidget} ../../../static/widgets/mermaid/mermaid.mjs
:css: ../../../static/widgets/mermaid/mermaid.css
{ "src": "/data/math/optimal-gain.mmd", "label": "Dependency graph of the optimal gain for blending two estimates with independent errors, on top of the variance of a combination of independent random variables from the Probabilities chapter, down to the interface that either foundation proves" }
```

The optimal gain for blending two estimates with independent errors, on top of the whole [Probabilities](#page-probabilities) diagram and, beneath it, the [interface](#page-foundations). The variance of the blend $(1 - a) X + a Y$ is $v(a) = (1 - a)^2 P + a^2 R$, where $P$ and $R$ are the variances of $X$ and $Y$. It is smallest exactly at the gain $a = P / (P + R)$, where it is $P R / (P + R)$, below both $P$ and $R$. As in the chapters below it, solid arrows go to the {term}`definitions <Intensional definition>` that a node uses, and dashed arrows go to the lemmas and theorems that its proof uses. Drag to pan, pinch or hold Ctrl/⌘ and scroll to zoom, and press Fit to see the whole graph again.
:::

Two measurements $X$ and $Y$ of the same unknown quantity have independent errors, with variances $P > 0$ and $R > 0$. Blending them as $(1 - a) X + a Y$ gives another estimate, and the *gain* $a$ says how far it moves from $X$ toward $Y$. This chapter finds the gain whose blend has the smallest variance. It is the step at the heart of the Kalman filter, where $P$ is the variance of the prediction and $R$ the variance of the measurement.

The file [OptimalGain.lean](../../../static/data/math/OptimalGain.lean) states and proves each theorem of this page in the Lean proof assistant, which checks it against the Mathlib library.

## The optimal gain

The first theorem turns the probability into algebra: the variance of the blend is a quadratic function of the gain. The others study that function, by computations in the ordered field $\mathbb R$ with the laws of [ℝ is an ordered field](#interface-real-ordered-field). Throughout, $P > 0$ and $R > 0$ are real numbers, $s := P + R$, and $\alpha := P / s$. Then $0 < s$, since a sum of positive numbers in an ordered field is positive, so $s \neq 0$ and $\alpha$ is defined.

(def-blended-variance)=
::::{div}
% lean: LeanProofs.blendVar
:::{admonition}
:class: dictionary
```{embed} #term-blended variance
```

The squares are the powers $a^2 = a \cdot a$ in the [ordered field ℝ](#interface-real-ordered-field).
:::
::::

(theorem-variance-of-blend)=
::::{prf:theorem} Variance of the blend {topics}`Variance; of a blend, Blended variance; formula`
:enumerated: false
% lean: LeanProofs.variance_blend

Let $\mu$ be a {term}`probability measure`, and let $X, Y \in L^2(\mu)$ ({term}`square-integrable functions <Square-integrable function>`) be {term}`independent <Independent functions>`. Let $v$ be the {term}`blended variance` for $P := \operatorname{Var}_\mu(X)$ and $R := \operatorname{Var}_\mu(Y)$ ({term}`variance`). For every real number $a$:

$$\operatorname{Var}_\mu\big((1 - a) X + a Y\big) = v(a).$$

:::{prf:proof}
:enumerated: false
:class: dropdown

[Variance of a combination of independent random variables](#theorem-variance-of-combination), with $1 - a$ and $a$ as its two coefficients, gives $\operatorname{Var}_\mu((1 - a) X + a Y) = (1 - a)^2 \operatorname{Var}_\mu(X) + a^2 \operatorname{Var}_\mu(Y)$, which is $v(a)$ by the definition of the {term}`blended variance`.
:::
::::

(theorem-excess-variance)=
::::{prf:theorem} Excess variance of a gain
:enumerated: false
% lean: LeanProofs.blendVar_sub_blendVar_optimal

For real numbers $P > 0$ and $R > 0$, let $v$ be the {term}`blended variance`, $s := P + R$ and $\alpha := P / s$. For every real number $a$:

$$v(a) - v(\alpha) = s \, (a - \alpha)^2.$$

:::{prf:proof}
:enumerated: false
:class: dropdown

We complete the square. Expanding $v$, and using $s \alpha = P$ and $s \alpha^2 = P^2 / s$,

$$v(a) = P - 2 a P + a^2 P + a^2 R = s a^2 - 2 a P + P = s \, (a - \alpha)^2 + P - \frac{P^2}{s},$$

because $s \, (a - \alpha)^2 = s a^2 - 2 a \, s \alpha + s \alpha^2 = s a^2 - 2 a P + P^2 / s$. The constant $P - P^2 / s$ doesn't depend on $a$, and $(\alpha - \alpha)^2 = 0$, so $v(\alpha) = P - P^2 / s$ and $v(a) - v(\alpha) = s \, (a - \alpha)^2$. Each step uses the laws of [ℝ is an ordered field](#interface-real-ordered-field), with $s \neq 0$.
:::
::::

(theorem-optimal-gain)=
::::{prf:theorem} The gain P / (P + R) gives the smallest variance {topics}`Kalman gain; in one dimension, Blended variance; smallest`
:enumerated: false
% lean: LeanProofs.optimal_gain

For real numbers $P > 0$ and $R > 0$, let $v$ be the {term}`blended variance`. For every real number $a$: $v\big(P / (P + R)\big) \le v(a)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $s := P + R$ and $\alpha := P / s$. By [Excess variance of a gain](#theorem-excess-variance), $v(a) - v(\alpha) = s \, (a - \alpha)^2$. In an ordered field a square is nonnegative, since it is $c \cdot c$ or $(-c) \cdot (-c)$ for some $c \ge 0$, and a product of nonnegative numbers is nonnegative. So $(a - \alpha)^2 \ge 0$, and with $s > 0$, $s \, (a - \alpha)^2 \ge 0$. Adding $v(\alpha)$ to both sides gives $v(a) \ge v(\alpha)$. All of this uses the laws of [ℝ is an ordered field](#interface-real-ordered-field).
:::
::::

(theorem-optimal-gain-unique)=
::::{prf:theorem} The optimal gain is unique {topics}`Kalman gain; uniqueness`
:enumerated: false
% lean: LeanProofs.blendVar_eq_optimal_iff

For real numbers $P > 0$ and $R > 0$, let $v$ be the {term}`blended variance`. For every real number $a$: $v(a) = v\big(P / (P + R)\big)$ exactly when $a = P / (P + R)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $s := P + R$ and $\alpha := P / s$.

*If $v(a) = v(\alpha)$,* then $v(a) - v(\alpha) = 0$, so [Excess variance of a gain](#theorem-excess-variance) gives $s \, (a - \alpha)^2 = 0$. In a field a product is $0$ only if a factor is, since otherwise multiplying by the inverses of both factors would give $1 = 0$. As $s \neq 0$, $(a - \alpha)^2 = 0$, so $a - \alpha = 0$ by the same reason, and $a = \alpha$.

*If $a = \alpha$,* then $v(a) = v(\alpha)$, since both sides are the same number.

Both directions use the laws of [ℝ is an ordered field](#interface-real-ordered-field).
:::
::::

(theorem-minimal-variance)=
::::{prf:theorem} The smallest variance
:enumerated: false
% lean: LeanProofs.blendVar_optimal

For real numbers $P > 0$ and $R > 0$, let $v$ be the {term}`blended variance`. Then $v\big(P / (P + R)\big) = P R / (P + R)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $s := P + R$ and $\alpha := P / s$. Then $1 - \alpha = (s - P) / s = R / s$, so

$$v(\alpha) = \frac{R^2}{s^2} \, P + \frac{P^2}{s^2} \, R = \frac{P R \, (R + P)}{s^2} = \frac{P R}{s},$$

by the laws of [ℝ is an ordered field](#interface-real-ordered-field), with $s \neq 0$.
:::
::::

(theorem-blend-beats-both-estimates)=
::::{prf:theorem} The blend beats both estimates {topics}`Blended variance; smaller than both variances`
:enumerated: false
% lean: LeanProofs.blendVar_optimal_lt_left, LeanProofs.blendVar_optimal_lt_right

For real numbers $P > 0$ and $R > 0$, let $v$ be the {term}`blended variance`. Then $v\big(P / (P + R)\big) < P$ and $v\big(P / (P + R)\big) < R$. Blending does better than either estimate alone.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $s := P + R > 0$. By [The smallest variance](#theorem-minimal-variance), $v(P / s) = P R / s$. Multiplying by $s > 0$ keeps strict inequalities, so $P R / s < P$ holds exactly when $P R < P s = P^2 + P R$, that is, when $0 < P^2$, which holds because $P > 0$ and a product of positive numbers is positive. The bound by $R$ is the same with $0 < R^2$. All of this uses the laws of [ℝ is an ordered field](#interface-real-ordered-field).
:::
::::

## The goal

(theorem-optimal-blend-of-two-estimates)=
::::{prf:theorem} The optimal gain
:enumerated: false
% lean: LeanProofs.variance_blend, LeanProofs.optimal_gain, LeanProofs.blendVar_eq_optimal_iff, LeanProofs.blendVar_optimal, LeanProofs.blendVar_optimal_lt_left, LeanProofs.blendVar_optimal_lt_right

Let $\mu$ be a {term}`probability measure`, and let $X, Y \in L^2(\mu)$ ({term}`square-integrable functions <Square-integrable function>`) be {term}`independent <Independent functions>`, with $P := \operatorname{Var}_\mu(X) > 0$ and $R := \operatorname{Var}_\mu(Y) > 0$ ({term}`variance`). Among all real numbers $a$, the variance of $(1 - a) X + a Y$ is smallest exactly at $a = P / (P + R)$, and there it is $P R / (P + R)$, which is below both $P$ and $R$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By [Variance of the blend](#theorem-variance-of-blend), the variance of $(1 - a) X + a Y$ is $v(a)$, for the {term}`blended variance` $v$. It is smallest at $P / (P + R)$ by [The gain P / (P + R) gives the smallest variance](#theorem-optimal-gain), and only there by [The optimal gain is unique](#theorem-optimal-gain-unique). Its value there is $P R / (P + R)$ by [The smallest variance](#theorem-minimal-variance), and that value is below $P$ and $R$ by [The blend beats both estimates](#theorem-blend-beats-both-estimates).
:::
::::
