---
title: Minimum-variance estimates
subtitle: The best linear estimate of a random vector from another, by orthogonal projection, and its update with new measurements
label: page-minimum-variance
# subject: Kalman filter
description: "Masnadi-Shirazi, Masnadi-Shirazi and Dastgheib's minimum-variance estimate β̂ = E[βyᵀ](E[yyᵀ])⁻¹y as an orthogonal projection, its error covariance, its two forms for a linear model with a random parameter, its behavior under linear maps and weighted errors, and its update with a new measurement through the innovation."
---

When the unknown is itself random, with a known covariance, its best linear estimate from a measurement uses that knowledge too. Masnadi-Shirazi, Masnadi-Shirazi and Dastgheib find it as the orthogonal projection of the unknown onto the span of the measurements, in the space of [random variables as vectors](#page-random-variables-as-vectors) [@masnadi-shirazi-step-by-step, sec. 5]. This page proves their Theorems 5.1 to 5.4 and their worked update, which together contain the Kalman measurement update.

Throughout, $\mu$ is a {term}`probability measure`, $E$ means $E_\mu$, and $\beta \in \mathbb R^n$ and $y \in \mathbb R^m$ are {term}`random vectors <Random vector>` with {term}`square-integrable <Square-integrable function>` coordinates. A *linear estimate* of $\beta$ from $y$ is $K y$ for a fixed $K \in \mathbb R^{n \times m}$, and its *error matrix* is $E[(\beta - Ky)(\beta - Ky)^\top]$, whose trace is its mean squared error $E\|\beta - Ky\|^2$.

## The minimum-variance estimate

(theorem-minimum-variance-estimate)=
::::{prf:theorem} The minimum-variance estimate {topics}`Minimum-variance estimate, Orthogonal projection; of a random vector, Mean squared error; least among linear estimates`
:enumerated: false

Suppose $E[y y^\top]$ is {term}`invertible <Invertible matrix>`, let $K^* := E[\beta y^\top] \, E[y y^\top]^{-1}$ and $\hat \beta := K^* y$ ({term}`mean matrix`, {term}`outer product`). Then:

1. each coordinate $\hat \beta_i$ is the {term}`orthogonal projection` of $\beta_i$ onto the span of $y_1, \ldots, y_m$, for the semi-inner product $E[XY]$;
2. *(orthogonality)* $E[(\beta - \hat\beta) y^\top] = 0$;
3. for every linear estimate $K y$, $E[(\beta - Ky)(\beta - Ky)^\top] \succeq E[(\beta - \hat\beta)(\beta - \hat\beta)^\top]$ ({term}`Loewner order`), so $\hat \beta$ has the least mean squared error of all linear estimates, and the least error variance in each coordinate;
4. $E[(\beta - \hat\beta)(\beta - \hat\beta)^\top] = E[\beta\beta^\top] - E[\beta y^\top] \, E[y y^\top]^{-1} E[y \beta^\top]$;
5. if $E\beta = 0$ and $E y = 0$, then $E \hat \beta = E \beta$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $G := E[y y^\top]$, the {term}`Gram matrix` of $y_1, \ldots, y_m$ by part 3 of [Square-integrable random variables](#theorem-l2-semi-inner-product), and $B := E[\beta y^\top]$, whose $i$-th row has entries $\langle \beta_i, y_j \rangle$. $G$ is symmetric, and so is $G^{-1}$, by part 4 of [Laws of the inverse](#lemma-inverse-laws).

*Part 1.* The $i$-th row of $K^* = B G^{-1}$ is $(G^{-1} b)^\top$ with $b_j = \langle \beta_i, y_j \rangle$, which are the coefficients in the definition of the {term}`orthogonal projection`.

*Part 2* is part 1 of [The orthogonal projection](#theorem-orthogonal-projection), coordinate by coordinate: $E[(\beta_i - \hat\beta_i) y_j] = 0$. Equivalently, $E[(\beta - K^* y) y^\top] = B - K^* G = 0$, by part 2 of [Laws of the mean vector](#theorem-mean-laws).

*Part 3.* $\beta - Ky = (\beta - \hat\beta) + (K^* - K) y$. By part 2, the cross terms of the outer product have mean $E[(\beta - \hat\beta) y^\top](K^* - K)^\top = 0$, so

$$E[(\beta - Ky)(\beta - Ky)^\top] = E[(\beta - \hat\beta)(\beta - \hat\beta)^\top] + (K^* - K) G (K^* - K)^\top,$$

and the last term is positive semidefinite by [Gram matrices](#lemma-gram-matrices) and part 1 of [Congruence](#theorem-congruence). Part 3 of [Laws of the trace and the Loewner order](#theorem-loewner-and-trace) compares traces and diagonal entries.

*Part 4.* By part 2, $E[(\beta - \hat\beta)(\beta - \hat\beta)^\top] = E[(\beta - \hat\beta) \beta^\top] = E[\beta\beta^\top] - K^* E[y \beta^\top]$.

*Part 5.* $E \hat\beta = K^* E y = 0 = E\beta$, by part 1 of Laws of the mean vector.
:::
::::

For random vectors with mean $0$, the error matrix is the error covariance, and $E[y y^\top] = \operatorname{Cov}(y)$, by part 1 of [Laws of the covariance matrix](#theorem-covariance-laws). Masnadi-Shirazi, Masnadi-Shirazi and Dastgheib call $\hat\beta$ the *minimum-variance estimate*.

## A linear model with a random parameter

(theorem-minimum-variance-linear-model)=
::::{prf:theorem} Minimum-variance estimates in a linear model {topics}`Minimum-variance estimate; in a linear model, Linear model; with a random parameter`
:enumerated: false

Suppose $y = W\beta + \varepsilon$ for a fixed $W \in \mathbb R^{m \times n}$ and a random vector $\varepsilon$ with square-integrable coordinates, where $E[\varepsilon \varepsilon^\top] = Q$, $E[\beta\beta^\top] = R$ and $E[\varepsilon \beta^\top] = 0$, and suppose $W R W^\top + Q$ is invertible. Then $E[yy^\top] = WRW^\top + Q$, and

1. $\hat\beta = R W^\top (W R W^\top + Q)^{-1} y$, with error matrix $R - R W^\top (W R W^\top + Q)^{-1} W R$;
2. if moreover $Q$ and $R$ are {term}`positive definite <Positive definite matrix>`, then $\hat\beta = (W^\top Q^{-1} W + R^{-1})^{-1} W^\top Q^{-1} y$, with error matrix $(W^\top Q^{-1} W + R^{-1})^{-1}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By part 2 of [Laws of the mean vector](#theorem-mean-laws) and part 5 of [Laws of the dot product](#theorem-dot-product-laws), $E[y y^\top] = W E[\beta\beta^\top] W^\top + W E[\beta \varepsilon^\top] + E[\varepsilon \beta^\top] W^\top + E[\varepsilon\varepsilon^\top] = W R W^\top + Q$, and $E[\beta y^\top] = R W^\top$, since $E[\beta\varepsilon^\top] = E[\varepsilon\beta^\top]^\top = 0$. [The minimum-variance estimate](#theorem-minimum-variance-estimate) gives part 1, with $E[y\beta^\top] = W R$, since $R$ is symmetric.

*Part 2.* The [Push-through identity](#theorem-push-through-identity), with $C := R$, $U := W^\top$ and $A := Q$, gives $R W^\top (Q + W R W^\top)^{-1} = (R^{-1} + W^\top Q^{-1} W)^{-1} W^\top Q^{-1}$, and the [Woodbury matrix identity](#theorem-woodbury-identity), with $A := R^{-1}$, $U := W^\top$, $C := Q^{-1}$, $V := W$, gives $(R^{-1} + W^\top Q^{-1} W)^{-1} = R - R W^\top (Q + W R W^\top)^{-1} W R$; the matrices inverted are positive definite by part 3 of [Congruence](#theorem-congruence), hence invertible.
:::
::::

Part 2 shows how the Gauss–Markov estimate of the [Least squares](#page-linear-model) page arises: as $R^{-1}$ shrinks to $0$, which describes a parameter about which nothing is known in advance, $(W^\top Q^{-1} W + R^{-1})^{-1} W^\top Q^{-1}$ tends to $(W^\top Q^{-1} W)^{-1} W^\top Q^{-1}$ [@masnadi-shirazi-step-by-step, sec. 5.1].

(theorem-minimum-variance-transforms)=
::::{prf:theorem} Linear maps and weighted errors {topics}`Minimum-variance estimate; under a linear map`
:enumerated: false

Under the hypotheses of [The minimum-variance estimate](#theorem-minimum-variance-estimate):

1. for every fixed $T \in \mathbb R^{k \times n}$, the minimum-variance estimate of $T\beta$ is $T\hat\beta$;
2. for every {term}`positive semidefinite matrix` $P \in \mathbb R^{n \times n}$ and every linear estimate $Ky$, $E[(\beta - Ky)^\top P (\beta - Ky)] \ge E[(\beta - \hat\beta)^\top P (\beta - \hat\beta)]$ ({term}`bilinear form`).

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* $E[T\beta y^\top] E[yy^\top]^{-1} = T K^*$, by part 2 of [Laws of the mean vector](#theorem-mean-laws).

*Part 2.* Let $S := P^{1/2}$ ({term}`matrix square root`), so $P = S S$ with $S$ symmetric. Then $(\beta - Ky)^\top P (\beta - Ky) = \|S\beta - SKy\|^2$, and $S\hat\beta$ is the minimum-variance estimate of $S\beta$ by part 1, so part 3 of [The minimum-variance estimate](#theorem-minimum-variance-estimate), applied to $S\beta$ and the linear estimate $SKy$, gives the claim.
:::
::::

## Updating with a new measurement

Suppose $\beta$ has already been estimated from past measurements $y_p$, and a new measurement $y = W \beta + \varepsilon$ arrives. The update adds to the old estimate the minimum-variance estimate of $\beta$ from the innovation $y - W\hat\beta$, the part of the new measurement that the old estimate does not predict [@masnadi-shirazi-step-by-step, sec. 5.3].

(theorem-minimum-variance-update)=
::::{prf:theorem} Updating the estimate {topics}`Minimum-variance estimate; updating, Innovation; updating with it`
:enumerated: false

Let $y_p \in \mathbb R^p$ be a random vector with square-integrable coordinates and $E[y_p y_p^\top]$ {term}`invertible <Invertible matrix>`, let $\hat\beta := E[\beta y_p^\top] E[y_p y_p^\top]^{-1} y_p$ be the minimum-variance estimate of $\beta$ from $y_p$, with error matrix $\Re := E[(\beta - \hat\beta)(\beta - \hat\beta)^\top]$, and let $y = W\beta + \varepsilon$ with $E[\varepsilon y_p^\top] = 0$, $E[\varepsilon \beta^\top] = 0$ and $E[\varepsilon\varepsilon^\top] = Q$, where $W \Re W^\top + Q$ is invertible. Then:

1. the {term}`innovation` $\tilde y := y - W\hat\beta$ has $E[\beta \tilde y^\top] = \Re W^\top$ and $E[\tilde y \tilde y^\top] = W \Re W^\top + Q$;
2. the minimum-variance estimate of $\beta$ from the {term}`stacked vector` of $y_p$ and $y$ is
   $$\hat{\hat\beta} = \hat\beta + \Re W^\top (W \Re W^\top + Q)^{-1} (y - W\hat\beta),$$
   with error matrix $\Re - \Re W^\top (W \Re W^\top + Q)^{-1} W \Re$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Orthogonality.* By part 2 of [The minimum-variance estimate](#theorem-minimum-variance-estimate), $E[(\beta - \hat\beta) y_p^\top] = 0$, and $\hat\beta$ is $y_p$ times a fixed matrix, so $E[(\beta - \hat\beta)\hat\beta^\top] = 0$ and $E[\varepsilon\hat\beta^\top] = 0$, by part 2 of [Laws of the mean vector](#theorem-mean-laws).

*Part 1.* $\tilde y = W(\beta - \hat\beta) + \varepsilon$. So $E[\beta \tilde y^\top] = E[\beta(\beta - \hat\beta)^\top] W^\top = \Re W^\top$, since $E[\beta(\beta - \hat\beta)^\top] = E[(\beta - \hat\beta)(\beta - \hat\beta)^\top] + E[\hat\beta(\beta - \hat\beta)^\top] = \Re$ and $E[\beta\varepsilon^\top] = 0$. And $E[\tilde y\tilde y^\top] = W \Re W^\top + Q$, since the cross terms $E[(\beta - \hat\beta)\varepsilon^\top]$ are $0$.

*Part 2.* The coordinates of $\tilde y$ are those of $y$ minus their {term}`orthogonal projections <Orthogonal projection>` onto the span of the coordinates of $y_p$: by part 1 of [Linear maps and weighted errors](#theorem-minimum-variance-transforms), the projection of $W\beta$ is $W\hat\beta$, and that of $\varepsilon$ is $0$, since $E[\varepsilon y_p^\top] = 0$. The {term}`Gram matrix` of the coordinates of $y_p$ and $y$ together has the invertible block $E[y_p y_p^\top]$ with Schur complement $E[\tilde y \tilde y^\top] = W\Re W^\top + Q$, as in the proof of [Updating a projection](#theorem-projection-update), so it is invertible by part 1 of [Inverse and determinant of a block matrix](#theorem-block-inverse). [Updating a projection](#theorem-projection-update) then gives, coordinate by coordinate, $\hat{\hat\beta} = \hat\beta + E[\beta \tilde y^\top] E[\tilde y\tilde y^\top]^{-1} \tilde y$, which is the formula by part 1. The error matrix follows from part 4 of [The minimum-variance estimate](#theorem-minimum-variance-estimate) applied to $\beta - \hat\beta$ and $\tilde y$: it is $\Re - \Re W^\top (W\Re W^\top + Q)^{-1} W \Re$, since $\beta - \hat{\hat\beta} = (\beta - \hat\beta) - \Re W^\top (W\Re W^\top + Q)^{-1} \tilde y$, and $E[(\beta - \hat\beta)\tilde y^\top] = \Re W^\top$ by the computation of part 1.
:::
::::

This is the Kalman measurement update, written with $\Re$ for the predicted covariance and $W$ for the measurement matrix: the gain is $\Re W^\top (W\Re W^\top + Q)^{-1}$, and the innovation is $y - W\hat\beta$. The [Projection derivation](#page-projection-derivation) page applies it at every step.
