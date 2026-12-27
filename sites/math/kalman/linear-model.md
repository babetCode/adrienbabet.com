---
title: Least squares and the Gauss–Markov theorem
subtitle: The best linear unbiased estimate from noisy linear measurements, by weighted least squares, and why no unbiased estimator does better under Gaussian noise
label: page-linear-model
# subject: Kalman filter
description: "Linear models y = Ax + n, unbiased linear estimators, weighted least squares, the Gauss–Markov theorem that (AᵀR⁻¹A)⁻¹AᵀR⁻¹y is the best linear unbiased estimator with error covariance (AᵀR⁻¹A)⁻¹, its derivation by whitening and by minimum-norm rows, maximum likelihood under Gaussian noise, and the Cramér–Rao bound, which the estimator attains."
---

Chiani, Petris and Win derive the whole Kalman filter from one tool: the best linear unbiased estimate of the unknown in a linear model with noise [@chiani-simple-derivation, Tool 1]. Masnadi-Shirazi, Masnadi-Shirazi and Dastgheib derive the same estimate in a different way, one row of its gain at a time [@masnadi-shirazi-step-by-step, sec. 4]. This page proves the tool, the Gauss–Markov theorem, by both routes, and the two facts that Chiani, Petris and Win cite about it: under Gaussian noise it is also the maximum likelihood estimate, and it attains the Cramér–Rao bound, so that no unbiased estimator, linear or not, has a smaller error covariance.

Throughout, $\mu$ is a {term}`probability measure` and $E$ means $E_\mu$.

## Linear models and unbiased estimators

(def-linear-model)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-linear model
```
:::
::::

For example, a sensor that measures the robot's position twice, with independent errors of variances $0.04$ and $0.09$, gives the linear model $y = \begin{bmatrix} 1 & 0 \\ 1 & 0 \end{bmatrix} x + n$ with $R = \begin{bmatrix} 0.04 & 0 \\ 0 & 0.09 \end{bmatrix}$. Its matrix does not have full column rank: position readings say nothing about velocity. Adding the prediction $F \hat x_0$ of the state as an observation of $x$, with error covariance $\tilde Q_1$, gives the model of the [Kalman update](#page-kalman-update), whose matrix $\begin{bmatrix} I \\ H \end{bmatrix}$ has full column rank.

(def-unbiased-linear-estimator)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-unbiased linear estimator
```
:::
::::

The condition $KA = I$ is exactly what makes the error of $Ky$ independent of the unknown: $Ky - x = KAx + Kn - x = Kn$. So the error has mean $0$ and covariance $K R K^\top$, by [Laws of the mean vector](#theorem-mean-laws) and part 3 of [Laws of the covariance matrix](#theorem-covariance-laws), whatever $x$ is, random or not. For a fixed $x$, $E[Ky] = KAx$, which is $x$ for every $x \in \mathbb R^n$ exactly when $KA = I$, by part 3 of the [Laws of the identity matrix](#theorem-identity-matrix-laws) applied to the vectors $x = e_j$; this is the usual meaning of "unbiased".

(def-best-linear-unbiased-estimator)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-best linear unbiased estimator
```
:::
::::

(def-weighted-least-squares-estimate)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-weighted least-squares estimate
```
:::
::::

Weighted least squares asks for the $\xi$ whose predicted measurements $A\xi$ are closest to the actual ones, measuring the misfit of each measurement in units of its noise: a measurement with large variance counts less.

## The Gauss–Markov theorem

(theorem-gauss-markov)=
::::{prf:theorem} The Gauss–Markov theorem {topics}`Gauss–Markov theorem, Best linear unbiased estimator; formula, Weighted least-squares estimate; is best`
:enumerated: false

Let $y = Ax + n$ be a {term}`linear model` in which $A$ has {term}`full column rank`, with noise covariance $R$, and let $K^* := (A^\top R^{-1} A)^{-1} A^\top R^{-1}$ ({term}`inverse matrix`, {term}`matrix transpose`). Then:

1. $K^* A = I$, and the error $K^* y - x = K^* n$ has mean $0$ and covariance $(A^\top R^{-1} A)^{-1}$;
2. every {term}`unbiased linear estimator` $Ky$ has error covariance $K R K^\top \succeq (A^\top R^{-1} A)^{-1}$ ({term}`Loewner order`), with equality only for $K = K^*$; so $K^* y$ is the {term}`best linear unbiased estimator`, and it gives each coordinate of $x$, and the sum of their variances, the smallest error variance;
3. for every value $y \in \mathbb R^m$, $K^* y$ is the {term}`weighted least-squares estimate`, the only minimizer of $\xi \mapsto (y - A\xi)^\top R^{-1} (y - A\xi)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

$A^\top R^{-1} A$ is positive definite and invertible by [Weighted Gram matrices](#theorem-full-column-rank-gram), so $K^*$ is defined, and $R^{-1}$ is symmetric by [Positive definite matrices are invertible](#theorem-positive-definite-invertible).

*Part 1.* $K^* A = (A^\top R^{-1} A)^{-1} (A^\top R^{-1} A) = I$, by part 1 of the [Laws of products](#theorem-matrix-multiplication-laws). By the remark after the definition of an {term}`unbiased linear estimator`, the error has mean $0$ and covariance $K^* R K^{*\top} = (A^\top R^{-1} A)^{-1} A^\top R^{-1} R R^{-1} A (A^\top R^{-1} A)^{-1} = (A^\top R^{-1} A)^{-1}$, using the [Laws of the transpose](#theorem-transpose-laws) and part 4 of [Laws of the inverse](#lemma-inverse-laws) for the symmetric inverses.

*Part 2.* Let $D := K - K^*$, so $DA = KA - K^*A = 0$. Then $D R K^{*\top} = D R R^{-1} A (A^\top R^{-1} A)^{-1} = DA (A^\top R^{-1} A)^{-1} = 0$, and

$$K R K^\top = (K^* + D) R (K^* + D)^\top = K^* R K^{*\top} + D R D^\top,$$

since the cross terms are $D R K^{*\top}$ and its transpose. $D R D^\top$ is positive semidefinite by part 1 of [Congruence](#theorem-congruence), which is the claimed inequality. If $D R D^\top = 0$, then each row $d_i$ of $D$ has $d_i^\top R d_i = 0$, so $d_i = 0$ because $R$ is positive definite, and $K = K^*$. The variances of the coordinates are the diagonal entries of the error covariance, and their sum is its trace, so part 3 of [Laws of the trace and the Loewner order](#theorem-loewner-and-trace) compares them.

*Part 3.* $(y - A\xi)^\top R^{-1} (y - A\xi) = \xi^\top (A^\top R^{-1} A) \xi - 2 (A^\top R^{-1} y)^\top \xi + y^\top R^{-1} y$ by the [Laws of the dot product](#theorem-dot-product-laws), and [Minimizing a quadratic function](#theorem-quadratic-minimum) gives the only minimizer $(A^\top R^{-1} A)^{-1} A^\top R^{-1} y = K^* y$.
:::
::::

For $R = I$ this is ordinary least squares, $(A^\top A)^{-1} A^\top y$, with error covariance $(A^\top A)^{-1}$ [@chiani-simple-derivation, Tool 1]. Chiani, Petris and Win obtain the general case from this one by *whitening*: multiplying the model by $R^{-1/2}$ turns the noise into one with covariance $I$.

(lemma-whitening-the-model)=
::::{prf:lemma} Whitening a linear model {topics}`Whitening; of a linear model, Linear model; whitening`
:enumerated: false

Let $y = Ax + n$ be a {term}`linear model` with noise covariance $R$, and let $W := R^{-1/2}$ ({term}`inverse square root`). Then $Wy = (WA) x + Wn$ is a linear model whose noise has covariance $I$, $WA$ has {term}`full column rank` exactly when $A$ has, and the ordinary least-squares matrix of the whitened model is the $K^*$ of [The Gauss–Markov theorem](#theorem-gauss-markov): $\big((WA)^\top WA\big)^{-1} (WA)^\top W = (A^\top R^{-1} A)^{-1} A^\top R^{-1}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By [Whitening](#lemma-whitening), $W$ is symmetric with $W R W = I$ and $W W = R^{-1}$. So $\operatorname{Cov}(Wn) = W R W^\top = I$ and $E[Wn] = 0$, by [Laws of the covariance matrix](#theorem-covariance-laws) and [Laws of the mean vector](#theorem-mean-laws). $W$ is invertible, so $WAx = 0$ exactly when $Ax = 0$, and part 2 of [Rank](#theorem-rank) gives the claim about full column rank. Finally $(WA)^\top WA = A^\top W W A = A^\top R^{-1} A$ and $(WA)^\top W = A^\top R^{-1}$, by part 2 of the [Laws of the transpose](#theorem-transpose-laws).
:::
::::

## Masnadi-Shirazi's derivation, one row at a time

Masnadi-Shirazi, Masnadi-Shirazi and Dastgheib minimize the mean squared error directly. For a fixed unknown $\beta$, the mean squared error of $Ky$ splits into a bias term, which vanishes for every $\beta$ exactly when $KW = I$, and a variance term $\operatorname{tr}(K Q K^\top)$, which is a sum over the rows of $K$ [@masnadi-shirazi-step-by-step, sec. 4.1–4.3]. Each row is then the minimum-norm solution of a small linear system.

(theorem-mean-squared-error-split)=
::::{prf:theorem} Bias and variance of a linear estimate {topics}`Mean squared error; bias and variance, Unbiased linear estimator; error`
:enumerated: false

Let $y = W\beta + \varepsilon$ be a {term}`linear model` with a fixed $\beta \in \mathbb R^n$ and noise covariance $Q$, and let $K \in \mathbb R^{n \times m}$. Then

$$E\|K y - \beta\|^2 = \|(KW - I)\beta\|^2 + \operatorname{tr}(K Q K^\top) = \|(KW - I)\beta\|^2 + \sum_{i = 1}^n k_i^\top Q k_i,$$

where $k_i^\top$ is the $i$-th row of $K$ ({term}`Euclidean norm`, {term}`trace`, {term}`bilinear form`). If $W$ has {term}`full column rank`, the matrix $K$ that minimizes $\operatorname{tr}(K Q K^\top)$ subject to $K W = I$ is $K^* = (W^\top Q^{-1} W)^{-1} W^\top Q^{-1}$, and its $i$-th row is the minimum-norm solution of $W^\top k_i = e_i$.

:::{prf:proof}
:enumerated: false
:class: dropdown

$Ky$ has mean $KW\beta$ and covariance $K Q K^\top$ by [Laws of the mean vector](#theorem-mean-laws) and [Laws of the covariance matrix](#theorem-covariance-laws), and part 6 of the latter, with $c := \beta$, gives the split. The trace of $K Q K^\top$ is the sum of its diagonal entries $k_i^\top Q k_i$. The condition $KW = I$ says $W^\top k_i = e_i$ for every $i$, by part 2 of the [Laws of the transpose](#theorem-transpose-laws), one condition for each row, so the sum is least exactly when each term is. [Minimum-norm solutions](#theorem-minimum-norm-solution) gives the least $k_i^\top Q k_i$ at $k_i = Q^{-1} W (W^\top Q^{-1} W)^{-1} e_i$, which is the $i$-th row of $K^*$, transposed, by part 4 of [Laws of the inverse](#lemma-inverse-laws).
:::
::::

## Gaussian noise: maximum likelihood and the Cramér–Rao bound

When the noise is Gaussian, the measurements have a density for each value of the unknown, and two classical facts hold [@kay-estimation-theory, ch. 3 and 6]: the least-squares estimate is the value of the unknown that makes the observed measurements most likely, and no unbiased estimator, linear or not, has a smaller error covariance.

(lemma-gaussian-linear-model)=
::::{prf:lemma} Densities in a Gaussian linear model {topics}`Gaussian density; in a linear model, Linear model; with Gaussian noise`
:enumerated: false

Let $y = Ax + n$ with a fixed $x \in \mathbb R^n$ and $n \sim N(0, R)$ ({term}`Gaussian random vector`). Then $y \sim N(Ax, R)$, with density $p_x(y) := G(y; Ax, R)$ ({term}`Gaussian density`).

:::{prf:proof}
:enumerated: false
:class: dropdown

For a Borel set $B$, $\mu(y \in B) = \mu(n \in B - Ax) = \int 1_B(u + Ax) G(u; 0, R) \, du$, which [Triangular substitution](#theorem-triangular-substitution) with $L := I$ turns into $\int 1_B(v) \, G(v - Ax; 0, R) \, dv$, and $G(v - Ax; 0, R) = G(v; Ax, R)$ by definition.
:::
::::

(def-maximum-likelihood-estimate)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-maximum likelihood estimate
```
:::
::::

(theorem-least-squares-maximum-likelihood)=
::::{prf:theorem} Least squares is maximum likelihood under Gaussian noise {topics}`Maximum likelihood estimate; in a linear model, Weighted least-squares estimate; as maximum likelihood`
:enumerated: false

In the Gaussian linear model of [Densities in a Gaussian linear model](#lemma-gaussian-linear-model), with $A$ of {term}`full column rank`, the {term}`maximum likelihood estimate` of $x$ from the value $y$ is unique and equals $K^* y = (A^\top R^{-1} A)^{-1} A^\top R^{-1} y$.

:::{prf:proof}
:enumerated: false
:class: dropdown

$p_\xi(y) = c \exp\big(-\tfrac12 (y - A\xi)^\top R^{-1} (y - A\xi)\big)$ with a constant $c > 0$ that does not depend on $\xi$, and $\exp$ is increasing by part 3 of [Laws of the exponential function](#theorem-exponential-laws). So $p_\xi(y)$ is largest exactly where the quadratic is least, which is at $\xi = K^* y$ only, by part 3 of [The Gauss–Markov theorem](#theorem-gauss-markov).
:::
::::

For the Cramér–Rao bound we compare an estimator's behavior at two values $x$ and $x + h$ of the unknown. The ratio of their densities, the *likelihood ratio*, has a mean that a short computation with Gaussian densities gives; the bound then follows from the Cauchy–Schwarz inequality, a proof due to Chapman and Robbins that needs no derivatives [@chapman-robbins]. Write $E_x[g] := \int g(y) \, p_x(y) \, dy$ for the mean under the value $x$.

(def-unbiased-estimator)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-unbiased estimator
```
:::
::::

(theorem-cramer-rao-bound)=
::::{prf:theorem} The Cramér–Rao bound {topics}`Cramér–Rao bound, Unbiased estimator; least covariance`
:enumerated: false

In the Gaussian linear model of [Densities in a Gaussian linear model](#lemma-gaussian-linear-model), with $A$ of {term}`full column rank` and $J := A^\top R^{-1} A$, every {term}`unbiased estimator` $T$ of $x$ has, for every $x$,

$$E_x\big[(T(y) - x)(T(y) - x)^\top\big] \succeq J^{-1}$$

({term}`Loewner order`). The least-squares estimator $K^* y$ is unbiased and attains the bound: its error covariance is $J^{-1}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Fix $x$, and let $C := E_x[(T - x)(T - x)^\top]$, which is symmetric. For $h \in \mathbb R^n$, let $L_h(y) := p_{x + h}(y)/p_x(y)$, defined since $p_x > 0$ by [Gaussian densities are probability densities](#lemma-gaussian-density).

*Two means.* $E_x[L_h] = \int p_{x + h} = 1$, and $E_x[T L_h] = \int T \, p_{x + h} = x + h$ by unbiasedness at $x + h$. Expanding the exponents with $u := y - Ax$ and $v := Ah$, as in the proof of [Products of Gaussian densities](#theorem-gaussian-product),

$$\frac{p_{x + h}(y)^2}{p_x(y)} = p_{x + 2h}(y) \, e^{h^\top J h}, \qquad\text{so}\qquad E_x[L_h^2] = e^{h^\top J h},$$

since $-(u - v)^\top R^{-1}(u - v) + \tfrac12 u^\top R^{-1} u = -\tfrac12 (u - 2v)^\top R^{-1} (u - 2v) + v^\top R^{-1} v$, by the [Laws of the dot product](#theorem-dot-product-laws), and $v^\top R^{-1} v = h^\top J h$.

*The bound in one direction.* For $a \in \mathbb R^n$, the random variables $U := a^\top (T - x)$ and $V := L_h - 1$ on the probability space of $y$ under $p_x$ are square-integrable, with $E_x[UV] = a^\top (E_x[T L_h] - x E_x[L_h]) - a^\top(E_x[T] - x) = a^\top h$ and $E_x[V^2] = e^{h^\top J h} - 1$. By the Cauchy–Schwarz inequality, part 4 of [Square-integrable random variables](#theorem-l2-semi-inner-product), $(a^\top h)^2 \le a^\top C a \, (e^{h^\top J h} - 1)$.

*Letting $h$ shrink.* For $a \neq 0$, let $c := a^\top J^{-1} a > 0$ and $h := t J^{-1} a$ with $t := 1/(k + 1)$. Then $a^\top h = t c$ and $h^\top J h = t^2 c$, so $a^\top C a \ge c \cdot t^2 c/(e^{t^2 c} - 1)$. As $k$ grows, $s_k := t^2 c \to 0$ and $(e^{s_k} - 1)/s_k \to 1$ by [Limits of the exponential](#lemma-exponential-limits), so the right side converges to $c$, by [the limit laws](#theorem-limit-laws), and part 6 of the limit laws gives $a^\top C a \ge a^\top J^{-1} a$. So $C - J^{-1}$ is positive semidefinite.

*The least-squares estimator.* $K^* y$ is unbiased because $K^* A = I$ and $E_x[K^* y] = K^* A x$, by [Mean and covariance of a Gaussian random vector](#theorem-gaussian-mean-covariance) and [Laws of the mean vector](#theorem-mean-laws); its error covariance is $J^{-1}$ by part 1 of [The Gauss–Markov theorem](#theorem-gauss-markov).
:::
::::

The matrix $J = A^\top R^{-1} A$ is the *Fisher information* of the Gaussian linear model, and an unbiased estimator that attains the bound is called *efficient* [@kay-estimation-theory, ch. 3]. So, as Chiani, Petris and Win remark, under Gaussian noise the least-squares estimate is the maximum likelihood estimate and is efficient [@chiani-simple-derivation, Tool 1].
