---
title: The steady state
subtitle: The Riccati equation, observability, and the constant gain that the filter settles on
label: page-steady-state
# subject: Kalman filter
description: "The error covariances and the gain of the Kalman filter do not depend on the measurements. For a time-invariant model that is observable, with positive definite noise covariances, they converge to a limit that does not depend on the initial covariance: the only positive semidefinite solution of the Riccati equation; and the filter forgets its initial error."
---

The covariances and gains of the Kalman filter don't depend on the measurements, so they can be computed before the first one arrives. When the system does not change over time, they soon settle: each step adds the same uncertainty by the motion and removes the same amount by the measurement. Many programs therefore use one constant gain. This page proves that the filter settles, whatever covariance it starts from, provided that the measurements can see every part of the state. {topics}`Kalman gain; constant, Covariance matrix; in the long run`

Throughout, $F \in \mathbb R^{s \times s}$ and $H \in \mathbb R^{m \times s}$ are fixed, and the noise covariances $Q \in \mathbb R^{s \times s}$ and $R \in \mathbb R^{m \times m}$ are {term}`positive definite <Positive definite matrix>`.

## The Riccati equation

One step of the filter takes the covariance $\Pi$ of a prediction to the covariance of the next prediction. By [The Kalman update](#theorem-kalman-forms) and [The error of the no-data prediction](#lemma-no-data-prediction-error), that is

$$f(\Pi) := F \big( \Pi - \Pi H^\top (H \Pi H^\top + R)^{-1} H \Pi \big) F^\top + Q.$$

A covariance that the filter keeps forever is one with $\Pi = f(\Pi)$.

(def-riccati-equation)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-riccati equation
```
:::
::::

For example, for a state in $\mathbb R^1$ with $F = 1$ and $H = 1$, the equation is $\Pi = \frac{\Pi R}{\Pi + R} + Q$, or $\Pi^2 - Q\Pi - QR = 0$, with the positive solution $\Pi = \frac12 \big(Q + \sqrt{Q^2 + 4QR}\big)$.

(lemma-riccati-step)=
::::{prf:lemma} One step of the covariance {topics}`Riccati equation; one step, Loewner order; and the Kalman filter`
:enumerated: false

Let $\Pi$ and $\Pi'$ be {term}`positive semidefinite <Positive semidefinite matrix>`. Then $f(\Pi)$ is positive definite, $f(\Pi) \succeq Q$, and if $\Pi \preceq \Pi'$, then $f(\Pi) \preceq f(\Pi')$ ({term}`Loewner order`).

:::{prf:proof}
:enumerated: false
:class: dropdown

With $J$ from [The Joseph form](#theorem-joseph-form), and the gains $K$ of $\Pi$ and $K'$ of $\Pi'$, $f(\Pi) = F J(K, \Pi) F^\top + Q$. Here $J(K, \Pi)$ is positive semidefinite, by parts 1 and 3 of [Congruence](#theorem-congruence), so $f(\Pi) \succeq Q$, and $f(\Pi)$ is positive definite. If $\Pi \preceq \Pi'$, then

$$J(K, \Pi) \preceq J(K', \Pi) \preceq J(K', \Pi'),$$

by part 1 of The Joseph form and part 3 of [Laws of the trace and the Loewner order](#theorem-loewner-and-trace). The same part gives $f(\Pi) \preceq f(\Pi')$.
:::
::::

## Observability

If the sensors cannot see some part of the state, not even through its effect on later states, then the uncertainty about that part can grow without bound. The next definition excludes this.

(def-observable-pair)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-observable pair
```
:::
::::

For example, for the robot, $H = \begin{bmatrix} 1 & 0 \end{bmatrix}$ and $HF = \begin{bmatrix} 1 & 0.5 \end{bmatrix}$. If $Hx = 0$ and $HFx = 0$, then $x_1 = 0$ and $0.5 \, x_2 = 0$, so the pair is observable: the position sensor sees the velocity through the change of the position. With a sensor for the velocity only, $H = \begin{bmatrix} 0 & 1 \end{bmatrix} = HF$, the pair is not observable: the sensor never reveals where the robot started.

(lemma-bounded-filter-covariance)=
::::{prf:lemma} The covariance stays bounded {topics}`Observable pair; keeps the covariance bounded`
:enumerated: false

If $(F, H)$ is an {term}`observable pair`, then some positive semidefinite $C \in \mathbb R^{s \times s}$ has $f^k(0) \preceq C$ for every $k$, where $f^k(0)$ is the result of applying $f$ to $0$ $k$ times ({term}`positive semidefinite matrix`, {term}`Loewner order`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Consider [the batch model](#theorem-batch-model) with $P_0 := I$ and its Kalman filter iterates $P_n$. The covariances of the predictions are $\Pi_n := F P_{n - 1} F^\top + Q$, so $\Pi_{n + 1} = f(\Pi_n)$. Since $0 \preceq \Pi_1$, [One step of the covariance](#lemma-riccati-step) gives $f^n(0) \preceq f^n(\Pi_1) = \Pi_{n + 1}$, by induction on $n$. We bound $P_n$ for $n \ge s$ by comparing the filter with an estimate that uses the last $s$ measurements only.

Let $i := n - s + 1$, and let $O$ be the matrix with the block rows $H, HF, \ldots, HF^{s - 1}$. By observability, $Ox = 0$ only for $x = 0$, so $O$ has {term}`full column rank`, by part 2 of [Rank](#theorem-rank), and $O^\top O$ is invertible, by [Weighted Gram matrices](#theorem-full-column-rank-gram). In the batch model, the state rows say that $x_j = F x_{j - 1} + w_j - y_j$, where $y_j$ is the entry of the data vector in that row, whose value is $0$. So $x_{i + j}$ is $F^j x_i$ plus a combination of the $w$ and $y$ of the steps $i + 1, \ldots, i + j$, and the stacked $(z_i, \ldots, z_n)$ is $O x_i$ plus a combination of these and of $v_i, \ldots, v_n$. Hence $F^{s - 1} (O^\top O)^{-1} O^\top$ times the stacked $(z_i, \ldots, z_n)$, plus a combination of the $y_j$, is $x_n$ plus a combination of $w_{i + 1}, \ldots, w_n, v_i, \ldots, v_n$. All the coefficients depend on $F$ and $H$ only, not on $n$. So this is a linear estimate of $x_n$ from the data whose error does not depend on the unknown states, and whose error covariance is a matrix $C'$ that does not depend on $n$.

Replace the last block of the {term}`best linear unbiased estimator` of the trajectory by this estimate. The result is an {term}`unbiased linear estimator` of the trajectory, so its error covariance is at least that of the best one, and by part 4 of [Congruence](#theorem-congruence) the same holds for the last diagonal blocks: $P_n \preceq C'$, since $P_n$ is the error covariance of the last block of the best one, by [Forward elimination is the Kalman filter](#theorem-forward-elimination-filter). So $f^n(0) \preceq \Pi_{n + 1} \preceq C := F C' F^\top + Q$ for $n \ge s$. For $n < s$, $f^n(0) \preceq f^s(0) \preceq C$, since $0 \preceq f(0)$ gives $f^n(0) \preceq f^{n + 1}(0)$ for every $n$, by One step of the covariance.
:::
::::

## Convergence

(theorem-steady-state)=
::::{prf:theorem} The steady state of the Kalman filter {topics}`Riccati equation; solution, Kalman gain; steady state, Observable pair; and the steady state`
:enumerated: false

Let $(F, H)$ be an {term}`observable pair`, and let $Q$ and $R$ be {term}`positive definite <Positive definite matrix>`.

1. Exactly one {term}`positive semidefinite matrix` $\Pi_\infty$ solves the {term}`Riccati equation`, and it is positive definite.
2. For every positive semidefinite $\Pi_0$, the covariances $f^k(\Pi_0)$ converge to $\Pi_\infty$, entry by entry ({term}`convergent sequence`).
3. Let $K := \Pi_\infty H^\top (H \Pi_\infty H^\top + R)^{-1}$ be the steady gain, and $A := F(I - KH)$. Then the entries of $A^k$ converge to $0$. So the filter with the constant gain $K$ forgets its initial error.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Convergence of matrices.* If $M_k$ are symmetric matrices such that $x^\top M_k x$ converges for every $x$, then the entries of $M_k$ converge, since $2 M_{ij} = (e_i + e_j)^\top M (e_i + e_j) - M_{ii} - M_{jj}$ for symmetric $M$ ({term}`bilinear form`).

*A solution.* By [One step of the covariance](#lemma-riccati-step), $0 \preceq f(0)$ gives $f^k(0) \preceq f^{k + 1}(0)$, by induction. By [The covariance stays bounded](#lemma-bounded-filter-covariance), for every $x$ the numbers $x^\top f^k(0) x$ are increasing and bounded, so they converge, by [Monotone convergence for sequences](#theorem-monotone-convergence-for-sequences). Let $\Pi_\infty$ be the limit of the $f^k(0)$. It is positive semidefinite and at least $Q$, hence positive definite, by part 6 of [the limit laws](#theorem-limit-laws). The entries of $f(\Pi)$ are computed from those of $\Pi$ by sums, products and one inverse. The inverses converge too: let $S_k := H f^k(0) H^\top + R$ and $S := H \Pi_\infty H^\top + R$, so $S_k^{-1} - S^{-1} = S_k^{-1} (S - S_k) S^{-1}$. Here $S_k \succeq R \succeq \gamma I$ for some $\gamma > 0$, by [the spectral theorem](#theorem-spectral) and [Eigenvalues of positive semidefinite matrices](#theorem-definite-eigenvalues). So $\gamma \|x\|^2 \le x^\top S_k x \le \|x\| \, \|S_k x\|$ for every $x$, by the [Cauchy–Schwarz inequality](#theorem-cauchy-schwarz), and $\|S_k^{-1} y\| \le \|y\|/\gamma$ for every $y$: the entries of $S_k^{-1}$ are bounded, and those of $S - S_k$ converge to $0$. So the limit laws give $f(f^k(0)) \to f(\Pi_\infty)$, and $\Pi_\infty = f(\Pi_\infty)$.

*Part 3.* With $J$ from [The Joseph form](#theorem-joseph-form), $\Pi_\infty = F J(K, \Pi_\infty) F^\top + Q = A \Pi_\infty A^\top + F K R K^\top F^\top + Q \succeq A \Pi_\infty A^\top + Q$. By the spectral theorem and Eigenvalues of positive semidefinite matrices, some $\alpha > 0$ and $\beta > 0$ have $Q \succeq \alpha I$ and $\Pi_\infty \preceq \beta I$. So $Q \succeq \delta \Pi_\infty$ for some $\delta$ with $0 < \delta < 1$, and $A \Pi_\infty A^\top \preceq (1 - \delta) \Pi_\infty$. By induction, with part 3 of [Laws of the trace and the Loewner order](#theorem-loewner-and-trace), $A^k \Pi_\infty (A^k)^\top \preceq (1 - \delta)^k \Pi_\infty$. Since $\Pi_\infty \succeq \alpha I$, every $x$ has $\alpha \|(A^k)^\top x\|^2 \le (1 - \delta)^k x^\top \Pi_\infty x$, which converges to $0$ by [Standard limits](#lemma-standard-limits) ({term}`Euclidean norm`).

*Part 2.* Let $\Pi_k := f^k(\Pi_0)$. From below, $f^k(0) \preceq \Pi_k$, by One step of the covariance. From above, part 1 of The Joseph form gives $\Pi_{k + 1} \preceq F J(K, \Pi_k) F^\top + Q = A \Pi_k A^\top + F K R K^\top F^\top + Q$. Subtracting the equation for $\Pi_\infty$, $\Pi_{k + 1} - \Pi_\infty \preceq A (\Pi_k - \Pi_\infty) A^\top$, so $\Pi_k - \Pi_\infty \preceq A^k (\Pi_0 - \Pi_\infty) (A^k)^\top$, by induction. So $x^\top \Pi_k x$ lies between two sequences that converge to $x^\top \Pi_\infty x$, by part 3, and converges to it, by part 7 of the limit laws.

*Part 1.* $\Pi_\infty$ is a solution. If $\Pi$ is another one, then $f^k(\Pi) = \Pi$ for every $k$, so $\Pi = \Pi_\infty$ by part 2.
:::
::::

For example, the robot's gain is $(0.969, 0.385)$ at the first step, $(0.718, 0.595)$ at the fourth and $(0.588, 0.333)$ at the eighth, and its limit is about $(0.579, 0.324)$. In the long run, the filter moves its position by $58\%$ of the innovation. The standard deviation of the position error settles at about $\sqrt{0.0232} \approx 0.15$, which is better than the sensor's $0.2$.

The hypotheses can be weakened [@simon-optimal-state-estimation, sec. 7.3]. The pair need only be *detectable*: the part of the state that the sensors never see must decay by itself. And $Q$ may be singular, as long as the noise reaches every part of the state that does not decay by itself. The proofs of these versions use eigenvalues of matrices that are not symmetric, which this book does not treat.
