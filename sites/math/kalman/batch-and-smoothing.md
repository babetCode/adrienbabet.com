---
title: Batch least squares, filtering and smoothing
subtitle: All states at once as one least-squares problem, whose forward elimination is the Kalman filter and whose back substitution is the Rauch–Tung–Striebel smoother
label: page-batch-and-smoothing
# subject: Kalman filter
description: "Stacking the prior, the state equations and the measurements of n steps gives one linear model for the whole trajectory; its normal equations are block tridiagonal; forward elimination reproduces the Kalman filter, proving that the filter's output at each time is the best linear unbiased estimate from all measurements so far; and back substitution gives the Rauch–Tung–Striebel smoother and its covariances, which are never larger than the filter's."
---

The Kalman filter is a recursion, but it solves a problem that involves all the measurements at once: estimate every state of a trajectory from every measurement. Chiani, Petris and Win write that problem as a single linear model for the whole trajectory, whose normal equations are block tridiagonal [@chiani-simple-derivation, sec. "Sequence of observations"]. Solving them by block elimination, the forward sweep turns out to be the Kalman filter, and the backward sweep the Rauch–Tung–Striebel smoother [@rauch-tung-striebel]. This explains why the filter is optimal: at each time, its estimate is the best linear unbiased estimate from all the measurements so far, although it uses only the previous estimate and the newest measurement.

## The batch model

Consider the time-invariant model $x_k = F x_{k - 1} + w_k$ and $z_k = H x_k + v_k$ for $k = 1, \ldots, n$, a [linear state-space model](#def-linear-state-space-model) with $F_k = F$, $H_k = H$, $c_k = 0$, and covariances $Q$ and $R$ that are {term}`positive definite <Positive definite matrix>`. We have an estimate $\hat x_0$ of $x_0$ whose error $e_0 := \hat x_0 - x_0$ has mean $0$ and a positive definite covariance $P_0$, and is uncorrelated with all the noises. We estimate the whole trajectory $X := (x_0, x_1, \ldots, x_n)$, stacked into $\mathbb R^{(n + 1)s}$.

(theorem-batch-model)=
::::{prf:theorem} The batch model {topics}`Linear model; of a trajectory, Normal equations; of a trajectory, Block tridiagonal matrix; of a trajectory`
:enumerated: false

The prior, the state equations and the measurements form the {term}`linear model`

$$\begin{bmatrix} \hat x_0 \\ 0 \\ \vdots \\ 0 \\ z_1 \\ \vdots \\ z_n \end{bmatrix} = \begin{bmatrix} I & & & \\ F & -I & & \\ & \ddots & \ddots & \\ & & F & -I \\ & H & & \\ & & \ddots & \\ & & & H \end{bmatrix} \begin{bmatrix} x_0 \\ x_1 \\ \vdots \\ x_n \end{bmatrix} + \begin{bmatrix} e_0 \\ w_1 \\ \vdots \\ w_n \\ v_1 \\ \vdots \\ v_n \end{bmatrix},$$

$y = A X + \eta$, whose matrix $A$ has {term}`full column rank` and whose noise has the {term}`block diagonal <Block diagonal matrix>` covariance with blocks $P_0, Q, \ldots, Q, R, \ldots, R$. The matrix $M := A^\top R_\eta^{-1} A$ of its normal equations $M \hat X = b := A^\top R_\eta^{-1} y$ is {term}`block tridiagonal <Block tridiagonal matrix>`, with $E := -Q^{-1} F$ below the diagonal, $E^\top$ above it, and diagonal blocks

$$D_0 = P_0^{-1} + F^\top Q^{-1} F, \qquad D_k = Q^{-1} + H^\top R^{-1} H + F^\top Q^{-1} F \;\; (1 \le k < n), \qquad D_n = Q^{-1} + H^\top R^{-1} H,$$

and $b$ has blocks $b_0 = P_0^{-1} \hat x_0$ and $b_k = H^\top R^{-1} z_k$ for $k \ge 1$. So the {term}`best linear unbiased estimator` of the trajectory is $\hat X = M^{-1} b$, with error covariance $M^{-1}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*The rows.* $\hat x_0 = x_0 + e_0$ by definition of $e_0$; $0 = F x_{k - 1} - x_k + w_k$ is the state equation; and $z_k = H x_k + v_k$. The noise has mean $0$, and its covariance is block diagonal by part 5 of [Laws of the covariance matrix](#theorem-covariance-laws), since $e_0$, the $w_k$ and the $v_k$ are pairwise uncorrelated; it is positive definite by part 4 of [Congruence](#theorem-congruence) and invertible by [Inverses of block-triangular matrices](#theorem-block-triangular-inverses). If $A X = 0$, the first block row gives $x_0 = 0$, and each state row then gives the next $x_k = 0$; so $A$ has full column rank by part 2 of [Rank](#theorem-rank).

*The normal equations.* By part 1 of [Computing with many blocks](#lemma-many-blocks), the block $(k, l)$ of $A^\top R_\eta^{-1} A$ is the sum over the block rows $j$ of $A$ of $A_{[j, k]}^\top (R_\eta^{-1})_{[j, j]} A_{[j, l]}$. The prior row contributes $P_0^{-1}$ at $(0, 0)$. The state row of step $k$ has $F$ in block column $k - 1$ and $-I$ in block column $k$, so it contributes $F^\top Q^{-1} F$ at $(k - 1, k - 1)$, $Q^{-1}$ at $(k, k)$, and $-Q^{-1} F$ at $(k, k - 1)$ and its transpose at $(k - 1, k)$. The measurement row of step $k$ contributes $H^\top R^{-1} H$ at $(k, k)$. Adding up gives the blocks, and $b$ is computed in the same way. [The Gauss–Markov theorem](#theorem-gauss-markov) gives the rest.
:::
::::

We call the blocks of $\hat X$ the *smoothed estimates* $\hat x_{k|n}$, and the diagonal blocks of $M^{-1}$ their error covariances $P_{k|n}$. Each $\hat x_{k|n}$ is itself the best linear unbiased estimator of $x_k$, since the diagonal blocks of a positive semidefinite difference of error covariances are positive semidefinite, by part 4 of [Congruence](#theorem-congruence). Eliminating $x_0$ first, with [Block-tridiagonal systems](#theorem-block-tridiagonal-systems), gives the system in $x_1, \ldots, x_n$ alone that Chiani, Petris and Win write down, with first block $\bar D_1 = \tilde Q_1^{-1} + H^\top R^{-1} H + F^\top Q^{-1} F$ and right side $\bar b_1 = \tilde Q_1^{-1} F \hat x_0 + H^\top R^{-1} z_1$ [@chiani-simple-derivation, eqs. 27–29], as the next proof shows.

## Forward elimination is the Kalman filter

Let the *Kalman filter iterates* be $\bar x_0 := \hat x_0$ and $P_0$, and for $k \ge 1$, by the second form of [The Kalman update](#theorem-kalman-forms) with prior $(\bar x_{k - 1}, P_{k - 1})$ and measurement $z_k$,

$$\tilde Q_k := F P_{k - 1} F^\top + Q, \qquad P_k := \big(\tilde Q_k^{-1} + H^\top R^{-1} H\big)^{-1}, \qquad \bar x_k := P_k \big(\tilde Q_k^{-1} F \bar x_{k - 1} + H^\top R^{-1} z_k\big).$$

(theorem-forward-elimination-filter)=
::::{prf:theorem} Forward elimination is the Kalman filter {topics}`Kalman filter; by block elimination, Best linear unbiased estimator; of a state`
:enumerated: false

The forward elimination of [Block-tridiagonal systems](#theorem-block-tridiagonal-systems), applied to the normal equations of [The batch model](#theorem-batch-model), has

$$\bar D_k = P_k^{-1} + F^\top Q^{-1} F \;\; (0 \le k < n), \qquad \bar D_n = P_n^{-1}, \qquad \bar b_k = P_k^{-1} \bar x_k \;\; (0 \le k \le n),$$

and $\hat x_{n|n} = \bar x_n$ with $P_{n|n} = P_n$. So, for every $n$, the Kalman filter's estimate $\bar x_n$, computed from $\bar x_{n - 1}$, $P_{n - 1}$ and $z_n$ alone, is the best linear unbiased estimate of $x_n$ from $\hat x_0$ and all the measurements $z_1, \ldots, z_n$, and $P_n$ is its error covariance.

:::{prf:proof}
:enumerated: false
:class: dropdown

Two identities do the work. For positive definite $P$, with $\tilde Q := Q + F P F^\top$,

$$Q^{-1} - Q^{-1} F (P^{-1} + F^\top Q^{-1} F)^{-1} F^\top Q^{-1} = \tilde Q^{-1}, \qquad Q^{-1} F (P^{-1} + F^\top Q^{-1} F)^{-1} P^{-1} = \tilde Q^{-1} F.$$

The first is the [Woodbury matrix identity](#theorem-woodbury-identity) with $A := Q$, $U := F$, $C := P$, $V := F^\top$. For the second, the [Push-through identity](#theorem-push-through-identity) with $C := P$, $U := F$, $A := Q$ gives $(P^{-1} + F^\top Q^{-1} F)^{-1} F^\top Q^{-1} = P F^\top \tilde Q^{-1}$; transposing, by the [Laws of the transpose](#theorem-transpose-laws) and part 4 of [Laws of the inverse](#lemma-inverse-laws) for symmetric matrices, and multiplying by $P^{-1}$ on the right gives it. All the matrices inverted are positive definite, by [Congruence](#theorem-congruence) and [Positive definite matrices are invertible](#theorem-positive-definite-invertible).

By induction on $k$. For $k = 0$, $\bar D_0 = D_0$ and $\bar b_0 = b_0 = P_0^{-1} \bar x_0$. For $1 \le k \le n$, with $P := P_{k - 1}$,

$$\bar D_k = D_k - E \bar D_{k - 1}^{-1} E^\top = D_k - Q^{-1} F (P^{-1} + F^\top Q^{-1} F)^{-1} F^\top Q^{-1} = \tilde Q_k^{-1} + H^\top R^{-1} H \, [+ F^\top Q^{-1} F] = P_k^{-1} \, [+ F^\top Q^{-1} F],$$

by the first identity, with the bracketed term present for $k < n$. And

$$\bar b_k = b_k - E \bar D_{k - 1}^{-1} \bar b_{k - 1} = H^\top R^{-1} z_k + Q^{-1} F (P^{-1} + F^\top Q^{-1} F)^{-1} P^{-1} \bar x_{k - 1} = H^\top R^{-1} z_k + \tilde Q_k^{-1} F \bar x_{k - 1} = P_k^{-1} \bar x_k,$$

by the second identity. Finally, part 2 of [Block-tridiagonal systems](#theorem-block-tridiagonal-systems) gives $\hat x_{n|n} = \bar D_n^{-1} \bar b_n = \bar x_n$, and part 3 gives $P_{n|n} = \bar D_n^{-1} = P_n$. The trajectory model for $n$ steps has $\hat x_{n|n}$ as the estimate of its last state from all its data, which is the claim.
:::
::::

## Back substitution is the smoother

(theorem-rts-smoother)=
::::{prf:theorem} The Rauch–Tung–Striebel smoother {topics}`Rauch–Tung–Striebel smoother, Smoothing; by back substitution`
:enumerated: false

With the Kalman filter iterates, let $G_k := P_k F^\top \tilde Q_{k + 1}^{-1}$ for $0 \le k < n$. The smoothed estimates and their error covariances satisfy $\hat x_{n|n} = \bar x_n$, $P_{n|n} = P_n$, and for $k = n - 1, \ldots, 0$,

$$\hat x_{k|n} = \bar x_k + G_k \big( \hat x_{k + 1|n} - F \bar x_k \big), \qquad P_{k|n} = P_k + G_k \big( P_{k + 1|n} - \tilde Q_{k + 1} \big) G_k^\top.$$

Moreover $P_{k|n} \preceq P_k$ for every $k$: smoothing never increases the uncertainty ({term}`Loewner order`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $N_k := P_k^{-1} + F^\top Q^{-1} F = \bar D_k$, by [Forward elimination is the Kalman filter](#theorem-forward-elimination-filter). As in its proof, the [Push-through identity](#theorem-push-through-identity) gives $N_k^{-1} F^\top Q^{-1} = G_k$, and the [Woodbury matrix identity](#theorem-woodbury-identity) gives $N_k^{-1} = P_k - P_k F^\top \tilde Q_{k + 1}^{-1} F P_k = P_k - G_k F P_k$, so $N_k^{-1} P_k^{-1} = I - G_k F$.

*The estimates.* Part 2 of [Block-tridiagonal systems](#theorem-block-tridiagonal-systems) gives $\hat x_{k|n} = N_k^{-1} (\bar b_k - E^\top \hat x_{k + 1|n}) = N_k^{-1} P_k^{-1} \bar x_k + N_k^{-1} F^\top Q^{-1} \hat x_{k + 1|n} = (I - G_k F) \bar x_k + G_k \hat x_{k + 1|n}$.

*The covariances.* Part 3 of that theorem gives $P_{k|n} = N_k^{-1} + N_k^{-1} E^\top P_{k + 1|n} E N_k^{-1}$, with $N_k^{-1} E^\top = -G_k$ and $E N_k^{-1} = -G_k^\top$, so $P_{k|n} = P_k - G_k F P_k + G_k P_{k + 1|n} G_k^\top$. Since $G_k \tilde Q_{k + 1} G_k^\top = P_k F^\top \tilde Q_{k + 1}^{-1} F P_k = G_k F P_k$, this is the claimed formula.

*Smoothing reduces uncertainty.* By the standard form of [The Kalman update](#theorem-kalman-forms), $P_{k + 1} = \tilde Q_{k + 1} - K H \tilde Q_{k + 1}$ with $K H \tilde Q_{k + 1} = \tilde Q_{k + 1} H^\top (R + H \tilde Q_{k + 1} H^\top)^{-1} H \tilde Q_{k + 1}$ positive semidefinite, by part 1 of [Congruence](#theorem-congruence), so $P_{k + 1} \preceq \tilde Q_{k + 1}$. By induction downward from $P_{n|n} = P_n$: if $P_{k + 1|n} \preceq P_{k + 1}$, then $P_{k + 1|n} - \tilde Q_{k + 1} \preceq 0$, by part 2 of [Laws of the trace and the Loewner order](#theorem-loewner-and-trace), and part 3 of that theorem gives $G_k (P_{k + 1|n} - \tilde Q_{k + 1}) G_k^\top \preceq 0$, that is, $P_{k|n} \preceq P_k$.
:::
::::

The smoother runs the Kalman filter forward, stores $\bar x_k$, $P_k$ and $\tilde Q_{k + 1}$, and then corrects each filtered estimate backward with the next smoothed one. The [Worked example](#page-worked-example) smooths the robot's first two steps.
