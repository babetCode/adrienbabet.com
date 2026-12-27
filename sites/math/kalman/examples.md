---
title: Worked example
subtitle: Two steps of the Kalman filter and the smoother for a robot moving along a line
label: page-worked-example
# subject: Kalman filter
description: "Chiani, Petris and Win's robot example worked through with the theorems of this chapter: two prediction and update steps of the Kalman filter, with gains and innovations, and the Rauch–Tung–Striebel smoother back to the initial state, with every number recomputed."
---

This page runs the formulas of the chapter on the example of Chiani, Petris and Win [@chiani-simple-derivation, pp. 9–10 and 16]. A robot moves along a line at about $4$ m/s, and its position is measured every half second. Its state is $x_k = (d_k, \dot d_k)$, position and velocity, in the [linear state-space model](#def-linear-state-space-model)

$$F = \begin{bmatrix} 1 & 0.5 \\ 0 & 1 \end{bmatrix}, \qquad Q = 0.01 \, I_2, \qquad H = \begin{bmatrix} 1 & 0 \end{bmatrix}, \qquad R = 0.04,$$

with no input, the initial estimate $\hat x_0 = (0, 4)$ with covariance $P_0 = I_2$, and the measurements $z_1 = 1.8$ and $z_2 = 4.3$. Every number below was recomputed from these data, and agrees with the paper to the digits shown, except where a footnote says otherwise. Since $m = 1$, each gain needs only a division, by part 7 of [Laws of the inverse](#lemma-inverse-laws).

## Filtering {topics}`Filtering; worked example, Kalman gain; worked example, Innovation; worked example`

Each step applies [The Kalman update](#theorem-kalman-forms) in its standard and innovation forms, with the prediction of [The error of the no-data prediction](#lemma-no-data-prediction-error).

*Step 1.* The no-data prediction and its covariance are

$$F \hat x_0 = \begin{bmatrix} 2 \\ 4 \end{bmatrix}, \qquad \tilde Q_1 = F P_0 F^\top + Q = \begin{bmatrix} 1.26 & 0.50 \\ 0.50 & 1.01 \end{bmatrix}.$$

The innovation is $\nu_1 = z_1 - H F \hat x_0 = 1.8 - 2 = -0.2$, with covariance $R + H \tilde Q_1 H^\top = 1.3$, so

$$K_1 = \frac{\tilde Q_1 H^\top}{1.3} = \begin{bmatrix} 0.969 \\ 0.385 \end{bmatrix}, \qquad \hat x_1 = F \hat x_0 + K_1 \nu_1 = \begin{bmatrix} 1.806 \\ 3.923 \end{bmatrix}, \qquad P_1 = (I - K_1 H) \tilde Q_1 = \begin{bmatrix} 0.0388 & 0.0154 \\ 0.0154 & 0.8177 \end{bmatrix}.$$

*Step 2.* From $\hat x_1$ and $P_1$,

$$F \hat x_1 = \begin{bmatrix} 3.768 \\ 3.923 \end{bmatrix}, \qquad \tilde Q_2 = \begin{bmatrix} 0.2686 & 0.4242 \\ 0.4242 & 0.8277 \end{bmatrix}, \qquad \nu_2 = 4.3 - 3.768 = 0.532,$$

$$K_2 = \frac{\tilde Q_2 H^\top}{0.04 + 0.2686} = \begin{bmatrix} 0.870 \\ 1.375 \end{bmatrix}, \qquad \hat x_2 = \begin{bmatrix} 4.231 \\ 4.655 \end{bmatrix}, \qquad P_2 = \begin{bmatrix} 0.0348 & 0.0550 \\ 0.0550 & 0.2445 \end{bmatrix}.$$

Only the position is measured, yet the velocity estimate moves from $4$ to $4.655$: the dynamics in $F$ tie the position error to the velocity, and the off-diagonal entries of $\tilde Q_2$ carry the correction from one to the other. The covariance shrinks from $\operatorname{tr} P_0 = 2$ to $\operatorname{tr} P_2 = 0.2793$, and in fact $P_2 \preceq P_0$, as the example after the definition of the {term}`Loewner order` shows. By [Forward elimination is the Kalman filter](#theorem-forward-elimination-filter), $\hat x_2$ is the best linear unbiased estimate of $x_2$ from $\hat x_0$, $z_1$ and $z_2$, and under Gaussian noise it is also the conditional mean, by [The Kalman filter as a Bayesian filter](#theorem-gaussian-kalman-filter).

## Smoothing {topics}`Smoothing; worked example, Rauch–Tung–Striebel smoother; worked example`

[The Rauch–Tung–Striebel smoother](#theorem-rts-smoother) refines the earlier estimates with the later measurement, using $G_k = P_k F^\top \tilde Q_{k + 1}^{-1}$.

*Back to $k = 1$.*

$$G_1 = \begin{bmatrix} 0.754 & -0.368 \\ 0.100 & 0.936 \end{bmatrix}, \qquad \hat x_{1|2} = \hat x_1 + G_1 (\hat x_2 - F \hat x_1) = \begin{bmatrix} 1.886 \\ 4.655 \end{bmatrix}, \qquad P_{1|2} = \begin{bmatrix} 0.0318 & -0.0485 \\ -0.0485 & 0.2345 \end{bmatrix}.$$

*Back to $k = 0$.*[^smoothing-digits]

$$G_0 = \begin{bmatrix} 0.988 & -0.489 \\ 0.005 & 0.988 \end{bmatrix}, \qquad \hat x_{0|2} = \hat x_0 + G_0 (\hat x_{1|2} - F \hat x_0) = \begin{bmatrix} -0.433 \\ 4.646 \end{bmatrix}, \qquad P_{0|2} = \begin{bmatrix} 0.1462 & -0.1652 \\ -0.1652 & 0.2381 \end{bmatrix}.$$

[^smoothing-digits]: Chiani, Petris and Win print $-0.1651$ and $0.2382$ for two entries of $P_{0|2}$ [@chiani-simple-derivation, p. 16]. Computing with unrounded intermediate values gives $-0.1652$ and $0.2381$, and solving the batch normal equations of [The batch model](#theorem-batch-model) directly, with the three states $x_0, x_1, x_2$ as unknowns, gives the same smoothed estimates and the same diagonal blocks of $M^{-1}$ as the recursion.

The smoothed covariances are smaller than the filtered ones, $P_{1|2} \preceq P_1$ and $P_{0|2} \preceq P_0$, as [The Rauch–Tung–Striebel smoother](#theorem-rts-smoother) guarantees. The largest change is in the velocity: the readings show that the robot moved about $2.5$ in the half second between readings, so its velocity at time $1$ is revised from $3.923$ to $4.655$, and its starting position from $0$ to $-0.433$.
