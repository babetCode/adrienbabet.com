---
title: The state-space model
subtitle: A state that moves linearly with noise, measured linearly with noise, and the estimation problems it poses
label: page-state-space-model
# subject: Kalman filter
description: "The linear state-space model of the Kalman filter, x_k = F_k x_(k−1) + c_k + w_k and z_k = H_k x_k + v_k, with white, uncorrelated noises; the robot example; the estimation problems of filtering, prediction and smoothing; the no-data prediction, its error, and the innovation."
---

A Kalman filter tracks a system whose state changes in discrete steps. At each step the state moves by a known linear rule, pushed by a known input and by unknown noise, and a sensor reads a linear function of the new state, with noise of its own. This page states that model precisely, in the form both derivations use [@chiani-simple-derivation, eqs. 6–7; @masnadi-shirazi-step-by-step, sec. 2 and 6.1], and names the estimation problems that the rest of the chapter solves.

Throughout, $\mu$ is a {term}`probability measure` and $E$ means $E_\mu$.

## The model

(def-linear-state-space-model)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-linear state-space model
```
:::
::::

The input term $c_k$ is the known effect of a control, which Chiani, Petris and Win write $B_k u_k$; we write $c_k$ because the letter $u$ is the process noise in Masnadi-Shirazi, Masnadi-Shirazi and Dastgheib, who write the model as $x_{k + 1} = \Phi_k x_k + u_k$, $z_k = H_k x_k + w_k$, with no input and with the roles of the letters $w$ and $v$ exchanged[^masnadi-dimension]. Their model is ours with $F_{k + 1} := \Phi_k$, $w_{k + 1} := u_k$ and $v_k := w_k$.

[^masnadi-dimension]: Masnadi-Shirazi, Masnadi-Shirazi and Dastgheib call their measurement noise "an $n$-dimensional random measurement error" [@masnadi-shirazi-step-by-step, sec. 2 and 6.1], but it is added to $H_k x_k \in \mathbb R^m$, so it is $m$-dimensional.

For example, the robot of Chiani, Petris and Win has state $x_k = (d_k, \dot d_k) \in \mathbb R^2$, position and velocity, sampled every $\Delta t = 0.5$ s, with

$$F_k = F = \begin{bmatrix} 1 & 0.5 \\ 0 & 1 \end{bmatrix}, \quad c_k = 0, \quad Q_k = Q = 0.01 \, I_2, \quad H_k = H = \begin{bmatrix} 1 & 0 \end{bmatrix}, \quad R_k = R = 0.04,$$

so the position moves by half a second of velocity, the velocity stays the same up to the noise, and the sensor reads the position [@chiani-simple-derivation, p. 9]. In Masnadi-Shirazi's notation the noises are white: $E[w_k w_l^\top] = Q_k \delta_{kl}$ and $E[v_k v_l^\top] = R_k \delta_{kl}$ ({term}`white noise`, {term}`Kronecker delta`).

(lemma-state-space-uncorrelated)=
::::{prf:lemma} What the noise is uncorrelated with {topics}`Linear state-space model; noise, White noise; in a state-space model`
:enumerated: false

In a {term}`linear state-space model`, for every $k \ge 1$: $w_k$ is {term}`uncorrelated <Uncorrelated random vectors>` with $x_0, \ldots, x_{k - 1}$ and with $z_1, \ldots, z_{k - 1}$, and $v_k$ with $x_0, \ldots, x_k$ and with $z_1, \ldots, z_{k - 1}$. More generally, if a random vector is a fixed {term}`linear combination` of some of $x_0, w_1, w_2, \ldots, v_1, v_2, \ldots$ plus a constant, it is uncorrelated with each of these that it does not involve.

:::{prf:proof}
:enumerated: false
:class: dropdown

By induction on $k$, $x_k$ is $x_0$, $w_1, \ldots, w_k$ times fixed matrices plus a constant, and $z_k$ is the same with $v_k$ added. The cross-covariance of such a combination with $w_j$ or $v_j$ is the sum of the cross-covariances of its terms, by parts 3 and 4 of [Laws of the covariance matrix](#theorem-covariance-laws), and each of them is $0$ by the assumption of the model, as long as the combination does not involve $w_j$ or $v_j$ itself.
:::
::::

## The estimation problems {topics}`Filtering, Smoothing, Prediction`

The states are not observed; the measurements are. Estimating $x_k$ from the measurements $z_1, \ldots, z_j$, together with the prior knowledge of $x_0$, is

- *filtering* when $j = k$: the best current estimate, written $\hat x_{k|k}$;
- *prediction* when $j < k$: in particular $\hat x_{k|k - 1}$, the estimate of the next state before its measurement arrives;
- *smoothing* when $j > k$: in particular $\hat x_{k|n}$, the estimate of a past state from all measurements up to a later time $n$.

The rest of the chapter makes "best" precise in three ways, each from one of the derivations, and finds the same recursion each time: the best linear unbiased estimate of [least squares](#page-kalman-update) [@chiani-simple-derivation], the linear estimate of least mean squared error by [orthogonal projection](#page-projection-derivation), and the conditional mean of the [Bayesian](#page-bayesian-filter) derivation under Gaussian noise [@masnadi-shirazi-step-by-step].

One step of the recursion starts from an estimate of the previous state and its error covariance. Before the new measurement arrives, the state equation alone predicts the new state, and the measurement is then compared with what that prediction expects it to be.

(def-no-data-prediction)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-no-data prediction
```
:::
::::

(def-innovation)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-innovation
```
:::
::::

For example, from $\hat x_0 = (0, 4)$ the robot's no-data prediction is $F \hat x_0 = (2, 4)$, and the first reading $z_1 = 1.8$ has the innovation $1.8 - H F \hat x_0 = -0.2$: the robot is $0.2$ behind where it was predicted to be.

(lemma-no-data-prediction-error)=
::::{prf:lemma} The error of the no-data prediction {topics}`No-data prediction; error, Covariance matrix; of a prediction`
:enumerated: false

Let $x' = F x + c + w$, let $\hat x$ be an estimate of $x$ with error $e := \hat x - x$, and suppose $e$ and $w$ have {term}`square-integrable <Square-integrable function>` coordinates, mean $0$, covariances $P$ and $Q$, and $\operatorname{Cov}(e, w) = 0$. Then the {term}`no-data prediction` $\hat x'_- := F \hat x + c$ has error $\hat x'_- - x' = F e - w$, with mean $0$ and covariance $\tilde Q := F P F^\top + Q$.

:::{prf:proof}
:enumerated: false
:class: dropdown

$\hat x'_- - x' = F(x + e) + c - Fx - c - w = F e - w$. Its mean is $0$ by [Laws of the mean vector](#theorem-mean-laws), and its covariance is $F P F^\top + \operatorname{Cov}(w) - F \operatorname{Cov}(e, w) - \operatorname{Cov}(w, e) F^\top = F P F^\top + Q$, by parts 2, 3 and 4 of [Laws of the covariance matrix](#theorem-covariance-laws).
:::
::::

So $\tilde Q$ is the covariance of the prediction made with no new data, which Chiani, Petris and Win also write $P'_{\text{no-data}}$ [@chiani-simple-derivation, p. 7].
