---
title: Limit theorems
subtitle: Modes of convergence, the weak and strong laws of large numbers, and the central limit theorem
label: page-limit-theorems
# subject: Probability theory
description: "Almost sure convergence, convergence in probability and in distribution; the weak law of large numbers by Chebyshev's inequality; the strong law for pairwise independent, identically distributed, integrable random variables, by Etemadi's proof; and the central limit theorem, proved by exchanging the summands for Gaussian ones."
---

Roll a die many times, and the average of the results settles near $3.5$. This page proves that it does, in two forms, the weak and the strong *law of large numbers*. These laws are the reason that a probability can be estimated by a frequency, and a mean by an average of measurements. The *central limit theorem* then describes the error of such an average: whatever the distribution of a single measurement, the error of the average of many has nearly a Gaussian distribution. This is also a reason to model noise as Gaussian, since noise is often the sum of many small independent disturbances.

Throughout, $\mu$ is the {term}`probability measure` of a {term}`probability space`, $E$ means $E_\mu$, and $S_n := X_1 + \cdots + X_n$ for random variables $X_1, X_2, \ldots$

## Convergence of random variables

A sequence of random variables can approach a limit in several senses.

(def-almost-sure-convergence)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-almost sure convergence
```
:::
::::

(def-convergence-in-probability)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-convergence in probability
```
:::
::::

(def-convergence-in-distribution)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-convergence in distribution
```
:::
::::

For example, on the interval $[0, 1]$ with Lebesgue measure, let the $X_n$ be the indicator functions of $[0, 1]$, then of $[0, \frac12]$ and $[\frac12, 1]$, then of $[0, \frac14], [\frac14, \frac12], \ldots$, and so on. They converge to $0$ in probability, since the lengths of the intervals converge to $0$. They do not converge at any point $\omega$, since every $\omega$ lies in one interval of each round and, from the second round on, outside another. The restriction to points of continuity in the last definition is needed for simple cases: the constants $\frac{1}{n + 1}$ should converge to the constant $0$, but their distribution functions are $0$ at $t = 0$, where that of $0$ is $1$.

(theorem-modes-of-convergence)=
::::{prf:theorem} Modes of convergence {topics}`Almost sure convergence; and convergence in probability, Convergence in probability; and convergence in distribution`
:enumerated: false

Let $X_0, X_1, \ldots$ and $X$ be {term}`random variables <Random variable>` on one probability space.

1. If $X_n$ converge to $X$ almost surely, then they converge in probability ({term}`almost sure convergence`, {term}`convergence in probability`).
2. If $X_n$ converge to $X$ in probability, then they converge in distribution ({term}`convergence in distribution`).

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* Let $\varepsilon > 0$, and let $A_n$ be the event that $|X_k - X| \ge \varepsilon$ for some $k \ge n$. These events decrease, and at every outcome in their intersection $X_n$ does not converge to $X$, so the intersection has probability $0$. By part 5 of [Properties of measures](#lemma-measure-properties), $\mu(A_n) \to 0$, and $\mu(\{|X_n - X| \ge \varepsilon\}) \le \mu(A_n)$.

*Part 2.* Let the {term}`distribution function` $F$ of $X$ be continuous at $t$, let $\varepsilon > 0$, and let $p_n := \mu(\{|X_n - X| \ge \varepsilon\})$. If $X_n \le t$, then $X \le t + \varepsilon$ or $|X_n - X| \ge \varepsilon$, and if $X \le t - \varepsilon$, then $X_n \le t$ or $|X_n - X| \ge \varepsilon$. So $F(t - \varepsilon) - p_n \le F_{X_n}(t) \le F(t + \varepsilon) + p_n$. Given $\eta > 0$, choose $\varepsilon$ such that $F(t \pm \varepsilon)$ are within $\eta$ of $F(t)$. For large $n$, $p_n < \eta$, so $|F_{X_n}(t) - F(t)| < 2 \eta$.
:::
::::

## The laws of large numbers

The variance of an average of $n$ uncorrelated measurements is $\frac1n$ times the variance of one. With Chebyshev's inequality, this already gives a law of large numbers.

(theorem-weak-law-of-large-numbers)=
::::{prf:theorem} The weak law of large numbers {topics}`Law of large numbers; weak, Variance; of an average`
:enumerated: false

Let $X_1, X_2, \ldots$ be {term}`square-integrable <Square-integrable function>` random variables with the same {term}`mean` $m$, with $\operatorname{Var}(X_i) \le C$ for every $i$, and with $\operatorname{Cov}(X_i, X_j) = 0$ for $i \neq j$ ({term}`variance`, {term}`covariance`). Then for every real $\varepsilon > 0$ and every $n \ge 1$,

$$\mu\big(\{|S_n/n - m| \ge \varepsilon\}\big) \le \frac{C}{n \varepsilon^2}.$$

So $S_n/n$ converges to $m$ in probability ({term}`convergence in probability`).

:::{prf:proof}
:enumerated: false
:class: dropdown

The mean of $S_n/n$ is $m$, by [Linearity of the mean](#lemma-linearity-of-mean). Its variance is $\frac{1}{n^2} \sum_{i = 1}^n \operatorname{Var}(X_i) \le C/n$, by [Variance of a sum](#theorem-variance-of-a-sum) and [Variance of a linear combination](#lemma-variance-of-linear-combination). [Markov's and Chebyshev's inequalities](#theorem-markov-and-chebyshev) give the bound.
:::
::::

For example, if a position sensor has noise of variance $0.04$, then the average of $100$ independent readings is wrong by $0.1$ or more with probability at most $\frac{0.04}{100 \cdot 0.01} = 0.04$.

The weak law says that for each large $n$, the average is probably close to $m$. The strong law says that, with probability $1$, the averages converge to $m$ as a sequence of numbers. It needs only a mean, not a variance. The proof is due to Etemadi and uses independence only for two random variables at a time; it is the one given by @billingsley-probability-and-measure.

(theorem-strong-law-of-large-numbers)=
::::{prf:theorem} The strong law of large numbers {topics}`Law of large numbers; strong, Mean; as a limit of averages`
:enumerated: false

Let $X_1, X_2, \ldots$ be {term}`identically distributed <Identically distributed random vectors>` {term}`integrable <Integrable function>` random variables, each two of them {term}`independent <Independent functions>`, and let $m$ be their {term}`mean`. Then $S_n/n$ converges to $m$ almost surely ({term}`almost sure convergence`).

:::{prf:proof}
:enumerated: false
:class: dropdown

*Nonnegative random variables are enough.* The positive parts $X_i^+$ are identically distributed, integrable and pairwise independent, by [Functions of independent random variables](#lemma-functions-of-independent), and so are the negative parts $X_i^-$ ({term}`positive part`, {term}`negative part`). If the theorem holds for both, subtracting gives it for $X_i$. So let $X_i \ge 0$.

*Truncation.* Let $Y_i := X_i 1_{\{X_i \le i\}}$ ({term}`indicator function`) and $T_n := Y_1 + \cdots + Y_n$. Let $\alpha > 1$ and $k_n := \lfloor \alpha^n \rfloor$ ({term}`floor`), so $\alpha^n/2 \le k_n \le \alpha^n$. The $Y_i$ are bounded and pairwise independent, so by [Variance of a sum](#theorem-variance-of-a-sum), $\operatorname{Var}(T_{k_n}) = \sum_{i \le k_n} \operatorname{Var}(Y_i) \le \sum_{i \le k_n} E[Y_i^2]$. For $\varepsilon > 0$, [Markov's and Chebyshev's inequalities](#theorem-markov-and-chebyshev) and part 2 of [Infinite sums in [0, ∞]](#lemma-extended-sums) give

$$\sum_{n} \mu\Big( \Big\{ \Big| \frac{T_{k_n} - E T_{k_n}}{k_n} \Big| \ge \varepsilon \Big\} \Big) \le \frac{1}{\varepsilon^2} \sum_n \frac{1}{k_n^2} \sum_{i \le k_n} E[Y_i^2] = \frac{1}{\varepsilon^2} \sum_{i \ge 1} E[Y_i^2] \sum_{n : k_n \ge i} \frac{1}{k_n^2}.$$

If $k_n \ge i$, then $\alpha^n \ge i$, and $1/k_n^2 \le 4 \alpha^{-2n}$. So the inner sum is at most $4 i^{-2} \sum_{j \ge 0} \alpha^{-2j} = c/i^2$, with $c := 4/(1 - \alpha^{-2})$, by the geometric series in [Laws of series](#theorem-series-laws).

*The sum is finite.* Since $X_i$ has the same distribution as $X_1$, $E[Y_i^2] = E[X_1^2 1_{\{X_1 \le i\}}]$, by [Transfer to the distribution](#theorem-transfer). By [Sums of nonnegative functions and Fatou's lemma](#theorem-integral-of-a-sum-of-functions), $\sum_i E[Y_i^2]/i^2 = E\big[ X_1^2 \sum_{i \ge 1, \, i \ge X_1} i^{-2} \big]$. For a natural number $j \ge 1$, $\sum_{i \ge j} i^{-2} \le \frac{1}{j^2} + \frac1j \le \frac2j$, since $i^{-2} \le \frac{1}{i - 1} - \frac1i$ for $i \ge 2$ and these differences add up to at most $\frac1j$ from $i = j + 1$ on. With $j$ the least natural number that is at least $1$ and at least $X_1$, $X_1^2 \cdot \frac2j \le 2 X_1$. So the sum is at most $2 E X_1 < \infty$.

*Convergence along $k_n$.* By part 1 of [the Borel–Cantelli lemmas](#theorem-borel-cantelli), with probability $1$ only finitely many $n$ have $|T_{k_n} - E T_{k_n}| \ge \varepsilon k_n$. This holds for $\varepsilon = 1, \frac12, \frac13, \ldots$ at once, since countably many {term}`null sets <Null set>` have a null union, by part 4 of [Properties of measures](#lemma-measure-properties). So $(T_{k_n} - E T_{k_n})/k_n \to 0$ almost surely. Next, $E Y_i = E[X_1 1_{\{X_1 \le i\}}] \to E X_1 = m$, by the [Monotone convergence theorem](#theorem-monotone-convergence). The averages of a convergent sequence have the same limit: if $|E Y_i - m| < \eta$ for $i > N$, then $|E T_n/n - m| \le \frac1n \sum_{i \le N} |E Y_i - m| + \eta$, which is less than $2\eta$ for large $n$. So $T_{k_n}/k_n \to m$ almost surely.

*Back to $X_i$.* $\sum_{i \ge 1} \mu(\{Y_i \neq X_i\}) = \sum_{i \ge 1} \mu(\{X_1 > i\}) = E\big[ \sum_{i \ge 1} 1_{\{X_1 > i\}} \big] \le E X_1 < \infty$. By the Borel–Cantelli lemmas, with probability $1$ only finitely many $i$ have $Y_i \neq X_i$, and then $(S_{k_n} - T_{k_n})/k_n \to 0$. So $S_{k_n}/k_n \to m$ almost surely.

*All $n$.* $S_n$ increases with $n$, since $X_i \ge 0$. For $k_n \le l \le k_{n + 1}$ with $k_n \ge 1$,

$$\frac{k_n}{k_{n + 1}} \cdot \frac{S_{k_n}}{k_n} \le \frac{S_l}{l} \le \frac{k_{n + 1}}{k_n} \cdot \frac{S_{k_{n + 1}}}{k_{n + 1}},$$

and $k_{n + 1}/k_n \to \alpha$, since $\alpha^n - 1 < k_n \le \alpha^n$. So with probability $1$, for every $\eta > 0$ and all large $l$, $\frac{m}{\alpha} - \eta \le \frac{S_l}{l} \le \alpha m + \eta$. This holds with probability $1$ for all $\alpha = 1 + \frac{1}{j + 1}$, $j \in \mathbb N$, at once, so $S_l/l \to m$ almost surely.
:::
::::

For example, let $A_1, A_2, \ldots$ be {term}`independent events` with the same probability $p$, such as "the $i$-th roll is a six". For $X_i := 1_{A_i}$, $S_n/n$ is the share of the first $n$ events that happen, and it converges to $p$ almost surely. This justifies reading a probability as a long-run frequency. The theorem assumes a sequence of independent random variables. Such sequences exist, with any given distributions [@billingsley-probability-and-measure]; this book does not construct them, and uses the theorem for sequences that a model provides.

## The central limit theorem

By the law of large numbers, $S_n - nm$ is small compared with $n$. Its standard deviation is $\sigma \sqrt n$, where $\sigma$ is the standard deviation of one summand. Divided by this number, the sum has mean $0$ and variance $1$ for every $n$, and we can ask for the limit of its distribution. The limit is the Gaussian distribution, whatever the distribution of the summands.

The proof exchanges the summands for Gaussian ones. For a smooth function $h$, the mean of $h(x + W)$ depends, up to a small error, only on the mean and the variance of the small random variable $W$, by Taylor's theorem. So we can replace each summand by a Gaussian one with the same mean and variance, and a sum of independent Gaussian random variables is Gaussian. The following lemma keeps track of the exchange.

(lemma-averaging-over-a-distribution)=
::::{prf:lemma} Averaging over a distribution {topics}`Independent family of random vectors; mean of a function of the sum`
:enumerated: false

For a {term}`probability measure` $\nu$ on the {term}`Borel sets <Borel set>` of $\mathbb R$ and a bounded Borel measurable $h : \mathbb R \to \mathbb R$, let $(A_\nu h)(x) := \int h(x + y) \, d\nu(y)$ ({term}`integral of an integrable function`). Let $\nu$ and $\rho$ be such measures.

1. $A_\nu h$ is Borel measurable, $|A_\nu h| \le C$ if $|h| \le C$, $A_\nu(h - k) = A_\nu h - A_\nu k$ for bounded Borel measurable $h$ and $k$, and $A_\nu A_\rho h = A_\rho A_\nu h$.
2. If $W_1, \ldots, W_n$ is an {term}`independent family <Independent family of random vectors>` of random variables that all have the {term}`distribution <Distribution of a random vector>` $\nu$, then $E[h(x + W_1 + \cdots + W_n)] = (A_\nu^n h)(x)$ for every $x$, where $A_\nu^n h$ is the result of applying $A_\nu$ to $h$ $n$ times.
3. If $|A_\nu h - A_\rho h| \le \varepsilon$ at every point, then $|A_\nu^n h - A_\rho^n h| \le n \varepsilon$ at every point.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* The function $(x, y) \mapsto h(x + y)$ is measurable, by [Tests for measurability](#lemma-measurability-tests). After adding a constant to $h$ we may assume $h \ge 0$, and then the first and the last claim are [Tonelli's theorem for product measures](#theorem-tonelli-for-product-measures): $(A_\nu A_\rho h)(x) = \int \int h(x + y + z) \, d\rho(z) \, d\nu(y)$, and the order can be exchanged. The other two claims are [Laws of the integral](#theorem-integral-laws).

*Part 2.* By induction on $n$. For $n = 1$ this is [Transfer to the distribution](#theorem-transfer). By [Grouping independent random vectors](#lemma-grouping-independent-random-vectors), $W := W_1 + \cdots + W_n$ and $W_{n + 1}$ are independent, so part 2 of [Independence and product measures](#theorem-independence-and-product-measures) and Transfer to the distribution for $W$ give $E[h(x + W + W_{n + 1})] = E[(A_\nu h)(x + W)]$, which is $(A_\nu^n A_\nu h)(x)$ by the induction hypothesis for $A_\nu h$.

*Part 3.* By induction on $n$. By part 1, $A_\nu^{n + 1} h - A_\rho^{n + 1} h = A_\nu^n (A_\nu h - A_\rho h) + A_\rho (A_\nu^n h - A_\rho^n h)$. The first term is at most $\varepsilon$ in absolute value, and the second at most $n \varepsilon$, by part 1 and the induction hypothesis.
:::
::::

(theorem-central-limit)=
::::{prf:theorem} The central limit theorem {topics}`Central limit theorem, Gaussian density; as a limit, Convergence in distribution; to a Gaussian`
:enumerated: false

Let $X_1, X_2, \ldots$ be an {term}`independent family <Independent family of random vectors>` of {term}`identically distributed <Identically distributed random vectors>`, {term}`square-integrable <Square-integrable function>` random variables, with the {term}`mean` $m$ and the {term}`standard deviation` $\sigma > 0$. Then for every real number $t$,

$$\mu\Big( \Big\{ \frac{S_n - n m}{\sigma \sqrt n} \le t \Big\} \Big) \to \frac{1}{\sqrt{2\pi}} \int_{-\infty}^t e^{-u^2/2} \, du \qquad \text{as } n \to \infty.$$

So $(S_n - nm)/(\sigma \sqrt n)$ converges in distribution to a random variable with the distribution $N(0, 1)$ ({term}`convergence in distribution`, {term}`Gaussian random vector`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $V_i := (X_i - m)/\sigma$, with mean $0$ and variance $1$, and let $\nu_n$ be the distribution of $V_1/\sqrt n$, which is that of every $V_i/\sqrt n$. Let $\rho_s$ be the distribution with the density $G(\cdot \, ; 0, s)$ ({term}`Gaussian density`), for $s > 0$. Let $Z_n := (S_n - nm)/(\sigma\sqrt n) = \sum_{i \le n} V_i/\sqrt n$. The $V_i/\sqrt n$ are an independent family, since each is a function of $X_i$.

*Smooth functions.* Let $h : \mathbb R \to \mathbb R$ be three times differentiable, with $|h|$, $|h''|$ and $|h^{(3)}|$ at most $M$ ({term}`higher derivative`). We show that $E[h(Z_n)] \to \int h \, d\rho_1$. By part 2 of [Averaging over a distribution](#lemma-averaging-over-a-distribution), $E[h(Z_n)] = (A_{\nu_n}^n h)(0)$. By [Products of Gaussian densities](#theorem-gaussian-product), in the form $\int G(w; y, s) \, G(y; 0, s') \, dy = G(w; 0, s + s')$, and [Tonelli's theorem](#theorem-tonelli), $A_{\rho_s} A_{\rho_{s'}} h = A_{\rho_{s + s'}} h$, so $A_{\rho_{1/n}}^n h = A_{\rho_1} h$. By part 3 of Averaging over a distribution, it is enough that $n \, |A_{\nu_n} h - A_{\rho_{1/n}} h|$ is at most a number $\varepsilon_n$ at every point, with $\varepsilon_n \to 0$.

By [Taylor's theorem](#theorem-taylor) with the second and with the third derivative, the difference $r(x, y) := h(x + y) - h(x) - y h'(x) - \frac{y^2}{2} h''(x)$ has $|r(x, y)| \le M \min(|y|^3, y^2)$ ({term}`minimum`). Let $W$ be a random variable with mean $0$ and variance $\frac1n$ and the distribution $\nu_n$ or $\rho_{1/n}$. Then $E[h(x + W)] = h(x) + \frac{1}{2n} h''(x) + E[r(x, W)]$, by [Linearity of the mean](#lemma-linearity-of-mean). So the terms without $r$ cancel in the difference, and

$$n \, |A_{\nu_n} h - A_{\rho_{1/n}} h| \le M \, E\Big[ \min\Big( \frac{|V_1|^3}{\sqrt n}, V_1^2 \Big) \Big] + M \int \min\Big( \frac{|v|^3}{\sqrt n}, v^2 \Big) d\rho_1(v),$$

because $v/\sqrt n$ has the distribution $\rho_{1/n}$ when $v$ has the distribution $\rho_1$, by [Linear images of Gaussian vectors](#theorem-gaussian-linear-images). As $n \to \infty$, both integrands converge to $0$ at every point, and they are at most $V_1^2$ and $v^2$, which are integrable, the second by [Mean and covariance of a Gaussian random vector](#theorem-gaussian-mean-covariance). So the right side converges to $0$, by the [Dominated convergence theorem](#theorem-dominated-convergence).

*A smooth step.* For $v \in \mathbb R$ let $v_+ := \max(v, 0)$ ({term}`maximum`). The function $v \mapsto v_+^3$ is twice differentiable, with the derivatives $3 v_+^2$ and $6 v_+$, which are continuous. So $c(u) := u_+^3 (1 - u)_+^3$ is twice differentiable with a continuous second derivative, by [Rules of differentiation](#theorem-differentiation-rules). It is $0$ outside $(0, 1)$ and positive inside, so $B := \int_0^1 c(u) \, du > 0$. Let $h(u) := 1 - \frac1B \int_0^u c(v) \, dv$ for $u \ge 0$ and $h(u) := 1$ for $u < 0$. Then $h$ is $1$ for $u \le 0$ and $0$ for $u \ge 1$, and $h' = -c/B$ by the [Fundamental theorem of calculus for the Riemann integral](#theorem-fundamental-theorem-of-calculus-for-the-riemann-integral), so $h$ is three times differentiable. It has values in $[0, 1]$, and its derivatives are bounded, since they are continuous and vanish outside $[0, 1]$, by the [Extreme value theorem](#theorem-extreme-value).

*Conclusion.* Let $\Phi(t) := \rho_1(\{u \le t\})$, the right side of the claim, and let $\delta > 0$. The function $h_\delta(u) := h((u - t)/\delta)$ is $1$ for $u \le t$ and $0$ for $u \ge t + \delta$. So $\mu(\{Z_n \le t\}) \le E[h_\delta(Z_n)] \to \int h_\delta \, d\rho_1 \le \Phi(t + \delta)$. In the same way, with $t - \delta$ in place of $t$, $\mu(\{Z_n \le t\})$ is at least a sequence whose limit is at least $\Phi(t - \delta)$. Since $e^{-u^2/2} \le 1$, $\Phi(t \pm \delta)$ are within $\delta$ of $\Phi(t)$. So $|\mu(\{Z_n \le t\}) - \Phi(t)| < 2\delta$ for all large $n$, for every $\delta > 0$.
:::
::::

For example, for $n = 100$ tosses of a fair coin, the number of heads has mean $50$ and standard deviation $\sqrt{100 \cdot \frac14} = 5$. By the theorem, it lies within $10$ of $50$ with a probability of about $\frac{1}{\sqrt{2\pi}} \int_{-2}^{2} e^{-u^2/2} \, du \approx 0.954$. Chebyshev's inequality alone promises only $\frac34$.
