---
title: Exponential, logarithm, sine and cosine
subtitle: The functions that power series define, their laws, and the number π
label: page-exponential-function
# subject: Real analysis
description: "The exponential function by its power series, its derivative, laws and limits; the natural logarithm as its inverse, and real powers; sine and cosine by their power series, their derivatives and addition formulas; and π as the smallest positive zero of sine, with the periods of sine and cosine."
---

A quantity that grows at a rate proportional to its size, such as money that earns interest or a population with enough food, follows the exponential function. A quantity that is pulled back in proportion to its distance from rest, such as a weight on a spring, follows a sine or a cosine. This page defines the three functions by power series, the definition of most analysis textbooks [@rudin-principles, ch. 8]. Each series can be differentiated term by term, by the theorem on [power series](#theorem-power-series), and the laws of the functions follow from their derivatives. The logarithm arises as the inverse of the exponential function, and $\pi$ as the first positive number at which the sine is $0$.

As before, a law of the ordered field $\mathbb R$ is cited as [ℝ is an ordered field](#interface-real-ordered-field).

## The exponential function

(lemma-exponential-series-converges)=
::::{prf:lemma} The exponential series converges {topics}`Absolutely convergent series; for the exponential function`
:enumerated: false

For every {term}`real number` $x$, the {term}`sequence` $(x^n / n!)_{n \in \mathbb N}$ has an {term}`absolutely convergent series` ({term}`factorial`, {term}`power`). If $0 \le x \le y$, then $\sum_{n = 0}^\infty x^n/n! \le \sum_{n = 0}^\infty y^n / n!$ ({term}`sum of a series`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By [the Archimedean property](#theorem-archimedean-property), some natural number $N$ has $2|x| \le N$. For $n \ge N$, $|x|^{n + 1}/(n + 1)! = \frac{|x|}{n + 1} \cdot |x|^n/n! \le \frac12 |x|^n / n!$, so by induction $|x|^{N + m}/(N + m)! \le C (1/2)^m$ for every $m$, with $C := |x|^N/N!$. By part 4 and part 1 of [Laws of series](#theorem-series-laws), the series of $(C (1/2)^m)_m$ converges, so the series of $(|x|^{N + m}/(N + m)!)_m$ converges by part 3, and the series of $(|x|^n/n!)_n$ converges by part 5 applied $N$ times. For $0 \le x \le y$, $x^n / n! \le y^n/n!$ for every $n$, and part 3 compares the sums. The inequalities use the laws of [ℝ as an ordered field](#interface-real-ordered-field).
:::
::::

(def-exponential-function)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-exponential function
```
:::
::::

[The exponential series converges](#lemma-exponential-series-converges) is what makes $\exp(x)$ a real number for every $x$. For example, $\exp(0) = 1 + 0 + 0 + \cdots = 1$, and $\exp(1) = 1 + 1 + \tfrac12 + \tfrac16 + \cdots \approx 2.718$, the number $e$. For $x \ge 0$ the terms are nonnegative, so $\exp(x)$ is at least each partial sum: $\exp(x) \ge 1 + x + x^2/2$, by part 2 of [Laws of series](#theorem-series-laws).

## The derivative of exp {topics}`Exponential function; derivative, Derivative; of the exponential function`

(theorem-derivative-of-exponential)=
::::{prf:theorem} exp is its own derivative
:enumerated: false

The {term}`exponential function` is a {term}`differentiable function`, with $\exp'(x) = \exp(x)$ for every real number $x$ ({term}`derivative`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By definition, $\exp$ is the {term}`power series` with coefficients $c_n := 1/n!$ and center $0$ ({term}`factorial`). It converges at every real number, by [The exponential series converges](#lemma-exponential-series-converges), so its {term}`radius of convergence` is $\infty$, by part 1 of [Power series](#theorem-power-series). By part 3 of the same theorem, $\exp$ is differentiable, and $\exp'$ is the power series with coefficients $(n + 1) c_{n + 1} = (n + 1)/(n + 1)! = 1/n!$, which is $\exp$.
:::
::::

The multiples of $\exp$ have this property too, and they are the only functions that do: if $f' = f$ on $\mathbb R$, then $f(x) \exp(-x)$ has the derivative $f'(x) \exp(-x) - f(x) \exp(-x) = 0$, so it is a constant $c$, and $f(x) = c \exp(x)$ by the laws below.

## The laws of exponents {topics}`Exponential function; laws`

(theorem-exponential-laws)=
::::{prf:theorem} Laws of the exponential function
:enumerated: false

For all real numbers $x$ and $y$ ({term}`exponential function`):

1. $\exp(0) = 1$ and $\exp(x + y) = \exp(x) \exp(y)$;
2. $\exp(x) > 0$ and $\exp(-x) = 1/\exp(x)$;
3. if $x < y$, then $\exp(x) < \exp(y)$;
4. if $x \ge 0$, then $\exp(x) \ge 1 + x + x^2/2$.

:::{prf:proof}
:enumerated: false
:class: dropdown

The algebra uses the laws of [ℝ as an ordered field](#interface-real-ordered-field).

*Part 1.* $\exp(0) = 1$, since every term after the first is $0$. Fix $y$, and let $g(x) := \exp(x + y) \exp(-x)$. By [exp is its own derivative](#theorem-derivative-of-exponential) and parts 1, 2 and 3 of [Rules of differentiation](#theorem-differentiation-rules), $g$ is differentiable with $g'(x) = \exp(x + y)\exp(-x) - \exp(x + y)\exp(-x) = 0$. By part 1 of [Consequences of the mean value theorem](#lemma-consequences-of-mean-value), $g$ is constant, equal to $g(0) = \exp(y)$. With $y := 0$ this gives $\exp(x)\exp(-x) = 1$, so $\exp(-x) \neq 0$ and $\exp(-x) = 1/\exp(x)$, which is part of part 2. Then $\exp(x + y) = \exp(y)/\exp(-x) = \exp(x) \exp(y)$.

*Part 4* is the inequality after the definition of the {term}`exponential function`, from part 2 of [Laws of series](#theorem-series-laws) for nonnegative terms.

*Part 2.* For $x \ge 0$, $\exp(x) \ge 1 > 0$ by part 4. For $x < 0$, $\exp(x) = 1/\exp(-x) > 0$, since $-x > 0$.

*Part 3.* The derivative $\exp' = \exp$ is positive by part 2, so part 2 of Consequences of the mean value theorem applies.
:::
::::

For example, $\exp(2) = \exp(1)^2 = e^2$, and in general $\exp(n) = e^n$ for every natural number $n$, by induction with part 1. This is why $\exp(x)$ is also written $e^x$.

## Limits of the exponential {topics}`Exponential function; limits`

The integrals of the [Measure and integration](#page-measure-and-integration) chapter need two limits: $e^{-N}$ and $(N + 1)e^{-N}$ vanish as $N$ grows, because the exponential grows faster than every polynomial. The [Cramér–Rao bound](#theorem-cramer-rao-bound) needs the slope of $\exp$ at $0$.

(lemma-exponential-limits)=
::::{prf:lemma} Limits of the exponential
:enumerated: false

1. $\exp(-N) \to 0$ and $(N + 1)\exp(-N) \to 0$ as $N \in \mathbb N$ grows ({term}`exponential function`, {term}`convergent sequence`).
2. If $(s_k)_{k \in \mathbb N}$ is a {term}`sequence` with $s_k \neq 0$ for every $k$ and $s_k \to 0$, then $(\exp(s_k) - 1)/s_k \to 1$.
3. For every {term}`natural number` $n$, $x^n / \exp(x) \to 0$ as $x \to \infty$ ({term}`limit at infinity`, {term}`power`).

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* By parts 2 and 4 of [Laws of the exponential function](#theorem-exponential-laws), $0 < (N + 1)\exp(-N) = (N + 1)/\exp(N) \le (N + 1)/(1 + N + N^2/2) \le 2/(N + 1)$ for $N \ge 1$, since $(N + 1)^2 \le 2(1 + N + N^2/2)$. And $0 < \exp(-N) \le (N + 1)\exp(-N)$. Both go to $0$ by [Standard limits](#lemma-standard-limits) and part 7 of [the limit laws](#theorem-limit-laws), with part 3 for the factor $2$.

*Part 2.* By [exp is its own derivative](#theorem-derivative-of-exponential), $\exp'(0) = \exp(0) = 1$, and part 6 of [Rules of differentiation](#theorem-differentiation-rules) gives $(\exp(0 + s_k) - \exp(0))/s_k \to 1$.

*Part 3.* For $x > 0$, $\exp(x)$ is at least the term $x^{n + 1}/(n + 1)!$ of its series, by part 2 of [Laws of series](#theorem-series-laws), so $0 < x^n/\exp(x) \le (n + 1)!/x$ ({term}`factorial`), which is less than $\varepsilon$ for $x > (n + 1)!/\varepsilon$.
:::
::::

## The logarithm

The logarithm answers the question: to which power must $e$ be raised to give $y$? It turns products into sums, which is why tables of logarithms were once used to multiply large numbers.

(lemma-exponential-image)=
::::{prf:lemma} The values of the exponential function
:enumerated: false

The {term}`exponential function` is a {term}`strictly increasing function`, and it takes each real number $y > 0$ as its value at exactly one real number.

:::{prf:proof}
:enumerated: false
:class: dropdown

It is strictly increasing by part 3 of [Laws of the exponential function](#theorem-exponential-laws), so it takes no value twice. It is a {term}`continuous function`, by [exp is its own derivative](#theorem-derivative-of-exponential) and part 4 of [Rules of differentiation](#theorem-differentiation-rules). Let $y > 0$. By part 4 of its laws, $\exp(y) \ge 1 + y > y$, and $\exp(1/y) > 1/y$, so $\exp(-1/y) = 1/\exp(1/y) < y$ by part 2. By the [Intermediate value theorem](#theorem-intermediate-value), $\exp$ takes the value $y$ between $-1/y$ and $y$.
:::
::::

(def-natural-logarithm)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural logarithm
```
:::
::::

For example, $\log 1 = 0$ and $\log e = 1$, where $e = \exp(1)$. Some texts write $\ln$ for this function.

(theorem-logarithm-laws)=
::::{prf:theorem} Laws of the logarithm {topics}`Natural logarithm; laws, Natural logarithm; derivative, Riemann integral; of 1/t`
:enumerated: false

For all real numbers $x, y > 0$ ({term}`natural logarithm`):

1. $\log(\exp(t)) = t$ for every real number $t$, and $\exp(\log x) = x$;
2. $\log(x y) = \log x + \log y$ and $\log(1/x) = -\log x$;
3. $\log$ is a {term}`strictly increasing function` and a {term}`continuous function`;
4. $\log$ is differentiable, with $\log'(x) = 1/x$ ({term}`differentiable function`, {term}`derivative`), and $\log x = \int_1^x \frac{1}{t} \, dt$ ({term}`Riemann integral`).

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1* is the definition of the {term}`inverse function`.

*Part 2.* By [Laws of the exponential function](#theorem-exponential-laws), $\exp(\log x + \log y) = \exp(\log x) \exp(\log y) = x y$, and $\exp(-\log x) = 1/x$. Taking logarithms and using part 1 gives the claims.

*Part 3.* This is [Inverses of strictly increasing functions](#theorem-continuous-inverse), with [The values of the exponential function](#lemma-exponential-image).

*Part 4.* By [The derivative of an inverse function](#theorem-derivative-of-inverse) and [exp is its own derivative](#theorem-derivative-of-exponential), $\log'(x) = 1/\exp'(\log x) = 1/x$. The function $1/t$ is differentiable on $(0, \infty)$, hence continuous, by parts 4 and 8 of [Rules of differentiation](#theorem-differentiation-rules). So part 2 of the [Fundamental theorem of calculus for the Riemann integral](#theorem-fundamental-theorem-of-calculus-for-the-riemann-integral) gives $\int_1^x \frac1t \, dt = \log x - \log 1 = \log x$ for $x > 1$; for $x < 1$ it gives $\int_x^1 \frac1t \, dt = -\log x$, which is the claim, since exchanging the ends of an integral changes its sign. For $x = 1$ both sides are $0$.
:::
::::

So far $x^a$ has a meaning only for a natural number $a$. The logarithm extends it to every real exponent.

(def-real-power)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real power
```
:::
::::

For example, $2^{1/2} = \exp(\tfrac12 \log 2)$ is the number whose square is $\exp(\log 2) = 2$, so $2^{1/2} = \sqrt 2$. Also $e^a = \exp(a \log e) = \exp(a)$, as the notation $e^x$ suggests.

(theorem-real-power-laws)=
::::{prf:theorem} Laws of real powers {topics}`Real power; laws, Exponential function; as a limit of powers`
:enumerated: false

Let $x, y > 0$, $a$ and $b$ be real numbers ({term}`real power`).

1. For a {term}`natural number` $n$, the real power $x^n$ agrees with the {term}`power` $x^n$, and for $n \ge 1$, $x^{1/n} = \sqrt[n]{x}$ ({term}`nth root`).
2. $x^{a + b} = x^a x^b$, $(x^a)^b = x^{a b}$, $(x y)^a = x^a y^a$ and $x^{-a} = 1/x^a$.
3. The function $t \mapsto t^a$ on $(0, \infty)$ is differentiable, with derivative $a t^{a - 1}$ at every $t$ ({term}`differentiable function`, {term}`derivative`).
4. For every real number $z$, $\big(1 + \frac{z}{n + 1}\big)^{n + 1} \to e^z$ as $n \in \mathbb N$ grows ({term}`convergent sequence`, {term}`exponential function`).

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 2.* By [Laws of the exponential function](#theorem-exponential-laws), $\exp((a + b) \log x) = \exp(a \log x) \exp(b \log x)$. By part 1 of [Laws of the logarithm](#theorem-logarithm-laws), $\log(x^a) = a \log x$, so $(x^a)^b = \exp(b a \log x) = x^{ab}$. By part 2 of the same laws, $\exp(a \log(x y)) = \exp(a \log x + a \log y) = x^a y^a$. And $\exp(-a \log x) = 1/\exp(a \log x)$.

*Part 1.* $x^0 = \exp(0) = 1$ and $x^1 = \exp(\log x) = x$, and so $x^{n + 1} = x^n x$ for real powers, by part 2. By induction the two meanings agree. For $n \ge 1$, $(x^{1/n})^n = x^1 = x$ and $x^{1/n} > 0$, so $x^{1/n} = \sqrt[n]{x}$ by the uniqueness in [Roots exist](#theorem-roots).

*Part 3.* By the chain rule, part 3 of [Rules of differentiation](#theorem-differentiation-rules), with [exp is its own derivative](#theorem-derivative-of-exponential) and part 4 of Laws of the logarithm, the derivative of $\exp(a \log t)$ is $\exp(a \log t) \cdot a/t = a t^a t^{-1} = a t^{a - 1}$.

*Part 4.* For $z = 0$ every term is $1 = e^0$. Otherwise let $h_n := z/(n + 1)$, so that $h_n \neq 0$ and $h_n \to 0$, by [Standard limits](#lemma-standard-limits) and [the limit laws](#theorem-limit-laws). From some index on, $1 + h_n > 0$, and

$$(n + 1) \log(1 + h_n) = z \cdot \frac{\log(1 + h_n) - \log 1}{h_n} \to z \log'(1) = z,$$

by part 6 of Rules of differentiation. Since $\exp$ is continuous, part 4 of [Laws of continuity](#theorem-continuity-laws) gives $(1 + h_n)^{n + 1} = \exp((n + 1) \log(1 + h_n)) \to \exp(z)$.
:::
::::

Part 4 is where $e$ first came up, in a question about interest. A bank that pays $100\%$ a year turns $1$ into $2$. If it pays half of that twice a year, $1$ becomes $(1 + \tfrac12)^2 = 2.25$, and if it pays ever smaller shares ever more often, the amount after a year approaches $e \approx 2.718$.

## Sine and cosine

Keeping only the odd or only the even powers in the series of $\exp$, with alternating signs, gives two more functions.

(lemma-sine-and-cosine-series-converge)=
::::{prf:lemma} The series of sine and cosine converge
:enumerated: false

For every {term}`real number` $x$, the {term}`sequences <Sequence>` $\big((-1)^n \frac{x^{2n + 1}}{(2n + 1)!}\big)_{n \in \mathbb N}$ and $\big((-1)^n \frac{x^{2n}}{(2n)!}\big)_{n \in \mathbb N}$ have {term}`absolutely convergent series <Absolutely convergent series>` ({term}`factorial`, {term}`power`).

:::{prf:proof}
:enumerated: false
:class: dropdown

The absolute values of the terms are $|x|^{2n + 1}/(2n + 1)!$ and $|x|^{2n}/(2n)!$, which are different terms of the series of $(|x|^n/n!)$. So their partial sums are at most $\exp(|x|)$, by [The exponential series converges](#lemma-exponential-series-converges) and part 2 of [Laws of series](#theorem-series-laws), and the same part shows that they converge ({term}`exponential function`).
:::
::::

(def-sine)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-sine
```
:::
::::

(def-cosine)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cosine
```
:::
::::

Geometry introduces the sine and the cosine as the coordinates of a point that moves on the unit circle. The power series have the advantage that they need no notion of angle or of arc length, and [Values and periods of sine and cosine](#theorem-periods-of-sine-and-cosine), below, recovers the circle from them.

(theorem-derivatives-of-sine-and-cosine)=
::::{prf:theorem} The derivatives of sine and cosine {topics}`Sine; derivative, Cosine; derivative, Derivative; of sine and cosine`
:enumerated: false

$\sin$ and $\cos$ are {term}`differentiable functions <Differentiable function>`, with $\sin'(x) = \cos(x)$ and $\cos'(x) = -\sin(x)$ for every real number $x$ ({term}`sine`, {term}`cosine`, {term}`derivative`).

:::{prf:proof}
:enumerated: false
:class: dropdown

The sine is the {term}`power series` with center $0$ and coefficients $c_{2n + 1} := (-1)^n/(2n + 1)!$ and $c_{2n} := 0$, since terms that are $0$ only repeat partial sums. In the same way, the cosine is the one with coefficients $c_{2n} := (-1)^n/(2n)!$ and $c_{2n + 1} := 0$. Both converge at every real number, by [The series of sine and cosine converge](#lemma-sine-and-cosine-series-converge), so their {term}`radius of convergence` is $\infty$, by part 1 of [Power series](#theorem-power-series). By part 3 of the same theorem, their derivatives are the power series with coefficients $(m + 1) c_{m + 1}$. For the sine, these are $(2n + 1)(-1)^n/(2n + 1)! = (-1)^n/(2n)!$ at $m = 2n$ and $0$ at odd $m$, the coefficients of the cosine. For the cosine, they are $(2n + 2)(-1)^{n + 1}/(2n + 2)! = -(-1)^n/(2n + 1)!$ at $m = 2n + 1$ and $0$ at even $m$, the coefficients of $-\sin$ ({term}`factorial`).
:::
::::

(theorem-sine-and-cosine-laws)=
::::{prf:theorem} Laws of sine and cosine {topics}`Sine; laws, Cosine; laws, Addition formulas`
:enumerated: false

For all real numbers $x$ and $y$ ({term}`sine`, {term}`cosine`):

1. $\sin(0) = 0$, $\cos(0) = 1$, $\sin(-x) = -\sin(x)$ and $\cos(-x) = \cos(x)$;
2. $\sin(x)^2 + \cos(x)^2 = 1$, so $|\sin(x)| \le 1$ and $|\cos(x)| \le 1$;
3. *Addition formulas.* $\sin(x + y) = \sin(x) \cos(y) + \cos(x) \sin(y)$ and $\cos(x + y) = \cos(x) \cos(y) - \sin(x) \sin(y)$;
4. $\sin(2x) = 2 \sin(x) \cos(x)$ and $\cos(2x) = 2 \cos(x)^2 - 1 = 1 - 2 \sin(x)^2$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1* can be read off from the series, term by term: the sine has only odd powers of $x$, and the cosine only even ones.

*Parts 2 and 3.* Suppose that $u, v : \mathbb R \to \mathbb R$ are {term}`differentiable functions <Differentiable function>` with $u' = v$ and $v' = -u$ ({term}`derivative`). Then $u^2 + v^2$ has derivative $2 u v - 2 v u = 0$, by [Rules of differentiation](#theorem-differentiation-rules), so it is constant, by part 1 of [Consequences of the mean value theorem](#lemma-consequences-of-mean-value).

By [The derivatives of sine and cosine](#theorem-derivatives-of-sine-and-cosine), $u := \sin$ and $v := \cos$ are such functions, and $\sin(0)^2 + \cos(0)^2 = 1$. This is part 2. For part 3, fix $y$ and let

$$\begin{aligned} u(x) &:= \sin(x + y) - \sin(x) \cos(y) - \cos(x) \sin(y), \\ v(x) &:= \cos(x + y) - \cos(x) \cos(y) + \sin(x) \sin(y). \end{aligned}$$

Then $u' = v$ and $v' = -u$, by the same theorem and the chain rule, and $u(0) = v(0) = 0$ by part 1. So $u(x)^2 + v(x)^2 = 0$ for every $x$, and both are $0$, by the laws of [ℝ as an ordered field](#interface-real-ordered-field).

*Part 4* is part 3 with $y := x$, and part 2.
:::
::::

## The number π {topics}`Pi`

(lemma-first-zero-of-sine)=
::::{prf:lemma} The first zero of sine {topics}`Sine; zeros, Cosine; zeros`
:enumerated: false

There is a real number $p$ with $0 < p < 4$ such that $\sin(p) = 0$ and $\sin(x) > 0$ whenever $0 < x < p$. Moreover $\cos(p/2) = 0$, and $\cos(x) > 0$ whenever $-p/2 < x < p/2$ ({term}`sine`, {term}`cosine`).

:::{prf:proof}
:enumerated: false
:class: dropdown

The estimates use the alternating series test, part 4 of [Convergence tests](#theorem-convergence-tests), by which the sum of an alternating series is at least its partial sum with two terms ({term}`partial sum`), and the laws of [ℝ as an ordered field](#interface-real-ordered-field).

*$\sin(x) > 0$ for $0 < x \le 2$.* The numbers $x^{2n + 1}/(2n + 1)!$ decrease with $n$, since each is the previous one times $x^2/((2n + 2)(2n + 3)) \le 4/6$. They converge to $0$, by part 1 of Convergence tests and [The series of sine and cosine converge](#lemma-sine-and-cosine-series-converge). So $\sin(x) \ge x - x^3/6 = x(1 - x^2/6) > 0$.

*$\cos(2) < 0$.* We have $\cos(2) = 1 - \sum_{n = 0}^\infty (-1)^n a_n$ with $a_n := 2^{2n + 2}/(2n + 2)!$, by part 5 of [Laws of series](#theorem-series-laws). The $a_n$ decrease to $0$ for the same reason as above, with factors $4/((2n + 3)(2n + 4)) \le \tfrac13$. So the sum is at least $a_0 - a_1 = 2 - \tfrac23$, and $\cos(2) \le -\tfrac13$.

*The first zero of cosine.* On $[0, 2]$ the cosine is a {term}`continuous function`, by part 4 of [Rules of differentiation](#theorem-differentiation-rules), with $\cos(0) = 1$ and $\cos(2) < 0$. So $\cos(c) = 0$ for some $c$ with $0 < c < 2$, by the [Intermediate value theorem](#theorem-intermediate-value). By [The derivatives of sine and cosine](#theorem-derivatives-of-sine-and-cosine), $-\cos$ has the derivative $\sin$, which is positive on $(0, 2)$, so $-\cos$ is a {term}`strictly increasing function` on $[0, 2]$, by part 2 of [Consequences of the mean value theorem](#lemma-consequences-of-mean-value). So $\cos(x) > \cos(c) = 0$ for $0 \le x < c$, and also for $-c < x < 0$, since $\cos(-x) = \cos(x)$ by part 1 of [Laws of sine and cosine](#theorem-sine-and-cosine-laws).

*The first zero of sine.* Let $p := 2c$, so $0 < p < 4$. By part 4 of Laws of sine and cosine, $\sin(p) = 2 \sin(c) \cos(c) = 0$. For $0 < x < p$, $\sin(x) = 2 \sin(x/2) \cos(x/2) > 0$, since $0 < x/2 < c < 2$.
:::
::::

(def-pi)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-pi
```
:::
::::

[The first zero of sine](#lemma-first-zero-of-sine) shows that there is such a number, and that $0 < \pi < 4$. Better estimates with the same series give $\pi = 3.14159\ldots$ The ancient definition of $\pi$ is the area of the disk with radius $1$, and the [Measure and integration](#page-measure-and-integration) chapter proves, in [The area of a disk](#lemma-pi), that this is the same number.

(theorem-periods-of-sine-and-cosine)=
::::{prf:theorem} Values and periods of sine and cosine {topics}`Sine; period, Cosine; period, Pi; and the unit circle`
:enumerated: false

For every real number $x$ ({term}`sine`, {term}`cosine`, {term}`pi`):

1. $\cos(\pi/2) = 0$, $\sin(\pi/2) = 1$ and $\cos(\pi) = -1$;
2. $\sin(x + \pi/2) = \cos(x)$ and $\cos(x + \pi/2) = -\sin(x)$;
3. $\sin(x + \pi) = -\sin(x)$ and $\cos(x + \pi) = -\cos(x)$, so $\sin(x + 2\pi) = \sin(x)$ and $\cos(x + 2\pi) = \cos(x)$;
4. for all real numbers $u$ and $v$ with $u^2 + v^2 = 1$, exactly one $t$ with $0 \le t < 2\pi$ has $\cos(t) = u$ and $\sin(t) = v$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* By [The first zero of sine](#lemma-first-zero-of-sine), $\cos(\pi/2) = 0$ and $\sin(\pi/2) > 0$. So $\sin(\pi/2)^2 = 1$ by part 2 of [Laws of sine and cosine](#theorem-sine-and-cosine-laws), and $\sin(\pi/2) = 1$. By part 4 of those laws, $\cos(\pi) = 2 \cos(\pi/2)^2 - 1 = -1$.

*Parts 2 and 3* follow from part 1 by the addition formulas, part 3 of Laws of sine and cosine, with $\sin(\pi) = 0$.

*Part 4, existence.* We have $-1 \le u \le 1$. The cosine is a {term}`continuous function`, by [The derivatives of sine and cosine](#theorem-derivatives-of-sine-and-cosine) and part 4 of [Rules of differentiation](#theorem-differentiation-rules), and it goes from $1$ at $0$ to $-1$ at $\pi$, so some $s \in [0, \pi]$ has $\cos(s) = u$, by the [Intermediate value theorem](#theorem-intermediate-value). Then $\sin(s)^2 = 1 - u^2 = v^2$, and $\sin(s) \ge 0$. If $v \ge 0$, then $\sin(s) = v$, and $t := s$ works. If $v < 0$, then $\sin(s) = -v > 0$, so $0 < s < \pi$, and $t := 2\pi - s$ works, since $\cos(2\pi - s) = \cos(-s) = u$ and $\sin(2\pi - s) = \sin(-s) = v$ by part 3.

*Part 4, uniqueness.* Let $0 \le t < t' < 2\pi$ have the same cosine $u$ and sine $v$, and let $w := t' - t$. By the addition formulas, $\cos(w) = \cos(t') \cos(t) + \sin(t') \sin(t) = u^2 + v^2 = 1$. By part 4 of Laws of sine and cosine, $1 - 2 \sin(w/2)^2 = 1$, so $\sin(w/2) = 0$. But $0 < w/2 < \pi$, which contradicts the definition of $\pi$ as the least positive zero of the sine.
:::
::::

So as $t$ grows from $0$ to $2\pi$, the point $(\cos(t), \sin(t))$ of $\mathbb R^2$ goes once around the unit circle, starting at $(1, 0)$. This is the sine and cosine of geometry, with $t$ as the angle.
