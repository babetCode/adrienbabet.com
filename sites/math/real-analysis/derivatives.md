---
title: Derivatives
subtitle: Slopes of functions of a real variable, the rules for computing them, and the mean value theorem
label: page-derivatives
# subject: Real analysis
description: "Derivatives of functions from ℝ to ℝ: uniqueness, the sum, product and chain rules, the derivative of a power, Fermat's theorem on extreme points, the mean value theorem and its consequences, and partial derivatives and gradients of functions on ℝⁿ."
---

The derivative of a function at a point is the slope of its graph there: the limit of the slopes of the lines through $(x, f(x))$ and nearby points $(x + h, f(x + h))$. This book needs derivatives for three things: to show that the [exponential function](#def-exponential-function) is its own derivative, to compute integrals with the [fundamental theorem of calculus](#theorem-fundamental-theorem-of-calculus), and to state the remark of Chiani, Petris and Win that setting the gradient of a quadratic function to zero finds its minimum. The tool behind all three is the mean value theorem, which turns a fact about slopes into a fact about values.

As before, a law of the ordered field $\mathbb R$ is cited as [ℝ is an ordered field](#interface-real-ordered-field).

## The derivative

(def-differentiable-function)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-differentiable function
```
:::
::::

For example, $f(t) := t^2$ has derivative $2x$ at every $x$: for $h \neq 0$, $(f(x + h) - f(x))/h = (2xh + h^2)/h = 2x + h$, which is within $\varepsilon$ of $2x$ when $0 < |h| < \delta := \varepsilon$. The function $t \mapsto |t|$ is not differentiable at $0$: its difference quotients there are $1$ for $h > 0$ and $-1$ for $h < 0$, so no $L$ is within $\varepsilon = 1$ of both.

(lemma-derivative-unique)=
::::{prf:lemma} Derivatives are unique
:enumerated: false

If $f : \mathbb R \to \mathbb R$ has derivative $L$ and derivative $L'$ at $x$ ({term}`differentiable function`), then $L = L'$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Suppose $L \neq L'$, and let $\varepsilon := |L - L'|/2$. Take $\delta$ and $\delta'$ for $\varepsilon$ from the two derivatives, and $h := \min(\delta, \delta')/2$ ({term}`minimum`). Then the difference quotient $q$ at $h$ has $|L - L'| \le |L - q| + |q - L'| < 2\varepsilon = |L - L'|$, by the triangle inequality of [ℝ as an ordered field](#interface-real-ordered-field), which is impossible.
:::
::::

(def-derivative)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-derivative
```
:::
::::

[Derivatives are unique](#lemma-derivative-unique) is what makes $f'(x)$ name one number. For example, for $f(t) := t^2$, $f'(x) = 2x$ for every $x$, so $f'$ is the function $t \mapsto 2t$.

## Rules of differentiation {topics}`Derivative; rules`

(theorem-differentiation-rules)=
::::{prf:theorem} Rules of differentiation {topics}`Chain rule, Product rule, Power; derivative, Differentiable function; continuity`
:enumerated: false

Let $f, g : \mathbb R \to \mathbb R$ and let $x$ be a real number ({term}`differentiable function`, {term}`derivative`).

1. A constant function has derivative $0$ at $x$, and $t \mapsto t$ has derivative $1$.
2. If $f$ and $g$ are differentiable at $x$, then so are $f + g$, $c f$ for every real number $c$, and $f g$, with $(f + g)'(x) = f'(x) + g'(x)$, $(c f)'(x) = c f'(x)$ and $(f g)'(x) = f'(x) g(x) + f(x) g'(x)$.
3. *Chain rule.* If $g$ is differentiable at $x$ and $f$ is differentiable at $g(x)$, then $f \circ g$ is differentiable at $x$, with $(f \circ g)'(x) = f'(g(x)) \, g'(x)$.
4. If $f$ is differentiable at $x$, then $f$ is continuous at $x$: for every $\varepsilon > 0$ some $\delta > 0$ has $|f(y) - f(x)| < \varepsilon$ for every $y$ with $|y - x| < \delta$ ({term}`continuous function`). So a differentiable function is continuous.
5. For every natural number $n \ge 1$, $t \mapsto t^n$ is differentiable, with derivative $n t^{n - 1}$ at every $t$ ({term}`power`).
6. If $f$ is differentiable at $x$ and $(h_k)_{k \in \mathbb N}$ is a {term}`sequence` with $h_k \neq 0$ for every $k$ and $h_k \to 0$ ({term}`convergent sequence`), then $(f(x + h_k) - f(x))/h_k \to f'(x)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Write $q_f(h) := (f(x + h) - f(x))/h$ for $h \neq 0$. The estimates use the laws of [ℝ as an ordered field](#interface-real-ordered-field).

*Part 1.* The difference quotients are $0$ and $1$.

*Part 4.* Take $\delta_1 \le 1$ with $|q_f(h) - f'(x)| < 1$ for $0 < |h| < \delta_1$. Then $|f(x + h) - f(x)| = |h| \, |q_f(h)| < |h| (|f'(x)| + 1)$, which is less than $\varepsilon$ when also $|h| < \varepsilon/(|f'(x)| + 1)$.

*Part 2.* $q_{f + g} = q_f + q_g$ and $q_{cf} = c \, q_f$, and the estimates are those of parts 3 of [the limit laws](#theorem-limit-laws), with $\varepsilon/2$ for each term. For the product, $q_{fg}(h) = q_f(h) \, g(x + h) + f(x) \, q_g(h)$. By part 4, $g(x + h)$ is close to $g(x)$ for small $|h|$, and the estimate of part 4 of the limit laws gives $q_{fg}(h) \to f'(x) g(x) + f(x) g'(x)$: given $\varepsilon$, choose $\delta$ so small that $|q_f(h) - f'(x)|$, $|g(x + h) - g(x)|$ and $|q_g(h) - g'(x)|$ are below $\varepsilon/(3B)$, where $B := 1 + |f'(x)| + |g(x)| + |f(x)|$, and expand $q_f g(x + h) - f'(x) g(x) = (q_f - f'(x)) g(x + h) + f'(x)(g(x + h) - g(x))$.

*Part 3.* Let $u := g(x)$ and define $\varphi(y) := (f(y) - f(u))/(y - u)$ for $y \neq u$ and $\varphi(u) := f'(u)$ ({term}`definition by cases`). Then $f(y) - f(u) = \varphi(y)(y - u)$ for every $y$, and $\varphi$ is continuous at $u$ by the definition of $f'(u)$. So $f(g(x + h)) - f(g(x)) = \varphi(g(x + h)) (g(x + h) - g(x))$, and $q_{f \circ g}(h) = \varphi(g(x + h)) \, q_g(h)$. As $h \to 0$, $g(x + h) \to g(x) = u$ by part 4, so $\varphi(g(x + h)) \to f'(u)$, and $q_g(h) \to g'(x)$; the product estimate of part 2 gives $q_{f \circ g}(h) \to f'(u) g'(x)$.

*Part 5.* By induction on $n$: for $n = 1$ this is part 1. If $t^n$ has derivative $n t^{n - 1}$, then $t^{n + 1} = t^n \cdot t$ has derivative $n t^{n - 1} \cdot t + t^n \cdot 1 = (n + 1) t^n$ by part 2.

*Part 6.* Take $\delta$ for $\varepsilon$ in the definition of the derivative, and $N$ with $|h_k| < \delta$ for $k \ge N$. Then $|q_f(h_k) - f'(x)| < \varepsilon$ for $k \ge N$, since $0 < |h_k| < \delta$.
:::
::::

For example, $t \mapsto 3t^2 + 1$ has derivative $6t$, by parts 1, 2 and 5, and $t \mapsto (2t + 1)^2$ has derivative $2(2t + 1) \cdot 2 = 8t + 4$ by the chain rule.

## The mean value theorem {topics}`Mean value theorem`

At a peak or a valley of a smooth graph, the tangent line is horizontal.

(lemma-fermat)=
::::{prf:lemma} Fermat's theorem {topics}`Fermat's theorem, Derivative; at a largest or least value`
:enumerated: false

Let $f : \mathbb R \to \mathbb R$ be differentiable at $x$ ({term}`differentiable function`), and suppose that some $r > 0$ has $f(y) \le f(x)$ for every $y$ with $|y - x| < r$, or $f(y) \ge f(x)$ for every such $y$. Then $f'(x) = 0$ ({term}`derivative`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Suppose $f(y) \le f(x)$ near $x$; the other case is the same with $-f$, by part 2 of [Rules of differentiation](#theorem-differentiation-rules). For $0 < h < r$, the difference quotient $(f(x + h) - f(x))/h \le 0$, and for $-r < h < 0$ it is $\ge 0$. If $f'(x) > 0$, then for $\varepsilon := f'(x)$ every quotient with small $|h|$ is within $\varepsilon$ of $f'(x)$, hence positive, which fails for small $h > 0$. If $f'(x) < 0$, the quotients with small $h < 0$ fail in the same way. So $f'(x) = 0$, since the order of [ℝ as an ordered field](#interface-real-ordered-field) is linear.
:::
::::

(theorem-mean-value)=
::::{prf:theorem} Mean value theorem
:enumerated: false

Let $f : \mathbb R \to \mathbb R$ be a {term}`differentiable function`, and let $a < b$. Some $\xi$ with $a < \xi < b$ has $f(b) - f(a) = f'(\xi)(b - a)$ ({term}`derivative`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $g(t) := f(t) - f(a) - \frac{f(b) - f(a)}{b - a}(t - a)$. By parts 1 and 2 of [Rules of differentiation](#theorem-differentiation-rules), $g$ is differentiable with $g'(t) = f'(t) - \frac{f(b) - f(a)}{b - a}$, and $g(a) = g(b) = 0$. By part 4, $g$ is continuous, so by the [Extreme value theorem](#theorem-extreme-value) on $\{t : a \le t \le b\}$, $g$ attains a largest value at some $t^*$ and a least value at some $t_*$ there.

If $g(t^*) > 0$, then $t^*$ is neither $a$ nor $b$, so $a < t^* < b$, and $g(y) \le g(t^*)$ for $|y - t^*| < r := \min(t^* - a, b - t^*)$ ({term}`minimum`); [Fermat's theorem](#lemma-fermat) gives $g'(t^*) = 0$. If $g(t_*) < 0$, the same argument gives $g'(t_*) = 0$ at some $a < t_* < b$. Otherwise $g(t) = 0$ for every $t$ between $a$ and $b$, and $\xi := (a + b)/2$ has $g(\xi + h) = g(\xi)$ for small $|h|$, so $g'(\xi) = 0$. In each case some $\xi$ with $a < \xi < b$ has $g'(\xi) = 0$, which is the claim.
:::
::::

(lemma-consequences-of-mean-value)=
::::{prf:lemma} Consequences of the mean value theorem {topics}`Derivative; sign, Derivative; linear approximation`
:enumerated: false

Let $f : \mathbb R \to \mathbb R$ be a {term}`differentiable function` ({term}`derivative`).

1. If $f'(t) = 0$ for every $t$, then $f$ is constant.
2. If $f'(t) \ge 0$ for every $t$, then $f(s) \le f(t)$ whenever $s \le t$; if $f'(t) > 0$ for every $t$, then $f(s) < f(t)$ whenever $s < t$.
3. If $f'$ is differentiable too, and some $B$ has $|f''(\eta)| \le B$ for every $\eta$ between $x$ and $x + h$, where $f'' := (f')'$, then $|f(x + h) - f(x) - h f'(x)| \le B h^2$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Each part applies the [Mean value theorem](#theorem-mean-value).

*Parts 1 and 2.* For $s < t$, $f(t) - f(s) = f'(\xi)(t - s)$ for some $\xi$, which is $0$, $\ge 0$ or $> 0$ in the three cases, since $t - s > 0$ ([ℝ is an ordered field](#interface-real-ordered-field)).

*Part 3.* For $h = 0$ there is nothing to show. Otherwise $f(x + h) - f(x) = h f'(\xi)$ for some $\xi$ between $x$ and $x + h$, and $f'(\xi) - f'(x) = (\xi - x) f''(\eta)$ for some $\eta$ between $x$ and $\xi$, by the theorem applied to $f'$ (or $f'(\xi) = f'(x)$ if $\xi = x$). So $|f(x + h) - f(x) - h f'(x)| = |h| \, |\xi - x| \, |f''(\eta)| \le B h^2$, since $|\xi - x| \le |h|$.
:::
::::

## Partial derivatives and gradients

A function of several variables has a slope in each coordinate direction: freeze all coordinates but one, and differentiate in that one.

(def-partial-derivative)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-partial derivative
```
:::
::::

(def-gradient)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-gradient
```
:::
::::

For example, for $f(x) := x_1^2 + 3 x_1 x_2$ on $\mathbb R^2$, $\partial f / \partial x_1 (x) = 2 x_1 + 3 x_2$ and $\partial f / \partial x_2 (x) = 3 x_1$, by [Rules of differentiation](#theorem-differentiation-rules), so $\nabla f(x) = (2 x_1 + 3 x_2, 3 x_1)$. The gradient is $0$ exactly at $x = 0$, which is where $f$ has a horizontal tangent plane. The [Linear algebra](#page-linear-algebra) chapter computes the gradient of every quadratic function, in [Minimizing a quadratic function](#theorem-quadratic-minimum).
