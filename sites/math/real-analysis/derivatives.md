---
title: Derivatives
subtitle: Slopes of functions of a real variable, the rules for computing them, the mean value theorem and Taylor's theorem
label: page-derivatives
# subject: Real analysis
description: "Derivatives of functions on subsets of ℝ: uniqueness, the sum, product, quotient and chain rules, the derivative of a power and of an inverse function, Fermat's theorem on extreme points, the mean value theorem and its consequences, Taylor's theorem, and partial derivatives and gradients of functions on open subsets of ℝⁿ."
---

The derivative of a function at a point is the slope of its graph there: the limit of the slopes of the lines through $(x, f(x))$ and nearby points $(x + h, f(x + h))$. It tells how fast the value changes as the input does, as a velocity tells how fast a position changes with time. This page proves the rules for computing derivatives. Its main theorem, the [mean value theorem](#theorem-mean-value), then goes the other way, from facts about slopes to facts about values: a function whose slope is never negative never goes down, and a function is close to the polynomial that has the same first few derivatives at a point.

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

For example, $f(t) := t^2$ has derivative $2x$ at every $x$: for $h \neq 0$, $(f(x + h) - f(x))/h = (2xh + h^2)/h = 2x + h$, which is within $\varepsilon$ of $2x$ when $0 < |h| < \delta := \varepsilon$. For a function on a {term}`closed interval` $[a, b]$, only $h > 0$ counts at $x = a$, and only $h < 0$ at $x = b$. In the words of the [previous page](#page-continuity), $L$ is the limit of the difference quotient $(f(x + h) - f(x))/h$ as $h \to 0$. The condition that $x$ is a limit point of $D$ makes sure that there are such $h$, however small. The function $t \mapsto |t|$ is not differentiable at $0$: its difference quotients there are $1$ for $h > 0$ and $-1$ for $h < 0$, so no $L$ is within $\varepsilon = 1$ of both.

(lemma-derivative-unique)=
::::{prf:lemma} Derivatives are unique
:enumerated: false

If a function $f$ on a {term}`subset` $D$ of $\mathbb R$ has derivative $L$ and derivative $L'$ at $x$ ({term}`differentiable function`), then $L = L'$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Suppose $L \neq L'$, and let $\varepsilon := |L - L'|/2$. Take $\delta$ and $\delta'$ for $\varepsilon$ from the two derivatives. Since $x$ is a {term}`limit point` of $D$, some $h$ with $0 < |h| < \min(\delta, \delta')$ has $x + h \in D$ ({term}`minimum`). Then the difference quotient $q$ at $h$ has $|L - L'| \le |L - q| + |q - L'| < 2\varepsilon = |L - L'|$, by the triangle inequality of [ℝ as an ordered field](#interface-real-ordered-field), which is impossible.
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
::::{prf:theorem} Rules of differentiation {topics}`Chain rule, Product rule, Quotient rule, Power; derivative, Differentiable function; continuity`
:enumerated: false

Let $D$ be a {term}`subset` of $\mathbb R$, let $f, g : D \to \mathbb R$, and let $x \in D$ be a {term}`limit point` of $D$ ({term}`differentiable function`, {term}`derivative`).

1. A constant function on $D$ has derivative $0$ at $x$, and $t \mapsto t$ has derivative $1$.
2. If $f$ and $g$ are differentiable at $x$, then so are $f + g$, $c f$ for every real number $c$, and $f g$, with $(f + g)'(x) = f'(x) + g'(x)$, $(c f)'(x) = c f'(x)$ and $(f g)'(x) = f'(x) g(x) + f(x) g'(x)$.
3. *Chain rule.* If $g$ is differentiable at $x$ and has its values in a set $E \subseteq \mathbb R$, and $k : E \to \mathbb R$ is differentiable at $g(x)$, then $k \circ g : t \mapsto k(g(t))$ is differentiable at $x$, with $(k \circ g)'(x) = k'(g(x)) \, g'(x)$.
4. If $f$ is differentiable at $x$, then $f$ is continuous at $x$ ({term}`continuous function`). So a differentiable function is continuous.
5. For every natural number $n \ge 1$, $t \mapsto t^n$ on $\mathbb R$ is differentiable, with derivative $n t^{n - 1}$ at every $t$ ({term}`power`).
6. $f$ has derivative $L$ at $x$ exactly when $(f(x + h_k) - f(x))/h_k \to L$ for every {term}`sequence` $(h_k)_{k \in \mathbb N}$ of real numbers with $h_k \neq 0$ and $x + h_k \in D$ for every $k$ and $h_k \to 0$ ({term}`convergent sequence`).
7. *Restriction.* If $f$ is differentiable at $x$ and $x$ is a limit point of a set $E \subseteq D$ with $x \in E$, then the restriction of $f$ to $E$ has the same derivative at $x$. Conversely, if the restriction of $f$ to $E$ is differentiable at $x$, and $E$ contains every $y \in D$ with $|y - x| < r$, for some $r > 0$, then $f$ is differentiable at $x$ with the same derivative.
8. *Quotient rule.* If $f$ and $g$ are differentiable at $x$ and $g(t) \neq 0$ for every $t \in D$, then $f/g$ is differentiable at $x$, with $(f/g)'(x) = \dfrac{f'(x) g(x) - f(x) g'(x)}{g(x)^2}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Write $q_f(h) := (f(x + h) - f(x))/h$ for $h \neq 0$ with $x + h \in D$, and let $h$ stand for such numbers throughout. The estimates use the laws of [ℝ as an ordered field](#interface-real-ordered-field).

*Part 1.* The difference quotients are $0$ and $1$.

*Part 4.* Take $\delta_1 \le 1$ with $|q_f(h) - f'(x)| < 1$ for $0 < |h| < \delta_1$. Then $|f(x + h) - f(x)| = |h| \, |q_f(h)| < |h| (|f'(x)| + 1)$, which is less than $\varepsilon$ when also $|h| < \varepsilon/(|f'(x)| + 1)$.

*Part 2.* $q_{f + g} = q_f + q_g$, $q_{cf} = c \, q_f$ and $q_{fg}(h) = q_f(h) \, g(x + h) + f(x) \, q_g(h)$. As $h \to 0$, $q_f(h) \to f'(x)$ and $q_g(h) \to g'(x)$, and $g(x + h) \to g(x)$ by part 4 ({term}`limit of a function`). So part 3 of [Limits of functions by sequences](#theorem-limits-by-sequences) gives the three limits.

*Part 3.* Let $u := g(x)$ and define $\varphi : E \to \mathbb R$ by $\varphi(y) := (k(y) - k(u))/(y - u)$ for $y \neq u$ and $\varphi(u) := k'(u)$ ({term}`definition by cases`). Then $k(y) - k(u) = \varphi(y)(y - u)$ for every $y \in E$, and $\varphi$ is continuous at $u$ by the definition of $k'(u)$. So $k(g(x + h)) - k(g(x)) = \varphi(g(x + h)) (g(x + h) - g(x))$, and $q_{k \circ g}(h) = \varphi(g(x + h)) \, q_g(h)$. The function $h \mapsto \varphi(g(x + h))$ is continuous at $0$ by part 4 and part 5 of [Laws of continuity](#theorem-continuity-laws), so it goes to $\varphi(u) = k'(u)$ as $h \to 0$, and $q_g(h) \to g'(x)$. The product goes to $k'(u) \, g'(x)$, as in part 2.

*Part 5.* By induction on $n$: for $n = 1$ this is part 1. If $t^n$ has derivative $n t^{n - 1}$, then $t^{n + 1} = t^n \cdot t$ has derivative $n t^{n - 1} \cdot t + t^n \cdot 1 = (n + 1) t^n$ by part 2.

*Part 6* is part 1 of Limits of functions by sequences for the function $q_f$, whose limit at $0$ is the derivative by definition.

*Part 7.* The restriction has fewer difference quotients, so the $\delta$ for $f$ works for it. Conversely, if $\delta$ works for the restriction, then $\min(\delta, r)$ works for $f$ ({term}`minimum`), since every $h$ with $|h| < r$ and $x + h \in D$ has $x + h \in E$.

*Part 8.* The difference quotient of $1/g$ is $\frac1h \big( \frac{1}{g(x + h)} - \frac{1}{g(x)} \big) = -\frac{q_g(h)}{g(x + h) \, g(x)}$, which goes to $-g'(x)/g(x)^2$ by part 4 and part 3 of Limits of functions by sequences. Part 2 for $f \cdot (1/g)$ gives the claim.
:::
::::

For example, $t \mapsto 3t^2 + 1$ has derivative $6t$, by parts 1, 2 and 5, and $t \mapsto (2t + 1)^2$ has derivative $2(2t + 1) \cdot 2 = 8t + 4$ by the chain rule. By the quotient rule, $t \mapsto 1/t$ on $\{t \in \mathbb R : t \neq 0\}$ has derivative $-1/t^2$.

## The mean value theorem {topics}`Mean value theorem, Rolle's theorem`

At a peak or a valley of a smooth graph, the tangent line is horizontal.

(lemma-fermat)=
::::{prf:lemma} Fermat's theorem {topics}`Fermat's theorem, Derivative; at a largest or least value`
:enumerated: false

Let $f$ be a function on a {term}`subset` $D$ of $\mathbb R$ that is differentiable at $x$ ({term}`differentiable function`). Suppose that some $r > 0$ is such that every real number $y$ with $|y - x| < r$ is in $D$ and has $f(y) \le f(x)$, or that every such $y$ is in $D$ and has $f(y) \ge f(x)$. Then $f'(x) = 0$ ({term}`derivative`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Suppose $f(y) \le f(x)$ near $x$; the other case is the same with $-f$, by part 2 of [Rules of differentiation](#theorem-differentiation-rules). For $0 < h < r$, the difference quotient $(f(x + h) - f(x))/h \le 0$, and for $-r < h < 0$ it is $\ge 0$. If $f'(x) > 0$, then for $\varepsilon := f'(x)$ every quotient with small $|h|$ is within $\varepsilon$ of $f'(x)$, hence positive, which fails for small $h > 0$. If $f'(x) < 0$, the quotients with small $h < 0$ fail in the same way. So $f'(x) = 0$, since the order of [ℝ as an ordered field](#interface-real-ordered-field) is linear.
:::
::::

The condition that $D$ contains all numbers near $x$ matters: $t \mapsto t$ on $[0, 1]$ has its largest value at $1$, where its derivative is $1$.

(theorem-mean-value)=
::::{prf:theorem} Mean value theorem
:enumerated: false

Let $a < b$ be real numbers, and let $f : [a, b] \to \mathbb R$ be a {term}`continuous function` that is differentiable at every $t \in (a, b)$ ({term}`closed interval`, {term}`open interval`, {term}`differentiable function`). Some $\xi$ with $a < \xi < b$ has $f(b) - f(a) = f'(\xi)(b - a)$ ({term}`derivative`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $g(t) := f(t) - f(a) - \frac{f(b) - f(a)}{b - a}(t - a)$. Then $g(a) = g(b) = 0$, and by parts 1 and 2 of [Rules of differentiation](#theorem-differentiation-rules), $g'(t) = f'(t) - \frac{f(b) - f(a)}{b - a}$ for $t \in (a, b)$. By parts 1 and 2 of [Laws of continuity](#theorem-continuity-laws), $g$ is continuous. The interval $[a, b]$ is closed and bounded, by part 3 of [Sets given by inequalities](#lemma-open-and-closed-sets), so by the [Extreme value theorem](#theorem-extreme-value) $g$ attains a largest value at some $t^*$ and a least value at some $t_*$ there.

If $g(t^*) > 0$, then $t^*$ is neither $a$ nor $b$, so $a < t^* < b$, and $g(y) \le g(t^*)$ for $|y - t^*| < r := \min(t^* - a, b - t^*)$ ({term}`minimum`); [Fermat's theorem](#lemma-fermat) gives $g'(t^*) = 0$. If $g(t_*) < 0$, the same argument gives $g'(t_*) = 0$ at some $a < t_* < b$. Otherwise $g(t) = 0$ for every $t$ between $a$ and $b$, and $\xi := (a + b)/2$ has $g(\xi + h) = g(\xi)$ for small $|h|$, so $g'(\xi) = 0$. In each case some $\xi$ with $a < \xi < b$ has $g'(\xi) = 0$, which is the claim.
:::
::::

If $f(a) = f(b)$, the theorem says that $f'(\xi) = 0$ for some $\xi$. This case is known as Rolle's theorem, and the proof above reduces the general case to it. In terms of motion, a car that covers a distance in some time has, at some moment, exactly its average velocity.

(lemma-consequences-of-mean-value)=
::::{prf:lemma} Consequences of the mean value theorem {topics}`Derivative; sign, Derivative; linear approximation`
:enumerated: false

Let $I$ be an {term}`interval` with more than one element, and let $f : I \to \mathbb R$ be a {term}`continuous function` that is differentiable at every inner point of $I$, that is, at every $t \in I$ with $r < t < s$ for some $r, s \in I$ ({term}`differentiable function`, {term}`derivative`).

1. If $f'(t) = 0$ at every inner point $t$, then $f$ is constant.
2. If $f'(t) \ge 0$ at every inner point $t$, then $f(s) \le f(t)$ whenever $s \le t$; if $f'(t) > 0$ at every inner point $t$, then $f$ is a {term}`strictly increasing function`.
3. If $f$ and $f'$ are differentiable on all of $I$, $x$ and $x + h$ are in $I$, and some $B$ has $|f''(\eta)| \le B$ for every $\eta$ between $x$ and $x + h$, where $f'' := (f')'$, then $|f(x + h) - f(x) - h f'(x)| \le B h^2$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Each part applies the [Mean value theorem](#theorem-mean-value) to the restriction of $f$ or $f'$ to a closed interval in $I$. By part 7 of [Laws of continuity](#theorem-continuity-laws) and part 7 of [Rules of differentiation](#theorem-differentiation-rules), the restriction is continuous and has the same derivatives.

*Parts 1 and 2.* For $s < t$ in $I$, $f(t) - f(s) = f'(\xi)(t - s)$ for some $\xi$ with $s < \xi < t$, which is $0$, $\ge 0$ or $> 0$ in the three cases, since $t - s > 0$ ([ℝ is an ordered field](#interface-real-ordered-field)).

*Part 3.* For $h = 0$ there is nothing to show. Otherwise $f(x + h) - f(x) = h f'(\xi)$ for some $\xi$ between $x$ and $x + h$, and $f'(\xi) - f'(x) = (\xi - x) f''(\eta)$ for some $\eta$ between $x$ and $\xi$, by the theorem applied to $f'$, which is continuous by part 4 of Rules of differentiation. So $|f(x + h) - f(x) - h f'(x)| = |h| \, |\xi - x| \, |f''(\eta)| \le B h^2$, since $|\xi - x| \le |h|$.
:::
::::

The interval matters in part 1: the function on $\{t \in \mathbb R : t \neq 0\}$ with value $0$ for $t < 0$ and $1$ for $t > 0$ has derivative $0$ everywhere and is not constant.

A function whose slope increases bends upward. This idea can be said without a derivative: between two points, the graph lies below the segment that connects them.

(def-convex-function)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-convex function
```
:::
::::

For example, $t \mapsto t^2$, the exponential function and $t \mapsto |t|$ are convex on $\mathbb R$. The first two follow from part 1 of the next theorem, and the third from the triangle inequality.

(theorem-convex-functions)=
::::{prf:theorem} Convex functions {topics}`Convex function; laws, Higher derivative; of a convex function, Continuous function; convex functions`
:enumerated: false

Let $I$ be an {term}`interval` that is an {term}`open set`, and let $\varphi : I \to \mathbb R$.

1. If $\varphi$ is twice differentiable with $\varphi''(t) \ge 0$ for every $t \in I$, then $\varphi$ is {term}`convex <Convex function>` ({term}`higher derivative`).
2. If $\varphi$ is convex, then for every $x \in I$ some real number $c$ has $\varphi(y) \ge \varphi(x) + c (y - x)$ for every $y \in I$.
3. If $\varphi$ is convex, then it is a {term}`continuous function`.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* Let $a < b$ be in $I$, let $0 < t < 1$, and let $z := ta + (1 - t)b$, so $z - a = (1 - t)(b - a)$ and $b - z = t(b - a)$. By the [Mean value theorem](#theorem-mean-value), $\varphi(z) - \varphi(a) = \varphi'(\xi)(z - a)$ and $\varphi(b) - \varphi(z) = \varphi'(\eta)(b - z)$ with $\xi < z < \eta$, and $\varphi'(\xi) \le \varphi'(\eta)$ by [Consequences of the mean value theorem](#lemma-consequences-of-mean-value). So $t(\varphi(z) - \varphi(a)) \le (1 - t)(\varphi(b) - \varphi(z))$, since both sides contain the positive factor $t(1 - t)(b - a)$. This says that $\varphi(z) \le t\varphi(a) + (1 - t)\varphi(b)$.

*Part 2.* For $u < x < v$ in $I$, convexity with $x = tu + (1 - t)v$, $t = \frac{v - x}{v - u}$, gives $t(\varphi(x) - \varphi(u)) \le (1 - t)(\varphi(v) - \varphi(x))$, which says that $\frac{\varphi(x) - \varphi(u)}{x - u} \le \frac{\varphi(v) - \varphi(x)}{v - x}$. So the slopes on the left, for all $u < x$, have a {term}`supremum` $c$, by [ℝ is complete](#interface-real-completeness), and $c$ is at most every slope on the right. For $y > x$ and for $y < x$ this is the claim.

*Part 3.* Let $x \in I$ and take $v > x$ in $I$. For $x < y < v$, part 2 and convexity give $\varphi(x) + c(y - x) \le \varphi(y) \le \varphi(x) + \frac{\varphi(v) - \varphi(x)}{v - x}(y - x)$. Both bounds are within $\varepsilon$ of $\varphi(x)$ when $y - x$ is small enough. The same holds on the other side of $x$.
:::
::::

The mean value theorem also has a version for two functions at once. It says that at some moment the ratio of two rates of change equals the ratio of the total changes. With it, a limit of the form "$0/0$" can often be found by differentiating.

(theorem-lhopital)=
::::{prf:theorem} Cauchy's mean value theorem and L'Hôpital's rule {topics}`L'Hôpital's rule, Mean value theorem; for two functions, Limit of a function; of a quotient`
:enumerated: false

1. Let $a < b$, and let $f, g : [a, b] \to \mathbb R$ be {term}`continuous functions <Continuous function>` that are differentiable at every $t \in (a, b)$ ({term}`closed interval`, {term}`open interval`, {term}`differentiable function`). Some $\xi \in (a, b)$ has $(f(b) - f(a)) \, g'(\xi) = (g(b) - g(a)) \, f'(\xi)$ ({term}`derivative`).
2. *L'Hôpital's rule.* Let $I$ be an {term}`interval` with more than one element, let $a \in I$, and let $f, g : I \to \mathbb R$ be continuous functions with $f(a) = g(a) = 0$ that are differentiable at every $x \in I$ with $x \neq a$, with $g'(x) \neq 0$. If $f'(x)/g'(x) \to L$ as $x \to a$, then $g(x) \neq 0$ for every $x \neq a$ in $I$, and $f(x)/g(x) \to L$ as $x \to a$ ({term}`limit of a function`).

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* Let $k(t) := (f(b) - f(a)) \, g(t) - (g(b) - g(a)) \, f(t)$. It is continuous on $[a, b]$, by part 2 of [Laws of continuity](#theorem-continuity-laws), and $k(a) = k(b) = f(b) g(a) - g(b) f(a)$. By the [Mean value theorem](#theorem-mean-value), some $\xi$ has $k'(\xi) = 0$, which is the claim, by part 2 of [Rules of differentiation](#theorem-differentiation-rules).

*Part 2.* Let $x \neq a$ be in $I$. The restrictions of $f$ and $g$ to the closed interval between $a$ and $x$ are continuous, with the same derivatives inside it, by part 7 of Laws of continuity and part 7 of Rules of differentiation. By the Mean value theorem, $g(x) = g(x) - g(a) = g'(\eta)(x - a) \neq 0$ for some $\eta$ between them. By part 1, some $\xi$ strictly between $a$ and $x$ has $f(x) \, g'(\xi) = g(x) \, f'(\xi)$, so $f(x)/g(x) = f'(\xi)/g'(\xi)$. For $\varepsilon > 0$, take $\delta > 0$ such that $|f'(y)/g'(y) - L| < \varepsilon$ whenever $y \in I$ and $0 < |y - a| < \delta$. If $0 < |x - a| < \delta$, then $0 < |\xi - a| < \delta$, so $|f(x)/g(x) - L| < \varepsilon$.
:::
::::

For example, $\frac{t^3 - 1}{t^2 - 1} \to \frac{3 \cdot 1}{2 \cdot 1} = \frac32$ as $t \to 1$, for $t$ in the interval $[\tfrac12, 2]$, since $(3t^2)/(2t) \to 3/2$.

A function whose derivative is positive has an inverse, and the slope of the inverse is the reciprocal of the slope, since exchanging the two axes turns a line of slope $m$ into one of slope $1/m$.

(theorem-derivative-of-inverse)=
::::{prf:theorem} The derivative of an inverse function {topics}`Inverse function; derivative, Derivative; of an inverse function`
:enumerated: false

Let $I$ be an {term}`interval` with more than one element, and let $f : I \to \mathbb R$ be a {term}`continuous function` that is a {term}`strictly increasing function`. If $f$ is differentiable at $x \in I$ with $f'(x) \neq 0$, then the {term}`inverse function` $f^{-1} : f[I] \to I$ is differentiable at $y := f(x)$, with $(f^{-1})'(y) = 1/f'(x)$ ({term}`differentiable function`, {term}`derivative`, {term}`image`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By [Inverses of strictly increasing functions](#theorem-continuous-inverse), $f[I]$ is an interval and $g := f^{-1}$ is continuous. The interval $f[I]$ has more than one element, so $y$ is a {term}`limit point` of it. Let $(h_k)$ be a {term}`sequence` of real numbers with $h_k \neq 0$, $y + h_k \in f[I]$ and $h_k \to 0$, and let $x_k := g(y + h_k)$. Then $x_k \neq x$, since $f(x_k) = y + h_k \neq y$, and $x_k \to x$ by part 4 of [Laws of continuity](#theorem-continuity-laws). So

$$\frac{g(y + h_k) - g(y)}{h_k} = \frac{x_k - x}{f(x_k) - f(x)} = \left( \frac{f(x_k) - f(x)}{x_k - x} \right)^{-1} \to \frac{1}{f'(x)},$$

by part 6 of [Rules of differentiation](#theorem-differentiation-rules) with the sequence $(x_k - x)$, and part 3 of [Limits of functions by sequences](#theorem-limits-by-sequences) for the quotient. By part 6 again, $g'(y) = 1/f'(x)$.
:::
::::

For example, for $f(t) := t^2$ on $[0, \infty)$ and $x > 0$, the derivative of the square root at $y = x^2$ is $1/(2x) = 1/(2\sqrt y)$.

## Taylor's theorem {topics}`Taylor's theorem`

The tangent line at $a$ is the line that fits the graph of $f$ best near $a$: it has the same value and the same slope there. A polynomial of higher degree can fit better still, by matching more derivatives.

(def-higher-derivative)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-higher derivative
```
:::
::::

We write $f''$ for $f^{(2)}$. For example, $f(t) := t^3$ has $f'(t) = 3t^2$, $f''(t) = 6t$, $f^{(3)}(t) = 6$ and $f^{(4)}(t) = 0$. In general, $n$ derivatives turn $t^n$ into the constant $n \cdot (n - 1) \cdots 1$, which has a name of its own.

(def-factorial)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-factorial
```
:::
::::

For example, $3! = ((1 \cdot 1) \cdot 2) \cdot 3 = 6$, and $n! \ge 1$ for every $n$, by induction.

(theorem-taylor)=
::::{prf:theorem} Taylor's theorem
:enumerated: false

Let $I$ be an {term}`interval` with more than one element, let $n$ be a {term}`natural number`, and let $f : I \to \mathbb R$ be $n + 1$ times differentiable ({term}`higher derivative`). For all $a, x \in I$ with $x \neq a$, some $\xi$ strictly between $a$ and $x$ has

$$f(x) = \sum_{k = 0}^{n} \frac{f^{(k)}(a)}{k!} (x - a)^k + \frac{f^{(n + 1)}(\xi)}{(n + 1)!} (x - a)^{n + 1}$$

({term}`factorial`, {term}`power`, {term}`finite sum`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $T(t) := \sum_{k = 0}^n \frac{f^{(k)}(a)}{k!} (t - a)^k$, and let $M$ be the real number with $f(x) = T(x) + M (x - a)^{n + 1}$. We show that $M = f^{(n + 1)}(\xi)/(n + 1)!$ for some $\xi$. Let

$$g(t) := f(t) - T(t) - M (t - a)^{n + 1} \qquad \text{for } t \in I,$$

so that $g(x) = 0$. By [Rules of differentiation](#theorem-differentiation-rules) and induction on $j$, the $j$-th derivative of $(t - a)^k$ is $\frac{k!}{(k - j)!}(t - a)^{k - j}$ for $j \le k$, and $0$ for $j > k$. So $T^{(j)}(a) = f^{(j)}(a)$ for $j \le n$, which gives $g^{(j)}(a) = 0$ for $j \le n$, and $g^{(n + 1)}(t) = f^{(n + 1)}(t) - (n + 1)! \, M$.

Let $\xi_0 := x$. For $j = 0, \ldots, n$ in turn, $g^{(j)}(a) = 0 = g^{(j)}(\xi_j)$, so the [Mean value theorem](#theorem-mean-value) for $g^{(j)}$ on the {term}`closed interval` between $a$ and $\xi_j$ gives $\xi_{j + 1}$ strictly between them with $g^{(j + 1)}(\xi_{j + 1}) = 0$. So $\xi := \xi_{n + 1}$ is strictly between $a$ and $x$ and has $0 = f^{(n + 1)}(\xi) - (n + 1)! \, M$.
:::
::::

For $n = 0$ this is the mean value theorem. For example, for $f(t) := \sqrt t$ on $(0, \infty)$, $a := 1$ and $n := 1$, $f'(1) = \tfrac12$ and $f''(t) = -\tfrac{1}{4 t \sqrt t}$, so $\sqrt{1.1}$ differs from $1 + \tfrac12 \cdot 0.1 = 1.05$ by at most $\tfrac18 \cdot 0.1^2 = 0.00125$.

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

For example, for $f(x) := x_1^2 + 3 x_1 x_2$ on $\mathbb R^2$, $\partial f / \partial x_1 (x) = 2 x_1 + 3 x_2$ and $\partial f / \partial x_2 (x) = 3 x_1$, by [Rules of differentiation](#theorem-differentiation-rules), so $\nabla f(x) = (2 x_1 + 3 x_2, 3 x_1)$. The gradient is $0$ exactly at $x = 0$. At a point where a function on an open set has a largest or least value, every partial derivative that exists is $0$, by [Fermat's theorem](#lemma-fermat). The [Linear algebra](#page-linear-algebra) chapter computes the gradient of every quadratic function, in [Minimizing a quadratic function](#theorem-quadratic-minimum).
