---
title: Probabilities
subtitle: The variance of a combination of independent random variables, from measures and integrals
label: page-probabilities
# subject: Probability theory
description: "Builds σ-algebras, measures, the integral of a nonnegative function, the mean, the variance, the covariance and independence from the interface, and proves that Var(aX + bY) = a² Var X + b² Var Y for independent square-integrable random variables X and Y."
---

:::{figure}
:label: figure-probabilities-dependency-graph

```{anywidget} ../../static/widgets/mermaid/mermaid.mjs
:css: ../../static/widgets/mermaid/mermaid.css
{ "src": "/data/math/probabilities.mmd", "label": "Dependency graph of the variance of a combination of independent random variables, through variance and covariance, independence, the mean, the integral of nonnegative functions, measurable functions, measures, σ-algebras and the extended nonnegative real numbers, down to the interface that either foundation proves: the real numbers as a complete ordered field, sets, disjoint unions, finite sums and the laws of logic" }
```

The variance of $a X + b Y$ for independent random variables $X$ and $Y$ with finite variance. The goal at the top follows from the variance of a linear combination and from the covariance of independent random variables, which is $0$. Below them are the variance and the covariance, independence, the mean, the integral of nonnegative functions, measurable functions, measures, σ-algebras, and the extended nonnegative real numbers $[0, \infty]$ in which measures and integrals take their values. Underneath is the [interface](#page-foundations), drawn whole, with its items as purple rounded boxes: the real numbers as a complete ordered field, sets, disjoint unions, finite sums and the laws of logic and equality. Either [foundation](#page-foundations) proves those items, so the chapter reads the same over both. Solid arrows go to the {term}`definitions <Intensional definition>` that a node's statement, definition or proof uses, and to the items that provide the objects it uses, such as $\mathbb R$; dashed arrows go to the lemmas, theorems and items that its proof uses. A node marked "(not expanded)" is a boundary: a fact that this chapter states without proof, and that the [Calculus](#page-calculus) chapter will prove. Its arrows go only to the definitions its statement uses. Drag to pan, pinch or hold Ctrl/⌘ and scroll to zoom, and press Fit to see the whole graph again.
:::

This chapter turns the diagram into prose, from the bottom up, starting from the [interface](#page-foundations). Each section below is one of the diagram's layers. Every definition is shown in a box with the dictionary icon, and every lemma and theorem is stated with its proof folded underneath: select **Proof** to open it. A proof uses exactly the results that its node in the diagram points to with dashed arrows. The interface is not repeated: a link such as [ℝ is an ordered field](#interface-real-ordered-field) leads to its item on the Foundations page.

The route is the one a textbook of measure-theoretic probability takes. Three facts are boundaries, stated with the definitions they use and not proved here: [sums, products and maxima of measurable functions are measurable](#lemma-measurable-function-arithmetic), [the integral of nonnegative functions is linear](#lemma-linearity-of-integral), and [the mean of a product of independent random variables is the product of their means](#lemma-mean-of-independent-product). Their proofs approximate functions by simple functions and pass to the limit with the monotone convergence theorem, which needs limits of sequences. The [Calculus](#page-calculus) chapter will build those limits from [ℝ is complete](#interface-real-completeness) and prove the three facts. Everything else is proved here from the interface.

Every integral in this chapter is taken with respect to a probability measure, which gives the whole set of outcomes the size $1$. That is all the goal needs, and it keeps the integral of a simple function a sum of real numbers. For a measure in general, a set may have size $\infty$, and the same definitions then need a multiplication on $[0, \infty]$, which this chapter does without.

## The extended nonnegative real numbers

A measure gives each set of a σ-algebra a size, and the integral gives each nonnegative function a size. Either size can be infinite, so both take values in $[0, \infty]$: the nonnegative real numbers, with one more element $\infty$ above all of them. We build $[0, \infty]$ from $\mathbb R$ with a [disjoint union](#interface-disjoint-unions), whose item also provides a set with exactly one element.

(def-nonnegative-real-number)=
::::{div}
% lean: NNReal
:::{admonition}
:class: dictionary
```{embed} #term-nonnegative real number
```
:::
::::

(def-extended-nonnegative-real-number)=
::::{div}
% lean: ENNReal
:::{admonition}
:class: dictionary
```{embed} #term-extended nonnegative real number
```
:::
::::

(def-extended-nonnegative-real-order)=
::::{div}
% lean: ENNReal.coe_le_coe, le_top
:::{admonition}
:class: dictionary
```{embed} #term-extended nonnegative real order
```
:::
::::

(def-extended-nonnegative-real-addition)=
::::{div}
% lean: ENNReal.coe_add, add_top, top_add
:::{admonition}
:class: dictionary
```{embed} #term-extended nonnegative real addition
```
:::
::::

The chapter needs no multiplication on $[0, \infty]$. It multiplies by real numbers only the sizes that a probability measure gives, and those sizes are real numbers by [Probabilities are at most one](#lemma-probability-at-most-one) below.

(lemma-extended-nonnegative-real-least-upper-bounds)=
::::{prf:lemma} Order and least upper bounds of [0, ∞]
:enumerated: false
% lean: isLUB_sSup

The relation $\le$ of the {term}`extended nonnegative real order` is a {term}`linear order` on $[0, \infty]$. Every {term}`subset` $S$ of $[0, \infty]$ has a {term}`least upper bound` for this order, written $\sup S$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Every element of $[0, \infty]$ is a nonnegative real number or $\infty$, by the definition of a {term}`disjoint union`. So we argue by cases on which elements are $\infty$, with [Excluded middle](#interface-excluded-middle).

*Linear order.* Let $x, y, z \in [0, \infty]$. When all three are real numbers, reflexivity, transitivity, antisymmetry and "$x \le y$ or $y \le x$" are those of the linear order of [ℝ is an ordered field](#interface-real-ordered-field). The other cases follow from two facts of the definition: $x \le \infty$ for every $x$, and $\infty \le y$ only for $y = \infty$. The first gives $\infty \le \infty$, gives $x \le z$ whenever $z = \infty$, and gives "$x \le y$ or $y \le x$" whenever $x$ or $y$ is $\infty$. If $x \le y$ and $y \le z$ with $z$ real, the second fact makes $y$ real, and then $x$ real, so transitivity holds in $\mathbb R$. If $x \le y$ and $y \le x$ with $x = \infty$ or $y = \infty$, the second fact makes both $\infty$, so antisymmetry holds.

*Least upper bounds.* Let $T$ be the set of the real numbers $r \ge 0$ with $r \in S$. One of three cases holds:
- $\infty \in S$, or $T$ is not {term}`bounded above` in $\mathbb R$. Then $\infty$ is the least upper bound of $S$. It is an {term}`upper bound`, since $x \le \infty$ for every $x$. And every upper bound $u$ of $S$ is $\infty$: if $\infty \in S$, then $\infty \le u$; and if $T$ is not bounded above, no real number is an upper bound of $T$, so none is one of $S$.
- $S$ has no element. Then $0$ is its least upper bound: every element of $[0, \infty]$ is an upper bound of $S$, and $0 \le u$ for every $u \in [0, \infty]$.
- Otherwise $\infty \notin S$, and $T$ is nonempty and bounded above in $\mathbb R$. By [ℝ is complete](#interface-real-completeness), $T$ has a least upper bound $t$ in $\mathbb R$, and $0 \le t$, because $T$ has an element $r$ with $0 \le r \le t$. Then $t$ is an upper bound of $S$. Every upper bound $u$ of $S$ is either $\infty$, so $t \le u$, or a real upper bound of $T$, so $t \le u$ again.

Two least upper bounds of $S$ are each $\le$ the other, so they are equal by antisymmetry, and $\sup S$ is well defined.
:::
::::

A family of nonnegative numbers can now be summed, even an infinite one: its sum is the least upper bound of its partial sums, which exists by [Order and least upper bounds of [0, ∞]](#lemma-extended-nonnegative-real-least-upper-bounds).

(def-infinite-sum-of-extended-nonnegative-reals)=
::::{div}
% lean: tsum, ENNReal.tsum_eq_iSup_nat
:::{admonition}
:class: dictionary
```{embed} #term-infinite sum of extended nonnegative reals
```
:::
::::

## Measures

A probability is a size given to a set of outcomes. A measure gives a size to each set of a σ-algebra, and adds the sizes of countably many disjoint sets. A σ-algebra contains the whole set and is closed under complements and countable unions, which are the operations that this additivity needs.

(def-sigma-algebra)=
::::{div}
% lean: MeasurableSpace
:::{admonition}
:class: dictionary
![](#term-sigma-algebra)
:::
::::

A σ-algebra $\mathcal F$ on $\Omega$ also contains the subset $\emptyset = \Omega \setminus \Omega$ of $\Omega$ with no elements, since $\Omega \in \mathcal F$.

(lemma-sigma-algebra-intersection)=
::::{prf:lemma} Intersections in a σ-algebra
:enumerated: false
% lean: MeasurableSet.inter

For a {term}`σ-algebra <Sigma-algebra>` $\mathcal F$ on a set $\Omega$ and $A, B \in \mathcal F$: $A \cap B \in \mathcal F$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $C_0 := \Omega \setminus A$ and $C_n := \Omega \setminus B$ for $n \ge 1$, a family defined by [Definition by cases](#interface-definition-by-cases). Each $C_n$ is in $\mathcal F$, so $U := \bigcup_{n \in \mathbb N} C_n$ and $\Omega \setminus U$ are in $\mathcal F$, by the definition of a {term}`σ-algebra <Sigma-algebra>`. For $\omega \in \Omega$: $\omega \in \Omega \setminus U$ exactly when $\omega \notin \Omega \setminus A$ and $\omega \notin \Omega \setminus B$, which holds exactly when $\omega \in A$ and $\omega \in B$, by [Excluded middle](#interface-excluded-middle). So $\Omega \setminus U$ and $A \cap B$ are subsets of $\Omega$ with the same elements, and they are equal by [Sets](#interface-sets).
:::
::::

(def-measurable-space)=
::::{div}
% lean: MeasurableSpace
:::{admonition}
:class: dictionary
```{embed} #term-measurable space
```
:::
::::

(def-measure)=
::::{div}
% lean: MeasureTheory.Measure, MeasureTheory.measure_empty, MeasureTheory.measure_iUnion, MeasureTheory.Measure.ofMeasurable
:::{admonition}
:class: dictionary
![](#term-measure)
:::
::::

(def-probability-measure)=
::::{div}
% lean: MeasureTheory.IsProbabilityMeasure
:::{admonition}
:class: dictionary
```{embed} #term-probability measure
```

In probability, $\Omega$ is the set of outcomes, the elements of $\mathcal F$ are the events, and $\mu(A)$ is the probability of the event $A$.
:::
::::

(lemma-probability-at-most-one)=
::::{prf:lemma} Probabilities are at most one
:enumerated: false
% lean: MeasureTheory.prob_le_one

For a {term}`probability measure` $\mu$ on a {term}`measurable space` $(\Omega, \mathcal F)$ and every $A \in \mathcal F$: $\mu(A) \le 1$. So $\mu(A)$ is a real number with $0 \le \mu(A) \le 1$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $A_0 := A$, $A_1 := \Omega \setminus A$, and $A_n := \emptyset$ for $n \ge 2$, a family defined by [Definition by cases](#interface-definition-by-cases). Each $A_n$ is in $\mathcal F$ ({term}`σ-algebra <Sigma-algebra>`). The family is a {term}`pairwise disjoint family`, since no element of $A$ is in $\Omega \setminus A$ and $\emptyset$ has no element. Its union is $\Omega$: every $\omega \in \Omega$ is in $A$ or in $\Omega \setminus A$, by [Excluded middle](#interface-excluded-middle), and subsets of $\Omega$ with the same elements are equal, by [Sets](#interface-sets). So the additivity of the {term}`measure` gives

$$1 = \mu(\Omega) = \sum_{n \in \mathbb N} \mu(A_n).$$

This {term}`infinite sum <Infinite sum of extended nonnegative reals>` is an upper bound of the partial sums, among them $s_2 = (0 + \mu(A)) + \mu(\Omega \setminus A)$. In $[0, \infty]$, $0 + x = x$ and $x \le x + y$ for all $x$ and $y$: if $x$ and $y$ are real, because $0 \le y$, and otherwise because $x + y = \infty$ ({term}`extended nonnegative real addition`). So $\mu(A) \le s_2 \le 1$, by the transitivity in [Order and least upper bounds of [0, ∞]](#lemma-extended-nonnegative-real-least-upper-bounds). Since $\infty \le 1$ is false, $\mu(A)$ is not $\infty$, so it is a real number $r$ with $0 \le r \le 1$.
:::
::::

## Measurable functions

For a random variable $X$, a function from the outcomes to $\mathbb R$, the outcomes $\omega$ with $X(\omega) \in A$ should form an event for each reasonable set $A$ of real numbers. The Borel sets below are those reasonable sets, and the measurable functions are the random variables.

(def-borel-set)=
::::{div}
% lean: borel, borel_eq_generateFrom_Iic, MeasurableSpace.generateFrom_le, MeasurableSpace.measurableSet_generateFrom
:::{admonition}
:class: dictionary
```{embed} #term-borel set
```

So the half-lines $\{x \in \mathbb R : x \le t\}$ are Borel sets, and so is every set that a σ-algebra on $\mathbb R$ must contain once it contains them.
:::
::::

(def-measurable-function)=
::::{div}
% lean: Measurable
:::{admonition}
:class: dictionary
```{embed} #term-measurable function
```

On a probability space, a measurable function is also called a random variable. The question "is $X$ in $A$?" has the answer *yes* exactly for the outcomes in $X^{-1}[A]$, which form an event.
:::
::::

(lemma-measurable-function-arithmetic)=
::::{prf:lemma} Sums, products and maxima of measurable functions
:enumerated: false
% lean: Measurable.add, Measurable.mul, Measurable.max, measurable_const

Let $(\Omega, \mathcal F)$ be a {term}`measurable space`, let $X, Y : \Omega \to \mathbb R$ be {term}`measurable functions <Measurable function>`, and let $c$ be a real number. The functions $X + Y$, $X \cdot Y$ and $\max(X, Y)$, which take at each $\omega \in \Omega$ the values $X(\omega) + Y(\omega)$, $X(\omega) \cdot Y(\omega)$ and $\max(X(\omega), Y(\omega))$ ({term}`maximum`), are measurable, and so is the constant function with value $c$. (Not expanded.)

:::{prf:proof}
:enumerated: false
:class: dropdown

The proof shows first that a function $X$ is measurable as soon as $\{\omega \in \Omega : X(\omega) \le t\} \in \mathcal F$ for every $t \in \mathbb R$. It then writes these sets for $X + Y$, $X \cdot Y$ and $\max(X, Y)$ as countable unions and intersections of such sets for $X$ and $Y$, through the rational numbers. It is not expanded here; the [Calculus](#page-calculus) chapter will prove it.
:::
::::

So $c X$, $-X = (-1) X$, $X^2 = X \cdot X$ and $|X| = \max(X, -X)$ are measurable too, as are the positive and negative parts defined below.

## The integral

The integral of a simple function is a finite sum: each of its values times the probability of the event where it takes that value. The integral of a nonnegative function $f$ is the least upper bound of the integrals of the simple functions below $f$.

(def-simple-function)=
::::{div}
% lean: MeasureTheory.SimpleFunc
:::{admonition}
:class: dictionary
```{embed} #term-simple function
```
:::
::::

(def-integral-of-simple-function)=
::::{div}
% lean: MeasureTheory.SimpleFunc.integral
:::{admonition}
:class: dictionary
```{embed} #term-integral of a simple function
```

The sum is over the finite set $\operatorname{ran} s$, in the commutative ring $\mathbb R$, as in the definition of a {term}`finite sum`. Each $\mu(s^{-1}[\{a\}])$ is a real number by [Probabilities are at most one](#lemma-probability-at-most-one).
:::
::::

(def-lebesgue-integral)=
::::{div}
% lean: MeasureTheory.lintegral, MeasureTheory.lintegral_eq_nnreal
:::{admonition}
:class: dictionary
```{embed} #term-lebesgue integral
```

The least upper bound exists by [Order and least upper bounds of [0, ∞]](#lemma-extended-nonnegative-real-least-upper-bounds). It can be $\infty$, when the integrals of the simple functions below $f$ are not bounded above, which is why the integral takes its values in $[0, \infty]$.
:::
::::

(lemma-integral-monotone)=
::::{prf:lemma} Monotonicity of the integral
:enumerated: false
% lean: MeasureTheory.lintegral_mono

Let $\mu$ be a {term}`probability measure` on a {term}`measurable space` $(\Omega, \mathcal F)$, and let $f, g : \Omega \to \mathbb R$ have $0 \le f(\omega) \le g(\omega)$ for every $\omega \in \Omega$. Then $\int f \, d\mu \le \int g \, d\mu$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $x$ be in the set whose least upper bound is $\int f \, d\mu$ ({term}`Lebesgue integral`): $x = \int s \, d\mu$ for a {term}`simple function` $s$ with $0 \le s(\omega) \le f(\omega)$ for every $\omega$. Then $s(\omega) \le g(\omega)$ for every $\omega$, by the transitivity of $\le$ in [ℝ is an ordered field](#interface-real-ordered-field). So $x$ is also in the set whose least upper bound is $\int g \, d\mu$, and $x \le \int g \, d\mu$. So $\int g \, d\mu$ is an upper bound of the first set, and $\int f \, d\mu$, its least upper bound, is $\le \int g \, d\mu$. The order is the linear order of [Order and least upper bounds of [0, ∞]](#lemma-extended-nonnegative-real-least-upper-bounds).
:::
::::

(lemma-linearity-of-integral)=
::::{prf:lemma} Linearity of the integral
:enumerated: false
% lean: MeasureTheory.lintegral_add_left, MeasureTheory.lintegral_const_mul, MeasureTheory.lintegral_const

Let $\mu$ be a {term}`probability measure` on a {term}`measurable space` $(\Omega, \mathcal F)$. Let $f, g : \Omega \to \mathbb R$ be {term}`measurable functions <Measurable function>` with $0 \le f(\omega)$ and $0 \le g(\omega)$ for every $\omega \in \Omega$, and with $\int f \, d\mu < \infty$ and $\int g \, d\mu < \infty$ ({term}`Lebesgue integral`). For real numbers $a, b \ge 0$, the function $a f + b g : \omega \mapsto a f(\omega) + b g(\omega)$ has a finite integral, and

$$\int (a f + b g) \, d\mu = a \int f \, d\mu + b \int g \, d\mu.$$

For every real number $c \ge 0$, the constant function with value $c$ has $\int c \, d\mu = c$. (Not expanded.)

:::{prf:proof}
:enumerated: false
:class: dropdown

The proof shows both statements first for simple functions, from the additivity of the {term}`measure` $\mu$. It then approximates $f$ and $g$ from below by simple functions and passes to the limit with the monotone convergence theorem, which needs limits of sequences. It is not expanded here; the [Calculus](#page-calculus) chapter will prove it.
:::
::::

## The mean

A real function can take negative values, so its integral can't be the least upper bound of the integrals of simple functions below it. Instead we split the function into its positive and negative parts, which are nonnegative, and subtract their integrals.

(def-positive-part)=
::::{div}
% lean: PosPart.posPart
:::{admonition}
:class: dictionary
```{embed} #term-positive part
```
:::
::::

(def-negative-part)=
::::{div}
% lean: NegPart.negPart
:::{admonition}
:class: dictionary
```{embed} #term-negative part
```
:::
::::

(def-integrable-function)=
::::{div}
% lean: MeasureTheory.Integrable, MeasureTheory.hasFiniteIntegral_iff_norm
:::{admonition}
:class: dictionary
```{embed} #term-integrable function
```
:::
::::

(lemma-positive-and-negative-parts)=
::::{prf:lemma} Positive and negative parts
:enumerated: false
% lean: MeasureTheory.Integrable.pos_part, MeasureTheory.Integrable.neg_part

Let $\mu$ be a {term}`probability measure` on a {term}`measurable space` $(\Omega, \mathcal F)$ and $X : \Omega \to \mathbb R$ a {term}`measurable function`. Then $X^+$ and $X^-$ ({term}`positive part`, {term}`negative part`) are measurable, and for every $\omega \in \Omega$:

$$X(\omega) = X^+(\omega) - X^-(\omega), \qquad 0 \le X^+(\omega) \le |X(\omega)|, \qquad 0 \le X^-(\omega) \le |X(\omega)|.$$

If $X$ is an {term}`integrable function`, then $\int X^+ \, d\mu$ and $\int X^- \, d\mu$ are real numbers.

:::{prf:proof}
:enumerated: false
:class: dropdown

$X^+ = \max(X, 0)$ and $X^- = \max((-1) \cdot X, 0)$ are built from $X$ and constant functions, so they are measurable by [Sums, products and maxima of measurable functions](#lemma-measurable-function-arithmetic).

Let $r := X(\omega)$. By [Excluded middle](#interface-excluded-middle), $0 \le r$ or $r < 0$. If $0 \le r$, then $\max(r, 0) = r$, $\max(-r, 0) = 0$ and $|r| = r$. If $r < 0$, then $\max(r, 0) = 0$, $\max(-r, 0) = -r$ and $|r| = -r$, with $0 < -r$. In both cases $r = \max(r, 0) - \max(-r, 0)$, and both parts lie between $0$ and $|r|$, by the laws of [ℝ is an ordered field](#interface-real-ordered-field).

If $X$ is integrable, then $\int X^+ \, d\mu \le \int |X| \, d\mu < \infty$ by [Monotonicity of the integral](#lemma-integral-monotone), and likewise for $X^-$. An element of $[0, \infty]$ below $\infty$ is not $\infty$, so it is a real number.
:::
::::

(def-mean)=
::::{div}
% lean: MeasureTheory.integral, MeasureTheory.integral_eq_lintegral_pos_part_sub_lintegral_neg_part
:::{admonition}
:class: dictionary
![](#term-mean)

Both integrals are real numbers by [Positive and negative parts](#lemma-positive-and-negative-parts), so $E_\mu X$ is their difference in $\mathbb R$. The mean is also called the expected value.
:::
::::

(lemma-linearity-of-mean)=
::::{prf:lemma} Linearity of the mean
:enumerated: false
% lean: MeasureTheory.integral_add, MeasureTheory.integral_const_mul, MeasureTheory.integral_const

Let $\mu$ be a {term}`probability measure` on a {term}`measurable space` $(\Omega, \mathcal F)$, let $X$ and $Y$ be {term}`integrable functions <Integrable function>`, and let $c$ be a real number. Then $X + Y$, $c X$ and the constant function with value $c$ are integrable, and

$$E_\mu(X + Y) = E_\mu X + E_\mu Y, \qquad E_\mu(c X) = c \, E_\mu X, \qquad E_\mu c = c$$

({term}`mean`).

:::{prf:proof}
:enumerated: false
:class: dropdown

All the functions below are measurable by [Sums, products and maxima of measurable functions](#lemma-measurable-function-arithmetic), and nonnegative where an integral of theirs is taken. We use the laws of [ℝ is an ordered field](#interface-real-ordered-field) at each $\omega$, and [Function extensionality](#interface-function-extensionality) to turn equations at each $\omega$ into equations between functions.

*Sums.* Let $Z := X + Y$. For real numbers $r$ and $s$, $|r + s| \le |r| + |s|$, because $r + s$ and $-(r + s)$ are both at most $|r| + |s|$. So $\int |Z| \, d\mu \le \int (|X| + |Y|) \, d\mu = \int |X| \, d\mu + \int |Y| \, d\mu < \infty$, by [Monotonicity of the integral](#lemma-integral-monotone) and [Linearity of the integral](#lemma-linearity-of-integral), and $Z$ is integrable. By [Positive and negative parts](#lemma-positive-and-negative-parts),

$$Z^+ - Z^- = Z = X + Y = X^+ - X^- + Y^+ - Y^-, \quad\text{so}\quad Z^+ + X^- + Y^- = Z^- + X^+ + Y^+.$$

The six functions are nonnegative and have finite integrals, by Positive and negative parts. Linearity of the integral, used twice on each side, gives $\int Z^+ + \int X^- + \int Y^- = \int Z^- + \int X^+ + \int Y^+$, an equation between real numbers. Rearranged, it says $E_\mu Z = E_\mu X + E_\mu Y$.

*Multiples.* $|c X| = |c| \cdot |X|$, so $\int |c X| \, d\mu = |c| \int |X| \, d\mu < \infty$ by Linearity of the integral, and $c X$ is integrable. By [Excluded middle](#interface-excluded-middle), $0 \le c$ or $c < 0$. If $0 \le c$, then $\max(c r, 0) = c \max(r, 0)$ for every real $r$, so $(c X)^+ = c X^+$ and $(c X)^- = c X^-$, and Linearity of the integral gives $E_\mu(c X) = c \int X^+ \, d\mu - c \int X^- \, d\mu = c \, E_\mu X$. If $c < 0$, then likewise $(c X)^+ = (-c) X^-$ and $(c X)^- = (-c) X^+$, so $E_\mu(c X) = (-c) \int X^- \, d\mu - (-c) \int X^+ \, d\mu = c \, E_\mu X$.

*Constants.* The constant function with value $c$ has $\int |c| \, d\mu = |c| < \infty$ by Linearity of the integral, so it is integrable. Its positive and negative parts are the constant functions with values $\max(c, 0)$ and $\max(-c, 0)$, so Linearity of the integral gives $E_\mu c = \max(c, 0) - \max(-c, 0)$, which is $c$ by Positive and negative parts.
:::
::::

The variance below is defined for the random variables whose square has a finite integral: the square-integrable ones.

(def-square-integrable-function)=
::::{div}
% lean: MeasureTheory.MemLp, MeasureTheory.memLp_two_iff_integrable_sq
:::{admonition}
:class: dictionary
```{embed} #term-square-integrable function
```
:::
::::

(lemma-square-integrable-functions-integrable)=
::::{prf:lemma} Square-integrable functions are integrable
:enumerated: false
% lean: MeasureTheory.MemLp.integrable, MeasureTheory.MemLp.integrable_mul

Let $\mu$ be a {term}`probability measure` on a {term}`measurable space` $(\Omega, \mathcal F)$, and let $X, Y \in L^2(\mu)$ ({term}`square-integrable functions <Square-integrable function>`). Then $X$ and $X \cdot Y$ are {term}`integrable functions <Integrable function>`.

:::{prf:proof}
:enumerated: false
:class: dropdown

$|X|$ and $X \cdot Y$ are measurable by [Sums, products and maxima of measurable functions](#lemma-measurable-function-arithmetic). Let $\omega \in \Omega$, $r := X(\omega)$ and $s := Y(\omega)$. Squares are nonnegative in an ordered field, and $|r|^2 = r^2$, so, by the laws of [ℝ is an ordered field](#interface-real-ordered-field),

$$0 \le (|r| - 1)^2 = r^2 - 2 |r| + 1, \qquad 0 \le (|r| - |s|)^2 = r^2 - 2 |r s| + s^2.$$

So $|r| \le \tfrac12 \cdot 1 + \tfrac12 r^2$ and $|r s| \le \tfrac12 r^2 + \tfrac12 s^2$. By [Monotonicity of the integral](#lemma-integral-monotone) and [Linearity of the integral](#lemma-linearity-of-integral), which gives $\int 1 \, d\mu = 1$,

$$\int |X| \, d\mu \le \tfrac12 + \tfrac12 \int X^2 \, d\mu < \infty, \qquad \int |X Y| \, d\mu \le \tfrac12 \int X^2 \, d\mu + \tfrac12 \int Y^2 \, d\mu < \infty.$$
:::
::::

(lemma-square-integrable-linear-combinations)=
::::{prf:lemma} Linear combinations of square-integrable functions
:enumerated: false
% lean: MeasureTheory.MemLp.add, MeasureTheory.MemLp.const_mul, MeasureTheory.memLp_const

Let $\mu$ be a {term}`probability measure` on a {term}`measurable space` $(\Omega, \mathcal F)$, let $X, Y \in L^2(\mu)$ ({term}`square-integrable functions <Square-integrable function>`), and let $a$, $b$ and $c$ be real numbers. Then the function $a X + b Y + c : \omega \mapsto a X(\omega) + b Y(\omega) + c$ is in $L^2(\mu)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $Z := a X + b Y + c$, which is measurable by [Sums, products and maxima of measurable functions](#lemma-measurable-function-arithmetic). For real numbers $u$, $v$ and $w$, by the laws of [ℝ is an ordered field](#interface-real-ordered-field),

$$3 (u^2 + v^2 + w^2) - (u + v + w)^2 = (u - v)^2 + (v - w)^2 + (w - u)^2 \ge 0.$$

With $u := a X(\omega)$, $v := b Y(\omega)$ and $w := c$, this gives $Z(\omega)^2 \le 3 a^2 X(\omega)^2 + 3 b^2 Y(\omega)^2 + 3 c^2$ for every $\omega$. So, by [Monotonicity of the integral](#lemma-integral-monotone) and [Linearity of the integral](#lemma-linearity-of-integral), used twice,

$$\int Z^2 \, d\mu \le 3 a^2 \int X^2 \, d\mu + 3 b^2 \int Y^2 \, d\mu + 3 c^2 < \infty.$$
:::
::::

## Independence

Independence of two random variables says that every event about one of them is independent of every event about the other: the probability that both events happen is the product of their probabilities.

(def-independent-functions)=
::::{div}
% lean: ProbabilityTheory.IndepFun, ProbabilityTheory.indepFun_iff_measure_inter_preimage_eq_mul
:::{admonition}
:class: dictionary
```{embed} #term-independent functions
```

The set $X^{-1}[A] \cap Y^{-1}[B]$ is in $\mathcal F$ by [Intersections in a σ-algebra](#lemma-sigma-algebra-intersection), and the three probabilities are real numbers by [Probabilities are at most one](#lemma-probability-at-most-one), so the product is taken in $\mathbb R$.
:::
::::

(lemma-mean-of-independent-product)=
::::{prf:lemma} Mean of a product of independent functions
:enumerated: false
% lean: ProbabilityTheory.IndepFun.integrable_mul, ProbabilityTheory.IndepFun.integral_mul_eq_mul_integral

Let $\mu$ be a {term}`probability measure` on a {term}`measurable space` $(\Omega, \mathcal F)$. If $X$ and $Y$ are {term}`integrable <Integrable function>` and {term}`independent <Independent functions>`, then $X \cdot Y$ is integrable and $E_\mu(X Y) = E_\mu X \cdot E_\mu Y$ ({term}`mean`). (Not expanded.)

:::{prf:proof}
:enumerated: false
:class: dropdown

The proof checks the equation first for simple functions, where it follows from independence for the Borel sets $\{a\}$ and $\{b\}$ of single values. It then extends it to nonnegative functions by approximation from below and the monotone convergence theorem, and to integrable functions through their positive and negative parts. It is not expanded here; the [Calculus](#page-calculus) chapter will prove it.
:::
::::

## Variance and covariance

The variance measures how far a random variable spreads around its mean, by the integral of its squared distance to the mean. The covariance measures how two random variables vary together, by the mean of the product of their distances to their means.

(def-variance)=
::::{div}
% lean: ProbabilityTheory.variance, ProbabilityTheory.evariance, ProbabilityTheory.ofReal_variance
:::{admonition}
:class: dictionary
![](#term-variance)

$X$ is integrable by [Square-integrable functions are integrable](#lemma-square-integrable-functions-integrable), so its mean $E_\mu X$ exists. [Variance as a mean](#lemma-variance-as-mean) below shows that $\operatorname{Var}_\mu(X)$ is a real number.
:::
::::

(def-covariance)=
::::{div}
% lean: ProbabilityTheory.covariance
:::{admonition}
:class: dictionary
![](#term-covariance)

The means exist because $X$, $Y$ and the product are integrable: $X - E_\mu X$ and $Y - E_\mu Y$ are in $L^2(\mu)$ by [Linear combinations of square-integrable functions](#lemma-square-integrable-linear-combinations), so their product is integrable by [Square-integrable functions are integrable](#lemma-square-integrable-functions-integrable).
:::
::::

(lemma-variance-as-mean)=
::::{prf:lemma} Variance as a mean
:enumerated: false
% lean: ProbabilityTheory.variance_eq_integral

Let $\mu$ be a {term}`probability measure` and $X \in L^2(\mu)$ ({term}`square-integrable function`). Then the function $(X - E_\mu X)^2$ is {term}`integrable <Integrable function>`, $\operatorname{Var}_\mu(X)$ ({term}`variance`) is a real number, and

$$\operatorname{Var}_\mu(X) = E_\mu\big[(X - E_\mu X)^2\big].$$

:::{prf:proof}
:enumerated: false
:class: dropdown

$X$ is integrable by [Square-integrable functions are integrable](#lemma-square-integrable-functions-integrable); let $m := E_\mu X$ ({term}`mean`). The function $X - m$ is in $L^2(\mu)$ by [Linear combinations of square-integrable functions](#lemma-square-integrable-linear-combinations), so $f := (X - m)^2$, which is measurable by [Sums, products and maxima of measurable functions](#lemma-measurable-function-arithmetic), has $\int |f| \, d\mu = \int f \, d\mu < \infty$. So $f$ is integrable, and $\operatorname{Var}_\mu(X) = \int f \, d\mu$ is a real number. Since $0 \le f(\omega)$ for every $\omega$, $f^+ = f$ and $f^- = 0$, and the integral of the constant function $0$ is $0$ by [Linearity of the integral](#lemma-linearity-of-integral). So $E_\mu f = \int f \, d\mu - 0 = \operatorname{Var}_\mu(X)$.
:::
::::

(lemma-covariance-as-difference-of-means)=
::::{prf:lemma} Covariance as a difference of means
:enumerated: false
% lean: ProbabilityTheory.covariance_eq_sub

Let $\mu$ be a {term}`probability measure` and $X, Y \in L^2(\mu)$ ({term}`square-integrable functions <Square-integrable function>`). Then

$$\operatorname{Cov}_\mu(X, Y) = E_\mu(X Y) - E_\mu X \cdot E_\mu Y$$

({term}`covariance`, {term}`mean`).

:::{prf:proof}
:enumerated: false
:class: dropdown

$X$, $Y$ and $X Y$ are integrable by [Square-integrable functions are integrable](#lemma-square-integrable-functions-integrable). Let $m := E_\mu X$ and $n := E_\mu Y$. At each $\omega$, by the laws of [ℝ is an ordered field](#interface-real-ordered-field),

$$(X(\omega) - m)(Y(\omega) - n) = X(\omega) Y(\omega) + (-n) X(\omega) + (-m) Y(\omega) + m n,$$

so the two functions are equal by [Function extensionality](#interface-function-extensionality). [Linearity of the mean](#lemma-linearity-of-mean) gives

$$\operatorname{Cov}_\mu(X, Y) = E_\mu(X Y) - n m - m n + m n = E_\mu(X Y) - m n.$$
:::
::::

(lemma-independent-functions-uncorrelated)=
::::{prf:lemma} Independent functions are uncorrelated
:enumerated: false
% lean: ProbabilityTheory.IndepFun.covariance_eq_zero

Let $\mu$ be a {term}`probability measure`. If $X, Y \in L^2(\mu)$ ({term}`square-integrable functions <Square-integrable function>`) are {term}`independent <Independent functions>`, then $\operatorname{Cov}_\mu(X, Y) = 0$ ({term}`covariance`).

:::{prf:proof}
:enumerated: false
:class: dropdown

$X$ and $Y$ are integrable by [Square-integrable functions are integrable](#lemma-square-integrable-functions-integrable), so [Mean of a product of independent functions](#lemma-mean-of-independent-product) gives $E_\mu(X Y) = E_\mu X \cdot E_\mu Y$. By [Covariance as a difference of means](#lemma-covariance-as-difference-of-means), $\operatorname{Cov}_\mu(X, Y) = E_\mu(X Y) - E_\mu X \cdot E_\mu Y = 0$, by the laws of [ℝ is an ordered field](#interface-real-ordered-field).
:::
::::

(lemma-variance-of-linear-combination)=
::::{prf:lemma} Variance of a linear combination
:enumerated: false
% lean: ProbabilityTheory.variance_add, ProbabilityTheory.variance_const_mul, ProbabilityTheory.covariance_const_mul_left, ProbabilityTheory.covariance_const_mul_right

Let $\mu$ be a {term}`probability measure`, let $X, Y \in L^2(\mu)$ ({term}`square-integrable functions <Square-integrable function>`), and let $a$ and $b$ be real numbers. Then

$$\operatorname{Var}_\mu(a X + b Y) = a^2 \operatorname{Var}_\mu(X) + 2 a b \operatorname{Cov}_\mu(X, Y) + b^2 \operatorname{Var}_\mu(Y)$$

({term}`variance`, {term}`covariance`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $Z := a X + b Y$, which is in $L^2(\mu)$ by [Linear combinations of square-integrable functions](#lemma-square-integrable-linear-combinations). Let $m := E_\mu X$ and $n := E_\mu Y$ ({term}`mean`), which exist by [Square-integrable functions are integrable](#lemma-square-integrable-functions-integrable). [Linearity of the mean](#lemma-linearity-of-mean) gives $E_\mu Z = a m + b n$. With $X' := X - m$ and $Y' := Y - n$, the laws of [ℝ is an ordered field](#interface-real-ordered-field) give, at each $\omega$,

$$\big(Z(\omega) - E_\mu Z\big)^2 = \big(a X'(\omega) + b Y'(\omega)\big)^2 = a^2 X'(\omega)^2 + 2 a b \, X'(\omega) Y'(\omega) + b^2 Y'(\omega)^2,$$

so the functions on both sides are equal by [Function extensionality](#interface-function-extensionality). By [Variance as a mean](#lemma-variance-as-mean), applied to $Z$, to $X$ and to $Y$, the functions $X'^2$ and $Y'^2$ are integrable and

$$\operatorname{Var}_\mu(Z) = E_\mu\big[a^2 X'^2 + 2 a b \, X' Y' + b^2 Y'^2\big].$$

$X' Y'$ is integrable by Square-integrable functions are integrable, since $X'$ and $Y'$ are in $L^2(\mu)$ by Linear combinations of square-integrable functions. So Linearity of the mean splits the mean into $a^2 E_\mu[X'^2] + 2 a b \, E_\mu[X' Y'] + b^2 E_\mu[Y'^2]$. Variance as a mean turns the first and last means into $\operatorname{Var}_\mu(X)$ and $\operatorname{Var}_\mu(Y)$, and the middle one is $\operatorname{Cov}_\mu(X, Y)$ by definition.
:::
::::

## The goal

(theorem-variance-of-combination)=
::::{prf:theorem} Variance of a combination of independent random variables
:enumerated: false
% lean: ProbabilityTheory.IndepFun.variance_add, ProbabilityTheory.variance_const_mul, ProbabilityTheory.IndepFun.comp

Let $\mu$ be a {term}`probability measure` on a {term}`measurable space` $(\Omega, \mathcal F)$, and let $X, Y \in L^2(\mu)$ ({term}`square-integrable functions <Square-integrable function>`) be {term}`independent <Independent functions>`. For all real numbers $a$ and $b$:

$$\operatorname{Var}_\mu(a X + b Y) = a^2 \operatorname{Var}_\mu(X) + b^2 \operatorname{Var}_\mu(Y)$$

({term}`variance`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By [Variance of a linear combination](#lemma-variance-of-linear-combination),

$$\operatorname{Var}_\mu(a X + b Y) = a^2 \operatorname{Var}_\mu(X) + 2 a b \operatorname{Cov}_\mu(X, Y) + b^2 \operatorname{Var}_\mu(Y),$$

and $\operatorname{Cov}_\mu(X, Y) = 0$ by [Independent functions are uncorrelated](#lemma-independent-functions-uncorrelated). So the middle term is $2 a b \cdot 0 = 0$, by the laws of [ℝ is an ordered field](#interface-real-ordered-field).
:::
::::
