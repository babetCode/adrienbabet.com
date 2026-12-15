---
title: "Bézout's identity"
source: https://en.wikipedia.org/wiki/B%C3%A9zout%27s_identity
revision: 1381736260
permalink: https://en.wikipedia.org/w/index.php?oldid=1381736260
last_modified: 2026-10-24T13:01:14Z
license: CC BY-SA 4.0 (Wikipedia contributors)
---

In [mathematics](https://en.wikipedia.org/wiki/Mathematics), **Bézout's identity** (also called **Bézout's lemma**), named after [Étienne Bézout](https://en.wikipedia.org/wiki/Étienne_Bézout) who proved it for polynomials, is a [theorem](Theorem.md) which relates two arbitrary [integers](https://en.wikipedia.org/wiki/Integers) with their [greatest common divisor](Greatest_common_divisor.md). The theorem's statement is as follows:

**Bézout's identity**—Let *a* and *b* be integers with greatest common divisor *d*. Then there exist integers *x* and *y* such that *ax* + *by* = *d*. Moreover, the integers of the form *az* + *bt* are exactly the multiples of *d*.

(The greatest common divisor of 0 and 0 is taken to be 0.) The integers *x* and *y* are called **Bézout coefficients** for (*a*, *b*); they are not unique. The [extended Euclidean algorithm](https://en.wikipedia.org/wiki/Extended_Euclidean_algorithm) can be used to compute a minimal pair of Bézout coefficients, meaning they satisfy $|x|\leq |b/d|$ and $|y|<|a/d|$; equality occurs only if one of *a* and *b* is a multiple of the other, and otherwise there exist exactly two minimal pairs.

As an example, the greatest common divisor of $a=15$ and $b=69$ is $d=3$, which can be written as the linear combination $ax+by = 15(-9)+69(2) = 3$ with Bézout coefficients $(x,y)=(-9,2)$, which are minimal since $9<69/3=23$ and $2 < 15/3=5$. The other minimal Bézout coefficients are $(x,y)=(-9+23, 2-5)=(14, -3)$.

Many other theorems in [elementary number theory](https://en.wikipedia.org/wiki/Elementary_number_theory), such as [Euclid's lemma](https://en.wikipedia.org/wiki/Euclid's_lemma) or the [Chinese remainder theorem](https://en.wikipedia.org/wiki/Chinese_remainder_theorem), can be formally deduced from Bézout's identity.

A [Bézout domain](https://en.wikipedia.org/wiki/Bézout_domain) is an [integral domain](https://en.wikipedia.org/wiki/Integral_domain) in which Bézout's identity holds. In particular, Bézout's identity holds in [principal ideal domains](https://en.wikipedia.org/wiki/Principal_ideal_domain). Every theorem that results from Bézout's identity is thus true in all principal ideal domains.

## Structure of solutions

If *a* and *b* are not both zero and one pair of Bézout coefficients (*x*, *y*) has been computed (for example, using the [extended Euclidean algorithm](https://en.wikipedia.org/wiki/Extended_Euclidean_algorithm)), all pairs can be represented in the form $$\left(x-k\frac{b}{d},\ y+k\frac{a}{d}\right),$$ where *k* is an arbitrary integer, *d* is the greatest common divisor of *a* and *b*, and the fractions simplify to integers.

If a and b are both nonzero and none of them divides the other, then exactly two of the pairs of Bézout coefficients satisfy $$|x| < \left |\frac{b}{d}\right |\quad \text{and}\quad |y| < \left |\frac{a}{d}\right |.$$ If a and b are both positive, one has $x>0$ and $y<0$ for one of these pairs, and $x<0$ and $y>0$ for the other. If *a* \> 0 is a divisor of b (including the case $b=0$), then one pair of Bézout coefficients is (1, 0).

This relies on a property of [Euclidean division](Euclidean_division.md): given two non-zero integers *c* and *d*, if d does not divide c, there is exactly one pair (*q*, *r*) such that *c* = *dq* + *r* and 0 \< *r* \< \|*d*\|, and another one such that *c* = *dq* + *r* and −\|*d*\| \< *r* \< 0.

The two pairs of minimal Bézout coefficients are obtained from the given one (*x*, *y*) by choosing for k in the above formula either of the two integers nearest to ⁠*x*/*b*/*d*⁠.

The extended Euclidean algorithm always produces one of these two minimal pairs.

### Example

Let *a* = 12 and *b* = 42, then gcd (12, 42) = 6. Then the following Bézout's identities are displayed with the Bézout coefficients written in red for the minimal pairs and in blue for the other ones.

$$\begin{align}
\vdots \\
12 &\times ({\color{blue}{-10}}) & + \;\; 42  &\times \color{blue}{3} &= 6 \\
12 &\times ({\color{red}{-3}}) & + \;\;42  &\times \color{red}{1} &= 6 \\
12 &\times \color{red}{4}  & + \;\;42  &\times({\color{red}{-1}}) &= 6 \\
12 &\times \color{blue}{11} & + \;\;42  &\times ({\color{blue}{-3}}) &= 6 \\
12 &\times \color{blue}{18} & + \;\;42  &\times ({\color{blue}{-5}}) &= 6 \\
\vdots
\end{align}$$

If (*x*, *y*) = (18, −5) is the original pair of Bézout coefficients, then ⁠18/42/6⁠ ∈ \[2, 3\] yields the minimal pairs via *k* = 2, respectively *k* = 3; that is, (18 − 2 ⋅ 7, −5 + 2 ⋅ 2) = (4, −1), and (18 − 3 ⋅ 7, −5 + 3 ⋅ 2) = (−3, 1).

## Existence proof

Given any nonzero integers a and b, let *S* = {*ax* + *by* \| *x*, *y* ∈ **Z** and *ax* + *by* \> 0}. The set S is nonempty since it contains either a or –*a* (with *x* = ±1 and *y* = 0). Since S is a nonempty set of positive integers, it has a minimum element *d* = *as* + *bt*, by the [well-ordering principle](Well-ordering_principle.md). To prove that d is the greatest common divisor of a and b, it must be proven that d is a common divisor of a and b, and that for any other common divisor c, one has *c* ≤ *d*.

The [Euclidean division](Euclidean_division.md) of a by d may be written as $$a=dq+r\quad\text{with}\quad 0\le r<d.$$ The remainder r is in *S* ∪ {0}, because $$\begin{align}
r  & = a - qd \\
& = a - q(as+bt)\\
& = a(1-qs) - bqt.
\end{align}$$ Thus r is of the form *ax* + *by*, and hence *r* ∈ *S* ∪ {0}. However, 0 ≤ *r* \< *d*, and d is the smallest positive integer in S: the remainder r can therefore not be in S, making r necessarily 0. This implies that d is a divisor of a. Similarly d is also a divisor of b, and therefore d is a common divisor of a and b.

Now, let c be any common divisor of a and b; that is, there exist u and v such that *a* = *cu* and *b* = *cv*. One has thus $$\begin{align}
d&=as + bt\\
& =cus+cvt\\
&=c(us+vt).
\end{align}$$ That is, c is a divisor of d. Since *d* \> 0, this implies *c* ≤ *d*.

## Corollaries

### Writing any integer as a linear combination

An immediate [corollary](https://en.wikipedia.org/wiki/Corollary) of Bézout's identity is that *any* integer n can be written as a [linear combination](Linear_combination.md) of *any* two [coprime](https://en.wikipedia.org/wiki/Coprime_integers) integers.[\[1\]](#cite_note-1) Indeed, if a and b are coprime, then Bézout's identity guarantees the existence of integers x and y such that *ax* + *by* = 1. Multiplying both sides by n gives $a(xn)+b(yn) = n$.

## Generalizations

### For three or more integers

Bézout's identity can be extended to more than two integers: if $$\gcd(a_1, a_2, \ldots, a_n) = d$$ then there are integers $x_1, x_2, \ldots, x_n$ such that $$d = a_1 x_1 + a_2 x_2 + \cdots + a_n x_n$$ has the following properties:

- *d* is the smallest positive integer of this form
- every number of this form is a multiple of *d*

### For polynomials

Bézout's identity does not always hold for polynomials with coefficients in a ring. For example, when working in the [polynomial ring](https://en.wikipedia.org/wiki/Polynomial_ring) with integer coefficients: the greatest common divisor of 2*x* and *x*<sup>2</sup> is *x*, but there are no integer-coefficient polynomials $p(x)$ and $q(x)$ satisfying $2xp(x)+x^2q(x)=x$.

However, Bézout's identity works for [univariate polynomials](https://en.wikipedia.org/wiki/Univariate_polynomial) with coefficients in a [field](https://en.wikipedia.org/wiki/Field_(mathematics)), exactly as for the original case of integers. In particular the Bézout's coefficients and the greatest common divisor may be computed with the [extended Euclidean algorithm](https://en.wikipedia.org/wiki/Extended_Euclidean_algorithm).

As the common [roots](https://en.wikipedia.org/wiki/Root_of_a_polynomial) of two polynomials are the roots of their greatest common divisor, Bézout's identity and the [fundamental theorem of algebra](https://en.wikipedia.org/wiki/Fundamental_theorem_of_algebra) imply the following result:

For univariate polynomials $a(x)$ and $b(x)$ with coefficients in a field, there exist polynomials $p(x)$ and $q(x)$ such that $a(x)p(x)+b(x)q(x)=1$ if and only if $a(x)$ and $b(x)$ have no common root in any [algebraically closed field](https://en.wikipedia.org/wiki/Algebraically_closed_field) (commonly the field of [complex numbers](https://en.wikipedia.org/wiki/Complex_number)).

The generalization of this result to any number of polynomials and indeterminates is [Hilbert's Nullstellensatz](https://en.wikipedia.org/wiki/Hilbert's_Nullstellensatz).

### For principal ideal domains

As noted in the introduction, Bézout's identity works not only in the [ring](https://en.wikipedia.org/wiki/Ring_(algebra)) of integers, but also in any other [principal ideal domain](https://en.wikipedia.org/wiki/Principal_ideal_domain) (PID). That is, if *R* is a PID, and a and b are elements of *R*, and d is a greatest common divisor of a and b, then there are elements *x* and *y* in *R* such that *ax* + *by* = *d*. The reason is that the [ideal](https://en.wikipedia.org/wiki/Ideal_(ring_theory)) *Ra* + *Rb* is principal and equal to *Rd*.

An integral domain in which Bézout's identity holds is called a [Bézout domain](https://en.wikipedia.org/wiki/Bézout_domain).

## History and attribution

The French mathematician [Étienne Bézout](https://en.wikipedia.org/wiki/Étienne_Bézout) (1730–1783) proved this identity for polynomials.[\[2\]](#cite_note-2) The statement for integers can be found already in the work of an earlier French mathematician, [Claude Gaspard Bachet de Méziriac](https://en.wikipedia.org/wiki/Claude_Gaspard_Bachet_de_Méziriac) (1581–1638).[\[3\]](#cite_note-3)[\[4\]](#cite_note-4)[\[5\]](#cite_note-5) [Andrew Granville](https://en.wikipedia.org/wiki/Andrew_Granville) traced the association of Bézout's name with the identity to [Bourbaki](https://en.wikipedia.org/wiki/Nicolas_Bourbaki), arguing that it is a misattribution since the identity is implicit in [Euclid's *Elements*](https://en.wikipedia.org/wiki/Euclid's_Elements).[\[6\]](#cite_note-6)

## Applications

Bézout's identity strictly determines exactly which [water pouring puzzles](https://en.wikipedia.org/wiki/Water_pouring_puzzles) are solvable.

## See also

- [AF+BG theorem](https://en.wikipedia.org/wiki/AF+BG_theorem) – About algebraic curves passing through all intersection points of two other curves, an analogue of Bézout's identity for homogeneous polynomials in three indeterminates
- [Diophantine equation](https://en.wikipedia.org/wiki/Diophantine_equation) – Polynomial equation whose integer solutions are sought
- [Euclid's lemma](https://en.wikipedia.org/wiki/Euclid's_lemma) – On prime factors of integer products
- [Fundamental theorem of arithmetic](https://en.wikipedia.org/wiki/Fundamental_theorem_of_arithmetic) – Integers have unique prime factorizations

## References

1.  <span id="cite_note-1">[↑](#cite_ref-1) Bressoud, David (2022-02-01). ["My Mathematical Journey: The Stamp Problem"](https://maa.org/math-values/my-mathematical-journey-the-stamp-problem/#:~:text=if%20a%20and%20b%20are%20relatively%20prime%2C%20then%20every%20integer%20is%20a%20linear%20combination%20of%20a%20and%20b.). *[Mathematical Association of America](https://en.wikipedia.org/wiki/Mathematical_Association_of_America)*. [Archived](https://web.archive.org/web/20260125061928/https://maa.org/math-values/my-mathematical-journey-the-stamp-problem/) from the original on 2026-01-25. Retrieved 2026-03-09.</span>
2.  <span id="cite_note-2">[↑](#cite_ref-2) [Bézout, É.](https://en.wikipedia.org/wiki/Étienne_Bézout) (1779). [*Théorie générale des équations algébriques*](https://archive.org/details/bub_gb_RDEVAAAAQAAJ). Paris, France: Ph.-D. Pierres.</span>
3.  <span id="cite_note-3">[↑](#cite_ref-3) [Tignol, Jean-Pierre](https://en.wikipedia.org/wiki/Jean-Pierre_Tignol) (2001). *Galois' Theory of Algebraic Equations*. Singapore: World Scientific. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [981-02-4541-6](https://en.wikipedia.org/wiki/Special:BookSources/981-02-4541-6).</span>
4.  <span id="cite_note-4">[↑](#cite_ref-4) Claude Gaspard Bachet (sieur de Méziriac) (1624). [*Problèmes plaisants & délectables qui se font par les nombres*](http://www.bsb-muenchen-digital.de/~web/web1008/bsb10081407/images/index.html?digID=bsb10081407&pimage=38&v=100&nav=0&l=de) (2nd ed.). Lyon, France: Pierre Rigaud & Associates. pp. 18–33. On these pages, Bachet proves (without equations) "Proposition XVIII. Deux nombres premiers entre eux estant donnez, treuver le moindre multiple de chascun d’iceux, surpassant de l'unité un multiple de l'autre." (Given two numbers \[which are\] relatively prime, find the lowest multiple of each of them \[such that\] one multiple exceeds the other by unity (1).) This problem (namely, *ax* − *by* = 1) is a special case of Bézout's equation and was used by Bachet to solve the problems appearing on pages 199 ff.</span>
5.  <span id="cite_note-5">[↑](#cite_ref-5) See also: Maarten Bullynck (February 2009). ["Modular arithmetic before C.F. Gauss: Systematizations and discussions on remainder problems in 18th-century Germany"](http://hal.inria.fr/docs/00/66/32/92/PDF/Gauss_Modular_Oct2008.pdf) (PDF). *Historia Mathematica*. **36** (1): 48–72. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1016/j.hm.2008.08.009](https://doi.org/10.1016%2Fj.hm.2008.08.009). [Archived](https://ghostarchive.org/archive/20221009/http://hal.inria.fr/docs/00/66/32/92/PDF/Gauss_Modular_Oct2008.pdf) (PDF) from the original on 2022-10-09.</span>
6.  <span id="cite_note-6">[↑](#cite_ref-6) Granville, Andrew (2024). "It is not "Bézout's identity"". [arXiv](https://en.wikipedia.org/wiki/ArXiv_(identifier)):[2406.15642](https://arxiv.org/abs/2406.15642) \[[math.HO](https://arxiv.org/archive/math.HO)\].</span>

## External links

- [Online calculator](http://wims.unice.fr/wims/wims.cgi?module=tool/arithmetic/bezout.en) for Bézout's identity
- <span id="Reference-Mathworld-Bézout's_Identity"></span>[Weisstein, Eric W.](https://en.wikipedia.org/wiki/Eric_W._Weisstein) ["Bézout's Identity"](https://mathworld.wolfram.com/BezoutsIdentity.html). *[MathWorld](https://en.wikipedia.org/wiki/MathWorld)*.
