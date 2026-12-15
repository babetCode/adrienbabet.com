---
title: "Greatest common divisor"
source: https://en.wikipedia.org/wiki/Greatest_common_divisor
revision: 1385849715
permalink: https://en.wikipedia.org/w/index.php?oldid=1385849715
last_modified: 2026-11-15T15:20:31Z
license: CC BY-SA 4.0 (Wikipedia contributors)
---

In [mathematics](https://en.wikipedia.org/wiki/Mathematics), the **greatest common divisor** (**GCD**), also known as **greatest common factor (GCF)**, of two or more [integers](Integer.md), which are not all zero, is the largest positive integer that [divides](https://en.wikipedia.org/wiki/Divides) each of the integers. For two integers *x*, *y*, the greatest common divisor of *x* and *y* is denoted $\gcd (x,y)$. For example, the GCD of 8 and 12 is 4, that is, gcd(8, 12) = 4.[\[1\]](#cite_note-Long_1972_33-1)[\[2\]](#cite_note-Pettofrezzo_1970_34-2)

In the name "greatest common divisor", the adjective "greatest" may be replaced by "highest", and the word "divisor" may be replaced by "factor", so that other names include **highest common factor (HCF)**, etc.[\[3\]](#cite_note-3)[\[4\]](#cite_note-4)[\[5\]](#cite_note-Hardy&Wright_1979_20-5)[\[6\]](#cite_note-6) Historically, other names for the same concept have included **greatest common measure**.[\[7\]](#cite_note-7)

This notion can be extended to polynomials (see *[Polynomial greatest common divisor](https://en.wikipedia.org/wiki/Polynomial_greatest_common_divisor)*) and other [commutative rings](https://en.wikipedia.org/wiki/Commutative_ring) (see *[§ In commutative rings](#In_commutative_rings)* below).

## Overview

### Definition

The *greatest common divisor* (GCD) of [integers](Integer.md) a and b, at least one of which is nonzero, is the greatest [positive integer](https://en.wikipedia.org/wiki/Positive_integer) d such that d is a [divisor](Divisor.md) of both a and b; that is, there are integers e and f such that *a* = *de* and *b* = *df*, and d is the largest such integer. The GCD of a and b is generally denoted gcd(*a*, *b*).[\[8\]](#cite_note-8)

When one of *a* and *b* is zero, the GCD is the absolute value of the nonzero integer: gcd(*a*, 0) = gcd(0, *a*) = \|*a*\|. This case is important as the terminating step of the [Euclidean algorithm](#Euclidean_algorithm).

The above definition is unsuitable for defining gcd(0, 0), since there is no greatest integer *n* such that 0 × *n* = 0. However, zero is its own greatest divisor if *greatest* is understood in the context of the divisibility relation, so gcd(0, 0) is commonly defined as 0. This preserves the usual identities for GCD, and in particular [Bézout's identity](https://en.wikipedia.org/wiki/Bézout's_identity), namely that gcd(*a*, *b*) [generates](https://en.wikipedia.org/wiki/Generating_set_of_an_ideal) the same [ideal](https://en.wikipedia.org/wiki/Ideal_(ring_theory)) as {*a*, *b*}.[\[9\]](#cite_note-9)[\[10\]](#cite_note-10)[\[11\]](#cite_note-11) This convention is followed by many [computer algebra systems](https://en.wikipedia.org/wiki/Computer_algebra_system).[\[12\]](#cite_note-12) Nonetheless, some authors leave gcd(0, 0) undefined.[\[13\]](#cite_note-13)

The GCD of a and b is their [greatest](https://en.wikipedia.org/wiki/Greatest_element) positive common divisor in the [preorder](https://en.wikipedia.org/wiki/Preorder) relation of [divisibility](https://en.wikipedia.org/wiki/Divisibility). This means that the common divisors of a and b are exactly the divisors of their GCD. This is commonly proved by using either [Euclid's lemma](https://en.wikipedia.org/wiki/Euclid's_lemma), the [fundamental theorem of arithmetic](https://en.wikipedia.org/wiki/Fundamental_theorem_of_arithmetic), or the [Euclidean algorithm](Euclidean_algorithm.md). This is the meaning of "greatest" that is used for the generalizations of the concept of GCD.

### Example

The number 54 can be expressed as a product of two integers in several different ways:

$54 \times 1 = 27 \times 2 = 18 \times 3 = 9 \times 6.$

Thus the complete list of *divisors* of 54 is 1, 2, 3, 6, 9, 18, 27, 54. Similarly, the divisors of 24 are 1, 2, 3, 4, 6, 8, 12, 24. The numbers that these two lists have *in common* are the *common divisors* of 54 and 24, that is,

$1, 2, 3, 6.$

Of these, the greatest is 6, so it is the *greatest common divisor*:

$\gcd(54,24) = 6.$

Computing all divisors of the two numbers in this way is usually not efficient, especially for large numbers that have many divisors. Much more efficient methods are described in *[§ Calculation](#Calculation)*.

### Coprime numbers

Two numbers are called relatively prime, or [coprime](https://en.wikipedia.org/wiki/Coprime), if their greatest common divisor equals 1.[\[14\]](#cite_note-14) For example, 9 and 28 are coprime.

### A geometric view

![Ten 12 × 12 square tiles cover a 24 × 60 oblong: 12 is the GCD of 24 and 60.](https://thumb.wikimedia.org/wikipedia/commons/thumb/7/74/24x60.svg/250px-24x60.svg.png)

For example, a 24-by-60 rectangular area can be divided into a grid of: 1-by-1 squares, 2-by-2 squares, 3-by-3 squares, 4-by-4 squares, 6-by-6 squares or 12-by-12 squares. Therefore, 12 is the greatest common divisor of 24 and 60. A 24-by-60 rectangular area can thus be divided into a grid of 12-by-12 squares, with two squares along one edge (24/12 = 2) and five squares along the other (60/12 = 5).

More generally, an *a*-by-*b* rectangle can be covered with square tiles of side length *c* only if *c* is a common divisor of *a* and *b*.

## Applications

### Reducing fractions

The greatest common divisor is useful for reducing [fractions](https://en.wikipedia.org/wiki/Fraction) to the [lowest terms](https://en.wikipedia.org/wiki/Irreducible_fraction).[\[15\]](#cite_note-15) For example, gcd(42, 56) = 14, therefore,

$\frac{42}{56}=\frac{3 \cdot 14 }{ 4 \cdot 14}=\frac{3 }{ 4}.$

### Least common multiple

![Venn diagram of the factors of two positive integers a and b showing that a × b is the product of their least common multiple and their greatest common divisor](https://thumb.wikimedia.org/wikipedia/commons/thumb/c/c6/Visual_proof_lcm_gcd_product.svg/250px-Visual_proof_lcm_gcd_product.svg.png)

The least common multiple of two integers that are not both zero can be computed from their greatest common divisor, by using the relation

$\operatorname{lcm}(a,b)=\frac{|a\cdot b|}{\operatorname{gcd}(a,b)}.$

## Calculation

### Using prime factorizations

Greatest common divisors can be computed by determining the [prime factorizations](https://en.wikipedia.org/wiki/Prime_factorization) of the two numbers and comparing factors. For example, to compute gcd(48, 180), we find the prime factorizations 48 = 2<sup>4</sup> · 3<sup>1</sup> and 180 = 2<sup>2</sup> · 3<sup>2</sup> · 5<sup>1</sup>; the GCD is then 2<sup>min(4,2)</sup> · 3<sup>min(1,2)</sup> · 5<sup>min(0,1)</sup> = 2<sup>2</sup> · 3<sup>1</sup> · 5<sup>0</sup> = 12 The corresponding LCM is then 2<sup>max(4,2)</sup> · 3<sup>max(1,2)</sup> · 5<sup>max(0,1)</sup> = 2<sup>4</sup> · 3<sup>2</sup> · 5<sup>1</sup> = 720.

In practice, this method is only feasible for small numbers, as computing prime factorizations takes too long.

### <span id="Euclid.27s_algorithm"></span>Euclid's algorithm

The method introduced by [Euclid](https://en.wikipedia.org/wiki/Euclid) for computing greatest common divisors is based on the fact that, given two positive integers a and b such that *a* \> *b*, the common divisors of a and b are the same as the common divisors of *a* – *b* and b.

So, Euclid's method for computing the greatest common divisor of two positive integers consists of replacing the larger number with the difference of the numbers, and repeating this until the two numbers are equal: that is their greatest common divisor.

For example, to compute gcd(48,18), one proceeds as follows:

$\begin{align}\gcd(48,18)\quad&\to\quad \gcd(48-18, 18)= \gcd(30,18)\\
&\to \quad \gcd(30-18, 18)= \gcd(12,18)\\
&\to \quad \gcd(12,18-12)= \gcd(12,6)\\
&\to \quad \gcd(12-6,6)= \gcd(6,6).\end{align}$

So gcd(48, 18) = 6.

This method can be very slow if one number is much larger than the other. So, the variant that follows is generally preferred.

### Euclidean algorithm

A more efficient method is the *Euclidean algorithm*, a variant in which the difference of the two numbers a and b is replaced by the *remainder* of the [Euclidean division](Euclidean_division.md) (also called *division with remainder*) of a by b.

Denoting this remainder as *a* mod *b*, the algorithm replaces (*a*, *b*) with (*b*, *a* mod *b*) repeatedly until the pair is (*d*, 0), where d is the greatest common divisor.

For example, to compute gcd(48,18), the computation is as follows:

$\begin{align}\gcd(48,18)\quad&\to\quad \gcd(18, 48\bmod {18})= \gcd(18, 12)\\
&\to \quad \gcd(12, 18\bmod {12})= \gcd(12,6)\\
&\to \quad \gcd(6,12\bmod 6)= \gcd(6,0).\end{align}$

This again gives gcd(48, 18) = 6.

### Binary GCD algorithm

The binary GCD algorithm is a variant of Euclid's algorithm that is specially adapted to the [binary representation](https://en.wikipedia.org/wiki/Binary_representation) of the numbers, which is used in most [computers](https://en.wikipedia.org/wiki/Computers).

The binary GCD algorithm differs from Euclid's algorithm essentially by dividing by two every even number that is encountered during the computation. Its efficiency results from the fact that, in binary representation, testing parity consists of testing the right-most digit, and dividing by two consists of removing the right-most digit.

The method is as follows, starting with *a* and *b* that are the two positive integers whose GCD is sought.

1.  If *a* and *b* are both even, then divide both by two until at least one of them becomes odd; let d be the number of these paired divisions.
2.  If *a* is even, then divide it by two until it becomes odd.
3.  If *b* is even, then divide it by two until it becomes odd.
    Now, *a* and *b* are both odd and will remain odd until the end of the computation
4.  While *a* ≠ *b* do
    - If *a* \> *b*, then replace a with *a* – *b* and divide the result by two until a becomes odd (as *a* and *b* are both odd, there is, at least, one division by 2).
    - If *a* \< *b*, then replace b with *b* – *a* and divide the result by two until b becomes odd.
5.  Now, *a* = *b*, and the greatest common divisor is $2^d a.$

Step 1 determines d as the highest power of 2 that divides *a* and *b*, and thus their greatest common divisor. None of the steps changes the set of the odd common divisors of *a* and *b*. This shows that when the algorithm stops, the result is correct. The algorithm stops eventually, since each steps divides at least one of the operands by at least 2. Moreover, the number of divisions by 2 and thus the number of subtractions is at most the total number of digits.

Example: (*a*, *b*, *d*) = (48, 18, 0) → (24, 9, 1) → (12, 9, 1) → (6, 9, 1) → (3, 9, 1) → (3, 3, 1) ; the original GCD is thus the product 6 of 2<sup>*d*</sup> = 2<sup>1</sup> and *a* = *b* = 3.

The binary GCD algorithm is particularly easy to implement and particularly efficient on binary computers. Its [computational complexity](https://en.wikipedia.org/wiki/Computational_complexity) is

$O((\log a + \log b)^2).$

The square in this complexity comes from the fact that division by 2 and subtraction take a time that is proportional to the number of [bits](https://en.wikipedia.org/wiki/Bit) of the input.

The computational complexity is usually given in terms of the length *n* of the input. Here, this length is *n* = log *a* + log *b*, and the complexity is thus

$O(n^2)$.

### <span id="Lehmer.27s_GCD_algorithm"></span>Lehmer's GCD algorithm

Lehmer's algorithm is based on the observation that the initial quotients produced by Euclid's algorithm can be determined based on only the first few digits; this is useful for numbers that are larger than a [computer word](https://en.wikipedia.org/wiki/Word_(computer_architecture)). In essence, one extracts initial digits, typically forming one or two computer words, and runs Euclid's algorithms on these smaller numbers, as long as it is guaranteed that the quotients are the same with those that would be obtained with the original numbers. The quotients are collected into a small 2-by-2 transformation matrix (a matrix of single-word integers) to reduce the original numbers. This process is repeated until numbers are small enough that the binary algorithm (see below) is more efficient.

This algorithm improves speed, because it reduces the number of operations on very large numbers, and can use hardware arithmetic for most operations. In fact, most of the quotients are very small, so a fair number of steps of the Euclidean algorithm can be collected in a 2-by-2 matrix of single-word integers. When Lehmer's algorithm encounters a quotient that is too large, it must fall back to one iteration of Euclidean algorithm, with a [Euclidean division](Euclidean_division.md) of large numbers.

### Other methods

![Thomae's function](https://thumb.wikimedia.org/wikipedia/commons/thumb/1/1f/Greatest_common_divisor.png/250px-Greatest_common_divisor.png)

If *a* and *b* are both nonzero, the greatest common divisor of *a* and *b* can be computed by using [least common multiple](https://en.wikipedia.org/wiki/Least_common_multiple) (LCM) of *a* and *b*:

$\gcd(a,b)=\frac{|a\cdot b|}{\operatorname{lcm}(a,b)}$,

but more commonly the LCM is computed from the GCD.

Using [Thomae's function](https://en.wikipedia.org/wiki/Thomae's_function) *f*,

$\gcd(a,b) = a f\left(\frac b a\right),$

which generalizes to *a* and *b* [rational numbers](https://en.wikipedia.org/wiki/Rational_number) or [commensurable](https://en.wikipedia.org/wiki/Commensurability_(mathematics)) real numbers.

Keith Slavin has shown that for odd *a* ≥ 1:

$\gcd(a,b)=\log_2\prod_{k=0}^{a-1} (1+e^{-2i\pi k b/a})$

which is a function that can be evaluated for complex *b*.[\[16\]](#cite_note-16) Wolfgang Schramm has shown that

$\gcd(a,b)=\sum\limits_{k=1}^a \exp (2\pi ikb/a) \cdot \sum\limits_{d\left| a\right.} \frac{c_d (k)}{d}$

is an [entire function](https://en.wikipedia.org/wiki/Entire_function) in the variable *b* for all positive integers *a* where *c*<sub>*d*</sub>(*k*) is [Ramanujan's sum](https://en.wikipedia.org/wiki/Ramanujan's_sum).[\[17\]](#cite_note-17)

### Complexity

The [computational complexity](https://en.wikipedia.org/wiki/Computational_complexity) of the computation of greatest common divisors has been widely studied.[\[18\]](#cite_note-18) If one uses the [Euclidean algorithm](Euclidean_algorithm.md) and the elementary algorithms for multiplication and division, the computation of the greatest common divisor of two integers of at most n [bits](https://en.wikipedia.org/wiki/Bit) is *O*(*n*<sup>2</sup>). This means that the computation of greatest common divisor has, up to a constant factor, the same complexity as the multiplication.

However, if a fast [multiplication algorithm](https://en.wikipedia.org/wiki/Multiplication_algorithm) is used, one may modify the Euclidean algorithm for improving the complexity, but the computation of a greatest common divisor becomes slower than the multiplication. More precisely, if the multiplication of two integers of *n* bits takes a time of *T*(*n*), then the fastest known algorithm for greatest common divisor has a complexity *O*(*T*(*n*) log *n*). This implies that the fastest known algorithm has a complexity of *O*(*n* (log *n*)<sup>2</sup>).

Previous complexities are valid for the usual [models of computation](https://en.wikipedia.org/wiki/Models_of_computation), specifically [multitape Turing machines](https://en.wikipedia.org/wiki/Multitape_Turing_machine) and [random-access machines](https://en.wikipedia.org/wiki/Random-access_machine).

The computation of the greatest common divisors belongs thus to the class of problems solvable in [quasilinear time](https://en.wikipedia.org/wiki/Quasilinear_time). *A fortiori*, the corresponding [decision problem](https://en.wikipedia.org/wiki/Decision_problem) belongs to the class [P](https://en.wikipedia.org/wiki/P_(complexity)) of problems solvable in polynomial time. The GCD problem is not known to be in [NC](https://en.wikipedia.org/wiki/NC_(complexity)), and so there is no known way to [parallelize](https://en.wikipedia.org/wiki/Parallel_algorithm) it efficiently; nor is it known to be [P-complete](https://en.wikipedia.org/wiki/P-complete), which would imply that it is unlikely to be possible to efficiently parallelize GCD computation. Shallcross et al. showed that a related problem (EUGCD, determining the remainder sequence arising during the Euclidean algorithm) is NC-equivalent to the problem of [integer linear programming](https://en.wikipedia.org/wiki/Integer_linear_programming) with two variables; if either problem is in **NC** or is **P-complete**, the other is as well.[\[19\]](#cite_note-19) Since **NC** contains [NL](https://en.wikipedia.org/wiki/NL_(complexity)), it is also unknown whether a space-efficient algorithm for computing the GCD exists, even for nondeterministic Turing machines.

Although the problem is not known to be in **NC**, parallel algorithms [asymptotically faster](https://en.wikipedia.org/wiki/Asymptotically_faster_algorithm) than the Euclidean algorithm exist; the fastest known deterministic algorithm is by [Chor](https://en.wikipedia.org/wiki/Benny_Chor) and [Goldreich](https://en.wikipedia.org/wiki/Oded_Goldreich), which (in the [CRCW-PRAM](https://en.wikipedia.org/wiki/CRCW-PRAM) model) can solve the problem in *O*(*n*/log *n*) time with *n*<sup>1+*ε*</sup> processors.[\[20\]](#cite_note-20) [Randomized algorithms](https://en.wikipedia.org/wiki/Randomized_algorithm) can solve the problem in *O*((log *n*)<sup>2</sup>) time on $O\left(e^{\sqrt{n \log n}}\right)$ processors (this is [superpolynomial](https://en.wikipedia.org/wiki/Superpolynomial)).[\[21\]](#cite_note-21)

## Properties

- For every positive integer *a*, gcd(*a*, *a*) = *a*.
- Every common divisor of *a* and *b* is a divisor of gcd(*a*, *b*).
- gcd(*a*, *b*), where *a* and *b* are not both zero, may be defined alternatively and equivalently as the smallest positive integer *d* which can be written in the form *d* = *a*⋅*p* + *b*⋅*q*, where *p* and *q* are integers. This expression is called [Bézout's identity](https://en.wikipedia.org/wiki/Bézout's_identity). Numbers *p* and *q* like this can be computed with the [extended Euclidean algorithm](https://en.wikipedia.org/wiki/Extended_Euclidean_algorithm).
- gcd(*a*, 0) = \|*a*\|, for *a* ≠ 0, since any number is a divisor of 0, and the greatest divisor of *a* is \|*a*\|.[\[2\]](#cite_note-Pettofrezzo_1970_34-2)[\[5\]](#cite_note-Hardy&Wright_1979_20-5) This is usually used as the base case in the Euclidean algorithm.
- If *a* divides the product *b*⋅*c*, and gcd(*a*, *b*) = *d*, then *a*/*d* divides *c*.
- If *m* is a positive integer, then gcd(*m*⋅*a*, *m*⋅*b*) = *m*⋅gcd(*a*, *b*).
- If *m* is any integer, then gcd(*a* + *m*⋅*b*, *b*) = gcd(*a*, *b*). Equivalently, gcd(*a* mod *b*,*b*) = gcd(*a*,*b*).
- If *m* is a positive common divisor of *a* and *b*, then gcd(*a*/*m*, *b*/*m*) = gcd(*a*, *b*)/*m*.
- If gcd(*a*, *b*) = *d*, then gcd(*a*/*d*, *b*/*d*) = 1.
- The GCD is a [commutative](https://en.wikipedia.org/wiki/Commutativity) function: gcd(*a*, *b*) = gcd(*b*, *a*).
- The GCD is an [associative](https://en.wikipedia.org/wiki/Associativity) function: gcd(*a*, gcd(*b*, *c*)) = gcd(gcd(*a*, *b*), *c*). Thus gcd(*a*, *b*, *c*, ...) can be used to denote the GCD of multiple arguments.
- The GCD is a [multiplicative function](https://en.wikipedia.org/wiki/Multiplicative_function) in the following sense: if *a*<sub>1</sub> and *a*<sub>2</sub> are relatively prime, then gcd(*a*<sub>1</sub>⋅*a*<sub>2</sub>, *b*) = gcd(*a*<sub>1</sub>, *b*)⋅gcd(*a*<sub>2</sub>, *b*).
- gcd(*a*, *b*) is closely related to the [least common multiple](https://en.wikipedia.org/wiki/Least_common_multiple) lcm(*a*, *b*): we have
  gcd(*a*, *b*)⋅lcm(*a*, *b*) = \|*a*⋅*b*\|.

This formula is often used to compute least common multiples: one first computes the GCD with Euclid's algorithm and then divides the product of the given numbers by their GCD.

- The following versions of [distributivity](https://en.wikipedia.org/wiki/Distributivity) hold true:
  gcd(*a*, lcm(*b*, *c*)) = lcm(gcd(*a*, *b*), gcd(*a*, *c*))
  lcm(*a*, gcd(*b*, *c*)) = gcd(lcm(*a*, *b*), lcm(*a*, *c*)).
- If we have the unique prime factorizations of *a* = *p*<sub>1</sub><sup>*e*<sub>1</sub></sup> *p*<sub>2</sub><sup>*e*<sub>2</sub></sup> ⋅⋅⋅ *p*<sub>*m*</sub><sup>*e*<sub>*m*</sub></sup> and *b* = *p*<sub>1</sub><sup>*f*<sub>1</sub></sup> *p*<sub>2</sub><sup>*f*<sub>2</sub></sup> ⋅⋅⋅ *p*<sub>*m*</sub><sup>*f*<sub>*m*</sub></sup> where *e*<sub>*i*</sub> ≥ 0 and *f*<sub>*i*</sub> ≥ 0, then the GCD of *a* and *b* is
  gcd(*a*,*b*) = *p*<sub>1</sub><sup>min(*e*<sub>1</sub>,*f*<sub>1</sub>)</sup> *p*<sub>2</sub><sup>min(*e*<sub>2</sub>,*f*<sub>2</sub>)</sup> ⋅⋅⋅ *p*<sub>*m*</sub><sup>min(*e*<sub>*m*</sub>,*f*<sub>*m*</sub>)</sup>.
- It is sometimes useful to define gcd(0, 0) = 0 and lcm(0, 0) = 0 because then the [natural numbers](https://en.wikipedia.org/wiki/Natural_number) become a [complete](https://en.wikipedia.org/wiki/Complete_lattice) [distributive lattice](https://en.wikipedia.org/wiki/Distributive_lattice) with GCD as meet and LCM as join operation.[\[22\]](#cite_note-22) This extension of the definition is also compatible with the generalization for commutative rings given below.
- In a [Cartesian coordinate system](https://en.wikipedia.org/wiki/Cartesian_coordinate_system), gcd(*a*, *b*) can be interpreted as the number of segments between points with integral coordinates on the straight [line segment](https://en.wikipedia.org/wiki/Line_segment) joining the points (0, 0) and (*a*, *b*).
- For non-negative integers *a* and *b*, where *a* and *b* are not both zero, provable by considering the Euclidean algorithm in base *n*:[\[23\]](#cite_note-23)
  gcd(*n*<sup>*a*</sup> − 1, *n*<sup>*b*</sup> − 1) = *n*<sup>gcd(*a*,*b*)</sup> − 1.
- An [identity](https://en.wikipedia.org/wiki/Identity_(mathematics)) involving [Euler's totient function](https://en.wikipedia.org/wiki/Euler's_totient_function):
  $\gcd(a,b) = \sum_{k|a \text{ and }k|b} \varphi(k) .$
- GCD Summatory function (Pillai's arithmetical function):

$\sum_{k=1}^n \gcd(k,n)
= \sum_{d|n} d \varphi \left( \frac n d \right)
=n\sum_{d|n}\frac{\varphi(d)}{d}
=n\prod_{p|n}\left(1+\nu_p(n)\left(1-\frac{1}{p}\right)\right)$ where $\nu_p(n)$ is the *p*-adic valuation. (sequence [A018804](https://oeis.org/A018804) in the [OEIS](https://en.wikipedia.org/wiki/On-Line_Encyclopedia_of_Integer_Sequences))

## Probabilities and expected value

In 1972, James E. Nymann showed that *k* integers, chosen independently and uniformly from {1, ..., *n*}, are coprime with probability 1/*ζ*(*k*) as *n* goes to infinity, where *ζ* refers to the [Riemann zeta function](https://en.wikipedia.org/wiki/Riemann_zeta_function).[\[24\]](#cite_note-nymann-24) (See [coprime](https://en.wikipedia.org/wiki/Coprime) for a derivation.) This result was extended in 1987 to show that the probability that *k* random integers have greatest common divisor *d* is *d*<sup>−*k*</sup>/ζ(*k*).[\[25\]](#cite_note-chid-25)

Using this information, the [expected value](https://en.wikipedia.org/wiki/Expected_value) of the greatest common divisor function can be seen (informally) to not exist when *k* = 2. In this case the probability that the GCD equals *d* is *d*<sup>−2</sup>/*ζ*(2), so we have

$\mathrm{E}( \mathrm{2} ) = \sum_{d=1}^\infty d (d^{-2}/\zeta(2)) = \frac{1}{\zeta(2)} \sum_{d=1}^\infty \frac{1}{d}.$

This last summation is the [harmonic series](https://en.wikipedia.org/wiki/Harmonic_series_(mathematics)), which diverges. However, when *k* ≥ 3, the expected value is well-defined, and by the above argument, it is

$\mathrm{E}(k) = \sum_{d=1}^\infty d^{1-k} \zeta(k)^{-1} = \frac{\zeta(k-1)}{\zeta(k)}.$

For *k* = 3, this is approximately equal to 1.3684. For *k* = 4, it is approximately 1.1106.

## In commutative rings

The notion of greatest common divisor can more generally be defined for elements of an arbitrary [commutative ring](https://en.wikipedia.org/wiki/Commutative_ring), although in general there need not exist one for every pair of elements.[\[26\]](#cite_note-26)

- If R is a commutative ring, and a and b are in R, then an element d of R is called a *common divisor* of a and b if it divides both a and b (that is, if there are elements x and y in R such that *d*·*x* = *a* and *d*·*y* = *b*).
- If d is a common divisor of a and b, and every common divisor of a and b divides d, then d is called a *greatest common divisor* of a and *b*.

With this definition, two elements a and b may very well have several greatest common divisors, or none at all. If R is an [integral domain](https://en.wikipedia.org/wiki/Integral_domain), then any two GCDs of a and b must be [associate elements](https://en.wikipedia.org/wiki/Associate_elements), since by definition either one must divide the other. Indeed, if a GCD exists, any one of its associates is a GCD as well.

Existence of a GCD is not assured in arbitrary integral domains. However, if R is a [unique factorization domain](https://en.wikipedia.org/wiki/Unique_factorization_domain) or any other [GCD domain](https://en.wikipedia.org/wiki/GCD_domain), then any two elements have a GCD. If R is a [Euclidean domain](https://en.wikipedia.org/wiki/Euclidean_domain) in which euclidean division is given algorithmically (as is the case for instance when *R* = *F*\[*X*\] where F is a [field](https://en.wikipedia.org/wiki/Field_(mathematics)), or when R is the ring of [Gaussian integers](https://en.wikipedia.org/wiki/Gaussian_integer)), then greatest common divisors can be computed using a form of the Euclidean algorithm based on the division procedure.

The following is an example of an integral domain with two elements that do not have a GCD:

$R = \mathbb{Z}\left[\sqrt{-3}\,\,\right],\quad a = 4 = 2\cdot 2 = \left(1+\sqrt{-3}\,\,\right)\left(1-\sqrt{-3}\,\,\right),\quad b = \left(1+\sqrt{-3}\,\,\right)\cdot 2.$

The elements 2 and $1 + \sqrt{-3}$ are two [maximal common divisors](https://en.wikipedia.org/wiki/Maximal_common_divisor) (that is, any common divisor which is a multiple of 2 is associated to 2, the same holds for $1 + \sqrt{-3}$, but they are not associated, so there is no greatest common divisor of a and *b*.

Corresponding to the Bézout property we may, in any commutative ring, consider the collection of elements of the form *pa* + *qb*, where p and q range over the ring. This is the [ideal](https://en.wikipedia.org/wiki/Ideal_(ring_theory)) generated by a and b, and is denoted simply (*a*, *b*). In a ring all of whose ideals are principal (a [principal ideal domain](https://en.wikipedia.org/wiki/Principal_ideal_domain) or PID), this ideal will be identical with the set of multiples of some ring element *d*; then this d is a greatest common divisor of a and *b*. But the ideal (*a*, *b*) can be useful even when there is no greatest common divisor of a and *b*. (Indeed, [Ernst Kummer](https://en.wikipedia.org/wiki/Ernst_Kummer) used this ideal as a replacement for a GCD in his treatment of [Fermat's Last Theorem](https://en.wikipedia.org/wiki/Fermat's_Last_Theorem), although he envisioned it as the set of multiples of some hypothetical, or *ideal*, ring element d, whence the ring-theoretic term.)

## See also

- [Bézout domain](https://en.wikipedia.org/wiki/Bézout_domain)
- [Lowest common denominator](https://en.wikipedia.org/wiki/Lowest_common_denominator)
- [Unitary divisor](https://en.wikipedia.org/wiki/Unitary_divisor)

## Notes

1.  <span id="cite_note-Long_1972_33-1">[1](#cite_ref-Long_1972_33_1-0) [2](#cite_ref-Long_1972_33_1-1) [Long (1972](#CITEREFLong1972), p. 33)</span>
2.  <span id="cite_note-Pettofrezzo_1970_34-2">[1](#cite_ref-Pettofrezzo_1970_34_2-0) [2](#cite_ref-Pettofrezzo_1970_34_2-1) [3](#cite_ref-Pettofrezzo_1970_34_2-2) [Pettofrezzo & Byrkit (1970](#CITEREFPettofrezzoByrkit1970), p. 34)</span>
3.  <span id="cite_note-3">[↑](#cite_ref-3) Kelley, W. Michael (2004). [*The Complete Idiot's Guide to Algebra*](https://books.google.com/books?id=K1hCltk-2RwC&pg=PA142). Penguin. p. 142. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-1-59257-161-1](https://en.wikipedia.org/wiki/Special:BookSources/978-1-59257-161-1)..</span>
4.  <span id="cite_note-4">[↑](#cite_ref-4) Jones, Allyn (1999). [*Whole Numbers, Decimals, Percentages and Fractions Year 7*](https://books.google.com/books?id=l-ItSuk-zngC&pg=PA16). Pascal Press. p. 16. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-1-86441-378-6](https://en.wikipedia.org/wiki/Special:BookSources/978-1-86441-378-6)..</span>
5.  <span id="cite_note-Hardy&Wright_1979_20-5">[1](#cite_ref-Hardy&Wright_1979_20_5-0) [2](#cite_ref-Hardy&Wright_1979_20_5-1) [3](#cite_ref-Hardy&Wright_1979_20_5-2) [Hardy & Wright (1979](#CITEREFHardyWright1979), p. 20)</span>
6.  <span id="cite_note-6">[↑](#cite_ref-6) Some authors treat **<span id="greatest_common_denominator"></span>greatest common denominator** as synonymous with *greatest common divisor*. This contradicts the common meaning of the words that are used, as *[denominator](https://en.wikipedia.org/wiki/Denominator)* refers to [fractions](https://en.wikipedia.org/wiki/Fraction_(mathematics)), and two fractions do not have any greatest common denominator (if two fractions have the same denominator, one obtains a greater common denominator by multiplying all numerators and denominators by the same [integer](Integer.md)).</span>
7.  <span id="cite_note-7">[↑](#cite_ref-7) [Barlow, Peter](https://en.wikipedia.org/wiki/Peter_Barlow_(mathematician)); [Peacock, George](https://en.wikipedia.org/wiki/George_Peacock); [Lardner, Dionysius](https://en.wikipedia.org/wiki/Dionysius_Lardner); [Airy, Sir George Biddell](https://en.wikipedia.org/wiki/George_Biddell_Airy); [Hamilton, H. P.](https://en.wikipedia.org/wiki/Henry_Hamilton_(priest)); Levy, A.; [De Morgan, Augustus](https://en.wikipedia.org/wiki/Augustus_De_Morgan); Mosley, Henry (1847). [*Encyclopaedia of Pure Mathematics*](https://books.google.com/books?id=3fIUAQAAMAAJ&pg=PA589). R. Griffin and Co. p. 589..</span>
8.  <span id="cite_note-8">[↑](#cite_ref-8) Some authors use (*a*, *b*),[\[1\]](#cite_note-Long_1972_33-1)[\[2\]](#cite_note-Pettofrezzo_1970_34-2)[\[5\]](#cite_note-Hardy&Wright_1979_20-5) but this notation is often ambiguous. [Andrews (1994](#CITEREFAndrews1994), p. 16) explains this as: "Many authors write (*a*, *b*) for g.c.d.(*a*, *b*). We do not, because we shall often use (*a*, *b*) to represent a point in the Euclidean plane."</span>
9.  <span id="cite_note-9">[↑](#cite_ref-9) Thomas H. Cormen, *et al.*, *Introduction to Algorithms* (2nd edition, 2001) [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0262032937](https://en.wikipedia.org/wiki/Special:BookSources/0262032937), p. 852</span>
10. <span id="cite_note-10">[↑](#cite_ref-10) Bernard L. Johnston, Fred Richman, *Numbers and Symmetry: An Introduction to Algebra* [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [084930301X](https://en.wikipedia.org/wiki/Special:BookSources/084930301X), p. 38</span>
11. <span id="cite_note-11">[↑](#cite_ref-11) Martyn R. Dixon, *et al.*, *An Introduction to Essential Algebraic Structures* [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [1118497759](https://en.wikipedia.org/wiki/Special:BookSources/1118497759), p. 59</span>
12. <span id="cite_note-12">[↑](#cite_ref-12) e.g., [Wolfram Alpha](https://en.wikipedia.org/wiki/Wolfram_Alpha) [calculation](https://www.wolframalpha.com/input/?i=gcd%280%2C+0%29) and [Maxima](https://en.wikipedia.org/wiki/Maxima_computer_algebra_system)</span>
13. <span id="cite_note-13">[↑](#cite_ref-13) Jonathan Katz, Yehuda Lindell, *Introduction to Modern Cryptography* [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [1351133012](https://en.wikipedia.org/wiki/Special:BookSources/1351133012), 2020, section 9.1.1, p. 45</span>
14. <span id="cite_note-14">[↑](#cite_ref-14) Weisstein, Eric W. ["Greatest Common Divisor"](https://mathworld.wolfram.com/GreatestCommonDivisor.html). *mathworld.wolfram.com*. Retrieved 2020-08-30.</span>
15. <span id="cite_note-15">[↑](#cite_ref-15) ["Greatest Common Factor"](https://www.mathsisfun.com/greatest-common-factor.html). *www.mathsisfun.com*. Retrieved 2020-08-30.</span>
16. <span id="cite_note-16">[↑](#cite_ref-16) Slavin, Keith R. (2008). ["Q-Binomials and the Greatest Common Divisor"](http://www.integers-ejcnt.org/vol8.html). *INTEGERS: The Electronic Journal of Combinatorial Number Theory*. **8**. [University of West Georgia](https://en.wikipedia.org/wiki/University_of_West_Georgia), [Charles University in Prague](https://en.wikipedia.org/wiki/Charles_University_in_Prague): A5. Retrieved 2008-05-26.</span>
17. <span id="cite_note-17">[↑](#cite_ref-17) Schramm, Wolfgang (2008). ["The Fourier transform of functions of the greatest common divisor"](http://www.integers-ejcnt.org/vol8.html). *INTEGERS: The Electronic Journal of Combinatorial Number Theory*. **8**. [University of West Georgia](https://en.wikipedia.org/wiki/University_of_West_Georgia), [Charles University in Prague](https://en.wikipedia.org/wiki/Charles_University_in_Prague): A50. Retrieved 2008-11-25.</span>
18. <span id="cite_note-18">[↑](#cite_ref-18) [Knuth, Donald E.](https://en.wikipedia.org/wiki/Donald_Knuth) (1997). *[The Art of Computer Programming](https://en.wikipedia.org/wiki/The_Art_of_Computer_Programming)*. Vol. 2: Seminumerical Algorithms (3rd ed.). Addison-Wesley Professional. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-201-89684-2](https://en.wikipedia.org/wiki/Special:BookSources/0-201-89684-2).</span>
19. <span id="cite_note-19">[↑](#cite_ref-19) Shallcross, D.; Pan, V.; Lin-Kriz, Y. (1993). ["The NC equivalence of planar integer linear programming and Euclidean GCD"](http://www.icsi.berkeley.edu/pubs/techreports/tr-92-041.pdf) (PDF). *34th IEEE Symp. Foundations of Computer Science*. pp. 557–564. [Archived](https://web.archive.org/web/20060905023143/http://www.icsi.berkeley.edu/pubs/techreports/tr-92-041.pdf) (PDF) from the original on 2006-09-05.</span>
20. <span id="cite_note-20">[↑](#cite_ref-20) [Chor, B.](https://en.wikipedia.org/wiki/Benny_Chor); Goldreich, O. (1990). "An improved parallel algorithm for integer GCD". *Algorithmica*. **5** (1–4): 1–10. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1007/BF01840374](https://doi.org/10.1007%2FBF01840374). [S2CID](https://en.wikipedia.org/wiki/S2CID_(identifier)) [17699330](https://api.semanticscholar.org/CorpusID:17699330).</span>
21. <span id="cite_note-21">[↑](#cite_ref-21) Adleman, L. M.; Kompella, K. (1988). "Using smoothness to achieve parallelism". *20th Annual ACM Symposium on Theory of Computing*. New York. pp. 528–538. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1145/62212.62264](https://doi.org/10.1145%2F62212.62264). [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-89791-264-0](https://en.wikipedia.org/wiki/Special:BookSources/0-89791-264-0). [S2CID](https://en.wikipedia.org/wiki/S2CID_(identifier)) [9118047](https://api.semanticscholar.org/CorpusID:9118047).</span>
22. <span id="cite_note-22">[↑](#cite_ref-22) Müller-Hoissen, Folkert; Walther, Hans-Otto (2012). "Dov Tamari (formerly Bernhard Teitler)". In Müller-Hoissen, Folkert; Pallo, Jean Marcel; [Stasheff, Jim](https://en.wikipedia.org/wiki/Jim_Stasheff) (eds.). *Associahedra, Tamari Lattices and Related Structures: Tamari Memorial Festschrift*. Progress in Mathematics. Vol. 299. Birkhäuser. pp. 1–40. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-3-0348-0405-9](https://en.wikipedia.org/wiki/Special:BookSources/978-3-0348-0405-9).. Footnote 27, p. 9: "For example, the natural numbers with *gcd* (greatest common divisor) as meet and *lcm* (least common multiple) as join operation determine a (complete distributive) lattice." Including these definitions for 0 is necessary for this result: if one instead omits 0 from the set of natural numbers, the resulting lattice is not complete.</span>
23. <span id="cite_note-23">[↑](#cite_ref-23) [Knuth, Donald E.](https://en.wikipedia.org/wiki/Donald_Knuth); [Graham, R. L.](https://en.wikipedia.org/wiki/Ronald_Graham); Patashnik, O. (March 1994). *[Concrete Mathematics: A Foundation for Computer Science](https://en.wikipedia.org/wiki/Concrete_Mathematics:_A_Foundation_for_Computer_Science)*. [Addison-Wesley](https://en.wikipedia.org/wiki/Addison-Wesley). [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-201-55802-5](https://en.wikipedia.org/wiki/Special:BookSources/0-201-55802-5).</span>
24. <span id="cite_note-nymann-24">[↑](#cite_ref-nymann_24-0) Nymann, J. E. (1972). ["On the probability that *k* positive integers are relatively prime"](https://doi.org/10.1016%2F0022-314X%2872%2990038-8). *[Journal of Number Theory](https://en.wikipedia.org/wiki/Journal_of_Number_Theory)*. **4** (5): 469–473. [Bibcode](https://en.wikipedia.org/wiki/Bibcode_(identifier)):[1972JNT.....4..469N](https://scixplorer.org/abs/1972JNT.....4..469N). [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1016/0022-314X(72)90038-8](https://doi.org/10.1016%2F0022-314X%2872%2990038-8).</span>
25. <span id="cite_note-chid-25">[↑](#cite_ref-chid_25-0) Chidambaraswamy, J.; Sitarmachandrarao, R. (1987). ["On the probability that the values of *m* polynomials have a given g.c.d."](https://doi.org/10.1016%2F0022-314X%2887%2990081-3) *Journal of Number Theory*. **26** (3): 237–245. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1016/0022-314X(87)90081-3](https://doi.org/10.1016%2F0022-314X%2887%2990081-3).</span>
26. <span id="cite_note-26">[↑](#cite_ref-26) Lovett, Stephen (2015). "Divisibility in Commutative Rings". *Abstract Algebra: Structures and Applications*. Boca Raton: CRC Press. pp. 267–318. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9781482248913](https://en.wikipedia.org/wiki/Special:BookSources/9781482248913).</span>

## References

- [Andrews, George E.](https://en.wikipedia.org/wiki/George_Andrews_(mathematician)) (1994) \[1971\]. [*Number Theory*](https://books.google.com/books?id=eVwvvwZeBf4C). Dover. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-486-68252-5](https://en.wikipedia.org/wiki/Special:BookSources/978-0-486-68252-5).
- [Hardy, G. H.](https://en.wikipedia.org/wiki/G._H._Hardy); [Wright, E. M.](https://en.wikipedia.org/wiki/E._M._Wright) (1979). *[An Introduction to the Theory of Numbers](https://en.wikipedia.org/wiki/An_Introduction_to_the_Theory_of_Numbers)* (Fifth ed.). Oxford: [Oxford University Press](https://en.wikipedia.org/wiki/Oxford_University_Press). [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-19-853171-5](https://en.wikipedia.org/wiki/Special:BookSources/978-0-19-853171-5).
- Long, Calvin T. (1972). *Elementary Introduction to Number Theory* (2nd ed.). Lexington: [D. C. Heath and Company](https://en.wikipedia.org/wiki/D._C._Heath_and_Company). [LCCN](https://en.wikipedia.org/wiki/LCCN_(identifier)) [77171950](https://lccn.loc.gov/77171950).
- Pettofrezzo, Anthony J.; Byrkit, Donald R. (1970). *Elements of Number Theory*. Englewood Cliffs: [Prentice Hall](https://en.wikipedia.org/wiki/Prentice_Hall). [LCCN](https://en.wikipedia.org/wiki/LCCN_(identifier)) [71081766](https://lccn.loc.gov/71081766).

## Further reading

- [Donald Knuth](https://en.wikipedia.org/wiki/Donald_Knuth). *[The Art of Computer Programming](https://en.wikipedia.org/wiki/The_Art_of_Computer_Programming)*, Volume 2: *Seminumerical Algorithms*, Third Edition. Addison-Wesley, 1997. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-201-89684-2](https://en.wikipedia.org/wiki/Special:BookSources/0-201-89684-2). Section 4.5.2: The Greatest Common Divisor, pp. 333–356.
- [Thomas H. Cormen](https://en.wikipedia.org/wiki/Thomas_H._Cormen), [Charles E. Leiserson](https://en.wikipedia.org/wiki/Charles_E._Leiserson), [Ronald L. Rivest](https://en.wikipedia.org/wiki/Ronald_L._Rivest), and [Clifford Stein](https://en.wikipedia.org/wiki/Clifford_Stein). *[Introduction to Algorithms](https://en.wikipedia.org/wiki/Introduction_to_Algorithms)*, Second Edition. MIT Press and McGraw-Hill, 2001. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-262-03293-7](https://en.wikipedia.org/wiki/Special:BookSources/0-262-03293-7). Section 31.2: Greatest common divisor, pp. 856–862.
- [Saunders Mac Lane](https://en.wikipedia.org/wiki/Saunders_Mac_Lane) and [Garrett Birkhoff](https://en.wikipedia.org/wiki/Garrett_Birkhoff). *A Survey of Modern Algebra*, Fourth Edition. MacMillan Publishing Co., 1977. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-02-310070-2](https://en.wikipedia.org/wiki/Special:BookSources/0-02-310070-2). 1–7: "The Euclidean Algorithm."

## External links

- gcd(x,y) = y function graph: <https://www.desmos.com/calculator/6nizzenog5>
