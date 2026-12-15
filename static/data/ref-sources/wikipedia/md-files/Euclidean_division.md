---
title: "Euclidean division"
source: https://en.wikipedia.org/wiki/Euclidean_division
revision: 1388275510
permalink: https://en.wikipedia.org/w/index.php?oldid=1388275510
last_modified: 2026-11-27T11:06:18Z
license: CC BY-SA 4.0 (Wikipedia contributors)
---

![17 is divided into 3 groups of 5, with 2 as leftover. Here, the dividend is 17, the divisor is 3, the quotient is 5, and the remainder is 2 (which is strictly smaller than the divisor 3), or more symbolically, 17 = (3 × 5) + 2.](https://thumb.wikimedia.org/wikipedia/commons/thumb/f/f4/Euclidean_division_example.svg/250px-Euclidean_division_example.svg.png)

In [arithmetic](https://en.wikipedia.org/wiki/Arithmetic), **Euclidean division** – or **division with remainder** – is the process of [dividing](https://en.wikipedia.org/wiki/Division_(mathematics)) one [integer](Integer.md) (the dividend) by another (the divisor), in a way that produces an integer [quotient](https://en.wikipedia.org/wiki/Quotient) and a natural number [remainder](https://en.wikipedia.org/wiki/Remainder) strictly smaller than the [absolute value](https://en.wikipedia.org/wiki/Absolute_value) of the divisor. A fundamental property is that the quotient and the remainder exist and are unique, under some conditions. Because of this uniqueness, *Euclidean division* is often considered without referring to any method of computation, and without explicitly computing the quotient and the remainder. The methods of computation are called [integer division algorithms](https://en.wikipedia.org/wiki/Division_algorithm), the best known of which being [long division](https://en.wikipedia.org/wiki/Long_division).

Euclidean division, and algorithms to compute it, are fundamental for many questions concerning integers, such as the [Euclidean algorithm](Euclidean_algorithm.md) for finding the [greatest common divisor](Greatest_common_divisor.md) of two integers,[\[1\]](#cite_note-:1-1) and [modular arithmetic](https://en.wikipedia.org/wiki/Modular_arithmetic), for which only remainders are considered.[\[2\]](#cite_note-2) The operation consisting of computing only the remainder is called the *[modulo operation](https://en.wikipedia.org/wiki/Modulo_operation)*,[\[3\]](#cite_note-3) and is used often in both mathematics and computer science.

![The pie has 9 slices, so each of the 4 people receives 2 slices and 1 is left over.](https://thumb.wikimedia.org/wikipedia/commons/thumb/0/05/Pie_division.svg/250px-Pie_division.svg.png)

## Division theorem

<span id="Statement_of_the_theorem"></span>

Euclidean division is based on the following result, which is sometimes called **Euclid's division lemma**.

Given two integers $a$ and $b$, with $b \neq 0$, there exist [unique](https://en.wikipedia.org/wiki/Uniqueness_quantification) integers $q$ and $r$ such that

$a = bq + r$,

and

$0 \leq r < |b|$,

where $|b|$ denotes the [absolute value](https://en.wikipedia.org/wiki/Absolute_value) of $b$.[\[4\]](#cite_note-4)

In the above theorem, each of the four integers has a name of its own: $a$ is called the *dividend*, $b$ is called the *divisor*, $q$ is called the *quotient* and $r$ is called the *remainder*.

The computation of the quotient and the remainder from the dividend and the divisor is called *division*, or in case of ambiguity, *Euclidean division*. The theorem is frequently referred to as the *division algorithm* (although it is a theorem and not an algorithm), because its proof as given below lends itself to a simple division algorithm for computing $q$ and $r$ (see the section [Proof](#Proof) for more).

Division is not defined in the case where $b = 0$; see [division by zero](https://en.wikipedia.org/wiki/Division_by_zero).

For the remainder and the [modulo operation](https://en.wikipedia.org/wiki/Modulo_operation), there are conventions other than $0 \leq r < |b|$, see [§ Other intervals for the remainder](#Other_intervals_for_the_remainder).

### Generalization

Although originally restricted to integers, Euclidean division and the division theorem can be generalized to [univariate polynomials](https://en.wikipedia.org/wiki/Univariate_polynomial) over a [field](https://en.wikipedia.org/wiki/Field_(mathematics)) and to Euclidean domains.

In the case of [univariate polynomials](https://en.wikipedia.org/wiki/Univariate_polynomial), the main difference is that the inequalities $0\le r<|b|$ are replaced with

$r = 0$ or $\deg r < \deg b,$

where $\deg$ denotes the [polynomial degree](https://en.wikipedia.org/wiki/Polynomial_degree).

In the generalization to Euclidean domains, the inequality becomes

$r = 0$ or $f(r) < f(b),$

where $f$ denote a specific function from the domain to the natural numbers called a "Euclidean function".

The uniqueness of the quotient and the remainder remains true for polynomials, but it is false in general.

## History

Although "Euclidean division" is named after [Euclid](https://en.wikipedia.org/wiki/Euclid), it seems that he did not know the existence and uniqueness theorem, and that the only computation method that he knew was the [division by repeated subtraction](https://en.wikipedia.org/wiki/Division_algorithm#Division_by_repeated_subtraction).

Before the invention of [Hindu–Arabic numeral system](https://en.wikipedia.org/wiki/Hindu–Arabic_numeral_system), which was introduced in Europe during the 13th century by [Fibonacci](https://en.wikipedia.org/wiki/Fibonacci), division was extremely difficult, and only the best mathematicians were able to do it . Presently, most [division algorithms](https://en.wikipedia.org/wiki/Division_algorithm), including [long division](https://en.wikipedia.org/wiki/Long_division), are based on this numeral system or its variants, such as [binary numerals](https://en.wikipedia.org/wiki/Binary_numeral). A notable exception is [Newton–Raphson division](https://en.wikipedia.org/wiki/Newton–Raphson_division), which is independent from any [numeral system](https://en.wikipedia.org/wiki/Numeral_system).

The term "Euclidean division" was introduced during the 20th century as a shorthand for "division of [Euclidean rings](https://en.wikipedia.org/wiki/Euclidean_ring)". It has been rapidly adopted by mathematicians for distinguishing this division from the other kinds of [division](https://en.wikipedia.org/wiki/Division_(mathematics)) of numbers.

## Intuitive example

Suppose that a pie has 9 slices and they are to be divided evenly among 4 people. Using Euclidean division, 9 divided by 4 is 2 with remainder 1. In other words, each person receives 2 slices of pie, and there is 1 slice left over.

This can be confirmed using multiplication, the inverse of division: if each of the 4 people received 2 slices, then 4 × 2 = 8 slices were given out in total. Adding the 1 slice remaining, the result is 9 slices. In summary: 9 = 4 × 2 + 1.

In general, if the number of slices is denoted $a$ and the number of people is denoted *$b$*, then one can divide the pie evenly among the people such that each person receives *$q$* slices (the quotient), with some number of slices $r < b$ being the leftover (the remainder). In which case, the equation $a = bq + r$ holds.

If 9 slices were divided among 3 people instead of 4, then each would receive 3 and no slice would be left over, which means that the remainder would be zero, leading to the conclusion that 3 *evenly divides* 9, or that 3 *[divides](https://en.wikipedia.org/wiki/Divides)* 9.

Euclidean division can also be extended to negative dividend (or negative divisor) using the same formula; for example −9 = 4 × (−3) + 3, which means that −9 divided by 4 is −3 with remainder 3.

## Examples

- If *a* = 7 and *b* = 3, then *q* = 2 and *r* = 1, since 7 = 3 × 2 + 1.
- If *a* = 7 and *b* = −3, then *q* = −2 and *r* = 1, since 7 = −3 × (−2) + 1.
- If *a* = −7 and *b* = 3, then *q* = −3 and *r* = 2, since −7 = 3 × (−3) + 2.
- If *a* = −7 and *b* = −3, then *q* = 3 and *r* = 2, since −7 = −3 × 3 + 2.

## Proof

The following proof of the division theorem relies on the fact that a decreasing sequence of non-negative integers stops eventually. It is separated into two parts: one for existence and another for uniqueness of *$q$* and *$r$*. Other proofs use the [well-ordering principle](Well-ordering_principle.md) (i.e., the assertion that every [non-empty set](https://en.wikipedia.org/wiki/Nonempty_set) of [non-negative integers](https://en.wikipedia.org/wiki/Nonnegative_integers) has a smallest element) to make the reasoning simpler, but have the disadvantage of not providing directly an algorithm for solving the division (see [§ Effectiveness](#Effectiveness) for more).[\[5\]](#cite_note-5)

### Existence

For proving the existence of Euclidean division, one can suppose $b > 0,$ since, if $b < 0,$ the equality $a=bq+r$ can be rewritten $a = (-b)(-q) + r.$ So, if the latter equality is a Euclidean division with $-b > 0,$ the former is also a Euclidean division.

Given $b > 0$ and $a,$ there are integers $q_1$ and $r_1 \ge 0$ such that $a = bq_1 + r_1;$ for example, $q_1 = 0$ and $r_1 = a$ if $a \ge 0,$ and otherwise $q_1 = a$ and $r_1 = a - ab.$

Let $q$ and $r$ be such a pair of numbers for which $r$ is nonnegative and minimal. If $r < b,$ we have Euclidean division. Thus, we have to prove that, if $r \ge b,$ then $r$ is not minimal. Indeed, if $r \ge b,$ one has $a = b(q+1) + (r-b),$ with $0 \le r-b < r,$ and $r$ is not minimal

This proves the existence in all cases. This provides also an [algorithm](https://en.wikipedia.org/wiki/Algorithm) for computing the quotient and the remainder, by starting from $q = 0$ (if $a \ge 0$) and adding $1$ to it until $a-bq < b.$ However, this algorithm is not efficient, since its number of steps is of the order of $a/b$

### Uniqueness

The pair of integers $r$ and $q$ such that $a = bq + r$ is unique, in the sense that there can be no other pair of integers that satisfy the same condition in the Euclidean division theorem. In other words, if we have another division of $a$ by $b$, say $a = bq' + r'$ with $0 \leq r' < |b|$, then we must have that

$q' = q \text{ and } r' = r$.

To prove this statement, we first start with the assumptions that

$0 \leq r < |b|$

$0 \leq r' < |b|$

$a = bq + r$

$a = bq' + r'$

Subtracting the two equations yields

$b(q-q') = r'-r$.

So $b$ is a divisor of $r' - r$. As

$|r'-r| < |b|$

by the above inequalities, one gets

$r' -r = 0$,

and

$b(q-q') = 0$.

Since $b \neq 0$, we get that $r = r'$ and $q= q'$, which proves the uniqueness part of the Euclidean division theorem.

## Effectiveness

In general, an existence proof does not provide an algorithm for computing the existing quotient and remainder, but the above proof does immediately provide an algorithm (see [Division by repeated subtraction](https://en.wikipedia.org/wiki/Division_by_repeated_subtraction)), even though it is not a very efficient one as it requires as many steps as the size of the quotient. This is related to the fact that it uses only additions, subtractions and comparisons of integers, without involving multiplication, nor any particular representation of the integers such as decimal notation.

In terms of decimal notation, [long division](https://en.wikipedia.org/wiki/Long_division) provides a much more efficient algorithm for solving Euclidean divisions. Its generalization to [binary](https://en.wikipedia.org/wiki/Binary_number) and [hexadecimal](https://en.wikipedia.org/wiki/Hexadecimal) notation provides further flexibility and possibility for computer implementation. However, for large inputs, algorithms that reduce division to multiplication, such as [Newton–Raphson division](https://en.wikipedia.org/wiki/Newton–Raphson_division), are usually preferred, because they only need a time which is proportional to the time of the multiplication needed to verify the result—independently of the [multiplication algorithm](https://en.wikipedia.org/wiki/Multiplication_algorithm) which is used (for more, see [Fast division methods](https://en.wikipedia.org/wiki/Fast_division_methods)).

## Variants

The Euclidean division admits a number of variants, some of which are listed below.

### Other intervals for the remainder

In Euclidean division with d as divisor, the remainder is supposed to belong to the [interval](https://en.wikipedia.org/wiki/Interval_(mathematics)) \[0, *d*) of length \|*d*\|. Any other interval of the same length may be used. More precisely, given integers $m$, $a$, $d$ with $m>0$, there exist unique integers $q$ and $r$ with $d \le r < m+d$ such that $a = mq+r$.

In particular, if $d=- \left\lfloor \frac{m}{2} \right\rfloor$ then $- \left\lfloor \frac{m}{2} \right\rfloor  \le r < m-\left\lfloor \frac{m}{2} \right\rfloor$ . This division is called the *centered division*, and its remainder $r$ is called the *centered remainder* or the *least absolute remainder*.

This is used for approximating [real numbers](https://en.wikipedia.org/wiki/Real_number): Euclidean division defines [truncation](https://en.wikipedia.org/wiki/Truncation), and centered division defines [rounding](https://en.wikipedia.org/wiki/Rounding).

### Montgomery division

Given integers $a$, $m$ and $R,$ with $m >0$ and $\gcd(R,m) =1,$ let $R^{-1}$ be the [modular multiplicative inverse](https://en.wikipedia.org/wiki/Modular_multiplicative_inverse) of $R$ (i.e., $0<R^{-1}<m$ with $R^{-1}R-1$ being a multiple of $m$), then there exist unique integers $q$ and $r$ with $0 \le r < m$ such that $a = mq+R^{-1} \cdot r$. This result generalizes Hensel's odd division (1900).[\[6\]](#cite_note-6)

The value $r$ is the *N*-residue defined in [Montgomery reduction](https://en.wikipedia.org/wiki/Montgomery_reduction).

## In Euclidean domains

[Euclidean domains](https://en.wikipedia.org/wiki/Euclidean_domain) (also known as **Euclidean rings**)[\[7\]](#cite_note-Rot06-7) are defined as [integral domains](https://en.wikipedia.org/wiki/Integral_domain) which support the following generalization of Euclidean division:

Given an element $a$ and a non-zero element $b$ in a Euclidean domain $R$ equipped with a **Euclidean function** $d$ (also known as a **Euclidean valuation**[\[8\]](#cite_note-8) or **degree function**[\[7\]](#cite_note-Rot06-7)), there exist $q$ and $r$ in $R$ such that $a = bq + r$ and either $r = 0$ or $d(r) < d(b)$.

Uniqueness of $q$ and $r$ is not required.[\[1\]](#cite_note-:1-1) It occurs only in exceptional cases, typically for [univariate polynomials](https://en.wikipedia.org/wiki/Univariate_polynomial), and for integers, if the further condition $r \geq 0$ is added.

Examples of Euclidean domains include [fields](https://en.wikipedia.org/wiki/Field_(mathematics)), [polynomial rings](https://en.wikipedia.org/wiki/Polynomial_ring) in one variable over a field, and the [Gaussian integers](https://en.wikipedia.org/wiki/Gaussian_integers). The Euclidean division of polynomials has been the object of specific developments.

## See also

- [Euclid's lemma](https://en.wikipedia.org/wiki/Euclid's_lemma)
- [Euclidean algorithm](Euclidean_algorithm.md)

## References

### Citations

1.  <span id="cite_note-:1-1">[1](#cite_ref-:1_1-0) [2](#cite_ref-:1_1-1) ["Division and Euclidean algorithms"](https://web.archive.org/web/20210506140331/http://www-groups.mcs.st-andrews.ac.uk/~john/MT4517/Lectures/L6.html). *www-groups.mcs.st-andrews.ac.uk*. Archived from [the original](http://www-groups.mcs.st-andrews.ac.uk/~john/MT4517/Lectures/L6.html) on 2021-05-06. Retrieved 2019-11-15.</span>
2.  <span id="cite_note-2">[↑](#cite_ref-2) ["What is modular arithmetic?"](https://www.khanacademy.org/computing/computer-science/cryptography/modarithmetic/a/what-is-modular-arithmetic). *Khan Academy*. Retrieved 2019-11-15.</span>
3.  <span id="cite_note-3">[↑](#cite_ref-3) ["Fun With Modular Arithmetic – BetterExplained"](https://betterexplained.com/articles/fun-with-modular-arithmetic/). *betterexplained.com*. Retrieved 2019-11-15.</span>
4.  <span id="cite_note-4">[↑](#cite_ref-4) Burton, David M. (2010). *Elementary Number Theory*. McGraw-Hill. pp. 17–19. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-07-338314-9](https://en.wikipedia.org/wiki/Special:BookSources/978-0-07-338314-9).</span>
5.  <span id="cite_note-5">[↑](#cite_ref-5) Durbin, John R. (1992). [*Modern Algebra : an Introduction*](http://www.wiley.com/WileyCDA/WileyTitle/productCd-EHEP000258.html) (3rd ed.). New York: Wiley. p. 63. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-471-51001-7](https://en.wikipedia.org/wiki/Special:BookSources/0-471-51001-7).</span>
6.  <span id="cite_note-6">[↑](#cite_ref-6) Haining Fan; Ming Gu; Jiaguang Sun; Kwok-Yan Lam (2012). "Obtaining More Karatsuba-Like Formulae over the Binary Field". *IET Information Security*. **6** (1): 14–19. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1049/iet-ifs.2010.0114](https://doi.org/10.1049%2Fiet-ifs.2010.0114).</span>
7.  <span id="cite_note-Rot06-7">[1](#cite_ref-Rot06_7-0) [2](#cite_ref-Rot06_7-1) [Rotman 2006](#CITEREFRotman2006), p. 267</span>
8.  <span id="cite_note-8">[↑](#cite_ref-8) [Fraleigh 1993](#CITEREFFraleigh1993), p. 376</span>

### Works cited

- Fraleigh, John B. (1993), *A First Course in Abstract Algebra* (5th ed.), Addison-Wesley, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-201-53467-2](https://en.wikipedia.org/wiki/Special:BookSources/978-0-201-53467-2)
- Rotman, Joseph J. (2006), *A First Course in Abstract Algebra with Applications* (3rd ed.), Prentice-Hall, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-13-186267-8](https://en.wikipedia.org/wiki/Special:BookSources/978-0-13-186267-8)
