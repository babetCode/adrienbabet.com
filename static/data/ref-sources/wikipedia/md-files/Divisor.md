---
title: "Divisor"
source: https://en.wikipedia.org/wiki/Divisor
revision: 1385739225
permalink: https://en.wikipedia.org/w/index.php?oldid=1385739225
last_modified: 2026-11-15T00:40:50Z
license: CC BY-SA 4.0 (Wikipedia contributors)
---

![The divisors of 10 illustrated with Cuisenaire rods : 1, 2, 5, and 10](https://thumb.wikimedia.org/wikipedia/commons/thumb/b/b0/Cuisenaire_ten.JPG/250px-Cuisenaire_ten.JPG)

In [mathematics](https://en.wikipedia.org/wiki/Mathematics), a **divisor** of an [integer](Integer.md) $n,$ also called a **factor** of $n,$ is an integer $m$ that may be multiplied by some integer to produce $n.$[\[1\]](#cite_note-FOOTNOTETanton2005185-1) In this case, one also says that $n$ is a *[multiple](https://en.wikipedia.org/wiki/Multiple_(mathematics))* of $m.$ An integer $n$ is **divisible** or **evenly divisible** by another integer $m$ if $m$ is a divisor of $n$; this implies dividing $n$ by $m$ leaves no remainder.

The concept of a divisor is extended, with the same definition, to elements of any [ring](https://en.wikipedia.org/wiki/Ring_(mathematics)); see [Divisibility (ring theory)](https://en.wikipedia.org/wiki/Divisibility_(ring_theory)).

## Definition

An [integer](Integer.md) $n$ is divisible by a nonzero integer $m$ if there exists an integer $k$ such that $n=km.$ This is written as

$m\mid n.$

This may be read as that $m$ divides $n,$ $m$ is a divisor of $n,$ $m$ is a factor of $n,$ or $n$ is a multiple of $m.$ If $m$ does not divide $n,$ then the notation is $m\nmid n.$[\[2\]](#cite_note-FOOTNOTEHardyWright19601-2)[\[3\]](#cite_note-FOOTNOTENivenZuckermanMontgomery19914-3)

There are two conventions, distinguished by whether $m$ is permitted to be zero:

- With the convention without an additional constraint on $m,$ $m \mid 0$ for every integer $m.$[\[3\]](#cite_note-FOOTNOTENivenZuckermanMontgomery19914-3)[\[4\]](#cite_note-FOOTNOTEDurbin200957Chapter_III_Section_10-4)
- With the convention that $m$ be nonzero, $m \mid 0$ for every nonzero integer $m.$[\[2\]](#cite_note-FOOTNOTEHardyWright19601-2)[\[5\]](#cite_note-FOOTNOTESims198442-5)[\[6\]](#cite_note-6)

## General

Divisors can be [negative](https://en.wikipedia.org/wiki/Negative_number) as well as positive, although often the term is restricted to positive divisors. For example, there are six divisors of 4; they are 1, 2, 4, −1, −2, and −4, but only the positive ones (1, 2, and 4) would usually be mentioned.

1 and −1 divide (are divisors of) every integer. Every integer (and its negation) is a divisor of itself. Integers divisible by 2 are called [even](https://en.wikipedia.org/wiki/Even_and_odd_numbers), and integers not divisible by 2 are called [odd](https://en.wikipedia.org/wiki/Even_and_odd_numbers).

1, −1, $n$ and $-n$ are known as the **trivial divisors** of $n.$ A divisor of $n$ that is not a trivial divisor is known as a **non-trivial divisor** (or strict divisor[\[7\]](#cite_note-7)). A nonzero integer with at least one non-trivial divisor is known as a [composite number](https://en.wikipedia.org/wiki/Composite_number), while the [units](https://en.wikipedia.org/wiki/Unit_(ring_theory)) −1 and 1 and [prime numbers](Prime_number.md) have no non-trivial divisors.

There are [divisibility rules](https://en.wikipedia.org/wiki/Divisibility_rule) that allow one to recognize certain divisors of a number from the number's digits.

## Examples

![Plot of the number of divisors of integers from 1 to 1000. Prime numbers have exactly 2 divisors, and highly composite numbers are in bold.](https://thumb.wikimedia.org/wikipedia/commons/thumb/6/60/Highly_composite_numbers.svg/250px-Highly_composite_numbers.svg.png)

- 7 is a divisor of 42 because $7\times 6=42,$ so we can say $7\mid 42.$ It can also be said that 42 is divisible by 7, 42 is a [multiple](https://en.wikipedia.org/wiki/Multiple_(mathematics)) of 7, 7 divides 42, or 7 is a factor of 42.
- The non-trivial divisors of 6 are 2, −2, 3, −3.
- The positive divisors of 42 are 1, 2, 3, 6, 7, 14, 21, 42.
- The [set](https://en.wikipedia.org/wiki/Set_(mathematics)) of all positive divisors of 60, $A=\{1,2,3,4,5,6,10,12,15,20,30,60\},$ [partially ordered](https://en.wikipedia.org/wiki/Partially_ordered_set) by divisibility, has the [Hasse diagram](https://en.wikipedia.org/wiki/Hasse_diagram):

![](https://thumb.wikimedia.org/wikipedia/commons/thumb/a/a5/Lattice_of_the_divisibility_of_60%3B_factors.svg/500px-Lattice_of_the_divisibility_of_60%3B_factors.svg.png)

## Further notions and facts

There are some elementary rules:

- If $a \mid b$ and $b \mid c,$ then $a \mid c;$ that is, divisibility is a [transitive relation](https://en.wikipedia.org/wiki/Transitive_relation).
- If $a \mid b$ and $b \mid a,$ then $a = b$ or $a = -b.$ (That is, $a$ and $b$ are [associates](https://en.wikipedia.org/wiki/Divisibility_(ring_theory)).)
- If $a \mid b$ and $a \mid c,$ then $a \mid (b + c)$ holds, as does $a \mid (b - c).$[\[a\]](#cite_note-8) However, if $a \mid b$ and $c \mid b,$ then $(a + c) \mid b$ does *not* always hold (for example, $2\mid6$ and $3 \mid 6$ but 5 does not divide 6).
- $a \mid b \iff ac \mid bc$ for nonzero $c$. This follows immediately from writing $ka = b \iff kac = bc$.

If $a \mid bc,$ and $\gcd(a, b) = 1,$ then $a \mid c.$[\[b\]](#cite_note-9) This is called [Euclid's lemma](https://en.wikipedia.org/wiki/Euclid's_lemma).

If $p$ is a prime number and $p \mid ab$ then $p \mid a$ or $p \mid b.$

A positive divisor of $n$ that is different from $n$ is called a **<span id="proper_divisor"></span>proper divisor** or an **<span id="aliquot_part"></span>aliquot part** of $n$ (for example, the proper divisors of 6 are 1, 2, and 3). A number that does not evenly divide $n$ but leaves a remainder is sometimes called an **<span id="aliquant_part"></span>aliquant part** of $n.$

An integer $n > 1$ whose only proper divisor is 1 is called a [prime number](Prime_number.md). Equivalently, a prime number is a positive integer that has exactly two positive factors: 1 and itself.

Any positive divisor of $n$ is a product of [prime divisors](https://en.wikipedia.org/wiki/Prime_factor) of $n$, each raised to some power. This is a consequence of the [fundamental theorem of arithmetic](https://en.wikipedia.org/wiki/Fundamental_theorem_of_arithmetic).

A number $n$ is said to be [perfect](https://en.wikipedia.org/wiki/Perfect_number) if it equals the sum of its proper divisors, [deficient](https://en.wikipedia.org/wiki/Deficient_number) if the sum of its proper divisors is less than $n,$ and [abundant](https://en.wikipedia.org/wiki/Abundant_number) if this sum exceeds $n.$

The total number of positive divisors of $n$ is a [multiplicative function](https://en.wikipedia.org/wiki/Multiplicative_function) $d(n),$ meaning that when two numbers $m$ and $n$ are [relatively prime](https://en.wikipedia.org/wiki/Relatively_prime), then $d(mn)=d(m)\times d(n).$ For instance, $d(42) = 8 = 2 \times 2 \times 2 = d(2) \times d(3) \times d(7)$; the eight divisors of 42 are 1, 2, 3, 6, 7, 14, 21 and 42. However, the number of positive divisors is not a totally multiplicative function: if the two numbers $m$ and $n$ share a common divisor, then it might not be true that $d(mn)=d(m)\times d(n).$ The sum of the positive divisors of $n$ is another multiplicative function $\sigma (n)$ (for example, $\sigma (42) = 96 = 3 \times 4 \times 8 = \sigma (2) \times \sigma (3) \times \sigma (7) = 1+2+3+6+7+14+21+42$). Both of these functions are examples of [divisor functions](https://en.wikipedia.org/wiki/Divisor_function).

<span id="number_of_divisors_formula"></span>If the [prime factorization](https://en.wikipedia.org/wiki/Prime_factorization) of $n$ is given by

$n = p_1^{\nu_1} \, p_2^{\nu_2} \cdots p_k^{\nu_k}$

then the number of positive divisors of $n$ is

$d(n) = (\nu_1 + 1) (\nu_2 + 1) \cdots (\nu_k + 1),$

and each of the divisors has the form

$p_1^{\mu_1} \, p_2^{\mu_2} \cdots p_k^{\mu_k}$

where $0 \le \mu_i \le \nu_i$ for each $1 \le i \le k.$

For every natural $n,$ $d(n) < 2 \sqrt{n}.$

Also,[\[8\]](#cite_note-FOOTNOTEHardyWright1960264Theorem_320-10)

$d(1)+d(2)+ \cdots +d(n) = n \ln n + (2 \gamma -1) n + O(\sqrt{n}),$

where $\gamma$ is [Euler–Mascheroni constant](https://en.wikipedia.org/wiki/Euler–Mascheroni_constant). One interpretation of this result is that a randomly chosen positive integer *n* has an average number of divisors of about $\ln n.$ However, this is a result from the contributions of [numbers with "abnormally many" divisors](https://en.wikipedia.org/wiki/Highly_composite_number).

## Division lattice

In definitions that allow the divisor to be 0, the relation of divisibility turns the set $\mathbb{N}$ of [non-negative](https://en.wikipedia.org/wiki/Non-negative) integers into a [partially ordered set](https://en.wikipedia.org/wiki/Partially_ordered_set) that is a [complete distributive lattice](https://en.wikipedia.org/wiki/Lattice_(order)). The largest element of this lattice is 0 and the smallest is 1. The meet operation **∧** is given by the [greatest common divisor](Greatest_common_divisor.md) and the join operation **∨** by the [least common multiple](https://en.wikipedia.org/wiki/Least_common_multiple). This lattice is isomorphic to the [dual](https://en.wikipedia.org/wiki/Duality_(order_theory)) of the [lattice of subgroups](https://en.wikipedia.org/wiki/Lattice_of_subgroups) of the infinite [cyclic group](https://en.wikipedia.org/wiki/Cyclic_group) Z.

## See also

- [Arithmetic functions](https://en.wikipedia.org/wiki/Arithmetic_functions)
- [Euclidean algorithm](Euclidean_algorithm.md)
- [Fraction (mathematics)](https://en.wikipedia.org/wiki/Fraction_(mathematics))
- [Integer factorization](https://en.wikipedia.org/wiki/Integer_factorization)
- [Table of divisors](https://en.wikipedia.org/wiki/Table_of_divisors) – A table of prime and non-prime divisors for 1–1000
- [Table of prime factors](https://en.wikipedia.org/wiki/Table_of_prime_factors) – A table of prime factors for 1–1000
- [Unitary divisor](https://en.wikipedia.org/wiki/Unitary_divisor)

## Notes

1.  <span id="cite_note-8">[↑](#cite_ref-8) $a \mid b,\, a \mid c$ $\Rightarrow \exists j\colon ja=b,\, \exists k\colon ka=c$ $\Rightarrow \exists j,k\colon (j+k)a=b+c$ $\Rightarrow a \mid (b+c).$ Similarly, $a \mid b,\, a \mid c$ $\Rightarrow \exists j\colon ja=b,\, \exists k\colon ka=c$ $\Rightarrow \exists j,k\colon (j-k)a=b-c$ $\Rightarrow a \mid (b-c).$</span>
2.  <span id="cite_note-9">[↑](#cite_ref-9) $\gcd$ refers to the [greatest common divisor](Greatest_common_divisor.md).</span>

## Citations

1.  <span id="cite_note-FOOTNOTETanton2005185-1">[↑](#cite_ref-FOOTNOTETanton2005185_1-0) [Tanton 2005](#CITEREFTanton2005), p. 185</span>
2.  <span id="cite_note-FOOTNOTEHardyWright19601-2">[1](#cite_ref-FOOTNOTEHardyWright19601_2-0) [2](#cite_ref-FOOTNOTEHardyWright19601_2-1) [Hardy & Wright 1960](#CITEREFHardyWright1960), p. 1</span>
3.  <span id="cite_note-FOOTNOTENivenZuckermanMontgomery19914-3">[1](#cite_ref-FOOTNOTENivenZuckermanMontgomery19914_3-0) [2](#cite_ref-FOOTNOTENivenZuckermanMontgomery19914_3-1) [Niven, Zuckerman & Montgomery 1991](#CITEREFNivenZuckermanMontgomery1991), p. 4</span>
4.  <span id="cite_note-FOOTNOTEDurbin200957Chapter_III_Section_10-4">[↑](#cite_ref-FOOTNOTEDurbin200957Chapter_III_Section_10_4-0) [Durbin (2009)](#CITEREFDurbin2009), p. 57, Chapter III Section 10</span>
5.  <span id="cite_note-FOOTNOTESims198442-5">[↑](#cite_ref-FOOTNOTESims198442_5-0) [Sims 1984](#CITEREFSims1984), p. 42</span>
6.  <span id="cite_note-6">[↑](#cite_ref-6) ["Western University (Canada), Department of Computer Science (By Alexander Brandt, © Copyright 2022)"](https://www.csd.uwo.ca/~abrandt5/teaching/DiscreteStructures/Chapter4/div-mod.html).</span>
7.  <span id="cite_note-7">[↑](#cite_ref-7) ["FoCaLiZe and Dedukti to the Rescue for Proof Interoperability by Raphael Cauderlier and Catherine Dubois"](https://perso.crans.org/cauderlier/org/ITP17_draft.pdf) (PDF).</span>
8.  <span id="cite_note-FOOTNOTEHardyWright1960264Theorem_320-10">[↑](#cite_ref-FOOTNOTEHardyWright1960264Theorem_320_10-0) [Hardy & Wright 1960](#CITEREFHardyWright1960), p. 264, Theorem 320</span>

## References

- Durbin, John R. (2009). [*Modern Algebra: An Introduction*](https://books.google.com/books?id=dnDJDwAAQBAJ) (6th ed.). New York: Wiley. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0470-38443-5](https://en.wikipedia.org/wiki/Special:BookSources/978-0470-38443-5).
- [Guy, Richard K.](https://en.wikipedia.org/wiki/Richard_K._Guy) (2004), *Unsolved Problems in Number Theory* (3rd ed.), [Springer Verlag](https://en.wikipedia.org/wiki/Springer_Verlag), [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-387-20860-7](https://en.wikipedia.org/wiki/Special:BookSources/0-387-20860-7); section B
- [Hardy, G. H.](https://en.wikipedia.org/wiki/G._H._Hardy); Wright, E. M. (1960). [*An Introduction to the Theory of Numbers*](https://archive.org/details/introductiontoth00hard) (4th ed.). Oxford University Press.
- Herstein, I. N. (1986), *Abstract Algebra*, New York: Macmillan Publishing Company, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-02-353820-1](https://en.wikipedia.org/wiki/Special:BookSources/0-02-353820-1)
- [Niven, Ivan](https://en.wikipedia.org/wiki/Ivan_M._Niven); Zuckerman, Herbert S.; [Montgomery, Hugh L.](https://en.wikipedia.org/wiki/Hugh_Lowell_Montgomery) (1991). *An Introduction to the Theory of Numbers* (5th ed.). [John Wiley & Sons](https://en.wikipedia.org/wiki/John_Wiley_&_Sons). [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-471-62546-9](https://en.wikipedia.org/wiki/Special:BookSources/0-471-62546-9).
- [Øystein Ore](https://en.wikipedia.org/wiki/Øystein_Ore), Number Theory and its History, McGraw–Hill, NY, 1944 (and Dover reprints).
- Sims, Charles C. (1984), *Abstract Algebra: A Computational Approach*, New York: John Wiley & Sons, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-471-09846-9](https://en.wikipedia.org/wiki/Special:BookSources/0-471-09846-9)
- Tanton, James (2005). *Encyclopedia of mathematics*. New York: Facts on File. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-8160-5124-0](https://en.wikipedia.org/wiki/Special:BookSources/0-8160-5124-0). [OCLC](https://en.wikipedia.org/wiki/OCLC_(identifier)) [56057904](https://search.worldcat.org/oclc/56057904).
