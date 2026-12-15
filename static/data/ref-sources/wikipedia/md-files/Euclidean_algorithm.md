---
title: "Euclidean algorithm"
source: https://en.wikipedia.org/wiki/Euclidean_algorithm
revision: 1389419069
permalink: https://en.wikipedia.org/w/index.php?oldid=1389419069
last_modified: 2026-12-03T16:07:06Z
license: CC BY-SA 4.0 (Wikipedia contributors)
---

![Euclid's method for finding the greatest common divisor (GCD) of two starting lengths BA and DC, both defined to be multiples of a common "unit" length. The length DC being shorter, it is used to "measure" BA, but only once because the remainder EA is less than DC. EA now measures (twice) the shorter length DC, with remainder FC shorter than EA. Then FC measures (three times) length EA. Because there is no remainder, the process ends with FC being the GCD. On the right Nicomachus 's example with numbers 49 and 21 resulting in their GCD of 7 (derived from Heath 1908:300).](https://thumb.wikimedia.org/wikipedia/commons/thumb/9/96/Euclid%27s_algorithm_Book_VII_Proposition_2_3.svg/330px-Euclid%27s_algorithm_Book_VII_Proposition_2_3.svg.png)

In [mathematics](https://en.wikipedia.org/wiki/Mathematics), the **Euclidean algorithm**,[\[note 1\]](#cite_note-1) or **Euclid's algorithm**, is an efficient method for computing the [greatest common divisor](Greatest_common_divisor.md) (GCD) of two [integers](https://en.wikipedia.org/wiki/Integers), the largest number that divides them both without a [remainder](https://en.wikipedia.org/wiki/Remainder). It is named after the ancient Greek [mathematician](https://en.wikipedia.org/wiki/Mathematician) [Euclid](https://en.wikipedia.org/wiki/Euclid), who first described it in [his *Elements*](https://en.wikipedia.org/wiki/Euclid's_Elements) (<span class="abbr">c.</span> 300 BC). It is an example of an *[algorithm](https://en.wikipedia.org/wiki/Algorithm)*, and is one of the oldest algorithms in common use. It can be used to reduce [fractions](https://en.wikipedia.org/wiki/Fraction_(mathematics)) to their [simplest form](https://en.wikipedia.org/wiki/Irreducible_fraction), and is a part of many other number-theoretic and cryptographic calculations.

The Euclidean algorithm is based on the principle that the greatest common divisor of two numbers does not change if the larger number is replaced by its difference with the smaller number. For example, 21 is the GCD of 252 and 105 (as 252 = 21 × 12 and 105 = 21 × 5), and the same number 21 is also the GCD of 105 and 252 − 105 = 147. Since this replacement reduces the larger of the two numbers, repeating this process gives successively smaller pairs of numbers until the two numbers become equal. When that occurs, that number is the GCD of the original two numbers. By [reversing the steps](#Bézout's_identity) or using the [extended Euclidean algorithm](https://en.wikipedia.org/wiki/Extended_Euclidean_algorithm), the GCD can be expressed as a [linear combination](Linear_combination.md) of the two original numbers, that is the sum of the two numbers, each multiplied by an [integer](Integer.md) (for example, 21 = 5 × 105 + (−2) × 252). The fact that the GCD can always be expressed in this way is known as [Bézout's identity](https://en.wikipedia.org/wiki/Bézout's_identity).

The version of the Euclidean algorithm described above—which follows Euclid's original presentation—may require many subtraction steps to find the GCD when one of the given numbers is much bigger than the other. A more efficient version of the algorithm shortcuts these steps, instead replacing the larger of the two numbers by its remainder when divided by the smaller of the two (with this version, the algorithm stops when reaching a zero remainder). With this improvement, the algorithm never requires more steps than five times the number of digits (base 10) of the smaller integer. This was proven by [Gabriel Lamé](https://en.wikipedia.org/wiki/Gabriel_Lamé) in 1844 ([Lamé's Theorem](https://en.wikipedia.org/wiki/Lamé’s_Theorem)),[\[1\]](#cite_note-2)[\[2\]](#cite_note-3) and marks the beginning of [computational complexity theory](https://en.wikipedia.org/wiki/Computational_complexity_theory). Additional methods for improving the algorithm's efficiency were developed in the 20th century.

The Euclidean algorithm has many theoretical and practical applications. It is used for reducing [fractions](https://en.wikipedia.org/wiki/Fraction_(mathematics)) to their [simplest form](https://en.wikipedia.org/wiki/Irreducible_fraction) and for performing [division](https://en.wikipedia.org/wiki/Division_(mathematics)) in [modular arithmetic](https://en.wikipedia.org/wiki/Modular_arithmetic). Computations using this algorithm form part of the [cryptographic protocols](https://en.wikipedia.org/wiki/Cryptographic_protocol) that are used to secure [internet](https://en.wikipedia.org/wiki/Internet) communications, and in methods for breaking these cryptosystems by [factoring large composite numbers](https://en.wikipedia.org/wiki/Integer_factorization). The Euclidean algorithm may be used to solve [Diophantine equations](https://en.wikipedia.org/wiki/Diophantine_equation), such as finding numbers that satisfy multiple congruences according to the [Chinese remainder theorem](https://en.wikipedia.org/wiki/Chinese_remainder_theorem), to construct [continued fractions](https://en.wikipedia.org/wiki/Simple_continued_fraction), and to find accurate [rational approximations](https://en.wikipedia.org/wiki/Diophantine_approximation) to real numbers. Finally, it can be used as a basic tool for proving theorems in [number theory](https://en.wikipedia.org/wiki/Number_theory) such as [Lagrange's four-square theorem](https://en.wikipedia.org/wiki/Lagrange's_four-square_theorem) and the [uniqueness of prime factorizations](https://en.wikipedia.org/wiki/Fundamental_theorem_of_arithmetic).

The original algorithm was described only for natural numbers and geometric lengths (real numbers), but the algorithm was generalized in the 19th century to other types of numbers, such as [Gaussian integers](https://en.wikipedia.org/wiki/Gaussian_integer) and [polynomials](https://en.wikipedia.org/wiki/Polynomial) of one variable. This led to modern [abstract algebraic](https://en.wikipedia.org/wiki/Abstract_algebra) notions such as [Euclidean domains](https://en.wikipedia.org/wiki/Euclidean_domain).

## Background: greatest common divisor

The Euclidean algorithm calculates the greatest common divisor (GCD) of two [natural numbers](https://en.wikipedia.org/wiki/Natural_number) a and b. The greatest common divisor g is the largest natural number that divides both a and b without leaving a remainder. Synonyms for GCD include *greatest common factor* (GCF), *highest common factor* (HCF), *highest common divisor* (HCD), and *greatest common measure* (GCM). The greatest common divisor is often written as gcd(*a*, *b*) or, more simply, as (*a*, *b*),[\[3\]](#cite_note-4) although the latter notation is ambiguous, also used for concepts such as an [ideal](https://en.wikipedia.org/wiki/Ideal_(ring_theory)) in the [ring of integers](https://en.wikipedia.org/wiki/Ring_of_integers), which is closely related to GCD.

If gcd(*a*, *b*) = 1, then a and b are said to be [coprime](https://en.wikipedia.org/wiki/Coprime_integers) (or relatively prime).[\[4\]](#cite_note-5) This property does not imply that a or b are themselves [prime numbers](Prime_number.md).[\[5\]](#cite_note-6) For example, 6 and 35 factor as 6 = 2 × 3 and 35 = 5 × 7, so they are not prime, but their prime factors are different, so 6 and 35 are coprime, with no common factors other than 1.

![A 24×60 rectangle is covered with ten 12×12 square tiles, where 12 is the GCD of 24 and 60. More generally, an a × b rectangle can be covered with square tiles of side-length c only if c is a common divisor of a and b .](https://thumb.wikimedia.org/wikipedia/commons/thumb/7/74/24x60.svg/250px-24x60.svg.png)

Let *g* = gcd(*a*, *b*). Since a and b are both multiples of g, they can be written *a* = *mg* and *b* = *ng*, and there is no larger number *G* \> *g* for which this is true. The natural numbers m and n must be coprime, since any common factor could be factored out of m and n to make g greater. Thus, any other number c that divides both a and b must also divide g. The greatest common divisor g of a and b is the unique (positive) common divisor of a and b that is divisible by any other common divisor c.[\[6\]](#cite_note-7)

The greatest common divisor can be visualized as follows.[\[7\]](#cite_note-8) Consider a rectangular area a by b, and any common divisor c that divides both a and b exactly. The sides of the rectangle can be divided into segments of length c, which divides the rectangle into a grid of squares of side length c. The GCD g is the largest value of c for which this is possible. For illustration, a 24×60 rectangular area can be divided into a grid of: 1×1 squares, 2×2 squares, 3×3 squares, 4×4 squares, 6×6 squares or 12×12 squares. Therefore, 12 is the GCD of 24 and 60. A 24×60 rectangular area can be divided into a grid of 12×12 squares, with two squares along one edge (24/12 = 2) and five squares along the other (60/12 = 5).

The greatest common divisor of two numbers a and b is the product of the prime factors shared by the two numbers, where each prime factor can be repeated as many times as it divides both a and b.[\[8\]](#cite_note-Schroeder_21-9) For example, since 1386 can be factored into 2 × 3 × 3 × 7 × 11, and 3213 can be factored into 3 × 3 × 3 × 7 × 17, the GCD of 1386 and 3213 equals 63 = 3 × 3 × 7, the product of their shared prime factors (with 3 repeated since 3 × 3 divides both). If two numbers have no common prime factors, their GCD is 1 (obtained here as an instance of the [empty product](https://en.wikipedia.org/wiki/Empty_product)); in other words, they are coprime. A key advantage of the Euclidean algorithm is that it can find the GCD efficiently without having to compute the prime factors.[\[9\]](#cite_note-10)[\[10\]](#cite_note-11) [Factorization](https://en.wikipedia.org/wiki/Integer_factorization) of large integers is believed to be a computationally very difficult problem, and the security of many widely used [cryptographic protocols](https://en.wikipedia.org/wiki/Cryptographic_protocol) is based upon its infeasibility.[\[11\]](#cite_note-Schroeder_216-12)

Another definition of the GCD is helpful in advanced mathematics, particularly [ring theory](https://en.wikipedia.org/wiki/Ring_theory).[\[12\]](#cite_note-Leveque_p33-13) The greatest common divisor g of two nonzero numbers a and b is also their smallest positive integral linear combination, that is, the smallest positive number of the form *ua* + *vb* where u and v are integers. The set of all integral linear combinations of a and b is actually the same as the set of all multiples of g (mg, where m is an integer). In modern mathematical language, the [ideal](https://en.wikipedia.org/wiki/Ideal_(ring_theory)) generated by a and b is the ideal generated by g alone (an ideal generated by a single element is called a [principal ideal](https://en.wikipedia.org/wiki/Principal_ideal), and all ideals of the integers are principal ideals). Some properties of the GCD are in fact easier to see with this description, for instance the fact that any common divisor of a and b also divides the GCD (it divides both terms of *ua* + *vb*). The equivalence of this GCD definition with the other definitions is described below.

The GCD of three or more numbers equals the product of the prime factors common to all the numbers,[\[13\]](#cite_note-14) but it can also be calculated by repeatedly taking the GCDs of pairs of numbers.[\[14\]](#cite_note-15) For example,

gcd(*a*, *b*, *c*) = gcd(*a*, gcd(*b*, *c*)) = gcd(gcd(*a*, *b*), *c*) = gcd(gcd(*a*, *c*), *b*).

Thus, Euclid's algorithm, which computes the GCD of two integers, suffices to calculate the GCD of arbitrarily many integers.

## Description

### Procedure

**Compute the Euclidean algorithm step by step**\

a = <span id="calculator-field-x"></span>1071; b = <span id="calculator-field-y"></span>462

a = 119; b = 61 <span id="calculator-field-r0"></span><span id="calculator-field-r1"></span> <span id="calculator-field-curstep"></span>-1 = q<sub>0</sub> × + r<sub>0</sub>\
q<sub>0</sub> = <span id="calculator-field-q2"></span>; r<sub>0</sub> = <span id="calculator-field-r2"></span>\
Since r<sub>0</sub> = 0 the algorithm is finished. Thus **GCD( , ) =** .<span id="calculator-field-colorstep0"></span><span id="calculator-field-colorstep1"></span>

------------------------------------------------------------------------

= q<sub>1</sub> × + r<sub>1</sub>\
q<sub>1</sub> = <span id="calculator-field-q3"></span>; r<sub>1</sub> = <span id="calculator-field-r3"></span>\
Since r<sub>1</sub> = 0 the algorithm is finished. Thus **GCD( , ) =** .<span id="calculator-field-colorstep2"></span><span id="calculator-field-colorstep3"></span>

------------------------------------------------------------------------

= q<sub>2</sub> × + r<sub>2</sub>\
q<sub>2</sub> = <span id="calculator-field-q4"></span>; r<sub>2</sub> = <span id="calculator-field-r4"></span>\
Since r<sub>2</sub> = 0 the algorithm is finished. Thus **GCD( , ) =** .<span id="calculator-field-colorstep4"></span><span id="calculator-field-colorstep5"></span>

------------------------------------------------------------------------

= q<sub>3</sub> × + r<sub>3</sub>\
q<sub>3</sub> = <span id="calculator-field-q5"></span>; r<sub>3</sub> = <span id="calculator-field-r5"></span>\
Since r<sub>3</sub> = 0 the algorithm is finished. Thus **GCD( , ) =** .<span id="calculator-field-colorstep6"></span><span id="calculator-field-colorstep7"></span>

------------------------------------------------------------------------

= q<sub>4</sub> × + r<sub>4</sub>\
q<sub>4</sub> = <span id="calculator-field-q6"></span>; r<sub>4</sub> = <span id="calculator-field-r6"></span>\
Since r<sub>4</sub> = 0 the algorithm is finished. Thus **GCD( , ) =** .<span id="calculator-field-colorstep8"></span><span id="calculator-field-colorstep9"></span>

------------------------------------------------------------------------

= q<sub>5</sub> × + r<sub>5</sub>\
q<sub>5</sub> = <span id="calculator-field-q7"></span>; r<sub>5</sub> = <span id="calculator-field-r7"></span>\
Since r<sub>5</sub> = 0 the algorithm is finished. Thus **GCD( , ) =** .<span id="calculator-field-colorstep10"></span><span id="calculator-field-colorstep11"></span>

------------------------------------------------------------------------

= q<sub>6</sub> × + r<sub>6</sub>\
q<sub>6</sub> = <span id="calculator-field-q8"></span>; r<sub>6</sub> = <span id="calculator-field-r8"></span>\
Since r<sub>6</sub> = 0 the algorithm is finished. Thus **GCD( , ) =** .<span id="calculator-field-colorstep12"></span><span id="calculator-field-colorstep13"></span>

------------------------------------------------------------------------

= q<sub>7</sub> × + r<sub>7</sub>\
q<sub>7</sub> = <span id="calculator-field-q9"></span>; r<sub>7</sub> = <span id="calculator-field-r9"></span>\
Since r<sub>7</sub> = 0 the algorithm is finished. Thus **GCD( , ) =** .<span id="calculator-field-colorstep14"></span><span id="calculator-field-colorstep15"></span>

------------------------------------------------------------------------

= q<sub>8</sub> × + r<sub>8</sub>\
q<sub>8</sub> = <span id="calculator-field-q10"></span>; r<sub>8</sub> = <span id="calculator-field-r10"></span>\
Since r<sub>8</sub> = 0 the algorithm is finished. Thus **GCD( , ) =** .<span id="calculator-field-colorstep16"></span><span id="calculator-field-colorstep17"></span>

------------------------------------------------------------------------

= q<sub>9</sub> × + r<sub>9</sub>\
q<sub>9</sub> = <span id="calculator-field-q11"></span>; r<sub>9</sub> = <span id="calculator-field-r11"></span>\
Since r<sub>9</sub> = 0 the algorithm is finished. Thus **GCD( , ) =** .<span id="calculator-field-colorstep18"></span><span id="calculator-field-colorstep19"></span>

------------------------------------------------------------------------

= q<sub>10</sub> × + r<sub>10</sub>\
q<sub>10</sub> = <span id="calculator-field-q12"></span>; r<sub>10</sub> = <span id="calculator-field-r12"></span>\
Since r<sub>10</sub> = 0 the algorithm is finished. Thus **GCD( , ) =** .<span id="calculator-field-colorstep20"></span><span id="calculator-field-colorstep21"></span> Number is too big for the calculator

Restart Start

The Euclidean algorithm can be thought of as constructing a sequence of non-negative integers that begins with the two given integers $r_{-2} = a$ and $r_{-1} = b$ and will eventually terminate with the integer zero: $\{ r_{-2} = a,\ r_{-1} = b,\ r_0,\ r_1,\ \cdots,\ r_{n-1},\ r_n = 0 \}$ with $r_{k+1} < r_k.$ The integer $r_{n-1}$ will then be the GCD and we can state $\text{gcd}(a,b) = r_{n-1}.$ The algorithm indicates how to construct the intermediate remainders $r_k$ via [division-with-remainder](Euclidean_division.md) on the preceding pair $(r_{k-2},\ r_{k-1})$ by finding an integer quotient $q_k$ so that:

$r_{k-2} = q_k \cdot r_{k-1} + r_k \text{, with } \ r_{k-1} > r_k \geq 0.$

Because the sequence of non-negative integers $\{ r_k \}$ is strictly decreasing, it eventually [must terminate](Well-ordering_principle.md). In other words, since $r_k \ge 0$ for every $k,$ and each $r_k$ is an integer that is strictly smaller than the preceding $r_{k-1},$ there eventually cannot be a non-negative integer smaller than zero, and hence the algorithm must terminate. In fact, the algorithm will always terminate at the *n*th step with $r_n$ equal to zero.[\[15\]](#cite_note-16)

To illustrate, suppose the GCD of 1071 and 462 is requested. The sequence is initially $\{r_{-2} = 1071,\ r_{-1} = 462 \}$ and in order to find $r_0,$ we need to find integers $q_0$ and $r_0 < r_{-1}$ such that:

$1071 = q_0 \cdot 462 + r_0.$

This is the quotient $q_0 = 2$ since $1071 = 2 \cdot 462 + 147.$ This determines $r_0 = 147$ and so the sequence is now $\{1071,\ 462,\ r_0 = 147 \}.$ The next step is to continue the sequence to find $r_1$ by finding integers $q_1$ and $r_1 < r_0$ such that:

$462 = q_1 \cdot 147 + r_1.$

This is the quotient $q_1 = 3$ since $462 = 3 \cdot 147 + 21.$ This determines $r_1 = 21$ and so the sequence is now $\{1071,\ 462,\ 147,\ r_1 = 21 \}.$ The next step is to continue the sequence to find $r_2$ by finding integers $q_2$ and $r_2 < r_1$ such that:

$147 = q_2 \cdot 21 + r_2.$

This is the quotient $q_2 = 7$ since $147 = 7 \cdot 21 + 0.$ This determines $r_2 = 0$ and so the sequence is completed as $\{1071,\ 462,\ 147,\ 21,\ r_2 = 0 \}$ as no further non-negative integer smaller than $0$ can be found. The penultimate remainder $21$ is therefore the requested GCD:

$\text{gcd}(1071,\ 462) = 21.$

We can generalize slightly by dropping any ordering requirement on the initial two values $a$ and $b.$ If $a = b,$ the algorithm may continue and trivially find that $\text{gcd}(a,\ a) = a$ as the sequence of remainders will be $\{a,\ a,\ 0\}.$ If $a < b,$ then we can also continue since $a \equiv 0 \cdot b + a,$ suggesting the next remainder should be $a$ itself, and the sequence is $\{a,\ b,\ a,\ \cdots \}.$ Normally, this would be invalid because it breaks the requirement $r_0 < r_{-1}$ but now we have $a < b$ by construction, so the requirement is automatically satisfied and the Euclidean algorithm can continue as normal. Therefore, dropping any ordering between the first two integers does not affect the conclusion that the sequence must eventually terminate because the next remainder will always satisfy $r_0 < b$ and everything continues as above. The only modifications that need to be made are that $r_{k} < r_{k-1}$ only for $k \ge 0,$ and that the sub-sequence of non-negative integers $\{ r_{k-1} \}$ for $k \ge 0$ is strictly decreasing, therefore excluding $a = r_{-2}$ from both statements.

### Proof of validity

The existence of a step $N$ such that $r_N=0$ follows from the condition $|r_i|<|r_{i-1}|$, for $i\geq1$. This ensures that the algorithm terminates.

The last non-zero remainder $r_{N-1}$ being equal to $\gcd(a,b)$ follows from the following properties of $\gcd$

1\. $\gcd(x,0)=x$, for all $x\neq0$.

In fact, the common divisors of $x$ and $0$ are exactly all the divisors of $x$, of which $x$ itself is the largest.

2\. $\gcd(x,y)=\gcd(y,x-zy)$

In fact, the sets of common divisors of the pairs $(x,y)$ and $(y, x-zy)$ are the same. In particular, the largest of their common divisors are the same.

To see this, assume that $d$ is a common divisor of $x$ and $y$. This means that there are integers $X,Y$ such that $x=dX$ and $y=dY$. It follows that $x-zy=dX-zdY=d(X-zY)$, where $X-zY$ is an integer. Therefore, $d$ is also a divisor of $x-zy$.

Conversely, if $d$ is a common divisor of $x-zy$ and $y$, then there are integers $Z$ and $Y$ such that $x-zy=dZ$ and $y=dY$. From this $x=(x-zy)+zy=dZ+zdY=d(Z+zY)$, where $Z+zY$ is an integer. Therefore, $d$ is also a common divisor of $x$ and $y$.

Now, the Euclidean algorithm starts with the pair $(r_{-2},r_{-1})=(a,b)$ and at each step, the pair of remainders $(r_{k-2},r_{k-1})$ is replaced by $(r_{k-1},r_{k-2}-q_kr_{k-1})=(r_{k-1},r_{k})$. Property 2 shows that the $\gcd$ of the pairs remains invariant. In particular, the $\gcd$ of the first pair $(a,b)$ and the last pair $(r_{N-1},0)$ are the same. Applying Property 1, $\gcd(a,b)=\gcd(r_{N-1},0)=r_{N-1}$.

### Worked example

![Calculation using repeated long division \[ 16 \]](https://thumb.wikimedia.org/wikipedia/commons/thumb/d/d4/Gcd_by_long_division.svg/250px-Gcd_by_long_division.svg.png)

![Subtraction-based animation of the Euclidean algorithm. The initial rectangle has dimensions a = 1071 and b = 462 . Squares of size 462×462 are placed within it leaving a 462×147 rectangle. This rectangle is tiled with 147×147 squares until a 21×147 rectangle is left, which in turn is tiled with 21×21 squares, leaving no uncovered area. The smallest square size, 21 , is the GCD of 1071 and 462 .](https://thumb.wikimedia.org/wikipedia/commons/thumb/1/1c/Euclidean_algorithm_1071_462.gif/250px-Euclidean_algorithm_1071_462.gif)

For illustration, the Euclidean algorithm can be used to find the greatest common divisor of *a* = 1071 and *b* = 462. To begin, multiples of 462 are subtracted from 1071 until the remainder is less than 462. Two such multiples can be subtracted (*q*<sub>0</sub> = 2), leaving a remainder of 147:

1071 = 2 × 462 + 147.

Then multiples of 147 are subtracted from 462 until the remainder is less than 147. Three multiples can be subtracted (*q*<sub>1</sub> = 3), leaving a remainder of 21:

462 = 3 × 147 + 21.

Then multiples of 21 are subtracted from 147 until the remainder is less than 21. Seven multiples can be subtracted (*q*<sub>2</sub> = 7), leaving no remainder:

147 = 7 × 21 + 0.

Since the last remainder is zero, the algorithm ends with 21 as the greatest common divisor of 1071 and 462. This agrees with the gcd(1071, 462) found by prime factorization [above](#Background:_greatest_common_divisor). In tabular form, the steps are:

|  |  |  |
|----|----|----|
| Step *k* | Equation | Quotient and remainder |
| 0 | 1071 = *q*<sub>0</sub> 462 + *r*<sub>0</sub> | *q*<sub>0</sub> = 2 and *r*<sub>0</sub> = 147 |
| 1 | 462 = *q*<sub>1</sub> 147 + *r*<sub>1</sub> | *q*<sub>1</sub> = 3 and *r*<sub>1</sub> = 21 |
| 2 | 147 = *q*<sub>2</sub> 21 + *r*<sub>2</sub> | *q*<sub>2</sub> = 7 and *r*<sub>2</sub> = 0; algorithm ends |

### Visualization

The Euclidean algorithm can be visualized in terms of the tiling analogy given above for the greatest common divisor.[\[17\]](#cite_note-Kimberling_1983-18) Assume that we wish to cover an *a*×*b* rectangle with square tiles exactly, where *a* is the larger of the two numbers. We first attempt to tile the rectangle using *b*×*b* square tiles; however, this leaves an *r*<sub>0</sub>×*b* residual rectangle untiled, where *r*<sub>0</sub> \< *b*. We then attempt to tile the residual rectangle with *r*<sub>0</sub>×*r*<sub>0</sub> square tiles. This leaves a second residual rectangle *r*<sub>1</sub>×*r*<sub>0</sub>, which we attempt to tile using *r*<sub>1</sub>×*r*<sub>1</sub> square tiles, and so on. The sequence ends when there is no residual rectangle, i.e., when the square tiles cover the previous residual rectangle exactly. The length of the sides of the smallest square tile is the GCD of the dimensions of the original rectangle. For example, the smallest square tile in the adjacent figure is 21×21 (shown in red), and 21 is the GCD of 1071 and 462, the dimensions of the original rectangle (shown in green).

### Euclidean division

At every step *k*, the Euclidean algorithm computes a quotient *q*<sub>*k*</sub> and remainder *r*<sub>*k*</sub> from two numbers *r*<sub>*k*−1</sub> and *r*<sub>*k*−2</sub>

*r*<sub>*k*−2</sub> = *q*<sub>*k*</sub> *r*<sub>*k*−1</sub> + *r*<sub>*k*</sub>,

where the *r*<sub>*k*</sub> is non-negative and is strictly less than the [absolute value](https://en.wikipedia.org/wiki/Absolute_value) of *r*<sub>*k*−1</sub>. The theorem which underlies the definition of the [Euclidean division](Euclidean_division.md) ensures that such a quotient and remainder always exist and are unique.[\[18\]](#cite_note-19)

In Euclid's original version of the algorithm, the quotient and remainder are found by repeated subtraction; that is, *r*<sub>*k*−1</sub> is subtracted from *r*<sub>*k*−2</sub> repeatedly until the remainder *r*<sub>*k*</sub> is smaller than *r*<sub>*k*−1</sub>. After that *r*<sub>*k*</sub> and *r*<sub>*k*−1</sub> are exchanged and the process is iterated. Euclidean division reduces all the steps between two exchanges into a single step, which is thus more efficient. Moreover, the quotients are not needed, thus one may replace Euclidean division by the [modulo operation](https://en.wikipedia.org/wiki/Modulo_operation), which gives only the remainder. Thus the iteration of the Euclidean algorithm becomes simply

*r*<sub>*k*</sub> = *r*<sub>*k*−2</sub> mod *r*<sub>*k*−1</sub>.

### Implementations

Implementations of the algorithm may be expressed in [pseudocode](https://en.wikipedia.org/wiki/Pseudocode). For example, the division-based version may be [programmed](https://en.wikipedia.org/wiki/Computer_programming) as[\[19\]](#cite_note-20)

    function gcd(a, b)
        while b ≠ 0
            t := b
            b := a mod b
            a := t
        return a

At the beginning of the *k*th iteration, the variable *b* holds the latest remainder *r*<sub>*k*−1</sub>, whereas the variable *a* holds its predecessor, *r*<sub>*k*−2</sub>. The step *b* := *a* mod *b* is equivalent to the above recursion formula *r*<sub>*k*</sub> ≡ *r*<sub>*k*−2</sub> mod *r*<sub>*k*−1</sub>. The [temporary variable](https://en.wikipedia.org/wiki/Temporary_variable) *t* holds the value of *r*<sub>*k*−1</sub> while the next remainder *r*<sub>*k*</sub> is being calculated. At the end of the loop iteration, the variable *b* holds the remainder *r*<sub>*k*</sub>, whereas the variable *a* holds its predecessor, *r*<sub>*k*−1</sub>.

(If negative inputs are allowed, or if the **`mod`** function may return negative values, the last line must be replaced with **`return abs`**`(a)`.)

In the subtraction-based version, which was Euclid's original version, the remainder calculation (`b := a `**`mod`**` b`) is replaced by repeated subtraction.[\[20\]](#cite_note-21) Contrary to the division-based version, which works with arbitrary integers as input, the subtraction-based version supposes that the input consists of positive integers and stops when *a* = *b*:

    function gcd(a, b)
        while a ≠ b 
            if a > b
                a := a − b
            else
                b := b − a
        return a

The variables *a* and *b* alternate holding the previous remainders *r*<sub>*k*−1</sub> and *r*<sub>*k*−2</sub>. Assume that *a* is larger than *b* at the beginning of an iteration; then *a* equals *r*<sub>*k*−2</sub>, since *r*<sub>*k*−2</sub> \> *r*<sub>*k*−1</sub>. During the loop iteration, *a* is reduced by multiples of the previous remainder *b* until *a* is smaller than *b*. Then *a* is the next remainder *r*<sub>*k*</sub>. Then *b* is reduced by multiples of *a* until it is again smaller than *a*, giving the next remainder *r*<sub>*k*+1</sub>, and so on.

The recursive version[\[21\]](#cite_note-22) is based on the equality of the GCDs of successive remainders and the stopping condition gcd(*r*<sub>*N*−1</sub>, 0) = *r*<sub>*N*−1</sub>.

    function gcd(a, b)
        if b = 0
            return a
        else
            return gcd(b, a mod b)

(As above, if negative inputs are allowed, or if the **`mod`** function may return negative values, the instruction **`return`**` a` must be replaced by **`return max`**`(a, −a)`.)

For illustration, the gcd(1071, 462) is calculated from the equivalent gcd(462, 1071 mod 462) = gcd(462, 147). The latter GCD is calculated from the gcd(147, 462 mod 147) = gcd(147, 21), which in turn is calculated from the gcd(21, 147 mod 21) = gcd(21, 0) = 21.

### Method of least absolute remainders

In another version of Euclid's algorithm, the quotient at each step is increased by one if the resulting negative remainder is smaller in magnitude than the typical positive remainder.[\[22\]](#cite_note-Ore_least_abs_remainders-23)[\[23\]](#cite_note-Stewart_1964-24) Previously, the equation

*r*<sub>*k*−2</sub> = *q*<sub>*k*</sub> *r*<sub>*k*−1</sub> + *r*<sub>*k*</sub>

assumed that \|*r*<sub>*k*−1</sub>\| \> *r*<sub>*k*</sub> \> 0. However, an alternative negative remainder *e*<sub>*k*</sub> can be computed:

*r*<sub>*k*−2</sub> = (*q*<sub>*k*</sub> + 1) *r*<sub>*k*−1</sub> + *e*<sub>*k*</sub>

if *r*<sub>*k*−1</sub> \> 0 or

*r*<sub>*k*−2</sub> = (*q*<sub>*k*</sub> – 1) *r*<sub>*k*−1</sub> + *e*<sub>*k*</sub>

if *r*<sub>*k*−1</sub> \< 0.

If *r*<sub>*k*</sub> is replaced by *e*<sub>*k*</sub>. when \|*e*<sub>*k*</sub>\| \< \|*r*<sub>*k*</sub>\|, then one gets a variant of Euclidean algorithm such that

\|*r*<sub>*k*</sub>\| ≤ \|*r*<sub>*k*−1</sub>\| / 2

at each step.

[Leopold Kronecker](https://en.wikipedia.org/wiki/Leopold_Kronecker) has shown that this version requires the fewest steps of any version of Euclid's algorithm.[\[22\]](#cite_note-Ore_least_abs_remainders-23)[\[23\]](#cite_note-Stewart_1964-24) More generally, it has been proven that, for every input numbers *a* and *b*, the number of steps is minimal if and only if *q*<sub>*k*</sub> is chosen in order that $\left |\frac{r_{k+1}}{r_k}\right |<\frac{1}{\varphi}\sim 0.618,$ where $\varphi$ is the [golden ratio](https://en.wikipedia.org/wiki/Golden_ratio).[\[24\]](#cite_note-25)

## Historical development

![The Euclidean algorithm was probably invented before Euclid , depicted here holding a compass in a painting of about 1474.](https://thumb.wikimedia.org/wikipedia/commons/thumb/9/9e/Euklid.jpg/250px-Euklid.jpg)

The Euclidean algorithm is one of the oldest algorithms in common use.[\[25\]](#cite_note-Knuth,_p._318-26) It appears in [Euclid's *Elements*](https://en.wikipedia.org/wiki/Euclid's_Elements) (c. 300 BC), specifically in Book 7 (Propositions 1–2) and Book 10 (Propositions 2–3). In Book 7, the algorithm is formulated for integers, whereas in Book 10, it is formulated for lengths of line segments. (In modern usage, one would say it was formulated there for [real numbers](https://en.wikipedia.org/wiki/Real_number). But lengths, areas, and volumes, represented as real numbers in modern usage, are not measured in the same units and there is no natural unit of length, area, or volume; the concept of real numbers was unknown at that time.) The latter algorithm is geometrical. The GCD of two lengths *a* and *b* corresponds to the greatest length *g* that measures *a* and *b* evenly; in other words, the lengths *a* and *b* are both integer multiples of the length *g*.

The algorithm was probably not discovered by [Euclid](https://en.wikipedia.org/wiki/Euclid), who compiled results from earlier mathematicians in his *Elements*.[\[26\]](#cite_note-Weil_1983-27)[\[27\]](#cite_note-Jones_1994-28) The mathematician and historian [B. L. van der Waerden](https://en.wikipedia.org/wiki/Bartel_Leendert_van_der_Waerden) suggests that Book 7 derives from a textbook on [number theory](https://en.wikipedia.org/wiki/Number_theory) written by mathematicians in the school of [Pythagoras](https://en.wikipedia.org/wiki/Pythagoras).[\[28\]](#cite_note-van_der_Waerden_1954-29) The algorithm was probably known by [Eudoxus of Cnidus](https://en.wikipedia.org/wiki/Eudoxus_of_Cnidus) (about 375 BC).[\[25\]](#cite_note-Knuth,_p._318-26)[\[29\]](#cite_note-30) The algorithm may even pre-date Eudoxus,[\[30\]](#cite_note-31)[\[31\]](#cite_note-32) judging from the use of the technical term ἀνθυφαίρεσις (*anthyphairesis*, reciprocal subtraction) in works by Euclid and [Aristotle](https://en.wikipedia.org/wiki/Aristotle).[\[32\]](#cite_note-33) Claude Brezinski, following remarks by [Pappus of Alexandria](https://en.wikipedia.org/wiki/Pappus_of_Alexandria), credits the algorithm to [Theaetetus](https://en.wikipedia.org/wiki/Theaetetus_(mathematician)) (c. 417 – c. 369 BC).[\[33\]](#cite_note-34)

Centuries later, Euclid's algorithm was discovered independently both in India and in China,[\[34\]](#cite_note-Stillwell,_p._31-35) primarily to solve [Diophantine equations](https://en.wikipedia.org/wiki/Diophantine_equation) that arose in astronomy and making accurate calendars. In the late 5th century, the Indian mathematician and astronomer [Aryabhata](https://en.wikipedia.org/wiki/Aryabhata) described the algorithm as the "pulverizer",[\[35\]](#cite_note-Tattersall,_p._70-36) perhaps because of its effectiveness in solving Diophantine equations.[\[36\]](#cite_note-37) Although a special case of the [Chinese remainder theorem](https://en.wikipedia.org/wiki/Chinese_remainder_theorem) had already been described in the *[Sunzi Suanjing](https://en.wikipedia.org/wiki/Sunzi_Suanjing)*,[\[37\]](#cite_note-38) the general solution was published by [Qin Jiushao](https://en.wikipedia.org/wiki/Qin_Jiushao) in his 1247 book *Shushu Jiuzhang* (數書九章 *[Mathematical Treatise in Nine Sections](https://en.wikipedia.org/wiki/Mathematical_Treatise_in_Nine_Sections)*).[\[38\]](#cite_note-39) The Euclidean algorithm was first described *numerically* and popularized in Europe in the second edition of [Bachet's](https://en.wikipedia.org/wiki/Claude_Gaspard_Bachet_de_Méziriac) *Problèmes plaisants et délectables* (*Pleasant and enjoyable problems*, 1624).[\[35\]](#cite_note-Tattersall,_p._70-36) In Europe, it was likewise used to solve Diophantine equations and in developing [continued fractions](https://en.wikipedia.org/wiki/Simple_continued_fraction). The [extended Euclidean algorithm](https://en.wikipedia.org/wiki/Extended_Euclidean_algorithm) was published by the English mathematician [Nicholas Saunderson](https://en.wikipedia.org/wiki/Nicholas_Saunderson),[\[39\]](#cite_note-40) who attributed it to [Roger Cotes](https://en.wikipedia.org/wiki/Roger_Cotes) as a method for computing continued fractions efficiently.[\[40\]](#cite_note-41)

In the 19th century, the Euclidean algorithm led to the development of new number systems, such as [Gaussian integers](https://en.wikipedia.org/wiki/Gaussian_integer) and [Eisenstein integers](https://en.wikipedia.org/wiki/Eisenstein_integer). In 1815, [Carl Gauss](https://en.wikipedia.org/wiki/Carl_Friedrich_Gauss) used the Euclidean algorithm to demonstrate unique factorization of [Gaussian integers](https://en.wikipedia.org/wiki/Gaussian_integer), although his work was first published in 1832.[\[41\]](#cite_note-Gauss_1832-42) Gauss mentioned the algorithm in his *[Disquisitiones Arithmeticae](https://en.wikipedia.org/wiki/Disquisitiones_Arithmeticae)* (published 1801), but only as a method for [continued fractions](https://en.wikipedia.org/wiki/Continued_fraction).[\[34\]](#cite_note-Stillwell,_p._31-35) [Peter Gustav Lejeune Dirichlet](https://en.wikipedia.org/wiki/Peter_Gustav_Lejeune_Dirichlet) seems to have been the first to describe the Euclidean algorithm as the basis for much of number theory.[\[42\]](#cite_note-43) Lejeune Dirichlet noted that many results of number theory, such as unique factorization, would hold true for any other system of numbers to which the Euclidean algorithm could be applied.[\[43\]](#cite_note-44) Lejeune Dirichlet's lectures on number theory were edited and extended by [Richard Dedekind](https://en.wikipedia.org/wiki/Richard_Dedekind), who used Euclid's algorithm to study [algebraic integers](https://en.wikipedia.org/wiki/Algebraic_integer), a new general type of number. For example, Dedekind was the first to prove [Fermat's two-square theorem](https://en.wikipedia.org/wiki/Fermat's_theorem_on_sums_of_two_squares) using the unique factorization of Gaussian integers.[\[44\]](#cite_note-45) Dedekind also defined the concept of a [Euclidean domain](https://en.wikipedia.org/wiki/Euclidean_domain), a number system in which a generalized version of the Euclidean algorithm can be defined (as described [below](#Euclidean_domains)). In the closing decades of the 19th century, the Euclidean algorithm gradually became eclipsed by Dedekind's more general theory of [ideals](https://en.wikipedia.org/wiki/Ideal_(ring_theory)).[\[45\]](#cite_note-46)

> "\[The Euclidean algorithm\] is the granddaddy of all algorithms, because it is the oldest nontrivial algorithm that has survived to the present day."

— [Donald Knuth](https://en.wikipedia.org/wiki/Donald_Knuth), *The Art of Computer Programming, Vol. 2: Seminumerical Algorithms*, 2nd edition (1981), p. 318

Other applications of Euclid's algorithm were developed in the 19th century. In 1829, [Charles Sturm](https://en.wikipedia.org/wiki/Jacques_Charles_François_Sturm) showed that the algorithm was useful in the [Sturm chain](https://en.wikipedia.org/wiki/Sturm's_theorem) method for counting the real roots of polynomials in any given interval.[\[46\]](#cite_note-47)

The Euclidean algorithm was the first [integer relation algorithm](https://en.wikipedia.org/wiki/Integer_relation_algorithm), which is a method for finding integer relations between commensurate real numbers. Several novel [integer relation algorithms](https://en.wikipedia.org/wiki/Integer_relation_algorithm) have been developed, such as the algorithm of [Helaman Ferguson](https://en.wikipedia.org/wiki/Helaman_Ferguson) and R.W. Forcade (1979)[\[47\]](#cite_note-48) and the [LLL algorithm](https://en.wikipedia.org/wiki/Lenstra–Lenstra–Lovász_lattice_basis_reduction_algorithm).[\[48\]](#cite_note-49)[\[49\]](#cite_note-50)

In 1969, Cole and Davie developed a two-player game based on the Euclidean algorithm, called *The Game of Euclid*,[\[50\]](#cite_note-51) which has an optimal strategy.[\[51\]](#cite_note-52) The players begin with two piles of *a* and *b* stones. The players take turns removing *m* multiples of the smaller pile from the larger. Thus, if the two piles consist of *x* and *y* stones, where *x* is larger than *y*, the next player can reduce the larger pile from *x* stones to *x* − *my* stones, as long as the latter is a nonnegative integer. The winner is the first player to reduce one pile to zero stones.[\[52\]](#cite_note-53)[\[53\]](#cite_note-54)

## Mathematical applications

### <span id="B.C3.A9zout.27s_identity"></span>Bézout's identity

Bézout's identity states that the greatest common divisor *g* of two integers *a* and *b* can be represented as a linear sum of the original two numbers *a* and *b*.[\[54\]](#cite_note-55) In other words, it is always possible to find integers *s* and *t* such that *g* = *sa* + *tb*.[\[55\]](#cite_note-56)[\[56\]](#cite_note-57)

The integers *s* and *t* can be calculated from the quotients *q*<sub>0</sub>, *q*<sub>1</sub>, etc. by reversing the order of equations in Euclid's algorithm.[\[57\]](#cite_note-58) Beginning with the next-to-last equation, *g* can be expressed in terms of the quotient *q*<sub>*N*−1</sub> and the two preceding remainders, *r*<sub>*N*−2</sub> and *r*<sub>*N*−3</sub>:

*g* = *r*<sub>*N*−1</sub> = *r*<sub>*N*−3</sub> − *q*<sub>*N*−1</sub> *r*<sub>*N*−2</sub>.

Those two remainders can be likewise expressed in terms of their quotients and preceding remainders,

*r*<sub>*N*−2</sub> = *r*<sub>*N*−4</sub> − *q*<sub>*N*−2</sub> *r*<sub>*N*−3</sub> and

*r*<sub>*N*−3</sub> = *r*<sub>*N*−5</sub> − *q*<sub>*N*−3</sub> *r*<sub>*N*−4</sub>.

Substituting these formulae for *r*<sub>*N*−2</sub> and *r*<sub>*N*−3</sub> into the first equation yields *g* as a linear sum of the remainders *r*<sub>*N*−4</sub> and *r*<sub>*N*−5</sub>. The process of substituting remainders by formulae involving their predecessors can be continued until the original numbers *a* and *b* are reached:

*r*<sub>2</sub> = *r*<sub>0</sub> − *q*<sub>2</sub> *r*<sub>1</sub>

*r*<sub>1</sub> = *b* − *q*<sub>1</sub> *r*<sub>0</sub>

*r*<sub>0</sub> = *a* − *q*<sub>0</sub> *b*.

After all the remainders *r*<sub>0</sub>, *r*<sub>1</sub>, etc. have been substituted, the final equation expresses *g* as a linear sum of *a* and *b*, so that *g* = *sa* + *tb*.

The Euclidean algorithm, and thus Bézout's identity, can be generalized to the context of [Euclidean domains](https://en.wikipedia.org/wiki/Euclidean_domain).

### Principal ideals and related problems

Bézout's identity provides yet another definition of the greatest common divisor *g* of two numbers *a* and *b*.[\[12\]](#cite_note-Leveque_p33-13) Consider the set of all numbers *ua* + *vb*, where *u* and *v* are any two integers. Since *a* and *b* are both divisible by *g*, every number in the set is divisible by *g*. In other words, every number of the set is an integer multiple of *g*. This is true for every common divisor of *a* and *b*. However, unlike other common divisors, the greatest common divisor is a member of the set; by Bézout's identity, choosing *u* = *s* and *v* = *t* gives *g*. A smaller common divisor cannot be a member of the set, since every member of the set must be divisible by *g*. Conversely, any multiple *m* of *g* can be obtained by choosing *u* = *ms* and *v* = *mt*, where *s* and *t* are the integers of Bézout's identity. This may be seen by multiplying Bézout's identity by *m*,

*mg* = *msa* + *mtb*.

Therefore, the set of all numbers *ua* + *vb* is equivalent to the set of multiples *m* of *g*. In other words, the set of all possible sums of integer multiples of two numbers (*a* and *b*) is equivalent to the set of multiples of gcd(*a*, *b*). The GCD is said to be the generator of the [ideal](https://en.wikipedia.org/wiki/Ideal_(ring_theory)) of *a* and *b*. This GCD definition led to the modern [abstract algebraic](https://en.wikipedia.org/wiki/Abstract_algebra) concepts of a [principal ideal](https://en.wikipedia.org/wiki/Principal_ideal) (an ideal generated by a single element) and a [principal ideal domain](https://en.wikipedia.org/wiki/Principal_ideal_domain) (a [domain](https://en.wikipedia.org/wiki/Domain_(ring_theory)) in which every ideal is a principal ideal).

Certain problems can be solved using this result.[\[58\]](#cite_note-59) For example, consider two measuring cups of volume *a* and *b*. By adding/subtracting *u* multiples of the first cup and *v* multiples of the second cup, any volume *ua* + *vb* can be measured out. These volumes are all multiples of *g* = gcd(*a*, *b*).

### Extended Euclidean algorithm

The integers *s* and *t* of Bézout's identity can be computed efficiently using the [extended Euclidean algorithm](https://en.wikipedia.org/wiki/Extended_Euclidean_algorithm). This extension adds two recursive equations to Euclid's algorithm[\[59\]](#cite_note-60)

*s*<sub>*k*</sub> = *s*<sub>*k*−2</sub> − *q*<sub>*k*</sub>*s*<sub>*k*−1</sub>

*t*<sub>*k*</sub> = *t*<sub>*k*−2</sub> − *q*<sub>*k*</sub>*t*<sub>*k*−1</sub>

with the starting values

*s*<sub>−2</sub> = 1, *t*<sub>−2</sub> = 0

*s*<sub>−1</sub> = 0, *t*<sub>−1</sub> = 1.

Using this recursion, Bézout's integers *s* and *t* are given by *s* = *s*<sub>*N*</sub> and *t* = *t*<sub>*N*</sub>, where *N* + 1 is the step on which the algorithm terminates with *r*<sub>*N*+1</sub> = 0.

The validity of this approach can be shown by induction. Assume that the recursion formula is correct up to step *k* − 1 of the algorithm; in other words, assume that

*r*<sub>*j*</sub> = *s*<sub>*j*</sub> *a* + *t*<sub>*j*</sub> *b*

for all *j* less than *k*. The *k*th step of the algorithm gives the equation

*r*<sub>*k*</sub> = *r*<sub>*k*−2</sub> − *q*<sub>*k*</sub>*r*<sub>*k*−1</sub>.

Since the recursion formula has been assumed to be correct for *r*<sub>*k*−2</sub> and *r*<sub>*k*−1</sub>, they may be expressed in terms of the corresponding *s* and *t* variables

*r*<sub>*k*</sub> = (*s*<sub>*k*−2</sub> *a* + *t*<sub>*k*−2</sub> *b*) − *q*<sub>*k*</sub>(*s*<sub>*k*−1</sub> *a* + *t*<sub>*k*−1</sub> *b*).

Rearranging this equation yields the recursion formula for step *k*, as required

*r*<sub>*k*</sub> = *s*<sub>*k*</sub> *a* + *t*<sub>*k*</sub> *b* = (*s*<sub>*k*−2</sub> − *q*<sub>*k*</sub>*s*<sub>*k*−1</sub>) *a* + (*t*<sub>*k*−2</sub> − *q*<sub>*k*</sub>*t*<sub>*k*−1</sub>) *b*.

### Matrix method

The integers *s* and *t* can also be found using an equivalent [matrix](https://en.wikipedia.org/wiki/Matrix_(mathematics)) method.[\[60\]](#cite_note-Koshy_2002-61) The sequence of equations of Euclid's algorithm

$\begin{align}
a & = q_0 b + r_0 \\
b & = q_1 r_0 + r_1 \\
& \,\,\,\vdots \\
r_{N-2} & = q_N r_{N-1} + 0
\end{align}$

can be written as a product of 2×2 quotient matrices multiplying a two-dimensional remainder vector

$\begin{pmatrix} a \\ b \end{pmatrix} =
\begin{pmatrix} q_0 & 1 \\ 1 & 0 \end{pmatrix} \begin{pmatrix} b \\ r_0 \end{pmatrix} =
\begin{pmatrix} q_0 & 1 \\ 1 & 0 \end{pmatrix} \begin{pmatrix} q_1 & 1 \\ 1 & 0 \end{pmatrix} \begin{pmatrix} r_0 \\ r_1 \end{pmatrix} =
\cdots =
\prod_{i=0}^N \begin{pmatrix} q_i & 1 \\ 1 & 0 \end{pmatrix} \begin{pmatrix} r_{N-1} \\ 0 \end{pmatrix} \,.$

Let **M** represent the product of all the quotient matrices

$\mathbf{M} = \begin{pmatrix} m_{11} & m_{12} \\ m_{21} & m_{22} \end{pmatrix} =
\prod_{i=0}^N \begin{pmatrix} q_i & 1 \\ 1 & 0 \end{pmatrix} =
\begin{pmatrix} q_0 & 1 \\ 1 & 0 \end{pmatrix} \begin{pmatrix} q_1 & 1 \\ 1 & 0 \end{pmatrix} \cdots \begin{pmatrix} q_{N} & 1 \\ 1 & 0 \end{pmatrix} \,.$

This simplifies the Euclidean algorithm to the form

$\begin{pmatrix} a \\ b \end{pmatrix} =
\mathbf{M} \begin{pmatrix} r_{N-1} \\ 0 \end{pmatrix} =
\mathbf{M} \begin{pmatrix} g \\ 0 \end{pmatrix} \,.$

To express *g* as a linear sum of *a* and *b*, both sides of this equation can be multiplied by the [inverse](https://en.wikipedia.org/wiki/Invertible_matrix) of the matrix **M**.[\[60\]](#cite_note-Koshy_2002-61)[\[61\]](#cite_note-Bach_1996-62) The [determinant](https://en.wikipedia.org/wiki/Determinant) of **M** equals (−1)<sup>*N*+1</sup>, since it equals the product of the determinants of the quotient matrices, each of which is negative one. Since the determinant of **M** is never zero, the vector of the final remainders can be solved using the inverse of **M**

$\begin{pmatrix} g \\ 0 \end{pmatrix} =
\mathbf{M}^{-1} \begin{pmatrix} a \\ b \end{pmatrix} =
(-1)^{N+1} \begin{pmatrix} m_{22} & -m_{12} \\ -m_{21} & m_{11} \end{pmatrix} \begin{pmatrix} a \\ b \end{pmatrix} \,.$

Since the top equation gives

*g* = (−1)<sup>*N*+1</sup> ( *m*<sub>22</sub> *a* − *m*<sub>12</sub> *b*),

the two integers of Bézout's identity are *s* = (−1)<sup>*N*+1</sup>*m*<sub>22</sub> and *t* = (−1)<sup>*N*</sup>*m*<sub>12</sub>. The matrix method is as efficient as the equivalent recursion, with two multiplications and two additions per step of the Euclidean algorithm.

### <span id="Euclid.27s_lemma_and_unique_factorization"></span>Euclid's lemma and unique factorization

Bézout's identity is essential to many applications of Euclid's algorithm, such as demonstrating the [unique factorization](https://en.wikipedia.org/wiki/Fundamental_theorem_of_arithmetic) of numbers into prime factors.[\[62\]](#cite_note-63) To illustrate this, suppose that a number *L* can be written as a product of two factors *u* and *v*, that is, *L* = *uv*. If another number *w* also divides *L* but is coprime with *u*, then *w* must divide *v*, by the following argument: If the greatest common divisor of *u* and *w* is 1, then integers *s* and *t* can be found such that

1 = *su* + *tw*

by Bézout's identity. Multiplying both sides by *v* gives the relation:

*v* = *suv* + *twv* = *sL* + *twv*

Since *w* divides both terms on the right-hand side, it must also divide the left-hand side, *v*. This result is known as [Euclid's lemma](https://en.wikipedia.org/wiki/Euclid's_lemma).[\[63\]](#cite_note-Ore,_p._44-64) Specifically, if a prime number divides *L*, then it must divide at least one factor of *L*. Conversely, if a number *w* is coprime to each of a series of numbers *a*<sub>1</sub>, *a*<sub>2</sub>, ..., *a*<sub>*n*</sub>, then *w* is also coprime to their product, *a*<sub>1</sub> × *a*<sub>2</sub> × ... × *a*<sub>*n*</sub>.[\[63\]](#cite_note-Ore,_p._44-64)

Euclid's lemma suffices to prove that every number has a unique factorization into prime numbers.[\[64\]](#cite_note-65) To see this, assume the contrary, that there are two independent factorizations of *L* into *m* and *n* prime factors, respectively

*L* = *p*<sub>1</sub>*p*<sub>2</sub>...*p*<sub>*m*</sub> = *q*<sub>1</sub>*q*<sub>2</sub>...*q*<sub>*n*</sub> .

Since each prime *p* divides *L* by assumption, it must also divide one of the *q* factors; since each *q* is prime as well, it must be that *p* = *q*. Iteratively dividing by the *p* factors shows that each *p* has an equal counterpart *q*; the two prime factorizations are identical except for their order. The unique factorization of numbers into primes has many applications in mathematical proofs, as shown below.

### Linear Diophantine equations

![Plot of a linear Diophantine equation , 9 x + 12 y = 483 . The solutions are shown as blue circles.](https://thumb.wikimedia.org/wikipedia/commons/thumb/9/94/Diophante_Bezout.svg/250px-Diophante_Bezout.svg.png)

[Diophantine equations](https://en.wikipedia.org/wiki/Diophantine_equation) are equations in which the solutions are restricted to integers; they are named after the 3rd-century Alexandrian mathematician [Diophantus](https://en.wikipedia.org/wiki/Diophantus).[\[65\]](#cite_note-66) A typical *linear* Diophantine equation seeks integers *x* and *y* such that[\[66\]](#cite_note-67)

*ax* + *by* = *c*

where *a*, *b* and *c* are given integers. This can be written as an equation for *x* in [modular arithmetic](https://en.wikipedia.org/wiki/Modular_arithmetic):

*ax* ≡ *c* mod *b*.

Let *g* be the greatest common divisor of *a* and *b*. Both terms in *ax* + *by* are divisible by *g*; therefore, *c* must also be divisible by *g*, or the equation has no solutions. By dividing both sides by *c*/*g*, the equation can be reduced to Bezout's identity

*sa* + *tb* = *g*,

where *s* and *t* can be found by the [extended Euclidean algorithm](https://en.wikipedia.org/wiki/Extended_Euclidean_algorithm).[\[67\]](#cite_note-68) This provides one solution to the Diophantine equation, *x*<sub>1</sub> = *s* (*c*/*g*) and *y*<sub>1</sub> = *t* (*c*/*g*).

In general, a linear Diophantine equation has no solutions, or an infinite number of solutions.[\[68\]](#cite_note-69) To find the latter, consider two solutions, (*x*<sub>1</sub>, *y*<sub>1</sub>) and (*x*<sub>2</sub>, *y*<sub>2</sub>), where

*ax*<sub>1</sub> + *by*<sub>1</sub> = *c* = *ax*<sub>2</sub> + *by*<sub>2</sub>

or equivalently

*a*(*x*<sub>1</sub> − *x*<sub>2</sub>) = *b*(*y*<sub>2</sub> − *y*<sub>1</sub>).

Therefore, the smallest difference between two *x* solutions is *b*/*g*, whereas the smallest difference between two *y* solutions is *a*/*g*. Thus, the solutions may be expressed as

*x* = *x*<sub>1</sub> − *bu*/*g*

*y* = *y*<sub>1</sub> + *au*/*g*.

By allowing *u* to vary over all possible integers, an infinite family of solutions can be generated from a single solution (*x*<sub>1</sub>, *y*<sub>1</sub>). If the solutions are required to be *positive* integers (*x* \> 0, *y* \> 0), only a finite number of solutions may be possible. This restriction on the acceptable solutions allows some systems of Diophantine equations with more unknowns than equations to have a finite number of solutions;[\[69\]](#cite_note-70) this is impossible for a [system of linear equations](https://en.wikipedia.org/wiki/System_of_linear_equations) when the solutions can be any [real number](https://en.wikipedia.org/wiki/Real_number) (see [Underdetermined system](https://en.wikipedia.org/wiki/Underdetermined_system)).

### Multiplicative inverses and the RSA algorithm

A [finite field](https://en.wikipedia.org/wiki/Finite_field) is a set of numbers with four generalized operations. The operations are called addition, subtraction, multiplication and division and have their usual properties, such as [commutativity](https://en.wikipedia.org/wiki/Commutativity), [associativity](https://en.wikipedia.org/wiki/Associativity) and [distributivity](https://en.wikipedia.org/wiki/Distributivity). An example of a finite field is the set of 13 numbers {0, 1, 2, ..., 12} using [modular arithmetic](https://en.wikipedia.org/wiki/Modular_arithmetic). In this field, the results of any mathematical operation (addition, subtraction, multiplication, or division) is reduced [modulo](https://en.wikipedia.org/wiki/Modulo_operation) 13; that is, multiples of 13 are added or subtracted until the result is brought within the range 0–12. For example, the result of 5 × 7 = 35 mod 13 = 9. Such finite fields can be defined for any prime *p*; using more sophisticated definitions, they can also be defined for any power *m* of a prime *p*<sup>*m*</sup>. Finite fields are often called [Galois](https://en.wikipedia.org/wiki/Évariste_Galois) fields, and are abbreviated as GF(*p*) or GF(*p*<sup>*m*</sup>).

In such a field with *m* numbers, every nonzero element *a* has a unique [modular multiplicative inverse](https://en.wikipedia.org/wiki/Modular_multiplicative_inverse), *a*<sup>−1</sup> such that *aa*<sup>−1</sup> = *a*<sup>−1</sup>*a* ≡ 1 mod *m*. This inverse can be found by solving the congruence equation *ax* ≡ 1 mod *m*,[\[70\]](#cite_note-71) or the equivalent linear Diophantine equation[\[71\]](#cite_note-72)

*ax* + *my* = 1.

This equation can be solved by the Euclidean algorithm, as described [above](#Linear_Diophantine_equations). Finding multiplicative inverses is an essential step in the [RSA algorithm](https://en.wikipedia.org/wiki/RSA_algorithm), which is widely used in [electronic commerce](https://en.wikipedia.org/wiki/Electronic_commerce); specifically, the equation determines the integer used to decrypt the message.[\[72\]](#cite_note-73) Although the RSA algorithm uses [rings](https://en.wikipedia.org/wiki/Ring_(mathematics)) rather than fields, the Euclidean algorithm can still be used to find a multiplicative inverse where one exists. The Euclidean algorithm also has other applications in [error-correcting codes](https://en.wikipedia.org/wiki/Error-correcting_code); for example, it can be used as an alternative to the [Berlekamp–Massey algorithm](https://en.wikipedia.org/wiki/Berlekamp–Massey_algorithm) for decoding [BCH](https://en.wikipedia.org/wiki/BCH_code) and [Reed–Solomon codes](https://en.wikipedia.org/wiki/Reed–Solomon_code), which are based on Galois fields.[\[73\]](#cite_note-74)

### Chinese remainder theorem

Euclid's algorithm can also be used to solve multiple linear Diophantine equations.[\[74\]](#cite_note-75) Such equations arise in the [Chinese remainder theorem](https://en.wikipedia.org/wiki/Chinese_remainder_theorem), which describes a novel method to represent an integer *x*. Instead of representing an integer by its digits, it may be represented by its remainders *x*<sub>*i*</sub> modulo a set of *N* coprime numbers *m*<sub>*i*</sub>:[\[75\]](#cite_note-76)

$\begin{align}
x_1 & \equiv x \pmod {m_1} \\
x_2 & \equiv x \pmod {m_2} \\
& \,\,\,\vdots \\
x_N & \equiv x \pmod {m_N} \,.
\end{align}$

The goal is to determine *x* from its *N* remainders *x*<sub>*i*</sub>. The solution is to combine the multiple equations into a single linear Diophantine equation with a much larger modulus *M* that is the product of all the individual moduli *m*<sub>*i*</sub>, and define *M*<sub>*i*</sub> as

$M_i = \frac M {m_i}.$

Thus, each *M*<sub>*i*</sub> is the product of all the moduli *except* *m*<sub>*i*</sub>. The solution depends on finding *N* new numbers *h*<sub>*i*</sub> such that

$M_i h_i \equiv 1 \pmod {m_i} \,.$

With these numbers *h*<sub>*i*</sub>, any integer *x* can be reconstructed from its remainders *x*<sub>*i*</sub> by the equation

$x \equiv (x_1 M_1 h_1 + x_2 M_2 h_2 + \cdots + x_N M_N h_N) \pmod M \,.$

Since these numbers *h*<sub>*i*</sub> are the multiplicative inverses of the *M*<sub>*i*</sub>, they may be found using Euclid's algorithm as described in the previous subsection.

### <span id="Stern.E2.80.93Brocot_tree"></span>Stern–Brocot tree

The Euclidean algorithm can be used to arrange the set of all positive [rational numbers](https://en.wikipedia.org/wiki/Rational_number) into an infinite [binary search tree](https://en.wikipedia.org/wiki/Binary_search_tree), called the [Stern–Brocot tree](https://en.wikipedia.org/wiki/Stern–Brocot_tree). The number 1 (expressed as a fraction 1/1) is placed at the root of the tree, and the location of any other number *a*/*b* can be found by computing gcd(*a*,*b*) using the original form of the Euclidean algorithm, in which each step replaces the larger of the two given numbers by its difference with the smaller number (not its remainder), stopping when two equal numbers are reached. A step of the Euclidean algorithm that replaces the first of the two numbers corresponds to a step in the tree from a node to its right child, and a step that replaces the second of the two numbers corresponds to a step in the tree from a node to its left child. The sequence of steps constructed in this way does not depend on whether *a*/*b* is given in lowest terms, and forms a path from the root to a node containing the number *a*/*b*.[\[76\]](#cite_note-77) This fact can be used to prove that each positive rational number appears exactly once in this tree.

For example, 3/4 can be found by starting at the root, going to the left once, then to the right twice:

![The Stern–Brocot tree, and the Stern–Brocot sequences of order i for i = 1, 2, 3, 4](https://thumb.wikimedia.org/wikipedia/commons/thumb/3/37/SternBrocotTree.svg/500px-SternBrocotTree.svg.png)

$\begin{align}
 & \gcd(3,4) & \leftarrow \\
= {} & \gcd(3,1) & \rightarrow \\
= {} & \gcd(2,1) & \rightarrow \\
= {} & \gcd(1,1).
\end{align}$

The Euclidean algorithm has almost the same relationship to another binary tree on the rational numbers called the [Calkin–Wilf tree](https://en.wikipedia.org/wiki/Calkin–Wilf_tree). The difference is that the path is reversed: instead of producing a path from the root of the tree to a target, it produces a path from the target to the root.

### Continued fractions

The Euclidean algorithm has a close relationship with [continued fractions](https://en.wikipedia.org/wiki/Continued_fraction).[\[77\]](#cite_note-Vinogradov_1954-78) The sequence of equations can be written in the form

$\begin{align}
\frac a b &= q_0 + \frac{r_0} b \\
\frac b {r_0} &= q_1 + \frac{r_1}{r_0} \\
\frac{r_0}{r_1} &= q_2 + \frac{r_2}{r_1} \\
& \,\,\, \vdots \\
\frac{r_{k-2}}{r_{k-1}} &= q_k + \frac{r_k}{r_{k-1}} \\
& \,\,\,  \vdots \\
\frac{r_{N-2}}{r_{N-1}} &= q_N\,.
\end{align}$

The last term on the right-hand side always equals the inverse of the left-hand side of the next equation. Thus, the first two equations may be combined to form

$\frac a b = q_0 + \cfrac 1 {q_1 + \cfrac{r_1}{r_0}} \,.$

The third equation may be used to substitute the denominator term *r*<sub>1</sub>/*r*<sub>0</sub>, yielding

$\frac a b = q_0 + \cfrac 1 {q_1 + \cfrac 1 {q_2 + \cfrac{r_2}{r_1}}}\,.$

The final ratio of remainders *r*<sub>*k*</sub>/*r*<sub>*k*−1</sub> can always be replaced using the next equation in the series, up to the final equation. The result is a continued fraction

$\frac a b = q_0 + \cfrac 1 {q_1 + \cfrac 1 {q_2 + \cfrac{1}{\ddots + \cfrac 1 {q_N}}}} = [ q_0; q_1, q_2, \ldots , q_N ] \,.$

In the worked example [above](#Worked_example), the gcd(1071, 462) was calculated, and the quotients *q*<sub>*k*</sub> were 2, 3 and 7, respectively. Therefore, the fraction 1071/462 may be written

$\frac{1071}{462} = 2 + \cfrac 1 {3 + \cfrac 1 7} = [2; 3, 7]$

as can be confirmed by calculation.

### Factorization algorithms

Calculating a greatest common divisor is an essential step in several [integer factorization](https://en.wikipedia.org/wiki/Integer_factorization) algorithms,[\[78\]](#cite_note-79) such as [Pollard's rho algorithm](https://en.wikipedia.org/wiki/Pollard's_rho_algorithm),[\[79\]](#cite_note-80) [Shor's algorithm](https://en.wikipedia.org/wiki/Shor's_algorithm),[\[80\]](#cite_note-81) [Dixon's factorization method](https://en.wikipedia.org/wiki/Dixon's_factorization_method)[\[81\]](#cite_note-82) and the [Lenstra elliptic curve factorization](https://en.wikipedia.org/wiki/Lenstra_elliptic_curve_factorization).[\[82\]](#cite_note-83) The Euclidean algorithm may be used to find this GCD efficiently. [Continued fraction factorization](https://en.wikipedia.org/wiki/Continued_fraction_factorization) uses continued fractions, which are determined using Euclid's algorithm.[\[83\]](#cite_note-84)

## Algorithmic efficiency

![Number of steps in the Euclidean algorithm for gcd( x , y ). Lighter (red and yellow) points indicate relatively few steps, whereas darker (violet and blue) points indicate more steps. The largest dark area follows the line y = Φx , where Φ is the golden ratio .](https://thumb.wikimedia.org/wikipedia/commons/thumb/8/85/Euclidean_Algorithm_Running_Time.svg/250px-Euclidean_Algorithm_Running_Time.svg.png)

The computational efficiency of Euclid's algorithm has been studied thoroughly.[\[84\]](#cite_note-85) This efficiency can be described by the number of division steps the algorithm requires, multiplied by the computational expense of each step. The first known analysis of Euclid's algorithm is due to [A. A. L. Reynaud](https://en.wikipedia.org/wiki/Antoine_André_Louis_Reynaud) in 1811,[\[85\]](#cite_note-86) who showed that the number of division steps on input (*u*, *v*) is bounded by *v*; later he improved this to *v*/2 + 2. Later, in 1841, [P. J. E. Finck](https://en.wikipedia.org/wiki/Pierre_Joseph_Étienne_Finck) showed[\[86\]](#cite_note-87) that the number of division steps is at most 2 log<sub>2</sub> *v* + 1, and hence Euclid's algorithm runs in time polynomial in the size of the input.[\[87\]](#cite_note-FOOTNOTEShallit1994-88) [Émile Léger](https://en.wikipedia.org/wiki/Émile_Léger), in 1837, studied the worst case, which is when the inputs are consecutive [Fibonacci numbers](https://en.wikipedia.org/wiki/Fibonacci_numbers).[\[87\]](#cite_note-FOOTNOTEShallit1994-88) Finck's analysis was refined by [Gabriel Lamé](https://en.wikipedia.org/wiki/Gabriel_Lamé) in 1844,[\[88\]](#cite_note-89) who showed that the number of steps required for completion is never more than five times the number *h* of base-10 digits of the smaller number *b*.[\[89\]](#cite_note-90)[\[90\]](#cite_note-91)

In the [uniform cost model](https://en.wikipedia.org/wiki/Uniform_cost_model) (suitable for analyzing the complexity of gcd calculation on numbers that fit into a single machine word), each step of the algorithm takes [constant time](https://en.wikipedia.org/wiki/Constant_time), and Lamé's analysis implies that the total running time is also *O*(*h*). However, in a model of computation suitable for computation with larger numbers, the computational expense of a single remainder computation in the algorithm can be as large as *O*(*h*<sup>2</sup>).[\[91\]](#cite_note-Knuth-257-261-92) In this case the total time for all of the steps of the algorithm can be analyzed using a [telescoping series](https://en.wikipedia.org/wiki/Telescoping_series), showing that it is also *O*(*h*<sup>2</sup>). Modern algorithmic techniques based on the [Schönhage–Strassen algorithm](https://en.wikipedia.org/wiki/Schönhage–Strassen_algorithm) for fast integer multiplication can be used to speed this up, leading to [quasilinear algorithms](https://en.wikipedia.org/wiki/Quasilinear_time) for the GCD.[\[92\]](#cite_note-Crandall_2001-93)[\[93\]](#cite_note-Moller08-94)

### Number of steps

The number of steps to calculate the GCD of two natural numbers, *a* and *b*, may be denoted by *T*(*a*, *b*).[\[94\]](#cite_note-Knuth,_p._344-95) If *g* is the GCD of *a* and *b*, then *a* = *mg* and *b* = *ng* for two coprime numbers *m* and *n*. Then

*T*(*a*, *b*) = *T*(*m*, *n*)

as may be seen by dividing all the steps in the Euclidean algorithm by *g*.[\[95\]](#cite_note-96) By the same argument, the number of steps remains the same if *a* and *b* are multiplied by a common factor *w*: *T*(*a*, *b*) = *T*(*wa*, *wb*). Therefore, the number of steps *T* may vary dramatically between neighboring pairs of numbers, such as T(*a*, *b*) and T(*a*, *b* + 1), depending on the size of the two GCDs.

The recursive nature of the Euclidean algorithm gives another equation

*T*(*a*, *b*) = 1 + *T*(*b*, *r*<sub>0</sub>) = 2 + *T*(*r*<sub>0</sub>, *r*<sub>1</sub>) = … = *N* + *T*(*r*<sub>*N*−2</sub>, *r*<sub>*N*−1</sub>) = *N* + 1

where *T*(*x*, 0) = 0 by assumption.[\[94\]](#cite_note-Knuth,_p._344-95)

#### Worst-case

If the Euclidean algorithm requires *N* steps for a pair of natural numbers *a* \> *b* \> 0, the smallest values of *a* and *b* for which this is true are the [Fibonacci numbers](https://en.wikipedia.org/wiki/Fibonacci_number) *F*<sub>*N*+2</sub> and *F*<sub>*N*+1</sub>, respectively.[\[96\]](#cite_note-Knuth,_p._343-97) More precisely, if the Euclidean algorithm requires *N* steps for the pair *a* \> *b*, then one has *a* ≥ *F*<sub>*N*+2</sub> and *b* ≥ *F*<sub>*N*+1</sub>. This can be shown by [induction](Mathematical_induction.md).[\[97\]](#cite_note-98) If *N* = 1, *b* divides *a* with no remainder; the smallest natural numbers for which this is true is *b* = 1 and *a* = 2, which are *F*<sub>2</sub> and *F*<sub>3</sub>, respectively. Now assume that the result holds for all values of *N* up to *M* − 1. The first step of the *M*-step algorithm is *a* = *q*<sub>0</sub>*b* + *r*<sub>0</sub>, and the Euclidean algorithm requires *M* − 1 steps for the pair *b* \> *r*<sub>0</sub>. By induction hypothesis, one has *b* ≥ *F*<sub>*M*+1</sub> and *r*<sub>0</sub> ≥ *F*<sub>*M*</sub>. Therefore, *a* = *q*<sub>0</sub>*b* + *r*<sub>0</sub> ≥ *b* + *r*<sub>0</sub> ≥ *F*<sub>*M*+1</sub> + *F*<sub>*M*</sub> = *F*<sub>*M*+2</sub>, which is the desired inequality. This proof, published by [Gabriel Lamé](https://en.wikipedia.org/wiki/Gabriel_Lamé) in 1844, represents the beginning of [computational complexity theory](https://en.wikipedia.org/wiki/Computational_complexity_theory),[\[98\]](#cite_note-99) and also the first practical application of the Fibonacci numbers.[\[96\]](#cite_note-Knuth,_p._343-97)

This result suffices to show that the number of steps in Euclid's algorithm can never be more than five times the number of its digits (base 10).[\[99\]](#cite_note-100) For if the algorithm requires *N* steps, then *b* is greater than or equal to *F*<sub>*N*+1</sub> which in turn is greater than or equal to *φ*<sup>*N*−1</sup>, where *φ* is the [golden ratio](https://en.wikipedia.org/wiki/Golden_ratio). Since *b* ≥ *φ*<sup>*N*−1</sup>, then *N* − 1 ≤ log<sub>*φ*</sub>*b*. Since log<sub>10</sub>*φ* \> 1/5, (*N* − 1)/5 \< log<sub>10</sub>*φ* log<sub>*φ*</sub>*b* = log<sub>10</sub>*b*. Thus, *N* ≤ 5 log<sub>10</sub>*b*. Thus, the Euclidean algorithm always needs less than [*O*(*h*)](https://en.wikipedia.org/wiki/Big_O_notation) divisions, where *h* is the number of digits in the smaller number *b*.

#### Average

The average number of steps taken by the Euclidean algorithm has been defined in three different ways. The first definition is the average time *T*(*a*) required to calculate the GCD of a given number *a* and a smaller natural number *b* chosen with equal probability from the integers 0 to *a* − 1[\[94\]](#cite_note-Knuth,_p._344-95)

$T(a) = \frac 1 a \sum_{0 \leq b<a} T(a, b).$

However, since *T*(*a*, *b*) fluctuates dramatically with the GCD of the two numbers, the averaged function *T*(*a*) is likewise "noisy".[\[100\]](#cite_note-101)

To reduce this noise, a second average *τ*(*a*) is taken over all numbers coprime with *a*

$\tau(a) = \frac 1 {\varphi(a)} \sum_{\begin{smallmatrix} 0 \leq b<a \\  \gcd(a, b) = 1 \end{smallmatrix}} T(a, b).$

There are *φ*(*a*) coprime integers less than *a*, where *φ* is [Euler's totient function](https://en.wikipedia.org/wiki/Euler's_totient_function). This tau average grows smoothly with *a*[\[101\]](#cite_note-102)[\[102\]](#cite_note-103)

$\tau(a) = \frac{12}{\pi^2}\ln 2 \ln a + C + O(a^{-1/6-\varepsilon})$

with the residual error being of order *a*<sup>−(1/6)+*ε*</sup>, where *ε* is [infinitesimal](https://en.wikipedia.org/wiki/Infinitesimal). The constant *C* in this formula is called [Porter's constant](https://en.wikipedia.org/wiki/Porter's_constant)[\[103\]](#cite_note-104) and equals

$C= -\frac 1 2 + \frac{6 \ln 2}{\pi^2}\left(4\gamma -\frac{24}{\pi^2}\zeta'(2) + 3\ln 2 - 2\right) \approx 1.467$

where *γ* is the [Euler–Mascheroni constant](https://en.wikipedia.org/wiki/Euler–Mascheroni_constant) and *ζ*′ is the [derivative](https://en.wikipedia.org/wiki/Derivative) of the [Riemann zeta function](https://en.wikipedia.org/wiki/Riemann_zeta_function).[\[104\]](#cite_note-105)[\[105\]](#cite_note-106) The leading coefficient (12/π<sup>2</sup>) ln 2 was determined by two independent methods.[\[106\]](#cite_note-107)[\[107\]](#cite_note-108)

Since the first average can be calculated from the tau average by summing over the divisors *d* of *a*[\[108\]](#cite_note-109)

$T(a) = \frac 1 a \sum_{d \mid a} \varphi(d) \tau(d)$

it can be approximated by the formula[\[109\]](#cite_note-Norton_1990-110)

$T(a) \approx C + \frac{12}{\pi^2} \ln 2\, \biggl({\ln a} - \sum_{d \mid a} \frac{\Lambda(d)} d\biggr)$

where Λ(*d*) is the [Mangoldt function](https://en.wikipedia.org/wiki/Von_Mangoldt_function).[\[110\]](#cite_note-111)

A third average *Y*(*n*) is defined as the mean number of steps required when both *a* and *b* are chosen randomly (with uniform distribution) from 1 to *n*[\[109\]](#cite_note-Norton_1990-110)

$Y(n) = \frac 1 {n^2} \sum_{a=1}^n \sum_{b=1}^n T(a, b) = \frac 1 n \sum_{a=1}^n T(a).$

Substituting the approximate formula for *T*(*a*) into this equation yields an estimate for *Y*(*n*)[\[111\]](#cite_note-112)

$Y(n) \approx \frac{12}{\pi^2} \ln 2 \ln n + 0.06.$

### Computational expense per step

In each step *k* of the Euclidean algorithm, the quotient *q*<sub>*k*</sub> and remainder *r*<sub>*k*</sub> are computed for a given pair of integers *r*<sub>*k*−2</sub> and *r*<sub>*k*−1</sub>

*r*<sub>*k*−2</sub> = *q*<sub>*k*</sub> *r*<sub>*k*−1</sub> + *r*<sub>*k*</sub>.

The computational expense per step is associated chiefly with finding *q*<sub>*k*</sub>, since the remainder *r*<sub>*k*</sub> can be calculated quickly from *r*<sub>*k*−2</sub>, *r*<sub>*k*−1</sub>, and *q*<sub>*k*</sub>

*r*<sub>*k*</sub> = *r*<sub>*k*−2</sub> − *q*<sub>*k*</sub> *r*<sub>*k*−1</sub>.

The computational expense of dividing *h*-bit numbers scales as *O*(*h*(*ℓ* + 1)), where ℓ is the length of the quotient.[\[91\]](#cite_note-Knuth-257-261-92)

For comparison, Euclid's original subtraction-based algorithm can be much slower. A single integer division is equivalent to the quotient *q* number of subtractions. If the ratio of *a* and *b* is very large, the quotient is large and many subtractions will be required. On the other hand, it has been shown that the quotients are very likely to be small integers. The probability of a given quotient *q* is approximately ln \|*u*/(*u* − 1)\| where *u* = (*q* + 1)<sup>2</sup>.[\[112\]](#cite_note-113) For illustration, the probability of a quotient of 1, 2, 3, or 4 is roughly 41.5%, 17.0%, 9.3%, and 5.9%, respectively. Since the operation of subtraction is faster than division, particularly for large numbers,[\[113\]](#cite_note-114) the subtraction-based Euclid's algorithm is competitive with the division-based version.[\[114\]](#cite_note-115) This is exploited in the [binary version](https://en.wikipedia.org/wiki/Binary_GCD_algorithm) of Euclid's algorithm.[\[115\]](#cite_note-116)

Combining the estimated number of steps with the estimated computational expense per step shows that the Euclid's algorithm grows quadratically (*h*<sup>2</sup>) with the average number of digits *h* in the initial two numbers *a* and *b*. Let *h*<sub>0</sub>, *h*<sub>1</sub>, ..., *h*<sub>*N*−1</sub> represent the number of digits in the successive remainders *r*<sub>0</sub>, *r*<sub>1</sub>, ..., *r*<sub>*N*−1</sub>. Since the number of steps *N* grows linearly with *h*, the running time is bounded by

$O\Big(\sum_{i<N}h_i(h_i-h_{i+1}+2)\Big)\subseteq O\Big(h\sum_{i<N}(h_i-h_{i+1}+2) \Big) \subseteq O(h(h_0+2N))\subseteq O(h^2).$

### Alternative methods

Euclid's algorithm is widely used in practice, especially for small numbers, due to its simplicity.[\[116\]](#cite_note-117) For comparison, the efficiency of alternatives to Euclid's algorithm may be determined.

One inefficient approach to finding the GCD of two natural numbers *a* and *b* is to calculate all their common divisors; the GCD is then the largest common divisor. The common divisors can be found by dividing both numbers by successive integers from 2 to the smaller number *b*. The number of steps of this approach grows linearly with *b*, or exponentially in the number of digits. Another inefficient approach is to find the prime factors of one or both numbers. As noted [above](#Greatest_common_divisor), the GCD equals the product of the prime factors shared by the two numbers *a* and *b*.[\[8\]](#cite_note-Schroeder_21-9) Present methods for [prime factorization](https://en.wikipedia.org/wiki/Integer_factorization) are also inefficient; many modern cryptography systems even rely on that inefficiency.[\[11\]](#cite_note-Schroeder_216-12)

The [binary GCD algorithm](https://en.wikipedia.org/wiki/Binary_GCD_algorithm) is an efficient alternative that substitutes division with faster operations by exploiting the [binary](https://en.wikipedia.org/wiki/Binary_numeral_system) representation used by computers.[\[117\]](#cite_note-118)[\[118\]](#cite_note-119) However, this alternative also scales like [*O*(*h*²)](https://en.wikipedia.org/wiki/Big-O_notation). It is generally faster than the Euclidean algorithm on real computers, even though it scales in the same way.[\[92\]](#cite_note-Crandall_2001-93) Additional efficiency can be gleaned by examining only the leading digits of the two numbers *a* and *b*.[\[119\]](#cite_note-120)[\[120\]](#cite_note-121) The binary algorithm can be extended to other bases (*k*-ary algorithms),[\[121\]](#cite_note-122) with up to fivefold increases in speed.[\[122\]](#cite_note-123) [Lehmer's GCD algorithm](https://en.wikipedia.org/wiki/Lehmer's_GCD_algorithm) uses the same general principle as the binary algorithm to speed up GCD computations in arbitrary bases.

A recursive approach for very large integers (with more than 25,000 digits) leads to [quasilinear](https://en.wikipedia.org/wiki/Quasilinear_time) integer GCD algorithms,[\[123\]](#cite_note-124) such as those of Schönhage,[\[124\]](#cite_note-125)[\[125\]](#cite_note-126) and Stehlé and Zimmermann.[\[126\]](#cite_note-127) These algorithms exploit the 2×2 matrix form of the Euclidean algorithm given [above](#Matrix_method). These quasilinear methods generally scale as *O*(*h* log *h*<sup>2</sup> log log *h*).[\[92\]](#cite_note-Crandall_2001-93)[\[93\]](#cite_note-Moller08-94)

## Generalizations

Although the Euclidean algorithm is used to find the greatest common divisor of two natural numbers (positive integers), it may be generalized to the real numbers, and to other mathematical objects, such as [polynomials](https://en.wikipedia.org/wiki/Polynomial),[\[127\]](#cite_note-Lang_1984-128) [quadratic integers](https://en.wikipedia.org/wiki/Quadratic_integer)[\[128\]](#cite_note-weinberger-129) and [Hurwitz quaternions](https://en.wikipedia.org/wiki/Hurwitz_quaternion).[\[129\]](#cite_note-stillwell151-152-130) In the latter cases, the Euclidean algorithm is used to demonstrate the crucial property of unique factorization, i.e., that such numbers can be factored uniquely into [irreducible elements](https://en.wikipedia.org/wiki/Irreducible_element), the counterparts of prime numbers. Unique factorization is essential to many proofs of number theory.

### Rational and real numbers

Euclid's algorithm can be applied to [real numbers](https://en.wikipedia.org/wiki/Real_number), as described by Euclid in Book 10 of his *[Elements](https://en.wikipedia.org/wiki/Euclid's_Elements)*. The goal of the algorithm is to identify a real number g such that two given real numbers, a and b, are integer multiples of it: *a* = *mg* and *b* = *ng*, where m and n are [integers](Integer.md).[\[26\]](#cite_note-Weil_1983-27) This identification is equivalent to finding an [integer relation](https://en.wikipedia.org/wiki/Integer_relation_algorithm) among the real numbers a and b; that is, it determines integers s and t such that *sa* + *tb* = 0. If such an equation is possible, *a* and *b* are called commensurable lengths, otherwise they are [incommensurable lengths](https://en.wikipedia.org/wiki/Commensurability_(mathematics)).[\[130\]](#cite_note-131)[\[131\]](#cite_note-132)

The real-number Euclidean algorithm differs from its integer counterpart in two respects. First, the remainders *r*<sub>*k*</sub> are real numbers, although the quotients *q*<sub>*k*</sub> are integers as before. Second, the algorithm is not guaranteed to end in a finite number N of steps. If it does, the fraction *a*/*b* is a rational number, i.e., the ratio of two integers

$\frac{a}{b} = \frac{mg}{ng} = \frac{m}{n},$

and can be written as a finite continued fraction \[*q*<sub>0</sub>; *q*<sub>1</sub>, *q*<sub>2</sub>, ..., *q*<sub>*N*</sub>\]. If the algorithm does not stop, the fraction *a*/*b* is an [irrational number](https://en.wikipedia.org/wiki/Irrational_number) and can be described by an infinite continued fraction \[*q*<sub>0</sub>; *q*<sub>1</sub>, *q*<sub>2</sub>, …\].[\[132\]](#cite_note-133) Examples of infinite continued fractions are the [golden ratio](https://en.wikipedia.org/wiki/Golden_ratio) *φ* = \[1; 1, 1, ...\] and the [square root of two](https://en.wikipedia.org/wiki/Square_root_of_2), √2 = \[1; 2, 2, ...\].[\[133\]](#cite_note-134) When applied to two arbitrary real numbers, the algorithm is unlikely to stop, since [almost all](https://en.wikipedia.org/wiki/Almost_all) ratios *a*/*b* of two real numbers are irrational.[\[134\]](#cite_note-135)

An infinite continued fraction may be truncated at a step *k* \[*q*<sub>0</sub>; *q*<sub>1</sub>, *q*<sub>2</sub>, ..., *q*<sub>*k*</sub>\] to yield an approximation to *a*/*b* that improves as k is increased. The approximation is described by [convergents](https://en.wikipedia.org/wiki/Convergent_(continued_fraction)) *m*<sub>*k*</sub>/*n*<sub>*k*</sub>; the numerator and denominators are coprime and obey the [recurrence relation](https://en.wikipedia.org/wiki/Recurrence_relation)

$\begin{align}
   m_k &= q_k m_{k-1} + m_{k-2} \\
   n_k &= q_k n_{k-1} + n_{k-2},
 \end{align}$

where *m*<sub>−1</sub> = *n*<sub>−2</sub> = 1 and *m*<sub>−2</sub> = *n*<sub>−1</sub> = 0 are the initial values of the recursion. The convergent *m*<sub>*k*</sub>/*n*<sub>*k*</sub> is the best [rational number](https://en.wikipedia.org/wiki/Rational_number) approximation to *a*/*b* with denominator *n*<sub>*k*</sub>:[\[135\]](#cite_note-136)

$\left|\frac{a}{b} - \frac{m_k}{n_k}\right| < \frac{1}{n_k^2}.$

### Polynomials

Polynomials in a single variable *x* can be added, multiplied and factored into [irreducible polynomials](https://en.wikipedia.org/wiki/Irreducible_polynomial), which are the analogs of the prime numbers for integers. The greatest common divisor polynomial *g*(*x*) of two polynomials *a*(*x*) and *b*(*x*) is defined as the product of their shared irreducible polynomials, which can be identified using the Euclidean algorithm.[\[127\]](#cite_note-Lang_1984-128) The basic procedure is similar to that for integers. At each step k, a quotient polynomial *q*<sub>*k*</sub>(*x*) and a remainder polynomial *r*<sub>*k*</sub>(*x*) are identified to satisfy the recursive equation

$r_{k-2}(x) = q_k(x)r_{k-1}(x) + r_k(x),$

where *r*<sub>−2</sub>(*x*) = *a*(*x*) and *r*<sub>−1</sub>(*x*) = *b*(*x*). Each quotient polynomial is chosen such that each remainder is either zero or has a degree that is smaller than the degree of its predecessor: deg\[*r*<sub>*k*</sub>(*x*)\] \< deg\[*r*<sub>*k*−1</sub>(*x*)\]. Since the degree is a nonnegative integer, and since it decreases with every step, the Euclidean algorithm concludes in a finite number of steps. The last nonzero remainder is the greatest common divisor of the original two polynomials, *a*(*x*) and *b*(*x*).[\[136\]](#cite_note-137)

For example, consider the following two quartic polynomials, which each factor into two quadratic polynomials

$\begin{align}
   a(x) &= x^4 - 4x^3 + 4x^2 - 3x + 14 = (x^2 - 5x + 7)(x^2 + x + 2) \qquad \text{and}\\
   b(x) &= x^4 + 8x^3 + 12x^2 + 17x + 6 = (x^2 + 7x + 3)(x^2 + x + 2).
 \end{align}$

[Dividing](https://en.wikipedia.org/wiki/Polynomial_long_division) *a*(*x*) by *b*(*x*) yields a remainder *r*<sub>0</sub>(*x*) = *x*<sup>3</sup> + (2/3)*x*<sup>2</sup> + (5/3)*x* − (2/3). In the next step, *b*(*x*) is divided by *r*<sub>0</sub>(*x*) yielding a remainder *r*<sub>1</sub>(*x*) = *x*<sup>2</sup> + *x* + 2. Finally, dividing *r*<sub>0</sub>(*x*) by *r*<sub>1</sub>(*x*) yields a zero remainder, indicating that *r*<sub>1</sub>(*x*) is the greatest common divisor polynomial of *a*(*x*) and *b*(*x*), consistent with their factorization.

Many of the applications described above for integers carry over to polynomials.[\[137\]](#cite_note-138) The Euclidean algorithm can be used to solve linear Diophantine equations and Chinese remainder problems for polynomials; continued fractions of polynomials can also be defined.

The polynomial Euclidean algorithm has other applications, such as [Sturm chains](https://en.wikipedia.org/wiki/Sturm_chain), a method for counting the [zeros of a polynomial](https://en.wikipedia.org/wiki/Zero_of_a_function) that lie inside a given [real interval](https://en.wikipedia.org/wiki/Interval_(mathematics)).[\[138\]](#cite_note-139) This in turn has applications in several areas, such as the [Routh–Hurwitz stability criterion](https://en.wikipedia.org/wiki/Routh–Hurwitz_stability_criterion) in [control theory](https://en.wikipedia.org/wiki/Control_theory).[\[139\]](#cite_note-140)

Finally, the coefficients of the polynomials need not be drawn from integers, real numbers or even the complex numbers. For example, the coefficients may be drawn from a general field, such as the finite fields GF(*p*) described above. The corresponding conclusions about the Euclidean algorithm and its applications hold even for such polynomials.[\[127\]](#cite_note-Lang_1984-128)

### Gaussian integers

![Distribution of Gaussian primes u + vi in the complex plane, with norms u 2 + v 2 less than 500](https://thumb.wikimedia.org/wikipedia/commons/thumb/9/9c/Gaussian_primes.svg/250px-Gaussian_primes.svg.png)

The [Gaussian integers](https://en.wikipedia.org/wiki/Gaussian_integer) are [complex numbers](https://en.wikipedia.org/wiki/Complex_number) of the form *α* = *u* + *vi*, where u and v are ordinary [integers](Integer.md)[\[note 2\]](#cite_note-141) and i is the [square root of negative one](https://en.wikipedia.org/wiki/Imaginary_unit).[\[140\]](#cite_note-Stillwell_2003-142) By defining an analog of the Euclidean algorithm, Gaussian integers can be shown to be uniquely factorizable, by the argument [above](#Bézout's_identity).[\[41\]](#cite_note-Gauss_1832-42) This unique factorization is helpful in many applications, such as deriving all [Pythagorean triples](https://en.wikipedia.org/wiki/Pythagorean_triple) or proving [Fermat's theorem on sums of two squares](https://en.wikipedia.org/wiki/Fermat's_theorem_on_sums_of_two_squares).[\[140\]](#cite_note-Stillwell_2003-142) In general, the Euclidean algorithm is convenient in such applications, but not essential; for example, the theorems can often be proven by other arguments.

The Euclidean algorithm developed for two Gaussian integers α and β is nearly the same as that for ordinary integers,[\[141\]](#cite_note-hensley-143) but differs in two respects. As before, we set *r*<sub>−2</sub> = *α* and *r*<sub>−1</sub> = *β*, and the task at each step k is to identify a quotient *q*<sub>*k*</sub> and a remainder *r*<sub>*k*</sub> such that

$r_k = r_{k-2} - q_k r_{k-1},$

where every remainder is strictly smaller than its predecessor: \|*r*<sub>*k*</sub>\| \< \|*r*<sub>*k*−1</sub>\|. The first difference is that the quotients and remainders are themselves Gaussian integers, and thus are [complex numbers](https://en.wikipedia.org/wiki/Complex_number). The quotients *q*<sub>*k*</sub> are generally found by rounding the real and complex parts of the exact ratio (such as the complex number *α*/*β*) to the nearest integers.[\[141\]](#cite_note-hensley-143) The second difference lies in the necessity of defining how one complex remainder can be "smaller" than another. To do this, a [norm function](https://en.wikipedia.org/wiki/Norm_(mathematics)) *f*(*u* + *vi*) = *u*<sup>2</sup> + *v*<sup>2</sup> is defined, which converts every Gaussian integer *u* + *vi* into an ordinary integer. After each step k of the Euclidean algorithm, the norm of the remainder *f*(*r*<sub>*k*</sub>) is smaller than the norm of the preceding remainder, *f*(*r*<sub>*k*−1</sub>). Since the norm is a nonnegative integer and decreases with every step, the Euclidean algorithm for Gaussian integers ends in a finite number of steps.[\[142\]](#cite_note-144) The final nonzero remainder is gcd(*α*, *β*), the Gaussian integer of largest norm that divides both α and β; it is unique up to multiplication by a unit, ±1 or ±*i*.[\[143\]](#cite_note-145)

Many of the other applications of the Euclidean algorithm carry over to Gaussian integers. For example, it can be used to solve linear Diophantine equations and Chinese remainder problems for Gaussian integers;[\[144\]](#cite_note-146) continued fractions of Gaussian integers can also be defined.[\[141\]](#cite_note-hensley-143)

### Euclidean domains

A set of elements under two [binary operations](https://en.wikipedia.org/wiki/Binary_operation), denoted as addition and multiplication, is called a [Euclidean domain](https://en.wikipedia.org/wiki/Euclidean_domain) if it forms a [commutative ring](https://en.wikipedia.org/wiki/Commutative_ring) R and, roughly speaking, if a generalized Euclidean algorithm can be performed on them.[\[145\]](#cite_note-147)[\[146\]](#cite_note-148) The two operations of such a ring need not be the addition and multiplication of ordinary arithmetic; rather, they can be more general, such as the operations of a [mathematical group](https://en.wikipedia.org/wiki/Group_(mathematics)) or [monoid](https://en.wikipedia.org/wiki/Monoid). Nevertheless, these general operations should respect many of the laws governing ordinary arithmetic, such as [commutativity](https://en.wikipedia.org/wiki/Commutative_property), [associativity](https://en.wikipedia.org/wiki/Associative_property) and [distributivity](https://en.wikipedia.org/wiki/Distributive_property).

The generalized Euclidean algorithm requires a *Euclidean function*, i.e., a mapping f from R into the set of nonnegative integers such that, for any two nonzero elements a and b in R, there exist q and r in R such that *a* = *qb* + *r* and *f*(*r*) \< *f*(*b*).[\[147\]](#cite_note-149) Examples of such mappings are the absolute value for integers, the degree for [univariate polynomials](https://en.wikipedia.org/wiki/Univariate_polynomial), and the norm for Gaussian integers [above](#Gaussian_integers).[\[148\]](#cite_note-150)[\[149\]](#cite_note-151) The basic principle is that each step of the algorithm reduces *f* inexorably; hence, if f can be reduced only a finite number of times, the algorithm must stop in a finite number of steps. This principle relies on the [well-ordering](https://en.wikipedia.org/wiki/Well-order) property of the non-negative integers, which asserts that every non-empty set of non-negative integers has a smallest member.[\[150\]](#cite_note-sharpe-152)

The [fundamental theorem of arithmetic](https://en.wikipedia.org/wiki/Fundamental_theorem_of_arithmetic) applies to any Euclidean domain: Any number from a Euclidean domain can be factored uniquely into [irreducible elements](https://en.wikipedia.org/wiki/Irreducible_element). Any Euclidean domain is a [unique factorization domain](https://en.wikipedia.org/wiki/Unique_factorization_domain) (UFD), although the converse is not true.[\[150\]](#cite_note-sharpe-152) The Euclidean domains and the UFD's are subclasses of the [GCD domains](https://en.wikipedia.org/wiki/GCD_domain), domains in which a greatest common divisor of two numbers always exists.[\[151\]](#cite_note-153) In other words, a greatest common divisor may exist (for all pairs of elements in a domain), although it may not be possible to find it using a Euclidean algorithm. A Euclidean domain is always a [principal ideal domain](https://en.wikipedia.org/wiki/Principal_ideal_domain) (PID), an [integral domain](https://en.wikipedia.org/wiki/Integral_domain) in which every [ideal](https://en.wikipedia.org/wiki/Ideal_(ring_theory)) is a [principal ideal](https://en.wikipedia.org/wiki/Principal_ideal).[\[152\]](#cite_note-154) Again, the converse is not true: not every PID is a Euclidean domain.

The unique factorization of Euclidean domains is useful in many applications. For example, the unique factorization of the Gaussian integers is convenient in deriving formulae for all [Pythagorean triples](https://en.wikipedia.org/wiki/Pythagorean_triple) and in proving [Fermat's theorem on sums of two squares](https://en.wikipedia.org/wiki/Fermat's_theorem_on_sums_of_two_squares).[\[140\]](#cite_note-Stillwell_2003-142) Unique factorization was also a key element in an attempted proof of [Fermat's Last Theorem](https://en.wikipedia.org/wiki/Fermat's_Last_Theorem) published in 1847 by Gabriel Lamé, the same mathematician who analyzed the efficiency of Euclid's algorithm, based on a suggestion of [Joseph Liouville](https://en.wikipedia.org/wiki/Joseph_Liouville).[\[153\]](#cite_note-155) Lamé's approach required the unique factorization of numbers of the form *x* + *ωy*, where x and y are integers, and *ω* = *e*<sup>2*iπ*/*n*</sup> is an nth root of 1, that is, *ω*<sup>*n*</sup> = 1. Although this approach succeeds for some values of n (such as *n* = 3, the [Eisenstein integers](https://en.wikipedia.org/wiki/Eisenstein_integer)), in general such numbers do *not* factor uniquely. This failure of unique factorization in some [cyclotomic fields](https://en.wikipedia.org/wiki/Cyclotomic_field) led [Ernst Kummer](https://en.wikipedia.org/wiki/Ernst_Kummer) to the concept of [ideal numbers](https://en.wikipedia.org/wiki/Ideal_number) and, later, [Richard Dedekind](https://en.wikipedia.org/wiki/Richard_Dedekind) to [ideals](https://en.wikipedia.org/wiki/Ideal_(ring_theory)).[\[154\]](#cite_note-156)

#### Unique factorization of quadratic integers

![Distribution of Eisenstein primes u + vω in the complex plane, with norms less than 500. The number ω is a cube root of 1 .](https://thumb.wikimedia.org/wikipedia/commons/thumb/b/b4/Eisenstein_primes.svg/250px-Eisenstein_primes.svg.png)

![Golden integer units (hollow circles) and primes (filled circles), along with zero (+) and composite numbers (×), with each golden integer plotted at coordinates ( a + ωb , a + ω b ) . The number ω = (1 + √5)/2 is the golden ratio and ω = (1 − √5)/2 is its algebraic conjugate.](https://thumb.wikimedia.org/wikipedia/commons/thumb/f/f3/Golden_integer_primes.png/250px-Golden_integer_primes.png)

The [quadratic integer](https://en.wikipedia.org/wiki/Quadratic_integer) rings are helpful to illustrate Euclidean domains. Quadratic integers are generalizations of the Gaussian integers in which the [imaginary unit](https://en.wikipedia.org/wiki/Imaginary_unit) *i* is replaced by a number ω. Thus, they have the form *u* + *vω*, where u and v are integers and ω has one of two forms, depending on a parameter D. If D does not equal a multiple of four plus one, then

$\omega = \sqrt D .$

If, however, *D* does equal a multiple of four plus one, then

$\omega = \frac{1 + \sqrt{D}}{2} .$

If the function f corresponds to a [norm](https://en.wikipedia.org/wiki/Field_norm) function, such as that used to order the Gaussian integers [above](#Gaussian_integers), then the domain is known as *[norm-Euclidean](https://en.wikipedia.org/wiki/Norm-Euclidean_field)*. The norm-Euclidean rings of quadratic integers are exactly those where D is one of the values −11, −7, −3, −2, −1, 2, 3, 5, 6, 7, 11, 13, 17, 19, 21, 29, 33, 37, 41, 57, or 73.[\[155\]](#cite_note-157)[\[156\]](#cite_note-158) The cases *D* = −1 and *D* = −3 yield the [Gaussian integers](https://en.wikipedia.org/wiki/Gaussian_integer) and [Eisenstein integers](https://en.wikipedia.org/wiki/Eisenstein_integer), respectively. The quadratic integers with *D* = 5, such that ω is the [golden ratio](https://en.wikipedia.org/wiki/Golden_ratio), are sometimes called [golden integers](https://en.wikipedia.org/wiki/Golden_integers).

If f is allowed to be any Euclidean function, then the list of possible values of D for which the domain is Euclidean is not yet known.[\[157\]](#cite_note-Clark_1994-159) The first example of a Euclidean domain that was not norm-Euclidean (with *D* = 69) was published in 1994.[\[157\]](#cite_note-Clark_1994-159) In 1973, Weinberger proved that a quadratic integer ring with *D* \> 0 is Euclidean if, and only if, it is a [principal ideal domain](https://en.wikipedia.org/wiki/Principal_ideal_domain), provided that the [generalized Riemann hypothesis](https://en.wikipedia.org/wiki/Generalized_Riemann_hypothesis) holds.[\[128\]](#cite_note-weinberger-129)

### Noncommutative rings

The Euclidean algorithm may be applied to some noncommutative rings such as the set of [Hurwitz quaternions](https://en.wikipedia.org/wiki/Hurwitz_quaternion).[\[129\]](#cite_note-stillwell151-152-130)[\[158\]](#cite_note-bgv-160) Let α and β represent two elements from such a ring. They have a common right divisor δ if *α* = *ξδ* and *β* = *ηδ* for some choice of ξ and η in the ring. Similarly, they have a common left divisor if *α* = *dξ* and *β* = *dη* for some choice of ξ and η in the ring. Since multiplication is not commutative, there are two versions of the Euclidean algorithm, one for right divisors and one for left divisors.[\[129\]](#cite_note-stillwell151-152-130)[\[158\]](#cite_note-bgv-160) Choosing the right divisors, the first step in finding the gcd(*α*, *β*) by the Euclidean algorithm can be written

$\rho_0 = \alpha - \psi_0\beta = (\xi - \psi_0\eta)\delta,$

where *ψ*<sub>0</sub> represents the quotient and *ρ*<sub>0</sub> the remainder. Here the quotient and remainder are chosen so that (if nonzero) the remainder has *N*(*ρ*<sub>0</sub>) \< *N*(*β*) for a "Euclidean function" *N* defined analogously to the Euclidean functions of [Euclidean domains](https://en.wikipedia.org/wiki/Euclidean_domain) in the non-commutative case.[\[158\]](#cite_note-bgv-160) This equation shows that any common right divisor of α and β is likewise a common divisor of the remainder *ρ*<sub>0</sub>. The analogous equation for the left divisors would be

$\rho_0 = \alpha - \beta\psi_0 = \delta(\xi - \eta\psi_0).$

With either choice, the process is repeated as above until the greatest common right or left divisor is identified. As in the Euclidean domain, the "size" of the remainder *ρ*<sub>0</sub> (formally, its Euclidean function or "norm") must be strictly smaller than β, and there must be only a finite number of possible sizes for *ρ*<sub>0</sub>, so that the algorithm is guaranteed to terminate.[\[159\]](#cite_note-entgtrg-161)

Many results for the GCD carry over to noncommutative numbers. For example, [Bézout's identity](https://en.wikipedia.org/wiki/Bézout's_identity) states that the right gcd(*α*, *β*) can be expressed as a linear combination of α and β.[\[160\]](#cite_note-162) In other words, there are numbers σ and τ such that

$\Gamma_\text{right} = \sigma\alpha + \tau\beta.$

The analogous identity for the left GCD is nearly the same:

$\Gamma_\text{left} = \alpha\sigma + \beta\tau.$

Bézout's identity can be used to solve Diophantine equations. For instance, one of the standard proofs of [Lagrange's four-square theorem](https://en.wikipedia.org/wiki/Lagrange's_four-square_theorem), that every positive integer can be represented as a sum of four squares, is based on quaternion GCDs in this way.[\[159\]](#cite_note-entgtrg-161)

## See also

- [Euclidean rhythm](https://en.wikipedia.org/wiki/Euclidean_rhythm), a method for using the Euclidean algorithm to generate musical rhythms
- [Jacobi–Perron algorithm](https://en.wikipedia.org/wiki/Jacobi–Perron_algorithm), a generalization to *n* dimensions

## Notes

1.  <span id="cite_note-1">[↑](#cite_ref-1) Some widely used textbooks, such as [I. N. Herstein](https://en.wikipedia.org/wiki/I._N._Herstein)'s *Topics in Algebra* and [Serge Lang](https://en.wikipedia.org/wiki/Serge_Lang)'s *Algebra*, use the term "Euclidean algorithm" to refer to [Euclidean division](Euclidean_division.md)</span>
2.  <span id="cite_note-141">[↑](#cite_ref-141) The phrase "ordinary integer" is commonly used for distinguishing usual integers from Gaussian integers, and more generally from [algebraic integers](https://en.wikipedia.org/wiki/Algebraic_integer).</span>

## References

1.  <span id="cite_note-2">[↑](#cite_ref-2) Lamé, Gabriel (1844). "Note sur la limite du nombre des divisions dans la recherche du plus grand commun diviseur entre deux nombres entiers". *Comptes Rendus des Séances de l'Académie des Sciences* (in French). **19**: 867–870.</span>
2.  <span id="cite_note-3">[↑](#cite_ref-3) Shallit, Jeffrey (1994-11-01). ["Origins of the analysis of the Euclidean algorithm"](https://doi.org/10.1006%2Fhmat.1994.1031). *Historia Mathematica*. **21** (4): 401–419. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1006/hmat.1994.1031](https://doi.org/10.1006%2Fhmat.1994.1031). [ISSN](https://en.wikipedia.org/wiki/ISSN_(identifier)) [0315-0860](https://search.worldcat.org/issn/0315-0860).</span>
3.  <span id="cite_note-4">[↑](#cite_ref-4) [Stark 1978](#CITEREFStark1978), p. 16</span>
4.  <span id="cite_note-5">[↑](#cite_ref-5) [Stark 1978](#CITEREFStark1978), p. 21</span>
5.  <span id="cite_note-6">[↑](#cite_ref-6) [LeVeque 1996](#CITEREFLeVeque1996), p. 32</span>
6.  <span id="cite_note-7">[↑](#cite_ref-7) [LeVeque 1996](#CITEREFLeVeque1996), p. 31</span>
7.  <span id="cite_note-8">[↑](#cite_ref-8) Grossman, J. W. (1990). *Discrete Mathematics*. New York: Macmillan. p. 213. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-02-348331-8](https://en.wikipedia.org/wiki/Special:BookSources/0-02-348331-8).</span>
8.  <span id="cite_note-Schroeder_21-9">[1](#cite_ref-Schroeder_21_9-0) [2](#cite_ref-Schroeder_21_9-1) [Schroeder 2005](#CITEREFSchroeder2005), pp. 21–22</span>
9.  <span id="cite_note-10">[↑](#cite_ref-10) [Schroeder 2005](#CITEREFSchroeder2005), p. 19</span>
10. <span id="cite_note-11">[↑](#cite_ref-11) [Ogilvy, C. S.](https://en.wikipedia.org/wiki/C._Stanley_Ogilvy); Anderson, J. T. (1966). *Excursions in number theory*. New York: [Oxford University Press](https://en.wikipedia.org/wiki/Oxford_University_Press). pp. 27–29.</span>
11. <span id="cite_note-Schroeder_216-12">[1](#cite_ref-Schroeder_216_12-0) [2](#cite_ref-Schroeder_216_12-1) [Schroeder 2005](#CITEREFSchroeder2005), pp. 216–219</span>
12. <span id="cite_note-Leveque_p33-13">[1](#cite_ref-Leveque_p33_13-0) [2](#cite_ref-Leveque_p33_13-1) [LeVeque 1996](#CITEREFLeVeque1996), p. 33</span>
13. <span id="cite_note-14">[↑](#cite_ref-14) [Stark 1978](#CITEREFStark1978), p. 25</span>
14. <span id="cite_note-15">[↑](#cite_ref-15) [Ore 1948](#CITEREFOre1948), pp. 47–48</span>
15. <span id="cite_note-16">[↑](#cite_ref-16) [Stark 1978](#CITEREFStark1978), p. 18</span>
16. <span id="cite_note-17">[↑](#cite_ref-17) Pearl Scott et al, [*Targeting Mathematics – 5*](http://google.co.uk/books/edition/Targeting_Mathematics_5/wwFjDwAAQBAJ?pg=PA58&gbpv=1), page 58, Vikas Publishing House</span>
17. <span id="cite_note-Kimberling_1983-18">[↑](#cite_ref-Kimberling_1983_18-0) [Kimberling, C.](https://en.wikipedia.org/wiki/Clark_Kimberling) (1983). "A Visual Euclidean Algorithm". *Mathematics Teacher*. **76**: 108–109.</span>
18. <span id="cite_note-19">[↑](#cite_ref-19) Dummit, David S.; Foote, Richard M. (2004). *Abstract Algebra*. John Wiley & Sons, Inc. pp. 270–271. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-471-43334-7](https://en.wikipedia.org/wiki/Special:BookSources/978-0-471-43334-7).</span>
19. <span id="cite_note-20">[↑](#cite_ref-20) [Knuth 1997](#CITEREFKnuth1997), pp. 319–320</span>
20. <span id="cite_note-21">[↑](#cite_ref-21) [Knuth 1997](#CITEREFKnuth1997), pp. 318–319</span>
21. <span id="cite_note-22">[↑](#cite_ref-22) [Stillwell 1997](#CITEREFStillwell1997), p. 14</span>
22. <span id="cite_note-Ore_least_abs_remainders-23">[1](#cite_ref-Ore_least_abs_remainders_23-0) [2](#cite_ref-Ore_least_abs_remainders_23-1) [Ore 1948](#CITEREFOre1948), p. 43</span>
23. <span id="cite_note-Stewart_1964-24">[1](#cite_ref-Stewart_1964_24-0) [2](#cite_ref-Stewart_1964_24-1) Stewart, B. M. (1964). *Theory of Numbers* (2nd ed.). New York: Macmillan. pp. 43–44. [LCCN](https://en.wikipedia.org/wiki/LCCN_(identifier)) [64010964](https://lccn.loc.gov/64010964).</span>
24. <span id="cite_note-25">[↑](#cite_ref-25) Lazard, D. (1977). "Le meilleur algorithme d'Euclide pour *K*\[*X*\] et **Z**". *Comptes Rendus de l'Académie des Sciences* (in French). **284**: 1–4.</span>
25. <span id="cite_note-Knuth,_p._318-26">[1](#cite_ref-Knuth,_p._318_26-0) [2](#cite_ref-Knuth,_p._318_26-1) [Knuth 1997](#CITEREFKnuth1997), p. 318</span>
26. <span id="cite_note-Weil_1983-27">[1](#cite_ref-Weil_1983_27-0) [2](#cite_ref-Weil_1983_27-1) [Weil, A.](https://en.wikipedia.org/wiki/André_Weil) (1983). *Number Theory*. Boston: Birkhäuser. pp. 4–6. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-8176-3141-0](https://en.wikipedia.org/wiki/Special:BookSources/0-8176-3141-0).</span>
27. <span id="cite_note-Jones_1994-28">[↑](#cite_ref-Jones_1994_28-0) Jones, A. (1994). "Greek mathematics to AD 300". *Companion encyclopedia of the history and philosophy of the mathematical sciences*. New York: Routledge. pp. 46–48. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-415-09238-8](https://en.wikipedia.org/wiki/Special:BookSources/0-415-09238-8).</span>
28. <span id="cite_note-van_der_Waerden_1954-29">[↑](#cite_ref-van_der_Waerden_1954_29-0) [van der Waerden, B. L.](https://en.wikipedia.org/wiki/Bartel_Leendert_van_der_Waerden) (1954). [*Science Awakening*](https://archive.org/details/scienceawakening00waer). translated by Arnold Dresden. Groningen: P. Noordhoff Ltd. pp. [114–115](https://archive.org/details/scienceawakening00waer/page/114).</span>
29. <span id="cite_note-30">[↑](#cite_ref-30) von Fritz, K. (1945). "The Discovery of Incommensurability by Hippasus of Metapontum". *Annals of Mathematics*. **46** (2): 242–264. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.2307/1969021](https://doi.org/10.2307%2F1969021). [JSTOR](https://en.wikipedia.org/wiki/JSTOR_(identifier)) [1969021](https://www.jstor.org/stable/1969021).</span>
30. <span id="cite_note-31">[↑](#cite_ref-31) [Heath, T. L.](https://en.wikipedia.org/wiki/T._L._Heath) (1949). [*Mathematics in Aristotle*](https://archive.org/details/mathematicsinari0000heat). Oxford Press. pp. [80–83](https://archive.org/details/mathematicsinari0000heat/page/80).</span>
31. <span id="cite_note-32">[↑](#cite_ref-32) [Fowler, D. H.](https://en.wikipedia.org/wiki/David_Fowler_(mathematician)) (1987). *The Mathematics of Plato's Academy: A New Reconstruction*. Oxford: Oxford University Press. pp. 31–66. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-19-853912-6](https://en.wikipedia.org/wiki/Special:BookSources/0-19-853912-6).</span>
32. <span id="cite_note-33">[↑](#cite_ref-33) Becker, O. (1933). "Eudoxus-Studien I. Eine voreuklidische Proportionslehre und ihre Spuren bei Aristoteles und Euklid". *Quellen und Studien zur Geschichte der Mathematik B*. **2**: 311–333.</span>
33. <span id="cite_note-34">[↑](#cite_ref-34) Brezinski, Claude (1991). *History of continued fractions and Padé approximants*. Springer Series in Computational Mathematics. Vol. 12. Springer-Verlag, Berlin. p. [6](https://books.google.com/books?id=rxzsCAAAQBAJ&pg=PA6). [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1007/978-3-642-58169-4](https://doi.org/10.1007%2F978-3-642-58169-4). [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [3-540-15286-5](https://en.wikipedia.org/wiki/Special:BookSources/3-540-15286-5). [MR](https://en.wikipedia.org/wiki/MR_(identifier)) [1083352](https://mathscinet.ams.org/mathscinet-getitem?mr=1083352).</span>
34. <span id="cite_note-Stillwell,_p._31-35">[1](#cite_ref-Stillwell,_p._31_35-0) [2](#cite_ref-Stillwell,_p._31_35-1) [Stillwell 1997](#CITEREFStillwell1997), p. 31</span>
35. <span id="cite_note-Tattersall,_p._70-36">[1](#cite_ref-Tattersall,_p._70_36-0) [2](#cite_ref-Tattersall,_p._70_36-1) [Tattersall 2005](#CITEREFTattersall2005), p. 70</span>
36. <span id="cite_note-37">[↑](#cite_ref-37) [Rosen 2000](#CITEREFRosen2000), pp. 86–87</span>
37. <span id="cite_note-38">[↑](#cite_ref-38) [Ore 1948](#CITEREFOre1948), pp. 247–248</span>
38. <span id="cite_note-39">[↑](#cite_ref-39) [Tattersall 2005](#CITEREFTattersall2005), pp. 72, 184–185</span>
39. <span id="cite_note-40">[↑](#cite_ref-40) Saunderson, Nicholas (1740). [*The Elements of Algebra in Ten Books*](http://www.e-rara.ch/zut/content/structure/2440626). University of Cambridge Press. Retrieved 1 November 2016.</span>
40. <span id="cite_note-41">[↑](#cite_ref-41) [Tattersall 2005](#CITEREFTattersall2005), pp. 72–76</span>
41. <span id="cite_note-Gauss_1832-42">[1](#cite_ref-Gauss_1832_42-0) [2](#cite_ref-Gauss_1832_42-1) [Gauss, C. F.](https://en.wikipedia.org/wiki/Carl_Friedrich_Gauss) (1832). "Theoria residuorum biquadraticorum". *Comm. Soc. Reg. Sci. Gött. Rec*. **4**. Reprinted in Gauss, C. F. (2011). "Theoria residuorum biquadraticorum commentatio prima". *Werke*. Vol. 2. Cambridge Univ. Press. pp. 65–92. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1017/CBO9781139058230.004](https://doi.org/10.1017%2FCBO9781139058230.004). [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9781139058230](https://en.wikipedia.org/wiki/Special:BookSources/9781139058230). and Gauss, C. F. (2011). "Theoria residuorum biquadraticorum commentatio secunda". *Werke*. Vol. 2. Cambridge Univ. Press. pp. 93–148. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1017/CBO9781139058230.005](https://doi.org/10.1017%2FCBO9781139058230.005). [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9781139058230](https://en.wikipedia.org/wiki/Special:BookSources/9781139058230).</span>
42. <span id="cite_note-43">[↑](#cite_ref-43) [Stillwell 1997](#CITEREFStillwell1997), pp. 31–32</span>
43. <span id="cite_note-44">[↑](#cite_ref-44) [Lejeune Dirichlet 1894](#CITEREFLejeune_Dirichlet1894), pp. 29–31</span>
44. <span id="cite_note-45">[↑](#cite_ref-45) [Richard Dedekind](https://en.wikipedia.org/wiki/Richard_Dedekind) in [Lejeune Dirichlet 1894](#CITEREFLejeune_Dirichlet1894), Supplement XI</span>
45. <span id="cite_note-46">[↑](#cite_ref-46) [Stillwell 2003](#CITEREFStillwell2003), pp. 41–42</span>
46. <span id="cite_note-47">[↑](#cite_ref-47) [Sturm, C.](https://en.wikipedia.org/wiki/Jacques_Charles_François_Sturm) (1829). "Mémoire sur la résolution des équations numériques". *Bull. Des sciences de Férussac* (in French). **11**: 419–422.</span>
47. <span id="cite_note-48">[↑](#cite_ref-48) [Ferguson, H. R. P.](https://en.wikipedia.org/wiki/Helaman_Ferguson); Forcade, R. W. (1979). ["Generalization of the Euclidean algorithm for real numbers to all dimensions higher than two"](https://doi.org/10.1090%2FS0273-0979-1979-14691-3). *Bulletin of the American Mathematical Society*. New Series. **1** (6): 912–914. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1090/S0273-0979-1979-14691-3](https://doi.org/10.1090%2FS0273-0979-1979-14691-3). [MR](https://en.wikipedia.org/wiki/MR_(identifier)) [0546316](https://mathscinet.ams.org/mathscinet-getitem?mr=0546316).</span>
48. <span id="cite_note-49">[↑](#cite_ref-49) Peterson, I. (12 August 2002). ["Jazzing Up Euclid's Algorithm"](http://www.sciencenews.org/view/generic/id/172/title/Math_Trek__Jazzing_Up_Euclids_Algorithm). *ScienceNews*. [Archived](https://web.archive.org/web/20090416090019/http://www.sciencenews.org/view/generic/id/172/title/Math_Trek__Jazzing_Up_Euclids_Algorithm) from the original on 16 April 2009. Retrieved 7 April 2009.</span>
49. <span id="cite_note-50">[↑](#cite_ref-50) [Cipra, Barry Arthur](https://en.wikipedia.org/wiki/Barry_Arthur_Cipra) (16 May 2000). ["The Best of the 20th Century: Editors Name Top 10 Algorithms"](https://web.archive.org/web/20160922144038/https://www.siam.org/pdf/news/637.pdf) (PDF). *SIAM News*. **33** (4). [Society for Industrial and Applied Mathematics](https://en.wikipedia.org/wiki/Society_for_Industrial_and_Applied_Mathematics). Archived from [the original](https://www.siam.org/pdf/news/637.pdf) (PDF) on 22 September 2016. Retrieved 19 July 2016.</span>
50. <span id="cite_note-51">[↑](#cite_ref-51) Cole, A. J.; Davie, A. J. T. (1969). "A game based on the Euclidean algorithm and a winning strategy for it". *Math. Gaz*. **53** (386): 354–357. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.2307/3612461](https://doi.org/10.2307%2F3612461). [JSTOR](https://en.wikipedia.org/wiki/JSTOR_(identifier)) [3612461](https://www.jstor.org/stable/3612461). [S2CID](https://en.wikipedia.org/wiki/S2CID_(identifier)) [125164797](https://api.semanticscholar.org/CorpusID:125164797).</span>
51. <span id="cite_note-52">[↑](#cite_ref-52) Spitznagel, E. L. (1973). "Properties of a game based on Euclid's algorithm". *Math. Mag*. **46** (2): 87–92. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.2307/2689037](https://doi.org/10.2307%2F2689037). [JSTOR](https://en.wikipedia.org/wiki/JSTOR_(identifier)) [2689037](https://www.jstor.org/stable/2689037).</span>
52. <span id="cite_note-53">[↑](#cite_ref-53) [Rosen 2000](#CITEREFRosen2000), p. 95</span>
53. <span id="cite_note-54">[↑](#cite_ref-54) Roberts, J. (1977). [*Elementary Number Theory: A Problem Oriented Approach*](https://archive.org/details/Elementary_00_Robe/page/1). Cambridge, MA: [MIT Press](https://en.wikipedia.org/wiki/MIT_Press). pp. [1–8](https://archive.org/details/Elementary_00_Robe/page/1). [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-262-68028-9](https://en.wikipedia.org/wiki/Special:BookSources/0-262-68028-9).</span>
54. <span id="cite_note-55">[↑](#cite_ref-55) Jones, G. A.; Jones, J. M. (1998). "Bezout's Identity". *Elementary Number Theory*. New York: Springer-Verlag. pp. 7–11.</span>
55. <span id="cite_note-56">[↑](#cite_ref-56) [Rosen 2000](#CITEREFRosen2000), p. 81</span>
56. <span id="cite_note-57">[↑](#cite_ref-57) [Cohn 1980](#CITEREFCohn1980), p. 104</span>
57. <span id="cite_note-58">[↑](#cite_ref-58) [Rosen 2000](#CITEREFRosen2000), p. 91</span>
58. <span id="cite_note-59">[↑](#cite_ref-59) [Schroeder 2005](#CITEREFSchroeder2005), p. 23</span>
59. <span id="cite_note-60">[↑](#cite_ref-60) [Rosen 2000](#CITEREFRosen2000), pp. 90–93</span>
60. <span id="cite_note-Koshy_2002-61">[1](#cite_ref-Koshy_2002_61-0) [2](#cite_ref-Koshy_2002_61-1) Koshy, T. (2002). *Elementary Number Theory with Applications*. Burlington, MA: Harcourt/Academic Press. pp. 167–169. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-12-421171-2](https://en.wikipedia.org/wiki/Special:BookSources/0-12-421171-2).</span>
61. <span id="cite_note-Bach_1996-62">[↑](#cite_ref-Bach_1996_62-0) [Bach, E.](https://en.wikipedia.org/wiki/Eric_Bach); [Shallit, J.](https://en.wikipedia.org/wiki/Jeffrey_Shallit) (1996). *Algorithmic number theory*. Cambridge, MA: MIT Press. pp. 70–73. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-262-02405-5](https://en.wikipedia.org/wiki/Special:BookSources/0-262-02405-5).</span>
62. <span id="cite_note-63">[↑](#cite_ref-63) [Stark 1978](#CITEREFStark1978), pp. 26–36</span>
63. <span id="cite_note-Ore,_p._44-64">[1](#cite_ref-Ore,_p._44_64-0) [2](#cite_ref-Ore,_p._44_64-1) [Ore 1948](#CITEREFOre1948), p. 44</span>
64. <span id="cite_note-65">[↑](#cite_ref-65) [Stark 1978](#CITEREFStark1978), pp. 281–292</span>
65. <span id="cite_note-66">[↑](#cite_ref-66) [Rosen 2000](#CITEREFRosen2000), pp. 119–125</span>
66. <span id="cite_note-67">[↑](#cite_ref-67) [Schroeder 2005](#CITEREFSchroeder2005), pp. 106–107</span>
67. <span id="cite_note-68">[↑](#cite_ref-68) [Schroeder 2005](#CITEREFSchroeder2005), pp. 108–109</span>
68. <span id="cite_note-69">[↑](#cite_ref-69) [Rosen 2000](#CITEREFRosen2000), pp. 120–121</span>
69. <span id="cite_note-70">[↑](#cite_ref-70) [Stark 1978](#CITEREFStark1978), p. 47</span>
70. <span id="cite_note-71">[↑](#cite_ref-71) [Schroeder 2005](#CITEREFSchroeder2005), pp. 107–109</span>
71. <span id="cite_note-72">[↑](#cite_ref-72) [Stillwell 1997](#CITEREFStillwell1997), pp. 186–187</span>
72. <span id="cite_note-73">[↑](#cite_ref-73) [Schroeder 2005](#CITEREFSchroeder2005), p. 134</span>
73. <span id="cite_note-74">[↑](#cite_ref-74) Moon, T. K. (2005). *Error Correction Coding: Mathematical Methods and Algorithms*. John Wiley and Sons. p. 266. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-471-64800-0](https://en.wikipedia.org/wiki/Special:BookSources/0-471-64800-0).</span>
74. <span id="cite_note-75">[↑](#cite_ref-75) [Rosen 2000](#CITEREFRosen2000), pp. 143–170</span>
75. <span id="cite_note-76">[↑](#cite_ref-76) [Schroeder 2005](#CITEREFSchroeder2005), pp. 194–195</span>
76. <span id="cite_note-77">[↑](#cite_ref-77) [Graham, R.](https://en.wikipedia.org/wiki/Ronald_Graham); [Knuth, D. E.](https://en.wikipedia.org/wiki/Donald_Knuth); [Patashnik, O.](https://en.wikipedia.org/wiki/Oren_Patashnik) (1989). *Concrete mathematics*. Addison-Wesley. p. 123.</span>
77. <span id="cite_note-Vinogradov_1954-78">[↑](#cite_ref-Vinogradov_1954_78-0) [Vinogradov, I. M.](https://en.wikipedia.org/wiki/Ivan_Matveyevich_Vinogradov) (1954). [*Elements of Number Theory*](https://archive.org/details/elementsofnumber0000vino). New York: Dover. pp. [3–13](https://archive.org/details/elementsofnumber0000vino/page/3).</span>
78. <span id="cite_note-79">[↑](#cite_ref-79) [Crandall & Pomerance 2001](#CITEREFCrandallPomerance2001), pp. 225–349</span>
79. <span id="cite_note-80">[↑](#cite_ref-80) [Knuth 1997](#CITEREFKnuth1997), pp. 369–371</span>
80. <span id="cite_note-81">[↑](#cite_ref-81) [Shor, P. W.](https://en.wikipedia.org/wiki/Peter_Shor) (1997). "Polynomial-Time Algorithms for Prime Factorization and Discrete Logarithms on a Quantum Computer". *SIAM Journal on Scientific and Statistical Computing*. **26** (5): 1484–1509. [arXiv](https://en.wikipedia.org/wiki/ArXiv_(identifier)):[quant-ph/9508027](https://arxiv.org/abs/quant-ph/9508027). [Bibcode](https://en.wikipedia.org/wiki/Bibcode_(identifier)):[1995quant.ph..8027S](https://scixplorer.org/abs/1995quant.ph..8027S). [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1137/s0097539795293172](https://doi.org/10.1137%2Fs0097539795293172). [S2CID](https://en.wikipedia.org/wiki/S2CID_(identifier)) [2337707](https://api.semanticscholar.org/CorpusID:2337707).</span>
81. <span id="cite_note-82">[↑](#cite_ref-82) Dixon, J. D. (1981). ["Asymptotically fast factorization of integers"](https://doi.org/10.2307%2F2007743). *Math. Comput*. **36** (153): 255–260. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.2307/2007743](https://doi.org/10.2307%2F2007743). [JSTOR](https://en.wikipedia.org/wiki/JSTOR_(identifier)) [2007743](https://www.jstor.org/stable/2007743).</span>
82. <span id="cite_note-83">[↑](#cite_ref-83) [Lenstra, H. W. Jr.](https://en.wikipedia.org/wiki/Hendrik_Lenstra) (1987). "Factoring integers with elliptic curves". *Annals of Mathematics*. **126** (3): 649–673. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.2307/1971363](https://doi.org/10.2307%2F1971363). [hdl](https://en.wikipedia.org/wiki/Hdl_(identifier)):[1887/2140](https://hdl.handle.net/1887%2F2140). [JSTOR](https://en.wikipedia.org/wiki/JSTOR_(identifier)) [1971363](https://www.jstor.org/stable/1971363).</span>
83. <span id="cite_note-84">[↑](#cite_ref-84) [Knuth 1997](#CITEREFKnuth1997), pp. 380–384</span>
84. <span id="cite_note-85">[↑](#cite_ref-85) [Knuth 1997](#CITEREFKnuth1997), pp. 339–364</span>
85. <span id="cite_note-86">[↑](#cite_ref-86) Reynaud, A.-A.-L. (1811). [*Traité d'arithmétique à l'usage des élèves qui se destinent à l'École Polytechnique*](https://archive.org/details/bub_gb_YySjvK7oudIC) (6th ed.). Paris: Courcier. Note 60, p. 34. As cited by [Shallit (1994)](#CITEREFShallit1994).</span>
86. <span id="cite_note-87">[↑](#cite_ref-87) Finck, P.-J.-E. (1841). *Traité élémentaire d'arithmétique à l'usage des candidats aux écoles spéciales* (in French). Derivaux.</span>
87. <span id="cite_note-FOOTNOTEShallit1994-88">[1](#cite_ref-FOOTNOTEShallit1994_88-0) [2](#cite_ref-FOOTNOTEShallit1994_88-1) [Shallit 1994](#CITEREFShallit1994).</span>
88. <span id="cite_note-89">[↑](#cite_ref-89) [Lamé, G.](https://en.wikipedia.org/wiki/Gabriel_Lamé) (1844). "Note sur la limite du nombre des divisions dans la recherche du plus grand commun diviseur entre deux nombres entiers". *Comptes Rendus de l'Académie des Sciences* (in French). **19**: 867–870.</span>
89. <span id="cite_note-90">[↑](#cite_ref-90) Grossman, H. (1924). "On the Number of Divisions in Finding a G.C.D". *The American Mathematical Monthly*. **31** (9): 443. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.2307/2298146](https://doi.org/10.2307%2F2298146). [JSTOR](https://en.wikipedia.org/wiki/JSTOR_(identifier)) [2298146](https://www.jstor.org/stable/2298146).</span>
90. <span id="cite_note-91">[↑](#cite_ref-91) [Honsberger, R.](https://en.wikipedia.org/wiki/Ross_Honsberger) (1976). *Mathematical Gems II*. The [Mathematical Association of America](https://en.wikipedia.org/wiki/Mathematical_Association_of_America). pp. 54–57. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-88385-302-7](https://en.wikipedia.org/wiki/Special:BookSources/0-88385-302-7).</span>
91. <span id="cite_note-Knuth-257-261-92">[1](#cite_ref-Knuth-257-261_92-0) [2](#cite_ref-Knuth-257-261_92-1) [Knuth 1997](#CITEREFKnuth1997), pp. 257–261</span>
92. <span id="cite_note-Crandall_2001-93">[1](#cite_ref-Crandall_2001_93-0) [2](#cite_ref-Crandall_2001_93-1) [3](#cite_ref-Crandall_2001_93-2) [Crandall & Pomerance 2001](#CITEREFCrandallPomerance2001), pp. 77–79, 81–85, 425–431</span>
93. <span id="cite_note-Moller08-94">[1](#cite_ref-Moller08_94-0) [2](#cite_ref-Moller08_94-1) Möller, N. (2008). ["On Schönhage's algorithm and subquadratic integer gcd computation"](http://www.lysator.liu.se/~nisse/archive/sgcd.pdf) (PDF). *Mathematics of Computation*. **77** (261): 589–607. [Bibcode](https://en.wikipedia.org/wiki/Bibcode_(identifier)):[2008MaCom..77..589M](https://scixplorer.org/abs/2008MaCom..77..589M). [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1090/S0025-5718-07-02017-0](https://doi.org/10.1090%2FS0025-5718-07-02017-0). [Archived](https://web.archive.org/web/20100821073716/http://www.lysator.liu.se/~nisse/archive/sgcd.pdf) (PDF) from the original on 2010-08-21. Retrieved 2009-03-24.</span>
94. <span id="cite_note-Knuth,_p._344-95">[1](#cite_ref-Knuth,_p._344_95-0) [2](#cite_ref-Knuth,_p._344_95-1) [3](#cite_ref-Knuth,_p._344_95-2) [Knuth 1997](#CITEREFKnuth1997), p. 344</span>
95. <span id="cite_note-96">[↑](#cite_ref-96) [Ore 1948](#CITEREFOre1948), p. 45</span>
96. <span id="cite_note-Knuth,_p._343-97">[1](#cite_ref-Knuth,_p._343_97-0) [2](#cite_ref-Knuth,_p._343_97-1) [Knuth 1997](#CITEREFKnuth1997), p. 343</span>
97. <span id="cite_note-98">[↑](#cite_ref-98) [Mollin 2008](#CITEREFMollin2008), p. 21</span>
98. <span id="cite_note-99">[↑](#cite_ref-99) [LeVeque 1996](#CITEREFLeVeque1996), p. 35</span>
99. <span id="cite_note-100">[↑](#cite_ref-100) [Mollin 2008](#CITEREFMollin2008), pp. 21–22</span>
100. <span id="cite_note-101">[↑](#cite_ref-101) [Knuth 1997](#CITEREFKnuth1997), p. 353</span>
101. <span id="cite_note-102">[↑](#cite_ref-102) [Knuth 1997](#CITEREFKnuth1997), p. 357</span>
102. <span id="cite_note-103">[↑](#cite_ref-103) Tonkov, T. (1974). ["On the average length of finite continued fractions"](https://doi.org/10.4064%2Faa-26-1-47-57). *Acta Arithmetica*. **26** (1): 47–57. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.4064/aa-26-1-47-57](https://doi.org/10.4064%2Faa-26-1-47-57).</span>
103. <span id="cite_note-104">[↑](#cite_ref-104) [Knuth, Donald E.](https://en.wikipedia.org/wiki/Donald_E._Knuth) (1976). ["Evaluation of Porter's constant"](https://doi.org/10.1016%2F0898-1221%2876%2990025-0). *Computers & Mathematics with Applications*. **2** (2): 137–139. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1016/0898-1221(76)90025-0](https://doi.org/10.1016%2F0898-1221%2876%2990025-0).</span>
104. <span id="cite_note-105">[↑](#cite_ref-105) Porter, J. W. (1975). "On a Theorem of Heilbronn". *[Mathematika](https://en.wikipedia.org/wiki/Mathematika)*. **22** (1): 20–28. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1112/S0025579300004459](https://doi.org/10.1112%2FS0025579300004459).</span>
105. <span id="cite_note-106">[↑](#cite_ref-106) [Knuth, D. E.](https://en.wikipedia.org/wiki/Donald_Knuth) (1976). ["Evaluation of Porter's Constant"](https://doi.org/10.1016%2F0898-1221%2876%2990025-0). *Computers and Mathematics with Applications*. **2** (2): 137–139. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1016/0898-1221(76)90025-0](https://doi.org/10.1016%2F0898-1221%2876%2990025-0).</span>
106. <span id="cite_note-107">[↑](#cite_ref-107) Dixon, J. D. (1970). ["The Number of Steps in the Euclidean Algorithm"](https://doi.org/10.1016%2F0022-314X%2870%2990044-2). *J. Number Theory*. **2** (4): 414–422. [Bibcode](https://en.wikipedia.org/wiki/Bibcode_(identifier)):[1970JNT.....2..414D](https://scixplorer.org/abs/1970JNT.....2..414D). [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1016/0022-314X(70)90044-2](https://doi.org/10.1016%2F0022-314X%2870%2990044-2).</span>
107. <span id="cite_note-108">[↑](#cite_ref-108) [Heilbronn, H. A.](https://en.wikipedia.org/wiki/Hans_Heilbronn) (1969). "On the Average Length of a Class of Finite Continued Fractions". In Paul Turán (ed.). *Number Theory and Analysis*. New York: Plenum. pp. 87–96. [LCCN](https://en.wikipedia.org/wiki/LCCN_(identifier)) [76016027](https://lccn.loc.gov/76016027).</span>
108. <span id="cite_note-109">[↑](#cite_ref-109) [Knuth 1997](#CITEREFKnuth1997), p. 354</span>
109. <span id="cite_note-Norton_1990-110">[1](#cite_ref-Norton_1990_110-0) [2](#cite_ref-Norton_1990_110-1) Norton, G. H. (1990). ["On the Asymptotic Analysis of the Euclidean Algorithm"](https://doi.org/10.1016%2FS0747-7171%2808%2980036-3). *Journal of Symbolic Computation*. **10** (1): 53–58. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1016/S0747-7171(08)80036-3](https://doi.org/10.1016%2FS0747-7171%2808%2980036-3).</span>
110. <span id="cite_note-111">[↑](#cite_ref-111) [Knuth 1997](#CITEREFKnuth1997), p. 355</span>
111. <span id="cite_note-112">[↑](#cite_ref-112) [Knuth 1997](#CITEREFKnuth1997), p. 356</span>
112. <span id="cite_note-113">[↑](#cite_ref-113) [Knuth 1997](#CITEREFKnuth1997), p. 352</span>
113. <span id="cite_note-114">[↑](#cite_ref-114) [Wagon, S.](https://en.wikipedia.org/wiki/Stan_Wagon) (1999). *Mathematica in Action*. New York: Springer-Verlag. pp. 335–336. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-387-98252-3](https://en.wikipedia.org/wiki/Special:BookSources/0-387-98252-3).</span>
114. <span id="cite_note-115">[↑](#cite_ref-115) [Cohen 1993](#CITEREFCohen1993), p. 14</span>
115. <span id="cite_note-116">[↑](#cite_ref-116) [Cohen 1993](#CITEREFCohen1993), pp. 14–15, 17–18</span>
116. <span id="cite_note-117">[↑](#cite_ref-117) Sorenson, Jonathan P. (2004). "An analysis of the generalized binary GCD algorithm". [*High primes and misdemeanours: lectures in honour of the 60th birthday of Hugh Cowie Williams*](https://books.google.com/books?id=udr3tHHwBl0C&pg=PA327). Fields Institute Communications. Vol. 41. Providence, RI: American Mathematical Society. pp. 327–340. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9780821887592](https://en.wikipedia.org/wiki/Special:BookSources/9780821887592). [MR](https://en.wikipedia.org/wiki/MR_(identifier)) [2076257](https://mathscinet.ams.org/mathscinet-getitem?mr=2076257). “The algorithms that are used the most in practice today \[for computing greatest common divisors\] are probably the binary algorithm and Euclid's algorithm for smaller numbers, and either Lehmer's algorithm or Lebealean's version of the *k*-ary GCD algorithm for larger numbers.”</span>
117. <span id="cite_note-118">[↑](#cite_ref-118) [Knuth 1997](#CITEREFKnuth1997), pp. 321–323</span>
118. <span id="cite_note-119">[↑](#cite_ref-119) Stein, J. (1967). "Computational problems associated with Racah algebra". *Journal of Computational Physics*. **1** (3): 397–405. [Bibcode](https://en.wikipedia.org/wiki/Bibcode_(identifier)):[1967JCoPh...1..397S](https://scixplorer.org/abs/1967JCoPh...1..397S). [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1016/0021-9991(67)90047-2](https://doi.org/10.1016%2F0021-9991%2867%2990047-2).</span>
119. <span id="cite_note-120">[↑](#cite_ref-120) [Knuth 1997](#CITEREFKnuth1997), p. 328</span>
120. <span id="cite_note-121">[↑](#cite_ref-121) [Lehmer, D. H.](https://en.wikipedia.org/wiki/Derrick_Henry_Lehmer) (1938). "Euclid's Algorithm for Large Numbers". *The American Mathematical Monthly*. **45** (4): 227–233. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.2307/2302607](https://doi.org/10.2307%2F2302607). [JSTOR](https://en.wikipedia.org/wiki/JSTOR_(identifier)) [2302607](https://www.jstor.org/stable/2302607).</span>
121. <span id="cite_note-122">[↑](#cite_ref-122) Sorenson, J. (1994). "Two fast GCD algorithms". *J. Algorithms*. **16** (1): 110–144. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1006/jagm.1994.1006](https://doi.org/10.1006%2Fjagm.1994.1006).</span>
122. <span id="cite_note-123">[↑](#cite_ref-123) Weber, K. (1995). ["The accelerated GCD algorithm"](https://doi.org/10.1145%2F200979.201042). *ACM Trans. Math. Softw*. **21** (1): 111–122. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1145/200979.201042](https://doi.org/10.1145%2F200979.201042). [S2CID](https://en.wikipedia.org/wiki/S2CID_(identifier)) [14934919](https://api.semanticscholar.org/CorpusID:14934919).</span>
123. <span id="cite_note-124">[↑](#cite_ref-124) [Aho, A.](https://en.wikipedia.org/wiki/Alfred_Aho); [Hopcroft, J.](https://en.wikipedia.org/wiki/John_Hopcroft); [Ullman, J.](https://en.wikipedia.org/wiki/Jeffrey_Ullman) (1974). [*The Design and Analysis of Computer Algorithms*](https://archive.org/details/designanalysisof00ahoarich/page/300). New York: Addison–Wesley. pp. [300–310](https://archive.org/details/designanalysisof00ahoarich/page/300). [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-201-00029-6](https://en.wikipedia.org/wiki/Special:BookSources/0-201-00029-6).</span>
124. <span id="cite_note-125">[↑](#cite_ref-125) [Schönhage, A.](https://en.wikipedia.org/wiki/Arnold_Schönhage) (1971). "Schnelle Berechnung von Kettenbruchentwicklungen". *Acta Informatica* (in German). **1** (2): 139–144. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1007/BF00289520](https://doi.org/10.1007%2FBF00289520). [S2CID](https://en.wikipedia.org/wiki/S2CID_(identifier)) [34561609](https://api.semanticscholar.org/CorpusID:34561609).</span>
125. <span id="cite_note-126">[↑](#cite_ref-126) Cesari, G. (1998). "Parallel implementation of Schönhage's integer GCD algorithm". In G. Buhler (ed.). *Algorithmic Number Theory: Proc. ANTS-III, Portland, OR*. Lecture Notes in Computer Science. Vol. 1423. New York: Springer-Verlag. pp. 64–76.</span>
126. <span id="cite_note-127">[↑](#cite_ref-127) Stehlé, D.; Zimmermann, P. (2005). "[Gal's accurate tables](https://en.wikipedia.org/wiki/Gal's_accurate_tables) method revisited". *Proceedings of the 17th IEEE Symposium on Computer Arithmetic (ARITH-17)*. Los Alamitos, CA: [IEEE Computer Society Press](https://en.wikipedia.org/wiki/IEEE_Computer_Society_Press).</span>
127. <span id="cite_note-Lang_1984-128">[1](#cite_ref-Lang_1984_128-0) [2](#cite_ref-Lang_1984_128-1) [3](#cite_ref-Lang_1984_128-2) [Lang, S.](https://en.wikipedia.org/wiki/Serge_Lang) (1984). *Algebra* (2nd ed.). Menlo Park, CA: Addison–Wesley. pp. 190–194. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-201-05487-6](https://en.wikipedia.org/wiki/Special:BookSources/0-201-05487-6).</span>
128. <span id="cite_note-weinberger-129">[1](#cite_ref-weinberger_129-0) [2](#cite_ref-weinberger_129-1) Weinberger, P. (1973). "On Euclidean rings of algebraic integers". *Proc. Sympos. Pure Math*. Proceedings of Symposia in Pure Mathematics. **24**. Providence, Rhode Island: 321–332. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1090/pspum/024/0337902](https://doi.org/10.1090%2Fpspum%2F024%2F0337902). [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9780821814246](https://en.wikipedia.org/wiki/Special:BookSources/9780821814246).`{{`[`cite journal`](https://en.wikipedia.org/wiki/Template:Cite_journal)`}}`: CS1 maint: periodical has ISBN ([link](https://en.wikipedia.org/wiki/Category:CS1_maint:_periodical_has_ISBN))</span>
129. <span id="cite_note-stillwell151-152-130">[1](#cite_ref-stillwell151-152_130-0) [2](#cite_ref-stillwell151-152_130-1) [3](#cite_ref-stillwell151-152_130-2) [Stillwell 2003](#CITEREFStillwell2003), pp. 151–152</span>
130. <span id="cite_note-131">[↑](#cite_ref-131) Boyer, C. B.; [Merzbach, U. C.](https://en.wikipedia.org/wiki/Uta_Merzbach) (1991). [*A History of Mathematics*](https://archive.org/details/historyofmathema00boye/page/116) (2nd ed.). New York: Wiley. pp. [116–117](https://archive.org/details/historyofmathema00boye/page/116). [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-471-54397-7](https://en.wikipedia.org/wiki/Special:BookSources/0-471-54397-7).</span>
131. <span id="cite_note-132">[↑](#cite_ref-132) [Cajori, F](https://en.wikipedia.org/wiki/Florian_Cajori) (1894). [*A History of Mathematics*](https://archive.org/details/in.ernet.dli.2015.73802). New York: Macmillan. p. [70](https://archive.org/details/in.ernet.dli.2015.73802/page/n78). Reprinted, Dover Publications, 2004, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-486-43874-0](https://en.wikipedia.org/wiki/Special:BookSources/0-486-43874-0)</span>
132. <span id="cite_note-133">[↑](#cite_ref-133) Joux, Antoine (2009). [*Algorithmic Cryptanalysis*](https://books.google.com/books?id=buQajqt-_iUC&pg=PA33). CRC Press. p. 33. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9781420070033](https://en.wikipedia.org/wiki/Special:BookSources/9781420070033).</span>
133. <span id="cite_note-134">[↑](#cite_ref-134) Fuks, D. B.; [Tabachnikov, Serge](https://en.wikipedia.org/wiki/Sergei_Tabachnikov) (2007). [*Mathematical Omnibus: Thirty Lectures on Classic Mathematics*](https://books.google.com/books?id=IiG9AwAAQBAJ&pg=PA13). American Mathematical Society. p. 13. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9780821843161](https://en.wikipedia.org/wiki/Special:BookSources/9780821843161).</span>
134. <span id="cite_note-135">[↑](#cite_ref-135) [Darling, David](https://en.wikipedia.org/wiki/David_J._Darling) (2004). "Khintchine's constant". [*The Universal Book of Mathematics: From Abracadabra to Zeno's Paradoxes*](https://books.google.com/books?id=HrOxRdtYYaMC&pg=PA175). John Wiley & Sons. p. 175. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9780471667001](https://en.wikipedia.org/wiki/Special:BookSources/9780471667001).</span>
135. <span id="cite_note-136">[↑](#cite_ref-136) Williams, Colin P. (2010). [*Explorations in Quantum Computing*](https://books.google.com/books?id=QE8S--WjIFwC&pg=PA277). Springer. pp. 277–278. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9781846288876](https://en.wikipedia.org/wiki/Special:BookSources/9781846288876).</span>
136. <span id="cite_note-137">[↑](#cite_ref-137) [Cox, Little & O'Shea 1997](#CITEREFCoxLittleO'Shea1997), pp. 37–46</span>
137. <span id="cite_note-138">[↑](#cite_ref-138) [Schroeder 2005](#CITEREFSchroeder2005), pp. 254–259</span>
138. <span id="cite_note-139">[↑](#cite_ref-139) [Grattan-Guinness, Ivor](https://en.wikipedia.org/wiki/Ivor_Grattan-Guinness) (1990). [*Convolutions in French Mathematics, 1800-1840: From the Calculus and Mechanics to Mathematical Analysis and Mathematical Physics. Volume II: The Turns*](https://books.google.com/books?id=_GgioErrbW8C&pg=PA1148). Science Networks: Historical Studies. Vol. 3. Basel, Boston, Berlin: Birkhäuser. p. 1148. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9783764322380](https://en.wikipedia.org/wiki/Special:BookSources/9783764322380). “Our subject here is the 'Sturm sequence' of functions defined from a function and its derivative by means of Euclid's algorithm, in order to calculate the number of real roots of a polynomial within a given interval”</span>
139. <span id="cite_note-140">[↑](#cite_ref-140) Hairer, Ernst; Nørsett, Syvert P.; Wanner, Gerhard (1993). "The Routh–Hurwitz Criterion". [*Solving Ordinary Differential Equations I: Nonstiff Problems*](https://books.google.com/books?id=F93u7VcSRyYC&pg=PA81). Springer Series in Computational Mathematics. Vol. 8 (2nd ed.). Springer. pp. 81ff. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9783540566700](https://en.wikipedia.org/wiki/Special:BookSources/9783540566700).</span>
140. <span id="cite_note-Stillwell_2003-142">[1](#cite_ref-Stillwell_2003_142-0) [2](#cite_ref-Stillwell_2003_142-1) [3](#cite_ref-Stillwell_2003_142-2) [Stillwell 2003](#CITEREFStillwell2003), pp. 101–116</span>
141. <span id="cite_note-hensley-143">[1](#cite_ref-hensley_143-0) [2](#cite_ref-hensley_143-1) [3](#cite_ref-hensley_143-2) Hensley, Doug (2006). [*Continued Fractions*](https://books.google.com/books?id=k3PVXFkweKgC&pg=PA26). World Scientific. p. 26. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9789812564771](https://en.wikipedia.org/wiki/Special:BookSources/9789812564771).</span>
142. <span id="cite_note-144">[↑](#cite_ref-144) [Dedekind, Richard](https://en.wikipedia.org/wiki/Richard_Dedekind) (1996). [*Theory of Algebraic Integers*](https://books.google.com/books?id=KZRBabJY4ewC&pg=PA222). Cambridge Mathematical Library. Cambridge University Press. pp. 22–24. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9780521565189](https://en.wikipedia.org/wiki/Special:BookSources/9780521565189).</span>
143. <span id="cite_note-145">[↑](#cite_ref-145) Johnston, Bernard L.; Richman, Fred (1997). [*Numbers and Symmetry: An Introduction to Algebra*](https://books.google.com/books?id=koUfrlgsmUcC&pg=PA44). CRC Press. p. 44. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9780849303012](https://en.wikipedia.org/wiki/Special:BookSources/9780849303012).</span>
144. <span id="cite_note-146">[↑](#cite_ref-146) Adams, William W.; Goldstein, Larry Joel (1976). [*Introduction to Number Theory*](https://archive.org/details/introductiontonu0000adam). Prentice-Hall. Exercise 24, p. 205. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9780134912820](https://en.wikipedia.org/wiki/Special:BookSources/9780134912820). “State and prove an analogue of the Chinese remainder theorem for the Gaussian integers.”</span>
145. <span id="cite_note-147">[↑](#cite_ref-147) [Stark 1978](#CITEREFStark1978), p. 290</span>
146. <span id="cite_note-148">[↑](#cite_ref-148) [Cohn 1980](#CITEREFCohn1980), pp. 104–105</span>
147. <span id="cite_note-149">[↑](#cite_ref-149) Lauritzen, Niels (2003). [*Concrete Abstract Algebra: From Numbers to Gröbner Bases*](https://books.google.com/books?id=BdAbcje-TZUC&pg=PA130). Cambridge University Press. p. 130. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9780521534109](https://en.wikipedia.org/wiki/Special:BookSources/9780521534109).</span>
148. <span id="cite_note-150">[↑](#cite_ref-150) [Lauritzen (2003)](#CITEREFLauritzen2003), p. 132</span>
149. <span id="cite_note-151">[↑](#cite_ref-151) [Lauritzen (2003)](#CITEREFLauritzen2003), p. 161</span>
150. <span id="cite_note-sharpe-152">[1](#cite_ref-sharpe_152-0) [2](#cite_ref-sharpe_152-1) Sharpe, David (1987). [*Rings and Factorization*](https://archive.org/details/ringsfactorizati0000shar). Cambridge University Press. p. [55](https://archive.org/details/ringsfactorizati0000shar/page/55). [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9780521337182](https://en.wikipedia.org/wiki/Special:BookSources/9780521337182).</span>
151. <span id="cite_note-153">[↑](#cite_ref-153) [Sharpe (1987)](#CITEREFSharpe1987), p. 52</span>
152. <span id="cite_note-154">[↑](#cite_ref-154) [Lauritzen (2003)](#CITEREFLauritzen2003), p. 131</span>
153. <span id="cite_note-155">[↑](#cite_ref-155) [Lamé, G.](https://en.wikipedia.org/wiki/Gabriel_Lamé) (1847). "Mémoire sur la résolution, en nombres complexes, de l'équation A<sup>n</sup> + B<sup>n</sup> + C<sup>n</sup> = 0". *J. Math. Pures Appl.* (in French). **12**: 172–184.</span>
154. <span id="cite_note-156">[↑](#cite_ref-156) [Edwards, H.](https://en.wikipedia.org/wiki/Harold_Edwards_(mathematician)) (2000). *Fermat's last theorem: a genetic introduction to algebraic number theory*. Springer. p. 76.</span>
155. <span id="cite_note-157">[↑](#cite_ref-157) [Cohn 1980](#CITEREFCohn1980), pp. 104–110</span>
156. <span id="cite_note-158">[↑](#cite_ref-158) [LeVeque, W. J.](https://en.wikipedia.org/wiki/William_J._LeVeque) (2002) \[1956\]. [*Topics in Number Theory, Volumes I and II*](https://archive.org/details/topicsinnumberth0000leve). New York: Dover Publications. pp. II:57, 81. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-486-42539-9](https://en.wikipedia.org/wiki/Special:BookSources/978-0-486-42539-9). [Zbl](https://en.wikipedia.org/wiki/Zbl_(identifier)) [1009.11001](https://zbmath.org/?format=complete&q=an:1009.11001).</span>
157. <span id="cite_note-Clark_1994-159">[1](#cite_ref-Clark_1994_159-0) [2](#cite_ref-Clark_1994_159-1) Clark, D. A. (1994). ["A quadratic field which is Euclidean but not norm-Euclidean"](https://doi.org/10.1007%2FBF02567617). *Manuscripta Mathematica*. **83** (1): 327–330. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1007/BF02567617](https://doi.org/10.1007%2FBF02567617). [S2CID](https://en.wikipedia.org/wiki/S2CID_(identifier)) [895185](https://api.semanticscholar.org/CorpusID:895185). [Zbl](https://en.wikipedia.org/wiki/Zbl_(identifier)) [0817.11047](https://zbmath.org/?format=complete&q=an:0817.11047).</span>
158. <span id="cite_note-bgv-160">[1](#cite_ref-bgv_160-0) [2](#cite_ref-bgv_160-1) [3](#cite_ref-bgv_160-2) [Bueso, Gómez-Torrecillas & Verschoren (2003)](#CITEREFBuesoGómez-TorrecillasVerschoren2003); see pp. 37-38 for non-commutative extensions of the Euclidean algorithm and Corollary 4.35, p. 40, for more examples of noncommutative rings to which they apply.</span>
159. <span id="cite_note-entgtrg-161">[1](#cite_ref-entgtrg_161-0) [2](#cite_ref-entgtrg_161-1) [Davidoff, Giuliana](https://en.wikipedia.org/wiki/Giuliana_Davidoff); Sarnak, Peter; Valette, Alain (2003). ["2.6 The Arithmetic of Integer Quaternions"](https://books.google.com/books?id=AlvfFDJOGZ8C&pg=PA59). [*Elementary Number Theory, Group Theory and Ramanujan Graphs*](https://en.wikipedia.org/wiki/Elementary_Number_Theory,_Group_Theory_and_Ramanujan_Graphs). London Mathematical Society Student Texts. Vol. 55. Cambridge University Press. pp. 59–70. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9780521531436](https://en.wikipedia.org/wiki/Special:BookSources/9780521531436).</span>
160. <span id="cite_note-162">[↑](#cite_ref-162) Ribenboim, Paulo (2001). [*Classical Theory of Algebraic Numbers*](https://books.google.com/books?id=u5443xdaNZcC&pg=PA104). Universitext. Springer-Verlag. p. 104. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9780387950709](https://en.wikipedia.org/wiki/Special:BookSources/9780387950709).</span>

## Bibliography

- Bueso, José; Gómez-Torrecillas, José; Verschoren, Alain (2003). *Algorithmic Methods in Non-Commutative Algebra: Applications to Quantum Groups*. Mathematical Modelling: Theory and Applications. Vol. 17. Kluwer Academic Publishers, Dordrecht. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1007/978-94-017-0285-0](https://doi.org/10.1007%2F978-94-017-0285-0). [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [1-4020-1402-3](https://en.wikipedia.org/wiki/Special:BookSources/1-4020-1402-3). [MR](https://en.wikipedia.org/wiki/MR_(identifier)) [2006329](https://mathscinet.ams.org/mathscinet-getitem?mr=2006329).
- [Cohen, H.](https://en.wikipedia.org/wiki/Henri_Cohen_(number_theorist)) (1993). [*A Course in Computational Algebraic Number Theory*](https://books.google.com/books?id=hXGr-9l1DXcC). New York: Springer-Verlag. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-387-55640-0](https://en.wikipedia.org/wiki/Special:BookSources/0-387-55640-0).
- Cohn, H. (1980). [*Advanced Number Theory*](https://archive.org/details/Cohn_Harvey_-_Advanced_Number_Theory/mode/2up). New York: Dover. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-486-64023-X](https://en.wikipedia.org/wiki/Special:BookSources/0-486-64023-X).
- [Cox, D.](https://en.wikipedia.org/wiki/David_A._Cox); Little, J.; [O'Shea, D.](https://en.wikipedia.org/wiki/Donal_O'Shea) (1997). [*Ideals, Varieties, and Algorithms: An Introduction to Computational Algebraic Geometry and Commutative Algebra*](https://books.google.com/books?id=7eLkq0wQytAC) (2nd ed.). Springer-Verlag. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-387-94680-2](https://en.wikipedia.org/wiki/Special:BookSources/0-387-94680-2).
- [Crandall, R.](https://en.wikipedia.org/wiki/Richard_Crandall); [Pomerance, C.](https://en.wikipedia.org/wiki/Carl_Pomerance) (2001). *Prime Numbers: A Computational Perspective* (1st ed.). New York: Springer-Verlag. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-387-94777-9](https://en.wikipedia.org/wiki/Special:BookSources/0-387-94777-9).
- [Lejeune Dirichlet, P. G.](https://en.wikipedia.org/wiki/Peter_Gustav_Lejeune_Dirichlet) (1894). [Dedekind, Richard](https://en.wikipedia.org/wiki/Richard_Dedekind) (ed.). [*Vorlesungen über Zahlentheorie (Lectures on Number Theory)*](https://archive.org/details/vorlesungenberz02dirigoog) (in German). Braunschweig: Vieweg. [LCCN](https://en.wikipedia.org/wiki/LCCN_(identifier)) [03005859](https://lccn.loc.gov/03005859). [OCLC](https://en.wikipedia.org/wiki/OCLC_(identifier)) [490186017](https://search.worldcat.org/oclc/490186017).. See also [Vorlesungen über Zahlentheorie](https://en.wikipedia.org/wiki/Vorlesungen_über_Zahlentheorie)
- [Knuth, D. E.](https://en.wikipedia.org/wiki/Donald_Knuth) (1997). *[The Art of Computer Programming](https://en.wikipedia.org/wiki/The_Art_of_Computer_Programming), Volume 2: Seminumerical Algorithms* (3rd ed.). Addison–Wesley. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-201-89684-2](https://en.wikipedia.org/wiki/Special:BookSources/0-201-89684-2).
- [LeVeque, W. J.](https://en.wikipedia.org/wiki/William_J._LeVeque) (1996) \[1977\]. *Fundamentals of Number Theory*. New York: Dover. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-486-68906-9](https://en.wikipedia.org/wiki/Special:BookSources/0-486-68906-9).
- Mollin, R. A. (2008). *Fundamental Number Theory with Applications* (2nd ed.). Boca Raton: Chapman & Hall/CRC. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-1-4200-6659-3](https://en.wikipedia.org/wiki/Special:BookSources/978-1-4200-6659-3).
- [Ore, O.](https://en.wikipedia.org/wiki/Øystein_Ore) (1948). [*Number Theory and Its History*](https://archive.org/details/numbertheoryitsh00ore). New York: McGraw–Hill.
- Rosen, K. H. (2000). *Elementary Number Theory and its Applications* (4th ed.). Reading, MA: Addison–Wesley. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-201-87073-8](https://en.wikipedia.org/wiki/Special:BookSources/0-201-87073-8).
- [Schroeder, M.](https://en.wikipedia.org/wiki/Manfred_R._Schroeder) (2005). *Number Theory in Science and Communication* (4th ed.). Springer-Verlag. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-387-15800-6](https://en.wikipedia.org/wiki/Special:BookSources/0-387-15800-6).
- [Stark, H.](https://en.wikipedia.org/wiki/Harold_Stark) (1978). [*An Introduction to Number Theory*](https://archive.org/details/introductiontonu00star_0). MIT Press. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-262-69060-8](https://en.wikipedia.org/wiki/Special:BookSources/0-262-69060-8).
- [Stillwell, J.](https://en.wikipedia.org/wiki/John_Stillwell) (1997). *Numbers and Geometry*. New York: Springer-Verlag. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-387-98289-2](https://en.wikipedia.org/wiki/Special:BookSources/0-387-98289-2).
- Stillwell, J. (2003). *Elements of Number Theory*. New York: Springer-Verlag. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-387-95587-9](https://en.wikipedia.org/wiki/Special:BookSources/0-387-95587-9).
- Tattersall, J. J. (2005). *Elementary Number Theory in Nine Chapters*. Cambridge: [Cambridge University Press](https://en.wikipedia.org/wiki/Cambridge_University_Press). [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-521-85014-8](https://en.wikipedia.org/wiki/Special:BookSources/978-0-521-85014-8).

## External links

- [Demonstrations of Euclid's algorithm](http://www.math.sc.edu/~sumner/numbertheory/euclidean/euclidean.html)
- <span id="Reference-Mathworld-Euclidean_Algorithm"></span>[Weisstein, Eric W.](https://en.wikipedia.org/wiki/Eric_W._Weisstein) ["Euclidean Algorithm"](https://mathworld.wolfram.com/EuclideanAlgorithm.html). *[MathWorld](https://en.wikipedia.org/wiki/MathWorld)*.
- [Euclid's Algorithm](http://www.cut-the-knot.org/blue/Euclid.shtml) at [cut-the-knot](https://en.wikipedia.org/wiki/Cut-the-knot)
- [Euclid's algorithm](https://planetmath.org/EuclidsAlgorithm) at [PlanetMath](https://en.wikipedia.org/wiki/PlanetMath).
- [The Euclidean Algorithm](http://www.mathpages.com/home/kmath384.htm) at MathPages
- [Euclid's Game](http://www.cut-the-knot.org/blue/EuclidAlg.shtml) at [cut-the-knot](https://en.wikipedia.org/wiki/Cut-the-knot)
- [Music and Euclid's algorithm](http://plus.maths.org/issue40/features/wardhaugh/index.html) [Archived](https://web.archive.org/web/20070809225041/http://www.plus.maths.org/issue40/features/wardhaugh/index.html) 2007-08-09 at the [Wayback Machine](https://en.wikipedia.org/wiki/Wayback_Machine)
