---
title: "Euclid's lemma"
source: https://en.wikipedia.org/wiki/Euclid%27s_lemma
revision: 1363371139
permalink: https://en.wikipedia.org/w/index.php?oldid=1363371139
last_modified: 2026-07-09T19:50:11Z
license: CC BY-SA 4.0 (Wikipedia contributors)
---

![Title page of Sir Henry Billingsley's first English version of Euclid's Elements, 1570.](https://thumb.wikimedia.org/wikipedia/commons/thumb/c/cf/Title_page_of_Sir_Henry_Billingsley%27s_first_English_version_of_Euclid%27s_Elements%2C_1570_%28560x900%29.jpg/250px-Title_page_of_Sir_Henry_Billingsley%27s_first_English_version_of_Euclid%27s_Elements%2C_1570_%28560x900%29.jpg)

In [algebra](https://en.wikipedia.org/wiki/Algebra) and [number theory](https://en.wikipedia.org/wiki/Number_theory), **Euclid's lemma** is a [lemma](Lemma_%28mathematics%29.md) that captures a fundamental property of [prime numbers](Prime_number.md):[\[note 1\]](#cite_note-4)

**Euclid's lemma**—If a prime *p* divides the product *ab* of two integers *a* and *b*, then *p* must divide at least one of those integers *a* or *b*.

For example, if *p* = 19, *a* = 133, *b* = 143, then *ab* = 133 × 143 = 19019, and since this is divisible by 19, the lemma implies that one or both of 133 or 143 must be as well. In fact, 133 = 19 × 7.

The lemma first appeared in [Euclid](https://en.wikipedia.org/wiki/Euclid)'s *[Elements](https://en.wikipedia.org/wiki/Euclid's_Elements)*, and is a fundamental result in elementary number theory.

If the premise of the lemma does not hold, that is, if *p* is a [composite number](https://en.wikipedia.org/wiki/Composite_number), its consequent may be either true or false. For example, in the case of *p* = 10, *a* = 4, *b* = 15, composite number 10 divides *ab* = 4 × 15 = 60, but 10 divides neither 4 nor 15.

This property is the key in the proof of the [fundamental theorem of arithmetic](https://en.wikipedia.org/wiki/Fundamental_theorem_of_arithmetic).[\[note 2\]](#cite_note-5) It is used to define [prime elements](https://en.wikipedia.org/wiki/Prime_element), a generalization of prime numbers to arbitrary [commutative rings](https://en.wikipedia.org/wiki/Commutative_ring). Euclid's lemma shows that in the integers [irreducible elements](https://en.wikipedia.org/wiki/Irreducible_element) are also prime elements. The proof uses [induction](Mathematical_induction.md) so it does not apply to all [integral domains](https://en.wikipedia.org/wiki/Integral_domain).

## Formulations

Euclid's lemma is commonly used in the following equivalent form:

**Theorem**—If $p$ is a prime number that divides the product $ab$ and does not divide $a,$ then it divides $b.$

Euclid's lemma can be generalized as follows from prime numbers to any integers.

**Theorem**—If an integer *n* divides the product *ab* of two integers, and is [coprime](https://en.wikipedia.org/wiki/Coprime_integers) with *a*, then *n* divides *b*.

This is a generalization because a prime number p is coprime with an integer a if and only if p does not divide a.

## History

The lemma first appears as proposition 30 in Book VII of [Euclid](https://en.wikipedia.org/wiki/Euclid)'s *[Elements](https://en.wikipedia.org/wiki/Euclid's_Elements)*. It is included in practically every book that covers elementary number theory.[\[4\]](#cite_note-DA1-6)[\[5\]](#cite_note-7)[\[6\]](#cite_note-8)[\[7\]](#cite_note-9)[\[8\]](#cite_note-10)

The generalization of the lemma to integers appeared in [Jean Prestet](https://en.wikipedia.org/wiki/Jean_Prestet)'s textbook *Nouveaux Elémens de Mathématiques* in 1689.[\[9\]](#cite_note-11)

In [Carl Friedrich Gauss](https://en.wikipedia.org/wiki/Carl_Friedrich_Gauss)'s treatise *[Disquisitiones Arithmeticae](https://en.wikipedia.org/wiki/Disquisitiones_Arithmeticae)*, the statement of the lemma is Euclid's Proposition 14 (Section 2), which he uses to prove the uniqueness of the decomposition product of prime factors of an integer (Theorem 16), admitting the existence as "obvious". From this existence and uniqueness he then deduces the generalization of prime numbers to integers.[\[10\]](#cite_note-DA2-12) For this reason, the generalization of Euclid's lemma is sometimes referred to as Gauss's lemma, but some believe this usage is incorrect[\[11\]](#cite_note-13) due to confusion with [Gauss's lemma on quadratic residues](https://en.wikipedia.org/wiki/Gauss's_lemma_(number_theory)).

## Proofs

The two first subsections, are proofs of the generalized version of Euclid's lemma, namely that: *if n divides ab and is [coprime](https://en.wikipedia.org/wiki/Coprime) with a then it divides b.*

The original Euclid's lemma follows immediately, since, if n is prime then it divides a or does not divide a in which case it is coprime with a so per the generalized version it divides b.

### <span id="Using_B.C3.A9zout.27s_identity"></span>Using Bézout's identity

In modern mathematics, a common proof involves [Bézout's identity](https://en.wikipedia.org/wiki/Bézout's_identity), which was unknown at Euclid's time.[\[12\]](#cite_note-14) Bézout's identity states that if *x* and *y* are [coprime integers](https://en.wikipedia.org/wiki/Coprime_integers) (i.e. they share no common divisors other than 1 and −1) there exist integers *r* and *s* such that

$rx+sy = 1.$

Let *a* and *n* be coprime, and assume that *n*\|*ab*[\[note 3\]](#cite_note-define_divide_operator-15). By Bézout's identity, there are *r* and *s* such that

$rn+sa = 1.$

Multiply both sides by *b*:

$rnb+sab = b.$

The first term on the left is divisible by *n*, and the second term is divisible by *ab*, which by hypothesis is divisible by *n*. Therefore their sum, *b*, is also divisible by *n*.

### By induction

The following proof is inspired by Euclid's version of [Euclidean algorithm](Euclidean_algorithm.md), which proceeds by using only subtractions.

Suppose that $n \mid ab$ and that n and a are [coprime](https://en.wikipedia.org/wiki/Coprime) (that is, their [greatest common divisor](Greatest_common_divisor.md) is 1). One has to prove that n divides b. Since $n \mid ab,$ there exists an integer q such that

$nq=ab.$

Without loss of generality, one can suppose that n, q, a, and b are positive, since the divisibility relation is independent of the signs of the involved integers.

To prove the theorem by [strong induction](https://en.wikipedia.org/wiki/Strong_induction), we suppose that it has been proved for all smaller values of ab. There are three cases:

1.  If *n* = *a*, coprimality implies *n* = 1, and n divides b trivially.
2.  If *n* \< *a*, then subtracting $nb$ from both sides gives\
    \
    $n(q-b)=(a-n)b.$\
    \
    Thus, n divides (*a* – *n*) *b*. Since we assumed that n and a are coprime, it follows that *a* – *n* and n must be coprime. (If not, their greatest common divisor d would divide their sum a as well as n, contradicting our assumption.)\
    \
    The conclusion therefore follows by induction hypothesis, since 0 \< (*a* – *n*) *b* \< *ab*.
3.  If *n* \> *a* then subtracting $aq$ from both sides gives\
    \
    $(n-a)q=a(b-q).$\
    \
    Thus, *n* - *a* divides *a* (*b* - *q*). Since (as in the previous case), *n* – *a* and a are coprime, and since 0 \< *b* - *q* \< *b*, then the induction hypothesis implies that *n* − *a* divides *b* − *q*; that is, $b-q=r(n-a)$ for some integer r. So, $(n-a)q=ar(n-a),$ and, by dividing by *n* − *a*, one has $q=ar.$ Therefore, $ab=nq=anr,$ and by dividing by a, one gets $b=nr,$ the desired conclusion.

### Proof of *Elements*

Euclid's lemma is proved at the Proposition 30 in Book VII of [Euclid's *Elements*](https://en.wikipedia.org/wiki/Euclid's_Elements). The original proof is difficult to understand as is, so we quote the commentary from [Euclid (1956](#CITEREFEuclid1956), pp. 319–332).

<span id="Proposition_19"></span>Proposition 19  
If four numbers be proportional, the number produced from the first and fourth is equal to the number produced from the second and third; and, if the number produced from the first and fourth be equal to that produced from the second and third, the four numbers are proportional.[\[note 4\]](#cite_note-17)

<span id="Proposition_20"></span>Proposition 20  
The least numbers of those that have the same ratio with them measures those that have the same ratio the same number of times—the greater the greater and the less the less.[\[note 5\]](#cite_note-19)

<span id="Proposition_21"></span>Proposition 21  
Numbers prime to one another are the least of those that have the same ratio with them.[\[note 6\]](#cite_note-21)

<span id="Proposition_29"></span>Proposition 29  
Any prime number is prime to any number it does not measure.[\[note 7\]](#cite_note-23)

<span id="Proposition_30"></span>Proposition 30  
If two numbers, by multiplying one another, make the same number, and any prime number measures the product, it also measures one of the original numbers.[\[note 8\]](#cite_note-25)

Proof of 30  
If *c*, a prime number, measure *ab*, *c* measures either *a* or *b*.\
Suppose *c* does not measure *a*.\
Therefore *c*, *a* are prime to one another. ［[VII. 29](#Proposition_29)］\
Suppose *ab*=*mc*.\
Therefore *c* : *a* = *b* : *m*. ［[VII. 19](#Proposition_19)］\
Hence ［[VII. 20](#Proposition_20), [21](#Proposition_21)］ *b*=*nc*, where *n* is some integer.\
Therefore *c* measures *b*.\
Similarly, if *c* does not measure *b*, *c* measures *a*.\
Therefore *c* measures one or other of the two numbers *a*, *b*.\
[Q.E.D.](https://en.wikipedia.org/wiki/Q.E.D.)[\[18\]](#cite_note-26)

## See also

- [Bézout's identity](https://en.wikipedia.org/wiki/Bézout's_identity)
- [Euclidean algorithm](Euclidean_algorithm.md)
- [Fundamental theorem of arithmetic](https://en.wikipedia.org/wiki/Fundamental_theorem_of_arithmetic)
- [Irreducible element](https://en.wikipedia.org/wiki/Irreducible_element)
- [Prime element](https://en.wikipedia.org/wiki/Prime_element)
- [Prime number](Prime_number.md)
- [Prime ideal](https://en.wikipedia.org/wiki/Prime_ideal)

## Footnotes

### Notes

1.  <span id="cite_note-4">[↑](#cite_ref-4) It is also called **Euclid's first theorem**[\[1\]](#cite_note-1)[\[2\]](#cite_note-2) although that name more properly belongs to the [side-angle-side condition](https://en.wikipedia.org/wiki/Solution_of_triangles) for showing that [triangles](https://en.wikipedia.org/wiki/Triangle) are [congruent](https://en.wikipedia.org/wiki/Congruence_(geometry)).[\[3\]](#cite_note-3)</span>
2.  <span id="cite_note-5">[↑](#cite_ref-5) In general, to show that a [domain](https://en.wikipedia.org/wiki/Integral_domain) is a [unique factorization domain](https://en.wikipedia.org/wiki/Unique_factorization_domain), it suffices to prove Euclid's lemma and the [ascending chain condition on principal ideals](https://en.wikipedia.org/wiki/Ascending_chain_condition_on_principal_ideals).</span>
3.  <span id="cite_note-define_divide_operator-15">[↑](#cite_ref-define_divide_operator_15-0) The notation *n*\|*ab* means that *n* divides *ab*.</span>
4.  <span id="cite_note-17">[↑](#cite_ref-17) If *a* ： *b*=*c* ： *d*, then *ad*=*bc*; and conversely.[\[13\]](#cite_note-16)</span>
5.  <span id="cite_note-19">[↑](#cite_ref-19) If *a* ： *b*=*c* ： *d*, and *a*, *b* are the least numbers among those that have the same ratio, then *c*=*na*, *d*=*nb*, where *n* is some integer.[\[14\]](#cite_note-18)</span>
6.  <span id="cite_note-21">[↑](#cite_ref-21) If *a* ： *b*=*c* ： *d*, and *a*, *b* are prime to one another, then *a*, *b* are the least numbers among those that have the same ratio.[\[15\]](#cite_note-20)</span>
7.  <span id="cite_note-23">[↑](#cite_ref-23) If *a* is prime and does not measure *b*, then *a*, *b* are prime to one another.[\[16\]](#cite_note-22)</span>
8.  <span id="cite_note-25">[↑](#cite_ref-25) If *c*, a prime number, measure *ab*, *c* measures either *a* or *b*.[\[17\]](#cite_note-24)</span>

### Citations

1.  <span id="cite_note-1">[↑](#cite_ref-1) [Bajnok 2013](#CITEREFBajnok2013), Theorem 14.5</span>
2.  <span id="cite_note-2">[↑](#cite_ref-2) [Joyner, Kreminski & Turisco 2004](#CITEREFJoynerKreminskiTurisco2004), Proposition 1.5.8, p. 25</span>
3.  <span id="cite_note-3">[↑](#cite_ref-3) [Martin 2012](#CITEREFMartin2012), p. 125</span>
4.  <span id="cite_note-DA1-6">[↑](#cite_ref-DA1_6-0) [Gauss 2001](#CITEREFGauss2001), p. 14</span>
5.  <span id="cite_note-7">[↑](#cite_ref-7) [Hardy, Wright & Wiles 2008](#CITEREFHardyWrightWiles2008), Theorem 3</span>
6.  <span id="cite_note-8">[↑](#cite_ref-8) [Ireland & Rosen 2010](#CITEREFIrelandRosen2010), Proposition 1.1.1</span>
7.  <span id="cite_note-9">[↑](#cite_ref-9) [Landau 1999](#CITEREFLandau1999), Theorem 15</span>
8.  <span id="cite_note-10">[↑](#cite_ref-10) [Riesel 1994](#CITEREFRiesel1994), Theorem A2.1</span>
9.  <span id="cite_note-11">[↑](#cite_ref-11) [Euclid 1994](#CITEREFEuclid1994), pp. 338–339</span>
10. <span id="cite_note-DA2-12">[↑](#cite_ref-DA2_12-0) [Gauss 2001](#CITEREFGauss2001), Article 19</span>
11. <span id="cite_note-13">[↑](#cite_ref-13) <span id="Reference-Mathworld-Euclid's_Lemma"></span>[Weisstein, Eric W.](https://en.wikipedia.org/wiki/Eric_W._Weisstein) ["Euclid's Lemma"](https://mathworld.wolfram.com/EuclidsLemma.html). *[MathWorld](https://en.wikipedia.org/wiki/MathWorld)*.</span>
12. <span id="cite_note-14">[↑](#cite_ref-14) [Hardy, Wright & Wiles 2008](#CITEREFHardyWrightWiles2008), §2.10</span>
13. <span id="cite_note-16">[↑](#cite_ref-16) [Euclid 1956](#CITEREFEuclid1956), p. 319</span>
14. <span id="cite_note-18">[↑](#cite_ref-18) [Euclid 1956](#CITEREFEuclid1956), p. 321</span>
15. <span id="cite_note-20">[↑](#cite_ref-20) [Euclid 1956](#CITEREFEuclid1956), p. 323</span>
16. <span id="cite_note-22">[↑](#cite_ref-22) [Euclid 1956](#CITEREFEuclid1956), p. 331</span>
17. <span id="cite_note-24">[↑](#cite_ref-24) [Euclid 1956](#CITEREFEuclid1956), p. 332</span>
18. <span id="cite_note-26">[↑](#cite_ref-26) [Euclid 1956](#CITEREFEuclid1956), pp. 331−332</span>

## References

- Bajnok, Béla (2013), [*An Invitation to Abstract Mathematics*](https://books.google.com/books?id=cNFzKnvxXoAC&pg=PA214), [Undergraduate Texts in Mathematics](https://en.wikipedia.org/wiki/Undergraduate_Texts_in_Mathematics), Springer, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-1-4614-6636-9](https://en.wikipedia.org/wiki/Special:BookSources/978-1-4614-6636-9).
- [Euclid](https://en.wikipedia.org/wiki/Euclid) (1956), [*The Thirteen Books of the Elements*](https://archive.org/details/thirteenbooksofe00eucl), vol. 2 (Books III-IX), translated by [Heath, Thomas Little](https://en.wikipedia.org/wiki/Thomas_Little_Heath), Dover Publications, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-486-60089-5](https://en.wikipedia.org/wiki/Special:BookSources/978-0-486-60089-5) `{{`[`citation`](https://en.wikipedia.org/wiki/Template:Citation)`}}`: ISBN / Date incompatibility ([help](https://en.wikipedia.org/wiki/Help:CS1_errors#invalid_isbn_date))- [vol. 2](https://books.google.com/books?id=lxkPAAAAIAAJ)
- [Euclid](https://en.wikipedia.org/wiki/Euclid) (1994), *Les Éléments, traduction, commentaires et notes* (in French), vol. 2, translated by Vitrac, Bernard, pp. 338–339, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [2-13-045568-9](https://en.wikipedia.org/wiki/Special:BookSources/2-13-045568-9)
- [Gauss, Carl Friedrich](https://en.wikipedia.org/wiki/Carl_Friedrich_Gauss) (2001), *[Disquisitiones Arithmeticae](https://en.wikipedia.org/wiki/Disquisitiones_Arithmeticae)*, translated by Clarke, Arthur A. (Second, corrected ed.), New Haven, CT: Yale University Press, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-300-09473-2](https://en.wikipedia.org/wiki/Special:BookSources/978-0-300-09473-2)
- Gauss, Carl Friedrich (1981), *Untersuchungen uber hohere Arithmetik* \[*Investigations on higher arithmetic*\], translated by Maser, H. (Second ed.), New York: Chelsea, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-8284-0191-3](https://en.wikipedia.org/wiki/Special:BookSources/978-0-8284-0191-3)
- [Hardy, G. H.](https://en.wikipedia.org/wiki/G._H._Hardy); [Wright, E. M.](https://en.wikipedia.org/wiki/E._M._Wright); [Wiles, A. J.](https://en.wikipedia.org/wiki/Andrew_Wiles) (2008-09-15), *[An Introduction to the Theory of Numbers](https://en.wikipedia.org/wiki/An_Introduction_to_the_Theory_of_Numbers)* (6th ed.), Oxford: [Oxford University Press](https://en.wikipedia.org/wiki/Oxford_University_Press), [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-19-921986-5](https://en.wikipedia.org/wiki/Special:BookSources/978-0-19-921986-5)
- Ireland, Kenneth; Rosen, Michael (2010), *A Classical Introduction to Modern Number Theory* (Second ed.), New York: [Springer](https://en.wikipedia.org/wiki/Springer_Science+Business_Media), [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-1-4419-3094-1](https://en.wikipedia.org/wiki/Special:BookSources/978-1-4419-3094-1)
- Joyner, David; Kreminski, Richard; Turisco, Joann (2004), [*Applied Abstract Algebra*](https://books.google.com/books?id=s9xNsCFz_BwC&pg=PA25), JHU Press, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-8018-7822-0](https://en.wikipedia.org/wiki/Special:BookSources/978-0-8018-7822-0).
- [Landau, Edmund](https://en.wikipedia.org/wiki/Edmund_Landau) (1999), *Elementary Number Theory*, translated by [Goodman, J. E.](https://en.wikipedia.org/wiki/Jacob_E._Goodman) (2nd ed.), Providence, Rhode Island: American Mathematical Society, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-821-82004-9](https://en.wikipedia.org/wiki/Special:BookSources/978-0-821-82004-9)
- Martin, G. E. (2012), [*The Foundations of Geometry and the Non-Euclidean Plane*](https://books.google.com/books?id=_ynUBwAAQBAJ&pg=PA125), Undergraduate Texts in Mathematics, Springer, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-1-4612-5725-7](https://en.wikipedia.org/wiki/Special:BookSources/978-1-4612-5725-7).
- [Riesel, Hans](https://en.wikipedia.org/wiki/Hans_Riesel) (1994), *Prime Numbers and Computer Methods for Factorization* (2nd ed.), Boston: Birkhäuser, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-8176-3743-9](https://en.wikipedia.org/wiki/Special:BookSources/978-0-8176-3743-9).

## External links

- [Weisstein, Eric W.](https://en.wikipedia.org/wiki/Eric_W._Weisstein) ["Euclid's Lemma"](https://mathworld.wolfram.com/EuclidsLemma.html). *[MathWorld](https://en.wikipedia.org/wiki/MathWorld)*.
