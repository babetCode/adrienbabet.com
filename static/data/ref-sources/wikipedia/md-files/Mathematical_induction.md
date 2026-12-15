---
title: "Mathematical induction"
source: https://en.wikipedia.org/wiki/Mathematical_induction
revision: 1390024110
permalink: https://en.wikipedia.org/w/index.php?oldid=1390024110
last_modified: 2026-12-07T02:33:03Z
license: CC BY-SA 4.0 (Wikipedia contributors)
---

![Mathematical induction can be informally illustrated by reference to the sequential effect of falling dominoes . \[ 1 \] \[ 2 \]](https://thumb.wikimedia.org/wikipedia/commons/thumb/9/92/Dominoeffect.png/250px-Dominoeffect.png)

**Mathematical induction** is a method for [proving](https://en.wikipedia.org/wiki/Mathematical_proof) that a statement $P(n)$ is true for every [natural number](https://en.wikipedia.org/wiki/Natural_number) $n$, that is, that the infinitely many cases $P(0), P(1), P(2), P(3), \dots$  all hold. This is done by first proving a simple case, then also showing that if we assume the claim is true for a given case, then the next case is also true. Informal metaphors help to explain this technique, such as falling dominoes or climbing a ladder:

> Mathematical induction proves that we can climb as high as we like on a ladder, by proving that we can climb onto the bottom rung (the **basis**) and that from each rung we can climb up to the next one (the **step**).

— *[Concrete Mathematics](https://en.wikipedia.org/wiki/Concrete_Mathematics)*, page 3 margins.

A **proof by induction** consists of two cases. The first, the **base case**, proves the statement for $n = 0$ without assuming any knowledge of other cases. The second case, the **induction step**, proves that *if* the statement holds for any given case $n = k$, *then* it must also hold for the next case $n = k + 1$. These two steps establish that the statement holds for every natural number $n$. The base case does not necessarily begin with $n = 0$, but often with $n = 1$, and possibly with any fixed natural number $n = N$, establishing the truth of the statement for all natural numbers $n \geq N$.

The method can be extended to prove statements about more general [well-founded](https://en.wikipedia.org/wiki/Well-founded) structures, such as [trees](https://en.wikipedia.org/wiki/Tree_(set_theory)); this generalization, known as [structural induction](https://en.wikipedia.org/wiki/Structural_induction), is used in [mathematical logic](https://en.wikipedia.org/wiki/Mathematical_logic) and [computer science](https://en.wikipedia.org/wiki/Computer_science). Mathematical induction in this extended sense is closely related to [recursion](https://en.wikipedia.org/wiki/Recursion). Mathematical induction is an [inference rule](https://en.wikipedia.org/wiki/Inference_rule) used in [formal proofs](https://en.wikipedia.org/wiki/Formal_proof), and is the foundation of most [correctness](https://en.wikipedia.org/wiki/Correctness_(computer_science)) proofs for computer programs.[\[3\]](#cite_note-3)

Despite its name, mathematical induction differs fundamentally from [inductive reasoning](https://en.wikipedia.org/wiki/Inductive_reasoning) as [used in philosophy](https://en.wikipedia.org/wiki/Problem_of_induction), in which the examination of many cases results in a probable conclusion. The mathematical method examines infinitely many cases to prove a general statement, but it does so by a finite chain of [deductive reasoning](https://en.wikipedia.org/wiki/Deductive_reasoning) involving the [variable](https://en.wikipedia.org/wiki/Variable_(mathematics)) $n$, which can take infinitely many values. The result is a rigorous proof of the statement, not an assertion of its probability.[\[4\]](#cite_note-4)

## History

According to [David E. Joyce](https://en.wikipedia.org/wiki/David_E._Joyce), there is no evidence for the use of the principle of mathematical induction in [Euclid’s](https://en.wikipedia.org/wiki/Euclid) writings.[\[5\]](#cite_note-5) Fabio Acerbi in 2000 argues that Plato’s *[Parmenides](https://en.wikipedia.org/wiki/Parmenides_(dialogue))* (c. 370 BC) contains traces of an early implicit inductive proof.[\[6\]](#cite_note-6) This interpretation has been challenged by Negrepontis and Farmaki in 2021, who further state that neither Plato nor any of the other Pythagoreans used the principle of mathematical induction.[\[7\]](#cite_note-7)

The earliest implicit proof by mathematical induction was written by [al-Karaji](https://en.wikipedia.org/wiki/Al-Karaji) around 1000 AD, who applied it to [arithmetic sequences](https://en.wikipedia.org/wiki/Arithmetic_progression) to prove the [binomial theorem](https://en.wikipedia.org/wiki/Binomial_theorem) and properties of [Pascal's triangle](https://en.wikipedia.org/wiki/Pascal's_triangle). Whilst the original work was lost, it was later referenced by [Al-Samawal al-Maghribi](https://en.wikipedia.org/wiki/Al-Samawal_al-Maghribi) in his treatise *al-Bahir fi'l-jabr (The Brilliant in Algebra)* in around 1150 AD.[\[8\]](#cite_note-FOOTNOTERashed199462–84-8)[\[9\]](#cite_note-9)[\[10\]](#cite_note-10)

Historian of mathematics [Victor J. Katz](https://en.wikipedia.org/wiki/Victor_J._Katz) writes in "A History of Mathematics: An Introduction" :

> Another important idea introduced by al-Karaji and continued by al-Samaw'al and others was that of an inductive argument for dealing with certain arithmetic sequences. Thus al-Karaji used such an argument to prove the result on the sums of integral cubes already known to [Aryabhata](https://en.wikipedia.org/wiki/Aryabhata) \[...\] Al-Karaji did not, however, state a general result for arbitrary *n*. He stated his theorem for the particular integer 10 \[...\] His proof, nevertheless, was clearly designed to be extendable to any other integer. \[...\] Al-Karaji's argument includes in essence the two basic components of a modern argument by induction, namely the [truth](https://en.wikipedia.org/wiki/Truth) of the statement for *n* = 1 (1 = 1<sup>3</sup>) and the deriving of the truth for *n* = *k* from that of *n* = *k* − 1. Of course, this second component is not explicit since, in some sense, al-Karaji's argument is in reverse; this is, he starts from *n* = 10 and goes down to 1 rather than proceeding upward. Nevertheless, his argument in *al-Fakhri* is the earliest extant proof of [the sum formula for integral cubes](https://en.wikipedia.org/wiki/Squared_triangular_number).[\[11\]](#cite_note-11)

In India, early implicit proofs by mathematical induction appear in [Bhaskara](https://en.wikipedia.org/wiki/Bhāskara_II)'s "[cyclic method](https://en.wikipedia.org/wiki/Chakravala_method)".[\[12\]](#cite_note-Induction_Bussey-12)

Another similar case (contrary to what Vacca has written, as Freudenthal carefully showed)[\[13\]](#cite_note-FOOTNOTERashed199462-13) was that of [Francesco Maurolico](https://en.wikipedia.org/wiki/Francesco_Maurolico) in his *Arithmeticorum libri duo* (1575), who used the technique to prove that the sum of the first n [odd](https://en.wikipedia.org/wiki/Parity_(mathematics)) [integers](Integer.md) is *n*<sup>2</sup>.

The earliest [rigorous](https://en.wikipedia.org/wiki/Rigour#Mathematical_proof) use of induction was by [Gersonides](https://en.wikipedia.org/wiki/Gersonides) (1288–1344).[\[14\]](#cite_note-FOOTNOTESimonson2000-14)[\[15\]](#cite_note-FOOTNOTERabinovitch1970-15) The first explicit formulation of the principle of induction was given by [Pascal](https://en.wikipedia.org/wiki/Blaise_Pascal) in his *Traité du triangle arithmétique* (1665). Another Frenchman, [Fermat](https://en.wikipedia.org/wiki/Pierre_de_Fermat), made ample use of a related principle: indirect proof by [infinite descent](https://en.wikipedia.org/wiki/Infinite_descent).

The induction hypothesis was also employed by the Swiss [Jakob Bernoulli](https://en.wikipedia.org/wiki/Jakob_Bernoulli), and from then on it became well known. The modern formal treatment of the principle came only in the 19th century, with [George Boole](https://en.wikipedia.org/wiki/George_Boole),[\[16\]](#cite_note-16) [Augustus De Morgan](https://en.wikipedia.org/wiki/Augustus_De_Morgan), [Charles Sanders Peirce](https://en.wikipedia.org/wiki/Charles_Sanders_Peirce),[\[17\]](#cite_note-FOOTNOTEPeirce1881-17)[\[18\]](#cite_note-FOOTNOTEShields1997-18) [Giuseppe Peano](https://en.wikipedia.org/wiki/Giuseppe_Peano), and [Richard Dedekind](https://en.wikipedia.org/wiki/Richard_Dedekind).[\[12\]](#cite_note-Induction_Bussey-12)

## Description

The simplest and most common form of mathematical induction infers that a statement involving a [natural number](https://en.wikipedia.org/wiki/Natural_number) n (that is, an integer *n* ≥ 0 or 1) holds for all values of n. The proof consists of two steps:

1.  The **<span id="base_case"></span>base case** (or **initial case**): prove that the statement holds for 0, or 1.
2.  The **<span id="induction_step"></span>induction step** (or **inductive step**, or **step case**): prove that for every n, if the statement holds for n, then it holds for *n* + 1. In other words, assume that the statement holds for some arbitrary natural number n, and prove that the statement holds for *n* + 1.

The hypothesis in the induction step, that the statement holds for a particular n, is called the **induction hypothesis** or **inductive hypothesis**. To prove the induction step, one assumes the induction hypothesis for n and then uses this assumption to prove that the statement holds for *n* + 1.

Authors who prefer to define natural numbers to begin at 0 use that value in the base case; those who define natural numbers to begin at 1 use that value.

## Examples

### Sum of consecutive natural numbers

Mathematical induction can be used to prove the following statement for all natural numbers $n\geq0$: $$P(n)\!:\ \ 0 + 1 + 2 + \cdots + n = \frac{n(n + 1)}{2}.$$

This states a general formula for the sum of the natural numbers less than or equal to a given number; in fact an infinite sequence of statements: $0 = \tfrac{(0)(0+1)}2$, $0+1 = \tfrac{(1)(1+1)}2$, $0+1+2 = \tfrac{(2)(2+1)}2$, etc.

**<u>Proposition.</u>** For every $n\in\mathbb{N}$, we have that $0 + 1 + 2 + \cdots + n = \tfrac{n(n + 1)}{2}.$

**Proof.** Let $P(n)$ be the statement $0 + 1 + 2 + \cdots + n = \tfrac{n(n + 1)}{2}.$ We give a proof by induction on $n$.

*Base case:* Show that the statement holds for the smallest natural number *n* = 0.

$P(0)$ is clearly true: $0 = \tfrac{0(0 + 1)}{2}\,.$

*Induction step:* Show that for every $k \geq 0$, if $P(k)$ holds, then $P(k+1)$ also holds.

Assume the induction hypothesis that for a particular $k$, the single case $n=k$ holds, meaning $P(k)$ is true: $$0 + 1 + \cdots + k = \frac{k(k+1)}2.$$ It follows that: $$(0 + 1 + 2 + \cdots + k )+ (k+1) = \frac{k(k+1)}2 + (k+1).$$

[Algebraically](https://en.wikipedia.org/wiki/Algebra), the right hand side simplifies as: $$\begin{align}
\frac{k(k+1)}{2} + (k+1) &= \frac{k(k+1) + 2(k+1)}{2} \\
&= \frac{(k+1)(k+2)}{2} \\
&= \frac{(k+1)((k+1) + 1)}{2}.
\end{align}$$

Equating the extreme left hand and right hand sides, we deduce that:$$0 + 1 + 2 + \cdots + k + (k+1) = \frac{(k+1)((k+1)+1)}2.$$ That is, the statement $P(k+1)$ also holds true, establishing the induction step.

*Conclusion:* Since both the base case and the induction step have been proved as true, by mathematical induction the statement $P(n)$ holds for every natural number $n\geq0$. [Q.E.D.](https://en.wikipedia.org/wiki/Q.E.D.)

### A trigonometric inequality

Induction is often used to prove [inequalities](https://en.wikipedia.org/wiki/Inequality_(mathematics)). As an example, we prove that $\left|\sin nx\right| \leq n\left|\sin x\right|$ for any [real number](https://en.wikipedia.org/wiki/Real_number) $x$ and natural number $n$.

At first glance, it may appear that a more general version, $\left|\sin nx\right| \leq n\left|\sin x\right|$ for *any* real numbers $n,x$, could be proven without induction; but the case $n = \frac{1}{2},\, x=\pi$ shows it may be false for non-integer values of $n$. This suggests we examine the statement specifically for *natural* values of $n$, and induction is the readiest tool.

**<u>Proposition.</u>** For any $x \in \mathbb{R}$ and $n \in \mathbb{N}$, $\left|\sin nx\right| \leq n\left|\sin x\right|$.

**Proof.** Fix an arbitrary real number $x$, and let $P(n)$ be the statement $\left|\sin nx\right| \leq n\left|\sin x\right|$. We induct on $n$.

*Base case:* The calculation $\left|\sin 0x\right| = 0 \leq 0 = 0 \left|\sin x\right|$ verifies $P(0)$.

*Induction step:* We show the [implication](https://en.wikipedia.org/wiki/Logical_consequence) $P(k) \implies P(k+1)$ for any natural number $k$. Assume the induction hypothesis: for a given value $n = k \geq 0$, the single case $P(k)$ is true. Using the [angle addition formula](https://en.wikipedia.org/wiki/List_of_trigonometric_identities) and the [triangle inequality](https://en.wikipedia.org/wiki/Absolute_value#Real_numbers), we deduce: $$\begin{align} 
\left|\sin(k+1)x\right|
&= \left|\sin kx \cos x+\sin x \cos kx\right| && \text{(angle addition)}
\\ 
&\leq \left|\sin kx \cos x\right| + \left|\sin x\,\cos kx\right| && \text{(triangle inequality)}
\\ 
&= \left|\sin kx\right|\left| \cos x\right| + \left|\sin x\right|\left|\cos kx\right| 
\\ 
&\leq \left|\sin kx\right| + \left|\sin x\right| && (\left|\cos t\right| \leq 1)
\\ 
&\leq
k\left|\sin x\right|+\left|\sin x\right| && \text{(induction hypothesis})\\ 
&= (k+1)\left|\sin x\right|.
\end{align}$$

The inequality between the extreme left-hand and right-hand quantities shows that $P(k+1)$ is true, which completes the induction step.

*Conclusion:* The proposition $P(n)$ holds for all natural numbers $n.$  Q.E.D.

## Variants

In practice, proofs by induction are often structured differently, depending on the exact nature of the property to be proven. All variants of induction are special cases of [transfinite induction](https://en.wikipedia.org/wiki/Transfinite_induction); see [below](#Transfinite_induction).[\[19\]](#cite_note-19)

### Base case other than 0 or 1

If one wishes to prove a statement, not for all natural numbers, but only for all numbers n greater than or equal to a certain number b, then the proof by induction consists of the following:

1.  Showing that the statement holds when *n* = *b*.
2.  Showing that if the statement holds for an arbitrary number *n* ≥ *b*, then the same statement also holds for *n* + 1.

This can be used, for example, to show that 2<sup>*n*</sup> ≥ *n* + 5 for *n* ≥ 3.

In this way, one can prove that some statement *P*(*n*) holds for all *n* ≥ 1, or even for all *n* ≥ −5. This form of mathematical induction is actually a special case of the previous form, because if the statement to be proved is *P*(*n*) then proving it with these two rules is equivalent with proving *P*(*n* + *b*) for all natural numbers n with an induction base case 0.[\[20\]](#cite_note-20)

#### Example: forming dollar amounts by coins

Assume an infinite supply of 4- and 5-dollar coins. Induction can be used to prove that any whole amount of dollars greater than or equal to 12 can be formed by a combination of such coins. Let *S*(*k*) denote the statement "k dollars can be formed by a combination of 4- and 5-dollar coins". The proof that *S*(*k*) is true for all *k* ≥ 12 can then be achieved by induction on k as follows:

*Base case:* Showing that *S*(*k*) holds for *k* = 12 is simple: take three 4-dollar coins.

*Induction step:* Given that *S*(*k*) holds for some value of *k* ≥ 12 (*induction hypothesis*), prove that *S*(*k* + 1) holds, too. Assume *S*(*k*) is true for some arbitrary *k* ≥ 12. If there is a solution for k dollars that includes at least one 4-dollar coin, replace it by a 5-dollar coin to make *k* + 1 dollars. Otherwise, if only 5-dollar coins are used, k must be a multiple of 5 and so at least 15; but then we can replace three 5-dollar coins by four 4-dollar coins to make *k* + 1 dollars. In each case, *S*(*k* + 1) is true.

Therefore, by the principle of induction, *S*(*k*) holds for all *k* ≥ 12, and the proof is complete.

In this example, although *S*(*k*) also holds for $k \in \{ 4, 5, 8, 9, 10 \}$, the above proof cannot be modified to replace the minimum amount of 12 dollar to any lower value m. For *m* = 11, the base case is actually false; for *m* = 10, the second case in the induction step (replacing three 5- by four 4-dollar coins) will not work; let alone for even lower m.

### Induction on more than one counter

It is sometimes desirable to prove a statement involving two natural numbers, n and m, by iterating the induction process. That is, one proves a base case and an induction step for n, and in each of those proves a base case and an induction step for m. See, for example, the [proof of commutativity](https://en.wikipedia.org/wiki/Proofs_involving_the_addition_of_natural_numbers) accompanying *[addition of natural numbers](https://en.wikipedia.org/wiki/Addition_of_natural_numbers)*. More complicated arguments involving three or more counters are also possible.

### Infinite descent

The method of infinite descent is a variation of mathematical induction which was used by [Pierre de Fermat](https://en.wikipedia.org/wiki/Pierre_de_Fermat). It is used to show that some statement *Q*(*n*) is false for all natural numbers n. Its traditional form consists of showing that if *Q*(*n*) is true for some natural number n, it also holds for some strictly smaller natural number m. Because there are no infinite decreasing sequences of natural numbers, this situation would be impossible, thereby showing ([by contradiction](https://en.wikipedia.org/wiki/Proof_by_contradiction)) that *Q*(*n*) cannot be true for any n.

The validity of this method can be verified from the usual principle of mathematical induction. Using mathematical induction on the statement *P*(*n*) defined as "*Q*(*m*) is false for all natural numbers m less than or equal to n", it follows that *P*(*n*) holds for all n, which means that *Q*(*n*) is false for every natural number n.

### Limited mathematical induction

If one wishes to prove that a property *P* holds for all natural numbers less than or equal to a fixed N, proving that *P* satisfies the following conditions suffices:[\[21\]](#cite_note-21)

1.  *P* holds for 0,
2.  For any natural number x less than N, if *P* holds for x, then *P* holds for *x* + 1

### Prefix induction

The most common form of proof by mathematical induction requires proving in the induction step that $$\forall k \, (P(k) \to P(k+1))$$

whereupon the induction principle "automates" n applications of this step in getting from *P*(0) to *P*(*n*). This could be called "predecessor induction" because each step proves something about a number from something about that number's predecessor.

A variant of interest in [computational complexity](https://en.wikipedia.org/wiki/Computational_complexity) is "prefix induction", in which one proves the following statement in the induction step: $$\forall k\, (P(k) \to P(2k) \land P(2k+1))$$ or equivalently $$\forall k\, \left( P\!\left(\left\lfloor \frac{k}{2} \right\rfloor \right) \to P(k) \right)$$

The induction principle then "automates" [log<sub>2</sub>](https://en.wikipedia.org/wiki/Binary_logarithm) *n* applications of this inference in getting from *P*(0) to *P*(*n*). In fact, it is called "prefix induction" because each step proves something about a number from something about the "prefix" of that number — as formed by truncating the low bit of its [binary representation](https://en.wikipedia.org/wiki/Binary_representation). It can also be viewed as an application of traditional induction on the length of that binary representation.

If traditional predecessor induction is interpreted computationally as an n-step loop, then prefix induction would correspond to a log-n-step loop. Because of that, proofs using prefix induction are "more feasibly constructive" than proofs using predecessor induction.

Predecessor induction can trivially simulate prefix induction on the same statement. Prefix induction can simulate predecessor induction, but only at the cost of making the statement more syntactically complex (adding a [bounded](https://en.wikipedia.org/wiki/Bounded_quantifier) [universal quantifier](https://en.wikipedia.org/wiki/Universal_quantifier)), so the interesting results relating prefix induction to [polynomial-time](https://en.wikipedia.org/wiki/Polynomial-time) computation depend on excluding unbounded quantifiers entirely, and limiting the alternation of bounded universal and [existential](https://en.wikipedia.org/wiki/Existential_quantifier) quantifiers allowed in the statement.[\[22\]](#cite_note-Buss:BA-22)

One can take the idea a step further: one must prove $$\forall k \, \left( P\!\left( \left\lfloor \sqrt{k} \right\rfloor \right) \to P(k) \right)$$ whereupon the induction principle "automates" log log *n* applications of this inference in getting from *P*(0) to *P*(*n*). This form of induction has been used, analogously, to study log-time parallel computation.

### <span id="Complete_.28strong.29_induction"></span><span id="Complete_induction"></span> Complete (strong) induction

Another variant, called **complete induction**, **course of values induction** or **strong induction** (in contrast to which the basic form of induction is sometimes known as **weak induction**), makes the induction step easier to prove by using a stronger hypothesis: one proves the statement $P(m+1)$ under the assumption that $P(n)$ holds for *all* natural numbers $n$ less than $m+1$; by contrast, the basic form only assumes $P(m)$. The name "strong induction" does not mean that this method can prove more than "weak induction", but merely refers to the stronger hypothesis used in the induction step.

In fact, it can be shown that the two methods are actually equivalent, as explained below. In this form of complete induction, one still has to prove the base case, $P(0)$, and it may even be necessary to prove extra-base cases such as $P(1)$ before the general argument applies, as in the example below of the [Fibonacci number](https://en.wikipedia.org/wiki/Fibonacci_number) $F_{n}$.

Although the form just described requires one to prove the base case, this is unnecessary if one can prove $P(m)$ (assuming $P(n)$ for all lower $n$) for all $m \geq 0$. This is a special case of [transfinite induction](#Transfinite_induction) as described below, although it is no longer equivalent to ordinary induction. In this form the base case is subsumed by the case $m = 0$, where $P(0)$ is proved with no other $P(n)$ assumed; this case may need to be handled separately, but sometimes the same argument applies for $m = 0$ and $m > 0$, making the proof simpler and more elegant. In this method, however, it is vital to ensure that the proof of $P(m)$ does not implicitly assume that $m > 0$, e.g. by saying "choose an arbitrary $n < m$", or by assuming that a set of m elements has an element.

#### Equivalence with ordinary induction

Complete induction is equivalent to ordinary mathematical induction as described above, in the sense that a proof by one method can be transformed into a proof by the other. Suppose there is a proof of $P(n)$ by complete induction. Then, this proof can be transformed into an ordinary induction proof by assuming a stronger inductive hypothesis. Let $Q(n)$ be the statement "$P(m)$ holds for all $m$ such that $0\leq m \leq n$"—this becomes the inductive hypothesis for ordinary induction. We can then show $Q(0)$ and $Q(n + 1)$ for $n \in \mathbb N$ assuming only $Q(n)$ and show that $Q(n)$ implies $P(n)$.[\[23\]](#cite_note-23)

If, on the other hand, $P(n)$ had been proven by ordinary induction, the proof would already effectively be one by complete induction: $P(0)$ is proved in the base case, using no assumptions, and $P(n+1)$ is proved in the induction step, in which one may assume all earlier cases but need only use the case $P(n)$.

#### Example: Fibonacci numbers

Complete induction is most useful when several instances of the inductive hypothesis are required for each induction step. For example, complete induction can be used to show that $$F_n = \frac{\varphi^n - \psi^n}{\varphi - \psi}$$ where $F_n$ is the n-th [Fibonacci number](https://en.wikipedia.org/wiki/Fibonacci_number), and $\varphi = \frac{1}{2}(1 + \sqrt 5)$ (the [golden ratio](https://en.wikipedia.org/wiki/Golden_ratio)) and $\psi = \frac{1}{2} (1 - \sqrt 5)$ are the [roots](https://en.wikipedia.org/wiki/Root_of_a_polynomial) of the [polynomial](https://en.wikipedia.org/wiki/Polynomial) $x^2-x-1$. By using the fact that $F_{n+2} = F_{n+1} + F_{n}$ for each $n \in \mathbb{N}$, the identity above can be verified by direct calculation for $F_{n+2}$ if one assumes that it already holds for both $F_{n+1}$ and $F_n$. To complete the proof, the identity must be verified in the two base cases: $n = 0$ and $n = 1$.

#### Example: prime factorization

Another proof by complete induction uses the hypothesis that the statement holds for *all* smaller $n$ more thoroughly. Consider the statement that "every [natural number](https://en.wikipedia.org/wiki/Natural_number) greater than 1 is a product of (one or more) [prime numbers](Prime_number.md)", which is the "[existence](https://en.wikipedia.org/wiki/Fundamental_theorem_of_arithmetic#Existence)" part of the [fundamental theorem of arithmetic](https://en.wikipedia.org/wiki/Fundamental_theorem_of_arithmetic). For proving the induction step, the induction hypothesis is that for a given $m>1$ the statement holds for all smaller $n>1$. If $m$ is prime then it is certainly a product of primes, and if not, then by definition it is a product: $m = n_1 n_2$, where neither of the factors is equal to 1; hence neither is equal to $m$, and so both are greater than 1 and smaller than $m$. The induction hypothesis now applies to $n_1$ and $n_2$, so each one is a product of primes. Thus $m$ is a product of products of primes, and hence by extension a product of primes itself.

#### Example: dollar amounts revisited

We shall look to prove the same example as [above](#Example:_forming_dollar_amounts_by_coins), this time with *strong induction*. The statement remains the same: $$S(n): \,\,n \geq 12 \implies \,\exists\, a,b\in\mathbb{N}. \,\, n = 4a+5b$$

However, there will be slight differences in the structure and the assumptions of the proof, starting with the extended base case.

**Proof.**

*Base case:* Show that $S(k)$ holds for $k = 12,13,14,15$. $$\begin{align}
4 \cdot 3+5 \cdot 0=12\\
4 \cdot 2+5 \cdot 1=13\\
4 \cdot 1+5 \cdot 2=14\\
4 \cdot 0+5 \cdot 3=15
\end{align}$$

The base case holds.

*Induction step:* Given some $j>15$, assume $S(m)$ holds for all $m$ with $12 \leq m< j$. Prove that $S(j)$ holds.

Choosing $m=j-4$, and observing that $15 < j \implies 12 \leq j-4 < j$ shows that $S(j-4)$ holds, by the inductive hypothesis. That is, the sum $j-4$ can be formed by some combination of $4$ and $5$ dollar coins. Then, simply adding a $4$ dollar coin to that combination yields the sum $j$. That is, $S(j)$ holds.[\[24\]](#cite_note-yorku-24) Q.E.D.

### Forward-backward induction

Sometimes, it is more convenient to deduce backwards, proving the statement for $n-1$, given its validity for $n$. However, proving the validity of the statement for no single number suffices to establish the base case; instead, one needs to prove the statement for an infinite subset of the natural numbers. For example, [Augustin Louis Cauchy](https://en.wikipedia.org/wiki/Augustin_Louis_Cauchy) first used forward (regular) induction to prove the [inequality of arithmetic and geometric means](https://en.wikipedia.org/wiki/Inequality_of_arithmetic_and_geometric_means#Proof_by_Cauchy_using_forward–backward_induction) for all [powers of 2](https://en.wikipedia.org/wiki/Powers_of_2), and then used backwards induction to show it for all natural numbers.[\[25\]](#cite_note-25)[\[26\]](#cite_note-26)

## Example of error in the induction step

The induction step must be proved for all values of n. To illustrate this, Joel E. Cohen proposed the following argument, which purports to prove by mathematical induction that [all horses are of the same color](https://en.wikipedia.org/wiki/All_horses_are_the_same_color):[\[27\]](#cite_note-27)

*Base case:* in a set of only *one* horse, there is only one color.

*Induction step:* assume as induction hypothesis that within any set of $n$ horses, there is only one color. Now look at any set of $n+1$ horses. Number them: $1, 2, 3, \dotsc, n, n+1$. Consider the sets $\left\{1, 2, 3, \dotsc, n\right\}$ and $\left\{2, 3, 4, \dotsc, n+1\right\}$. Each is a set of only $n$ horses, therefore within each there is only one color. But the two sets overlap, so there must be only one color among all $n+1$ horses.

The base case $n=1$ is trivial, and the induction step is correct in all cases $n > 1$. However, the argument used in the induction step is incorrect for $n+1=2$, because the statement that "the two sets overlap" is false for $\left\{1\right\}$ and $\left\{2\right\}$.

## Formalization <span id="Axiom_of_induction"></span>

In **[second-order logic](https://en.wikipedia.org/wiki/Second-order_logic)**, one can write down the "[axiom](https://en.wikipedia.org/wiki/Axiom) of induction" as follows: $$\forall P\,\Bigl( P(0) \land \forall k \bigl( P(k) \to P(k+1)\bigr ) \to \forall n \,\bigl(P(n)\bigr)\Bigr),$$ where *P*(·) is a variable for [predicates](https://en.wikipedia.org/wiki/Predicate_(mathematical_logic)) involving one natural number and k and n are variables for [natural numbers](https://en.wikipedia.org/wiki/Natural_number).

In words, the base case *P*(0) and the induction step (namely, that the induction hypothesis *P*(*k*) implies *P*(*k* + 1)) together imply that *P*(*n*) for any natural number n. The axiom of induction asserts the validity of inferring that *P*(*n*) holds for any natural number n from the base case and the induction step.

The first quantifier in the axiom ranges over *predicates* rather than over individual numbers. This is a second-order quantifier, which means that this axiom is stated in [second-order logic](https://en.wikipedia.org/wiki/Second-order_logic). Axiomatizing arithmetic induction in [first-order logic](https://en.wikipedia.org/wiki/First-order_logic) requires an [axiom schema](https://en.wikipedia.org/wiki/Axiom_schema) containing a separate axiom for each possible predicate. The article [Peano axioms](https://en.wikipedia.org/wiki/Peano_axioms) contains further discussion of this issue.

The axiom of structural induction for the natural numbers was first formulated by Peano, who used it to specify the natural numbers together with the following four other axioms:

1.  0 is a natural number.
2.  The successor function s of every natural number yields a natural number (*s*(*x*) = *x* + 1).
3.  The successor function is [injective](https://en.wikipedia.org/wiki/Injective).
4.  0 is not in the [range](https://en.wikipedia.org/wiki/Range_of_a_function) of s.

In **[first-order](https://en.wikipedia.org/wiki/First-order_logic) [ZFC set theory](https://en.wikipedia.org/wiki/ZFC_set_theory)**, quantification over predicates is not allowed, but one can still express induction by quantification over sets: $$\forall A \Bigl( 0 \in A \land \forall k \in \N \bigl( k \in A \to (k+1) \in A \bigr) \to \N\subseteq A\Bigr)$$ A may be read as a set representing a proposition, and containing natural numbers, for which the proposition holds. This is not an axiom, but a theorem, given that natural numbers are defined in the language of ZFC set theory by axioms, analogous to Peano's. See [construction of the natural numbers](https://en.wikipedia.org/wiki/Axiom_of_infinity#Alternative_method) using the [axiom of infinity](https://en.wikipedia.org/wiki/Axiom_of_infinity) and [axiom schema of specification](https://en.wikipedia.org/wiki/Axiom_schema_of_specification).

## Transfinite induction

One variation of the principle of complete induction can be generalized for statements about elements of any [well-founded set](https://en.wikipedia.org/wiki/Well-founded_set), that is, a set with an [irreflexive relation](https://en.wikipedia.org/wiki/Reflexive_relation) \< that contains no [infinite descending chains](https://en.wikipedia.org/wiki/Infinite_descending_chain). Every set representing an [ordinal number](https://en.wikipedia.org/wiki/Ordinal_number) is well-founded, the set of natural numbers is one of them.

Applied to a well-founded set, transfinite induction can be formulated as a single step. To prove that a statement *P*(*n*) holds for each ordinal number:

1.  Show, for each ordinal number n, that if *P*(*m*) holds for all *m* \< *n*, then *P*(*n*) also holds.

This form of induction, when applied to a set of ordinal numbers (which form a [well-ordered](https://en.wikipedia.org/wiki/Well-order) and hence well-founded [class](https://en.wikipedia.org/wiki/Class_(set_theory))), is called *[transfinite induction](https://en.wikipedia.org/wiki/Transfinite_induction)*. It is an important proof technique in [set theory](https://en.wikipedia.org/wiki/Set_theory), [topology](https://en.wikipedia.org/wiki/Topology) and other fields.

Proofs by transfinite induction typically distinguish three cases:

1.  when n is a minimal element, i.e. there is no element smaller than n;
2.  when n has a direct predecessor, i.e. the set of elements which are smaller than n has a largest element;
3.  when n has no direct predecessor, i.e. n is a so-called [limit ordinal](https://en.wikipedia.org/wiki/Limit_ordinal).

Strictly speaking, it is not necessary in transfinite induction to prove a base case, because it is a [vacuous](https://en.wikipedia.org/wiki/Vacuous_truth) special case of the proposition that if *P* is true of all *n* \< *m*, then *P* is true of m. It is vacuously true precisely because there are no values of *n* \< *m* that could serve as counterexamples. So the special cases are special cases of the general case.

## Relationship to the well-ordering principle<span id="Proof_of_mathematical_induction"></span>

The principle of mathematical induction is usually stated as an [axiom](https://en.wikipedia.org/wiki/Axiom) of the natural numbers; see [Peano axioms](https://en.wikipedia.org/wiki/Peano_axioms). It is strictly stronger than the [well-ordering principle](Well-ordering_principle.md) in the context of the other Peano axioms. Suppose the following:

- The [trichotomy](https://en.wikipedia.org/wiki/Trichotomy_(mathematics)) axiom: For any natural numbers n and m, n is less than or equal to m if and only if m is not less than n.
- For any natural number n, *n* + 1 is greater than *n*.
- For any natural number n, no natural number is between *n* and *n* + 1.
- No natural number is less than zero.

It can then be proved that induction, given the above-listed axioms, implies the well-ordering principle. The following proof uses complete induction and the first and fourth axioms.

**Proof.** Suppose there exists a [non-empty](https://en.wikipedia.org/wiki/Empty_set) set, S, of natural numbers that has no least element. Let *P*(*n*) be the assertion that n is not in S. Then *P*(0) is true, for if it were false then 0 is the least element of S. Furthermore, let n be a natural number, and suppose *P*(*m*) is true for all natural numbers m less than *n* + 1. Then if *P*(*n* + 1) is false *n* + 1 is in S, thus being a minimal element in S, a contradiction. Thus *P*(*n* + 1) is true. Therefore, by the complete induction principle, *P*(*n*) holds for all natural numbers n; so S is empty, a contradiction. Q.E.D.

![" Number line " for the set {(0, n ): n ∈ N } ∪ {(1, n ): n ∈ N } . Numbers refer to the second component of pairs; the first can be obtained from color or location.](https://thumb.wikimedia.org/wikipedia/commons/thumb/9/93/OmegaPlusOmega_svg.svg/960px-OmegaPlusOmega_svg.svg.png)

On the other hand, the set $\{(0, n) : n \in \mathbb{N}\} \cup \{(1, n) : n \in \mathbb{N}\}$, shown in the picture, is well-ordered[\[28\]](#cite_note-Ohman2019-28)<sup>: 35lf </sup> by the [lexicographic order](https://en.wikipedia.org/wiki/Lexicographic_order). Moreover, except for the induction axiom, it satisfies all Peano axioms, where Peano's constant 0 is interpreted as the pair (0, 0), and Peano's *successor* function is defined on pairs by succ(*x*, *n*) = (*x*, *n* + 1) for all $x \in \{0,1\}$ and $n \in \mathbb{N}$. As an example for the violation of the induction axiom, define the predicate *P*(*x*, *n*) as (*x*, *n*) = (0, 0) or (*x*, *n*) = succ(*y*, *m*) for some $y \in \{0,1\}$ and $m \in \mathbb{N}$. Then the base case *P*(0, 0) is trivially true, and so is the induction step: if *P*(*x*, *n*), then *P*(succ(*x*, *n*)). However, *P* is not true for all pairs in the set, since *P*(1,0) is false.

Peano's axioms with the induction principle uniquely model the natural numbers. Replacing the induction principle with the well-ordering principle allows for more exotic models that fulfill all the axioms.[\[28\]](#cite_note-Ohman2019-28)

It is mistakenly printed in several books[\[28\]](#cite_note-Ohman2019-28) and sources that the well-ordering principle is equivalent to the induction axiom. In the context of the other Peano axioms, this is not the case, but in the context of other axioms, they are equivalent;[\[28\]](#cite_note-Ohman2019-28) specifically, the well-ordering principle implies the induction axiom in the context of the first two above listed axioms and

- Every natural number is either 0 or *n* + 1 for some natural number n.

A common mistake in many erroneous proofs is to assume that *n* − 1 is a unique and well-defined natural number, a property which is not implied by the other Peano axioms.[\[28\]](#cite_note-Ohman2019-28)

## See also

- [Induction puzzles](https://en.wikipedia.org/wiki/Induction_puzzles)
- [Proof by exhaustion](https://en.wikipedia.org/wiki/Proof_by_exhaustion)

## Notes

1.  <span id="cite_note-1">[↑](#cite_ref-1) Matt DeVos, [*Mathematical Induction*](https://www.sfu.ca/~mdevos/notes/graph/induction.pdf), [Simon Fraser University](https://en.wikipedia.org/wiki/Simon_Fraser_University)</span>
2.  <span id="cite_note-2">[↑](#cite_ref-2) Gerardo con Diaz, *[Mathematical Induction](http://www.math.harvard.edu/archive/23a_fall_05/Handouts/induction.pdf) [Archived](https://web.archive.org/web/20130502163438/http://www.math.harvard.edu/archive/23a_fall_05/Handouts/induction.pdf) 2 May 2013 at the [Wayback Machine](https://en.wikipedia.org/wiki/Wayback_Machine)*, [Harvard University](https://en.wikipedia.org/wiki/Harvard_University)</span>
3.  <span id="cite_note-3">[↑](#cite_ref-3) Anderson, Robert B. (1979). [*Proving Programs Correct*](https://archive.org/details/provingprogramsc0000ande). New York: John Wiley & Sons. p. [1](https://archive.org/details/provingprogramsc0000ande/page/1). [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0471033950](https://en.wikipedia.org/wiki/Special:BookSources/978-0471033950).</span>
4.  <span id="cite_note-4">[↑](#cite_ref-4) Suber, Peter. ["Mathematical Induction"](https://web.archive.org/web/20110524104121/http://www.earlham.edu/~peters/courses/logsys/math-ind.htm). Earlham College. Archived from [the original](http://www.earlham.edu/~peters/courses/logsys/math-ind.htm) on 24 May 2011. Retrieved 26 March 2011.</span>
5.  <span id="cite_note-5">[↑](#cite_ref-5) ["Euclid's Elements, Book VII, Definitions 1 and 2"](https://webspace.ship.edu/mrcohe/inside-out/vu1/d_joyce/elements/bookVII/defVII1.html). *webspace.ship.edu*. Retrieved 23 May 2026.</span>
6.  <span id="cite_note-6">[↑](#cite_ref-6) Acerbi, Fabio (1 January 2000). ["Plato: Parmenides 149a7-c3. A Proof by Complete Induction?"](https://www.academia.edu/8016024/Plato_Parmenides_149a7_c3_A_Proof_by_Complete_Induction). *Archive for History of Exact Sciences 55 (2000), 57–76*.</span>
7.  <span id="cite_note-7">[↑](#cite_ref-7) Sriraman, Bharath, ed. (2024), Handbook of the history and philosophy of mathematical practice. Volume 4, Springer nature reference, Cham: Springer, p. 985, ISBN 978-3-031-40845-8, reading the sources meticulously, we have some novel arguments showing that the Pythagoreans had indeed an inductive proof, but without the principle of mathematical induction.</span>
8.  <span id="cite_note-FOOTNOTERashed199462–84-8">[↑](#cite_ref-FOOTNOTERashed199462–84_8-0) [Rashed 1994](#CITEREFRashed1994), pp. 62–84.</span>
9.  <span id="cite_note-9">[↑](#cite_ref-9) [Mathematical Knowledge and the Interplay of Practices](https://books.google.com/books?id=HGMXCgAAQBAJ&pg=PA193) "The earliest implicit proof by mathematical induction was given around 1000 in a work by the Persian mathematician Al-Karaji"</span>
10. <span id="cite_note-10">[↑](#cite_ref-10) ["The Binomial Theorem"](https://mathcenter.oxford.emory.edu/site/math108/binomialTheorem/). *mathcenter.oxford.emory.edu*. Retrieved 2 December 2024. “That said, he was not the first person to study it. The Persian mathematician and engineer Al-Karaji, who lived from 935 to 1029 is currently credited with its discovery. (*Interesting tidbit: Al-Karaji also introduced the powerful idea of arguing by mathematical induction.*)”</span>
11. <span id="cite_note-11">[↑](#cite_ref-11) Katz (1998), p. 255</span>
12. <span id="cite_note-Induction_Bussey-12">[1](#cite_ref-Induction_Bussey_12-0) [2](#cite_ref-Induction_Bussey_12-1) [Cajori (1918)](#CITEREFCajori1918), p. 197: 'The process of reasoning called "Mathematical Induction" has had several independent origins. It has been traced back to the Swiss Jakob (James) Bernoulli, the Frenchman B. Pascal and P. Fermat, and the Italian F. Maurolycus. \[...\] By reading a little between the lines one can find traces of mathematical induction still earlier, in the writings of the Hindus and the Greeks, as, for instance, in the "cyclic method" of Bhaskara, and in Euclid's proof that the number of primes is infinite.'</span>
13. <span id="cite_note-FOOTNOTERashed199462-13">[↑](#cite_ref-FOOTNOTERashed199462_13-0) [Rashed 1994](#CITEREFRashed1994), p. 62.</span>
14. <span id="cite_note-FOOTNOTESimonson2000-14">[↑](#cite_ref-FOOTNOTESimonson2000_14-0) [Simonson 2000](#CITEREFSimonson2000).</span>
15. <span id="cite_note-FOOTNOTERabinovitch1970-15">[↑](#cite_ref-FOOTNOTERabinovitch1970_15-0) [Rabinovitch 1970](#CITEREFRabinovitch1970).</span>
16. <span id="cite_note-16">[↑](#cite_ref-16) "It is sometimes required to prove a theorem which shall be true whenever a certain quantity *n* which it involves shall be an integer or whole number and the method of proof is usually of the following kind. *1st*. The theorem is proved to be true when *n* = 1. *2ndly*. It is proved that if the theorem is true when *n* is a given whole number, it will be true if *n* is the next greater integer. Hence the theorem is true universally. … This species of argument may be termed a continued *[sorites](https://en.wikipedia.org/wiki/Polysyllogism)*" (Boole c. 1849 *Elementary Treatise on Logic not mathematical* pp. 40–41 reprinted in [Grattan-Guinness, Ivor](https://en.wikipedia.org/wiki/Ivor_Grattan-Guinness) and Bornet, Gérard (1997), *George Boole: Selected Manuscripts on Logic and its Philosophy*, Birkhäuser Verlag, Berlin, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [3-7643-5456-9](https://en.wikipedia.org/wiki/Special:BookSources/3-7643-5456-9))</span>
17. <span id="cite_note-FOOTNOTEPeirce1881-17">[↑](#cite_ref-FOOTNOTEPeirce1881_17-0) [Peirce 1881](#CITEREFPeirce1881).</span>
18. <span id="cite_note-FOOTNOTEShields1997-18">[↑](#cite_ref-FOOTNOTEShields1997_18-0) [Shields 1997](#CITEREFShields1997).</span>
19. <span id="cite_note-19">[↑](#cite_ref-19) Enderton, Herbert B. (1977), ["ORDERINGS AND ORDINALS"](https://web.archive.org/web/20210928043511/https://www.sciencedirect.com/science/article/pii/B9780080570426500120), *Elements of Set Theory*, Elsevier, pp. 167–208, [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1016/B978-0-08-057042-6.50012-0](https://doi.org/10.1016%2FB978-0-08-057042-6.50012-0), [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-12-238440-0](https://en.wikipedia.org/wiki/Special:BookSources/978-0-12-238440-0), archived from [the original](https://www.sciencedirect.com/science/article/pii/B9780080570426500120) on 28 September 2021, retrieved 19 August 2026`{{`[`citation`](https://en.wikipedia.org/wiki/Template:Citation)`}}`: CS1 maint: work parameter with ISBN ([link](https://en.wikipedia.org/wiki/Category:CS1_maint:_work_parameter_with_ISBN))</span>
20. <span id="cite_note-20">[↑](#cite_ref-20) Ted Sundstrom, *Mathematical Reasoning*, p. 190, Pearson, 2006, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0131877184](https://en.wikipedia.org/wiki/Special:BookSources/978-0131877184)</span>
21. <span id="cite_note-21">[↑](#cite_ref-21) Smullyan, Raymond (2014). *A Beginner's Guide to Mathematical Logic*. Dover. p. 41. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0486492377](https://en.wikipedia.org/wiki/Special:BookSources/978-0486492377).</span>
22. <span id="cite_note-Buss:BA-22">[↑](#cite_ref-Buss:BA_22-0) Buss, Samuel (1986). *Bounded Arithmetic*. Naples: Bibliopolis.</span>
23. <span id="cite_note-23">[↑](#cite_ref-23) ["Proof:Strong induction is equivalent to weak induction"](https://web.archive.org/web/20210110185710/https://courses.cs.cornell.edu/cs2800/wiki/index.php/Proof:Strong_induction_is_equivalent_to_weak_induction). *[Cornell University](https://en.wikipedia.org/wiki/Cornell_University)*. Archived from [the original](https://courses.cs.cornell.edu/cs2800/wiki/index.php/Proof:Strong_induction_is_equivalent_to_weak_induction) on 10 January 2021. Retrieved 4 May 2023.</span>
24. <span id="cite_note-yorku-24">[↑](#cite_ref-yorku_24-0) Shafiei, Niloufar. ["Strong Induction and Well-Ordering"](https://www.eecs.yorku.ca/course_archive/2008-09/S/1019/Website_files/16-stong-induction-and-well-ordering.pdf) (PDF). *York University*. Retrieved 28 May 2023.</span>
25. <span id="cite_note-25">[↑](#cite_ref-25) ["Forward-Backward Induction \| Brilliant Math & Science Wiki"](https://brilliant.org/wiki/forward-backwards-induction/). *brilliant.org*. Retrieved 23 October 2019.</span>
26. <span id="cite_note-26">[↑](#cite_ref-26) Cauchy, Augustin-Louis (1821). [*Cours d'analyse de l'École Royale Polytechnique, première partie, Analyse algébrique,*](http://visualiseur.bnf.fr/Visualiseur?Destination=Gallica&O=NUMM-29058) [Archived](https://web.archive.org/web/20171014135801/http://visualiseur.bnf.fr/Visualiseur?Destination=Gallica&O=NUMM-29058) 14 October 2017 at the [Wayback Machine](https://en.wikipedia.org/wiki/Wayback_Machine) Paris. The proof of the inequality of arithmetic and geometric means can be found on pages 457ff.</span>
27. <span id="cite_note-27">[↑](#cite_ref-27) Cohen, Joel E. (1961). "On the nature of mathematical proof". *Opus*.. Reprinted in *A Random Walk in Science* (R. L. Weber, ed.), Crane, Russak & Co., 1973.</span>
28. <span id="cite_note-Ohman2019-28">[1](#cite_ref-Ohman2019_28-0) [2](#cite_ref-Ohman2019_28-1) [3](#cite_ref-Ohman2019_28-2) [4](#cite_ref-Ohman2019_28-3) [5](#cite_ref-Ohman2019_28-4) Öhman, Lars–Daniel (6 May 2019). ["Are Induction and Well-Ordering Equivalent?"](https://doi.org/10.1007%2Fs00283-019-09898-4). *The Mathematical Intelligencer*. **41** (3): 33–40. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1007/s00283-019-09898-4](https://doi.org/10.1007%2Fs00283-019-09898-4).</span>

## References

### Introduction

- [Franklin, J.](https://en.wikipedia.org/wiki/James_Franklin_(philosopher)); Daoud, A. (2011). [*Proof in Mathematics: An Introduction*](http://www.maths.unsw.edu.au/~jim/proofs.html). Sydney: Kew Books. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-646-54509-7](https://en.wikipedia.org/wiki/Special:BookSources/978-0-646-54509-7). (Ch. 8.)
- ["Mathematical induction"](https://www.encyclopediaofmath.org/index.php?title=Mathematical_induction). *[Encyclopedia of Mathematics](https://en.wikipedia.org/wiki/Encyclopedia_of_Mathematics)*. EMS Press. 2001 \[1994\].
- [Hermes, Hans](https://en.wikipedia.org/wiki/Hans_Hermes) (1973). *Introduction to Mathematical Logic*. Hochschultext. London: Springer. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-3540058199](https://en.wikipedia.org/wiki/Special:BookSources/978-3540058199). [ISSN](https://en.wikipedia.org/wiki/ISSN_(identifier)) [1431-4657](https://search.worldcat.org/issn/1431-4657). [MR](https://en.wikipedia.org/wiki/MR_(identifier)) [0345788](https://mathscinet.ams.org/mathscinet-getitem?mr=0345788).
- [Knuth, Donald E.](https://en.wikipedia.org/wiki/Donald_Knuth) (1997). [*The Art of Computer Programming, Volume 1: Fundamental Algorithms*](https://en.wikipedia.org/wiki/The_Art_of_Computer_Programming) (3rd ed.). Addison-Wesley. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-201-89683-1](https://en.wikipedia.org/wiki/Special:BookSources/978-0-201-89683-1). (Section 1.2.1: Mathematical Induction, pp. 11–21.)
- [Kolmogorov, Andrey N.](https://en.wikipedia.org/wiki/Andrey_Kolmogorov); [Fomin, Sergei V.](https://en.wikipedia.org/wiki/Sergei_Fomin) (1975). [*Introductory Real Analysis*](https://archive.org/details/introductoryreal00kolm_0). Silverman, R. A. (trans., ed.). New York: Dover. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-486-61226-3](https://en.wikipedia.org/wiki/Special:BookSources/978-0-486-61226-3). (Section 3.8: Transfinite induction, pp. 28–29.)

### History

- Acerbi, Fabio (August 2000). ["Plato: *Parmenides* 149a7-c3. A Proof by Complete Induction?"](https://www.academia.edu/8016024). *[Archive for History of Exact Sciences](https://en.wikipedia.org/wiki/Archive_for_History_of_Exact_Sciences)*. **55** (1): 57–76. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1007/s004070000020](https://doi.org/10.1007%2Fs004070000020). [JSTOR](https://en.wikipedia.org/wiki/JSTOR_(identifier)) [41134098](https://www.jstor.org/stable/41134098). [S2CID](https://en.wikipedia.org/wiki/S2CID_(identifier)) [123045154](https://api.semanticscholar.org/CorpusID:123045154).
- Bussey, W. H. (1917). "The Origin of Mathematical Induction". *[The American Mathematical Monthly](https://en.wikipedia.org/wiki/The_American_Mathematical_Monthly)*. **24** (5): 199–207. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.2307/2974308](https://doi.org/10.2307%2F2974308). [JSTOR](https://en.wikipedia.org/wiki/JSTOR_(identifier)) [2974308](https://www.jstor.org/stable/2974308).
- [Cajori, Florian](https://en.wikipedia.org/wiki/Florian_Cajori) (1918). "Origin of the Name "Mathematical Induction"". *[The American Mathematical Monthly](https://en.wikipedia.org/wiki/The_American_Mathematical_Monthly)*. **25** (5): 197–201. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.2307/2972638](https://doi.org/10.2307%2F2972638). [JSTOR](https://en.wikipedia.org/wiki/JSTOR_(identifier)) [2972638](https://www.jstor.org/stable/2972638).
- [Fowler, D.](https://en.wikipedia.org/wiki/David_Fowler_(mathematician)) (1994). "Could the Greeks Have Used Mathematical Induction? Did They Use It?". *Physis*. **31**: 253–265.
- [Freudenthal, Hans](https://en.wikipedia.org/wiki/Hans_Freudenthal) (1953). "Zur Geschichte der vollständigen Induction". *[Archives Internationales d'Histoire des Sciences](https://en.wikipedia.org/wiki/Archives_Internationales_d'Histoire_des_Sciences)*. **6**: 17–37.
- [Katz, Victor J.](https://en.wikipedia.org/wiki/Victor_J._Katz) (1998). [*History of Mathematics: An Introduction*](https://books.google.com/books?id=vV8PAQAAMAAJ&pg=PA255) (2nd ed.). Reading, Massachusetts: [Addison-Wesley](https://en.wikipedia.org/wiki/Addison-Wesley). [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-321-01618-1](https://en.wikipedia.org/wiki/Special:BookSources/0-321-01618-1).
- [Peirce, Charles Sanders](https://en.wikipedia.org/wiki/Charles_Sanders_Peirce) (1881). ["On the Logic of Number"](https://books.google.com/books?id=LQgPAAAAIAAJ). *[American Journal of Mathematics](https://en.wikipedia.org/wiki/American_Journal_of_Mathematics)*. **4** (1–4): 85–95. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.2307/2369151](https://doi.org/10.2307%2F2369151). [JSTOR](https://en.wikipedia.org/wiki/JSTOR_(identifier)) [2369151](https://www.jstor.org/stable/2369151). [MR](https://en.wikipedia.org/wiki/MR_(identifier)) [1507856](https://mathscinet.ams.org/mathscinet-getitem?mr=1507856). Reprinted (CP 3.252–288), (W 4:299–309)
- [Rabinovitch, Nachum L.](https://en.wikipedia.org/wiki/Nahum_Rabinovitch) (1970). "Rabbi Levi Ben Gershon and the origins of mathematical induction". *Archive for History of Exact Sciences*. **6** (3): 237–248. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1007/BF00327237](https://doi.org/10.1007%2FBF00327237). [MR](https://en.wikipedia.org/wiki/MR_(identifier)) [1554128](https://mathscinet.ams.org/mathscinet-getitem?mr=1554128). [S2CID](https://en.wikipedia.org/wiki/S2CID_(identifier)) [119948133](https://api.semanticscholar.org/CorpusID:119948133).
- [Rashed, Roshdi](https://en.wikipedia.org/wiki/Roshdi_Rashed) (1972). "L'induction mathématique: al-Karajī, as-Samaw'al". *[Archive for History of Exact Sciences](https://en.wikipedia.org/wiki/Archive_for_History_of_Exact_Sciences)* (in French). **9** (1): 1–21. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1007/BF00348537](https://doi.org/10.1007%2FBF00348537). [MR](https://en.wikipedia.org/wiki/MR_(identifier)) [1554160](https://mathscinet.ams.org/mathscinet-getitem?mr=1554160). [S2CID](https://en.wikipedia.org/wiki/S2CID_(identifier)) [124040444](https://api.semanticscholar.org/CorpusID:124040444).
- Rashed, R. (1994). "Mathematical induction: al-Karajī and al-Samawʾal". [*The Development of Arabic Mathematics: Between Arithmetic and Algebra*](https://books.google.com/books?id=vSkClSvU_9AC&pg=PA62). Boston Studies in the Philosophy of Science. Vol. 156. Springer Science & Business Media. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9780792325659](https://en.wikipedia.org/wiki/Special:BookSources/9780792325659).
- Shields, Paul (1997). "Peirce's Axiomatization of Arithmetic". In Houser, Nathan; Roberts, Don D.; Evra, James Van (eds.). [*Studies in the Logic of Charles S. Peirce*](https://archive.org/details/studiesinlogicof00nath). Indiana University Press. pp. 43–52. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-253-33020-3](https://en.wikipedia.org/wiki/Special:BookSources/0-253-33020-3). [MR](https://en.wikipedia.org/wiki/MR_(identifier)) [1720827](https://mathscinet.ams.org/mathscinet-getitem?mr=1720827).
- Simonson, Charles G. (Winter 2000). ["The Mathematics of Levi ben Gershon, the Ralbag"](https://web.archive.org/web/20171011045341/http://web.stonehill.edu/compsci/Shai_papers/MathofLevi.pdf) (PDF). *Bekhol Derakhekha Daehu*. **10**. Bar-Ilan University Press: 5–21. Archived from [the original](http://web.stonehill.edu/compsci/Shai_papers/MathofLevi.pdf) (PDF) on 11 October 2017. Retrieved 29 December 2019.
- [Unguru, S.](https://en.wikipedia.org/wiki/Sabetai_Unguru) (1991). "Greek Mathematics and Mathematical Induction". *Physis*. **28**: 273–289.
- [Unguru, S.](https://en.wikipedia.org/wiki/Sabetai_Unguru) (1994). "Fowling after Induction". *Physis*. **31**: 267–272.
- Vacca, G. (1909). ["Maurolycus, the First Discoverer of the Principle of Mathematical Induction"](https://doi.org/10.1090%2FS0002-9904-1909-01860-9). *[Bulletin of the American Mathematical Society](https://en.wikipedia.org/wiki/Bulletin_of_the_American_Mathematical_Society)*. **16** (2): 70–73. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1090/S0002-9904-1909-01860-9](https://doi.org/10.1090%2FS0002-9904-1909-01860-9). [MR](https://en.wikipedia.org/wiki/MR_(identifier)) [1558845](https://mathscinet.ams.org/mathscinet-getitem?mr=1558845).
- Yadegari, Mohammad (1978). "The Use of Mathematical Induction by Abū Kāmil Shujā' Ibn Aslam (850-930)". *[Isis](https://en.wikipedia.org/wiki/Isis_(journal))*. **69** (2): 259–262. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1086/352009](https://doi.org/10.1086%2F352009). [JSTOR](https://en.wikipedia.org/wiki/JSTOR_(identifier)) [230435](https://www.jstor.org/stable/230435). [S2CID](https://en.wikipedia.org/wiki/S2CID_(identifier)) [144112534](https://api.semanticscholar.org/CorpusID:144112534).
