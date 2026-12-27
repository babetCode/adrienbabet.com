---
title: Events and conditional probability
subtitle: Probability spaces, conditional probability and Bayes' rule, independent events, and the Borel–Cantelli lemmas
label: page-events
# subject: Probability theory
description: "Probability spaces with their outcomes and events, the laws of probability, conditional probability, the law of total probability and Bayes' rule, independent events, and the two Borel–Cantelli lemmas on infinitely many events."
---

Probability theory assigns to each event a number between $0$ and $1$ that says how likely the event is. In the language of measure theory, an event is a set of outcomes, and its probability is its measure. This page gives the rules for computing with probabilities. The most important is how a probability changes when we learn that some event has happened, because that is what every estimate from data does. {topics}`Probability measure`

## Probability spaces

(def-probability-space)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-probability space
```
:::
::::

For example, for one roll of a fair die, $\Omega = \{1, \ldots, 6\}$, every subset of $\Omega$ is an event, and $\mu(A)$ is the number of elements of $A$ divided by $6$. The event "the result is even" is $\{2, 4, 6\}$, with probability $1/2$. For a point chosen evenly from the interval $[0, 1]$, $\Omega = [0, 1]$, the events are the Borel sets contained in it, and $\mu$ is Lebesgue measure.

(lemma-probability-at-most-one)=
::::{prf:lemma} Probabilities are at most one {topics}`Probability measure; laws`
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

(lemma-laws-of-probability)=
::::{prf:lemma} Laws of probability {topics}`Probability measure; laws, Inclusion–exclusion`
:enumerated: false

For events $A$ and $B$ of a {term}`probability space` with measure $\mu$ ({term}`union`, {term}`intersection`, {term}`difference`):

1. $\mu(\Omega \setminus A) = 1 - \mu(A)$;
2. $\mu(A \cup B) = \mu(A) + \mu(B) - \mu(A \cap B)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

All these numbers are real, by [Probabilities are at most one](#lemma-probability-at-most-one). Part 1 is part 2 of [Properties of measures](#lemma-measure-properties), since $\mu(\Omega) = 1$. For part 2, $A \cup B$ is the union of the disjoint sets $A$ and $B \setminus (A \cap B)$, so its probability is $\mu(A) + \mu(B) - \mu(A \cap B)$, by parts 1 and 2 of the same lemma.
:::
::::

## Conditional probability {topics}`Bayes' rule`

When we learn that an event $B$ has happened, only the outcomes in $B$ remain possible. The probability of $A$ becomes the share of $B$ that lies in $A$.

(def-conditional-probability)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-conditional probability
```
:::
::::

For example, for the die, the probability of a $6$ given that the result is even is $\frac{1/6}{1/2} = \frac13$.

(theorem-bayes-rule-for-events)=
::::{prf:theorem} Total probability and Bayes' rule {topics}`Bayes' rule; for events, Law of total probability`
:enumerated: false

Let $\mu$ be the measure of a {term}`probability space` ({term}`conditional probability`).

1. For an event $B$ with $\mu(B) > 0$, $A \mapsto \mu(A \mid B)$ is a {term}`probability measure` on the events.
2. *Total probability.* Let $B_1, \ldots, B_k$ be pairwise disjoint events with $\mu(B_i) > 0$ whose union is $\Omega$. Then $\mu(A) = \sum_{i = 1}^k \mu(A \mid B_i) \, \mu(B_i)$ for every event $A$ ({term}`finite sum`).
3. *Bayes' rule.* If moreover $\mu(A) > 0$, then for every $j$,

   $$\mu(B_j \mid A) = \frac{\mu(A \mid B_j) \, \mu(B_j)}{\sum_{i = 1}^k \mu(A \mid B_i) \, \mu(B_i)}.$$

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* For pairwise disjoint events $A_n$, the sets $A_n \cap B$ are pairwise disjoint with union $\big(\bigcup_n A_n\big) \cap B$. So $\mu\big(\bigcup_n A_n \mid B\big) = \sum_n \mu(A_n \mid B)$, by the additivity of the {term}`measure` and part 1 of [Infinite sums in [0, ∞]](#lemma-extended-sums). Also $\mu(\emptyset \mid B) = 0$ and $\mu(\Omega \mid B) = 1$.

*Part 2.* $A$ is the union of the pairwise disjoint events $A \cap B_i$, and $\mu(A \cap B_i) = \mu(A \mid B_i) \mu(B_i)$. Part 1 of [Properties of measures](#lemma-measure-properties) adds them.

*Part 3.* The numerator is $\mu(A \cap B_j)$, and the denominator is $\mu(A)$ by part 2.
:::
::::

For example, suppose that $1\%$ of the sensors from a factory are faulty, and that a test flags $95\%$ of the faulty ones and $2\%$ of the good ones. The probability that a flagged sensor is faulty is $\frac{0.95 \cdot 0.01}{0.95 \cdot 0.01 + 0.02 \cdot 0.99} \approx 0.32$. Most flagged sensors are good, because the good ones are so many. The [Densities](#page-densities) page has the version of Bayes' rule for random vectors with densities, on which the Bayesian form of the Kalman filter rests.

## Independent events

Two events are independent when learning one leaves the probability of the other unchanged: $\mu(A \mid B) = \mu(A)$. Multiplying by $\mu(B)$ gives a condition that also makes sense for $\mu(B) = 0$, and for many events at once.

(def-independent-events)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-independent events
```
:::
::::

For example, for two tosses of a fair coin, "the first is heads" and "the second is heads" are independent. The third event "both tosses agree" is independent of each of them, but the three events are not independent as a family: all three have probability $1/2$, and their intersection has probability $1/4$ instead of $1/8$. So it is not enough to look at pairs.

(lemma-complements-of-independent-events)=
::::{prf:lemma} Complements of independent events {topics}`Independent events; complements`
:enumerated: false

If the events $(A_i)_{i \in I}$ are {term}`independent <Independent events>`, then so are the events that arise when some of the $A_i$ are replaced by $\Omega \setminus A_i$ ({term}`difference`).

:::{prf:proof}
:enumerated: false
:class: dropdown

We show the product formula for finitely many different indices, by induction on the number of sets in the intersection that have been replaced. Let $D$ be the intersection of all the sets but one replaced set $\Omega \setminus A_i$. By the induction hypothesis, the product formula holds for $D$ and for $A_i \cap D$, so $\mu(A_i \cap D) = \mu(A_i) \mu(D)$. By part 2 of [Properties of measures](#lemma-measure-properties), $\mu((\Omega \setminus A_i) \cap D) = \mu(D) - \mu(A_i \cap D) = (1 - \mu(A_i)) \mu(D)$, and $1 - \mu(A_i) = \mu(\Omega \setminus A_i)$ by part 1 of [Laws of probability](#lemma-laws-of-probability).
:::
::::

## Infinitely many events

For events $A_0, A_1, \ldots$, the event that infinitely many of them happen is $\bigcap_{n} \bigcup_{k \ge n} A_k$: for every $n$, some $A_k$ with $k \ge n$ happens. The sum of the probabilities decides how likely this is.

(theorem-borel-cantelli)=
::::{prf:theorem} The Borel–Cantelli lemmas {topics}`Borel–Cantelli lemmas, Independent events; infinitely many`
:enumerated: false

Let $A_0, A_1, \ldots$ be events of a {term}`probability space` with measure $\mu$, and let $A$ be the event that infinitely many of them happen ({term}`infinite sum <Infinite sum of extended nonnegative reals>`).

1. If $\sum_n \mu(A_n) < \infty$, then $\mu(A) = 0$.
2. If $\sum_n \mu(A_n) = \infty$ and the events are {term}`independent <Independent events>`, then $\mu(A) = 1$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* Let $f := \sum_n 1_{A_n}$ ({term}`indicator function`), which is $\infty$ on $A$. By part 1 of [Sums of nonnegative functions and Fatou's lemma](#theorem-integral-of-a-sum-of-functions), $\int f \, d\mu = \sum_n \mu(A_n) < \infty$. So $f < \infty$ {term}`almost everywhere`, by part 3 of [Null sets and integrals](#theorem-null-sets-and-integrals), and $\mu(A) = 0$.

*Part 2.* For $0 \le x$, $1 - x \le e^{-x}$: the function $x \mapsto e^{-x} - 1 + x$ is $0$ at $0$, and its derivative $1 - e^{-x}$ is nonnegative for $x \ge 0$, by [exp is its own derivative](#theorem-derivative-of-exponential), so it is increasing there, by [Consequences of the mean value theorem](#lemma-consequences-of-mean-value). By [Complements of independent events](#lemma-complements-of-independent-events) and part 1 of the [Laws of the exponential function](#theorem-exponential-laws), for $n \le N$,

$$\mu\Big( \bigcap_{k = n}^N (\Omega \setminus A_k) \Big) = \prod_{k = n}^N (1 - \mu(A_k)) \le \exp\!\Big( -\sum_{k = n}^N \mu(A_k) \Big).$$

As $N$ grows, the sum exceeds every real number, so the right side converges to $0$, by [Limits of the exponential](#lemma-exponential-limits). So the event that no $A_k$ with $k \ge n$ happens has probability $0$, by part 5 of [Properties of measures](#lemma-measure-properties). The complement of $A$ is the union of these events over $n$, and has probability $0$ by part 4 of the same lemma.
:::
::::

For example, if a coin is tossed again and again, with independent tosses, then with probability $1$ there are infinitely many runs of $100$ heads in a row: look at the tosses in separate blocks of $100$. The [Limit theorems](#page-limit-theorems) page uses part 1 to prove the strong law of large numbers.
