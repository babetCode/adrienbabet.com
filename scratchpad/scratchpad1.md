---
title: Math
label: page-math
subtitle: "Proofs built on one short interface"
# subject: "Mathematics"
description: "A book of proofs, organized around a short interface of definitions and facts about logic, sets, functions, numbers and finite sums. The introduction traces the kinds of definition from Socrates to Carnap, and shows the job each one does in the book."
---

Proofs have long been my favorite type of writing. In high school, I would regularly spend hours on the [AoPS TeXeR](https://artofproblemsolving.com/texer), drafting proofs for my homework problems. It was often a [type 2](https://www.rei.com/blog/climb/fun-scale#:~:text=Type%202%20fun%20is%20miserable%20while%20it%E2%80%99s%20happening%2C%20but%20fun%20in%20retrospect.) experience, but something about the rigor was satisfying. It was like building a puzzle where the pieces were made of language.

Ordinary language does not fit together like a puzzle. Words are colloquially used with vague meanings, and interpreted differently by each person in each context. To extend the puzzle piece analogy: some of the pieces overlap, some have gaps, and others cause [dispute](https://en.wikipedia.org/wiki/List_of_English_words_with_disputed_usage) over whether they should have been in the puzzle box to begin with. At risk of stating the obvious: the solution to the vague, context dependent meaning of words is to define their meaning. However, not all methods of definition provide an adequate solution. For example, [dictionaries](https://plato.stanford.edu/archives/fall2023/entries/definitions/#DicDef) are designed for learning colloquial usage, and are therefore only somewhat helpful. So how should we create precise definitions?

Philosophers have asked this since Plato's early dialogues, in which Socrates asks questions like "What is piety?" [@sep-definitions]. Plato answered with a method of division: start from a general kind, split it in two by some property, and keep splitting until only the thing being defined is left. Splitting *animal* into *rational* and *non-rational* defines a human as a rational animal [@sep-analysis]. The result is a genus–differentia definition:

:::{admonition}
:class: dictionary
```{embed} #term-genus–differentia definition
```
:::

Aristotle took such definitions to state what a thing is: in W. D. Ross's translation of *Metaphysics*, he writes "definition is the formula of the essence" [-@aristotle_metaphysics_ross].

Socrates wanted the essence of piety itself, not a report on how people use the word. He was after a real definition, not a nominal one:

:::{admonition}
:class: dictionary
```{embed} #term-real definition
```
:::

:::{admonition}
:class: dictionary
```{embed} #term-nominal definition
```
:::

Locke drew the line with gold. Its real essence is the constitution of its smallest parts, which a chemist investigates. Its nominal essence is the idea the word stands for: "a Body yellow, of a certain weight, malleable, fusible, and fixed" [@sep-definitions]. Nominal definitions divide further by purpose. A dictionary gives descriptive definitions, and a mismatch with existing use is an objection to them:

:::{admonition}
:class: dictionary
```{embed} #term-descriptive definition
```
:::

Mathematics gives stipulative definitions, and Frege held that it should give no other kind [@sep-definitions]:

:::{admonition}
:class: dictionary
```{embed} #term-stipulative definition
```
:::

Once "even" is stipulated to mean "a multiple of two", the sentence "every even number is a multiple of two" cannot turn out false. A mathematical definition does not discover an essence. It decides what a word will mean, and the proofs work out what follows.

A definition can fix what a word applies to in [three ways](https://en.wikipedia.org/wiki/Extensional_and_intensional_definitions). It can list everything the word applies to:

:::{admonition}
:class: dictionary
```{embed} #term-extensional definition
```
:::

A list can only define a word that applies to finitely many things, and the words of mathematics rarely do: there is no list of the even numbers. A list is also a condition in disguise. Defining $S$ as $\{a, b, c\}$ says that $x \in S$ exactly when $x = a$ or $x = b$ or $x = c$. A definition can also point:

:::{admonition}
:class: dictionary
```{embed} #term-ostensive definition
```
:::

"Let the insect on that branch be called 'Charlie'" is an ostensive definition [@sep-definitions]. It gives an example and leaves the condition to the listener, and nobody can point at a number. That leaves stating the condition outright, as in "a bachelor is an unmarried man". So every definition in this book is intensional:

:::{admonition}
:class: dictionary
```{embed} #term-intensional definition
```
:::

Frege and Russell wanted every arithmetical truth to follow from logic and definitions alone [@sep-analysis], so a definition had to settle what a word means and nothing else. The standard form is explicit:

:::{admonition}
:class: dictionary
```{embed} #term-explicit definition
```
:::

An explicit definition passes two tests [@sep-definitions]:

:::{admonition}
:class: dictionary
![](#term-eliminable)
:::

:::{admonition}
:class: dictionary
![](#term-conservative)
:::

{term}`Subtraction`, $a - b := a + (-b)$, passes both: each $-$ between two terms can be rewritten away, and no fact about $+$ becomes provable that wasn't before. A circular definition fails:

:::{admonition}
:class: dictionary
```{embed} #term-circular definition
```
:::

If a word is defined through a second word, and the second through the first, neither can be eliminated. The book's definitions form a dependency graph, with an arrow from each definition to the words it uses, and the graph has no cycles:

:::{admonition}
:class: dictionary
![](#term-well-founded)
:::

That is why each chapter draws its dependency graph as a diagram. Every arrow points to something defined or proved earlier, and following the arrows from any chapter ends at the interface.

Not every definition in the book is explicit, but each states a necessary and sufficient condition. {term}`Division` is a conditional definition:

:::{admonition}
:class: dictionary
```{embed} #term-conditional definition
```
:::

$a / b := a \cdot b^{-1}$ applies only when $b \neq 0$, so $1 / 0$ is not part of the language and the definition does not need to eliminate it [@sep-definitions]. Mathlib, the library of the Lean proof assistant, instead defines $0^{-1} := 0$, so that $a / 0 = 0$ and division is defined everywhere. No chapter uses that fact.

The {term}`power` is a recursive definition:

:::{admonition}
:class: dictionary
```{embed} #term-recursive definition
```
:::

$a^0 := 1$ and $a^{n + 1} := a^n \cdot a$ use powers to define powers, but only smaller ones: $a^3$ comes from $a^2$, which comes from $a^1$, which comes from $a^0$, where the chain stops. The two clauses are a condition on a function, and [the natural numbers](#interface-natural-numbers) guarantee that exactly one function meets it, so the circularity is only on the surface [@sep-definitions].

Set theory's definition of the {term}`natural numbers <Natural number in ZFC>` is impredicative:

:::{admonition}
:class: dictionary
```{embed} #term-impredicative definition
```
:::

It defines them as the elements of every {term}`inductive set <Inductive set in ZFC>`, a set that contains $\emptyset$ and the successor of each of its elements, and $\mathbb N$ is itself an inductive set. Russell's vicious-circle principle forbids this: "whatever involves *all* of a collection must not be one of the collection" [@sep-definitions]. The {term}`least upper bound` of a set breaks the principle the same way, since it is the least of all the upper bounds and is one of them. Both foundations accept impredicative definitions, and so does this book.

Following definitions back must end somewhere. Descartes advised reducing a problem "to its simplest terms" [@sep-analysis], and Tarski described [primitive terms](https://en.wikipedia.org/wiki/Primitive_notion) as a small group of expressions that seem immediately understandable:

:::{admonition}
:class: dictionary
```{embed} #term-primitive term
```
:::

Which words are primitive depends on where a development starts. The chapters of this book start at the [interface](#page-foundations), where the primitives, besides the words of logic, are set and function. The interface does not define them one at a time. It states facts about them, for instance that a property of the elements of a set cuts out a subset, and these facts are an implicit definition:

:::{admonition}
:class: dictionary
```{embed} #term-implicit definition
```
:::

Hilbert defined *point*, *line* and *lies on* this way in his 1899 *Foundations of Geometry*, and wrote to Frege that "the basic elements can be thought of in any way one likes" [@sep-frege-hilbert]. Frege objected that axioms must be true statements about words whose meaning is already fixed. Beth later proved that in first-order logic, an implicit definition that fixes the meaning of a word once the meanings of the other words are fixed can always be made explicit [@sep-definitions]. Hilbert's axioms do not fix their words that way, and neither does the interface: many different systems satisfy them. The two views never met, and this book uses both.

The interface takes Hilbert's view. It defines its most important objects by characterization:

:::{admonition}
:class: dictionary
![](#term-characterization)
:::

The real numbers are [defined](#interface-def-real-number) as the elements of a {term}`complete ordered field`: an ordered field in which every nonempty subset that is bounded above has a least upper bound. The natural numbers are defined by $0$, the successor and induction, and a {term}`power set` as a set whose elements are exactly the subsets of a given set. Many different sets meet each characterization, as Hilbert expected: "any theory can always be applied to infinitely many systems of basic elements" [@sep-frege-hilbert]. But any two complete ordered fields are isomorphic: their elements can be matched one to one so that sums, products and the order agree. So a sentence stated in terms of the characterization is true of both or of neither, and it does not matter which one plays the part of $\mathbb R$.

The foundations take Frege's view. Each starts from fixed primitives and gives a construction for each characterization of the interface:

:::{admonition}
:class: dictionary
![](#term-construction)
:::

Carnap called a definition of this kind an explication [@sep-definitions]:

:::{admonition}
:class: dictionary
![](#term-explication)
:::

The standard example is the ordered pair. Set theory defines $(a, b)$ as $\{\{a\}, \{a, b\}\}$. This has the one property that matters, that $(a, b) = (c, d)$ exactly when $a = c$ and $b = d$, and it adds facts nobody means by "pair", such as $\{a\} \in (a, b)$. Constructions of numbers add facts of the same kind. Set theory builds $2$ as $\{\emptyset, \{\emptyset\}\}$, so in set theory $1 \in 2$. Type theory builds $2$ by applying a successor constructor twice, and $1 \in 2$ is not even a sentence there. Neither fact follows from the characterization of the natural numbers, so no chapter can use either one.

One objection seems to undercut all of this. Whitehead and Russell called the definitions of *Principia Mathematica* "strictly speaking, typographical conveniences", and by the test of eliminability every definition in this book is one: a sentence that uses a defined word can be rewritten without it, and because the dependency graph is well founded, the rewriting ends in primitives. Logicians have argued that definitions cannot be mere conveniences [@sep-definitions]. Their arguments show what kind of shorthand a definition is, not that it is something else.

A definition's letters are variables. $a - b := a + (-b)$ does not replace one string of symbols. It rewrites $s - t$ as $s + (-t)$ for any terms $s$ and $t$, and a sentence can quantify over its variables, as in "$(a - b) + b = a$ for all $a$ and $b$". A definition also answers to rules that a convenience does not. In a passage where $y$ is fixed, writing $Gx$ for "$x > y$ and $x < 10$" is a harmless convenience. As a definition it holds for every $y$, so it makes $G5$ true when $y = 0$ and false when $y = 7$. From that contradiction it proves $0 = 1$, a new fact about words that were already there, so it is not conservative. Nor does a definition have to be shorter than what it replaces. What it adds is a concept to build on, and the book's layers show that the concept does not depend on how it is spelled out. The chapters' words are shorthand only as far down as set and function, which each foundation spells out in its own way. So one chapter word stands for different expressions in set theory and in type theory, and the chapter's proofs hold in both, because they use only what the definitions say.

Each part of the book uses its own kinds of definition:

- **The chapters**, on [Linear algebra](#page-linear-algebra), [Calculus](#page-calculus), [Probabilities](#page-probabilities) and the [Kalman filter](#page-kalman-filter), make stipulative definitions: explicit like subtraction, conditional like division, or recursive like the power. Each is shown in a box with the dictionary icon, and each uses only words defined before it. The chapters prove their theorems from these definitions and the interface alone.
- **The [interface](#page-foundations)** holds the primitives, set and function, the characterizations of the natural numbers, the real numbers and the basic constructions on sets, and a short list of facts that the chapters assume. A fact belongs to the interface only when the two foundations prove it in different ways. Anything that follows from the interface the same way in both is proved once, in a chapter.
- **The foundations** are optional. [Set theory](#page-set-theory) starts from one primitive relation, membership, and the axioms of ZFC. [Type theory](#page-type-theory) starts from the rules of the kernel of Lean and builds as Mathlib does. Each constructs objects that meet every characterization of the interface and proves every fact of the interface as a theorem. Their constructions are different explications of the same words, and the interface is where the differences stop mattering.

So you can read the chapters taking the interface on trust, and read the foundations only to see the bottom of the graph.
