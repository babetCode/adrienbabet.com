---
title: Math
label: page-math
subtitle: "Proofs built on one short interface"
# subject: "Mathematics"
description: "A book of proofs, organized around a short interface of definitions and facts about logic, sets, functions, numbers and finite sums. The introduction traces the kinds of definition from Socrates to Carnap, and shows the job each one does in the book."
---

Proofs have long been my favorite type of writing. In high school, I would regularly spend hours on the [AoPS TeXeR](https://artofproblemsolving.com/texer), drafting proofs for my homework problems. It was often a [type 2](https://www.rei.com/blog/climb/fun-scale#:~:text=Type%202%20fun%20is%20miserable%20while%20it%E2%80%99s%20happening%2C%20but%20fun%20in%20retrospect.) experience, but something about the rigor was satisfying. It was like building a puzzle where the pieces were made of language.

Ordinary language does not fit together like a puzzle. Words have vague meanings, read differently by each person in each context: some pieces overlap, some leave gaps, and some cause [dispute](https://en.wikipedia.org/wiki/List_of_English_words_with_disputed_usage) over whether they belong in the box at all. The fix is to define them, but not every kind of definition fixes them. So how should we create precise definitions?

## What a definition is for

Philosophers have asked this since Plato's early dialogues, in which Socrates asks questions like "What is piety?" [@sep-definitions]. He wanted the essence of piety itself, not a report on how people use the word:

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

A nominal definition can report existing use, as a dictionary does, or set a new one:

:::{admonition}
:class: dictionary
```{embed} #term-descriptive definition
```
:::

:::{admonition}
:class: dictionary
```{embed} #term-stipulative definition
```
:::

Frege held that mathematics should give only stipulative definitions [@sep-definitions], and this book does. Once "even" is stipulated to mean "a multiple of two", the sentence "every even number is a multiple of two" cannot turn out false. A mathematical definition does not discover an essence. It decides what a word will mean, and the proofs work out what follows.

## How a definition states its meaning

A definition can fix what a word applies to in [three ways](https://en.wikipedia.org/wiki/Extensional_and_intensional_definitions). It can list everything the word applies to:

:::{admonition}
:class: dictionary
```{embed} #term-extensional definition
```
:::

There is no list of the even numbers, and a list is a condition in disguise anyway: defining $S$ as $\{a, b, c\}$ says that $x \in S$ exactly when $x = a$ or $x = b$ or $x = c$. A definition can also point:

:::{admonition}
:class: dictionary
```{embed} #term-ostensive definition
```
:::

Nobody can point at a number. That leaves stating the condition outright, and every definition in this book does:

:::{admonition}
:class: dictionary
```{embed} #term-intensional definition
```
:::

The rest of this section is kinds of intensional definition. The oldest is Plato's: start from a general kind and split it by some property, as *rational animal* splits *animal* [@sep-analysis].

:::{admonition}
:class: dictionary
```{embed} #term-genus–differentia definition
```
:::

The standard form is explicit:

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

{term}`Subtraction`, $a - b := a + (-b)$, passes both: each $-$ between two terms can be rewritten away, and no fact about $+$ becomes provable that wasn't before. A circular definition fails the first:

:::{admonition}
:class: dictionary
```{embed} #term-circular definition
```
:::

The book's definitions form a dependency graph, with an arrow from each definition to the words it uses, and the graph has no cycles:

:::{admonition}
:class: dictionary
![](#term-well-founded)
:::

Each chapter draws its graph as a diagram, and following the arrows from any chapter ends at the interface.

{term}`Division` is a conditional definition:

:::{admonition}
:class: dictionary
```{embed} #term-conditional definition
```
:::

$a / b := a \cdot b^{-1}$ applies only when $b \neq 0$, so $1 / 0$ is not part of the language and the definition does not need to eliminate it [@sep-definitions].

The {term}`power` is a recursive definition:

:::{admonition}
:class: dictionary
```{embed} #term-recursive definition
```
:::

$a^0 := 1$ and $a^{n + 1} := a^n \cdot a$ use powers to define powers, but only smaller ones, and [the natural numbers](#interface-natural-numbers) guarantee that exactly one function meets both clauses. The circularity is in the format, not the meaning [@sep-definitions].

Set theory's definition of the {term}`natural numbers <Natural number in ZFC>` is impredicative:

:::{admonition}
:class: dictionary
```{embed} #term-impredicative definition
```
:::

It defines them as the elements of every {term}`inductive set <Inductive set in ZFC>`, and $\mathbb N$ is itself an inductive set. Russell's vicious-circle principle forbids this: "whatever involves *all* of a collection must not be one of the collection" [@sep-definitions]. The {term}`least upper bound` breaks the principle the same way, being the least of all the upper bounds and one of them. Both foundations accept impredicative definitions, and so does this book.

## Definitions are shorthand

Whitehead and Russell called the definitions of *Principia Mathematica* "strictly speaking, typographical conveniences" [@sep-definitions]. By the test of eliminability, every definition in this book is one: a sentence that uses a defined word can be rewritten without it, and because the dependency graph is well founded, the rewriting ends.

Logicians have objected that definitions are more than conveniences [@sep-definitions]. A definition's letters are variables: $a - b := a + (-b)$ rewrites $s - t$ as $s + (-t)$ for any terms $s$ and $t$, so a sentence can quantify over them. A definition also answers to rules a convenience does not. In a passage where $y$ is fixed, writing $Gx$ for "$x > y$ and $x < 10$" is a harmless convenience. As a definition it holds for every $y$, so $G5$ is true when $y = 0$ and false when $y = 7$, and the definition proves a contradiction. These arguments show what kind of shorthand a definition is, not that it is something else. A definition is shorthand with variables that must pass the two tests.

## Where the shorthand ends

The rewriting ends in primitives:

:::{admonition}
:class: dictionary
```{embed} #term-primitive term
```
:::

Which words are primitive depends on where a development starts. The chapters start at the [interface](#page-foundations), where the primitives, besides the words of logic, are set and function. The interface does not define them one at a time. It states facts about them, for instance that a property of the elements of a set cuts out a subset:

:::{admonition}
:class: dictionary
```{embed} #term-implicit definition
```
:::

Hilbert defined *point*, *line* and *lies on* this way in his 1899 *Foundations of Geometry*, and wrote to Frege that "the basic elements can be thought of in any way one likes" [@sep-frege-hilbert]. Frege objected that axioms must be true statements about words whose meaning is already fixed [@sep-frege-hilbert]. This book uses both views, at different layers.

The interface takes Hilbert's view, and defines its most important objects by characterization:

:::{admonition}
:class: dictionary
![](#term-characterization)
:::

The real numbers are [defined](#interface-def-real-number) as the elements of a {term}`complete ordered field`, the natural numbers by $0$, the successor and induction, and a {term}`power set` as a set whose elements are exactly the subsets of a given set. Many different systems meet each characterization, but any two complete ordered fields are isomorphic, so a sentence stated in terms of the characterization is true of both or of neither.

The foundations take Frege's view. Each starts from fixed primitives and gives a construction for each characterization:

:::{admonition}
:class: dictionary
![](#term-construction)
:::

Carnap called a definition of this kind an explication [@sep-definitions]:

:::{admonition}
:class: dictionary
![](#term-explication)
:::

A construction keeps what the characterization says and adds facts nobody meant. Set theory builds $2$ as $\{\emptyset, \{\emptyset\}\}$, so in set theory $1 \in 2$. Type theory builds $2$ by applying a successor constructor twice, and $1 \in 2$ is not even a sentence there. Neither fact follows from the characterization, so no chapter can use either one. That is why a chapter word stands for different expressions in the two foundations, and the chapter's proofs hold in both.

## How the book is built

- **The chapters**, on [Linear algebra](#page-linear-algebra), [Calculus](#page-calculus), [Probabilities](#page-probabilities) and the [Kalman filter](#page-kalman-filter), make stipulative definitions, each shown in a box with the dictionary icon and each using only words defined before it. They prove their theorems from these definitions and the interface alone.
- **The [interface](#page-foundations)** holds the primitives, the characterizations, and a short list of facts the chapters assume. A fact belongs there only when the two foundations prove it in different ways; anything else is proved once, in a chapter.
- **The foundations** are optional. [Set theory](#page-set-theory) starts from membership and the axioms of ZFC. [Type theory](#page-type-theory) starts from the kernel of Lean and builds as Mathlib does. Each constructs objects that meet every characterization and proves every fact of the interface as a theorem.

So you can read the chapters taking the interface on trust, and read the foundations only to see the bottom of the graph.
