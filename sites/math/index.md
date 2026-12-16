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

{term}`Subtraction`, $a - b := a + (-b)$, passes both: each $-$ between two terms can be rewritten away, and no fact about $+$ becomes provable that wasn't before. Defining "$n$ is even" as "$n + 2$ is even" fails the first, because rewriting the word brings it back:

:::{admonition}
:class: dictionary
```{embed} #term-circular definition
```
:::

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

$a^0 := 1$ and $a^{n + 1} := a^n \cdot a$ use powers to define powers, but unlike the circular "even", only smaller ones: $a^3$ comes from $a^2$, and so on down to $a^0$, where the chain stops. [The natural numbers](#interface-natural-numbers) guarantee that exactly one function meets both clauses, so the circularity is in the format, not the meaning [@sep-definitions].

The {term}`least upper bound` of a set is the least of all its upper bounds, and is itself one of them. That makes it an impredicative definition:

:::{admonition}
:class: dictionary
```{embed} #term-impredicative definition
```
:::

Russell's vicious-circle principle forbids this: "whatever involves *all* of a collection must not be one of the collection" [@sep-definitions]. Mathematics needs least upper bounds to define the real numbers, so this book accepts impredicative definitions.

The adjectives so far sort definitions in two independent ways, by what a definition is for and by how it states its meaning, and some of them imply others:

```{mermaid}
flowchart BT
    subgraph purpose["What it is for"]
        direction BT
        descriptive["descriptive"] --> nominal["nominal"]
        stipulative["stipulative"] --> nominal
        real["real"]
    end
    subgraph form["How it states its meaning"]
        direction BT
        genus["genus–differentia"] --> explicit["explicit"]
        explicit --> intensional["intensional"]
        circular["circular"] --> intensional
        conditional["conditional"] --> intensional
        recursive["recursive"] --> intensional
        impredicative["impredicative"] --> intensional
        extensional["extensional"] -.->|"restates as"| intensional
        ostensive["ostensive"]
    end
    subgraph tests["Tests"]
        direction BT
        eliminable["eliminable"]
        conservative["conservative"]
    end
    explicit --> eliminable
    explicit --> conservative
```

*A solid arrow from one adjective to another means that every definition described by the first is also described by the second: every explicit definition is intensional, eliminable and conservative. The dashed arrow means that a list can be restated as a condition. Ostensive has no arrows, because pointing leaves the condition to the listener. A definition takes one adjective from each group, so a definition in this book is stipulative, and also intensional or one of the kinds below it.*

## Definitions form a graph

Each definition uses words defined before it, and each proof uses results proved before it. Every chapter draws these dependencies as a diagram. Each node is a definition, a lemma, a theorem, or a fact the chapter assumes without proof. Each arrow points from a node to something it depends on: a solid arrow to a definition that its statement uses, and a dashed arrow to a result that its proof uses. A definition can depend on a fact as well as on other definitions: the power points to [the natural numbers](#interface-natural-numbers), the fact that guarantees its two clauses define a function.

A circular definition is a cycle in this graph: following the arrows from a word leads back to it, directly or through the definitions of other words. The book's graph has no cycles, and following its arrows down always ends at words used without definition:

:::{admonition}
:class: dictionary
```{embed} #term-primitive term
```
:::

A graph like this is well founded:

:::{admonition}
:class: dictionary
![](#term-well-founded)
:::

## Definitions are shorthand

Well-foundedness is what makes every definition shorthand. Whitehead and Russell called the definitions of *Principia Mathematica* "strictly speaking, typographical conveniences" [@sep-definitions]. By the test of eliminability, every definition in this book is one: a sentence that uses a defined word can be rewritten without it, and because the graph is well founded, rewriting again and again ends in a sentence that uses only primitives. Proofs unfold the same way: each dashed arrow can be replaced by the proof it points to, and the replacing ends.

Logicians have objected that definitions are more than conveniences [@sep-definitions]. A definition's letters are variables: $a - b := a + (-b)$ rewrites $s - t$ as $s + (-t)$ for any terms $s$ and $t$, so a sentence can quantify over them. A definition also answers to rules a convenience does not. In a passage where $y$ is fixed, writing $Gx$ for "$x > y$ and $x < 10$" is a harmless convenience. As a definition it holds for every $y$, so $G5$ is true when $y = 0$ and false when $y = 7$, and the definition proves a contradiction. These arguments show what kind of shorthand a definition is, not that it is something else. A definition is shorthand with variables that must pass the two tests.

So every chapter, unfolded far enough, is a sentence about its primitives. What those sentences say depends on which primitives the unfolding reaches.

## Choosing the bottom

Which words are primitive depends on where a development starts, and this book has two starting points. [Set theory](#page-set-theory) starts from one primitive relation, membership. [Type theory](#page-type-theory) starts from the rules of the kernel of Lean. Both build the same mathematics, but not in the same way.

Set theory defines the {term}`natural numbers <Natural number in ZFC>` as the elements of every {term}`inductive set <Inductive set in ZFC>`, a set that contains $\emptyset$ and the successor of each of its elements. It builds $2$ as $\{\emptyset, \{\emptyset\}\}$, so in set theory $1 \in 2$. Type theory builds $2$ by applying a successor constructor twice, and $1 \in 2$ is not even a sentence there. A chapter that used $1 \in 2$ would be true in one foundation and meaningless in the other.

Fully unfolded, a chapter would be a long sentence about membership in one foundation and a different one about Lean's types in the other. Neither tells a reader much about matrices or probabilities. So the chapters stop above both foundations, at a layer that each of them can supply: the [interface](#page-foundations).

## The interface

The interface's primitives, besides the words of logic, are set and function. It does not define them one at a time. It states facts about them, for instance that a property of the elements of a set cuts out a subset:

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

The real numbers are [defined](#interface-def-real-number) as the elements of a {term}`complete ordered field`, the natural numbers by $0$, the successor and recursion, and a {term}`power set` as a set whose elements are exactly the subsets of a given set. Many different systems meet each characterization, but any two complete ordered fields are isomorphic, so a sentence stated in terms of the characterization is true of both or of neither.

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

A construction keeps what the characterization says and adds facts nobody meant, such as $1 \in 2$ in set theory. Those facts do not follow from the characterization, so no chapter can use them. That is why a chapter word stands for different expressions in the two foundations, and the chapter's proofs hold in both.

## How the book is built

- **The chapters**, on [Linear algebra](#page-linear-algebra), [Calculus](#page-calculus), [Probabilities](#page-probabilities) and the [Kalman filter](#page-kalman-filter), make stipulative definitions, each shown in a box with the dictionary icon and each using only words defined before it. They prove their theorems from these definitions and the interface alone.
- **The [interface](#page-foundations)** holds the primitives, the characterizations, and a short list of facts the chapters assume. A fact belongs there only when the two foundations prove it in different ways; anything else is proved once, in a chapter.
- **The foundations** are optional. Each constructs objects that meet every characterization and proves every fact of the interface as a theorem.

So you can read the chapters taking the interface on trust, and read the foundations only to see the bottom of the graph.
