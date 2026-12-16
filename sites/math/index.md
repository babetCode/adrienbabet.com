---
title: Math
label: page-math
subtitle: "Proofs built on one short interface"
# subject: "Mathematics"
description: "A book of proofs, organized around a short interface of definitions and facts about logic, sets, functions, numbers and finite sums. The introduction traces the kinds of definition from Socrates to Carnap, and shows the job each one does in the book."
---

Proofs have long been one of my favorite types of writing. It's like building a puzzle where the pieces are made of language. It's often a type 2 experience[^type-2-fun], but something about the rigor is satisfying. While some of these chapters may be a bit dense for ordinary reading pleasure, the goal of this page is to preview some of the satisfaction that becomes possible when the language fits together just right. We will discuss definitions, how they work together, and how the coming chapters use them.

[^type-2-fun]: Type 2 fun is fun only in retrospect. See [REI - Fun Scale](https://www.rei.com/blog/climb/fun-scale#:~:text=Type%202%20fun%20is%20miserable%20while%20it%E2%80%99s%20happening%2C%20but%20fun%20in%20retrospect).

## Anatomy of a definition

Ordinary language does not fit together like a puzzle. Words are colloquially used with vague meanings, interpreted differently by each person in each context: some pieces overlap, some leave gaps, and some cause dispute over whether they belong in the puzzle box at all[^english-disputes]. The solution to a word with nebulous meaning is clear: we must define its meaning. The question then becomes: how should we define its meaning?

[^english-disputes]: Dozens of examples can be found at https://en.wikipedia.org/wiki/List_of_English_words_with_disputed_usage and https://en.wikipedia.org/wiki/English_usage_controversies.

:::{admonition}
:class: dictionary
```{embed} #term-definition
```
:::

Every definition has two sides: the term whose meaning is in question, and the content which supplies that meaning. The term being defined is called the *definiendum*.

:::{admonition}
:class: dictionary
```{embed} #term-definiendum
```
:::

Whatever does the defining is called the *definiens*.

:::{admonition}
:class: dictionary
```{embed} #term-definiens
```
:::

For example, if we define "even" as "a multiple of two", then "even" is the definiendum and "a multiple of two" is the definiens. How the two are related depends on what we want the definition to do.

## Goals of definition

Most dictionaries aim to describe how words are used colloquially [^colloquial-dictionary] and are therefore only somewhat helpful for precision. These are called *lexical definitions*.

[^colloquial-dictionary]: Which occasionally causes further dispute. [Anywho](https://www.merriam-webster.com/dictionary/anywho), [irregardless](https://www.merriam-webster.com/dictionary/irregardless) of how [cringey](https://www.merriam-webster.com/dictionary/cringey) [adulting](https://www.merriam-webster.com/dictionary/adulting) gets, let's [utilize](https://www.merriam-webster.com/dictionary/utilize) the [ginormous](https://www.merriam-webster.com/dictionary/ginormous) [expresso](https://www.merriam-webster.com/dictionary/expresso) machine, [unthaw](https://www.merriam-webster.com/dictionary/unthaw) the pastries, [orientate](https://www.merriam-webster.com/dictionary/orientate) ourselves toward the kitchen, and [conversate](https://www.merriam-webster.com/dictionary/conversate) about whether making coffee is [funner](https://www.merriam-webster.com/dictionary/funner) than eating what is [supposably](https://www.merriam-webster.com/dictionary/supposably) the [funnest](https://www.merriam-webster.com/dictionary/funnest) breakfast of our lives.

:::{admonition}
:class: dictionary
```{embed} #term-lexical definition
```
:::

However, instead of asking "how do people usually use this word?", we might instead ask "what definition of this word is best suited to describe the things we wish to talk about?". Definitions which are chosen this way are called *stipulative definitions*.

:::{admonition}
:class: dictionary
```{embed} #term-stipulative definition
```
:::

For example, once the word "even" is stipulated to mean "a multiple of two", the sentence "every even number is a multiple of two" cannot turn out false. Mathematical definitions are stipulative; they decide what a word will mean, and the proofs work out what follows.

### Methods of definition

A {term}`definition`'s {term}`definiens` may be constructed using a variety of methods, regardless of whether it is {term}`lexical <lexical definition>` or {term}`stipulative <stipulative definition>`. When the {term}`definiens` points at examples, we call it *ostensive*.

:::{admonition}
:class: dictionary
```{embed} #term-ostensive definition
```
:::

For example, if you ask "what is cyan?", and someone points at a [robin egg](https://commons.wikimedia.org/wiki/File:American_Robin_Eggs_in_Nest.jpg) and says "that color is cyan", that is an ostensive definition. While this is a fast way to get a heuristic for concrete concepts, it may lack precision, especially when the {term}`definiendum` may also label things much different from those listed[^ostensive-clarification].

[^ostensive-clarification]: Without clarification, one might assume that only eggs could be cyan.

The most precise ostensive definition points out every member of the category. We call this *extensional*.

:::{admonition}
:class: dictionary
```{embed} #term-extensional definition
```
:::

For example, english-speaking children are often taught the extensional definition of the alphabet:

:::{div .text-center .flush}
a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, s, t, u, v, w, x, y, z.
:::

However, there are many categories which we wish to define precisely, but which are too big to enumerate. In order to define these terms, we must use requirements.

If a definition's definiens is a rule or set of requirements which are necessary and sufficient to be described by a word, whether or not it also points out examples, we call it *intensional*.

:::{admonition}
:class: dictionary
```{embed} #term-intensional definition
```
:::

For example, our definition of "intensional definition" is itself intensional:
- If a definition is intensional $\rightarrow$ then its definiens consists of a rule or set of requirements which are necessary and sufficient to be in the category labeled by the definiendum *(necessary)*.
- If a definition's definiens consists of a rule or set of requirements which are necessary and sufficient to be in the category labeled by the definiendum $\rightarrow$ then it is intensional *(sufficient)*.

Since the list in every {term}`extensional definition` states the necessary and sufficient rule "is one of the things in this list", all extensional definitions are also {term}`intensional <intensional definition>`[^extensional-vs-intensional].

[^extensional-vs-intensional]: Common usage does not settle how the two kinds relate. Wikipedia's [article](https://en.wikipedia.org/wiki/Extensional_and_intensional_definitions) says

    **I.** that an intensional definition gives meaning "by specifying necessary and sufficient conditions for when the term should be used",
    
    **II.** that an extensional definition gives meaning "by specifying every object that falls under the definition of the term in question", and
    
    **III.** that the two are opposite approaches.
    
    Any two of these claims can hold together, but not all three: the list "$a$, $b$, $c$" states the condition "$x$ is $a$, $b$ or $c$", which is necessary and sufficient, so a list is also an intensional definition. Logic textbooks keep the two apart by asking an intensional definition for attributes instead of conditions. For Hurley, an intensional definition "assigns a meaning to a word by indicating the qualities or attributes that the word connotes" [@hurley-concise-introduction-to-logic, p. 104], and for Copi, Cohen and McMahon, "the set of attributes shared by all and only those objects to which a general term refers is called the intension (or connotation) of that term" [@copi-introduction-to-logic, p. 91]. But being $a$, $b$ or $c$ is an attribute, shared by all and only $a$, $b$ and $c$, so the opposition still fails unless some attributes are ruled out, and neither book says which. Copi's "the set" also assumes that only one set of attributes fits, which the book's own next example disproves: "equilateral triangle" and "equiangular triangle" have different intensions and the same extension [@copi-introduction-to-logic, pp. 91–92]. The textbooks also disagree with Wikipedia about lists: for them an extensional definition may name only some of the members, and is complete when it names them all [@hurley-concise-introduction-to-logic, pp. 102–103].
  
    This book keeps the first two claims and drops the third, for two reasons. A necessary and sufficient condition is exactly what a definition in mathematics must supply: it leaves no object about which the word's application is in doubt, and it is what lets a proof replace the word by its definiens. And mathematics already reads a list as a condition: the set $\{a, b\}$ is the set whose elements are exactly the $x$ with $x = a$ or $x = b$, which is how the set-theory foundation defines a {term}`pair <Pair set in ZFC>`. So an extensional definition here is an intensional definition whose condition is a list, and a list that leaves members out is only ostensive, as on Wikipedia, where an ostensive definition points to "one or more members of a set (but not necessarily all)".

## Two tests

A stipulative definition cannot misreport how a word is used, but it can still go wrong in two ways: it can leave the word without a definite meaning, or it can slip in a new claim. Two tests rule these out [@sep-definitions]:

:::{admonition}
:class: dictionary
![](#term-eliminable)
:::

:::{admonition}
:class: dictionary
![](#term-conservative)
:::

The simplest way to pass both is to define a word by an expression that does not contain it:

:::{admonition}
:class: dictionary
```{embed} #term-explicit definition
```
:::

{term}`Subtraction`, $a - b := a + (-b)$, is explicit. Each $-$ between two terms can be rewritten away, and no fact about $+$ becomes provable that wasn't before. A definition that uses its own word fails the first test:

:::{admonition}
:class: dictionary
```{embed} #term-circular definition
```
:::

Defining "$n$ is even" as "$n + 2$ is even" brings "even" back every time it is rewritten. Worse, it fixes no meaning at all: the condition holds if "even" is true of every integer, of none, of the multiples of two, or of the rest, and the definition cannot say which.

The {term}`power` looks circular, but is not:

:::{admonition}
:class: dictionary
```{embed} #term-recursive definition
```
:::

$a^0 := 1$ and $a^{n + 1} := a^n \cdot a$ use powers to define powers, but only smaller ones: $a^3$ comes from $a^2$, and so on down to $a^0$, where the chain stops. [The natural numbers](#interface-natural-numbers) guarantee that exactly one function meets both clauses, so $a^n$ can be rewritten as "the value at $n$ of the one function that meets both clauses", and the definition passes both tests [@sep-definitions]. The circularity is in the format, not the meaning.

{term}`Division` seems to fail the first test:

:::{admonition}
:class: dictionary
```{embed} #term-conditional definition
```
:::

$a / b := a \cdot b^{-1}$ applies only when $b \neq 0$, so it gives no way to rewrite $1 / 0$. The fix is to leave $1 / 0$ out of the language. A conditional definition passes both tests for the sentences its condition allows, and those are the only sentences it was meant to make [@sep-definitions].

The last kind passes both tests and was rejected anyway. The {term}`least upper bound` of a set is the least of all its upper bounds, and is itself one of them:

:::{admonition}
:class: dictionary
```{embed} #term-impredicative definition
```
:::

Russell's vicious-circle principle forbids this: "whatever involves *all* of a collection must not be one of the collection" [@sep-definitions]. His worry was the paradoxes, not the two tests. Mathematics needs least upper bounds to define the real numbers, so this book accepts impredicative definitions.

## How the kinds combine

Each kind above answers a question about a definition. Answers to the same question exclude each other, but answers to different questions combine [@sep-definitions]: a dictionary can define a color word by pointing, and this book defines division both explicitly and conditionally.

```{mermaid}
flowchart TB
    %% Invisible links (~~~): put "report or decide" above "a definition", and stack
    %% answers and questions vertically, so the diagram stays narrow and its text readable.
    lexical ~~~ stipulative
    stipulative ~~~ purpose
    purpose ~~~ def
    def["a definition"]
    def --> purpose(["Does it report a use<br>or decide one?"])
    purpose -->|report| lexical["lexical"]
    purpose -->|decide| stipulative["stipulative"]
    def --> means(["Does it state a necessary<br>and sufficient condition?"])
    means -->|no| ostensive["e.g. an ostensive definition<br>that leaves members out"]
    means ---->|yes| intensional["intensional"]
    intensional --> scope(["Does it hold everywhere?"])
    scope -->|yes| unconditional["unconditional"]
    scope -->|no| conditional["conditional"]
    intensional --> listed(["Is the condition a list?"])
    listed -->|yes| extensional["extensional, and so<br>explicit and predicative"]
    listed ---->|no| rule["not a list"]
    rule --> shape(["Is it a wider kind<br>and a difference?"])
    shape -->|yes| genus["genus–differentia"]
    shape -->|no| othershape["other"]
    rule --> self(["Does the condition use the word?"])
    self -->|no| explicit["explicit"]
    self -->|only at smaller values| recursive["recursive"]
    self -->|yes| circular["circular"]
    rule --> totality(["Does it refer to all of a collection that contains what it defines?"])
    totality -->|no| predicative["predicative"]
    totality -->|yes| impredicative["impredicative"]
    unconditional ~~~ conditional
    genus ~~~ othershape
    explicit ~~~ recursive ~~~ circular
    predicative ~~~ impredicative
    ostensive ~~~ intensional
    conditional ~~~ listed
    extensional ~~~ rule
    othershape ~~~ self
    circular ~~~ totality
    classDef start fill:#076678,stroke:#076678,color:#f9f5d7
    class def start
```

*Each rounded box is a question, and the arrows from it lead to its answers. A definition gives one answer to each question it reaches. The questions after "intensional" are only asked of an intensional definition, because only a condition can be a list, can contain the word, or can hold under a further condition. A list is never asked whether it uses the word or is impredicative: it only names its members. An extensional definition is also ostensive: its list points out every member.*

Every definition in this book is stipulative and intensional, so what tells them apart is their answers to the last four questions. Here are the examples from this page:

| Definition | Shape | Uses the word? | Conditional? | Impredicative? |
|---|---|---|---|---|
| even: a multiple of two | genus–differentia | explicit | no | no |
| $S := \{a, b, c\}$ | extensional | explicit | no | no |
| subtraction: $a - b := a + (-b)$ | other | explicit | no | no |
| division: $a / b := a \cdot b^{-1}$ | other | explicit | yes, $b \neq 0$ | no |
| power: $a^{n+1} := a^n \cdot a$ | other | recursive | no | no |
| least upper bound | genus–differentia | explicit | no | yes |
| even: $n + 2$ is even (rejected) | other | circular | no | no |

The two tests are not in the diagram, because they are not choices: every definition in this book passes both. Only the circular one in the last row fails.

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
