---
title: Math
label: page-math
subtitle: "Proofs built on one short interface"
# subject: "Mathematics"
description: "A book of proofs, organized around a short interface of definitions and facts about logic, sets, functions, numbers and finite sums. The introduction shows how definitions and theorems form a well-founded graph, why definitions can be used as abbreviations, and how one interface lets the same proofs rest on different foundations."
---

Proofs have long been one of my favorite types of writing. It's often a type 2 experience[^type-2-fun], but something about the rigor is satisfying. It's like building a puzzle where the pieces are made of language. 

[^type-2-fun]: Type 2 fun is fun only in retrospect. See [REI - Fun Scale](https://www.rei.com/blog/climb/fun-scale#:~:text=Type%202%20fun%20is%20miserable%20while%20it%E2%80%99s%20happening%2C%20but%20fun%20in%20retrospect).

Ordinary language does not fit together like a puzzle. Words are colloquially used with vague meanings, interpreted differently by each person in each context: some pieces overlap, some leave gaps, and some cause dispute over whether they belong in the puzzle box at all[^english-disputes]. The solution to a word with nebulous meaning is clear: we must define its meaning. The question then becomes: how should we define its meaning?

The goal of this page is to preview some of the satisfaction that becomes possible when the language fits together just right. We will discuss definitions, how they work together, and how the coming chapters use them.

[^english-disputes]: Dozens of examples can be found in Wikipedia's [List of English words with disputed usage](https://en.wikipedia.org/wiki/List_of_English_words_with_disputed_usage) and its article [English usage controversies](https://en.wikipedia.org/wiki/English_usage_controversies).

(def-definition)=
::::{div}
:::{admonition}
:class: primitive
```{embed} #term-definition
```
:::
::::
*(The hammer icon indicates this is a {term}`primitive` definition, as discussed below).*

## Anatomy of a definition {topics}`Definition; its two sides`

Every definition has two sides: the term whose meaning is in question, and the content which supplies that meaning. The term being defined is called the *definiendum*.

(def-definiendum)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-definiendum
```
:::
::::

Whatever does the defining is called the *definiens*.

(def-definiens)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-definiens
```
:::
::::

For example, if we define "the pope" as "the head of the catholic church", then "the pope" is the definiendum and "the head of the catholic church" is the definiens.

## Purpose of definition {topics}`Definition; purposes`

Not all definitions have the same purpose. For example, most dictionaries aim to describe how words are used colloquially [^colloquial-dictionary] and are therefore only somewhat helpful for making precise claims. If a definition aligns with common use, we call it a *lexical definition*.

[^colloquial-dictionary]: Which occasionally causes further dispute. [Anywho](https://www.merriam-webster.com/dictionary/anywho), [irregardless](https://www.merriam-webster.com/dictionary/irregardless) of how [cringey](https://www.merriam-webster.com/dictionary/cringey) [adulting](https://www.merriam-webster.com/dictionary/adulting) gets, let's [utilize](https://www.merriam-webster.com/dictionary/utilize) the [ginormous](https://www.merriam-webster.com/dictionary/ginormous) [expresso](https://www.merriam-webster.com/dictionary/expresso) machine, [unthaw](https://www.merriam-webster.com/dictionary/unthaw) the pastries, [orientate](https://www.merriam-webster.com/dictionary/orientate) ourselves toward the kitchen, and [conversate](https://www.merriam-webster.com/dictionary/conversate) about whether making coffee is [funner](https://www.merriam-webster.com/dictionary/funner) than eating what is [supposably](https://www.merriam-webster.com/dictionary/supposably) the [funnest](https://www.merriam-webster.com/dictionary/funnest) breakfast of our lives.

(def-lexical-definition)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-lexical definition
```
:::
::::

However, we sometimes only care about a definitions which are specifically chosen for their ability to describe the things we wish to talk about. These definitions are called *stipulative definitions*.

(def-stipulative-definition)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-stipulative definition
```
:::
::::

For example, once the word "even" is stipulated to mean "a multiple of two", the sentence "every even number is a multiple of two" cannot turn out false. Mathematical definitions are stipulative; they decide what a word will mean, and the proofs work out what follows.

### Methods of definition {topics}`Definition; methods`

A {term}`definition`'s {term}`definiens` may be constructed using a variety of methods, regardless of whether it is {term}`lexical <lexical definition>` or {term}`stipulative <stipulative definition>`. When the {term}`definiens` points at examples, we call it *ostensive*.

(def-ostensive-definition)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-ostensive definition
```
:::
::::

For example, if you ask "what is cyan?", and someone points at a [robin egg](https://commons.wikimedia.org/wiki/File:American_Robin_Eggs_in_Nest.jpg) and says "that color is cyan", that is an ostensive definition. While this is a fast way to get a heuristic for concrete concepts, it may lack precision, especially when the {term}`definiendum` may also label things much different from those listed[^ostensive-clarification].

[^ostensive-clarification]: Without clarification, one might assume that only eggs could be cyan.

The most precise ostensive definition points out every member of the category. We call this *extensional*.

(def-extensional-definition)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-extensional definition
```
:::
::::

For example, english-speaking children are often taught the extensional definition of the alphabet:

:::{div .text-center .flush}
a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, s, t, u, v, w, x, y, z.
:::

However, there are many categories which we wish to define precisely, but which are too big to enumerate. In order to define these terms, we must use requirements.

If a definition's definiens is a rule or set of requirements which are necessary and sufficient to be described by a word, whether or not it also points out examples, we call it *intensional*.

(def-intensional-definition)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-intensional definition
```
:::
::::

For example, our definition of "intensional definition" is itself intensional:
- If a definition is intensional $\rightarrow$ then its definiens consists of a rule or set of requirements which are necessary and sufficient to be in the category labeled by the definiendum *(necessary)*.
- If a definition's definiens consists of a rule or set of requirements which are necessary and sufficient to be in the category labeled by the definiendum $\rightarrow$ then it is intensional *(sufficient)*.

Since the list in every {term}`extensional definition` states the necessary and sufficient rule "is one of the things in this list", all extensional definitions are also {term}`intensional <intensional definition>`[^extensional-vs-intensional].

[^extensional-vs-intensional]: Common usage does not settle how {term}`extensional <extensional definition>` and {term}`intensional <intensional definition>` definitions relate. Wikipedia's [article](https://en.wikipedia.org/wiki/Extensional_and_intensional_definitions) says

    - that an intensional definition gives meaning "by specifying necessary and sufficient conditions for when the term should be used",
    
    - that an extensional definition gives meaning "by specifying every object that falls under the definition of the term in question", and
    
    - that they are two distinct approaches.
    
    Any two of these claims can hold together, but not all three: the list "$a$, $b$, $c$" states the condition "$x$ is $a$, $b$ or $c$", which is necessary and sufficient, so a list is also an intensional definition. Logic textbooks keep the two apart by asking an intensional definition for attributes instead of conditions. For Hurley, an intensional definition "assigns a meaning to a word by indicating the qualities or attributes that the word connotes" [@hurley-concise-introduction-to-logic, p. 104], and for Copi, Cohen and McMahon, "the set of attributes shared by all and only those objects to which a general term refers is called the intension (or connotation) of that term" [@copi-introduction-to-logic, p. 91]. But being $a$, $b$ or $c$ is an attribute, shared by all and only $a$, $b$ and $c$, so the opposition still fails unless some attributes are ruled out, and neither book says which. Copi's "the set" also assumes that only one set of attributes fits, which the book's own next example disproves: "equilateral triangle" and "equiangular triangle" have different intensions and the same extension [@copi-introduction-to-logic, pp. 91–92]. The textbooks also disagree with Wikipedia about lists: for them an extensional definition may name only some of the members, and is complete when it names them all [@hurley-concise-introduction-to-logic, pp. 102–103].

    This book keeps the first two claims and drops the third, because necessary and sufficient definitions allow us to use a {term}`definiendum` as a shorthand for its corresponding {term}`definiens`, and substitute one for the other in mathematical proof. So an extensional definition here is an intensional definition whose condition is a list, and a list that leaves members out is only ostensive, as on Wikipedia, where an ostensive definition points to "one or more members of a set (but not necessarily all)".

## Dependencies between definitions {topics}`Definition; dependencies, Square root; of two`

An {term}`intensional definition`'s requirements are written in words, and many of those words need definitions of their own. For example, we may define $\sqrt 2$ as "the positive real number whose square is 2". To understand this {term}`definiens`, we must know what "positive", "real number" and "square" mean. To trust it, we need something more: a proof that exactly one positive real number has square 2. Without that proof, we have no reason to believe that "the positive real number whose square is 2" names one number.

In order to keep track of what depends on what, we draw a point, or *node*, for each definition and each proposition, and an arrow, or *edge*, from each node to every node which it depends on. We call the result a *dependency graph*.

(def-dependency-graph)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-dependency graph
```
:::
::::

Our dependency graphs have two kinds of nodes. A node which introduces a term, such as $\sqrt 2$, is a *definition node*.

(def-definition-node)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-definition node
```
:::
::::

A node which states a proposition, such as "exactly one positive real number has square 2", is a *theorem node*. The claim that something exists is a proposition like every other, so it gets a theorem node of its own.

(def-theorem-node)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-theorem node
```
:::
::::

A node can depend on another in two ways. It may use a term which the other introduces, in which case we draw a *definitional edge*.

(def-definitional-edge)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-definitional edge
```
:::
::::

It may also rely on a proposition which the other states, in which case we draw a *justificational edge*.

(def-justificational-edge)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-justificational edge
```
:::
::::

A theorem node needs justificational edges to the results which its proof uses. A definition can need them too. "The largest real number" is worded like a definition, but if $M$ were the largest real number, then $M + 1 \leq M$, and therefore $1 \leq 0$. Likewise, "the real number whose square is 4" describes both $2$ and $-2$, so if it named one number, both $2$ and $-2$ would be that number, and $2 = -2$. A description is only safe as a name once a theorem node says that exactly one object fits it [@sep-definitions].

Here is the dependency graph for our example:

```{mermaid}
flowchart TB
    history["the diagonal of a<br>square with side 1"]
    root["√2: the positive real<br>number whose square is 2"]
    exists(["Exactly one positive real<br>number has square 2"])
    real["real number"]
    field(["ℝ is a complete<br>ordered field (assumed)"])
    history o-. motivates .-o root
    root -.-> exists
    root --> real
    exists --> real
    exists -.-> field
    real -.-> field
    classDef aside fill:none,stroke:#928374,color:#928374
    class history aside
    linkStyle 0 stroke:#928374
```

*Rectangles are definition nodes, and rounded boxes are theorem nodes. A solid arrow is a definitional edge, and a dashed arrow is a justificational edge. The gray line is not an edge, but a conceptual link, explained below. For brevity, the graph leaves out the definitions of "positive" and "square".*

Not every relationship belongs in this graph. The number $\sqrt 2$ is famous from geometry, where Greek mathematicians discovered that the diagonal of a square with side 1 has a length which no fraction gives. That story explains why we care about $\sqrt 2$, but neither its definition nor the proof that it exists relies on geometry. We call such a relationship a *conceptual link*.

(def-conceptual-link)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-conceptual link
```
:::
::::

A conceptual link can run against the edges. The [Linear algebra](#page-linear-algebra) chapter proves the [Schur complement theorem](#theorem-schur-complement-identity) with the [Kalman filter](#page-kalman-filter) in mind, but nothing in the theorem's proof relies on filtering. It is the Kalman filter which depends on the linear algebra. If conceptual links were edges, these two relationships would form a loop.

## Well-founded graphs {topics}`Dependency graph; well-founded, Mathematical induction; on a well-founded graph`

Not every dependency graph makes sense. Suppose that we define "$n$ is even" to mean "$n + 2$ is even". The {term}`definiens` uses the very term which is being defined, so the node for "even" has an edge to itself. Following that edge, we learn that 4 is even exactly when 6 is, which holds exactly when 8 is, and so on, without ever finding out whether 4 is even[^revision-theory].

(def-circular-definition)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-circular definition
```
:::
::::

The same trouble arises from a longer loop, such as two definitions which each use the other, and even from a path which never returns but never stops[^endless-path]. In order to rule all of these out, we require the graph to be *well founded*[^well-founded].

[^revision-theory]: Some logicians do give a meaning to circular definitions, but the terms which they define cannot always be eliminated [@sep-definitions].

[^endless-path]: For example, if for each natural number $n$ we defined the word $w_n$ to mean "$w_{n+1}$", no word would appear twice along the way, and yet no word would ever receive a meaning.

[^well-founded]: Mathematicians usually say that a graph is well founded when every nonempty collection of its nodes has a member with no edge to a member of the collection. Such a graph has no endless path, and a weak form of the axiom of choice, called dependent choice, gives the converse.

(def-well-founded)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-well-founded
```
:::
::::

For a graph with finitely many nodes, like each one drawn in this book, being well founded amounts to having no *cycle*: no path which returns to the node where it started. The reason is that a path which takes more steps than there are nodes must visit some node twice. A graph with no cycle is called a *directed acyclic graph*, or DAG.

(def-directed-acyclic-graph)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-directed acyclic graph
```
:::
::::

The requirement applies to definitional and justificational edges together. Suppose that the proof that exactly one positive real number has square 2 began "consider $\sqrt 2$". The definitional edges would contain no cycle by themselves, and neither would the justificational edges. Nevertheless, the definition would be waiting on the theorem, and the theorem on the definition.

At the bottom of a well-founded graph are the things which we neither define by other terms nor prove. Some definitions are *primitive*: they explain a term in words which we trust the reader to understand, like the definition of "definition" at the top of this page, marked with a hammer.

(def-primitive)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-primitive
```
:::
::::

Some theorem nodes are *assumptions*, which assert a proposition without proving it.

(def-assumption)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-assumption
```
:::
::::

Why require all of this? A well-founded graph allows a kind of induction. Suppose that a property holds of a node whenever it holds of every node to which that node's edges point. Then the property holds of every node. For otherwise some node would lack it, that node would have an edge to another node which lacks it, that one to a third, and so on along a path which never ends.

Well-foundedness gives us much of what we want from a book of mathematics. No proof can argue in a circle. Following the edges of a theorem node downward, we eventually reach the assumptions on which it rests. The nodes of a finite graph can be listed so that each comes after all the nodes to which it points, which is an order in which a book can introduce them. And, provided that every definition is an abbreviation, every statement can be rewritten using only primitive terms. That proviso needs an argument, which [the next section](#section-math-definitions-as-abbreviations) gives.

(section-math-definitions-as-abbreviations)=
## Definitions as abbreviations {topics}`Definition; as an abbreviation`

Rewriting a statement means replacing each defined term in it by its {term}`definiens`. When a definition allows this in every sentence, we call it an *abbreviation*.

(def-abbreviation)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-abbreviation
```
:::
::::

Replacing words is only harmless if the definition passes two tests [@sep-definitions]. It must let us remove the new term from every sentence, and it must not let us prove something new about the old ones.

(def-eliminable)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-eliminable
```
:::
::::

(def-conservative)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-conservative
```
:::
::::

For example, {term}`subtraction`, $a - b := a + (-b)$, passes both: every $-$ between two terms can be rewritten away, and nothing about $+$ becomes provable which was not provable before. Our definition of $\sqrt 2$ passes too, once we have proved that exactly one number fits it: the sentence "$\sqrt 2 < 3/2$" says the same as "some positive real number $x$ with $x^2 = 2$ has $x < 3/2$".

### Objections to abbreviation {topics}`Abbreviation; objections`

Not everyone agrees that definitions are abbreviations. Whitehead and Russell wrote that the definitions of their *Principia Mathematica* were "strictly speaking, typographical conveniences" [@sep-definitions]. The Stanford Encyclopedia of Philosophy replies that this view is "not really tenable" even for the simplest definitions, and that a definition such as $Gx$ for "$x > 3$ and $x < 10$" is not a "mere abbreviation" at all. Since we intend to use our definitions as abbreviations, we should answer its objections.

The first objection is that, in a definition such as $a - b := a + (-b)$, the letters are genuine variables, which may be replaced by other expressions and bound by words such as "every" [@sep-definitions]. So the definition does not abbreviate one string of symbols. We agree, and we mean something broader by an abbreviation: whatever we substitute for $a$ and $b$, the resulting difference abbreviates the resulting sum. We only need care when the {term}`definiens` has a variable of its own. For example, let "$n$ is even" abbreviate "$n = 2k$ for some integer $k$". If we carelessly replace $n$ by $k$, then "$k$ is even" becomes "$k = 2k$ for some integer $k$", which is true because $0 = 2 \cdot 0$, whatever number our first $k$ was. So we first rename the variable of the definiens, and "$k$ is even" abbreviates "$k = 2m$ for some integer $m$". The renaming is mechanical, so the word "even" can still be removed mechanically.

The second objection is that, if definitions were abbreviations, the definiendum would have to be shorter than the definiens, "but no such requirement exists" [@sep-definitions]. We ask for no such thing. An abbreviation, in our sense, only lets one expression replace another. We usually make definitions in order to write less, but a definition which made its sentences longer could still be eliminable and conservative.

The third objection is that a definition has rules to follow, while an abbreviation has none. Consider defining $Gx$ to mean "$x > y$ and $x < 10$". The Encyclopedia calls this illegitimate, although "if it is viewed as a mere abbreviation, there is nothing illegitimate about it" [@sep-definitions]. The trouble is that $y$ appears in the definiens but not in the definiendum, so the definition holds for every number $y$. Taking $y = 0$, $G5$ means "$5 > 0$ and $5 < 10$", which is true. Taking $y = 7$, $G5$ means "$5 > 7$ and $5 < 10$", which is false. The definition proves a contradiction, so it is not conservative. We agree that such a definition must be ruled out, so our abbreviations have a rule of their own: every variable which is not bound inside a definiens appears in the definiendum. Here, we may write $G_y x$ instead, which keeps $y$ in sight.

The last objection is that many definitions do more than abbreviate: they "introduce meaningful items into our discourse" [@sep-definitions]. Whitehead and Russell themselves remark that their definition of cardinal number "contains an analysis of a common idea, and may therefore express a notable advance" [@sep-definitions]. This is true, and it is why choosing definitions is so much of the work of mathematics. But it does not conflict with abbreviation, which is a claim about logic. A new word can change how we think, while the two tests guarantee that it adds nothing to what we can prove.

### Recursive and conditional definitions {topics}`Definition; by recursion, Power; as a recursive definition, Division; by zero`

Two kinds of definition seem to fail the tests. The first kind defines a function on the natural numbers one value at a time.

(def-recursive-definition)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-recursive definition
```
:::
::::

For example, the {term}`power` $a^n$ is defined by $a^0 := 1$ and $a^{n + 1} := a^n \cdot a$. These equations use powers to define powers, and they give no way to rewrite $a^n$ when $n$ is a variable. The remedy is a proposition which the interface assumes: [recursion on the natural numbers](#interface-natural-numbers) says that exactly one function $f$ has $f(0) = 1$ and $f(n + 1) = f(n) \cdot a$ for every $n$. So we let $a^n$ abbreviate $f(n)$, and the two equations become theorems about it [@sep-definitions]. In the dependency graph, the node for powers has no edge to itself, only a justificational edge to recursion.

The second kind only applies some of the time.

(def-conditional-definition)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-conditional definition
```
:::
::::

For example, {term}`division` is defined by $a / b := a \cdot b^{-1}$ only when $b \neq 0$, so the definition gives no way to rewrite $1 / 0$. There are two remedies [@sep-definitions]. We may leave $1 / 0$ out of the language, or we may treat it as a "don't care" case and choose a value for it. The chapters of this book take the first remedy: they write $a / b$ only where $b \neq 0$ is known. One of the book's foundations takes the second and sets $1 / 0 = 0$, but since the chapters never ask what $1 / 0$ is, this choice does not affect them.

To sum up, we hold every definition which is not primitive to three rules. Its definiens uses neither the term being defined nor a term which depends on it. Every variable which is free in its definiens appears in its definiendum. And if it names an object, a theorem node says that exactly one object fits. In the classical logic of this book, a definition which follows these rules, within its condition if it has one, is an abbreviation which is eliminable and conservative [@sep-definitions]. By induction on the graph, every statement can then be rewritten using only primitive terms, however long the result may be.

## Theories and formalizations {topics}`Ordered pair; constructions, Natural number; constructions`

Which primitive terms are left at the bottom of the graph depends on how we choose to build. For example, consider ordered pairs. What we want from a pair is that $(a, b) = (c, d)$ exactly when $a = c$ and $b = d$. Kuratowski defined $(a, b)$ as the set $\{\{a\}, \{a, b\}\}$, and Wiener had earlier defined it as $\{\{\{a\}, \emptyset\}, \{\{b\}\}\}$. Both definitions give pairs the property which we want. Each also gives them properties which nobody asked for: $\{a\}$ is always an element of Kuratowski's pair, but it is an element of Wiener's only when $a = \{b\}$.

Rather than define an object by what it is made of, we prefer to define it by the properties which it must have.

(def-characterization)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-characterization
```
:::
::::

When we do make such an object out of things which we already have, we call that a *construction*.

(def-construction)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-construction
```
:::
::::

The theorems which follow from characterizations alone form an *abstract theory*.

(def-abstract-theory)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-abstract theory
```
:::
::::

Every construction needs material to build with, which is supplied by a *foundation*.

(def-foundation)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-foundation
```
:::
::::

A choice of constructions in one foundation which meets a theory's characterizations is a *formalization* of the theory.

(def-formalization)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-formalization
```
:::
::::

Every theorem of an abstract theory holds in each of its formalizations, because its proof uses only properties which each formalization has. The converse does not hold: "$\{a\}$ is an element of $(a, b)$" is true of Kuratowski's pairs, but it is not a theorem about pairs.

The same happens with numbers. The natural numbers are characterized by zero, successors and [recursion](#interface-natural-numbers). In [set theory](#page-set-theory), $2$ is constructed as $\{\emptyset, \{\emptyset\}\}$, so $1 \in 2$. The book's [other foundation](#page-type-theory) builds $2$ by applying a successor to zero twice, and there $1 \in 2$ is not even a sentence. A theorem which is proved from the characterization alone holds in both, while a proof which relied on $1 \in 2$ would only work in one.

## The interface {topics}`Set; as a primitive notion, Function; as a primitive notion`

This suggests a way to write a book of mathematics which does not care which foundation lies below it. Let the chapters use only abstract theories, and let each foundation supply formalizations. The dependency graph then splits in two, with the chapters above and a foundation below. The edges from the chapters reach down only as far as a list of terms and propositions, which we call the *interface*.

(def-interface)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-interface
```
:::
::::

Seen from above, the interface is where every path ends: its propositions are assumptions, and its terms are primitive or defined from primitive ones. Seen from below, a foundation gives each term a meaning and each assumption a proof. When more than one foundation can provide these, we call the interface *foundation-agnostic*.

(def-foundation-agnostic)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-foundation-agnostic
```
:::
::::

This is what makes the arrangement worthwhile. Take a theorem of a chapter, with its proof. Replace each term of the interface by the meaning which a foundation gives it, and each use of an assumption by the foundation's proof of it. The result is a proof in that foundation. So a theorem which is proved once, from the interface, is a theorem of every foundation which provides the interface.

Besides the words of logic, the interface of this book has two terms which it does not explain by means of others: *set* and *function*. The interface has nothing more basic for a definition of them to abbreviate, so it states facts about them instead, which the chapters assume. Such a list of statements is an *implicit definition*[^hilbert].

(def-implicit-definition)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-implicit definition
```
:::
::::

[^hilbert]: Hilbert introduced *point*, *line* and *lies on* this way in his 1899 *Foundations of Geometry*, and wrote to Frege that "the basic elements can be thought of in any way one likes" [@sep-frege-hilbert].

The interface treats numbers in the same spirit. It says that $\mathbb R$ is a {term}`complete ordered field`, and never what the elements of $\mathbb R$ are.

## How the book is built {topics}`Interface; of this book, Foundation; of this book`

- **The chapters**, on [Real analysis](#page-real-analysis), [Linear algebra](#page-linear-algebra), [Measure and integration](#page-measure-and-integration), [Probabilities](#page-probabilities) and the [Kalman filter](#page-kalman-filter), make stipulative, intensional definitions, each shown in a box with the dictionary icon. They prove their theorems from these definitions and the interface. Where a page mentions a result without proving it, it cites a textbook, and no proof relies on that result.
- **The [interface](#page-foundations)** lists the terms and assumptions which the chapters may use. A fact belongs there only when the two foundations prove it in different ways; one which follows from the others by the same proof over both is proved once, in a chapter.
- **The two foundations** are optional. Each constructs the interface's objects and proves each of its assumptions.

The chapters with theorems each draw their part of the dependency graph, with a solid arrow to a definition which a node uses and a dashed arrow to a result which a proof uses. In those drawings, an arrow to an assumption which provides an object, such as $\mathbb R$, is also solid.

So you can read the chapters taking the interface on trust, and read a foundation only to see what lies at the bottom of the graph. This is the puzzle which I find so satisfying: each piece has a definite shape, no piece rests on itself, and the bottom layer can be swapped for another without disturbing what we built on top of it.
