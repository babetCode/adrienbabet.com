---
title: Math
label: page-math
subtitle: "Proofs built on one short interface"
# subject: "Mathematics"
description: "A book of proofs, organized around a short interface of definitions and facts about logic, sets, functions, numbers and finite sums. The chapters on linear algebra, calculus, probabilities and the Kalman filter rest on the interface alone, and two optional foundations, set theory and type theory, prove it."
---

Proofs have long been my favorite type of writing. In high school, I would regularly spend hours on the [AoPS TeXeR](https://artofproblemsolving.com/texer), drafting proofs for my homework problems. It was often a [type 2](https://www.rei.com/blog/climb/fun-scale#:~:text=Type%202%20fun%20is%20miserable%20while%20it%E2%80%99s%20happening%2C%20but%20fun%20in%20retrospect.) experience, but something about the rigor was satisfying. It was like building a puzzle where the pieces were made of language.

Ordinary language does not fit together like a puzzle. Words are colloquially used with vague meanings, and interpreted differently by each person in each context. To extend the puzzle piece analogy: some of the pieces overlap, some have gaps, and others cause [dispute](https://en.wikipedia.org/wiki/List_of_English_words_with_disputed_usage) over whether they should have been in the puzzle box to begin with. At risk of stating the obvious: the solution to the vague, context dependent meaning of words is to define their meaning. However, not all methods of definition provide an adequate solution. For example, [dictionaries](https://plato.stanford.edu/archives/fall2023/entries/definitions/#DicDef) are designed for learning colloquial usage, and are therefore only somewhat helpful. So how should we create precise definitions

---
brainstorming

https://en.wikipedia.org/wiki/Extensional_and_intensional_definitions

In W. D. Ross's translation of the 350 BCE treatise *Metaphysics*, Aristotle writes "definition is the formula of the essence" [-@aristotle_metaphysics_ross]. However, there are many ways to describe a things essence.  Luckily, logicians have been working on this

and the language was precisely {term}`defined <definition>`. Because of this, it is a good outlet for my urge to try and make a well-founded model of the (likely not so well-founded) world.

:::{admonition}
:class: dictionary
![](#term-well-founded)
:::

The book is organized around an [interface](#page-foundations): a short list of definitions and facts about logic, sets, functions, numbers and finite sums. The chapters on [Linear algebra](#page-linear-algebra), [Calculus](#page-calculus), [Probabilities](#page-probabilities) and the [Kalman filter](#page-kalman-filter) rest on the interface alone, so they read the same whichever foundation proves it. The two foundations are optional, for readers who want to see everything built from the ground up: [Set theory](#page-set-theory) builds the interface from the axioms of ZFC, and [Type theory](#page-type-theory) builds it from the kernel of the Lean proof assistant and its library, Mathlib.
