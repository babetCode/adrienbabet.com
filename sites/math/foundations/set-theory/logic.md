---
title: "Logic and equality"
subtitle: Formulas, the rules of classical logic, and equality defined from membership
label: page-set-theory-logic-and-equality
# subject: Set theory
description: "The language and logic of ZFC: formulas built from membership with not, and and there exists, the rules of classical first-order logic, and equality defined from membership. It proves the interface's items Classical logic, Equality and Excluded middle."
---

ZFC is written in first-order logic, with sets as its only objects and membership as its only relation. This page gives the formulas of ZFC, the rules of classical logic that its proofs follow, and equality, which ZFC defines from membership. It proves three items of the [interface](#page-foundations): [Classical logic](#interface-classical-logic), [Equality](#interface-equality) and [Excluded middle](#interface-excluded-middle).

## Formulas

Every statement of ZFC is a formula built from $x \in y$ with three symbols: $\lnot$ (not), $\land$ (and) and $\exists$ (there exists).

(set-theory-def-formula)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-formula in zfc
```
:::
::::

(set-theory-def-set)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-set in zfc
```
:::
::::

We write $\varphi(x)$ for a formula in which the variable $x$ may occur outside the scope of a quantifier $\exists x$, and $\varphi(y)$ for the same formula with $y$ in place of each such $x$. These pages read a formula $\varphi(x)$ as a property of $x$, and its other variables stand for given sets, the parameters of the property.

The other connectives and $\forall$ abbreviate formulas built from $\lnot$, $\land$ and $\exists$.

(set-theory-def-disjunction)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-disjunction in zfc
```
:::
::::

(set-theory-def-implication)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-implication in zfc
```
:::
::::

(set-theory-def-biconditional)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-biconditional in zfc
```
:::
::::

(set-theory-def-universal-quantifier)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-universal quantifier in zfc
```
:::
::::

We also write $x \notin y$ for $\lnot(x \in y)$, and $\exists x \in A\,\varphi$ and $\forall x \in A\,\varphi$ for $\exists x\,(x \in A \land \varphi)$ and $\forall x\,(x \in A \to \varphi)$. One more abbreviation compares the elements of two sets.

(set-theory-def-subset)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-subset in zfc
```
:::
::::

## The rules of logic

A proof in ZFC starts from axioms and assumptions and takes steps by the rules below. The rules are those of classical logic: a formula that comes out true whether each of its parts is true or false is provable, whether or not anyone can say which of its parts are true.

(set-theory-def-tautology)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-tautology in zfc
```
:::
::::

For every formula $p$, the formulas $\lnot\lnot p \to p$ and $\lnot(p \land \lnot p)$ are tautologies: whichever truth value $p$ has, each of them is true.

(set-theory-axiom-classical-logic)=
:::{prf:axiom} Rules of classical first-order logic {topics}`Classical logic; in ZFC`
:enumerated: false

1. Every {term}`tautology <Tautology in ZFC>` is provable.
2. Modus ponens: from $p$ and $p \to q$, infer $q$ ({term}`implication <Implication in ZFC>`).
3. From $\varphi(y)$, infer $\exists x\,\varphi(x)$.
4. If $\psi$ follows from the assumption $\varphi(y)$, for a variable $y$ that neither $\psi$ nor the other assumptions mention, then $\psi$ follows from $\exists x\,\varphi(x)$.
:::

Since $\forall x\,\varphi$ abbreviates $\lnot\exists x\,\lnot\varphi$, rules 3 and 4 give the familiar rules for $\forall$: from $\forall x\,\varphi(x)$ infer $\varphi(y)$ for every variable $y$, and if $\varphi(y)$ is proved for a variable $y$ that no assumption mentions, infer $\forall x\,\varphi(x)$. The logic also lets us prove that some set exists, before an axiom of ZFC says anything about sets.

(set-theory-lemma-some-set-exists)=
::::{prf:lemma} Some set exists
:enumerated: false

$\exists x\,(x = x)$ ({term}`equality <Equality in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By the definition of {term}`equality <Equality in ZFC>`, $x = x$ is $\forall z\,(z \in x \leftrightarrow z \in x)$. The formula $z \in x \leftrightarrow z \in x$ is a {term}`tautology <Tautology in ZFC>`, so it is provable by the [rules of logic](#set-theory-axiom-classical-logic), and since no assumption mentions $z$, the rule for $\forall$ gives $x = x$. Rule 3 then gives $\exists x\,(x = x)$.
:::
::::

## Equality

ZFC has no symbol for equality. It defines two sets to be equal when they have the same elements, and it adds one axiom so that equal sets also belong to the same sets.

(set-theory-def-equality)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-equality in zfc
```
:::
::::

We write $x \neq y$ for $\lnot(x = y)$. Equality also says when exactly one set has a property.

(set-theory-def-unique-existence)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-unique existence in zfc
```
:::
::::

(set-theory-axiom-extensionality)=
:::{prf:axiom} Extensionality {topics}`Axiom of extensionality`
:enumerated: false

For all sets $x$, $y$ and $z$: if $x = y$ and $x \in z$, then $y \in z$ ({term}`equality <Equality in ZFC>`).
:::

Many books instead take $=$ as a symbol of the logic, with the laws below as rules, and state Extensionality as the converse: sets with the same elements are equal. The two presentations prove the same theorems. Here, sets with the same elements are equal by the definition of $=$, and the Extensionality axiom gives the laws of equality.

(set-theory-theorem-equality-laws)=
::::{prf:theorem} Equality laws in ZFC {topics}`Equality; in ZFC`
:enumerated: false

For all sets $x$, $y$ and $z$ ({term}`equality <Equality in ZFC>`):

1. $x = x$;
2. if $x = y$, then $y = x$;
3. if $x = y$ and $y = z$, then $x = z$;
4. for every {term}`formula <Formula in ZFC>` $\varphi(x)$, if $x = y$ and $\varphi(x)$, then $\varphi(y)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Parts 1 to 3.* By the definition of {term}`equality <Equality in ZFC>`, each part says something about the formulas $w \in x \leftrightarrow w \in y$ for every $w$: that $w \in x \leftrightarrow w \in x$; that $w \in x \leftrightarrow w \in y$ implies $w \in y \leftrightarrow w \in x$; and that $w \in x \leftrightarrow w \in y$ and $w \in y \leftrightarrow w \in z$ imply $w \in x \leftrightarrow w \in z$. Each of these is a {term}`tautology <Tautology in ZFC>`, so the [rules of logic](#set-theory-axiom-classical-logic) prove it, and the rules for $\forall$ prove it for every $w$.

*Part 4.* We prove, for every formula $\varphi$, that $x = y$ implies $\varphi(x) \leftrightarrow \varphi(y)$. The proof goes by the way $\varphi$ is built: we show it for the formulas $u \in v$, and then show that it carries over from $\varphi$ and $\psi$ to $\lnot\varphi$, $\varphi \land \psi$ and $\exists w\,\varphi$. This gives a proof in ZFC for each formula $\varphi$, though not one proof for all formulas at once, since ZFC cannot talk about its own formulas.

- *$w \in x$, for a variable $w$ other than $x$.* The definition of $x = y$ gives $w \in x \leftrightarrow w \in y$.
- *$x \in w$, for $w$ other than $x$.* [Extensionality](#set-theory-axiom-extensionality) gives $x \in w \to y \in w$. Part 2 gives $y = x$, and Extensionality with $y$ and $x$ exchanged gives $y \in w \to x \in w$.
- *$x \in x$.* If $x \in x$, then $y \in x$ by Extensionality with $w := x$, and then $y \in y$ by the definition of $x = y$, applied to the element $y$. The converse is the same argument with $x$ and $y$ exchanged, using $y = x$.
- *A formula that doesn't mention $x$* is the same with $y$ in place of $x$, and $\varphi \leftrightarrow \varphi$ is a tautology.
- *$\lnot\varphi$ and $\varphi \land \psi$.* If $\varphi(x) \leftrightarrow \varphi(y)$ and $\psi(x) \leftrightarrow \psi(y)$, then $\lnot\varphi(x) \leftrightarrow \lnot\varphi(y)$ and $(\varphi(x) \land \psi(x)) \leftrightarrow (\varphi(y) \land \psi(y))$, by tautologies.
- *$\exists w\,\varphi$.* If $w$ is $x$, the formula doesn't mention $x$ outside the quantifier, and the case above applies. Otherwise, renaming the bound variable $w$ when it is $y$, assume $\exists w\,\varphi(x)$. Rule 4 of the rules of logic lets us assume $\varphi(x)$ for $w$, and the step for $\varphi$ gives $\varphi(y)$ for $w$, so $\exists w\,\varphi(y)$ by rule 3. The converse is the same.
:::
::::

Every later proof rewrites with equations by the Equality laws in ZFC, as when it replaces a set by an equal one inside a formula, and its node in the diagram points to them.

## Excluded middle

(set-theory-theorem-excluded-middle)=
::::{prf:theorem} Excluded middle in ZFC {topics}`Excluded middle; in ZFC`
:enumerated: false

For every {term}`formula <Formula in ZFC>` $p$, $p \lor \lnot p$ ({term}`disjunction <Disjunction in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

The formula $p \lor \lnot p$ abbreviates $\lnot(\lnot p \land \lnot\lnot p)$, which is true whether $p$ is true or false. So it is a {term}`tautology <Tautology in ZFC>`, and the [rules of logic](#set-theory-axiom-classical-logic) prove it.
:::
::::

In the type-theory foundation, excluded middle is a theorem that Lean derives from the axiom of choice ([excluded middle in Lean](#type-theory-theorem-excluded-middle)), because Lean's own logic is constructive. In ZFC, the logic is classical from the start, and excluded middle needs no axiom of set theory.
