---
title: "Logic and equality"
---

ZFC is written in first-order logic, with sets as its only objects and membership as its only relation. This page gives the formulas of ZFC, the rules of classical logic that its proofs follow, and equality, which ZFC defines from membership. It proves three items of the [interface](../../foundations.md): [Classical logic](#if-logic), [Equality](#if-eq) and [Excluded middle](#if-em).

## Formulas

Every statement of ZFC is a formula built from $x \in y$ with three symbols: $\lnot$ (not), $\land$ (and) and $\exists$ (there exists). The other connectives and $\forall$ abbreviate formulas built from these three.

(st-def-logic)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-formula in zfc
```
:::
::::

(st-def-connectives)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-logical connectives in zfc
```
:::
::::

## The rules of logic

A proof in ZFC starts from axioms and assumptions and takes steps by the rules below. The rules are those of classical logic: a formula that is true under every assignment of true or false to its parts is provable, whether or not anyone can say which assignment is the actual one.

(st-ax-logic)=
:::{prf:axiom} Rules of classical first-order logic
:enumerated: false

1. Every tautology is provable. A tautology is a formula that comes out true for every assignment of true and false to the formulas it is built from with $\lnot$ and $\land$, when $\lnot$ is read as *not* and $\land$ as *and*. For example, $\lnot\lnot p \to p$ and $\lnot(p \land \lnot p)$ are tautologies for every formula $p$.
2. Modus ponens: from $p$ and $p \to q$, infer $q$.
3. From $\varphi(y)$, infer $\exists x\,\varphi(x)$.
4. If $\psi$ follows from the assumption $\varphi(y)$, for a variable $y$ that neither $\psi$ nor the other assumptions mention, then $\psi$ follows from $\exists x\,\varphi(x)$.
:::

Since $\forall x\,\varphi$ abbreviates $\lnot\exists x\,\lnot\varphi$, rules 3 and 4 give the familiar rules for $\forall$: from $\forall x\,\varphi(x)$ infer $\varphi(y)$ for every variable $y$, and if $\varphi(y)$ is proved for a variable $y$ that no assumption mentions, infer $\forall x\,\varphi(x)$. The logic also lets us prove that some set exists, before any axiom of ZFC says anything about sets.

(st-lem-some)=
::::{prf:lemma} Some set exists
:enumerated: false

$\exists x\,(x = x)$ ({term}`equality <Equality in ZFC>`).

:::{prf:proof}
:enumerated: false
:class: dropdown

By the definition of equality, $x = x$ is $\forall z\,(z \in x \leftrightarrow z \in x)$. The formula $z \in x \leftrightarrow z \in x$ is a tautology, so it is provable by the [rules of logic](#st-ax-logic), and since no assumption mentions $z$, the rule for $\forall$ gives $x = x$. Rule 3 then gives $\exists x\,(x = x)$.
:::
::::

## Equality

ZFC has no symbol for equality. It defines two sets to be equal when they have the same elements, and it adds one axiom so that equal sets also belong to the same sets.

(st-def-eq)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-equality in zfc
```
:::
::::

(st-ax-ext)=
:::{prf:axiom} Extensionality
:enumerated: false

For all sets $x$, $y$ and $z$: if $x = y$ and $x \in z$, then $y \in z$.
:::

Many books instead take $=$ as a symbol of the logic, with the laws below as rules, and state Extensionality as the converse: sets with the same elements are equal. The two presentations prove the same theorems. Here, sets with the same elements are equal by the definition of $=$, and the Extensionality axiom gives the laws of equality.

(st-thm-eq)=
::::{prf:theorem} Equality laws in ZFC
:enumerated: false

For all sets $x$, $y$ and $z$ ({term}`equality <Equality in ZFC>`):

1. $x = x$;
2. if $x = y$, then $y = x$;
3. if $x = y$ and $y = z$, then $x = z$;
4. for every property $\varphi$ ({term}`formula <Formula in ZFC>`), if $x = y$ and $\varphi(x)$, then $\varphi(y)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Parts 1 to 3.* By the definition of equality, each part says something about the formulas $w \in x \leftrightarrow w \in y$ for every $w$: that $w \in x \leftrightarrow w \in x$; that $w \in x \leftrightarrow w \in y$ implies $w \in y \leftrightarrow w \in x$; and that $w \in x \leftrightarrow w \in y$ and $w \in y \leftrightarrow w \in z$ imply $w \in x \leftrightarrow w \in z$. Each of these is a tautology, so the [rules of logic](#st-ax-logic) prove it, and the rules for $\forall$ prove it for every $w$.

*Part 4.* We prove, for every formula $\varphi$, that $x = y$ implies $\varphi(x) \leftrightarrow \varphi(y)$, where $\varphi(y)$ is $\varphi(x)$ with $y$ in place of $x$ wherever $x$ is not bound by a quantifier. The proof goes by the way $\varphi$ is built: we show it for the formulas $u \in v$, and then show that it carries over from $\varphi$ and $\psi$ to $\lnot\varphi$, $\varphi \land \psi$ and $\exists w\,\varphi$. This gives a proof in ZFC for each formula $\varphi$, though not one proof for all formulas at once, since ZFC cannot talk about its own formulas.

- *$w \in x$, for a variable $w$ other than $x$.* The definition of $x = y$ gives $w \in x \leftrightarrow w \in y$.
- *$x \in w$, for $w$ other than $x$.* [Extensionality](#st-ax-ext) gives $x \in w \to y \in w$. Part 2 gives $y = x$, and Extensionality with $y$ and $x$ exchanged gives $y \in w \to x \in w$.
- *$x \in x$.* If $x \in x$, then $y \in x$ by Extensionality with $w := x$, and then $y \in y$ by the definition of $x = y$, applied to the element $y$. The converse is the same argument with $x$ and $y$ exchanged, using $y = x$.
- *A formula that doesn't mention $x$* is the same with $y$ in place of $x$, and $\varphi \leftrightarrow \varphi$ is a tautology.
- *$\lnot\varphi$ and $\varphi \land \psi$.* If $\varphi(x) \leftrightarrow \varphi(y)$ and $\psi(x) \leftrightarrow \psi(y)$, then $\lnot\varphi(x) \leftrightarrow \lnot\varphi(y)$ and $(\varphi(x) \land \psi(x)) \leftrightarrow (\varphi(y) \land \psi(y))$, by tautologies.
- *$\exists w\,\varphi$.* If $w$ is $x$, the formula doesn't mention $x$ outside the quantifier, and the case above applies. Otherwise, renaming the bound variable $w$ when it is $y$, assume $\exists w\,\varphi(x)$. Rule 4 of the rules of logic lets us assume $\varphi(x)$ for $w$, and the step for $\varphi$ gives $\varphi(y)$ for $w$, so $\exists w\,\varphi(y)$ by rule 3. The converse is the same.
:::
::::

Every later proof rewrites with equations by the Equality laws in ZFC, as when it replaces a set by an equal one inside a formula, and its node in the diagram points to them.

## Excluded middle

(st-thm-em)=
::::{prf:theorem} Excluded middle in ZFC
:enumerated: false

For every formula $p$, $p \lor \lnot p$ ({term}`logical connectives in ZFC`).

:::{prf:proof}
:enumerated: false
:class: dropdown

The formula $p \lor \lnot p$ abbreviates $\lnot(\lnot p \land \lnot\lnot p)$, which is true whether $p$ is true or false. So it is a tautology, and the [rules of logic](#st-ax-logic) prove it.
:::
::::

In the type-theory foundation, excluded middle is a theorem that Lean derives from the axiom of choice ([Classical.em](#thm-em)), because Lean's own logic is constructive. In ZFC, the logic is classical from the start, and excluded middle needs no axiom of set theory.
