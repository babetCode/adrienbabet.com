---
title: Reals
---

:::{figure}
:label: fig-reals-dag
:class: col-page-right

```{anywidget} ../../static/widgets/mermaid/mermaid.mjs
:css: ../../static/widgets/mermaid/mermaid.css
{ "src": "/data/math/reals.mmd", "label": "Dependency graph building the real numbers as Mathlib does, as Cauchy sequences of rationals up to equivalence, from the Lean kernel's universes, dependent function types, inductive types, definitional equality and quotients, with three axioms" }
```

Building $\mathbb R$ as Mathlib does. Mathlib defines `Real` as a structure around the Cauchy completion of $\mathbb Q$: Cauchy sequences of rationals, where two sequences are identified when their difference tends to zero. It makes `Real` a field, a linear order, a strict ordered ring, an Archimedean floor ring and a conditionally complete linear order, in which every nonempty set with an upper bound has a least upper bound. That completeness is what $\mathbb Q$ lacks. The sequences need $\mathbb Q$ as an ordered field with an absolute value, so the construction of $\mathbb Q$, from the natural numbers and the integers up, is part of this diagram. All of it is built from what the Lean kernel provides: universes (`Sort u`), dependent function types, inductive types, definitional equality ($\equiv$) and quotient types (`Quot`). Each inductive type's node includes its recursor, which the kernel generates along with the type. The recursor is what makes definition by recursion and proof by induction possible. Unlike $\mathbb Z$ and $\mathbb Q$, $\mathbb R$ needs axioms, and it uses exactly three. `Quot.sound` makes related elements of a quotient equal, which every law on $\mathbb R$ needs. It also proves function extensionality. `propext` makes equivalent propositions equal, which lets the order on Cauchy sequences pass to $\mathbb R$. `Classical.choice` gives the law of excluded middle. It also decides whether a sequence tends to zero, for the inverse, decides the order, for `LinearOrder`, and picks floors, for $\lfloor x\rfloor$, and least upper bounds, for `sSup`. Each node is a definition, lemma, theorem or axiom as Mathlib or Lean's core library states it, and each arrow points from a node to something it depends on: solid arrows go to the {term}`definitions <definition>` that its statement, its definition or its proof uses, and dashed arrows go to the lemmas, theorems and axioms that its proof uses. A generic Mathlib lemma that a proof uses at $\mathbb Q$, $\mathbb Z$ or $\mathbb R$, such as `half_pos`, has no node of its own: the arrow goes to the theorems that prove that type's class laws, from which Mathlib derives it. Drag to pan, pinch or hold Ctrl/⌘ and scroll to zoom, and press Fit to see the whole graph again.
:::

This chapter turns the diagram into prose, from the bottom up. Each section below is one of the diagram's layers, starting with the kernel and ending with the instances that make `Real` a field, a linear order, a strict ordered ring and a conditionally complete linear order. Every definition is shown in a box with the dictionary icon, and every lemma and theorem is stated with its proof folded underneath: select **Proof** to open it. A proof uses exactly the results that its node in the diagram points to with dashed arrows. The sections follow the diagram's layers from the bottom: after Lean's core library come Mathlib's classes, then its instances on $\mathbb N$, $\mathbb Z$ and $\mathbb Q$, the Cauchy sequences, $\mathbb R$, the instances on $\mathbb R$, and finally its completeness. The proofs in the Mathlib sections follow Mathlib's own, and name the Mathlib lemmas they use in `code font`.

## Primitives: the Lean kernel

Lean checks every definition and proof with a small program, its kernel. Everything in this chapter is built from five things the kernel provides. They are accepted without definition, so they have no definition boxes and no proofs.

**Universes, `Sort u`.** Every type is itself an element of a type, and the types of types are the universes `Sort 0`, `Sort 1`, `Sort 2`, …. `Sort 0` is written `Prop`, and its elements are *propositions*. The elements of a proposition are its proofs, and the kernel treats every two proofs of the same proposition as definitionally equal (proof irrelevance, below), so a proposition records only whether it holds. `Sort (u + 1)` is written `Type u`, and `Type 0` is written `Type`. The natural numbers, integers, rationals and reals are all elements of `Type`.

**Dependent function types, `(x : α) → β x`.** For a type $\alpha$ and a type $\beta\,x$ for every $x : \alpha$, an element $f$ of `(x : α) → β x` gives an element $f\,a : \beta\,a$ for every $a : \alpha$. When $\beta$ does not depend on $x$, this is the ordinary function type $\alpha \to \beta$. Functions are written `fun x ↦ t`, or $x \mapsto t$ in this chapter, and $f\,a$ applies $f$ to $a$. When every $\beta\,x$ is a proposition, `(x : α) → β x` is the proposition $\forall x : \alpha,\ \beta\,x$, and a proof of it is a function that turns every $a$ into a proof of $\beta\,a$. In the same way, an implication $p \to q$ between propositions is the type of functions from proofs of $p$ to proofs of $q$.

**Inductive types.** A declaration `inductive T` lists the *constructors* of $T$, the ways to build an element of $T$, and the kernel generates the *recursor* `T.rec`. The recursor defines a function out of $T$ by saying what it does on each constructor, and it comes with computation rules that say how such a function evaluates on a constructor. When the recursor's values are proofs, it is a principle of proof by induction. A *structure* is an inductive type with a single constructor: the constructor's arguments are the structure's *fields*, $x.\mathrm{f}$ is the field $\mathrm{f}$ of $x$, and `⟨a, b, …⟩` is the element with fields $a, b, \ldots$. A *class* is a structure whose elements, called *instances*, Lean finds by itself when they are needed: declaring an instance of `CommRing ℚ` is how $\mathbb Q$ becomes a commutative ring.

**Definitional equality, $\equiv$.** Two terms are definitionally equal when the kernel can turn one into the other by unfolding definitions, by applying a `fun` to its argument, by a recursor's computation rules, by the $\eta$ rules ($f \equiv (x \mapsto f\,x)$ for a function, and $x \equiv$ `⟨x.f, …⟩` for a structure), and by proof irrelevance. Definitionally equal terms are interchangeable everywhere: a proof of $P\,a$ is a proof of $P\,b$ when $a \equiv b$. In the definitions below, `:=` means "is defined to be", and `:⇔` defines a proposition.

**Quotients, `Quot`.** For every type $\alpha$ and every relation $r : \alpha \to \alpha \to \mathrm{Prop}$, the kernel provides a type `Quot r` and a function `Quot.mk r : α → Quot r`, together with two principles:

- `Quot.lift f h : Quot r → β` is a function on `Quot r` for every function $f : \alpha \to \beta$ and every proof $h$ that $r\,a\,b$ implies $f\,a = f\,b$ for all $a, b$. (Equality, $=$, is an inductive type, defined in the next section.)
- `Quot.ind` says that a property of the elements of `Quot r` that holds of `Quot.mk r a` for every $a : \alpha$ holds of every element.

The computation rule `Quot.lift f h (Quot.mk r a) ≡ f a` says how a lifted function evaluates. Nothing here says when `Quot.mk r a = Quot.mk r b`. The axiom [Quot.sound](#ax-sound), in the section on quotients below, adds that.

## Logic and core types (Lean core)

Lean's core library defines equality, the logical connectives and the Booleans as inductive types. A proof of a conjunction, say, is then an element built by the conjunction's constructor, and the recursors give the usual rules of logic.

(def-eq)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-equality)
:::
::::

Every rule for equality follows from its recursor.

(lem-eq)=
::::{prf:lemma} Equality laws
:enumerated: false

For all types $\alpha$ and $\beta$, all $a, b, c : \alpha$, every function $f : \alpha \to \beta$ and every type $P\,x$ for each $x : \alpha$:

1. if $a = b$, then $b = a$;
2. if $a = b$ and $b = c$, then $a = c$;
3. if $a = b$, then $f\,a = f\,b$;
4. if $a = b$, then every element of $P\,a$ gives an element of $P\,b$. In particular, when $P\,a$ is a proposition, $P\,a$ implies $P\,b$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Part 4 is the recursor `Eq.rec` of {term}`equality <Equality>`, applied with $C := P$. The other parts are part 4 for well-chosen $P$. For part 3, take $P\,x := (f\,a = f\,x)$: the element `Eq.refl (f a)` of $P\,a$ gives an element of $P\,b$, which is a proof of $f\,a = f\,b$. For part 1, take $P\,x := (x = a)$: `Eq.refl a` is a proof of $P\,a$, so we get $P\,b$, which is $b = a$. For part 2, take $P\,x := (a = x)$: the given proof of $a = b$ is a proof of $P\,b$, and $b = c$ turns it into a proof of $P\,c$, which is $a = c$.
:::
::::

(def-true)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-true)
:::
::::

(def-false)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-false)
:::
::::

(def-not)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-negation)
:::
::::

(def-and)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-conjunction)
:::
::::

(def-or)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-disjunction)
:::
::::

(def-iff)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-logical equivalence
```
:::
::::

(def-exists)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-existential quantifier
```
:::
::::

(def-acc)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-accessibility)
:::
::::

(def-subtype)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-subtype)
:::
::::

Propositions record whether something holds, but a program cannot branch on a proof. The Booleans are the data that a program branches on, and a decidable proposition is one that comes with a Boolean answering it.

(def-bool)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-boolean)
:::
::::

(def-band)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-boolean and
```
:::
::::

(def-reflects)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-boolean reflection
```
:::
::::

(def-decidable)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-decidable proposition
```
:::
::::

(def-istrue)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-decision from a proof
```
:::
::::

(def-ite)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-if-then-else)
:::
::::

(lem-ite)=
::::{prf:lemma} dite_eq_left, dite_eq_right, ite_eq_left, ite_eq_right
:enumerated: false

For every {term}`decidable proposition <Decidable proposition>` $c$ and all $t : c \to \alpha$ and $e : \lnot c \to \alpha$: for every proof $h$ of $c$, `dite c t e` $= t\,h$ (`dite_eq_left`), and for every proof $h$ of $\lnot c$, `dite c t e` $= e\,h$ (`dite_eq_right`). For all $a, b : \alpha$, $c$ implies (`if c then a else b`) $= a$ (`ite_eq_left`), and $\lnot c$ implies (`if c then a else b`) $= b$ (`ite_eq_right`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Lean proves each equation by cases on the instance of {term}`Decidable <Decidable proposition>` $c$, which is `⟨d, r⟩` for a {term}`Boolean` $d$ and a proof $r$ of `Bool.Reflects d c`. By the definition of {term}`if-then-else <If-then-else>`, `dite c t e` is then `Bool.rec` on $d$, applied to $r$. We split on $d$, by `Bool.rec`.

If $d$ is `true`, then $r$ is a proof of $c$, and `dite c t e` $\equiv t\,r$ by the computation rule of `Bool.rec`. For a proof $h$ of $c$, $t\,r \equiv t\,h$, because $r$ and $h$ are proofs of the same proposition, so `dite c t e` $= t\,h$ by `Eq.refl`. For a proof $h$ of $\lnot c$ ({term}`negation <Negation>`), $h\,r$ is a proof of {term}`False`, and `False.rec` turns it into a proof of `dite c t e` $= e\,h$.

If $d$ is `false`, then $r$ is a proof of $\lnot c$, and `dite c t e` $\equiv e\,r$. The same two arguments, with $c$ and $\lnot c$ exchanged, give `dite c t e` $= e\,h$ for a proof $h$ of $\lnot c$, and the equation with $t\,h$ for a proof $h$ of $c$, since then $r\,h$ is a proof of `False`.

The equations for `if c then a else b` are the case $t := (\_ \mapsto a)$ and $e := (\_ \mapsto b)$, because `if c then a else b` is defined as `dite c (fun _ ↦ a) (fun _ ↦ b)`. Each equation is a proof of an {term}`equality <Equality>`.
:::
::::

(def-ordering)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-ordering)
:::
::::

(def-cmple)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-comparison by less and equal
```
:::
::::

## Quotients and classical logic (Lean core)

The kernel's quotient `Quot r` works for every relation $r$. Lean core builds the quotient by an equivalence relation on top of it, and that is the form Mathlib uses for Cauchy sequences. This section also states the chapter's three axioms and the two classical tools they give: the law of excluded middle, and a way to pick an element whose existence has only been proved.

(def-setoid)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-setoid)
:::
::::

(def-quotient)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-quotient)
:::
::::

The kernel's computation rule says only how a lifted function acts on `Quot.mk r a`. It says nothing about when two elements of `Quot r` are equal. Two axioms fill that gap.

(ax-sound)=
:::{prf:axiom} Quot.sound
:enumerated: false

For every relation $r$ on a type $\alpha$ and all $a, b : \alpha$, if $r\,a\,b$, then `Quot.mk r a = Quot.mk r b`.
:::

The Quot.sound axiom above is what makes related elements equal in a quotient. Every law on $\mathbb R$ uses it, because two Cauchy sequences with the same limit give the same real number only through it. It also proves function extensionality, [funext](#thm-funext) below.

(ax-propext)=
:::{prf:axiom} propext
:enumerated: false

For all propositions $a$ and $b$, if $a \leftrightarrow b$, then $a = b$.
:::

The propext axiom lets us lift a function whose values are propositions to a quotient, as in the proof of Quotient.eq below. Later it lifts the order on Cauchy sequences to $\mathbb R$, in [the lemma that $<$ respects $\approx$](#lem-ltwd).

(lem-qeq)=
::::{prf:lemma} Quotient.eq
:enumerated: false

For every {term}`setoid <Setoid>` $s$ on a type $\alpha$ and all $a, b : \alpha$, `⟦a⟧ = ⟦b⟧` in the {term}`quotient <Quotient>` `Quotient s` if and only if $a \approx b$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Suppose first that $a \approx b$. By the definition of a {term}`quotient <Quotient>`, `⟦a⟧` is `Quot.mk s.r a` and `⟦b⟧` is `Quot.mk s.r b`, so [Quot.sound](#ax-sound) applied to the relation `s.r` of the {term}`setoid <Setoid>` gives `⟦a⟧ = ⟦b⟧`.

Now suppose that `⟦a⟧ = ⟦b⟧`. Define $f : \alpha \to \mathrm{Prop}$ by $f\,x = (a \approx x)$. To lift $f$ to `Quotient s`, we need $f\,x = f\,y$ whenever $x \approx y$. So let $x \approx y$. If $a \approx x$, then $a \approx y$ by transitivity. If $a \approx y$, then $y \approx x$ by symmetry, and $a \approx x$ by transitivity. Hence $(a \approx x) \leftrightarrow (a \approx y)$, and [propext](#ax-propext) turns that equivalence into the equality $f\,x = f\,y$.

Let $h$ be that proof, and let $F$ be `Quotient.lift f h`, which is `Quot.lift f h`. By the kernel's computation rule, `F ⟦x⟧` is definitionally equal to $f\,x$, that is, to the proposition $a \approx x$, for every $x : \alpha$. Applying $F$ to both sides of `⟦a⟧ = ⟦b⟧` gives $(a \approx a) = (a \approx b)$, by part 3 of the [equality laws](#lem-eq). The left side holds by reflexivity, so the right side holds too, by part 4 of the equality laws with $P$ the identity on propositions. That is, $a \approx b$.
:::
::::

Functions of two arguments, and functions from one quotient to another, are lifted in the same way.

(def-qmap)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-quotient lifts and maps
```

The proofs written `_` are where [Quot.sound](#ax-sound) comes in. For `Quotient.map`, the proof that $a \approx b$ implies `⟦f a⟧ = ⟦f b⟧` is Quot.sound applied to $f\,a \approx f\,b$, and `Quotient.map₂` is the same with two arguments. For `Quotient.lift₂`, the inner proof is $h$ with $a \approx a$ in the first argument. The outer proof says that $a_1 \approx b_1$ makes the inner lifts for $a_1$ and $b_1$ agree on every $q_2$, and it follows from $h$ by `Quot.ind` on $q_2$.
:::
::::

Two functions that agree at every argument are equal. Lean derives that from the quotient axiom.

(thm-funext)=
::::{prf:theorem} funext
:enumerated: false

For every type $\alpha$, every type $\beta\,x$ for each $x : \alpha$, and all $f, g : (x : \alpha) \to \beta\,x$: if $f\,x = g\,x$ for every $x : \alpha$, then $f = g$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $R$ be the relation on `(x : α) → β x` with $R\,\varphi\,\psi$ when $\varphi\,x = \psi\,x$ for every $x$, and let $Q$ be the kernel's quotient `Quot R`. For each $x : \alpha$, the function $\varphi \mapsto \varphi\,x$ respects $R$: a proof $\rho$ of $R\,\varphi\,\psi$ gives the proof $\rho\,x$ of $\varphi\,x = \psi\,x$. So we can define $\mathrm{app} : Q \to (x : \alpha) \to \beta\,x$ by

$$\mathrm{app}\,q := \bigl(x \mapsto \texttt{Quot.lift}\ (\varphi \mapsto \varphi\,x)\ (\rho \mapsto \rho\,x)\ q\bigr).$$

By the kernel's computation rule, $\mathrm{app}\,(\texttt{Quot.mk}\ R\ \varphi) \equiv (x \mapsto \varphi\,x)$, which is $\varphi$ by the $\eta$ rule.

Now suppose that $f\,x = g\,x$ for every $x$, that is, $R\,f\,g$. By [Quot.sound](#ax-sound), `Quot.mk R f = Quot.mk R g`. Applying app to both sides, part 3 of the [equality laws](#lem-eq) gives $\mathrm{app}\,(\texttt{Quot.mk}\ R\ f) = \mathrm{app}\,(\texttt{Quot.mk}\ R\ g)$, and the two sides are definitionally equal to $f$ and $g$. So $f = g$.
:::
::::

The third axiom picks an element of a type that is known to have one.

(def-nonempty)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-nonempty type
```
:::
::::

(ax-choice)=
:::{prf:axiom} Classical.choice
:enumerated: false

For every type $\alpha$, `Classical.choice : Nonempty α → α`.
:::

The Classical.choice axiom above turns a proof that $\alpha$ has an element, which carries no data, into an element of $\alpha$. The chapter uses it in two forms, both defined below. `Classical.choose` turns a proof of $\exists x, p\,x$ into a witness. It proves the law of excluded middle, together with [propext](#ax-propext) and [funext](#thm-funext), and it picks the floor of a real number and the least upper bound of a set of real numbers, for `⌊x⌋` and `sSup` on $\mathbb R$. Classical decidability decides propositions that no program can decide: whether a Cauchy sequence tends to zero, for the inverse on $\mathbb R$, and how two real numbers compare, for the linear order on $\mathbb R$.

(def-choose)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-classical choose
```

The proof that `{x // p x}` is a nonempty type comes from $h$ by the recursor of the {term}`existential quantifier <Existential quantifier>`, which may produce it because `Nonempty {x // p x}` is a proposition. The element itself comes from [Classical.choice](#ax-choice). Lean names the subtype element `Classical.indefiniteDescription p h`, and the floor function on $\mathbb R$, below, uses it under that name.
:::
::::

(thm-em)=
::::{prf:theorem} Classical.em
:enumerated: false

For every proposition $p$, $p \lor \lnot p$.

:::{prf:proof}
:enumerated: false
:class: dropdown

This is Diaconescu's argument, as Lean's core library gives it. Let

$$U\,x := (x = \mathtt{True} \lor p), \qquad V\,x := (x = \mathtt{False} \lor p),$$

for propositions $x$, using {term}`True`, {term}`False`, {term}`equality <Equality>` and {term}`disjunction <Disjunction>`. Both predicates hold somewhere ({term}`existential quantifier <Existential quantifier>`): `Or.inl (Eq.refl True)` proves $U\,\mathtt{True}$, and `Or.inl (Eq.refl False)` proves $V\,\mathtt{False}$. Let $u :=$ `Classical.choose` of the first and $v :=$ `Classical.choose` of the second ({term}`classical choose <Classical choose>`). `Classical.choose_spec` gives $U\,u$ and $V\,v$.

First, $u \ne v \lor p$, with {term}`negation <Negation>`. By cases on $U\,u$ and $V\,v$: if either is a proof of $p$, then $p$ holds. Otherwise $u = \mathtt{True}$ and $v = \mathtt{False}$. Then $u \ne v$: if $u = v$, then $\mathtt{True} = \mathtt{False}$ by parts 1 and 2 of the [equality laws](#lem-eq), and part 4 turns `True.intro` into a proof of `False`.

Second, $p \to u = v$. Suppose $p$. For every proposition $x$, both $U\,x$ and $V\,x$ hold, by `Or.inr`, so $U\,x \leftrightarrow V\,x$, and [propext](#ax-propext) gives $U\,x = V\,x$. By [funext](#thm-funext), $U = V$. Rewriting along $U = V$ (part 4 of the equality laws) turns the claim `choose` $e_U$ $=$ `choose` $e_V$, for all proofs $e_U$ that $U$ holds somewhere and $e_V$ that $V$ does, into `choose` $e_V'$ $=$ `choose` $e_V$ with both proofs about $V$. These two proofs are proofs of the same proposition, so they are definitionally equal, and `Eq.refl` proves the equation. So $u = v$.

Finally, by cases on $u \ne v \lor p$. If $p$, then $p \lor \lnot p$. If $u \ne v$, then $\lnot p$, because $p$ would give $u = v$ by the second step. So $p \lor \lnot p$ in both cases.
:::
::::

The axiom of choice also turns every proposition into a decidable one.

(def-propdec)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-classical decidability
```

[Classical.em](#thm-em) gives the case split, and [Classical.choice](#ax-choice) gives the decision.
:::
::::

## ℕ: Nat (Lean core)

The natural numbers are an inductive type, and everything about them comes from its recursor: functions are defined by recursion and facts are proved by induction. Lean writes the numerals $0, 1, 2, \ldots$ for `zero`, `succ zero`, `succ (succ zero)`, …, and this chapter uses both forms.

(def-nat)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number
```
:::
::::

(thm-nind)=
::::{prf:theorem} Induction
:enumerated: false

For every predicate $P : \mathbb N \to \mathrm{Prop}$: if $P\,\mathrm{zero}$, and $P\,n$ implies $P\,(\mathrm{succ}\,n)$ for every $n : \mathbb N$, then $P\,n$ for every $n : \mathbb N$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $z$ be the proof of $P\,\mathrm{zero}$ and $s$ the function that turns $n$ and a proof of $P\,n$ into a proof of $P\,(\mathrm{succ}\,n)$. The recursor of the {term}`natural numbers <Natural number>`, applied to the family $C := P$, gives `Nat.rec z s : (n : ℕ) → P n`, which is the claim.
:::
::::

(def-nle)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number order
```
:::
::::

(def-nlt)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number strict order
```
:::
::::

(def-nadd)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number addition
```
:::
::::

(def-npred)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-predecessor)
:::
::::

(def-nsub)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number subtraction
```
:::
::::

(def-nmul)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number multiplication
```
:::
::::

(lem-natinj)=
::::{prf:lemma} succ is injective
:enumerated: false

For all $m, n : \mathbb N$, $\mathrm{succ}\,m = \mathrm{succ}\,n$ implies $m = n$, and $\mathrm{succ}\,n \ne \mathrm{zero}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $g :=$ `Nat.rec zero (fun n _ ↦ n)`, so that $g\,(\mathrm{succ}\,n) \equiv n$ by the computation rule of the {term}`natural numbers <Natural number>`. If $\mathrm{succ}\,m = \mathrm{succ}\,n$, then $g\,(\mathrm{succ}\,m) = g\,(\mathrm{succ}\,n)$ by part 3 of the [equality laws](#lem-eq), and that is $m = n$.

For the second claim, let $P :=$ `Nat.rec False (fun _ _ ↦ zero = zero)`, a proposition for each natural number, with $P\,\mathrm{zero} \equiv$ `False` and $P\,(\mathrm{succ}\,n) \equiv (\mathrm{zero} = \mathrm{zero})$. Suppose $\mathrm{succ}\,n = \mathrm{zero}$. `Eq.refl zero` is a proof of $P\,(\mathrm{succ}\,n)$, and part 4 of the equality laws turns it into a proof of $P\,\mathrm{zero}$, which is `False`. So $\mathrm{succ}\,n \ne \mathrm{zero}$, by the definition of {term}`negation <Negation>`.
:::
::::

(thm-narith)=
::::{prf:theorem} Arithmetic on $\mathbb N$
:enumerated: false

For all $k, m, n : \mathbb N$:

1. $+$ and $\cdot$ are associative and commutative, and $k \cdot (m + n) = k \cdot m + k \cdot n$ and $(m + n) \cdot k = m \cdot k + n \cdot k$;
2. $m + k = n + k$ implies $m = n$, and $m + n = \mathrm{zero}$ implies $m = \mathrm{zero}$;
3. $n - n = \mathrm{zero}$ and $(m + k) - (n + k) = m - n$;
4. $n - m = \mathrm{zero}$ implies $m = n + (m - n)$, and $n - m = \mathrm{succ}\,k$ implies $n = m + \mathrm{succ}\,k$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Every step is by [induction](#thm-nind) on the variable named, and uses the defining equations of {term}`addition <Natural number addition>`, {term}`multiplication <Natural number multiplication>`, {term}`subtraction <Natural number subtraction>` and the {term}`predecessor <Predecessor>`, which hold by $\equiv$. Rewriting with an equation already proved uses the [equality laws](#lem-eq).

*Addition.* (a) $\mathrm{zero} + n = n$, by induction on $n$: $\mathrm{zero} + \mathrm{zero} \equiv \mathrm{zero}$, and $\mathrm{zero} + \mathrm{succ}\,n \equiv \mathrm{succ}\,(\mathrm{zero} + n) = \mathrm{succ}\,n$. (b) $\mathrm{succ}\,m + n = \mathrm{succ}\,(m + n)$, by induction on $n$: both sides of the step are $\mathrm{succ}$ applied to the two sides of the previous case. (c) $m + n = n + m$, by induction on $n$: the base case is (a), and $m + \mathrm{succ}\,n \equiv \mathrm{succ}\,(m + n) = \mathrm{succ}\,(n + m) = \mathrm{succ}\,n + m$ by (b). (d) $(k + m) + n = k + (m + n)$, by induction on $n$, where the step is $\mathrm{succ}$ of the previous case. (e) $m + k = n + k$ implies $m = n$, by induction on $k$: $m + \mathrm{succ}\,k = n + \mathrm{succ}\,k$ is $\mathrm{succ}\,(m + k) = \mathrm{succ}\,(n + k)$, so $m + k = n + k$ because [succ is injective](#lem-natinj). (f) If $m + n = \mathrm{zero}$, then $n$ is zero or a successor. If $n = \mathrm{zero}$, then $m \equiv m + \mathrm{zero} = \mathrm{zero}$. If $n = \mathrm{succ}\,n'$, then $\mathrm{succ}\,(m + n') = \mathrm{zero}$, which is impossible because $\mathrm{succ}\,(m + n') \ne \mathrm{zero}$, so `False.rec` gives $m = \mathrm{zero}$.

*Multiplication.* (g) $k \cdot (m + n) = k \cdot m + k \cdot n$, by induction on $n$: $k \cdot (m + \mathrm{succ}\,n) \equiv k \cdot (m + n) + k = (k \cdot m + k \cdot n) + k = k \cdot m + (k \cdot n + k) \equiv k \cdot m + k \cdot \mathrm{succ}\,n$, using (d). (h) $\mathrm{zero} \cdot n = \mathrm{zero}$, by induction on $n$. (i) $\mathrm{succ}\,m \cdot n = m \cdot n + n$, by induction on $n$: $\mathrm{succ}\,m \cdot \mathrm{succ}\,n \equiv (\mathrm{succ}\,m \cdot n) + \mathrm{succ}\,m = (m \cdot n + n) + \mathrm{succ}\,m$, and $m \cdot \mathrm{succ}\,n + \mathrm{succ}\,n \equiv (m \cdot n + m) + \mathrm{succ}\,n$, and the two agree by (b), (c) and (d). (j) $m \cdot n = n \cdot m$, by induction on $n$, using (h) and (i). (k) $(k \cdot m) \cdot n = k \cdot (m \cdot n)$, by induction on $n$, using (g). The distributive law on the right follows from (g) and (j).

*Subtraction.* (l) $\mathrm{zero} - n = \mathrm{zero}$, by induction on $n$: $\mathrm{zero} - \mathrm{succ}\,n \equiv \mathrm{pred}\,(\mathrm{zero} - n) = \mathrm{pred}\,\mathrm{zero} \equiv \mathrm{zero}$. (m) $\mathrm{succ}\,m - \mathrm{succ}\,n = m - n$, by induction on $n$: $\mathrm{succ}\,m - \mathrm{succ}\,\mathrm{zero} \equiv \mathrm{pred}\,(\mathrm{succ}\,m) \equiv m \equiv m - \mathrm{zero}$, and $\mathrm{succ}\,m - \mathrm{succ}\,(\mathrm{succ}\,n) \equiv \mathrm{pred}\,(\mathrm{succ}\,m - \mathrm{succ}\,n) = \mathrm{pred}\,(m - n) \equiv m - \mathrm{succ}\,n$. (n) $n - n = \mathrm{zero}$, by induction on $n$, using (m). (o) $(m + k) - (n + k) = m - n$, by induction on $k$: $(m + \mathrm{succ}\,k) - (n + \mathrm{succ}\,k) \equiv \mathrm{succ}\,(m + k) - \mathrm{succ}\,(n + k)$, which is $(m + k) - (n + k)$ by (m).

*Part 4.* (p) We prove "$n - m = \mathrm{zero}$ implies $m = n + (m - n)$" for every $m$, by induction on $n$. For $n = \mathrm{zero}$: $\mathrm{zero} + (m - \mathrm{zero}) \equiv \mathrm{zero} + m = m$ by (a). For $\mathrm{succ}\,n$: if $m = \mathrm{zero}$, then the hypothesis says $\mathrm{succ}\,n = \mathrm{zero}$, which is impossible. If $m = \mathrm{succ}\,m'$, then the hypothesis and (m) give $n - m' = \mathrm{zero}$, so $m' = n + (m' - n)$ by the induction hypothesis, and $\mathrm{succ}\,m' = \mathrm{succ}\,(n + (m' - n)) = \mathrm{succ}\,n + (m' - n) = \mathrm{succ}\,n + (\mathrm{succ}\,m' - \mathrm{succ}\,n)$ by (b) and (m). (q) We prove "$n - m = \mathrm{succ}\,k$ implies $n = m + \mathrm{succ}\,k$" for every $n$, by induction on $m$. For $m = \mathrm{zero}$: $n \equiv n - \mathrm{zero} = \mathrm{succ}\,k = \mathrm{zero} + \mathrm{succ}\,k$ by (a). For $\mathrm{succ}\,m$: if $n = \mathrm{zero}$, then $\mathrm{zero} - \mathrm{succ}\,m = \mathrm{zero}$ by (l), which cannot equal $\mathrm{succ}\,k$. If $n = \mathrm{succ}\,n'$, then $n' - m = \mathrm{succ}\,k$ by (m), so $n' = m + \mathrm{succ}\,k$ by the induction hypothesis, and $\mathrm{succ}\,n' = \mathrm{succ}\,m + \mathrm{succ}\,k$ by (b).
:::
::::

(thm-nord)=
::::{prf:theorem} Order on $\mathbb N$
:enumerated: false

For all $m, n : \mathbb N$:

1. $\le$ is reflexive, transitive and total, and $\mathrm{zero} \le n$;
2. $\mathrm{succ}\,m \le \mathrm{succ}\,n$ if and only if $m \le n$, and $\lnot(\mathrm{succ}\,n \le \mathrm{zero})$;
3. $m \le n$ implies $n = m + (n - m)$, and $\mathrm{zero} < m$ and $m \le n$ imply $n - m < n$.

:::{prf:proof}
:enumerated: false
:class: dropdown

The recursor of the {term}`order <Natural number order>`, `Nat.le.rec`, proves a property of every $m$ with $n \le m$ from the property of $n$ (the case `refl`) and a step from $m$ to $\mathrm{succ}\,m$ (the case `step`). We call that induction on the proof of $n \le m$.

*Part 1.* Reflexivity is `Nat.le.refl`. For transitivity, let $a \le b$; we show $b \le c \to a \le c$ by induction on the proof of $b \le c$: the case `refl` is $a \le b$ itself, and `step` turns $a \le c$ into $a \le \mathrm{succ}\,c$. $\mathrm{zero} \le n$ holds by [induction](#thm-nind) on $n$, using `refl` and `step`. Totality comes after part 2.

*Part 2.* If $m \le n$, then $\mathrm{succ}\,m \le \mathrm{succ}\,n$, by induction on the proof of $m \le n$. For the converse, first $\mathrm{pred}\,k \le k$ for every $k$: $\mathrm{pred}\,\mathrm{zero} \equiv \mathrm{zero}$, and $\mathrm{pred}\,(\mathrm{succ}\,j) \equiv j \le \mathrm{succ}\,j$ by `step` ({term}`predecessor <Predecessor>`). Then $\mathrm{succ}\,m \le k$ implies $m \le \mathrm{pred}\,k$, by induction on the proof: for `refl`, $\mathrm{pred}\,(\mathrm{succ}\,m) \equiv m$; for `step`, $m \le \mathrm{pred}\,k \le k \equiv \mathrm{pred}\,(\mathrm{succ}\,k)$. Taking $k := \mathrm{succ}\,n$ gives $m \le n$. Finally, $\mathrm{succ}\,n \le k$ implies $k \ne \mathrm{zero}$, by induction on the proof, because both $\mathrm{succ}\,n$ and $\mathrm{succ}\,k$ differ from zero ([succ is injective](#lem-natinj)). So $\lnot(\mathrm{succ}\,n \le \mathrm{zero})$.

*Totality.* We first show that $m \le n$ implies $m = n \lor m < n$, by induction on the proof of $m \le n$. For `refl`, $m = m$. For `step`, we have $m \le n$ with $m = n$ or $\mathrm{succ}\,m \le n$, and we show $\mathrm{succ}\,m \le \mathrm{succ}\,n$, which is $m < \mathrm{succ}\,n$ by the definition of the {term}`strict order <Natural number strict order>`. If $m = n$, it is `refl` rewritten with the [equality laws](#lem-eq). If $\mathrm{succ}\,m \le n$, it is `step`.

Now we show $m \le n \lor n \le m$ for every $n$, by induction on $m$. For zero, $\mathrm{zero} \le n$. For $\mathrm{succ}\,m$: if $n \le m$, then $n \le \mathrm{succ}\,m$ by `step`. If $m \le n$, then by the first step either $m = n$, and $n \le \mathrm{succ}\,m$ by `step` and `refl`, or $\mathrm{succ}\,m \le n$.

*Part 3.* First, $m \le n$ implies $m - n = \mathrm{zero}$, by induction on the proof: $m - m = \mathrm{zero}$ by [arithmetic on ℕ](#thm-narith), and $m - \mathrm{succ}\,n \equiv \mathrm{pred}\,(m - n) = \mathrm{pred}\,\mathrm{zero} \equiv \mathrm{zero}$. Then part 4 of arithmetic on ℕ, with $m$ and $n$ exchanged, gives $n = m + (n - m)$.

For the last claim, $\mathrm{zero} < m$ is $\mathrm{succ}\,\mathrm{zero} \le m$, so $m \ne \mathrm{zero}$ by part 2, and $m = \mathrm{succ}\,m'$. In the same way $n = \mathrm{succ}\,n'$, and $m' \le n'$ by part 2. Now $n - m = (n' + 1) - (m' + 1) = n' - m'$ by arithmetic on ℕ, since $k + 1 \equiv \mathrm{succ}\,k$. Next, $k - j \le k$ for all $j, k$, by induction on $j$: $k - \mathrm{succ}\,j \equiv \mathrm{pred}\,(k - j) \le k - j \le k$. So $n' - m' \le n'$, and part 2 gives $\mathrm{succ}\,(n' - m') \le \mathrm{succ}\,n' = n$, which says $n - m < n$.
:::
::::

Ordinary induction proves $P\,(\mathrm{succ}\,n)$ from $P\,n$ alone. Strong induction may use $P\,m$ for every $m < n$, which is what recursion on remainders such as $n \bmod m$ needs.

(thm-sind)=
::::{prf:theorem} Strong induction
:enumerated: false

For every predicate $P : \mathbb N \to \mathrm{Prop}$: if, for every $n$, $P\,m$ for all $m < n$ implies $P\,n$, then $P\,n$ for every $n : \mathbb N$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $H$ be the hypothesis, and let $Q\,n$ say that $P\,m$ holds for every $m \le n$. We prove $Q\,n$ for every $n$ by [induction](#thm-nind). Then $P\,n$ follows from $Q\,n$ with $m := n$, since $\le$ is reflexive ([order on ℕ](#thm-nord)).

First, $P\,\mathrm{zero}$ holds: by $H$ it suffices that $P\,m$ for all $m < \mathrm{zero}$, and there are none, because $m < \mathrm{zero}$ is $\mathrm{succ}\,m \le \mathrm{zero}$, which is impossible by the order on ℕ. For $Q\,\mathrm{zero}$, let $m \le \mathrm{zero}$. If $m = \mathrm{succ}\,m'$, then $\mathrm{succ}\,m' \le \mathrm{zero}$ is impossible again, so $m = \mathrm{zero}$, and $P\,m$ holds.

Now assume $Q\,n$, and let $m \le \mathrm{succ}\,n$. If $m = \mathrm{zero}$, then $m \le n$ (the order on ℕ), so $P\,m$ by $Q\,n$. If $m = \mathrm{succ}\,m'$, then $m' \le n$, by the order on ℕ. We show $P\,(\mathrm{succ}\,m')$ with $H$: let $k < \mathrm{succ}\,m'$, that is, $\mathrm{succ}\,k \le \mathrm{succ}\,m'$. Then $k \le m'$, and $k \le n$ by transitivity, so $P\,k$ by $Q\,n$.
:::
::::

(def-npow)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number power
```
:::
::::

A program decides equality and order on $\mathbb N$ by computing Booleans, and two lemmas say that those Booleans are right.

(def-nbeq)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number boolean equality
```
:::
::::

(def-nble)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number boolean order
```
:::
::::

(lem-beq)=
::::{prf:lemma} Nat.beq is correct
:enumerated: false

For all $m, n : \mathbb N$, `Nat.beq m n = true` implies $m = n$, and `Nat.beq m n = false` implies $m \ne n$.

:::{prf:proof}
:enumerated: false
:class: dropdown

First, `true ≠ false`: the proposition $P\,b :=$ `Bool.rec False (true = true) b` holds at `true` by `Eq.refl` and is `False` at `false`, so part 4 of the [equality laws](#lem-eq) turns `true = false` into a proof of `False`. By part 1 of the equality laws, `false ≠ true` as well.

We prove both claims for every $n$ by [induction](#thm-nind) on $m$, with cases on $n$, using the definition of {term}`Nat.beq <Natural number Boolean equality>`. If both are zero, `Nat.beq` is `true`, and $m = n$; the second claim holds because its hypothesis `true = false` is impossible. If exactly one is zero, `Nat.beq` is `false`; the first claim's hypothesis is impossible, and $m \ne n$ because zero is not a successor ([succ is injective](#lem-natinj)). If $m = \mathrm{succ}\,m'$ and $n = \mathrm{succ}\,n'$, then `Nat.beq m n ≡ Nat.beq m' n'`. If it is `true`, then $m' = n'$ by the induction hypothesis, and $\mathrm{succ}\,m' = \mathrm{succ}\,n'$ by part 3 of the equality laws. If it is `false`, then $m' \ne n'$, and $\mathrm{succ}\,m' \ne \mathrm{succ}\,n'$ because succ is injective.
:::
::::

(def-deceqn)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number decidable equality
```

The proof `_` is [Nat.beq is correct](#lem-beq), by cases on the Boolean `Nat.beq m n`.
:::
::::

(lem-ble)=
::::{prf:lemma} Nat.ble is correct
:enumerated: false

For all $m, n : \mathbb N$, `Nat.ble m n = true` implies $m \le n$, and `Nat.ble m n = false` implies $\lnot(m \le n)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

`true ≠ false` by part 4 of the [equality laws](#lem-eq). We prove both claims for every $n$ by [induction](#thm-nind) on $m$, using the definition of {term}`Nat.ble <Natural number Boolean order>`. For $m = \mathrm{zero}$, `Nat.ble` is `true`, and $\mathrm{zero} \le n$ by the [order on ℕ](#thm-nord); the second claim's hypothesis is impossible. For $m = \mathrm{succ}\,m'$ and $n = \mathrm{zero}$, `Nat.ble` is `false`, and $\lnot(\mathrm{succ}\,m' \le \mathrm{zero})$ by the order on ℕ; the first claim's hypothesis is impossible. For $m = \mathrm{succ}\,m'$ and $n = \mathrm{succ}\,n'$, `Nat.ble m n ≡ Nat.ble m' n'`, and the induction hypothesis together with "$\mathrm{succ}\,m' \le \mathrm{succ}\,n'$ if and only if $m' \le n'$" from the order on ℕ gives both claims.
:::
::::

(def-declen)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number decidable order
```

The proof `_` is [Nat.ble is correct](#lem-ble), by cases on the Boolean `Nat.ble m n`.
:::
::::

Division with remainder repeats a subtraction, so its recursion needs a measure that decreases.

(def-nmod)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number remainder
```

The bound is enough because every step makes $x$ smaller: $x - y < x$ when $0 < y \le x$, by the [order on ℕ](#thm-nord).
:::
::::

(def-ndiv)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number division
```

As for the remainder, the bound is enough because $x - y < x$ when $0 < y \le x$, by the [order on ℕ](#thm-nord).
:::
::::

(def-ndvd)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number divisibility
```
:::
::::

(lem-modeq)=
::::{prf:lemma} Nat.mod_eq, Nat.div_eq
:enumerated: false

For all $m, n : \mathbb N$: if $\mathrm{zero} < m$ and $m \le n$, then $n \% m = (n - m) \% m$ and $n / m = \mathrm{succ}\,((n - m) / m)$. If $n < m$, then $n \% m = n$ and $n / m = \mathrm{zero}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*The recursion in one step.* `Nat.modCore x y` is computed by a function $\mathrm{go}\,b\,x$ that recurses on a bound $b > x$, with $\mathrm{go}\,(\mathrm{succ}\,b)\,x = \mathrm{go}\,b\,(x - y)$ if $0 < y \le x$, and $= x$ otherwise. Its value does not depend on the bound, as long as $b > x$: by [induction](#thm-nind) on $b$, using that $x - y < x$ when $0 < y \le x$ ([order on ℕ](#thm-nord)), so that $b - 1$ is still a bound for $x - y$. Hence `Nat.modCore x y = Nat.modCore (x - y) y` when $0 < y \le x$, and `Nat.modCore x y = x` otherwise. In the same way, `Nat.div.go y x = succ (Nat.div.go y (x - y))` when $0 < y \le x$, and `Nat.div.go y x = zero` otherwise. The conditions in these definitions are evaluated with the lemma on [evaluating if-then-else](#lem-ite), and `Nat.decLe` decides them correctly because [Nat.ble is correct](#lem-ble).

*Remainder.* We first show $x \% m =$ `Nat.modCore x m` for every $x$. For $x = \mathrm{zero}$, $\mathrm{zero} \% m \equiv \mathrm{zero}$, and `Nat.modCore zero m = zero` because $m \le \mathrm{zero}$ fails when $\mathrm{zero} < m$, and nothing is subtracted when $m = \mathrm{zero}$. For $x = \mathrm{succ}\,k$, the definition of the {term}`remainder <Natural number remainder>` gives `Nat.modCore (succ k) m` if $m \le \mathrm{succ}\,k$, and $\mathrm{succ}\,k$ otherwise, and in the second case `Nat.modCore (succ k) m` is also $\mathrm{succ}\,k$. Now if $\mathrm{zero} < m \le n$, then $n \% m =$ `Nat.modCore n m` $=$ `Nat.modCore (n - m) m` $= (n - m) \% m$. If $n < m$, then $\lnot(m \le n)$: otherwise $\mathrm{succ}\,n \le m \le n$, and $\mathrm{succ}\,n \le n$ fails for every $n$, by induction on $n$ using the order on ℕ. So $n \% m =$ `Nat.modCore n m` $= n$.

*Quotient.* If $\mathrm{zero} < m$, then $n / m =$ `Nat.div.go m n` by the definition of {term}`division <Natural number division>` and the lemma on evaluating if-then-else, and the two equations for `Nat.div.go` give the two claims. If $n < m$ and $m = \mathrm{zero}$, there is nothing to prove, because $n < \mathrm{zero}$ is impossible. Rewriting along these equations uses the [equality laws](#lem-eq).
:::
::::

(lem-divmod)=
::::{prf:lemma} Division with remainder on $\mathbb N$
:enumerated: false

For all $k, m, n : \mathbb N$:

1. $n \% m + m \cdot (n / m) = n$;
2. if $\mathrm{zero} < m$, then $n \% m < m$;
3. if $m \mid n$, then $(n / m) \cdot m = n$;
4. if $m \ne \mathrm{zero}$, then $(m \cdot k) / m = k$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Parts 1 and 2,* by [strong induction](#thm-sind) on $n$. If $m = \mathrm{zero}$, then $n \% \mathrm{zero} = n$ (nothing is subtracted) and $n / \mathrm{zero} = \mathrm{zero}$ by the definition of {term}`division <Natural number division>`, so part 1 reads $n + \mathrm{zero} \cdot \mathrm{zero} = n$, and part 2 has nothing to prove. Let $\mathrm{zero} < m$. If $n < m$, then $n \% m = n$ and $n / m = \mathrm{zero}$ by [Nat.mod_eq](#lem-modeq), which gives both parts. Otherwise $m \le n$, by totality of $\le$ and part 3 of the [order on ℕ](#thm-nord). Then $n - m < n$ by the order on ℕ, so the induction hypothesis applies to $n - m$, and by Nat.mod_eq,

$$n \% m + m \cdot (n / m) = (n - m) \% m + m \cdot \bigl((n - m)/m\bigr) + m = (n - m) + m = n,$$

using the defining equation $m \cdot \mathrm{succ}\,q \equiv m \cdot q + m$, [arithmetic on ℕ](#thm-narith), and $n = m + (n - m)$ from the order on ℕ. Part 2 for $n$ is part 2 for $n - m$, since $n \% m = (n - m) \% m$.

*Part 4,* by strong induction on $k$. Since $m \ne \mathrm{zero}$, $m = \mathrm{succ}\,m'$, so $\mathrm{zero} < m$ by the order on ℕ. If $k = \mathrm{zero}$, then $m \cdot \mathrm{zero} \equiv \mathrm{zero}$, and $\mathrm{zero} / m = \mathrm{zero}$ by Nat.mod_eq, since $\mathrm{zero} < m$. If $k = \mathrm{succ}\,k'$, then $m \cdot k \equiv m \cdot k' + m$, and $m \le m \cdot k' + m$ (from $m \le j + m$ for every $j$, by induction on $j$ with `step`). By Nat.mod_eq and arithmetic on ℕ, $(m \cdot k' + m)/m = \mathrm{succ}\,((m \cdot k' + m - m)/m) = \mathrm{succ}\,((m \cdot k')/m)$, which is $\mathrm{succ}\,k'$ by the induction hypothesis.

*Part 3.* Let $n = m \cdot c$, as {term}`divisibility <Natural number divisibility>` says. If $m = \mathrm{zero}$, then $n = \mathrm{zero}$ by arithmetic on ℕ, and both sides are zero. Otherwise $(n / m) \cdot m = c \cdot m = m \cdot c = n$ by part 4 and commutativity. The rewriting steps use the [equality laws](#lem-eq).
:::
::::

(def-ngcd)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-greatest common divisor
```

The bound is enough because the first argument shrinks: $n \% m < m$ when $m \ne \mathrm{zero}$, by [division with remainder](#lem-divmod), since then $\mathrm{zero} < m$ by the [order on ℕ](#thm-nord).
:::
::::

(def-ncoprime)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-coprime)
:::
::::

(lem-parity)=
::::{prf:lemma} Parity of successors
:enumerated: false

For every $n : \mathbb N$: if $n \% 2 = \mathrm{zero}$, then $\mathrm{succ}\,n \% 2 \ne \mathrm{zero}$, and if $n \% 2 \ne \mathrm{zero}$, then $\mathrm{succ}\,n \% 2 = \mathrm{zero}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

First, $\mathrm{succ}\,(\mathrm{succ}\,n) \% 2 = n \% 2$ for every $n$: since $\mathrm{zero} < 2$ and $2 \le \mathrm{succ}\,(\mathrm{succ}\,n)$ by the [order on ℕ](#thm-nord), [Nat.mod_eq](#lem-modeq) gives $\mathrm{succ}\,(\mathrm{succ}\,n) \% 2 = (\mathrm{succ}\,(\mathrm{succ}\,n) - 2) \% 2$, and $\mathrm{succ}\,(\mathrm{succ}\,n) - 2 \equiv \mathrm{pred}\,(\mathrm{pred}\,(\mathrm{succ}\,(\mathrm{succ}\,n))) \equiv n$.

Next, by [induction](#thm-nind) on $n$, either $n \% 2 = 0$ and $\mathrm{succ}\,n \% 2 = 1$, or $n \% 2 = 1$ and $\mathrm{succ}\,n \% 2 = 0$. For $n = \mathrm{zero}$: $\mathrm{zero} \% 2 \equiv \mathrm{zero}$, and $1 \% 2 = 1$ by Nat.mod_eq, since $1 < 2$ holds by `refl`. For the step, $\mathrm{succ}\,(\mathrm{succ}\,n) \% 2 = n \% 2$ turns each alternative for $n$ into the other one for $\mathrm{succ}\,n$, rewriting with the [equality laws](#lem-eq).

Now suppose $n \% 2 = \mathrm{zero}$. In the first alternative, $\mathrm{succ}\,n \% 2 = 1 \ne \mathrm{zero}$, because [succ is injective](#lem-natinj). The second alternative would give $1 = n \% 2 = \mathrm{zero}$, which is impossible, so `False.rec` gives the claim. If instead $n \% 2 \ne \mathrm{zero}$, the first alternative is impossible, and the second gives $\mathrm{succ}\,n \% 2 = \mathrm{zero}$.
:::
::::

(lem-gcd)=
::::{prf:lemma} GCD laws
:enumerated: false

For all $k, m, n : \mathbb N$:

1. $\gcd\,\mathrm{zero}\,n = n$ and $\gcd\,(\mathrm{succ}\,m)\,n = \gcd\,(n \% \mathrm{succ}\,m)\,(\mathrm{succ}\,m)$;
2. $\gcd\,m\,n \mid m$ and $\gcd\,m\,n \mid n$;
3. if $k \mid m$ and $k \mid n$, then $k \mid \gcd\,m\,n$;
4. $\gcd\,m\,n = \gcd\,n\,m$ and $\gcd\,n\,1 = 1$;
5. if $\gcd\,m\,n = \mathrm{zero}$, then $m = \mathrm{zero}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

*Part 1.* The recursion on a bound gives the same value for every bound that is large enough, by [induction](#thm-nind) on the bound, because $n \% m < m$ when $m \ne \mathrm{zero}$ ([division with remainder](#lem-divmod) and the [order on ℕ](#thm-nord)). So $\gcd\,m\,n =$ `if m = zero then n else gcd (n % m) m` for all $m, n$. For $m = \mathrm{zero}$ the condition holds by `Eq.refl`, and for $\mathrm{succ}\,m$ it fails because [succ is injective](#lem-natinj), so [evaluating if-then-else](#lem-ite) gives part 1.

*Part 2,* by [strong induction](#thm-sind) on $m$. For $m = \mathrm{zero}$, $\gcd = n$, and $n \mid \mathrm{zero}$ and $n \mid n$, since $\mathrm{zero} = n \cdot \mathrm{zero}$ and $n = n \cdot 1$. For $m = \mathrm{succ}\,m'$, let $g := \gcd\,(n \% m)\,m$, which is $\gcd\,m\,n$ by part 1. Since $n \% m < m$, the induction hypothesis gives $n \% m = g \cdot a$ and $m = g \cdot b$. By division with remainder, $n = n \% m + m \cdot (n / m) = g \cdot (a + b \cdot (n / m))$, using [arithmetic on ℕ](#thm-narith). So $g$ divides $m$ and $n$.

*Part 3.* We first show that $k \mid a + b$ and $k \mid b$ imply $k \mid a$. Let $a + b = k \cdot c$ and $b = k \cdot d$. By totality of $\le$, $d \le c$ or $c \le d$. If $d \le c$, then $c = d + (c - d)$ (order on ℕ), so $a + k \cdot d = k \cdot (c - d) + k \cdot d$, and cancelling $k \cdot d$ (arithmetic on ℕ) gives $a = k \cdot (c - d)$. If $c \le d$, then $d = c + e$ with $e := d - c$, so $(a + k \cdot e) + k \cdot c = \mathrm{zero} + k \cdot c$, cancelling gives $a + k \cdot e = \mathrm{zero}$, and so $a = \mathrm{zero} = k \cdot \mathrm{zero}$.

Now we prove part 3 by strong induction on $m$. For $m = \mathrm{zero}$, $\gcd = n$, and $k \mid n$. For $m = \mathrm{succ}\,m'$, let $m = k \cdot e$. Then $k$ divides $m \cdot (n / m) = k \cdot (e \cdot (n / m))$ and $n = n \% m + m \cdot (n / m)$, so $k \mid n \% m$ by the claim above. The induction hypothesis for $n \% m < m$ gives $k \mid \gcd\,(n \% m)\,m$, which is $\gcd\,m\,n$ by part 1.

*Part 4.* By parts 2 and 3, $\gcd\,m\,n$ divides $\gcd\,n\,m$, and $\gcd\,n\,m$ divides $\gcd\,m\,n$. Two natural numbers $a$ and $b$ that divide each other are equal, as Lean's `Nat.dvd_antisymm` shows. If $b = \mathrm{zero}$, then $a = b \cdot c = \mathrm{zero}$ by arithmetic on ℕ, and likewise if $a = \mathrm{zero}$. Otherwise $b = a \cdot c$ with $c \ne \mathrm{zero}$, since $a \cdot \mathrm{zero} \equiv \mathrm{zero}$ and $b \ne \mathrm{zero}$, so $c = \mathrm{succ}\,c'$ and $b \equiv a \cdot c' + a = a + a \cdot c'$. Then $a \le b$, since $a \le a + k$ for every $k$ by induction on $k$, using `step`. In the same way $b \le a$. So $b = a + (b - a)$ and $a = b + (a - b)$ by the order on ℕ, hence $a + \mathrm{zero} = a + ((b - a) + (a - b))$, and cancelling $a$ (arithmetic on ℕ) gives $(b - a) + (a - b) = \mathrm{zero}$, so $b - a = \mathrm{zero}$ and $b = a + \mathrm{zero} \equiv a$. For the second claim, $\gcd\,n\,1 = \gcd\,1\,n = \gcd\,(n \% 1)\,1$ by the first claim and part 1. Since $n \% 1 < 1$ by division with remainder, $n \% 1 = \mathrm{zero}$: a successor $\mathrm{succ}\,j < 1$ would give $\mathrm{succ}\,j \le \mathrm{zero}$ by the order on ℕ. So $\gcd\,n\,1 = \gcd\,\mathrm{zero}\,1 = 1$ by part 1.

*Part 5.* By part 2, $m = \gcd\,m\,n \cdot c = \mathrm{zero} \cdot c$, which is zero by arithmetic on ℕ. Rewriting steps throughout use the [equality laws](#lem-eq).
:::
::::

(lem-gcdfacts)=
::::{prf:lemma} Coprimality
:enumerated: false

For all $a, b, c, m, n : \mathbb N$:

1. if $\gcd\,m\,n \ne \mathrm{zero}$, then $m / \gcd\,m\,n$ and $n / \gcd\,m\,n$ are {term}`coprime <Coprime>`;
2. if $a$ and $b$ are coprime and $a \mid b \cdot c$, then $a \mid c$;
3. if $a$ is coprime to $b$ and to $c$, then $a$ is coprime to $b \cdot c$.

:::{prf:proof}
:enumerated: false
:class: dropdown

We use five facts. Rewriting uses the [equality laws](#lem-eq), and the algebra uses [arithmetic on ℕ](#thm-narith).

(i) If $g \ne \mathrm{zero}$ and $g \cdot x = g \cdot y$, then $x = y$, because $x = (g \cdot x)/g = (g \cdot y)/g = y$ by part 4 of [division with remainder](#lem-divmod).

(ii) If $x \cdot y = 1$, then $x = 1$. If $y = \mathrm{zero}$, then $x \cdot y \equiv \mathrm{zero} \ne 1$ ([succ is injective](#lem-natinj)). If $y = \mathrm{succ}\,y'$ and $x = \mathrm{zero}$, then $x \cdot y = \mathrm{zero} \ne 1$. If $y = \mathrm{succ}\,y'$ and $x = \mathrm{succ}\,x'$, then $x \cdot y \equiv x \cdot y' + \mathrm{succ}\,x' \equiv \mathrm{succ}\,(x \cdot y' + x')$, so $x \cdot y' + x' = \mathrm{zero}$ because succ is injective, hence $x' = \mathrm{zero}$ and $x = 1$.

(iii) If $a \mid b$ and $b \mid a$, then $a = b$. Let $b = a \cdot u$ and $a = b \cdot v$. Then $a = a \cdot (u \cdot v)$. If $a = \mathrm{zero}$, then $b = \mathrm{zero} \cdot u = \mathrm{zero}$. Otherwise $a \cdot 1 = a \cdot (u \cdot v)$, so $u \cdot v = 1$ by (i), $u = 1$ by (ii), and $b = a \cdot 1 = a$.

(iv) If $c \ne \mathrm{zero}$ and $c \cdot h \mid c \cdot a$, then $h \mid a$: from $c \cdot a = (c \cdot h) \cdot e = c \cdot (h \cdot e)$, (i) gives $a = h \cdot e$.

(v) If $c \ne \mathrm{zero}$, then $\gcd\,(c \cdot a)\,(c \cdot b) = c \cdot \gcd\,a\,b$. Lean proves this as `Nat.gcd_mul_left`, by `Nat.gcd.induction`, which is [strong induction](#thm-sind) on $a$ for all $b$ at once. For $a = \mathrm{zero}$, both sides are $c \cdot b$ by part 1 of the [GCD laws](#lem-gcd), since $c \cdot \mathrm{zero} \equiv \mathrm{zero}$. For $a \ne \mathrm{zero}$, part 1 of the GCD laws gives $\gcd\,(c \cdot a)\,(c \cdot b) = \gcd\,((c \cdot b) \% (c \cdot a))\,(c \cdot a)$ and $\gcd\,a\,b = \gcd\,(b \% a)\,a$, with $b \% a < a$. The remainder $(c \cdot b) \% (c \cdot a)$ is $c \cdot (b \% a)$: by division with remainder, $c \cdot b = c \cdot (b \% a) + (c \cdot a) \cdot (b / a)$ with $c \cdot (b \% a) < c \cdot a$ because $b \% a < a$ and $c \ne \mathrm{zero}$ ([order on ℕ](#thm-nord)), and also $c \cdot b = (c \cdot b) \% (c \cdot a) + (c \cdot a) \cdot ((c \cdot b) / (c \cdot a))$ with the remainder below $c \cdot a$, and a remainder below $c \cdot a$ that leaves a multiple of $c \cdot a$ is determined by $c \cdot b$, since two multiples of $c \cdot a$ that differ by less than $c \cdot a$ are equal (the order on ℕ and arithmetic on ℕ). So the induction hypothesis for $b \% a < a$ gives $\gcd\,(c \cdot (b \% a))\,(c \cdot a) = c \cdot \gcd\,(b \% a)\,a$, which is the claim.

*Part 1.* Let $g := \gcd\,m\,n \ne \mathrm{zero}$, and write $m = g \cdot a$ and $n = g \cdot b$ (GCD laws). Then $m / g = a$ and $n / g = b$ by division with remainder, and $g \cdot 1 = g = \gcd\,(g \cdot a)\,(g \cdot b) = g \cdot \gcd\,a\,b$ by (v), so $\gcd\,a\,b = 1$ by (i).

*Part 2.* If $c = \mathrm{zero}$, then $a \mid c$ since $\mathrm{zero} = a \cdot \mathrm{zero}$. Otherwise $a$ divides $c \cdot a$ and $b \cdot c = c \cdot b$, so by the GCD laws and (v), $a \mid \gcd\,(c \cdot a)\,(c \cdot b) = c \cdot \gcd\,a\,b = c \cdot 1 = c$.

*Part 3.* Let $d := \gcd\,a\,(b \cdot c)$ and $e := \gcd\,d\,b$. Then $e$ divides $d$, which divides $a$, and $e$ divides $b$, so $e \mid \gcd\,a\,b = 1$, and $e = 1$ by (ii). So $d$ and $b$ are coprime, and $d \mid b \cdot c$, so $d \mid c$ by part 2. Then $d$ divides $a$ and $c$, so $d \mid \gcd\,a\,c = 1$, and $d = 1$ by (ii).
:::
::::

## ℤ: Int (Lean core)

An integer is a natural number $n$, or the negative number $-(n + 1)$. Lean's `Int` has one constructor for each kind, so that every integer has exactly one form, and its operations are defined by cases on the forms. The proofs below then argue by cases too, and the main tool is `Int.subNatNat m n`, the integer $m - n$ for natural numbers $m$ and $n$.

(def-int)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-integer)
:::
::::

(def-znum)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer zero and one
```
:::
::::

(def-negofnat)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-negation of a natural number
```
:::
::::

(def-zneg)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer negation
```
:::
::::

(def-subnatnat)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer difference of naturals
```
:::
::::

(def-zadd)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer addition
```
:::
::::

(def-zmul)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer multiplication
```
:::
::::

(def-zsub)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer subtraction
```
:::
::::

(def-natabs)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer absolute value
```
:::
::::

(def-zpow)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer power
```
:::
::::

(def-zediv)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer division
```
:::
::::

(def-zemod)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer remainder
```
:::
::::

(def-ztonat)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer to natural number
```
:::
::::

(def-zdvd)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer divisibility
```
:::
::::

The order on $\mathbb Z$ is defined through the integers that are natural numbers.

(def-nonneg)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer nonnegativity
```
:::
::::

(def-zle)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer order
```
:::
::::

(def-zlt)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer strict order
```
:::
::::

(lem-intinj)=
::::{prf:lemma} The constructors of $\mathbb Z$ are injective
:enumerated: false

For all $m, n : \mathbb N$: `ofNat m = ofNat n` implies $m = n$, `negSucc m = negSucc n` implies $m = n$, and `ofNat m ≠ negSucc n`.

:::{prf:proof}
:enumerated: false
:class: dropdown

We use the recursor of the {term}`integers <Integer>`, in the same way as the recursor of $\mathbb N$ is used to show that succ is injective. Let $g :=$ `Int.rec (fun n ↦ n) (fun _ ↦ zero)`, so that `g (ofNat n) ≡ n`. From `ofNat m = ofNat n`, part 3 of the [equality laws](#lem-eq) gives $g\,(\mathtt{ofNat}\,m) = g\,(\mathtt{ofNat}\,n)$, which is $m = n$. With `Int.rec (fun _ ↦ zero) (fun n ↦ n)` the same argument works for `negSucc`. For the last claim, let $P :=$ `Int.rec (fun _ ↦ zero = zero) (fun _ ↦ False)`, a proposition for each integer. `Eq.refl zero` proves `P (ofNat m)`, so if `ofNat m = negSucc n`, part 4 of the equality laws gives a proof of `P (negSucc n)`, which is `False`.
:::
::::

(lem-nonneg)=
::::{prf:lemma} Negative integers are not nonnegative
:enumerated: false

For every $n : \mathbb N$, $\lnot$`NonNeg (negSucc n)`.

:::{prf:proof}
:enumerated: false
:class: dropdown

By the recursor `NonNeg.rec` of {term}`nonnegativity <Integer nonnegativity>`, every $a$ with `NonNeg a` is `ofNat m` for some $m$, since `NonNeg.mk` is the only constructor. So it suffices that `ofNat m ≠ negSucc n`, which holds because [the constructors of ℤ are injective](#lem-intinj).
:::
::::

(def-decle)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer decidable order
```

The proof `_` is [negative integers are not nonnegative](#lem-nonneg).
:::
::::

(def-deceqz)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer decidable equality
```

The proofs come from two lemmas. When $a = b$, part 3 of the [equality laws](#lem-eq) gives `ofNat a = ofNat b` and `negSucc a = negSucc b`. When $a \ne b$, and when the two forms differ, [the constructors of ℤ are injective](#lem-intinj) gives the inequality.
:::
::::

(lem-subnatnat)=
::::{prf:lemma} subNatNat laws
:enumerated: false

For all $k, m, n : \mathbb N$:

1. `subNatNat (m + k) (n + k) = subNatNat m n`, and `subNatNat n n = 0`;
2. `subNatNat m n + ofNat k = subNatNat (m + k) n`;
3. `subNatNat m n + negSucc k = subNatNat m (n + succ k)`.

:::{prf:proof}
:enumerated: false
:class: dropdown

All algebra on natural numbers here is [arithmetic on ℕ](#thm-narith), and rewriting uses the [equality laws](#lem-eq). By the definition of the {term}`difference of naturals <Integer difference of naturals>`, `subNatNat m n` is `ofNat (m − n)` when $n - m = \mathrm{zero}$, and `negSucc j` when $n - m = \mathrm{succ}\,j$. Every natural number is zero or a successor, so one of the two cases applies.

*Part 1.* $(n + k) - (m + k) = n - m$ and $(m + k) - (n + k) = m - n$, so both sides of the first claim are computed from the same numbers in the same case. For the second, $n - n = \mathrm{zero}$, so `subNatNat n n` is `ofNat (n − n)`, which is `ofNat zero`, that is, $0$.

*Part 2.* If $n - m = \mathrm{zero}$, let $j := m - n$, so $m = n + j$. The left side is `ofNat j + ofNat k`, which is `ofNat (j + k)` by the definition of {term}`addition <Integer addition>`. On the right, $(m + k) - n = (j + k + n) - (\mathrm{zero} + n) = j + k$ and $n - (m + k) = (\mathrm{zero} + n) - (j + k + n) = \mathrm{zero} - (j + k)$, which is zero by induction on $j + k$ with `Nat.rec`, since $\mathrm{zero} - \mathrm{succ}\,i \equiv \mathrm{pred}\,(\mathrm{zero} - i)$ and $\mathrm{pred}\,\mathrm{zero} \equiv \mathrm{zero}$. So the right side is `ofNat (j + k)` too. If $n - m = \mathrm{succ}\,j$, then $n = m + \mathrm{succ}\,j$, the left side is `negSucc j + ofNat k = subNatNat k (succ j)`, and the right side is `subNatNat (k + m) (succ j + m) = subNatNat k (succ j)` by part 1.

*Part 3.* If $n - m = \mathrm{zero}$, then $m = n + j$ with $j := m - n$, the left side is `ofNat j + negSucc k = subNatNat j (succ k)`, and the right side is `subNatNat (j + n) (succ k + n)`, which is the same by part 1. If $n - m = \mathrm{succ}\,j$, then $n = m + \mathrm{succ}\,j$, and the left side is `negSucc j + negSucc k = negSucc (succ (j + k))`. On the right, $(n + \mathrm{succ}\,k) - m = (\mathrm{succ}\,j + \mathrm{succ}\,k + m) - (\mathrm{zero} + m) = \mathrm{succ}\,(\mathrm{succ}\,(j + k))$, so the right side is `negSucc (succ (j + k))` too.
:::
::::

(lem-negofnat)=
::::{prf:lemma} Negation laws on $\mathbb Z$
:enumerated: false

For all $n : \mathbb N$ and $a, b : \mathbb Z$:

1. `negOfNat n = subNatNat zero n`;
2. $-(-a) = a$;
3. $-(a + b) = -a + -b$;
4. $-a \cdot b = -(a \cdot b) = a \cdot -b$.

:::{prf:proof}
:enumerated: false
:class: dropdown

All four are by cases on the forms of the integers, using the definitions of {term}`negation <Integer negation>`, {term}`negOfNat <Negation of a natural number>`, {term}`addition <Integer addition>` and {term}`multiplication <Integer multiplication>`. Algebra on natural numbers is [arithmetic on ℕ](#thm-narith), and rewriting uses the [equality laws](#lem-eq).

*Part 1.* For $n = \mathrm{zero}$, both sides are $0$, since $\mathrm{zero} - \mathrm{zero} \equiv \mathrm{zero}$. For $n = \mathrm{succ}\,k$, `negOfNat n ≡ negSucc k`, and `subNatNat zero (succ k)` is `negSucc k` because $\mathrm{succ}\,k - \mathrm{zero} \equiv \mathrm{succ}\,k$.

*Part 2.* $-(-\mathtt{ofNat}\,n) = -\mathtt{negOfNat}\,n$, which is `ofNat n` both for $n = \mathrm{zero}$ and for $n = \mathrm{succ}\,k$. And $-(-\mathtt{negSucc}\,n) = -\mathtt{ofNat}\,(\mathrm{succ}\,n) = \mathtt{negOfNat}\,(\mathrm{succ}\,n) \equiv \mathtt{negSucc}\,n$.

*Part 3.* First, $-\mathtt{subNatNat}\,m\,n = \mathtt{subNatNat}\,n\,m$. If $n - m = \mathrm{zero}$, then $m = n + j$ and the left side is $-\mathtt{ofNat}\,j = \mathtt{negOfNat}\,j = \mathtt{subNatNat}\,\mathrm{zero}\,j$ by part 1, which is `subNatNat n (n + j)` by the [subNatNat laws](#lem-subnatnat). If $n - m = \mathrm{succ}\,j$, then $n = m + \mathrm{succ}\,j$, the left side is $-\mathtt{negSucc}\,j = \mathtt{ofNat}\,(\mathrm{succ}\,j)$, and the right side is `subNatNat (succ j + m) (zero + m) = subNatNat (succ j) zero = ofNat (succ j)`.

Now the four cases for $a$ and $b$. For `ofNat m` and `ofNat n`: $-\mathtt{ofNat}\,(m + n) = \mathtt{subNatNat}\,\mathrm{zero}\,(m + n)$, and $-\mathtt{ofNat}\,m + -\mathtt{ofNat}\,n = \mathtt{subNatNat}\,\mathrm{zero}\,m + \mathtt{negOfNat}\,n$, which is the same by part 2 of the subNatNat laws if $n = \mathrm{zero}$, and by part 3 if $n = \mathrm{succ}\,k$. For `ofNat m` and `negSucc n`: the sum is `subNatNat m (succ n)`, so its negation is `subNatNat (succ n) m`, and $\mathtt{subNatNat}\,\mathrm{zero}\,m + \mathtt{ofNat}\,(\mathrm{succ}\,n) = \mathtt{subNatNat}\,(\mathrm{succ}\,n)\,m$ by part 2 of the subNatNat laws. The case `negSucc m` and `ofNat n` is the same with the roles exchanged. For `negSucc m` and `negSucc n`: $-\mathtt{negSucc}\,(\mathrm{succ}\,(m + n)) = \mathtt{ofNat}\,(\mathrm{succ}\,(\mathrm{succ}\,(m + n)))$, and $\mathtt{ofNat}\,(\mathrm{succ}\,m) + \mathtt{ofNat}\,(\mathrm{succ}\,n) = \mathtt{ofNat}\,(\mathrm{succ}\,m + \mathrm{succ}\,n)$, which is the same.

*Part 4.* By cases on $k$ and the definitions: `negOfNat k · ofNat n = negOfNat (k · n)`, `negOfNat k · negSucc n = ofNat (k · succ n)`, `ofNat n · negOfNat k = negOfNat (n · k)`, `negSucc n · negOfNat k = ofNat (succ n · k)` and `−negOfNat k = ofNat k`; for $k = \mathrm{zero}$ each uses $\mathrm{zero} \cdot n = \mathrm{zero}$. Then in each of the four cases for $a$ and $b$, all three expressions are the same natural number with the same sign. For example, for `negSucc m` and `ofNat n`: $-a \cdot b = \mathtt{ofNat}\,(\mathrm{succ}\,m \cdot n)$, $-(a \cdot b) = -\mathtt{negOfNat}\,(\mathrm{succ}\,m \cdot n) = \mathtt{ofNat}\,(\mathrm{succ}\,m \cdot n)$, and $a \cdot -b = \mathtt{negSucc}\,m \cdot \mathtt{negOfNat}\,n = \mathtt{ofNat}\,(\mathrm{succ}\,m \cdot n)$. The other three cases are computed in the same way.
:::
::::

(thm-zring)=
::::{prf:theorem} $\mathbb Z$ is a commutative ring
:enumerated: false

For all $a, b, c : \mathbb Z$: $+$ and $\cdot$ are associative and commutative, $a + 0 = 0 + a = a$, $-a + a = 0$, $a - b = a + -b$, $a \cdot 1 = 1 \cdot a = a$, $a \cdot 0 = 0 \cdot a = 0$, and $a \cdot (b + c) = a \cdot b + a \cdot c$ and $(a + b) \cdot c = a \cdot c + b \cdot c$.

:::{prf:proof}
:enumerated: false
:class: dropdown

We write $[m, n]$ for `subNatNat m n`. Algebra on natural numbers is [arithmetic on ℕ](#thm-narith), and rewriting uses the [equality laws](#lem-eq). The idea is to show that every integer is some $[m, n]$, and that $+$, $-$ and $\cdot$ act on these as on formal differences $m - n$. Every law then becomes a law of arithmetic on ℕ.

*Every integer is some $[m, n]$.* `negSucc n` is `negOfNat (succ n)`, which is $[\mathrm{zero}, \mathrm{succ}\,n]$ by the [negation laws](#lem-negofnat). For `ofNat m`: $[\mathrm{zero}, \mathrm{zero}] + \mathtt{ofNat}\,m = [\mathrm{zero} + m, \mathrm{zero}]$ by the [subNatNat laws](#lem-subnatnat), the left side is $0 + \mathtt{ofNat}\,m = \mathtt{ofNat}\,(\mathrm{zero} + m)$, and $\mathrm{zero} + m = m$. So `ofNat m` $= [m, \mathrm{zero}]$.

*Addition.* We show $[m, n] + [p, q] = [m + p, n + q]$. If $q - p = \mathrm{zero}$, then $p = q + j$ and $[p, q] = \mathtt{ofNat}\,j$, so the left side is $[m + j, n]$ by the subNatNat laws, which is $[m + j + q, n + q] = [m + p, n + q]$. If $q - p = \mathrm{succ}\,j$, then $q = p + \mathrm{succ}\,j$ and $[p, q] = \mathtt{negSucc}\,j$, so the left side is $[m, n + \mathrm{succ}\,j]$, which is $[m + p, n + \mathrm{succ}\,j + p] = [m + p, n + q]$.

*Negation.* We show $-[m, n] = [n, m]$. If $m = n + j$, then $[m, n] = \mathtt{ofNat}\,j$, and $-\mathtt{ofNat}\,j = \mathtt{negOfNat}\,j = [\mathrm{zero}, j] = [n, n + j]$ by the negation laws and the subNatNat laws. If $n = m + \mathrm{succ}\,j$, then $[m, n] = \mathtt{negSucc}\,j$, and $-\mathtt{negSucc}\,j = \mathtt{ofNat}\,(\mathrm{succ}\,j) = [\mathrm{succ}\,j, \mathrm{zero}] = [\mathrm{succ}\,j + m, \mathrm{zero} + m] = [n, m]$.

*Multiplication.* We show $[m, n] \cdot [p, q] = [m p + n q, m q + n p]$. First, $\mathtt{ofNat}\,k \cdot [p, q] = [k p, k q]$: if $p = q + j$, the left side is $\mathtt{ofNat}\,k \cdot \mathtt{ofNat}\,j = \mathtt{ofNat}\,(k j) = [k j, \mathrm{zero}] = [k j + k q, k q] = [k p, k q]$. If $q = p + \mathrm{succ}\,j$, the left side is $\mathtt{ofNat}\,k \cdot \mathtt{negSucc}\,j = \mathtt{negOfNat}\,(k \cdot \mathrm{succ}\,j) = [\mathrm{zero}, k \cdot \mathrm{succ}\,j] = [k p, k p + k \cdot \mathrm{succ}\,j] = [k p, k q]$, by the negation laws and the subNatNat laws. In the same way, $\mathtt{negSucc}\,k \cdot [p, q] = [\mathrm{succ}\,k \cdot q, \mathrm{succ}\,k \cdot p]$. Now if $m = n + j$, then $[m, n] = \mathtt{ofNat}\,j$, and $[j p, j q] = [j p + (n p + n q), j q + (n q + n p)] = [m p + n q, m q + n p]$. If $n = m + \mathrm{succ}\,i$, then $[m, n] = \mathtt{negSucc}\,i$, and $[\mathrm{succ}\,i \cdot q, \mathrm{succ}\,i \cdot p] = [m p + n q, m q + n p]$ in the same way.

*The laws.* Write $a = [m, n]$, $b = [p, q]$ and $c = [r, s]$. Then $a + b = [m + p, n + q] = [p + m, q + n] = b + a$, and both $(a + b) + c$ and $a + (b + c)$ are $[m + p + r, n + q + s]$. $0 = [\mathrm{zero}, \mathrm{zero}]$, so $a + 0 = [m, n] = a$, and $0 + a = a$ by commutativity. $-a + a = [n + m, m + n]$, which is $0$ by the subNatNat laws, since $n + m = m + n$. $a - b = a + -b$ is the definition of {term}`subtraction <Integer subtraction>`. For multiplication, $1 = [1, \mathrm{zero}]$ and $0 = [\mathrm{zero}, \mathrm{zero}]$, and the formula turns $a \cdot b = b \cdot a$, $(a \cdot b) \cdot c = a \cdot (b \cdot c)$, $a \cdot 1 = a$, $a \cdot 0 = 0$ and the distributive laws into identities between sums of products of natural numbers, which hold by arithmetic on ℕ.
:::
::::

(lem-zpow)=
::::{prf:lemma} Powers on $\mathbb Z$
:enumerated: false

For all $a : \mathbb Z$ and $n : \mathbb N$, $a^{\mathrm{zero}} = 1$ and $a^{\mathrm{succ}\,n} = a^n \cdot a$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By cases on $a$, using the definition of the {term}`power <Integer power>`, and rewriting with the [equality laws](#lem-eq). For `ofNat m`: $\mathtt{ofNat}\,m^{\mathrm{zero}} = \mathtt{ofNat}\,(m^{\mathrm{zero}}) = \mathtt{ofNat}\,1 = 1$, and $\mathtt{ofNat}\,m^{\mathrm{succ}\,n} = \mathtt{ofNat}\,(m^n \cdot m) = \mathtt{ofNat}\,(m^n) \cdot \mathtt{ofNat}\,m$ by the definition of {term}`multiplication <Integer multiplication>`.

For `negSucc a'`, let $k := \mathtt{natAbs}\,(\mathtt{negSucc}\,a') = \mathrm{succ}\,a'$. Since $\mathrm{zero} \% 2 = \mathrm{zero}$, [evaluating if-then-else](#lem-ite) gives $\mathtt{negSucc}\,a'^{\,\mathrm{zero}} = \mathtt{ofNat}\,(k^{\mathrm{zero}}) = 1$. For $\mathrm{succ}\,n$ there are two cases, by [parity of successors](#lem-parity) applied to $n$:

- If $n \% 2 = \mathrm{zero}$, then $\mathrm{succ}\,n \% 2 \ne \mathrm{zero}$, so $\mathtt{negSucc}\,a'^{\,\mathrm{succ}\,n} = -\mathtt{ofNat}\,(k^n \cdot k) = \mathtt{negOfNat}\,(k^n \cdot \mathrm{succ}\,a')$. On the other side, $\mathtt{negSucc}\,a'^{\,n} \cdot \mathtt{negSucc}\,a' = \mathtt{ofNat}\,(k^n) \cdot \mathtt{negSucc}\,a'$, which is the same by the definition of multiplication.
- If $n \% 2 \ne \mathrm{zero}$, then $\mathrm{succ}\,n \% 2 = \mathrm{zero}$, so $\mathtt{negSucc}\,a'^{\,\mathrm{succ}\,n} = \mathtt{ofNat}\,(k^n \cdot k)$. On the other side, $(-\mathtt{ofNat}\,(k^n)) \cdot \mathtt{negSucc}\,a' = -(\mathtt{ofNat}\,(k^n) \cdot \mathtt{negSucc}\,a') = -(-\mathtt{ofNat}\,(k^n \cdot k)) = \mathtt{ofNat}\,(k^n \cdot k)$, by the [negation laws](#lem-negofnat).

The same computations, read with the commutativity and associativity of [ℤ as a commutative ring](#thm-zring) and of [arithmetic on ℕ](#thm-narith), give each equation in the order stated.
:::
::::

(thm-zord)=
::::{prf:theorem} Order on $\mathbb Z$
:enumerated: false

For all $a, b, c : \mathbb Z$: $\le$ is reflexive, transitive, antisymmetric and total, $a < b \leftrightarrow a \le b \land \lnot(b \le a)$, $a \le b$ implies $c + a \le c + b$, $0 \le 1$, $0 \ne 1$, and $0 < a$ and $0 < b$ imply $0 < a \cdot b$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By the recursor of {term}`nonnegativity <Integer nonnegativity>`, `NonNeg x` holds exactly when $x = \mathtt{ofNat}\,n$ for some $n$, so $a \le b$ means $b - a = \mathtt{ofNat}\,n$ for some $n$ ({term}`order <Integer order>`). Algebra on integers uses [ℤ as a commutative ring](#thm-zring) and the [negation laws](#lem-negofnat), in particular $a - b = -(b - a)$, and rewriting uses the [equality laws](#lem-eq).

*Reflexive:* $a - a = 0 = \mathtt{ofNat}\,\mathrm{zero}$. *Transitive:* if $b - a = \mathtt{ofNat}\,m$ and $c - b = \mathtt{ofNat}\,n$, then $c - a = (c - b) + (b - a) = \mathtt{ofNat}\,(n + m)$. *Antisymmetric:* if $b - a = \mathtt{ofNat}\,m$ and $a - b = \mathtt{ofNat}\,n$, then $\mathtt{ofNat}\,n = -\mathtt{ofNat}\,m = \mathtt{negOfNat}\,m$. If $m = \mathrm{succ}\,k$, that says `ofNat n = negSucc k`, which is impossible because [the constructors of ℤ are injective](#lem-intinj). So $m = \mathrm{zero}$, $b - a = 0$, and $b = (b - a) + a = a$. *Total:* $b - a$ is `ofNat n`, and then $a \le b$, or `negSucc n`, and then $a - b = -\mathtt{negSucc}\,n = \mathtt{ofNat}\,(\mathrm{succ}\,n)$, so $b \le a$.

*The strict order.* $a < b$ is $a + 1 \le b$ ({term}`strict order <Integer strict order>`), that is, $b - (a + 1) = \mathtt{ofNat}\,k$ for some $k$. If so, then $b - a = \mathtt{ofNat}\,k + \mathtt{ofNat}\,1 = \mathtt{ofNat}\,(\mathrm{succ}\,k)$, so $a \le b$, and $a - b = -\mathtt{ofNat}\,(\mathrm{succ}\,k) = \mathtt{negSucc}\,k$, which is not nonnegative ([negative integers are not nonnegative](#lem-nonneg)), so $\lnot(b \le a)$. Conversely, let $b - a = \mathtt{ofNat}\,m$ and $\lnot(b \le a)$. If $m = \mathrm{zero}$, then $a - b = 0$ and $b \le a$, which is excluded. So $m = \mathrm{succ}\,k$, and $b - (a + 1) = \mathtt{ofNat}\,(\mathrm{succ}\,k) - 1 = \mathtt{ofNat}\,k$, since $\mathtt{ofNat}\,(\mathrm{succ}\,k) = \mathtt{ofNat}\,k + 1$.

*The rest.* $(c + b) - (c + a) = b - a$, so $a \le b$ implies $c + a \le c + b$. $1 - 0 = \mathtt{ofNat}\,1$, so $0 \le 1$. If $0 = 1$, then `ofNat zero = ofNat (succ zero)`, so $\mathrm{zero} = \mathrm{succ}\,\mathrm{zero}$ because the constructors of ℤ are injective, which is impossible because [succ is injective](#lem-natinj). Finally, $0 < a$ gives $a - 1 = \mathtt{ofNat}\,m$, so $a = \mathtt{ofNat}\,(\mathrm{succ}\,m)$, and in the same way $b = \mathtt{ofNat}\,(\mathrm{succ}\,n)$. Then $a \cdot b = \mathtt{ofNat}\,(\mathrm{succ}\,m \cdot \mathrm{succ}\,n)$, and $\mathrm{succ}\,m \cdot \mathrm{succ}\,n \equiv \mathrm{succ}\,(\mathrm{succ}\,m \cdot n + m)$, so $a \cdot b - 1$ is `ofNat` of a natural number ([arithmetic on ℕ](#thm-narith)), and $0 < a \cdot b$.
:::
::::

(lem-zdiv)=
::::{prf:lemma} Division and natAbs on $\mathbb Z$
:enumerated: false

For all $a, b : \mathbb Z$ and $n : \mathbb N$:

1. if $b \mid a$, then $(a / b) \cdot b = a$;
2. $\mathtt{ofNat}\,n \mid a$ if and only if $n \mid \mathtt{natAbs}\,a$;
3. $\mathtt{natAbs}\,(a \cdot b) = \mathtt{natAbs}\,a \cdot \mathtt{natAbs}\,b$ and $\mathtt{natAbs}\,(-a) = \mathtt{natAbs}\,a$;
4. if $\mathtt{ofNat}\,n \mid a$, then $\mathtt{natAbs}\,(a / \mathtt{ofNat}\,n) = \mathtt{natAbs}\,a / n$;
5. if $\mathtt{natAbs}\,a = \mathrm{zero}$, then $a = 0$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Algebra on natural numbers is [arithmetic on ℕ](#thm-narith), and rewriting uses the [equality laws](#lem-eq).

*Part 3,* by cases on $a$ and $b$, using the definitions of {term}`natAbs <Integer absolute value>`, {term}`multiplication <Integer multiplication>` and {term}`negation <Integer negation>`, and $\mathtt{natAbs}\,(\mathtt{negOfNat}\,k) = k$ (by cases on $k$). For example, $\mathtt{natAbs}\,(\mathtt{ofNat}\,m \cdot \mathtt{negSucc}\,n) = \mathtt{natAbs}\,(\mathtt{negOfNat}\,(m \cdot \mathrm{succ}\,n)) = m \cdot \mathrm{succ}\,n$, and $\mathtt{natAbs}\,(-\mathtt{negSucc}\,n) = \mathtt{natAbs}\,(\mathtt{ofNat}\,(\mathrm{succ}\,n)) = \mathrm{succ}\,n$.

*Part 5.* If $a = \mathtt{ofNat}\,m$, then $m = \mathrm{zero}$ and $a = 0$. If $a = \mathtt{negSucc}\,m$, then $\mathrm{succ}\,m = \mathrm{zero}$, which is impossible because [succ is injective](#lem-natinj).

*A division fact.* For $n = \mathrm{succ}\,k$ and every $i$, $(n \cdot i + k)/n = i$, by induction on $i$ with `Nat.rec`. For $i = \mathrm{zero}$, $n \cdot \mathrm{zero} + k = k < n$, so $k / n = \mathrm{zero}$ by [Nat.mod_eq](#lem-modeq). For $\mathrm{succ}\,i$, $n \cdot \mathrm{succ}\,i + k = (n \cdot i + k) + n$, which is at least $n$ (since $n \le j + n$ for every $j$, by induction on $j$ with `Nat.le.step`), so Nat.mod_eq gives $\mathrm{succ}\,(((n \cdot i + k) + n - n)/n) = \mathrm{succ}\,((n \cdot i + k)/n) = \mathrm{succ}\,i$. Since $n \cdot \mathrm{succ}\,i = \mathrm{succ}\,(n \cdot i + k)$, this says that $(\mathtt{pred}\,(n \cdot \mathrm{succ}\,i))/n = i$.

*Part 1.* Let $a = b \cdot c$, and argue by cases on $b$ and $c$, using the definition of {term}`division <Integer division>`. If $b = \mathtt{ofNat}\,\mathrm{zero}$, then $a = 0$, $a / b = \mathtt{ofNat}\,(\mathrm{zero}/\mathrm{zero}) = 0$, and both sides are $0$. Otherwise let $n := \mathrm{succ}\,k$ be $\mathtt{natAbs}\,b$.

- $b = \mathtt{ofNat}\,n$, $c = \mathtt{ofNat}\,j$: $a = \mathtt{ofNat}\,(n \cdot j)$, and $a / b = \mathtt{ofNat}\,((n \cdot j)/n) = \mathtt{ofNat}\,j$ by part 4 of [division with remainder](#lem-divmod), so $(a / b) \cdot b = \mathtt{ofNat}\,(j \cdot n) = a$.
- $b = \mathtt{ofNat}\,n$, $c = \mathtt{negSucc}\,j$: $a = \mathtt{negOfNat}\,(n \cdot \mathrm{succ}\,j) = \mathtt{negSucc}\,(n \cdot j + k)$, so $a / b = \mathtt{negSucc}\,((n \cdot j + k)/n) = \mathtt{negSucc}\,j$ by the division fact, and $\mathtt{negSucc}\,j \cdot \mathtt{ofNat}\,n = \mathtt{negOfNat}\,(\mathrm{succ}\,j \cdot n) = a$.
- $b = \mathtt{negSucc}\,k$, $c = \mathtt{ofNat}\,j$: $a = \mathtt{negOfNat}\,(n \cdot j)$. If $j = \mathrm{zero}$, then $a = 0$, $a / b = -\mathtt{ofNat}\,(\mathrm{zero}/n) = 0$, and both sides are $0$. If $j = \mathrm{succ}\,i$, then $a = \mathtt{negSucc}\,(n \cdot i + k)$, $a / b = \mathtt{ofNat}\,(\mathrm{succ}\,((n \cdot i + k)/n)) = \mathtt{ofNat}\,(\mathrm{succ}\,i)$, and $\mathtt{ofNat}\,(\mathrm{succ}\,i) \cdot \mathtt{negSucc}\,k = \mathtt{negOfNat}\,(\mathrm{succ}\,i \cdot n) = a$.
- $b = \mathtt{negSucc}\,k$, $c = \mathtt{negSucc}\,j$: $a = \mathtt{ofNat}\,(n \cdot \mathrm{succ}\,j)$, $a / b = -\mathtt{ofNat}\,((n \cdot \mathrm{succ}\,j)/n) = -\mathtt{ofNat}\,(\mathrm{succ}\,j) = \mathtt{negSucc}\,j$, and $\mathtt{negSucc}\,j \cdot \mathtt{negSucc}\,k = \mathtt{ofNat}\,(\mathrm{succ}\,j \cdot n) = a$.

*Part 2.* If $a = \mathtt{ofNat}\,n \cdot c$, then $\mathtt{natAbs}\,a = n \cdot \mathtt{natAbs}\,c$ by part 3. Conversely, let $\mathtt{natAbs}\,a = n \cdot c$. If $a = \mathtt{ofNat}\,m$, then $a = \mathtt{ofNat}\,(n \cdot c) = \mathtt{ofNat}\,n \cdot \mathtt{ofNat}\,c$. If $a = \mathtt{negSucc}\,m$, then $\mathrm{succ}\,m = n \cdot c$, and $a = -\mathtt{ofNat}\,(\mathrm{succ}\,m) = -(\mathtt{ofNat}\,n \cdot \mathtt{ofNat}\,c) = \mathtt{ofNat}\,n \cdot -\mathtt{ofNat}\,c$ by the [negation laws](#lem-negofnat).

*Part 4.* If $n = \mathrm{zero}$, then $a = 0$ (using [ℤ as a commutative ring](#thm-zring)), and both sides are zero. Otherwise part 1 gives $(a / \mathtt{ofNat}\,n) \cdot \mathtt{ofNat}\,n = a$, part 3 gives $\mathtt{natAbs}\,(a / \mathtt{ofNat}\,n) \cdot n = \mathtt{natAbs}\,a$, and part 4 of division with remainder gives $\mathtt{natAbs}\,a / n = \mathtt{natAbs}\,(a / \mathtt{ofNat}\,n)$.
:::
::::

(lem-powcop)=
::::{prf:lemma} Powers and coprimality
:enumerated: false

For all $a : \mathbb Z$ and $d, m, n : \mathbb N$: $\mathtt{natAbs}\,(a^n) = (\mathtt{natAbs}\,a)^n$; if $d \ne \mathrm{zero}$, then $d^n \ne \mathrm{zero}$; and if $m$ and $d$ are {term}`coprime <Coprime>`, then so are $m^n$ and $d^n$.

:::{prf:proof}
:enumerated: false
:class: dropdown

All three are by [induction](#thm-nind) on $n$, rewriting with the [equality laws](#lem-eq).

For the first, $a^{\mathrm{zero}} = 1$ by [powers on ℤ](#lem-zpow), and $\mathtt{natAbs}\,1 = 1 = (\mathtt{natAbs}\,a)^{\mathrm{zero}}$. For the step, $a^{\mathrm{succ}\,n} = a^n \cdot a$, so $\mathtt{natAbs}\,(a^{\mathrm{succ}\,n}) = \mathtt{natAbs}\,(a^n) \cdot \mathtt{natAbs}\,a$ by [division and natAbs on ℤ](#lem-zdiv), which is $(\mathtt{natAbs}\,a)^n \cdot \mathtt{natAbs}\,a \equiv (\mathtt{natAbs}\,a)^{\mathrm{succ}\,n}$.

For the second, $d^{\mathrm{zero}} \equiv 1 \ne \mathrm{zero}$ because [succ is injective](#lem-natinj). For the step, a product $x \cdot y$ with $y = \mathrm{succ}\,y'$ is $x \cdot y' + x$, which is zero only if $x$ is zero ([arithmetic on ℕ](#thm-narith)). So if $d^n \ne \mathrm{zero}$ and $d = \mathrm{succ}\,d'$, then $d^{\mathrm{succ}\,n} = d^n \cdot d \ne \mathrm{zero}$.

For the third, first $m$ and $d^n$ are coprime, by induction on $n$: $\gcd\,m\,1 = 1$ by the [GCD laws](#lem-gcd), and if $m$ is coprime to $d^n$ and to $d$, it is coprime to $d^n \cdot d$ by [coprimality](#lem-gcdfacts). Since $\gcd$ is symmetric (the GCD laws), $d^n$ and $m$ are coprime, and the same induction with $d^n$ in place of $m$ shows that $d^n$ and $m^n$ are coprime. By symmetry again, $m^n$ and $d^n$ are coprime.
:::
::::

The floor function on $\mathbb Q$, below, divides a numerator by a denominator, so it needs to know how far the {term}`integer division` lands below the quotient. Lean's core library proves that through the {term}`integer remainder`.

(lem-zdivle)=
::::{prf:lemma} Int.emod_def, Int.emod_nonneg, Int.emod_lt_of_pos, Int.ediv_mul_le, Int.ediv_le_iff_le_mul
:enumerated: false

For all $a, b, k, x, y : \mathbb Z$:

1. $a \% b = a - b \cdot (a / b)$;
2. if $b \ne 0$, then $0 \le a \% b$, and if $0 < b$, then $a \% b < b$;
3. if $b \ne 0$, then $(a / b) \cdot b \le a$;
4. if $0 < k$, then $x / k \le y$ if and only if $x < y \cdot k + k$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Algebra on integers uses [ℤ as a commutative ring](#thm-zring), algebra on natural numbers uses [arithmetic on ℕ](#thm-narith), rewriting uses the [equality laws](#lem-eq), and order facts on integers come from the [order on ℤ](#thm-zord).

*Part 1.* Lean first proves $a \% b + b \cdot (a / b) = a$, by cases on $a$ and $b$, from the definitions of the {term}`integer remainder` and the {term}`integer division`. With $n := \mathtt{natAbs}\,b$ ({term}`integer absolute value`), $r := m \% n$ and $q := m / n$, we have $r + n \cdot q = m$ by [division with remainder](#lem-divmod). For $a = \mathtt{ofNat}\,m$ and $b = \mathtt{ofNat}\,n$, the sum is $\mathtt{ofNat}\,(r + n \cdot q) = \mathtt{ofNat}\,m$. For $a = \mathtt{ofNat}\,m$ and $b = \mathtt{negSucc}\,k$, $a / b = -\mathtt{ofNat}\,q$, and $b \cdot (-\mathtt{ofNat}\,q) = \mathtt{ofNat}\,(n \cdot q)$ by the [negation laws](#lem-negofnat), so the sum is again $\mathtt{ofNat}\,m$. For $a = \mathtt{negSucc}\,m$ and $b = \mathtt{ofNat}\,n$ with $n \ne \mathrm{zero}$, the remainder is $\mathtt{subNatNat}\,n\,(\mathrm{succ}\,r)$ and $b \cdot (a / b) = \mathtt{ofNat}\,n \cdot \mathtt{negSucc}\,q = \mathtt{negOfNat}\,(n \cdot \mathrm{succ}\,q)$, and the [subNatNat laws](#lem-subnatnat) add these to $\mathtt{subNatNat}\,\mathrm{zero}\,(\mathrm{succ}\,(r + n \cdot q)) = \mathtt{negSucc}\,m$. The case $b = 0$ and the case of two negative integers are the same computations. Subtracting $b \cdot (a / b)$ from both sides gives part 1.

*Part 2.* For $a = \mathtt{ofNat}\,m$, the remainder $\mathtt{ofNat}\,r$ is nonnegative by `NonNeg.mk`, and for $0 < b$ it is below $b = \mathtt{ofNat}\,n$ because $r < n$ by division with remainder, since $n \ne \mathrm{zero}$. For $a = \mathtt{negSucc}\,m$, the remainder is $\mathtt{subNatNat}\,n\,(\mathrm{succ}\,r)$ with $\mathrm{succ}\,r \le n$, because $r < n$. By the definition of the {term}`integer difference of naturals`, it is $\mathtt{ofNat}\,(n - \mathrm{succ}\,r)$, since $\mathrm{succ}\,r - n = \mathrm{zero}$ by the [order on ℕ](#thm-nord). That integer is nonnegative, and below $\mathtt{ofNat}\,n$ because $n - \mathrm{succ}\,r < n$ by part 3 of the order on ℕ.

*Part 3.* $a - (a / b) \cdot b = a \% b$ by part 1, and $0 \le a \% b$ by part 2. By the definition of the {term}`integer order`, $0 \le a - (a / b) \cdot b$ says $(a / b) \cdot b \le a$.

*Part 4.* Write $x = k \cdot (x / k) + x \% k$ with $0 \le x \% k < k$, by parts 1 and 2. If $x / k \le y$, then $x < k \cdot (x / k) + k \le k \cdot y + k$, since multiplying by $0 < k$ keeps $\le$ (the order on ℤ: $k \cdot y - k \cdot (x / k) = k \cdot (y - x / k)$ is a product of a positive and a nonnegative integer). Conversely, if $x < y \cdot k + k$ and not $x / k \le y$, then $y + 1 \le x / k$ by totality, since $y < x / k$ means $y + 1 \le x / k$ by the definition of the {term}`integer strict order`. Then $x \ge k \cdot (x / k) \ge k \cdot (y + 1) = y \cdot k + k$, which contradicts $x < y \cdot k + k$.
:::
::::

(lem-tonat)=
::::{prf:lemma} Int.toNat_le
:enumerated: false

For every integer $a$ and every $n : \mathbb N$, $\mathtt{toNat}\,a \le n$ if and only if $a \le \mathtt{ofNat}\,n$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By cases on $a$, with the definitions of {term}`toNat <Integer to natural number>`, the {term}`integer order`, {term}`integer subtraction` and the {term}`integer difference of naturals`, and with the [equality laws](#lem-eq) for rewriting.

If $a = \mathtt{negSucc}\,m$, then $\mathtt{toNat}\,a = \mathrm{zero} \le n$ by the [order on ℕ](#thm-nord), and $a \le \mathtt{ofNat}\,n$ because $\mathtt{ofNat}\,n - \mathtt{negSucc}\,m = \mathtt{ofNat}\,(n + \mathrm{succ}\,m)$ is nonnegative by `NonNeg.mk`. So both sides hold.

If $a = \mathtt{ofNat}\,m$, then $\mathtt{toNat}\,a = m$, and $\mathtt{ofNat}\,n - \mathtt{ofNat}\,m = \mathtt{subNatNat}\,n\,m$. If $m \le n$, then $m - n = \mathrm{zero}$ (order on ℕ), so $\mathtt{subNatNat}\,n\,m = \mathtt{ofNat}\,(n - m)$, which is nonnegative, and both sides hold. Otherwise $n < m$ by totality, so $m - n = \mathrm{succ}\,k$ for some $k$ (it is not zero, since $m = n + (m - n)$ by the order on ℕ), and $\mathtt{subNatNat}\,n\,m = \mathtt{negSucc}\,k$, which is [not nonnegative](#lem-nonneg). So both sides fail.
:::
::::

## ℚ: Rat (Lean core)

A rational number in Lean is a fraction in lowest terms: an integer numerator, a nonzero natural denominator, and a proof that the two share no factor. Every operation computes a numerator and a denominator and then reduces the fraction, so the proofs about $\mathbb Q$ rest on one fact, [Rat.normalize_eq_iff](#lem-normeq): two fractions reduce to the same rational exactly when their cross products agree.

(def-rat)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational number
```
:::
::::

(lem-ratext)=
::::{prf:lemma} Rat.ext
:enumerated: false

For all $p, q : \mathbb Q$, if $p.\mathrm{num} = q.\mathrm{num}$ and $p.\mathrm{den} = q.\mathrm{den}$, then $p = q$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Write $p = \langle n, d, h, c\rangle$ and $q = \langle n', d', h', c'\rangle$, using the recursor of the {term}`rational numbers <Rational number>`. By part 4 of the [equality laws](#lem-eq), applied along $n = n'$ and $d = d'$, it suffices to treat the case where $n'$ is $n$ and $d'$ is $d$. Then $h$ and $h'$ are proofs of the same proposition $d \ne \mathrm{zero}$, and $c$ and $c'$ are proofs of the same proposition `Nat.Coprime (natAbs n) d`, so they are definitionally equal (proof irrelevance). So $p \equiv q$, and $p = q$ by `Eq.refl`.
:::
::::

(def-normalize)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational normalization
```

`Rat.normalize` supplies the proofs that `maybeNormalize` needs. Let $g := \gcd\,(\mathtt{natAbs}\,n)\,d$. Since $d \ne \mathrm{zero}$, $g \ne \mathrm{zero}$, by the symmetry and part 5 of the [GCD laws](#lem-gcd). The GCD laws give $g \mid \mathtt{natAbs}\,n$ and $g \mid d$, so $\mathtt{ofNat}\,g \mid n$ by [division and natAbs on ℤ](#lem-zdiv). $d / g \ne \mathrm{zero}$ because $(d / g) \cdot g = d$, by [division with remainder](#lem-divmod). And $\mathtt{natAbs}\,(n / \mathtt{ofNat}\,g) = \mathtt{natAbs}\,n / g$, by division and natAbs on ℤ, which is coprime to $d / g$ by [coprimality](#lem-gcdfacts).
:::
::::

(def-rnum)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational numerals
```

`Rat.ofInt z` is a valid rational number because $1 \ne \mathrm{zero}$ and $\gcd\,(\mathtt{natAbs}\,z)\,1 = 1$, by the [GCD laws](#lem-gcd).
:::
::::

The operations compute in lowest terms directly where they can. Each result comes with a proof that it is a fraction in lowest terms, and those proofs are where the number theory of the two previous sections is used.

(def-radd)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational addition
```

The proofs that the results are in lowest terms come from the [GCD laws](#lem-gcd), [coprimality](#lem-gcdfacts), [division and natAbs on ℤ](#lem-zdiv) and [division with remainder](#lem-divmod). For example, when $g = 1$, `a.num` and `b.den` are both coprime to `a.den`, so every common divisor of `a.den` and the numerator `a.num · ofNat b.den + b.num · ofNat a.den` divides a product of numbers coprime to `a.den`, and is $1$. The same holds for `b.den`, so the numerator is coprime to `a.den · b.den`, by coprimality.
:::
::::

(def-rsub)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational subtraction
```

The proofs that the results are in lowest terms are those for {term}`rational addition`, from the [GCD laws](#lem-gcd), [coprimality](#lem-gcdfacts), [division and natAbs on ℤ](#lem-zdiv) and [division with remainder](#lem-divmod).
:::
::::

(def-rneg)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational negation
```

The result is in lowest terms because $\mathtt{natAbs}\,(-n) = \mathtt{natAbs}\,n$, by [division and natAbs on ℤ](#lem-zdiv).
:::
::::

(def-rmul)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational multiplication
```

Dividing first keeps the numbers small. The result is in lowest terms by the [GCD laws](#lem-gcd), [coprimality](#lem-gcdfacts), [division and natAbs on ℤ](#lem-zdiv) and [division with remainder](#lem-divmod): after dividing by $g_1$ and $g_2$, each factor of the numerator is coprime to each factor of the denominator.
:::
::::

(def-rinv)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational inverse
```

The results are valid rationals: $\mathtt{natAbs}\,(a.\mathrm{num}) \ne \mathrm{zero}$ when $a.\mathrm{num} < 0$ or $0 < a.\mathrm{num}$, by the [order on ℤ](#thm-zord) and part 5 of [division and natAbs on ℤ](#lem-zdiv), and `a.den` and `natAbs a.num` are coprime by the symmetry in the [GCD laws](#lem-gcd), since $\mathtt{natAbs}\,(-\mathtt{ofNat}\,d) = d$.
:::
::::

(def-rdiv)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational division
```
:::
::::

(def-rpow)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational power
```

The result is a valid rational by [powers and coprimality](#lem-powcop): $d^n \ne \mathrm{zero}$, and $\mathtt{natAbs}\,(n^k) = (\mathtt{natAbs}\,n)^k$ is coprime to $d^k$.
:::
::::

(def-rblt)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational boolean order
```
:::
::::

(def-rle)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational order
```
:::
::::

(def-rdec)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational decidable order
```

For equality, the decision is correct by [Rat.ext](#lem-ratext) when both fields agree, and by part 3 of the [equality laws](#lem-eq) when one of them differs, since equal rationals have equal fields.
:::
::::

(def-qfloorfn)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational floor
```
:::
::::

(lem-normeq)=
::::{prf:lemma} Rat.normalize_eq_iff
:enumerated: false

For all integers $n_1, n_2, n$ and nonzero natural numbers $d_1, d_2, d$: `normalize n₁ d₁ = normalize n₂ d₂` if and only if $n_1 \cdot \mathtt{ofNat}\,d_2 = n_2 \cdot \mathtt{ofNat}\,d_1$. If $\mathtt{natAbs}\,n$ and $d$ are {term}`coprime <Coprime>`, then `normalize n d` is $\langle n, d\rangle$, the rational with numerator $n$ and denominator $d$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Rewriting uses the [equality laws](#lem-eq), algebra on integers uses [ℤ as a commutative ring](#thm-zring), and algebra on natural numbers uses [arithmetic on ℕ](#thm-narith). We use `ofNat (x · y) = ofNat x · ofNat y`, which is the definition of {term}`integer multiplication`.

*The second claim.* If $\gcd\,(\mathtt{natAbs}\,n)\,d = 1$, then `maybeNormalize` returns $\langle n, d\rangle$, by [evaluating if-then-else](#lem-ite).

*The fractions.* Let $g_i := \gcd\,(\mathtt{natAbs}\,n_i)\,d_i$, which is not zero since $d_i \ne \mathrm{zero}$ ([GCD laws](#lem-gcd)). In both cases of `maybeNormalize`, `normalize nᵢ dᵢ` has numerator $N_i := n_i / \mathtt{ofNat}\,g_i$ and denominator $D_i := d_i / g_i$: when $g_i = 1$, $n_i / 1 = n_i$ and $d_i / 1 = d_i$, by [division and natAbs on ℤ](#lem-zdiv) and [division with remainder](#lem-divmod). Since $g_i$ divides $\mathtt{natAbs}\,n_i$ and $d_i$, we get $n_i = N_i \cdot \mathtt{ofNat}\,g_i$ and $d_i = D_i \cdot g_i$, by the same two lemmas. And $\mathtt{natAbs}\,N_i$ and $D_i$ are coprime, because `normalize nᵢ dᵢ` is a rational number.

*From left to right.* Equal rationals have equal numerators and denominators, by part 3 of the equality laws, so $N_1 = N_2$ and $D_1 = D_2$. Then $n_1 \cdot \mathtt{ofNat}\,d_2 = N_1 \cdot \mathtt{ofNat}\,(g_1 \cdot D_2 \cdot g_2) = N_2 \cdot \mathtt{ofNat}\,(g_2 \cdot D_1 \cdot g_1) = n_2 \cdot \mathtt{ofNat}\,d_1$.

*From right to left.* From $n_1 \cdot \mathtt{ofNat}\,d_2 = n_2 \cdot \mathtt{ofNat}\,d_1$ we get $N_1 \cdot \mathtt{ofNat}\,(D_2 \cdot G) = N_2 \cdot \mathtt{ofNat}\,(D_1 \cdot G)$ with $G := g_1 \cdot g_2$, which is not zero: a product $x \cdot \mathrm{succ}\,y = x \cdot y + x$ is zero only if $x$ is. Taking `natAbs` (division and natAbs on ℤ) gives $\mathtt{natAbs}\,N_1 \cdot D_2 \cdot G = \mathtt{natAbs}\,N_2 \cdot D_1 \cdot G$, and cancelling $G$ by part 4 of division with remainder gives $\mathtt{natAbs}\,N_1 \cdot D_2 = \mathtt{natAbs}\,N_2 \cdot D_1$. So $D_1$ divides $\mathtt{natAbs}\,N_1 \cdot D_2$ and is coprime to $\mathtt{natAbs}\,N_1$ (the symmetry in the GCD laws), hence $D_1 \mid D_2$ by [coprimality](#lem-gcdfacts). In the same way $D_2 \mid D_1$. Writing $D_2 = D_1 \cdot u$ and $D_1 = D_2 \cdot v$, we get $D_1 \cdot 1 = D_1 \cdot (u \cdot v)$, so $u \cdot v = 1$ by part 4 of division with remainder, and then $u = 1$, since $u = \mathrm{zero}$ would give $\mathrm{zero} = 1$ and $u = \mathrm{succ}\,(\mathrm{succ}\,w)$ would make $u \cdot v$ a successor of a successor or zero ([succ is injective](#lem-natinj)). So $D_1 = D_2 =: D$.

Then $N_1 \cdot \mathtt{ofNat}\,k = N_2 \cdot \mathtt{ofNat}\,k$ with $k := D \cdot G \ne \mathrm{zero}$, so $(N_1 - N_2) \cdot \mathtt{ofNat}\,k = 0$, and $\mathtt{natAbs}\,(N_1 - N_2) \cdot k = \mathrm{zero}$. Since $k$ is a successor, $\mathtt{natAbs}\,(N_1 - N_2) = \mathrm{zero}$, so $N_1 - N_2 = 0$ by division and natAbs on ℤ, and $N_1 = N_2$. The two rationals have the same numerator and denominator, so they are equal by [Rat.ext](#lem-ratext).
:::
::::

(lem-rdef)=
::::{prf:lemma} The operations of $\mathbb Q$ by normalize
:enumerated: false

For all $a, b : \mathbb Q$, with $n$ written for `ofNat n`:

- $a + b =$ `normalize (a.num · b.den + b.num · a.den) (a.den · b.den)`;
- $a - b =$ `normalize (a.num · b.den − b.num · a.den) (a.den · b.den)`;
- $a \cdot b =$ `normalize (a.num · b.num) (a.den · b.den)`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $N$ and $D$ be the numerator and denominator on the right. Each operation returns a rational number, which is in lowest terms, so it is `normalize` of its own numerator and denominator by [Rat.normalize_eq_iff](#lem-normeq). By Rat.normalize_eq_iff again, it then suffices to check one equation between cross products of integers. Algebra on integers and natural numbers uses [ℤ as a commutative ring](#thm-zring) and [arithmetic on ℕ](#thm-narith), with $\mathtt{ofNat}\,(x \cdot y) = \mathtt{ofNat}\,x \cdot \mathtt{ofNat}\,y$.

*Addition.* Let $g := \gcd\,a.\mathrm{den}\,b.\mathrm{den}$, which divides both denominators by the [GCD laws](#lem-gcd). If $g = 1$, then by [evaluating if-then-else](#lem-ite) $a + b = \langle N, D\rangle$, and there is nothing to check. Otherwise $a + b$ is `maybeNormalize N' D' g₁` with $N' := a.\mathrm{num} \cdot (b.\mathrm{den}/g) + b.\mathrm{num} \cdot (a.\mathrm{den}/g)$ and $D' := (a.\mathrm{den}/g) \cdot b.\mathrm{den}$, and $g_1 := \gcd\,(\mathtt{natAbs}\,N')\,g$. Its numerator and denominator are $N'/g_1$ and $D'/g_1$, in both cases of `maybeNormalize`, by [division and natAbs on ℤ](#lem-zdiv). By part 1 of division and natAbs on ℤ, $(x/g) \cdot g = x$ when $g \mid x$, so $N' \cdot g = N$ and $D' \cdot g = D$. Also $g_1$ divides $N'$ and $g$, and $g$ divides $D'$ (it divides $b.\mathrm{den}$), so $N' = A \cdot g_1$ and $D' = B \cdot g_1$ for some $A$ and $B$. Then the cross products agree: $(N'/g_1) \cdot D = A \cdot B \cdot g_1 \cdot g = N \cdot (D'/g_1)$.

*Subtraction* is the same, with $-$ in place of $+$ in the numerators.

*Multiplication.* With $g_1 := \gcd\,(\mathtt{natAbs}\,a.\mathrm{num})\,b.\mathrm{den}$ and $g_2 := \gcd\,(\mathtt{natAbs}\,b.\mathrm{num})\,a.\mathrm{den}$, write $a.\mathrm{num} = A \cdot g_1$, $b.\mathrm{den} = B' \cdot g_1$, $b.\mathrm{num} = B \cdot g_2$ and $a.\mathrm{den} = A' \cdot g_2$ (the GCD laws and division and natAbs on ℤ). Then $a \cdot b$ has numerator $A \cdot B$ and denominator $A' \cdot B'$, and $(A \cdot B) \cdot D = A B A' B' g_1 g_2 = N \cdot (A' \cdot B')$.
:::
::::

(lem-rblt)=
::::{prf:lemma} Rat.blt compares cross products
:enumerated: false

For all $a, b : \mathbb Q$, integers $n$ and nonzero natural numbers $d$:

1. `Rat.blt a b = true` if and only if $a.\mathrm{num} \cdot b.\mathrm{den} < b.\mathrm{num} \cdot a.\mathrm{den}$;
2. $a \le b$ if and only if $0 \le (b - a).\mathrm{num}$;
3. $0 \le (\mathtt{normalize}\ n\ d).\mathrm{num}$ if and only if $0 \le n$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Order facts on integers are from the [order on ℤ](#thm-zord), algebra from [ℤ as a commutative ring](#thm-zring), and rewriting uses the [equality laws](#lem-eq). Denominators are written as integers. We use three sign rules, for an integer $x$ and a natural number $d \ne \mathrm{zero}$: $x < 0$ implies $x \cdot d < 0$, $0 \le x$ implies $0 \le x \cdot d$, and $0 < x$ implies $0 < x \cdot d$. They follow from $0 < d$ and "$0 < a$ and $0 < b$ imply $0 < a \cdot b$" in the order on ℤ, applied to $x$ or to $-x$, with $(-x) \cdot d = -(x \cdot d)$.

*Part 1.* By [evaluating if-then-else](#lem-ite) in each branch of the definition of {term}`Rat.blt <Rational Boolean order>`, using that `decide p = true` exactly when $p$ holds (the definition of a {term}`decidable proposition <Decidable proposition>`), and that `x && y = true` exactly when both are `true`:

- If $a.\mathrm{num} < 0 \le b.\mathrm{num}$, the result is `true`, and $a.\mathrm{num} \cdot b.\mathrm{den} < 0 \le b.\mathrm{num} \cdot a.\mathrm{den}$ by the sign rules.
- If $a.\mathrm{num} = 0$, the result decides $0 < b.\mathrm{num}$, and $0 = 0 \cdot b.\mathrm{den} < b.\mathrm{num} \cdot a.\mathrm{den}$ holds exactly when $0 < b.\mathrm{num}$, by the sign rules and totality.
- If $0 < a.\mathrm{num}$ and $b.\mathrm{num} \le 0$, the result is `false`, and $b.\mathrm{num} \cdot a.\mathrm{den} \le 0 < a.\mathrm{num} \cdot b.\mathrm{den}$, so the inequality fails.
- Otherwise the result decides $a.\mathrm{num} \cdot b.\mathrm{den} < b.\mathrm{num} \cdot a.\mathrm{den}$ directly.

*Part 3.* `normalize n d` has numerator $n / \mathtt{ofNat}\,g$ with $g := \gcd\,(\mathtt{natAbs}\,n)\,d \ne \mathrm{zero}$, in both cases of `maybeNormalize`, and $n = (n / \mathtt{ofNat}\,g) \cdot g$ by [division and natAbs on ℤ](#lem-zdiv). By totality, $0 \le n / g$ or $n / g < 0$, and the sign rules give $0 \le n$ in the first case and $n < 0$, so $\lnot(0 \le n)$, in the second.

*Part 2.* By the definition of the {term}`order <Rational order>`, $a \le b$ is `Rat.blt b a = false`, which holds exactly when `Rat.blt b a ≠ true`. By part 1, that is $\lnot(b.\mathrm{num} \cdot a.\mathrm{den} < a.\mathrm{num} \cdot b.\mathrm{den})$, which is $a.\mathrm{num} \cdot b.\mathrm{den} \le b.\mathrm{num} \cdot a.\mathrm{den}$ by totality and the description of $<$, and so $0 \le b.\mathrm{num} \cdot a.\mathrm{den} - a.\mathrm{num} \cdot b.\mathrm{den}$, adding $-(a.\mathrm{num} \cdot b.\mathrm{den})$ to both sides. By [the operations of ℚ by normalize](#lem-rdef), $b - a$ is `normalize` of that difference, so part 3 finishes the proof.
:::
::::

(thm-qring)=
::::{prf:theorem} $\mathbb Q$ is a commutative ring
:enumerated: false

For all $a, b, c, q : \mathbb Q$, integers $x, y$ and $n : \mathbb N$: $+$ and $\cdot$ are associative and commutative, $a + 0 = 0 + a = a$, $-a + a = 0$, $a - b = a + -b$, $a \cdot 1 = 1 \cdot a = a$, $a \cdot 0 = 0 \cdot a = 0$, $\cdot$ distributes over $+$ on both sides, $\mathtt{ofInt}\,(x + y) = \mathtt{ofInt}\,x + \mathtt{ofInt}\,y$, $\mathtt{ofInt}\,(-x) = -\mathtt{ofInt}\,x$, $\mathtt{ofInt}\,1 = 1$, $q^{\mathrm{zero}} = 1$ and $q^{\mathrm{succ}\,n} = q^n \cdot q$.

:::{prf:proof}
:enumerated: false
:class: dropdown

We write $[n, d]$ for `normalize n d`. Rewriting uses the [equality laws](#lem-eq), and algebra on integers uses [ℤ as a commutative ring](#thm-zring).

*Every rational is $[q.\mathrm{num}, q.\mathrm{den}]$,* by the second part of [Rat.normalize_eq_iff](#lem-normeq), since $q$ is in lowest terms. If also $q = [n, d]$, then $q.\mathrm{num} \cdot d = n \cdot q.\mathrm{den}$, by the first part.

*The operations on representatives.* If $q = [n, d]$ and $r = [m, e]$, then $q + r = [n e + m d, d e]$. Indeed, $q + r = [q.\mathrm{num} \cdot r.\mathrm{den} + r.\mathrm{num} \cdot q.\mathrm{den},\ q.\mathrm{den} \cdot r.\mathrm{den}]$ by [the operations of ℚ by normalize](#lem-rdef), and the cross products of the two fractions agree once $q.\mathrm{num} \cdot d = n \cdot q.\mathrm{den}$ and $r.\mathrm{num} \cdot e = m \cdot r.\mathrm{den}$ are used, so Rat.normalize_eq_iff gives the claim. In the same way $q \cdot r = [n m, d e]$, $q - r = [n e - m d, d e]$, and $-q = [-n, d]$, since $-q = \langle -q.\mathrm{num}, q.\mathrm{den}\rangle$.

*The ring laws.* Write $a = [a.\mathrm{num}, a.\mathrm{den}]$ and so on. Each side of each law is then $[N, D]$ for integer expressions $N$ and $D$ computed by the rules above, and by Rat.normalize_eq_iff the law holds once the two cross products $N \cdot D' = N' \cdot D$ agree, which is an identity in ℤ. For example, $(a + b) + c$ and $a + (b + c)$ are both $[a_n b_d c_d + b_n a_d c_d + c_n a_d b_d,\ a_d b_d c_d]$, with $a_n := a.\mathrm{num}$ and $a_d := a.\mathrm{den}$. For $-a + a = 0$: $-a + a = [(-a_n) a_d + a_n a_d, a_d a_d] = [0, a_d a_d] = [0, 1] = 0$, since $(-a_n) a_d = -(a_n a_d)$ by the [negation laws](#lem-negofnat) and $0 \cdot 1 = 0 \cdot (a_d a_d)$. The laws with $0 = [0, 1]$ and $1 = [1, 1]$ are the same, and $a - b = a + -b$ holds because both are $[a_n b_d - b_n a_d, a_d b_d]$.

*ofInt.* $\mathtt{ofInt}\,x = \langle x, 1\rangle = [x, 1]$, so $\mathtt{ofInt}\,x + \mathtt{ofInt}\,y = [x \cdot 1 + y \cdot 1, 1 \cdot 1] = [x + y, 1] = \mathtt{ofInt}\,(x + y)$. $-\mathtt{ofInt}\,x = \langle -x, 1\rangle = \mathtt{ofInt}\,(-x)$, and $\mathtt{ofInt}\,1 = 1$ by the definition of the {term}`numerals <Rational numerals>`.

*Powers.* $q^{\mathrm{zero}} = \langle q_n^{\mathrm{zero}}, q_d^{\mathrm{zero}}\rangle$ has numerator $1$ by [powers on ℤ](#lem-zpow) and denominator $1$ by the definition of {term}`powers on ℕ <Natural number power>`, so it is $1$ by [Rat.ext](#lem-ratext). $q^{\mathrm{succ}\,n} = \langle q_n^n \cdot q_n,\ q_d^n \cdot q_d\rangle$ by powers on ℤ, and $q^n \cdot q = [q_n^n \cdot q_n,\ q_d^n \cdot q_d]$ by the operations of ℚ by normalize, which is the same rational by the second part of Rat.normalize_eq_iff, because $q^{\mathrm{succ}\,n}$ is in lowest terms.
:::
::::

(thm-qfield)=
::::{prf:theorem} $\mathbb Q$ is a field
:enumerated: false

For all $a, b, q : \mathbb Q$: $0 \ne 1$, $a \ne 0$ implies $a \cdot a^{-1} = 1$, $0^{-1} = 0$, $a / b = a \cdot b^{-1}$, and $q = \mathtt{ofInt}\,(q.\mathrm{num}) / \mathtt{natCast}\,(q.\mathrm{den})$.

:::{prf:proof}
:enumerated: false
:class: dropdown

We write $[n, d]$ for `normalize n d`. Rewriting uses the [equality laws](#lem-eq), and order facts on integers are from the [order on ℤ](#thm-zord).

*$0 \ne 1$.* $0 = \langle 0, 1\rangle$ and $1 = \langle 1, 1\rangle$ have different numerators, `ofNat zero` and `ofNat (succ zero)`. These differ because [the constructors of ℤ are injective](#lem-intinj) and $\mathrm{zero} \ne \mathrm{succ}\,\mathrm{zero}$, by [succ is injective](#lem-natinj). Equal rationals have equal numerators, by part 3 of the equality laws, so $0 \ne 1$.

*$0^{-1} = 0$.* The numerator of $0$ is $0$, and neither $0 < 0$ nor $0 < 0$ holds, so the definition of the {term}`inverse <Rational inverse>` returns $0$, by [evaluating if-then-else](#lem-ite).

*$a \cdot a^{-1} = 1$.* First, $a.\mathrm{num} \ne 0$: otherwise $a = [0, a.\mathrm{den}] = [0, 1] = 0$ by [Rat.normalize_eq_iff](#lem-normeq). So $a.\mathrm{num} < 0$ or $0 < a.\mathrm{num}$, by totality. Let $m := \mathtt{natAbs}\,(a.\mathrm{num})$. If $a.\mathrm{num} < 0$, then $a.\mathrm{num}$ is `negSucc k` (since $0 \le \mathtt{ofNat}\,k$), so $a.\mathrm{num} = -\mathtt{ofNat}\,m$, and $a^{-1} = \langle -\mathtt{ofNat}\,a.\mathrm{den}, m\rangle$. By [the operations of ℚ by normalize](#lem-rdef), $a \cdot a^{-1} = [(-\mathtt{ofNat}\,m) \cdot (-\mathtt{ofNat}\,a.\mathrm{den}),\ a.\mathrm{den} \cdot m] = [\mathtt{ofNat}\,(a.\mathrm{den} \cdot m),\ a.\mathrm{den} \cdot m]$, using [ℤ as a commutative ring](#thm-zring). That is $[1, 1] = 1$ by Rat.normalize_eq_iff, since $\mathtt{ofNat}\,(a.\mathrm{den} \cdot m) \cdot 1 = 1 \cdot \mathtt{ofNat}\,(a.\mathrm{den} \cdot m)$. If $0 < a.\mathrm{num}$, the same computation works with $a.\mathrm{num} = \mathtt{ofNat}\,m$ and $a^{-1} = \langle \mathtt{ofNat}\,a.\mathrm{den}, m\rangle$.

*$a / b = a \cdot b^{-1}$* is the definition of {term}`division <Rational division>`.

*$q = \mathtt{ofInt}\,(q.\mathrm{num}) / \mathtt{natCast}\,(q.\mathrm{den})$.* $\mathtt{natCast}\,(q.\mathrm{den}) = \langle \mathtt{ofNat}\,q.\mathrm{den}, 1\rangle$, and $0 < \mathtt{ofNat}\,q.\mathrm{den}$ because $q.\mathrm{den} \ne \mathrm{zero}$. So its inverse is $\langle 1, q.\mathrm{den}\rangle$, by evaluating if-then-else. Then $\mathtt{ofInt}\,(q.\mathrm{num}) \cdot \langle 1, q.\mathrm{den}\rangle = [q.\mathrm{num} \cdot 1,\ 1 \cdot q.\mathrm{den}] = [q.\mathrm{num}, q.\mathrm{den}] = q$, by the operations of ℚ by normalize, [ℚ as a commutative ring](#thm-qring) for the algebra, and Rat.normalize_eq_iff.
:::
::::

(thm-qord)=
::::{prf:theorem} Order on $\mathbb Q$
:enumerated: false

For all $a, b, c : \mathbb Q$: $\le$ is reflexive, transitive, antisymmetric and total, $a < b \leftrightarrow a \le b \land \lnot(b \le a)$, $c + a \le c + b \leftrightarrow a \le b$, $0 \le 1$, and $0 \le a$ and $0 \le b$ imply $0 \le a \cdot b$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Write $a_n := a.\mathrm{num}$ and $a_d := \mathtt{ofNat}\,(a.\mathrm{den})$, which is positive. Order facts on integers are from the [order on ℤ](#thm-zord), algebra from [ℤ as a commutative ring](#thm-zring), and rewriting uses the [equality laws](#lem-eq). By the definition of the {term}`order <Rational order>` and [Rat.blt compares cross products](#lem-rblt), with totality and the description of $<$ in ℤ,

$$a \le b \iff a_n b_d \le b_n a_d, \qquad a < b \iff a_n b_d < b_n a_d.$$

In ℤ, multiplying by a positive integer keeps $\le$, and cancelling a positive factor keeps it too: if $x c \le y c$ with $0 < c$ and $y < x$, then $0 < (x - y) \cdot c$, which contradicts $x c \le y c$.

*Reflexive and total* follow from reflexivity and totality in ℤ. *Transitive:* from $a_n b_d \le b_n a_d$ and $b_n c_d \le c_n b_d$, multiplying by $c_d$ and by $a_d$ gives $a_n c_d b_d \le b_n a_d c_d \le c_n a_d b_d$, and cancelling $b_d$ gives $a_n c_d \le c_n a_d$. *Antisymmetric:* $a_n b_d = b_n a_d$ gives $a = $ `normalize a.num a.den` $=$ `normalize b.num b.den` $= b$ by [Rat.normalize_eq_iff](#lem-normeq). *The strict order* follows from the description of $<$ in ℤ, applied to the cross products.

*Translation.* By Rat.blt compares cross products, $c + a \le c + b$ holds exactly when $0 \le ((c + b) - (c + a)).\mathrm{num}$, and $(c + b) - (c + a) = b - a$ by [ℚ as a commutative ring](#thm-qring), so it holds exactly when $a \le b$.

*$0 \le 1$:* $0 \cdot 1 \le 1 \cdot 1$. *Products:* $0 \le a$ holds exactly when $0 \le a_n$. By [the operations of ℚ by normalize](#lem-rdef), $a \cdot b$ is `normalize (aₙ · bₙ) (a.den · b.den)`, whose numerator is nonnegative exactly when $0 \le a_n b_n$, by Rat.blt compares cross products. If $a_n = \mathtt{ofNat}\,x$ and $b_n = \mathtt{ofNat}\,y$, then $a_n b_n = \mathtt{ofNat}\,(x y) \ge 0$. So $0 \le a \cdot b$.
:::
::::

(lem-qfloor)=
::::{prf:lemma} Rat.le_floor_iff
:enumerated: false

For every integer $z$ and every $q : \mathbb Q$, $z \le$ `Rat.floor q` if and only if $\mathtt{ofInt}\,z \le q$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Rewriting uses the [equality laws](#lem-eq), algebra uses [ℤ as a commutative ring](#thm-zring) and [arithmetic on ℕ](#thm-narith), and order facts on integers come from the [order on ℤ](#thm-zord). Let $d := \mathtt{ofNat}\,q.\mathrm{den}$, which is positive since $q.\mathrm{den} \ne \mathrm{zero}$.

First, `Rat.floor q` $= q.\mathrm{num} / d$ (`Rat.floor_def`). If $q.\mathrm{den} = 1$, the {term}`rational floor` is $q.\mathrm{num}$ by [evaluating if-then-else](#lem-ite), and $x / \mathtt{ofNat}\,1 = x$ for every integer $x$, by the definition of {term}`integer division` and $m / 1 = m$ ([division with remainder](#lem-divmod), with $1 \cdot m = m$). Otherwise the rational floor is $q.\mathrm{num} / d$ by evaluating if-then-else.

Next, $\mathtt{ofInt}\,z = \langle z, 1\rangle$, and by [Rat.blt](#lem-rblt) a comparison $r \le s$ of rationals holds exactly when $r.\mathrm{num} \cdot s.\mathrm{den} \le s.\mathrm{num} \cdot r.\mathrm{den}$ (`Rat.le_iff`). So $\mathtt{ofInt}\,z \le q$ says $z \cdot d \le q.\mathrm{num}$.

If $z \le q.\mathrm{num} / d$, then $z \cdot d \le (q.\mathrm{num} / d) \cdot d \le q.\mathrm{num}$, by multiplying by $d > 0$ and by part 3 of [Int.ediv_mul_le](#lem-zdivle). Conversely, if $z \cdot d \le q.\mathrm{num}$ but not $z \le q.\mathrm{num} / d$, then $q.\mathrm{num} / d \le z - 1$ by totality, so $q.\mathrm{num} < (z - 1) \cdot d + d = z \cdot d$ by part 4 of Int.ediv_le_iff_le_mul, which contradicts $z \cdot d \le q.\mathrm{num}$.
:::
::::

## Algebra, order and completeness classes (Mathlib)

Mathlib states "$\alpha$ is a commutative ring" or "$\alpha$ is a linear order" as a class: a structure whose fields are the operations and the proofs of their laws. In Mathlib each class is assembled from many small classes, such as `AddCommGroup` and `CommMonoid` for a ring, and the definitions below list only the fields that the assembled class ends up with. A type becomes a ring or an order by an instance of the class, and the next sections give the instances for $\mathbb N$, $\mathbb Z$ and $\mathbb Q$. The lemmas of this section hold in every type with the stated classes, and their proofs use only the laws that the classes provide.

(def-commring)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-commutative ring
```
:::
::::

(def-nnrat)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-nonnegative rational
```
:::
::::

(def-field)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-field)
:::
::::

(def-linord)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-linear order
```
:::
::::

(def-isor)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-strict ordered ring
```
:::
::::

Most of the laws of a strict ordered ring follow from the ring laws and the order laws. The lemma below reduces them to four facts, which is how both $\mathbb Q$ and $\mathbb R$ are shown to be strict ordered rings.

(lem-ofmulpos)=
::::{prf:lemma} IsStrictOrderedRing.of_mul_pos
:enumerated: false

Let $\alpha$ be a {term}`commutative ring` with an order satisfying the laws of a {term}`linear order`. If $a \le b \to c + a \le c + b$, $0 \le 1$, $\exists\,a\,b, a \ne b$, and $0 < a \to 0 < b \to 0 < a \cdot b$ for all $a, b, c : \alpha$, then $\alpha$ is a {term}`strict ordered ring`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Three of the six laws of a strict ordered ring are among the hypotheses. Algebra uses the laws of a commutative ring, and rewriting uses the [equality laws](#lem-eq).

*$c + a \le c + b \to a \le b$.* Adding $-c$ on the left gives $-c + (c + a) \le -c + (c + b)$, and $-c + (c + a) = (-c + c) + a = 0 + a = a$, and likewise for $b$.

*Differences.* For all $x, y$: $x \le y$ holds exactly when $0 \le y - x$, adding $-x$ in one direction and $x$ in the other, using the previous step. So $x < y$, which is $x \le y \land \lnot(y \le x)$, holds exactly when $0 \le y - x$ and $\lnot(y - x \le 0)$, that is, when $0 < y - x$.

*$0 < a \to b < c \to a \cdot b < a \cdot c$.* From $b < c$ we get $0 < c - b$, so the last hypothesis gives $0 < a \cdot (c - b) = a \cdot c - a \cdot b$, and so $a \cdot b < a \cdot c$ by the previous step. The law $b \cdot a < c \cdot a$ follows by commutativity of $\cdot$.
:::
::::

(def-pord)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-partial order
```
:::
::::

(def-lattice)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-lattice)
:::
::::

A linear order is a lattice, with the maximum as join and the minimum as meet, by the lemma below.

(lem-maxmin)=
::::{prf:lemma} le_max_left, le_max_right, max_le, max_lt, min_le_left, min_le_right, le_min, max_min_distrib_left
:enumerated: false

In a {term}`linear order`, for all $a, b, c$: $a \le \max a\,b$, $b \le \max a\,b$, $a \le c \to b \le c \to \max a\,b \le c$, $a < c \to b < c \to \max a\,b < c$, $\min a\,b \le a$, $\min a\,b \le b$, $a \le b \to a \le c \to a \le \min b\,c$, and $\max a\,(\min b\,c) = \min\,(\max a\,b)\,(\max a\,c)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By the definition of a linear order, $\max a\,b$ is `if a ≤ b then b else a`, and $\min a\,b$ is `if a ≤ b then a else b`. We argue by cases on whether $a \le b$, and use [evaluating if-then-else](#lem-ite) to replace $\max$ and $\min$ by one of their arguments, rewriting with the [equality laws](#lem-eq).

If $a \le b$, then $\max a\,b = b$ and $\min a\,b = a$. So $a \le \max a\,b$ is $a \le b$, $b \le \max a\,b$ is reflexivity, and $\max a\,b \le c$ and $\max a\,b < c$ are the hypotheses on $b$. Also $\min a\,b \le a$ is reflexivity, and $\min a\,b \le b$ is $a \le b$.

If $\lnot(a \le b)$, then $b \le a$ by totality, $\max a\,b = a$ and $\min a\,b = b$. So $a \le \max a\,b$ is reflexivity, $b \le \max a\,b$ is $b \le a$, and $\max a\,b \le c$ and $\max a\,b < c$ are the hypotheses on $a$. Also $\min a\,b \le a$ is $b \le a$, and $\min a\,b \le b$ is reflexivity.

For `le_min`, $\min b\,c$ is $b$ or $c$, by the same two cases applied to $b$ and $c$, and $a$ is below both.

For `max_min_distrib_left`, take the cases $b \le c$ and $c \le b$ given by totality. If $b \le c$, then $\min b\,c = b$, and $\max a\,b \le \max a\,c$, since $a \le \max a\,c$ and $b \le c \le \max a\,c$; so both sides are $\max a\,b$. The case $c \le b$ is the same with $b$ and $c$ exchanged.
:::
::::

(lem-dense)=
::::{prf:lemma} le_of_forall_gt_imp_ge_of_dense, le_of_forall_lt_imp_le_of_dense, eq_of_le_of_forall_lt_imp_le_of_dense
:enumerated: false

Let $\alpha$ be a {term}`field` with a {term}`linear order` that is a {term}`strict ordered ring`. For all $a, b : \alpha$: if $a \le c$ for every $c$ with $b < c$, then $a \le b$; if $c \le b$ for every $c$ with $c < a$, then $a \le b$; and if $b \le a$ and $a \le c$ for every $c$ with $b < c$, then $a = b$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Rewriting uses the {term}`equality <Equality>` laws of the kernel. Mathlib proves the three in every densely ordered linear order. A field with these classes is densely ordered: if $b < a$, then $c := (a + b) / 2$, with $2 := 1 + 1 > 0$, has $b < c < a$, since translation gives $b + b < a + b < a + a$, that is, $2 \cdot b < a + b < 2 \cdot a$, and multiplying by $2^{-1} > 0$ keeps $<$.

*The first.* Suppose that $\lnot(a \le b)$. Then $b < a$ by totality, and $c$ as above has $b < c < a$. The hypothesis gives $a \le c$, which contradicts $c < a$. *The second* is the same with the order reversed: if $b < a$, then $c$ has $c < a$, so $c \le b$, which contradicts $b < c$. *The third:* $a \le b$ by the first, and $b \le a$, so $a = b$ by antisymmetry.
:::
::::

(def-linlat)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-lattice of a linear order
```

The laws of a lattice are [max and min in a linear order](#lem-maxmin), and the laws of a partial order are among those of a linear order.
:::
::::

Conversely, a lattice in which every two elements are comparable is a linear order. The lemma below computes $\sqcup$ and $\sqcap$ in such a lattice.

(lem-supmax)=
::::{prf:lemma} Join and meet of comparable elements
:enumerated: false

In a {term}`lattice` with $a \le b \lor b \le a$ for all $a$ and $b$, and with $a \le b$ decided by a {term}`decidable proposition <Decidable proposition>`: $a \sqcup b$ is `if a ≤ b then b else a`, and $a \sqcap b$ is `if a ≤ b then a else b`.

:::{prf:proof}
:enumerated: false
:class: dropdown

We argue by cases on whether $a \le b$, using [evaluating if-then-else](#lem-ite) on the right sides and the [equality laws](#lem-eq) to rewrite.

If $a \le b$: from $a \le b$ and $b \le b$ the lattice laws give $a \sqcup b \le b$, and $b \le a \sqcup b$ is a lattice law, so $a \sqcup b = b$ by antisymmetry. In the same way $a \le a$ and $a \le b$ give $a \le a \sqcap b$, and $a \sqcap b \le a$, so $a \sqcap b = a$.

If $\lnot(a \le b)$, then $b \le a$ by the hypothesis, and the same argument with $a$ and $b$ exchanged gives $a \sqcup b = a$ and $a \sqcap b = b$.
:::
::::

(def-tolinord)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-linear order of a lattice
```

The definition of a linear order asks that $\max$ and $\min$ be the if-then-else expressions, and [join and meet of comparable elements](#lem-supmax) is the proof that $\sqcup$ and $\sqcap$ are.
:::
::::

(def-isabv)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-absolute value
```
:::
::::

(lem-abv)=
::::{prf:lemma} abv_zero, abv_neg, abv_sub, abv_sub_le, abv_pos, abv_inv
:enumerated: false

Let $f$ be an {term}`absolute value` on a {term}`commutative ring` $R$, with values in a {term}`field` with a {term}`linear order` that is a {term}`strict ordered ring`. For all $a, b, c : R$: $f\,0 = 0$, $f\,(-a) = f\,a$, $f\,(a - b) = f\,(b - a)$, $f\,(a - c) \le f\,(a - b) + f\,(b - c)$, and $0 < f\,a \leftrightarrow a \ne 0$. If $R$ is a field, then also $f\,(a^{-1}) = (f\,a)^{-1}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Each part uses the four laws of an absolute value, the laws of the commutative rings and the order, and rewriting with {term}`equality <Equality>`.

*$f\,0 = 0$* is the law $f\,x = 0 \leftrightarrow x = 0$ at $x = 0$.

*$f\,(-a) = f\,a$.* $f\,(-a) \cdot f\,(-a) = f\,((-a) \cdot (-a)) = f\,(a \cdot a) = f\,a \cdot f\,a$, by multiplicativity and $(-a)(-a) = a a$. Two nonnegative elements with equal squares are equal: if $x < y$ with $0 \le x$, then $x x \le x y < y y$. So $f\,(-a) = f\,a$, since both are nonnegative.

*$f\,(a - b) = f\,(b - a)$*, since $a - b = -(b - a)$.

*$f\,(a - c) \le f\,(a - b) + f\,(b - c)$*, since $a - c = (a - b) + (b - c)$ and $f$ satisfies the triangle inequality.

*$0 < f\,a \leftrightarrow a \ne 0$.* $0 \le f\,a$, and $0 < f\,a$ holds exactly when $f\,a \ne 0$, that is, by the second law, when $a \ne 0$.

*$f\,(a^{-1}) = (f\,a)^{-1}$.* First $f\,1 = 1$: $f\,1 \cdot f\,1 = f\,1$, and $f\,1 \ne 0$ because $1 \ne 0$, so dividing by $f\,1$ gives $f\,1 = 1$. If $a = 0$, both sides are $0$, since $0^{-1} = 0$ in both fields. Otherwise $f\,(a^{-1}) \cdot f\,a = f\,(a^{-1} \cdot a) = f\,1 = 1$, and $f\,a \ne 0$, so $f\,(a^{-1}) = (f\,a)^{-1}$.
:::
::::

(def-arch)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-archimedean)
:::
::::

(lem-exnat)=
::::{prf:lemma} exists_nat_ge, exists_nat_gt, exists_int_gt, exists_int_lt
:enumerated: false

Let $\alpha$ be a {term}`commutative ring` with a {term}`partial order` that is {term}`Archimedean` and a {term}`strict ordered ring`. For every $x : \alpha$ there are natural numbers $n$ and $m$ with $x \le \mathtt{natCast}\,n$ and $x < \mathtt{natCast}\,m$, and integers $z$ and $w$ with $x < \mathtt{intCast}\,z$ and $\mathtt{intCast}\,w < x$.

:::{prf:proof}
:enumerated: false
:class: dropdown

The proof uses the laws of the commutative ring and the order, and rewriting with {term}`equality <Equality>`. Since $0 < 1$, the Archimedean property with $y := 1$ gives $n$ with $x \le n \bullet 1$, and $n \bullet 1 = \mathtt{natCast}\,n$ by induction on $n$ (`nsmul_one`). For $m := n + 1$, $\mathtt{natCast}\,(n + 1) = \mathtt{natCast}\,n + 1 > \mathtt{natCast}\,n \ge x$. For $z := \mathtt{ofNat}\,m$, $\mathtt{intCast}\,z = \mathtt{natCast}\,m > x$. Finally, take an integer $z'$ with $-x < \mathtt{intCast}\,z'$, and let $w := -z'$. Then $\mathtt{intCast}\,w = -\mathtt{intCast}\,z' < x$.
:::
::::

(def-floorring)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-floor ring
```
:::
::::

The completeness of $\mathbb R$ is a statement about sets, so the last class needs sets and their bounds.

(def-setdefs)=
::::{div}
:::{admonition}
:class: dictionary
![](#term-set)
:::
::::

(def-bounds)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-upper and lower bounds
```
:::
::::

(def-cclo)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-conditionally complete linear order
```
:::
::::

## Instances on ℕ and ℤ (Mathlib)

Mathlib makes $\mathbb N$ a linear order and $\mathbb Z$ a commutative ring, a linear order and a strict ordered ring, from the operations and theorems of Lean core. The rest of this section uses these instances. Mathlib finds the least natural number and the greatest integer with a property, and from them builds the floor $\lfloor x\rfloor$, the greatest integer below $x$, in every ordered ring that has one. Its proof that $\mathbb R$ is complete computes with floors.

(def-ninst-ord)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-natural number linear order
```
:::
::::

(lem-forallge)=
::::{prf:lemma} exists_forall_ge_and
:enumerated: false

For predicates $p$ and $q$ on $\mathbb N$, ordered by the {term}`natural number linear order`: if $\exists i, \forall j \ge i, p\,j$ and $\exists i, \forall j \ge i, q\,j$, then $\exists i, \forall j \ge i, p\,j \land q\,j$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $i_1$ and $i_2$ be the two indices. By the field `le_total` of the linear order, $i_1 \le i_2$ or $i_2 \le i_1$; let $i$ be $i_2$ in the first case and $i_1$ in the second. Then $i_1 \le i$ and $i_2 \le i$, by the hypothesis of the case and the field `le_refl`. Every $j \ge i$ has $j \ge i_1$ and $j \ge i_2$, by the field `le_trans`, so $p\,j$ and $q\,j$ hold ({term}`conjunction`). Mathlib states the lemma in every directed order, and this chapter uses it on $\mathbb N$, where it combines two "eventually" statements about a sequence.
:::
::::

(def-zinst-ring)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer commutative ring
```
:::
::::

(def-zinst-ord)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-integer linear order
```
:::
::::

(thm-zsor)=
::::{prf:theorem} Int.instIsStrictOrderedRing
:enumerated: false

$\mathbb Z$, with the {term}`integer commutative ring` and the {term}`integer linear order`, is a {term}`strict ordered ring`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib applies [IsStrictOrderedRing.of_mul_pos](#lem-ofmulpos) to `Int.mul_pos`. The laws of a commutative ring hold by [ℤ as a commutative ring](#thm-zring). The laws of a linear order, translation, $0 \le 1$, $0 \ne 1$ and $0 < a \to 0 < b \to 0 < a \cdot b$ are all part of the [order on ℤ](#thm-zord).
:::
::::

(def-nfind)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-least natural number with a property
```
:::
::::

(lem-nfind)=
::::{prf:lemma} Nat.find_spec, Nat.find_min′
:enumerated: false

For a decidable predicate $p$ on $\mathbb N$ and a proof $h$ of $\exists n, p\,n$: $p\,(\mathtt{Nat.find}\,h)$ holds, and $\mathtt{Nat.find}\,h \le m$ for every $m$ with $p\,m$.

:::{prf:proof}
:enumerated: false
:class: dropdown

`Nat.find h` is the value of `Nat.findX h`, whose property says that $p\,(\mathtt{Nat.find}\,h)$ holds and that $\lnot p\,m$ for every $m < \mathtt{Nat.find}\,h$. The first is `Nat.find_spec`. For the second, let $p\,m$. Then $\lnot(m < \mathtt{Nat.find}\,h)$, so $\mathtt{Nat.find}\,h \le m$ by totality in the [order on ℕ](#thm-nord).
:::
::::

(def-zgreatest)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-greatest integer with a property
```
:::
::::

(lem-intgreatest)=
::::{prf:lemma} Int.exists_greatest_of_bdd
:enumerated: false

For every predicate $P : \mathbb Z \to \mathrm{Prop}$: if there is $b$ with $z \le b$ for every $z$ with $P\,z$, and there is $z$ with $P\,z$, then there is $m$ with $P\,m$ and $z \le m$ for every $z$ with $P\,z$.

:::{prf:proof}
:enumerated: false
:class: dropdown

$P$ is decidable at each integer by {term}`classical decidability <Classical decidability>`. Let $b$ be the bound. Then the {term}`greatest integer with a property` `Int.greatestOfBdd b _ _` is an integer $m$ with $P\,m$ and $z \le m$ for every $z$ with $P\,z$, by its property.
:::
::::

(lem-floor)=
::::{prf:lemma} Int.floor_le, Int.sub_one_lt_floor, Nat.le_ceil
:enumerated: false

In a {term}`floor ring` $\alpha$, for every $a : \alpha$: $\mathtt{intCast}\,\lfloor a\rfloor \le a$, $a - 1 < \mathtt{intCast}\,\lfloor a\rfloor$, and $a \le \mathtt{natCast}\,\lceil a\rceil_+$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Order facts on integers are from [ℤ is a strict ordered ring](#thm-zsor).

*`Int.floor_le`.* The law $z \le \lfloor a\rfloor \leftrightarrow \mathtt{intCast}\,z \le a$ at $z := \lfloor a\rfloor$, with $\lfloor a\rfloor \le \lfloor a\rfloor$.

*`Int.sub_one_lt_floor`.* $\lfloor a\rfloor + 1 \le \lfloor a\rfloor$ fails, since $\lfloor a\rfloor < \lfloor a\rfloor + 1$. So by the same law $\mathtt{intCast}\,(\lfloor a\rfloor + 1) \le a$ fails, and $a < \mathtt{intCast}\,\lfloor a\rfloor + 1$ by totality, since `intCast` maps $+$ and $1$ to $+$ and $1$. Subtracting $1$ gives the claim.

*`Nat.le_ceil`.* Let $n := \lceil a\rceil_+ = \mathtt{toNat}\,\lceil a\rceil$. Since $\mathtt{toNat}\,\lceil a\rceil \le n$, [Int.toNat_le](#lem-tonat) gives $\lceil a\rceil \le \mathtt{ofNat}\,n$, and the law of the ceiling gives $a \le \mathtt{intCast}\,(\mathtt{ofNat}\,n) = \mathtt{natCast}\,n$.
:::
::::

(lem-exfloor)=
::::{prf:lemma} exists_floor′
:enumerated: false

Let $\alpha$ be a nontrivial {term}`commutative ring` with a {term}`partial order`, with the order laws of an ordered ring, and let $x : \alpha$. If there are integers $n$ and $m$ with $\mathtt{intCast}\,n \le x$ and $x \le \mathtt{intCast}\,m$, then there is an integer $f$ with $z \le f \leftrightarrow \mathtt{intCast}\,z \le x$ for every integer $z$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Order facts and algebra on integers are from the [order on ℤ](#thm-zord) and [ℤ is a strict ordered ring](#thm-zsor). Mathlib picks the upper bound $m$ with `Classical.indefiniteDescription` ({term}`Classical choose`), and decides $\mathtt{intCast}\,z \le x$ by {term}`classical decidability <Classical decidability>`.

Let $P\,z :\Leftrightarrow \mathtt{intCast}\,z \le x$. Then $P\,n$ holds, and $P\,z \to z \le m$: otherwise $m < z$, so $m + 1 \le z$, and `intCast` keeps $\le$ (it maps $z - (m + 1) = \mathtt{ofNat}\,k$ to $\mathtt{natCast}\,k$, which is nonnegative because $0 \le 1$), so $\mathtt{intCast}\,m + 1 \le \mathtt{intCast}\,z \le x \le \mathtt{intCast}\,m$, which gives $1 \le 0$; with $0 \le 1$ that makes $0 = 1$, but $\alpha$ is nontrivial. Let $f$ be the {term}`greatest integer with a property` `Int.greatestOfBdd m _ _` for $P$.

If $P\,z$, then $z \le f$ by the property of $f$. Conversely, if $z \le f$, then $\mathtt{intCast}\,z \le \mathtt{intCast}\,f$, because `intCast` keeps $\le$, and $\mathtt{intCast}\,f \le x$ since $P\,f$.
:::
::::

## Instances on ℚ (Mathlib)

Here the classes of the previous section meet the rational numbers of Lean core. Each instance fills in the fields of a class with the operations on $\mathbb Q$ and with the theorems proved about them, so the work of this section is mostly to match the laws of the class with those theorems.

(def-inst-ring)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational commutative ring
```

The laws of a commutative ring are those of [ℚ as a commutative ring](#thm-qring). The laws of the scalar multiples and casts follow from them. `ofNat (succ n) = ofNat n + 1` is the definition of {term}`integer addition`, so `natCast (succ n) = ofInt (ofNat n + 1) = natCast n + 1`. `zsmul (ofNat n) q` is `natCast n · q = nsmul n q`. `zsmul (negSucc n) q` is $\mathtt{ofInt}\,(-\mathtt{ofNat}\,(\mathrm{succ}\,n)) \cdot q = -(\mathtt{natCast}\,(\mathrm{succ}\,n) \cdot q)$. The powers satisfy $q^{\mathrm{zero}} = 1$ and $q^{\mathrm{succ}\,n} = q^n \cdot q$.
:::
::::

(def-inst-field)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational field
```

The laws are those of [ℚ as a field](#thm-qfield), with $0 \ne 1$ for $\exists\,a\,b, a \ne b$, and the power laws of [ℚ as a commutative ring](#thm-qring) for `zpow`. For `nnratCast`, a rational $q \ge 0$ has $0 \le q.\mathrm{num}$, by [Rat.blt compares cross products](#lem-rblt), since $q - 0 = q$. So $q.\mathrm{num}$ is `ofNat` of a natural number, by the definition of the {term}`integer order`, and that number is `natAbs q.num`. So `natCast (natAbs q.num)` is `ofInt q.num`, and the law for `nnratCast` becomes the law for `ratCast`.
:::
::::

(def-inst-ord)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational linear order
```

The laws are the [order on ℚ](#thm-qord).
:::
::::

(thm-qsor)=
::::{prf:theorem} $\mathbb Q$ is a strict ordered ring
:enumerated: false

$\mathbb Q$, with the instances `CommRing ℚ` and `LinearOrder ℚ`, is a {term}`strict ordered ring`.

:::{prf:proof}
:enumerated: false
:class: dropdown

We check the four hypotheses of [IsStrictOrderedRing.of_mul_pos](#lem-ofmulpos). Translation ($a \le b \to c + a \le c + b$) and $0 \le 1$ are part of the [order on ℚ](#thm-qord), and $0 \ne 1$ is part of [ℚ as a field](#thm-qfield).

Let $0 < a$ and $0 < b$. Then $0 \le a$ and $0 \le b$, so $0 \le a \cdot b$ by the order on ℚ. If $a \cdot b \le 0$, then $a \cdot b = 0$ by antisymmetry. Since $b \ne 0$ (otherwise $b \le 0$, by reflexivity), ℚ as a field gives $b \cdot b^{-1} = 1$, and then $a = a \cdot (b \cdot b^{-1}) = (a \cdot b) \cdot b^{-1} = 0 \cdot b^{-1} = 0$, by [ℚ as a commutative ring](#thm-qring). That contradicts $0 < a$, because $0 \le 0$. So $\lnot(a \cdot b \le 0)$, and $0 < a \cdot b$.
:::
::::

(def-abs)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-lattice absolute value
```
:::
::::

(lem-abs)=
::::{prf:lemma} abs_lt, abs_of_nonneg, abs_of_nonpos, abs_max_sub_max_le_max, abs_min_sub_min_le_max
:enumerated: false

For all $a, b, c, d : \mathbb Q$: $\mathrm{abs}\,a < b \leftrightarrow -b < a \land a < b$; $0 \le a \to \mathrm{abs}\,a = a$; $a \le 0 \to \mathrm{abs}\,a = -a$; $\mathrm{abs}\,(\max a\,b - \max c\,d) \le \max\,(\mathrm{abs}\,(a - c))\,(\mathrm{abs}\,(b - d))$, and the same with $\min$ in place of $\max$ on the left.

:::{prf:proof}
:enumerated: false
:class: dropdown

On $\mathbb Q$, $\mathrm{abs}\,a = \max a\,(-a)$ ({term}`lattice absolute value`). Order facts are from the [order on ℚ](#thm-qord), algebra from [ℚ as a commutative ring](#thm-qring), and adding inequalities ($x \le y$ and $u \le v$ give $x + u \le y + v$, and the same with one $<$) from [ℚ is a strict ordered ring](#thm-qsor). The facts about $\max$ and $\min$ are [le_max_left, max_le and the others](#lem-maxmin). In particular $x \le y$ holds exactly when $-y \le -x$, and $x < y$ exactly when $-y < -x$, by adding $-x + -y$ to both sides.

*`abs_of_nonneg`.* If $0 \le a$, then $-a \le 0 \le a$, so $\max a\,(-a) \le a$ by `max_le`, and $a \le \max a\,(-a)$ by `le_max_left`. Antisymmetry gives $\mathrm{abs}\,a = a$. *`abs_of_nonpos`* is the same with $-a$ in place of $a$, since $a \le 0 \le -a$.

*`abs_lt`.* If $\mathrm{abs}\,a < b$, then $a \le \mathrm{abs}\,a < b$ and $-a \le \mathrm{abs}\,a < b$, by `le_max_left` and `le_max_right`, and $-a < b$ gives $-b < a$. Conversely, $a < b$ and $-a < b$ give $\max a\,(-a) < b$ by `max_lt`.

*`abs_max_sub_max_le_max`.* Let $M := \max\,(\mathrm{abs}\,(a - c))\,(\mathrm{abs}\,(b - d))$. Then $a - c \le M$ and $b - d \le M$, by `le_max_left` and `le_max_right`, so $a = (a - c) + c \le M + \max c\,d$ and $b \le M + \max c\,d$, and `max_le` gives $\max a\,b \le M + \max c\,d$, that is, $\max a\,b - \max c\,d \le M$. Since $\mathrm{abs}\,(c - a) = \mathrm{abs}\,(a - c)$ and $\mathrm{abs}\,(d - b) = \mathrm{abs}\,(b - d)$ (the absolute value of a number and of its negative are the same $\max$), the same argument with $a, b$ and $c, d$ exchanged gives $-(\max a\,b - \max c\,d) \le M$. So $\mathrm{abs}\,(\max a\,b - \max c\,d) \le M$, by `max_le`. *`abs_min_sub_min_le_max`* is the same with $\min$. Since $c - a \le M$ and $d - b \le M$, we get $\min c\,d - M \le c - M \le a$ and $\min c\,d - M \le d - M \le b$, by `min_le_left` and `min_le_right`, so `le_min` gives $\min c\,d - M \le \min a\,b$, that is, $\min c\,d - \min a\,b \le M$. Exchanging the pairs gives $\min a\,b - \min c\,d \le M$.
:::
::::

(thm-absabv)=
::::{prf:theorem} abs_isAbsoluteValue
:enumerated: false

The function $\mathrm{abs} : \mathbb Q \to \mathbb Q$ is an {term}`absolute value`: for all $x, y : \mathbb Q$, $0 \le \mathrm{abs}\,x$, $\mathrm{abs}\,x = 0 \leftrightarrow x = 0$, $\mathrm{abs}\,(x + y) \le \mathrm{abs}\,x + \mathrm{abs}\,y$, and $\mathrm{abs}\,(x \cdot y) = \mathrm{abs}\,x \cdot \mathrm{abs}\,y$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib proves the four laws in every linearly ordered field, as `abs_nonneg`, `abs_eq_zero`, `abs_add_le` and `abs_mul`; here they are at $\mathbb Q$. Order facts are from the [order on ℚ](#thm-qord), algebra from [ℚ as a commutative ring](#thm-qring), and adding and multiplying inequalities from [ℚ is a strict ordered ring](#thm-qsor). By totality, $0 \le x$ or $x \le 0$, and then $\mathrm{abs}\,x = x$ or $\mathrm{abs}\,x = -x$ by [abs_of_nonneg and abs_of_nonpos](#lem-abs).

*`abs_nonneg`.* If $0 \le x$, then $\mathrm{abs}\,x = x \ge 0$. If $x \le 0$, then $\mathrm{abs}\,x = -x \ge 0$.

*`abs_eq_zero`.* $\mathrm{abs}\,0 = \max 0\,(-0) = \max 0\,0 = 0$, by [evaluating if-then-else](#lem-ite). Conversely, if $\mathrm{abs}\,x = 0$, then $x = 0$ or $-x = 0$ in the two cases, so $x = 0$.

*`abs_add_le`.* $x \le \mathrm{abs}\,x$ and $-x \le \mathrm{abs}\,x$ by [le_max_left and le_max_right](#lem-maxmin), and likewise for $y$. Adding gives $x + y \le \mathrm{abs}\,x + \mathrm{abs}\,y$ and $-(x + y) = -x + -y \le \mathrm{abs}\,x + \mathrm{abs}\,y$, so $\max\,(x + y)\,(-(x + y)) \le \mathrm{abs}\,x + \mathrm{abs}\,y$ by `max_le`.

*`abs_mul`.* In each of the four cases for the signs of $x$ and $y$, the product $x y$ has the sign that the cases give it, since a product of two nonnegative elements is nonnegative and $(-x) y = -(x y)$. For example, if $x \le 0 \le y$, then $0 \le (-x) y = -(x y)$, so $x y \le 0$, and $\mathrm{abs}\,(x y) = -(x y) = (-x) \cdot y = \mathrm{abs}\,x \cdot \mathrm{abs}\,y$. The other cases are the same.
:::
::::

(def-qfloor)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-rational floor ring
```
:::
::::

(lem-archiff)=
::::{prf:lemma} archimedean_iff_nat_lt, archimedean_iff_rat_lt, archimedean_iff_rat_le
:enumerated: false

Let $K$ be a {term}`field` with a {term}`linear order` that is a {term}`strict ordered ring`. These are equivalent: $K$ is {term}`Archimedean`; for every $x : K$ there is $n : \mathbb N$ with $x < \mathtt{natCast}\,n$; for every $x : K$ there is $q : \mathbb Q$ with $x < \mathtt{ratCast}\,q$; for every $x : K$ there is $q : \mathbb Q$ with $x \le \mathtt{ratCast}\,q$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Manipulations in $K$ use the laws of its classes. The cast $\mathbb Q \to K$ keeps $\le$ (`Rat.cast_le`): $\mathtt{ratCast}\,q = \mathtt{intCast}\,q.\mathrm{num} / \mathtt{natCast}\,q.\mathrm{den}$, and comparing two such quotients in $K$ comes down to comparing cross products of integers, as the [order on ℚ](#thm-qord) does in $\mathbb Q$, with [ℚ is a strict ordered ring](#thm-qsor) for the algebra of inequalities.

*Archimedean gives natural numbers* by [exists_nat_gt](#lem-exnat). *Natural numbers give Archimedean.* Let $0 < y$, and take $n$ with $x / y < \mathtt{natCast}\,n$. Multiplying by $y > 0$ gives $x < \mathtt{natCast}\,n \cdot y = n \bullet y$, so $x \le n \bullet y$.

*Natural numbers give rationals*, since $\mathtt{natCast}\,n = \mathtt{ratCast}\,(\mathtt{natCast}\,n)$. *Rationals give natural numbers.* Take $q$ with $x < \mathtt{ratCast}\,q$, and let $n := \lceil q\rceil_+$, the natural ceiling for the {term}`rational floor ring`. By [Nat.le_ceil](#lem-floor), $q \le \mathtt{natCast}\,n$ in $\mathbb Q$, so $\mathtt{ratCast}\,q \le \mathtt{natCast}\,n$ by `Rat.cast_le`, and $x < \mathtt{natCast}\,n$.

*Rationals with $<$ give rationals with $\le$*, since $<$ implies $\le$. *Conversely*, take $q$ with $x + 1 \le \mathtt{ratCast}\,q$. Then $x < x + 1 \le \mathtt{ratCast}\,q$.
:::
::::

## Cauchy sequences (Mathlib)

A real number will be a Cauchy sequence of rationals, up to sequences whose difference tends to zero. This section builds the sequences, their arithmetic, their order and their inverses, and then the quotient, which Mathlib calls the Cauchy completion. We write $|x|$ for $\mathrm{abs}\,x$ on $\mathbb Q$.

Mathlib proves the facts of this section for sequences with values in a ring with an absolute value, which itself takes values in a field with a linear order that is a strict ordered ring. We state them for $\mathbb Q$ and $\mathrm{abs}$. Mathlib's proofs use generic lemmas about such fields, such as `half_pos` ($0 < \varepsilon \to 0 < \varepsilon/2$), `add_halves` ($\varepsilon/2 + \varepsilon/2 = \varepsilon$) and `add_lt_add` ($a < b \to c < d \to a + c < b + d$). At $\mathbb Q$ these follow from the laws of its instances, so each proof cites the theorems that prove those laws. It cites the [lemmas on absolute values](#lem-abv) and [abs_isAbsoluteValue](#thm-absabv) for $|\cdot|$. Indices are combined with [exists_forall_ge_and](#lem-forallge).

(def-iscau)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy sequence
```

Mathlib defines `IsCauSeq abv f` for every function `abv : β → α` where $\alpha$ is a field with a linear order that is a strict ordered ring. [ℚ is a strict ordered ring](#thm-qsor) is what lets us use it with $\alpha = \beta = \mathbb Q$ and `abv = abs`.
:::
::::

(def-causeq)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy sequence type
```
:::
::::

The next lemma is the arithmetic of approximation: if $a_1$ and $a_2$ are close to $b_1$ and $b_2$, then their sum, product and inverses are close too.

(lem-ratcont)=
::::{prf:lemma} rat_add_continuous_lemma, rat_mul_continuous_lemma, rat_inv_continuous_lemma
:enumerated: false

Let $\varepsilon > 0$ in $\mathbb Q$.

1. There is $\delta > 0$ such that $|a_1 - b_1| < \delta$ and $|a_2 - b_2| < \delta$ imply $|a_1 + a_2 - (b_1 + b_2)| < \varepsilon$.
2. For all $K_1, K_2$, there is $\delta > 0$ such that $|a_1| < K_1$, $|b_2| < K_2$, $|a_1 - b_1| < \delta$ and $|a_2 - b_2| < \delta$ imply $|a_1 \cdot a_2 - b_1 \cdot b_2| < \varepsilon$.
3. For $K > 0$, there is $\delta > 0$ such that $K \le |a|$, $K \le |b|$ and $|a - b| < \delta$ imply $|a^{-1} - b^{-1}| < \varepsilon$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Algebra is [ℚ is a commutative ring](#thm-qring) and [ℚ is a field](#thm-qfield), and inequalities are the [order on ℚ](#thm-qord) and [ℚ is a strict ordered ring](#thm-qsor). The triangle inequality and $|x \cdot y| = |x| \cdot |y|$ are [abs_isAbsoluteValue](#thm-absabv).

*Part 1.* Let $\delta := \varepsilon/2$, which is positive (`half_pos`). Since $a_1 + a_2 - (b_1 + b_2) = (a_1 - b_1) + (a_2 - b_2)$ (`add_sub_add_comm`), the triangle inequality gives $|a_1 + a_2 - (b_1 + b_2)| \le |a_1 - b_1| + |a_2 - b_2| < \varepsilon/2 + \varepsilon/2 = \varepsilon$.

*Part 2.* Let $M := \max 1\,(\max K_1\,K_2)$, which is positive since $0 < 1 \le M$, and $\delta := (\varepsilon/2)/M$. By [le_max_left and le_max_right](#lem-maxmin), $K_1 \le M$ and $K_2 \le M$, so $|a_1| < M$ and $|b_2| < M$. Since $a_1 a_2 - b_1 b_2 = (a_1 - b_1) b_2 + a_1 (a_2 - b_2)$, the triangle inequality and multiplicativity give
$$|a_1 a_2 - b_1 b_2| \le |a_1 - b_1| \cdot |b_2| + |a_1| \cdot |a_2 - b_2| \le \delta M + M \delta,$$
and the second inequality is strict, since $|a_1| < M$ and $0 < \delta$. Then $\delta M = \varepsilon/2$ (`div_mul_cancel₀`), and the sum is $\varepsilon$.

*Part 3.* Let $\delta := K \cdot \varepsilon \cdot K$, which is positive. Since $0 < K \le |a|$, $a \ne 0$ by [abv_pos](#lem-abv), and in the same way $b \ne 0$. Then $a^{-1} - b^{-1} = a^{-1} \cdot (b - a) \cdot b^{-1}$ (`inv_sub_inv'`), so by multiplicativity, `abv_inv` and `abv_sub` (the lemmas on absolute values), $|a^{-1} - b^{-1}| = |a|^{-1} \cdot |a - b| \cdot |b|^{-1}$. This is at most $K^{-1} \cdot |a - b| \cdot K^{-1}$, since $K \le |a|$ and $K \le |b|$, and so below $K^{-1} \cdot K \varepsilon K \cdot K^{-1} = \varepsilon$.
:::
::::

(lem-csclosed)=
::::{prf:lemma} IsCauSeq.cauchy₂, cauchy₃, bounded, bounded′, const, add, mul, neg
:enumerated: false

For all {term}`Cauchy sequences <Cauchy sequence>` $f, g : \mathbb N \to \mathbb Q$ and all $x : \mathbb Q$:

1. for every $\varepsilon > 0$ there is $i$ with $|f\,j - f\,k| < \varepsilon$ for all $j, k \ge i$ (`cauchy₂`), and there is $i$ with $|f\,k - f\,j| < \varepsilon$ for all $j \ge i$ and $k \ge j$ (`cauchy₃`);
2. there is $r$ with $|f\,i| < r$ for all $i$ (`bounded`), and there is such an $r$ with $r > x$ (`bounded′`);
3. the constant sequence $n \mapsto x$ is Cauchy;
4. $n \mapsto f\,n + g\,n$, $n \mapsto f\,n \cdot g\,n$ and $n \mapsto -f\,n$ are Cauchy.

:::{prf:proof}
:enumerated: false
:class: dropdown

Algebra is [ℚ is a commutative ring](#thm-qring) and [ℚ is a field](#thm-qfield), and inequalities are the [order on ℚ](#thm-qord) and [ℚ is a strict ordered ring](#thm-qsor). For $|\cdot|$ we use [abs_isAbsoluteValue](#thm-absabv) and the [lemmas on absolute values](#lem-abv).

*`cauchy₂`.* Since $f$ is Cauchy, there is $i$ with $|f\,j - f\,i| < \varepsilon/2$ for all $j \ge i$. For $j, k \ge i$, `abv_sub_le` gives $|f\,j - f\,k| \le |f\,j - f\,i| + |f\,i - f\,k|$, and $|f\,i - f\,k| = |f\,k - f\,i|$ by `abv_sub`, so $|f\,j - f\,k| < \varepsilon/2 + \varepsilon/2 = \varepsilon$. *`cauchy₃`* takes the same $i$: if $j \ge i$ and $k \ge j$, then $k \ge i$.

*`bounded`.* Let $R\,n$ be defined by `Nat.rec`: $R\,0 := |f\,0|$ and $R\,(\mathrm{succ}\,n) := \max\,(R\,n)\,|f\,(\mathrm{succ}\,n)|$. By [induction](#thm-nind) on $n$, $|f\,j| \le R\,n$ for every $j \le n$: a $j \le \mathrm{succ}\,n$ is $\mathrm{succ}\,n$, and then [le_max_right](#lem-maxmin) applies, or satisfies $j \le n$, by cases on the proof of $j \le \mathrm{succ}\,n$, and then the induction hypothesis and `le_max_left` apply. Now take $i$ with $|f\,j - f\,i| < 1$ for all $j \ge i$, and let $r := R\,i + 1$. By the field `le_total` of the {term}`natural number linear order`, $j \le i$ or $i \le j$. If $j \le i$, then $|f\,j| \le R\,i < R\,i + 1$. If $i \le j$, then $|f\,j| \le |f\,i| + |f\,j - f\,i| < R\,i + 1$, by the triangle inequality, since $f\,j = f\,i + (f\,j - f\,i)$.

*`bounded′`.* Take $r$ from `bounded`, and let $r' := \max r\,(x + 1)$. Then $x < x + 1 \le r'$ and $|f\,i| < r \le r'$, by `le_max_left` and `le_max_right`.

*Part 3.* $|x - x| = |0| = 0 < \varepsilon$, by `abv_zero`, for every $\varepsilon > 0$, with $i := 0$.

*Part 4.* Let $\varepsilon > 0$. For the sum, take $\delta$ from part 1 of the [continuity lemma](#lem-ratcont). By `cauchy₃` for $f$ and for $g$ with $\delta$, and [exists_forall_ge_and](#lem-forallge), there is $i$ such that for all $j \ge i$ and $k \ge j$, $|f\,k - f\,j| < \delta$ and $|g\,k - g\,j| < \delta$. At $j := i$, this gives $|(f\,k + g\,k) - (f\,i + g\,i)| < \varepsilon$ for all $k \ge i$. For the product, take $F$ with $|f\,j| < F$ for all $j$ and $G$ with $|g\,j| < G$ for all $j$, from `bounded′`, take $\delta$ from part 2 of the continuity lemma with $K_1 := F$ and $K_2 := G$, and argue as for the sum, with $a_1 := f\,k$, $a_2 := g\,k$, $b_1 := f\,i$ and $b_2 := g\,i$. For the negation, $|-f\,j - (-f\,i)| = |-(f\,j - f\,i)| = |f\,j - f\,i|$ by `abv_neg`, so the index for $f$ works.
:::
::::

(def-csops)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy sequence operations
```

The results are Cauchy sequences by the [closure properties of Cauchy sequences](#lem-csclosed).
:::
::::

(thm-csring)=
::::{prf:theorem} Cauchy sequences form a commutative ring
:enumerated: false

For all $f, g, h$ in `CauSeq ℚ abs`: $+$ and $\cdot$ are associative and commutative, $f + 0 = 0 + f = f$, $-f + f = 0$, $f - g = f + -g$, $f \cdot 1 = 1 \cdot f = f$, $f \cdot 0 = 0 \cdot f = 0$, and $\cdot$ distributes over $+$ on both sides.

:::{prf:proof}
:enumerated: false
:class: dropdown

The operations act pointwise, so both sides of each law are sequences whose values at $n$ are the two sides of the same law on $\mathbb Q$, which hold by [ℚ is a commutative ring](#thm-qring). For example, $((f + g) + h)\,n \equiv (f\,n + g\,n) + h\,n$, which equals $f\,n + (g\,n + h\,n) \equiv (f + (g + h))\,n$. So the underlying functions are equal by [funext](#thm-funext). Two elements of the {term}`subtype <Subtype>` `CauSeq ℚ abs` with equal underlying functions are equal: they are $\langle u, p\rangle$ and $\langle v, q\rangle$ with $u = v$, and once $u$ is rewritten to $v$ by part 4 of the [equality laws](#lem-eq), the proofs $p$ and $q$ are definitionally equal (proof irrelevance). The law $f - g = f + -g$ holds by definition.
:::
::::

A sequence that tends to zero is one whose terms are eventually as small as we like.

(def-limzero)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-limit zero
```
:::
::::

(lem-limzero)=
::::{prf:lemma} zero_limZero, add_limZero, sub_limZero, mul_limZero_right, mul_limZero_left, neg_limZero, const_limZero
:enumerated: false

For all $f, g$ in `CauSeq ℚ abs` and $x : \mathbb Q$: `LimZero 0`; `LimZero f → LimZero g → LimZero (f + g)` and `LimZero (f − g)`; `LimZero g → LimZero (f · g)`; `LimZero f → LimZero (f · g)`; `LimZero f → LimZero (−f)`; and `LimZero (const x) ↔ x = 0`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Algebra is [ℚ is a commutative ring](#thm-qring) and [ℚ is a field](#thm-qfield), inequalities are the [order on ℚ](#thm-qord) and [ℚ is a strict ordered ring](#thm-qsor), and $|\cdot|$ is [abs_isAbsoluteValue](#thm-absabv) and the [lemmas on absolute values](#lem-abv). Let $\varepsilon > 0$.

*`zero_limZero`:* $|0| = 0 < \varepsilon$ for every index, by `abv_zero`.

*`add_limZero`:* the indices for $f$ and $g$ with $\varepsilon/2$ combine, by [exists_forall_ge_and](#lem-forallge), into one $i$ with $|f\,j| < \varepsilon/2$ and $|g\,j| < \varepsilon/2$ for $j \ge i$. Then $|f\,j + g\,j| \le |f\,j| + |g\,j| < \varepsilon$.

*`mul_limZero_right`:* by `bounded′` in the [closure lemma](#lem-csclosed), there is $F > 0$ with $|f\,j| < F$ for all $j$. Take $i$ for $g$ with $\varepsilon / F$. For $j \ge i$, $|f\,j \cdot g\,j| = |f\,j| \cdot |g\,j| < F \cdot (\varepsilon / F) = \varepsilon$ (`mul_lt_mul'`, `div_mul_cancel₀`). *`mul_limZero_left`* is the same with a bound $G > 0$ for $g$.

*`neg_limZero`:* $-f = (-1) \cdot f$, by [Cauchy sequences form a commutative ring](#thm-csring), and `mul_limZero_right` applies. *`sub_limZero`:* $f - g = f + -g$, so `add_limZero` and `neg_limZero` apply.

*`const_limZero`:* if $x = 0$, `const x` is `0`, the first case. Conversely, suppose that `LimZero (const x)`. We have $0 \le |x|$, and $|x| \le \varepsilon$ for every $\varepsilon > 0$, since `LimZero (const x)` gives an index $i$ with $|x| < \varepsilon$. So $|x| = 0$ by `eq_of_le_of_forall_lt_imp_le_of_dense` in the [density lemmas](#lem-dense), and $x = 0$ by abs_isAbsoluteValue.
:::
::::

(def-csequiv)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy sequence equivalence
```

This is an equivalence relation, by [sequences that tend to zero](#lem-limzero) and the algebra of [Cauchy sequences forming a commutative ring](#thm-csring). It is reflexive because $f - f = 0$. It is symmetric because $g - f = -(f - g)$. It is transitive because $f - h = (f - g) + (g - h)$.
:::
::::

(def-pos)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy sequence order
```
:::
::::

(lem-pos)=
::::{prf:lemma} not_limZero_of_pos, const_pos, add_pos, pos_add_limZero, CauSeq.mul_pos
:enumerated: false

For all $f, g$ in `CauSeq ℚ abs` and $x : \mathbb Q$: `Pos f → ¬LimZero f`; `Pos (const x) ↔ 0 < x`; `Pos f → Pos g → Pos (f + g)`; `Pos f → LimZero g → Pos (f + g)`; and `Pos f → Pos g → Pos (f · g)`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Inequalities are the [order on ℚ](#thm-qord) and [ℚ is a strict ordered ring](#thm-qsor), and algebra is [ℚ is a commutative ring](#thm-qring) and [ℚ is a field](#thm-qfield). Two "from some index on" statements combine into one by [exists_forall_ge_and](#lem-forallge). Let `Pos f` hold with $K_1 > 0$, so that $K_1 \le f\,j$ from some index on.

*`not_limZero_of_pos`:* if `LimZero f`, then from some index on also $|f\,j| < K_1$. At such an index $j$, `abs_lt` in the [lemmas on abs](#lem-abs) gives $f\,j < K_1$, which contradicts $K_1 \le f\,j$.

*`const_pos`:* if `Pos (const x)` holds with $K$, then $0 < K \le x$. Conversely, if $0 < x$, then `Pos (const x)` holds with $K := x$ and index $0$.

*`add_pos` and `CauSeq.mul_pos`:* let `Pos g` hold with $K_2$. From some index on, $K_1 \le f\,j$ and $K_2 \le g\,j$, so $K_1 + K_2 \le f\,j + g\,j$ and $K_1 K_2 \le f\,j \cdot g\,j$ (`add_le_add`, `mul_le_mul`), and $K_1 + K_2$ and $K_1 K_2$ are positive.

*`pos_add_limZero`:* from some index on, $K_1 \le f\,j$ and $|g\,j| < K_1/2$, so $-K_1/2 < g\,j$ by `abs_lt`. Adding gives $K_1 - K_1/2 \le f\,j + g\,j$, and $K_1 - K_1/2 = K_1/2$ (`sub_self_div_two`). So `Pos (f + g)` holds with $K_1/2$.
:::
::::

The next lemma gives the converse of "positive sequences don't tend to zero", for the absolute values. It is the one place where the construction argues by contradiction.

(lem-abvpos)=
::::{prf:lemma} abv_pos_of_not_limZero
:enumerated: false

For every $f$ in `CauSeq ℚ abs`, if $\lnot$`LimZero f`, then there are $K > 0$ and $i$ with $K \le |f\,j|$ for all $j \ge i$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Inequalities are the [order on ℚ](#thm-qord), [ℚ is a strict ordered ring](#thm-qsor) and [ℚ is a field](#thm-qfield), and $|\cdot|$ is [abs_isAbsoluteValue](#thm-absabv) and the [lemmas on absolute values](#lem-abv).

The proof is by contradiction (`by_contra`), which rests on the [law of excluded middle](#thm-em). Suppose that no such $K$ and $i$ exist. Pushing the negation inside (`not_exists`, `not_forall`, `not_le`, also by excluded middle) gives: for every $K > 0$ and every $i$ there is $j \ge i$ with $|f\,j| < K$. We show `LimZero f`, which contradicts the hypothesis.

Let $\varepsilon > 0$. By `cauchy₃` in the [closure lemma](#lem-csclosed), there is $i$ with $|f\,k - f\,j| < \varepsilon/2$ for all $j \ge i$ and $k \ge j$. The supposition with $K := \varepsilon/2$ gives $j \ge i$ with $|f\,j| < \varepsilon/2$. For every $k \ge j$, $f\,k = (f\,k - f\,j) + f\,j$, so $|f\,k| \le |f\,k - f\,j| + |f\,j| < \varepsilon/2 + \varepsilon/2 = \varepsilon$. So $j$ is an index for $\varepsilon$.
:::
::::

(thm-trich)=
::::{prf:theorem} CauSeq.trichotomy
:enumerated: false

For every $f$ in `CauSeq ℚ abs`: `Pos f ∨ LimZero f ∨ Pos (−f)`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Inequalities are the [order on ℚ](#thm-qord) and [ℚ is a strict ordered ring](#thm-qsor), and algebra is [ℚ is a commutative ring](#thm-qring). By the [law of excluded middle](#thm-em) (`Classical.em`), `LimZero f` holds or fails. If it holds, we are done. If it fails, [abv_pos_of_not_limZero](#lem-abvpos) gives $K > 0$ with $K \le |f\,j|$ from some index on, and `cauchy₃` in the [closure lemma](#lem-csclosed) gives an index from which $|f\,k - f\,j| < K$ for $k \ge j$. By [exists_forall_ge_and](#lem-forallge), there is $i$ from which both hold. By totality, $0 \le f\,i$ or $f\,i \le 0$. Let $j \ge i$.

If $0 \le f\,i$, then $K \le |f\,i| = f\,i$ by `abs_of_nonneg` in the [lemmas on abs](#lem-abs), and $|f\,j - f\,i| < K$ gives $-K < f\,j - f\,i$ by `abs_lt`. Together, $K \le f\,i < f\,j + K$, so $0 \le f\,j$. Then $|f\,j| = f\,j$ by `abs_of_nonneg`, so $K \le f\,j$, and `Pos f` holds with $K$ and $i$.

If $f\,i \le 0$, then $K \le |f\,i| = -f\,i$ by `abs_of_nonpos`, and $f\,j - f\,i < K$ by `abs_lt`, so $f\,j < f\,i + K \le 0$. Then $|f\,j| = -f\,j$, so $K \le -f\,j \equiv (-f)\,j$, and `Pos (−f)` holds with $K$ and $i$.
:::
::::

(thm-csord)=
::::{prf:theorem} lt_of_lt_of_eq, lt_of_eq_of_lt, lt_trans, lt_irrefl, the Preorder on CauSeq, le_antisymm, lt_total, le_total, const_lt, const_le, le_of_exists
:enumerated: false

For all $f, g, h$ in `CauSeq ℚ abs` and $x, y : \mathbb Q$: $<$ is transitive and irreflexive; $f < g \to g \approx h \to f < h$ and $f \approx g \to g < h \to f < h$; $\le$ is reflexive and transitive; $f \le g \to g \le f \to f \approx g$; $f < g \lor f \approx g \lor g < f$; $f \le g \lor g \le f$; $f < g \leftrightarrow f \le g \land \lnot(g \le f)$; `const x < const y ↔ x < y`; `const x ≤ const y ↔ x ≤ y`; and if $f\,j \le g\,j$ for all $j$ from some index on, then $f \le g$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By the definition of the {term}`order <Cauchy sequence order>`, $f < g$ is `Pos (g − f)` and $f \le g$ is $f < g \lor f \approx g$. Algebra on sequences uses [Cauchy sequences form a commutative ring](#thm-csring), and the facts about `Pos` and `LimZero` are [not_limZero_of_pos and the others](#lem-pos) and [add_limZero and the others](#lem-limzero).

*`lt_of_lt_of_eq`:* if `Pos (g − f)` and `LimZero (g − h)`, then $h - f = (g - f) + -(g - h)$ is positive by `pos_add_limZero` and `neg_limZero`. *`lt_of_eq_of_lt`:* if `LimZero (f − g)` and `Pos (h − g)`, then $h - f = (h - g) + -(f - g)$ is positive in the same way. *`lt_trans`:* $h - f = (g - f) + (h - g)$, so `add_pos` applies. *`lt_irrefl`:* `Pos (f − f)` is `Pos 0`, which would contradict `zero_limZero` by `not_limZero_of_pos`.

*The Preorder.* Reflexivity is $f \approx f$. For transitivity, combine the cases: two $<$ give $<$ by `lt_trans`, $<$ and $\approx$ in either order give $<$ by the two previous laws, and two $\approx$ give $\approx$ by transitivity of the {term}`equivalence <Cauchy sequence equivalence>`. For $f < g \leftrightarrow f \le g \land \lnot(g \le f)$: if $f < g$, then $g < f$ would give $f < f$ by `lt_trans`, and $g \approx f$ would make $f - g$ tend to zero, which `not_limZero_of_pos` excludes. Conversely, if $f \le g$ and $\lnot(g \le f)$, then $f \approx g$ is excluded, since it would give $g \approx f$ and so $g \le f$.

*`le_antisymm`:* if $f \le g$ and $g \le f$, then $f < g$ is excluded, by the previous law, so $f \approx g$.

*`lt_total`:* by [CauSeq.trichotomy](#thm-trich) applied to $g - f$: `Pos (g − f)` is $f < g$; `LimZero (g − f)` is $g \approx f$, so $f \approx g$; and `Pos (−(g − f))` is `Pos (f − g)`, which is $g < f$. *`le_total`* follows.

*`const_lt`:* `const y − const x = const (y − x)`, so `Pos (const y − const x)` holds exactly when $0 < y - x$ by `const_pos`, that is, when $x < y$, by the [order on ℚ](#thm-qord) and [ℚ is a strict ordered ring](#thm-qsor) (`sub_pos`). *`const_le`:* $x \le y$ holds exactly when $x < y$ or $x = y$ (`le_iff_lt_or_eq`, from the order on ℚ), and `const x ≈ const y` holds exactly when $x = y$: $x - y = 0$ by `const_limZero`, and so $x = y$ by [ℚ is a commutative ring](#thm-qring).

*`le_of_exists`:* let $f\,j \le g\,j$ for $j \ge i$. By `lt_total`, $f < g$ or $f \approx g$, and then $f \le g$, or $g < f$. In the last case `Pos (f − g)` gives $K > 0$ and $j_0$ with $K \le f\,j - g\,j$ for $j \ge j_0$. At $j := \max i\,j_0$, which is above both by [le_max_left and le_max_right](#lem-maxmin), $0 < K \le f\,j - g\,j$, so $g\,j < f\,j$, which contradicts $f\,j \le g\,j$.
:::
::::

Joins and meets of sequences are taken pointwise. The next lemma shows that this keeps them Cauchy.

(lem-supcont)=
::::{prf:lemma} rat_sup_continuous_lemma, rat_inf_continuous_lemma
:enumerated: false

For all $a_1, a_2, b_1, b_2, \varepsilon : \mathbb Q$, if $|a_1 - b_1| < \varepsilon$ and $|a_2 - b_2| < \varepsilon$, then $|a_1 \sqcup a_2 - b_1 \sqcup b_2| < \varepsilon$ and $|a_1 \sqcap a_2 - b_1 \sqcap b_2| < \varepsilon$.

:::{prf:proof}
:enumerated: false
:class: dropdown

On $\mathbb Q$, $\sqcup$ is $\max$ and $\sqcap$ is $\min$, by the {term}`lattice of a linear order`. By `abs_max_sub_max_le_max` in the [lemmas on abs](#lem-abs), $|\max a_1\,a_2 - \max b_1\,b_2| \le \max\,|a_1 - b_1|\,|a_2 - b_2|$, and the right side is below $\varepsilon$ by [max_lt](#lem-maxmin). The same argument with `abs_min_sub_min_le_max` gives the claim for $\min$.
:::
::::

(def-cslat)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy sequence lattice operations
```

The results are Cauchy sequences by the [sup and inf continuity lemma](#lem-supcont).
:::
::::

(thm-cslat)=
::::{prf:theorem} le_sup_left, le_sup_right, sup_le, inf_le_left, inf_le_right, le_inf, sup_inf_distrib_left
:enumerated: false

For all $f, g, h$ in `CauSeq ℚ abs`: $f \le f \sqcup g$, $g \le f \sqcup g$, and $f \le h \to g \le h \to f \sqcup g \le h$; $f \sqcap g \le f$, $f \sqcap g \le g$, and $f \le g \to f \le h \to f \le g \sqcap h$; and $f \sqcup (g \sqcap h) = (f \sqcup g) \sqcap (f \sqcup h)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

On $\mathbb Q$, $\sqcup$ is $\max$ and $\sqcap$ is $\min$, and the facts about them are [le_max_left and the others](#lem-maxmin). Facts about $<$, $\le$ and $\approx$ on sequences are the [order on Cauchy sequences](#thm-csord). Inequalities on $\mathbb Q$ are the [order on ℚ](#thm-qord) and [ℚ is a strict ordered ring](#thm-qsor), and algebra is [ℚ is a commutative ring](#thm-qring).

*Bounds.* $f\,j \le \max\,(f\,j)\,(g\,j)$ for every $j$, so $f \le f \sqcup g$ by `le_of_exists`, and the same for the other three bounds.

*`sup_lt`: $f < h \to g < h \to f \sqcup g < h$.* Let `Pos (h − f)` hold with $\varepsilon_f$ from $i_f$ on and `Pos (h − g)` with $\varepsilon_g$ from $i_g$ on. For $j \ge \max i_f\,i_g$, $\min \varepsilon_f\,\varepsilon_g \le \min\,(h\,j - f\,j)\,(h\,j - g\,j) = h\,j - \max\,(f\,j)\,(g\,j)$ (`min_le_min`, `min_sub_sub_left`). So `Pos (h − f ⊔ g)` holds with $\min \varepsilon_f\,\varepsilon_g > 0$. *`lt_inf`* is the same with $\min$.

*`sup_eq_right`: $f \le g \to f \sqcup g \approx g$.* If $f < g$, `Pos (g − f)` gives $\varepsilon > 0$ with $\varepsilon \le g\,j - f\,j$ from some $i$ on. For $j \ge i$, $f\,j - g\,j \le 0$, so $\max\,(f\,j)\,(g\,j) - g\,j = \max\,(f\,j - g\,j)\,0 = 0$ (`max_sub_sub_right`), whose absolute value is $0$ by `abs_of_nonneg` in the [lemmas on abs](#lem-abs). So `LimZero (f ⊔ g − g)`. If $f \approx g$, then $f \sqcup g \approx g \sqcup g$ by `sup_equiv_sup` in [add_equiv_add and the others](#lem-equivops), and $g \sqcup g = g$ because $\max x\,x = x$ at every $n$, by [funext](#thm-funext). *`inf_eq_right`: $g \le f \to f \sqcap g \approx g$* is the same with $\min$.

*`sup_le`.* Let $f \le h$ and $g \le h$. If $f < h$ and $g < h$, then $f \sqcup g < h$ by `sup_lt`. If $f < h$ and $g \approx h$, then $f \le g$ (`le_of_le_of_eq`), so $f \sqcup g \approx g \approx h$ by `sup_eq_right`. If $f \approx h$, then $g \le f$ in the same way, and $f \sqcup g \approx f \approx h$ (`sup_eq_left`, which is `sup_eq_right` after $f \sqcup g = g \sqcup f$). In every case $f \sqcup g \le h$. *`le_inf`* is the same, with `lt_inf` and `inf_eq_right`.

*`sup_inf_distrib_left`.* At every $n$, $\max\,(f\,n)\,(\min\,(g\,n)\,(h\,n)) = \min\,(\max\,(f\,n)\,(g\,n))\,(\max\,(f\,n)\,(h\,n))$ by `max_min_distrib_left`. Two sequences with equal values are equal (`CauSeq.ext`), by funext and proof irrelevance.
:::
::::

The operations respect the equivalence of sequences, which is what lets them pass to the quotient.

(lem-equivops)=
::::{prf:lemma} add_equiv_add, neg_equiv_neg, sub_equiv_sub, mul_equiv_mul, smul_equiv_smul, pow_equiv_pow, sup_equiv_sup, inf_equiv_inf, limZero_congr
:enumerated: false

For all $f, f', g, g'$ in `CauSeq ℚ abs` with $f \approx f'$ and $g \approx g'$, every scalar $c$ and every $n : \mathbb N$: $f + g \approx f' + g'$, $-f \approx -f'$, $f - g \approx f' - g'$, $f \cdot g \approx f' \cdot g'$, $c \bullet f \approx c \bullet f'$, $f^n \approx f'^n$, $f \sqcup g \approx f' \sqcup g'$, $f \sqcap g \approx f' \sqcap g'$, and `LimZero f ↔ LimZero f′`.

:::{prf:proof}
:enumerated: false
:class: dropdown

$f \approx f'$ means `LimZero (f − f′)`. Algebra on sequences uses [Cauchy sequences form a commutative ring](#thm-csring), and the facts about `LimZero` are [add_limZero and the others](#lem-limzero).

*Ring operations.* $(f + g) - (f' + g') = (f - f') + (g - g')$, so `add_limZero` applies. $-f - (-f') = -(f - f')$, so `neg_limZero` applies. $f - g = f + -g$, so `sub_equiv_sub` combines the two. $f g - f' g' = (f - f') \cdot g + f' \cdot (g - g')$, so `mul_limZero_left`, `mul_limZero_right` and `add_limZero` apply. $c \bullet f = \mathrm{const}\,(c \bullet 1) \cdot f$, since $c \bullet x = (c \bullet 1) \cdot x$ in $\mathbb Q$ by [ℚ is a commutative ring](#thm-qring), and `const (c • 1) ≈ const (c • 1)`, so `mul_equiv_mul` applies. For powers, by [induction](#thm-nind) on $n$: $f^0 = 1 = f'^0$, and $f^{n+1} = f \cdot f^n \approx f' \cdot f'^n = f'^{n+1}$ by `mul_equiv_mul`.

*`sup_equiv_sup`.* Let $\varepsilon > 0$, with $|f\,i - f'\,i| < \varepsilon$ for $i \ge a$ and $|g\,i - g'\,i| < \varepsilon$ for $i \ge b$. For $i \ge \max a\,b$, which means $i \ge a$ and $i \ge b$ by [max_le and le_max_left](#lem-maxmin), `abs_max_sub_max_le_max` in the [lemmas on abs](#lem-abs) and `max_lt` give $|\max\,(f\,i)\,(g\,i) - \max\,(f'\,i)\,(g'\,i)| \le \max\,|f\,i - f'\,i|\,|g\,i - g'\,i| < \varepsilon$, using the [order on ℚ](#thm-qord). *`inf_equiv_inf`* is the same with `abs_min_sub_min_le_max`.

*`limZero_congr`.* $f' = (f' - f) + f$ and $f = (f - f') + f'$, and both differences tend to zero (the first by `neg_limZero`), so `add_limZero` passes `LimZero` from one to the other.
:::
::::

(lem-invaux)=
::::{prf:lemma} inv_aux
:enumerated: false

For every $f$ in `CauSeq ℚ abs`, if $\lnot$`LimZero f`, then $n \mapsto (f\,n)^{-1}$ is a {term}`Cauchy sequence`.

:::{prf:proof}
:enumerated: false
:class: dropdown

By [abv_pos_of_not_limZero](#lem-abvpos), there is $K > 0$ with $K \le |f\,j|$ from some index on. Let $\varepsilon > 0$, and take $\delta$ from part 3 of the [continuity lemma](#lem-ratcont) with this $K$. By `cauchy₃` in the [closure lemma](#lem-csclosed) and [exists_forall_ge_and](#lem-forallge), there is $i$ such that for every $j \ge i$, $K \le |f\,j|$ and $|f\,k - f\,j| < \delta$ for all $k \ge j$. For $j \ge i$, then, $K \le |f\,j|$, $K \le |f\,i|$ and $|f\,j - f\,i| < \delta$, so $|(f\,j)^{-1} - (f\,i)^{-1}| < \varepsilon$.
:::
::::

(def-csinv)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy sequence inverse
```

The result is a Cauchy sequence by [inv_aux](#lem-invaux).
:::
::::

(lem-csinv)=
::::{prf:lemma} CauSeq.inv_mul_cancel, CauSeq.mul_inv_cancel
:enumerated: false

For every $f$ in `CauSeq ℚ abs` and every proof $h_f$ of $\lnot$`LimZero f`: `inv f h_f · f ≈ 1` and `f · inv f h_f ≈ 1`.

:::{prf:proof}
:enumerated: false
:class: dropdown

By [abv_pos_of_not_limZero](#lem-abvpos), there are $K > 0$ and $i$ with $K \le |f\,j|$ for $j \ge i$. For $j \ge i$, $0 < |f\,j|$ by the [order on ℚ](#thm-qord), so $f\,j \ne 0$ by `abv_pos` in the [lemmas on absolute values](#lem-abv), which apply because $\mathrm{abs}$ is an absolute value ([abs_isAbsoluteValue](#thm-absabv)). Then $(\mathtt{inv}\,f\,h_f \cdot f - 1)\,j = (f\,j)^{-1} \cdot f\,j - 1 = 0$ by [ℚ is a field](#thm-qfield), and $|0| = 0 < \varepsilon$ by `abv_zero`, for every $\varepsilon > 0$. So `LimZero (inv f h_f · f − 1)`. The second claim is the same, with $f\,j \cdot (f\,j)^{-1} = 1$.
:::
::::

Now we pass to the quotient. A real number will be an element of it.

(def-cauchy)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy completion
```

Mathlib defines the Cauchy completion for every absolute value `abv`, and [abs_isAbsoluteValue](#thm-absabv) is the instance that lets us use it with `abv = abs`.
:::
::::

(def-cauops)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy completion operations
```

`Quotient.map₂` and `Quotient.map` need proofs that the operations respect $\approx$, and these are [the operations respect equivalence](#lem-equivops).
:::
::::

(thm-cauring)=
::::{prf:theorem} Cauchy.commRing
:enumerated: false

The Cauchy completion `Cauchy abs` satisfies the laws of [Cauchy sequences forming a commutative ring](#thm-csring), with $0$, $1$, $+$, $\cdot$, $-x$ and $x - y$ from the {term}`Cauchy completion operations`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Every element of the {term}`Cauchy completion` is `mk f` for some sequence $f$, by `Quotient.ind`, so it suffices to check each law on such elements. On them, the operations compute: `mk f + mk g ≡ mk (f + g)`, and likewise for the others, by the computation rule of `Quotient.map₂` and `Quotient.map`. For example, `(mk f + mk g) + mk h ≡ mk ((f + g) + h)`, and `mk (f + (g + h)) ≡ mk f + (mk g + mk h)`. The two sequences are equal by [Cauchy sequences form a commutative ring](#thm-csring), so their images under `mk` are equal by part 3 of the [equality laws](#lem-eq). The other laws are the same.
:::
::::

The inverse needs a case split on whether a sequence tends to zero, which no program can decide. The lemma below shows that the result doesn't depend on the chosen sequence.

(lem-cauinvwd)=
::::{prf:lemma} The inverse is well defined
:enumerated: false

For all $f, g$ in `CauSeq ℚ abs` with $f \approx g$,

$$\mathtt{mk}\,(\text{if } h : \mathrm{LimZero}\,f \text{ then } 0 \text{ else } \mathtt{inv}\,f\,h) = \mathtt{mk}\,(\text{if } h : \mathrm{LimZero}\,g \text{ then } 0 \text{ else } \mathtt{inv}\,g\,h),$$

where the conditions are decided by {term}`classical decidability <Classical decidability>`.

:::{prf:proof}
:enumerated: false
:class: dropdown

This is the proof obligation of `Quotient.liftOn` in Mathlib's definition of the {term}`inverse <Cauchy completion inverse>`. By `limZero_congr` in [add_equiv_add and the others](#lem-equivops), `LimZero f ↔ LimZero g`.

If `LimZero f`, then `LimZero g`, and both sides are `mk 0` by [evaluating if-then-else](#lem-ite) (`dite_eq_left`).

Otherwise neither tends to zero, and evaluating if-then-else turns the equation into `mk (inv f h_f) = mk (inv g h_g)`. Write $F := \mathtt{mk}\,(\mathtt{inv}\,f\,h_f)$ and $G := \mathtt{mk}\,(\mathtt{inv}\,g\,h_g)$. By [CauSeq.inv_mul_cancel and CauSeq.mul_inv_cancel](#lem-csinv) and [Quotient.eq](#lem-qeq) (`mk_eq`), $F \cdot \mathtt{mk}\,f = 1$, $G \cdot \mathtt{mk}\,g = 1$ and $\mathtt{mk}\,g \cdot G = 1$, since `mk f · mk g ≡ mk (f · g)`. Also $\mathtt{mk}\,f = \mathtt{mk}\,g$ by Quotient.eq, so $F \cdot \mathtt{mk}\,g = G \cdot \mathtt{mk}\,g$. Then, by [Cauchy.commRing](#thm-cauring),

$$F = F \cdot (\mathtt{mk}\,g \cdot G) = (F \cdot \mathtt{mk}\,g) \cdot G = (G \cdot \mathtt{mk}\,g) \cdot G = G \cdot (\mathtt{mk}\,g \cdot G) = G.$$
:::
::::

(def-cauinv)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-cauchy completion inverse
```

`Quotient.liftOn` needs a proof that the function respects $\approx$, and this is [the inverse is well defined](#lem-cauinvwd).
:::
::::

(thm-caufield)=
::::{prf:theorem} Cauchy.inv_zero, inv_mul_cancel, mul_inv_cancel, zero_ne_one, ofRat_inv, Cauchy.field
:enumerated: false

For all $x$ in `Cauchy abs` and $y : \mathbb Q$: $0^{-1} = 0$; $x \ne 0 \to x^{-1} \cdot x = 1$ and $x \cdot x^{-1} = 1$; $0 \ne 1$; and $\mathtt{ofRat}\,(y^{-1}) = (\mathtt{ofRat}\,y)^{-1}$. So `Cauchy abs` is a {term}`field`, with `ratCast q := ofRat q` and $\mathtt{ratCast}\,q = \mathtt{intCast}\,q.\mathrm{num} / \mathtt{natCast}\,q.\mathrm{den}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

The facts about `LimZero` are [zero_limZero and the others](#lem-limzero). Mathlib states them for every absolute value, and at $\mathbb Q$ they apply because $\mathrm{abs}$ is one ([abs_isAbsoluteValue](#thm-absabv)). By the {term}`Cauchy completion operations`, $0$ is `mk 0`, $1$ is `mk 1`, and `mk f · mk g ≡ mk (f · g)`.

*`inv_zero`.* `LimZero 0` by `zero_limZero`, so $0^{-1} = \mathtt{mk}\,0 = 0$ by [evaluating if-then-else](#lem-ite) (`dite_eq_left`). In the same way, if $\lnot$`LimZero f`, then $(\mathtt{mk}\,f)^{-1} = \mathtt{mk}\,(\mathtt{inv}\,f\,h)$ (`inv_mk`, by `dite_eq_right`).

*`inv_mul_cancel` and `mul_inv_cancel`.* Let $x = \mathtt{mk}\,f$, by `Quotient.inductionOn`, with $x \ne 0$. By [Quotient.eq](#lem-qeq), $\mathtt{mk}\,f = 0$ holds exactly when `LimZero (f − 0)`, that is, `LimZero f` (`mk_eq_zero`). So $\lnot$`LimZero f`, and $x^{-1} \cdot x = \mathtt{mk}\,(\mathtt{inv}\,f\,h \cdot f)$ by `inv_mk`. This is $\mathtt{mk}\,1$ by [CauSeq.inv_mul_cancel](#lem-csinv) and Quotient.eq (`Quotient.sound`). The other order is the same, with CauSeq.mul_inv_cancel.

*`zero_ne_one`.* If $\mathtt{mk}\,0 = \mathtt{mk}\,1$, then $0 \approx 1$ by Quotient.eq, so $1 \approx 0$, and `LimZero (1 − 0)`, that is, `LimZero (const 1)`. By `const_limZero`, $1 = 0$ in $\mathbb Q$, which contradicts [ℚ is a field](#thm-qfield).

*`ofRat_inv`.* $(\mathtt{ofRat}\,y)^{-1} = \mathtt{mk}\,(\text{if } h : \mathrm{LimZero}\,(\mathrm{const}\,y) \text{ then } 0 \text{ else } \mathtt{inv}\,(\mathrm{const}\,y)\,h)$. If `LimZero (const y)`, then $y = 0$ by `const_limZero`, so $y^{-1} = 0$ in $\mathbb Q$ by ℚ is a field, and both sides are `mk 0`. Otherwise `inv (const y) h` is the sequence with every value $y^{-1}$, which is `const (y⁻¹)` by definition, and both sides are equal by evaluating if-then-else.

*`Cauchy.field`.* Mathlib defines division as $x / y := x \cdot y^{-1}$. Then $\mathtt{ofRat}\,(a / b) = \mathtt{ofRat}\,a / \mathtt{ofRat}\,b$, by `ofRat_inv` and $\mathtt{ofRat}\,(a \cdot b) = \mathtt{ofRat}\,a \cdot \mathtt{ofRat}\,b$ (`ofRat_div`). Since $q = q.\mathrm{num} / q.\mathrm{den}$ in $\mathbb Q$ by ℚ is a field, $\mathtt{ratCast}\,q = \mathtt{ofRat}\,q.\mathrm{num} / \mathtt{ofRat}\,q.\mathrm{den} = \mathtt{intCast}\,q.\mathrm{num} / \mathtt{natCast}\,q.\mathrm{den}$, because the casts of the completion are those of the constant sequences. With the laws of [Cauchy.commRing](#thm-cauring), these are the fields of `Field (Cauchy abs)`.
:::
::::

## ℝ: Real (Mathlib)

Mathlib wraps the Cauchy completion in a structure, so that $\mathbb R$ is a type of its own, and defines the operations on it through the completion. This section proves the facts about $\mathbb R$ that its instances need: its ring laws, its order and its field laws.

(def-real)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real number
```
:::
::::

(def-rops)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real arithmetic
```

Unfolding the definitions, the casts are all casts of rationals: `ratCast q ≡ ⟨mk (const q)⟩`, `natCast n ≡ ratCast (natCast n)` and `intCast z ≡ ratCast (ofInt z)`, where the casts on the right are those of $\mathbb Q$.
:::
::::

(def-rinv-r)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real inverse
```
:::
::::

(def-rmk)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real from a cauchy sequence
```
:::
::::

So `ratCast q ≡ Real.mk (const q)`. The lemma below says that every real number comes from a Cauchy sequence, and when two sequences give the same real.

(lem-rext)=
::::{prf:lemma} Real.ext_cauchy, Real.ind_mk, Real.mk_eq
:enumerated: false

For all $x, y : \mathbb R$ and $f, g$ in `CauSeq ℚ abs`: if $x.\mathrm{cauchy} = y.\mathrm{cauchy}$, then $x = y$; there is $f$ with $x = \mathtt{Real.mk}\,f$; and $\mathtt{Real.mk}\,f = \mathtt{Real.mk}\,g \leftrightarrow f \approx g$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By the $\eta$ rule for structures, $x \equiv \langle x.\mathrm{cauchy}\rangle$. So if $x.\mathrm{cauchy} = y.\mathrm{cauchy}$, then $x = y$ by part 3 of the [equality laws](#lem-eq), applied to $c \mapsto \langle c\rangle$. By `Quotient.ind`, $x.\mathrm{cauchy} = \mathtt{mk}\,f$ for some $f$, and then $x = \langle \mathtt{mk}\,f\rangle \equiv \mathtt{Real.mk}\,f$. Finally, if $\mathtt{Real.mk}\,f = \mathtt{Real.mk}\,g$, then their `cauchy` fields `mk f` and `mk g` are equal by part 3 of the equality laws, so $f \approx g$ by [Quotient.eq](#lem-qeq). Conversely, $f \approx g$ gives $\mathtt{mk}\,f = \mathtt{mk}\,g$ by Quotient.eq, and so $\mathtt{Real.mk}\,f = \mathtt{Real.mk}\,g$.
:::
::::

The order on $\mathbb R$ is defined from the order on sequences, and the lemma below lets it pass to the quotient.

(lem-ltwd)=
::::{prf:lemma} The order respects equivalence
:enumerated: false

For all $f, f', g, g'$ in `CauSeq ℚ abs` with $f \approx f'$ and $g \approx g'$: $(f < g) = (f' < g')$, an equality of propositions.

:::{prf:proof}
:enumerated: false
:class: dropdown

If $f < g$, then $f' \approx f$ (by symmetry of the {term}`equivalence <Cauchy sequence equivalence>`), $f < g$ and $g \approx g'$ give $f' < g'$, by the two transport laws of the [order on Cauchy sequences](#thm-csord). The converse is the same with the primed and unprimed sequences exchanged. So $(f < g) \leftrightarrow (f' < g')$, and [propext](#ax-propext) turns this into an equality.
:::
::::

(def-rlt)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real order
```

`Quotient.liftOn₂` needs a proof that $f < g$ depends only on the classes of $f$ and $g$, and this is [the order respects equivalence](#lem-ltwd).
:::
::::

(def-rlat)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real lattice operations
```

`Quotient.map₂` needs a proof that $\sqcup$ and $\sqcap$ respect $\approx$, and this is part of [the operations respect equivalence](#lem-equivops).
:::
::::

(thm-rring)=
::::{prf:theorem} The laws in Real.commRing
:enumerated: false

For all $a, b, c : \mathbb R$, $n : \mathbb N$: $+$ and $\cdot$ are associative and commutative, $a + 0 = 0 + a = a$, $-a + a = 0$, $a \cdot 1 = 1 \cdot a = a$, $a \cdot 0 = 0 \cdot a = 0$, and $\cdot$ distributes over $+$ on both sides. Also `natCast 0 = 0`, `natCast (succ n) = natCast n + 1` and `intCast (negSucc n) = −natCast (succ n)`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib proves each law the same way: `apply ext_cauchy; simp [cauchy_add, …]`. By [Real.ext_cauchy](#lem-rext), it suffices that both sides have equal `cauchy` fields. The {term}`operations <Real arithmetic>` compute on those fields: $(a + b).\mathrm{cauchy} \equiv a.\mathrm{cauchy} + b.\mathrm{cauchy}$ (`cauchy_add`), and likewise for $0$, $1$, $\cdot$, $-$ and the casts, where $(\mathtt{natCast}\,n).\mathrm{cauchy} \equiv \mathtt{natCast}\,n$ in the completion. So each law becomes the same law in the Cauchy completion, which holds by [Cauchy.commRing](#thm-cauring). Rewriting uses the [equality laws](#lem-eq).
:::
::::

(thm-rord)=
::::{prf:theorem} Real.mk_lt, Real.mk_le, Real.partialOrder, le_total, Real.ratCast_lt
:enumerated: false

For all $a, b : \mathbb R$, $f, g$ in `CauSeq ℚ abs` and $x, y : \mathbb Q$: $\mathtt{Real.mk}\,f < \mathtt{Real.mk}\,g \leftrightarrow f < g$ and $\mathtt{Real.mk}\,f \le \mathtt{Real.mk}\,g \leftrightarrow f \le g$; $\le$ is reflexive, transitive, antisymmetric and total; $a < b \leftrightarrow a \le b \land \lnot(b \le a)$; and $\mathtt{ratCast}\,x < \mathtt{ratCast}\,y \leftrightarrow x < y$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Facts about the order on sequences are the [order on Cauchy sequences](#thm-csord). Rewriting uses the [equality laws](#lem-eq).

*`Real.mk_lt`.* $\mathtt{Real.mk}\,f < \mathtt{Real.mk}\,g$ is `Quotient.liftOn₂ ⟦f⟧ ⟦g⟧ (· < ·) _`, which is definitionally $f < g$. *`Real.mk_le`.* $\mathtt{Real.mk}\,f \le \mathtt{Real.mk}\,g$ is $\mathtt{Real.mk}\,f < \mathtt{Real.mk}\,g \lor \mathtt{Real.mk}\,f = \mathtt{Real.mk}\,g$, which holds exactly when $f < g \lor f \approx g$ by `Real.mk_eq` in [Real.ext_cauchy and the others](#lem-rext), and that is $f \le g$.

*`Real.partialOrder` and `le_total`.* By `Real.ind_mk`, every real number is $\mathtt{Real.mk}$ of a sequence, so each law becomes, by `mk_lt` and `mk_le`, the same law for sequences: `lt_iff_le_not_ge`, `le_refl` and `le_trans` of the Preorder on sequences, and `CauSeq.le_total`. Antisymmetry is `CauSeq.le_antisymm`, which gives $f \approx g$, and so $\mathtt{Real.mk}\,f = \mathtt{Real.mk}\,g$ by `Real.mk_eq`.

*`Real.ratCast_lt`.* $\mathtt{ratCast}\,x \equiv \mathtt{Real.mk}\,(\mathrm{const}\,x)$ (`mk_const`), so by `mk_lt` it is `const_lt`.
:::
::::

(thm-rlat)=
::::{prf:theorem} $\mathbb R$ is a distributive lattice
:enumerated: false

For all $a, b, c : \mathbb R$: $a \le a \sqcup b$, $b \le a \sqcup b$, and $a \le c \to b \le c \to a \sqcup b \le c$; $a \sqcap b \le a$, $a \sqcap b \le b$, and $a \le b \to a \le c \to a \le b \sqcap c$; and $(a \sqcup b) \sqcap (a \sqcup c) \le a \sqcup (b \sqcap c)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By [Real.ind_mk](#lem-rext), write $a$, $b$ and $c$ as $\mathtt{Real.mk}$ of sequences $f$, $g$ and $h$. The {term}`lattice operations <Real lattice operations>` compute: $\mathtt{Real.mk}\,f \sqcup \mathtt{Real.mk}\,g \equiv \mathtt{Real.mk}\,(f \sqcup g)$, and likewise for $\sqcap$. By the [order on ℝ](#thm-rord), $\mathtt{Real.mk}\,f \le \mathtt{Real.mk}\,g$ holds exactly when $f \le g$, so the first six laws are the [lattice laws for Cauchy sequences](#thm-cslat). For the last, the lattice laws for Cauchy sequences give $f \sqcup (g \sqcap h) = (f \sqcup g) \sqcap (f \sqcup h)$, so the two sides are equal reals, and $\le$ follows by reflexivity.
:::
::::

(thm-rsor)=
::::{prf:theorem} Real.zero_lt_one, Real.instIsOrderedAddMonoid, Real.mk_pos
:enumerated: false

For all $a, b, c : \mathbb R$ and $f$ in `CauSeq ℚ abs`: $0 < 1$; $a \le b \to c + a \le c + b$; and $0 < \mathtt{Real.mk}\,f \leftrightarrow \mathrm{Pos}\,f$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Facts about the order on $\mathbb R$ are the [order on ℝ](#thm-rord), and algebra on sequences uses [Cauchy sequences form a commutative ring](#thm-csring). Rewriting uses the [equality laws](#lem-eq).

*`Real.zero_lt_one`.* $0 \equiv \mathtt{ratCast}\,0$ and $1 \equiv \mathtt{ratCast}\,1$, so by `Real.ratCast_lt` it suffices that $0 < 1$ in $\mathbb Q$, which is part of [ℚ is a strict ordered ring](#thm-qsor). From it Mathlib gets the instances `Nontrivial ℝ` ($0 \ne 1$) and `ZeroLEOneClass ℝ` ($0 \le 1$).

*`Real.instIsOrderedAddMonoid`.* Let $a \le b$, so $a = b$ or $a < b$. If $a = b$, there is nothing to prove. If $a < b$, write $a$, $b$ and $c$ as $\mathtt{Real.mk}$ of $f$, $g$ and $h$, by `Real.ind_mk` in [Real.ext_cauchy and the others](#lem-rext). Then `Pos (g − f)`, and $(h + g) - (h + f) = g - f$ (`add_sub_add_right_eq_sub`), so $h + f < h + g$, and $\mathtt{Real.mk}\,h + \mathtt{Real.mk}\,f \equiv \mathtt{Real.mk}\,(h + f)$.

*`Real.mk_pos`.* $0 \equiv \mathtt{Real.mk}\,0$, so $0 < \mathtt{Real.mk}\,f$ is `Pos (f − 0)` by `Real.mk_lt`, and $f - 0 = f$.
:::
::::

(thm-rfield)=
::::{prf:theorem} The laws in Real.instField
:enumerated: false

For all $a : \mathbb R$, every rational $q$ and every nonnegative rational $p$: $a \ne 0 \to a \cdot a^{-1} = 1$; $0^{-1} = 0$; $\mathtt{ratCast}\,q = \mathtt{intCast}\,q.\mathrm{num} / \mathtt{natCast}\,q.\mathrm{den}$; and $\mathtt{nnratCast}\,p = \mathtt{natCast}\,p.\mathrm{num} / \mathtt{natCast}\,p.\mathrm{den}$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Rewriting uses the [equality laws](#lem-eq). Every real number is $\langle u\rangle$ for $u := a.\mathrm{cauchy}$, by the $\eta$ rule, and $\langle u\rangle^{-1} \equiv \langle u^{-1}\rangle$, $\langle u\rangle \cdot \langle v\rangle \equiv \langle u \cdot v\rangle$, by the definitions of the {term}`real inverse` and the {term}`real arithmetic`.

*`mul_inv_cancel`.* Let $\langle u\rangle \ne 0$. By commutativity ([the laws in Real.commRing](#thm-rring)), it suffices that $\langle u\rangle^{-1} \cdot \langle u\rangle = \langle u^{-1} \cdot u\rangle$ is $1 \equiv \langle 1\rangle$. Since $\langle\cdot\rangle$ is injective ([Real.ext_cauchy](#lem-rext)), $u \ne 0$, and $u^{-1} \cdot u = 1$ by `inv_mul_cancel` in [the Cauchy completion is a field](#thm-caufield).

*`inv_zero`.* $0^{-1} \equiv \langle 0^{-1}\rangle = \langle 0\rangle \equiv 0$, by `Cauchy.inv_zero`.

*`ratCast_def`.* $\mathtt{ratCast}\,q \equiv \langle \mathtt{ratCast}\,q\rangle$, and in the completion $\mathtt{ratCast}\,q = \mathtt{intCast}\,q.\mathrm{num} / \mathtt{natCast}\,q.\mathrm{den}$ by `Cauchy.field`. Division is $x / y := x \cdot y^{-1}$ on both sides, so $\langle u / v\rangle = \langle u\rangle / \langle v\rangle$ (`ofCauchy_div`), and the casts of $\mathbb R$ wrap those of the completion. *`nnratCast_def`* is the same.
:::
::::

The last steps compare real numbers with the terms of a sequence. The lemma below says that a real number that is eventually below the terms of a sequence is below its limit.

## Instances on ℝ (Mathlib)

The last step fills in the classes for $\mathbb R$. As for $\mathbb Q$, each instance takes the operations defined on `Real` and the theorems proved about them. Once $\mathbb R$ is a strict ordered ring, Mathlib proves that it is Archimedean, by comparing real numbers with the rationals in their sequences, and so gives it a floor function.

(def-rinst-ring)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real commutative ring
```

The laws of a commutative ring, and of the casts, are those of [ℝ is a commutative ring](#thm-rring), with `natCast 0 ≡ 0`. The laws of `npow`, `nsmul` and `zsmul` hold by their recursive definitions.
:::
::::

(def-rinst-pord)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real partial order
```

The laws are part of the [order on ℝ](#thm-rord).
:::
::::

(def-rinst-lat)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real lattice
```

The laws are [ℝ is a distributive lattice](#thm-rlat).
:::
::::

(def-rinst-ord)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real linear order
```

The hypothesis $a \le b \lor b \le a$ of the {term}`linear order of a lattice` is the totality in the [order on ℝ](#thm-rord).
:::
::::

(def-rinst-field)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real field
```

The laws are [ℝ is a field](#thm-rfield) and the algebra of [ℝ is a commutative ring](#thm-rring). $a / b = a \cdot b^{-1}$ holds by definition, and so do the laws of `zpow`. The law $\exists\,a\,b, a \ne b$ holds with $0$ and $1$: $0 < 1$ by [ℝ is an ordered ring](#thm-rsor), and $0 = 1$ would give $0 < 0$, which the [order on ℝ](#thm-rord) excludes. For `nnratCast`, a rational $q \ge 0$ has $0 \le q.\mathrm{num}$ by [Rat.blt compares cross products](#lem-rblt), so $q.\mathrm{num} = \mathtt{ofNat}\,(\mathtt{natAbs}\,q.\mathrm{num})$ and `intCast q.num = natCast (natAbs q.num)`, which turns the law for `nnratCast` into the law for `ratCast`.
:::
::::

(thm-rsori)=
::::{prf:theorem} Real.instIsStrictOrderedRing
:enumerated: false

$\mathbb R$, with the instances `CommRing ℝ` and `PartialOrder ℝ`, is a {term}`strict ordered ring`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib applies [IsStrictOrderedRing.of_mul_pos](#lem-ofmulpos). The ring laws are [the laws in Real.commRing](#thm-rring), and the laws of the order are the [order on ℝ](#thm-rord). Translation, $0 \le 1$ and $0 \ne 1$ are the instances of [Real.zero_lt_one and the others](#thm-rsor). For $0 < a \to 0 < b \to 0 < a \cdot b$, write $a$ and $b$ as $\mathtt{Real.mk}$ of $f$ and $g$, by `Real.ind_mk` in [Real.ext_cauchy and the others](#lem-rext). By `Real.mk_pos`, the hypotheses say `Pos f` and `Pos g`, so `Pos (f · g)` by `CauSeq.mul_pos` in [not_limZero_of_pos and the others](#lem-pos), and that is $0 < \mathtt{Real.mk}\,(f \cdot g) \equiv a \cdot b$.
:::
::::

(lem-mkle)=
::::{prf:lemma} le_mk_of_forall_le, mk_le_of_forall_le
:enumerated: false

For every $x : \mathbb R$ and every $f$ in `CauSeq ℚ abs`: if $x \le \mathtt{ratCast}\,(f\,j)$ for all $j$ from some index on, then $x \le \mathtt{Real.mk}\,f$; and if $\mathtt{ratCast}\,(f\,j) \le x$ for all $j$ from some index on, then $\mathtt{Real.mk}\,f \le x$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Facts about the order on $\mathbb R$ are the [order on ℝ](#thm-rord), and inequalities on $\mathbb Q$ are the [order on ℚ](#thm-qord), [ℚ is a strict ordered ring](#thm-qsor), [ℚ is a field](#thm-qfield) and [ℚ is a commutative ring](#thm-qring).

*`le_mk_of_forall_le`.* Write $x = \mathtt{Real.mk}\,h$, by `Real.ind_mk` in [Real.ext_cauchy and the others](#lem-rext). By totality (`le_of_not_gt`), it suffices to refute $\mathtt{Real.mk}\,f < \mathtt{Real.mk}\,h$, that is, $f < h$ by `Real.mk_lt`. So suppose that `Pos (h − f)` holds with $K > 0$. By [exists_forall_ge_and](#lem-forallge), applied twice, there is $i$ such that for every $j \ge i$: $x \le \mathtt{ratCast}\,(f\,j)$; $K \le h\,j - f\,j$; and $|f\,k - f\,j| < K/2$ for all $k \ge j$, by `cauchy₃` in the [closure lemma](#lem-csclosed). We show $\mathtt{ratCast}\,(f\,i) < x$, which contradicts $x \le \mathtt{ratCast}\,(f\,i)$. Since $\mathtt{ratCast}\,(f\,i) \equiv \mathtt{Real.mk}\,(\mathrm{const}\,(f\,i))$, by `Real.mk_lt` it is `Pos (h − const (f i))`. For $j \ge i$, `abs_lt` in the [lemmas on abs](#lem-abs) gives $-K/2 < f\,j - f\,i$, and adding $K \le h\,j - f\,j$ gives $K - K/2 \le h\,j - f\,i$ (`add_le_add`, `sub_add_sub_cancel`). Since $K - K/2 = K/2 > 0$ (`sub_self_div_two`, `half_pos`), `Pos (h − const (f i))` holds with $K/2$.

*`mk_le_of_forall_le`.* $\mathtt{Real.mk}\,f \le x$ holds exactly when $-x \le -\mathtt{Real.mk}\,f$ (`neg_le_neg_iff`, by [Real.instIsStrictOrderedRing](#thm-rsori) and [the laws in Real.commRing](#thm-rring)), and $-\mathtt{Real.mk}\,f \equiv \mathtt{Real.mk}\,(-f)$. From some index on, $-x \le -\mathtt{ratCast}\,(f\,j) = \mathtt{ratCast}\,((-f)\,j)$, since the cast keeps negation ([the laws in Real.instField](#thm-rfield)). So `le_mk_of_forall_le` applies to $-f$.
:::
::::

(thm-arch)=
::::{prf:theorem} Real.instArchimedean
:enumerated: false

$\mathbb R$ is {term}`Archimedean`.

:::{prf:proof}
:enumerated: false
:class: dropdown

$\mathbb R$ is a field with a linear order that is a strict ordered ring, by [the laws in Real.instField](#thm-rfield) and [Real.instIsStrictOrderedRing](#thm-rsori). So by `archimedean_iff_rat_le` in the [Archimedean criteria](#lem-archiff), it suffices that every $x : \mathbb R$ is below some $\mathtt{ratCast}\,M$. Write $x = \mathtt{Real.mk}\,f$, by `Real.ind_mk` in [Real.ext_cauchy and the others](#lem-rext). By `bounded′` in the [closure lemma](#lem-csclosed), there is $M$ with $|f\,i| < M$ for all $i$, so $f\,i < M$ by `abs_lt` in the [lemmas on abs](#lem-abs), and $\mathtt{ratCast}\,(f\,i) \le \mathtt{ratCast}\,M$, because the cast keeps $\le$ (`Rat.cast_le`, from the [order on ℚ](#thm-qord) and the order laws of $\mathbb R$). Then $\mathtt{Real.mk}\,f \le \mathtt{ratCast}\,M$ by [mk_le_of_forall_le](#lem-mkle), with index $0$.
:::
::::

(def-rfloor)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real floor
```
:::
::::

## Completeness of ℝ (Mathlib)

Every nonempty set of real numbers with an upper bound has a least upper bound. Mathlib proves it, [Real.exists_isLUB](#thm-lub), by computing with floors, defines `sSup` and `sInf` from it, and so makes $\mathbb R$ a {term}`conditionally complete linear order`.

(thm-lub)=
::::{prf:theorem} Real.exists_isLUB
:enumerated: false

Every nonempty set $s$ of real numbers that is bounded above has a least upper bound: there is $x$ with `IsLUB s x`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $L \in s$, and let $U$ be an upper bound of $s$. Order and algebra in $\mathbb R$ use [Real.instIsStrictOrderedRing](#thm-rsori), [the laws in Real.instField](#thm-rfield), [the laws in Real.commRing](#thm-rring) and the [order on ℝ](#thm-rord), and in $\mathbb Q$ they use [ℚ is a field](#thm-qfield), [ℚ is a strict ordered ring](#thm-qsor) and the [order on ℚ](#thm-qord). The casts $\mathbb Z \to \mathbb R$ and $\mathbb Q \to \mathbb R$ keep and reflect $\le$ and $<$ (`Int.cast_le`, `Rat.cast_lt`), using also [ℤ is a strict ordered ring](#thm-zsor), and they keep the operations.

*Greatest integers.* For $d : \mathbb N$, let $S_d$ be the set of integers $m$ with $\mathtt{intCast}\,m \le y \cdot d$ for some $y \in s$. Since $\mathbb R$ is [Archimedean](#thm-arch), `exists_int_gt` in the [Archimedean lemmas](#lem-exnat) gives an integer $k > U$. Every $m \in S_d$ has $m \le k \cdot d$, since $\mathtt{intCast}\,m \le y \cdot d \le k \cdot d$ for $y \le U < k$ and $0 \le d$. Also $\lfloor L \cdot d\rfloor \in S_d$, with $y := L$, by `Int.floor_le` in the [floor lemmas](#lem-floor), for the {term}`real floor`. So [Int.exists_greatest_of_bdd](#lem-intgreatest) gives a greatest element of $S_d$, and Mathlib's `choose` tactic picks one for each $d$ ({term}`Classical choose`). This defines $f : \mathbb N \to \mathbb Z$.

*Two bounds.* Let $n > 0$, and write $f\,n / n$ for the rational $\mathtt{intCast}\,(f\,n) / \mathtt{natCast}\,n$ and its cast to $\mathbb R$.

1. Some $y \in s$ has $f\,n / n \le y$: $f\,n \in S_n$ gives $y$ with $\mathtt{intCast}\,(f\,n) \le y \cdot n$, and dividing by $n > 0$ keeps $\le$ (`div_le_iff₀`).
2. Every $y \in s$ has $y - n^{-1} < f\,n / n$: $y \cdot n - 1 < \lfloor y \cdot n\rfloor$ by `Int.sub_one_lt_floor`, and $\lfloor y \cdot n\rfloor \le f\,n$ because $\lfloor y \cdot n\rfloor \in S_n$ by `Int.floor_le`. Dividing by $n$ gives the claim (`lt_div_iff₀`, `sub_mul`, `inv_mul_cancel₀`).

*A Cauchy sequence.* Let $g\,n := f\,n / n$ in $\mathbb Q$, and let $\varepsilon > 0$ in $\mathbb Q$. Let $N := \lceil \varepsilon^{-1}\rceil_+$, the natural ceiling for the {term}`rational floor ring`. For $j, k \ge N$, `Nat.le_ceil` gives $\varepsilon^{-1} \le N \le j$, so $0 < j$ because $0 < \varepsilon^{-1}$, and likewise $\varepsilon^{-1} \le k$ and $0 < k$. Take $y \in s$ with $g\,j \le y$ by bound 1. By bound 2 for $k$, $y - k^{-1} < g\,k$, so $g\,j - g\,k < k^{-1}$ in $\mathbb R$, hence in $\mathbb Q$ by `Rat.cast_lt`, and $k^{-1} \le \varepsilon$ because $\varepsilon^{-1} \le k$ (`inv_le_comm₀`). So $g\,j - g\,k < \varepsilon$ for all $j, k \ge N$. Exchanging $j$ and $k$, $-\varepsilon < g\,j - g\,N$, and `abs_lt` in the [lemmas on abs](#lem-abs) gives $|g\,j - g\,N| < \varepsilon$ for $j \ge N$.

*The least upper bound* is $x := \mathtt{Real.mk}\,g$. It is an upper bound: let $a \in s$. By `le_of_forall_lt_imp_le_of_dense` in the [density lemmas](#lem-dense), it suffices that $z \le x$ for every $z < a$. `exists_nat_gt` gives $K : \mathbb N$ with $(a - z)^{-1} < K$. For $n \ge K$, $0 < n$ and $n^{-1} \le a - z$, so $z \le a - n^{-1} < g\,n$ by bound 2, and [le_mk_of_forall_le](#lem-mkle) gives $z \le x$. It is below every upper bound $y$: for $n \ge 1$, bound 1 gives an element of $s$ above $g\,n$, which is at most $y$, so $x \le y$ by `mk_le_of_forall_le`.
:::
::::

(def-rssup)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real supremum and infimum
```

The definition uses the proof that a least upper bound exists, [Real.exists_isLUB](#thm-lub).
:::
::::

(thm-csup)=
::::{prf:theorem} Real.isLUB_sSup, Real.isGLB_sInf, and the two unbounded cases
:enumerated: false

For every set $s$ of real numbers: if $s$ is nonempty and bounded above, then `IsLUB s (sSup s)`; if $s$ is nonempty and bounded below, then `IsGLB s (sInf s)`; if $s$ is not bounded above, then `sSup s = sSup ∅`; and if $s$ is not bounded below, then `sInf s = sInf ∅`.

:::{prf:proof}
:enumerated: false
:class: dropdown

Rewriting uses the [equality laws](#lem-eq).

*`Real.isLUB_sSup`.* The condition of the {term}`supremum <Real supremum and infimum>` holds, so `sSup s` is `Classical.choose (Real.exists_isLUB _ _)` by [evaluating if-then-else](#lem-ite) (`dite_eq_left`), and `Classical.choose_spec` says that it is a least upper bound, by [Real.exists_isLUB](#thm-lub).

*`Real.isGLB_sInf`.* `sInf s` is $-$`sSup (−s)`. If $s$ is nonempty and bounded below, then $-s$ is nonempty and bounded above, so `sSup (−s)` is a least upper bound of $-s$. Negation reverses $\le$ (by [Real.instIsStrictOrderedRing](#thm-rsori) and [the laws in Real.commRing](#thm-rring)), so its negative is a greatest lower bound of $s$ (`isLUB_neg'`).

*The unbounded cases.* If $s$ is not bounded above, the condition fails, so `sSup s` $= 0$ by evaluating if-then-else; and $\emptyset$ is not nonempty, so `sSup ∅` $= 0$ as well. If $s$ is not bounded below, then $-s$ is not bounded above, so `sInf s` $= -0$, and `sInf ∅` $= -$`sSup ∅` $= -0$ in the same way.
:::
::::

(def-rinst-cclo)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-real conditionally complete linear order
```

The laws for `sSup` and `sInf` on bounded sets, and on unbounded ones, are [sSup and sInf on ℝ](#thm-csup), and the existence of least upper bounds is [Real.exists_isLUB](#thm-lub). Greatest lower bounds exist because `sInf s` is one. The law `IsLUB s a → IsLUB s (sSup s)` follows from sSup and sInf on ℝ when $s$ is nonempty, since $a$ is an upper bound. When $s$ is empty, `IsLUB s a` can't hold: every real number is an upper bound of $s$, so $a \le a - 1$, which [ℝ is an ordered ring](#thm-rsor) excludes. Whether $s$ is empty is decided by {term}`classical decidability <Classical decidability>`. The dual law is the same.
:::
::::

Every part of the goal is now in place. A {term}`real number` is a Cauchy sequence of rationals, up to sequences that tend to zero, wrapped in the structure `Real`. The instances above make it a {term}`field` ([real field](#def-rinst-field)), a {term}`linear order` ([real linear order](#def-rinst-ord)), a {term}`strict ordered ring` ([ℝ is a strict ordered ring](#thm-rsori)), and a {term}`conditionally complete linear order` ([real conditionally complete linear order](#def-rinst-cclo)). Together these four facts are what Mathlib means by $\mathbb R$: a complete ordered field.
