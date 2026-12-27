---
title: "The Lean kernel"
subtitle: "Primitives, logic, quotients and the three axioms"
label: page-type-theory-kernel
# subject: "Type theory"
description: "What the Lean kernel provides (universes, dependent functions, inductive types, definitional equality and quotients), the logical connectives, Booleans and decidability that Lean's core library builds on them, and the three axioms, Quot.sound, propext and Classical.choice, with function extensionality and the law of excluded middle that they prove."
---

## Primitives: the Lean kernel {topics}`Lean kernel, Inductive type, Dependent function type`

Lean checks every definition and proof with a small program, its kernel. Everything in this chapter is built from five things the kernel provides. They are accepted without definition, so they have no definition boxes and no proofs.

**Universes, `Sort u`.** Every type is itself an element of a type, and the types of types are the universes `Sort 0`, `Sort 1`, `Sort 2`, …. `Sort 0` is written `Prop`, and its elements are *propositions*. The elements of a proposition are its proofs, and the kernel treats every two proofs of the same proposition as definitionally equal (proof irrelevance, in the paragraph on definitional equality below), so a proposition records only whether it holds. `Sort (u + 1)` is written `Type u`, and `Type 0` is written `Type`. The natural numbers, integers, rationals and reals are all elements of `Type`.

**Dependent function types, `(x : α) → β x`.** For a type $\alpha$ and a type $\beta\,x$ for every $x : \alpha$, an element $f$ of `(x : α) → β x` gives an element $f\,a : \beta\,a$ for every $a : \alpha$. When $\beta$ does not depend on $x$, this is the ordinary function type $\alpha \to \beta$, whose elements are exactly the functions from $\alpha$ to $\beta$: it is the item [Function sets](#interface-function-sets) of the interface. Functions are written `fun x ↦ t`, or $x \mapsto t$ in this chapter, and $f\,a$ applies $f$ to $a$. When every $\beta\,x$ is a proposition, `(x : α) → β x` is the proposition $\forall x : \alpha,\ \beta\,x$, and a proof of it is a function that turns every $a$ into a proof of $\beta\,a$. In the same way, an implication $p \to q$ between propositions is the type of functions from proofs of $p$ to proofs of $q$.

**Inductive types.** A declaration `inductive T` lists the *constructors* of $T$, the ways to build an element of $T$, and the kernel generates the *recursor* `T.rec`. The recursor defines a function out of $T$ by saying what it does on each constructor, and it comes with computation rules that say how such a function evaluates on a constructor. When the recursor's values are proofs, it is a principle of proof by induction. A *structure* is an inductive type with a single constructor: the constructor's arguments are the structure's *fields*, $x.\mathrm{f}$ is the field $\mathrm{f}$ of $x$, and `⟨a, b, …⟩` is the element with fields $a, b, \ldots$. A *class* is a structure whose elements, called *instances*, Lean finds by itself when they are needed: declaring an instance of `CommRing ℚ` is how $\mathbb Q$ becomes a commutative ring.

**Definitional equality, $\equiv$.** Two terms are definitionally equal when the kernel can turn one into the other by unfolding definitions, by applying a `fun` to its argument, by a recursor's computation rules, by the $\eta$ rules ($f \equiv (x \mapsto f\,x)$ for a function, and $x \equiv$ `⟨x.f, …⟩` for a structure), and by proof irrelevance. Definitionally equal terms are interchangeable everywhere: a proof of $P\,a$ is a proof of $P\,b$ when $a \equiv b$. In the definitions below, `:=` means "is defined to be", and `:⇔` defines a proposition.

**Quotients, `Quot`.** For every type $\alpha$ and every relation $r : \alpha \to \alpha \to \mathrm{Prop}$, the kernel provides a type `Quot r` and a function `Quot.mk r : α → Quot r`, together with two principles:

- `Quot.lift f h : Quot r → β` is a function on `Quot r` for every function $f : \alpha \to \beta$ and every proof $h$ that $r\,a\,b$ implies $f\,a = f\,b$ for all $a, b$. (Equality, $=$, is an inductive type, defined in the next section.)
- `Quot.ind` says that a property of the elements of `Quot r` that holds of `Quot.mk r a` for every $a : \alpha$ holds of every element.

The computation rule `Quot.lift f h (Quot.mk r a) ≡ f a` says how a lifted function evaluates. Nothing here says when `Quot.mk r a = Quot.mk r b`. The axiom [Quot.sound](#type-theory-axiom-quotient-soundness), in the section on quotients below, adds that.

## Logic and core types (Lean core)

Lean's core library defines equality, the logical connectives and the Booleans as inductive types. A proof of a conjunction, say, is then an element built by the conjunction's constructor, and the recursors give the usual rules of logic.

(type-theory-def-equality)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-equality in lean
```
:::
::::

Every rule for equality follows from its recursor.

(type-theory-lemma-equality-laws)=
::::{prf:lemma} Equality laws {topics}`Equality; in Lean`
:enumerated: false

For all types $\alpha$ and $\beta$, all $a, b, c : \alpha$, every function $f : \alpha \to \beta$ and every type $P\,x$ for each $x : \alpha$:

1. if $a = b$, then $b = a$;
2. if $a = b$ and $b = c$, then $a = c$;
3. if $a = b$, then $f\,a = f\,b$;
4. if $a = b$, then every element of $P\,a$ gives an element of $P\,b$. In particular, when $P\,a$ is a proposition, $P\,a$ implies $P\,b$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Part 4 is `Eq.ndrec`, the recursor `Eq.rec` of {term}`equality <Equality in Lean>` with a family $C$ that does not depend on the proof, applied with $C := P$. Lean names it `Eq.subst` when $P\,a$ is a proposition. The other parts are part 4 for well-chosen $P$: Lean core proves part 1 (`Eq.symm`), part 2 (`Eq.trans`) and part 3 (`congrArg`) with `▸`, which applies `Eq.ndrec` with the $P$ below. For part 3, take $P\,x := (f\,a = f\,x)$: the element `Eq.refl (f a)` of $P\,a$ gives an element of $P\,b$, which is a proof of $f\,a = f\,b$. For part 1, take $P\,x := (x = a)$: `Eq.refl a` is a proof of $P\,a$, so we get $P\,b$, which is $b = a$. For part 2, take $P\,x := (a = x)$: the given proof of $a = b$ is a proof of $P\,b$, and $b = c$ turns it into a proof of $P\,c$, which is $a = c$.
:::
::::

(type-theory-def-true)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-true in lean
```
:::
::::

(type-theory-def-false)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-false in lean
```
:::
::::

(type-theory-def-negation)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-negation in lean
```
:::
::::

(type-theory-def-inequality)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-inequality in lean
```
:::
::::

(type-theory-def-conjunction)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-conjunction in lean
```
:::
::::

(type-theory-def-disjunction)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-disjunction in lean
```
:::
::::

(type-theory-def-logical-equivalence)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-logical equivalence in lean
```
:::
::::

(type-theory-def-existential-quantifier)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-existential quantifier in lean
```
:::
::::

Because $\exists x, p\,x$ is a proposition, its recursor only produces proofs: it never hands out the witness $w$ as data.

Recursion on $\mathbb N$ that is not structural, such as strong induction, rests on accessibility. Accessibility concerns a relation on a type, unlike a {term}`well-founded <Well-Founded>` structure of definitions.

(type-theory-def-accessibility)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-accessibility in lean
```
:::
::::

(type-theory-def-well-founded-relation)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-well-founded relation in lean
```
:::
::::

(type-theory-def-well-founded-recursion)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-well-founded recursion in lean
```
:::
::::

(type-theory-def-subtype)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-subtype in lean
```
:::
::::

Propositions record whether something holds, but a program cannot branch on a proof. The Booleans are the data that a program branches on, and a decidable proposition is one that comes with a Boolean answering it.

(type-theory-def-boolean)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-boolean in lean
```
:::
::::

(type-theory-def-boolean-and)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-boolean and in lean
```
:::
::::

(type-theory-def-boolean-reflection)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-boolean reflection in lean
```
:::
::::

(type-theory-def-decidable-proposition)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-decidable proposition in lean
```
:::
::::

(type-theory-def-decision-from-proof)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-decision from a proof in lean
```
:::
::::

(type-theory-def-decision-from-disproof)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-decision from a disproof in lean
```
:::
::::

A proof of $p$, or of its negation, therefore decides $p$.

(type-theory-def-dependent-if-then-else)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-dependent if-then-else in lean
```
:::
::::

(type-theory-def-if-then-else)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-if-then-else in lean
```
:::
::::

(type-theory-lemma-if-then-else)=
::::{prf:lemma} dite_eq_left, dite_eq_right, ite_eq_left, ite_eq_right {topics}`Definition by cases; in Lean`
:enumerated: false

For every {term}`decidable proposition <Decidable proposition in Lean>` $c$ and all $t : c \to \alpha$ and $e : \lnot c \to \alpha$: for every proof $h$ of $c$, `dite c t e` $= t\,h$ (`dite_eq_left`), and for every proof $h$ of $\lnot c$, `dite c t e` $= e\,h$ (`dite_eq_right`). For all $a, b : \alpha$, $c$ implies (`if c then a else b`) $= a$ (`ite_eq_left`), and $\lnot c$ implies (`if c then a else b`) $= b$ (`ite_eq_right`).

:::{prf:proof}
:enumerated: false
:class: dropdown

Lean proves each equation by cases on the instance of {term}`Decidable <Decidable proposition in Lean>` $c$, which is `⟨d, r⟩` for a {term}`Boolean <Boolean in Lean>` $d$ and a proof $r$ of `Bool.Reflects d c`. By the definition of the {term}`dependent if-then-else <Dependent if-then-else in Lean>`, `dite c t e` is then `Bool.rec` on $d$, applied to $r$. We split on $d$, by `Bool.rec`.

If $d$ is `true`, then $r$ is a proof of $c$, and `dite c t e` $\equiv t\,r$ by the computation rule of `Bool.rec`. For a proof $h$ of $c$, $t\,r \equiv t\,h$, because $r$ and $h$ are proofs of the same proposition, so `dite c t e` $= t\,h$ by `Eq.refl`. For a proof $h$ of $\lnot c$ ({term}`negation <Negation in Lean>`), $h\,r$ is a proof of {term}`False <False in Lean>`, and `absurd r h`, which is `False.rec` applied to $h\,r$, turns it into a proof of `dite c t e` $= e\,h$.

If $d$ is `false`, then $r$ is a proof of $\lnot c$, and `dite c t e` $\equiv e\,r$. The same two arguments, with $c$ and $\lnot c$ exchanged, give `dite c t e` $= e\,h$ for a proof $h$ of $\lnot c$, and the equation with $t\,h$ for a proof $h$ of $c$, since then $r\,h$ is a proof of `False`.

Lean proves `ite_eq_left` and `ite_eq_right` separately, by the same case split on the instance. Since `if c then a else b` is `dite c (fun _ ↦ a) (fun _ ↦ b)`, by the definition of {term}`if-then-else <If-then-else in Lean>`, the two cases compute in the same way, with $t := (\_ \mapsto a)$ and $e := (\_ \mapsto b)$, and give `if c then a else b` $= a$ for a proof of $c$ and $= b$ for a proof of $\lnot c$. Each equation is a proof of an {term}`equality <Equality in Lean>`.
:::
::::

Comparing two elements has three possible results, which Lean collects in a type of its own.

(type-theory-def-ordering)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-ordering in lean
```
:::
::::

(type-theory-def-comparison-by-less-and-equal)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-comparison by less and equal in lean
```
:::
::::

Two more small types complete Lean core's toolkit. `Option α` is $\alpha$ with one extra element, `none`, since its other elements are the `some a`. `Unit` has exactly one element, `()`, since its one constructor has no arguments, which proves the item [A one-element set](#interface-one-element-set) of the interface. Together they give the [disjoint union](#interface-disjoint-unions) of a type with a one-element type, which Mathlib uses to add $\infty$ to the nonnegative real numbers.

(type-theory-def-option-type)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-option type in lean
```
:::
::::

(type-theory-def-unit-type)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-unit type in lean
```
:::
::::

## Quotients and classical logic (Lean core)

The kernel's quotient `Quot r` works for every relation $r$. Lean core builds the quotient by an equivalence relation on top of it, and that is the form Mathlib uses for Cauchy sequences. This section also states the chapter's three axioms and the two classical tools they give: the law of excluded middle, and a way to pick an element whose existence has only been proved.

(type-theory-def-setoid)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-setoid in lean
```
:::
::::

(type-theory-def-quotient)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-quotient in lean
```
:::
::::

(type-theory-def-quotient-lift)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-quotient lift in lean
```
:::
::::

By the kernel's computation rule, `Quotient.lift f h ⟦a⟧ ≡ f a`. Lean's theorem `Quotient.ind` is the kernel's `Quot.ind` for a quotient by a setoid: a property of the elements of `Quotient s` that holds of `⟦a⟧` for every $a : \alpha$ holds of every element, and `Quotient.inductionOn` is the same with its argument first.

The kernel's computation rule says only how a lifted function acts on `Quot.mk r a`. It says nothing about when two elements of `Quot r` are equal. Two axioms fill that gap.

(type-theory-axiom-quotient-soundness)=
:::{prf:axiom} Quot.sound {topics}`Quotient in Lean; axiom`
:enumerated: false

For every relation $r$ on a type $\alpha$ and all $a, b : \alpha$, if $r\,a\,b$, then `Quot.mk r a = Quot.mk r b`.
:::

The Quot.sound axiom above is what makes related elements equal in a quotient. Every law on $\mathbb R$ uses it, because two Cauchy sequences with the same limit give the same real number only through it. It also proves function extensionality, [funext](#type-theory-theorem-function-extensionality) below.

(type-theory-axiom-propositional-extensionality)=
:::{prf:axiom} propext {topics}`Propositional extensionality`
:enumerated: false

For all propositions $a$ and $b$, if $a \leftrightarrow b$, then $a = b$.
:::

The propext axiom lets us lift a function whose values are propositions to a quotient, as in the proof of [Quotient.eq](#type-theory-lemma-quotient-equality) below. Later propext lifts the order on Cauchy sequences to $\mathbb R$, in [the lemma that $<$ respects $\approx$](#type-theory-lemma-order-respects-equivalence). Quotient.eq itself is stated in Mathlib, though its two directions are Lean core's `Quotient.sound` and `Quotient.exact`.

(type-theory-lemma-quotient-equality)=
::::{prf:lemma} Quotient.eq {topics}`Quotient in Lean; equal classes`
:enumerated: false

For every {term}`setoid <Setoid in Lean>` $s$ on a type $\alpha$ and all $a, b : \alpha$, `⟦a⟧ = ⟦b⟧` in the {term}`quotient <Quotient in Lean>` `Quotient s` if and only if $a \approx b$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib proves Quotient.eq as the pair `⟨Quotient.exact, Quotient.sound⟩` of two Lean core results, one for each direction.

Suppose first that $a \approx b$. Lean core's `Quotient.sound` is [Quot.sound](#type-theory-axiom-quotient-soundness): by the definition of a {term}`quotient <Quotient in Lean>`, `⟦a⟧` is `Quot.mk s.r a` and `⟦b⟧` is `Quot.mk s.r b`, so Quot.sound applied to the relation `s.r` of the {term}`setoid <Setoid in Lean>` gives `⟦a⟧ = ⟦b⟧`.

Now suppose that `⟦a⟧ = ⟦b⟧`. Lean core's `Quotient.exact` lifts the relation $\approx$ itself to a relation `rel` on `Quotient s`, with the {term}`two-argument lift <Quotient two-argument lift in Lean>`: `rel q₁ q₂ := Quotient.liftOn₂ q₁ q₂ (fun a₁ a₂ ↦ a₁ ≈ a₂) h`. The proof $h$ must show $(a_1 \approx a_2) = (b_1 \approx b_2)$ whenever $a_1 \approx b_1$ and $a_2 \approx b_2$. If $a_1 \approx a_2$, then $b_1 \approx a_1 \approx a_2 \approx b_2$, so $b_1 \approx b_2$ by symmetry and transitivity. If $b_1 \approx b_2$, then $a_1 \approx b_1 \approx b_2 \approx a_2$, so $a_1 \approx a_2$ in the same way. Hence $(a_1 \approx a_2) \leftrightarrow (b_1 \approx b_2)$, and [propext](#type-theory-axiom-propositional-extensionality) turns that equivalence into the equality $h$ needs.

By the computation rule of `Quotient.liftOn₂`, `rel ⟦x⟧ ⟦y⟧` is definitionally equal to $x \approx y$ for all $x, y : \alpha$. So `rel q q` holds for every `q : Quotient s`: by the kernel's `Quot.ind` (Lean writes `Quotient.inductionOn`), it is enough that `rel ⟦x⟧ ⟦x⟧` holds for every $x$, and that is $x \approx x$, which holds by reflexivity. Part 4 of the [equality laws](#type-theory-lemma-equality-laws), with $P\,q$ the proposition `rel ⟦a⟧ q`, turns `rel ⟦a⟧ ⟦a⟧` and `⟦a⟧ = ⟦b⟧` into `rel ⟦a⟧ ⟦b⟧`, which is $a \approx b$.
:::
::::

Functions of two arguments, and functions from one quotient to another, are lifted in the same way.

(type-theory-def-quotient-two-argument-lift)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-quotient two-argument lift in lean
```
:::
::::

In `Quotient.lift₂`, the inner proof is $h$ with $a \approx a$ in the first argument. The outer proof says that $a_1 \approx b_1$ makes the inner lifts for $a_1$ and $b_1$ agree at $q_2$, and it follows from $h$ by `Quot.ind` on $q_2$.

(type-theory-def-quotient-map)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-quotient map in lean
```
:::
::::

(type-theory-def-quotient-two-argument-map)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-quotient two-argument map in lean
```
:::
::::

The proofs written `_` in the two maps are where [Quot.sound](#type-theory-axiom-quotient-soundness) comes in: the proof that $a \approx b$ implies `⟦f a⟧ = ⟦f b⟧` is Quot.sound applied to $f\,a \approx f\,b$, and in the same way with two arguments. By the kernel's computation rule, `Quotient.liftOn₂ ⟦a⟧ ⟦b⟧ f h ≡ f a b`, `Quotient.map f h ⟦a⟧ ≡ ⟦f a⟧` and `Quotient.map₂ f h ⟦a⟧ ⟦b⟧ ≡ ⟦f a b⟧`.

Two functions that agree at every argument are equal. Lean derives that from the quotient axiom.

(type-theory-theorem-function-extensionality)=
::::{prf:theorem} funext {topics}`Function extensionality; in Lean`
:enumerated: false

For every type $\alpha$, every type $\beta\,x$ for each $x : \alpha$, and all $f, g : (x : \alpha) \to \beta\,x$: if $f\,x = g\,x$ for every $x : \alpha$, then $f = g$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Let $R$ be the relation on `(x : α) → β x` with $R\,\varphi\,\psi$ when $\varphi\,x = \psi\,x$ for every $x$, and let $Q$ be the kernel's quotient `Quot R`. For each $x : \alpha$, the function $\varphi \mapsto \varphi\,x$ respects $R$: a proof $\rho$ of $R\,\varphi\,\psi$ gives the proof $\rho\,x$ of $\varphi\,x = \psi\,x$. So we can define $\mathrm{app} : Q \to (x : \alpha) \to \beta\,x$ by

$$\mathrm{app}\,q := \bigl(x \mapsto \texttt{Quot.lift}\ (\varphi \mapsto \varphi\,x)\ (\rho \mapsto \rho\,x)\ q\bigr).$$

By the kernel's computation rule, $\mathrm{app}\,(\texttt{Quot.mk}\ R\ \varphi) \equiv (x \mapsto \varphi\,x)$, which is $\varphi$ by the $\eta$ rule.

Now suppose that $f\,x = g\,x$ for every $x$, that is, $R\,f\,g$. By [Quot.sound](#type-theory-axiom-quotient-soundness), `Quot.mk R f = Quot.mk R g`. Applying app to both sides, part 3 of the [equality laws](#type-theory-lemma-equality-laws) gives $\mathrm{app}\,(\texttt{Quot.mk}\ R\ f) = \mathrm{app}\,(\texttt{Quot.mk}\ R\ g)$, and the two sides are definitionally equal to $f$ and $g$. So $f = g$.
:::
::::

The third axiom picks an element of a type that is known to have one.

(type-theory-def-nonempty-type)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-nonempty type in lean
```
:::
::::

(type-theory-axiom-choice)=
:::{prf:axiom} Classical.choice {topics}`Axiom of choice; in Lean`
:enumerated: false

For every type $\alpha$, `Classical.choice : Nonempty α → α`.
:::

The Classical.choice axiom above turns a proof that $\alpha$ has an element, which carries no data, into an element of $\alpha$. The chapter uses it in two forms, both defined below, from the {term}`indefinite description <Indefinite description in Lean>`. `Classical.choose` turns a proof of $\exists x, p\,x$ into a witness. It proves the law of excluded middle, together with [propext](#type-theory-axiom-propositional-extensionality) and [funext](#type-theory-theorem-function-extensionality), and it picks the floor of a real number and the least upper bound of a set of real numbers, for `⌊x⌋` and `sSup` on $\mathbb R$. Classical decidability decides propositions that no program can decide: whether a Cauchy sequence tends to zero, for the inverse on $\mathbb R$, and how two real numbers compare, for the linear order on $\mathbb R$.

(type-theory-def-indefinite-description)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-indefinite description in lean
```
:::
::::

The proof that `{x // p x}` is a nonempty type comes from $h$ by the recursor of the {term}`existential quantifier <Existential quantifier in Lean>`, which may produce it because `Nonempty {x // p x}` is a proposition. The element itself comes from [Classical.choice](#type-theory-axiom-choice).

(type-theory-def-classical-choose)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-classical choose in lean
```
:::
::::

Mathlib's floor function on $\mathbb R$ is `Classical.choose` of [exists_floor′](#type-theory-lemma-floor-exists), and the proof of exists_floor′ picks an upper bound with `Classical.indefiniteDescription`.

(type-theory-lemma-choose-specification)=
::::{prf:lemma} Classical.choose_spec {topics}`Classical choose in Lean; law`
:enumerated: false

For every predicate $p$ on a type $\alpha$ and every proof $h$ of $\exists x, p\,x$, $p\,(\texttt{Classical.choose}\ h)$.

:::{prf:proof}
:enumerated: false
:class: dropdown

By the definition of {term}`Classical.choose <Classical choose in Lean>`, `Classical.choose h` is the `val` field of the {term}`indefinite description <Indefinite description in Lean>` `Classical.indefiniteDescription p h`, an element of the {term}`subtype <Subtype in Lean>` `{x // p x}`. The `property` field of that element is a proof of $p$ at its `val` field, which is $p\,(\texttt{Classical.choose}\ h)$.
:::
::::

A rule that gives each $a : A$ exactly one $b : B$ with $R\,a\,b$ becomes a function this way: for each $a$, the rule gives a proof $h_a$ of $\exists b, R\,a\,b$, and $f := a \mapsto$ `Classical.choose` $h_a$ has $R\,a\,(f\,a)$ for every $a$ by Classical.choose_spec. This proves the item [Functions from rules](#interface-functions-from-rules) of the interface. In type theory the step needs the axiom of choice, even though $b$ is unique: the recursor of the {term}`existential quantifier <Existential quantifier in Lean>` can only produce proofs, so nothing but Classical.choose turns a proof of $\exists b, R\,a\,b$ into an element of $B$.

(type-theory-theorem-excluded-middle)=
::::{prf:theorem} Classical.em {topics}`Excluded middle; in Lean, Classical logic; in Lean`
:enumerated: false

For every proposition $p$, $p \lor \lnot p$.

:::{prf:proof}
:enumerated: false
:class: dropdown

This is Diaconescu's argument, as Lean's core library gives it. Let

$$U\,x := (x = \mathtt{True} \lor p), \qquad V\,x := (x = \mathtt{False} \lor p),$$

for propositions $x$, using {term}`True <True in Lean>`, {term}`False <False in Lean>`, {term}`equality <Equality in Lean>` and {term}`disjunction <Disjunction in Lean>`. Both predicates hold somewhere ({term}`existential quantifier <Existential quantifier in Lean>`): `Or.inl (Eq.refl True)` proves $U\,\mathtt{True}$, and `Or.inl (Eq.refl False)` proves $V\,\mathtt{False}$. Let $u :=$ `Classical.choose` of the first and $v :=$ `Classical.choose` of the second ({term}`classical choose <Classical choose in Lean>`). [Classical.choose_spec](#type-theory-lemma-choose-specification) gives $U\,u$ and $V\,v$.

First, $u \ne v \lor p$, with {term}`inequality <Inequality in Lean>`. By cases on $U\,u$ and $V\,v$: if either is a proof of $p$, then $p$ holds. Otherwise $u = \mathtt{True}$ and $v = \mathtt{False}$. Then $u \ne v$: if $u = v$, then $\mathtt{True} = \mathtt{False}$ by parts 1 and 2 of the [equality laws](#type-theory-lemma-equality-laws), and part 4 turns `True.intro` into a proof of `False`.

Second, $p \to u = v$. Suppose $p$. For every proposition $x$, both $U\,x$ and $V\,x$ hold, by `Or.inr`, so $U\,x \leftrightarrow V\,x$, and [propext](#type-theory-axiom-propositional-extensionality) gives $U\,x = V\,x$. By [funext](#type-theory-theorem-function-extensionality), $U = V$. Rewriting along $U = V$ (part 4 of the equality laws) turns the claim `choose` $e_U$ $=$ `choose` $e_V$, for all proofs $e_U$ that $U$ holds somewhere and $e_V$ that $V$ does, into `choose` $e_V'$ $=$ `choose` $e_V$ with both proofs about $V$. These two proofs are proofs of the same proposition, so they are definitionally equal, and `Eq.refl` proves the equation. So $u = v$.

Finally, by cases on $u \ne v \lor p$. If $p$, then $p \lor \lnot p$. If $u \ne v$, then $\lnot p$, because $p$ would give $u = v$ by the second step. So $p \lor \lnot p$ in both cases.
:::
::::

The axiom of choice also turns every proposition into a decidable one.

(type-theory-def-classical-decidability)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-classical decidability in lean
```
:::
::::

[Classical.em](#type-theory-theorem-excluded-middle) gives the case split, and [Classical.choice](#type-theory-axiom-choice) gives the decision. The command `open scoped Classical` makes `Classical.propDecidable` an instance, so that every proposition counts as a {term}`decidable proposition <Decidable proposition in Lean>` and {term}`if-then-else <If-then-else in Lean>` can branch on it. No program computes it, so Lean marks the definitions that use it `noncomputable`.
