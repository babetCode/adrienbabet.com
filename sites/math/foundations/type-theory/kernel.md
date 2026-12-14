---
title: "The Lean kernel"
---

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

Part 4 is `Eq.ndrec`, the recursor `Eq.rec` of {term}`equality <Equality>` with a family $C$ that does not depend on the proof, applied with $C := P$. Lean names it `Eq.subst` when $P\,a$ is a proposition. The other parts are part 4 for well-chosen $P$: Lean core proves part 1 (`Eq.symm`), part 2 (`Eq.trans`) and part 3 (`congrArg`) with `▸`, which applies `Eq.ndrec` with the $P$ below. For part 3, take $P\,x := (f\,a = f\,x)$: the element `Eq.refl (f a)` of $P\,a$ gives an element of $P\,b$, which is a proof of $f\,a = f\,b$. For part 1, take $P\,x := (x = a)$: `Eq.refl a` is a proof of $P\,a$, so we get $P\,b$, which is $b = a$. For part 2, take $P\,x := (a = x)$: the given proof of $a = b$ is a proof of $P\,b$, and $b = c$ turns it into a proof of $P\,c$, which is $a = c$.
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

If $d$ is `true`, then $r$ is a proof of $c$, and `dite c t e` $\equiv t\,r$ by the computation rule of `Bool.rec`. For a proof $h$ of $c$, $t\,r \equiv t\,h$, because $r$ and $h$ are proofs of the same proposition, so `dite c t e` $= t\,h$ by `Eq.refl`. For a proof $h$ of $\lnot c$ ({term}`negation <Negation>`), $h\,r$ is a proof of {term}`False`, and `absurd r h`, which is `False.rec` applied to $h\,r$, turns it into a proof of `dite c t e` $= e\,h$.

If $d$ is `false`, then $r$ is a proof of $\lnot c$, and `dite c t e` $\equiv e\,r$. The same two arguments, with $c$ and $\lnot c$ exchanged, give `dite c t e` $= e\,h$ for a proof $h$ of $\lnot c$, and the equation with $t\,h$ for a proof $h$ of $c$, since then $r\,h$ is a proof of `False`.

Lean proves `ite_eq_left` and `ite_eq_right` separately, by the same case split on the instance. Since `if c then a else b` is defined as `dite c (fun _ ↦ a) (fun _ ↦ b)`, the two cases compute in the same way, with $t := (\_ \mapsto a)$ and $e := (\_ \mapsto b)$, and give `if c then a else b` $= a$ for a proof of $c$ and $= b$ for a proof of $\lnot c$. Each equation is a proof of an {term}`equality <Equality>`.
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

Two more small types complete Lean core's toolkit. `Option α` is $\alpha$ with one extra element, and `Unit` has exactly one element. Together they give the [disjoint union](#if-disj) of a type with a one-element type, which Mathlib uses to add $\infty$ to the nonnegative real numbers.

(def-option)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-option type
```
:::
::::

(def-unit)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-unit type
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
```{embed} #term-quotient in lean
```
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

The propext axiom lets us lift a function whose values are propositions to a quotient, as in the proof of [Quotient.eq](#lem-qeq) below. Later propext lifts the order on Cauchy sequences to $\mathbb R$, in [the lemma that $<$ respects $\approx$](#lem-ltwd). Quotient.eq itself is stated in Mathlib, though its two directions are Lean core's `Quotient.sound` and `Quotient.exact`.

(lem-qeq)=
::::{prf:lemma} Quotient.eq
:enumerated: false

For every {term}`setoid <Setoid>` $s$ on a type $\alpha$ and all $a, b : \alpha$, `⟦a⟧ = ⟦b⟧` in the {term}`quotient <Quotient in Lean>` `Quotient s` if and only if $a \approx b$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Mathlib proves Quotient.eq as the pair `⟨Quotient.exact, Quotient.sound⟩` of two Lean core results, one for each direction.

Suppose first that $a \approx b$. Lean core's `Quotient.sound` is [Quot.sound](#ax-sound): by the definition of a {term}`quotient <Quotient in Lean>`, `⟦a⟧` is `Quot.mk s.r a` and `⟦b⟧` is `Quot.mk s.r b`, so Quot.sound applied to the relation `s.r` of the {term}`setoid <Setoid>` gives `⟦a⟧ = ⟦b⟧`.

Now suppose that `⟦a⟧ = ⟦b⟧`. Lean core's `Quotient.exact` lifts the relation $\approx$ itself to a relation `rel` on `Quotient s`, with the two-argument lift of the {term}`quotient lifts and maps <Quotient lifts and maps>`: `rel q₁ q₂ := Quotient.liftOn₂ q₁ q₂ (fun a₁ a₂ ↦ a₁ ≈ a₂) h`. The proof $h$ must show $(a_1 \approx a_2) = (b_1 \approx b_2)$ whenever $a_1 \approx b_1$ and $a_2 \approx b_2$. If $a_1 \approx a_2$, then $b_1 \approx a_1 \approx a_2 \approx b_2$, so $b_1 \approx b_2$ by symmetry and transitivity. If $b_1 \approx b_2$, then $a_1 \approx b_1 \approx b_2 \approx a_2$, so $a_1 \approx a_2$ in the same way. Hence $(a_1 \approx a_2) \leftrightarrow (b_1 \approx b_2)$, and [propext](#ax-propext) turns that equivalence into the equality $h$ needs.

By the computation rule of `Quotient.liftOn₂`, `rel ⟦x⟧ ⟦y⟧` is definitionally equal to $x \approx y$ for all $x, y : \alpha$. So `rel q q` holds for every `q : Quotient s`: by `Quotient.inductionOn`, which is `Quot.ind` with its argument first, it is enough that `rel ⟦x⟧ ⟦x⟧` holds for every $x$, and that is $x \approx x$, which holds by reflexivity. Part 4 of the [equality laws](#lem-eq), with $P\,q$ the proposition `rel ⟦a⟧ q`, turns `rel ⟦a⟧ ⟦a⟧` and `⟦a⟧ = ⟦b⟧` into `rel ⟦a⟧ ⟦b⟧`, which is $a \approx b$.
:::
::::

Functions of two arguments, and functions from one quotient to another, are lifted in the same way.

(def-qmap)=
::::{div}
:::{admonition}
:class: dictionary
```{embed} #term-quotient lifts and maps
```

The proofs written `_` are where [Quot.sound](#ax-sound) comes in. Mathlib defines `Quotient.map f h` as `Quot.map f h`, which is `Quot.lift (fun a ↦ ⟦f a⟧) _`, the same function. Its proof that $a \approx b$ implies `⟦f a⟧ = ⟦f b⟧` is Quot.sound applied to $f\,a \approx f\,b$, and `Quotient.map₂` is the same with two arguments. For `Quotient.lift₂`, the inner proof is $h$ with $a \approx a$ in the first argument. The outer proof says that $a_1 \approx b_1$ makes the inner lifts for $a_1$ and $b_1$ agree on every $q_2$, and it follows from $h$ by `Quot.ind` on $q_2$.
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

The proof that `{x // p x}` is a nonempty type comes from $h$ by the recursor of the {term}`existential quantifier <Existential quantifier>`, which may produce it because `Nonempty {x // p x}` is a proposition. The element itself comes from [Classical.choice](#ax-choice). Lean names the subtype element `Classical.indefiniteDescription p h`. Mathlib's floor function on $\mathbb R$ is `Classical.choose` of [exists_floor′](#lem-exfloor), and the proof of exists_floor′ picks an upper bound with `Classical.indefiniteDescription`.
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
