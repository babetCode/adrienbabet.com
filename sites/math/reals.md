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

Building $\mathbb R$ as Mathlib does. Mathlib defines `Real` as a structure around the Cauchy completion of $\mathbb Q$: Cauchy sequences of rationals, where two sequences are identified when their difference tends to zero. It makes `Real` a field, a linear order, a strict ordered ring and a conditionally complete linear order, in which every nonempty set with an upper bound has a least upper bound. That completeness is what $\mathbb Q$ lacks. The sequences need $\mathbb Q$ as an ordered field with an absolute value, so the whole diagram for the [rationals](rationals.md) sits beneath this one. All of it is built from what the Lean kernel provides: universes (`Sort u`), dependent function types, inductive types, definitional equality ($\equiv$) and quotient types (`Quot`). Each inductive type's node includes its recursor, which the kernel generates along with the type. The recursor is what makes definition by recursion and proof by induction possible. Unlike $\mathbb Z$ and $\mathbb Q$, $\mathbb R$ needs axioms, and it uses exactly three. `Quot.sound` makes related elements of a quotient equal, which every law on $\mathbb R$ needs. It also proves function extensionality. `propext` makes equivalent propositions equal, which lets the order on Cauchy sequences pass to $\mathbb R$. `Classical.choice` gives the law of excluded middle. It also decides whether a sequence tends to zero, for the inverse, decides the order, for `LinearOrder`, and picks least upper bounds, for `sSup`. Each arrow points from a node to something it depends on: solid arrows go to the {term}`definitions <definition>` its statement uses, and dashed arrows go to the lemmas, theorems and axioms that justify it. Drag to pan, pinch or hold Ctrl/⌘ and scroll to zoom, and press Fit to see the whole graph again.
:::

## Quotients and classical logic (Lean core)

The kernel's quotient `Quot r` works for every relation $r$. Lean core builds the quotient by an equivalence relation on top of it, and that is the form Mathlib uses for Cauchy sequences.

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

For every relation $r$ on a type $\alpha$ and all $a, b : \alpha$, if $r\,a\,b$ then `Quot.mk r a = Quot.mk r b`.
:::

The Quot.sound axiom above is what makes related elements equal in a quotient. Every law on $\mathbb R$ uses it, because two Cauchy sequences with the same limit give the same real number only through it.

(ax-propext)=
:::{prf:axiom} propext
:enumerated: false

For all propositions $a$ and $b$, if $a \leftrightarrow b$ then $a = b$.
:::

The propext axiom lets us lift a function whose values are propositions to a quotient, as in the proof of Quotient.eq below, and later the order on Cauchy sequences to $\mathbb R$.

(lem-qeq)=
::::{prf:lemma} Quotient.eq
:enumerated: false

For every {term}`setoid <Setoid>` $s$ on a type $\alpha$ and all $a, b : \alpha$, `⟦a⟧ = ⟦b⟧` in the {term}`quotient <Quotient>` `Quotient s` if and only if $a \approx b$.

:::{prf:proof}
:enumerated: false
:class: dropdown

Suppose first that $a \approx b$. By the definition of a {term}`quotient <Quotient>`, `⟦a⟧` is `Quot.mk s.r a` and `⟦b⟧` is `Quot.mk s.r b`, so [Quot.sound](#ax-sound) applied to the relation `s.r` of the {term}`setoid <Setoid>` gives `⟦a⟧ = ⟦b⟧`.

Now suppose that `⟦a⟧ = ⟦b⟧`. Define $f : \alpha \to \mathrm{Prop}$ by $f\,x = (a \approx x)$. To lift $f$ to `Quotient s`, we need $f\,x = f\,y$ whenever $x \approx y$. So let $x \approx y$. If $a \approx x$, then $a \approx y$ by transitivity. If $a \approx y$, then $y \approx x$ by symmetry, and $a \approx x$ by transitivity. Hence $(a \approx x) \leftrightarrow (a \approx y)$, and [propext](#ax-propext) turns that equivalence into the equality $f\,x = f\,y$.

Let $h$ be that proof, and let $F$ be `Quotient.lift f h`, which is `Quot.lift f h`. By the kernel's computation rule, `F ⟦x⟧` is definitionally equal to $f\,x$, that is, to the proposition $a \approx x$, for every $x : \alpha$. Applying $F$ to both sides of `⟦a⟧ = ⟦b⟧` gives $(a \approx a) = (a \approx b)$, by the equality laws ($u = v$ implies $F\,u = F\,v$). The left side holds by reflexivity, so the right side holds too, again by the equality laws ($u = v$ and $P\,u$ imply $P\,v$, here with $P$ the identity on propositions). That is, $a \approx b$.
:::
::::

