---
title: Rationals
---

:::{figure}
:label: fig-rationals-dag
:class: col-page-right

```{anywidget} ../../static/widgets/mermaid/mermaid.mjs
:css: ../../static/widgets/mermaid/mermaid.css
{ "src": "/data/rationals/rationals.mmd", "label": "Dependency graph building the rational numbers as Mathlib does, from the Lean kernel's universes, dependent function types, inductive types and definitional equality" }
```

Building $\mathbb Q$ as Mathlib does. Mathlib takes `Rat` from Lean's core library and makes it a field, a linear order and a strict ordered ring. A `Rat` is a fraction in lowest terms: an integer numerator, a nonzero natural denominator, and a proof that they share no factor. So arithmetic on $\mathbb Q$ needs the greatest common divisor, division and divisibility on $\mathbb Z$ and $\mathbb N$, on top of the [integers](integers.md). All of that is built from what the Lean kernel provides: universes (`Sort u`), dependent function types, inductive types and definitional equality ($\equiv$). Nothing else is assumed. Each inductive type's node includes its recursor, which the kernel generates along with the type. The recursor is what makes definition by recursion and proof by induction possible. No axiom is needed. Each arrow points from a node to something it depends on: solid arrows go to the {term}`definitions <definition>` its statement uses, and dashed arrows go to the lemmas and theorems that justify it. Drag to pan, pinch or hold Ctrl/⌘ and scroll to zoom, and press Fit to see the whole graph again.
:::
