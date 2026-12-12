---
title: Integers
---

:::{figure}
:label: fig-integers-dag
:class: col-page-right

```{anywidget} ../../static/widgets/mermaid/mermaid.mjs
:css: ../../static/widgets/mermaid/mermaid.css
{ "src": "/data/integers/integers.mmd", "label": "Dependency graph building the integers as Mathlib does, from the Lean kernel's universes, dependent function types, inductive types and definitional equality" }
```

Building $\mathbb Z$ as Mathlib does. Mathlib takes `Int` from Lean's core library and makes it a commutative ring, a linear order and a strict ordered ring. Here all of that is built from what the Lean kernel provides: universes (`Sort u`), dependent function types, inductive types and definitional equality ($\equiv$). Nothing else is assumed. Each inductive type's node includes its recursor, which the kernel generates along with the type. The recursor is what makes definition by recursion and proof by induction possible. No axiom is needed. Each arrow points from a node to something it depends on: solid arrows go to the {term}`definitions <definition>` its statement uses, and dashed arrows go to the lemmas and theorems that justify it. Drag to pan, pinch or hold Ctrl/⌘ and scroll to zoom, and press Fit to see the whole graph again.
:::
