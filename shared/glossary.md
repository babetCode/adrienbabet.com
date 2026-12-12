% Single source of glossary terms; included by sites/<book>/glossary.md
:::{glossary}  
Definition 
: (Of a term) a set of requirements which are necessary and sufficient to be in the category labeled by the term.  

Well-Founded
: (Of a structure) all terms within the structure are either primitive, or {term}`defined <definition>` in terms of primitives (there are no infinitely descending chains of definitions).

Setoid
: A setoid on a type $\alpha$ is a relation on $\alpha$, written $a \approx b$, together with a proof that it is an equivalence relation: $x \approx x$ for every $x$, $x \approx y$ implies $y \approx x$, and $x \approx y$ and $y \approx z$ imply $x \approx z$. In Lean it is the class `Setoid α`, whose field `r : α → α → Prop` is the relation and whose field `iseqv` is the proof.

Quotient
: For a {term}`setoid <Setoid>` $s$ on a type $\alpha$, the quotient type `Quotient s` is `Quot s.r`, the kernel's quotient of $\alpha$ by the relation of $s$. The element of `Quotient s` that $a : \alpha$ maps to is written `⟦a⟧` and is `Quot.mk s.r a`. A function $f : \alpha \to \beta$ with $f\,a = f\,b$ whenever $a \approx b$ passes to `Quotient.lift f h : Quotient s → β`, which is `Quot.lift f h`, where $h$ is a proof of that condition. `Quotient.liftOn q f h` is `Quotient.lift f h q`, the same function with its argument first. `Quotient.ind` is `Quot.ind`: a property of the elements of `Quotient s` that holds of `⟦a⟧` for every $a : \alpha$ holds of every element.
:::
