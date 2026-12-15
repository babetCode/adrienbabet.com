---
title: "Closure (mathematics)"
source: https://en.wikipedia.org/wiki/Closure_(mathematics)
revision: 1385208317
permalink: https://en.wikipedia.org/w/index.php?oldid=1385208317
last_modified: 2026-11-12T09:56:50Z
license: CC BY-SA 4.0 (Wikipedia contributors)
---

In mathematics, a [subset](https://en.wikipedia.org/wiki/Subset) of a larger [set](https://en.wikipedia.org/wiki/Set_(mathematics)) is **closed** under a given [operation](https://en.wikipedia.org/wiki/Operation_(mathematics)) on the larger set if performing that operation on members of the subset always produces a member of that subset. For example, the [natural numbers](https://en.wikipedia.org/wiki/Natural_number) are closed under addition, but not under subtraction: 1 − 2 is not a natural number, although both 1 and 2 are.

Similarly, a subset is said to be closed under a *collection* of operations if it is closed under each of the operations individually.

The **closure** of a subset is the result of a [closure operator](https://en.wikipedia.org/wiki/Closure_operator) applied to the subset. The *closure* of a subset under some operations is the smallest superset that is closed under these operations. It is often called the *span* (for example [linear span](https://en.wikipedia.org/wiki/Linear_span)) or the *generated set*.

## Definitions

Let S be a [set](https://en.wikipedia.org/wiki/Set_(mathematics)) equipped with one or several methods for producing elements of S from other elements of S.[\[note 1\]](#cite_note-1) A subset X of S is said to be *closed* under these methods if an input of purely elements of X always results in an element still in X. Sometimes, one may also say that X has the **<span id="closure_property"></span>closure property**.

The main property of closed sets, which results immediately from the definition, is that every [intersection](https://en.wikipedia.org/wiki/Set_intersection) of closed sets is a [closed set](https://en.wikipedia.org/wiki/Closed_set). It follows that for every subset Y of S, there is a smallest closed subset X of S such that $Y\subseteq X$ (it is the intersection of all closed subsets that contain Y). Depending on the context, X is called the *closure* of Y or the set [generated](https://en.wikipedia.org/wiki/Generating_set) or [spanned](https://en.wikipedia.org/wiki/Span_(linear_algebra)) by Y.

The concepts of closed sets and closure are often extended to any property of subsets that are stable under intersection; that is, every intersection of subsets that have the property has also the property. For example, in $\Complex^n,$ a *[Zariski-closed](https://en.wikipedia.org/wiki/Zariski-closed) set*, also known as an [algebraic set](https://en.wikipedia.org/wiki/Algebraic_set), is the set of the common zeros of a family of polynomials, and the [Zariski closure](https://en.wikipedia.org/wiki/Zariski_closure) of a set V of points is the smallest algebraic set that contains V.

### In algebraic structures

An [algebraic structure](https://en.wikipedia.org/wiki/Algebraic_structure) is a set equipped with [operations](https://en.wikipedia.org/wiki/Operation_(mathematics)) that satisfy some [axioms](https://en.wikipedia.org/wiki/Axioms). These axioms may be [identities](https://en.wikipedia.org/wiki/Identity_(mathematics)). Some axioms may contain [existential quantifiers](https://en.wikipedia.org/wiki/Existential_quantifier) $\exists;$ in this case it is worth to add some auxiliary operations in order that all axioms become identities or purely [universally quantified](https://en.wikipedia.org/wiki/Universally_quantified) formulas. See [Algebraic structure](https://en.wikipedia.org/wiki/Algebraic_structure) for details. A set with a single [binary operation](https://en.wikipedia.org/wiki/Binary_operation) that is closed is called a [magma](https://en.wikipedia.org/wiki/Magma_(algebra)).

In this context, given an algebraic structure S, a [substructure](https://en.wikipedia.org/wiki/Substructure_(mathematics)) of S is a subset that is closed under all operations of S, including the auxiliary operations that are needed for avoiding existential quantifiers. A substructure is an algebraic structure of the same type as S. It follows that, in a specific example, when closeness is proved, there is no need to check the axioms for proving that a substructure is a structure of the same type.

Given a subset X of an algebraic structure S, the closure of X is the smallest substructure of S that is closed under all operations of S. In the context of algebraic structures, this closure is generally called the substructure *generated* or *spanned* by X, and one says that X is a [generating set](https://en.wikipedia.org/wiki/Generating_set) of the substructure.

For example, a [group](https://en.wikipedia.org/wiki/Group_(mathematics)) is a set with an [associative operation](https://en.wikipedia.org/wiki/Associative_operation), often called *multiplication*, with an [identity element](https://en.wikipedia.org/wiki/Identity_element), such that every element has an [inverse element](https://en.wikipedia.org/wiki/Inverse_element). Here, the auxiliary operations are the [nullary](https://en.wikipedia.org/wiki/Nullary) operation that results in the identity element and the [unary operation](https://en.wikipedia.org/wiki/Unary_operation) of inversion. A subset of a group that is closed under multiplication and inversion is also closed under the nullary operation (that is, it contains the identity) if and only if it is non-empty. So, a non-empty subset of a group that is closed under multiplication and inversion is a group that is called a [subgroup](https://en.wikipedia.org/wiki/Subgroup). The subgroup generated by a single element, that is, the closure of this element, is called a [cyclic group](https://en.wikipedia.org/wiki/Cyclic_group).

In [linear algebra](https://en.wikipedia.org/wiki/Linear_algebra), the closure of a non-empty subset of a [vector space](https://en.wikipedia.org/wiki/Vector_space) (under vector-space operations, that is, addition and [scalar multiplication](https://en.wikipedia.org/wiki/Scalar_multiplication)) is the [linear span](https://en.wikipedia.org/wiki/Linear_span) of this subset. It is a vector space by the preceding general result, and it can be proved easily that is the set of [linear combinations](Linear_combination.md) of elements of the subset.

Similar examples can be given for almost every algebraic structures, with, sometimes some specific terminology. For example, in a [commutative ring](https://en.wikipedia.org/wiki/Commutative_ring), the closure of a single element under [ideal](https://en.wikipedia.org/wiki/Ideal_(ring_theory)) operations is called a [principal ideal](https://en.wikipedia.org/wiki/Principal_ideal).

## Binary relations

A [binary relation](https://en.wikipedia.org/wiki/Binary_relation) $R$ on a set $A$ is a subset of $A\times A$, which is the set of all [ordered pairs](https://en.wikipedia.org/wiki/Ordered_pair) on $A$. The [infix notation](https://en.wikipedia.org/wiki/Infix_notation) $xRy$ is commonly used for $(x,y)\in R$. We can define different kinds of closures of $R$ on $A$ by the properties and operations of it. For examples:[\[note 2\]](#cite_note-2)

[Reflexivity](https://en.wikipedia.org/wiki/Reflexive_relation#Etymology)  
As every intersection of reflexive relations is reflexive, we define the [reflexive closure](https://en.wikipedia.org/wiki/Reflexive_closure#Definition) of $R$ on $A$ as the smallest reflexive relation on $A$ that contains $R$.

[Symmetry](https://en.wikipedia.org/wiki/Symmetric_relation)  
As we can define a [unary operation](https://en.wikipedia.org/wiki/Unary_operation) on $A\times A$ that maps $(x,y)$ to $(y,x)$, we define the [symmetric closure](https://en.wikipedia.org/wiki/Symmetric_closure#Definition) of $R$ on $A$ as the smallest relation on $A$ that contains $R$ and is closed under this unary operation.

[Transitivity](https://en.wikipedia.org/wiki/Transitive_relation)  
As we can define a [partial binary operation](https://en.wikipedia.org/wiki/Partial_operation) on $A\times A$ that maps $(x,y)$ and $(y,z)$ to $(x,z)$, we define the [transitive closure](https://en.wikipedia.org/wiki/Transitive_closure#Definition) of $R$ on $A$ as the smallest relation on $A$ that contains $R$ and is closed under this partial binary operation.

A [preorder](https://en.wikipedia.org/wiki/Preorder) is a relation that is reflective and transitive. It follows that the **reflexive transitive closure** of a relation is the smallest preorder containing it. Similarly, the **reflexive transitive symmetric closure** or **equivalence closure** of a relation is the smallest [equivalence relation](https://en.wikipedia.org/wiki/Equivalence_relation) that contains it.

## Other examples

- In [matroid](https://en.wikipedia.org/wiki/Matroid) theory, the closure of *X* is the largest superset of *X* that has the same rank as *X*.
- The [transitive closure](https://en.wikipedia.org/wiki/Transitive_set#Transitive_closure) of a [set](https://en.wikipedia.org/wiki/Set_(mathematics)).[\[1\]](#cite_note-:0-3)
- The [algebraic closure](https://en.wikipedia.org/wiki/Algebraic_closure) of a [field](https://en.wikipedia.org/wiki/Field_(algebra)).[\[2\]](#cite_note-4)
- The [integral closure](https://en.wikipedia.org/wiki/Integral_closure) of an [integral domain](https://en.wikipedia.org/wiki/Integral_domain) in a [field](https://en.wikipedia.org/wiki/Field_(mathematics)) that contains it.
- The [radical of an ideal](https://en.wikipedia.org/wiki/Radical_of_an_ideal) in a [commutative ring](https://en.wikipedia.org/wiki/Commutative_ring).
- In [geometry](https://en.wikipedia.org/wiki/Geometry), the [convex hull](https://en.wikipedia.org/wiki/Convex_hull) of a set *S* of points is the smallest [convex set](https://en.wikipedia.org/wiki/Convex_set) of which *S* is a [subset](https://en.wikipedia.org/wiki/Subset).[\[3\]](#cite_note-5)
- In [formal languages](https://en.wikipedia.org/wiki/Formal_language), the [Kleene closure](https://en.wikipedia.org/wiki/Kleene_closure) of a language can be described as the set of strings that can be made by concatenating zero or more strings from that language.
- In [group theory](https://en.wikipedia.org/wiki/Group_theory), the [conjugate closure](https://en.wikipedia.org/wiki/Conjugate_closure) or normal closure of a set of [group](https://en.wikipedia.org/wiki/Group_(mathematics)) elements is the smallest [normal subgroup](https://en.wikipedia.org/wiki/Normal_subgroup) containing the set.
- In [mathematical analysis](https://en.wikipedia.org/wiki/Mathematical_analysis) and in [probability theory](https://en.wikipedia.org/wiki/Probability_theory), the closure of a collection of subsets of *X* under [countably many](https://en.wikipedia.org/wiki/Countable) [set operations](https://en.wikipedia.org/wiki/Algebra_of_sets) is called the [σ-algebra](https://en.wikipedia.org/wiki/Sigma-algebra) generated by the collection.
- In [applied mathematics](https://en.wikipedia.org/wiki/Applied_mathematics) and physics, "closure" of a system of equations usually means introducing enough relations to eliminate dependence on unspecified quantities. For example, in the [statistical mechanics](https://en.wikipedia.org/wiki/Statistical_mechanics) of fluids, a [closure relation](https://en.wikipedia.org/wiki/Ornstein–Zernike_equation#Closure_relations) specifies the form of an otherwise unknown correlation function between interacting particles.

## Closure operator

In the preceding sections, closures are considered for subsets of a given set. The subsets of a set form a [partially ordered set](https://en.wikipedia.org/wiki/Partially_ordered_set) (poset) for [inclusion](https://en.wikipedia.org/wiki/Set_inclusion). *Closure operators* allow generalizing the concept of closure to any partially ordered set.

Given a poset S whose partial order is denoted with ≤, a *closure operator* on S is a [function](https://en.wikipedia.org/wiki/Function_(mathematics)) $C:S\to S$ that is

- *increasing* ($x\le C(x)$ for all $x\in S$),
- [idempotent](https://en.wikipedia.org/wiki/Idempotent) ($C(C(x))=C(x)$), and
- [monotonic](https://en.wikipedia.org/wiki/Monotonic) ($x\le y \implies C(x)\le C(y)$).[\[4\]](#cite_note-6)

Equivalently, a function from S to S is a closure operator if $x \le C(y) \iff C(x) \le C(y)$ for all $x,y\in S.$

An element of S is *closed* if it is its own closure, that is, if $x=C(x).$ By idempotency, an element is closed [if and only if](https://en.wikipedia.org/wiki/If_and_only_if) it is the closure of some element of S.

An example is the [topological closure](https://en.wikipedia.org/wiki/Topological_closure) operator; in [Kuratowski's characterization](https://en.wikipedia.org/wiki/Kuratowski_closure_axioms), axioms K2, K3, K4' correspond to the above defining properties. An example not operating on subsets is the [ceiling function](https://en.wikipedia.org/wiki/Ceiling_function), which maps every real number x to the smallest integer that is not smaller than x.

### Closure operator vs. closed sets

A closure on the subsets of a given set may be defined either by a closure operator or by a set of closed sets that is stable under intersection and includes the given set. These two definitions are equivalent.

Indeed, the defining properties of a closure operator C implies that an intersection of closed sets is closed: if $X = \bigcap X_i$ is an intersection of closed sets, then $C(X)$ must contain X and be contained in every $X_i.$ This implies $C(X) = X$ by definition of the intersection.

Conversely, if closed sets are given and every intersection of closed sets is closed, then one can define a closure operator C such that $C(X)$ is the intersection of the closed sets containing X.

This equivalence remains true for partially ordered sets with the [greatest-lower-bound property](https://en.wikipedia.org/wiki/Greatest-lower-bound_property), if one replace "closed sets" by "closed elements" and "intersection" by "greatest lower bound".

## Notes

1.  <span id="cite_note-1">[↑](#cite_ref-1) [Operations](https://en.wikipedia.org/wiki/Operation_(mathematics)) and ([partial](https://en.wikipedia.org/wiki/Partial_function)) [multivariate function](https://en.wikipedia.org/wiki/Multivariate_function) are examples of such methods. If S is a [topological space](https://en.wikipedia.org/wiki/Topological_space), the [limit of a sequence](https://en.wikipedia.org/wiki/Limit_of_a_sequence) of elements of S is an example, where there are an infinity of input elements and the result is not always defined. If S is a [field](https://en.wikipedia.org/wiki/Field_(mathematics)) the [roots](https://en.wikipedia.org/wiki/Roots_of_a_polynomial) in S of a [polynomial](https://en.wikipedia.org/wiki/Polynomial) with coefficients in S is another example where the result may be not unique.</span>
2.  <span id="cite_note-2">[↑](#cite_ref-2) The description style for the closures in these examples is based on that found on the wiki page [Transitive closure](https://en.wikipedia.org/wiki/Transitive_closure), i.e. "the transitive closure *R*<sup>+</sup> of a homogeneous binary relation R on a set X is the smallest relation on X that contains R and is transitive."</span>

## References

1.  <span id="cite_note-:0-3">[↑](#cite_ref-:0_3-0) Weisstein, Eric W. ["Transitive Closure"](https://mathworld.wolfram.com/TransitiveClosure.html). *mathworld.wolfram.com*. Retrieved 2020-07-25.</span>
2.  <span id="cite_note-4">[↑](#cite_ref-4) Weisstein, Eric W. ["Algebraic Closure"](https://mathworld.wolfram.com/AlgebraicClosure.html). *mathworld.wolfram.com*. Retrieved 2020-07-25.</span>
3.  <span id="cite_note-5">[↑](#cite_ref-5) Bernstein, Dennis S. (2005). [*Matrix Mathematics: Theory, Facts, and Formulas with Application to Linear Systems Theory*](https://books.google.com/books?id=pmNRPwOFHKoC&q=smallest+convex+set&pg=PA25). Princeton University Press. p. 25. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-691-11802-4](https://en.wikipedia.org/wiki/Special:BookSources/978-0-691-11802-4). “...convex hull of S, denoted by coS, is the smallest convex set containing S.”</span>
4.  <span id="cite_note-6">[↑](#cite_ref-6) [Birkhoff, Garrett](https://en.wikipedia.org/wiki/Garrett_Birkhoff) (1967). *Lattice Theory*. Colloquium Publications. Vol. 25. American Mathematical Society. p. 111. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9780821889534](https://en.wikipedia.org/wiki/Special:BookSources/9780821889534).</span>

- <span id="Reference-Mathworld-Algebraic_Closure"></span>[Weisstein, Eric W.](https://en.wikipedia.org/wiki/Eric_W._Weisstein) ["Algebraic Closure"](https://mathworld.wolfram.com/AlgebraicClosure.html). *[MathWorld](https://en.wikipedia.org/wiki/MathWorld)*.
