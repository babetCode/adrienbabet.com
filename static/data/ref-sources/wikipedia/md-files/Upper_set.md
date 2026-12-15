---
title: "Upper and lower sets"
source: https://en.wikipedia.org/wiki/Upper_and_lower_sets
revision: 1387617182
permalink: https://en.wikipedia.org/w/index.php?oldid=1387617182
last_modified: 2026-11-24T21:11:44Z
license: CC BY-SA 4.0 (Wikipedia contributors)
---

![A Hasse diagram of the divisors of \\210\\ , ordered by the relation is divisor of , with the upper set \\\uparrow 2\\ colored green. The white sets form the lower set \\\downarrow 105.\\](https://thumb.wikimedia.org/wikipedia/commons/thumb/4/44/Upset_210div.svg/250px-Upset_210div.svg.png)

In [mathematics](https://en.wikipedia.org/wiki/Mathematics), an **upper set** $S$ of a [partially ordered set](https://en.wikipedia.org/wiki/Partially_ordered_set) $X$ is a subset such that if *s* is in *S* and if *x* in *X* is larger than *s*, then *x* is in *S*. A **lower set** is defined similarly as being a subset *S* of *X* with the property that any element *x* of *X* that precedes an element of *S* is necessarily also an element of *S*.

Upper sets and lower sets are also known by many other names. An upper set may also be called an **upward closed set**, an **up-set**, an *isotone set*, or an *order filter*, while a lower set may also be called a **downward closed set**, **down-set**, *decreasing set*, *semi-ideal*, or *order ideal*.[\[1\]](#cite_note-FOOTNOTEDoleckiMynard201627–29-1)[\[2\]](#cite_note-EC1-2) However, the terms "order ideal" and "order filter" are also used for a more restrictive notion.[\[3\]](#cite_note-ideal-3)

## Definition

Let $(X, \leq)$ be a [preordered set](https://en.wikipedia.org/wiki/Preordered_set) (the same as a partially ordered set except the requirement $x \le y, \, y \le x$ implying $x = y$ is dropped).

An *upper set* in $X$ (also called an *upward closed set*, *up set*, *increasing set*, or an *isotone set*)[\[1\]](#cite_note-FOOTNOTEDoleckiMynard201627–29-1) is a subset $U$ that is "closed under going up", in the following sense: for all $u$ in $U$ and $x$ in $X$, if $u \le x$, then $x$ is in $U$.

The [dual](https://en.wikipedia.org/wiki/Duality_(order_theory)) notion is a *lower set* (also called a *downward closed set*, *down set*, *decreasing set*, or a *semi-ideal*), which is a subset $L$ that is "closed under going down": for all $l$ in $L$ and all $x$ in $X$, if $x \leq l$, then $x$ is in $L.$

The term *order ideal* is sometimes used as a synonym for a lower set.[\[4\]](#cite_note-DP-4)[\[2\]](#cite_note-EC1-2)[\[5\]](#cite_note-5) However, an [ideal](https://en.wikipedia.org/wiki/Ideal_(order_theory)) is also commonly defined specifically as a lower set which is [upward directed](https://en.wikipedia.org/wiki/Directed_set).[\[3\]](#cite_note-ideal-3)[\[6\]](#cite_note-6) Dually, a [filter](https://en.wikipedia.org/wiki/Filter_(mathematics)) is an upper set that is directed downward (that is, every finite subset has a lower bound).

For a [well-ordered set](https://en.wikipedia.org/wiki/Well-ordered_set), a lower set is usually called an *[initial segment](https://en.wikipedia.org/wiki/Initial_segment)*.

## Properties

The following properties are stated in terms of upper sets; the corresponding dual properties for lower sets also hold.

- Every preordered set is an upper set of itself.
- The [intersection](https://en.wikipedia.org/wiki/Intersection_(set_theory)) and the [union](https://en.wikipedia.org/wiki/Union_(set_theory)) of any nonempty family of upper sets is again an upper set.
- The [complement](https://en.wikipedia.org/wiki/Complement_(set_theory)) of an upper set is a lower set, and vice versa.
- Given a partially ordered set $(X, \leq),$ the family of upper sets of $X$ ordered with the [inclusion](https://en.wikipedia.org/wiki/Inclusion_(set_theory)) relation is a [complete lattice](https://en.wikipedia.org/wiki/Complete_lattice), the **upper set lattice**.
- Every upper set $Y$ of a finite partially ordered set $X$ is equal to the smallest upper set containing all [minimal elements](https://en.wikipedia.org/wiki/Minimal_element) of $Y.$
- For partial orders satisfying the [descending chain condition](https://en.wikipedia.org/wiki/Descending_chain_condition), [antichains](https://en.wikipedia.org/wiki/Antichain) and upper sets are in one-to-one correspondence via the following [bijections](https://en.wikipedia.org/wiki/Bijections): map each antichain to its upper closure (see below); conversely, map each upper set to the set of its minimal elements. This correspondence does not hold for more general partial orders; for example the sets of [real numbers](https://en.wikipedia.org/wiki/Real_number) $\{ x \in \R: x > 0 \}$ and $\{ x \in \R: x > 1 \}$ are both mapped to the empty antichain.

## Examples

Upper sets and lower sets appear in various fields of mathematics.

- In the totally ordered set of the [real numbers](https://en.wikipedia.org/wiki/Real_number) $(\R,\le)$, lower sets include "left rays" like $(-\infty,3]$ and $(-\infty,5)$, as well as the empty set $\emptyset$ and the whole set. Upper sets include "right rays" like $(3,\infty)$ and $[5,\infty)$.
- In real analysis, a [real number](https://en.wikipedia.org/wiki/Real_number) is often defined as a [Dedekind cut](https://en.wikipedia.org/wiki/Dedekind_cut). By definition, this is a nonempty proper lower subset of $\Q$ with no maximal element.
- Let $X$ be a topological space and $x$ a point in it. Let $F$ be the set of all (not-necessarily-open) neighborhoods of $x$. Then $F$ is an upper set in the [power set](https://en.wikipedia.org/wiki/Power_set) of $X$ ordered by inclusion, since any set containing a neighborhood of the point is a neighborhood of that point.
- Any [filter on a set](https://en.wikipedia.org/wiki/Filter_on_a_set) $X$ is an upper set in the power set of $X$ ordered by inclusion. The previous example of the [neighbourhood filter](https://en.wikipedia.org/wiki/Neighbourhood_filter) of a point in a topological space is an instance of this.
- [Abstract simplicial complex](https://en.wikipedia.org/wiki/Abstract_simplicial_complex) - a set-family that is downwards-closed with respect to the containment relation.

<span id="Upper_closure"></span><span id="Upward_closure"></span><span id="Lower_closure"></span><span id="Downward_closure"></span>

## Upper closure and lower closure

Given an element $x$ of a preordered set $(X, \leq),$ the **upper closure** or **upward closure** of $x$ is defined by

$\uparrow\! x = \{ u \in X : x \leq u\}$

while the **lower closure** or **downward closure** of $x$ by

$\downarrow\! x = \{l \in X : l \leq x\}.$[\[7\]](#cite_note-Goubault-Larrecq-7)

Upper and lower sets of the form $\uparrow\! x$ and $\downarrow\! x$ are called **principal**. The upper closure of an element is the same thing as the [principal filter](https://en.wikipedia.org/wiki/Principal_filter) generated by that element, since it is also directed downward.

More generally, given a subset $A \subset X,$ the upper closure and lower closure of $A$ are defined as $\uparrow\! A = \bigcup_{a \in A} \uparrow\!a$ and $\downarrow\! A = \bigcup_{a \in A} \downarrow\!a$;[\[7\]](#cite_note-Goubault-Larrecq-7) they are, respectively, the smallest upper set and lower set containing $A$. The upper and lower closures, when viewed as functions from the power set of $X$ to itself, are examples of [Kuratowski closure operators](https://en.wikipedia.org/wiki/Kuratowski_closure_operator). As a result, the upper closure of a set is equal to the intersection of all upper sets containing it, and similarly for lower sets.

In [category theory](https://en.wikipedia.org/wiki/Category_theory), a poset can be (and often is) viewed as a category by writing a morphism $x \to y$ if and only if $x \le y$. Then the lower closure $\downarrow x$ corresponds to the [slice category](https://en.wikipedia.org/wiki/Slice_category) over $x$, while the upper closure that under $x$.[\[8\]](#cite_note-8)

Let $X$ be a poset. Then we have[\[9\]](#cite_note-9)

$\eta : X \hookrightarrow \mathfrak{P}(X)$

where $\mathfrak{P}(X)$ is the power set of $X$ and $\eta(x) = {\downarrow\! x}$ is the lower closure of $x$. The map $\eta$ is an embedding in the sense it is injective and monotone:

$x \le y \Longleftrightarrow {\downarrow\! x} \subseteq {\downarrow\! y}.$[\[10\]](#cite_note-10)

Thus, the above construction can be used to replace a given ordering by set inclusion and also yields advantages such as that a least upper bound always exists (possibly outside the image of $\eta$); namely, a union. For example, this trick can be used to reduce a proof of [Zorn's lemma](https://en.wikipedia.org/wiki/Zorn's_lemma) to the case of posets of sets.[\[11\]](#cite_note-11)

As Paul Taylor points out, the above $\eta$ is an analog of an embedding in the [Yoneda lemma](https://en.wikipedia.org/wiki/Yoneda_lemma) in category theory.[\[12\]](#cite_note-12)[\[13\]](#cite_note-13)

The image of $\eta$ lies in the set of all lower sets in $X$. But, more specifically, it lies in the set of all *directed* lower sets (ideals), denoted by $I(X)$ and called the [ideal completion](https://en.wikipedia.org/wiki/Ideal_completion?action=edit&redlink=1) of $X$.[\[14\]](#cite_note-14) Then $\eta : X \hookrightarrow I(X)$ satisfies the universal property that makes $I$ a [free functor](https://en.wikipedia.org/wiki/Free_functor) in the sense: it is left adjoint to the forgetful functor from the category of [dcpos](https://en.wikipedia.org/wiki/Dcpo_(order_theory)) to the category of posets.[\[15\]](#cite_note-15)

## Scott topology

A function between posets is said to be [Scott-continuous](https://en.wikipedia.org/wiki/Scott-continuous) if it is monotone (it preserves $\le$) and preserves directed sups.[\[16\]](#cite_note-16) Then a poset $X$ carries a topology where a subset $U$ is open if and only if the characteristic function on $U$ is Scott-continuous. This topology is called the [Scott topology](https://en.wikipedia.org/wiki/Scott_topology). Explicitly, an open set in this topology is exactly an upper set such that if $\textstyle \sup_i x_i \in U$ for a directed set $x_i$, then $x_i$ is in $U$ for some $i$.[\[17\]](#cite_note-17) The intuition here is that a sup corresponds to the best approximation and so if the best approximation is available in the set, some finite approximation is already in that set.

The Scott topology appears prominently in [domain theory](https://en.wikipedia.org/wiki/Domain_theory), a branch of order theory with a strong connection to computer science. Like the Zariski topology used in algebraic geometry, the Scott topology is an important example of a non-[Hausdorff topological space](https://en.wikipedia.org/wiki/Hausdorff_topological_space).

## <span id="Birkhoff.27s_theorem"></span>Birkhoff's theorem

The set of all lower sets of a given poset $P$ may be ordered by inclusion. The resulting poset, denoted $J(P)$, is a [lattice](https://en.wikipedia.org/wiki/Lattice_(order_theory)) (meaning that every subset of $J(P)$ has a least upper bound and a greatest lower bound), and indeed a [distributive lattice](https://en.wikipedia.org/wiki/Distributive_lattice) (meaning that the two operations of least upper bound and greatest lower bound distribute over one another). [Birkhoff's representation theorem](https://en.wikipedia.org/wiki/Birkhoff's_representation_theorem) asserts that every finite distributive lattice arises (up to isomorphism) in this way as the lattice of lower sets of a unique finite poset.

## Related notions

- [Cofinal set](https://en.wikipedia.org/wiki/Cofinal_set) – a subset $U$ of a partially ordered set $(X, \leq)$ that contains for every element $x \in X,$ some element $y$ such that $x \leq y.$

## See also

- [Upper topology](https://en.wikipedia.org/wiki/Upper_topology)

## Notes

1.  <span id="cite_note-FOOTNOTEDoleckiMynard201627–29-1">[1](#cite_ref-FOOTNOTEDoleckiMynard201627–29_1-0) [2](#cite_ref-FOOTNOTEDoleckiMynard201627–29_1-1) [Dolecki & Mynard 2016](#CITEREFDoleckiMynard2016), pp. 27–29.</span>
2.  <span id="cite_note-EC1-2">[1](#cite_ref-EC1_2-0) [2](#cite_ref-EC1_2-1) Stanley, R.P. (2002). *Enumerative combinatorics*. Cambridge studies in advanced mathematics. Vol. 1. Cambridge University Press. p. 100. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-521-66351-9](https://en.wikipedia.org/wiki/Special:BookSources/978-0-521-66351-9).</span>
3.  <span id="cite_note-ideal-3">[1](#cite_ref-ideal_3-0) [2](#cite_ref-ideal_3-1) [Taylor (1999)](#CITEREFTaylor1999), [p. 141](https://books.google.com/books?id=iSCqyNgzamcC&pg=PA141): "A directed lower subset of a poset *X* is called an ideal"</span>
4.  <span id="cite_note-DP-4">[↑](#cite_ref-DP_4-0) Brian A. Davey; [Hilary Ann Priestley](https://en.wikipedia.org/wiki/Hilary_Priestley) (2002). [*Introduction to Lattices and Order*](https://en.wikipedia.org/wiki/Introduction_to_Lattices_and_Order) (2nd ed.). [Cambridge University Press](https://en.wikipedia.org/wiki/Cambridge_University_Press). pp. 20, 44. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-521-78451-4](https://en.wikipedia.org/wiki/Special:BookSources/0-521-78451-4). [LCCN](https://en.wikipedia.org/wiki/LCCN_(identifier)) [2001043910](https://lccn.loc.gov/2001043910).</span>
5.  <span id="cite_note-5">[↑](#cite_ref-5) Lawson, M.V. (1998). [*Inverse semigroups: the theory of partial symmetries*](https://archive.org/details/inversesemigroup00laws). World Scientific. p. [22](https://archive.org/details/inversesemigroup00laws/page/n34). [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-981-02-3316-7](https://en.wikipedia.org/wiki/Special:BookSources/978-981-02-3316-7).</span>
6.  <span id="cite_note-6">[↑](#cite_ref-6) Gierz, G.; Hofmann, K. H.; Keimel, K.; Lawson, J. D.; Mislove, M. W.; Scott, D. S. (2003). [*Continuous Lattices and Domains*](https://archive.org/details/continuouslattic0000unse/page/3). Encyclopedia of Mathematics and its Applications. Vol. 93. Cambridge University Press. p. [3](https://archive.org/details/continuouslattic0000unse/page/3). [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0521803381](https://en.wikipedia.org/wiki/Special:BookSources/0521803381).</span>
7.  <span id="cite_note-Goubault-Larrecq-7">[1](#cite_ref-Goubault-Larrecq_7-0) [2](#cite_ref-Goubault-Larrecq_7-1) [Goubault-Larrecq 2013](#CITEREFGoubault-Larrecq2013), § 2.3.</span>
8.  <span id="cite_note-8">[↑](#cite_ref-8) [Taylor 1999](#CITEREFTaylor1999), Example 3.1.6. (f)., footnote 1.</span>
9.  <span id="cite_note-9">[↑](#cite_ref-9) [Taylor 1999](#CITEREFTaylor1999), Proposition 3.2.7.</span>
10. <span id="cite_note-10">[↑](#cite_ref-10) [Taylor 1999](#CITEREFTaylor1999), Proposition 3.1.8. (a).</span>
11. <span id="cite_note-11">[↑](#cite_ref-11) [Halmos 1960](#CITEREFHalmos1960), § 16.</span>
12. <span id="cite_note-12">[↑](#cite_ref-12) [Taylor 1999](#CITEREFTaylor1999), § 3.1. NB: This exact remark does not appear directly but is clearly implicit in the cited section.</span>
13. <span id="cite_note-13">[↑](#cite_ref-13) [Rosiak 2022](#CITEREFRosiak2022), § 6.2 Downsets and Yoneda in the Miniature</span>
14. <span id="cite_note-14">[↑](#cite_ref-14) [Goubault-Larrecq 2013](#CITEREFGoubault-Larrecq2013), Definition 5.1.45.</span>
15. <span id="cite_note-15">[↑](#cite_ref-15) [Goubault-Larrecq 2013](#CITEREFGoubault-Larrecq2013), Exercise 5.5.3.</span>
16. <span id="cite_note-16">[↑](#cite_ref-16) [Taylor 1999](#CITEREFTaylor1999), § 3.4.</span>
17. <span id="cite_note-17">[↑](#cite_ref-17) [Taylor 1999](#CITEREFTaylor1999), Proposition 3.4.9.</span>

## References

- Blanck, J. (2000). ["Domain representations of topological spaces"](https://web.archive.org/web/20170808152856/http://www-compsci.swan.ac.uk/~csjens/pdf/top.pdf) (PDF). *Theoretical Computer Science*. **247** (1–2): 229–255. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1016/s0304-3975(99)00045-6](https://doi.org/10.1016%2Fs0304-3975%2899%2900045-6). Archived from [the original](http://www-compsci.swan.ac.uk/~csjens/pdf/top.pdf) (PDF) on 2017-08-08. Retrieved 2014-07-21.
- [Dolecki, Szymon](https://en.wikipedia.org/wiki/Szymon_Dolecki?action=edit&redlink=1); Mynard, Frédéric (2016). *Convergence Foundations Of Topology*. New Jersey: World Scientific Publishing Company. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-981-4571-52-4](https://en.wikipedia.org/wiki/Special:BookSources/978-981-4571-52-4). [OCLC](https://en.wikipedia.org/wiki/OCLC_(identifier)) [945169917](https://search.worldcat.org/oclc/945169917).
- Hoffman, K. H. (2001), [*The low separation axioms (T<sub>0</sub>) and (T<sub>1</sub>)*](https://web.archive.org/web/20070621125416/http://www.mathematik.tu-darmstadt.de:8080/Math-Net/Lehrveranstaltungen/Lehrmaterial/SS2003/Topology/separation.pdf)
- [Halmos, Paul](https://en.wikipedia.org/wiki/Paul_Halmos) (1960). *[Naive Set Theory](https://en.wikipedia.org/wiki/Naive_Set_Theory_(book))*. Princeton, NJ: D. Van Nostrand Company.. Reprinted by Springer-Verlag, New York, 1974. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-387-90092-6](https://en.wikipedia.org/wiki/Special:BookSources/0-387-90092-6) (Springer-Verlag edition).
- Taylor, Paul (13 May 1999). [*Practical Foundations of Mathematics*](https://books.google.com/books?hl=en&lr=&id=iSCqyNgzamcC&oi=fnd&pg=PR8&dq=Taylor+practical+foundations+of+mathematics+&ots=9uqLHUWDXn&sig=sUTyabXfHnoFmKDXzlQH7m2UljA). Cambridge University Press. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-521-63107-5](https://en.wikipedia.org/wiki/Special:BookSources/978-0-521-63107-5)., nlab entry at [](https://ncatlab.org/nlab/show/Practical+Foundations+of+Mathematics)
- Rosiak, Daniel (2022). "There's a Yoneda Lemma for That". *Sheaf Theory through Examples*. pp. 171–194. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.7551/mitpress/12581.003.0009](https://doi.org/10.7551%2Fmitpress%2F12581.003.0009). [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-262-37042-4](https://en.wikipedia.org/wiki/Special:BookSources/978-0-262-37042-4).
- Goubault-Larrecq, Jean (2013). [*Non-Hausdorff Topology and Domain Theory: Selected Topics in Point-Set Topology*](https://www.cambridge.org/core/books/nonhausdorff-topology-and-domain-theory/47A93B1951D60717E2E71030CB0A4441). Cambridge University Press. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-1-107-03413-6](https://en.wikipedia.org/wiki/Special:BookSources/978-1-107-03413-6).
