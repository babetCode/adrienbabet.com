---
title: "Kőnig's lemma"
source: https://en.wikipedia.org/wiki/K%C5%91nig%27s_lemma
revision: 1356860008
permalink: https://en.wikipedia.org/w/index.php?oldid=1356860008
last_modified: 2026-05-30T07:38:50Z
license: CC BY-SA 4.0 (Wikipedia contributors)
---

![Kőnig's 1927 publication](https://thumb.wikimedia.org/wikipedia/commons/thumb/6/68/Denes_K%C3%B6nig_-_%C3%9Cber_eine_Schlussweise_aus_dem_Endlichen_ins_Unendliche.png/250px-Denes_K%C3%B6nig_-_%C3%9Cber_eine_Schlussweise_aus_dem_Endlichen_ins_Unendliche.png)

**Kőnig's lemma** or **Kőnig's infinity lemma** is a [theorem](Theorem.md) in [graph theory](https://en.wikipedia.org/wiki/Graph_theory) due to the Hungarian mathematician [Dénes Kőnig](https://en.wikipedia.org/wiki/Dénes_Kőnig) who published it in 1927.[\[1\]](#cite_note-1) It gives a sufficient condition for an infinite graph to have an infinitely long path. The computability aspects of this theorem have been thoroughly investigated by researchers in [mathematical logic](https://en.wikipedia.org/wiki/Mathematical_logic), especially in [computability theory](https://en.wikipedia.org/wiki/Recursion_theory). This theorem also has important roles in [constructive mathematics](https://en.wikipedia.org/wiki/Constructive_mathematics) and [proof theory](https://en.wikipedia.org/wiki/Proof_theory).

## Statement of the lemma

Let $G$ be a [connected](https://en.wikipedia.org/wiki/Connected_graph), [locally finite](https://en.wikipedia.org/wiki/Glossary_of_graph_theory_terms#finite), [infinite graph](https://en.wikipedia.org/wiki/Glossary_of_graph_theory_terms#finite). This means that every two vertices can be connected by a finite path, each vertex is adjacent to only finitely many other vertices, and the graph has infinitely many vertices. Then $G$ contains a [ray](https://en.wikipedia.org/wiki/Ray_(graph_theory)): a [simple path](https://en.wikipedia.org/wiki/Path_(graph_theory)) (a path with no repeated vertices) that starts at one vertex and continues from it through infinitely many vertices. Another way of stating the theorem is: "If the human race never dies out, somebody now living has a line of descendants that will never die out".[\[2\]](#cite_note-2)

A useful special case of the lemma is that every infinite [tree](https://en.wikipedia.org/wiki/Tree_(graph_theory)) contains a vertex of infinite [degree](https://en.wikipedia.org/wiki/Degree_(graph_theory)) or an infinite simple path. If it is locally finite, it meets the conditions of the lemma and has a ray, and if it is not locally finite then it has an infinite-degree vertex.

### Construction

The construction of a ray, in a graph $G$ that meets the conditions of the lemma, can be performed step by step, maintaining at each step a finite path that can be extended to reach infinitely many vertices (not necessarily all along the same path as each other). To begin this process, start with any single vertex $v_1$. This vertex can be thought of as a path of length zero, consisting of one vertex and no edges. By the assumptions of the lemma, each of the infinitely many vertices of $G$ can be reached by a simple path that starts from $v_1$.

Next, as long as the current path ends at some vertex $v_i$, consider the infinitely many vertices that can be reached by simple paths that extend the current path, and for each of these vertices construct a simple path to it that extends the current path. There are infinitely many of these extended paths, each of which connects from $v_i$ to one of its neighbors, but $v_i$ has only finitely many neighbors. Therefore, it follows by a form of the [pigeonhole principle](https://en.wikipedia.org/wiki/Pigeonhole_principle) that at least one of these neighbors is used as the next step on infinitely many of these extended paths. Let $v_{i+1}$ be such a neighbor, and extend the current path by one edge, the edge from $v_i$ to $v_{i+1}$. This extension preserves the property that infinitely many vertices can be reached by simple paths that extend the current path.

Repeating this process for extending the path produces an infinite sequence of finite simple paths, each extending the previous path in the sequence by one more edge. The union of all of these paths is the ray whose existence was promised by the lemma.

## Computability aspects

The computability aspects of Kőnig's lemma have been thoroughly investigated. For this purpose it is convenient to state Kőnig's lemma in the form that any infinite finitely branching subtree of $\omega^{<\omega}$ has an infinite path. Here $\omega$ denotes the set of natural numbers (thought of as an [ordinal number](https://en.wikipedia.org/wiki/Ordinal_number)) and $\omega^{<\omega}$ the tree whose nodes are all finite sequences of natural numbers, where the parent of a node is obtained by removing the last element from a sequence. Each finite sequence can be identified with a [partial function](https://en.wikipedia.org/wiki/Partial_function) from $\omega$ to itself, and each infinite path can be identified with a total function. This allows for an analysis using the techniques of computability theory.

A subtree of $\omega^{<\omega}$ in which each sequence has only finitely many immediate extensions (that is, the tree has finite degree when viewed as a graph) is called **finitely branching**. Not every infinite subtree of $\omega^{<\omega}$ has an infinite path, but Kőnig's lemma shows that any finitely branching infinite subtree must have such a path.

For any subtree $T$ of $\omega^{<\omega}$ the notation $\operatorname{Ext}(T)$ denotes the set of nodes of $T$ through which there is an infinite path. Even when $T$ is computable the set $\operatorname{Ext}(T)$ may not be computable. Whenever a subtree $T$ of $\omega^{<\omega}$ has an infinite path, the path is computable from $\operatorname{Ext}(T)$, step by step, greedily choosing a successor in $\operatorname{Ext}(T)$ at each step. The restriction to $\operatorname{Ext}(T)$ ensures that this greedy process cannot get stuck.

There exist non-finitely branching computable subtrees of $\omega^{<\omega}$ that have no [arithmetical](https://en.wikipedia.org/wiki/Arithmetical_hierarchy) path, and indeed no [hyperarithmetical](https://en.wikipedia.org/wiki/Analytical_hierarchy) path.[\[3\]](#cite_note-3) However, every computable subtree of $\omega^{<\omega}$ with a path must have a path computable from [Kleene's O](https://en.wikipedia.org/wiki/Kleene's_O), the canonical $\Pi^1_1$ complete set. This is because the set $\operatorname{Ext}(T)$ is always $\Sigma^1_1$ (for the meaning of this notation, see [analytical hierarchy](https://en.wikipedia.org/wiki/Analytical_hierarchy)) when $T$ is computable.

A finer analysis has been conducted for computably bounded trees. A subtree of $\omega^{<\omega}$ is called **computably bounded** or **recursively bounded** if there is a computable function $f$ from $\omega$ to $\omega$ such that for every sequence in the tree and every natural number $n$, the $n$th element of the sequence is at most $f(n)$. Thus $f$ gives a bound for how "wide" the tree is. The following [basis theorems](https://en.wikipedia.org/wiki/Basis_theorem_(computability)) apply to infinite, computably bounded, computable subtrees of $\omega^{< \omega}$.

- Any such tree has a path computable from $0'$, the canonical Turing complete set that can decide the [halting problem](https://en.wikipedia.org/wiki/Halting_problem).
- Any such tree has a path that is [low](https://en.wikipedia.org/wiki/Low_(computability)). This is known as the [low basis theorem](https://en.wikipedia.org/wiki/Low_basis_theorem).
- Any such tree has a path that is *hyperimmune free*. This means that any function computable from the path is dominated by a computable function.
- For any noncomputable subset $X$ of $\omega$ the tree has a path that does not compute $X$.

The Weak Kőnig's lemma states that every infinite [binary tree](https://en.wikipedia.org/wiki/Binary_tree) has an infinite branch. It is used to define the subsystem WKL<sub>0</sub> of [second-order arithmetic](https://en.wikipedia.org/wiki/Second-order_arithmetic). This subsystem has an important role in [reverse mathematics](https://en.wikipedia.org/wiki/Reverse_mathematics). Here a binary tree is one in which every term of every sequence in the tree is 0 or 1, which is to say the tree is computably bounded via the [constant function](https://en.wikipedia.org/wiki/Constant_function) 2.

Over RCA<sub>0</sub>, the Weak Kőnig's lemma is not provable, so the system WKL<sub>0</sub>, obtained by adding the Weak Kőnig's lemma to RCA<sub>0</sub>, is strictly stronger.

Over WKL<sub>0</sub>, the full form of Kőnig's lemma is not provable, but is equivalent to the stronger subsystem ACA<sub>0</sub>.

The Weak Weak Kőnig's lemma states that every fat infinite binary tree has an infinite branch. The system obtained by adding it to is called WWKL<sub>0</sub>. Its strength is strictly between RCA<sub>0</sub> and WKL<sub>0</sub>. A fat infinite binary tree is an infinite binary tree, such that $\liminf_n \frac{1}{2^n}|\#(\text{nodes at level }n)| > 0$. In other words, the proportion of nodes in the tree at level *n* never drops below a lower bound, no matter how deep we go down the tree.

## Relationship to constructive mathematics and compactness

The proof given above is not generally considered to be [constructive](https://en.wikipedia.org/wiki/Mathematical_constructivism), because at each step it uses a [proof by contradiction](https://en.wikipedia.org/wiki/Reductio_ad_absurdum) to establish that there exists an adjacent vertex from which infinitely many other vertices can be reached, and because of the reliance on a weak form of the [axiom of choice](https://en.wikipedia.org/wiki/Axiom_of_choice). Facts about the computational aspects of the lemma suggest that no proof can be given that would be considered constructive by the main schools of [constructive mathematics](https://en.wikipedia.org/wiki/Constructive_mathematics).

The fan theorem of [L. E. J. Brouwer](https://en.wikipedia.org/wiki/Luitzen_Egbertus_Jan_Brouwer) ([1927](#CITEREFBrouwer1927)) is, from a classical point of view, the [contrapositive](https://en.wikipedia.org/wiki/Contrapositive) of a form of Kőnig's lemma. A subset *S* of $\{0,1\}^{<\omega}$ is called a *bar* if any function from $\omega$ to the set $\{0,1\}$ has some initial segment in *S*. A bar is *detachable* if every sequence is either in the bar or not in the bar (this assumption is required because the theorem is ordinarily considered in situations where the [law of the excluded middle](https://en.wikipedia.org/wiki/Law_of_the_excluded_middle) is not assumed). A bar is *uniform* if there is some number $N$ so that any function from $\omega$ to $\{0,1\}$ has an initial segment in the bar of length no more than $N$. Brouwer's fan theorem says that any detachable bar is uniform.

This can be proven in a classical setting by considering the bar as an open covering of the [compact](https://en.wikipedia.org/wiki/Compact_space) topological space $\{0,1\}^\omega$. Each sequence in the bar represents a basic [open set](https://en.wikipedia.org/wiki/Open_set) of this space, and these basic open sets cover the space by assumption. By compactness, this cover has a finite subcover. The *N* of the fan theorem can be taken to be the length of the longest sequence whose basic open set is in the finite subcover. This topological proof can be used in classical mathematics to show that the following form of Kőnig's lemma holds: for any natural number *k*, any infinite subtree of the tree $\{0,\ldots,k\}^{<\omega}$ has an infinite path.

## Relationship with the axiom of choice

Kőnig's lemma may be considered to be a choice principle; the first proof above illustrates the relationship between the lemma and the [axiom of dependent choice](https://en.wikipedia.org/wiki/Axiom_of_dependent_choice). At each step of the induction, a vertex with a particular property must be selected. Although it is proved that at least one appropriate vertex exists, if there is more than one suitable vertex there may be no canonical choice. In fact, the full strength of the axiom of dependent choice is not needed; as described below, the [axiom of countable choice](https://en.wikipedia.org/wiki/Axiom_of_countable_choice) suffices.

If the graph is countable, the vertices are well-ordered and one can canonically choose the smallest suitable vertex. In this case, Kőnig's lemma is provable in second-order arithmetic with [arithmetical comprehension](https://en.wikipedia.org/wiki/Arithmetical_comprehension), and, a fortiori, in [ZF set theory](https://en.wikipedia.org/wiki/Zermelo–Fraenkel_set_theory) (without choice).

Kőnig's lemma is essentially the restriction of the axiom of dependent choice to entire relations $R$ such that for each $x$ there are only finitely many $z$ such that $xRz$. Although the axiom of choice is, in general, stronger than the principle of dependent choice, this restriction of dependent choice is equivalent to a restriction of the axiom of choice. In particular, when the branching at each node is done on a finite subset of an arbitrary set not assumed to be countable, the form of Kőnig's lemma that says "Every infinite finitely branching tree has an infinite path" is equivalent to the principle that every [countable set](https://en.wikipedia.org/wiki/Countable_set) of finite sets has a choice function, that is to say, the axiom of countable choice for finite sets.[\[4\]](#cite_note-4) This form of the axiom of choice (and hence of Kőnig's lemma) is not provable in ZF set theory.

## Generalization

In the [category of sets](https://en.wikipedia.org/wiki/Category_of_sets), the [inverse limit](https://en.wikipedia.org/wiki/Inverse_limit) of any inverse system of non-empty finite sets is non-empty. This may be seen as a generalization of Kőnig's lemma and can be proved with [Tychonoff's theorem](https://en.wikipedia.org/wiki/Tychonoff's_theorem), viewing the finite sets as compact discrete spaces, and then using the [finite intersection property](https://en.wikipedia.org/wiki/Finite_intersection_property) characterization of compactness.

## See also

- [Aronszajn tree](https://en.wikipedia.org/wiki/Aronszajn_tree), for the possible existence of counterexamples when generalizing the lemma to higher cardinalities.
- [PA degree](https://en.wikipedia.org/wiki/PA_degree)

## Notes

1.  <span id="cite_note-1">[↑](#cite_ref-1) [Kőnig (1927)](#CITEREFKőnig1927) as explained in [Franchella (1997)](#CITEREFFranchella1997)</span>
2.  <span id="cite_note-2">[↑](#cite_ref-2) [Knuth (1968)](#CITEREFKnuth1968), p. 382</span>
3.  <span id="cite_note-3">[↑](#cite_ref-3) [Rogers (1967)](#CITEREFRogers1967), p. 418ff.</span>
4.  <span id="cite_note-4">[↑](#cite_ref-4) [Truss (1976)](#CITEREFTruss1976), p. 273; [Howard & Rubin (1998)](#CITEREFHowardRubin1998), pp. 20, 243; compare [Lévy (1979)](#CITEREFLévy1979), Exercise IX.2.18.</span>

## References

- [Brouwer, L. E. J.](https://en.wikipedia.org/wiki/Luitzen_Egbertus_Jan_Brouwer) (1927), *On the Domains of Definition of Functions*. published in van Heijenoort, Jean, ed. (1967), *From Frege to Gödel*
- Franchella, Miriam (1997), "On the origins of Dénes König's infinity lemma", *Archive for History of Exact Sciences*, **51** (51(1)3:2-3): 3–27, [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1007/BF00376449](https://doi.org/10.1007%2FBF00376449), [S2CID](https://en.wikipedia.org/wiki/S2CID_(identifier)) [117198918](https://api.semanticscholar.org/CorpusID:117198918)
- Howard, Paul; [Rubin, Jean](https://en.wikipedia.org/wiki/Jean_E._Rubin) (1998), *Consequences of the Axiom of Choice*, Mathematical Surveys and Monographs, vol. 59, Providence, RI: American Mathematical Society
- [Kőnig, D.](https://en.wikipedia.org/wiki/Dénes_Kőnig) (1927), ["Über eine Schlussweise aus dem Endlichen ins Unendliche"](http://acta.fyx.hu/acta/showCustomerArticle.action?id=5131&dataObjectType=article&returnAction=showCustomerVolume&sessionDataSetId=2b29ea26fa2c9ba&style=), *Acta Sci. Math. (Szeged)* (in German), **3** (2–3): 121–130, retrieved 2014-12-23`{{`[`citation`](https://en.wikipedia.org/wiki/Template:Citation)`}}`: CS1 maint: deprecated archival service ([link](https://en.wikipedia.org/wiki/Category:CS1_maint:_deprecated_archival_service))
- [Lévy, Azriel](https://en.wikipedia.org/wiki/Azriel_Lévy) (1979), *Basic Set Theory*, Springer, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [3-540-08417-7](https://en.wikipedia.org/wiki/Special:BookSources/3-540-08417-7), [MR](https://en.wikipedia.org/wiki/MR_(identifier)) [0533962](https://mathscinet.ams.org/mathscinet-getitem?mr=0533962); reprint, Dover, 2002, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-486-42079-5](https://en.wikipedia.org/wiki/Special:BookSources/0-486-42079-5).
- [Rogers, Hartley Jr.](https://en.wikipedia.org/wiki/Hartley_Rogers,_Jr.) (1967), *Theory of Recursive Functions and Effective Computability*, McGraw-Hill, [MR](https://en.wikipedia.org/wiki/MR_(identifier)) [0224462](https://mathscinet.ams.org/mathscinet-getitem?mr=0224462)
- [Truss, J.](https://en.wikipedia.org/wiki/John_Truss) (1976), "Some cases of König's lemma", in Marek, V. Wiktor; Srebrny, Marian; Zarach, Andrzej (eds.), *Set Theory and Hierarchy Theory a Memorial Tribute to Andrzej Mostowski*, Lecture Notes in Mathematics, vol. 537, Springer, pp. 273–284, [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1007/BFb0096907](https://doi.org/10.1007%2FBFb0096907), [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-3-540-07856-2](https://en.wikipedia.org/wiki/Special:BookSources/978-3-540-07856-2), [MR](https://en.wikipedia.org/wiki/MR_(identifier)) [0429557](https://mathscinet.ams.org/mathscinet-getitem?mr=0429557)
- [Knuth, Donald](https://en.wikipedia.org/wiki/Donald_Knuth) (1968), *Art of Computer Programming, Volume 1: Fundamental Algorithms*, p. 382, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-201-03801-9](https://en.wikipedia.org/wiki/Special:BookSources/978-0-201-03801-9)

## Further reading

- Cenzer, Douglas (1999), "$\Pi^0_1$ classes in computability theory", [*Handbook of Computability Theory*](https://archive.org/details/handbookofcomput0140unse/page/37), Elsevier, pp. [37–85](https://archive.org/details/handbookofcomput0140unse/page/37), [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1016/S0049-237X(99)80018-4](https://doi.org/10.1016%2FS0049-237X%2899%2980018-4), [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-444-89882-4](https://en.wikipedia.org/wiki/Special:BookSources/0-444-89882-4), [MR](https://en.wikipedia.org/wiki/MR_(identifier)) [1720779](https://mathscinet.ams.org/mathscinet-getitem?mr=1720779)
- [Kőnig, D.](https://en.wikipedia.org/wiki/Dénes_Kőnig) (1926), ["Sur les correspondances multivoques des ensembles"](http://matwbn.icm.edu.pl/ksiazki/fm/fm8/fm815.pdf) (PDF), *Fundamenta Mathematicae* (in French), **8** (8): 114–134, [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.4064/fm-8-1-114-134](https://doi.org/10.4064%2Ffm-8-1-114-134)
- [Kőnig, D.](https://en.wikipedia.org/wiki/Dénes_Kőnig) (1936), *Theorie der Endlichen und Unendlichen Graphen: Kombinatorische Topologie der Streckenkomplexe* (in German), Leipzig: Akad. Verlag
- Simpson, Stephen G. (1999), *Subsystems of Second Order Arithmetic*, Perspectives in Mathematical Logic, Springer, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [3-540-64882-8](https://en.wikipedia.org/wiki/Special:BookSources/3-540-64882-8), [MR](https://en.wikipedia.org/wiki/MR_(identifier)) [1723993](https://mathscinet.ams.org/mathscinet-getitem?mr=1723993)
- [Soare, Robert I.](https://en.wikipedia.org/wiki/Robert_I._Soare) (1987), *Recursively Enumerable Sets and Degrees: A study of computable functions and computably generated sets*, Perspectives in Mathematical Logic, Springer, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [3-540-15299-7](https://en.wikipedia.org/wiki/Special:BookSources/3-540-15299-7), [MR](https://en.wikipedia.org/wiki/MR_(identifier)) [0882921](https://mathscinet.ams.org/mathscinet-getitem?mr=0882921)

## External links

- [Stanford Encyclopedia of Philosophy: Constructive Mathematics](http://plato.stanford.edu/entries/mathematics-constructive/)
- The [Mizar project](https://en.wikipedia.org/wiki/Mizar_system) has completely formalized and automatically checked the proof of a version of Kőnig's lemma in the file [TREES_2](http://mizar.org/JFM/Vol3/trees_2.html).
