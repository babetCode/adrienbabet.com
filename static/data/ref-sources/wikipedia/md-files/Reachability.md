---
title: "Reachability"
source: https://en.wikipedia.org/wiki/Reachability
revision: 1388564505
permalink: https://en.wikipedia.org/w/index.php?oldid=1388564505
last_modified: 2026-11-28T20:37:14Z
license: CC BY-SA 4.0 (Wikipedia contributors)
---

In [graph theory](https://en.wikipedia.org/wiki/Graph_theory), **reachability** refers to the ability to get from one [vertex](https://en.wikipedia.org/wiki/Vertex_(graph_theory)) to another within a graph. A vertex $s$ can reach a vertex $t$ (and $t$ is reachable from $s$) if there exists a sequence of [adjacent](https://en.wikipedia.org/wiki/Glossary_of_graph_theory#Basics) vertices (i.e. a [walk](https://en.wikipedia.org/wiki/Path_(graph_theory))) which starts with $s$ and ends with $t$.

In an undirected graph, reachability between all pairs of vertices can be determined by identifying the [connected components](https://en.wikipedia.org/wiki/Connected_component_(graph_theory)) of the graph. Any pair of vertices in such a graph can reach each other [if and only if](https://en.wikipedia.org/wiki/Iff) they belong to the same connected component; therefore, in such a graph, reachability is symmetric ($s$ reaches $t$ [iff](https://en.wikipedia.org/wiki/Iff) $t$ reaches $s$). The connected components of an undirected graph can be identified in linear time. The remainder of this article focuses on the more difficult problem of determining pairwise reachability in a [directed graph](Directed_graph.md) (which, incidentally, need not be symmetric).

## Definition

For a directed graph $G = (V, E)$, with vertex set $V$ and edge set $E$, the reachability [relation](https://en.wikipedia.org/wiki/Relation_(mathematics)) of $G$ is the [transitive closure](https://en.wikipedia.org/wiki/Transitive_closure) of $E$, which is to say the set of all ordered pairs $(s,t)$ of vertices in $V$ for which there exists a sequence of vertices $v_0 = s, v_1, v_2, ..., v_k = t$ such that the edge $(v_{i-1},v_i)$ is in $E$ for all $1 \leq i \leq k$.[\[1\]](#cite_note-skiena-1)

If $G$ is [acyclic](Directed_acyclic_graph.md), then its reachability relation is a [partial order](https://en.wikipedia.org/wiki/Partial_order); any partial order may be defined in this way, for instance as the reachability relation of its [transitive reduction](https://en.wikipedia.org/wiki/Transitive_reduction).[\[2\]](#cite_note-2) A noteworthy consequence of this is that since partial orders are anti-symmetric, if $s$ can reach $t$, then we know that $t$ *cannot* reach $s$. Intuitively, if we could travel from $s$ to $t$ and back to $s$, then $G$ would contain a [cycle](https://en.wikipedia.org/wiki/Cycle_(graph_theory)), contradicting that it is acyclic. If $G$ is directed but *not* acyclic (i.e. it contains at least one cycle), then its reachability relation will correspond to a [preorder](https://en.wikipedia.org/wiki/Preorder) instead of a partial order.[\[3\]](#cite_note-3)

## Algorithms

Algorithms for determining reachability fall into two classes: those that require [preprocessing](https://en.wikipedia.org/wiki/Data_pre-processing) and those that do not.

If you have only one (or a few) queries to make, it may be more efficient to forgo the use of more complex data structures and compute the reachability of the desired pair directly. This can be accomplished in [linear time](https://en.wikipedia.org/wiki/Linear_time) using algorithms such as [breadth first search](https://en.wikipedia.org/wiki/Breadth_first_search) or [iterative deepening depth-first search](https://en.wikipedia.org/wiki/Iterative_deepening_depth-first_search).[\[4\]](#cite_note-4)

If you will be making many queries, then a more sophisticated method may be used; the exact choice of method depends on the nature of the graph being analysed. In exchange for preprocessing time and some extra storage space, we can create a [data structure](https://en.wikipedia.org/wiki/Data_structure) which can then answer reachability queries on any pair of vertices in as low as $O(1)$ time. Three different algorithms and data structures for three different, increasingly specialized situations are outlined below.

### <span id="Floyd.E2.80.93Warshall_Algorithm"></span>Floyd–Warshall Algorithm

The [Floyd–Warshall algorithm](https://en.wikipedia.org/wiki/Floyd–Warshall_algorithm)[\[5\]](#cite_note-5) can be used to compute the transitive closure of any directed graph, which gives rise to the reachability relation as in the definition, above.

The algorithm requires $O(|V|^3)$ time and $O(|V|^2)$ space in the worst case. This algorithm is not solely interested in reachability as it also computes the shortest path distance between all pairs of vertices. For graphs containing negative cycles, [shortest paths](https://en.wikipedia.org/wiki/Shortest_path_problem) may be undefined, but reachability between pairs can still be noted.

### <span id="Thorup.27s_Algorithm"></span>Thorup's Algorithm

For [planar](https://en.wikipedia.org/wiki/Planar_Graph) [digraphs](Directed_graph.md), a much faster method is available, as described by [Mikkel Thorup](https://en.wikipedia.org/wiki/Mikkel_Thorup) in 2004.[\[6\]](#cite_note-6) This method can answer reachability queries on a planar graph in $O(1)$ time after spending $O(n \log{n})$ preprocessing time to create a data structure of $O(n \log{n})$ size. This algorithm can also supply approximate shortest path distances, as well as route information.

The overall approach is to associate with each vertex a relatively small set of so-called separator paths such that any path from a vertex $v$ to any other vertex $w$ must go through at least one of the separators associated with $v$ or $w$. An outline of the reachability related sections follows.

Given a graph $G$, the algorithm begins by organizing the vertices into layers starting from an arbitrary vertex $v_0$. The layers are built in alternating steps by first considering all vertices reachable *from* the previous step (starting with just $v_0$) and then all vertices which reach *to* the previous step until all vertices have been assigned to a layer. By construction of the layers, every vertex appears at most two layers, and every [directed path](https://en.wikipedia.org/wiki/Path_(graph_theory)#Different_types_of_paths), or dipath, in $G$ is contained within two adjacent layers $L_i$ and $L_{i+1}$. Let $k$ be the last layer created, that is, the lowest value for $k$ such that $\bigcup_{i=0}^{k} L_i = V$.

The graph is then re-expressed as a series of digraphs $G_0, G_1, \ldots,
G_{k-1}$ where each $G_i = r_i \cup L_i \cup L_{i+1}$ and where $r_i$ is the contraction of all previous levels $L_0 \ldots L_{i-1}$ into a single vertex. Because every dipath appears in at most two consecutive layers, and because each $G_i$ is formed by two consecutive layers, every dipath in $G$ appears in its entirety in at least one $G_i$ (and no more than 2 consecutive such graphs)

For each $G_i$, three separators are identified which, when removed, break the graph into three components which each contain at most $1/2$ the vertices of the original. As $G_i$ is built from two layers of opposed dipaths, each separator may consist of up to 2 dipaths, for a total of up to 6 dipaths over all of the separators. Let $S$ be this set of dipaths. The proof that such separators can always be found is related to the [Planar Separator Theorem](https://en.wikipedia.org/wiki/Planar_Separator_Theorem) of Lipton and Tarjan, and these separators can be located in linear time.

For each $Q \in S$, the directed nature of $Q$ provides for a natural indexing of its vertices from the start to the end of the path. For each vertex $v$ in $G_i$, we locate the first vertex in $Q$ reachable by $v$, and the last vertex in $Q$ that reaches to $v$. That is, we are looking at how early into $Q$ we can get from $v$, and how far we can stay in $Q$ and still get back to $v$. This information is stored with each $v$. Then for any pair of vertices $u$ and $w$, $u$ can reach $w$ *via* $Q$ if $u$ connects to $Q$ earlier than $w$ connects from $Q$.

Every vertex is labelled as above for each step of the recursion which builds $G_0 \ldots, G_k$. As this recursion has logarithmic depth, a total of $O(\log{n})$ extra information is stored per vertex. From this point, a logarithmic time query for reachability is as simple as looking over each pair of labels for a common, suitable $Q$. The original paper then works to tune the query time down to $O(1)$.

In summarizing the analysis of this method, first consider that the layering approach partitions the vertices so that each vertex is considered only $O(1)$ times. The separator phase of the algorithm breaks the graph into components which are at most $1/2$ the size of the original graph, resulting in a logarithmic recursion depth. At each level of the recursion, only linear work is needed to identify the separators as well as the connections possible between vertices. The overall result is $O(n \log n)$ preprocessing time with only $O(\log{n})$ additional information stored for each vertex.

### <span id="Kameda.27s_Algorithm"></span>Kameda's Algorithm

![A suitable digraph for Kameda's method with \\s\\ and \\t\\ added](https://thumb.wikimedia.org/wikipedia/commons/thumb/e/e7/Graph_suitable_for_Kameda%27s_method.svg/250px-Graph_suitable_for_Kameda%27s_method.svg.png)

![The same graph as above after Kameda's algorithm has run, showing the DFS labels for each verte](https://thumb.wikimedia.org/wikipedia/commons/thumb/5/5c/Kameda%27s_algorithm_run.svg/250px-Kameda%27s_algorithm_run.svg.png)

An even faster method for pre-processing, due to T. Kameda in 1975,[\[7\]](#cite_note-7) can be used if the graph is [planar](https://en.wikipedia.org/wiki/Planar_graph), [acyclic](Directed_acyclic_graph.md), and also exhibits the following additional properties: all 0-[indegree](Directed_graph.md#Indegree_and_outdegree) and all 0-[outdegree](Directed_graph.md#Indegree_and_outdegree) vertices appear on the same [face](https://en.wikipedia.org/wiki/Glossary_of_graph_theory#face) (often assumed to be the outer face), and it is possible to partition the boundary of that face into two parts such that all 0-indegree vertices appear on one part, and all 0-outdegree vertices appear on the other (i.e. the two types of vertices do not alternate).

If $G$ exhibits these properties, then we can preprocess the graph in only $O(n)$ time, and store only $O(\log{n})$ extra bits per vertex, answering reachability queries for any pair of vertices in $O(1)$ time with a simple comparison.

Preprocessing performs the following steps. We add a new vertex $s$ which has an edge to each 0-indegree vertex, and another new vertex $t$ with edges from each 0-outdegree vertex. Note that the properties of $G$ allow us to do so while maintaining planarity, that is, there will still be no edge crossings after these additions. For each vertex we store the list of adjacencies (out-edges) in order of the planarity of the graph (for example, clockwise with respect to the graph's embedding). We then initialize a counter $i = n + 1$ and begin a Depth-First Traversal from $s$. During this traversal, the [adjacency list](https://en.wikipedia.org/wiki/Adjacency_list) of each vertex is visited from left-to-right as needed. As vertices are popped from the traversal's stack, they are labelled with the value $i$, and $i$ is then decremented. Note that $t$ is always labelled with the value $n+1$ and $s$ is always labelled with $0$. The depth-first traversal is then repeated, but this time the adjacency list of each vertex is visited from right-to-left.

When completed, $s$ and $t$, and their incident edges, are removed. Each remaining vertex stores a 2-dimensional label with values from $1$ to $n$. Given two vertices $u$ and $v$, and their labels $L(u) = (a_1, a_2)$ and $L(v) =(b_1, b_2)$, we say that $L(u) < L(v)$ if and only if $a_1 \leq b_1$, $a_2 \leq
b_2$, and there exists at least one component $a_1$ or $a_2$ which is strictly less than $b_1$ or $b_2$, respectively.

The main result of this method then states that $v$ is reachable from $u$ if and only if $L(u) < L(v)$, which is easily calculated in $O(1)$ time.

## Related problems

A related problem is to solve reachability queries with some number $k$ of vertex failures. For example: "Can vertex $u$ still reach vertex $v$ even though vertices $s_1, s_2, ..., s_k$ have failed and can no longer be used?" A similar problem may consider edge failures rather than vertex failures, or a mix of the two. The breadth-first search technique works just as well on such queries, but constructing an efficient oracle is more challenging.[\[8\]](#cite_note-8)[\[9\]](#cite_note-9)

Another problem related to reachability queries is in quickly recalculating changes to reachability relationships when some portion of the graph is changed. For example, this is a relevant concern to [garbage collection](https://en.wikipedia.org/wiki/Garbage_collection_(computer_science)) which needs to balance the reclamation of memory (so that it may be reallocated) with the performance concerns of the running application.

## See also

- [Gammoid](https://en.wikipedia.org/wiki/Gammoid)
- [*st*-connectivity](https://en.wikipedia.org/wiki/St-connectivity)

## References

1.  <span id="cite_note-skiena-1">[↑](#cite_ref-skiena_1-0) Skiena, Steven S. (2011), "15.5 Transitive Closure and Reduction", [*The Algorithm Design Manual*](https://books.google.com/books?id=7XUSn0IKQEgC&pg=PA495) (2nd ed.), Springer, pp. 495–497, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9781848000698](https://en.wikipedia.org/wiki/Special:BookSources/9781848000698).</span>
2.  <span id="cite_note-2">[↑](#cite_ref-2) Cohn, Paul Moritz (2003), [*Basic Algebra: Groups, Rings, and Fields*](https://books.google.com/books?id=VESm0MJOiDQC&pg=PA17), Springer, p. 17, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9781852335878](https://en.wikipedia.org/wiki/Special:BookSources/9781852335878).</span>
3.  <span id="cite_note-3">[↑](#cite_ref-3) Schmidt, Gunther (2010), [*Relational Mathematics*](https://books.google.com/books?id=E4dREBTs5WsC&pg=PA559), Encyclopedia of Mathematics and Its Applications, vol. 132, Cambridge University Press, p. 77, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9780521762687](https://en.wikipedia.org/wiki/Special:BookSources/9780521762687).</span>
4.  <span id="cite_note-4">[↑](#cite_ref-4) [Gersting, Judith L.](https://en.wikipedia.org/wiki/Judith_Gersting) (2006), [*Mathematical Structures for Computer Science*](https://books.google.com/books?id=lvAo3AeJikQC&pg=PA519) (6th ed.), Macmillan, p. 519, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9780716768647](https://en.wikipedia.org/wiki/Special:BookSources/9780716768647).</span>
5.  <span id="cite_note-5">[↑](#cite_ref-5) [Cormen, Thomas H.](https://en.wikipedia.org/wiki/Thomas_H._Cormen); [Leiserson, Charles E.](https://en.wikipedia.org/wiki/Charles_E._Leiserson); [Rivest, Ronald L.](https://en.wikipedia.org/wiki/Ronald_L._Rivest); [Stein, Clifford](https://en.wikipedia.org/wiki/Clifford_Stein) (2001), "Transitive closure of a directed graph", *[Introduction to Algorithms](https://en.wikipedia.org/wiki/Introduction_to_Algorithms)* (2nd ed.), MIT Press and McGraw-Hill, pp. 632–634, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-262-03293-7](https://en.wikipedia.org/wiki/Special:BookSources/0-262-03293-7).</span>
6.  <span id="cite_note-6">[↑](#cite_ref-6) [Thorup, Mikkel](https://en.wikipedia.org/wiki/Mikkel_Thorup) (2004), "Compact oracles for reachability and approximate distances in planar digraphs", *[Journal of the ACM](https://en.wikipedia.org/wiki/Journal_of_the_ACM)*, **51** (6): 993–1024, [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1145/1039488.1039493](https://doi.org/10.1145%2F1039488.1039493), [MR](https://en.wikipedia.org/wiki/MR_(identifier)) [2145261](https://mathscinet.ams.org/mathscinet-getitem?mr=2145261), [S2CID](https://en.wikipedia.org/wiki/S2CID_(identifier)) [18864647](https://api.semanticscholar.org/CorpusID:18864647).</span>
7.  <span id="cite_note-7">[↑](#cite_ref-7) Kameda, T (1975), "On the vector representation of the reachability in planar directed graphs", *[Information Processing Letters](https://en.wikipedia.org/wiki/Information_Processing_Letters)*, **3** (3): 75–77, [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1016/0020-0190(75)90019-8](https://doi.org/10.1016%2F0020-0190%2875%2990019-8).</span>
8.  <span id="cite_note-8">[↑](#cite_ref-8) Demetrescu, Camil; [Thorup, Mikkel](https://en.wikipedia.org/wiki/Mikkel_Thorup); Chowdhury, Rezaul Alam; Ramachandran, Vijaya (2008), "Oracles for distances avoiding a failed node or link", *[SIAM Journal on Computing](https://en.wikipedia.org/wiki/SIAM_Journal_on_Computing)*, **37** (5): 1299–1318, [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1137/S0097539705429847](https://doi.org/10.1137%2FS0097539705429847), [MR](https://en.wikipedia.org/wiki/MR_(identifier)) [2386269](https://mathscinet.ams.org/mathscinet-getitem?mr=2386269).</span>
9.  <span id="cite_note-9">[↑](#cite_ref-9) Halftermeyer, Pierre, [*Connectivity in Networks and Compact Labeling Schemes for Emergency Planning*](https://tel.archives-ouvertes.fr/tel-01110316/document), Universite de Bordeaux.</span>
