---
title: "Directed graph"
source: https://en.wikipedia.org/wiki/Directed_graph
revision: 1351816889
permalink: https://en.wikipedia.org/w/index.php?oldid=1351816889
last_modified: 2026-04-30T08:58:18Z
license: CC BY-SA 4.0 (Wikipedia contributors)
---

![A directed graph](https://thumb.wikimedia.org/wikipedia/commons/thumb/2/23/Directed_graph_no_background.svg/250px-Directed_graph_no_background.svg.png)

In [mathematics](https://en.wikipedia.org/wiki/Mathematics), and more specifically in [graph theory](https://en.wikipedia.org/wiki/Graph_theory), a **directed graph** (or **digraph**) is a [graph](https://en.wikipedia.org/wiki/Graph_(discrete_mathematics)) that is made up of a set of [vertices](https://en.wikipedia.org/wiki/Vertex_(graph_theory)) connected by directed [edges](https://en.wikipedia.org/wiki/Edge_(graph_theory)), often called **arcs**.

## Definition

In formal terms, a directed graph is an ordered pair *G* = (*V*, *A*) where[\[1\]](#cite_note-1)

- *V* is a [set](https://en.wikipedia.org/wiki/Set_(mathematics)) whose [elements](https://en.wikipedia.org/wiki/Element_(mathematics)) are called *[vertices](https://en.wikipedia.org/wiki/Vertex_(graph_theory))*, *nodes*, or *points*;
- *A* is a set of [ordered pairs](https://en.wikipedia.org/wiki/Ordered_pair) of vertices, called *arcs*, *directed edges* (sometimes simply *edges* with the corresponding set named *E* instead of *A*), *arrows*, or *directed lines*.

It differs from an ordinary or [undirected graph](https://en.wikipedia.org/wiki/Undirected_graph), in that the latter is defined in terms of [unordered pairs](https://en.wikipedia.org/wiki/Unordered_pair) of vertices, which are usually called *edges*, *links* or *lines*.

The aforementioned definition does not allow a directed graph to have multiple arrows with the same source and target nodes, but some authors consider a broader definition that allows directed graphs to have such multiple arcs (namely, they allow the arc set to be a [multiset](https://en.wikipedia.org/wiki/Multiset)). Sometimes these entities are called **[directed multigraphs](https://en.wikipedia.org/wiki/Directed_multigraph)** (or **multidigraphs**).\
On the other hand, the aforementioned definition allows a directed graph to have [loops](https://en.wikipedia.org/wiki/Loop_(graph_theory)) (that is, arcs that directly connect nodes with themselves), but some authors consider a narrower definition that does not allow directed graphs to have loops.[\[2\]](#cite_note-Chartrand-2) Directed graphs without loops may be called **simple directed graphs**, while directed graphs with loops may be called *loop-digraphs* (see section [Types of directed graph](#Types_of_directed_graphs)).

## Types of directed graphs

### Subclasses

![A simple directed acyclic graph](https://thumb.wikimedia.org/wikipedia/commons/thumb/0/03/Directed_acyclic_graph_2.svg/250px-Directed_acyclic_graph_2.svg.png)

![A tournament on 4 vertices](https://thumb.wikimedia.org/wikipedia/commons/thumb/8/89/4-tournament.svg/120px-4-tournament.svg.png)

- **Symmetric directed graphs** are directed graphs where all edges appear twice, one in each direction (that is, for every arrow that belongs to the digraph, the corresponding inverse arrow also belongs to it). (Such an edge is sometimes called "bidirected" and such graphs are sometimes called "bidirected", but this conflicts with the meaning for [bidirected graphs](https://en.wikipedia.org/wiki/Bidirected_graph).)
- **Simple directed graphs** are directed graphs that have no [loops](https://en.wikipedia.org/wiki/Loop_(graph_theory)) (arrows that directly connect vertices to themselves) and no multiple arrows with same source and target nodes. As already introduced, in case of multiple arrows the entity is usually addressed as *[directed multigraph](https://en.wikipedia.org/wiki/Directed_multigraph)*. Some authors describe digraphs with loops as *loop-digraphs*.[\[2\]](#cite_note-Chartrand-2)
  - **Complete directed graphs** are simple directed graphs where each pair of vertices is joined by a symmetric pair of directed arcs (it is equivalent to an undirected [complete graph](https://en.wikipedia.org/wiki/Complete_graph) with the edges replaced by pairs of inverse arcs). It follows that a complete digraph is symmetric.
  - **Semicomplete multipartite digraphs** are simple digraphs in which the vertex set is partitioned into sets such that for every pair of vertices *x* and *y* in different sets, there is an arc between *x* and *y*. There can be one arc between *x* and *y* or two arcs in opposite directions.[\[3\]](#cite_note-3)
  - **Semicomplete digraphs** are simple digraphs where there is an arc between each pair of vertices. Every semicomplete digraph is a semicomplete multipartite digraph in a trivial way, with each vertex constituting a set of the partition.[\[4\]](#cite_note-Bang-Jensen_2018-4)
  - **Quasi-transitive digraphs** are simple digraphs where for every triple *x*, *y*, *z* of distinct vertices with arcs from *x* to *y* and from *y* to *z*, there is an arc between *x* and *z*. There can be just one arc between *x* and *z* or two arcs in opposite directions. A semicomplete digraph is a quasi-transitive digraph. There are extensions of quasi-transitive digraphs called *k*-quasi-transitive digraphs.[\[5\]](#cite_note-5)
  - **[Oriented graphs](https://en.wikipedia.org/wiki/Oriented_graph)** are directed graphs having no opposite pairs of directed edges (i.e. at most one of (*x*, *y*) and (*y*, *x*) may be arrows of the graph). It follows that a directed graph is an oriented graph if and only if it has no [2-cycle](https://en.wikipedia.org/wiki/Directed_cycle).[\[6\]](#cite_note-6) Such a graph can be obtained by applying an [orientation](https://en.wikipedia.org/wiki/Orientation_(graph_theory)) to an undirected graph.
    - **[Tournaments](https://en.wikipedia.org/wiki/Tournament_(mathematics))** are oriented graphs obtained by choosing a direction for each edge in undirected [complete graphs](https://en.wikipedia.org/wiki/Complete_graph). A tournament is a semicomplete digraph.[\[4\]](#cite_note-Bang-Jensen_2018-4)
    - A directed graph is **acyclic** if it has no [directed cycles](https://en.wikipedia.org/wiki/Directed_cycle). The usual name for such a digraph is **[directed acyclic graph](Directed_acyclic_graph.md)** (DAG).[\[7\]](#cite_note-7)
      - *[Multitrees](https://en.wikipedia.org/wiki/Multitree)* are DAGs in which there are no two distinct directed paths from the same starting vertex to the same ending vertex.
      - *[Oriented trees](https://en.wikipedia.org/wiki/Oriented_tree)* or *polytrees* are DAGs formed by orienting the edges of trees (connected, acyclic undirected graphs).
        - *[Rooted trees](https://en.wikipedia.org/wiki/Rooted_tree)* are oriented trees in which all edges of the underlying undirected tree are directed either away from or towards the root (they are called, respectively, **arborescences** or **out-trees**, and **in-trees**.

### Digraphs with supplementary properties

- **Weighted directed graphs** (also known as **directed networks**) are (simple) directed graphs with *weights* assigned to their arrows, similarly to [weighted graphs](https://en.wikipedia.org/wiki/Weighted_graph) (which are also known as undirected networks or [weighted networks](https://en.wikipedia.org/wiki/Weighted_network)).[\[2\]](#cite_note-Chartrand-2)
  - **[Flow networks](https://en.wikipedia.org/wiki/Flow_network)** are weighted directed graphs where two nodes are distinguished, a *source* and a *sink*.
- **[Rooted directed graphs](https://en.wikipedia.org/wiki/Rooted_graph)** (also known as **flow graphs**) are digraphs in which a vertex has been distinguished as the root.
  - *[Control-flow graphs](https://en.wikipedia.org/wiki/Control-flow_graph)* are rooted digraphs used in computer science as a representation of the paths that might be traversed through a program during its execution.
- **[Signal-flow graphs](https://en.wikipedia.org/wiki/Signal-flow_graph)** are directed graphs in which nodes represent system variables and branches (edges, arcs, or arrows) represent functional connections between pairs of nodes.
- **[Flow graphs](https://en.wikipedia.org/wiki/Flow_graph_(mathematics))** are digraphs associated with a set of linear algebraic or differential equations.
- **[State diagrams](https://en.wikipedia.org/wiki/State_diagram)** are [directed multigraphs](https://en.wikipedia.org/wiki/Directed_multigraph) that represent [finite-state machines](https://en.wikipedia.org/wiki/Finite-state_machine).
- **[Commutative diagrams](https://en.wikipedia.org/wiki/Commutative_diagram)** are digraphs used in [category theory](https://en.wikipedia.org/wiki/Category_theory), where the vertices represent (mathematical) objects and the arrows represent morphisms, with the property that all directed paths with the same start and endpoints lead to the same result by composition.
- In the theory of [Lie groups](https://en.wikipedia.org/wiki/Lie_group), a **[quiver](https://en.wikipedia.org/wiki/Quiver_(mathematics))** *Q* is a directed graph serving as the domain of, and thus characterizing the shape of, a *representation* *V* defined as a [functor](https://en.wikipedia.org/wiki/Functor), specifically an object of the [functor category](https://en.wikipedia.org/wiki/Functor_category) FinVct<sub>*K*</sub><sup>*F*(*Q*)</sup> where *F*(*Q*) is the [free category](https://en.wikipedia.org/wiki/Free_category) on *Q* consisting of paths in *Q* and FinVct<sub>*K*</sub> is the category of finite-dimensional [vector spaces](https://en.wikipedia.org/wiki/Vector_space) over a [field](https://en.wikipedia.org/wiki/Field_(mathematics)) *K*. Representations of a quiver label its vertices with vector spaces and its edges (and hence paths) compatibly with [linear transformations](https://en.wikipedia.org/wiki/Linear_map) between them, and transform via [natural transformations](https://en.wikipedia.org/wiki/Natural_transformation).

## Basic terminology

![Oriented graph with corresponding incidence matrix](https://thumb.wikimedia.org/wikipedia/commons/thumb/5/50/Incidence_matrix_-_directed_graph.svg/250px-Incidence_matrix_-_directed_graph.svg.png)

An arc (*x*, *y*) is considered to be directed *from* *x* *to* *y*; *y* is called the *head* and *x* is called the *tail* of the arc; *y* is said to be a *direct successor* of *x* and *x* is said to be a *direct predecessor* of *y*. If a [path](https://en.wikipedia.org/wiki/Path_(graph_theory)) leads from *x* to *y*, then *y* is said to be a *successor* of *x* and *reachable* from *x*, and *x* is said to be a *predecessor* of *y*. The arc (*y*, *x*) is called the *reversed arc* of (*x*, *y*).

The [adjacency matrix](https://en.wikipedia.org/wiki/Adjacency_matrix) of a multidigraph with loops is the integer-valued [matrix](https://en.wikipedia.org/wiki/Matrix_(mathematics)) with rows and columns corresponding to the vertices, where a nondiagonal entry *a*<sub>*ij*</sub> is the number of arcs from vertex *i* to vertex *j*, and the diagonal entry *a*<sub>*ii*</sub> is the number of loops at vertex *i*. The adjacency matrix of a directed graph is a [logical matrix](https://en.wikipedia.org/wiki/Logical_matrix), and is unique up to permutation of rows and columns.

Another matrix representation for a directed graph is its [incidence matrix](https://en.wikipedia.org/wiki/Incidence_matrix).

See [direction](https://en.wikipedia.org/wiki/Glossary_of_graph_theory#direction) for more definitions.

## Indegree and outdegree

![A directed graph with vertices labeled (indegree, outdegree)](https://thumb.wikimedia.org/wikipedia/commons/thumb/7/77/DirectedDegrees.svg/250px-DirectedDegrees.svg.png)

For a vertex, the number of head ends adjacent to a vertex is called the *indegree* of the vertex and the number of tail ends adjacent to a vertex is its *outdegree* (called *[branching factor](https://en.wikipedia.org/wiki/Branching_factor)* in trees).

Let *G* = (*V*, *E*) and *v* ∈ *V*. The indegree of *v* is denoted deg<sup>−</sup>(*v*) and its outdegree is denoted deg<sup>+</sup>(*v*).

A vertex with deg<sup>−</sup>(*v*) = 0 is called a *source*, as it is the origin of each of its outgoing arcs. Similarly, a vertex with deg<sup>+</sup>(*v*) = 0 is called a *sink*, since it is the end of each of its incoming arcs.

The *degree sum formula* states that, for a directed graph,

$\sum_{v \in V} \deg^-(v) = \sum_{v \in V} \deg^+(v) = |E|.$

If for every vertex *v* ∈ *V*, deg<sup>+</sup>(*v*) = deg<sup>−</sup>(*v*), the graph is called a *balanced directed graph*.[\[8\]](#cite_note-8)

## Degree sequence

The degree sequence of a directed graph is the list of its indegree and outdegree pairs; for the above example we have degree sequence ((2, 0), (2, 2), (0, 2), (1, 1)). The degree sequence is a directed graph invariant so isomorphic directed graphs have the same degree sequence. However, the degree sequence does not, in general, uniquely identify a directed graph; in some cases, non-isomorphic digraphs have the same degree sequence.

The [directed graph realization problem](https://en.wikipedia.org/wiki/Digraph_realization_problem) is the problem of finding a directed graph with the degree sequence a given sequence of positive [integer](Integer.md) pairs. (Trailing pairs of zeros may be ignored since they are trivially realized by adding an appropriate number of isolated vertices to the directed graph.) A sequence which is the degree sequence of some directed graph, i.e. for which the directed graph realization problem has a solution, is called a directed graphic or directed graphical sequence. This problem can either be solved by the [Kleitman–Wang algorithm](https://en.wikipedia.org/wiki/Kleitman–Wang_algorithm) or by the [Fulkerson–Chen–Anstee theorem](https://en.wikipedia.org/wiki/Fulkerson–Chen–Anstee_theorem).

## Directed graph connectivity

A directed graph is *weakly connected* (or just *connected*[\[9\]](#cite_note-9)) if the undirected *underlying graph* obtained by replacing all directed edges of the graph with undirected edges is a [connected graph](https://en.wikipedia.org/wiki/Connectivity_(graph_theory)).

A directed graph is *[strongly connected](https://en.wikipedia.org/wiki/Strongly_connected)* or *strong* if it contains a directed path from *x* to *y* (and from *y* to *x*) for every pair of vertices (*x*, *y*). The *strong components* are the maximal strongly connected subgraphs.

A connected [rooted graph](https://en.wikipedia.org/wiki/Rooted_graph) (or *flow graph*) is one where there exists a directed path to every vertex from a distinguished *root vertex*.

## See also

- [Binary relation](https://en.wikipedia.org/wiki/Binary_relation) – Relationship between elements of two sets
- [Coates graph](https://en.wikipedia.org/wiki/Coates_graph) – Mathematical graph for solving linear systems
- [Directed Graph Markup Language](https://en.wikipedia.org/wiki/DGML)
- [DRAKON flowchart](https://en.wikipedia.org/wiki/DRAKON) – Algorithm mapping tool
- [Flow chart](https://en.wikipedia.org/wiki/Flow_chart) – Diagram that represents a workflow or processPages displaying short descriptions of redirect targets
- [Globular set](https://en.wikipedia.org/wiki/Globular_set)
- [Glossary of graph theory](https://en.wikipedia.org/wiki/Glossary_of_graph_theory)
- [Graph database](https://en.wikipedia.org/wiki/Graph_database) – Database using graph structures for queries
- [Graph Style Sheets](https://en.wikipedia.org/wiki/Graph_Style_Sheets) – Framework in mathematics and computing
- [Graph theory](https://en.wikipedia.org/wiki/Graph_theory) – Area of discrete mathematics
- [Graph (abstract data type)](https://en.wikipedia.org/wiki/Graph_(abstract_data_type)) – Abstract data type in computer science
- [Network theory](https://en.wikipedia.org/wiki/Network_theory) – Study of graphs as a representation of relations between discrete objects
- [Orientation (graph theory)](https://en.wikipedia.org/wiki/Orientation_(graph_theory)) – Assigning directions to the edges of an undirected graph
- [Preorder](https://en.wikipedia.org/wiki/Preorder) – Reflexive and transitive binary relation
- [Topological sorting](https://en.wikipedia.org/wiki/Topological_sorting) – Node ordering for directed acyclic graphs
- [Transpose graph](https://en.wikipedia.org/wiki/Transpose_graph) – Directed graph with reversed edges
- [Vertical constraint graph](https://en.wikipedia.org/wiki/Vertical_constraint_graph)
- [Zero-weight cycle problem](https://en.wikipedia.org/wiki/Zero-weight_cycle_problem)

## Notes

1.  <span id="cite_note-1">[↑](#cite_ref-1) [Bang-Jensen & Gutin (2000)](#CITEREFBang-JensenGutin2000). [Bang-Jensen & Gutin (2018)](#CITEREFBang-JensenGutin2018), Chapter 1.[Diestel (2005)](#CITEREFDiestel2005), Section 1.10. [Bondy & Murty (1976)](#CITEREFBondyMurty1976), Section 10.</span>
2.  <span id="cite_note-Chartrand-2">[1](#cite_ref-Chartrand_2-0) [2](#cite_ref-Chartrand_2-1) [3](#cite_ref-Chartrand_2-2) Chartrand, Gary (1977). [*Introductory Graph Theory*](https://books.google.com/books?id=rYuToT7vHbMC&q=Introductory%20Graph%20Theory&pg=PP1). Courier Corporation. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [9780486247755](https://en.wikipedia.org/wiki/Special:BookSources/9780486247755). [Archived](https://web.archive.org/web/20230204155556/https://books.google.com/books?id=rYuToT7vHbMC&q=Introductory%20Graph%20Theory&pg=PP1) from the original on 2023-02-04. Retrieved 2020-10-02.</span>
3.  <span id="cite_note-3">[↑](#cite_ref-3) [Bang-Jensen & Gutin (2018)](#CITEREFBang-JensenGutin2018), Chapter 7 by Yeo.</span>
4.  <span id="cite_note-Bang-Jensen_2018-4">[1](#cite_ref-Bang-Jensen_2018_4-0) [2](#cite_ref-Bang-Jensen_2018_4-1) [Bang-Jensen & Gutin (2018)](#CITEREFBang-JensenGutin2018), Chapter 2 by Bang-Jensen and Havet.</span>
5.  <span id="cite_note-5">[↑](#cite_ref-5) [Bang-Jensen & Gutin (2018)](#CITEREFBang-JensenGutin2018), Chapter 8 by Galeana-Sanchez and Hernandez-Cruz.</span>
6.  <span id="cite_note-6">[↑](#cite_ref-6) [Diestel (2005)](#CITEREFDiestel2005), Section 1.10.</span>
7.  <span id="cite_note-7">[↑](#cite_ref-7) [Bang-Jensen & Gutin (2018)](#CITEREFBang-JensenGutin2018), Chapter 3 by Gutin.</span>
8.  <span id="cite_note-8">[↑](#cite_ref-8) Satyanarayana, Bhavanari; Prasad, Kuncham Syam, *Discrete Mathematics and Graph Theory*, PHI Learning Pvt. Ltd., p. 460, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-81-203-3842-5](https://en.wikipedia.org/wiki/Special:BookSources/978-81-203-3842-5); Brualdi, Richard A. (2006), [*Combinatorial Matrix Classes*](https://archive.org/details/combinatorialmat0000brua/page/51), Encyclopedia of Mathematics and Its Applications, vol. 108, Cambridge University Press, p. [51](https://archive.org/details/combinatorialmat0000brua/page/51), [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-521-86565-4](https://en.wikipedia.org/wiki/Special:BookSources/978-0-521-86565-4).</span>
9.  <span id="cite_note-9">[↑](#cite_ref-9) [Bang-Jensen & Gutin (2000)](#CITEREFBang-JensenGutin2000) p. 19 in the 2007 edition; p. 20 in the 2nd edition (2009).</span>

## References

- Bang-Jensen, Jørgen; Gutin, Gregory (2000), [*Digraphs: Theory, Algorithms and Applications*](http://www.cs.rhul.ac.uk/books/dbook/), [Springer](https://en.wikipedia.org/wiki/Springer_Science+Business_Media), [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [1-85233-268-9](https://en.wikipedia.org/wiki/Special:BookSources/1-85233-268-9)(the corrected 1st edition of 2007 is now freely available on the authors' site; the 2nd edition appeared in 2009 [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [1-84800-997-6](https://en.wikipedia.org/wiki/Special:BookSources/1-84800-997-6)).
- Bang-Jensen, Jørgen; Gutin, Gregory (2018), *Classes of Directed Graphs*, [Springer](https://en.wikipedia.org/wiki/Springer_International_Publishing_AG), [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-3319718408](https://en.wikipedia.org/wiki/Special:BookSources/978-3319718408).
- [Bondy, John Adrian](https://en.wikipedia.org/wiki/John_Adrian_Bondy); [Murty, U. S. R.](https://en.wikipedia.org/wiki/U._S._R._Murty) (1976), [*Graph Theory with Applications*](https://archive.org/details/graphtheorywitha0000bond), North-Holland, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-444-19451-7](https://en.wikipedia.org/wiki/Special:BookSources/0-444-19451-7).
- [Diestel, Reinhard](https://en.wikipedia.org/wiki/Reinhard_Diestel) (2005), [*Graph Theory*](http://www.math.uni-hamburg.de/home/diestel/books/graph.theory/) (3rd ed.), [Springer](https://en.wikipedia.org/wiki/Springer_Science+Business_Media), [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [3-540-26182-6](https://en.wikipedia.org/wiki/Special:BookSources/3-540-26182-6) (the electronic 3rd edition is freely available on author's site).
- [Harary, Frank](https://en.wikipedia.org/wiki/Frank_Harary); Norman, Robert Z.; Cartwright, Dorwin (1965), *Structural Models: An Introduction to the Theory of Directed Graphs*, New York: Wiley.
- [Number of directed graphs (or directed graphs) with n nodes](https://oeis.org/A000273) from [On-Line Encyclopedia of Integer Sequences](https://en.wikipedia.org/wiki/On-Line_Encyclopedia_of_Integer_Sequences)

## External links
