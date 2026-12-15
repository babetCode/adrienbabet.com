---
title: "Dependency graph"
source: https://en.wikipedia.org/wiki/Dependency_graph
revision: 1384855970
permalink: https://en.wikipedia.org/w/index.php?oldid=1384855970
last_modified: 2026-11-10T11:50:17Z
license: CC BY-SA 4.0 (Wikipedia contributors)
---

In [mathematics](https://en.wikipedia.org/wiki/Mathematics), [computer science](https://en.wikipedia.org/wiki/Computer_science) and [digital electronics](https://en.wikipedia.org/wiki/Digital_electronics), a **dependency graph** is a [directed graph](Directed_graph.md) representing dependencies of several objects towards each other. It is possible to derive an evaluation order or the absence of an evaluation order that respects the given dependencies from the dependency graph.

## Definition

![A depends on B and C ; B depends on D](https://thumb.wikimedia.org/wikipedia/commons/thumb/a/ad/Dependencygraph.png/250px-Dependencygraph.png)

Given a set of objects $S$ and a [transitive relation](https://en.wikipedia.org/wiki/Transitive_relation) $R \subseteq S \times S$ with $(a,b) \in R$ modeling a dependency "*a* depends on *b*" ("*a* needs *b* evaluated first"), the dependency graph is a graph $G = (S, T)$ with $T \subseteq R$ the [transitive reduction](https://en.wikipedia.org/wiki/Transitive_reduction) of *R*.

For example, assume a simple calculator. This calculator supports assignment of constant values to variables and assigning the sum of exactly two variables to a third variable. Given several equations like "*A* = *B*+*C*; *B* = 5+*D*; *C*=4; *D*=2;", then $S=\{A,B,C,D\}$ and $R=\{(A,B),(A,C),(B,D),(A,D)\}$. You can derive this relation directly: *A* depends on *B* and *C*, because you can add two variables [if and only if](https://en.wikipedia.org/wiki/If_and_only_if) you know the values of both variables. Thus, *B* must be calculated before *A* can be calculated. Since *B* depends on *D* to be calculated, *A* must also depend on *D* to be calculated before it (hence the transitive property stated above). On the other hand, the values of *C* and *D* are known immediately, because they are number literals.

## Recognizing impossible evaluations

In a dependency graph, cycles of dependencies (also called **circular dependencies**) lead to a situation in which no valid evaluation order exists, because none of the objects in the cycle may be evaluated first. If a dependency graph does not have any circular dependencies, it forms a [directed acyclic graph](Directed_acyclic_graph.md), and an evaluation order may be found by [topological sorting](https://en.wikipedia.org/wiki/Topological_sorting). Most topological sorting algorithms are also capable of detecting cycles in their inputs; however, it may be desirable to perform [cycle detection](https://en.wikipedia.org/wiki/Cycle_detection_(graph_theory)) separately from topological sorting in order to provide appropriate handling for the detected cycles.

Assume the simple calculator from before. The equation system "*A*=*B*; *B*=*D*+*C*; *C*=*D*+*A*; *D*=12;" contains a [circular dependency](https://en.wikipedia.org/wiki/Circular_dependency) formed by *A*, *B* and *C*, as *B* must be evaluated before *A*, *C* must be evaluated before *B*, and *A* must be evaluated before *C*.

## Deriving an evaluation order

A **correct evaluation order** is a numbering $n : S \rightarrow \mathbb{N}$ of the objects that form the nodes of the dependency graph so that the following equation holds: $n(a) < n(b) \Rightarrow (a, b) \notin R$ with $a, b \in S$. This means, if the numbering orders two elements $a$ and $b$ so that $a$ will be evaluated before $b$, then $a$ must not depend on $b$.

There can be more than one correct evaluation order. In fact, a correct numbering is a [topological order](https://en.wikipedia.org/wiki/Topological_sorting), and any topological order is a correct numbering. Thus, any algorithm that derives a correct topological order derives a correct evaluation order.

Assume the simple calculator from above once more. Given the equation system "*A* = *B*+*C*; *B* = 5+*D*; *C*=4; *D*=2;", a correct evaluation order would be (*D*, *C*, *B*, *A*). However, (*C*, *D*, *B*, *A*) is a correct evaluation order as well.

## Monoid structure

An acyclic dependency graph corresponds to a trace of a [trace monoid](https://en.wikipedia.org/wiki/Trace_monoid) as follows:[\[1\]](#cite_note-IntroToTraceTheory-1)<sup>: 12 </sup>

- A function $\phi : S \to \Sigma$ labels each vertex with a symbol from the alphabet $\Sigma$
- There is an edge $a \to b$ or $b \to a$ if and only if $(\phi(a),\phi(b))$ is in the [dependency relation](https://en.wikipedia.org/wiki/Dependency_relation) $D$.
- Two graphs are considered to be equal if their labels and edges correspond.

Then the string consisting of the vertex labels ordered by a correct evaluation order corresponds to a string of a trace.

The [monoidal](https://en.wikipedia.org/wiki/Monoid) operation $(S_{12},R_{12})=(S_1,R_1)\bullet (S_2,R_2)$ takes the [disjoint union](https://en.wikipedia.org/wiki/Disjoint_union) $S_{12}=S_1 \sqcup S_2$ of two graphs' vertex sets, preserves the existing edges in each graph, and draws new edges from the first to the second where the dependency relation allows,[\[1\]](#cite_note-IntroToTraceTheory-1)<sup>: 14 </sup>

$R_{12} = R_1 \sqcup R_2 \sqcup \{(a,b)\mid a\in S_1 \land b\in S_2 \land (\phi(a),\phi(b))\in D\}$

The identity is the empty graph.

## Examples

Dependency graphs are used in:

- Automated software [installers](https://en.wikipedia.org/wiki/Installer): They walk the graph looking for [software packages](https://en.wikipedia.org/wiki/Software_package_(installation)) that are required but not yet installed. The dependency is given by the [coupling](https://en.wikipedia.org/wiki/Coupling_(computer_science)) of the packages.
- Software build scripts such as [Unix](https://en.wikipedia.org/wiki/Unix) [Make](https://en.wikipedia.org/wiki/Make_(software)), [Node](https://en.wikipedia.org/wiki/Node.js) npm install, php composer, [Twitter](https://en.wikipedia.org/wiki/Twitter) bower install, or [Apache Ant](https://en.wikipedia.org/wiki/Apache_Ant). They need to know what files have changed so only the correct files need to be recompiled.
- In [compiler](https://en.wikipedia.org/wiki/Compiler) technology and [formal language](https://en.wikipedia.org/wiki/Formal_language) implementation:
  - [Instruction scheduling](https://en.wikipedia.org/wiki/Instruction_scheduling): Dependency graphs are computed for the operands of [assembly](https://en.wikipedia.org/wiki/Assembly_code) or intermediate instructions and used to determine an optimal order for the instructions.
  - [Dead code elimination](https://en.wikipedia.org/wiki/Dead_code_elimination): If no side effected operation depends on a variable, this variable is considered dead and can be removed.
- Dynamic graph analytics: GraphBolt[\[2\]](#cite_note-2) and KickStarter[\[3\]](#cite_note-3) capture value dependencies for [incremental computing](https://en.wikipedia.org/wiki/Incremental_computing) when graph structure changes.
- [Spreadsheet](https://en.wikipedia.org/wiki/Spreadsheet) calculators. They need to derive a correct calculation order similar to that one in the example used in this article.
- Web Forms standards such as [XForms](https://en.wikipedia.org/wiki/XForms) to know what visual elements to update if data in the model changes.
- Dependency graphs are used in alarm correlation approaches for tracing the impact or propagation of network attacks through the network. This approach exploits the spatio-temporal attributes of alarms and the dependencies between network devices, which are modeled as a network dependency graph. Given that false alarms generated by an intrusion detection system (IDS), for example, may produce incorrect dependency relationships, entropy-based measures can be applied to mitigate the uncertainty introduced by false alarms in the identification of attack impact or propagation paths.[\[4\]](#cite_note-dlainfering-4)
- Video games, especially [puzzle](https://en.wikipedia.org/wiki/Puzzle_video_game) and [adventure video games](https://en.wikipedia.org/wiki/Adventure_game), which are frequently designed as a graph of dependent relationships between in-game actions.[\[5\]](#cite_note-5)

Dependency graphs are one aspect of:

- [Manufacturing plant types](https://en.wikipedia.org/wiki/Theory_of_Constraints#Plant_types): Raw materials are processed into products via several dependent stages.
- [Job shop scheduling](https://en.wikipedia.org/wiki/Job_Shop_Scheduling): A collection of related theoretical problems in computer science.

## See also

- [Call graph](https://en.wikipedia.org/wiki/Call_graph) – Representation of subroutine calls in a computer program
- [Precedence graph](https://en.wikipedia.org/wiki/Precedence_graph) – Graph of database transactions recording precedence and conflicts
- [Topological sort](https://en.wikipedia.org/wiki/Topological_sort) – Node ordering for directed acyclic graphsPages displaying short descriptions of redirect targets
- [Data dependency](https://en.wikipedia.org/wiki/Data_dependency) – Programming situation where an instruction refers to a prior instruction's data

## References

1.  <span id="cite_note-IntroToTraceTheory-1">[1](#cite_ref-IntroToTraceTheory_1-0) [2](#cite_ref-IntroToTraceTheory_1-1) Mazurkiewicz, Antoni (1995). ["Introduction to Trace Theory"](http://www.cas.mcmaster.ca/~cas724/2007/paper2.pdf) (PDF). In Rozenberg, G.; Diekert, V. (eds.). *The Book of Traces*. Singapore: World Scientific. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [981-02-2058-8](https://en.wikipedia.org/wiki/Special:BookSources/981-02-2058-8). Retrieved 18 April 2021.</span>
2.  <span id="cite_note-2">[↑](#cite_ref-2) Mugilan Mariappan; Keval Vora (2019). "GraphBolt: Dependency-Driven Synchronous Processing of Streaming Graphs". *In European Conference on Computer Systems (EuroSys'19)*. pp. 25:1–25:16. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1145/3302424.3303974](https://doi.org/10.1145%2F3302424.3303974).</span>
3.  <span id="cite_note-3">[↑](#cite_ref-3) Keval Vora; Rajiv Gupta; Guoqing Xu (2017). "KickStarter: Fast and Accurate Computations on Streaming Graphs via Trimmed Approximations". *In International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS'17)*. pp. 237–251. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1145/3093337.3037748](https://doi.org/10.1145%2F3093337.3037748).</span>
4.  <span id="cite_note-dlainfering-4">[↑](#cite_ref-dlainfering_4-0) Amaral, Alexandre; Zarpelão, Bruno; Mendes, Leonardo; Rodrigues, Joel; Proença Jr., Mario (November 2012). ["Inference of network anomaly propagation using spatio-temporal correlation"](https://www.sciencedirect.com/science/article/pii/S1084804512001555). *Journal of Network and Computer Applications*. Elsevier. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1016/j.jnca.2012.07.003](https://doi.org/10.1016%2Fj.jnca.2012.07.003). Retrieved 20 August 2026.</span>
5.  <span id="cite_note-5">[↑](#cite_ref-5) Gilbert, Ron. ["Puzzle Dependency Charts"](https://grumpygamer.com/puzzle_dependency_charts). *Grumpy Gamer*. Retrieved 11 January 2020.</span>

## Further reading

- Balmas, Francoise (2001) *[Displaying dependence graphs: a hierarchical approach](http://www.ai.univ-paris8.fr/~fb/version-ps/pdep.ps) [Archived](https://web.archive.org/web/20120211074416/http://www.ai.univ-paris8.fr/~fb/version-ps/pdep.ps) 2012-02-11 at the [Wayback Machine](https://en.wikipedia.org/wiki/Wayback_Machine),* [](https://doi.ieeecomputersociety.org/10.1109/WCRE.2001.957830) wcre, p. 261, Eighth Working Conference on Reverse Engineering (WCRE'01)
