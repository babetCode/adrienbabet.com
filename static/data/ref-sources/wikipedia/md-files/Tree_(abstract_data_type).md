---
title: "Tree (abstract data type)"
source: https://en.wikipedia.org/wiki/Tree_(abstract_data_type)
revision: 1317276420
permalink: https://en.wikipedia.org/w/index.php?oldid=1317276420
last_modified: 2025-10-17T08:38:22Z
license: CC BY-SA 4.0 (Wikipedia contributors)
---

![This unsorted tree has non-unique values (e.g., the value 2 existing in different nodes, not in a single node only) and is non-binary (while there are only up to two children nodes per parent node in a binary tree). The root node at the top (with the value 2 here), has no parent as it is the highest in the tree hierarchy.](https://thumb.wikimedia.org/wikipedia/commons/thumb/5/5f/Tree_%28computer_science%29.svg/250px-Tree_%28computer_science%29.svg.png)

In [computer science](https://en.wikipedia.org/wiki/Computer_science), a **tree** is a widely used [abstract data type](https://en.wikipedia.org/wiki/Abstract_data_type) that represents a hierarchical [tree structure](https://en.wikipedia.org/wiki/Tree_structure) with a set of connected [nodes](https://en.wikipedia.org/wiki/Node_(computer_science)). Each node in the tree can be connected to many children (depending on the type of tree), but must be connected to exactly one parent,[\[1\]](#cite_note-Subero_2020_p.-1)[\[2\]](#cite_note-2) except for the *root* node, which has no parent (i.e., the root node as the top-most node in the tree hierarchy). These constraints mean there are no cycles or "loops" (no node can be its own ancestor), and also that each child can be treated like the root node of its own subtree, making [recursion](https://en.wikipedia.org/wiki/Recursion) a useful technique for [tree traversal](https://en.wikipedia.org/wiki/Tree_traversal). In contrast to [linear data structures](https://en.wikipedia.org/wiki/Linear_data_structure), many trees cannot be represented by relationships between neighboring nodes (parent and children nodes of a node under consideration, if they exist) in a single straight line (called edge or link between two adjacent nodes).

[Binary trees](https://en.wikipedia.org/wiki/Binary_tree) are a commonly used type, which constrain the number of children for each parent to at most two. When the order of the children is specified, this data structure corresponds to an [ordered tree](https://en.wikipedia.org/wiki/Ordered_tree) in [graph theory](https://en.wikipedia.org/wiki/Graph_theory). A value or pointer to other data may be associated with every node in the tree, or sometimes only with the *leaf nodes*, which have no children nodes.

The [abstract data type](https://en.wikipedia.org/wiki/Abstract_data_type) (ADT) can be represented in a number of ways, including a list of parents with pointers to children, a list of children with pointers to parents, or a list of nodes and a separate list of parent-child relations (a specific type of [adjacency list](https://en.wikipedia.org/wiki/Adjacency_list)). Representations might also be more complicated, for example using [indexes](https://en.wikipedia.org/wiki/Database_index) or ancestor lists for performance.

Trees as used in computing are similar to but can be different from mathematical constructs of [trees in graph theory](https://en.wikipedia.org/wiki/Tree_(graph_theory)), [trees in set theory](https://en.wikipedia.org/wiki/Tree_(set_theory)), and [trees in descriptive set theory](https://en.wikipedia.org/wiki/Tree_(descriptive_set_theory)).

## Terminology

A [node](https://en.wikipedia.org/wiki/Node_(computer_science)) is a structure which may contain data and connections to other nodes, sometimes called **edges** or **links**. Each node in a tree has zero or more **child nodes**, which are below it in the tree (by convention, trees are drawn with *descendants* going downwards). A node that has a child is called the child's **parent node** (or [superior](https://en.wikipedia.org/wiki/Superior_(hierarchy))). All nodes have exactly one parent, except the topmost **root node**, which has none. A node might have many **ancestor nodes**, such as the parent's parent. Child nodes with the same parent are **sibling nodes**. Typically siblings have an order, with the first one conventionally drawn on the left. Some definitions allow a tree to have no nodes at all, in which case it is called *empty*.

<span id="Internal_nodes"></span>An **internal node** (also known as an **inner node**, **inode** for short, or **branch node**) is any node of a tree that has child nodes. Similarly, an **external node** (also known as an **outer node**, **leaf node**, or **terminal node**) is any node that does not have child nodes.

The **height** of a node is the length of the longest downward path to a leaf from that node. The height of the root is the height of the tree. The **depth** of a node is the length of the path to its root (i.e., its *root path*). Thus the root node has depth zero, leaf nodes have height zero, and a tree with only a single node (hence both a root and leaf) has depth and height zero. Conventionally, an empty tree (tree with no nodes, if such are allowed) has height −1.

Each non-root node can be treated as the root node of its own **subtree**, which includes that node and all its descendants.[\[a\]](#cite_note-3)[\[3\]](#cite_note-4)

Other terms used with trees:

<span class="dfn">Neighbor</span>  
Parent or child.

<span class="dfn">Ancestor</span>  
A node reachable by repeated proceeding from child to parent.

<span class="dfn">Descendant</span>  
A node reachable by repeated proceeding from parent to child. Also known as *subchild*.

<span class="dfn">Degree</span>  
For a given node, its number of children. A leaf, by definition, has degree zero.

<span class="dfn">Degree of tree</span>  
The degree of a tree is the maximum degree of a node in the tree.

<span class="dfn">Distance</span>  
The number of edges along the shortest path between two nodes.

<span class="dfn">Level</span>  
The level of a node is the number of edges along the unique path between it and the root node.[\[4\]](#cite_note-5) This is the same as depth.

<span class="dfn">Width</span>  
The number of nodes in a level.

<span class="dfn">Breadth</span>  
The number of leaves.

<span class="dfn">Complete tree</span>  
A tree with every level filled, except the last.

<span class="dfn">Forest</span>  
A set of one or more disjoint trees.

<span class="dfn">Ordered tree</span>  
A rooted tree in which an ordering is specified for the children of each vertex.

<span class="dfn">Size of a tree</span>  
Number of nodes in the tree.

## Common operations

- Enumerating all the items
- Enumerating a section of a tree
- Searching for an item
- Adding a new item at a certain position on the tree
- Deleting an item
- [Pruning](https://en.wikipedia.org/wiki/Pruning_(algorithm)): Removing a whole section of a tree
- [Grafting](https://en.wikipedia.org/wiki/Grafting_(algorithm)?action=edit&redlink=1): Adding a whole section to a tree
- Finding the root for any node
- Finding the [lowest common ancestor](https://en.wikipedia.org/wiki/Lowest_common_ancestor) of two nodes

### Traversal and search methods

Stepping through the items of a tree, by means of the connections between parents and children, is called **walking the tree**, and the action is a *walk* of the tree. Often, an operation might be performed when a pointer arrives at a particular node. A walk in which each parent node is traversed before its children is called a **pre-order** walk; a walk in which the children are traversed before their respective parents are traversed is called a **post-order** walk; a walk in which a node's left subtree, then the node itself, and finally its right subtree are traversed is called an **in-order** traversal. (This last scenario, referring to exactly two subtrees, a left subtree and a right subtree, assumes specifically a [binary tree](https://en.wikipedia.org/wiki/Binary_tree).) A **level-order** walk effectively performs a [breadth-first search](https://en.wikipedia.org/wiki/Breadth-first_search) over the entirety of a tree; nodes are traversed level by level, where the root node is visited first, followed by its direct child nodes and their siblings, followed by its grandchild nodes and their siblings, etc., until all nodes in the tree have been traversed.

## Representations

There are many different ways to represent trees. In working memory, nodes are typically [dynamically allocated](https://en.wikipedia.org/wiki/Dynamic_memory_allocation) records with pointers to their children, their parents, or both, as well as any associated data. If of a fixed size, the nodes might be stored in a list. Nodes and relationships between nodes might be stored in a separate special type of [adjacency list](https://en.wikipedia.org/wiki/Adjacency_list). In [relational databases](https://en.wikipedia.org/wiki/Relational_database), nodes are typically represented as table rows, with indexed row IDs facilitating pointers between parents and children.

Nodes can also be stored as items in an [array](https://en.wikipedia.org/wiki/Array_data_structure), with relationships between them determined by their positions in the array (as in a [binary heap](https://en.wikipedia.org/wiki/Binary_heap)).

A [binary tree](https://en.wikipedia.org/wiki/Binary_tree) can be implemented as a list of lists: the head of a list (the value of the first term) is the left child (subtree), while the tail (the list of second and subsequent terms) is the right child (subtree). This can be modified to allow values as well, as in Lisp [S-expressions](https://en.wikipedia.org/wiki/S-expression), where the head (value of first term) is the value of the node, the head of the tail (value of second term) is the left child, and the tail of the tail (list of third and subsequent terms) is the right child.

Ordered trees can be naturally encoded by finite sequences, for example with natural numbers.[\[5\]](#cite_note-Afanasiev2005-6)

## Examples of trees and non-trees

[![](https://thumb.wikimedia.org/wikipedia/commons/thumb/7/78/Directed_graph%2C_disjoint.svg/250px-Directed_graph%2C_disjoint.svg.png?utm_source=en.wikipedia.org&utm_campaign=parser&utm_content=thumbnail)](https://en.wikipedia.org/wiki/File:Directed_graph,_disjoint.svg)Not a tree: two non-[connected](https://en.wikipedia.org/wiki/Connectivity_(graph_theory)#Definitions_of_components,_cuts_and_connectivity) parts, A→B and C→D→E. There is more than one root.[![](https://thumb.wikimedia.org/wikipedia/commons/thumb/a/a3/Directed_graph_with_branching_SVG.svg/120px-Directed_graph_with_branching_SVG.svg.png?utm_source=en.wikipedia.org&utm_campaign=parser&utm_content=thumbnail)](https://en.wikipedia.org/wiki/File:Directed_graph_with_branching_SVG.svg)Not a tree: undirected cycle 1-2-4-3. 4 has more than one parent (inbound edge).[![](https://thumb.wikimedia.org/wikipedia/commons/thumb/1/1c/Directed_graph%2C_cyclic.svg/250px-Directed_graph%2C_cyclic.svg.png?utm_source=en.wikipedia.org&utm_campaign=parser&utm_content=thumbnail)](https://en.wikipedia.org/wiki/File:Directed_graph,_cyclic.svg)Not a tree: cycle B→C→E→D→B. B has more than one parent (inbound edge).[![](https://thumb.wikimedia.org/wikipedia/commons/thumb/e/e2/Graph_single_node.svg/120px-Graph_single_node.svg.png?utm_source=en.wikipedia.org&utm_campaign=parser&utm_content=thumbnail)](https://en.wikipedia.org/wiki/File:Graph_single_node.svg)Not a tree: cycle A→A. A is the root but it also has a parent.[![](https://thumb.wikimedia.org/wikipedia/commons/thumb/d/d7/Directed_Graph_Edge.svg/250px-Directed_Graph_Edge.svg.png?utm_source=en.wikipedia.org&utm_campaign=parser&utm_content=thumbnail)](https://en.wikipedia.org/wiki/File:Directed_Graph_Edge.svg)Each linear list is trivially a tree.

## Type theory

As an [abstract data type](https://en.wikipedia.org/wiki/Abstract_data_type), the abstract tree type T with values of some type E is defined, using the abstract forest type F (list of trees), by the functions:

value: T → E

children: T → F

nil: () → F

node: E × F → T

with the axioms:

value(node(e, f)) = e

children(node(e, f)) = f

In terms of [type theory](https://en.wikipedia.org/wiki/Type_theory), a tree is an [inductive type](https://en.wikipedia.org/wiki/Recursive_data_type) defined by the constructors nil (empty forest) and node (tree with root node with given value and children).

## Mathematical terminology

Viewed as a whole, a tree data structure is an [ordered tree](https://en.wikipedia.org/wiki/Ordered_tree), generally with values attached to each node. Concretely, it is (if required to be non-empty):

- A [rooted tree](https://en.wikipedia.org/wiki/Rooted_tree) with the "away from root" direction (a more narrow term is an "[arborescence](https://en.wikipedia.org/wiki/Arborescence_(graph_theory))"), meaning:
  - A [directed graph](Directed_graph.md),
  - whose underlying [undirected graph](https://en.wikipedia.org/wiki/Undirected_graph) is a [tree](https://en.wikipedia.org/wiki/Tree_(graph_theory)) (any two vertices are connected by exactly one simple path),[\[6\]](#cite_note-7)
  - with a distinguished root (one vertex is designated as the root),
  - which determines the direction on the edges (arrows point away from the root; given an edge, the node that the edge points from is called the *parent* and the node that the edge points to is called the *child*), together with:
- an ordering on the child nodes of a given node, and
- a value (of some data type) at each node.

Often trees have a fixed (more properly, bounded) [branching factor](https://en.wikipedia.org/wiki/Branching_factor) ([outdegree](https://en.wikipedia.org/wiki/Outdegree)), particularly always having two child nodes (possibly empty, hence *at most* two *non-empty* child nodes), hence a "binary tree".

Allowing empty trees makes some definitions simpler, some more complicated: a rooted tree must be non-empty, hence if empty trees are allowed the above definition instead becomes "an empty tree or a rooted tree such that ...". On the other hand, empty trees simplify defining fixed branching factor: with empty trees allowed, a binary tree is a tree such that every node has exactly two children, each of which is a tree (possibly empty).

## Applications

Trees are commonly used to represent or manipulate [hierarchical](https://en.wikipedia.org/wiki/Hierarchical) data in applications such as:

- [File systems](https://en.wikipedia.org/wiki/File_systems) for:
  - [Directory structure](https://en.wikipedia.org/wiki/Directory_structure) used to organize subdirectories and files ([symbolic links](https://en.wikipedia.org/wiki/Symbolic_link) create non-tree graphs, as do multiple [hard links](https://en.wikipedia.org/wiki/Hard_link) to the same file or directory)
  - The mechanism used to allocate and link blocks of data on the storage device
- [Class hierarchy](https://en.wikipedia.org/wiki/Class_hierarchy) or "inheritance tree" showing the relationships among [classes](https://en.wikipedia.org/wiki/Class_(programming)) in [object-oriented programming](https://en.wikipedia.org/wiki/Object-oriented_programming); [multiple inheritance](https://en.wikipedia.org/wiki/Multiple_inheritance) produces non-tree graphs
- [Abstract syntax trees](https://en.wikipedia.org/wiki/Abstract_syntax_tree) for computer languages
- [Natural language processing](https://en.wikipedia.org/wiki/Natural_language_processing):
  - [Parse trees](https://en.wikipedia.org/wiki/Parse_tree)
  - Modeling utterances in a [generative grammar](https://en.wikipedia.org/wiki/Generative_grammar)
  - [Dialogue tree](https://en.wikipedia.org/wiki/Dialogue_tree) for generating conversations
- [Document Object Models](https://en.wikipedia.org/wiki/Document_Object_Model) ("DOM tree") of [XML](https://en.wikipedia.org/wiki/XML) and [HTML](https://en.wikipedia.org/wiki/HTML) documents
- [Search trees](https://en.wikipedia.org/wiki/Search_tree) store data in a way that makes an efficient [search algorithm](https://en.wikipedia.org/wiki/Search_algorithm) possible via [tree traversal](https://en.wikipedia.org/wiki/Tree_traversal)
  - A [binary search tree](https://en.wikipedia.org/wiki/Binary_search_tree) is a type of [binary tree](https://en.wikipedia.org/wiki/Binary_tree)
- Representing [sorted lists](https://en.wikipedia.org/wiki/Sorting_algorithm) of data
- [Computer-generated imagery](https://en.wikipedia.org/wiki/Computer-generated_imagery):
  - [Space partitioning](https://en.wikipedia.org/wiki/Space_partitioning#Data_structures), including [binary space partitioning](https://en.wikipedia.org/wiki/Binary_space_partitioning)
  - [Digital compositing](https://en.wikipedia.org/wiki/Digital_compositing)
- Storing [Barnes–Hut](https://en.wikipedia.org/wiki/Barnes–Hut_simulation) trees used to simulate galaxies
- Implementing [heaps](https://en.wikipedia.org/wiki/Heap_(data_structure))
- [Nested set collections](https://en.wikipedia.org/wiki/Nested_set_collection)
- [Hierarchical taxonomies](https://en.wikipedia.org/wiki/Taxonomy_(general)#Applications) such as the [Dewey Decimal Classification](https://en.wikipedia.org/wiki/Dewey_Decimal_Classification) with sections of increasing specificity.
- [Hierarchical temporal memory](https://en.wikipedia.org/wiki/Hierarchical_temporal_memory)
- [Genetic programming](https://en.wikipedia.org/wiki/Genetic_programming)
- [Hierarchical clustering](https://en.wikipedia.org/wiki/Hierarchical_clustering)

Trees can be used to represent and manipulate various mathematical structures, such as:

- Paths through an arbitrary [node-and-edge graph](https://en.wikipedia.org/wiki/Graph_(discrete_mathematics)) (including [multigraphs](https://en.wikipedia.org/wiki/Multigraph)), by making multiple nodes in the tree for each graph node used in multiple paths
- Any [mathematical hierarchy](https://en.wikipedia.org/wiki/Hierarchy_(mathematics))

Tree structures are often used for mapping the relationships between things, such as:

- Components and subcomponents which can be visualized in an [exploded-view drawing](https://en.wikipedia.org/wiki/Exploded-view_drawing)
- [Subroutine calls](https://en.wikipedia.org/wiki/Subroutine_call) used to identify which subroutines in a program call other subroutines non recursively
- Inheritance of DNA among species by [evolution](https://en.wikipedia.org/wiki/Evolution), of source code by software projects (e.g. [Linux distribution timeline](https://en.wikipedia.org/wiki/File:Linux_Distribution_Timeline_Dec._2020.svg)), of designs in various types of cars, etc.
- The contents of hierarchical [namespaces](https://en.wikipedia.org/wiki/Namespace)

[JSON](https://en.wikipedia.org/wiki/JSON) and [YAML](https://en.wikipedia.org/wiki/YAML) documents can be thought of as trees, but are typically represented by nested [lists](https://en.wikipedia.org/wiki/List_(abstract_data_type)) and [dictionaries](https://en.wikipedia.org/wiki/Associative_array).

## See also

- [Distributed tree search](https://en.wikipedia.org/wiki/Distributed_tree_search)
- [Category:Trees (data structures)](https://en.wikipedia.org/wiki/Category:Trees_(data_structures)) (catalogs types of computational trees)

## Notes

1.  <span id="cite_note-3">[↑](#cite_ref-3) This is different from the formal definition of subtree used in graph theory, which is a subgraph that forms a tree – it need not include all descendants. For example, the root node by itself is a subtree in the graph theory sense, but not in the data structure sense (unless there are no descendants).</span>

## References

1.  <span id="cite_note-Subero_2020_p.-1">[↑](#cite_ref-Subero_2020_p._1-0) Subero, Armstrong (2020). "3. Tree Data Structure". *Codeless Data Structures and Algorithms*. Berkeley, CA: Apress. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1007/978-1-4842-5725-8](https://doi.org/10.1007%2F978-1-4842-5725-8). [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-1-4842-5724-1](https://en.wikipedia.org/wiki/Special:BookSources/978-1-4842-5724-1). “A parent can have multiple child nodes. ... However, a child node cannot have multiple parents. If a child node has multiple parents, then it is what we call a graph.”</span>
2.  <span id="cite_note-2">[↑](#cite_ref-2) ["Abstract Tree / Tree ADT \| Abstract Data Types \| ECE 250 \| University of Waterloo"](https://ece.uwaterloo.ca/~dwharder/aads/Abstract_data_types/Hierarchical_ordering/Tree/). *ece.uwaterloo.ca*. Retrieved 2024-12-13.</span>
3.  <span id="cite_note-4">[↑](#cite_ref-4) <span id="Reference-Mathworld-Subtree"></span>[Weisstein, Eric W.](https://en.wikipedia.org/wiki/Eric_W._Weisstein) ["Subtree"](https://mathworld.wolfram.com/Subtree.html). *[MathWorld](https://en.wikipedia.org/wiki/MathWorld)*.</span>
4.  <span id="cite_note-5">[↑](#cite_ref-5) Susanna S. Epp (Aug 2010). [*Discrete Mathematics with Applications*](https://dl.acm.org/doi/book/10.5555/1941983). Pacific Grove, CA: Brooks/Cole Publishing Co. p. 694. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-495-39132-6](https://en.wikipedia.org/wiki/Special:BookSources/978-0-495-39132-6).</span>
5.  <span id="cite_note-Afanasiev2005-6">[↑](#cite_ref-Afanasiev2005_6-0) L. Afanasiev; P. Blackburn; I. Dimitriou; B. Gaiffe; E. Goris; M. Marx; M. de Rijke (2005). ["PDL for ordered trees"](http://mashup2.science.uva.nl/marx/pub/recent/pdl-trees-final.pdf#page=3) (PDF). *Journal of Applied Non-Classical Logics*. **15** (2): 115–135. [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.3166/jancl.15.115-135](https://doi.org/10.3166%2Fjancl.15.115-135). [S2CID](https://en.wikipedia.org/wiki/S2CID_(identifier)) [1979330](https://api.semanticscholar.org/CorpusID:1979330).</span>
6.  <span id="cite_note-7">[↑](#cite_ref-7) Levin, Oscar (31 December 2018). [*Discrete Mathematics: An Open Introduction*](https://discrete.openmathbooks.org/dmoi3/sec_trees.html) (3rd ed.). Amazon Digital Services LLC - Kdp. p. 247. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-1792901690](https://en.wikipedia.org/wiki/Special:BookSources/978-1792901690).</span>

## Further reading

- [Donald Knuth](https://en.wikipedia.org/wiki/Donald_Knuth). *[The Art of Computer Programming](https://en.wikipedia.org/wiki/The_Art_of_Computer_Programming): Fundamental Algorithms*, Third Edition. Addison-Wesley, 1997. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-201-89683-4](https://en.wikipedia.org/wiki/Special:BookSources/0-201-89683-4) . Section 2.3: Trees, pp. 308–423.
- [Thomas H. Cormen](https://en.wikipedia.org/wiki/Thomas_H._Cormen), [Charles E. Leiserson](https://en.wikipedia.org/wiki/Charles_E._Leiserson), [Ronald L. Rivest](https://en.wikipedia.org/wiki/Ronald_L._Rivest), and [Clifford Stein](https://en.wikipedia.org/wiki/Clifford_Stein). *[Introduction to Algorithms](https://en.wikipedia.org/wiki/Introduction_to_Algorithms)*, Second Edition. MIT Press and McGraw-Hill, 2001. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-262-03293-7](https://en.wikipedia.org/wiki/Special:BookSources/0-262-03293-7). Section 10.4: Representing rooted trees, pp. 214–217. Chapters 12–14 (Binary Search Trees, Red–Black Trees, Augmenting Data Structures), pp. 253–320.

## External links

- [Description](https://xlinux.nist.gov/dads/HTML/tree.html) from the [Dictionary of Algorithms and Data Structures](https://en.wikipedia.org/wiki/Dictionary_of_Algorithms_and_Data_Structures?action=edit&redlink=1)
