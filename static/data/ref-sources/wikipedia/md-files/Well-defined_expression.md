---
title: "Well-defined expression"
source: https://en.wikipedia.org/wiki/Well-defined_expression
revision: 1388841978
permalink: https://en.wikipedia.org/w/index.php?oldid=1388841978
last_modified: 2026-11-30T11:40:19Z
license: CC BY-SA 4.0 (Wikipedia contributors)
---

In [mathematics](https://en.wikipedia.org/wiki/Mathematics), a **well-defined expression** or **unambiguous expression** is an [expression](https://en.wikipedia.org/wiki/Expression_(mathematics)) whose definition assigns it a unique interpretation or value. Otherwise, the expression is said to be *not well defined*, **[ill-defined](https://en.wikipedia.org/wiki/Ill-defined_expression)** or *ambiguous*.[\[1\]](#cite_note-MathWorld-1) A function is well defined if it gives the same result when the representation of the input is changed without changing the value of the input. For instance, if $f$ takes real numbers as input, and if $f(0.5)$ does not equal $f(1/2)$ then $f$ is not well defined (and thus not a function).[\[2\]](#cite_note-2) The term *well-defined* can also be used to indicate that a logical expression is unambiguous or uncontradictory.

A function that is not well defined is not the same as a function that is [undefined](https://en.wikipedia.org/wiki/Undefined_(mathematics)). For example, if $f(x)=\frac{1}{x}$, then even though $f(0)$ is undefined, this does not mean that the function is *not* well defined; rather, 0 is not in the [domain](https://en.wikipedia.org/wiki/Domain_of_a_function) of $f$.

## Example

Let $A_0,A_1$ be sets, let $A = A_0 \cup A_1$ and "define" $f: A \rightarrow \{0,1\}$ as $f(a)=0$ if $a \in A_0$ and $f(a)=1$ if $a \in A_1$.

Then $f$ is well defined if $A_0 \cap A_1 = \emptyset\!$. For example, if $A_0:=\{2,4\}$ and $A_1:=\{3,5\}$, then $f(a)$ would be well defined and equal to [$\operatorname{mod}(a,2)$](https://en.wikipedia.org/wiki/Modulo_operation).

However, if $A_0 \cap A_1 \neq \emptyset$, then $f$ would not be well defined because $f(a)$ is "ambiguous" for $a \in A_0 \cap A_1$. For example, if $A_0:=\{2\}$ and $A_1:=\{2\}$, then $f(2)$ would have to be both 0 and 1, which makes it ambiguous. As a result, the latter *$f$* is not well defined and thus not a function.

## <span id=".22Definition.22_as_anticipation_of_definition"></span>"Definition" as anticipation of definition

In order to avoid the quotation marks around "define" in the previous simple example, the "definition" of $f$ could be broken down into two logical steps:

1.  *The definition* of the [binary relation](https://en.wikipedia.org/wiki/Binary_relation). In the example:
    $f := \bigl\{(a,i) \mid i \in \{0,1\} \wedge a \in A_i \bigr\},$
    (which so far is nothing but a certain subset of the [Cartesian product](https://en.wikipedia.org/wiki/Cartesian_product) $A \times \{0,1\}$.)
2.  *The assertion*. The binary relation $f$ is a function; in the example:
    $f: A \rightarrow \{0,1\}.$

While the definition in step 1 is formulated with the freedom of any definition and is certainly effective (without the need to classify it as "well defined"), the assertion in step 2 has to be proven. That is, $f$ is a function [if and only if](https://en.wikipedia.org/wiki/If_and_only_if) $A_0 \cap A_1 = \emptyset$, in which case $f$ – as a function – is well defined.

On the other hand, if $A_0 \cap A_1 \neq \emptyset$, then for an $a \in A_0 \cap A_1$, we would have that $(a,0) \in f$ *and* $(a,1) \in f$, which makes the binary relation $f$ not *functional* (as defined in [Binary relation § Types of binary relations](https://en.wikipedia.org/wiki/Binary_relation#Types_of_binary_relations)) and thus not well defined as a function. Colloquially, the "function" $f$ is also called ambiguous at point $a$ (although there is *per definitionem* never an "ambiguous function"), and the original "definition" is pointless.

Despite these subtle logical problems, it is quite common to use the term definition (without apostrophes) for "definitions" of this kind, for three reasons:

1.  It provides a handy shorthand of the two-step approach.
2.  The relevant mathematical reasoning (i.e., step 2) is the same in both cases.
3.  In mathematical texts, the assertion is "up to 100%" true.

## Independence of representative

Questions regarding the well-definedness of a function often arise when the defining equation of a function refers not only to the arguments themselves, but also to elements of the arguments, serving as [representatives](https://en.wikipedia.org/wiki/Representative_(mathematics)). This is sometimes unavoidable when the arguments are [cosets](https://en.wikipedia.org/wiki/Coset) and when the equation refers to coset representatives. The result of a [function application](https://en.wikipedia.org/wiki/Function_application) must then not depend on the choice of representative.

### Functions with one argument

For example, consider the following function:

$\begin{matrix}
f : & \Z/8\Z         & \to     & \Z/4\Z\\
    & \overline{n}_8 & \mapsto & \overline{n}_4,
\end{matrix}$

where $n\in\Z, m\in \{4,8\}$ and $\Z/m\Z$ are the [integers modulo *m*](https://en.wikipedia.org/wiki/Modular_arithmetic) and $\overline{n}_m$ denotes the [congruence class](https://en.wikipedia.org/wiki/Modular_arithmetic#Congruence_classes) of *n* mod *m*.

N.B.: $\overline{n}_4$ is a reference to the element $n \in \overline{n}_8$, and $\overline{n}_8$ is the argument of *$f$*.

The function *$f$* is well defined, because:

$n \equiv n' \bmod 8 \; \Leftrightarrow \; 8 \text{ divides } (n-n') \Rightarrow \; 4 \text{ divides } (n-n') \; \Leftrightarrow \; n \equiv n' \bmod 4.$

As a counter example, the converse definition:

$\begin{matrix}
g : & \Z/4\Z         & \to     & \Z/8\Z\\
    & \overline{n}_4 & \mapsto & \overline{n}_8,
\end{matrix}$

does not lead to a well-defined function, since e.g. $\overline{1}_4$ equals $\overline{5}_4$ in $\Z/4\Z$, but the first would be mapped by $g$ to $\overline{1}_8$, while the second would be mapped to $\overline{5}_8$, and $\overline{1}_8$ and $\overline{5}_8$ are unequal in $\Z/8\Z$.

### Operations

In particular, the term *well-defined* is used with respect to (binary) [operations](https://en.wikipedia.org/wiki/Operation_(mathematics)) on cosets. In this case, one can view the operation as a function of two variables, and the property of being well-defined is the same as that for a function. For example, addition on the integers modulo some *n* can be defined naturally in terms of integer addition.

$[a]\oplus[b] = [a+b]$

The fact that this is well-defined follows from the fact that we can write any representative of $[a]$ as $a+kn$, where $k$ is an integer. Therefore,

$[a]\oplus[b] = [a+kn]\oplus[b] = [(a+kn)+b] = [(a+b)+kn] = [a+b];$

similar holds for any representative of $[b]$, thereby making $[a+b]$ the same, irrespective of the choice of representative.

## Well-defined notation

For real numbers, the product $a \times b \times c$ is unambiguous because $(a \times b)\times c = a \times (b \times c)$; hence the notation is said to be *well defined*.[\[1\]](#cite_note-MathWorld-1) This property, also known as [associativity](https://en.wikipedia.org/wiki/Associativity) of multiplication, guarantees the result does not depend on the sequence of multiplications; therefore, a specification of the sequence can be omitted. The [subtraction](https://en.wikipedia.org/wiki/Subtraction) operation is non-associative; despite that, there is a convention that $a-b-c$ is shorthand for $(a-b)-c$, thus it is considered "well-defined". On the other hand, [division](https://en.wikipedia.org/wiki/Division_(mathematics)) is non-associative, and in the case of $a/b/c$, parenthesization conventions are not well established; therefore, this expression is often considered ill-defined.

Unlike with functions, notational ambiguities can be overcome by means of additional definitions (e.g., rules of [precedence](https://en.wikipedia.org/wiki/Operator_precedence), associativity of the operator). For example, in the programming language [C](https://en.wikipedia.org/wiki/C_(programming_language)), the operator `-` for subtraction is *left-to-right-associative*, which means that `a-b-c` is defined as `(a-b)-c`, and the operator `=` for assignment is *right-to-left-associative*, which means that `a=b=c` is defined as `a=(b=c)`.[\[3\]](#cite_note-3) In the programming language [APL](https://en.wikipedia.org/wiki/APL_(programming_language)) there is only one rule: from [right to left](https://en.wikipedia.org/wiki/APL_(programming_language)#Design) – but parentheses first.

## Other uses of the term

A solution to a [partial differential equation](https://en.wikipedia.org/wiki/Partial_differential_equation) is said to be *well-defined* if it is continuously determined by boundary conditions as those boundary conditions are changed.[\[1\]](#cite_note-MathWorld-1)

## See also

- [Equivalence relation § Well-definedness under an equivalence relation](https://en.wikipedia.org/wiki/Equivalence_relation#Well-definedness_under_an_equivalence_relation)
- [Definitionism](https://en.wikipedia.org/wiki/Definitionism)
- [Existence](https://en.wikipedia.org/wiki/Existence)
- [Pathological (mathematics)](https://en.wikipedia.org/wiki/Pathological_(mathematics))
- [Uniqueness](https://en.wikipedia.org/wiki/Uniqueness)
- [Uniqueness quantification](https://en.wikipedia.org/wiki/Uniqueness_quantification)
- [Undefined](https://en.wikipedia.org/wiki/Undefined_(mathematics))
- [Well-formed formula](https://en.wikipedia.org/wiki/Well-formed_formula)

## References

### Notes

1.  <span id="cite_note-MathWorld-1">[1](#cite_ref-MathWorld_1-0) [2](#cite_ref-MathWorld_1-1) [3](#cite_ref-MathWorld_1-2) Weisstein, Eric W. ["Well-Defined"](http://mathworld.wolfram.com/Well-Defined.html). From MathWorld – A Wolfram Web Resource. Retrieved 2 January 2013.</span>
2.  <span id="cite_note-2">[↑](#cite_ref-2) Joseph J. Rotman, *The Theory of Groups: an Introduction*, p. 287 "... a function is "single-valued," or, as we prefer to say ... a function is *well defined*.", Allyn and Bacon, 1965.</span>
3.  <span id="cite_note-3">[↑](#cite_ref-3) ["Operator Precedence and Associativity in C"](https://www.geeksforgeeks.org/operator-precedence-and-associativity-in-c/). *GeeksforGeeks*. 2014-02-07. Retrieved 2019-10-18.</span>

### Sources

- *Contemporary Abstract Algebra*, Joseph A. Gallian, 6th Edition, Houghlin Mifflin, 2006, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [0-618-51471-6](https://en.wikipedia.org/wiki/Special:BookSources/0-618-51471-6).
- *Algebra: Chapter 0*, Paolo Aluffi, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0821847817](https://en.wikipedia.org/wiki/Special:BookSources/978-0821847817). Page 16.
- *Abstract Algebra*, Dummit and Foote, 3rd edition, [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0471433347](https://en.wikipedia.org/wiki/Special:BookSources/978-0471433347). Page 1.
