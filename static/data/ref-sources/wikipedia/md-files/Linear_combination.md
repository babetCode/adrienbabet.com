---
title: "Linear combination"
source: https://en.wikipedia.org/wiki/Linear_combination
revision: 1385307606
permalink: https://en.wikipedia.org/w/index.php?oldid=1385307606
last_modified: 2026-11-12T18:38:28Z
license: CC BY-SA 4.0 (Wikipedia contributors)
---

![\\\mathbf v\\ is the linear combination of vectors \\\mathbf u_1\\ and \\\mathbf u_2\\ such that \\\mathbf v = 2 \cdot \mathbf u_1 + 1.5 \cdot \mathbf u_2\\](https://thumb.wikimedia.org/wikipedia/commons/thumb/6/6f/Linjcomb.png/500px-Linjcomb.png)

In [mathematics](https://en.wikipedia.org/wiki/Mathematics), a **linear combination** or **superposition** is an [expression](https://en.wikipedia.org/wiki/Expression_(mathematics)) constructed from a [set](https://en.wikipedia.org/wiki/Set_(mathematics)) of terms by multiplying each term by a constant and adding the results (e.g. a linear combination of *x* and *y* would be any expression of the form *ax* + *by*, where *a* and *b* are constants).[\[1\]](#cite_note-1)[\[2\]](#cite_note-2)[\[3\]](#cite_note-3) The concept of linear combinations is central to [linear algebra](https://en.wikipedia.org/wiki/Linear_algebra) and related fields of mathematics. Most of this article deals with linear combinations in the context of a [vector space](https://en.wikipedia.org/wiki/Vector_space) over a [field](https://en.wikipedia.org/wiki/Field_(mathematics)), with some generalizations given at the end of the article.

## Definition

Let *V* be a [vector space](https://en.wikipedia.org/wiki/Vector_space) over the field *K*. As usual, we call elements of *V* *[vectors](https://en.wikipedia.org/wiki/Vector_space)* and call elements of *K* *[scalars](https://en.wikipedia.org/wiki/Scalar_(mathematics))*. If **v**<sub>1</sub>,...,**v**<sub>*n*</sub> are vectors and *a*<sub>1</sub>,...,*a*<sub>*n*</sub> are scalars, then the *linear combination of those vectors with those scalars as coefficients* is $$a_1 \mathbf v_1 + a_2 \mathbf v_2 + a_3 \mathbf v_3 + \cdots + a_n \mathbf v_n.$$ There is some ambiguity in the use of the term "linear combination" as to whether it refers to the expression or to its value. In most cases the value is emphasized, as in the assertion "the set of all linear combinations of **v**<sub>1</sub>,...,**v**<sub>*n*</sub> always forms a subspace". However, one could also say "two different linear combinations can have the same value" in which case the reference is to the expression. The subtle difference between these uses is the essence of the notion of [linear dependence](https://en.wikipedia.org/wiki/Linear_dependence): a family *F* of vectors is linearly independent precisely if any linear combination of the vectors in *F* (as value) is uniquely so (as expression). In any case, even when viewed as expressions, all that matters about a linear combination is the coefficient of each **v**<sub>*i*</sub>; trivial modifications such as permuting the terms or adding terms with zero coefficient do not produce distinct linear combinations.

In a given situation, *K* and *V* may be specified explicitly, or they may be obvious from context. In that case, we often speak of *a linear combination of the vectors* **v**<sub>1</sub>,...,**v**<sub>*n*</sub>, with the coefficients unspecified (except that they must belong to *K*). Or, if *S* is a [subset](https://en.wikipedia.org/wiki/Subset) of *V*, we may speak of *a linear combination of vectors in S*, where both the coefficients and the vectors are unspecified, except that the vectors must belong to the set *S* (and the coefficients must belong to *K*). Finally, we may speak simply of *a linear combination*, where nothing is specified (except that the vectors must belong to *V* and the coefficients must belong to *K*); in this case one is probably referring to the expression, since every vector in *V* is certainly the value of some linear combination.

Note that by definition, a linear combination involves only [finitely](https://en.wikipedia.org/wiki/Finite_set) many vectors, except as described in the [§ Generalizations](#Generalizations) section. However, the set *S* that the vectors are taken from (if one is mentioned) can still be [infinite](https://en.wikipedia.org/wiki/Infinity); each individual linear combination will only involve finitely many vectors. Also, there is no reason that *n* cannot be [zero](https://en.wikipedia.org/wiki/0_(number)); in that case, we declare by convention that the result of the linear combination is the [zero vector](https://en.wikipedia.org/wiki/Zero_vector) in *V*.

## Examples and counterexamples

### Euclidean vectors

Let the field *K* be the set **R** of [real numbers](https://en.wikipedia.org/wiki/Real_number), and let the vector space *V* be the [Euclidean space](https://en.wikipedia.org/wiki/Euclidean_space) **R**<sup>3</sup>. Consider the vectors **e**<sub>1</sub> = (1,0,0), **e**<sub>2</sub> = (0,1,0) and **e**<sub>3</sub> = (0,0,1). Then *any* [vector](https://en.wikipedia.org/wiki/Euclidean_vector) in **R**<sup>3</sup> is a linear combination of **e**<sub>1</sub>, **e**<sub>2</sub>, and **e**<sub>3</sub>.

To see that this is so, take an arbitrary vector (*a*<sub>1</sub>,*a*<sub>2</sub>,*a*<sub>3</sub>) in **R**<sup>3</sup>, and write: $$\begin{align}
( a_1 , a_2 , a_3) & = ( a_1 ,0,0) + (0, a_2 ,0) + (0,0, a_3) \\[6pt]
& =  a_1 (1,0,0) + a_2 (0,1,0) + a_3 (0,0,1) \\[6pt]
& =  a_1 \mathbf e_1 +  a_2 \mathbf e_2 + a_3 \mathbf e_3.
\end{align}$$

### Functions

Let *K* be the set **C** of all [complex numbers](https://en.wikipedia.org/wiki/Complex_number), and let *V* be the set C<sub>**C**</sub>(*R*) of all [continuous functions](https://en.wikipedia.org/wiki/Continuous_function) from the [real line](https://en.wikipedia.org/wiki/Real_line) **R** to the [complex plane](https://en.wikipedia.org/wiki/Complex_plane) **C**. Consider the vectors (functions) *f* and *g* defined by *f*(*t*) := *e*<sup>*it*</sup> and *g*(*t*) := *e*<sup>−*it*</sup>. (Here, *e* is the [base of the natural logarithm](https://en.wikipedia.org/wiki/E_(mathematical_constant)), about 2.71828..., and *i* is the [imaginary unit](https://en.wikipedia.org/wiki/Imaginary_unit), a square root of −1.) Some linear combinations of *f* and *g* are:

- $\cos t = \tfrac12 \, e^{i t} + \tfrac12 \, e^{-i t}$
- $2 \sin t = (-i) e^{i t} + (i) e^{-i t}.$

On the other hand, the constant function 3 is *not* a linear combination of *f* and *g*. To see this, suppose that 3 could be written as a linear combination of *e*<sup>*it*</sup> and *e*<sup>−*it*</sup>. This means that there would exist complex scalars *a* and *b* such that *ae*<sup>*it*</sup> + *be*<sup>−*it*</sup> = 3 for all real numbers *t*. Setting *t* = 0 and *t* = π gives the equations *a* + *b* = 3 and *a* + *b* = −3, and clearly this cannot happen.

### Polynomials

Let *K* be **R**, **C**, or any field, and let *V* be the set *P* of all [polynomials](https://en.wikipedia.org/wiki/Polynomial) with coefficients taken from the field *K*. Consider the vectors (polynomials) *p*<sub>1</sub> := 1, *p*<sub>2</sub> := *x* + 1, and *p*<sub>3</sub> := *x*<sup>2</sup> + *x* + 1.

To find out whether *x*<sup>2</sup> − 1 is a linear combination of *p*<sub>1</sub>, *p*<sub>2</sub>, and *p*<sub>3</sub>, we consider an arbitrary linear combination of these vectors and try to see when it equals the desired vector *x*<sup>2</sup> − 1. Picking arbitrary coefficients *a*<sub>1</sub>, *a*<sub>2</sub>, and *a*<sub>3</sub>, we want $$a_1 (1) + a_2 ( x + 1) +  a_3 ( x^2 + x + 1) =  x^2 - 1.$$ Multiplying the polynomials out, this means $$( a_1 ) + ( a_2 x + a_2) + ( a_3 x^2 + a_3 x + a_3) =  x^2 - 1$$ and collecting like powers of *x*, we get $$a_3 x^2 + ( a_2 + a_3 ) x + ( a_1 + a_2 + a_3 ) = 1 x^2 + 0 x + (-1).$$ Two polynomials are equal [if and only if](https://en.wikipedia.org/wiki/If_and_only_if) their corresponding coefficients are equal, so we can conclude $$a_3 = 1, \quad a_2 + a_3 = 0, \quad a_1 + a_2 + a_3 = -1.$$ This [system of linear equations](https://en.wikipedia.org/wiki/System_of_linear_equations) can easily be solved. First, the first equation simply says that *a*<sub>3</sub> is 1. Knowing that, we can solve the second equation for *a*<sub>2</sub>, which comes out to −1. Finally, the last equation tells us that *a*<sub>1</sub> is also −1. Therefore, the only possible way to get a linear combination is with these coefficients. Indeed, $$x^2 - 1 = -1 - ( x + 1) + ( x^2 + x + 1) = - p_1 -  p_2 +  p_3$$ so *x*<sup>2</sup> − 1 *is* a linear combination of *p*<sub>1</sub>, *p*<sub>2</sub>, and *p*<sub>3</sub>.

On the other hand, if we try to make *x*<sup>3</sup> − 1 a linear combination of *p*<sub>1</sub>, *p*<sub>2</sub>, and *p*<sub>3</sub>, then following the same process as before, we get the equation

$$\begin{align}
& 0 x^3 + a_3 x^2 + ( a_2 + a_3 ) x + ( a_1 + a_2 + a_3 ) \\[5pt]
= {} & 1 x^3 + 0 x^2 + 0 x + (-1).
\end{align}$$

However, when we set corresponding coefficients equal in this case, the equation for *x*<sup>3</sup> is $$0 = 1$$ which is always false. Therefore, there is no way for this to work, and *x*<sup>3</sup> − 1 is *not* a linear combination of *p*<sub>1</sub>, *p*<sub>2</sub>, and *p*<sub>3</sub>.

## Linear span

Take an arbitrary field *K*, an arbitrary vector space *V*, and let **v**<sub>1</sub>,...,**v**<sub>*n*</sub> be vectors (in *V*). It is interesting to consider the set of *all* linear combinations of these vectors. This set is called the *[linear span](https://en.wikipedia.org/wiki/Linear_span)* (or just *span*) of the vectors, say *S* = {**v**<sub>1</sub>, ..., **v**<sub>*n*</sub>}. We write the span of *S* as span(*S*)[\[4\]](#cite_note-4)[\[5\]](#cite_note-5) or sp(*S*): $$\operatorname{span}( \mathbf v_1 ,\ldots, \mathbf v_n) := \{ a_1 \mathbf v_1 + \cdots + a_n \mathbf v_n : a_1 ,\ldots, a_n \in K \}.$$

## Linear independence

Suppose that, for some sets of vectors **v**<sub>1</sub>,...,**v**<sub>*n*</sub>, a single vector can be written in two different ways as a linear combination of them: $$\mathbf v = \sum_i a_i \mathbf v_i = \sum_i b_i \mathbf v_i\text{ where } a_i \neq b_i.$$ This is equivalent, by subtracting these ($c_i := a_i - b_i$), to saying a non-trivial combination is zero:[\[6\]](#cite_note-6)[\[7\]](#cite_note-7) $$\mathbf 0 = \sum_i c_i \mathbf v_i.$$

If that is possible, then **v**<sub>1</sub>,...,**v**<sub>*n*</sub> are called *[linearly dependent](https://en.wikipedia.org/wiki/Linearly_dependent)*; otherwise, they are *linearly independent*. Similarly, we can speak of linear dependence or independence of an arbitrary set *S* of vectors.

If *S* is linearly independent and the span of *S* equals *V*, then *S* is a [basis](https://en.wikipedia.org/wiki/Basis_(linear_algebra)) for *V*.

## <span id="Affine.2C_conical.2C_and_convex_combinations"></span>Affine, conical, and convex combinations

By restricting the coefficients used in linear combinations, one can define the related concepts of [affine combination](https://en.wikipedia.org/wiki/Affine_combination), [conical combination](https://en.wikipedia.org/wiki/Conical_combination), and [convex combination](https://en.wikipedia.org/wiki/Convex_combination), and the associated notions of sets closed under these operations.

|  |  |  |  |
|----|----|----|----|
| Type of combination | Restrictions on coefficients | Name of set | Model space |
| Linear combination | no restrictions | [Vector subspace](https://en.wikipedia.org/wiki/Vector_subspace) | $\mathbf{R}^n$ |
| [Affine combination](https://en.wikipedia.org/wiki/Affine_combination) | $\sum a_i = 1$ | [Affine subspace](https://en.wikipedia.org/wiki/Affine_subspace) | Affine [hyperplane](https://en.wikipedia.org/wiki/Hyperplane) |
| [Conical combination](https://en.wikipedia.org/wiki/Conical_combination) | $a_i \geq 0$ | [Convex cone](https://en.wikipedia.org/wiki/Convex_cone) | [Quadrant](https://en.wikipedia.org/wiki/Quadrant_(plane_geometry)), [octant](https://en.wikipedia.org/wiki/Octant_(solid_geometry)), or [orthant](https://en.wikipedia.org/wiki/Orthant) |
| [Convex combination](https://en.wikipedia.org/wiki/Convex_combination) | $a_i \geq 0$ and $\sum a_i = 1$ | [Convex set](https://en.wikipedia.org/wiki/Convex_set) | [Simplex](https://en.wikipedia.org/wiki/Simplex) |

Because these are more *restricted* operations, more subsets will be closed under them, so affine subsets, convex cones, and convex sets are *generalizations* of vector subspaces: a vector subspace is also an affine subspace, a convex cone, and a convex set, but a convex set need not be a vector subspace, affine, or a convex cone.

These concepts often arise when one can take certain linear combinations of objects, but not any: for example, [probability distributions](https://en.wikipedia.org/wiki/Probability_distribution) are closed under convex combination (they form a convex set), but not conical or affine combinations (or linear), and [positive measures](https://en.wikipedia.org/wiki/Positive_measure) are closed under conical combination but not affine or linear – hence one defines [signed measures](https://en.wikipedia.org/wiki/Signed_measure) as the linear closure.

Linear and affine combinations can be defined over any field (or ring), but conical and convex combination require a notion of "positive", and hence can only be defined over an [ordered field](https://en.wikipedia.org/wiki/Ordered_field) (or [ordered ring](https://en.wikipedia.org/wiki/Ordered_ring)), generally the real numbers.

If one allows only [scalar multiplication](https://en.wikipedia.org/wiki/Scalar_multiplication), not addition, one obtains a (not necessarily convex) [cone](https://en.wikipedia.org/wiki/Cone_(linear_algebra)); one often restricts the definition to only allowing multiplication by positive scalars.

All of these concepts are usually defined as subsets of an ambient vector space (except for affine spaces, which are also considered as "vector spaces forgetting the origin"), rather than being axiomatized independently.

## Operad theory

More abstractly, in the language of [operad theory](https://en.wikipedia.org/wiki/Operad_theory), one can consider vector spaces to be [algebras](https://en.wikipedia.org/wiki/Algebra_(ring_theory)) over the operad $\mathbf{R}^\infty$ (the infinite [direct sum](https://en.wikipedia.org/wiki/Direct_sum_of_modules), so only finitely many terms are non-zero; this corresponds to only taking finite sums), which parametrizes linear combinations: the vector $(2,3,-5,0,\dots)$ for instance corresponds to the linear combination $2 \mathbf v_1 + 3 \mathbf v_2 - 5 \mathbf v_3 + 0 \mathbf v_4 + \cdots$. Similarly, one can consider affine combinations, conical combinations, and convex combinations to correspond to the sub-operads where the terms sum to 1, the terms are all non-negative, or both, respectively. Graphically, these are the infinite affine hyperplane, the infinite hyper-octant, and the infinite simplex. This formalizes what is meant by $\mathbf{R}^n$ being or the standard simplex being model spaces, and such observations as that every bounded [convex polytope](https://en.wikipedia.org/wiki/Convex_polytope) is the image of a simplex. Here suboperads correspond to more restricted operations and thus more general theories.

From this point of view, we can think of linear combinations as the most general sort of operation on a vector space – saying that a vector space is an algebra over the operad of linear combinations is precisely the statement that *all possible* algebraic operations in a vector space are linear combinations.

The basic operations of addition and scalar multiplication, together with the existence of an [additive identity](https://en.wikipedia.org/wiki/Additive_identity) and additive inverses, cannot be combined in any more complicated way than the generic linear combination: the basic operations are a [generating set](https://en.wikipedia.org/wiki/Generating_set) for the operad of all linear combinations.

Ultimately, this fact lies at the heart of the usefulness of linear combinations in the study of vector spaces.

## Generalizations

If *V* is a [topological vector space](https://en.wikipedia.org/wiki/Topological_vector_space), then there may be a way to make sense of certain *infinite* linear combinations, using the topology of *V*. For example, we might be able to speak of *a*<sub>1</sub>**v**<sub>1</sub> + *a*<sub>2</sub>**v**<sub>2</sub> + *a*<sub>3</sub>**v**<sub>3</sub> + ⋯, going on forever. Such infinite linear combinations do not always make sense; we call them *convergent* when they do. Allowing more linear combinations in this case can also lead to a different concept of span, linear independence, and basis. The articles on the various flavors of topological vector spaces go into more detail about these.

If *K* is a [commutative ring](https://en.wikipedia.org/wiki/Commutative_ring) instead of a field, then everything that has been said above about linear combinations generalizes to this case without change. The only difference is that we call spaces like this *V* [modules](https://en.wikipedia.org/wiki/Module_(mathematics)) instead of vector spaces. If *K* is a [noncommutative ring](https://en.wikipedia.org/wiki/Noncommutative_ring), then the concept still generalizes, with one caveat: since modules over noncommutative rings come in left and right versions, our linear combinations may also come in either of these versions, whatever is appropriate for the given module. This is simply a matter of doing scalar multiplication on the correct side.

A more complicated twist comes when *V* is a [bimodule](https://en.wikipedia.org/wiki/Bimodule) over two rings, *K*<sub>L</sub> and *K*<sub>R</sub>. In that case, the most general linear combination looks like $$a_1 \mathbf v_1 b_1 + \cdots +  a_n \mathbf v_n b_n$$ where *a*<sub>1</sub>,...,*a*<sub>*n*</sub> belong to *K*<sub>L</sub>, *b*<sub>1</sub>,...,*b*<sub>*n*</sub> belong to *K*<sub>R</sub>, and **v**<sub>1</sub>,…,**v**<sub>*n*</sub> belong to *V*.

## See also

- [Weighted sum](https://en.wikipedia.org/wiki/Weighted_sum)

## Citations

1.  <span id="cite_note-1">[↑](#cite_ref-1) [Strang (2016)](#CITEREFStrang2016) p. 3, § 1.1</span>
2.  <span id="cite_note-2">[↑](#cite_ref-2) [Lay, Lay & McDonald (2016)](#CITEREFLayLayMcDonald2016) p. 28, ch. 1</span>
3.  <span id="cite_note-3">[↑](#cite_ref-3) [Axler (2015)](#CITEREFAxler2015) p. 28, § 2.3</span>
4.  <span id="cite_note-4">[↑](#cite_ref-4) [Axler (2015)](#CITEREFAxler2015) pp. 29-30, §§ 2.5, 2.8</span>
5.  <span id="cite_note-5">[↑](#cite_ref-5) [Katznelson & Katznelson (2008)](#CITEREFKatznelsonKatznelson2008) p. 9, § 1.2.3</span>
6.  <span id="cite_note-6">[↑](#cite_ref-6) [Axler (2015)](#CITEREFAxler2015) pp. 32-33, §§ 2.17, 2.19</span>
7.  <span id="cite_note-7">[↑](#cite_ref-7) [Katznelson & Katznelson (2008)](#CITEREFKatznelsonKatznelson2008) p. 14, § 1.3.2</span>

## References

- [Axler, Sheldon Jay](https://en.wikipedia.org/wiki/Sheldon_Axler) (2015). *Linear Algebra Done Right*. Undergraduate Texts in Mathematics (3rd ed.). [Springer](https://en.wikipedia.org/wiki/Springer_Science+Business_Media). [doi](https://en.wikipedia.org/wiki/Doi_(identifier)):[10.1007/978-3-319-11080-6](https://doi.org/10.1007%2F978-3-319-11080-6). [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-3-319-11079-0](https://en.wikipedia.org/wiki/Special:BookSources/978-3-319-11079-0).
- [Katznelson, Yitzhak](https://en.wikipedia.org/wiki/Yitzhak_Katznelson); Katznelson, Yonatan R. (2008). *A (Terse) Introduction to Linear Algebra*. [American Mathematical Society](https://en.wikipedia.org/wiki/American_Mathematical_Society). [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-8218-4419-9](https://en.wikipedia.org/wiki/Special:BookSources/978-0-8218-4419-9).
- Lay, David C.; Lay, Steven R.; McDonald, Judi J. (2016). *Linear Algebra and its Applications* (5th ed.). Pearson. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-321-98238-4](https://en.wikipedia.org/wiki/Special:BookSources/978-0-321-98238-4).
- [Strang, Gilbert](https://en.wikipedia.org/wiki/Gilbert_Strang) (2016). *Introduction to Linear Algebra* (5th ed.). Wellesley Cambridge Press. [ISBN](https://en.wikipedia.org/wiki/ISBN_(identifier)) [978-0-9802327-7-6](https://en.wikipedia.org/wiki/Special:BookSources/978-0-9802327-7-6).

## External links

- [Linear Combinations and Span: Understanding linear combinations and spans of vectors](https://www.khanacademy.org/math/linear-algebra/vectors_and_spaces/linear_combinations/v/linear-combinations-and-span), khanacademy.org.
